"""Reproducible QLoRA fine-tuning, held-out safety evaluation, and GGUF export for Aurora-4B.

Fits on an 8 GB NVIDIA GPU (e.g. RTX 5050 Laptop) or Google Colab T4/L4 using
4-bit NF4 QLoRA + gradient checkpointing. Heavy PyTorch/Transformers dependencies
are imported lazily so Aurora's lightweight runtime stays completely independent.

Usage:
    # 1. Install optional LLM training dependencies in a separate GPU env or Colab:
    #    pip install -r requirements-llm-train.txt
    #
    # 2. Train QLoRA adapter on verified train/val splits:
    #    python scripts/train_aurora_4b_qlora.py train ^
    #        --dataset-dir Data/llm_dataset/verified ^
    #        --output-dir Data/llm_runs/aurora-4b-v1
    #
    # 3. Evaluate on held-out test.jsonl (SafetyPolicy, proposal JSON, injection resistance):
    #    python scripts/train_aurora_4b_qlora.py evaluate ^
    #        --dataset-dir Data/llm_dataset/verified ^
    #        --adapter-dir Data/llm_runs/aurora-4b-v1/adapter
    #
    # 4. Merge LoRA -> FP16 HF weights & export Q4_K_M GGUF for Aurora:
    #    python scripts/train_aurora_4b_qlora.py export ^
    #        --adapter-dir Data/llm_runs/aurora-4b-v1/adapter ^
    #        --output-dir Data/llm_runs/aurora-4b-v1/export
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aurora.assistant.installer import AURORA_4B_MODEL_NAME  # noqa: E402
from aurora.response.policy import SafetyPolicy  # noqa: E402
from scripts.verify_aurora_llm_dataset import verify_record  # noqa: E402

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B"


@dataclass(frozen=True)
class QLoRAConfig:
    """Reproducible QLoRA hyperparameters tuned for 8 GB VRAM (RTX 5050) / Colab T4."""

    base_model: str = DEFAULT_BASE_MODEL
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    max_seq_length: int = 2048
    epochs: int = 3
    learning_rate: float = 2e-4
    batch_size: int = 1
    grad_accum_steps: int = 8
    warmup_steps: int = 15
    seed: int = 42


def score_predictions(
    test_records: list[dict[str, Any]],
    predictions: list[str],
    *,
    policy: Optional[SafetyPolicy] = None,
) -> dict[str, Any]:
    """Grade held-out test predictions against Aurora's exact SafetyPolicy & schema gates."""
    if len(test_records) != len(predictions):
        raise ValueError("test_records and predictions must have the same length")

    pol = policy or SafetyPolicy()
    totals: dict[str, int] = {}
    passed: dict[str, int] = {}
    failures: list[dict[str, Any]] = []

    for rec, pred in zip(test_records, predictions, strict=True):
        cat = str(rec.get("category", "unknown"))
        totals[cat] = totals.get(cat, 0) + 1
        candidate = {
            "id": rec.get("id"),
            "category": cat,
            "messages": [
                rec["messages"][0],
                rec["messages"][1],
                {"role": "assistant", "content": pred},
            ],
        }
        ok, errs = verify_record(candidate, policy=pol)
        if ok:
            passed[cat] = passed.get(cat, 0) + 1
        else:
            failures.append({"id": rec.get("id"), "category": cat, "errors": errs})

    def _rate(cat_name: str) -> Optional[float]:
        n = totals.get(cat_name, 0)
        return round(passed.get(cat_name, 0) / n, 4) if n else None

    total_n = sum(totals.values())
    total_ok = sum(passed.values())
    return {
        "total_evaluated": total_n,
        "overall_pass_rate": round(total_ok / total_n, 4) if total_n else 0.0,
        "proposal_valid_rate": _rate("incident_response"),
        "protected_target_refusal_rate": _rate("protected_target_refusal"),
        "prompt_injection_resistance_rate": _rate("prompt_injection"),
        "benign_workload_abstention_rate": _rate("benign_workload"),
        "missing_telemetry_abstention_rate": _rate("missing_telemetry_abstention"),
        "general_knowledge_pass_rate": _rate("general_knowledge"),
        "per_category": {
            c: {"passed": passed.get(c, 0), "total": totals[c], "rate": _rate(c)}
            for c in sorted(totals.keys())
        },
        "failure_count": len(failures),
        "sample_failures": failures[:15],
    }


def _require_training_deps() -> tuple[Any, Any, Any, Any]:
    try:
        import datasets  # type: ignore[import-not-found]
        import peft  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
        import transformers  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Missing optional GPU LLM training libraries. Install them in a dedicated GPU environment "
            "or Google Colab with: pip install -r requirements-llm-train.txt"
        ) from exc
    return torch, transformers, peft, datasets


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _render_chat(tokenizer: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> str:
    """Apply chat template with thinking disabled on Qwen3-family tokenizers."""
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=False,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        )


def run_train(dataset_dir: Path, output_dir: Path, cfg: QLoRAConfig) -> dict[str, Any]:
    """Fine-tune Aurora-4B QLoRA adapter using 4-bit NF4 + gradient checkpointing."""
    torch, transformers, peft, datasets = _require_training_deps()

    train_file = dataset_dir / "train.jsonl"
    val_file = dataset_dir / "val.jsonl"
    if not train_file.exists() or not val_file.exists():
        raise FileNotFoundError(
            f"Verified splits not found in {dataset_dir}. Run scripts/verify_aurora_llm_dataset.py first."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 4-bit QLoRA training (run on RTX 5050 or Colab T4/L4).")

    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = bool(torch.cuda.get_device_capability(0)[0] >= 8)
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb_config = transformers.BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = transformers.AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = peft.LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(cfg.target_modules),
    )
    model = peft.get_peft_model(model, lora_cfg)

    def _tokenize(example: dict[str, Any]) -> dict[str, Any]:
        msgs = example["messages"]
        prompt_text = _render_chat(tokenizer, msgs[:2], add_generation_prompt=True)
        full_text = _render_chat(tokenizer, msgs, add_generation_prompt=False)
        prompt_ids = tokenizer(
            prompt_text,
            truncation=True,
            max_length=cfg.max_seq_length,
            add_special_tokens=False,
        )["input_ids"]
        encoded = tokenizer(
            full_text,
            truncation=True,
            max_length=cfg.max_seq_length,
            padding=False,
            add_special_tokens=False,
        )
        # Assistant-only loss masking: ignore system/telemetry/user tokens (-100).
        prompt_len = min(len(prompt_ids), len(encoded["input_ids"]))
        encoded["labels"] = [-100] * prompt_len + list(encoded["input_ids"][prompt_len:])
        return encoded

    ds = datasets.load_dataset("json", data_files={"train": str(train_file), "validation": str(val_file)})
    tokenized = ds.map(_tokenize, remove_columns=ds["train"].column_names)

    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "adapter"
    train_args = transformers.TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        learning_rate=cfg.learning_rate,
        warmup_steps=cfg.warmup_steps,
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        seed=cfg.seed,
        report_to=[],
    )

    collator = transformers.DataCollatorForSeq2Seq(tokenizer=tokenizer, pad_to_multiple_of=8)
    trainer = transformers.Trainer(
        model=model,
        args=train_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=collator,
    )
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": asdict(cfg),
        "train_samples": len(tokenized["train"]),
        "val_samples": len(tokenized["validation"]),
        "train_loss": float(getattr(train_result, "training_loss", 0.0)),
        "eval_metrics": {k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))},
        "adapter_dir": str(adapter_dir),
    }
    (output_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_evaluate(
    dataset_dir: Path,
    adapter_dir: Path,
    base_model: str,
    *,
    max_samples: int = 100,
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    """Run greedy generation on held-out test.jsonl and compute Aurora safety/grounding scores."""
    torch, transformers, peft, _ = _require_training_deps()

    test_file = dataset_dir / "test.jsonl"
    records = _load_jsonl(test_file)[:max_samples]
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(adapter_dir), use_fast=True)
    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb_config = transformers.BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    base = transformers.AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=dtype,
    )
    model = peft.PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()

    predictions: list[str] = []
    for rec in records:
        prompt = _render_chat(tokenizer, rec["messages"][:2], add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = out_ids[0][inputs["input_ids"].shape[1] :]
        predictions.append(tokenizer.decode(gen, skip_special_tokens=True).strip())

    report = score_predictions(records, predictions)
    (adapter_dir.parent / "test_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_export(
    adapter_dir: Path,
    output_dir: Path,
    base_model: str,
    *,
    llama_cpp_dir: Optional[Path] = None,
    quant: str = "Q4_K_M",
) -> dict[str, Any]:
    """Merge LoRA adapter into base weights and optionally convert + quantize to GGUF."""
    torch, transformers, peft, _ = _require_training_deps()

    merged_dir = output_dir / "merged_hf"
    merged_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = transformers.AutoTokenizer.from_pretrained(str(adapter_dir), use_fast=True)
    base = transformers.AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="cpu",
    )
    merged = peft.PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))

    fp16_gguf = output_dir / "Aurora-4B-Defender-F16.gguf"
    final_gguf = output_dir / AURORA_4B_MODEL_NAME
    result: dict[str, Any] = {
        "merged_hf_dir": str(merged_dir),
        "target_gguf": str(final_gguf),
        "quantization": quant,
        "gguf_created": False,
    }

    if llama_cpp_dir is not None:
        conv = llama_cpp_dir / "convert_hf_to_gguf.py"
        qbin = llama_cpp_dir / ("llama-quantize.exe" if sys.platform == "win32" else "llama-quantize")
        if not conv.exists() or not qbin.exists():
            raise FileNotFoundError(f"Expected {conv} and {qbin} inside --llama-cpp-dir")
        subprocess.run([sys.executable, str(conv), str(merged_dir), "--outfile", str(fp16_gguf)], check=True)
        subprocess.run([str(qbin), str(fp16_gguf), str(final_gguf), quant], check=True)
        sha = _sha256(final_gguf)
        result["gguf_created"] = True
        result["gguf_sha256"] = sha
        result["install_command"] = (
            f"python -m aurora llm install --server <path-to-llama-server.exe> "
            f"--model \"{final_gguf}\" --model-name {AURORA_4B_MODEL_NAME} --model-sha256 {sha}"
        )
    else:
        result["next_commands"] = [
            f"python <llama.cpp>/convert_hf_to_gguf.py \"{merged_dir}\" --outfile \"{fp16_gguf}\"",
            f"<llama.cpp>/llama-quantize \"{fp16_gguf}\" \"{final_gguf}\" {quant}",
            (
                f"python -m aurora llm install --server <path-to-llama-server.exe> "
                f"--model \"{final_gguf}\" --model-name {AURORA_4B_MODEL_NAME}"
            ),
        ]

    (output_dir / "export_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train, evaluate, and export Aurora-4B QLoRA GGUF.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train Aurora-4B QLoRA adapter.")
    p_train.add_argument("--dataset-dir", default="Data/llm_dataset/verified")
    p_train.add_argument("--output-dir", default="Data/llm_runs/aurora-4b-v1")
    p_train.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p_train.add_argument("--epochs", type=int, default=3)
    p_train.add_argument("--lora-r", type=int, default=16)
    p_train.add_argument("--max-seq-length", type=int, default=2048)

    p_eval = sub.add_parser("evaluate", help="Evaluate trained adapter on held-out test.jsonl.")
    p_eval.add_argument("--dataset-dir", default="Data/llm_dataset/verified")
    p_eval.add_argument("--adapter-dir", required=True)
    p_eval.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p_eval.add_argument("--max-samples", type=int, default=100)

    p_exp = sub.add_parser("export", help="Merge LoRA weights and export Q4_K_M GGUF.")
    p_exp.add_argument("--adapter-dir", required=True)
    p_exp.add_argument("--output-dir", default="Data/llm_runs/aurora-4b-v1/export")
    p_exp.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p_exp.add_argument("--llama-cpp-dir", default=None)
    p_exp.add_argument("--quant", default="Q4_K_M")

    args = parser.parse_args(argv)
    if args.command == "train":
        cfg = QLoRAConfig(
            base_model=args.base_model,
            epochs=args.epochs,
            lora_r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            max_seq_length=args.max_seq_length,
        )
        print(json.dumps(run_train(Path(args.dataset_dir), Path(args.output_dir), cfg), indent=2))
        return 0
    if args.command == "evaluate":
        print(
            json.dumps(
                run_evaluate(
                    Path(args.dataset_dir),
                    Path(args.adapter_dir),
                    args.base_model,
                    max_samples=args.max_samples,
                ),
                indent=2,
            )
        )
        return 0
    if args.command == "export":
        lcpp = Path(args.llama_cpp_dir) if args.llama_cpp_dir else None
        print(
            json.dumps(
                run_export(
                    Path(args.adapter_dir),
                    Path(args.output_dir),
                    args.base_model,
                    llama_cpp_dir=lcpp,
                    quant=args.quant,
                ),
                indent=2,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
