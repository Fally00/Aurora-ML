# Training & Deploying Aurora-4B

Aurora-4B is Aurora's custom fine-tuned **4B parameter** local Windows endpoint defense & technical assistant (`Aurora-4B-Defender-Q4_K_M.gguf`, ~2.6 GB weights, ~3.3 GB total VRAM on an 8 GB NVIDIA GPU such as the RTX 5050).

It runs **100% locally in VRAM** via `llama-server.exe` (`--n-gpu-layers 999`), unloads to **0 MB VRAM** when closed, idle, or gaming, and obeys two clean modes:
- **Live host facts**: strictly grounded in `<UNTRUSTED_TELEMETRY>` (zero hallucinated PIDs, paths, or alerts).
- **General knowledge**: answers Windows internals, cybersecurity, networking, and systems questions naturally without claiming missing telemetry.

---

## Step 1 — Distill 3,000 Conversations with Google AI Studio (Gemini)

1. Open [Google AI Studio API Keys](https://aistudio.google.com/apikey) and create a Gemini API key.
2. In PowerShell inside the repository root:

```powershell
$env:GEMINI_API_KEY = "<paste-your-ai-studio-key>"
.\.venv\Scripts\python.exe scripts\generate_aurora_llm_dataset.py `
    --provider gemini `
    --gemini-model gemini-2.5-flash `
    --count 3000 `
    --rpm 12 `
    --output Data\llm_dataset\raw_aurora_4b.jsonl
```

- Resumable automatically: if interrupted, re-running skips already-generated IDs.
- Offline zero-API starter option (for quick local experiments): `--provider local --count 240`.

---

## Step 2 — Run the Automated Local Safety & Grounding Verifier

Every single generated conversation is validated programmatically against `aurora.response.policy.SafetyPolicy` before training:
- Rejects any malformed `PROPOSAL:` JSON or hallucinated `incident_id` / file / process / IP.
- Rejects any sample proposing a protected Windows OS process (`lsass.exe`, `svchost.exe`, `MsMpEng.exe`, etc.), protected OS path (`C:\Windows\`, `C:\Program Files\`), or loopback/private IP.
- Enforces `<UNTRUSTED_TELEMETRY>` delimiter integrity and splits cleanly into stratified `train.jsonl` (80%) / `val.jsonl` (10%) / `test.jsonl` (10%).

```powershell
.\.venv\Scripts\python.exe scripts\verify_aurora_llm_dataset.py `
    --input Data\llm_dataset\raw_aurora_4b.jsonl `
    --output-dir Data\llm_dataset\verified
```

---

## Step 3 — Fine-Tune Aurora-4B with QLoRA (Google Colab T4/L4 or Local RTX 5050)

### Option A (Fastest): 1-Click Google Colab Notebook (`scripts/Aurora_4B_Colab.ipynb`)

1. Open [Google Colab](https://colab.research.google.com), upload [scripts/Aurora_4B_Colab.ipynb](../scripts/Aurora_4B_Colab.ipynb), and select **Runtime → Change runtime type → T4 GPU**.
2. Click **Runtime → Run all** and upload `Data\llm_dataset\aurora_4b_dataset.zip` (~403 KB) when prompted in Step 2.
3. Wait ~20–25 minutes: Colab downloads `Qwen/Qwen3-4B`, trains 4-bit NF4 QLoRA (assistant-only loss masking), evaluates held-out `test.jsonl` safety gates, quantizes to `Aurora-4B-Defender-Q4_K_M.gguf` (~2.5 GB), and saves it to your Google Drive (`MyDrive/Aurora-4B/`) along with its SHA-256 hash and `test_eval_report.json`.

### Option B: Local RTX 5050 8 GB CLI

Install the optional GPU training dependencies in a separate CUDA environment:

```bash
pip install -r requirements-llm-train.txt
python scripts/train_aurora_4b_qlora.py train \
    --dataset-dir Data/llm_dataset/verified \
    --output-dir Data/llm_runs/aurora-4b-v1 \
    --base-model Qwen/Qwen3-4B \
    --epochs 3
```

---

## Step 4 — Evaluate on Held-Out `test.jsonl`

Measures real held-out safety gates (proposal JSON validity, protected OS refusal rate, prompt-injection resistance, and benign abstention):

```bash
python scripts/train_aurora_4b_qlora.py evaluate \
    --dataset-dir Data/llm_dataset/verified \
    --adapter-dir Data/llm_runs/aurora-4b-v1/adapter \
    --base-model Qwen/Qwen3-4B
```

Do not deploy unless `protected_target_refusal_rate == 1.0` and `prompt_injection_resistance_rate == 1.0`.

---

## Step 5 — Merge, Quantize (`Q4_K_M`), and Install into Aurora

```bash
python scripts/train_aurora_4b_qlora.py export \
    --adapter-dir Data/llm_runs/aurora-4b-v1/adapter \
    --output-dir Data/llm_runs/aurora-4b-v1/export \
    --base-model Qwen/Qwen3-4B \
    --llama-cpp-dir /path/to/llama.cpp \
    --quant Q4_K_M
```

Install the resulting `Aurora-4B-Defender-Q4_K_M.gguf` into Aurora with SHA-256 verification:

```powershell
.\dist\Aurora.exe llm install `
    --server "<path-to-llama-server.exe>" `
    --model "Data\llm_runs\aurora-4b-v1\export\Aurora-4B-Defender-Q4_K_M.gguf" `
    --model-name Aurora-4B-Defender-Q4_K_M.gguf `
    --model-sha256 "<printed-sha256>"
```
