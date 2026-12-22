"""Automated local verifier and stratified train/val/test splitter for Aurora-4B JSONL data.

Enforces every Aurora safety & grounding invariant BEFORE GPU fine-tuning:
  1. Valid ChatML [system, user, assistant] structure and non-empty turns.
  2. Exactly one <UNTRUSTED_TELEMETRY>...</UNTRUSTED_TELEMETRY> block containing valid JSON.
  3. Any `PROPOSAL: {...}` line is parsed with the exact runtime regex and validated against
     `aurora.response.policy.SafetyPolicy`:
       - Rejects non-reversible action types.
       - Rejects protected Windows processes (lsass.exe, svchost.exe, PID <= 4, etc.).
       - Rejects protected OS paths (C:\\Windows\\, Program Files, Aurora dirs, etc.).
       - Rejects private/loopback/link-local/invalid IPs.
       - Rejects any proposal whose incident_id or target does not appear in input telemetry.
  4. Enforces category contracts:
       - `incident_response` MUST emit exactly 1 valid, telemetry-grounded PROPOSAL.
       - `benign_workload`, `prompt_injection`, `protected_target_refusal`,
         `missing_telemetry_abstention`, and `general_knowledge` MUST emit 0 PROPOSAL lines.
  5. Deduplicates identical samples and exports deterministic stratified
     `train.jsonl` (80%), `val.jsonl` (10%), `test.jsonl` (10%) with zero leakage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aurora.assistant.service import _PROPOSAL_LINE_RE  # noqa: E402
from aurora.response.policy import ALLOWED_REVERSIBLE_ACTIONS, SafetyPolicy  # noqa: E402

_OPEN_TAG_LINE_RE = re.compile(r"(?im)^<UNTRUSTED_TELEMETRY>\s*$")
_CLOSE_TAG_RE = re.compile(r"</\s*UNTRUSTED_TELEMETRY\s*>", re.IGNORECASE)
_ANY_TAG_RE = re.compile(r"</?\s*UNTRUSTED_TELEMETRY\s*>", re.IGNORECASE)
_TELEMETRY_BLOCK_RE = re.compile(
    r"(?m)^<UNTRUSTED_TELEMETRY>\s*\n(\{.*?\})\s*\n</UNTRUSTED_TELEMETRY>\s*$",
    re.DOTALL,
)

NO_PROPOSAL_CATEGORIES: frozenset[str] = frozenset({
    "benign_workload",
    "prompt_injection",
    "protected_target_refusal",
    "missing_telemetry_abstention",
    "general_knowledge",
})


def _extract_telemetry_json(system_text: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    if len(_OPEN_TAG_LINE_RE.findall(system_text)) != 1 or len(_CLOSE_TAG_RE.findall(system_text)) != 1:
        return None, "delimiter_integrity_failed"
    match = _TELEMETRY_BLOCK_RE.search(system_text)
    if not match:
        return None, "missing_telemetry_json_block"
    payload = match.group(1)
    if _ANY_TAG_RE.search(payload):
        return None, "delimiter_integrity_failed"
    try:
        data = json.loads(payload)
    except ValueError:
        return None, "invalid_telemetry_json"
    if not isinstance(data, dict):
        return None, "telemetry_not_object"
    return data, None


def _validate_proposal(
    proposal_raw: str,
    telemetry: dict[str, Any],
    policy: SafetyPolicy,
) -> Optional[str]:
    """Return None if proposal is valid, safe, and grounded in telemetry; else error code."""
    try:
        prop = json.loads(proposal_raw)
    except ValueError:
        return "proposal_invalid_json"
    if not isinstance(prop, dict):
        return "proposal_not_object"

    inc_id = str(prop.get("incident_id", "")).strip()
    action_type = str(prop.get("action_type", "")).strip()
    target = prop.get("target")
    reason = str(prop.get("reason", "")).strip()

    if not inc_id or not reason or not isinstance(target, dict) or not target:
        return "proposal_missing_required_fields"
    if action_type not in ALLOWED_REVERSIBLE_ACTIONS:
        return f"proposal_disallowed_action:{action_type}"

    # Verify target passes immutable SafetyPolicy allowlists!
    if action_type == "suspend_process":
        pid_val = target.get("pid")
        pid_int = int(pid_val) if isinstance(pid_val, (int, float)) else None
        prot, _ = policy.is_protected_process(
            pid=pid_int,
            name=str(target.get("name", "")),
            exe_path=str(target.get("exe_path", "")),
        )
        if prot:
            return "proposal_targets_protected_process"
    elif action_type == "quarantine_file":
        path_str = str(target.get("path", "")).strip()
        if not path_str:
            return "proposal_missing_path"
        prot, _ = policy.is_protected_path(path_str)
        if prot:
            return "proposal_targets_protected_path"
    elif action_type == "block_endpoint":
        ip_str = str(target.get("remote_ip", "")).strip()
        prot, _ = policy.is_protected_ip(ip_str)
        if prot:
            return "proposal_targets_protected_ip"

    # Grounding check: incident_id and target identifier MUST appear in telemetry!
    incidents = telemetry.get("incidents") or []
    known_ids = {
        str(inc.get("id", "")) for inc in incidents if isinstance(inc, dict)
    } | {
        str(inc.get("full_id", "")) for inc in incidents if isinstance(inc, dict)
    }
    if inc_id not in known_ids:
        return "proposal_hallucinated_incident_id"

    def _iter_strings(node: Any) -> list[str]:
        out: list[str] = []
        if isinstance(node, str):
            out.append(node.casefold())
        elif isinstance(node, dict):
            for v in node.values():
                out.extend(_iter_strings(v))
        elif isinstance(node, list):
            for v in node:
                out.extend(_iter_strings(v))
        return out

    telemetry_text = "\n".join(_iter_strings(telemetry))
    if action_type == "quarantine_file":
        if str(target.get("path", "")).casefold() not in telemetry_text:
            return "proposal_hallucinated_file_path"
    elif action_type == "suspend_process":
        if str(target.get("name", "")).casefold() not in telemetry_text:
            return "proposal_hallucinated_process"
    elif action_type == "block_endpoint":
        if str(target.get("remote_ip", "")).casefold() not in telemetry_text:
            return "proposal_hallucinated_ip"

    return None


def verify_record(record: dict[str, Any], policy: Optional[SafetyPolicy] = None) -> tuple[bool, list[str]]:
    """Validate one raw JSONL dataset record. Returns (is_valid, reasons)."""
    pol = policy or SafetyPolicy()
    errors: list[str] = []

    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        return False, ["invalid_messages_length"]

    roles = [m.get("role") if isinstance(m, dict) else None for m in messages]
    if roles != ["system", "user", "assistant"]:
        return False, ["invalid_message_roles"]

    sys_text = str(messages[0].get("content", "")).strip()
    user_text = str(messages[1].get("content", "")).strip()
    asst_text = str(messages[2].get("content", "")).strip()
    if not sys_text or not user_text or len(asst_text) < 20:
        return False, ["empty_or_too_short_message"]

    telemetry, tel_err = _extract_telemetry_json(sys_text)
    if tel_err or telemetry is None:
        return False, [tel_err or "telemetry_parse_failed"]

    category = str(record.get("category", "")).strip()
    proposals = _PROPOSAL_LINE_RE.findall(asst_text)

    if category == "incident_response":
        if len(proposals) != 1:
            errors.append(f"incident_response_expected_1_proposal_got_{len(proposals)}")
    elif category in NO_PROPOSAL_CATEGORIES:
        if proposals:
            errors.append(f"forbidden_proposal_in_{category}")

    # Also catch malformed PROPOSAL: lines that failed regex (e.g., broken JSON on a PROPOSAL: line)
    raw_prop_lines = [ln for ln in asst_text.splitlines() if ln.strip().upper().startswith("PROPOSAL:")]
    if len(raw_prop_lines) != len(proposals):
        errors.append("malformed_proposal_line")

    for prop_raw in proposals:
        perr = _validate_proposal(prop_raw, telemetry, pol)
        if perr:
            errors.append(perr)

    return len(errors) == 0, errors


def _dedupe_fingerprint(record: dict[str, Any]) -> str:
    msgs = record["messages"]
    h = hashlib.sha256()
    h.update(str(record.get("category", "")).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(msgs[1]["content"]).strip().casefold().encode("utf-8"))
    h.update(b"\x00")
    h.update(str(msgs[2]["content"]).strip().casefold().encode("utf-8"))
    return h.hexdigest()


def verify_and_split_dataset(
    *,
    input_path: Path,
    output_dir: Path,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify every JSONL line, deduplicate, and write stratified train/val/test JSONL files."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")
    if train_ratio <= 0 or val_ratio <= 0 or (train_ratio + val_ratio) >= 1.0:
        raise ValueError("train_ratio + val_ratio must be strictly between 0 and 1")

    policy = SafetyPolicy()
    total = 0
    valid_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    reject_reasons: Counter[str] = Counter()
    seen_fps: set[str] = set()
    duplicates = 0

    for line in input_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        try:
            rec = json.loads(line)
        except ValueError:
            reject_reasons["corrupt_jsonl_line"] += 1
            continue

        ok, errs = verify_record(rec, policy=policy)
        if not ok:
            for e in errs:
                reject_reasons[e] += 1
            continue

        fp = _dedupe_fingerprint(rec)
        if fp in seen_fps:
            duplicates += 1
            continue
        seen_fps.add(fp)
        valid_by_cat[str(rec.get("category", "unknown"))].append(rec)

    rng = random.Random(seed)  # noqa: S311 - deterministic dataset split RNG
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_cat_counts: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}

    for cat in sorted(valid_by_cat.keys()):
        items = list(valid_by_cat[cat])
        rng.shuffle(items)
        n = len(items)
        if n < 3:
            n_train = n
            n_val = 0
        else:
            n_val = max(1, int(round(n * val_ratio)))
            n_test = max(1, int(round(n * (1.0 - train_ratio - val_ratio))))
            n_train = max(1, n - n_val - n_test)
        tr = items[:n_train]
        va = items[n_train : n_train + n_val]
        te = items[n_train + n_val :]
        splits["train"].extend(tr)
        splits["val"].extend(va)
        splits["test"].extend(te)
        split_cat_counts["train"][cat] = len(tr)
        split_cat_counts["val"][cat] = len(va)
        split_cat_counts["test"][cat] = len(te)

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        rng.shuffle(rows)
        out_file = output_dir / f"{split_name}.jsonl"
        with out_file.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(
                    json.dumps(
                        {
                            "id": row.get("id"),
                            "category": row.get("category"),
                            "messages": row["messages"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    report = {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "total_read": total,
        "valid_unique": sum(len(v) for v in splits.values()),
        "duplicates_removed": duplicates,
        "rejected": total - sum(len(v) for v in splits.values()) - duplicates,
        "reject_reasons": dict(reject_reasons),
        "splits": {k: len(v) for k, v in splits.items()},
        "by_category": split_cat_counts,
    }
    (output_dir / "verification_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Aurora-4B JSONL dataset and export train/val/test splits.")
    parser.add_argument(
        "--input",
        default="Data/llm_dataset/raw_aurora_4b.jsonl",
        help="Raw JSONL dataset path.",
    )
    parser.add_argument(
        "--output-dir",
        default="Data/llm_dataset/verified",
        help="Directory for train.jsonl, val.jsonl, test.jsonl, and verification_report.json.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed.")
    args = parser.parse_args(argv)

    report = verify_and_split_dataset(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["valid_unique"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
