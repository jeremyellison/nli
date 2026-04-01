#!/usr/bin/env python3
"""
Compare baseline vs fine-tuned Ollama models on a locked JSONL test set.

Each line must be JSON with:
  - "messages": chat messages (same shape as SFT data), **or**
  - "user" (str) + optional "system" (str) for a single-turn prompt.

Reference command is taken from (in order):
  - top-level "reference_command" (str), **or**
  - last assistant message in "messages", parsed as JSON {"command": ...} (nli format).

Uses the same Ollama /api/generate shape as nli (system + prompt + options).

Example:

  python training/benchmark_ollama.py \\
    --test-file training/data/splits/test.jsonl \\
    --baseline-model qwen2.5-coder:7b-instruct \\
    --finetuned-model nli-qwen-finetuned \\
    --ollama-url http://localhost:11434 \\
    --temperature 0.1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cli.context import full_system_prompt  # noqa: E402
from cli.nli import parse_model_json_response  # noqa: E402

try:
    import requests
except ImportError:
    print("Install requests: pip install requests", file=sys.stderr)
    raise SystemExit(1)


def _normalize_cmd(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _reference_from_record(obj: dict) -> tuple[str, str, str | None]:
    """Returns (system, user_prompt, reference_command)."""
    if "reference_command" in obj and isinstance(obj["reference_command"], str):
        ref = obj["reference_command"]
        user = obj.get("user")
        if not isinstance(user, str):
            raise ValueError("reference_command requires string user when no messages")
        sys_p = obj.get("system")
        system = sys_p if isinstance(sys_p, str) else full_system_prompt()
        return system, user, ref

    msgs = obj.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("expected messages[] or user+reference_command")

    system = full_system_prompt()
    ref: str | None = None
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content", "")
        if not isinstance(content, str):
            content = str(content)
        if role == "system":
            system = content
        elif role == "assistant":
            parsed = parse_model_json_response(content)
            c = parsed.get("command")
            if isinstance(c, str) and c.strip():
                ref = c.strip()

    if ref is None:
        raise ValueError("could not derive reference_command from assistant message")

    # Rebuild user prompt like nli single-turn: all user content up to last assistant
    prompt_users = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        if m.get("role") != "user":
            continue
        prompt_users.append(m.get("content", ""))
    user_prompt = "\n\n".join(str(u) for u in prompt_users if u)

    return system, user_prompt, ref


def _generate(
    url: str,
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    num_predict: int,
) -> dict | None:
    payload = {
        "model": model,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }
    try:
        r = requests.post(f"{url.rstrip('/')}/api/generate", json=payload, timeout=180)
        r.raise_for_status()
    except (requests.RequestException, OSError) as e:
        print(f"HTTP error for model {model!r}: {e}", file=sys.stderr)
        return None
    raw = (r.json().get("response") or "").strip()
    return parse_model_json_response(raw)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", type=Path, required=True)
    ap.add_argument("--baseline-model", default="qwen2.5-coder:7b-instruct")
    ap.add_argument("--finetuned-model", required=True)
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--num-predict", type=int, default=256)
    ap.add_argument("--output-json", type=Path, default=None, help="write per-row results")
    args = ap.parse_args()

    if not args.test_file.is_file():
        print(f"Missing test file: {args.test_file}", file=sys.stderr)
        return 1

    rows: list[dict] = []
    with open(args.test_file, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Line {line_no}: JSON error: {e}", file=sys.stderr)
                return 1
            rows.append(obj)

    results: list[dict] = []
    base_hits = 0
    fine_hits = 0

    for i, obj in enumerate(rows):
        try:
            system, user_prompt, ref = _reference_from_record(obj)
        except ValueError as e:
            print(f"Row {i}: {e}", file=sys.stderr)
            return 1
        ref_n = _normalize_cmd(ref)

        b = _generate(
            args.ollama_url,
            args.baseline_model,
            system,
            user_prompt,
            args.temperature,
            args.num_predict,
        )
        f = _generate(
            args.ollama_url,
            args.finetuned_model,
            system,
            user_prompt,
            args.temperature,
            args.num_predict,
        )

        b_cmd = _normalize_cmd((b or {}).get("command") or "")
        f_cmd = _normalize_cmd((f or {}).get("command") or "")
        bh = b_cmd == ref_n
        fh = f_cmd == ref_n
        if bh:
            base_hits += 1
        if fh:
            fine_hits += 1

        results.append(
            {
                "index": i,
                "reference": ref_n,
                "baseline_command": b_cmd,
                "finetuned_command": f_cmd,
                "baseline_exact": bh,
                "finetuned_exact": fh,
            }
        )

    n = len(rows)
    print(f"Examples: {n}")
    print(
        f"Baseline {args.baseline_model!r} exact-match: {base_hits}/{n} "
        f"({100.0 * base_hits / n:.1f}%)"
    )
    print(
        f"Finetuned {args.finetuned_model!r} exact-match: {fine_hits}/{n} "
        f"({100.0 * fine_hits / n:.1f}%)"
    )

    if args.output_json:
        out = {
            "baseline_model": args.baseline_model,
            "finetuned_model": args.finetuned_model,
            "temperature": args.temperature,
            "num_predict": args.num_predict,
            "test_file": str(args.test_file),
            "rows": results,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as wf:
            json.dump(out, wf, indent=2)
        print(f"Wrote {args.output_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
