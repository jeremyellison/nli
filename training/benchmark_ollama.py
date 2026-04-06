#!/usr/bin/env python3
"""
Compare baseline vs one or more Ollama candidate models on a locked JSONL test set.

Each line must be JSON with:
  - "messages": chat messages (same shape as SFT data), **or**
  - "user" (str) + optional "system" (str) for a single-turn prompt.

Reference **command** and **explanation** (for full-json scoring):
  - From ``messages``: last assistant JSON with a non-empty ``command``; ``explanation`` from the same object.
  - From ``reference_command`` + ``user``: optional ``reference_explanation`` (str); if omitted, reference explanation is treated as empty (full match then requires an empty predicted explanation).

**Metrics** (whitespace-normalized string equality via the same normalizer as ``command``):
  - **Command**: primary accuracy — predicted ``command`` vs reference ``command``.
  - **Full**: both ``command`` and ``explanation`` match the reference pair.

Uses the same Ollama /api/generate shape as nli (system + prompt + options).

Progress: one row equals one full benchmark step (baseline + all ``--models`` calls).
When stderr is a TTY, shows a bar with elapsed time, row/s, and ETA — like TRL/HF
training when ``tqdm`` is installed; otherwise a stdlib ASCII bar on stderr.
Use ``--no-progress`` to disable.

**Latency**: per-call ``latency_s`` values are **client wall-clock time** around each
successful ``/api/generate`` HTTP request (network + Ollama inference); not token/s or
pure GPU time. Failed requests record ``null`` latency.

Example:

  python training/benchmark_ollama.py \\
    --test-file training/data/splits/test.jsonl \\
    --baseline-model qwen2.5-coder:7b-instruct \\
    --models nli-qwen-finetuned,my-other-model \\
    --ollama-url http://localhost:11434 \\
    --temperature 0.1
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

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


def _parse_models_csv(s: str) -> list[str]:
    return [p.strip() for p in s.split(",") if p.strip()]


def _format_hms(seconds: float) -> str:
    if seconds < 0 or seconds != seconds:  # NaN
        return "?"
    s = int(round(seconds))
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"


def _stderr_progress_update(done: int, total: int, t0: float, file=sys.stderr) -> None:
    """Single-line progress bar when tqdm is unavailable or disabled."""
    elapsed = time.perf_counter() - t0
    cols = max(40, shutil.get_terminal_size((100, 20)).columns)
    bar_w = max(10, min(36, cols - 52))
    frac = done / total if total else 1.0
    filled = int(bar_w * frac)
    bar = "#" * filled + "-" * (bar_w - filled)
    rate = done / elapsed if elapsed > 0 else 0.0
    rem = total - done
    eta_s = rem / rate if rate > 0 else float("nan")
    line = (
        f"\r[{bar}] {done}/{total} "
        f"{100.0 * frac:5.1f}% | {_format_hms(elapsed)} elapsed | "
        f"{rate:.2f} row/s | ETA {_format_hms(eta_s)}"
    )
    pad = max(0, cols - len(line) - 1)
    file.write(line + " " * pad)
    file.flush()


class _TqdmRowProgress:
    """tqdm bar (TRL-style) when stderr is a TTY and tqdm is installed."""

    def __init__(self, total: int) -> None:
        from tqdm import tqdm

        self._pbar = tqdm(
            total=total,
            desc="Benchmark",
            unit="row",
            file=sys.stderr,
            dynamic_ncols=True,
            mininterval=0.3,
            bar_format=(
                "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
                "[{elapsed}<{remaining}, {rate_fmt}{postfix}]"
            ),
        )

    def update(self, n: int = 1) -> None:
        self._pbar.update(n)

    def close(self) -> None:
        self._pbar.close()


def _make_row_progress(total: int, no_progress: bool):
    """
    Return (progress_obj, use_fallback_bar).
    progress_obj has update(n) and close(); use_fallback_bar means caller
    must call _stderr_progress_update each row and print a final newline.
    """
    if no_progress or not sys.stderr.isatty():
        return None, False
    try:
        return _TqdmRowProgress(total), False
    except ImportError:
        return None, True


def _normalize_cmd(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _pred_normalized(d: dict | None) -> tuple[str, str]:
    """Normalized (command, explanation) from a model parse dict."""
    if not d:
        return "", ""
    cmd = _normalize_cmd(d.get("command") or "")
    expl = d.get("explanation")
    expl_s = str(expl) if isinstance(expl, str) else ""
    return cmd, _normalize_cmd(expl_s)


def _reference_from_record(obj: dict) -> tuple[str, str, str, str]:
    """Returns (system, user_prompt, reference_command, reference_explanation)."""
    if "reference_command" in obj and isinstance(obj["reference_command"], str):
        ref = obj["reference_command"]
        user = obj.get("user")
        if not isinstance(user, str):
            raise ValueError("reference_command requires string user when no messages")
        sys_p = obj.get("system")
        system = sys_p if isinstance(sys_p, str) else full_system_prompt()
        rexp = obj.get("reference_explanation")
        ref_expl = rexp if isinstance(rexp, str) else ""
        return system, user, ref, ref_expl

    msgs = obj.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("expected messages[] or user+reference_command")

    system = full_system_prompt()
    ref: str | None = None
    ref_expl = ""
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
                e = parsed.get("explanation")
                ref_expl = str(e) if isinstance(e, str) else ""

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

    return system, user_prompt, ref, ref_expl


def _timing_stats(samples: list[float | None]) -> dict[str, Any] | None:
    """Aggregate mean/total/min/max from successful (non-None) latencies only."""
    vals = [x for x in samples if x is not None]
    if not vals:
        return None
    return {
        "mean_s": sum(vals) / len(vals),
        "total_s": sum(vals),
        "min_s": min(vals),
        "max_s": max(vals),
        "count": len(vals),
    }


def _generate(
    url: str,
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    num_predict: int,
) -> tuple[dict | None, float | None]:
    payload = {
        "model": model,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }
    try:
        t_req = time.perf_counter()
        r = requests.post(f"{url.rstrip('/')}/api/generate", json=payload, timeout=180)
        r.raise_for_status()
        latency_s = time.perf_counter() - t_req
    except (requests.RequestException, OSError) as e:
        print(f"HTTP error for model {model!r}: {e}", file=sys.stderr)
        return None, None
    raw = (r.json().get("response") or "").strip()
    return parse_model_json_response(raw), latency_s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-file", type=Path, required=True)
    ap.add_argument("--baseline-model", default="qwen2.5-coder:7b-instruct")
    ap.add_argument(
        "--models",
        required=True,
        help="Comma-separated Ollama model names to compare to the baseline (e.g. nli-a,nli-b)",
    )
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--num-predict", type=int, default=256)
    ap.add_argument("--output-json", type=Path, default=None, help="write per-row results")
    ap.add_argument(
        "--no-progress",
        action="store_true",
        help="disable the progress bar (default: show when stderr is a TTY)",
    )
    args = ap.parse_args()

    models = _parse_models_csv(args.models)
    if not models:
        print("--models must list at least one non-empty model name", file=sys.stderr)
        return 1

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

    if not rows:
        print("No examples in test file.", file=sys.stderr)
        return 1

    n = len(rows)
    progress, fallback_bar = _make_row_progress(n, args.no_progress)
    t0 = time.perf_counter()

    results: list[dict] = []
    base_cmd_hits = 0
    base_full_hits = 0
    candidate_cmd_hits = {m: 0 for m in models}
    candidate_full_hits = {m: 0 for m in models}
    baseline_latencies: list[float | None] = []
    candidate_latencies: dict[str, list[float | None]] = {m: [] for m in models}

    try:
        for i, obj in enumerate(rows):
            try:
                system, user_prompt, ref_cmd, ref_expl = _reference_from_record(obj)
            except ValueError as e:
                print(f"Row {i}: {e}", file=sys.stderr)
                return 1
            ref_cmd_n = _normalize_cmd(ref_cmd)
            ref_exp_n = _normalize_cmd(ref_expl)

            b, b_lat = _generate(
                args.ollama_url,
                args.baseline_model,
                system,
                user_prompt,
                args.temperature,
                args.num_predict,
            )
            baseline_latencies.append(b_lat)

            b_cmd, b_expl = _pred_normalized(b)
            bh_cmd = b_cmd == ref_cmd_n
            bh_full = bh_cmd and b_expl == ref_exp_n
            if bh_cmd:
                base_cmd_hits += 1
            if bh_full:
                base_full_hits += 1

            candidates: dict[str, dict] = {}
            for m in models:
                resp, lat = _generate(
                    args.ollama_url,
                    m,
                    system,
                    user_prompt,
                    args.temperature,
                    args.num_predict,
                )
                candidate_latencies[m].append(lat)
                cmd, expl = _pred_normalized(resp)
                ch_cmd = cmd == ref_cmd_n
                ch_full = ch_cmd and expl == ref_exp_n
                if ch_cmd:
                    candidate_cmd_hits[m] += 1
                if ch_full:
                    candidate_full_hits[m] += 1
                candidates[m] = {
                    "command": cmd,
                    "explanation": expl,
                    "command_exact": ch_cmd,
                    "full_exact": ch_full,
                    "latency_s": lat,
                }

            results.append(
                {
                    "index": i,
                    "reference": ref_cmd_n,
                    "reference_explanation": ref_exp_n,
                    "baseline_command": b_cmd,
                    "baseline_explanation": b_expl,
                    "baseline_command_exact": bh_cmd,
                    "baseline_full_exact": bh_full,
                    "baseline_latency_s": b_lat,
                    "candidates": candidates,
                }
            )

            done = i + 1
            if progress is not None:
                progress.update(1)
            elif fallback_bar:
                _stderr_progress_update(done, n, t0)
    finally:
        if progress is not None:
            progress.close()
        elif fallback_bar:
            print(file=sys.stderr)

    print(f"Examples: {n}")
    print(
        f"Baseline {args.baseline_model!r} command exact-match: {base_cmd_hits}/{n} "
        f"({100.0 * base_cmd_hits / n:.1f}%)"
    )
    print(
        f"Baseline {args.baseline_model!r} full (command+explanation) exact-match: "
        f"{base_full_hits}/{n} ({100.0 * base_full_hits / n:.1f}%)"
    )
    for m in models:
        ch = candidate_cmd_hits[m]
        fh = candidate_full_hits[m]
        d_cmd = ch - base_cmd_hits
        d_full = fh - base_full_hits
        d_cmd_s = f"+{d_cmd}" if d_cmd > 0 else str(d_cmd)
        d_full_s = f"+{d_full}" if d_full > 0 else str(d_full)
        print(
            f"Model {m!r} command exact-match: {ch}/{n} ({100.0 * ch / n:.1f}%) "
            f"({d_cmd_s} vs baseline)"
        )
        print(
            f"Model {m!r} full exact-match: {fh}/{n} ({100.0 * fh / n:.1f}%) "
            f"({d_full_s} vs baseline)"
        )

    base_stats = _timing_stats(baseline_latencies)
    print()
    print("Timing (successful HTTP calls only; seconds per /api/generate):")
    if base_stats:
        print(
            f"Baseline {args.baseline_model!r}: mean={base_stats['mean_s']:.3f}s "
            f"total={base_stats['total_s']:.3f}s min={base_stats['min_s']:.3f}s "
            f"max={base_stats['max_s']:.3f}s (n={base_stats['count']})"
        )
    else:
        print(f"Baseline {args.baseline_model!r}: no successful latency samples")
    for m in models:
        st = _timing_stats(candidate_latencies[m])
        if st:
            print(
                f"Model {m!r}: mean={st['mean_s']:.3f}s total={st['total_s']:.3f}s "
                f"min={st['min_s']:.3f}s max={st['max_s']:.3f}s (n={st['count']})"
            )
        else:
            print(f"Model {m!r}: no successful latency samples")

    timing_json: dict[str, Any] = {}
    if base_stats:
        timing_json["baseline_model"] = base_stats
    models_timing: dict[str, Any] = {}
    for m in models:
        st = _timing_stats(candidate_latencies[m])
        if st:
            models_timing[m] = st
    if models_timing:
        timing_json["models"] = models_timing

    if args.output_json:
        out = {
            "baseline_model": args.baseline_model,
            "models": models,
            "temperature": args.temperature,
            "num_predict": args.num_predict,
            "test_file": str(args.test_file),
            "rows": results,
            "timing": timing_json,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as wf:
            json.dump(out, wf, indent=2)
        print(f"Wrote {args.output_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
