#!/usr/bin/env python3
"""
Convert a CSV of labeled shell examples into JSONL for LoRA training (messages + scenario_id).

Expected columns (header row, case-insensitive; extra spaces ignored):

  id, user input, command, explanation

Aliases accepted:

  - ``user input`` / ``user_input`` / ``userinput``
  - ``id`` / ``scenario_id`` (stored as scenario_id in JSONL)

Each CSV row becomes one JSON line with the same shape as ``build_sample_dataset.py``:
system prompt from ``cli.context.SYSTEM_PROMPT``, user message, assistant JSON
``{"command":..., "explanation":...}``.

Usage:

  python training/csv_to_sft_jsonl.py --input mydata.csv --output training/data/from_csv.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cli.context import SYSTEM_PROMPT  # noqa: E402


def _norm_key(s: str) -> str:
    return re.sub(r"\s+", "_", s.strip().lower())


def _build_header_map(fieldnames: list[str] | None) -> dict[str, str]:
    """Map normalized header -> original column name in the CSV."""
    if not fieldnames:
        raise ValueError("CSV has no header row")
    m: dict[str, str] = {}
    for raw in fieldnames:
        if raw is None:
            continue
        key = _norm_key(str(raw))
        m[key] = raw
    return m


def _col(hmap: dict[str, str], *candidates: str) -> str:
    for c in candidates:
        k = _norm_key(c)
        if k in hmap:
            return hmap[k]
    raise KeyError(candidates[0])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="Source CSV path")
    ap.add_argument("--output", type=Path, required=True, help="Destination JSONL path")
    args = ap.parse_args()

    if not args.input.is_file():
        print(f"Input not found: {args.input}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with open(args.input, newline="", encoding="utf-8-sig") as cf:
        reader = csv.DictReader(cf)
        hmap = _build_header_map(reader.fieldnames)

        try:
            c_id = _col(hmap, "id", "scenario_id")
            c_user = _col(hmap, "user input", "user_input", "userinput")
            c_cmd = _col(hmap, "command")
            c_expl = _col(hmap, "explanation")
        except KeyError as e:
            print(
                f"Missing required column (need id, user input, command, explanation). "
                f"Found headers: {reader.fieldnames!r}",
                file=sys.stderr,
            )
            return 1

        with open(args.output, "w", encoding="utf-8") as out:
            for row in reader:
                if row is None:
                    continue
                sid = (row.get(c_id) or "").strip()
                user = (row.get(c_user) or "").strip()
                cmd = (row.get(c_cmd) or "").strip()
                expl = (row.get(c_expl) or "").strip()
                if not sid or not user or not cmd:
                    continue
                assistant = json.dumps(
                    {"command": cmd, "explanation": expl},
                    ensure_ascii=False,
                )
                obj = {
                    "scenario_id": sid,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": assistant},
                    ],
                }
                out.write(json.dumps(obj, ensure_ascii=False) + "\n")
                n += 1

    print(f"Wrote {n} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
