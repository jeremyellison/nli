#!/usr/bin/env python3
"""
Split JSONL SFT data into train / validation / test by scenario_id (no leakage).

Input lines must be JSON objects with:
  - "scenario_id" (str): logical bucket; all rows with the same id land in the same split.
  - "messages" (list): chat messages for SFT.

Optional:
  - any other keys are preserved in output files.

Usage:
  python training/split_dataset.py \\
    --input training/data/sft_examples.jsonl \\
    --out-dir training/data/splits \\
    --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 \\
    --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def load_by_scenario(path: Path) -> dict[str, list[dict]]:
    by_s: dict[str, list[dict]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"{path}:{line_no}: JSON error: {e}", file=sys.stderr)
                raise SystemExit(1) from e
            sid = obj.get("scenario_id")
            if not isinstance(sid, str) or not sid.strip():
                print(
                    f"{path}:{line_no}: missing string scenario_id",
                    file=sys.stderr,
                )
                raise SystemExit(1)
            msgs = obj.get("messages")
            if not isinstance(msgs, list) or not msgs:
                print(
                    f"{path}:{line_no}: messages must be non-empty list",
                    file=sys.stderr,
                )
                raise SystemExit(1)
            by_s[sid.strip()].append(obj)
    return dict(by_s)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--test-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    total_r = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_r - 1.0) > 1e-6:
        print(
            f"train+val+test ratios must sum to 1.0 (got {total_r})",
            file=sys.stderr,
        )
        return 1

    by_s = load_by_scenario(args.input)
    scenario_ids = sorted(by_s.keys())
    rng = random.Random(args.seed)
    rng.shuffle(scenario_ids)

    n = len(scenario_ids)
    n_train = int(round(n * args.train_ratio))
    n_val = int(round(n * args.val_ratio))
    # assign remainder to test
    n_train = min(n_train, n)
    n_val = min(n_val, n - n_train)
    n_test = n - n_train - n_val

    train_ids = set(scenario_ids[:n_train])
    val_ids = set(scenario_ids[n_train : n_train + n_val])
    test_ids = set(scenario_ids[n_train + n_val :])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": args.out_dir / "train.jsonl",
        "val": args.out_dir / "val.jsonl",
        "test": args.out_dir / "test.jsonl",
    }
    counts = {"train": 0, "val": 0, "test": 0}

    def write_split(rows: list[dict], name: str) -> None:
        with open(paths[name], "a", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[name] += 1

    # truncate outputs
    for p in paths.values():
        p.write_text("", encoding="utf-8")

    for sid, rows in by_s.items():
        if sid in train_ids:
            write_split(rows, "train")
        elif sid in val_ids:
            write_split(rows, "val")
        elif sid in test_ids:
            write_split(rows, "test")
        else:
            assert False, sid

    print(
        f"Scenarios: total={n} train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}"
    )
    print(
        f"Rows written: train={counts['train']} val={counts['val']} test={counts['test']}"
    )
    for name, p in paths.items():
        print(f"  {name}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
