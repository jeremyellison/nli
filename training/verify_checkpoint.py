#!/usr/bin/env python3
"""
Verify Hugging Face Qwen2.5-Coder-7B-Instruct tokenizer and chat template.

Downloads tokenizer metadata from the Hub (small) so you can confirm training
will use the same formatting as the instruct model.

Usage:
  pip install '.[train]'
  python training/verify_checkpoint.py
  python training/verify_checkpoint.py --model-id Qwen/Qwen2.5-Coder-7B-Instruct
"""

from __future__ import annotations

import argparse
import sys


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model id (default: %(default)s)",
    )
    args = parser.parse_args()

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print(
            "Install training extras: pip install '.[train]'",
            file=sys.stderr,
        )
        return 1

    print(f"Loading tokenizer for {args.model_id!r} …")
    tok = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=True,
    )

    if not getattr(tok, "chat_template", None):
        print("ERROR: tokenizer has no chat_template.", file=sys.stderr)
        return 1

    sample = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Say OK."},
        {"role": "assistant", "content": "OK."},
    ]
    rendered = tok.apply_chat_template(
        sample,
        tokenize=False,
        add_generation_prompt=False,
    )
    print("chat_template: OK (present)")
    print("--- sample apply_chat_template (first 400 chars) ---")
    print(rendered[:400] + ("…" if len(rendered) > 400 else ""))
    print("---")
    print("verify_checkpoint: success")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
