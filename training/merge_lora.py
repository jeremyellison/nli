#!/usr/bin/env python3
"""
Merge a PEFT LoRA adapter into the base Qwen2.5-Coder-7B-Instruct weights (FP16/BF16).

Use after training/outputs/.../adapter. Writes merged safetensors for Hugging Face inference
or for downstream GGUF conversion (llama.cpp).

On **non-CUDA** systems, the base model is loaded in **full** on CPU or MPS (no ``device_map="auto"``),
so Accelerate does not offload layers to disk / meta tensors — that avoids PEFT/Accelerate errors
when attaching LoRA (e.g. ``get_balanced_memory`` / unhashable ``set`` on Apple Silicon).

Install: pip install '.[train]'

Example:

  python training/merge_lora.py \\
    --base-model Qwen/Qwen2.5-Coder-7B-Instruct \\
    --adapter-dir training/outputs/lora_nli/adapter \\
    --output-dir training/outputs/lora_nli_merged

  # Optional: merge on GPU (CUDA) or Metal (MPS); default ``auto`` uses CUDA if available, else CPU.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

DEFAULT_BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"


def _from_pretrained_kwargs(model_cls, *, dtype, device_map):
    """Transformers 5+ prefers ``dtype``; older versions use ``torch_dtype``."""
    sig = inspect.signature(model_cls.from_pretrained)
    kw: dict = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    if device_map is not None:
        kw["device_map"] = device_map
    if "dtype" in sig.parameters:
        kw["dtype"] = dtype
    else:
        kw["torch_dtype"] = dtype
    return kw


def _resolve_merge_device(arg: str):
    """
    Returns (logical_name, device_map, dtype).
    logical_name is for messages; device_map None means load on default device (CPU).
    """
    import torch

    if arg == "auto":
        if torch.cuda.is_available():
            return "cuda", "auto", torch.bfloat16
        # Full CPU load — no accelerate "auto" offload (fixes PEFT merge on Mac).
        return "cpu", None, torch.float16
    if arg == "cuda":
        if not torch.cuda.is_available():
            print("CUDA requested but not available.", file=sys.stderr)
            raise SystemExit(1)
        return "cuda", "auto", torch.bfloat16
    if arg == "cpu":
        return "cpu", None, torch.float16
    if arg == "mps":
        if not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available():
            print("MPS requested but not available.", file=sys.stderr)
            raise SystemExit(1)
        return "mps", {"": "mps"}, torch.float16
    print(f"Unknown --device {arg!r}", file=sys.stderr)
    raise SystemExit(1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default=DEFAULT_BASE)
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu", "mps"),
        default="auto",
        help=(
            "Where to load the base model: "
            "auto = CUDA with device_map=auto if available, else full CPU fp16; "
            "cuda / cpu / mps = force that device (see script docstring)."
        ),
    )
    args = ap.parse_args()

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        print(f"Missing dependency: {e}\nInstall with: pip install '.[train]'", file=sys.stderr)
        return 1

    if not args.adapter_dir.is_dir():
        print(f"Adapter dir not found: {args.adapter_dir}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)

    logical, device_map, dtype = _resolve_merge_device(args.device)
    load_kw = _from_pretrained_kwargs(
        AutoModelForCausalLM,
        dtype=dtype,
        device_map=device_map,
    )

    print(f"Loading base {args.base_model!r} (device={logical}, dtype={dtype}) …")
    base = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kw)
    print(f"Loading adapter from {args.adapter_dir} …")
    model = PeftModel.from_pretrained(base, str(args.adapter_dir))
    print("Merging and unloading adapter …")
    merged = model.merge_and_unload()
    merged.save_pretrained(str(args.output_dir), safe_serialization=True)

    tok_src = args.adapter_dir
    try:
        AutoTokenizer.from_pretrained(str(tok_src), trust_remote_code=True).save_pretrained(
            str(args.output_dir)
        )
    except OSError:
        AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True).save_pretrained(
            str(args.output_dir)
        )

    print(f"Merged model saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
