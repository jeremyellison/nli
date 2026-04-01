#!/usr/bin/env python3
"""
LoRA supervised fine-tuning for Qwen2.5-Coder-7B-Instruct (JSONL with messages[]).

**Device selection (auto-detected if --device auto):**

- **CUDA**: 4-bit QLoRA via bitsandbytes (smaller VRAM; typical NVIDIA setup).
- **MPS (Apple Silicon)**: fp16 full weights + LoRA adapters on Metal. A 7B fp16
  checkpoint is ~14GB; with batch size 1, gradient checkpointing, and 64GB RAM
  (e.g. M1 Max) this is a practical setup. Training is slower than on a desktop GPU.

Install (see pyproject optional-dependencies ``train``):

  pip install '.[train]'

Example (Mac):

  python training/train_lora.py \\
    --train-file training/data/splits/train.jsonl \\
    --val-file training/data/splits/val.jsonl \\
    --output-dir training/outputs/lora_nli \\
    --epochs 2 --grad-accum 4 --max-seq-length 1024

Use a shorter ``--max-seq-length`` on Mac if you hit memory pressure.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"


def _pick_device(arg: str) -> str:
    """Return 'cuda', 'mps', or 'cpu'."""
    import torch

    if arg != "auto":
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _drop_non_message_columns(ds):
    keep = "messages"
    remove = [c for c in ds.column_names if c != keep]
    return ds.remove_columns(remove) if remove else ds


def _sft_config_seq_length_kw(sft_config_cls, max_seq_length: int) -> dict:
    """TRL versions differ: SFTConfig may take max_length or max_seq_length."""
    params = inspect.signature(sft_config_cls.__init__).parameters
    if "max_length" in params:
        return {"max_length": max_seq_length}
    if "max_seq_length" in params:
        return {"max_seq_length": max_seq_length}
    return {"max_length": max_seq_length}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--val-file", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=Path("training/outputs/lora_run"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="Training device (default: auto — cuda, else mps, else cpu)",
    )
    args = ap.parse_args()

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as e:
        print(f"Missing dependency: {e}\nInstall with: pip install '.[train]'", file=sys.stderr)
        return 1

    seq_len_kw = _sft_config_seq_length_kw(SFTConfig, args.max_seq_length)

    device = _pick_device(args.device)
    if args.device == "cuda" and device != "cuda":
        print("CUDA requested but not available.", file=sys.stderr)
        return 1
    if args.device == "mps" and device != "mps":
        print("MPS requested but not available.", file=sys.stderr)
        return 1

    if device == "cpu":
        print(
            "Warning: training 7B on CPU will be extremely slow. Prefer --device mps on Apple Silicon.",
            file=sys.stderr,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model_id!r} (device={device}) …")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if device == "cuda":
        from transformers import BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    elif device == "mps":
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        model = model.to("mps")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=torch.float32,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )

    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    train_ds = load_dataset("json", data_files=str(args.train_file), split="train")
    train_ds = _drop_non_message_columns(train_ds)

    eval_ds = None
    if args.val_file is not None and args.val_file.is_file():
        eval_ds = load_dataset("json", data_files=str(args.val_file), split="train")
        eval_ds = _drop_non_message_columns(eval_ds)

    def add_text(batch: dict) -> dict:
        texts = []
        for msgs in batch["messages"]:
            t = tokenizer.apply_chat_template(msgs, tokenize=False)
            eos = tokenizer.eos_token or ""
            if eos and not t.endswith(eos):
                t = t + eos
            texts.append(t)
        return {"text": texts}

    train_ds = train_ds.map(
        add_text,
        batched=True,
        remove_columns=train_ds.column_names,
    )
    if eval_ds is not None:
        eval_ds = eval_ds.map(
            add_text,
            batched=True,
            remove_columns=eval_ds.column_names,
        )

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    if device == "cuda":
        use_bf16 = True
        use_fp16 = False
        optim = "paged_adamw_8bit"
    elif device == "mps":
        use_bf16 = False
        use_fp16 = True
        optim = "adamw_torch"
    else:
        use_bf16 = False
        use_fp16 = False
        optim = "adamw_torch"

    train_kw: dict = dict(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        logging_steps=5,
        save_strategy="epoch",
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=True,
        optim=optim,
        seed=args.seed,
        report_to="none",
    )
    if eval_ds is not None:
        train_kw["per_device_eval_batch_size"] = args.batch_size
        train_kw["eval_strategy"] = "epoch"
        train_kw["load_best_model_at_end"] = True
        train_kw["metric_for_best_model"] = "eval_loss"
        train_kw["greater_is_better"] = False

    sft_kw: dict = dict(
        **seq_len_kw,
        dataset_text_field="text",
        packing=False,
    )

    training_args = SFTConfig(**train_kw, **sft_kw)

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        peft_config=peft_config,
        processing_class=tokenizer,
    )
    if eval_ds is not None:
        trainer_kwargs["eval_dataset"] = eval_ds

    try:
        trainer = SFTTrainer(**trainer_kwargs)
    except TypeError:
        trainer_kwargs.pop("processing_class", None)
        trainer_kwargs["tokenizer"] = tokenizer
        trainer = SFTTrainer(**trainer_kwargs)

    trainer.train()
    adapter_dir = args.output_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved LoRA adapter and tokenizer to {adapter_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
