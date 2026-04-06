# Training a custom Qwen2.5-Coder 7B (nli-style)

This guide covers post-training the same model family as Ollama’s `qwen2.5-coder:7b-instruct` using **LoRA** (and optional 4-bit **QLoRA** on NVIDIA GPUs). Training uses Hugging Face weights [`Qwen/Qwen2.5-Coder-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct), which matches the Ollama model family.

## Prerequisites

- Python 3.10+
- Enough RAM / VRAM for a 7B model (see [Hardware](#hardware) below)
- [Hugging Face](https://huggingface.co/) access for downloading the base model (set `HF_TOKEN` if you hit rate limits)

### Install training dependencies

From the repository root:

```bash
pip install torch transformers trl peft accelerate datasets
```

On **NVIDIA + CUDA**, also install **bitsandbytes** for 4-bit QLoRA:

```bash
pip install bitsandbytes
```

On **Apple Silicon (MPS)**, you do **not** need bitsandbytes; training uses fp16 LoRA on Metal (see [Apple Silicon](#apple-silicon-mps)).

Optional: if a `[train]` extra is defined in `pyproject.toml`, use:

```bash
pip install '.[train]'
```

## Data formats

### CSV → training JSONL

Put your labeled data in a CSV with **exactly these columns** (header row):

| id | user input | command | explanation |
|----|------------|-----------|-------------|

- **id** — Scenario / bucket id (string). Rows that share the same `id` are kept together when splitting (no train/val leakage across paraphrases of the same scenario). You can also name the column **`scenario_id`**.
- **user input** — Natural language request (what the user would type in nli). Underscores in the header are OK: `user_input`.
- **command** — Target shell command (JSON-escaped automatically).
- **explanation** — Short rationale (matches nli’s JSON `explanation` field).

Example CSV:

```csv
id,user input,command,explanation
docker_ps,list running containers,docker ps,Lists running containers.
docker_ps,show active docker containers,docker ps,Same intent; canonical command.
find_big,find files over 200MB here,find . -type f -size +200M,Recursive size filter.
```

A copy of this example lives at [`training/data/example_import.csv`](training/data/example_import.csv).

Convert to JSONL (still aligned with `cli.context.SYSTEM_PROMPT`):

```bash
python training/csv_to_sft_jsonl.py \
  --input training/data/example_import.csv \
  --output training/data/from_csv.jsonl
```

The output is one JSON object per line: `scenario_id` + `messages` (`system` / `user` / `assistant`), where the assistant content is JSON `{"command":"...","explanation":"..."}`.

### Split into train / validation / test

Splits are **by `scenario_id`**, so every row with the same `id` from the CSV lands in **one** split only.

```bash
python training/split_dataset.py \
  --input training/data/from_csv.jsonl \
  --out-dir training/data/splits \
  --train-ratio 0.8 \
  --val-ratio 0.1 \
  --test-ratio 0.1 \
  --seed 42
```

This writes:

- `training/data/splits/train.jsonl`
- `training/data/splits/val.jsonl`
- `training/data/splits/test.jsonl`

Use **train** for optimization, **val** for monitoring / early stopping, and **test** only for final comparison with the baseline (do not tune on the test set).

## Verify tokenizer / chat template

Confirms the Qwen instruct tokenizer has a `chat_template` (required for correct SFT formatting):

```bash
python training/verify_checkpoint.py
# optional:
python training/verify_checkpoint.py --model-id Qwen/Qwen2.5-Coder-7B-Instruct
```

## Train (LoRA / QLoRA)

```bash
python training/train_lora.py \
  --train-file training/data/splits/train.jsonl \
  --val-file training/data/splits/val.jsonl \
  --output-dir training/outputs/lora_run \
  --epochs 2 \
  --grad-accum 8 \
  --max-seq-length 2048
```

Useful flags:

| Flag | Meaning |
|------|--------|
| `--device auto` | Default: CUDA if available, else MPS, else CPU |
| `--device mps` | Force Apple Metal |
| `--device cuda` | Force NVIDIA (4-bit QLoRA + 8-bit Adam) |
| `--batch-size` | Often `1` on consumer hardware |
| `--grad-accum` | Effective batch = batch-size × grad-accum |
| `--max-seq-length` | Lower (e.g. `1024`) if you run out of memory |

Adapter output:

- `training/outputs/lora_run/adapter/` — LoRA weights + tokenizer files

### Hardware

- **NVIDIA + CUDA**: 4-bit QLoRA; a 24GB-class GPU is a common comfortable target.
- **Apple Silicon (M1/M2/M3, 64GB unified memory)**: fp16 full weights + LoRA on **MPS**; use `--device mps` if needed. Prefer moderate `--max-seq-length` if memory is tight.
- **CPU**: supported but impractical for 7B except tiny smoke tests.

## Merge adapter into full weights

Produces a standard Hugging Face model folder (for inference, GGUF conversion, etc.):

```bash
python training/merge_lora.py \
  --base-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --adapter-dir training/outputs/lora_run/adapter \
  --output-dir training/outputs/lora_merged
```

On Mac, **`--device auto`** loads the full base model on **CPU** in fp16 (no disk offload). If you hit Accelerate/PEFT errors about ``get_balanced_memory`` or **meta** parameters, avoid ``device_map="auto"`` on non-CUDA — use the default or ``--device cpu`` / ``--device mps`` explicitly.

```bash
python training/merge_lora.py ... --device cpu
```

## Ollama (optional)

Ollama loads **GGUF** files, not raw Hugging Face folders. Flow: **merged HF model** → **GGUF** (llama.cpp) → **Modelfile** → **`ollama create`**. Keep `ollama serve` running (default `http://localhost:11434`).

### 1. Python environment for llama.cpp

Use a **separate** virtualenv for llama.cpp’s `requirements.txt` (not necessarily the nli `.venv`).

- Prefer **Python 3.11 or 3.12**. On **Python 3.14**, upstream pins such as `torch~=2.6.0` may not resolve; if `pip install -r requirements.txt` fails, use a 3.12 venv or relax the torch pin per llama.cpp issues.

```bash
cd /path/to/llama.cpp
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

### 2. Copy tokenizer files into `lora_merged`

`merge_lora.py` may not save every file **convert_hf_to_gguf.py** expects (notably **`tokenizer.model`**). Copy tokenizer-related files from your Hugging Face cache for **`Qwen/Qwen2.5-Coder-7B-Instruct`** into **`training/outputs/lora_merged/`** before converting.

Example (adjust the snapshot hash to match your cache):

```bash
SNAP=~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/<commit-hash>
SNAP=~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242

# #special tokens may not exist, seems to be ok.
cp "$SNAP"/tokenizer* "$SNAP"/special_tokens_map.json \
  ../nli/training/outputs/lora_merged/
cp "$SNAP"/vocab.json "$SNAP"/merges.txt \
  ../nli/training/outputs/lora_merged/
```

Confirm **`tokenizer.model`** exists in `lora_merged` if the converter requires SentencePiece.

Alternatively download tokenizer-only artifacts:

```bash
huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct \
  --local-dir /tmp/qwen25-tokenizer --include "tokenizer*"
# then copy into training/outputs/lora_merged/
```

### 3. Convert merged HF → GGUF

From the **llama.cpp** repo root (with its venv activated):

```bash
python convert_hf_to_gguf.py \
  ../nli/training/outputs/lora_merged \
  --outfile ../nli/training/outputs/lora_merged-f16.gguf
```

If **`AutoTokenizer`** errors appear during **Set model tokenizer**, align **`transformers`** with llama.cpp’s requirements (often `transformers>=4.43,<5`).

### 4. (Optional) Quantize for smaller size

Many Ollama workflows use **Q4_K_M**. After building llama.cpp:

```bash
./build/bin/llama-quantize \
  ../nli/training/outputs/lora_merged-f16.gguf \
  ../nli/training/outputs/lora_merged-Q4_K_M.gguf \
  Q4_K_M
```

Binary name or path may differ; use the `llama-quantize` (or `quantize`) your build produced.

### 5. Modelfile

Copy [`training/Modelfile.example`](training/Modelfile.example) next to your `.gguf` (or use absolute paths). Edit:

- **`FROM`** — path to your **quantized or F16** GGUF (e.g. `./lora_merged-f16.gguf` or `./lora_merged-Q4_K_M.gguf`).
- **`PARAMETER num_ctx`** — start with **4096** or **8192** if full context is too heavy for RAM.
- **`SYSTEM`** — For **nli**, align with [`cli/context.py`](cli/context.py) `SYSTEM_PROMPT` (JSON with **`command`** and **`explanation`**). A mismatched system prompt at inference vs training hurts quality.
- **`TEMPLATE`** — **Required** for **`/api/generate`** with `system` + `prompt` to behave like the stock instruct model. The example file includes the same **`TEMPLATE`** as **`qwen2.5-coder:7b-instruct`** (ChatML / tools). Without it, Ollama may only tokenize the short user line (**`prompt_eval_count` ~4**). Export anytime with `ollama show qwen2.5-coder:7b-instruct --template`. See **[README.md](README.md) § Fine-tuned model in Ollama**.

For a **smoke test** without nli formatting, use a minimal Modelfile (`FROM` only + modest `num_ctx`) and create a second tag (e.g. `my-nli-model-smoke`).

### 6. Install the model in Ollama

```bash
cd /path/to/where/Modelfile/and/gguf/live
ollama create my-nli-model -f Modelfile
ollama list
```

Quick checks:

```bash
ollama run my-nli-model "Say OK"
curl -s http://localhost:11434/api/generate -d '{"model":"my-nli-model","prompt":"Say OK","stream":false}'
```

### 7. Troubleshooting Ollama

| Issue | What to try |
|-------|-------------|
| **`model '…' not found`** | Run `ollama create <name> -f Modelfile` for that exact name, or use a name from `ollama list`. |
| **Empty or odd output** | Use **`/api/chat`** with `messages` (system + user) to match nli; raw `prompt` alone may not match training. |
| **Fragment / non-JSON replies** | Set **SYSTEM** in the Modelfile to the same JSON contract as training; test with [`benchmark_ollama.py`](training/benchmark_ollama.py) which mirrors nli’s API. |
| **`prompt_eval_count` tiny (~4) vs ~150+ for stock model** | Add **`TEMPLATE`** from `ollama show qwen2.5-coder:7b-instruct --template` (see [`training/Modelfile.example`](training/Modelfile.example) and README). |
| **Convert fails on tokenizer** | Copy tokenizer files from the Hub snapshot into `lora_merged` (step 2). **`Qwen2.5-Coder`** may ship **`tokenizer.json`** only (no **`tokenizer.model`**). |

Example **chat** request (closer to nli; system text matches [`Modelfile.example`](training/Modelfile.example) / `SYSTEM_PROMPT` in [`cli/context.py`](cli/context.py)):

```bash
curl -s http://localhost:11434/api/chat -d '{
  "model": "my-nli-model",
  "messages": [
    {"role": "system", "content": "You are a CLI command translator. Convert the natural language request into a shell command. Respond with a JSON object containing \"command\" and \"explanation\". No markdown, no backticks."},
    {"role": "user", "content": "list files in this directory"}
  ],
  "stream": false
}'
```

Use the **exact** system prompt string from your training data for best results.

## Benchmark: baseline vs candidate models

Uses the same Ollama `/api/generate` shape as nli (system + prompt + temperature / `num_predict`). Point `--test-file` at your **held-out** split (e.g. `test.jsonl`). Pass one or more Ollama model names as a comma-separated `--models` list; each is scored against the same baseline.

```bash
python training/benchmark_ollama.py \
  --test-file training/data/splits/test.jsonl \
  --baseline-model qwen2.5-coder:7b-instruct \
  --models my-nli-model,other-variant \
  --ollama-url http://localhost:11434 \
  --temperature 0.1
```

Lock **temperature**, **system prompt**, and **user template** before comparing; do not tune them on the test set to favor the new model.

Optional JSON log of per-example outputs:

```bash
python training/benchmark_ollama.py ... --output-json training/outputs/bench_results.json
```

## End-to-end checklist (CSV-based)

1. Prepare `data.csv` with headers: `id`, `user input`, `command`, `explanation`.
2. `python training/csv_to_sft_jsonl.py --input data.csv --output training/data/from_csv.jsonl`
3. `python training/split_dataset.py --input training/data/from_csv.jsonl --out-dir training/data/splits ...`
4. `python training/verify_checkpoint.py`
5. `python training/train_lora.py --train-file .../train.jsonl --val-file .../val.jsonl --output-dir training/outputs/lora_run`
6. `python training/merge_lora.py --adapter-dir training/outputs/lora_run/adapter --output-dir training/outputs/lora_merged`
7. Copy tokenizer files into `lora_merged` if needed → GGUF via llama.cpp → optional quantize → Modelfile → `ollama create` (optional; see [Ollama (optional)](#ollama-optional))
8. `python training/benchmark_ollama.py --test-file .../test.jsonl --models <name1>[,<name2>...]`

## Script reference

| Script | Role |
|--------|------|
| `training/csv_to_sft_jsonl.py` | CSV → JSONL (`scenario_id` + `messages`) |
| `training/split_dataset.py` | JSONL → train/val/test by `scenario_id` |
| `training/build_sample_dataset.py` | Regenerate bundled `sft_examples.jsonl` |
| `training/verify_checkpoint.py` | Check HF tokenizer / chat template |
| `training/train_lora.py` | LoRA / QLoRA SFT |
| `training/merge_lora.py` | Merge adapter + base |
| `training/benchmark_ollama.py` | Baseline vs one or more Ollama models |
| `training/Modelfile.example` | Template for `ollama create` |

Artifacts and large downloads are best kept out of git; you can add `training/outputs/` to `.gitignore` locally if you use that path.
