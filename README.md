# nli — Natural Language Interface for your shell

An open source, offline, local-first CLI that turns natural language into shell commands. It talks to [Ollama](https://ollama.com/) locally (default model: `qwen2.5-coder:7b-instruct`).

```
$ nli stop all running docker containers
  → docker stop $(docker ps -q)
  Execute? [y/n/e/r]:
```

After a suggestion, **y** runs the command, **n** cancels, **e** opens your command in `$EDITOR` (default `vi`), and **r** lets you add context so the model can propose a revised command. If the command contains placeholders like `<path>`, you are prompted for each value before execution (not in `--dry-run`). Set `EDITOR` for a comfortable edit experience.

## Disclaimer

`nli` suggests shell commands that may be **wrong, destructive, or unsafe**. Large language models can hallucinate. **You** (and anyone who runs the tool) are **solely responsible** for reviewing and executing commands. Enabling `auto_execute` in config removes the confirmation step and **increases risk**. The **authors and contributors are not liable** for damage, data loss, security incidents, or other harm arising from use of this software or from commands you or the model choose to run.

## Why?

- **Offline / local** — runs on your machine with Ollama; no cloud API required
- **Open source** — MIT
- **Confirmation by default** — prompts before running a suggested command; you must still verify every command. `auto_execute` skips that prompt (and using it is probably a bad idea).

## Prerequisites

- Python `>=3.10` (see `pyproject.toml`)
- Ollama installed locally: [https://ollama.com/download](https://ollama.com/download)
- Ollama API running at `http://localhost:11434` (default): start with `ollama serve`

## Quick start

```bash
# 1. Install Ollama (example: macOS)
brew install ollama

# 2. Start Ollama API (skip if already running)
ollama serve

# 3. Pull the default model
ollama pull qwen2.5-coder:7b-instruct

# 4. Install the CLI (from repo root)
pip install .

# 5. Use it
nli list files larger than 100mb
```

If you are not on macOS/Homebrew, install Ollama from the download page above, then run the same `ollama serve`, `ollama pull ...`, and `pip install .` steps.

## Fine-tuned model in Ollama (GGUF)

Training and export are documented in **[TRAINING.md](TRAINING.md)** (merge LoRA → GGUF via llama.cpp → `ollama create`). A few lessons from getting custom weights to behave like **`qwen2.5-coder:7b-instruct`** with **`nli`**:

1. **Embed the chat template in the GGUF** — When you run `convert_hf_to_gguf.py`, the log should show `Setting chat_template to ...`. That comes from **`tokenizer_config.json`** in your merged HF folder (aligned with **`Qwen/Qwen2.5-Coder-7B-Instruct`**). Re-copy **`tokenizer.json`** / **`tokenizer_config.json`** from the Hub snapshot into `training/outputs/lora_merged/` before converting if anything looks off.

2. **`FROM` + `SYSTEM` alone is often not enough** — A Modelfile that only sets `FROM ./model.gguf`, `PARAMETER`, and `SYSTEM` may register in `ollama show` as **Capabilities: completion** only (not **tools** / **insert** like the stock instruct model). For **`/api/generate`** with separate **`system`** and **`prompt`**, Ollama may then **ignore the API `system` string** and only tokenize the short user line. Symptom: **`prompt_eval_count`** in the response is tiny (e.g. **~4**) while the same request against **`qwen2.5-coder:7b-instruct`** is **~150+**.

3. **Fix: ship the same `TEMPLATE` as the official instruct model** — Export it and paste into your Modelfile:

   ```bash
   ollama show qwen2.5-coder:7b-instruct --template > /tmp/qwen25-coder-template.txt
   ```

   Copy the **`TEMPLATE """..."""`** block into your Modelfile next to **`FROM`**, then run **`ollama create <name> -f Modelfile`** again.

4. **Sanity check** — Same JSON body to **`/api/generate`** for baseline vs your tag; **`prompt_eval_count`** should be in the **same ballpark**. Example:

   ```bash
   curl -s http://localhost:11434/api/generate -H "Content-Type: application/json" -d @- <<'EOF' | jq '{prompt_eval_count, response: .response[:120]}'
   {
     "model": "my-nli-model",
     "prompt": "stop all docker processes",
     "system": "You are a CLI command translator...",
     "stream": false,
     "options": { "temperature": 0.1, "num_predict": 256 }
   }
   EOF
   ```

5. **Modelfile in this repo** — **[training/Modelfile.example](training/Modelfile.example)** matches the layout we use next to the repo (full **`SYSTEM`** + **`TEMPLATE`**). Adjust **`FROM`**: e.g. **`FROM ./outputs/lora_merged-f16.gguf`** when the Modelfile lives under **`training/`**, or **`FROM ../nli/training/outputs/lora_merged-f16.gguf`** when the Modelfile lives in a sibling folder such as **`ollama-nli-model/`** with the repo cloned beside it.

6. **`nli` and exploration** — The tool loop uses a **long** system prompt (see **`cli/context.py`**). Your LoRA was trained on the shorter **`SYSTEM_PROMPT`** + JSON; for fair tests of the adapter, use **`nli --set explore_root ''`** and **`nli --set directory_access false`**, or compare with **`training/benchmark_ollama.py`**.

## Configuration

Defaults live in code; you can override them with **`~/.config/nli/config.yaml`** (the directory is auto-created when you run `--set`).

Example:

```yaml
model: qwen2.5-coder:7b-instruct
fallback_model: ""
show_explanation: true
ollama_url: http://localhost:11434
auto_execute: false
temperature: 0.1
directory_access: false
explore_root: ""
show_exploration_thinking: true
max_explore_steps: 15
verbose: false
```

| Key | Meaning |
|-----|--------|
| `model` | Ollama model tag used for translation |
| `fallback_model` | If set (non-empty), used when `model` is missing from Ollama |
| `show_explanation` | When true, print the model’s explanation after the command line |
| `ollama_url` | Ollama API base URL |
| `auto_execute` | When true, run the command without confirmation |
| `temperature` | Passed to Ollama generation options |
| `directory_access` | When true, include a bounded tree for each **read root** (the `project` root plus any `@` directories) in the prompt |
| `explore_root` | Empty = no primary `project` root. Use `cwd` or `.` for the current directory as primary, or an absolute path. `@` paths are always resolved explicitly (see below). |
| `show_exploration_thinking` | When true, print the model’s `thinking` field between exploration steps |
| `max_explore_steps` | Cap on list_dir/read_file rounds before giving up |
| `verbose` | When true, log each Ollama `/api/generate` request body and full JSON response to **stderr** (large when trees/`@` files are attached). Use `nli --set verbose true` to persist. |

### Managing config values

- `nli --config` prints the effective config and the config file path.
- `nli --set KEY VALUE` writes a value to `~/.config/nli/config.yaml`.
- Boolean keys (`show_explanation`, `auto_execute`, `directory_access`, `show_exploration_thinking`, `verbose`) are parsed as **true** only for: `true`, `1`, `yes` (case-insensitive). Any other value becomes false.
- Numeric keys must be valid numbers (`temperature` as float, `max_explore_steps` as int).

### Files and exploration

- Put **`@path`** in your request. Tokens are stripped from the phrase sent to the model. Every `@` path is resolved **explicitly** (relative to the process cwd or absolute after `~` expansion), not confined to `explore_root`.
  - **File** — contents are attached under **Files (from @path in query)** (size-capped).
  - **Directory** — a short listing is attached under **Directories (from @path in query)**, and that directory becomes an extra **labeled read root** for this run (stable label derived from the folder name, e.g. `models`, `models_2` on collision).
- The configured `explore_root` / `--dir` adds the primary root labeled **`project`** (if set). Exploration tools (`list_dir`, `read_file`) may read only inside the roots listed in the prompt. Each tool object can include **`"root": "<label>"`** (e.g. `"project"`); if omitted, the default is `project` when that root exists, otherwise the only root when there is exactly one.
- When at least one read root exists (`project` and/or `@` directories), the model may use a short **tool loop** before returning a shell command. Refine (**r**) uses the same exploration path when read roots are present (same tool loop and system prompt); it still re-attaches trees and `@` context. The model is instructed not to repeat an identical tool call and to try a different path or line of reasoning when results are unhelpful.

## CLI flags

- `-e` / `--explain` — show explanation for this run.
- `--no-explain` — hide explanation for this run (wins over config and `-e`).
- `-d` / `--dry-run` — show the command only.
- `-m` / `--model` — override `model` for this run.
- `--config` — print the effective configuration and config file path.
- `--set KEY VALUE` — persist a config key/value to `config.yaml`.
- `--no-color` — disable ANSI colors in output.
- `--dir` / `--explore-root PATH` — read root for this run (overrides `explore_root` in config).
- `--directory-access` / `--no-directory-access` — force tree snapshot on or off for this run.
- `--no-explore-thinking` — hide intermediate `thinking` text during exploration.
- `-v` / `--verbose` — log full Ollama request and response JSON to stderr for this run (enables logging even if `verbose` is false in config).

## Troubleshooting

- **`Cannot connect to Ollama at http://localhost:11434`**
  - Start Ollama API: `ollama serve`
  - If Ollama runs elsewhere, set `ollama_url`: `nli --set ollama_url http://host:port`
- **`Model '<name>' not found`**
  - Pull the model: `ollama pull <name>`
  - Optional fallback: `nli --set fallback_model <other-model>`
- **`Unknown config key: ...`**
  - Run `nli --config` to see valid keys, then retry `nli --set KEY VALUE`
- **Traceback after `--set` on numeric values**
  - Use valid numbers only: e.g. `nli --set temperature 0.2`, `nli --set max_explore_steps 20`
- **`Empty request after removing @paths`**
  - Add natural language text and/or at least one valid `@path` target

## Project layout

```
nli/
└── cli/              # Python package (entry point: nli)
```

## License

This project is licensed under the [MIT License](LICENSE).
