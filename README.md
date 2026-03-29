# nli — Natural Language Interface for your shell

An open source, offline, local-first CLI that turns natural language into shell commands. It talks to [Ollama](https://ollama.com/) locally (default model: `qwen2.5-coder:7b-instruct`).

```
$ nli stop all running docker containers
  → docker stop $(docker ps -q)
  Execute? [y/n/edit/refine]:
```

After a suggestion, **y** runs the command, **n** cancels, **e** opens your command in `$EDITOR` (default `vi`), and **r** lets you add context so the model can propose a revised command. If the command contains placeholders like `<path>`, you are prompted for each value before execution (not in `--dry-run`). Set `EDITOR` for a comfortable edit experience.

## Disclaimer

`nli` suggests shell commands that may be **wrong, destructive, or unsafe**. Large language models can hallucinate. **You** (and anyone who runs the tool) are **solely responsible** for reviewing and executing commands. Enabling `auto_execute` in config removes the confirmation step and **increases risk**. The **authors and contributors are not liable** for damage, data loss, security incidents, or other harm arising from use of this software or from commands you or the model choose to run.

## Why?

- **Offline / local** — runs on your machine with Ollama; no cloud API required
- **Open source** — MIT
- **Confirmation by default** — prompts before running a suggested command; you must still verify every command. `auto_execute` skips that prompt (higher risk)

## Quick start

```bash
# 1. Install Ollama (example: macOS)
brew install ollama

# 2. Pull the default model
ollama pull qwen2.5-coder:7b-instruct

# 3. Install the CLI (from repo root)
pip install .

# 4. Use it
nli list files larger than 100mb
```

## Configuration

Defaults live in code; you can override them with **`~/.config/nli/config.yaml`** (create the directory if needed).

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
```

| Key | Meaning |
|-----|--------|
| `model` | Ollama model tag used for translation |
| `fallback_model` | If set (non-empty), used when `model` is missing from Ollama |
| `show_explanation` | When true, print the model’s explanation after the command line |
| `ollama_url` | Ollama API base URL |
| `auto_execute` | When true, run the command without confirmation |
| `temperature` | Passed to Ollama generation options |
| `directory_access` | When true, include a bounded tree of `explore_root` in the prompt |
| `explore_root` | Empty = no read root: no tree or exploration tools, but `@path` still attaches **explicit** files (cwd-relative or absolute). Use `cwd` or `.` for the current directory as read root, or an absolute path. |
| `show_exploration_thinking` | When true, print the model’s `thinking` field between exploration steps |
| `max_explore_steps` | Cap on list_dir/read_file rounds before giving up |

### Files and exploration

- Put **`@path/to/file`** in your request. Those `@…` tokens are stripped from the phrase sent to the model; file contents are attached under a **Files** section. With a **non-empty read root** (`explore_root` or `--dir`), each `@` path is resolved **under that root**. With an **empty read root**, `@` paths are **explicit only**: relative to the process cwd or absolute (after `~` expansion), subject to OS permissions and size caps.
- With a non-empty read root, the model may use a short **tool loop** (`list_dir`, `read_file`) before returning a shell command. Refine (**r**) turns use a command-only prompt (no tools) but still re-attach the tree and `@` files.

- `nli --config` — print effective config and the path to the file.
- `nli --set KEY VALUE` — update a key in `config.yaml` (booleans: `true` / `false` / `1` / `yes`).

## CLI flags

- `-e` / `--explain` — show explanation for this run.
- `--no-explain` — hide explanation for this run (wins over config and `-e`).
- `-d` / `--dry-run` — show the command only.
- `-m` / `--model` — override `model` for this run.
- `--dir` / `--explore-root PATH` — read root for this run (overrides `explore_root` in config).
- `--directory-access` / `--no-directory-access` — force tree snapshot on or off for this run.
- `--no-explore-thinking` — hide intermediate `thinking` text during exploration.

## Project layout

```
nli/
└── cli/              # Python package (entry point: nli)
```

## License

This project is licensed under the [MIT License](LICENSE).
