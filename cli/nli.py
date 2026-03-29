#!/usr/bin/env python3
"""
nli — Natural Language Interface for your shell.

Usage:
    nli list all running docker containers
    nli --explain find large files in /var
    nli --no-explain list home directory   # force hide explanation
    nli --dry-run restart the nginx service
    nli --config                    # show current config
    nli --dir . list go modules     # cwd read root + optional tool loop
    nli fix @src/foo.py bug         # attach file (relative to cwd if no --dir)
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import requests
except ImportError:
    print("pip install requests")
    sys.exit(1)

try:
    import yaml
except ImportError:
    print("pip install pyyaml")
    sys.exit(1)

from cli.context import exploration_system_prompt, full_system_prompt, shell_executable
from cli.fs_context import (
    build_tree_snapshot,
    load_at_files,
    parse_at_paths,
    resolve_explore_root,
    run_tools,
)

# ── Config ──

DEFAULT_CONFIG = {
    "ollama_url": "http://localhost:11434",
    "model": "qwen2.5-coder:7b-instruct",
    "fallback_model": "",
    "show_explanation": True,
    "auto_execute": False,
    "temperature": 0.1,
    "directory_access": False,
    "explore_root": "",
    "show_exploration_thinking": True,
    "max_explore_steps": 15,
}

CONFIG_DIR = Path.home() / ".config" / "nli"
CONFIG_FILE = CONFIG_DIR / "config.yaml"


def _read_user_config_file() -> dict:
    """Raw mapping from config.yaml, or {} if missing / empty / not a dict."""
    if not CONFIG_FILE.exists():
        return {}
    with open(CONFIG_FILE) as f:
        raw = yaml.safe_load(f) or {}
    return raw if isinstance(raw, dict) else {}


# ── Terminal colors ──


class C:
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    CYAN = "\033[36m"
    RED = "\033[31m"
    RESET = "\033[0m"

    @staticmethod
    def off():
        C.BOLD = C.DIM = C.GREEN = C.YELLOW = C.CYAN = C.RED = C.RESET = ""


def load_config() -> dict:
    user_conf = _read_user_config_file()
    if user_conf:
        return {**DEFAULT_CONFIG, **user_conf}
    return DEFAULT_CONFIG.copy()


def save_config(config: dict):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, "w") as f:
        yaml.safe_dump(
            config,
            f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
        )
    print(f"Config saved to {CONFIG_FILE}")


def parse_model_json_response(raw: str) -> dict:
    """Parse JSON object from model text; fallback to whole string as command."""
    text = raw.strip()
    if "```" in text:
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()

    start = text.find("{")
    end = text.rfind("}") + 1
    if start == -1 or end == 0:
        return {"command": raw.strip(), "explanation": ""}

    try:
        return json.loads(text[start:end])
    except json.JSONDecodeError:
        return {"command": raw.strip(), "explanation": ""}


def query_ollama(
    prompt: str,
    config: dict,
    *,
    system: str | None = None,
    num_predict: int | None = None,
) -> dict | None:
    """Send a prompt to Ollama and parse the JSON response."""
    url = f"{config['ollama_url']}/api/generate"

    payload = {
        "model": config["model"],
        "prompt": prompt,
        "system": system if system is not None else full_system_prompt(),
        "stream": False,
        "options": {
            "temperature": config["temperature"],
            "num_predict": num_predict if num_predict is not None else 256,
        },
    }

    try:
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
    except requests.ConnectionError:
        print(f"{C.RED}✗ Cannot connect to Ollama at {config['ollama_url']}{C.RESET}")
        print(f"  Start it with: ollama serve")
        return None
    except requests.HTTPError as e:
        if "model" in str(e).lower() or resp.status_code == 404:
            fb = (config.get("fallback_model") or "").strip()
            if not fb:
                print(f"{C.RED}✗ Model '{config['model']}' not found. Install with:{C.RESET}")
                print(f"  ollama pull {config['model']}")
                return None
            print(f"{C.YELLOW}Model '{config['model']}' not found. Trying fallback: {fb}{C.RESET}")
            payload["model"] = fb
            try:
                resp = requests.post(url, json=payload, timeout=120)
                resp.raise_for_status()
            except Exception:
                print(f"{C.RED}✗ Fallback model also failed. Install with:{C.RESET}")
                print(f"  ollama pull {fb}")
                return None
        else:
            print(f"{C.RED}✗ Ollama error: {e}{C.RESET}")
            return None

    raw = resp.json().get("response", "").strip()
    return parse_model_json_response(raw)


def build_static_context(
    read_root: Path | None,
    directory_access: bool,
    path_strings: list[str],
) -> tuple[str, list[str]]:
    """Tree under read_root; @file blocks under root or explicit paths if no root."""
    warnings: list[str] = []
    if read_root is None and directory_access:
        warnings.append(
            "directory_access is on but explore_root is empty; "
            "set explore_root (e.g. cwd) or use --dir. Skipping tree."
        )

    parts: list[str] = []
    if read_root is not None and directory_access:
        parts.append(build_tree_snapshot(read_root))
    block, w = load_at_files(read_root, path_strings)
    warnings.extend(w)
    if block:
        parts.append(block)
    return "\n\n".join(p for p in parts if p), warnings


def run_explore_loop(
    initial_user_prompt: str,
    read_root: Path,
    config: dict,
    *,
    show_thinking: bool,
) -> dict | None:
    """Multi-step read-only tools until model returns command, or step cap."""
    max_steps = int(config.get("max_explore_steps", 15))
    system = exploration_system_prompt(str(read_root.resolve()))
    conversation = initial_user_prompt

    for step in range(max_steps):
        result = query_ollama(conversation, config, system=system, num_predict=2048)
        if result is None:
            return None

        thinking = result.get("thinking", "")
        if show_thinking and thinking:
            print(f"\n  {C.DIM}⋯ {thinking}{C.RESET}")

        cmd = result.get("command")
        if isinstance(cmd, str) and cmd.strip():
            return result

        tools = result.get("tools")
        if isinstance(tools, list) and len(tools) > 0:
            tool_out = run_tools(read_root, tools)
            if show_thinking:
                for i, t in enumerate(tools):
                    if isinstance(t, dict):
                        name = t.get("name", "?")
                        p = t.get("path", ".")
                        if not isinstance(p, str):
                            p = str(p)
                        print(f"\n  {C.DIM}⋯ {name} path={p!r}{C.RESET}")
                    else:
                        print(f"\n  {C.DIM}⋯ tool #{i} (invalid entry){C.RESET}")
            dump = json.dumps(result, ensure_ascii=False)
            conversation += (
                f"\n\nAssistant JSON: {dump}\n\nTool results:\n{tool_out}\n\n"
                "Respond with one JSON object only: either more tools "
                '(list_dir, read_file) or final {"command","explanation"}.'
            )
            continue

        conversation += (
            "\n\nYou must return JSON with a non-empty \"command\" string "
            'or a non-empty \"tools\" array. Try again.'
        )

    print(f"{C.RED}✗ Exploration step limit ({max_steps}) reached.{C.RESET}")
    return None


PLACEHOLDER_RE = re.compile(r"<([a-zA-Z_][a-zA-Z0-9_-]*)>")


def ordered_placeholder_names(command: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for m in PLACEHOLDER_RE.finditer(command):
        name = m.group(1)
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def resolve_placeholders(command: str) -> str | None:
    """Replace <name> tokens with user-provided values. None on cancel/EOF."""
    result = command
    for name in ordered_placeholder_names(command):
        token = f"<{name}>"
        try:
            val = input(f"  {C.CYAN}Value for {token}:{C.RESET} ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return None
        result = result.replace(token, val)
    return result


def edit_command_in_editor(command: str) -> str | None:
    """Open $EDITOR on a temp file with the command; return new text or None if unchanged."""
    editor = os.environ.get("EDITOR", "vi")
    path: str | None = None
    try:
        fd, path = tempfile.mkstemp(prefix="nli-cmd-", suffix=".sh", text=True)
        with os.fdopen(fd, "w", encoding="utf-8", errors="replace") as f:
            f.write(command)
        try:
            proc = subprocess.run(f"{editor} {shlex.quote(path)}", shell=True)
        except KeyboardInterrupt:
            print(
                f"  {C.DIM}Edit interrupted; command unchanged.{C.RESET}"
            )
            return None
        if proc.returncode != 0:
            print(f"  {C.YELLOW}Editor exited abnormally; command unchanged.{C.RESET}")
            return None
        with open(path, encoding="utf-8", errors="replace") as f:
            new = f.read().strip()
        if not new:
            print(f"  {C.YELLOW}Empty command after edit; keeping previous.{C.RESET}")
            return None
        return new
    except OSError as e:
        print(f"  {C.RED}Could not edit command: {e}{C.RESET}")
        return None
    finally:
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass


def build_ollama_user_message(
    original_query: str,
    refinement_notes: list[str],
    previous_command: str,
    previous_explanation: str,
) -> str:
    if not refinement_notes:
        return original_query
    lines = [
        f"Original request: {original_query}",
        "",
        "Previously you proposed:",
        f"command: {previous_command}",
        f"explanation: {previous_explanation or '(none)'}",
        "",
        "The user asked for revisions. Incorporate all of the following notes "
        "into a revised shell command. Respond with JSON only: an object with "
        'keys "command" and "explanation" only (no tools).',
        "",
    ]
    for i, note in enumerate(refinement_notes, start=1):
        lines.append(f"{i}. {note}")
    return "\n".join(lines)


def _attach_static_context(static_block: str, body: str) -> str:
    s = static_block.strip()
    if not s:
        return body
    return f"{s}\n\n---\n\n{body}"


def run_interactive_session(
    cleaned_query: str,
    config: dict,
    *,
    read_root: Path | None,
    directory_access: bool,
    at_paths: list[str],
    show_exploration_thinking: bool,
    dry_run: bool,
    show_explain: bool,
    auto_execute: bool,
) -> None:
    """Generate/regenerate commands, then confirm with y/n/e(dit)/r(efine)."""
    exe = shell_executable()
    refinement_notes: list[str] = []
    command: str | None = None
    explanation = ""
    need_generation = True
    skip_redisplay = False

    while True:
        if need_generation:
            static_block, ctx_warnings = build_static_context(
                read_root, directory_access, at_paths
            )
            for w in ctx_warnings:
                print(f"  {C.YELLOW}⚠ {w}{C.RESET}", file=sys.stderr)

            body = build_ollama_user_message(
                cleaned_query,
                refinement_notes,
                command or "",
                explanation,
            )
            user_prompt = _attach_static_context(static_block, body)

            if read_root is not None and not refinement_notes:
                result = run_explore_loop(
                    user_prompt,
                    read_root,
                    config,
                    show_thinking=show_exploration_thinking,
                )
            else:
                result = query_ollama(user_prompt, config)
            if result is None:
                if refinement_notes:
                    refinement_notes.pop()
                    print(
                        f"{C.YELLOW}✗ Regeneration failed; previous command unchanged.{C.RESET}"
                    )
                    need_generation = False
                    skip_redisplay = True
                else:
                    sys.exit(1)
            else:
                new_cmd = result.get("command", "").strip()
                new_expl = result.get("explanation", "").strip()
                if not new_cmd:
                    if refinement_notes:
                        refinement_notes.pop()
                        print(
                            f"{C.RED}✗ Model returned empty command; previous unchanged.{C.RESET}"
                        )
                        need_generation = False
                        skip_redisplay = True
                    else:
                        print(f"{C.RED}✗ Model returned empty command{C.RESET}")
                        sys.exit(1)
                else:
                    command, explanation = new_cmd, new_expl
                    need_generation = False
                    skip_redisplay = False

            if command is None:
                continue

        assert command is not None

        if not skip_redisplay:
            print(f"\n  {C.GREEN}→{C.RESET} {C.BOLD}{command}{C.RESET}")
            if show_explain and explanation:
                print(f"  {C.DIM}ℹ {explanation}{C.RESET}")
        skip_redisplay = False

        if dry_run:
            print(f"\n  {C.DIM}(dry run — not executing){C.RESET}")
            return

        if auto_execute:
            resolved = resolve_placeholders(command)
            if resolved is None:
                return
            print(f"  {C.DIM}─────{C.RESET}")
            subprocess.run(resolved, shell=True, executable=exe)
            return

        while True:
            try:
                choice = input(
                    f"\n  Execute? [{C.GREEN}y{C.RESET}/{C.RED}n{C.RESET}/"
                    f"{C.YELLOW}e{C.RESET}dit/{C.YELLOW}r{C.RESET}efine] "
                ).strip().lower()
            except (KeyboardInterrupt, EOFError):
                print()
                return

            if choice == "y":
                resolved = resolve_placeholders(command)
                if resolved is None:
                    continue
                print(f"  {C.DIM}─────{C.RESET}")
                subprocess.run(resolved, shell=True, executable=exe)
                return
            if choice == "n":
                return
            if choice == "e":
                edited = edit_command_in_editor(command)
                if edited is not None:
                    command = edited
                    print(f"\n  {C.GREEN}→{C.RESET} {C.BOLD}{command}{C.RESET}")
                continue
            if choice == "r":
                try:
                    note = input(
                        f"  {C.CYAN}Refine (extra context for the model):{C.RESET} "
                    ).strip()
                except (KeyboardInterrupt, EOFError):
                    print()
                    return
                if not note:
                    continue
                refinement_notes.append(note)
                need_generation = True
                break
            # unknown choice — reprompt


def main():
    parser = argparse.ArgumentParser(
        description="Natural Language Interface for your shell",
        usage="nli [options] <natural language request>",
    )
    parser.add_argument("query", nargs="*", help="Natural language command description")
    parser.add_argument("--explain", "-e", action="store_true", help="Show explanation of the command")
    parser.add_argument(
        "--no-explain",
        action="store_true",
        help="Hide explanation (overrides config and --explain)",
    )
    parser.add_argument("--dry-run", "-d", action="store_true", help="Show command without executing")
    parser.add_argument("--config", action="store_true", help="Show current config")
    parser.add_argument("--set", nargs=2, metavar=("KEY", "VALUE"), help="Set a config value")
    parser.add_argument("--model", "-m", help="Override model for this query")
    parser.add_argument("--no-color", action="store_true", help="Disable colored output")
    parser.add_argument(
        "--explore-root",
        "--dir",
        dest="explore_root",
        default=None,
        metavar="PATH",
        help="Read root for @path, tree, and exploration tools (overrides explore_root in config; use / for filesystem root)",
    )
    parser.add_argument(
        "--directory-access",
        action="store_true",
        help="Include read-root directory tree in context (this run)",
    )
    parser.add_argument(
        "--no-directory-access",
        action="store_true",
        help="Do not include directory tree this run",
    )
    parser.add_argument(
        "--no-explore-thinking",
        action="store_true",
        help="Hide model 'thinking' text during exploration steps",
    )

    args = parser.parse_args()

    if args.no_color:
        C.off()

    config = load_config()

    # Config commands
    if args.config:
        user_keys = _read_user_config_file()
        print(f"{C.BOLD}nli config{C.RESET} ({CONFIG_FILE}):\n")
        for k, v in config.items():
            if k in user_keys and v != DEFAULT_CONFIG.get(k):
                print(f"  {C.CYAN}{k}{C.RESET}: {C.GREEN}{v}{C.RESET}")
            else:
                print(f"  {C.CYAN}{k}{C.RESET}: {v}")
        return

    if args.set:
        key, value = args.set
        if key not in DEFAULT_CONFIG:
            print(f"Unknown config key: {key}")
            print(f"Valid keys: {', '.join(DEFAULT_CONFIG.keys())}")
            sys.exit(1)
        # Type-cast to match default
        default_val = DEFAULT_CONFIG[key]
        if isinstance(default_val, bool):
            value = value.lower() in ("true", "1", "yes")
        elif isinstance(default_val, int):
            value = int(value)
        elif isinstance(default_val, float):
            value = float(value)
        config[key] = value
        save_config(config)
        return

    # Query
    if not args.query:
        parser.print_help()
        sys.exit(1)

    if args.model:
        config["model"] = args.model

    raw_prompt = " ".join(args.query)
    cleaned_query, at_paths = parse_at_paths(raw_prompt)
    if not cleaned_query.strip() and not at_paths:
        print(f"{C.RED}✗ Empty request after removing @paths — add text or @file references.{C.RESET}")
        sys.exit(1)

    read_root = resolve_explore_root(
        str(config.get("explore_root", "")),
        args.explore_root,
    )

    directory_access = bool(config.get("directory_access", False))
    if args.no_directory_access:
        directory_access = False
    elif args.directory_access:
        directory_access = True

    show_exploration_thinking = bool(config.get("show_exploration_thinking", True))
    if args.no_explore_thinking:
        show_exploration_thinking = False

    if args.no_explain:
        show_explain = False
    elif args.explain:
        show_explain = True
    else:
        show_explain = bool(config.get("show_explanation", True))

    try:
        run_interactive_session(
            cleaned_query,
            config,
            read_root=read_root,
            directory_access=directory_access,
            at_paths=at_paths,
            show_exploration_thinking=show_exploration_thinking,
            dry_run=args.dry_run,
            show_explain=show_explain,
            auto_execute=bool(config.get("auto_execute", False)),
        )
    except KeyboardInterrupt:
        print()
        sys.exit(130)


if __name__ == "__main__":
    main()
