"""Shell/OS context for Ollama prompts and subprocess execution."""

from __future__ import annotations

import os
import platform
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a CLI command translator. Convert the natural language request "
    'into a shell command. Respond with a JSON object containing "command" '
    'and "explanation". No markdown, no backticks. '
    "When a concrete value is unknown (paths, hostnames, IDs, etc.), put a "
    "placeholder in the command as <name> using ASCII letters, digits, "
    "underscores, or hyphens in name (e.g. <path>, <hostname>). Do not use "
    "angle-bracket placeholders for shell redirection or here-docs; prefer "
    "real flags and literals when you know them. "
    "IMPORTANT: All responses must only contain the JSON object with no prose outside the JSON object."
)

KNOWN_SHELL_NAMES = frozenset(
    {"bash", "zsh", "fish", "sh", "dash", "ksh", "tcsh", "csh"}
)


def detect_shell() -> str:
    shell = os.environ.get("SHELL", "/bin/bash")
    return Path(shell).name


def detect_os() -> str:
    system = platform.system()
    if system == "Darwin":
        return "macOS"
    if system == "Linux":
        try:
            with open("/etc/os-release") as f:
                for line in f:
                    if line.startswith("PRETTY_NAME="):
                        return line.split("=", 1)[1].strip().strip('"')
        except FileNotFoundError:
            pass
        return "Linux"
    return system


def shell_executable() -> str:
    """Path to a real shell for subprocess shell=True (not env)."""
    raw = os.environ.get("SHELL", "")
    if raw:
        path = Path(raw).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            if path.name.lower() in KNOWN_SHELL_NAMES:
                return str(path.resolve())
    return "/bin/sh"


def full_system_prompt() -> str:
    return f"{SYSTEM_PROMPT}\nShell: {detect_shell()}\nOS: {detect_os()}"


EXPLORATION_SUFFIX = (
    "READ_ROOTS below list every directory you may read with tools. Each tool path is "
    'relative to the root named by "root" (use "." for that root\'s top level). '
    'Include "root" with the label from READ_ROOTS (e.g. "project"). '
    "If only one root is listed, you may omit \"root\" and it defaults to that root. "
    "If multiple roots are listed, set \"root\" on each tool to the label you are reading "
    '(e.g. \"project\" for the main repo root when shown). Omit \"root\" only to use the '
    "default root (the project root when present, otherwise the single listed root). "
    "You may respond with ONE JSON object only (no markdown, no code fences). "
    'Either (1) explore: {"thinking":"brief reasoning","tools":['
    '{"name":"list_dir","root":"project","path":"."},'
    '{"name":"read_file","root":"project","path":"relative/path"}]} '
    'or (2) final: {"thinking":"brief reasoning","command":"shell command","explanation":"why"}. '
    "Use tools only when you must inspect files not already provided in the user message. "
    "Prefer emitting the final command, if you are confident you have enough context. "
    "Do not keep exploring after you already have the information you need. "
    "If you are using list_dir or read_file, you must use 'tools' not 'command in the final json object. "
    'The "thinking" key is optional but recommended before tools or final command. '
    'IMPORTANT: never use list_dir or read_file in the command field, they should only be used within the tools array. '
    'When exploring, prefer README files to understand the project structure and build/run instructions.'
)


def exploration_system_prompt(read_roots_block: str) -> str:
    base = full_system_prompt()
    return (
        f"{base}\n\n{EXPLORATION_SUFFIX}\n{read_roots_block}\n"
        'Valid tool names: "list_dir", "read_file".'
    )
