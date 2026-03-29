"""Filesystem context: read root, @path parsing, tree snapshot, exploration tools."""

from __future__ import annotations

import os
import re
from pathlib import Path

# Caps (keep prompts bounded)
MAX_TREE_DEPTH = 5
MAX_TREE_ENTRIES = 250
MAX_LIST_DIR_ENTRIES = 100
MAX_FILE_BYTES = 80_000
MAX_TOOL_OUTPUT_BYTES = 120_000

AT_PATH_RE = re.compile(r"@([^\s@]+)")


def resolve_explore_root(config_value: str, cli_override: str | None) -> Path | None:
    """
    Empty string = no read root (no tree or exploration tools). @paths in the
    query are still loaded as explicit files (cwd-relative or absolute).
    'cwd' or '.' = process cwd as read root.
    Otherwise expanduser and resolve to absolute path.
    """
    raw = (cli_override if cli_override is not None else config_value or "").strip()
    if not raw:
        return None
    if raw in (".", "cwd", "CWD"):
        return Path.cwd().resolve()
    return Path(raw).expanduser().resolve()


def is_under_root(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def safe_join(root: Path, rel: str) -> Path | None:
    rel = rel.strip().replace("\\", "/")
    if rel in ("", "."):
        target = root
    else:
        if rel.startswith("/") or rel.startswith(".."):
            # reject absolute and explicit parent; still block via resolve check
            pass
        target = (root / rel).resolve()
    root_r = root.resolve()
    try:
        target.relative_to(root_r)
    except ValueError:
        return None
    return target


def parse_at_paths(text: str) -> tuple[str, list[str]]:
    """Return (query with @tokens removed, ordered unique path strings)."""
    paths: list[str] = []
    seen: set[str] = set()

    def repl(m: re.Match[str]) -> str:
        p = m.group(1).strip()
        if p and p not in seen:
            seen.add(p)
            paths.append(p)
        return ""

    cleaned = AT_PATH_RE.sub(repl, text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, paths


def read_file_bounded(path: Path, max_bytes: int = MAX_FILE_BYTES) -> tuple[str, bool]:
    """Return (content or error message, truncated flag)."""
    try:
        data = path.read_bytes()
    except OSError as e:
        return f"(read error: {e})", False
    truncated = len(data) > max_bytes
    chunk = data[:max_bytes]
    try:
        text = chunk.decode("utf-8", errors="replace")
    except Exception:
        text = chunk.decode("latin-1", errors="replace")
    if truncated:
        text += f"\n… truncated after {max_bytes} bytes"
    return text, truncated


def resolve_at_path_explicit(rel: str) -> Path | None:
    """
    Resolve a @ path when there is no read root. Relative paths use cwd;
    absolute paths (after expanduser) are used as-is.
    """
    rel = rel.strip().replace("\\", "/")
    if not rel:
        return None
    p = Path(rel).expanduser()
    if p.is_absolute():
        target = p.resolve()
    else:
        target = (Path.cwd() / p).resolve()
    return target


def load_at_files(root: Path | None, path_strings: list[str]) -> tuple[str, list[str]]:
    """
    Load @path files. With root, paths are confined under root (safe_join).
    With root None, only the listed paths are read (cwd-relative or absolute).
    """
    warnings: list[str] = []
    sections: list[str] = []
    for rel in path_strings:
        if root is not None:
            target = safe_join(root, rel)
            if target is None:
                warnings.append(f"@ path escapes read root (skipped): {rel}")
                continue
        else:
            target = resolve_at_path_explicit(rel)
            if target is None:
                warnings.append(f"@ path invalid (skipped): {rel!r}")
                continue
        if not target.is_file():
            warnings.append(f"@ path not a file (skipped): {rel}")
            continue
        content, _ = read_file_bounded(target)
        sections.append(f"#### {rel}\n```\n{content}\n```")
    if not sections:
        return "", warnings
    body = "### Files (from @path in query)\n\n" + "\n\n".join(sections)
    return body, warnings


def build_tree_snapshot(
    root: Path,
    *,
    max_depth: int = MAX_TREE_DEPTH,
    max_entries: int = MAX_TREE_ENTRIES,
) -> str:
    """Indented tree of paths under root (names only)."""
    root = root.resolve()
    lines: list[str] = [f"(read root: {root})"]
    count = 0

    def walk(rel: Path, depth: int, prefix: str) -> None:
        nonlocal count
        if count >= max_entries or depth > max_depth:
            return
        try:
            full = root / rel if rel != Path(".") else root
            if not full.is_dir():
                return
            entries = sorted(full.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError as e:
            lines.append(f"{prefix}(error listing {rel}: {e})")
            return

        # skip dotfiles already filtered in display; still count visible children
        visible = [p for p in entries if not p.name.startswith(".")]
        for i, p in enumerate(visible):
            if count >= max_entries:
                lines.append(f"{prefix}… ({max_entries} entry cap)")
                return
            try:
                if not is_under_root(p.resolve(), root):
                    continue
            except OSError:
                continue
            name = p.name
            is_dir = p.is_dir()
            is_last = i == len(visible) - 1
            branch = "└── " if is_last else "├── "
            lines.append(f"{prefix}{branch}{name}{'/' if is_dir else ''}")
            count += 1
            if is_dir and depth < max_depth:
                ext = "    " if is_last else "│   "
                next_rel = (rel / name) if rel != Path(".") else Path(name)
                walk(next_rel, depth + 1, prefix + ext)

    walk(Path("."), 0, "")
    if count >= max_entries:
        lines.append("… (truncated)")
    return "### Directory tree (read root)\n```\n" + "\n".join(lines) + "\n```"


def tool_list_dir(root: Path, rel: str) -> str:
    target = safe_join(root, rel)
    if target is None:
        return f"ERROR: path outside read root: {rel!r}"
    if not target.exists():
        return f"ERROR: does not exist: {rel!r}"
    if not target.is_dir():
        return f"ERROR: not a directory: {rel!r}"
    try:
        names = sorted(os.listdir(target), key=str.lower)
    except OSError as e:
        return f"ERROR: {e}"
    lines = [f"list_dir {rel!r} ({len(names)} entries, showing up to {MAX_LIST_DIR_ENTRIES}):"]
    for n in names[:MAX_LIST_DIR_ENTRIES]:
        p = target / n
        try:
            kind = "dir" if p.is_dir() else "file"
        except OSError:
            kind = "?"
        lines.append(f"  {n}\t{kind}")
    if len(names) > MAX_LIST_DIR_ENTRIES:
        lines.append(f"  … and {len(names) - MAX_LIST_DIR_ENTRIES} more")
    out = "\n".join(lines)
    if len(out) > MAX_TOOL_OUTPUT_BYTES:
        return out[:MAX_TOOL_OUTPUT_BYTES] + "\n… (truncated)"
    return out


def tool_read_file(root: Path, rel: str) -> str:
    target = safe_join(root, rel)
    if target is None:
        return f"ERROR: path outside read root: {rel!r}"
    if not target.is_file():
        return f"ERROR: not a file: {rel!r}"
    content, truncated = read_file_bounded(target)
    header = f"read_file {rel!r}" + (" (truncated)" if truncated else "")
    out = f"{header}:\n```\n{content}\n```"
    if len(out) > MAX_TOOL_OUTPUT_BYTES:
        return out[:MAX_TOOL_OUTPUT_BYTES] + "\n… (truncated)"
    return out


def run_tools(root: Path, tools: list) -> str:
    """Execute tool dicts with keys name, path. Returns combined text."""
    if not isinstance(tools, list):
        return "ERROR: tools must be a list"
    parts: list[str] = []
    for i, t in enumerate(tools):
        if not isinstance(t, dict):
            parts.append(f"tool {i}: ERROR: not an object")
            continue
        name = t.get("name", "")
        path = t.get("path", ".")
        if not isinstance(path, str):
            path = str(path)
        if name == "list_dir":
            parts.append(tool_list_dir(root, path))
        elif name == "read_file":
            parts.append(tool_read_file(root, path))
        else:
            parts.append(f"ERROR: unknown tool {name!r}")
    return "\n\n".join(parts)
