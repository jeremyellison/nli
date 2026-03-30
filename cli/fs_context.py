"""Filesystem context: read root, @path parsing, tree snapshot, exploration tools."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

# Caps (keep prompts bounded)
MAX_TREE_DEPTH = 5
MAX_TREE_ENTRIES = 250
MAX_LIST_DIR_ENTRIES = 100
MAX_FILE_BYTES = 80_000
MAX_TOOL_OUTPUT_BYTES = 120_000

PRIMARY_LABEL = "project"

AT_PATH_RE = re.compile(r"@([^\s@]+)")
_LABEL_SAFE = re.compile(r"[^a-zA-Z0-9_]+")


@dataclass(frozen=True)
class ToolRoots:
    """Labeled filesystem roots for list_dir / read_file tools."""

    by_label: dict[str, Path]
    default_label: str
    primary_label: str | None


def _basename_label(path: Path) -> str:
    name = path.name or path.resolve().name
    if not name:
        return "root"
    s = _LABEL_SAFE.sub("_", name).strip("_")
    return s if s else "root"


def _alloc_label(path: Path, used: set[str]) -> str:
    base = _basename_label(path)
    if base not in used:
        used.add(base)
        return base
    n = 2
    while f"{base}_{n}" in used:
        n += 1
    label = f"{base}_{n}"
    used.add(label)
    return label


def resolve_explore_root(config_value: str, cli_override: str | None) -> Path | None:
    """
    Empty string = no primary read root labeled "project". @ paths are always
    resolved explicitly (cwd-relative or absolute); directory @ paths can still
    add labeled roots and enable exploration when present.
    'cwd' or '.' = process cwd as primary read root.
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
    if rel.startswith("/") or rel.startswith(".."):
        return None
    if rel in ("", "."):
        target = root
    else:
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


def build_tree_snapshot(
    root: Path,
    *,
    max_depth: int = MAX_TREE_DEPTH,
    max_entries: int = MAX_TREE_ENTRIES,
    root_label: str | None = None,
) -> str:
    """Indented tree of paths under root (names only)."""
    root = root.resolve()
    tag = f"{root_label}: " if root_label else ""
    lines: list[str] = [f"({tag}read root: {root})"]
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
    heading = (
        f"### Directory tree (root: {root_label})\n"
        if root_label
        else "### Directory tree (read root)\n"
    )
    return heading + "\n".join(lines)


def tool_list_dir(base: Path, rel: str, *, root_label: str) -> str:
    target = safe_join(base, rel)
    if target is None:
        return f"ERROR: path outside root {root_label!r}: {rel!r}"
    if not target.exists():
        return f"ERROR: does not exist: root={root_label!r} path={rel!r}"
    if not target.is_dir():
        return f"ERROR: not a directory: root={root_label!r} path={rel!r}"
    try:
        names = sorted(os.listdir(target), key=str.lower)
    except OSError as e:
        return f"ERROR: {e}"
    lines = [
        f"list_dir root={root_label!r} path={rel!r} "
        f"({len(names)} entries, showing up to {MAX_LIST_DIR_ENTRIES}):"
    ]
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


def tool_read_file(base: Path, rel: str, *, root_label: str) -> str:
    target = safe_join(base, rel)
    if target is None:
        return f"ERROR: path outside root {root_label!r}: {rel!r}"
    if not target.is_file():
        return f"ERROR: not a file: root={root_label!r} path={rel!r}"
    content, truncated = read_file_bounded(target)
    header = (
        f"read_file root={root_label!r} path={rel!r}"
        + (" (truncated)" if truncated else "")
    )
    out = f"{header}:\n--- BEGIN FILE ---\n{content}\n--- END FILE ---"
    if len(out) > MAX_TOOL_OUTPUT_BYTES:
        return out[:MAX_TOOL_OUTPUT_BYTES] + "\n… (truncated)"
    return out


def run_tools(roots: ToolRoots, tools: list) -> str:
    """Execute tool dicts: name, path, optional root (label)."""
    if not isinstance(tools, list):
        return "ERROR: tools must be a list"
    parts: list[str] = []
    valid = ", ".join(sorted(roots.by_label))
    for i, t in enumerate(tools):
        if not isinstance(t, dict):
            parts.append(f"tool {i}: ERROR: not an object")
            continue
        name = t.get("name", "")
        path = t.get("path", ".")
        if not isinstance(path, str):
            path = str(path)
        raw_root = t.get("root")
        if isinstance(raw_root, str) and raw_root.strip():
            label = raw_root.strip()
        else:
            label = roots.default_label
        if label not in roots.by_label:
            parts.append(
                f"ERROR: unknown root {label!r} (valid: {valid})"
            )
            continue
        base = roots.by_label[label]
        if name == "list_dir":
            parts.append(tool_list_dir(base, path, root_label=label))
        elif name == "read_file":
            parts.append(tool_read_file(base, path, root_label=label))
        else:
            parts.append(f"ERROR: unknown tool {name!r}")
    return "\n\n".join(parts)


def process_at_paths(
    path_strings: list[str],
    reserved_labels: set[str] | None = None,
) -> tuple[str, list[str], dict[str, Path]]:
    """
    Resolve @ paths explicitly (cwd-relative or absolute). Attach file contents;
    register directories as extra labeled roots (caller merges with primary).

    *reserved_labels* prevents collisions with labels the caller already owns
    (e.g. ``{"project"}`` when a primary read root exists).

    Returns (static_markdown_block, warnings, extra_roots label -> resolved dir).
    """
    warnings: list[str] = []
    file_sections: list[str] = []
    dir_sections: list[str] = []
    extra_roots: dict[str, Path] = {}
    label_used: set[str] = set(reserved_labels) if reserved_labels else set()

    for rel in path_strings:
        target = resolve_at_path_explicit(rel)
        if target is None:
            warnings.append(f"@ path invalid (skipped): {rel!r}")
            continue
        try:
            if not target.exists():
                warnings.append(f"@ path does not exist (skipped): {rel}")
                continue
        except OSError as e:
            warnings.append(f"@ path inaccessible (skipped): {rel} ({e})")
            continue

        if target.is_file():
            content, _ = read_file_bounded(target)
            file_sections.append(f"#### {rel}\n--- BEGIN FILE ---\n{content}\n--- END FILE ---")
            continue

        if target.is_dir():
            rp = target.resolve()
            label = _alloc_label(rp, label_used)
            extra_roots[label] = rp
            listing = tool_list_dir(rp, ".", root_label=label)
            dir_sections.append(f"#### @{rel} (read root `{label}`)\n--- BEGIN LISTING ---\n{listing}\n--- END LISTING ---")
            continue

        warnings.append(f"@ path not a file or directory (skipped): {rel}")

    parts: list[str] = []
    if file_sections:
        parts.append("### Files (from @path in query)\n\n" + "\n\n".join(file_sections))
    if dir_sections:
        parts.append(
            "### Directories (from @path in query)\n\n" + "\n\n".join(dir_sections)
        )
    return "\n\n".join(parts), warnings, extra_roots


def build_tool_roots(
    primary: Path | None,
    extra_from_at: dict[str, Path],
    warnings: list[str],
) -> ToolRoots | None:
    """
    Merge configured read root (`project`) with @ directory roots. Dedupe by
    resolved path. Returns None if no roots (no exploration).
    """
    by_label: dict[str, Path] = {}
    resolved_seen: set[Path] = set()

    if primary is not None:
        pr = primary.resolve()
        by_label[PRIMARY_LABEL] = pr
        resolved_seen.add(pr)

    for label, pth in extra_from_at.items():
        rp = pth.resolve()
        if rp in resolved_seen:
            warnings.append(
                f"@ directory same as existing read root (skipped as extra): {rp}"
            )
            continue
        by_label[label] = rp
        resolved_seen.add(rp)

    if not by_label:
        return None

    if PRIMARY_LABEL in by_label:
        default_label = PRIMARY_LABEL
    elif len(by_label) == 1:
        default_label = next(iter(by_label))
    else:
        default_label = next(iter(by_label))

    primary_label = PRIMARY_LABEL if primary is not None else None
    return ToolRoots(
        by_label=by_label,
        default_label=default_label,
        primary_label=primary_label,
    )


def format_read_roots_for_prompt(roots: ToolRoots) -> str:
    lines = ["READ_ROOTS (tools may only read inside these directories):"]
    for label, p in roots.by_label.items():
        lines.append(f"  {label}: {p.resolve()}")
    return "\n".join(lines)
