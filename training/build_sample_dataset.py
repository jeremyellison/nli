#!/usr/bin/env python3
"""Regenerate training/data/sft_examples.jsonl from cli.context.SYSTEM_PROMPT."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cli.context import SYSTEM_PROMPT  # noqa: E402

# (scenario_id, user_text, command, explanation)
_ROWS: list[tuple[str, str, str, str]] = [
    ("docker_ps", "list running docker containers", "docker ps", "Lists running containers."),
    ("docker_ps", "show me all active docker containers", "docker ps", "Same as docker ps."),
    ("docker_stop_all", "stop every running docker container", "docker stop $(docker ps -q)", "Stops all running container IDs."),
    ("find_large", "find files larger than 100mb in the current directory", "find . -type f -size +100M", "Finds files over 100 MiB recursively."),
    ("find_large", "search this folder for huge files over 50 megabytes", "find . -type f -size +50M", "Uses find size predicate."),
    ("git_status", "what is the git status of this repo", "git status", "Shows working tree state."),
    ("git_status", "show modified files in git", "git status -s", "Short status output."),
    ("list_home", "list my home directory", "ls ~", "Lists home folder."),
    ("port_kill", "kill whatever is listening on port 8080", "lsof -ti:8080 | xargs kill -9", "Finds PID on port and kills."),
    ("tar_gzip", "tar gzip the folder myproject into backup.tar.gz", "tar -czvf backup.tar.gz myproject", "Creates compressed archive."),
    ("grep_env", "show lines containing PATH in my environment", "env | grep PATH", "Filters env for PATH."),
    ("disk_usage", "disk usage of current directory human readable", "du -sh .", "Summarize disk use here."),
    ("mkdir_p", "create directory foo/bar if missing", "mkdir -p foo/bar", "Creates parent dirs as needed."),
    ("curl_head", "fetch only HTTP headers from https://example.com", "curl -I https://example.com", "HEAD request with curl."),
]

_OUT = Path(__file__).resolve().parent / "data" / "sft_examples.jsonl"


def main() -> int:
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(_OUT, "w", encoding="utf-8") as f:
        for sid, user, cmd, expl in _ROWS:
            assistant = json.dumps({"command": cmd, "explanation": expl}, ensure_ascii=False)
            row = {
                "scenario_id": sid,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {_OUT} ({len(_ROWS)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
