"""Read named API keys from the repo's gitignored .env when they are not already in the environment.

Only the keys asked for are read; nothing else in .env is parsed or exported. Laptop-side only:
`scripts/sync_to_pod.sh` never copies .env to a pod.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_keys(*names: str, path: Path | None = None) -> list[str]:
    """Set each named variable from .env if it is unset or empty. Returns the names it set."""
    want = [n for n in names if not os.environ.get(n)]
    env = path or ROOT / ".env"
    if not want or not env.is_file():
        return []
    pat = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")
    found = []
    for line in env.read_text().splitlines():
        m = pat.match(line)
        if m and m.group(1) in want and m.group(1) not in found:
            val = m.group(2)
            if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
                val = val[1:-1]
            if val:
                os.environ[m.group(1)] = val
                found.append(m.group(1))
    return found
