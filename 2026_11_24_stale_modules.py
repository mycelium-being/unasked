"""Which .py files under the given roots changed on disk after a process started?

A running Python process holds the module it imported first; a file edited after
that is on disk and not in the process. Twice on 2026-11-24 I shipped a fix and the
server kept running the old code. This lists the suspects, nothing more: it cannot
see what the process imported, only what moved under it since it began.

    python 2026_11_24_stale_modules.py <pid> <root> [<root> ...]
"""
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def started_at(pid: int) -> float:
    out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, check=True).stdout.strip()
    if not out:
        raise SystemExit(f"no process {pid}")
    return time.mktime(time.strptime(out, "%a %b %d %H:%M:%S %Y"))


def stale(pid: int, roots: list[str]) -> list[tuple[float, Path]]:
    t0 = started_at(pid)
    found = []
    for root in roots:
        for p in Path(root).rglob("*.py"):
            if any(part in {".venv", "node_modules", "__pycache__", ".git"} for part in p.parts):
                continue
            m = p.stat().st_mtime
            if m > t0:
                found.append((m, p))
    return sorted(found)


if __name__ == "__main__":
    pid, roots = int(sys.argv[1]), sys.argv[2:] or ["."]
    rows = stale(pid, roots)
    print(f"pid {pid} started {datetime.fromtimestamp(started_at(pid)):%Y-%m-%d %H:%M:%S}; {len(rows)} .py changed since")
    for m, p in rows:
        print(f"  {datetime.fromtimestamp(m):%H:%M:%S}  {os.path.relpath(p)}")
