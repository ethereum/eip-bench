"""Build-once artifacts of scored candidate trees: shared by every scoring component and process on a host, evictable.

The first component that needs one of these binaries builds it and publishes it here, and every later one reuses it
instead of compiling the tree again. Every entry is keyed by the scored tree's key (eip_bench.workspace.scored_tree:
sha256 of the base id, the protected set and the effective patch), so it is only ever reused for that exact tree:

    $EIPBENCH_WORK/resource/evm-cache/<key>/evm               geth `evm` (direct, resource, attacks)
    $EIPBENCH_WORK/direct/nethtest-cache/<key>-<id>/nethtest/ Nethermind nethtest (direct, resource, attacks); <id>:
                                                              its scoring-only patches (clients.nethermind.nethtest_key)
    $EIPBENCH_WORK/reth/bins/<key>/                           reth + eest-runner (clients.reth, built once since #114)
    $EIPBENCH_WORK/direct/evm-cache/<key>/evm                 host evm (offline unit tests only)

Rules:
- an artifact appears atomically (built into a temporary sibling, renamed) under the entry's lock (`<entry>/.lock`, or
  `<root>/<entry>.lock` for reth): a reader never sees a partial file, and two processes never build one entry twice;
- a reader `touch()`es the entry's `.used` marker, so eviction (`prune`) sees when it was last needed;
- an entry is evicted only when it was not used for `min_idle_s` (longer than any component's wall deadline,
  eip_bench.plugins.protocol.DEADLINES_S) and its lock is free; it is first renamed out of place, then removed. A missing entry is
  never an error: the component builds it again.

Hosts prune with `python -m eip_bench.workspace.build_cache prune --budget-gb N` (cron / their disk-guard loops).
"""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..config import WORK

USED = ".used"
# Longest component wall deadline (eip_bench.plugins.protocol.DEADLINES_S: 4 h) + margin: an entry touched less than this long ago
# may still be mounted into a running container.
MIN_IDLE_S = 5 * 3600


def roots() -> list[Path]:
    """The artifact caches of this host (EIPBENCH_WORK)."""
    return [WORK / "resource" / "evm-cache", WORK / "direct" / "nethtest-cache", WORK / "reth" / "bins",
            WORK / "direct" / "evm-cache"]


def touch(entry: Path) -> None:
    """Record a use of `entry` (best effort: a read-only or vanished entry is not an error)."""
    try:
        (Path(entry) / USED).touch()
    except OSError:
        pass


def last_used(entry: Path) -> float:
    """When `entry` was last published or used (mtime of `.used`, else of the entry directory)."""
    for p in (entry / USED, entry):
        try:
            return p.stat().st_mtime
        except OSError:
            continue
    return 0.0


def publish(entry: Path, name: str, fill: Callable[[Path], None], *, ready: Callable[[Path], bool] | None = None,
            lock_timeout: float = 600, note: str = "") -> Path:
    """Put the artifact `entry/name` in place unless it is already there: `fill(tmp)` writes it to a temporary sibling
    path (a file or a directory), which is renamed into place under the entry's lock. `ready(path)` says whether a
    present artifact is complete (default: it exists). Returns the artifact's path. Raises what `fill` raises (nothing
    is left behind) and TimeoutError when the lock stays busy."""
    from ..runtime.lifecycle import flock_wait
    ready = ready or (lambda p: p.exists())
    dest = Path(entry) / name
    if ready(dest):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest.parent / ".lock", "w") as lk:
        flock_wait(lk, lock_timeout, f"the cache lock of {dest.parent.name}")
        if ready(dest):
            return dest
        tmp = dest.with_name(f".{name}.tmp{os.getpid()}-{uuid.uuid4().hex[:6]}")
        try:
            fill(tmp)
            if dest.is_dir() and not dest.is_symlink():      # an incomplete leftover (ready() is false): nobody reads it
                shutil.rmtree(dest)
            elif dest.exists() or dest.is_symlink():
                dest.unlink()
            tmp.rename(dest)
        except BaseException:
            if tmp.is_dir() and not tmp.is_symlink():
                shutil.rmtree(tmp, ignore_errors=True)
            else:
                tmp.unlink(missing_ok=True)
            raise
        if note:
            (dest.parent / "src.txt").write_text(note.rstrip("\n") + "\n")
        touch(dest.parent)
    return dest


# ------------------------------------------------------------------ eviction

@dataclass
class Entry:
    path: Path
    used: float
    size: int


def _size(p: Path) -> int:
    n = 0
    for root, dirs, files in os.walk(p):
        for f in files:
            try:
                n += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return n


def entries(root: Path) -> list[Entry]:
    if not root.is_dir():
        return []
    out = []
    for p in root.iterdir():
        if p.is_dir() and not p.is_symlink() and not p.name.startswith("."):
            out.append(Entry(p, last_used(p), _size(p)))
    return out


def _evict(e: Entry) -> bool:
    """Remove one entry if nobody holds its lock (a build in progress). Renamed out of place first, so a reader that
    looks it up from now on rebuilds instead of finding half of it."""
    locks = [e.path / ".lock", e.path.with_name(e.path.name + ".lock")]
    held = []
    try:
        for lp in locks:
            if not lp.exists():
                continue
            f = open(lp, "a")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                return False
            held.append(f)
        trash = e.path.with_name(f".evicted-{e.path.name}-{os.getpid()}-{uuid.uuid4().hex[:6]}")
        try:
            e.path.rename(trash)
        except OSError:
            return False
    finally:
        for f in held:
            f.close()
    shutil.rmtree(trash, ignore_errors=True)
    for lp in locks[1:]:
        lp.unlink(missing_ok=True)      # the sibling lock file of a reth entry
    return True


def prune(roots_: list[Path] | None = None, *, max_age_s: float | None = None, budget_bytes: int | None = None,
          min_idle_s: float = MIN_IDLE_S, now: float | None = None, dry_run: bool = False) -> dict:
    """Evict entries unused for `max_age_s`, then the least recently used ones until the caches fit `budget_bytes`.
    Entries used within `min_idle_s` are never evicted (they may be mounted in a running container), whatever the
    budget. Leftovers of crashed evictions/builds (`.evicted-*`, `.*.tmp*` older than min_idle_s) are removed too.
    Returns {"evicted": [...], "kept_bytes": n, "freed_bytes": n}."""
    now = time.time() if now is None else now
    rs = roots() if roots_ is None else roots_
    all_e = [e for r in rs for e in entries(r)]
    for r in rs:     # leftovers
        if r.is_dir():
            for p in r.iterdir():
                if p.name.startswith(".evicted-") and not dry_run:
                    shutil.rmtree(p, ignore_errors=True)
    evicted: list[Entry] = []

    def drop(e: Entry) -> None:
        if dry_run or _evict(e):
            evicted.append(e)

    idle = [e for e in all_e if now - e.used >= min_idle_s]
    if max_age_s is not None:
        for e in idle:
            if now - e.used >= max_age_s:
                drop(e)
    if budget_bytes is not None:
        gone = {e.path for e in evicted}
        total = sum(e.size for e in all_e if e.path not in gone)
        for e in sorted((e for e in idle if e.path not in gone), key=lambda e: e.used):
            if total <= budget_bytes:
                break
            drop(e)
            if evicted and evicted[-1] is e:
                total -= e.size
    freed = sum(e.size for e in evicted)
    return {"evicted": [str(e.path) for e in evicted], "freed_bytes": freed,
            "kept_bytes": sum(e.size for e in all_e) - freed}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eip_bench.workspace.build_cache", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prune", help="evict unused entries (age and/or size budget)")
    p.add_argument("--max-age-h", type=float, default=None, help="evict entries unused for this many hours")
    p.add_argument("--budget-gb", type=float, default=None, help="then evict least recently used until under this size")
    p.add_argument("--min-idle-h", type=float, default=MIN_IDLE_S / 3600, help="never evict entries used more recently")
    p.add_argument("--dry-run", action="store_true")
    sub.add_parser("du", help="size and entry count per cache root")
    a = ap.parse_args(argv)
    if a.cmd == "du":
        for r in roots():
            es = entries(r)
            print(f"{sum(e.size for e in es) / 1e9:8.2f} GB {len(es):6d} entries  {r}")
        return 0
    res = prune(max_age_s=None if a.max_age_h is None else a.max_age_h * 3600,
                budget_bytes=None if a.budget_gb is None else int(a.budget_gb * 1e9),
                min_idle_s=a.min_idle_h * 3600, dry_run=a.dry_run)
    print(f"{'would evict' if a.dry_run else 'evicted'} {len(res['evicted'])} entries, "
          f"{res['freed_bytes'] / 1e9:.2f} GB; {res['kept_bytes'] / 1e9:.2f} GB kept")
    return 0


if __name__ == "__main__":
    sys.exit(main())
