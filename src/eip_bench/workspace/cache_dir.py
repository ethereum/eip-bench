"""Build-once cache directories shared by processes and worktrees (stdlib only).

A cached directory is built into a private temporary sibling and renamed into place under a file lock beside it. A
complete directory is never deleted or replaced: other processes may be reading it (a Hive consume, a CL scorer
copying an overlay, a full-node driver importing EELS). Only an incomplete leftover of a crashed builder is removed,
under the lock, where no reader can be using it (readers use a directory only once `complete(d)` holds).
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable

LOCK_TIMEOUT_S = 1800


def build_once(d: Path, complete: Callable[[Path], bool], build: Callable[[Path], None],
               on_done: Callable[[Path], None] | None = None, lock_timeout: float = LOCK_TIMEOUT_S) -> Path:
    """`d`, built by `build(tmp)` unless `complete(d)` already holds. `on_done(d)` runs under the lock right after the
    rename (e.g. writes a marker that `complete` checks). Raises what `build` raises (nothing is left behind)."""
    if complete(d):
        return d
    from ..runtime.lifecycle import flock_wait
    d.parent.mkdir(parents=True, exist_ok=True)
    with open(d.with_name(d.name + ".lock"), "w") as lk:
        flock_wait(lk, lock_timeout, f"the cache lock of {d}")
        if complete(d):           # another process built it while this one waited
            return d
        tmp = Path(tempfile.mkdtemp(dir=d.parent, prefix=f".{d.name}.tmp{os.getpid()}-"))
        os.chmod(tmp, 0o755)      # mounted read-only into scoring containers
        try:
            build(tmp)
            if d.is_symlink() or d.is_file():     # an incomplete leftover (complete() is false): nobody reads it
                d.unlink()
            elif d.exists():
                shutil.rmtree(d)
            tmp.rename(d)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        if on_done is not None:
            on_done(d)
    return d
