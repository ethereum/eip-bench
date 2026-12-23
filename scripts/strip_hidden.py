#!/usr/bin/env python3
"""Strip the hidden test data out of an eip-bench-results checkout, so that the backup can be shared (issue #326).

The backup carried each EL run's hidden fixtures (hidden/ in its row folder's inputs.tar.zst) and the private
reference spec branches of the Large tasks (git bundles in harness/spec-branches). A rescore needs neither:
scripts/restore_rows.py restores fixtures-visible/ alone, the scorer rebuilds a run's hidden set from the scoring host's
fixtures (workspace.scored_tree.hidden_fixtures), and a row's provenance (row["provenance"]["task"]: the sha256 of
tests.json and the manifest hash of the hidden data) identifies what the row was scored on. This script

  - rewrites every inputs.tar.zst under RESULTS_DIR without its hidden/ members (also with a leading ./, and the
    AppleDouble ._hidden entry a macOS tar writes for the directory's metadata). Every other member, fixtures-visible/
    included, is kept as it was, in its order.
  - removes harness/spec-branches/
  - when there is a MANIFEST.json (the bytes and sha256 of every file), sets the entries of the archives to the files
    as they are now and drops the entries of harness/spec-branches/

    python scripts/strip_hidden.py RESULTS_DIR            dry run: prints what it would change, writes nothing
    python scripts/strip_hidden.py RESULTS_DIR --apply    writes, and prints what it changed

An archive is replaced through a temporary file and a rename, once its new form decompresses to exactly the kept
members, so running it again finishes an interrupted run and finds nothing to change in a stripped tree. An archive
that cannot be read or rewritten is left as it is and makes the exit status 1. A sparse checkout is refused: its row
folders outside the sparse set would keep their hidden/. Git history still holds the old archives and bundles, so a
copy to share needs a fresh history. Needs the zstd CLI.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ARCHIVE = "inputs.tar.zst"
SPEC_BRANCHES = "harness/spec-branches"
MANIFEST = "MANIFEST.json"
HIDDEN = frozenset({"hidden", "._hidden"})   # the run's hidden/, and the AppleDouble entry of its metadata (macOS tar)


def is_hidden(name: str) -> bool:
    """A member of the run's hidden/: its first path component, after any ./ or /, is hidden (or ._hidden)."""
    parts = [p for p in name.split("/") if p not in ("", ".")]
    return bool(parts) and parts[0] in HIDDEN


def zstd(args: list[str], data: bytes) -> bytes:
    """zstd `args` with `data` on stdin: its stdout. ValueError when it fails."""
    r = subprocess.run(["zstd", *args], input=data, capture_output=True)
    if r.returncode:
        raise ValueError(f"zstd {args[0]} exit {r.returncode}: {r.stderr.decode(errors='replace').strip()[-300:]}")
    return r.stdout


def names(tar: bytes) -> list[str]:
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        return t.getnames()


def strip(tar: bytes) -> tuple[bytes, list[tarfile.TarInfo], list[tarfile.TarInfo]] | None:
    """(the tar `tar` without its hidden/ members, the members dropped, the members kept), None when it has none."""
    with tarfile.open(fileobj=io.BytesIO(tar)) as src:
        members = src.getmembers()
        dropped = [m for m in members if is_hidden(m.name)]
        if not dropped:
            return None
        kept = [m for m in members if not is_hidden(m.name)]
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as dst:
            for m in kept:
                dst.addfile(m, src.extractfile(m) if m.isfile() else None)
    return out.getvalue(), dropped, kept


def entry(data: bytes) -> dict:
    """A MANIFEST.json entry."""
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def archives(root: Path) -> list[Path]:
    """Every inputs.tar.zst under `root` (.git left out), in path order."""
    out = []
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x != ".git"]
        out += [Path(d) / f for f in files if f == ARCHIVE]
    return sorted(out)


def sparse(root: Path) -> bool:
    """True when `root` is in a git checkout with sparse checkout on (the row folders outside it are not on disk).
    `git sparse-checkout` sets core.sparseCheckout in the worktree's config (.git/config.worktree), so the setting is
    read in every scope, and only inside a work tree."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True).stdout.strip()
    try:
        return (git("rev-parse", "--is-inside-work-tree") == "true"
                and git("config", "--bool", "core.sparseCheckout") == "true")
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="strip_hidden.py", description="Strip the hidden fixtures (hidden/ of every "
                                 "inputs.tar.zst) and the Large reference spec branches (harness/spec-branches) out of "
                                 "an eip-bench-results checkout. A dry run unless --apply.")
    ap.add_argument("results", type=Path, help="the eip-bench-results checkout (a full one, not sparse)")
    ap.add_argument("--apply", action="store_true", help="write the changes (default: print them and write nothing)")
    a = ap.parse_args(argv)
    root = a.results.resolve()
    if not root.is_dir():
        raise SystemExit(f"{root}: not a directory")
    if sparse(root):
        raise SystemExit(f"{root} is a sparse checkout: its row folders outside the sparse set would keep their "
                         f"hidden/. Strip a full checkout.")
    entries: dict[str, dict] = {}   # MANIFEST.json entries of the archives as they are on disk after this run
    stripped = unchanged = failed = 0
    for p in archives(root):
        rel, tmp = p.relative_to(root).as_posix(), p.with_name(p.name + ".tmp")
        try:
            old = p.read_bytes()
            got = strip(zstd(["-dqc"], old))
            if got is None:
                unchanged += 1
                entries[rel] = entry(old)
                continue
            new, dropped, kept = got
            line = (f"{rel}: {'dropped' if a.apply else 'would drop'} hidden/ ({sum(m.isfile() for m in dropped)} "
                    f"files, {sum(m.size for m in dropped if m.isfile())} bytes), kept {sum(m.isfile() for m in kept)} "
                    f"files")
            if a.apply:
                data = zstd(["-q", "-12", "-c"], new)   # -12, the level the export wrote them with
                if names(zstd(["-dqc"], data)) != [m.name for m in kept]:
                    raise ValueError("the rewritten archive does not hold exactly the kept members")
                tmp.write_bytes(data)
                shutil.copymode(p, tmp)
                os.replace(tmp, p)
                entries[rel] = entry(data)
                line += f", {len(old)} -> {len(data)} bytes"
            stripped += 1
            print(line, flush=True)
        except (OSError, ValueError, tarfile.TarError) as e:
            failed += 1
            tmp.unlink(missing_ok=True)
            print(f"{rel}: left as it is: {e}", file=sys.stderr, flush=True)
    sb = root / SPEC_BRANCHES
    if sb.is_dir():
        files = sorted(x for x in sb.rglob("*") if x.is_file())
        print(f"{SPEC_BRANCHES}/: {'removed' if a.apply else 'would remove'} {len(files)} files, "
              f"{sum(x.stat().st_size for x in files)} bytes", flush=True)
        if a.apply:
            shutil.rmtree(sb)
    mf = root / MANIFEST
    if mf.is_file():
        manifest = json.loads(mf.read_text())
        gone = [k for k in manifest if k.startswith(SPEC_BRANCHES + "/")]
        stale = [k for k, v in entries.items() if manifest.get(k) != v]   # a dry run adds the ones it would rewrite
        if a.apply and (gone or stale):
            for k in gone:
                del manifest[k]
            manifest.update({k: entries[k] for k in stale})
            tmp = mf.with_name(mf.name + ".tmp")
            tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True))   # the export's format
            os.replace(tmp, mf)
        n = len(stale) + (0 if a.apply else stripped)
        if n or gone:
            print(f"{MANIFEST}: {'updated' if a.apply else 'would update'} {n} archive entries, "
                  f"{'dropped' if a.apply else 'would drop'} {len(gone)} {SPEC_BRANCHES}/ entries", flush=True)
    dry = "" if a.apply else ". Dry run, nothing written: rerun with --apply to write."
    print(f"{'stripped' if a.apply else 'would strip'} {stripped} archives, {unchanged} without hidden/, "
          f"{failed} failed{dry}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
