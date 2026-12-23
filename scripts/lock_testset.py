#!/usr/bin/env python3
"""Write tasks/testset.lock.json, the frozen and versioned test set.

For every task of a private authoring copy the lock pins the sha256 of its tests.json and the hash of its other task files
(eip_bench.runtime.provenance.task_hashes) and, with --work, the file count and manifest hash of its hidden data in
that work dir (a scoring host's $EIPBENCH_WORK, provenance.hidden_data). Without --work the lock keeps the hidden data
it pins. Any change to what it pins bumps its version (1 for the first lock): the change lands as that version, with
its entry in tests/fixtures/testset_versions.jsonl (version, date, tasks, root cause). CI
(tests/test_testset_lock.py) fails until both are there.

    uv run python scripts/lock_testset.py --source DIR [--work DIR] [--lock FILE]

Prints the version, the tasks whose entries changed and what changed in each. A lock edited by hand or merged from two
branches (its digest is not its content's) gets a new version too: resolve a conflict in it by taking either side, then
run the script again.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path


def changes(old: dict | None, new: dict) -> dict[str, list[str]]:
    """{task: what changed} between two locks' task entries."""
    was = (old or {}).get("tasks") or {}
    out = {}
    for t in sorted(set(was) | set(new["tasks"])):
        a, b = was.get(t), new["tasks"].get(t)
        if a is None or b is None:
            out[t] = ["added" if a is None else "removed"]
        elif what := [name for k, name in (("tests_json", "tests.json"), ("task_files", "task files"),
                                           ("hidden", "hidden data")) if a.get(k) != b.get(k)]:
            out[t] = what
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="lock_testset.py", description="Write the test-set lock (tasks/testset.lock.json) "
                                 "from the private source, bumping its version on any change.")
    ap.add_argument("--work", type=Path, help="a scoring host's work dir ($EIPBENCH_WORK): also pin every task's "
                    "hidden data there")
    ap.add_argument("--lock", type=Path, help="the lock file (default tasks/testset.lock.json)")
    ap.add_argument("--source", type=Path, help="private working copy containing tasks/ (required for in-place edits)")
    a = ap.parse_args(argv)
    from eip_bench import config
    if a.source:
        config.authoring_source(a.source.resolve())
    elif not a.lock:
        ap.error("specify --source to edit a working copy, or --lock for a separate output")
    if (a.lock or config.TESTSET_LOCK).resolve().is_relative_to(config.DATASET.resolve()):
        ap.error("cannot modify an installed dataset")
    from eip_bench.config import TESTSET_LOCK
    from eip_bench.runtime.provenance import dump_lock, next_lock, read_lock
    path = a.lock or TESTSET_LOCK
    if a.work is not None and not a.work.is_dir():
        raise SystemExit(f"--work {a.work}: no such directory")
    try:
        old = read_lock(path, verify=False)
    except ValueError as e:
        raise SystemExit(f"{e}. Resolve it (take either side of a conflict), then run again.") from None
    new = next_lock(old, a.work.resolve() if a.work else None)
    if a.work is not None:
        empty = sorted(t for t, e in new["tasks"].items() if not e["hidden"]["files"])
        if len(empty) == len(new["tasks"]):
            raise SystemExit(f"no task has hidden data in {a.work}: is it a work dir?")
        if empty:
            print(f"note: {len(empty)} task(s) have no hidden data in {a.work}, pinned as none: "
                  + ", ".join(empty[:10]) + (", ..." if len(empty) > 10 else ""), file=sys.stderr)
    if new == old:
        print(f"test set {new['version']} unchanged (digest {new['digest'][:12]}): {path}")
        return
    path.write_text(dump_lock(new))
    if old is not None and new["version"] == old["version"]:   # its digest names the checkout's content
        print(f"test set {new['version']} (digest {new['digest'][:12]}) rewritten from the checkout, as its digest "
              f"names it: {path}")
        return
    diff = changes(old, new)
    was = f"{old['version']} -> " if old else ""
    print(f"test set {was}{new['version']} (digest {new['digest'][:12]}): {len(diff)} task(s) changed, {path}")
    for t, what in diff.items():
        print(f"  {t}: {', '.join(what)}")
    names = ", ".join(diff) if len(diff) <= 10 else f"{len(diff)} tasks"
    print("Fill in the cause and append this record to tests/fixtures/testset_versions.jsonl")
    print(json.dumps({"version": new["version"], "date": date.today().isoformat(), "tasks": names, "cause": ""}))


if __name__ == "__main__":
    main()
