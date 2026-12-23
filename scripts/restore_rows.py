#!/usr/bin/env python3
"""Rebuild eip-bench run dirs from eip-bench-results row folders, to rescore them with `run --replay`.

A row folder holds attempt.json (the run's result.json plus "run", the run dir's name), <checkout>.diff (its
final.<checkout>.diff), inputs.tar.zst (fixtures-visible/ of the run: the groups the agent saw), spec.md and
transcript.jsonl.zst. The run dir gets result.json, final.<checkout>.diff, fixtures-visible/, spec.md, transcript.jsonl
and an EMPTY <checkout>/ dir per diff, so that record_attempt lists the checkout and effective_patch falls back to the
stored diff (no workspace .git). The scorer applies the diff to the task's pinned base tree (scored_tree.Base), as it
does for an original run dir. The run dir gets no hidden/, even from an archive that still holds one (a backup that
scripts/strip_hidden.py has not stripped): direct scores the hidden set the scorer rebuilds from this host's fixtures
of the task, every group but the ones in fixtures-visible/ (scored_tree.hidden_fixtures). The replay reads from the
transcript whether the attempt ended in an agent infra failure, as the harness does when an attempt ends
(runtime.benchmark.agent_infra: such a run dir is an attempt error, never scored as the model's work), and the row's
token usage. A run dir that has its result.json already is kept.

    python scripts/restore_rows.py RESULTS_DIR RUNS_DIR ROWS_FILE

ROWS_FILE lists row folders relative to RESULTS_DIR, one per line (large/<model>/<layer>/<task>[@<el>+<cl>],
small|medium/<model>/<layer>/<task>/<el>+<cl>). Prints one TSV line per row: the row, its run dir, the task and the
EL and CL clients it was attempted on. Needs zstd (and tar) for inputs.tar.zst and transcript.jsonl.zst.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def restore(src: Path, runs: Path) -> Path:
    """The run dir under `runs` of the row folder `src`, built from the folder unless it is there already."""
    a = json.loads((src / "attempt.json").read_text())
    name = a.pop("run")
    d = runs / name
    if (d / "result.json").is_file():
        return d
    tmp = runs / (name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    diffs = sorted(src.glob("*.diff"))
    if not diffs:
        print(f"# {src}: no diff files", file=sys.stderr)
    for f in diffs:
        shutil.copy2(f, tmp / f"final.{f.name}")
        (tmp / f.name[:-len(".diff")]).mkdir()
    if (src / "spec.md").is_file():
        shutil.copy2(src / "spec.md", tmp / "spec.md")
    if (src / "inputs.tar.zst").is_file():
        unzst = subprocess.Popen(["zstd", "-dqc", str(src / "inputs.tar.zst")], stdout=subprocess.PIPE)
        untar = subprocess.run(["tar", "-xf", "-", "-C", str(tmp), "fixtures-visible"], stdin=unzst.stdout)
        unzst.stdout.close()
        if unzst.wait() or untar.returncode:
            raise SystemExit(f"{src}/inputs.tar.zst: unpacking failed (zstd exit {unzst.returncode}, tar exit "
                             f"{untar.returncode})")
    if (src / "transcript.jsonl.zst").is_file():
        with open(tmp / "transcript.jsonl", "wb") as out:
            rc = subprocess.run(["zstd", "-dqc", str(src / "transcript.jsonl.zst")], stdout=out).returncode
        if rc:
            raise SystemExit(f"{src}/transcript.jsonl.zst: unpacking failed (zstd exit {rc})")
    (tmp / "result.json").write_text(json.dumps(a, indent=1))
    tmp.rename(d)
    return d


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="restore_rows.py", description="Run dirs for --replay from eip-bench-results "
                                 "row folders. Prints: row, run dir, task, EL client, CL client (TSV).")
    ap.add_argument("results", type=Path, help="the eip-bench-results checkout")
    ap.add_argument("runs", type=Path, help="where the run dirs go (created)")
    ap.add_argument("rows", type=Path, help="row folders relative to RESULTS, one per line")
    a = ap.parse_args(argv)
    res, runs = a.results.resolve(), a.runs.resolve()
    runs.mkdir(parents=True, exist_ok=True)
    for row in [x.strip() for x in a.rows.read_text().splitlines() if x.strip()]:
        d = restore(res / row, runs)
        cl = json.loads((d / "result.json").read_text()).get("clients") or {}
        task = row.split("/")[3].split("@")[0]     # a Large row of another pair than geth + Prysm: <task>@<el>+<cl>
        print("\t".join([row, str(d), task, cl.get("el", "geth"), cl.get("cl", "prysm")]), flush=True)


if __name__ == "__main__":
    main()
