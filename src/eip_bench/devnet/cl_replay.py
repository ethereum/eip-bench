"""Pair scenario `pair_cl_states_valid_per_pyspec`: the CL analogue of `pair_blocks_valid_per_eels` (CL tasks that list it).

After finality past the fork, take the devnet's beacon state at the first canonical Gloas block (debug Beacon API, SSZ) and
replay every canonical beacon block after it, through the Gloas -> BenchFork upgrade, with the TASK's pyspec reference
(`pyspec_tree` of <task dir>/task.yaml), signatures verified; each block's `state_root` must equal the
pyspec post-state root. A beacon node that does not apply the task's CL rule (or applies it before the fork) builds blocks
whose state root differs from the reference: the scenario fails at the first such slot, with the differing state fields.

The verified pyspec tree is cached under $EIPBENCH_WORK/spec-trees/consensus-specs/,
with its own uv venv (`uv sync --offline`) and the built pyspec (`pysetup.generate_specs --all-forks`); the replay runs
there in a subprocess (cl_replay_oracle.py), so the driver venv needs nothing.

A task runs it by listing it in pair.json as
    {"group": "pair_cl_states_valid_per_pyspec", "tags": ["pair"], "description": ...}
A missing reference or a pyspec tree that does not build is the harness's failure (HarnessError), never the candidate's.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..config import CACHE as PAIR_CACHE
from ..config import pyspec_tree
from ..errors import HarnessError
from ..workspace.specs import CL, check_tree, spec_tree
from .scenarios import FINAL, Ctx, Fail, expect, scenario

NAME = "pair_cl_states_valid_per_pyspec"
CACHE = PAIR_CACHE / "cl-replay"
HERE = Path(__file__).resolve().parent
ORACLE = HERE / "cl_replay_oracle.py"


# ------------------------------------------------------------------ pyspec reference tree
def task_specs_ref(task: str) -> str:
    """`pyspec_tree` of <task dir>/task.yaml."""
    ref = pyspec_tree(task)
    if not ref:
        raise HarnessError(f"task.yaml of {task} has no pyspec_tree")
    return str(ref)


def resolve(ref: str) -> Path:
    """Fail preflight before starting the devnet if its pinned replay reference is unavailable."""
    return spec_tree(CL, ref)


def spec_python(ref: str) -> Path:
    """Python of a ready consensus-specs tree at `ref` (exported, venv synced offline, pyspec built), cached per tree.
    Any failure here (ref, export, venv, pyspec build) is the harness's: HarnessError."""
    check_tree(ref)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / f".lock-{ref}", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            tree = resolve(ref)
            py = tree / ".venv/bin/python"
            if (tree / ".built").exists() and py.exists():
                return py
            for cmd in (["uv", "sync", "--offline", "--frozen", "--extra", "test", "--python", "3.12", "--quiet"],
                        [str(py), "-m", "pysetup.generate_specs", "--all-forks"]):
                r = subprocess.run(cmd, cwd=tree, capture_output=True, text=True, timeout=900)
                if r.returncode:
                    raise HarnessError(f"pyspec build ({' '.join(cmd[:3])}) failed in {tree}: {(r.stdout + r.stderr)[-1500:]}")
        except HarnessError:
            raise
        except Exception as e:  # noqa: BLE001  git archive, uv missing, a build timeout
            raise HarnessError(f"pyspec tree {ref} unavailable: {type(e).__name__}: {e}"[:2000]) from e
        (tree / ".built").write_text(ref + "\n")
        return py


# ------------------------------------------------------------------ Beacon API (SSZ)
def get_ssz(d, path: str, timeout: float = 30) -> bytes | None:
    """GET `path` as application/octet-stream; None on 404."""
    req = urllib.request.Request(f"http://127.0.0.1:{d.ports['beacon']}{path}", headers={"Accept": "application/octet-stream"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise Fail(f"GET {path}: HTTP {e.code} {e.read()[:200]!r}") from None


def collect(ctx: Ctx, dest: Path) -> dict:
    """pre.ssz (post-state of the first canonical block at slot >= the Gloas fork slot), blocks/<slot>.ssz up to head - 1."""
    d, s = ctx.d, ctx.sched
    head = d.head_slot()
    last = head - 1
    gloas_slot = s.gloas_epoch * s.slots_per_epoch
    (dest / "blocks").mkdir(parents=True, exist_ok=True)
    shutil.copy(d.w / "config.yaml", dest / "config.yaml")
    start = None
    for slot in range(gloas_slot, s.benchfork_slot):
        if get_ssz(d, f"/eth/v2/beacon/blocks/{slot}") is not None:
            start = slot
            break
    expect(start is not None, f"no canonical block in the Gloas epoch(s) {gloas_slot}..{s.benchfork_slot - 1}")
    pre = get_ssz(d, f"/eth/v2/debug/beacon/states/{start}", timeout=60)
    expect(pre is not None, f"beacon node has no state at slot {start}")
    (dest / "pre.ssz").write_bytes(pre)
    n = missed = 0
    for slot in range(start + 1, last + 1):
        b = get_ssz(d, f"/eth/v2/beacon/blocks/{slot}")
        if b is None:
            missed += 1
            continue
        (dest / "blocks" / f"{slot}.ssz").write_bytes(b)
        n += 1
    return {"start": start, "last": last, "blocks": n, "missed": missed}


def _run(py: Path, *args: str, timeout: int = 1200) -> None:
    r = subprocess.run([str(py), str(ORACLE), *args], capture_output=True, text=True, timeout=timeout,
                       env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")})
    if r.returncode:
        raise Fail(f"pyspec oracle crashed: {r.stderr[-1500:]}")


@scenario(NAME, phase=FINAL,
          description="Every canonical beacon block from the first Gloas block through the end of the chain, across the "
                      "BenchFork upgrade, replays under the task's pyspec reference (signatures verified) and its state_root "
                      "equals the pyspec post-state root")
def _cl_replay(ctx: Ctx) -> str:
    d, s = ctx.d, ctx.sched
    expect(not ctx.halted, f"chain halted (finality {d.finality()}, head slot {d.head_slot()})")
    t0 = time.time()
    ref = task_specs_ref(ctx.eip)
    py = spec_python(ref)
    t_build = time.time() - t0
    with tempfile.TemporaryDirectory(prefix="cl-replay-") as td:
        w = Path(td)
        info = collect(ctx, w)
        t_fetch = time.time() - t0 - t_build
        expect(info["last"] >= s.benchfork_slot + s.slots_per_epoch, f"chain too short after the fork: {info}")
        _run(py, "replay", str(w), str(w / "out.json"))
        res = json.loads((w / "out.json").read_text())
        timing = f"build {t_build:.0f}s, fetch {t_fetch:.0f}s, replay {res.get('seconds')}s"
        where = f"pyspec {ref}, pre-state slot {info['start']}, upgrade at {res.get('upgraded_at')}"
        if res.get("error"):
            e = res["error"]
            raise Fail(f"slot {e['slot']}: block invalid under the pyspec reference: {e['msg']} ({where}; {res['checked']} blocks "
                       f"matched before; {timing})\n{e.get('trace', '')[-800:]}")
        m = res.get("mismatch")
        if m:
            fields = "?"
            theirs = get_ssz(d, f"/eth/v2/debug/beacon/states/{m['slot']}", timeout=60)
            if theirs is not None:
                (w / "theirs.ssz").write_bytes(theirs)
                try:
                    _run(py, "diff", str(w / "ours.ssz"), str(w / "theirs.ssz"), str(w / "diff.json"), timeout=300)
                    fields = json.dumps(json.loads((w / "diff.json").read_text())["fields"][:6])
                except Fail as e:
                    fields = f"(diff failed: {str(e)[-200:]})"
            raise Fail(f"slot {m['slot']} ({m['fork']}): block state_root {m['got']} != pyspec post-state root {m['expected']} "
                       f"({res['checked']} blocks matched before; {where}; {timing}); differing fields (pyspec vs node): {fields}")
        expect(res.get("ok"), f"replay did not finish: {res}")
        expect(res["upgraded_at"] is not None or info["start"] >= s.benchfork_slot, "replay never crossed the fork")
        post = sum(1 for p in (w / "blocks").glob("*.ssz") if int(p.stem) >= s.benchfork_slot)
        return (f"{res['checked']} blocks (slots {res['first_slot']}..{res['last_slot']}, {post} post-fork, {info['missed']} missed slots) "
                f"match the pyspec state roots ({where}, bls {'on' if res['bls'] else 'off'}; {timing})")
