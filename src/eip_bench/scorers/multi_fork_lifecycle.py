"""Long-horizon multi-fork lifecycle soak & genesis-sync scorer (`multi_fork_lifecycle`, issue #105 paradigm #8).

Configured per task via `<task dir>/multi_fork_lifecycle.json` and `<task dir>/verifiers/multi_fork_lifecycle.py`.
Runs multi-epoch soak scenarios (crossing BenchFork and optionally BenchFork2) followed by fresh-node genesis
sync verification, using `sys.modules` aliasing to prevent double-import registry splits.
"""
from __future__ import annotations

import argparse
import json
import re
import secrets
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..config import SPECS_PY, task_dir, task_groups, task_name
from ..devnet.image_build import CandidateBuildError, ensure_image
from ..devnet.roles import CLRole, ELRole, role_from_spec
from ..errors import HarnessError
from ..runtime.lifecycle import exit_on_sigterm
from ..workspace.base_trees import base_tree
from .devnet import geth_el_role, prysm_cl_role
from .live import exec_registered_cases, load_verifier_module, run_cl_verifier_driver
from .multi_node_devnet import cleanup_mnd_run


@dataclass
class LifecycleCase:
    name: str
    fn: Callable[["LifecycleCtx"], str | None]
    description: str = ""


CASES: dict[str, LifecycleCase] = {}


def lifecycle_case(name: str, *, description: str = ""):
    def deco(fn):
        CASES[name] = LifecycleCase(name, fn, description or (fn.__doc__ or "").strip())
        return fn
    return deco


class Fail(Exception):
    pass


def expect(cond: bool, msg: str) -> None:
    if not cond:
        raise Fail(msg)


@dataclass
class LifecycleCtx:
    eip: str
    el_role: ELRole
    cl_role: CLRole
    genesis_image: str
    run_id: str


@dataclass
class MultiForkLifecycleResult:
    per_case: dict[str, bool]
    details: dict[str, dict]
    score: float
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def _load_verifier(task: str) -> None:
    p = task_dir(task) / "verifiers" / "multi_fork_lifecycle.py"
    mod_name = f"eip_bench_task_mfl_{re.sub(r'\W', '_', task_name(task))}"
    load_verifier_module(p, mod_name, "eip_bench.scorers.multi_fork_lifecycle", sys.modules[__name__])


def score_multi_fork_lifecycle(
    run_dir: str | Path,
    task: str,
    *,
    el_role: ELRole | Callable[[dict], ELRole] | None = None,
    cl_role: CLRole | Callable[[dict], CLRole] | None = None,
    timeout: int = 3600,
    build_timeout: int = 3600,
) -> MultiForkLifecycleResult:
    t0 = time.time()
    cfg = task_groups(task, "multi_fork_lifecycle")
    if cfg is None:
        raise HarnessError(f"no multi_fork_lifecycle.json for {task}")
    names = [g["group"] for g in cfg.get("groups") or []]
    if not names:
        raise HarnessError(f"multi_fork_lifecycle.json for {task} lists no cases")
    extra: dict = {}
    try:
        el = el_role(extra) if callable(el_role) else (el_role or geth_el_role(base_tree(task, "go_ethereum"), build_timeout, extra))
        cl = cl_role(extra) if callable(cl_role) else (cl_role or prysm_cl_role(base_tree(task, "prysm"), build_timeout, extra))
    except CandidateBuildError as e:
        return MultiForkLifecycleResult({n: False for n in names}, {n: {"pass": False, "detail": str(e)[-1500:]} for n in names},
                                        0.0, round(time.time() - t0, 1), {**extra, "error": str(e)[-2000:]})
    genesis_img, _, _ = ensure_image("prysm", base_tree(task, "prysm"), build_timeout)
    per, sc = run_cl_verifier_driver(
        "multi_fork_lifecycle",
        lambda out, run_id: [
            str(SPECS_PY), "-m", "eip_bench.scorers.multi_fork_lifecycle",
            "--task", task_name(task), "--el-role", json.dumps(el.spec()), "--cl-role", json.dumps(cl.spec()),
            "--genesis-image", genesis_img, "--out", str(out), "--run-id", run_id, "--cases", *names,
        ],
        names, prefix="mfl-res-", timeout=timeout, cleanup_fn=cleanup_mnd_run, result_keys=("cases",),
    )
    return MultiForkLifecycleResult(per, sc, round(sum(per.values()) / len(per), 3), round(time.time() - t0, 1), extra)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--el-role", required=True)
    ap.add_argument("--cl-role", required=True)
    ap.add_argument("--genesis-image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--cases", nargs="+", required=True)
    a = ap.parse_args()
    exit_on_sigterm()
    _load_verifier(a.task)
    ctx = LifecycleCtx(
        eip=a.task,
        el_role=role_from_spec(json.loads(a.el_role)),
        cl_role=role_from_spec(json.loads(a.cl_role)),
        genesis_image=a.genesis_image,
        run_id=a.run_id or secrets.token_hex(3),
    )
    results = exec_registered_cases(CASES, a.cases, ctx, fail_exc=Fail, item_label="case")
    Path(a.out).write_text(json.dumps({"cases": results}, indent=1))


if __name__ == "__main__":
    main()
