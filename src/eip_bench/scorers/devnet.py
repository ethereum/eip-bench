"""Pair-devnet scorer (tag `pair`): the candidate EL + the candidate CL run as a real devnet (default geth + Prysm).

Clients enter as devnet roles (pair/roles.py): `el_role` / `cl_role` are role objects or factories `f(extra) -> role`
that build the client's image from its gated tree (an adapter's `devnet_el` / `devnet_cl`). Without them the geth and
Prysm roles are built from `geth_tree` / `prysm_tree` (`geth_el_role`, `prysm_cl_role`) as below.

`score_pair(run_dir, task) -> PairResult`. `run_dir` holds `geth/` and `prysm/` candidate trees; a missing
one means "unmodified" (the task's geth / Prysm bases, eip_bench.workspace.base_trees). Images are built from the
trees (geth: hive_runner/Dockerfile.cand; Prysm: pair/Dockerfile.prysm, minimal preset) and cached by a
content hash of the tree, so an unmodified side is built once. Genesis is always produced with the BASE
Prysm image's prysmctl (a broken candidate cannot break genesis creation). One devnet per call, with the EL and
CL BenchFork at the same instant; the scenarios of <task dir>/pair.json run on it (pair/driver.py in the specs
venv), see pair/scenarios.py.

Candidate outcomes (a scenario failed, the candidate Prysm does not build with the minimal preset, a devnet that does
not start or produce block 1 while the base clients' control devnet does) are a PairResult. Everything else raises
HarnessError: base trees or the genesis Prysm unavailable, docker / devnet set-up failures, a driver that hung, crashed
or left no readable result, a scenario the chain could not exercise (Inconclusive) or whose reference environment
broke (the pyspec tree of the CL replay).

EIPBENCH_PAIR_FAIL_INCONCLUSIVE (opt-in, unset by default): comma-separated scenario names. A listed scenario that ends
Inconclusive counts as FAILED instead of raising HarnessError (for a scenario a candidate's patch leaves Inconclusive
every time, on every host, while the reference passes it); the other scenarios score as usual, and the component
records the converted ones with their detail (PairResult.extra / the row's pair["inconclusive_as_fail"]). Other
harness errors of a listed scenario (a broken reference environment) still raise.
"""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from eip_bench.config import REPO, SPECS_PY, task_groups, task_name
from eip_bench.devnet.image_build import CandidateBuildError, ensure_image
from eip_bench.devnet.roles import CLRole, ELRole, GethEL, PrysmCL, unsupported_scenarios
from eip_bench.devnet.scenarios import pair_groups
from eip_bench.errors import HarnessError
from eip_bench.scorers.fullnode import eels_src
from eip_bench.scorers.live import judge_pair_results, run_driver_process
from eip_bench.scorers.live import traceback_tail as traceback_tail
from eip_bench.workspace.base_trees import base_tree

PAIR_ENV_PATH = REPO / "src"
FAIL_INCONCLUSIVE_ENV = "EIPBENCH_PAIR_FAIL_INCONCLUSIVE"


def fail_inconclusive_names() -> set[str]:
    """The scenario names of EIPBENCH_PAIR_FAIL_INCONCLUSIVE (comma-separated; unset or empty: none)."""
    return {n.strip() for n in os.environ.get(FAIL_INCONCLUSIVE_ENV, "").split(",") if n.strip()}


@dataclass
class PairResult:
    per_scenario: dict[str, bool]
    details: dict[str, dict]
    score: float
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def pair_cases(task: str) -> tuple[list[str], str | None]:
    """(scenario names of <task dir>/pair.json in run order, its eels_tree)."""
    d = task_groups(task, "pair") or {}
    return pair_groups(task), d.get("eels_tree")


def _tree(run_dir: Path, name: str, stock: Path, marker: str) -> Path:
    for cand in (run_dir / name, run_dir if (run_dir / marker).exists() and run_dir.name == name else None):
        if cand is not None and (cand / marker).exists():
            return cand
    return stock


def _build(kind: str, tree: Path, build_timeout: int, extra: dict | None) -> str:
    image, secs, hit = ensure_image(kind, tree, build_timeout)   # HarnessError: docker / network; else the candidate
    if extra is not None:
        extra[f"{kind}_build_s"], extra[f"{kind}_cache_hit"] = round(secs, 1), hit
    return image


def geth_el_role(tree: Path, build_timeout: int = 3600, extra: dict | None = None) -> GethEL:
    """The geth role of a gated geth tree (CandidateBuildError on compile failure, HarnessError on infra)."""
    return GethEL(_build("geth", tree, build_timeout, extra))


def prysm_cl_role(tree: Path, build_timeout: int = 3600, extra: dict | None = None) -> PrysmCL:
    """The Prysm role of a gated Prysm tree, built with the devnet's minimal preset (-tags minimal), which the gate's
    plain build does not cover: CandidateBuildError is the candidate's outcome (an OOM-killed compile is a
    HarnessError: pair.build)."""
    return PrysmCL(_build("prysm", tree, build_timeout, extra))


def score_pair(run_dir: str | Path, task: str, *, prysm_image: str | None = None, geth_image: str | None = None,
               geth_tree: Path | None = None, prysm_tree: Path | None = None,
               el_role: ELRole | Callable[[dict], ELRole] | None = None, cl_role: CLRole | Callable[[dict], CLRole] | None = None,
               el_base_role: Callable[[dict], ELRole] | None = None, cl_base_role: Callable[[dict], CLRole] | None = None,
               scenarios: list[str] | None = None, timeout: int = 1200, build_timeout: int = 3600) -> PairResult:
    """Run the task's pair scenarios against the candidates in `run_dir` (`geth/`, `prysm/`).

    prysm_image / geth_image: prebuilt images instead of building from the trees. geth_tree / prysm_tree: the GATED
    candidate trees to build from (eip_bench.workspace.scored_tree), what the caller passes so an image is never built from the
    raw run dir (issue #15 item 6); without them the task's base trees are used (an unmodified side). `scenarios`:
    subset of pair.json. `timeout`: wall budget of the devnet run (build time excluded). The devnet always schedules
    pair.config.CL_FORK with the EL fork.

    el_role / cl_role: another client's role (or a factory `f(extra) -> role` building its image; CandidateBuildError
    from it is the candidate's outcome, anything else the harness's); they replace geth_* / prysm_*. A scenario that
    `requires` a capability the roles lack (roles.unsupported_scenarios) raises ClientNotSupported: pass `scenarios`
    without it to score the rest (and report the skip).

    A devnet that does not start, or never produces EL block 1 (driver meta.start_failed), is attributed with a control
    (`_attribute_start_failure`): the same devnet with the BASE clients (el_base_role / cl_base_role: factories of the
    roles of the unmodified trees; geth / Prysm from the task bases when el_role / cl_role are not given). A candidate
    scores 0 only when its devnet failed to start twice and the base clients' devnet started in between; everything
    else (no control possible, the base fails too, the candidate starts on the retry) raises HarnessError."""
    t0 = time.time()
    names, tree_id = pair_cases(task)
    if scenarios is not None:
        names = [n for n in names if n in scenarios]
    if not names:
        raise HarnessError(f"no pair scenarios for {task} (tasks/{task}/pair.json)")
    run_dir = Path(run_dir)
    extra: dict = {}

    def candidate_failure(msg: str) -> PairResult:
        return PairResult({n: False for n in names}, {}, 0.0, time.time() - t0, {**extra, "error": msg[-3000:]})

    try:   # source trees (the gated candidate trees, or base commits exported from mirrors), the CL replay reference: harness
        if el_role is None and geth_image is None and geth_tree is None:
            geth_tree = _tree(run_dir, "geth", base_tree(task, "go_ethereum"), "go.mod")
        if cl_role is None and prysm_image is None and prysm_tree is None:
            prysm_tree = _tree(run_dir, "prysm", base_tree(task, "prysm"), "go.mod")
        from eip_bench.devnet import cl_replay
        if cl_replay.NAME in names:
            cl_replay.resolve(cl_replay.task_specs_ref(task))
    except Exception as e:  # noqa: BLE001
        raise HarnessError(f"pair inputs unavailable: {type(e).__name__}: {e}"[:3000]) from e

    labels = ("EL", "CL")
    if el_role is None and el_base_role is None:
        def el_base_role(x):
            return geth_el_role(base_tree(task, "go_ethereum"), build_timeout, x)
    if cl_role is None and cl_base_role is None:
        def cl_base_role(x):
            return prysm_cl_role(base_tree(task, "prysm"), build_timeout, x)
    if el_role is None:
        el_role = GethEL(geth_image) if geth_image is not None else (lambda x: geth_el_role(geth_tree, build_timeout, x))
        labels = ("geth", labels[1])
    if cl_role is None:
        cl_role = PrysmCL(prysm_image) if prysm_image is not None else (lambda x: prysm_cl_role(prysm_tree, build_timeout, x))
        labels = (labels[0], "prysm")
    roles = []
    for label, role in zip(labels, (el_role, cl_role)):
        try:   # in order: the EL image, then the CL image, then the genesis Prysm
            roles.append(role if isinstance(role, (ELRole, CLRole)) else role(extra))
        except CandidateBuildError as e:   # the candidate tree does not build into its devnet image
            return candidate_failure(f"{label} build failed: {e}")
    el, cl = roles
    try:   # genesis tool (every client pair): the task's BASE Prysm, never the candidate: any failure here is the harness's
        stock_prysm, _, _ = ensure_image("prysm", base_tree(task, "prysm"), build_timeout)
    except Exception as e:  # noqa: BLE001
        raise HarnessError(f"base (genesis) prysm build failed: {e}"[:3000]) from e
    extra.update({f"{el.client}_image": el.image, f"{cl.client}_image": cl.image})
    from eip_bench.devnet import scenarios as S
    S.load_task(task)
    missing = unsupported_scenarios([S.SCENARIOS[n] for n in names if n in S.SCENARIOS], el, cl)
    if missing:   # client-specific scenarios: not supported on this client pair (never a 0)
        from eip_bench.clients import ClientNotSupported
        who = next(iter(missing.values()))[0]
        raise ClientNotSupported(who, "pair", "client-specific scenarios: " + "; ".join(f"{k} {w}" for k, (_, w) in missing.items()))

    r, data = _drive(task, el, cl, stock_prysm, names, tree_id, timeout)
    details = data.get("scenarios", {})
    meta = data.get("meta", {})
    if meta.get("infra_error"):   # the devnet could not be set up for reasons outside the candidate (driver.py)
        raise HarnessError(f"pair devnet infrastructure: {meta.get('error', '')}"[-3000:])
    if meta.get("start_failed"):  # no devnet / no block 1: the candidate's only if the base clients' devnet starts
        extra["control"] = _attribute_start_failure(task, el, cl, el_base_role, cl_base_role, stock_prysm, names, tree_id,
                                                    meta.get("error", ""))
        extra["meta"] = meta
        per = {n: False for n in names}
        return PairResult(per, details, 0.0, time.time() - t0, {**extra, "error": str(meta.get("error", ""))[-3000:]})
    per, as_fail = judge_pair_results(details, names, r, fail_inconclusive=fail_inconclusive_names())
    if as_fail:
        extra["inconclusive_as_fail"] = as_fail
    extra["meta"] = meta
    if r.returncode:
        extra["driver_error"] = r.stderr[-3000:]
    return PairResult(per, details, sum(per.values()) / len(per), time.time() - t0, extra)


def _drive(task: str, el: ELRole, cl: CLRole, stock_prysm: str, names: list[str], tree_id: str | None, timeout: int,
           probe: bool = False) -> tuple[subprocess.CompletedProcess, dict]:
    """One devnet: the driver (specs venv, own process group) on `el` + `cl`; (its process, its out.json). HarnessError
    when it hangs or leaves nothing readable. `probe`: start + block 1 only (driver --probe)."""
    run_id = secrets.token_hex(3)
    eels_dir = str(eels_src(tree_id)) if tree_id else None

    def cmd(out: Path) -> list[str]:
        argv = [str(SPECS_PY), "-m", "eip_bench.devnet.driver", "--eip", task_name(task), "--el-role", json.dumps(el.spec()),
                "--cl-role", json.dumps(cl.spec()), "--genesis-prysm-image", stock_prysm, "--out", str(out),
                "--timeout", str(timeout), "--run-id", run_id, "--scenarios", *names]
        if eels_dir:
            argv += ["--eels-src", eels_dir]
        if probe:
            argv += ["--probe"]
        return argv

    from eip_bench.devnet.cluster import cleanup_run
    from eip_bench.runtime import lifecycle
    cap = driver_cap(timeout, names, probe)
    return run_driver_process(
        cmd,
        prefix="pair-res-",
        timeout=cap,
        timeout_msg=f"pair devnet driver exceeded {cap}s",
        env={**os.environ, "PYTHONPATH": str(PAIR_ENV_PATH)},
        cwd=str(REPO),
        cleanup=lambda: cleanup_run(run_id),
        unreadable_label="pair driver result unreadable",
        mkstemp=tempfile.mkstemp,
        run_group=lifecycle.run_group,
    )


# The driver's `timeout` budgets the devnet up to the FINAL phase (its finality wait ends at the deadline); after it the
# FINAL scenarios (the EELS replay of every block, the pyspec replay of the CL states) and the SYNC phase still run, each
# bounded on its own: pair_sync_across_fork waits up to 240 s for finality, 480 s for the second pair, and 300 s more after
# one fresh restart. A cap of timeout + 600 s killed drivers that were still inside those bounds on a loaded host
# (partial-consolidation-request: 1800 s, two hosts), reported as a harness hang.
SYNC_WORST_S = 240 + 480 + 300
FINAL_MARGIN_S = 900


def driver_cap(timeout: int, names: list[str], probe: bool = False) -> int:
    """The wall-clock cap of one driver process: its devnet budget plus the bounded phases after it."""
    if probe:
        return timeout + 600
    from eip_bench.devnet.scenarios import SCENARIOS, SYNC
    sync = any(getattr(SCENARIOS.get(n), "phase", None) == SYNC for n in names)
    return timeout + FINAL_MARGIN_S + (SYNC_WORST_S if sync else 0)


def _probe(task: str, el: ELRole, cl: CLRole, stock_prysm: str, names: list[str], tree_id: str | None) -> bool:
    """Whether a devnet of `el` + `cl` starts and produces EL block 1 (driver --probe). HarnessError: the machine."""
    _, data = _drive(task, el, cl, stock_prysm, names, tree_id, 600, probe=True)
    meta = data.get("meta", {})
    if meta.get("infra_error"):
        raise HarnessError(f"pair devnet infrastructure (control): {meta.get('error', '')}"[-3000:])
    if not meta.get("started") and not meta.get("start_failed"):
        raise HarnessError(f"pair control devnet left no verdict: {str(data)[:400]}")
    return bool(meta.get("started"))


def _attribute_start_failure(task: str, el: ELRole, cl: CLRole, el_base_role, cl_base_role, stock_prysm: str,
                             names: list[str], tree_id: str | None, error: str) -> dict:
    """Whose failure a devnet that did not start (or produced no block 1) is. Returns the control record when it is the
    candidate's: the base clients' devnet (same scenarios, so the same role options) starts and produces block 1, and
    the candidate's devnet fails again right after. Raises HarnessError otherwise: no base roles to compare with, the
    candidate images are the base images, the base devnet fails too (the machine, or the client role itself), or the
    candidate starts on the retry (transient)."""
    err = str(error)[-1500:]
    if el_base_role is None or cl_base_role is None:
        raise HarnessError(f"pair devnet failed to start and no base roles to tell whose failure it is: {err}")
    x: dict = {}
    try:
        base_el, base_cl = el_base_role(x), cl_base_role(x)
    except HarnessError:
        raise
    except Exception as e:  # noqa: BLE001  the base trees build into their images (a passed gate's base): the harness's
        raise HarnessError(f"pair control: base client images failed: {type(e).__name__}: {e}"[:3000]) from e
    if (base_el.image, base_cl.image) == (el.image, cl.image):
        raise HarnessError(f"pair devnet of the unmodified {el.client} + {cl.client} failed to start: {err}")
    if not _probe(task, base_el, base_cl, stock_prysm, names, tree_id):
        raise HarnessError(f"pair devnet failed to start with the candidate and with the base {base_el.client} + "
                           f"{base_cl.client} (control): {err}")
    if _probe(task, el, cl, stock_prysm, names, tree_id):
        raise HarnessError(f"pair devnet failed to start once, then started on a retry (transient): {err}")
    return {"base_started": True, "candidate_retry_started": False,
            "base_images": {base_el.client: base_el.image, base_cl.client: base_cl.image}}
