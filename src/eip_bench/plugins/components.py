"""The scoring components behind the built-in plugins.

Each function takes a finished run dir and its task and returns the component dict that becomes the plugin's `data`
(and the report row's entry); a harness failure raises HarnessError, and a candidate patch/build failure raises
CandidateError (which the plugin worker turns into a 0 score). They block and some keep process-global state
(hive_runner.use_specs), so plugins never call them in the Inspect process: they run in
`python -m eip_bench.plugins.worker`.

Every component that runs candidate code against hidden tests uses the GATED tree (task base + protected-path-filtered
patch, eip_bench.workspace.scored_tree), never the raw agent tree: changes to protected paths (test harnesses, geth's
cmd/evm and tests/, Prysm's spec-test runners, ...) cannot change how hidden tests are judged.

Each component dispatches to the adapter of the run's client (eip_bench.clients: result.json `clients`, default geth +
Prysm). The geth and Prysm implementations are the functions below; a client whose adapter lacks a hook raises
ClientNotSupported (the component's infra result, never a 0).
"""
from __future__ import annotations

import json
from pathlib import Path

from ..clients import of_run
from ..config import task_data, task_dir, task_groups, task_layers
from ..errors import HarnessError
from ..scorers.cl_spectest import cl_overlay, prysm_wholechain  # noqa: F401  (prysm_wholechain: re-exported)
from ..workspace.base_trees import base_tree
from ..workspace.scored_tree import ScoredTree

# ------------------------------------------------------------------ EL components (the run's EL client)

def direct(run: Path, task: str) -> dict:
    """Hidden EEST state + block fixtures on the run's EL client."""
    return of_run(run).el.adapter.direct(run, task)


def hive(run: Path, task: str) -> dict:
    """Hive consume of every block fixture of the EIP on the run's EL client, whatever direct scored."""
    return of_run(run).el.adapter.hive(run, task)


def resource(run: Path, task: str) -> dict:
    """Worst-case / DoS fixtures on the run's EL client."""
    return of_run(run).el.adapter.resource(run, task)


def fullnode(run: Path, task: str) -> dict:
    """Full-node + RPC cases on the run's EL client: {"fullnode": ..., "rpc": ...}."""
    return of_run(run).el.adapter.fullnode(run, task)


def attacks(run: Path, task: str) -> dict:
    """Pooled red-team tests on the run's EL client."""
    return of_run(run).el.adapter.attacks(run, task)


def diff_fuzz(run: Path, task: str) -> dict:
    """Deterministic seeded differential fuzzing vs EELS oracle (issue #105)."""
    return of_run(run).el.adapter.diff_fuzz(run, task)


def perf_scale(run: Path, task: str) -> dict:
    """Performance, asymptotic scaling, DoS profiling & -race gate (issue #105)."""
    sel = of_run(run)
    if "el" not in task_layers(task):
        return sel.cl.adapter.perf_scale(run, task)
    return sel.el.adapter.perf_scale(run, task)


def byzantine_security(run: Path, task: str) -> dict:
    """Adversarial security, sandbox escape, determinism & ETH conservation (issue #105)."""
    sel = of_run(run)
    if "el" not in task_layers(task):
        return sel.cl.adapter.byzantine_security(run, task)
    return sel.el.adapter.byzantine_security(run, task)


# ------------------------------------------------------------------ EL / Large result formatters

def fullnode_parts(r, task: str) -> dict:
    """{"fullnode": ..., "rpc": ...} of a FullnodeResult: the cases tagged `rpc` are the rpc component, the others the
    fullnode one. A case not applicable on the client (r.not_applicable) is left out of both scores and listed; a part
    with no scored case is None (not run)."""
    rpc = {g["group"] for g in task_groups(task, "fullnode")["groups"] if "rpc" in g["tags"]}
    na = set(getattr(r, "not_applicable", ()) or ())

    def comp(names):
        ts = {t: ok for t, ok in r.per_test.items() if t in names}
        if not ts:
            return None
        out = {"score": round(sum(ts.values()) / len(ts), 3), "n": len(ts), "failed": sorted(t for t, ok in ts.items() if not ok),
               "details": {t: r.details.get(t) for t, ok in ts.items() if not ok}}
        if na & names:
            out["not_applicable"] = {t: (r.details.get(t) or {}).get("detail", "") for t in sorted(na & names)}
        return out
    every = set(r.per_test) | na
    return {"fullnode": comp(every - rpc), "rpc": comp(rpc & every)}


def format_diff_fuzz(r) -> dict:
    """Report-row dict of a DiffFuzzResult (shared across geth, Reth, Nethermind)."""
    failed = sorted(b for b, o in r.per_bucket.items() if not o.ok)
    return {"score": r.score, "n": r.buckets_total, "passed": r.buckets_passed,
            "cases_passed": r.cases_passed, "cases_total": r.cases_total,
            "failed": failed[:20],
            "details": {b: {"passed": r.per_bucket[b].passed, "total": r.per_bucket[b].total,
                            "error": r.per_bucket[b].error, "failed_cases": r.per_bucket[b].failed_cases}
                        for b in failed[:20]},
            "seconds": r.seconds, "seed_fingerprint": r.extra.get("seed_fingerprint")}


def format_checks_result(r) -> dict:
    """Report-row dict of a PerfScaleResult or ByzantineSecurityResult (shared across geth, Reth, Nethermind)."""
    failed = sorted(k for k, o in r.checks.items() if not o.passed)
    out = {"score": r.score, "n": r.total, "passed": r.passed,
           "failed": failed[:20],
           "checks": {k: {"kind": o.kind, "pass": o.passed, "seconds": o.seconds,
                          "detail": o.detail[:400], "metrics": o.metrics}
                      for k, o in r.checks.items()},
           "seconds": r.seconds}
    if na := (r.extra or {}).get("not_applicable"):
        out["not_applicable"] = na
    return out


format_perf_scale = format_checks_result
format_byzantine_security = format_checks_result


# ------------------------------------------------------------------ CL components (the run's CL client)

def cl(run: Path, task: str) -> dict:
    """Hidden consensus-spec vectors on the run's CL client."""
    return of_run(run).cl.adapter.cl(run, task)


def pair(run: Path, task: str) -> dict:
    """Devnet scenarios on the run's EL + CL clients (the CL client's devnet launcher)."""
    sel = of_run(run)
    return sel.cl.adapter.pair(run, task, sel.el)


def multi_node_devnet(run: Path, task: str) -> dict:
    """Multi-node adversarial, partition & chaos devnet scenarios (issue #105 paradigm #1)."""
    sel = of_run(run)
    return sel.cl.adapter.multi_node_devnet(run, task, sel.el)


def cross_interop(run: Path, task: str) -> dict:
    """Asymmetric 2x2 Candidate x Reference cross-interop matrix (issue #105 paradigm #2)."""
    sel = of_run(run)
    return sel.cl.adapter.cross_interop(run, task, sel.el)


def multi_fork_lifecycle(run: Path, task: str) -> dict:
    """Long-horizon multi-fork soak & genesis sync lifecycle tests (issue #105 paradigm #8)."""
    sel = of_run(run)
    return sel.cl.adapter.multi_fork_lifecycle(run, task, sel.el)


# ------------------------------------------------------------------ Prysm (gated Prysm tree)

def prysm_cl(run: Path, task: str) -> dict:
    """Hidden consensus-spec vectors on the candidate Prysm (gated tree), with the task's hidden runner overlay."""
    from ..config import task_name
    from ..scorers.cl_spectest import EXCLUDED_RUNNERS, excluded_cases, score_cl
    vectors = task_data(task, "cl-vectors")
    if not vectors.is_dir():
        raise HarnessError(f"no CL vectors at {vectors}")
    with ScoredTree(run, task, "prysm") as st:
        r = score_cl(st.path, vectors, overlay=cl_overlay(task),
                     exclude_runners=EXCLUDED_RUNNERS.get(task_name(task), frozenset()),
                     exclude_cases=excluded_cases(task))
    passed = sorted(k for k, ok in r.per_vector.items() if ok)
    return {"score": round(r.score, 3), "n": len(r.per_vector), "passed": len(passed),
            "failed": sorted(k for k, ok in r.per_vector.items() if not ok)[:20], "seconds": round(r.seconds),
            "groups": {g: c for g, c in list(r.per_group.items())[:50]} if r.per_group else None}


def _devnet_role_builders(run: Path, task: str, el, cl, g_path: Path, p_path: Path):
    """(el_role, cl_role) callables for devnet scorers; handles multi-checkout EL adapters (devnet_el_of_run)."""
    of_run_fn = getattr(el.adapter, "devnet_el_of_run", None)

    def el_role(extra):
        return of_run_fn(run, task, 3600, extra) if of_run_fn else el.adapter.devnet_el(g_path, 3600, extra)

    def cl_role(extra):
        return cl.adapter.devnet_cl(p_path, 3600, extra)

    return el_role, cl_role


def pair_devnet(run: Path, task: str, el, cl, scenarios: list[str] | None = None) -> dict:
    """Devnet scenarios (<task dir>/pair.json, or the `scenarios` subset) on the candidate EL + CL clients (registry
    entries): their devnet roles (adapter devnet_el / devnet_cl) built from the GATED trees. score_pair raises
    HarnessError for the harness (builds of the base, docker, the driver, Inconclusive scenarios) and
    ClientNotSupported for client-specific scenarios the roles cannot run."""
    from ..scorers.devnet import score_pair
    with ScoredTree(run, task, el.checkout) as g, ScoredTree(run, task, cl.checkout) as p:
        el_role, cl_role = _devnet_role_builders(run, task, el, cl, g.path, p.path)
        r = score_pair(run, task, el_role=el_role, cl_role=cl_role, scenarios=scenarios,
                       el_base_role=lambda x: _base_role(run, task, el, x),
                       cl_base_role=lambda x: _base_role(run, task, cl, x))
    out = _format_scenario_result(r, "per_scenario", round_seconds=False)
    forced = (getattr(r, "extra", None) or {}).get("inconclusive_as_fail")
    if forced:   # EIPBENCH_PAIR_FAIL_INCONCLUSIVE (opt-in): Inconclusive scenarios counted as failed, shown in the row
        out["inconclusive_as_fail"] = forced
    return out


def _base_role(run: Path, task: str, client, extra: dict):
    """The devnet role of `client` (a registry entry of the run) built from the task's BASE trees: the gated trees of an
    empty run of the same clients (no diffs: the gated tree is the base). score_pair's control when a candidate devnet
    does not start."""
    import json
    import shutil
    import tempfile
    base = Path(tempfile.mkdtemp(prefix="pair-base-run-"))
    try:
        sel = of_run(run)
        (base / "result.json").write_text(json.dumps({"clients": {"el": sel.el.name, "cl": sel.cl.name}}))
        if client.layer == "el" and getattr(client.adapter, "devnet_el_of_run", None):
            return client.adapter.devnet_el_of_run(base, task, 3600, extra)
        with ScoredTree(base, task, client.checkout) as t:
            if client.layer == "el":
                return client.adapter.devnet_el(t.path, 3600, extra)
            return client.adapter.devnet_cl(t.path, 3600, extra)
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _format_scenario_result(r, items_attr: str = "per_scenario", extra_fields: dict | None = None,
                            *, round_seconds: bool = True) -> dict:
    raw = getattr(r, items_attr)
    ok = {k: bool(v) for k, v in raw.items()}
    bad = sorted(k for k, v in ok.items() if not v)
    out = {"score": round(r.score, 3), "n": len(ok), "passed": len(ok) - len(bad), "failed": bad[:20],
           "details": {k: str(r.details.get(k))[:3000] for k in bad[:20]},
           "seconds": round(r.seconds, 1) if round_seconds else round(r.seconds)}
    if extra_fields:
        out.update(extra_fields)
    return out


def _run_devnet_scorer(run: Path, task: str, el, cl, scorer_fn, *, with_base: bool = False,
                       items_attr: str = "per_scenario", extra_fn=None) -> dict:
    with ScoredTree(run, task, el.checkout) as g, ScoredTree(run, task, cl.checkout) as p:
        el_role, cl_role = _devnet_role_builders(run, task, el, cl, g.path, p.path)
        kw = {"el_role": el_role, "cl_role": cl_role}
        if with_base:
            kw["el_base_role"] = lambda x: _base_role(run, task, el, x)
            kw["cl_base_role"] = lambda x: _base_role(run, task, cl, x)
        r = scorer_fn(run, task, **kw)
    return _format_scenario_result(r, items_attr, extra_fn(r) if extra_fn else None)


def multi_node_devnet_run(run: Path, task: str, el, cl) -> dict:
    from ..scorers.multi_node_devnet import score_multi_node_devnet
    return _run_devnet_scorer(run, task, el, cl, score_multi_node_devnet)


def cross_interop_devnet(run: Path, task: str, el, cl) -> dict:
    from ..scorers.cross_interop import score_cross_interop
    return _run_devnet_scorer(run, task, el, cl, score_cross_interop, with_base=True, extra_fn=lambda r: {"legs": r.legs})


def multi_fork_lifecycle_run(run: Path, task: str, el, cl) -> dict:
    from ..scorers.multi_fork_lifecycle import score_multi_fork_lifecycle
    return _run_devnet_scorer(run, task, el, cl, score_multi_fork_lifecycle, items_attr="per_case")


def _cl_plugin_checks(task: str, kind: str) -> tuple[Path, list[str]]:
    """(verifier, the checks to run) of a CL task's `verifiers/<kind>.py` (perf_scale / byzantine_security): the checks
    of <kind>.json."""
    cfg = task_groups(task, kind)
    if cfg is None:
        raise HarnessError(f"no {kind}.json for {task}")
    verifier = task_dir(task) / "verifiers" / f"{kind}.py"
    if not verifier.is_file():
        raise HarnessError(f"no CL {kind} verifier at {verifier}")
    names = [g.get("group") or g.get("name") for g in (cfg.get("groups") or cfg.get("checks") or [])]
    if not names:
        raise HarnessError(f"{kind}.json for {task} lists no checks/groups")
    return verifier, names


def _run_cl_plugin_verifier(task: str, kind: str, verifier: Path, names: list[str], tree: Path, cl_role,
                            timeout: int) -> tuple[dict[str, bool], dict[str, dict]]:
    """`verifiers/<kind>.py --checks <names>` on the candidate's CL devnet role `cl_role` (its gated tree `tree`,
    passed as --prysm-tree on every client) + the task's base geth and genesis image."""
    from ..config import SPECS_PY
    from ..config import task_name as _task_name
    from ..devnet.image_build import ensure_image
    from ..scorers.devnet import geth_el_role
    from ..scorers.live import run_cl_verifier_driver
    from ..scorers.multi_node_devnet import cleanup_mnd_run

    el_role = geth_el_role(base_tree(task, "go_ethereum"), 3600)
    genesis_img, _, _ = ensure_image("prysm", base_tree(task, "prysm"), 3600)
    return run_cl_verifier_driver(
        f"CL {kind}",
        lambda out, run_id: [
            str(SPECS_PY), str(verifier), "--task", _task_name(task), "--prysm-tree", str(tree),
            "--el-role", json.dumps(el_role.spec()), "--cl-role", json.dumps(cl_role.spec()),
            "--genesis-image", genesis_img, "--out", str(out), "--run-id", run_id, "--checks", *names,
        ],
        names, prefix=f"cl-{kind}-", timeout=timeout, cleanup_fn=cleanup_mnd_run,
        result_keys=("checks", "scenarios", "cases"),
    )


def _cl_plugin_result(per: dict[str, bool], sc: dict[str, dict], t0: float) -> dict:
    """A CL plugin's result: its score over the checks, the failed ones' details and, under `races`, the first report
    of each check whose Go -race run reported a data race of the candidate's (verifier_helpers.race_record). A race is
    recorded there, never scored: only a Prysm row runs a race detector (H5, #316)."""
    import time
    bad = sorted(n for n, ok in per.items() if not ok)
    res = {"score": round(sum(per.values()) / len(per), 3), "n": len(per), "passed": len(per) - len(bad),
           "failed": bad[:20], "details": {k: sc[k] for k in bad[:20]}, "seconds": round(time.time() - t0, 1)}
    races = {n: str(sc[n].get("race_report", ""))[:400] for n in per if isinstance(sc.get(n), dict) and sc[n].get("race")}
    return {**res, "races": races} if races else res


def _cl_build_failure(names: list[str], e: Exception, t0: float) -> dict:
    import time
    return {"score": 0.0, "n": len(names), "passed": 0, "failed": names[:20],
            "details": {"build": str(e)[-2000:]}, "seconds": round(time.time() - t0, 1)}


# The Lighthouse driver's wall limit: its vector checks build the candidate's ef_tests per preset (user decision
# 2026-12-10, A: a Go `-race` spectest check runs the same vectors on the client's own runner), on top of its devnets.
LIGHTHOUSE_CL_PLUGIN_TIMEOUT = 7200


def lighthouse_cl_plugin_driver(run: Path, task: str, kind: str) -> dict:
    """perf_scale / byzantine_security of a CL task on a Lighthouse row: the task's same `verifiers/<kind>.py` checks as
    on a Prysm row (prysm_cl_plugin_driver), on the candidate's Lighthouse devnet role (the gated Lighthouse tree) + the
    task's base geth and genesis image. Devnet checks run Lighthouse nodes (multi_node_devnet's Lighthouse support);
    vector checks, the Go `-race` spectest checks included (user decision 2026-12-10, A), run the hidden vectors on the
    candidate's own ef_tests (`--prysm-tree` carries the gated Lighthouse tree for them: scorers.cl_spectest)."""
    import time

    from ..clients import CLIENTS
    from ..devnet.image_build import CandidateBuildError

    t0 = time.time()
    verifier, names = _cl_plugin_checks(task, kind)
    lh = CLIENTS["lighthouse"].adapter
    with ScoredTree(run, task, "lighthouse") as ltree:
        try:
            cl_role = lh.devnet_cl(ltree.path, 3600)
        except CandidateBuildError as e:
            return _cl_build_failure(names, e, t0)
        per, sc = _run_cl_plugin_verifier(task, kind, verifier, names, ltree.path, cl_role, LIGHTHOUSE_CL_PLUGIN_TIMEOUT)
    return _cl_plugin_result(per, sc, t0)


def prysm_cl_plugin_driver(run: Path, task: str, kind: str) -> dict:
    """CL-layer Large plugin runner (perf_scale / byzantine_security) on gated Prysm + base geth.
    Invokes `<task dir>/verifiers/<kind>.py` via `multi_node_devnet` / CL driver semantics."""
    import time

    from ..devnet.image_build import CandidateBuildError
    from ..scorers.devnet import prysm_cl_role

    t0 = time.time()
    verifier, names = _cl_plugin_checks(task, kind)
    with ScoredTree(run, task, "prysm") as ptree:
        try:
            cl_role = prysm_cl_role(ptree.path, 3600)
        except CandidateBuildError as e:
            return _cl_build_failure(names, e, t0)
        per, sc = _run_cl_plugin_verifier(task, kind, verifier, names, ptree.path, cl_role, 3600)
    return _cl_plugin_result(per, sc, t0)


