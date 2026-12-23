"""Built-in plugins: the score components (direct, Hive, CL vectors, pair devnet, full node, RPC, resource,
attacks, Large plugins), diff size and provenance.

A score component applies to a task when its tests.json lists it (`components(state)`). Each plugin's `data` is the
component's entry of the report row (eip_bench.reporting.headline builds rows from them). `direct` and `fullnode` are
shared steps (`shared`), computed by whichever plugin needs them first and reused from the store afterwards.

Rules:
- the agent attempt or selected direct failed for harness reasons: the attempt is not scored (headline None);
- Hive runs whenever the task has block fixtures, whatever direct scored (H5, #316: one failed direct fixture used to
  zero Hive). The row's `direct_perfect` says whether every direct fixture passed (reporting only).
"""
from __future__ import annotations

import asyncio

from inspect_ai.scorer import Target, scorer
from inspect_ai.solver import TaskState

from ..config import task_tests
from ..errors import HarnessError
from .protocol import (
    attempt_patch,
    components,
    eip_plugin,
    plugin_metrics,
    plugin_selected,
    result,
    run_component,
    run_dir,
    shared,
    store_get,
    task_of,
)


def _md(title: str, c: dict | None,
        keys=("failed", "failed_groups", "build_error", "reason", "error", "skipped", "inconclusive_as_fail")) -> str:
    if not c:
        return f"**{title}**: not run"
    s = c.get("score")
    lines = [f"**{title}**: " + ("error" if s is None and (c.get("error") or c.get("infra_error")) else f"{s}")
             + (f" ({c['passed']}/{c.get('total', c.get('n'))})" if c.get("passed") is not None else
                (f" (n={c['n']})" if c.get("n") is not None else ""))]
    for k in keys:
        v = c.get(k)
        if v:
            lines.append(f"- {k}: {v if not isinstance(v, (list, dict)) else str(v)[:1500]}")
    return "\n".join(lines)


def _component_result(name: str, c: dict, report: str | None = None):
    """The plugin result of a component dict: its score, or a harness failure when it has none."""
    infra = c.get("score") is None
    return result(None if infra else c["score"], passed=c.get("passed"), total=c.get("total", c.get("n")),
                  data={name: c}, infra_error=str(c.get("error") or "harness error") if infra else None,
                  report=report or _md(name, c))


# ------------------------------------------------------------------ shared steps

async def direct_result(state) -> dict:
    """The report row's direct fields: [passed, total] of the hidden fixtures with the gated evm, and the component
    dict (`direct_gated`). [None, None] for a task without direct fixtures."""
    async def compute():
        if "direct" not in components(state):
            return {"direct": [None, None]}
        n = task_tests(task_of(state))["direct"]
        if err := store_get(state, "attempt_error"):
            msg = "agent attempt failed: " + err
            return {"direct": [None, n], "direct_gated": {"score": None, "infra_error": True, "error": msg}}
        d = await run_component("direct", run_dir(state), task_of(state), state=state)
        if d.get("score") is None:
            return {"direct": [None, n], "direct_gated": d}
        # Integrity: the scored hidden fixtures must be exactly the task's fixed count (tests.json). A mismatch means
        # planted or missing hidden fixtures (issue #15 item 2) -- never a candidate score, so fail loudly as harness.
        if d["total"] != n:
            raise HarnessError(f"direct scored {d['total']} hidden fixtures but tests.json pins {n} for {task_of(state)}: "
                               f"planted or missing hidden fixtures")
        return {"direct": [d["passed"], d["total"]], "direct_failed": d["failed"], "direct_gated": d}
    return await shared(state, "direct", compute)


async def stopped(state) -> str | None:
    """Why the attempt is not scored (a harness failure), else None."""
    if err := store_get(state, "attempt_error"):
        return "agent attempt failed: " + err
    if (plugin_selected("direct") and "direct" in components(state)
            and ((await direct_result(state)).get("direct_gated") or {}).get("score", 0) is None):
        return "direct infra error"
    return None


async def fullnode_run(state) -> dict:
    """One full-node run gives the fullnode and the rpc components."""
    async def compute():
        got = await run_component("fullnode", run_dir(state), task_of(state), state=state)
        return {"fullnode": got, "rpc": got} if got.get("score", 0) is None else got   # harness failure: on both
    return await shared(state, "fullnode", compute)


# ------------------------------------------------------------------ plugins

@eip_plugin("direct", version="1")
@scorer(metrics=plugin_metrics())
def direct():
    """Hidden EEST state + block fixtures run with the evm of the gated tree."""
    async def score(state: TaskState, target: Target):
        if "direct" not in components(state):
            return None
        d = await direct_result(state)
        if why := await stopped(state):
            err = str((d.get("direct_gated") or {}).get("error") or why)
            return result(None, data=d, infra_error=err)
        p, t = d["direct"]
        be = (d.get("direct_gated") or {}).get("build_error")
        return result(round(p / (t or 1), 3), passed=p, total=t, data=d,
                      report=f"**direct**: {p}/{t}"
                             + (f"\n- failed groups: {d.get('direct_failed')}" if d.get("direct_failed") else "")
                             + (f"\n- build_error: {str(be)[:1500]}" if be else ""))
    return score


@eip_plugin("hive", version="2")   # 2: runs whatever direct scored (H5, #356)
@scorer(metrics=plugin_metrics())
def hive():
    """Hive consume of every block fixture (rlp sequential + engine/enginex parallel paths), whatever direct scored."""
    async def score(state: TaskState, target: Target):
        if "hive" not in components(state):
            return None
        if err := store_get(state, "attempt_error"):
            why = "agent attempt failed: " + err
            return result(None, data={"hive": {"score": None, "infra_error": True, "error": why}}, infra_error=why)
        why = await stopped(state)
        if why:
            return result(None, data={"hive": {"score": None, "skipped": why}}, infra_error=why)
        dp, dt_ = (await direct_result(state))["direct"]
        direct_perfect = (bool(dt_) and dp == dt_) if "direct" in components(state) else None
        h = await run_component("hive", run_dir(state), task_of(state), state=state)
        err = h.get("score") is None and (h.get("error") or h.get("infra_error"))
        return result(None if err else (h.get("score") or 0.0), passed=h.get("passed"), total=h.get("total"),
                      data={"hive": h, "direct_perfect": direct_perfect}, infra_error=str(h.get("error")) if err else None,
                      report=_md("hive", h))
    return score


def _component_scorer(name: str, run):
    """A component that runs whenever the task has it (unless the attempt or selected direct hit a harness error)."""
    async def score(state: TaskState, target: Target):
        if name not in components(state):
            return None
        if err := store_get(state, "attempt_error"):
            why = "agent attempt failed: " + err
            return result(None, data={name: {"score": None, "infra_error": True, "error": why}}, infra_error=why)
        if await stopped(state):
            return None   # stopped = selected direct infra error: that plugin's own row entry records the infra
        c = await run(state)
        return None if c is None else _component_result(name, c)
    return score


def _component(name: str):
    return lambda state: run_component(name, run_dir(state), task_of(state), state=state)


async def _part(state, part: str) -> dict | None:
    return (await fullnode_run(state)).get(part)


def _component_plugin(name: str, doc: str, run=None, version: str = "1"):
    def factory():
        return _component_scorer(name, run or _component(name))
    factory.__name__ = factory.__qualname__ = name
    factory.__doc__ = doc
    return eip_plugin(name, version=version)(scorer(metrics=plugin_metrics())(factory))


cl = _component_plugin("cl", "Hidden consensus-spec vectors of the EIP on the candidate CL (gated tree).")
resource = _component_plugin("resource", "Worst-case / DoS fixtures under 1 GiB, 2 CPUs and a calibrated time budget.")
fullnode = _component_plugin(
    "fullnode",
    "Full-node cases: block building through the Engine API, txpool admission; built blocks replayed with EELS.",
    lambda state: _part(state, "fullnode"),
)
rpc = _component_plugin(
    "rpc",
    "JSON-RPC use cases of the EIP (the `rpc`-tagged full-node cases, same node run).",
    lambda state: _part(state, "rpc"),
)
attacks = _component_plugin("attacks", "Pooled red-team tests (<task dir>/attacks.json).")
pair = _component_plugin("pair", "Devnet of the candidate EL + CL (<task dir>/pair.json scenarios).")


@eip_plugin("diff_size", version="1")
@scorer(metrics=plugin_metrics())
def diff_size():
    """Size of the agent's patch per checkout (a metric; never part of the headline)."""
    async def score(state: TaskState, target: Target):
        stats = {}
        for repo in store_get(state, "patches") or {}:   # every checkout (geth, prysm; other clients' checkouts)
            files, add, rem = set(), 0, 0
            for line in attempt_patch(state, repo).splitlines():
                if line.startswith("+++ b/"):
                    files.add(line[6:])
                elif line.startswith("+") and not line.startswith("+++"):
                    add += 1
                elif line.startswith("-") and not line.startswith("---"):
                    rem += 1
            if files:
                stats[repo] = {"files": len(files), "added": add, "removed": rem}
        total = sum(s["added"] + s["removed"] for s in stats.values())
        rows = "\n".join(f"| {k} | {v['files']} | +{v['added']} | -{v['removed']} |" for k, v in stats.items())
        return result(total, data=stats, report="| repo | files | added | removed |\n|---|---|---|---|\n" + rows if rows else "empty patch")
    return score


# ------------------------------------------------------------------ Large-bucket plugins (issue #105; opt-in via tests.json)

diff_fuzz = _component_plugin("diff_fuzz", "Deterministic seeded structure-aware differential fuzzing vs EELS oracle.")
# perf_scale 2: race_unit not applicable on any client (H5, #352), nethtest's start-up left out of the slope and speedup
# checks (H5, #354). perf_scale 3: a data race is recorded, not a failure, on race_node (geth's -race build) and in a CL
# task's Go -race checks on Prysm (H5, #373)
perf_scale = _component_plugin("perf_scale", "Asymptotic scaling, DoS CPU/memory profiling & concurrent node workloads.",
                               version="3")
byzantine_security = _component_plugin("byzantine_security", "Sandbox isolation, STATICCALL write-escape matrix, determinism & 1-wei ETH conservation audit.")
multi_node_devnet = _component_plugin("multi_node_devnet", "4-8 node adversarial, partition & chaos network devnet (issue #105 paradigm #1).")
cross_interop = _component_plugin("cross_interop", "Asymmetric 2x2 Candidate x Reference EL/CL cross-interop matrix (issue #105 paradigm #2).")
multi_fork_lifecycle = _component_plugin("multi_fork_lifecycle", "Long-horizon multi-fork soak & fresh genesis sync lifecycle runner (issue #105 paradigm #8).")


# ------------------------------------------------------------------ provenance (every scoring pass: protocol.EVERY_PASS)

# provenance 3: the task files hash next to tests.json's, and the row's test set (row["testset"], #310 and #323)
# provenance 4: + every image the components of the pass built or started per row, as each was when used (L5, #363)
@eip_plugin("provenance", version="4")
@scorer(metrics=plugin_metrics())
def provenance():
    """Where the row comes from (eip_bench.runtime.provenance), taken when the sample's scoring pass reaches it, after
    every other plugin of the pass (protocol.with_every_pass): the harness checkout that scores (commit, dirty flag,
    tree hash, deploy stamp), the task's tests.json, task files and hidden data, the id and repo digests of every
    Docker image the row's scoring used (the scoring images of the run's clients, the ones the task's verifiers start
    by name and Hive's, and the images the pass's components recorded as they used them: protocol.pass_images), and
    the plugins of the pass (row["provenance"]), and the test set it is scored on (row["testset"]: the version of
    tasks/testset.lock.json, and whether those task inputs are the ones it pins). Value 1 when the scored tree has a
    known commit, else 0. Never part of the headline."""
    async def score(state: TaskState, target: Target):
        from ..clients import of_run
        from ..runtime import provenance as prov
        from . import protocol
        try:
            task = task_of(state)
            p = await asyncio.to_thread(prov.record, task, clients=of_run(store_get(state, "run")),
                                        used=protocol.pass_images(state))
            ts = await asyncio.to_thread(prov.testset, task, p["task"])
        except Exception as e:  # noqa: BLE001  never stops the sample: the row records why
            why = f"provenance: {type(e).__name__}: {e}"[:500]
            return result(None, data={"provenance": {"error": why}}, infra_error=why)
        if protocol.ACTIVE_PLUGINS is not None:
            p["plugins"] = sorted(protocol.ACTIVE_PLUGINS)
        h, t = p["harness"], p["task"]
        imgs = ", ".join(f"{tag} {(i.get('id') or 'missing')[:19]}" for tag, i in p["images"].items()) or "none"
        locked = ("the inputs it pins" if ts["match"] else "other inputs: " + ", ".join(ts["differs"])) + \
            ("" if ts["hidden_locked"] else " (it pins no hidden data)")
        report = (f"**provenance**: scored tree {h['tree_commit'] or 'of no known commit'} (HEAD {h['commit']}, "
                  f"dirty {h['dirty']}, tree {h['tree'][:16]}, deploy stamp {'yes' if 'deploy' in h else 'no'})\n"
                  f"- tests.json {t['tests_json'][:16]}, task files {t['task_files'][:16]}, hidden data "
                  f"{t['hidden']['files']} files (manifest {t['hidden']['manifest'][:16]})\n"
                  f"- test set {ts['version']} ({(ts['digest'] or 'no lock')[:12]}): {locked}\n"
                  f"- images: {imgs}")
        return result(int(h["tree_commit"] is not None), data={"provenance": p, "testset": ts}, report=report)
    return score
