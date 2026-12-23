"""The plugin API: every result about an attempt is an Inspect scorer registered here.

A plugin is an Inspect `@scorer` plus a little metadata:

    @eip_plugin("diff_size", version="1")
    @scorer(metrics=plugin_metrics())
    def diff_size():
        async def score(state, target):
            patch = attempt_patch(state)
            return result(value=..., report="...markdown...", data={...})
        return score

All plugins return the same kind of result (`result()` builds the Score):

    value        the plugin's number (Score.value); "infra" when the harness failed (missing, not zero)
    report       human-readable Markdown (Score.explanation)
    data         structured output, a JSON object whose shape the plugin defines (Score.metadata["data"])
    passed/total optional counts (Score.metadata)
    infra_error  why the harness could not score (Score.metadata)
    details      how the result was produced: plugin version, duration, judge model, ... (Score.metadata)

A scorer returns None when it does not apply to the sample's task (the score components a task has are the keys of its
tests.json: `components(state)`). Plugins share expensive steps through
`shared(state, key, fn)` (cached in the sample store, so it is also in the log and reused when rescoring), and run
blocking components in a worker process with `run_component(..., state=state)`, which holds one of the host-wide score
slots and adds the Docker images the component used to the sample's scoring pass (`pass_images`: the row's provenance
lists them).

Discovery: built-in plugins live in eip_bench.plugins; other packages register theirs under the `eip_bench.plugins`
entry-point group (a module whose import registers plugins). The headline is not a plugin: eip_bench.reporting.headline.
"""
from __future__ import annotations

import asyncio
import fcntl
import json
import os
import random
import signal
import time
import weakref
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from inspect_ai.scorer import Metric, SampleScore, Score, metric

from ..config import WORK, task_components
from ..errors import infra_result

INFRA = "infra"     # Score.value of a result the harness could not produce
STORE_PREFIX = "eipbench:"


@dataclass(frozen=True)
class PluginInfo:
    name: str
    version: str
    factory: Callable[..., Any]          # the @scorer-decorated function
    default: bool = True                 # part of the default plugin set of the eip_bench task


REGISTRY: dict[str, PluginInfo] = {}


def eip_plugin(name: str, *, version: str, default: bool = True):
    """Register an Inspect scorer factory as an eip-bench plugin (apply on top of @scorer)."""
    def deco(factory):
        REGISTRY[name] = PluginInfo(name, version, factory, default)
        return factory
    return deco


def load_plugins() -> dict[str, PluginInfo]:
    """Built-in plugins plus every module registered under the `eip_bench.plugins` entry-point group."""
    from importlib.metadata import entry_points

    from .. import plugins  # noqa: F401  registers the built-ins
    for ep in entry_points(group="eip_bench.plugins"):
        ep.load()
    return REGISTRY


def result(value: float | int | str | None, *, report: str = "", data: dict | None = None, passed: int | None = None,
           total: int | None = None, infra_error: str | None = None, details: dict | None = None) -> Score:
    """The one result shape every plugin returns."""
    meta = {"data": data or {}, "details": details or {}}
    if passed is not None:
        meta["passed"] = passed
    if total is not None:
        meta["total"] = total
    if infra_error:
        meta["infra_error"] = infra_error
    return Score(value=INFRA if infra_error or value is None else value, explanation=report, metadata=meta)


@metric
def scored_mean() -> Metric:
    """Mean of the numeric values; harness failures ("infra") are left out."""
    def compute(scores: list[SampleScore]) -> float:
        xs = [float(s.score.value) for s in scores if isinstance(s.score.value, (int, float)) and not isinstance(s.score.value, bool)]
        return sum(xs) / len(xs) if xs else 0.0
    return compute


@metric
def infra_count() -> Metric:
    """Number of samples the harness could not score."""
    def compute(scores: list[SampleScore]) -> float:
        return float(sum(1 for s in scores if s.score.value == INFRA))
    return compute


def plugin_metrics() -> list:
    return [scored_mean(), infra_count()]


# ------------------------------------------------------------------ what the attempt left (set by the solver)

def store_get(state, key: str, default=None):
    return state.store.get(STORE_PREFIX + key, default)


def store_set(state, key: str, value) -> None:
    state.store.set(STORE_PREFIX + key, value)


def task_of(state) -> str:
    return state.metadata["task"]


def run_dir(state) -> Path:
    return Path(store_get(state, "run"))


# The plugin names of the eval being scored (set where the Task / the rescore is built). None = unknown: every plugin
# counts as selected. A shared step of an UNSELECTED plugin (e.g. direct in a `--plugins cl,pair` replay) must not
# stop the selected ones.
ACTIVE_PLUGINS: set[str] | None = None


# Plugins every scoring pass runs (run, replay, rescore), whatever `plugins` names: where the row comes from. They run
# last (`with_every_pass`), after every component of the pass: provenance lists the images those used.
EVERY_PASS = ("provenance",)


def with_every_pass(names) -> list[str]:
    """The plugins of a scoring pass: `names` (in their order, once each) without EVERY_PASS, then EVERY_PASS."""
    return [n for n in dict.fromkeys(names) if n not in EVERY_PASS] + list(EVERY_PASS)


def set_active_plugins(names) -> None:
    global ACTIVE_PLUGINS
    ACTIVE_PLUGINS = set(names) if names else None


def plugin_selected(name: str) -> bool:
    return ACTIVE_PLUGINS is None or name in ACTIVE_PLUGINS


def components(state) -> set[str]:
    """The score components the sample's task has (the keys of its tests.json)."""
    return task_components(task_of(state))


def attempt_patch(state, repo: str = "geth") -> str:
    """The agent's final diff of one checkout (geth / prysm), as recorded in the log."""
    return (store_get(state, "patches") or {}).get(repo, "")


def is_infra(v) -> bool:
    """A shared-step value that records a harness failure: a component dict with `infra_error` (or no score and an
    error), a step whose component part is one (direct's `direct_gated`, the full-node run's fullnode / rpc), or a
    direct entry [None, n] (no count because direct failed for harness reasons)."""
    if not isinstance(v, dict):
        return False
    if v.get("infra_error") or ("score" in v and v["score"] is None and v.get("error")):
        return True
    d = v.get("direct")
    if isinstance(d, (list, tuple)) and len(d) == 2 and d[0] is None and d[1] is not None:
        return True
    return any(isinstance(x, dict) and (x.get("infra_error") or ("score" in x and x["score"] is None and x.get("error")))
               for x in v.values())


@dataclass
class _Pass:
    """What one scoring pass of a sample keeps in process memory only (a rescore builds a new TaskState: a new pass)."""
    infra: dict = field(default_factory=dict)    # shared steps that failed for harness reasons: never stored
    images: dict = field(default_factory=dict)   # {tag: image} of every image the pass's components used
    steps: list = field(default_factory=list)    # the image records of the shared steps being computed


_PASSES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_PASSES_BY_ID: dict[int, tuple[Any, _Pass]] = {}   # states that take no weak reference (test doubles)


def _pass(state) -> _Pass:
    try:
        return _PASSES.setdefault(state, _Pass())
    except TypeError:
        return _PASSES_BY_ID.setdefault(id(state), (state, _Pass()))[1]


def note_images(state, images: dict) -> None:
    """Add Docker images a component used ({tag: {"id", "repo_digests"} | {"error"}}, lifecycle.read_images) to the
    sample's scoring pass (`pass_images`) and to each shared step being computed, which stores them with its value."""
    from ..runtime.lifecycle import merge_images
    p = _pass(state)
    for into in (p.images, *p.steps):
        merge_images(into, images)


def pass_images(state) -> dict:
    """{tag: image} of every Docker image the components of the sample's scoring pass used, as each was when used: those
    the pass ran (`run_component`) and those of the stored shared steps it reused (`shared`)."""
    return dict(_pass(state).images)


async def shared(state, key: str, fn: Callable[[], Awaitable[Any]]):
    """Compute a step once per sample and keep it in the store (JSON-serialisable values only), next to the Docker
    images its components used: a later pass that reuses the step adds them to its own (`note_images`).

    A harness failure (`is_infra`) is never stored: a rescore of the log retries it. Within one scoring pass it is
    computed once (kept in process memory only), so the plugins of that pass do not each rerun a failed step."""
    k = "shared:" + key
    hit = store_get(state, k)
    if hit is not None:
        note_images(state, store_get(state, k + ":images") or {})
        return hit
    p = _pass(state)
    if k in p.infra:
        return p.infra[k]
    used: dict = {}
    p.steps.append(used)
    try:
        v = await fn()
    finally:
        p.steps[:] = [s for s in p.steps if s is not used]
    if is_infra(v):
        p.infra[k] = v
    else:
        store_set(state, k, v)
        store_set(state, k + ":images", used)
    return v


# ------------------------------------------------------------------ worker processes and score slots

# Dedicated scoring slot weights per component (issue #105 item #9): heavy multi-node / race / soak components
# hold multiple slots so host RAM/CPU never melts while lighter components run concurrently.
COMPONENT_SLOT_WEIGHT: dict[str, int] = {
    "perf_scale": 2,
    "multi_node_devnet": 2,
    "cross_interop": 2,
    "multi_fork_lifecycle": 2,
}


def component_slot_weight(name: str) -> int:
    env = os.environ.get(f"EIPBENCH_SLOT_WEIGHT_{name.upper()}")
    return max(1, int(env)) if env else COMPONENT_SLOT_WEIGHT.get(name, 1)


def score_slot_count() -> int:
    """The host's scoring cap: <WORK>/score-slots when it holds a number, else EIPBENCH_SCORE_SLOTS (default 3). The file
    is re-read at every acquisition, so a host's cap is tuned without restarting its workers; with the env var alone,
    the scorers started before a raise stayed on a smaller lock range than the new ones and starved (2026-12-06)."""
    try:
        return max(1, int((WORK / "score-slots").read_text().strip()))
    except (OSError, ValueError):
        return max(1, int(os.environ.get("EIPBENCH_SCORE_SLOTS", "3")))


MULTI_SLOT_WAIT = "score-heavy-wait.lock"


def multi_slot_waiting(d: Path) -> bool:
    """True while some multi-slot acquirer waits for its slots: it holds a shared lock on <locks>/score-heavy-wait.lock
    until it gets them (the lock goes with the process if it dies)."""
    try:
        f = open(d / MULTI_SLOT_WAIT)      # missing: no multi-slot acquirer ever waited on this host
    except FileNotFoundError:
        return False
    with f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
    return False


def single_slot_floor(n: int) -> int:
    """While a multi-slot acquirer waits, single-slot acquirers only take slots >= this: the top third, so the slots
    freed below pool up into pairs for the waiter."""
    return max(min(n, 2), n - n // 3)


@asynccontextmanager
async def score_slot(weight: int = 1):
    """Host-wide cap on scoring components running at once (score_slot_count()), across processes: scoring next to
    many agents starved the gates into per-package timeouts (Haiku Small run 2).
    When `weight > 1`, acquires `min(weight, n)` distinct slots atomically (releasing partial holds on contention
    to stay deadlock-free across processes). The slots are tried in random order: lowest-first let processes with a
    larger cap take the locks every smaller-cap process depends on.
    A multi-slot acquirer that has to wait says so (multi_slot_waiting()), and single-slot acquirers then keep to the
    slots from single_slot_floor() up: a stream of single-slot components took every slot the moment it freed, and
    Large devnet components (weight 2) waited up to 8 h for two free at once (studio2, 2026-12-07)."""
    d = WORK / "locks"
    d.mkdir(parents=True, exist_ok=True)
    waiting = None                         # this acquirer's shared lock on MULTI_SLOT_WAIT while it waits
    held: list = []
    try:
        while True:
            n = score_slot_count()
            need = min(max(1, int(weight)), n)
            lo = single_slot_floor(n) if need == 1 and waiting is None and multi_slot_waiting(d) else 0
            for k in random.sample(range(lo, n), n - lo):
                f = open(d / f"score-slot-{k}.lock", "w")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    f.close()
                    continue
                held.append(f)
                if len(held) == need:
                    break
            if len(held) == need:
                break
            for f in held:
                f.close()
            held = []
            if need > 1 and waiting is None:
                f = open(d / MULTI_SLOT_WAIT, "a")
                try:
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    waiting = f
                except OSError:            # a single-slot acquirer's probe holds it for an instant: next round
                    f.close()
            await asyncio.sleep(3.5 + random.random() * 2.5)
        if waiting is not None:
            waiting.close()
            waiting = None
        yield
    finally:
        for f in held:
            f.close()                      # releases each flock
        if waiting is not None:
            waiting.close()


# Wall deadline of one component run (worker start to exit; the wait for a score slot is not counted). Generous: the
# slowest honest run of each, from its own internal limits (gate: geth build 15 min + tests 30 min + 2 retries of 40 min,
# Prysm gate retried up to 3 times; Hive: image build <= 1 h + two simulators; full node: image build + the 2 h driver
# limit; pair: up to three image builds + the devnet driver). Override with EIPBENCH_DEADLINE_<NAME> (seconds).
DEADLINES_S = {"direct": 2 * 3600, "hive": 4 * 3600, "cl": 3 * 3600, "resource": 3 * 3600,
               "fullnode": 4 * 3600, "attacks": 2 * 3600, "pair": 4 * 3600,
               "diff_fuzz": 3 * 3600, "perf_scale": 4 * 3600,
               "byzantine_security": 3 * 3600, "multi_node_devnet": 4 * 3600, "cross_interop": 4 * 3600,
               "multi_fork_lifecycle": 4 * 3600}
DEFAULT_DEADLINE_S = 4 * 3600
GRACE_S = 60        # SIGTERM -> SIGKILL of a worker's process group (its own cleanup: docker rm, Hive, drivers)


def component_deadline(name: str) -> float:
    env = os.environ.get(f"EIPBENCH_DEADLINE_{name.upper()}")
    return float(env) if env else float(DEADLINES_S.get(name, DEFAULT_DEADLINE_S))


def _signal_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


async def stop_worker(p, grace: float = GRACE_S) -> None:
    """SIGTERM to the worker's process group (the worker turns it into SystemExit and cleans up), up to `grace`
    seconds, then SIGKILL to the group."""
    if p.returncode is None:
        _signal_group(p.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(p.wait(), grace)
        except asyncio.TimeoutError:
            pass
    _signal_group(p.pid, signal.SIGKILL)   # children left in the group after the worker exited
    if p.returncode is None:
        await p.wait()


async def run_component(name: str, run: Path, task: str, *, state=None, deadline_s: float | None = None,
                        **kw) -> dict | None:
    """Run components.<name> in a worker process (python -m eip_bench.plugins.worker) under a score slot and return its
    dict. A worker that leaves no result is a harness failure (infra_error), never a candidate failure.

    The Docker images the worker and its drivers built or started per row (its images file, lifecycle.image_used) are
    added to the scoring pass of the sample `state` (`note_images`), whatever the result: the row's provenance lists
    them.

    The worker runs in its own session. When the caller is cancelled, or the worker exceeds its wall deadline
    (`component_deadline`, or `deadline_s`), its process group gets SIGTERM, GRACE_S seconds, then SIGKILL; a deadline
    is recorded as an infra_error. Whatever the worker leaves (labelled containers and networks, Hive's containers,
    driver process groups: eip_bench.runtime.lifecycle) is swept before the slot is released."""
    import sys
    import uuid

    from ..runtime import lifecycle
    logs = WORK / "logs" / "plugins" / run.name
    logs.mkdir(parents=True, exist_ok=True)
    stem = logs / f"{name}-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"   # one set of files per call
    log, out, sweep_file = stem.with_suffix(".log"), stem.with_suffix(".json"), stem.with_suffix(".sweep")
    images = stem.with_suffix(".images")
    cid = f"{name}-{uuid.uuid4().hex[:12]}"
    deadline = deadline_s if deadline_s is not None else component_deadline(name)
    env = {**os.environ, lifecycle.ENV_ID: cid, lifecycle.ENV_SWEEP: str(sweep_file), lifecycle.ENV_IMAGES: str(images)}
    timed_out = False

    async def sweep() -> None:
        gone = await asyncio.to_thread(lifecycle.sweep, cid, sweep_file)
        if gone:
            with open(log, "a") as f:
                f.write(f"=== swept after the worker: {', '.join(gone)}\n")

    async with score_slot(component_slot_weight(name)):
        t0 = time.time()
        with open(log, "wb") as f:
            f.write(f"=== {time.strftime('%F %T')} {name} {run} {task} (component {cid}, deadline {deadline:.0f}s)\n".encode())
            f.flush()
            p = await asyncio.create_subprocess_exec(sys.executable, "-m", "eip_bench.plugins.worker", name, str(run), task,
                                                     str(out), json.dumps(kw), stdout=f, stderr=f, env=env,
                                                     start_new_session=True)
            try:
                await asyncio.wait_for(p.wait(), deadline)
                _signal_group(p.pid, signal.SIGKILL)   # anything the worker left running in its session
            except asyncio.TimeoutError:
                timed_out = True
                await stop_worker(p)
            except asyncio.CancelledError:
                async def stop_and_sweep():
                    await stop_worker(p)
                    await sweep()
                await lifecycle.finish_anyway(stop_and_sweep())
                raise
        await sweep()
    if state is not None:
        note_images(state, lifecycle.read_images(images))
    if timed_out:
        out.unlink(missing_ok=True)   # written during the grace period: the run was cut, its result is not a verdict
        return infra_result(name, f"{name} exceeded its {deadline:.0f}s deadline and was killed (see {log})")
    if out.is_file():
        return json.loads(out.read_text())
    return infra_result(name, f"{name} worker exited {p.returncode} after {time.time() - t0:.0f}s without a result (see {log})")
