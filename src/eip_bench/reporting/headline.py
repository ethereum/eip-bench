"""The headline: report rows rebuilt from an Inspect log, and the per-attempt score formula.

The headline is a versioned function of the plugin results, not a plugin: adding a plugin never changes it. Every row
records the version that computed its score (row["headline"]).

headline_v2 (v1 plus the empty-patch rule, 2026-12-14):
- direct infra error: no score (the attempt is rescored, not solved in the summary)
- else the mean of the components the task has: direct and Hive (EL, where Hive counts 0 when it was skipped and
  nothing on an infra error), CL vectors (CL), then resource, full node, RPC, attacks and the Large plugins (EL), the
  pair devnet and the Large plugins (CL)
- any component with a scorer error: no score
- an empty patch (row["empty_patch"]: the agent's final diff is empty in every checkout): 0, whatever the stock client
  already passes. The components keep what the scorers measured.
`score_conformance` is the same mean over direct, Hive and CL vectors only (0 for an empty patch).
"""
from __future__ import annotations

import re
import sys
from datetime import datetime, timezone

from .summary import infra_components

HEADLINE = "v2"
NOT_A_COMPONENT = "not a component"     # row["hive"]["skipped"] of an EL task without Hive fixtures
# Large-bucket opt-in scoring plugins (issue #105): inert on Small/Medium tasks whose tests.json omits them.
LARGE_EL_PLUGINS = ("diff_fuzz", "perf_scale", "byzantine_security")
LARGE_CL_PLUGINS = ("multi_node_devnet", "cross_interop", "multi_fork_lifecycle")
LARGE_PLUGINS = (*LARGE_EL_PLUGINS, *LARGE_CL_PLUGINS)
# plugins whose `data` are report-row components; any other plugin is reported next to the row under row["plugins"]
ROW_PLUGINS = ("direct", "hive", "cl", "resource", "fullnode", "rpc", "attacks", "pair", *LARGE_PLUGINS)
# plugins whose `data` are row fields that are not components: row["provenance"], where the row comes from, and
# row["testset"], the test set it is scored on
ROW_FIELDS = ("provenance",)


def subsystem_scores(row: dict) -> dict[str, float]:
    """Granular per-subsystem milestone breakdown for Large tasks (issue #105 item #9)."""
    out: dict[str, float] = {}
    if row.get("score_conformance") is not None:
        out["spec_conformance"] = row["score_conformance"]
    for nm in ("fullnode", "rpc", "resource", "attacks", "pair", *LARGE_PLUGINS):
        c = row.get(nm)
        if isinstance(c, dict) and c.get("score") is not None:
            out[nm] = round(float(c["score"]), 3)
    return out


def headline_v2(row: dict) -> dict:
    """Set row["score"], row["score_conformance"] (and infra_components) from the component entries, and
    row["headline"] to the version that set them."""
    row["headline"] = HEADLINE
    layers = row.get("layers") or ["el"]
    has_el, has_cl = "el" in layers, "cl" in layers
    if (row.get("direct_gated") or {}).get("score", 0) is None:      # direct infra error
        row.update(infra_components=["direct"], score=None, score_conformance=None)
        return row
    dp, dt_ = row["direct"]
    no_direct = dt_ is None                  # engine-only EL task (no direct in tests.json): Hive is the EL score
    d = (dp or 0) / (dt_ or 1)
    h = row["hive"]
    # no Hive entry: an infra error, or an EL task whose tests.json has no Hive component (an RPC-only task)
    hv = [] if (h.get("score") is None and (h.get("error") or h.get("skipped") == NOT_A_COMPONENT)) \
        else [h.get("score") or 0.0]
    comps = ([] if no_direct else [d]) + hv if has_el else []
    if has_cl and row.get("cl") and row["cl"].get("score") is not None:
        comps.append(row["cl"]["score"])
    row["score_conformance"] = round(sum(comps) / max(len(comps), 1), 3)
    el_extra = ("resource", "fullnode", "rpc", "attacks", *LARGE_EL_PLUGINS) if has_el else ()
    cl_extra = ("pair", *LARGE_CL_PLUGINS, *(("perf_scale", "byzantine_security") if not has_el else ())) if has_cl else ()
    for nm in el_extra + cl_extra:
        if row.get(nm) and row[nm].get("score") is not None:
            comps.append(row[nm]["score"])
    row["score"] = round(sum(comps) / max(len(comps), 1), 3)
    if any(row.get(nm) is not None for nm in LARGE_PLUGINS):
        row["subsystem_scores"] = subsystem_scores(row)
    bad = infra_components(row)
    if bad:
        row.update(infra_components=bad, score=None, score_conformance=None)
    elif row.get("empty_patch"):   # nothing the stock client passes is the candidate's work
        row.update(score=0.0, score_conformance=0.0)
    return row


def _has_component(task: str, name: str) -> bool:
    """Whether the task's tests.json lists the component (True for a task the checkout does not know)."""
    from ..config import task_tests
    try:
        return name in task_tests(task)
    except (ValueError, FileNotFoundError, KeyError):
        return True


def row_from_sample(sample) -> dict | None:
    """One report row from an EvalSample (None when the sample never finished its attempt). `scored_at`: when its
    scoring ended (scoring_end), ISO 8601 in UTC."""
    store = sample.store or {}
    base = store.get("eipbench:row")
    if not base:
        return None
    row = dict(base)
    patches = store.get("eipbench:patches")   # every checkout's final diff (runtime.benchmark.record_attempt)
    if patches:
        row["empty_patch"] = not any(str(p or "").strip() for p in patches.values())
    for name, sc in (sample.scores or {}).items():
        meta = sc.metadata or {}
        if name in ROW_PLUGINS or name in ROW_FIELDS:
            row.update({k: v for k, v in (meta.get("data") or {}).items() if k != "infra"})
        else:
            row.setdefault("plugins", {})[name] = {"value": sc.value, "data": meta.get("data"), "report": sc.explanation}
    layers = row.get("layers") or ["el"]
    if "hive" not in row:     # the Hive plugin only runs for EL tasks
        why = ("direct infra error" if (row.get("direct_gated") or {}).get("score", 0) is None else
               "no EL layer" if "el" not in layers else
               NOT_A_COMPONENT if not _has_component(row["task"], "hive") else "not scored")
        row["hive"] = {"score": None, "skipped": why}
    from ..scorers.hive import skipped_groups_fix
    row["hive"] = skipped_groups_fix(row["hive"])   # a skipped Hive run lists its groups as skipped, never as failed
    row.setdefault("direct", [None, None])   # a task without direct fixtures (CL-only, engine-only)
    row.update(scorer_times(sample))
    end = scoring_end(sample)
    row["scored_at"] = end.isoformat(timespec="seconds") if end else None
    return headline_v2(row)


def _scorer_spans(sample):
    """(name, begin, end) of each scorer span in the sample's events: those of every scoring pass the log holds (a
    rescore adds its spans, or replaces the last pass's)."""
    begins = {}
    for e in getattr(sample, "events", None) or []:
        if e.event == "span_begin" and getattr(e, "type", None) == "scorer":
            begins[e.id] = (e.name, e.timestamp)
        elif e.event == "span_end" and getattr(e, "id", None) in begins:
            name, t0 = begins.pop(e.id)
            yield name, t0, e.timestamp


def scorer_times(sample) -> dict:
    """Wall seconds of each scorer of the sample (from the log's scorer spans, which include waiting for a scoring
    slot) and their sum, `scoring_s`. Empty for a log without events."""
    out = {}
    for name, t0, t1 in _scorer_spans(sample):
        out[name] = round(out.get(name, 0) + (t1 - t0).total_seconds(), 1)
    return {"scorer_s": {k: v for k, v in out.items() if v >= 0.1}, "scoring_s": round(sum(out.values()))} if out else {}


def _utc(t) -> datetime | None:
    """A datetime or an ISO 8601 string as an aware UTC datetime (a naive one is taken as UTC), None when unreadable."""
    if t and not isinstance(t, datetime):
        try:
            t = datetime.fromisoformat(str(t))
        except ValueError:
            return None
    if not t:
        return None
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def scoring_end(sample) -> datetime | None:
    """When the sample's scoring ended, in UTC: the end of its last scorer span, else its `completed_at`. A rescore
    leaves completed_at as the first pass wrote it, so only the spans date a rescore. None when neither is recorded.
    The eval's `created` (report.enrich) is when the eval started, before any of its attempts: it dates no scoring
    (L1, #328)."""
    ends = [u for _, _, t1 in _scorer_spans(sample) if (u := _utc(t1))]
    return max(ends) if ends else _utc(getattr(sample, "completed_at", None))


def pending(sample) -> bool:
    """A sample whose attempt finished (it has a row) that no score component scored, and whose scoring did not fail:
    a pass that ran none of the task's components (`run --plugins diff_size`, a `rescore --plugins diff_size` without
    --append, a conformance-only pass of an RPC-only task). Its row would show every component as missing and count as
    an EIP not solved, so a report leaves it out. A sample whose scoring failed (an Inspect sample error) stays in, as an
    infra row: it was scored, and its result is "rescore it"."""
    return not any(n in ROW_PLUGINS for n in (sample.scores or {})) and not getattr(sample, "error", None)


def run_started(row: dict) -> int:
    """When the row's attempt started: the unix time its run dir name ends in (runtime.attempt.new_run_dir), 0 for a row
    without one (an attempt that left no run dir, a dir named by hand)."""
    m = re.search(r"-(\d{10})/?$", str(row.get("run") or ""))
    return int(m.group(1)) if m else 0


def _ended(sample, log) -> datetime | None:
    """When the sample's scoring ended (scoring_end, else when its log's eval ended), None when neither is recorded."""
    return scoring_end(sample) or _utc(log.stats.completed_at if log.stats else None)


def attempt_valid(row: dict) -> bool:
    """Whether a row's attempt is the model's work (rows_from_logs): it left a run dir (a sample without one is an
    attempt the harness gave up on: no result.json, its infra retries used up, a draining host) and did not end in an
    agent infra failure (`agent_infra`: the machine, the model API or the account, as the harness reads how the attempt
    ended, runtime.benchmark.agent_infra). Never by its score."""
    return bool(row.get("run")) and not row.get("agent_infra")


def rows_from_logs(paths, per_model: bool = False) -> list[dict]:
    """Report rows of one or more .eval logs, one per task and client pair (`summary.cell_clients`: the rows of an
    EL-only task under two CL clients are attempts of one pair), whatever the order of the logs and of their samples
    (epochs included):
    - samples of one run (its run dir: a rescore, or an epoch that replayed or resumed the same attempt): the one whose
      scoring ended last. Two samples of one run that cannot be told apart that way (the same end, or none recorded)
      raise ValueError: neither may silently replace the other. One sample read twice (the same uuid and scoring end)
      counts once, and a pending sample (`pending`: no score component ran) never replaces a scored one
    - runs of one task and client pair (a re-run, an epoch that ran its own attempt, another label's attempt): in the
      order they started (`run_started`), the first valid one (`attempt_valid`), whatever any of them scored. An
      attempt that is not valid is replaced by the next one, a valid one never is, so a re-run replaces an agent infra
      failure and nothing else. When none is valid, the last one (it has no score: attempt the task again). Of two
      that started in the same second, the one scored last, as above
    - a pair whose run to report holds pending samples only gets no row (score that run): a report holds scored rows
    Each replaced or left-out sample is named on stderr. Each row records how many runs of its task and client pair the
    logs hold (`attempts`, its own included) and names its pair in `clients` (none for geth + Prysm).

    `per_model` (the logs of several models, eip_bench.reporting.compare): one row per model, effort asked for, task and
    client pair, by the same rules. Neither the logs of two models nor a replay log (which scores the run dirs of any
    model) may then replace another model's row, and a model's rows of two efforts both stay. A row that records no
    model (an attempt that left no run dir) takes its log's agent model, and one that records no effort its log's."""
    from inspect_ai.log import read_eval_log

    from ..runtime.effort import check as effort_asked
    from .summary import cell_clients

    def pick(a: tuple, b: tuple, keys: dict) -> tuple:
        """The sample to report of two: by each key in turn (why -> key), never by their order."""
        for why, key in keys.items():
            x, y = key(a), key(b)
            if x is None or y is None:
                break
            if x != y:
                new, old = (a, b) if x > y else (b, a)
                print(f"[report] {new[1]['task']}: {new[2]} replaces {old[2]} ({why})", file=sys.stderr, flush=True)
                return new
        raise ValueError(f"{a[1]['task']}: cannot tell which of two samples to report ({a[2]}, ended {a[0]}, and {b[2]}, "
                         f"ended {b[0]})")
    by_run: dict[tuple, tuple] = {}     # ([model, effort asked,] task, clients, run) -> (end, row, where, sample uuid)
    unscored: dict[tuple, list[tuple]] = {}   # the same key -> its pending samples
    for p in paths:
        log = read_eval_log(str(p))
        args = dict(log.eval.task_args or {}) if per_model else {}
        for s in log.samples or []:
            r = row_from_sample(s)
            if r is None:
                continue
            who: tuple = ()
            if per_model:
                r["model"] = r.get("model") or args.get("agent_model") or None
                who = (r["model"], r.get("effort_requested") or effort_asked(args.get("effort")))
            k = (*who, r["task"], tuple(sorted((cell_clients(r) or {}).items())), r.get("run"))
            new = (_ended(s, log), r, f"{p} sample {s.id} epoch {s.epoch}", s.uuid)
            if pending(s):
                unscored.setdefault(k, []).append(new)
                continue
            cur = by_run.get(k)
            if cur is not None and cur[3] and cur[3] == s.uuid and cur[0] == new[0]:   # the same sample, read twice
                continue
            by_run[k] = new if cur is None else pick(cur, new, {"the same run, scored later": lambda x: x[0]})
    never_scored: set[int] = set()      # id() of the row of a run that pending samples alone hold
    for k, xs in unscored.items():
        if k not in by_run:             # it still counts as an attempt of its pair, in the order the runs started
            by_run[k], xs = xs[0], xs[1:]
            never_scored.add(id(by_run[k][1]))
        for x in xs:
            print(f"[report] {x[1]['task']}: {x[2]} was never scored (no score component ran): left out",
                  file=sys.stderr, flush=True)
    by_pair: dict[tuple, list[tuple]] = {}   # ([model, effort asked,] task, clients) -> its runs
    for k, x in by_run.items():
        by_pair.setdefault(k[:-1], []).append(x)
    rows = []
    for runs in by_pair.values():
        valid = [x for x in runs if attempt_valid(x[1])]
        start = (min if valid else max)(run_started(x[1]) for x in valid or runs)
        first = [x for x in valid or runs if run_started(x[1]) == start]
        best = first[0]
        for x in first[1:]:
            best = pick(best, x, {"started in the same second, scored later": lambda y: y[0]})
        for x in runs:
            if any(x is y for y in first):   # the reported sample, or one that pick named
                continue
            why = ("no attempt is valid, the last one" if not valid else
                   "an earlier attempt" if attempt_valid(x[1]) else
                   f"that attempt ended in an agent infra failure: {x[1]['agent_infra']}" if x[1].get("agent_infra")
                   else "that sample left no run dir")
            print(f"[report] {x[1]['task']}: {best[2]} replaces {x[2]} ({why})", file=sys.stderr, flush=True)
        if id(best[1]) in never_scored:  # the run to report was never scored: no row until it is
            print(f"[report] {best[1]['task']}: {best[2]} was never scored (no score component ran): its task and "
                  "client pair is left out", file=sys.stderr, flush=True)
            continue
        row = best[1]
        row["attempts"] = len(runs)
        if cl := cell_clients(row):   # the pair it is reported under: an EL-only task's names the default CL client
            row["clients"] = cl
        else:
            row.pop("clients", None)
        rows.append(row)
    from ..config import all_tasks
    order = {t: i for i, t in enumerate(all_tasks())}
    return sorted(rows, key=lambda r: (order.get(r["task"], 1 << 30), sorted((r.get("clients") or {}).items()),
                                       str(r.get("model") or ""), str(r.get("effort_requested") or "")))
