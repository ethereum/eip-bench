"""The two headline scores of a bench run (deterministic, computed from the report rows).

1. solved: share of EIPs where EVERY hidden test passes: all direct fixtures, all Hive fixtures and every
   resource / full-node / attack test the EIP has, plus (CL tasks) every CL spec vector and every devnet scenario.
2. tests: share of all hidden tests that pass, summed over components and EIPs (micro-average).

The denominator of (2) is FIXED per task (`<task dir>/tests.json`: the number of hidden tests of every component the
task has, independent of the candidate): a component that was not scored (a build failure, a skipped Hive, ...) counts
0 passed out of its fixed total, so two models are always compared on the same tests.
"""
from __future__ import annotations

from ..clients import DEFAULT_CL, DEFAULT_EL
from ..config import all_tasks, task_checks, task_layers, task_tests

LARGE_COMPONENTS = ("diff_fuzz", "perf_scale", "byzantine_security",
                    "multi_node_devnet", "cross_interop", "multi_fork_lifecycle")
COMPONENTS = ("direct", "hive", "resource", "fullnode", "rpc", "attacks", "cl", "pair", *LARGE_COMPONENTS)


def load_totals() -> dict[str, dict[str, int]]:
    """{task: {component: n}} from every task's tests.json."""
    return {t: task_tests(t) for t in all_tasks()}


def scored_counts(row: dict) -> dict[str, tuple[int, int]]:
    """component -> (passed, total) of what the row actually scored."""
    out: dict[str, tuple[int, int]] = {}
    d = row.get("direct") or [0, 0]
    out["direct"] = (int(d[0] or 0), int(d[1] or 0))
    h = row.get("hive") or {}
    if h.get("total") is not None:
        out["hive"] = (int(h.get("passed") or 0), int(h["total"]))
    for c in ("resource", "fullnode", "rpc", "attacks", "cl", "pair", *LARGE_COMPONENTS):
        x = row.get(c)
        if x and x.get("score") is not None and x.get("n"):
            out[c] = (int(x["passed"]) if x.get("passed") is not None else round(x["score"] * x["n"]), int(x["n"]))
    return out


def not_applicable_count(row: dict, comp: str) -> int:
    """How many checks of the row's `comp` were left out as not applicable on its client (its `not_applicable`) and are
    still checks of the task. An entry that names a check the task no longer has (config.task_checks: a check removed
    from the task files after the row was scored, which rows of that time still list) is not part of today's fixed
    total, so it is ignored. When the task files do not list the component's checks, every entry counts."""
    x = row.get(comp)
    na = (x.get("not_applicable") or ()) if isinstance(x, dict) else ()
    if not na:
        return 0
    try:
        live = task_checks(row.get("task") or "", comp)
    except (ValueError, OSError):   # a task this checkout does not know (or an unreadable task file)
        live = None
    return len(na) if live is None else sum(1 for name in na if name in live)


def counts(row: dict, totals: dict) -> dict[str, tuple[int, int]]:
    """component -> (passed, total) of one report row: the total of every component of the task is its fixed one
    (`totals`), and a component the candidate was not scored on (Hive skipped, ...) has 0 passed. An empty patch
    (row["empty_patch"]) passes nothing, as its headline is 0: what the stock client passes is not the candidate's."""
    got = scored_counts(row)
    empty = bool(row.get("empty_patch"))
    out = {}
    for comp, n in totals[row["task"]].items():
        p, t = got.get(comp, (0, 0))
        na = not_applicable_count(row, comp)
        expected_n = max(n - na, 0) if (na and t > 0) else n
        total = max(expected_n, t)
        out[comp] = (0 if empty else min(p, total), total)
    return out


def infra_components(row: dict, totals: dict | None = None) -> list[str]:
    """Components of a row that hit a scorer infrastructure error (no score, an error recorded: docker, Hive, driver,
    missing vectors, ...). Such a component is not a candidate failure, but with fixed denominators it would count 0
    passed of its whole total, so the row is excluded from the headline, to rescore.
    Components that are skipped or not applicable (score None without an error) are not infra errors.

    A component of the task's fixed set (`totals`, default the task's tests.json) is also an infra
    error when it is ABSENT from the row (its plugin never ran: the scoring sample errored, e.g. a harness ImportError
    mid-run, or a partial rescore) or when it was scored on another number of hidden tests than the task's fixed total
    (a stale hidden set on the scoring host, a run cut short, vectors no runner can start): neither is a verdict on the
    candidate's code.

    A component the task does not have (not in its tests.json: Hive "no EL layer" on a CL-only task, ...) is never an
    infra error, whatever the row says about it: it has no tests to count."""
    out = []
    known = _fixed_totals(row, totals)   # None: a task this checkout does not know (every component is judged)
    has = (lambda c: True) if known is None else (lambda c: c in known)
    d, dg = row.get("direct"), row.get("direct_gated")
    # direct is a [passed, total] list, not a dict: [None, n] (n hidden fixtures, no count) is a harness failure of
    # direct, never a 0; [None, None] is a task without direct fixtures
    if has("direct") and ((isinstance(d, (list, tuple)) and len(d) == 2 and d[0] is None and d[1] is not None) or
                          (isinstance(dg, dict) and dg.get("score") is None)):
        out.append("direct")
    for c in COMPONENTS:
        if not has(c):
            continue
        x = row.get(c)
        if isinstance(x, dict) and x.get("score") is None and (x.get("infra_error") or x.get("error")):
            out.append(c)
    fixed = known
    if fixed:
        got = scored_counts(row)
        for c, n in fixed.items():
            if c in out:
                continue
            x = row.get(c)
            if c == "direct":
                ran = isinstance(d, (list, tuple)) and len(d) == 2 and d[1] is not None
            elif c == "hive":   # skipped by design (direct failed, not a component) counts 0 / its total; "not scored" never ran
                ran = isinstance(x, dict) and (x.get("score") is not None or x.get("total") is not None
                                               or (x.get("skipped") not in (None, "not scored")))
            else:   # a component with no count (score None, n 0: e.g. every vector "never started") scored nothing
                ran = c in got
            na = not_applicable_count(row, c)   # entries for checks the task no longer has are ignored
            if not ran or (c in got and got[c][1] + na != n):
                out.append(c)
    return out


def _fixed_totals(row: dict, totals: dict | None) -> dict | None:
    """The task's fixed per-component totals ({} / None for a task this checkout does not know)."""
    if totals is not None:
        fixed = totals.get(row.get("task"))
    else:
        try:
            fixed = task_tests(row["task"])
        except Exception:  # noqa: BLE001  a task this checkout does not know
            return None
    return fixed


def _failed_on_race(check: object) -> bool:
    """A race_node check that failed with a data race on record and no mark of perf_scale 3, which records such a race
    (metrics race_scored false) instead of failing the check on it (#373)."""
    if not (isinstance(check, dict) and check.get("kind") == "race_node" and check.get("pass") is False):
        return False
    m = check.get("metrics") if isinstance(check.get("metrics"), dict) else {}
    return m.get("race_scored") is not False and (m.get("race") is True or "DATA RACE" in str(check.get("detail", "")))


# What a CL task's Go -race check wrote when it failed on a data race, before perf_scale 3 (#373) recorded the race and let
# the same tests without -race decide: no check writes either since.
_CL_RACE_FAILURES = ("DATA RACE detected", "data_race=True")


def _cl_failed_on_race(ps: dict) -> bool:
    """A CL task's perf_scale result (prysm_cl_plugin_driver) with a check that failed on a data race in its Go -race
    run: perf_scale 1 and 2 (#373)."""
    details = ps.get("details")
    return isinstance(details, dict) and any(
        isinstance(d, dict) and d.get("pass") is False and any(s in str(d.get("detail", "")) for s in _CL_RACE_FAILURES)
        for d in details.values())


def retired_rules(row: dict) -> list[str]:
    """The rules a stored row was scored under that today's scorers no longer apply, each a reason to rescore it: Hive
    skipped because direct failed (hive plugin 1, before #356), a scored perf_scale race_unit check (perf_scale 1,
    before #352), a race_node check failed on a data race that geth's -race build reported and a CL task's Go -race
    check failed on a data race on Prysm (perf_scale 1 and 2, before #373). The other change of perf_scale 2
    (nethtest's start-up, #354) leaves no mark in a row: the plugin versions in the scoring log's header tell it."""
    out = []
    h = row.get("hive")
    if isinstance(h, dict) and h.get("skipped") == "direct failed":
        out.append("Hive skipped because direct failed (#356)")
    ps = row.get("perf_scale")
    checks = ps.get("checks") if isinstance(ps, dict) else None
    if isinstance(checks, dict) and any(isinstance(c, dict) and c.get("kind") == "race_unit" for c in checks.values()):
        out.append("perf_scale scored race_unit (#352)")
    if isinstance(checks, dict) and any(_failed_on_race(c) for c in checks.values()):
        out.append("perf_scale failed race_node on a data race (#373)")
    if isinstance(ps, dict) and _cl_failed_on_race(ps):
        out.append("perf_scale failed a CL -race check on a data race (#373)")
    return out


def cell_clients(row: dict) -> dict[str, str] | None:
    """The client pair a row is an attempt of (None: geth + Prysm): its `clients`, with the default CL client for an
    EL-only task, which uses no CL client (clients.Selection.for_task). The rows of an EL-only task and EL client under
    two CL clients are attempts of one task and client pair (L2, #329), of which a report keeps one
    (headline.rows_from_logs). The layers are the row's (`layers`), else its task's: a row of neither keeps its pair."""
    c = row.get("clients")
    if not c:
        return None
    layers = row.get("layers")
    if layers is None:
        try:
            layers = task_layers(row["task"])
        except (KeyError, ValueError, OSError):   # a task this checkout does not know
            layers = None
    el = c.get("el") or DEFAULT_EL
    cl = DEFAULT_CL if layers is not None and "cl" not in layers else c.get("cl") or DEFAULT_CL
    return None if (el, cl) == (DEFAULT_EL, DEFAULT_CL) else {"el": el, "cl": cl}


def row_key(row: dict) -> str:
    """A row's entry in the summary: its task, with its client pair (`cell_clients`) when that is not geth + Prysm (as
    in the report)."""
    cl = cell_clients(row)
    return row["task"] + (f" ({cl['el']} + {cl['cl']})" if cl else "")


def headline_version(rows: list[dict], what: str = "a summary") -> str | None:
    """The one headline version of `rows` (row["headline"], "v1" for a row that records none), None without rows.
    Scores of two versions mean different things, so a mix raises ValueError: `what` (a summary, a comparison) takes
    rows of one version."""
    versions = {r.get("headline") or "v1" for r in rows}
    if len(versions) > 1:
        raise ValueError(f"rows of headline versions {', '.join(sorted(versions))}: {what} takes rows of one "
                         "version (recompute or rescore the others)")
    return next(iter(versions), None)


def testset_of(row: dict) -> tuple[int | None, str | None]:
    """(version, digest) of the test set the row was scored on (row["testset"], the `provenance` plugin), (None, None)
    for a row that records none."""
    ts = row.get("testset")
    return (ts.get("version"), ts.get("digest")) if isinstance(ts, dict) else (None, None)


def testset_version(rows: list[dict], what: str = "a summary") -> dict | None:
    """The one test set of `rows` ({version, digest} of tasks/testset.lock.json, `testset_of`), None when they record
    none or there are no rows. Rows of two test sets count other hidden tests, so a mix raises ValueError (a row that
    records none is a test set of its own, and a version cut by another lock, of another digest, is another one):
    `what` (a summary, a comparison) takes rows of one test set."""
    sets = {testset_of(r) for r in rows}
    if len(sets) > 1:
        names = sorted("none recorded" if v is None else f"{v} ({str(d or '')[:12]})" for v, d in sets)
        raise ValueError(f"rows of test sets {', '.join(names)}: {what} takes rows of one test-set version (rescore "
                         "the others on it)")
    v, d = next(iter(sets), (None, None))
    return None if v is None else {"version": v, "digest": d}


def off_testset(row: dict) -> list[str]:
    """What of the row's task inputs were not the ones its test set pins (row["testset"]["differs"]: "tests.json",
    "task files", "hidden data", ...), [] for a row scored on them or that records no test set. Such a row is
    rescored on the inputs its test set pins."""
    ts = row.get("testset")
    if not isinstance(ts, dict) or ts.get("match"):
        return []
    return list(ts.get("differs") or ["not the locked inputs"])


def row_infra(row: dict, totals: dict | None = None) -> list[str]:
    """The components of a row that hit a scorer infrastructure error: the ones it records (`infra_components`, set by
    headline_v2), else the ones `infra_components` finds against the task's fixed totals. A row with any is not a
    scored row (rescore it)."""
    return list(row.get("infra_components") or infra_components(row, totals))


def summarize(rows: list[dict], totals: dict | None = None) -> dict:
    """Headline numbers, one entry per task and client pair (`row_key`, two rows of one pair raise ValueError).
    `totals`: fixed per-task denominators (default: every tasks/*/tests.json).

    The rows must share one headline version (row["headline"], "v1" for a row that records none): scores of two
    versions mean different things, so a mix raises ValueError. `headline` in the result is that version (None
    without rows). Rows scored under a rule the scorers no longer apply (`retired_rules`) are listed under
    `retired_rules`, and `render` names them. The task and client pairs whose logs held more than one attempt (the
    rows' `attempts`, headline.rows_from_logs) are listed under `reattempted` with their number of attempts.

    The rows must share one test set too (`testset_version`: the version and digest of tasks/testset.lock.json they were
    scored on, a row that records none being its own): two test sets count other hidden tests, so a mix raises
    ValueError. `testset` in the result is that one ({version, digest}, None when the rows record none), and
    `testset_mismatch` lists the rows whose task inputs were not the ones it pins (`off_testset`): `render` names
    them, to rescore.

    A row with a scorer infrastructure error (no score, rescore it) is an EIP not solved: it counts in `eips` and in the
    denominator of `solved_pct`, and is listed under `infra_errors` (its components under `infra`). It is left out of
    the hidden-test counts and the averages, as its results are not all known (a scorer error is not a candidate
    failure)."""
    totals = totals if totals is not None else load_totals()
    version = headline_version(rows)
    testset = testset_version(rows)
    keyed: dict[str, dict] = {}
    for r in rows:
        if (k := row_key(r)) in keyed:
            raise ValueError(f"two rows of {k}: a summary takes one row per task and client pair")
        keyed[k] = r
    infra = {k: bad for k, r in keyed.items() if (bad := row_infra(r, totals))}
    scored = {k: r for k, r in keyed.items() if k not in infra}
    per = {k: counts(r, totals) for k, r in scored.items()}
    passed = sum(p for c in per.values() for p, _ in c.values())
    total = sum(t for c in per.values() for _, t in c.values())
    solved = [t for t, c in per.items() if c and all(p == tot for p, tot in c.values())]
    unsolved = {t: {k: f"{p}/{tot}" for k, (p, tot) in c.items() if p != tot} for t, c in per.items() if t not in solved}
    return {"averages": _averages(list(scored.values())), "eips": len(keyed), "scored": len(scored), "solved": len(solved),
            "solved_pct": round(100 * len(solved) / max(len(keyed), 1), 1), "tests_passed": passed, "tests_total": total,
            "tests_pct": round(100 * passed / max(total, 1), 2), "unsolved": unsolved, "infra_errors": sorted(infra),
            "infra": {k: list(infra[k]) for k in sorted(infra)}, "headline": version,
            "retired_rules": {k: why for k, r in keyed.items() if (why := retired_rules(r))},
            "testset": testset, "testset_mismatch": {k: off for k, r in keyed.items() if (off := off_testset(r))},
            "reattempted": {k: n for k, r in keyed.items() if (n := r.get("attempts") or 1) > 1}}


def _averages(rows: list[dict]) -> dict:
    """Per-EIP means and run totals of the score, agent / scoring time, token buckets and cost (each over the rows
    that have the number; `n_*` says how many)."""
    def mean(xs: list) -> float | None:
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    def total(xs: list) -> float | None:
        xs = [x for x in xs if x is not None]
        return sum(xs) if xs else None
    from .pricing import cost
    walls = [r.get("wall_s") for r in rows]
    scoring = [r.get("scoring_s") for r in rows]
    toks = [r.get("tokens") or {} for r in rows]
    costs = [r["cost_usd"] if "cost_usd" in r else cost(r.get("model"), r.get("tokens")) for r in rows]
    out = {"score": mean([r.get("score") for r in rows]), "wall_s": mean(walls), "scoring_s": mean(scoring),
           "tokens": mean([t.get("total") for t in toks]), "output_tokens": mean([t.get("output") for t in toks]),
           "cost_usd": mean(costs), "n_wall": sum(w is not None for w in walls), "n_scoring": sum(x is not None for x in scoring),
           "n_tokens": sum(t.get("total") is not None for t in toks), "n_cost": sum(c is not None for c in costs)}
    out["totals"] = {"wall_s": total(walls), "scoring_s": total(scoring), "cost_usd": total(costs),
                     **{k: total([t.get(k) for t in toks]) for k in ("input", "cache_read", "cache_write", "output", "total")}}
    return out


def render(s: dict) -> str:
    lines = [f"- **EIPs fully solved (every hidden test passes): {s['solved']}/{s['eips']} = {s['solved_pct']}%**",
             f"- **Hidden tests passed: {s['tests_passed']}/{s['tests_total']} = {s['tests_pct']}%**"]
    lines.append("  - denominator: fixed per task (every hidden test of every component of the task. A component that was "
                 "not scored, such as a build failure or a skipped Hive, counts 0 passed)")
    if ts := s.get("testset"):
        lines.append(f"  - test set {ts['version']} (tasks/testset.lock.json, digest {str(ts['digest'] or '')[:12]})")
    for t, miss in s["unsolved"].items():
        lines.append(f"  - {t}: " + ", ".join(f"{k} {v}" for k, v in miss.items()))
    a = s.get("averages") or {}
    if a.get("score") is not None:
        from eip_bench.reporting.usage import fmt_tokens
        parts = [f"score {a['score']:.3f}"]
        if a.get("wall_s") is not None:
            parts.append(f"agent time {a['wall_s'] / 60:.1f} min (n={a['n_wall']})")
        if a.get("scoring_s") is not None:
            parts.append(f"scoring time {a['scoring_s'] / 60:.1f} min (n={a['n_scoring']})")
        if a.get("tokens") is not None:
            parts.append(f"tokens {fmt_tokens(a['tokens'])} total, {fmt_tokens(a['output_tokens'])} output (n={a['n_tokens']})")
        if a.get("cost_usd") is not None:
            parts.append(f"cost ${a['cost_usd']:,.2f} (n={a['n_cost']})")
        lines.append("- **Average per EIP: " + "; ".join(parts) + "**")
        t = a.get("totals") or {}
        if t.get("total") is not None or t.get("wall_s") is not None:
            tp = []
            if t.get("wall_s") is not None:
                tp.append(f"agent time {t['wall_s'] / 3600:.1f} h")
            if t.get("scoring_s") is not None:
                tp.append(f"scoring time {t['scoring_s'] / 3600:.1f} h")
            if t.get("total") is not None:
                tp.append("tokens " + ", ".join(f"{fmt_tokens(t[k])} {k.replace('_', ' ')}"
                                                for k in ("input", "cache_read", "cache_write", "output")) +
                          f" ({fmt_tokens(t['total'])} total)")
            if t.get("cost_usd") is not None:
                tp.append(f"cost ${t['cost_usd']:,.2f}")
            lines.append("- **Run total: " + "; ".join(tp) + "**")
    if s.get("reattempted"):
        ra = s["reattempted"]
        lines.append(f"- NOTE: {len(ra)} EIP(s) were attempted more than once. Each counts its first valid attempt "
                     "(one that left a run dir and did not end in an agent infra failure), whatever it scored: "
                     + ", ".join(f"{k} ({n} attempts)" for k, n in ra.items()))
    if s.get("testset_mismatch"):
        mm = s["testset_mismatch"]
        lines.append(f"- NOTE: {len(mm)} row(s) were scored on task inputs other than the ones their test set pins "
                     "(rescore them on those): " + ", ".join(f"{k} ({', '.join(v)})" for k, v in mm.items()))
    if s.get("retired_rules"):
        rr = s["retired_rules"]
        lines.append(f"- NOTE: {len(rr)} row(s) were scored under rules the scorers no longer apply (rescore them): "
                     + ", ".join(f"{k} ({', '.join(v)})" for k, v in rr.items()))
    if s.get("infra_errors"):
        infra = s.get("infra") or {}
        lines.append(f"- NOTE: {len(s['infra_errors'])} EIP(s) hit a scorer infrastructure error (rescore them). They count as not "
                     "solved, and their hidden tests and averages are left out: "
                     + ", ".join(f"{k} ({', '.join(infra[k])})" if infra.get(k) else k for k in s["infra_errors"]))
    return "\n".join(lines)
