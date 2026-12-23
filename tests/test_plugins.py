"""Check plugin registration, scoring and the round trip of synthetic report rows.

The fixture covers two EL tasks and an attempt that produced no result. Keep component totals
aligned with the release. Scores and failure labels are examples. Each row pins the headline
version that should reproduce its scores when workers return the fixture's component results.
"""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from inspect_ai.util import Store

import eip_bench.plugins.builtin as B
from eip_bench.config import all_tasks, task_tests
from eip_bench.plugins.protocol import INFRA, load_plugins, result, store_set
from eip_bench.reporting.headline import HEADLINE, ROW_PLUGINS, headline_v2, row_from_sample

ROWS = json.loads((Path(__file__).parent / "fixtures" / "report_rows.json").read_text())
SCORED = ("score", "score_conformance", "infra_components", "hive", "cl", "resource", "fullnode", "rpc",
          "attacks", "pair", "direct", "headline")


def test_registry_order_and_names():
    reg = load_plugins()
    assert list(reg)[:9] == ["direct", "hive", "cl", "resource", "fullnode", "rpc", "attacks",
                             "pair", "diff_size"]
    assert {"diff_fuzz", "perf_scale", "byzantine_security"} <= set(reg)
    assert set(ROW_PLUGINS) < set(reg) and all(callable(p.factory()) for p in reg.values())
    assert all(p.default for p in reg.values())


def test_result_shape():
    s = result(0.5, report="r", data={"a": 1}, passed=1, total=2, details={"v": "1"})
    assert s.value == 0.5 and s.explanation == "r" and s.metadata == {"data": {"a": 1}, "details": {"v": "1"}, "passed": 1, "total": 2}
    assert result(None).value == INFRA and result(1.0, infra_error="docker").value == INFRA


@pytest.mark.parametrize("row", ROWS, ids=[r["task"] for r in ROWS])
def test_headline_v2_reproduces_example_rows(row):
    assert row["headline"] == HEADLINE      # the version the row pins is the one computed here
    x = {k: v for k, v in row.items() if k not in ("score", "score_conformance", "infra_components", "headline")}
    headline_v2(x)
    assert x["headline"] == row["headline"]
    if row["build_ok"] is None:      # the attempt left no result: never scored, an infra error to rerun
        assert x["score"] is None and x["score_conformance"] is None and x["infra_components"]
        return
    assert (x["score"], x.get("score_conformance"), x.get("infra_components")) == \
           (row["score"], row.get("score_conformance"), row.get("infra_components"))


def _canned(row: dict) -> dict:
    return {"direct": row.get("direct_gated"), "hive": row.get("hive"), "cl": row.get("cl"),
            "resource": row.get("resource"), "attacks": row.get("attacks"), "pair": row.get("pair"),
            "fullnode": {"fullnode": row.get("fullnode"), "rpc": row.get("rpc")}}


@pytest.mark.parametrize("row", ROWS, ids=[r["task"] for r in ROWS])
def test_plugins_round_trip(row, tmp_path, monkeypatch):
    canned = _canned(row)
    calls = []

    async def fake_component(name, run, task, **kw):
        calls.append(name)
        return canned[name]
    monkeypatch.setattr(B, "run_component", fake_component)
    state = SimpleNamespace(store=Store(), metadata={"task": row["task"]})
    store_set(state, "run", str(tmp_path))
    if row["build_ok"] is None:      # the attempt left no result: the solver recorded its error
        store_set(state, "attempt_error", "agent sandbox: network create failed")
    store_set(state, "row", {"task": row["task"], "layers": row["layers"], "run": str(tmp_path)})
    scores = {}
    for name, p in load_plugins().items():
        s = asyncio.run(p.factory()(state, None))
        if s is not None:
            scores[name] = s
    rebuilt = row_from_sample(SimpleNamespace(store=dict(state.store.items()), scores=scores))
    if row["build_ok"] is None:
        assert rebuilt["score"] is None and rebuilt["score_conformance"] is None
        assert rebuilt.get("infra_components")
        assert calls == []
        return
    for k in SCORED:
        assert rebuilt.get(k) == row.get(k), k
    assert calls.count("direct") <= 1 and calls.count("fullnode") <= 1   # shared steps run once


def test_direct_result_rejects_a_hidden_fixture_count_mismatch(tmp_path, monkeypatch):
    """Planted or missing hidden fixtures change the scored count; it must be a HarnessError, not an inflated score
    (issue #15 item 2)."""
    from eip_bench.errors import HarnessError
    task = next(r["task"] for r in ROWS if "direct" in task_tests(r["task"]))
    n = task_tests(task)["direct"]

    async def fake_component(name, run, task, **kw):
        if name == "direct":
            return {"score": 1.0, "passed": n + 5, "total": n + 5, "failed": []}   # 5 planted all-pass fixtures
        return {}
    monkeypatch.setattr(B, "run_component", fake_component)
    state = SimpleNamespace(store=Store(), metadata={"task": task})
    store_set(state, "run", str(tmp_path))
    with pytest.raises(HarnessError, match="planted or missing hidden fixtures"):
        asyncio.run(B.direct_result(state))


def test_headline_v2_scores_an_empty_patch_0():
    """M1 (#318): what the stock client already passes is not the candidate's work. An empty patch scores 0 (its
    components keep what was measured) and passes 0 hidden tests in the summary. A scorer infra error still makes the row
    a rescore."""
    from eip_bench.reporting.headline import HEADLINE
    from eip_bench.reporting.summary import counts, summarize
    totals = {"s1-a": {"direct": 10, "hive": 5}}
    stock = {"task": "s1-a", "layers": ["el"], "direct": [6, 10],
             "hive": {"score": 0.0, "passed": 0, "total": 5, "skipped": "direct failed"}}
    measured = headline_v2(dict(stock))
    assert measured["score"] == 0.3 and HEADLINE == "v2"
    assert headline_v2({**stock, "empty_patch": False})["score"] == 0.3
    empty = headline_v2({**stock, "empty_patch": True})
    assert (empty["score"], empty["score_conformance"], empty["direct"]) == (0.0, 0.0, [6, 10])
    assert counts(empty, totals) == {"direct": (0, 10), "hive": (0, 5)}
    assert summarize([empty], totals)["tests_passed"] == 0 and summarize([measured], totals)["tests_passed"] == 6
    infra = headline_v2({**stock, "empty_patch": True, "hive": {"score": None, "error": "docker EOF"}})
    assert infra["score"] is None and infra["infra_components"] == ["hive"]


def test_every_row_records_the_headline_version_that_computed_it():
    """M12 (#333): a row says which headline version computed its score, also a row left without a score."""
    from eip_bench.reporting.headline import HEADLINE
    stock = {"task": "s1-a", "layers": ["el"], "direct": [6, 10],
             "hive": {"score": 0.0, "passed": 0, "total": 5, "skipped": "direct failed"}}
    assert HEADLINE == "v2"
    for row in (stock, {**stock, "empty_patch": True}, {**stock, "hive": {"score": None, "error": "docker EOF"}},
                {**stock, "direct_gated": {"score": None}}):
        assert headline_v2(dict(row))["headline"] == HEADLINE
    state = SimpleNamespace(store=Store(), metadata={"task": "access-list-cap"})
    store_set(state, "row", {"task": "access-list-cap", "layers": ["el"], "run": "/nonexistent"})
    assert row_from_sample(SimpleNamespace(store=dict(state.store.items()), scores={}))["headline"] == HEADLINE


@pytest.mark.parametrize("patches, empty", [
    ({"geth": "", "prysm": "\n"}, True),                     # every checkout's final diff is empty
    ({"geth": "", "prysm": "diff --git a/x b/x\n"}, False),
    (None, None), ({}, None),                                 # no checkout recorded: unknown, never 0 by rule
])
def test_row_records_whether_the_patch_is_empty(patches, empty, tmp_path):
    state = SimpleNamespace(store=Store(), metadata={"task": "access-list-cap"})
    store_set(state, "row", {"task": "access-list-cap", "layers": ["el"], "run": str(tmp_path)})
    if patches is not None:
        store_set(state, "patches", patches)
    row = row_from_sample(SimpleNamespace(store=dict(state.store.items()), scores={}))
    assert row.get("empty_patch") == empty


def test_record_attempt_keeps_the_final_diff_of_a_deleted_tree(tmp_path):
    """A run dir is scored from its final diffs after its client trees are deleted: its patches (diff_size, empty_patch)
    must come from the diffs too, or an empty geth tree next to a deleted prysm tree would look like an empty patch."""
    from eip_bench.runtime.benchmark import record_attempt
    (tmp_path / "result.json").write_text(json.dumps({"harness": "claude", "model": "m", "exit": 0, "wall_s": 1}))
    (tmp_path / "geth").mkdir()
    (tmp_path / "final.geth.diff").write_text("")
    (tmp_path / "final.prysm.diff").write_text("diff --git a/x b/x\n")    # its tree is gone
    state = SimpleNamespace(store=Store(), metadata={"task": "credential-rotation"}, output=SimpleNamespace(completion=""))
    record_attempt(state, tmp_path, "claude")
    assert dict(state.store.items())["eipbench:patches"] == {"geth": "", "prysm": "diff --git a/x b/x\n"}
    row = row_from_sample(SimpleNamespace(store=dict(state.store.items()), scores={}))
    assert row["empty_patch"] is False


def _log(*samples, ended=None):
    return SimpleNamespace(samples=list(samples), stats=SimpleNamespace(completed_at=ended))


def _sample(which, run, ended, clients=None, epoch=1, uuid=None, scores=None, events=(), error=None, **row):
    row = {"task": "access-list-cap", "layers": ["el"], "run": run, "direct": [1, 1], "which": which,
           **({"clients": clients} if clients else {}), **row}
    direct = SimpleNamespace(value=1.0, metadata={"data": {"direct": row["direct"]}}, explanation=None)   # scored
    return SimpleNamespace(id=row["task"], epoch=epoch, uuid=uuid or which, completed_at=ended,
                           store={"eipbench:row": row}, scores={"direct": direct} if scores is None else scores,
                           events=list(events), error=error)


def _span(i, name, t0, t1):
    """A scorer span of a sample's events, as Inspect writes it."""
    return [SimpleNamespace(event="span_begin", type="scorer", id=f"s{i}", name=name, timestamp=t0),
            SimpleNamespace(event="span_end", id=f"s{i}", timestamp=t1)]


def _utc(day, h, m=0):
    from datetime import datetime, timezone
    return datetime(2026, 12, day, h, m, tzinfo=timezone.utc)


def test_rows_from_logs_report_the_first_attempt_whatever_it_scored(monkeypatch, capsys):
    """H6 (#317): one row per task and client pair, whatever the order of the logs and samples: of one run's samples (a
    rescore, an epoch on the same attempt) the one scored last, of several runs the first attempt (its run dir's start
    time), even when a later attempt solved the task and was scored after it. Two samples of one run that ended at the
    same time raise."""
    import itertools

    import inspect_ai.log

    from eip_bench.reporting.headline import rows_from_logs
    old, new = "/w/runs/access-list-cap-claude-split1-1796000000", "/w/runs/access-list-cap-claude-split1-1796500000"
    logs = {"a": _log(_sample("a", old, "2026-12-01T10:00:00+00:00", direct=[0, 1])),
            "b": _log(_sample("b", old, None, direct=[0, 1]), ended="2026-12-02T10:00:00+00:00"),   # rescored later
            "c": _log(_sample("c1", new, "2026-12-03T12:00:00+00:00"),   # a later attempt that solved it, 2 epochs
                      _sample("c2", new, "2026-12-03T11:00:00+00:00", epoch=2)),
            "tie": _log(_sample("t", old, "2026-12-01T10:00:00+00:00"))}
    monkeypatch.setattr(inspect_ai.log, "read_eval_log", lambda p, **_: logs[p])

    def which(paths):
        return [(r["which"], r["attempts"]) for r in rows_from_logs(paths)]
    for order in itertools.permutations(["a", "b", "c"]):
        assert which(order) == [("b", 2)]
    assert which(["c"]) == [("c1", 1)]
    assert which(["a", "a"]) == [("a", 1)]                    # the same sample read twice
    err = capsys.readouterr().err
    assert "b sample access-list-cap epoch 1 replaces c sample access-list-cap epoch 1 (an earlier attempt)" in err
    assert "replaces c sample access-list-cap epoch 2 (the same run, scored later)" in err
    with pytest.raises(ValueError, match="cannot tell which of two samples"):
        rows_from_logs(["a", "tie"])


def test_rows_from_logs_a_later_attempt_replaces_only_an_agent_infra_failure(monkeypatch, capsys):
    """H6 (#317): an attempt that ended in an agent infra failure (its row's `agent_infra`, as the latest scoring of its
    run read it) or left no run dir does not count: the next attempt does. When no attempt counts, the last one is
    reported (it has no score)."""
    import inspect_ai.log

    from eip_bench.reporting.headline import attempt_valid, rows_from_logs
    t0, t1, t2 = (f"/w/runs/access-list-cap-claude-split1-17960{i}0000" for i in range(3))
    logs = {"lost": _log(_sample("lost", None, "2026-12-01T09:00:00+00:00")),   # its infra retries ran out: no run dir
            "infra": _log(_sample("infra", t0, "2026-12-01T10:00:00+00:00", agent_infra="Connection error.")),
            "ok": _log(_sample("ok", t1, "2026-12-01T11:00:00+00:00", direct=[0, 1])),
            "later": _log(_sample("later", t2, "2026-12-01T12:00:00+00:00")),
            # a rescore of the "ok" run that reads its end as an agent infra failure
            "ok-rescored": _log(_sample("ok2", t1, "2026-12-02T11:00:00+00:00", agent_infra="429 ")),
            "later-rescored": _log(_sample("later2", t2, "2026-12-02T12:00:00+00:00", agent_infra="429 "))}
    monkeypatch.setattr(inspect_ai.log, "read_eval_log", lambda p, **_: logs[p])

    def which(*paths):
        return [(r["which"], r["attempts"]) for r in rows_from_logs(paths)]
    assert which("later", "ok", "infra", "lost") == [("ok", 4)]
    assert which("later", "infra", "lost") == [("later", 3)]
    assert which("later", "ok", "ok-rescored") == [("later", 2)]
    assert which("infra", "lost") == [("infra", 2)]                       # none counts: the last attempt
    assert which("ok-rescored", "later-rescored", "lost") == [("later2", 3)]
    assert which("lost") == [("lost", 1)]
    err = capsys.readouterr().err
    for x, why in (("infra", "that attempt ended in an agent infra failure: Connection error."),
                   ("lost", "that sample left no run dir"), ("later", "an earlier attempt")):
        assert f"ok sample access-list-cap epoch 1 replaces {x} sample access-list-cap epoch 1 ({why})" in err
    assert ("infra sample access-list-cap epoch 1 replaces lost sample access-list-cap epoch 1 (no attempt is valid, "
            "the last one)") in err
    assert not attempt_valid({"run": t0, "agent_infra": "x"}) and not attempt_valid({"run": None})
    assert attempt_valid({"run": t0, "score": 0.0, "direct": [0, 10]})


def test_rows_from_logs_one_pair_for_an_el_only_task_under_two_cl_clients(monkeypatch):
    """L2 (#329): the rows of an EL-only task and EL client under two CL clients are attempts of one task and client
    pair: the first valid one is reported, under the default CL client. A CL task has one pair per CL client."""
    import inspect_ai.log

    from eip_bench.reporting.headline import rows_from_logs
    from eip_bench.reporting.summary import row_key
    el, cl = "/w/runs/access-list-cap-claude", "/w/runs/attester-seed-lookback-claude"
    geth_lh, reth_lh, reth = {"el": "geth", "cl": "lighthouse"}, {"el": "reth", "cl": "lighthouse"}, {"el": "reth", "cl": "prysm"}
    cl_task = {"task": "attester-seed-lookback", "layers": ["cl"]}
    logs = {"lh": _log(_sample("reth-lh", f"{el}-reth-split1-1796000000", "2026-12-02T10:00:00+00:00", reth_lh),
                       _sample("geth-lh", f"{el}-split1-1796000000", "2026-12-02T10:00:00+00:00", geth_lh),
                       _sample("cl-lh", f"{cl}-geth-lighthouse-split1-1796000000", "2026-12-02T10:00:00+00:00", geth_lh,
                               **cl_task)),
            "prysm": _log(_sample("reth-prysm", f"{el}-reth-split1-1796100000", "2026-12-01T10:00:00+00:00", reth),
                          _sample("geth-prysm", f"{el}-split1-1796100000", "2026-12-01T10:00:00+00:00"),
                          _sample("cl-prysm", f"{cl}-split1-1796100000", "2026-12-01T10:00:00+00:00", **cl_task))}
    monkeypatch.setattr(inspect_ai.log, "read_eval_log", lambda p, **_: logs[p])
    for paths in (["lh", "prysm"], ["prysm", "lh"]):
        got = {row_key(r): (r["which"], r["attempts"], r.get("clients")) for r in rows_from_logs(paths)}
        assert got == {"access-list-cap": ("geth-lh", 2, None),
                       "access-list-cap (reth + prysm)": ("reth-lh", 2, reth),
                       "attester-seed-lookback": ("cl-prysm", 1, None),
                       "attester-seed-lookback (geth + lighthouse)": ("cl-lh", 1, geth_lh)}


def test_row_carries_when_its_scoring_ended(tmp_path):
    """L1 (#328): the published rows' `created` (when the eval was created) is earlier than the attempt start in 8,106
    rows, so it dates no scoring. A row's `scored_at` is the end of its last scorer span, a rescore's included (a
    rescore never updates the sample's completed_at), else the sample's completed_at, in UTC."""
    row = {"task": "access-list-cap", "layers": ["el"], "run": str(tmp_path)}
    s = SimpleNamespace(store={"eipbench:row": row}, scores={}, completed_at="2026-12-15T11:05:00+01:00",
                        events=[*_span(1, "direct", _utc(15, 9), _utc(15, 9, 30)), *_span(2, "hive", _utc(15, 9, 30), _utc(15, 10))])
    r = row_from_sample(s)
    assert r["scored_at"] == "2026-12-15T10:00:00+00:00" and r["scorer_s"] == {"direct": 1800.0, "hive": 1800.0}
    s.events += _span(3, "direct", _utc(16, 12), _utc(16, 13, 15))             # a rescore the next day
    assert row_from_sample(s)["scored_at"] == "2026-12-16T13:15:00+00:00"
    s.events = []                                                              # no spans: when the sample completed
    assert row_from_sample(s)["scored_at"] == "2026-12-15T10:05:00+00:00"
    s.completed_at = None
    assert row_from_sample(s)["scored_at"] is None


def test_reports_leave_out_samples_that_no_component_scored(monkeypatch, capsys):
    """L1 (#328): 223 rows of the results backup are pending (never scored). A sample whose attempt finished but that no
    score component scored (a pass that ran none, such as `rescore --plugins diff_size` without --append) is pending:
    no report row, so never an EIP not solved in the summary. A sample whose scoring failed (an Inspect sample error)
    stays in, as an infra row."""
    import inspect_ai.log

    from eip_bench.reporting.headline import pending, rows_from_logs
    run = "/w/runs/access-list-cap-claude-split1-1796000000"
    size = SimpleNamespace(value=3, metadata={"data": {"lines": 3}}, explanation="3 changed lines")
    logs = {"scored": _log(_sample("scored", run, "2026-12-01T10:00:00+00:00")),
            "pending": _log(_sample("pending", run, "2026-12-02T10:00:00+00:00", scores={"diff_size": size})),
            "died": _log(_sample("died", run, "2026-12-03T10:00:00+00:00", scores={}, error=SimpleNamespace(message="x"))),
            "later": _log(_sample("later", run[:-10] + "1796500000", "2026-12-04T10:00:00+00:00"))}
    monkeypatch.setattr(inspect_ai.log, "read_eval_log", lambda p, **_: logs[p])
    assert [pending(x.samples[0]) for x in logs.values()] == [False, True, False, False]
    assert [r["which"] for r in rows_from_logs(["scored", "pending"])] == ["scored"]
    assert "pending sample access-list-cap epoch 1 was never scored (no score component ran): left out" in capsys.readouterr().err
    assert rows_from_logs(["pending"]) == []
    assert [r["which"] for r in rows_from_logs(["scored", "died"])] == ["died"]   # scored later: an infra row
    # H6 (#317): the first valid attempt counts, never a later one in its place: until it is scored, its pair has no row
    assert rows_from_logs(["pending", "later"]) == [] and [r["which"] for r in rows_from_logs(["scored", "later"])] == ["scored"]
    assert "pending sample access-list-cap epoch 1 was never scored (no score component ran): its task and client pair is left out" in capsys.readouterr().err


def test_a_rescore_of_the_same_sample_is_reported_whatever_the_order_of_the_logs(monkeypatch):
    """A rescore written to another log keeps the sample's uuid and completed_at and replaces or adds its scorer spans:
    the pass scored later is reported, whichever log is read first. One log read twice counts once."""
    import inspect_ai.log

    from eip_bench.reporting.headline import rows_from_logs
    run = "/w/runs/access-list-cap-claude-split1-1796000000"
    first = _sample("first", run, "2026-12-01T10:00:00+00:00", uuid="u1", events=_span(1, "direct", _utc(1, 9), _utc(1, 10)))
    again = _sample("again", run, "2026-12-01T10:00:00+00:00", uuid="u1", events=_span(1, "direct", _utc(2, 9), _utc(2, 10)))
    logs = {"orig": _log(first), "rescored": _log(again)}
    monkeypatch.setattr(inspect_ai.log, "read_eval_log", lambda p, **_: logs[p])
    for order in (["orig", "rescored"], ["rescored", "orig"]):
        assert [r["which"] for r in rows_from_logs(order)] == ["again"]
    assert [r["which"] for r in rows_from_logs(["orig", "orig"])] == ["first"]


def test_a_report_counts_only_scored_rows(monkeypatch, tmp_path, capsys):
    """`eip_bench report` from logs and from report JSON: a pending row is in neither the JSON rows nor the summary."""
    import inspect_ai.log

    from eip_bench.reporting.report import write
    done = _sample("done", "/w/runs/access-list-cap-claude-split1-1796000000", "2026-12-01T10:00:00+00:00")
    other = "activation-queue-cap"
    waiting = _sample("waiting", f"/w/runs/{other}-claude-split1-1796000000", "2026-12-01T11:00:00+00:00", task=other,
                      scores={})
    head = SimpleNamespace(eval=SimpleNamespace(task_args={"agent_model": "m", "harness": "claude"},
                                                created="2026-12-01T09:00:00+00:00"))
    monkeypatch.setattr(inspect_ai.log, "read_eval_log", lambda p, header_only=False, **_: head if header_only else _log(done, waiting))
    md = write([tmp_path / "run.eval"], tmp_path / "out", name="r").read_text()
    rows = json.loads((tmp_path / "out" / "r.json").read_text())
    assert [r["task"] for r in rows] == ["access-list-cap"] and "(every hidden test passes): 0/1 = " in md and other not in md
    assert rows[0]["scored_at"] == "2026-12-01T10:00:00+00:00" and rows[0]["created"] == "2026-12-01T09:00:00+00:00"
    (tmp_path / "rows.json").write_text(json.dumps([*rows, {"task": other, "run": "/w/runs/x", "model": "m"}]))
    md2 = write([tmp_path / "rows.json"], tmp_path / "out", name="r2").read_text()
    assert [r["task"] for r in json.loads((tmp_path / "out" / "r2.json").read_text())] == ["access-list-cap"]
    assert "(every hidden test passes): 0/1 = " in md2 and f"[report] {other}: a row of" in capsys.readouterr().err


def test_hive_runs_whatever_direct_scored_and_the_row_says_whether_direct_was_perfect(tmp_path, monkeypatch):
    """H5 (#316): one failed direct fixture no longer zeroes Hive. The Hive worker gets no direct verdict, and the row
    records whether every direct fixture passed (`direct_perfect`, reporting only)."""
    task = next(r["task"] for r in ROWS if {"direct", "hive"} <= set(task_tests(r["task"])))
    n = task_tests(task)["direct"]
    calls = []

    def run(direct_passed):
        state = SimpleNamespace(store=Store(), metadata={"task": task})

        async def fake_component(name, run, task, **kw):
            assert kw.pop("state") is state                 # its images go to the sample's scoring pass
            calls.append((name, kw))
            if name == "direct":
                return {"score": round(direct_passed / n, 3), "passed": direct_passed, "total": n, "failed": []}
            return {"score": 1.0, "passed": 3, "total": 3}
        monkeypatch.setattr(B, "run_component", fake_component)
        store_set(state, "run", str(tmp_path))
        return asyncio.run(load_plugins()["hive"].factory()(state, None))
    s = run(n - 1)
    assert s.value == 1.0 and ("hive", {}) in calls          # no direct verdict
    assert s.metadata["data"] == {"hive": {"score": 1.0, "passed": 3, "total": 3}, "direct_perfect": False}
    assert run(n).metadata["data"]["direct_perfect"] is True


def test_headline_v2_rpc_only_el_task():
    """An EL task whose tests.json has only full-node / RPC cases (no direct, no Hive): the headline is the mean of
    those components, not halved by a Hive 0 (the row carries hive skipped "not a component")."""
    from eip_bench.reporting.headline import NOT_A_COMPONENT
    row = {"task": "x", "layers": ["el"], "direct": [None, None],
           "hive": {"score": None, "skipped": NOT_A_COMPONENT}, "rpc": {"score": 1.0}}
    assert headline_v2(row)["score"] == 1.0
    row["rpc"] = {"score": 0.25}
    assert headline_v2(row)["score"] == 0.25
    row["hive"] = {"score": None, "skipped": "not scored"}     # an EL task with Hive that was not scored: counts 0
    assert headline_v2(row)["score"] == 0.125


def test_unselected_direct_does_not_stop_cl_and_pair(tmp_path, monkeypatch):
    """A `--plugins cl,pair` replay of a cross task whose run dir has no hidden fixtures: direct's missing fixtures
    (an infra error of an UNSELECTED plugin) must not stop cl / pair (requests-X1.md #6: they were skipped silently);
    with direct selected, direct itself reports the infra error (the row is infra) and pair is not run."""
    from eip_bench.plugins import protocol as P
    task = next(t for t in all_tasks() if {"direct", "pair"} <= set(task_tests(t)))

    async def fake_component(name, run, task, **kw):
        if name == "direct":
            return {"score": None, "error": "no hidden fixtures"}
        return {"score": 1.0, "passed": 1, "total": 1, "failed": []}
    monkeypatch.setattr(B, "run_component", fake_component)
    reg = load_plugins()

    def run(names):
        P.set_active_plugins(names)
        state = SimpleNamespace(store=Store(), metadata={"task": task})
        store_set(state, "run", str(tmp_path))
        return asyncio.run(reg["pair"].factory()(state, None))
    try:
        s = run(["cl", "pair"])
        assert s.value == 1.0 and "infra_error" not in s.metadata
        assert run(["direct", "pair"]) is None
        P.set_active_plugins(["direct", "pair"])
        state = SimpleNamespace(store=Store(), metadata={"task": task})
        store_set(state, "run", str(tmp_path))
        d = asyncio.run(reg["direct"].factory()(state, None))
        assert d.value == INFRA and d.metadata["infra_error"]
    finally:
        P.set_active_plugins(None)


def test_single_component_runs_directly_and_attempt_error_is_infra(tmp_path, monkeypatch):
    """Any plugin (e.g. `--plugins pair`) runs directly without a gate; an attempt_error surfaces as INFRA."""
    from eip_bench.plugins import protocol as P
    task = next(t for t in all_tasks() if "pair" in task_tests(t))

    async def fake_component(name, run, task, **kw):
        return {"score": 1.0, "passed": 1, "total": 1, "failed": []}
    monkeypatch.setattr(B, "run_component", fake_component)
    P.set_active_plugins(["pair"])
    try:
        state = SimpleNamespace(store=Store(), metadata={"task": task})
        store_set(state, "run", str(tmp_path))
        s = asyncio.run(load_plugins()["pair"].factory()(state, None))
        assert s.value == 1.0 and "infra_error" not in s.metadata

        state_err = SimpleNamespace(store=Store(), metadata={"task": task})
        store_set(state_err, "run", str(tmp_path))
        store_set(state_err, "attempt_error", "sandbox container died")
        s_err = asyncio.run(load_plugins()["pair"].factory()(state_err, None))
        assert s_err.value == INFRA and "agent attempt failed" in s_err.metadata["infra_error"]
    finally:
        P.set_active_plugins(None)


def test_worker_candidate_error_scores_zero_not_infra(tmp_path, monkeypatch):
    """CandidateError (bad patch / compile failure) produces a 0-score result with tests.json denominators, never infra."""
    import sys

    from eip_bench.devnet.image_build import CandidateBuildError
    from eip_bench.errors import CandidateError, HarnessError
    from eip_bench.plugins import components as C
    from eip_bench.plugins import worker
    from eip_bench.runtime import preflight as pf

    monkeypatch.setattr(pf, "pin_go", lambda: None)
    monkeypatch.setattr(pf, "pin_docker_host", lambda: None)
    task = "access-list-cap"
    fixed = task_tests(task)

    def run_worker(name, exc, kw=None):
        out = tmp_path / f"{name}-{type(exc).__name__}.json"
        monkeypatch.setattr(C, name, lambda *a, **k: (_ for _ in ()).throw(exc))
        argv = ["worker", name, str(tmp_path), task, str(out)]
        if kw is not None:
            argv.append(json.dumps(kw))
        monkeypatch.setattr(sys, "argv", argv)
        worker.main()
        return json.loads(out.read_text())

    d = run_worker("direct", CandidateBuildError("core/vm/x.go:1: undefined: Foo"))
    assert d["score"] == 0.0 and d["passed"] == 0 and d["total"] == fixed["direct"]
    assert not d.get("infra_error") and "undefined: Foo" in d["build_error"]

    h = run_worker("hive", CandidateError("patch does not apply"))
    assert h["score"] == 0.0 and h["passed"] == 0 and h["total"] == fixed["hive"]
    assert not h.get("infra_error") and "patch does not apply" in h["build_error"]

    fn = run_worker("fullnode", CandidateBuildError("build failed"))
    assert fn["fullnode"]["score"] == 0.0 and fn["fullnode"]["n"] == fixed["fullnode"] and fn["fullnode"]["passed"] == 0
    assert fn["rpc"]["score"] == 0.0 and fn["rpc"]["n"] == fixed["rpc"] and fn["rpc"]["passed"] == 0

    rs = run_worker("resource", CandidateBuildError("build failed"))
    assert rs["score"] == 0.0 and rs["n"] == fixed["resource"] and rs["passed"] == 0 and not rs.get("infra_error")

    inf = run_worker("direct", HarnessError("docker daemon EOF"))
    assert inf["score"] is None and inf["infra_error"] is True and "docker daemon EOF" in inf["error"]


def test_score_slot_caps_concurrency(monkeypatch, tmp_path):
    from eip_bench import config as cfg
    from eip_bench.plugins import protocol as P
    monkeypatch.setattr(P, "WORK", tmp_path)
    monkeypatch.setattr(cfg, "WORK", tmp_path)
    monkeypatch.setenv("EIPBENCH_SCORE_SLOTS", "2")
    real_sleep = asyncio.sleep
    monkeypatch.setattr(P.asyncio, "sleep", lambda s: real_sleep(min(s, 0.02)))
    active, peak, done = [0], [0], []

    async def work(i):
        async with P.score_slot():
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            await real_sleep(0.2)
            active[0] -= 1
        done.append(i)

    async def main():
        await asyncio.gather(*(work(i) for i in range(5)))

    asyncio.run(main())
    assert peak[0] == 2 and sorted(done) == list(range(5))
    assert sorted(p.name for p in (tmp_path / "locks").iterdir()) == ["score-slot-0.lock", "score-slot-1.lock"]


def test_rescore_runs_the_logs_own_plugins_and_rejects_unknown_ones(tmp_path, monkeypatch):
    import inspect_ai
    import inspect_ai.log as ilog

    import eip_bench.__main__ as cli
    from eip_bench.runtime import preflight as pf

    seen = {}
    fake_log = SimpleNamespace(eval=SimpleNamespace(metadata={"plugins": ["direct", "hive"]}), samples=[])
    monkeypatch.setattr(pf, "pin_go", lambda: None)
    monkeypatch.setattr(pf, "pin_docker_host", lambda: None)
    monkeypatch.setattr(cli, "WORK", tmp_path)
    monkeypatch.setattr(ilog, "read_eval_log", lambda p: fake_log)
    monkeypatch.setattr(ilog, "write_eval_log", lambda log, p: seen.setdefault("wrote", p))

    def fake_score(log, scorers, action):
        seen["scorers"] = len(scorers)
        return log
    monkeypatch.setattr(inspect_ai, "score", fake_score)
    cli._rescore([str(tmp_path / "run.eval")])
    assert seen["scorers"] == 3 and seen["wrote"] == str(tmp_path / "run.eval")   # + provenance (every pass)
    fake_log.eval.metadata["plugins"] = ["nope", "direct"]
    with pytest.raises(ValueError, match="unknown plugins"):
        cli._rescore([str(tmp_path / "run.eval")])


@pytest.mark.parametrize("recorded, ran, requested", [
    ({"effort": "max"}, "max", "max"),
    ({"effort": "high", "effort_requested": "medium"}, "high", "medium"),       # pi maps a missing medium up (DeepSeek)
    ({"effort": "default", "effort_requested": "medium"}, "default", "medium"),  # no flag passed (claude-haiku-4-5)
    ({}, None, None),                                                            # an older run records none
])
def test_row_carries_the_effort_that_ran_and_the_one_requested(recorded, ran, requested, tmp_path):
    from eip_bench.runtime.benchmark import record_attempt
    res = {"harness": "pi", "model": "deepseek-v4.1-flash", "exit": 0, "wall_s": 1, **recorded}
    (tmp_path / "result.json").write_text(json.dumps(res))
    state = SimpleNamespace(store=Store(), metadata={"task": "access-list-cap"}, output=SimpleNamespace(completion=""))
    record_attempt(state, tmp_path, "pi")
    row = row_from_sample(SimpleNamespace(store=dict(state.store.items()), scores={}))
    assert (row.get("effort"), row.get("effort_requested")) == (ran, requested)
    assert ("effort" in row) == ("effort_requested" in row) == bool(ran)


def test_worker_infra_error_keeps_head_and_tail():
    """2026-12-03: a CL driver's import crash was cut to its first 500 chars (the traceback's first frames), so every row
    showed 'Traceback ... File' and never the ModuleNotFoundError at the end."""
    from eip_bench.plugins.worker import clip
    msg = ("CL perf_scale driver (rc=1) missing results for ['perf_race_spectest_vectors']: Traceback (most recent call "
           "last):\n" + '  File "/x/y.py", line 1, in <module>\n' * 40 + "ModuleNotFoundError: No module named 'inspect_ai'")
    c = clip(msg)
    assert len(c) == 500 and c.startswith("CL perf_scale driver (rc=1)") and c.endswith("No module named 'inspect_ai'")
    assert clip("short error") == "short error"


def test_score_slot_count_file_overrides_env(monkeypatch, tmp_path):
    """<WORK>/score-slots tunes a host's cap without restarting its workers (2026-12-06); bad contents fall back to
    EIPBENCH_SCORE_SLOTS, and the file's cap holds for concurrent acquisitions."""
    from eip_bench import config as cfg
    from eip_bench.plugins import protocol as P
    monkeypatch.setattr(P, "WORK", tmp_path)
    monkeypatch.setattr(cfg, "WORK", tmp_path)
    monkeypatch.setenv("EIPBENCH_SCORE_SLOTS", "5")
    assert P.score_slot_count() == 5
    (tmp_path / "score-slots").write_text("1\n")
    assert P.score_slot_count() == 1
    (tmp_path / "score-slots").write_text("lots")
    assert P.score_slot_count() == 5
    (tmp_path / "score-slots").write_text("1")
    real_sleep = asyncio.sleep
    monkeypatch.setattr(P.asyncio, "sleep", lambda s: real_sleep(min(s, 0.02)))
    active, peak = [0], [0]

    async def work():
        async with P.score_slot(weight=2):          # weight is capped at the file's 1 slot
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            await real_sleep(0.05)
            active[0] -= 1

    async def main():
        await asyncio.gather(*(work() for _ in range(4)))

    asyncio.run(main())
    assert peak[0] == 1


def test_waiting_multi_slot_acquirer_is_not_starved_by_single_slot_stream(monkeypatch, tmp_path):
    """studio2 2026-12-07: Large devnet components (weight 2) waited up to 8 h while a stream of single-slot Medium
    components took every slot the moment it freed. A waiting multi-slot acquirer now holds a shared lock on
    score-heavy-wait.lock, single-slot acquirers keep to the top slots meanwhile, and the freed slots below pool up."""
    import fcntl

    from eip_bench import config as cfg
    from eip_bench.plugins import protocol as P
    monkeypatch.setattr(P, "WORK", tmp_path)
    monkeypatch.setattr(cfg, "WORK", tmp_path)
    (tmp_path / "score-slots").write_text("3")
    real_sleep = asyncio.sleep
    monkeypatch.setattr(P.asyncio, "sleep", lambda s: real_sleep(min(s, 0.005)))
    assert [P.single_slot_floor(n) for n in (1, 2, 3, 6, 8, 12, 20)] == [1, 2, 2, 4, 6, 8, 14]
    locks = tmp_path / "locks"
    assert not P.multi_slot_waiting(locks)                     # no lock file yet: nobody ever waited
    rounds, used, peak, got = 60, [0], [0], {}

    async def single(i):
        for _ in range(rounds):
            async with P.score_slot():
                used[0] += 1
                peak[0] = max(peak[0], used[0])
                await real_sleep(0.004)
                used[0] -= 1
            got.setdefault("singles_done", 0)
            got["singles_done"] += 1

    async def heavy():
        await real_sleep(0.03)                                 # the stream already holds every slot
        async with P.score_slot(weight=2):
            used[0] += 2
            peak[0] = max(peak[0], used[0])
            got["heavy_at"] = got.get("singles_done", 0)
            got["signal_dropped"] = not P.multi_slot_waiting(locks)
            await real_sleep(0.01)
            used[0] -= 2

    async def main():
        await asyncio.gather(*(single(i) for i in range(4)), heavy())

    asyncio.run(main())
    assert peak[0] <= 3                                         # the cap still holds
    assert got["heavy_at"] < 4 * rounds // 2                    # served while the stream was still running
    assert got["signal_dropped"]                                # the waiter stops signalling once it holds its slots
    assert not P.multi_slot_waiting(locks)

    # a waiter in another process (here: a shared lock held by the test) keeps single-slot acquirers off slots 0-1
    sig = open(locks / P.MULTI_SLOT_WAIT, "a")
    fcntl.flock(sig, fcntl.LOCK_SH | fcntl.LOCK_NB)
    taken = []

    async def probe():
        async with P.score_slot():
            taken.extend(k for k in range(3) if _slot_locked(locks / f"score-slot-{k}.lock"))

    asyncio.run(probe())
    sig.close()
    assert taken == [2]


def _slot_locked(path) -> bool:
    import fcntl
    with open(path, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
    return False
