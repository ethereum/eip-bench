"""The model comparison (eip_bench.reporting.compare, `python -m eip_bench compare`): models are ranked per bucket, layer,
client pair and effort, only on the tasks every model of the cell has a scored row for (M2, #319), client pairs are never
pooled and their effect is reported apart (M4, #321), and a model run at another effort than the one asked for is shown
under the effort it ran at (H1, #312). Infra rows and headline versions follow summary.summarize."""
import json
from types import SimpleNamespace

import pytest

from eip_bench.reporting.compare import compare, load_rows, render

TOTALS = {t: {"direct": 1} for t in ("t1", "t2", "t3", "t4")}


def row(model, task, score, pair=None, effort="medium", asked=None, **extra):
    """A scored small EL row (direct passed when the score is 1), on geth + Prysm unless `pair` is given."""
    return {"model": model, "task": task, "bucket": "small", "layers": ["el"], "effort": effort,
            "effort_requested": asked or effort, "direct": [int(score == 1), 1], "score": score, "headline": "v2",
            **({"clients": {"el": pair[0], "cl": pair[1]}} if pair else {}), **extra}


def infra(model, task, **extra):
    """A row whose direct fixtures hit a harness failure ([None, n]): no score, a rescore."""
    return {**row(model, task, None, **extra), "direct": [None, 1]}


def m2_rows():
    """A scores 1.0 on t1, t2 and 0.2 on the hard t3, t4. B only has t1, t2 (0.9 each), so its mean over the rows it has
    (0.9) beats A's (0.6). C has t4 as an infra row."""
    return [row("A", "t1", 1.0), row("A", "t2", 1.0), row("A", "t3", 0.2), row("A", "t4", 0.2),
            row("B", "t1", 0.9), row("B", "t2", 0.9),
            row("C", "t1", 1.0), row("C", "t2", 0.5), row("C", "t3", 1.0), infra("C", "t4")]


def test_an_el_only_task_is_one_client_pair_under_any_cl_client():
    """L2 (#329): an EL-only task uses no CL client, so its rows under two CL clients are rows of one pair, named with
    the default CL client (summary.cell_clients, as summary.row_key reads them): a comparison takes one of them."""
    from eip_bench.reporting.compare import pair
    assert pair(row("A", "t1", 1.0, ("reth", "lighthouse"))) == ("reth", "prysm")
    assert pair(row("A", "t1", 1.0, ("geth", "lighthouse"))) == ("geth", "prysm")
    assert pair({**row("A", "t1", 1.0, ("geth", "lighthouse")), "layers": ["cl"]}) == ("geth", "lighthouse")
    with pytest.raises(ValueError, match="two rows of A on t1 .reth . prysm. at effort medium"):
        compare([row("A", "t1", 1.0, ("reth", "prysm")), row("A", "t1", 0.5, ("reth", "lighthouse"))], TOTALS)


def test_models_are_ranked_on_their_common_tasks_only():
    """M2 (#319): the ranking uses only the tasks every model of the cell has a scored row for, and the cell says which
    tasks were left out for whom (no row, or an infra row with its components)."""
    c = compare(m2_rows(), TOTALS)
    [cell] = c["cells"]
    assert (cell["bucket"], cell["layer"], cell["clients"], cell["effort"]) == ("small", "el", {"el": "geth", "cl": "prysm"},
                                                                                "medium")
    assert (cell["tasks"], cell["common"], cell["coverage"], cell["ranked"]) == (["t1", "t2", "t3", "t4"], ["t1", "t2"], 0.5,
                                                                                 True)
    ranks = [(m["rank"], m["model"], m["score"], m["solved"], m["tests_passed"], m["tests_total"]) for m in cell["models"]]
    assert ranks == [(1, "A", 1.0, 2, 2, 2), (2, "B", 0.9, 0, 0, 2), (3, "C", 0.75, 1, 1, 2)]
    by = {m["model"]: m for m in cell["models"]}
    assert by["A"]["scored"] == ["t1", "t2", "t3", "t4"] and by["B"]["scored"] == ["t1", "t2"]
    assert by["C"]["scored"] == ["t1", "t2", "t3"] and by["C"]["infra"] == {"t4": ["direct"]}
    assert cell["left_out"] == {"t3": {"no_row": ["B"], "infra": []}, "t4": {"no_row": ["B"], "infra": ["C"]}}
    md = render(c)
    assert "## small / el / geth + prysm / effort medium" in md
    assert "Ranked on the 2 tasks every model here has a scored row for, of the 4 tasks with a row in this cell." in md
    assert "| 1 | A | 1.000 | 2/2 | 2/2 (100.0%) | 4 | 0 |" in md and "| 3 | C | 0.750 | 1/2 | 1/2 (50.0%) | 3 | 1 |" in md
    assert "t3 (B), t4 (B, C infra: direct)" in md


def test_a_cell_below_the_coverage_share_is_not_ranked():
    """A cell whose common set holds less than `min_coverage` of its tasks gets its coverage and no score, and a
    cell with no task in common is never ranked, whatever the share."""
    cell = compare(m2_rows(), TOTALS, min_coverage=0.6)["cells"][0]
    assert not cell["ranked"] and cell["common"] == ["t1", "t2"]
    assert [(m["model"], len(m["scored"])) for m in cell["models"]] == [("A", 4), ("C", 3), ("B", 2)]
    assert not any("score" in m or "rank" in m for m in cell["models"])
    md = render(compare(m2_rows(), TOTALS, min_coverage=0.6))
    assert "Not ranked: 2 tasks in common, of the 4 tasks with a row in this cell (50%, below the minimum share)." in md
    assert "| A | 4 | 0 |" in md and "| rank |" not in md
    disjoint = [row("A", "t1", 1.0), row("B", "t2", 1.0)]
    cell = compare(disjoint, TOTALS, min_coverage=0)["cells"][0]
    assert not cell["ranked"] and cell["common"] == []
    assert "Not ranked: no task in common, of the 2 tasks with a row in this cell." in render(compare(disjoint, TOTALS))
    with pytest.raises(ValueError, match="min_coverage 1.5"):
        compare(disjoint, TOTALS, min_coverage=1.5)


def test_ties_share_a_rank():
    c = compare([row("A", "t1", 1.0), row("B", "t1", 1.0), row("C", "t1", 0.5)], TOTALS)
    assert [(m["rank"], m["model"]) for m in c["cells"][0]["models"]] == [(1, "A"), (1, "B"), (3, "C")]


def test_effort_is_part_of_the_cell_and_the_effort_asked_for_is_shown():
    """H1 (#312): the cell's effort is the one the agent ran at. A model whose harness ran high when medium was asked
    (runtime.effort.PI_INSTEAD) is on the high board, marked with what was asked, never dropped and never ranked against
    the medium rows."""
    rows = [row("A", "t1", 1.0), row("A", "t2", 0.5),
            row("D", "t1", 0.5, effort="high", asked="medium"), row("D", "t2", 0.5, effort="high", asked="medium"),
            row("E", "t1", 1.0, effort="high"), row("E", "t2", 1.0, effort="high", asked="medium")]
    c = compare(rows, TOTALS)
    assert [(x["effort"], [m["model"] for m in x["models"]]) for x in c["cells"]] == [("medium", ["A"]),
                                                                                       ("high", ["E", "D"])]
    high = c["cells"][1]["models"]
    assert [(m["model"], m["asked"], m["rows"]) for m in high] == [("E", {"medium": 1}, 2), ("D", {"medium": 2}, 2)]
    md = render(c)
    assert "## small / el / geth + prysm / effort high" in md
    assert "| 2 | D (asked medium) | 0.500 |" in md and "| 1 | E (asked medium for 1 of 2 rows) | 1.000 |" in md
    nothing = {k: v for k, v in row("F", "t1", 1.0).items() if k not in ("effort", "effort_requested")}
    assert compare([nothing], TOTALS)["cells"][0]["effort"] is None
    assert "## small / el / geth + prysm / effort not recorded" in render(compare([nothing], TOTALS))


def pair_rows():
    """A and B on geth + Prysm and on Reth + Prysm, D at high on both, A at high on Reth only (no geth + Prysm row at
    high to compare it with), an infra row of B on Reth, and B's t2 on Reth without a geth + Prysm row."""
    reth = ("reth", "prysm")
    return [row("A", "t1", 1.0), row("A", "t2", 1.0), row("A", "t1", 0.8, reth), row("A", "t2", 0.4, reth),
            row("B", "t1", 0.9), row("B", "t1", 1.0, reth), row("B", "t2", 0.5, reth), infra("B", "t3", pair=reth),
            row("B", "t3", 1.0),
            row("D", "t1", 1.0, effort="high"), row("D", "t1", 0.5, reth, effort="high"),
            row("A", "t3", 0.1, reth, effort="high")]


def test_client_pairs_are_never_pooled_and_the_client_effect_is_reported_apart():
    """M4 (#321): every client pair has its own cells, and the client effect is the score on another pair minus the
    score on geth + Prysm of the same model, effort and task, averaged per bucket, layer and pair with n. Rows that are
    not scored (infra) and rows without a geth + Prysm counterpart at the same effort are left out of it."""
    c = compare(pair_rows(), TOTALS)
    cells = [(x["clients"]["el"], x["effort"], sorted(m["model"] for m in x["models"])) for x in c["cells"]]
    assert cells == [("geth", "medium", ["A", "B"]), ("geth", "high", ["D"]), ("reth", "medium", ["A", "B"]),
                     ("reth", "high", ["A", "D"])]
    assert c["client_effect"] == [{"bucket": "small", "layer": "el", "clients": {"el": "reth", "cl": "prysm"}, "n": 4,
                                   "models": 3, "mean": round((-0.2 - 0.6 + 0.1 - 0.5) / 4, 4)}]
    assert [(e["model"], e["effort"], e["n"], e["mean"]) for e in c["client_effect_by_model"]] == [
        ("A", "medium", 2, -0.4), ("B", "medium", 1, 0.1), ("D", "high", 1, -0.5)]
    md = render(c)
    assert "| small | el | reth + prysm | 4 | 3 | -0.300 |" in md
    assert "| small | el | reth + prysm | B | medium | 1 | +0.100 |" in md
    only_default = compare([row("A", "t1", 1.0)], TOTALS)
    assert only_default["client_effect"] == [] and "No model has a task scored on geth + prysm and on another" in \
        render(only_default)


def test_infra_rows_and_headline_versions_follow_the_summary():
    """Rows are judged as summary.summarize judges them: a row that records infra components, or misses a component of
    its task's fixed totals (summary.infra_components), is not a scored row. Rows of two headline versions are refused,
    a row without one counting as v1."""
    totals = {"t1": {"direct": 1, "hive": 2}, "t2": {"direct": 1}}
    no_hive = row("A", "t1", 1.0)                                          # its task has Hive tests, the row none
    told = {**row("B", "t1", 1.0, hive={"score": 1.0, "passed": 2, "total": 2}), "infra_components": ["hive"]}
    ok = row("C", "t1", 1.0, hive={"score": 1.0, "passed": 2, "total": 2})
    cell = compare([no_hive, told, ok, row("A", "t2", 1.0), row("B", "t2", 1.0), row("C", "t2", 1.0)], totals)["cells"][0]
    assert {m["model"]: m["infra"] for m in cell["models"]} == {"A": {"t1": ["hive"]}, "B": {"t1": ["hive"]}, "C": {}}
    assert cell["common"] == ["t2"] and cell["left_out"] == {"t1": {"no_row": [], "infra": ["A", "B"]}}
    for v1 in (row("A", "t1", 1.0, headline="v1"), {k: v for k, v in row("A", "t1", 1.0).items() if k != "headline"}):
        with pytest.raises(ValueError, match="headline versions v1, v2: a comparison takes rows of one version"):
            compare([v1, row("B", "t1", 1.0)], TOTALS)
    assert compare([row("A", "t1", 1.0)], TOTALS)["headline"] == "v2"


def test_test_sets_follow_the_summary():
    """C1 (#310), M6 (#323): models are compared only on one test set (summary.testset_version): rows of two versions,
    or of one version cut by two locks, count other hidden tests. A ranked row scored on other task inputs than its
    test set pins is listed, to rescore, and the board names its test set."""
    v1 = {"version": 1, "digest": "a" * 64, "match": True, "differs": [], "hidden_locked": True}
    rows = [row(m, t, 1.0, testset=v1) for m in "AB" for t in ("t1", "t2")]
    c = compare(rows, TOTALS)
    assert c["testset"] == {"version": 1, "digest": "a" * 64} and render(c).startswith("# Model comparison (headline v2, test set 1)")
    for other in ({**v1, "version": 2}, {**v1, "digest": "b" * 64}, None):
        b = row("B", "t1", 1.0, **({"testset": other} if other else {}))
        with pytest.raises(ValueError, match="rows of test sets 1 .*: a comparison takes rows of one test-set version"):
            compare([*rows[:3], b], TOTALS)
    off = row("B", "t2", 1.0, testset={**v1, "match": False, "differs": ["hidden data"]})
    c = compare([*rows[:3], off], TOTALS)
    assert {m["model"]: m["testset_mismatch"] for m in c["cells"][0]["models"]} == {"A": {}, "B": {"t2": ["hidden data"]}}
    assert "Ranked rows scored on other task inputs than their test set pins (rescore them): B t2 (hidden data)." in render(c)
    assert compare([row("A", "t1", 1.0)], TOTALS)["testset"] is None


def test_rows_a_comparison_refuses():
    with pytest.raises(ValueError, match="two rows of A on t1 .reth . prysm. at effort medium"):
        compare([row("A", "t1", 1.0, ("reth", "prysm")), row("A", "t1", 0.5, ("reth", "prysm"))], TOTALS)
    with pytest.raises(ValueError, match="records no model"):
        compare([row(None, "t1", 1.0)], TOTALS)
    with pytest.raises(ValueError, match="a task this checkout does not have"):
        compare([row("A", "gone", 1.0)], TOTALS)
    empty = compare([], TOTALS)
    assert (empty["headline"], empty["cells"], empty["client_effect"]) == (None, [], [])
    assert "0 rows of 0 models." in render(empty)


def _perfect(task, model, **extra):
    """A row of a real task that passes every hidden test of its tests.json."""
    from eip_bench.config import task_tests
    r = {"task": task, "model": model, "effort": "medium", "score": 1.0, "headline": "v2", **extra}
    for comp, n in task_tests(task).items():
        r[comp] = ([n, n] if comp == "direct" else {"score": 1.0, "passed": n, "total": n} if comp == "hive" else
                   {"score": 1.0, "n": n, "passed": n})
    return r


def test_cli_reads_report_json_and_score_json(tmp_path, capsys):
    """`python -m eip_bench compare` on a report JSON (a list of rows) and a results score.json (one row), against the
    checkout's tasks: rows that do not carry their bucket and layers get them from the checkout."""
    import eip_bench.__main__ as cli
    (tmp_path / "a.json").write_text(json.dumps([_perfect("access-list-cap", "A"), _perfect("absolute-refund-cap", "A")]))
    (tmp_path / "score.json").write_text(json.dumps(_perfect("access-list-cap", "B")))
    files = [str(tmp_path / "a.json"), str(tmp_path / "score.json")]
    cli._compare(files)
    md = capsys.readouterr().out
    assert md.startswith("# Model comparison (headline v2)") and "## small / el / geth + prysm / effort medium" in md
    assert "| 1 | A | 1.000 | 1/1 |" in md and "| 1 | B | 1.000 | 1/1 |" in md and "absolute-refund-cap (B)" in md
    cli._compare([*files, "--json", "--min-coverage", "0.6"])
    out = json.loads(capsys.readouterr().out)
    assert out["min_coverage"] == 0.6 and out["models"] == ["A", "B"] and not out["cells"][0]["ranked"]
    (tmp_path / "bad.json").write_text(json.dumps({"score": 1.0}))
    with pytest.raises(ValueError, match="not report rows"):
        load_rows([tmp_path / "bad.json"])


def _sample(run, ended, uuid, **recorded):
    r = {"task": "access-list-cap", "layers": ["el"], "run": run, "direct": [1, 1], "which": uuid, **recorded}
    direct = SimpleNamespace(value=1.0, metadata={"data": {"direct": [1, 1]}}, explanation=None)   # a scored sample
    return SimpleNamespace(id="access-list-cap", epoch=1, uuid=uuid, completed_at=ended, store={"eipbench:row": r},
                           scores={"direct": direct}, events=[])


def _log(args, *samples):
    return SimpleNamespace(eval=SimpleNamespace(task_args=args), samples=list(samples),
                           stats=SimpleNamespace(completed_at=None))


def test_logs_of_several_models_keep_one_row_per_model_and_effort(monkeypatch):
    """rows_from_logs(per_model=True), as compare reads .eval logs: one row per model, effort asked for, task and client
    pair (the first valid attempt of each, H6 #317). A replay log (no agent model of its own) never replaces another
    model's row, a model's two efforts both stay, and a row of an attempt that left no run dir takes its log's model and
    effort. Without per_model the same logs give one row: the first valid attempt of any model."""
    import inspect_ai.log

    from eip_bench.reporting.headline import rows_from_logs
    runs = "/w/runs/access-list-cap-"
    t = "2026-12-01T10:00:00+00:00"
    m1 = {"model": "m1", "effort": "medium", "effort_requested": "medium"}
    logs = {"old.eval": _log({"agent_model": "m1", "effort": "medium"}, _sample(runs + "pi-m1-split1-1796000000", t, "old", **m1)),
            "new.eval": _log({"agent_model": "m1", "effort": "medium"}, _sample(runs + "pi-m1-split1-1796500000", t, "new", **m1)),
            "high.eval": _log({"agent_model": "m1", "effort": "high"},
                              _sample(runs + "pi-m1-split1-1796100000", t, "high",
                                      model="m1", effort="high", effort_requested="high")),
            "replay.eval": _log({"agent_model": "", "effort": "medium"},
                                _sample(runs + "pi-m2-split1-1796900000", t, "replay",
                                        model="m2", effort="high", effort_requested="medium")),
            "failed.eval": _log({"agent_model": "m3", "effort": "low"}, _sample(None, t, "failed", model=None))}
    monkeypatch.setattr(inspect_ai.log, "read_eval_log", lambda p, **_: logs[p])
    rows = rows_from_logs(list(logs), per_model=True)
    assert sorted((r["which"], r["model"], r.get("effort")) for r in rows) == [
        ("failed", "m3", None), ("high", "m1", "high"), ("old", "m1", "medium"), ("replay", "m2", "high")]
    assert {r["which"]: r["attempts"] for r in rows} == {"failed": 1, "high": 1, "old": 2, "replay": 1}
    assert [r["which"] for r in rows_from_logs(list(logs))] == ["old"]
    assert sorted(r["which"] for r in load_rows(["new.eval", "old.eval"])) == ["old"]   # .eval files: per_model
