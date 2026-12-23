import pytest

from eip_bench.config import all_tasks
from eip_bench.reporting.summary import summarize


def row(task, direct, hive, **extra):
    return {"task": task, "direct": direct, "hive": hive, **extra}


def test_summary_counts_and_solved():
    rows = [
        row("s1-a", [10, 10], {"score": 1.0, "passed": 5, "total": 5}, fullnode={"score": 1.0, "n": 2}),
        row("s2-b", [9, 10], {"score": 1.0, "passed": 5, "total": 5}),
        row("s3-c", [10, 10], {"score": 0.8, "passed": 4, "total": 5}, resource={"score": 0.5, "n": 4}),
    ]
    totals = {"s1-a": {"direct": 10, "hive": 5, "fullnode": 2}, "s2-b": {"direct": 10, "hive": 5},
              "s3-c": {"direct": 10, "hive": 5, "resource": 4}}
    s = summarize(rows, totals)
    assert (s["eips"], s["solved"]) == (3, 1)
    assert (s["tests_passed"], s["tests_total"]) == (10 + 5 + 2 + 9 + 5 + 10 + 4 + 2, 10 + 5 + 2 + 10 + 5 + 10 + 5 + 4)
    assert s["unsolved"]["s2-b"] == {"direct": "9/10"}


# ---- fixed per-task denominators -------------------------------------------------------------------------------------
TOTALS = {"s1-a": {"direct": 10, "hive": 5, "resource": 4, "fullnode": 2}}


def test_fixed_total_is_independent_of_the_candidate():
    passing = row("s1-a", [10, 10], {"score": 1.0, "passed": 5, "total": 5}, resource={"score": 1.0, "n": 4}, fullnode={"score": 1.0, "n": 2})
    build_failed = row("s1-a", [0, 10], {"score": 0.0, "passed": 0, "total": 5, "skipped": "direct failed"},
                       resource={"score": 0.0, "n": 4, "passed": 0, "failed": ["build_failed"]},
                       fullnode={"score": 0.0, "n": 2, "passed": 0, "failed": ["build_failed"]})
    direct_failed = row("s1-a", [7, 10], {"score": 0.0, "passed": 0, "total": 5, "skipped": "direct failed"}, resource={"score": 0.5, "n": 4},
                        fullnode={"score": 0.0, "n": 2, "passed": 0})
    totals = [summarize([r], TOTALS)["tests_total"] for r in (passing, build_failed, direct_failed)]
    assert totals == [21, 21, 21]
    assert summarize([passing], TOTALS)["tests_passed"] == 21
    assert summarize([build_failed], TOTALS)["tests_passed"] == 0
    assert summarize([direct_failed], TOTALS)["tests_passed"] == 7 + 0 + 2        # Hive skipped by design counts 0
    assert summarize([build_failed], TOTALS)["solved"] == 0
    # a row whose component never ran (fullnode absent: the scoring sample errored) is not a 0 but a rescore
    never_ran = {k: v for k, v in direct_failed.items() if k != "fullnode"}
    assert summarize([never_ran], TOTALS)["infra_errors"] == ["s1-a"]


def test_infra_error_rows_stay_out_of_fixed_denominators():
    r = row("s1-a", [None, 10], {"score": None, "infra_error": True})
    s = summarize([r], TOTALS)
    assert s["tests_total"] == 0 and s["infra_errors"] == ["s1-a"]
    assert (s["eips"], s["scored"], s["solved"], s["solved_pct"]) == (1, 0, 0, 0.0)   # still an EIP, not solved


def _three_pairs():
    """One task on three client pairs: solved on geth + Prysm, not on Reth + Prysm, a scorer infra error (full node)
    on geth + Lighthouse."""
    ok = row("s1-a", [10, 10], {"score": 1.0, "passed": 5, "total": 5}, resource={"score": 1.0, "n": 4},
             fullnode={"score": 1.0, "n": 2}, score=1.0, wall_s=60)
    reth = {**ok, "clients": {"el": "reth", "cl": "prysm"}, "direct": [4, 10], "score": 0.4, "wall_s": 120}
    lh = {**ok, "clients": {"el": "geth", "cl": "lighthouse"}, "infra_components": ["fullnode"], "score": None,
          "wall_s": 999}
    return ok, reth, lh


def test_summary_has_one_entry_per_task_and_client_pair():
    """M11 (#332): two client pairs of one task are two entries. Neither replaces the other, and an infra row of one
    pair leaves the other pairs' rows in. Two rows of one pair are an error."""
    from eip_bench.reporting.summary import row_key
    ok, reth, lh = _three_pairs()
    assert [row_key(r) for r in (ok, reth, lh)] == ["s1-a", "s1-a (reth + prysm)", "s1-a (geth + lighthouse)"]
    s = summarize([ok, reth, lh], TOTALS)
    assert s["solved"] == 1 and (s["tests_passed"], s["tests_total"]) == (21 + 15, 21 + 21)
    assert s["unsolved"] == {"s1-a (reth + prysm)": {"direct": "4/10"}}
    assert s["infra_errors"] == ["s1-a (geth + lighthouse)"]
    with pytest.raises(ValueError, match="two rows of s1-a .reth . prysm."):
        summarize([ok, reth, dict(reth)], TOTALS)


def test_an_el_only_task_has_one_pair_per_el_client():
    """L2 (#329): an EL-only task uses no CL client, so its rows under two CL clients are one task and client pair
    (`cell_clients`), named with the default CL client, and a summary takes one of them. A CL task, or one this
    checkout does not know, keeps its pair."""
    from eip_bench.reporting.summary import cell_clients, row_key
    reth_lh, geth_lh = {"el": "reth", "cl": "lighthouse"}, {"el": "geth", "cl": "lighthouse"}
    assert row_key({"task": "access-list-cap", "layers": ["el"], "clients": reth_lh}) == "access-list-cap (reth + prysm)"
    assert row_key({"task": "access-list-cap", "clients": reth_lh}) == "access-list-cap (reth + prysm)"   # its task.yaml
    assert cell_clients({"task": "access-list-cap", "layers": ["el"], "clients": geth_lh}) is None
    assert row_key({"task": "attester-seed-lookback", "clients": geth_lh}) == "attester-seed-lookback (geth + lighthouse)"
    assert row_key({"task": "s1-a", "clients": geth_lh}) == "s1-a (geth + lighthouse)"
    ok = row("s1-a", [10, 10], {"score": 1.0, "passed": 5, "total": 5}, layers=["el"])
    with pytest.raises(ValueError, match="two rows of s1-a .reth . prysm."):
        summarize([{**ok, "clients": reth_lh}, {**ok, "clients": {"el": "reth", "cl": "prysm"}}], TOTALS)


def test_summary_lists_the_pairs_attempted_more_than_once():
    """H6 (#317): the number of attempts of each task and client pair (the rows' `attempts`) is visible: the summary
    lists the pairs attempted more than once, and `render` names them."""
    from eip_bench.reporting.summary import render
    ok, reth, lh = _three_pairs()
    s = summarize([{**ok, "attempts": 1}, {**reth, "attempts": 3}, lh], TOTALS)
    assert s["reattempted"] == {"s1-a (reth + prysm)": 3}
    assert "1 EIP(s) were attempted more than once" in render(s) and "s1-a (reth + prysm) (3 attempts)" in render(s)
    one = summarize([ok], TOTALS)
    assert one["reattempted"] == {} and "attempted more than once" not in render(one)


def test_infra_rows_count_as_not_solved():
    """H7 (#331): a row with a scorer infrastructure error stays in the summary as an EIP not solved (in `eips` and the
    denominator of `solved_pct`), listed with its infra components, and out of the hidden-test counts and the
    averages, whose results it does not have."""
    from eip_bench.reporting.summary import render
    s = summarize(list(_three_pairs()), TOTALS)
    assert (s["eips"], s["scored"], s["solved"], s["solved_pct"]) == (3, 2, 1, 33.3)
    assert (s["tests_passed"], s["tests_total"]) == (21 + 15, 21 + 21)
    assert s["infra_errors"] == ["s1-a (geth + lighthouse)"] and s["infra"] == {"s1-a (geth + lighthouse)": ["fullnode"]}
    assert (s["averages"]["score"], s["averages"]["wall_s"]) == (0.7, 90)
    text = render(s)
    assert "1/3 = 33.3%" in text and "count as not solved" in text and "s1-a (geth + lighthouse) (fullnode)" in text


def test_a_summary_refuses_rows_of_two_headline_versions():
    """M12 (#333): scores of two headline versions mean different things, so a summary (and so a report) refuses to mix
    them. A row that records no version counts as v1, and a report names the version of its rows."""
    from eip_bench.reporting.report import render_report
    ok, reth, _ = _three_pairs()
    v2 = {**reth, "headline": "v2"}
    assert summarize([ok, reth], TOTALS)["headline"] == "v1"
    assert summarize([{**ok, "headline": "v2"}, v2], TOTALS)["headline"] == "v2"
    for v1 in (ok, {**ok, "headline": "v1"}):
        with pytest.raises(ValueError, match="headline versions v1, v2"):
            summarize([v1, v2], TOTALS)
    real = {"task": "block-scoped-clear-refund", "layers": ["el"], "direct": [43, 43],
            "hive": {"score": 1.0, "passed": 41, "total": 41}, "score_conformance": 1.0, "score": 1.0}
    md = render_report([real], "t")
    assert "(headline v1)" in md and "empty patch" not in md
    with pytest.raises(ValueError, match="headline versions v1, v2"):
        render_report([real, {**real, "clients": {"el": "reth", "cl": "prysm"}, "headline": "v2"}], "t")


def test_a_summary_refuses_rows_of_two_test_sets():
    """C1 (#310), M6 (#323): rows of two test sets count other hidden tests, so a summary (and so a report) refuses to
    mix them: two versions, the same version cut by another lock (another digest), or a row that records none. It names
    the test set of its rows, and the rows whose task inputs were not the ones their test set pins, to rescore."""
    from eip_bench.reporting.report import render_report
    from eip_bench.reporting.summary import render
    ok, reth, _ = _three_pairs()
    v1 = {"version": 1, "digest": "a" * 64, "match": True, "differs": [], "hidden_locked": False}
    s = summarize([{**ok, "testset": v1}, {**reth, "testset": v1}], TOTALS)
    assert s["testset"] == {"version": 1, "digest": "a" * 64} and s["testset_mismatch"] == {}
    assert "test set 1 (tasks/testset.lock.json, digest aaaaaaaaaaaa)" in render(s) and "NOTE" not in render(s)
    for other, names in (({**v1, "version": 2, "digest": "b" * 64}, r"1 \(aaaaaaaaaaaa\), 2 \(bbbbbbbbbbbb\)"),
                         ({**v1, "digest": "c" * 64}, r"1 \(aaaaaaaaaaaa\), 1 \(cccccccccccc\)"),
                         (None, r"1 \(aaaaaaaaaaaa\), none recorded")):
        mixed = [{**ok, "testset": v1}, {**reth, "testset": other} if other else reth]
        with pytest.raises(ValueError, match=f"rows of test sets {names}: a summary takes rows of one test-set version"):
            summarize(mixed, TOTALS)
    assert summarize([ok, reth], TOTALS)["testset"] is None and "test set" not in render(summarize([ok, reth], TOTALS))
    off = {**v1, "match": False, "differs": ["hidden data"]}
    s = summarize([{**ok, "testset": v1}, {**reth, "testset": off}], TOTALS)
    assert s["testset"]["version"] == 1 and s["testset_mismatch"] == {"s1-a (reth + prysm)": ["hidden data"]}
    assert ("1 row(s) were scored on task inputs other than the ones their test set pins (rescore them on those): "
            "s1-a (reth + prysm) (hidden data)") in render(s)
    real = {"task": "block-scoped-clear-refund", "layers": ["el"], "direct": [43, 43],
            "hive": {"score": 1.0, "passed": 41, "total": 41}, "score_conformance": 1.0, "score": 1.0}
    with pytest.raises(ValueError, match="rows of test sets 1"):
        render_report([{**real, "testset": v1}, {**real, "clients": {"el": "reth", "cl": "prysm"}}], "t")


def test_totals_table_covers_every_task():
    from eip_bench.reporting.summary import load_totals
    t = load_totals()
    tasks = all_tasks()
    assert [x for x in tasks if x not in t] == []
    assert all(n > 0 for comps in t.values() for n in comps.values())
    from eip_bench.config import task_config, task_layers
    for task, comps in t.items():           # layer sanity: tasks with a CL layer have CL vectors (task.yaml `layers`)
        # (a whole-chain task whose old CL vectors were all values handed to the EL has none left: scored on pair / EL)
        assert ("cl" in comps) == ("cl" in task_layers(task)) or \
            ("cl" in task_layers(task) and task_config(task).get("cl_vectors_dir")), task


def test_infra_components_absent_mismatched_and_non_task_components():
    from eip_bench.reporting.summary import infra_components
    base = {"task": "x", "direct": [4, 4], "hive": {"score": 1.0, "passed": 4, "total": 4},
            "cl": {"score": 1.0, "n": 6, "passed": 6}, "pair": {"score": 1.0, "n": 3, "passed": 3}}
    totals = {"x": {"direct": 4, "hive": 4, "cl": 6, "pair": 3}}
    assert infra_components(base, totals) == []
    assert infra_components({**base, "pair": None}, totals) == ["pair"]
    assert infra_components({**base, "cl": {"score": 0.0, "n": 4, "passed": 0}}, totals) == ["cl"]
    assert infra_components({**base, "direct": [1, 4], "hive": {"score": 0.0, "passed": 0, "total": 4, "skipped": "direct failed"}}, totals) == []
    # Components a task does not have never flag infra
    cl_totals = {"v": {"cl": 6, "pair": 3}}
    cl_row = {"task": "v", "direct": [None, None], "hive": {"score": None, "infra_error": True},
              "cl": {"score": 1.0, "n": 6, "passed": 6}, "pair": {"score": 1.0, "n": 3, "passed": 3}}
    assert infra_components(cl_row, cl_totals) == []
    assert infra_components({**cl_row, "pair": {"score": None, "error": "Inconclusive"}}, cl_totals) == ["pair"]


def test_not_applicable_entries_of_checks_the_task_no_longer_has_are_ignored():
    """Rows scored before multi-proposer-braid's Prysm-internal race_unit_braid_packages left its perf_scale.json and
    tests.json (2026-12-10) list it under not_applicable. Today's fixed total no longer has it, so the row is judged on
    the checks it still has. A row scored on another number of live checks stays infra (a stale hidden set), and a live
    check left out as not applicable still counts against the total."""
    from eip_bench.config import task_checks, task_tests
    from eip_bench.reporting.summary import counts, infra_components, not_applicable_count
    task = "multi-proposer-braid"
    live = sorted(task_checks(task, "perf_scale"))
    assert len(live) == task_tests(task)["perf_scale"] == 2 and "race_unit_braid_packages" not in live
    totals = {task: {"perf_scale": 2}}
    retired = {"race_unit_braid_packages": "retired for every client (2026-12-10)"}
    row = {"task": task, "perf_scale": {"score": 1.0, "n": 2, "passed": 2, "failed": [], "not_applicable": retired}}
    assert not_applicable_count(row, "perf_scale") == 0
    assert infra_components(row, totals) == [] and counts(row, totals) == {"perf_scale": (2, 2)}
    for stale in ({"score": 1.0, "n": 1, "passed": 1, "not_applicable": retired}, {"score": 1.0, "n": 3, "passed": 3}):
        assert infra_components({**row, "perf_scale": stale}, totals) == ["perf_scale"]
    na_live = {live[0]: "not applicable on this client"}
    one = {"score": 1.0, "n": 1, "passed": 1, "not_applicable": na_live}
    assert infra_components({**row, "perf_scale": one}, totals) == [] and counts({**row, "perf_scale": one}, totals) == {"perf_scale": (1, 1)}
    assert infra_components({**row, "perf_scale": {**one, "n": 2, "passed": 2}}, totals) == ["perf_scale"]
    # a Go-only race_unit check on a Reth / Nethermind row of an EL task is a live check: it still counts
    el = "confidential-evm-homomorphic-state"
    n, race = task_tests(el)["perf_scale"], {"go_test_race": "Go-only (-race) check; not applicable on reth"}
    assert "go_test_race" in task_checks(el, "perf_scale")
    reth = {"task": el, "perf_scale": {"score": 1.0, "n": n - 1, "passed": n - 1, "not_applicable": race}}
    assert infra_components(reth, {el: {"perf_scale": n}}) == [] and not_applicable_count(reth, "perf_scale") == 1
    # a task this checkout does not know: every entry counts
    assert not_applicable_count({"task": "x", "perf_scale": {"not_applicable": {"a": "", "b": ""}}}, "perf_scale") == 2


def test_task_checks_come_from_the_task_files():
    from eip_bench.config import task_checks
    rpc, full = task_checks("access-list-cap", "rpc"), task_checks("access-list-cap", "fullnode")
    assert rpc and full and not rpc & full and all("rpc" in g for g in rpc)   # fullnode.json, split by the rpc tag
    assert task_checks("multi-proposer-braid", "cl") is None                  # no task file lists CL vectors


def test_rows_score_summarize_and_report():
    """Rows work across headline_v2, summary, and markdown report rendering."""
    from eip_bench.reporting.headline import headline_v2
    from eip_bench.reporting.report import enrich, render_report
    from eip_bench.reporting.summary import infra_components, render

    totals = {"s1-a": {"direct": 10, "hive": 5}, "s2-b": {"direct": 4, "hive": 2}, "c12-b": {"cl": 3}}
    passing = headline_v2({"task": "s1-a", "layers": ["el"], "direct": [10, 10],
                           "hive": {"score": 1.0, "passed": 5, "total": 5}})
    build_fail = headline_v2({"task": "s2-b", "layers": ["el"], "direct": [0, 4],
                              "direct_gated": {"score": 0.0, "passed": 0, "total": 4, "build_error": "undefined: Foo"},
                              "hive": {"score": 0.0, "passed": 0, "total": 2, "skipped": "direct failed"}})
    infra_row = {"task": "c12-b", "layers": ["cl"], "direct": [None, None],
                 "hive": {"score": None, "skipped": "no EL layer"},
                 "cl": {"score": None, "infra_error": True, "error": "docker EOF"}}
    headline_v2(infra_row)

    assert passing["score"] == 1.0 and not passing.get("infra_components")
    assert build_fail["score"] == 0.0 and not build_fail.get("infra_components")
    assert infra_row["score"] is None and infra_row["infra_components"] == ["cl"]
    assert infra_components({"task": "s1-a", "direct": [10, 10], "hive": {"score": None, "skipped": "not scored"}}, totals) == ["hive"]

    s = summarize([passing, build_fail, infra_row], totals)
    assert (s["eips"], s["solved"], s["tests_passed"], s["tests_total"]) == (3, 1, 15, 21)
    assert s["infra_errors"] == ["c12-b"] and "count as not solved" in render(s) and "c12-b" in render(s)
    assert "gate" not in render(s) and "such as a build failure or a skipped Hive, counts 0 passed" in render(s)   # M7
    enriched = enrich([dict(passing), dict(build_fail)], {"agent_model": "test-model", "harness": "claude"},
                      "2026-11-30T00:00:00Z", totals=totals)
    assert enriched[0]["solved"] is True and enriched[1]["solved"] is False
    real_passing = headline_v2({"task": "block-scoped-clear-refund", "layers": ["el"], "direct": [43, 43],
                                "hive": {"score": 1.0, "passed": 41, "total": 41}})
    md = render_report([real_passing], "test-model")
    assert "block-scoped-clear-refund" in md and "(headline v2)" in md and real_passing["headline"] == "v2"



def test_retired_rules_are_listed_not_mixed_silently():
    from eip_bench.reporting.summary import render, retired_rules, summarize
    old_hive = {"task": "t1", "hive": {"score": 0.0, "skipped": "direct failed"}}
    old_race = {"task": "t2", "perf_scale": {"checks": {"race_unit_pkgs": {"kind": "race_unit", "pass": True}}}}
    new = {"task": "t3", "hive": {"score": 1.0}, "perf_scale": {"checks": {"slope": {"kind": "asymptotic_slope", "pass": True}}}}
    # perf_scale 1 and 2 failed a race_node check on a data race geth's -race build reported, perf_scale 3 records it (#373)
    old_node = {"task": "t4", "perf_scale": {"checks": {"rpc_race": {
        "kind": "race_node", "pass": False, "detail": "DATA RACE detected under concurrent node workload: ...",
        "metrics": {"race": True}}}}}
    new_node = {"task": "t5", "perf_scale": {"checks": {"rpc_race": {
        "kind": "race_node", "pass": False, "detail": "rpc errors (1)\nthe -race build reported a data race (recorded, not scored)",
        "metrics": {"race": True, "race_scored": False}}}}}
    # a CL task's Go -race check failed on a data race on Prysm until perf_scale 3 too, which records it in the row (#373)
    old_cl = {"task": "t6", "perf_scale": {"failed": ["perf_race_spectest_minimal"], "details": {
        "perf_race_spectest_minimal": {"pass": False, "detail": "DATA RACE detected (minimal):\n=================="}}}}
    old_braid = {"task": "t7", "perf_scale": {"failed": ["race_hidden_vectors_minimal"], "details": {
        "race_hidden_vectors_minimal": {"pass": False, "detail": "rc=1, data_race=True, --- FAIL: ..."}}}}
    new_cl = {"task": "t8", "perf_scale": {"failed": ["perf_race_spectest_minimal"], "details": {
        "perf_race_spectest_minimal": {"pass": False, "race": True, "race_report": "WARNING: DATA RACE",
                                       "detail": "minimal -race spectests failed (rc=1, without -race rc=1)"}},
        "races": {"perf_race_spectest_minimal": "WARNING: DATA RACE"}}}
    assert retired_rules(old_hive) == ["Hive skipped because direct failed (#356)"]
    assert retired_rules(old_race) == ["perf_scale scored race_unit (#352)"]
    assert retired_rules(old_node) == ["perf_scale failed race_node on a data race (#373)"]
    assert retired_rules(old_cl) == retired_rules(old_braid) == ["perf_scale failed a CL -race check on a data race (#373)"]
    assert retired_rules(new) == retired_rules(new_node) == retired_rules(new_cl) == []
    rows = [old_hive, old_race, new, old_node, new_node, old_cl, old_braid, new_cl]
    s = summarize(rows, totals={r["task"]: {} for r in rows})
    assert set(s["retired_rules"]) == {"t1", "t2", "t4", "t6", "t7"}
    assert "scored under rules the scorers no longer apply" in render(s)
    from eip_bench.plugins.protocol import load_plugins
    assert load_plugins()["perf_scale"].version == "3"   # a scoring log's header tells the rules apart
