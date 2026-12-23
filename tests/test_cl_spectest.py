"""Unit tests for the CL conformance scorer (no docker): output parsing, patterns, crash/hang resume, vector listing."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from conftest import SyncStubBox

from eip_bench.errors import HarnessError
from eip_bench.scorers import cl_spectest as cl


def _tree(root: Path, rels: list[str]) -> None:
    for r in rels:
        (root / r).mkdir(parents=True)


def test_list_vectors_and_mapping(tmp_path):
    _tree(tmp_path, [
        "minimal/benchfork/fork/fork/pyspec_tests/fork_base_state",
        "minimal/benchfork/transition/core/pyspec_tests/t1",
        "minimal/benchfork/ssz_static/Fork/ssz_random/case_0",
        "minimal/benchfork/fast_confirmation/basic/pyspec_tests/x",
        "mainnet/benchfork/sanity/blocks/pyspec_tests/b1",
        "minimal/gloas/fork/fork/pyspec_tests/ignored",
    ])
    vs = {v.id: v for v in cl.list_vectors(tmp_path)}
    assert len(vs) == 5
    f = vs["minimal/benchfork/fork/fork/pyspec_tests/fork_base_state"]
    assert f.func == "TestMinimal_UpgradeToBenchFork" and f.leaf == ("fork_base_state",)
    s = vs["minimal/benchfork/ssz_static/Fork/ssz_random/case_0"]
    assert s.func == "TestMinimal_BenchFork_SSZStatic" and s.leaf == ("ssz_random", "Fork", "case_0")
    assert vs["mainnet/benchfork/sanity/blocks/pyspec_tests/b1"].func == "TestMainnet_BenchFork_Sanity_Blocks"
    assert vs["minimal/benchfork/fast_confirmation/basic/pyspec_tests/x"].func is None   # unwired


def test_parse_go_test():
    out = """=== RUN   TestX
=== RUN   TestX/a
    --- PASS: TestX/a (0.01s)
=== RUN   TestX/b
    --- FAIL: TestX/b (0.01s)
=== RUN   TestX/c
    --- SKIP: TestX/c (0.00s)
--- FAIL: TestX (0.03s)
FAIL
@@RC 1
"""
    res, started, finished, hung = cl.parse_go_test(out, "TestX")
    assert res == {"a": "PASS", "b": "FAIL", "c": "SKIP"} and started == ["a", "b", "c"]
    assert finished and not hung
    res, started, finished, hung = cl.parse_go_test("=== RUN   TestX/a\npanic: boom\n@@RC 2\n", "TestX")
    assert res == {} and started == ["a"] and not finished and not hung
    assert cl.parse_go_test("=== RUN   TestX/a\n@@HUNG\n@@RC 137\n", "TestX")[3]


def test_run_pattern():
    assert cl.run_pattern("TestX", [("a",), ("b.c",)]) == "^TestX$/^(?:a|b\\.c)$"
    p = cl.run_pattern("TestS", [("ssz_random", "Fork", "c0"), ("ssz_random", "Fork", "c1")])
    assert p == "^TestS$/^(?:ssz_random)$/^(?:Fork)$/^(?:c0|c1)$"


class FakeBox:
    """Plays scripted outputs for run_chunk: a crash on `bad`, a hang on `hang`, everything else passes."""

    def __init__(self, bad: str | None = None, hang: str | None = None, fail: str | None = None):
        self.bad, self.hang, self.fail = bad, hang, fail
        self.calls = 0

    def sh(self, cmd: str, timeout: float):
        self.calls += 1
        import re
        func = re.search(r"-test\.run '\^(\w+)\$", cmd).group(1)
        names = re.search(r"\^\(\?:([^)]*)\)\$'$", cmd).group(1).split("|")
        out, rc = "", 0
        for n in names:
            out += f"=== RUN   {func}/{n}\n"
            if n == self.bad:
                return 2, out + "panic: runtime error\n@@RC 2\n"
            if n == self.hang:
                return 0, out + "@@HUNG\n@@RC 137\n"
            if n == self.fail:
                out += f"    --- FAIL: {func}/{n} (0.0s)\n"
                rc = 1
            else:
                out += f"    --- PASS: {func}/{n} (0.0s)\n"
        return rc, out + ("FAIL\n" if rc else "PASS\n") + f"@@RC {rc}\n"


def _vecs(names):
    return [cl.Vector("minimal", "fork", "fork", "pyspec_tests", n) for n in names]


def test_run_chunk_crash_fails_only_that_vector():
    vs = _vecs(["a", "b", "c", "d"])
    decided, info = cl.run_chunk(FakeBox(bad="b"), "/x.test", "/cwd", "TestMinimal_UpgradeToBenchFork", vs, 5)
    got = {v.case: decided[v.id] for v in vs}
    assert got == {"a": True, "b": False, "c": True, "d": True}
    assert info["crashes"] == 1 and info["skipped"] == []


def test_run_chunk_hang_and_fail():
    vs = _vecs(["a", "b", "c"])
    decided, info = cl.run_chunk(FakeBox(hang="a", fail="c"), "/x.test", "/cwd", "TestMinimal_UpgradeToBenchFork", vs, 5)
    assert {v.case: decided[v.id] for v in vs} == {"a": False, "b": True, "c": False}
    assert info["hung"] == 1


def test_run_chunk_unstarted_after_normal_exit_is_failed_explicit_skip_is_not_scored():
    """runner_skips leaves the runners' own skip lists out of `vecs`, so a vector that never starts in a run that ended
    normally (a parent test failed before its sub-tests) is the candidate's failure; an explicit --- SKIP stays out."""
    out = ("=== RUN   T/a\n    --- PASS: T/a (0s)\n=== RUN   T/c\n    --- SKIP: T/c (0s)\n"
           "--- FAIL: T (0s)\nFAIL\n@@RC 1\n")
    vs = _vecs(["a", "b", "c"])
    decided, info = cl.run_chunk(SyncStubBox(sh_fn=lambda *a: (1, out)), "/x.test", "/cwd", "T", vs, 5)
    assert decided == {vs[0].id: True, vs[1].id: False}
    assert info["skipped"] == [vs[2].id] and info["not_started"] == 1


def test_run_chunk_crash_on_every_vector_fails_the_rest_after_the_resume_cap():
    """A candidate that panics on every vector gets one vector per run; when the resumes stop (MAX_RUNS) the vectors
    still waiting are failed, not skipped: the chunk is scored on all its vectors (the task's fixed total)."""
    box = SyncStubBox(sh_fn=lambda _b, cmd, _t: (2, f"=== RUN   T/{re.search(r'\^\(\?:([^|)]*)', cmd).group(1)}\npanic: runtime error\n@@RC 2\n"))
    vs = _vecs([f"v{i:03d}" for i in range(cl.MAX_RUNS + 25)])
    decided, info = cl.run_chunk(box, "/x.test", "/cwd", "T", vs, 5)
    assert len(decided) == len(vs) and not any(decided.values())
    assert info["runs"] == cl.MAX_RUNS and info["crashes"] == cl.MAX_RUNS
    assert info["gave_up"] == 25 and info["skipped"] == []


def test_run_chunk_dies_before_running_anything():
    vs = _vecs(["a", "b"])
    decided, _ = cl.run_chunk(SyncStubBox(sh_fn=lambda *a: (2, "panic: init\n@@RC 2\n")), "/x.test", "/cwd", "T", vs, 5)
    assert decided == {vs[0].id: False, vs[1].id: False}


def test_score_cl_without_wired_vectors(tmp_path):
    _tree(tmp_path, ["minimal/benchfork/fast_confirmation/basic/pyspec_tests/x"])
    with pytest.raises(HarnessError, match="no wired CL vectors"):      # a task without wired vectors: the harness
        cl.score_cl(tmp_path / "prysm", tmp_path)


def _fc(names):
    return [cl.Vector("minimal", "fork_choice", "on_block", "pyspec_tests", n) for n in names]


def test_fork_choice_failures_rerun_once(monkeypatch):
    """A few failed fork_choice vectors are re-run once (wall-clock proposer-boost flake); a pass on the re-run counts,
    a repeated failure stays failed; many failures are not re-run."""
    calls = []

    def fake(box, binary, cwd, func, vecs, idle):
        calls.append([v.case for v in vecs])
        if len(calls) == 1:
            return {v.id: v.case == "a" for v in vecs}, {"crashes": 0, "hung": 0, "skipped": []}
        return {v.id: v.case == "b" for v in vecs}, {"crashes": 0, "hung": 0, "skipped": []}

    monkeypatch.setattr(cl, "run_chunk", fake)
    vs = _fc(["a", "b", "c"])
    decided, info = cl.run_chunk_fc_retry(None, "bin", "cwd", "TestMinimal_BenchFork_Forkchoice", vs, 10)
    assert calls == [["a", "b", "c"], ["b", "c"]]
    assert [decided[v.id] for v in vs] == [True, True, False]
    assert info["fc_passed_on_retry"] == [vs[1].id]
    calls.clear()
    many = _fc([f"x{i}" for i in range(cl.FC_RETRY_MAX + 1)])
    cl.run_chunk_fc_retry(None, "bin", "cwd", "TestMinimal_BenchFork_Forkchoice", many, 10)
    assert len(calls) == 1
    calls.clear()
    cl.run_chunk_fc_retry(None, "bin", "cwd", "TestMinimal_BenchFork_Sanity_Blocks", vs, 10)
    assert len(calls) == 1


def test_runner_skips_reads_the_runners_skip_lists_and_bls_setting(tmp_path):
    tree = tmp_path / "prysm"
    (tree / "testing/spectest/utils").mkdir(parents=True)
    (tree / "testing/spectest/utils/utils.go").write_text(
        'var realOnlyCases = map[string]bool{\n\t"real_only": true,\n}\n\n'
        'var unmarshalLimitCases = map[string]bool{\n\t"invalid_too_many_x":  true,\n\t"invalid_too_many_y": true,\n}\n')
    ov = tmp_path / "overlay"
    (ov / "testing/spectest/shared/common/forkchoice").mkdir(parents=True)
    (ov / "testing/spectest/shared/common/forkchoice/runner.go").write_text(
        'func f() {\n\t\tvar skipTests = map[string]string{\n\t\t\t"fc_skipped": "reason",\n\t\t}\n}\n')
    vd = tmp_path / "vectors"
    vs = [cl.Vector("minimal", "sanity", "blocks", "pyspec_tests", n)
          for n in ("invalid_too_many_x", "ok", "stubbed", "real_only", "fc_skipped")]
    vs.append(cl.Vector("minimal", "fork_choice", "on_block", "pyspec_tests", "fc_skipped"))
    for v in vs:
        d = vd / v.preset / cl.FORK / v.runner / v.handler / v.suite / v.case
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.yaml").write_text("bls_setting: 2\n" if v.case == "stubbed" else "bls_setting: 1\n")
    got = cl.runner_skips(tree, ov, vd, vs)
    assert got == {vs[0].id, vs[2].id, vs[5].id}     # skip list (any runner), fake-crypto only, fork_choice skip list


def test_runner_skips_reads_flow_style_meta(tmp_path):
    """The hidden vectors' meta.yaml is flow style ({blocks_count: 1, bls_setting: 2}): bls_setting 2 is seen there too."""
    vd = tmp_path / "vectors"
    vs = [cl.Vector("minimal", "sanity", "blocks", "pyspec_tests", n) for n in ("stubbed", "required", "no_setting")]
    for v, meta in zip(vs, ("{blocks_count: 1, bls_setting: 2}\n", "{blocks_count: 1, parent_slot: 0, bls_setting: 1}\n",
                            "{blocks_count: 1}\n")):
        d = vd / v.preset / cl.FORK / v.runner / v.handler / v.suite / v.case
        d.mkdir(parents=True)
        (d / "meta.yaml").write_text(meta)
    assert cl.runner_skips(tmp_path / "no-tree", None, vd, vs) == {vs[0].id}


def test_slashing_quotient_correlation_runs_slashings_reset():
    """Its Prysm base wires no BenchFork slashings_reset runner, so Prysm never started the hidden flush_slashings vector
    that every other CL client runs; the task's scoring overlay wires it (tests.json cl 106 = 107 vectors - the one
    list-limit case on Prysm's skip map)."""
    from eip_bench.config import task_dir, task_tests
    from eip_bench.workspace.base_trees import task_base_specs
    task = "slashing-quotient-correlation"
    assert "spectest-wholechain" not in task_base_specs(task)["prysm"]["patches"]
    ov = (task_dir(task) / "verifiers" / "cl_overlay.patch").read_text()
    assert "func TestMinimal_BenchFork_EpochProcessing_SlashingsReset(t *testing.T) {" in ov
    assert 'epoch_processing.RunSlashingsResetTestsForFork(t, "minimal", "benchfork")' in ov
    assert task_tests(task) == {"cl": 106, "pair": 5}


def test_every_client_counts_the_tests_json_cl_total():
    """Checked where the hidden vectors and the task's Prysm base exist on this host: the vectors every CL client counts
    (a Prysm runner, minus the runner skips of the task's Prysm runners) are exactly tests.json's `cl`."""
    from eip_bench.config import all_tasks, task_data, task_tests
    checked = 0
    for t in all_tasks():
        want = task_tests(t).get("cl")
        d = task_data(t, "cl-vectors")
        if want is None or not d.is_dir():
            continue
        wired = [v for v in cl.list_vectors(d) if v.func and v.runner not in cl.EXCLUDED_RUNNERS.get(t, ())
                 and not any(p in v.case for p in cl.excluded_cases(t))]
        try:
            skips = cl.task_runner_skips(t, d, wired)
        except Exception:            # base tree unavailable on this host
            continue
        checked += 1
        assert len(wired) - len(skips) == want, (t, len(wired), sorted(skips), want)
    if not checked:
        pytest.skip("no hidden CL vectors or Prysm base trees on this host")
