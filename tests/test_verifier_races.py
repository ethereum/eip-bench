"""Go -race checks of the CL verifiers: a data race is recorded, never scored, and the same tests without -race decide.

Only a Prysm row runs a race detector: a Lighthouse row runs the same hidden vectors on its own ef_tests (user decision
2026-12-10, A). So since H5 (#316) a race fails no CL check by itself, as on an EL client's race_node: a -race run that
failed with a race report passes when the same tests pass without -race, and a race of the candidate's is recorded
(verifier_helpers.race_record, the row's perf_scale races). The upstream Prysm test-harness race is not the candidate's,
so it is left out of the record. 2026-12-03: rlmd-ghost-view-merge's perf_race_spectest_vectors failed every candidate
it scored, and its reference implementation in 2 of 5 runs, on that race: a spectest's params.SetupTestConfigCleanup
restores the global config while the detached helpers.fillCommitteeCacheAsync goroutine (spawned by committee
computations in Sanity_Blocks / attester slashings) still reads it."""
import importlib.util
import json
import re
import subprocess
import sys
import time

import pytest

from eip_bench.config import TASKS, task_dir
from eip_bench.devnet.roles import GethEL, PrysmCL
from eip_bench.plugins.components import _cl_plugin_result
from eip_bench.scorers.verifier_helpers import (
    candidate_data_races,
    is_upstream_prysm_cleanup_race,
    race_note,
    race_record,
    race_run_verdict,
)

EL, PR = GethEL("g"), PrysmCL("p")

# the report from the reference run (trimmed frames), as Go's race detector prints it
UPSTREAM = """==================
WARNING: DATA RACE
Write at 0x00c000600750 by goroutine 806:
  github.com/OffchainLabs/prysm/v7/config/params.(*configset).setActiveWithUndo.func1()
      /work/cand/config/params/configset.go:159 +0x3c
  github.com/OffchainLabs/prysm/v7/config/params.SetupTestConfigCleanup.func1()
      /work/cand/config/params/testutils.go:58 +0x8c
  testing.(*common).Cleanup.func1()
      /usr/local/go/src/testing/testing.go:1317 +0x124

Previous read at 0x00c000600750 by goroutine 814:
  github.com/OffchainLabs/prysm/v7/config/params.(*configset).getActive()
      /work/cand/config/params/configset.go:136 +0x144
  github.com/OffchainLabs/prysm/v7/beacon-chain/core/helpers.UnshuffleList()
      /work/cand/beacon-chain/core/helpers/shuffle.go:144 +0x178
  github.com/OffchainLabs/prysm/v7/beacon-chain/core/helpers.fillCommitteeCacheAsync.func1()
      /work/cand/beacon-chain/core/helpers/beacon_committee.go:619 +0x110
==================
"""

CANDIDATE = """==================
WARNING: DATA RACE
Write at 0x00c0001a2b40 by goroutine 77:
  github.com/OffchainLabs/prysm/v7/beacon-chain/forkchoice/doubly-linked-tree.(*Store).applyViewMerge()
      /work/cand/beacon-chain/forkchoice/doubly-linked-tree/view_merge.go:41 +0x88

Previous read at 0x00c0001a2b40 by goroutine 76:
  github.com/OffchainLabs/prysm/v7/beacon-chain/forkchoice/doubly-linked-tree.(*Store).head()
      /work/cand/beacon-chain/forkchoice/doubly-linked-tree/store.go:212 +0x54
==================
"""

FAIL_ON_RACE = ("--- FAIL: TestMinimal_BenchFork_Sanity_Blocks (0.31s)\n"
                "        testing.go:1712: race detected during execution of test\nFAIL\n")


PASS_OUT = "--- PASS: TestMinimal_BenchFork_Sanity_Blocks (0.30s)\nPASS\nok  \tgithub.com/x\t1.2s\n"
FAIL_OUT = "--- FAIL: TestMinimal_BenchFork_Sanity_Blocks (0.30s)\nFAIL\n"
RECORDED = "1 data race report(s) recorded, not scored"


def _verifier(task: str):
    path = task_dir(task) / "verifiers/perf_scale.py"
    spec = importlib.util.spec_from_file_location(f"races_{task.replace('-', '_')}_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _docker(monkeypatch, mod, outputs: list[tuple[int, str]]) -> list[str]:
    """mod's subprocess.run answers each docker run with the next (exit code, output) of outputs. Returns the scripts
    the runs got (a command's last argument)."""
    scripts: list[str] = []

    def run(cmd, **_kw):
        scripts.append(cmd[-1])
        rc, out = outputs[len(scripts) - 1]
        return subprocess.CompletedProcess(cmd, rc, out, "")
    monkeypatch.setattr(mod.subprocess, "run", run)
    return scripts


def test_upstream_prysm_cleanup_race_is_left_out_and_others_are_the_candidates():
    assert is_upstream_prysm_cleanup_race(UPSTREAM) and not is_upstream_prysm_cleanup_race(CANDIDATE)
    assert candidate_data_races("ok  \tgithub.com/x\t1.2s\n") == ([], 0)
    assert candidate_data_races(UPSTREAM + FAIL_ON_RACE) == ([], 1)
    real, upstream = candidate_data_races(UPSTREAM + CANDIDATE)
    assert upstream == 1 and len(real) == 1 and "applyViewMerge" in real[0]
    # a warning that does not parse as a report is the candidate's
    real, upstream = candidate_data_races("WARNING: DATA RACE (truncated)")
    assert upstream == 0 and len(real) == 1


def test_race_run_verdict_records_a_race_and_the_tests_decide():
    assert race_run_verdict("ok\n@@RC=0,0\n", 0) == (True, "", "")
    assert race_note("ok") == "" and race_record("ok") == {}
    # a -race run that failed on a race of the candidate's passes when the same tests pass without -race
    out = CANDIDATE + FAIL_ON_RACE + "@@RC=1,0\n"
    assert race_run_verdict(out, 0) == (True, "", f"; {RECORDED}")
    rec = race_record(out)
    assert rec["race"] is True and rec["race_report"].startswith("==================\nWARNING: DATA RACE")
    assert "applyViewMerge" in rec["race_report"]
    # the upstream race alone: the same, and it is not the candidate's, so nothing is recorded
    out = UPSTREAM + FAIL_ON_RACE + "@@RC=1,0\n"
    ok, _, note = race_run_verdict(out, 0)
    assert ok and race_record(out) == {} and note.startswith("; 1 upstream Prysm") and "recorded" not in note
    # the tests fail without -race too: fail, the race still recorded
    out = CANDIDATE + FAIL_ON_RACE + "@@RC=1,1\n"
    ok, why, note = race_run_verdict(out, 0)
    assert not ok and "without -race rc=1" in why and RECORDED in note and race_record(out)["race"]
    # a -race run that failed with no race report (a test failing only under -race) fails
    assert not race_run_verdict(FAIL_OUT + "@@RC=1,0\n", 0)[0]
    # no result line (the script cut short) or a failed container fails
    assert not race_run_verdict("partial output", 0)[0]
    assert not race_run_verdict("@@RC=0,0\n", 1)[0]


@pytest.mark.parametrize("task,n", [("rlmd-ghost-view-merge", 184), ("three-slot-finality", 107)])
def test_spectest_vector_race_checks(monkeypatch, tmp_path, task, n):
    scripts: list[str] = []

    def check(out, rc=0):
        mod = _verifier(task)
        monkeypatch.setattr(mod, "task_data", lambda task, kind: tmp_path)
        monkeypatch.setattr(mod, "cl_overlay", lambda task: None)
        monkeypatch.setattr(mod, "_run_prysm_race_container",
                            lambda tree, script, **k: scripts.append(script) or (rc, out, 120.0))
        return mod._wrap(mod.check_race_spectest_vectors)(EL, PR, "g", "rid", str(tmp_path))

    def result(rcs="0,0,0,0", race_w=60):
        return f"@@RACE_WALL_S={race_w} @@ALL{n}_WALL_S=40 @@RC={rcs}\n"

    res = check(result())
    assert res["pass"] and "recorded" not in res["detail"] and "left out" not in res["detail"] and "race" not in res
    assert scripts[0].startswith("set +e") and "@@RC=$R1,$R2,$F1,$F2" in scripts[0]
    # the -race runs failed on the upstream race alone and the same spectests pass without -race: pass
    res = check(UPSTREAM + FAIL_ON_RACE + result("1,0,0,0"))
    assert res["pass"] and "1 upstream Prysm" in res["detail"] and "race" not in res
    # a race of the candidate's fails nothing by itself: it is recorded, and the spectests without -race decide
    res = check(UPSTREAM + CANDIDATE + FAIL_ON_RACE + result("1,0,0,0"))
    assert res["pass"] and res["race"] and "applyViewMerge" in res["race_report"] and RECORDED in res["detail"]
    res = check(CANDIDATE + FAIL_ON_RACE + result("1,0,1,0"))
    assert not res["pass"] and res["race"]
    # a -race run that failed with no race report at all (a spectest failing only under -race) fails
    assert not check(result("0,1,0,0"))["pass"]
    # the latency caps still apply
    assert not check(result(race_w=301))["pass"]
    # no result line (container cut short) or a failed container fails
    assert not check("partial output")["pass"]
    assert not check(result(), rc=1)["pass"]


RACE_THEN_PLAIN = ["vdf-unbiasable-randao", "coded-block-propagation-slashing", "execution-tickets-aps",
                   "rainbow-staking-unbundled-roles", "post-quantum-fri-das"]
FUNC_VERIFY = ["whisk-ssle-proposer-privacy", "responsive-adaptive-slot-timing"]


@pytest.mark.parametrize("task", RACE_THEN_PLAIN + FUNC_VERIFY)
def test_preset_race_checks_record_a_race_and_the_tests_decide(monkeypatch, tmp_path, task):
    mod = _verifier(task)
    monkeypatch.setattr(mod, "task_data", lambda task, kind: tmp_path)

    def check(rc, out):
        _docker(monkeypatch, mod, [(rc, out)])
        return mod._run_spectest_race(tmp_path, "minimal")

    if task in FUNC_VERIFY:   # its script runs the same spectests without -race after a -race run with a race report
        raced, plain_ok, plain_bad = 1, "===FUNC_VERIFY_START===\nok\n===FUNC_VERIFY_RC=0===\n", \
            "===FUNC_VERIFY_START===\nFAIL\n===FUNC_VERIFY_RC=1===\n"
        clean, no_report = (0, PASS_OUT), (1, FAIL_OUT)
    else:                     # race_then_plain: the same command without -race after a failed -race run
        raced, plain_ok, plain_bad = 0, "@@RC=1,0\n", "@@RC=1,1\n"
        clean, no_report = (0, PASS_OUT + "@@RC=0,0\n"), (0, FAIL_OUT + "@@RC=1,0\n")
    res = check(*clean)
    assert res["pass"] and "race" not in res
    res = check(raced, CANDIDATE + FAIL_ON_RACE + plain_ok)
    assert res["pass"] and res["race"] and "applyViewMerge" in res["race_report"] and RECORDED in res["detail"]
    res = check(raced, UPSTREAM + FAIL_ON_RACE + plain_ok)
    assert res["pass"] and "race" not in res and "1 upstream Prysm" in res["detail"]
    res = check(raced, CANDIDATE + FAIL_ON_RACE + plain_bad)
    assert not res["pass"] and res["race"]
    assert not check(*no_report)["pass"]


@pytest.mark.parametrize("task", ["post-quantum-lean-consensus", "distributed-validator-threshold-cl",
                                  "zk-light-client-sync"])
def test_single_race_runs_rerun_without_race_after_a_race(monkeypatch, tmp_path, task):
    """The checks whose -race run had no plain rerun: after a race report, the same run without -race, in a second
    container under the same limits, decides."""
    mod = _verifier(task)
    monkeypatch.setattr(mod, "task_data", lambda task, kind: tmp_path)
    if task == "post-quantum-lean-consensus":
        monkeypatch.setattr(mod, "_cl_overlay_patches", lambda task: [])

        def run():
            return mod._run_race_on_cl_vectors(tmp_path, task, "rid")
    elif task == "distributed-validator-threshold-cl":
        def run():
            return mod._run_race_unit(EL, PR, "g", "rid", str(tmp_path))
    else:
        monkeypatch.setattr(mod, "_build_cl_overlay", lambda task: None)
        monkeypatch.setattr(mod, "resolve_spec_names", lambda tree, overlay: ({}, None))

        def run():
            return mod.check_go_test_race(EL, PR, "g", "rid", str(tmp_path))

    def check(*outputs):
        scripts = _docker(monkeypatch, mod, list(outputs))
        return run(), scripts

    res, scripts = check((0, PASS_OUT))
    assert res["pass"] and "race" not in res and len(scripts) == 1 and " -race" in scripts[0]
    res, scripts = check((1, CANDIDATE + FAIL_ON_RACE), (0, PASS_OUT))
    assert res["pass"] and res["race"] and "applyViewMerge" in res["race_report"] and RECORDED in res["detail"]
    assert len(scripts) == 2 and scripts[1] == scripts[0].replace(" -race", "") != scripts[0]
    res, _ = check((1, CANDIDATE + FAIL_ON_RACE), (1, FAIL_OUT))
    assert not res["pass"] and res["race"]
    # a -race run that failed with no race report fails, with no rerun
    res, scripts = check((1, FAIL_OUT))
    assert not res["pass"] and len(scripts) == 1


def test_braid_race_check_reruns_without_race_after_a_race(monkeypatch, tmp_path):
    braid = _verifier("multi-proposer-braid")
    monkeypatch.setattr(braid, "task_data", lambda task, kind: tmp_path)
    monkeypatch.setattr(braid.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))

    def check(*outputs):
        cmds: list[str] = []

        def box(cname, cmd, timeout=900):
            if cmd.startswith("cp -a /src"):     # the container's setup
                return 0, ""
            cmds.append(cmd)
            return outputs[len(cmds) - 1]
        monkeypatch.setattr(braid, "_run_in_box", box)
        out = tmp_path / "out.json"
        monkeypatch.setattr(sys, "argv", [
            "perf_scale.py", "--task", "multi-proposer-braid", "--prysm-tree", str(tmp_path),
            "--el-role", json.dumps(EL.spec()), "--cl-role", json.dumps(PR.spec()), "--genesis-image", "g",
            "--out", str(out), "--run-id", "rid", "--checks", "race_hidden_vectors_minimal"])
        braid.main()
        return json.loads(out.read_text())["checks"]["race_hidden_vectors_minimal"], cmds

    res, cmds = check((0, PASS_OUT))
    assert res["pass"] and "race" not in res and len(cmds) == 1 and " -race" in cmds[0]
    res, cmds = check((1, CANDIDATE + FAIL_ON_RACE), (0, PASS_OUT))
    assert res["pass"] and res["race"] and "without -race rc=0" in res["detail"] and RECORDED in res["detail"]
    assert len(cmds) == 2 and cmds[1] == cmds[0].replace(" -race", "") != cmds[0]
    res, _ = check((1, CANDIDATE + FAIL_ON_RACE), (1, FAIL_OUT))
    assert not res["pass"] and res["race"]
    res, cmds = check((1, FAIL_OUT))
    assert not res["pass"] and len(cmds) == 1


def test_orbit_race_check_records_a_race(monkeypatch, tmp_path):
    orbit = _verifier("orbit-ssf-committees")
    (tmp_path / "minimal" / "benchfork").mkdir(parents=True)
    monkeypatch.setattr(orbit, "task_data", lambda task, kind: tmp_path)

    def check(rc, out):
        monkeypatch.setattr(orbit._lc, "run_prysm_go_test",
                            lambda *a, **k: subprocess.CompletedProcess(a, rc, out, ""))
        return orbit.run_race_spectests(tmp_path, "orbit-ssf-committees", "rid")

    assert check(0, PASS_OUT + "@@RC=0,0\n")["pass"]
    res = check(0, CANDIDATE + FAIL_ON_RACE + "@@RC=1,0\n")
    assert res["pass"] and res["race"] and RECORDED in res["detail"]
    assert not check(0, CANDIDATE + FAIL_ON_RACE + "@@RC=1,1\n")["pass"]


def test_no_cl_race_check_fails_on_a_data_race(task_release):
    """Every CL verifier with a Go -race run records a race of the candidate's (race_record) and writes neither of the
    failures perf_scale 1 and 2 wrote on a race, which summary.retired_rules reads in old rows."""
    tasks = []
    for p in sorted(TASKS.glob("eip/cl/*/*/verifiers/*.py")):
        src = p.read_text()
        if re.search(r"go test[^\n]*-race", src):
            tasks.append(p.parents[1].name)
            assert "race_record(" in src, p
            assert "DATA RACE detected" not in src and "data_race=" not in src, p
    assert len(tasks) == 14


def test_a_cl_row_lists_its_races_and_scores_its_tests():
    sc = {"race_check": {"pass": True, "detail": f"passed; {RECORDED}", "race": True,
                         "race_report": "WARNING: DATA RACE\n" + "x" * 1000},
          "latency": {"pass": False, "detail": "too slow"}}
    res = _cl_plugin_result({"race_check": True, "latency": False}, sc, time.time())
    assert res["score"] == 0.5 and res["failed"] == ["latency"] and list(res["details"]) == ["latency"]
    assert list(res["races"]) == ["race_check"] and len(res["races"]["race_check"]) == 400
    assert "races" not in _cl_plugin_result({"latency": False}, {"latency": sc["latency"]}, time.time())
