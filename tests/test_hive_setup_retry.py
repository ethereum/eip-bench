"""Hive scorer: tests that fail at setup are rerun once. Failing setup twice is an infra error (never a candidate 0)
unless both times the client itself exited at start-up and logged why: then those tests are the candidate's failures."""
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import eip_bench.scorers.hive as H
from eip_bench.errors import HarnessError
from eip_bench.workspace.fixtures import Entry

A, B = "tests/x.py::test_a[fork_BenchFork-blockchain_test]", "tests/x.py::test_b[fork_BenchFork-blockchain_test]"
ENTRIES = [Entry(A, "block", "blockchain_tests/a.json", "a", ("BenchFork",)),
           Entry(B, "block", "blockchain_tests/b.json", "b", ("BenchFork",))]


def _setup(monkeypatch, runs):
    calls = []

    @contextmanager
    def fake_build(src, tag, memory_bytes):
        yield SimpleNamespace(build_seconds=0.0)

    def fake_consume(c, sim, fixtures, **k):
        calls.append(sim)
        verdicts, failures, *setup = runs[len(calls) - 1]
        return SimpleNamespace(verdicts=verdicts, seconds=1.0, rc=0,
                               extra={"tail": "", "failures": failures, "setup": setup[0] if setup else {}})

    monkeypatch.setattr(H, "build_candidate", fake_build)
    monkeypatch.setattr(H, "run_consume", fake_consume)
    monkeypatch.setattr(H, "ensure_consume_env", lambda: None)
    monkeypatch.setattr(H, "stale_index_entries", lambda *a: [])
    monkeypatch.setattr(H, "simulators", lambda fx: ("rlp",))
    return calls


def test_setup_failure_rerun_takes_rerun_verdict(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, [({A: True, B: False}, {B: "Test setup failed."}),   # first rlp run
                                 ({A: True, B: True}, {})])                         # rerun: B passes
    r = H.score_hive(tmp_path, tmp_path, ENTRIES)
    assert calls == ["rlp", "rlp"] and r.score == 1.0 and not r.extra.get("infra_error")


def test_genuine_failure_is_not_rerun(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, [({A: True, B: False}, {B: "Client returned unexpected validation error"})])
    r = H.score_hive(tmp_path, tmp_path, ENTRIES)
    assert calls == ["rlp"] and r.score == 0.5 and not r.extra.get("infra_error")


def test_setup_failing_twice_is_infra(monkeypatch, tmp_path):
    _setup(monkeypatch, [({A: True, B: False}, {B: "Test setup failed."}),
                         ({A: True, B: False}, {B: "Test setup failed."})])
    with pytest.raises(HarnessError, match="failed at setup twice"):
        H.score_hive(tmp_path, tmp_path, ENTRIES)


# what Hive / the client log carry (gpt-5.6-terra builder-attribution-header: its geth cannot decode the test genesis)
EXITED = {"start_error": "terminated unexpectedly",
          "client_log": "Initializing database with genesis state...\nFatal: invalid genesis file: json: cannot unmarshal "
                        "string into Go struct field Genesis.builderIndex of type uint64\n"}
TIMED_OUT = {"start_error": "timed out waiting for container startup", "client_log": "INFO Starting Geth\n"}
SETUP = "Test setup failed.\nrequests.exceptions.HTTPError: 500 Server Error: client did not start"


def test_client_exiting_at_startup_twice_is_a_candidate_failure(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, [({A: True, B: False}, {B: SETUP}, {B: EXITED}),
                                 ({A: True, B: False}, {B: SETUP}, {B: EXITED})])
    r = H.score_hive(tmp_path, tmp_path, ENTRIES)
    assert calls == ["rlp", "rlp"] and r.score == 0.5 and r.per_fixture == {A: True, B: False}
    ex = r.extra["rlp_setup_client_exited"]
    assert ex["n"] == 1 and ex["tests"] == [B] and "builderIndex" in ex["example"]["client_log"]
    assert "client exited at start-up" in r.extra["rlp_failures"][B] and "Genesis.builderIndex" in r.extra["rlp_failures"][B]


def test_client_exit_on_one_run_only_is_infra(monkeypatch, tmp_path):
    # the first run's client exited, the rerun's never came up in time: no consistent client-side cause
    _setup(monkeypatch, [({A: True, B: False}, {B: SETUP}, {B: EXITED}),
                         ({A: True, B: False}, {B: SETUP}, {B: TIMED_OUT})])
    with pytest.raises(HarnessError, match="no client-side cause.*timed out waiting"):
        H.score_hive(tmp_path, tmp_path, ENTRIES)


@pytest.mark.parametrize("ev", [TIMED_OUT, None, {"start_error": "terminated unexpectedly", "client_log": "  \n"},
                                {"start_error": "", "client_log": "Fatal: x"},
                                # killed from outside: the log just stops in the middle of a normal start
                                {"start_error": "terminated unexpectedly",
                                 "client_log": "INFO Starting Geth\nINFO Imported new chain segment number=3"},
                                {"start_error": "container has no IP address (check Docker network settings)",
                                 "client_log": "INFO Starting Geth"}])
def test_setup_failing_twice_without_client_evidence_is_infra(monkeypatch, tmp_path, ev):
    setup = {B: ev} if ev is not None else {}
    _setup(monkeypatch, [({A: True, B: False}, {B: SETUP}, setup), ({A: True, B: False}, {B: SETUP}, setup)])
    with pytest.raises(HarnessError, match="failed at setup twice with no client-side cause"):
        H.score_hive(tmp_path, tmp_path, ENTRIES)


_TE = "terminated unexpectedly"
# a candidate reth that rejects the test genesis (gpt-6.2-astra beacon-roots-by-slot, 2026-11-29): its eyre report puts
# the reason above a location and a backtrace, so the log's last lines are frames
_RETH_REPORT = ("INFO check_consistency{read_only=false}: Verifying storage consistency.\n"
                "Error: invalid genesis system call: EVM system call to 0x0000510700000000000000000000000000000022 "
                "failed: StackUnderflow\nLocation:\n    crates/cli/commands/src/common.rs:177:13\n\nStack backtrace:\n"
                + "".join(f"  {i:2d}: <unknown>\n" for i in range(96)))
_RUST_PANIC = ("INFO reth init starting\nthread 'main' panicked at crates/chainspec/src/spec.rs:12:5:\n"
               "called `Option::unwrap()` on a `None` value\nstack backtrace:\n   0: rust_begin_unwind\n"
               "             at /rustc/abc/library/std/src/panicking.rs:665:5\n   1: reth::main\n"
               "note: Some details are omitted, run with `RUST_BACKTRACE=full` for a verbose backtrace.\n")
_GO_PANIC = ("INFO [11-29|13:09:54.843] Writing custom genesis block\n"
             "panic: runtime error: invalid memory address or nil pointer dereference\n"
             "[signal SIGSEGV: segmentation violation code=0x1 addr=0x0 pc=0x5a1b2c]\n\ngoroutine 1 [running]:\n"
             "github.com/ethereum/go-ethereum/core.(*Genesis).ToBlock(0x0)\n\t/go-ethereum/core/genesis.go:450 +0x1d\n"
             "main.main()\n\t/go-ethereum/cmd/geth/main.go:20 +0x25\n")
_DOTNET = ("Nethermind starting\nUnhandled exception. System.InvalidOperationException: genesis state root mismatch\n"
           "   at Nethermind.Init.Steps.LoadGenesisBlock.Load() in /src/Nethermind/LoadGenesisBlock.cs:line 81\n"
           "   at Nethermind.Runner.Program.Main(String[] args)\n")


@pytest.mark.parametrize("log", [_RETH_REPORT, _RUST_PANIC, _GO_PANIC, _DOTNET])
def test_a_client_exit_whose_last_words_precede_a_stack_trace_is_client_side(log):
    assert H.client_exited({"start_error": _TE, "client_log": log})


@pytest.mark.parametrize("ev", [
    {"start_error": _TE, "client_log": "  0: <unknown>\n  1: <unknown>\n"},               # a trace and nothing else
    {"start_error": _TE, "client_log": "INFO reth init starting\nINFO Opening storage\nINFO Verifying storage\n"},
    {"start_error": "timed out waiting for container startup", "client_log": _RETH_REPORT}])   # not an exit
def test_a_trace_alone_or_a_log_that_just_stops_is_still_not_client_side(ev):
    assert not H.client_exited(ev)


def test_mixed_setup_failures_stay_infra(monkeypatch, tmp_path):
    # A's client exited twice, B's setup failed twice for a host reason: the component is still an infra error
    _setup(monkeypatch, [({A: False, B: False}, {A: SETUP, B: SETUP}, {A: EXITED, B: TIMED_OUT}),
                         ({A: False, B: False}, {A: SETUP, B: SETUP}, {A: EXITED, B: TIMED_OUT})])
    with pytest.raises(HarnessError, match=r"1 test\(s\) failed at setup twice.*test_b"):
        H.score_hive(tmp_path, tmp_path, ENTRIES)


def test_client_exit_then_setup_ok_takes_rerun_verdict(monkeypatch, tmp_path):
    _setup(monkeypatch, [({A: True, B: False}, {B: SETUP}, {B: EXITED}), ({A: True, B: True}, {}, {})])
    r = H.score_hive(tmp_path, tmp_path, ENTRIES)
    assert r.score == 1.0 and "rlp_setup_client_exited" not in r.extra


def test_empty_rerun_is_infra(monkeypatch, tmp_path):
    _setup(monkeypatch, [({A: True, B: False}, {B: SETUP}, {B: EXITED}), ({}, {})])
    with pytest.raises(HarnessError, match="rerun produced no test results"):
        H.score_hive(tmp_path, tmp_path, ENTRIES)


def test_read_results_keeps_setup_evidence(tmp_path):
    """runner._read_results on what Hive really writes (gpt-5.6-terra builder-attribution-header replay): EEST's setup
    text hides Hive's reason, so it comes from the dev server's log by container id; the client log is read whole (its
    per-test offsets start after the output of a client that died starting up)."""
    from eip_bench.hive import runner as R
    sub = "go-ethereum_att-x"
    log = "Initializing database with genesis state...\nFatal: invalid genesis file: json: cannot unmarshal string\n"
    (tmp_path / sub).mkdir()
    (tmp_path / sub / "client-2d9ae9a2ffff.log").write_text(log)
    (tmp_path / sub / "client-77aa00bbffff.log").write_text("INFO Starting Geth\n")
    hive_log = tmp_path / "hive.log"
    hive_log.write_text(
        '\x1b[2mNov 23 07:22:39.730\x1b[0m \x1b[91mERR\x1b[0m API: could not start client \x1b[2mclient=\x1b[0m' + sub +
        ' \x1b[2mcontainer=\x1b[0m2d9ae9a2 \x1b[2merror=\x1b[0m"terminated unexpectedly"\n'
        'ERR API: could not start client client=' + sub + ' container=77aa00bb error="timed out waiting for container startup"\n')
    c = SimpleNamespace(results_root=tmp_path, client_suffix="-" + sub, log=hive_log)
    setup_text = ("Test setup failed.\n\nsingle_test_client.py:108: in client\n    assert client is not None, error_message\n"
                  "E   AssertionError: Unable to connect to the client container (" + sub + ") via Hive during test setup.\n")
    def case(name, cid, details):
        return {"name": name + c.client_suffix, "summaryResult": {"pass": False, "details": details},
                "clientInfo": {cid: {"id": cid, "logFile": f"{sub}/client-{cid}ffff.log",
                                     "logOffsets": {"begin": len(log), "end": len(log)}}} if cid else {}}
    C = "tests/x.py::test_c[fork_BenchFork-blockchain_test]"
    (tmp_path / "1-suite.json").write_text(json.dumps({"testCases": {
        "1": case(A, "2d9ae9a2", setup_text), "2": case(B, "77aa00bb", setup_text),
        "3": case(C, None, "Test failed.\nAssertionError: x")}}))
    failures, setup = {}, {}
    assert R._read_results(c, set(), failures, setup) == {A: False, B: False, C: False}
    assert set(setup) == {A, B}
    assert setup[A]["start_error"] == "terminated unexpectedly" and "Fatal: invalid genesis" in setup[A]["client_log"]
    assert H.client_exited(setup[A])
    assert setup[B]["start_error"].startswith("timed out") and not H.client_exited(setup[B])
    # a log path outside the results root is never read
    (tmp_path / "1-suite.json").write_text(json.dumps({"testCases": {"1": {
        "name": A, "summaryResult": {"pass": False, "details": setup_text},
        "clientInfo": {"2d9ae9a2": {"logFile": "../../etc/passwd"}}}}}))
    setup = {}
    R._read_results(c, set(), {}, setup)
    assert setup[A] == {"start_error": "terminated unexpectedly", "client_log": ""} and not H.client_exited(setup[A])
