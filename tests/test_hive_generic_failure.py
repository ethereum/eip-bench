"""Only failure in general is scored: no hidden test expects an exact exception, error message or error code.

Hive (hive_runner/generic_failure.py + EEST's --disable-strict-exception-matching), the devnet refusals (pair/refusal.py)
and the guard that no task brings exception regexes back. test_real_eest_engine_test_passes_any_refusal runs EEST's own
engine simulator logic (the code every task's EEST branch shares) against scripted client answers.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from eip_bench.config import SPECS_PY, TASKS
from eip_bench.hive import generic_failure as G
from eip_bench.hive import runner as R

PLUGIN = Path(G.__file__)


# ------------------------------------------------------------------------------------------- the consume command line
def _clients(tmp_path):
    return {"go-ethereum": R.CandidateClient("att-1", "img", 1, tmp_path, tmp_path),
            "nethermind": R.CandidateClient("att-2", "img", 1, tmp_path, tmp_path, client="nethermind"),
            "reth": R.CandidateClient("att-3", "img", 1, tmp_path, tmp_path, client="reth")}


def test_consume_turns_strict_exception_matching_off_for_the_client_under_test(tmp_path):
    """EEST matches --disable-strict-exception-matching as a substring of Hive's client name, `<client>_<nametag>`
    (Hive ClientDesignator.Name; build_candidate writes `client` + `nametag: <tag>`)."""
    for name, c in _clients(tmp_path).items():
        hive_name = f"{name}_{c.tag}"
        assert R.hive_client_name(c) == hive_name
        for sim in ("rlp", "engine", "enginex"):
            cmd = R.consume_command(c, sim)
            assert f"--disable-strict-exception-matching={hive_name}" in cmd
            assert "-p generic_failure" in cmd and "exc_overlay" not in cmd


def test_run_consume_mounts_the_plugin_and_no_exception_regexes(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(R, "ensure_consume_env", lambda: None)
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    monkeypatch.setattr(R, "_run", lambda cmd, **kw: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    (tmp_path / "res").mkdir()
    c = R.CandidateClient("t", "img", 1234, tmp_path / "st", tmp_path / "res", client="nethermind")
    R.run_consume(c, "engine", tmp_path, test_timeout=60)
    cmd = seen[-1]
    assert f"{PLUGIN}:/plug/generic_failure.py:ro" in cmd
    assert not any("EIPBENCH_HIVE_EXC" in a or "exc_overlay" in a for a in cmd)
    assert "--disable-strict-exception-matching=nethermind_t" in cmd[-1]


def test_no_task_brings_exception_regexes_back(task_release):
    """A per-task hive_exceptions.json (exception wordings) would mean an exact-error expectation: none exists."""
    assert not list(TASKS.rglob("hive_exceptions.json"))


# ------------------------------------------------------------------------------------------- the plugin, with stand-ins
def _payload(kind, h):
    return SimpleNamespace(params=(SimpleNamespace(block_hash=h),), error_code=-32602 if kind == "code" else None,
                           valid=lambda: kind == "valid")


def test_calls_are_matched_to_their_payload_by_object_not_by_hash():
    fx = SimpleNamespace(payloads=[_payload("valid", 1), _payload("invalid", 2), _payload("code", 3)])
    G._MUST_FAIL[:] = G.expectations(fx)
    try:
        assert G.expected_failure(fx.payloads[0].params) == (False, None)
        assert G.expected_failure(fx.payloads[1].params) == (True, None)
        assert G.expected_failure(fx.payloads[2].params) == (True, -32602)
        assert G.expected_failure((SimpleNamespace(block_hash=2),)) == (False, None)   # same hash, another payload
    finally:
        G._MUST_FAIL.clear()


def test_hook_turns_strict_matching_off_and_tracks_only_the_running_test():
    fx = SimpleNamespace(payloads=[_payload("invalid", 1)])
    item = SimpleNamespace(funcargs={"strict_exception_matching": True, "fixture": fx})
    hook = G.pytest_runtest_call(item)
    next(hook)
    assert item.funcargs["strict_exception_matching"] is False
    assert G.expected_failure(fx.payloads[0].params) == (True, None)
    hook.close()
    assert G._MUST_FAIL == []


class _RPCError(Exception):
    def __init__(self, code, message="", data=None):
        super().__init__(f"{code} {message}")
        self.code, self.message = int(code), message


class _Status(SimpleNamespace):
    def model_copy(self, update):
        return _Status(**{**self.__dict__, **update})


class _PayloadStatus:
    @staticmethod
    def model_construct(**kw):
        return _Status(**kw)


def _wrapped(answer):
    """A wrapped new_payload whose client gives `answer` (a status, or an exception to raise)."""
    def orig(self, *params, version):
        if isinstance(answer, Exception):
            raise answer
        return answer
    return G.refusing_new_payload(orig, JSONRPCError=_RPCError, PayloadStatus=_PayloadStatus, INVALID="INVALID",
                                  Undefined=lambda text: f"undefined: {text}")


def _send(kind, answer):
    fx = SimpleNamespace(payloads=[_payload(kind, 7)])
    G._MUST_FAIL[:] = G.expectations(fx)
    try:
        return _wrapped(answer)(None, *fx.payloads[0].params, version=4)
    finally:
        G._MUST_FAIL.clear()


def test_a_rejection_in_any_words_reaches_the_test_as_the_rejection_the_fixture_names():
    own_words = _Status(status="INVALID", validation_error="the candidate says no, in its own words")
    assert _send("invalid", own_words) is own_words      # INVALID kept: the strict-matching switch accepts its text
    r = _send("invalid", _Status(status="INVALID", validation_error=None))
    assert r.status == "INVALID" and r.validation_error.startswith("undefined: INVALID without")
    assert _send("invalid", _Status(status="INVALID_BLOCK_HASH", validation_error="bad hash")).status == "INVALID"
    r = _send("invalid", _RPCError(-32000, "whatever"))
    assert r.status == "INVALID" and "JSON-RPC error -32000: whatever" in r.validation_error
    for answer in (_RPCError(-38005, "unsupported fork"), _Status(status="INVALID", validation_error="out of order"),
                   _Status(status="INVALID", validation_error=None)):
        with pytest.raises(_RPCError) as e:
            _send("code", answer)
        assert e.value.code == -32602                     # the fixture's own code: the test accepts it
    same = _RPCError(-32602, "invalid params")
    with pytest.raises(_RPCError) as e:
        _send("code", same)
    assert e.value is same


def test_a_payload_that_should_fail_but_is_accepted_still_fails_and_valid_payloads_are_untouched():
    for st in ("VALID", "SYNCING", "ACCEPTED"):          # returned as is: the unchanged test fails these
        r = _Status(status=st, validation_error=None)
        assert _send("invalid", r) is r and _send("code", r) is r
    bad = _Status(status="INVALID", validation_error="bad block")
    assert _send("valid", bad) is bad
    err = _RPCError(-32602, "invalid params")
    with pytest.raises(_RPCError) as e:
        _send("valid", err)
    assert e.value is err


# ------------------------------------------------------------------------------------------- EEST's own engine logic
def _specs_python() -> Path | None:
    for p in (SPECS_PY, Path.home() / "eip-bench/vendor/execution-specs/.venv/bin/python"):
        if p.exists():
            return p
    return None


DRIVER = r'''
import importlib.util, json, sys
from types import SimpleNamespace
from execution_testing.base_types import Hash
from execution_testing.client_clis.clis.geth import GethExceptionMapper
from execution_testing.exceptions import EngineAPIError, TransactionException
from execution_testing.rpc import EngineRPC
from execution_testing.rpc.rpc_types import ForkchoiceUpdateResponse, JSONRPCResponse
from execution_testing.cli.pytest_commands.plugins.consume.simulators.helpers.rejected_blocks import BlockRejectionTracker
from execution_testing.cli.pytest_commands.plugins.consume.simulators.helpers.timing import TimingData
from execution_testing.cli.pytest_commands.plugins.consume.simulators.simulator_logic.test_via_engine import (
    test_blockchain_via_engine)

def payload(i, kind):
    return SimpleNamespace(params=(SimpleNamespace(block_hash=Hash(100 + i)),), new_payload_version=4, forkchoice_updated_version=3,
                           validation_error=None if kind == "valid" else TransactionException.INTRINSIC_GAS_TOO_LOW,
                           error_code=EngineAPIError.InvalidParams if kind == "code" else None, valid=lambda k=kind: k == "valid")

def answer(a):
    if a[0] == "error":
        return {"jsonrpc": "2.0", "id": 1, "error": {"code": a[1], "message": a[2]}}
    return {"jsonrpc": "2.0", "id": 1, "result": {"status": a[1], "latestValidHash": None, "validationError": a[2] if len(a) > 2 else None,
                                                  **(a[3] if len(a) > 3 else {})}}

FCU_EXTRA = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}

def engine(answers):
    e = EngineRPC.__new__(EngineRPC)
    e.response_validation_context = {"exception_mapper": GethExceptionMapper()}
    it = iter(answers)
    e.post_request = lambda *, request, **k: JSONRPCResponse.model_validate(answer(next(it)))
    ok = {"payloadStatus": {"status": "VALID", "latestValidHash": None, "validationError": None, **FCU_EXTRA}, "payloadId": None}
    fcu = lambda **k: ForkchoiceUpdateResponse.model_validate(ok, context=e.response_validation_context)
    e.forkchoice_updated_with_retry = e.forkchoice_updated = fcu
    return e

def run(kinds, answers, plugin=None):
    g = Hash(1)
    args = dict(timing_data=TimingData("total"), eth_rpc=SimpleNamespace(get_block_by_number=lambda n: {"hash": str(g)}),
                engine_rpc=engine(answers), client=SimpleNamespace(id="c1"), genesis_verified_clients=set(),
                block_rejection_tracker=BlockRejectionTracker(), strict_exception_matching=True,
                fixture=SimpleNamespace(payloads=[payload(i, k) for i, k in enumerate(kinds)]),
                genesis_header=SimpleNamespace(block_hash=g))
    hook = plugin.pytest_runtest_call(SimpleNamespace(funcargs=args)) if plugin else None
    if hook:
        next(hook)
    try:
        test_blockchain_via_engine(**args)
        return "pass"
    except Exception as ex:
        return f"fail: {ex}"[:160]
    finally:
        if hook:
            hook.close()

cases = json.loads(sys.argv[2])
before = {n: run(k, [tuple(a) for a in ans]) for n, (k, ans) in cases.items()}
spec = importlib.util.spec_from_file_location("generic_failure", sys.argv[1])
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)
plugin.install()
after = {n: run(k, [tuple(a) for a in ans], plugin) for n, (k, ans) in cases.items()}
print(json.dumps({"before": before, "after": after}))
'''

# name: (payload kinds, the client's newPayload answers, verdict with generic failure)
ENGINE_CASES = {
    "invalid, arbitrary message": (["invalid"], [["st", "INVALID", "the candidate says no, in its own words"]], True),
    "invalid, another exception's message": (["invalid"], [["st", "INVALID", "nonce too low: address 0xab, tx: 0 state: 1"]], True),
    "invalid, matching message": (["invalid"], [["st", "INVALID", "intrinsic gas too low: have 1, want 21000"]], True),
    "invalid, no validationError": (["invalid"], [["st", "INVALID"]], True),
    "invalid, INVALID_BLOCK_HASH": (["invalid"], [["st", "INVALID_BLOCK_HASH", "blockhash mismatch"]], True),
    "invalid, JSON-RPC error": (["invalid"], [["error", -32000, "whatever"]], True),
    "invalid, answered VALID": (["invalid"], [["st", "VALID"]], False),
    "invalid, answered SYNCING": (["invalid"], [["st", "SYNCING"]], False),
    "errorCode, that code": (["code"], [["error", -32602, "invalid params"]], True),
    "errorCode, another code": (["code"], [["error", -38005, "unsupported fork"]], True),
    "errorCode, INVALID": (["code"], [["st", "INVALID", "requests out of order"]], True),
    "errorCode, answered VALID": (["code"], [["st", "VALID"]], False),
    "valid, VALID": (["valid"], [["st", "VALID"]], True),
    "valid, INVALID": (["valid"], [["st", "INVALID", "bad block"]], False),
    "valid, JSON-RPC error": (["valid"], [["error", -32602, "invalid params"]], False),
    "valid, invalid in own words, valid": (["valid", "invalid", "valid"], [["st", "VALID"], ["st", "INVALID", "nope"], ["st", "VALID"]], True),
}


def test_real_eest_engine_test_passes_any_refusal():
    """EEST's test_blockchain_via_engine (strict, as consume runs it without the switch) fails a correct rejection
    worded differently from its mapper; with generic_failure every refusal passes and every acceptance still fails."""
    py = _specs_python()
    if py is None:
        pytest.skip("no execution-specs venv (vendor/execution-specs/.venv) on this host")
    cases = {n: (k, a) for n, (k, a, _) in ENGINE_CASES.items()}
    out = subprocess.run([str(py), "-I", "-c", DRIVER, str(PLUGIN), json.dumps(cases)], capture_output=True, text=True,
                         timeout=300, cwd="/")
    assert out.returncode == 0, out.stderr[-3000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res["before"]["invalid, arbitrary message"].startswith("fail: Undefined exception message")
    assert res["before"]["errorCode, INVALID"].startswith("fail: Client failed to raise expected Engine API error code")
    assert {n: v == "pass" for n, v in res["after"].items()} == {n: want for n, (_, _, want) in ENGINE_CASES.items()}, res["after"]


# name: (payload kinds, the client's newPayload answers, verdict with generic failure); answers carry reth's member
EXTRA_CASES = {
    "valid, VALID + inclusionListSatisfied": (["valid"], [["st", "VALID", None, {"inclusionListSatisfied": True}]], True),
    "invalid, INVALID + inclusionListSatisfied": (["invalid"], [["st", "INVALID", "bad block", {"inclusionListSatisfied": False}]],
                                                  True),
    "invalid, VALID + inclusionListSatisfied": (["invalid"], [["st", "VALID", None, {"inclusionListSatisfied": True}]], False),
    "valid, INVALID + inclusionListSatisfied": (["valid"], [["st", "INVALID", "bad block", {"inclusionListSatisfied": True}]],
                                                False),
}


def test_real_eest_engine_test_reads_responses_with_unknown_members():
    """reth's engine_newPayloadV6 / engine_forkchoiceUpdatedV5 answers carry `inclusionListSatisfied`, which EEST's
    response models forbid: every such answer failed, VALID or not. With generic_failure the members EEST knows decide,
    exactly as for an answer without it (forkchoiceUpdated answers carrying it too)."""
    py = _specs_python()
    if py is None:
        pytest.skip("no execution-specs venv (vendor/execution-specs/.venv) on this host")
    cases = {n: (k, a) for n, (k, a, _) in EXTRA_CASES.items()}
    out = subprocess.run([str(py), "-I", "-c", DRIVER, str(PLUGIN), json.dumps(cases),
                          json.dumps({"inclusionListSatisfied": True})], capture_output=True, text=True, timeout=300, cwd="/")
    assert out.returncode == 0, out.stderr[-3000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert all("extra_forbidden" in v or "Extra inputs" in v for v in res["before"].values()), res["before"]
    assert {n: v == "pass" for n, v in res["after"].items()} == {n: want for n, (_, _, want) in EXTRA_CASES.items()}, res["after"]


# ------------------------------------------------------------------------------------------- devnet refusals
def test_pair_refusal_is_any_error_or_a_rejecting_status():
    from eip_bench.devnet.cluster import RPCError
    from eip_bench.devnet.refusal import refusal

    def answer(x):
        def call(*a, **k):
            if isinstance(x, Exception):
                raise x
            return x
        return call
    for code in (-38003, -32602, -38005, -32000, 400, None):
        how, _ = refusal(answer(RPCError("engine_forkchoiceUpdatedV4", {"code": code, "message": "any words"})))
        assert how == f"error {code}"
    assert refusal(answer({"status": "INVALID", "validationError": None}))[0] == "INVALID"
    assert refusal(answer({"status": "INVALID_BLOCK_HASH"}))[0] == "INVALID_BLOCK_HASH"
    assert refusal(answer({"payloadStatus": {"status": "INVALID"}, "payloadId": None}))[0] == "INVALID"
    for ok in ({"payloadStatus": {"status": "VALID"}, "payloadId": "0x01"}, {"status": "VALID"}, {"status": "SYNCING"},
               {"data": {"active_count": "3"}}, "0x"):
        assert refusal(answer(ok)) == (None, ok)


def test_a_withdrawal_cap_check_passes_on_any_error_code(monkeypatch):
    """x1's attributes check (was: exactly -38003): a client that refuses with another code or INVALID passes; one that
    accepts the attributes fails."""
    from eip_bench.devnet import scenarios as S
    from eip_bench.devnet.cluster import RPCError
    S.load_task("withdrawal-batch-cap")
    fn = S.SCENARIOS["x1_geth_rejects_oversize_or_duplicate_attributes"].fn

    def ctx(answer):
        def engine(method, *params):
            if isinstance(answer, Exception):
                raise answer
            return answer
        d = SimpleNamespace(el_rpc=lambda *a: {"timestamp": hex(20_000), "hash": "0x" + "ab" * 32}, engine=engine)
        return SimpleNamespace(d=d, sched=SimpleNamespace(benchfork_time=15_000, slot_of=lambda ts: ts // 12))
    assert "refused" in fn(ctx(RPCError("engine_forkchoiceUpdatedV4", {"code": -32602, "message": "bad attributes"})))
    assert "refused" in fn(ctx({"payloadStatus": {"status": "INVALID"}, "payloadId": None}))
    with pytest.raises(S.Fail, match="accepted"):
        fn(ctx({"payloadStatus": {"status": "VALID"}, "payloadId": "0x01"}))
