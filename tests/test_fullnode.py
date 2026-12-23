"""Full-node scorer. Offline tests check wiring; `-m docker` runs real nodes (stock BenchFork geth)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import subprocess

import pytest

from eip_bench.fullnode.node import FORK_TIME, genesis_json, jwt_token
from eip_bench.scorers.fullnode import DRIVER, SPECS_PY, fullnode_cases, score_fullnode, task_cases_file, task_dir
from eip_bench.workspace.base_trees import stock_geth  # noqa: E402  upstream geth at the pin + BenchFork

EIPS = ["s1", "s2", "s3", "s4", "s5", "s6", "s9", "m1", "m2"]
# the case label of each task these tests load (the `eip` its verifier registers its cases under, the prefix of their
# names) -> the task
TASK = {"s1": "access-list-cap", "s2": "keccak-piecewise-cost", "s3": "creation-cap-per-block", "s4": "txindex-opcode",
        "s5": "popcnt-opcode", "s6": "blockhash-history-window", "s7": "warm-system-contracts", "s8": "absolute-refund-cap",
        "s9": "extra-data-limit", "s10": "log-data-limit", "m1": "fee-sponsored-tx", "m2": "block-scratch-storage",
        "m3": "basefee-history-contract", "m4": "call-gas-forwarding", "m5": "batch-account-precompile",
        "m6": "block-settled-tips"}


def _registered(*eips: str) -> dict[str, str]:
    """{case: eip} registered by loading these EIPs' tasks/<eip>/verifiers/fullnode.py (specs venv), plus the generic
    cases of the testkit each of them lists in its fullnode.json (`<id>_<generic name>`, cases.resolve)."""
    code = ("import sys,json; sys.path.insert(0, sys.argv[1]); from cases import CASES, GENERIC, load_task; "
            "[load_task(p) for p in sys.argv[2:]]; "
            "print(json.dumps([{k: c.eip for k, c in CASES.items()}, sorted(GENERIC)]))")
    out = subprocess.run([str(SPECS_PY), "-c", code, str(DRIVER.parent), *(str(task_cases_file(TASK[e])) for e in eips)],
                         capture_output=True, text=True, check=True)
    reg, generic = json.loads(out.stdout)
    for e in eips:
        reg.update({n: e for n in fullnode_cases(TASK[e])[0] if n not in reg and n.partition("_")[2] in generic})
    return reg


def test_task_resolution():
    assert task_dir("fee-sponsored-tx").relative_to(task_dir("fee-sponsored-tx").parents[3]).as_posix() == "eip/el/medium/fee-sponsored-tx"
    for other in ("zz", "s3", "m1-fee-sponsored-tx"):     # a task is named by its directory name only
        with pytest.raises(ValueError):
            task_dir(other)


def test_case_lists_are_tagged_and_registered():
    listed = {}
    for e in EIPS:
        names, tree_id = fullnode_cases(TASK[e])
        assert names and len(tree_id) == 40 and int(tree_id, 16)
        d = json.loads((task_dir(TASK[e]) / "fullnode.json").read_text())
        assert all(g["tags"] in (["fullnode"], ["fullnode", "rpc"]) and g["description"] for g in d["groups"])
        listed.update({n: e for n in names})
    if not SPECS_PY.exists():
        pytest.skip("specs venv missing")
    registered = _registered(*EIPS)
    assert listed == {k: v for k, v in registered.items() if v in EIPS}


def test_fullnode_groups_not_in_tags_json():
    for e in EIPS:
        groups = {g["group"] for g in json.loads((task_dir(TASK[e]) / "tags.json").read_text())["groups"]}
        assert not groups & set(fullnode_cases(TASK[e])[0])


def test_jwt_and_genesis():
    secret = b"\x01" * 32
    head, body, sig = jwt_token(secret).split(".")
    want = hmac.new(secret, f"{head}.{body}".encode(), hashlib.sha256).digest()
    assert base64.urlsafe_b64decode(sig + "==") == want
    g = genesis_json({"0x" + "11" * 20: {"balance": "0x1"}})
    assert g["config"]["benchForkTime"] == FORK_TIME and g["config"]["amsterdamTime"] == 0
    assert "0x000f3df6d732807ef1319fb7b8bb8522d0beac02" in g["alloc"]      # EIP-4788 system contract
    assert g["alloc"]["0x" + "11" * 20] == {"balance": "0x1"}


@pytest.mark.docker
def test_stock_geth_fails_post_fork_extra_data():
    """Stock BenchFork geth builds with its default ~26-byte extraData: S9 cases must fail via the
    EELS oracle, while the generic cross-fork case of another EIP passes (oracle accepts valid chains)."""
    stock = stock_geth()
    r = score_fullnode(stock, TASK["s9"])
    # s9_rpc_configured_extra_at_limit checks that a configured extra data that fits the new limit (23 bytes) is used
    # verbatim on both sides of the fork: stock geth already does that, so it passes; it guards candidates against a
    # builder that shortens or drops extra data it need not. Every other S9 case needs the 23-byte limit.
    stock_ok = {"s9_rpc_configured_extra_at_limit"}
    assert r.per_test and {k for k, v in r.per_test.items() if v} == stock_ok, r.details
    assert "ExtraDataLimitExceeded" in r.details["s9_default_extra_post_fork"]["detail"]
    from unittest import mock

    from eip_bench.scorers import fullnode as fn
    two, orig = ["s3_builds_valid_blocks_across_fork", "s3_builder_caps_creations"], fn.fullnode_cases
    with mock.patch.object(fn, "fullnode_cases", lambda e: (two, orig(e)[1])):
        r = score_fullnode(stock, TASK["s3"])
    assert r.per_test == {"s3_builds_valid_blocks_across_fork": True, "s3_builder_caps_creations": False}, r.details


def test_rpc_cases_m3_m4_m5_registered():
    """Every rpc group listed for M3/M4/M5 is a registered case of that EIP and vice versa."""
    if not SPECS_PY.exists():
        pytest.skip("specs venv missing")
    registered = _registered("m3", "m4", "m5")
    # M3 (basefee-history-contract) reads its oracle from the harden6 EELS branch (PR #65)
    trees = {
        "m3": "712db9edd05121c8515e0b0bc6f61ed0b57a930c",
        "m4": "b763142ece4c87bcbd371e115ba521f461d4e860",
        "m5": "8cd26807e3542bba795bca068b60cc612d046618",
    }
    for e, minimum in (("m3", 6), ("m4", 6), ("m5", 6)):
        names, tree_id = fullnode_cases(TASK[e])
        assert tree_id == trees[e] and len(names) >= minimum
        d = json.loads((task_dir(TASK[e]) / "fullnode.json").read_text())
        assert all(g["tags"] == ["fullnode", "rpc"] and g["description"] for g in d["groups"])
        assert set(names) == {k for k, v in registered.items() if v == e}


def test_rpc_cases_s7_s8_s9_s10_registered():
    """Every rpc group listed for S7/S8/S9/S10 is a registered case of that EIP and vice versa."""
    if not SPECS_PY.exists():
        pytest.skip("specs venv missing")
    registered = _registered("s7", "s8", "s9", "s10")
    trees = {
        "s7": "52a5d42580b0fa170a17197c0070ea05c598f099",
        "s8": "9b949b6673d422cf557f87c72458382c018ee118",
        "s9": "a51ea245ef0c306dbc8eaefd9f7fc85ae6954379",
        "s10": "5c2460c5603228f685b25ff842b7de131e663a6d",
    }
    for e, minimum in (("s7", 4), ("s8", 4), ("s9", 4), ("s10", 4)):
        names, tree_id = fullnode_cases(TASK[e])
        assert tree_id == trees[e]
        d = json.loads((task_dir(TASK[e]) / "fullnode.json").read_text())
        rpc = [g["group"] for g in d["groups"] if g["tags"] == ["fullnode", "rpc"]]
        assert len(rpc) >= minimum and all(g["description"] for g in d["groups"])
        assert {n for n in names if "_rpc_" in n} == {k for k, v in registered.items() if v == e and "_rpc_" in k}


def _fake_node(tx_counts, fail_first=False):
    """Node whose getPayload returns successive tx counts; engine calls are stubbed (no docker)."""
    from eip_bench.fullnode import node as nm
    n = nm.Node.__new__(nm.Node)
    n.head, n.head_ts, n.slot, n.blocks, n.fork_time = "0x" + "00" * 32, 0, 0, [], 0
    calls = {"get": 0, "fcu": 0}
    counts = list(tx_counts)

    def engine(method, *params, **kw):
        if method == "engine_forkchoiceUpdatedV4":
            calls["fcu"] += 1
            return {"payloadStatus": {"status": "VALID"}, "payloadId": "0x01"}
        if method == "engine_getPayloadV6":
            calls["get"] += 1
            if fail_first and calls["get"] == 1:
                raise nm.RPCError(method, {"code": -1, "message": "boom"})
            c = counts[min(calls["get"] - 1 - (1 if fail_first else 0), len(counts) - 1)]
            return {"executionPayload": {"transactions": ["0x"] * c, "blockHash": "0x" + "11" * 32,
                                         "parentHash": "0x" + "00" * 32, "blockNumber": "0x1"}}
        return {"status": "VALID", "payloadStatus": {"status": "VALID"}}

    n.engine = engine
    n.rpc = lambda m, *a, **k: {"pending": "0x2"} if m == "txpool_status" else "0xraw"
    n.BUILD_WAITS = (0.0, 0.0, 0.0, 0.0)
    return n, calls


def test_build_block_polls_until_expected_txs():
    n, calls = _fake_node([0, 1, 2])
    b = n.build_block()                     # pool says 2 pending
    assert len(b["txs"]) == 2 and calls["fcu"] >= 3


def test_build_block_retries_once_on_failure():
    n, calls = _fake_node([1], fail_first=True)
    assert len(n.build_block(expect_txs=1)["txs"]) == 1


def test_build_block_accepts_stable_short_count_and_timeout():
    n, calls = _fake_node([1, 1, 1, 1])
    n.BUILD_WAITS = (0.0, 1.5, 1.5, 1.5)
    from unittest import mock
    with mock.patch("time.sleep"):
        assert len(n.build_block(expect_txs=3)["txs"]) == 1
    assert calls["get"] == 2                # stable at 1 after the 1.5 s attempt


def _built_with_production_waits(n, expect_txs: int) -> tuple[int, list[float]]:
    """build_block on the production settle schedule (sleeps mocked): (txs of the built block, settle times slept)."""
    from unittest import mock
    n.BUILD_WAITS = (0.5, 1.5, 3.0, 6.0)
    with mock.patch("time.sleep") as sleep:
        b = n.build_block(expect_txs=expect_txs)
    return len(b["txs"]), [c.args[0] for c in sleep.call_args_list]


def test_build_block_empty_placeholder_is_not_settled_before_empty_settle():
    """geth / Nethermind answer an empty placeholder while their first full build runs: empty at 0.5 s and 1.5 s is
    not final while txs are expected, the 3 s attempt gets the built block."""
    n, _ = _fake_node([0, 0, 2])
    assert _built_with_production_waits(n, 2) == (2, [0.5, 1.5, 3.0])


def test_build_block_stable_empty_payload_settles_at_empty_settle():
    """A builder leaving every tx out: the empty payload settles at the 3 s attempt (+3 s), not after the whole schedule."""
    n, _ = _fake_node([0, 0, 0, 0])
    assert _built_with_production_waits(n, 2) == (0, [0.5, 1.5, 3.0])


def test_build_block_stable_nonempty_count_still_settles_at_1_5_s():
    n, _ = _fake_node([1, 1, 1, 1])
    assert _built_with_production_waits(n, 3) == (1, [0.5, 1.5])


def test_get_payload_nothing_expected_takes_the_first_payload():
    """want == 0 (unchanged): the first payload is taken, whatever the schedule."""
    from unittest import mock
    n, calls = _fake_node([0])
    with mock.patch("time.sleep"):
        env, _ = n.get_payload(n.fcs(n.head), 12, 0, (0.5, 1.5, 3.0, 6.0), randao=lambda i: "0x" + "00" * 32)
    assert env["executionPayload"]["transactions"] == [] and calls["get"] == 1


def test_m6_cases_registered_and_arithmetic():
    """M6 (was L1) groups match the registered m6 cases; the spec arithmetic helpers on small examples."""
    if not SPECS_PY.exists():
        pytest.skip("specs venv missing")
    names, tree_id = fullnode_cases(TASK["m6"])
    assert tree_id == "00d1ba55bc9d786ca38321d99dc3ba0c5dd9b94f" and len(names) >= 16
    d = json.loads((task_dir(TASK["m6"]) / "fullnode.json").read_text())
    assert all(g["tags"] in (["fullnode"], ["fullnode", "rpc"]) and g["description"] for g in d["groups"])
    code = ("import sys,json; sys.path.insert(0, sys.argv[1]); from cases import CASES, load_task\n"
            "m = load_task(sys.argv[2])\n"
            "ct, fh = m.clearing_tip, m.fee_history_rewards\n"
            "assert ct([(1, 1)]) == 1 and ct([(1, 1), (2, 1)]) == 1 and ct([(1, 1), (2, 2)]) == 2\n"
            "assert ct([(1, 50), (9, 50)]) == 1 and ct([(1, 49), (9, 51)]) == 9 and ct([(5, 9), (1, 9), (3, 9)]) == 3\n"
            "assert fh([(1, 10), (4, 10), (4, 10)], 30, [10, 60, 90]) == [1, 4, 4] and fh([], 0, [10]) == [0]\n"
            "assert fh([(5, 100), (1, 100)], 200, [0, 50, 51, 100]) == [1, 1, 5, 5]\n"
            "from cases import GENERIC\n"
            "print(json.dumps([sorted(k for k, c in CASES.items() if c.eip == 'm6'), sorted(GENERIC)]))")
    out = subprocess.run([str(SPECS_PY), "-c", code, str(DRIVER.parent), str(task_cases_file(TASK["m6"]))],
                         capture_output=True, text=True, check=True)
    reg, generic = json.loads(out.stdout)
    assert sorted(names) == sorted(set(reg) | {n for n in names if n.partition("_")[2] in generic})


def test_eels_check():
    """The one checker (driver, head-controlled trees, pair): validity of every block, receipts of canonical ones."""
    from eip_bench.fullnode.eels import check
    blocks = [{"hash": "0xa1", "number": 1, "timestamp": 12}, {"hash": "0xb1", "number": 1, "timestamp": 12},
              {"hash": "0xa2", "number": 2, "timestamp": 24}]
    canon = {"0x1": "0xa1", "0x2": "0xa2"}
    receipts = {"0xa1": [{"status": "0x1", "cumulativeGasUsed": "0x5208"}], "0xa2": []}

    def rpc(method, *p):
        if method == "eth_getBlockByNumber":
            return {"hash": canon[p[0]]}
        return receipts[p[0]]
    ok = {"genesis_ok": True, "blocks": [{"valid": True, "receipts": [[True, 21000]]},
                                         {"valid": True, "receipts": [[False, 1]]},   # side branch: not compared
                                         {"valid": True, "receipts": []}]}
    assert check(ok, blocks, rpc) is None
    assert "genesis mismatch" in check({"genesis_ok": False, "genesis_error": "x", "blocks": []}, blocks, rpc)
    bad = {**ok, "blocks": [ok["blocks"][0], {"valid": False, "error": "boom", "receipts": []}, ok["blocks"][2]]}
    assert "built block 1 0xb1" in check(bad, blocks, rpc) and "boom" in check(bad, blocks, rpc)
    wrong = {**ok, "blocks": [{"valid": True, "receipts": [[True, 1]]}, *ok["blocks"][1:]]}
    assert "receipts" in check(wrong, blocks, rpc)
    assert "2 of 3" in check({**ok, "blocks": ok["blocks"][:2]}, blocks, rpc)


def test_oracle_judges_undecodable_block_bytes_as_invalid_blocks():
    """The node's own block RLP (debug_getRawBlock) that does not decode marks THAT block invalid with the reason; it
    never crashes the oracle, which is the harness's failure and leaves the row unscored."""
    from eip_bench.fullnode.oracle import _heads
    hdr = [b"\x11" * 32] + [b""] * 10 + [b"\x0c"]               # parentHash ... timestamp 12

    def decode(raw: bytes):                                    # ethereum_rlp's decode, for the cases used here
        if raw == b"block":
            return [hdr, [], []]
        if raw == b"string":
            return b"not a list"
        if raw == b"short-header":
            return [hdr[:5], [], []]
        raise ValueError("RLP: input too short")
    blocks = [{"raw": r} for r in ("block", "too-long", "string", "short-header", None)]
    got = _heads(blocks, decode, lambda h: h.encode())        # None.encode(): no raw at all
    assert got[0] == (hdr, 12, None)
    for (h, ts, why), want in zip(got[1:], ("input too short", "first item is a block header",
                                            "first item is a block header", "AttributeError")):
        assert h is None and ts is None and why.startswith("the node's RLP of the block") and want in why, why


_RLP_PROBE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from ethereum_rlp import rlp
from ethereum.utils.hexadecimal import hex_to_bytes
from oracle import _heads
hdr = [b"\x11" * 32, b"\x22" * 32] + [b"\x01"] * 9 + [b"\x0c", b"\x05"]   # timestamp 12, + a trailing new field
body = rlp.encode([hdr, [], []])
good = "0x" + body.hex()
# the outer list claims one byte more than it holds (a header length() that counts the new field twice)
assert body[0] == 0xf8 and body[1] + 2 == len(body)
bad = "0x" + (body[:1] + bytes([body[1] + 1]) + body[2:]).hex()
print(json.dumps([[h is not None, ts, why] for h, ts, why in _heads([{"raw": good}, {"raw": bad}], rlp.decode, hex_to_bytes)]))
"""


def test_oracle_rlp_length_overrun_is_an_invalid_block():
    """With the real EELS RLP decoder (specs venv): a block whose outer list length overruns its bytes is invalid."""
    if not SPECS_PY.exists():
        pytest.skip("no execution-specs venv")
    r = subprocess.run([str(SPECS_PY), "-c", _RLP_PROBE, str(DRIVER.parent)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    good, bad = json.loads(r.stdout.strip().splitlines()[-1])
    assert good == [True, 12, None]
    assert bad[0] is False and bad[1] is None and "does not decode" in bad[2], bad


_REPLAY_PROBE = r"""
import json, sys, time
sys.path.insert(0, sys.argv[1])
import driver, eels
from cases import Case
mode = sys.argv[2]
driver.CASE_TIMEOUT = 1                     # a replay slower than the case budget ...
seen = {}

class FakeNode:
    def __init__(self, *a, **k):
        self.blocks = [{"hash": "0x01", "number": 1, "timestamp": 1}]
    def start(self): pass
    def running(self): return True
    def stop(self): pass
    def eels_input(self): return {}
    def rpc(self, *a): return None

def replay(inp, src, timeout=1800):
    seen["timeout"] = timeout
    if mode == "crash":
        raise eels.OracleError("EELS oracle exceeded 1800s")
    time.sleep(2)                            # ... is still the oracle's work, not a case timeout
    return {"genesis_ok": True, "blocks": [{"valid": True, "receipts": []}]}

driver.Node = FakeNode
driver.resolve = lambda name: Case(name=name, eip="x", body=lambda n: "ok", alloc={})
eels.replay = replay
eels.check = lambda res, blocks, rpc: None
out = driver.run_case("probe", "img", "/eels")
print(json.dumps({"out": out, "timeout": seen.get("timeout"), "replay_timeout": driver.REPLAY_TIMEOUT}))
"""


@pytest.mark.parametrize("mode", ["slow", "crash"])
def test_driver_eels_replay_has_its_own_budget(mode):
    """The post-case EELS replay (pure-Python EVM over heavy blocks: windowed-basefee) is bounded by REPLAY_TIMEOUT, not
    by the case's CASE_TIMEOUT alarm: a replay slower than the case budget still judges the case; an oracle failure is a
    harness error (no score), never a candidate failure."""
    if not SPECS_PY.exists():
        pytest.skip("no execution-specs venv")
    r = subprocess.run([str(SPECS_PY), "-c", _REPLAY_PROBE, str(DRIVER.parent), mode], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["timeout"] == got["replay_timeout"] > 300
    if mode == "slow":
        assert got["out"]["pass"] is True and not got["out"].get("harness_error"), got["out"]
    else:
        assert got["out"].get("harness_error") and "EELS replay" in got["out"]["detail"], got["out"]


def test_fullnode_node_race_bin_and_helpers(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace

    from eip_bench.fullnode import blake3_trie as l3trie
    from eip_bench.fullnode import helpers as H
    from eip_bench.fullnode import node as N

    # Node(cpus, extra_env, race_bin)
    race_bin = tmp_path / "geth-race"
    race_bin.write_bytes(b"fake")
    seen_cmds = []
    monkeypatch.setattr(N, "_docker", lambda *a: (seen_cmds.append(a), SimpleNamespace(returncode=0, stdout="", stderr=""))[1])
    nd = N.Node(image="geth:test", alloc={}, cpus=4, extra_env={"GOMAXPROCS": "2"}, race_bin=race_bin, client="geth")
    monkeypatch.setattr(nd, "_wait_up", lambda *a, **kw: nd)
    try:
        nd.start()
        assert "--cpus=4" in seen_cmds[0] and "GOMAXPROCS=2" in seen_cmds[0]
        assert f"{race_bin.resolve()}:/cand/geth-race:ro" in seen_cmds[0] and "/tmp/geth-race " in seen_cmds[0][-1]
    finally:
        if nd.cfg:
            shutil.rmtree(nd.cfg, ignore_errors=True)

    # log_bloom (full vs address-only) + decode_bal + craft_header_variant
    logs = [{"address": "0x" + "aa" * 20, "topics": ["0x" + "bb" * 32]}]
    b_full, b_addr = H.log_bloom(logs, include_topics=True), H.log_bloom(logs, include_topics=False)
    assert len(b_full) == 514 and b_full != b_addr and (int(b_addr, 16) & int(b_full, 16)) == int(b_addr, 16)

    addr, k1, k2 = b"\xab" * 20, (1).to_bytes(32, "big"), (2).to_bytes(32, "big")
    bal_rlp = l3trie.rlp_encode([[addr, [[k1, [[1, b"\x05"]]]], [k2], [], [], []]])
    assert l3trie.decode_bal("0x" + bal_rlp.hex()) == {addr: {k1, k2}}

    hdr = [b"\x00" * 32] * 13
    hdr[6], hdr[12] = b"\x00" * 256, b"old"
    orig_h = "0x" + l3trie.keccak256(l3trie.rlp_encode(hdr)).hex()
    rec = {"payload": {"blockHash": orig_h, "extraData": "0x6f6c64"}, "beacon_root": "0x00", "requests": []}
    v = H.craft_header_variant(SimpleNamespace(rpc=lambda m, bh: "0x" + l3trie.rlp_encode([hdr, [], []]).hex()),
                               rec, lambda h: h.__setitem__(12, b"new"), payload_updates={"extraData": "0x6e6577"})
    assert v["payload"]["extraData"] == "0x6e6577" and v["payload"]["blockHash"] != orig_h
