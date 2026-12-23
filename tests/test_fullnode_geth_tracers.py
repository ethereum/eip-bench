"""geth's derived tracers rebuilt from portable traces (fullnode/geth_tracers.py) and the Nethermind role that answers
them, and eth_createAccessList, as geth does (2026-12-10: every Nethermind row failed these cases on stock RPC
behaviour: no flatCallTracer / keccak256PreimageTracer / erc7562Tracer / muxTracer, and EIP-7981's empty access list)."""
from __future__ import annotations

from eip_bench.fullnode import geth_tracers as G
from eip_bench.fullnode import node as nm
from eip_bench.fullnode import node_role as R
from eip_bench.fullnode.blake3_trie import keccak256

A, B, C, E = ("0x" + c * 40 for c in "abce")
PRE = "0x" + "00" * 19 + "02"          # SHA256 precompile


def _frame():
    return {"type": "CALL", "from": A, "to": B, "gas": "0x100000", "gasUsed": "0x5000", "input": "0x1234",
            "value": "0x0", "calls": [
                {"type": "STATICCALL", "from": B, "to": PRE, "gas": "0x100", "gasUsed": "0x40", "input": "0x"},
                {"type": "EXTCALL", "from": B, "to": C, "gas": "0x1000", "gasUsed": "0x300", "input": "0xaa",
                 "output": "0x01", "value": "0x0"},
                {"type": "CREATE2", "from": B, "to": E, "gas": "0x9000", "gasUsed": "0x800", "input": "0x6000",
                 "output": "0x00", "value": "0x5", "error": "execution reverted"}]}


def test_flat_call_tracer_from_call_frames():
    ctx = {"blockHash": "0x" + "11" * 32, "blockNumber": "0x7", "transactionHash": "0x" + "22" * 32,
           "transactionPosition": "0x1"}
    flat = G.flat_calls(_frame(), ctx)
    assert [f["type"] for f in flat] == ["call", "call", "create"]           # the precompile frame is left out
    assert [f["traceAddress"] for f in flat] == [[], [0], [1]] and flat[0]["subtraces"] == 2
    assert flat[1]["action"]["callType"] == "extcall" and flat[1]["action"]["to"] == C
    assert flat[2]["action"]["creationMethod"] == "create2" and flat[2]["result"]["address"] == E
    assert flat[2]["error"] == "execution reverted"                          # a revert keeps its result
    assert flat[0]["blockNumber"] == 7 and flat[0]["transactionPosition"] == 1
    assert len(G.flat_calls(_frame(), ctx, include_precompiles=True)) == 4
    oog = dict(_frame(), error="out of gas", calls=[])
    assert "result" not in G.flat_calls(oog)[0]


def _w(x: int) -> str:
    return hex(x)


def test_keccak_preimages_from_struct_logs():
    pre = b"eip-bench-preimage"
    mem = ["0x" + pre.ljust(32, b"\0").hex(), "0x" + "00" * 32]
    logs = [{"op": "PUSH1", "depth": 1, "stack": []},
            {"op": "KECCAK256", "depth": 1, "stack": [_w(len(pre)), _w(0)], "memory": mem}]
    assert G.keccak_preimages(logs) == {"0x" + keccak256(pre).hex(): "0x" + pre.hex()}
    # past the end of memory reads zeros, as the EVM does
    out = G.keccak_preimages([{"op": "SHA3", "stack": [_w(4), _w(62)], "memory": mem}])
    assert list(out.values()) == ["0x" + "00" * 4]


def test_erc7562_frames_from_call_frames_and_struct_logs():
    s = lambda *x: [_w(v) for v in x]  # noqa: E731   (bottom first: the last value is the top)
    logs = [
        {"op": "SLOAD", "depth": 1, "gas": 900, "gasCost": 2100, "stack": s(1)},
        {"op": "POP", "depth": 1, "gas": 800, "gasCost": 2, "stack": s(0x77)},          # the loaded value on top
        {"op": "SSTORE", "depth": 1, "gas": 700, "gasCost": 100, "stack": s(9, 2)},
        {"op": "TSTORE", "depth": 1, "gas": 600, "gasCost": 100, "stack": s(1, 3)},
        {"op": "TLOAD", "depth": 1, "gas": 500, "gasCost": 100, "stack": s(3)},
        {"op": "STATICCALL", "depth": 1, "gas": 400, "gasCost": 100, "stack": s(0, 0, 0, 0, int(PRE, 16), 50)},
        {"op": "EXTCALL", "depth": 1, "gas": 300, "gasCost": 100, "stack": s(0, 0, 0, int(C, 16))},
        {"op": "SLOAD", "depth": 2, "gas": 200, "gasCost": 2100, "stack": s(5)},          # inside C's frame
        {"op": "STOP", "depth": 2, "gas": 100, "gasCost": 0, "stack": s(0)},
        {"op": "EXTCODESIZE", "depth": 1, "gas": 90, "gasCost": 100, "stack": s(int(E, 16))},
        {"op": "PUSH1", "depth": 1, "gas": 80, "gasCost": 3, "stack": s(0)},
    ]
    frame = _frame()
    frame["calls"] = frame["calls"][1:2]               # this client's callTracer left the precompile frame out
    out = G.erc7562(frame, logs, lambda a: {C: 31, E: 7}.get(a, 0))
    acc = out["accessedSlots"]
    slot = lambda i: "0x" + i.to_bytes(32, "big").hex()  # noqa: E731
    assert acc["reads"] == {slot(1): [slot(0x77)]} and acc["writes"] == {slot(2): 1}
    assert acc["transientReads"] == {slot(3): 1} and acc["transientWrites"] == {slot(3): 1}
    assert out["contractSize"] == {C: {"contractSize": 31, "opcode": 0xF8}, E: {"contractSize": 7, "opcode": 0x3B}}
    assert out["extCodeAccessInfo"] == [E] and out["outOfGas"] is True
    assert out["usedOpcodes"]["0x54"] == 1 and "0x60" not in out["usedOpcodes"]   # PUSH1 is in geth's ignore list
    (child,) = out["calls"]
    assert child["to"] == C and child["accessedSlots"]["reads"] == {slot(5): [slot(0)]}
    assert "calls" not in child and out["type"] == "CALL"


class _FakeNode:
    def __init__(self, answers):
        self.http, self.answers, self.calls = "http://x", answers, []

    def _call(self, url, method, params, headers, timeout):
        self.calls.append((method, params))
        return self.answers(method, params)


def test_nethermind_create_access_list_is_gethlike():
    r = R.role("nethermind")
    call = {"from": A, "to": B, "data": "0x"}
    red = r.request("eth_createAccessList", [call, "latest"], None)
    assert isinstance(red, R.Redirect) and red.method == "eth_createAccessList"
    assert red.params == [call, "latest", None, False]                       # optimize=false
    got = red.convert({"accessList": [{"address": A, "storageKeys": []}, {"address": B, "storageKeys": ["0x01"]},
                                      {"address": B.upper().replace("0X", "0x"), "storageKeys": []},
                                      {"address": C, "storageKeys": []}], "gasUsed": "0x1"})
    assert got["accessList"] == [{"address": B, "storageKeys": ["0x01"]}, {"address": C, "storageKeys": []}]
    # a creation leaves out the address it creates (sender nonce from the node)
    node = _FakeNode(lambda m, p: "0x0")
    red = r.request("eth_createAccessList", [{"from": A, "data": "0x00"}], node)
    created = "0x" + keccak256(bytes.fromhex("d694" + A[2:] + "80"))[12:].hex()
    out = red.convert({"accessList": [{"address": created, "storageKeys": []}]})
    assert out["accessList"] == []
    assert R.role("geth").request("eth_createAccessList", [call]) == [call]


def test_nethermind_derived_tracers_go_through_its_own_tracers():
    r = R.role("nethermind")
    tx = "0x" + "33" * 32
    frame = _frame()

    def answers(m, p):
        if m == "debug_traceTransaction" and p[1].get("tracer") == "callTracer":
            return frame
        if m == "debug_traceTransaction":
            return {"structLogs": [{"op": "STOP", "depth": 1, "stack": []}]}
        if m == "eth_getTransactionByHash":
            return {"blockHash": "0x" + "11" * 32, "blockNumber": "0x3", "transactionIndex": "0x0"}
        if m == "eth_getCode":
            return "0x6000"
        raise AssertionError((m, p))
    node = _FakeNode(answers)
    red = r.request("debug_traceTransaction", [tx, {"tracer": "flatCallTracer"}], node)
    assert red.params[1]["tracer"] == "callTracer"
    flat = red.convert(frame)
    assert isinstance(flat, list) and len(flat) == 3 and flat[0]["transactionHash"] == tx
    red = r.request("debug_traceTransaction", [tx, {"tracer": "erc7562Tracer"}], node)
    e = red.convert(frame)
    assert isinstance(e, dict) and "accessedSlots" in e and len(e["calls"]) == 3
    red = r.request("debug_traceTransaction",
                    [tx, {"tracer": "muxTracer", "tracerConfig": {"callTracer": {}, "flatCallTracer": {}}}], node)
    mux = red.convert(None)
    assert mux["callTracer"] == frame and len(mux["flatCallTracer"]) == 3
    # a tracer Nethermind has goes straight to it
    assert r.request("debug_traceTransaction", [tx, {"tracer": "callTracer"}], node) == \
        [tx, {"tracer": "callTracer"}]
    # through Node.rpc: the Redirect's request is what reaches the node
    n = nm.Node("img", {}, client="nethermind")
    sent = []

    def fake_call(self, url, method, params, headers, timeout):
        sent.append((method, params))
        return answers(method, params)
    import pytest
    mp = pytest.MonkeyPatch()
    mp.setattr(nm.Node, "_call", fake_call)
    try:
        out = n.rpc("debug_traceTransaction", tx, {"tracer": "flatCallTracer"})
    finally:
        mp.undo()
    assert sent[0] == ("debug_traceTransaction", [tx, {"tracer": "callTracer"}]) and len(out) == 3


def test_reth_create_access_list_converges_like_geth():
    """reth answers one run's error next to the list that run touched; geth re-runs with that list until it is stable
    and answers the last run (2026-12-10: rv_create_access_list_tight_gas_warming, every reth row)."""
    r = R.role("reth")
    k1 = {"address": B, "storageKeys": ["0x01"]}
    k2 = {"address": C, "storageKeys": []}
    seen = []

    def answers(m, p):
        assert m == "eth_createAccessList"
        al = p[0].get("accessList") or []
        seen.append(len(al))
        if not al:                                   # cold: the inner frame runs out of gas after touching B/0x01
            return {"accessList": [k1], "gasUsed": "0x10", "error": "execution reverted"}
        if len(al) == 1:                             # B warm: reaches C cold and fails there
            return {"accessList": [k1, k2], "gasUsed": "0x20", "error": "execution reverted"}
        return {"accessList": [k1, k2], "gasUsed": "0x30"}     # both warm: succeeds, nothing new
    node = _FakeNode(answers)
    call = {"from": A, "to": E, "data": "0x"}
    red = r.request("eth_createAccessList", [call, "latest"], node)
    assert isinstance(red, R.Redirect) and red.params == [call, "latest"]
    out = red.convert(answers("eth_createAccessList", red.params))
    assert out == {"accessList": [k1, k2], "gasUsed": "0x30"} and seen == [0, 1, 2]
    # an answer whose list is the request's own is final at once
    assert red.convert({"accessList": [], "gasUsed": "0x5"}) == {"accessList": [], "gasUsed": "0x5"}
    assert R.role("geth").request("eth_createAccessList", [call]) == [call]


def test_nethermind_create_access_list_gas_is_that_of_the_returned_list():
    """Nethermind's optimize=false gasUsed counts the dropped sender / recipient entries; geth's is the gas of the
    transaction carrying the returned list (cases compare it with that transaction's receipt): traced again with it."""
    r = R.role("nethermind")
    call = {"from": A, "to": B, "gas": "0x186a0"}
    traced = []

    def answers(m, p):
        assert m == "debug_traceCall"
        traced.append(p)
        return {"type": "CALL", "gasUsed": "0x5b32"}
    node = _FakeNode(answers)
    red = r.request("eth_createAccessList", [call, "latest"], node)
    out = red.convert({"accessList": [{"address": B, "storageKeys": ["0x01"]}, {"address": A, "storageKeys": []}],
                       "gasUsed": "0x6b86"})
    assert out == {"accessList": [{"address": B, "storageKeys": ["0x01"]}], "gasUsed": "0x5b32"}
    assert traced == [[{**call, "accessList": [{"address": B, "storageKeys": ["0x01"]}]}, "latest", {"tracer": "callTracer"}]]
    # nothing dropped: the answer as it is, no extra request
    same = {"accessList": [{"address": B, "storageKeys": ["0x01"]}], "gasUsed": "0x10"}
    assert red.convert(same) == same and len(traced) == 1
    # a failing traced run keeps the error
    node2 = _FakeNode(lambda m, p: {"gasUsed": "0x99", "error": "execution reverted"})
    red2 = r.request("eth_createAccessList", [call, "latest"], node2)
    out2 = red2.convert({"accessList": [{"address": A, "storageKeys": []}], "gasUsed": "0x1", "error": "execution reverted"})
    assert out2 == {"accessList": [], "gasUsed": "0x99", "error": "execution reverted"}
