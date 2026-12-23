"""The Reth role of the full-node testkit (fullnode/node_role.py RethRole) and the Reth adapter's fullnode hook: reth's
start command, the geth flags mapped to reth options, the geth-only methods, and the hook's wiring (gated trees ->
candidate reth image -> the shared scorer with client "reth"). No Docker."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eip_bench import clients as C
from eip_bench.fullnode import node as nm
from eip_bench.fullnode import node_role as R


def _script(n: nm.Node, flags=()) -> str:
    cmd = n.role.command(n, list(flags))
    assert n.role.entrypoint == "/bin/sh" and cmd[0] == "-c" and len(cmd) == 2
    return cmd[1]


def test_reth_command():
    n = nm.Node("img", {}, client="reth")
    assert n.role.name == "reth"
    s = _script(n)
    init, _, node = s.partition("; exec ")
    assert init == "reth init --chain /cfg/genesis.json --datadir /data >/data-init.log 2>&1 || { cat /data-init.log; exit 3; }"
    assert node.startswith("reth node --chain /cfg/genesis.json --datadir /data --disable-discovery ")
    for opt in ("--http --http.addr 0.0.0.0 --http.port 8545", "--http.api eth,debug,net,txpool,web3,admin,trace",
                "--authrpc.addr 0.0.0.0 --authrpc.port 8551 --authrpc.jwtsecret /cfg/jwt.hex", "--rpc.txfeecap 0",
                f"--txpool.gas-limit {nm.GAS_LIMIT}", f"--builder.gaslimit {nm.GAS_LIMIT}",
                "--engine.persistence-threshold 0 --engine.memory-block-buffer-target 0",
                "--max-outbound-peers 0 --max-inbound-peers 0"):
        assert opt in node, opt
    assert "/geth" not in s and "--nodiscover" not in s and "miner" not in node
    # a node on a case network takes peers (admin_addPeer); init_once skips `reth init` on a restart
    n2 = nm.Node("img", {}, client="reth", network="net1", init_once=True)
    s2 = _script(n2)
    assert s2.startswith("[ -d /data/db ] || { reth init --chain /cfg/genesis.json")
    assert "--max-outbound-peers 5 --max-inbound-peers 5" in s2


def test_reth_flag_mapping():
    r = R.role("reth")
    assert r.map_flags(["--miner.extradata", "bench"]) == ["--builder.extradata", "bench"]
    assert r.map_flags(["--miner.extradata=eip-bench-extra-data-30-bytes!"]) == \
        ["--builder.extradata", "eip-bench-extra-data-30-bytes!"]
    # geth takes the value's bytes; reth would hex-decode a 0x value: pass the hex of the bytes
    assert r.map_flags(["--miner.extradata", "0xab"]) == ["--builder.extradata", "0x" + b"0xab".hex()]
    assert r.map_flags(["--rpc.gascap", "0"]) == ["--rpc.gascap", "max"]
    assert r.map_flags(["--rpc.gascap", "5000"]) == ["--rpc.gascap", "5000"]
    assert r.map_flags(["--miner.gasprice", "1", "--history.logs.disable"]) == []
    assert r.map_flags(["--history.custodian"]) == ["--history.custodian"]
    with pytest.raises(R.UnsupportedFlag, match="no reth equivalent"):
        r.map_flags(["--cache.preimages"])
    # the mapped options reach the shell script quoted
    n = nm.Node("img", {}, client="reth")
    assert _script(n, ["--miner.extradata", "a b'c"]).endswith("--builder.extradata 'a b'\"'\"'c'")


def test_reth_unknown_flag_is_not_applicable():
    n = nm.Node("img", {}, client="reth", extra_flags=["--cache.preimages"])
    with pytest.raises(nm.NotApplicable):
        n.start()
    assert not n.name


def test_reth_geth_only_methods(monkeypatch):
    """reth's miner_* setters are stubs that answer false (the builder's settings are start-up options): a case driving
    them is not applicable, never a failure. Everything the cases read is reth's own answer (no shims)."""
    r = R.role("reth")
    n = nm.Node("img", {}, client="reth")
    called = []
    monkeypatch.setattr(nm.Node, "_call", lambda self, url, m, p, h, t: called.append(m) or {"pending": "0x1"})
    for m in ("miner_setExtra", "miner_setGasPrice", "miner_setGasLimit", "admin_exportChain", "admin_importChain"):
        with pytest.raises(nm.NotApplicable, match=m):
            n.rpc(m, "x")
    assert called == []
    assert n.rpc("txpool_status") == {"pending": "0x1"} and called == ["txpool_status"]
    assert r.genesis({"a": 1}) == {"a": 1} and not r.strict_hex_prefix and r.strict_storage_keys
    # reth has these (the devnet's Reth role and the cases rely on them); a task's method is never geth-only
    assert not r.absent & {"eth_getHeaderByNumber", "eth_getHeaderByHash", "debug_getRawBlock", "debug_getRawHeader",
                           "txpool_content", "eth_simulateV1", "debug_traceCall", "eth_getLaneNonce",
                           "admin_addPeer", "admin_nodeInfo"}


def test_reth_fullnode_hook(tmp_path, monkeypatch):
    """fullnode: the release binaries of the run's three gated trees -> the candidate reth image -> the shared scorer
    with client "reth"; its result split into the fullnode / rpc parts as on geth."""
    from eip_bench.clients import reth as RA
    from eip_bench.plugins import components
    from eip_bench.scorers import fullnode as F
    run = tmp_path / "run"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"exit": 0, "clients": {"el": "reth", "cl": "prysm"}}))
    seen = {}

    class GT:
        def __init__(self, r, task):
            seen["trees"] = (Path(r), task)

        def __enter__(self):
            return self

        def __exit__(self, *e):
            seen["cleaned"] = True
    monkeypatch.setattr(RA, "GatedTrees", GT)
    monkeypatch.setattr(RA, "binaries", lambda gt: tmp_path / "bins")
    monkeypatch.setattr(RA, "cand_image", lambda bins: seen.setdefault("bins", bins) and "eipbench/cand-reth:k")

    def score(src, task, *, client="geth", image=None, timeout=7200):
        seen.update(score=(src, task, client, image))
        return SimpleNamespace(per_test={"a": True, "b": False}, details={"b": {"detail": "x"}},
                               not_applicable=["c"])
    monkeypatch.setattr(F, "score_fullnode", score)
    monkeypatch.setattr(components, "task_groups", lambda task, kind: {"groups": [
        {"group": "a", "tags": ["fullnode"]}, {"group": "b", "tags": ["fullnode", "rpc"]},
        {"group": "c", "tags": ["fullnode", "rpc"]}]})
    out = components.fullnode(run, "popcnt-opcode")
    assert seen["trees"] == (run, "popcnt-opcode") and seen["cleaned"] and seen["bins"] == tmp_path / "bins"
    assert seen["score"] == (None, "popcnt-opcode", "reth", "eipbench/cand-reth:k")
    assert out["fullnode"]["score"] == 1.0 and out["rpc"]["score"] == 0.0 and out["rpc"]["failed"] == ["b"]
    assert "c" in out["rpc"]["not_applicable"]


def test_reth_adapter_supports_fullnode():
    from eip_bench.clients.adapter import Adapter
    assert type(C.get("reth").adapter).fullnode is not Adapter.fullnode


def test_reth_simulate_call_gas_gets_geths_default(monkeypatch):
    """eth_simulateV1 calls without gas run with geth's effective default (the EIP-7825 cap, or a lower block gas limit
    override); calls with gas and every other method are sent as they are; geth's requests are never rewritten."""
    r = R.role("reth")
    p = [{"blockStateCalls": [{"calls": [{"to": "0x1"}, {"to": "0x2", "gas": "0x5208"}]},
                              {"blockOverrides": {"gasLimit": "0x100000"}, "calls": [{"to": "0x3"}]},
                              {"stateOverrides": {}}]}, "latest"]
    out = r.request("eth_simulateV1", p)
    b = out[0]["blockStateCalls"]
    assert b[0]["calls"] == [{"to": "0x1", "gas": hex(1 << 24)}, {"to": "0x2", "gas": "0x5208"}]
    assert b[1]["calls"] == [{"to": "0x3", "gas": "0x100000"}] and b[2] == {"stateOverrides": {}}
    assert out[1] == "latest" and "gas" not in p[0]["blockStateCalls"][0]["calls"][0]      # the case's own params kept
    assert r.request("eth_call", [{"to": "0x1"}, "latest"]) == [{"to": "0x1"}, "latest"]
    assert R.role("geth").request("eth_simulateV1", p) is p
    n = nm.Node("img", {}, client="reth")
    sent = []
    monkeypatch.setattr(nm.Node, "_call", lambda self, url, m, params, h, t: sent.append(params) or [])
    n.rpc("eth_simulateV1", *p)
    assert sent[0][0]["blockStateCalls"][0]["calls"][0]["gas"] == hex(1 << 24)


def test_reth_time_override_across_the_fork_is_rebased(monkeypatch):
    """geth runs eth_call & co. under the rules of an overridden block time, reth under the base block's: a time override
    into another fork than the base block's runs on the nearest canonical block of that fork, with the base block's
    header fields as block overrides and its values of what the blocks in between change as state overrides (the
    case's own overrides win); a same-fork override, simulateV1 and geth are sent as they are."""
    F = nm.FORK_TIME
    W = "0x" + "77" * 20
    # chain: 0 (ts 0), 1 (ts 12) pre-fork; 2 (ts F), 3 (ts F + 12) post-fork. Block 3 changes W (balance, slot 5).
    acct = [bytes.fromhex(W[2:]), [[b"\x05", [[b"", b"\x09"]]]], [], [[b"", b"\x01"]], [], []]
    reads_only = [bytes.fromhex("88" * 20), [], [b"\x01"], [], [], []]

    def enc(x):
        if isinstance(x, bytes):
            if len(x) == 1 and x[0] < 0x80:
                return x
            return (bytes([0x80 + len(x)]) if len(x) < 56 else bytes([0xb7 + 1, len(x)])) + x
        body = b"".join(enc(i) for i in x)
        return (bytes([0xc0 + len(body)]) if len(body) < 56 else bytes([0xf7 + 1, len(body)])) + body
    bal3 = "0x" + enc([acct, reads_only]).hex()
    assert R._rlp(bytes.fromhex(bal3[2:])) == [acct, reads_only]
    blocks = {k: {"number": hex(k), "hash": "0x%064x" % (k + 1), "timestamp": hex(ts), "gasLimit": hex(60_000_000),
                  "miner": "0x" + "c0" * 20, "mixHash": "0x%064x" % (100 + k), "baseFeePerGas": hex(7 + k)}
              for k, ts in ((0, 0), (1, 12), (2, F), (3, F + 12))}
    n = nm.Node("img", {}, client="reth")
    n.blocks = [{"hash": blocks[k]["hash"], "payload": {"blockAccessList": "0xc0" if k != 3 else bal3}} for k in (1, 2, 3)]
    sent = []

    def call(self, url, m, p, h, t):
        if m == "eth_blockNumber":
            return "0x3"
        if m.startswith("eth_getBlockBy"):
            tag = p[0]
            k = 3 if tag == "latest" else next((i for i, b in blocks.items() if b["hash"] == tag), None)
            return blocks[_int(tag) if k is None else k]
        if m in ("eth_getBalance", "eth_getTransactionCount", "eth_getCode", "eth_getStorageAt"):
            return f"{m}@{p[-1]}" + (f"[{p[1]}]" if m == "eth_getStorageAt" else "")
        sent.append((m, p))
        return "0x"
    _int = R._int
    monkeypatch.setattr(nm.Node, "_call", call)
    c = {"to": "0x1"}
    pre, post = {"time": hex(F - 1)}, {"time": hex(F)}
    n.rpc("eth_call", c, "latest", {W: {"code": "0xfe", "stateDiff": {"0x" + "00" * 31 + "07": "0x01"}}}, pre)
    m, p = sent[-1]
    h3 = blocks[3]["hash"]
    assert m == "eth_call" and p[1] == blocks[1]["hash"]          # the newest pre-fork block
    assert p[3] == {"number": "0x3", "gasLimit": hex(60_000_000), "feeRecipient": "0x" + "c0" * 20,
                    "prevRandao": "0x%064x" % 103, "baseFeePerGas": hex(10), "time": hex(F - 1)}
    assert p[2] == {W: {"balance": f"eth_getBalance@{h3}", "nonce": f"eth_getTransactionCount@{h3}",
                        "code": "0xfe", "stateDiff": {"0x%064x" % 5: f"eth_getStorageAt@{h3}[{'0x%064x' % 5}]",
                                                      "0x" + "00" * 31 + "07": "0x01"}}}
    assert "0x" + "88" * 20 not in p[2]                              # only read: unchanged
    # debug_traceCall on a pre-fork block, time override into the fork: the first post-fork block, overrides in options
    n.rpc("debug_traceCall", c, "0x1", {"tracer": "callTracer", "blockOverrides": post})
    m, p = sent[-1]
    assert p[1] == blocks[2]["hash"] and p[2]["tracer"] == "callTracer" and p[2]["blockOverrides"]["number"] == "0x1"
    # same fork, no override, simulateV1, geth: unchanged
    for args in ((c, "latest", {}, post), (c, "0x1", {}, pre), (c, "latest")):
        n.rpc("eth_call", *args)
        assert sent[-1] == ("eth_call", list(args))
    g = nm.Node("img", {}, client="geth")
    g.rpc("eth_call", c, "latest", {}, pre)
    assert sent[-1] == ("eth_call", [c, "latest", {}, pre])
    # no block of the wanted fork to run on, or createAccessList (no block overrides on reth): not applicable
    with pytest.raises(nm.NotApplicable):
        n.rpc("eth_createAccessList", c, "latest", {}, pre)


def test_reth_override_into_a_fork_no_block_reached_runs_as_simulate(monkeypatch):
    """eth_call on a pre-fork head with a time override into the fork, before any fork block exists: answered by the
    one call of an eth_simulateV1 block on that head (reth re-derives the rules there); its error is eth_call's."""
    F = nm.FORK_TIME
    head = {"number": "0x1", "hash": "0x" + "11" * 32, "timestamp": "0xc", "gasLimit": "0x10", "miner": "0x" + "c0" * 20,
            "mixHash": "0x" + "22" * 32, "baseFeePerGas": "0x7"}
    sent, answer = [], {}

    def call(self, url, m, p, h, t):
        if m == "eth_blockNumber":
            return "0x1"
        if m.startswith("eth_getBlockBy"):
            return head if p[0] in ("latest", "0x1", head["hash"]) else {**head, "number": "0x0", "timestamp": "0x0"}
        sent.append((m, p))
        return answer["r"]
    monkeypatch.setattr(nm.Node, "_call", call)
    n = nm.Node("img", {}, client="reth")
    c = {"to": "0x1", "data": "0x"}
    answer["r"] = [{"calls": [{"status": "0x1", "returnData": "0xabcd"}]}]
    assert n.rpc("eth_call", c, "latest", {"0x" + "33" * 20: {"code": "0x00"}}, {"time": hex(F)}) == "0xabcd"
    m, p = sent[-1]
    assert m == "eth_simulateV1" and p[1] == head["hash"] and p[0]["validation"] is False
    b = p[0]["blockStateCalls"][0]
    assert b["blockOverrides"] == {"gasLimit": "0x10", "feeRecipient": "0x" + "c0" * 20, "prevRandao": "0x" + "22" * 32,
                                   "baseFeePerGas": "0x7", "time": hex(F)}
    assert b["calls"] == [{**c, "gas": hex(1 << 24)}] and b["stateOverrides"] == {"0x" + "33" * 20: {"code": "0x00"}}
    answer["r"] = [{"calls": [{"status": "0x0", "returnData": "0x", "error": {"code": -32015, "message": "halt"}}]}]
    with pytest.raises(nm.RPCError) as e:
        n.rpc("eth_call", c, "latest", {}, {"time": hex(F)})
    assert e.value.method == "eth_call" and e.value.code == -32015
    # estimateGas / traceCall have no simulate equivalent: not applicable in that situation
    with pytest.raises(nm.NotApplicable, match="no benchfork block"):
        n.rpc("eth_estimateGas", c, "latest", {}, {"time": hex(F)})
