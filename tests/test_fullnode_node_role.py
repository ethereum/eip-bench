"""The client roles of the full-node testkit (fullnode/node_role.py) and the client-agnostic parts of the full-node
scorer: geth's start command is the original driver's, Nethermind's flag mapping / result shims / geth-only methods,
and not-applicable cases leave the score."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from eip_bench.fullnode import node as nm
from eip_bench.fullnode import node_role as R

GETH_SCRIPT = ("/geth --datadir /data init /cfg/genesis.json >/data-init.log 2>&1 || { cat /data-init.log; exit 3; }; "
               "exec /geth --datadir /data --networkid 1337 --nodiscover --maxpeers 0 --syncmode full "
               "--http --http.addr 0.0.0.0 --http.port 8545 --http.vhosts '*' --http.api eth,debug,net,txpool,miner,web3 "
               "--authrpc.addr 0.0.0.0 --authrpc.port 8551 --authrpc.vhosts '*' --authrpc.jwtsecret /cfg/jwt.hex "
               "--verbosity 3 --rpc.gascap 0")


def test_geth_role_is_the_original_entry_script():
    n = nm.Node("img", {})
    assert n.role.name == "geth" and n.role.entrypoint == "/bin/sh"
    assert n.role.command(n, ["--rpc.gascap", "0"]) == ["-c", GETH_SCRIPT]
    n2 = nm.Node("img", {}, network="net1", init_once=True)
    s = n2.role.command(n2, [])[1]
    assert s.startswith("[ -d /data/geth/chaindata ] || { /geth --datadir /data init")
    assert "--maxpeers 5" in s and "--http.api eth,debug,net,txpool,miner,web3,admin" in s
    assert n.role.shim("txpool_status", {"pending": 3}) == {"pending": 3}    # geth's answers are the reference
    assert not n.role.absent


def test_default_client_follows_the_driver(monkeypatch):
    monkeypatch.setattr(nm, "CLIENT", "nethermind")
    assert nm.Node("img", {}).role.name == "nethermind"
    assert nm.Node("img", {}, client="geth").role.name == "geth"
    with pytest.raises(ValueError, match="no full-node role"):
        R.role("besu")


def test_nethermind_flag_mapping():
    r = R.role("nethermind")
    assert r.map_flags(["--miner.extradata", "bench"]) == ["--Blocks.ExtraData", "bench"]
    assert r.map_flags(["--miner.extradata=x y"]) == ["--Blocks.ExtraData", "x y"]
    assert r.map_flags(["--miner.gasprice", "1"]) == ["--Blocks.MinGasPrice", "1"]
    assert r.map_flags(["--rpc.gascap", "0"]) == ["--JsonRpc.GasCap", str(1 << 62)]
    assert r.map_flags(["--rpc.gascap", "5000"]) == ["--JsonRpc.GasCap", "5000"]
    assert r.map_flags(["--history.logs.disable", "--miner.gasprice", "2"]) == ["--Blocks.MinGasPrice", "2"]
    assert r.map_flags(["--history.custodian"]) == ["--history.custodian"]
    with pytest.raises(R.UnsupportedFlag):
        r.map_flags(["--cache.preimages"])
    with pytest.raises(R.UnsupportedFlag):
        r.map_flags(["--miner.extradata"])


def test_nethermind_command_and_genesis():
    n = nm.Node("img", {}, client="nethermind")
    cmd = n.role.command(n, ["--miner.extradata", "bench"])
    opts = dict(zip(cmd[::2], cmd[1::2]))
    assert opts["--Init.ChainSpecPath"] == "/cfg/genesis.json" and opts["--JsonRpc.JwtSecretFile"] == "/cfg/jwt.hex"
    assert opts["--JsonRpc.Port"] == "8545" and opts["--JsonRpc.EnginePort"] == "8551"
    assert opts["--Blocks.ExtraData"] == "bench" and opts["--Network.MaxActivePeers"] == "0"
    assert opts["--Blocks.TargetBlockGasLimit"] == str(nm.GAS_LIMIT) and opts["--Pruning.Mode"] == "None"
    assert set(opts["--JsonRpc.EnabledModules"].split(",")) >= {"eth", "debug", "txpool", "net", "web3"}
    g = n.role.genesis({"config": {"chainId": 1}, "alloc": {"00aa": {"balance": "0x1"}, "0xbb": {}}, "excessBlobGas": None})
    assert g == {"config": {"chainId": 1}, "alloc": {"0x00aa": {"balance": "0x1"}, "0xbb": {}}}
    full = nm.genesis_json({"0x" + "11" * 20: {"balance": "0x1"}})
    assert n.role.genesis(full)["config"]["benchForkTime"] == nm.FORK_TIME


def test_nethermind_shims_and_geth_only_methods(monkeypatch):
    r = R.role("nethermind")
    assert r.shim("txpool_status", {"pending": 3, "queued": "0x0"}) == {"pending": "0x3", "queued": "0x0"}
    assert r.shim("eth_blockNumber", "0x5") == "0x5"
    n = nm.Node("img", {}, client="nethermind")
    called = []
    monkeypatch.setattr(nm.Node, "_call", lambda self, *a: called.append(a) or {"pending": 1, "queued": 0})
    assert n.rpc("txpool_status") == {"pending": "0x1", "queued": "0x0"}
    with pytest.raises(nm.NotApplicable, match="miner_setExtra"):
        n.rpc("miner_setExtra", "x")
    assert len(called) == 1                       # the geth-only call never reaches the node
    # a method a task asks the agent to implement is never geth-only
    assert not r.absent & {"eth_getExecutionWitness", "eth_getMultiProof", "eth_getLaneNonce", "eth_simulateV1",
                           "debug_traceCall", "txpool_content", "debug_getRawBlock"}


def test_unsupported_flag_makes_the_case_not_applicable(tmp_path):
    n = nm.Node("img", {}, client="nethermind", extra_flags=["--cache.preimages"])
    with pytest.raises(nm.NotApplicable):
        n.start()
    assert not n.name                               # nothing was started


def test_fullnode_parts_leave_not_applicable_cases_out(monkeypatch):
    from eip_bench.plugins import components as C
    groups = {"groups": [{"group": "a", "tags": ["fullnode"]}, {"group": "b", "tags": ["fullnode", "rpc"]},
                         {"group": "c", "tags": ["fullnode", "rpc"]}, {"group": "d", "tags": ["fullnode", "rpc"]}]}
    monkeypatch.setattr(C, "task_groups", lambda task, kind: groups)
    r = SimpleNamespace(per_test={"a": True, "b": False, "c": True},
                        details={"b": {"detail": "x"}, "d": {"detail": "not applicable on nethermind: miner_setExtra"}},
                        not_applicable=["d"])
    out = C.fullnode_parts(r, "t")
    assert out["fullnode"] == {"score": 1.0, "n": 1, "failed": [], "details": {}}
    assert out["rpc"]["score"] == 0.5 and out["rpc"]["n"] == 2 and out["rpc"]["failed"] == ["b"]
    assert out["rpc"]["not_applicable"] == {"d": "not applicable on nethermind: miner_setExtra"}
    # every case of a part not applicable: the part is not run (None), never a 0
    r2 = SimpleNamespace(per_test={"a": True}, details={}, not_applicable=["b", "c", "d"])
    assert C.fullnode_parts(r2, "t")["rpc"] is None
    # geth (no not_applicable attribute / empty): the original result shape
    r3 = SimpleNamespace(per_test={"a": True, "b": True}, details={})
    assert C.fullnode_parts(r3, "t") == {"fullnode": {"score": 1.0, "n": 1, "failed": [], "details": {}},
                                         "rpc": {"score": 1.0, "n": 1, "failed": [], "details": {}}}


def test_score_fullnode_excludes_not_applicable(monkeypatch):
    from eip_bench.scorers import fullnode as F
    monkeypatch.setattr(F, "fullnode_cases", lambda eip: (["x", "y", "z"], "br"))
    seen = {}

    def driver(image, eip, names, branch, timeout, client="geth"):
        seen.update(image=image, client=client)
        return {"x": {"pass": True}, "y": {"pass": False}, "z": {"pass": None, "not_applicable": True}}
    monkeypatch.setattr(F, "run_driver", driver)
    r = F.score_fullnode(None, "t", client="nethermind", image="eipbench/cand-nethermind:k")
    assert seen == {"image": "eipbench/cand-nethermind:k", "client": "nethermind"}
    assert r.per_test == {"x": True, "y": False} and r.not_applicable == ["z"] and r.score == 0.5
    assert r.extra["client"] == "nethermind"


def test_driver_passes_client_only_for_non_geth(monkeypatch, tmp_path):
    from eip_bench.scorers import fullnode as F
    calls = []

    def run_group(argv, **kw):
        calls.append(argv)
        out = argv[argv.index("--out") + 1]
        with open(out, "w") as f:
            json.dump({"a": {"pass": True}}, f)
        return SimpleNamespace(returncode=0, stderr="")
    monkeypatch.setattr(F.lifecycle, "run_group", run_group)
    monkeypatch.setattr(F, "eels_src", lambda b: tmp_path)
    monkeypatch.setattr(F, "task_cases_file", lambda e: tmp_path / "fullnode.py")
    monkeypatch.setattr(F, "state_retention", lambda e: "")
    monkeypatch.setattr(F, "remove_nodes", lambda rid: [])
    F.run_driver("img", "t", ["a"], "br", 60)
    F.run_driver("img", "t", ["a"], "br", 60, client="nethermind")
    assert "--client" not in calls[0]
    assert calls[1][calls[1].index("--client") + 1] == "nethermind"


def test_nethermind_call_object_access_list_policy(monkeypatch):
    """Nethermind's RPC refuses call-object access lists over 1000 entries / 1000 keys per entry / 10000 keys (a
    client policy, not the EIP's): such a request makes the case not applicable there, never a failure; geth sends it."""
    r = R.role("nethermind")
    al = lambda entries, keys: [{"address": "0x" + "be" * 20, "storageKeys": ["0x" + "00" * 32] * keys}] * entries  # noqa: E731
    r.check("eth_call", [{"to": "0x1", "accessList": al(1000, 0)}, "latest"])
    r.check("eth_simulateV1", [{"blockStateCalls": [{"calls": [{"accessList": al(1, 1000)}]}]}, "latest"])
    for bad in (al(1001, 0), al(1, 1001), al(11, 1000)):
        with pytest.raises(R.UnsupportedRequest, match="JSON-RPC limits"):
            r.check("eth_simulateV1", [{"blockStateCalls": [{"calls": [{"accessList": bad}]}]}, "latest"])
    R.role("geth").check("eth_call", [{"accessList": al(1501, 0)}, "latest"])
    n = nm.Node("img", {}, client="nethermind")
    monkeypatch.setattr(nm.Node, "_call", lambda self, *a: "0x")
    with pytest.raises(nm.NotApplicable):
        n.rpc("eth_call", {"accessList": al(1501, 0)}, "latest")
    assert R.role("geth").strict_hex_prefix and R.role("geth").strict_storage_keys
    assert not r.strict_hex_prefix and not r.strict_storage_keys
    assert R.role("geth").request("eth_call", [1]) == [1]
    # 2026-12-10: muxTracer is answered from Nethermind's own tracers (geth_tracers), never not applicable
    r.check("debug_traceTransaction", ["0x" + "00" * 32, {"tracer": "muxTracer"}])
    r.check("debug_traceTransaction", ["0x" + "00" * 32, {"tracer": "callTracer"}])
    R.role("geth").check("debug_traceTransaction", ["0x" + "00" * 32, {"tracer": "muxTracer"}])
    R.role("reth").check("debug_traceTransaction", ["0x" + "00" * 32, {"tracer": "muxTracer"}])


def test_next_block_estimates_follow_geths_definition(monkeypatch):
    """Nethermind estimates in a next block at wall-clock time (always the latest fork with the testkit's synthetic
    timestamps): an estimate whose rules differ is the least gas for which eth_call at that block succeeds."""
    assert R.role("nethermind").estimate_next_block and not R.role("geth").estimate_next_block
    n = nm.Node("img", {}, client="nethermind")
    n.head_ts = nm.FORK_TIME + 12
    calls = []

    def fake(self, url, method, params, headers, timeout):
        calls.append((method, params))
        if method == "eth_estimateGas":
            return "0x5208"
        if int(params[0]["gas"], 16) < 50_000:
            raise nm.RPCError(method, {"code": -32000, "message": "out of gas"})
        return "0x"
    monkeypatch.setattr(nm.Node, "_call", fake)
    c = {"to": "0x1"}
    assert n.rpc("eth_estimateGas", c, "latest") == "0x5208" and calls[-1][0] == "eth_estimateGas"
    calls.clear()
    assert n.rpc("eth_estimateGas", c, "0x1") == hex(50_000)
    assert {m for m, _ in calls} == {"eth_call"} and all(p[1] == "0x1" for _, p in calls)
    calls.clear()
    assert n.rpc("eth_estimateGas", c, "latest", {}, {"time": hex(nm.FORK_TIME - 1)}) == hex(50_000)
    assert all(p[1:] == ["latest", {}, {"time": hex(nm.FORK_TIME - 1)}] for _, p in calls)
    n.head_ts = 12                                     # head before the fork: the next-block rule would differ too
    assert n.rpc("eth_estimateGas", c, "latest") == hex(50_000)
    with pytest.raises(nm.RPCError, match="out of gas"):
        n.rpc("eth_estimateGas", {**c, "gas": hex(40_000)}, "0x1")
    g = nm.Node("img", {}, client="geth")            # geth: always the node's own estimate
    calls.clear()
    assert g.rpc("eth_estimateGas", c, "0x1") == "0x5208" and calls[-1][0] == "eth_estimateGas"


def test_failed_struct_trace_gas_is_filled_from_the_call_tracer(monkeypatch):
    n = nm.Node("img", {}, client="nethermind")
    calls = []

    def fake(self, url, method, params, headers, timeout):
        calls.append(params)
        cfg = params[-1] if isinstance(params[-1], dict) else {}
        if cfg.get("tracer") == "callTracer":
            return {"type": "CALL", "gasUsed": hex(300_000), "error": "invalid instruction"}
        return {"structLogs": [{"op": "INVALID"}], "gas": 0, "failed": True, "returnValue": "0x"}
    monkeypatch.setattr(nm.Node, "_call", fake)
    so = {"0xfe": {"code": "0xfe"}}
    t = n.rpc("debug_traceCall", {"to": "0xfe"}, "latest", {"disableStack": True, "stateOverrides": so})
    assert t["gas"] == 300_000 and t["failed"] and calls[-1] == [{"to": "0xfe"}, "latest", {"stateOverrides": so, "tracer": "callTracer"}]
    assert n.rpc("debug_traceTransaction", "0xab")["gas"] == 300_000 and calls[-1] == ["0xab", {"tracer": "callTracer"}]
    g = nm.Node("img", {}, client="geth")
    calls.clear()
    assert g.rpc("debug_traceTransaction", "0xab")["gas"] == 0 and len(calls) == 1


def test_state_retention_geth_unchanged_nethermind_bounded(monkeypatch):
    """A task's state retention: geth's command is the same either way (its default keeps the states of the 128 most
    recent blocks); Nethermind keeps its command but for the retention flags: pruning off by default, and geth's
    window under "recent" (flat backend: long finality off, force-persist backstop 120, at least the last 88)."""
    g, g2 = nm.Node("img", {}), nm.Node("img", {}, state_retention="recent")
    assert g.role.command(g, ["--rpc.gascap", "0"]) == g2.role.command(g2, ["--rpc.gascap", "0"]) == ["-c", GETH_SCRIPT]
    n, n2 = nm.Node("img", {}, client="nethermind"), nm.Node("img", {}, client="nethermind", state_retention="recent")
    base, recent = n.role.command(n, []), n2.role.command(n2, [])
    flat = ["--FlatDb.EnableLongFinality", "false", "--FlatDb.MinReorgDepth", "88", "--FlatDb.MaxReorgDepth", "120"]
    i = base.index("--Pruning.Mode")
    assert base[i + 1] == "None" and not any(a.startswith("--FlatDb.") for a in base)
    assert recent == base[:i] + flat + base[i + 2:]
    monkeypatch.setattr(nm, "STATE_RETENTION", "recent")       # the driver's --state-retention: every node of the run
    m = nm.Node("img", {}, client="nethermind")
    assert m.retention == "recent" and m.role.command(m, []) == recent
    with pytest.raises(ValueError, match="unknown state retention"):
        n3 = nm.Node("img", {}, client="nethermind", state_retention="archive")
        n3.role.command(n3, [])


def test_state_retention_reth_serves_recent_proofs(monkeypatch):
    """reth's standard eth_getProof answers only blocks within --rpc.eth-proof-window of the head (default 0: nothing
    below it), so "recent" opens geth's window of the 128 most recent blocks; every other task's command is unchanged."""
    r, r2 = nm.Node("img", {}, client="reth"), nm.Node("img", {}, client="reth", state_retention="recent")
    base, recent = r.role.command(r, ["--rpc.gascap", "0"]), r2.role.command(r2, ["--rpc.gascap", "0"])
    assert "--rpc.eth-proof-window" not in base[1] and base[1].endswith("-vvv --rpc.gascap max")
    assert recent == ["-c", base[1].replace("-vvv --rpc.gascap max", "-vvv --rpc.eth-proof-window 128 --rpc.gascap max")]
    assert r.role.command(r, [])[1].endswith("-vvv ")      # no options: the script as before, byte for byte
    monkeypatch.setattr(nm, "STATE_RETENTION", "recent")       # the driver's --state-retention: every node of the run
    m = nm.Node("img", {}, client="reth")
    assert m.retention == "recent" and m.role.command(m, ["--rpc.gascap", "0"]) == recent


def test_only_the_proof_rpc_tasks_set_a_state_retention(monkeypatch, tmp_path):
    """fullnode.json "state_retention" reaches the driver as --state-retention. Only the tasks whose cases check a
    result against eth_getProof of a block below the head set one (execution-witness-rpc: the pre-state at the parent of
    the witnessed block; reth's default window of 0 failed every case of every reth row, 2026-11-30; blake3-state-root:
    proofs at window and BenchFork2 blocks below the head, 8 cases failed on every reth row with "distance to target
    block exceeds maximum proof window", 2026-12-14), so no other task's node command changes."""
    from eip_bench.config import all_tasks, task_dir
    from eip_bench.scorers import fullnode as F
    with_fn = [t for t in all_tasks() if (task_dir(t) / "fullnode.json").is_file()]
    assert {t: F.state_retention(t) for t in with_fn if F.state_retention(t)} == {
        "multiproof-rpc": "recent", "execution-witness-rpc": "recent", "blake3-state-root": "recent"}
    calls = []

    def run_group(argv, **kw):
        calls.append(argv)
        with open(argv[argv.index("--out") + 1], "w") as f:
            json.dump({"a": {"pass": True}}, f)
        return SimpleNamespace(returncode=0, stderr="")
    monkeypatch.setattr(F.lifecycle, "run_group", run_group)
    monkeypatch.setattr(F, "eels_src", lambda b: tmp_path)
    monkeypatch.setattr(F, "remove_nodes", lambda rid: [])
    F.run_driver("img", "multiproof-rpc", ["a"], "br", 60, client="nethermind")
    F.run_driver("img", "witness-size-cap", ["a"], "br", 60, client="nethermind")
    assert calls[0][calls[0].index("--state-retention") + 1] == "recent"
    assert "--state-retention" not in calls[1]
