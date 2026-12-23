"""EL peering of the pair devnet's syncing node (Lighthouse devnets): LighthouseCL._peer_els peers EL node 1 with node 0,
every EL role leaves room for that peer, and a peering that fails is reported, never swallowed. Nethermind ran with
--Network.MaxActivePeers 0, so admin_addPeer answered true and node 1 never connected: pair_sync_across_fork failed for
every candidate on Nethermind + Lighthouse (withdrawal-batch-cap pilot, 2026-11-24)."""
import pytest

import eip_bench.devnet.cluster as D
import eip_bench.devnet.config as C
import eip_bench.devnet.roles as R
from eip_bench.devnet import scenarios as S
from eip_bench.devnet.roles import NethermindEL, RethEL

LR = R

ID = "ab" * 64


def test_enode_at_rewrites_the_host_only():
    assert LR.enode_at(f"enode://{ID}@192.0.2.1:30303", "172.18.0.5") == f"enode://{ID}@172.18.0.5:30303"
    # reth with discovery off advertises 127.0.0.1; a discovery port differing from the TCP one comes as a query
    assert LR.enode_at(f"enode://{ID}@127.0.0.1:30303?discport=0", "10.0.0.2") == f"enode://{ID}@10.0.0.2:30303"
    # Nethermind and reth bracket an IPv6 host: the old `@[^:]+:` rewrite produced "@10.0.0.2::1]:30303" there
    assert LR.enode_at(f"enode://{ID}@[::1]:30303", "10.0.0.2") == f"enode://{ID}@10.0.0.2:30303"
    for bad in ("", "http://x@1.2.3.4:30303", f"enode://{ID}@1.2.3.4", f"enode://{ID}@1.2.3.4:x"):
        with pytest.raises(ValueError):
            LR.enode_at(bad, "10.0.0.2")


class _D:
    """The devnet surface _peer_els uses: node 0 and node 1 RPC (port keys el / el2), docker inspect via devnet.docker."""
    run, net = "r1", "eipbench-pair-r1-net"

    def __init__(self, el, peers_after=0, fail=None):
        self.el, self.calls, self.polls = el, [], 0
        self.peers_after, self.fail = peers_after, fail

    def name(self, role):
        return f"eipbench-pair-r1-{role}"

    def el_rpc(self, method, *params, port_key="el"):
        self.calls.append((method, params, port_key))
        if method == self.fail:
            raise D.RPCError(method, {"code": -32601, "message": "the method does not exist"})
        if method == "admin_nodeInfo":
            return {"enode": f"enode://{ID}@192.0.2.1:30303"}
        if method == "admin_addPeer":
            return True
        if method == "net_peerCount":
            self.polls += 1
            return "0x1" if self.polls > self.peers_after else "0x0"
        raise AssertionError(method)


@pytest.fixture
def fast_clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(LR.time, "time", lambda: now[0])
    monkeypatch.setattr(LR.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))


@pytest.fixture
def inspect(monkeypatch):
    seen = []
    monkeypatch.setattr(D, "docker", lambda *a, **k: seen.append(a) or "172.18.0.5\n")
    return seen


@pytest.mark.parametrize("el", [R.GethEL("g"), NethermindEL("n"), RethEL("r")], ids=lambda r: r.client)
def test_peer_els_adds_node0_to_node1_and_waits_for_the_peer(el, fast_clock, inspect, capsys):
    d = _D(el, peers_after=3)
    status = LR.LighthouseCL._peer_els(d)
    assert ("admin_nodeInfo", (), "el") in d.calls
    assert ("admin_addPeer", (f"enode://{ID}@172.18.0.5:30303",), "el2") in d.calls   # node 0 at its devnet address
    assert inspect[0][-1] == f"eipbench-pair-r1-{el.names[0]}"
    assert d.polls == 4 and status.startswith("EL node 1 peered with node 0") and d.el_peering == status
    assert "[pair r1] EL node 1 peered" in capsys.readouterr().err


def test_peer_els_reports_a_peer_that_never_connects(fast_clock, inspect, capsys):
    """admin_addPeer answering true is not proof (Nethermind with MaxActivePeers 0): no peer within PEER_WAIT_S is
    reported, and the beacon node still starts (the scenario judges the sync)."""
    d = _D(NethermindEL("n"), peers_after=10**6)
    status = LR.LighthouseCL._peer_els(d)
    assert status.startswith("EL peering failed: EL node 1 had no peer") and "@172.18.0.5:30303" in status
    assert d.el_peering == status and "[pair r1] EL peering failed" in capsys.readouterr().err


def test_peer_els_reports_an_rpc_error_instead_of_swallowing_it(fast_clock, inspect, capsys):
    d = _D(R.GethEL("g"), fail="admin_addPeer")
    status = LR.LighthouseCL._peer_els(d)
    assert status.startswith("EL peering failed: RPCError: admin_addPeer") and "(enode enode://" in status
    assert d.el_peering == status and "EL peering failed" in capsys.readouterr().err


def test_every_el_role_leaves_room_for_the_peer():
    """Discovery off everywhere, but a peer slot and the admin + net namespaces: the peering above needs them."""
    a = NethermindEL("n").args()
    opt = dict(zip(a, a[1:]))
    assert opt["--Init.DiscoveryEnabled"] == "false"
    assert int(opt["--Network.MaxActivePeers"]) >= 2            # 0 refused the peer; 1 let node 0's sync pool drop it
    assert opt["--Network.FilterPeersByRecentIp"] == "false"    # else a dropped session stays refused for 5 min
    assert {"admin", "net"} <= set(opt["--JsonRpc.EnabledModules"].split(","))
    reth = RethEL("r")._cmd()[1]
    assert "--disable-discovery" in reth and "max-outbound-peers 0" not in reth and "admin" in reth and "net," in reth
    geth = R.GethEL("g")._cmd()[1]
    assert "--nodiscover" in geth and "--maxpeers 0" not in geth and "admin" in geth and "net," in geth


def test_prysm_devnet_peers_no_els(monkeypatch):
    """Prysm hands its EL every payload: its sync pair never touches the EL admin API (no peering added)."""
    d = D.Devnet.__new__(D.Devnet)
    d.w, d.net, d.params, d.el_peering = "/tmp/w", "netx", C.ForkParams(), None
    d.el, d.cl = NethermindEL("n"), R.PrysmCL("prysm:img")
    rpc = []
    monkeypatch.setattr(D, "docker", lambda *a, **k: "10.0.0.2\n")
    monkeypatch.setattr(D.Devnet, "name", lambda self, role: f"eipbench-pair-x-{role}")
    monkeypatch.setattr(D.Devnet, "logs", lambda self, role, n: "... peer id of 16Uiu2HAmTest ...")
    monkeypatch.setattr(D.Devnet, "el_rpc", lambda self, m, *p, **k: rpc.append(m))
    monkeypatch.setattr(D.Devnet, "run_container", lambda self, role, image, args, **kw: None)
    d.start_sync_beacon()
    assert rpc == [] and d.el_peering is None


def test_lighthouse_sync_pair_peers_the_els_before_beacon2(monkeypatch, fast_clock):
    d = D.Devnet.__new__(D.Devnet)
    d.w, d.net, d.params, d.run, d.el_peering = "/tmp/w", "netx", C.ForkParams(), "x", None
    d.el, d.cl = NethermindEL("n"), LR.LighthouseCL("lh:img")
    order = []
    monkeypatch.setattr(D.Devnet, "el_rpc", lambda self, m, *p, port_key="el": "0x5")
    monkeypatch.setattr(D.Devnet, "el_head", lambda self, port_key="el": 5)
    monkeypatch.setattr(D.Devnet, "beacon_api", lambda self, path, **k: {"data": {"enr": "enr:-x", "peer_id": "16Uiu2X"}})
    monkeypatch.setattr(D.Devnet, "name", lambda self, role: f"eipbench-pair-x-{role}")
    monkeypatch.setattr(LR.LighthouseCL, "_peer_els", classmethod(lambda cls, dd: order.append("peer") or "ok"))
    monkeypatch.setattr(D.Devnet, "run_container", lambda self, role, image, args, **kw: order.append(role))
    d.start_sync_beacon()
    assert order == ["peer", "beacon2"]


class _SyncedButEmptyEL:
    """beacon2 reached the head (Lighthouse imports optimistically) while its EL stayed at genesis: no EL peer."""
    sched = None

    def __init__(self):
        self.el_peering = "EL peering failed: EL node 1 had no peer 30s after admin_addPeer(enode://x@10.0.0.2:30303)"

    def finality(self):
        return {"finalized": 10}

    def start_sync_pair(self):
        pass

    def head_slot(self, key="beacon"):
        return 60

    def el_head(self, key="el"):
        return 0

    def _check_alive(self):
        pass

    def el_rpc(self, method, *params, port_key="el"):
        if method == "eth_getBlockByNumber":
            return {"hash": "0x00", "timestamp": "0x0"}
        if method == "net_peerCount":
            return "0x0"
        raise AssertionError(method)


def test_sync_failure_names_the_second_els_peering(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(S.time, "time", lambda: now[0])
    monkeypatch.setattr(S.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    ctx = S.Ctx(_SyncedButEmptyEL(), "x")
    ctx.d.sched = C.fork_schedule(0)
    with pytest.raises(S.Fail) as e:
        S.SCENARIOS["pair_sync_across_fork"].fn(ctx)
    msg = str(e.value)
    assert msg.startswith("synced node did not pass the fork: beacon2 head 60, geth2 block 0")
    assert "second EL peers 0 (EL peering failed: EL node 1 had no peer" in msg
