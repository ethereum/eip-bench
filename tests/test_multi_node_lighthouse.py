"""multi_node_devnet (and cross_interop's mixed leg, multi_fork_lifecycle) start Lighthouse nodes for Lighthouse rows:
`lighthouse bn` / `lighthouse vc` with the ports, keys and peering Prysm nodes use, trust through each client's own
endpoint, and network faults in the node's namespace even when its image has no iptables / tc (2026-12-10: Lighthouse
rows had Prysm's beacon-chain started on the Lighthouse image)."""
import json
from pathlib import Path

import pytest

from eip_bench.devnet.roles import LighthouseCL, PrysmCL
from eip_bench.scorers import multi_node_devnet as M


def _devnet(tmp_path: Path, n: int = 3) -> M.MultiNodeDevnet:
    d = M.MultiNodeDevnet.__new__(M.MultiNodeDevnet)   # no docker: only what the tested methods read
    d.w = tmp_path
    d.run, d.driver_run = "r1", "r1"
    d.genesis_image = "eipbench/cand-prysm:base"
    d.nodes_spec = [None] * n
    d.nodes = []
    d.containers = []
    d._lh_testnets = {}
    d._iptables_avail = {}
    (tmp_path / "config.yaml").write_text("PRESET_BASE: minimal\nSECONDS_PER_SLOT: 4\n")
    (tmp_path / "genesis.ssz").write_bytes(b"\x01\x02")
    return d


def _node(i: int, cl_role, **kw) -> M.NodeBundle:
    return M.NodeBundle(index=i, el_name=f"el-{i}", beacon_name=f"b-{i}", validator_name=None, el_role=None,
                        cl_role=cl_role, el_rpc_port=1, beacon_port=4000 + i, beacon_ip=f"10.0.0.{i + 2}",
                        peer_id=f"16Uiu2peer{i}", enr=f"enr:-node{i}", **kw)


def test_lighthouse_beacon_args(tmp_path):
    d = _devnet(tmp_path)
    role = LighthouseCL("eipbench/cand-lighthouse:x", config_defaults="PRESET_BASE: minimal\nMAX_X: 7\n",
                        beacon_flags=["--proof-sync"])
    args = d.lighthouse_beacon_args(role, cname="b-0", el_cname="el-0", data_dir=tmp_path / "cl-0", fee_recipient="0xfee",
                                    trusted_peer_ids=["p1", "p2"])
    i = args.index("--entrypoint")
    assert args[i + 1:i + 3] == ["lighthouse", "eipbench/cand-lighthouse:x"] and "beacon-chain" not in args
    def val(flag: str) -> str:
        return args[args.index(flag) + 1]
    assert val("--port") == "13000" and val("--discovery-port") == "12000" and "--disable-quic" in args
    assert val("--http-port") == "3500" and val("--network-dir") == "/data/network" and val("--datadir") == "/data"
    assert val("--execution-endpoint") == "http://el-0:8551" and val("--trusted-peers") == "p1,p2"
    assert "--disable-peer-scoring" in args and "--supernode" in args and args[-1] == "--proof-sync"
    assert f"{tmp_path / 'cl-0'}:/data" in args and "--cap-add" in args
    tn = tmp_path / val("--testnet-dir").removeprefix("/w/")
    assert tn.is_dir() and (tn / "genesis.ssz").read_bytes() == b"\x01\x02"
    cfg = (tn / "config.yaml").read_text()
    assert "MAX_X: 7" in cfg and "SECONDS_PER_SLOT: 4" in cfg                       # shared config over the defaults
    fresh = d.lighthouse_beacon_args(role, cname="s", el_cname="el-s", data_dir=tmp_path / "s", fee_recipient="0x1",
                                     boot_enrs=["enr:-a", "enr:-b"], net_admin=False)
    assert fresh[fresh.index("--boot-nodes") + 1] == "enr:-a,enr:-b" and "--trusted-peers" not in fresh
    assert "--cap-add" not in fresh


def test_lighthouse_validator_definitions(tmp_path, monkeypatch):
    d = _devnet(tmp_path)
    ran = []
    monkeypatch.setattr(M.MultiNodeDevnet, "_run_container", lambda self, name, args: ran.append((name, args)))
    pubkeys = [f"{k:02x}" * 48 for k in range(8)]
    monkeypatch.setattr(M, "write_keystores_for", lambda pks, idx, dest, pw: [
        (dest.mkdir(parents=True, exist_ok=True), (dest / f"keystore-{k}.json").write_text(json.dumps({"pubkey": pks[k]})),
         dest / f"keystore-{k}.json")[2] for k in idx])
    name = d._start_lighthouse_validator(1, LighthouseCL("img", gas_limit=30000000), "b-1", pubkeys, [3, 4])
    defs = (tmp_path / "lhvc-1" / "validator_definitions.yml").read_text()
    assert defs.count("voting_public_key") == 2 and "/tmp/vc/keystore-3.json" in defs and "gas_limit: 30000000" in defs
    (cname, args), = ran
    assert cname == name and args[args.index("--entrypoint") + 1] == "/bin/sh"
    assert "--beacon-nodes http://b-1:3500" in args[-1] and "cp -rn /w/lhvc-1/. /tmp/vc/" in args[-1]


def test_trust_goes_through_each_clients_endpoint(tmp_path, monkeypatch):
    d = _devnet(tmp_path)
    d.nodes = [_node(0, PrysmCL("p")), _node(1, LighthouseCL("l"))]
    calls = []
    monkeypatch.setattr(M, "http_json", lambda url, payload=None, **kw: calls.append((url, payload)))
    d._mesh_trusted_peers()
    assert calls == [("http://127.0.0.1:4000/prysm/node/trusted_peers", {"addr": "/ip4/10.0.0.3/tcp/13000/p2p/16Uiu2peer1"}),
                     ("http://127.0.0.1:4001/lighthouse/add_peer", {"enr": "enr:-node0"})]
    calls.clear()
    d.trust_peer(1, peer_id="x", ip="10.0.0.9", enr="enr:-fresh")
    d.trust_peer(0, peer_id="x", ip="10.0.0.9", enr="enr:-fresh")
    assert calls == [("http://127.0.0.1:4001/lighthouse/add_peer", {"enr": "enr:-fresh"}),
                     ("http://127.0.0.1:4000/prysm/node/trusted_peers", {"addr": "/ip4/10.0.0.9/tcp/13000/p2p/x"})]


def test_prysm_retrust_keeps_its_order_and_failure_handling(tmp_path, monkeypatch):
    d = _devnet(tmp_path)
    d.nodes = [_node(0, PrysmCL("p")), _node(1, PrysmCL("p"))]
    calls = []

    def http(url, payload=None, **kw):
        if url.endswith("/eth/v1/node/identity"):
            return {"data": {"peer_id": "16Uiu2peer1", "enr": ""}}
        calls.append((url, payload))
        raise OSError("down")
    monkeypatch.setattr(M, "http_json", http)
    d.retrust_node(1, peers=[0], timeout=1)
    # node 0 trusts node 1 first; that POST failing skips the reverse one, as before
    assert calls == [("http://127.0.0.1:4000/prysm/node/trusted_peers", {"addr": "/ip4/10.0.0.3/tcp/13000/p2p/16Uiu2peer1"})]


def test_netns_uses_the_container_or_a_sidecar(tmp_path, monkeypatch):
    d = _devnet(tmp_path)
    seen = []

    class R:
        def __init__(self, rc):
            self.returncode, self.stdout, self.stderr = rc, b"", b""

    def sh(*a, check=True, **kw):
        seen.append(a)
        if "command -v iptables >/dev/null 2>&1" in a:
            return R(0 if a[2] == "prysm-b" else 1)
        return R(0)
    monkeypatch.setattr(M, "sh", sh)
    M._NETNS_IN_CONTAINER.clear()
    d._netns("prysm-b", "iptables -F INPUT")
    d._netns("lh-b", "iptables -F INPUT")
    assert seen[1] == ("docker", "exec", "prysm-b", "sh", "-c", "iptables -F INPUT")
    side = seen[-1]
    assert side[:7] == ("docker", "run", "--rm", "--network", "container:lh-b", "--cap-add", "NET_ADMIN")
    assert side[-3:] == ("eipbench/cand-prysm:base", "-c", "iptables -F INPUT") and "eipbench.mnd.run=r1" in side


def test_wipe_keeps_each_clients_identity(tmp_path):
    d = _devnet(tmp_path)
    d.nodes = [_node(0, LighthouseCL("l")), _node(1, PrysmCL("p"))]
    for i, keep in ((0, "network"), (1, "network-keys")):
        cl = tmp_path / f"cl-{i}"
        (cl / "beacon").mkdir(parents=True)
        (cl / "beacon" / "db").write_text("x")
        if keep == "network":
            (cl / "network").mkdir()
            (cl / "network" / "key").write_text("ab" * 32)
        else:
            (cl / keep).write_text("ab" * 32)
    import eip_bench.scorers.multi_node_devnet as mod
    mp = pytest.MonkeyPatch()
    mp.setattr(mod, "sh", lambda *a, **kw: None)
    try:
        d.stop_and_wipe_beacon(0)
        d.stop_and_wipe_beacon(1)
    finally:
        mp.undo()
    assert sorted(p.name for p in (tmp_path / "cl-0").iterdir()) == ["network"]
    assert (tmp_path / "cl-0" / "network" / "key").is_file()
    assert sorted(p.name for p in (tmp_path / "cl-1").iterdir()) == ["network-keys"]


@pytest.mark.parametrize("client", ["prysm", "lighthouse"])
def test_roles_name_their_client(client):
    assert (PrysmCL("i") if client == "prysm" else LighthouseCL("i")).client == client
