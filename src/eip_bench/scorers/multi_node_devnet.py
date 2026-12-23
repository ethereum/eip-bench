"""Multi-node adversarial, partition & chaos network scorer (`multi_node_devnet`, issue #105 paradigm #1).

Runs 4-8 independent EL + CL + Validator node bundles in Docker on a shared bridge network with:
  - Uneven validator stake splits across nodes (e.g. 40% / 30% / 20% / 10%)
  - Symmetric peer trust (`POST /prysm/node/trusted_peers` for all i != j) after booting isolated bridge
    devnets so post-partition reorg gossip rejects never permanently ban healthy peers
  - L3 `iptables` DROP partitions inside beacon container network namespaces (NEVER `docker network disconnect`,
    which breaks macOS Colima / Docker Desktop host port forwarding)
  - `tc netem` egress latency / jitter / packet-loss fault injection
  - `SIGKILL` crash & restart of individual beacon / validator / EL containers under live consensus load
  - `assert_finalized_consensus` waiting for equal canonical head/finalized roots across honest nodes
  - Automatic beacon + EL container log-tail capture on any scenario failure
  - Probing `Eth-Consensus-Version` (`benchfork` vs `gloas`, retry once on HTTP 400) for Beacon API fairness

Each node runs the CL of its role: Prysm (`beacon-chain` + `validator`) or Lighthouse (`lighthouse bn` + `lighthouse vc`,
2026-12-10: Lighthouse rows had Prysm binaries started on the Lighthouse image). Every node uses the same chain files,
HTTP port 3500, libp2p TCP port 13000 and discv5 UDP port 12000, a pre-generated secp256k1 network key (Prysm
`network-keys`, Lighthouse `network/key`), and symmetric static peers (Prysm `--peer` multiaddrs, Lighthouse
`--trusted-peers` = gossipsub explicit peers); peer trust after boot, partitions and restarts goes through each client's
own endpoint (Prysm `POST /prysm/node/trusted_peers` with a multiaddr, Lighthouse `POST /lighthouse/add_peer` with an
ENR). Network faults run in a node's network namespace: in the container when its image has iptables / tc (Prysm), else
from a NET_ADMIN sidecar sharing that namespace with the devnet's genesis image (`netns_sh`): the same rules either way.

Driver entry point:
    python -m eip_bench.scorers.multi_node_devnet --task <slug> ...
Aliases `sys.modules["eip_bench.scorers.multi_node_devnet"] = sys.modules[__name__]` before loading
`<task dir>/verifiers/multi_node_devnet.py` so `@multi_node_scenario` registrations never split across
`__main__` and package imports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import sys
import tempfile
import time
import traceback
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..config import SPECS_PY, task_dir, task_groups, task_name
from ..devnet import config as PC
from ..devnet.cluster import (
    ACCOUNT_ADDRESSES,
    HOST_USER,
    DevnetError,
    DevnetInfraError,
    docker,
    generate_prysm_genesis,
    genesis_pubkeys,
    http_json,
    sh,
    write_keystores_for,
)
from ..devnet.image_build import CandidateBuildError, ensure_image
from ..devnet.roles import LIGHTHOUSE_PASSWORD, CLRole, ELRole, merge_config, role_from_spec
from ..errors import HarnessError
from ..runtime.lifecycle import docker_labels, exit_on_sigterm
from ..workspace.base_trees import base_tree
from .devnet import geth_el_role, prysm_cl_role
from .live import cleanup_docker_by_label, exec_registered_cases, load_verifier_module, run_cl_verifier_driver

PREFIX = "eipbench-mnd-"
P2P_PORT = 13000           # libp2p TCP port of every beacon node (Prysm --p2p-tcp-port, Lighthouse --port; QUIC off)
DISCOVERY_PORT = 12000     # discv5 UDP port (Prysm --p2p-udp-port, Lighthouse --discovery-port)

# The image a NET_ADMIN sidecar runs iptables / tc from when a node's own image has neither (Lighthouse): the devnet's
# genesis image (the task's base Prysm), set by MultiNodeDevnet for the module-level helpers (netns_sh) verifiers call.
NETNS_TOOL_IMAGE: str | None = None
_NETNS_IN_CONTAINER: dict[str, bool] = {}


def netns_sh(cname: str, script: str, *, check: bool = True, tool_image: str | None = None,
             labels: tuple[str, ...] = ()):
    """Run the iptables / tc `script` in container `cname`'s network namespace: inside the container when its image has
    iptables (Prysm images), else from a `--network container:<cname>` sidecar with NET_ADMIN running `tool_image`
    (default NETNS_TOOL_IMAGE) -- Lighthouse images ship neither iptables nor tc. Same rules, same namespace."""
    if cname not in _NETNS_IN_CONTAINER:
        r = sh("docker", "exec", cname, "sh", "-c", "command -v iptables >/dev/null 2>&1", check=False)
        _NETNS_IN_CONTAINER[cname] = r.returncode == 0
    if _NETNS_IN_CONTAINER[cname]:
        return sh("docker", "exec", cname, "sh", "-c", script, check=check)
    image = tool_image or NETNS_TOOL_IMAGE
    if not image:
        raise DevnetInfraError(f"{cname}: its image has no iptables / tc and there is no network tool image")
    return sh("docker", "run", "--rm", "--network", f"container:{cname}", "--cap-add", "NET_ADMIN", *labels,
              *docker_labels(), "--entrypoint", "sh", image, "-c", script, check=check)

# Pure-Python secp256k1 libp2p PeerID derivation so MultiNodeDevnet can pre-assign
# deterministic `/data/network-keys` and configure 100% SYMMETRIC `--peer` (`WithDirectPeers`)
# across all N beacon nodes (go-libp2p-pubsub requires DirectPeers to be symmetric).
_SECP_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
_SECP_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
_SECP_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
_B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def _secp_add(p1, p2):
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % _SECP_P == 0:
            return None
        lam = (3 * x1 * x1) * pow(2 * y1, _SECP_P - 2, _SECP_P) % _SECP_P
    else:
        lam = (y2 - y1) * pow(x2 - x1, _SECP_P - 2, _SECP_P) % _SECP_P
    x3 = (lam * lam - x1 - x2) % _SECP_P
    y3 = (lam * (x1 - x3) - y1) % _SECP_P
    return (x3, y3)


def _secp256k1_peer_id(sk_bytes: bytes) -> str:
    k = int.from_bytes(sk_bytes, "big")
    r = None
    a = (_SECP_GX, _SECP_GY)
    while k:
        if k & 1:
            r = _secp_add(r, a)
        a = _secp_add(a, a)
        k >>= 1
    x, y = r
    comp = bytes([2 + (y & 1)]) + x.to_bytes(32, "big")
    pb = b"\x08\x02\x12\x21" + comp
    mh = bytes([0x00, len(pb)]) + pb
    n = int.from_bytes(mh, "big")
    out = []
    while n:
        n, rem = divmod(n, 58)
        out.append(_B58_ALPHABET[rem])
    for byte in mh:
        if byte == 0:
            out.append("1")
        else:
            break
    return "".join(reversed(out))


@dataclass
class MultiNodeScenario:
    name: str
    fn: Callable[["MultiNodeCtx"], str | None]
    description: str = ""
    tags: tuple[str, ...] = ("multi_node_devnet",)


SCENARIOS: dict[str, MultiNodeScenario] = {}


def multi_node_scenario(name: str, *, description: str = "", tags=("multi_node_devnet",)):
    """Register a multi-node devnet scenario in `<task dir>/verifiers/multi_node_devnet.py`."""
    def deco(fn):
        SCENARIOS[name] = MultiNodeScenario(name, fn, description or (fn.__doc__ or "").strip(), tuple(tags))
        return fn
    return deco


class Fail(Exception):
    pass


def expect(cond: bool, msg: str) -> None:
    if not cond:
        raise Fail(msg)


@dataclass
class MultiNodeResult:
    per_scenario: dict[str, bool]
    details: dict[str, dict]
    score: float
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


@dataclass
class NodeBundle:
    index: int
    el_name: str
    beacon_name: str
    validator_name: str | None
    el_role: ELRole
    cl_role: CLRole
    el_rpc_port: int
    beacon_port: int
    beacon_ip: str = ""
    peer_id: str = ""
    enr: str = ""
    validator_indices: list[int] = field(default_factory=list)


class MultiNodeDevnet:
    """4-8 node distributed EL + CL + Validator Docker devnet with L3 iptables partitions, tc netem & peer trust."""

    def __init__(
        self,
        nodes_spec: list[tuple[ELRole, CLRole, int]],
        *,
        genesis_image: str,
        params: PC.ForkParams | None = None,
        extra_alloc: dict | None = None,
        cl_config: dict | None = None,
        genesis_delay: int = 35,
        run_id: str | None = None,
        keep: bool = False,
    ):
        """`nodes_spec`: list of `(el_role, cl_role, validator_count)` for each node 0..N-1."""
        self.nodes_spec = nodes_spec
        self.genesis_image = genesis_image
        self.params = params or PC.ForkParams()
        self.extra_alloc = extra_alloc
        self.extra_cl = dict(cl_config or {})
        self.genesis_delay = genesis_delay
        self.run = run_id or secrets.token_hex(3)
        self.driver_run = os.environ.get("EIPBENCH_MND_DRIVER_RUN") or self.run
        self.keep = keep
        self.net = f"{PREFIX}{self.run}-net"
        self.w = Path(tempfile.mkdtemp(prefix=f"mnd-{self.run}-"))
        self.secret = bytes.fromhex(PC.JWT_HEX)
        self.sched: PC.ForkSchedule | None = None
        self.nodes: list[NodeBundle] = []
        self.containers: list[str] = []
        self._consensus_version_cache: dict[int, str] = {}
        self._active_partitions: list[tuple[list[int], list[int]]] = []
        self._part_nets: list[tuple[str, list[int]]] = []
        self._iptables_avail: dict[str, bool] = {}
        self._lh_testnets: dict[str, str] = {}
        global NETNS_TOOL_IMAGE
        NETNS_TOOL_IMAGE = genesis_image

    def __enter__(self) -> "MultiNodeDevnet":
        try:
            return self.start()
        except BaseException:
            self.stop()
            raise

    def __exit__(self, *exc) -> None:
        if not self.keep:
            self.stop()

    def _cname(self, role: str) -> str:
        return f"{PREFIX}{self.run}-{role}"

    def _host_port(self, cname: str, cport: int) -> int:
        out = docker("port", cname, f"{cport}/tcp").strip().splitlines()[0]
        return int(out.rsplit(":", 1)[1])

    def _container_ip(self, cname: str) -> str:
        return docker("inspect", "-f", f"{{{{(index .NetworkSettings.Networks \"{self.net}\").IPAddress}}}}", cname).strip()

    def _run_container(self, cname: str, args: list[str]) -> None:
        sh("docker", "run", "-d", "--name", cname, "--network", self.net,
           "--label", "eipbench.mnd=1", "--label", f"eipbench.mnd.run={self.run}",
           "--label", f"eipbench.mnd.driver={self.driver_run}",
           *docker_labels(), *args)
        self.containers.append(cname)

    def el_node_args(self, el_role: ELRole) -> list[str]:
        """`docker run` arguments (after the name / network / labels) of a non-geth EL node: the client's own devnet
        command (devnet.roles: the pair devnet's init + start of Reth / Nethermind, the client's genesis written next to
        el-genesis.json, HTTP JSON-RPC on 8545 incl. admin_nodeInfo / admin_addPeer, the Engine API on 8551 with
        /w/jwt), the same caps as geth's node. Its datadir is in the container's own layer, which `docker kill` +
        `docker start` (kill_and_restart) keep, as geth's bind-mounted datadir is kept; Nethermind runs its on-disk
        database for that (the pair devnet's MemDb would come back empty). 2026-12-09: every node was started as geth
        (`--entrypoint /geth`), so on a Reth / Nethermind EL image this scorer (and cross_interop's mixed leg) failed
        with a docker error, counted as the candidate's 0."""
        if el_role.client == "nethermind":
            el_role = type(el_role)(el_role.image, **{**el_role.options, "persist": True})
        el_role.write_genesis(self)
        return ["--memory=2g", "--memory-swap=2g", "--cpus=1.5", "-p", "127.0.0.1::8545", "-p", "127.0.0.1::8551",
                "-v", f"{self.w}:/w:ro", "--entrypoint", el_role.entrypoint, el_role.image, *el_role._cmd()]

    # ---- Lighthouse nodes (the CL of a Lighthouse row; cross_interop may mix them with Prysm reference nodes)
    def _lighthouse_testnet(self, cl_role: CLRole) -> str:
        """The Lighthouse testnet dir of `cl_role` under /w: the shared /w/config.yaml merged into the role's minimal
        preset defaults (`config_defaults`, as devnet.roles.LighthouseCL.prepare does), /w/genesis.ssz, deposit block 0.
        One per distinct defaults (a candidate and its base can differ)."""
        defaults = cl_role.options.get("config_defaults") or ""
        key = hashlib.sha256(defaults.encode()).hexdigest()[:10]
        if key not in self._lh_testnets:
            tn = self.w / f"lh-{key}"
            tn.mkdir(parents=True, exist_ok=True)
            (tn / "config.yaml").write_text(merge_config(defaults, (self.w / "config.yaml").read_text()))
            shutil.copy(self.w / "genesis.ssz", tn / "genesis.ssz")
            (tn / "deposit_contract_block.txt").write_text("0\n")
            self._lh_testnets[key] = f"/w/lh-{key}"
        return self._lh_testnets[key]

    def lighthouse_beacon_args(self, cl_role: CLRole, *, cname: str, el_cname: str, data_dir: Path, fee_recipient: str,
                               trusted_peer_ids: list[str] | tuple[str, ...] = (),
                               boot_enrs: list[str] | tuple[str, ...] = (), net_admin: bool = True) -> list[str]:
        """`docker run` arguments (after name / network / labels) of a Lighthouse beacon node `cname` on this devnet,
        the counterpart of the Prysm node start() runs: the same caps, ports and chain files, datadir `data_dir` at /data
        (network key data_dir/network/key when pre-generated; else a new identity), the EL `el_cname`'s engine API,
        libp2p TCP 13000 with QUIC off and discv5 UDP 12000 (the ports Prysm nodes use), peer scoring off,
        `trusted_peer_ids` as trusted peers (gossipsub explicit peers, symmetric with Prysm's --peer), `boot_enrs` dialled
        at start, the flags of devnet.roles.LighthouseCL.beacon_args, the role's beacon_flags last."""
        supernode = ["--supernode"] if cl_role.options.get("supernode", True) else []
        return [*(["--cap-add", "NET_ADMIN"] if net_admin else []), "--memory=2g", "--cpus=1.5",
                "-p", "127.0.0.1::3500",
                "-v", f"{self.w}:/w:ro", "-v", f"{data_dir}:/data",
                "--entrypoint", "lighthouse", cl_role.image,
                "--testnet-dir", self._lighthouse_testnet(cl_role),
                "--debug-level", os.environ.get("PAIR_BEACON_VERBOSITY", "info"), "bn",
                "--datadir", "/data", "--network-dir", "/data/network",
                "--execution-endpoint", f"http://{el_cname}:8551", "--execution-jwt", "/w/jwt",
                "--http", "--http-address", "0.0.0.0", "--http-port", "3500",
                "--listen-address", "0.0.0.0", "--port", str(P2P_PORT), "--discovery-port", str(DISCOVERY_PORT),
                "--disable-quic", "--enr-address", cname, "--enr-tcp-port", str(P2P_PORT),
                "--enr-udp-port", str(DISCOVERY_PORT), "--enable-private-discovery", "--disable-upnp",
                "--disable-enr-auto-update", "--disable-peer-scoring", "--disable-packet-filter",
                "--target-peers", str(len(self.nodes_spec) + 4),
                *(["--trusted-peers", ",".join(trusted_peer_ids)] if trusted_peer_ids else []),
                *(["--boot-nodes", ",".join(boot_enrs)] if boot_enrs else []),
                "--suggested-fee-recipient", fee_recipient, *supernode,
                "--allow-insecure-genesis-sync", "--ignore-ws-check", "--reconstruct-historic-states",
                *(cl_role.options.get("beacon_flags") or ())]

    def _start_lighthouse_validator(self, i: int, cl_role: CLRole, cl_cname: str, pubkeys: list[str],
                                    v_indices: list[int]) -> str:
        """Lighthouse validator client of node `i` with the interop keystores of `v_indices` (the keys Prysm's
        `validator accounts import` gets), its beacon node's HTTP API, slashing protection in the container layer
        (kept across `docker kill` + `docker start`, as the Prysm validator's datadir is)."""
        vc_dir = self.w / f"lhvc-{i}"
        keys = write_keystores_for(pubkeys, v_indices, vc_dir, LIGHTHOUSE_PASSWORD)
        gl = cl_role.options.get("gas_limit")
        defs = []
        for k in keys:      # devnet.roles.LighthouseCL.prepare's validator_definitions.yml, for this node's keys
            pk = json.loads(k.read_text())["pubkey"]
            defs.append(f"- enabled: true\n  voting_public_key: \"0x{pk.removeprefix('0x')}\"\n  description: \"\"\n"
                        + (f"  gas_limit: {int(gl)}\n" if gl is not None else "")
                        + f"  type: local_keystore\n  voting_keystore_path: /tmp/vc/{k.name}\n"
                        f"  voting_keystore_password: {LIGHTHOUSE_PASSWORD}\n")
        (vc_dir / "validator_definitions.yml").write_text("---\n" + "".join(defs))
        val_cname = self._cname(f"val-{i}")
        vc = ["lighthouse", "--testnet-dir", self._lighthouse_testnet(cl_role), "vc", "--validators-dir", "/tmp/vc",
              "--secrets-dir", "/tmp/vc", "--beacon-nodes", f"http://{cl_cname}:3500",
              "--suggested-fee-recipient", ACCOUNT_ADDRESSES[i % len(ACCOUNT_ADDRESSES)], "--init-slashing-protection",
              *(cl_role.options.get("validator_flags") or ())]
        self._run_container(val_cname, [
            "--memory=512m", "--cpus=0.5", "-v", f"{self.w}:/w:ro", "--entrypoint", "/bin/sh", cl_role.image,
            "-c", f"mkdir -p /tmp/vc && cp -rn /w/lhvc-{i}/. /tmp/vc/ && exec " + " ".join(shlex.quote(a) for a in vc),
        ])
        return val_cname

    @staticmethod
    def _is_lighthouse(nd: "NodeBundle") -> bool:
        return getattr(nd.cl_role, "client", "") == "lighthouse"

    def _trust(self, a_idx: int, b_idx: int, *, raise_errors: bool = False) -> None:
        """Make beacon node `a_idx` trust and dial node `b_idx` through a's own endpoint: Prysm `POST
        /prysm/node/trusted_peers` with b's multiaddr, Lighthouse `POST /lighthouse/add_peer` with b's ENR."""
        a, b = self.nodes[a_idx], self.nodes[b_idx]
        try:
            self._post_trust(a, peer_id=b.peer_id, ip=b.beacon_ip, enr=b.enr)
        except Exception:  # noqa: BLE001
            if raise_errors:
                raise

    def _post_trust(self, a: "NodeBundle", *, peer_id: str, ip: str, enr: str) -> None:
        if self._is_lighthouse(a):
            if enr:
                http_json(f"http://127.0.0.1:{a.beacon_port}/lighthouse/add_peer", {"enr": enr}, timeout=10,
                          method="POST")
            return
        http_json(f"http://127.0.0.1:{a.beacon_port}/prysm/node/trusted_peers",
                  {"addr": f"/ip4/{ip}/tcp/{P2P_PORT}/p2p/{peer_id}"}, timeout=10, method="POST")

    def trust_peer(self, node_idx: int, *, peer_id: str, ip: str, enr: str = "") -> None:
        """Make node `node_idx` trust and dial a beacon node that is not one of `self.nodes` (a node a scenario starts
        itself, e.g. a fresh genesis-sync node): its libp2p `peer_id` at `ip` (Prysm nodes) or its `enr` (Lighthouse
        nodes). Best effort, like the mesh."""
        try:
            self._post_trust(self.nodes[node_idx], peer_id=peer_id, ip=ip, enr=enr)
        except Exception:  # noqa: BLE001
            pass

    def _netns(self, cname: str, script: str, *, check: bool = True):
        """`script` (iptables / tc) in `cname`'s network namespace: `docker exec` when its image has iptables (as before
        for Prysm), else netns_sh's sidecar with this devnet's genesis image, labelled for its cleanup."""
        tool = getattr(self, "genesis_image", None)
        if self._has_iptables(cname) or not tool:
            return sh("docker", "exec", cname, "sh", "-c", script, check=check)
        return netns_sh(cname, script, check=check, tool_image=tool,
                        labels=("--label", "eipbench.mnd=1", "--label", f"eipbench.mnd.run={self.run}",
                                "--label", f"eipbench.mnd.driver={self.driver_run}"))

    def start(self) -> "MultiNodeDevnet":
        total_vals = sum(v for _, _, v in self.nodes_spec)
        if total_vals < 1:
            raise DevnetInfraError("MultiNodeDevnet requires at least 1 validator across nodes")
        sh("docker", "network", "create", "--label", "eipbench.mnd=1",
           "--label", f"eipbench.mnd.run={self.run}",
           "--label", f"eipbench.mnd.driver={self.driver_run}", *docker_labels(), self.net)

        gt = int(time.time()) + self.genesis_delay
        self.sched = generate_prysm_genesis(
            self.w, self.genesis_image, self.params, total_vals, gt, self.extra_cl, self.extra_alloc,
            docker_extra=("--label", "eipbench.mnd=1", "--label", f"eipbench.mnd.run={self.run}",
                          "--label", f"eipbench.mnd.driver={self.driver_run}"),
        )
        pubkeys = genesis_pubkeys(self.w, total_vals)
        (self.w / "pw").write_text("eipbench")

        # Pre-generate deterministic P2P private keys & libp2p PeerIDs for every beacon node so ALL N nodes
        # receive 100% SYMMETRIC `--peer=/dns4/<cname>/tcp/13000/p2p/<peer_id>` flags (required by go-libp2p-pubsub
        # WithDirectPeers so gossip never silently drops or prunes across partitions).
        pre_beacon_cnames = [self._cname(f"beacon-{i}") for i in range(len(self.nodes_spec))]
        pre_p2p_keys = [secrets.token_bytes(32) for _ in range(len(self.nodes_spec))]
        pre_peer_ids = [_secp256k1_peer_id(sk) for sk in pre_p2p_keys]

        # Launch EL + CL + Validator node bundles
        val_cursor = 0
        for i, (el_role, cl_role, nvals) in enumerate(self.nodes_spec):
            el_dir = self.w / f"el-{i}"
            cl_dir = self.w / f"cl-{i}"
            el_dir.mkdir(parents=True, exist_ok=True)
            cl_dir.mkdir(parents=True, exist_ok=True)
            lighthouse = cl_role.client == "lighthouse"
            if lighthouse:
                (cl_dir / "network").mkdir(parents=True, exist_ok=True)
                (cl_dir / "network" / "key").write_text(pre_p2p_keys[i].hex())
            else:
                (cl_dir / "network-keys").write_text(pre_p2p_keys[i].hex())
            el_cname = self._cname(f"el-{i}")
            cl_cname = pre_beacon_cnames[i]

            if el_role.client in ("", "geth"):
                # Init & start geth EL node (persistent datadir mounted at /data so SIGKILL restarts retain DB)
                sh("docker", "run", "--rm", *HOST_USER, *docker_labels(),
                   "-v", f"{self.w}:/w:ro", "-v", f"{el_dir}:/data", "--entrypoint", "/geth",
                   el_role.image, "--datadir=/data", "init", "/w/el-genesis.json")
                el_flags = list(el_role.options.get("flags") or ())
                self._run_container(el_cname, [
                    "--cap-add", "NET_ADMIN", "--memory=2g", "--cpus=1.5",
                    "-p", "127.0.0.1::8545", "-p", "127.0.0.1::8551",
                    "-v", f"{self.w}:/w:ro", "-v", f"{el_dir}:/data",
                    "--entrypoint", "/geth", el_role.image,
                    "--datadir=/data", "--networkid", str(PC.CHAIN_ID), "--nodiscover", "--syncmode=full", "--cache=128",
                    "--http", "--http.addr=0.0.0.0", "--http.port=8545", "--http.vhosts=*",
                    "--http.api=eth,debug,net,txpool,miner,web3,admin",
                    "--authrpc.addr=0.0.0.0", "--authrpc.port=8551", "--authrpc.vhosts=*",
                    "--authrpc.jwtsecret=/w/jwt", "--maxpeers=32",
                    *el_flags,
                ])
            else:
                self._run_container(el_cname, ["--cap-add", "NET_ADMIN", *self.el_node_args(el_role)])

            # Start Prysm beacon node with NET_ADMIN for L3 iptables/tc netem (persistent /data)
            bflags = list(cl_role.options.get("beacon_flags") or ())
            peer_flags = [
                f"--peer=/dns4/{pre_beacon_cnames[j]}/tcp/13000/p2p/{pre_peer_ids[j]}"
                for j in range(len(self.nodes_spec))
                if j != i
            ]
            # Do NOT pass --no-discovery: Prysm's RefreshENR early-returns without a dv5 listener,
            # leaving MetaDataV2.CustodyGroupCount == 0 even with --supernode and leaving /node/identity ENR empty
            # (breaking PeerDAS data column sync across forks/partitions). With no bootstrap nodes inside the
            # isolated Docker bridge network, --p2p-udp-port=12000 updates local ENR cleanly with zero external traffic.
            supernode_flag = ["--supernode"] if cl_role.options.get("supernode", True) else []
            if lighthouse:
                self._run_container(cl_cname, self.lighthouse_beacon_args(
                    cl_role, cname=cl_cname, el_cname=el_cname, data_dir=cl_dir,
                    fee_recipient=ACCOUNT_ADDRESSES[i % len(ACCOUNT_ADDRESSES)],
                    trusted_peer_ids=[pre_peer_ids[j] for j in range(len(self.nodes_spec)) if j != i]))
            else:
                self._run_container(cl_cname, [
                    "--cap-add", "NET_ADMIN", "--memory=2g", "--cpus=1.5",
                    "-p", "127.0.0.1::3500",
                    "-v", f"{self.w}:/w:ro", "-v", f"{cl_dir}:/data",
                    "--entrypoint", "beacon-chain", cl_role.image,
                    "--accept-terms-of-use", "--datadir=/data",
                    "--chain-config-file=/w/config.yaml", "--genesis-state=/w/genesis.ssz",
                    f"--execution-endpoint=http://{el_cname}:8551", "--jwt-secret=/w/jwt",
                    "--rpc-host=0.0.0.0", "--http-host=0.0.0.0", "--http-port=3500", "--grpc-gateway-corsdomain=*",
                    "--p2p-tcp-port=13000", "--p2p-udp-port=12000", "--min-sync-peers=0", "--minimum-peers-per-subnet=0",
                    f"--suggested-fee-recipient={ACCOUNT_ADDRESSES[i % len(ACCOUNT_ADDRESSES)]}",
                    "--contract-deployment-block=0", f"--deposit-contract={PC.DEPOSIT_CONTRACT}",
                    *supernode_flag, "--disable-monitoring",
                    f"--block-batch-limit={self.params.slots_per_epoch}", "--block-batch-limit-burst-factor=64",
                    "--data-column-batch-limit-burst-factor=64",
                    *peer_flags,
                    *bflags,
                ])

            el_port = self._host_port(el_cname, 8545)
            cl_port = self._host_port(cl_cname, 3500)
            cl_ip = self._container_ip(cl_cname)
            v_indices = list(range(val_cursor, val_cursor + nvals))
            val_cursor += nvals

            val_cname = None
            if nvals > 0 and lighthouse:
                val_cname = self._start_lighthouse_validator(i, cl_role, cl_cname, pubkeys, v_indices)
            elif nvals > 0:
                keys_dir = self.w / f"keys-{i}"
                wallet_dir = self.w / f"wallet-{i}"
                vc_dir = self.w / f"vc-{i}"
                wallet_dir.mkdir(parents=True, exist_ok=True)
                vc_dir.mkdir(parents=True, exist_ok=True)
                write_keystores_for(pubkeys, v_indices, keys_dir, "eipbench")
                sh("docker", "run", "--rm", "--cpus=0.5", *HOST_USER, *docker_labels(),
                   "-v", f"{self.w}:/w", "--entrypoint", "validator", cl_role.image,
                   "accounts", "import", "--accept-terms-of-use",
                   f"--keys-dir=/w/keys-{i}", f"--wallet-dir=/w/wallet-{i}",
                   "--wallet-password-file=/w/pw", "--account-password-file=/w/pw")
                val_cname = self._cname(f"val-{i}")
                vflags = list(cl_role.options.get("validator_flags") or ())
                self._run_container(val_cname, [
                    "--memory=512m", "--cpus=0.5",
                    "-v", f"{self.w}:/w:ro", "-v", f"{vc_dir}:/vc",
                    "--entrypoint", "validator", cl_role.image,
                    "--accept-terms-of-use", f"--wallet-dir=/w/wallet-{i}", "--wallet-password-file=/w/pw",
                    "--chain-config-file=/w/config.yaml",
                    f"--beacon-rpc-provider={cl_cname}:4000",
                    f"--suggested-fee-recipient={ACCOUNT_ADDRESSES[i % len(ACCOUNT_ADDRESSES)]}",
                    "--datadir=/vc", "--disable-monitoring",
                    *vflags,
                ])

            self.nodes.append(NodeBundle(
                index=i, el_name=el_cname, beacon_name=cl_cname, validator_name=val_cname,
                el_role=el_role, cl_role=cl_role, el_rpc_port=el_port, beacon_port=cl_port,
                beacon_ip=cl_ip, validator_indices=v_indices,
            ))

        self._wait_ready_and_mesh()
        return self

    def _wait_ready_and_mesh(self, timeout: float = 120.0) -> None:
        """Wait for every beacon node HTTP API, gather peer IDs (HTTP or logs fallback), connect full P2P mesh,
        and configure symmetric trusted peers (`POST /prysm/node/trusted_peers` for all i != j)."""
        deadline = time.time() + timeout
        for nd in self.nodes:
            while time.time() < deadline:
                try:
                    ident = http_json(f"http://127.0.0.1:{nd.beacon_port}/eth/v1/node/identity", timeout=5)
                    data = (ident or {}).get("data") or {}
                    if data.get("peer_id"):
                        nd.peer_id = str(data["peer_id"])
                        nd.enr = str(data.get("enr") or "")
                        break
                except Exception:  # noqa: BLE001
                    pass
                r = sh("docker", "logs", nd.beacon_name, check=False)
                txt = r.stdout.decode(errors="replace") + r.stderr.decode(errors="replace")
                if m := re.search(r"peer id of (\S+)", txt):
                    nd.peer_id = m.group(1)
                    break
                time.sleep(0.5)
            if not nd.peer_id:
                raise DevnetError(f"beacon node {nd.index} ({nd.beacon_name}) did not become ready within {timeout}s")

        # Establish symmetric peer trust + static mesh so post-partition reorg gossip rejects never permanently ban peers
        self._mesh_trusted_peers()
        # Also peer EL nodes via admin_addPeer
        enodes: list[str] = []
        for nd in self.nodes:
            try:
                info = self.el_rpc(nd.index, "admin_nodeInfo")
                enode = str((info or {}).get("enode") or "")
                ip = self._container_ip(nd.el_name)
                if enode and ip:
                    enode = re.sub(r"@[^:]+:", f"@{ip}:", enode)
                enodes.append(enode)
            except Exception:  # noqa: BLE001
                enodes.append("")
        for i, nd in enumerate(self.nodes):
            for j, en in enumerate(enodes):
                if j != i and en:
                    try:
                        self.el_rpc(i, "admin_addPeer", en)
                    except Exception:  # noqa: BLE001
                        pass

    def el_rpc(self, node_idx: int, method: str, *params, timeout: float = 20.0) -> Any:
        nd = self.nodes[node_idx]
        res = http_json(f"http://127.0.0.1:{nd.el_rpc_port}",
                        {"jsonrpc": "2.0", "id": 1, "method": method, "params": list(params)}, timeout=timeout)
        if isinstance(res, dict) and "error" in res and res["error"] is not None:
            raise DevnetError(f"node {node_idx} {method}: {res['error']}")
        return (res or {}).get("result")

    def beacon_api(self, node_idx: int, path: str, *, payload: dict | None = None,
                   method: str | None = None, headers: dict | None = None,
                   with_consensus_version: bool = False, timeout: float = 20.0) -> Any:
        """Call Beacon API on `node_idx`. When `with_consensus_version=True`, probes/retries
        `Eth-Consensus-Version` between `benchfork` and `gloas` on HTTP 400."""
        nd = self.nodes[node_idx]
        url = f"http://127.0.0.1:{nd.beacon_port}{path}"
        if not with_consensus_version:
            return http_json(url, payload, headers=headers, timeout=timeout, method=method)
        first = self._consensus_version_cache.get(node_idx, "benchfork")
        second = "gloas" if first == "benchfork" else "benchfork"
        for ver in (first, second):
            hdrs = {**(headers or {}), "Eth-Consensus-Version": ver}
            try:
                res = http_json(url, payload, headers=hdrs, timeout=timeout, method=method)
                self._consensus_version_cache[node_idx] = ver
                return res
            except urllib.error.HTTPError as e:
                if e.code == 400 and ver == first:
                    continue
                raise

    def head_info(self, node_idx: int) -> tuple[int, str]:
        h = self.beacon_api(node_idx, "/eth/v1/beacon/headers/head")
        data = h["data"]
        return int(data["header"]["message"]["slot"]), str(data["root"])

    def finality(self, node_idx: int) -> tuple[int, str, int, str]:
        f = self.beacon_api(node_idx, "/eth/v1/beacon/states/head/finality_checkpoints")["data"]
        fin = f["finalized"]
        just = f["current_justified"]
        return int(fin["epoch"]), str(fin["root"]), int(just["epoch"]), str(just["root"])

    def wait_slot(self, target_slot: int, node_idx: int = 0, timeout: float = 240.0) -> int:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                slot, _ = self.head_info(node_idx)
                if slot >= target_slot:
                    return slot
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
        raise Fail(f"node {node_idx} did not reach slot {target_slot} within {timeout}s")

    def _has_iptables(self, cname: str) -> bool:
        if cname not in self._iptables_avail:
            r = sh("docker", "exec", cname, "sh", "-c", "command -v iptables >/dev/null 2>&1", check=False)
            self._iptables_avail[cname] = r.returncode == 0
        return self._iptables_avail[cname]

    def _mesh_trusted_peers(self, indices: list[int] | None = None) -> None:
        """Configure symmetric trusted peers: each node trusts and dials every other one through its own endpoint
        (`_trust`: Prysm `POST /prysm/node/trusted_peers` with `{"addr": ...}`, Lighthouse `POST /lighthouse/add_peer`)."""
        idxs = list(range(len(self.nodes))) if indices is None else list(indices)
        for i in idxs:
            a = self.nodes[i]
            if not a.peer_id:
                continue
            for j in idxs:
                if j == i:
                    continue
                b = self.nodes[j]
                if not b.peer_id:
                    continue
                self._trust(i, j)

    def retrust_node(self, node_idx: int, peers: list[int] | None = None, *, timeout: float = 60.0) -> None:
        """Wait for restarted `node_idx` beacon HTTP identity and symmetrically re-trust `peers`."""
        nd = self.nodes[node_idx]
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                ident = http_json(f"http://127.0.0.1:{nd.beacon_port}/eth/v1/node/identity", timeout=5)
                pid = ((ident or {}).get("data") or {}).get("peer_id")
                if pid:
                    nd.peer_id = str(pid)
                    nd.enr = str(((ident or {}).get("data") or {}).get("enr") or nd.enr)
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
        peer_list = [j for j in range(len(self.nodes)) if j != node_idx] if peers is None else list(peers)
        for j in peer_list:
            if j == node_idx:
                continue
            other = self.nodes[j]
            if nd.peer_id and other.peer_id:
                try:
                    self._trust(j, node_idx, raise_errors=True)
                    self._trust(node_idx, j, raise_errors=True)
                except Exception:  # noqa: BLE001
                    pass

    def run_with_logs(self, fn: Callable[[], Any]) -> Any:
        """Execute `fn()` and wrap candidate failures with tail logs; preserve HarnessError / DevnetInfraError."""
        try:
            return fn()
        except (HarnessError, DevnetInfraError):
            raise
        except Exception as e:
            tails = self.capture_log_tails(lines=20)
            summary = " | ".join(f"{k}: {v[-200:]}" for k, v in sorted(tails.items()))
            raise Fail(f"{e} || LOGS: {summary}") from None

    def wipe_and_start_fresh_sync(self, node_idx: int, *, peers: list[int] | None = None,
                                  timeout: float = 60.0) -> None:
        """Start a stopped/wiped beacon node with fresh DB (preserving network-keys) and re-trust peers."""
        nd = self.nodes[node_idx]
        sh("docker", "start", nd.beacon_name)
        nd.beacon_port = self._host_port(nd.beacon_name, 3500)
        nd.beacon_ip = self._container_ip(nd.beacon_name)
        self.retrust_node(node_idx, peers=peers, timeout=timeout)

    def stop_and_wipe_beacon(self, node_idx: int) -> None:
        """Stop beacon node `node_idx` and wipe its Beacon DB directory for a late fresh-genesis sync test."""
        nd = self.nodes[node_idx]
        sh("docker", "stop", "-t", "2", nd.beacon_name, check=False)
        db_dir = self.w / f"cl-{nd.index}"
        keep = "network" if self._is_lighthouse(nd) else "network-keys"    # the node's p2p identity (Lighthouse: network/key)
        for p in db_dir.iterdir():
            if p.name == keep:
                continue
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)

    def partition(self, group_a: list[int], group_b: list[int]) -> None:
        """Isolate `group_a` from `group_b` at L3 (iptables DROP, or isolated Docker bridge fallback)."""
        # iptables in each node's namespace (_netns: in the container, or the sidecar when its image lacks iptables)
        if group_a and (self._has_iptables(self.nodes[group_a[0]].beacon_name) or getattr(self, "genesis_image", None)):
            for a in group_a:
                for b in group_b:
                    ip_b = self.nodes[b].beacon_ip
                    ip_a = self.nodes[a].beacon_ip
                    self._netns(self.nodes[a].beacon_name,
                                f"iptables -A INPUT -s {ip_b} -j DROP; iptables -A OUTPUT -d {ip_b} -j DROP")
                    self._netns(self.nodes[b].beacon_name,
                                f"iptables -A INPUT -s {ip_a} -j DROP; iptables -A OUTPUT -d {ip_a} -j DROP")
            self._active_partitions.append((list(group_a), list(group_b)))
            return
        # Fallback when container image lacks iptables: move group_b onto an isolated bridge network
        # while keeping each node's beacon/EL/validator connected to each other on that bridge.
        pnet = f"{self.net}-part-{len(self._part_nets)}"
        sh("docker", "network", "create", "--label", "eipbench.mnd=1",
           "--label", f"eipbench.mnd.run={self.run}",
           "--label", f"eipbench.mnd.driver={self.driver_run}", *docker_labels(), pnet)
        for b in group_b:
            nd = self.nodes[b]
            cnames = [c for c in (nd.el_name, nd.beacon_name, nd.validator_name) if c]
            for c in cnames:
                sh("docker", "network", "connect", pnet, c)
                sh("docker", "network", "disconnect", self.net, c)
            nd.beacon_ip = self._container_ip(nd.beacon_name)
            nd.beacon_port = self._host_port(nd.beacon_name, 3500)
            nd.el_rpc_port = self._host_port(nd.el_name, 8545)
        self._part_nets.append((pnet, list(group_b)))
        self._active_partitions.append((list(group_a), list(group_b)))

    def heal(self) -> None:
        """Restore full L3 connectivity across all beacon nodes and re-establish trusted peering."""
        if self._part_nets:
            for pnet, group_b in reversed(self._part_nets):
                for b in group_b:
                    nd = self.nodes[b]
                    cnames = [c for c in (nd.el_name, nd.beacon_name, nd.validator_name) if c]
                    for c in cnames:
                        sh("docker", "network", "connect", self.net, c, check=False)
                        sh("docker", "network", "disconnect", pnet, c, check=False)
                    nd.beacon_ip = self._container_ip(nd.beacon_name)
                    nd.beacon_port = self._host_port(nd.beacon_name, 3500)
                    nd.el_rpc_port = self._host_port(nd.el_name, 8545)
                sh("docker", "network", "rm", pnet, check=False)
            self._part_nets.clear()
        for nd in self.nodes:
            self._netns(nd.beacon_name, "iptables -F INPUT; iptables -F OUTPUT", check=False)
        self._active_partitions.clear()
        self._mesh_trusted_peers()

    def delay_peer(self, node_idx: int, ms: int = 200, jitter_ms: int = 0, loss_pct: float = 0.0) -> bool:
        """Apply `tc netem` latency/jitter/packet-loss on `node_idx`'s beacon container eth0.
        Returns True if netem was applied, False if the container image lacks `tc` or NET_ADMIN."""
        cmd = f"tc qdisc replace dev eth0 root netem delay {ms}ms"
        if jitter_ms > 0:
            cmd += f" {jitter_ms}ms"
        if loss_pct > 0:
            cmd += f" loss {loss_pct}%"
        r = self._netns(self.nodes[node_idx].beacon_name, f"command -v tc >/dev/null 2>&1 && {cmd}", check=False)
        return r.returncode == 0

    def clear_netem(self, node_idx: int) -> None:
        self._netns(self.nodes[node_idx].beacon_name, "command -v tc >/dev/null 2>&1 && tc qdisc del dev eth0 root",
                    check=False)

    def kill_and_restart(self, node_idx: int, *, role: str = "beacon", sig: str = "SIGKILL") -> None:
        nd = self.nodes[node_idx]
        cname = {"beacon": nd.beacon_name, "validator": nd.validator_name, "el": nd.el_name}[role]
        if not cname:
            raise Fail(f"node {node_idx} has no {role} container")
        sh("docker", "kill", "-s", sig, cname)
        # Wait for the container to actually stop (especially on SIGTERM) before calling `docker start`.
        stopped = False
        deadline = time.time() + 20.0
        while time.time() < deadline:
            r = sh("docker", "inspect", "-f", "{{.State.Running}}", cname, check=False)
            if r.returncode == 0 and r.stdout.strip() == "false":
                stopped = True
                break
            time.sleep(0.25)
        if not stopped:
            sh("docker", "kill", "-s", "SIGKILL", cname, check=False)
            sh("docker", "wait", cname, check=False)
        sh("docker", "start", cname)
        if role == "beacon":
            nd.beacon_port = self._host_port(cname, 3500)
            nd.beacon_ip = self._container_ip(cname)
            self.retrust_node(node_idx, timeout=45.0)
        elif role == "el":
            nd.el_rpc_port = self._host_port(cname, 8545)

    def assert_finalized_consensus(self, node_indices: list[int] | None = None,
                                   min_epoch: int | None = None, timeout: float = 240.0) -> dict:
        """Wait until all specified nodes agree on identical finalized epoch + finalized root + head root."""
        idxs = list(range(len(self.nodes))) if node_indices is None else list(node_indices)
        deadline = time.time() + timeout
        last_snap: dict[int, Any] = {}
        while time.time() < deadline:
            snap = {}
            ok = True
            for i in idxs:
                try:
                    slot, hroot = self.head_info(i)
                    f_ep, f_root, j_ep, _ = self.finality(i)
                    snap[i] = {"slot": slot, "head_root": hroot, "fin_epoch": f_ep, "fin_root": f_root, "just_epoch": j_ep}
                except Exception as e:  # noqa: BLE001
                    snap[i] = {"error": str(e)[:120]}
                    ok = False
            last_snap = snap
            if ok and snap:
                fin_epochs = {v["fin_epoch"] for v in snap.values()}
                fin_roots = {v["fin_root"] for v in snap.values()}
                head_roots = {v["head_root"] for v in snap.values()}
                if len(fin_epochs) == 1 and len(fin_roots) == 1 and len(head_roots) == 1:
                    ep = next(iter(fin_epochs))
                    if min_epoch is None or ep >= min_epoch:
                        return snap
            time.sleep(1.0)
        raise Fail(f"nodes {idxs} did not reach finalized consensus (min_epoch={min_epoch}): {last_snap}")

    def capture_log_tails(self, lines: int = 25) -> dict[str, str]:
        out: dict[str, str] = {}
        for nd in self.nodes:
            for tag, cname in ((f"beacon-{nd.index}", nd.beacon_name), (f"el-{nd.index}", nd.el_name)):
                r = sh("docker", "logs", "--tail", str(lines), cname, check=False)
                out[tag] = (r.stderr.decode(errors="replace") + r.stdout.decode(errors="replace"))[-1200:]
        return out

    def stop(self) -> None:
        for cname in reversed(self.containers):
            sh("docker", "rm", "-f", cname, check=False)
        self.containers.clear()
        for pnet, _ in reversed(self._part_nets):
            sh("docker", "network", "rm", pnet, check=False)
        self._part_nets.clear()
        sh("docker", "network", "rm", self.net, check=False)
        shutil.rmtree(self.w, ignore_errors=True)


def cl_sigkill_crash_recovery(
    el_role: ELRole,
    cl_role: CLRole,
    genesis_image: str,
    run_id: str,
    *,
    validator_split: tuple[int, ...] = (14, 13, 5),
    kill_idx: int = 2,
    params: PC.ForkParams | None = None,
    cl_config: dict | None = None,
    pre_kill_epoch: int = 5,
    pre_kill_min_fin_epoch: int = 3,
    post_kill_epoch: int = 7,
    post_kill_min_fin_epoch: int = 5,
    before_kill: Callable[[MultiNodeDevnet], Any] | None = None,
    after_recover: Callable[[MultiNodeDevnet, dict, Any], str | None] | None = None,
) -> str:
    """Reusable generic CL SIGKILL crash-recovery scenario with optional task-specific hooks."""
    nodes = [(el_role, cl_role, n) for n in validator_split]
    p = params or PC.ForkParams(seconds_per_slot=4, gloas_epoch=1, benchfork_epoch=2)
    all_idxs = list(range(len(nodes)))
    with MultiNodeDevnet(nodes, genesis_image=genesis_image, params=p, cl_config=cl_config,
                         genesis_delay=30, run_id=f"{run_id}c1") as net:
        def _run() -> str:
            spe = net.sched.slots_per_epoch
            net.wait_slot(pre_kill_epoch * spe + 2, node_idx=0, timeout=240)
            net.assert_finalized_consensus(all_idxs, min_epoch=pre_kill_min_fin_epoch, timeout=150)
            pre_ctx = before_kill(net) if before_kill else None
            net.kill_and_restart(kill_idx, role="beacon", sig="SIGKILL")
            net.wait_slot(post_kill_epoch * spe + 2, node_idx=0, timeout=180)
            snap = net.assert_finalized_consensus(all_idxs, min_epoch=post_kill_min_fin_epoch, timeout=180)
            if after_recover:
                detail = after_recover(net, snap, pre_ctx)
                if detail:
                    return detail
            return f"SIGKILL node {kill_idx} recovered; fin_epoch={snap[kill_idx]['fin_epoch']}"
        return net.run_with_logs(_run)


def cl_partition_reorg_across_epoch(
    el_role: ELRole,
    cl_role: CLRole,
    genesis_image: str,
    run_id: str,
    *,
    validator_split: tuple[int, ...] = (14, 13, 5),
    minority: tuple[int, ...] = (2,),
    params: PC.ForkParams | None = None,
    cl_config: dict | None = None,
    start_epoch: int = 3,
    partition_epochs: int = 2,
    post_heal_min_fin_epoch: int = 4,
    after_heal: Callable[[MultiNodeDevnet, dict, bool], str | None] | None = None,
) -> str:
    """Reusable generic CL L3 partition & post-heal cross-epoch reorg scenario with optional hook."""
    nodes = [(el_role, cl_role, n) for n in validator_split]
    p = params or PC.ForkParams(seconds_per_slot=4, gloas_epoch=1, benchfork_epoch=2)
    all_idxs = list(range(len(nodes)))
    min_list = list(minority)
    maj_list = [i for i in all_idxs if i not in min_list]
    with MultiNodeDevnet(nodes, genesis_image=genesis_image, params=p, cl_config=cl_config,
                         genesis_delay=30, run_id=f"{run_id}c2") as net:
        def _run() -> str:
            spe = net.sched.slots_per_epoch
            net.wait_slot(start_epoch * spe + 2, node_idx=maj_list[0], timeout=180)
            net.assert_finalized_consensus(all_idxs, timeout=120)
            net.partition(min_list, maj_list)
            start_sl, _ = net.head_info(maj_list[0])
            net.wait_slot(start_sl + partition_epochs * spe + 3, node_idx=maj_list[0], timeout=180)
            _, r_maj = net.head_info(maj_list[0])
            _, r_min = net.head_info(min_list[0])
            diverged = r_maj != r_min
            net.heal()
            snap = net.assert_finalized_consensus(all_idxs, min_epoch=post_heal_min_fin_epoch, timeout=240)
            if after_heal:
                detail = after_heal(net, snap, diverged)
                if detail:
                    return detail
            return f"diverged={diverged} fin_epoch={snap[min_list[0]]['fin_epoch']}"
        return net.run_with_logs(_run)


def cl_fresh_genesis_sync(
    el_role: ELRole,
    cl_role: CLRole,
    genesis_image: str,
    run_id: str,
    *,
    validator_split: tuple[int, ...] = (12, 10, 10, 0),
    sync_idx: int = 3,
    params: PC.ForkParams | None = None,
    cl_config: dict | None = None,
    advance_epoch: int = 6,
    min_fin_epoch: int = 4,
    after_sync: Callable[[MultiNodeDevnet, dict], str | None] | None = None,
) -> str:
    """Reusable generic CL late-joining fresh-genesis sync scenario with optional hook."""
    nodes = [(el_role, cl_role, n) for n in validator_split]
    p = params or PC.ForkParams(seconds_per_slot=4, gloas_epoch=1, benchfork_epoch=2)
    all_idxs = list(range(len(nodes)))
    active_idxs = [i for i in all_idxs if i != sync_idx]
    with MultiNodeDevnet(nodes, genesis_image=genesis_image, params=p, cl_config=cl_config,
                         genesis_delay=30, run_id=f"{run_id}c3") as net:
        def _run() -> str:
            spe = net.sched.slots_per_epoch
            net.stop_and_wipe_beacon(sync_idx)
            net.wait_slot(advance_epoch * spe + 2, node_idx=active_idxs[0], timeout=240)
            net.assert_finalized_consensus(active_idxs, min_epoch=min_fin_epoch, timeout=150)
            net.wipe_and_start_fresh_sync(sync_idx, peers=active_idxs)
            snap = net.assert_finalized_consensus(all_idxs, min_epoch=min_fin_epoch, timeout=240)
            if after_sync:
                detail = after_sync(net, snap)
                if detail:
                    return detail
            return f"fresh-synced node {sync_idx} to fin_epoch={snap[sync_idx]['fin_epoch']}"
        return net.run_with_logs(_run)


def run_cl_verifier_cli(
    checks: dict[str, Callable[..., Any]],
    *,
    argv: list[str] | None = None,
) -> int:
    """Standard CLI runner for CL `prysm_cl_plugin_driver` verifier scripts.

    Supports check callbacks with signature `(el_role, cl_role, genesis_image, run_id)` or
    `(el_role, cl_role, genesis_image, run_id, prysm_tree)` (auto-detected via inspect).
    Eliminates repeated argparse/JSON/error-handling boilerplate across CL verifier files.
    """
    import inspect

    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--prysm-tree", default="")
    ap.add_argument("--el-role", required=True)
    ap.add_argument("--cl-role", required=True)
    ap.add_argument("--genesis-image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--checks", nargs="+", required=True)
    a = ap.parse_args(argv)
    exit_on_sigterm()
    el_role = role_from_spec(json.loads(a.el_role))
    cl_role = role_from_spec(json.loads(a.cl_role))
    run_id = a.run_id or secrets.token_hex(3)

    results: dict[str, dict] = {}
    for name in a.checks:
        fn = checks.get(name)
        if fn is None:
            results[name] = {"pass": False, "harness_error": True, "detail": f"unknown check {name!r}", "seconds": 0.0}
            continue
        t0 = time.time()
        try:
            sig = inspect.signature(fn)
            n_params = len(sig.parameters)
            if n_params >= 5:
                det = fn(el_role, cl_role, a.genesis_image, run_id, a.prysm_tree)
            else:
                det = fn(el_role, cl_role, a.genesis_image, run_id)
            if isinstance(det, dict) and "pass" in det:
                rec = {"seconds": round(time.time() - t0, 2), **det}
            else:
                rec = {"pass": True, "detail": str(det or "")[:2000], "seconds": round(time.time() - t0, 2)}
            results[name] = rec
        except Fail as e:
            results[name] = {"pass": False, "detail": str(e)[:2500], "seconds": round(time.time() - t0, 2)}
        except HarnessError as e:
            results[name] = {"pass": False, "harness_error": True, "detail": str(e)[:2500], "seconds": round(time.time() - t0, 2)}
        except Exception as e:  # noqa: BLE001
            results[name] = {"pass": False, "detail": f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1000:]}"[:2500],
                             "seconds": round(time.time() - t0, 2)}
    Path(a.out).write_text(json.dumps({"checks": results}, indent=1))
    return 0 if all(v.get("pass") for v in results.values()) else 1


@dataclass
class MultiNodeCtx:
    eip: str
    el_role: ELRole
    cl_role: CLRole
    genesis_image: str
    ref_el_role: ELRole | None = None
    ref_cl_role: CLRole | None = None
    eels_src: str | None = None
    run_id: str = ""


def _load_verifier(task: str, filename: str = "multi_node_devnet.py") -> None:
    """Import `<task dir>/verifiers/<filename>` with sys.modules aliasing to prevent double-import splits."""
    p = task_dir(task) / "verifiers" / filename
    mod_name = f"eip_bench_task_mnd_{re.sub(r'\W', '_', task_name(task))}"
    load_verifier_module(p, mod_name, "eip_bench.scorers.multi_node_devnet", sys.modules[__name__])


def cleanup_mnd_run(run_id: str) -> None:
    for label in (f"eipbench.mnd.driver={run_id}", f"eipbench.mnd.run={run_id}"):
        cleanup_docker_by_label(label)
        nets = docker("network", "ls", "-q", "--filter", f"label={label}", check=False).split()
        for net in nets:
            sh("docker", "network", "rm", net, check=False)
    sh("docker", "network", "rm", f"{PREFIX}{run_id}-net", check=False)


def score_multi_node_devnet(
    run_dir: str | Path,
    task: str,
    *,
    el_role: ELRole | Callable[[dict], ELRole] | None = None,
    cl_role: CLRole | Callable[[dict], CLRole] | None = None,
    ref_el_role: ELRole | None = None,
    ref_cl_role: CLRole | None = None,
    scenarios: list[str] | None = None,
    timeout: int = 2400,
    build_timeout: int = 3600,
    config_kind: str = "multi_node_devnet",
) -> MultiNodeResult:
    """Run all configured `multi_node_devnet` scenarios for `task` in the specs venv driver."""
    t0 = time.time()
    cfg = task_groups(task, config_kind)
    if cfg is None:
        raise HarnessError(f"no {config_kind}.json for {task}")
    names = list(scenarios) if scenarios is not None else [g["group"] for g in cfg.get("groups") or []]
    if not names:
        raise HarnessError(f"{config_kind}.json for {task} lists no scenarios")
    extra: dict = {}
    try:
        el = el_role(extra) if callable(el_role) else (el_role or geth_el_role(base_tree(task, "go_ethereum"), build_timeout, extra))
        cl = cl_role(extra) if callable(cl_role) else (cl_role or prysm_cl_role(base_tree(task, "prysm"), build_timeout, extra))
    except CandidateBuildError as e:
        return MultiNodeResult({n: False for n in names}, {n: {"pass": False, "detail": str(e)[-1500:]} for n in names},
                               0.0, round(time.time() - t0, 1), {**extra, "error": str(e)[-2000:]})
    try:
        genesis_img, _, _ = ensure_image("prysm", base_tree(task, "prysm"), build_timeout)
    except Exception as e:  # noqa: BLE001
        raise HarnessError(f"multi_node_devnet base genesis prysm build failed: {e}") from e

    def cmd(out: Path, run_id: str) -> list[str]:
        args = [
            str(SPECS_PY), "-m", "eip_bench.scorers.multi_node_devnet",
            "--task", task_name(task), "--el-role", json.dumps(el.spec()), "--cl-role", json.dumps(cl.spec()),
            "--genesis-image", genesis_img, "--out", str(out), "--run-id", run_id,
            "--verifier", "cross_interop.py" if config_kind == "cross_interop" else "multi_node_devnet.py",
            "--scenarios", *names,
        ]
        if ref_el_role is not None:
            args += ["--ref-el-role", json.dumps(ref_el_role.spec())]
        if ref_cl_role is not None:
            args += ["--ref-cl-role", json.dumps(ref_cl_role.spec())]
        return args

    per, sc_res = run_cl_verifier_driver(
        "multi_node_devnet", cmd, names, prefix="mnd-res-", timeout=timeout,
        cleanup_fn=cleanup_mnd_run, result_keys=("scenarios",),
    )
    return MultiNodeResult(per, sc_res, round(sum(per.values()) / len(per), 3), round(time.time() - t0, 1), extra)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--el-role", required=True)
    ap.add_argument("--cl-role", required=True)
    ap.add_argument("--genesis-image", required=True)
    ap.add_argument("--ref-el-role")
    ap.add_argument("--ref-cl-role")
    ap.add_argument("--verifier", default="multi_node_devnet.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--scenarios", nargs="+", required=True)
    a = ap.parse_args()
    exit_on_sigterm()
    _load_verifier(a.task, a.verifier)
    ctx = MultiNodeCtx(
        eip=a.task,
        el_role=role_from_spec(json.loads(a.el_role)),
        cl_role=role_from_spec(json.loads(a.cl_role)),
        genesis_image=a.genesis_image,
        ref_el_role=role_from_spec(json.loads(a.ref_el_role)) if a.ref_el_role else None,
        ref_cl_role=role_from_spec(json.loads(a.ref_cl_role)) if a.ref_cl_role else None,
        run_id=a.run_id or secrets.token_hex(3),
    )
    results = exec_registered_cases(SCENARIOS, a.scenarios, ctx, fail_exc=Fail, item_label="scenario")
    Path(a.out).write_text(json.dumps({"scenarios": results}, indent=1))


if __name__ == "__main__":
    main()
