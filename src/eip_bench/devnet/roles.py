"""The two client roles of the pair devnet: an EL role and a CL role, so any EL client can run with any CL client.

`Devnet` (pair/devnet.py) owns everything shared: the docker network, the work dir `/w` (mounted read-only into every
node), genesis generation (the task's BASE Prysm `prysmctl`), the JWT, the engine proxy, the host-side APIs, waiting,
logs and cleanup. A role owns only what is client-specific: its genesis files, its command lines, how its second
(syncing) node finds the first, and how its validators are paused. Roles never talk to docker directly; they start
containers with `Devnet.run_container`, so every container gets the devnet's name prefix and lifecycle labels and is
removed by `Devnet.stop` / `cleanup_run`.

Lifecycle, as `Devnet.start` drives it:

    d._prepare():  shared genesis -> /w/config.yaml (CL chain config, BENCHFORK_FORK_EPOCH), /w/genesis.ssz,
                   /w/genesis.json, /w/el-genesis.json (geth-format chain config with amsterdamTime / benchForkTime),
                   /w/jwt; then  el.write_genesis(d)  and  cl.prepare(d)  (client files: chainspec, keystores, wallet)
    el.start(d, 0)                         primary EL node; host ports under d.ports["el"], d.ports["auth"]
    cl.start(d, el.engine_url(d, 0))       primary beacon node (+ validator client, or in-process validators);
                                           host port d.ports["beacon"]   (the URL is the engine proxy's when it runs)
    ... scenarios ...
    el.start(d, 1); cl.start_sync(d, el.engine_url(d, 1))     the second, syncing pair (no validators):
                                           d.ports["el2"], d.ports["auth2"], d.ports["beacon2"]
    d.stop()                               removes every container the roles started, the network, the work dir

Endpoints scenarios use are role-independent: `d.el_rpc(..., port_key="el"|"el2")`, `d.engine(..., port_key="auth"|
"auth2")` (JWT `d.secret`, the same bytes as /w/jwt), `d.beacon_api(path, port_key="beacon"|"beacon2")`. Container
names: `d.name(role.names[i])` (EL) / `d.name(role.beacon_names[i])`, `d.name(role.validator_names[j])` (CL), so logs
are `d.logs(name)`.

A role crosses the process boundary (host scorer -> the driver in the specs venv) as its spec, `role.spec()` =
{"ref": "module:Class", "image": ..., "options": {...}} (JSON), rebuilt with `role_from_spec`. Role modules must import
with the standard library only (the specs venv has no harness dependencies).

`capabilities`: what a scenario may require beyond the role interface (Scenario.requires). A scenario whose
requirements the roles lack is client-specific: `unsupported_scenarios` names it, and the CL adapter's `pair` hook
decides (the default reports the whole pair component not-supported, never a 0).
"""
from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import sys
import time
from typing import TYPE_CHECKING, Any

from . import config as C

if TYPE_CHECKING:
    from .cluster import Devnet

# capability names (Scenario.requires); the role interface itself (raw_block, raw_header, txpool_content,
# pause_validators, gas_limit) is what every role is expected to provide, these mark what is optional
CAP_PAUSE_VALIDATORS = "pause_validators"            # CL: validators can be stopped and resumed while the beacon node runs
CAP_VALIDATOR_GAS_LIMIT = "validator_gas_limit"      # CL: the validator's suggested (target) gas limit can be set
CAP_ETH_GET_HEADER = "eth_getHeaderByNumber"         # EL: eth_getHeaderByNumber RPC (geth, Reth, Nethermind)


class Role:
    """Common part of both roles: the image, options, and the spec round trip."""

    client = ""                         # registry name ("geth", "prysm")
    capabilities: frozenset[str] = frozenset()

    def __init__(self, image: str, **options: Any):
        self.image = image
        self.options = options

    def spec(self) -> dict:
        return {"ref": f"{type(self).__module__}:{type(self).__qualname__}", "image": self.image, "options": self.options}

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.image!r}, {self.options!r})"


def role_from_spec(spec: dict) -> Role:
    mod, _, cls = spec["ref"].partition(":")
    return getattr(importlib.import_module(mod), cls)(spec["image"], **(spec.get("options") or {}))


class ELRole(Role):
    """The execution client of the devnet: node 0 (primary, driven by the beacon node of `CLRole.start`) and node 1
    (the syncing node of `CLRole.start_sync`). Every node serves JSON-RPC on `rpc_port` and the Engine API (JWT /w/jwt)
    on `auth_port`, publishes them as d.ports["el" / "auth" + suffix] (suffix "" / "2"), and starts from the shared
    genesis (`write_genesis`). Peering: discovery off, but room for a peer (geth --nodiscover, its default --maxpeers)
    and the admin + net RPC namespaces: a CL role whose syncing beacon node does not hand its EL every payload peers EL
    node 1 with node 0 (admin_nodeInfo, admin_addPeer, net_peerCount: LighthouseCL._peer_els)."""

    names: tuple[str, str] = ("el", "el2")       # container roles of node 0 / node 1
    rpc_port, auth_port = 8545, 8551
    mem, cpus = C.GETH_MEM, C.GETH_CPUS
    entrypoint = "/bin/sh"

    @staticmethod
    def suffix(i: int) -> str:
        return "" if i == 0 else str(i + 1)

    # ---- genesis
    def write_genesis(self, d: "Devnet") -> None:
        """Write this client's genesis files into d.w from the shared ones (d.w/el-genesis.json: geth-format genesis,
        config.amsterdamTime / benchForkTime / blobSchedule, alloc incl. system contracts and funded accounts).
        Default: nothing (the client reads el-genesis.json)."""

    # ---- start
    def _cmd(self) -> list[str]:
        raise NotImplementedError

    def start(self, d: "Devnet", i: int) -> None:
        d.run_container(self.names[i], self.image, self._cmd(), mem=self.mem, cpus=self.cpus,
                        ports=self.node_ports(i), mounts=[f"{d.w}:/w:ro"], entrypoint=self.entrypoint)

    def engine_url(self, d: "Devnet", i: int) -> str:
        """Engine API URL of node i inside the devnet network (what the beacon node, or the engine proxy, dials)."""
        return f"http://{d.name(self.names[i])}:{self.auth_port}"

    def node_ports(self, i: int) -> dict[int, str]:
        s = self.suffix(i)
        return {self.rpc_port: "el" + s, self.auth_port: "auth" + s}

    # ---- reads the harness needs that are not in the standard eth_ namespace
    def raw_block(self, d: "Devnet", n: int, port_key: str = "el") -> str:
        """RLP of block n, 0x-hex (the EELS replay oracle's input)."""
        return d.el_rpc("debug_getRawBlock", hex(n), port_key=port_key)

    def raw_header(self, d: "Devnet", n: int, port_key: str = "el") -> str:
        """RLP of the header of block n, 0x-hex."""
        return d.el_rpc("debug_getRawHeader", hex(n), port_key=port_key)

    def txpool_content(self, d: "Devnet", port_key: str = "el") -> dict:
        """{"pending": {addr: {nonce: tx}}, "queued": {...}} (geth's txpool_content shape)."""
        return d.el_rpc("txpool_content", port_key=port_key)


class CLRole(Role):
    """The consensus client of the devnet: beacon node 0 with the validators of interop keys 0..N-1 (a separate
    validator client or in-process), and beacon node 1 (no validators) that syncs from node 0. Beacon API on
    `http_port`, published as d.ports["beacon" + suffix]. Options every CL role takes: `beacon_flags`,
    `validator_flags` (raw client flags, for manual runs), `gas_limit` (the validators' suggested gas limit, None: the
    client default)."""

    beacon_names: tuple[str, str] = ("beacon", "beacon2")
    validator_names: tuple[str, ...] = ("validator",)
    http_port = 3500
    beacon_mem, beacon_cpus = C.BEACON_MEM, C.BEACON_CPUS
    validator_mem, validator_cpus = C.VALIDATOR_MEM, C.VALIDATOR_CPUS
    # extra engine_proxy flags this CL needs for the scenarios' rewrites to have the effect they have on Prysm
    # (Devnet._start_proxy; engine_proxy/main.go): none by default
    proxy_flags: tuple[str, ...] = ()

    # ---- genesis
    def prepare(self, d: "Devnet") -> None:
        """Client files from the shared genesis, before any node starts: d.w/config.yaml (chain config, minimal
        preset, BENCHFORK_FORK_EPOCH), d.w/genesis.ssz, keystores (`d.write_keystores`), wallets."""

    # ---- start
    def start(self, d: "Devnet", engine_url: str) -> None:
        """Beacon node 0 on `engine_url` (JWT /w/jwt) and the validators."""
        raise NotImplementedError

    def start_sync(self, d: "Devnet", engine_url: str, fresh: bool = False) -> None:
        """(Re)start beacon node 1 on `engine_url`, peered with node 0, no validators. fresh=True: remove the old
        container first (a new p2p identity and datadir)."""
        raise NotImplementedError

    # ---- validators
    def pause_validators(self, d: "Devnet") -> None:
        """Stop every validator duty (no attestations, no proposals) until `resume_validators`; the beacon node keeps
        running. Default: `docker pause` the validator client containers."""
        from .cluster import docker
        for n in self.validator_names:
            docker("pause", d.name(n))

    def resume_validators(self, d: "Devnet") -> None:
        from .cluster import docker
        for n in self.validator_names:
            docker("unpause", d.name(n))


CL_CAPS = frozenset({CAP_PAUSE_VALIDATORS, CAP_VALIDATOR_GAS_LIMIT})


def unsupported_scenarios(scenarios, el: ELRole, cl: CLRole) -> dict[str, tuple[str, str]]:
    """{scenario name: (client, why)} for the scenarios whose `requires` the two roles do not provide; `client` is the
    role that lacks it (a CL capability, or "cl:<client>": the CL; else the EL)."""
    have = el.capabilities | cl.capabilities | {f"el:{el.client}", f"cl:{cl.client}"}
    out = {}
    for s in scenarios:
        miss = [r for r in getattr(s, "requires", ()) if r not in have]
        if miss:
            who = cl.client if any(r in CL_CAPS or r.startswith("cl:") for r in miss) else el.client
            out[s.name] = (who, f"needs {', '.join(miss)}")
    return out


# ====================================================================== geth
class GethEL(ELRole):
    """geth: /geth in the candidate image (hive_runner/Dockerfile.cand), datadir initialised from el-genesis.json."""

    client = "geth"
    names = ("geth", "geth2")
    capabilities = frozenset({CAP_ETH_GET_HEADER})

    def _cmd(self) -> list[str]:
        flags = self.options.get("flags") or ()
        return ["-c", "/geth --datadir /d init /w/el-genesis.json >/tmp/init.log 2>&1 || { cat /tmp/init.log; exit 3; }; "
                f"exec /geth --datadir /d --networkid {C.CHAIN_ID} --nodiscover --syncmode full --cache 128 "
                "--http --http.addr 0.0.0.0 --http.port 8545 --http.vhosts '*' --http.api eth,debug,net,txpool,miner,web3,admin "
                "--authrpc.addr 0.0.0.0 --authrpc.port 8551 --authrpc.vhosts '*' --authrpc.jwtsecret /w/jwt --verbosity 3 "
                f"{' '.join(flags)} "]


# ====================================================================== Prysm
class PrysmCL(CLRole):
    """Prysm (pair/Dockerfile.prysm, minimal preset): beacon-chain + a separate validator client with a Prysm wallet of
    the interop keystores (imported once, cached by validator count)."""

    client = "prysm"
    capabilities = frozenset({CAP_PAUSE_VALIDATORS, CAP_VALIDATOR_GAS_LIMIT})

    def prepare(self, d: "Devnet") -> None:
        """Keystores for interop keys 0..N-1, imported once into a cached wallet (keys are fixed)."""
        import shutil

        from ..config import CACHE
        from .cluster import HOST_USER, DevnetError, docker, docker_labels
        wallet = CACHE / f"wallet-{d.validators}"
        if (wallet / ".done").exists():
            shutil.copytree(wallet, d.w / "wallet")
            (d.w / "pw").write_text("eipbench")
            return
        d.write_keystores(d.w / "keys", "eipbench")
        (d.w / "pw").write_text("eipbench")
        (d.w / "wallet").mkdir()
        docker("run", "--rm", "--cpus", "0.5", "--label", "eipbench.pair=1", *docker_labels(), *HOST_USER, "-v", f"{d.w}:/w", "--entrypoint", "validator", self.image, "accounts", "import",
               "--accept-terms-of-use", "--keys-dir=/w/keys", "--wallet-dir=/w/wallet", "--wallet-password-file=/w/pw",
               "--account-password-file=/w/pw")
        if not any((d.w / "wallet").rglob("*")):
            raise DevnetError("keystore import produced no wallet")
        shutil.rmtree(d.w / "keys")
        CACHE.mkdir(parents=True, exist_ok=True)
        shutil.copytree(d.w / "wallet", wallet, dirs_exist_ok=True)
        (wallet / ".done").write_text("1")

    def beacon_args(self, engine_url: str, extra: list[str]) -> list[str]:
        return ["--accept-terms-of-use", "--datadir=/tmp/bn", "--chain-config-file=/w/config.yaml", "--genesis-state=/w/genesis.ssz",
                f"--execution-endpoint={engine_url}", "--jwt-secret=/w/jwt", "--rpc-host=0.0.0.0", "--http-host=0.0.0.0",
                "--http-port=3500", "--grpc-gateway-corsdomain=*", f"--suggested-fee-recipient={C.FEE_RECIPIENT}",
                "--contract-deployment-block=0", f"--deposit-contract={C.DEPOSIT_CONTRACT}", "--supernode", "--verbosity=" + os.environ.get("PAIR_BEACON_VERBOSITY", "info"),
                "--disable-monitoring", "--force-clear-db", *extra, *(self.options.get("beacon_flags") or ())]

    def validator_args(self, d: "Devnet") -> list[str]:
        gl = self.options.get("gas_limit")
        return ["--accept-terms-of-use", "--wallet-dir=/w/wallet", "--wallet-password-file=/w/pw", "--chain-config-file=/w/config.yaml",
                f"--beacon-rpc-provider={d.name(self.beacon_names[0])}:4000", f"--suggested-fee-recipient={C.FEE_RECIPIENT}",
                "--datadir=/tmp/vc", "--force-clear-db", "--disable-monitoring", *(self.options.get("validator_flags") or ()),
                *([f"--suggested-gas-limit={gl}"] if gl is not None else [])]

    def start(self, d: "Devnet", engine_url: str) -> None:
        wmount = f"{d.w}:/w:ro"
        # Do NOT pass --no-discovery on beacon1: Prysm's RefreshENR early-returns without a dv5 listener,
        # leaving MetaDataV2.CustodyGroupCount at 0 even with --supernode; a syncing peer then falls back to
        # 4 custody columns and cannot fetch all 128 PeerDAS data columns for any post-Fulu/Gloas blob block.
        # With no bootstrap nodes inside the isolated Docker bridge network, local ENR updates cleanly with zero
        # external traffic.
        d.run_container(self.beacon_names[0], self.image,
                        self.beacon_args(engine_url, ["--min-sync-peers=0", "--minimum-peers-per-subnet=0", "--p2p-tcp-port=13000",
                                                      "--p2p-udp-port=12000", *self.SERVE_BURST_FLAGS]),
                        mem=self.beacon_mem, cpus=self.beacon_cpus, ports={self.http_port: "beacon"}, mounts=[wmount], entrypoint="beacon-chain")
        d.run_container(self.validator_names[0], self.image, self.validator_args(d),
                        mem=self.validator_mem, cpus=self.validator_cpus, mounts=[wmount], entrypoint="validator")

    # Range-sync request size of the syncing node, and the burst (in requests) its own request rate limiter allows.
    # Prysm's initial sync (pinned commit) cuts a block batch that crosses Fulu -> Gloas right after the first Gloas
    # block, so the batch's first window [start, start + limit) ends at the Gloas fork slot. Its queue state machine for
    # that window is only retired once the head reaches the window's end, so it re-fetches the same pre-Gloas blocks,
    # cuts them again and gets "block is already processed" while the windows above it fail with "doesn't have a parent
    # in db"; the queue leaves the fork slot only when every window is skipped at the same tick (resetFromSlot(head +
    # 1)), which on a chain finalized past the first windows (a long scenario phase, or the fresh restart minutes later)
    # can take longer than the scenario's wait or never happen: the second pair stuck at head 8 (the Gloas fork slot).
    # With the limit = SLOTS_PER_EPOCH the windows start at multiples of it from genesis, so no window crosses the Gloas
    # fork (an epoch boundary) and none is cut. The default burst (2 x limit, refilled at `limit` blocks per 30 s) would
    # make 8-block requests crawl; the burst factor lets the whole chain be requested without waiting for the limiter.
    SYNC_BURST_FACTOR = 256
    # beacon1 serves those requests: its per-peer limits (blocks and envelopes: --block-batch-limit per 30 s, burst
    # x burst factor = 128 by default; data columns likewise) would refuse a fast syncing peer, down-score it and
    # disconnect it after 5 refusals. They only bound what beacon1 serves to its peers (beacon2 is its only one).
    # What still bounds beacon2 is beacon1's request-count limit (10 requests/s per peer, burst 20, not configurable):
    # an epoch batch costs two requests (blocks, envelopes; data columns only with blobs); measured 8.7/s on average
    # while beacon2 range-synced 311 slots in 10 s on an idle Mac.
    SERVE_BURST_FLAGS = ("--block-batch-limit-burst-factor=64", "--data-column-batch-limit-burst-factor=64")

    def sync_batch_flags(self, d: "Devnet") -> list[str]:
        limit = d.params.slots_per_epoch
        return [f"--block-batch-limit={limit}", f"--block-batch-limit-burst-factor={self.SYNC_BURST_FACTOR}"]

    def start_sync(self, d: "Devnet", engine_url: str, fresh: bool = False) -> None:
        """beacon2 peered with beacon1 by its libp2p id. fresh=True removes the old container first: a new p2p identity
        and datadir. `docker restart` kept the identity, which beacon1 may have down-scored while the host was loaded, and
        the restarted node then never found a peer again ("suitable=0"; c6, Haiku Small run 3). Range sync in windows of
        one epoch (`sync_batch_flags`), so no batch is cut at the Gloas fork."""
        from .cluster import DevnetError, docker
        b1, b2 = self.beacon_names
        if fresh:
            docker("rm", "-f", d.name(b2), check=False)
        m = re.search(r"peer id of (\S+)", d.logs(b1, "all"))   # --no-discovery: no ENR, so no /node/identity
        if not m:
            raise DevnetError("beacon peer id not found in logs")
        peer_id = m.group(1)
        ip = docker("inspect", "-f", "{{(index .NetworkSettings.Networks \"%s\").IPAddress}}" % d.net, d.name(b1)).strip()
        d.run_container(b2, self.image,
                        self.beacon_args(engine_url, ["--min-sync-peers=1", "--minimum-peers-per-subnet=0", "--no-discovery",
                                                      "--p2p-tcp-port=13000", f"--peer=/ip4/{ip}/tcp/13000/p2p/{peer_id}",
                                                      *self.sync_batch_flags(d)]),
                        mem=self.beacon_mem, cpus=self.beacon_cpus, ports={self.http_port: "beacon2"}, mounts=[f"{d.w}:/w:ro"],
                        entrypoint="beacon-chain")


# ====================================================================== Reth
class RethEL(ELRole):
    """Reth: candidate runtime image + /usr/local/bin/reth initialized from /w/el-genesis.json (`--rpc.txfeecap 0` so
    blob txs are not rejected by Reth's default 1 ETH fee cap)."""

    client = "reth"
    names = ("reth", "reth2")
    capabilities = frozenset({CAP_ETH_GET_HEADER})

    def _cmd(self) -> list[str]:
        flags = self.options.get("flags") or ()
        return ["-c",
                "reth init --chain /w/el-genesis.json --datadir /d >/tmp/init.log 2>&1 || { cat /tmp/init.log; exit 3; }; "
                "exec reth node --chain /w/el-genesis.json --datadir /d --disable-discovery --http --http.addr 0.0.0.0 --http.port 8545 --http.corsdomain '*' "
                "--http.api eth,debug,net,txpool,web3,admin --rpc.txfeecap 0 "
                "--authrpc.addr 0.0.0.0 --authrpc.port 8551 --authrpc.jwtsecret /w/jwt "
                f"--log.stdout.format terminal -vvv {' '.join(flags)}"]


# ====================================================================== Nethermind
class NethermindEL(ELRole):
    """Nethermind: candidate image (/nethermind/nethermind), MemDb state, normalized el-genesis.nethermind.json."""

    client = "nethermind"
    names = ("nethermind", "nethermind2")
    capabilities = frozenset({CAP_ETH_GET_HEADER})
    entrypoint = "/nethermind/nethermind"

    GENESIS = "el-genesis.nethermind.json"
    # peer slots (discovery off: only the peer a CL role adds); >= 2 so the sync peer pool does not drop node 1
    MAX_PEERS = 5
    # disable 5-minute recent-IP inbound reconnect throttle so a dropped syncing node 1 can redial immediately
    PEERING = ("--Network.MaxActivePeers", str(MAX_PEERS), "--Network.FilterPeersByRecentIp", "false")

    def write_genesis(self, d: "Devnet") -> None:
        g = json.loads((d.w / "el-genesis.json").read_text())
        g["alloc"] = {(a if a.startswith("0x") else "0x" + a): acc for a, acc in (g.get("alloc") or {}).items()}
        g = {k: v for k, v in g.items() if v is not None}
        (d.w / self.GENESIS).write_text(json.dumps(g, indent=1))

    def args(self) -> list[str]:
        flags = self.options.get("flags") or ()
        # option persist: the on-disk database in /d (kept by a `docker kill` + `docker start`, multi_node_devnet's EL
        # restarts) instead of MemDb (the pair devnet, whose EL never restarts)
        db = ("--Init.MemoryHint", str(384 * 1024 * 1024)) if self.options.get("persist") else ("--Init.DiagnosticMode", "MemDb")
        return ["--config", "none", "--Init.ChainSpecPath", f"/w/{self.GENESIS}", "--data-dir", "/d",
                *db, "--Init.DiscoveryEnabled", "false", "--Merge.Enabled", "true",
                "--Sync.SnapSync", "false", *self.PEERING,
                "--JsonRpc.Enabled", "true", "--JsonRpc.Host", "0.0.0.0", "--JsonRpc.Port", str(self.rpc_port),
                "--JsonRpc.EngineHost", "0.0.0.0", "--JsonRpc.EnginePort", str(self.auth_port),
                "--JsonRpc.JwtSecretFile", "/w/jwt", "--JsonRpc.EnabledModules", "eth,debug,net,txpool,web3,admin",
                "--HealthChecks.Enabled", "false",
                # the devnet's slot time (Nethermind times payload building by it; default 12 s, the devnet runs 3 s)
                "--Blocks.SecondsPerSlot", str(C.SECONDS_PER_SLOT), *flags]

    _cmd = args


EL_ROLES: dict[str, type[ELRole]] = {"geth": GethEL, "nethermind": NethermindEL, "reth": RethEL}


# ====================================================================== Lighthouse
LIGHTHOUSE_PASSWORD = "eipbench"
LIGHTHOUSE_P2P_PORT = 9000


def _blocks(text: str) -> dict[str, str]:
    """Top-level `KEY: ...` blocks of a flat config YAML (a key line plus its indented / list continuation lines)."""
    out: dict[str, str] = {}
    key = None
    for line in text.splitlines():
        m = re.match(r"^([A-Z][A-Z0-9_]*)\s*:", line)
        if m:
            key = m.group(1)
            out[key] = line + "\n"
        elif key and (line.startswith((" ", "-", "\t")) and line.strip()):
            out[key] += line + "\n"
        elif not line.strip() or line.lstrip().startswith("#"):
            key = None if not line.startswith((" ", "-")) else key
    return out


def enode_at(enode: str, ip: str) -> str:
    """`enode` (enode://<id>@<host>:<port>[?discport=<n>], host an IPv4 address or a bracketed IPv6 one) at `ip`: the
    address the node advertises replaced by its address on the devnet network, the discovery query dropped."""
    e = enode.split("?", 1)[0]
    at, colon = e.index("@"), e.rindex(":")
    if not e.startswith("enode://") or colon < at or not e[colon + 1:].isdigit():
        raise ValueError(f"not an enode URL: {enode!r}")
    return e[:at + 1] + ip + e[colon:]


def quantity(v) -> int:
    """A JSON-RPC quantity ("0x1"; an int from a lenient client) as an int."""
    return int(v, 16) if isinstance(v, str) else int(v)


def merge_config(defaults: str, shared: str) -> str:
    """Merge Lighthouse's preset config defaults with the shared devnet config overrides."""
    return "".join({**_blocks(defaults), **_blocks(shared)}.values())


class LighthouseCL(CLRole):
    """Lighthouse (`--features spec-minimal` binary): beacon node + validator client + EL peering for range sync."""

    client = "lighthouse"
    capabilities = frozenset({CAP_PAUSE_VALIDATORS, CAP_VALIDATOR_GAS_LIMIT})
    # -restore-withdrawals: Lighthouse checks its own envelope against state before proposing; serving the CL's own
    # withdrawals lets Lighthouse propose the block while blockHash still commits to the EL's rewritten list so EL
    # rejects the payload at import, matching Prysm.
    # -sticky-response-rewrites: Lighthouse VC retries failed block production (SSZ then JSON); sticky rewrites keep
    # every fetch of a rewritten payloadId consistent.
    proxy_flags = ("-restore-withdrawals", "-sticky-response-rewrites")
    PEER_WAIT_S = 30

    def prepare(self, d: "Devnet") -> None:
        tn = d.w / "lh"
        tn.mkdir()
        (tn / "config.yaml").write_text(merge_config(self.options.get("config_defaults") or "",
                                                     (d.w / "config.yaml").read_text()))
        shutil.copy(d.w / "genesis.ssz", tn / "genesis.ssz")
        (tn / "deposit_contract_block.txt").write_text("0\n")
        vc = d.w / "lhvc"
        keys = d.write_keystores(vc, LIGHTHOUSE_PASSWORD)
        gl = self.options.get("gas_limit")
        defs = []
        for k in keys:
            pk = json.loads(k.read_text())["pubkey"]
            defs.append(f"- enabled: true\n  voting_public_key: \"0x{pk.removeprefix('0x')}\"\n  description: \"\"\n"
                        + (f"  gas_limit: {int(gl)}\n" if gl is not None else "")
                        + f"  type: local_keystore\n  voting_keystore_path: /tmp/vc/{k.name}\n"
                        f"  voting_keystore_password: {LIGHTHOUSE_PASSWORD}\n")
        (vc / "validator_definitions.yml").write_text("---\n" + "".join(defs))

    def beacon_args(self, engine_url: str, extra: list[str]) -> list[str]:
        return ["--testnet-dir", "/w/lh", "--debug-level", os.environ.get("PAIR_BEACON_VERBOSITY", "info"), "bn",
                "--datadir", "/tmp/bn", "--execution-endpoint", engine_url, "--execution-jwt", "/w/jwt",
                "--http", "--http-address", "0.0.0.0", "--http-port", str(self.http_port),
                "--listen-address", "0.0.0.0", "--port", str(LIGHTHOUSE_P2P_PORT), "--enable-private-discovery", "--disable-upnp",
                "--disable-enr-auto-update", "--disable-peer-scoring", "--disable-packet-filter",
                "--suggested-fee-recipient", C.FEE_RECIPIENT, "--supernode", "--allow-insecure-genesis-sync", "--ignore-ws-check", "--reconstruct-historic-states",
                *extra, *(self.options.get("beacon_flags") or ())]

    def validator_cmd(self, d: "Devnet") -> list[str]:
        vc = ["lighthouse", "--testnet-dir", "/w/lh", "vc", "--validators-dir", "/tmp/vc", "--secrets-dir", "/tmp/vc",
              "--beacon-nodes", f"http://{d.name(self.beacon_names[0])}:{self.http_port}",
              "--suggested-fee-recipient", C.FEE_RECIPIENT, "--init-slashing-protection",
              *(self.options.get("validator_flags") or ())]
        return ["-c", "cp -r /w/lhvc /tmp/vc && exec " + " ".join(vc)]

    def start(self, d: "Devnet", engine_url: str) -> None:
        wmount = f"{d.w}:/w:ro"
        own = ["--target-peers", "1", "--enr-address", d.name(self.beacon_names[0]), "--enr-tcp-port", str(LIGHTHOUSE_P2P_PORT),
               "--enr-udp-port", str(LIGHTHOUSE_P2P_PORT)]
        d.run_container(self.beacon_names[0], self.image, self.beacon_args(engine_url, own),
                        mem=self.beacon_mem, cpus=self.beacon_cpus, ports={self.http_port: "beacon"}, mounts=[wmount],
                        entrypoint="lighthouse")
        d.run_container(self.validator_names[0], self.image, self.validator_cmd(d), mem=self.validator_mem,
                        cpus=self.validator_cpus, mounts=[wmount], entrypoint="/bin/sh")

    def start_sync(self, d: "Devnet", engine_url: str, fresh: bool = False) -> None:
        from .cluster import DevnetError, docker
        b1, b2 = self.beacon_names
        if fresh:
            docker("rm", "-f", d.name(b2), check=False)
        el_deadline = time.time() + 60
        while True:
            try:
                d.el_rpc("eth_blockNumber", port_key="el2")
                break
            except Exception as e:  # noqa: BLE001
                if time.time() > el_deadline:
                    raise DevnetError(f"syncing EL not up: {e}") from e
                time.sleep(0.5)
        self._peer_els(d)
        ident, deadline = None, time.time() + 60
        while ident is None:
            try:
                ident = d.beacon_api("/eth/v1/node/identity")["data"]
            except Exception as e:  # noqa: BLE001
                if time.time() > deadline:
                    raise DevnetError(f"beacon peer id unavailable: {e}") from e
                time.sleep(1)
        d.run_container(b2, self.image,
                        self.beacon_args(engine_url, ["--target-peers", "1", "--boot-nodes", ident["enr"],
                                                      "--trusted-peers", ident["peer_id"]]),
                        mem=self.beacon_mem, cpus=self.beacon_cpus, ports={self.http_port: "beacon2"},
                        mounts=[f"{d.w}:/w:ro"], entrypoint="lighthouse")
        self._wait_el_caught_up(d)

    @classmethod
    def _peer_els(cls, d: "Devnet") -> str:
        """Peer syncing EL node 1 with primary EL node 0 (Lighthouse range sync leaves EL to fetch blocks from peer)."""
        from .cluster import docker
        t0, target = time.time(), None
        try:
            enode = d.el_rpc("admin_nodeInfo")["enode"]
            ip = docker("inspect", "-f", "{{(index .NetworkSettings.Networks \"%s\").IPAddress}}" % d.net,
                        d.name(d.el.names[0])).strip()
            target = enode_at(enode, ip)
            d.el_rpc("admin_addPeer", target, port_key="el2")
            while True:
                n = quantity(d.el_rpc("net_peerCount", port_key="el2"))
                if n > 0:
                    status = f"EL node 1 peered with node 0 in {time.time() - t0:.1f}s ({n} peer{'s' * (n > 1)})"
                    break
                if time.time() - t0 > cls.PEER_WAIT_S:
                    status = f"EL peering failed: EL node 1 had no peer {cls.PEER_WAIT_S}s after admin_addPeer({target})"
                    break
                time.sleep(0.5)
        except Exception as e:  # noqa: BLE001
            status = f"EL peering failed: {type(e).__name__}: {e}"[:400] + (f" (enode {target})" if target else "")
        print(f"[pair {getattr(d, 'run', '?')}] {status}", file=sys.stderr, flush=True)
        d.el_peering = status
        return status

    @staticmethod
    def _wait_el_caught_up(d: "Devnet", timeout: float = 240) -> None:
        end = time.time() + timeout
        while time.time() < end:
            try:
                if d.el_head("el2") >= d.el_head("el") - 1 > 0:
                    return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2)
