"""A candidate EL node in a capped container, driven over JSON-RPC and the Engine API.

Stdlib only (runs in the specs venv). The node gets a genesis (Amsterdam at 0, BenchFork at
`fork_time`), a JWT secret, 1 GiB RAM / no swap / 2 CPUs. The test plays the consensus layer:
`build_block()` = forkchoiceUpdatedV4 with payload attributes -> getPayloadV6 -> newPayloadV5 ->
forkchoiceUpdatedV4 to the new head.

The client is a role (noderole.py: geth, nethermind): its start command, the mapping of the geth flags cases ask for,
and the normalisation of RPC answers whose shape differs from geth's. `CLIENT` (the driver's --client, default geth)
is the client of every Node a case creates.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

try:
    import node_role as noderole  # the driver: this directory is on sys.path
except ImportError:                       # imported as eip_bench.fullnode.node (tests)
    from . import node_role as noderole

HERE = Path(__file__).resolve().parent
DOCKER_TIMEOUT = 120
CLIENT = os.environ.get("EIPBENCH_FULLNODE_CLIENT") or "geth"   # driver.py --client
# The state retention of every node of the driver run (driver.py --state-retention, from the task's fullnode.json
# "state_retention"): "" each client's full-node default; "recent" the states of at most the 128 most recent blocks stay
# queryable, geth's own default (noderole.py: the RETENTION of each role).
STATE_RETENTION = os.environ.get("EIPBENCH_FULLNODE_STATE_RETENTION") or ""


def docker_labels() -> list[str]:
    """Labels of every node container / network: eipbench.fullnode, this driver run (EIPBENCH_FULLNODE_RUN, set by
    scorers.fullnode.run_driver: removed after a killed driver) and the scoring component (EIPBENCH_COMPONENT_ID:
    eip_bench.runtime.lifecycle's sweep). Read from the environment: this module is loaded without the eip_bench package."""
    out = ["--label", "eipbench.fullnode=1"]
    if os.environ.get("EIPBENCH_FULLNODE_RUN"):
        out += ["--label", f"eipbench.fullnode.run={os.environ['EIPBENCH_FULLNODE_RUN']}"]
    if os.environ.get("EIPBENCH_COMPONENT_ID"):
        out += ["--label", f"eipbench.component={os.environ['EIPBENCH_COMPONENT_ID']}"]
        if os.environ.get("EIPBENCH_SWEEP_FILE"):
            try:
                with open(os.environ["EIPBENCH_SWEEP_FILE"], "a") as f:
                    f.write('{"kind": "docker", "value": "labelled"}\n')
            except OSError:
                pass
    return out


def _docker(*a: str, timeout: float = DOCKER_TIMEOUT) -> subprocess.CompletedProcess:
    """A docker CLI call with a bound: a wedged daemon is a DockerError (the harness), never a candidate failure."""
    try:
        return subprocess.run(["docker", *a], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise DockerError(f"docker {' '.join(a[:3])} timed out after {timeout:.0f}s") from None
MEM = "1g"
CPUS = "2"
CHAIN_ID = 1337
FORK_TIME = 15000
GAS_LIMIT = 60_000_000
ZERO32 = "0x" + "00" * 32
COINBASE = "0x" + "c0" * 20          # default suggestedFeeRecipient


class DockerError(RuntimeError):
    """docker itself could not run the node (daemon, image, mount, network): the harness failed, not the candidate."""


class _PortForwardError(RuntimeError):
    """Transient localhost ephemeral-port collision or Colima forward stall during Node.start()."""


class NotApplicable(Exception):
    """The case needs a client-specific API (a geth RPC extension, a geth flag) the node's client does not have: the
    case is not applicable on that client (driver: "not_applicable", left out of the score), not a failure."""


class RPCError(Exception):
    def __init__(self, method: str, err: dict):
        self.method, self.code, self.msg = method, err.get("code"), str(err.get("message", err))
        super().__init__(f"{method}: {self.code} {self.msg}")


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def jwt_token(secret: bytes) -> str:
    head = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = _b64(json.dumps({"iat": int(time.time())}).encode())
    sig = hmac.new(secret, f"{head}.{body}".encode(), hashlib.sha256).digest()
    return f"{head}.{body}.{_b64(sig)}"


def system_alloc() -> dict:
    """Amsterdam system contracts (4788, 2935, 7002, 7251, deposit, ...) copied from a filled fixture."""
    return json.loads((HERE / "system_alloc.json").read_text())


def genesis_json(alloc: dict, fork_time: int = FORK_TIME, extra: str = "0x", extra_forks=()) -> dict:
    """Genesis of a test node; `extra_forks`: forks after BenchFork, ((EELS name, geth config key, time), ...)."""
    full = dict(system_alloc())
    full.update(alloc)
    blob = {"target": 14, "max": 21, "baseFeeUpdateFraction": 11684671}
    g = {
        "config": {
            "chainId": CHAIN_ID,
            **{k: 0 for k in ("homesteadBlock", "eip150Block", "eip155Block", "eip158Block", "byzantiumBlock",
                              "constantinopleBlock", "petersburgBlock", "istanbulBlock", "berlinBlock",
                              "londonBlock", "mergeNetsplitBlock")},
            "terminalTotalDifficulty": 0,
            "shanghaiTime": 0, "cancunTime": 0, "pragueTime": 0, "osakaTime": 0,
            "bpo1Time": 0, "bpo2Time": 0, "amsterdamTime": 0, "benchForkTime": fork_time,
            "blobSchedule": {
                "cancun": {"target": 3, "max": 6, "baseFeeUpdateFraction": 3338477},
                "prague": {"target": 6, "max": 9, "baseFeeUpdateFraction": 5007716},
                "osaka": {"target": 6, "max": 9, "baseFeeUpdateFraction": 5007716},
                "bpo1": {"target": 10, "max": 15, "baseFeeUpdateFraction": 8346193},
                "bpo2": blob, "amsterdam": blob, "benchfork": blob,
            },
            "depositContractAddress": "0x00000000219ab540356cBB839Cbe05303d7705Fa",
        },
        "nonce": "0x0", "timestamp": "0x0", "extraData": extra, "gasLimit": hex(GAS_LIMIT),
        "difficulty": "0x0", "mixHash": ZERO32, "coinbase": "0x" + "00" * 20,
        "baseFeePerGas": hex(10**9), "alloc": full,
    }
    for _, key, t in extra_forks:
        g["config"][key] = t
    return g


def _http(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


@dataclass
class Node:
    image: str
    alloc: dict
    fork_time: int = FORK_TIME
    extra_flags: list[str] = field(default_factory=list)
    extra_forks: tuple = ()          # forks after BenchFork: ((EELS name, geth genesis config key, time), ...) (L3)
    network: str = ""                # docker network to join ("" = default bridge, no peering)
    finalize: bool = True            # build_block sets safe/finalized = previous head (False: genesis, allows reorgs)
    mem: str = MEM                   # container memory cap (= swap cap)
    cpus: str | int = CPUS           # container CPU cap
    extra_env: dict[str, str] = field(default_factory=dict)
    race_bin: Path | None = None     # host `-race` geth binary bind-mounted into the container (geth only)
    init_once: bool = False          # run `geth init` only on the first start (restarts skip the genesis re-hash)
    last_start_s: float = 0.0        # restart(): seconds from `docker start` to the RPC answering
    oracle: Callable[[], dict] | None = None   # set by driver.py: () -> EELS replay result of self.blocks (cached)
    eels_src: str = ""               # set by driver.py: path to the task's EELS source tree
    client: str = ""                 # noderole client ("" = CLIENT)
    state_retention: str = ""        # noderole RETENTION key ("" = STATE_RETENTION, the run's)
    name: str = ""
    http: str = ""
    auth: str = ""
    secret: bytes = b""
    cfg: Path | None = None
    head: str = ""
    genesis: str = ""
    own_net: bool = False
    head_ts: int = 0
    slot: int = 0
    blocks: list[dict] = field(default_factory=list)    # every built / imported payload (record()), in import order
    _id: int = 0

    # ---------------- lifecycle
    chain_id = CHAIN_ID
    gas_limit = GAS_LIMIT

    @property
    def role(self) -> "noderole.GethRole":
        return noderole.role(self.client or CLIENT)

    @property
    def retention(self) -> str:
        return self.state_retention or STATE_RETENTION

    def start(self, timeout: float = 120) -> "Node":
        role = self.role
        try:
            cmd = role.command(self, list(self.extra_flags))
        except noderole.UnsupportedFlag as e:
            raise NotApplicable(str(e)) from None
        self.cfg = Path(tempfile.mkdtemp(prefix="fn-cfg-"))
        self.secret = secrets.token_bytes(32)
        (self.cfg / "jwt.hex").write_text(self.secret.hex())
        (self.cfg / "genesis.json").write_text(json.dumps(role.genesis(genesis_json(self.alloc, self.fork_time,
                                                                                    extra_forks=self.extra_forks))))
        os.chmod(self.cfg, 0o755)
        self.name = f"eipbench-fn-{secrets.token_hex(5)}"
        net = []
        if self.network == "auto":       # a per-node network other nodes can join (removed by stop())
            self.network, self.own_net = f"eipbench-fn-net-{secrets.token_hex(5)}", True
            r = _docker("network", "create", *docker_labels(), self.network)
            if r.returncode:
                raise DockerError(f"docker network create: {r.stderr}")
            cmd = role.command(self, list(self.extra_flags))
        if self.network:
            net = ["--network", self.network]
        extra_args: list[str] = [a for k, v in (self.extra_env or {}).items() for a in ("-e", f"{k}={v}")]
        entrypoint = role.entrypoint
        if self.race_bin is not None and (self.client or CLIENT) == "geth":
            extra_args += ["-v", f"{Path(self.race_bin).resolve()}:/cand/geth-race:ro"]
            entrypoint = "sh"
            cmd = ["-c", "cp /cand/geth-race /tmp/geth-race && chmod +x /tmp/geth-race && "
                   + cmd[1].replace("geth ", "/tmp/geth-race ")]
        for attempt in range(2):
            self.name = f"eipbench-fn-{secrets.token_hex(5)}"
            r = _docker("run", "-d", "--name", self.name, *docker_labels(), f"--memory={self.mem}", f"--memory-swap={self.mem}",
                        f"--cpus={self.cpus}", *net, *extra_args, "-p", "127.0.0.1::8545", "-p", "127.0.0.1::8551",
                        "-v", f"{self.cfg}:/cfg:ro", "--entrypoint", entrypoint, self.image, *cmd)
            if r.returncode:
                raise DockerError(f"docker run: {r.stderr}")
            try:
                return self._wait_up(timeout if attempt == 1 else min(timeout, 40.0))
            except _PortForwardError:
                _docker("rm", "-f", self.name)
                if attempt == 1:
                    raise
        return self

    def _wait_up(self, timeout: float, poll: float = 0.5) -> "Node":
        time.sleep(min(0.2, poll))
        if not self.running():
            raise RuntimeError(f"node exited during startup:\n{self.logs()[-3000:]}")
        self.http = f"http://{self._port(8545)}"
        self.auth = f"http://{self._port(8551)}"
        deadline = time.time() + timeout
        bad_proto = 0
        while True:
            if not self.running():
                raise RuntimeError(f"node exited during startup:\n{self.logs()[-3000:]}")
            try:
                blk = self.rpc("eth_getBlockByNumber", "0x0", False)
                if not self.head:
                    self.head, self.head_ts = blk["hash"], int(blk["timestamp"], 16)
                self.genesis = blk["hash"]
                self.engine("engine_exchangeCapabilities", [])
                return self
            except (OSError, urllib.error.URLError, http.client.RemoteDisconnected, RPCError, ConnectionError):
                if time.time() > deadline:
                    logs = self.logs()[-3000:]
                    if self.running() and "HTTP server started" in logs:
                        raise _PortForwardError(f"forwarded port unresponsive while node HTTP server is up:\n{logs}") from None
                    raise RuntimeError(f"node did not come up:\n{logs}")
                time.sleep(poll)
            except http.client.HTTPException as e:
                # Colima host ephemeral-port collision (e.g. SSH banner on the same localhost port): retry fresh ports.
                bad_proto += 1
                if bad_proto >= 3 or time.time() > deadline:
                    raise _PortForwardError(f"non-HTTP response on forwarded port ({e})") from None
                time.sleep(poll)

    def _port(self, p: int) -> str:
        out = _docker("port", self.name, str(p)).stdout
        return out.strip().splitlines()[0].replace("0.0.0.0", "127.0.0.1")

    def running(self) -> bool:
        out = _docker("inspect", "-f", "{{.State.Running}} {{.State.OOMKilled}}", self.name).stdout.split()
        return bool(out) and out[0] == "true"

    def oom_killed(self) -> bool:
        out = _docker("inspect", "-f", "{{.State.OOMKilled}}", self.name).stdout.strip()
        return out == "true"

    def logs(self) -> str:
        try:
            r = _docker("logs", self.name)
        except DockerError as e:
            return str(e)
        return r.stdout + r.stderr

    def restart(self, hard: bool = False, timeout: float = 120, poll: float = 0.5) -> "Node":
        """Clean (docker stop -t 60: SIGTERM, 60 s grace) or hard (docker kill: SIGKILL) stop, then docker start of
        the same container (datadir is the container layer; the entry script's `geth init` is idempotent on the same
        genesis). Waits for RPC. Keeps head/head_ts as the harness last set them (the case checks the node's head)."""
        cmd = ["docker", "kill", self.name] if hard else ["docker", "stop", "-t", "60", self.name]
        subprocess.run(cmd, capture_output=True, timeout=120)
        t0 = time.time()
        r = _docker("start", self.name)
        if r.returncode:
            raise RuntimeError(f"docker start: {r.stderr}")
        self._wait_up(timeout, poll)
        self.last_start_s = time.time() - t0
        return self

    def storage_at(self, addr, key: int, tag: str = "latest") -> int:
        """Read storage slot `key` of `addr` as an integer."""
        return int(self.rpc("eth_getStorageAt", str(addr), hex(key), tag), 16)

    def snap_balances(self, addresses, tag: str = "latest") -> dict[str, int]:
        """Snapshot integer wei balances for every tracked address at `tag`."""
        return {str(a).lower(): int(self.rpc("eth_getBalance", str(a), tag), 16) for a in addresses}

    def replay_tail(self, built: list[dict]) -> int:
        """Replay any blocks from `built` above current `eth_blockNumber` after a hard SIGKILL restart.

        Returns the number of tail blocks replayed. Raises RuntimeError if any replay/FCU fails.
        """
        head_num = int(self.rpc("eth_blockNumber"), 16)
        replayed = 0
        for b in built:
            if int(b["number"]) > head_num:
                st = self.new_payload(b, record=False)
                if st != "VALID":
                    raise RuntimeError(f"replay block {b['number']} after SIGKILL returned {st}")
                fcu = self.forkchoice(b["hash"])
                if fcu != "VALID":
                    raise RuntimeError(f"forkchoice to block {b['number']} after SIGKILL returned {fcu}")
                replayed += 1
        return replayed

    def stop(self) -> None:
        try:
            if self.name:
                _docker("rm", "-f", self.name)
            if self.own_net:
                _docker("network", "rm", self.network)
        except DockerError:
            pass   # labelled: removed by the scorer after the driver (scorers.fullnode.remove_nodes)
        finally:
            if self.cfg:
                shutil.rmtree(self.cfg, ignore_errors=True)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ---------------- RPC
    def _call(self, url: str, method: str, params: list, headers: dict, timeout: float):
        self._id += 1
        try:
            resp = _http(url, {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}, headers, timeout)
        except urllib.error.HTTPError as e:
            raise RPCError(method, {"code": e.code, "message": e.read().decode(errors="replace")[:500]})
        if "error" in resp:
            raise RPCError(method, resp["error"])
        return resp["result"]

    def rpc(self, method: str, *params, timeout: float = 60):
        role = self.role
        if method == "eth_estimateGas" and role.estimate_next_block and self._estimate_rules_differ(params):
            return self._estimate_by_call(list(params), timeout)
        if method in role.absent:
            raise NotApplicable(f"{method} is a geth RPC extension {role.name} does not have")
        try:
            params = role.request(method, list(params), self)
            if isinstance(params, noderole.Redirect):     # the role answers `method` through another request
                r = params
                role.check(r.method, r.params)
            else:
                role.check(method, params)
        except noderole.UnsupportedRequest as e:
            raise NotApplicable(str(e)) from None
        if isinstance(params, noderole.Redirect):
            try:
                return role.shim(method, r.convert(self._call(self.http, r.method, r.params, {}, timeout)))
            except noderole.CallError as e:
                raise RPCError(method, e.err) from None
        res = role.shim(method, self._call(self.http, method, params, {}, timeout))
        if (role.struct_gas_zero_on_failure and method in ("debug_traceCall", "debug_traceTransaction")
                and isinstance(res, dict) and "structLogs" in res and res.get("failed") and not res.get("gas")):
            n_head = 2 if method == "debug_traceCall" else 1          # (call, block) / (tx hash), then the config
            head, cfg = params[:n_head], (params[n_head] if len(params) > n_head else None) or {}
            cfg = {k: v for k, v in cfg.items() if k in ("stateOverrides", "blockOverrides", "timeout")}
            ct = self._call(self.http, method, [*head, {**cfg, "tracer": "callTracer"}], {}, timeout)
            res = {**res, "gas": int(ct["gasUsed"], 16)}
        return res

    # eth_estimateGas by geth's definition, for a client that estimates in a next block at wall-clock time
    # (noderole estimate_next_block): the least gas, up to the call's own gas or the tx gas cap, for which eth_call
    # with the same block / overrides succeeds; the eth_call error at that bound when none does
    ESTIMATE_CAP = 1 << 24          # EIP-7825 transaction gas limit cap (Osaka+)

    def _estimate_rules_differ(self, params) -> bool:
        block = params[1] if len(params) > 1 else "latest"
        if block not in (None, "latest", "pending") or (len(params) > 3 and params[3]):
            return True
        last_fork = max(t for _, t in self.forks)
        return self.head_ts < last_fork

    def _estimate_by_call(self, params: list, timeout: float):
        call = dict(params[0])
        rest = list(params[1:]) or ["latest"]
        hi = int(call["gas"], 16) if call.get("gas") else self.ESTIMATE_CAP

        def run(g: int):
            return self._call(self.http, "eth_call", [{**call, "gas": hex(g)}, *rest], {}, timeout)
        run(hi)                     # raises the RPCError of a call that fails even with all the gas
        lo = 21_000 - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            try:
                run(mid)
                hi = mid
            except RPCError:
                lo = mid
        return hex(hi)

    # geth resets its txpool to a new head asynchronously (no RPC tells when): a transaction sent right after a
    # forkchoiceUpdated may be judged against the previous head (e.g. a type the fork introduces, rejected as "not yet
    # active"). send_raw waits until POOL_SETTLE has passed since the forkchoice head last changed.
    POOL_SETTLE = 0.5

    def engine(self, method: str, *params, timeout: float = 60):
        r = self._call(self.auth, method, list(params), {"Authorization": f"Bearer {jwt_token(self.secret)}"}, timeout)
        if method.startswith("engine_forkchoiceUpdated") and params and isinstance(params[0], dict):
            head = params[0].get("headBlockHash")
            if head != getattr(self, "_fcu_head", None):
                self._fcu_head, self._fcu_at = head, time.monotonic()
        return r

    def send_raw(self, raw: bytes | str) -> tuple[str | None, str | None]:
        """(hash, None) if accepted, (None, error message) if rejected. Waits for the pool to settle on a new head."""
        h = raw if isinstance(raw, str) else "0x" + raw.hex()
        wait = getattr(self, "_fcu_at", 0.0) + self.POOL_SETTLE - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            return self.rpc("eth_sendRawTransaction", h), None
        except RPCError as e:
            return None, e.msg

    # ---------------- block building (we are the CL)
    BUILD_WAITS = (0.5, 1.5, 3.0, 6.0)      # per-attempt settle time before getPayload
    # An EMPTY payload while txs are expected settles only from this settle time on (a non-empty one from 1.5 s): while
    # the first full build still runs, geth (Payload.Resolve) and Nethermind (GetPayload waits 50 ms) answer their empty
    # placeholder, reth awaits the build. Two empty answers at 0.5 s / 1.5 s were taken as final, so a builder needing
    # more than ~1.5 s got an empty block on geth / Nethermind only (2026-12-13: parallel-execution-waves' 16-tx block).
    EMPTY_SETTLE = 3.0

    def _pool_pending(self) -> int:
        try:
            return int(self.rpc("txpool_status")["pending"], 16)
        except (RPCError, OSError, KeyError, ValueError, urllib.error.URLError):
            return 0

    def fcs(self, head: str) -> dict:
        """Forkchoice state with `head`: safe = finalized = head if self.finalize, else genesis."""
        fin = head if self.finalize else self.genesis
        return {"headBlockHash": head, "safeBlockHash": fin, "finalizedBlockHash": fin}

    def get_payload(self, fcs: dict, ts: int, want: int, waits, randao: Callable[[int], str],
                    fee_recipient: str | None = None, withdrawals: list | None = None, settle: bool = True,
                    what: str = "fcu with attributes") -> tuple[dict, str]:
        """The one payload-building loop: per attempt i, forkchoiceUpdated(fcs, attributes with prevRandao randao(i))
        -> sleep waits[i] -> getPayload; stops once the payload holds `want` txs, or (settle) when the count is the
        same as the previous attempt after a settle time >= 1.5 s (>= EMPTY_SETTLE when that count is 0), or after the
        last attempt (getPayload stops the builder, so a short payload is discarded and rebuilt with a longer settle
        time). One slot per call.
        Returns (getPayload envelope, parentBeaconBlockRoot). Does not import."""
        self.slot += 1
        beacon_root = "0x" + hashlib.sha256(f"beacon{self.slot}".encode()).hexdigest()
        prev, env = -1, None
        for i, w in enumerate(waits):
            attrs = {
                "timestamp": hex(ts),
                "prevRandao": randao(i),
                "suggestedFeeRecipient": fee_recipient or COINBASE,
                "withdrawals": withdrawals or [],
                "parentBeaconBlockRoot": beacon_root,
                "slotNumber": hex(self.slot),
                "targetGasLimit": hex(GAS_LIMIT),
            }
            try:
                r = self.engine("engine_forkchoiceUpdatedV4", fcs, attrs)
            except RPCError as e:
                raise BuildError(f"{what}: {e}")
            if r["payloadStatus"]["status"] != "VALID" or not r.get("payloadId"):
                raise BuildError(f"{what}: {r}")
            time.sleep(w)
            try:
                env = self.engine("engine_getPayloadV6", r["payloadId"])
            except RPCError as e:
                raise BuildError(f"getPayload: {e}")
            k = len(env["executionPayload"]["transactions"])
            if k >= want or (settle and k == prev and w >= (1.5 if k else self.EMPTY_SETTLE)):
                break
            prev = k
        return env, beacon_root

    def record(self, p: dict, ts: int, beacon_root: str, requests: list, block_value=None, raw_ref: str | None = None) -> dict:
        """The block record of an imported payload (raw block from debug_getRawBlock by `raw_ref`, default its hash),
        appended to self.blocks (every block the driver replays with EELS) unless already there."""
        h = p["blockHash"]
        for b in self.blocks:
            if b["hash"] == h:
                return b
        rec = {"payload": p, "raw": self.rpc("debug_getRawBlock", raw_ref or h), "number": int(p["blockNumber"], 16),
               "timestamp": ts, "txs": p["transactions"], "block_value": block_value, "beacon_root": beacon_root,
               "requests": requests, "hash": h, "parent": p["parentHash"]}
        self.blocks.append(rec)
        return rec

    def build_block(self, timestamp: int | None = None, wait: float | None = None, fee_recipient: str | None = None,
                    expect_txs: int | None = None) -> dict:
        """Build, import and set as head one block. Returns a dict with the payload and statuses.
        Waits for the payload to contain `expect_txs` transactions (default: the executable pool size at call time);
        a payload that is short is discarded and rebuilt with a longer settle time (getPayload stops the builder, so
        it cannot be polled). If the count is stable across two attempts (e.g. txs deliberately left out) the block
        is accepted (an empty one from the EMPTY_SETTLE attempt on). Retries the whole build once on BuildError.
        Raises BuildError if it fails twice."""
        want = self._pool_pending() if expect_txs is None else expect_txs
        try:
            return self._build_block(timestamp, wait, fee_recipient, want)
        except BuildError:
            time.sleep(1.0)
            return self._build_block(timestamp, wait, fee_recipient, want)

    def _build_block(self, timestamp, wait, fee_recipient, want: int) -> dict:
        ts = timestamp if timestamp is not None else self.head_ts + 12
        waits = list(self.BUILD_WAITS) if want > 0 else [0.1]
        if wait is not None:
            waits[0] = wait
        slot = self.slot + 1
        env, beacon_root = self.get_payload(
            self.fcs(self.head), ts, want, waits, fee_recipient=fee_recipient,
            randao=lambda i: "0x" + hashlib.sha256(f"randao{slot}{'' if i == 0 else f'-try{i}'}".encode()).hexdigest())
        return self.import_own(env, beacon_root, ts)

    def import_own(self, env: dict, beacon_root: str, ts: int) -> dict:
        """newPayload of a payload the node built on its head (must be VALID) -> forkchoiceUpdated to it (safe = it,
        finalized = the previous head; genesis for both unless finalize) -> record. Returns the record."""
        p = env["executionPayload"]
        try:
            st = self.engine("engine_newPayloadV5", p, [], beacon_root, env.get("executionRequests") or [])
        except RPCError as e:
            raise BuildError(f"newPayload of own payload: {e}", payload=p)
        if st["status"] != "VALID":
            raise BuildError(f"own payload not VALID: {st}", payload=p)
        fcs = {"headBlockHash": p["blockHash"], "safeBlockHash": p["blockHash"], "finalizedBlockHash": self.head}
        if not self.finalize:
            fcs = {"headBlockHash": p["blockHash"], "safeBlockHash": self.genesis, "finalizedBlockHash": self.genesis}
        r = self.engine("engine_forkchoiceUpdatedV4", fcs, None)
        if r["payloadStatus"]["status"] != "VALID":
            raise BuildError(f"fcu to own payload: {r}", payload=p)
        blk = self.record(p, ts, beacon_root, env.get("executionRequests") or [], env.get("blockValue"),
                          raw_ref=p["blockNumber"])
        self.head, self.head_ts = p["blockHash"], ts
        return blk

    # ---------------- explicit Engine API steps (reorgs, replays, peers)
    def payload_on(self, parent: str, timestamp: int, fee_recipient: str | None = None, expect_txs: int = 0,
                   salt: str = "") -> dict:
        """forkchoiceUpdated(head=parent, attributes) -> getPayload. Does not import. geth makes `parent` the head
        first (rewinding / reorging if needed), so use with finalize=False when parent is not the head. Rebuilds with
        longer settle times until the payload has `expect_txs` txs (or the count is stable). Returns an env dict
        accepted by new_payload."""
        slot = self.slot + 1
        env, beacon_root = self.get_payload(
            self.fcs(parent), timestamp, expect_txs, list(self.BUILD_WAITS) if expect_txs > 0 else [0.3],
            fee_recipient=fee_recipient, what=f"fcu with attributes on {parent[:12]}",
            randao=lambda i: "0x" + hashlib.sha256(f"randao{slot}{salt}-{i}".encode()).hexdigest())
        self.head = parent
        self.head_ts = int(self.rpc("eth_getBlockByHash", parent, False)["timestamp"], 16)
        return {"payload": env["executionPayload"], "beacon_root": beacon_root, "timestamp": timestamp,
                "requests": env.get("executionRequests") or [], "block_value": env.get("blockValue")}

    def new_payload(self, b: dict, record: bool = True) -> str:
        """engine_newPayload of a payload env (from payload_on or a self.blocks record); returns the status. A VALID
        payload not yet in self.blocks is recorded (raw block from debug_getRawBlock by hash)."""
        p = b["payload"]
        st = self.engine("engine_newPayloadV5", p, [], b["beacon_root"], b["requests"])["status"]
        if st == "VALID" and record:
            self.record(p, b["timestamp"], b["beacon_root"], b["requests"], b.get("block_value"))
        return st

    def forkchoice(self, head: str) -> str:
        """forkchoiceUpdated without attributes (safe/finalized = genesis unless finalize). Returns the status;
        on VALID the harness head follows."""
        st = self.engine("engine_forkchoiceUpdatedV4", self.fcs(head), None)["payloadStatus"]["status"]
        if st == "VALID":
            self.head = head
            self.head_ts = int(self.rpc("eth_getBlockByHash", head, False)["timestamp"], 16)
        return st

    # ---------------- EELS replay input (driver.py; oracle.py's in.json without the case's extras)
    @property
    def forks(self) -> list[list]:
        """Fork table [[EELS fork name, activation time], ...]."""
        return [["amsterdam", 0], ["benchfork", self.fork_time], *[[name, t] for name, _, t in self.extra_forks]]

    def eels_input(self) -> dict:
        return {"alloc": {**system_alloc(), **self.alloc}, "chain_id": CHAIN_ID, "forks": self.forks,
                "genesis_raw": self.rpc("debug_getRawBlock", "0x0"),
                "blocks": [{"raw": b["raw"], "hash": b["hash"]} for b in self.blocks]}


class BuildError(Exception):
    def __init__(self, msg: str, payload: dict | None = None):
        super().__init__(msg)
        self.payload = payload
