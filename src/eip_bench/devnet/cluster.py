"""An EL + CL (+ validator) devnet in Docker, scripted for deterministic scenarios. The clients are two roles
(pair/roles.py): an `ELRole` (geth: `GethEL`) and a `CLRole` (Prysm: `PrysmCL`); everything else is shared here.

    with Devnet(GethEL(geth_image), PrysmCL(prysm_image), genesis_image=base_prysm_image) as d:   # or Devnet(geth_image, prysm_image)
        d.wait_finalized(4)
        d.el_rpc("eth_blockNumber"); d.beacon_api("/eth/v1/beacon/headers/head"); d.engine("engine_exchangeCapabilities", [])

Fixed: interop keys 0..N-1 (EIP-2335 keystores), JWT, minimal preset, CL/EL fork times from config.fork_schedule.
Only stdlib. Containers are named `eipbench-pair-<run>-<role>` (geth + Prysm: geth, beacon, validator, geth2, beacon2,
engproxy) and labelled `eipbench.pair=1`; `cleanup_run(run)` removes one devnet's containers and network (the scorer
passes the run id, so a timed-out driver's devnet can be removed without touching other devnets on the host). Genesis
is generated for every client pair by the task's BASE Prysm image's `prysmctl` (`genesis_image`), never a candidate.
"""
from __future__ import annotations

import base64
import hashlib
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
from pathlib import Path
from typing import Any

from ..config import CACHE
from ..errors import HarnessError
from ..fullnode.node import jwt_token, system_alloc  # stdlib-only module: the full node's JWT and system contracts
from ..runtime.lifecycle import docker_labels, flock_wait
from . import config as C
from .roles import CLRole, ELRole, GethEL, PrysmCL

PREFIX = "eipbench-pair-"
# Helper containers whose output the host reads (genesis, keystore import) run as the host user on native Linux Docker:
# as root they leave root-owned 0600 files in the bind-mounted work dir that the harness cannot read
# (`Permission denied: .../el-out.json`; lemur). Docker Desktop / Colima map ownership, so macOS is unchanged.
HOST_USER = ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"] if os.uname().sysname == "Linux" else []
# funded account for scenarios: EEST-style keys 0x1000+i, 1,000,000 ETH each; ACCOUNT_ADDRESSES[i] is the address of
# ACCOUNT_KEYS[i] (EEST `EOA(key=k)`, checked by tests/test_pair.py in the specs venv)
ACCOUNT_KEYS = [0x1000 + i for i in range(8)]
ACCOUNT_ADDRESSES = ["0xaf1435509aa6ab5afa7f8939d2c006373ea0253d", "0x123abaf7a75fe084f7f5bf8dd7e3e6d9e6027b3b",
                     "0x9b11740ea6d46b9176b1ebb69a1672be9c2c63d8", "0x49328be73c2edb094e13ac5f7d1cfb6dbba47d15",
                     "0x50748f03a458c538df5ee231caac25d0f2cde5ab", "0x8896f2a14f223bd0017edc81b90f267551b530c0",
                     "0x07135a93e437ac249b9491c2b45c720bae0f82b8", "0x5595dc0435fb439012a8fb3a11e64eec5a3636ff"]
ZERO32 = "0x" + "00" * 32


class DevnetError(Exception):
    pass


class DevnetInfraError(DevnetError, HarnessError):
    """The devnet could not be set up for a reason outside the candidate clients: docker refused a container or network,
    the genesis tool (the task's BASE Prysm image) failed, the engine proxy did not build, or the machine was too loaded to
    start before genesis. The driver reports it as an infrastructure error, not as failed scenarios."""


class LateStart(DevnetError):
    """genesis_time passed before the containers were up"""


class RPCError(DevnetError):
    def __init__(self, method: str, err: Any):
        self.method = method
        self.code = err.get("code") if isinstance(err, dict) else None
        self.msg = str(err.get("message", err)) if isinstance(err, dict) else str(err)
        super().__init__(f"{method}: {self.code} {self.msg}")


class NoReceipt(DevnetError):
    """A transaction the EL never included within a receipt wait (Devnet.wait_receipt, receipt_wait_over): the chain
    stopped taking it (it halted, its execution stalled, e.g. at the fork, or the EL left the transaction out of every
    block it added). That is the scenario's verdict, a Fail: the driver reports the message, not a harness traceback."""


class NodeUnresponsive(DevnetError, OSError):
    """A devnet node took an HTTP request and did not answer it (a read timeout or a dropped connection, retried for
    reads) or refused the connection. Its container may still run (a client spinning in a loop answers nothing: a
    candidate Lighthouse whose select_fee_recipient never returned, coinbase-not-withdrawn). A DevnetError, so the
    driver's phase waits treat it like a dead container (the chain is down, the scenarios judge it) instead of dying on
    it ("pair driver crashed": no score); an OSError, so polling loops that tolerate a failing request keep polling."""


# http.client raises these from getresponse() (urllib does not wrap them in URLError): no status line within the
# timeout (TimeoutError), the connection closed or reset before an answer (RemoteDisconnected, a ConnectionResetError)
HTTP_TRANSIENT = (TimeoutError, ConnectionResetError, BrokenPipeError, http.client.HTTPException)
HTTP_ATTEMPTS = 3          # a read that timed out or lost its connection is asked again twice, 1 s then 2 s later
UNANSWERED_GIVE_UP_S = 60  # a wait on a node that answered nothing for this long stops (wait_finalized)
# JSON-RPC methods that only read: safe to ask again (never eth_sendRawTransaction, engine_*, admin_addPeer, ...)
READ_RPC_PREFIXES = ("eth_get", "eth_blockNumber", "eth_call", "eth_chainId", "eth_syncing", "eth_feeHistory", "eth_estimateGas",
                     "eth_gasPrice", "eth_maxPriorityFeePerGas", "eth_blobBaseFee", "net_", "web3_", "txpool_", "debug_get",
                     "debug_trace", "admin_nodeInfo", "admin_peers")


SH_TIMEOUT = 600   # one docker CLI call (the longest: genesis generation, the keystore import on 0.5 CPU)


def sh(*a: str, check: bool = True, timeout: float | None = SH_TIMEOUT, input: bytes | None = None) -> subprocess.CompletedProcess:
    """Run a command (docker CLI). A call over `timeout` is the machine (a wedged daemon): DevnetInfraError when
    `check`, else a CompletedProcess with returncode 124 (cleanup paths go on)."""
    try:
        r = subprocess.run(list(a), capture_output=True, timeout=timeout, input=input)
    except subprocess.TimeoutExpired:
        if check:
            raise DevnetInfraError(f"{' '.join(a[:6])}... timed out after {timeout}s") from None
        return subprocess.CompletedProcess(list(a), 124, b"", f"timed out after {timeout}s".encode())
    if check and r.returncode:
        raise DevnetError(f"{' '.join(a[:6])}...: {r.stderr.decode(errors='replace')[-1500:]}{r.stdout.decode(errors='replace')[-500:]}")
    return r


def docker(*a: str, **kw) -> str:
    return sh("docker", *a, **kw).stdout.decode(errors="replace")


def cleanup_run(run: str) -> None:
    """Remove the containers and the network of devnet `run` (Devnet.run), e.g. after its driver was killed."""
    for n in docker("ps", "-aq", "--filter", "label=eipbench.pair=1", "--filter", f"name=^{PREFIX}{run}-", check=False).split():
        sh("docker", "rm", "-f", n, check=False)
    sh("docker", "network", "rm", f"{PREFIX}{run}-net", check=False)


ENGINE_PROXY_SRC = Path(__file__).resolve().parent / "engine_proxy"


def engine_proxy_binary(arch: str, src: Path = ENGINE_PROXY_SRC) -> Path:
    """The engine_proxy binary for `arch`, cached by the content of its sources (not by mtime: the cache dir is shared by
    every worktree, whose sources may differ). Built once under a lock; a cached binary is never replaced."""
    h = hashlib.sha256()
    for f in sorted(p for p in src.iterdir() if p.is_file() and p.suffix in (".go", ".mod", ".sum") and not p.name.endswith("_test.go")):
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    CACHE.mkdir(parents=True, exist_ok=True)
    binary = CACHE / f"engine_proxy-{arch}-{h.hexdigest()[:16]}"
    if binary.is_file():
        return binary
    with open(binary.with_name(binary.name + ".lock"), "w") as lk:
        try:
            flock_wait(lk, 900, f"the build lock of {binary.name}")
        except TimeoutError as e:
            raise DevnetInfraError(str(e)) from None
        if binary.is_file():
            return binary
        env = {**os.environ, "GOOS": "linux", "GOARCH": arch, "CGO_ENABLED": "0", "GOFLAGS": "-mod=mod"}
        tmp = binary.with_name(f"{binary.name}.tmp{os.getpid()}")
        try:
            r = subprocess.run(["go", "build", "-buildvcs=false", "-o", str(tmp), "."], cwd=src, env=env,
                               capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            tmp.unlink(missing_ok=True)
            raise DevnetInfraError("engine_proxy build timed out") from None
        if r.returncode:
            tmp.unlink(missing_ok=True)
            raise DevnetInfraError("engine_proxy build failed: " + r.stderr[-1500:])
        tmp.replace(binary)
    return binary


def http_json(url: str, payload: dict | None = None, headers: dict | None = None, timeout: float = 20, method: str | None = None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json", **(headers or {})}, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
        return json.loads(body) if body else None


def keystore(sk: int, pubkey_hex: str, password: str) -> dict:
    """EIP-2335 keystore (pbkdf2, AES-128-CTR via the openssl CLI); salt/iv derived from the pubkey (deterministic)."""
    pk = bytes.fromhex(pubkey_hex)
    salt = hashlib.sha256(b"salt" + pk).digest()
    iv = hashlib.sha256(b"iv" + pk).digest()[:16]
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 1024, 32)
    ct = subprocess.run(["openssl", "enc", "-aes-128-ctr", "-K", dk[:16].hex(), "-iv", iv.hex()],
                        input=sk.to_bytes(32, "big"), capture_output=True, check=True).stdout
    return {"crypto": {"kdf": {"function": "pbkdf2", "params": {"dklen": 32, "c": 1024, "prf": "hmac-sha256", "salt": salt.hex()}, "message": ""},
                       "checksum": {"function": "sha256", "params": {}, "message": hashlib.sha256(dk[16:] + ct).hexdigest()},
                       "cipher": {"function": "aes-128-ctr", "params": {"iv": iv.hex()}, "message": ct.hex()}},
            "pubkey": pubkey_hex, "path": "", "uuid": "00000000-0000-4000-8000-%012x" % int(pubkey_hex[:12], 16), "version": 4}


def el_genesis_input(extra_alloc: dict | None = None) -> dict:
    """EL genesis fed to prysmctl (it adds shanghai..osaka times and the genesis block hash into the CL state)."""
    def bs(t, m, f):
        return {"target": t, "max": m, "baseFeeUpdateFraction": f}
    alloc = {k.lower().removeprefix("0x"): v for k, v in system_alloc().items()}
    for a in ACCOUNT_ADDRESSES:
        alloc[a.removeprefix("0x")] = {"balance": hex(10**24)}
    alloc.update({a.lower().removeprefix("0x"): v for a, v in (extra_alloc or {}).items()})
    return {"config": {"chainId": C.CHAIN_ID, **{k: 0 for k in ("homesteadBlock", "eip150Block", "eip155Block", "eip158Block",
                       "byzantiumBlock", "constantinopleBlock", "petersburgBlock", "istanbulBlock", "berlinBlock", "londonBlock")},
                       "depositContractAddress": C.DEPOSIT_CONTRACT,
                       "blobSchedule": {"cancun": bs(3, 6, 3338477), "prague": bs(6, 9, 5007716)}},
            "nonce": "0x0", "timestamp": "0x0", "extraData": "0x", "gasLimit": hex(C.GAS_LIMIT), "difficulty": "0x0",
            "mixHash": ZERO32, "coinbase": "0x" + "00" * 20, "baseFeePerGas": hex(10**9), "alloc": alloc}


def generate_prysm_genesis(
    w: Path,
    genesis_image: str,
    params: C.ForkParams,
    validators: int,
    genesis_time: int,
    extra_cl: dict,
    extra_alloc: dict | None = None,
    *,
    docker_extra: list[str] | tuple[str, ...] = (),
) -> C.ForkSchedule:
    """Generate shared CL (`genesis.ssz`/`genesis.json`/`config.yaml`) and EL (`el-genesis.json`) genesis files in `w`
    using `prysmctl` from `genesis_image`. Mutates `extra_cl` in place if unknown forks must be pinned to avoid version
    clashes. Returns the computed `ForkSchedule`."""
    import re
    w.mkdir(parents=True, exist_ok=True)
    os.chmod(w, 0o755)
    cfg = {**C.cl_config(params, validators), **extra_cl}
    (w / "config.yaml").write_text("".join(f"{k}: {v}\n" for k, v in cfg.items()))
    (w / "jwt").write_text(C.JWT_HEX)
    (w / "el-in.json").write_text(json.dumps(el_genesis_input(extra_alloc)))
    sched = C.fork_schedule(genesis_time, params)
    # Genesis tool (every client pair): stock Prysm prysmctl, minimal preset. A fork this Prysm knows but our config
    # does not mention would take the minimal config's default version and clash: pin it (never scheduled) and retry.
    for _ in range(6):
        try:
            docker("run", "--rm", *docker_extra, *docker_labels(), *HOST_USER,
                   "-v", f"{w}:/w", "--entrypoint", "prysmctl", genesis_image, "testnet", "generate-genesis",
                   "--fork=fulu", f"--num-validators={validators}", f"--genesis-time={genesis_time}",
                   "--chain-config-file=/w/config.yaml", "--geth-genesis-json-in=/w/el-in.json",
                   "--geth-genesis-json-out=/w/el-out.json", "--output-ssz=/w/genesis.ssz", "--output-json=/w/genesis.json")
            break
        except DevnetError as e:
            m = re.search(r"version 0x[0-9a-f]+ for fork (\w+) in config", str(e))
            name = m.group(1).upper() if m else None
            if not name or f"{name}_FORK_VERSION" in cfg:
                raise DevnetInfraError(f"genesis (base prysmctl {genesis_image}): {e}") from e
            extra_cl[f"{name}_FORK_VERSION"] = C.fork_version(10 + len(extra_cl))
            extra_cl[f"{name}_FORK_EPOCH"] = 18446744073709551615
            cfg.update(extra_cl)
            (w / "config.yaml").write_text("".join(f"{k}: {v}\n" for k, v in cfg.items()))
    g = json.loads((w / "el-out.json").read_text())
    g["config"]["amsterdamTime"] = sched.amsterdam_time
    g["config"]["benchForkTime"] = sched.benchfork_time
    blob_forks = ["osaka", "amsterdam", "benchfork"]
    if getattr(sched, "benchfork2_time", None) is not None:
        g["config"]["benchFork2Time"] = sched.benchfork2_time
        blob_forks.append("benchfork2")
    g["config"]["blobSchedule"].update({k: g["config"]["blobSchedule"]["prague"] for k in blob_forks})
    (w / "el-genesis.json").write_text(json.dumps(g, indent=1))
    return sched


def genesis_pubkeys(w: Path, count: int) -> list[str]:
    """First `count` validator pubkeys (lowercase hex, no 0x) from `w/genesis.json`."""
    st = json.loads((w / "genesis.json").read_text())
    st = st.get("data", st)
    out: list[str] = []
    for v in st["validators"][:count]:
        raw = v.get("public_key") or v.get("pubkey")
        out.append(raw.removeprefix("0x") if raw.startswith("0x") else base64.b64decode(raw).hex())
    return out


def write_keystores_for(pubkeys: list[str], indices, dest: Path, password: str) -> list[Path]:
    """Write EIP-2335 keystores (`dest/keystore-<i>.json`) for interop validator `indices`."""
    dest.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for i in indices:
        p = dest / f"keystore-{i}.json"
        p.write_text(json.dumps(keystore(C.interop_sk(i), pubkeys[i], password)))
        out.append(p)
    return out


class Devnet:
    """One EL node + beacon node + validators devnet (optionally a second, syncing, EL + beacon pair).

    `el` / `cl`: the role objects (pair/roles.py); an image string means geth (`GethEL(el, flags=geth_flags)`) /
    Prysm (`PrysmCL(cl, beacon_flags=..., validator_flags=...)`). `genesis_image`: the image whose `prysmctl` generates
    genesis (the task's base Prysm; default: the CL image, which must then be Prysm)."""

    def __init__(self, el: ELRole | str, cl: CLRole | str, *, genesis_image: str | None = None,
                 genesis_prysm_image: str | None = None,
                 params: C.ForkParams | None = None, validators: int = C.VALIDATORS, extra_alloc: dict | None = None,
                 geth_flags: list[str] | None = None, beacon_flags: list[str] | None = None,
                 validator_flags: list[str] | None = None, engine_proxy: bool = False, cl_config: dict | None = None,
                 genesis_delay: int = 30, keep: bool = False, workdir: Path | None = None, run_id: str | None = None):
        self.el = el if isinstance(el, ELRole) else GethEL(el, flags=list(geth_flags or []))
        self.cl = cl if isinstance(cl, CLRole) else PrysmCL(cl, beacon_flags=list(beacon_flags or []),
                                                            validator_flags=list(validator_flags or []))
        self.genesis_image = genesis_image or genesis_prysm_image or self.cl.image
        self.params = params or C.ForkParams()
        self.validators = validators
        self.extra_alloc = extra_alloc
        self.engine_proxy = engine_proxy      # run the recording/rewriting Engine API proxy between the beacon node and the EL
        self.genesis_delay, self.keep = genesis_delay, keep
        self.run = run_id or secrets.token_hex(3)
        self.net = f"{PREFIX}{self.run}-net"
        self.w = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="pair-run-"))
        self.secret = bytes.fromhex(C.JWT_HEX)
        self.sched: C.ForkSchedule | None = None
        self.ports: dict[str, int] = {}
        self.t_start = 0.0
        self.timings: dict[str, float] = {}
        self._el_cache: list[dict] = []
        self._ids = 0
        self._unanswered: set[str] = set()   # endpoints whose last request got no answer: one attempt until they answer
        self.containers: list[str] = []
        self.extra_cl: dict = dict(cl_config or {})   # chain-config values on top of C.cl_config (scenarios' cl_config, pinned forks)
        self._gvr: bytes | None = None
        self.el_peering: str | None = None   # how a CL role's EL peering went (LighthouseCL._peer_els); None: no peering

    # ------------------------------------------------------------------ lifecycle
    def __enter__(self) -> "Devnet":
        try:
            return self.start()
        except BaseException:
            self.stop()
            raise

    def __exit__(self, *exc) -> None:
        if not self.keep:
            self.stop()

    def name(self, role: str) -> str:
        return f"{PREFIX}{self.run}-{role}"

    def run_container(self, role: str, image: str, args: list[str], *, mem: str, cpus: str, ports: dict[int, str] | None = None,
                      mounts: list[str] | None = None, entrypoint: str | None = None) -> None:
        """Start container `role` (named d.name(role), labelled eipbench.pair=1 + the lifecycle labels, on the devnet
        network) and record it for stop(). `ports` {container port: key}: published on 127.0.0.1, host port in
        self.ports[key]. A docker refusal is DevnetInfraError (the machine's, not the client's)."""
        cmd = ["docker", "run", "-d", "--name", self.name(role), "--label", "eipbench.pair=1", *docker_labels(), "--network", self.net,
               f"--memory={mem}", f"--memory-swap={mem}", f"--cpus={cpus}"]
        for cport, key in (ports or {}).items():
            cmd += ["-p", f"127.0.0.1::{cport}"]
        for m in mounts or []:
            cmd += ["-v", m]
        if entrypoint is not None:
            cmd += ["--entrypoint", entrypoint]
        try:
            sh(*cmd, image, *args)
        except DevnetError as e:   # `docker run -d` returns before the entrypoint runs: a failure is docker's, not the client's
            raise DevnetInfraError(f"docker run {role}: {e}") from e
        self.containers.append(self.name(role))
        for cport, key in (ports or {}).items():
            out = docker("port", self.name(role), str(cport)).strip().splitlines()[0]
            self.ports[key] = int(out.rsplit(":", 1)[1])

    _run = run_container

    def _prepare(self) -> None:
        t0 = time.time()
        genesis_time = int(time.time()) + self.genesis_delay
        self.sched = generate_prysm_genesis(
            self.w, self.genesis_image, self.params, self.validators, genesis_time,
            self.extra_cl, self.extra_alloc,
            docker_extra=("--cpus", "1", "--label", "eipbench.pair=1", "--name", f"{PREFIX}{self.run}-genesis"),
        )
        self.el.write_genesis(self)
        self.cl.prepare(self)
        self.timings["prepare"] = time.time() - t0

    def write_keystores(self, dest: Path, password: str) -> list[Path]:
        """EIP-2335 keystores of interop keys 0..N-1 (pubkeys from genesis.json), dest/keystore-<i>.json, for a CL role's
        prepare() (a wallet import, a validator client's keys dir)."""
        return write_keystores_for(genesis_pubkeys(self.w, self.validators), range(self.validators), dest, password)

    def start(self) -> "Devnet":
        """Bring the devnet up. If a loaded machine made genesis arrive before the containers (genesis_time is fixed in
        genesis.ssz), tear down and retry with a longer genesis delay (max 3 attempts)."""
        self.t_start = time.time()
        try:
            sh("docker", "network", "create", "--label", "eipbench.pair=1", *docker_labels(), self.net)
        except DevnetError as e:
            raise DevnetInfraError(f"docker network create: {e}") from e
        for attempt in range(3):
            try:
                return self._start_once()
            except LateStart:
                for n in list(self.containers):
                    sh("docker", "rm", "-f", n, check=False)
                self.containers.clear()
                self._el_cache.clear()
                self.genesis_delay *= 2
                self.timings["late_start_retries"] = attempt + 1
                shutil.rmtree(self.w, ignore_errors=True)
        raise DevnetInfraError("devnet could not start before genesis in 3 attempts (machine overloaded)")

    def _start_once(self) -> "Devnet":
        self._prepare()
        if self.sched.genesis_time - time.time() < 8:
            raise LateStart()
        t0 = time.time()
        self.el.start(self, 0)
        engine_url = self.el.engine_url(self, 0)
        if self.engine_proxy:
            self._start_proxy()
            engine_url = f"http://{self.name('engproxy')}:8551"
        self.cl.start(self, engine_url)
        self.timings["containers_up"] = time.time() - t0
        if time.time() > self.sched.genesis_time + 1:
            raise LateStart()
        # wait for APIs
        deadline = time.time() + 90
        while time.time() < deadline:
            self._check_alive()
            try:
                self.el_rpc("eth_blockNumber")
                self.beacon_api("/eth/v1/node/version")
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        else:
            raise DevnetError("devnet did not come up\n" + self.diagnostics())
        return self

    # ------------------------------------------------------------------ engine proxy
    def _start_proxy(self) -> None:
        """Start engine_proxy (Go, built once per architecture and source hash into the cache) in front of the EL's auth
        port. The static binary runs in the EL image (any image with the binary mounted would do)."""
        arch = {"aarch64": "arm64", "arm64": "arm64", "x86_64": "amd64"}.get(docker("info", "--format", "{{.Architecture}}").strip(), "amd64")
        binary = engine_proxy_binary(arch)
        pdir = self.w / "proxy"
        pdir.mkdir(exist_ok=True)
        os.chmod(pdir, 0o777)
        (pdir / "rules.json").write_text("[]")
        os.chmod(pdir / "rules.json", 0o666)
        self._run("engproxy", self.el.image, ["-listen", ":8551", "-upstream", self.el.engine_url(self, 0), "-dir", "/pdir",
                                              *self.cl.proxy_flags],
                  mem="128m", cpus="0.3", mounts=[f"{binary}:/engine_proxy:ro", f"{pdir}:/pdir"], entrypoint="/engine_proxy")

    def proxy_calls(self, method: str | None = None) -> list[dict]:
        """Engine API calls the beacon node made (engine_proxy=True), oldest first, optionally of one method."""
        p = self.w / "proxy" / "calls.jsonl"
        if not p.exists():
            return []
        out = []
        for ln in p.read_text().splitlines():
            try:
                c = json.loads(ln)
            except ValueError:
                continue
            if method is None or c["method"] == method:
                out.append(c)
        return out

    def proxy_rules(self, rules: list[dict]) -> None:
        """Replace the rewrite rules of the proxy: {id, method, index, value, skip, times} and optionally path (field inside
        params[index]), match ({field: value}), contains (substring), drop, response_path (rewrite the upstream response at
        that dotted path instead of the parameters) (see engine_proxy/main.go). skip / times of a rule on the payload
        attributes of engine_forkchoiceUpdated* (index 1, attributes with a slotNumber) count distinct slots, not calls:
        a beacon node may send one slot's attributes several times (Lighthouse does), and a window then still covers that
        many slots, every call of them rewritten."""
        dst = self.w / "proxy" / "rules.json"
        tmp = dst.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rules))
        os.replace(tmp, dst)

    def stop(self) -> None:
        for n in list(self.containers):
            sh("docker", "rm", "-f", n, check=False)
        self.containers.clear()
        sh("docker", "network", "rm", self.net, check=False)
        if not self.keep:
            shutil.rmtree(self.w, ignore_errors=True)

    def _check_alive(self) -> None:
        for n in self.containers:
            out = docker("inspect", "-f", "{{.State.Running}} {{.State.ExitCode}} {{.State.OOMKilled}}", n, check=False).split()
            if out and out[0] != "true":
                raise DevnetError(f"container {n} exited (code {out[1]}, oom={out[2]})\n" + self.diagnostics(n))

    # ------------------------------------------------------------------ logs
    def logs(self, role: str, tail: int | str = 60) -> str:
        r = sh("docker", "logs", "--tail", str(tail), self.name(role), check=False)
        return (r.stdout + r.stderr).decode(errors="replace")

    def diagnostics(self, only: str | None = None) -> str:
        out = []
        for n in self.containers:
            if only and n != only:
                continue
            role = n.removeprefix(f"{PREFIX}{self.run}-")
            out.append(f"--- {role}\n{self.logs(role, 25)[-2500:]}")
        return "\n".join(out)

    # ------------------------------------------------------------------ APIs
    def _http(self, endpoint: str, what: str, call, timeout: float, retry: bool):
        """`call(timeout)` (one HTTP request to `endpoint`); a read timeout or a lost connection is retried when the
        request only reads (`retry`), then raised as NodeUnresponsive, as is a refused connection. An HTTP error status
        is an answer: urllib.error.HTTPError goes to the caller. An endpoint that did not answer its last request gets
        one attempt (no retries) until it answers again, so a hung node costs every later call one timeout, not three
        (the driver's cap covers the scenarios that still ask it); a slow node keeps the caller's timeout."""
        unanswered = self.__dict__.setdefault("_unanswered", set())
        attempts = 1 if endpoint in unanswered or not retry else HTTP_ATTEMPTS
        last: BaseException | None = None
        for i in range(attempts):
            try:
                out = call(timeout)
                unanswered.discard(endpoint)
                return out
            except urllib.error.HTTPError:
                unanswered.discard(endpoint)
                raise
            except urllib.error.URLError as e:   # no connection (refused, unreachable) or a connect timeout
                last = e.reason if isinstance(e.reason, BaseException) else e
                if not isinstance(last, TimeoutError):
                    break
            except HTTP_TRANSIENT as e:
                last = e
            if i + 1 < attempts:
                time.sleep(1 + i)
        unanswered.add(endpoint)
        tries = f" ({attempts} attempts)" if attempts > 1 else ""
        raise NodeUnresponsive(f"{what}: no answer from {endpoint}{tries}: {type(last).__name__}: {last}") from last

    def beacon_api(self, path: str, *, port_key: str = "beacon", payload: dict | list | None = None, timeout: float = 15):
        """GET (or POST with payload) on the Beacon API, returns parsed JSON; raises RPCError(404...) on HTTP errors and
        NodeUnresponsive when the node does not answer (a GET is asked again first)."""
        url = f"http://127.0.0.1:{self.ports[port_key]}{path}"
        try:
            return self._http(port_key, f"Beacon API {path.split('?')[0]}", lambda t: http_json(url, payload, timeout=t), timeout,
                              retry=payload is None)
        except urllib.error.HTTPError as e:
            raise RPCError(path, {"code": e.code, "message": e.read().decode(errors="replace")[:300]}) from None

    def _rpc(self, url: str, method: str, params: list, headers: dict | None = None, timeout: float = 30):
        self._ids += 1
        body = {"jsonrpc": "2.0", "id": self._ids, "method": method, "params": params}
        try:
            resp = self._http(url, method, lambda t: http_json(url, body, headers, t), timeout, retry=method.startswith(READ_RPC_PREFIXES))
        except urllib.error.HTTPError as e:
            raise RPCError(method, {"code": e.code, "message": e.read().decode(errors="replace")[:300]}) from None
        if "error" in resp:
            raise RPCError(method, resp["error"])
        return resp["result"]

    def el_rpc(self, method: str, *params, port_key: str = "el"):
        return self._rpc(f"http://127.0.0.1:{self.ports[port_key]}", method, list(params))

    def engine(self, method: str, *params, port_key: str = "auth"):
        """Authenticated Engine API call on the EL's auth port (reads are safe; writes interfere with the beacon node)."""
        return self._rpc(f"http://127.0.0.1:{self.ports[port_key]}", method, list(params),
                         {"Authorization": f"Bearer {jwt_token(self.secret)}"})

    # ------------------------------------------------------------------ chain observation
    def head_slot(self, port_key: str = "beacon") -> int:
        return int(self.beacon_api("/eth/v1/beacon/headers/head", port_key=port_key)["data"]["header"]["message"]["slot"])

    def genesis_validators_root(self) -> bytes:
        """The beacon chain's genesis validators root (signing domains), fetched once."""
        if self._gvr is None:
            self._gvr = bytes.fromhex(self.beacon_api("/eth/v1/beacon/genesis")["data"]["genesis_validators_root"][2:])
        return self._gvr

    def current_slot(self) -> int:
        return max(-1, (int(time.time()) - self.sched.genesis_time) // self.sched.seconds_per_slot)

    def finality(self) -> dict:
        d = self.beacon_api("/eth/v1/beacon/states/head/finality_checkpoints")["data"]
        return {k: int(d[k]["epoch"]) for k in ("previous_justified", "current_justified", "finalized")}

    def wait_slot(self, slot: int, timeout: float = 300) -> int:
        """Block until wall clock is `slot` + 1s and, on a loaded host, until the node imported a block of `slot` or later
        (at most two more slots: a missed slot never shows up); returns head slot."""
        t_end = self.sched.slot_time(slot) + 1
        if t_end - time.time() > timeout:
            raise DevnetError(f"slot {slot} too far away")
        while time.time() < t_end:
            self._check_alive()
            time.sleep(min(1.0, max(0.05, t_end - time.time())))
        grace = self.sched.slot_time(slot + 2) + 1
        head = self.head_slot()
        while head < slot and time.time() < grace:
            self._check_alive()
            time.sleep(0.25)
            head = self.head_slot()
        return head

    def patience(self, seconds: float) -> "Patience":
        """A timeout of `seconds` measured in chain progress (see Patience), for every wait on inclusion."""
        return Patience(self, seconds)

    def wait_finalized(self, epoch: int, timeout: float = 600) -> float:
        """Wait until finalized epoch >= epoch. Returns seconds since genesis_time. A beacon node that has answered
        nothing for UNANSWERED_GIVE_UP_S (NodeUnresponsive on every poll) will not finalize: its error is raised."""
        t_end = time.time() + timeout
        silent_since = None
        while time.time() < t_end:
            self._check_alive()
            try:
                if self.finality()["finalized"] >= epoch:
                    return time.time() - self.sched.genesis_time
                silent_since = None
            except NodeUnresponsive:
                silent_since = silent_since or time.time()
                if time.time() - silent_since >= UNANSWERED_GIVE_UP_S:
                    raise
            except (RPCError, OSError, urllib.error.URLError):
                silent_since = None
            time.sleep(1)
        try:      # the last finality for the message; a node that does not answer said nothing (it crashed the driver here)
            last = self.finality()
        except (RPCError, OSError, urllib.error.URLError) as e:
            last = f"unavailable: {type(e).__name__}"
        raise DevnetError(f"finalized epoch {epoch} not reached in {timeout}s: {last}")

    def get_block(self, slot: int) -> dict | None:
        """Beacon block (JSON envelope of /eth/v2/beacon/blocks/{slot}) or None for a missed slot."""
        try:
            return self.beacon_api(f"/eth/v2/beacon/blocks/{slot}")
        except RPCError as e:
            if e.code == 404:
                return None
            raise

    def missed_slots(self, first: int, last: int) -> list[int]:
        out = []
        for s in range(first, last + 1):
            try:
                h = self.beacon_api(f"/eth/v1/beacon/headers/{s}")["data"]["header"]["message"]["slot"]
                if int(h) != s:
                    out.append(s)
            except RPCError as e:
                if e.code == 404:
                    out.append(s)
                else:
                    raise
        return out

    def el_head(self, port_key: str = "el") -> int:
        return int(self.el_rpc("eth_blockNumber", port_key=port_key), 16)

    def el_blocks(self, upto: int | None = None) -> list[dict]:
        """EL blocks 1..upto (cached incrementally): {number, hash, timestamp, slot, raw, txs, extra}."""
        upto = self.el_head() if upto is None else upto
        # a reorg replaced cached blocks: drop the cached tail from the first block that is no longer canonical (a
        # stale block left in the list makes its canonical child look parentless, e.g. to the EELS replay)
        while self._el_cache:
            top = self._el_cache[-1]
            b = self.el_rpc("eth_getBlockByNumber", hex(top["number"]), False)
            if b is not None and b["hash"] == top["hash"]:
                break
            self._el_cache.pop()
        while len(self._el_cache) < upto:
            n = len(self._el_cache) + 1
            b = self.el_rpc("eth_getBlockByNumber", hex(n), False)
            if b is None:
                break
            ts = int(b["timestamp"], 16)
            self._el_cache.append({"number": n, "hash": b["hash"], "timestamp": ts, "slot": self.sched.slot_of(ts),
                                   "raw": self.el.raw_block(self, n), "txs": b["transactions"],
                                   "extra": b["extraData"], "gas_used": int(b["gasUsed"], 16), "block": b})
        return list(self._el_cache[:upto])

    def get_payload(self, slot: int) -> dict | None:
        """The EL block built for `slot` (matched by timestamp) or None."""
        ts = self.sched.slot_time(slot)
        for b in self.el_blocks():
            if b["timestamp"] == ts:
                return b
        return None

    def raw_header(self, n: int, port_key: str = "el") -> str:
        """RLP of the header of EL block n (0x-hex), through the EL role."""
        return self.el.raw_header(self, n, port_key)

    def txpool_content(self, port_key: str = "el") -> dict:
        return self.el.txpool_content(self, port_key)

    # ------------------------------------------------------------------ validators (through the CL role)
    def pause_validators(self) -> None:
        """No validator duties until resume_validators (the beacon node keeps running): a non-finalizing chain."""
        self.cl.pause_validators(self)

    def resume_validators(self) -> None:
        self.cl.resume_validators(self)

    # ------------------------------------------------------------------ transactions
    def send_tx(self, raw: bytes | str, *, port_key: str = "el") -> str:
        h = raw if isinstance(raw, str) else "0x" + raw.hex()
        return self.el_rpc("eth_sendRawTransaction", h, port_key=port_key)

    def wait_receipt(self, tx_hash: str, timeout: float = 60) -> dict:
        """The receipt of `tx_hash`, polled until receipt_wait_over; NoReceipt, with the chain's progress, when the EL
        never included it."""
        p, el0 = self.patience(timeout), self.el_head_or_none()
        while True:
            r = self.el_rpc("eth_getTransactionReceipt", tx_hash)
            if r:
                return r
            if receipt_wait_over(self, p, el0):
                raise NoReceipt(f"no receipt for {tx_hash} in {time.time() - p.t0:.0f}s ({p.heads} new head blocks; "
                                f"{self.progress_note(el0)})")
            self._check_alive()
            time.sleep(0.5)

    def el_head_or_none(self) -> int | None:
        try:
            return self.el_head()
        except Exception:  # noqa: BLE001  (a busy node: no reference point)
            return None

    def progress_note(self, el0: int | None = None) -> str:
        """'EL head N (+k since the wait began), beacon head slot S' for a failure message; a silent node is named."""
        el = self.el_head_or_none()
        try:
            bh = self.head_slot()
        except Exception as e:  # noqa: BLE001
            bh = f"unavailable ({type(e).__name__})"
        grew = f" (+{el - el0} since the wait began)" if el is not None and el0 is not None else ""
        return f"EL head {el if el is not None else 'unavailable'}{grew}, beacon head slot {bh}"

    # ------------------------------------------------------------------ second pair (sync check)
    def start_sync_pair(self) -> None:
        """Start EL node 1 + beacon node 1 (no validators) peered with beacon node 0; it must sync the whole chain.
        Host ports: el2, auth2, beacon2."""
        self.el.start(self, 1)
        self.start_sync_beacon()

    def start_sync_beacon(self, fresh: bool = False) -> None:
        """(Re)start beacon node 1 on EL node 1 (CLRole.start_sync). fresh=True: a new container (new p2p identity)."""
        self.cl.start_sync(self, self.el.engine_url(self, 1), fresh)

    def stop_sync_pair(self) -> None:
        """Stop and remove the second EL + beacon pair started by `start_sync_pair` so a later SYNC scenario starts fresh."""
        for role in (self.cl.beacon_names[1], self.el.names[1]):
            cname = self.name(role)
            docker("rm", "-f", cname, check=False)
            if cname in self.containers:
                self.containers.remove(cname)
        for k in ("el2", "auth2", "beacon2"):
            self.ports.pop(k, None)

    def sync_logs(self, tail: int | str = 60) -> str:
        """Logs of the syncing beacon node (beacon node 1)."""
        return self.logs(self.cl.beacon_names[1], tail)


def receipt_wait_over(d, p: "Patience", el0: int | None) -> bool:
    """Whether a wait for a transaction's inclusion, begun with Patience `p` at EL head `el0`, is over. The patience must
    be over (its time, and as many new beacon head blocks as it holds slots), and then the EL either added no block (no
    block could include the transaction: the chain halted or its execution stalled) or added as many blocks as the
    patience holds slots without including it. An EL that added blocks, but fewer, is waited for up to the patience's
    hard cap: on a loaded host payloads come slower than beacon blocks (slots without a payload), and 10 beacon blocks
    with 3 payloads are not 10 chances to include the transaction."""
    if not p.over():
        return False
    if time.time() >= p.cap or el0 is None:
        return True
    try:
        added = d.el_head() - el0
    except Exception:  # noqa: BLE001  (the EL stopped answering: nothing more to wait for)
        return True
    return not 0 < added < p.blocks


class Patience:
    """A wait budget of `seconds` that does not run out on a loaded host: it is over once BOTH the wall-clock budget has
    passed AND the beacon chain has produced as many new head blocks as the budget holds slots (`seconds` /
    SECONDS_PER_SLOT, at least 1) since it started, so missed slots, slow imports or a descheduled scenario process
    extend it. A hard cap (4x the budget + 60 s) still ends a wait on a stalled chain. Scenario waits ("included within N
    slots", receipts, pool -> block) use it instead of a fixed time.time() deadline."""

    def __init__(self, d: "Devnet", seconds: float):
        self.d, self.t0, self.seconds = d, time.time(), float(seconds)
        self.blocks = max(1, int(round(self.seconds / max(1, d.sched.seconds_per_slot))))
        self.cap = self.t0 + 4 * self.seconds + 60
        self.heads, self.last = 0, self._head()

    def _head(self) -> int | None:
        try:
            return self.d.head_slot()
        except Exception:  # noqa: BLE001  (the node is busy: count nothing)
            return None

    def over(self) -> bool:
        now = time.time()
        h = self._head()
        if h is not None and self.last is not None and h > self.last:
            self.heads += 1
        if h is not None:
            self.last = h
        if now < self.t0 + self.seconds:
            return False
        return now >= self.cap or self.heads >= self.blocks
