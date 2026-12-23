"""Client roles of the full-node testkit: how one EL client's candidate node is started and how its JSON-RPC answers
map onto the shapes the cases check (geth's, the shapes the cases were written against).

Stdlib only (runs in the specs venv; imported by node.py as a top-level module). One role per client:

    GethRole          `geth init` + geth flags in a /bin/sh entry script (the original driver, unchanged)
    NethermindRole    /nethermind/nethermind of the candidate image (eip_bench.clients.nethermind.ensure_image) on the
                      same geth-style genesis (Nethermind's GethGenesisLoader; the BenchFork scaffold maps
                      benchForkTime), RocksDB in the container layer so restarts keep the chain
    RethRole          `reth init` + `reth node` of the candidate image (eip_bench.clients.reth.cand_image: the
                      gated release binary at /usr/local/bin/reth) on the same geth-format genesis (reth's chainspec
                      reads benchForkTime from the config's extra fields), MDBX in the container layer

The interface (subclass GethRole, override what differs, register the instance in ROLES under the client's registry
name; scorers.fullnode.score_fullnode(..., client=<name>, image=<candidate node image>) runs the driver with it):

    name           the client's registry name (driver --client, node.CLIENT)
    entrypoint     the container entrypoint of the candidate image
    command(n, flags) -> list[str]
                   the docker run arguments after the image for Node `n` (n.network, n.init_once, n.chain_id,
                   n.gas_limit); the node gets /cfg/genesis.json (geth format, after `genesis`), /cfg/jwt.hex, HTTP
                   JSON-RPC on 8545 and the Engine API on 8551, its datadir in the container layer (restart() keeps it).
                   `flags` are the GETH flags the case asks for (@case(flags=[...])): translate them, raise
                   UnsupportedFlag for one with no equivalent (the case is then not applicable)
    genesis(g) -> dict   the geth-format genesis as this client must read it
    shim(method, result) -> result   a result whose JSON shape differs from geth's although the meaning is the same,
                   rewritten to geth's shape (the shape every case checks)
    absent         geth-only RPC methods the client does not have (geth extensions, the miner namespace); a call is
                   node.NotApplicable before it reaches the node. Never a method a task asks the agent to implement
    request(method, params, node) -> params   the params as this client must get them to mean what geth makes of
                   them (a default geth applies that the client does not, made explicit: Reth's eth_simulateV1 call gas);
                   identity for geth. May raise UnsupportedRequest for a request whose geth meaning the client's RPC
                   does not have (Reth: a block-override time moving eth_call & co. into another fork)
    check(method, params)   raise UnsupportedRequest for a request the client's RPC refuses by a policy that predates
                   any task (Nethermind: call-object access lists over its size limits)
    estimate_next_block
                   eth_estimateGas runs the call in a NEW block on top of the given one, timestamped max(parent + slot,
                   wall clock) (Nethermind), not in the given block (geth). With the testkit's synthetic timestamps
                   (BenchFork at 15000, the wall clock ~1.8e9) that is always the latest fork; node.py then answers an
                   estimate whose rules differ (an explicit block, a block override, a head before the last fork) by
                   geth's definition instead: the least gas for which eth_call at that block succeeds
    struct_gas_zero_on_failure
                   the struct logger's top-level "gas" of a failed call (debug_traceCall / debug_traceTransaction) is 0
                   (Nethermind), not the gas the call used (geth); node.py then fills it from the same request's
                   callTracer gasUsed
    strict_hex_prefix, strict_storage_keys
                   behaviour flags the cases consult where clients legitimately differ on input they need not reject:
                   eth_sendRawTransaction rejects data without the 0x prefix / a call object's access list rejects
                   storage keys shorter than 32 bytes (geth: both); Nethermind decodes the first and left-pads the second

A case that needs a missing method, flag or refused request is not applicable on that client (node.NotApplicable:
driver "not_applicable", left out of the score and listed), never a 0.
"""
from __future__ import annotations

import shlex

if __package__:
    from . import geth_tracers
    from .blake3_trie import keccak256 as _keccak
    from .blake3_trie import rlp_decode as _rlp
    from .blake3_trie import rlp_encode as _rlp_encode
else:
    import geth_tracers
    from blake3_trie import keccak256 as _keccak
    from blake3_trie import rlp_decode as _rlp
    from blake3_trie import rlp_encode as _rlp_encode


class UnsupportedFlag(ValueError):
    """A case flag the client has no equivalent for."""


class UnsupportedRequest(ValueError):
    """A request the client refuses by its own RPC policy, whatever the candidate implements (not the EIP's rule)."""


class CallError(Exception):
    """A Redirect's answer that is a JSON-RPC error of the original method (`err`: {"code", "message", "data"?})."""

    def __init__(self, err: dict):
        super().__init__(err.get("message"))
        self.err = err


class Redirect:
    """request()'s answer when the client gives geth's answer to `method` only through another request: Node.rpc sends
    `method`/`params` of the redirect instead and returns convert(result) as the result of the original method (CallError: its
    JSON-RPC error)."""

    def __init__(self, method: str, params: list, convert):
        self.method, self.params, self.convert = method, params, convert


class GethRole:
    name = "geth"
    entrypoint = "/bin/sh"
    absent: frozenset[str] = frozenset()
    strict_hex_prefix = True
    strict_storage_keys = True
    estimate_next_block = False
    struct_gas_zero_on_failure = False

    def check(self, method: str, params: list) -> None:
        """Raise UnsupportedRequest for a request this client's RPC refuses by its own policy."""

    def request(self, method: str, params: list, node=None) -> list:
        """The params this client gets for `method` (identity: the cases speak geth). Raises UnsupportedRequest for a
        request whose geth meaning this client's RPC cannot give (`node`: the Node asking: its fork table, its RPC)."""
        return params

    def genesis(self, g: dict) -> dict:
        return g

    # State retention (Node.retention -> the flags for it). geth's default keeps the states of the 128 most recent
    # blocks (128 in-memory diff layers; an older block's state is not available), which is "recent" too: no flag.
    RETENTION: dict[str, tuple[str, ...]] = {"": (), "recent": ()}

    def retention_flags(self, n) -> list[str]:
        try:
            return list(self.RETENTION[n.retention])
        except KeyError:
            raise ValueError(f"{self.name}: unknown state retention {n.retention!r} (RETENTION: "
                             f"{sorted(self.RETENTION)})") from None

    def command(self, n, flags: list[str]) -> list[str]:
        """docker run arguments after the image."""
        self.retention_flags(n)                     # geth: no flag for either retention
        peers, api = "--nodiscover --maxpeers 0", "eth,debug,net,txpool,miner,web3"
        if n.network:
            peers, api = "--nodiscover --maxpeers 5", api + ",admin"
        init = ("/geth --datadir /data init /cfg/genesis.json >/data-init.log 2>&1 || "
                "{ cat /data-init.log; exit 3; }; ")
        if n.init_once:
            init = f"[ -d /data/geth/chaindata ] || {{ {init}}}; "
        script = (init +
                  f"exec /geth --datadir /data --networkid {n.chain_id} {peers} --syncmode full "
                  "--http --http.addr 0.0.0.0 --http.port 8545 --http.vhosts '*' "
                  f"--http.api {api} "
                  "--authrpc.addr 0.0.0.0 --authrpc.port 8551 --authrpc.vhosts '*' "
                  f"--authrpc.jwtsecret /cfg/jwt.hex --verbosity 3 {' '.join(flags)}")
        return ["-c", script]

    def shim(self, method: str, result):
        return result


def _access_lists(x):
    """Every "accessList" array inside the JSON params `x`."""
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "accessList" and isinstance(v, list):
                yield v
            else:
                yield from _access_lists(v)
    elif isinstance(x, list):
        for v in x:
            yield from _access_lists(v)


def _qty(x):
    """A JSON number (or a decimal string) as a 0x quantity; a 0x string unchanged."""
    if isinstance(x, bool):
        return x
    if isinstance(x, int):
        return hex(x)
    if isinstance(x, str) and x.isdigit():
        return hex(int(x))
    return x


class NethermindRole(GethRole):
    name = "nethermind"
    entrypoint = "/nethermind/nethermind"
    # geth-only RPC methods (namespaces Nethermind does not have, or geth extensions). miner_*: Nethermind sets its
    # block-production options at start-up only (Blocks.*), there is no runtime miner API; admin_{export,import}Chain:
    # geth extensions. No case may use them (tests/test_fullnode.py test_cases_use_no_client_specific_api): a case
    # sets the builder through the client's start-up options (FLAGS) and imports blocks through the Engine API.
    # (Nethermind has eth_getHeaderByNumber / eth_getHeaderByHash.)
    absent = frozenset({"miner_setExtra", "miner_setGasPrice", "miner_setGasLimit", "admin_exportChain",
                        "admin_importChain"})
    MODULES = "eth,debug,net,txpool,web3,admin,trace,proof,parity,subscribe"
    strict_hex_prefix = False
    strict_storage_keys = False
    estimate_next_block = True      # Nethermind.Facade BlockchainBridge.RunEstimateGas (treatBlockHeaderAsParentBlock)
    struct_gas_zero_on_failure = True
    # Nethermind.Facade AccessListForRpc: a call object's access list holds at most 1000 entries, 1000 storage keys per
    # entry and 10000 keys in all (-32602 otherwise), whatever the chain's rules
    AL_ENTRIES, AL_KEYS_PER_ENTRY, AL_KEYS = 1000, 1000, 10000

    def check(self, method: str, params: list) -> None:
        for al in _access_lists(params):
            keys = [len(e.get("storageKeys") or []) for e in al if isinstance(e, dict)]
            if len(al) > self.AL_ENTRIES or any(k > self.AL_KEYS_PER_ENTRY for k in keys) or sum(keys) > self.AL_KEYS:
                raise UnsupportedRequest(
                    f"{method}: a call-object access list of {len(al)} entries / {sum(keys)} keys is over Nethermind's "
                    f"JSON-RPC limits ({self.AL_ENTRIES} entries, {self.AL_KEYS_PER_ENTRY} keys per entry, "
                    f"{self.AL_KEYS} keys)")
    def request(self, method: str, params: list, node=None) -> list:
        if method == "eth_createAccessList" and params and isinstance(params[0], dict):
            return self._create_access_list(params, node)
        if method in TRACE_METHODS and node is not None:
            n_head = 2 if method == "debug_traceCall" else 1
            cfg = params[n_head] if len(params) > n_head and isinstance(params[n_head], dict) else None
            if cfg and cfg.get("tracer") in self.DERIVED_TRACERS:
                return self._derived_trace(method, list(params[:n_head]), cfg, node)
        return params

    # eth_createAccessList. geth answers the access list the call touched, less the sender, the recipient and the
    # precompiles where it holds no storage key. Nethermind's default (optimize=true) answers an EMPTY list whenever the
    # call costs less without one, which under EIP-7981 (Amsterdam: access-list bytes billed at the calldata floor
    # rate) is nearly every call (Nethermind.Facade BlockchainBridge.ConvergeAccessList): "slot 1 missing from
    # eth_createAccessList: []" on every Nethermind row (2026-12-10: eof-structured-bytecode, riscv-native-vm,
    # state-expiry-revival). optimize=false answers the touched list (less the fee recipient and the precompiles without
    # keys); its sender / recipient entries without keys are then left out as geth leaves them out.
    def _create_access_list(self, params: list, node) -> Redirect:
        call = params[0]
        p = [*params[:3], *([None] * (3 - len(params[:3])))]
        sender = str(call.get("from") or "0x" + "00" * 20).lower()
        to = str(call.get("to") or "").lower()
        if not to and node is not None:          # a creation: geth leaves out the address it creates
            try:
                nonce = _int(call["nonce"]) if call.get("nonce") is not None else _int(node._call(
                    node.http, "eth_getTransactionCount", [sender, p[1] or "latest"], {}, 60))
                to = "0x" + _keccak(_rlp_encode([bytes.fromhex(sender[2:]), nonce]))[12:].hex()
            except Exception:  # noqa: BLE001  (no nonce: the created address stays in the list)
                to = ""
        drop = {sender, to} - {""}

        def convert(res):
            if not (isinstance(res, dict) and isinstance(res.get("accessList"), list)):
                return res
            kept = [e for e in res["accessList"] if not (
                isinstance(e, dict) and str(e.get("address") or "").lower() in drop and not e.get("storageKeys"))]
            if len(kept) == len(res["accessList"]) or node is None:
                return {**res, "accessList": kept}
            # Nethermind's gasUsed is that of a run WITH the dropped entries (each address costs as a list entry); geth's
            # is that of the transaction carrying the returned list -- what a case compares with the receipt of that
            # transaction. The same call traced with the returned list gives it (callTracer's top-level gasUsed / error
            # are the transaction's). 2026-12-10: binding-access-lists' receipt gasUsed == createAccessList gasUsed.
            opts = {"tracer": "callTracer", **({"stateOverrides": p[2]} if p[2] else {})}
            tr = node._call(node.http, "debug_traceCall", [{**call, "accessList": kept}, p[1] or "latest", opts], {}, 60)
            if not isinstance(tr, dict) or tr.get("gasUsed") is None:
                return {**res, "accessList": kept}
            out = {**{k: v for k, v in res.items() if k != "error"}, "accessList": kept, "gasUsed": tr["gasUsed"]}
            if tr.get("error"):
                out["error"] = res.get("error") or tr["error"]
            return out
        return Redirect("eth_createAccessList", [*p[:3], False], convert)

    # geth tracers stock Nethermind does not have (an unknown tracer name is compiled as JavaScript: "-32603 Internal
    # error" on every row, 2026-12-10), rebuilt from Nethermind's own callTracer / struct-logger output as geth derives
    # them from the same execution events (fullnode/geth_tracers.py); muxTracer runs its tracers one by one
    DERIVED_TRACERS = frozenset(("flatCallTracer", "keccak256PreimageTracer", "erc7562Tracer", "muxTracer"))

    def _derived_trace(self, method: str, head: list, cfg: dict, node) -> Redirect:
        block = method.startswith("debug_traceBlock")
        base = {k: v for k, v in cfg.items() if k not in ("tracer", "tracerConfig", "enableMemory", "disableMemory",
                                                           "disableStack", "disableStorage", "enableReturnData")}
        call_cfg = {**base, "tracer": "callTracer", "tracerConfig": {"withLog": True}}
        log_cfg = {**base, "enableMemory": True, "disableStorage": True, "disableStack": False}

        def rpc(m: str, *p):
            return node._call(node.http, m, list(p), {}, 60)

        def trace(c: dict):
            return rpc(method, *head, c)

        def per_tx(res) -> list:
            """[(tx hash or None, result)] of a trace result (one per transaction of a block trace)."""
            if block:
                return [((r or {}).get("txHash"), (r or {}).get("result")) for r in res or []]
            return [(head[0] if method == "debug_traceTransaction" else None, res)]

        def assemble(items: list):
            if block:
                return [{"txHash": h, "result": r} for h, r in items]
            return items[0][1] if items else None

        def contexts(items: list) -> list[dict]:
            """flatCallTracer's block / transaction context per item."""
            if method == "debug_traceCall":
                return [{} for _ in items]
            try:
                if block:
                    b = rpc("eth_getBlockByHash" if method == "debug_traceBlockByHash" else "eth_getBlockByNumber",
                            head[0], False)
                    return [{"blockHash": b["hash"], "blockNumber": b["number"], "transactionHash": h,
                             "transactionPosition": i} for i, (h, _) in enumerate(items)]
                t = rpc("eth_getTransactionByHash", head[0]) or {}
                return [{"blockHash": t.get("blockHash"), "blockNumber": t.get("blockNumber"),
                         "transactionHash": head[0], "transactionPosition": t.get("transactionIndex")}]
            except Exception:  # noqa: BLE001  (context fields are informational)
                return [{} for _ in items]

        def code_size_at() -> callable:
            if method == "debug_traceCall":
                ref = head[1] if len(head) > 1 and head[1] is not None else "latest"
            elif method == "debug_traceTransaction":
                ref = (rpc("eth_getTransactionByHash", head[0]) or {}).get("blockNumber") or "latest"
            else:
                ref = head[0]
                if method == "debug_traceBlockByHash":
                    ref = {"blockHash": head[0]}
            sizes: dict[str, int] = {}

            def size(addr: str) -> int:
                if addr not in sizes:
                    code = rpc("eth_getCode", addr, ref) or "0x"
                    sizes[addr] = (len(code) - 2) // 2
                return sizes[addr]
            return size

        def derive(name: str, tcfg, first=None):
            tcfg = tcfg if isinstance(tcfg, dict) else {}
            if name == "flatCallTracer":
                items = per_tx(first if first is not None else trace({**base, "tracer": "callTracer"}))
                ctxs = contexts(items)
                inc = bool(tcfg.get("includePrecompiles"))
                return assemble([(h, geth_tracers.flat_calls(r, c, inc) if isinstance(r, dict) else r)
                                 for (h, r), c in zip(items, ctxs)])
            if name == "keccak256PreimageTracer":
                items = per_tx(first if first is not None else trace(log_cfg))
                return assemble([(h, geth_tracers.keccak_preimages(geth_tracers._logs_of(r))) for h, r in items])
            if name == "erc7562Tracer":
                calls = per_tx(first if first is not None else trace(call_cfg))
                logs = per_tx(trace(log_cfg))
                size = code_size_at()
                return assemble([(h, geth_tracers.erc7562(r, geth_tracers._logs_of(lg), size) if isinstance(r, dict)
                                  else r) for (h, r), (_, lg) in zip(calls, logs)])
            if name == "muxTracer":
                parts = {sub: derive(sub, scfg) for sub, scfg in tcfg.items()}
                if not block:
                    return parts
                txs = [h for h, _ in per_tx(next(iter(parts.values())))] if parts else []
                return [{"txHash": h, "result": {sub: (res[i] or {}).get("result") for sub, res in parts.items()}}
                        for i, h in enumerate(txs)]
            return trace({**base, "tracer": name, **({"tracerConfig": tcfg} if tcfg else {})})

        name, tcfg = cfg["tracer"], cfg.get("tracerConfig")
        first_cfg = {"flatCallTracer": {**base, "tracer": "callTracer"}, "keccak256PreimageTracer": log_cfg,
                     "erc7562Tracer": call_cfg}.get(name)
        if first_cfg is None:                     # muxTracer: every part through derive's own requests
            return Redirect("web3_clientVersion", [], lambda _: derive(name, tcfg))
        return Redirect(method, [*head, first_cfg], lambda res: derive(name, tcfg, first=res))

    MEMORY_HINT = 384 * 1024 * 1024     # bytes Nethermind sizes its caches for (the container has 1 GiB)
    # State retention. A fresh node runs Nethermind's flat state backend (FlatDb.Enabled, its default; Pruning.* is the
    # patricia trie's): while finality advances it keeps the states of the last MinReorgDepth (128) to MinReorgDepth +
    # CompactSize (160) blocks, the persisted base moving in CompactSize (32) steps at a random compaction offset and
    # asynchronously; while finality stalls it keeps far deeper ones (EnableLongFinality: the persisted-snapshot tier,
    # up to LongFinalityMaxReorgDepth). Measured with stock Nethermind (2026-11-27): eth_getProof at a block 130 deep
    # answered with finality stalled and, from run to run, answered or not with it advancing; geth's 128 diff layers
    # never have that state.
    #   ""        as before, every task that sets no retention
    #   "recent"  geth's default window: long finality off and a force-persist backstop (MaxReorgDepth) of 120 bound the
    #             queryable states to at most the last 120 blocks whether finality advances or not, MinReorgDepth 88
    #             keeps at least the last 88; the 10 blocks below 130 absorb the asynchronous persistence. Measured
    #             (140 blocks, 2026-11-27): finality advancing, served to depth 88, gone from 96; finality stalled,
    #             gone from depth 121 at the latest; depth 130 gone in every run
    RETENTION = {"": ("--Pruning.Mode", "None"),
                 "recent": ("--FlatDb.EnableLongFinality", "false", "--FlatDb.MinReorgDepth", "88",
                            "--FlatDb.MaxReorgDepth", "120")}

    def genesis(self, g: dict) -> dict:
        """Nethermind's geth-genesis loader is stricter than geth: 0x-prefixed alloc keys, no null header fields."""
        g = {k: v for k, v in g.items() if v is not None}
        g["alloc"] = {(a if a.startswith("0x") else "0x" + a): acc for a, acc in (g.get("alloc") or {}).items()}
        return g

    # geth flag -> Nethermind option (value passed through unless a function maps it); None: no equivalent needed
    # (Nethermind's default already behaves as the flag asks)
    FLAGS = {
        "--miner.extradata": "--Blocks.ExtraData",
        "--miner.gasprice": "--Blocks.MinGasPrice",
        # geth: 0 = no cap. Nethermind: the cap of eth_call / estimateGas / traceCall gas
        "--rpc.gascap": ("--JsonRpc.GasCap", lambda v: str(1 << 62) if int(v) == 0 else v),
        # geth's log index off (eth_getLogs scans blocks); Nethermind's log index is off by default
        "--history.logs.disable": None,
        # client-neutral EL custodian flag specified by history-expiry-verifiable-custody
        "--history.custodian": "--history.custodian",
    }
    VALUELESS = {"--history.logs.disable", "--history.custodian"}

    def map_flags(self, flags: list[str]) -> list[str]:
        out, i = [], 0
        while i < len(flags):
            f = flags[i]
            name, eq, inline = f.partition("=")
            if name not in self.FLAGS:
                raise UnsupportedFlag(f"no {self.name} equivalent of the geth flag {f}")
            if name in self.VALUELESS:
                val, i = None, i + 1
            elif eq:
                val, i = inline, i + 1
            else:
                if i + 1 >= len(flags):
                    raise UnsupportedFlag(f"geth flag {f} without a value")
                val, i = flags[i + 1], i + 2
            m = self.FLAGS[name]
            if m is None:
                continue
            if name in self.VALUELESS:
                out.append(m if isinstance(m, str) else m[0])
                continue
            opt, conv = (m, None) if isinstance(m, str) else m
            out += [opt, conv(val) if conv else val]
        return out

    def command(self, n, flags: list[str]) -> list[str]:
        peers = ["--Network.MaxActivePeers", "5" if n.network else "0", "--Init.DiscoveryEnabled", "false",
                 "--Network.ExternalIp", "127.0.0.1"]
        return ["--config", "none", "--Init.ChainSpecPath", "/cfg/genesis.json", "--data-dir", "/data",
                "--Init.MemoryHint", str(self.MEMORY_HINT), "--Merge.Enabled", "true",
                "--Sync.SnapSync", "false", "--Sync.FastSync", "false", *self.retention_flags(n),
                "--JsonRpc.Enabled", "true", "--JsonRpc.Host", "0.0.0.0", "--JsonRpc.Port", "8545",
                "--JsonRpc.EngineHost", "0.0.0.0", "--JsonRpc.EnginePort", "8551",
                "--JsonRpc.JwtSecretFile", "/cfg/jwt.hex", "--JsonRpc.EnabledModules", self.MODULES,
                "--JsonRpc.EngineEnabledModules", "engine,eth,net,web3",
                "--HealthChecks.Enabled", "false", "--Blocks.TargetBlockGasLimit", str(n.gas_limit),
                # eth_estimateGas answers the least gas that succeeds, as geth does (Nethermind adds 1.5% by default)
                "--JsonRpc.EstimateErrorMargin", "0",
                *peers, *self.map_flags(flags)]

    def shim(self, method: str, result):
        if method == "txpool_status" and isinstance(result, dict):
            return {k: _qty(v) for k, v in result.items()}
        return result


def _geth_extra(v: str) -> str:
    """geth's --miner.extradata value (always the raw bytes of the string) as reth's --builder.extradata, which decodes
    a 0x-prefixed value as hex: such a value is passed as the hex of its own bytes."""
    return "0x" + v.encode().hex() if v.startswith("0x") else v


class RethRole(GethRole):
    """Reth (paradigmxyz/reth): `reth node` with the options of the pair devnet's Reth role (pair/roles.py), the
    shape geth's command line has here: HTTP JSON-RPC on 8545 (eth, debug, net, txpool, web3, admin, trace), the
    Engine API on 8551, no discovery (peers only through admin_addPeer on the case's network)."""
    name = "reth"
    entrypoint = "/bin/sh"
    # reth's miner_* namespace is a stub that accepts nothing (crates/rpc/rpc/src/miner.rs: every setter answers false;
    # the builder's extra data / gas price / gas limit are start-up options, --builder.*); admin_{export,import}Chain:
    # geth extensions (reth has `reth export-era` / `reth import` commands, no RPC)
    absent = frozenset({"miner_setExtra", "miner_setGasPrice", "miner_setGasLimit", "admin_exportChain",
                        "admin_importChain"})
    API = "eth,debug,net,txpool,web3,admin,trace"
    # reth's hex decoding (alloy Bytes) takes data without the 0x prefix, as Nethermind does: eth_sendRawTransaction of
    # an unprefixed tx is accepted. A call object's short storage key is rejected (B256), as geth does.
    strict_hex_prefix = False
    # geth flag -> reth option (value passed through unless a function maps it); None: no option needed (reth's
    # default already behaves as the flag asks)
    FLAGS = {
        "--miner.extradata": ("--builder.extradata", _geth_extra),
        # geth's minimum tip of the transactions its builder includes (default 1 mwei); reth's builder has no minimum
        # tip and its pool's --txpool.minimum-priority-fee is unset by default: every tip is taken already
        "--miner.gasprice": None,
        # geth: 0 = no cap; reth: `max` = no cap (0 is out of its range)
        "--rpc.gascap": ("--rpc.gascap", lambda v: "max" if int(v) == 0 else v),
        # geth's log index off (eth_getLogs scans blocks); reth has no log index, it always scans
        "--history.logs.disable": None,
        # client-neutral EL custodian flag specified by history-expiry-verifiable-custody
        "--history.custodian": "--history.custodian",
    }
    VALUELESS = {"--history.logs.disable", "--history.custodian"}
    map_flags = NethermindRole.map_flags
    # EIP-7825's transaction gas cap: the gas geth runs an eth_simulateV1 call with when the call names none (the
    # remaining block gas, clamped to the cap). reth gives such a call all the remaining block gas within the request's
    # shared --rpc.gascap budget, the part above the cap as EIP-8037 state-gas reservoir, so a call that halts burns it
    # all and every later call of the request fails (-38013 intrinsic gas too low): a default, not the rule under test
    TX_GAS_CAP = 1 << 24

    # Single-call methods and where their overrides sit: positional (call, block, stateOverrides, blockOverrides) or in
    # debug_traceCall's options (call, block, {..., stateOverrides, blockOverrides}). reth's createAccessList takes no
    # block overrides.
    OVERRIDES_AT = {"eth_call": (2, 3), "eth_estimateGas": (2, 3), "eth_createAccessList": (2, None)}

    def request(self, method: str, params: list, node=None) -> list:
        if method == "eth_createAccessList" and params and isinstance(params[0], dict) and node is not None:
            return self._converged_access_list(method, list(params), node)
        if method in self.OVERRIDES_AT or method == "debug_traceCall":
            return self._rebase(method, params, node)
        if method != "eth_simulateV1" or not params or not isinstance(params[0], dict):
            return params
        opts = dict(params[0])
        blocks = []
        for b in opts.get("blockStateCalls") or []:
            if not isinstance(b, dict):
                blocks.append(b)
                continue
            lim = (b.get("blockOverrides") or {}).get("gasLimit")
            cap = min(self.TX_GAS_CAP, int(lim, 16) if isinstance(lim, str) and lim.startswith("0x") else
                      int(lim) if isinstance(lim, int) else self.TX_GAS_CAP)
            calls = [{**c, "gas": hex(cap)} if isinstance(c, dict) and c.get("gas") is None else c
                     for c in b.get("calls") or []]
            blocks.append({**b, "calls": calls} if "calls" in b else b)
        if "blockStateCalls" in opts:
            opts["blockStateCalls"] = blocks
        return [opts, *params[1:]]

    # eth_createAccessList. geth (internal/ethapi AccessList) runs the call, adds what it touched to the list and runs it
    # again WITH that list until the list stops changing, and answers the last run's error: a call that only succeeds
    # once its slots / accounts are warm (an inner frame given too little gas for a cold access) converges with no error.
    # reth runs the call once with the request's list and answers that run's error, so such a call came back
    # "execution reverted" next to the right list (2026-12-10: rv_create_access_list_tight_gas_warming on every reth
    # row). The same fixpoint over reth's own answers: the request again with the list it returned, until the list is
    # unchanged; the answer is that last call's (list, gasUsed, error). Nethermind converges itself.
    MAX_ACCESS_LIST_ROUNDS = 16

    def _converged_access_list(self, method: str, params: list, node) -> "Redirect":
        p = self._rebase(method, params, node)       # a time-override request first goes where it would go anyway
        call = p[0]

        def key(al) -> tuple:
            return tuple(sorted((str(e.get("address") or "").lower(), tuple(sorted(str(k).lower() for k in
                                                                            e.get("storageKeys") or [])))
                                for e in al or [] if isinstance(e, dict)))

        def convert(res):
            prev = key(call.get("accessList"))
            for _ in range(self.MAX_ACCESS_LIST_ROUNDS):
                if not isinstance(res, dict) or not isinstance(res.get("accessList"), list) or key(res["accessList"]) == prev:
                    return res
                prev = key(res["accessList"])
                res = node._call(node.http, method, [{**call, "accessList": res["accessList"]}, *p[1:]], {}, 60)
            return res
        return Redirect(method, p, convert)

    # geth runs eth_call / estimateGas / createAccessList / debug_traceCall under the rules of an overridden block time;
    # reth keeps the base block's rules and only sets the timestamp (rpc-eth-types apply_block_overrides; its
    # eth_simulateV1 does re-derive them). So that reth answers the SAME request, a time override into another fork
    # than the base block B's is rebased: the call runs on the nearest canonical block B' in that fork, with B's header
    # fields as block overrides (number, gas limit, fee recipient, prevRandao, base fee; the case's own overrides win)
    # and, as state overrides, B's values of every account and storage slot the blocks between B' and B change (their
    # EIP-7928 block access lists, from the node's own block records; the case's state overrides win). That is the
    # state and block environment geth's call sees, under the overridden fork's rules.
    def _rebase(self, method: str, params: list, node) -> list:
        params = list(params)
        si = bi = None
        if method == "debug_traceCall":
            opts = params[2] if len(params) > 2 and isinstance(params[2], dict) else {}
            bo, so = opts.get("blockOverrides"), opts.get("stateOverrides")
        else:
            si, bi = self.OVERRIDES_AT[method]
            so = params[si] if len(params) > si else None
            bo = params[3] if len(params) > 3 else None     # (createAccessList: where geth reads them)
        t = bo.get("time") if isinstance(bo, dict) else None
        if t is None or node is None:
            return params
        t = _int(t)
        tag = params[1] if len(params) > 1 else "latest"
        base = _block(node, tag)
        if base is None:
            return params                              # an unknown block: the node's own error answers it

        def fork(ts: int) -> str:
            return [name for name, at in node.forks if at <= ts][-1]
        want = fork(t)
        if fork(_int(base["timestamp"])) == want:
            return params
        if not base.get("hash"):
            raise UnsupportedRequest(f"{method} with a block override time {t} ({want}) on the pending block: reth "
                                     "keeps the pending block's fork rules and a pending block has no state to rebase")
        if bi is None and method != "debug_traceCall":
            raise UnsupportedRequest(f"{method} with a block override: reth's {method} takes no block overrides")
        to = self._block_in_fork(node, base, want, t < _int(base["timestamp"]))
        if to is None and method == "eth_call" and t > _int(base["timestamp"]):
            return self._call_by_simulate(params, base, bo, so)
        if to is None:
            raise UnsupportedRequest(
                f"{method} with a block override time {t} ({want}) on a {fork(_int(base['timestamp']))} block: reth "
                f"keeps the base block's fork rules under a time override and the chain has no {want} block to run "
                "the call on")
        env = {"number": base["number"], "gasLimit": base["gasLimit"], "feeRecipient": base["miner"],
               "prevRandao": base["mixHash"], **({"baseFeePerGas": base["baseFeePerGas"]}
                                                 if base.get("baseFeePerGas") else {})}
        bo = {**env, **bo}
        so = _merge_state(self._state_between(node, to, base), so or {})
        if method == "debug_traceCall":
            params[2] = {**opts, "blockOverrides": bo, "stateOverrides": so}
        else:
            while len(params) <= max(si, bi):
                params.append({})
            params[si], params[bi] = so, bo
        params[1] = to["hash"]
        return params

    def _call_by_simulate(self, params: list, base: dict, bo: dict, so) -> Redirect:
        """An eth_call on block B with a time override into a later fork no block of the chain has reached yet: the
        call as the one call of an eth_simulateV1 block on B (reth's simulate takes the overridden time's rules), with
        B's header fields as overrides and the result / error of that call as eth_call's. The simulated block is
        B + 1 unless the case's overrides name a later number: NUMBER and BLOCKHASH(B) are the one difference to an
        eth_call on B."""
        n = _int(base["number"])
        env = {"gasLimit": base["gasLimit"], "feeRecipient": base["miner"], "prevRandao": base["mixHash"],
               **({"baseFeePerGas": base["baseFeePerGas"]} if base.get("baseFeePerGas") else {})}
        bo = {**env, **{k: v for k, v in bo.items() if k != "number" or _int(v) > n}}
        call = dict(params[0])
        call.setdefault("gas", hex(self.TX_GAS_CAP))
        blk = {"blockOverrides": bo, "calls": [call], **({"stateOverrides": so} if so else {})}

        def convert(res):
            c = res[0]["calls"][0]
            if _int(c["status"]) == 1:
                return c["returnData"]
            err = dict(c.get("error") or {"code": -32000, "message": "execution failed"})
            if c.get("returnData") not in (None, "0x") and "data" not in err:
                err["data"] = c["returnData"]
            raise CallError(err)
        return Redirect("eth_simulateV1", [{"blockStateCalls": [blk], "validation": False}, base["hash"]], convert)

    @staticmethod
    def _block_in_fork(node, base: dict, want: str, earlier: bool) -> dict | None:
        """The canonical block nearest to `base` (before it if `earlier`, else after it) whose time is in fork `want`."""
        num = _int(base["number"])
        head = _int(node._call(node.http, "eth_blockNumber", [], {}, 60))
        rng = range(num - 1, -1, -1) if earlier else range(num + 1, head + 1)
        for k in rng:
            b = _block(node, hex(k))
            ts = _int(b["timestamp"])
            f = [name for name, at in node.forks if at <= ts][-1]
            if f == want:
                return b
        return None

    def _state_between(self, node, frm: dict, to: dict) -> dict:
        """State overrides that turn the state after block `frm` into the state after block `to` (canonical blocks):
        `to`'s balance, nonce, code and storage values of everything the blocks between them change (their block access
        lists). Cached per (frm, to) pair of block hashes."""
        key = (frm["hash"], to["hash"])
        cache = self.__dict__.setdefault("_state_cache", {})
        if key in cache:
            return cache[key]
        lo, hi = sorted((_int(frm["number"]), _int(to["number"])))
        recs = {b["hash"]: b for b in node.blocks}
        changed: dict[str, set] = {}
        for k in range(lo + 1, hi + 1):
            h = _block(node, hex(k))["hash"]
            rec = recs.get(h)
            bal = ((rec or {}).get("payload") or {}).get("blockAccessList")
            if not bal:
                raise UnsupportedRequest(f"no block access list of block {k} ({h}) to rebase a block-override call on")
            for acct in _rlp(bytes.fromhex(bal[2:])):
                # [address, storage changes [[slot, [[index, value]...]]...], storage reads, balance changes,
                #  nonce changes, code changes]: an account only read is unchanged
                if any(acct[i] for i in (1, 3, 4, 5)):
                    changed.setdefault("0x" + acct[0].hex(), set()).update(int.from_bytes(sc[0], "big") for sc in acct[1])
        ref = to["hash"]
        out = {}

        def rpc(m, *p):
            return node._call(node.http, m, [*p], {}, 60)
        for addr, slots in sorted(changed.items()):
            o = {"balance": rpc("eth_getBalance", addr, ref), "nonce": rpc("eth_getTransactionCount", addr, ref),
                 "code": rpc("eth_getCode", addr, ref)}
            if slots:
                o["stateDiff"] = {"0x%064x" % k: rpc("eth_getStorageAt", addr, "0x%064x" % k, ref) for k in sorted(slots)}
            out[addr] = o
        cache[key] = out
        return out

    # State retention. reth runs as an archive node (every historical state is kept), but its standard eth_getProof
    # serves only blocks within --rpc.eth-proof-window of the tip, whose default is 0 (reth rpc-server-types
    # constants.rs DEFAULT_ETH_PROOF_WINDOW; rpc-eth-api helpers/state.rs ensure_within_proof_window): eth_getProof of
    # any block below the head answered "distance to target block exceeds maximum proof window", so the cases that
    # check a result against eth_getProof of an older block or of the parent (multiproof-rpc; execution-witness-rpc,
    # whose reference pre-state is eth_getProof at the witnessed block's parent: 0/28 on every reth row;
    # blake3-state-root, whose proofs are of window and BenchFork2 blocks below the head: 8 cases on every reth row)
    # failed for every reth.
    #   ""        reth's own default for every task that sets no retention (command unchanged)
    #   "recent"  geth's default window: eth_getProof of the 128 most recent blocks. reth keeps history older than that
    #             (it prunes no closer than MINIMUM_UNWIND_SAFE_DISTANCE, 10064 blocks), so eth_getBalance /
    #             eth_getStorageAt of a deeper block still answer where geth's do not; no case requires them to fail
    RETENTION = {"": (), "recent": ("--rpc.eth-proof-window", "128")}

    def command(self, n, flags: list[str]) -> list[str]:
        opts = self.map_flags(flags)
        peers = "--disable-discovery" + (" --max-outbound-peers 5 --max-inbound-peers 5" if n.network
                                                       else " --max-outbound-peers 0 --max-inbound-peers 0")
        init = ("reth init --chain /cfg/genesis.json --datadir /data >/data-init.log 2>&1 || "
                "{ cat /data-init.log; exit 3; }; ")
        if n.init_once:
            init = f"[ -d /data/db ] || {{ {init}}}; "
        # --rpc.txfeecap 0: reth's RPC fee cap (1 ETH) counts the blob fee too, geth's gas * price only (a node setting,
        # not a rule under test). --txpool.gas-limit / --builder.gaslimit: geth's pool and builder take the block gas
        # limit; reth's pool defaults to 30M. Persistence threshold 0: every imported block is written to the
        # database at once (reth keeps up to 50 canonical blocks in memory by default), so restart() and a hard kill
        # keep the chain.
        script = (init +
                  "exec reth node --chain /cfg/genesis.json --datadir /data " + peers + " "
                  "--http --http.addr 0.0.0.0 --http.port 8545 --http.corsdomain '*' "
                  f"--http.api {self.API} --rpc.txfeecap 0 "
                  "--authrpc.addr 0.0.0.0 --authrpc.port 8551 --authrpc.jwtsecret /cfg/jwt.hex "
                  f"--txpool.gas-limit {n.gas_limit} --builder.gaslimit {n.gas_limit} "
                  "--engine.persistence-threshold 0 --engine.memory-block-buffer-target 0 "
                  "--log.stdout.format terminal --log.file.max-files 0 -vvv "
                  + " ".join(shlex.quote(o) for o in [*self.retention_flags(n), *opts]))
        return ["-c", script]


def _int(x) -> int:
    return int(x, 16) if isinstance(x, str) else int(x)


def _block(node, tag) -> dict | None:
    """eth_getBlockByNumber / ByHash of a block parameter (tag, number, hash or {"blockHash" | "blockNumber"}), sent
    straight to the node (no role rewrite)."""
    if isinstance(tag, dict):
        tag = tag.get("blockHash") or tag.get("blockNumber") or "latest"
    if isinstance(tag, int):
        tag = hex(tag)
    by = "eth_getBlockByHash" if isinstance(tag, str) and len(tag) == 66 else "eth_getBlockByNumber"
    return node._call(node.http, by, [tag, False], {}, 60)


def _merge_state(ours: dict, case: dict) -> dict:
    """State overrides `ours` with the case's own on top: the case's fields win; its `state` (whole storage) replaces
    our `stateDiff`, its `stateDiff` is merged over ours slot by slot."""
    out = {a.lower(): dict(o) for a, o in ours.items()}
    for a, o in (case or {}).items():
        m = out.setdefault(a.lower(), {})
        if "state" in o:
            m.pop("stateDiff", None)
        if "stateDiff" in o and "stateDiff" in m:
            o = {**o, "stateDiff": {**m["stateDiff"], **o["stateDiff"]}}
        m.update(o)
    return out


TRACE_METHODS = ("debug_traceTransaction", "debug_traceCall", "debug_traceBlockByNumber", "debug_traceBlockByHash")
ROLES = {"geth": GethRole(), "nethermind": NethermindRole(), "reth": RethRole()}


def role(client: str) -> GethRole:
    try:
        return ROLES[client]
    except KeyError:
        raise ValueError(f"no full-node role for client {client!r} (fullnode/node_role.py: {sorted(ROLES)})") from None
