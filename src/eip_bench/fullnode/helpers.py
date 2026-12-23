"""Shared helpers for full-node EL verifiers (tasks/eip/el/**/verifiers/fullnode.py).

Importable both as top-level `helpers` inside the specs venv (where `src/eip_bench/fullnode` is on sys.path) and as
`eip_bench.fullnode.helpers` in unit tests (no top-level `execution_testing` or `ethereum_rlp` dependency).
"""
from __future__ import annotations

import contextlib
import subprocess
import time
from typing import Callable

if __package__:
    from .blake3_trie import keccak256, rlp_decode, rlp_encode
    from .node import FORK_TIME, DockerError, Node, RPCError
else:
    from blake3_trie import keccak256, rlp_decode, rlp_encode
    from node import FORK_TIME, DockerError, Node, RPCError

PRE_TS = FORK_TIME - 1          # block-override time just before the fork
POST_TS = FORK_TIME             # block-override time at the fork

# Minimal gas-burner bytecode: loops calldataload(0) times (~40 gas/loop).
BURNER_CODE = "5f355b8015600f57600190036002565b00"


def try_rpc(n: Node, method: str, *params, timeout: float = 120):
    """(result, None) on success, (None, RPCError) on a JSON-RPC error."""
    try:
        return n.rpc(method, *params, timeout=timeout), None
    except RPCError as e:
        return None, e


def alive(n: Node, timeout: float = 120) -> bool:
    r, e = try_rpc(n, "eth_blockNumber", timeout=timeout)
    return e is None and isinstance(r, str) and r.startswith("0x")


def rpc_failed(e: RPCError | None) -> bool:
    """The request failed: any JSON-RPC error answer, whatever its code or message."""
    return isinstance(e, RPCError)


def _fail(msg: str) -> None:
    try:
        from cases import Fail
    except ImportError:
        raise AssertionError(msg) from None
    raise Fail(msg)


def _expect(cond: bool, msg: str) -> None:
    if not cond:
        _fail(msg)


def _q(x) -> int:
    return int(x, 16) if isinstance(x, str) else int(x)


def _hb(x: str) -> bytes:
    return bytes.fromhex(x[2:] if x.startswith("0x") else x)


def log_bloom(logs: list[dict], *, include_topics: bool = True) -> str:
    """256-byte logs bloom (0x-hex) of a list of RPC log dicts (`include_topics=False`: address-only bloom)."""
    b = bytearray(256)
    for lg in logs:
        items = [lg["address"], *lg["topics"]] if include_topics else [lg["address"]]
        for item in items:
            h = keccak256(_hb(item))
            for i in (0, 2, 4):
                bit = ((h[i] << 8) | h[i + 1]) & 2047
                b[255 - bit // 8] |= 1 << (bit % 8)
    return "0x" + b.hex()


def craft_header_variant(
    n: Node,
    rec: dict,
    mutate_header: Callable[[list], None],
    *,
    payload_updates: dict | None = None,
    from_block: bool = True,
) -> dict:
    """Build a sibling payload record of `rec` by mutating its RLP header and recomputing `blockHash`.

    Uses `debug_getRawBlock` by default (served by every client by hash even for non-canonical blocks);
    pass `from_block=False` to read `debug_getRawHeader` instead.
    """
    p = rec["payload"]
    bh = p["blockHash"]
    raw_hex = n.rpc("debug_getRawBlock" if from_block else "debug_getRawHeader", bh)
    decoded = rlp_decode(_hb(raw_hex))
    hdr = list(decoded[0]) if from_block else list(decoded)
    _expect(
        keccak256(rlp_encode(hdr)).hex() == bh.lower().removeprefix("0x"),
        "craft_header_variant: header re-encoding differs from blockHash",
    )
    mutate_header(hdr)
    new_hash = "0x" + keccak256(rlp_encode(hdr)).hex()
    p2 = dict(p, **(payload_updates or {}), blockHash=new_hash)
    return dict(rec, payload=p2)


@contextlib.contextmanager
def peer_node(
    n: Node,
    *,
    network: str | None = None,
    extra_flags: list[str] | None = None,
    finalize: bool = False,
):
    """Start a second Node sharing `n`'s image, alloc, fork_time, client and state_retention; always stop it."""
    m = Node(
        n.image,
        n.alloc,
        fork_time=n.fork_time,
        extra_flags=list(n.extra_flags if extra_flags is None else extra_flags),
        extra_forks=getattr(n, "extra_forks", ()),
        network=n.network if network is None else network,
        client=n.client,
        state_retention=n.state_retention,
        finalize=finalize,
    )
    try:
        m.start()
    except Exception as e:  # noqa: BLE001
        raise DockerError(f"second node did not start: {e}") from e
    try:
        yield m
    finally:
        m.stop()


def import_on_peer(
    n: Node,
    blocks: list[dict] | None = None,
    *,
    check: Callable[[Node], None] | None = None,
    check_after_restart: Callable[[Node], None] | None = None,
    extra_flags: list[str] | None = None,
    finalize: bool = False,
    verify_all: bool = True,
) -> None:
    """Start a peer node, batch-import `blocks` (default `n.blocks`) via newPayload + one forkchoiceUpdated,
    optionally verify matching hashes/stateRoots for every imported block, and run post-import / post-restart checks."""
    recs = list(n.blocks if blocks is None else blocks)
    _expect(bool(recs), "import_on_peer: no blocks to import")
    with peer_node(n, extra_flags=extra_flags, finalize=finalize) as n2:
        for blk in recs:
            st = n2.new_payload(blk, record=False)
            _expect(st == "VALID", f"newPayload of block #{blk['number']} on node 2: {st}")
        head_hash = recs[-1]["hash"]
        _expect(n2.forkchoice(head_hash) == "VALID", "forkchoiceUpdated on node 2 not VALID")
        if verify_all:
            for blk in recs:
                num = blk["number"]
                x = n.rpc("eth_getBlockByNumber", hex(num), False)
                y = n2.rpc("eth_getBlockByNumber", hex(num), False)
                _expect(
                    y is not None and x["hash"] == y["hash"] and x["stateRoot"] == y["stateRoot"],
                    f"block #{num} differs on node 2",
                )
        if check is not None:
            check(n2)
        if check_after_restart is not None:
            n2.restart()
            check_after_restart(n2)


@contextlib.contextmanager
def synced_peer(
    n: Node,
    head_hash: str | None = None,
    *,
    peer_timeout: float = 60.0,
    sync_timeout: float = 300.0,
    push_tip: Callable[[Node, dict], None] | None = None,
    fcu_fn: Callable[[Node, str], None] | None = None,
):
    """Start a second Node on `n.network`, peer it with `n` over devp2p, send only the head via engine_newPayload /
    forkchoiceUpdated so it full-syncs the chain from `n`, yield it once at `head_hash`, and always stop it."""
    hh = (head_hash or n.head).lower()
    rec = next(b for b in n.blocks if b["hash"].lower() == hh)
    with peer_node(n, network=n.network, finalize=False) as m:
        ip = subprocess.run(
            ["docker", "inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{n.network}").IPAddress}}}}', n.name],
            capture_output=True,
            text=True,
        ).stdout.strip()
        enode = n.rpc("admin_nodeInfo")["enode"].split("?")[0]
        enode = enode[: enode.index("@") + 1] + ip + enode[enode.rindex(":") :]
        m.rpc("admin_addPeer", enode)
        deadline = time.time() + peer_timeout
        while _q(m.rpc("net_peerCount")) < 1:
            if time.time() > deadline:
                raise DockerError(f"second node did not peer with the first ({enode})")
            time.sleep(1)
        if push_tip is not None:
            push_tip(m, rec)
        else:
            m.new_payload(rec, record=False)
        deadline = time.time() + sync_timeout
        while True:
            try:
                if fcu_fn is not None:
                    fcu_fn(m, rec["hash"])
                else:
                    m.forkchoice(rec["hash"])
            except Exception:  # noqa: BLE001 (SYNCING / transient RPC error while downloading)
                pass
            if m.rpc("eth_getBlockByNumber", "latest", False)["hash"].lower() == hh:
                break
            _expect(
                time.time() < deadline,
                f"second node did not sync to block #{_q(rec['number'])} within {sync_timeout:.0f} s "
                f"(at #{_q(m.rpc('eth_blockNumber'))})",
            )
            time.sleep(2)
        yield m


def send_retry(
    n: Node,
    t,
    what: str = "tx",
    *,
    retry: float = 6.0,
    allow_known: bool = False,
    check_hash: bool = False,
) -> str:
    """Submit a transaction and retry for `retry` seconds while the txpool catches up with a new head.

    Accepts a raw 0x-hex string, an object with `.raw` (TypedTx / P256Tx), or an EEST Transaction (`.rlp()`).
    """
    if isinstance(t, str):
        raw_hex = t
    elif hasattr(t, "raw") and isinstance(t.raw, str):
        raw_hex = t.raw
    else:
        raw_hex = "0x" + bytes(t.rlp()).hex()
    deadline = time.time() + retry
    while True:
        h, err = n.send_raw(raw_hex)
        if h is None and allow_known and "known" in str(err):
            h = str(t.hash)
        if h is not None or time.time() > deadline:
            break
        time.sleep(0.3)
    _expect(h is not None, f"{what} rejected by eth_sendRawTransaction: {err}")
    if check_hash and hasattr(t, "hash"):
        _expect(h.lower() == str(t.hash).lower(), f"{what}: returned hash {h} != keccak(raw) {t.hash}")
    return h.lower()


def plain_transfer_gas(
    n: Node,
    sender_idx: int = 2,
    to_idx: int = 1,
    *,
    data: bytes = b"",
    gas_limit: int = 100_000,
    post_fork: bool = True,
) -> int:
    """Build block 1 (pre-fork) with one plain EIP-1559 transfer and optionally advance to BenchFork.
    Returns the transfer's receipt gasUsed (the chain's intrinsic / floor gas for that shape)."""
    from cases import eoa, first_post_fork, raw, receipt, tx

    h, err = n.send_raw(raw(tx(eoa(sender_idx), 0, to=eoa(to_idx), data=data, gas_limit=gas_limit)))
    _expect(h is not None, f"plain transfer rejected: {err}")
    n.build_block()
    used = _q(receipt(n, h)["gasUsed"])
    if post_fork:
        first_post_fork(n)
    return used


def delegation_runs_no_code(
    n: Node,
    delegated_addr,
    plain_addr,
    calldata: bytes,
    *,
    direct_check: Callable[[Node], None] | None = None,
) -> str:
    """Verify EIP-7702 delegation to an active precompile holding pre-fork code: before the fork a call runs the code
    (returning 0xBEEF in the first word); from the fork it executes empty code (eth_call, debug_traceCall,
    eth_estimateGas, mined tx with slot 1 untouched) and a peer node imports the chain cleanly."""
    from cases import call_obj, eoa, first_post_fork, included_block, ok_rpc, receipt, send_ok, tx

    n.build_block()
    pre = n.rpc("eth_call", call_obj(delegated_addr, calldata), "latest")
    _expect(
        isinstance(pre, str) and len(pre) == 130 and int(pre[2:66], 16) == 0xBEEF,
        f"scenario: before the fork the delegated call returned {pre!r}, expected the code's two words",
    )
    first_post_fork(n)
    n.build_block()
    if direct_check is not None:
        direct_check(n)
    out = ok_rpc(n, "eth_call", call_obj(delegated_addr, calldata), "latest")
    _expect(
        out in ("0x", ""),
        f"eth_call of the delegated account after the fork returned {out!r}, expected no output "
        "(a delegation to a precompile executes empty code)",
    )
    tc = ok_rpc(n, "debug_traceCall", call_obj(delegated_addr, calldata, eoa(1)), "latest", {"tracer": "callTracer"})
    _expect(
        (tc.get("output") or "0x") == "0x" and not tc.get("calls") and not tc.get("error"),
        f"debug_traceCall of the delegated account: output {tc.get('output')!r}, calls {tc.get('calls')!r}",
    )
    e_del = _q(ok_rpc(n, "eth_estimateGas", call_obj(delegated_addr, calldata, eoa(1)), "latest"))
    e_plain = _q(ok_rpc(n, "eth_estimateGas", call_obj(plain_addr, calldata, eoa(1)), "latest"))
    _expect(
        e_plain <= e_del <= e_plain + 2600,
        f"eth_estimateGas to the delegated account {e_del}, a call to an "
        f"account without code {e_plain}: the delegated call must execute no code (at most a delegation access more)",
    )
    h = send_ok(n, tx(eoa(1), 0, to=delegated_addr, data=calldata, gas_limit=200_000))
    b = n.build_block(expect_txs=1)
    r = receipt(n, h)
    _expect(
        included_block(n, h) == b["number"] and _q(r["status"]) == 1,
        f"delegated-account tx in the node's block: status {r['status']}",
    )
    slot = _q(n.rpc("eth_getStorageAt", str(delegated_addr), "0x1", "latest"))
    _expect(slot == 0, f"the delegated account's slot 1 is {slot:#x}: the code at the address ran")
    import_on_peer(n)
    return f"estimate {e_del} (account without code {e_plain})"


def simulate_across_fork(
    n: Node,
    pre_calls: list[dict],
    post_calls: list[dict] | None = None,
    *,
    base_block: str = "0x1",
    pre_ts: int = PRE_TS,
    post_ts: int = POST_TS,
    validation: bool = False,
    trace_transfers: bool = False,
    pre_state_overrides: dict | None = None,
    post_state_overrides: dict | None = None,
) -> list[dict]:
    """Run a 2-block `eth_simulateV1` straddling BenchFork (`pre_ts` then `post_ts`) from `base_block`."""
    b_pre: dict = {"blockOverrides": {"time": hex(pre_ts)}, "calls": pre_calls}
    b_post: dict = {"blockOverrides": {"time": hex(post_ts)}, "calls": pre_calls if post_calls is None else post_calls}
    if pre_state_overrides:
        b_pre["stateOverrides"] = pre_state_overrides
    if post_state_overrides:
        b_post["stateOverrides"] = post_state_overrides
    payload: dict = {"blockStateCalls": [b_pre, b_post]}
    if validation:
        payload["validation"] = True
    if trace_transfers:
        payload["traceTransfers"] = True
    sim, e = try_rpc(n, "eth_simulateV1", payload, base_block)
    _expect(e is None and isinstance(sim, list) and len(sim) == 2, f"eth_simulateV1 failed: {e or sim}")
    return sim


def trace_op_step(
    n: Node,
    tx_or_call: str | dict,
    op: str,
    *,
    block: str = "latest",
    block_overrides: dict | None = None,
    state_overrides: dict | None = None,
    disable_stack: bool = True,
    disable_storage: bool = True,
    enable_memory: bool = False,
) -> tuple[list[dict], dict]:
    """Run `debug_traceTransaction` (if `tx_or_call` is a tx hash) or `debug_traceCall` (if dict) and return
    `(matching_structLogs_for_op, full_trace)`."""
    cfg: dict = {"disableStack": disable_stack, "disableStorage": disable_storage}
    if isinstance(tx_or_call, str):
        cfg["enableMemory"] = enable_memory
        t, e = try_rpc(n, "debug_traceTransaction", tx_or_call, cfg)
        what = f"debug_traceTransaction({tx_or_call[:14]}..)"
    else:
        if block_overrides:
            cfg["blockOverrides"] = block_overrides
        if state_overrides:
            cfg["stateOverrides"] = state_overrides
        t, e = try_rpc(n, "debug_traceCall", tx_or_call, block, cfg)
        what = f"debug_traceCall({block})"
    _expect(e is None and isinstance(t, dict), f"{what} failed: {e}")
    ops = [s for s in t.get("structLogs") or [] if s.get("op") == op]
    return ops, t


def assert_call_tracer_matches_receipt(
    n: Node,
    tx_hash: str,
    rec: dict | None = None,
    *,
    label: str = "",
    with_log: bool = False,
) -> dict:
    """Assert `debug_traceTransaction(..., callTracer)` succeeds and agrees with `receipt.gasUsed`."""
    r = rec if rec is not None else n.rpc("eth_getTransactionReceipt", tx_hash)
    cfg: dict = {"tracer": "callTracer"}
    if with_log:
        cfg["tracerConfig"] = {"withLog": True}
    ct, e = try_rpc(n, "debug_traceTransaction", tx_hash, cfg)
    prefix = f"{label}: " if label else ""
    _expect(e is None and isinstance(ct, dict), f"{prefix}callTracer failed: {e}")
    _expect(
        _q(ct["gasUsed"]) == _q(r["gasUsed"]),
        f"{prefix}callTracer gasUsed {_q(ct['gasUsed'])} != receipt {_q(r['gasUsed'])}",
    )
    return ct
