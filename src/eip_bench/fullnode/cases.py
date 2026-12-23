"""Full-node test cases (tag `fullnode`): block building, txpool admission, JSON-RPC.

Each case starts a fresh candidate node, drives it as the consensus layer and as a user, and states
explicit expectations. On top of those, the driver replays every block the node built with the EIP's
EELS reference (oracle.py) and fails the case if any built block is invalid, or if the node's receipts
(status, cumulativeGasUsed) differ from EELS. The list of cases run per EIP is
<task dir>/fullnode.json; the code of the task's cases is <task dir>/verifiers/fullnode.py, keyed by name.

This module is the shared testkit of those files: the case registry (CASES, @case), helpers, the generic cases
(GENERIC: a task gets one by listing `<id>_<generic name>` in its fullnode.json; resolve()), the opcode case family
tasks register for their spec (opcode_cases), and load_task(), which the driver uses to import one task's file by
path. It registers no case itself.

Fork layout: genesis is Amsterdam, BenchFork activates at FORK_TIME (15000). Pre-fork blocks use
timestamps 12, 24, ...; the first post-fork block is built at exactly FORK_TIME.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Callable

from execution_testing import EOA, Address, Transaction
from node import CHAIN_ID, FORK_TIME, Node, RPCError

GWEI = 10**9
RICH = hex(10**24)


class Fail(Exception):
    pass


class HarnessFail(Exception):
    """Harness / ordering deviation that prevents judging the candidate (driver marks harness_error=True)."""


def expect(cond: bool, msg: str) -> None:
    if not cond:
        raise Fail(msg)


def key(i: int) -> int:
    return 0x1000 + i


def eoa(i: int) -> EOA:
    return EOA(key=key(i))


def funded(*idx: int, balance: str = RICH) -> dict:
    return {str(eoa(i)).lower(): {"balance": balance} for i in idx}


def tx(sender: EOA, nonce: int, **kw) -> Transaction:
    base = dict(ty=2, chain_id=CHAIN_ID, nonce=nonce, max_fee_per_gas=100 * GWEI,
                max_priority_fee_per_gas=GWEI, gas_limit=100_000, to=Address(0xAA))
    base.update(kw)
    return Transaction(sender=sender, **base).with_signature_and_sender()


def raw(t: Transaction) -> str:
    return "0x" + bytes(t.rlp()).hex()


def receipt(n: Node, h: str) -> dict | None:
    return n.rpc("eth_getTransactionReceipt", h)


def included_block(n: Node, h: str) -> int | None:
    r = receipt(n, h)
    return int(r["blockNumber"], 16) if r else None


# --------------------------------------------------------------------------------------------- RPC / encoding helpers
def try_rpc(n: Node, method: str, *params, timeout: float = 60):
    """(result, None) on success, (None, RPCError) on a JSON-RPC error."""
    try:
        return n.rpc(method, *params, timeout=timeout), None
    except RPCError as e:
        return None, e


def ok_rpc(n: Node, method: str, *params):
    """The result; a JSON-RPC error fails the case."""
    try:
        return n.rpc(method, *params)
    except RPCError as e:
        raise Fail(f"{method} failed: {e}")


def err_rpc(n: Node, method: str, *params) -> RPCError:
    """The JSON-RPC error; a success fails the case."""
    try:
        r = n.rpc(method, *params)
    except RPCError as e:
        return e
    raise Fail(f"{method} succeeded ({str(r)[:80]}) but must be an error")


def q(x) -> int:
    """Quantity: 0x-hex string or int -> int."""
    return int(x, 16) if isinstance(x, str) else int(x)


def word(x: int) -> bytes:
    """32-byte big-endian word."""
    return x.to_bytes(32, "big")


def hexb(b: bytes) -> str:
    return "0x" + b.hex()


def send_ok(n: Node, t, what: str = "tx") -> str:
    """Submit a signed tx (Transaction or raw); a rejection fails the case. Returns the tx hash."""
    h, err = n.send_raw(raw(t) if isinstance(t, Transaction) else t)
    expect(h is not None, f"{what} rejected by the pool: {err}")
    return h


def build_with(n: Node, hashes: list[str], exact: bool = True, **kw) -> tuple[dict, dict]:
    """Build one block (Node.build_block, expecting len(hashes) txs) that must hold every tx of `hashes` (exact: and no
    other). Returns (the built block record, eth_getBlockByNumber of it with tx hashes)."""
    b = n.build_block(expect_txs=len(hashes), **kw)
    blk = n.rpc("eth_getBlockByNumber", hex(b["number"]), False)
    got = [h.lower() for h in blk["transactions"]]
    if exact:
        expect(sorted(got) == sorted(h.lower() for h in hashes), f"block {b['number']} txs {got} != sent {hashes}")
    else:
        missing = [h for h in hashes if h.lower() not in got]
        expect(not missing, f"block {b['number']} misses {len(missing)} of {len(hashes)} txs: {missing}")
    return b, blk


def first_post_fork(n: Node) -> dict:
    """Build the first BenchFork block (empty pool assumed or not, whatever is pending)."""
    return n.build_block(timestamp=FORK_TIME)


def call_obj(to: Address, data: bytes = b"", sender: EOA | None = None) -> dict:
    o = {"to": str(to), "data": "0x" + data.hex()}
    if sender is not None:
        o["from"] = str(sender)
    return o


@dataclass
class Case:
    name: str
    eip: str
    body: Callable[[Node], str | None]
    alloc: dict = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    node_kw: dict = field(default_factory=dict)      # extra Node(...) arguments, e.g. fork_time / extra_forks / network
    alloc_fn: Callable[[], dict] | None = None       # lazy alloc (large states): built when the case runs, not at import
    eels: dict = field(default_factory=dict)         # extra EELS oracle inputs (oracle.py: "ext", "probes")


CASES: dict[str, Case] = {}


def case(name: str, eip: str, alloc: dict | None = None, flags: list[str] | None = None, node_kw: dict | None = None,
         alloc_fn: Callable[[], dict] | None = None, eels: dict | None = None):
    def deco(fn):
        CASES[name] = Case(name, eip, fn, alloc or {}, flags or [], node_kw=node_kw or {}, alloc_fn=alloc_fn,
                           eels=eels or {})
        return fn
    return deco


GENERIC: dict[str, Case] = {}       # generic name -> case template (eip "*")


def resolve(name: str) -> Case:
    """The case `name`: registered by the task, else `<id>_<generic name>` -> that generic case for task <id>."""
    if name in CASES:
        return CASES[name]
    eip, _, generic = name.partition("_")
    if generic in GENERIC:
        g = GENERIC[generic]
        return Case(name, eip, g.body, g.alloc, g.flags, g.node_kw, g.alloc_fn, g.eels)
    raise KeyError(f"no full-node case {name!r} (registered by the task or <id>_<generic> of {sorted(GENERIC)})")


# --------------------------------------------------------------------------------------------- generic
def _generic(name: str, alloc: dict):
    def deco(fn):
        GENERIC[name] = Case(name, "*", fn, alloc)
        return fn
    return deco


@_generic("builds_valid_blocks_across_fork", alloc=funded(1, 2))
def _basic_across_fork(n: Node) -> str:
    a, b = eoa(1), eoa(2)
    h0, _ = n.send_raw(raw(tx(a, 0)))
    expect(h0 is not None, "plain transfer rejected pre-fork")
    n.build_block()
    first = first_post_fork(n)
    h1, err = n.send_raw(raw(tx(b, 0)))
    expect(h1 is not None, f"plain transfer rejected post-fork: {err}")
    n.build_block()
    expect(included_block(n, h0) == 1, "pre-fork transfer not included in block 1")
    expect(included_block(n, h1) == 3, "post-fork transfer not included in block 3")
    return f"3 blocks, fork block {first['number']}"


# --------------------------------------------------------------------------------------------- opcodes
PROBE = Address(0x0B0B)
STORE = Address(0x0C0C)
FULL = 2**256 - 1


@dataclass
class OpcodeSpec:
    eip: str
    probe: bytes                         # eth_call / estimateGas target (returns words)
    store: bytes                         # code exercised by txs in built blocks
    inputs: list[bytes]                  # calldata for eth_call
    expected: Callable[[bytes], bytes | None]   # expected return data (None: only success + 32 bytes)
    # built-block case: txs to STORE (default: eoa(1..3) nonce 0 with calldata inputs[-1]) -> their hashes, and an
    # extra check of the block numbers they landed in
    block_txs: Callable[[Node], list] | None = None
    block_check: Callable[[Node, set], None] | None = None


def _op_alloc(spec: OpcodeSpec) -> dict:
    return {**funded(1, 2, 3, 4), str(PROBE).lower(): {"balance": "0x1", "code": "0x" + spec.probe.hex()},
            str(STORE).lower(): {"balance": "0x1", "code": "0x" + spec.store.hex()}}


def _op_call_after(spec: OpcodeSpec):
    def body(n: Node) -> str:
        first_post_fork(n)
        for d in spec.inputs:
            try:
                out = n.rpc("eth_call", call_obj(PROBE, d), "latest")
            except Exception as e:  # noqa: BLE001
                raise Fail(f"eth_call failed after the fork: {e}")
            want = spec.expected(d)
            got = bytes.fromhex(out[2:])
            if want is None:
                expect(len(got) == 32, f"eth_call returned {len(got)} bytes")
            else:
                expect(got == want, f"eth_call({d.hex()}) = {out}, expected 0x{want.hex()}")
        return f"{len(spec.inputs)} calls"
    return body


def _op_call_before(spec: OpcodeSpec):
    def body(n: Node) -> str:
        n.build_block()                    # block 1, pre-fork
        first_post_fork(n)                 # block 2
        try:
            out = n.rpc("eth_call", call_obj(PROBE, spec.inputs[0]), "0x1")
        except Exception as e:  # noqa: BLE001
            return f"pre-fork eth_call errors: {str(e)[:120]}"
        raise Fail(f"eth_call at a pre-fork block succeeded ({out[:20]}...): opcode active before the fork")
    return body


def _op_estimate(spec: OpcodeSpec):
    def body(n: Node) -> str:
        first_post_fork(n)
        sender = eoa(1)
        d = spec.inputs[-1]
        try:
            est = int(n.rpc("eth_estimateGas", call_obj(PROBE, d, sender), "latest"), 16)
        except Exception as e:  # noqa: BLE001
            raise Fail(f"eth_estimateGas failed after the fork: {e}")
        h, err = n.send_raw(raw(tx(sender, 0, to=PROBE, data=d, gas_limit=est)))
        expect(h is not None, f"tx with the estimated gas rejected: {err}")
        n.build_block()
        r = receipt(n, h)
        expect(r is not None, "tx with the estimated gas not included")
        expect(int(r["status"], 16) == 1, f"tx with gas = eth_estimateGas ({est}) failed")
        used = int(r["gasUsed"], 16)
        expect(est <= used * 105 // 100, f"estimate {est} far above gas used {used}")
        return f"estimate {est}, used {used}"
    return body


def _op_block(spec: OpcodeSpec):
    def body(n: Node) -> str:
        first_post_fork(n)
        hs = spec.block_txs(n) if spec.block_txs else \
            [n.send_raw(raw(tx(eoa(i), 0, to=STORE, data=spec.inputs[-1], gas_limit=200_000)))[0] for i in range(1, 4)]
        expect(all(hs), "opcode txs rejected by the pool")
        n.build_block()
        bns = {included_block(n, h) for h in hs}
        expect(None not in bns, "opcode txs not included")
        if spec.block_check:
            spec.block_check(n, bns)
        return f"{len(hs)} txs in block(s) {sorted(bns)}"
    return body


def override(addr: Address, code: bytes) -> dict:
    """eth_call state override: `code` at `addr`."""
    return {str(addr): {"code": hexb(code)}}


def min_gas(n: Node, to: Address, data: bytes = b"", block="latest", so=None, bo=None, *,
            extra: dict | None = None, hi: int = 300_000) -> int:
    """Smallest eth_call gas limit that succeeds (binary search; success is monotone in the limit)."""
    lo = 1

    def works(g: int) -> bool:
        call = {"to": str(to), "data": hexb(data), "gas": hex(g), **(extra or {})}
        try:
            n.rpc("eth_call", call, block, so or {}, *([bo] if bo else []))
            return True
        except RPCError:
            return False
    expect(works(hi), f"call to {to} fails even with {hi} gas")
    while lo < hi:
        mid = (lo + hi) // 2
        if works(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def call_floor(n: Node) -> int:
    """Intrinsic cost of a call with empty data on this chain: minimal gas of a call to STOP code."""
    return min_gas(n, Address(0xC0DE99), so={str(Address(0xC0DE99)): {"code": "0x00"}})


def opcode_cases(specs: dict[str, OpcodeSpec]) -> None:
    """Register the four generic opcode cases for each {eip: spec}; called by <task dir>/verifiers/fullnode.py."""
    for _e, _s in specs.items():
        case(f"{_e}_eth_call_after_fork", _e, alloc=_op_alloc(_s))(_op_call_after(_s))
        case(f"{_e}_eth_call_before_fork_undefined", _e, alloc=_op_alloc(_s))(_op_call_before(_s))
        case(f"{_e}_estimate_gas_after_fork", _e, alloc=_op_alloc(_s))(_op_estimate(_s))
        case(f"{_e}_opcode_txs_in_built_block", _e, alloc=_op_alloc(_s))(_op_block(_s))


# --------------------------------------------------------------------------------------------- task loader
def load_task(path: str | Path) -> ModuleType:
    """Import one task's cases (<task dir>/verifiers/fullnode.py, or the task dir) by file path, which registers
    them in CASES. The module gets a name unique to the task (verifier_<task dir>, `-` -> `_`); it imports the
    testkit (cases, node, headctl, ...) as top-level modules, so this directory must be on sys.path."""
    p = Path(path).resolve()
    if p.is_dir():
        p = p / "verifiers" / "fullnode.py"
    name = "verifier_" + re.sub(r"\W", "_", p.parent.parent.name)
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, p)
    if spec is None or spec.loader is None:
        raise ImportError(f"no task cases at {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod        # before exec: @dataclass resolves annotations through sys.modules[cls.__module__]
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod
