"""Head control for full-node cases that build forks, rewinds and siblings on one node (we are the CL).

`Node.build_block` always builds on the head and then sets finalized = previous head; geth silently skips a
forkchoiceUpdated to a canonical ancestor below the finalized block, so cases using this module never call it
and keep safe = finalized = genesis (`Head` below).

geth 46e1eeb30 eth/catalyst/api.go facts this relies on:
- FCU to a non-canonical known block: SetCanonical (reorg).
- FCU to a canonical ancestor above finalized: SetCanonical (rewind).
- FCU with payload attributes on a block makes it the head (rewinding / reorging if needed) and then builds on
  it; identical attributes return the cached payload id, so every request salts prevRandao.

Every block imported is recorded in the node's `blocks` (Node.record), so the driver replays the whole block tree
with the EELS reference, canonical or not, and compares receipts of the blocks canonical at the end of the case.

Settle helpers: pool resets after a head change are asynchronous and Engine API building does not wait for
them. Positive expectations are polled (`wait_status`, `wait_lane_nonce`, `wait_pool_empty`); a negative
expectation is checked only after a positive control that the same reset produces has been observed
(`control_then`).
"""
from __future__ import annotations

import hashlib
import time
import urllib.error
from typing import Callable

import ethereum_rlp as eth_rlp
from blake3_trie import keccak256
from cases import Fail, expect
from execution_testing import Transaction
from node import BuildError, Node, RPCError


class Head:
    """Engine-API head control over a started Node (safe = finalized = genesis). Keeps node.head / head_ts / blocks
    coherent."""

    def __init__(self, n: Node):
        self.n = n
        n.finalize = False                       # head control: safe = finalized = genesis (Node.fcs)
        g = n.rpc("eth_getBlockByNumber", "0x0", False)
        self.genesis = g["hash"]
        self.ts = {self.genesis: int(g["timestamp"], 16)}
        self.num = {self.genesis: 0}
        self._salt = 0

    # ------------------------------------------------------------------ primitives
    def _note_head(self, h: str) -> None:
        self.n.head = h
        self.n.head_ts = self.ts[h] if h in self.ts else int(self.n.rpc("eth_getBlockByHash", h, False)["timestamp"], 16)

    def _randao(self, i: int) -> str:
        self._salt += 1
        return "0x" + hashlib.sha256(f"randao-hc{self._salt}".encode()).hexdigest()

    def build_payload(self, parent: str | None = None, ts: int | None = None, expect_txs: int = 0,
                      fee_recipient: str | None = None) -> dict:
        """FCU(parent, attrs) -> getPayload (Node.get_payload). Does NOT import. NOTE: geth makes `parent` the head
        first (see module doc), so this rewinds / reorgs to `parent` if it is not the head. Waits until the payload
        has `expect_txs` transactions (rebuilding with longer settle times); if the count stays the same over two
        attempts >= 1.5 s, or the last attempt is reached, the payload is returned as is (the case checks
        contents). Returns {"payload", "beacon_root", "requests", "block_value", "timestamp", "parent"}."""
        parent = parent or self.n.head
        if parent not in self.ts:
            self.ts[parent] = int(self.n.rpc("eth_getBlockByHash", parent, False)["timestamp"], 16)
        ts = ts if ts is not None else self.ts[parent] + 12
        env, beacon_root = self.n.get_payload(
            self.n.fcs(parent), ts, expect_txs, list(self.n.BUILD_WAITS) if expect_txs > 0 else [0.3], self._randao,
            fee_recipient=fee_recipient, what=f"fcu with attributes on {parent[:12]}")
        self._note_head(parent)
        return {"payload": env["executionPayload"], "beacon_root": beacon_root,
                "requests": env.get("executionRequests") or [], "block_value": env.get("blockValue"),
                "timestamp": ts, "parent": parent}

    def import_payload(self, b: dict) -> dict:
        """engine_newPayload only (the head does not move). Records the block (Node.record); returns the record."""
        p = b["payload"]
        try:
            st = self.n.engine("engine_newPayloadV5", p, [], b["beacon_root"], b["requests"])
        except RPCError as e:
            raise BuildError(f"newPayload of own payload: {e}", payload=p)
        if st["status"] != "VALID":
            raise BuildError(f"own payload not VALID: {st}", payload=p)
        rec = self.n.record(p, b["timestamp"], b["beacon_root"], b["requests"], b.get("block_value"))
        self.ts[rec["hash"]], self.num[rec["hash"]] = b["timestamp"], rec["number"]
        return rec

    def set_head(self, h: str) -> None:
        """FCU without attributes (safe = finalized = genesis): forward, rewind or reorg to `h`."""
        try:
            st = self.n.forkchoice(h)
        except RPCError as e:
            raise BuildError(f"fcu to {h[:12]}: {e}")
        if st != "VALID":
            raise BuildError(f"fcu to {h[:12]}: {st}")
        got = self.n.rpc("eth_getBlockByNumber", "latest", False)["hash"]
        if got != h:
            raise BuildError(f"fcu to {h[:12]} returned VALID but latest is {got[:12]}")

    def build(self, expect_txs: int, parent: str | None = None, ts: int | None = None, head: bool = True,
              fee_recipient: str | None = None) -> dict:
        """build_payload + import (+ set_head unless head=False). Every L4 build states expect_txs."""
        rec = self.import_payload(self.build_payload(parent, ts, expect_txs, fee_recipient))
        if head:
            self.set_head(rec["hash"])
        return rec

    # ------------------------------------------------------------------ queries
    def tx_hashes(self, rec: dict) -> list[str]:
        blk = self.n.rpc("eth_getBlockByHash", rec["hash"], False)
        return [h.lower() for h in blk["transactions"]]


# ---------------------------------------------------------------------- settle helpers
def rpc_idx(n: Node, method: str, *params, timeout: float = 15.0):
    """n.rpc, retrying geth's "transaction indexing is in progress" (answered for an unknown hash while the tx
    indexer catches up with a new head)."""
    deadline = time.time() + timeout
    while True:
        try:
            return n.rpc(method, *params)
        except RPCError as e:
            if "indexing" not in e.msg or time.time() > deadline:
                raise
            time.sleep(0.2)


def status(n: Node, h: str) -> tuple[str, str | None]:
    """('absent'|'pending'|'mined', blockHash). Uses eth_getTransactionByHash (chain first, then pool).
    geth's "indexing in progress" error means: not in the canonical index, not in the pool, indexer not done (it
    never reports done while the head is genesis). Retried for 3 s, then taken as absent."""
    try:
        t = rpc_idx(n, "eth_getTransactionByHash", h, timeout=3.0)
    except RPCError as e:
        if "indexing" not in e.msg:
            raise
        t = None
    if t is None:
        return "absent", None
    bh = t.get("blockHash")
    if bh in (None, "0x" + "00" * 32):
        return "pending", None
    return "mined", bh.lower()


def _poll(fn: Callable[[], bool], timeout: float, every: float = 0.2) -> bool:
    deadline = time.time() + timeout
    while True:
        try:
            if fn():
                return True
        except (RPCError, OSError, urllib.error.URLError, KeyError, ValueError, TypeError):
            pass
        if time.time() > deadline:
            return False
        time.sleep(every)


def wait_status(n: Node, h: str, want: str, block: str | None = None, timeout: float = 10.0) -> bool:
    """Poll until tx `h` has status `want` (and, for 'mined', is in block hash `block` if given)."""
    def ok() -> bool:
        s, bh = status(n, h)
        return s == want and (block is None or want != "mined" or bh == block.lower())
    return _poll(ok, timeout)


def lane_nonce(n: Node, sender: str, lane: int, block: str = "latest") -> int:
    return int(n.rpc("eth_getLaneNonce", sender, hex(lane), block), 16)


def wait_lane_nonce(n: Node, sender: str, lane: int, want: int, block: str = "pending", timeout: float = 10.0) -> bool:
    return _poll(lambda: lane_nonce(n, sender, lane, block) == want, timeout)


def wait_pool_empty(n: Node, timeout: float = 10.0) -> bool:
    def ok() -> bool:
        st = n.rpc("txpool_status")
        return int(st["pending"], 16) == 0 and int(st["queued"], 16) == 0
    return _poll(ok, timeout)


def control_then(positive: Callable[[], bool], what: str, timeout: float = 10.0) -> None:
    """Positive control: wait until `positive()` holds (a change the same pool reset produces). Raises
    AssertionError-like Fail via the caller's message if it never does. Negative checks follow the call."""
    if not _poll(positive, timeout):
        raise Fail(f"positive control did not settle within {timeout:.0f}s: {what}")


# ---------------------------------------------------------------------- new typed transactions, case runner
def int_bytes(x: int) -> bytes:
    """Minimal big-endian bytes of an RLP integer (b"" for 0)."""
    return x.to_bytes((x.bit_length() + 7) // 8, "big") if x else b""


def hex_bytes(h: str) -> bytes:
    return bytes.fromhex(h[2:] if h.startswith("0x") else h)


class TypedTx:
    """Skeleton of a new EIP-2718 tx type signed by the harness: TX_TYPE || rlp(fields() + [y_parity, r, s]), signed
    over keccak(TX_TYPE || rlp(fields())). A @dataclass subclass defines the fields (ending with access_list, chain_id,
    y_parity, r, s), fields(), and calls sign() in __post_init__."""
    TX_TYPE: int

    def sign(self) -> None:
        self.y_parity, self.r, self.s = Transaction.sign_hash(self.sender.key, self.signing_hash())

    def _al(self) -> list:
        return [[hex_bytes(a), [k.to_bytes(32, "big") for k in ks]] for a, ks in self.access_list]

    def fields(self) -> list:
        raise NotImplementedError

    def signing_hash(self) -> bytes:
        return keccak256(bytes([self.TX_TYPE]) + eth_rlp.encode(self.fields()))

    def rlp(self) -> bytes:
        return bytes([self.TX_TYPE]) + eth_rlp.encode(
            self.fields() + [int_bytes(self.y_parity), int_bytes(self.r), int_bytes(self.s)])

    @property
    def hash(self) -> str:
        return "0x" + keccak256(self.rlp()).hex()

    @property
    def raw(self) -> str:
        return "0x" + self.rlp().hex()


def raw_of(t) -> str:
    return t.raw if isinstance(t, TypedTx) else "0x" + bytes(t.rlp()).hex()


def hash_of(t) -> str:
    return (t.hash if isinstance(t, TypedTx) else str(t.hash)).lower()


class HeadRun:
    """One head-controlled case: Head + sends (EEST or TypedTx) + exact-content builds."""

    def __init__(self, n: Node):
        self.n, self.h = n, Head(n)

    def send(self, t, what: str = "tx", retry: float = 0.0) -> str:
        """A must-accept send (retried for `retry` s, e.g. while the pool moves to a new head)."""
        deadline = time.time() + retry
        while True:
            h, err = self.n.send_raw(raw_of(t))
            if h is not None or time.time() > deadline:
                break
            time.sleep(0.3)
        expect(h is not None, f"{what} rejected by eth_sendRawTransaction: {err}")
        expect(h.lower() == hash_of(t), f"{what}: returned hash {h} != {hash_of(t)}")
        return h.lower()

    def reject(self, t, what: str) -> str:
        h, err = self.n.send_raw(raw_of(t))
        expect(h is None and err, f"{what}: accepted by eth_sendRawTransaction (hash {h}), expected an error")
        expect(status(self.n, hash_of(t))[0] == "absent", f"{what}: rejected tx is retrievable by hash")
        return err or ""

    def check_txs(self, rec: dict, hashes: list[str], what: str) -> dict:
        got = self.h.tx_hashes(rec)
        want = {x.lower() for x in hashes}
        missing, extra = [x for x in want if x not in got], [x for x in got if x not in want]
        expect(not missing and not extra,
               f"{what} (block {rec['number']}): missing {len(missing)} {missing}, unexpected {len(extra)} {extra}")
        return rec

    def build(self, hashes: list[str], parent: str | None = None, head: bool = True, ts: int | None = None,
              what: str = "block") -> dict:
        """Build (on `parent`, default the head), import and (unless head=False) set as head one block that must
        contain exactly `hashes` (any order)."""
        return self.check_txs(self.h.build(len(hashes), parent=parent, head=head, ts=ts), hashes, what)

    def expect_status(self, h: str, want: str, block: str | None = None, what: str = "", timeout: float = 10.0) -> None:
        if not wait_status(self.n, h, want, block, timeout):
            raise Fail(f"{what or h}: status {status(self.n, h)}, expected {want}{' in ' + block[:12] if block else ''}")

    def receipt(self, h: str) -> dict:
        r = rpc_idx(self.n, "eth_getTransactionReceipt", h)
        expect(r is not None, f"no receipt for {h}")
        return r
