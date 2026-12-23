"""Blob-transaction helpers shared by task scenarios.

Covers cell-proof network blob tx construction (`_network_blob_tx`), versioned-hash derivation
(`versioned_hash_of_commitment`), sorted EEST blob pools (`make_blobs`), tx submission (`send_blob`),
patience-aware receipt waiting (`wait_included`), and block blob-hash extraction (`block_blob_hashes`).
"""
from __future__ import annotations

import hashlib
import time

from .cluster import RPCError
from .scenarios import Fail, addr


def _network_blob_tx(sender_index: int, nonce: int, blobs, tip_gwei: int = 1) -> str:
    from execution_testing import EOA, Address, Transaction
    from execution_testing.test_types.transaction_types import NetworkWrappedTransaction

    from .cluster import ACCOUNT_KEYS
    from .config import CHAIN_ID
    from .scenarios import GWEI

    tx = Transaction(sender=EOA(key=ACCOUNT_KEYS[sender_index]), ty=3, chain_id=CHAIN_ID, nonce=nonce, to=Address(addr(7)), value=1,
                     gas_limit=100_000, max_fee_per_gas=100 * GWEI, max_priority_fee_per_gas=tip_gwei * GWEI,
                     max_fee_per_blob_gas=10_000 * GWEI, blob_versioned_hashes=[b.versioned_hash for b in blobs]).with_signature_and_sender()
    return "0x" + bytes(NetworkWrappedTransaction(tx=tx, blob_objects=list(blobs), wrapper_version=1).rlp()).hex()


def versioned_hash_of_commitment(commitment: bytes | str) -> bytes:
    """EIP-4844 versioned hash `0x01 || sha256(commitment)[1:]`."""
    c = bytes.fromhex(commitment[2:] if commitment.startswith("0x") else commitment) if isinstance(commitment, str) else commitment
    return b"\x01" + hashlib.sha256(c).digest()[1:]


def make_blobs(seeds, *, sort: bool = True) -> list:
    """Build EEST Osaka `Blob` objects for `seeds`, optionally sorted by versioned hash."""
    from execution_testing import Blob
    from execution_testing.forks import Osaka
    out = [Blob.from_fork(Osaka, seed=s) for s in seeds]
    return sorted(out, key=lambda b: bytes(b.versioned_hash)) if sort else out


def send_blob(d, sender: int, nonce: int, blobs, tip_gwei: int = 1) -> str:
    """Submit a network-wrapped blob tx of `sender`; raises `Fail` on JSON-RPC rejection."""
    try:
        return d.send_tx(_network_blob_tx(sender, nonce, blobs, tip_gwei))
    except RPCError as e:
        raise Fail(f"EL rejected a blob transaction of account {sender} (nonce {nonce}): {e}") from None


def wait_included(d, hashes: list[str], slots: int) -> dict[str, int | None]:
    """Wait up to `slots` slots (via `d.patience`) for receipts; returns `{tx_hash: block_number | None}`."""
    p = d.patience(slots * d.sched.seconds_per_slot)
    got: dict[str, int | None] = {h: None for h in hashes}
    while True:
        for h in hashes:
            if got[h] is None:
                r = d.el_rpc("eth_getTransactionReceipt", h)
                if r:
                    got[h] = int(r["blockNumber"], 16)
        if all(v is not None for v in got.values()) or p.over():
            return got
        d._check_alive()
        time.sleep(1)


def block_blob_hashes(d, number: int) -> list[bytes]:
    """Blob versioned hashes of EL block `number`, concatenated in transaction order."""
    b = d.el_rpc("eth_getBlockByNumber", hex(number), True)
    out: list[bytes] = []
    for t in (b or {}).get("transactions") or []:
        out += [bytes.fromhex(h[2:]) for h in t.get("blobVersionedHashes") or []]
    return out
