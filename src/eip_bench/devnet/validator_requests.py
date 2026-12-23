"""Validator and EL-request helpers shared by task scenarios (moved from L2's scenarios).

EIP-7002 / EIP-7251 request encodings and their keys (sha256(type || request data), the EIP-7685 request data), validator
readers, the owned-validator setup `_setup` (BLS-to-execution changes give validators 0..7 the addresses of test accounts
0..7, then validators 4..6 (COMPOUNDING) send self-consolidations to switch to 0x02; l2 registers it as its scenario
`l2_validators_get_execution_credentials`, c19 runs it inside its own), and block / receipt / epoch waits.
"""
from __future__ import annotations

import hashlib
import time

from . import cl_requests as R
from .config import ForkParams, cl_config
from .scenarios import Ctx, addr, expect
from .withdrawals import post_bls_changes

SHARD_COMMITTEE_PERIOD = int(cl_config(ForkParams(), 32)["SHARD_COMMITTEE_PERIOD"])
COMPOUNDING = (4, 5, 6)                 # switched to 0x02 in the setup


# ------------------------------------------------------------------ request encodings and keys (L2 spec, section 1)
def withdrawal_request(source: str, pubkey: bytes, amount: int) -> bytes:
    return bytes.fromhex(source[2:]) + pubkey + amount.to_bytes(8, "little")


def consolidation_request(source: str, source_pubkey: bytes, target_pubkey: bytes) -> bytes:
    return bytes.fromhex(source[2:]) + source_pubkey + target_pubkey


def request_key(request_type: int, data: bytes) -> str:
    return "0x" + hashlib.sha256(bytes([request_type]) + data).hexdigest()


def withdrawal_key(source: str, pubkey: bytes, amount: int) -> str:
    return request_key(1, withdrawal_request(source, pubkey, amount))


def consolidation_key(source: str, source_pubkey: bytes, target_pubkey: bytes) -> str:
    return request_key(2, consolidation_request(source, source_pubkey, target_pubkey))


REQUEST_RECORD_SIZES: dict[int, int] = {0: 192, 1: 76, 2: 116}


def parse_execution_requests(
    reqs: list[str] | None,
    *,
    sizes: dict[int, int] | None = None,
) -> list[tuple[int, bytes]]:
    """Parse an Engine API `executionRequests` list (`0x<type><concatenated fixed-size records>`) into
    `[(request_type, record_bytes), ...]`, preserving order."""
    sz = REQUEST_RECORD_SIZES if sizes is None else sizes
    out: list[tuple[int, bytes]] = []
    for h in reqs or []:
        b = bytes.fromhex(h[2:] if h.startswith("0x") else h)
        if not b:
            continue
        size = sz.get(b[0])
        if size is None:
            continue
        body = b[1:]
        out += [(b[0], body[i:i + size]) for i in range(0, len(body), size)]
    return out


def keys_of_execution_requests(reqs: list[str] | None) -> list[str]:
    """Keys of the withdrawal (0x01) and consolidation (0x02) requests of an Engine API `executionRequests` list (each entry is
    type || concatenated request data, types ascending), in outcome order: all withdrawals, then all consolidations."""
    return [request_key(rt, rec) for rt, rec in parse_execution_requests(reqs, sizes={1: 76, 2: 116})]


# ------------------------------------------------------------------ chain readers
def _pubkey(d, i: int) -> bytes:
    return bytes.fromhex(R.validator(d, i)["validator"]["pubkey"][2:])


def _creds(d, i: int) -> str:
    return R.validator(d, i)["validator"]["withdrawal_credentials"].lower()


def _block(d, n: int) -> dict | None:
    bl = d.el_blocks(n)
    return bl[n - 1] if len(bl) >= n else None


# ------------------------------------------------------------------ waits
def _wait_creds(d, idx, prefix: str, timeout: float) -> bool:
    p = d.patience(timeout)
    while not p.over():
        if all(_creds(d, i).startswith(prefix) for i in idx):
            return True
        time.sleep(1)
    return False


def _ensure_compounding(ctx: Ctx) -> None:
    expect(_wait_creds(ctx.d, COMPOUNDING, "0x02", 60), "setup: validators 4..6 did not become compounding: " +
           str([_creds(ctx.d, i)[:4] for i in COMPOUNDING]))


def _wait_epoch(ctx: Ctx, epoch: int) -> None:
    """Wait until requests sent now are processed by a beacon block of epoch >= `epoch` (they land in a payload of a later slot)."""
    s = ctx.sched
    ctx.d.wait_slot(epoch * s.slots_per_epoch)


def _receipt_block(d, h: str) -> int:
    r = d.wait_receipt(h, 40)
    expect(int(r["status"], 16) == 1, f"request transaction reverted: {r}")
    return int(r["blockNumber"], 16)


# ------------------------------------------------------------------ setup: validators 0..7 owned by test accounts 0..7
def _setup(ctx: Ctx) -> str:
    d = ctx.d
    post_bls_changes(ctx, {i: addr(i) for i in range(8)})
    want = {i: "0x01" + "00" * 11 + addr(i)[2:] for i in range(8)}
    p = d.patience(40)
    while not p.over() and not all(_creds(d, i) == w for i, w in want.items()):
        time.sleep(1)
    expect(all(_creds(d, i) == w for i, w in want.items()), "BLS changes not included within 40 s")
    # switch 4..6 to compounding; not waited for here (pair_transfers_across_fork must still send its pre-fork transfer)
    for i in COMPOUNDING:
        pk = _pubkey(d, i)
        R.submit_consolidation_request(d, i, pk, pk)
    return f"validators 0..7 have 0x01 credentials (slot {d.head_slot()}); switch requests sent for {list(COMPOUNDING)}"
