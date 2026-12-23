"""Withdrawal-credential and withdrawal-list helpers shared by task scenarios (moved from X1's scenarios).

Genesis validators have BLS (0x00) credentials. `_signed_change(ctx, index, address)` is the SignedBLSToExecutionChange of
validator `index` to `address`, signed with its interop key; `post_bls_changes(ctx, address_of)` posts the changes of
{validator: address} to the pool and `move_to_execution_addresses(ctx, address_of)` also waits until they are applied.
`el_withdrawals` / `cl_withdrawals` turn Engine / EL JSON and Beacon API JSON withdrawals into (index, validator index,
address, amount) tuples; `_withdrawals_of(block)` is the list of an EL block of `Devnet.el_blocks()`.
"""
from __future__ import annotations

import time

from .cl_ssz import DOMAIN_BLS_TO_EXECUTION_CHANGE, GENESIS, ZERO, b32, check_interop_key, merkle, sha, sign, u64
from .cluster import RPCError
from .scenarios import Ctx, Fail


def _signed_change(ctx: Ctx, index: int, address: str) -> dict:
    d = ctx.d
    pubkey = check_interop_key(d, index)
    root = merkle([u64(index), sha(pubkey, ZERO[:16]), b32(address) + ZERO[:12], ZERO])
    return {"message": {"validator_index": str(index), "from_bls_pubkey": "0x" + pubkey.hex(), "to_execution_address": address},
            "signature": sign(d, index, root, DOMAIN_BLS_TO_EXECUTION_CHANGE, GENESIS)}


def post_bls_changes(ctx: Ctx, address_of: dict[int, str], chunk: int | None = None) -> None:
    """Post the BLS-to-execution changes {validator: address} (in validator order) to the pool, `chunk` per request."""
    changes = [_signed_change(ctx, i, a) for i, a in sorted(address_of.items())]
    for k in range(0, len(changes), chunk or len(changes) or 1):
        try:
            ctx.d.beacon_api("/eth/v1/beacon/pool/bls_to_execution_changes", payload=changes[k:k + (chunk or len(changes))])
        except RPCError as e:
            raise Fail(f"pool rejected the changes: {e}") from None


def move_to_execution_addresses(ctx: Ctx, address_of: dict[int, str], timeout: float = 40) -> str:
    """post_bls_changes, then wait (at most `timeout` s) until every validator of `address_of` has 0x01 credentials."""
    d = ctx.d
    post_bls_changes(ctx, address_of)
    p = d.patience(timeout)
    while not p.over():
        if all(d.beacon_api(f"/eth/v1/beacon/states/head/validators/{i}")["data"]["validator"]["withdrawal_credentials"][:4] == "0x01"
               for i in address_of):
            return f"{len(address_of)} validators have execution credentials at head slot {d.head_slot()}"
        time.sleep(1)
    raise Fail(f"changes not included within {timeout:.0f} s")


def el_withdrawals(ws) -> list[tuple]:
    """Engine / EL JSON withdrawals -> [(index, validator_index, address, amount)]."""
    return [(int(w["index"], 16), int(w["validatorIndex"], 16), w["address"].lower(), int(w["amount"], 16)) for w in ws or []]


def cl_withdrawals(ws) -> list[tuple]:
    """Beacon API JSON withdrawals -> the same tuples."""
    return [(int(w["index"]), int(w["validator_index"]), w["address"].lower(), int(w["amount"])) for w in ws or []]


def _withdrawals_of(block: dict) -> list[tuple]:
    return el_withdrawals(block["block"].get("withdrawals"))
