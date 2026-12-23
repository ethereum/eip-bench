"""Proposer slashing with the interop keys, shared by task scenarios (C18, C22..C25).

Nobody is slashed on the default devnet. `slash(ctx, v)` posts a proposer slashing of validator v (two conflicting headers
for the head slot, signed with v's interop key) to the pool and waits until v is slashed; `post_proposer_slashing(d, v,
slot)` only posts one. Also `proposers(d, epoch)`, `wait_until(ctx, t)` and `wait_head_past(ctx, slot)`.
"""
from __future__ import annotations

import time

from .cl_ssz import DOMAIN_BEACON_PROPOSER, fork_at, header_root, sign
from .cluster import RPCError
from .scenarios import Ctx, Fail

FAR_FUTURE_EPOCH = 2**64 - 1


def post_proposer_slashing(d, v: int, slot: int) -> None:
    """Post a ProposerSlashing of v: two headers of `slot` differing in body_root, signed in the fork of `slot`'s epoch."""
    version = fork_at(d, slot // d.sched.slots_per_epoch)
    hdrs = []
    for body in ("01", "02"):
        h = {"slot": str(slot), "proposer_index": str(v), "parent_root": "0x" + "33" * 32, "state_root": "0x" + "44" * 32,
             "body_root": "0x" + body * 32}
        hdrs.append({"message": h, "signature": sign(d, v, header_root(h), DOMAIN_BEACON_PROPOSER, version)})
    try:
        d.beacon_api("/eth/v1/beacon/pool/proposer_slashings", payload={"signed_header_1": hdrs[0], "signed_header_2": hdrs[1]})
    except RPCError as e:
        raise Fail(f"pool rejected the proposer slashing of {v}: {e}") from None


def proposers(d, epoch: int) -> set[int]:
    try:
        return {int(x["validator_index"]) for x in d.beacon_api(f"/eth/v1/validator/duties/proposer/{epoch}")["data"]}
    except RPCError:
        return set()


def wait_until(ctx: Ctx, t: float) -> None:
    while time.time() < t:
        ctx.d._check_alive()
        time.sleep(min(0.2, max(0.01, t - time.time())))


def wait_head_past(ctx: Ctx, slot: int) -> int:
    """The head slot once the chain has a block after `slot` (a late chain on a loaded host is waited for). A head still
    at or before `slot` when the wall clock is STALL_SLOTS + 1 slots past it fails the scenario: the chain stopped there
    (typically at the fork: the candidate broke block production or import), which pair.driver.stalled judges a
    candidate failure for every scenario; it is never Inconclusive (a rescore would see the same chain)."""
    from .driver import STALL_SLOTS
    d = ctx.d
    t_end = d.sched.slot_time(slot + STALL_SLOTS + 2) + 1
    head = d.head_slot()
    while head <= slot and time.time() < t_end:
        wait_until(ctx, time.time() + 1)
        head = d.head_slot()
    if head <= slot:
        raise Fail(f"the chain did not advance past slot {slot} (BenchFork slot {ctx.sched.benchfork_slot}): head slot "
                   f"{head} at wall-clock slot {d.current_slot()}")
    return head


def post_exit_epoch(d, v: int) -> int | None:
    """Exit epoch of validator `v` once set (not FAR_FUTURE_EPOCH), else None."""
    val = d.beacon_api(f"/eth/v1/beacon/states/head/validators/{v}")["data"]["validator"]
    e = int(val["exit_epoch"])
    return None if e >= (1 << 63) else e


def slash(ctx: Ctx, v: int) -> int:
    """Proposer slashing of v (headers of the head slot) via the pool; returns the head slot once v is slashed."""
    d = ctx.d
    post_proposer_slashing(d, v, d.head_slot())
    p = d.patience(5 * ctx.sched.seconds_per_slot)
    while not p.over():
        val = d.beacon_api(f"/eth/v1/beacon/states/head/validators/{v}")["data"]
        if val["validator"]["slashed"] in (True, "true"):
            return d.head_slot()
        wait_until(ctx, time.time() + 0.5)
    raise Fail(f"proposer slashing of {v} not included within 5 slots")
