"""Chain readers and transaction helpers shared by the task scenarios.

Beacon side: block messages and their execution payload bids, debug states (optionally cached per run), pending queues.
EL side: payload canonicality, the first payload after a slot, receipts of a batch of transactions, a group of
transactions sent within one slot. Engine side (Devnet(engine_proxy=True) records every Engine API call the beacon node
makes): calls by method prefix, the executionRequests of the recorded engine_newPayload* / engine_getPayload* calls and
their EIP-7685 commitment.
"""
from __future__ import annotations

import contextlib
import hashlib
import time
from math import isqrt
from typing import Any

from .cluster import RPCError, receipt_wait_over
from .refusal import refusal
from .scenarios import Ctx, Fail, expect

EFFECTIVE_BALANCE_INCREMENT = 10**9
BASE_REWARD_FACTOR = 64
WEIGHT_DENOMINATOR = 64

# ------------------------------------------------------------------ beacon chain
def block_message(d, slot: int) -> dict | None:
    """The beacon block message of `slot`, None for an empty slot."""
    b = d.get_block(slot)
    if b is None or int(b["data"]["message"]["slot"]) != slot:
        return None
    return b["data"]["message"]


def balance_deltas(d, slot: int, validators) -> dict[int, int]:
    """{validator: balance at `slot` - balance at `slot - 1`} (Beacon API state balances)."""
    ids = "&".join(f"id={v}" for v in validators)
    b0 = {int(x["index"]): int(x["balance"]) for x in d.beacon_api(f"/eth/v1/beacon/states/{slot - 1}/validator_balances?{ids}")["data"]}
    b1 = {int(x["index"]): int(x["balance"]) for x in d.beacon_api(f"/eth/v1/beacon/states/{slot}/validator_balances?{ids}")["data"]}
    return {v: b1[v] - b0[v] for v in validators}


def total_active_balance(state: dict, spe: int) -> int:
    """get_total_active_balance of a debug state (at least one increment)."""
    epoch = int(state["slot"]) // spe
    total = sum(int(v["effective_balance"]) for v in state["validators"] if int(v["activation_epoch"]) <= epoch < int(v["exit_epoch"]))
    return max(total, EFFECTIVE_BALANCE_INCREMENT)


def total_base_reward(total: int) -> int:
    """base_reward_per_increment * total increments, for a total active balance `total` (Gwei): the pot the per-block
    sync / PTC rewards are weighted shares of."""
    return EFFECTIVE_BALANCE_INCREMENT * BASE_REWARD_FACTOR // isqrt(total) * (total // EFFECTIVE_BALANCE_INCREMENT)


def bid(msg: dict) -> dict:
    """The execution payload bid of a beacon block message."""
    return msg["body"]["signed_execution_payload_bid"]["message"]


def bid_at(d, slot: int) -> dict | None:
    """The execution payload bid of the beacon block of `slot`, None for an empty slot."""
    m = block_message(d, slot)
    return None if m is None else bid(m)


def debug_state(d, state_id: int | str = "head", timeout: float = 30) -> dict:
    """The beacon state `state_id` (a slot or "head") as JSON (debug Beacon API)."""
    return d.beacon_api(f"/eth/v2/debug/beacon/states/{state_id}", timeout=timeout)["data"]


def cached_state(ctx: Ctx, slot: int) -> dict:
    """debug_state of a past slot, fetched once per run."""
    cache = ctx.state.setdefault("debug_states", {})
    if slot not in cache:
        cache[slot] = debug_state(ctx.d, slot)
    return cache[slot]


def pending(d, queue: str, state: str = "head") -> list[dict]:
    """A pending queue of a beacon state ("pending_deposits", "pending_partial_withdrawals", "pending_consolidations"):
    its Beacon API endpoint, else the debug state."""
    try:
        return d.beacon_api(f"/eth/v1/beacon/states/{state}/{queue}")["data"]
    except RPCError:
        return d.beacon_api(f"/eth/v2/debug/beacon/states/{state}")["data"][queue]


def applying_slot(d, block_hash: str, after: int, timeout: float = 30) -> int:
    """Slot of the first beacon block after slot `after` whose bid builds on the payload `block_hash` (Gloas: the block that
    applies that payload's requests)."""
    p = d.patience(timeout)
    s = after + 1
    while not p.over():
        while s <= d.head_slot():
            m = block_message(d, s)
            if m is not None and bid(m)["parent_block_hash"].lower() == block_hash.lower():
                return s
            s += 1
        time.sleep(1)
    raise Fail(f"no beacon block after slot {after} builds on payload {block_hash[:18]}.. within {timeout:.0f}s "
               f"(head slot {d.head_slot()})")


# ------------------------------------------------------------------ execution chain
def payload_canonical(d, block_hash: str) -> bool:
    """Is the EL block `block_hash` on geth's canonical chain?"""
    b = d.el_rpc("eth_getBlockByHash", block_hash, False)
    if b is None:
        return False
    c = d.el_rpc("eth_getBlockByNumber", b["number"], False)
    return c is not None and c["hash"].lower() == block_hash.lower()


def post_fork_parent_blocks(ctx: Ctx) -> list[dict]:
    """EL blocks (Devnet.el_blocks) whose parent is a BenchFork block: the blocks a BenchFork EL rule on the parent applies to."""
    blocks = ctx.d.el_blocks()
    by_number = {b["number"]: b for b in blocks}
    return [b for b in blocks if b["number"] - 1 in by_number and by_number[b["number"] - 1]["timestamp"] >= ctx.sched.benchfork_time]


def first_payload_after(d, slot: int, timeout_slots: int) -> dict | None:
    """Wait until a canonical EL block of a slot > `slot` exists (at most `timeout_slots` slots); the first one, or None."""
    p = d.patience(max(1.0, d.sched.slot_time(slot + timeout_slots) + 2 - time.time()))
    while not p.over():
        d._check_alive()
        for b in d.el_blocks():
            if b["slot"] > slot:
                return b
        time.sleep(1)
    return None


def land_all(d, hashes: list[str], timeout: float) -> dict[str, dict]:
    """Receipts of every tx (status 1 required), waiting up to `timeout` seconds of chain progress in total."""
    p, el0 = d.patience(timeout), d.el_head_or_none()
    out = {}
    for h in hashes:
        while True:
            r = d.el_rpc("eth_getTransactionReceipt", h)
            if r:
                expect(int(r["status"], 16) == 1, f"tx {h[:18]}.. failed: {r}")
                out[h] = r
                break
            if receipt_wait_over(d, p, el0):
                raise Fail(f"{len(out)}/{len(hashes)} txs landed in {time.time() - p.t0:.0f}s ({p.heads} new head blocks); {h[:18]}.. "
                           f"still pending ({d.progress_note(el0)})")
            d._check_alive()
            time.sleep(0.5)
    return out


def send_plain(d, i: int, nonce: int, tip_gwei: int = 1) -> str:
    """A 21,000-gas transfer of 1 wei from account `i` (to account 6, or 7 from 6) with priority fee `tip_gwei`."""
    from execution_testing import Address

    from .scenarios import GWEI, addr, signed_tx
    return d.send_tx(signed_tx(i, nonce, to=Address(addr(6 if i != 6 else 7)), value=1, gas_limit=21_000,
                               max_priority_fee_per_gas=tip_gwei * GWEI))


def per_block(receipts: dict[str, dict]) -> dict[str, list[str]]:
    """{blockHash: [tx hash]} of receipts {tx hash: receipt}."""
    out: dict[str, list[str]] = {}
    for h, r in receipts.items():
        out.setdefault(r["blockHash"].lower(), []).append(h)
    return out


def wait_for(cond, timeout: float, msg, d=None) -> None:
    """Poll `cond()` every second until true; after `timeout` s Fail with `msg` (a string, or a callable giving one).
    With the devnet `d`, `timeout` is measured in chain progress (Devnet.patience): pass it for inclusion waits."""
    p = d.patience(timeout) if d is not None else None
    t_end = time.time() + timeout
    while not cond():
        if (p.over() if p is not None else time.time() > t_end):
            raise Fail(msg() if callable(msg) else msg)
        time.sleep(1)


def canonical_receipt(d, h: str, timeout: float = 45) -> tuple[dict, dict]:
    """(receipt, block) of tx `h` once the block its receipt names is the EL's canonical block at that height. The receipt
    is read again until then: on a loaded host the beacon node reorgs, the transaction moves to another block, and the
    block looked up by the receipt's number a moment later can be gone (eth_getBlockByNumber answered null:
    pair_transfers_across_fork, blob-limit-after-missed-payload claude-opus-4-8 G+L). The block is read by hash, which the
    EL answers for any block it imported. A transaction without a receipt, or whose block never settles on the canonical
    chain, within `timeout` (measured in chain progress, Devnet.patience) is a Fail that says so."""
    p, el0 = d.patience(timeout), d.el_head_or_none()
    while True:
        r = d.el_rpc("eth_getTransactionReceipt", h)
        c = None
        if r:
            b = d.el_rpc("eth_getBlockByHash", r["blockHash"], False)
            c = d.el_rpc("eth_getBlockByNumber", r["blockNumber"], False)
            if b is not None and c is not None and c["hash"].lower() == r["blockHash"].lower():
                return r, b
        if receipt_wait_over(d, p, el0):
            if not r:
                raise Fail(f"transaction {h[:18]}.. has no receipt after {time.time() - p.t0:.0f}s ({p.heads} new head blocks; "
                           f"{d.progress_note(el0)})")
            raise Fail(f"transaction {h[:18]}..: the block its receipt names (number {int(r['blockNumber'], 16)}, {r['blockHash'][:18]}..) "
                       f"did not settle on the EL's canonical chain (canonical block at that height: {c['hash'][:18] if c else None}; "
                       f"{heads(d)})")
        d._check_alive()
        time.sleep(0.5)


def first_fork_block(ctx: Ctx, slots: int = 8) -> dict:
    """The first canonical EL block of BenchFork (timestamp >= benchfork_time; an el_blocks() entry), read from the chain
    as it is now and waited for, up to `slots` slots of chain progress, while the EL catches up: the POST phase starts
    at the fork slot + 1 by the beacon clock, and a lagging EL, or one whose fork block was reorged out, may not hold it
    yet. A chain whose execution never passed the fork is a Fail that says where the EL stopped (a bare next() over the
    blocks raised StopIteration there: the *_contract_installed_at_fork_block scenarios of eight Medium tasks); so is a
    beacon chain that made no new head block in the whole budget (halted: nothing more will come, no need to wait for
    the patience's hard cap)."""
    d, s = ctx.d, ctx.sched
    p = d.patience(slots * s.seconds_per_slot)
    while True:
        blocks = d.el_blocks()
        b = next((b for b in blocks if b["timestamp"] >= s.benchfork_time), None)
        if b is not None:
            return b
        if ctx.halted or p.over() or (p.heads == 0 and time.time() >= p.t0 + p.seconds):
            last = blocks[-1] if blocks else None
            where = f"block {last['number']} at slot {last['slot']}" if last else "genesis"
            raise Fail(f"the EL has no block at or after the fork (slot {s.benchfork_slot}): its chain ends with {where}, "
                       f"{p.heads} new beacon head blocks later ({d.progress_note()})")
        time.sleep(1)


def heads(d) -> str:
    """'EL head N, beacon head slot S' for a failure message; a node that does not answer is named, not raised."""
    out = []
    for what, f in (("EL head", d.el_head), ("beacon head slot", d.head_slot)):
        try:
            out.append(f"{what} {f()}")
        except Exception as e:  # noqa: BLE001
            out.append(f"{what} unavailable ({type(e).__name__})")
    return ", ".join(out)


def landing(d, h: str, timeout: float = 45) -> tuple[dict, dict]:
    """(receipt, block) of tx `h` on the canonical chain (canonical_receipt); the tx must succeed."""
    r, b = canonical_receipt(d, h, timeout)
    expect(int(r["status"], 16) == 1, f"transaction {h[:18]}.. reverted: {r}")
    return r, b


def sync_to_slot(ctx: Ctx) -> None:
    """Wait until ~0.6 s into the next slot: what is sent now reaches one payload being built, not two."""
    d, s = ctx.d, ctx.sched
    t = s.slot_time(d.current_slot() + 1) + 0.6
    while time.time() < t:
        time.sleep(min(0.2, max(0.01, t - time.time())))


def send_group(ctx: Ctx, build, what: str, attempts: int = 3) -> tuple[int, list[dict], int]:
    """`build(attempt)` -> [raw tx] (signed now, in order); sends them back to back early in a slot and waits for their
    receipts. Returns (block number, receipts, attempt) once every transaction succeeded in ONE block; otherwise resends
    what `build` gives for the next attempt."""
    d = ctx.d
    last = ""
    for a in range(attempts):
        raws = build(a)
        sync_to_slot(ctx)
        hs = [d.send_tx(r) for r in raws]
        rs = []
        for h in hs:
            try:
                rs.append(d.wait_receipt(h, 30))
            except Exception as e:  # noqa: BLE001  (DevnetError: no receipt: the chain stopped taking these transactions)
                raise Fail(f"{what}: no receipt within 30 s for {h[:18]}.. (attempt {a + 1}; EL head block {d.el_head()}, "
                           f"beacon head slot {d.head_slot()}): {str(e)[:200]}") from None
        bad = [r for r in rs if int(r["status"], 16) != 1]
        expect(not bad, f"{what}: request transaction reverted: {bad[0] if bad else ''}")
        blocks = sorted({int(r["blockNumber"], 16) for r in rs})
        if len(blocks) == 1:
            return blocks[0], rs, a
        last = f"split over blocks {blocks}"
    raise Fail(f"{what}: the group never landed in one block in {attempts} attempts ({last})")


def chain_continues(ctx: Ctx, number: int, blocks: int = 3, margin_slots: int = 3) -> None:
    """Fail unless EL block `number + blocks` appears within `blocks + margin_slots` slots."""
    d = ctx.d
    p = d.patience((blocks + margin_slots) * ctx.sched.seconds_per_slot)
    while d.el_head() < number + blocks:
        if p.over():
            raise Fail(f"no payloads after block {number}: EL head {d.el_head()}, beacon head slot {d.head_slot()}")
        time.sleep(1)


# ------------------------------------------------------------------ Engine API calls (engine proxy)
def calls(d, prefix: str) -> list[dict]:
    """Recorded Engine API calls whose method starts with `prefix` (e.g. "engine_newPayload"), oldest first."""
    return [c for c in d.proxy_calls() if c["method"].startswith(prefix)]


def new_payload_calls(d) -> dict[str, dict]:
    """{blockHash: the last recorded engine_newPayload* call of that payload (params: payload, ..., executionRequests)}."""
    out = {}
    for c in calls(d, "engine_newPayload"):
        p = c.get("params") or []
        if p and isinstance(p[0], dict) and len(p) > 3:
            out[p[0].get("blockHash", "").lower()] = c
    return out


def new_payload_requests(d) -> dict[str, list[str]]:
    """{blockHash: executionRequests} of every recorded engine_newPayload* call (the CL's view of each imported payload)."""
    return {h: c["params"][3] or [] for h, c in new_payload_calls(d).items()}


def built_payloads(d) -> list[dict]:
    """The results of every recorded engine_getPayload* call (what geth built for the CL), oldest first."""
    out = []
    for c in calls(d, "engine_getPayload"):
        res = (c.get("response") or {}).get("result") or {}
        if (res.get("executionPayload") or {}).get("blockHash"):
            out.append(res)
    return out


def built_requests(d) -> dict[str, list[str] | None]:
    """{blockHash: executionRequests} of every payload geth returned to engine_getPayload*."""
    return {r["executionPayload"]["blockHash"].lower(): r.get("executionRequests") for r in built_payloads(d)}


def requests_hash(reqs: list[str]) -> str:
    """EIP-7685 commitment of an executionRequests list (each entry = type byte || data)."""
    return "0x" + hashlib.sha256(b"".join(hashlib.sha256(bytes.fromhex(h[2:])).digest() for h in reqs)).hexdigest()


def block_requests(d, number: int, timeout: float = 20, txs: bool = False) -> tuple[dict, list[str]]:
    """(EL block `number`, the executionRequests the CL sent for it in engine_newPayload*), the list checked against the
    header's requestsHash. txs: the block with full transactions."""
    p = d.patience(timeout)
    while True:
        b = d.el_rpc("eth_getBlockByNumber", hex(number), txs)
        if b is None:       # the EL's head is below it for now (a reorg or a lagging node): ask again until patience runs out
            if p.over():
                raise Fail(f"EL block {number} missing ({heads(d)})")
            time.sleep(1)
            continue
        reqs = new_payload_requests(d).get(b["hash"].lower())
        if reqs is not None:
            got = requests_hash(reqs)
            expect(got == (b.get("requestsHash") or "").lower(),
                   f"block {number}: recorded newPayload executionRequests hash {got} != header requestsHash {b.get('requestsHash')}")
            return b, reqs
        if p.over():
            raise Fail(f"no recorded engine_newPayload for EL block {number} ({b['hash'][:18]}..)")
        time.sleep(1)


def imported_sizes(d, size) -> dict[str, tuple[int, int]]:
    """{blockHash: (timestamp, size(payload))} of every engine_newPayload* request whose size is not None."""
    out = {}
    for c in calls(d, "engine_newPayload"):
        p = c.get("params") or []
        if p and isinstance(p[0], dict) and size(p[0]) is not None:
            out[p[0]["blockHash"].lower()] = (int(p[0]["timestamp"], 16), size(p[0]))
    return out


def built_sizes(d, size) -> list[tuple[int, int, str]]:
    """[(timestamp, size(payload), blockHash)] of every engine_getPayload* response whose size is not None."""
    out = []
    for c in calls(d, "engine_getPayload"):
        res = (c.get("response") or {}).get("result") or {}
        pl = res.get("executionPayload") or {}
        if size(pl) is not None:
            out.append((int(pl["timestamp"], 16), size(pl), pl["blockHash"].lower()))
    return out


# ------------------------------------------------------------------ shared medium helpers (CL & Cross)
def head_epoch(ctx: Ctx) -> int:
    """Current beacon head epoch."""
    return ctx.d.head_slot() // ctx.sched.slots_per_epoch


def post_fork_blocks(ctx: Ctx) -> list[dict]:
    """Canonical EL blocks (Devnet.el_blocks) at or after `benchfork_time`."""
    return [b for b in ctx.d.el_blocks() if b["timestamp"] >= ctx.sched.benchfork_time]


def wait_post_fork_blocks(ctx: Ctx, n: int, timeout: float = 90) -> list[dict]:
    """Wait until at least `n` canonical post-fork EL blocks exist; Fail if `timeout` elapses."""
    t_end = time.time() + timeout
    while time.time() < t_end:
        bs = post_fork_blocks(ctx)
        if len(bs) >= n:
            return bs
        time.sleep(1)
    raise Fail(f"fewer than {n} post-fork EL blocks after {timeout:.0f} s (have {len(post_fork_blocks(ctx))})")


def wait_until_ok(d, pred, timeout: float, step: float = 1.0, *, check_alive: bool = False):
    """Poll `pred()` until truthy within `d.patience(timeout)` (or wall clock when `d` is None).
    Returns the truthy value, or None on timeout."""
    p = d.patience(timeout) if d is not None else None
    t_end = time.time() + timeout
    while not (p.over() if p is not None else time.time() >= t_end):
        if check_alive and d is not None:
            d._check_alive()
        v = pred()
        if v:
            return v
        time.sleep(step)
    return pred() or None


def wait_epochs(ctx: Ctx, pred, epochs: int, msg: str):
    """Poll `pred()` until truthy within `epochs` epochs of wall time (checking container liveness), else Fail(msg)."""
    from .slashing import wait_until
    s = ctx.sched
    t_end = time.time() + epochs * s.slots_per_epoch * s.seconds_per_slot
    while time.time() < t_end:
        v = pred()
        if v:
            return v
        wait_until(ctx, time.time() + s.seconds_per_slot)
    raise Fail(f"timed out after {epochs} epochs waiting for {msg}")


def wait_slots(ctx: Ctx, pred, slots: int) -> bool:
    """Poll `pred()` every 0.5 s until truthy within `slots` slots of patience (checking container liveness)."""
    from .slashing import wait_until
    p = ctx.d.patience(slots * ctx.sched.seconds_per_slot)
    while not p.over():
        if pred():
            return True
        wait_until(ctx, time.time() + 0.5)
    return bool(pred())


def settle(d, seconds: float, step: float = 1.0) -> None:
    """Wait until `d.patience(seconds)` has elapsed (used to verify an ignored/rejected request stays unapplied)."""
    p = d.patience(seconds)
    while not p.over():
        time.sleep(step)


def ok_receipt(d, tx_hash: str, timeout: float = 40, status: int = 1) -> dict:
    """Wait for `tx_hash` receipt and assert its execution status equals `status`."""
    r = d.wait_receipt(tx_hash, timeout)
    expect(int(r["status"], 16) == status, f"tx {tx_hash[:18]}.. status {r['status']} != {hex(status)}: {r}")
    return r


def parent_requests_in_bodies(d, first_slot: int, last_slot: int, field: str) -> list[tuple[int, dict]]:
    """[(slot, req), ...] for every `req` in `block.body.parent_execution_requests[field]` across `first_slot..last_slot`."""
    out = []
    for slot in range(first_slot, last_slot + 1):
        b = d.get_block(slot)
        if b is None:
            continue
        reqs = (b["data"]["message"]["body"].get("parent_execution_requests") or {}).get(field) or []
        for r in reqs:
            out.append((slot, r))
    return out


def envelope_at(d, slot: int) -> dict | None:
    """Execution payload envelope (`data.message`) of `slot`, or None on 404."""
    try:
        return d.beacon_api(f"/eth/v1/beacon/execution_payload_envelopes/{slot}")["data"]["message"]
    except RPCError as e:
        if e.code == 404:
            return None
        raise


def validator_or_none(d, key: int | str, state: str = "head") -> dict | None:
    """Beacon API `/eth/v1/beacon/states/{state}/validators/{key}` `data`, or None on RPCError (e.g. 404)."""
    try:
        return d.beacon_api(f"/eth/v1/beacon/states/{state}/validators/{key}")["data"]
    except RPCError:
        return None


def is_slashed(d, v: int, state: str = "head") -> bool:
    """Whether validator `v` is slashed in `state`."""
    return d.beacon_api(f"/eth/v1/beacon/states/{state}/validators/{v}")["data"]["validator"]["slashed"] in (True, "true")


def exit_epoch_of(d, v: int, state: str = "head") -> int:
    """`validator.exit_epoch` of validator `v` in `state`."""
    return int(d.beacon_api(f"/eth/v1/beacon/states/{state}/validators/{v}")["data"]["validator"]["exit_epoch"])


def avoid_proposers(ctx: Ctx, extra=()) -> set[int]:
    """Proposers of the current and next epoch plus `extra` validator indices."""
    from .slashing import proposers
    e = head_epoch(ctx)
    return proposers(ctx.d, e) | proposers(ctx.d, e + 1) | set(extra)


def blocks_carrying(d, first_slot: int, last_slot: int, body_field: str, pred=None) -> list[int]:
    """Slots in `first_slot..last_slot` whose beacon block body `body_field` contains an entry matching `pred` (or any entry)."""
    hits = []
    for sl in range(first_slot, last_slot + 1):
        m = block_message(d, sl)
        if not m:
            continue
        items = m["body"].get(body_field) or []
        if any(pred(x) for x in items) if pred is not None else bool(items):
            hits.append(sl)
    return hits


def deploy_minimal(d, sender: int, runtime_code: bytes, *, gas_limit: int = 2_000_000) -> str:
    """Deploy `runtime_code` (<= 255 bytes) with a 12-byte minimal initcode wrapper; returns contract address."""
    from .scenarios import next_nonce, signed_tx
    init = bytes([0x60, len(runtime_code), 0x60, 0x0C, 0x5F, 0x39, 0x60, len(runtime_code), 0x5F, 0xF3, 0, 0]) + runtime_code
    h = d.send_tx(signed_tx(sender, next_nonce(d, sender), to=None, value=0, data=init, gas_limit=gas_limit))
    r = ok_receipt(d, h, 40)
    expect(bool(r.get("contractAddress")), f"deployment tx {h[:18]}.. produced no contractAddress: {r}")
    return r["contractAddress"]


def oracle_call(d, contract: str, key: int, block: int | str = "latest") -> str | None:
    """Call an EIP-4788-style oracle contract with a 32-byte big-endian `key`; returns lower-case hex string or None on revert."""
    tag = hex(block) if isinstance(block, int) else block
    try:
        res = d.el_rpc("eth_call", {"to": contract, "data": f"0x{key:064x}"}, tag)
        return res.lower() if isinstance(res, str) else res
    except RPCError:
        return None


def rlp_list(raw_hex: str) -> list[bytes]:
    """Decode the top-level items of an RLP-encoded list (e.g. a raw block header from `debug_getRawHeader`)."""
    from ..fullnode.blake3_trie import rlp_item
    b = bytes.fromhex(raw_hex[2:] if raw_hex.startswith("0x") else raw_hex)
    if not b or b[0] < 0xC0:
        raise ValueError(f"not an RLP list: prefix {hex(b[0]) if b else 'empty'}")
    ll = 0 if b[0] <= 0xF7 else b[0] - 0xF7
    i = 1 + ll
    end = i + (b[0] - 0xC0 if not ll else int.from_bytes(b[1:i], "big"))
    out: list[bytes] = []
    while i < end:
        val, j = rlp_item(b, i)
        out.append(val if isinstance(val, bytes) else b[i:j])
        i = j
    return out


@contextlib.contextmanager
def proxy_session(d, rules: list[dict]):
    """Install engine proxy `rules` for the duration of the `with` block and ALWAYS clear them in `finally`."""
    d.proxy_rules(rules)
    try:
        yield
    finally:
        d.proxy_rules([])


def proxy_rewrite_once(
    ctx: Ctx,
    *,
    rules: list[dict],
    method: str,
    flag_key: str = "response_mutated",
    timeout: float = 45,
) -> dict | None:
    """Install `rules` on the engine proxy, wait up to `timeout` s for a new `method` call with `flag_key` truthy,
    and ALWAYS clear proxy rules in `finally`. Returns the matching call record or None on timeout."""
    d = ctx.d
    before = len(d.proxy_calls(method))
    with proxy_session(d, rules):
        if hasattr(d, "patience"):
            p = d.patience(timeout)
            over = p.over
        else:
            t_end = time.time() + timeout

            def over():
                return time.time() >= t_end
        while not over():
            for c in d.proxy_calls(method)[before:]:
                if c.get(flag_key):
                    return c
            time.sleep(0.5)
        return None


def fcu_template(d, fcu_method: str = "engine_forkchoiceUpdatedV4") -> tuple[dict, str]:
    """Latest recorded `(fcu_attributes_dict, get_payload_method)` from the engine proxy."""
    calls_all = d.proxy_calls()
    tmpl = next((c for c in reversed(calls_all) if c["method"] == fcu_method and len(c["params"]) > 1 and c["params"][1]), None)
    gp = next((c["method"] for c in reversed(calls_all) if c["method"].startswith("engine_getPayload")), None)
    expect(tmpl is not None and bool(gp), f"no recorded {fcu_method} attributes / getPayload calls of the beacon node")
    return dict(tmpl["params"][1]), gp


def engine_fcu_probe(
    d,
    head_hash: str,
    attrs: dict,
    *,
    fcu_method: str = "engine_forkchoiceUpdatedV4",
    safe: str | None = None,
    finalized: str | None = None,
) -> tuple[str | None, Any]:
    """Direct `engine_forkchoiceUpdated*` probe with `attrs` on `head_hash`; returns `(refusal_how | None, response)`."""
    zero = "0x" + "00" * 32
    state = {"headBlockHash": head_hash, "safeBlockHash": safe or zero, "finalizedBlockHash": finalized or zero}
    return refusal(d.engine, fcu_method, state, attrs, None)


def build_side_payload(
    d,
    head_hash: str,
    attrs: dict,
    *,
    fcu_method: str = "engine_forkchoiceUpdatedV4",
    gp_method: str | None = None,
    settle_s: float = 1.0,
) -> tuple[str | None, Any, dict | None]:
    """Probe `engine_forkchoiceUpdated*` with `attrs` and, if accepted, fetch its payload via `gp_method`.
    Returns `(refusal_how | None, fcu_response, getPayload_response | None)`."""
    how, r = engine_fcu_probe(d, head_hash, attrs, fcu_method=fcu_method)
    if how is not None:
        return how, r, None
    pid = (r or {}).get("payloadId")
    expect(bool(pid), f"{fcu_method} returned no payloadId: {r}")
    if gp_method is None:
        _, gp_method = fcu_template(d, fcu_method)
    if settle_s > 0:
        time.sleep(settle_s)
    return None, r, d.engine(gp_method, pid)


def force_empty_slot(
    ctx: Ctx,
    rules: list[dict],
    *,
    fcu_method: str = "engine_forkchoiceUpdatedV4",
    timeout: float = 60,
    wait_after: int = 4,
    lock_slot: bool = True,
    lock_rule_fn=None,
) -> tuple[int, dict]:
    """Use the engine proxy to force an empty payload on the first post-fork slot matching `rules`, exempt that slot,
    wait `wait_after` slots, and ALWAYS clear proxy rules. Returns `(slot_T, matched_fcu_call)`."""
    d = ctx.d
    seen0 = max([c["seq"] for c in d.proxy_calls()] or [0])
    with proxy_session(d, rules):
        p = d.patience(timeout)
        hit = None
        while not p.over() and hit is None:
            hit = next((c for c in d.proxy_calls(fcu_method) if c.get("mutated") and c["seq"] > seen0), None)
            if hit is None:
                time.sleep(0.2)
        expect(hit is not None, f"no {fcu_method} call matched proxy rules within {timeout:.0f} s "
                                f"(head slot {d.head_slot()}, EL head {d.el_head()})")
        slot_t = int(hit["params"][1]["slotNumber"], 16)
        if lock_slot:
            lock_rules = lock_rule_fn(slot_t) if lock_rule_fn else [
                {"id": f"empty-slot-{slot_t}", "method": fcu_method, "index": 1, "path": "withdrawals", "value": [],
                 "times": 1000, "match": {"slotNumber": hex(slot_t)}}
            ]
            d.proxy_rules(lock_rules)
        ctx.exempt_slots.add(slot_t)
        d.wait_slot(slot_t + wait_after, timeout=max(60, wait_after * ctx.sched.seconds_per_slot * 4))
    return slot_t, hit


# ------------------------------------------------------------------ CL rewards / sync-committee helpers
ATT_FLAGS = (("source", 0, 14), ("target", 1, 26), ("head", 2, 14))
SYNC_REWARD_WEIGHT = 2
PROPOSER_WEIGHT = 8


def sync_unit(per_inc: int, total: int, spe: int, committee_size: int) -> int:
    """Altair/Gloas sync-committee participant reward/penalty unit for a given per-increment base reward."""
    return per_inc * (total // EFFECTIVE_BALANCE_INCREMENT) * SYNC_REWARD_WEIGHT // WEIGHT_DENOMINATOR // spe // committee_size


def check_sync_block(
    ctx: Ctx,
    slot: int,
    *,
    reward_per_inc_fn,
    penalty_per_inc_fn=None,
    label: str = "",
    check_attestations: bool = False,
) -> bool:
    """Check sync-committee balance deltas, `/rewards/sync_committee/{slot}`, and `/rewards/blocks/{slot}`
    for one block `slot` (returns False if `slot` or `slot - 1` is empty). `reward_per_inc_fn(total)` and
    optional `penalty_per_inc_fn(total)` (default = `reward_per_inc_fn`) compute the per-increment rewards."""
    from .cl_ssz import bits
    d, spe = ctx.d, ctx.sched.slots_per_epoch
    blk = block_message(d, slot)
    if blk is None or block_message(d, slot - 1) is None:
        return False
    pre = cached_state(ctx, slot - 1)
    total = total_active_balance(pre, spe)
    pk_index = {v["pubkey"]: i for i, v in enumerate(pre["validators"])}
    committee = [pk_index[pk] for pk in pre["current_sync_committee"]["pubkeys"]]
    sbits = bits(blk["body"]["sync_aggregate"]["sync_committee_bits"], len(committee))
    pen_fn = penalty_per_inc_fn or reward_per_inc_fn
    reward = sync_unit(reward_per_inc_fn(total), total, spe, len(committee))
    penalty = sync_unit(pen_fn(total), total, spe, len(committee))
    prop_unit = reward * PROPOSER_WEIGHT // (WEIGHT_DENOMINATOR - PROPOSER_WEIGHT)
    proposer = int(blk["proposer_index"])
    members: dict[int, list[int]] = {}
    for v, b in zip(committee, sbits):
        n, k = members.get(v, [0, 0])
        members[v] = [n + 1, k + int(b)]
    deltas = balance_deltas(d, slot, members)
    api = {int(x["validator_index"]): int(x["reward"])
           for x in d.beacon_api(f"/eth/v1/beacon/rewards/sync_committee/{slot}", payload=[], timeout=60)["data"]}
    tag = f" ({label})" if label else ""
    for v, (n, k) in members.items():
        want = k * reward - (n - k) * penalty
        if v != proposer:
            expect(deltas[v] == want, f"slot {slot}{tag}: sync member {v} ({n} positions, {k} set) changed by "
                                      f"{deltas[v]}, expected {want} (reward {reward}, penalty {penalty})")
        expect(api.get(v) == want, f"slot {slot}{tag}: /rewards/sync_committee reports {api.get(v)} for member {v}, "
                                   f"expected {want}")
    br = d.beacon_api(f"/eth/v1/beacon/rewards/blocks/{slot}", timeout=60)["data"]
    nset = sum(sbits)
    expect(int(br["sync_aggregate"]) == nset * prop_unit,
           f"slot {slot}{tag}: /rewards/blocks sync_aggregate {br['sync_aggregate']}, expected {nset} x {prop_unit}")
    if check_attestations:
        if reward == 0:
            expect(int(br["attestations"]) == 0, f"slot {slot}{tag}: /rewards/blocks attestations {br['attestations']} at zero rewards")
        elif blk["body"]["attestations"]:
            expect(int(br["attestations"]) > 0, f"slot {slot}{tag}: block with attestations but /rewards/blocks attestations 0")
    return True


def check_attestation_rewards(
    ctx: Ctx,
    epoch: int,
    *,
    reward_per_inc_fn,
    penalty_per_inc_fn=None,
) -> None:
    """Check `/rewards/attestations/{epoch}` ideal + per-validator source/target/head amounts against the
    state at the end of `epoch + 1` (where `epoch`'s rewards are applied)."""
    d, spe = ctx.d, ctx.sched.slots_per_epoch
    st = cached_state(ctx, (epoch + 2) * spe - 1)
    total = total_active_balance(st, spe)
    vals = st["validators"]
    active_prev = [int(v["activation_epoch"]) <= epoch < int(v["exit_epoch"]) for v in vals]
    expect(epoch - int(st["finalized_checkpoint"]["epoch"]) <= 4, f"epoch {epoch}: in an inactivity leak")
    part = [int(x) for x in st["previous_epoch_participation"]]
    rew_p = reward_per_inc_fn(total)
    pen_p = (penalty_per_inc_fn or reward_per_inc_fn)(total)
    inc = EFFECTIVE_BALANCE_INCREMENT
    active_inc = total // inc
    data = d.beacon_api(f"/eth/v1/beacon/rewards/attestations/{epoch}", payload=[], timeout=60)["data"]
    ideal = {int(x["effective_balance"]): x for x in data["ideal_rewards"]}
    totals = {int(x["validator_index"]): x for x in data["total_rewards"]}
    expect(ideal, f"epoch {epoch}: no ideal rewards reported")
    for name, flag, w in ATT_FLAGS:
        partic = [i for i, v in enumerate(vals) if active_prev[i] and not v["slashed"] and (part[i] >> flag) & 1]
        att_inc = sum(int(vals[i]["effective_balance"]) for i in partic) // inc
        for eb, x in ideal.items():
            want = (eb // inc) * rew_p * w * att_inc // (active_inc * WEIGHT_DENOMINATOR)
            expect(int(x[name]) == want, f"epoch {epoch} ideal {name} for {eb}: {x[name]}, expected {want}")
        for i, v in enumerate(vals):
            if not active_prev[i]:
                continue
            k = int(v["effective_balance"]) // inc
            if i in partic:
                want = str(k * rew_p * w * att_inc // (active_inc * WEIGHT_DENOMINATOR))
            elif name == "head":
                want = "0"
            else:
                pen = k * pen_p * w // WEIGHT_DENOMINATOR
                want = f"-{pen}" if pen else "0"
            expect(totals[i][name] == want, f"epoch {epoch} validator {i} {name}: {totals[i][name]}, expected {want}")
