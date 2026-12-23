"""Offline unit tests for pair task scenarios (L2, proposer-prefix-txs, X13, X16, X18, X23)."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
from conftest import StubDevnet

from eip_bench.config import task_dir
from eip_bench.devnet import config as C
from eip_bench.devnet import scenarios as S
from eip_bench.devnet import validator_requests as V
from eip_bench.devnet.cluster import RPCError

SCHED = C.fork_schedule(0)


# ===========================================================================
# L2 (request-outcome-receipts): encodings, registry, exempt slots
# ===========================================================================

L2 = S.load_task("request-outcome-receipts")


def test_known_answer_values():
    assert L2.outcomes_root([]) == "0xc9eece3e14d3c3db45c38bbf69a4cb7464981e2506d8424a0ba450dad9b9af30"
    assert L2.outcomes_root([("0x" + bytes(range(32)).hex(), 12), ("0x" + "ff" * 32, 0)]) == (
        "0x3f003ef9e263c2c728591aba8a843e1d0d3d5e7a1a3dac18b5b80b3e9dcb1d3e"
    )
    assert V.withdrawal_key("0x" + "11" * 20, b"\x22" * 48, 0x0102030405060708) == (
        "0x6ea09ab0b2a1947a8c6e9d7eab49e6c066a920abd013cd3ed8e0e5dd1199a13e"
    )
    assert V.consolidation_key("0x" + "11" * 20, b"\x22" * 48, b"\x33" * 48) == (
        "0x4a6f18e0828fd7c485b6c17661ebad77d8c5e5a9fc26105084fe9679ef77070d"
    )


def test_full_list_root_differs_from_shorter_limits():
    many = [("0x%064x" % i, i % 13) for i in range(64)]
    assert len({L2.outcomes_root(many[:k]) for k in (0, 1, 2, 33, 64)}) == 5


def test_keys_of_execution_requests_order_and_types():
    w1 = V.withdrawal_request("0x" + "11" * 20, b"\x22" * 48, 0)
    w2 = V.withdrawal_request("0x" + "12" * 20, b"\x23" * 48, 5)
    c1 = V.consolidation_request("0x" + "13" * 20, b"\x24" * 48, b"\x25" * 48)
    dep = "0x00" + "ab" * 192     # deposits: no outcome
    reqs = [dep, "0x01" + (w1 + w2).hex(), "0x02" + c1.hex()]
    assert V.keys_of_execution_requests(reqs) == [V.request_key(1, w1), V.request_key(1, w2), V.request_key(2, c1)]
    assert V.keys_of_execution_requests(None) == []


def test_normalisation():
    k = "0x" + "AB" * 32
    assert L2.norm_engine([{"requestKey": k, "code": "0xc"}]) == [(k.lower(), 12)]
    assert L2.norm_beacon([{"request_key": k, "code": "12"}]) == [(k.lower(), 12)]
    assert L2.norm_engine(None) is None
    assert V.SHARD_COMMITTEE_PERIOD == 4


def test_l2_pair_json_matches_registry():
    d = json.loads((task_dir("request-outcome-receipts") / "pair.json").read_text())
    assert d["eels_tree"] == "eaadc860e57d33d488f51645b96c43a2ebc4953a"
    names = [g["group"] for g in d["groups"]]
    assert names == [s.name for ph in S.PHASES for s in S.select("request-outcome-receipts", names) if s.phase == ph]
    # 4 generic pair_ scenarios: pair_no_missed_slots_post_fork left the cross Large pair.json files (2026-12-06, flaky)
    assert sum(n.startswith("l2_") for n in names) == 10 and sum(n.startswith("pair_") for n in names) == 4
    assert names.index("l2_validators_get_execution_credentials") < names.index("pair_transfers_across_fork")
    assert "pair_no_missed_slots_post_fork" not in names
    assert all(S.SCENARIOS[n].engine_proxy for n in names if n.startswith("l2_"))


def test_no_missed_slots_honours_exempt_slots(monkeypatch):
    monkeypatch.setattr(S, "host_load", lambda: 0.1)
    d = SimpleNamespace(
        head_slot=lambda: 40,
        missed_slots=lambda a, b: [20, 21, 30],
        get_payload=lambda slot: {},
        sched=SimpleNamespace(benchfork_slot=16, slots_per_epoch=8),
    )
    ctx = S.Ctx(d, "request-outcome-receipts")
    ctx.exempt_slots = {21}
    S.SCENARIOS["pair_no_missed_slots_post_fork"].fn(ctx)   # 2 bad slots left: tolerated
    ctx.exempt_slots = set()
    with pytest.raises(S.Fail):
        S.SCENARIOS["pair_no_missed_slots_post_fork"].fn(ctx)


# ===========================================================================
# proposer-prefix-txs: Engine API param validation & pool check
# ===========================================================================

PREFIX_M = S.load_task("proposer-prefix-txs")
PREFIX_FAR = "0xtx-7-1000000"


class _PrefixGeth:
    def __init__(self, strict_build: bool, count_checked: bool = True):
        self.strict, self.count_checked, self.sched = strict_build, count_checked, SCHED
        head_ts = SCHED.slot_time(SCHED.benchfork_slot + 2)
        self.head = {"number": hex(20), "hash": "0x" + "cd" * 32, "timestamp": hex(head_ts)}

    def el_rpc(self, method, *a, port_key="el"):
        if method == "eth_getBlockByNumber":
            return self.head
        if method == "eth_getTransactionCount":
            return "0x0"
        raise AssertionError(method)

    def engine(self, method, *params):
        if method == "engine_forkchoiceUpdatedV4":
            raise RPCError(method, {"code": -38005, "message": "Unsupported fork"})
        if method == "engine_forkchoiceUpdatedV5":
            prefix = params[1].get("prefixTransactions")
            if prefix is None or (self.count_checked and len(prefix) > 4):
                raise RPCError(method, {"code": -38003, "message": "Invalid payload attributes"})
            if self.strict and PREFIX_FAR in prefix:
                raise RPCError(method, {"code": -38003, "message": "Invalid payload attributes"})
            return {"payloadStatus": {"status": "VALID"}, "payloadId": "0x%016x" % (hash(tuple(prefix)) & (2**64 - 1))}
        if method == "engine_newPayloadV6":
            raise RPCError(method, {"code": -32602, "message": "Invalid params"})
        if method == "engine_newPayloadV5":
            raise RPCError(method, {"code": -38005, "message": "Unsupported fork"})
        raise AssertionError(method)

    def proxy_calls(self, method=None):
        return [{"method": "engine_newPayloadV6", "params": [{}, [], "0x" + "00" * 32, [], []]}]


@pytest.mark.parametrize("strict", [True, False])
def test_a_spec_geth_passes_whether_or_not_it_starts_the_build_at_the_request(strict, monkeypatch):
    monkeypatch.setattr(PREFIX_M, "_transfer", lambda i, nonce, value=1: f"0xtx-{i}-{nonce}")
    out = S.SCENARIOS["proposer_prefix_txs_geth_validates_engine_params"].fn(S.Ctx(_PrefixGeth(strict), "proposer-prefix-txs"))
    assert "distinct payload ids" in out


def test_a_geth_without_the_count_check_fails_on_five_includable_entries(monkeypatch):
    monkeypatch.setattr(PREFIX_M, "_transfer", lambda i, nonce, value=1: f"0xtx-{i}-{nonce}")
    with pytest.raises(S.Fail, match="forkchoiceUpdatedV5 attributes with 5 entries prefix accepted"):
        S.SCENARIOS["proposer_prefix_txs_geth_validates_engine_params"].fn(
            S.Ctx(_PrefixGeth(strict_build=True, count_checked=False), "proposer-prefix-txs")
        )


def test_a_rejected_valid_build_request_is_a_fail_with_the_clients_answer(monkeypatch):
    monkeypatch.setattr(PREFIX_M, "_transfer", lambda i, nonce, value=1: f"0xtx-{i}-{nonce}")

    class Rejecting(_PrefixGeth):
        def engine(self, method, *params):
            if method == "engine_forkchoiceUpdatedV5" and params[1].get("prefixTransactions") == []:
                raise RPCError(method, {"code": -38003, "message": "Invalid payload attributes"})
            return super().engine(method, *params)

    with pytest.raises(S.Fail, match="forkchoiceUpdatedV5 rejected a valid build request with an empty prefix: -38003"):
        S.SCENARIOS["proposer_prefix_txs_geth_validates_engine_params"].fn(
            S.Ctx(Rejecting(strict_build=False), "proposer-prefix-txs")
        )


def test_a_missing_prefix_pool_is_a_fail_naming_the_endpoint():
    class NoPool:
        def beacon_api(self, path, payload=None, **kw):
            raise RPCError(path, {"code": 404, "message": "404 page not found"})

    with pytest.raises(S.Fail, match=r"POST /eth/v1/beacon/pool/prefix_transactions \(the spec's prefix pool\) failed"):
        PREFIX_M._post_pool(NoPool(), ["0x01"])


# ===========================================================================
# X13 (fee-recipient-rotation): cl_rejects_repeating_bid & _lost_slots
# ===========================================================================

X13 = S.load_task("fee-recipient-rotation")
X13_A, X13_F1, X13_F2, X13_F3 = X13.A, X13.F1, X13.F2, X13.F3
X13_G, X13_B1, X13_B2 = "0x" + "00" * 32, "0x" + "b1" * 32, "0x" + "b2" * 32
X13_P37 = "0x" + "37" * 32
X13_T = 38


def _x13_cl_rejects(monkeypatch, bid_t):
    def _on_rules(d, rules):
        if rules:
            ep = {"slotNumber": hex(X13_T), "feeRecipient": X13_F2}
            d.calls.append({
                "seq": 2, "method": X13.GETPAYLOAD, "params": ["0x01"], "response_mutated": True,
                "served_response": {"result": {"executionPayload": ep}},
            })

    d = StubDevnet(
        sched=SimpleNamespace(benchfork_time=0, slot_time=lambda slot: time.time() + 5),
        calls=[{"seq": 1, "method": X13.NEWPAYLOAD, "params": [{"slotNumber": hex(X13_T - 1), "feeRecipient": X13_F2, "blockHash": X13_P37}]}],
        head=X13_T - 2,
        on_proxy_rules=_on_rules,
    )
    chain = {
        0: {"number": 0, "hash": X13_G, "slot": -1, "timestamp": -1, "block": {"miner": "0x" + "00" * 20}},
        1: {"number": 1, "hash": X13_P37, "slot": X13_T - 1, "timestamp": -1, "block": {"miner": X13_F2}},
        2: {"number": 2, "hash": "0x" + "39" * 32, "slot": X13_T + 1, "timestamp": -1, "block": {"miner": X13_F3}},
    }
    monkeypatch.setattr(X13, "_post_fork_running", lambda ctx: None)
    monkeypatch.setattr(X13, "_bid", lambda d, slot: bid_t if slot == X13_T else None)
    monkeypatch.setattr(X13, "_payloads_after", lambda d, slot, k, n: [X13_T + 1, X13_T + 2])
    monkeypatch.setattr(X13, "_chain", lambda d: chain)
    monkeypatch.setattr(X13, "_lost_slots", lambda d, slots, by_slot: [])
    monkeypatch.setattr(X13, "_check_rule", lambda chain, n, sugg: X13_F3)
    return S.SCENARIOS["x13_cl_rejects_repeating_bid"].fn(S.Ctx(d=d, eip="fee-recipient-rotation"))


def test_no_block_at_t_passes(monkeypatch):
    assert _x13_cl_rejects(monkeypatch, None).startswith(f"slot {X13_T}: getPayload rewritten to 0xf2f2, no beacon block;")


def test_a_published_bid_repeating_the_delivered_parent_fails(monkeypatch):
    with pytest.raises(S.Fail, match=r"builds on the delivered parent payload \(slot 37\) and pays its fee recipient 0xf2f2.*the bid repeats it"):
        _x13_cl_rejects(monkeypatch, {"parent_block_hash": X13_P37, "fee_recipient": X13_F2})


def test_another_payload_asked_from_the_el_passes(monkeypatch):
    out = _x13_cl_rejects(monkeypatch, {"parent_block_hash": X13_P37, "fee_recipient": X13_F3})
    assert f"the block at slot {X13_T} pays 0xf3f3 (not the rewritten payload" in out


def test_a_bid_on_another_parent_is_not_checked(monkeypatch):
    out = _x13_cl_rejects(monkeypatch, {"parent_block_hash": "0x" + "36" * 32, "fee_recipient": X13_F2})
    assert f"the block at slot {X13_T} pays 0xf2f2" in out


def _x13_el(number, miner, parent):
    return {"number": hex(number), "miner": miner, "parentHash": parent}


def _x13_fcu(slot, pid, sugg=X13_A, error=None):
    attrs = {"slotNumber": hex(slot), "suggestedFeeRecipient": sugg}
    resp = {"error": error} if error else {"result": {"payloadStatus": {"status": "VALID"}, "payloadId": pid}}
    return {"method": X13.FCU, "params": [{}, attrs], "sent_params": [{}, attrs], "response": resp}


def _x13_built(slot, pid, block_hash, parent, fee_recipient):
    ep = {"slotNumber": hex(slot), "blockHash": block_hash, "parentHash": parent, "feeRecipient": fee_recipient}
    return {"method": X13.GETPAYLOAD, "params": [pid], "response": {"result": {"executionPayload": ep}}}


X13_BLOCKS = {X13_G: _x13_el(0, "0x" + "00" * 20, X13_G), X13_B1: _x13_el(1, X13_F3, X13_G), X13_B2: _x13_el(2, X13_F2, X13_B1)}


def test_lost_slot_whose_built_payload_follows_the_rule():
    d = StubDevnet(calls=[_x13_fcu(33, "0x01"), _x13_built(33, "0x01", "0x" + "33" * 32, X13_B2, X13_A)], blocks_by_hash=X13_BLOCKS)
    assert X13._lost_slots(d, range(33, 35), {34: 3}) == [33]


def test_lost_slot_whose_built_payload_breaks_the_rule():
    d = StubDevnet(calls=[_x13_fcu(33, "0x01"), _x13_built(33, "0x01", "0x" + "33" * 32, X13_B2, X13_F2)], blocks_by_hash=X13_BLOCKS)
    with pytest.raises(S.Fail, match="slot 33 has no canonical payload.*pays 0xf2f2.*builder rule gives 0xabab"):
        X13._lost_slots(d, [33], {})


def test_lost_slot_uses_the_suggested_address_of_the_call_that_started_the_payload():
    ok = StubDevnet(calls=[_x13_fcu(33, "0x01", sugg=X13_F1), _x13_built(33, "0x01", "0x" + "33" * 32, X13_B2, X13_F1)], blocks_by_hash=X13_BLOCKS)
    assert X13._lost_slots(ok, [33], {}) == [33]
    bad = StubDevnet(calls=[_x13_fcu(33, "0x01", sugg=X13_F1), _x13_built(33, "0x01", "0x" + "33" * 32, X13_B2, X13_A)], blocks_by_hash=X13_BLOCKS)
    with pytest.raises(S.Fail, match="builder rule gives 0xf1f1"):
        X13._lost_slots(bad, [33], {})


def test_lost_slot_with_an_el_error_on_its_attributes_fails():
    d = StubDevnet(calls=[_x13_fcu(33, None, error={"code": -38003, "message": "invalid payload attributes"})], blocks_by_hash=X13_BLOCKS)
    with pytest.raises(S.Fail, match="geth answered its forkchoiceUpdated attributes"):
        X13._lost_slots(d, [33], {})


def test_canonical_slots_are_not_judged_by_their_built_payloads():
    d = StubDevnet(calls=[_x13_fcu(33, "0x01"), _x13_built(33, "0x01", "0x" + "33" * 32, X13_B2, X13_F2)], blocks_by_hash=X13_BLOCKS)
    assert X13._lost_slots(d, [33], {33: 3}) == []


def _x13_rotation(monkeypatch, chain_slots, lost_built, s2=True):
    chain = {
        0: {"number": 0, "hash": X13_G, "slot": -1, "block": {"miner": "0x" + "00" * 20}},
        1: {"number": 1, "hash": X13_B1, "slot": 30, "block": {"miner": X13_F3}},
        2: {"number": 2, "hash": X13_B2, "slot": 31, "block": {"miner": X13_F2}},
    }
    prev, gp = X13_F2, X13_F3
    for i, sl in enumerate(chain_slots):
        cb = X13.expected_coinbase(prev, gp, X13_A)
        chain[3 + i] = {"number": 3 + i, "hash": "0x%064x" % (100 + i), "slot": sl, "block": {"miner": cb}}
        prev, gp = cb, prev
    calls = []
    for k, (sl, f) in enumerate(lost_built.items()):
        pid = hex(k + 1)
        calls += [_x13_fcu(sl, pid), _x13_built(sl, pid, "0x%064x" % (900 + k), X13_B2, f)]
    d = StubDevnet(calls=calls, blocks_by_hash=X13_BLOCKS, head=30)
    bids = {32: {"block_hash": "0x" + "32" * 32, "parent_block_hash": X13_B2, "fee_recipient": X13_A}}
    for n, b in chain.items():
        if b["slot"] > 32:
            bids[b["slot"]] = {"block_hash": b["hash"], "parent_block_hash": chain[n - 1]["hash"], "fee_recipient": b["block"]["miner"]}
    monkeypatch.setattr(X13, "_post_fork_running", lambda ctx: None)
    monkeypatch.setattr(X13, "_bid", lambda d, slot: bids.get(slot))
    monkeypatch.setattr(X13, "_payload_canonical", lambda d, h: False)
    monkeypatch.setattr(X13, "_wait_canonical_after", lambda d, slot, n: {"slot": chain_slots[1]} if s2 and len(chain_slots) > 1 else None)
    monkeypatch.setattr(X13, "_payloads_after", lambda d, slot, k, n: sorted(chain_slots))
    monkeypatch.setattr(X13, "_chain", lambda d: chain)
    return S.SCENARIOS["x13_rotation_after_empty_slot"].fn(S.Ctx(d=d, eip="fee-recipient-rotation"))


def test_rotation_judges_t_plus_1_when_it_has_its_payload(monkeypatch):
    out = _x13_rotation(monkeypatch, [33, 34, 35, 36], {})
    assert out.startswith("slot 32 empty (bid 0xabab); slot 33 pays 0xabab again") and "slots 33..36 full" in out


def test_rotation_judges_the_first_payload_when_a_late_import_lost_t_plus_1(monkeypatch):
    out = _x13_rotation(monkeypatch, [34, 35, 36, 37], {33: X13_A})
    assert "slot 34 pays 0xabab again" in out and "slots [33] lost their payload to timing" in out


def test_rotation_fails_when_geth_built_the_lost_slot_against_the_rule(monkeypatch):
    with pytest.raises(S.Fail, match="slot 33 has no canonical payload, and the payload geth built for it"):
        _x13_rotation(monkeypatch, [34, 35, 36, 37], {33: X13_F2})


def test_rotation_fails_when_the_chain_stops_after_the_empty_slot(monkeypatch):
    with pytest.raises(S.Fail, match="the chain stopped after the empty slot"):
        _x13_rotation(monkeypatch, [], {33: X13_A, 34: X13_A}, s2=False)


def test_rotation_fails_when_too_few_payloads_follow(monkeypatch):
    with pytest.raises(S.Fail, match="only 2 canonical payloads after the empty slot 32"):
        _x13_rotation(monkeypatch, [33, 36], {})


# ===========================================================================
# X16 (withdrawal-amount-cap): x16_full_exit_paid_in_chunks
# ===========================================================================

X16 = S.load_task("withdrawal-amount-cap")
X16_E, X16_G = X16.CAP, X16.GWEI


@pytest.fixture
def run_x16_exit(monkeypatch):
    def go(paid, balance, we=10):
        blocks = [
            {"number": n, "timestamp": SCHED.slot_time(n), "block": {"withdrawals": [
                {"index": hex(n), "validatorIndex": hex(X16.EXIT_V), "address": "0x" + "11" * 20, "amount": hex(a)}
            ]}}
            for n, a in paid
        ]
        ctx = S.Ctx(StubDevnet(sched=SCHED, blocks=blocks, head=150), "withdrawal-amount-cap")
        monkeypatch.setattr(X16.R, "validator", lambda d, i: {"validator": {"withdrawable_epoch": str(we)}, "balance": str(balance)})
        monkeypatch.setattr(X16, "_wait", lambda cond, timeout, step=1.0: cond())
        return S.SCENARIOS["x16_full_exit_paid_in_chunks"].fn(ctx)
    return go


def _x16_seq(amounts, first=82):
    return [(first + 2 * k, a) for k, a in enumerate(amounts)]


def test_payout_then_sync_rewards_passes(run_x16_exit):
    out = run_x16_exit(_x16_seq([X16_E] * 4 + [1858319] + [15562] * 19 + [31124] * 10), 15562)
    assert "5 withdrawals" in out and "29 reward-sized" in out


def test_rewards_swept_before_the_balance_reached_zero_pass(run_x16_exit):
    assert "5 withdrawals" in run_x16_exit(_x16_seq([X16_E] * 4 + [2031091] + [46872] * 19), 0)


def test_plain_payout_passes(run_x16_exit):
    assert "reward" not in run_x16_exit(_x16_seq([X16_E] * 4 + [1858319]), 0)


def test_a_balance_that_was_a_multiple_of_8_eth(run_x16_exit):
    assert "4 withdrawals" in run_x16_exit(_x16_seq([X16_E] * 4), 0)


def test_a_small_skim_carried_over_into_the_withdrawable_epoch_passes(run_x16_exit):
    assert "5 withdrawals" in run_x16_exit(_x16_seq([1858319, X16_E, X16_E, X16_E, X16_E, 31124]), 0)


def test_uncapped_exit_fails(run_x16_exit):
    with pytest.raises(S.Fail, match="not paid as withdrawals of exactly 8 ETH"):
        run_x16_exit(_x16_seq([32 * X16_G + 1858319]), 0)


def test_a_wrong_chunk_after_the_payout_fails(run_x16_exit):
    with pytest.raises(S.Fail, match="withdrawals of 1 ETH or more"):
        run_x16_exit(_x16_seq([X16_E, X16_E, X16_E, 4 * X16_G, 4 * X16_G]), 0)


def test_an_unpaid_rest_fails(run_x16_exit):
    with pytest.raises(S.Fail, match="not paid as withdrawals of exactly 8 ETH.*balance 1858319"):
        run_x16_exit(_x16_seq([X16_E] * 4), 1858319)


def test_two_chunks_in_one_payload_fail(run_x16_exit):
    with pytest.raises(S.Fail, match="two chunks in one payload"):
        run_x16_exit([(82, X16_E), (84, X16_E), (84, X16_E), (86, X16_E), (88, 1858319)], 0)


# ===========================================================================
# X18 (blob-limit-after-missed-payload): catch-up helpers
# ===========================================================================

X18 = S.load_task("blob-limit-after-missed-payload")
X18_BLOB = X18.GAS_PER_BLOB


def _x18_blk(n, sl, blobs=0):
    return {"number": n, "slot": sl, "hash": f"0x{n:064x}", "block": {"blobGasUsed": hex(blobs * X18_BLOB)}}


def _x18_built(sl, parent, blobs):
    ep = {"slotNumber": hex(sl), "blockHash": "0x" + "ab" * 32, "parentHash": parent, "blobGasUsed": hex(blobs * X18_BLOB)}
    return {"method": "engine_getPayloadV6", "params": ["0x01"], "response": {"result": {"executionPayload": ep}}}


def test_first_payload_after_a_slot_is_read_from_the_chain_as_it_is():
    d = StubDevnet(sched=SCHED, blocks=[_x18_blk(1, 30), _x18_blk(2, 31), _x18_blk(3, 34, 8)])
    b, parent_slot = X18._first_after(d, 32)
    assert (b["slot"], parent_slot) == (34, 31)
    assert X18._first_after(d, 34) is None


def test_a_lost_slot_built_within_the_limit_is_timing():
    p31 = {"timestamp": hex(SCHED.slot_time(31))}
    d = StubDevnet(sched=SCHED, blocks=[_x18_blk(1, 31), _x18_blk(2, 34, 8)],
                   calls=[_x18_built(33, "0xp31", 8)], blocks_by_hash={"0xp31": p31})
    assert X18._lost_within_limit(d, range(33, 34)) == [33]


def test_a_lost_slot_built_above_the_limit_fails():
    p32 = {"timestamp": hex(SCHED.slot_time(32))}
    d = StubDevnet(sched=SCHED, blocks=[_x18_blk(1, 32), _x18_blk(2, 34, 4)],
                   calls=[_x18_built(33, "0xp32", 8)], blocks_by_hash={"0xp32": p32})
    with pytest.raises(S.Fail, match=r"slot 33 has no canonical payload.*1 slot\(s\) back\) carries 8 blobs, above the limit 4"):
        X18._lost_within_limit(d, [33])


def test_catch_up_waits_two_epochs_for_the_payload_after_t():
    assert X18._catch_up_wait(StubDevnet(sched=SCHED)) == 2 * SCHED.slots_per_epoch == 16


# ===========================================================================
# X23 (withdrawal-reserved-address): x23_skip_within_one_window
# ===========================================================================

X23 = S.load_task("withdrawal-reserved-address")
X23_FN = S.SCENARIOS["x23_skip_within_one_window"].fn


def _x23_ctx(payload_slots, head, balance=32 * 10**9, cursor=4, halted=False):
    blocks = [{"number": n + 1, "slot": sl, "block": {"withdrawals": []}} for n, sl in enumerate(payload_slots)]
    ctx = S.Ctx(StubDevnet(sched=SCHED, blocks=blocks, head=head), "withdrawal-reserved-address", halted=halted)
    st = {"next_withdrawal_validator_index": str(cursor), "validators": [{}] * 32, "balances": [str(balance)] * 32}
    ctx.state["debug_states"] = {sl: st for sl in range(0, head + 1)}
    return ctx


def test_no_post_fork_sweep_on_a_long_chain_fails():
    f = SCHED.benchfork_slot
    with pytest.raises(S.Fail, match=r"0 post-fork sweeps on a full parent in 24 slots.*payloads that make the sweeps are missing"):
        X23_FN(_x23_ctx(list(range(1, f)), head=f + 24))


def test_reserved_validators_without_excess_fail():
    f = SCHED.benchfork_slot
    with pytest.raises(S.Fail, match=r"reaching a reserved validator, 0 with excess: the reserved validators reached by the sweeps hold no excess"):
        X23_FN(_x23_ctx(list(range(1, f + 25)), head=f + 24))


def test_a_chain_not_yet_two_epochs_past_the_fork_is_inconclusive():
    f = SCHED.benchfork_slot
    with pytest.raises(S.Inconclusive, match="window not observed"):
        X23_FN(_x23_ctx(list(range(1, f)), head=f + 5))


def test_a_halted_chain_fails_even_when_short():
    f = SCHED.benchfork_slot
    with pytest.raises(S.Fail, match="halted=True"):
        X23_FN(_x23_ctx(list(range(1, f)), head=f + 5, halted=True))
