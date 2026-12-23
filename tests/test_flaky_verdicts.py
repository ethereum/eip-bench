"""The verdicts of the flaky checks fixed for #11, offline: each failure mode they target, reproduced exactly.

- x4: requests that never reach the chain on a chain that barely moves are Inconclusive (rescore), never a candidate
  0; requests included but not queued, or left out of 10+ blocks, stay the candidate's failure.
- fullnode Node: a transaction sent right after the forkchoice head changed waits for the pool to settle; later sends
  and forkchoice calls on the same head do not wait.
"""
import types

import pytest

from eip_bench.devnet import scenarios as S

X4 = S.load_task("cl-priced-exit-requests")


class FakeDevnet:
    def __init__(self, blocks_per_poll: int, receipts: dict):
        self.head, self.blocks_per_poll, self.receipts = 100, blocks_per_poll, receipts
        self.sched = types.SimpleNamespace(benchfork_slot=16)

    def head_slot(self):
        return 40

    def el_head(self):
        self.head += self.blocks_per_poll
        return self.head

    def el_rpc(self, method, *a, **k):
        assert method == "eth_getTransactionReceipt"
        return self.receipts.get(a[0])


@pytest.fixture
def x4(monkeypatch):
    """The x4 module with its chain readers faked: balances above 32 ETH, an empty pending queue, a fast clock."""
    clock = [0.0]
    monkeypatch.setattr(X4.time, "time", lambda: clock[0])
    monkeypatch.setattr(X4.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(X4, "observe", lambda ctx: {})
    monkeypatch.setattr(X4, "_validator", lambda d, i: {"balance": str(33 * 10**9)})
    monkeypatch.setattr(X4, "_fee", lambda d, c: 1)
    monkeypatch.setattr(X4, "next_nonce", lambda d, s: 0)
    monkeypatch.setattr(X4, "_pubkey", lambda d, i: b"\x00" * 48)
    monkeypatch.setattr(X4, "_queue_len", lambda d, state_id="head": 0)
    sent = []
    monkeypatch.setattr(X4, "_send", lambda d, c, data, value, nonce: sent.append(f"0x{nonce:064x}") or sent[-1])
    return sent


def _fill(d):
    ctx = S.Ctx(d, "cl-priced-exit-requests")
    return ctx, S.SCENARIOS["x4_partial_requests_fill_the_queue"].fn


def test_requests_never_included_on_a_stalled_chain_are_inconclusive(x4):
    ctx, fill = _fill(FakeDevnet(blocks_per_poll=0, receipts={}))        # the EL makes no block at all
    with pytest.raises(S.Inconclusive, match="0/12 requests included"):
        fill(ctx)
    assert ctx.state["x4_queue_unjudged"]
    for dependent in ("x4_old_fee_request_reverts_after_bumps", "x4_excess_follows_cl_queue"):
        with pytest.raises(S.Inconclusive, match="never reached the chain"):
            S.SCENARIOS[dependent].fn(ctx)
    from eip_bench.errors import HarnessError
    assert issubclass(S.Inconclusive, HarnessError)          # the host records it as a harness error: rescore, never a 0


def test_requests_included_but_never_queued_fail_the_candidate(x4):
    d = FakeDevnet(blocks_per_poll=0, receipts={})
    ctx, fill = _fill(d)
    d.receipts = {f"0x{k:064x}": {"status": "0x1"} for k in range(12)}     # every request mined and successful
    with pytest.raises(S.Fail, match=r"12/12 included, 12 succeeded"):
        fill(ctx)
    assert not ctx.state.get("x4_queue_unjudged")


def test_requests_left_out_of_many_blocks_fail_the_candidate(x4):
    ctx, fill = _fill(FakeDevnet(blocks_per_poll=12, receipts={}))       # 12 EL blocks during the wait, the requests never land
    with pytest.raises(S.Fail, match=r"0/12 included"):
        fill(ctx)


def test_a_full_queue_passes(x4, monkeypatch):
    monkeypatch.setattr(X4, "_queue_len", lambda d, state_id="head": 12)
    ctx, fill = _fill(FakeDevnet(blocks_per_poll=0, receipts={}))
    assert "pending partial withdrawals: 12" in fill(ctx)


# ---------------------------------------------------------------- full-node Node: the pool settles on a new head

def test_send_right_after_a_head_change_waits_for_the_pool(monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "eip_bench" / "fullnode"))
    import node as N
    clock, slept, calls = [100.0], [], []
    monkeypatch.setattr(N.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(N.time, "sleep", lambda s: (slept.append(round(s, 3)), clock.__setitem__(0, clock[0] + s)))
    n = object.__new__(N.Node)
    n.secret = b"\x00" * 32
    monkeypatch.setattr(n, "_call", lambda url, method, params, headers, timeout: calls.append(method) or "0xhash", raising=False)
    n.http = n.auth = "x"
    fcs = lambda h: {"headBlockHash": h, "safeBlockHash": h, "finalizedBlockHash": h}  # noqa: E731

    n.engine("engine_forkchoiceUpdatedV4", fcs("0xA"), None)          # new head at t=100
    clock[0] += 0.1
    assert n.send_raw("0x01") == ("0xhash", None) and slept == [0.4]  # sent 0.1 s later: waits the remaining 0.4 s
    assert n.send_raw("0x02") and slept == [0.4]                       # the pool has settled: no more waiting
    n.engine("engine_forkchoiceUpdatedV4", fcs("0xA"), {"timestamp": "0x1"})   # same head (build attributes): no reset
    assert n.send_raw("0x03") and slept == [0.4]
    n.engine("engine_forkchoiceUpdatedV4", fcs("0xB"), None)          # a new head again
    assert n.send_raw("0x04") and slept == [0.4, 0.5]
    clock[0] += 2
    n.engine("engine_getPayloadV6", "0xid")                           # other engine calls do not count
    assert n.send_raw("0x05") and slept == [0.4, 0.5]


def test_beacon_chain_moving_while_the_el_makes_no_block_fails_the_candidate(x4):
    class Stalled(FakeDevnet):          # the beacon chain goes on (24 slots per poll), the EL makes no block
        slot = 40

        def head_slot(self):
            self.slot += 24
            return self.slot

    ctx, fill = _fill(Stalled(blocks_per_poll=0, receipts={}))
    with pytest.raises(S.Fail, match="execution stalled"):
        fill(ctx)
