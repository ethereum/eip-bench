"""Shared pair lookups on a reorging or lagging node (2026-11-25): pair_transfers_across_fork read the block its receipt
named by number, got null after a reorg on a loaded host and failed with "TypeError: 'NoneType' object is not
subscriptable" (blob-limit-after-missed-payload claude-opus-4-8 G+L, finland at 1.3/CPU). The lookups now read the
receipt again until its block is canonical, by hash, or report what they saw."""
import pytest

from eip_bench.devnet import chain
from eip_bench.devnet import config as C
from eip_bench.devnet import scenarios as S

H1, H2 = "0x" + "a1" * 32, "0x" + "a2" * 32


class Dev:
    """Receipts and blocks that change from one call to the next (`receipts`: one per eth_getTransactionReceipt call,
    the last repeats; `canonical`: {number: [hash at call 1, call 2, ...]})."""

    def __init__(self, receipts, canonical, blocks):
        self.receipts, self.canonical, self.blocks = list(receipts), canonical, blocks
        self.sched = C.fork_schedule(0)

    def el_rpc(self, method, *a, port_key="el"):
        if method == "eth_getTransactionReceipt":
            return self.receipts.pop(0) if len(self.receipts) > 1 else self.receipts[0]
        if method == "eth_getBlockByHash":
            return self.blocks.get(a[0])
        if method == "eth_getBlockByNumber":
            seq = self.canonical.get(int(a[0], 16), [None])
            h = seq.pop(0) if len(seq) > 1 else seq[0]
            return self.blocks.get(h) if h else None
        raise AssertionError(method)

    def patience(self, seconds):
        outer = self

        class P:
            n, t0, heads, blocks, cap = 0, 0.0, 7, 10, float("inf")

            def over(self):
                P.n += 1
                return P.n > outer.max_polls
        return P()

    max_polls = 5

    def _check_alive(self):
        pass

    def el_head_or_none(self):
        return self.el_head()

    def progress_note(self, el0=None):
        from eip_bench.devnet.cluster import Devnet
        return Devnet.progress_note(self, el0)

    def el_head(self):
        return 9

    def head_slot(self):
        return 12


def _rcpt(h, n):
    return {"blockHash": h, "blockNumber": hex(n), "status": "0x1"}


def _blk(h, n, ts=100):
    return {"hash": h, "number": hex(n), "timestamp": hex(ts)}


def test_a_receipt_whose_block_was_reorged_out_is_read_again(monkeypatch):
    """The receipt first names block a1 at height 10; a reorg makes a2 the block at 10 (the transaction moved there)."""
    monkeypatch.setattr(chain.time, "sleep", lambda s: None)
    d = Dev([_rcpt(H1, 10), _rcpt(H2, 10)], {10: [H2]}, {H1: _blk(H1, 10), H2: _blk(H2, 10)})
    r, b = chain.canonical_receipt(d, "0x01")
    assert r["blockHash"] == H2 and b["hash"] == H2


def test_a_block_number_beyond_the_head_for_a_moment_is_asked_again(monkeypatch):
    """eth_getBlockByNumber answered null (the head moved below it), then the block came back."""
    monkeypatch.setattr(chain.time, "sleep", lambda s: None)
    d = Dev([_rcpt(H1, 10)], {10: [None, H1]}, {H1: _blk(H1, 10)})
    r, b = chain.canonical_receipt(d, "0x01")
    assert b["hash"] == H1


def test_a_receipt_that_never_settles_is_reported_not_a_type_error(monkeypatch):
    monkeypatch.setattr(chain.time, "sleep", lambda s: None)
    d = Dev([_rcpt(H1, 10)], {10: [None]}, {H1: _blk(H1, 10)})
    with pytest.raises(S.Fail, match="did not settle on the EL's canonical chain \\(canonical block at that height: None; EL head 9"):
        chain.canonical_receipt(d, "0x01")


def test_a_transaction_without_receipt_is_a_fail_not_a_devnet_error(monkeypatch):
    """No receipt within the budget (a halted chain: "error: DevnetError: no receipt for ..." with a traceback before)."""
    monkeypatch.setattr(chain.time, "sleep", lambda s: None)
    d = Dev([None], {}, {})
    with pytest.raises(S.Fail, match="transaction 0x01.. has no receipt after .*\\(7 new head blocks; EL head 9 \\(\\+0 since the wait "
                                     "began\\), beacon head slot 12\\)"):
        chain.canonical_receipt(d, "0x01")


def test_landing_checks_the_status_on_the_settled_receipt(monkeypatch):
    monkeypatch.setattr(chain.time, "sleep", lambda s: None)
    bad = {**_rcpt(H2, 10), "status": "0x0"}
    d = Dev([_rcpt(H1, 10), bad], {10: [H2]}, {H1: _blk(H1, 10), H2: _blk(H2, 10)})
    with pytest.raises(S.Fail, match="reverted"):
        chain.landing(d, "0x01")


def test_block_requests_waits_for_a_missing_block(monkeypatch):
    monkeypatch.setattr(chain.time, "sleep", lambda s: None)
    blk = {**_blk(H1, 10), "requestsHash": chain.requests_hash([])}
    d = Dev([_rcpt(H1, 10)], {10: [None, None, H1]}, {H1: blk})
    monkeypatch.setattr(chain, "new_payload_requests", lambda d: {H1: []})
    b, reqs = chain.block_requests(d, 10)
    assert b["hash"] == H1 and reqs == []
    d = Dev([_rcpt(H1, 10)], {10: [None]}, {})
    with pytest.raises(S.Fail, match="EL block 10 missing \\(EL head 9"):
        chain.block_requests(d, 10)


def test_sync_compares_the_two_els_until_they_agree(monkeypatch):
    """pair_sync_across_fork: geth1 reorged at the height geth2 just synced; a moment later both hold the same block."""
    from eip_bench.devnet import scenarios as sc
    monkeypatch.setattr(sc.time, "sleep", lambda s: None)
    seq = {"el": [H1, H2], "el2": [H2]}

    class D:
        sched = C.fork_schedule(0)

        def el_rpc(self, method, n, full, port_key="el"):
            q = seq[port_key]
            h = q.pop(0) if len(q) > 1 else q[0]
            return _blk(h, int(n, 16))
    b1, b2 = sc._same_block(D(), 20)
    assert b1["hash"] == b2["hash"] == H2
