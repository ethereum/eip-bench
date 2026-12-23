"""Medium pair rows whose scenarios crashed instead of giving a verdict (job 5 scan, 2026-11-25):
- StopIteration in the *_contract_installed_at_fork_block scenarios of eight tasks: a bare next() over the EL blocks
  when the EL held no block at or after the fork (its execution never passed it);
- KeyError: 'block' in deposit-refunds when a post-fork deposit transaction never landed;
- "error: DevnetError: no receipt for ..." with a traceback from every receipt wait: now a Fail with the chain's
  progress, and a wait that counts the EL's blocks, not only beacon blocks, before it gives up."""
import pytest

from eip_bench.devnet import chain
from eip_bench.devnet import cluster as dv
from eip_bench.devnet import config as C
from eip_bench.devnet import scenarios as S

SCHED = C.fork_schedule(0)


class P:
    """A Patience stub: over() from call `after` on; `blocks` slots of budget; hard cap `cap` (time.time() units)."""

    def __init__(self, after=0, blocks=10, cap=float("inf"), heads=10, seconds=24.0, t0=0.0):
        self.n, self.after, self.blocks, self.cap, self.t0, self.heads, self.seconds = 0, after, blocks, cap, t0, heads, seconds

    def over(self):
        self.n += 1
        return self.n > self.after


class EL:
    """el_head() answers the heads in turn (the last repeats)."""

    def __init__(self, *heads):
        self.seq = list(heads)

    def el_head(self):
        return self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]


# ------------------------------------------------------------------ receipt waits
@pytest.mark.parametrize("added,over", [(0, True),      # the EL added no block: execution stalled, nothing could include it
                                        (10, True),     # as many blocks as the budget holds slots, none with it
                                        (3, False)])    # fewer payloads than beacon blocks: a lagging EL, keep waiting
def test_receipt_wait_counts_the_els_blocks(added, over):
    assert dv.receipt_wait_over(EL(100 + added), P(), 100) is over


def test_receipt_wait_ends_at_the_hard_cap_and_before_its_patience_never():
    assert dv.receipt_wait_over(EL(103), P(cap=0.0), 100) is True
    assert dv.receipt_wait_over(EL(100), P(after=5), 100) is False


class Node:
    """A devnet whose EL never returns the receipt; EL head `el`, beacon head 40."""

    def __init__(self, el):
        self.el = EL(*el)
        self.sched = SCHED
        self.polls = 0

    def patience(self, seconds):
        return P(after=2)

    def el_rpc(self, method, *a, port_key="el"):
        assert method == "eth_getTransactionReceipt"
        self.polls += 1
        return None

    def el_head(self):
        return self.el.el_head()

    def head_slot(self):
        return 40

    def _check_alive(self):
        pass

    el_head_or_none = dv.Devnet.el_head_or_none
    progress_note = dv.Devnet.progress_note


def test_a_transaction_never_included_is_no_receipt_with_the_chains_progress(monkeypatch):
    monkeypatch.setattr(dv.time, "sleep", lambda s: None)
    n = Node([17])                                      # the EL never passed block 17 (execution stalled at the fork)
    with pytest.raises(dv.NoReceipt, match=r"no receipt for 0xab in \d+s \(10 new head blocks; EL head 17 \(\+0 since the wait "
                                           r"began\), beacon head slot 40\)"):
        dv.Devnet.wait_receipt(n, "0xab", 30)


def test_a_lagging_el_is_waited_for_until_it_has_added_the_budget(monkeypatch):
    monkeypatch.setattr(dv.time, "sleep", lambda s: None)
    n = Node([100, 101, 103, 106, 110])                 # 1, 3, 6, then 10 blocks added: given up only at 10
    with pytest.raises(dv.NoReceipt, match=r"\(\+10 since the wait began\)"):
        dv.Devnet.wait_receipt(n, "0xab", 30)
    assert n.polls == 6


def test_the_driver_reports_no_receipt_as_a_fail_without_traceback(monkeypatch):
    from eip_bench.devnet import driver
    sched = SCHED
    monkeypatch.setattr(dv.Devnet, "start", lambda self: setattr(self, "sched", sched) or self)
    monkeypatch.setattr(dv.Devnet, "stop", lambda self: None)
    monkeypatch.setattr(dv.Devnet, "wait_slot", lambda self, slot, timeout=300: 0)
    monkeypatch.setattr(dv.Devnet, "head_slot", lambda self, port_key="beacon": 40)
    monkeypatch.setattr(dv.Devnet, "current_slot", lambda self: 40)
    monkeypatch.setattr(dv.Devnet, "el_head", lambda self, port_key="el": 17)
    monkeypatch.setattr(dv.Devnet, "wait_finalized", lambda self, epoch, timeout=600: 0.0)
    monkeypatch.setattr(dv.Devnet, "finality", lambda self: {})
    monkeypatch.setattr(dv.Devnet, "logs", lambda self, role, tail=60: "")
    monkeypatch.setattr(driver.time, "sleep", lambda s: None)

    def post(ctx):
        raise dv.NoReceipt("no receipt for 0xab in 30s (10 new head blocks; EL head 17 (+0 since the wait began), beacon head slot 40)")
    res = driver.run("perpetual-exit-domain", "g", "p", scenario_list=[S.Scenario("a", post, phase=S.POST)])["scenarios"]["a"]
    assert res["pass"] is False and not res.get("harness_error")
    assert res["detail"].startswith("no receipt for 0xab") and "Traceback" not in res["detail"] and "error:" not in res["detail"]


# ------------------------------------------------------------------ first_fork_block
class Chain:
    """el_blocks() answers the block lists in turn (the last repeats); the beacon head and EL head are fixed."""

    def __init__(self, *lists):
        self.lists, self.sched = list(lists), SCHED

    def el_blocks(self):
        return self.lists.pop(0) if len(self.lists) > 1 else self.lists[0]

    def patience(self, seconds):
        return P(after=3)

    def el_head_or_none(self):
        return 15

    def progress_note(self, el0=None):
        return "EL head 15, beacon head slot 40"


def _b(n, slot):
    return {"number": n, "slot": slot, "timestamp": SCHED.slot_time(slot)}


class Ctx:
    def __init__(self, d, halted=False):
        self.d, self.halted, self.sched = d, halted, SCHED


def test_first_fork_block_is_read_from_the_chain(monkeypatch):
    monkeypatch.setattr(chain.time, "sleep", lambda s: None)
    fork = SCHED.benchfork_slot
    d = Chain([_b(14, fork - 1), _b(15, fork), _b(16, fork + 1)])
    assert chain.first_fork_block(Ctx(d))["number"] == 15


def test_first_fork_block_waits_for_a_lagging_el(monkeypatch):
    monkeypatch.setattr(chain.time, "sleep", lambda s: None)
    fork = SCHED.benchfork_slot
    pre = [_b(14, fork - 1)]
    d = Chain(pre, pre, pre + [_b(15, fork + 2)])
    assert chain.first_fork_block(Ctx(d))["slot"] == fork + 2


@pytest.mark.parametrize("halted", [False, True])
def test_no_block_after_the_fork_is_a_fail_not_stop_iteration(monkeypatch, halted):
    monkeypatch.setattr(chain.time, "sleep", lambda s: None)
    fork = SCHED.benchfork_slot
    d = Chain([_b(13, fork - 3), _b(14, fork - 1)])
    with pytest.raises(S.Fail, match=rf"the EL has no block at or after the fork \(slot {fork}\): its chain ends with block 14 at "
                                     rf"slot {fork - 1}"):
        chain.first_fork_block(Ctx(d, halted))


def test_first_fork_block_does_not_wait_out_a_halted_beacon_chain(monkeypatch):
    """No new beacon head in the whole budget: the chain halted, fail without waiting for the patience's hard cap."""
    monkeypatch.setattr(chain.time, "sleep", lambda s: None)
    fork = SCHED.benchfork_slot

    class Halted(Chain):
        def patience(self, seconds):
            return P(after=10**6, heads=0, seconds=seconds, t0=0.0)     # never over by itself; budget time long gone
    with pytest.raises(S.Fail, match=r"its chain ends with block 14 at slot 15, 0 new beacon head blocks later"):
        chain.first_fork_block(Ctx(Halted([_b(14, fork - 1)])))


@pytest.mark.parametrize("task", ["deposit-system-contract", "reward-address-split", "credential-rotation", "exit-lock-request",
                                  "el-slashing-reports", "sweep-threshold-request", "partial-consolidation-request",
                                  "batch-consolidation-request"])
def test_contract_installed_scenarios_fail_cleanly_without_a_fork_block(monkeypatch, task):
    monkeypatch.setattr(chain.time, "sleep", lambda s: None)
    S.load_task(task)
    name = next(n for n, sc in S.SCENARIOS.items() if n.endswith("contract_installed_at_fork_block")
                and sc.fn.__module__.endswith(task.replace("-", "_")))
    fork = SCHED.benchfork_slot
    d = Chain([_b(14, fork - 1)])
    with pytest.raises(S.Fail, match="the EL has no block at or after the fork"):
        S.SCENARIOS[name].fn(Ctx(d))


# ------------------------------------------------------------------ deposit-refunds
def test_deposit_refunds_reads_a_late_deposit_again_and_fails_on_one_that_never_landed():
    M = S.load_task("deposit-refunds")

    class D:
        def __init__(self, receipts):
            self.receipts = receipts

        def el_rpc(self, method, h):
            assert method == "eth_getTransactionReceipt"
            return self.receipts.get(h)

        def progress_note(self, el0=None):
            return "EL head 17, beacon head slot 40"

    class X:
        def __init__(self, d):
            self.d = d
    deps = {1: {"tx": "0x" + "01" * 32, "block": 20}, 2: {"tx": "0x" + "02" * 32}}
    late = D({"0x" + "02" * 32: {"status": "0x1", "blockNumber": hex(23)}})
    assert M._landed(X(late), deps)[2]["block"] == 23
    deps = {1: {"tx": "0x" + "01" * 32, "block": 20}, 2: {"tx": "0x" + "02" * 32}}
    with pytest.raises(S.Fail, match=r"post-fork deposit transactions never landed .*\(2, '0x0202020202020202\.\.', 'no receipt'\)"):
        M._landed(X(D({})), deps)
