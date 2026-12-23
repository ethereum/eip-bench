"""Pair rows that could never get a score (infra tail, 2026-11-22): a candidate client that died or stopped the chain is a
verdict, not a harness error; the driver's wall-clock cap covers its bounded phases."""
import pytest

from eip_bench.devnet import config as C
from eip_bench.devnet import scenarios as S


def _devnet(monkeypatch, *, heads, now=100, wait_slot=None):
    """Devnet stubs: head_slot() yields `heads` in turn (the last one repeats), the wall-clock slot is `now`."""
    from eip_bench.devnet import cluster as dv
    from eip_bench.devnet import driver
    sched = C.fork_schedule(0)
    seq = list(heads)
    monkeypatch.setattr(dv.Devnet, "start", lambda self: setattr(self, "sched", sched) or self)
    monkeypatch.setattr(dv.Devnet, "stop", lambda self: None)
    monkeypatch.setattr(dv.Devnet, "wait_slot", wait_slot or (lambda self, slot, timeout=300: 0))
    monkeypatch.setattr(dv.Devnet, "head_slot", lambda self, port_key="beacon": seq.pop(0) if len(seq) > 1 else seq[0])
    monkeypatch.setattr(dv.Devnet, "current_slot", lambda self: now)
    monkeypatch.setattr(dv.Devnet, "el_head", lambda self, port_key="el": 3)
    monkeypatch.setattr(dv.Devnet, "wait_finalized", lambda self, epoch, timeout=600: 0.0)
    monkeypatch.setattr(dv.Devnet, "finality", lambda self: {})
    monkeypatch.setattr(dv.Devnet, "logs", lambda self, role, tail=60: "")
    monkeypatch.setattr(driver.time, "sleep", lambda s: None)
    return dv, driver


def _inconclusive(name="s", phase=S.POST):
    def fn(ctx):
        raise S.Inconclusive("no post-fork committee yet")
    return S.Scenario(name, fn, phase=phase)


def test_inconclusive_on_a_stalled_chain_is_the_candidates_failure(monkeypatch):
    """compact-attester-slashings / ptc-equivocation-slashing / exit-cancellation rows: the scenario found nothing to
    judge because the head never left the fork boundary (head 15 at wall slot 40, not advancing)."""
    _, driver = _devnet(monkeypatch, heads=[15], now=40)
    res = driver.run("perpetual-exit-domain", "g", "p", scenario_list=[_inconclusive()])["scenarios"]["s"]
    assert res["pass"] is False and not res.get("harness_error")
    assert "the chain stalled" in res["detail"] and "head slot 15 at wall-clock slot 40" in res["detail"]


@pytest.mark.parametrize("heads,now", [([38], 40),          # within one epoch of the wall clock: a live chain
                                       ([15, 16], 40)])     # far behind but advancing (catching up after a pause)
def test_inconclusive_on_a_live_chain_stays_a_harness_error(monkeypatch, heads, now):
    _, driver = _devnet(monkeypatch, heads=heads, now=now)
    res = driver.run("perpetual-exit-domain", "g", "p", scenario_list=[_inconclusive()])["scenarios"]["s"]
    assert res["harness_error"] and res["detail"].startswith("Inconclusive")


def test_unanswering_node_is_not_judged_stalled(monkeypatch):
    dv, driver = _devnet(monkeypatch, heads=[15], now=40)

    def boom(self, port_key="beacon"):
        raise OSError("connection refused")
    monkeypatch.setattr(dv.Devnet, "head_slot", boom)
    assert driver.stalled(dv.Devnet.__new__(dv.Devnet)) is None


def test_dead_candidate_container_before_post_is_a_verdict_not_a_driver_crash(monkeypatch):
    """bal-commitment-in-bid / compact-attester-slashings / vested-proposer-rewards rows: the candidate Prysm panicked,
    the POST-phase slot wait raised DevnetError and the driver died (exit 1, "pair driver crashed": rescore, forever).
    Now the chain is halted and every scenario is still run and recorded (failing on the dead node)."""
    from eip_bench.devnet import cluster as dv

    def dead(self, slot, timeout=300):
        if slot <= C.fork_schedule(0).benchfork_slot:   # the start check (first PRE slot) still passes
            return 0
        raise dv.DevnetError("container eipbench-pair-x-beacon exited (code 2, oom=false)\npanic: runtime error")
    _, driver = _devnet(monkeypatch, heads=[15], now=20, wait_slot=dead)
    seen = []

    def post(ctx):
        seen.append(ctx.halted)
        raise dv.DevnetError("container eipbench-pair-x-beacon exited")
    out = driver.run("perpetual-exit-domain", "g", "p", scenario_list=[S.Scenario("a", post, phase=S.POST),
                                                    S.Scenario("b", lambda ctx: None, phase=S.SYNC)])
    assert seen == [True] and "panic" in out["meta"]["halt_error"]
    assert out["scenarios"]["a"]["pass"] is False and not out["scenarios"]["a"].get("harness_error")
    assert set(out["scenarios"]) == {"a", "b"}


def test_docker_failure_in_a_phase_wait_is_still_infra(monkeypatch):
    from eip_bench.devnet import cluster as dv

    def infra(self, slot, timeout=300):
        if slot <= C.fork_schedule(0).benchfork_slot:
            return 0
        raise dv.DevnetInfraError("docker inspect: daemon not answering")
    _, driver = _devnet(monkeypatch, heads=[15], now=20, wait_slot=infra)
    with pytest.raises(dv.DevnetInfraError):
        driver.run("perpetual-exit-domain", "g", "p", scenario_list=[S.Scenario("a", lambda ctx: None, phase=S.POST)])


def test_driver_cap_covers_the_sync_phase():
    from eip_bench.scorers.devnet import SYNC_WORST_S, driver_cap
    assert driver_cap(1200, ["pair_transfers_across_fork"]) == 1200 + 900
    assert driver_cap(1200, ["pair_transfers_across_fork", "pair_sync_across_fork"]) == 1200 + 900 + SYNC_WORST_S
    assert driver_cap(600, ["pair_sync_across_fork"], probe=True) == 1200
    # the old cap (timeout + 600) killed partial-consolidation-request drivers still inside their bounded waits
    assert driver_cap(1200, ["pair_sync_across_fork"]) > 1800 + SYNC_WORST_S - 600


class _DepD:
    """deposit-refunds: the head state's pending_deposits lacks the post-fork deposits; finality at `fin` epochs."""
    def __init__(self, fin, pending):
        self.fin, self.pending = fin, pending

    def beacon_api(self, path, **k):
        assert "debug/beacon/states/head" in path
        return {"data": {"slot": "40", "finalized_checkpoint": {"epoch": str(self.fin)}, "pending_deposits": self.pending,
                         "pending_deposit_sources": []}}

    def el_rpc(self, method, n, full):
        return {"timestamp": hex(int(n, 16) * 3)}        # genesis 0, 3 s slots: block n is at slot n

    def patience(self, s):
        class P:
            def over(self):
                return True
        return P()

    def _check_alive(self):
        pass


def _dep_ctx(fin, pending=()):
    S.load_task("deposit-refunds")
    ctx = S.Ctx(_DepD(fin, list(pending)), "deposit-refunds")
    ctx.d.sched = C.fork_schedule(0)
    ctx.state["deposit_refunds_post"] = {a: {"pubkey": f"0x{a:02x}", "amount": 1, "signature": "0x00", "block": 18 + a}
                                         for a in (1, 2, 3)}
    return ctx, S.SCENARIOS["deposit_refunds_pending_sources_recorded"].fn


def test_deposits_missing_from_the_queue_before_finality_fail():
    """deposit-refunds rows: deposits absent from pending_deposits while finality has not reached their slot were never
    queued (a deposit leaves the queue only once finalized), so that is the candidate's failure, not Inconclusive."""
    ctx, fn = _dep_ctx(fin=1)                            # finalized slot 8 < payload slots 19..21
    with pytest.raises(S.Fail, match="not in the head state's pending_deposits"):
        fn(ctx)


def test_deposits_gone_after_finality_passed_them_stay_inconclusive():
    ctx, fn = _dep_ctx(fin=4)                            # finalized slot 32 >= payload slots: may have been applied
    with pytest.raises(S.Inconclusive, match="applied already"):
        fn(ctx)


# ---------------------------------------------------------------- pair_sync_across_fork: a batch dropped at the fork

class _SyncAtForkD:
    """beacon1 finalized, chain of 60 blocks one per slot (3 s, genesis 0: block n at timestamp 3n); beacon2's head stays at
    slot 8 (range sync drops whole batches) while its EL validated the payloads up to `el2_upto`."""
    def __init__(self, el2_upto):
        self.el2_upto, self.restarts = el2_upto, 0

    def finality(self):
        return {"finalized": 10}

    def start_sync_pair(self):
        pass

    def start_sync_beacon(self, fresh=False):
        self.restarts += 1

    def head_slot(self, key="beacon"):
        return 60 if key == "beacon" else 8

    def el_head(self, key):
        return 7

    def _check_alive(self):
        pass

    def beacon_api(self, path, port_key=None):
        return {"data": {"connected": "1"}}

    def sync_logs(self, n):
        return "Unsupported fork"

    def el_rpc(self, method, *params, port_key="el"):
        def blk(n):
            return {"number": hex(n), "hash": f"0x{n:064x}", "timestamp": hex(3 * n)}
        if method == "eth_blockNumber":
            return hex(60)
        if method == "eth_getBlockByNumber":
            return blk(int(params[0], 16))
        if method == "eth_getBlockByHash":
            n = int(params[0], 16)
            return blk(n) if port_key == "el" or n <= self.el2_upto else None
        raise AssertionError(method)


def _sync_at_fork(el2_upto, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(S.time, "time", lambda: now[0])
    monkeypatch.setattr(S.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    ctx = S.Ctx(_SyncAtForkD(el2_upto), "x")
    ctx.d.sched = C.fork_schedule(0)        # BenchFork at slot 16, timestamp 48: block 16 is the first fork block
    return ctx, S.SCENARIOS["pair_sync_across_fork"].fn


def test_sync_batch_dropped_at_the_first_benchfork_payload_fails(monkeypatch):
    """el-bid-payment gpt-5.6-luna (replayed 2026-11-22): beacon2 head 8, its EL holds blocks up to 15 (the batch's
    pre-fork payloads) and refused block 16 (engine_newPayloadV5 for a BenchFork payload): the candidate pair cannot
    sync across the fork."""
    ctx, fn = _sync_at_fork(15, monkeypatch)
    with pytest.raises(S.Fail, match=r"up to the fork \(block 15\) but not the first BenchFork payload \(block 16\)"):
        fn(ctx)


@pytest.mark.parametrize("upto", [7, 12])   # Prysm's range sync never handed over the batch / stopped before the fork
def test_sync_stalled_before_the_fork_payloads_stays_inconclusive(monkeypatch, upto):
    ctx, fn = _sync_at_fork(upto, monkeypatch)
    with pytest.raises(S.Inconclusive, match="never synced past the Gloas slots"):
        fn(ctx)


def test_deposits_that_never_landed_fail():
    ctx, fn = _dep_ctx(fin=4)
    for dep in ctx.state["deposit_refunds_post"].values():
        dep.pop("block")                                  # no receipt: the chain stopped before including them
    with pytest.raises(S.Fail, match=r"\(1, None\)"):
        fn(ctx)


# ------------------------------------------------------------------ a node that stops answering (2026-11-25)
# Six geth+Lighthouse rows had no score: "pair driver crashed (exit 1)". The driver died in the POST-phase slot wait on a
# Beacon API read that timed out (TimeoutError from http.client, which urllib does not wrap): the candidate Lighthouse
# spun in a loop (coinbase-not-withdrawn gpt-5.6-luna: select_fee_recipient's search never returned), its container
# running at 100% CPU and its API answering nothing.
def _http_devnet(monkeypatch, outcomes):
    """A Devnet whose http_json yields `outcomes` in turn (an exception instance is raised); records the timeouts."""
    from eip_bench.devnet import cluster as dv
    seq, seen = list(outcomes), []

    def fake(url, payload=None, headers=None, timeout=20, method=None):
        seen.append(timeout)
        o = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(o, BaseException):
            raise o
        return o
    monkeypatch.setattr(dv, "http_json", fake)
    monkeypatch.setattr(dv.time, "sleep", lambda s: None)
    d = dv.Devnet.__new__(dv.Devnet)
    d.ports, d._ids = {"beacon": 1, "el": 2}, 0
    return dv, d, seen


def test_a_read_that_times_out_is_asked_again(monkeypatch):
    head = {"data": {"header": {"message": {"slot": "17"}}}}
    dv, d, seen = _http_devnet(monkeypatch, [TimeoutError("timed out"), ConnectionResetError("reset"), head])
    assert d.head_slot() == 17 and len(seen) == 3


def test_a_node_that_never_answers_is_unresponsive_not_a_crash(monkeypatch):
    dv, d, seen = _http_devnet(monkeypatch, [TimeoutError("timed out")])
    with pytest.raises(dv.NodeUnresponsive, match=r"headers/head: no answer from beacon \(3 attempts\): TimeoutError") as e:
        d.head_slot()
    assert isinstance(e.value, dv.DevnetError) and isinstance(e.value, OSError) and seen == [15, 15, 15]
    with pytest.raises(dv.NodeUnresponsive):            # known not to answer: one attempt, no retries
        d.beacon_api("/eth/v1/node/version", timeout=30)
    assert seen[3:] == [30]


def test_a_node_answers_again(monkeypatch):
    dv, d, seen = _http_devnet(monkeypatch, [TimeoutError("timed out")] * 3 + [{"ok": 1}, {"ok": 2}])
    with pytest.raises(dv.NodeUnresponsive):
        d.beacon_api("/x")
    assert d.beacon_api("/x") == {"ok": 1}              # one attempt; it answered, so the next one may retry again
    assert d.beacon_api("/x") == {"ok": 2} and len(seen) == 5


def test_writes_and_http_errors_are_not_retried(monkeypatch):
    import urllib.error
    dv, d, seen = _http_devnet(monkeypatch, [TimeoutError("timed out")])
    with pytest.raises(dv.NodeUnresponsive, match="eth_sendRawTransaction: no answer"):
        d.el_rpc("eth_sendRawTransaction", "0x00")
    with pytest.raises(dv.NodeUnresponsive, match="voluntary_exits: no answer from beacon: TimeoutError"):
        d.beacon_api("/eth/v1/beacon/pool/voluntary_exits", payload={"x": 1})
    assert len(seen) == 2
    err = urllib.error.HTTPError("u", 404, "nf", {}, None)
    err.read = lambda: b"not found"
    dv, d, seen = _http_devnet(monkeypatch, [err])
    with pytest.raises(dv.RPCError, match="404"):
        d.beacon_api("/eth/v1/beacon/headers/99")
    assert len(seen) == 1


def test_a_refused_connection_is_unresponsive_without_retries(monkeypatch):
    import urllib.error
    dv, d, seen = _http_devnet(monkeypatch, [urllib.error.URLError(ConnectionRefusedError(111, "refused"))])
    with pytest.raises(dv.NodeUnresponsive, match="ConnectionRefusedError"):
        d.el_rpc("eth_blockNumber")
    assert len(seen) == 1


def test_unanswering_node_in_the_post_wait_halts_the_chain(monkeypatch):
    from eip_bench.devnet import cluster as dv

    def hung(self, slot, timeout=300):
        if slot <= C.fork_schedule(0).benchfork_slot:
            return 0
        raise dv.NodeUnresponsive("Beacon API /eth/v1/beacon/headers/head: no answer from beacon (3 attempts): TimeoutError: timed out")
    _, driver = _devnet(monkeypatch, heads=[15], now=20, wait_slot=hung)
    seen = []

    def post(ctx):
        seen.append(ctx.halted)
        S.expect(not ctx.halted, "chain halted")
    out = driver.run("perpetual-exit-domain", "g", "p", scenario_list=[S.Scenario("a", post, phase=S.POST),
                                                    S.Scenario("b", lambda ctx: None, phase=S.SYNC)])
    assert seen == [True] and "no answer from beacon" in out["meta"]["halt_error"]
    a = out["scenarios"]["a"]
    assert a["pass"] is False and a["detail"] == "chain halted" and not a.get("harness_error")
    assert set(out["scenarios"]) == {"a", "b"}


STDERR = '''Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "/srv/eipbench/harness/src/eip_bench/devnet/driver.py", line 96, in run
    d.wait_slot(sched.benchfork_slot + 1)
  File "/srv/eipbench/harness/src/eip_bench/devnet/devnet.py", line 474, in wait_slot
    head = self.head_slot()
  File "/srv/eipbench/harness/src/eip_bench/devnet/devnet.py", line 449, in head_slot
    return int(self.beacon_api("/eth/v1/beacon/headers/head", port_key=port_key)["data"]["header"]["message"]["slot"])
  File "/srv/eipbench/harness/src/eip_bench/devnet/devnet.py", line 425, in beacon_api
    return http_json(f"http://127.0.0.1:{self.ports[port_key]}{path}", payload, timeout=timeout)
  File "/srv/eipbench/uv-python/cpython-3.12.16-linux-x86_64-gnu/lib/python3.12/http/client.py", line 343, in begin
    version, status, reason = self._read_status()
                              ^^^^^^^^^^^^^^^^^^^
  File "/srv/eipbench/uv-python/cpython-3.12.16-linux-x86_64-gnu/lib/python3.12/socket.py", line 720, in readinto
    return self._sock.recv_into(b)
           ^^^^^^^^^^^^^^^^^^^^^^^
TimeoutError: timed out
'''


def test_driver_crash_message_keeps_the_exception():
    """The stored error was the first 500 characters of "pair driver crashed ... before [...]: <stderr[-800:]>", which
    ended inside http/client.py: the exception line and the harness frames come first now."""
    from eip_bench.scorers.devnet import traceback_tail
    t = traceback_tail("noise\n" + STDERR)
    assert t.startswith("TimeoutError: timed out (at ")
    assert "beacon_api" in t and "wait_slot" in t and "driver.py:96 run" in t and "client.py" not in t
    msg = f"pair driver crashed (exit 1) before {['pair_transfers_across_fork', 'x20_fallback_when_recipient_withdrawn', 'x20_carried_list_decides_recipient', 'x20_geth_rejects_withdrawn_recipient_attributes', 'pair_finalizes_across_fork']}: {t}"
    assert "TimeoutError: timed out" in msg[:500]
    assert traceback_tail("docker: no such container") == "docker: no such container"


def test_finality_wait_on_a_node_that_does_not_answer_is_a_devnet_error(monkeypatch):
    """coinbase-not-withdrawn gpt-5.6-luna G+L on main: the FINAL-phase finality wait timed out and its message read the
    finality once more, which timed out too (TimeoutError: the driver died there)."""
    dv, d, seen = _http_devnet(monkeypatch, [TimeoutError("timed out")])
    d.sched = C.fork_schedule(0)
    monkeypatch.setattr(dv.Devnet, "_check_alive", lambda self: None)
    t = iter(range(0, 10**6, 50))
    monkeypatch.setattr(dv.time, "time", lambda: next(t))
    with pytest.raises(dv.DevnetError, match="finalized epoch 3 not reached in 100s: unavailable: NodeUnresponsive"):
        d.wait_finalized(3, timeout=100)


def test_finality_wait_gives_up_on_a_silent_node(monkeypatch):
    """A hung beacon node will not finalize: the FINAL-phase wait stops after a minute of no answers (the driver then
    marks the chain halted) instead of polling it until the driver's deadline."""
    dv, d, seen = _http_devnet(monkeypatch, [TimeoutError("timed out")])
    d.sched = C.fork_schedule(0)
    monkeypatch.setattr(dv.Devnet, "_check_alive", lambda self: None)
    t = iter(range(0, 10**6, 20))
    monkeypatch.setattr(dv.time, "time", lambda: next(t))
    with pytest.raises(dv.NodeUnresponsive):
        d.wait_finalized(3, timeout=3600)
    assert len(seen) < 10
