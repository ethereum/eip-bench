"""Offline tests for pair devnet helpers: engine-proxy role flags, sync beacon flags, and Patience."""
from __future__ import annotations

from types import SimpleNamespace

import eip_bench.devnet.cluster as D
import eip_bench.devnet.config as C
import eip_bench.devnet.roles as R
from eip_bench.devnet.roles import LighthouseCL

# ---------------------------------------------------------------------------
# Engine proxy extra flags per CL role
# ---------------------------------------------------------------------------

def _proxy_args(cl, monkeypatch, tmp_path):
    runs = []
    d = D.Devnet.__new__(D.Devnet)
    d.w, d.el, d.cl = tmp_path, R.GethEL("geth:img"), cl
    monkeypatch.setattr(D, "docker", lambda *a, **k: "x86_64")
    monkeypatch.setattr(D, "engine_proxy_binary", lambda arch: tmp_path / "engine_proxy")
    monkeypatch.setattr(D.Devnet, "name", lambda self, role: f"eipbench-pair-x-{role}")
    monkeypatch.setattr(D.Devnet, "_run", lambda self, role, image, args, **kw: runs.append((role, args)))
    d._start_proxy()
    assert [r for r, _ in runs] == ["engproxy"]
    return runs[0][1]


def test_lighthouse_proxy_flags(monkeypatch, tmp_path):
    args = _proxy_args(LighthouseCL("lh:img"), monkeypatch, tmp_path)
    assert args[:6] == ["-listen", ":8551", "-upstream", "http://eipbench-pair-x-geth:8551", "-dir", "/pdir"]
    assert args[6:] == ["-restore-withdrawals", "-sticky-response-rewrites"]


def test_prysm_proxy_unchanged(monkeypatch, tmp_path):
    args = _proxy_args(R.PrysmCL("prysm:img"), monkeypatch, tmp_path)
    assert args == ["-listen", ":8551", "-upstream", "http://eipbench-pair-x-geth:8551", "-dir", "/pdir"]
    assert R.CLRole.proxy_flags == ()


# ---------------------------------------------------------------------------
# PrysmCL.start_sync & range-sync batch window alignment
# ---------------------------------------------------------------------------

def test_start_sync_beacon_fresh_and_first(monkeypatch):
    calls, runs = [], []
    d = D.Devnet.__new__(D.Devnet)
    d.w, d.net, d.params = "/tmp/w", "netx", C.ForkParams()
    d.el, d.cl = R.GethEL("geth:img"), R.PrysmCL("prysm:img")
    monkeypatch.setattr(D, "docker", lambda *a, **k: calls.append(a) or "10.0.0.2\n")
    monkeypatch.setattr(D.Devnet, "name", lambda self, role: f"eipbench-pair-x-{role}")
    monkeypatch.setattr(D.Devnet, "logs", lambda self, role, n: "... peer id of 16Uiu2HAmTest ...")
    monkeypatch.setattr(D.Devnet, "run_container", lambda self, role, image, args, **kw: runs.append((role, image, args, kw)))
    d.start_sync_beacon()
    d.start_sync_beacon(fresh=True)
    assert [r[0] for r in runs] == ["beacon2", "beacon2"] and runs[0][1] == "prysm:img"
    assert "--execution-endpoint=http://eipbench-pair-x-geth2:8551" in runs[0][2]
    assert any("--peer=/ip4/10.0.0.2/tcp/13000/p2p/16Uiu2HAmTest" in a for a in runs[0][2])
    assert runs[0][3]["mounts"] == ["/tmp/w:/w:ro"] and runs[0][3]["ports"] == {3500: "beacon2"}
    assert ("rm", "-f", "eipbench-pair-x-beacon2") in calls
    assert "--block-batch-limit=8" in runs[0][2] and "--block-batch-limit=8" in runs[1][2]
    assert f"--block-batch-limit-burst-factor={R.PrysmCL.SYNC_BURST_FACTOR}" in runs[0][2]


def test_beacon1_serves_a_fast_syncing_peer(monkeypatch):
    runs = []
    d = D.Devnet.__new__(D.Devnet)
    d.w = "/tmp/w"
    monkeypatch.setattr(D.Devnet, "name", lambda self, role: f"eipbench-pair-x-{role}")
    monkeypatch.setattr(D.Devnet, "run_container", lambda self, role, image, args, **kw: runs.append((role, args)))
    R.PrysmCL("prysm:img").start(d, "http://geth:8551")
    beacon = dict(runs)["beacon"]
    assert "--block-batch-limit-burst-factor=64" in beacon and "--data-column-batch-limit-burst-factor=64" in beacon


def test_sync_windows_never_cross_the_gloas_fork():
    for p in (C.ForkParams(), C.ForkParams(gloas_epoch=2, benchfork_epoch=3), C.ForkParams(slots_per_epoch=32)):
        d = D.Devnet.__new__(D.Devnet)
        d.params = p
        flag = next(f for f in R.PrysmCL("img").sync_batch_flags(d) if f.startswith("--block-batch-limit="))
        limit = int(flag.split("=")[1])
        gloas_slot = p.gloas_epoch * p.slots_per_epoch
        assert not any(k * limit < gloas_slot < (k + 1) * limit for k in range(gloas_slot // limit + 1))


# ---------------------------------------------------------------------------
# Devnet.patience (chain-progress-aware timeout)
# ---------------------------------------------------------------------------

def _fake_patience_dev(heads, monkeypatch, spslot=2):
    clock = SimpleNamespace(t=1000.0)
    monkeypatch.setattr(D.time, "time", lambda: clock.t)
    it = iter(heads)
    d = SimpleNamespace(sched=SimpleNamespace(seconds_per_slot=spslot), head_slot=lambda: next(it))
    return d, clock


def test_not_over_until_blocks_seen(monkeypatch):
    d, clock = _fake_patience_dev([10, 10, 11, 11, 11, 12, 13, 13], monkeypatch)
    p = D.Patience(d, 6)
    clock.t += 1
    assert not p.over()
    clock.t += 10
    assert not p.over() and not p.over() and not p.over() and not p.over()
    assert p.over()


def test_cap_ends_a_stalled_chain(monkeypatch):
    d, clock = _fake_patience_dev([5] * 10, monkeypatch)
    p = D.Patience(d, 10)
    clock.t += 11
    assert not p.over()
    clock.t += 4 * 10 + 60
    assert p.over()


def test_wall_budget_first(monkeypatch):
    d, clock = _fake_patience_dev([1, 2, 3, 4, 5, 6], monkeypatch)
    p = D.Patience(d, 4)
    assert not p.over() and not p.over()
    clock.t += 5
    assert p.over()


# ---------------------------------------------------------------------------
# Pair shared helpers: blobs, chain proxy/engine, validator_requests, slashing, missed_slots
# ---------------------------------------------------------------------------

def test_pair_chain_blobs_requests_and_slashing(monkeypatch):
    import hashlib

    import pytest

    from eip_bench.devnet import blobs as BL
    from eip_bench.devnet import chain as CH
    from eip_bench.devnet import scenarios as SC
    from eip_bench.devnet import slashing as SL
    from eip_bench.devnet import validator_requests as VR

    # missed_slots queries each slot once
    d_ms = D.Devnet(R.GethEL("-"), R.PrysmCL("-"))
    seen_paths = []

    def _fake_ba(path, *a, **k):
        seen_paths.append(path)
        if path.endswith("/2"):
            raise D.RPCError(path, {"code": 404, "message": "nf"})
        return {"data": {"header": {"message": {"slot": path.rsplit("/", 1)[1]}}}}

    monkeypatch.setattr(d_ms, "beacon_api", _fake_ba)
    assert d_ms.missed_slots(1, 3) == [2] and len(seen_paths) == 3

    # blobs + parse_execution_requests + post_exit_epoch
    com = b"\xab" * 48
    vh = BL.versioned_hash_of_commitment(com)
    assert vh == b"\x01" + hashlib.sha256(com).digest()[1:] == BL.versioned_hash_of_commitment("0x" + com.hex())
    w1 = VR.withdrawal_request("0x" + "aa" * 20, b"\x22" * 48, 1234)
    c1 = VR.consolidation_request("0x" + "cc" * 20, b"\x44" * 20 + b"\x55" * 28, b"\x66" * 48)
    assert VR.parse_execution_requests(["0x00" + ("11" * 192), "0x01" + w1.hex(), "0x02" + c1.hex()]) == [
        (0, b"\x11" * 192), (1, w1), (2, c1),
    ]
    assert SL.post_exit_epoch(SimpleNamespace(beacon_api=lambda p: {"data": {"validator": {"exit_epoch": str(SL.FAR_FUTURE_EPOCH)}}}), 0) is None
    assert SL.post_exit_epoch(SimpleNamespace(beacon_api=lambda p: {"data": {"validator": {"exit_epoch": "7"}}}), 0) == 7

    # proxy_session clears even on error; engine_fcu_probe + build_side_payload
    rule_log: list = []
    d_p = SimpleNamespace(
        proxy_rules=lambda r: rule_log.append(list(r)),
        proxy_calls=lambda m=None: [
            {"seq": 1, "method": "engine_forkchoiceUpdatedV4", "params": [{}, {"slotNumber": "0x5"}]},
            {"seq": 2, "method": "engine_getPayloadV6", "params": ["0x01"]},
        ],
        engine=lambda m, *p: {"executionPayload": {"blockHash": "0xabc"}} if m == "engine_getPayloadV6"
        else {"payloadStatus": {"status": "VALID"}, "payloadId": "0x99"},
    )
    with pytest.raises(RuntimeError):
        with CH.proxy_session(d_p, [{"id": "r1"}]):
            raise RuntimeError("boom")
    assert rule_log == [[{"id": "r1"}], []]
    how, r, env = CH.build_side_payload(d_p, "0xhead", {"timestamp": "0x11"}, settle_s=0)
    assert how is None and r["payloadId"] == "0x99" and env["executionPayload"]["blockHash"] == "0xabc"

    # wait_head_past fails on a chain stuck at the fork and succeeds once past
    sched = C.fork_schedule(0)
    clock = {"t": sched.slot_time(sched.benchfork_slot + 3) + 1}
    monkeypatch.setattr(SL.time, "time", lambda: clock["t"])
    monkeypatch.setattr(SL.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + max(s, 0.01)))

    def _wh_ctx(heads):
        seq = list(heads)
        dev = SimpleNamespace(
            sched=sched,
            head_slot=lambda: seq.pop(0) if len(seq) > 1 else seq[0],
            current_slot=lambda: int((clock["t"] - sched.genesis_time) // sched.seconds_per_slot),
            _check_alive=lambda: None,
        )
        return SimpleNamespace(d=dev, sched=sched, state={})

    with pytest.raises(SC.Fail, match="did not advance past slot"):
        SL.wait_head_past(_wh_ctx([15]), sched.benchfork_slot + 1)
    clock["t"] = sched.slot_time(sched.benchfork_slot + 3) + 1
    assert SL.wait_head_past(_wh_ctx([15, 16, 19]), sched.benchfork_slot + 1) == 19


def test_no_missed_slots_load_tolerance_and_sync_gloas_stall(monkeypatch):
    import pytest

    from eip_bench.devnet import scenarios as SC

    def _no_missed(missed, load):
        d = SimpleNamespace(
            head_slot=lambda key="beacon": 60,
            missed_slots=lambda a, b: [s for s in missed if a <= s <= b],
            get_payload=lambda slot: {},
            sched=SimpleNamespace(benchfork_slot=16, slots_per_epoch=8),
        )
        monkeypatch.setattr(SC, "host_load", lambda: load)
        return SC.SCENARIOS["pair_no_missed_slots_post_fork"].fn(SC.Ctx(d, "x"))

    with pytest.raises(SC.Fail, match="host load 0.20"):
        _no_missed([20, 27, 33, 41], 0.2)
    assert "tolerated on a host loaded 35.00" in _no_missed([20, 27, 33, 41, 42, 50], 35.0)
    with pytest.raises(SC.Fail, match="longest run of bad slots 8"):
        _no_missed(list(range(30, 38)), 35.0)

    now = [1000.0]
    monkeypatch.setattr(SC.time, "time", lambda: now[0])
    monkeypatch.setattr(SC.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))

    def _run_sync(stuck_at):
        d = SimpleNamespace(
            sched=SimpleNamespace(benchfork_slot=16, benchfork_epoch=2),
            finality=lambda: {"finalized": 10},
            start_sync_pair=lambda: None,
            start_sync_beacon=lambda fresh=False: None,
            head_slot=lambda key="beacon": 60 if key == "beacon" else stuck_at,
            el_head=lambda key: stuck_at - 1,
            _check_alive=lambda: None,
            beacon_api=lambda path, port_key=None: {"data": {"connected": "1"}},
            sync_logs=lambda n: "",
        )
        return SC.SCENARIOS["pair_sync_across_fork"].fn(SC.Ctx(d, "x"))

    with pytest.raises(SC.Inconclusive, match="never synced past the Gloas slots"):
        _run_sync(8)
    with pytest.raises(SC.Fail, match="second pair did not sync"):
        _run_sync(20)



def test_host_load_is_the_docker_hosts_when_it_is_busier(monkeypatch):
    """Under Colima the devnet runs in a VM whose load os.getloadavg() on the Mac does not see (2026-11-30: studio's VM
    at ~1.1 per CPU, the Mac at 0.67-0.96): host_load is the larger of the two, read inside a running container."""
    import os
    import subprocess

    from eip_bench.devnet import scenarios as SC
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv[1:])
        out = {"info": "34", "ps": "c1\nc2", "exec": "40.80 37.40 30.00 9/4240 1"}[argv[1]]
        return SimpleNamespace(stdout=out, returncode=0)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(os, "getloadavg", lambda: (24.0, 27.0, 20.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 36)
    assert abs(SC.docker_host_load() - 40.80 / 34) < 1e-9
    assert abs(SC.host_load() - 40.80 / 34) < 1e-9                 # the VM's 1.2, not the Mac's 0.75
    assert ["exec", "c1", "cat", "/proc/loadavg"] in calls

    def no_docker(argv, **kw):
        raise FileNotFoundError("docker")
    monkeypatch.setattr(subprocess, "run", no_docker)
    assert SC.docker_host_load() == 0.0
    assert abs(SC.host_load() - 27.0 / 36) < 1e-9                  # this machine's load when the daemon's is unknown
