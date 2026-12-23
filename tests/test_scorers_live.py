"""Offline unit tests for scorers/live.py, SyncBox, CargoSlotBase, pair/builders.py, and pair/factories.py."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from conftest import make_raising

from eip_bench.devnet import builders, factories
from eip_bench.devnet import cluster as devnet
from eip_bench.devnet.scenarios import SCENARIOS, SYNC, Ctx, Fail
from eip_bench.errors import HarnessError
from eip_bench.scorers import cargo_cache as GC
from eip_bench.scorers import container as BOX
from eip_bench.scorers import live


def test_live_traceback_tail():
    tb = (
        "noise\nTraceback (most recent call last):\n"
        '  File "/repo/src/eip_bench/devnet/driver.py", line 96, in run\n    fn(ctx)\n'
        '  File "/repo/tasks/eip/cl/medium/foo/verifiers/pair.py", line 42, in _check\n    boom()\n'
        "RuntimeError: boom happened\n"
    )
    out = live.traceback_tail(tb)
    assert out.startswith("RuntimeError: boom happened")
    assert "pair.py:42 _check < driver.py:96 run" in out
    assert live.traceback_tail("plain stderr message", limit=10) == "rr message"


def test_live_run_driver_process_cleanup_on_success_and_timeout(tmp_path):
    cleaned, created = [], []

    def fake_mkstemp(prefix="", suffix=""):
        p = tmp_path / f"{prefix}out{len(created)}{suffix}"
        p.write_text("{}")
        created.append(p)
        return 0, str(p)

    def ok_run(cmd, **kw):
        Path(cmd[-1]).write_text(json.dumps({"case_a": {"pass": True}}))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    r, data = live.run_driver_process(
        lambda out: ["driver", str(out)],
        prefix="t-", timeout=5, timeout_msg="timed out",
        cleanup=lambda: cleaned.append("ok"), mkstemp=fake_mkstemp, run_group=ok_run,
    )
    assert r.returncode == 0 and data == {"case_a": {"pass": True}}
    assert not created[-1].exists() and cleaned == ["ok"]

    with pytest.raises(HarnessError, match="custom timeout"):
        live.run_driver_process(
            lambda out: ["driver", str(out)],
            prefix="t-", timeout=5, timeout_msg="custom timeout",
            cleanup=lambda: cleaned.append("timeout"),
            mkstemp=fake_mkstemp,
            run_group=make_raising(subprocess.TimeoutExpired(["driver"], 5)),
        )
    assert not created[-1].exists() and cleaned == ["ok", "timeout"]


def test_live_judge_and_cl_driver(tmp_path, monkeypatch):
    details = {"c1": {"pass": True}, "c2": {"pass": False}, "c3": {"pass": None, "not_applicable": True}, "_driver_error": "warn"}
    per, na, extra = live.judge_el_results(details, ["c1", "c2", "c3"], "img:1", "branch-x", "reth")
    assert per == {"c1": True, "c2": False} and na == ["c3"] and extra["driver_error"] == "warn"

    ok_proc = subprocess.CompletedProcess(["driver"], 0, "", "")
    p_details = {"s1": {"pass": True}, "s2": {"pass": False, "harness_error": True, "detail": "Inconclusive: no blocks"}}
    per_p, as_fail = live.judge_pair_results(p_details, ["s1", "s2"], ok_proc, fail_inconclusive={"s2"})
    assert per_p == {"s1": True, "s2": False} and "s2" in as_fail
    with pytest.raises(HarnessError, match="could not be judged"):
        live.judge_pair_results(p_details, ["s1", "s2"], ok_proc)
    with pytest.raises(HarnessError, match="pair driver crashed"):
        live.judge_pair_results({"s1": {"pass": True}}, ["s1", "s2"], subprocess.CompletedProcess(["d"], 1, "", "boom"))

    # load_verifier_module + exec_registered_cases
    mod_file = tmp_path / "verifier_sample.py"
    mod_file.write_text(
        "import fake_alias as A\n"
        "def _f(ctx): raise A.Fail('nope')\n"
        "def _h(ctx): raise A.HarnessError('boom')\n"
        "A.REG['ok'] = A.Case(lambda ctx: 'passed-msg')\n"
        "A.REG['fail'] = A.Case(_f)\n"
        "A.REG['infra'] = A.Case(_h)\n"
        "A.REG['err'] = A.Case(lambda ctx: 1 / 0)\n"
    )

    class _Fail(Exception):
        pass

    alias = SimpleNamespace(REG={}, Case=lambda fn: SimpleNamespace(fn=fn), Fail=_Fail, HarnessError=HarnessError)
    live.load_verifier_module(mod_file, "_test_verifier_sample", "fake_alias", alias)
    res = live.exec_registered_cases(alias.REG, ["ok", "fail", "infra", "err", "missing"], None, fail_exc=_Fail, item_label="scenario")
    assert res["ok"]["pass"] is True and res["fail"]["pass"] is False and not res["fail"].get("harness_error")
    assert res["infra"]["harness_error"] is True and "ZeroDivisionError" in res["err"]["detail"]
    assert res["missing"]["harness_error"] is True

    # run_cl_verifier_driver
    cleaned = []
    monkeypatch.setattr(
        live, "run_driver_process",
        lambda cmd_fn, *, cleanup, **kw: (cleanup(), (SimpleNamespace(returncode=0, stderr=""), {"scenarios": {"a": {"pass": True}, "b": {"pass": False}}}))[1],
    )
    per_c, _ = live.run_cl_verifier_driver("mfl", lambda out, rid: ["py", str(out), rid], ["a", "b"], prefix="mfl-", timeout=60, cleanup_fn=cleaned.append)
    assert per_c == {"a": True, "b": False} and len(cleaned) == 1


def test_sync_box_and_cargo_slot_base(tmp_path, monkeypatch):
    cmds = []

    def fake_run(argv, **kw):
        cmds.append(tuple(argv))
        return subprocess.CompletedProcess(argv, 0, b"hello" if len(argv) > 1 and argv[1] == "exec" else b"cid\n", b"")

    monkeypatch.setattr(BOX.subprocess, "run", fake_run)
    monkeypatch.setattr(BOX, "check_exec", lambda *a, **k: None)
    with BOX.SyncBox("img:1", workdir="/w", prefix="t-", cpus=4, memory="2g", mounts=["/a:/b:ro"]) as b:
        assert b.sh("echo hi", timeout=30) == (0, "hello")
    assert cmds[0][:7] == ("docker", "run", "-d", "--rm", "--init", "--network", "none")
    assert cmds[-1][:3] == ("docker", "rm", "-f")

    monkeypatch.delenv("TEST_SLOTS_ENV", raising=False)
    assert GC.compute_cargo_slots("TEST_SLOTS_ENV", "img", jobs=4, slot_mem_gb=10, reserve_gb=8, resources_fn=lambda _: (32, 68.0)) == 6
    monkeypatch.setenv("TEST_SLOTS_ENV", "3")
    assert GC.compute_cargo_slots("TEST_SLOTS_ENV", "img", jobs=4) == 3

    class _Pool(GC.CargoSlotBase):
        label = "test"
        def _files(self):
            return [tmp_path / "slot-0.lock"]

    with _Pool() as slot:
        assert slot.f is not None and (tmp_path / "slot-0.lock").exists()
    assert slot.f is None


def test_builders_bid_root_and_stop_sync_pair():
    assert builders.merkleize_progressive([]) == builders.ZERO
    base_bid = {
        "parent_block_hash": "0x" + "11" * 32, "parent_block_root": "0x" + "22" * 32,
        "block_hash": "0x" + "33" * 32, "prev_randao": "0x" + "44" * 32,
        "fee_recipient": "0x" + "55" * 20, "gas_limit": 60_000_000,
        "builder_index": 0, "slot": 12, "value": 1000, "execution_payment": 0,
        "blob_kzg_commitments": [], "execution_requests_root": builders.EMPTY_EXECUTION_REQUESTS_ROOT,
    }
    r0 = builders.bid_root(base_bid)
    r1 = builders.bid_root({**base_bid, "blob_kzg_commitments": [builders.G1_INFINITY]})
    assert len(r0) == 32 and r0 != r1
    assert builders.block_gas_limit(60_000_000, 70_000_000) == 60_000_000 + (60_000_000 // 1024 - 1)

    d = devnet.Devnet.__new__(devnet.Devnet)
    d.run, d.el, d.cl = "abc", SimpleNamespace(names=("el0", "el1")), SimpleNamespace(beacon_names=("beacon0", "beacon1"))
    d.containers = [d.name("beacon1"), d.name("el1"), d.name("el0")]
    d.ports = {"el": 1, "el2": 2, "auth2": 3, "beacon2": 4}
    calls = []
    with mock.patch.object(devnet, "docker", side_effect=lambda *a, **kw: calls.append(a)):
        d.stop_sync_pair()
    assert calls == [("rm", "-f", d.name("beacon1")), ("rm", "-f", d.name("el1"))]
    assert d.containers == [d.name("el0")] and d.ports == {"el": 1}


def test_factory_preserves_caller_module_and_clears_proxy():
    name = "_test_proxy_reject_tmp"
    SCENARIOS.pop(name, None)
    try:
        fn = factories.register_proxy_reject_new_payload(
            name, value="0x" + "ee" * 32, label="test root", timeout=0.05, check_not_imported=True, description="tmp",
        )
        assert fn.__module__ == __name__ and SCENARIOS[name].phase == SYNC and SCENARIOS[name].engine_proxy is True
        rules_log: list = []
        d = SimpleNamespace(sched=SimpleNamespace(), proxy_calls=lambda m: [], proxy_rules=rules_log.append, el_rpc=lambda *a: None)
        ticks = iter([0.0, 0.0, 100.0])
        with mock.patch("eip_bench.devnet.chain.time.time", side_effect=lambda: next(ticks, 100.0)), mock.patch("eip_bench.devnet.chain.time.sleep"):
            with pytest.raises(Fail, match="no engine_newPayloadV6 went through the proxy"):
                fn(Ctx(d=d, eip="test"))
        assert rules_log and rules_log[-1] == []

        rules_log.clear()
        hit = {"mutated": True, "params": [{"blockHash": "0x" + "aa" * 32}], "response": {"error": {"code": -32602, "message": "bad"}}}
        d2 = SimpleNamespace(sched=SimpleNamespace(), proxy_calls=lambda m: [hit] if rules_log else [], proxy_rules=rules_log.append, el_rpc=lambda *a: None)
        assert "error" in fn(Ctx(d=d2, eip="test")) and rules_log[-1] == []
    finally:
        SCENARIOS.pop(name, None)


def test_mnd_run_with_logs_preserves_infra_errors_and_cleanup_matches_driver_label(monkeypatch):
    from eip_bench.devnet.cluster import DevnetInfraError
    from eip_bench.scorers import multi_node_devnet as mnd

    net = mnd.MultiNodeDevnet.__new__(mnd.MultiNodeDevnet)
    net.nodes = []
    with pytest.raises(HarnessError, match="docker daemon died"):
        net.run_with_logs(make_raising(HarnessError("docker daemon died")))
    with pytest.raises(DevnetInfraError, match="genesis failed"):
        net.run_with_logs(make_raising(DevnetInfraError("genesis failed")))
    with pytest.raises(mnd.Fail, match="candidate mismatch"):
        net.run_with_logs(make_raising(mnd.Fail("candidate mismatch")))

    labels, removed_nets = [], []
    monkeypatch.setattr(mnd, "cleanup_docker_by_label", labels.append)
    monkeypatch.setattr(mnd, "docker", lambda *a, **k: "net-part-0\n" if "driver=drv42" in " ".join(a) else "")
    monkeypatch.setattr(mnd, "sh", lambda *a, **k: removed_nets.append(a))
    mnd.cleanup_mnd_run("drv42")
    assert labels == ["eipbench.mnd.driver=drv42", "eipbench.mnd.run=drv42"]
    assert ("docker", "network", "rm", "net-part-0") in removed_nets


def test_run_el_cli_marks_docker_and_harness_errors_as_harness_error(tmp_path):
    from eip_bench.fullnode.node import DockerError
    from eip_bench.scorers import verifier_helpers as vh

    out1 = tmp_path / "cons_infra.json"
    rc = vh.run_el_conservation_cli(
        {"c": make_raising(DockerError("daemon down"))},
        argv=["--image", "img", "--eels-src", "/e", "--check", "c", "--out", str(out1)],
    )
    assert rc == 1 and json.loads(out1.read_text()).get("harness_error") is True

    out2 = tmp_path / "cons_cand.json"
    vh.run_el_conservation_cli(
        {"c": make_raising(AssertionError("balance leak"))},
        argv=["--image", "img", "--eels-src", "/e", "--check", "c", "--out", str(out2)],
    )
    assert not json.loads(out2.read_text()).get("harness_error")

    out3 = tmp_path / "perf_infra.json"
    vh.run_el_perf_cli(
        {"p": make_raising(HarnessError("oom kill"))},
        argv=["--image", "img", "--check", "p", "--out", str(out3)],
    )
    assert json.loads(out3.read_text()).get("harness_error") is True
