"""Unit tests for the Large-bucket #105 plugins, prompts, subsystem telemetry and scorers (offline, no Docker)."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import make_fake_evm, make_raising
from inspect_ai.util import Store

import eip_bench.plugins.builtin as B
import eip_bench.runtime.attempt as at
from eip_bench.errors import HarnessError
from eip_bench.plugins.protocol import DEADLINES_S, load_plugins, store_set
from eip_bench.reporting.headline import LARGE_EL_PLUGINS, headline_v2, row_from_sample
from eip_bench.reporting.report import row_line
from eip_bench.reporting.summary import counts, infra_components, summarize
from eip_bench.scorers import byzantine_security as BS
from eip_bench.scorers import diff_fuzz as DF
from eip_bench.scorers import perf_scale as PS


def test_large_prompt_includes_production_ddos_bugfree_and_timeout(tmp_path):
    """Large tasks receive the explicit DDoS-free / bug-free / production-ready clause and dynamic time limit;
    Small/Medium prompts stay identical."""
    vis = tmp_path / "vis"
    vis.mkdir()
    small_p = at.make_prompt("access-list-cap", tmp_path, ("el",), vis)
    assert "DDoS/DoS-free" not in small_p
    assert "You have up to 3 hours." in small_p

    large_p = at.make_prompt("blake3-state-root", tmp_path, ("el",), vis, timeout_s=18000)
    assert "DDoS/DoS-free" in large_p
    assert "bug-free" in large_p
    assert "production-ready" in large_p
    assert "prestateTracer" in large_p and "erc7562Tracer" in large_p
    assert "re-review your entire diff" in large_p
    assert "absence of DoS/DDoS vectors and absence of panic paths" in large_p
    assert "You have up to 5 hours." in large_p

    large_pair_p = at.make_prompt("request-outcome-receipts", tmp_path, ("el", "cl"), vis, timeout_s=21600)
    assert "DDoS/DoS-free" in large_pair_p
    assert "bug-free" in large_pair_p
    assert "production-ready" in large_pair_p
    assert "You have up to 6 hours." in large_pair_p


def test_a_large_task_without_an_el_layer_gets_the_cl_production_clause(tmp_path):
    """L3 (#335): a CL-only Large task gets the consensus-layer clause (it got the EL one, whose JSON-RPC, tracer and BAL
    demands no CL task tests). A Large task with an EL layer keeps the EL clause, on every client pair."""
    from eip_bench import clients as C
    from eip_bench import config
    vis = tmp_path / "vis"
    vis.mkdir()
    cl_only = sorted(t for t in config.all_tasks() if config.task_bucket(t) == "large" and config.task_layers(t) == ("cl",))
    assert len(cl_only) >= 15
    for clients in (C.DEFAULT, C.select("reth", "lighthouse")):
        p = at.make_prompt(cl_only[0], tmp_path, ("cl",), vis, clients)
        assert at.LARGE_PRODUCTION_CLAUSE_CL in p and at.LARGE_PRODUCTION_CLAUSE not in p
        assert "eth_estimateGas" not in p and "prestateTracer" not in p and "Beacon API endpoints" in p
        for task, layers in (("blake3-state-root", ("el",)), ("request-outcome-receipts", ("el", "cl"))):
            q = at.make_prompt(task, tmp_path, layers, vis, clients)
            assert at.LARGE_PRODUCTION_CLAUSE in q and at.LARGE_PRODUCTION_CLAUSE_CL not in q
    assert "DDoS/DoS-free" not in at.make_prompt("attester-seed-lookback", tmp_path, ("cl",), vis)


def test_deadlines_and_registry_cover_new_large_plugins():
    reg = load_plugins()
    for name in LARGE_EL_PLUGINS:
        assert name in reg and reg[name].default
        assert name in DEADLINES_S and DEADLINES_S[name] >= 3 * 3600


def test_headline_v2_subsystem_scores_and_summary_for_large_plugins():
    """Large tasks with opt-in #105 plugins feed cleanly into headline_v2, subsystem_scores, fixed totals, and solved."""
    totals = {"toy-large": {
        "direct": 100, "hive": 50, "fullnode": 10, "rpc": 5, "resource": 3, "attacks": 4,
        "diff_fuzz": 32, "perf_scale": 6, "byzantine_security": 6,
    }}
    perfect = {
        "task": "toy-large", "layers": ["el"],
        "direct": [100, 100], "hive": {"score": 1.0, "passed": 50, "total": 50},
        "fullnode": {"score": 1.0, "n": 10, "passed": 10},
        "rpc": {"score": 1.0, "n": 5, "passed": 5},
        "resource": {"score": 1.0, "n": 3, "passed": 3},
        "attacks": {"score": 1.0, "n": 4, "passed": 4},
        "diff_fuzz": {"score": 1.0, "n": 32, "passed": 32, "cases_passed": 10240, "cases_total": 10240},
        "perf_scale": {"score": 1.0, "n": 6, "passed": 6},
        "byzantine_security": {"score": 1.0, "n": 6, "passed": 6},
    }
    headline_v2(perfect)
    assert perfect["score"] == 1.0
    assert perfect["score_conformance"] == 1.0
    assert perfect["subsystem_scores"]["diff_fuzz"] == 1.0
    assert perfect["subsystem_scores"]["perf_scale"] == 1.0
    assert perfect["subsystem_scores"]["byzantine_security"] == 1.0
    assert summarize([perfect], totals)["solved"] == 1
    assert "diff_fuzz 1.000" in row_line(perfect)

    # One failing fuzz bucket must prevent solved=True and lower score cleanly.
    partial = {**perfect, "diff_fuzz": {"score": 0.969, "n": 32, "passed": 31, "failed": ["rv64m_div"]}}
    partial.pop("score", None)
    partial.pop("score_conformance", None)
    partial.pop("subsystem_scores", None)
    headline_v2(partial)
    assert partial["score"] < 1.0
    assert partial["subsystem_scores"]["diff_fuzz"] == 0.969
    assert counts(partial, totals)["diff_fuzz"] == (31, 32)
    assert summarize([partial], totals)["solved"] == 0

    # A missing Large component => infra_components flags it (never silent 0).
    missing = {k: v for k, v in perfect.items() if k != "perf_scale"}
    assert "perf_scale" in infra_components(missing, totals)


def test_large_plugins_inert_on_existing_small_task(tmp_path):
    """On Small/Medium tasks without Large components in tests.json, all 4 new plugins return None."""
    reg = load_plugins()
    state = SimpleNamespace(store=Store(), metadata={"task": "access-list-cap"})
    store_set(state, "run", str(tmp_path))
    for name in LARGE_EL_PLUGINS:
        assert asyncio.run(reg[name].factory()(state, None)) is None


def test_diff_fuzz_bucket_scoring_offline(tmp_path, monkeypatch):
    """Offline test of diff_fuzz statetest+blocktest scoring, private seed fingerprint (no raw leak), and case-count check."""
    task_d = tmp_path / "task"
    task_d.mkdir()
    (task_d / "diff_fuzz.json").write_text(json.dumps({
        "task": "toy", "eels_tree": "main", "seed_default": "deadbeef",
        "buckets": [{"bucket": "b_pass"}, {"bucket": "b_block", "kind": "blocktest"}, {"bucket": "b_fail"}],
    }))
    cdir = tmp_path / "corpus"
    cdir.mkdir(parents=True)
    (cdir / "b_pass.json").write_text(json.dumps({"case_ok_1": {}, "case_ok_2": {}}))
    (cdir / "b_block.json").write_text(json.dumps({"blk_ok_1": {"blocks": [{}]}}))
    (cdir / "b_fail.json").write_text(json.dumps({"case_ok_3": {}, "case_bad_4": {}}))
    secret_seed = "super-secret-host-seed-999"
    (cdir / "manifest.json").write_text(json.dumps({
        "seed_fingerprint": DF.seed_fingerprint(secret_seed),
        "buckets": {
            "b_pass": {"file": "b_pass.json", "cases": 2},
            "b_block": {"file": "b_block.json", "cases": 1},
            "b_fail": {"file": "b_fail.json", "cases": 2},
        },
    }))
    fake_evm = make_fake_evm(
        tmp_path,
        "import json, sys\n"
        "subcmd, path = sys.argv[1], sys.argv[2]\n"
        "d = json.load(open(path))\n"
        "want_sub = 'blocktest' if any('blocks' in v for v in d.values()) else 'statetest'\n"
        "assert subcmd == want_sub, (subcmd, want_sub)\n"
        "out = [{'name': k, 'pass': 'bad' not in k, 'fork': 'BenchFork'} for k in d]\n"
        "print(json.dumps(out))\n",
    )
    monkeypatch.setattr(DF, "task_dir", lambda t: task_d)

    res = DF.score_diff_fuzz(None, "toy", evm=fake_evm, image=None, corpus=cdir)
    assert res.buckets_passed == 2 and res.buckets_total == 3 and res.score == 0.667
    assert res.cases_passed == 4 and res.cases_total == 5
    assert res.per_bucket["b_pass"].ok and res.per_bucket["b_block"].ok and not res.per_bucket["b_fail"].ok
    assert res.per_bucket["b_fail"].failed_cases == ["case_bad_4"]
    assert res.extra.get("seed_fingerprint") == DF.seed_fingerprint(secret_seed)
    assert "seed" not in res.extra and secret_seed not in json.dumps(res.extra)

    # Private seed creation (0600) works without leaking or reusing default seed
    monkeypatch.setattr(DF, "WORK", tmp_path)
    monkeypatch.setattr(DF, "task_name", lambda t: t)
    s1 = DF.fuzz_seed("toy", create_private=True)
    s2 = DF.fuzz_seed("toy", create_private=True)
    assert s1 == s2 and len(s1) == 32 and s1 != "deadbeef"
    assert ((tmp_path / "private" / "toy" / "fuzz_seed").stat().st_mode & 0o777) == 0o600

    # Manifest case-count tamper check must raise HarnessError
    (cdir / "b_pass.json").write_text(json.dumps({"case_ok_1": {}}))
    with pytest.raises(HarnessError, match="manifest expects 2 cases"):
        DF.score_diff_fuzz(None, "toy", evm=fake_evm, image=None, corpus=cdir)


def test_perf_scale_race_detection_and_conservation_audit():
    assert PS.has_data_race("==================\nWARNING: DATA RACE\nWrite at 0x00c0001")
    assert not PS.has_data_race("ok  github.com/ethereum/go-ethereum/core/vm 1.234s")

    pre = {"0xaaa": 10_000, "0xbbb": 5_000, "0xcoinbase": 0}
    ok, _ = BS.audit_eth_conservation(pre, [
        {"number": 1, "gas_used": 100, "base_fee_per_gas": 7, "withdrawals_wei": 0,
         "balances": {"0xaaa": 8_000, "0xbbb": 6_000, "0xcoinbase": 300}},
    ])
    assert ok

    # 1-wei leak must be caught immediately!
    bad_ok, msg = BS.audit_eth_conservation(pre, [
        {"number": 1, "gas_used": 100, "base_fee_per_gas": 7, "withdrawals_wei": 0,
         "balances": {"0xaaa": 8_000, "0xbbb": 6_001, "0xcoinbase": 300}},
    ])
    assert not bad_ok and "+1 wei" in msg


def test_race_node_records_a_data_race_and_the_workload_decides(tmp_path, monkeypatch):
    """H5 (#316): only geth's node runs with a race detector (perf_scale's -race build), so a data race it reports is
    recorded on the race_node check (metrics race, race_scored false, the report in the detail) and the workload's own
    verdict decides, as on Reth and Nethermind."""
    import eip_bench.scorers.fullnode as FN
    import eip_bench.scorers.live as LV
    (tmp_path / "verifiers").mkdir()
    (tmp_path / "verifiers" / "perf_scale.py").write_text("")
    monkeypatch.setattr(PS, "task_dir", lambda t: tmp_path)
    monkeypatch.setattr(PS, "build_race_geth", lambda st: tmp_path / "geth-race")
    monkeypatch.setattr(FN, "eels_src", lambda branch: tmp_path / "eels")
    report = "==================\nWARNING: DATA RACE\nWrite at 0x00c0001a2b40 by goroutine 77:\n  core.(*Pool).add()\n"
    res, cmds = {}, []

    def fake_driver(cmd_fn, **kw):
        cmds.append(cmd_fn(tmp_path / "out.json"))
        return SimpleNamespace(returncode=0, stderr=""), dict(res)

    monkeypatch.setattr(LV, "run_driver_process", fake_driver)
    check = {"name": "concurrent_rpc_race", "kind": "race_node"}

    # the workload passed and geth's -race build reported a race: the check passes, with the race on record
    res.update({"pass": True, "detail": "ok: 16 RPC threads", "metrics": {"race": False, "calls": 9}, "race_report": report})
    ok, detail, metrics = PS.run_race_node(None, "toy", check, "main")
    assert "--race-bin" in cmds[-1]
    assert ok and metrics == {"race": True, "race_scored": False, "calls": 9}
    assert detail.startswith("ok: 16 RPC threads\n" + PS.RACE_RECORDED) and "WARNING: DATA RACE" in detail
    # a race report only in the workload's log tail is recorded the same way
    res.clear()
    res.update({"pass": True, "detail": "ok", "log_tail": "INFO imported\n" + report})
    ok, detail, metrics = PS.run_race_node(None, "toy", check, "main")
    assert ok and metrics == {"race": True, "race_scored": False} and "WARNING: DATA RACE" in detail
    # the workload's own failure fails the check, race or not
    res.clear()
    res.update({"pass": False, "detail": "rpc errors (2): ['boom']", "metrics": {}, "race_report": report})
    ok, detail, metrics = PS.run_race_node(None, "toy", check, "main")
    assert not ok and detail.startswith("rpc errors (2)") and metrics["race"] is True
    # no race: the workload's verdict, detail and metrics as they are, on geth and on Reth
    res.clear()
    res.update({"pass": True, "detail": "ok", "metrics": {"race": False}})
    assert PS.run_race_node(None, "toy", check, "main") == (True, "ok", {"race": False})
    assert PS.run_race_node(None, "toy", check, "main", client="reth", node_image="img") == (True, "ok", {"race": False})
    assert "--race-bin" not in cmds[-1] and "--client" in cmds[-1]


def test_a_race_node_verifier_records_a_race_and_keeps_its_verdict(tmp_path, monkeypatch):
    """H5 (#316): a race_node workload notes a race in its node's logs (note_race) and run_el_perf_cli adds it to the
    check's result (metrics race, race_report) without changing the verdict. Each run starts with none."""
    from eip_bench.scorers import verifier_helpers as VH
    monkeypatch.setattr(VH, "RACES", [])
    race_log = "INFO block 3\n==================\nWARNING: DATA RACE\nRead at 0x00c000123 by goroutine 9:\n"
    out_p = tmp_path / "perf.json"
    argv = ["--image", "i", "--check", "c1", "--out", str(out_p)]

    def racy(rb, img, e, c):
        assert VH.note_race("INFO clean", race_log) is True and VH.note_race("INFO clean") is False
        return {"pass": True, "detail": "ok", "metrics": {"race": False, "calls": 3}}

    assert VH.run_el_perf_cli({"c1": racy}, argv=argv) == 0
    res = json.loads(out_p.read_text())
    assert res["pass"] is True and res["metrics"] == {"race": True, "calls": 3}
    assert res["race_report"].startswith("INFO block 3") and "WARNING: DATA RACE" in res["race_report"]

    def crashed(rb, img, e, c):
        VH.note_race(race_log)
        return {"pass": False, "detail": "node crashed"}

    assert VH.run_el_perf_cli({"c1": crashed}, argv=argv) == 1
    res = json.loads(out_p.read_text())
    assert res["pass"] is False and res["detail"] == "node crashed" and res["metrics"] == {"race": True}
    # the next run starts clean: no race of an earlier run is added to its result
    assert VH.run_el_perf_cli({"c1": lambda rb, img, e, c: {"pass": True, "detail": "ok", "metrics": {}}}, argv=argv) == 0
    assert json.loads(out_p.read_text()) == {"pass": True, "detail": "ok", "metrics": {}}


def test_no_race_node_workload_fails_on_a_data_race(task_release):
    """H5 (#316): no race_node verifier fails on a race report (has_data_race, "DATA RACE"). Each notes its node's logs
    (note_race), so a race on geth is recorded and the workload's own checks decide on every client."""
    from eip_bench.config import TASKS
    root = TASKS
    bad, seen = [], 0
    for cfg in sorted(root.rglob("perf_scale.json")):
        checks = json.loads(cfg.read_text()).get("checks") or []
        if not any(isinstance(c, dict) and c.get("kind") == "race_node" for c in checks):
            continue
        seen += 1
        src = (cfg.parent / "verifiers" / "perf_scale.py").read_text()
        bad += [f"{cfg.parent.name}:{i}: {line.strip()[:100]}" for i, line in enumerate(src.splitlines(), 1)
                if "has_data_race(" in line or "DATA RACE" in line]
        if "note_race(" not in src:
            bad.append(f"{cfg.parent.name}: never calls note_race")
    assert seen and bad == []


def test_byzantine_security_fixture_and_determinism_offline(tmp_path, monkeypatch):
    task_d = tmp_path / "task"
    task_d.mkdir()
    (task_d / "byzantine_security.json").write_text(json.dumps({
        "task": "toy", "eels_tree": "main",
        "checks": [
            {"name": "sandbox_oob", "kind": "fixture_group", "file": "state_tests/oob.json"},
            {"name": "det", "kind": "determinism", "file": "state_tests/oob.json", "runs": 2},
        ],
    }))
    fx = tmp_path / "fx"
    (fx / "state_tests").mkdir(parents=True)
    (fx / "state_tests" / "oob.json").write_text(json.dumps({"t1": {}, "t2": {}}))
    fake_evm = make_fake_evm(
        tmp_path,
        "import json, sys\n"
        "d = json.load(open(sys.argv[2]))\n"
        "print(json.dumps([{'name': k, 'pass': True, 'fork': 'BenchFork', 'stateRoot': '0x1234'} for k in d]))\n",
    )
    monkeypatch.setattr(BS, "task_dir", lambda t: task_d)

    res = BS.score_byzantine_security(None, "toy", evm=fake_evm, image=None, fixtures_root=fx)
    assert res.score == 1.0 and res.passed == 2 and res.total == 2


def test_large_plugins_round_trip_through_sample_row(tmp_path, monkeypatch):
    """Verify row_from_sample maps the 4 new plugins into top-level row fields and computes subsystem_scores."""
    reg = load_plugins()
    monkeypatch.setattr(B, "components", lambda st: {"direct", "hive", *LARGE_EL_PLUGINS})
    monkeypatch.setattr(B, "task_tests", lambda t: {"direct": 2, "hive": 2, "diff_fuzz": 4,
                                                    "perf_scale": 2, "byzantine_security": 2})

    async def fake_component(name, run, task, **kw):
        if name == "direct":
            return {"score": 1.0, "passed": 2, "total": 2, "failed": []}
        if name == "hive":
            return {"score": 1.0, "passed": 2, "total": 2}
        if name == "diff_fuzz":
            return {"score": 1.0, "n": 4, "passed": 4, "cases_passed": 100, "cases_total": 100}
        return {"score": 1.0, "n": 2, "passed": 2}

    monkeypatch.setattr(B, "run_component", fake_component)
    state = SimpleNamespace(store=Store(), metadata={"task": "blake3-state-root"})
    store_set(state, "run", str(tmp_path))
    store_set(state, "row", {"task": "blake3-state-root", "layers": ["el"], "run": str(tmp_path)})
    scores = {}
    for name, p in reg.items():
        s = asyncio.run(p.factory()(state, None))
        if s is not None:
            scores[name] = s
    rebuilt = row_from_sample(SimpleNamespace(store=dict(state.store.items()), scores=scores))
    assert rebuilt["diff_fuzz"]["passed"] == 4
    assert rebuilt["perf_scale"]["passed"] == 2
    assert rebuilt["byzantine_security"]["passed"] == 2
    assert rebuilt["subsystem_scores"]["diff_fuzz"] == 1.0


def test_mutation_gate_runner_and_weighted_score_slot(tmp_path, monkeypatch):
    """Offline tests for #105 mutation kill-rate gate and deadlock-free weighted score_slot."""
    from eip_bench.plugins import protocol as P
    from eip_bench.plugins.protocol import COMPONENT_SLOT_WEIGHT, score_slot
    from eip_bench.scorers.mutation import MutantSpec, run_mutation_gate

    monkeypatch.setattr(P, "WORK", tmp_path)
    monkeypatch.setenv("EIPBENCH_SCORE_SLOTS", "3")

    # 1. Mutation gate restores files cleanly and enforces >= 92% kill-rate bar.
    ref = tmp_path / "ref"
    ref.mkdir()
    src = ref / "vm.go"
    src.write_text("const A = 1\nconst B = 2\n")
    mutants = [
        MutantSpec(id="m1", subsystem="alu", file="vm.go", target="const A = 1", replacement="const A = 99"),
        MutantSpec(id="m2", subsystem="mem", file="vm.go", target="const B = 2", replacement="const B = 88"),
    ]
    seen_texts = []

    def fake_eval(tree: Path, m: MutantSpec):
        if m.id == "__baseline__":
            return (False, "ok", "baseline clean")
        seen_texts.append((m.id, (tree / "vm.go").read_text()))
        return (m.id == "m1", "unit" if m.id == "m1" else "survived", "")

    rep = run_mutation_gate("toy-large", ref, mutants, fake_eval, min_kill_rate=0.92)
    assert rep.killed == 1 and rep.total == 2 and rep.kill_rate == 0.5 and not rep.passed
    assert rep.by_subsystem == {"alu": {"killed": 1, "total": 1}, "mem": {"killed": 0, "total": 1}}
    # Second mutant saw clean restored `const A = 1`!
    assert seen_texts[0][1] == "const A = 99\nconst B = 2\n"
    assert seen_texts[1][1] == "const A = 1\nconst B = 88\n"

    # Baseline failure must raise RuntimeError when verify_baseline=True
    with pytest.raises(RuntimeError, match="baseline failed"):
        run_mutation_gate("toy-large", ref, mutants, lambda t, m: (True, "broken_base", "boom"), min_kill_rate=0.92)

    rep_pass = run_mutation_gate(
        "toy-large", ref, mutants,
        lambda t, m: (False, "ok", "") if m.id == "__baseline__" else (True, "unit", ""),
        min_kill_rate=0.92,
    )
    assert rep_pass.passed and rep_pass.kill_rate == 1.0

    # 2. Multi-slot budget (`weight > 1`) clamps safely to pool capacity and never deadlocks.
    assert COMPONENT_SLOT_WEIGHT["perf_scale"] >= 2

    async def _exercise_slots():
        active = 0
        peak = 0

        async def worker(w: int):
            nonlocal active, peak
            async with score_slot(w):
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.01)
                active -= 1

        # Pool capacity may be small; requesting weight=99 must clamp cleanly and never deadlock.
        await asyncio.gather(worker(1), worker(2), worker(99))
        return peak

    assert asyncio.run(_exercise_slots()) >= 1


def test_the_mutation_gate_kills_no_mutant_with_a_race_detector(tmp_path, monkeypatch):
    """H5 (#316): a mutant counts as killed only by checks the scorers score, and they score no data race (race_unit is
    not applicable on any client, race_node records a race). The geth evaluator builds no -race binary and runs no go
    test, also on a task with race checks, and no mutants.json still asks for a race check."""
    import subprocess

    import eip_bench.config as C
    from eip_bench.scorers import mutation as MU
    (tmp_path / "fixtures" / "state_tests").mkdir(parents=True)
    (tmp_path / "fixtures" / "state_tests" / "s.json").write_text(json.dumps({"s": {}}))
    monkeypatch.setattr(C, "task_data", lambda task, kind: tmp_path / kind)
    monkeypatch.setattr(C, "task_groups", lambda task, group: {"race_pkgs": ["./core/vm/..."], "checks": [
        {"name": "go_test_race", "kind": "race_unit"}, {"name": "concurrent_rpc_race", "kind": "race_node"}]})
    cmds = []

    def fake_run(cmd, **kw):
        cmds.append([str(c) for c in cmd])
        return SimpleNamespace(returncode=0, stdout=json.dumps([{"name": "s", "pass": True}]), stderr="")

    monkeypatch.setattr(MU, "subprocess", SimpleNamespace(run=fake_run, TimeoutExpired=subprocess.TimeoutExpired))
    evaluate = MU.default_geth_evaluator("toy-large")
    for check in ("baseline", "evm", "race"):
        m = MU.MutantSpec(id=check, subsystem="concurrency", file="core/x.go", target="a", replacement="b", check=check)
        assert evaluate(tmp_path, m) == (False, "survived", "all checks passed")
    assert len(cmds) == 6 and not any("-race" in c or c[:2] == ["go", "test"] for c in cmds)
    tasks = Path(__file__).resolve().parents[1] / "tasks"
    assert not [(f.parent.name, m.id) for f in sorted(tasks.rglob("mutants.json"))
                for m in MU.load_mutants(f) if m.check == "race"]


def test_perf_scale_multi_core_and_memory_cap_offline(tmp_path, monkeypatch):
    """Offline unit test for #105 multi_core_speedup and memory_latency_cap check kinds."""
    task_d = tmp_path / "task"
    task_d.mkdir()
    (task_d / "perf_scale.json").write_text(json.dumps({
        "task": "toy-perf", "eels_tree": "main",
        "checks": [
            {"name": "mc_scale", "kind": "multi_core_speedup", "file": "state_tests/mc.json",
             "min_speedup": 1.2, "par_cpus": 4.0, "max_wall_s": 10.0},
            {"name": "mem_cap", "kind": "memory_latency_cap", "file": "state_tests/mc.json",
             "max_peak_mib": 2048.0, "max_wall_ms": 5000.0},
        ],
    }))
    fx = tmp_path / "fx"
    (fx / "state_tests").mkdir(parents=True)
    (fx / "state_tests" / "mc.json").write_text(json.dumps({"case1": {}}))

    def fake_dos(evm, fixture, *, max_cpu_s, wall_budget_s, mem, cpus, image):
        wall_s = 0.80 if cpus <= 1.0 else 0.25
        return True, "ok", {"wall_s": wall_s, "cpu_s": wall_s * cpus, "peak_mib": 128.0}

    monkeypatch.setattr(PS, "task_dir", lambda t: task_d)
    monkeypatch.setattr(PS, "task_data", lambda t, k: fx)
    monkeypatch.setattr(PS, "wait_container_ready", lambda *a, **kw: None)
    monkeypatch.setattr(PS, "run_dos_fixture", fake_dos)

    res = PS.score_perf_scale(None, "toy-perf", evm=tmp_path / "evm", image="unused")
    assert res.passed == 2 and res.total == 2 and res.score == 1.0
    assert res.checks["mc_scale"].passed and res.checks["mc_scale"].metrics["speedup"] == pytest.approx(3.2)
    assert res.checks["mem_cap"].passed and res.checks["mem_cap"].metrics["wall_ms"] == pytest.approx(250.0)


def test_fullnode_wait_up_detects_port_forward_protocol_collision(monkeypatch):
    """Colima ephemeral port collision (BadStatusLine / SSH banner) must trigger _PortForwardError retry."""
    import http.client

    from eip_bench.fullnode import node as N

    nd = N.Node(image="dummy", alloc={})
    nd.name = "dummy-node"
    monkeypatch.setattr(nd, "running", lambda: True)
    monkeypatch.setattr(nd, "_port", lambda p: f"127.0.0.1:{p}")

    def fake_rpc(*a, **kw):
        raise http.client.BadStatusLine("SSH-2.0-OpenSSH_9.6p1")

    monkeypatch.setattr(nd, "rpc", fake_rpc)
    with pytest.raises(N._PortForwardError):
        nd._wait_up(timeout=5.0, poll=0.01)


def test_multiclient_el_adapters_and_runner_support(tmp_path, monkeypatch):
    """Reth and Nethermind adapters expose all 4 #105 EL scorers, and scorers work cleanly with client-neutral Runners."""
    from eip_bench.clients import CLIENTS
    from eip_bench.clients.adapter import Adapter
    from eip_bench.plugins.components import format_perf_scale
    from eip_bench.scorers.resource import Runner

    for name in ("geth", "reth", "nethermind"):
        cls = type(CLIENTS[name].adapter)
        for hook in LARGE_EL_PLUGINS:
            assert getattr(cls, hook) is not getattr(Adapter, hook), f"{name} adapter missing {hook}"

    # 1. diff_fuzz with a custom non-geth Runner (e.g. Nethermind nethtest)
    task_d = tmp_path / "task"
    task_d.mkdir()
    (task_d / "diff_fuzz.json").write_text(json.dumps({
        "task": "toy", "eels_tree": "main", "seed_default": "abc",
        "buckets": [{"bucket": "b_state"}, {"bucket": "b_block", "kind": "blocktest"}],
    }))
    cdir = tmp_path / "corpus"
    cdir.mkdir()
    (cdir / "b_state.json").write_text(json.dumps({"s1": {}, "s2": {}}))
    (cdir / "b_block.json").write_text(json.dumps({"blk1": {"blocks": [{}]}}))
    (cdir / "manifest.json").write_text(json.dumps({
        "seed_fingerprint": "0123456789abcdef",
        "buckets": {"b_state": {"file": "b_state.json", "cases": 2}, "b_block": {"file": "b_block.json", "cases": 1}},
    }))
    seen_subcmds: list[str] = []

    def fake_verdicts(path: Path, stdout: str) -> dict[str, bool]:
        return json.loads(stdout)

    runner = Runner(tmp_path / "nethtest", "/cand/nethtest", lambda k: ["/cand/nethtest/nethtest", k, "/fx/f.json"],
                    fake_verdicts, "eipbench/nethermind:test")

    def fake_bucket_run(r, subcmd, path, timeout, local_bin=None):
        seen_subcmds.append(subcmd)
        assert r is runner and local_bin is None
        d = json.loads(Path(path).read_text())
        return 0, json.dumps({k: True for k in d}), "", False

    monkeypatch.setattr(DF, "task_dir", lambda t: task_d)
    monkeypatch.setattr(DF, "wait_container_ready", lambda *a, **kw: None)
    monkeypatch.setattr(DF, "_run_bucket_runner", fake_bucket_run)
    res_df = DF.score_diff_fuzz(None, "toy", evm=runner, corpus=cdir)
    assert res_df.score == 1.0 and res_df.cases_passed == 3 and seen_subcmds == ["statetest", "blocktest"]

    # 2. byzantine_security with custom Runner
    (task_d / "byzantine_security.json").write_text(json.dumps({
        "task": "toy", "eels_tree": "main",
        "checks": [
            {"name": "sec_grp", "kind": "fixture_group", "file": "state_tests/sec.json"},
            {"name": "sec_det", "kind": "determinism", "file": "state_tests/sec.json", "runs": 2},
        ],
    }))
    fx = tmp_path / "fx"
    (fx / "state_tests").mkdir(parents=True)
    (fx / "state_tests" / "sec.json").write_text(json.dumps({"c1": {}, "c2": {}}))
    monkeypatch.setattr(BS, "task_dir", lambda t: task_d)
    monkeypatch.setattr(BS, "wait_container_ready", lambda *a, **kw: None)
    monkeypatch.setattr(BS, "_run_runner_container", lambda r, sub, p, **kw: (0, json.dumps({"c1": True, "c2": True}), "", False))
    res_bs = BS.score_byzantine_security(None, "toy", evm=runner, fixtures_root=fx, client="nethermind")
    assert res_bs.score == 1.0 and res_bs.passed == 2 and res_bs.total == 2

    # 3. perf_scale marks race_unit not_applicable (on every client) and summary/infra_components respect it
    (task_d / "perf_scale.json").write_text(json.dumps({
        "task": "toy", "eels_tree": "main",
        "checks": [
            {"name": "race_unit_vm", "kind": "race_unit", "pkgs": ["./core/vm/..."]},
            {"name": "dos_1", "kind": "resource_dos", "file": "state_tests/sec.json", "max_cpu_s": 5.0},
        ],
    }))
    monkeypatch.setattr(PS, "task_dir", lambda t: task_d)
    monkeypatch.setattr(PS, "task_data", lambda t, k: fx)
    monkeypatch.setattr(PS, "wait_container_ready", lambda *a, **kw: None)
    monkeypatch.setattr(PS, "run_dos_fixture", lambda *a, **kw: (True, "ok", {"cpu_s": 0.1, "wall_s": 0.1}))
    res_ps = PS.score_perf_scale(None, "toy", evm=runner, client="reth")
    assert res_ps.score == 1.0 and res_ps.passed == 1 and res_ps.total == 1
    assert "race_unit_vm" in res_ps.extra["not_applicable"]
    # geth too (H5, #316): race_unit is Go-only, so no client is scored on it and every client has the same checks
    monkeypatch.setattr(PS, "run_race_unit", lambda *a, **kw: pytest.fail("race_unit ran on geth"))
    res_geth = PS.score_perf_scale(None, "toy", evm=runner, client="geth")
    assert (res_geth.passed, res_geth.total) == (1, 1) and "race_unit_vm" not in res_geth.checks
    assert res_geth.extra["not_applicable"] == res_ps.extra["not_applicable"]
    assert res_geth.extra["not_applicable"]["race_unit_vm"].startswith("Go-only (-race) check")

    fmt_ps = format_perf_scale(res_ps)
    totals = {"toy": {"direct": 10, "hive": 5, "perf_scale": 2}}
    reth_row = {"task": "toy", "layers": ["el"], "gate": {"ok": True},
                "direct": [10, 10], "hive": {"score": 1.0, "passed": 5, "total": 5}, "perf_scale": fmt_ps}
    assert infra_components(reth_row, totals) == []
    assert counts(reth_row, totals)["perf_scale"] == (1, 1)
    assert summarize([reth_row], totals)["solved"] == 1
    # Still catches missing check when n + len(not_applicable) != fixed total
    assert "perf_scale" in infra_components(reth_row, {"toy": {"direct": 10, "hive": 5, "perf_scale": 3}})


def test_cross_and_cl_large_plugins_registered_and_scored_offline(tmp_path, monkeypatch):
    """Offline tests for #105 cross_interop, multi_node_devnet, multi_fork_lifecycle plugins."""
    from eip_bench.devnet.roles import GethEL, PrysmCL
    from eip_bench.reporting.headline import LARGE_CL_PLUGINS, LARGE_PLUGINS
    from eip_bench.scorers import cross_interop as CI
    from eip_bench.scorers.devnet import PairResult

    reg = load_plugins()
    for name in LARGE_PLUGINS:
        assert name in reg and reg[name].default
        assert name in DEADLINES_S and DEADLINES_S[name] >= 3 * 3600

    # Inert on Small task
    state = SimpleNamespace(store=Store(), metadata={"task": "access-list-cap"})
    store_set(state, "run", str(tmp_path))
    for name in LARGE_CL_PLUGINS:
        assert asyncio.run(reg[name].factory()(state, None)) is None

    # Offline 2x2 cross_interop scoring with mocked score_pair
    task_d = tmp_path / "task"
    task_d.mkdir()
    (task_d / "cross_interop.json").write_text(json.dumps({
        "task": "toy-cross", "eels_tree": "main",
        "legs": {
            "cand_el_ref_cl": [{"group": "s1"}, {"group": "s2"}],
            "ref_el_cand_cl": [{"group": "s1"}, {"group": "s3"}],
        },
    }))
    seen_pairs = []

    def fake_score_pair(run_dir, task, *, el_role, cl_role, scenarios, **kw):
        seen_pairs.append((el_role.image, cl_role.image, list(scenarios)))
        per = {n: (n != "s3") for n in scenarios}
        return PairResult(per, {n: {"pass": per[n], "detail": "ok" if per[n] else "bad"} for n in scenarios},
                          sum(per.values()) / len(per), 1.5, {})

    monkeypatch.setattr(CI, "task_dir", lambda t: task_d)
    monkeypatch.setattr(CI, "score_pair", fake_score_pair)
    res = CI.score_cross_interop(
        tmp_path, "toy-cross",
        el_role=GethEL("cand-el"), cl_role=PrysmCL("cand-cl"),
        ref_el_role=GethEL("ref-el"), ref_cl_role=PrysmCL("ref-cl"),
    )
    assert seen_pairs == [
        ("cand-el", "ref-cl", ["s1", "s2"]),
        ("ref-el", "cand-cl", ["s1", "s3"]),
    ]
    assert res.score == 0.75
    assert res.legs["cand_el_ref_cl"]["score"] == 1.0
    assert res.legs["ref_el_cand_cl"]["failed"] == ["s3"]

    # Cross/CL row round-trip into headline_v2, subsystem_scores, summary, row_line
    totals = {"toy-cross": {
        "direct": 10, "hive": 5, "cl": 10, "pair": 4,
        "cross_interop": 4, "multi_node_devnet": 2, "multi_fork_lifecycle": 1,
    }}
    row = {
        "task": "toy-cross", "layers": ["el", "cl"], "gate": {"ok": True},
        "direct": [10, 10], "hive": {"score": 1.0, "passed": 5, "total": 5},
        "cl": {"score": 1.0, "n": 10, "passed": 10},
        "pair": {"score": 1.0, "n": 4, "passed": 4},
        "cross_interop": {"score": 1.0, "n": 4, "passed": 4},
        "multi_node_devnet": {"score": 1.0, "n": 2, "passed": 2},
        "multi_fork_lifecycle": {"score": 1.0, "n": 1, "passed": 1},
    }
    headline_v2(row)
    assert row["score"] == 1.0
    assert row["subsystem_scores"]["cross_interop"] == 1.0
    assert row["subsystem_scores"]["multi_node_devnet"] == 1.0
    assert summarize([row], totals)["solved"] == 1
    assert "cross_interop 1.000" in row_line(row)
    assert "multi_node_devnet 1.000" in row_line(row)

    # CL-only task with perf_scale, byzantine_security
    cl_totals = {"toy-cl": {"cl": 10, "pair": 2, "perf_scale": 2, "byzantine_security": 2}}
    cl_row = {
        "task": "toy-cl", "layers": ["cl"],
        "direct": [None, None], "hive": {"score": None, "skipped": "no EL layer"},
        "cl": {"score": 1.0, "n": 10, "passed": 10}, "pair": {"score": 1.0, "n": 2, "passed": 2},
        "perf_scale": {"score": 1.0, "n": 2, "passed": 2},
        "byzantine_security": {"score": 0.5, "n": 2, "passed": 1},
    }
    headline_v2(cl_row)
    assert cl_row["score"] < 1.0
    assert cl_row["subsystem_scores"]["byzantine_security"] == 0.5
    assert summarize([cl_row], cl_totals)["solved"] == 0


def test_cross_interop_apply_ref_patch_writes_marker_before_rename(tmp_path, monkeypatch):
    """`_apply_ref_patch` must write `.patched` inside `tmp` before renaming to `dest`."""
    from eip_bench.scorers import cross_interop as CI

    base = tmp_path / "base-tree"
    base.mkdir()
    (base / "hello.txt").write_text("hello\n")
    patch = tmp_path / "ref.diff"
    patch.write_text(
        "diff --git a/hello.txt b/hello.txt\n"
        "--- a/hello.txt\n"
        "+++ b/hello.txt\n"
        "@@ -1 +1 @@\n"
        "-hello\n"
        "+world\n"
    )
    cache = tmp_path / "cache"
    monkeypatch.setattr(CI, "REF_TREE_CACHE", cache)
    monkeypatch.setattr(CI, "base_tree", lambda task, repo_key: base)
    monkeypatch.setattr(CI, "task_name", lambda task: task)

    dest = CI._apply_ref_patch("toy-task", "go_ethereum", patch)
    assert (dest / ".patched").is_file()
    assert (dest / "hello.txt").read_text() == "world\n"
    # Second call hits cache cleanly
    assert CI._apply_ref_patch("toy-task", "go_ethereum", patch) == dest


def test_multi_node_devnet_consolidated_helpers_and_bridge_partition(tmp_path, monkeypatch):
    """Offline tests for secp256k1 peer IDs, trusted_peers payload, Docker-bridge partition fallback, and CL CLI."""
    from eip_bench.devnet.roles import GethEL, PrysmCL
    from eip_bench.scorers import multi_node_devnet as MND

    # 1. Deterministic libp2p secp256k1 PeerID starts with standard identity multihash prefix `16Uiu2HA`
    pid1 = MND._secp256k1_peer_id(bytes([1]) * 32)
    pid2 = MND._secp256k1_peer_id(bytes([1]) * 32)
    pid3 = MND._secp256k1_peer_id(bytes([2]) * 32)
    assert pid1 == pid2 and pid1 != pid3
    assert pid1.startswith("16Uiu2HA")

    # 2. Docker-bridge fallback when iptables is absent + trusted_peers uses {"addr": ...}
    net = MND.MultiNodeDevnet([], genesis_image="dummy", run_id="abc123")
    net.nodes = [
        MND.NodeBundle(index=0, el_name="el-0", beacon_name="bc-0", validator_name="val-0",
                       el_role=GethEL("g"), cl_role=PrysmCL("p"), el_rpc_port=8545, beacon_port=3500,
                       beacon_ip="172.18.0.2", validator_indices=[0], peer_id=pid1),
        MND.NodeBundle(index=1, el_name="el-1", beacon_name="bc-1", validator_name="val-1",
                       el_role=GethEL("g"), cl_role=PrysmCL("p"), el_rpc_port=8546, beacon_port=3501,
                       beacon_ip="172.18.0.3", validator_indices=[1], peer_id=pid3),
    ]
    cmds: list[tuple[str, ...]] = []
    http_calls: list[tuple[str, dict]] = []

    def fake_sh(*args, **kw):
        cmds.append(args)
        rc = 1 if ("command -v iptables" in " ".join(args)) else 0
        return SimpleNamespace(returncode=rc, stdout=b"", stderr=b"")

    def fake_http(url, payload=None, **kw):
        http_calls.append((url, payload))
        return {"ok": True}

    monkeypatch.setattr(MND, "sh", fake_sh)
    monkeypatch.setattr(MND, "http_json", fake_http)
    monkeypatch.setattr(net, "_container_ip", lambda cname: "172.18.0.9")
    monkeypatch.setattr(net, "_host_port", lambda cname, port: port)

    # an image without iptables (Lighthouse): the rules run from a NET_ADMIN sidecar in the node's namespace with the
    # devnet's genesis image (same rules, IPs kept); the Docker-bridge move stays the fallback without a tool image
    net.partition([0], [1])
    assert not net._part_nets
    assert any(c[:5] == ("docker", "run", "--rm", "--network", "container:bc-0") and c[-3] == "dummy" for c in cmds)
    net.heal()
    assert any(c[:5] == ("docker", "run", "--rm", "--network", "container:bc-1") and "iptables -F INPUT" in c[-1]
               for c in cmds)
    net.genesis_image = ""
    net.partition([0], [1])
    assert len(net._part_nets) == 1
    assert any("network" in c and "connect" in c for c in cmds)
    net.heal()
    assert not net._part_nets
    assert http_calls and all("addr" in p and "peers" not in p for _, p in http_calls)

    # 3. Consolidated CL verifier CLI
    out_json = tmp_path / "cl_out.json"
    rc = MND.run_cl_verifier_cli(
        {
            "ok4": lambda el, cl, g, rid: f"ok:{rid}",
            "ok5": lambda el, cl, g, rid, tree: {"pass": True, "detail": f"tree={tree}"},
            "fail1": make_raising(MND.Fail("expected failure")),
        },
        argv=[
            "--task", "demo",
            "--prysm-tree", "/tmp/prysm",
            "--el-role", json.dumps(GethEL("g").spec()),
            "--cl-role", json.dumps(PrysmCL("p").spec()),
            "--genesis-image", "gen",
            "--out", str(out_json),
            "--run-id", "r99",
            "--checks", "ok4", "ok5", "fail1",
        ],
    )
    assert rc == 1
    data = json.loads(out_json.read_text())["checks"]
    assert data["ok4"]["pass"] is True and data["ok4"]["detail"] == "ok:r99"
    assert data["ok5"]["pass"] is True and data["ok5"]["detail"] == "tree=/tmp/prysm"
    assert data["fail1"]["pass"] is False and "expected failure" in data["fail1"]["detail"]


def test_verifier_helpers_and_node_methods_offline(tmp_path, monkeypatch):
    """Offline tests for shared `verifier_helpers` and `fullnode.Node` convenience methods."""
    from eip_bench.fullnode import node as N
    from eip_bench.scorers import verifier_helpers as VH

    assert VH.hex_int("0x10") == 16 and VH.hex_int(b"\x01\x00") == 256
    assert VH.hex_word32(5) == "0x" + "0" * 63 + "5"
    assert VH.hex_bytes(b"\xab\xcd") == "0xabcd"

    # Node.storage_at, Node.snap_balances, Node.replay_tail
    nd = N.Node(image="dummy", alloc={})
    replayed_hashes: list[str] = []

    def fake_rpc(method, *params):
        if method == "eth_getStorageAt":
            return "0x2a"
        if method == "eth_getBalance":
            return "0x64"
        if method == "eth_blockNumber":
            return "0x1"
        if method == "eth_getBlockByHash":
            return {"number": "0x2", "baseFeePerGas": "0xa", "gasUsed": "0x5208", "transactions": ["0xtx1"]}
        if method == "eth_getTransactionReceipt":
            return {"gasUsed": "0x5208"}
        if method == "debug_traceTransaction":
            return {"type": "CALL"}
        raise AssertionError(method)

    monkeypatch.setattr(nd, "rpc", fake_rpc)
    monkeypatch.setattr(nd, "new_payload", lambda b, record=False: "VALID")
    monkeypatch.setattr(nd, "forkchoice", lambda h: (replayed_hashes.append(h) or "VALID"))

    assert nd.storage_at("0x1", 0) == 42
    assert nd.snap_balances(["0xAAA"]) == {"0xaaa": 100}
    assert nd.replay_tail([{"number": 1, "hash": "0x1"}, {"number": 2, "hash": "0x2"}]) == 1
    assert replayed_hashes == ["0x2"]

    rec, err = VH.record_conservation_block(nd, {"hash": "0x2"}, ["0xaaa"], expect_txs=1)
    assert err is None and rec["number"] == 2 and rec["gas_used"] == 21000 and rec["base_fee_per_gas"] == 10
    traces = VH.assert_tracers_consistent(nd, "0xtx1")
    assert set(traces) == {"callTracer", "prestateTracer"}

    # Scaling check + EL conservation CLI + diff_fuzz bucket runner
    ok, _, m = VH.assert_scaling_ratio(0.1, 0.4, max_ratio=5.0)
    assert ok and m["ratio"] == 4.0
    bad, _, _ = VH.assert_scaling_ratio(0.1, 0.9, max_ratio=5.0)
    assert not bad

    el_out = tmp_path / "el_sec.json"
    assert VH.run_el_conservation_cli(
        {"cons": lambda img, eels, cli: {"pass": True, "detail": f"{img}:{cli}"}},
        argv=["--image", "img", "--eels-src", "/eels", "--check", "cons", "--out", str(el_out)],
    ) == 0
    assert json.loads(el_out.read_text())["pass"] is True

    fuzz_out = tmp_path / "fuzz"
    mf = VH.run_diff_fuzz_buckets(
        buckets=[("b1", 2)],
        worker_init=lambda eels: None,
        eval_bucket=lambda job: (job[0], {f"{job[0]}_{i}": {"ok": True} for i in range(job[1])}),
        out_dir=fuzz_out,
        seed="seed-123",
        eels_src="/eels",
        workers=1,
    )
    assert mf["total_cases"] == 2 and (fuzz_out / "b1.json").is_file() and (fuzz_out / "manifest.json").is_file()


def test_eels_fuzz_and_verifier_helpers_pr3(tmp_path, monkeypatch):
    import hashlib

    from eip_bench.scorers import eels_fuzz as EF
    from eip_bench.scorers import multi_fork_lifecycle as MFL
    from eip_bench.scorers import multi_node_devnet as MND
    from eip_bench.scorers import verifier_helpers as VH

    assert EF.hex_u256(16) == "0x10" and EF.hex_bytes(b"\xde\xad") == "0xdead" and EF.hex_word32(7) == "0x" + "0" * 63 + "7"
    cfg = tmp_path / "diff_fuzz.json"
    cfg.write_text(json.dumps({"cases_per_bucket": 2, "buckets": [{"bucket": "alu", "kind": "statetest"}]}))
    out_dir = tmp_path / "fuzz_cli"
    mf = EF.run_diff_fuzz_cli(
        "toy", lambda e: None,
        lambda job: (job[0], f"{job[0]}.json", job[2]),
        config_path=cfg,
        argv=["--out", str(out_dir), "--seed", "secret-seed", "--eels-src", "/eels", "--workers", "1"],
    )
    assert mf["total_cases"] == 2 and "secret-seed" not in (out_dir / "manifest.json").read_text()
    assert mf["seed_fingerprint"] == hashlib.sha256(b"secret-seed").hexdigest()[:16]

    # verifier_helpers: run_el_perf_cli, run_concurrent_rpc_stress, run_gomaxprocs_determinism, assert_tamper_rejected
    out_p = tmp_path / "perf.json"
    assert VH.run_el_perf_cli({"c1": lambda rb, img, e, c: {"pass": True, "detail": "ok", "metrics": {}}},
                              argv=["--image", "i", "--check", "c1", "--out", str(out_p)]) == 0
    assert VH.run_gomaxprocs_determinism(lambda p: ("0xAB", {}))["pass"] is True
    assert VH.run_gomaxprocs_determinism(lambda p: (f"0x{p}", {}))["pass"] is False
    errs = VH.run_concurrent_rpc_stress([lambda i: None, make_raising(ValueError("boom"))], iterations=2, build_step=lambda r: None, build_rounds=1)
    assert len(errs) == 2

    class FakeVNode:
        def start(self): pass
        def stop(self): pass
        def forkchoice(self, h): return "VALID"

    res_ok = VH.assert_tamper_rejected(
        FakeVNode, [{"number": 1, "hash": "0x1", "status": "VALID"}],
        [("inv", {"status": "INVALID"}), ("err", {"raise": True})],
        {"number": 2, "hash": "0x2", "status": "VALID"},
        new_payload_fn=lambda n, rec: make_raising(RuntimeError("refused"))() if rec.get("raise") else rec["status"],
    )
    assert res_ok["pass"] is True

    # Verifier module names sanitize hyphens
    tdir = tmp_path / "htask"
    (tdir / "verifiers").mkdir(parents=True)
    (tdir / "verifiers/multi_node_devnet.py").write_text("X = 1\n")
    (tdir / "verifiers/multi_fork_lifecycle.py").write_text("X = 1\n")
    monkeypatch.setattr(MND, "task_dir", lambda t: tdir)
    monkeypatch.setattr(MND, "task_name", lambda t: "my-hyphen-task")
    monkeypatch.setattr(MFL, "task_dir", lambda t: tdir)
    monkeypatch.setattr(MFL, "task_name", lambda t: "my-hyphen-task")
    MND._load_verifier("my-hyphen-task")
    MFL._load_verifier("my-hyphen-task")
    assert "eip_bench_task_mnd_my_hyphen_task" in sys.modules and "eip_bench_task_mfl_my_hyphen_task" in sys.modules
    sys.modules.pop("eip_bench_task_mnd_my_hyphen_task", None)
    sys.modules.pop("eip_bench_task_mfl_my_hyphen_task", None)


def test_container_tar_no_same_owner_syncbox_sleep_and_mnd_fixes(monkeypatch):
    """Regression tests for PR #178 cap-drop/SyncBox bugs and MultiNodeDevnet partition/delay/restart."""
    import subprocess

    from eip_bench.scorers import container as C
    from eip_bench.scorers import multi_node_devnet as MND

    # 1. SyncBox with entrypoint="sleep" must pass ["infinity"], not ["sleep", "infinity"].
    cmds = []

    def fake_docker_sync(*args, timeout=0, stdin=None):
        cmds.append(list(args))
        return subprocess.CompletedProcess(args, 0, b"", b"")

    monkeypatch.setattr(C, "docker_sync", fake_docker_sync)
    with C.SyncBox("img:tag", entrypoint="sleep"):
        pass
    assert cmds[0][-3:] == ["sleep", "img:tag", "infinity"]

    with C.SyncBox("img:tag"):
        pass
    assert cmds[2][-3:] == ["img:tag", "sleep", "infinity"]

    # 2. Box.put_file / put_tar must use --no-same-owner under --cap-drop ALL.
    seen_scripts = []
    box = C.Box()

    async def fake_sh(script, timeout=600, stdin=None):
        seen_scripts.append(script)
        return C.Result(0, "", "", 0.0, False)

    monkeypatch.setattr(box, "sh", fake_sh)
    asyncio.run(box.put_file("/tmp/a.txt", b"hi"))
    asyncio.run(box.put_tar("/tmp/dir", b""))
    assert all("--no-same-owner" in s for s in seen_scripts)

    # 3. MultiNodeDevnet: delay_peer returns False cleanly without tc; partition/heal refresh ports;
    # kill_and_restart waits for Running==false before docker start.
    net = MND.MultiNodeDevnet.__new__(MND.MultiNodeDevnet)
    net.net = "mnd-net"
    net.run = "r1"
    net.driver_run = "d1"
    net._part_nets = []
    net._active_partitions = []
    nd0 = SimpleNamespace(index=0, el_name="el0", beacon_name="cl0", validator_name="v0",
                          beacon_ip="10.0.0.2", beacon_port=10001, el_rpc_port=20001)
    nd1 = SimpleNamespace(index=1, el_name="el1", beacon_name="cl1", validator_name="v1",
                          beacon_ip="10.0.0.3", beacon_port=10002, el_rpc_port=20002)
    net.nodes = [nd0, nd1]
    monkeypatch.setattr(net, "_has_iptables", lambda c: False)
    monkeypatch.setattr(net, "_mesh_trusted_peers", lambda: None)
    monkeypatch.setattr(net, "retrust_node", lambda idx, timeout=45.0: None)
    ports = iter([31002, 32002, 41002, 42002, 51002])
    ips = iter(["10.1.0.3", "10.0.0.4", "10.0.0.5"])
    monkeypatch.setattr(net, "_host_port", lambda c, p: next(ports))
    monkeypatch.setattr(net, "_container_ip", lambda c: next(ips))

    mnd_calls = []

    def fake_sh_mnd(*a, check=True, **kw):
        mnd_calls.append(a)
        if a[:3] == ("docker", "exec", "cl0") and "command -v tc" in a[-1]:
            return subprocess.CompletedProcess(a, 1, "", "")
        if a[:3] == ("docker", "inspect", "-f"):
            return subprocess.CompletedProcess(a, 0, "false\n", "")
        return subprocess.CompletedProcess(a, 0, "", "")

    monkeypatch.setattr(MND, "sh", fake_sh_mnd)
    assert net.delay_peer(0, ms=50) is False
    net.partition([0], [1])
    assert (nd1.beacon_ip, nd1.beacon_port, nd1.el_rpc_port) == ("10.1.0.3", 31002, 32002)
    net.heal()
    assert (nd1.beacon_ip, nd1.beacon_port, nd1.el_rpc_port) == ("10.0.0.4", 41002, 42002)
    net.kill_and_restart(1, role="beacon", sig="SIGTERM")
    assert any(c[:3] == ("docker", "inspect", "-f") for c in mnd_calls)
    assert (nd1.beacon_port, nd1.beacon_ip) == (51002, "10.0.0.5")


def test_mnd_beacon_enables_udp_enr_and_respects_supernode_option(monkeypatch):
    """MultiNodeDevnet must pass --p2p-udp-port=12000 (never --no-discovery) and honor cl_role.options['supernode']."""
    import subprocess

    from eip_bench.devnet.roles import CLRole, ELRole
    from eip_bench.scorers import multi_node_devnet as MND

    launched: list[tuple[str, list[str]]] = []
    el_role = ELRole(image="el:test")
    cl_super = CLRole(image="cl:test")
    cl_reg = CLRole(image="cl:test", supernode=False)
    net = MND.MultiNodeDevnet([(el_role, cl_super, 4), (el_role, cl_reg, 0)], genesis_image="gen:test", run_id="enrtest")
    try:
        monkeypatch.setattr(MND, "sh", lambda *a, **kw: subprocess.CompletedProcess(a, 0, b"", b""))
        monkeypatch.setattr(MND, "generate_prysm_genesis", lambda *a, **kw: SimpleNamespace(slots_per_epoch=8))
        monkeypatch.setattr(MND, "genesis_pubkeys", lambda w, n: ["0x" + "11" * 48] * n)
        monkeypatch.setattr(MND, "write_keystores_for", lambda *a, **kw: None)
        monkeypatch.setattr(net, "_run_container", lambda cname, args: launched.append((cname, list(args))))
        monkeypatch.setattr(net, "_host_port", lambda cname, port: 30000 + port)
        monkeypatch.setattr(net, "_container_ip", lambda cname: "172.18.0.2")
        monkeypatch.setattr(net, "_wait_ready_and_mesh", lambda: None)
        net.start()
        beacons = [args for cname, args in launched if "beacon-" in cname]
        assert len(beacons) == 2
        for args in beacons:
            assert "--p2p-udp-port=12000" in args
            assert "--no-discovery" not in args
        assert "--supernode" in beacons[0]
        assert "--supernode" not in beacons[1]
    finally:
        import shutil
        shutil.rmtree(net.w, ignore_errors=True)



