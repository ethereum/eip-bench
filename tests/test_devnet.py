"""Offline tests of the pair devnet package (no Docker)."""
import json
import re
import subprocess
from pathlib import Path

import pytest
from conftest import StubScoredTree

from eip_bench.config import all_tasks, task_dir
from eip_bench.devnet import config as C
from eip_bench.devnet import scenarios as S
from eip_bench.devnet.cluster import el_genesis_input, keystore
from eip_bench.devnet.image_build import tree_hash
from eip_bench.errors import HarnessError

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _stub_scored_tree(monkeypatch):
    from eip_bench.plugins import components
    monkeypatch.setattr(components, "ScoredTree", StubScoredTree)


def test_fork_schedule_aligns_el_and_cl():
    s = C.fork_schedule(1000, C.ForkParams(gloas_epoch=1, benchfork_epoch=3))
    assert s.amsterdam_time == 1000 + 1 * 8 * 3
    assert s.benchfork_time == 1000 + 3 * 8 * 3 and s.benchfork_slot == 24 and s.slot_time(24) == s.benchfork_time
    cfg = C.cl_config(C.ForkParams(benchfork_epoch=3), 32)      # the CL BenchFork is always scheduled with the EL one
    assert cfg["BENCHFORK_FORK_EPOCH"] == 3 and cfg["GLOAS_FORK_EPOCH"] == 1 and cfg["PRESET_BASE"] == "minimal"
    assert cfg["BENCHFORK_FORK_VERSION"] == C.fork_version(8)


def test_fork_schedule_rejects_bad_order():
    for p in (C.ForkParams(gloas_epoch=2, benchfork_epoch=2), C.ForkParams(gloas_epoch=0, benchfork_epoch=2)):
        try:
            C.fork_schedule(0, p)
        except ValueError:
            continue
        raise AssertionError("accepted")


def test_interop_key_zero():
    assert C.interop_sk(0) == 0x25295f0d1d592a90b333e26e85149708208e9f8e8bc18f6c77bd62f8ad7a6866


def test_keystore_deterministic():
    k = keystore(C.interop_sk(0), "ab" * 48, "pw")
    assert k == keystore(C.interop_sk(0), "ab" * 48, "pw") and k["version"] == 4


def test_el_genesis_has_system_contracts_and_no_future_forks():
    g = el_genesis_input()
    assert "000f3df6d732807ef1319fb7b8bb8522d0beac02" in g["alloc"]      # EIP-4788 beacon roots
    assert "amsterdamTime" not in g["config"] and g["config"]["chainId"] == C.CHAIN_ID


def test_tree_hash_changes_with_content(tmp_path):
    (tmp_path / "a.go").write_text("x")
    h1 = tree_hash(tmp_path)
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "z").write_text("ignored")
    assert tree_hash(tmp_path) == h1
    (tmp_path / "a.go").write_text("y")
    assert tree_hash(tmp_path) != h1


def test_account_addresses_match_their_keys():
    """ACCOUNT_ADDRESSES are the addresses of ACCOUNT_KEYS (derived by EEST in the specs venv the pair driver runs in)."""
    from eip_bench.config import SPECS_PY
    from eip_bench.devnet.cluster import ACCOUNT_ADDRESSES, ACCOUNT_KEYS
    if not SPECS_PY.exists():
        pytest.skip("no specs venv")
    r = subprocess.run([str(SPECS_PY), "-c", "import sys; from execution_testing import EOA; "
                        "print(' '.join(str(EOA(key=int(k))).lower() for k in sys.argv[1:]))", *map(str, ACCOUNT_KEYS)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1000:]
    assert r.stdout.split() == ACCOUNT_ADDRESSES


def test_registry_and_pair_json():
    """Every pair.json belongs to a task with a CL layer (the pair plugin runs only there), names registered scenarios and
    lists them in run order (phase by phase: the driver runs exactly these groups, in this order within a phase)."""
    from eip_bench.config import task_layers
    generic = {s.name for s in S.SCENARIOS.values() if s.name.startswith("pair_")}
    assert {"pair_finalizes_across_fork", "pair_no_missed_slots_post_fork", "pair_blocks_valid_per_eels",
            "pair_sync_across_fork", "pair_transfers_across_fork", "pair_cl_states_valid_per_pyspec"} == generic
    files = [task_dir(t) / "pair.json" for t in all_tasks() if (task_dir(t) / "pair.json").is_file()]
    assert len(files) >= 50
    for f in files:
        task = f.parent.name
        assert "cl" in task_layers(task), f"{task}: an EL-only task has no pair devnet"
        d = json.loads(f.read_text())
        assert set(d) >= {"task", "groups"}
        names = [g["group"] for g in d["groups"]]
        assert len(names) == len(set(names)) and names == S.pair_groups(task), f
        scs = S.select(task, names)
        assert [s.name for ph in S.PHASES for s in scs if s.phase == ph] == names, f"{f}: not in run (phase) order"
        S.merged_cl_config(scs)   # the CL config overrides of one devnet agree and leave the base config alone
        for g in d["groups"]:
            assert g["tags"] and "pair" in g["tags"], (f, g)


def test_scenario_cl_config_reaches_the_devnet_config(monkeypatch, tmp_path):
    """A scenario's cl_config values are merged by the driver (equal values agree, different ones or keys of the base
    config are harness errors) and written into the devnet's config.yaml, which genesis, both beacon nodes and the
    pyspec replay (cl_replay copies it) read; nothing cached is keyed by the CL config (the wallet holds keys only)."""
    from eip_bench.devnet import cluster as dv
    from eip_bench.devnet import driver
    a = S.Scenario("a", lambda ctx: None, cl_config={"CONSOLIDATION_CHURN_LIMIT_QUOTIENT": 16})
    b = S.Scenario("b", lambda ctx: None, cl_config={"CONSOLIDATION_CHURN_LIMIT_QUOTIENT": 16, "MAX_PENDING_DEPOSITS_PER_EPOCH": 4})
    assert S.merged_cl_config([a, b, S.Scenario("c", lambda ctx: None)]) == {
        "CONSOLIDATION_CHURN_LIMIT_QUOTIENT": 16, "MAX_PENDING_DEPOSITS_PER_EPOCH": 4}
    with pytest.raises(HarnessError, match="CONSOLIDATION_CHURN_LIMIT_QUOTIENT"):
        S.merged_cl_config([a, S.Scenario("d", lambda ctx: None, cl_config={"CONSOLIDATION_CHURN_LIMIT_QUOTIENT": 8})])
    with pytest.raises(HarnessError, match="base config"):
        S.merged_cl_config([S.Scenario("e", lambda ctx: None, cl_config={"BENCHFORK_FORK_EPOCH": 3})])

    seen = {}

    def start(self):
        seen.update(self.extra_cl)
        raise dv.DevnetError("stop here")
    monkeypatch.setattr(dv.Devnet, "start", start)
    monkeypatch.setattr(dv.Devnet, "stop", lambda self: None)
    driver.run("perpetual-exit-domain", "g", "p", scenario_list=[a, b])
    assert seen == {"CONSOLIDATION_CHURN_LIMIT_QUOTIENT": 16, "MAX_PENDING_DEPOSITS_PER_EPOCH": 4}

    def docker(*a, **k):
        raise dv.DevnetError("no docker here")
    monkeypatch.setattr(dv, "docker", docker)
    d = dv.Devnet("g", "p", workdir=tmp_path, cl_config={"CONSOLIDATION_CHURN_LIMIT_QUOTIENT": 16})
    with pytest.raises(dv.DevnetInfraError):
        d._prepare()
    cfg = (tmp_path / "config.yaml").read_text().splitlines()
    assert "CONSOLIDATION_CHURN_LIMIT_QUOTIENT: 16" in cfg and "PRESET_BASE: minimal" in cfg


def test_select_rejects_unknown_scenarios():
    with pytest.raises(HarnessError, match="unregistered"):
        S.select("request-commit-order", ["pair_transfers_across_fork", "x7_no_such_scenario"])


def test_pair_candidate_failures_still_score(monkeypatch, tmp_path):
    import eip_bench.scorers.devnet as sp
    from eip_bench.plugins import components
    monkeypatch.setattr(sp, "score_pair", lambda run, task, **kw: sp.PairResult(
        {"a": True, "b": False}, {"b": {"detail": "chain halted"}}, 0.5, 1.0, {}))
    r = components.pair(tmp_path, "cl-priced-exit-requests")
    assert r == {"score": 0.5, "n": 2, "passed": 1, "failed": ["b"], "details": {"b": "{'detail': 'chain halted'}"}, "seconds": 1}


def _fake_driver(monkeypatch, tmp_path, *, out_json=None, rc=0, raise_timeout=False, run_error=None):
    """score_pair with prebuilt images and a fake driver subprocess; returns (module, the driver commands run)."""
    import eip_bench.scorers.devnet as sp
    monkeypatch.setattr(sp, "ensure_image", lambda *a, **k: ("img", 0.0, True))
    monkeypatch.setattr(sp, "base_tree", lambda *a, **k: tmp_path)
    monkeypatch.setattr(sp, "eels_src", lambda branch: tmp_path)
    real_mkstemp = sp.tempfile.mkstemp
    cmds = []

    def mkstemp(*a, **k):
        fd, path = real_mkstemp(*a, **k)
        if out_json is not None:
            open(path, "w").write(json.dumps(out_json))
        return fd, path
    monkeypatch.setattr(sp.tempfile, "mkstemp", mkstemp)

    def run(cmd, **kw):
        cmds.append(cmd)
        if run_error is not None:
            raise run_error
        if raise_timeout:
            raise subprocess.TimeoutExpired(cmd, 1)
        return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="Traceback ... KeyError")
    from eip_bench.runtime import lifecycle
    monkeypatch.setattr(lifecycle, "run_group", run)     # the driver runs in its own process group
    monkeypatch.setattr("eip_bench.devnet.cluster.cleanup_run", lambda run_id: None)
    return sp, cmds


def test_pair_driver_that_never_ran_is_a_harness_error(monkeypatch, tmp_path):
    """M5 move: a broken specs venv made every pair scenario 'fail' (0/10) for every candidate."""
    from eip_bench.plugins import components
    _fake_driver(monkeypatch, tmp_path, run_error=FileNotFoundError(2, "No such file or directory", ".venv/bin/python"))
    with pytest.raises(HarnessError, match="result unreadable"):
        components.pair(tmp_path, "cl-priced-exit-requests")


def test_pair_driver_command_runs_pair_json_on_one_named_devnet(monkeypatch, tmp_path):
    from eip_bench.scorers.devnet import pair_cases
    names, _ = pair_cases("cl-priced-exit-requests")
    sp, cmds = _fake_driver(monkeypatch, tmp_path, out_json={"scenarios": {n: {"pass": True, "detail": ""} for n in names}, "meta": {}})
    r = sp.score_pair(tmp_path, "cl-priced-exit-requests", geth_image="g", prysm_image="p")
    assert r.score == 1.0
    cmd = cmds[0]
    assert cmd[cmd.index("--eip") + 1] == "cl-priced-exit-requests" and "--cl-fork" not in cmd and "--only" not in cmd
    assert cmd[cmd.index("--scenarios") + 1:cmd.index("--scenarios") + 1 + len(names)] == names
    assert len(cmd[cmd.index("--run-id") + 1]) == 6


def test_pair_driver_hang_is_a_harness_error_and_removes_only_its_devnet(monkeypatch, tmp_path):
    from eip_bench.plugins import components
    _, cmds = _fake_driver(monkeypatch, tmp_path, raise_timeout=True)
    removed = []
    monkeypatch.setattr("eip_bench.devnet.cluster.cleanup_run", removed.append)
    with pytest.raises(HarnessError, match="exceeded"):
        components.pair(tmp_path, "cl-priced-exit-requests")
    assert removed == [cmds[0][cmds[0].index("--run-id") + 1]]


def test_cleanup_run_touches_only_that_devnet(monkeypatch):
    from eip_bench.devnet import cluster as dv
    calls = []
    monkeypatch.setattr(dv, "sh", lambda *a, **k: calls.append(a) or subprocess.CompletedProcess(a, 0, b"c1\nc2\n", b""))
    dv.cleanup_run("abc123")
    assert ("docker", "ps", "-aq", "--filter", "label=eipbench.pair=1", "--filter", "name=^eipbench-pair-abc123-") in calls
    assert ("docker", "rm", "-f", "c1") in calls and ("docker", "rm", "-f", "c2") in calls
    assert calls[-1] == ("docker", "network", "rm", "eipbench-pair-abc123-net")


def test_pair_driver_crash_with_missing_scenarios_is_a_harness_error(monkeypatch, tmp_path):
    from eip_bench.plugins import components
    _fake_driver(monkeypatch, tmp_path, rc=1, out_json={"scenarios": {"pair_transfers_across_fork": {"pass": True, "detail": ""}}, "meta": {}})
    with pytest.raises(HarnessError, match="crashed"):
        components.pair(tmp_path, "cl-priced-exit-requests")


def test_pair_devnet_infrastructure_is_a_harness_error(monkeypatch, tmp_path):
    from eip_bench.plugins import components
    _fake_driver(monkeypatch, tmp_path, out_json={"scenarios": {}, "meta": {"infra_error": True, "error": "docker network create: x"}})
    with pytest.raises(HarnessError, match="docker network create"):
        components.pair(tmp_path, "cl-priced-exit-requests")


def test_pair_complete_driver_result_still_scores_candidate(monkeypatch, tmp_path):
    """All scenarios reported (some failing) and exit 0: a normal candidate result, not infra."""
    from eip_bench.plugins import components
    from eip_bench.scorers.devnet import pair_cases
    names, _ = pair_cases("cl-priced-exit-requests")
    sc = {n: {"pass": i % 2 == 0, "detail": "x"} for i, n in enumerate(names)}
    _fake_driver(monkeypatch, tmp_path, out_json={"scenarios": sc, "meta": {}})
    r = components.pair(tmp_path, "cl-priced-exit-requests")
    assert r["score"] is not None and r["passed"] == sum(1 for v in sc.values() if v["pass"]) and r["n"] == len(names)


@pytest.mark.parametrize("env", [None, "", " , ", "x23_other_scenario"])
def test_inconclusive_scenario_is_a_harness_error_not_a_failure(monkeypatch, tmp_path, env):
    """A scenario the chain could not exercise (Inconclusive) makes the pair component a scorer error (rescore), never a
    candidate failure: by default (EIPBENCH_PAIR_FAIL_INCONCLUSIVE unset or empty) and when it lists other names."""
    from eip_bench.plugins import components
    from eip_bench.scorers.devnet import pair_cases
    _fail_inconclusive_env(monkeypatch, env)
    names, _ = pair_cases("withdrawal-reserved-address")
    sc = {n: {"pass": True, "detail": "ok"} for n in names}
    sc["x23_skip_within_one_window"] = {"pass": False, "harness_error": True, "detail": "Inconclusive: window not observed"}
    _fake_driver(monkeypatch, tmp_path, out_json={"scenarios": sc, "meta": {}})
    with pytest.raises(HarnessError, match="x23_skip_within_one_window"):
        components.pair(tmp_path, "withdrawal-reserved-address")


def _fail_inconclusive_env(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("EIPBENCH_PAIR_FAIL_INCONCLUSIVE", raising=False)
    else:
        monkeypatch.setenv("EIPBENCH_PAIR_FAIL_INCONCLUSIVE", value)


# the two attempts that motivated EIPBENCH_PAIR_FAIL_INCONCLUSIVE: Inconclusive on every rescore (the reference passes)
BID_INCONCLUSIVE = ("Inconclusive: bid of 12000000 Gwei could not be tried: "
                    "['slot 44: missed', 'slot 47: missed', 'slot 50: missed']")
REEXIT_INCONCLUSIVE = ("Inconclusive: the second beacon node did not follow node 0's head within 360 s: second node "
                       "head 15, node 0 head 159, syncing True, peers 1")
BOTH = "bid_burn_proposer_compares_shares,exit_cancellation_reexit_relayed"


def _pair_with(monkeypatch, tmp_path, task, sc):
    """components.pair of `task` on a fake driver whose scenarios end as `sc` says (every other one passes)."""
    from eip_bench.devnet import cl_replay
    from eip_bench.plugins import components
    from eip_bench.scorers.devnet import pair_cases
    monkeypatch.setattr(cl_replay, "resolve", lambda *a, **k: "0" * 40)   # pair_cl_states_valid_per_pyspec: no fetch
    names, _ = pair_cases(task)
    out = {n: {"pass": True, "detail": "ok"} for n in names}
    out.update(sc)
    _fake_driver(monkeypatch, tmp_path, out_json={"scenarios": out, "meta": {}})
    return names, components.pair(tmp_path, task)


def test_listed_inconclusive_scenario_counts_as_failed(monkeypatch, tmp_path):
    """EIPBENCH_PAIR_FAIL_INCONCLUSIVE (opt-in): a listed scenario that ended Inconclusive is a failed scenario; the
    others score as usual and the row's pair entry records the converted scenario with its detail."""
    from eip_bench.plugins.builtin import _md
    _fail_inconclusive_env(monkeypatch, f" {BOTH.replace(',', ' , ')} ")
    s = "bid_burn_proposer_compares_shares"
    names, r = _pair_with(monkeypatch, tmp_path, "bid-burn",
                          {s: {"pass": False, "harness_error": True, "detail": BID_INCONCLUSIVE, "seconds": 60}})
    assert (r["score"], r["n"], r["passed"], r["failed"]) == (round(2 / 3, 3), len(names), 2, [s])
    assert r["inconclusive_as_fail"] == {s: BID_INCONCLUSIVE} and BID_INCONCLUSIVE in r["details"][s]
    assert "inconclusive_as_fail" in _md("pair", r)     # the plugin's report shows it too


def test_listed_inconclusive_beside_a_real_failure(monkeypatch, tmp_path):
    from eip_bench.scorers import devnet as sp
    _fail_inconclusive_env(monkeypatch, BOTH)
    s = "exit_cancellation_reexit_relayed"
    names, r = _pair_with(monkeypatch, tmp_path, "exit-cancellation", {
        s: {"pass": False, "harness_error": True, "detail": REEXIT_INCONCLUSIVE},
        "pair_sync_across_fork": {"pass": False, "detail": "the second pair never reached node 0's head"}})
    assert (r["score"], r["passed"], r["failed"]) == (0.6, 3, sorted([s, "pair_sync_across_fork"]))
    assert r["inconclusive_as_fail"] == {s: REEXIT_INCONCLUSIVE}
    res = sp.score_pair(tmp_path, "exit-cancellation", geth_image="g", prysm_image="p")   # the scorer's own result
    assert res.per_scenario[s] is False and res.extra["inconclusive_as_fail"] == {s: REEXIT_INCONCLUSIVE}
    assert sum(res.per_scenario.values()) == len(names) - 2


@pytest.mark.parametrize("sc, match", [
    # an unlisted Inconclusive scenario next to a listed one: the component is still a scorer error, naming only it
    ({"bid_burn_proposer_compares_shares": {"pass": False, "harness_error": True, "detail": BID_INCONCLUSIVE},
      "bid_burn_builder_registered": {"pass": False, "harness_error": True, "detail": "Inconclusive: no deposit seen"}},
     r"\['bid_burn_builder_registered'\]"),
    # a listed scenario whose harness error is not Inconclusive (a broken reference environment): never a failure
    ({"bid_burn_proposer_compares_shares": {"pass": False, "harness_error": True,
                                            "detail": "HarnessError: pyspec tree unavailable"}},
     r"\['bid_burn_proposer_compares_shares'\]"),
])
def test_fail_inconclusive_converts_only_listed_inconclusive_scenarios(monkeypatch, tmp_path, sc, match):
    _fail_inconclusive_env(monkeypatch, BOTH)
    with pytest.raises(HarnessError, match=match):
        _pair_with(monkeypatch, tmp_path, "bid-burn", sc)


def test_fail_inconclusive_changes_nothing_without_an_inconclusive(monkeypatch, tmp_path):
    """Listed scenarios that pass or fail as usual: the same component dict as with the env unset (no extra key)."""
    sc = {"bid_burn_proposer_compares_shares": {"pass": False, "detail": "the proposer included the low-share bid"}}
    _fail_inconclusive_env(monkeypatch, None)
    _, plain = _pair_with(monkeypatch, tmp_path, "bid-burn", sc)
    _fail_inconclusive_env(monkeypatch, BOTH)
    _, opted = _pair_with(monkeypatch, tmp_path, "bid-burn", sc)
    assert opted == plain and "inconclusive_as_fail" not in opted
    assert plain["failed"] == ["bid_burn_proposer_compares_shares"]


def test_driver_records_harness_errors_apart_from_failures(monkeypatch):
    """In the driver, Inconclusive / HarnessError scenarios get the harness_error flag; Fail and crashes are failures."""
    from eip_bench.devnet import cluster as dv
    from eip_bench.devnet import driver

    def mk(name, exc):
        def fn(ctx):
            raise exc
        return S.Scenario(name, fn, phase=S.POST)
    scs = [mk("a", S.Fail("no")), mk("b", S.Inconclusive("not seen")), mk("c", HarnessError("pyspec")), mk("d", KeyError("x"))]
    sched = C.fork_schedule(0)
    monkeypatch.setattr(dv.Devnet, "start", lambda self: setattr(self, "sched", sched) or self)
    monkeypatch.setattr(dv.Devnet, "stop", lambda self: None)
    monkeypatch.setattr(dv.Devnet, "wait_slot", lambda self, slot, timeout=300: 0)
    monkeypatch.setattr(dv.Devnet, "head_slot", lambda self, port_key="beacon": 0)
    monkeypatch.setattr(dv.Devnet, "current_slot", lambda self: 0)   # a live chain (driver.stalled: no stall)
    monkeypatch.setattr(dv.Devnet, "el_head", lambda self, port_key="el": 3)
    monkeypatch.setattr(dv.Devnet, "wait_finalized", lambda self, epoch, timeout=600: 0.0)
    monkeypatch.setattr(dv.Devnet, "finality", lambda self: {})
    monkeypatch.setattr(dv.Devnet, "logs", lambda self, role, tail=60: "")
    res = driver.run("request-commit-order", "g", "p", scenario_list=scs)["scenarios"]
    assert [k for k, v in res.items() if v.get("harness_error")] == ["b", "c"]
    assert not any(v["pass"] for v in res.values())


def test_driver_flags_infra_start_failures(monkeypatch):
    from eip_bench.devnet import cluster as dv
    from eip_bench.devnet import driver
    sc = S.Scenario("s1", lambda ctx: None)
    for exc, infra in ((dv.DevnetInfraError("docker network create: x"), True), (dv.DevnetError("devnet did not come up"), False)):
        def start(self, exc=exc):
            raise exc
        monkeypatch.setattr(dv.Devnet, "start", start)
        monkeypatch.setattr(dv.Devnet, "stop", lambda self: None)
        res = driver.run("perpetual-exit-domain", "g", "p", scenario_list=[sc])
        assert res["meta"]["infra_error"] is infra and res["scenarios"]["s1"]["pass"] is False


def test_driver_no_block_one_is_a_start_failure_and_probe_stops_early(monkeypatch):
    """A devnet that came up but has no EL block 1 by the first PRE slot is a start failure (not infra by itself:
    scorers/pair.py attributes it); --probe returns right after that check."""
    from eip_bench.devnet import cluster as dv
    from eip_bench.devnet import driver
    ran = []
    sc = S.Scenario("s1", lambda ctx: ran.append(1), phase=S.POST)
    sched = C.fork_schedule(0)
    monkeypatch.setattr(dv.Devnet, "start", lambda self: setattr(self, "sched", sched) or self)
    monkeypatch.setattr(dv.Devnet, "stop", lambda self: None)
    monkeypatch.setattr(dv.Devnet, "wait_slot", lambda self, slot, timeout=300: 0)
    monkeypatch.setattr(dv.Devnet, "head_slot", lambda self, port_key="beacon": 0)
    monkeypatch.setattr(dv.Devnet, "el_head", lambda self, port_key="el": 0)
    res = driver.run("perpetual-exit-domain", "g", "p", scenario_list=[sc])
    assert res["meta"]["start_failed"] and res["meta"]["infra_error"] is False and "no EL block 1" in res["meta"]["error"]
    assert res["scenarios"]["s1"]["pass"] is False and not ran
    monkeypatch.setattr(dv.Devnet, "el_head", lambda self, port_key="el": 2)
    res = driver.run("perpetual-exit-domain", "g", "p", scenario_list=[sc], probe=True)
    assert res["meta"]["started"] and res["scenarios"] == {} and not ran


def _start_failure(monkeypatch, tmp_path, *, base_starts=True, retry_starts=False, base_image="base-g",
                   base_cl_image="base-p"):
    """score_pair whose candidate devnet does not start (driver meta.start_failed); the control devnets answer per
    image. Returns (result or the raised HarnessError, the devnets driven as (el image, probe))."""
    import eip_bench.scorers.devnet as sp
    from eip_bench.devnet.roles import GethEL, PrysmCL
    monkeypatch.setattr(sp, "ensure_image", lambda *a, **k: ("genesis-prysm", 0.0, True))
    monkeypatch.setattr(sp, "base_tree", lambda *a, **k: tmp_path)
    monkeypatch.setattr(sp, "eels_src", lambda branch: tmp_path)
    driven = []

    def drive(task, el, cl, stock, names, branch, timeout, probe=False):
        driven.append((el.image, probe))
        ok = base_starts if el.image == "base-g" else retry_starts if probe else False
        if ok:
            return subprocess.CompletedProcess([], 0, "", ""), {"scenarios": {}, "meta": {"started": True}}
        sc = {n: {"pass": False, "detail": "devnet failed to start: x"} for n in names}
        return (subprocess.CompletedProcess([], 0, "", ""),
                {"scenarios": {} if probe else sc, "meta": {"start_failed": True, "infra_error": False,
                                                            "error": "no EL block 1 by slot 9"}})
    monkeypatch.setattr(sp, "_drive", drive)
    try:
        r = sp.score_pair(tmp_path, "cl-priced-exit-requests", el_role=GethEL("cand-g"), cl_role=PrysmCL("cand-p"),
                          el_base_role=lambda x: GethEL(base_image), cl_base_role=lambda x: PrysmCL(base_cl_image))
    except HarnessError as e:
        r = e
    return r, driven


def test_pair_start_failure_is_the_candidates_only_when_the_base_devnet_starts(monkeypatch, tmp_path):
    """Nethermind adapter finding: a devnet that failed to start / never produced block 1 scored as a candidate 0. Now
    it is the candidate's only when the base clients' control devnet starts and the candidate's fails again."""
    r, driven = _start_failure(monkeypatch, tmp_path)
    assert r.score == 0.0 and not any(r.per_scenario.values()) and r.extra["control"]["base_started"]
    assert driven == [("cand-g", False), ("base-g", True), ("cand-g", True)]


@pytest.mark.parametrize("kw,match", [
    ({"base_starts": False}, "with the base geth \\+ prysm"),             # the machine (or the role): infra
    ({"retry_starts": True}, "then started on a retry"),                   # transient: rescore
    ({"base_image": "cand-g", "base_cl_image": "cand-p"}, "unmodified geth \\+ prysm"),              # nothing of the candidate's in the devnet
])
def test_pair_start_failure_without_a_working_control_is_infra(monkeypatch, tmp_path, kw, match):
    r, _ = _start_failure(monkeypatch, tmp_path, **kw)
    assert isinstance(r, HarnessError) and re.search(match, str(r)), r


def test_pair_start_failure_with_no_base_roles_is_infra(monkeypatch, tmp_path):
    import eip_bench.scorers.devnet as sp
    with pytest.raises(HarnessError, match="no base roles"):
        sp._attribute_start_failure("t", None, None, None, None, "s", ["a"], None, "boom")


def test_pair_build_failures_classified(monkeypatch, tmp_path):
    from eip_bench.scorers import devnet as ps
    monkeypatch.setattr(ps, "pair_cases", lambda task: (["s1", "s2"], None))
    monkeypatch.setattr(ps, "base_tree", lambda *a, **k: tmp_path)

    def score(ensure):
        monkeypatch.setattr(ps, "ensure_image", ensure)
        return ps.score_pair(tmp_path, "perpetual-exit-domain")

    def net(kind, src, t):   # ensure_image classifies docker / network failures as the harness
        raise HarnessError("build of x failed:\nERROR: failed to do request: dial tcp: i/o timeout")
    with pytest.raises(HarnessError):
        score(net)

    def compile_err(kind, src, t):
        from eip_bench.devnet.image_build import CandidateBuildError
        if kind == "geth":
            return "geth-img", 0.0, True
        raise CandidateBuildError("build of x failed:\nbeacon-chain/core/x.go:3: undefined: Foo")
    r = score(compile_err)   # Prysm with the devnet's minimal preset, which the gate does not build: the candidate's
    assert r.score == 0.0 and r.per_scenario == {"s1": False, "s2": False} and "undefined: Foo" in r.extra["error"]

    def geth_compile_err(kind, src, t):   # candidate compile failure on geth scores 0, not infra
        from eip_bench.devnet.image_build import CandidateBuildError
        raise CandidateBuildError("build of x failed:\ncore/vm/x.go:3: undefined: Foo")
    r_geth = score(geth_compile_err)
    assert r_geth.score == 0.0 and r_geth.per_scenario == {"s1": False, "s2": False} and "undefined: Foo" in r_geth.extra["error"]

    seen = []

    def genesis_fails(kind, src, t):   # candidate images build, the base (genesis) Prysm does not
        seen.append(kind)
        if len(seen) == 3:
            raise RuntimeError("build of eipbench-pair/prysm:base failed: undefined: Foo")
        return f"img{len(seen)}", 0.0, True
    with pytest.raises(HarnessError, match="genesis"):
        score(genesis_fails)


def test_devnet_docker_failures_are_infra(monkeypatch, tmp_path):
    from eip_bench.devnet import cluster as dv

    def sh(*a, **k):
        raise dv.DevnetError("docker run -d --name x...: Error response from daemon: Conflict")
    monkeypatch.setattr(dv, "sh", sh)
    d = dv.Devnet("g", "p", workdir=tmp_path)
    with pytest.raises(dv.DevnetInfraError):
        d._run("geth", "img", [], mem="1g", cpus="1")
    with pytest.raises(dv.DevnetInfraError):
        d.start()                                   # docker network create


def test_shared_ssz_and_request_helpers():
    """Known answers of the helpers the task scenarios share (pair/cl_ssz.py, pair/chain.py, pair/cl_requests.py)."""
    import hashlib

    from eip_bench.devnet import chain
    from eip_bench.devnet import cl_ssz as ssz
    from eip_bench.devnet.cl_requests import fake_exponential
    from eip_bench.devnet.withdrawals import cl_withdrawals, el_withdrawals
    sha = lambda *p: hashlib.sha256(b"".join(p)).digest()  # noqa: E731
    assert ssz.merkle([ssz.u64(3), ssz.u64(7)]) == sha(ssz.u64(3), ssz.u64(7))
    h = {"slot": "5", "proposer_index": "9", "parent_root": "0x" + "33" * 32, "state_root": "0x" + "44" * 32, "body_root": "0x" + "01" * 32}
    leaves = [ssz.u64(5), ssz.u64(9), b"\x33" * 32, b"\x44" * 32, b"\x01" * 32, ssz.ZERO, ssz.ZERO, ssz.ZERO]
    l2 = [sha(leaves[i], leaves[i + 1]) for i in range(0, 8, 2)]
    assert ssz.header_root(h) == sha(sha(l2[0], l2[1]), sha(l2[2], l2[3]))
    assert ssz.bits("0x0501") == [True, False, True] + [False] * 5 + [True] + [False] * 7
    assert ssz.bits("05", 3) == [True, False, True]
    assert chain.requests_hash([]) == "0x" + hashlib.sha256(b"").hexdigest()
    assert chain.requests_hash(["0x01ab"]) == "0x" + sha(sha(bytes.fromhex("01ab"))).hex()
    assert fake_exponential(1, 0, 17) == 1 and fake_exponential(1, 17, 17) == 2 and fake_exponential(1, 100, 17) == 357
    assert el_withdrawals([{"index": "0x2", "validatorIndex": "0x3", "address": "0xAB", "amount": "0x10"}]) == [(2, 3, "0xab", 16)]
    assert cl_withdrawals([{"index": "2", "validator_index": "3", "address": "0xAB", "amount": "16"}]) == [(2, 3, "0xab", 16)]
    assert chain.total_base_reward(32 * 32 * 10**9) == 10**9 * 64 // 1011928 * 1024
    from eip_bench.fullnode.blake3_trie import rlp_encode
    nested = [b"\x01", b"\x02\x03"]
    assert chain.rlp_list("0x" + rlp_encode([b"", b"\x7f", b"\xab" * 70, nested]).hex()) == [b"", b"\x7f", b"\xab" * 70, rlp_encode(nested)]


def test_no_pair_module_shadows_an_oracle_import():
    """cl_replay_oracle.py / oracle.py run as scripts from src/eip_bench/devnet/ (it is sys.path[0]): a module there named like
    a package the pyspec / EELS code imports (pair/ssz.py did) replaces it and crashes the oracle."""
    names = {p.stem for p in (REPO / "src/eip_bench/devnet").glob("*.py")}
    assert not names & {"ssz", "eth_consensus_specs", "ethereum", "rlp", "py_ecc", "eth_utils", "eth_typing", "remerkleable",
                        "milagro_bls_binding", "py_arkworks_bls12381", "trie", "typing_extensions", "yaml", "lru", "hashlib"}
