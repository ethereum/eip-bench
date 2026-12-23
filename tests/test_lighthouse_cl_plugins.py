"""perf_scale / byzantine_security of CL tasks on Lighthouse rows: the same verifier checks as on Prysm rows, on the
candidate's Lighthouse devnet role (lighthouse_cl_plugin_driver); vector checks on the client's own spec-test runner
(score_cl_for). User decision 2026-12-10: the Go `-race` spectest checks run their same hidden vectors on Lighthouse's
ef_tests under the same bound ("A": lighthouse_spectest_check)."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eip_bench.config import task_dir, task_tests
from eip_bench.devnet.roles import GethEL, LighthouseCL, PrysmCL
from eip_bench.errors import HarnessError
from eip_bench.plugins import components as C
from eip_bench.scorers import cl_spectest as S
from eip_bench.scorers.cl_spectest import Vector


def _names(task: str, kind: str) -> set[str]:
    cfg = json.loads((task_dir(task) / f"{kind}.json").read_text())
    return {g.get("group") or g.get("name") for g in (cfg.get("groups") or cfg.get("checks") or [])}


# ---- score_cl_for ------------------------------------------------------------------------------------------------------

def test_score_cl_for_dispatches_on_the_role(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(S, "score_cl", lambda tree, vectors, overlay=None: seen.append(("prysm", tree, overlay)) or "P")
    import eip_bench.clients.lighthouse as L
    extra = {"build_seconds": {"minimal": 60, "mainnet": 15}}

    def lh(tree, task, vectors):
        seen.append(("lighthouse", tree, task))
        return SimpleNamespace(seconds=100.0, extra=dict(extra))
    monkeypatch.setattr(L, "score_tree_vectors", lh)
    assert S.score_cl_for(PrysmCL("p"), tmp_path, tmp_path, task="t", overlay=Path("/ov")) == "P"
    r = S.score_cl_for(LighthouseCL("l"), tmp_path, tmp_path, task="t", overlay=Path("/ov"))
    assert r.extra["exec_seconds"] == 25.0                   # no run times recorded: the wall time less the builds
    extra["run_seconds"] = {"minimal": 7.5, "mainnet": 3.0}
    assert S.score_cl_for(LighthouseCL("l"), tmp_path, tmp_path, task="t").extra["exec_seconds"] == 10.5
    assert seen == [("prysm", tmp_path, Path("/ov")), ("lighthouse", tmp_path, "t"), ("lighthouse", tmp_path, "t")]
    assert S.score_cl_for(None, tmp_path, tmp_path, task="t") == "P"       # no role: Prysm's runner, as before


# ---- the drivers --------------------------------------------------------------------------------------------------------

class _Tree:
    def __init__(self, run, task, checkout):
        self.path = Path("/gated") / checkout

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _driver_env(monkeypatch, names: list[str]):
    calls = {}
    monkeypatch.setattr(C, "task_groups", lambda t, kind: {"checks": [{"name": n} for n in names]})
    monkeypatch.setattr(C, "ScoredTree", _Tree)
    monkeypatch.setattr(C, "base_tree", lambda t, key: Path(f"/base/{key}"))
    import eip_bench.clients as CL
    import eip_bench.devnet.image_build as IB
    import eip_bench.scorers.devnet as D
    import eip_bench.scorers.live as LV
    monkeypatch.setattr(type(CL.CLIENTS["lighthouse"].adapter), "devnet_cl",
                        lambda self, tree, t=3600, extra=None: LighthouseCL(f"lh-of-{Path(tree).name}"))
    monkeypatch.setattr(D, "prysm_cl_role", lambda tree, t=3600: PrysmCL(f"prysm-of-{Path(tree).name}"))
    monkeypatch.setattr(D, "geth_el_role", lambda tree, t=3600: SimpleNamespace(spec=lambda: {"ref": "geth"}))
    monkeypatch.setattr(IB, "ensure_image", lambda repo, tree, t: ("genesis:img", 0, True))

    def driver(label, cmd, names_, **kw):
        calls["cmd"] = cmd(Path("/out.json"), "rid")
        calls["names"] = list(names_)
        calls["timeout"] = kw["timeout"]
        return {n: True for n in names_}, {n: {"pass": True} for n in names_}
    monkeypatch.setattr(LV, "run_cl_verifier_driver", driver)
    return calls


def test_lighthouse_driver_runs_every_check_on_the_lighthouse_role(monkeypatch):
    task = "vdf-unbiasable-randao"                           # its -race checks run on Lighthouse's ef_tests (A)
    names = sorted(_names(task, "perf_scale"))
    calls = _driver_env(monkeypatch, names)
    r = C.lighthouse_cl_plugin_driver(Path("/run"), task, "perf_scale")
    assert r["n"] == len(names) and r["score"] == 1.0 and "not_applicable" not in r and "held" not in r
    assert calls["names"] == names and calls["timeout"] == C.LIGHTHOUSE_CL_PLUGIN_TIMEOUT
    cmd = calls["cmd"]
    assert cmd[cmd.index("--prysm-tree") + 1] == "/gated/lighthouse"
    assert json.loads(cmd[cmd.index("--cl-role") + 1])["ref"].endswith(":LighthouseCL")


def test_build_failure_of_the_candidate_counts_every_check(monkeypatch):
    from eip_bench.devnet.image_build import CandidateBuildError
    task = "orbit-ssf-committees"
    names = sorted(_names(task, "perf_scale"))
    _driver_env(monkeypatch, names)
    import eip_bench.scorers.devnet as D

    def broken(tree, t=3600):
        raise CandidateBuildError("does not compile")
    monkeypatch.setattr(D, "prysm_cl_role", broken)
    r = C.prysm_cl_plugin_driver(Path("/run"), task, "perf_scale")
    assert r["score"] == 0.0 and r["n"] == len(names) == task_tests(task)["perf_scale"] and "not_applicable" not in r


def test_lighthouse_adapter_runs_the_driver(monkeypatch):
    from eip_bench.clients import CLIENTS
    seen = []
    monkeypatch.setattr(C, "lighthouse_cl_plugin_driver", lambda run, task, kind: seen.append(kind) or {"score": 1.0})
    a = CLIENTS["lighthouse"].adapter
    a.perf_scale(Path("/r"), "t")
    a.byzantine_security(Path("/r"), "t")
    assert seen == ["perf_scale", "byzantine_security"]


# ---- A: Go `-race` spectest checks on Lighthouse --------------------------------------------------------------------

def test_go_test_selection_matches_gos_testing_matcher():
    sel = S.go_test_selects
    race = "^Test(Minimal|Mainnet)_(UpgradeToBenchFork|BenchFork_(Transition|Sanity_Blocks|Sanity_Slots|Finality))$"
    assert sel(("TestMinimal_UpgradeToBenchFork", "c"), race) and sel(("TestMainnet_BenchFork_Finality", "c"), race)
    assert not sel(("TestMinimal_BenchFork_Forkchoice", "c"), race)
    assert not sel(("TestMinimal_BenchFork_Sanity_BlocksX", "c"), race)          # anchored
    unanchored = "TestMinimal_(UpgradeToBenchFork|BenchFork_Sanity_Blocks)"
    assert sel(("TestMinimal_BenchFork_Sanity_BlocksX", "c"), unanchored)          # Go searches, as re.search
    fri = "^TestMainnet_BenchFork_Sanity_Blocks$/fri"                              # one regexp per test level
    assert sel(("TestMainnet_BenchFork_Sanity_Blocks", "fri_proof_ok"), fri)
    assert not sel(("TestMainnet_BenchFork_Sanity_Blocks", "plain_block"), fri)
    assert sel(("TestMainnet_BenchFork_Sanity_Blocks",), fri)                     # the parent runs (partial match)
    assert sel(("TestA", "x"), "^TestA$|^TestB$") and sel(("TestB", "x"), "^TestA$|^TestB$")   # top-level alternatives
    assert not sel(("TestMinimal_BenchFork_Finality", "invalid_leaf_oob"), unanchored + "|.*Finality", ["/leaf_oob"])
    assert sel(("TestMinimal_BenchFork_Finality",), ".*Finality", ["/leaf_oob"])  # a partial -skip match never skips
    vs = [Vector("minimal", "sanity", "blocks", "pyspec_tests", "a"), Vector("mainnet", "sanity", "blocks", "pyspec_tests", "b"),
          Vector("minimal", "fork_choice", "on_block", "pyspec_tests", "c"), Vector("minimal", "nope", "x", "s", "d")]
    assert [v.id for v in S.go_run_vectors(vs, [("minimal", race)])] == ["minimal/benchfork/sanity/blocks/pyspec_tests/a"]
    assert len(S.go_run_vectors(vs, [("minimal", "^TestMinimal_BenchFork_(Sanity_Blocks|Forkchoice)$"),
                                     ("mainnet", race)])) == 3


def _vectors(tmp_path: Path) -> Path:
    for vid in ("minimal/benchfork/sanity/blocks/pyspec_tests/a", "minimal/benchfork/sanity/blocks/pyspec_tests/b_leaf_oob",
                "minimal/benchfork/fork_choice/on_block/pyspec_tests/c", "mainnet/benchfork/sanity/blocks/pyspec_tests/d"):
        (tmp_path / vid).mkdir(parents=True)
    return tmp_path


def _lh_check(monkeypatch, tmp_path, *, per=None, run_s=10.0, crashes=0, build_errors=None):
    import eip_bench.clients.lighthouse as L
    import eip_bench.config as CFG
    vdir = _vectors(tmp_path)
    monkeypatch.setattr(CFG, "task_data", lambda task, kind: vdir)
    seen = {}

    def score(tree, task, vectors, only=None, isolate=False, excluded=False):
        sel = [v.id for v in S.list_vectors(vectors) if only(v)]
        seen.update(tree=tree, task=task, isolate=isolate, excluded=excluded, sel=sel)
        verdicts = per if per is not None else {v: True for v in sel}
        return SimpleNamespace(per_vector=verdicts, not_supported=[], skipped=[], seconds=99.0,
                               extra={"run_seconds": {"minimal": run_s}, "build_seconds": {"minimal": 80},
                                      "runs": {"minimal": {"crashes": crashes, "crash_tail": "boom"}},
                                      **({"build_errors": build_errors} if build_errors else {})})
    monkeypatch.setattr(L, "score_tree_vectors", score)
    return seen


def test_lighthouse_spectest_check_runs_the_go_selection_under_the_bound(monkeypatch, tmp_path):
    runs = [("minimal", "TestMinimal_BenchFork_Sanity_Blocks")]
    seen = _lh_check(monkeypatch, tmp_path)
    r = S.lighthouse_spectest_check("/gated/lighthouse", "t", runs, wall_s=600, what="minimal", skips=("/leaf_oob",))
    assert r["pass"] and "2/2" not in r["detail"] and "1/1 hidden vectors passed" in r["detail"]
    assert seen["sel"] == ["minimal/benchfork/sanity/blocks/pyspec_tests/a"]      # the -run selection less the -skip
    assert seen["isolate"] is True and seen["excluded"] is False and seen["tree"] == Path("/gated/lighthouse")
    _lh_check(monkeypatch, tmp_path / "slow", run_s=601.0)
    assert not S.lighthouse_spectest_check("/t", "t", runs, wall_s=600, what="m")["pass"]          # over the bound
    _lh_check(monkeypatch, tmp_path / "crash", crashes=1)
    assert "crashed" in S.lighthouse_spectest_check("/t", "t", runs, wall_s=600, what="m")["detail"]
    _lh_check(monkeypatch, tmp_path / "fail", per={"minimal/benchfork/sanity/blocks/pyspec_tests/a": False})
    r = S.lighthouse_spectest_check("/t", "t", runs, wall_s=600, what="m")
    assert not r["pass"] and "pyspec_tests/a" in r["detail"]
    _lh_check(monkeypatch, tmp_path / "build", build_errors={"minimal": "error[E0425]"})
    r = S.lighthouse_spectest_check("/t", "t", runs, wall_s=600, what="m")
    assert not r["pass"] and "do not build" in r["detail"]
    _lh_check(monkeypatch, tmp_path / "none")
    with pytest.raises(HarnessError):                       # no hidden vector matches: the harness, never the candidate
        S.lighthouse_spectest_check("/t", "t", [("minimal", "^TestNothing$")], wall_s=600, what="m")


def _verifier(task: str):
    path = task_dir(task) / "verifiers/perf_scale.py"
    spec = importlib.util.spec_from_file_location(f"perf_scale_{task.replace('-', '_')}_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _capture(monkeypatch, mod, calls):
    def fake(tree, task, runs, *, wall_s, what, skips=()):
        calls.append({"tree": str(tree), "task": task, "runs": list(runs), "wall_s": wall_s, "skips": tuple(skips)})
        return {"pass": True, "detail": what}
    monkeypatch.setattr(mod, "lighthouse_spectest_check", fake)


LH, PR, EL = LighthouseCL("lh"), PrysmCL("p"), GethEL("g")
RACE = "^Test(Minimal|Mainnet)_(UpgradeToBenchFork|BenchFork_(Transition|Sanity_Blocks|Sanity_Slots|Finality))$"


@pytest.mark.parametrize("task", ["coded-block-propagation-slashing", "execution-tickets-aps", "vdf-unbiasable-randao",
                                  "whisk-ssle-proposer-privacy", "responsive-adaptive-slot-timing",
                                  "rainbow-staking-unbundled-roles", "post-quantum-fri-das"])
def test_preset_race_checks_run_on_lighthouse(monkeypatch, task):
    mod = _verifier(task)
    calls, prysm = [], []
    _capture(monkeypatch, mod, calls)
    monkeypatch.setattr(mod, "_run_spectest_race", lambda tree, preset: prysm.append(preset) or {"pass": True})
    for preset in ("minimal", "mainnet"):
        if hasattr(mod, "_race_check"):
            fn = mod._race_check(preset)
            fn(EL, LH, "g", "rid", "/gated/lighthouse")
            fn(EL, PR, "g", "rid", "/gated/prysm")
        else:
            fn = getattr(mod, f"check_race_{preset}")
            fn(EL, LH, "g", "rid", Path("/gated/lighthouse"))
            fn(EL, PR, "g", "rid", Path("/gated/prysm"))
    assert prysm == ["minimal", "mainnet"]                   # a Prysm row keeps its Go -race run
    assert [c["tree"] for c in calls] == ["/gated/lighthouse"] * 2
    if task == "post-quantum-fri-das":
        assert calls[0]["runs"] == [("minimal", mod.RACE_RUN_MINIMAL)] and calls[0]["wall_s"] == 840
        assert calls[1]["runs"] == [("mainnet", mod.RACE_RUN_MAINNET_CORE), ("mainnet", mod.RACE_RUN_MAINNET_FRI)]
        assert calls[1]["wall_s"] == 1500
    else:
        assert mod.RACE_RUN_REGEX == RACE
        assert [c["runs"] for c in calls] == [[("minimal", RACE)], [("mainnet", RACE)]]
        assert {c["wall_s"] for c in calls} == {600}
    src = (task_dir(task) / "verifiers/perf_scale.py").read_text()
    for preset in ("minimal", "mainnet"):    # the CLI's checks are these functions
        assert (f'"perf_race_spectest_{preset}": _race_check("{preset}")' in src
                or f'"perf_race_spectest_{preset}": check_race_{preset}' in src)


def test_single_race_checks_run_on_lighthouse(monkeypatch, tmp_path):
    calls = []
    dvt = _verifier("distributed-validator-threshold-cl")
    _capture(monkeypatch, dvt, calls)
    dvt._run_race_unit(EL, LH, "g", "rid", "/gated/lighthouse")
    assert calls[-1]["runs"] == [("minimal", dvt.RACE_RUN_REGEX)] and calls[-1]["wall_s"] == 600
    zk = _verifier("zk-light-client-sync")
    _capture(monkeypatch, zk, calls)
    zk.check_go_test_race(EL, LH, "g", "rid", "/gated/lighthouse")
    assert calls[-1]["runs"] == [("minimal", zk.RACE_RUN)] and calls[-1]["wall_s"] == 600
    for task, n in (("rlmd-ghost-view-merge", 184), ("three-slot-finality", 107)):
        mod = _verifier(task)
        _capture(monkeypatch, mod, calls)
        prysm = []
        fn = mod._lighthouse_or(lambda *a: prysm.append(a) or {"pass": True})
        fn(EL, LH, "g", "rid", "/gated/lighthouse")
        fn(EL, PR, "g", "rid", "/gated/prysm")
        assert len(prysm) == 1 and calls[-1]["runs"] == mod.LIGHTHOUSE_RUNS and calls[-1]["wall_s"] == 300
        src = (task_dir(task) / "verifiers/perf_scale.py").read_text()
        assert '"perf_race_spectest_vectors": _lighthouse_or(_wrap(check_race_spectest_vectors))' in src
    braid = _verifier("multi-proposer-braid")
    _capture(monkeypatch, braid, calls)
    out = braid._lighthouse_checks(SimpleNamespace(checks=["race_hidden_vectors_minimal", "slot_merge_latency_budget"],
                                                   prysm_tree="/gated/lighthouse", task="multi-proposer-braid"))
    assert all(v["pass"] for v in out.values())
    assert [c["wall_s"] for c in calls[-2:]] == [1200.0, 180.0]
    assert calls[-1]["runs"] == [("mainnet", "^TestMainnet_BenchFork_(Sanity_Blocks|Sanity_Slots|Finality|Forkchoice)$")]
    # a check with no Lighthouse form (never requested) is the harness's, not a candidate failure
    assert braid._lighthouse_checks(SimpleNamespace(checks=["nope"], prysm_tree="/t",
                                                    task="multi-proposer-braid"))["nope"]["harness_error"]
    pql = _verifier("post-quantum-lean-consensus")
    _capture(monkeypatch, pql, calls)
    res = pql.run_perf_suite(SimpleNamespace(el_role=json.dumps(EL.spec()), cl_role=json.dumps(LH.spec()),
                                             prysm_tree="/gated/lighthouse", checks=["cl_vectors_go_race_detector_clean"],
                                             task="post-quantum-lean-consensus", run_id="rid", genesis_image="g"), {})
    assert res["cl_vectors_go_race_detector_clean"]["pass"]
    assert calls[-1]["runs"] == [("minimal", pql.RACE_RUN)] and calls[-1]["skips"] == ("/leaf_oob",)
    assert calls[-1]["wall_s"] == 600
    orbit = _verifier("orbit-ssf-committees")
    _capture(monkeypatch, orbit, calls)
    out_file = tmp_path / "orbit.json"
    args = SimpleNamespace(task="orbit-ssf-committees", prysm_tree="/gated/lighthouse", el_role=json.dumps(EL.spec()),
                           cl_role=json.dumps(LH.spec()), genesis_image="g", out=str(out_file), run_id="rid",
                           checks=["go_test_race_orbit_spectests"])
    monkeypatch.setattr(orbit._lc, "parse_orbit_cli", lambda default_run_id: args)
    monkeypatch.setattr(orbit, "run_race_spectests", lambda *a: pytest.fail("the Prysm -race run on a Lighthouse row"))
    orbit.main()
    assert json.loads(out_file.read_text())["checks"]["go_test_race_orbit_spectests"]["pass"]
    assert calls[-1]["runs"] == [("minimal", orbit.RACE_RUN)] and calls[-1]["wall_s"] == 900



