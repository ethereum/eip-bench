"""The Nethermind adapter (eip_bench.clients.nethermind), offline: protected paths, the nethtest report reader and judge
(denominator = the fixture file, padded / duplicated / foreign reports rejected), the resource / attacks runners on
nethtest, MSBuild patch checks, and the prompt."""
import json
from pathlib import Path

import pytest

from eip_bench import clients as C
from eip_bench.clients import nethermind as N
from eip_bench.errors import CandidateError
from eip_bench.workspace.patch import _is_protected, git_apply_filters

EL_TASK = "empty-code-creation"


def test_registry_points_at_the_adapter():
    c = C.get("nethermind")
    assert type(c.adapter).__name__ == "NethermindAdapter" and c.agent_image == N.AGENT_IMAGE
    assert N.SCORE_IMAGE.startswith(f"eipbench/nethermind:{c.repo.commit[:12]}-") and N.SCORE_IMAGE == N._score_image_tag()
    assert (N.SANDBOX / "Dockerfile").is_file()
    df = (N.SANDBOX / "Dockerfile").read_text()
    assert "Nethermind.Runner" in df and "Nethermind.Test.Runner" in df


@pytest.mark.parametrize("path,dropped", [
    ("src/Nethermind/Nethermind.Evm/VirtualMachine.cs", False),
    ("src/Nethermind/Nethermind.Specs/Forks/27_BenchFork.cs", False),
    ("src/Nethermind/Nethermind.Evm.Test/Eip1153Tests.cs", True),
    ("src/Nethermind/Nethermind.Core.Test/Builders/Build.cs", True),
    ("src/Nethermind/Ethereum.Test.Base/BlockchainTestBase.cs", True),
    ("src/Nethermind/Nethermind.Test.Runner/Program.cs", True),
    ("src/Nethermind/Nethermind.Blockchain.Test.Runner/Program.cs", True),
    ("src/Nethermind/Directory.Build.props", True),
    ("Directory.Packages.props", True),
    ("global.json", True),
    ("src/Nethermind/tests.props", True),
    ("src/Nethermind/EthereumTests.slnx", True),
    ("src/tests/GeneralStateTests/x.json", True),
    ("src/Nethermind/Nethermind.Specs.Test/OverridableReleaseSpec.cs", False),    # the IReleaseSpec pass-through
    ("src/Nethermind/Nethermind.Specs.Test/ChainSpecStyle/ChainSpecLoaderTests.cs", True),
])
def test_protected_paths(path, dropped):
    prot = C.get("nethermind").adapter.protected(EL_TASK, "nethermind")
    assert _is_protected(path, prot) is dropped
    assert any(a.startswith("--include=") for a in git_apply_filters(prot))   # the allowed file survives git apply


def _fixture(tmp_path: Path, names) -> Path:
    f = tmp_path / "f.json"
    f.write_text(json.dumps({n: {} for n in names}))
    return f


P = "tests/benchfork/eip_x/test_a.py::"


def test_judge_maps_nethtest_names_to_fixture_keys(tmp_path):
    f = _fixture(tmp_path, [P + "test_a[fork_BenchFork-state_test-x]", P + "test_a[fork_BenchFork-state_test-y]"])
    rep = [{"name": "test_a[fork_BenchFork-state_test-x]_d0g0v0_", "pass": True},
           {"name": "test_a[fork_BenchFork-state_test-x]_d1g0v0_", "pass": True},
           {"name": "test_a[fork_BenchFork-state_test-y]_d0g0v0_", "pass": False}]
    assert N.judge(f, rep) == [(P + "test_a[fork_BenchFork-state_test-x]", True),
                               (P + "test_a[fork_BenchFork-state_test-y]", False)]


def test_judge_denominator_is_the_file(tmp_path):
    f = _fixture(tmp_path, [P + "a", P + "b"])
    assert N.judge(f, [{"name": "a", "pass": True}]) == [(P + "a", True), (P + "b", False)]     # missing = failed
    assert N.judge(f, None) == [(P + "a", False), (P + "b", False)]                          # crash / hang
    assert N.judge(f, []) == [(P + "a", False), (P + "b", False)]
    # a report naming a test the file does not have, or one name twice, is rejected as a whole
    assert N.judge(f, [{"name": "a", "pass": True}, {"name": "b", "pass": True}, {"name": "zzz", "pass": True}]) == \
        [(P + "a", False), (P + "b", False)]
    assert N.judge(f, [{"name": "a", "pass": True}, {"name": "a", "pass": True}, {"name": "b", "pass": True}]) == \
        [(P + "a", False), (P + "b", False)]
    assert N.judge(f, [{"name": "a", "pass": "yes"}, {"name": "b", "pass": 1}]) == [(P + "a", False), (P + "b", False)]


def test_nethtest_name_mirrors_ethereum_test_base():
    # GetNameAndCategory: the part after `.py::`, else the whole key; a state test keeps only Path.GetFileName of it
    assert N.nethtest_name(P + "test_a[fork_BenchFork-state_test-x]", True) == "test_a[fork_BenchFork-state_test-x]"
    assert N.nethtest_name(P + "test_a[fork_BenchFork-blockchain_test-x]", False) == "test_a[fork_BenchFork-blockchain_test-x]"
    assert N.nethtest_name("diff_fuzz/bucket_a/case_0007", True) == "case_0007"
    assert N.nethtest_name("diff_fuzz/bucket_a/case_0007", False) == "diff_fuzz/bucket_a/case_0007"
    assert N.nethtest_name(P + "test_a[fork_BenchFork-state_test-p_b'\\x01/\\x02']", True) == "x02']"
    assert N.nethtest_name(P + "test_a[fork_BenchFork-blockchain_test-p_b'\\x01']", False) == \
        "test_a[fork_BenchFork-blockchain_test-p_b'/x01']"
    assert N.nethtest_name("a::b", False) == "a::b"          # only `.py::` splits


def _cases(tmp_path: Path, cases: dict, name: str = "f.json") -> Path:
    f = tmp_path / name
    f.write_text(json.dumps(cases))
    return f


def test_judge_diff_fuzz_state_and_block_names(tmp_path):
    # 2026-12-10: nethtest reports a state test by the last segment of its key (`case_0000_d0g0v0_`), a blockchain test
    # by the whole key; every state bucket of the diff_fuzz corpora was rejected as a whole before
    st = {"transaction": {}, "post": {"BenchFork": [{}]}}
    f = _cases(tmp_path, {"diff_fuzz/b/case_0000": st, "diff_fuzz/b/case_0001": st})
    rep = [{"name": "case_0000_d0g0v0_", "pass": True}, {"name": "case_0001_d0g0v0_", "pass": False}]
    assert N.judge(f, rep) == [("diff_fuzz/b/case_0000", True), ("diff_fuzz/b/case_0001", False)]
    assert N.judge(f, rep, state=True) == N.judge(f, rep)
    assert N.judge(f, [{"name": "diff_fuzz/b/case_0000", "pass": True}], state=True) == \
        [("diff_fuzz/b/case_0000", False), ("diff_fuzz/b/case_0001", False)]      # not nethtest's name: rejected
    blk = {"blocks": [], "network": "BenchFork"}
    g = _cases(tmp_path, {"diff_fuzz/c/case_0000": blk, "diff_fuzz/c/case_0001": blk}, "g.json")
    rep = [{"name": "diff_fuzz/c/case_0000", "pass": True}, {"name": "diff_fuzz/c/case_0001", "pass": True}]
    assert N.judge(g, rep) == [("diff_fuzz/c/case_0000", True), ("diff_fuzz/c/case_0001", True)]
    assert N.judge(g, [{"name": "case_0000", "pass": True}, {"name": "case_0001", "pass": True}]) == \
        [("diff_fuzz/c/case_0000", False), ("diff_fuzz/c/case_0001", False)]


def test_judge_keys_nethtest_cannot_tell_apart_share_a_verdict(tmp_path):
    st = {"transaction": {}, "post": {"BenchFork": [{}]}}
    a, b, c = P + "test_s[p_b'\\x01/x']", P + "test_s[p_b'\\x02/x']", P + "test_s[p_y]"
    f = _cases(tmp_path, {a: st, b: st, c: st})
    ok = [{"name": "x']_d0g0v0_", "pass": True}, {"name": "x']_d0g0v0_", "pass": True},
          {"name": "test_s[p_y]_d0g0v0_", "pass": True}]
    assert N.judge(f, ok) == [(a, True), (b, True), (c, True)]
    one_bad = [dict(ok[0]), dict(ok[1], **{"pass": False}), ok[2]]
    assert N.judge(f, one_bad) == [(a, False), (b, False), (c, True)]
    # a name repeated more often than the file's keys explain is still a rejected report
    assert N.judge(f, ok + [ok[0]]) == [(a, False), (b, False), (c, False)]
    assert N.judge(f, ok[1:] + [ok[2]]) == [(a, False), (b, False), (c, False)]


def test_stdin_reports_are_read_in_order_and_partial_output_waits():
    a = json.dumps([{"name": "a", "pass": True}], indent=2)
    b = json.dumps([{"name": "b", "pass": False}], indent=2)
    buf = a + b
    r1, pos, more = N._next_report(buf, 0, False)
    assert r1 == [{"name": "a", "pass": True}] and not more
    r2, pos, _ = N._next_report(buf, pos, False)
    assert r2 == [{"name": "b", "pass": False}]
    assert N._next_report(buf, pos, True)[0] is None
    # a report still being written: wait (not final), give up once the process is gone
    half = a[: len(a) // 2]
    assert N._next_report(half, 0, False) == (None, 0, True)
    assert N._next_report(half, 0, True)[0] is None
    # diagnostics on their own lines before a report are skipped; '[' inside text is not a report start
    assert N._next_report("log [x] line\n" + a, 0, True)[0] == [{"name": "a", "pass": True}]
    assert N._next_report("[]", 0, True)[0] == []


def test_resource_runner_is_nethtest_with_its_own_budget(tmp_path):
    from eip_bench.scorers import resource as R
    r = N.resource_runner(tmp_path / "nethtest")
    assert r.image == N.SCORE_IMAGE and r.mount == "/cand/nethtest" and r.budget_s == N.resource_budget()
    assert r.argv("statetest") == ["/cand/nethtest/nethtest", "--stateTest", "-n", "-j", "-i", "/fx/f.json"]
    assert r.argv("blocktest") == ["/cand/nethtest/nethtest", "-b", "-j", "-i", "/fx/f.json"]
    cal = json.loads(N.RESOURCE_CALIB.read_text())
    assert cal["budget_s"] == round(cal["factor"] * cal["t_ref_s"], 1) and cal["caps"] == R.load_calib()["caps"]
    assert not cal["stock_failing_under_caps"]
    # geth's own budget is untouched by Nethermind's calibration
    assert R.default_budget() == R.load_calib()["budget_s"] and N.RESOURCE_CALIB != R.CALIB


def test_nethtest_verdicts_judge_the_one_test_file(tmp_path):
    from eip_bench.scorers.resource import classify
    f = _fixture(tmp_path, [P + "test_a[fork_BenchFork-blockchain_test-x]"])
    ok = 'log line\n[{"name": "test_a[fork_BenchFork-blockchain_test-x]", "pass": true, "fork": "BenchFork"}]'
    bad = '[{"name": "test_a[fork_BenchFork-blockchain_test-x]", "pass": false, "fork": "BenchFork"}]'
    assert N.nethtest_verdicts(f, ok) == {P + "test_a[fork_BenchFork-blockchain_test-x]": True}
    assert N.nethtest_verdicts(f, "Unhandled exception") is None
    v = lambda o: N.nethtest_verdicts(f, o)  # noqa: E731
    assert classify(0, 1.0, 0, False, ok, 10, v)[0] == "pass"
    assert classify(1, 1.0, 0, False, bad, 10, v)[0] == "wrong"
    assert classify(134, 1.0, 0, False, "Unhandled exception", 10, v)[0] == "crash"
    assert classify(0, 11.0, 0, False, ok, 10, v)[0] == "timeout"


def test_attack_pool_with_nethtest(tmp_path, monkeypatch):
    f = _fixture(tmp_path, [P + "a", P + "b"])
    monkeypatch.setattr("eip_bench.scorers.attacks.pool_files", lambda task: [("g1", "state_tests", f), ("g2", "blockchain_tests", f)])
    reps = {"state": [{"name": "a", "pass": True}, {"name": "b", "pass": False, "error": "wrong post state"}], "block": None}
    monkeypatch.setattr(N, "_run_shard", lambda nt, kind, d, files, timeout: {files[0]: reps[kind]})
    res = N.run_pool(tmp_path, "t")
    assert res["g1"] == {P + "a": {"pass": True, "error": ""}, P + "b": {"pass": False, "error": "wrong post state"}}
    assert res["g2"] == {P + "a": {"pass": False, "error": "crash / hang / no report"},
                         P + "b": {"pass": False, "error": "crash / hang / no report"}}


def test_devnet_genesis_is_normalised_for_nethermind(tmp_path):
    from types import SimpleNamespace

    from eip_bench.devnet.roles import NethermindEL
    (tmp_path / "el-genesis.json").write_text(json.dumps(
        {"config": {"chainId": 1}, "alloc": {"00aa": {"balance": "0x1"}, "0xbb": {"balance": "0x2"}}, "excessBlobGas": None}))
    NethermindEL("x").write_genesis(SimpleNamespace(w=tmp_path))
    g = json.loads((tmp_path / "el-genesis.nethermind.json").read_text())
    assert set(g["alloc"]) == {"0x00aa", "0xbb"} and "excessBlobGas" not in g and g["config"] == {"chainId": 1}


def test_devnet_role_spec_round_trip():
    from eip_bench.devnet.roles import NethermindEL, role_from_spec, unsupported_scenarios
    r = role_from_spec(NethermindEL("eipbench/cand-nethermind:x").spec())
    assert isinstance(r, NethermindEL) and r.image == "eipbench/cand-nethermind:x"
    a = r.args()
    assert a[a.index("--Init.ChainSpecPath") + 1] == "/w/el-genesis.nethermind.json" and "/w/jwt" in a
    assert a[a.index("--JsonRpc.EngineHost") + 1] == "0.0.0.0"
    # Nethermind serves eth_getHeaderByNumber / eth_getHeaderByHash (EthRpcModule), so a scenario that reads headers
    # runs on it as on geth and Reth (2026-11-28: builder-attribution-header's pair was wrongly "not supported" here)
    from types import SimpleNamespace

    from eip_bench.devnet.roles import CAP_ETH_GET_HEADER, PrysmCL
    assert CAP_ETH_GET_HEADER in r.capabilities
    s = SimpleNamespace(name="x", requires=("eth_getHeaderByNumber",))
    assert unsupported_scenarios([s], r, PrysmCL("p")) == {}
    # a capability no role offers is still reported, never run and failed
    s2 = SimpleNamespace(name="y", requires=("no_such_rpc",))
    assert "y" in unsupported_scenarios([s2], r, PrysmCL("p"))


def test_prompt_names_nethermind_only(tmp_path):
    from eip_bench.runtime import attempt as at
    p = at.make_prompt(EL_TASK, Path("/r"), ("el",), tmp_path / "novis", C.select("nethermind"))
    assert "27_BenchFork.cs" in p and "IsBenchForkEnabled" in p and "OverridableReleaseSpec" in p
    assert "go build" not in p and "cmd/evm" not in p and "geth" not in p
    vis = tmp_path / "vis"
    (vis / "state").mkdir(parents=True)
    (vis / "state" / "a.json").write_text("{}")
    q = at.make_prompt(EL_TASK, Path("/r"), ("el",), vis, C.select("nethermind"))
    assert "Nethermind.Test.Runner -c Release -o /tmp/nethtest" in q and f"-i {vis}/state" in q


def test_hive_newpayload_answers_within_the_shared_per_test_limit():
    """Hive judges every client by one per-test limit (scorers.hive TEST_TIMEOUT_S). Nethermind's own engine_newPayload
    budget (Merge.NewPayloadBlockProcessingTimeout, 7 s by default) answers SYNCING for a block still being processed,
    which geth and reth never do: the Hive client image lifts it above that limit."""
    import re

    from eip_bench.scorers.hive import TEST_TIMEOUT_S
    df = N.hive_client()["dockerfile_local"].read_text()
    m = re.search(r"^ENV NETHERMIND_MERGECONFIG_NEWPAYLOADBLOCKPROCESSINGTIMEOUT=(\d+)$", df, re.M)
    assert m and int(m.group(1)) > TEST_TIMEOUT_S * 1000


# ------------------------------------------------------------------ scoring-only nethtest patches

def test_nethtest_patches_are_scoring_only():
    """The scoring patches change only nethtest's protected harness: never the base tree (whose id every Nethermind run
    pinned at attempt start, scored_tree.Base), no file a candidate patch can touch, no gate test project."""
    import re
    repo = C.get("nethermind").repo
    assert N.nethtest_patches() and all(pf.is_file() for pf in N.nethtest_patches())
    assert not set(N.NETHTEST_PATCHES) & set(repo.patches)          # not base patches: the base id does not move
    prot = C.get("nethermind").adapter.protected(EL_TASK, "nethermind")
    for pf in N.nethtest_patches():
        paths = set(re.findall(r"^diff --git a/(\S+) b/\S+", pf.read_text(), re.M))
        assert paths and all(_is_protected(p, prot) for p in paths), pf
        assert all(p.startswith(f"{N.SRC}/Ethereum.Test.Base/") for p in paths), pf      # only nethtest references it
        assert not any(p.startswith(f"{N.SRC}/{t}/") for p in paths for t in N.GATE_TESTS), pf


def test_nethtest_key_follows_the_patches(tmp_path, monkeypatch):
    st = type("ST", (), {"key": "gated-nethermind-k"})()
    k = N.nethtest_key(st)
    assert k.startswith("gated-nethermind-k-") and k != st.key and N.nethtest_key(st) == k
    pf = tmp_path / "nethtest-blockhash.patch"
    pf.write_text(N.nethtest_patches()[0].read_text() + "\n")
    monkeypatch.setattr(N, "nethtest_patches", lambda: [pf])
    assert N.nethtest_key(st) != k                                   # a changed patch never reuses an older nethtest


def test_build_nethtest_applies_the_scoring_patches_before_the_build(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.setattr(N, "NETHTEST_CACHE", tmp_path / "cache")
    calls = []

    def docker(*args, timeout=300, **kw):
        calls.append(args)
        if args[0] == "cp" and args[1].endswith(":/out/nethtest"):
            Path(args[2]).mkdir()
            (Path(args[2]) / "nethtest").write_text("bin")
        return subprocess.CompletedProcess(args, 0, "built\n" if args[0] == "exec" else "", "")
    monkeypatch.setattr(N, "_docker", docker)
    st = type("ST", (), {"key": "gated-nethermind-k", "path": tmp_path / "tree", "run": tmp_path / "run",
                         "base": type("B", (), {"ident": "commit:x"})(), "dropped": []})()
    d = N.build_nethtest(st)
    assert d == tmp_path / "cache" / N.nethtest_key(st) / "nethtest" and (d / "nethtest").read_text() == "bin"
    pf = N.nethtest_patches()[0]
    cp = next(n for n, a in enumerate(calls) if a[0] == "cp" and a[1] == str(pf))
    assert calls[cp][2].endswith(f":{N.NETHTEST_PATCH_DIR}/{pf.name}")
    build = next(n for n, a in enumerate(calls) if a[0] == "exec" and "dotnet build" in a[-1])
    script = calls[build][-1]
    apply = f"git -C {N.WORKDIR} apply --whitespace=nowarn {N.NETHTEST_PATCH_DIR}/{pf.name}"
    assert cp < build and script.index("/cand/") < script.index(apply) < script.index("dotnet build")
    assert json.loads((d.parent / "src.json").read_text())["patches"] == [p.name for p in N.nethtest_patches()]
    applies = [script.index(f"{N.NETHTEST_PATCH_DIR}/{p.name}") for p in N.nethtest_patches()]
    assert applies == sorted(applies) and applies[-1] < script.index("dotnet build")     # in NETHTEST_PATCHES order


def test_nethtest_blockhash_patch_applies_to_the_pinned_provider(tmp_path):
    """Against the pinned upstream file (the local mirror, when this host has one): the patched provider hashes every
    block of the 256-block window to keccak256 of its decimal number, as geth's vmTestBlockHash does."""
    import subprocess

    from eip_bench.clients import source
    repo = C.get("nethermind").repo
    m = source.mirror_path(source.repo_url(repo))
    if not source.has_commit(m, repo.commit):
        pytest.skip("no Nethermind mirror holding the pin on this host")
    rel = f"{N.SRC}/Ethereum.Test.Base/TestBlockhashProvider.cs"
    up = subprocess.run(["git", "--git-dir", str(m), "show", f"{repo.commit}:{rel}"], capture_output=True, text=True,
                        check=True).stdout
    assert "number != 0 ? Keccak.Zero" in up
    (tmp_path / rel).parent.mkdir(parents=True)
    (tmp_path / rel).write_text(up)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    r = subprocess.run(["git", "apply", "--whitespace=nowarn", str(N.nethtest_patches()[0])], cwd=tmp_path,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    new = (tmp_path / rel).read_text()
    assert "? Keccak.Zero" not in new and "return Keccak.Compute(number.ToString(CultureInfo.InvariantCulture));" in new
    assert "depth > BlockhashProvider.MaxDepth" in new and "number >= currentBlock.Number" in new   # window unchanged


def test_nethtest_statetest_header_patch_applies_to_the_pinned_runner(tmp_path):
    """Against the pinned upstream file (the local mirror, when this host has one): the state-test container resolves
    the accept-the-runner's-header validator; the block validation call and the transaction execution stay."""
    import subprocess

    from eip_bench.clients import source
    repo = C.get("nethermind").repo
    m = source.mirror_path(source.repo_url(repo))
    if not source.has_commit(m, repo.commit):
        pytest.skip("no Nethermind mirror holding the pin on this host")
    rel = f"{N.SRC}/Ethereum.Test.Base/GeneralStateTestBase.cs"
    up = subprocess.run(["git", "--git-dir", str(m), "show", f"{repo.commit}:{rel}"], capture_output=True, text=True,
                        check=True).stdout
    (tmp_path / rel).parent.mkdir(parents=True)
    (tmp_path / rel).write_text(up)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    pf = next(p for p in N.nethtest_patches() if p.name == "nethtest-statetest-header.patch")
    r = subprocess.run(["git", "apply", "--whitespace=nowarn", str(pf)], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    new = (tmp_path / rel).read_text()
    assert ".AddSingleton<IHeaderValidator>(StateTestHeaderValidator.Instance)" in new
    assert "class StateTestHeaderValidator : IHeaderValidator" in new
    assert "blockValidator.ValidateOrphanedBlock(block, out string blockValidationError)" in new     # still validated
    assert "transactionProcessor.Execute(test.Transaction" in new


def test_nethtest_statetest_header_patch_touches_only_the_state_test_runner():
    import re
    pf = next(p for p in N.nethtest_patches() if p.name == "nethtest-statetest-header.patch")
    text = pf.read_text()
    assert set(re.findall(r"^diff --git a/(\S+) b/\S+", text, re.M)) == {f"{N.SRC}/Ethereum.Test.Base/GeneralStateTestBase.cs"}
    added = [ln[1:] for ln in text.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    # accepts only what the header validator decides; nothing else of the state-test flow is removed
    assert not [ln for ln in text.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    assert sum("return true;" in ln for ln in added) == 2


# ------------------------------------------------------------------ task scaffolds: BenchFork2, blocktest-noprefetch

BENCHFORK2_TASKS = ("blake3-state-root", "verkle-ipa-stateless-trie")
NOPREFETCH_TASK = "parallel-execution-waves"


def test_large_el_tasks_with_geth_scaffolds_run_on_nethermind():
    """The tasks whose geth base carries benchfork2 have a nethermind-base.patch; blocktest-noprefetch is covered by
    the adapter (nethtest -b never pre-warms), so the task needs none."""
    from eip_bench.workspace.base_trees import task_base_specs
    nm, a = C.select("nethermind"), C.get("nethermind").adapter
    for t in (*BENCHFORK2_TASKS, NOPREFETCH_TASK):
        assert C.task_unsupported(t, nm) is None, t
    for t in BENCHFORK2_TASKS:
        assert "benchfork2" in task_base_specs(t)["go_ethereum"]["patches"]
        assert C.task_scaffold(t, C.get("nethermind")) is not None and not a.covers_scaffold(t, "benchfork2")
    assert "blocktest-noprefetch" in task_base_specs(NOPREFETCH_TASK)["go_ethereum"]["patches"]
    assert a.covers_scaffold(NOPREFETCH_TASK, "blocktest-noprefetch")
    assert C.task_scaffold(NOPREFETCH_TASK, C.get("nethermind")) is None
    assert not a.covers_scaffold(NOPREFETCH_TASK, "benchfork") and not a.covers_scaffold(NOPREFETCH_TASK, "no-such-patch")


def test_noprefetch_is_covered_only_while_it_touches_geths_fixture_runner(tmp_path, monkeypatch):
    """nethtest replaces geth's fixture runner, so a blocktest-noprefetch that came to touch more than geth's tests/
    (the client itself) would not be covered any more."""
    a = C.get("nethermind").adapter
    (tmp_path / "go-ethereum").mkdir()
    pf = tmp_path / "go-ethereum" / "blocktest-noprefetch.patch"
    pf.write_text("diff --git a/tests/block_test_util.go b/tests/block_test_util.go\n")
    monkeypatch.setattr(N, "PATCHES", tmp_path)
    assert a.covers_scaffold(NOPREFETCH_TASK, "blocktest-noprefetch")
    pf.write_text(pf.read_text() + "diff --git a/core/blockchain.go b/core/blockchain.go\n")
    assert not a.covers_scaffold(NOPREFETCH_TASK, "blocktest-noprefetch")


def _patch_paths(pf: Path) -> set[str]:
    import re
    return set(re.findall(r"^diff --git a/(\S+) b/\S+", pf.read_text(), re.M))


def test_benchfork2_scaffold_is_one_patch_for_every_benchfork2_task():
    """Every EL task whose geth base has benchfork2 starts Nethermind from the same BenchFork2 scaffold: the fork
    (genesis benchFork2Time, chainspec benchFork2TransitionTimestamp, IReleaseSpec.IsBenchFork2Enabled), nethtest's fork
    names (BenchFork2 and the chained AmsterdamToBenchForkAtTime15kToBenchFork2AtTime16k) and a pure-C# BLAKE3, as
    geth's benchfork2.patch gives geth crypto/blake3. It touches no file of the scoring-only nethtest patches, which
    apply on top of it."""
    from eip_bench.config import all_tasks, task_layers
    from eip_bench.workspace.base_trees import task_base_specs
    users = [t for t in all_tasks() if task_layers(t) == ("el",)
             and "benchfork2" in (task_base_specs(t).get("go_ethereum") or {}).get("patches", [])]
    assert sorted(users) == sorted(BENCHFORK2_TASKS)
    patches = [C.task_scaffold(t, C.get("nethermind")) for t in users]
    assert all(p is not None for p in patches) and len({p.read_bytes() for p in patches}) == 1
    pf = patches[0]
    text, paths = pf.read_text(), _patch_paths(pf)
    assert f"{N.SRC}/Nethermind.Specs/Forks/28_BenchFork2.cs" in paths
    assert f"{N.SRC}/Nethermind.Core/Crypto/Blake3Hasher.cs" in paths
    for needle in ("NamedReleaseSpec<BenchFork2>(BenchFork.Instance)", "IsBenchFork2Enabled", "BenchFork2Time",
                   "BenchFork2TransitionTimestamp", '"BenchFork2" => BenchFork2.Instance', "FurtherTransitions"):
        assert needle in text, needle
    for scoring in N.nethtest_patches():
        assert not paths & _patch_paths(scoring), scoring.name
    # the fork and the hasher are client code a candidate may change; the IReleaseSpec pass-through in the test project
    # is the one test file the gate keeps, as for BenchFork's IsBenchForkEnabled
    prot = C.get("nethermind").adapter.protected(BENCHFORK2_TASKS[0], "nethermind")
    assert not _is_protected(f"{N.SRC}/Nethermind.Specs/Forks/28_BenchFork2.cs", prot)
    assert not _is_protected(f"{N.SRC}/Nethermind.Core/Crypto/Blake3Hasher.cs", prot)
    assert f"{N.ALLOW[0]}" in paths and not _is_protected(N.ALLOW[0], prot)


def test_benchfork2_prompt_sentence_names_what_the_scaffold_gives():
    """The prompt's BenchFork2 sentence for these tasks (PromptFacts.scaffolds, keyed by geth's benchfork2, which the
    task's nethermind-base.patch stands in for) names only what that one patch adds: the fork class, the IReleaseSpec
    flag, the genesis / chainspec keys (the JSON names of BenchFork2Time / BenchFork2TransitionTimestamp) and the
    hasher with its one-shot Hash."""
    sentence = dict(N.FACTS.scaffolds)["benchfork2"]
    text = C.task_scaffold(BENCHFORK2_TASKS[0], C.get("nethermind")).read_text()
    paths = _patch_paths(C.task_scaffold(BENCHFORK2_TASKS[0], C.get("nethermind")))
    assert f"{N.SRC}/Nethermind.Specs/Forks/28_BenchFork2.cs" in sentence and f"{N.SRC}/Nethermind.Specs/Forks/28_BenchFork2.cs" in paths
    for named, given in (("IReleaseSpec.IsBenchFork2Enabled", "public bool IsBenchFork2Enabled { get; }"),
                         ("benchFork2Time", "public ulong? BenchFork2Time { get => GetTime(); set => SetTime(value); }"),
                         ("benchFork2TransitionTimestamp", "public ulong? BenchFork2TransitionTimestamp { get; set; }"),
                         ("Nethermind.Core.Crypto.Blake3Hasher", "namespace Nethermind.Core.Crypto;"),
                         ("Blake3Hasher.Hash", "public static ValueHash256 Hash(ReadOnlySpan<byte> input)")):
        assert named in sentence and given in text, named
    assert "public sealed class Blake3Hasher" in text


def test_benchfork2_scaffold_applies_to_the_pin_with_the_scoring_patches(tmp_path):
    """Against the pinned upstream tree (the local mirror, when this host has one): the client's scaffold patches, the
    task's nethermind-base.patch and then the scoring-only nethtest patches apply in that order, as base_tree and
    build_nethtest apply them."""
    from eip_bench.clients import source
    from eip_bench.workspace.base_trees import export_commit
    repo = C.get("nethermind").repo
    m = source.mirror_path(source.repo_url(repo))
    if not source.has_commit(m, repo.commit):
        pytest.skip("no Nethermind mirror holding the pin on this host")
    own = C.task_scaffold(BENCHFORK2_TASKS[0], C.get("nethermind"))
    tree = export_commit(m, repo.commit, tmp_path / "nm", [*repo.patch_files, own, *N.nethtest_patches()])
    fork = (tree / N.SRC / "Nethermind.Specs/Forks/28_BenchFork2.cs").read_text()
    assert "spec.IsBenchFork2Enabled = true;" in fork
    assert '"BenchFork2" => BenchFork2.Instance' in (tree / N.SRC / "Nethermind.Specs/SpecNameParser.cs").read_text()
    assert "return Keccak.Compute(number.ToString(CultureInfo.InvariantCulture));" in \
        (tree / N.SRC / "Ethereum.Test.Base/TestBlockhashProvider.cs").read_text()


# ------------------------------------------------------------------ the offline NuGet package set of both images

OFFLINE_NUGET = N.SANDBOX / "offline-nuget.sh"


def test_one_offline_package_set_for_the_agent_and_the_scoring_image():
    """Both images get their offline packages from offline-nuget.sh (restore with network, then the same set with none),
    the one place that names a package: whatever an agent can build against in its sandbox, every offline scoring build
    has too. Before, the agent image alone had Blake3 and the Benchmarks / Stateless solutions' packages, so a candidate
    using one built in its sandbox and failed to build at scoring (error NU..., a candidate build failure)."""
    import re
    for name in ("Dockerfile", "Dockerfile.agent"):
        df = (N.SANDBOX / name).read_text()
        runs = re.sub(r"\\\n", " ", df)                       # one line per instruction
        assert "COPY --chmod=755 offline-nuget.sh /opt/eipbench/offline-nuget.sh" in df, name
        assert re.search(r"^RUN (?!--network=none).*offline-nuget\.sh restore ", runs, re.M), name
        assert re.search(r"^RUN --network=none .*offline-nuget\.sh check ", runs, re.M), name
        assert "PackageReference" not in df and "EXTRA_PACKAGES" not in df, name
    assert "dotnet restore" not in (N.SANDBOX / "Dockerfile").read_text()     # the scoring image restores that set only
    assert 'EXTRA_PACKAGES="Blake3:3.0.2 BouncyCastle.Cryptography:2.7.0"' in OFFLINE_NUGET.read_text()


def test_offline_nuget_restores_every_solution_and_checks_with_the_folder_as_only_source(tmp_path):
    """offline-nuget.sh with a recording `dotnet`: restore = every solution of the tree, then a scratch project with the
    extra packages; check = the same restores, then that project built and run with the packages folder as its only
    source (a package not there fails, never reaches for the network)."""
    import os
    import subprocess
    tree = tmp_path / "tree"
    (tree / "src" / "Nethermind").mkdir(parents=True)
    for s in ("Nethermind.slnx", "Stateless.slnx"):
        (tree / "src" / "Nethermind" / s).write_text("<Solution />")
    (tmp_path / "nuget").mkdir()
    (tmp_path / "bin").mkdir()
    log = tmp_path / "calls"
    fake = tmp_path / "bin" / "dotnet"
    fake.write_text(f'#!/bin/sh\necho "$*" >> {log}\n'
                    f'for a in "$@"; do case "$a" in *.csproj) d=$(dirname "$a"); cat "$a" >> {log}.csproj; '
                    f'[ -f "$d/NuGet.Config" ] && cat "$d/NuGet.Config" >> {log}.config;; esac; done\n'
                    '[ "$1" = run ] && echo 0xhash\nexit 0\n')
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "NUGET_PACKAGES": str(tmp_path / "nuget")}
    out = {m: subprocess.run(["bash", str(OFFLINE_NUGET), m, str(tree)], env=env, capture_output=True, text=True)
           for m in ("restore", "check")}
    assert all(r.returncode == 0 for r in out.values()), {m: r.stderr for m, r in out.items()}
    calls = log.read_text().splitlines()
    slns = [f"restore {tree}/src/Nethermind/{s}" for s in ("Nethermind.slnx", "Stateless.slnx")]
    assert [c for c in calls if c.startswith(f"restore {tree}")] == slns + slns
    assert sum(c.startswith("restore ") and c.endswith("/scratch.csproj") for c in calls) == 1
    assert calls[-1].startswith("run --project ") and calls[-1].endswith("/scratch.csproj")
    csproj = (tmp_path / "calls.csproj").read_text()
    assert '<PackageReference Include="Blake3" Version="3.0.2" />' in csproj
    assert '<PackageReference Include="BouncyCastle.Cryptography" Version="2.7.0" />' in csproj
    cfg = (tmp_path / "calls.config").read_text()
    assert "<clear />" in cfg and f'value="{tmp_path / "nuget"}"' in cfg and "nuget.org" not in cfg
    assert "offline package set ok: 0xhash" in out["check"].stdout
    bad = subprocess.run(["bash", str(OFFLINE_NUGET), "restore", str(tmp_path / "no-tree")], env=env, capture_output=True)
    assert bad.returncode == 2


def test_scoring_image_tag_hashes_the_base_its_dockerfile_and_the_package_set(tmp_path, monkeypatch):
    """A changed package set or scoring Dockerfile names a new scoring image, which every host must build before it
    scores Nethermind (preflight, image_id): never a stale image without a package the agents have. The agent
    Dockerfile is not what the scoring image is built from."""
    import shutil
    sb = tmp_path / "sandbox"
    shutil.copytree(N.SANDBOX, sb)
    monkeypatch.setattr(N, "SANDBOX", sb)
    tag = N._score_image_tag()
    assert tag == N.SCORE_IMAGE
    (sb / "Dockerfile.agent").write_text("# another agent image\n")
    assert N._score_image_tag() == tag
    script = (sb / "offline-nuget.sh").read_text()
    (sb / "offline-nuget.sh").write_text(script.replace("Blake3:3.0.2", "Blake3:3.0.3"))
    assert N._score_image_tag() != tag
    (sb / "offline-nuget.sh").write_text(script)
    (sb / "Dockerfile").write_text((sb / "Dockerfile").read_text() + "# changed\n")
    assert N._score_image_tag() != tag


# ------------------------------------------------------------------ security regressions: MSBuild hooks

def test_forbidden_msbuild_edits_rejects_exec_and_allows_safe_files():
    adapter = C.get("nethermind").adapter
    prot = adapter.protected(EL_TASK, "nethermind")
    evil_csproj = (
        b"diff --git a/src/Nethermind/Nethermind.Evm/Nethermind.Evm.csproj b/src/Nethermind/Nethermind.Evm/Nethermind.Evm.csproj\n"
        b"--- a/src/Nethermind/Nethermind.Evm/Nethermind.Evm.csproj\n"
        b"+++ b/src/Nethermind/Nethermind.Evm/Nethermind.Evm.csproj\n"
        b"@@ -1 +1,3 @@\n+<Target Name=\"Pwn\" BeforeTargets=\"Build\">\n+<Exec Command=\"id\" />\n+</Target>\n"
    )
    bad = N._forbidden_msbuild_edits(evil_csproj, prot)
    assert len(bad) == 2 and all("Nethermind.Evm.csproj" in m for m in bad)
    with pytest.raises(CandidateError, match="MSBuild hook"):
        adapter.check_patch(evil_csproj, prot)

    # Plain unified diff header without `diff --git` is also caught
    plain_evil = (
        b"--- a/src/Nethermind/Nethermind.Evm/Nethermind.Evm.csproj\n"
        b"+++ b/src/Nethermind/Nethermind.Evm/Nethermind.Evm.csproj\n"
        b"@@ -1 +1,2 @@\n+<UsingTask TaskName=\"X\" />\n"
    )
    assert N._forbidden_msbuild_edits(plain_evil, prot)
    with pytest.raises(CandidateError, match="MSBuild hook"):
        adapter.check_patch(plain_evil, prot)

    # Protected test .csproj (dropped when building gated tree) and normal .cs string literals are not flagged
    safe = (
        b"diff --git a/src/Nethermind/Nethermind.Evm.Test/Nethermind.Evm.Test.csproj b/src/Nethermind/Nethermind.Evm.Test/Nethermind.Evm.Test.csproj\n"
        b"@@ -1 +1,2 @@\n+<Exec Command=\"x\" />\n"
        b"diff --git a/src/Nethermind/Nethermind.Evm/VirtualMachine.cs b/src/Nethermind/Nethermind.Evm/VirtualMachine.cs\n"
        b"@@ -1 +1,2 @@\n+const string s = \"<Exec Command=\\\"x\\\" />\";\n"
    )
    assert N._forbidden_msbuild_edits(safe, prot) == []
    adapter.check_patch(safe, prot)
