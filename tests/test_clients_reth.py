"""The Reth adapter: wiring, protected paths, cargo config, pin compatibility, and component runners. No Docker."""
import contextlib
import json
import re
import tomllib
from pathlib import Path

import pytest

from eip_bench import clients as C
from eip_bench.clients import reth as R
from eip_bench.errors import CandidateError
from eip_bench.workspace.patch import _is_protected, patch_paths

EL_TASK = "empty-code-creation"


def test_registry_entry_points_at_the_adapter():
    c = C.get("reth")
    assert isinstance(c.adapter, R.RethAdapter) and c.checkouts == R.CHECKOUTS
    assert c.repo.patches == ("benchfork", "eest-runner", "genesis-raw-code", "runner-new-types", "eest-engine-check")
    assert C.repo_of("evm2").patches == ("benchfork", "runner-new-types", "runner-literal-defaults")
    assert all(p.is_file() for r in c.repos for p in r.patch_files)
    assert c.checkouts == ("reth", "evm2", "alloy-hardforks", "alloy", "reth-core")
    assert c.agent_image == "eipbench/agent-reth:alloy"
    assert "target" in c.adapter.cache_dirs and "/target" in c.adapter.rsync_excludes


def test_protected_paths(monkeypatch):
    a = C.get("reth").adapter
    rp, ep, hp, ap, cp = (a.protected(EL_TASK, c) for c in R.CHECKOUTS)
    for p in ("testing/eest-runner/src/main.rs", "testing/ef-tests/src/cases/blockchain_test.rs", "crates/foo/tests/it.rs",
              "crates/foo/src/tests.rs", "crates/foo/testdata/x.json", ".cargo/config.toml", "rust-toolchain.toml"):
        assert _is_protected(p, rp), p
    for p in ("crates/chainspec/src/spec.rs", "crates/storage/db-common/src/init.rs", "Cargo.toml", "Cargo.lock",
              "crates/ethereum/evm/src/lib.rs"):
        assert not _is_protected(p, rp), p
    assert _is_protected("crates/eest/src/tx.rs", ep) and not _is_protected("crates/evm2/src/evm/mod.rs", ep)
    assert not _is_protected("crates/hardforks/src/ethereum.rs", hp)
    # alloy/ and reth-core/: editable sources, their tests and test data protected like every checkout's
    for p in ("crates/consensus/src/transaction/envelope.rs", "crates/consensus/src/block/header.rs",
              "crates/rpc-types-engine/src/payload.rs", "crates/eips/src/eip2718.rs", "Cargo.toml"):
        assert not _is_protected(p, ap), p
    for p in ("crates/codecs/src/alloy/header.rs", "crates/primitives-traits/src/transaction/signed.rs"):
        assert not _is_protected(p, cp), p
    for prot in (ap, cp):
        for p in ("crates/consensus/testdata/7594rlp/1.rlp", "crates/provider/tests/it/main.rs", ".cargo/config.toml"):
            assert _is_protected(p, prot), p
    monkeypatch.setattr(R, "task_config", lambda t: {"reth_gate_allow": ["evm2/crates/eest/src/tx.rs"]})
    ep2 = a.protected(EL_TASK, "evm2")
    assert not _is_protected("crates/eest/src/tx.rs", ep2) and _is_protected("crates/eest/src/types.rs", ep2)
    assert a.protected(EL_TASK, "reth") == rp


# reth/Cargo.toml as the base has it (the [patch] tables at the end) and as the three published rows whose [patch]
# change scored every component 0 changed it: a workspace exclude, a [patch] path moved, a [patch] entry added
BASE_CARGO = """[workspace]
members = ["bin/reth"]
exclude = ["docs/cli"]

[workspace.dependencies]
alloy-eip7928 = { version = "0.4.10", default-features = false }

# eip-bench: evm2 and alloy-hardforks are local checkouts next to this tree
[patch."https://github.com/alloy-rs/evm2"]
evm2 = { path = "../evm2/crates/evm2" }
evm2-eest = { path = "../evm2/crates/eest" }

[patch.crates-io]
alloy-hardforks = { path = "../alloy-hardforks/crates/hardforks" }
# reth-core
reth-codecs = { git = "https://github.com/paradigmxyz/reth-core", rev = "5dabd396" }
"""
CAND_CARGO = (BASE_CARGO.replace('exclude = ["docs/cli"]', 'exclude = ["docs/cli", "vendor"]')
              .replace('"../evm2/crates/eest"', '"../evm2/crates/eest-compat"')
              .replace("[patch.crates-io]\n", '[patch.crates-io]\nalloy-eip7928 = { path = "vendor/alloy-eip7928" }\n')
              + '\n[profile.release]\nlto = "thin"\n')
CARGO_DROPPED = ["Cargo.toml [patch] crates-io alloy-eip7928", "Cargo.toml [patch] https://github.com/alloy-rs/evm2 evm2-eest"]


def _cargo_trees(tmp_path, cand_text):
    base, cand = tmp_path / "base", tmp_path / "cand"
    for d, text in ((base, BASE_CARGO), (cand, cand_text)):
        d.mkdir(exist_ok=True)
        (d / "Cargo.toml").write_text(text)
    return base, cand


def test_a_changed_cargo_patch_section_is_dropped_and_the_rest_of_cargo_toml_kept(tmp_path):
    """H5 (#316): the scored build gets the candidate's reth/Cargo.toml with the base's [patch] tables (a changed [patch]
    used to score every component 0). Only a file the base's tables cannot be restored in still fails the candidate."""
    base, cand = _cargo_trees(tmp_path, CAND_CARGO)
    assert R.scored_cargo_toml(base, base) is None
    got, want = tomllib.loads(R.scored_cargo_toml(cand, base).decode()), tomllib.loads(BASE_CARGO)
    assert got["patch"] == want["patch"] and got["workspace"]["dependencies"] == want["workspace"]["dependencies"]
    assert got["workspace"]["exclude"] == ["docs/cli", "vendor"] and got["profile"] == {"release": {"lto": "thin"}}
    assert R._patch_changes(R._cargo_patch(cand), R._cargo_patch(base)) == CARGO_DROPPED
    for broken in (CAND_CARGO + "[[[",                                                 # not TOML
                   'patch.crates-io.alloy-hardforks = { path = "evil" }\n' + BASE_CARGO):   # [patch] as dotted keys
        (cand / "Cargo.toml").write_text(broken)
        with pytest.raises(CandidateError, match=r"cannot be restored"):
            R.scored_cargo_toml(cand, base)


def test_the_gated_trees_record_the_dropped_cargo_patch_entries(tmp_path):
    """The direct row's `dropped` names the [patch] entries no scored build got, next to the protected paths."""
    from types import SimpleNamespace
    base, cand = _cargo_trees(tmp_path, CAND_CARGO)
    st = SimpleNamespace(dropped=["testing/ef-tests/src/lib.rs"], path=cand, base=SimpleNamespace(src=base),
                         patch=b"diff --git a/Cargo.toml b/Cargo.toml\n--- a/Cargo.toml\n+++ b/Cargo.toml\n")
    gt = object.__new__(R.GatedTrees)
    gt.trees = {"reth": st, "evm2": SimpleNamespace(dropped=[])}
    assert gt.dropped == {"reth": ["testing/ef-tests/src/lib.rs", *CARGO_DROPPED]}
    st.patch, st.path = b"diff --git a/crates/x.rs b/crates/x.rs\n", None   # Cargo.toml untouched: the tree is not read
    assert gt.dropped == {"reth": ["testing/ef-tests/src/lib.rs"]}


class _FakeBox:
    """Box stand-in: records what binaries() lays into the build container."""

    def __init__(self, seen):
        self.seen = seen

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def put_trees(self, trees):
        self.seen["trees"] = trees

    def put_bytes(self, path, data):
        self.seen[path] = data.decode()


def test_cargo_patch_section_and_tamper_check(tmp_path, monkeypatch):
    t = tmp_path / "Cargo.toml"
    t.write_text('[package]\nname = "x"\n[patch.crates-io]\nalloy-hardforks = { path = "../alloy-hardforks/crates/hardforks" }\n')
    a = R._cargo_patch(tmp_path)
    t.write_text('[package]\nname = "y"\n[patch.crates-io]\nalloy-hardforks = { path = "../alloy-hardforks/crates/hardforks" }\n')
    assert R._cargo_patch(tmp_path) == a
    t.write_text('[package]\nname = "y"\n[patch.crates-io]\nalloy-hardforks = { path = "crates/my-copy" }\n')
    assert R._cargo_patch(tmp_path) != a

    # binaries() builds a candidate that altered reth/Cargo.toml [patch] with the base's [patch] tables, and rejects one
    # whose Cargo.toml they cannot be restored in with CandidateError before touching Docker
    base = tmp_path / "base"
    cand = tmp_path / "cand"
    base.mkdir()
    cand.mkdir()
    (base / "Cargo.toml").write_text('[package]\nname = "reth"\n[patch.crates-io]\nalloy-hardforks = { path = "../alloy-hardforks" }\n')
    (cand / "Cargo.toml").write_text('[package]\nname = "reth"\n[patch.crates-io]\nalloy-hardforks = { path = "evil" }\n')
    gt = type("GT", (), {
        "key": "reth-tamper-key",
        "trees": {"reth": type("ST", (), {"base": type("B", (), {"src": base})(), "path": cand})()},
        "paths": lambda self: {"reth": cand},
    })()
    monkeypatch.setattr(R, "BINS", tmp_path / "bins")
    monkeypatch.setattr(R, "_image_id", lambda: "sha256:fake")
    seen = {}
    monkeypatch.setattr(R, "_CargoSlot", contextlib.nullcontext)
    monkeypatch.setattr(R, "Box", lambda: _FakeBox(seen))
    monkeypatch.setattr(R, "release_build", lambda box, gt, d: seen.setdefault("built", d))
    assert R.binaries(gt) == seen["built"] and seen["trees"] == {"reth": cand}
    assert seen[f"{R.WORKDIR}/reth/Cargo.toml"] == ('[package]\nname = "reth"\n\n[patch.crates-io]\n'
                                                   'alloy-hardforks = { path = "../alloy-hardforks" }\n')
    (cand / "Cargo.toml").write_text('[package\nname = "reth"\n')
    monkeypatch.setattr(R, "Box", lambda: pytest.fail("Docker touched"))
    with pytest.raises(CandidateError, match=r"\[patch\] section"):
        R.binaries(gt)


def test_hive_gets_the_reth_binaries_whatever_direct_scored(monkeypatch):
    """H5 (#316): Reth's Hive client is built from the gated trees whenever the task has block fixtures (it used to be
    built only after a perfect direct)."""
    monkeypatch.setattr(R, "binaries", lambda gt: Path("/bins"))
    a = C.get("reth").adapter
    assert a._hive_args(object(), True)[0] == Path("/bins")
    assert a._hive_args(object(), False)[0] is None


def test_prompt_names_the_five_checkouts_and_the_rules(tmp_path):
    from eip_bench.runtime.attempt import make_prompt
    p = make_prompt(EL_TASK, tmp_path, ("el",), tmp_path / "vis", C.select("reth"))
    assert "five checkouts in the current directory: reth/ (Reth, the client), evm2/" in p
    assert "alloy/ (the alloy crates Reth uses" in p and "reth-core/ (Reth's primitive traits and database codecs)" in p
    assert ".cargo/config.toml in this directory (the harness's, fixed: in no checkout)" in p
    assert "their own test suites are not run" in p
    assert "cargo reth-build" in p and "jit" in p
    assert "#[cfg(test)]" in p and "reth's testing/" in p and "evm2's crates/eest" in p


def test_devnet_role(tmp_path, monkeypatch):
    """The Reth EL role: built from the run's gated trees (devnet_el_of_run), spec round trip, reth commands."""
    from eip_bench.devnet.roles import RethEL, role_from_spec
    from eip_bench.plugins import components
    role = role_from_spec(RethEL("eipbench/cand-reth:x").spec())
    assert isinstance(role, RethEL) and role.names == ("reth", "reth2") and "eth_getHeaderByNumber" in role.capabilities
    cmd = role._cmd()[1]
    assert "reth init --chain /w/el-genesis.json" in cmd and "--authrpc.jwtsecret /w/jwt" in cmd and "txpool" in cmd
    # pair_devnet takes the run-level hook of a multi-checkout EL client
    seen = {}

    class ST:
        def __init__(self, run, task, c):
            self.path = tmp_path / c

        def __enter__(self):
            return self

        def __exit__(self, *e):
            pass

    def fake_score_pair(run, task, el_role, cl_role, scenarios, **kw):
        seen["el"] = el_role({})
        return type("R", (), {"per_scenario": {}, "details": {}, "score": 0.0, "seconds": 0})()
    monkeypatch.setattr(components, "ScoredTree", ST)
    monkeypatch.setattr("eip_bench.scorers.devnet.score_pair", fake_score_pair)
    monkeypatch.setattr(R.RethAdapter, "devnet_el_of_run", lambda self, run, task, t, x: ("of_run", run, task))
    components.pair_devnet(tmp_path, EL_TASK, C.get("reth"), C.get("prysm"))
    assert seen["el"] == ("of_run", tmp_path, EL_TASK)


# ------------------------------------------------------------------ alloy/ and reth-core/: editable checkouts

def test_cargo_config_patches_the_alloy_and_reth_core_crates_of_reths_lock():
    """The harness's cargo config takes every alloy-rs/alloy crate of reth's Cargo.lock (all alloy-* 2.5.0 packages
    from crates.io) and every reth-core crate reth's [patch] takes from git from the alloy/ and reth-core/ checkouts, at
    exactly the locked versions, and points evm2's git URL at evm2/ as reth's own [patch] does."""
    cfg = tomllib.loads(R.CARGO_CONFIG)
    crates = cfg["patch"]["crates-io"]
    assert cfg["patch"]["https://github.com/alloy-rs/evm2"] == {"evm2": {"path": "evm2/crates/evm2"}}
    assert set(crates) == {f"alloy-{d}" for d in R.ALLOY_CRATES} | {f"reth-{d}" for d in R.RETH_CORE_CRATES}
    assert all(v["path"].startswith(("alloy/crates/", "reth-core/crates/")) and set(v) == {"path"} for v in crates.values())
    try:
        trees = {c: C.base_tree(EL_TASK, c) for c in ("reth", "alloy", "reth-core")}
    except Exception:  # noqa: BLE001  offline host without the mirrors: the static part above still holds
        pytest.skip("no reth / alloy / reth-core base trees")
    lock = tomllib.loads((trees["reth"] / "Cargo.lock").read_text())["package"]
    alloy_ws = tomllib.loads((trees["alloy"] / "Cargo.toml").read_text())["workspace"]
    locked = {p["name"]: p for p in lock}
    want = {n for n, p in locked.items() if n.startswith("alloy-") and p["version"] == alloy_ws["package"]["version"]
            and p.get("source", "").startswith("registry+") and (trees["alloy"] / "crates" / n[len("alloy-"):]).is_dir()}
    want |= {n for n, p in locked.items() if "paradigmxyz/reth-core" in p.get("source", "")}
    assert set(crates) == want
    for name, v in crates.items():
        root = trees["alloy"] if v["path"].startswith("alloy/") else trees["reth-core"]
        man = tomllib.loads((root / v["path"].split("/", 1)[1] / "Cargo.toml").read_text())["package"]
        version = man["version"]
        if isinstance(version, dict):     # version.workspace = true
            version = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["package"]["version"]
        assert (man["name"], version) == (name, locked[name]["version"]), name


def test_cargo_config_sits_beside_the_checkouts_in_every_image(tmp_path):
    """The agent's run dir gets the config next to its checkouts (in no checkout, so in no diff); the scoring and agent
    images get the same file from build.sh, at /work/.cargo and beside the warm trees."""
    a = C.get("reth").adapter
    assert a.workspace_files() == {".cargo/config.toml": R.CARGO_CONFIG} and R.CARGO_CONFIG_PATH == ".cargo/config.toml"
    assert C.get("nethermind").adapter.workspace_files() == {} and C.get("lighthouse").adapter.workspace_files() == {}
    sandbox = Path(__file__).resolve().parents[1] / "sandbox" / "reth"
    scoring, agent, build = ((sandbox / f).read_text() for f in ("Dockerfile", "Dockerfile.agent", "build.sh"))
    assert "COPY --from=cargo-config config.toml /work/.cargo/config.toml" in scoring
    for c in R.CHECKOUTS:
        assert f"COPY --from={c} / /work/{c}\n" in scoring and f"--mount=type=bind,from={c},target=/ro/{c}" in agent
        assert f'--build-context "{c}=$' in build
    assert "/tmp/warm/.cargo/config.toml" in agent and "/tmp/f/.cargo/config.toml" in agent
    assert "CARGO_CONFIG" in build and '-t "$IMAGE"' in build
    # reth's own lock is fetched before the config, so the registry also holds crates.io alloy and git reth-core; the
    # fetch records the edges the protected scaffold patches add and stops on any moved locked package (not --locked)
    for text, config_step in ((scoring, "COPY --from=cargo-config"),
                              (agent, "cp /ro/cargo-config/config.toml /tmp/f/.cargo")):
        assert text.index("> /tmp/lock.base") < text.index(config_step)
        assert "cmp -s /tmp/lock.base /tmp/lock.now" in text and "cargo fetch --locked" not in text


def test_scoring_image_is_named_by_its_base_trees(monkeypatch, tmp_path):
    assert R.IMAGE == R._image_tag() and R.IMAGE.startswith("eipbench/reth:alloy-") and len(R.IMAGE.split("-")[-1]) == 12
    monkeypatch.setattr(R, "CARGO_CONFIG", R.CARGO_CONFIG + "# changed\n")
    assert R._image_tag() != R.IMAGE
    monkeypatch.undo()
    # the build itself (cargo features): a changed Dockerfile names a new image, so no stale binaries are reused
    (tmp_path / "Dockerfile").write_bytes((R.SANDBOX / "Dockerfile").read_bytes() + b"# changed\n")
    monkeypatch.setattr(R, "SANDBOX", tmp_path)
    assert R._image_tag() != R.IMAGE


def test_scoring_build_keeps_reths_js_tracer_without_jit():
    """2026-12-01: --no-default-features had dropped js-tracer with jit, so every `debug_trace*` call with a JS tracer
    failed on every Reth candidate ("JS Tracer is not enabled"; geth's JS tracers are built in)."""
    m = re.search(r'^ARG RETH_FEATURES="([^"]+)"', (R.SANDBOX / "Dockerfile").read_text(), re.M)
    feats = set(m.group(1).split(","))
    assert "reth/js-tracer" in feats and "reth/jit" not in feats


def test_a_run_scores_only_on_the_base_it_was_pinned_to(tmp_path, monkeypatch):
    """A run pinned to another reth base id than the current one (another scaffold patch set, a bare commit, an unknown
    id) is refused: it is attempted again on the current base."""
    from eip_bench.workspace import scored_tree as ST
    from eip_bench.workspace.base_trees import export_id
    reth = C.repo_of("reth")
    base = tmp_path / "base"
    base.mkdir()
    (base / ".exported").write_text(export_id(reth.commit, reth.patch_files) + "\n")
    monkeypatch.setattr(C, "base_tree", lambda task, checkout: base)
    monkeypatch.setattr(ST, "WORK", tmp_path)
    run = tmp_path / "runs" / "r1"
    for pin, ok in ((export_id(reth.commit, reth.patch_files), True), (export_id(reth.commit, reth.patch_files[:3]), False),
                    (reth.commit, False), ("x" * 40, False)):
        ST.recorded_base_path(run).parent.mkdir(parents=True, exist_ok=True)
        ST.recorded_base_path(run).write_text(json.dumps({"reth": pin}))
        if ok:
            assert ST.Base(run, EL_TASK, "reth").src == base
        else:
            with pytest.raises(ST.ScoredTreeError, match="does not match the id pinned"):
                ST.Base(run, EL_TASK, "reth")


# ------------------------------------------------------------------ the engine-tree check of blockchain tests

def test_no_engine_runner_differs_from_evm_runner_only_in_the_blocktest_subcommand(tmp_path):
    from eip_bench.scorers import resource as RS
    bin_ = tmp_path / "eest-runner"
    bin_.write_text("")
    plain, own = RS.evm_runner(bin_), R.no_engine_runner(bin_)
    assert (own.path, own.mount, own.image, own.verdicts, own.budget_s) == (
        plain.path, plain.mount, plain.image, plain.verdicts, plain.budget_s)
    assert own.argv("statetest") == plain.argv("statetest") == ["/cand/evm", "statetest", "/fx/f.json"]
    assert plain.argv("blocktest") == ["/cand/evm", "blocktest", "/fx/f.json"]
    assert own.argv("blocktest") == ["/cand/evm", "blocktest-no-engine", "/fx/f.json"]
    assert R.no_engine_runner(bin_, R.IMAGE).image == R.IMAGE
    assert R.NO_ENGINE_ATTACKS == {"state_tests": "statetest", "blockchain_tests": "blocktest-no-engine"}
    # a task that declares no item limit of its own runs exactly that
    assert R.no_engine_runner(bin_, task=EL_TASK).argv("blocktest") == own.argv("blocktest")
    assert R.no_engine_attack_cmds(EL_TASK) == R.NO_ENGINE_ATTACKS and R.bal_item_limit_args(EL_TASK) == ()


def test_a_declared_item_limit_reaches_every_blocktest_run(tmp_path):
    """parallel-execution-waves declares its spec's EIP-7928 item limit (4 * gas_limit // 2000, task.yaml
    bal_item_limit): every Reth blockchain-test run of the task gets `--bal-item-limit 4/2000` before the file (the
    strict checks' bound wherever the engine tree gives no verdict); state tests and undeclared tasks get nothing."""
    task = "parallel-execution-waves"
    bin_ = tmp_path / "eest-runner"
    bin_.write_text("")
    assert R.bal_item_limit_args(task) == ("--bal-item-limit", "4/2000")
    own = R.no_engine_runner(bin_, R.IMAGE, task)
    assert own.argv("blocktest") == ["/cand/evm", "blocktest-no-engine", "--bal-item-limit", "4/2000", "/fx/f.json"]
    assert own.argv("statetest") == ["/cand/evm", "statetest", "/fx/f.json"]
    assert R.no_engine_attack_cmds(task) == {"state_tests": "statetest",
                                             "blockchain_tests": ("blocktest-no-engine", "--bal-item-limit", "4/2000")}
    assert R.NO_ENGINE_ATTACKS["blockchain_tests"] == "blocktest-no-engine"      # the shared default is not mutated


def test_the_agent_runs_its_fixtures_as_direct_does():
    """The prompt's fixture command is direct's: `blocktest`, with the engine-tree check."""
    assert "eest-runner blocktest {vis}/block/*.json" in R.FACTS.fixture_run
    assert "no-engine" not in R.FACTS.fixture_run


@pytest.fixture
def wired(tmp_path, monkeypatch):
    """The Reth adapter's components with every scorer replaced by a recorder of what it was handed."""
    from eip_bench import config as CFG
    from eip_bench.plugins import components as PC
    from eip_bench.scorers import attacks as SA
    from eip_bench.scorers import byzantine_security as BS
    from eip_bench.scorers import diff_fuzz as DF
    from eip_bench.scorers import perf_scale as PS
    from eip_bench.scorers import resource as RS
    from eip_bench.workspace import scored_tree as ST
    bins = tmp_path / "bins"
    bins.mkdir()
    (bins / "eest-runner").write_text("")
    seen: dict = {}

    class GT:
        key, dropped = "reth-key", {}

        def __init__(self, run, task):
            self.task = task

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass
    monkeypatch.setattr(R, "GatedTrees", GT)
    monkeypatch.setattr(R, "binaries", lambda gt: bins)

    class HF:
        path, refreshed = tmp_path / "hidden", False
    monkeypatch.setattr(ST, "hidden_fixtures", lambda run, task: contextlib.nullcontext(HF()))

    def run_hidden(evm, hidden, image=None, block_args=()):
        seen["direct"] = (evm, image)
        seen["direct_block_args"] = block_args
        return {"hidden_pass": 1, "hidden_total": 1, "failed": [], "by_kind": {}}
    monkeypatch.setattr(ST, "run_hidden", run_hidden)
    res = tmp_path / "fixtures-resource" / "state_tests"
    res.mkdir(parents=True)
    (res / "a.json").write_text("{}")
    monkeypatch.setattr(CFG, "task_data", lambda task, kind: tmp_path / kind)

    class Res:
        score, per_fixture, budget_s, extra, passed = 1.0, {}, 1.0, {}, {}

    def score_resource(tree, files, evm=None, **kw):
        seen.setdefault("resource", []).append(evm)
        return Res()
    monkeypatch.setattr(RS, "score_resource", score_resource)
    monkeypatch.setattr(SA, "pool_files", lambda task: [("g", "blockchain_tests", tmp_path / "f.json")])

    def run_pool(evm, task, image=None, cmds=None):
        seen["attacks"] = (evm, image, cmds)
        return {}
    monkeypatch.setattr(SA, "run_pool", run_pool)
    for mod, fn, key in ((DF, "score_diff_fuzz", "diff_fuzz"), (PS, "score_perf_scale", "perf_scale"),
                         (BS, "score_byzantine_security", "byzantine")):
        monkeypatch.setattr(mod, fn, lambda st, task, evm=None, image=None, _k=key, **kw: seen.__setitem__(_k, (evm, image)))
    for mod in (PS, BS):
        monkeypatch.setattr(mod, "load_config", lambda task: {"checks": []})
    for fn in ("format_diff_fuzz", "format_checks_result"):
        monkeypatch.setattr(PC, fn, lambda r: {})
    return seen, bins / "eest-runner"


def test_direct_runs_blocktest_and_the_other_components_blocktest_no_engine(wired):
    """direct hands run_hidden the plain gated eest-runner (`blocktest`: the strict checks AND reth's engine tree);
    resource, attacks (both runs), diff_fuzz, perf_scale and byzantine_security get `blocktest-no-engine`."""
    from eip_bench.scorers.resource import IMAGE as RESOURCE_IMAGE
    seen, runner = wired
    a = C.get("reth").adapter
    a.direct(Path("/run"), EL_TASK)
    assert seen["direct"] == (runner, R.IMAGE) and seen["direct_block_args"] == ()
    a.resource(Path("/run"), EL_TASK)
    a.attacks(Path("/run"), EL_TASK)
    assert seen["attacks"] == (runner, R.IMAGE, R.NO_ENGINE_ATTACKS)
    for r in seen["resource"]:
        assert r.path == runner and r.image == RESOURCE_IMAGE and r.argv("blocktest")[1] == "blocktest-no-engine"
    assert len(seen["resource"]) == 2
    a.diff_fuzz(Path("/run"), EL_TASK)
    a.perf_scale(Path("/run"), EL_TASK)
    a.byzantine_security(Path("/run"), EL_TASK)
    for k in ("diff_fuzz", "perf_scale", "byzantine"):
        evm, image = seen[k]
        assert evm.path == runner and evm.image == R.IMAGE == image and evm.argv("blocktest")[1] == "blocktest-no-engine"


def test_every_component_of_a_task_with_a_declared_item_limit_passes_it(wired):
    """parallel-execution-waves (task.yaml bal_item_limit): direct's blockchain tests, resource, attacks (both runs),
    diff_fuzz, perf_scale and byzantine_security all run `--bal-item-limit 4/2000`."""
    task, limit = "parallel-execution-waves", ["--bal-item-limit", "4/2000"]
    seen, runner = wired
    a = C.get("reth").adapter
    a.direct(Path("/run"), task)
    assert seen["direct"] == (runner, R.IMAGE) and list(seen["direct_block_args"]) == limit
    a.resource(Path("/run"), task)
    a.attacks(Path("/run"), task)
    assert seen["attacks"] == (runner, R.IMAGE, R.no_engine_attack_cmds(task))
    for r in seen["resource"]:
        assert r.argv("blocktest")[1:-1] == ["blocktest-no-engine", *limit]
    for k, fn in (("diff_fuzz", a.diff_fuzz), ("perf_scale", a.perf_scale), ("byzantine", a.byzantine_security)):
        fn(Path("/run"), task)
        evm, _ = seen[k]
        assert evm.argv("blocktest")[1:-1] == ["blocktest-no-engine", *limit]


def test_attack_runs_take_the_clients_subcommands(tmp_path):
    """scorers.attacks: `cmds` names the evm subcommand per fixture kind (a subcommand, or one with its options)."""
    from eip_bench.scorers import attacks as SA
    evm = tmp_path / "evm"
    evm.write_text('#!/bin/sh\nprintf \'[{"name": "t", "pass": true, "fork": "BenchFork", "error": "%s"}]\' "$1"\n')
    evm.chmod(0o755)
    fx = tmp_path / "f.json"
    fx.write_text('{"t": {}}')
    assert SA.run_fixture_file(evm, "blockchain_tests", fx)["t"] == {"pass": True, "error": "blocktest"}
    assert SA.run_fixture_file(evm, "state_tests", fx)["t"]["error"] == "statetest"
    got = SA.run_fixture_file(evm, "blockchain_tests", fx, cmds=R.NO_ENGINE_ATTACKS)
    assert got["t"] == {"pass": True, "error": "blocktest-no-engine"}
    every = tmp_path / "evm-args"            # the whole command line: subcommand, its options, the file last
    every.write_text('#!/bin/sh\nf=""; for a; do f="$a"; done\n'
                     'printf \'[{"name": "t", "pass": true, "fork": "BenchFork", "error": "%s|%s"}]\' "$*" "$f"\n')
    every.chmod(0o755)
    got = SA.run_fixture_file(every, "blockchain_tests", fx, cmds=R.no_engine_attack_cmds("parallel-execution-waves"))
    line, last = got["t"]["error"].split("|")
    assert line.startswith("blocktest-no-engine --bal-item-limit 4/2000 ") and last.endswith("f.json")


# ------------------------------------------------------------------ geth task scaffolds

def test_geths_noprefetch_runner_scaffold_is_covered_and_benchfork2_has_reth_task_scaffolds(tmp_path, monkeypatch):
    """parallel-execution-waves' geth base adds blocktest-noprefetch (geth's `evm blocktest` without the speculative
    prefetcher): Reth's runner executes each block once already, so the task runs on Reth without a reth-base.patch.
    benchfork2 (a second fork + BLAKE3) is not covered: its tasks run on Reth through their own reth-base.patch (with
    evm2- and alloy-hardforks-base.patch). A noprefetch patch that came to touch more than geth's own fixture runner
    (tests/) would not be covered any more."""
    from eip_bench.workspace.base_trees import task_base_specs
    reth, a = C.select("reth"), C.get("reth").adapter
    task = "parallel-execution-waves"
    assert "blocktest-noprefetch" in task_base_specs(task)["go_ethereum"]["patches"]
    assert a.covers_scaffold(task, "blocktest-noprefetch") and C.task_unsupported(task, reth) is None
    assert patch_paths((R.PATCHES / "go-ethereum" / "blocktest-noprefetch.patch").read_bytes()) == \
        ["tests/block_test_util.go"]
    for t in BENCHFORK2_TASKS:
        assert not a.covers_scaffold(t, "benchfork2") and C.default_scaffolds(t, C.get("reth")) == ["benchfork2"]
        assert C.task_scaffold(t, C.get("reth")) is not None and C.task_unsupported(t, reth) is None
        # an EL task uses the EL client alone: the same on Reth + Lighthouse
        assert C.task_unsupported(t, C.select("reth", "lighthouse")) is None
    assert not a.covers_scaffold(task, "benchfork") and not a.covers_scaffold(task, "no-such-patch")
    # what the timed components run (blocktest-no-engine: run_strict alone) has no engine tree at all; the engine check
    # of `blocktest` runs with transaction prewarming off
    assert R.NO_ENGINE["blocktest"] == "blocktest-no-engine"
    assert ".without_prewarming(true)" in (R.PATCHES / "reth" / "eest-engine-check.patch").read_text()
    (tmp_path / "go-ethereum").mkdir()
    (tmp_path / "go-ethereum" / "blocktest-noprefetch.patch").write_text(
        "diff --git a/tests/block_test_util.go b/tests/block_test_util.go\n"
        "diff --git a/core/blockchain.go b/core/blockchain.go\n")
    monkeypatch.setattr(R, "PATCHES", tmp_path)
    assert not a.covers_scaffold(task, "blocktest-noprefetch")


# ------------------------------------------------------------------ the BenchFork2 task scaffolds

BENCHFORK2_TASKS = ("blake3-state-root", "verkle-ipa-stateless-trie")
BF2_CHECKOUTS = ("reth", "evm2", "alloy-hardforks")
STATE_ROOT_RS = "crates/storage/db-common/src/state_root.rs"


def _bf2_patch(checkout: str) -> Path:
    return C.task_scaffold(BENCHFORK2_TASKS[0], C.get("reth"), checkout)


def test_task_scaffolds_reach_every_checkout_of_the_client(tmp_path, monkeypatch):
    """A non-default client's checkout starts from its pin + its scaffold patches + the task's <checkout>-base.patch
    (the main checkout's is <client>-base.patch): Reth's BenchFork2 is wired in reth/, evm2/ and alloy-hardforks/, so a
    patch of reth/ alone could not give it. task_unsupported and the prompt still go by the main checkout's patch."""
    from eip_bench.clients import source
    d = tmp_path / EL_TASK
    d.mkdir()
    monkeypatch.setattr(C, "task_dir", lambda t: tmp_path / t)
    reth = C.get("reth")
    assert all(C.task_scaffold(EL_TASK, reth, c) is None for c in reth.checkouts)
    for c in ("evm2-base.patch", "alloy-hardforks-base.patch"):
        (d / c).write_text("x")
    assert C.task_scaffold(EL_TASK, reth) is None and C.task_scaffold(EL_TASK, reth, "reth") is None
    assert C.task_scaffold(EL_TASK, reth, "evm2") == d / "evm2-base.patch"
    with pytest.raises(ValueError, match="not a checkout of reth"):
        C.task_scaffold(EL_TASK, reth, "prysm")
    (d / "reth-base.patch").write_text("x")
    assert C.task_scaffold(EL_TASK, reth) == C.task_scaffold(EL_TASK, reth, "reth") == d / "reth-base.patch"
    got = []
    monkeypatch.setattr(source, "export_repo", lambda repo, patches: got.append((repo.name, patches)) or tmp_path)
    for c in reth.checkouts:
        C.base_tree(EL_TASK, c)
    own = {"reth": [d / "reth-base.patch"], "evm2": [d / "evm2-base.patch"],
           "alloy-hardforks": [d / "alloy-hardforks-base.patch"]}
    assert got == [(c, [*C.repo_of(c).patch_files, *own.get(c, [])]) for c in reth.checkouts]


def test_no_other_task_has_a_reth_task_scaffold():
    """Only the two EL tasks whose geth base has benchfork2 carry Reth task scaffolds: every other task's Reth base, its
    image and its fixture runners are the client's generic ones, exactly as before."""
    from eip_bench.config import all_tasks
    reth = C.get("reth")
    have = {t for t in all_tasks() if any(C.task_scaffold(t, reth, c) for c in reth.checkouts)}
    assert have == set(BENCHFORK2_TASKS)


def test_benchfork2_scaffold_is_one_set_of_patches_for_every_benchfork2_task():
    """Every EL task whose geth base has benchfork2 starts Reth from the same three patches (one cached base per
    checkout): BenchFork2 in alloy-hardforks, evm2 and reth, and reth_db_common::state_root, from which the protected
    fixture runners take every state root they check. The runner side is protected (testing/, evm2's crates/eest), the
    fork and the state-root functions are client code the candidate changes."""
    from eip_bench.config import all_tasks, task_layers
    from eip_bench.workspace.base_trees import task_base_specs
    users = [t for t in all_tasks() if task_layers(t) == ("el",)
             and "benchfork2" in (task_base_specs(t).get("go_ethereum") or {}).get("patches", [])]
    assert sorted(users) == sorted(BENCHFORK2_TASKS)
    a, reth = C.get("reth").adapter, C.get("reth")
    for checkout in BF2_CHECKOUTS:
        files = [C.task_scaffold(t, reth, checkout) for t in users]
        assert all(f is not None for f in files) and len({f.read_bytes() for f in files}) == 1, checkout
    paths = {c: set(patch_paths(_bf2_patch(c).read_bytes())) for c in BF2_CHECKOUTS}
    assert paths["alloy-hardforks"] == {"crates/hardforks/src/hardfork/ethereum.rs"}
    assert {"crates/evm2/src/spec_id.rs", "crates/eest/src/execute.rs",
            "crates/eest/src/blockchaintest/types.rs"} <= paths["evm2"]
    assert {"crates/chainspec/src/spec.rs", "crates/ethereum/evm/src/convert.rs", STATE_ROOT_RS,
            "testing/ef-tests/src/models.rs", "testing/ef-tests/src/cases/blockchain_test.rs",
            "testing/eest-runner/src/main.rs"} <= paths["reth"]
    runner = {"reth": ("testing/",), "evm2": ("crates/eest/",)}
    for checkout in BF2_CHECKOUTS:
        prot = a.protected(BENCHFORK2_TASKS[0], checkout)
        for p in paths[checkout]:
            assert _is_protected(p, prot) == p.startswith(runner.get(checkout, ("-",))), (checkout, p)
    text = {c: _bf2_patch(c).read_text() for c in BF2_CHECKOUTS}
    assert "+        BenchFork2,\n" in text["alloy-hardforks"] and "is_bench_fork2_active_at_timestamp" in text["alloy-hardforks"]
    assert "+    BENCHFORK2,\n" in text["evm2"] and "pub post_state_root: Option<PostStateRoot>," in text["evm2"]
    for needle in ('"benchFork2Time"', "pub fn bench_fork2_activated", "SpecId::BENCHFORK2",
                   "AmsterdamToBenchForkAtTime15kToBenchFork2AtTime16k", "pub fn genesis_state_root<P>",
                   "pub fn block_state_root<P>", "pub fn write_state_root<P>", "pub fn state_test_root(",
                   "pub use blake3;", "blake3.workspace = true", "config.post_state_root = Some(post_state_root);"):
        assert needle in text["reth"], needle


def test_benchfork2_runners_take_every_root_from_the_state_root_module():
    """The scaffold's protected runner side computes no state root of its own any more: the strict checks' genesis and
    block roots, what they persist and the engine check's genesis go through reth_db_common::state_root (the root the
    runner compares is the hook's, computed from a header whose own root is zeroed), and a state test's root through
    evm2's post_state_root, which eest-runner sets to Reth's state_test_root. The scaffold leaves the lines the
    scoring-only RUNNER_PATCHES anchor on as they were."""
    text = _bf2_patch("reth").read_text()
    runner = text.split("diff --git a/testing/ef-tests/src/cases/blockchain_test.rs", 1)[1].split("diff --git", 1)[0]
    added = [ln[1:] for ln in runner.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    removed = [ln[1:] for ln in runner.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    assert sum("state_root::genesis_state_root(" in ln for ln in added) == 2       # strict + engine genesis
    assert sum("state_root::write_state_root(" in ln for ln in added) == 3         # both genesis + every accepted block
    assert sum("state_root::block_state_root(" in ln for ln in added) == 1
    assert sum("overlay_root_with_updates" in ln for ln in removed) == 1
    assert sum(".root_with_updates()" in ln for ln in removed) == 2
    assert any("if trie_updates.root != block.state_root {" in ln for ln in added)
    assert any("if genesis_root.root != genesis_block.state_root {" in ln for ln in added)
    # the hooks get the header without the root they are checked against (its hash kept): a hook cannot echo it
    assert sum("&without_state_root(" in ln for ln in added) == 3
    assert any(ln.strip() == "unrooted.state_root = alloy_primitives::B256::ZERO;" for ln in added)
    # the scoring-only patches' context: the strict checks' accepted tuple and the main() imports stay as they were
    for keep in ("Ok((block, output, hashed_state, trie_updates))", "cases::blockchain_test::{run_strict, run_strict_engine},",
                 "models::BlockchainTest,"):
        assert not any(keep in ln for ln in added + removed), keep
    evm2 = _bf2_patch("evm2").read_text()
    assert "Some(root) => root(spec, &post_state_accounts(state))," in evm2
    assert "None => state_root_from_database(state)," in evm2


def test_benchfork2_prompt_sentence_names_what_the_scaffold_gives():
    """The Reth prompt's BenchFork2 sentence (PromptFacts.scaffolds, keyed by geth's benchfork2, which the task's
    reth-base.patch stands in for) names what the three patches add, worded like geth's and Nethermind's sentences: the
    fork in alloy-hardforks / evm2 and its genesis key, the state-root functions the fixture runners take every root from,
    and a BLAKE3 the build has offline."""
    from eip_bench.runtime import attempt as at
    sentence = dict(R.FACTS.scaffolds)["benchfork2"]
    text = {c: _bf2_patch(c).read_text() for c in BF2_CHECKOUTS}
    assert sentence.startswith("BenchFork2, a second fork after BenchFork, is defined too and is identical to BenchFork")
    for named, checkout, given in (("EthereumHardfork::BenchFork2", "alloy-hardforks", "+        BenchFork2,"),
                                   ("`benchFork2Time`", "reth", '"benchFork2Time"'),
                                   ("SpecId::BENCHFORK2", "evm2", "+    BENCHFORK2,"),
                                   ("crates/storage/db-common/src/state_root.rs", "reth", f"b/{STATE_ROOT_RS}"),
                                   ("genesis_state_root", "reth", "pub fn genesis_state_root<P>"),
                                   ("block_state_root", "reth", "pub fn block_state_root<P>"),
                                   ("write_state_root", "reth", "pub fn write_state_root<P>"),
                                   ("state_test_root", "reth", "pub fn state_test_root("),
                                   ("blake3::hash", "reth", "pub use blake3;")):
        assert named in sentence and given in text[checkout], named
    for t in BENCHFORK2_TASKS:
        assert at._scaffold(t, C.get("reth")) == f" {sentence}"
    assert at._scaffold("parallel-execution-waves", C.get("reth")) == ""


def test_benchfork2_hive_genesis_gets_benchfork2_time():
    """Hive's Reth genesis maps HIVE_BENCHFORK2_TIMESTAMP to benchFork2Time, which the scaffold's chain spec reads, as
    geth's and Nethermind's mappers do; an unset variable drops the key (remove_empty), so no other task's genesis
    changes."""
    mapper = (R.PATCHES / "hive" / "reth.patch").read_text().split("diff --git a/clients/reth/reth.sh", 1)[0]
    assert '+    "benchFork2Time": env.HIVE_BENCHFORK2_TIMESTAMP|to_int,' in mapper
    assert '+    "benchForkTime": env.HIVE_BENCHFORK_TIMESTAMP|to_int,' in mapper
    for other in ("eip-bench", "nethermind"):
        assert '"benchFork2Time": env.HIVE_BENCHFORK2_TIMESTAMP|to_int,' in (R.PATCHES / "hive" / f"{other}.patch").read_text()


# What turns a Hive client's BAL-driven parallel block execution off: Reth's engine flags (execution and state root),
# Nethermind's Blocks.ParallelExecution (a flag or NETHERMIND_BLOCKSCONFIG_PARALLELEXECUTION), and geth's --vmtrace (an
# attached tracer forces geth's sequential path, geth has no flag for the path itself).
SEQUENTIAL_SWITCH = re.compile(r"disable-bal-parallel|parallelexecution|--vmtrace", re.IGNORECASE)


def test_hive_clients_keep_their_default_execution_path():
    """Issue #316: Reth's Hive node ran with --engine.disable-bal-parallel-execution (PR #40, while Hive compared
    exception wordings: the BAL-driven executor refused a block with an invalid transaction on the BAL miss, not on the
    transaction's error), so a payload carrying a BAL took Reth's sequential path and geth's and Nethermind's parallel
    one. Since 2026-11-28 any refusal passes, so no Hive patch or Hive client Dockerfile adds such a switch for any
    client."""
    patches = sorted((R.PATCHES / "hive").glob("*.patch"))
    dockerfiles = sorted(R.SANDBOX.parent.glob("*/hive.Dockerfile.local"))
    assert {p.stem for p in patches} >= {"eip-bench", "nethermind", "reth"}
    assert {d.parent.name for d in dockerfiles} >= {"nethermind", "reth"}
    added = [ln for p in patches for ln in p.read_text().splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    added += [ln for d in dockerfiles for ln in d.read_text().splitlines()]
    assert not [ln for ln in added if SEQUENTIAL_SWITCH.search(ln)]


def test_benchfork2_scaffolds_apply_to_the_pins_with_the_runner_patches(tmp_path):
    """Against the pinned upstream trees (the local mirrors, when this host has them): each checkout's scaffold
    patches, then the task's <checkout>-base.patch, as base_tree applies them, and then the scoring-only RUNNER_PATCHES,
    as Box.put_trees applies them over the gated trees."""
    from eip_bench.clients import source
    from eip_bench.workspace.base_trees import export_commit
    runner, trees = {}, {}
    for c, pf in R.runner_patch_files():
        runner.setdefault(c, []).append(pf)
    for checkout in BF2_CHECKOUTS:
        repo = C.repo_of(checkout)
        m = source.mirror_path(source.repo_url(repo))
        if not source.has_commit(m, repo.commit):
            pytest.skip(f"no {checkout} mirror holding the pin on this host")
        trees[checkout] = export_commit(m, repo.commit, tmp_path / checkout,
                                        [*repo.patch_files, _bf2_patch(checkout), *runner.get(checkout, [])])
    assert "pub fn state_test_root(" in (trees["reth"] / STATE_ROOT_RS).read_text()
    assert "declare_bal_item_limit" in (trees["reth"] / "testing/eest-runner/src/main.rs").read_text()
    assert "BENCHFORK2," in (trees["evm2"] / "crates/evm2/src/spec_id.rs").read_text()


def test_the_agent_image_has_rustfmt():
    """2026-12-01: the rust image's minimal profile ships no rustfmt, so agents' `cargo fmt` failed in Reth runs; the
    toolchain stage the agent image copies from adds it."""
    agent = (R.SANDBOX / "Dockerfile.agent").read_text()
    stage = agent.split("FROM rust:", 1)[1].split("\nFROM ", 1)[0]
    assert "rustup component add rustfmt" in stage


def test_the_lighthouse_agent_image_has_rustfmt():
    """The same gap in the Lighthouse agent image (its toolchain comes from the scoring image's minimal profile); added
    in the agent image only, so the scoring and warmed images are unchanged."""
    agent = (R.REPO / "sandbox" / "lighthouse" / "Dockerfile.agent").read_text()
    assert "rustup component add rustfmt" in agent
    assert "rustfmt" not in (R.REPO / "sandbox" / "lighthouse" / "Dockerfile").read_text()

