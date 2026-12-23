"""Check that all clients apply the same exclusions to direct tests, Hive, replays and consensus vectors."""
import contextlib
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from eip_bench import config
from eip_bench.config import all_tasks, hidden_exclude, task_layers, task_tests
from eip_bench.runtime import attempt
from eip_bench.scorers import cl_spectest as cl
from eip_bench.workspace import scored_tree as S
from eip_bench.workspace.fixtures import excluded, hive_fixtures, load_entries

BIG = "tests/x/test_w.py::test_huge[fork_BenchFork-blockchain_test-fee_2_235]"
OK1 = "tests/x/test_w.py::test_window[fork_BenchFork-blockchain_test-w_8]"
OK2 = "tests/x/test_w.py::test_window[fork_BenchFork-blockchain_test-w_16]"
PAT = ("::test_huge[",)


def _write(p: Path, names: list[str]) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"_info": {"x": 1}, **{n: {"network": "BenchFork", "blocks": []} for n in names}}))
    return p


def test_excluded_matches_by_substring():
    assert excluded(BIG, PAT) and not excluded(OK1, PAT) and not excluded(BIG, ())



def _fmt(name: str, fmt: str) -> str:
    return name.replace("blockchain_test-", f"{fmt}-", 1)


def test_an_exclusion_follows_its_case_into_the_engine_formats():
    """A pattern names the blockchain_test fixture (basefee-history-contract's name the format token); Hive's engine
    simulators run the same case as `blockchain_test_engine` / `blockchain_test_engine_x` fixtures."""
    exact = ("::test_huge[fork_BenchFork-blockchain_test-fee_2_235]",)
    for fmt in ("blockchain_test_engine", "blockchain_test_engine_x"):
        assert excluded(_fmt(BIG, fmt), exact) and excluded(_fmt(BIG, fmt), PAT)
        assert not excluded(_fmt(OK1, fmt), exact) and not excluded(_fmt(OK1, fmt), PAT)


def _hive_tree(root: Path) -> Path:
    """A filled tree as Hive consumes it: the three block formats, engine_x pre-allocs and the consume index."""
    ids = []
    for sub, fmt in (("blockchain_tests", "blockchain_test"), ("blockchain_tests_engine", "blockchain_test_engine"),
                     ("blockchain_tests_engine_x", "blockchain_test_engine_x")):
        names = [_fmt(n, fmt) for n in (BIG, OK1, OK2)]
        _write(root / sub / "for_benchfork" / "w.json", names)
        _write(root / sub / "for_benchfork" / "only_big.json", [_fmt(BIG, fmt).replace("fee_2_235", "fee_2_234")])
        ids += [{"id": n, "format": fmt, "json_path": f"{sub}/for_benchfork/w.json"} for n in names]
    (root / "blockchain_tests_engine_x" / "pre_alloc").mkdir(parents=True)
    (root / "blockchain_tests_engine_x" / "pre_alloc" / "0xab.json").write_text('{"network": "BenchFork", "pre": {}}')
    (root / ".meta").mkdir()
    (root / ".meta" / "fixtures.ini").write_text("[fixtures]\n")
    (root / ".meta" / "index.json").write_text(json.dumps({"root_hash": "0x00", "created_at": "2026-12-01T00:00:00",
                                                           "test_count": len(ids), "test_cases": ids}))
    return root


def test_hive_consumes_a_tree_without_the_excluded_cases(tmp_path):
    """2026-12-01: Hive got the whole tree, ran the excluded cases (unscored) and a candidate Reth that cannot start on a
    2^235 base fee failed their setup twice: an infra error, the row unscored. Now its tree has none of them."""
    fx = _hive_tree(tmp_path / "fx")
    with hive_fixtures(fx, ()) as t:
        assert t == fx                                                   # nothing excluded: the shared tree itself
    with hive_fixtures(fx, PAT) as t:
        assert t != fx
        for sub, fmt in (("blockchain_tests", "blockchain_test"), ("blockchain_tests_engine", "blockchain_test_engine"),
                         ("blockchain_tests_engine_x", "blockchain_test_engine_x")):
            got = json.loads((t / sub / "for_benchfork" / "w.json").read_text())
            assert set(got) == {"_info", _fmt(OK1, fmt), _fmt(OK2, fmt)}
            assert not (t / sub / "for_benchfork" / "only_big.json").exists()
        pre = "blockchain_tests_engine_x/pre_alloc/0xab.json"
        assert (t / pre).read_bytes() == (fx / pre).read_bytes()
        assert (t / ".meta" / "fixtures.ini").read_bytes() == (fx / ".meta" / "fixtures.ini").read_bytes()
        ix = json.loads((t / ".meta" / "index.json").read_text())
        assert sorted(c["id"] for c in ix["test_cases"]) == sorted(
            _fmt(n, f) for n in (OK1, OK2) for f in ("blockchain_test", "blockchain_test_engine", "blockchain_test_engine_x"))
        assert ix["test_count"] == 6
        # entries load from the shared tree with the same exclusion, so every scored case is still in Hive's tree
        assert {e.name for e in load_entries(fx, PAT)[0]} <= {c["id"] for c in ix["test_cases"]}
    assert not t.exists()                                                 # the private copy is gone afterwards
    assert len(json.loads((fx / ".meta" / "index.json").read_text())["test_cases"]) == 9   # shared tree untouched


def test_the_hive_component_runs_on_the_tree_without_the_excluded_cases(monkeypatch, tmp_path):
    from contextlib import nullcontext

    from eip_bench.clients.adapter import ELAdapter
    from eip_bench.hive import runner as R
    from eip_bench.scorers import hive as H
    fx = _hive_tree(tmp_path / "fx")
    seen = {}

    def fake_score_hive(src, fixtures_dir, hidden, **kw):
        ix = json.loads((Path(fixtures_dir) / ".meta" / "index.json").read_text())
        seen["ids"] = {c["id"] for c in ix["test_cases"]}
        seen["hidden"] = {e.name for e in hidden}
        return SimpleNamespace(score=1.0, per_fixture={e.name: True for e in hidden}, seconds=1, extra={},
                               per_group={})

    monkeypatch.setattr(config, "fixtures_dir", lambda t: fx)
    monkeypatch.setattr(config, "hidden_exclude", lambda t: PAT)
    monkeypatch.setattr(config, "eest_tree", lambda t: None)
    monkeypatch.setattr(R, "use_specs", lambda b: None)
    monkeypatch.setattr(H, "score_hive", fake_score_hive)
    monkeypatch.setattr(ELAdapter, "_el_tree", lambda self, run, task: nullcontext(SimpleNamespace(path=tmp_path)))
    out = ELAdapter(SimpleNamespace(name="reth")).hive(tmp_path / "run", "t")
    assert out["total"] == 2 and seen["hidden"] == {OK1, OK2}
    assert not any("::test_huge[" in i for i in seen["ids"]) and len(seen["ids"]) == 6

def test_load_entries_skips_the_excluded_fixtures(tmp_path):
    _write(tmp_path / "blockchain_tests" / "w.json", [BIG, OK1, OK2])
    assert {e.name for e in load_entries(tmp_path)[0]} == {BIG, OK1, OK2}
    entries, files = load_entries(tmp_path, PAT)
    assert {e.name for e in entries} == {OK1, OK2}
    assert BIG not in files["blockchain_tests/w.json"]


def test_install_drops_excluded_cases_and_copies_the_rest_unchanged(tmp_path):
    mixed = _write(tmp_path / "fx" / "mixed.json", [BIG, OK1])
    only_big = _write(tmp_path / "fx" / "only_big.json", [BIG])
    clean = _write(tmp_path / "fx" / "clean.json", [OK2])
    files = {"mixed": {"block": [mixed]}, "only_big": {"block": [only_big]}, "clean": {"block": [clean]}}
    vis, hid = tmp_path / "vis", tmp_path / "hid"
    attempt._install_fixtures({g: "hidden" for g in files}, files, vis, hid, PAT)
    got = json.loads((hid / "block" / "mixed.json").read_text())
    assert set(got) == {"_info", OK1}                                   # rewritten without the excluded case
    assert not (hid / "block" / "only_big.json").exists()                # nothing left: no file
    assert (hid / "block" / "clean.json").read_bytes() == clean.read_bytes()   # untouched: byte-identical copy


def test_a_rescore_judges_an_old_run_on_the_set_without_the_excluded_cases(monkeypatch, tmp_path):
    fx = _write(tmp_path / "fx" / "blockchain_tests" / "w.json", [BIG, OK1, OK2])
    files = {"w": {"block": [fx]}}
    run = tmp_path / "run"
    for side in ("fixtures-visible", "hidden"):
        for k in S.KINDS:
            (run / side / k).mkdir(parents=True, exist_ok=True)
    _write(run / "hidden" / "block" / "w.json", [BIG, OK1, OK2])          # the copy installed before the exclusion
    monkeypatch.setattr(config, "fixtures_dir", lambda t: tmp_path / "fx")
    monkeypatch.setattr(config, "task_layers", lambda t: ("el",))
    monkeypatch.setattr(config, "hidden_exclude", lambda t: PAT)
    monkeypatch.setattr(config, "task_tests", lambda t: {"direct": 2})     # tests.json pins the count without it
    monkeypatch.setattr(attempt, "split_fixtures", lambda *a, **k: ({"w": "hidden"}, files))
    monkeypatch.setattr(S, "TREES", tmp_path / "work" / "tmp" / "scored-trees")
    with S.hidden_fixtures(run, "t") as hf:
        assert hf.refreshed
        assert set(json.loads((hf.path / "block" / "w.json").read_text())) == {"_info", OK1, OK2}


@pytest.mark.parametrize("task", ["windowed-basefee", "basefee-history-contract"])
def test_the_out_of_range_cases_are_excluded(task):
    assert hidden_exclude(task)


def test_every_exclusion_names_a_specific_test():
    """An EEST exclusion names a test function (`::test_<name>[...`). A CL one, on a task with a CL layer, is a whole
    pyspec case name (matched against a vector's case, cl_spectest.excluded_cases), never a prefix of a group."""
    for t in all_tasks():
        for p in hidden_exclude(t):
            if p.startswith("::test_"):
                assert len(p) > len("::test_x"), (t, p)
            else:
                assert "cl" in task_layers(t) and re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+){2,}", p), (t, p)


# block-scratch-storage's hidden blockchain fixture that replaces the EIP-2935 history contract's code (issue #316), and
# fixtures of the groups that still observe system calls through replaced EIP-4788 / EIP-7002 code, which every client
# runs as EVM code.
BSS = "tests/benchfork/eip_m2_block_scratch_storage/"
BSS_CHAIN = f"{BSS}test_interactions.py::test_interaction_system_call_chain[fork_BenchFork-blockchain_test]"
BSS_SYSTEM_CALLS = (
    f"{BSS}test_system_calls.py::test_example_before[fork_BenchFork-blockchain_test]",
    f"{BSS}test_system_calls.py::test_example_after[fork_BenchFork-blockchain_test-tx_write]",
    f"{BSS}test_interactions.py::test_interaction_example[fork_BenchFork-blockchain_test-failure_revert]",
)
ENGINE_FORMATS = ("blockchain_test_engine", "blockchain_test_engine_x")


def test_block_scratch_storage_leaves_out_its_eip2935_system_call_fixture():
    """Issue #316: interaction_system_call_chain replaces the code of the EIP-2935 history contract and expects it to run
    in the block's system call. geth and Reth run it, Nethermind writes the block-hash history natively and never does,
    so 13 of the task's 17 Nethermind rows failed that fixture alone. It is left out on every client and in the formats
    Hive's engine simulators run. The system-call fixtures every client can pass stay, and tests.json counts one block
    fixture fewer for direct (was 224) and Hive (was 151)."""
    ex = hidden_exclude("block-scratch-storage")
    for name in (BSS_CHAIN, *(BSS_CHAIN.replace("-blockchain_test]", f"-{fmt}]") for fmt in ENGINE_FORMATS)):
        assert excluded(name, ex), name
    for name in BSS_SYSTEM_CALLS:
        for n in (name, *(name.replace("-blockchain_test", f"-{fmt}", 1) for fmt in ENGINE_FORMATS)):
            assert not excluded(n, ex), n
    tests = task_tests("block-scratch-storage")
    assert (tests["direct"], tests["hive"]) == (223, 150)


# Pin the release exclusions without copying private vector names into Git. Exercise the
# same runners with synthetic case names and the same number of cases per handler.
EXCLUSION_DIGESTS = {
    "bid-burn": "48b2249dea0ff69503d920f30f92db2926d44f0cfe2a8a8ab8bdf2bd2d05de2c",
    "lower-activation-balance": "2c4f86df1e7d38e7e4230b9524b3689df153cf7c3f454087e24f091837947fa0",
}


def _expected_exclusions(task: str) -> set[str]:
    cases = set(hidden_exclude(task))
    assert hashlib.sha256(json.dumps(sorted(cases)).encode()).hexdigest() == EXCLUSION_DIGESTS[task]
    return cases


def _cl_vectors(root: Path, by_handler: dict[str, tuple[str, ...]]) -> Path:
    for rh, cases in by_handler.items():
        for c in cases:
            (root / "minimal" / "benchfork" / rh / "pyspec_tests" / c).mkdir(parents=True)
            (root / "minimal" / "benchfork" / rh / "pyspec_tests" / c / "meta.yaml").write_text("{}")
    return root


@pytest.mark.parametrize("task, counts", [
    ("bid-burn", {
        "operations/execution_payload_bid": (13, 3),
        "operations/parent_execution_payload": (2, 0),
        "sanity/blocks": (17, 2),
        "sanity/slots": (4, 0),
        "transition/core": (6, 0),
    }),
    ("lower-activation-balance", {
        "operations/withdrawal_request": (0, 3),
        "operations/consolidation_request": (0, 2),
        "epoch_processing/registry_updates": (5, 0),
        "sanity/blocks": (0, 3),
        "sanity/slots": (2, 5),
        "transition/core": (3, 0),
    }),
])
def test_the_cl_score_leaves_out_exactly_the_excluded_vectors(tmp_path, task, counts):
    left_out = _expected_exclusions(task)
    excluded = iter(sorted(left_out))
    assert sum(dropped for _, dropped in counts.values()) == len(left_out)
    by_handler = {}
    for index, (handler, (kept, dropped)) in enumerate(counts.items()):
        cases = tuple(f"example_{index}_{i}" for i in range(kept))
        by_handler[handler] = cases + tuple(next(excluded) for _ in range(dropped))
    vecs = cl.list_vectors(_cl_vectors(tmp_path, by_handler))
    assert all(v.func for v in vecs)                                     # every runner is wired
    ex = cl.excluded_cases(task)
    assert {v.case for v in vecs if any(p in v.case for p in ex)} == left_out
    assert len([v for v in vecs if not any(p in v.case for p in ex)]) == task_tests(task)["cl"]   # tests.json pins it


def test_lower_activation_balance_scores_no_pair_group_of_the_corrected_rule():
    """Its pair groups that expect the corrected rule (issue #327) are out of pair.json, and tests.json counts the rest."""
    from eip_bench.devnet.scenarios import pair_groups
    assert pair_groups("lower-activation-balance") == ["pair_sync_across_fork"]
    assert task_tests("lower-activation-balance") == {"cl": 10, "pair": 1}


def test_excluded_cases_adds_the_task_yaml_exclusions_to_excluded_cases(monkeypatch):
    assert cl.excluded_cases("bid-burn") == hidden_exclude("bid-burn") and not cl.EXCLUDED_CASES.get("bid-burn")
    left_out = _expected_exclusions("lower-activation-balance")
    assert set(cl.excluded_cases("lower-activation-balance")) == left_out and len(left_out) == 13
    assert cl.excluded_cases("post-quantum-lean-consensus") == ("leaf_oob",)
    assert cl.excluded_cases("no-such-task") == ()
    monkeypatch.setattr(config, "hidden_exclude", lambda t: ("x_case_y",))
    assert cl.excluded_cases("post-quantum-lean-consensus") == ("leaf_oob", "x_case_y")


def test_both_cl_clients_score_without_the_excluded_vectors(monkeypatch, tmp_path):
    """The `cl` component leaves them out on Prysm (plugins.components.prysm_cl) and on Lighthouse (score_tree_vectors
    with excluded=True). A verifier check's own vector runs keep every vector, as for EXCLUDED_CASES."""
    from conftest import StubScoredTree

    from eip_bench.clients import lighthouse as LH
    from eip_bench.clients import lighthouse_spectest as LC
    from eip_bench.plugins import components
    from eip_bench.workspace import scored_tree as ST
    (tmp_path / "cl-vectors" / "bid-burn").mkdir(parents=True)
    monkeypatch.setattr(config, "WORK", tmp_path)
    monkeypatch.setattr(components, "ScoredTree", StubScoredTree)
    monkeypatch.setattr(components, "cl_overlay", lambda task: None)
    seen = {}

    def score_cl(src, vd, **kw):
        seen.update(kw)
        return SimpleNamespace(per_vector={"a": True}, per_group={}, score=1.0, seconds=1, extra={})
    monkeypatch.setattr(cl, "score_cl", score_cl)
    components.prysm_cl(tmp_path, "bid-burn")
    left_out = _expected_exclusions("bid-burn")
    assert set(seen["exclude_cases"]) == left_out

    p = "operations/execution_payload_bid"
    cases = ("example_kept", min(left_out))
    vec = _cl_vectors(tmp_path / "v", {p: cases})
    (tmp_path / "tree").mkdir()
    monkeypatch.setattr(cl, "task_runner_skips", lambda task, d, vs: set())
    monkeypatch.setattr(cl, "prysm_wholechain", lambda task: False)
    monkeypatch.setattr(ST, "apply_gated", lambda *a: None)
    monkeypatch.setattr(LH, "scoring_image", lambda: LH.IMAGE)
    monkeypatch.setattr(LH, "CargoSlot", contextlib.nullcontext)
    got = []

    def score(tree, vectors, image, skip=frozenset(), list_limit=False, keep=None, isolate=False):
        got.append(sorted(v.case for v in cl.list_vectors(vectors) if keep is None or keep(v)))
        return LC.LhClResult({}, [], [], {})
    monkeypatch.setattr(LC, "score_lighthouse_cl", score)
    LH.score_tree_vectors(tmp_path / "tree", "bid-burn", vec, excluded=True)
    LH.score_tree_vectors(tmp_path / "tree", "bid-burn", vec)
    assert got == [["example_kept"], sorted(cases)]
