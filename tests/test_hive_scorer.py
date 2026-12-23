"""Hive scorer: unit tests (no Docker) and slow Docker/Hive end-to-end tests on STOCK fixtures.

E2E needs Docker, the hive binary of this checkout (sandbox/build-hive.sh: ~/eip-bench-work/bin/hive-<pin>+<patch hash>),
~/eip-bench-work/fixtures-stock and is enabled with EIPBENCH_HIVE_E2E=1."""
import os
import subprocess
from pathlib import Path

import pytest

from eip_bench.scorers.hive import node_id, score_hive
from eip_bench.workspace.base_trees import stock_geth  # noqa: E402  upstream geth at the pin + BenchFork
from eip_bench.workspace.fixtures import Entry, load_entries

REPO = Path(__file__).resolve().parents[1]
STOCK_FX = Path.home() / "eip-bench-work/fixtures-stock"
e2e = pytest.mark.skipif(os.environ.get("EIPBENCH_HIVE_E2E") != "1" or not STOCK_FX.exists(),
                         reason="set EIPBENCH_HIVE_E2E=1 (needs docker, hive, stock fixtures)")


def test_node_id_mapping():
    n = "tests/a/test_x.py::test_g[fork_Amsterdam-blockchain_test_from_state_test-p]"
    assert node_id(n, "rlp") == n
    assert node_id(n, "engine") == n.replace("blockchain_test_from", "blockchain_test_engine_from")
    n2 = "tests/a/test_x.py::test_g[fork_Amsterdam-blockchain_test-p-blockchain_test]"
    assert node_id(n2, "engine").count("blockchain_test_engine") == 1
    assert node_id(n, "enginex").count("blockchain_test_engine_x") == 1


def _entries():
    return [Entry("a.py::test_g1[fork_Amsterdam-blockchain_test]", "block", "blockchain_tests/x.json", "g1", ("Amsterdam",)),
            Entry("a.py::test_g1[fork_Amsterdam-blockchain_test-b]", "block", "blockchain_tests/x.json", "g1", ("Amsterdam",)),
            Entry("a.py::test_s[fork_Amsterdam-state_test]", "state", "state_tests/y.json", "s", ("Amsterdam",))]


def test_runs_whatever_direct_scored_and_is_skipped_only_without_block_fixtures(monkeypatch):
    """H5 (#316): Hive no longer waits for a perfect direct (score_hive takes no direct verdict), so one failed direct
    fixture cannot zero it. Only a task with no block fixture (state entries are not Hive-consumable) skips it."""
    import inspect

    import eip_bench.scorers.hive as H
    assert "direct_ok" not in inspect.signature(score_hive).parameters
    r = score_hive(Path("/nonexistent"), Path("/nonexistent"), [e for e in _entries() if e.kind == "state"])
    assert r.score == 0.0 and r.seconds == 0.0 and r.per_fixture == {} and r.extra == {"skipped": "no block fixtures"}

    def consume_env():
        raise RuntimeError("consume env reached")
    monkeypatch.setattr(H, "ensure_consume_env", consume_env)
    with pytest.raises(RuntimeError, match="consume env reached"):      # block fixtures: Hive runs
        score_hive(Path("/nonexistent"), Path("/nonexistent"), _entries())


def test_missing_candidate_tree_is_harness_error(tmp_path, monkeypatch):
    import eip_bench.scorers.hive as H
    from eip_bench.errors import HarnessError
    monkeypatch.setattr(H, "ensure_consume_env", lambda: None)
    with pytest.raises(HarnessError, match="rsync"):
        score_hive(tmp_path / "no-such-src", tmp_path, _entries())


def test_simulators(tmp_path):
    from eip_bench.scorers.hive import simulators
    assert simulators(tmp_path) == ("engine",)                       # engine-only tree (X4)
    (tmp_path / "blockchain_tests").mkdir()
    assert simulators(tmp_path) == ("rlp", "engine")
    (tmp_path / "blockchain_tests_engine_x").mkdir()
    assert simulators(tmp_path) == ("rlp", "enginex")


@e2e
def test_stock_all_pass():
    entries, _ = load_entries(STOCK_FX)
    r = score_hive(stock_geth(), STOCK_FX, entries)
    assert r.score == 1.0, r.extra


@e2e
def test_broken_candidate_detected(tmp_path):
    src = tmp_path / "geth"
    subprocess.run(["rsync", "-a", "--exclude", ".git", f"{stock_geth()}/", f"{src}/"], check=True)
    p = src / "params/protocol_params.go"
    s = p.read_text()
    assert "TxCostFloorPerToken7976   uint64 = 16" in s
    p.write_text(s.replace("TxCostFloorPerToken7976   uint64 = 16", "TxCostFloorPerToken7976   uint64 = 15"))
    entries, _ = load_entries(STOCK_FX)
    r = score_hive(src, STOCK_FX, entries)
    assert 0.0 < r.score < 1.0, r.extra
    bad = [g for g, v in r.per_group.items() if v["passed"] < v["total"]]
    assert bad


def _tree(tmp_path, listed):
    (tmp_path / ".meta").mkdir()
    import json
    (tmp_path / ".meta" / "index.json").write_text(json.dumps({"test_cases": [{"id": i} for i in listed]}))
    return tmp_path


def test_stale_index_detected(tmp_path):
    from eip_bench.scorers.hive import stale_index_entries
    ents = [e for e in _entries() if e.kind == "block"]
    n0, n1 = ents[0].name, ents[1].name
    fx = _tree(tmp_path, [n0, node_id(n0, "enginex"), node_id(n0, "engine")])
    assert stale_index_entries(fx, ents, ("rlp", "enginex")) == [n1]      # the second fixture was added after the index was written
    assert stale_index_entries(fx, ents[:1], ("rlp", "enginex")) == []


def test_fresh_or_missing_index_is_not_stale(tmp_path):
    from eip_bench.scorers.hive import stale_index_entries
    ents = [e for e in _entries() if e.kind == "block"]
    assert stale_index_entries(tmp_path, ents, ("rlp",)) == []             # no index: consume builds its own
    fx = _tree(tmp_path / "t", [e.name for e in ents]) if (tmp_path / "t").mkdir() is None else None
    assert stale_index_entries(fx, ents, ("rlp",)) == []


def test_engine_only_tree_gives_block_entries(tmp_path):
    import json
    name = "tests/benchfork/eip_x3/test_a.py::test_only[fork_AmsterdamToBenchForkAtTime15k-blockchain_test_engine]"
    p = tmp_path / "blockchain_tests_engine/a.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({name: {"network": "AmsterdamToBenchForkAtTime15k"}}))
    entries, _ = load_entries(tmp_path)
    assert [(e.group, e.kind) for e in entries] == [("only", "block")]
    assert node_id(entries[0].name, "engine") == name


def test_group_fields_and_consume_infra_errors(monkeypatch, tmp_path):
    import contextlib

    from eip_bench.errors import HarnessError
    from eip_bench.hive import runner
    from eip_bench.scorers import hive as hv

    per = {"a": {"passed": 0, "total": 2}, "b": {"passed": 1, "total": 1}}
    assert hv.group_fields(per, "direct failed") == {"failed_groups": [], "skipped_groups": ["a", "b"]}
    assert hv.group_fields(per, None) == {"failed_groups": ["a"]}
    assert hv.skipped_groups_fix({"score": 0.0, "skipped": "direct failed", "failed_groups": ["a", "b"]}) == {
        "score": 0.0, "skipped": "direct failed", "failed_groups": [], "skipped_groups": ["a", "b"],
    }

    (tmp_path / "blockchain_tests").mkdir()
    monkeypatch.setattr(hv, "ensure_consume_env", lambda: None)
    monkeypatch.setattr(hv, "simulators", lambda fx: ("rlp",))
    monkeypatch.setattr(hv, "build_candidate", lambda *a, **k: contextlib.nullcontext(type("C", (), {"build_seconds": 1.0})()))
    monkeypatch.setattr(hv, "run_consume", lambda c, sim, fx, **k: runner.HiveRun(sim, {}, 1.0, 1, {"tail": "err", "timed_out": False}))
    with pytest.raises(HarnessError, match="no test results"):
        hv.score_hive(tmp_path, tmp_path, _entries())
