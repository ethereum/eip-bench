import shutil
from pathlib import Path

import pytest
from conftest import StubScoredTree

from eip_bench import clients, config
from eip_bench.errors import HarnessError
from eip_bench.plugins import components
from eip_bench.reporting.summary import counts, summarize
from eip_bench.runtime import attempt
from eip_bench.workspace.patch import (
    CACHE_DIRS,
    DEFAULT_PROTECTED,
    PRYSM_PROTECTED,
    _is_protected,
    make_patch,
    prysm_protected_for,
)


def test_every_task_names_its_layers():
    from eip_bench.config import all_tasks, task_config, task_layers
    for t in all_tasks():
        assert task_config(t)["layers"] and set(task_layers(t)) <= {"el", "cl"}, t


def test_prysm_protected_paths():
    p = PRYSM_PROTECTED
    for path in ("beacon-chain/core/x_test.go", "beacon-chain/testdata/a.ssz", "testing/spectest/mainnet/a.go",
                 "testing/endtoend/e2e.go"):
        assert _is_protected(path, p), path
    for path in ("beacon-chain/core/transition/transition.go", "config/params/config.go", "proto/prysm/v1alpha1/a.proto"):
        assert not _is_protected(path, p), path
    assert prysm_protected_for() == PRYSM_PROTECTED
    assert not _is_protected("testing/spectest/utils/x.go", prysm_protected_for(["testing/spectest/utils/x.go"]))
    assert PRYSM_PROTECTED != DEFAULT_PROTECTED


def test_workspace_with_tiny_fake_prysm(tmp_path):
    if not shutil.which("rsync"):
        pytest.skip("no rsync")
    geth, prysm = tmp_path / "g", tmp_path / "p"
    (geth / "cmd").mkdir(parents=True)
    (geth / "cmd/a.go").write_text("package a\n")
    (prysm / "cmd").mkdir(parents=True)
    (prysm / "cmd/b.go").write_text("package b\n")
    (prysm / ".git").mkdir()
    (prysm / ".git/HEAD").write_text("x")
    (prysm / "bazel-bin").mkdir()
    (prysm / "bazel-bin/junk").write_text("x")
    run = tmp_path / "run"
    run.mkdir()
    g = attempt._checkout(geth, run / "geth", clients.get("geth").adapter.rsync_excludes)
    p = attempt._checkout(prysm, run / "prysm", clients.get("prysm").adapter.rsync_excludes)
    assert (g / "cmd/a.go").exists() and (p / "cmd/b.go").exists()
    assert not (p / "bazel-bin").exists() and (p / ".git").is_dir() and "x" != (p / ".git/HEAD").read_text()
    # agent edits: source change, a cache dir, a binary, and a test file
    (p / "cmd/b.go").write_text("package b\n// changed\n")
    (p / ".gocache").mkdir()
    (p / ".gocache/x").write_text("c")
    (p / "blob.bin").write_bytes(b"\0\1\2\0")
    d = make_patch(p, CACHE_DIRS)
    assert "cmd/b.go" in d and ".gocache" not in d and "blob.bin" not in d
    assert make_patch(g, CACHE_DIRS).strip() == ""
    assert ".gocache" in CACHE_DIRS and "bazel-bin" in CACHE_DIRS


def test_prompt_mentions_both_layers_and_no_hidden_hints():
    pr = attempt._pair_prompt(Path("/r"), ("el", "cl"), "")
    for w in ("geth/", "prysm/", "BenchFork", "devnet", "adversarial", "Beacon API"):
        assert w in pr
    assert "vector" not in pr.lower() and "hidden" not in pr.lower()


class _Result:  # ClResult / PairResult stand-in
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_cl_and_pair_components(monkeypatch, tmp_path):
    import eip_bench.scorers.cl_spectest as cl_mod
    import eip_bench.scorers.devnet as pair_mod
    (tmp_path / str(config.task_config("withdrawal-batch-cap").get("cl_vectors_dir") or "cl-vectors") / "withdrawal-batch-cap").mkdir(parents=True)
    monkeypatch.setattr(config, "WORK", tmp_path)
    monkeypatch.setattr(components, "ScoredTree", StubScoredTree)
    monkeypatch.setattr(components, "cl_overlay", lambda task: None)
    seen = {}

    def score_cl(src, vd, **kw):
        seen["src"] = src
        return _Result(per_vector={"a": True, "b": False, "c": True}, per_group={"g": {"passed": 2, "total": 3}},
                       score=2 / 3, seconds=3.2, extra={})
    monkeypatch.setattr(cl_mod, "score_cl", score_cl)
    monkeypatch.setattr(pair_mod, "score_pair", lambda run, eip, **kw: _Result(
        per_scenario={"s1": True, "s2": False}, details={"s2": "no finality"}, score=0.5, seconds=9, extra={}))
    c = components.cl(tmp_path, "withdrawal-batch-cap")
    assert (c["n"], c["passed"], c["failed"]) == (3, 2, ["b"]) and seen["src"] == tmp_path / "prysm"   # the gated tree
    p = components.pair(tmp_path, "withdrawal-batch-cap")
    assert (p["n"], p["passed"], p["failed"]) == (2, 1, ["s2"])
    with pytest.raises(HarnessError):   # no hidden vectors on this host: the harness, never a candidate 0
        components.cl(tmp_path, "blob-cap-backoff")


def test_summary_with_cl_and_pair():
    base = {"layers": ["el", "cl"], "direct": [4, 4], "hive": {"score": 1.0, "passed": 2, "total": 2}}
    ok = {"task": "x1-a", **base, "cl": {"score": 1.0, "n": 6, "passed": 6}, "pair": {"score": 1.0, "n": 3, "passed": 3}}
    part = {"task": "x2-b", **base, "cl": {"score": 0.5, "n": 6, "passed": 3}, "pair": {"score": 1.0, "n": 3, "passed": 3}}
    s = summarize([ok, part], {"x1-a": {"direct": 4, "hive": 2, "cl": 6, "pair": 3},
                               "x2-b": {"direct": 4, "hive": 2, "cl": 6, "pair": 3}})
    assert (s["solved"], s["tests_passed"], s["tests_total"]) == (1, 15 + 12, 15 + 15)
    assert s["unsolved"]["x2-b"] == {"cl": "3/6"}
    cl_only = {"task": "x3-c", "layers": ["cl"], "direct": [None, None], "hive": {"score": None, "skipped": "no EL layer"},
               "cl": {"score": 1.0, "n": 2, "passed": 2}}
    totals = {"x1-a": {"direct": 4, "hive": 2, "cl": 6, "pair": 3}, "x2-b": {"direct": 4, "hive": 2, "cl": 6, "pair": 3},
              "x3-c": {"cl": 2}}
    assert counts(cl_only, totals) == {"cl": (2, 2)}
    assert summarize([cl_only], totals)["solved"] == 1


