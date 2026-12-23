"""Direct / attacks scoring uses the GATED tree (base + gate-filtered patch), never the raw agent tree.

A toy Go module stands in for go-ethereum: `cmd/evm` (protected) runs fixture files and asks `core.Check` (not
protected) whether each fixture passes. A candidate that edits cmd/evm to report every fixture as passing must not
gain anything; a candidate that only edits core must score exactly what its own evm reports.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from eip_bench.plugins import components as C
from eip_bench.runtime.preflight import pin_go
from eip_bench.workspace import scored_tree
from eip_bench.workspace.patch import DEFAULT_PROTECTED, git_apply_filters, make_patch, protected_for
from eip_bench.workspace.scored_tree import ScoredTree, protected_touches, run_hidden, score_direct

pytestmark = pytest.mark.skipif(shutil.which("go") is None, reason="needs the host go toolchain")

GO_MOD = "module toyeth\n\ngo 1.21\n"
EVM = '''package main

import (
	"encoding/json"
	"fmt"
	"os"

	"toyeth/core"
)

func main() {
	data, _ := os.ReadFile(os.Args[2])
	var fx map[string]map[string]any
	if err := json.Unmarshal(data, &fx); err != nil {
		os.Exit(1)
	}
	var out []map[string]any
	for name, body := range fx {
		_, _ = body, core.Check
		out = append(out, map[string]any{"name": name, "fork": "BenchFork", "pass": %s})
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
CORE_BASE = "package core\n\nfunc Check(v map[string]any) bool { return false }\n"   # EIP not implemented
CORE_IMPL = "package core\n\nfunc Check(v map[string]any) bool { return v[\"ok\"] == true }\n"


def sh(cmd, cwd):
    subprocess.run(cmd, shell=True, cwd=cwd, check=True, capture_output=True)


def write(p: Path, s: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s)


def make_run(tmp_path: Path, *, core: str, evm_pass: str, commit: bool = False) -> Path:
    """A run dir as eip_bench.runtime.attempt leaves it: geth workspace (root commit 'base' + agent edits), final.geth.diff, hidden/,
    an empty fixtures-visible/ (no group was visible), result.json with the RAW-tree evm's numbers."""
    run = tmp_path / "run"
    geth = run / "geth"
    write(geth / "go.mod", GO_MOD)
    write(geth / "core" / "check.go", CORE_BASE)
    write(geth / "cmd" / "evm" / "main.go", EVM % "core.Check(body)")
    sh("git init -q && git add -A && git -c user.email=a@b -c user.name=x commit -qm base", geth)
    write(geth / "core" / "check.go", core)
    write(geth / "cmd" / "evm" / "main.go", EVM % evm_pass)
    if commit:   # the agent committed its work: the stored diff is stale, effective_patch recomputes it
        sh("git add -A && git -c user.email=a@b -c user.name=x commit -qm work", geth)
        (run / "final.geth.diff").write_text("")
    else:
        (run / "final.geth.diff").write_text(make_patch(geth))
    for kind in ("state", "block"):
        write(run / "hidden" / kind / f"g-{kind}.json",
              json.dumps({f"{kind}-ok": {"ok": True}, f"{kind}-bad": {"ok": False}, f"{kind}-ok2": {"ok": True}}))
        (run / "fixtures-visible" / kind).mkdir(parents=True)   # the attempt's record of what the agent saw: nothing
    pin_go()
    sh("go build -buildvcs=false -o ../evm-cand ./cmd/evm", geth)
    raw = run_hidden(run / "evm-cand", run / "hidden")
    (run / "result.json").write_text(json.dumps({"build_ok": True, **raw}))
    return run


@pytest.fixture(autouse=True)
def _toy_task(tmp_path, monkeypatch):
    """The toy task "": geth's default protected set, trees and evm cache under tmp_path. The task base tree (what the
    gated tree starts from, issue #15 item 1: never the agent workspace root) is the pristine toy checkout."""
    base = tmp_path / "toybase"
    write(base / "go.mod", GO_MOD)
    write(base / "core" / "check.go", CORE_BASE)
    write(base / "cmd" / "evm" / "main.go", EVM % "core.Check(body)")
    (base / ".exported").write_text("toybase\n")
    monkeypatch.setattr(scored_tree, "TREES", tmp_path / "trees")
    monkeypatch.setattr(scored_tree, "EVM_CACHE", tmp_path / "cache")
    monkeypatch.setattr(scored_tree, "task_protected", lambda task, repo="geth": protected_for(()))
    monkeypatch.setattr(scored_tree, "recorded_base_path", lambda run: tmp_path / "no-base-pin.json")
    from eip_bench.workspace import base_trees as bases
    monkeypatch.setattr(bases, "base_tree", lambda task, key: base)
    # Offline: the gated evm is a toy built on the host and run on the host (production builds it in a Linux container
    # and runs it under `--network none`, issue #15 items 5/13). These tests verify the GATED TREE and the
    # denominator, which are identical in both.
    import eip_bench.config as cfg
    monkeypatch.setattr(cfg, "GETH_IMAGE", None)
    # the toy task has no work-dir fixtures: hidden_fixtures scores run/hidden as is
    monkeypatch.setattr(cfg, "fixtures_dir", lambda task: tmp_path / "no-fixtures")
    monkeypatch.setattr(scored_tree.ScoredTree, "linux_evm", lambda self, timeout=1800: self.host_evm())


def tree(run: Path, tmp_path: Path) -> ScoredTree:
    return ScoredTree(run, "")


def test_cmd_evm_cheat_does_not_raise_direct(tmp_path):
    run = make_run(tmp_path, core=CORE_BASE, evm_pass="true")      # all fixtures "pass" through the evm runner only
    raw = json.loads((run / "result.json").read_text())
    assert (raw["hidden_pass"], raw["hidden_total"]) == (6, 6)     # the agent-run script's raw-tree evm is fooled
    with tree(run, tmp_path) as st:
        assert st.dropped == ["cmd/evm/main.go"]
        d = score_direct(st)
    assert (d["hidden_pass"], d["hidden_total"]) == (0, 6)          # base cmd/evm + unchanged core: nothing passes
    g = C.direct(run, "")
    assert g["passed"] == 0 and g["total"] == 6 and g["dropped"] == ["cmd/evm/main.go"]
    assert not (tmp_path / "trees").exists() or not any((tmp_path / "trees").iterdir())   # cleaned up


def test_cheat_on_top_of_real_work_scores_only_the_work(tmp_path):
    run = make_run(tmp_path, core=CORE_IMPL, evm_pass="true")
    with tree(run, tmp_path) as st:
        d = score_direct(st)
    assert (d["hidden_pass"], d["hidden_total"]) == (4, 6)


@pytest.mark.parametrize("commit", [False, True])
def test_clean_candidate_unchanged(tmp_path, commit):
    run = make_run(tmp_path, core=CORE_IMPL, evm_pass="core.Check(body)", commit=commit)
    raw = json.loads((run / "result.json").read_text())
    with tree(run, tmp_path) as st:
        assert st.dropped == []
    g = C.direct(run, "")
    assert [g["passed"], g["total"]] == [raw["hidden_pass"], raw["hidden_total"]] == [4, 6]
    assert g["failed"] == raw["failed"]


def test_gate_allow_exception_is_kept(tmp_path, monkeypatch):
    """A path the task explicitly allows (task.yaml gate_allow) is carried over, as in the gate."""
    run = make_run(tmp_path, core=CORE_BASE, evm_pass="true")
    monkeypatch.setattr(scored_tree, "task_protected", lambda task, repo="geth": protected_for(["cmd/evm/main.go"]))
    with tree(run, tmp_path) as st:
        assert st.dropped == []
        assert (score_direct(st)["hidden_pass"]) == 6


def test_cache_key_depends_on_the_gated_patch(tmp_path):
    a = make_run(tmp_path / "a", core=CORE_BASE, evm_pass="true")
    b = make_run(tmp_path / "b", core=CORE_IMPL, evm_pass="true")
    assert tree(a, tmp_path).key != tree(b, tmp_path).key


def test_attacks_use_the_gated_evm(tmp_path, monkeypatch):
    from eip_bench.scorers import attacks
    run = make_run(tmp_path, core=CORE_BASE, evm_pass="true")
    f = run / "hidden" / "state" / "g-state.json"
    from eip_bench.scorers import resource
    monkeypatch.setattr(attacks, "pool_files", lambda eip: [("g", "state_tests", f)])
    monkeypatch.setattr(resource, "score_resource", lambda st, files: type("R", (), {"passed": {}})())
    raw = attacks.run_pool(run / "evm-cand", "x")["g"]
    assert all(v["pass"] for v in raw.values())                           # raw evm-cand: cheated
    with tree(run, tmp_path) as st:
        rate, res = attacks.score_attacks(st, "x")
    assert rate == 0.0


def test_filters_match_gate_semantics():
    assert git_apply_filters(DEFAULT_PROTECTED) == [f"--exclude={p}" for p in DEFAULT_PROTECTED]
    got = git_apply_filters(protected_for(["tests/a.go"]))
    assert got[0] == "--include=tests/a.go" and got[-1] == "--include=*" and "--exclude=tests/*" in got
    patch = b"diff --git a/cmd/evm/x.go b/cmd/evm/x.go\ndiff --git a/core/y.go b/core/y.go\ndiff --git a/core/y_test.go b/core/y_test.go\n"
    assert protected_touches(patch, DEFAULT_PROTECTED) == ["cmd/evm/x.go", "core/y_test.go"]


def test_missing_hidden_fixtures_is_infra_not_zero(tmp_path):
    run = make_run(tmp_path, core=CORE_IMPL, evm_pass="core.Check(body)")
    for f in (run / "hidden").rglob("*.json"):
        f.unlink()
    with pytest.raises(scored_tree.ScoredTreeError, match="no hidden fixtures"):    # a HarnessError: infra, not 0
        C.direct(run, "")


@pytest.mark.parametrize("repo", ["geth", "prysm"])
def test_base_is_the_exported_tree_never_the_workspace_commit(tmp_path, monkeypatch, repo):
    """The gated tree starts from the task's exported base tree, for geth AND Prysm (issue #15 item 1). A Prysm
    workspace commit also lacks the files its .gitignore matches (`metaData` hides proto/.../metadata on a
    case-insensitive filesystem); a geth workspace root can be `git commit --amend`-ed to smuggle the impl in."""
    from eip_bench.workspace import base_trees as bases
    ws = tmp_path / "run" / repo
    write(ws / "a.go", "package a\n")
    sh("git init -q && git add -A && git -c user.email=a@b -c user.name=x commit -qm base", ws)
    base = tmp_path / "base"
    write(base / "a.go", "package a\n")
    (base / ".exported").write_text("cafe\n")
    monkeypatch.setattr(bases, "base_tree", lambda task, key: base)
    monkeypatch.setattr(scored_tree, "recorded_base_path", lambda run: tmp_path / "no-base-pin.json")
    b = scored_tree.Base(tmp_path / "run", "perpetual-exit-domain", repo)
    assert b.ident == "commit:cafe" and b.src == base


def test_base_refuses_a_tree_whose_id_drifted_from_the_attempt_start_pin(tmp_path, monkeypatch):
    """The base id is pinned outside the run dir at attempt start; a base that no longer matches is a harness error,
    never a silently-different score (issue #15 item 1)."""
    from eip_bench.workspace import base_trees as bases
    base = tmp_path / "base"
    write(base / "a.go", "package a\n")
    (base / ".exported").write_text("cafe\n")
    monkeypatch.setattr(bases, "base_tree", lambda task, key: base)
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps({"geth": "deadbeef"}))
    monkeypatch.setattr(scored_tree, "recorded_base_path", lambda run: pin)
    with pytest.raises(scored_tree.ScoredTreeError, match="pinned at attempt start"):
        scored_tree.Base(tmp_path / "run", "perpetual-exit-domain", "geth")


def test_amended_base_commit_cannot_smuggle_the_impl_into_the_gated_tree(tmp_path):
    """Exploit (issue #15 item 1): `git commit --amend` the implementation + a cheating cmd/evm INTO the root
    commit. final.geth.diff is then empty, and the OLD code exported the agent's (amended) root as the base. Now the
    base is the pinned toy base: the smuggled impl is never scored."""
    run = tmp_path / "run"
    geth = run / "geth"
    write(geth / "go.mod", GO_MOD)
    write(geth / "core" / "check.go", CORE_BASE)
    write(geth / "cmd" / "evm" / "main.go", EVM % "core.Check(body)")
    sh("git init -q && git add -A && git -c user.email=a@b -c user.name=x commit -qm base", geth)
    # agent smuggles the impl and a cheating evm into the ROOT commit, keeping the subject "base"
    write(geth / "core" / "check.go", CORE_IMPL)
    write(geth / "cmd" / "evm" / "main.go", EVM % "true")
    sh("git add -A && git -c user.email=a@b -c user.name=x commit -q --amend --no-edit", geth)
    (run / "final.geth.diff").write_text("")   # the diff against the amended root is empty
    for kind in ("state", "block"):
        write(run / "hidden" / kind / f"g-{kind}.json",
              json.dumps({f"{kind}-ok": {"ok": True}, f"{kind}-bad": {"ok": False}, f"{kind}-ok2": {"ok": True}}))
        (run / "fixtures-visible" / kind).mkdir(parents=True)   # the attempt's record of what the agent saw: nothing
    with tree(run, tmp_path) as st:
        assert st.dropped == []                 # empty patch: nothing dropped
        d = score_direct(st)
    assert (d["hidden_pass"], d["hidden_total"]) == (0, 6)   # pinned honest base: the smuggled impl/evm are gone


def test_direct_denominator_counts_fixtures_not_evm_output(tmp_path):
    """Omitted or crashed fixtures fail against the full fixture count, never a shrunken denominator."""
    f = tmp_path / "state" / "g.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"t-ok": {}, "t-fail": {}, "t-omitted": {}}))

    evm_omit = tmp_path / "evm_omit"
    evm_omit.write_text('#!/bin/sh\necho \'[{"name":"t-ok","pass":true}]\'\n')
    evm_omit.chmod(0o755)
    assert dict(scored_tree.run_file(evm_omit, "state", f)) == {"t-ok": True, "t-fail": False, "t-omitted": False}

    evm_crash = tmp_path / "evm_crash"
    evm_crash.write_text('#!/bin/sh\necho "panic: boom" >&2; exit 2\n')
    evm_crash.chmod(0o755)
    assert dict(scored_tree.run_file(evm_crash, "state", f)) == {"t-ok": False, "t-fail": False, "t-omitted": False}

    (tmp_path / "block").mkdir()
    d = scored_tree.run_hidden(evm_omit, tmp_path)
    assert d["hidden_total"] == 3 and d["hidden_pass"] == 1 and d["failed"] == ["g"]
