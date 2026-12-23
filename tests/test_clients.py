"""The client registry (eip_bench.clients) and the client selection of a run, offline: the defaults reproduce the
harness's geth + Prysm behaviour exactly, other clients get their own sources, workspace, tags and an explicit
"not supported" infra result from every component whose adapter hook is missing."""
import asyncio
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from eip_bench import clients as C
from eip_bench import config
from eip_bench.clients import source
from eip_bench.errors import HarnessError
from eip_bench.plugins import components, worker
from eip_bench.runtime import attempt as at
from eip_bench.runtime import preflight as pf
from eip_bench.workspace import base_trees as bases

EL_TASK, CL_TASK, CL_SCAFFOLD, X_TASK, L3 = ("access-list-cap", "attester-seed-lookback", "request-outcome-receipts",
                                             "bal-commitment-in-bid", "blake3-state-root")


# ------------------------------------------------------------------ registry

def test_defaults_are_the_registry_pins_and_task_yaml_bases():
    g, p = C.get("geth"), C.get("prysm")
    assert (g.layer, g.repo.commit, g.base_key, g.checkout) == ("el", config.GETH_PIN, "go_ethereum", "geth")
    assert (p.layer, p.repo.commit, p.base_key, p.checkout) == ("cl", config.PRYSM_PIN, "prysm", "prysm")
    assert g.repo.url == "https://github.com/ethereum/go-ethereum.git"
    assert p.repo.url == "https://github.com/OffchainLabs/prysm.git"
    assert C.BASE_REPOS == {"go_ethereum": g.repo, "prysm": p.repo}
    assert g.hive_client == "go-ethereum" and g.is_default and p.is_default
    assert C.DEFAULT == C.select() == C.select("geth", "prysm")
    assert type(g.adapter).__name__ == "GethAdapter" and type(p.adapter).__name__ == "PrysmAdapter"
    # the scaffold patch geth / Prysm tasks start from is the registry's patch
    assert all(f.is_file() for f in (*g.repo.patch_files, *p.repo.patch_files))


def test_every_client_is_pinned_and_its_patches_exist():
    seen: set[str] = set()
    for c in C.CLIENTS.values():
        assert c.layer in C.LAYERS and c.language and c.toolchain
        for r in c.repos:
            assert re.fullmatch(r"[0-9a-f]{40}", r.commit), (c.name, r.name)
            assert r.url.startswith("https://github.com/"), r.url
            assert all(f.is_file() for f in r.patch_files), (c.name, r.patch_files)
            assert r.name not in seen, f"checkout {r.name} in two clients"
            seen.add(r.name)
        for h in c.hive_patches:
            assert (config.PATCHES / "hive" / f"{h}.patch").is_file()
    assert C.get("reth").checkouts == ("reth", "evm2", "alloy-hardforks", "alloy", "reth-core")
    assert C.by_checkout("evm2").name == "reth" and C.repo_of("evm2").patch_files[0].parent.name == "evm2"
    # only the supported clients are registered; any other name is refused
    assert sorted(C.CLIENTS) == ["geth", "lighthouse", "nethermind", "prysm", "reth"]


def test_select_checks_layers_and_names():
    with pytest.raises(ValueError, match="CL client"):
        C.select(el_client="prysm")
    with pytest.raises(ValueError, match="EL client"):
        C.select(cl_client="reth")
    for name in ("besu", "erigon", "teku", "nimbus", "lodestar"):
        with pytest.raises(ValueError, match="unknown or unsupported client"):
            C.select(**{("el_client" if name in ("besu", "erigon") else "cl_client"): name})


def test_tags_name_only_the_clients_a_task_uses():
    nm, lh, both = C.select("nethermind"), C.select(cl_client="lighthouse"), C.select("reth", "lighthouse")
    assert C.DEFAULT.key(EL_TASK) == EL_TASK and C.DEFAULT.tag(CL_TASK) == "" and C.DEFAULT.is_default(X_TASK)
    assert nm.key(EL_TASK) == f"{EL_TASK}@nethermind" and nm.key(CL_TASK) == f"{CL_TASK}@nethermind-prysm"
    assert lh.key(EL_TASK) == EL_TASK          # an EL-only task never uses the CL client
    assert lh.key(CL_TASK) == f"{CL_TASK}@geth-lighthouse"
    assert both.checkouts(X_TASK) == ("reth", "evm2", "alloy-hardforks", "alloy", "reth-core", "lighthouse")
    assert both.checkouts(EL_TASK)[0] == "reth"


def test_run_clients_come_from_result_json(tmp_path):
    assert C.of_run(tmp_path) == C.DEFAULT and C.of_run(None) == C.DEFAULT
    (tmp_path / "result.json").write_text(json.dumps({"exit": 0}))
    assert C.of_run(tmp_path) == C.DEFAULT                     # no clients record: the default pair
    (tmp_path / "result.json").write_text(json.dumps({"clients": {"el": "reth", "cl": "lighthouse"}}))
    assert C.of_run(tmp_path) == C.select("reth", "lighthouse")


# ------------------------------------------------------------------ bases

def test_default_bases_are_the_task_yaml_bases(monkeypatch):
    calls = []
    monkeypatch.setattr(bases, "base_tree", lambda task, key: calls.append((task, key)) or Path("/b") / key)
    assert C.base_tree(CL_TASK, "geth") == Path("/b/go_ethereum") and C.base_tree(CL_TASK, "prysm") == Path("/b/prysm")
    assert calls == [(CL_TASK, "go_ethereum"), (CL_TASK, "prysm")]


def test_task_specific_scaffolds_skip_other_clients(monkeypatch, tmp_path):
    lh, nm = C.select(cl_client="lighthouse"), C.select("nethermind")
    assert C.task_unsupported(CL_TASK, lh) is None             # shared spectest-runners: the client's own runners
    assert C.task_unsupported(EL_TASK, nm) is None and C.task_unsupported(CL_SCAFFOLD, C.DEFAULT) is None
    why = C.task_unsupported(CL_SCAFFOLD, lh)
    assert "prysm-base.patch" in why and "lighthouse-base.patch" in why
    assert C.task_unsupported(L3, nm) is None                   # benchfork2: the task dir's nethermind-base.patch
    assert C.task_unsupported(L3, C.select("reth")) is None     # ... and its reth- (evm2-, alloy-hardforks-) base.patch
    assert C.task_unsupported(CL_SCAFFOLD, nm) is None          # the EL side of a CL task needs no task scaffold
    # a prysm-base.patch that only wires Prysm's spec-test runners (testing/spectest/) is not a task scaffold
    assert C.task_unsupported("attestation-weight-rebalance", lh) is None
    # a <client>-base.patch in the task dir makes it runnable, and is applied on top of the client's scaffold
    d = tmp_path / CL_SCAFFOLD
    d.mkdir()
    (d / "lighthouse-base.patch").write_text("x")
    monkeypatch.setattr(C, "task_dir", lambda t: tmp_path / t)
    assert C.task_unsupported(CL_SCAFFOLD, lh) is None
    got = []
    monkeypatch.setattr(source, "export_repo", lambda repo, patches: got.append((repo.name, patches)) or tmp_path)
    C.base_tree(CL_SCAFFOLD, "lighthouse")
    assert got == [("lighthouse", [*C.get("lighthouse").repo.patch_files, d / "lighthouse-base.patch"])]
    # a geth task scaffold with no <client>-base.patch, which the client's adapter does not cover, skips that client
    monkeypatch.setattr(bases, "task_base_specs",
                        lambda task: {"go_ethereum": {"commit": "c", "patches": ["benchfork", "some-geth-scaffold"]}})
    why = C.task_unsupported(EL_TASK, nm)
    assert "some-geth-scaffold" in why and "nethermind-base.patch" in why


def _git(cwd: Path, *a: str) -> str:
    return subprocess.run(["git", "-c", "user.email=a@b", "-c", "user.name=x", *a], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout.strip()


def _repo(d: Path, files: dict[str, str]) -> str:
    d.mkdir(parents=True)
    _git(d, "init", "-q")
    for k, v in files.items():
        (d / k).parent.mkdir(parents=True, exist_ok=True)
        (d / k).write_text(v)
    _git(d, "add", "-A")
    _git(d, "commit", "-qm", "c")
    return _git(d, "rev-parse", "HEAD")


def test_source_mirror_export_with_patches_and_submodules(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "MIRRORS", tmp_path / "mirrors")
    monkeypatch.setattr(bases, "CACHE", tmp_path / "bases")
    sub_sha = _repo(tmp_path / "up" / "sub", {"lib.txt": "sub v1\n"})
    up = tmp_path / "up" / "main"
    _repo(up, {"a.txt": "one\n", ".gitmodules": '[submodule "dep"]\n\tpath = vendor/dep\n\turl = ../sub\n'})
    _git(up, "update-index", "--add", "--cacheinfo", f"160000,{sub_sha},vendor/dep")
    _git(up, "commit", "-qm", "gitlink")
    pin = _git(up, "rev-parse", "HEAD")
    _git(up, "commit", "-q", "--allow-empty", "-m", "after the pin")
    pf_ = tmp_path / "bf.patch"
    pf_.write_text("--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-one\n+benchfork\n")
    repo = C.Repo("toy", str(up), pin, submodules=("*",))
    tree = source.export_repo(repo, [pf_])
    assert (tree / "a.txt").read_text() == "benchfork\n" and (tree / "vendor/dep/lib.txt").read_text() == "sub v1\n"
    assert (tree / ".exported").read_text().startswith(pin)
    assert source.export_repo(repo, [pf_]) == tree                  # cached
    m = source.mirror_path(str(up))
    assert m.is_dir() and source.has_commit(m, pin) and _git(m, "rev-parse", f"refs/eipbench/{pin}") == pin
    # the URL can be pointed at a local clone
    monkeypatch.setenv("EIPBENCH_CLIENT_URL_TOY", "/elsewhere")
    assert source.repo_url(repo) == "/elsewhere"
    with pytest.raises(HarnessError, match="cannot fetch"):
        source.ensure_commit(str(tmp_path / "nope"), "0" * 40)


# ------------------------------------------------------------------ attempt

def test_non_default_workspace_and_prompt(tmp_path, monkeypatch):
    srcs = {}
    for name in ("reth", "evm2", "alloy-hardforks", "alloy", "reth-core", "lighthouse"):
        d = tmp_path / "src" / name
        d.mkdir(parents=True)
        (d / "README").write_text(name)
        (d / ".exported").write_text(f"{name}-id\n")
        srcs[name] = d
    monkeypatch.setattr(C, "base_tree", lambda task, checkout: srcs[checkout])
    sel = C.select("reth", "lighthouse")
    run = tmp_path / "run"
    el, cl = at._workspace(X_TASK, run, True, sel)
    assert (el, cl) == (run / "reth", run / "lighthouse")
    assert all((run / n / "README").read_text() == n for n in srcs) and not (run / "reth" / ".exported").exists()
    # the harness's cargo config sits next to the checkouts, in none of them (so in no diff)
    from eip_bench.clients.reth import CARGO_CONFIG
    assert (run / ".cargo" / "config.toml").read_text() == CARGO_CONFIG and not (run / "lighthouse" / ".cargo").exists()
    p = at.make_prompt("gas-limit-target", Path("/r"), ("el", "cl"), tmp_path / "novis", sel)
    assert ("reth/ (Reth, execution layer; with evm2/, alloy-hardforks/, alloy/ (the alloy crates) and reth-core/ next "
            "to it, which reth builds against") in p and "lighthouse/ (Lighthouse" in p
    assert "these checkouts" in p and "your Reth with your Lighthouse beacon node" in p
    assert "geth" not in p and "Prysm" not in p and not re.search(r"(?<!car)go build", p)
    solo = at.make_prompt(EL_TASK, Path("/r"), ("el",), tmp_path / "novis", C.select("nethermind"))
    assert solo.startswith("You are working in a Nethermind checkout (the current directory).")
    assert "go-ethereum" not in solo and "cmd/evm" not in solo
    a = at.Attempt(X_TASK, "claude", None, "1", ("el",), run, el, None, run, run, {}, "", 1, sel)
    assert a.cwd == run           # an EL client with extra repos works from run/
    # the prompt reads no task file: whatever sits in the task dir besides spec.md never reaches the agent
    td = tmp_path / "task"
    td.mkdir()
    for f in ("agent_notes.md", "agent_notes.reth-lighthouse.md", "hints.md", "erratum.md"):
        (td / f).write_text(f"PLANTED {f}")
    monkeypatch.setattr(at, "task_dir", lambda t: td)
    for s in (sel, C.DEFAULT):
        assert "PLANTED" not in at.make_prompt(X_TASK, Path("/r"), ("el", "cl"), tmp_path / "novis", s)


# ------------------------------------------------------------------ prompt: scaffold sentences

PROMPT_GOLDEN = Path(__file__).resolve().parent / "fixtures" / "prompt_default_golden.json"


def _default_prompt_digest(task: str) -> str:
    import hashlib
    p = at.make_prompt(task, Path("/r"), config.task_layers(task), Path("/nonexistent-visible-fixtures"), C.DEFAULT)
    return hashlib.sha256(p.encode()).hexdigest()[:16]


def test_geth_prysm_prompts_are_pinned():
    """The prompt every task gets on the default clients (geth + Prysm), byte for byte: sha256[:16] of make_prompt with no
    visible fixtures and run dir /r, recorded in tests/fixtures/prompt_default_golden.json before non-default clients got
    scaffold sentences. Changing a default prompt is a deliberate act: regenerate the file with
    EIPBENCH_REGEN_PROMPT_GOLDEN=1 pytest tests/test_clients.py -k prompts_are_pinned."""
    gold = json.loads(PROMPT_GOLDEN.read_text())
    if os.environ.get("EIPBENCH_REGEN_PROMPT_GOLDEN"):
        PROMPT_GOLDEN.write_text(json.dumps({t: _default_prompt_digest(t) for t in sorted(config.all_tasks())},
                                            indent=1, sort_keys=True) + "\n")
        pytest.skip("regenerated")
    assert len(gold) >= 195
    assert {t: _default_prompt_digest(t) for t in gold} == gold


def test_client_scaffold_sentences_come_only_with_a_client_base_patch():
    """A non-default client's prompt names a scaffold only when the task's <client>-base.patch stands in for that
    default-client scaffold (clients.default_scaffolds): Nethermind's and Reth's BenchFork2 sentences on the two EL tasks
    whose geth base has benchfork2, nothing anywhere else. Each reads like geth's sentence for the same scaffold and sits
    where geth's does."""
    nm = dict(C.get("nethermind").adapter.prompt_facts().scaffolds)["benchfork2"]
    rt = dict(C.get("reth").adapter.prompt_facts().scaffolds)["benchfork2"]
    said = {(t, c): s for t in config.all_tasks() for c in ("nethermind", "reth", "lighthouse")
            if (s := at._scaffold(t, C.get(c)))}
    assert said == {(t, c): f" {s}" for t in ("blake3-state-root", "verkle-ipa-stateless-trie")
                    for c, s in (("nethermind", nm), ("reth", rt))}
    assert C.default_scaffolds(L3, C.get("nethermind")) == ["benchfork2"] and C.default_scaffolds(L3, C.get("geth")) == []
    assert C.default_scaffolds(L3, C.get("reth")) == ["benchfork2"]
    for client, sentence in (("nethermind", nm), ("reth", rt)):
        p = at.make_prompt(L3, Path("/r"), ("el",), Path("/nonexistent"), C.select(client))
        assert f"Amsterdam and earlier forks must behave exactly as before. {sentence}\n" in p
    g = at.make_prompt(L3, Path("/r"), ("el",), Path("/nonexistent"), C.DEFAULT)
    geth = dict(C.get("geth").adapter.prompt_facts().scaffolds)["benchfork2"]
    assert f"Amsterdam and earlier forks must behave exactly as before. {geth}\n" in g
    assert nm.split(" (")[0] == rt.split(" (")[0] == geth.split(" (")[0] == (
        "BenchFork2, a second fork after BenchFork, is defined too and is identical to BenchFork")
    for client in ("nethermind", "reth"):
        pew = at.make_prompt("parallel-execution-waves", Path("/r"), ("el",), Path("/nonexistent"), C.select(client))
        assert "BenchFork2" not in pew


def test_no_prompt_mentions_the_removed_gate():
    """M7 (#324): the gate was removed in 25b11624 (2026-11-30), so no prompt may say that a patch "fails the gate" or
    that "the gate" keeps a file. At scoring, changes to protected paths are discarded. Every task on every client pair
    (the EL prompt and the pair prompt). "Gate every behaviour change on BenchFork" is the verb and stays."""
    els = [n for n, c in C.CLIENTS.items() if c.layer == "el"]
    cls = [n for n, c in C.CLIENTS.items() if c.layer == "cl"]
    assert {"geth", "nethermind", "reth"} <= set(els) and {"prysm", "lighthouse"} <= set(cls)
    for el in els:
        for cl in cls:
            sel = C.select(el, cl)
            for t in sorted(config.all_tasks()):
                p = at.make_prompt(t, Path("/r"), config.task_layers(t), Path("/nonexistent"), sel)
                assert not re.search(r"\bthe gate\b|\bgate (?:keeps|drops|passes|fails)\b", p, re.I), (t, el, cl)


def test_no_scaffold_sentence_when_the_default_base_has_a_task_patch(monkeypatch):
    """As for a default client: a default-client base with a task-specific patch of its own (prysm-base.patch) may change
    what the shared scaffold gives, so the stand-in gets no sentence either; nor does a client without the stand-in."""
    nm = C.get("nethermind")
    monkeypatch.setattr(C, "default_scaffolds", lambda task, c: ["benchfork2", "geth-base.patch"])
    assert at._scaffold(L3, nm) == ""
    monkeypatch.setattr(C, "default_scaffolds", lambda task, c: ["benchfork2"])
    assert at._scaffold(L3, nm).startswith(" BenchFork2, a second fork")
    monkeypatch.setattr(C, "task_scaffold", lambda task, c: None)
    assert at._scaffold(L3, nm) == ""


def test_run_dir_name_carries_the_clients(tmp_path, monkeypatch):
    monkeypatch.setattr(at, "WORK", tmp_path)
    d = at.new_run_dir(EL_TASK, "claude", "1", "m", "lab", C.select("reth").tag(EL_TASK))
    assert re.fullmatch(rf"{EL_TASK}-claude-m-lab-reth-split1-\d+", d.name)
    assert re.fullmatch(rf"{EL_TASK}-claude-m-lab-split1-\d+", at.new_run_dir(EL_TASK, "claude", "1", "m", "lab").name)


def test_unsupported_task_is_refused_by_the_attempt(tmp_path):
    with pytest.raises(ValueError, match="prysm-base.patch"):
        at.prepare(CL_SCAFFOLD, tmp_path / "r", harness="claude", clients=C.select(cl_client="lighthouse"))


# ------------------------------------------------------------------ dispatch

@pytest.fixture
def hookless(monkeypatch):
    """Two registered clients whose adapter is the bare Adapter (every hook missing): every real client has an adapter
    now, so the not-supported paths are exercised on these."""
    for name, layer in (("toy-el", "el"), ("toy-cl", "cl")):
        monkeypatch.setitem(C.CLIENTS, name, C.Client(name, layer, name.capitalize(),
                                                      C.Repo(name, "https://example.invalid/toy.git", "0" * 40),
                                                      "Toy", "none"))
    return "toy-el", "toy-cl"


def _run(tmp_path: Path, el: str = "geth", cl: str = "prysm") -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "result.json").write_text(json.dumps({"exit": 0, "clients": {"el": el, "cl": cl}}))
    return tmp_path


@pytest.mark.parametrize("name,args", [("direct", ()), ("hive", ()), ("resource", ()), ("fullnode", ()),
                                       ("attacks", ()), ("cl", ()), ("pair", ())])
def test_components_without_an_adapter_hook_are_not_supported(tmp_path, hookless, name, args):
    run = _run(tmp_path, *hookless)
    who = "toy-cl" if name in ("cl", "pair") else "toy-el"
    with pytest.raises(C.ClientNotSupported, match=f"{name} is not supported on {who}"):
        getattr(components, name)(run, CL_TASK if name in ("cl", "pair") else EL_TASK, *args)


def test_prysm_devnet_refuses_an_el_without_a_node_role(tmp_path, hookless):
    with pytest.raises(C.ClientNotSupported, match="pair is not supported on toy-el yet: the devnet has no Toy-el EL role"):
        components.pair(_run(tmp_path, "toy-el"), CL_TASK)


def test_not_supported_is_an_infra_result_never_a_zero(tmp_path, monkeypatch, hookless):
    run = _run(tmp_path / "run", "toy-el")
    monkeypatch.setattr(pf, "pin_go", lambda: None)
    monkeypatch.setattr(pf, "pin_docker_host", lambda: None)
    out = tmp_path / "resource.json"
    monkeypatch.setattr(sys, "argv", ["worker", "resource", str(run), EL_TASK, str(out)])
    worker.main()
    d = json.loads(out.read_text())
    assert d["score"] is None and d["infra_error"] and d["not_supported"] == "toy-el"
    assert "resource is not supported on toy-el yet" in d["error"]


def test_geth_and_prysm_dispatch_to_the_original_code(tmp_path, monkeypatch):
    from eip_bench.clients.geth import GethAdapter
    got = []
    for fn in ("direct", "resource", "fullnode", "attacks"):
        monkeypatch.setattr(GethAdapter, fn, lambda self, run, task, fn=fn: got.append(f"geth_{fn}") or {"score": 1.0})
    monkeypatch.setattr(GethAdapter, "hive", lambda self, run, task: got.append("geth_hive") or {"score": 1.0})
    monkeypatch.setattr(components, "prysm_cl", lambda run, task: got.append("prysm_cl") or {"score": 1.0})
    monkeypatch.setattr(components, "pair_devnet",
                        lambda run, task, el, cl, scenarios=None: got.append(("pair_devnet", el.name, cl.name)) or {"score": 1.0})
    for name in ("direct", "hive", "resource", "fullnode", "attacks", "cl", "pair"):
        assert getattr(components, name)(tmp_path, EL_TASK) == {"score": 1.0}
    assert got == ["geth_direct", "geth_hive", "geth_resource", "geth_fullnode", "geth_attacks", "prysm_cl", ("pair_devnet", "geth", "prysm")]


def test_scored_tree_rules_come_from_the_adapters(monkeypatch, hookless):
    from eip_bench.workspace.patch import DEFAULT_PROTECTED, PRYSM_PROTECTED
    from eip_bench.workspace.scored_tree import task_protected
    assert task_protected(EL_TASK) == DEFAULT_PROTECTED and task_protected(CL_TASK, "prysm") == PRYSM_PROTECTED
    with pytest.raises(C.ClientNotSupported, match="protected paths is not supported on toy-cl"):
        task_protected(CL_TASK, "toy-cl")


def test_task_ids_and_skips(monkeypatch):
    from eip_bench.runtime import benchmark
    seen = []
    monkeypatch.setattr(benchmark, "_prepare_host", lambda *a, **k: seen.append(a[2] if len(a) > 2 else None))
    d = benchmark.eip_bench(tasks=f"{EL_TASK},{CL_SCAFFOLD},{L3}")
    assert [s.id for s in d.dataset] == [EL_TASK, CL_SCAFFOLD, L3]       # the defaults: the ids of before
    assert all("clients" not in s.metadata for s in d.dataset) and "clients" not in d.metadata
    t = benchmark.eip_bench(tasks=f"{EL_TASK},{CL_SCAFFOLD},{L3}", el_client="nethermind", cl_client="lighthouse")
    assert [s.id for s in t.dataset] == [f"{EL_TASK}@nethermind", f"{L3}@nethermind"]   # L3: its nethermind-base.patch
    assert t.dataset[0].metadata["clients"] == {"el": "nethermind", "cl": "prysm"}   # EL-only: the default CL (L2)
    assert set(t.metadata["skipped"]) == {CL_SCAFFOLD} and t.metadata["clients"]["el"] == "nethermind"
    r = benchmark.eip_bench(tasks=L3, el_client="reth")                  # L3: its reth-base.patch (+ evm2-, alloy-hardforks-)
    assert [s.id for s in r.dataset] == [f"{L3}@reth"] and not r.metadata.get("skipped")
    with pytest.raises(ValueError, match="every selected task is unsupported"):
        benchmark.eip_bench(tasks=CL_SCAFFOLD, cl_client="lighthouse")


def test_an_el_only_task_is_attempted_and_reported_on_the_default_cl_client():
    """L2 (#329): an EL-only task uses no CL client, so its attempt, sample and row name the default one whatever the
    run chose (`for_task`): runs that differ only in their CL client attempt one task and client pair. A CL or cross
    task keeps the run's CL client."""
    rl, rp = C.select("reth", "lighthouse"), C.select("reth")
    assert rl.for_task(EL_TASK) == rp and rp.for_task(EL_TASK) is rp and rl.for_task(L3) == rp
    assert rl.for_task(CL_TASK) is rl and rl.for_task(X_TASK) is rl
    assert C.select(cl_client="lighthouse").for_task(EL_TASK) == C.DEFAULT
    assert (rl.for_task(EL_TASK).key(EL_TASK), rl.for_task(EL_TASK).tag(EL_TASK)) == (rl.key(EL_TASK), rl.tag(EL_TASK))


def test_replay_of_another_client_pair_is_an_attempt_error(tmp_path):
    from inspect_ai.solver import TaskState

    from eip_bench.plugins.protocol import store_get
    from eip_bench.runtime import benchmark
    run = _run(tmp_path / "run", "reth")
    st = TaskState(model="none", sample_id=EL_TASK, epoch=1, input="x", messages=[], metadata={"task": EL_TASK})
    asyncio.run(benchmark.attempt(replay={EL_TASK: str(run)})(st, None))
    assert "attempted on Reth + Prysm" in store_get(st, "attempt_error")
    assert store_get(st, "row")["clients"] == {"el": "reth", "cl": "prysm"}
    st2 = TaskState(model="none", sample_id=EL_TASK, epoch=1, input="x", messages=[], metadata={"task": EL_TASK})
    asyncio.run(benchmark.attempt(replay={EL_TASK: str(run)}, el_client="reth")(st2, None))
    assert store_get(st2, "attempt_error") is None
    # L2 (#329): an EL-only run dir whose result.json names another CL client is an attempt of the same pair, and its
    # row names the default CL client under any CL option
    lh = _run(tmp_path / "lh", "reth", "lighthouse")
    for cl in ("prysm", "lighthouse"):
        st3 = TaskState(model="none", sample_id=EL_TASK, epoch=1, input="x", messages=[], metadata={"task": EL_TASK})
        asyncio.run(benchmark.attempt(replay={EL_TASK: str(lh)}, el_client="reth", cl_client=cl)(st3, None))
        assert store_get(st3, "attempt_error") is None and store_get(st3, "row")["clients"] == {"el": "reth", "cl": "prysm"}
        assert "agent_infra" not in store_get(st3, "row")


def test_replay_of_an_agent_infra_failure_is_an_attempt_error(tmp_path):
    """H6 (#317): a replayed run dir whose attempt ended in an agent infra failure (as the harness reads how an attempt
    ended) is never scored as the model's work: it is an attempt error, and its row says why (`agent_infra`)."""
    from inspect_ai.solver import TaskState

    from eip_bench.plugins.protocol import store_get
    from eip_bench.runtime import benchmark
    run = tmp_path / "run"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"exit": 1, "infra": "agent container disappeared"}))
    st = TaskState(model="none", sample_id=EL_TASK, epoch=1, input="x", messages=[], metadata={"task": EL_TASK})
    asyncio.run(benchmark.attempt(replay={EL_TASK: str(run)})(st, None))
    why = "cut from outside: agent container disappeared"
    assert f"ended in an agent infra failure ({why}): not the model's work" in store_get(st, "attempt_error")
    assert store_get(st, "row")["agent_infra"] == why and store_get(st, "row")["run"] == str(run)


# ------------------------------------------------------------------ agent sandbox images

NM_IMG, LH_IMG, PAIR_IMG = ("eipbench/agent-nethermind:latest", "eipbench/agent-lighthouse:latest",
                            "eipbench/agent-nethermind-lighthouse:latest")


def test_the_agent_image_has_the_toolchain_of_every_checkout():
    gl, np_, nl = C.select(cl_client="lighthouse"), C.select("nethermind"), C.select("nethermind", "lighthouse")
    assert C.DEFAULT.agent_image(X_TASK) is None                                 # the generic eipbench/agent
    assert gl.agent_image(EL_TASK) is None and gl.agent_image(CL_TASK) == gl.agent_image(X_TASK) == LH_IMG
    assert np_.agent_image(EL_TASK) == np_.agent_image(CL_TASK) == np_.agent_image(X_TASK) == NM_IMG
    assert nl.agent_image(EL_TASK) == NM_IMG                                     # an EL-only task: no Lighthouse checkout
    assert nl.agent_image(CL_TASK) == nl.agent_image(X_TASK) == PAIR_IMG == C.PAIR_AGENT_IMAGES["nethermind", "lighthouse"]
    rt = C.select("reth", "lighthouse")   # two Rust clients: the pair image (sandbox/reth/build.sh PAIR=lighthouse)
    assert rt.agent_image(EL_TASK) == "eipbench/agent-reth:alloy"
    assert rt.agent_image(CL_TASK) == rt.agent_image(X_TASK) == C.PAIR_AGENT_IMAGES["reth", "lighthouse"] \
        == "eipbench/agent-reth-lighthouse:alloy"
    for (el, cl), img in C.PAIR_AGENT_IMAGES.items():   # pair images exist only where both clients bring an image
        assert (C.get(el).layer, C.get(cl).layer) == ("el", "cl") and C.get(el).agent_image and C.get(cl).agent_image


def test_a_pair_of_two_toolchain_images_without_a_pair_image_is_refused(monkeypatch):
    monkeypatch.delitem(C.PAIR_AGENT_IMAGES, ("reth", "lighthouse"))   # never the EL image alone
    rt = C.select("reth", "lighthouse")
    assert rt.agent_image(EL_TASK) == "eipbench/agent-reth:alloy"
    with pytest.raises(C.ClientNotSupported, match="agent sandbox of .* is not supported on reth \\+ lighthouse yet"):
        rt.agent_image(CL_TASK)


def test_the_attempt_runs_its_agent_in_the_pair_image(monkeypatch, tmp_path):
    from eip_bench.runtime import agent_sandbox, lifecycle
    for v in (agent_sandbox.IMAGE_ENV, agent_sandbox.MODE_ENV):
        monkeypatch.delenv(v, raising=False)                # restored after the test (main sets them)
    monkeypatch.setattr(lifecycle, "exit_on_sigterm", lambda: None)
    monkeypatch.setattr(pf, "pin_go", lambda *a, **k: None)
    seen = []

    class Stop(Exception):
        pass

    def prepare(task, run, **kw):
        seen.append((task, kw["clients"], agent_sandbox.image()))
        raise Stop
    monkeypatch.setattr(at, "prepare", prepare)
    for el, cl, task, img in (("nethermind", "lighthouse", X_TASK, PAIR_IMG), ("geth", "lighthouse", CL_TASK, LH_IMG),
                              ("nethermind", "prysm", CL_TASK, NM_IMG)):
        with pytest.raises(Stop):
            at.main([task, "--run-dir", str(tmp_path / f"{el}-{cl}"), "--harness", "codex", "--el-client", el,
                     "--cl-client", cl])
        assert seen[-1] == (task, C.select(el, cl), img)


def test_preflight_checks_the_agent_images_of_the_chosen_tasks(monkeypatch, tmp_path):
    from eip_bench.runtime import agent_sandbox, benchmark
    monkeypatch.setattr(benchmark, "WORK", tmp_path)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(pf, "pin_go", lambda *a, **k: None)
    monkeypatch.setattr(pf, "pin_docker_host", lambda *a, **k: None)
    monkeypatch.setattr(pf, "check", lambda **k: [])
    for n in ("nethermind", "lighthouse", "reth"):
        monkeypatch.setattr(type(C.get(n).adapter), "preflight", lambda self: [])
    built = {NM_IMG, LH_IMG}
    monkeypatch.setattr(agent_sandbox, "check_image", lambda img: [] if img in built else [f"image {img} missing"])
    nl = C.select("nethermind", "lighthouse")
    benchmark._prepare_host(["cl"], "claude", nl, [EL_TASK])                 # only Nethermind's image is needed
    benchmark._prepare_host(["cl"], None, nl, [CL_TASK])                     # replay / host agents: no agent image
    with pytest.raises(RuntimeError, match=f"image {PAIR_IMG} missing"):
        benchmark._prepare_host(["cl"], "claude", nl, [EL_TASK, CL_TASK])
    built.add(PAIR_IMG)
    benchmark._prepare_host(["cl"], "claude", nl, [EL_TASK, CL_TASK, X_TASK])
    rl = C.select("reth", "lighthouse")
    with pytest.raises(RuntimeError, match="image eipbench/agent-reth-lighthouse:alloy missing"):
        benchmark._prepare_host(["cl"], "claude", rl, [CL_TASK])
    monkeypatch.delitem(C.PAIR_AGENT_IMAGES, ("reth", "lighthouse"))
    with pytest.raises(RuntimeError, match="no image has both"):
        benchmark._prepare_host(["cl"], "claude", rl, [CL_TASK])


def test_lighthouse_nethermind_and_reth_agent_images_build_on_the_harness_agent_image():
    """The client agent images (and the pair image built from them) start from the image the harness runs agents in,
    with prysm-gen and the login-shell PATH; an older eipbench/agent:latest left cargo / go off the PATH of `bash -lc`
    and has no prysm-gen, which the Prysm side of Reth + Prysm (agent image eipbench/agent-reth) needs."""
    from eip_bench.runtime.agent_sandbox import IMAGE
    sandbox = Path(__file__).resolve().parents[1] / "sandbox"
    assert f"ARG AGENT_IMAGE={IMAGE}\n" in (sandbox / "lighthouse" / "Dockerfile.agent").read_text()
    assert f"ARG AGENT_BASE={IMAGE}\n" in (sandbox / "nethermind" / "Dockerfile.agent").read_text()
    reth = (sandbox / "reth" / "Dockerfile.agent").read_text()
    assert f"ARG AGENT_BASE={IMAGE}\n" in reth and "FROM ${AGENT_BASE}\n" in reth and "AGENT_TAG" not in reth
    assert C.select("reth", "prysm").agent_image(X_TASK) == C.CLIENTS["reth"].agent_image
    for rel in ("reth/build.sh", "nethermind/build-agent.sh"):
        text = (sandbox / rel).read_text()
        assert "sandbox/_common.sh" in text and "resolve_pair_agent_images" in text
    # Verify resolve_pair_agent_images dynamically for standalone and pair builds
    for el, pair, want_base, want_out in (
        ("reth", "", IMAGE, "eipbench/agent-reth:alloy"),
        ("reth", "lighthouse", C.CLIENTS["lighthouse"].agent_image, C.PAIR_AGENT_IMAGES[("reth", "lighthouse")]),
        ("nethermind", "", IMAGE, "eipbench/agent-nethermind:t"),
        ("nethermind", "lighthouse", C.CLIENTS["lighthouse"].agent_image, C.PAIR_AGENT_IMAGES[("nethermind", "lighthouse")]),
    ):
        default_out = "eipbench/agent-reth:alloy" if el == "reth" else "eipbench/agent-nethermind:t"
        cmd = (f'docker() {{ return 0; }}; source sandbox/_common.sh; '
               f'resolve_pair_agent_images {el} {default_out} {shlex.quote(sys.executable)}; echo "$BASE|$OUT"')
        out = subprocess.run(["bash", "-c", cmd], cwd=sandbox.parent, env={**os.environ, "PAIR": pair, "PYTHONPATH": "src"},
                             capture_output=True, text=True, check=True).stdout.strip()
        assert out == f"{want_base}|{want_out}"


def _pair_cargo(tmp_path: Path) -> Path:
    """sandbox/reth/pair-cargo.sh filled in as Dockerfile.agent-pair does for Reth + Lighthouse, in front of a fake
    cargo that prints what the real one would run with."""
    sandbox = Path(__file__).resolve().parents[1] / "sandbox" / "reth"
    real = tmp_path / "real-cargo"
    real.write_text('#!/bin/sh\necho "tc=${RUSTUP_TOOLCHAIN-} home=$CARGO_HOME target=$CARGO_TARGET_DIR '
                    'inc=${CARGO_INCREMENTAL-unset} jobs=${CARGO_BUILD_JOBS-unset} args=$*"\n')
    real.chmod(0o755)
    vals = {"CHECKOUT": "lighthouse", "TOOLCHAIN": "1.91.0-x", "CARGO_HOME": "/usr/local/cargo",
            "TARGET_DIR": "/opt/cargo-target", "INCREMENTAL": "1", "RETH_CARGO_HOME": "/opt/cargo-home",
            "RETH_TARGET_DIR": "/opt/cargo-target", "RETH_INCREMENTAL": "0", "RETH_JOBS": "4", "CARGO": str(real)}
    text = (sandbox / "pair-cargo.sh").read_text()
    names = set(re.findall(r"@([A-Z_]+)@", text))
    assert names == set(vals)
    dockerfile = (sandbox / "Dockerfile.agent-pair").read_text()
    assert all(f"s|@{n}@|" in dockerfile for n in names)          # the image fills in every placeholder
    for k, v in vals.items():
        text = text.replace(f"@{k}@", v)
    w = tmp_path / "cargo"
    w.write_text(text)
    w.chmod(0o755)
    return w


def test_the_reth_lighthouse_image_cargo_builds_each_checkout_with_its_own_clients_setup(tmp_path):
    w = _pair_cargo(tmp_path)
    run = tmp_path / "runs" / "r1"
    for c in ("reth", "lighthouse"):
        (run / c / "beacon_node").mkdir(parents=True)
        (run / c / "Cargo.toml").write_text("")
    env = {"PATH": "/usr/bin:/bin", "CARGO_HOME": "/opt/cargo-home", "CARGO_TARGET_DIR": "/opt/cargo-target",
           "CARGO_INCREMENTAL": "0", "CARGO_BUILD_JOBS": "4"}
    def out(cwd, *a, **e):
        return subprocess.run([str(w), *a], cwd=cwd, env={**env, **e}, capture_output=True,
                                                  text=True, check=True).stdout.strip()
    lh = "tc=1.91.0-x home=/usr/local/cargo target=/opt/cargo-target inc=1 jobs=unset"
    reth = "tc= home=/opt/cargo-home target=/opt/cargo-target inc=0 jobs=4"
    assert out(run / "lighthouse" / "beacon_node", "build", "--release") == f"{lh} args=build --release"
    assert out(run / "reth", "reth-build") == f"{reth} args=reth-build"
    assert out(run, "build") == f"{reth} args=build"                       # the run dir: not the Lighthouse checkout
    assert out(run, "test", "--manifest-path", "lighthouse/Cargo.toml").startswith(lh)
    assert out(run / "reth", "test", f"--manifest-path={run}/lighthouse/Cargo.toml").startswith(lh)
    assert out(run, "-C", "lighthouse", "build").startswith(lh)
    assert out(run / "lighthouse", "run", "--", "-C", str(run / "reth")).startswith(lh)   # after --: the program's
    assert out(run / "reth", "run", "--", "--manifest-path", "lighthouse/Cargo.toml").startswith(reth)
    # what the agent set itself stays
    assert out(run / "lighthouse", "build", CARGO_TARGET_DIR="/tmp/t", RUSTUP_TOOLCHAIN="1.96.0", CARGO_BUILD_JOBS="2") \
        == "tc=1.96.0 home=/usr/local/cargo target=/tmp/t inc=1 jobs=2 args=build"
    (run / "x" / "lighthouse").mkdir(parents=True)                       # a dir of that name without a Cargo.toml
    assert out(run / "x" / "lighthouse", "build").startswith(reth)


def test_the_reth_lighthouse_image_keeps_its_cargo_first_in_login_shells():
    """/etc/profile resets PATH in `bash -lc` and the agent image's zz-eipbench-toolchains.sh then puts rustup's cargo
    first: the pair image's profile script runs after it and puts the pair cargo back in front."""
    sandbox = Path(__file__).resolve().parents[1] / "sandbox"
    m = re.search(r"COPY pair-cargo-profile\.sh (/etc/profile\.d/\S+)", (sandbox / "reth" / "Dockerfile.agent-pair").read_text())
    assert m and Path(m.group(1)).name > "zz-eipbench-toolchains.sh"          # profile.d runs in name order
    assert "/etc/profile.d/zz-eipbench-toolchains.sh" in (sandbox / "agent" / "Dockerfile").read_text()
    prof = sandbox / "reth" / "pair-cargo-profile.sh"
    for path in ("/usr/local/cargo/bin:/usr/bin", "/opt/eipbench/bin:/usr/bin", "/usr/local/cargo/bin:/opt/eipbench/bin:/bin"):
        out = subprocess.run(["/bin/sh", "-c", f'. "{prof}"; echo "$PATH"'], env={"PATH": path}, capture_output=True,
                             text=True, check=True).stdout.strip()
        assert out.startswith("/opt/eipbench/bin:") and out.endswith(path.split(":", 1)[1])
