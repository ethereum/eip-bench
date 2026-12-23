"""Task base commits: exported with git archive into a cache, unknown commits fail with a hint."""
import pytest
from conftest import git_init_repo, git_run

from eip_bench.workspace.base_trees import export_commit, task_bases


def _git(d, *a):
    return git_run("-c", "user.email=a@b", "-c", "user.name=x", *a, cwd=d)


def test_export_commit_is_that_commit_and_cached(tmp_path):
    repo = git_init_repo(tmp_path / "r", {"f.txt": "one"}, message="one")
    first = _git(repo, "rev-parse", "HEAD")
    (repo / "f.txt").write_text("two")
    _git(repo, "commit", "-qam", "two")
    out = export_commit(repo, first[:9], tmp_path / "out")
    assert (out / "f.txt").read_text() == "one"
    assert not (out / ".git").exists()
    assert export_commit(repo, first, tmp_path / "out") == out      # same commit, same directory
    with pytest.raises(RuntimeError, match="submodule update"):
        export_commit(repo, "0" * 40, tmp_path / "out2")


def test_task_bases_of_pair_tasks():
    b = task_bases("blob-cap-backoff")
    assert set(b) >= {"go_ethereum", "prysm"} and task_bases("blob-cap-backoff") == b
    from eip_bench.workspace.base_trees import task_base_specs
    # no-scaffold (v2): no task patch, the shared whole-chain spectest runners only
    assert task_base_specs("withdrawal-batch-cap")["prysm"]["patches"] == ["benchfork", "spectest-runners", "spectest-wholechain"]


def test_geth_is_upstream_at_a_fixed_commit_plus_patches():
    """Every task starts Geth at the scoring image pin plus scaffold patches."""
    from eip_bench.config import GETH_PIN, all_tasks
    from eip_bench.workspace.base_trees import PATCHES, task_base_specs
    for t in all_tasks():
        g = task_base_specs(t)["go_ethereum"]
        assert g["commit"] == GETH_PIN and g["patches"][0] == "benchfork", t
        assert all((PATCHES / "go-ethereum" / f"{p}.patch").is_file() for p in g["patches"]), t


def test_patched_base_tree_is_cached_by_patch_content(tmp_path, monkeypatch):
    """A patched export lands in its own cache dir (commit + patch hash) and applies the patch."""
    import subprocess

    import eip_bench.workspace.base_trees as B
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run("git init -q && echo a > f && git add f && git -c user.email=a@b -c user.name=x commit -qm a", shell=True, cwd=repo, check=True)
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    patch = tmp_path / "p.patch"
    patch.write_text("diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n")
    plain = B.export_commit(repo, sha, tmp_path / "cache" / "k")
    patched = B.export_commit(repo, sha, tmp_path / "cache" / "k", [patch])
    assert plain != patched and (plain / "f").read_text() == "a\n" and (patched / "f").read_text() == "b\n"
    assert not (patched / ".git").exists() and (patched / ".exported").read_text().startswith(sha + "+")


def test_prysm_is_upstream_at_a_fixed_commit_plus_patches():
    """Every task starts Prysm at the scoring image pin plus shared and task-specific patches."""
    from eip_bench.config import PRYSM_PIN, all_tasks
    from eip_bench.workspace.base_trees import PATCHES, task_base_specs, task_dir
    for t in all_tasks():
        s = task_base_specs(t)["prysm"]
        assert s["commit"] == PRYSM_PIN and s["patches"][0] == "benchfork", t
        assert all((task_dir(t) / p).is_file() if p.endswith(".patch") else (PATCHES / "prysm" / f"{p}.patch").is_file()
                   for p in s["patches"]), t
    for t in ("credential-rotation", "request-outcome-receipts"):
        assert (task_dir(t) / "verifiers" / "cl_overlay.patch").is_file()


def test_vendor_entries_are_submodule_gitlinks():
    """Only Hive and the two specification repositories belong in vendor/."""
    from eip_bench.config import HIVE_PIN, PATCHES, REPO
    from eip_bench.workspace.specs import BASES

    expected = {"vendor/hive": HIVE_PIN, **{f"vendor/{repo}": pin for repo, (pin, _) in BASES.items()}}
    entries = git_run("ls-tree", "HEAD", "vendor/", cwd=REPO).splitlines()
    assert sorted(entries) == sorted(f"160000 commit {pin}\t{path}" for path, pin in expected.items())
    modules = git_run("config", "-f", ".gitmodules", "--get-regexp", r"^submodule\..*\.path$", cwd=REPO)
    assert {line.split()[1] for line in modules.splitlines()} == set(expected)
    assert (PATCHES / "hive" / "eip-bench.patch").is_file()


@pytest.mark.parametrize("key, name", [("go_ethereum", "geth"), ("prysm", "prysm")])
def test_task_sources_use_pinned_mirrors_and_ordered_patches(key, name, tmp_path, monkeypatch):
    from eip_bench import clients
    from eip_bench.clients import source
    from eip_bench.workspace import base_trees as bases

    upstream = git_init_repo(tmp_path / "upstream", {"f": "original\n"})
    pin = _git(upstream, "rev-parse", "HEAD")
    (upstream / "f").write_text("newer\n")
    _git(upstream, "commit", "-qam", "advance")
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.yaml").write_text(f"bases:\n  {key}: {{commit: {pin}, patches: [shared, extra.patch]}}\n")
    patch_dir = tmp_path / "patches" / ("go-ethereum" if name == "geth" else name)
    patch_dir.mkdir(parents=True)
    (patch_dir / "shared.patch").write_text("--- a/f\n+++ b/f\n@@ -1 +1 @@\n-original\n+shared\n")
    (task / "extra.patch").write_text("--- a/f\n+++ b/f\n@@ -1 +1 @@\n-shared\n+task\n")
    monkeypatch.setattr(bases, "task_dir", lambda _: task)
    monkeypatch.setattr(bases, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(clients, "PATCHES", patch_dir.parent)
    monkeypatch.setattr(source, "MIRRORS", tmp_path / "mirrors")
    monkeypatch.setenv(f"EIPBENCH_CLIENT_URL_{name.upper()}", str(upstream))
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    tree = clients.base_tree("task", name)
    assert (tree / "f").read_text() == "task\n"
    assert tree.name.startswith(f"{key}-{pin[:12]}+")
    upstream.rename(tmp_path / "offline")
    monkeypatch.setattr(bases, "CACHE", tmp_path / "fresh")
    assert (clients.base_tree("task", name) / "f").read_text() == "task\n"


def test_agent_build_context_caches_local_go_replacements(tmp_path, monkeypatch):
    import runpy
    from dataclasses import replace

    from eip_bench import clients, config
    from eip_bench.clients import source
    from eip_bench.workspace import base_trees as bases

    monkeypatch.setattr(source, "MIRRORS", tmp_path / "mirrors")
    monkeypatch.setattr(bases, "CACHE", tmp_path / "cache")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    for key, repo in clients.BASE_REPOS.items():
        upstream = git_init_repo(tmp_path / repo.name, {
            "go.mod": f"module {repo.name}\nreplace example.org/dep => ./local\n",
            "go.sum": "example\n",
            "local/go.mod": "module example.org/dep\n",
        })
        pin = _git(upstream, "rev-parse", "HEAD")
        monkeypatch.setenv(f"EIPBENCH_CLIENT_URL_{repo.name.upper()}", str(upstream))
        monkeypatch.setitem(clients.BASE_REPOS, key, replace(repo, commit=pin, patches=()))

    monkeypatch.setattr(config, "all_tasks", lambda: [])
    script = runpy.run_path(str(config.REPO / "sandbox/agent/build-context.py"))
    out = tmp_path / "out"
    script["build_context"](out)
    assert len(list((out / "mods").iterdir())) == 2
    for key, repo in clients.BASE_REPOS.items():
        mod, = (out / "mods").glob(f"{key}-*")
        assert (mod / "local/go.mod").read_text() == "module example.org/dep\n"
        warm = out / "warm" / repo.name
        assert (warm / "go.mod").read_bytes() == (mod / "go.mod").read_bytes()
        assert not (warm / ".exported").exists() and not (warm / ".git").exists()
