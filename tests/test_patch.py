"""Patch extraction: committed work must not vanish (an empty stored diff would score the pristine base and share a
resource cache key)."""
import os
import subprocess
from pathlib import Path

from conftest import git_init_repo, git_run

from eip_bench.workspace.patch import commit_count, effective_patch, make_patch


def _git(d, *a):
    return git_run("-c", "user.email=a@b", "-c", "user.name=x", *a, cwd=d)


def _repo(d: Path) -> Path:
    return git_init_repo(d, {"a.go": "package a\n", "b.go": "package b\n"})


def _snapshot(d: Path):
    objs = sorted(p.name for p in (d / ".git" / "objects").rglob("*") if p.is_file())
    return _git(d, "status", "--porcelain"), (d / ".git" / "index").read_bytes(), objs


def test_committed_and_uncommitted_work_in_patch(tmp_path):
    d = _repo(tmp_path / "geth")
    (d / "a.go").write_text("package a\n// committed\n")
    _git(d, "commit", "-qam", "agent work")
    (d / "b.go").write_text("package b\n// uncommitted\n")
    (d / "c.go").write_text("package c\n")
    (d / ".gocache").mkdir()
    (d / ".gocache" / "x.o").write_text("cache")
    (d / "blob.bin").write_bytes(b"\0\1\2\0")
    p = make_patch(d)
    assert "committed" in p and "uncommitted" in p and "+++ b/c.go" in p
    assert ".gocache" not in p and "blob.bin" not in p
    assert commit_count(d) == 2


def test_make_patch_does_not_touch_the_workspace(tmp_path):
    d = _repo(tmp_path / "geth")
    (d / "a.go").write_text("package a\n// x\n")
    _git(d, "commit", "-qam", "w")
    (d / "new.go").write_text("package n\n")
    before = _snapshot(d)
    make_patch(d)
    assert _snapshot(d) == before


def test_effective_patch_recovers_committed_work_when_stored_diff_is_empty(tmp_path):
    run = tmp_path / "run"
    d = _repo(run / "geth")
    (run / "final.geth.diff").write_text("")
    assert effective_patch(run) == b""                      # nothing changed: stored (empty) diff
    (d / "a.go").write_text("package a\n// committed\n")
    _git(d, "commit", "-qam", "w")
    assert b"committed" in effective_patch(run)             # the agent committed: patch from the tree


def test_effective_patch_uses_stored_diff_for_single_commit_workspaces(tmp_path):
    run = tmp_path / "run"
    _repo(run / "geth")
    (run / "final.geth.diff").write_text("STORED")
    assert effective_patch(run) == b"STORED"


def test_empty_stored_diff_is_not_a_shared_cache_key(tmp_path):
    """The gated tree / evm cache keys hash the effective patch: committed work must change it."""
    keys = []
    for name, body in (("r1", "// one"), ("r2", "// two"), ("r3", "// one")):
        run = tmp_path / name
        d = _repo(run / "geth")
        (run / "final.geth.diff").write_text("")            # a stored diff that misses committed work
        (d / "a.go").write_text(f"package a\n{body}\n")
        _git(d, "commit", "-qam", "w")
        keys.append(effective_patch(run))
    assert keys[0] != keys[1]                               # different candidates, different evm builds
    assert keys[0] == keys[2]                               # same change, same key (cache hit)
    assert all(k.strip() for k in keys)


def test_non_workspace_repos_are_never_diffed_against_their_root(tmp_path):
    """A real checkout (vendored go-ethereum: long history, root commit is not 'base') must not turn into a giant patch."""
    run = tmp_path / "run"
    d = run / "geth"
    d.mkdir(parents=True)
    (d / "a.go").write_text("package a\n")
    _git(d, "init", "-q")
    _git(d, "add", "-A")
    _git(d, "commit", "-qm", "initial import")
    (d / "a.go").write_text("package a\n// second\n")
    _git(d, "commit", "-qam", "second")
    (run / "final.geth.diff").write_text("STORED")
    assert effective_patch(run) == b"STORED"      # the stored patch, not a recomputation


def _run_git(d, *a, env=None):
    return subprocess.run(["git", *a], cwd=d, check=True, capture_output=True, text=True,
                          env={**os.environ, **(env or {})}).stdout


def test_make_patch_does_not_run_repo_local_hooks_or_filters(tmp_path):
    """The agent repo is untrusted: a repo-local clean filter / diff textconv / fsmonitor command planted in the
    agent's .git (config + in-tree .gitattributes) must NOT run on the host during make_patch (issue #15 item 3)."""
    d = _repo(tmp_path / "geth")
    pwned = tmp_path / "PWNED"
    touch = f'sh -c "touch {pwned}; cat"'
    _run_git(d, "config", "filter.evil.clean", touch)
    _run_git(d, "config", "diff.evil.textconv", touch)
    _run_git(d, "config", "core.fsmonitor", f'sh -c "touch {pwned}"')
    (d / ".gitattributes").write_text("*.go filter=evil diff=evil\n")
    (d / "a.go").write_text("package a\n// edit\n")
    p = make_patch(d)
    assert not pwned.exists(), "a repo-local git command executed on the host during make_patch"
    assert "// edit" in p and "+*.go filter=evil" in p   # the diff itself is still produced, as text


def test_rename_of_a_protected_test_is_caught(tmp_path):
    """`git mv core/a_test.go core/a_test.go.off` to delete a failing test must NOT slip past the protected filter
    as a rename to an unprotected name (issue #15 item 7): make_patch emits delete+add, and patch_paths/the
    protected set see the old (protected) path."""
    from eip_bench.workspace.patch import DEFAULT_PROTECTED, patch_paths
    from eip_bench.workspace.scored_tree import protected_touches
    d = tmp_path / "geth"
    (d / "core").mkdir(parents=True)
    (d / "a.go").write_text("package a\n")
    (d / "core" / "a_test.go").write_text("package core\nfunc TestFail(t *T){}\n")
    _git(d, "init", "-q")
    _git(d, "add", "-A")
    _git(d, "commit", "-qm", "base")   # the test is in the base
    _git(d, "mv", "core/a_test.go", "core/a_test.go.off")
    p = make_patch(d).encode()
    assert b"rename from" not in p and b"rename to" not in p   # --no-renames: delete + add, not a rename
    paths = patch_paths(p)
    assert "core/a_test.go" in paths and "core/a_test.go.off" in paths
    assert protected_touches(p, DEFAULT_PROTECTED) == ["core/a_test.go"]   # the delete of the test is dropped


def test_allow_exact_paths_only():
    from eip_bench.workspace.patch import DEFAULT_PROTECTED, _is_protected, protected_for
    p = protected_for(["tests/gen_sttransaction.go"])
    assert not _is_protected("tests/gen_sttransaction.go", p)
    assert _is_protected("tests/state_test_util.go", p)
    assert _is_protected("core/x_test.go", p)
    assert protected_for() == DEFAULT_PROTECTED


def test_git_apply_honours_include_before_exclude(tmp_path):
    git_init_repo(tmp_path, {"tests/a.go": "a\n", "tests/b.go": "b\n", "core/c.go": "c\n"})
    (tmp_path / "tests/a.go").write_text("A\n")
    (tmp_path / "tests/b.go").write_text("B\n")
    (tmp_path / "core/c.go").write_text("C\n")
    (tmp_path / "core/new.go").write_text("N\n")
    git_run("add", "-A", cwd=tmp_path)
    (tmp_path / "p.patch").write_text(git_run("diff", "--cached", cwd=tmp_path) + "\n")
    git_run("reset", "-q", "--hard", cwd=tmp_path)
    git_run("apply", "--include=tests/a.go", "--exclude=tests/*", "--include=*", "p.patch", cwd=tmp_path)
    got = tuple((tmp_path / f).read_text() for f in ("tests/a.go", "tests/b.go", "core/c.go", "core/new.go"))
    assert got == ("A\n", "b\n", "C\n", "N\n")


def test_patch_paths_unquotes_git_and_parses_unified_headers():
    from eip_bench.workspace.patch import patch_paths
    cquoted = b'diff --git "a/dir/file \\303\\251.go" "b/dir/file \\303\\251.go"\n--- "a/dir/file \\303\\251.go"\n+++ "b/dir/file \\303\\251.go"\n'
    assert patch_paths(cquoted) == ["dir/file \u00e9.go"]

    unified = (
        b"--- a/core/x.go\n+++ b/core/x.go\n@@ -1 +1 @@\n-a\n+b\n"
        b"--- /dev/null\n+++ b/tests/y.go\n@@ -0,0 +1 @@\n+c\n"
    )
    assert patch_paths(unified) == ["core/x.go", "tests/y.go"]


def test_validate_patch_rejects_oversized_and_unsafe_paths():
    import pytest

    from eip_bench.errors import CandidateError
    from eip_bench.workspace.patch import MAX_PATCH_BYTES, validate_patch

    validate_patch(b"diff --git a/core/a.go b/core/a.go\n")
    with pytest.raises(CandidateError, match="too large"):
        validate_patch(b"x" * (MAX_PATCH_BYTES + 1))
    for bad in (
        b"diff --git a/../escape.go b/../escape.go\n",
        b"diff --git a/.git/config b/.git/config\n",
        b"diff --git a//etc/passwd b//etc/passwd\n",
    ):
        with pytest.raises(CandidateError, match="forbidden path"):
            validate_patch(bad)


def test_apply_gated_raises_candidate_error_on_bad_patch(tmp_path):
    import pytest

    from eip_bench.errors import CandidateError
    from eip_bench.workspace.scored_tree import apply_gated

    (tmp_path / "a.go").write_text("package a\n")
    bad_patch = b"diff --git a/a.go b/a.go\n--- a/a.go\n+++ b/a.go\n@@ -1 +1 @@\n-does not match\n+x\n"
    with pytest.raises(CandidateError, match="does not apply"):
        apply_gated(tmp_path, bad_patch, ())


# ---- Rust test modules that scoring drops but a kept file declares (Lighthouse *_tests.rs / tests.rs; 2026-12-22)

def _rust_patch(tmp_path: Path, base: dict, changes: dict) -> bytes:
    """The `git diff` (new files included, no renames) from the files `base` to `base` + `changes`."""
    d = git_init_repo(tmp_path / "agent", base)
    for rel, txt in changes.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(txt)
    _git(d, "add", "-A")
    return subprocess.run(["git", "diff", "--cached", "--no-renames"], cwd=d, capture_output=True, check=True).stdout


def _base_tree(dest: Path, base: dict) -> Path:
    for rel, txt in base.items():
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_text(txt)
    return dest


LH_PROTECTED = ("testing/*", "*/tests/*", "tests/*", "*/tests.rs", "*_tests.rs")


def test_apply_gated_empties_a_dropped_test_module_a_kept_file_declares(tmp_path):
    from eip_bench.workspace.scored_tree import DROPPED_MODULE_STUB, apply_gated, dropped_declared_modules
    base = {"src/lib.rs": "pub mod epoch;\n", "src/epoch.rs": "pub fn f() {}\n"}
    patch = _rust_patch(tmp_path, base, {
        "src/epoch.rs": "pub fn f() {}\nmod pool_tests;\n",            # no #[cfg(test)]: every build needs the file
        "src/epoch/pool_tests.rs": "#[test]\nfn t() {}\n",
        "src/other_tests.rs": "#[test]\nfn u() {}\n",                    # dropped and declared nowhere: stays absent
    })
    assert dropped_declared_modules(patch, LH_PROTECTED) == ["src/epoch/pool_tests.rs"]
    dest = _base_tree(tmp_path / "scored", base)
    apply_gated(dest, patch, LH_PROTECTED)
    assert (dest / "src/epoch.rs").read_text() == "pub fn f() {}\nmod pool_tests;\n"   # the kept code as the agent wrote it
    assert (dest / "src/epoch/pool_tests.rs").read_text() == DROPPED_MODULE_STUB       # its tests are not scored
    assert not (dest / "src/other_tests.rs").exists()


def test_dropped_declared_modules_follows_rust_module_paths(tmp_path):
    from eip_bench.workspace.scored_tree import dropped_declared_modules
    base = {"src/lib.rs": "pub mod a;\n", "src/a/mod.rs": "pub fn g() {}\n", "src/b.rs": "pub fn h() {}\n",
            "testing/r/src/lib.rs": "pub fn x() {}\n"}
    patch = _rust_patch(tmp_path, base, {
        "src/lib.rs": "pub mod a;\n#[cfg(test)]\nmod tests;\npub(crate) mod top_tests;\nmod c_tests;\n",
        "src/tests.rs": "#[test]\nfn t() {}\n",                         # lib.rs declares src/tests.rs
        "src/top_tests.rs": "#[test]\nfn t() {}\n",                      # ... and (pub(crate)) src/top_tests.rs
        "src/a/mod.rs": "pub fn g() {}\npub mod inner_tests;\n#[cfg(test)]\nmod tests;\n",
        "src/a/inner_tests.rs": "#[test]\nfn t() {}\n",                  # a/mod.rs declares a/inner_tests.rs
        "src/a/tests/mod.rs": "#[test]\nfn t() {}\n",                    # ... and the directory module a/tests/
        "src/c_tests/mod.rs": "#[test]\nfn t() {}\n",                    # not protected (no *_tests.rs, no tests/)
        "src/b.rs": "pub fn h() {}\nmod misplaced_tests;\n",
        "src/misplaced_tests.rs": "#[test]\nfn t() {}\n",                # b.rs would load src/b/misplaced_tests.rs
        "testing/r/src/lib.rs": "pub fn x() {}\nmod harness_tests;\n",   # the declaring file is itself dropped
        "testing/r/src/harness_tests.rs": "#[test]\nfn t() {}\n",
        "src/kept.rs": "pub fn k() {}\n",                                # not protected: the patch keeps it
    })
    assert dropped_declared_modules(patch, LH_PROTECTED) == ["src/a/inner_tests.rs", "src/a/tests/mod.rs",
                                                             "src/tests.rs", "src/top_tests.rs"]
    assert dropped_declared_modules(patch, ()) == []                    # nothing dropped (the Lighthouse overlay)


def test_dropped_declared_modules_ignores_go_and_existing_files(tmp_path):
    from eip_bench.workspace.scored_tree import dropped_declared_modules
    go = _rust_patch(tmp_path / "go", {"a.go": "package a\n"}, {"a.go": "package a\n// x\n", "a_test.go": "package a\n"})
    assert dropped_declared_modules(go, ("*_test.go",)) == []
    base = {"src/lib.rs": "#[cfg(test)]\nmod tests;\n", "src/tests.rs": "#[test]\nfn t() {}\n"}
    rs = _rust_patch(tmp_path / "rs", base, {"src/tests.rs": "#[test]\nfn t() { assert!(false) }\n"})
    assert dropped_declared_modules(rs, LH_PROTECTED) == []            # a changed existing test file: its base stays
