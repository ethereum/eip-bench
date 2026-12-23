"""The agent's change in a workspace repo as a patch against the task base (the repo's ROOT commit).

An agent may `git commit` its work. A diff of the index against HEAD is then EMPTY although the tree holds the full
change (the gate would score an empty patch, and cache keys would collide across candidates). The patch is therefore always
`root commit -> working tree`, built in a private index / object directory so the workspace (read-only run
dirs included) is never modified.
"""
from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..errors import CandidateError

MAX_PATCH_BYTES = 8 * 1024 * 1024

# Protected paths dropped from candidate patches so agents cannot tamper with test harnesses or fixture runners.
DEFAULT_PROTECTED = ("*_test.go", "*/testdata/*", "cmd/evm/*", "tests/*")
PRYSM_PROTECTED = ("*_test.go", "*/testdata/*", "testdata/*", "testing/spectest/*", "testing/endtoend/*",
                   "testing/util/*", "tools/cl-vectors/*", "cl-vectors/*", "bazel-*", "WORKSPACE", ".bazelrc")

CACHE_DIRS = (".gocache", ".cache", ".gopath", "gocache", ".gomodcache",           # geth-era
              ".bazel-cache", ".bazel", "bazel-bin", "bazel-out", "bazel-testlogs", "bazel-prysm", "bazel-genfiles",
              ".go-build", "go-build", "pkg/mod", ".gotmp", "tmp-gocache")

# Host `git` runs on the UNTRUSTED agent repo (make_patch at attempt finish, and the committed-work recompute in
# effective_patch). Repo-local or inherited config must never run a command on the host after the agent's container
# is gone. These flags disable hooks, the fsmonitor daemon, the global attributes file and the `ext::` transport;
# the env drops the system and global git config so none of their commands run either. make_patch additionally runs
# git against a throwaway GIT_DIR (see below) so the agent's own .git/config filter/diff drivers are never loaded.
GIT_SAFE_CONFIG = ("-c", "core.fsmonitor=", "-c", "core.hooksPath=/dev/null",
                   "-c", "core.attributesFile=/dev/null", "-c", "protocol.ext.allow=never")
GIT_SAFE_ENV = {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}


def _git(work: Path, *args: str, env: dict | None = None, check: bool = True) -> str:
    env = {**(env if env is not None else os.environ), **GIT_SAFE_ENV}
    r = subprocess.run(["git", *GIT_SAFE_CONFIG, *args], cwd=work, env=env, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args[:2])} failed in {work}: {r.stderr[-300:]}")
    return r.stdout


def commit_count(work: Path) -> int:
    try:
        return int(_git(Path(work), "rev-list", "--count", "HEAD").strip() or 0)
    except (RuntimeError, ValueError, OSError):
        return 0


def is_workspace(work: Path) -> bool:
    """An agent workspace: a repo whose root commit is the 'base' commit made by make_workspace / eip_bench.runtime.attempt (any other
    git tree, e.g. the vendored go-ethereum checkout with its real history, has no meaningful 'task base')."""
    try:
        return _git(Path(work), "log", "--max-parents=0", "--format=%s", "HEAD").split("\n")[0].strip() == "base"
    except (RuntimeError, OSError):
        return False


def make_patch(work: Path, cache_dirs: tuple[str, ...] = CACHE_DIRS) -> str:
    """`git diff --stat` + `git diff` of the working tree (tracked + untracked, minus caches and binaries) against the
    root commit. No build caches, no binary files (`git apply` cannot take them without full index lines).

    The agent repo is UNTRUSTED. git runs against a throwaway bare GIT_DIR whose only objects are the agent's (as a
    read-only alternate), so the agent's .git/config filter/diff drivers are never loaded and cannot run a command on
    the host; its info/attributes also disables any `filter=` driver named by an in-tree .gitattributes. Nothing is
    written into `work` (read-only run dirs included): the index and the new blobs live in the throwaway dir."""
    work = Path(work)
    root = _git(work, "rev-list", "--max-parents=0", "HEAD").split()[0]
    gdir = _git(work, "rev-parse", "--absolute-git-dir").strip()
    tmp = Path(tempfile.mkdtemp(prefix="patch-"))
    try:
        scratch = tmp / "gitdir"
        subprocess.run(["git", "init", "-q", "--bare", str(scratch)], check=True, capture_output=True,
                       env={**os.environ, **GIT_SAFE_ENV})
        (scratch / "objects" / "info").mkdir(parents=True, exist_ok=True)
        (scratch / "objects" / "info" / "alternates").write_text(str(Path(gdir) / "objects") + "\n")
        (scratch / "info").mkdir(parents=True, exist_ok=True)
        (scratch / "info" / "attributes").write_text("* -filter\n")   # defuse an in-tree `.gitattributes` clean filter
        env = {**os.environ, "GIT_DIR": str(scratch), "GIT_WORK_TREE": str(work), "GIT_INDEX_FILE": str(tmp / "index")}
        _git(work, "read-tree", root, env=env)
        _git(work, "add", "-A", env=env)
        _git(work, "rm", "-r", "-q", "--cached", "--ignore-unmatch", "--", *cache_dirs, env=env)
        num = _git(work, "diff", "--cached", "--no-renames", "--numstat", "-z", root, env=env)
        binary = [e.split("\t", 2)[2] for e in num.split("\0") if e.startswith("-\t-\t")]
        if binary:
            _git(work, "rm", "-q", "--cached", "--", *binary, env=env)
        # --no-renames: a rename of a protected file (e.g. `git mv core/a_test.go core/a_test.go.off` to delete a
        # failing test) must appear as delete + add so the gate drops the delete by its real path, not slip past the
        # protected filter as a rename to an unprotected name (issue #15 item 7).
        return (_git(work, "diff", "--cached", "--no-renames", "--stat", root, env=env)
                + _git(work, "diff", "--cached", "--no-renames", root, env=env))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _cache_dirs(checkout: str) -> tuple[str, ...]:
    """The build caches left out of `checkout`'s diff: its client adapter's (CACHE_DIRS for geth and Prysm)."""
    try:
        from ..clients import by_checkout
        return by_checkout(checkout).adapter.cache_dirs
    except ValueError:      # not a registered checkout
        return CACHE_DIRS


def effective_patch(run: Path, repo: str = "geth", stored: tuple[str, ...] | None = None) -> bytes:
    """The patch to score for `run/<repo>`: the stored diff file (final.<repo>.diff), unless
    the workspace has commits beyond the base (the agent committed), in which case it is recomputed from the tree.
    Never writes into `run`."""
    run = Path(run)
    stored = stored or (f"final.{repo}.diff",)
    tree = run / repo
    if (tree / ".git").exists() and is_workspace(tree) and commit_count(tree) > 1:
        return make_patch(tree, _cache_dirs(repo)).encode()
    for name in stored:
        if (run / name).is_file():
            return (run / name).read_bytes()
    return b""


# ------------------------------------------------------------------ protected-path filtering & patch validation

def protected_for(allow: tuple[str, ...] | list[str] = (), base: tuple[str, ...] = DEFAULT_PROTECTED) -> tuple[str, ...]:
    """`base` protected globs with exact-path exceptions (task.yaml `gate_allow`): non-test fixture-parsing files a
    task legitimately needs (e.g. a new tx type's JSON fields in tests/gen_sttransaction.go). An allowed path is
    carried over even though it sits under a protected glob; everything else stays protected."""
    allow = tuple(allow)
    if not allow:
        return base
    return tuple(f"__allow__:{a}" for a in allow) + base


def prysm_protected_for(allow: tuple[str, ...] | list[str] = ()) -> tuple[str, ...]:
    """PRYSM_PROTECTED with exact-path exceptions (task.yaml `prysm_gate_allow`)."""
    return protected_for(allow, PRYSM_PROTECTED)


def _unquote_git_path(raw: bytes) -> str:
    """Decode a git diff path token (plain or C-quoted `\"a/...\"`) and strip its leading `a/` or `b/` prefix."""
    raw = raw.strip()
    if len(raw) >= 2 and raw.startswith(b'"') and raw.endswith(b'"'):
        raw = raw[1:-1]
        buf = bytearray()
        i = 0
        esc = {ord("a"): 7, ord("b"): 8, ord("t"): 9, ord("n"): 10, ord("v"): 11, ord("f"): 12,
               ord("r"): 13, ord('"'): 34, ord("\\"): 92}
        while i < len(raw):
            if raw[i] == 0x5C and i + 1 < len(raw):
                nxt = raw[i + 1]
                if 0x30 <= nxt <= 0x37 and i + 3 < len(raw) and all(0x30 <= b <= 0x37 for b in raw[i + 1 : i + 4]):
                    buf.append(int(raw[i + 1 : i + 4], 8) & 0xFF)
                    i += 4
                    continue
                if nxt in esc:
                    buf.append(esc[nxt])
                    i += 2
                    continue
            buf.append(raw[i])
            i += 1
        raw = bytes(buf)
    s = raw.decode("utf-8", errors="replace")
    return s[2:] if s.startswith(("a/", "b/")) else s


_GIT_DIFF_QUOTED = re.compile(rb'^diff --git ("(?:[^"\\]|\\.)*"|\S+) ("(?:[^"\\]|\\.)*"|\S+)\s*$', re.M)
_GIT_DIFF_PLAIN = re.compile(rb"^diff --git a/(.*?) b/(.*)$", re.M)
_UNIFIED_HDR = re.compile(rb'^(?:---|\+\+\+) ("(?:[^"\\]|\\.)*"|[^\t\r\n]+)', re.M)


def patch_paths(patch: bytes) -> list[str]:
    """Every path a patch touches: BOTH the old (a/) and new (b/) side of each `diff --git` header (including
    git C-quoted paths for UTF-8/spaces), plus `---`/`+++` headers for non-git unified diffs (excluding `/dev/null`).
    A rename of a protected file to an unprotected name is still caught by its old path (issue #15 item 7)."""
    out: list[str] = []

    def add(p: str) -> None:
        if p and p != "/dev/null" and p not in out:
            out.append(p)

    for line in patch.splitlines():
        if line.startswith(b"diff --git "):
            m = _GIT_DIFF_QUOTED.match(line)
            if m:
                add(_unquote_git_path(m.group(1)))
                add(_unquote_git_path(m.group(2)))
            elif m2 := _GIT_DIFF_PLAIN.match(line):
                add(m2.group(1).decode("utf-8", errors="replace"))
                add(m2.group(2).decode("utf-8", errors="replace"))
    if not out:
        for m in _UNIFIED_HDR.finditer(patch):
            add(_unquote_git_path(m.group(1)))
    return out


def is_protected(path: str, protected: tuple[str, ...]) -> bool:
    if f"__allow__:{path}" in protected:
        return False
    return any(fnmatch.fnmatchcase(path, pat) for pat in protected)


_is_protected = is_protected


def git_apply_filters(protected: tuple[str, ...] = DEFAULT_PROTECTED) -> list[str]:
    """`git apply` --include/--exclude arguments (unquoted) that drop the protected paths of a patch, keeping the
    `__allow__:` exact-path exceptions."""
    allowed = {p.split(":", 1)[1] for p in protected if p.startswith("__allow__:")}
    return ([f"--include={p}" for p in sorted(allowed)] +
            [f"--exclude={p}" for p in protected if not p.startswith("__allow__:")] +
            # git apply ignores paths matching no pattern once any --include is given: re-include the rest
            (["--include=*"] if allowed else []))


def validate_patch(patch: bytes) -> list[str]:
    """Validate patch paths and size; return touched paths or raise CandidateError."""
    paths = patch_paths(patch)
    bad = [p for p in paths if p.startswith("/") or ".." in p.split("/") or p == ".git" or p.startswith(".git/")]
    if bad:
        raise CandidateError(f"patch touches forbidden paths: {bad[:5]}")
    if len(patch) > MAX_PATCH_BYTES:
        raise CandidateError(f"patch too large ({len(patch)} bytes)")
    return paths
