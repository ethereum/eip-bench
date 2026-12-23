"""A candidate's tree exactly as it is scored: the task base + the agent's (effective) patch minus protected paths.

Scoring drops every change to protected paths (geth: cmd/evm, tests/, *_test.go, testdata/, Prysm: test files,
testing/spectest, testing/util, ..., minus the task's `gate_allow` / `prysm_gate_allow`) so that an agent cannot change
how hidden tests are executed and judged. Every scorer that runs candidate code against hidden tests (direct, resource,
attacks on geth, the CL spec vectors on Prysm) therefore uses this tree, never the raw agent tree:

  base   the task's pinned base tree (Base, never the root commit of the agent's workspace)
  patch  patch.effective_patch(run, repo) (stored final diff, or recomputed when the agent committed), applied with
         `git apply` filters that leave the protected paths out (patch.git_apply_filters).

The host evm of the gated geth tree (direct, attacks) is built with the pinned host Go and cached under
`$EIPBENCH_WORK/direct/evm-cache/<key>/evm`; key = sha256(base id, protected set, effective patch). Nothing is ever
written into the run dir.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from ..config import WORK
from ..errors import CandidateError, HarnessError
from .evm_output import fixture_names, parse_report
from .patch import (
    GIT_SAFE_CONFIG,
    GIT_SAFE_ENV,
    _is_protected,
    effective_patch,
    git_apply_filters,
    patch_paths,
    validate_patch,
)

# A candidate evm that allocates without bound (2026-12-09: a Reth Large attempt's runner reached 113 GiB on a hidden
# state test and hung a 125 GB Linux scoring host) is OOM-killed in its own container and fails that test, as it
# does when a Docker VM runs out of memory; legitimate state tests use far under 1 GB.
DIRECT_MEMORY = os.environ.get("EIPBENCH_DIRECT_MEMORY", "16g")


EVM_CACHE = WORK / "direct" / "evm-cache"
TREES = WORK / "tmp" / "scored-trees"
KINDS = ("state", "block")
FIXTURE_TIMEOUT = 600


class ScoredTreeError(HarnessError):
    """The scored tree could not be rebuilt for a reason outside the candidate (the base export, a base that is not the
    one pinned at attempt start, the container that runs the evm): a harness failure. A patch that does not apply
    raises CandidateError instead, and a tree that does not compile CandidateBuildError."""


def task_protected(task: str, repo: str = "geth") -> tuple[str, ...]:
    """The protected globs of one checkout of `task`, whose changes scoring drops (its client adapter's `protected`:
    geth's and Prysm's defaults with the task.yaml `gate_allow` / `prysm_gate_allow` exceptions)."""
    from ..clients import by_checkout
    return by_checkout(repo).adapter.protected(task, repo)


def protected_touches(patch: bytes, protected: tuple[str, ...]) -> list[str]:
    """Paths of a patch that scoring drops (sorted)."""
    return sorted({p for p in patch_paths(patch) if _is_protected(p, protected)})


# A Rust module file is only compiled through a `mod name;` declaration in its parent file. When a patch adds a test
# module file that scoring drops (Lighthouse's *_tests.rs, tests.rs) and declares it from a kept file WITHOUT
# #[cfg(test)], dropping the file alone breaks every build (E0583 "file not found for module": medium/claude-opus-5-5
# mev-smoothing, small/glm-5.3-flash-uncensored compounding-balance-increment, 2026-12). The scored tree gets an empty
# module file at that path instead: the agent's tests are still not scored, and its kept code builds as written.
_MOD_DECL = re.compile(rb"^\+\s*(?:pub(?:\([^)\n]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")
DROPPED_MODULE_STUB = ("//! Emptied by eip-bench scoring: this test module file is a protected path, so the candidate's "
                       "version is not scored.\n")


def _module_targets(decl_file: str, name: str) -> tuple[str, str]:
    """The two files Rust loads for `mod name;` declared in `decl_file` (no #[path]): <dir>/name.rs or <dir>/name/mod.rs,
    where <dir> is the declaring file's directory for mod.rs / lib.rs / main.rs, else its directory + its stem."""
    d, base = os.path.split(decl_file)
    root = d if base in ("mod.rs", "lib.rs", "main.rs") else os.path.join(d, base[:-len(".rs")])
    return os.path.join(root, f"{name}.rs"), os.path.join(root, name, "mod.rs")


def dropped_declared_modules(patch: bytes, protected: tuple[str, ...]) -> list[str]:
    """New .rs files of `patch` that scoring drops (protected) although a kept .rs file of the patch declares them with an
    added `mod name;` line (sorted). They become empty modules in the scored tree (apply_gated)."""
    new, decls, cur, in_hunk = set(), [], None, False
    for raw in patch.splitlines():
        if raw.startswith(b"diff --git "):
            ps = patch_paths(raw)
            cur, in_hunk = (ps[-1] if ps else None), False
        elif raw.startswith(b"@@"):
            in_hunk = True
        elif not in_hunk and cur and (raw.startswith(b"new file mode") or raw == b"--- /dev/null"):
            new.add(cur)
        elif in_hunk and cur and cur.endswith(".rs") and not _is_protected(cur, protected):
            m = _MOD_DECL.match(raw)
            if m:
                decls.append((cur, m.group(1).decode()))
    dropped = {p for p in new if p.endswith(".rs") and _is_protected(p, protected)}
    return sorted({t for f, name in decls for t in _module_targets(f, name) if t in dropped})


def recorded_base_path(run: Path) -> Path:
    """Where attempt.py pins the task's base-tree ids at attempt start, OUTSIDE the agent-writable run dir."""
    return WORK / "private" / "base" / f"{Path(run).name}.json"


class Base:
    """Where a run's base tree of one client comes from, and a stable identity for cache keys.

    The base is ALWAYS the task's pinned `base_tree` (eip_bench.workspace.base_trees), for geth and Prysm alike — never the
    agent workspace's root commit. An agent can `git commit --amend` its implementation into that root commit (the
    stored diff then goes empty), so exporting the root commit would score the agent's edited tree as the "base"
    (issue #15 item 1). The stored diff is still the diff against that root commit, but the tree it is applied to is
    the pinned base: for an honest candidate the two trees are identical, and a tampered root is simply ignored."""

    def __init__(self, run: Path, task: str, repo: str):
        from ..clients import ClientNotSupported, base_tree
        try:
            self.src = base_tree(task, repo)   # geth / prysm: the task.yaml base (eip_bench.workspace.base_trees.base_tree)
        except ClientNotSupported:
            raise
        except Exception as e:  # noqa: BLE001  unknown base commit: the harness setup, not the candidate
            raise ScoredTreeError(f"no {repo} base tree for {task}: {e}") from e
        exported = (self.src / ".exported").read_text().strip()
        pinned = recorded_base_path(run)
        if pinned.is_file():   # pinned at attempt start, outside the run dir: refuse a base that drifted
            want = json.loads(pinned.read_text()).get(repo)
            if want is not None and want != exported:
                raise ScoredTreeError(f"{repo} base tree {exported!r} does not match the id pinned at attempt start "
                                      f"{want!r} for {Path(run).name}")
        self.ident = f"commit:{exported}"

    def export(self, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["rsync", "-a", "--exclude", ".git", "--exclude", "/build/bin", "--exclude", "/.exported",
                            f"{self.src}/", f"{dest}/"], capture_output=True, text=True)
        if r.returncode:
            raise ScoredTreeError(f"copy of the base tree {self.src} failed: {r.stderr[-300:]}")


class ScoredTree:
    """Lazily materialised gated tree of one client of one run (use as a context manager, or call cleanup())."""

    def __init__(self, run: Path, task: str, repo: str = "geth"):
        self.run, self.task, self.repo = Path(run), task, repo
        self.protected = task_protected(task, repo)
        self.patch = effective_patch(self.run, repo)
        self.dropped = protected_touches(self.patch, self.protected)
        self.base = Base(self.run, task, repo)
        h = hashlib.sha256()
        for part in (self.base.ident.encode(), "\0".join(self.protected).encode(), self.patch):
            h.update(hashlib.sha256(part).digest())
        # trees that get empty module files (apply_gated) differ from what an older harness built for the same patch, so
        # their caches (Reth's binary per key) must not be shared; every other key is unchanged
        self.stubbed = dropped_declared_modules(self.patch, self.protected)
        if self.stubbed:
            h.update(b"\0stubbed-modules-v1\0" + "\0".join(self.stubbed).encode())
        self.key = ("gated-" if repo == "geth" else f"gated-{repo}-") + h.hexdigest()[:24]
        self._path: Path | None = None

    @property
    def path(self) -> Path:
        if self._path is None:
            TREES.mkdir(parents=True, exist_ok=True)
            dest = TREES / f"{self.key}-{uuid.uuid4().hex[:8]}"
            try:
                from ..clients import by_checkout
                try:
                    by_checkout(self.repo).adapter.check_patch(self.patch, self.protected)
                except ValueError:
                    pass
                self.base.export(dest)
                apply_gated(dest, self.patch, self.protected)
            except BaseException:
                shutil.rmtree(dest, ignore_errors=True)
                raise
            self._path = dest
        return self._path

    def linux_evm(self, timeout: float = 1800) -> Path:
        """Linux evm of the gated geth tree, built in the pinned geth image with no network and cached by key
        (eip_bench.scorers.resource.build_evm). Used by direct and attacks, which then RUN it in a `--network none`
        container (never on the host): the candidate's own binary must not see the host, other tasks' hidden data or
        the salts (issue #15 item 5)."""
        from ..scorers.resource import build_evm
        try:
            return build_evm(self, timeout=timeout)
        except (CandidateError, HarnessError):
            raise
        except Exception as e:  # noqa: BLE001
            raise ScoredTreeError(f"gated evm build failed: {e}"[:1500]) from e

    def host_evm(self, timeout: float = 1800) -> Path:
        """Host evm of the gated geth tree (pinned Go), cached by key. NOT used for scoring (that is `linux_evm` in a
        container); kept for offline unit tests that build a toy evm on the host."""
        from ..devnet.image_build import CandidateBuildError
        out = EVM_CACHE / self.key
        evm = out / "evm"
        if evm.is_file():
            return evm
        out.mkdir(parents=True, exist_ok=True)
        with open(out / ".lock", "w") as lk:
            from ..runtime.lifecycle import flock_wait
            try:   # the holder builds for at most `timeout`
                flock_wait(lk, timeout + 600, f"the evm build lock of {self.key}")
            except TimeoutError as e:
                raise ScoredTreeError(str(e)) from None
            if evm.is_file():
                return evm
            from ..runtime.preflight import pin_go
            pin_go()
            try:
                r = subprocess.run(["go", "build", "-buildvcs=false", "-o", str(out / "evm.tmp"), "./cmd/evm"],
                                   cwd=self.path, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired as e:
                raise ScoredTreeError("gated evm build timed out") from e
            if r.returncode:
                (out / "build.log").write_text(r.stdout + r.stderr)
                raise CandidateBuildError(f"gated evm build failed: {(r.stdout + r.stderr)[-1500:]}")
            (out / "evm.tmp").rename(evm)
            (out / "src.json").write_text(json.dumps({"run": str(self.run), "base": self.base.ident, "dropped": self.dropped}))
        return evm

    def cleanup(self) -> None:
        if self._path is not None:
            shutil.rmtree(self._path, ignore_errors=True)
            self._path = None

    def __enter__(self) -> "ScoredTree":
        return self

    def __exit__(self, *exc) -> None:
        self.cleanup()


def apply_gated(dest: Path, patch: bytes, protected: tuple[str, ...]) -> None:
    """Apply `patch` to the tree `dest` with protected paths dropped. `dest` gets its own git repo first so that
    `git apply` resolves paths against it, never against an enclosing repository. Invalid/unapplicable candidate
    patches raise CandidateError (scores 0, not a harness error)."""
    validate_patch(patch)
    if not patch.strip():
        return
    # `dest` is a harness-owned export, but harden these host `git` calls like all others (issue #15 item 3): no
    # hooks, fsmonitor, global attributes or ext transport, and no system/global config.
    env = {**os.environ, **GIT_SAFE_ENV}
    subprocess.run(["git", *GIT_SAFE_CONFIG, "init", "-q", str(dest)], check=True, capture_output=True, env=env)
    with tempfile.NamedTemporaryFile(suffix=".patch", delete=False) as f:
        f.write(patch)
    try:
        r = subprocess.run(["git", *GIT_SAFE_CONFIG, "apply", "--whitespace=nowarn", *git_apply_filters(protected), f.name],
                           cwd=dest, capture_output=True, text=True, env=env)
    finally:
        os.unlink(f.name)
    if r.returncode:
        raise CandidateError(f"gated patch does not apply to the base: {r.stderr[-500:]}")
    for rel in dropped_declared_modules(patch, protected):
        f = dest / rel
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(DROPPED_MODULE_STUB)
            print(f"[gated] {rel}: protected test module the patch declares from a kept file; scored as an empty module",
                  file=sys.stderr, flush=True)


# ---------------------------------------------------------------- hidden fixtures

def _evm_stdout(evm: Path, subcmd: str, f: Path, timeout: float, image: str | None, args: tuple[str, ...] = ()) -> str:
    """Stdout of `evm <subcmd> [args] <f>` (`args`: options a client's runner takes before the file, none by default).
    image=None: run on the host (offline unit tests). Otherwise run the (Linux) evm in a throwaway `--network none`
    container with only the evm and this one fixture file mounted read-only, so the candidate binary never sees the
    host or other tasks' hidden data (issue #15 item 5). The file is the complete
    fixture (workspace.fixtures.complete_fixture: an account field a generator left out is written out as its default).
    Raises TimeoutExpired on a timeout and ScoredTreeError on a docker infrastructure failure."""
    from .fixtures import complete_fixture
    with complete_fixture(Path(f)) as fx:
        return _evm_stdout_of(evm, subcmd, Path(f), fx, timeout, image, args)


def _evm_stdout_of(evm: Path, subcmd: str, f: Path, fx: Path, timeout: float, image: str | None,
                   args: tuple[str, ...] = ()) -> str:
    """_evm_stdout on the file `fx` (fixture `f`, or its completed copy); `f` names it in the log lines."""
    if image is None:
        return subprocess.run([str(evm), subcmd, *args, str(fx)], capture_output=True, text=True,
                              timeout=timeout).stdout
    from ..runtime.lifecycle import docker_labels
    name = f"eipbench-direct-{uuid.uuid4().hex[:10]}"
    cmd = ["docker", "run", "--rm", "--name", name, "--init", "--network", "none",
           "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "256",
           "--memory", DIRECT_MEMORY, "--memory-swap", DIRECT_MEMORY,
           *docker_labels(),
           "-v", f"{Path(evm).resolve()}:/cand/evm:ro", "-v", f"{Path(fx).resolve()}:/fx/f.json:ro",
           "--entrypoint", "/cand/evm", image, subcmd, *args, "/fx/f.json"]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"[direct] {Path(f).name}: docker run timed out after {timeout:.0f}s", file=sys.stderr, flush=True)
        try:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)
        except subprocess.TimeoutExpired:
            pass
        raise
    if '"pass"' not in r.stdout:   # no report at all: say why in the component log
        print(f"[direct] {Path(f).name}: no report (rc={r.returncode}, {time.time() - t0:.1f}s): "
              f"{(r.stderr or r.stdout)[-400:]!r}", file=sys.stderr, flush=True)
    # 125/126/127 = docker daemon / entrypoint failure (never the candidate evm, which emits its JSON report): infra
    if r.returncode in (125, 126, 127) and '"pass"' not in r.stdout:
        raise ScoredTreeError(f"direct: docker run failed (rc={r.returncode}): {(r.stderr or r.stdout)[-800:]}")
    return r.stdout


# A fixture runner must see, in its container, exactly the binary the host has before the first fixture runs:
# - a container start can stall for minutes right after the previous component removed its big scoring containers (the
#   daemon deletes their writable layers; seen on the Mac's Colima VM after a Prysm gate). Before the gate published the
#   evm, direct's own evm build container absorbed that stall (1800 s limit); a fixture run would count it as the
#   candidate's failure (FIXTURE_TIMEOUT);
# - a file put in place on the host a moment ago (the gate's publish) must be complete inside the VM's bind mount.
# So the runners first start a container of their image with the runner mounted where it will be and compare what it
# sees (file sizes, and the sha256 of a single binary) with the host: harness only, the candidate binary is not run.
READY_TIMEOUT = 1800
READY_TRIES = 10


def _manifest(binary: Path) -> str:
    """'<size> <path>' lines (LC_ALL=C order) of the files of `binary` (a file: '<size> .' and its sha256)."""
    b = Path(binary)
    if b.is_file():
        return f"{b.stat().st_size} . {hashlib.sha256(b.read_bytes()).hexdigest()}"
    return "\n".join(sorted(f"{p.stat().st_size} {p.relative_to(b).as_posix()}" for p in b.rglob("*")
                            if p.is_file() and not p.is_symlink()))


def wait_container_ready(image: str, binary: Path, mount: str, timeout: float = READY_TIMEOUT,
                         tries: int = READY_TRIES) -> float:
    """Seconds until a `--network none` container of `image`, with `binary` (a file or directory) mounted read-only at
    `mount`, saw the same files as the host (`_manifest`). ScoredTreeError when no container starts within `timeout` or
    the mount still differs after `tries` containers: the docker daemon or the file sharing, never the candidate."""
    from ..runtime.lifecycle import docker_labels
    want = _manifest(binary)
    script = (f"if [ -f {mount} ]; then echo \"$(stat -c %s {mount}) . $(sha256sum < {mount} | cut -d' ' -f1)\"; "
              f"else cd {mount} && find . -type f -printf '%s %P\\n' | LC_ALL=C sort; fi")
    t0, seen = time.time(), ""
    for i in range(tries):
        name = f"eipbench-ready-{uuid.uuid4().hex[:10]}"
        cmd = ["docker", "run", "--rm", "--name", name, *docker_labels(), "--init", "--network", "none",
               "-v", f"{Path(binary).resolve()}:{mount}:ro", "--entrypoint", "sh", image, "-c", script]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            raise ScoredTreeError(f"no container of {image} started within {timeout:.0f}s (docker daemon)") from None
        if r.returncode in (125, 126, 127):
            raise ScoredTreeError(f"readiness container of {image} failed (rc={r.returncode}): {(r.stderr or r.stdout)[-500:]}")
        seen = r.stdout.strip()
        if r.returncode == 0 and seen == want:
            if i:
                print(f"[direct] {Path(binary).name}: the container saw the host's files after {i + 1} tries",
                      file=sys.stderr, flush=True)
            return time.time() - t0
        time.sleep(3)
    raise ScoredTreeError(f"{binary} differs inside a container of {image} after {tries} tries "
                          f"(host {want[:200]!r}, container {seen[:200]!r})")


def run_file(evm: Path, kind: str, f: Path, timeout: float = FIXTURE_TIMEOUT, image: str | None = None,
             args: tuple[str, ...] = ()) -> list[tuple[str, bool]]:
    """One fixture file at a time, so a candidate crash (panic) fails only that file's fixtures. The result covers
    EVERY fixture named in the file (the denominator, issue #15 item 5): a fixture the evm omits, a timeout or a crash
    is a failure, and repeated results for one name are ANDed. The denominator is the file, never the evm's output.
    `args`: runner options before the file (_evm_stdout)."""
    expected = sorted(fixture_names(f))
    subcmd = "statetest" if kind == "state" else "blocktest"
    try:
        out = _evm_stdout(evm, subcmd, f, timeout, image, args)
    except subprocess.TimeoutExpired:
        return [(name, False) for name in expected]
    try:   # evm may print diagnostics before its report (an accepted invalid block): take the report, not stdout
        report = parse_report(out, set(expected))
    except Exception:  # noqa: BLE001  no valid report (crash, panic, padded/duplicate names): the whole file fails
        return [(name, False) for name in expected]
    verdict: dict[str, bool] = {}
    for x in report:
        verdict[x["name"]] = verdict.get(x["name"], True) and bool(x["pass"])
    return [(name, verdict.get(name, False)) for name in expected]   # a fixture with no result => failed


def run_hidden(evm: Path, hidden: Path, image: str | None = None, block_args: tuple[str, ...] = ()) -> dict:
    """{hidden_pass, hidden_total, by_kind, failed} of `evm` on hidden/{state,block}/*.json (`block_args`: runner
    options of the blockchain tests, clients.reth.bal_item_limit_args; none by default)."""
    out = [(k, f.stem.split(".")[0], name, ok) for k in KINDS for f in sorted((Path(hidden) / k).glob("*.json"))
           for name, ok in run_file(evm, k, f, image=image, args=block_args if k == "block" else ())]
    ok = sum(o for *_, o in out)
    return {"hidden_pass": ok, "hidden_total": len(out),
            "by_kind": {k: [sum(o for kk, *_, o in out if kk == k), sum(1 for kk, *_ in out if kk == k)] for k in KINDS},
            "failed": sorted({g for _, g, _, o in out if not o})}


def _tree_bytes(d: Path) -> dict[str, bytes]:
    return {f"{k}/{f.name}": f.read_bytes() for k in KINDS for f in sorted((d / k).glob("*.json"))}


def _n_fixtures(d: Path) -> int:
    """Fixtures in a hidden dir the way run_hidden counts them (every name of every file)."""
    return sum(len(fixture_names(f)) for k in KINDS for f in (d / k).glob("*.json"))


def _any_fixture(d: Path) -> bool:
    return any(f for k in KINDS for f in (d / k).glob("*.json"))


class hidden_fixtures:
    """The hidden fixtures a run is scored on (context manager -> directory with state/ and block/).

    run/hidden is the copy installed when the agent finished: the task's EL groups the agent did not see. When the
    task's hidden fixtures changed afterwards (hardening: new groups, regenerated groups), a later rescore of that run
    must be judged on the CURRENT set, the one tests.json pins: a stale copy can never match the pin, so the row would
    stay an infra error at every rescore. The current set is rebuilt the way the attempt split it (every group of the
    task's fixtures except the ones in run/fixtures-visible, the groups the agent saw) into a temporary directory; nothing
    is written into the run dir. run/hidden is used as is when it already equals the current set, when this host has
    no fixtures for the task, or when the copy matches the task's pinned direct count and the rebuilt set does not (a
    host whose fixtures are older than the task's). A run dir without run/hidden (one restored from the results backup,
    which carries no hidden data: scripts/restore_rows.py) is scored on the rebuilt set, and direct's tests.json count
    check (plugins.builtin.direct_result) catches a host whose fixtures are not the task's. Harness errors, never a
    candidate 0: a run dir without its fixtures-visible record, and one without run/hidden on a host that has no hidden
    fixtures of the task to rebuild them from. `refreshed` tells whether the rebuilt set is scored."""

    def __init__(self, run: Path, task: str):
        self.run, self.task = Path(run), task
        self.path, self.refreshed, self._tmp = self.run / "hidden", False, None

    def __enter__(self) -> "hidden_fixtures":
        hid = self.run / "hidden"
        vis = self.run / "fixtures-visible"
        if not vis.is_dir():   # every attempt records the groups the agent saw
            raise ScoredTreeError(f"no fixtures-visible record in {self.run}")
        copy = _any_fixture(hid)   # False: a run dir restored from the results backup (or a copy that never arrived)
        from ..config import fixtures_dir, hidden_exclude, task_layers
        from ..runtime.attempt import _install_fixtures, split_fixtures
        fx = fixtures_dir(self.task)
        if not fx.is_dir():
            if not copy:
                raise ScoredTreeError(f"no hidden fixtures in {hid}, and none of {self.task} on this host to rebuild "
                                      f"them from ({fx})")
            return self
        _, files = split_fixtures(self.task, fx, "1", 0, "x", task_layers(self.task))
        seen = {p.stem.split(".")[0] for p in vis.rglob("*.json")}
        sides = {g: "visible" if g in seen else "hidden" for g in files}
        if not any(s == "hidden" for s in sides.values()):
            if not copy:
                raise ScoredTreeError(f"no hidden fixtures in {hid}, and no hidden group of {self.task} in {fx}")
            return self
        TREES.parent.mkdir(parents=True, exist_ok=True)
        self._tmp = Path(tempfile.mkdtemp(prefix="hidden-", dir=TREES.parent))
        _install_fixtures(sides, files, self._tmp / "vis", self._tmp / "hid", hidden_exclude(self.task))
        new = self._tmp / "hid"
        if not copy:
            if not _any_fixture(new):   # __exit__ never runs when __enter__ raises
                shutil.rmtree(self._tmp, ignore_errors=True)
                raise ScoredTreeError(f"no hidden fixtures in {hid}, and none of {self.task} in {fx} is left after "
                                      f"its hidden_exclude")
            self.path, self.refreshed = new, True
            return self
        if _tree_bytes(new) == _tree_bytes(hid):
            return self
        from ..config import task_tests
        try:
            pin = task_tests(self.task).get("direct")
        except Exception:  # noqa: BLE001  a task without tests.json: no pin to prefer
            pin = None
        if pin is not None and _n_fixtures(hid) == pin and _n_fixtures(new) != pin:
            return self
        self.path, self.refreshed = new, True
        return self

    def __exit__(self, *exc) -> None:
        if self._tmp is not None:
            shutil.rmtree(self._tmp, ignore_errors=True)


def score_direct(st: ScoredTree, image: str | None = None) -> dict:
    """Direct component of a run from its gated tree: the run's hidden fixtures (hidden_fixtures) with the gated evm,
    built in and run in a `--network none` container (issue #15 items 5, 13). `image` overrides the geth image (tests)."""
    from ..config import GETH_IMAGE
    with hidden_fixtures(st.run, st.task) as hf:
        evm, image = st.linux_evm(), image or GETH_IMAGE
        if image is not None:     # None: host evm (offline unit tests), no container
            wait_container_ready(image, evm, "/cand/evm")
        return {**run_hidden(evm, hf.path, image=image), "key": st.key, "dropped": st.dropped,
                **({"hidden_refreshed": True} if hf.refreshed else {})}
