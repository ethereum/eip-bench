"""Shared offline test fakes, git helpers, and fixtures for the eip-bench test suite."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from eip_bench.devnet import config as pair_config
from eip_bench.scorers.container import Result


@pytest.fixture(autouse=True)
def _no_host_claude_token_pool(tmp_path_factory, monkeypatch):
    """The agent hosts keep a real Claude setup-token pool in ~/.config/eip-bench/claude-tokens (PR #252, filled by
    the coordinator's token-pool.py): an AgentContainer would take its token from there instead of the test's own token
    file. Every test sees an empty pool unless it passes its own (`pool=`)."""
    from eip_bench.runtime import agent_sandbox
    monkeypatch.setattr(agent_sandbox, "TOKEN_POOL", tmp_path_factory.mktemp("no-claude-token-pool"))


@pytest.fixture(autouse=True)
def _no_host_proxy_dir(tmp_path_factory, monkeypatch):
    """The per-harness proxies' lists (agent_sandbox.PROXY_DIR, ~/.cache/eipbench-agent-proxy): a test that starts a
    (fake) proxy writes them to a tmp dir, never to the host's, which the running proxies mount."""
    from eip_bench.runtime import agent_sandbox
    monkeypatch.setattr(agent_sandbox, "PROXY_DIR", tmp_path_factory.mktemp("proxy-lists"))


@pytest.fixture(autouse=True)
def _no_docker_capacity(request, monkeypatch):
    """The agent preflight compares the agents' container limits with the Docker VM (`docker info`): an offline test
    never asks the host's Docker daemon, and a test of it fakes agent_sandbox.docker_capacity itself. Nor does a test
    see the host's agent limit overrides (EIPBENCH_AGENT_CPUS / _MEMORY): a test of them sets its own."""
    from eip_bench.runtime import agent_sandbox
    monkeypatch.delenv(agent_sandbox.CPUS_ENV, raising=False)
    monkeypatch.delenv(agent_sandbox.MEMORY_ENV, raising=False)
    if request.node.get_closest_marker("docker") is None:
        monkeypatch.setattr(agent_sandbox, "docker_capacity", lambda: None)


@pytest.fixture(autouse=True)
def _no_docker_image_inspect(request, monkeypatch):
    """The provenance plugin records the id of each scoring image (`docker image inspect`): an offline test never asks
    the host's Docker daemon. A test of it fakes provenance._docker itself."""
    if request.node.get_closest_marker("docker") is None:
        from eip_bench.runtime import provenance
        monkeypatch.setattr(provenance, "_docker", lambda *a: subprocess.CompletedProcess(
            ["docker", *a], 1, "", "Error: Docker is not asked in offline tests"))


@pytest.fixture(autouse=True)
def _strict_mode_off(request, monkeypatch):
    """Strict mode (runtime.provenance.require_clean) is on unless EIPBENCH_REQUIRE_CLEAN turns it off, and CI checks
    out a pull request's merge commit, which no remote branch contains: the suite runs with it off, except the tests of
    strict mode itself (`@pytest.mark.strict_mode`), which set the variable as they need."""
    if request.node.get_closest_marker("strict_mode") is None:
        monkeypatch.setenv("EIPBENCH_REQUIRE_CLEAN", "0")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def make_raising(exc: Exception) -> Callable[..., Any]:
    """Return a callable that raises `exc` regardless of arguments (replaces generator-throw lambdas)."""
    def _raise(*_a, **_kw):
        raise exc
    return _raise


def git_run(*args: str, cwd: Path | str) -> str:
    """Run a git command in `cwd` (check=True) and return stripped stdout."""
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
    ).stdout.strip()


def git_init_repo(
    path: Path,
    files: dict[str, str | bytes] | None = None,
    *,
    branch: str = "main",
    message: str = "base",
) -> Path:
    """Initialize a git repo at `path`, write optional `files`, and create an initial commit."""
    path.mkdir(parents=True, exist_ok=True)
    git_run("init", "-q", "-b", branch, cwd=path)
    for rel, content in (files or {}).items():
        fp = path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            fp.write_bytes(content)
        else:
            fp.write_text(content)
    if files is not None:
        git_run("add", "-A", cwd=path)
        git_run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", message, cwd=path)
    return path


def make_fake_evm(tmp_path: Path, body: str, name: str = "fake_evm.py") -> Path:
    """Write an executable fake `evm` Python script in `tmp_path`."""
    p = tmp_path / name
    p.write_text(f"#!{sys.executable}\n{body}")
    p.chmod(0o755)
    return p


# ---------------------------------------------------------------------------
# Box / SyncBox fakes
# ---------------------------------------------------------------------------

class AsyncStubBox:
    """Configurable async `Box` stand-in for gate / scorer unit tests."""

    def __init__(
        self,
        *,
        results: list[Any] | None = None,
        sh_fn: Callable[..., Any] | None = None,
        ok: bool = True,
        out: str = "ok",
        err: str = "",
        fail_out: str = "",
    ):
        self.results = list(results) if results is not None else None
        self.sh_fn = sh_fn
        self.ok, self.out, self.err, self.fail_out = ok, out, err, fail_out
        self.cmds: list[str] = []
        self.files: dict[str, Any] = {}
        self.tars: list[tuple] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def put_file(self, path: str, data: Any, mode: int = 0o644) -> None:
        self.files[path] = data

    async def put_tar(self, *args) -> None:
        self.tars.append(args)

    async def sh(self, cmd: str, timeout: float = 600, stdin: Any = None):
        self.cmds.append(cmd)
        if self.sh_fn is not None:
            return self.sh_fn(self, cmd, timeout)
        if self.results is not None:
            item = self.results.pop(0)
            if isinstance(item, bool):
                return Result(0 if item else 1, "" if item else self.fail_out, "", 0.1)
            return item
        return Result(0 if self.ok else 1, self.out if self.ok else (self.fail_out or self.out), self.err, 0.1)


class SyncStubBox:
    """Configurable synchronous `SyncBox` stand-in for Reth / Lighthouse / Nethermind / CL tests."""

    def __init__(
        self,
        *,
        sh_fn: Callable[..., Any] | None = None,
        rc: int = 0,
        out: str = "test result: ok. 3 passed",
        timed_out: bool = False,
        on_put_trees: Callable[[dict[str, Path]], None] | None = None,
    ):
        self.sh_fn = sh_fn
        self.rc, self.out, self.timed_out = rc, out, timed_out
        self.on_put_trees = on_put_trees
        self.cmds: list[str] = []
        self.files: dict[str, Any] = {}
        self.trees: dict[str, Path] = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def put_trees(self, ts: dict[str, Path]) -> None:
        self.trees = dict(ts)
        if self.on_put_trees is not None:
            self.on_put_trees(ts)

    def put_tree(self, src: Path, dst: str) -> None:
        self.trees[dst] = src

    def put_file(self, path: str, data: Any, mode: int = 0o644) -> None:
        self.files[path] = data

    def sh(self, cmd: str, timeout: float = 600):
        self.cmds.append(cmd)
        if self.sh_fn is not None:
            return self.sh_fn(self, cmd, timeout)
        return self.rc, self.out, self.timed_out


# ---------------------------------------------------------------------------
# ScoredTree fake
# ---------------------------------------------------------------------------

class StubScoredTree:
    """Minimal `ScoredTree` stand-in supporting context-manager use and optional tree copying."""

    def __init__(self, run: Path | str, task: str, repo: str = "geth", *, base_src: Path | None = None):
        self.run, self.task, self.key = Path(run), task, repo
        self.path = self.run / repo
        self.base = SimpleNamespace(src=base_src or self.path)
        self.patch = b""
        self.dropped: list[str] = []
        self.protected: tuple[str, ...] = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def cleanup(self) -> None:
        pass


def make_copying_scored_tree_cls(
    trees: dict[str, Path],
    gated_root: Path,
    *,
    on_init: Callable[[Any, str], None] | None = None,
):
    """Build a `ScoredTree` fake class copying each `trees[c]` into `gated_root / c`."""

    class _CopyingST(StubScoredTree):
        hook = staticmethod(on_init) if on_init is not None else None

        def __init__(self, run, task, c):
            super().__init__(run, task, c, base_src=trees[c])
            self.path = gated_root / c
            shutil.rmtree(self.path, ignore_errors=True)
            shutil.copytree(trees[c], self.path)
            if _CopyingST.hook is not None:
                _CopyingST.hook(self, c)

    return _CopyingST


# ---------------------------------------------------------------------------
# Pair Devnet fake
# ---------------------------------------------------------------------------

class StubDevnet:
    """Lightweight `Devnet` fake covering proxy log, EL blocks/RPC, head slot, and patience."""

    def __init__(
        self,
        *,
        sched: Any = None,
        blocks: list[dict] | tuple[dict, ...] = (),
        calls: list[dict] | tuple[dict, ...] = (),
        head: int = 30,
        blocks_by_hash: dict[str, dict] | None = None,
        on_proxy_rules: Callable[[StubDevnet, list[dict]], None] | None = None,
    ):
        self.sched = sched if sched is not None else pair_config.fork_schedule(0)
        self.blocks = list(blocks)
        self.calls = list(calls)
        self.head = head
        self.blocks_by_hash = dict(blocks_by_hash or {})
        self.rules: list[list[dict]] = []
        self._on_proxy_rules = on_proxy_rules

    def el_blocks(self) -> list[dict]:
        return list(self.blocks)

    def proxy_calls(self, method: str | None = None) -> list[dict]:
        return [c for c in self.calls if method is None or c["method"] == method]

    def proxy_rules(self, rules: list[dict]) -> None:
        self.rules.append(list(rules))
        if self._on_proxy_rules is not None:
            self._on_proxy_rules(self, rules)

    def el_rpc(self, method: str, *args):
        if method == "eth_getBlockByHash":
            return self.blocks_by_hash.get(args[0])
        raise AssertionError(method)

    def head_slot(self) -> int:
        return self.head

    def el_head(self) -> int:
        return self.head

    def get_payload(self, slot: int) -> dict | None:
        return next((b for b in self.blocks if b.get("slot") == slot), None)

    def wait_slot(self, slot: int, timeout: float = 300) -> int:
        return slot

    def patience(self, timeout: float):
        return SimpleNamespace(over=lambda: False)


@pytest.fixture
def git_repo(tmp_path):
    """Fixture returning a factory `(name, files=...) -> Path` that initializes a git repo under `tmp_path`."""
    def _mk(name: str = "repo", files: dict[str, str | bytes] | None = None, **kw) -> Path:
        return git_init_repo(tmp_path / name, files, **kw)
    return _mk


def pytest_addoption(parser):
    parser.addoption("--without-dataset", action="store_true", help="run the portable suite without private release data")


def pytest_configure(config):
    if config.getoption("--without-dataset"):
        from eip_bench import config as paths
        if paths.DATASET.exists():
            raise pytest.UsageError("use an empty EIPBENCH_WORK for the portable suite")

        def need_dataset():
            pytest.skip("requires the private task release", allow_module_level=True)

        paths.require_dataset = need_dataset


@pytest.fixture
def task_release():
    """For tests reading paths directly or launching a worker before the first task lookup."""
    from eip_bench import config
    config.require_dataset()
