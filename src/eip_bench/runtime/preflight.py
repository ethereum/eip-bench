"""Scoring-environment preflight, run by the eip_bench task (eip_bench.runtime.benchmark) before any agent starts.

Why: environment problems made every candidate score 0 on a component instead of being reported as infrastructure
errors. Found on the M5 move (2026-11-03): (1) the scorers bind-mount `tempfile` dirs into containers, but Colima
shares only $HOME, so a macOS TMPDIR under /var/folders arrives empty (`open /w/config.yaml: no such file`) and the
pair devnet never starts; (2) copied venvs whose interpreter symlink points to another machine's home
(spec-trees/execution-specs/.../.venv -> /Users/<other>/...), so the pair / full-node drivers cannot start at all.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from ..config import REPO as REPO
from ..config import SPECS_PY

# Host Go for agents and the host build checks: the version the m2 campaign ran with (transcripts: go1.26.10).
# go1.27 cannot build geth's dependency cockroachdb/swiss (undefined: fastrand64 / getRuntimeHasher), which made
# every EL candidate fail build_ok on M5 and left agents unable to build geth while working.
GO_PIN = "go1.26.10"


TOOLCHAIN_LINK_DIR = Path.home() / ".local" / "bin"   # on PATH in every agent shell (~/.zprofile), even after re-sourcing


def pin_go() -> None:
    """Pin the host Go toolchain for this process and its children (agents included), unless set explicitly, and make
    the pinned toolchain resolvable without the module cache (ensure_toolchain_on_path)."""
    os.environ.setdefault("GOTOOLCHAIN", GO_PIN)
    try:
        ensure_toolchain_on_path()
    except Exception:  # noqa: BLE001  reported by go_toolchain_ok() in the preflight
        pass


def ensure_toolchain_on_path(link_dir: Path = TOOLCHAIN_LINK_DIR, run=subprocess.run) -> Path | None:
    """Link the pinned toolchain as `go1.26.10` into a PATH directory.

    Why: with GOTOOLCHAIN=go1.26.10 the machine's newer `go` switches to the pinned one, which it looks up first as an
    executable named go1.26.10 on PATH, then in GOMODCACHE, then downloads it. Codex agents cannot write the default
    module cache inside their sandbox and set GOMODCACHE=/tmp/...; the cached toolchain is then invisible and the
    sandbox has no network, so `go` failed with `lookup proxy.golang.org: no such host` (gpt-5.6-sol c1, c2, c4, c7;
    gpt-6-luna s2, x1). m2 ran Go 1.26 natively, so no switch happened there."""
    want = os.environ.get("GOTOOLCHAIN", GO_PIN).split("+")[0]
    if not want.startswith("go1."):
        return None
    env = {**os.environ, "GOTOOLCHAIN": want}
    modcache = run(["go", "env", "GOMODCACHE"], capture_output=True, text=True, env=env, timeout=600).stdout.strip()
    if not modcache:
        return None
    goos = run(["go", "env", "GOOS"], capture_output=True, text=True, env=env, timeout=600).stdout.strip()
    goarch = run(["go", "env", "GOARCH"], capture_output=True, text=True, env=env, timeout=600).stdout.strip()
    tc = Path(modcache) / "golang.org" / f"toolchain@v0.0.1-{want}.{goos}-{goarch}" / "bin" / "go"
    if not tc.is_file():
        run(["go", "version"], capture_output=True, text=True, env=env, timeout=600)   # downloads it once (network)
    if not tc.is_file():
        return None
    link_dir.mkdir(parents=True, exist_ok=True)
    link = link_dir / want
    if not (link.is_symlink() and Path(os.readlink(link)) == tc):
        link.unlink(missing_ok=True)
        link.symlink_to(tc)
    return link


LOGIN_SHELL = "/bin/zsh" if Path("/bin/zsh").exists() else "/bin/bash"   # macOS hosts: zsh; Linux workers may have no zsh


def toolchain_without_modcache_ok(run=subprocess.run) -> str | None:
    """The pinned toolchain resolves with an empty module cache and no network (as inside the Codex sandbox)."""
    import tempfile as _t
    want = os.environ.get("GOTOOLCHAIN", GO_PIN).split("+")[0]
    with _t.TemporaryDirectory() as d:
        r = run([LOGIN_SHELL, "-lc", "go version"], capture_output=True, text=True, timeout=300,
                env={**os.environ, "GOMODCACHE": d, "GOPROXY": "off", "GOTOOLCHAIN": want})
    if f"go version {want} " not in (r.stdout + " "):
        return (f"`go version` in a login shell with an empty GOMODCACHE and GOPROXY=off gives "
                f"{(r.stdout or r.stderr).strip()[-120:]!r}: {want} must be on PATH (ensure_toolchain_on_path)")
    return None


def go_toolchain_ok(run=subprocess.run) -> str | None:
    r = run(["go", "version"], capture_output=True, text=True, timeout=600)
    want = os.environ.get("GOTOOLCHAIN", GO_PIN)
    if r.returncode != 0 or f"go version {want} " not in r.stdout + " ":
        return f"host go is {(r.stdout or r.stderr).strip()[:80]!r}, expected {want} (GOTOOLCHAIN={want})"
    return None
DEFAULT_DOCKER_SOCK = Path("/var/run/docker.sock")


def docker_host_from_context(run=subprocess.run) -> str | None:
    """Endpoint of the docker CLI's current context (e.g. unix://$HOME/.colima/default/docker.sock)."""
    try:
        r = run(["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    host = (r.stdout or "").strip()
    return host if r.returncode == 0 and host else None


def pin_docker_host(run=subprocess.run, sock: Path = DEFAULT_DOCKER_SOCK) -> str | None:
    """Export DOCKER_HOST for this process and its children when it is unset and the default socket is missing.

    Why: the docker CLI follows its context (Colima: unix://$HOME/.colima/default/docker.sock), but the Hive binary
    (go-dockerclient NewVersionedClientFromEnv) only reads DOCKER_HOST and otherwise dials /var/run/docker.sock. On a
    Colima host without that socket every Hive run died with `can't get docker version ... /var/run/docker.sock`, which
    scored every EL candidate 0 on Hive. Returns the DOCKER_HOST in effect (None: default socket)."""
    if os.environ.get("DOCKER_HOST"):
        return os.environ["DOCKER_HOST"]
    if sock.exists():
        return None
    host = docker_host_from_context(run)
    if host:
        os.environ["DOCKER_HOST"] = host
    return host


def docker_host_ok(sock: Path = DEFAULT_DOCKER_SOCK) -> str | None:
    """Non-CLI docker clients (Hive) can reach the daemon: DOCKER_HOST set, or the default socket exists."""
    if os.environ.get("DOCKER_HOST") or sock.exists():
        return None
    return (f"DOCKER_HOST is unset and {sock} does not exist: the Hive binary cannot reach Docker (every Hive score would "
            f"be 0). Export DOCKER_HOST=$(docker context inspect --format '{{{{.Endpoints.docker.Host}}}}')")


# A loaded Docker VM is slow, not blind (2026-12-04, studio2: one bind-mounted `cat` took 146 s while 8 scoring batches
# shared the Colima VM, and every batch that started then failed this check after 120 s): wait longer before giving up
PROBE_TIMEOUTS = (120, 900)
PROBE_IMAGE = "alpine"
PULL_TIMEOUT = 900   # a pull of the probe image, on a Docker VM that does not have it yet


def _said(r: subprocess.CompletedProcess) -> str:
    """The end of what a failed docker command wrote: its own error comes last."""
    return (r.stderr or r.stdout or "").strip()[-300:]


def pull_probe_image(run=subprocess.run) -> str | None:
    """Pull PROBE_IMAGE quietly when the Docker VM does not have it (None: it is there now).

    Why: a `docker run` that pulls its image first writes the pull's progress to stderr ahead of the container's own
    error, and the temp-dir check quoted the start of stderr. On a fresh Colima VM that shared no directory (2026-12-14,
    studio2) its message showed docker's image pull instead of the missing file."""
    inspect, pull = ["docker", "image", "inspect", PROBE_IMAGE], ["docker", "pull", "--quiet", PROBE_IMAGE]
    try:
        if run(inspect, capture_output=True, text=True, timeout=PROBE_TIMEOUTS[0]).returncode == 0:
            return None
    except subprocess.TimeoutExpired:
        return (f"`{' '.join(inspect)}` did not finish within {PROBE_TIMEOUTS[0]} s: the Docker VM is overloaded or "
                "stalled (not a TMPDIR problem)")
    try:
        r = run(pull, capture_output=True, text=True, timeout=PULL_TIMEOUT)
    except subprocess.TimeoutExpired:
        return (f"`{' '.join(pull)}` did not finish within {PULL_TIMEOUT} s: the registry is unreachable or slow, or the "
                "Docker VM is overloaded (not a TMPDIR problem)")
    if r.returncode != 0:
        return f"cannot pull {PROBE_IMAGE}, the image of the temp-dir probe: {_said(r)}"
    return None


def docker_sees_tempdir(run=subprocess.run) -> str | None:
    """A container sees a file in a fresh tempfile dir through a bind mount, as the scorers' containers must. The probe
    image is pulled on its own first (pull_probe_image) and the probe never pulls, so a failure quotes the probe's own
    error."""
    if err := pull_probe_image(run):
        return err
    d = Path(tempfile.mkdtemp(prefix="preflight-"))
    try:
        (d / "probe").write_text("ok")
        for i, limit in enumerate(PROBE_TIMEOUTS):
            try:
                r = run(["docker", "run", "--rm", "--pull=never", "-v", f"{d}:/w:ro", PROBE_IMAGE, "cat", "/w/probe"],
                        capture_output=True, text=True, timeout=limit)
                break
            except subprocess.TimeoutExpired:
                if i == len(PROBE_TIMEOUTS) - 1:
                    return (f"docker did not finish a bind-mounted `cat` of {d} within {sum(PROBE_TIMEOUTS)} s: the "
                            "Docker VM is overloaded or stalled (not a TMPDIR problem)")
        if r.returncode != 0 or r.stdout.strip() != "ok":
            return (f"docker cannot see the temp dir {d} (bind mounts of tempfile dirs arrive empty). Set TMPDIR to a "
                    "directory the Docker VM shares, e.g. TMPDIR=$HOME/eip-bench-work/tmp, and share the directories "
                    f"listed in sandbox/colima.yaml. The probe said: {_said(r)}")
        return None
    finally:
        (d / "probe").unlink(missing_ok=True)
        d.rmdir()


def specs_python_ok(py: Path = SPECS_PY, run=subprocess.run) -> str | None:
    if not py.exists():
        if py == SPECS_PY:
            return f"{py} missing or broken: run `python -m eip_bench specs prepare` with the private dataset"
        return f"{py} missing or a broken symlink ({py.resolve() if py.is_symlink() else 'no file'}): run `uv sync --frozen` in {py.parents[2]}"
    r = run([str(py), "-c", "import ethereum, execution_testing"], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        return f"{py} cannot import ethereum / execution_testing: {r.stderr.strip()[-200:]}"
    return None


def check(needs_specs: bool = True, agent_sandbox_harness: str | None = None, agent_model: str | None = None) -> list[str]:
    """agent_sandbox_harness: the harness whose agents will run in the Docker agent sandbox (credentials, images)."""
    pin_docker_host()
    errs = [e for e in (go_toolchain_ok(), toolchain_without_modcache_ok(), docker_sees_tempdir(), docker_host_ok(), specs_python_ok() if needs_specs else None) if e]
    if agent_sandbox_harness:   # no token / image: fail before any agent, never fall back to the host
        from .agent_sandbox import check_ready
        errs += check_ready(agent_sandbox_harness, model=agent_model)
    return errs
