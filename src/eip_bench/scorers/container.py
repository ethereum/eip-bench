"""Fresh, throwaway scoring container.

Why a fresh container and not the agent's own: the agent runs as root in its sandbox and can
replace /usr/local/go, the evm/geth binaries, git, the Go caches, shell rc files, start
background processes, etc. Scoring in that container would run attacker-controlled tooling next
to the hidden fixtures. Instead the only thing taken from the agent's container is a *patch*
(plain bytes, diffed against the baseline commit using a git dir the agent's work tree does not
control). The patch is applied to a pristine tree in a new container started from the same image
(same path, so the prebuilt Go caches hit), built and tested there with no network, and discarded.
"""
from __future__ import annotations

import asyncio
import io
import os
import subprocess
import tarfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from ..config import GETH_IMAGE as IMAGE  # noqa: E402  upstream geth at the registry pin (sandbox/build.sh)
from ..config import PRYSM_IMAGE  # noqa: E402,F401  upstream Prysm at the registry pin (sandbox/build-prysm.sh)
from ..errors import HarnessError
from ..infra import check_exec, container_problem, docker_error
from ..runtime.lifecycle import docker_labels

# Mark the container's GOCACHE as trimmed now: the go commands of this (throwaway) container then keep every entry.
KEEP_GOCACHE = 'c="$(go env GOCACHE)" && [ -d "$c" ] && date +%s > "$c/trim.txt"'
OVERLAY_TIMEOUT_S = int(os.environ.get("EIPBENCH_OVERLAY_TIMEOUT_S", "1200"))


@dataclass
class Result:
    rc: int
    out: str
    err: str
    seconds: float = 0.0
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.rc == 0 and not self.timed_out


async def _run(*args: str, stdin: bytes | None = None, timeout: float | None = None) -> Result:
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    p = await asyncio.create_subprocess_exec(
        *args, stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(p.communicate(stdin), timeout)
    except asyncio.TimeoutError:
        p.kill()
        out, err = await p.communicate()
        return Result(124, out.decode(errors="replace"), err.decode(errors="replace"), loop.time() - t0, True)
    return Result(p.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace"), loop.time() - t0)


class Box:
    """`async with Box() as b: await b.sh("go build ...")`. No network, no mounts."""

    def __init__(self, image: str = IMAGE, workdir: str = "/work/go-ethereum"):
        self.image = image
        self.workdir = workdir
        self.name = f"eipbench-score-{uuid.uuid4().hex[:12]}"

    async def __aenter__(self) -> "Box":
        r = await _run("docker", "run", "-d", "--rm", "--init", "--network", "none",
                       "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "4096",
                       "--name", self.name,
                       *docker_labels(), "-w", self.workdir, self.image, "sleep", "infinity", timeout=120)
        if not r.ok:
            raise RuntimeError(f"cannot start scoring container: {r.err}")
        return self

    async def __aexit__(self, *exc) -> None:
        await _run("docker", "rm", "-f", self.name, timeout=60)

    async def sh(self, script: str, timeout: float = 600, stdin: bytes | None = None) -> Result:
        """The script's Result. A failed exec whose output is a Docker daemon error, or after which the container is
        gone or stopped (VM restart, daemon crash, container killed), raises HarnessError: the command never ran to
        its end, so its failure says nothing about the candidate (issue #27)."""
        r = await _run("docker", "exec", *(["-i"] if stdin is not None else []), self.name,
                       "bash", "-c", script, stdin=stdin, timeout=timeout)
        if r.rc and not r.timed_out:
            why = docker_error(r.err) or docker_error(r.out[-2000:]) or await asyncio.to_thread(container_problem, self.name)
            if why:
                raise HarnessError(f"scoring container {self.name}: docker exec failed (rc={r.rc}): {why}")
        return r

    async def put_file(self, path: str, data: bytes, mode: int = 0o644) -> None:
        d, _, base = path.rpartition("/")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            ti = tarfile.TarInfo(base)
            ti.size, ti.mode = len(data), mode
            tf.addfile(ti, io.BytesIO(data))
        r = await self.sh(f"mkdir -p {d} && tar --no-same-owner -x -C {d}", stdin=buf.getvalue(), timeout=300)
        if not r.ok:
            raise RuntimeError(f"put_file {path}: {r.err}")

    async def put_tar(self, directory: str, tar_bytes: bytes) -> None:
        r = await self.sh(f"mkdir -p {directory} && tar --no-same-owner -x -C {directory}", stdin=tar_bytes, timeout=300)
        if not r.ok:
            raise RuntimeError(f"put_tar {directory}: {r.err}")

    def get_file_sync(self, path: str, dest, timeout: float = 600) -> None:
        """Copy `path` (a file or directory) out of the container to the host path `dest` (must not exist). Blocking:
        call it from a thread (asyncio.to_thread)."""
        try:
            r = subprocess.run(["docker", "cp", f"{self.name}:{path}", str(dest)], capture_output=True, text=True,
                               timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"docker cp {path} timed out") from None
        if r.returncode:
            raise RuntimeError(f"docker cp {path}: {r.stderr[-300:]}")


def docker_sync(*args: str, timeout: float = 300, input: bytes | None = None) -> subprocess.CompletedProcess:
    """Run a blocking `docker` CLI command, raising HarnessError on timeout."""
    try:
        return subprocess.run(["docker", *args], capture_output=True, timeout=timeout, input=input)
    except subprocess.TimeoutExpired:
        raise HarnessError(f"docker {' '.join(args[:2])} timed out after {timeout:.0f}s") from None


class SyncBox:
    """Synchronous throwaway `--network none` scoring container (`with SyncBox(...) as box: box.sh(...)`)."""

    def __init__(
        self,
        image: str,
        *,
        workdir: str = "/",
        prefix: str = "eipbench-box-",
        cpus: int | str | None = None,
        memory: str | None = None,
        pids_limit: int | None = None,
        mounts: tuple[str, ...] | list[str] = (),
        entrypoint: str | None = None,
        start_timeout: float = 180,
        start_error: type[Exception] = HarnessError,
        label: str = "scoring",
    ):
        self.image = image
        self.workdir = workdir
        self.name = f"{prefix}{uuid.uuid4().hex[:12]}"
        self._cpus, self._memory, self._pids_limit = cpus, memory, pids_limit
        self._mounts = list(mounts)
        self._entrypoint = entrypoint
        self._start_timeout = start_timeout
        self._start_error = start_error
        self._label = label

    def __enter__(self) -> "SyncBox":
        cmd = ["run", "-d", "--rm", "--init", "--network", "none",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
               "--name", self.name, *docker_labels()]
        if self._cpus is not None:
            cmd += ["--cpus", str(self._cpus)]
        if self._memory is not None:
            cmd += ["--memory", self._memory]
        cmd += ["--pids-limit", str(self._pids_limit if self._pids_limit is not None else 4096)]
        for m in self._mounts:
            cmd += ["-v", m]
        cmd += ["-w", self.workdir]
        if self._entrypoint is not None:
            cmd += ["--entrypoint", self._entrypoint]
        cmd += [self.image, "infinity"] if self._entrypoint == "sleep" else [self.image, "sleep", "infinity"]
        r = docker_sync(*cmd, timeout=self._start_timeout)
        if r.returncode:
            out = (r.stdout + r.stderr).decode(errors="replace")
            raise self._start_error(f"cannot start {self._label} container ({self.image}): {out[-500:]}")
        return self

    def __exit__(self, *exc) -> None:
        try:
            docker_sync("rm", "-f", self.name, timeout=120)
        except HarnessError:
            pass

    def exec(self, script: str, timeout: float) -> tuple[int, str, bool]:
        """Run `script` via `bash -c`; returns `(rc, stdout+stderr, timed_out)` and checks Docker/container health."""
        try:
            r = subprocess.run(["docker", "exec", self.name, "bash", "-c", script], capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            out = ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace")
            return 124, out, True
        out = (r.stdout + r.stderr).decode(errors="replace")
        if r.returncode:
            check_exec(self.name, r.returncode, out)
        return r.returncode, out, False

    def sh(self, script: str, timeout: float) -> tuple[int, str]:
        """Run `script` via `bash -c`; returns `(rc, stdout+stderr)` (124 on timeout)."""
        rc, out, _ = self.exec(script, timeout)
        return rc, out

    def put_bytes(self, path: str, data: bytes, *, chmod_x: bool = False, timeout: float = 60) -> None:
        cmd = f"cat > {path} && chmod +x {path}" if chmod_x else f"cat > {path}"
        r = docker_sync("exec", "-i", self.name, "bash", "-c", cmd, input=data, timeout=timeout)
        if r.returncode:
            raise RuntimeError(f"put {path}: {(r.stdout + r.stderr).decode(errors='replace')[-300:]}")

    def cp_out(self, path: str, dest: Path, timeout: float = 600) -> None:
        r = docker_sync("cp", f"{self.name}:{path}", str(dest), timeout=timeout)
        if r.returncode:
            raise HarnessError(f"docker cp {path}: {r.stderr.decode(errors='replace')[-300:]}")


async def overlay_tree(box: Box, tree: Path, workdir: str = "/work/go-ethereum") -> None:
    """Replace `workdir` inside `box` with `tree` (preserving Go caches outside `workdir`). Raises HarnessError on failure."""
    tar = subprocess.run(["tar", "-c", "--exclude=._*", "--exclude=./.exported", "--exclude=./.git", "-C", str(tree), "."],
                         capture_output=True, check=True, env={**os.environ, "COPYFILE_DISABLE": "1"}).stdout
    try:
        r = await box.sh(f"cd {workdir} && git ls-files -z | xargs -0 rm -f && find . -path ./.git -prune -o -type f -print0 "
                         "| xargs -0 rm -f", timeout=OVERLAY_TIMEOUT_S)
        step = "clean"
        if r.ok:
            await box.put_tar(workdir, tar)
            step = "commit"
            r = await box.sh(f"cd {workdir} && git add -A && git -c user.email=a@b -c user.name=x commit -qm base --allow-empty",
                             timeout=OVERLAY_TIMEOUT_S)
    except RuntimeError as e:
        raise HarnessError(f"tree overlay failed (docker error): {str(e)[-300:]}") from e
    if not r.ok:
        raise HarnessError(f"tree overlay failed at {step} (rc={r.rc}, timed_out={r.timed_out}, {r.seconds:.0f}s): "
                           f"err={r.err[-300:]!r} out={r.out[-300:]!r}")
