"""Rust cargo build concurrency slots (Reth & Lighthouse) and Lighthouse warmed scoring image cache.

`docker_resources`, `compute_cargo_slots` and `CargoSlotBase` bound concurrent `cargo` build containers across
scoring workers. The Lighthouse warm image pre-warms `ef_tests` and `spec-minimal` devnet builds so fresh
containers skip redundant crate recompilations caused by `docker commit` whole-second mtimes.
"""
from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path


def warm_cache_on() -> bool:
    """EIPBENCH_WARM_CACHE=off: use the base Lighthouse scoring image directly."""
    return os.environ.get("EIPBENCH_WARM_CACHE", "on").strip().lower() not in ("off", "0", "no", "false")


_RESOURCES: dict = {}


def docker_resources(image: str | None = None) -> tuple[int, float]:
    """(CPUs, memory GB) of the Docker daemon's containers (cached per process and image)."""
    if image in _RESOURCES:
        return _RESOURCES[image]
    ncpu, mem = os.cpu_count() or 1, 0.0
    try:
        r = subprocess.run(["docker", "info", "--format", "{{.NCPU}} {{.MemTotal}}"], capture_output=True, text=True,
                           timeout=60)
        a, b = r.stdout.split()
        ncpu, mem = int(a), int(b) / 2**30
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    if image:
        try:
            r = subprocess.run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "nproc", image],
                               capture_output=True, text=True, timeout=120)
            if r.returncode == 0 and r.stdout.strip().isdigit():
                ncpu = int(r.stdout.strip())
        except (OSError, subprocess.TimeoutExpired):
            pass
    _RESOURCES[image] = (ncpu, mem)
    return ncpu, mem


def compute_cargo_slots(
    env_var: str,
    image: str,
    jobs: int,
    *,
    slot_mem_gb: int = 12,
    reserve_gb: int = 16,
    min_env: int = 1,
    resources_fn=None,
) -> int:
    """Host-wide concurrency bound for Rust cargo scoring containers (shared by Reth and Lighthouse)."""
    env = os.environ.get(env_var, "").strip()
    if env:
        return max(min_env, int(env))
    ncpu, mem_gb = (resources_fn or docker_resources)(image)
    return max(1, min(ncpu * 3 // 4 // jobs, int((mem_gb - reserve_gb) // slot_mem_gb)))


class CargoSlotBase:
    """Flock-backed slot pool supporting both `with` and `async with` (shared by Reth and Lighthouse)."""

    label: str = "cargo"
    wait_s: float = 6 * 3600

    def __init__(self):
        self.f = None
        self.waited = 0.0

    def _files(self) -> list[Path] | None:
        raise NotImplementedError

    def _wait_limit(self) -> float:
        return self.wait_s

    def _try(self, files: list[Path]) -> bool:
        for path in files:
            f = open(path, "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                continue
            self.f = f
            return True
        return False

    def _timeout(self, files: list[Path]):
        from ..errors import HarnessError
        return HarnessError(f"waited {self._wait_limit()}s for a {self.label} cargo slot ({len(files)} on this host)")

    def __enter__(self):
        files, t0 = self._files(), time.monotonic()
        while files and not self._try(files):
            if time.monotonic() - t0 >= self._wait_limit():
                raise self._timeout(files)
            time.sleep(2)
        self.waited = time.monotonic() - t0
        return self

    async def __aenter__(self):
        files, t0 = self._files(), time.monotonic()
        while files and not self._try(files):
            if time.monotonic() - t0 >= self._wait_limit():
                raise self._timeout(files)
            await asyncio.sleep(2)
        self.waited = time.monotonic() - t0
        return self

    def __exit__(self, *exc) -> None:
        if self.f is not None:
            self.f.close()
            self.f = None

    async def __aexit__(self, *exc) -> None:
        self.__exit__()


# ------------------------------------------------------------------ lighthouse: warmed scoring image

LH_WARM_REPO = "eipbench/lighthouse-warm"
LH_CACHE_VERSION = "lighthouse-warm-3"
WHOLE_SECONDS = ("find /lighthouse -xdev \\( -type f -o -type d \\) -print0 | "
                 "perl -0ne 'chomp; my @s = lstat($_) or next; utime($s[8], $s[9], $_)'")
COMPILING = re.compile(r"^\s*Compiling (\S+) v\S+", re.M)
LH_WARM_ROUNDS = 4


def _image_id(image: str) -> str | None:
    try:
        r = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image], capture_output=True, text=True,
                           timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def lighthouse_warm_commands() -> list[str]:
    """The cargo commands of the Lighthouse scoring steps: the two ef_tests builds and the devnet build."""
    from ..clients.lighthouse import DEVNET_BUILD
    from ..clients.lighthouse_spectest import EF_FEATURES, ef_build
    return [ef_build(EF_FEATURES["minimal"]), ef_build(EF_FEATURES["minimal"] + ",fake_crypto"), DEVNET_BUILD]


def lighthouse_warm_key(base_image: str | None = None) -> str | None:
    """Key of the warmed Lighthouse image on this host (None without the scoring image)."""
    from ..clients import CLIENTS
    from ..clients.lighthouse import IMAGE, OVERLAY
    iid = _image_id(base_image or IMAGE)
    if not iid:
        return None
    repo = CLIENTS["lighthouse"].repo
    patches = [hashlib.sha256(Path(pf).name.encode() + b"\0" + Path(pf).read_bytes()).hexdigest()
               for pf in repo.patch_files]
    spec = json.dumps([LH_CACHE_VERSION, iid, repo.commit, patches, hashlib.sha256(OVERLAY.read_bytes()).hexdigest(),
                       lighthouse_warm_commands()])
    return hashlib.sha256(spec.encode()).hexdigest()[:16]


def lighthouse_image() -> str:
    """The image Lighthouse scoring containers start from: warmed image when present and enabled, else IMAGE."""
    from ..clients.lighthouse import IMAGE
    if not warm_cache_on():
        return IMAGE
    key = lighthouse_warm_key()
    tag = f"{LH_WARM_REPO}:{key}" if key else None
    return tag if tag and _image_id(tag) else IMAGE


def lighthouse_overlay_stale(image: str) -> bool | None:
    """Whether `image` holds an older ef_tests runner overlay (/opt/lighthouse_ef_runners.patch) than the harness's."""
    from ..clients.lighthouse import OVERLAY
    try:
        r = subprocess.run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "cat", image,
                            "/opt/lighthouse_ef_runners.patch"], capture_output=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return None if r.returncode else r.stdout != OVERLAY.read_bytes()


def lighthouse_warnings() -> list[str]:
    """What makes this host's Lighthouse scoring slower than it needs to be (never an error)."""
    from ..clients.lighthouse import IMAGE, OVERLAY
    if lighthouse_image() != IMAGE:
        return []
    out = []
    if warm_cache_on():
        out.append(f"no warmed image for {IMAGE} (`python -m eip_bench.scorers.cargo_cache build lighthouse`): every "
                   "scoring container recompiles crates whose fingerprints `docker commit` broke")
    if lighthouse_overlay_stale(IMAGE):
        out.append(f"{IMAGE} holds an older runner overlay than {OVERLAY.name}: every cl score recompiles ef_tests "
                   "(rebuild it with sandbox/lighthouse/build.sh, or build the warmed image)")
    return out


def _dx(name: str, script: str, timeout: float) -> str:
    try:
        r = subprocess.run(["docker", "exec", name, "bash", "-c", script], capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"{script[:120]}: over {timeout}s") from None
    out = r.stdout + r.stderr
    if r.returncode:
        raise SystemExit(f"{script[:200]} failed ({r.returncode}): {out[-2000:]}")
    return out


def _lh_container(image: str, mounts: dict[str, Path], cpus: int, memory: str = "48g") -> str:
    name = f"eipbench-lhwarm-{uuid.uuid4().hex[:10]}"
    vols = [a for dst, src in mounts.items() for a in ("-v", f"{Path(src).resolve()}:{dst}:ro")]
    r = subprocess.run(["docker", "run", "-d", "--rm", "--network", "none", "--name", name, "--cpus", str(cpus),
                        "--memory", memory, *vols, "--entrypoint", "sleep", image, "infinity"],
                       capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise SystemExit(f"cannot start a container of {image}: {r.stderr[-500:]}")
    return name


def lighthouse_warm_check(image: str, overlay_tree: Path, base: Path) -> dict[str, list[str]]:
    """What a fresh container of `image` recompiles for each warmed command."""
    from ..clients.lighthouse import JOBS, WORKDIR
    from ..clients.lighthouse_spectest import SYNC
    cmds = lighthouse_warm_commands()
    out: dict[str, list[str]] = {}
    name = _lh_container(image, {"/src": overlay_tree, "/base": base}, JOBS)
    try:
        _dx(name, f"set -e; {SYNC}", 1800)
        for c in cmds:
            out[c] = COMPILING.findall(_dx(name, f"cd {WORKDIR} && {c} 2>&1", 7200))
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=300)
    return out


def build_lighthouse_warm_image() -> str:
    """Build and verify the warmed Lighthouse scoring image for this host."""
    from ..clients import CLIENTS
    from ..clients.lighthouse import IMAGE, JOBS, WORKDIR, ef_tree
    from ..clients.lighthouse_spectest import SYNC
    from ..clients.source import export_repo
    key = lighthouse_warm_key()
    if not key:
        raise SystemExit(f"no scoring image {IMAGE} (sandbox/lighthouse/build.sh)")
    tag = f"{LH_WARM_REPO}:{key}"
    if _image_id(tag):
        print(f"{tag}: exists", flush=True)
        return tag
    repo = CLIENTS["lighthouse"].repo
    base = export_repo(repo, repo.patch_files)
    cmds = lighthouse_warm_commands()
    with ef_tree(repo) as tree:
        name = _lh_container(IMAGE, {"/src": tree}, JOBS)
        try:
            _dx(name, f"set -e; {SYNC}", 1800)
            for i in range(1, LH_WARM_ROUNDS + 1):
                _dx(name, WHOLE_SECONDS, 1800)
                n = 0
                for c in cmds:
                    got = COMPILING.findall(_dx(name, f"cd {WORKDIR} && {c} 2>&1", 7200))
                    print(f"  round {i}: {len(got):4d} compiled  {c[:110]}", flush=True)
                    n += len(got)
                if not n:
                    break
            else:
                raise SystemExit(f"the warm target still recompiles after {LH_WARM_ROUNDS} rounds")
            _dx(name, "rm -rf /tmp/* /work; true", 600)
            r = subprocess.run(["docker", "commit", "--change", 'ENTRYPOINT ["/usr/bin/env"]', "--change", 'CMD ["bash"]',
                                "--change", f"LABEL eipbench.warm-cache={LH_CACHE_VERSION} eipbench.warm-cache.base={IMAGE}",
                                name, tag], capture_output=True, text=True, timeout=3600)
            if r.returncode:
                raise SystemExit(f"docker commit failed: {r.stderr[-500:]}")
        finally:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=300)
        try:
            left = {c: v for c, v in lighthouse_warm_check(tag, tree, base).items() if v}
        except BaseException:
            subprocess.run(["docker", "rmi", tag], capture_output=True, timeout=600)
            raise
    if left:
        subprocess.run(["docker", "rmi", tag], capture_output=True, timeout=600)
        raise SystemExit(f"{tag}: a fresh container still recompiles {left} (image removed)")
    print(f"{tag}: built from {IMAGE} (a fresh container compiles nothing for the {len(cmds)} warmed commands)",
          flush=True)
    return tag


def main(argv: list[str]) -> None:
    """python -m eip_bench.scorers.cargo_cache build lighthouse | status"""
    if argv[:2] == ["build", "lighthouse"]:
        build_lighthouse_warm_image()
        return
    if argv[:1] == ["status"]:
        print("EIPBENCH_WARM_CACHE:", "on" if warm_cache_on() else "off")
        from ..clients.reth import cargo_slots
        print("reth cargo slots:", cargo_slots())
        from ..clients import lighthouse as lh
        img = lighthouse_image()
        print("lighthouse scoring image ->", img if img != lh.IMAGE else
              f"{lh.IMAGE} (no warmed image{'' if warm_cache_on() else ': cache off'}; `build lighthouse`)")
        stale = lighthouse_overlay_stale(lh.IMAGE)
        print(f"lighthouse {lh.IMAGE} runner overlay:", {True: "OLDER than the harness's (cl recompiles ef_tests)",
                                                         False: "current", None: "unknown"}[stale])
        print("lighthouse cargo slots:", lh.cargo_slots() or "no bound")
        return
    raise SystemExit(main.__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
