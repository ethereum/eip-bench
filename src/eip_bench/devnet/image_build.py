"""Candidate images: the one builder of the candidate geth image (Hive, full node, devnet) and of the devnet's Prysm.

geth: hive_runner/Dockerfile.cand (image carries /geth, alpine). Prysm: pair/Dockerfile.prysm (beacon-chain + validator
+ prysmctl in /usr/local/bin, minimal preset). The source tree is rsynced into a build context (EXCLUDES), and the image
is tagged `eipbench/cand-<kind>:<sha16 of that context + the Dockerfile>`; an existing tag is reused (no rebuild), so a
tree is built once for every scorer and run that needs it. Cached tags are shared: never `docker rmi` them. Every image
handed to a scorer is recorded for the row's provenance with its id (runtime.lifecycle.image_used), as are the other
clients' candidate images.

Failures: `CandidateBuildError` (a `CandidateError` subclass) when the tree itself does not build (compile error: a
candidate outcome -> score 0), `HarnessError` for everything else (rsync, docker daemon, registry/network, an
OOM-killed compiler, build timeout, a wedged build lock). `build_failure` tells them apart for every client's candidate
build: geth and Prysm here, the Nethermind image (clients/nethermind.ensure_image) and the Lighthouse devnet binary
(clients/lighthouse.devnet_image).
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from ..config import REPO, WORK
from ..errors import CandidateError, HarnessError
from ..runtime.lifecycle import flock_wait, image_used

DOCKERFILES = {"geth": REPO / "src/eip_bench/hive/Dockerfile.cand", "prysm": Path(__file__).resolve().parent / "Dockerfile.prysm"}
# What goes into the image. NOT plain "build" for geth: build/ci.go is needed.
EXCLUDES = {"geth": [".git", "/build/bin", "__pycache__"],
            "prysm": [".git", "/build/bin", "__pycache__", ".bazel*", "bazel-*"]}


class CandidateBuildError(CandidateError):
    """The candidate tree does not build into an image or binary (compile error): scores 0, not a harness error."""


_BUILDKIT_PREFIX = re.compile(r"^#\d+ \d+(?:\.\d+)? ", re.M)   # "#11 3.214 <the tool's own line>" (--progress=plain)
# The lines of a failed build that show the source failing to compile, per toolchain (the CandidateBuildError's text)
_COMPILE_LINE = {
    "go": re.compile(r"\.go:\d+(?::\d+)?: |^go: |^# \S|no required module|cannot find (?:package|module)", re.M),
    "dotnet": re.compile(r"\berror (?:CS|MSB|NU|NETSDK)\d+|\bBuild FAILED\b", re.I),
    "cargo": re.compile(r"^error(?:\[E\d+\])?: |^\s*--> \S|could not compile", re.M),
}


def build_failure(tag: str, log: str, kind: str = "go") -> Exception:
    """The exception for a failed build of a candidate image or binary (`kind`: its toolchain, go | dotnet | cargo):
    CandidateBuildError only when the build's own output shows the source failing to build (a compile / module error:
    infra.FAILURE[kind]). A Docker / BuildKit error, a killed compiler, or a failed step with no compile error in its
    output (an apt-get step, a frontend pull) is the machine's (HarnessError: rescored, never a 0). The full log is
    kept in $EIPBENCH_WORK/logs/image-builds/<tag>.log."""
    from ..infra import classify_failure
    out = _BUILDKIT_PREFIX.sub("", log)
    try:
        d = WORK / "logs" / "image-builds"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{tag.replace('/', '_').replace(':', '_')}.log").write_text(log)
    except OSError:
        pass
    if DOCKER_INFRA_RE.search(out) or (why := classify_failure(out, kind)):
        reason = "docker / BuildKit error" if DOCKER_INFRA_RE.search(out) else why
        return HarnessError(f"build of {tag} failed, not on the source ({reason}):\n{out[-1500:]}")
    lines = [ln for ln in out.splitlines() if _COMPILE_LINE[kind].search(ln)]
    return CandidateBuildError(f"build of {tag} failed:\n" + ("\n".join(lines[:40]) or out)[-4000:])


# docker / BuildKit / network failures that no candidate source can cause (vs. Go compile errors in the build log)
DOCKER_INFRA_RE = re.compile(
    r"Cannot connect to the Docker daemon|error during connect|failed to resolve source metadata|pull access denied|"
    r"toomanyrequests|failed to do request|dial tcp|i/o timeout|TLS handshake timeout|no such host|"
    r"Temporary failure in name resolution|connection reset by peer|no space left on device|"
    r"failed to compute cache key|failed to read dockerfile|"
    # an OOM-killed compiler or linker (the build container's memory, not the source): `compile: signal: killed`
    r"signal: killed|cannot allocate memory|out of memory|exit code: 137|ResourceExhausted", re.I)
    # NOT "failed to solve": BuildKit wraps compile errors in it


def tree_hash(src: Path) -> str:
    """sha256 over (path, content) of every file of `src` (symlinks by target) outside .git; mode and mtimes ignored."""
    h = hashlib.sha256()
    for root, dirs, files in os.walk(src):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for f in sorted(files + [d for d in dirs if Path(root, d).is_symlink()]):
            p = Path(root, f)
            rel = p.relative_to(src).as_posix()
            if p.is_symlink():
                h.update(rel.encode() + b"\0L" + os.readlink(p).encode() + b"\0")
            elif p.is_file():
                h.update(rel.encode() + b"\0")
                h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:16]


def image_exists(tag: str) -> bool:
    try:
        r = subprocess.run(["docker", "image", "inspect", tag], capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        raise HarnessError(f"docker image inspect {tag} hung") from None
    return r.returncode == 0


def ensure_image(kind: str, src: Path, timeout: int = 3600) -> tuple[str, float, bool]:
    """-> (image tag, build seconds, cache hit). kind: 'geth' | 'prysm'. Raises CandidateBuildError or HarnessError."""
    dockerfile = DOCKERFILES[kind]
    t0 = time.time()
    ctx = Path(tempfile.mkdtemp(prefix=f"cand-{kind}-ctx-"))
    try:
        try:
            r = subprocess.run(["rsync", "-a", "--delete", *[f"--exclude={e}" for e in EXCLUDES[kind]], f"{src}/", f"{ctx}/"],
                               capture_output=True, text=True, timeout=1800)
        except subprocess.TimeoutExpired:
            raise HarnessError(f"rsync {src} hung") from None
        if r.returncode:
            raise HarnessError(f"rsync {src}: {r.stderr[-1000:]}")
        key = hashlib.sha256((tree_hash(ctx) + hashlib.sha256(dockerfile.read_bytes()).hexdigest()).encode()).hexdigest()[:16]
        tag = f"eipbench/cand-{kind}:{key}"
        # one build per tag at a time: Hive, the full node and the devnet of one run ask for the same image concurrently
        (WORK / "locks").mkdir(parents=True, exist_ok=True)
        with open(WORK / "locks" / f"image-{kind}-{key}.lock", "w") as lk:
            try:   # the holder builds for at most `timeout`: waiting longer means it is wedged
                flock_wait(lk, timeout + 600, f"the build lock of {tag}")
            except TimeoutError as e:
                raise HarnessError(str(e)) from None
            if image_exists(tag):
                image_used(tag)
                return tag, 0.0, True
            try:
                # --progress=plain, not -q: -q left the build steps' own output out of the log, so a failure without a
                # compile error (2026-12-02: 11 Large rows on one host, `go build` exit 1, the same trees built fine
                # minutes later) could not be told from one and was scored as the candidate's (hive / devnet 0)
                r = subprocess.run(["docker", "build", "--progress=plain", "-f", str(dockerfile), "-t", tag, str(ctx)],
                                   capture_output=True, text=True, timeout=timeout, env={**os.environ, "DOCKER_BUILDKIT": "1"})
            except subprocess.TimeoutExpired:
                raise HarnessError(f"build of {tag} exceeded {timeout}s") from None
            if r.returncode:
                raise build_failure(tag, r.stdout + r.stderr)
        image_used(tag)
        return tag, time.time() - t0, False
    finally:
        shutil.rmtree(ctx, ignore_errors=True)
