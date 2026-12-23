"""Lighthouse (sigp/lighthouse, Rust): a CL client. Hooks: prompt, protected paths, cl, devnet_cl / pair (the
CL role of the pair devnet with geth: eip_bench.devnet.roles.LighthouseCL).

BenchFork in Lighthouse (patches/lighthouse/benchfork.patch) is a real fork, `ForkName::BenchFork` between Gloas and
Heze, with its own BeaconState / BeaconBlock / BeaconBlockBody / SignedBeaconBlock superstruct variants; every other
versioned type is shared with Gloas. A task's base on Lighthouse is that scaffold (+ the task's lighthouse-base.patch).
A task whose Prysm base carries a task-specific scaffold is still attemptable on Lighthouse when that scaffold only wires
Prysm spec-test runners (testing/spectest/): Lighthouse's ef_tests already run every standard handler
(`covers_scaffold`).

Images (sandbox/lighthouse/build.sh, Dockerfile.agent):
    eipbench/lighthouse:<pin12>    scoring: Rust 1.91 + the stock BenchFork tree at /lighthouse + fetched crates + a warm
                                   /target for ef_tests and devnet builds; used --network none
    eipbench/agent-lighthouse      the agent sandbox: eipbench/agent + the same toolchain, crates and warm target
    eipbench/lighthouse-warm:<key> the scoring image re-warmed for ef_tests and devnet builds (built per host by
                                   `python -m eip_bench.scorers.cargo_cache build lighthouse`); every scoring container
                                   (cl, devnet image build) starts from it when present and enabled.

cl (`cl`): eip_bench.clients.lighthouse_spectest.
"""
from __future__ import annotations

import contextlib
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ..scorers.cargo_cache import CargoSlotBase as _CargoSlotBase
from ..scorers.cargo_cache import compute_cargo_slots as _compute_cargo_slots
from . import Client, ClientNotSupported, Repo
from .adapter import Adapter, PromptFacts

PIN = "1a704e58f5c4ab82252fab46e35789d868a53211"
IMAGE = f"eipbench/lighthouse:{PIN[:12]}"
TOOLCHAIN_IMAGE = "eipbench/lighthouse-toolchain:1.91.0"   # base of the devnet image (sandbox/lighthouse/Dockerfile)
AGENT_IMAGE = "eipbench/agent-lighthouse:latest"
WORKDIR = "/lighthouse"
OVERLAY = Path(__file__).with_name("lighthouse_ef_runners.patch")
# Workspace crates the overlay's ef_tests depends on beyond the base's (its testing/ef_tests/Cargo.toml): http_api, the
# candidate's HTTP API server a task's fork choice checks read the node's Beacon API from (confirmed_head_root: GET
# /eth/v1/beacon/headers/confirmed; http_api::test_utils::create_api_server on the case's chain). Every build is
# --locked, so Cargo.lock has to list them in the ef_tests package. The overlay touches only
# testing/ef_tests (protected: the candidate's tree has the base's), and the lock is the candidate's file, so they are
# added to the lock where the overlay is applied (apply_overlay), not by the patch.
OVERLAY_LOCK_DEPS = ("http_api",)
JOBS = 8
BUILD_TIMEOUT = 3600
DEVNET_BUILD = f"CARGO_NET_OFFLINE=true cargo build --release --locked -j {JOBS} -p lighthouse --features spec-minimal"

SLOT_MEM_GB = 12
SLOT_RESERVE_GB = 16
SLOT_WAIT = 6 * 3600


def cargo_slots() -> int:
    """How many Lighthouse cargo containers may run at once on this host (0: no bound)."""
    from ..scorers import cargo_cache
    return _compute_cargo_slots("EIPBENCH_LIGHTHOUSE_CARGO_SLOTS", IMAGE, JOBS,
                                slot_mem_gb=SLOT_MEM_GB, reserve_gb=SLOT_RESERVE_GB,
                                min_env=0, resources_fn=cargo_cache.docker_resources)


class CargoSlot(_CargoSlotBase):
    """Host-wide: at most cargo_slots() Lighthouse cargo containers at once (no bound when cargo_slots() is 0)."""

    label = "Lighthouse"

    def _wait_limit(self) -> float:
        return SLOT_WAIT

    def _files(self) -> list[Path] | None:
        from ..config import WORK
        n = cargo_slots()
        if n <= 0:
            return None
        (WORK / "locks").mkdir(parents=True, exist_ok=True)
        return [WORK / "locks" / f"lighthouse-cargo.lock.{k}" for k in range(n)]


def scoring_image() -> str:
    """The image every Lighthouse scoring container starts from: the warmed image when this host has it and warm
    cache is on (eip_bench.scorers.cargo_cache.lighthouse_image), else IMAGE as before. Recorded for the row's
    provenance (lifecycle.image_used): the warmed image is built per host, and scoring_images() names its base IMAGE."""
    from ..runtime.lifecycle import image_used
    from ..scorers.cargo_cache import lighthouse_image
    image = lighthouse_image()
    image_used(image)
    return image


def devnet_tag(tree: Path, image: str) -> str:
    """The devnet image tag of the gated tree `tree` built in `image`: the tree's content, the scoring image, the feature,
    and the warmed image when the build ran in one (a build in IMAGE keeps its key)."""
    from ..devnet.image_build import tree_hash
    key = hashlib.sha256((tree_hash(tree) + IMAGE + "spec-minimal" + ("" if image == IMAGE else "+" + image)).encode()
                         ).hexdigest()[:16]
    return f"eipbench/cand-lighthouse:{key}"


def _devnet_lock_path(tag: str) -> Path:
    from ..config import WORK
    (WORK / "locks").mkdir(parents=True, exist_ok=True)
    return WORK / "locks" / f"image-lighthouse-{tag.rsplit(':', 1)[1]}.lock"


def _runtime_image(d: Path, tag: str, timeout: float = 600) -> subprocess.CompletedProcess:
    """`docker build` of the devnet image `tag`: the toolchain image + the binary `d`/lighthouse."""
    Path(d, "Dockerfile").write_text(f"FROM {TOOLCHAIN_IMAGE}\nCOPY lighthouse /usr/local/bin/lighthouse\n"
                                     "WORKDIR /tmp\nENTRYPOINT [\"lighthouse\"]\n")
    return subprocess.run(["docker", "build", "-q", "-t", tag, "--label", "eipbench.component=cand-lighthouse", str(d)],
                          capture_output=True, text=True, timeout=timeout)


# Protected (dropped from the patch): the test harnesses and the ef_tests runner that scores the candidate (testing/),
# integration-test directories and test-only module files.
PROTECTED = ("testing/*", "*/tests/*", "tests/*", "*/tests.rs", "*_tests.rs")

FACTS = PromptFacts(
    solo_where="a Lighthouse checkout (the current directory)",
    pair_where="lighthouse/ (Lighthouse, consensus layer)",
    display="Lighthouse",
    fork_where="ForkName::BenchFork, between Gloas and Heze, with its own BeaconState/BeaconBlock/BeaconBlockBody/"
               "SignedBeaconBlock superstruct variants and every other type shared with Gloas; "
               "consensus/state_processing/src/upgrade/benchfork.rs",
    parent_fork="Gloas",
    solo_checks="cargo build --release -p lighthouse and cargo test --release of types, state_processing, fork_choice, "
                "proto_array and the crates you touch must still pass; builds are offline, CARGO_TARGET_DIR points at a "
                "warm cache",
    pair_build="Lighthouse: cargo build --release -p lighthouse, offline, CARGO_TARGET_DIR points at a warm cache",
    discarded_solo="Lighthouse's testing/ directory, tests/ directories and tests.rs / *_tests.rs files (existing "
                   "#[cfg(test)] modules and #[test] functions must stay exactly as they are, and adding new tests is "
                   "fine)",
    discarded_pair="Lighthouse's testing/ directory, tests/ directories and tests.rs / *_tests.rs files (existing "
                   "#[cfg(test)] modules and #[test] functions must stay exactly as they are, and adding new tests is "
                   "fine)")


def lock_overlay_deps(lock: Path) -> None:
    """Add OVERLAY_LOCK_DEPS to the dependencies of the ef_tests package in the Cargo.lock `lock`, in Cargo's order (by
    name), unless it lists them already. A missing lock, or one without an ef_tests package, is left as it is (cargo
    reports the tree)."""
    if not lock.is_file():
        return
    text = lock.read_text()
    m = re.search(r'(?m)^\[\[package\]\]\nname = "ef_tests"\nversion = "[^"\n]*"\ndependencies = \[\n((?: "[^"\n]+",\n)*)\]$',
                  text)
    if m is None:
        return
    lines = m.group(1).splitlines(keepends=True)
    names = [ln.strip()[1:-2].split(" ")[0] for ln in lines]      # ' "name",' or ' "name version",'
    for dep in OVERLAY_LOCK_DEPS:
        if dep not in names:
            at = next((k for k, n in enumerate(names) if n > dep), len(names))
            lines.insert(at, f' "{dep}",\n')
            names.insert(at, dep)
    lock.write_text(text[:m.start(1)] + "".join(lines) + text[m.end(1):])


def apply_overlay(tree: Path) -> None:
    """The scorer's ef_tests runner overlay on the Lighthouse tree `tree`, in place: the patch, and the dependencies it
    adds to ef_tests in the tree's Cargo.lock (lock_overlay_deps)."""
    from ..workspace.scored_tree import apply_gated
    apply_gated(tree, OVERLAY.read_bytes(), ())
    lock_overlay_deps(tree / "Cargo.lock")


@contextlib.contextmanager
def ef_tree(repo: Repo, task_patches: list[Path] | None = None):
    """A temporary copy of the stock base tree (+ patches) with the ef_tests runner overlay, for probes."""
    from .source import export_repo
    base = export_repo(repo, [*repo.patch_files, *(task_patches or [])])
    from ..config import WORK
    (WORK / "tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lh-ef-", dir=WORK / "tmp") as d:   # under WORK: docker-shared
        dst = Path(d) / "tree"
        subprocess.run(["rsync", "-a", "--exclude", "/.exported", f"{base}/", f"{dst}/"], check=True)
        apply_overlay(dst)
        yield dst


class LighthouseAdapter(Adapter):
    rsync_excludes = (".git", "/target", ".exported", "/testing/ef_tests/consensus-spec-tests")

    @property
    def cache_dirs(self) -> tuple[str, ...]:
        from ..workspace.patch import CACHE_DIRS
        return (*CACHE_DIRS, "target")

    def prompt_facts(self) -> PromptFacts:
        return FACTS

    def covers_scaffold(self, task: str, patch: str) -> bool:
        """A default-client (Prysm) task scaffold Lighthouse does not need: one that only wires Prysm spec-test runners
        (every path under testing/spectest/). Lighthouse's ef_tests run every standard handler already; vectors of a
        custom runner it lacks are reported not-supported per vector by `cl`."""
        from ..config import task_dir
        p = task_dir(task) / patch
        if not p.is_file():
            return False
        paths = re.findall(r"^diff --git a/(\S+) b/(\S+)", p.read_text(errors="replace"), re.M)
        return bool(paths) and all(a.startswith("testing/spectest/") and b.startswith("testing/spectest/")
                                   for a, b in paths)

    def protected(self, task: str, checkout: str) -> tuple[str, ...]:
        from ..workspace.patch import protected_for
        return protected_for(self.gate_allow(task), PROTECTED)

    def scoring_images(self) -> tuple[str, ...]:
        """IMAGE, the base of the warmed image scoring may start from (scoring_image: a build cache made from IMAGE and
        keyed by its id, recorded itself when scoring uses it), and TOOLCHAIN_IMAGE, the base of the devnet image."""
        return (IMAGE, TOOLCHAIN_IMAGE)

    def preflight(self) -> list[str]:
        """A missing scoring image is an error. A scoring image that costs time (no warmed image on this host, or an
        older runner overlay than the harness's) is only reported: the steps' verdicts do not depend on it."""
        r = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
        if r.returncode:
            return [f"lighthouse: scoring image {IMAGE} missing: run sandbox/lighthouse/build.sh"]
        from ..scorers.cargo_cache import lighthouse_warnings
        for w in lighthouse_warnings():
            print(f"[preflight] warning: lighthouse: {w}", file=sys.stderr, flush=True)
        return []

    # ------------------------------------------------------------------ cl

    def cl(self, run: Path, task: str) -> dict:
        from ..config import task_data
        from ..errors import HarnessError
        from ..workspace.scored_tree import ScoredTree
        vectors = task_data(task, "cl-vectors")
        if not vectors.is_dir():
            raise HarnessError(f"no CL vectors at {vectors}")
        with ScoredTree(run, task, "lighthouse") as st:
            r = score_tree_vectors(st.path, task, vectors, excluded=True)
        image = r.extra.get("image", IMAGE)
        if not r.per_vector:
            raise ClientNotSupported(self.client.name, "cl", f"none of the {len(r.not_supported)} hidden vectors of "
                                     f"{task} has a Lighthouse runner")
        passed = sorted(k for k, ok in r.per_vector.items() if ok)
        ns_by: dict[str, int] = {}
        for v in r.not_supported:
            k = "/".join(v.split("/")[2:4])
            ns_by[k] = ns_by.get(k, 0) + 1
        return {"score": round(r.score, 3), "n": len(r.per_vector), "passed": len(passed),
                "failed": sorted(k for k, ok in r.per_vector.items() if not ok)[:20], "seconds": round(r.seconds),
                "errors": {k: e for k, e in sorted(r.extra.get("errors", {}).items())[:20]} or None,
                "groups": r.groups() or None,
                "not_supported": {"n": len(r.not_supported), "by_handler": ns_by, "vectors": r.not_supported}
                if r.not_supported else None,
                "skipped": len(r.skipped), "unwired": r.unwired or None, "runner_skips": r.runner_skips or None,
                "build_seconds": r.extra.get("build_seconds"), "crashes": sum(i.get("crashes", 0) for i in
                                                                             r.extra.get("runs", {}).values()),
                "no_verdict": r.extra.get("no_verdict"), "build_errors": r.extra.get("build_errors"),
                **({"image": image} if image != IMAGE else {})}

    # ------------------------------------------------------------------ CL Large plugins

    def perf_scale(self, run: Path, task: str) -> dict:
        from ..plugins.components import lighthouse_cl_plugin_driver
        return lighthouse_cl_plugin_driver(run, task, "perf_scale")

    def byzantine_security(self, run: Path, task: str) -> dict:
        from ..plugins.components import lighthouse_cl_plugin_driver
        return lighthouse_cl_plugin_driver(run, task, "byzantine_security")

    # ------------------------------------------------------------------ pair

    def devnet_cl(self, tree: Path, build_timeout: int = 3600, extra: dict | None = None):
        from ..devnet.roles import LighthouseCL
        image, secs, hit = devnet_image(tree, build_timeout)
        if extra is not None:
            extra["lighthouse_build_s"], extra["lighthouse_cache_hit"] = round(secs, 1), hit
        cfg = Path(tree) / "consensus/types/configs/minimal.yaml"
        return LighthouseCL(image, config_defaults=cfg.read_text() if cfg.is_file() else "")

    def pair(self, run: Path, task: str, el: Client) -> dict:
        """The generic devnet (Adapter.pair) with the scenarios this role pair can run: a scenario that `requires` a
        capability neither role has (raw Prysm validator flags, an EL-specific RPC) is listed not-supported, never 0."""
        from ..devnet import scenarios as S
        from ..devnet.roles import EL_ROLES, LighthouseCL, unsupported_scenarios
        from ..plugins.components import pair_devnet
        from ..scorers.devnet import pair_cases
        if type(el.adapter).devnet_el is Adapter.devnet_el:
            raise ClientNotSupported(el.name, "pair", f"the devnet has no {el.display} EL role (devnet_el)")
        names, _ = pair_cases(task)
        S.load_task(task)
        el_cls = EL_ROLES.get(el.name)
        el_stub = el_cls("-") if el_cls is not None else None
        missing = unsupported_scenarios([S.SCENARIOS[n] for n in names if n in S.SCENARIOS], el_stub, LighthouseCL("-")) \
            if el_stub is not None else {}
        keep = [n for n in names if n not in missing]
        if not keep:
            raise self.unsupported("pair", "every scenario is client-specific: " +
                                   "; ".join(f"{k} {w}" for k, (_, w) in missing.items()))
        r = pair_devnet(run, task, el, self.client, scenarios=keep if missing else None)
        if missing:
            r["not_supported"] = {k: f"{c}: {w}" for k, (c, w) in missing.items()}
        return r


def score_tree_vectors(tree: Path, task: str, vectors: Path, *, excluded: bool = False, only=None,
                       isolate: bool = False):
    """The hidden CL `vectors` on the candidate's own Lighthouse ef_tests, the runner the `cl` component scores a
    Lighthouse row with: the scorer's runner overlay on the gated `tree`'s testing/ef_tests (protected, so the tree has
    the base's runner; applied in place, once), the vectors Prysm's runners never start left out as on every client, a
    Lighthouse cargo slot. `excluded`: also leave out the task's vectors no client's `cl` score counts
    (cl_spectest.EXCLUDED_RUNNERS / excluded_cases, as plugins.components.prysm_cl does on Prysm). Also the per-client
    vector runner of CL verifier checks (scorers.cl_spectest.score_cl_for, lighthouse_spectest_check): `only` (a
    predicate on cl_spectest.Vector) counts only the vectors it accepts, `isolate` runs only those.
    -> lighthouse_spectest.LhClResult, the scoring image in .extra["image"]."""
    from ..config import task_name
    from ..errors import HarnessError

    # not via plugins.components (it imports inspect_ai): verifier checks run this in the specs venv
    from ..scorers.cl_spectest import (
        EXCLUDED_RUNNERS,
        excluded_cases,
        list_vectors,
        prysm_wholechain,
        task_runner_skips,
    )
    from .lighthouse_spectest import score_lighthouse_cl
    try:
        name = task_name(task)
    except ValueError:          # a task this checkout does not know
        name = task
    ex_runners = EXCLUDED_RUNNERS.get(name, frozenset()) if excluded else frozenset()
    ex_cases = excluded_cases(name) if excluded else ()

    def keep(v) -> bool:
        return (v.runner not in ex_runners and not any(c in v.case for c in ex_cases)
                and (only is None or only(v)))
    # the vectors Prysm's runners never start for any candidate: no client counts them (the same set everywhere)
    try:
        skip = task_runner_skips(task, vectors, [v for v in list_vectors(vectors) if v.func])
    except Exception as e:  # noqa: BLE001  the task's Prysm base / overlay: the harness, never the candidate
        raise HarnessError(f"cannot read the Prysm runner skips of {task}: {e}") from e
    tree = Path(tree)
    marker = tree / ".eipbench-ef-overlay"
    if not marker.exists():
        if (tree / ".git").exists():
            shutil.rmtree(tree / ".git")
        apply_overlay(tree)
        marker.write_text("1")
    image = scoring_image()
    with CargoSlot():
        # a decoding rejection of a list over the compiled-in maximum is a rejection exactly where the task's
        # Prysm scoring takes it as one (spectest-listlimit)
        sel = {"keep": keep, "isolate": isolate} if (ex_runners or ex_cases or only is not None) else {}
        r = score_lighthouse_cl(tree, vectors, image, skip, list_limit=prysm_wholechain(task), **sel)
    r.extra["image"] = image
    return r


def devnet_image(tree: Path, build_timeout: int = 3600) -> tuple[str, float, bool]:
    """The devnet image of a gated Lighthouse tree: `lighthouse` built with --features spec-minimal (the devnet's
    minimal preset) in the warm scoring image (scoring_image: the warmed one when present, which is then part of the
    tag's key; the key of a build in IMAGE is unchanged), on top of the toolchain image, in a cargo slot. -> (tag,
    build seconds, cache hit). A compile error is the candidate's (CandidateBuildError). A failed build with no compile
    error in its output (a killed rustc, the sync, docker: image_build.build_failure) and the wall limit are the
    harness's. The image is recorded for the row's provenance (lifecycle.image_used)."""
    import uuid

    from ..devnet.image_build import build_failure, image_exists
    from ..errors import HarnessError
    from ..runtime.lifecycle import docker_labels, flock_wait, image_used
    from .lighthouse_spectest import SYNC
    t0 = time.time()
    image = scoring_image()
    tag = devnet_tag(tree, image)
    with open(_devnet_lock_path(tag), "w") as lk:
        try:
            flock_wait(lk, build_timeout + 600, f"the build lock of {tag}")
        except TimeoutError as e:
            raise HarnessError(str(e)) from None
        if image_exists(tag):
            image_used(tag)
            return tag, 0.0, True
        name = f"eipbench-lhimg-{uuid.uuid4().hex[:10]}"

        def run(*a: str, timeout: float = 600) -> subprocess.CompletedProcess:
            try:
                return subprocess.run(list(a), capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                raise HarnessError(f"lighthouse devnet image: {a[:3]} exceeded {timeout}s") from None
        with CargoSlot():
            r = run("docker", "run", "-d", "--rm", "--network", "none", "--name", name, *docker_labels(), "--cpus",
                    str(JOBS), "--memory", "24g", "-v", f"{Path(tree).resolve()}:/src:ro", "--entrypoint", "sleep", image,
                    "infinity")
            if r.returncode:
                raise HarnessError(f"lighthouse devnet image: cannot start the build container: {r.stderr[-500:]}")
            try:
                r = run("docker", "exec", name, "bash", "-c", f"set -e; {SYNC}; cd {WORKDIR}; {DEVNET_BUILD} 2>&1 | tail -60; "
                        "exit ${PIPESTATUS[0]}", timeout=build_timeout)
                if r.returncode:
                    raise build_failure(tag, r.stdout + r.stderr, "cargo")
                with tempfile.TemporaryDirectory(prefix="lh-img-") as d:
                    r = run("docker", "cp", f"{name}:/target/release/lighthouse", f"{d}/lighthouse")
                    if r.returncode:
                        raise HarnessError(f"lighthouse devnet image: docker cp: {r.stderr[-300:]}")
                    try:
                        r = _runtime_image(Path(d), tag)
                    except subprocess.TimeoutExpired:
                        raise HarnessError("lighthouse devnet image: docker build exceeded 600s") from None
                    if r.returncode:
                        raise HarnessError(f"lighthouse devnet image: docker build: {r.stderr[-500:]}")
            finally:
                run("docker", "rm", "-f", name, timeout=120)
    image_used(tag)
    return tag, time.time() - t0, False
