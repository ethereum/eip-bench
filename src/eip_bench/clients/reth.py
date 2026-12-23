"""Reth (paradigmxyz/reth on evm2 + alloy-hardforks + alloy + reth-core): the EL adapter.

A Reth attempt has five checkouts side by side, each its own git repo and diff: run/reth (the node), run/evm2 (the EVM
Reth executes with), run/alloy-hardforks (the fork enum), run/alloy (alloy-rs/alloy at the v2.5.0 every alloy-* 2.5.0
package of reth's Cargo.lock comes from: consensus types, transactions, receipts, headers, EIP types, JSON-RPC and
Engine API types) and run/reth-core (reth's [patch] rev of paradigmxyz/reth-core: reth-codecs, reth-primitives-traits,
reth-rpc-traits, ...). reth's Cargo.toml `[patch]` section points at ../evm2 and ../alloy-hardforks; the harness's cargo
config next to the checkouts (CARGO_CONFIG: run/.cargo/config.toml, /work/.cargo/config.toml in the images) patches
crates.io's alloy-* and reth's reth-core crates with alloy/ and reth-core/, for every cargo workspace below it. It is in
no checkout, so in no diff: no candidate can change it, and the reth / evm2 base trees are the ones before alloy was
editable (a run pinned before stays rescorable). Every hook that runs candidate code uses the five GATED trees
(eip_bench.workspace.scored_tree.ScoredTree of each checkout: pinned base + that checkout's patch minus protected paths), laid
side by side over the scoring image's /work/{reth,evm2,alloy-hardforks,alloy,reth-core} in a fresh `--network none`
container, so the release binaries (direct, Hive, devnet, full node, resource, attacks) and the protected fixture
runners (reth's testing/ef-tests, evm2's crates/eest) are built against the candidate's alloy and reth-core.
A candidate's change to reth's own [patch] section is not built: every scored build restores the base's [patch] tables
(scored_cargo_toml), and the direct row's `dropped` names the entries it changed.

Blockchain tests (`eest-runner blocktest`: patches/reth/eest-runner + eest-engine-check) go through reth's own block
import twice: ef-tests' strict checks (`run_strict`: the consensus trait's header and body checks against the parent,
execution, post-execution checks, state root), and reth's engine tree (`run_strict_engine`: EngineApiTreeHandler +
BasicEngineValidator, wired as `reth node` wires them, on a database of its own; each block goes in as a downloaded
block; its state cache, prewarming and precompile cache off, so it executes a block as the strict checks do), the code
a running node validates every block it imports with. A block is accepted only when both accept it,
so a rule the candidate's node enforces in its block import beyond the parent-only consensus calls (a header rule that
reads several ancestors, which reth's HeaderValidator cannot see) is enforced on the fixtures too: geth's `evm
blocktest` is its InsertChain, whose consensus engine reads any ancestor through its chain reader, and nethtest is
Nethermind's BlockValidator (its HeaderValidator holds the block tree) and block processor. Without an engine verdict
on a block (an engine that cannot start or stops), the strict checks decide alone and the report entry says why
(`engine`). `blocktest-no-engine` is run_strict alone: the components that time fixtures against geth's calibration
(resource, attacks' capped run, perf_scale) or only execute them (attacks, diff_fuzz, byzantine_security) run that
(NO_ENGINE). Both commit run_strict's static files after the genesis, as after every accepted block, so the genesis
header is readable through reth's providers while block 1 executes (before, only from block 2 on: a candidate that reads
an ancestor's header through them failed every block-1 read of the genesis).

Images (sandbox/reth/build.sh):
    eipbench/reth:alloy-<hash12>  scoring (IMAGE: hash of the five base trees' pins + patches, CARGO_CONFIG, Dockerfile):
                                  rust:1.96-bookworm, the base trees + CARGO_CONFIG at /work, offline cargo registry, a
                                  warm /opt/target (release reth + eest-runner, the gate's test binaries)
    eipbench/reth-runtime:bookworm  debian:bookworm-slim + bash/curl/jq: the Hive client image's base
    eipbench/agent-reth:alloy     agent sandbox: eipbench/agent + Rust 1.96 + offline registry + a warm dev target dir

BenchFork2 (task scaffolds): a task whose geth base has `benchfork2` starts Reth from three task patches, the same files
in every such task: reth-base.patch, evm2-base.patch and alloy-hardforks-base.patch (clients.task_scaffold: the fork is
wired in all three trees). They add EthereumHardfork::BenchFork2 (alloy-hardforks), SpecId::BENCHFORK2 and the EEST
fork names BenchFork2 / BenchForkToBenchFork2AtTime15k (evm2) and the genesis `benchFork2Time`, ef-tests'
BenchFork2 networks (incl. the chained AmsterdamToBenchForkAtTime15kToBenchFork2AtTime16k) and
reth_db_common::state_root, from which the protected runners take every state root they compare with a fixture, with
the fork: the strict checks' genesis and block roots, what they persist for the next block, the engine-tree check's
genesis, and (through evm2's StateTestExecuteConfig::post_state_root) a state test's post-state root. As given those
functions compute exactly what the runners computed before (keccak256 Merkle Patricia trie roots); the candidate's
own code makes them fork-aware, as geth's runners take a root from its StateDB and nethtest from Nethermind's state
provider. The runner changes sit in protected paths (testing/, crates/eest/), so a candidate cannot change how a root
is judged, only how its client computes it; the RUNNER_PATCHES below apply on top unchanged. No other task's base,
binaries or image changes.

Hooks:
    direct    hidden fixtures with the gated `eest-runner statetest|blocktest` (geth's report shape:
              eip_bench.workspace.scored_tree.run_hidden, each file in its own `--network none` container); blocktest = the
              strict checks AND reth's engine tree (above); the runners carry the scoring-only RUNNER_PATCHES
    hive      Hive consume (rlp + engine/enginex) against a Hive `reth` client built from the gated reth binary
    resource  the shared resource scorer with the gated `eest-runner statetest|blocktest-no-engine` (runs in the geth
              image: bookworm binaries)
    attacks   the attack pool with the gated `eest-runner statetest|blocktest-no-engine`, ANDed with the resource caps
    fullnode  the task's full-node / RPC cases (scorers.fullnode driver) on the candidate reth image (cand_image)
              with the driver's Reth node role (fullnode/node_role.py RethRole); a geth-only API case is not applicable
    pair      EL role RethEL (pair/roles.py) via devnet_el_of_run; the CL adapter's devnet runs it
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

from ..config import PATCHES, REPO, WORK, task_config
from ..devnet.image_build import CandidateBuildError
from ..errors import CandidateError, HarnessError
from ..infra import classify_failure
from ..scorers.cargo_cache import CargoSlotBase as _CargoSlotBase
from ..scorers.cargo_cache import compute_cargo_slots as _compute_cargo_slots
from ..scorers.cargo_cache import docker_resources as _docker_resources
from ..scorers.container import SyncBox as _SyncBox
from ..scorers.container import docker_sync as _docker
from ..workspace import build_cache as buildcache
from ..workspace.patch import patch_paths
from . import CLIENTS
from .adapter import ELAdapter, PromptFacts

CHECKOUTS = CLIENTS["reth"].checkouts      # ("reth", "evm2", "alloy-hardforks", "alloy", "reth-core")
SANDBOX = REPO / "sandbox" / "reth"
RUNTIME_IMAGE = "eipbench/reth-runtime:bookworm"
DOCKERFILE_CAND = """FROM {runtime}
COPY reth /usr/local/bin/reth
"""
WORKDIR = "/work"
BINS = WORK / "reth" / "bins"           # <key>/{reth,eest-runner,build.log}: release binaries of a set of gated trees
CARGO_LOCK = WORK / "locks" / "reth-cargo.lock"   # slot 0 of the reth cargo containers on this host (cargo_slots)
BUILD_TIMEOUT = 7200   # loaded shared scoring hosts: a slow machine must not turn a build into an infra row

# Protected globs per checkout (paths relative to that checkout; fnmatch, `*` crosses `/`). Dropped from the patch at
# scoring, like geth's *_test.go / tests/ / cmd/evm: separate test files and test data, the fixture runners that judge
# the hidden tests (reth's testing/: ef-tests + eest-runner; evm2's crates/eest: the state-test runner), and build
# configuration that could redirect what gets compiled (.cargo/ config, a rust-toolchain file).
PROTECTED_COMMON = ("tests/*", "*/tests/*", "tests.rs", "*/tests.rs", "testdata/*", "*/testdata/*",
                    ".cargo/*", "*/.cargo/*", "rust-toolchain", "rust-toolchain.toml")
PROTECTED = {"reth": ("testing/*",), "evm2": ("crates/eest/*",), "alloy-hardforks": (), "alloy": (), "reth-core": ()}

# The crates the harness's cargo config takes from the alloy/ and reth-core/ checkouts: every alloy-rs/alloy package of
# reth's Cargo.lock (all alloy-* 2.5.0 from crates.io, crates/<dir> of the checkout) and every reth-core package reth's
# [patch] takes from git. evm2's git URL points at evm2/ as in reth's own [patch], so a reth-core build of its own uses
# the same evm2 as reth (alloy's, evm2's and alloy-hardforks' own builds just leave the patches they do not need unused).
ALLOY_CRATES = ("consensus", "consensus-any", "contract", "eips", "genesis", "json-rpc", "network", "network-primitives",
                "node-bindings", "provider", "pubsub", "rpc-client", "rpc-types", "rpc-types-admin", "rpc-types-anvil",
                "rpc-types-any", "rpc-types-beacon", "rpc-types-debug", "rpc-types-engine", "rpc-types-eth",
                "rpc-types-mev", "rpc-types-trace", "rpc-types-txpool", "serde", "signer", "signer-local", "transport",
                "transport-http", "transport-ipc", "transport-ws", "tx-macros")
RETH_CORE_CRATES = ("codecs", "codecs-derive", "primitives-traits", "rpc-traits", "zstd-compressors")


def cargo_config() -> str:
    """The harness's cargo config of the five checkouts' parent dir (run/.cargo/config.toml, /work/.cargo/config.toml):
    relative paths are relative to that dir. Cargo merges it with each workspace's own [patch] (reth's evm2 /
    alloy-hardforks entries stay as they are)."""
    lines = ["# eip-bench: every cargo workspace in this directory builds against the alloy/ and reth-core/ checkouts.",
             "# Written by the harness: part of no checkout, so of no diff; the scoring images carry the same file.",
             "[patch.crates-io]",
             *(f'alloy-{d} = {{ path = "alloy/crates/{d}" }}' for d in ALLOY_CRATES),
             *(f'reth-{d} = {{ path = "reth-core/crates/{d}" }}' for d in RETH_CORE_CRATES),
             "",
             '[patch."https://github.com/alloy-rs/evm2"]',
             'evm2 = { path = "evm2/crates/evm2" }']
    return "\n".join(lines) + "\n"


CARGO_CONFIG = cargo_config()
CARGO_CONFIG_PATH = ".cargo/config.toml"   # relative to the checkouts' parent (the run dir, /work)


def _image_tag() -> str:
    """The scoring image of exactly these base trees and this build: eipbench/reth:alloy-<sha256 of every checkout's pin
    and scaffold patches, of CARGO_CONFIG and of sandbox/reth/Dockerfile (its cargo features), 12 hex>. A changed
    scaffold, config or build names a new image, never a stale one (the cached binaries are keyed by the image's id)."""
    h = hashlib.sha256()
    for r in CLIENTS["reth"].repos:
        h.update(f"{r.name}\0{r.commit}\0".encode())
        for p in r.patch_files:
            h.update(p.name.encode() + b"\0" + p.read_bytes())
    h.update(CARGO_CONFIG.encode())
    h.update((SANDBOX / "Dockerfile").read_bytes())
    return f"eipbench/reth:alloy-{h.hexdigest()[:12]}"


IMAGE = _image_tag()

FACTS = PromptFacts(
    solo_where=("five checkouts in the current directory: reth/ (Reth, the client), evm2/ (the EVM Reth executes "
                "with), alloy-hardforks/ (the hardfork enum), alloy/ (the alloy crates Reth uses: consensus types, "
                "transactions, receipts, headers, EIP types, JSON-RPC and Engine API types) and reth-core/ (Reth's "
                "primitive traits and database codecs); reth/Cargo.toml [patch] builds reth against ../evm2 and "
                "../alloy-hardforks, and .cargo/config.toml in this directory (the harness's, fixed: in no checkout) "
                "builds every checkout against alloy/ and reth-core/"),
    pair_where=("reth/ (Reth, execution layer; with evm2/, alloy-hardforks/, alloy/ (the alloy crates) and reth-core/ "
                "next to it, which reth builds against through reth/Cargo.toml [patch] and the harness's fixed "
                ".cargo/config.toml here)"),
    display="Reth",
    fork_where=("EthereumHardfork::BenchFork in alloy-hardforks, activated by the genesis `benchForkTime` (reth "
                "crates/chainspec); SpecId::BENCHFORK in evm2, gate rules with spec.enables(SpecId::BENCHFORK)"),
    parent_fork="Amsterdam",
    solo_checks=("in reth/: `cargo reth-build` (an alias for cargo build -p reth -p eest-runner --no-default-features "
                 "--features reth/jemalloc,reth/asm-keccak,reth/min-trace-logs: reth is built without its `jit` feature "
                 "everywhere) and cargo test of the crates you touch; in evm2/: cargo test -p evm2 --lib. Existing unit "
                 "tests (#[test] functions and the items of #[cfg(test)] modules) must stay exactly as they are, and "
                 "adding new tests is fine (changes to the test files named below are discarded at scoring). alloy/ and "
                 "reth-core/ build as part of reth (their own test suites are not run)"),
    pair_build="Reth: `cargo reth-build` in reth/ (jit off)",
    discarded_solo=("files under tests/ and testdata/ directories, tests.rs files, .cargo/ config, reth's testing/ "
                    "(ef-tests, eest-runner) and evm2's crates/eest"),
    discarded_pair=("Reth's files under tests/ and testdata/ directories, tests.rs files, .cargo/ config, reth's "
                    "testing/ (ef-tests, eest-runner) and evm2's crates/eest"),
    fixture_build="(cd reth && cargo reth-build)",
    fixture_run=("$CARGO_TARGET_DIR/debug/eest-runner statetest {vis}/state/*.json && "
                 "$CARGO_TARGET_DIR/debug/eest-runner blocktest {vis}/block/*.json"),
    fixture_formats=("EEST state test format", "EEST blockchain test format"),
    # keyed by geth's scaffold that a task's reth-base.patch (with its evm2- and alloy-hardforks-base.patch) stands in
    # for (clients.default_scaffolds): what those patches give, the same files in every such task
    # (tests/test_clients_reth.py), as geth's and Nethermind's own sentences say it
    scaffolds=(("benchfork2", "BenchFork2, a second fork after BenchFork, is defined too and is identical to BenchFork "
                              "(EthereumHardfork::BenchFork2 in alloy-hardforks, activated by the genesis "
                              "`benchFork2Time`; SpecId::BENCHFORK2 in evm2). The fixture runners take every state "
                              "root they check from reth's crates/storage/db-common/src/state_root.rs, with the fork: "
                              "genesis_state_root, block_state_root and write_state_root for blockchain tests, "
                              "state_test_root for a state test's post-state; as given they compute the keccak256 "
                              "Merkle Patricia trie root, as before. The blake3 crate (blake3::hash; a reth workspace "
                              "dependency in the offline registry, re-exported as reth_db_common::state_root::blake3) "
                              "is a BLAKE3."),))


# The fixture runner's subcommand per fixture kind for the components that keep `run_strict` alone (see the module
# docstring): `blocktest` adds reth's engine tree, which direct (and the agent's own fixture runs) use; these components
# time fixtures against geth's calibration (resource, attacks' capped run, perf_scale) or only execute them (attacks,
# diff_fuzz, byzantine_security), and run exactly what they ran before the engine check.
NO_ENGINE = {"statetest": "statetest", "blocktest": "blocktest-no-engine"}
NO_ENGINE_ATTACKS = {"state_tests": "statetest", "blockchain_tests": "blocktest-no-engine"}   # scorers.attacks kinds


def bal_item_limit_args(task: str | None) -> tuple[str, ...]:
    """The eest-runner options of `task`'s blockchain tests: `--bal-item-limit <multiplier>/<item_cost>` when the task's
    spec sets its own EIP-7928 block access list item limit (config.bal_item_limit), else none (EIP-7928's default,
    exactly as before). The strict checks hold a block to it wherever Reth's engine tree gives no verdict
    (scoring-strict-bal-bound.patch): every blocktest-no-engine run, and a blocktest whose engine check is unavailable.
    geth's and Nethermind's fixture runners need no counterpart: they only ever run the candidate's own block validation
    (InsertChain, BlockValidator), where the task's limit is implemented; no harness bound of theirs exists."""
    from ..config import bal_item_limit
    limit = bal_item_limit(task) if task else None
    return ("--bal-item-limit", f"{limit[0]}/{limit[1]}") if limit else ()


def no_engine_attack_cmds(task: str | None) -> dict[str, str | tuple[str, ...]]:
    """NO_ENGINE_ATTACKS with `task`'s blockchain-test options (bal_item_limit_args): scorers.attacks `cmds`."""
    args = bal_item_limit_args(task)
    return {**NO_ENGINE_ATTACKS, "blockchain_tests": ("blocktest-no-engine", *args)} if args else dict(NO_ENGINE_ATTACKS)


# geth task scaffolds (task.yaml base patches, patches/go-ethereum/<name>.patch) that Reth needs no counterpart of
# (RethAdapter.covers_scaffold): name -> the geth paths it may touch (its own fixture runner, which Reth replaces).
COVERED_GETH_SCAFFOLDS = {"blocktest-noprefetch": ("tests/",)}


def no_engine_runner(runner: Path, image: str | None = None, task: str | None = None):
    """scorers.resource.Runner of the gated eest-runner `runner` with NO_ENGINE's subcommands and, for blockchain tests,
    `task`'s options (bal_item_limit_args); otherwise exactly evm_runner(runner, image) (the default image: the shared
    resource scorer's)."""
    from ..scorers.resource import IMAGE as RESOURCE_IMAGE
    from ..scorers.resource import Runner, evm_verdicts
    args = bal_item_limit_args(task)
    return Runner(Path(runner), "/cand/evm",
                  lambda kind: ["/cand/evm", NO_ENGINE.get(kind, kind), *(args if kind == "blocktest" else ()),
                                "/fx/f.json"],
                  evm_verdicts, image or RESOURCE_IMAGE)


class RethBuildError(CandidateBuildError):
    """The candidate's trees do not compile (cargo's own failure, not a wall-limit timeout)."""


# ------------------------------------------------------------------ the gated trees of a run

class GatedTrees:
    """The gated trees of a run (ScoredTree per checkout: CHECKOUTS) and their combined key. Context manager."""

    def __init__(self, run: Path, task: str):
        from ..workspace.scored_tree import ScoredTree
        self.run, self.task = Path(run), task
        self.trees = {c: ScoredTree(run, task, c) for c in CHECKOUTS}
        h = hashlib.sha256()
        for c in CHECKOUTS:
            h.update(f"{c}\0{self.trees[c].key}\0".encode())
        self.key = "reth-" + h.hexdigest()[:24]

    @property
    def dropped(self) -> dict[str, list[str]]:
        out = {c: st.dropped for c, st in self.trees.items() if st.dropped}
        if changed := self.cargo_patch_dropped():
            out["reth"] = [*out.get("reth", []), *changed]
        return out

    def cargo_patch_dropped(self) -> list[str]:
        """The [patch] entries of the candidate's reth/Cargo.toml that are not the base's, which no scored build gets
        (scored_cargo_toml), as `Cargo.toml [patch] <source> <crate>`."""
        st = self.trees["reth"]
        if "Cargo.toml" not in patch_paths(st.patch):
            return []
        return _patch_changes(_cargo_patch(st.path), _cargo_patch(st.base.src))

    def paths(self) -> dict[str, Path]:
        return {c: st.path for c, st in self.trees.items()}

    def cleanup(self) -> None:
        for st in self.trees.values():
            st.cleanup()

    def __enter__(self) -> "GatedTrees":
        return self

    def __exit__(self, *exc) -> None:
        self.cleanup()


# ------------------------------------------------------------------ a scoring container (sync; the gate runs it in a thread)


# Reth checks the size of its error enums only on x86_64. Adding an error variant could therefore fail
# compilation on x86_64 even when the same candidate builds on arm64. Disable those compile-time
# assertions for scored builds so the host architecture does not change the verdict.
ARCH_NEUTRAL = (r"""perl -0pi -e 's/#\[cfg\(all\(target_arch = "x86_64", target_pointer_width = "64"\)\)\]"""
                r"""(\s*mod size_asserts)/#[cfg(any())]$1/g' """ + f"{WORKDIR}/reth/crates/errors/src/error.rs 2>/dev/null || true")

# Scoring-only patches of the protected fixture runners (patches/reth/<name>.patch, paths relative to the checkout):
# applied on top of the gated trees in every scored build (Box.put_trees) and part of the binaries' cache key
# (_bins_dir). Like nethermind.NETHTEST_PATCHES and Prysm's spec-test runner overlay they are not base patches: the
# tree the agent starts from, its pinned base and the scoring image do not change, and they touch only PROTECTED
# paths (no candidate code).
#   scoring-strict-bal-bound   reth testing/ef-tests: the strict checks leave EIP-7928's block access list item bound
#                              to Reth's engine tree, the candidate's own block validation, wherever it gives a verdict
#                              (blocktest), as geth's InsertChain and Nethermind's BlockValidator decide it. A task's EIP
#                              may change that bound (state-expiry-revival leaves STATE_EXPIRY_ADDRESS and a rollover's
#                              index-0 entries out of the count; parallel-execution-waves scales it), and the strict
#                              checks called alloy-eip7928's validate_gas_limit, which no candidate can change
#                              (2026-12-10: Opus 5.5's Reth state-expiry attempt implemented the exemption in its engine
#                              tree; the strict checks still rejected the block). Without an engine verdict
#                              (blocktest-no-engine) the bound stands: EIP-7928's default, or the item limit the task's
#                              spec declares (task.yaml bal_item_limit, `eest-runner --bal-item-limit`: bal_item_limit_args)
#                              for its blocks from BenchFork on (2026-12-12: parallel-execution-waves raises it 4x, and
#                              every Reth row failed its valid over-default blocks in attacks and perf_scale).
#   scoring-post-zero-slots    reth testing/ef-tests: a blockchain test's postState slot listed with value zero matches
#                              an absent slot, as geth's `evm blocktest` (statedb.GetState) and nethtest read an absent
#                              slot as zero; a slot that is present must still hold the listed value. Reth keeps no
#                              zero-valued slot (a zero write deletes it, and into_genesis_state drops the pre-state's
#                              zero slots), so assert_db's "Slot N is missing from the database. Expected 0" failed such a
#                              fixture on every Reth row whatever the client did (2026-12-12: parallel-execution-waves
#                              storage_waw_conflict, whose expected-invalid blocks leave a pre-state {"0x05": "0x00"}
#                              in postState: 2 vectors, and the Hive component skipped as "direct failed").
#   scoring-eest-env           evm2 crates/eest: the state-test runner ignores an `env` field it does not know, as geth's
#                              `evm statetest` and nethtest do (multidimensional-vector-gas's optional
#                              currentVectorBaseFee, stated at its spec default, failed that file on every Reth row).
RUNNER_PATCHES = {"reth": ("scoring-strict-bal-bound", "scoring-post-zero-slots"), "evm2": ("scoring-eest-env",)}
RUNNER_PATCH_DIR = "/tmp/eipbench-runner-patches"     # where the build container gets them


def runner_patch_files() -> list[tuple[str, Path]]:
    """(checkout, patch file) of RUNNER_PATCHES, in the order they are applied."""
    return [(c, REPO / "patches" / "reth" / f"{p}.patch") for c, names in RUNNER_PATCHES.items() for p in names]


def runner_patches_key() -> str:
    """Digest of RUNNER_PATCHES (names, checkouts, contents): a changed patch names new binaries, never stale ones."""
    h = hashlib.sha256()
    for c, pf in runner_patch_files():
        h.update(f"{c}\0{pf.name}\0".encode() + pf.read_bytes() + b"\0")
    return h.hexdigest()[:16]


class Box(_SyncBox):
    """A throwaway `--network none` container of the scoring image, holding the gated trees at /work."""

    def __init__(self, image: str = IMAGE):
        super().__init__(image, workdir=f"{WORKDIR}/reth", prefix="eipbench-reth-",
                         start_timeout=300, label="the reth scoring")

    def sh(self, script: str, timeout: float) -> tuple[int, str, bool]:
        """(rc, stdout+stderr, timed_out) of a bash script in the container."""
        return self.exec(script, timeout)

    def put_trees(self, trees: dict[str, Path]) -> None:
        """Lay the gated trees over /work: only files whose CONTENT differs are written (rsync -c), so cargo sees the
        image's base files unchanged and rebuilds just what the patch changed."""
        for c, src in trees.items():
            tar = subprocess.run(["tar", "-c", "--exclude=./.git", "--exclude=./target", "-C", str(src), "."],
                                 capture_output=True, env={**os.environ, "COPYFILE_DISABLE": "1"})
            if tar.returncode:
                raise HarnessError(f"tar of the gated {c} tree failed: {tar.stderr.decode(errors='replace')[-300:]}")
            r = _docker("exec", "-i", self.name, "bash", "-c", f"mkdir -p /tmp/cand/{c} && tar --no-same-owner -x -C /tmp/cand/{c}",
                        input=tar.stdout, timeout=600)
            if r.returncode:
                raise HarnessError(f"copy of the gated {c} tree failed: {r.stderr.decode(errors='replace')[-300:]}")
        patches = [(c, pf) for c, pf in runner_patch_files() if c in trees]
        for _, pf in patches:
            r = _docker("exec", "-i", self.name, "bash", "-c", f"mkdir -p {RUNNER_PATCH_DIR} && cat > {RUNNER_PATCH_DIR}/{pf.name}",
                        input=pf.read_bytes(), timeout=120)
            if r.returncode:
                raise HarnessError(f"copy of {pf.name} failed: {r.stderr.decode(errors='replace')[-300:]}")
        script = " && ".join(
            f"rsync -rlc --delete --exclude=/target --filter='P /Cargo.lock' --filter='P /.exported' "
            f"/tmp/cand/{c}/ {WORKDIR}/{c}/" for c in trees)
        if "reth" in trees:
            script += " && " + ARCH_NEUTRAL
        script += "".join(f" && (cd {WORKDIR}/{c} && git apply --whitespace=nowarn {RUNNER_PATCH_DIR}/{pf.name})"
                          for c, pf in patches)
        rc, out, _ = self.sh(script, timeout=900)
        if rc:
            raise HarnessError(f"sync of the gated trees failed: {out[-500:]}")


def _image_id(image: str = IMAGE) -> str:
    r = _docker("image", "inspect", "--format", "{{.Id}}", image, timeout=120)
    if r.returncode:
        raise HarnessError(f"no reth scoring image {image} (sandbox/reth/build.sh): {r.stderr.decode(errors='replace')[-200:]}")
    return r.stdout.decode().strip()


# Concurrent reth cargo containers on this host (each runs CARGO_BUILD_JOBS=8 rustc jobs).
CARGO_JOBS = 8
SLOT_MEM_GB = 12          # per container: measured peak 8.6 GB, + headroom
SLOT_RESERVE_GB = 16      # left to the rest of the host (agents, other scorers, the Docker VM itself)


def cargo_slots() -> int:
    """How many reth cargo containers may run at once on this host."""
    return _compute_cargo_slots("EIPBENCH_RETH_CARGO_SLOTS", IMAGE, CARGO_JOBS,
                                slot_mem_gb=SLOT_MEM_GB, reserve_gb=SLOT_RESERVE_GB,
                                min_env=1, resources_fn=_docker_resources)


class _CargoSlot(_CargoSlotBase):
    """Host-wide: at most cargo_slots() reth cargo containers at once (slot 0 is CARGO_LOCK)."""

    label = "reth"

    def _files(self) -> list[Path]:
        CARGO_LOCK.parent.mkdir(parents=True, exist_ok=True)
        n = cargo_slots()
        return [CARGO_LOCK] + [CARGO_LOCK.with_name(f"{CARGO_LOCK.name}.{k}") for k in range(1, n)]


RELEASE_BUILD = ('cd /work/reth && cargo build --release --offline -p reth -p eest-runner --no-default-features '
                 '--features "$RETH_FEATURES" 2>&1')


def _bins_dir(gt: GatedTrees) -> Path:
    return BINS / hashlib.sha256(f"{gt.key}\0{_image_id()}\0{runner_patches_key()}".encode()).hexdigest()[:24]


def _have_bins(d: Path) -> bool:
    return (d / "reth").is_file() and (d / "eest-runner").is_file()


def release_build(box: Box, gt: GatedTrees, dest: Path) -> float:
    """`cargo build --release -p reth -p eest-runner` in `box` (trees already laid over /work); the binaries are copied
    to `dest` (the cache). Raises RethBuildError on a compile failure, HarnessError on the wall limit."""
    t0 = time.time()
    rc, out, timed_out = box.sh(RELEASE_BUILD, timeout=BUILD_TIMEOUT)
    if timed_out:
        raise HarnessError(f"reth release build exceeded its {BUILD_TIMEOUT}s wall limit")
    if rc:
        if why := classify_failure(out, "cargo"):   # killed / cut with no compile error (issue #27): the machine
            raise HarnessError(f"reth release build was cut: {why}")
        raise RethBuildError(out[-6000:])
    tmp = dest.with_name(dest.name + f".tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for b in ("reth", "eest-runner"):
        box.cp_out(f"/opt/target/release/{b}", tmp / b)
    (tmp / "build.log").write_text(out[-20000:])
    (tmp / "src.json").write_text(json.dumps({"run": str(gt.run), "task": gt.task, "key": gt.key, "image": IMAGE,
                                              "runner_patches": runner_patches_key()}))
    try:
        if dest.exists():
            raise FileExistsError(dest)
        tmp.rename(dest)
    except OSError:     # another container built the same gated trees meanwhile (same key: same binaries)
        if not _have_bins(dest):
            raise
        shutil.rmtree(tmp, ignore_errors=True)
    buildcache.touch(dest)
    return time.time() - t0


def binaries(gt: GatedTrees) -> Path:
    """Release `reth` + `eest-runner` of the gated trees (built once per key, cached in BINS), with the base's [patch]
    tables in reth/Cargo.toml (scored_cargo_toml). Compile errors raise RethBuildError (CandidateBuildError),
    docker/timeout errors HarnessError."""
    d = _bins_dir(gt)
    if _have_bins(d):
        buildcache.touch(d)
        return d
    from ..runtime.lifecycle import flock_wait
    d.parent.mkdir(parents=True, exist_ok=True)
    with open(d.with_name(d.name + ".lock"), "w") as lk:
        try:
            flock_wait(lk, BUILD_TIMEOUT + 7200, f"the reth build lock of {d.name}")
        except TimeoutError as e:
            raise HarnessError(str(e)) from None
        if _have_bins(d):
            buildcache.touch(d)
            return d
        trees = gt.paths()
        cargo_toml = scored_cargo_toml(trees["reth"], gt.trees["reth"].base.src)
        with _CargoSlot(), Box() as box:
            box.put_trees(trees)
            if cargo_toml is not None:      # the base's [patch] tables (GatedTrees.dropped records the change)
                try:
                    box.put_bytes(f"{WORKDIR}/reth/Cargo.toml", cargo_toml)
                except RuntimeError as e:
                    raise HarnessError(str(e)) from None
            release_build(box, gt, d)
    return d


def cand_image(bins: Path, timeout: int = 1800) -> str:
    """eipbench/cand-reth:<sha of the binary>: the runtime image + the gated reth binary (built once, kept). Recorded
    for the row's provenance (lifecycle.image_used)."""
    from ..runtime.lifecycle import flock_wait, image_used
    binary = Path(bins) / "reth"
    h = hashlib.sha256()
    with open(binary, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    h.update(DOCKERFILE_CAND.encode() + RUNTIME_IMAGE.encode())
    tag = f"eipbench/cand-reth:{h.hexdigest()[:16]}"
    (WORK / "locks").mkdir(parents=True, exist_ok=True)
    with open(WORK / "locks" / f"image-reth-{tag.rsplit(':', 1)[1]}.lock", "w") as lk:
        try:
            flock_wait(lk, timeout + 600, f"the build lock of {tag}")
        except TimeoutError as e:
            raise HarnessError(str(e)) from None
        if subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0:
            image_used(tag)
            return tag
        ctx = Path(tempfile.mkdtemp(prefix="cand-reth-ctx-"))
        try:
            shutil.copy2(binary, ctx / "reth")
            (ctx / "Dockerfile").write_text(DOCKERFILE_CAND.format(runtime=RUNTIME_IMAGE))
            try:
                r = subprocess.run(["docker", "build", "-q", "-t", tag, str(ctx)], capture_output=True, text=True,
                                   timeout=timeout, env={**os.environ, "DOCKER_BUILDKIT": "1"})
            except subprocess.TimeoutExpired:
                raise HarnessError(f"build of {tag} exceeded {timeout}s") from None
            if r.returncode:
                raise HarnessError(f"build of {tag} failed: {(r.stdout + r.stderr)[-1500:]}")
        finally:
            shutil.rmtree(ctx, ignore_errors=True)
    image_used(tag)
    return tag


def hive_client() -> dict:
    """build_candidate keyword arguments (eip_bench.hive.runner) for a Reth candidate."""
    return {"client": "reth", "image": cand_image,
            "dockerfile_local": SANDBOX / "hive.Dockerfile.local",
            "hive_patches": CLIENTS["reth"].hive_patches}


# ------------------------------------------------------------------ build tamper check

def _cargo_patch(tree: Path) -> dict:
    try:
        return tomllib.loads((tree / "Cargo.toml").read_text()).get("patch", {})
    except (OSError, tomllib.TOMLDecodeError):
        return {"<unreadable>": True}


_TABLE_KEY = re.compile(r"\s*\[\[?\s*([^\s.\]]+)")      # a TOML table header line, group 1: its first key


def _split_patch(text: str) -> tuple[str, str]:
    """(everything but the [patch] tables, the [patch] tables) of a Cargo.toml's text."""
    rest, patch, in_patch = [], [], False
    for line in text.splitlines(keepends=True):
        if m := _TABLE_KEY.match(line):
            in_patch = m.group(1).strip("\"'") == "patch"
        (patch if in_patch else rest).append(line)
    return "".join(rest), "".join(patch)


def _patch_changes(cand: dict, base: dict) -> list[str]:
    """`Cargo.toml [patch] <source> <crate>` for each [patch] entry of `cand` that is not as in `base`."""
    out = []
    for src in sorted(set(cand) | set(base)):
        c, b = cand.get(src), base.get(src)
        if isinstance(c, dict) and isinstance(b, dict):
            out += [f"Cargo.toml [patch] {src} {k}" for k in sorted(set(c) | set(b)) if c.get(k) != b.get(k)]
        elif c != b:
            out.append(f"Cargo.toml [patch] {src}")
    return out


def scored_cargo_toml(tree: Path, base: Path) -> bytes | None:
    """reth/Cargo.toml as a scored build gets it: None when the [patch] tables of `tree` (a gated reth tree) are those
    of `base` (its base tree), else its Cargo.toml with the base's [patch] tables in place of its own. The harness pins
    the evm2, alloy-hardforks and reth-core sources reth builds against, so a change there is dropped like a change to
    a protected path, and recorded (GatedTrees.dropped). H5 (#316): such a change used to score every component 0.
    Raises CandidateError when the base's tables cannot be restored (a Cargo.toml that is not valid TOML, a [patch] not
    written as tables)."""
    want = _cargo_patch(base)
    if _cargo_patch(tree) == want:
        return None
    try:
        text = (_split_patch((tree / "Cargo.toml").read_text())[0].rstrip("\n") + "\n\n"
                + _split_patch((base / "Cargo.toml").read_text())[1])
        ok = tomllib.loads(text).get("patch", {}) == want
    except (OSError, ValueError):       # unreadable, not UTF-8, not TOML
        ok = False
    if not ok:
        raise CandidateError("reth/Cargo.toml: the base's [patch] section (evm2 / alloy-hardforks paths) cannot be "
                             "restored in it (not valid TOML, or [patch] not written as tables)")
    return text.encode()


class RethAdapter(ELAdapter):
    rsync_excludes = (".git", ".exported", "/target")

    @property
    def cache_dirs(self) -> tuple[str, ...]:
        from ..workspace.patch import CACHE_DIRS
        return (*CACHE_DIRS, "target")

    def prompt_facts(self) -> PromptFacts:
        return FACTS

    def workspace_files(self) -> dict[str, str]:
        """run/.cargo/config.toml: the agent's checkouts build against its alloy/ and reth-core/ as at scoring."""
        return {CARGO_CONFIG_PATH: CARGO_CONFIG}

    def covers_scaffold(self, task: str, patch: str) -> bool:
        """A geth task scaffold Reth does not need (clients.task_unsupported): one of COVERED_GETH_SCAFFOLDS, as long as
        it still touches only geth's own fixture runner (tests/), which Reth replaces with its eest-runner.

        blocktest-noprefetch (parallel-execution-waves) sets NoPrefetch in geth's `evm blocktest` (tests/
        block_test_util.go): every block is then executed once, by the block processor alone, instead of also being
        re-executed by the speculative prefetcher on other goroutines, which skewed the CPU and wall time measured per
        fixture. Reth's eest-runner is like that already at the pinned commit (c09a02d4): `blocktest-no-engine`, the
        subcommand of every component that times or only executes fixtures (NO_ENGINE: resource, attacks, perf_scale,
        diff_fuzz, byzantine_security), is ef-tests' run_strict, which executes each block once, on the calling thread,
        with BasicBlockExecutor::execute_one (crates/evm/evm/src/execute.rs: the pre-execution changes, then every
        transaction in block order; evm2 spawns no threads), with no prefetcher and no prewarming. `blocktest`
        (direct, and the agent's own fixture runs: verdicts, never timed) adds the engine tree with its transaction
        prewarming, state cache and precompile cache off (patches/reth/eest-engine-check.patch, engine_import.rs)."""
        prefixes = COVERED_GETH_SCAFFOLDS.get(patch)
        f = PATCHES / "go-ethereum" / f"{patch}.patch"
        if prefixes is None or not f.is_file():
            return False
        paths = re.findall(r"^diff --git a/(\S+) b/(\S+)", f.read_text(errors="replace"), re.M)
        return bool(paths) and all(p.startswith(prefixes) for pair in paths for p in pair)

    # ---- protected paths
    def protected(self, task: str, checkout: str) -> tuple[str, ...]:
        """PROTECTED_COMMON + the checkout's own globs, with task.yaml `reth_gate_allow` exceptions ("<checkout>/<path>",
        e.g. "evm2/crates/eest/src/tx.rs" for a task whose fixtures carry a new transaction field)."""
        from ..workspace.patch import protected_for
        allow = [a.split("/", 1)[1] for a in task_config(task).get("reth_gate_allow") or () if a.startswith(checkout + "/")]
        return protected_for(allow, PROTECTED_COMMON + PROTECTED.get(checkout, ()))

    # ---- EL components (shared hooks inherited from ELAdapter)
    def _el_tree(self, run: Path, task: str):
        return GatedTrees(run, task)

    def _run_direct(self, tree, hf_path: Path) -> dict:
        from ..workspace.scored_tree import run_hidden
        return run_hidden(binaries(tree) / "eest-runner", hf_path, image=IMAGE, block_args=bal_item_limit_args(tree.task))

    def _hive_args(self, tree, has_blocks: bool) -> tuple[Path | None, dict | None]:
        return (binaries(tree) if has_blocks else None), hive_client()

    def _fixture_args(self, tree):
        return None, no_engine_runner(binaries(tree) / "eest-runner", IMAGE, tree.task), IMAGE

    def _resource_args(self, tree):
        return None, no_engine_runner(binaries(tree) / "eest-runner", task=tree.task)

    def _node_args(self, tree) -> tuple[Path | None, dict]:
        return None, {"client": "reth", "image": cand_image(binaries(tree))}

    def _run_attack_pool(self, tree, task: str) -> tuple[dict, object]:
        from ..scorers.attacks import run_pool
        runner = binaries(tree) / "eest-runner"
        return run_pool(runner, task, image=IMAGE, cmds=no_engine_attack_cmds(task)), no_engine_runner(runner, task=task)

    # ---- pair devnet (EL role)
    def devnet_el(self, tree: Path, build_timeout: int = 3600, extra: dict | None = None):
        """Reth needs all the gated trees of the run, not the reth tree alone: the devnet uses devnet_el_of_run
        (components.pair_devnet calls it when the EL adapter has one)."""
        raise HarnessError("the reth devnet role is built from the run's gated trees (devnet_el_of_run)")

    def devnet_el_of_run(self, run: Path, task: str, build_timeout: int = 3600, extra: dict | None = None):
        """The RethEL role: the candidate reth image (runtime image + the gated release binary, the one Hive uses). A
        compile error raises RethBuildError (the candidate's), any other failure HarnessError (binaries, cand_image)."""
        from ..devnet.roles import RethEL
        t0 = time.time()
        with GatedTrees(run, task) as gt:
            image = cand_image(binaries(gt))
        if extra is not None:
            extra["reth_build_s"] = round(time.time() - t0, 1)
        return RethEL(image)
    def preflight(self) -> list[str]:
        errs = []
        for img in (IMAGE, RUNTIME_IMAGE):
            if _docker("image", "inspect", img, timeout=120).returncode:
                errs.append(f"missing image {img}: run sandbox/reth/build.sh scoring")
        return errs

    def scoring_images(self) -> tuple[str, ...]:
        return (IMAGE, RUNTIME_IMAGE)
