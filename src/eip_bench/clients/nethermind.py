"""Nethermind (NethermindEth/nethermind, C#/.NET): an EL client adapter.

Images (sandbox/nethermind/, see its build scripts):
    eipbench/nethermind:<pin12>-<recipe12>
                                         scoring image (build.sh): .NET SDK 10.0.300 (pinned digest) with the client's
                                         generic base tree at /work/nethermind (pin + benchfork + nethtest-strict), the
                                         offline NuGet package set (offline-nuget.sh) and a Release pre-build of Runner +
                                         nethtest; the tag hashes what it is built from (SCORE_IMAGE)
    eipbench/agent-nethermind:latest     agent sandbox (build-agent.sh): eipbench/agent + the same SDK + the same offline
                                         NuGet package set (offline-nuget.sh, the one list of both images)
    eipbench/cand-nethermind:<key>       a candidate's node (Dockerfile.cand, FROM the scoring image, no network),
                                         content-addressed by tree like the geth candidate image; Hive's client image is
                                         built on top of it (hive.Dockerfile.local)

Hooks:
    direct    hidden state + blockchain fixtures with the GATED tree's own nethtest (its harness is protected, so the
              eip-bench strict checks of nethtest-strict.patch always apply, plus the scoring-only NETHTEST_PATCHES), in
              `--network none` containers; one file at a time through `nethtest --stdin` (one .NET start-up per shard, a
              crash or hang fails only its file)
    hive      Hive consume (rlp + engine/enginex) with Hive's nethermind client definition + patches/hive/nethermind
    devnet_el the pair devnet's EL role (pair/roles.py: NethermindEL on the candidate image); `pair` is the
              CL adapter's generic one
    fullnode  the task's full-node / RPC cases (scorers.fullnode driver) on the candidate image with the driver's
              Nethermind node role (fullnode/node_role.py); a case needing a geth-only API is not applicable (unscored)
    resource  the resource fixtures with the gated nethtest under the shared caps (scorers.resource Runner) and
              Nethermind's own calibrated budget (resource_calib.nethermind.json)
    attacks   the attack pool with the gated nethtest, ANDed with the resource-capped run
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from ..config import PATCHES, WORK
from ..errors import CandidateError, HarnessError
from ..infra import classify_failure
from . import CLIENTS
from .adapter import ELAdapter, PromptFacts

SANDBOX = Path(__file__).resolve().parents[3] / "sandbox" / "nethermind"
PIN = CLIENTS["nethermind"].repo.commit


def _score_image_tag() -> str:
    """The scoring image of exactly this base and this build: eipbench/nethermind:<pin12>-<sha256 of the generic base's
    id (the pin and its scaffold patches), sandbox/nethermind/Dockerfile and offline-nuget.sh (the offline NuGet package
    set, the agent image's too), 12 hex>. A changed scaffold, build or package set names a new image, never a stale one
    (as Reth's does): a host scores Nethermind only once it has built the image of the tree it runs (preflight,
    image_id), so its offline builds have every package the agents had."""
    from ..workspace.base_trees import export_id
    repo = CLIENTS["nethermind"].repo
    h = hashlib.sha256(export_id(repo.commit, repo.patch_files).encode())
    for f in (SANDBOX / "Dockerfile", SANDBOX / "offline-nuget.sh"):
        h.update(b"\0" + f.name.encode() + b"\0" + f.read_bytes())
    return f"eipbench/nethermind:{PIN[:12]}-{h.hexdigest()[:12]}"


SCORE_IMAGE = _score_image_tag()
AGENT_IMAGE = "eipbench/agent-nethermind:latest"
WORKDIR = "/work/nethermind"
SRC = "src/Nethermind"

# Kept for PromptFacts.solo_checks (prompt invariance).
GATE_TESTS = ("Nethermind.Specs.Test", "Nethermind.Core.Test", "Nethermind.Evm.Test", "Nethermind.TxPool.Test",
              "Nethermind.Consensus.Test", "Nethermind.Blockchain.Test", "Nethermind.State.Test")
BUILD_TIMEOUT = 7200          # docker exec wall limits: over them is the machine, never the candidate (HarnessError)

# The gate drops these from the agent's patch (fnmatch, '*' crosses '/'), and every scored tree is built without them:
# the test projects and their helpers, the EEST harness and the fixture runner that score the candidate
# (Ethereum.Test.Base, nethtest), the ethereum/tests submodule, and the build/test configuration that could switch tests
# off or change how they run (Directory.Build.*, central package versions, SDK pin, NuGet sources, solutions).
PROTECTED = ("*.Test/*", "*Test.Runner/*", "*.Test.Analyzers*", "*.IntegrationTests/*", "*/Ethereum.Test.Base/*",
             "src/tests/*", "*Directory.Build.props", "*Directory.Build.targets", "*Directory.Packages.props",
             "*global.json", "*nuget.config", "*NuGet.config", "*NuGet.Config", "*.slnx", "*.sln", "*.slnf",
             "*.runsettings", "*testconfig.json", "*tests.props", ".dockerignore")
# Test-project files a correct implementation may have to touch: OverridableReleaseSpec implements IReleaseSpec, so a
# task that adds an IReleaseSpec member cannot build the test projects without its pass-through.
ALLOW = (f"{SRC}/Nethermind.Specs.Test/OverridableReleaseSpec.cs",)
CACHE_DIRS_EXTRA = ("artifacts", f"{SRC}/artifacts", f"{SRC}/TestResults", "TestResults", ".nuget", ".dotnet")

NETHTEST_CACHE = WORK / "direct" / "nethtest-cache"
# CPUs of the nethtest build container. dotnet build (MSBuild) starts one worker node per CPU it sees, so an uncapped
# build took all 32 cores of a scoring host, and two or three at once held it at 2-3 load per CPU.
# .NET honours the container's CPU quota (Environment.ProcessorCount), so MSBuild runs this many nodes; the build output
# is the same. Reth / Lighthouse cargo builds are held to CARGO_BUILD_JOBS=8 the same way.
NETHTEST_BUILD_CPUS = os.environ.get("EIPBENCH_NETHTEST_BUILD_CPUS", "8")
# Scoring-only patches of the protected fixture harness (patches/nethermind/<name>.patch, Ethereum.Test.Base / nethtest):
# applied on top of the gated tree to every nethtest the harness builds (the gate's staged copy, build_nethtest) and part
# of its cache key (nethtest_key). Like Prysm's spec-test runner patches (scorers.cl_spectest.cl_overlay) they are not
# base patches: the tree the agent starts from, its id pinned at attempt start (scored_tree.Base) and the candidate node
# image do not change, and no gate test project references Ethereum.Test.Base (only Nethermind.Test.Runner does).
#   nethtest-blockhash   state tests see BLOCKHASH(n) = keccak256(decimal n) for the 256 most recent blocks, the
#                        convention of geth's and revm's state-test runners the hidden fixtures are filled with
#   nethtest-statetest-header
#                        the state-test runner accepts the header it builds from the test's env (no field a task's
#                        EIP adds to the header): a candidate validator requiring that field after the fork rejected
#                        the block and skipped the transaction (2026-12-09, protocol-scheduled-transactions: state
#                        0/37 on every Nethermind row); the client's transaction / body / blob checks still run
NETHTEST_PATCHES = ("nethtest-blockhash", "nethtest-statetest-header")
NETHTEST_PATCH_DIR = "/tmp/eipbench-nethtest-patches"     # where the gate box / build container gets them
# geth task scaffolds (task.yaml base patches, patches/go-ethereum/<name>.patch) Nethermind needs no counterpart of
# (NethermindAdapter.covers_scaffold): name -> the geth paths it may touch (geth's own fixture runner, which nethtest
# replaces). The BenchFork2 scaffold is not one: its tasks carry a nethermind-base.patch.
COVERED_GETH_SCAFFOLDS = {"blocktest-noprefetch": ("tests/",)}
FIXTURE_TIMEOUT = 600          # s without a finished file: that file fails (hang), the rest continue
SHARDS = 4                     # parallel nethtest processes per fixture kind
KINDS = ("state", "block")
NETHTEST_FLAGS = {"state": ("--stateTest", "-n"), "block": ("-b",)}

FACTS = PromptFacts(
    solo_where="a Nethermind checkout (the current directory)",
    pair_where="nethermind/ (Nethermind, execution layer; C#/.NET 10, sources under nethermind/src/Nethermind/)",
    display="Nethermind",
    fork_where="src/Nethermind/Nethermind.Specs/Forks/27_BenchFork.cs, a NamedReleaseSpec on Amsterdam that sets "
               "IReleaseSpec.IsBenchForkEnabled; genesis key benchForkTime / chainspec benchForkTransitionTimestamp. "
               "A new IReleaseSpec member also needs its implementations in ReleaseSpec, ReleaseSpecDecorator and "
               "Nethermind.Specs.Test/OverridableReleaseSpec.cs, the one test-project file kept at scoring",
    parent_fork="Amsterdam",
    solo_checks="dotnet build of src/Nethermind/Nethermind.Runner must succeed and the existing tests of "
                + ", ".join(GATE_TESTS) + " must still pass; builds are offline (NuGet packages are pre-restored)",
    pair_build="Nethermind: cd nethermind/src/Nethermind && dotnet build Nethermind.Runner -c Release",
    discarded_solo="the test projects (*.Test/ and *Test.Runner/ directories), Ethereum.Test.Base/, "
                   "Nethermind.Test.Runner/ (nethtest, which builds a state test's transaction from the fixture's "
                   "txbytes with the client's own transaction decoder), src/tests/, Directory.Build.*, "
                   "Directory.Packages.props, global.json, nuget.config and solution files",
    discarded_pair="Nethermind's test projects, Ethereum.Test.Base/, Nethermind.Test.Runner/ (nethtest, which builds a "
                   "state test's transaction from the fixture's txbytes with the client's own transaction decoder) and "
                   "build configuration",
    fixture_build=f"dotnet build {SRC}/Nethermind.Test.Runner -c Release -o /tmp/nethtest",
    fixture_run="/tmp/nethtest/nethtest --stateTest -n -j -i {vis}/state; /tmp/nethtest/nethtest -b -j -i {vis}/block",
    fixture_formats=("EEST state test format, nethtest --stateTest", "EEST blockchain test format, nethtest -b"),
    # keyed by geth's scaffold that a task's nethermind-base.patch stands in for (clients.default_scaffolds): what that
    # patch gives, the same file in every such task (tests/test_clients_nethermind.py), as geth's own sentence says it
    scaffolds=(("benchfork2", "BenchFork2, a second fork after BenchFork, is defined too and is identical to BenchFork "
                              f"({SRC}/Nethermind.Specs/Forks/28_BenchFork2.cs, IReleaseSpec.IsBenchFork2Enabled; "
                              "genesis key benchFork2Time / chainspec benchFork2TransitionTimestamp), and "
                              "Nethermind.Core.Crypto.Blake3Hasher (Blake3Hasher.Hash) is a pure-C# BLAKE3."),))



def _direct_memory() -> str:
    """The direct runner's container memory cap (eip_bench.workspace.scored_tree.DIRECT_MEMORY; imported lazily as the
    rest of this module does)."""
    from ..workspace.scored_tree import DIRECT_MEMORY
    return DIRECT_MEMORY

def generic_base() -> Path:
    """The client's generic base tree (pin + scaffold patches, no task patch): what the scoring image holds."""
    from .source import export_repo
    repo = CLIENTS["nethermind"].repo
    return export_repo(repo, list(repo.patch_files))


def _docker(*args: str, timeout: float = 300, **kw) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout, **kw)
    except subprocess.TimeoutExpired:
        raise HarnessError(f"docker {args[0]} exceeded {timeout:.0f}s") from None


def image_id(image: str = SCORE_IMAGE) -> str:
    r = _docker("image", "inspect", "--format", "{{.Id}}", image, timeout=120)
    if r.returncode:
        raise HarnessError(f"no Nethermind scoring image {image} (sandbox/nethermind/build.sh): {r.stderr.strip()[-300:]}")
    return r.stdout.strip()


# ------------------------------------------------------------------ patch safety & nethtest build

_SYNC = (f"rsync -rc --delete --exclude=/.git --exclude=/.exported --exclude=/artifacts --exclude=/{SRC}/artifacts "
         f"--exclude=/{SRC}/TestResults")

_MSBUILD_EXTS = (".csproj", ".props", ".targets", ".slnx", ".sln")
_MSBUILD_EXEC = re.compile(r"<\s*(?:Exec|UsingTask|Target)\b", re.I)


def _forbidden_msbuild_edits(patch: bytes, protected: tuple[str, ...]) -> list[str]:
    """Reject candidate edits that add MSBuild command-execution hooks (`<Exec>`, `<UsingTask>`, `<Target>`)
    to non-protected project/build files."""
    from ..workspace.patch import _is_protected, patch_paths
    out: list[str] = []
    cur = ""
    skip = True
    for raw in patch.decode(errors="replace").splitlines():
        if raw.startswith("diff --git "):
            ps = patch_paths(raw.encode())
            cur = ps[-1] if ps else ""
            skip = not cur.lower().endswith(_MSBUILD_EXTS) or any(_is_protected(p, protected) for p in ps)
            continue
        if raw.startswith("+++ "):
            ps = patch_paths(raw.encode())
            if ps:
                cur = ps[-1]
                skip = not cur.lower().endswith(_MSBUILD_EXTS) or any(_is_protected(p, protected) for p in ps)
            continue
        if skip or not raw.startswith("+") or raw.startswith("+++"):
            continue
        if _MSBUILD_EXEC.search(raw[1:]):
            out.append(f"{cur}: forbidden MSBuild execution tag: {raw[1:].strip()[:100]!r}")
    return out


def nethtest_patches() -> list[Path]:
    """The scoring-only patches of nethtest's harness (NETHTEST_PATCHES), in the order they are applied."""
    return [PATCHES / "nethermind" / f"{p}.patch" for p in NETHTEST_PATCHES]


def nethtest_key(st) -> str:
    """The NETHTEST_CACHE entry of the gated tree `st`: its key + the id of the scoring patches, so a nethtest built
    without them (or with an older version of them) is never reused."""
    h = hashlib.sha256()
    for pf in nethtest_patches():
        h.update(pf.name.encode() + b"\0" + pf.read_bytes())
    return f"{st.key}-{h.hexdigest()[:12]}"


def _apply_nethtest_patches_sh() -> str:
    """Shell that applies the scoring patches, already copied to NETHTEST_PATCH_DIR, to the tree at WORKDIR."""
    return " && ".join(f"git -C {WORKDIR} apply --whitespace=nowarn {NETHTEST_PATCH_DIR}/{pf.name}"
                       for pf in nethtest_patches()) or "true"


def build_nethtest(st, timeout: float = BUILD_TIMEOUT) -> Path:
    """nethtest of the gated tree `st` (a ScoredTree of checkout nethermind) with the scoring patches (NETHTEST_PATCHES),
    built in a `--network none` container of the scoring image (incremental over its prebuilt base) and cached under
    $EIPBENCH_WORK/direct/nethtest-cache/<nethtest_key>/nethtest/. Compile errors raise CandidateBuildError;
    docker/infrastructure errors raise ScoredTreeError."""
    from ..devnet.image_build import DOCKER_INFRA_RE, CandidateBuildError
    from ..runtime.lifecycle import docker_labels, flock_wait
    from ..workspace.build_cache import touch
    from ..workspace.scored_tree import ScoredTreeError
    out = NETHTEST_CACHE / nethtest_key(st)
    dest = out / "nethtest"
    if (dest / "nethtest").is_file():
        touch(out)
        return dest
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ".lock", "w") as lk:
        try:
            flock_wait(lk, timeout + 600, f"the nethtest build lock of {st.key}")
        except TimeoutError as e:
            raise ScoredTreeError(str(e)) from None
        if (dest / "nethtest").is_file():
            return dest
        name = f"eipbench-nethtest-{uuid.uuid4().hex[:10]}"
        r = _docker("run", "-d", "--init", "--network", "none", "--cpus", NETHTEST_BUILD_CPUS, "--name", name,
                    *docker_labels(), "-v", f"{st.path}:/cand:ro", "-w", WORKDIR, SCORE_IMAGE, "sleep", "infinity",
                    timeout=300)
        if r.returncode:
            raise ScoredTreeError(f"cannot start the nethtest build container: {r.stderr[-500:]}")
        try:
            patches = nethtest_patches()
            for args in (("exec", name, "mkdir", "-p", NETHTEST_PATCH_DIR),
                         *(("cp", str(pf), f"{name}:{NETHTEST_PATCH_DIR}/{pf.name}") for pf in patches)):
                c = _docker(*args, timeout=120)
                if c.returncode:
                    raise ScoredTreeError(f"cannot copy the nethtest scoring patches into {name}: {c.stderr[-500:]}")
            script = (f"set -e; {_SYNC} /cand/ {WORKDIR}/; cd {WORKDIR}; {_apply_nethtest_patches_sh()}; "
                      f"dotnet build {SRC}/Nethermind.Test.Runner -c Release 2>&1 | tail -40; "
                      f"rm -rf /out && mkdir -p /out && cp -a {SRC}/artifacts/bin/Nethermind.Test.Runner/release /out/nethtest")
            b = _docker("exec", name, "bash", "-c", "set -o pipefail; " + script, timeout=timeout)
            if b.returncode or not b.stdout:
                log = b.stdout + b.stderr
                (out / "build.log").write_text(log)
                if DOCKER_INFRA_RE.search(log) or classify_failure(log, "dotnet"):
                    raise ScoredTreeError(f"gated nethtest build was cut: {log[-1500:]}")
                raise CandidateBuildError(f"gated nethtest build failed: {log[-1500:]}")
            tmp = out / f"nethtest.tmp{uuid.uuid4().hex[:6]}"
            c = _docker("cp", f"{name}:/out/nethtest", str(tmp), timeout=600)
            if c.returncode or not (tmp / "nethtest").is_file():
                shutil.rmtree(tmp, ignore_errors=True)
                raise ScoredTreeError(f"docker cp of the gated nethtest failed: {c.stderr[-500:]}")
            tmp.rename(dest)
            (out / "src.json").write_text(json.dumps({"run": str(st.run), "base": st.base.ident, "dropped": st.dropped,
                                                      "patches": [pf.name for pf in patches]}))
        finally:
            _docker("rm", "-f", name, timeout=120)
    return dest


_SUFFIX = re.compile(r"_d\d+g\d+v\d+_$")


def nethtest_name(key: str, state: bool) -> str:
    """nethtest's result name for the fixture key `key` (protected Ethereum.Test.Base, JsonToEthereumTest
    GetNameAndCategory + Convert): backslashes read as '/', the part after `.py::` when the key has one (else the whole
    key), and for a state test only its last '/' segment (Path.GetFileName), to which nethtest appends
    `_d<i>g<j>v<k>_`.

    2026-12-10: the harness took the part after the first `::` for both kinds, so a state-test key without `.py::`
    (every diff_fuzz corpus case, `diff_fuzz/<bucket>/case_0000`, reported as `case_0000_d0g0v0_`) or with a '/' or '\\'
    after it (enshrined-zkevm-attesters' security cases) never matched: the whole report was rejected and every case of
    the file failed (diff_fuzz 0.11-0.13 on every Nethermind row of eof-structured-bytecode, riscv-native-vm,
    state-expiry-revival: their state buckets 0, only the blockchain buckets passed)."""
    key = key.replace("\\", "/")
    i = key.find(".py::")
    name = key if i < 0 else key[i + 5:]
    return name.rsplit("/", 1)[-1] if state else name


def norm(name: str) -> str:
    """A result name of nethtest's report without the state-test suffix `_d<i>g<j>v<k>_`: nethtest_name of its key."""
    return _SUFFIX.sub("", name)


def _next_report(buf: str, pos: int, final: bool) -> tuple[list | None, int, bool]:
    """(report, new pos, need more data) for the next JSON array of result objects in `buf` at or after `pos`. A report
    starts at the beginning of the output, a line or right after the previous report; other text is skipped."""
    dec = json.JSONDecoder()
    while True:
        i = buf.find("[", pos)
        if i < 0:
            return None, len(buf) if final else pos, not final
        if i == 0 or buf[i - 1] in "\n]":
            try:
                x, end = dec.raw_decode(buf, i)
            except ValueError:
                if not final:
                    return None, pos, True       # possibly a partial report: wait for more output
                pos = i + 1
                continue
            if isinstance(x, list) and all(isinstance(t, dict) and "name" in t and "pass" in t for t in x):
                return x, end, False
        pos = i + 1


def _run_shard(nethtest: Path, kind: str, fx_dir: Path, files: list[Path], timeout: float) -> dict[Path, list | None]:
    """{file: nethtest report or None (crash, hang, no report)} of `files`, fed to `nethtest --stdin` one per line in a
    `--network none` container with only the binary and the fixture dir mounted read-only. A process that dies or
    stalls for `timeout` s on a file is replaced by a new one for the remaining files; that file has no report."""
    from ..runtime.lifecycle import docker_labels
    res: dict[Path, list | None] = {}
    todo = list(files)
    while todo:
        name = f"eipbench-direct-nm-{uuid.uuid4().hex[:10]}"
        cmd = ["docker", "run", "-i", "--rm", "--init", "--network", "none",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "512",
               "--memory", _direct_memory(), "--memory-swap", _direct_memory(),
               "--name", name, *docker_labels(),
               "-v", f"{nethtest.resolve()}:/cand/nethtest:ro", "-v", f"{fx_dir.resolve()}:/fx:ro",
               "--entrypoint", "/cand/nethtest/nethtest", SCORE_IMAGE, *NETHTEST_FLAGS[kind], "-j", "--stdin"]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        chunks: list[bytes] = []
        done = threading.Event()

        def reader(stream=p.stdout, buf_chunks=chunks, finished=done):
            for b in iter(lambda: stream.read1(65536), b""):
                buf_chunks.append(b)
            finished.set()
        threading.Thread(target=reader, daemon=True).start()
        try:
            p.stdin.write(("".join(f"/fx/{f.name}\n" for f in todo) + "\n").encode())
            p.stdin.close()
        except OSError:
            pass
        idx, pos, last = 0, 0, time.time()
        while idx < len(todo):
            final = done.is_set()
            buf = b"".join(chunks).decode(errors="replace")
            rep, pos, more = _next_report(buf, pos, final)
            if rep is not None:
                res[todo[idx]] = rep
                idx, last = idx + 1, time.time()
                continue
            if final:
                break
            if time.time() - last > timeout:
                break
            time.sleep(0.2)
        if p.poll() is None:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=120)
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    pass
        if p.returncode in (125, 126, 127) and idx == 0:
            raise HarnessError(f"direct: docker run of nethtest failed (rc={p.returncode})")
        if idx < len(todo):
            res[todo[idx]] = None          # the file that crashed or stalled the process
        todo = todo[idx + 1:]
    return res


def judge(f: Path, report: list | None, state: bool | None = None) -> list[tuple[str, bool]]:
    """Verdict per fixture of file `f`, run by nethtest as state tests (`state`; None: the kind scorers.resource
    fixture_kind gives the file, the one its runner command line uses): EVERY fixture key of the file is in the result
    (the denominator is the file). A report is accepted only if each entry carries nethtest's name of a fixture of the
    file (nethtest_name) and no raw name repeats more often than fixture keys share it; then a fixture passes iff it has
    at least one result and all its results pass (keys nethtest names alike share one verdict: all their results must
    pass). No / a rejected report fails the whole file."""
    from collections import Counter

    from ..workspace.evm_output import fixture_names
    if state is None:
        from ..scorers.resource import fixture_kind
        state = fixture_kind(Path(f)) == "statetest"
    expected = sorted(fixture_names(f))
    by_name: dict[str, list[str]] = {}
    for n in expected:
        by_name.setdefault(nethtest_name(n, state), []).append(n)
    if report is None:
        return [(n, False) for n in expected]
    if any(not isinstance(t["name"], str) or norm(t["name"]) not in by_name for t in report) or \
            any(c > len(by_name[norm(r)]) for r, c in Counter(t["name"] for t in report).items()):
        return [(n, False) for n in expected]
    verdict: dict[str, bool] = {}
    for t in report:
        k = norm(t["name"])
        verdict[k] = verdict.get(k, True) and t["pass"] is True
    return [(n, verdict.get(nethtest_name(n, state), False)) for n in expected]


def run_hidden(nethtest: Path, hidden: Path, timeout: float = FIXTURE_TIMEOUT) -> dict:
    """{hidden_pass, hidden_total, by_kind, failed} of `nethtest` on hidden/{state,block}/*.json (geth's shape)."""
    from concurrent.futures import ThreadPoolExecutor

    from ..workspace.fixtures import complete_dir
    out: list[tuple[str, str, str, bool]] = []
    for k in KINDS:
        files = sorted((Path(hidden) / k).glob("*.json"))
        if not files:
            continue
        reports: dict[str, list | None] = {}
        with complete_dir(Path(hidden) / k, files) as kdir:     # the complete fixtures (workspace.fixtures)
            run = [kdir / f.name for f in files]
            shards = [run[i::SHARDS] for i in range(min(SHARDS, len(run)))]
            with ThreadPoolExecutor(len(shards)) as ex:
                for r in ex.map(lambda fs: _run_shard(nethtest, k, kdir, fs, timeout), shards):
                    reports.update({p.name: rep for p, rep in r.items()})
        for f in files:
            out += [(k, f.stem.split(".")[0], n, ok) for n, ok in judge(f, reports.get(f.name), k == "state")]
    ok = sum(o for *_, o in out)
    return {"hidden_pass": ok, "hidden_total": len(out),
            "by_kind": {k: [sum(o for kk, *_, o in out if kk == k), sum(1 for kk, *_ in out if kk == k)] for k in KINDS},
            "failed": sorted({g for _, g, _, o in out if not o})}


# ------------------------------------------------------------------ resource / attacks with nethtest

RESOURCE_CALIB = Path(__file__).resolve().parents[1] / "scorers" / "resource_calib.nethermind.json"
POOL_KIND = {"state_tests": "state", "blockchain_tests": "block"}


def resource_budget() -> float:
    """Nethermind's resource budget: factor x T_ref of the stock nethtest on the geth calibration's reference set under
    the same caps (resource_calib.nethermind.json; geth's own budget, resource_calib.json, is geth-evm time)."""
    return float(json.loads(RESOURCE_CALIB.read_text())["budget_s"])


def nethtest_argv(kind: str) -> list[str]:
    """nethtest's command line for one fixture file at /fx/f.json (kind: statetest | blocktest)."""
    return ["/cand/nethtest/nethtest", *NETHTEST_FLAGS["state" if kind == "statetest" else "block"], "-j", "-i", "/fx/f.json"]


def nethtest_verdicts(fixture: Path, out: str) -> dict[str, bool] | None:
    """{fixture key: passed} of nethtest's JSON report for `fixture` (judge: every key of the file, a report naming
    anything else or repeating a name fails the file); None without a report."""
    rep, _, _ = _next_report(out, 0, True)
    return None if rep is None else dict(judge(Path(fixture), rep))


def resource_runner(nethtest: Path, budget_s: float | None = None):
    """The resource scorer's Runner of a gated nethtest (in the scoring image, the .NET runtime it was built for)."""
    from ..scorers.resource import Runner
    return Runner(Path(nethtest), "/cand/nethtest", nethtest_argv, nethtest_verdicts, SCORE_IMAGE,
                  resource_budget() if budget_s is None else budget_s, measure_startup=True)


def run_pool(nethtest: Path, task: str, timeout: float = FIXTURE_TIMEOUT) -> dict[str, dict[str, dict]]:
    """{group: {fixture name: {"pass", "error"}}} of `nethtest` over the task's whole attack pool (scorers.attacks
    pool_files), one `--network none` container per file. A crash / hang / rejected report fails every fixture of
    the file."""
    from ..scorers.attacks import pool_files
    from ..workspace.fixtures import complete_dir
    res: dict[str, dict[str, dict]] = {}
    for g, kind, f in pool_files(task):
        with complete_dir(f.parent, [f]) as d:                  # the complete fixture (workspace.fixtures)
            rep = _run_shard(nethtest, POOL_KIND[kind], d, [d / f.name], timeout).get(d / f.name)
        state = POOL_KIND[kind] == "state"
        errs = {norm(str(t["name"])): str(t.get("error") or "") for t in rep or [] if isinstance(t, dict) and not t.get("pass")}
        for n, ok in judge(f, rep, state):
            res.setdefault(g, {})[n] = {"pass": ok, "error": "" if ok else (errs.get(nethtest_name(n, state)) or
                                                                           ("crash / hang / no report" if rep is None else "failed"))[:300]}
    return res


# ------------------------------------------------------------------ candidate image (Hive)

def ensure_image(src: Path, timeout: int = 3600) -> str:
    """eipbench/cand-nethermind:<key> of the tree `src` (Dockerfile.cand: built FROM the scoring image with no network,
    published Runner on the pinned aspnet runtime). key = hash of the tree + Dockerfile + scoring image id; an existing
    tag is reused. CandidateBuildError when the tree does not build, HarnessError for everything else. The image is
    recorded for the row's provenance (lifecycle.image_used)."""
    from ..devnet.image_build import build_failure, image_exists, tree_hash
    from ..runtime.lifecycle import flock_wait, image_used
    dockerfile = SANDBOX / "Dockerfile.cand"
    ctx = Path(tempfile.mkdtemp(prefix="cand-nethermind-ctx-"))
    try:
        r = subprocess.run(["rsync", "-a", "--delete", "--exclude=.git", "--exclude=/.exported", "--exclude=/artifacts",
                            f"--exclude=/{SRC}/artifacts", f"--exclude=/{SRC}/TestResults", f"{src}/", f"{ctx}/src/"],
                           capture_output=True, text=True, timeout=1800)
        if r.returncode:
            raise HarnessError(f"rsync {src}: {r.stderr[-1000:]}")
        key = hashlib.sha256((tree_hash(ctx) + hashlib.sha256(dockerfile.read_bytes()).hexdigest() + image_id())
                             .encode()).hexdigest()[:16]
        tag = f"eipbench/cand-nethermind:{key}"
        (WORK / "locks").mkdir(parents=True, exist_ok=True)
        with open(WORK / "locks" / f"image-nethermind-{key}.lock", "w") as lk:
            try:
                flock_wait(lk, timeout + 600, f"the build lock of {tag}")
            except TimeoutError as e:
                raise HarnessError(str(e)) from None
            if image_exists(tag):
                image_used(tag)
                return tag
            try:
                # --progress=plain, not -q: -q leaves the steps' own output out of the log, and build_failure needs it
                # to tell a compile error from a step that failed for the machine (12 rows had hive / fullnode / rpc
                # scored 0 for an apt-get "exit code: 100" or a BuildKit frontend pull)
                b = subprocess.run(["docker", "build", "--progress=plain", "--build-arg", f"BASE={SCORE_IMAGE}", "-f",
                                    str(dockerfile), "-t", tag, str(ctx)], capture_output=True, text=True, timeout=timeout,
                                   env={**os.environ, "DOCKER_BUILDKIT": "1"})
            except subprocess.TimeoutExpired:
                raise HarnessError(f"build of {tag} exceeded {timeout}s") from None
            if b.returncode:
                raise build_failure(tag, b.stdout + b.stderr, "dotnet")
        image_used(tag)
        return tag
    finally:
        shutil.rmtree(ctx, ignore_errors=True)


def hive_client() -> dict:
    """build_candidate keyword arguments (eip_bench.hive.runner) for a Nethermind candidate."""
    return {"client": "nethermind", "image": ensure_image,
            "dockerfile_local": SANDBOX / "hive.Dockerfile.local",
            "hive_patches": CLIENTS["nethermind"].hive_patches}


# ------------------------------------------------------------------ the adapter

class NethermindAdapter(ELAdapter):
    rsync_excludes = (".git", ".exported", "/artifacts", f"/{SRC}/artifacts", f"/{SRC}/TestResults")

    @property
    def cache_dirs(self) -> tuple[str, ...]:
        from ..workspace.patch import CACHE_DIRS
        return (*CACHE_DIRS, *CACHE_DIRS_EXTRA)

    def prompt_facts(self) -> PromptFacts:
        return FACTS

    def covers_scaffold(self, task: str, patch: str) -> bool:
        """A geth task scaffold Nethermind does not need (clients.task_unsupported): one of COVERED_GETH_SCAFFOLDS, as long
        as it still touches only geth's own fixture runner (tests/), which nethtest replaces.

        blocktest-noprefetch (parallel-execution-waves) makes geth's block-test runner (tests/block_test_util.go) set
        NoPrefetch, so a fixture's CPU and wall time measure the block processor alone: the speculative prefetcher
        would re-execute the block's transactions on other goroutines. nethtest -b (build_nethtest, run_hidden, the
        resource Runner) never pre-warms. At the pin (src/Nethermind/ of NethermindEth/nethermind 1a93184688a4):
          - Ethereum.Test.Base/BlockchainTestBase.cs:151-152 (RunTest) sets PreWarmStateConcurrency = 0 and
            PreWarming = PreWarmMode.None on the test's config provider before its container is built (line 197);
          - Nethermind.Init/Modules/NethermindModule.cs:62 hands that config to PrewarmerModule, which registers the
            block pre-warmer (BlockCachePreWarmer, the counterpart of geth's prefetcher: it runs the block's
            transactions speculatively on other threads) and the mempool pre-warmer only when PreWarming is not None
            (Nethermind.Init/Modules/PrewarmerModule.cs:28-41, 55, 88);
          - so BranchProcessor gets no pre-warmer and starts no pre-warm task
            (Nethermind.Consensus/Processing/BranchProcessor.cs:27, 96, 122, 268-269).
        Nor does nethtest -b take the BAL-parallel path: a block decoded from a fixture's RLP carries no block-level
        access list (Nethermind.Serialization.Rlp/BlockDecoder.cs:69; an engine payload does), so
        BlockAccessListManager.PrepareForProcessing leaves ParallelExecutionEnabled off
        (Nethermind.Consensus/Processing/BlockAccessListManager.cs:134-141) and the block runs once, sequentially.
        Ethereum.Test.Base is protected, so a candidate cannot change this in the scored nethtest. Checked on 2026-12-11
        with a nethtest instrumented at these points, on 104 BenchFork and AmsterdamToBenchForkAtTime15k block tests:
        no pre-warmer constructed, none passed to BranchProcessor (204 branches), BAL-parallel execution off for every
        block."""
        prefixes = COVERED_GETH_SCAFFOLDS.get(patch)
        f = PATCHES / "go-ethereum" / f"{patch}.patch"
        if prefixes is None or not f.is_file():
            return False
        paths = re.findall(r"^diff --git a/(\S+) b/(\S+)", f.read_text(errors="replace"), re.M)
        return bool(paths) and all(p.startswith(prefixes) for pair in paths for p in pair)

    def protected(self, task: str, checkout: str) -> tuple[str, ...]:
        from ..workspace.patch import protected_for
        return protected_for((*ALLOW, *self.gate_allow(task)), PROTECTED)

    def check_patch(self, patch: bytes, protected: tuple[str, ...]) -> None:
        if bad_build := _forbidden_msbuild_edits(patch, protected):
            raise CandidateError("patch adds forbidden MSBuild hooks: " + "; ".join(bad_build[:3]))

    def _run_direct(self, tree, hf_path: Path) -> dict:
        from ..workspace.scored_tree import wait_container_ready
        image_id()
        nethtest = build_nethtest(tree)
        wait_container_ready(SCORE_IMAGE, nethtest, "/cand/nethtest")   # the daemon, before any fixture runs
        return run_hidden(nethtest, hf_path)

    def _hive_args(self, tree, has_blocks: bool) -> tuple[Path | None, dict | None]:
        return tree.path, hive_client()

    def _fixture_args(self, tree):
        image_id()
        return None, resource_runner(build_nethtest(tree)), None

    def _cand_image(self, src: Path, build_timeout: int = 3600) -> str:
        return ensure_image(src, build_timeout)

    def _node_args(self, tree) -> tuple[Path | None, dict]:
        return None, {"client": "nethermind", "image": self._cand_image(tree.path)}

    def _run_attack_pool(self, tree, task: str) -> tuple[dict, object]:
        image_id()
        nt = build_nethtest(tree)
        return run_pool(nt, task), resource_runner(nt)

    def devnet_el(self, tree: Path, build_timeout: int = 3600, extra: dict | None = None):
        """The devnet EL role of the gated tree `tree`."""
        from ..devnet.roles import NethermindEL
        t0 = time.time()
        image = self._cand_image(tree, build_timeout)
        if extra is not None:
            extra["nethermind_build_s"] = round(time.time() - t0, 1)
        return NethermindEL(image)

    def preflight(self) -> list[str]:
        problems = []
        for img in (SCORE_IMAGE,):
            if _docker("image", "inspect", img, timeout=120).returncode:
                problems.append(f"no Nethermind scoring image {img}: run sandbox/nethermind/build.sh")
        return problems

    def scoring_images(self) -> tuple[str, ...]:
        return (SCORE_IMAGE,)
