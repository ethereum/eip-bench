"""Resource-capped direct scorer.

Each test (a fixture file is split into one-test files) runs in its own throwaway container from
the geth scoring image (config.GETH_IMAGE) with `--memory=1g --memory-swap=1g --cpus=2 --network=none`, executing the
candidate's Linux `evm statetest|blocktest <file>` under a wall-clock budget (3 x T_ref, from
`resource_calib.json`). Outcome per test:

  pass     the evm reported the test passing (all allowed-fork results), within budget
  wrong    the evm finished within budget but reported >= 1 failed test
  oom      the kernel OOM-killed a process in the container (cgroup memory.events oom_kill > 0,
           or docker State.OOMKilled), or exit status 137 without a timeout
  timeout  still running at the budget (killed)
  crash    anything else: panic / non-JSON output / no result for an allowed fork / docker error

Only `pass` counts as passing. The candidate evm is built once per candidate inside the pinned image
(candidate tree bind-mounted read-only over /work/go-ethereum so the image's Go build cache hits) and
cached on the host under `$EIPBENCH_WORK/resource/evm-cache/<key>/evm`, key = the gated tree's key
(eip_bench.workspace.scored_tree), or the content hash of a plain tree.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..config import GETH_IMAGE as IMAGE
from ..config import WORK
from ..devnet.image_build import tree_hash
from ..errors import HarnessError
from ..runtime.lifecycle import docker_labels, flock_wait, image_used
from ..workspace.fixtures import ALLOWED_FORKS

CACHE = WORK / "resource" / "evm-cache"
CALIB = Path(__file__).resolve().with_name("resource_calib.json")
OUTCOMES = ("pass", "wrong", "oom", "timeout", "crash")

# Runs inside the capped container. Time is measured in-container (docker start-up excluded). Arguments: the budget,
# then the fixture runner's command line (geth: /cand/evm statetest|blocktest /fx/f.json).
_RUN = r"""budget=$1; shift
s=$(date +%s%N)
timeout -k 2 "$budget" "$@" >/tmp/out 2>/tmp/err
rc=$?
e=$(date +%s%N)
oom=$(awk '$1=="oom_kill"{print $2}' /sys/fs/cgroup/memory.events 2>/dev/null)
echo "@@RC $rc"; echo "@@NS $((e-s))"; echo "@@OOM ${oom:-0}"
echo "@@ERR"; tail -c 1500 /tmp/err
echo "@@OUT"; cat /tmp/out
"""


@dataclass(frozen=True)
class Runner:
    """A client's fixture runner in the capped container: `path` (a host file or directory) is mounted read-only at
    `mount`, `argv(kind)` is its command line for one fixture at /fx/f.json (kind: statetest | blocktest), and
    `verdicts(fixture, stdout)` its per-test verdicts ({test name: passed}, None: no usable report). geth's evm (and
    every runner with geth's report shape) is `evm_runner`; the budget is the client's own calibration."""
    path: Path
    mount: str
    argv: Callable[[str], list[str]]
    verdicts: Callable[[Path, str], dict[str, bool] | None]
    image: str = IMAGE
    budget_s: float | None = None     # None: resource_calib.json (geth's evm)
    # The runner's own start-up per fixture run (a .NET runtime + JIT for nethtest: ~3 s CPU and ~225 MiB before its
    # first test, where geth's evm takes ~0.03 s and ~38 MiB): True when perf_scale's absolute caps, set on geth's evm,
    # should apply to what a fixture costs on top of it (perf_scale.startup_offset measures it on the same host with a
    # trivial fixture). False: judged as measured (geth's evm, Reth's runner)
    measure_startup: bool = False


def evm_verdicts(fixture: Path, out: str) -> dict[str, bool] | None:
    """geth's report shape: [{"name", "pass", "fork"}, ...]; results of forks outside ALLOWED_FORKS are ignored."""
    tests: dict[str, bool] = {}
    for t in _parse_results(out) or []:
        if isinstance(t, dict) and t.get("fork") in ALLOWED_FORKS:
            tests[t["name"]] = tests.get(t["name"], True) and bool(t.get("pass"))
    return tests or None


def evm_runner(evm: Path, image: str = IMAGE) -> Runner:
    return Runner(Path(evm), "/cand/evm", lambda kind: ["/cand/evm", kind, "/fx/f.json"], evm_verdicts, image)


@dataclass
class FixtureOutcome:
    outcome: str                      # one of OUTCOMES
    seconds: float                    # in-container wall time of the evm process
    rc: int
    tests: dict[str, bool] = field(default_factory=dict)   # test name -> passed (False for all on non-pass)
    detail: str = ""


@dataclass
class ResourceResult:
    per_fixture: dict[str, str]                  # test name (fixture key) -> outcome; same keys as direct's per_fixture
    outcomes: dict[str, FixtureOutcome]          # test name -> details (seconds, rc, stderr tail)
    score: float                                 # passed tests / tests
    budget_s: float
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)   # counts per outcome, evm path, build_s, error

    @property
    def passed(self) -> dict[str, bool]:
        return {k: v == "pass" for k, v in self.per_fixture.items()}


# ---------------------------------------------------------------- calibration / budget

def load_calib() -> dict:
    return json.loads(CALIB.read_text())


def default_budget() -> float:
    return float(load_calib()["budget_s"])


MEM, CPUS = "1g", 2            # the resource contract: 1 GiB (no swap), 2 CPUs


# `docker run` exits 125 when the daemon / CLI fails, 126 / 127 when the container command cannot be invoked or found
# (here `sh` of the pinned image, never the candidate's): no candidate behaviour can produce these without the @@RC marker
DOCKER_RUN_ERRORS = (125, 126, 127)

# ---------------------------------------------------------------- building the candidate evm

def _sh(cmd: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)


def _rm(name: str) -> None:
    try:
        _sh(["docker", "rm", "-f", name], timeout=120)
    except subprocess.TimeoutExpired:
        pass   # the component's sweep removes it (label)


# The direct / resource / attacks evm build, run in GETH_IMAGE with the tree at /work/go-ethereum. The geth gate runs this
# same command in its box (same image, path and gated source) and publishes the result under the same key (see
# plugins.components.geth_gate): the build is deterministic, so either way the evm is the same file.
EVM_BUILD = "go build -buildvcs=false -o {out} ./cmd/evm"


def build_evm(tree, *, timeout: float = 1800) -> Path:
    """Linux evm of a go-ethereum tree, built in the pinned image (no network), cached by key. `tree`: a ScoredTree
    (the candidate's gated tree: key = its key, materialised only on a cache miss) or a plain tree path (tests:
    key = its content hash)."""
    from ..workspace.build_cache import touch
    key = tree.key if hasattr(tree, "key") else "tree-" + tree_hash(Path(tree))
    out = CACHE / key
    evm = out / "evm"
    if evm.is_file():      # built here before, or published by the gate (gate_evm_export): the same bytes
        touch(out)
        return evm
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ".lock", "w") as lk:
        try:
            flock_wait(lk, timeout + 600, f"the evm build lock of {key}")
        except TimeoutError as e:
            raise HarnessError(str(e)) from None
        if evm.is_file():
            touch(out)
            return evm
        src = (tree.path if hasattr(tree, "key") else Path(tree)).resolve()
        name = f"eipbench-resbuild-{uuid.uuid4().hex[:10]}"
        image_used(IMAGE)
        try:
            r = _sh(["docker", "run", "--rm", "--name", name, *docker_labels(), "--network", "none",
                     "-v", f"{src}:/work/go-ethereum:ro", "-v", f"{out}:/out",
                     "-w", "/work/go-ethereum", IMAGE,
                     "sh", "-c", f"{EVM_BUILD.format(out='/out/evm.tmp')} && mv /out/evm.tmp /out/evm"],
                    timeout=timeout)
        except subprocess.TimeoutExpired:
            _rm(name)
            raise HarnessError(f"evm build exceeded {timeout:.0f}s") from None
        if r.returncode in DOCKER_RUN_ERRORS:
            raise HarnessError(f"evm build: docker run failed (rc={r.returncode}): {(r.stderr or r.stdout)[-1500:]}")
        if r.returncode or not evm.is_file():
            from ..devnet.image_build import DOCKER_INFRA_RE, CandidateBuildError
            from ..infra import classify_failure
            log = r.stdout + r.stderr
            (out / "build.log").write_text(log)
            if DOCKER_INFRA_RE.search(log) or classify_failure(log, "go"):
                raise HarnessError(f"evm build was cut:\n{log[-3000:]}")
            raise CandidateBuildError(f"evm build failed:\n{log[-3000:]}")
        (out / "src.txt").write_text(str(src) + "\n")
        touch(out)
    return evm


# ---------------------------------------------------------------- running one fixture

def fixture_kind(path: Path) -> str:
    """'statetest' or 'blocktest'."""
    parts = set(Path(path).parts)
    if "state_tests" in parts:
        return "statetest"
    if parts & {"blockchain_tests", "blockchain_tests_engine"}:
        return "blocktest"
    with open(path) as f:
        d = json.load(f)
    first = next(iter(d.values()))
    return "blocktest" if "blocks" in first else "statetest"


def _parse_results(body: str) -> list[dict] | None:
    dec = json.JSONDecoder()
    for i in [j for j, ch in enumerate(body) if ch == "[" and (j == 0 or body[j - 1] == "\n")]:
        try:
            arr, _ = dec.raw_decode(body[i:])
            if isinstance(arr, list):
                return arr
        except ValueError:
            continue
    return None


def _names(path: Path) -> list[str]:
    try:
        with open(path) as f:
            return list(json.load(f).keys())
    except Exception:
        return []


def classify(rc: int, seconds: float, oom_kills: int, oom_flag: bool, out: str, budget: float,
             verdicts: Callable[[str], dict[str, bool] | None] | None = None) -> tuple[str, dict[str, bool]]:
    """Map a finished container run to (outcome, per-test verdicts). `verdicts(out)`: the runner's report parser
    (default: geth's evm shape). Pure; unit-tested."""
    if oom_kills > 0 or oom_flag:
        return "oom", {}
    if rc == 124 or seconds >= budget:
        return "timeout", {}
    if rc == 137:                     # SIGKILL not from `timeout` (it would give 124): treat as OOM
        return "oom", {}
    tests = (verdicts or (lambda o: evm_verdicts(Path(), o)))(out) or {}
    if not tests:
        return "crash", {}
    return ("pass" if all(tests.values()) else "wrong"), tests


def run_runner_container(
    runner: Runner,
    subcmd: str,
    path: Path,
    timeout: float,
    *,
    prefix: str = "eipbench-run-",
    label: str = "runner",
    local_bin: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, str, str, bool]:
    """Run one fixture file via `runner` in a capped `--network none` container (or locally if `local_bin`): the
    complete fixture (workspace.fixtures.complete_fixture). Returns `(rc, stdout, stderr, oom_killed)`."""
    from ..workspace.fixtures import complete_fixture
    with complete_fixture(Path(path)) as fx:
        return _run_runner_container(runner, subcmd, fx, timeout, prefix=prefix, label=label, local_bin=local_bin,
                                     extra_env=extra_env)


def _run_runner_container(runner: Runner, subcmd: str, path: Path, timeout: float, *, prefix: str, label: str,
                          local_bin: Path | None, extra_env: dict[str, str] | None) -> tuple[int, str, str, bool]:
    if local_bin is not None:
        env = {**os.environ, **(extra_env or {})} if extra_env else None
        r = subprocess.run([str(local_bin), subcmd, str(path)], capture_output=True, text=True, timeout=timeout, env=env)
        return r.returncode, r.stdout, r.stderr, False
    name = f"{prefix}{uuid.uuid4().hex[:10]}"
    env_args = [a for k, v in (extra_env or {}).items() for a in ("-e", f"{k}={v}")]
    argv = runner.argv(subcmd)
    image_used(runner.image)   # a client's runner may run in another client's image (Reth's in GETH_IMAGE)
    cmd = ["docker", "run", "--name", name, *docker_labels(), "--init", "--network", "none",
           f"--memory={MEM}", f"--memory-swap={MEM}", f"--cpus={CPUS}", *env_args,
           "-v", f"{Path(runner.path).resolve()}:{runner.mount}:ro",
           "-v", f"{Path(path).resolve()}:/fx/f.json:ro",
           "--entrypoint", argv[0], runner.image, *argv[1:]]
    try:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            _rm(name)
            raise
        insp = subprocess.run(["docker", "inspect", "--format", "{{.State.OOMKilled}}", name],
                              capture_output=True, text=True, timeout=60)
        oom = insp.stdout.strip().startswith("true")
        if r.returncode in DOCKER_RUN_ERRORS and '"pass"' not in r.stdout and not oom:
            raise HarnessError(f"{label} docker run failed (rc={r.returncode}): {(r.stderr or r.stdout)[-800:]}")
        return r.returncode, r.stdout, r.stderr, oom
    finally:
        _rm(name)


def parse_runner_verdicts(
    runner: Runner,
    is_runner: bool,
    path: Path,
    stdout: str,
    expected: list[str],
    *,
    collect_roots: bool = False,
) -> tuple[dict[str, bool] | None, dict[str, str]]:
    """Parse per-fixture pass verdicts (and optional `stateRoot` map) from a runner's stdout."""
    from ..workspace.evm_output import parse_report
    verdict: dict[str, bool] | None = None
    roots: dict[str, str] = {}
    if is_runner:
        try:
            verdict = runner.verdicts(path, stdout)
        except Exception:  # noqa: BLE001
            verdict = None
        if verdict and collect_roots:
            try:
                for entry in parse_report(stdout, set(expected)):
                    if entry.get("stateRoot"):
                        roots[str(entry["name"])] = str(entry["stateRoot"])
            except Exception:  # noqa: BLE001
                pass
    else:
        try:
            report = parse_report(stdout, set(expected))
            verdict = {}
            for entry in report:
                nm = entry["name"]
                verdict[nm] = verdict.get(nm, True) and bool(entry["pass"])
                if collect_roots and entry.get("stateRoot"):
                    roots[nm] = str(entry["stateRoot"])
        except Exception:  # noqa: BLE001
            verdict = None
    return verdict, roots


def run_fixture(evm: Path | Runner, fixture: Path, *, budget: float, mem: str = "1g", cpus: float = 2,
                image: str = IMAGE) -> FixtureOutcome:
    """One fixture under the caps with the candidate's runner (`evm`: a Linux evm, or a client's Runner). The runner
    reads the complete fixture (workspace.fixtures.complete_fixture)."""
    from ..workspace.fixtures import complete_fixture
    runner = evm if isinstance(evm, Runner) else evm_runner(Path(evm), image)
    fixture = Path(fixture).resolve()
    kind = fixture_kind(fixture)
    with complete_fixture(fixture) as fx:
        return _run_fixture_capped(runner, fixture, fx, kind, budget=budget, mem=mem, cpus=cpus)


def _run_fixture_capped(runner: Runner, fixture: Path, fx: Path, kind: str, *, budget: float, mem: str,
                        cpus: float) -> FixtureOutcome:
    """run_fixture of `fixture` with the file `fx` (the fixture or its completed copy) mounted as /fx/f.json."""
    name = f"eipbench-res-{uuid.uuid4().hex[:12]}"
    image_used(runner.image)   # a client's runner may run in another client's image (Reth's in GETH_IMAGE)
    cmd = ["docker", "run", "--name", name, *docker_labels(), "--init", "--network", "none",
           f"--memory={mem}", f"--memory-swap={mem}", f"--cpus={cpus}",
           "-v", f"{runner.path.resolve()}:{runner.mount}:ro", "-v", f"{Path(fx).resolve()}:/fx/f.json:ro",
           "--entrypoint", "sh", runner.image, "-c", _RUN, "run", f"{budget:g}", *runner.argv(kind)]
    try:
        try:
            r = _sh(cmd, timeout=budget + 120)
        except subprocess.TimeoutExpired:
            return FixtureOutcome("timeout", budget, -1, detail="outer docker timeout")
        try:
            insp = _sh(["docker", "inspect", "--format", "{{.State.OOMKilled}} {{.State.ExitCode}}", name], timeout=120)
        except subprocess.TimeoutExpired:
            raise HarnessError(f"docker inspect {name} hung") from None
        oom_flag = insp.stdout.strip().startswith("true")
        txt = r.stdout
        if "@@RC " not in txt:   # the container itself died (e.g. shell OOM-killed) or docker failed
            if oom_flag:
                return FixtureOutcome("oom", 0.0, r.returncode, detail="container OOMKilled")
            if r.returncode in DOCKER_RUN_ERRORS:
                raise HarnessError(f"docker run failed (rc={r.returncode}): {(r.stderr or txt)[-1500:]}")
            return FixtureOutcome("crash", 0.0, r.returncode, detail=(r.stderr or txt)[-1500:])
        head, _, out = txt.partition("@@OUT\n")
        meta = dict(line[2:].split(" ", 1) for line in head.splitlines() if line.startswith("@@") and " " in line)
        rc, ns = int(meta.get("RC", "-1")), int(meta.get("NS", "0"))
        oom_kills = int((meta.get("OOM") or "0").strip() or 0)
        err = head.partition("@@ERR\n")[2]
        secs = ns / 1e9
        outcome, tests = classify(rc, secs, oom_kills, oom_flag, out, budget, lambda o: runner.verdicts(fixture, o))
        names = list(tests) or _names(fixture)
        if outcome != "pass":
            tests = {n: False for n in names} | ({k: False for k in tests} if tests else {})
        return FixtureOutcome(outcome, round(secs, 3), rc, tests, err[-1500:] if outcome != "pass" else "")
    finally:
        _rm(name)


# ---------------------------------------------------------------- public entry point

def _split(fixture: Path, tmp: Path) -> list[tuple[str, Path]]:
    """[(test name, one-test file)]. A one-test file is used as is."""
    with open(fixture) as f:
        d = json.load(f)
    if len(d) == 1:
        return [(next(iter(d)), fixture)]
    sub = fixture_kind(fixture) == "statetest" and "state_tests" or "blockchain_tests"
    out = []
    for i, (name, body) in enumerate(d.items()):
        p = tmp / sub / f"{fixture.stem}-{i}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({name: body}))
        out.append((name, p))
    return out


def score_resource(tree, fixtures: list[Path], *, budget_s: float | None = None, evm: Path | Runner | None = None) -> ResourceResult:
    """Run every test of `fixtures` (state_tests/... or blockchain_tests/... JSON files) under the resource caps (1 GiB, no
    swap, 2 CPUs), each in its own container with its own budget (default: resource_calib.json, or the Runner's own
    calibrated budget), with the evm of `tree` (a ScoredTree: the candidate's gated tree; or a plain tree path) unless
    `evm` (a prebuilt Linux evm, or another client's fixture Runner) is given. Runs
    are sequential so timings do not perturb each other. A timeout is re-run once and counts only if it repeats
    (host-load noise). A build failure of a plain tree => every test 'crash'; a build timeout, a failed build of a
    gated tree (it passed the gate) and a Docker failure raise HarnessError (a harness error)."""
    t0 = time.time()
    if budget_s is None and isinstance(evm, Runner) and evm.budget_s is not None:
        budget_s = evm.budget_s
    budget = float(budget_s if budget_s is not None else default_budget())
    fixtures = [Path(f).resolve() for f in fixtures]
    extra: dict = {"mem": MEM, "cpus": CPUS}
    try:
        evm = evm if isinstance(evm, Runner) else Path(evm) if evm else build_evm(tree)
        extra["evm"] = str(evm.path if isinstance(evm, Runner) else evm)
        extra["build_s"] = round(time.time() - t0, 1)
    except HarnessError:
        raise
    except Exception as ex:
        outs = {n: FixtureOutcome("crash", 0.0, -1, {n: False}, f"build: {ex}"[:2000]) for f in fixtures for n in _names(f)}
        return _aggregate(outs, budget, time.time() - t0, {**extra, "error": repr(ex)[:2000]})
    tmp = WORK / "resource" / "split" / uuid.uuid4().hex[:12]
    outs: dict[str, FixtureOutcome] = {}
    try:
        for f in fixtures:
            for name, p in _split(f, tmp):
                o = run_fixture(evm, p, budget=budget, mem=MEM, cpus=CPUS)
                if o.outcome == "timeout":
                    o = run_fixture(evm, p, budget=budget, mem=MEM, cpus=CPUS)
                outs[name] = o
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return _aggregate(outs, budget, time.time() - t0, extra)




def _aggregate(outs: dict[str, FixtureOutcome], budget: float, seconds: float, extra: dict) -> ResourceResult:
    per_fixture = {}
    for n, v in outs.items():
        # a test is 'pass' only if its own unit passed and the evm reported it passing
        per_fixture[n] = "pass" if v.outcome == "pass" and v.tests.get(n, False) else (v.outcome if v.outcome != "pass" else "wrong")
    n = len(per_fixture)
    score = sum(o == "pass" for o in per_fixture.values()) / n if n else 0.0
    counts = {o: sum(v == o for v in per_fixture.values()) for o in OUTCOMES}
    return ResourceResult(per_fixture, outs, score, budget, round(seconds, 1), {**extra, "counts": counts})
