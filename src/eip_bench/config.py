"""Paths and task metadata: the one place the harness reads them from.

REPO  the harness checkout (src/, patches/, vendor/).
TASKS verified dataset cache, tasks/<suite>/<layer>/<bucket>/<name>/: suite "eip" (implement a synthetic EIP), layer el | cl | cross, bucket
      small | medium | large. A task's name is its directory name; the path gives its suite and bucket.
WORK  the work dir: hidden fixtures and vectors, runs, caches, logs (env EIPBENCH_WORK, default ~/eip-bench-work).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("EIPBENCH_WORK", Path.home() / "eip-bench-work"))
PIN = Path(__file__).with_name("dataset.lock.json")


def dataset_root(pin: dict) -> Path:
    # Some verifiers import from a sibling src/. Do not share installations across harness checkouts.
    key = hashlib.sha256(f"{REPO}\0{pin['revision']}".encode()).hexdigest()
    return WORK / "datasets" / key


DATASET = dataset_root(json.loads(PIN.read_bytes()))


def tasks_root(root: Path) -> Path:
    """Task directory of a staged or installed dataset."""
    return root / "tasks"


TASKS = tasks_root(DATASET)
TESTSET_LOCK = TASKS / "testset.lock.json"   # the frozen test set: its version and what it pins per task (runtime.provenance)
PATCHES = REPO / "patches"          # patches/<repo>/<name>.patch, applied on top of a task's base commit
CACHE = Path("~/.cache/eipbench-pair").expanduser()   # exported trees, images
SPEC_CACHE = WORK / "spec-trees"
SPEC_PATCHES = DATASET / "spec-patches"
# The old shared EEST checkout also provides the Python environment for the scoring drivers.
DEFAULT_EEST = "b90d3bf5bd7792e9e85ac43071e0c29bf47aa4e6"
SPECS = SPEC_CACHE / "execution-specs" / DEFAULT_EEST
SPECS_PY = SPECS / ".venv" / "bin" / "python"

# Scoring images use pinned upstream commits. Task workspaces add their scaffold patches.
GETH_PIN = "aa1f2fcf512988eb8890d9352e601b898d6fdb2c"
GETH_IMAGE = f"eipbench/geth:{GETH_PIN[:12]}"
PRYSM_PIN = "4ccffee97f3c5938c70b2cba64629484d09fc094"
PRYSM_IMAGE = f"eipbench/prysm:{PRYSM_PIN[:12]}"
PRYSM_CL_IMAGE = f"eipbench/prysm-cl:{PRYSM_PIN[:12]}"
# Hive is upstream too (vendor/hive = ethereum/hive at HIVE_PIN) plus patches/hive/eip-bench.patch (BenchFork timestamps in
# the go-ethereum client definition, client memory cap, the hiveproxy image's base images pinned by digest: Hive embeds
# that Dockerfile and builds the image at every dev-server start). sandbox/build-hive.sh builds the hive binary from
# that tree, as $EIPBENCH_WORK/bin/<the tree's name> (base_trees.hive_tree, hive.runner.hive_bin).
HIVE_PIN = "e1ad81006c63555915e05a121df3e68953fa9138"
HIVE_PATCHES = ("eip-bench",)


LAYERS = {"el": ("el",), "cl": ("cl",), "cross": ("el", "cl")}
BUCKETS = ("small", "medium", "large")


def content_hash(root: Path) -> str:
    """Commit to names, contents and executable bits, including files outside the scoring lock."""
    digest = hashlib.sha256()
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"expected a dataset directory at {root}")
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"symlink in dataset: {p}")
        if p.is_dir():
            continue
        if not p.is_file():
            raise ValueError(f"invalid dataset file: {p}")
        digest.update(p.relative_to(root).as_posix().encode() + b"\0")
        digest.update(bytes([bool(p.stat().st_mode & 0o111)]))
        digest.update(hashlib.sha256(p.read_bytes()).digest())
    return digest.hexdigest()


def revision(tasks: Path, patches: Path) -> str:
    return hashlib.sha256((content_hash(tasks) + content_hash(patches)).encode()).hexdigest()


def verify_install(root: Path, pin: dict) -> None:
    if root.is_symlink() or not (root / ".dataset").is_file():
        raise FileNotFoundError("install the pinned dataset with python -m eip_bench dataset --dataset DIR")
    if ((root / ".dataset").read_text() != pin["revision"] or (root / "src").resolve() != REPO / "src"
            or revision(tasks_root(root), root / "spec-patches") != pin["revision"]):
        raise ValueError(f"dataset integrity check failed at {root}")


@lru_cache(maxsize=1)
def require_dataset() -> None:
    """Validate the installed bytes once per process, including workers started without the CLI."""
    verify_install(DATASET, json.loads(PIN.read_bytes()))
    # Dynamic verifier imports must leave the verified directory unchanged.
    sys.dont_write_bytecode = True


def authoring_source(source: Path) -> None:
    """For the two maintenance scripts only, before importing any consumers of these paths."""
    global TASKS, TESTSET_LOCK, SPEC_PATCHES
    if source.resolve().is_relative_to(REPO) or not tasks_root(source).is_dir():
        raise ValueError("use a separate private source directory containing tasks/")
    TASKS = tasks_root(source)
    TESTSET_LOCK = TASKS / "testset.lock.json"
    SPEC_PATCHES = source / "spec-patches"
    _index.cache_clear()


@lru_cache(maxsize=None)
def _index() -> dict[str, Path]:
    if TASKS == tasks_root(DATASET):
        require_dataset()
    return task_index(TASKS)


def task_index(root: Path) -> dict[str, Path]:
    """Index either the running task set or a dataset being checked before installation."""
    dirs: dict[str, Path] = {}
    for y in sorted(root.glob("*/*/*/*/task.yaml")):
        if y.parent.name in dirs:
            raise ValueError(f"two tasks named {y.parent.name!r}: {dirs[y.parent.name]} and {y.parent}")
        dirs[y.parent.name] = y.parent
    return dirs


def task_name(task: str) -> str:
    """`task` when it names a task (ValueError otherwise)."""
    if task in _index():
        return task
    raise ValueError(f"unknown task {task!r}")


def task_dir(task: str) -> Path:
    """tasks/<suite>/<layer>/<bucket>/<name> of a task."""
    return _index()[task_name(task)]


def task_path(task: str) -> str:
    """'eip/el/small/access-list-cap': the task's path under tasks/."""
    return task_dir(task).relative_to(TASKS).as_posix()


def task_suite(task: str) -> str:
    """The benchmark the task belongs to ("eip")."""
    return task_dir(task).relative_to(TASKS).parts[0]


def task_bucket(task: str) -> str:
    """small, medium or large: the task's bucket directory."""
    return task_dir(task).relative_to(TASKS).parts[2]


@lru_cache(maxsize=None)
def _task_yaml(path: str) -> dict:
    import yaml
    p = Path(path)
    return (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}


# task.yaml keys no task may set: the agent's container limits are one for every agent (AGENT_LIMITS, #322), and a
# task.yaml that still sets one is refused rather than silently ignored.
RETIRED_TASK_YAML = ("agent_cpus", "agent_memory")


def task_config(task: str) -> dict:
    """<task dir>/task.yaml, parsed once ({} when absent). Callers must not mutate it. A task.yaml that sets a key of
    RETIRED_TASK_YAML is a ValueError, for every caller."""
    cfg = _task_yaml(str(task_dir(task) / "task.yaml"))
    if retired := [k for k in RETIRED_TASK_YAML if k in cfg]:
        raise ValueError(f"{task}: task.yaml sets {' and '.join(retired)}, which no task may set: every agent gets the "
                         "same container limits (config.AGENT_LIMITS, #322). Remove them.")
    return cfg


def task_layers(task: str) -> tuple[str, ...]:
    """("el",), ("cl",) or ("el", "cl"): the clients the task changes."""
    return tuple(task_config(task).get("layers") or ("el",))


def agent_timeout(task: str, default: int = 10800) -> int:
    """Agent wall limit in seconds: task.yaml `agent_timeout_s`, else `default` (3 h for every bucket)."""
    return int(task_config(task).get("agent_timeout_s") or default)


# The agent container's limits, one for every agent (#322): the same CPUs (docker --cpus) and memory (--memory, also
# --memory-swap: no swap) for every client, client pair, layer, bucket, task and model, so that agents are compared on
# equal resources across clients. It is what the heaviest agent needs, Nethermind + Lighthouse on a CL or cross-layer
# task, whose agent builds both clients: 8 CPUs, the jobs of the harness's own Reth, Lighthouse and nethtest builds
# (at 2 CPUs the compile and test minutes of a Medium task were geth 5.0, Nethermind 14.5, Reth 23.2, Prysm 15.0 and
# Lighthouse 36.2), and 56g, Nethermind's 32g plus Lighthouse's 24g (what one client leaves running stays beside the
# other's build, and the published rows recorded out-of-memory kills below those: Nethermind's in 5% of its Large EL
# rows at 24g, none at 32g). Until #322 the retired ops scripts set 2 to 8 CPUs and 8g to 32g by bucket and by model.
# Nothing else sets an agent's limits: no task.yaml may (RETIRED_TASK_YAML), and an environment override is refused in
# strict mode (runtime.agent_sandbox.attempt_limits).
AGENT_LIMITS = {"cpus": "8", "memory": "56g"}
_MEMORY = re.compile(r"(\d+(?:\.\d+)?) ?([kmgtp]?)i?b?", re.I)   # docker's sizes: 512m, 24g, 24GiB, 1073741824


def limit_value(key: str, value) -> float | None:
    """An agent container limit as a number (`cpus`: CPUs, `memory`: bytes), None unless docker takes it and an agent
    can work in it: a positive CPU count (`8`, `1.5`), a docker memory size of at least 1 GiB (`24g`, `24GiB`,
    `1536m`: docker reads a bare `24` as 24 bytes)."""
    if isinstance(value, bool):
        return None
    if key == "cpus":
        try:
            n = float(str(value).strip())
        except ValueError:
            return None
        return n if 0 < n < float("inf") else None
    m = _MEMORY.fullmatch(str(value).strip())
    n = float(m[1]) * 1024 ** " kmgtp".index(m[2].lower() or " ") if m else 0
    return n if n >= 2**30 else None


def eest_tree(task: str) -> str:
    """Pinned EEST tree used by Hive. Many tasks use the driver's default reference."""
    return task_config(task).get("eest_tree", DEFAULT_EEST)


def pyspec_tree(task: str) -> str | None:
    """Pinned consensus-specs tree for pair_cl_states_valid_per_pyspec."""
    return task_config(task).get("pyspec_tree")


def task_tests(task: str) -> dict[str, int]:
    """<task dir>/tests.json: score component -> its fixed number of hidden tests (the denominator of the
    tests-passed summary). Its keys are the components the task has (direct, hive, cl, pair, resource, fullnode, rpc,
    attacks)."""
    return json.loads((task_dir(task) / "tests.json").read_text())


def task_components(task: str) -> set[str]:
    """The score components the task runs: the keys of its tests.json."""
    return set(task_tests(task))


def task_groups(task: str, kind: str) -> dict | None:
    """<task dir>/<kind>.json (kind "fullnode" or "pair": {task, eels_tree, groups: [{group, tags, ...}]}), or None."""
    p = task_dir(task) / f"{kind}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def task_checks(task: str, component: str) -> frozenset[str] | None:
    """The names of the checks the task has today for `component`, from the task file that lists them: fullnode.json
    for fullnode and rpc (its `rpc`-tagged groups are rpc's, the others fullnode's), else <component>.json (perf_scale,
    byzantine_security, ...: its "checks" by `name` or "groups" by `group`). None when no task file lists them."""
    kind = "fullnode" if component in ("fullnode", "rpc") else component
    cfg = task_groups(task, kind)
    items = (cfg.get("groups") or cfg.get("checks")) if isinstance(cfg, dict) else None
    if not isinstance(items, list):
        return None
    if kind == "fullnode":
        items = [g for g in items if isinstance(g, dict) and ("rpc" in (g.get("tags") or ())) == (component == "rpc")]
    return frozenset(n for g in items if isinstance(g, dict) and (n := g.get("group") or g.get("name")))


def all_tasks(suite: str | None = None) -> list[str]:
    """Every task name (of `suite`, default all), in benchmark order: suite, bucket (small, medium, large), layer (el, cl,
    cross), name."""
    order = {**{b: i for i, b in enumerate(BUCKETS)}, **{lay: i for i, lay in enumerate(LAYERS)}}
    def key(item):
        su, lay, b, name = item[1].relative_to(TASKS).parts
        return (su, order.get(b, 9), order.get(lay, 9), name)
    return [n for n, d in sorted(_index().items(), key=key) if suite is None or d.relative_to(TASKS).parts[0] == suite]


# The work-dir directories that hold a task's hidden data (task_data kinds): EL fixtures, the resource / attack / perf_scale
# / byzantine_security fixtures, the diff_fuzz corpus, the CL vectors and the cross_interop reference roles.
HIDDEN_DATA = ("fixtures", "fixtures-resource", "fixtures-attacks", "fixtures-perf", "fixtures-security", "fuzz-corpus",
               "cl-vectors", "cross-interop-refs")


def task_data(task: str, kind: str, work: Path | None = None) -> Path:
    """The task's generated hidden data in the work dir (`work`, default $EIPBENCH_WORK): <work>/<kind>/<name> (kind
    "fixtures" for the hidden EL fixtures, "cl-vectors", "fixtures-attacks"). A task.yaml `cl_vectors_dir` names
    another work-dir directory for its CL vectors (`cl-vectors-wholechain`: vectors in the whole-chain formats)."""
    if kind == "cl-vectors":
        kind = str(task_config(task).get("cl_vectors_dir") or kind)
    return (work or WORK) / kind / task_name(task)


def fixtures_dir(task: str) -> Path:
    """Hidden EL fixtures of a task."""
    return task_data(task, "fixtures")


def bal_item_limit(task: str) -> tuple[int, int] | None:
    """task.yaml `bal_item_limit` ({gas_limit_multiplier, item_cost}) as `(multiplier, item_cost)`: the EIP-7928 block
    access list item limit the task's spec sets in place of EIP-7928's own from BenchFork on, `bal_items <= multiplier *
    gas_limit // item_cost` (EIP-7928: `gas_limit // 2000`); None for a task that keeps EIP-7928's limit.

    A property of the spec, the same for every client. Each client's own block validation implements it, and it is what
    geth's `evm blocktest` (InsertChain) and nethtest (BlockValidator) apply. The harness reads it only where it judges
    the limit itself: Reth's strict fixture checks without a verdict from the candidate's engine tree (clients.reth,
    `eest-runner --bal-item-limit`), which otherwise apply EIP-7928's default (2026-12-12: every Reth row of
    parallel-execution-waves failed the valid 4x-limit blocks of attacks and perf_scale)."""
    raw = task_config(task).get("bal_item_limit")
    if raw is None:
        return None
    try:
        limit = (int(raw["gas_limit_multiplier"]), int(raw["item_cost"]))
        if set(raw) - {"gas_limit_multiplier", "item_cost"} or min(limit) <= 0:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{task}: task.yaml bal_item_limit must be {{gas_limit_multiplier, item_cost}}, both positive "
                         f"integers: {raw!r}") from None
    return limit


def hidden_exclude(task: str) -> tuple[str, ...]:
    """task.yaml `hidden_exclude`: substrings of hidden fixture names left out of the task's hidden set on EVERY client
    (new attempts, rescores, Hive), and of hidden CL vector case names left out of its `cl` score on every CL client
    (scorers.cl_spectest.excluded_cases). For a case one client cannot represent at all (a base fee above 2^64: Reth's
    header field is a u64), the client-neutral answer is to drop it for every client, never a not-applicable on one
    client. tests.json pins the counts without them."""
    return tuple(str(x) for x in (task_config(task).get("hidden_exclude") or ()))


# What a task's test set leaves out (runtime.provenance.task_files, tasks/testset.lock.json). The task files no scorer
# reads: the task text the agent gets (a change to it needs new attempts, which no rescore gives), the planted flaw's
# reference and the mutants of the authoring check. The task.yaml keys that never change how a patch is scored: the
# title, the agent's limits (an attempt's, not a score's) and hardened_after_results (metadata).
TASK_FILES_UNSCORED = ("spec.md", "erratum.md", "mutants.json")
TASK_YAML_UNSCORED = ("title", "agent_timeout_s", "agent_cpus", "agent_memory", "hardened_after_results")

_COMMIT_ID = re.compile(r"[0-9a-f]{40}")


def hardened_after_results(task: str) -> tuple[str, ...]:
    """task.yaml `hardened_after_results`: the commits (full ids) that made the task's hidden tests harder against a
    named model after results on the task existed (issue #310), so that a published board can be shown with and
    without such tasks. Metadata only: no scorer and no prompt reads it. () for a task without it."""
    raw = task_config(task).get("hardened_after_results")
    if raw is None:
        return ()
    if not (isinstance(raw, list) and raw and all(isinstance(c, str) and _COMMIT_ID.fullmatch(c) for c in raw)):
        raise ValueError(f"{task}: task.yaml hardened_after_results must be a non-empty list of full commit ids: "
                         f"{raw!r}")
    return tuple(raw)
