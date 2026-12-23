"""Where a scored row comes from: the harness checkout that scored it, the task inputs it was scored on and the test set
they belong to.

`harness()`: the checkout's git commit and dirty flag, a content hash of its deployed tree (TREE_DIRS, without
`__pycache__`, `.venv` and `.DS_Store`) and the deploy stamp `.eipbench-deploy.json` at the checkout root when there is
one. A deploy that unpacks a commit over the checkout (rsync) never moves HEAD, so the checkout looks dirty: the stamp
the deploy writes ({"commit": "<full sha>", "tree": "<tree hash>", "deployed_at": "<iso time>"}) names the commit, and
it is believed only while its tree hash is the checkout's. `tree_commit` is the commit the scored tree is known to be:
the matching stamp's, else HEAD when the checkout is clean, else None.

`task_inputs(task)`: the sha256 of the task's tests.json, a hash of the other task files that define its checks
(`task_files`), and a manifest hash (relative names and sizes) of its hidden data under $EIPBENCH_WORK
(config.HIDDEN_DATA).

`images(task, clients)`: the image id and repo digests (`docker image inspect`) of each Docker image a row of the task
is scored with on that client pair: the scoring images of each client the task uses (Adapter.scoring_images), the
host's images its verifiers start by name (`verifier_images`) and, for a task with a Hive component, Hive's proxy and
consume images (hive.runner.HIVE_IMAGES).

The images a scoring component builds or picks per row are recorded by the component itself, inspected (`image`) when it
uses them (runtime.lifecycle.image_used, collected per scoring pass by plugins.protocol.pass_images): every candidate
image (geth and Prysm: devnet.image_build.ensure_image, Nethermind: clients.nethermind.ensure_image, Reth:
clients.reth.cand_image, Lighthouse: clients.lighthouse.devnet_image), of the gated trees and of the base trees (base
devnet roles, the genesis image), the image Lighthouse scoring starts from (the warmed one when the host has it:
clients.lighthouse.scoring_image), Hive's per-attempt client image and the proxy image it built at that start, and the
image a client's fixture runner runs in.

The test set is frozen per version by tasks/testset.lock.json (config.TESTSET_LOCK): its
version, the digest of its content (`lock_digest`) and, per task, the hashes `task_inputs` gives, the hidden data's only
when known (a scoring host's work dir). scripts/lock_testset.py writes it (`next_lock`), and any change to what it pins
is a new version. `testset(task)` is the test set a row of the task is scored on: the lock's version and digest, and
whether the task's inputs are the ones the lock pins.

The `provenance` plugin records the first three (`record`) in every row it scores (row["provenance"]) and the test set
next to them (row["testset"]): `images` is every image the row's scoring used, a recorded one as it was when the
component used it. Strict mode (`strict`: on unless EIPBENCH_REQUIRE_CLEAN is 0, false, no or off, which only
development should set) refuses to score (a run, a replay or a rescore) when the tree has no known commit
(`require_clean`: a dirty or non-git checkout without a deploy stamp that matches its tree hash), when no
remote-tracking branch of the checkout contains that commit (`git branch -r --contains`: it was never pushed, or not
fetched since), and when a task it scores has other inputs than the ones the lock pins (`require_locked`).

    python -m eip_bench.runtime.provenance [--root DIR] [--task TASK]

prints the harness provenance of the checkout (or of an unpacked tree at DIR) as JSON, and the task's inputs and test
set: a deploy writes its stamp's `tree` from it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from ..config import (
    DATASET,
    HIDDEN_DATA,
    REPO,
    TASK_FILES_UNSCORED,
    TASK_YAML_UNSCORED,
    TESTSET_LOCK,
    all_tasks,
    task_data,
    task_dir,
)
from .lifecycle import merge_images

TREE_DIRS = ("src", "patches", "sandbox", "tests")   # what a deploy brings and scoring runs
TREE_SKIP_DIRS = frozenset({"__pycache__", ".venv"})
TREE_SKIP_FILES = frozenset({".DS_Store"})                     # written by macOS Finder, never content
STAMP = ".eipbench-deploy.json"
STRICT_ENV = "EIPBENCH_REQUIRE_CLEAN"
STRICT_OFF = ("0", "false", "no", "off")   # what turns strict mode off (development only)
STRICT_OFF_HINT = f"{STRICT_ENV}=0 turns strict mode off, for development only"   # in every refusal


def tree_hash(root: Path = REPO) -> str:
    """sha256 over every file under TREE_DIRS of `root`, in sorted order of their relative paths: each path, its size and
    the sha256 of its content (a symlink by its target, never followed). File modes and times are not part of it."""
    h = hashlib.sha256()
    for top in TREE_DIRS:
        for d, dirs, files in os.walk(Path(root) / top):
            links = [x for x in dirs if os.path.islink(os.path.join(d, x))]
            dirs[:] = sorted(x for x in dirs if x not in TREE_SKIP_DIRS and x not in links)
            for f in sorted([*files, *links]):
                p = Path(d) / f
                if f in TREE_SKIP_FILES or not (p.is_symlink() or p.is_file()):
                    continue
                data = os.readlink(p).encode() if p.is_symlink() else p.read_bytes()
                h.update(f"{p.relative_to(root).as_posix()}\0{len(data)}\0".encode() + hashlib.sha256(data).digest())
    return h.hexdigest()


def _git(root: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def git_state(root: Path = REPO) -> tuple[str | None, bool | None]:
    """(HEAD commit, dirty) of the checkout at `root`: dirty when `git status` lists any change, untracked files
    included. (None, None) when `root` is not the top of a git checkout."""
    top = _git(root, "rev-parse", "--show-toplevel")
    if top is None or Path(top.strip()).resolve() != Path(root).resolve():
        return None, None
    head, status = _git(root, "rev-parse", "--verify", "HEAD"), _git(root, "status", "--porcelain")
    if not head or status is None:
        return None, None
    return head.strip(), bool(status.strip())


def read_stamp(root: Path = REPO) -> dict | None:
    """The deploy stamp at the checkout root (None when there is none)."""
    p = Path(root) / STAMP
    if not p.is_file():
        return None
    try:
        s = json.loads(p.read_text())
    except (OSError, ValueError) as e:
        return {"error": f"unreadable {STAMP}: {e}"[:300]}
    return s if isinstance(s, dict) else {"error": f"{STAMP} is not a JSON object"}


def harness(root: Path = REPO) -> dict:
    """The checkout that scores: {commit, dirty, tree, deploy (the stamp, when present), tree_commit}."""
    commit, dirty = git_state(root)
    tree = tree_hash(root)
    stamp = read_stamp(root)
    deployed = stamp.get("commit") if stamp and stamp.get("tree") == tree else None
    out = {"commit": commit, "dirty": dirty, "tree": tree}
    if stamp is not None:
        out["deploy"] = stamp
    out["tree_commit"] = deployed or (commit if dirty is False else None)
    return out


def task_files(task: str) -> str:
    """sha256 over the task files that define its checks: every file of its task dir but tests.json (hashed on its own),
    the files no scorer reads (config.TASK_FILES_UNSCORED: spec.md, whose change needs new attempts rather than a
    rescore, erratum.md, mutants.json) and caches (TREE_SKIP_DIRS, TREE_SKIP_FILES), in sorted order of their relative
    paths: each path, its size and the sha256 of its content. task.yaml counts as its parsed content without the keys
    that never change a score (config.TASK_YAML_UNSCORED), so that a comment, a time limit or a metadata key is no new
    test set. Verifiers, component files (pair.json, perf_scale.json, ...), tags.json, the bases, gate_allow and
    hidden_exclude all are."""
    import yaml
    root = task_dir(task)
    found = []
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in TREE_SKIP_DIRS]
        found += [Path(d) / f for f in files if f not in TREE_SKIP_FILES]
    h = hashlib.sha256()
    for rel, p in sorted((p.relative_to(root).as_posix(), p) for p in found):
        if rel in ("tests.json", *TASK_FILES_UNSCORED):
            continue
        if rel == "task.yaml":
            cfg = yaml.safe_load(p.read_text()) or {}
            data = json.dumps({k: v for k, v in cfg.items() if k not in TASK_YAML_UNSCORED}, sort_keys=True,
                              default=str).encode()
        else:
            data = p.read_bytes()
        h.update(f"{rel}\0{len(data)}\0".encode() + hashlib.sha256(data).digest())
    return h.hexdigest()


def task_hashes(task: str) -> dict:
    """The task's scoring inputs in the checkout: the sha256 of its tests.json and the hash of its task files
    (`task_files`)."""
    return {"tests_json": hashlib.sha256((task_dir(task) / "tests.json").read_bytes()).hexdigest(),
            "task_files": task_files(task)}


def hidden_data(task: str, work: Path | None = None) -> dict:
    """The hidden data the task has under the work dir (`work`, default $EIPBENCH_WORK): the config.HIDDEN_DATA
    directories present, their file count, and the manifest hash: the sha256 of one line per file, its path relative to
    the work dir and its size separated by a tab, in sorted order."""
    lines, dirs = [], []
    for kind in HIDDEN_DATA:
        d = task_data(task, kind, work)           # <work dir>/<kind dir>/<task>
        if not d.is_dir():
            continue
        top = d.parent.parent
        dirs.append(d.relative_to(top).as_posix())
        for sub, _, files in os.walk(d):
            for f in files:
                p = Path(sub) / f
                lines.append(f"{p.relative_to(top).as_posix()}\t{p.lstat().st_size}")
    manifest = "\n".join(sorted(lines)).encode()
    return {"dirs": dirs, "files": len(lines), "manifest": hashlib.sha256(manifest).hexdigest()}


def task_inputs(task: str, work: Path | None = None) -> dict:
    """The task's scoring inputs: its tests.json and task files hashes (`task_hashes`) and its hidden data under the
    work dir (`hidden_data`)."""
    return {**task_hashes(task), "hidden": hidden_data(task, work)}


# ------------------------------------------------------------------ the test set (tasks/testset.lock.json)

_PINNED = (("tests_json", "tests.json"), ("task_files", "task files"))   # lock entry key, its name in `differs`


def lock_digest(tasks: dict) -> str:
    """sha256 of a lock's task entries as canonical JSON (sorted keys, no spaces): the content its version names."""
    return hashlib.sha256(json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_lock(path: Path | None = None, verify: bool = True) -> dict | None:
    """The test-set lock at `path` (default config.TESTSET_LOCK), None when there is none. ValueError when it is no lock
    ({version: a positive integer, digest, tasks: {task: entry}}) or, with `verify`, when its digest is not its
    content's: an edit by hand or a merge of two locks, never what scripts/lock_testset.py writes."""
    p = Path(path) if path is not None else TESTSET_LOCK
    if not p.is_file():
        return None
    try:
        lock = json.loads(p.read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"unreadable test-set lock {p.name}: {e}"[:300]) from None
    if not (isinstance(lock, dict) and type(lock.get("version")) is int and lock["version"] > 0
            and isinstance(lock.get("digest"), str) and isinstance(lock.get("tasks"), dict)):
        raise ValueError(f"{p.name} is no test-set lock ({{version, digest, tasks}})")
    if verify and lock["digest"] != lock_digest(lock["tasks"]):
        raise ValueError(f"the digest of {p.name} is not its content's (an edit by hand or a merge of two locks): run "
                         f"scripts/lock_testset.py")
    return lock


def dump_lock(lock: dict) -> str:
    """The lock's file: JSON with one line per task, in name order, so that its diff names the tasks a version changes."""
    body = ",\n".join(f"  {json.dumps(t)}: {json.dumps(e, sort_keys=True)}" for t, e in sorted(lock["tasks"].items()))
    return f'{{\n "version": {lock["version"]},\n "digest": {json.dumps(lock["digest"])},\n "tasks": {{\n{body}\n }}\n}}\n'


def next_lock(old: dict | None, work: Path | None = None) -> dict:
    """The lock of this checkout's test set (scripts/lock_testset.py): every task's tests.json and task files hashes,
    and its hidden data (file count and manifest) under `work`, a scoring host's work dir, when given, else the hidden
    data `old` pins for it. Its version is old's while its digest is old's (nothing it pins changed), else old's + 1,
    and 1 without `old`. Old's recorded digest is what counts, so a lock edited by hand gets a new version too."""
    tasks = {}
    for t in sorted(all_tasks()):
        e = task_hashes(t)
        if work is not None:
            h = hidden_data(t, work)
            e["hidden"] = {"files": h["files"], "manifest": h["manifest"]}
        elif old and "hidden" in (prev := old["tasks"].get(t) or {}):
            e["hidden"] = prev["hidden"]
        tasks[t] = e
    digest = lock_digest(tasks)
    version = 1 if old is None else old["version"] + (digest != old["digest"])
    return {"version": version, "digest": digest, "tasks": tasks}


def _differs(entry: dict | None, inputs: dict | None) -> list[str]:
    """What of a task's `inputs` (task_inputs, or task_hashes alone) is not what its lock `entry` pins."""
    if entry is None:
        return ["not in the lock"]
    inputs = inputs or {}
    out = [name for k, name in _PINNED if inputs.get(k) != entry.get(k)]
    if "hidden" in entry and (inputs.get("hidden") or {}).get("manifest") != (entry["hidden"] or {}).get("manifest"):
        out.append("hidden data")
    return out


def unlocked(lock: dict) -> dict[str, list[str]]:
    """{task: what differs} of the tasks of the checkout whose tests.json or task files are not the ones `lock` pins,
    and of the tasks only one of them has. The check CI makes (tests/test_testset_lock.py): the hidden data is a
    scoring host's, so it is not compared here."""
    tasks = all_tasks()
    out = {t: d for t in tasks if (d := _differs(lock["tasks"].get(t), task_hashes(t)))}
    known = set(tasks)
    return out | {t: ["not a task of the checkout"] for t in lock["tasks"] if t not in known}


def testset(task: str, inputs: dict | None = None, lock: dict | None = None) -> dict:
    """The test set a row of `task` is scored on: the `version` and `digest` of `lock` (default: read now, both None
    without a readable lock), `match` (the task's `inputs`, default taken now, are the ones the lock pins for it),
    `differs` (what is not: "tests.json", "task files", "hidden data", or why there is nothing to compare with) and
    `hidden_locked` (the lock pins the task's hidden data: without it, `match` says nothing about that data)."""
    if lock is None:
        try:
            lock = read_lock()
            why = None if lock else f"no test-set lock ({TESTSET_LOCK.name})"
        except ValueError as e:
            why = str(e)
        if why:
            return {"version": None, "digest": None, "match": False, "differs": [why], "hidden_locked": False}
    entry = lock["tasks"].get(task)
    pinned = bool(entry and "hidden" in entry)
    if inputs is None and entry is not None:
        inputs = {**task_hashes(task), **({"hidden": hidden_data(task)} if pinned else {})}
    differs = _differs(entry, inputs)
    return {"version": lock["version"], "digest": lock["digest"], "match": not differs, "differs": differs,
            "hidden_locked": pinned}


def _docker(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=120)


def image(tag: str) -> dict:
    """{"id", "repo_digests"} of the local image `tag` (`docker image inspect`), or {"error"} when it is missing or
    Docker does not answer: provenance never stops a sample."""
    try:
        r = _docker("image", "inspect", tag)
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": f"docker image inspect: {type(e).__name__}: {e}"[:300]}
    if r.returncode:
        return {"error": (r.stderr or r.stdout or f"exit {r.returncode}").strip()[-300:]}
    try:
        d = json.loads(r.stdout)[0]
        return {"id": d["Id"], "repo_digests": sorted(d.get("RepoDigests") or [])}
    except (ValueError, LookupError, TypeError, AttributeError):
        return {"error": "docker image inspect: unreadable output"}


def verifier_images(task: str) -> list[str]:
    """The host's images the task's own verifiers start by name: each image constant of eip_bench.config (a string
    whose name ends in _IMAGE, such as PRYSM_IMAGE) that a file of its verifiers/ names, helper modules included. The
    CL Large verifiers start Prysm's scoring images on every client pair, so a Lighthouse row lists them too, though
    its clients' scoring images do not name them. Read from the task's files rather than recorded by each verifier as
    it starts a container: the test-set lock pins those files, and a recording call is no change to a check."""
    from .. import config
    known = {n: v for n, v in vars(config).items() if n.endswith("_IMAGE") and isinstance(v, str)}
    d = task_dir(task) / "verifiers"
    named = set()
    for p in sorted(d.rglob("*.py")) if d.is_dir() else ():
        named.update(re.findall(r"\b[A-Z][A-Z0-9_]*_IMAGE\b", p.read_text(errors="replace")))
    return [v for n, v in known.items() if n in named]


def images(task: str, clients=None) -> dict:
    """{tag: image(tag)} of the Docker images a row of `task` is scored with on `clients` (a clients.Selection, default
    geth + Prysm): the scoring images of each client the task uses, the ones its verifiers start by name
    (`verifier_images`) and, when the task has a Hive component, Hive's."""
    from ..clients import DEFAULT
    from ..config import task_tests
    tags = [t for c in (clients or DEFAULT).used(task) for t in c.adapter.scoring_images()] + verifier_images(task)
    if "hive" in task_tests(task):
        from ..hive.runner import HIVE_IMAGES
        tags += HIVE_IMAGES
    return {t: image(t) for t in dict.fromkeys(tags)}


def record(task: str, root: Path = REPO, clients=None, used: dict | None = None) -> dict:
    """A scored row's provenance, taken now: the harness checkout, the task's scoring inputs and every Docker image its
    scoring used: the scoring images of `clients` (default geth + Prysm), the ones its verifiers start by name and
    Hive's (`images`), inspected now, and `used`, the images the components of the scoring pass recorded as they used
    them (plugins.protocol.pass_images). A tag in both is the image as it was used, unless only the inspection now
    found its id."""
    return {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "harness": harness(root),
            "task": task_inputs(task), "images": merge_images(images(task, clients), used or {}),
            "dataset": (DATASET / ".dataset").read_text()}


def strict() -> bool:
    """Strict mode (`require_clean`, `require_locked`): on unless EIPBENCH_REQUIRE_CLEAN is one of STRICT_OFF (any
    case), which only development should set."""
    return os.environ.get(STRICT_ENV, "").strip().lower() not in STRICT_OFF


def remote_branches(root: Path, commit: str) -> list[str] | None:
    """The remote-tracking branches of the checkout at `root` that contain `commit` (`git branch -r --contains`), or
    None when git cannot tell (a commit the checkout does not have)."""
    out = _git(root, "branch", "-r", "--contains", commit)
    return None if out is None else [b.strip() for b in out.splitlines() if b.strip() and " -> " not in b]


def require_locked(tasks: Iterable[str]) -> None:
    """In strict mode (the default, `strict`), raise RuntimeError unless the test-set lock is one
    scripts/lock_testset.py wrote (its digest is its content's) and every task of `tasks` has the inputs it pins
    (`testset`: tests.json, task files, and the hidden data under $EIPBENCH_WORK where the lock pins it)."""
    if not strict():
        return
    try:
        lock = read_lock()
    except ValueError as e:
        raise RuntimeError(f"strict mode: refusing to score because {e} ({STRICT_OFF_HINT})") from None
    if lock is None:
        raise RuntimeError(f"strict mode: refusing to score because there is no test-set lock ({TESTSET_LOCK}): "
                           f"run scripts/lock_testset.py ({STRICT_OFF_HINT})")
    bad = {}
    for t in dict.fromkeys(tasks):
        try:
            ts = testset(t, lock=lock)
        except (ValueError, OSError) as e:      # a task this checkout does not know, an unreadable task file
            bad[t] = [f"{type(e).__name__}: {e}"[:200]]
            continue
        if not ts["match"]:
            bad[t] = ts["differs"]
    if bad:
        raise RuntimeError(f"strict mode: refusing to score {len(bad)} task(s) whose inputs differ from test set "
                           f"{lock['version']} ({TESTSET_LOCK.name}): "
                           + ", ".join(f"{t} ({', '.join(d)})" for t, d in bad.items())
                           + ". Score them on the inputs the lock pins, or land the change as a new test-set version "
                           "(scripts/lock_testset.py and tests/fixtures/testset_versions.jsonl). "
                           f"{STRICT_OFF_HINT}.")


def require_clean(root: Path = REPO) -> None:
    """In strict mode (the default, `strict`), raise RuntimeError unless the tree at `root` has a known commit
    (harness()["tree_commit"]) that a remote-tracking branch of the checkout contains (it was pushed)."""
    if not strict():
        return
    h = harness(root)
    if h["tree_commit"] is None:
        state = "not a git checkout" if h["commit"] is None else f"dirty at HEAD {h['commit'][:12]}"
        raise RuntimeError(f"strict mode: refusing to score from {root} ({state}, tree {h['tree'][:16]}) because no "
                           f"deploy stamp ({STAMP}) matches its tree hash. Deploy a commit with its stamp, or score "
                           f"from a clean checkout ({STRICT_OFF_HINT}).")
    remote = remote_branches(root, h["tree_commit"]) if h["commit"] is not None else None
    if not remote:
        why = ("is on no remote-tracking branch (git branch -r --contains)" if remote is not None else
               "cannot be checked against the remote-tracking branches (not a git checkout, or a commit it does not "
               "have)")
        raise RuntimeError(f"strict mode: refusing to score from {root} because its commit {h['tree_commit'][:12]} "
                           f"{why}. Push the commit and fetch it, or score from a pushed commit ({STRICT_OFF_HINT}).")


def main(argv: list[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m eip_bench.runtime.provenance",
                                 description="The harness provenance of a checkout (or of an unpacked tree), as JSON.")
    ap.add_argument("--root", type=Path, default=REPO, help="the tree (default: this checkout)")
    ap.add_argument("--task", help="also the task's scoring inputs (tests.json, task files, hidden data under "
                    "$EIPBENCH_WORK) and its test set (are they the ones tasks/testset.lock.json pins?)")
    a = ap.parse_args(argv)
    out = {"harness": harness(a.root)}
    if a.task:
        out["task"] = task_inputs(a.task)
        out["testset"] = testset(a.task, out["task"])
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
