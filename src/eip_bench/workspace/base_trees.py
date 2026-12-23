"""Source trees at a task's base commits (task.yaml `bases:`), so that every run starts from the same code on any machine.

A base is a commit of the upstream repo plus optional patches from patches/<repo>/ applied on top:

    bases:
      go_ethereum: {commit: aa1f2fcf512988eb8890d9352e601b898d6fdb2c, patches: [benchfork]}   # upstream geth + BenchFork
      prysm: {commit: 4ccffee97f3c5938c70b2cba64629484d09fc094}

go-ethereum is upstream ethereum/go-ethereum; BenchFork (and L3's BenchFork2) is a scaffold patch in this repo. Prysm uses
the same scheme. Private scoring references are reconstructed by workspace.specs. `base_tree(task, key)`
exports the commit with `git archive` from the client mirror, applies the patches, and caches the tree once.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import uuid
from pathlib import Path

from ..clients import BASE_REPOS
from ..clients.source import archive_commit, ensure_commit, repo_url
from ..config import CACHE as PAIR_CACHE
from ..config import PATCHES, REPO, task_dir
from ..runtime.lifecycle import flock_wait

CACHE = PAIR_CACHE / "bases"
VENDOR = {"execution_specs": "execution-specs", "consensus_specs": "consensus-specs", "hive": "hive"}


def task_base_specs(task: str) -> dict[str, dict]:
    """{repo key: {"commit": sha, "patches": [names]}} from the task's task.yaml (empty when the task has none)."""
    import yaml
    ty = task_dir(task) / "task.yaml"
    cfg = yaml.safe_load(ty.read_text()) if ty.exists() else None
    return {k: {"commit": str(v["commit"]), "patches": [str(x) for x in v.get("patches") or []]}
            for k, v in ((cfg or {}).get("bases") or {}).items() if isinstance(v, dict) and v.get("commit")}


def task_bases(task: str) -> dict[str, str]:
    """{repo key: commit} from the task's task.yaml (empty when the task has none)."""
    return {k: v["commit"] for k, v in task_base_specs(task).items()}


def export_id(sha: str, patches: list[Path] | tuple = ()) -> str:
    """The `.exported` id of an export of the full commit `sha` with `patches` applied in order (export_commit)."""
    if not patches:
        return sha
    h = hashlib.sha256()
    for pf in patches:
        h.update(Path(pf).name.encode() + b"\0" + Path(pf).read_bytes())
    return f"{sha}+{h.hexdigest()[:12]}"


def export_commit(repo_dir: Path, commit: str, dest: Path, patches: list[Path] | tuple = (), populate=None) -> Path:
    """`git archive <commit>` of repo_dir into dest, with `patches` applied in order (reused if it exists). Fails with
    a hint when the commit is unknown. `populate(tree, sha)` runs on the fresh export before the patches (a client
    mirror's submodules: eip_bench.clients.source)."""
    full = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "--verify", f"{commit}^{{commit}}"], capture_output=True, text=True)
    if full.returncode:
        raise RuntimeError(f"{commit} is not in {repo_dir}: run `git submodule update --init`")
    sha = full.stdout.strip()
    suffix = export_id(sha, patches)[len(sha):]
    dest = dest.with_name(f"{dest.name}-{sha[:12]}{suffix}")
    if (dest / ".exported").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dest.parent / f".{dest.name}.lock"
    with open(lock_path, "w") as lk:
        flock_wait(lk, 1800, f"base tree export lock for {dest.name}")
        if (dest / ".exported").exists():
            return dest
        tmp = dest.with_name(f"{dest.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            archive_commit(repo_dir, sha, tmp)
            if populate is not None:
                populate(tmp, sha)
            if patches:   # own throwaway repo, so `git apply` never resolves paths against an enclosing repository
                subprocess.run(["git", "init", "-q", str(tmp)], check=True, capture_output=True)
                for pf in patches:
                    r = subprocess.run(["git", "apply", "--whitespace=nowarn", str(pf)], cwd=tmp,
                                       capture_output=True, text=True)
                    if r.returncode:
                        raise RuntimeError(f"{Path(pf).name} does not apply to {commit}: {r.stderr[-500:]}")
                subprocess.run(["rm", "-rf", str(tmp / ".git")], check=True)
            (tmp / ".exported").write_text(sha + suffix + "\n")
            if dest.exists():
                subprocess.run(["rm", "-rf", str(tmp)], check=True)
            else:
                tmp.rename(dest)
        except BaseException:
            subprocess.run(["rm", "-rf", str(tmp)], check=False)
            raise
    return dest


def base_tree(task: str, key: str, fallback: Path | None = None) -> Path:
    """Tree of repo `key` ("go_ethereum" | "prysm" | ...) at the task's base (commit + patches), else `fallback`."""
    spec = task_base_specs(task).get(key)
    if spec is None:
        if fallback is None:
            raise KeyError(f"{task} has no base commit for {key}")
        return fallback
    d = task_dir(task)
    patches = [d / p if p.endswith(".patch") else p for p in spec["patches"]]
    if key in BASE_REPOS:
        return _client_tree(key, spec["commit"], patches)
    return vendor_tree(key, spec["commit"], patches)


def _client_tree(key: str, commit: str, patches: list[str | Path] | tuple) -> Path:
    """Use the task pin and preserve the existing base cache key and patch order."""
    repo = BASE_REPOS[key]
    files = [p if isinstance(p, Path) else repo.patch_file(p) for p in patches]
    return export_commit(ensure_commit(repo_url(repo), commit), commit, CACHE / key, files)


def vendor_tree(key: str, commit: str, patches: list[str | Path] | tuple = ()) -> Path:
    """Tree of vendor repo `key` at `commit` with the patches applied (a name: patches/<repo>/<name>.patch; a Path: that
    file), cached."""
    CACHE.mkdir(parents=True, exist_ok=True)
    files = [p if isinstance(p, Path) else PATCHES / VENDOR[key] / f"{p}.patch" for p in patches]
    return export_commit(REPO / "vendor" / VENDOR[key], commit, CACHE / key, files)


def stock_geth() -> Path:
    """Upstream geth at the registry pin with BenchFork defined (no rule changes): the tree most tasks start from."""
    repo = BASE_REPOS["go_ethereum"]
    return _client_tree("go_ethereum", repo.commit, repo.patches)


def hive_tree() -> Path:
    """Upstream Hive at the vendor pin with patches/hive/eip-bench.patch (what the client definition and the hive binary
    use: sandbox/build-hive.sh builds $EIPBENCH_WORK/bin/<this tree's name>, hive.runner.hive_bin)."""
    from ..config import HIVE_PATCHES, HIVE_PIN
    return vendor_tree("hive", HIVE_PIN, HIVE_PATCHES)


def stock_prysm() -> Path:
    """Upstream Prysm at the registry pin with the BenchFork CL fork (no task runners)."""
    repo = BASE_REPOS["prysm"]
    return _client_tree("prysm", repo.commit, repo.patches)
