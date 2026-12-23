"""Cache a bare mirror per client URL and export pinned source trees with their scaffold patches.

    $EIPBENCH_WORK/mirrors/<repo>-<url hash>.git     bare repo; holds the pinned commits (ref refs/eipbench/<sha>)
    ~/.cache/eipbench-pair/bases/<checkout>-<sha12>+<patches hash>/     the exported, patched tree (eip_bench.workspace.base_trees)

A pinned commit is fetched once, by sha (`git fetch --depth=1 <url> <sha>`, which GitHub serves), falling back to a
full fetch of branches and tags. Fetches of one mirror are serialised by a file lock beside it. Submodules listed in
the Repo (`submodules`, "*" = all, recursively) are exported into the tree from their own mirrors at their gitlink
commits. `EIPBENCH_CLIENT_URL_<NAME>` (NAME = checkout name, upper case, '-' -> '_') replaces a repo's URL, e.g. with a
local clone.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import urljoin

from ..config import WORK
from ..errors import HarnessError
from . import Repo

MIRRORS = WORK / "mirrors"
FETCH_TIMEOUT = 3600


def repo_url(repo: Repo) -> str:
    return os.environ.get("EIPBENCH_CLIENT_URL_" + re.sub(r"[^A-Z0-9]", "_", repo.name.upper()), repo.url)


def mirror_path(url: str) -> Path:
    stem = re.sub(r"[^A-Za-z0-9_.-]", "-", url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")) or "repo"
    return MIRRORS / f"{stem}-{hashlib.sha256(url.encode()).hexdigest()[:10]}.git"


def _git(gitdir: Path, *args: str, timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "--git-dir", str(gitdir), *args], capture_output=True, text=True, timeout=timeout)


def has_commit(gitdir: Path, commit: str) -> bool:
    return gitdir.is_dir() and _git(gitdir, "cat-file", "-e", f"{commit}^{{commit}}").returncode == 0


def ensure_commit(url: str, commit: str) -> Path:
    """The bare mirror of `url`, holding `commit` (fetched once). Raises HarnessError when it cannot be fetched."""
    from ..runtime.lifecycle import flock_wait
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise HarnessError(f"expected a full client commit ID, got {commit!r}")
    m = mirror_path(url)
    if has_commit(m, commit):
        return m
    m.parent.mkdir(parents=True, exist_ok=True)
    with open(m.with_name(m.name + ".lock"), "w") as lk:
        flock_wait(lk, FETCH_TIMEOUT + 600, f"the mirror lock of {m.name}")
        if has_commit(m, commit):
            return m
        if not m.is_dir():
            subprocess.run(["git", "init", "-q", "--bare", str(m)], check=True, capture_output=True)
        tries = (["fetch", "-q", "--no-tags", "--depth=1", url, commit],
                 ["fetch", "-q", url, "+refs/heads/*:refs/heads/*", "+refs/tags/*:refs/tags/*"])
        err = ""
        for args in tries:
            try:
                r = _git(m, *args, timeout=FETCH_TIMEOUT)
            except subprocess.TimeoutExpired:
                err = f"git {args[0]} timed out"
                continue
            err = r.stderr[-500:]
            if has_commit(m, commit):
                break
        else:
            raise HarnessError(f"cannot fetch {commit} from {url}: {err}")
        _git(m, "update-ref", f"refs/eipbench/{commit}", commit)   # keeps a shallow-fetched pin reachable
    return m


def archive_commit(gitdir: Path, commit: str, dest: Path, *paths: str) -> None:
    """Extract a pinned tree or selected paths without Git metadata or cache markers."""
    dest.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(["git", "-C", str(gitdir), "archive", commit, "--", *paths], stdout=subprocess.PIPE) as arc:
        subprocess.run(["tar", "-x", "-C", str(dest)], stdin=arc.stdout, check=True)
        if arc.wait():
            raise HarnessError(f"git archive of {commit} in {gitdir} failed")


def _sub_url(parent: str, url: str) -> str:
    if not url.startswith(("./", "../")):
        return url
    if "://" in parent:
        return urljoin(parent.rstrip("/") + "/", url)
    return os.path.normpath(os.path.join(parent, url))


def export_submodules(gitdir: Path, url: str, commit: str, dest: Path, include: tuple[str, ...]) -> None:
    """Export the gitlinks of `commit` named in `include` ("*": all, recursively) into `dest` from their mirrors."""
    if not include:
        return
    links = [(m.group(1), m.group(2)) for m in re.finditer(r"^160000 commit ([0-9a-f]{40})\t(.+)$",
                                                          _git(gitdir, "ls-tree", "-r", commit).stdout, re.M)]
    if not links:
        return
    cfg = _git(gitdir, "config", "--blob", f"{commit}:.gitmodules", "--get-regexp", r"^submodule\..*\.(path|url)$").stdout
    names: dict[str, dict[str, str]] = {}
    for line in cfg.splitlines():
        key, _, val = line.partition(" ")
        name, _, attr = key.removeprefix("submodule.").rpartition(".")
        names.setdefault(name, {})[attr] = val
    urls = {v["path"]: v["url"] for v in names.values() if "path" in v and "url" in v}
    for sha, path in links:
        if "*" not in include and path not in include:
            continue
        if path not in urls:
            raise HarnessError(f"submodule {path} of {url}@{commit[:12]} has no URL in .gitmodules")
        sub_url = _sub_url(url, urls[path])
        sub = ensure_commit(sub_url, sha)
        target = dest / path
        archive_commit(sub, sha, target)
        export_submodules(sub, sub_url, sha, target, ("*",) if "*" in include else ())


def export_repo(repo: Repo, patches: list[Path]) -> Path:
    """The tree of `repo` at its pin with `patches` applied, cached (eip_bench.workspace.base_trees.export_commit)."""
    from ..workspace.base_trees import CACHE, export_commit
    url = repo_url(repo)
    m = ensure_commit(url, repo.commit)
    CACHE.mkdir(parents=True, exist_ok=True)
    return export_commit(m, repo.commit, CACHE / repo.name, patches,
                         populate=(lambda tmp, sha: export_submodules(m, url, sha, tmp, repo.submodules))
                         if repo.submodules else None)
