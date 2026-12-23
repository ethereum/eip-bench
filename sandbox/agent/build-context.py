"""Prepare Go modules for every task pin and warm the default client builds with BenchFork."""
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

from eip_bench.clients import BASE_REPOS
from eip_bench.clients.source import archive_commit, ensure_commit, repo_url
from eip_bench.config import all_tasks
from eip_bench.workspace.base_trees import stock_geth, stock_prysm, task_base_specs


def local_replaces(gomod: str) -> list[str]:
    """Directories of `replace x => ./dir` lines (module-local replacements `go mod download` must read)."""
    out = []
    for line in gomod.splitlines():
        if "=>" in line:
            tgt = line.split("=>", 1)[1].split()
            if tgt and tgt[0].startswith(("./", "../")):
                out.append(tgt[0].removeprefix("./"))
    return out


def build_context(out: Path) -> None:
    pins = {key: {repo.commit} for key, repo in BASE_REPOS.items()}
    for task in all_tasks():
        for key, spec in task_base_specs(task).items():
            if key in pins:
                pins[key].add(spec["commit"])

    seen = set()
    for key, commits in pins.items():
        url = repo_url(BASE_REPOS[key])
        for commit in sorted(commits):
            mirror = ensure_commit(url, commit)
            gomod, gosum = (subprocess.check_output(["git", "-C", mirror, "show", f"{commit}:{f}"])
                            for f in ("go.mod", "go.sum"))
            digest = hashlib.sha256(gomod + gosum).hexdigest()[:12]
            if digest in seen:
                continue
            dest = out / "mods" / f"{key}-{digest}"
            dest.mkdir(parents=True)
            (dest / "go.mod").write_bytes(gomod)
            (dest / "go.sum").write_bytes(gosum)
            for rel in local_replaces(gomod.decode()):
                archive_commit(mirror, commit, dest, rel)
            seen.add(digest)
            print(f"mods: {key} {commit} -> {digest}")

    for name, tree in (("geth", stock_geth()), ("prysm", stock_prysm())):
        dest = out / "warm" / name
        shutil.copytree(tree, dest, symlinks=True)
        (dest / ".exported").unlink(missing_ok=True)
        print(f"warm: {name} {tree.name}")


if __name__ == "__main__":
    build_context(Path(sys.argv[1]))
