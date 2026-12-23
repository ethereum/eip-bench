"""Versioned task snapshots. No Hub calls at import time or during scoring."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml

from . import config as C
from .workspace import specs
from .workspace.cache_dir import build_once

CANARY = "core-dev-bench:0db70cd7-0786-433c-a07f-934239e87ad6"
SPLITS = [(size, layer) for size in C.BUCKETS for layer in C.LAYERS]
# Only these top-level fields can enter the public files. tags.json contains descriptions of hidden cases.
PUBLIC = {"instance_id", "title", "layer", "size", "problem_statement", "clients_supported", "client_bases",
          "spec_bases", "test_counts", "agent_limits", "harness_version", "task_revision", "canary"}


def _client_bases(task: str) -> list[dict]:
    from .clients import CLIENTS, Selection, task_scaffold, task_unsupported
    from .workspace.base_trees import task_base_specs
    bases = []
    for client in CLIENTS.values():
        if client.layer == "cl" and "cl" not in C.task_layers(task):
            continue
        if task_unsupported(task, Selection(**{client.layer: client})):
            continue
        for repo in client.repos:
            if client.base_key:
                base = task_base_specs(task)[client.base_key]
                commit = base["commit"]
                paths = []
                for name in base["patches"]:
                    if name == f"{repo.name}-base.patch":
                        paths.append(C.task_dir(task) / name)
                    elif re.fullmatch(r"[a-z0-9-]+", name):
                        paths.append(repo.patch_file(name))
                    else:
                        raise ValueError(f"unexpected scaffold for {task}: {name}")
            else:
                commit = repo.commit
                paths = repo.patch_files
                if extra := task_scaffold(task, client, repo.name):
                    paths.append(extra)
            patches = [{"name": p.name, "content": p.read_text()} for p in paths]
            bases.append(dict(client=client.name, checkout=repo.name, repo=repo.url, commit=commit, patches=patches))
    return bases


def public_row(task: str, version: dict) -> dict:
    cfg = C.task_config(task)
    bases = _client_bases(task)
    row = dict(instance_id=task, title=cfg["title"], layer=C.task_path(task).split("/")[1],
               size=C.task_bucket(task), problem_statement=(C.task_dir(task) / "spec.md").read_text(),
               clients_supported=sorted({b["client"] for b in bases}), client_bases=bases,
               spec_bases={repo: base for repo, (base, _) in specs.BASES.items()},
               test_counts=C.task_tests(task), agent_limits={**C.AGENT_LIMITS, "timeout_s": C.agent_timeout(task)},
               **version)
    if row.keys() != PUBLIC:
        raise ValueError("unexpected public dataset fields")
    return row


def fixture_manifest(task: str, work: Path) -> list[dict]:
    """Hash the actual bytes. Never include private salts or arbitrary work-dir contents."""
    rows = []
    for kind in C.HIDDEN_DATA:
        root = C.task_data(task, kind, work)
        for path in sorted(root.rglob("*")):
            if path.is_file():
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                rows.append(dict(path=path.relative_to(work).as_posix(), sha256=digest, size=path.stat().st_size))
    return rows


def _write(path: Path, rows: list[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    if "test_counts" in table.column_names:
        # Preserve a single schema even when a component is absent across an entire split.
        counts = pa.struct([(key, pa.int64()) for key in rows[0]["test_counts"]])
        i = table.schema.get_field_index("test_counts")
        table = table.set_column(i, "test_counts", table.column(i).cast(counts))
    pq.write_table(table, path, compression="zstd")


def _card(folder: Path, private: bool, version: dict) -> None:
    configs = [{"config_name": size, "data_files": [{"split": layer, "path": f"{size}/{layer}.parquet"}
                                                    for layer in C.LAYERS]} for size in C.BUCKETS]
    if private:
        configs.append({"config_name": "references", "data_files": [{"split": "train", "path": "references.parquet"}]})
    header = yaml.safe_dump({"license": "cc0-1.0", "task_categories": ["text-generation"],
                             "size_categories": ["n<1K"], "configs": configs}, sort_keys=False)
    description = ("Private scoring inputs. Restrict access to evaluators. Never expose files or patches to agents."
                   if private else "Task statements and client scaffolds for evaluating Ethereum protocol implementations.")
    (folder / "README.md").write_text(f"""---
{header}---
# core-dev-bench

{description}

Each size has execution, consensus and cross-layer splits (`el`, `cl`, `cross`). Each row describes a synthetic BenchFork protocol change, designed to test implementation across clients.
A task is solved when all its applicable hidden checks pass. Client coverage varies by task. Scores measure the benchmark's checks and
do not establish readiness for production. Keep these evaluation data out of training sets.

Use the [EIP Bench harness](https://github.com/ethereum/eip-bench) checkout whose `dataset.lock.json` pins both packages. Generated fixtures are distributed separately to scoring hosts.

Task revision `{version['task_revision']}`. Contamination canary `{CANARY}`.

## License

EIP Bench dedicates its original dataset content to the public domain under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/).
Upstream code retains its own license.
""")


def export_dataset(out: Path, patches: Path, harness_version: str, fixtures: Path | None = None) -> int:
    """Write one public and one private row per task, and store each unique spec patch once."""
    if fixtures is not None and not fixtures.is_dir():
        raise ValueError(f"missing fixture root {fixtures}")
    from .runtime import provenance
    if not re.fullmatch("[a-f0-9]{40}", harness_version):
        raise ValueError("supply the full harness commit id")
    lock = provenance.read_lock(C.TESTSET_LOCK)
    if not lock or provenance.unlocked(lock):
        raise ValueError("missing or stale private test-set lock")
    version = dict(harness_version=harness_version, task_revision=C.revision(C.TASKS, patches), canary=CANARY)
    refs = []
    for repo, trees in specs.references().items():
        for tree in sorted(trees):
            specs.reconstruct(repo, tree, patches=patches)
            data = (patches / repo / f"{tree}.patch").read_bytes()
            refs.append(dict(repo=repo, tree=tree, patch=data, sha256=hashlib.sha256(data).hexdigest(), **version))
    _write(out / "private/references.parquet", refs)
    (out / "private/testset.lock.json").write_bytes(C.TESTSET_LOCK.read_bytes())
    tasks = C.all_tasks()
    written = 0
    counts = sorted({key for task in tasks for key in C.task_tests(task)})
    for size, layer in SPLITS:
        public, private = [], []
        for task in tasks:
            prefix = C.task_path(task) + "/"
            if not prefix.startswith(f"eip/{layer}/{size}/"):
                continue
            row = public_row(task, version)
            row["test_counts"] = {key: row["test_counts"].get(key) for key in counts}
            public.append(row)
            written += 1
            directory = C.task_dir(task)
            files = [{"path": f.relative_to(directory).as_posix(), "content": f.read_bytes(),
                      "executable": bool(f.stat().st_mode & 0o111)}
                     for f in sorted(directory.rglob("*")) if f.is_file() and f != directory / "spec.md"]
            private.append(dict(instance_id=task, files=files, **version))
        if not public:
            raise ValueError(f"empty dataset split: {size}/{layer}")
        _write(out / f"public/{size}/{layer}.parquet", public)
        _write(out / f"private/{size}/{layer}.parquet", private)
    for part in ("public", "private"):
        _card(out / part, part == "private", version)
    if fixtures:
        rows = [dict(instance_id=t, files=fixture_manifest(t, fixtures), **version) for t in tasks]
        if not any(row["files"] for row in rows):
            raise ValueError("no fixture data found")
        _write(out / "private/fixture_manifest.parquet", rows)
    if written != len(tasks):
        raise ValueError("task outside the supported splits")
    pin = {"format": 1, "revision": version["task_revision"], "harness_version": harness_version,
           "tasks": written, "testset_version": lock["version"], "testset_digest": lock["digest"],
           "files": {f.relative_to(out).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                     for f in sorted(out.rglob("*")) if f.is_file()}}
    (out / C.PIN.name).write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n")
    return written


def _path(source: str, name: str) -> Path:
    if not source.startswith("hf:"):
        return Path(source).expanduser() / name
    repo, _, revision = source[3:].partition("@")
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("use hf:org/dataset@<full commit SHA> for each Hub dataset")
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo, repo_type="dataset", revision=revision, filename=name))


def _write_task(root: Path, path: str, content: bytes, executable: bool = False) -> None:
    if not path or Path(path).is_absolute() or "\\" in path or any(p in ("", ".", "..") for p in path.split("/")):
        raise ValueError(f"unsafe task path {path}")
    dest = C.tasks_root(root) / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as f:
        f.write(content)
    dest.chmod(0o700 if executable else 0o600)


def _restore(root: Path, files: dict[str, bytes], pin: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    root.chmod(0o700)
    lock = files["private/testset.lock.json"]
    _write_task(root, "testset.lock.json", lock)
    metadata = json.loads(lock)
    if (metadata["digest"], metadata["version"]) != (pin["testset_digest"], pin["testset_version"]):
        raise ValueError("wrong test-set lock")

    def rows(name):
        for row in pq.ParquetFile(pa.BufferReader(files[name])).read().to_pylist():
            if (row["canary"] != CANARY or row["task_revision"] != pin["revision"]
                    or row["harness_version"] != pin["harness_version"]):
                raise ValueError("incompatible dataset release")
            yield row

    tasks = set()
    for size, layer in SPLITS:
        name = f"{size}/{layer}.parquet"
        public = set()
        for row in rows(f"public/{name}"):
            task = row["instance_id"]
            if not re.fullmatch("[a-z0-9-]+", task) or task in tasks:
                raise ValueError(f"invalid or duplicate task {task}")
            if row.keys() != PUBLIC or (row["size"], row["layer"]) != (size, layer):
                raise ValueError(f"unexpected public fields or split for {task}")
            tasks.add(task)
            public.add(task)
            _write_task(root, f"eip/{layer}/{size}/{task}/spec.md", row["problem_statement"].encode())
        for row in rows(f"private/{name}"):
            task = row["instance_id"]
            if task not in public:
                raise ValueError(f"unmatched private task {task}")
            public.remove(task)
            for f in row["files"]:
                _write_task(root, f"eip/{layer}/{size}/{task}/" + f["path"], f["content"], f["executable"])
        if public:
            raise ValueError(f"missing private tasks in {name}")
    if len(tasks) != pin["tasks"] or tasks != set(metadata["tasks"]):
        raise ValueError("incomplete task set")
    expected = {(repo, tree) for repo, trees in specs.references(C.tasks_root(root)).items() for tree in trees}
    for row in rows("private/references.parquet"):
        repo, tree, data = row["repo"], specs.check_tree(row["tree"]), row["patch"]
        if (repo, tree) not in expected or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"invalid spec patch {tree}")
        expected.remove((repo, tree))
        dest = root / "spec-patches" / repo
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / f"{tree}.patch").open("xb") as f:
            f.write(data)
    if expected:
        raise ValueError(f"incomplete private spec set, missing {min(expected)}")
    (root / "src").symlink_to(C.REPO / "src", target_is_directory=True)
    (root / ".dataset").write_text(pin["revision"])
    C.verify_install(root, pin)


def install(source: str, private: str | None = None) -> Path:
    """Verify all bytes against the harness pin before parsing any Parquet or installing verifier code."""
    if private is None:
        if source.startswith("hf:"):
            raise ValueError("Hub scoring requires --private-dataset hf:org/private@<full commit SHA>")
        source, private = str(Path(source) / "public"), str(Path(source) / "private")
    pin = json.loads(C.PIN.read_bytes())
    if pin["format"] != 1:
        raise ValueError("unsupported dataset format")
    files = {}
    for name, digest in pin["files"].items():
        part, rel = name.split("/", 1)
        data = _path({"public": source, "private": private}[part], rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
        files[name] = data

    def complete(root):
        if not root.exists():
            return False
        C.verify_install(root, pin)
        return True

    return build_once(C.dataset_root(pin), complete, lambda tmp: _restore(tmp, files, pin))
