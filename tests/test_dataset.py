"""Dataset boundaries and offline Parquet round trip, with synthetic private patches."""
import hashlib
import json
import re

import pytest
import yaml

from eip_bench import config as C
from eip_bench import dataset as D
from eip_bench.workspace import specs


def test_public_allowlist_and_no_hidden_files():
    row = D.public_row("bid-burn", dict(harness_version="a", task_revision="b", canary=D.CANARY))
    assert set(row) == D.PUBLIC
    assert row["problem_statement"] == (C.task_dir("bid-burn") / "spec.md").read_text()
    assert {"pyspec_tree", "verifiers", "erratum", "files", "tags", "hidden_exclude"}.isdisjoint(row)
    assert C.pyspec_tree("bid-burn") not in json.dumps(row)
    assert all(len(b["commit"]) == 40 for b in row["client_bases"])


def test_loader_rejects_untrusted_code_and_paths(tmp_path):
    for path in ("../../other", "/absolute", "a/../b", "a//b", "a\\b"):
        with pytest.raises(ValueError, match="unsafe"):
            D._write_task(tmp_path, path, b"payload")
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="full commit SHA"):
        D._path("hf:org/core-dev-bench@main", "file")
    with pytest.raises(ValueError, match="private-dataset"):
        D.install("hf:org/core-dev-bench@" + "a" * 40)


def test_manifest_hashes_content_not_just_size(tmp_path):
    f = C.task_data("bid-burn", "cl-vectors", tmp_path) / "file"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"abc")
    before = D.fixture_manifest("bid-burn", tmp_path)
    assert before[0]["sha256"] == hashlib.sha256(b"abc").hexdigest()
    f.write_bytes(b"def")
    assert D.fixture_manifest("bid-burn", tmp_path) != before


def test_release_pin():
    pin = json.loads(C.PIN.read_bytes())
    assert pin["format"] == 1 and pin["tasks"] == 195
    assert re.fullmatch("[0-9a-f]{40}", pin["harness_version"])
    hashes = [pin["revision"], pin["testset_digest"], *pin["files"].values()]
    assert all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
    required = {f"{part}/{size}/{layer}.parquet" for part in ("public", "private") for size, layer in D.SPLITS}
    required.update({"public/README.md", "private/README.md", "private/references.parquet", "private/testset.lock.json"})
    assert required <= pin["files"].keys() <= required | {"private/fixture_manifest.parquet"}
    assert not C.tasks_root(C.REPO).exists()


@pytest.fixture
def release(tmp_path, monkeypatch):
    """Exercise the real format in CI without the private corpus or any Git checkout."""
    pytest.importorskip("pyarrow.parquet")
    from eip_bench.runtime import provenance
    src = tmp_path / "author"
    out = tmp_path / "out"
    tasks = C.tasks_root(src)
    refs = src / "spec-patches"
    monkeypatch.setattr(C, "TASKS", tasks)
    monkeypatch.setattr(C, "TESTSET_LOCK", tasks / "testset.lock.json")
    monkeypatch.setattr(C, "REPO", tmp_path / "harness")
    monkeypatch.setattr(C, "WORK", tmp_path / "work")
    monkeypatch.setattr(C, "PIN", tmp_path / C.PIN.name)
    monkeypatch.setattr(D, "_client_bases", lambda task: [])
    monkeypatch.setattr(specs, "reconstruct", lambda *a, **kw: None)
    C._index.cache_clear()
    for size, layer in D.SPLITS:
        d = tasks / "eip" / layer / size / f"sample-{size}-{layer}"
        (d / "verifiers").mkdir(parents=True)
        (d / "task.yaml").write_text("title: Sample\n")
        (d / "tests.json").write_text('{"pair": 3}')
        (d / "spec.md").write_text("sample prompt")
        f = d / "verifiers" / "pair.py"
        f.write_text("# private verifier")
        f.chmod(0o700)
    C.TESTSET_LOCK.write_text(provenance.dump_lock(provenance.next_lock(None)))
    for repo, trees in specs.references().items():
        (refs / repo).mkdir(parents=True)
        for tree in trees:
            (refs / repo / f"{tree}.patch").write_bytes(b"private reference")
    try:
        assert D.export_dataset(out, refs, "a" * 40) == len(D.SPLITS)
        C.PIN.write_bytes((out / C.PIN.name).read_bytes())
        yield out
    finally:
        C._index.cache_clear()


def test_dataset_cards_declare_cc0(release):
    for part in ("public", "private"):
        _, header, body = (release / part / "README.md").read_text().split("---\n", 2)
        assert yaml.safe_load(header)["license"] == "cc0-1.0"
        assert "[CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)" in body
        assert "Upstream code retains its own license." in body
        assert "needs licensing review" not in body


def test_offline_round_trip(release):
    import pyarrow.parquet as pq
    for size, layer in D.SPLITS:
        table = pq.read_table(release / "public" / size / f"{layer}.parquet")
        assert set(table.column_names) == D.PUBLIC
        assert "private" not in str(table.to_pylist())
        assert table.num_rows == 1
    installed = D.install(str(release))
    assert D.install(str(release / "public"), str(release / "private")) == installed
    assert C.content_hash(C.tasks_root(installed)) == C.content_hash(C.TASKS)
    assert (installed / "src").resolve() == C.REPO / "src"
    assert not (C.REPO / ".git").exists()


@pytest.mark.parametrize("rel", ["private/references.parquet", "private/testset.lock.json",
                                 "private/medium/cl.parquet", "public/small/el.parquet"])
def test_refuse_untrusted_bytes_even_with_supplied_pin(release, rel):
    (release / rel).write_bytes(b"modified")
    (release / C.PIN.name).write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        D.install(str(release))
    assert not C.dataset_root(json.loads(C.PIN.read_bytes())).exists()


@pytest.mark.parametrize("pattern", ["**/pair.py", "**/*.patch"])
def test_check_warm_cache(release, pattern):
    root = D.install(str(release))
    next(root.glob(pattern)).write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        D.install(str(release))


def test_reject_mixed_revisions(release):
    pin = json.loads(C.PIN.read_bytes())
    pin["revision"] = "0" * 64
    C.PIN.write_text(json.dumps(pin))
    with pytest.raises(ValueError, match="incompatible dataset"):
        D.install(str(release))


def test_default_scaffolds_are_exported_without_fetching_clients(tmp_path, monkeypatch):
    from eip_bench import clients
    from eip_bench.workspace import base_trees

    subset = {name: clients.get(name) for name in ("geth", "prysm")}
    monkeypatch.setattr(clients, "CLIENTS", subset)
    monkeypatch.setattr(C, "task_layers", lambda _: ("el", "cl"))
    monkeypatch.setattr(C, "task_dir", lambda _: tmp_path)
    monkeypatch.setattr(base_trees, "task_dir", lambda _: tmp_path)
    (tmp_path / "task.yaml").write_text(
        f"bases:\n  go_ethereum: {{commit: {C.GETH_PIN}, patches: [benchfork]}}\n"
        f"  prysm: {{commit: {C.PRYSM_PIN}, patches: [benchfork, prysm-base.patch]}}\n"
    )
    (tmp_path / "prysm-base.patch").write_text("task overlay")
    geth, prysm = D._client_bases("example")
    assert geth["patches"] == [{"name": "benchfork.patch", "content": (C.PATCHES / "go-ethereum/benchfork.patch").read_text()}]
    assert prysm["patches"] == [
        {"name": "benchfork.patch", "content": (C.PATCHES / "prysm/benchfork.patch").read_text()},
        {"name": "prysm-base.patch", "content": "task overlay"},
    ]
