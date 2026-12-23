"""scripts/strip_hidden.py: a results backup stripped of its hidden test data (issue #326), on a synthetic checkout."""
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT, RESTORE = ROOT / "scripts" / "strip_hidden.py", ROOT / "scripts" / "restore_rows.py"
pytestmark = pytest.mark.skipif(not shutil.which("zstd"), reason="needs the zstd CLI")

EL_ROW = "small/m/el/log-data-limit/geth+prysm"
CL_ROW = "large/m/cl/coded-block-propagation-slashing"
MAC_ROW = "large/m/el/riscv-native-vm"
DONE_ROW = "medium/m/el/access-list-cap/geth+prysm"
VISIBLE = [("fixtures-visible", None), ("fixtures-visible/state", None), ("fixtures-visible/block", None),
           ("fixtures-visible/state/seen.json", b'{"seen": {}}'), ("fixtures-visible/block/hidden.json", b"{}")]
HIDDEN = [("hidden", None), ("hidden/state", None), ("hidden/block", None),
          ("hidden/state/secret.json", b'{"secret": {}}'), ("hidden/block/secret2.json", b'{"secret2": {}}')]
BRANCHES = ("consensus-specs-large.bundle", "execution-specs-large.bundle", "refs.txt")


def _archive(path: Path, members: list[tuple[str, bytes | None]]) -> None:
    """An inputs.tar.zst of `members` (name, content, or None for a directory), in this order."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name, data in members:
            ti = tarfile.TarInfo(name)
            if data is None:
                ti.type, ti.mode = tarfile.DIRTYPE, 0o755
            else:
                ti.size = len(data)
            t.addfile(ti, None if data is None else io.BytesIO(data))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(subprocess.run(["zstd", "-q", "-c"], input=buf.getvalue(), capture_output=True, check=True).stdout)


def _members(path: Path) -> dict[str, bytes | None]:
    raw = subprocess.run(["zstd", "-dqc", str(path)], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        return {m.name: t.extractfile(m).read() if m.isfile() else None for m in t.getmembers()}


def _tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and ".git" not in p.relative_to(root).parts}


def _manifest(tree: dict[str, bytes]) -> dict:
    """MANIFEST.json as the export wrote it: the bytes and sha256 of every other file."""
    return {k: {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()} for k, b in tree.items()
            if k != "MANIFEST.json"}


def _strip(res: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), str(res), *args], capture_output=True, text=True)


@pytest.fixture
def backup(tmp_path) -> Path:
    """A results checkout: an EL row whose archive holds the run's hidden fixtures, a CL row with the empty split of a
    run without EL fixtures, an EL row archived by a macOS tar (./ names, the AppleDouble ._hidden entry), a row
    without hidden/, and harness/ with its deploys and the spec branch bundles."""
    res = tmp_path / "res"
    _archive(res / EL_ROW / "inputs.tar.zst", VISIBLE + HIDDEN)
    _archive(res / CL_ROW / "inputs.tar.zst", VISIBLE[:3] + HIDDEN[:3])
    _archive(res / MAC_ROW / "inputs.tar.zst",
             [("./._hidden", b"xattrs")] + [(f"./{n}", d) for n, d in HIDDEN + VISIBLE])
    _archive(res / DONE_ROW / "inputs.tar.zst", VISIBLE)
    (res / EL_ROW / "attempt.json").write_text(json.dumps({"harness": "codex", "model": "m", "exit": 0,
                                                           "run": "log-data-limit-codex-m-split1-1797000000"}))
    (res / EL_ROW / "geth.diff").write_text("")
    for f in BRANCHES:
        (res / "harness" / "spec-branches").mkdir(parents=True, exist_ok=True)
        (res / "harness" / "spec-branches" / f).write_bytes(f"private {f}".encode())
    (res / "harness" / "deploys.json").write_text('{"deploys": []}')
    (res / "MANIFEST.json").write_text(json.dumps(_manifest(_tree(res)), indent=1, sort_keys=True))
    return res


def test_dry_run_prints_what_it_would_strip_and_writes_nothing(backup):
    before = _tree(backup)
    branches = sum(len(before[f"harness/spec-branches/{f}"]) for f in BRANCHES)
    r = _strip(backup)
    assert r.returncode == 0, r.stderr
    assert _tree(backup) == before
    assert r.stdout.splitlines() == [
        f"{CL_ROW}/inputs.tar.zst: would drop hidden/ (0 files, 0 bytes), kept 0 files",
        f"{MAC_ROW}/inputs.tar.zst: would drop hidden/ (3 files, 35 bytes), kept 2 files",
        f"{EL_ROW}/inputs.tar.zst: would drop hidden/ (2 files, 29 bytes), kept 2 files",
        f"harness/spec-branches/: would remove 3 files, {branches} bytes",
        "MANIFEST.json: would update 3 archive entries, would drop 3 harness/spec-branches/ entries",
        "would strip 3 archives, 1 without hidden/, 0 failed. Dry run, nothing written: rerun with --apply to write."]


def test_apply_strips_the_hidden_fixtures_and_the_spec_branches_and_keeps_the_rest(backup, tmp_path):
    before = _tree(backup)
    r = _strip(backup, "--apply")
    assert r.returncode == 0, r.stderr
    after = _tree(backup)
    assert _members(backup / EL_ROW / "inputs.tar.zst") == dict(VISIBLE)
    assert _members(backup / CL_ROW / "inputs.tar.zst") == dict(VISIBLE[:3])
    assert _members(backup / MAC_ROW / "inputs.tar.zst") == {f"./{n}": d for n, d in VISIBLE}
    assert list(_members(backup / MAC_ROW / "inputs.tar.zst")) == [f"./{n}" for n, _ in VISIBLE]   # in its order
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    assert changed == ({f"{row}/inputs.tar.zst" for row in (EL_ROW, CL_ROW, MAC_ROW)} | {"MANIFEST.json"}
                       | {f"harness/spec-branches/{f}" for f in BRANCHES})
    assert not (backup / "harness" / "spec-branches").exists() and "harness/deploys.json" in after
    assert json.loads(after["MANIFEST.json"]) == _manifest(after)        # still the bytes and sha256 of every file
    assert f"{EL_ROW}/inputs.tar.zst: dropped hidden/ (2 files, 29 bytes), kept 2 files, " in r.stdout
    assert "stripped 3 archives, 1 without hidden/, 0 failed\n" in r.stdout
    again = _strip(backup, "--apply")                                    # nothing left to change
    assert again.returncode == 0 and _tree(backup) == after
    assert again.stdout == "stripped 0 archives, 4 without hidden/, 0 failed\n"
    rows = tmp_path / "rows.txt"                                         # a stripped row still restores for a rescore
    rows.write_text(EL_ROW + "\n")
    subprocess.run([sys.executable, str(RESTORE), str(backup), str(tmp_path / "runs"), str(rows)], check=True,
                   capture_output=True)
    run = tmp_path / "runs" / "log-data-limit-codex-m-split1-1797000000"
    assert (run / "fixtures-visible" / "state" / "seen.json").read_bytes() == b'{"seen": {}}'
    assert not (run / "hidden").exists()


def test_a_manifest_entry_left_stale_by_an_interrupted_run_is_set_again(backup):
    assert _strip(backup, "--apply").returncode == 0
    m = json.loads((backup / "MANIFEST.json").read_text())
    m[f"{EL_ROW}/inputs.tar.zst"] = {"bytes": 1, "sha256": "0" * 64}   # archive replaced, manifest not yet written
    (backup / "MANIFEST.json").write_text(json.dumps(m, indent=1, sort_keys=True))
    r = _strip(backup, "--apply")
    assert r.returncode == 0 and "MANIFEST.json: updated 1 archive entries, dropped 0" in r.stdout
    tree = _tree(backup)
    assert json.loads(tree["MANIFEST.json"]) == _manifest(tree)


def test_an_unreadable_archive_is_left_as_it_is_and_fails_the_run(backup):
    bad = backup / "small" / "m" / "el" / "access-list-cap" / "reth+prysm" / "inputs.tar.zst"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not zstd")
    r = _strip(backup, "--apply")
    assert r.returncode == 1 and "small/m/el/access-list-cap/reth+prysm/inputs.tar.zst: left as it is" in r.stderr
    assert bad.read_bytes() == b"not zstd" and _members(backup / EL_ROW / "inputs.tar.zst") == dict(VISIBLE)
    assert "stripped 3 archives, 1 without hidden/, 1 failed" in r.stdout and not list(backup.rglob("*.tmp"))


def test_a_sparse_checkout_is_refused(backup):
    subprocess.run(["git", "init", "-q", str(backup)], check=True)
    for setting in (["core.repositoryformatversion", "1"], ["extensions.worktreeConfig", "true"],
                    ["--worktree", "core.sparseCheckout", "true"]):   # where `git sparse-checkout` writes it
        subprocess.run(["git", "-C", str(backup), "config", *setting], check=True)
    before = _tree(backup)
    r = _strip(backup, "--apply")
    assert r.returncode == 1 and "sparse checkout" in r.stderr and _tree(backup) == before
