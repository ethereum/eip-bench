"""scripts/restore_rows.py: run dirs for a rescore (`run --replay`), rebuilt from eip-bench-results row folders."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from eip_bench.clients import of_run
from eip_bench.workspace.patch import effective_patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "restore_rows.py"
GETH_DIFF = "diff --git a/core/x.go b/core/x.go\n--- a/core/x.go\n+++ b/core/x.go\n@@ -1 +1 @@\n-a\n+b\n"


def _row(res: Path, rel: str, run: str, diffs: dict[str, str], **attempt) -> Path:
    """A row folder as the backup has it (score.json and scoring.eval are not read)."""
    d = res / rel
    d.mkdir(parents=True)
    (d / "attempt.json").write_text(json.dumps({"harness": "codex", "model": "m", "exit": 0, **attempt, "run": run}))
    (d / "score.json").write_text("{}")
    (d / "spec.md").write_text("# The EIP\n")
    for name, text in diffs.items():
        (d / f"{name}.diff").write_text(text)
    return d


def _restore(tmp_path: Path, rows: list[str]) -> list[list[str]]:
    (tmp_path / "rows.txt").write_text("\n".join(rows) + "\n\n")
    out = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / "res"), str(tmp_path / "runs"),
                          str(tmp_path / "rows.txt")], capture_output=True, text=True, check=True).stdout
    return [line.split("\t") for line in out.splitlines()]


def test_restore_rows_rebuilds_run_dirs_that_replay_their_diffs(tmp_path):
    res = tmp_path / "res"
    small = "small/m/el/access-list-cap/geth+prysm"
    large = "large/m/cl/multi-proposer-braid@geth+lighthouse"
    _row(res, small, "access-list-cap-codex-m-split1-1797000000", {"geth": GETH_DIFF})
    _row(res, large, "multi-proposer-braid-codex-m-geth-lighthouse-split1-1797000001", {"geth": "", "lighthouse": "x\n"},
         clients={"el": "geth", "cl": "lighthouse"})
    got = _restore(tmp_path, [small, large])
    runs = tmp_path / "runs"
    assert got == [[small, str(runs / "access-list-cap-codex-m-split1-1797000000"), "access-list-cap", "geth", "prysm"],
                   [large, str(runs / "multi-proposer-braid-codex-m-geth-lighthouse-split1-1797000001"),
                    "multi-proposer-braid", "geth", "lighthouse"]]
    d = Path(got[0][1])
    assert sorted(p.name for p in d.iterdir()) == ["final.geth.diff", "geth", "result.json", "spec.md"]
    assert json.loads((d / "result.json").read_text()) == {"harness": "codex", "model": "m", "exit": 0}
    assert not any((d / "geth").iterdir()) and effective_patch(d, "geth") == GETH_DIFF.encode()
    lh = Path(got[1][1])
    assert of_run(lh).to_json() == {"el": "geth", "cl": "lighthouse"} and effective_patch(lh, "lighthouse") == b"x\n"
    (d / "spec.md").write_text("kept")                  # a run dir that is there already is kept
    assert _restore(tmp_path, [small]) == got[:1] and (d / "spec.md").read_text() == "kept"
    assert not list(runs.glob("*.tmp"))


@pytest.mark.skipif(not shutil.which("zstd"), reason="needs the zstd CLI")
def test_restore_rows_unpacks_the_visible_fixtures_and_never_the_hidden_ones(tmp_path):
    """fixtures-visible/ is restored. hidden/ never is, even from an archive a backup has not been stripped of (the
    scorer rebuilds the hidden set from the host's fixtures: scored_tree.hidden_fixtures)."""
    res = tmp_path / "res"
    rel = "small/m/el/access-list-cap/geth+prysm"
    src = _row(res, rel, "access-list-cap-codex-m-split1-1797000002", {"geth": GETH_DIFF})
    inputs = tmp_path / "inputs"
    for f in ("fixtures-visible/state_tests/a.json", "hidden/block_tests/b.json"):
        (inputs / f).parent.mkdir(parents=True, exist_ok=True)
        (inputs / f).write_text("{}")
    tar = subprocess.Popen(["tar", "-cf", "-", "-C", str(inputs), "fixtures-visible", "hidden"], stdout=subprocess.PIPE)
    subprocess.run(["zstd", "-q", "-o", str(src / "inputs.tar.zst")], stdin=tar.stdout, check=True)
    tar.stdout.close()
    assert tar.wait() == 0
    d = Path(_restore(tmp_path, [rel])[0][1])
    assert (d / "fixtures-visible/state_tests/a.json").is_file() and not (d / "hidden").exists()
    # the transcript too (H6, #317): the replay reads from it whether the attempt ended in an agent infra failure
    shutil.rmtree(d)
    line = '{"type": "result", "is_error": true, "result": "API Error: 529 Overloaded"}\n'
    subprocess.run(["zstd", "-q", "-o", str(src / "transcript.jsonl.zst")], input=line.encode(), check=True)
    d = Path(_restore(tmp_path, [rel])[0][1])
    assert (d / "transcript.jsonl").read_text() == line
    (src / "inputs.tar.zst").write_bytes(b"not zstd")
    shutil.rmtree(d)
    r = subprocess.run([sys.executable, str(SCRIPT), str(res), str(tmp_path / "runs"), str(tmp_path / "rows.txt")],
                       capture_output=True, text=True)
    assert r.returncode and "unpacking failed" in r.stderr and not d.exists()
