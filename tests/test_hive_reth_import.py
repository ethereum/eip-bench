"""patches/hive/reth.patch: how Hive's reth.sh imports a chain whose block before the last one is invalid.

2026-11-30: the combined import of such a chain unwinds the whole range, so reth.sh imported it again from genesis one
file per `reth import` run (~0.5-1 s each). The anchored-transactions fixtures with 100-130 blocks then did not start
within Hive's per-test budget on a busy host ("failed at setup twice with no client-side cause"), and every Reth
candidate that passed all of its direct tests was left unscored. The import branch is taken from the patch itself and
run with a stub `reth` that logs what the real one logs (crates/cli/commands/src/import.rs)."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")


def _bash_version() -> tuple[int, int]:
    out = subprocess.run([BASH, "-c", 'echo "${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"'], capture_output=True, text=True)
    major, minor = out.stdout.split()
    return int(major), int(minor)


# reth.sh runs under the image's bash 5 and uses ${BLOCKS[-1]} (bash >= 4.3; macOS ships 3.2)
pytestmark = pytest.mark.skipif(not BASH or _bash_version() < (4, 3), reason="needs bash >= 4.3 (reth.sh's own shell)")

STUB = r'''
reth() {
  echo "$*" >> calls.log
  case "$1" in
    init) return 0 ;;
    import)
      f="${@: -1}"
      case "$(basename "$f")" in
        combined.rlp)
          case "$MODE" in
            bad*) echo "INFO Stopped at last valid block 0 due to invalid block ${MODE#bad} in file: $f. Imported 0 blocks, 0 transactions" ;;
            rcfail) echo "ERROR Chain was partially imported"; return 1 ;;
          esac ;;
        prefix.rlp)
          tr '\n' ' ' < "$f" > prefix.content
          [ "$PREFIX" = fail ] && echo "INFO Stopped at last valid block 0 due to invalid block 7 in file: $f" ;;
      esac
      return 0 ;;
  esac
}
'''


def _import_branch() -> str:
    """The new side of reth.sh's multi-block import branch, from `cat ... > "combined.rlp"` to its closing `fi`."""
    text = (ROOT / "patches" / "hive" / "reth.patch").read_text()
    body = text.split("diff --git a/clients/reth/reth.sh b/clients/reth/reth.sh", 1)[1]
    new = [ln[1:] for ln in body.splitlines() if ln[:1] in (" ", "+") and not ln.startswith("+++")]
    start = next(i for i, ln in enumerate(new) if '> "combined.rlp"' in ln)
    end = next(i for i in range(start, len(new)) if new[i] == "    fi")
    return "\n".join(new[start:end + 1]) + "\n"


def _run(tmp_path: Path, n: int, mode: str, prefix: str = "ok") -> tuple[list[str], str]:
    blocks = tmp_path / "blocks"
    blocks.mkdir()
    for i in range(1, n + 1):
        (blocks / f"{i:04d}.rlp").write_text(f"B{i}\n")
    (tmp_path / "branch.sh").write_text(_import_branch())
    script = ("set +ex\n" + STUB + 'DATADIR="$PWD/data"; mkdir -p "$DATADIR"; FLAGS="--datadir $DATADIR"; reth=reth\n'
              'BLOCKS=( "$PWD"/blocks/*.rlp )\nsource ./branch.sh\n')
    subprocess.run([BASH, "-c", script], cwd=tmp_path, env={"MODE": mode, "PREFIX": prefix, "PATH": "/usr/bin:/bin"},
                   check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
    calls = (tmp_path / "calls.log").read_text().splitlines()
    content = (tmp_path / "prefix.content").read_text().strip() if (tmp_path / "prefix.content").exists() else ""
    return calls, content


def _singles(calls: list[str]) -> list[str]:
    return [re.sub(r".*/blocks/", "", c) for c in calls if c.startswith("import") and "/blocks/" in c]


def test_the_blocks_before_the_bad_one_go_in_one_import(tmp_path):
    calls, prefix = _run(tmp_path, 131, "bad130")
    assert prefix == " ".join(f"B{i}" for i in range(1, 130))      # files 1-129 = blocks 1-129, in order
    assert _singles(calls) == ["0130.rlp", "0131.rlp"]             # the invalid block, then its valid sibling
    assert sum(c.startswith("init") for c in calls) == 1


def test_a_valid_chain_imports_the_last_block_alone(tmp_path):
    calls, prefix = _run(tmp_path, 131, "ok")
    assert prefix == "" and _singles(calls) == ["0131.rlp"]
    assert not any(c.startswith("init") for c in calls)


def test_a_failed_combined_import_imports_every_file_alone(tmp_path):
    calls, prefix = _run(tmp_path, 131, "rcfail")
    assert prefix == "" and _singles(calls) == [f"{i:04d}.rlp" for i in range(1, 132)]


def test_a_failed_prefix_import_starts_over_file_by_file(tmp_path):
    calls, _ = _run(tmp_path, 131, "bad130", prefix="fail")
    assert _singles(calls) == [f"{i:04d}.rlp" for i in range(1, 132)]
    assert sum(c.startswith("init") for c in calls) == 2


def test_a_bad_first_block_or_unknown_number_imports_every_file_alone(tmp_path):
    for mode in ("bad1", "bad999"):
        d = tmp_path / mode
        d.mkdir()
        calls, prefix = _run(d, 5, mode)
        assert prefix == "" and _singles(calls) == [f"{i:04d}.rlp" for i in range(1, 6)]
