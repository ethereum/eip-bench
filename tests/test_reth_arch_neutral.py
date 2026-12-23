"""Scored Reth builds compile out reth's x86_64-only error-size asserts (crates/errors/src/error.rs), so a candidate
builds or fails the same on the arm64 and the x86_64 scoring hosts."""
import shutil
import subprocess

import pytest

from eip_bench.clients import reth as R

SRC = """// Some types are used a lot. Make sure they don't unintentionally get bigger.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
mod size_asserts {
    use super::*;
    static_assert_size!(ConsensusError, 48);
}
"""


@pytest.mark.skipif(shutil.which("perl") is None, reason="no perl")
def test_size_asserts_are_compiled_out(tmp_path):
    f = tmp_path / "work" / "reth" / "crates" / "errors" / "src" / "error.rs"
    f.parent.mkdir(parents=True)
    f.write_text(SRC)
    cmd = R.ARCH_NEUTRAL.replace(f"{R.WORKDIR}/", f"{tmp_path}/work/")
    subprocess.run(["bash", "-c", cmd], check=True)
    out = f.read_text()
    assert "#[cfg(any())]\nmod size_asserts" in out and "x86_64" not in out
    subprocess.run(["bash", "-c", cmd], check=True)              # idempotent; a missing file is not an error
    assert f.read_text() == out
    subprocess.run(["bash", "-c", R.ARCH_NEUTRAL.replace(f"{R.WORKDIR}/", f"{tmp_path}/none/")], check=True)


def test_put_trees_neutralizes_only_with_the_reth_tree(monkeypatch, tmp_path):
    seen = []
    box = R.Box.__new__(R.Box)
    box.name = "x"
    monkeypatch.setattr(R, "_docker", lambda *a, **k: subprocess.CompletedProcess(a, 0, b"", b""))
    monkeypatch.setattr(R.Box, "sh", lambda self, script, timeout: (seen.append(script), (0, "", False))[1])
    (tmp_path / "t").mkdir()
    box.put_trees({"reth": tmp_path / "t"})
    box.put_trees({"evm2": tmp_path / "t"})
    assert R.ARCH_NEUTRAL in seen[0] and R.ARCH_NEUTRAL not in seen[1]
