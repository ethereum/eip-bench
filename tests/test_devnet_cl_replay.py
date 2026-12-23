"""Offline tests of the opt-in pyspec replay scenario `pair_cl_states_valid_per_pyspec` (no Docker, no pyspec build)."""
import subprocess
import sys
from pathlib import Path

import pytest

from eip_bench.config import all_tasks, task_dir
from eip_bench.devnet import cl_replay as R
from eip_bench.devnet import scenarios as S
from eip_bench.errors import HarnessError

REPO = Path(__file__).resolve().parents[1]


def test_listed_by_cl_tasks_with_a_pyspec_reference():
    from eip_bench.config import task_config, task_layers
    assert R.NAME in S.SCENARIOS and S.SCENARIOS[R.NAME].phase == S.FINAL
    listing = [t for t in all_tasks() if (task_dir(t) / "pair.json").is_file() and R.NAME in S.pair_groups(t)]
    assert {"ptc-inclusion-reward", "ptc-global-sampling", "slashed-attester-no-credit", "exit-cancels-partials", "sync-reward-once", "attester-seed-lookback", "slashed-stake-uncounted", "missed-proposal-penalty", "slashed-exit-priority", "block-counted-delay"} <= set(listing)   # and any newer CL task that lists it
    for t in listing:
        assert "cl" in task_layers(t) and task_config(t)["pyspec_tree"]


def test_task_specs_ref(monkeypatch):
    assert R.task_specs_ref("ptc-inclusion-reward") == "5dea88684f050f664eee7f717b3fc48cb643eac7"
    monkeypatch.setattr(R, "pyspec_tree", lambda task: None)
    with pytest.raises(HarnessError, match="pyspec_tree"):
        R.task_specs_ref("ptc-inclusion-reward")


def test_pyspec_environment_failures_are_harness_errors(monkeypatch, tmp_path):
    """A pyspec tree that cannot be exported or built is the harness's failure, never a failed scenario."""
    monkeypatch.setattr(R, "CACHE", tmp_path)

    def export(*a, **k):
        raise RuntimeError("git archive failed")
    monkeypatch.setattr(R, "spec_tree", export)
    with pytest.raises(HarnessError, match="git archive failed"):
        R.spec_python("5dea88684f050f664eee7f717b3fc48cb643eac7")
    tree = tmp_path / "tree"
    tree.mkdir()
    monkeypatch.setattr(R, "spec_tree", lambda *a, **k: tree)
    monkeypatch.setattr(R.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(cmd, 1, "", "uv: no network"))
    with pytest.raises(HarnessError, match="pyspec build"):
        R.spec_python("5dea88684f050f664eee7f717b3fc48cb643eac7")


def test_oracle_config_parsing(tmp_path):
    from eip_bench.devnet.config import ForkParams, cl_config
    cfg = cl_config(ForkParams(), 32)
    p = tmp_path / "config.yaml"
    p.write_text("".join(f"{k}: {v}\n" for k, v in cfg.items()))
    sys.path.insert(0, str(Path(R.__file__).parent))
    try:
        import cl_replay_oracle as O
    finally:
        sys.path.pop(0)
    got = O.load_config(p)
    assert got["BENCHFORK_FORK_EPOCH"] == "2" and got["BENCHFORK_FORK_VERSION"] == "0x080000a1"
    assert got["SHARD_COMMITTEE_PERIOD"] == "4" and got["PRESET_BASE"] == "minimal"
