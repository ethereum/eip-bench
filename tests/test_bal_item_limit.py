"""task.yaml `bal_item_limit`: the EIP-7928 block access list item limit a task's spec sets in place of EIP-7928's own
(`gas_limit // 2000`), and the one place the harness reads it: Reth's strict fixture checks without an engine verdict.

2026-12-12: parallel-execution-waves raises the limit 4x. geth's `evm blocktest` (InsertChain) and nethtest
(BlockValidator) only run the candidate's own block validation, which implements it; Reth's `blocktest-no-engine`
(attacks, perf_scale, resource, diff_fuzz, byzantine_security) judged it with alloy-eip7928's default, so every Reth row
failed the task's valid over-default blocks (attack_4x_bal_item_cap_valid_block, dos_4x_raw_gas_high_bal_items,
dos_16wide_conflict_storm, dos_deep_reverted_frame_read_storm). Offline."""
import re
from pathlib import Path

import pytest

from eip_bench import config
from eip_bench.config import all_tasks, bal_item_limit
from eip_bench.workspace import scored_tree as ST

SRC = Path(__file__).resolve().parents[1] / "src" / "eip_bench"


def test_parallel_execution_waves_declares_its_specs_limit_and_no_other_task_does():
    """The audit of 2026-12-12 (every task's spec and every fixture tree, blocks over `gas_limit // 2000`):
    parallel-execution-waves sets `bal_items <= (4 * gas_limit) // 2000` from BenchFork on. state-expiry-revival changes
    what is counted (STATE_EXPIRY_ADDRESS and a rollover's index-0-only accounts left out), not the limit, and none of
    its no-engine fixtures goes over the default; bal-size-cap adds a byte cap; batch-sload's declared ranges are
    ordinary storage reads. A task that changes the limit later must declare it here too."""
    assert bal_item_limit("parallel-execution-waves") == (4, 2000)
    assert [t for t in all_tasks() if bal_item_limit(t)] == ["parallel-execution-waves"]
    spec = (config.task_dir("parallel-execution-waves") / "spec.md").read_text()
    assert "bal_items <= (MAX_RAW_GAS_MULTIPLIER * header.gas_limit) // GAS_BLOCK_ACCESS_LIST_ITEM" in spec
    assert re.search(r"`MAX_RAW_GAS_MULTIPLIER` \| `4` \|", spec) and "`GAS_BLOCK_ACCESS_LIST_ITEM = 2_000`" in spec


@pytest.mark.parametrize("raw", [{"gas_limit_multiplier": 0, "item_cost": 2000}, {"gas_limit_multiplier": 4},
                                 {"gas_limit_multiplier": 4, "item_cost": 0}, {"gas_limit_multiplier": "x", "item_cost": 1},
                                 {"gas_limit_multiplier": 4, "item_cost": 2000, "from": "BenchFork2"}, [4, 2000]])
def test_a_malformed_declaration_is_refused(monkeypatch, raw):
    monkeypatch.setattr(config, "task_config", lambda task: {"bal_item_limit": raw})
    with pytest.raises(ValueError, match="bal_item_limit"):
        bal_item_limit("some-task")


def test_direct_passes_its_block_args_to_blockchain_tests_only(tmp_path, monkeypatch):
    """run_hidden(block_args=...): the options go to every blockchain-test file, before the file, and never to a state
    test; without them the command line is exactly as before (geth, Nethermind, undeclared Reth tasks)."""
    evm = tmp_path / "evm"            # reports its whole command line
    evm.write_text('#!/bin/sh\nprintf \'[{"name": "t", "pass": true, "fork": "BenchFork", "error": "%s"}]\' "$*"\n')
    evm.chmod(0o755)
    for k in ("state", "block"):
        (tmp_path / "hidden" / k).mkdir(parents=True)
        (tmp_path / "hidden" / k / "g.json").write_text('{"t": {}}')
    seen, real = {}, ST._evm_stdout

    def spy(evm_, subcmd, f, timeout, image, args=()):
        seen[subcmd] = real(evm_, subcmd, f, timeout, image, args)
        return seen[subcmd]
    monkeypatch.setattr(ST, "_evm_stdout", spy)
    assert ST.run_hidden(evm, tmp_path / "hidden", block_args=("--bal-item-limit", "4/2000"))["hidden_pass"] == 2
    assert '"blocktest --bal-item-limit 4/2000 ' in seen["blocktest"] and seen["blocktest"].count("g.json") == 1
    assert '"statetest ' in seen["statetest"] and "--bal-item-limit" not in seen["statetest"]
    ST.run_hidden(evm, tmp_path / "hidden")
    assert '"blocktest ' in seen["blocktest"] and "--bal-item-limit" not in seen["blocktest"]


def test_only_the_reth_adapter_reads_the_declaration():
    """geth's and Nethermind's fixture runners hold blocks to the candidate's own validation alone (no harness bound to
    configure): the declaration is read by config and clients.reth only."""
    readers = sorted(str(p.relative_to(SRC)) for p in SRC.rglob("*.py") if "bal_item_limit(" in p.read_text())
    assert readers == ["clients/reth.py", "config.py"]
