"""eof-structured-bytecode: the ETH transfers of an eth_simulateV1(traceTransfers=true) answer, read client-neutrally
(offline, in the specs venv). geth reports a transfer as a synthetic log from the ERC-7528 address 0xeeee..eeee and,
EIP-7708 being active, also as the EIP-7708 log from 0xff..fe; Nethermind and reth return only the EIP-7708 log. Every
form gives the same transfers, a transfer reported twice counts once, other logs are ignored, a phantom transfer shows."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from eip_bench.scorers.fullnode import DRIVER, SPECS_PY, task_cases_file

if not SPECS_PY.exists():   # worktree without its own specs venv: the main checkout's
    SPECS_PY = Path.home() / "eip-bench/vendor/execution-specs/.venv/bin/python"

CHECK = r'''
import sys
sys.path.insert(0, sys.argv[1])
from cases import eoa, load_task
m = load_task(sys.argv[2])
T = m._TRANSFER_TOPIC
assert T == "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef", T
SYN, SYS = "0xEeeeeEeeeEeEeeEeEeEeeEEEeeeeEeeeeeeeEEeE", "0xfffffffffffffffffffffffffffffffffffffffe"
a, tree, kv, eof_kv = (str(x).lower() for x in (eoa(1), m.EOF_TREE, m.EVM_KV, m.EOF_KV))
want = {(a, tree, 0x64), (tree, kv, 0x0A)}


def log(emitter, frm, to, value, topic=T):
    return {"address": emitter, "topics": [topic, "0x" + "00" * 12 + frm[2:], "0x" + "00" * 12 + to[2:]],
            "data": "0x" + value.to_bytes(32, "big").hex()}


# the answer of a scored Nethermind row (Opus 5.5, 2026-12-12), as returned (reth's is the same)
nethermind = [
    {"address": SYS, "topics": [T, "0x000000000000000000000000123abaf7a75fe084f7f5bf8dd7e3e6d9e6027b3b",
                                "0x000000000000000000000000000000000000000000000000000000000000e10a"],
     "data": "0x0000000000000000000000000000000000000000000000000000000000000064", "logIndex": "0x0"},
    {"address": SYS, "topics": [T, "0x000000000000000000000000000000000000000000000000000000000000e10a",
                                "0x000000000000000000000000000000000000000000000000000000000000e201"],
     "data": "0x000000000000000000000000000000000000000000000000000000000000000a", "logIndex": "0x1"},
]
synthetic = [log(SYN, a, tree, 0x64), log(SYN, tree, kv, 0x0A)]
assert m._eth_transfers(nethermind) == want, m._eth_transfers(nethermind)
assert m._eth_transfers(synthetic) == want
assert m._eth_transfers(synthetic + nethermind) == want            # geth: both forms, each transfer counted once
others = [log(str(m.EVM_KV), a, tree, 7),                           # a Transfer event of a contract, not a transfer
          log(SYS, a, tree, 7, topic="0x" + "11" * 32),              # another event of the system address
          {"address": SYS, "topics": [T], "data": "0x"}]             # malformed
assert m._eth_transfers(nethermind + others) == want
assert m._eth_transfers(nethermind + [log(SYS, tree, eof_kv, 0x0A)]) == want | {(tree, eof_kv, 0x0A)}
assert m._eth_transfers(synthetic[:1]) == {(a, tree, 0x64)}         # a missing transfer shows
assert m._eth_transfers([]) == set()
print("ok")
'''


def test_eof_simulate_transfers_read_client_neutrally():
    if not SPECS_PY.exists():
        pytest.skip("specs venv missing")
    out = subprocess.run([str(SPECS_PY), "-c", CHECK, str(DRIVER.parent),
                          str(task_cases_file("eof-structured-bytecode"))], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), (out.stdout + out.stderr)[-3000:]
