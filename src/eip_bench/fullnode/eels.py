"""Driver side of the EELS oracle (oracle.py): run the replay, then check the node's blocks against it.

Used by the full-node driver (every case, chains and head-controlled block trees alike) and by the pair devnet's
"blocks valid per EELS" scenario (as eip_bench.fullnode.eels). Stdlib only, imports no other testkit module.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

ORACLE = Path(__file__).resolve().parent / "oracle.py"


class OracleError(RuntimeError):
    """The oracle process itself failed (crash, timeout, no output): the harness, not the candidate."""


def replay(inp: dict, eels_src: str | Path, timeout: float = 1800) -> dict:
    """Run oracle.py on `inp` (see its docstring) with PYTHONPATH=<eels_src>; returns its out.json."""
    with tempfile.TemporaryDirectory() as d:
        i, o = Path(d, "in.json"), Path(d, "out.json")
        i.write_text(json.dumps(inp))
        env = {**os.environ, "PYTHONPATH": str(eels_src)}
        try:
            r = subprocess.run([sys.executable, str(ORACLE), str(i), str(o)], env=env, capture_output=True, text=True,
                               timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise OracleError(f"EELS oracle exceeded {timeout:.0f}s") from e
        if r.returncode or not o.exists():
            raise OracleError(f"EELS oracle crashed: {r.stderr[-2000:]}")
        return json.loads(o.read_text())


def receipts_of(rpc: Callable, block_hash: str) -> list[list]:
    """[[succeeded, cumulativeGasUsed], ...] of a block by hash, as the node reports them."""
    got = rpc("eth_getBlockReceipts", block_hash) or []
    return [[int(r["status"], 16) == 1, int(r["cumulativeGasUsed"], 16)] for r in got]


def check(res: dict, blocks: list[dict], rpc: Callable) -> str | None:
    """None if the genesis matches, every block of `blocks` (the oracle input's, same order: {"hash", "number",
    "timestamp"}) is valid under EELS and every block that is canonical on the node has EELS's receipts (status,
    cumulativeGasUsed); else the reason. Blocks off the canonical chain (reorg / side-branch cases) are checked for
    validity only. `rpc(method, *params)` queries the node."""
    if not res["genesis_ok"]:
        return f"genesis mismatch with EELS: {res['genesis_error']}"
    if len(res["blocks"]) != len(blocks):
        return f"EELS replay reported {len(res['blocks'])} of {len(blocks)} blocks"
    for b, o in zip(blocks, res["blocks"]):
        if not o["valid"]:
            return f"built block {b['number']} {b['hash'][:12]} (ts {b['timestamp']}) invalid under EELS: {o['error']}"
    for b, o in zip(blocks, res["blocks"]):
        canon = rpc("eth_getBlockByNumber", hex(b["number"]), False)
        if not canon or canon["hash"].lower() != b["hash"].lower():
            continue
        mine = receipts_of(rpc, b["hash"])
        if mine != o["receipts"]:
            return (f"block {b['number']} {b['hash'][:12]} receipts (status, cumulativeGasUsed) {mine} != "
                    f"EELS {o['receipts']}")
    return None
