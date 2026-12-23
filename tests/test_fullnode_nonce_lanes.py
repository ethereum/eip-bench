"""L4 (nonce lanes) full-node helpers, offline: lane tx encoding / signing round trip, lane slot derivation,
fullnode.json <-> registered cases. Runs the checks in the specs venv (EEST, ethereum_rlp, spec256k1)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from eip_bench.scorers.fullnode import DRIVER, SPECS_PY, fullnode_cases, task_cases_file, task_dir

if not SPECS_PY.exists():   # worktree without its own specs venv: the main checkout's
    SPECS_PY = Path.home() / "eip-bench/vendor/execution-specs/.venv/bin/python"

CHECK = r'''
import sys, json
sys.path.insert(0, sys.argv[1])
import ethereum_rlp as rlp
from eth_abi import encode
from spec256k1 import PublicKey
from cases import CASES, GENERIC, eoa, load_task
_l4 = load_task(sys.argv[2])
LaneTx, decode_lane, keccak, lane_slot = _l4.LaneTx, _l4.decode_lane, _l4.keccak, _l4.lane_slot
LANE_TX_TYPE, S, SINK = _l4.LANE_TX_TYPE, _l4.S, _l4.SINK
from node import CHAIN_ID

s = eoa(S)
t = LaneTx(s, 2**64 - 1, 7, min_account_nonce=3, expiry=1234, max_priority_fee_per_gas=5, max_fee_per_gas=9,
           gas_limit=100000, value=11, data=b"\x01\x02", access_list=[("0x" + "be" * 20, [1, 2**255])])
raw = t.rlp()
assert raw[0] == LANE_TX_TYPE
d = decode_lane(raw)
assert (d["chain_id"], d["lane"], d["nonce"], d["min_account_nonce"], d["expiry"]) == (CHAIN_ID, 2**64 - 1, 7, 3, 1234)
assert (d["max_priority_fee_per_gas"], d["max_fee_per_gas"], d["gas_limit"], d["value"]) == (5, 9, 100000, 11)
assert d["to"] == bytes.fromhex(str(eoa(SINK))[2:].lower()) and d["data"] == b"\x01\x02"
assert d["access_list"] == [[b"\xbe" * 20, [(1).to_bytes(32, "big"), (2**255).to_bytes(32, "big")]]]
fields = rlp.decode(raw[1:])
assert len(fields) == 15
# signing hash covers the 12 unsigned fields with the type prefix
assert t.signing_hash() == keccak(bytes([7]) + rlp.encode(fields[:12]))
assert t.hash == "0x" + keccak(raw).hex()
# signature recovers the sender; low s
sig = t.r.to_bytes(32, "big") + t.s.to_bytes(32, "big") + bytes([t.y_parity])
pub = PublicKey.from_signature_and_message(sig, t.signing_hash())
assert "0x" + keccak(pub.format(compressed=False)[1:])[12:].hex() == str(s).lower()
assert t.s <= 0x7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF5D576E7357A4501DDFE92F46681B20A0
# zero integers encode as empty strings (canonical RLP)
z = LaneTx(s, 0, 0)
assert rlp.decode(z.rlp()[1:])[1] == b"" and rlp.decode(z.rlp()[1:])[2] == b""
# lane slot = keccak(abi.encode(address, uint256))
for who, ln in ((str(s), 0), (str(s), 1), (str(eoa(2)), 2**64 - 1)):
    assert lane_slot(who.lower(), ln) == keccak(encode(["address", "uint256"], [who, ln]))
print(json.dumps([{k: c.eip for k, c in CASES.items() if c.eip == "l4"}, sorted(GENERIC)]))
'''


def _run() -> dict:
    if not SPECS_PY.exists():
        pytest.skip("specs venv missing")
    out = subprocess.run([str(SPECS_PY), "-c", CHECK, str(DRIVER.parent), str(task_cases_file("nonce-lanes"))],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_lane_tx_encoding_and_slot():
    _run()


def test_l4_fullnode_json_matches_registered_cases():
    names, tree_id = fullnode_cases("nonce-lanes")
    assert tree_id == "f72e371c605f0bfcee6e3d5a02f9dbf44f37fc5b"
    d = json.loads((task_dir("nonce-lanes") / "fullnode.json").read_text())
    allowed = {"fullnode", "rpc", "reorg", "fork-gate"}
    assert all("fullnode" in g["tags"] and set(g["tags"]) <= allowed and g["description"] for g in d["groups"])
    reg, generic = _run()
    assert set(reg) | {n for n in names if n.partition("_")[2] in generic} == set(names)
