"""Offline checks for the L3 full-node cases: registration, pure-Python BLAKE3, MPT roots and proof verifier."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from eip_bench.fullnode.node import genesis_json
from eip_bench.scorers.fullnode import DRIVER, SPECS_PY, fullnode_cases, task_cases_file, task_dir

sys.path.insert(0, str(DRIVER.parent))
import blake3_trie as l3trie  # noqa: E402

# Official BLAKE3 test vectors (input = bytes(i % 251 for i in range(n))), 32-byte default output.
VECTORS = {
    0: "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
    1: "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
    63: "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b",
    64: "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
    65: "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee",
    1023: "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11",
    1024: "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
    1025: "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
    2049: "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030",
    3073: "7124b49501012f81cc7f11ca069ec9226cecb8a2c850cfe644e327d22d3e1cd3",
    8193: "bab6c09cb8ce8cf459261398d2e7aef35700bf488116ceb94a36d0f5f1b7bc3b",
}


def test_blake3_vectors():
    for n, want in VECTORS.items():
        assert l3trie.blake3(bytes(i % 251 for i in range(n))).hex() == want, n
    assert l3trie.EMPTY_B3_ROOT.hex() == "bbe6a9f5a0146a1f4d0381e9b0ed1ac2f1a979ce9d5ad84e46ff0b58f36b5f46"


def test_keccak_fallback():
    assert l3trie._keccak256_py(b"").hex() == "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
    for n in (1, 135, 136, 137, 400):
        assert l3trie._keccak256_py(bytes(n)) == l3trie.keccak256(bytes(n))


def test_keccak_root_known():
    # EELS state_mpt.state_root of system_alloc + one account with two slots (checked against EELS when written)
    alloc = genesis_json({"0x" + "11" * 20: {"balance": "0x5", "storage": {"0x1": "0x2", "0x05": "0xffff"}}})["alloc"]
    assert l3trie.state_root(alloc, l3trie.keccak256).hex() == \
        "b701af4c18e989ea3cd475742a85371fa763df36c90713ced0236cf93b70e90f"
    assert l3trie.mpt_root({}, l3trie.keccak256) == l3trie.EMPTY_KECCAK_ROOT
    assert l3trie.mpt_root({}, l3trie.blake3) == l3trie.EMPTY_B3_ROOT


def _prove(items: dict[bytes, bytes], path: bytes, h) -> list[bytes]:
    """Proof (root node + every hashed node on the path) built with l3trie's node builder."""
    k = l3trie
    its = sorted((k._nibbles(a), v) for a, v in items.items())
    full = k._nibbles(path)
    node = k._node(its, 0, h)
    out, key = [k.rlp_encode(node)], full
    while True:
        if len(node) == 17:
            if not key:
                return out
            child, key = node[key[0]], key[1:]
        else:
            nibs, leaf = k._un_hp(node[0])
            if leaf or key[:len(nibs)] != nibs:
                return out
            child, key = node[1], key[len(nibs):]
        if isinstance(child, list):
            node = child
            continue
        if child == b"":
            return out
        depth = len(full) - len(key)
        node = k._node([(a, v) for a, v in its if a[:depth] == full[:depth]], depth, h)
        enc = k.rlp_encode(node)
        assert h(enc) == child
        out.append(enc)


@pytest.mark.parametrize("hname", ["keccak256", "blake3"])
def test_proof_verifier(hname):
    k = l3trie
    h = getattr(k, hname)
    items = {k.keccak256(i.to_bytes(32, "big")): k.rlp_encode(i * 7 + 1) for i in range(40)}
    items[k.keccak256(b"big")] = k.rlp_encode(2**255)            # 33-byte value: hashed leaf
    root = k.mpt_root(items, h)
    for p, v in list(items.items())[:12]:
        assert k.verify_proof(root, p, _prove(items, p, h), h) == v
    absent = k.keccak256(b"absent")
    assert k.verify_proof(root, absent, _prove(items, absent, h), h) is None
    with pytest.raises(k.ProofError):                              # wrong hash function
        other = k.blake3 if h is k.keccak256 else k.keccak256
        k.verify_proof(root, absent, _prove(items, absent, h), other)
    with pytest.raises(k.ProofError):                              # truncated proof
        p = list(items)[0]
        k.verify_proof(root, p, _prove(items, p, h)[:1], h)
    # empty storage trie: empty proof proves absence; so does [0x80]
    assert k.verify_proof(h(b"\x80"), absent, [], h) is None
    assert k.verify_proof(h(b"\x80"), absent, ["0x80"], h) is None
    # single-leaf trie: the root node is the leaf
    one = {k.keccak256(b"x")[:1] + b"\x00" * 31: b"\x01"}
    r1 = k.mpt_root(one, h)
    assert k.verify_proof(r1, list(one)[0], _prove(one, list(one)[0], h), h) == b"\x01"


def test_b3_root_differs_and_storage_root():
    k = l3trie
    st = {1: 0x2A, 2: 2**255}
    assert k.storage_root(st, k.blake3) != k.storage_root(st, k.keccak256)
    assert k.storage_root({}, k.blake3) == k.EMPTY_B3_ROOT


def test_l3_cases_registered_and_genesis():
    names, tree_id = fullnode_cases("blake3-state-root")
    assert tree_id == "0085cda6a91a69a7fdfc1fbdb118180400f2939b" and len(names) == 22 and all(n.startswith("l3_") for n in names)
    d = json.loads((task_dir("blake3-state-root") / "fullnode.json").read_text())
    assert all(g["tags"] in (["fullnode"], ["fullnode", "rpc"], ["fullnode", "persistence"]) and g["description"]
               for g in d["groups"])
    assert sum(g["tags"] == ["fullnode", "persistence"] for g in d["groups"]) == 5
    g = genesis_json({}, extra_forks=(("benchfork2", "benchFork2Time", 15096),))
    assert g["config"]["benchFork2Time"] == 15096
    assert "benchFork2Time" not in genesis_json({})["config"]
    if not SPECS_PY.exists():
        pytest.skip("specs venv missing")
    code = ("import sys,json; sys.path.insert(0, sys.argv[1]); from cases import CASES, load_task; "
            "load_task(sys.argv[2]); "
            "print(json.dumps({k: {**c.node_kw, 'eels': c.eels} for k, c in CASES.items() if c.eip == 'l3'}))")
    out = subprocess.run([str(SPECS_PY), "-c", code, str(DRIVER.parent), str(task_cases_file("blake3-state-root"))],
                         capture_output=True, text=True, check=True)
    reg = json.loads(out.stdout)
    assert set(names) <= set(reg)
    f2 = lambda t: [["benchfork2", "benchFork2Time", t]]  # noqa: E731
    # every L3 case hands the oracle the task's hooks (BLAKE3 shim, BenchFork2 genesis root) and the CONVERSION_ADDRESS probe
    eels = [r.pop("eels") for r in reg.values()]
    assert all(e == eels[0] for e in eels)
    assert eels[0]["ext"].endswith("verifiers/eels_hooks.py") and eels[0]["probes"][0]["slots"] == [0, 1, 2, 3]
    assert reg["l3_genesis_at_fork2"] == {"fork_time": 0, "extra_forks": f2(0)}
    assert reg["l3_full_sync_peer"]["network"] == "auto"
    assert reg["l3_switch_block_cost_after_conversion"] == {"extra_forks": f2(15072), "mem": "4g", "init_once": True}


def test_l3_persist_chain_data():
    """The fixed chain of the L3 persistence cases: layout, EELS-recorded roots/cursors, genesis cursor reproducible."""
    d = json.loads((task_cases_file("blake3-state-root").parent / "l3_persist_chain.json").read_text())
    pre, win, f2 = 8, 6, 6
    ts = [12 * (i + 1) for i in range(pre)] + [15000 + 12 * i for i in range(win)] + [15072 + 12 * i for i in range(f2)]
    assert [b["timestamp"] for b in d["blocks"]] == ts
    assert [int(b["payload"]["blockNumber"], 16) for b in d["blocks"]] == list(range(1, 21))
    assert d["blocks"][0]["payload"]["parentHash"] == d["genesis_hash"]
    for b, nxt in zip(d["blocks"], d["blocks"][1:]):
        assert nxt["payload"]["parentHash"] == b["payload"]["blockHash"]
    assert all(b["eels_state_root"] == b["payload"]["stateRoot"].lower() for b in d["blocks"])
    assert sum(len(b["payload"]["transactions"]) for b in d["blocks"]) == 80     # 4 per block sent (w1 built empty)
    st = d["statuses"]
    assert st[:pre] == [1] * pre and st[pre] in (1, 2) and st[pre + 1:] == [3] * (f2 + win - 1)
    if not SPECS_PY.exists():
        pytest.skip("specs venv missing")
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from cases import CASES, load_task; "
            "p = load_task(sys.argv[2]); "
            "d = p.chain(); assert d['cursor'] == p.deep_cursor(p.base_alloc()); a = p.persist_alloc(); "
            "assert len(a) > 300_000 and a[p.CONV]['storage']['0x%064x' % 1] == d['cursor']; "
            "c = CASES['l3_restart_resume_window']; assert c.alloc == {} and c.alloc_fn is p.persist_alloc; "
            "assert p.timestamps() == [b['timestamp'] for b in d['blocks']]; print('ok')")
    out = subprocess.run([str(SPECS_PY), "-c", code, str(DRIVER.parent), str(task_cases_file("blake3-state-root"))],
                         capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-2000:]
