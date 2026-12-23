"""EELS oracle: replay the blocks a candidate built (or imported) and say which are valid, with their receipts.

The one replay oracle of the harness (full-node cases, head-controlled cases, the pair devnet). Run with the specs
venv python and PYTHONPATH=<EELS src of the EIP's reference branch>, so that `ethereum` is that EIP's reference:

    PYTHONPATH=<eels>/src python oracle.py in.json out.json

in.json:
  "alloc"        genesis alloc (system contracts included)
  "chain_id"     int
  "genesis_raw"  RLP of the genesis block (0x-hex)
  "forks"        fork table [[eels fork name, activation time], ...] in activation order; a block runs under the last
                 fork whose time is <= its timestamp; genesis is decoded with the first one
  "blocks"       [{"raw", "hash", "args"?}] parents before children. The parent is the header's parentHash, so a chain
                 is a tree: each block is replayed on its parent's EELS state. "args": extra arguments of
                 state_transition (inputs of block execution that are not in the block: X3, X4), [[type, value], ...]
                 with type in ARG_TYPES
  "blob_schedule" optional {"forks": [names], "target", "max", "update_fraction"}: the blob schedule of a devnet whose
                 geth genesis differs from the EELS forks' (pair devnet)
  "probes"       optional [{"address", "slots"}]: account read after every valid block (out: "probes")
  "ext"          optional path of a task's Python hook module, imported before any EELS module. May define
                 genesis_root(fork_name, state) -> bytes | None (None: the MPT root)

out.json: {"genesis_ok", "genesis_error",
           "blocks": [{"hash", "valid", "error", "receipts": [[succeeded, cumulative_gas], ...], "state_root",
                       "probes"?: {address: {"exists", "nonce", "storage": [0x-words]}}}]}   (input order)
A block whose parent is unknown or invalid is reported invalid, and so is a block whose "raw" does not decode as an
RLP block (the node's own bytes, never an oracle crash). The receipts hook binds make_receipt by signature
(a reference whose receipt carries the tx's own gas, M8, is summed into the cumulative value).
"""
from __future__ import annotations

import copy
import importlib
import importlib.util
import inspect
import json
import sys
import traceback


def _load_ext(path: str | None):
    if not path:
        return None
    spec = importlib.util.spec_from_file_location("eels_task_ext", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _copy_chain(chain):
    """Independent copy of an EELS BlockChain: state tries copied, blocks list shallow-copied (blocks are frozen)."""
    st = chain.state
    try:
        from ethereum.merkle_patricia_trie import copy_trie
        new = type(st)(_main_trie=copy_trie(st._main_trie),
                       _storage_tries={k: copy_trie(v) for k, v in st._storage_tries.items()},
                       _code_store=dict(st._code_store))
    except Exception:  # noqa: BLE001   (other state layouts)
        new = copy.deepcopy(st)
    return type(chain)(blocks=list(chain.blocks), state=new, chain_id=chain.chain_id)


def _blob_schedule(s: dict) -> None:
    from ethereum_types.numeric import U64, Uint
    for fork in s["forks"]:
        gas = importlib.import_module(f"ethereum.forks.{fork}.vm.gas")
        costs = gas.GasCosts
        costs.BLOB_SCHEDULE_TARGET = U64(s["target"])
        costs.BLOB_SCHEDULE_MAX = U64(s["max"])
        costs.BLOB_TARGET_GAS_PER_BLOCK = costs.PER_BLOB * costs.BLOB_SCHEDULE_TARGET
        costs.BLOB_BASE_FEE_UPDATE_FRACTION = Uint(s["update_fraction"])
        gas.MAX_BLOB_GAS_PER_BLOCK = costs.BLOB_SCHEDULE_MAX * costs.PER_BLOB


def _arg(t: str, v):
    from ethereum.crypto.hash import Hash32
    from ethereum_types.numeric import U64, Uint
    return {"U64": U64, "Uint": Uint, "Hash32": lambda x: Hash32(bytes.fromhex(x[2:]))}[t](v)


def _probe(load, state, probes: list[dict]) -> dict:
    out = {}
    for p in probes:
        a = load.fork.hex_to_address(p["address"])
        acc = state.get_account_optional(a)
        out[p["address"].lower()] = {
            "exists": acc is not None, "nonce": int(acc.nonce) if acc else 0,
            "storage": ["0x%064x" % int(state.get_storage(a, s.to_bytes(32, "big"))) for s in p["slots"]]}
    return out


def _receipt_hook(fork_mod, receipts: list):
    """make_receipt wrapper appending [succeeded, cumulative gas] per tx (one per block: acc is the block's running sum)."""
    orig = fork_mod.make_receipt
    sig = inspect.signature(orig)
    own_gas = "gas_used" in sig.parameters      # M8 slim receipts: the receipt carries the tx's own gas
    acc = [0]

    def rec(*args, **kwargs):
        a = sig.bind(*args, **kwargs).arguments
        acc[0] = acc[0] + int(a["gas_used"]) if own_gas else int(a["cumulative_gas_used"])
        receipts.append([a["error"] is None, acc[0]])
        return orig(*args, **kwargs)
    return orig, rec


def _heads(blocks: list[dict], decode, hex_to_bytes) -> list[tuple]:
    """[(header fields, timestamp, None) or (None, None, why)] per block, from the node's own RLP of it ("raw",
    debug_getRawBlock). Bytes that are not an RLP list whose first item is a header are that node's output, so the
    block is reported invalid instead of crashing the oracle: a crash is the harness's failure and left the row
    unscored (2026-11-30: a candidate's Header::length() counted a new field twice, so every block's outer RLP length
    was too long)."""
    out = []
    for b in blocks:
        try:
            blk = decode(hex_to_bytes(b["raw"]))
            hdr = blk[0] if isinstance(blk, (list, tuple)) and blk else None
            if not isinstance(hdr, (list, tuple)) or len(hdr) < 12:
                raise ValueError("not an RLP list whose first item is a block header")
            if not isinstance(hdr[0], bytes) or len(hdr[0]) != 32 or not isinstance(hdr[11], bytes):
                raise ValueError("the header has no 32-byte parent hash or no timestamp")
            out.append((hdr, int.from_bytes(hdr[11], "big"), None))
        except Exception as e:  # noqa: BLE001
            out.append((None, None, f"the node's RLP of the block (debug_getRawBlock) does not decode: "
                                    f"{type(e).__name__}: {e}"[:500]))
    return out


def main(inp: str, outp: str) -> None:
    d = json.load(open(inp))
    ext = _load_ext(d.get("ext"))          # before any EELS import (L3: blake3 shim)

    from ethereum.crypto.hash import keccak256
    from ethereum.state_mpt import state_root
    from ethereum.utils.hexadecimal import hex_to_bytes
    from ethereum_rlp import rlp
    from ethereum_spec_tools.loaders.fixture_loader import Load
    from ethereum_types.numeric import U64

    forks = [(name, int(t)) for name, t in d["forks"]]
    loads = {name: Load(name) for name, _ in forks}
    if d.get("blob_schedule"):
        _blob_schedule(d["blob_schedule"])

    def load_at(ts: int):
        return loads[[name for name, t in forks if t <= ts][-1]]

    pre = loads[forks[0][0]]
    out: dict = {"genesis_ok": False, "genesis_error": None, "blocks": []}
    try:
        state = pre.json_to_state(d["alloc"])
        genesis = rlp.decode_to(pre.fork.Block, hex_to_bytes(d["genesis_raw"]))
        g_fork = [name for name, t in forks if t <= 0][-1] if forks[0][1] <= 0 else forks[0][0]
        root = getattr(ext, "genesis_root", lambda f, s: None)(g_fork, state) or state_root(state)
        if root != genesis.header.state_root:
            raise AssertionError(f"genesis state root {root.hex()} != header {genesis.header.state_root.hex()}")
        out["genesis_ok"] = True
    except Exception as e:  # noqa: BLE001
        out["genesis_error"] = f"{type(e).__name__}: {e}"
        json.dump(out, open(outp, "w"))
        return
    chain = pre.fork.BlockChain(blocks=[genesis], state=state, chain_id=U64(d["chain_id"]))
    g_hash = "0x" + keccak256(rlp.encode(genesis.header)).hex()
    # Tree replay: `chain` follows the last replayed block; a snapshot is kept of every block that is the parent of a
    # block other than the next one in the list (a linear chain needs no copy).
    heads = _heads(d["blocks"], rlp.decode, hex_to_bytes)
    hashes = [g_hash] + [None if x is None else "0x" + keccak256(rlp.encode(x)).hex() for x, _, _ in heads]
    parents = [None if x is None else "0x" + bytes(x[0]).hex() for x, _, _ in heads]
    need = {p for i, p in enumerate(parents) if p is not None and p != hashes[i]}
    snaps = {g_hash: _copy_chain(chain)} if g_hash in need else {}
    tip, valid = g_hash, {g_hash}
    for b, (hdr, ts, bad), parent in zip(d["blocks"], heads, parents):
        receipts: list = []
        res = {"hash": b.get("hash"), "valid": False, "error": None, "receipts": receipts}
        out["blocks"].append(res)
        if bad:                            # its children then fail on an unknown parent
            res["error"] = bad
            continue
        if parent not in valid:
            res["error"] = f"parent {parent} unknown or invalid"
            continue
        if parent != tip:
            chain = _copy_chain(snaps[parent])
            tip = parent
        raw = hex_to_bytes(b["raw"])
        load = load_at(ts)
        fork_mod = load.fork.hardfork.module("fork")
        orig, rec = _receipt_hook(fork_mod, receipts)
        try:
            block = rlp.decode_to(load.fork.Block, raw)
            if rlp.encode(block) != raw:
                raise AssertionError("non-canonical block RLP")
            h = "0x" + keccak256(rlp.encode(block.header)).hex()
            if b.get("hash") and h != b["hash"].lower():
                raise AssertionError(f"header hash {h} != payload blockHash {b['hash']}")
            args = [_arg(t, v) for t, v in b.get("args") or []]
            fork_mod.make_receipt = rec
            try:
                load.fork.state_transition(chain, block, *args)
            finally:
                fork_mod.make_receipt = orig
        except Exception as e:  # noqa: BLE001
            res["error"] = f"{type(e).__name__}: {e}"[:500]
            res["trace"] = traceback.format_exc()[-1500:]
            tip = None                     # `chain` may be half-applied: a sibling replays from its parent's snapshot
            continue
        res["valid"] = True
        res["state_root"] = "0x" + bytes(block.header.state_root).hex()
        if d.get("probes"):
            try:
                res["probes"] = _probe(load, chain.state, d["probes"])
            except Exception as e:  # noqa: BLE001   (other state layouts: the case that reads it fails)
                res["probe_error"] = f"{type(e).__name__}: {e}"[:200]
        tip = h
        valid.add(h)
        if h in need:
            snaps[h] = _copy_chain(chain)
    json.dump(out, open(outp, "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
