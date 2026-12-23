"""pyspec oracle of the pair devnet's beacon chain: replay canonical beacon blocks, Gloas -> BenchFork, and compare state roots.

Runs in the consensus-specs venv of the task's pyspec reference (see cl_replay.py), no eip_bench imports:
    <specs venv>/bin/python cl_replay_oracle.py replay IN_DIR OUT.json
    <specs venv>/bin/python cl_replay_oracle.py diff OURS.ssz THEIRS.ssz OUT.json
IN_DIR: config.yaml (the devnet's CL chain config), pre.ssz (a Gloas or BenchFork BeaconState), blocks/<slot>.ssz
(SignedBeaconBlock, canonical, ascending slots). The pre-state's slot must be < every block's slot.
OUT.json (replay): {"ok", "checked", "first_slot", "last_slot", "upgraded_at", "mismatch": {slot, expected, got} | null,
"error": {slot, msg} | null, "seconds", "bls"}; on a mismatch/error the pyspec post-state is written to IN_DIR/ours.ssz.
Signature verification is on (BLS backend: py_arkworks); `CL_REPLAY_NO_BLS=1` turns it off (debugging only).
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path


def load_config(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        if ":" not in line or line.lstrip().startswith("#"):
            continue
        k, v = line.split(":", 1)
        out[k.strip()] = v.strip().strip("'\"")
    return out


def apply_config(spec, cfg: dict) -> list[str]:
    """Overlay the devnet's config on the spec's minimal config (same as test/context.py spec_with_config_overrides)."""
    cur = spec.config._asdict()
    types = spec.Configuration.__annotations__
    applied = []
    for k, v in cfg.items():
        if k not in cur:
            continue
        t = types[k]
        if isinstance(v, str) and v.startswith("0x"):
            val = t(bytes.fromhex(v[2:]))
        elif isinstance(cur[k], str):
            val = t(v)
        else:
            val = t(int(v))
        cur[k] = val
        applied.append(k)
    spec.config = spec.Configuration(**cur)
    return applied


def specs():
    from eth_consensus_specs.benchfork import minimal as gf
    from eth_consensus_specs.gloas import minimal as gloas
    return gloas, gf


def replay(in_dir: Path, out: Path) -> None:
    t0 = time.time()
    gloas, gf = specs()
    from eth_consensus_specs.utils import bls
    if os.environ.get("CL_REPLAY_NO_BLS"):
        bls.bls_active = False
    cfg = load_config(in_dir / "config.yaml")
    for s in (gloas, gf):
        apply_config(s, cfg)
    res: dict = {"ok": False, "checked": 0, "first_slot": None, "last_slot": None, "upgraded_at": None, "mismatch": None,
                 "error": None, "bls": bool(bls.bls_active)}
    fork_epoch = int(gf.config.BENCHFORK_FORK_EPOCH)
    fork_slot = fork_epoch * int(gf.SLOTS_PER_EPOCH)
    state = gloas.BeaconState.decode_bytes((in_dir / "pre.ssz").read_bytes())
    upgraded = bytes(state.fork.current_version) == bytes(gf.config.BENCHFORK_FORK_VERSION)
    res["pre_slot"] = int(state.slot)
    res["pre_root"] = "0x" + bytes(gf.hash_tree_root(state)).hex()
    files = sorted((in_dir / "blocks").glob("*.ssz"), key=lambda p: int(p.stem))
    slot = None
    try:
        for f in files:
            raw = f.read_bytes()
            # SignedBeaconBlock = offset(message) 4 bytes + signature 96 bytes, then the message (slot first): decode with
            # the block type of its fork (a task may change the BenchFork BeaconBlockBody, e.g. a new operation list)
            block_slot = int.from_bytes(raw[100:108], "little")
            sb = (gf if block_slot >= fork_slot else gloas).SignedBeaconBlock.decode_bytes(raw)
            block = sb.message
            slot = int(block.slot)
            if res["first_slot"] is None:
                res["first_slot"] = slot
            # missed slots are process_slots; the fork upgrade happens at the first slot of the fork epoch
            if not upgraded and slot >= fork_slot:
                gloas.process_slots(state, gloas.Slot(fork_slot))
                state = gf.upgrade_to_benchfork(state)
                upgraded = True
                res["upgraded_at"] = fork_slot
            spec = gf if upgraded else gloas
            if state.slot < slot:
                spec.process_slots(state, block.slot)
            if not spec.verify_block_signature(state, sb):
                raise AssertionError("invalid block (proposer) signature")
            spec.process_block(state, block)
            root = spec.hash_tree_root(state)
            if root != block.state_root:
                res["mismatch"] = {"slot": slot, "expected": "0x" + bytes(root).hex(), "got": "0x" + bytes(block.state_root).hex(),
                                   "fork": "benchfork" if upgraded else "gloas"}
                (in_dir / "ours.ssz").write_bytes(state.encode_bytes())
                break
            res["checked"] += 1
            res["last_slot"] = slot
        else:
            res["ok"] = True
    except Exception as e:  # noqa: BLE001
        res["error"] = {"slot": slot, "msg": f"{type(e).__name__}: {e}"[:600], "trace": traceback.format_exc()[-1500:]}
    res["seconds"] = round(time.time() - t0, 1)
    out.write_text(json.dumps(res, indent=1))


def _short(v) -> str:
    s = "0x" + bytes(v).hex() if isinstance(v, (bytes, bytearray)) else str(v)
    return s if len(s) <= 120 else s[:117] + "..."


def diff(ours: Path, theirs: Path, out: Path) -> None:
    """Top-level fields whose roots differ; for lists/vectors the first differing index (pyspec value vs beacon node value)."""
    gloas, gf = specs()
    a = gf.BeaconState.decode_bytes(ours.read_bytes())
    b = gf.BeaconState.decode_bytes(theirs.read_bytes())
    from ssz.collections import _SSZSequence
    from ssz.container import Container

    def neq(x, y) -> bool:
        return gf.hash_tree_root(x) != gf.hash_tree_root(y) if hasattr(x, "encode_bytes") else x != y

    fields = []
    for name in type(a).model_fields:
        x, y = getattr(a, name), getattr(b, name)
        if not neq(x, y):
            continue
        item: dict = {"field": name}
        try:
            if isinstance(x, _SSZSequence):
                item["len"] = [len(x), len(y)]
                idx = [i for i in range(min(len(x), len(y))) if neq(x[i], y[i])]
                if idx:
                    item["indices"] = idx[:8] + (["..."] if len(idx) > 8 else [])
                    x, y = x[idx[0]], y[idx[0]]
            if isinstance(x, Container):
                sub = [n for n in type(x).model_fields if neq(getattr(x, n), getattr(y, n))]
                item["subfields"] = sub
                if sub:
                    x, y = getattr(x, sub[0]), getattr(y, sub[0])
            if not isinstance(x, _SSZSequence) or len(str(x)) < 200:
                item["pyspec"], item["node"] = _short(x), _short(y)
        except Exception as e:  # noqa: BLE001
            item["note"] = repr(e)[:100]
        fields.append(item)
    out.write_text(json.dumps({"fields": fields}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "replay":
        replay(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "diff":
        diff(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        raise SystemExit(__doc__)
