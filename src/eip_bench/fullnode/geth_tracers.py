"""geth's derived tracers, rebuilt from the portable traces every client serves (callTracer frames, struct logs).

Stdlib + blake3_trie (runs in the specs venv; imported by node_role.py as a top-level module). A full-node case may trace
with a geth tracer that another client's RPC does not have; stock Nethermind has callTracer, prestateTracer, 4byteTracer
and the struct logger, not flatCallTracer, keccak256PreimageTracer, erc7562Tracer or muxTracer (an unknown name is read
as a JavaScript tracer: "-32603 Internal error"). geth itself derives these from the same execution events, so the role
of such a client (node_role.Redirect) answers them from that client's own callTracer / struct-logger output with the
transformations below. The candidate's execution events are what every client is judged on; nothing is made up:

    flat_calls(frame, ctx, include_precompiles)   geth eth/tracers/native/call_flat.go flatFromNested: the parity-style
                                                  flat list of a callTracer frame tree (create / suicide / call frames,
                                                  traceAddress, subtraces; precompile frames left out by default)
    keccak_preimages(struct_logs)                 geth native/keccak256_preimage.go: {keccak256(m): m} of every
                                                  KECCAK256 input (memory[offset:offset+size] at that step)
    erc7562(frame, struct_logs, code_size)        geth native/erc7562.go: the callTracer frame tree, each frame with its
                                                  own accessedSlots (SLOAD values, SSTORE / TLOAD / TSTORE counts),
                                                  usedOpcodes (geth's default ignore list left out), contractSize and
                                                  extCodeAccessInfo of the addresses it calls / inspects, outOfGas, and
                                                  the transaction's KECCAK256 preimages in the root frame

Struct-log steps are matched to frames by depth: a step at depth d + 1 right after a CALL / CREATE-family step at depth
d enters the next child of the current frame (the next whose `to` is the step's target address, for calls); a child
with no code (an account without code, a precompile, a call that failed before running code) has no steps of its own.
"""
from __future__ import annotations

if __package__:
    from .blake3_trie import keccak256
else:
    from blake3_trie import keccak256

# geth opcode names -> byte (core/vm/opcodes.go, plus the EOF names a candidate's trace may use)
OPCODES: dict[str, int] = {
    "STOP": 0x00, "ADD": 0x01, "MUL": 0x02, "SUB": 0x03, "DIV": 0x04, "SDIV": 0x05, "MOD": 0x06, "SMOD": 0x07,
    "ADDMOD": 0x08, "MULMOD": 0x09, "EXP": 0x0A, "SIGNEXTEND": 0x0B,
    "LT": 0x10, "GT": 0x11, "SLT": 0x12, "SGT": 0x13, "EQ": 0x14, "ISZERO": 0x15, "AND": 0x16, "OR": 0x17,
    "XOR": 0x18, "NOT": 0x19, "BYTE": 0x1A, "SHL": 0x1B, "SHR": 0x1C, "SAR": 0x1D, "CLZ": 0x1E,
    "KECCAK256": 0x20, "SHA3": 0x20,
    "ADDRESS": 0x30, "BALANCE": 0x31, "ORIGIN": 0x32, "CALLER": 0x33, "CALLVALUE": 0x34, "CALLDATALOAD": 0x35,
    "CALLDATASIZE": 0x36, "CALLDATACOPY": 0x37, "CODESIZE": 0x38, "CODECOPY": 0x39, "GASPRICE": 0x3A,
    "EXTCODESIZE": 0x3B, "EXTCODECOPY": 0x3C, "RETURNDATASIZE": 0x3D, "RETURNDATACOPY": 0x3E, "EXTCODEHASH": 0x3F,
    "BLOCKHASH": 0x40, "COINBASE": 0x41, "TIMESTAMP": 0x42, "NUMBER": 0x43, "DIFFICULTY": 0x44, "PREVRANDAO": 0x44,
    "RANDOM": 0x44, "GASLIMIT": 0x45, "CHAINID": 0x46, "SELFBALANCE": 0x47, "BASEFEE": 0x48, "BLOBHASH": 0x49,
    "BLOBBASEFEE": 0x4A, "SLOTNUM": 0x4B,
    "POP": 0x50, "MLOAD": 0x51, "MSTORE": 0x52, "MSTORE8": 0x53, "SLOAD": 0x54, "SSTORE": 0x55, "JUMP": 0x56,
    "JUMPI": 0x57, "PC": 0x58, "MSIZE": 0x59, "GAS": 0x5A, "JUMPDEST": 0x5B, "TLOAD": 0x5C, "TSTORE": 0x5D,
    "MCOPY": 0x5E, "PUSH0": 0x5F,
    **{f"PUSH{i}": 0x5F + i for i in range(1, 33)}, **{f"DUP{i}": 0x7F + i for i in range(1, 17)},
    **{f"SWAP{i}": 0x8F + i for i in range(1, 17)}, **{f"LOG{i}": 0xA0 + i for i in range(5)},
    "DATALOAD": 0xD0, "DATALOADN": 0xD1, "DATASIZE": 0xD2, "DATACOPY": 0xD3,
    "RJUMP": 0xE0, "RJUMPI": 0xE1, "RJUMPV": 0xE2, "CALLF": 0xE3, "RETF": 0xE4, "JUMPF": 0xE5, "DUPN": 0xE6,
    "SWAPN": 0xE7, "EXCHANGE": 0xE8, "EOFCREATE": 0xEC, "RETURNCONTRACT": 0xEE,
    "CREATE": 0xF0, "CALL": 0xF1, "CALLCODE": 0xF2, "RETURN": 0xF3, "DELEGATECALL": 0xF4, "CREATE2": 0xF5,
    "RETURNDATALOAD": 0xF7, "EXTCALL": 0xF8, "EXTDELEGATECALL": 0xF9, "STATICCALL": 0xFA, "EXTSTATICCALL": 0xFB,
    "REVERT": 0xFD, "INVALID": 0xFE, "SELFDESTRUCT": 0xFF,
}
# geth erc7562 defaultIgnoredOpcodes: PUSH0 .. SWAP15 (its loop stops before SWAP16), POP and these arithmetic ops
IGNORED_OPCODES = frozenset(range(0x5F, 0x9F)) | frozenset(OPCODES[o] for o in (
    "POP", "ADD", "SUB", "MUL", "DIV", "EQ", "LT", "GT", "SLT", "SGT", "SHL", "SHR", "AND", "OR", "NOT", "ISZERO"))
# stack position (0 = top) of the target address of the ops that call / inspect another account
TARGET_AT = {"CALL": 1, "CALLCODE": 1, "DELEGATECALL": 1, "STATICCALL": 1,
             "EXTCALL": 0, "EXTDELEGATECALL": 0, "EXTSTATICCALL": 0,
             "EXTCODESIZE": 0, "EXTCODECOPY": 0, "EXTCODEHASH": 0}
CALL_OPS = frozenset(("CALL", "CALLCODE", "DELEGATECALL", "STATICCALL", "EXTCALL", "EXTDELEGATECALL", "EXTSTATICCALL"))
CREATE_OPS = frozenset(("CREATE", "CREATE2", "EOFCREATE", "TXCREATE"))
FRAME_OPS = CALL_OPS | CREATE_OPS | {"SELFDESTRUCT"}
EXTCODE_OPS = frozenset(("EXTCODESIZE", "EXTCODECOPY", "EXTCODEHASH"))
# precompile addresses geth leaves out of flatCallTracer (includePrecompiles: false) and erc7562's contractSize:
# 0x01 .. 0x11 (Prague: BLS12-381 up to 0x11) and P256VERIFY (0x100)
PRECOMPILES = frozenset(f"0x{i:040x}" for i in (*range(1, 0x12), 0x100))


def _int(x) -> int:
    if isinstance(x, int):
        return x
    if isinstance(x, str):
        return int(x, 16) if x[:2].lower() == "0x" else int(x or "0")
    return 0


def _word(x) -> int:
    """A struct-log stack word (0x-hex or bare hex) as an int."""
    if isinstance(x, int):
        return x
    s = str(x or "0")
    return int(s[2:] if s[:2].lower() == "0x" else s, 16) if s not in ("", "0x") else 0


def _addr(w: int) -> str:
    return f"0x{w & ((1 << 160) - 1):040x}"


def _slot(w: int) -> str:
    return f"0x{w:064x}"


def _memory(mem) -> bytes:
    """A struct-log memory snapshot (a list of 32-byte hex words, or one hex string) as bytes."""
    if isinstance(mem, str):
        return bytes.fromhex(mem[2:] if mem[:2].lower() == "0x" else mem)
    out = bytearray()
    for w in mem or []:
        s = str(w)
        s = s[2:] if s[:2].lower() == "0x" else s
        out += bytes.fromhex(s.rjust(64, "0"))
    return bytes(out)


def _stack(step: dict, i: int) -> int | None:
    """The stack word `i` from the top (0 = top) of a struct-log step; the array is bottom-first, as geth's."""
    st = step.get("stack") or []
    return _word(st[-1 - i]) if len(st) > i else None


def _logs_of(r) -> list:
    """The struct logs of a debug_trace* result of the default tracer."""
    return (r or {}).get("structLogs") or [] if isinstance(r, dict) else []


# ------------------------------------------------------------------------------------------------- flatCallTracer
def flat_calls(frame: dict, ctx: dict | None = None, include_precompiles: bool = False) -> list[dict]:
    """geth's flatCallTracer output for the callTracer frame tree `frame` (ctx: blockHash, blockNumber,
    transactionHash, transactionPosition when known)."""
    ctx = ctx or {}
    out: list[dict] = []

    def visit(f: dict, addr: list[int]) -> None:
        typ = str(f.get("type") or "CALL").upper()
        if typ in CREATE_OPS or "CREATE" in typ:
            action = {"creationMethod": typ.lower(), "from": f.get("from"), "gas": f.get("gas"),
                      "init": f.get("input"), "value": f.get("value") or "0x0"}
            result = {"address": f.get("to"), "code": f.get("output") or "0x", "gasUsed": f.get("gasUsed")}
            kind = "create"
        elif typ == "SELFDESTRUCT":
            action = {"address": f.get("from"), "balance": f.get("value") or "0x0", "refundAddress": f.get("to")}
            result, kind = None, "suicide"
        else:
            action = {"callType": typ.lower(), "from": f.get("from"), "gas": f.get("gas"), "input": f.get("input"),
                      "to": f.get("to"), "value": f.get("value") or "0x0"}
            result = {"gasUsed": f.get("gasUsed"), "output": f.get("output") or "0x"}
            kind = "call"
        kids = [c for c in f.get("calls") or []
                if include_precompiles or str(c.get("to") or "").lower() not in PRECOMPILES
                or str(c.get("type") or "").upper() in CREATE_OPS]
        err = f.get("error") or ""
        item = {"action": action, "blockHash": ctx.get("blockHash"), "blockNumber": _int(ctx.get("blockNumber")),
                **({"error": err} if err else {}),
                # a revert keeps its output (the revert reason); any other error has no result
                **({"result": result} if result is not None and (not err or err == "execution reverted") else {}),
                "subtraces": len(kids), "traceAddress": addr, "transactionHash": ctx.get("transactionHash"),
                "transactionPosition": _int(ctx.get("transactionPosition")), "type": kind}
        out.append(item)
        for i, c in enumerate(kids):
            visit(c, [*addr, i])
    visit(frame, [])
    return out


# ------------------------------------------------------------------------------------------ keccak256PreimageTracer
def keccak_preimages(struct_logs: list[dict]) -> dict[str, str]:
    """{"0x" keccak256: "0x" preimage} of every KECCAK256 step's input."""
    out: dict[str, str] = {}
    for st in struct_logs:
        if str(st.get("op") or "").upper() not in ("KECCAK256", "SHA3"):
            continue
        off, size = _stack(st, 0), _stack(st, 1)
        if off is None or size is None or size > 1 << 24:
            continue
        mem = _memory(st.get("memory"))
        pre = (mem[off:off + size] if off < len(mem) else b"").ljust(size, b"\0")
        out["0x" + keccak256(pre).hex()] = "0x" + pre.hex()
    return out


# ---------------------------------------------------------------------------------------------------- erc7562Tracer
def _blank(f: dict) -> dict:
    keep = ("type", "from", "to", "gas", "gasUsed", "input", "output", "error", "revertReason", "logs", "value")
    return {**{k: f[k] for k in keep if k in f and f[k] is not None},
            "accessedSlots": {"reads": {}, "writes": {}, "transientReads": {}, "transientWrites": {}},
            "extCodeAccessInfo": [], "usedOpcodes": {}, "contractSize": {}, "outOfGas": False}


def _child_of(kids: list[dict], ci: int, op: str, target: str | None) -> int | None:
    """Index of the callTracer child a frame-making step at the current frame's child index `ci` opened: the next
    child to the step's target (calls), the next create / selfdestruct frame (those ops); None when the step's frame
    is not among the children (a precompile call a client's callTracer leaves out)."""
    def kind(c: dict) -> str:
        t = str(c.get("type") or "").upper()
        return "create" if "CREATE" in t else ("selfdestruct" if t == "SELFDESTRUCT" else "call")
    want = "create" if op in CREATE_OPS else ("selfdestruct" if op == "SELFDESTRUCT" else "call")
    for k in range(ci, len(kids)):
        if kind(kids[k]) == want and (want != "call" or target is None
                                      or str(kids[k].get("to") or "").lower() == target):
            return k
    if want == "call" and target in PRECOMPILES:
        return None
    return ci if ci < len(kids) else None


def erc7562(frame: dict, struct_logs: list[dict], code_size) -> dict:
    """geth's erc7562Tracer output for one transaction: the callTracer frame tree `frame`, the struct logs of the same
    execution, `code_size(address) -> int` for contractSize. Every callTracer frame is one erc7562 frame (a frame
    without code keeps empty access data)."""
    def mirror(f: dict) -> dict:
        o = _blank(f)
        o["calls"] = [mirror(c) for c in f.get("calls") or []]
        return o
    root = mirror(frame)
    stack: list[list] = [[frame, root, 0]]      # (callTracer frame, erc7562 frame, next child index); root = depth 1
    keccak: list[str] = []
    steps = [s for s in struct_logs if isinstance(s, dict)]
    for i, st in enumerate(steps):
        d = _int(st.get("depth")) or 1
        while len(stack) > d and len(stack) > 1:
            stack.pop()
        src, out, ci = stack[-1]
        op = str(st.get("op") or "").upper()
        code = OPCODES.get(op)
        if code is not None and code not in IGNORED_OPCODES:
            k = f"0x{code:x}"
            out["usedOpcodes"][k] = out["usedOpcodes"].get(k, 0) + 1
        if _int(st.get("gasCost")) > _int(st.get("gas")):
            out["outOfGas"] = True
        nxt = steps[i + 1] if i + 1 < len(steps) else None
        same_frame_next = nxt is not None and (_int(nxt.get("depth")) or 1) == d
        acc = out["accessedSlots"]
        if op in ("SLOAD", "SSTORE", "TLOAD", "TSTORE") and _stack(st, 0) is not None:
            slot = _slot(_stack(st, 0))
            if op == "SLOAD":
                if slot not in acc["reads"] and slot not in acc["writes"]:
                    val = _stack(nxt, 0) if same_frame_next else None      # the loaded value, on top after SLOAD
                    acc["reads"][slot] = [_slot(val or 0)]
            else:
                key = {"SSTORE": "writes", "TLOAD": "transientReads", "TSTORE": "transientWrites"}[op]
                acc[key][slot] = acc[key].get(slot, 0) + 1
        elif op in ("KECCAK256", "SHA3"):
            keccak.extend(keccak_preimages([st]).values())
        target = _addr(_stack(st, TARGET_AT[op])) if op in TARGET_AT and _stack(st, TARGET_AT[op]) is not None else None
        if target is not None:
            if target not in out["contractSize"] and target not in PRECOMPILES:
                try:
                    out["contractSize"][target] = {"contractSize": int(code_size(target)), "opcode": code}
                except Exception:  # noqa: BLE001  (no code size: no entry)
                    pass
            if op in EXTCODE_OPS and not (op == "EXTCODESIZE" and same_frame_next
                                           and str(nxt.get("op") or "").upper() == "ISZERO"):
                if target not in out["extCodeAccessInfo"]:
                    out["extCodeAccessInfo"].append(target)
        if op in FRAME_OPS:
            kids = src.get("calls") or []
            j = _child_of(kids, ci, op, target)
            if j is not None:
                stack[-1][2] = j + 1
                if nxt is not None and (_int(nxt.get("depth")) or 1) == d + 1:
                    stack.append([kids[j], out["calls"][j], 0])

    def prune(o: dict) -> None:
        for c in o["calls"]:
            prune(c)
        if not o["calls"]:
            del o["calls"]
    prune(root)
    if keccak:
        root["keccak"] = keccak
    return root
