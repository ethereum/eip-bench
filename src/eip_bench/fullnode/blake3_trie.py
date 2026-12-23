"""Harness-side Merkle Patricia trie helpers for L3 (BLAKE3 state root), independent of the node and of EELS.

Stdlib (+ pycryptodome keccak when available, as in the specs venv; else a pure-Python keccak). BLAKE3 is implemented here in pure Python
(the production specs venv has no `blake3` package); tests/test_fullnode_l3.py checks it against known vectors.

- `blake3(data)`: BLAKE3-256, unkeyed, any length.
- `rlp_encode` / `rlp_decode`: minimal RLP.
- `mpt_root(items, h)`: root of the Yellow Paper MPT over {32-byte path: value bytes} with node hash `h`
  (children shorter than 32 bytes are inlined; the root is always hashed).
- `verify_proof(root, path, proof, h)`: walk an eth_getProof node list; returns the leaf value, or None for a valid
  proof of absence; raises ProofError for an invalid proof.
- `state_root(alloc, h)`: root of a genesis-style alloc ({addr: {balance, nonce, code, storage}}).
"""
from __future__ import annotations

# ------------------------------------------------------------------------------------------------ hashes
_RC = [0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000, 0x000000000000808B,
       0x0000000080000001, 0x8000000080008081, 0x8000000000008009, 0x000000000000008A, 0x0000000000000088,
       0x0000000080008009, 0x000000008000000A, 0x000000008000808B, 0x800000000000008B, 0x8000000000008089,
       0x8000000000008003, 0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
       0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008]
_ROT = [[0, 36, 3, 41, 18], [1, 44, 10, 45, 2], [62, 6, 43, 15, 61], [28, 55, 25, 21, 56], [27, 20, 39, 8, 14]]
_M64 = (1 << 64) - 1


def _keccak_f(a: list) -> None:
    for rc in _RC:
        c = [a[x][0] ^ a[x][1] ^ a[x][2] ^ a[x][3] ^ a[x][4] for x in range(5)]
        d = [c[(x - 1) % 5] ^ (((c[(x + 1) % 5] << 1) | (c[(x + 1) % 5] >> 63)) & _M64) for x in range(5)]
        a[:] = [[a[x][y] ^ d[x] for y in range(5)] for x in range(5)]
        b = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                r = _ROT[x][y]
                b[y][(2 * x + 3 * y) % 5] = ((a[x][y] << r) | (a[x][y] >> (64 - r))) & _M64 if r else a[x][y]
        a[:] = [[b[x][y] ^ ((~b[(x + 1) % 5][y]) & b[(x + 2) % 5][y]) for y in range(5)] for x in range(5)]
        a[0][0] ^= rc


def _keccak256_py(data: bytes) -> bytes:
    rate = 136
    msg = bytearray(data) + b"\x01"
    msg += b"\x00" * (-len(msg) % rate)
    msg[-1] |= 0x80
    a = [[0] * 5 for _ in range(5)]
    for off in range(0, len(msg), rate):
        for i in range(rate // 8):
            a[i % 5][i // 5] ^= int.from_bytes(msg[off + 8 * i:off + 8 * i + 8], "little")
        _keccak_f(a)
    return b"".join(a[i % 5][i // 5].to_bytes(8, "little") for i in range(4))


try:
    from Crypto.Hash import keccak as _keccak

    def keccak256(data: bytes) -> bytes:
        return _keccak.new(digest_bits=256, data=bytes(data)).digest()
except ImportError:  # outer test env without pycryptodome
    keccak256 = _keccak256_py


_IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_CHUNK_START, _CHUNK_END, _PARENT, _ROOT = 1, 2, 4, 8
_M = 0xFFFFFFFF


def _rotr(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & _M


def _g(s: list, a: int, b: int, c: int, d: int, x: int, y: int) -> None:
    s[a] = (s[a] + s[b] + x) & _M
    s[d] = _rotr(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & _M
    s[b] = _rotr(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b] + y) & _M
    s[d] = _rotr(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & _M
    s[b] = _rotr(s[b] ^ s[c], 7)


def _compress(cv: tuple | list, block: bytes, counter: int, block_len: int, flags: int) -> list:
    m = [int.from_bytes(block[4 * i:4 * i + 4], "little") for i in range(16)]
    s = list(cv) + list(_IV[:4]) + [counter & _M, (counter >> 32) & _M, block_len, flags]
    for r in range(7):
        _g(s, 0, 4, 8, 12, m[0], m[1])
        _g(s, 1, 5, 9, 13, m[2], m[3])
        _g(s, 2, 6, 10, 14, m[4], m[5])
        _g(s, 3, 7, 11, 15, m[6], m[7])
        _g(s, 0, 5, 10, 15, m[8], m[9])
        _g(s, 1, 6, 11, 12, m[10], m[11])
        _g(s, 2, 7, 8, 13, m[12], m[13])
        _g(s, 3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[i] for i in _PERM]
    return [s[i] ^ s[i + 8] for i in range(8)] + [s[i + 8] ^ cv[i] for i in range(8)]


def _words_to_bytes(w: list) -> bytes:
    return b"".join(x.to_bytes(4, "little") for x in w)


def _chunk_output(chunk: bytes, counter: int) -> tuple:
    """(cv, last_block, last_len, flags) of a chunk before its final compression."""
    cv = list(_IV)
    blocks = [chunk[i:i + 64] for i in range(0, len(chunk), 64)] or [b""]
    for i, blk in enumerate(blocks):
        flags = (_CHUNK_START if i == 0 else 0) | (_CHUNK_END if i == len(blocks) - 1 else 0)
        if i == len(blocks) - 1:
            return cv, blk.ljust(64, b"\0"), len(blk), flags, counter
        cv = _compress(cv, blk, counter, 64, flags)[:8]
    raise AssertionError


def blake3(data: bytes) -> bytes:
    data = bytes(data)
    chunks = [data[i:i + 1024] for i in range(0, len(data), 1024)] or [b""]
    if len(chunks) == 1:
        cv, blk, ln, flags, ctr = _chunk_output(chunks[0], 0)
        return _words_to_bytes(_compress(cv, blk, ctr, ln, flags | _ROOT)[:8])
    stack: list = []
    for i, ch in enumerate(chunks[:-1]):
        cv, blk, ln, flags, ctr = _chunk_output(ch, i)
        new = _compress(cv, blk, ctr, ln, flags)[:8]
        total = i + 1
        while total & 1 == 0:
            new = _compress(_IV, _words_to_bytes(stack.pop() + new), 0, 64, _PARENT)[:8]
            total >>= 1
        stack.append(new)
    cv, blk, ln, flags, ctr = _chunk_output(chunks[-1], len(chunks) - 1)
    out = (cv, blk, ctr, ln, flags)
    while stack:
        right = _compress(*out)[:8]
        out = (list(_IV), _words_to_bytes(stack.pop() + right), 0, 64, _PARENT)
    cv, blk, ctr, ln, flags = out
    return _words_to_bytes(_compress(cv, blk, ctr, ln, flags | _ROOT)[:8])


EMPTY_KECCAK_ROOT = keccak256(b"\x80")
EMPTY_B3_ROOT = blake3(b"\x80")
EMPTY_CODE_HASH = keccak256(b"")


# ------------------------------------------------------------------------------------------------ RLP
def rlp_encode(x) -> bytes:
    if isinstance(x, (bytes, bytearray)):
        x = bytes(x)
        if len(x) == 1 and x[0] < 0x80:
            return x
        return _rlp_len(len(x), 0x80) + x
    if isinstance(x, int):
        return rlp_encode(x.to_bytes((x.bit_length() + 7) // 8, "big") if x else b"")
    body = b"".join(rlp_encode(i) for i in x)
    return _rlp_len(len(body), 0xC0) + body


def _rlp_len(n: int, off: int) -> bytes:
    if n < 56:
        return bytes([off + n])
    b = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([off + 55 + len(b)]) + b


def rlp_item(d: bytes, i: int):
    p = d[i]
    if p < 0x80:
        return d[i:i + 1], i + 1
    if p < 0xB8:
        n = p - 0x80
        return d[i + 1:i + 1 + n], i + 1 + n
    if p < 0xC0:
        ll = p - 0xB7
        n = int.from_bytes(d[i + 1:i + 1 + ll], "big")
        return d[i + 1 + ll:i + 1 + ll + n], i + 1 + ll + n
    if p < 0xF8:
        n, s = p - 0xC0, i + 1
    else:
        ll = p - 0xF7
        n, s = int.from_bytes(d[i + 1:i + 1 + ll], "big"), i + 1 + ll
    out, j = [], s
    while j < s + n:
        it, j = rlp_item(d, j)
        out.append(it)
    if j != s + n:
        raise ValueError("bad rlp list length")
    return out, s + n


def rlp_decode(d: bytes):
    it, j = rlp_item(bytes(d), 0)
    if j != len(d):
        raise ValueError("trailing rlp bytes")
    return it


def decode_bal(raw: str | bytes) -> dict[bytes, set[bytes]]:
    """Decode an EIP-7928 block access list RLP into {20-byte address: {32-byte storage keys}}."""
    data = bytes.fromhex(raw[2:] if raw.startswith("0x") else raw) if isinstance(raw, str) else bytes(raw)
    lst, _ = rlp_item(data, 0)
    out: dict[bytes, set[bytes]] = {}
    for a in lst:
        addr = bytes(a[0]).rjust(20, b"\0")
        keys = {bytes(c[0]).rjust(32, b"\0") for c in a[1]} | {bytes(r).rjust(32, b"\0") for r in a[2]}
        out.setdefault(addr, set()).update(keys)
    return out


# ------------------------------------------------------------------------------------------------ trie
def _nibbles(b: bytes) -> list[int]:
    out = []
    for x in b:
        out += [x >> 4, x & 15]
    return out


def _hp(nibs: list[int], leaf: bool) -> bytes:
    flag = (2 if leaf else 0) + (len(nibs) & 1)
    nibs = ([flag] if len(nibs) & 1 else [flag, 0]) + list(nibs)
    return bytes(nibs[i] << 4 | nibs[i + 1] for i in range(0, len(nibs), 2))


def _un_hp(b: bytes) -> tuple[list[int], bool]:
    n = _nibbles(b)
    flag = n[0]
    return (n[1:] if flag & 1 else n[2:]), bool(flag & 2)


def _node(items: list[tuple[list[int], bytes]], depth: int, h):
    """Structured node (lists/bytes) for items sharing the first `depth` nibbles."""
    if len(items) == 1:
        k, v = items[0]
        return [_hp(k[depth:], True), v]
    first = items[0][0]
    common = depth
    while all(len(k) > common and k[common] == first[common] for k, _ in items):
        common += 1
    if common > depth:
        return [_hp(first[depth:common], False), _ref(_node(items, common, h), h)]
    branch: list = [b""] * 17
    for nib in range(16):
        sub = [(k, v) for k, v in items if len(k) > depth and k[depth] == nib]
        if sub:
            branch[nib] = _ref(_node(sub, depth + 1, h), h)
    for k, v in items:
        if len(k) == depth:
            branch[16] = v
    return branch


def _ref(node, h):
    enc = rlp_encode(node)
    return node if len(enc) < 32 else h(enc)


def mpt_root(items: dict[bytes, bytes], h) -> bytes:
    if not items:
        return h(b"\x80")
    its = sorted((_nibbles(k), v) for k, v in items.items())
    return h(rlp_encode(_node(its, 0, h)))


def storage_root(storage: dict[int, int], h) -> bytes:
    return mpt_root({keccak256(k.to_bytes(32, "big")): rlp_encode(v) for k, v in storage.items() if v}, h)


def _int(x) -> int:
    return int(x, 16) if isinstance(x, str) else int(x or 0)


def state_root(alloc: dict, h) -> bytes:
    items = {}
    for a, acc in alloc.items():
        code = bytes.fromhex(acc.get("code", "0x")[2:]) if acc.get("code") else b""
        st = {_int(k): _int(v) for k, v in (acc.get("storage") or {}).items()}
        leaf = rlp_encode([_int(acc.get("nonce", 0)), _int(acc.get("balance", 0)), storage_root(st, h), keccak256(code)])
        items[keccak256(bytes.fromhex(a[2:]))] = leaf
    return mpt_root(items, h)


class ProofError(Exception):
    pass


def verify_proof(root: bytes, path: bytes, proof: list, h) -> bytes | None:
    """Value at `path` (already hashed, 32 bytes) proven against `root`, None if proven absent."""
    db = {}
    for p in proof:
        b = bytes.fromhex(p[2:]) if isinstance(p, str) else bytes(p)
        db[h(b)] = b
    if root not in db:
        if not db and root == h(b"\x80"):
            return None          # empty trie: an empty proof proves absence
        raise ProofError(f"root node {root.hex()} not in proof")
    node = rlp_decode(db[root])
    key = _nibbles(path)
    while True:
        if node == b"":
            return None
        if not isinstance(node, list):
            raise ProofError("node is not a list")
        if len(node) == 17:
            if not key:
                return node[16] or None
            child, key = node[key[0]], key[1:]
        elif len(node) == 2:
            nibs, leaf = _un_hp(node[0])
            if leaf:
                return node[1] if nibs == key else None
            if key[:len(nibs)] != nibs:
                return None
            child, key = node[1], key[len(nibs):]
        else:
            raise ProofError(f"node with {len(node)} items")
        if isinstance(child, list):
            node = child             # embedded (< 32 bytes)
        elif child == b"":
            return None
        elif len(child) == 32:
            if child not in db:
                raise ProofError(f"node {child.hex()} missing from proof")
            node = rlp_decode(db[child])
        else:
            raise ProofError(f"bad child reference of {len(child)} bytes")
