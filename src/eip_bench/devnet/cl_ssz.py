"""Minimal SSZ hashing and BLS signing with the devnet's interop keys, shared by the CL task scenarios.

`sign(d, index, root, domain_type, version)` signs `root` with validator `index`'s interop key in the domain of
fork version `version` (an index of pair/config.fork_version: CAPELLA, GLOAS, BENCHFORK; `fork_at(d, epoch)` is the fork
of an epoch) and the devnet's genesis validators root (`Devnet.genesis_validators_root`, fetched once).
"""
from __future__ import annotations

import hashlib

from .config import fork_version, interop_sk

ZERO = b"\0" * 32
DOMAIN_BEACON_PROPOSER = bytes.fromhex("00000000")
DOMAIN_BEACON_ATTESTER = bytes.fromhex("01000000")
DOMAIN_DEPOSIT = bytes.fromhex("03000000")
DOMAIN_VOLUNTARY_EXIT = bytes.fromhex("04000000")
DOMAIN_BLS_TO_EXECUTION_CHANGE = bytes.fromhex("0a000000")
GENESIS, CAPELLA, GLOAS, BENCHFORK = 0, 3, 7, 8   # fork_version indices (pair/config.cl_config)


def sha(*parts: bytes) -> bytes:
    return hashlib.sha256(b"".join(parts)).digest()


def u64(x: int) -> bytes:
    """uint64 hash-tree leaf."""
    return int(x).to_bytes(8, "little") + b"\0" * 24


def b32(h: str) -> bytes:
    """0x-hex string -> bytes."""
    return bytes.fromhex(h[2:])


def merkle(leaves: list[bytes]) -> bytes:
    while len(leaves) & (len(leaves) - 1):
        leaves = leaves + [ZERO]
    while len(leaves) > 1:
        leaves = [sha(leaves[i], leaves[i + 1]) for i in range(0, len(leaves), 2)]
    return leaves[0]


def header_root(h: dict) -> bytes:
    """hash_tree_root of a BeaconBlockHeader (Beacon API JSON)."""
    return merkle([u64(int(h["slot"])), u64(int(h["proposer_index"])), b32(h["parent_root"]), b32(h["state_root"]),
                   b32(h["body_root"])])


def bits(hexstr: str, n: int | None = None) -> list[bool]:
    """The first `n` bits (all when None) of an SSZ bitfield / bitvector (hex, little-endian bit order)."""
    b = bytes.fromhex(hexstr[2:] if hexstr.startswith("0x") else hexstr)
    return [bool(b[i // 8] >> (i % 8) & 1) for i in range(len(b) * 8 if n is None else n)]


def fork_at(d, epoch: int) -> int:
    """fork_version index of `epoch` on the devnet: BenchFork from benchfork_epoch, Gloas before (the scenarios sign after Gloas)."""
    return BENCHFORK if epoch >= d.sched.benchfork_epoch else GLOAS


def sign(d, index: int, root: bytes, domain_type: bytes, version: int) -> str:
    """0x-hex BLS signature of `root` by validator `index` (interop key) in domain (domain_type, fork_version(version), gvr)."""
    from py_ecc.bls import G2ProofOfPossession as bls
    domain = domain_type + sha(b32(fork_version(version)) + b"\0" * 28, d.genesis_validators_root())[:28]
    return "0x" + bytes(bls.Sign(interop_sk(index), sha(root, domain))).hex()


def check_interop_key(d, index: int) -> bytes:
    """Validator `index`'s pubkey; Fail unless it is the one of its interop key."""
    from py_ecc.bls import G2ProofOfPossession as bls

    from .scenarios import Fail
    pubkey = b32(d.beacon_api(f"/eth/v1/beacon/states/head/validators/{index}")["data"]["validator"]["pubkey"])
    if bytes(bls.SkToPk(interop_sk(index))) != pubkey:
        raise Fail(f"interop key of validator {index} does not match its pubkey")
    return pubkey


def pubkey_root(pubkey: bytes) -> bytes:
    """`hash_tree_root(BLSPubkey)` (48 bytes padded with 16 zero bytes)."""
    return sha(pubkey, ZERO[:16])


def interop_pubkey(index: int) -> bytes:
    """48-byte compressed BLS public key of interop key `index`."""
    from py_ecc.bls import G2ProofOfPossession as bls
    return bytes(bls.SkToPk(interop_sk(index)))


def deposit_signature(sk: int, pubkey: bytes, wc: bytes, amount_gwei: int,
                      genesis_fork_version: str | None = None) -> bytes:
    """96-byte BLS signature of `DepositMessage(pubkey, wc, amount_gwei)` under `DOMAIN_DEPOSIT`
    (genesis fork version, zero genesis validators root)."""
    from py_ecc.bls import G2ProofOfPossession as bls
    msg_root = merkle([pubkey_root(pubkey), wc, u64(amount_gwei), ZERO])
    ver = b32(genesis_fork_version or fork_version(GENESIS))
    domain = DOMAIN_DEPOSIT + sha(ver + b"\0" * 28, ZERO)[:28]
    return bytes(bls.Sign(sk, sha(msg_root, domain)))


def signed_voluntary_exit(d, index: int, epoch: int, *, check_key: bool = False) -> dict:
    """SignedVoluntaryExit of validator `index` at `epoch` (EIP-7044: always the Capella fork version), for
    /eth/v1/beacon/pool/voluntary_exits. check_key: first Fail unless the interop key matches the validator's pubkey."""
    if check_key:
        check_interop_key(d, index)
    return {"message": {"epoch": str(epoch), "validator_index": str(index)},
            "signature": sign(d, index, merkle([u64(epoch), u64(index)]), DOMAIN_VOLUNTARY_EXIT, CAPELLA)}
