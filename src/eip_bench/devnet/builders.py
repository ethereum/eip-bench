"""External-builder (EIP-8282) deposit and `ExecutionPayloadBid` (EIP-7495/EIP-7916) helpers
shared across CL medium builder scenarios (`bid-burn`, `blob-inclusion-reward`,
`builder-withholding-penalty`).

Pure-Python SSZ progressive merkleization + `py_ecc` BLS signing — replaces both the verbatim
inline copies in `bid-burn`/`blob-inclusion-reward` and the standalone `bid_signer.py` subprocess
previously spawned in the pyspec venv by `builder-withholding-penalty`.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from . import cl_requests as R
from .cl_ssz import ZERO, b32, sha, u64
from .cluster import RPCError, http_json
from .config import fork_version
from .scenarios import addr, next_nonce, signed_tx

BUILDER_DEPOSIT = "0x0000bff46984e3725691fa540a8c7589300d8282"
SELF_BUILD = 2**64 - 1
G1_INFINITY = "0x" + "c0" + "00" * 47
DOMAIN_BUILDER_DEPOSIT = bytes.fromhex("0e000000")
DOMAIN_BEACON_BUILDER = bytes.fromhex("0b000000")


def _hx(x: str) -> bytes:
    return bytes.fromhex(x[2:] if x.startswith("0x") else x)


def merkleize(chunks: list[bytes], limit: int) -> bytes:
    """Standard SSZ merkleization padded with `ZERO` up to the next power of two >= `limit`."""
    n = 1
    while n < limit:
        n *= 2
    layer = list(chunks) + [ZERO] * (n - len(chunks))
    while len(layer) > 1:
        layer = [sha(layer[i], layer[i + 1]) for i in range(0, len(layer), 2)]
    return layer[0]


def merkleize_progressive(chunks: list[bytes], num_leaves: int = 1) -> bytes:
    """EIP-7916 progressive merkleization."""
    if not chunks:
        return ZERO
    return sha(
        merkleize(chunks[:num_leaves], num_leaves),
        merkleize_progressive(chunks[num_leaves:], num_leaves * 4),
    )


def _empty_execution_requests_root() -> str:
    """`hash_tree_root(ExecutionRequests())` under Gloas/BenchFork (ProgressiveContainer width=5 of
    5 empty ProgressiveLists: deposits, withdrawals, consolidations, builder_deposits, builder_exits)."""
    empty_list = sha(ZERO, (0).to_bytes(32, "little"))
    root = sha(merkleize_progressive([empty_list] * 5), ((1 << 5) - 1).to_bytes(32, "little"))
    return "0x" + root.hex()


EMPTY_EXECUTION_REQUESTS_ROOT = _empty_execution_requests_root()


def bid_root(b: dict) -> bytes:
    """`hash_tree_root(ExecutionPayloadBid)` (EIP-7495 ProgressiveContainer of 12 active fields;
    `blob_kzg_commitments` is an EIP-7916 ProgressiveList[Bytes48])."""
    commitments_raw = b.get("blob_kzg_commitments") or []
    roots = [sha(_hx(c)[:32], _hx(c)[32:] + b"\0" * 16) for c in commitments_raw]
    commitments = sha(merkleize_progressive(roots), len(roots).to_bytes(32, "little"))
    fields = [
        _hx(b["parent_block_hash"]),
        _hx(b["parent_block_root"]),
        _hx(b["block_hash"]),
        _hx(b["prev_randao"]),
        _hx(b["fee_recipient"]) + b"\0" * 12,
        u64(b["gas_limit"]),
        u64(b["builder_index"]),
        u64(b["slot"]),
        u64(b["value"]),
        u64(b["execution_payment"]),
        commitments,
        _hx(b["execution_requests_root"]),
    ]
    return sha(merkleize_progressive(fields), ((1 << 12) - 1).to_bytes(32, "little"))


def compute_domain(domain_type: bytes, version_hex: str, genesis_validators_root: bytes = ZERO) -> bytes:
    """SSZ `compute_domain(domain_type, fork_version, genesis_validators_root)`."""
    return domain_type + sha(_hx(version_hex) + b"\0" * 28, genesis_validators_root)[:28]


def sign_with_sk(sk: int, root: bytes, domain: bytes) -> bytes:
    from py_ecc.bls import G2ProofOfPossession as bls
    return bytes(bls.Sign(sk, sha(root, domain)))


def builder_pubkey(sk: int) -> bytes:
    from py_ecc.bls import G2ProofOfPossession as bls
    return bytes(bls.SkToPk(sk))


def sign_builder_deposit(sk: int, withdrawal_credentials: bytes | str, amount_gwei: int,
                         genesis_fork_version: str | None = None) -> tuple[bytes, bytes]:
    """Sign an EIP-8282 `DepositMessage` under `DOMAIN_BUILDER_DEPOSIT`. Returns `(pubkey_bytes, sig_bytes)`."""
    pk = builder_pubkey(sk)
    wc = _hx(withdrawal_credentials) if isinstance(withdrawal_credentials, str) else bytes(withdrawal_credentials)
    msg_root = merkleize([sha(pk, b"\0" * 16), wc, u64(amount_gwei), ZERO], 4)
    dom = compute_domain(DOMAIN_BUILDER_DEPOSIT, genesis_fork_version or fork_version(0), ZERO)
    return pk, sign_with_sk(sk, msg_root, dom)


def builder_deposit_tx(d, sender: int, sk: int, amount_gwei: int, *, nonce: int | None = None,
                       gas_limit: int = 2_000_000) -> str:
    """Signed EIP-8282 builder deposit tx (0xB0 credentials pointing to `addr(sender)`)."""
    from execution_testing import Address
    creds = bytes([0xB0]) + b"\0" * 11 + b32(addr(sender))
    pk, sig = sign_builder_deposit(sk, creds, amount_gwei)
    data = pk + creds + amount_gwei.to_bytes(8, "big") + sig
    n = next_nonce(d, sender) if nonce is None else nonce
    return signed_tx(sender, n, to=Address(BUILDER_DEPOSIT),
                     value=R.fee(d, BUILDER_DEPOSIT) * 2 + amount_gwei * 10**9,
                     data=data, gas_limit=gas_limit)


def sign_bid(sk: int, message: dict, version_hex: str, genesis_validators_root: bytes) -> dict:
    """Build a `SignedExecutionPayloadBid` JSON object ready for `POST /eth/v1/beacon/execution_payload_bids`."""
    m = dict(message)
    m.setdefault("execution_requests_root", EMPTY_EXECUTION_REQUESTS_ROOT)
    m.setdefault("blob_kzg_commitments", [])
    sig = sign_with_sk(sk, bid_root(m), compute_domain(DOMAIN_BEACON_BUILDER, version_hex, genesis_validators_root))
    return {"message": m, "signature": "0x" + sig.hex()}


def find_builder(state: dict, sk_or_pubkey: int | bytes | str) -> tuple[int, dict] | None:
    """Find `(index, builder_dict)` in a debug state's `builders` list by secret key or pubkey."""
    if isinstance(sk_or_pubkey, int):
        pk = "0x" + builder_pubkey(sk_or_pubkey).hex()
    elif isinstance(sk_or_pubkey, (bytes, bytearray)):
        pk = "0x" + bytes(sk_or_pubkey).hex()
    else:
        pk = sk_or_pubkey.lower()
    for i, b in enumerate(state.get("builders") or []):
        if b["pubkey"].lower() == pk:
            return i, b
    return None


def get_builder(d, state_id: str, pubkey: str) -> dict | None:
    """Query `POST /eth/v1/beacon/states/{state_id}/builders` for one builder pubkey; None on 400/404/empty."""
    try:
        data = d.beacon_api(f"/eth/v1/beacon/states/{state_id}/builders", payload={"ids": [pubkey]})["data"]
    except RPCError as e:
        if e.code in (400, 404):
            return None
        raise
    return data[0] if data else None


def post_bid(d, signed: dict, *, version: str = "benchfork", timeout: float = 10.0) -> None:
    """POST a `SignedExecutionPayloadBid` to the beacon node; raises `RPCError` on HTTP error."""
    url = f"http://127.0.0.1:{d.ports['beacon']}/eth/v1/beacon/execution_payload_bids"
    try:
        http_json(url, signed, headers={"Eth-Consensus-Version": version}, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise RPCError("execution_payload_bids", {"code": e.code, "message": e.read().decode(errors="replace")[:300]}) \
            from None


def post_bid_status(d, signed: dict, *, version: str = "benchfork", timeout: float = 15.0) -> tuple[int, str]:
    """POST a `SignedExecutionPayloadBid` and return `(http_status, body_snippet)` without raising on 4xx/5xx."""
    req = urllib.request.Request(
        f"http://127.0.0.1:{d.ports['beacon']}/eth/v1/beacon/execution_payload_bids",
        data=json.dumps(signed).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "Eth-Consensus-Version": version},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode(errors="replace")[:300]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:300]


def envelope_known(d, block_id: int | str, *, timeout: float = 2.0) -> bool:
    """Whether the beacon node holds an execution payload envelope for `block_id` (slot or root)."""
    try:
        d.beacon_api(f"/eth/v1/beacon/execution_payload_envelopes/{block_id}", timeout=timeout)
        return True
    except RPCError as e:
        if isinstance(block_id, str) and e.code != 404:
            raise
        return False


def block_gas_limit(parent: int, target: int) -> int:
    """Next block's gas limit compatible with `parent` and `target`."""
    diff = max(parent // 1024 - 1, 0)
    return min(max(target, parent - diff), parent + diff)


def override_block_value(d, value_gwei: int) -> None:
    """Configure the engine proxy to report `value_gwei` (in wei) as `result.blockValue` on `engine_getPayloadV4..7`."""
    value_hex = hex(value_gwei * 10**9)
    d.proxy_rules([
        {"id": f"bv{v}", "method": f"engine_getPayloadV{v}", "index": 0, "times": 1_000_000,
         "response_path": "result.blockValue", "value": value_hex}
        for v in (4, 5, 6, 7)
    ])
