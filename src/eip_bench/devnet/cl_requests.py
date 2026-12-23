"""Helpers that push EL->CL requests through the chain (EIP-6110 deposits, EIP-7002 withdrawals/exits, EIP-7251 consolidations).

They submit ordinary transactions to the system contracts that exist in the devnet genesis; whether the CL then acts
on them depends on validator credentials (genesis validators have the credentials prysmctl gives them), so scenarios
should assert on what the chain allows (e.g. a top-up deposit raises a balance after the pending-deposit queue).
"""
from __future__ import annotations

from .cl_ssz import deposit_signature, interop_pubkey
from .cl_ssz import sha as _sha
from .cluster import Devnet
from .config import DEPOSIT_CONTRACT, interop_sk

WITHDRAWAL_REQUEST_CONTRACT = "0x00000961Ef480Eb55e80D19ad83579A64c007002"
CONSOLIDATION_REQUEST_CONTRACT = "0x0000BBdDc7CE488642fb579F8B00f3a590007251"
BUILDER_EXIT_CONTRACT = "0x000064d678505ad48f8ccb093bc65613800e8282"


def validator(d: Devnet, index: int, port_key: str = "beacon", state: str = "head") -> dict:
    return d.beacon_api(f"/eth/v1/beacon/states/{state}/validators/{index}", port_key=port_key)["data"]


def deposit_data_root(pubkey: bytes, wc: bytes, amount_gwei: int, signature: bytes) -> bytes:
    pk_root = _sha(pubkey, b"\0" * 16)
    amount_root = amount_gwei.to_bytes(8, "little") + b"\0" * 24
    sig_root = _sha(_sha(signature[:64]), _sha(signature[64:], b"\0" * 32))
    return _sha(_sha(pk_root, wc), _sha(amount_root, sig_root))


def _abi_bytes(b: bytes) -> bytes:
    return len(b).to_bytes(32, "big") + b + b"\0" * (-len(b) % 32)


def deposit_calldata(pubkey: bytes, wc: bytes, amount_gwei: int, signature: bytes = b"\x11" * 96) -> bytes:
    """Calldata of deposit(pubkey, withdrawal_credentials, signature, deposit_data_root) (top-ups: the signature is not
    checked)."""
    from ethereum.crypto.hash import keccak256
    root = deposit_data_root(pubkey, wc, amount_gwei, signature)
    sel = bytes(keccak256(b"deposit(bytes,bytes,bytes,bytes32)"))[:4]
    parts = [_abi_bytes(pubkey), _abi_bytes(wc), _abi_bytes(signature)]
    offs, o = [], 128
    for part in parts:
        offs.append(o)
        o += len(part)
    return sel + b"".join(x.to_bytes(32, "big") for x in offs) + root + b"".join(parts)


def deposit_tx(d: Devnet, sender: int, nonce: int, validator_index: int, amount_gwei: int = 1_000_000_000, *,
               gas_limit: int = 500_000) -> str:
    """Signed top-up deposit (raw, not sent) for an existing validator (its own credentials) via the real deposit contract."""
    from execution_testing import Address

    from .scenarios import signed_tx
    v = validator(d, validator_index)["validator"]
    data = deposit_calldata(bytes.fromhex(v["pubkey"][2:]), bytes.fromhex(v["withdrawal_credentials"][2:]), amount_gwei)
    return signed_tx(sender, nonce, to=Address(DEPOSIT_CONTRACT), value=amount_gwei * 10**9, data=data, gas_limit=gas_limit)


def submit_deposit(d: Devnet, sender: int, validator_index: int, amount_gwei: int = 1_000_000_000, *,
                   gas_limit: int = 500_000) -> str:
    """Top-up deposit for an existing validator via the real deposit contract (signature is not checked for top-ups)."""
    from .scenarios import next_nonce
    return d.send_tx(deposit_tx(d, sender, next_nonce(d, sender), validator_index, amount_gwei, gas_limit=gas_limit))


def exec_creds(address: str, prefix: str = "0x01") -> str:
    """0x-hex 32-byte execution withdrawal credentials (`prefix || 00*11 || address`)."""
    p = prefix if prefix.startswith("0x") else "0x" + prefix
    return p.lower() + "00" * 11 + address[2:].lower()


def exec_creds_bytes(address: str, prefix: int = 0x01) -> bytes:
    """Raw 32-byte execution withdrawal credentials (`bytes([prefix]) || 00*11 || address`)."""
    return bytes([prefix]) + b"\0" * 11 + bytes.fromhex(address[2:])


def new_validator_deposit_tx(
    d: Devnet,
    sender: int,
    key_index: int,
    amount_gwei: int = 32 * 10**9,
    *,
    prefix: int = 0x01,
    wc: bytes | None = None,
    nonce: int | None = None,
    gas_limit: int = 2_000_000,
    valid_sig: bool = True,
    signature: bytes | None = None,
) -> tuple[str, str]:
    """Signed EIP-6110 deposit transaction for a new validator (`interop_sk(key_index)`).
    Returns `(0x-hex pubkey, raw signed tx)`."""
    from execution_testing import Address

    from .scenarios import addr, next_nonce, signed_tx

    pk = interop_pubkey(key_index)
    creds = wc if wc is not None else exec_creds_bytes(addr(sender), prefix=prefix)
    if signature is not None:
        sig = signature
    elif valid_sig:
        sig = deposit_signature(interop_sk(key_index), pk, creds, amount_gwei)
    else:
        sig = b"\x00" * 96
    data = deposit_calldata(pk, creds, amount_gwei, sig)
    n = next_nonce(d, sender) if nonce is None else nonce
    raw = signed_tx(sender, n, to=Address(DEPOSIT_CONTRACT), value=amount_gwei * 10**9, data=data, gas_limit=gas_limit)
    return "0x" + pk.hex(), raw


def fee(d: Devnet, contract: str) -> int:
    """Current fee of a request system contract (its answer to empty calldata)."""
    return int(d.el_rpc("eth_call", {"to": contract, "data": "0x"}, "latest"), 16)


def withdrawal_fee(d: Devnet) -> int:
    return fee(d, WITHDRAWAL_REQUEST_CONTRACT)


def consolidation_fee(d: Devnet) -> int:
    return fee(d, CONSOLIDATION_REQUEST_CONTRACT)


def fake_exponential(factor: int, numerator: int, denominator: int) -> int:
    """EIP-4844 / EIP-7002 integer approximation of factor * e ** (numerator / denominator)."""
    i, out, acc = 1, 0, factor * denominator
    while acc > 0:
        out += acc
        acc = acc * numerator // (denominator * i)
        i += 1
    return out // denominator


def withdrawal_request_tx(d: Devnet, sender: int, nonce: int, pubkey: bytes, amount_gwei: int) -> str:
    """Signed EIP-7002 request transaction (raw, not sent): fee paid twice, 2M gas."""
    from execution_testing import Address

    from .scenarios import signed_tx
    return signed_tx(sender, nonce, to=Address(WITHDRAWAL_REQUEST_CONTRACT), value=withdrawal_fee(d) * 2,
                     data=pubkey + amount_gwei.to_bytes(8, "big"), gas_limit=2_000_000)


def consolidation_request_tx(d: Devnet, sender: int, nonce: int, source_pubkey: bytes, target_pubkey: bytes,
                             value: int | None = None) -> str:
    """Signed EIP-7251 request transaction (raw, not sent): fee paid twice unless `value`, 2M gas."""
    from execution_testing import Address

    from .scenarios import signed_tx
    return signed_tx(sender, nonce, to=Address(CONSOLIDATION_REQUEST_CONTRACT),
                     value=consolidation_fee(d) * 2 if value is None else value, data=source_pubkey + target_pubkey,
                     gas_limit=2_000_000)


def builder_exit_tx(d: Devnet, sender: int, nonce: int, pubkey: bytes) -> str:
    """Signed builder-exit request transaction (raw, not sent): fee paid twice, 2M gas."""
    from execution_testing import Address

    from .scenarios import signed_tx
    return signed_tx(sender, nonce, to=Address(BUILDER_EXIT_CONTRACT), value=fee(d, BUILDER_EXIT_CONTRACT) * 2, data=pubkey,
                     gas_limit=2_000_000)


def submit_withdrawal_request(d: Devnet, sender: int, validator_index: int | None, amount_gwei: int, *, pubkey: bytes | None = None,
                              nonce: int | None = None) -> str:
    """EIP-7002 request from account `sender` (2M gas: from Amsterdam the queue's new storage slots cost state gas, 300k reverts; must be the validator's withdrawal address to take effect); amount 0 = full exit.
    `pubkey` instead of `validator_index` sends a request for any 48 bytes (e.g. a key that is not a validator)."""
    from .scenarios import next_nonce
    if pubkey is None:
        pubkey = bytes.fromhex(validator(d, validator_index)["validator"]["pubkey"][2:])
    return d.send_tx(withdrawal_request_tx(d, sender, next_nonce(d, sender) if nonce is None else nonce, pubkey, amount_gwei))


def submit_consolidation_request(d: Devnet, sender: int, source_pubkey: bytes, target_pubkey: bytes, *, nonce: int | None = None,
                                 value: int | None = None) -> str:
    """EIP-7251 request (source == target: switch to compounding) from account `sender`; the fee is read from the contract
    (empty calldata) and paid twice, so a fee rise in the same block does not revert the call."""
    from .scenarios import next_nonce
    return d.send_tx(consolidation_request_tx(d, sender, next_nonce(d, sender) if nonce is None else nonce, source_pubkey,
                                              target_pubkey, value))


def submit_exit(d: Devnet, sender: int, validator_index: int) -> str:
    return submit_withdrawal_request(d, sender, validator_index, 0)
