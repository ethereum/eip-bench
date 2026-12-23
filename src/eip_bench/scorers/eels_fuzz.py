"""Shared EELS differential-fuzzing harness for Large EL & Cross `verifiers/diff_fuzz.py`.

Eliminates verbatim duplication across `parallel-execution-waves`, `riscv-native-vm`, and
`native-execution-rollups` diff fuzzers:
  - `benchfork_sys_pre()` & `deterministic_senders()`
  - `load_eels_env(eels_src)` loading all BenchFork EELS symbols into a lightweight dict
  - `build_state(M, pre_json)` & `header_to_json(M, hdr, extra_fields=())`
  - `sign_legacy_tx`, `sign_2930_tx`, `sign_1559_tx`, `sign_7702_tx`
  - `eval_statetest_case` & `eval_blocktest_case`
  - `run_diff_fuzz_cli(...)` standard CLI + multiprocessing pool + `manifest.json` writer
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Callable


def hex_u256(v: Any) -> str:
    if isinstance(v, (bytes, bytearray)):
        return hex(int.from_bytes(v, "big"))
    return hex(int(v))


def hex_bytes(v: Any) -> str:
    if not v:
        return "0x"
    if isinstance(v, str):
        return v if v.startswith("0x") else "0x" + v
    return "0x" + bytes(v).hex()


def hex_word32(v: Any) -> str:
    if isinstance(v, (bytes, bytearray)):
        return "0x" + bytes(v).rjust(32, b"\x00").hex()
    return f"0x{int(v):064x}"


def benchfork_sys_pre() -> dict[str, dict]:
    """BenchFork system-contract pre-allocation in `evm` JSON format."""
    from execution_testing.forks import BenchFork
    out: dict[str, dict] = {}
    for k, v in BenchFork.pre_allocation_blockchain().items():
        ah = "0x" + int(k).to_bytes(20, "big").hex()
        out[ah] = {
            "balance": hex_u256(v.get("balance", 0)),
            "nonce": hex_u256(v.get("nonce", 0)),
            "code": hex_bytes(v.get("code", b"")),
            "storage": {hex_word32(sk): hex_word32(sv) for sk, sv in (v.get("storage") or {}).items()},
        }
    return out


def deterministic_senders(prefix: str, count: int = 32) -> list[tuple[Any, bytes, str]]:
    """Deterministic pool of `(PrivateKey, addr_bytes, addr_hex)` sender accounts."""
    from ethereum.crypto.hash import keccak256
    from execution_testing.test_types.transaction_types import PrivateKey
    out: list[tuple[Any, bytes, str]] = []
    for idx in range(1, count + 1):
        pk = PrivateKey(hashlib.sha256(f"{prefix}-{idx}".encode()).digest())
        pub = pk.public_key.format(compressed=False)[1:]
        ab = bytes(keccak256(pub))[12:]
        out.append((pk, ab, "0x" + ab.hex()))
    return out


def load_eels_env(eels_src: str) -> dict[str, Any]:
    """Load BenchFork EELS fork modules and primitives once per worker process."""
    if eels_src and eels_src not in sys.path:
        sys.path.insert(0, eels_src)
    from ethereum.crypto.hash import Hash32, keccak256
    from ethereum.forks.benchfork import fork as bf
    from ethereum.forks.benchfork.block_access_lists import (
        BlockAccessListBuilder,
        build_block_access_list,
        hash_block_access_list,
        validate_block_access_list_gas_limit,
    )
    from ethereum.forks.benchfork.blocks import Block, Header, Withdrawal
    from ethereum.forks.benchfork.bloom import logs_bloom
    from ethereum.forks.benchfork.fork_types import Address, Authorization
    from ethereum.forks.benchfork.requests import compute_requests_hash
    from ethereum.forks.benchfork.state_tracker import BlockState, extract_block_diff
    from ethereum.forks.benchfork.transactions import (
        AccessListTransaction,
        FeeMarketTransaction,
        LegacyTransaction,
        SetCodeTransaction,
        encode_transaction,
        signing_hash_155,
        signing_hash_1559,
        signing_hash_2930,
        signing_hash_7702,
    )
    from ethereum.forks.benchfork.vm import BlockEnvironment, BlockOutput
    from ethereum.merkle_patricia_trie import EMPTY_TRIE_ROOT
    from ethereum.merkle_patricia_trie import root as trie_root
    from ethereum.state import EMPTY_CODE_HASH, Account
    from ethereum.state_mpt import State, set_account, set_storage, state_root
    from ethereum_rlp import rlp
    from ethereum_types.bytes import Bytes, Bytes8, Bytes32, Bytes256
    from ethereum_types.numeric import U8, U32, U64, U256, Uint
    from execution_testing.test_types.transaction_types import PrivateKey

    return {
        "bf": bf, "rlp": rlp, "keccak256": keccak256, "Hash32": Hash32, "PrivateKey": PrivateKey,
        "State": State, "BlockState": BlockState, "Account": Account, "Address": Address,
        "Authorization": Authorization, "EMPTY_CODE_HASH": EMPTY_CODE_HASH,
        "set_account": set_account, "set_storage": set_storage, "state_root": state_root,
        "extract_block_diff": extract_block_diff,
        "Header": Header, "Block": Block, "Withdrawal": Withdrawal, "logs_bloom": logs_bloom,
        "compute_requests_hash": compute_requests_hash,
        "BlockAccessListBuilder": BlockAccessListBuilder,
        "build_block_access_list": build_block_access_list,
        "hash_block_access_list": hash_block_access_list,
        "validate_block_access_list_gas_limit": validate_block_access_list_gas_limit,
        "LegacyTransaction": LegacyTransaction, "AccessListTransaction": AccessListTransaction,
        "FeeMarketTransaction": FeeMarketTransaction, "SetCodeTransaction": SetCodeTransaction,
        "encode_transaction": encode_transaction,
        "signing_hash_155": signing_hash_155, "signing_hash_2930": signing_hash_2930,
        "signing_hash_1559": signing_hash_1559, "signing_hash_7702": signing_hash_7702,
        "EMPTY_TRIE_ROOT": EMPTY_TRIE_ROOT, "trie_root": trie_root,
        "BlockEnvironment": BlockEnvironment, "BlockOutput": BlockOutput,
        "Bytes": Bytes, "Bytes8": Bytes8, "Bytes32": Bytes32, "Bytes256": Bytes256,
        "U8": U8, "U32": U32, "U64": U64, "U256": U256, "Uint": Uint,
        "empty_ommers": keccak256(rlp.encode(())),
        "empty_requests_hash": compute_requests_hash([]),
        "empty_bal_hash": keccak256(rlp.encode(())),
        "zero_32": Bytes32(b"\x00" * 32),
        "zero_hash32": Hash32(b"\x00" * 32),
        "zero_bloom": Bytes256(b"\x00" * 256),
        "zero_addr": Address(b"\x00" * 20),
        "zero_nonce": Bytes8(b"\x00" * 8),
        "checked_sys_addrs": [
            "0x" + bytes(bf.WITHDRAWAL_REQUEST_PREDEPLOY_ADDRESS).hex(),
            "0x" + bytes(bf.CONSOLIDATION_REQUEST_PREDEPLOY_ADDRESS).hex(),
            "0x" + bytes(bf.BUILDER_DEPOSIT_CONTRACT_ADDRESS).hex(),
            "0x" + bytes(bf.BUILDER_EXIT_CONTRACT_ADDRESS).hex(),
        ],
    }


def _pk(M: dict[str, Any], priv_key: Any):
    return M["PrivateKey"](priv_key) if isinstance(priv_key, (bytes, bytearray)) else priv_key


def _to(M: dict[str, Any], to: Any):
    if to is None:
        return M["Bytes"](b"")
    return M["Address"](to) if isinstance(to, (bytes, bytearray)) else to


def build_state(M: dict[str, Any], pre_json: dict[str, dict], *, skip_zero_storage: bool = False):
    """Build an EELS `State` object from a JSON `pre` allocation dict."""
    st = M["State"]()
    for addr_hex, acc in pre_json.items():
        a = M["Address"](bytes.fromhex(addr_hex[2:]))
        code_hex = acc.get("code", "0x")
        code_b = M["Bytes"](bytes.fromhex(code_hex[2:])) if code_hex != "0x" else M["Bytes"](b"")
        code_hash = M["keccak256"](code_b) if code_b else M["EMPTY_CODE_HASH"]
        if code_b:
            st._code_store[code_hash] = code_b
        M["set_account"](
            st, a,
            M["Account"](
                nonce=M["Uint"](int(acc.get("nonce", "0x0"), 16)),
                balance=M["U256"](int(acc.get("balance", "0x0"), 16)),
                code_hash=code_hash,
            ),
        )
        for sk, sv in (acc.get("storage") or {}).items():
            vi = int(sv, 16)
            if skip_zero_storage and not vi:
                continue
            M["set_storage"](st, a, M["Bytes32"](int(sk, 16).to_bytes(32, "big")), M["U256"](vi))
    return st


def header_to_json(M: dict[str, Any], h: Any, *, extra_fields: tuple[tuple[str, str], ...] = ()) -> dict[str, str]:
    """Serialize an EELS BenchFork `Header` to blockchain-test JSON (`extra_fields`: `(json_key, attr_name)`)."""
    out = {
        "parentHash": "0x" + bytes(h.parent_hash).hex(),
        "uncleHash": "0x" + bytes(h.ommers_hash).hex(),
        "coinbase": "0x" + bytes(h.coinbase).hex(),
        "stateRoot": "0x" + bytes(h.state_root).hex(),
        "transactionsTrie": "0x" + bytes(h.transactions_root).hex(),
        "receiptTrie": "0x" + bytes(h.receipt_root).hex(),
        "bloom": "0x" + bytes(h.bloom).hex(),
        "difficulty": hex(int(h.difficulty)),
        "number": hex(int(h.number)),
        "gasLimit": hex(int(h.gas_limit)),
        "gasUsed": hex(int(h.gas_used)),
        "timestamp": hex(int(h.timestamp)),
        "extraData": "0x" + bytes(h.extra_data).hex(),
        "mixHash": "0x" + bytes(h.prev_randao).hex(),
        "nonce": "0x" + bytes(h.nonce).hex(),
        "baseFeePerGas": hex(int(h.base_fee_per_gas)),
        "withdrawalsRoot": "0x" + bytes(h.withdrawals_root).hex(),
        "blobGasUsed": hex(int(h.blob_gas_used)),
        "excessBlobGas": hex(int(h.excess_blob_gas)),
        "parentBeaconBlockRoot": "0x" + bytes(h.parent_beacon_block_root).hex(),
        "requestsHash": "0x" + bytes(h.requests_hash).hex(),
        "blockAccessListHash": "0x" + bytes(h.block_access_list_hash).hex(),
        "slotNumber": hex(int(h.slot_number)),
    }
    for jkey, attr in extra_fields:
        out[jkey] = "0x" + bytes(getattr(h, attr)).hex()
    out["hash"] = "0x" + bytes(M["keccak256"](M["rlp"].encode(h))).hex()
    return out


def sign_legacy_tx(M: dict[str, Any], priv_key: Any, *, nonce: int, gas_price: int, gas: int, to: Any,
                   value: int = 0, data: bytes = b"", chain_id: int = 1) -> tuple[Any, bytes]:
    """Sign an EIP-155 legacy transaction; returns `(LegacyTransaction, rlp_bytes)`."""
    pk, to_v = _pk(M, priv_key), _to(M, to)
    tx_u = M["LegacyTransaction"](
        nonce=M["U256"](nonce), gas_price=M["Uint"](gas_price), gas=M["Uint"](gas),
        to=to_v, value=M["U256"](value), data=M["Bytes"](data),
        v=M["U256"](0), r=M["U256"](0), s=M["U256"](0),
    )
    sig = pk.sign_recoverable(bytes(M["signing_hash_155"](tx_u, M["U64"](chain_id))))
    signed = M["LegacyTransaction"](
        nonce=tx_u.nonce, gas_price=tx_u.gas_price, gas=tx_u.gas,
        to=to_v, value=tx_u.value, data=tx_u.data,
        v=M["U256"](sig[64] + chain_id * 2 + 35),
        r=M["U256"](int.from_bytes(sig[:32], "big")),
        s=M["U256"](int.from_bytes(sig[32:64], "big")),
    )
    return signed, bytes(M["rlp"].encode(signed))


def sign_2930_tx(M: dict[str, Any], priv_key: Any, *, chain_id: int, nonce: int, gas_price: int, gas: int,
                 to: Any, value: int = 0, data: bytes = b"", access_list=()) -> bytes:
    """Sign an EIP-2930 type-1 transaction and return raw typed tx bytes (`0x01 || rlp`)."""
    pk, to_v = _pk(M, priv_key), _to(M, to)
    tx_u = M["AccessListTransaction"](
        chain_id=M["U64"](chain_id), nonce=M["U64"](nonce), gas_price=M["Uint"](gas_price),
        gas=M["Uint"](gas), to=to_v, value=M["U256"](value), data=M["Bytes"](data),
        access_list=access_list, y_parity=M["U256"](0), r=M["U256"](0), s=M["U256"](0),
    )
    sig = pk.sign_recoverable(bytes(M["signing_hash_2930"](tx_u)))
    signed = M["AccessListTransaction"](
        chain_id=tx_u.chain_id, nonce=tx_u.nonce, gas_price=tx_u.gas_price,
        gas=tx_u.gas, to=to_v, value=tx_u.value, data=tx_u.data, access_list=access_list,
        y_parity=M["U256"](sig[64]),
        r=M["U256"](int.from_bytes(sig[:32], "big")),
        s=M["U256"](int.from_bytes(sig[32:64], "big")),
    )
    return b"\x01" + bytes(M["rlp"].encode(signed))


def sign_1559_tx(M: dict[str, Any], priv_key: Any, *, chain_id: int = 1, nonce: int, max_priority_fee: int = 1,
                 max_fee: int = 10, gas: int = 120_000, to: Any = None, value: int = 0, data: bytes = b"",
                 access_list=(), encoded: bool = True) -> Any:
    """Sign an EIP-1559 type-2 transaction (returns `encode_transaction(signed)` if `encoded`, else `b'\\x02'+rlp`)."""
    pk, to_v = _pk(M, priv_key), _to(M, to)
    n_ty, p_ty = (M["U256"], M["U8"]) if encoded else (M["U64"], M["U256"])
    tx_u = M["FeeMarketTransaction"](
        chain_id=M["U64"](chain_id), nonce=n_ty(nonce),
        max_priority_fee_per_gas=M["Uint"](max_priority_fee), max_fee_per_gas=M["Uint"](max_fee),
        gas=M["Uint"](gas), to=to_v, value=M["U256"](value), data=M["Bytes"](data),
        access_list=access_list, y_parity=p_ty(0), r=M["U256"](0), s=M["U256"](0),
    )
    sig = pk.sign_recoverable(bytes(M["signing_hash_1559"](tx_u)))
    signed = M["FeeMarketTransaction"](
        chain_id=tx_u.chain_id, nonce=tx_u.nonce,
        max_priority_fee_per_gas=tx_u.max_priority_fee_per_gas, max_fee_per_gas=tx_u.max_fee_per_gas,
        gas=tx_u.gas, to=to_v, value=tx_u.value, data=tx_u.data, access_list=access_list,
        y_parity=p_ty(sig[64]),
        r=M["U256"](int.from_bytes(sig[:32], "big")),
        s=M["U256"](int.from_bytes(sig[32:64], "big")),
    )
    return M["encode_transaction"](signed) if encoded else (b"\x02" + bytes(M["rlp"].encode(signed)))


def sign_7702_tx(M: dict[str, Any], priv_key: Any, *, chain_id: int = 1, nonce: int, max_priority_fee: int,
                 max_fee: int, gas: int, to: Any, value: int, data: bytes,
                 auth_specs: list[tuple[Any, bytes, int]]) -> Any:
    """Sign an EIP-7702 SetCode tx; `auth_specs` is `[(auth_priv_key, impl_addr_bytes, auth_nonce), ...]`."""
    auths = []
    for a_pk, impl_bytes, a_nonce in auth_specs:
        apk = _pk(M, a_pk)
        msg = b"\x05" + bytes(M["rlp"].encode((M["U256"](chain_id), M["Address"](impl_bytes), M["U64"](a_nonce))))
        asig = apk.sign_recoverable(bytes(M["keccak256"](msg)))
        auths.append(
            M["Authorization"](
                chain_id=M["U256"](chain_id), address=M["Address"](impl_bytes), nonce=M["U64"](a_nonce),
                y_parity=M["U8"](asig[64]),
                r=M["U256"](int.from_bytes(asig[:32], "big")),
                s=M["U256"](int.from_bytes(asig[32:64], "big")),
            )
        )
    pk, to_v = _pk(M, priv_key), _to(M, to)
    tx_u = M["SetCodeTransaction"](
        chain_id=M["U64"](chain_id), nonce=M["U256"](nonce),
        max_priority_fee_per_gas=M["Uint"](max_priority_fee), max_fee_per_gas=M["Uint"](max_fee),
        gas=M["Uint"](gas), to=to_v, value=M["U256"](value), data=M["Bytes"](data),
        access_list=(), authorizations=tuple(auths),
        y_parity=M["U8"](0), r=M["U256"](0), s=M["U256"](0),
    )
    sig = pk.sign_recoverable(bytes(M["signing_hash_7702"](tx_u)))
    signed = M["SetCodeTransaction"](
        chain_id=tx_u.chain_id, nonce=tx_u.nonce,
        max_priority_fee_per_gas=tx_u.max_priority_fee_per_gas, max_fee_per_gas=tx_u.max_fee_per_gas,
        gas=tx_u.gas, to=to_v, value=tx_u.value, data=tx_u.data,
        access_list=(), authorizations=tuple(auths),
        y_parity=M["U8"](sig[64]),
        r=M["U256"](int.from_bytes(sig[:32], "big")),
        s=M["U256"](int.from_bytes(sig[32:64], "big")),
    )
    return M["encode_transaction"](signed)


def eval_statetest_case(
    M: dict[str, Any],
    *,
    pre_json: dict[str, dict],
    to_hex: str,
    tx_data: bytes,
    gas_limit: int,
    tx_val: int,
    sender_priv: bytes,
    sender_addr: str,
    coinbase_addr: str,
    gas_price: int = 10,
    block_gas_limit: int = 0x07270E00,
) -> dict[str, Any]:
    """Execute one BenchFork transaction in EELS and build an `evm statetest` fixture dict."""
    bf = M["bf"]
    st = build_state(M, pre_json, skip_zero_storage=True)
    bs = M["BlockState"](st)
    benv = M["BlockEnvironment"](
        chain_id=M["U64"](1), state=bs, block_gas_limit=M["Uint"](block_gas_limit),
        block_hashes=[M["zero_hash32"]], coinbase=M["Address"](bytes.fromhex(coinbase_addr[2:])),
        number=M["Uint"](1), base_fee_per_gas=M["Uint"](7), time=M["U256"](1000),
        prev_randao=M["zero_32"], excess_blob_gas=M["U64"](0),
        parent_beacon_block_root=M["zero_hash32"],
        block_access_list_builder=bf.BlockAccessListBuilder(), slot_number=M["U64"](0),
    )
    bout = M["BlockOutput"]()
    signed_tx, raw_tx = sign_legacy_tx(
        M, sender_priv, nonce=0, gas_price=gas_price, gas=gas_limit,
        to=M["Address"](bytes.fromhex(to_hex[2:])), value=tx_val, data=tx_data,
    )
    bf.process_transaction(benv, bout, signed_tx, M["Uint"](0))
    root = st.compute_state_root(M["extract_block_diff"](bs))
    logs_hash = M["keccak256"](M["rlp"].encode(bout.block_logs))
    return {
        "env": {
            "currentCoinbase": coinbase_addr, "currentGasLimit": hex(block_gas_limit),
            "currentNumber": "0x01", "currentTimestamp": "0x03e8",
            "currentRandom": "0x" + "00" * 32, "currentDifficulty": "0x00",
            "currentBaseFee": "0x07", "currentExcessBlobGas": "0x00", "slotNumber": "0x00",
        },
        "pre": pre_json,
        "transaction": {
            "chainId": "0x01", "nonce": "0x00", "gasPrice": hex(gas_price),
            "gasLimit": [hex(gas_limit)], "to": to_hex, "value": [hex(tx_val)],
            "data": ["0x" + tx_data.hex()], "sender": sender_addr, "secretKey": "0x" + sender_priv.hex(),
        },
        "post": {
            "BenchFork": [{
                "hash": "0x" + bytes(root).hex(), "logs": "0x" + bytes(logs_hash).hex(),
                "txbytes": "0x" + raw_tx.hex(), "indexes": {"data": 0, "gas": 0, "value": 0},
            }]
        },
    }


def eval_blocktest_case(
    M: dict[str, Any],
    *,
    pre_json: dict[str, dict],
    tx_specs: list[tuple],
    sender_priv: bytes,
    coinbase_addr: str,
    block_gas_limit: int = 0x07270E00,
    gen_hdr_extra: dict[str, Any] | None = None,
    b1_hdr_extra_fn: Callable[[Any], dict[str, Any]] | None = None,
    hdr_json_extra: tuple[tuple[str, str], ...] = (),
) -> dict[str, Any]:
    """Execute a 1-block BenchFork blockchain test in EELS (`apply_body`) and return an `evm blocktest` fixture."""
    bf = M["bf"]
    for sa in M["checked_sys_addrs"]:
        pre_json.setdefault(sa, {"nonce": "0x1", "balance": "0x0", "code": "0x00", "storage": {}})
    st = build_state(M, pre_json, skip_zero_storage=True)
    gen_root = M["state_root"](st)
    gl = M["Uint"](block_gas_limit)
    cb = M["Address"](bytes.fromhex(coinbase_addr[2:]))
    gen_hdr = M["Header"](
        parent_hash=M["zero_hash32"], ommers_hash=M["empty_ommers"], coinbase=M["zero_addr"],
        state_root=gen_root, transactions_root=M["EMPTY_TRIE_ROOT"], receipt_root=M["EMPTY_TRIE_ROOT"],
        bloom=M["zero_bloom"], difficulty=M["Uint"](0), number=M["Uint"](0), gas_limit=gl,
        gas_used=M["Uint"](0), timestamp=M["U256"](0), extra_data=M["Bytes"](b"\x00"),
        prev_randao=M["zero_32"], nonce=M["zero_nonce"], base_fee_per_gas=M["Uint"](7),
        withdrawals_root=M["EMPTY_TRIE_ROOT"], blob_gas_used=M["U64"](0), excess_blob_gas=M["U64"](0),
        parent_beacon_block_root=M["zero_hash32"], requests_hash=M["empty_requests_hash"],
        block_access_list_hash=M["empty_bal_hash"], slot_number=M["U64"](0),
        **(gen_hdr_extra or {}),
    )
    gen_block = M["Block"](header=gen_hdr, transactions=(), ommers=(), withdrawals=())
    gen_hash = M["keccak256"](M["rlp"].encode(gen_hdr))
    b1_base_fee = bf.calculate_base_fee_per_gas(gl, gen_hdr.gas_limit, gen_hdr.gas_used, gen_hdr.base_fee_per_gas)

    signed_txs = []
    for n_idx, spec in enumerate(tx_specs):
        to_hex, tx_data, tgl = spec[0], spec[1], spec[2]
        tval = spec[3] if len(spec) > 3 else 0
        stx, _ = sign_legacy_tx(
            M, sender_priv, nonce=n_idx, gas_price=max(10, int(b1_base_fee) + 3),
            gas=tgl, to=M["Address"](bytes.fromhex(to_hex[2:])), value=tval, data=tx_data,
        )
        signed_txs.append(stx)

    bs = M["BlockState"](st)
    benv = M["BlockEnvironment"](
        chain_id=M["U64"](1), state=bs, block_gas_limit=gl, block_hashes=[gen_hash], coinbase=cb,
        number=M["Uint"](1), base_fee_per_gas=b1_base_fee, time=M["U256"](1000),
        prev_randao=M["zero_32"], excess_blob_gas=M["U64"](0), parent_beacon_block_root=M["zero_hash32"],
        block_access_list_builder=bf.BlockAccessListBuilder(), slot_number=M["U64"](1),
    )
    bout = bf.apply_body(block_env=benv, transactions=tuple(signed_txs), withdrawals=())
    post_root = st.compute_state_root(M["extract_block_diff"](bs))
    bal_hash = M["hash_block_access_list"](bout.block_access_list)
    b1_gas_used = max(bout.block_gas_used, bout.block_state_gas_used)
    b1_hdr = M["Header"](
        parent_hash=gen_hash, ommers_hash=M["empty_ommers"], coinbase=cb, state_root=post_root,
        transactions_root=M["trie_root"](bout.transactions_trie), receipt_root=M["trie_root"](bout.receipts_trie),
        bloom=M["logs_bloom"](bout.block_logs), difficulty=M["Uint"](0), number=M["Uint"](1),
        gas_limit=gl, gas_used=b1_gas_used, timestamp=M["U256"](1000), extra_data=M["Bytes"](b"\x00"),
        prev_randao=M["zero_32"], nonce=M["zero_nonce"], base_fee_per_gas=b1_base_fee,
        withdrawals_root=M["trie_root"](bout.withdrawals_trie), blob_gas_used=bout.blob_gas_used,
        excess_blob_gas=M["U64"](0), parent_beacon_block_root=M["zero_hash32"],
        requests_hash=M["compute_requests_hash"](bout.requests), block_access_list_hash=bal_hash,
        slot_number=M["U64"](1), **(b1_hdr_extra_fn(bout) if b1_hdr_extra_fn else {}),
    )
    b1_block = M["Block"](header=b1_hdr, transactions=tuple(signed_txs), ommers=(), withdrawals=())
    b1_hash = M["keccak256"](M["rlp"].encode(b1_hdr))
    return {
        "network": "BenchFork", "sealEngine": "NoProof",
        "genesisBlockHeader": header_to_json(M, gen_hdr, extra_fields=hdr_json_extra),
        "genesisRLP": "0x" + bytes(M["rlp"].encode(gen_block)).hex(),
        "pre": pre_json,
        "postStateHash": "0x" + bytes(post_root).hex(),
        "lastblockhash": "0x" + bytes(b1_hash).hex(),
        "blocks": [{"rlp": "0x" + bytes(M["rlp"].encode(b1_block)).hex(),
                    "blockHeader": header_to_json(M, b1_hdr, extra_fields=hdr_json_extra)}],
    }


def run_diff_fuzz_cli(
    task_name: str,
    worker_init: Callable[[str], None],
    eval_bucket: Callable[[tuple], tuple[str, str, int]],
    *,
    config_path: Path,
    default_workers: int = 4,
    default_cpb: int = 250,
    include_kind: bool = True,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    """Standard CLI entrypoint for Large `verifiers/diff_fuzz.py` corpus generators."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--eels-src", required=True)
    ap.add_argument("--workers", type=int, default=default_workers)
    ap.add_argument("--cases-per-bucket", type=int, default=0)
    a = ap.parse_args(argv)

    cfg = json.loads(config_path.read_text())
    cpb = a.cases_per_bucket or int(cfg.get("cases_per_bucket") or default_cpb)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tasks = [
        (b["bucket"], a.seed, int(b.get("cases") or cpb), str(out_dir), str(b.get("kind") or "statetest"))
        if include_kind else (b["bucket"], a.seed, int(b.get("cases") or cpb), str(out_dir))
        for b in cfg["buckets"]
    ]
    if a.workers <= 1:
        worker_init(a.eels_src)
        results = [eval_bucket(t) for t in tasks]
    else:
        with mp.Pool(processes=min(a.workers, len(tasks)), initializer=worker_init, initargs=(a.eels_src,)) as pool:
            results = pool.map(eval_bucket, tasks)

    manifest = {
        "task": task_name,
        "seed_fingerprint": hashlib.sha256(a.seed.encode()).hexdigest()[:16],
        "cases_per_bucket": cpb,
        "total_cases": sum(n for _, _, n in results),
        "seconds": round(time.time() - t0, 2),
        "buckets": {b: {"file": fname, "cases": n} for b, fname, n in results},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"generated {manifest['total_cases']} cases across {len(results)} buckets in {manifest['seconds']}s -> {out_dir}")
    return manifest
