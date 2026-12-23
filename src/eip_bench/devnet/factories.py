"""Declarative scenario factories shared across medium CL and Cross `verifiers/pair.py` modules.

Analogous to `eip_bench.fullnode.cases.opcode_cases`, these factories eliminate verbatim repetition
of recurring devnet scenario families (system-contract fork installation, pre-fork plain transfers,
BLS-to-execution credential setup, SYNC-phase `engine_newPayload` proxy-corruption checks, and
FINAL-phase `engine_getPayload` response rewrites) while preserving each task's exact scenario name,
phase, description, and module attribution (`fn.__module__`).
"""
from __future__ import annotations

import sys
from typing import Any, Callable

from . import cl_requests as R
from .chain import first_fork_block, ok_receipt, payload_canonical, proxy_rewrite_once, wait_until_ok
from .scenarios import FINAL, POST, PRE, SYNC, Ctx, Fail, addr, expect, next_nonce, scenario
from .validator_requests import _creds, _pubkey
from .withdrawals import post_bls_changes


def _caller_module() -> str:
    return sys._getframe(2).f_globals.get("__name__", __name__)


def register_credentials_setup(
    name: str,
    owner_map: dict[int, int],
    *,
    extra_addresses: dict[int, str] | None = None,
    compounding: tuple[int, ...] = (),
    wait_compounding: float | None = None,
    after: Callable[[Ctx], str | None] | None = None,
    description: str,
    cl_config: dict | None = None,
    engine_proxy: bool = False,
    timeout: float = 40,
):
    """Register a `PRE` scenario moving validators `{v_idx: account_idx}` (plus optional
    `extra_addresses={v_idx: hex_addr}`) to 0x01 execution credentials, optionally submitting
    EIP-7251 self-consolidations for `compounding`, and running an optional `after(ctx)` hook."""
    mod = _caller_module()

    def _fn(ctx: Ctx) -> str:
        d = ctx.d
        mapping = {i: addr(a) for i, a in owner_map.items()}
        if extra_addresses:
            mapping.update(extra_addresses)
        post_bls_changes(ctx, mapping)
        expect(
            wait_until_ok(
                d,
                lambda: all(_creds(d, i) == R.exec_creds(a) for i, a in mapping.items()),
                timeout,
            ),
            f"changes not included within {timeout:.0f} s",
        )
        if compounding:
            nonces: dict[int, int] = {}
            hs = []
            for i in compounding:
                a = owner_map[i]
                nonces[a] = nonces.get(a, next_nonce(d, a) - 1) + 1
                pk = _pubkey(d, i)
                hs.append(R.submit_consolidation_request(d, a, pk, pk, nonce=nonces[a]))
            for h in hs:
                ok_receipt(d, h, 40)
            if wait_compounding is not None:
                want = {i: R.exec_creds(addr(owner_map[i]), "0x02") for i in compounding}
                expect(
                    wait_until_ok(d, lambda: all(_creds(d, i) == w for i, w in want.items()), wait_compounding),
                    f"validators {list(compounding)} did not become compounding: {[_creds(d, i)[:4] for i in compounding]}",
                )
        if after is not None:
            out = after(ctx)
            if out is not None:
                return out
        suffix = f"; compounding requested for {list(compounding)}" if compounding else ""
        return f"{len(mapping)} validators have execution credentials" + suffix

    _fn.__module__ = mod
    return scenario(name, phase=PRE, description=description, cl_config=cl_config, engine_proxy=engine_proxy)(_fn)


def register_pre_fork_transfer(
    name: str,
    address: str,
    send_fn: Callable[[Any], str],
    *,
    state_key: str,
    pre_value: int | Callable[[dict], int],
    description: str,
    label: str = "contract",
    zero_slot: str | None = "0x1",
    check_no_logs: bool = False,
    after: Callable[[Ctx, dict], None] | None = None,
    cl_config: dict | None = None,
    engine_proxy: bool = False,
):
    """Register a `PRE` scenario verifying no code exists at `address` before BenchFork and a
    request-shaped call is treated as a plain transfer leaving storage/logs untouched."""
    mod = _caller_module()

    def _fn(ctx: Ctx) -> str:
        d, s = ctx.d, ctx.sched
        expect(d.el_rpc("eth_getCode", address, "latest") == "0x", f"the {label} address has code before the fork")
        r = ok_receipt(d, send_fn(d), 40)
        blk = d.el_rpc("eth_getBlockByNumber", r["blockNumber"], False)
        expect(int(blk["timestamp"], 16) < s.benchfork_time, "the call landed at/after the fork, scenario too late")
        if zero_slot is not None:
            expect(
                int(d.el_rpc("eth_getStorageAt", address, zero_slot, "latest"), 16) == 0,
                "something was queued before the fork",
            )
        if check_no_logs:
            expect(not r.get("logs"), f"pre-fork call emitted logs: {r.get('logs')}")
        ctx.state[state_key] = pre_value(r) if callable(pre_value) else pre_value
        if after is not None:
            after(ctx, r)
        return f"call in block {int(r['blockNumber'], 16)} (before the fork) was a plain transfer"

    _fn.__module__ = mod
    return scenario(name, phase=PRE, description=description, cl_config=cl_config, engine_proxy=engine_proxy)(_fn)


def register_contract_installed(
    name: str,
    address: str,
    *,
    code: str | None = None,
    code_prefix: str | None = None,
    pre_value_key: str | None = None,
    zero_slots: tuple[str, ...] = (),
    label: str = "contract",
    description: str,
    cl_config: dict | None = None,
    engine_proxy: bool = False,
    extra_check: Callable[[Ctx, dict], None] | None = None,
):
    """Register a `POST` scenario verifying system contract installation at `first_fork_block(ctx)`:
    empty code at `n - 1`, exact `code` or `code_prefix` at `n`, `nonce == 1`, optional pre-fork
    balance retention (`pre_value_key`), and optional zero initial storage slots."""
    mod = _caller_module()

    def _fn(ctx: Ctx) -> str:
        d = ctx.d
        fork_block = first_fork_block(ctx)
        n = fork_block["number"]
        expect(d.el_rpc("eth_getCode", address, hex(n - 1)) == "0x", f"{label} address has code in block {n - 1}")
        got = d.el_rpc("eth_getCode", address, hex(n)).lower()
        if code is not None:
            expect(got == code.lower(), f"unexpected {label} code at the fork block {n}: {got[:60]}")
        if code_prefix is not None:
            expect(got.startswith(code_prefix.lower()), f"unexpected {label} code at the fork block {n}: {got[:60]}")
        nonce = int(d.el_rpc("eth_getTransactionCount", address, hex(n)), 16)
        expect(nonce == 1, f"{label} nonce is {nonce}, expected 1 at the fork block {n}")
        bal_note = ""
        if pre_value_key is not None:
            bal = int(d.el_rpc("eth_getBalance", address, hex(n)), 16)
            want_bal = ctx.state.get(pre_value_key, 0)
            expect(bal >= want_bal, f"balance {bal} lost the value {want_bal} sent before the fork")
            bal_note = f"; balance {bal}"
        for sl in zero_slots:
            val = d.el_rpc("eth_getStorageAt", address, sl, hex(n))
            expect(int(val, 16) == 0, f"{label} storage slot {sl} is {val}, expected zero at fork block {n}")
        if extra_check is not None:
            extra_check(ctx, fork_block)
        return f"installed in block {n} (slot {fork_block['slot']})" + bal_note

    _fn.__module__ = mod
    return scenario(name, phase=POST, description=description, cl_config=cl_config, engine_proxy=engine_proxy)(_fn)


def register_proxy_reject_new_payload(
    name: str,
    *,
    value: Any | Callable[[Ctx], Any],
    label: str,
    description: str,
    method: str = "engine_newPayloadV6",
    index: int = 4,
    skip: int = 1,
    timeout: float = 40,
    accept_statuses: tuple[str, ...] = ("INVALID", "INVALID_BLOCK_HASH"),
    require_prior_calls: bool = False,
    check_not_imported: bool = False,
    validator_gas_limit: int | None = None,
    requires: tuple = (),
):
    """Register a `SYNC` (`engine_proxy=True`) scenario mutating parameter `index` of one `method`
    call via the engine proxy (always clearing proxy rules in `finally`) and asserting the EL rejects
    the payload with one of `accept_statuses` (or JSON-RPC error when `INVALID` is not returned)."""
    mod = _caller_module()

    def _fn(ctx: Ctx) -> str:
        d = ctx.d
        expect(not ctx.halted, "chain halted")
        prior = d.proxy_calls(method)
        if require_prior_calls:
            expect(any(len(c.get("params") or ()) > index for c in prior), f"no {method} recorded")
        mut_val = value(ctx) if callable(value) else value
        rule = [{"id": f"wrong-{len(prior)}", "method": method, "index": index, "value": mut_val, "skip": skip, "times": 1}]
        hit = proxy_rewrite_once(ctx, rules=rule, method=method, flag_key="mutated", timeout=timeout)
        expect(hit is not None, f"no {method} went through the proxy in {timeout:.0f} s")
        resp = hit.get("response") or {}
        res = resp.get("result") or {}
        st = res.get("status")
        refused = st in accept_statuses or resp.get("error") is not None
        expect(refused, f"EL answered {resp} to a payload with a wrong {label}")
        h = hit["params"][0]["blockHash"]
        if check_not_imported:
            expect(d.el_rpc("eth_getBlockByHash", h, False) is None,
                   f"EL imported the payload sent with a wrong {label}")
        detail = f"{st}: {res.get('validationError')}" if st is not None else f"error {resp.get('error')}"
        return f"payload {h[:12]}... answered {detail}"

    _fn.__module__ = mod
    return scenario(
        name,
        phase=SYNC,
        engine_proxy=True,
        description=description,
        validator_gas_limit=validator_gas_limit,
        requires=requires,
    )(_fn)


def register_get_payload_rewrite(
    name: str,
    *,
    response_path: str,
    value: Any,
    label: str,
    expect_canonical: bool,
    check_after: Callable[[Ctx], Any],
    description: str,
    method: str = "engine_getPayloadV7",
    timeout: float = 45,
    exempt: bool = True,
):
    """Register a `FINAL` (`engine_proxy=True`) scenario rewriting one `engine_getPayloadV7` response
    field via `proxy_rewrite_once` (guaranteed `try/finally` cleanup), verifying whether the rewritten
    payload lands on the canonical chain, confirming liveness `T + 4`, and re-checking invariants."""
    mod = _caller_module()

    def _fn(ctx: Ctx) -> str:
        d = ctx.d
        expect(not ctx.halted, "chain halted")
        rule = [{"id": f"gp-{label}", "method": method, "index": 0, "times": 1,
                 "response_path": response_path, "value": value}]
        hit = proxy_rewrite_once(ctx, rules=rule, method=method, flag_key="response_mutated", timeout=timeout)
        if hit is None:
            raise Fail(f"{label}: no {method} call was rewritten within {timeout:.0f} s")
        pl = ((hit.get("response") or {}).get("result") or {}).get("executionPayload") or {}
        h = (pl.get("blockHash") or "").lower()
        t = ctx.sched.slot_of(int(pl["timestamp"], 16))
        if exempt:
            ctx.exempt_slots.add(t)
        d.wait_slot(t + 4)
        canon = payload_canonical(d, h)
        if expect_canonical:
            expect(canon, f"{label}: rewritten payload {h[:14]}.. (slot {t}) never became canonical")
        else:
            expect(not canon, f"{label}: rewritten payload {h[:14]}.. (slot {t}) became canonical")
        head = d.el_head()
        expect(head >= int(pl["blockNumber"], 16), f"{label}: chain stalled after slot {t} (EL head {head})")
        check_after(ctx)
        return f"slot {t} payload {h[:12]}.. ({'canonical' if canon else 'rejected'}); chain continued to block {head}"

    _fn.__module__ = mod
    return scenario(name, phase=FINAL, engine_proxy=True, description=description)(_fn)
