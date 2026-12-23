"""pytest plugin loaded into `consume` (``-p generic_failure``, mounted read-only; vendor/ stays untouched).

eip-bench scores THAT a client refuses what a fixture expects to fail, never HOW: no Hive test expects an exact exception,
error message or JSON-RPC error code. `consume rlp` judges only the head the client's import ends on (a block whose
import fails is rejected, whatever the client prints), so it needs nothing. In `consume engine` / `enginex`
(simulator_logic/test_via_engine.py, the same file on every task's EEST branch):

- runner.run_consume passes EEST's own switch, ``--disable-strict-exception-matching=<the Hive client under test>``: a
  rejection whose validationError maps to another exception, or to none ("Undefined exception message"), is logged by
  verify_block_rejection instead of failing the test. A guard below turns strict matching off for any test the switch
  did not reach (a client name it did not match), so the outcome never depends on how Hive names the client.
- the two checks that switch leaves strict: a payload with an `errorCode` (e.g. -32602) must be answered with exactly
  that JSON-RPC error, and a payload expected INVALID must be answered INVALID with a validationError. EngineRPC.new_payload
  is wrapped so that the client's refusal of a payload the fixture expects to fail reaches the unchanged test in the form
  it accepts: the JSON-RPC error with the fixture's own code when the fixture names one, otherwise INVALID with the
  client's own text as the validation error. A refusal is any JSON-RPC error (any code, any message) or the status
  INVALID / INVALID_BLOCK_HASH, with or without a validationError.

Nothing else changes: a payload the fixture expects VALID still fails on an error or on any status but VALID, and a
payload expected to fail still fails when the client answers VALID, SYNCING or ACCEPTED, crashes or times out. The
engine responses are read for the members EEST knows, an extra member ignored (`ignore_unknown_members`: reth's
`inclusionListSatisfied`).
"""
from __future__ import annotations

import pytest

REJECTING = ("INVALID", "INVALID_BLOCK_HASH")   # payload statuses that refuse the payload

# The payloads of the running test that must fail: (first newPayload parameter, the fixture's errorCode or None). The
# engine test sends `*payload.params`, so a call is matched to its payload by the identity of that object, never by block
# hash: one block can be sent twice with different expectations (e.g. with wrong and right versioned hashes).
_MUST_FAIL: list[tuple[object, int | None]] = []


def expectations(fixture) -> list[tuple[object, int | None]]:
    """(first newPayload parameter, errorCode or None) of every payload of `fixture` that is expected to fail."""
    out = []
    for p in getattr(fixture, "payloads", None) or ():
        try:
            if p.valid():
                continue
            code = p.error_code
            out.append((p.params[0], None if code is None else int(code)))
        except (AttributeError, IndexError, TypeError, ValueError):
            continue
    return out


def expected_failure(params) -> tuple[bool, int | None]:
    """(the payload must fail, its errorCode or None) of the newPayload call with these parameters."""
    first = params[0] if params else None
    for obj, code in _MUST_FAIL:
        if obj is first:
            return True, code
    return False, None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    args = getattr(item, "funcargs", None)
    if isinstance(args, dict):
        if args.get("strict_exception_matching"):
            args["strict_exception_matching"] = False
        _MUST_FAIL[:] = expectations(args.get("fixture"))
    try:
        yield
    finally:
        _MUST_FAIL.clear()


def refusing_new_payload(orig, *, JSONRPCError, PayloadStatus, INVALID, Undefined):
    """EngineRPC.new_payload that hands a refusal of a must-fail payload to the test as the refusal the fixture names
    (EEST's JSONRPCError / PayloadStatus / PayloadStatusEnum.INVALID / UndefinedException are passed in)."""
    def new_payload(self, *params, version):
        must_fail, code = expected_failure(params)
        if not must_fail:
            return orig(self, *params, version=version)
        try:
            r = orig(self, *params, version=version)
        except JSONRPCError as e:
            if code is None:
                return PayloadStatus.model_construct(status=INVALID, latest_valid_hash=None,
                                                     validation_error=Undefined(f"JSON-RPC error {e.code}: {e.message}"))
            if e.code == code:
                raise
            raise JSONRPCError(code, f"eip-bench: any error refuses the payload (the client answered {e})") from e
        st = getattr(r.status, "value", r.status)
        if st not in REJECTING:
            return r                      # VALID / SYNCING / ACCEPTED: the test fails it, as before
        if code is not None:
            raise JSONRPCError(code, f"eip-bench: the client refused the payload with {st} "
                                     f"(validationError: {r.validation_error})")
        if st == "INVALID" and r.validation_error is not None:
            return r
        return r.model_copy(update={"status": INVALID,
                                    "validation_error": r.validation_error or Undefined(f"{st} without a validationError")})
    new_payload._eipbench_generic_failure = True
    return new_payload


def ignore_unknown_members(*models) -> None:
    """Read Engine API responses for the members EEST's models declare and ignore any other (pydantic extra="ignore";
    EEST's CamelModel forbids them). reth's base answers engine_newPayloadV6 with PayloadStatusV2 and
    engine_forkchoiceUpdatedV5 with ForkchoiceUpdatedResponseV2, which add `inclusionListSatisfied` (its FOCIL
    prototype): EEST raised "extra_forbidden" on every such answer, so every BenchFork payload of those engine versions
    failed for every reth candidate, VALID or not (2026-11-30: 9 cross tasks' Hive at 0.02-0.08 on reth, ~1.0 on geth).
    A missing or malformed member still fails; geth and Nethermind send no other member, so they read the same."""
    for m in models:                                  # PayloadStatus before the responses that nest it
        if m.model_config.get("extra") != "ignore":
            m.model_config["extra"] = "ignore"
            m.model_rebuild(force=True)


def install() -> None:
    """Wrap EngineRPC.new_payload (once) and let the engine responses carry members EEST does not know. An EEST without
    these names raises: consume then fails to start, an infra error (no score, rescore), never a run graded on exact
    errors."""
    from execution_testing.exceptions import UndefinedException
    from execution_testing.rpc import EngineRPC
    from execution_testing.rpc.rpc_types import ForkchoiceUpdateResponse, JSONRPCError, PayloadStatus, PayloadStatusEnum
    ignore_unknown_members(PayloadStatus, ForkchoiceUpdateResponse)
    if getattr(EngineRPC.new_payload, "_eipbench_generic_failure", False):
        return
    EngineRPC.new_payload = refusing_new_payload(
        EngineRPC.new_payload, JSONRPCError=JSONRPCError, PayloadStatus=PayloadStatus, INVALID=PayloadStatusEnum.INVALID,
        Undefined=lambda text: UndefinedException(text, mapper_name="eip-bench generic failure"))


def pytest_configure(config):
    """In consume and in each of its xdist workers (importing this module elsewhere changes nothing)."""
    install()
