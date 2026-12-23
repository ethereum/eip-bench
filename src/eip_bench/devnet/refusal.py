"""Calls a hidden check expects a client to refuse (the devnet's Engine / Beacon API).

eip-bench scores THAT a client refuses what the spec forbids, never HOW: any error response (any JSON-RPC error code,
any HTTP error status, any message) or a payload status that rejects the payload (INVALID, INVALID_BLOCK_HASH, also
as forkchoiceUpdated's payloadStatus) is the refusal. The specs name no error code or message either: a call they forbid
"fails with an error".
"""
from __future__ import annotations

from .cluster import RPCError

REJECTING = ("INVALID", "INVALID_BLOCK_HASH")


def payload_status(answer) -> str | None:
    """The payload status of a newPayload / forkchoiceUpdated answer (None for any other answer)."""
    if not isinstance(answer, dict):
        return None
    ps = answer.get("payloadStatus")
    return (ps if isinstance(ps, dict) else answer).get("status")


def refusal(call, *args, **kw) -> tuple[str | None, object]:
    """Make the call `call(*args, **kw)` (e.g. `d.engine, method, *params`) that must not succeed: (how, answer). `how`
    is "error <code>" for any error response, or the rejecting payload status; None when the call succeeded (`answer`
    is then its result, else the RPCError or the rejecting answer)."""
    try:
        r = call(*args, **kw)
    except RPCError as e:
        return f"error {e.code}", e
    st = payload_status(r)
    return (st if st in REJECTING else None), r
