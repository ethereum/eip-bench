"""Error types distinguishing harness infrastructure failures from candidate failures."""
from __future__ import annotations


class HarnessError(RuntimeError):
    """Docker, a tool, missing hidden data or an inconclusive environment broke a scoring step. The component has no
    result and the attempt is rescored; it never counts as a candidate failure. Raise it where the harness knows it
    failed; the plugin worker turns it (and any other uncaught exception) into the component's `infra_error`."""


class CandidateError(RuntimeError):
    """The candidate's own patch or source tree is invalid (forbidden paths, oversized patch, patch does not apply,
    tampered build config, or compile failure): scores 0, never a harness infra_error."""


def infra_result(name: str, msg: str) -> dict:
    """A component's harness failure, in the shape of its normal result."""
    return {"score": None, "infra_error": True, "error": msg}
