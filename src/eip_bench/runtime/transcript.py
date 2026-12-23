"""How a headless agent run ended, read from its transcript (run/transcript.jsonl), for the harnesses whose CLI does not
end it with the final message in the shape the rest of the pipeline reads.

Claude Code's stream-json ends with `{"type":"result",...,"result":"<final message>"}` and codex's with an
`agent_message` item; downstream readers (the last-line COMPLETE / INCOMPLETE rule) take the last `"result":"..."` /
`"text":"..."` string of the transcript. The other CLIs:
  * Antigravity (`agy -p --output-format stream-json`): a final `{"event":"result","result":{"status":"SUCCESS"|"ERROR",
    "response": <final message>, "error": <why it failed>, "finished_reason", "usage", ...}}` event (stderr lines are
    in the transcript too);
  * Pi (`pi --mode json`): a final `{"type":"agent_end","messages":[...]}` event; the last assistant message holds the
    final text, or `stopReason: "error"` with `errorMessage` when the provider failed after pi's own retries (pi then
    still exits 0).
`agent_end` reads that event; `append_final` adds the final message as one harness-written line in Claude Code's shape,
`{"type":"result","subtype":"eipbench_final","harness":...,"result":"<final message>"}`, so every transcript ends the
same way. Nothing is added for claude / codex. `empty_reply` tells whether pi's last reply is empty with no token
counted for it (the model API answered nothing). `final_error` is the error the CLI itself ended on (the error fields of
the event the run ended on, past Claude Code's bookkeeping events, and the CLI's own stderr lines), never the tool output
earlier in the transcript.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

FINAL_SUBTYPE = "eipbench_final"
_LAST_EVENT = {"antigravity": ("event", "result"), "pi": ("type", "agent_end")}   # the key and value of the final event


def _last(path: Path, key: str, value: str) -> dict | None:
    """The last JSON line of the transcript with `key` == `value` (None: none)."""
    last, mark = None, f'"{value}"'.encode()
    try:
        with open(path, "rb") as f:
            for line in f:
                if line.lstrip().startswith(b"{") and mark in line:
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(d, dict) and d.get(key) == value:
                        last = d
    except OSError:
        return None
    return last


def agent_end(harness: str, path: Path) -> dict | None:
    """{"text": final message, "error": why the CLI stopped on a failure or None} of an antigravity / pi run that ended
    by itself; None for other harnesses and for a run that left no final event (killed: a timeout or an infra cut)."""
    if harness not in _LAST_EVENT:
        return None
    ev = _last(Path(path), *_LAST_EVENT[harness])
    if ev is None:
        return None
    if harness == "antigravity":
        r = ev.get("result") if isinstance(ev.get("result"), dict) else {}
        status = r.get("status")
        err = r.get("error") or (f"agy status {status}" if status and status != "SUCCESS" else None)
        return {"text": str(r.get("response") or ""), "error": str(err) if err else None}
    msgs = [m for m in ev.get("messages") or [] if isinstance(m, dict) and m.get("role") == "assistant"]
    if not msgs:
        return {"text": "", "error": None}
    m = msgs[-1]
    text = "\n".join(b.get("text") or "" for b in m.get("content") or []
                     if isinstance(b, dict) and b.get("type") == "text").strip()
    err = None
    if m.get("stopReason") in ("error", "aborted"):
        err = m.get("errorMessage") or f"pi stopReason {m.get('stopReason')}"
    return {"text": text, "error": str(err) if err else None}


def empty_reply(path: Path) -> bool:
    """A pi run whose last reply (the last assistant message of its final agent_end) holds no text, thinking or tool
    call, with no token counted for it (`totalTokens` 0): the model API answered nothing, whether pi recorded an error
    for it or not. A reply the model gave always counts tokens, its input at least. pi's own retries of a failed request
    leave such replies mid-run too, so only the last one counts. False when the run left no agent_end (killed)."""
    ev = _last(Path(path), *_LAST_EVENT["pi"])
    msgs = [m for m in (ev or {}).get("messages") or [] if isinstance(m, dict) and m.get("role") == "assistant"]
    if not msgs or not isinstance(msgs[-1].get("usage"), dict) or msgs[-1]["usage"].get("totalTokens") != 0:
        return False
    return all(isinstance(b, dict) and b.get("type") in ("text", "thinking")
               and not str(b.get("text") or b.get("thinking") or "").strip() for b in msgs[-1].get("content") or [])


def _error_fields(ev: dict) -> list[str]:
    """The error texts of one CLI event: a top-level `error` (a string, or an object as JSON), an `error` event's
    `message`, the `result` of Claude Code's failed result event (`is_error`, or an `error_*` subtype), and Claude Code's
    API error of a result or of the assistant message the CLI writes for it (`is_api_error_message`): that message's
    text (e.g. "You've hit your org's monthly spend limit"), the error kind (`api_error`, e.g. usage_limit_reached) and
    the HTTP status (`api_error_status`, as "HTTP 429")."""
    out = []
    err = ev.get("error")
    if err:
        out.append(err if isinstance(err, str) else json.dumps(err, ensure_ascii=False))
    kind = ev.get("type")
    if kind == "error" and ev.get("message"):
        out.append(str(ev["message"]))
    if kind == "result" and (ev.get("is_error") or str(ev.get("subtype") or "").startswith("error")):
        out.append(str(ev.get("result") or ev.get("subtype")))
    if kind == "assistant" and ev.get("is_api_error_message") and isinstance(ev.get("message"), dict):
        out += [str(b["text"]) for b in ev["message"].get("content") or []
                if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
    if kind in ("result", "assistant"):
        if ev.get("api_error"):
            out.append(str(ev["api_error"]))
        if ev.get("api_error_status"):
            out.append(f"HTTP {ev['api_error_status']}")
    return out


# Claude Code's events that never end a run, which final_error steps over to reach the event the run ended on: the CLI's
# own bookkeeping (every `system` event: init, task and hook progress, background-task changes, API retries; the
# `rate_limit_event` quota updates, `tool_progress` heartbeats, `command_lifecycle`) and the results of queued turns that
# never ran (no turn, no error, no text: the notifications of background tasks, drained after the run had stopped).
# 2026-12-14: a Claude run ended at 642 s on "You've hit your org's monthly spend limit", then wrote five such results
# (8.5 KB); the check read only the transcript's last 6,000 characters and scored the attempt as the model's work.
BOOKKEEPING_TYPES = frozenset({"system", "rate_limit_event", "tool_progress", "command_lifecycle"})
RAW_LINES_WINDOW = 200   # the CLI's own stderr lines are read from the transcript's last 200 lines


def _bookkeeping(ev: dict) -> bool:
    """An event that does not end a run (BOOKKEEPING_TYPES), or the harness's final-message line (append_final)."""
    if ev.get("subtype") == FINAL_SUBTYPE or ev.get("type") in BOOKKEEPING_TYPES:
        return True
    return (ev.get("type") == "result" and ev.get("num_turns") == 0 and not ev.get("is_error")
            and not ev.get("api_error") and not str(ev.get("result") or "").strip())


def _lines_from_end(path: Path, block: int = 1 << 16):
    """The transcript's lines, the last one first (read backwards in blocks: as far back as the caller goes)."""
    with open(path, "rb") as f:
        pos, head, last = f.seek(0, os.SEEK_END), b"", True
        if not pos:
            return
        while pos > 0:
            step = min(block, pos)
            pos -= step
            f.seek(pos)
            parts = (f.read(step) + head).split(b"\n")
            head = parts[0]   # its start may be in the block before
            for line in reversed(parts[1:]):
                if not (last and not line):   # not the empty "line" after the final newline
                    yield line.decode(errors="replace").rstrip("\r")
                last = False
        yield head.decode(errors="replace").rstrip("\r")


def final_error(path: Path, n: int = 20) -> str:
    """The error the agent CLI itself ended on (attempt.agent_infra_failure: an API or account failure, or the model's
    outcome): the error fields (_error_fields) of the event the run ended on, the transcript's last JSON event that is
    not bookkeeping (_bookkeeping: Claude Code's system and quota events, the results of turns that never ran, the
    harness's final-message line), however far back it is: Claude Code's failed `result`, its API-error assistant
    message, codex's `turn.failed` / `error` events, a top-level `error`. Then the last `n` non-JSON lines of the
    transcript's last RAW_LINES_WINDOW lines (the CLI's and docker's own stderr: the agent's tool output is inside JSON
    events). Never the rest of the transcript: tool output there (a file the agent read, a command's log) can name a
    rate limit or an HTTP 429 of its own."""
    ended: list[str] | None = None
    raw: list[str] = []   # last first
    try:
        for i, line in enumerate(_lines_from_end(Path(path))):
            if ended is not None and i >= RAW_LINES_WINDOW:
                break
            if not line.lstrip().startswith("{"):
                if i < RAW_LINES_WINDOW and line.strip():
                    raw.append(line)
                continue
            if ended is not None:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if isinstance(ev, dict) and not _bookkeeping(ev):
                ended = _error_fields(ev)
    except OSError:
        return ""
    return "\n".join((ended or []) + raw[:n][::-1])


def append_final(path: Path, harness: str, text: str) -> bool:
    """Append the final-message line (module doc). Never follows a symlink (the run dir is the agent's mount); False
    when nothing was written."""
    line = json.dumps({"type": "result", "subtype": FINAL_SUBTYPE, "harness": harness, "result": text},
                      separators=(",", ":")).encode() + b"\n"
    try:
        fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW)
    except OSError:
        return False
    with os.fdopen(fd, "r+b") as f:
        size = f.seek(0, os.SEEK_END)
        if size:
            f.seek(size - 1)
            if f.read(1) != b"\n":
                line = b"\n" + line
        f.write(line)
    return True
