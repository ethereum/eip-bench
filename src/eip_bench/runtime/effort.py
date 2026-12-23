"""The agent's reasoning effort (every harness). Default: medium; "default" passes nothing (the model's own default).

Claude Code: `claude --effort <level>`; models without effort support (EFFORTLESS_CLAUDE) get no flag (claude-haiku-4-5
silently ignores it and records no effort). Codex: `-c model_reasoning_effort="<level>"`; a model whose
`supported_reasoning_levels` ($CODEX_HOME/models_cache.json) lacks the level gets its highest supported level not above
it (else its lowest). Antigravity (`agy`): the model id carries the level (`--model gemini-4-carbon-medium` for model
gemini-4-carbon at medium; "default" passes the bare family id), clamped the same way to the family's levels
(AGY_LEVELS; a family missing there gets the level as asked). Pi: `--thinking <level>`, clamped the same way to the
levels sandbox/pi/models.json leaves supported for the model (pi's levels up to xhigh, minus those its
`thinkingLevelMap` sets to null); a model without `reasoning` there gets no flag. result.json records the level passed
as `effort` ("default": none passed) and, when that differs from what was asked, `effort_requested`.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

LEVELS = ("low", "medium", "high", "xhigh", "max")   # ascending; codex's "ultra" (auto task delegation) is not offered
DEFAULT = "medium"
NONE = "default"
CHOICES = (*LEVELS, NONE)
EFFORTLESS_CLAUDE = ("claude-haiku-4-5",)            # id prefixes (dated ids included): no --effort

# Antigravity model families and their levels, as `agy models` lists them (agy 1.5.24, 2026-12-04): the model id is
# `<family>-<level>`.
AGY_LEVELS = {
    "gemini-4-carbon": ("low", "medium", "high"),
    "gemini-4-neon": ("low", "medium", "high", "xhigh"),
    "gemini-4-hydrogen": ("low", "medium", "high", "xhigh"),
}
PI_MODELS = Path(__file__).resolve().parents[3] / "sandbox" / "pi" / "models.json"   # the pi provider (agent_sandbox)
PI_LEVELS = ("minimal", "low", "medium", "high", "xhigh")                           # pi's --thinking levels (+ off)
# A requested level the model lacks, mapped UP instead of clamped down (user, 2026-12-04, DeepSeek V4.1 run at
# low as its "medium": "run it as high"): the attempt records effort high, effort_requested medium. Qwen4-35B-A3B on
# the EF endpoint (2026-12-08) has the same gap (it takes xhigh / high / low / off: HTTP 400 on "medium"), mapped alike
# (only for a provider entry lacking the level: OpenRouter's Qwen entry has "medium", so it runs at medium there)
PI_INSTEAD = {"deepseek-v4.1-flash": {"medium": "high"}, "deepseek-v4.1-flash-v1214": {"medium": "high"},
              "qwen4-35b-a3b": {"medium": "high"}}
# benchmark model id -> the id its pi provider serves it as: labels, reports and result.json keep the short lower-case
# id (attempt.check_model refuses any other, a provider's own id included). Qwen4-35B-A3B ran first on studio2's oMLX
# server (2026-12-04, "Qwen4-35B-A3B-oQ8e-mtp", the omlx provider, kept for local runs, which need a benchmark id of
# their own here), then on OpenRouter (2026-12-05, "qwen/qwen4-35b-a3b", the openrouter provider), then on the EF
# endpoint (2026-12-08, under the benchmark id itself, its ef entry kept), and since 2026-12-09 (user: "switch qwen4 to
# open router") on OpenRouter again: EF queued each request 30-38 s and generated ~10 tok/s, OpenRouter ~150 tok/s. Each
# attempt records the provider it ran on (result.json `provider`, attempt.provider_record)
# DeepSeek-V4.1-Flash-1214 (2026-12-16): the EF endpoint serves it under its existing id deepseek-v4.1-flash; the
# benchmark id keeps its rows apart from the earlier DeepSeek-V4.1-Flash-1017 attempts made under that id
PI_ALIASES = {"qwen4-35b-a3b": "qwen/qwen4-35b-a3b", "deepseek-v4.1-flash-v1214": "deepseek-v4.1-flash"}


def check(effort: str | None) -> str:
    effort = DEFAULT if effort is None else str(effort)
    if effort not in CHOICES:
        raise ValueError(f"effort {effort!r}: expected one of {CHOICES}")
    return effort


def codex_levels(model: str | None) -> list[str] | None:
    """The model's supported reasoning levels from Codex's models cache (None: model or cache unknown)."""
    if not model:
        return None
    p = Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser() / "models_cache.json"
    try:
        models = json.loads(p.read_text()).get("models") or []
    except (OSError, ValueError, AttributeError):
        return None
    for m in models:
        if model in (m.get("slug"), m.get("id")):
            return [x.get("effort") if isinstance(x, dict) else x for x in m.get("supported_reasoning_levels") or []]
    return None


def pi_api_id(model: str | None) -> str | None:
    """The id the pi provider serves `model` as (PI_ALIASES; else the id itself)."""
    return PI_ALIASES.get(model or "", model)


def _pi_find(model: str | None, path: Path | None = None) -> tuple[str, dict] | None:
    try:
        providers = json.loads((path or PI_MODELS).read_text()).get("providers") or {}
    except (OSError, ValueError, AttributeError):
        return None
    mid = pi_api_id(model)
    for name, p in providers.items():
        for m in p.get("models") or []:
            if mid and m.get("id") == mid:
                return name, m
    return None


def pi_model(model: str | None, path: Path | None = None) -> dict | None:
    """The model's entry of the pi provider config (sandbox/pi/models.json); None when it has none."""
    f = _pi_find(model, path)
    return f[1] if f else None


def pi_provider(model: str | None, path: Path | None = None) -> str | None:
    """The sandbox/pi/models.json provider that serves `model` (ef: the EF LiteLLM endpoint, omlx: a local oMLX server)."""
    f = _pi_find(model, path)
    return f[0] if f else None


def pi_provider_settings(name: str, path: Path | None = None) -> dict:
    """What result.json records of pi provider `name` (sandbox/pi/models.json): its `base_url`, `api` and `compat`
    (OpenRouter's routing among them), never its apiKey, and `models_json_sha256`, the sha256 of the whole file (every
    setting of every model). {} when the file or the provider is missing."""
    p = path or PI_MODELS
    try:
        raw = p.read_bytes()
        prov = (json.loads(raw).get("providers") or {}).get(name)
    except (OSError, ValueError, AttributeError):
        return {}
    if not isinstance(prov, dict):
        return {}
    return {"base_url": prov.get("baseUrl"), "api": prov.get("api"),
            **({"compat": prov["compat"]} if prov.get("compat") else {}),
            "models_json_sha256": hashlib.sha256(raw).hexdigest()}


def pi_levels(model: str | None, path: Path | None = None) -> list[str] | None:
    """The benchmark levels pi can pass for `model` ([]: not a reasoning model; None: unknown model)."""
    m = pi_model(model, path)
    if m is None:
        return None
    if not m.get("reasoning"):
        return []
    off = {k for k, v in (m.get("thinkingLevelMap") or {}).items() if v is None}
    return [x for x in PI_LEVELS if x in LEVELS and x not in off]


def _clamp(effort: str, levels: list[str] | tuple[str, ...] | None) -> str:
    """`effort` when `levels` has it (or is unknown), else the highest of `levels` not above it (else the lowest)."""
    if not levels or effort in levels:
        return effort
    known = [x for x in LEVELS if x in levels]
    if not known:
        return effort
    below = [x for x in known if LEVELS.index(x) <= LEVELS.index(effort)]
    return (below or known)[-1 if below else 0]


def resolve(harness: str, model: str | None, effort: str | None, levels: list[str] | None = None) -> str | None:
    """The level to pass to the harness (None: pass nothing). `levels`: the model's supported levels (looked up
    when not given; unknown = pass the level as asked)."""
    effort = check(effort)
    if effort == NONE:
        return None
    if harness == "claude":
        return None if model and model.startswith(EFFORTLESS_CLAUDE) else effort
    if harness == "antigravity":
        return _clamp(effort, AGY_LEVELS.get(model or "") if levels is None else levels)
    if harness == "pi":
        levels = pi_levels(model) if levels is None else levels
        if levels is not None and not levels:   # no reasoning: pi takes no --thinking
            return None
        if levels is not None and effort not in levels and effort in PI_INSTEAD.get(model or "", {}):
            return PI_INSTEAD[model][effort]
        return _clamp(effort, levels)
    return _clamp(effort, codex_levels(model) if levels is None else levels)


def record(requested: str | None, passed: str | None) -> dict:
    """result.json fields: `effort` (the level passed, "default" when none) and `effort_requested` when it differs."""
    requested, got = check(requested), passed or NONE
    return {"effort": got, **({"effort_requested": requested} if requested != got else {})}


def codex_args(level: str | None) -> list[str]:
    return ["-c", f'model_reasoning_effort="{level}"'] if level else []


def agy_model(model: str, level: str | None) -> str:
    """The agy model id: `<family>-<level>` (the bare family id when no level is passed)."""
    return f"{model}-{level}" if level else model
