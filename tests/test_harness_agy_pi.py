"""The antigravity (`agy`) and pi harnesses: command construction, effort, credentials and read-only mounts, the agent
container's setup, transcript recording (pi's streaming deltas left out), how a run ended (final message, provider
error) and its classification as infra, token usage. Offline: a fake `docker` and fake agent CLIs, no API call. The
error texts are the ones agy 1.5.24 / pi 0.73.1 printed on 2026-12-04 (bad or missing login, blocked egress, LiteLLM)."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import eip_bench.runtime.attempt as at
from eip_bench.reporting.usage import run_usage
from eip_bench.runtime import agent_sandbox as sb
from eip_bench.runtime import effort as ef
from eip_bench.runtime import transcript as tm

EF_KEY = "sk-ef-TEST-SECRET-DO-NOT-LEAK-0123456789"
AGY_TOKEN = '{"refresh_token": "1//TEST-SECRET-DO-NOT-LEAK"}'


@pytest.fixture(autouse=True)
def _no_real_credentials(tmp_path, monkeypatch):
    """Tests never read the user's agy login, EF key, agy binary or pi package."""
    monkeypatch.setenv("EIPBENCH_AGY_TOKEN", str(tmp_path / "no-agy-token"))
    monkeypatch.setenv("EIPBENCH_AGY_BIN", str(tmp_path / "no-agy"))
    monkeypatch.setenv("EIPBENCH_PI_DIR", str(tmp_path / "no-pi"))
    monkeypatch.setenv("EIPBENCH_EF_ENV", str(tmp_path / "no-ef-env"))
    monkeypatch.delenv("EF_API_KEY", raising=False)
    for v in ("EIPBENCH_AGENT_PROXY", "EIPBENCH_AGENT_PROXY_IMAGE", "EIPBENCH_AGENT_PREFIX"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(sb, "SECRETS_DIR", tmp_path / "secrets")         # never the user's ~/.cache
    monkeypatch.setattr(sb, "image_info", lambda img=None: {})           # no Docker needed


@pytest.fixture
def agy(tmp_path, monkeypatch):
    """A (fake) agy binary next to Google's manifest, and a login token."""
    d = tmp_path / "agy" / "1.5.24" / "linux_arm64"
    d.mkdir(parents=True)
    (d / "agy").write_bytes(b"\x7fELF fake agy")
    (d / "manifest.json").write_text(json.dumps({"version": "1.5.24", "sha512": "x"}))
    tok = tmp_path / "home" / sb.AGY_HOME_TOKEN
    tok.parent.mkdir(parents=True)
    tok.write_text(AGY_TOKEN)
    monkeypatch.setenv("EIPBENCH_AGY_BIN", str(d / "agy"))
    monkeypatch.setenv("EIPBENCH_AGY_TOKEN", str(tok))
    return d / "agy", tok


@pytest.fixture
def pi(tmp_path, monkeypatch):
    """A (fake) pi package dir as sandbox/build-pi.sh leaves it, and the EF key in the environment."""
    d = tmp_path / "pi-0.73.1"
    (d / "node_modules" / ".bin").mkdir(parents=True)
    (d / "node_modules" / ".bin" / "pi").write_text("#!/bin/sh\n")
    pkg = d / "node_modules" / "@mariozechner" / "pi-coding-agent"
    pkg.mkdir(parents=True)
    (pkg / "package.json").write_text(json.dumps({"name": "@mariozechner/pi-coding-agent", "version": "0.73.1"}))
    monkeypatch.setenv("EIPBENCH_PI_DIR", str(d))
    monkeypatch.setenv("EF_API_KEY", EF_KEY)
    return d


# --- command construction and effort ---------------------------------------------------------------------------------
def _attempt(tmp_path, harness, model, effort="medium", pair=False):
    run = tmp_path / "runs" / f"t-{harness}-split1-1"
    (run / "geth").mkdir(parents=True, exist_ok=True)
    return at.Attempt("access-list-cap", harness, model, "1", ("el",), run, run / "geth",
                      run / "prysm" if pair else None, run / "fixtures-visible", tmp_path / "hid", {}, "THE PROMPT",
                      600, effort=effort)


def test_agy_command_names_the_effort_variant_and_ends_with_the_prompt(tmp_path):
    a = _attempt(tmp_path, "antigravity", "gemini-4-carbon")
    cmd = at.agent_cmd(a)
    assert cmd == ["agy", "--output-format", "stream-json", "--dangerously-skip-permissions", "--disable-slash-commands",
                   "--add-dir", str(a.run), "--model", "gemini-4-carbon-medium", "-p", "THE PROMPT"]
    assert not any(x.startswith("--print-timeout") for x in cmd)    # the attempt's wall limit ends it (exit 124)
    pair = _attempt(tmp_path, "antigravity", "gemini-4-neon", effort="max", pair=True)
    assert at.agent_cmd(pair)[-4:] == ["--model", "gemini-4-neon-xhigh", "-p", "THE PROMPT"] and "--add-dir" not in at.agent_cmd(pair)
    assert ef.record(pair.effort, pair.level) == {"effort": "xhigh", "effort_requested": "max"}
    dflt = _attempt(tmp_path, "antigravity", "gemini-4-carbon", effort="default")
    assert at.agent_cmd(dflt)[-4:] == ["--model", "gemini-4-carbon", "-p", "THE PROMPT"]


def test_agy_levels_clamp_like_codex():
    assert ef.resolve("antigravity", "gemini-4-carbon", "medium") == "medium"
    assert ef.resolve("antigravity", "gemini-4-carbon", "xhigh") == "high"     # carbon has no xhigh
    assert ef.resolve("antigravity", "gemini-4-neon", "max") == "xhigh"
    assert ef.resolve("antigravity", "gemini-9-unknown", "high") == "high"      # unknown family: as asked
    assert ef.resolve("antigravity", "gemini-4-carbon", "default") is None


def test_pi_provider_served_id_and_key(tmp_path):
    """Qwen4-35B-A3B on OpenRouter again (2026-12-09; on the EF endpoint 2026-12-08, OpenRouter 2026-12-05, a local
    oMLX server before): the benchmark id stays short and lower-case; pi gets the provider that serves it (openrouter)
    and OpenRouter's id; its key is OPENROUTER_API_KEY or the key file, never the EF key, and it is mounted at its own
    path in the container. The EF entry stays for its own id; DeepSeek stays on EF."""
    assert ef.pi_provider("qwen4-35b-a3b") == "openrouter" and ef.pi_api_id("qwen4-35b-a3b") == "qwen/qwen4-35b-a3b"
    assert ef.pi_provider("deepseek-v4.1-flash") == "ef" and ef.pi_api_id("deepseek-v4.1-flash") == "deepseek-v4.1-flash"
    assert ef.pi_provider("qwen/qwen4-35b-a3b") == "openrouter"
    assert ef.pi_provider("Qwen4-35B-A3B-oQ8e-mtp") == "omlx"       # the local oMLX entry stays for local runs
    assert ef.pi_provider("nope") is None
    assert ef.resolve("pi", "qwen4-35b-a3b", "medium") == "medium"    # OpenRouter has medium (PI_INSTEAD: EF only)
    a = _attempt(tmp_path, "pi", "qwen4-35b-a3b")
    assert at.agent_cmd(a) == ["pi", "-p", "--mode", "json", "--no-session", "--offline", "--provider", "openrouter",
                               "--model", "qwen/qwen4-35b-a3b", "--thinking", "medium", "THE PROMPT"]
    no_key = {"EIPBENCH_EF_ENV": str(tmp_path / "none"), sb.OPENROUTER_KEY_FILE_ENV: str(tmp_path / "none")}
    with pytest.raises(sb.SandboxError, match="OpenRouter"):
        sb.auth_env("pi", no_key, model="qwen4-35b-a3b")
    with pytest.raises(sb.SandboxError, match="OpenRouter"):
        sb.auth_env("pi", no_key, model="qwen/qwen4-35b-a3b")
    kf = tmp_path / "or.key"
    kf.write_text("sk-or-test\n")
    assert sb.auth_env("pi", {**no_key, sb.OPENROUTER_KEY_FILE_ENV: str(kf)}, model="qwen/qwen4-35b-a3b") == {
        sb.OPENROUTER_KEY: "sk-or-test"}
    assert sb.auth_env("pi", {**no_key, sb.OPENROUTER_KEY: " sk-or-env "}, model="qwen/qwen4-35b-a3b") == {
        sb.OPENROUTER_KEY: "sk-or-env"}
    assert sb.SECRET_TARGETS[sb.OPENROUTER_KEY] == sb.OPENROUTER_KEY_IN
    with pytest.raises(sb.SandboxError):
        sb.auth_env("pi", no_key, model="deepseek-v4.1-flash")
    with pytest.raises(sb.SandboxError):
        sb.auth_env("pi", no_key)


def test_result_names_the_api_route_of_the_model_never_a_secret(tmp_path, monkeypatch, pi):
    """L1 (#328): Qwen4-35B-A3B rows ran on OpenRouter, the EF endpoint and a local oMLX server under one model id, and
    nothing in a row said which. result.json `provider` records the route agent_cmd gives the CLI: the pi provider of
    sandbox/pi/models.json (base URL, API, compat with OpenRouter's routing, the file's sha256) and the id it serves the
    model as. Never its apiKey."""
    import hashlib
    raw = sb.PI_MODELS.read_bytes()
    provs = json.loads(raw)["providers"]
    q = at.provider_record(_attempt(tmp_path, "pi", "qwen4-35b-a3b"))
    assert q == {"name": "openrouter", "base_url": "https://openrouter.ai/api/v1", "model": "qwen/qwen4-35b-a3b",
                 "api": provs["openrouter"]["api"], "compat": provs["openrouter"]["compat"],
                 "models_json_sha256": hashlib.sha256(raw).hexdigest()}
    assert q["name"] == at.agent_cmd(_attempt(tmp_path, "pi", "qwen4-35b-a3b"))[7]            # what pi was given
    d = at.provider_record(_attempt(tmp_path, "pi", "deepseek-v4.1-flash"))
    assert (d["name"], d["base_url"], d["model"]) == ("ef", "https://inference.ethereum.foundation/v1", "deepseek-v4.1-flash")
    assert "apiKey" not in json.dumps([q, d]) and "/run/eipbench" not in json.dumps([q, d])
    assert at.provider_record(_attempt(tmp_path, "claude", "claude-haiku-5-5")) == {
        "name": "anthropic", "base_url": "https://api.anthropic.com", "model": "claude-haiku-5-5"}
    assert at.provider_record(_attempt(tmp_path, "antigravity", "gemini-4-neon", effort="max")) == {
        "name": "google-antigravity", "base_url": "https://daily-cloudcode-pa.googleapis.com", "model": "gemini-4-neon-xhigh"}
    auth = tmp_path / "codex-auth.json"
    monkeypatch.setattr(sb, "CODEX_AUTH", auth)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    auth.write_text(json.dumps({"auth_mode": "chatgpt", "tokens": {"access_token": "TEST-SECRET"}}))
    codex = at.provider_record(_attempt(tmp_path, "codex", "gpt-6.2-sol"))
    assert codex == {"name": "openai", "base_url": "https://chatgpt.com/backend-api/codex", "model": "gpt-6.2-sol",
                     "login": "chatgpt"}
    auth.write_text(json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": "sk-TEST-SECRET"}))
    assert at.provider_record(_attempt(tmp_path, "codex", None))["base_url"] == "https://api.openai.com/v1"
    assert "SECRET" not in json.dumps(codex)


def test_a_keyless_pi_provider_records_no_credential(pi, tmp_path):
    """L1 (#328): pi on the local oMLX server (no key) recorded auth "codex auth.json (ro)", another harness's login:
    19 Qwen rows read as if a Codex login had served them."""
    c = sb.AgentContainer("t-pi", [tmp_path], harness="pi", model="Qwen4-35B-A3B-oQ8e-mtp")
    assert c.auth == {} and c.info()["auth"] == ["none"]
    assert sb.AgentContainer("t-pi", [tmp_path], harness="pi", model="deepseek-v4.1-flash").info()["auth"] == ["EF_API_KEY"]


def test_openrouter_provider_config_proxy_and_price():
    """The openrouter provider reads the mounted key file, routes to the cheapest fp8/bf16 endpoint (no fp4 or
    unknown quantization mixed into one model's runs), the agent proxy lets openrouter.ai through, and the cost columns
    price Qwen at the model's OpenRouter list price (the price-sorted routing falls back across endpoints; 2026-12-06)."""
    prov = json.loads(sb.PI_MODELS.read_text())["providers"]["openrouter"]
    assert prov["apiKey"] == f"!cat {sb.OPENROUTER_KEY_IN}" and prov["baseUrl"] == "https://openrouter.ai/api/v1"
    # 2026-12-10: Io Net and Featherless are left out (they failed Qwen mid-reply: "Provider finish_reason: error",
    # "GPU performance limit" / "model is busy")
    assert prov["compat"]["openRouterRouting"] == {"sort": "price", "quantizations": ["bf16", "fp8"],
                                                   "ignore": ["io-net", "featherless"]}
    assert "^openrouter\\.ai$" in sb.allowlist("pi")
    from eip_bench.reporting import pricing
    assert pricing.price("qwen4-35b-a3b") == {"input": 0.06, "cache_read": 0.003, "cache_write": 0.06, "output": 0.36}


def test_pi_command_uses_the_ef_provider_and_thinking_level(tmp_path):
    a = _attempt(tmp_path, "pi", "qwen3.8-27b")
    assert at.agent_cmd(a) == ["pi", "-p", "--mode", "json", "--no-session", "--offline", "--provider", "ef",
                               "--model", "qwen3.8-27b", "--thinking", "medium", "THE PROMPT"]
    assert sb.pi_in_container(at.agent_cmd(a))[0] == sb.PI_BIN_IN and sb.pi_in_container(["x"]) == ["x"]


def test_pi_levels_come_from_the_provider_config(tmp_path):
    """DeepSeek V4.1 rejects reasoning_effort "medium" (the EF endpoint: "must be low, high, xhigh, max, or an integer"):
    models.json marks it unsupported. Its medium runs as HIGH (PI_INSTEAD, user 2026-12-04: "run it as high"); other
    missing levels are clamped like codex's (highest supported level not above it)."""
    assert ef.resolve("pi", "deepseek-v4.1-flash", "medium") == "high"
    assert ef.record("medium", ef.resolve("pi", "deepseek-v4.1-flash", "medium")) == {"effort": "high", "effort_requested": "medium"}
    assert ef.resolve("pi", "deepseek-v4.1-flash", "high") == "high"
    assert ef.resolve("pi", "deepseek-v4.1-flash", "max") == "xhigh"            # pi's highest level
    # Qwen4-35B-A3B: on the EF endpoint (2026-12-08) xhigh / high / low / off only (HTTP 400 on "medium"), mapped to high;
    # on OpenRouter again since 2026-12-09, whose entry has "medium": it runs at medium there
    assert ef.resolve("pi", "qwen4-35b-a3b", "medium") == "medium"
    assert ef.record("medium", ef.resolve("pi", "qwen4-35b-a3b", "medium")) == {"effort": "medium"}
    assert ef.resolve("pi", "qwen4-35b-a3b", "low") == "low"
    assert ef.resolve("pi", "qwen3.8-27b", "medium") == "medium"
    cfg = tmp_path / "models.json"
    cfg.write_text(json.dumps({"providers": {"p": {"models": [{"id": "plain"}]}}}))
    assert ef.pi_levels("plain", cfg) == [] and ef.pi_levels("nope", cfg) is None
    assert ef.resolve("pi", "plain", "medium", levels=ef.pi_levels("plain", cfg)) is None   # no reasoning: no --thinking


def test_models_json_reads_the_key_file_the_container_mounts():
    cfg = json.loads(sb.PI_MODELS.read_text())
    prov = cfg["providers"][at.PI_PROVIDER]
    assert prov["apiKey"] == f"!cat {sb.EF_KEY_IN}" and prov["baseUrl"] == "https://inference.ethereum.foundation/v1"
    assert {m["id"] for m in prov["models"]} >= {"deepseek-v4.1-flash", "qwen3.8-27b", "glm-5.3-flash-uncensored", "ergo"}
    assert all(m.get("reasoning") for m in prov["models"])


def test_pi_ef_glm_flash_and_ergo(tmp_path):
    """GLM 5.3 Flash (uncensored) and Ergo on the EF endpoint (2026-12-09): served under their EF ids (no alias), with
    the EF key; reasoning models that take every level the benchmark uses (EF accepted low / medium / high / xhigh for
    both), so medium stays medium; the endpoint's limits (1M-token context, 131k output) as for DeepSeek."""
    for m in ("glm-5.3-flash-uncensored", "ergo"):
        assert ef.pi_provider(m) == "ef" and ef.pi_api_id(m) == m
        assert ef.resolve("pi", m, "medium") == "medium"
        assert ef.pi_model(m)["contextWindow"] == 1048576 and ef.pi_model(m)["maxTokens"] == 131072
        a = _attempt(tmp_path, "pi", m)
        assert at.agent_cmd(a) == ["pi", "-p", "--mode", "json", "--no-session", "--offline", "--provider", "ef",
                                   "--model", m, "--thinking", "medium", "THE PROMPT"]
        f = tmp_path / "ef.env"
        f.write_text(f"EF_API_KEY={EF_KEY}\n")
        assert sb.auth_env("pi", {"EIPBENCH_EF_ENV": str(f)}, model=m) == {sb.EF_KEY: EF_KEY}
    assert r"^inference\.ethereum\.foundation$" in sb.allowlist("pi")
    hosts = sb.allowlist("antigravity")
    assert r"^daily-cloudcode-pa\.googleapis\.com$" in hosts
    assert not any("play" in h or "googleusercontent" in h for h in hosts)    # agy telemetry / avatars: not needed


def test_prepare_rejects_models_the_harness_would_misread(tmp_path, monkeypatch):
    monkeypatch.setattr(at, "task_unsupported", lambda task, clients: "stop here")   # checks run before the workspace
    with pytest.raises(ValueError, match="model family"):
        at.prepare("access-list-cap", tmp_path / "r1", harness="antigravity", model="gemini-4-carbon-high")
    with pytest.raises(ValueError, match="models.json"):
        at.prepare("access-list-cap", tmp_path / "r2", harness="pi", model="deepseek-v9")
    with pytest.raises(ValueError, match="stop here"):                                 # known models pass the checks
        at.prepare("access-list-cap", tmp_path / "r3", harness="pi", model="deepseek-v4.1-flash")


# --- credentials and mounts ----------------------------------------------------------------------------------------------
def test_agy_login_is_a_mounted_file_never_a_variable(agy, tmp_path):
    binary, tok = agy
    assert sb.auth_env("antigravity") == {}
    assert sb.harness_mounts("antigravity") == {str(binary.resolve()): sb.AGY_BIN_IN, str(tok.resolve()): sb.AGY_TOKEN_IN}
    c = sb.AgentContainer("t-agy", [tmp_path], harness="antigravity")
    a = c.run_argv()
    assert f"type=bind,source={binary.resolve()},target=/usr/local/bin/agy,readonly" in a
    assert f"type=bind,source={tok.resolve()},target={sb.AGY_TOKEN_IN},readonly" in a
    assert AGY_TOKEN not in " ".join(a) and not c.secret_files
    assert c.info()["auth"] == ["agy oauth token (ro)"]
    cli = sb.agent_cli("antigravity")
    assert cli["name"] == "agy" and cli["version"] == "1.5.24" and len(cli["sha256"]) == 64
    setup = sb.HARNESS_SETUP["antigravity"]
    assert f"cp {sb.AGY_TOKEN_IN} ~/{sb.AGY_HOME_TOKEN}" in setup and f"chmod 600 ~/{sb.AGY_HOME_TOKEN}" in setup


def test_agy_without_login_or_binary_fails_fast(agy, tmp_path, monkeypatch):
    binary, tok = agy
    tok.write_text("")
    with pytest.raises(sb.SandboxError, match="no Antigravity login"):
        sb.AgentContainer("t", [tmp_path], harness="antigravity")
    tok.write_text(AGY_TOKEN)
    monkeypatch.setenv("EIPBENCH_AGY_BIN", str(tmp_path / "missing" / "agy"))
    with pytest.raises(sb.SandboxError, match="no agy binary"):
        sb.AgentContainer("t", [tmp_path], harness="antigravity")
    monkeypatch.delenv("EIPBENCH_AGY_BIN")
    assert sb.agy_bin() == sb.CONFIG_DIR / "agy" / sb.AGY_VERSION / f"linux_{sb._arch()}" / "agy"   # the default


def test_ef_key_from_env_or_env_file(tmp_path, monkeypatch):
    f = tmp_path / "ef.env"
    for line in (f"EF_API_KEY={EF_KEY}", f"export EF_API_KEY='{EF_KEY}'", f'# x\nOTHER=1\nEF_API_KEY="{EF_KEY}"\n'):
        f.write_text(line + "\n")
        assert sb.ef_api_key({"EIPBENCH_EF_ENV": str(f)}) == EF_KEY
    assert sb.ef_api_key({"EF_API_KEY": " k1 ", "EIPBENCH_EF_ENV": str(f)}) == "k1"    # the variable wins
    assert sb.ef_api_key({"EIPBENCH_EF_ENV": str(tmp_path / "absent")}) is None
    with pytest.raises(sb.SandboxError, match="no EF API key"):
        sb.auth_env("pi", {"EIPBENCH_EF_ENV": str(tmp_path / "absent")})


def test_pi_key_is_a_file_at_its_own_path_never_exported(pi, tmp_path):
    c = sb.AgentContainer("t-pi", [tmp_path], harness="pi")
    a = c.run_argv()
    assert c.auth == {"EF_API_KEY": EF_KEY} and EF_KEY not in " ".join(a)
    src = c.secret_files["EF_API_KEY"]
    assert f"type=bind,source={src},target={sb.EF_KEY_IN},readonly" in a
    assert not any(f"{sb.SECRETS_IN}/EF_API_KEY" in x for x in a)      # EXPORT_SECRETS never sees it
    assert f"type=bind,source={pi.resolve()},target={sb.PI_IN},readonly" in a
    assert f"type=bind,source={sb.PI_MODELS},target={sb.PI_MODELS_IN},readonly" in a
    assert sb.HARNESS_SETUP["pi"] == f"mkdir -p ~/.pi/agent && cp {sb.PI_MODELS_IN} ~/.pi/agent/models.json"
    assert sb.agent_cli("pi") == {"name": "pi", "version": "0.73.1", "path": str(pi)}
    assert sb.pi_version() == "0.73.1"


def test_pi_without_package_fails_fast(tmp_path, monkeypatch):
    monkeypatch.setenv("EF_API_KEY", EF_KEY)
    with pytest.raises(sb.SandboxError, match="build-pi.sh"):
        sb.AgentContainer("t", [tmp_path], harness="pi")


def test_claude_and_codex_containers_are_unchanged(tmp_path, monkeypatch):
    tf = tmp_path / "tok"
    tf.write_text("sk-ant-oat01-x")
    monkeypatch.setattr(sb, "TOKEN_FILE", tf)
    c = sb.AgentContainer("s3-claude-split1-1", [tmp_path], harness="claude")
    assert c.name.startswith("eipbench-agent-s3-claude-split1-1-") and sb.proxy_name() == "eipbench-agent-proxy"
    assert f"type=bind,source={tf.resolve()},target={sb.SECRETS_IN}/CLAUDE_CODE_OAUTH_TOKEN,readonly" in c.run_argv()
    info = c.info()
    assert "agent_cli" not in info and info["auth"] == ["CLAUDE_CODE_OAUTH_TOKEN"]
    assert info["proxy"].startswith("eipbench-agent-proxy-claude-") and info["allowlist"] == [r"^api\.anthropic\.com$"]
    assert sb.harness_mounts("claude") == {} == sb.harness_mounts("codex") and sb.agent_cli("codex") == {}


def test_a_pilot_names_its_own_proxy_and_containers(agy, tmp_path, monkeypatch):
    monkeypatch.setenv("EIPBENCH_AGENT_PROXY", "eipbench-pilot-proxy")
    monkeypatch.setenv("EIPBENCH_AGENT_PROXY_IMAGE", "eipbench/agent-proxy:pilot")
    monkeypatch.setenv("EIPBENCH_AGENT_PREFIX", "eipbench-pilot-")
    calls = []

    def docker(*a, **kw):
        calls.append(a)
        return subprocess.CompletedProcess(a, 1 if a[0] == "inspect" else 0, "", "")
    monkeypatch.setattr(sb, "_docker", docker)
    monkeypatch.setattr(sb.time, "sleep", lambda s: None)
    c = sb.AgentContainer("t-agy", [tmp_path], harness="antigravity")
    assert c.name.startswith("eipbench-pilot-t-agy-") and c.info()["proxy"].startswith("eipbench-pilot-proxy-antigravity-")
    with pytest.raises(sb.SandboxError):           # the fake proxy never reports running
        sb.ensure_proxy(c.proxy)
    run = next(a for a in calls if a[0] == "run")
    assert run[run.index("--name") + 1] == c.proxy.name and run[-1] == "eipbench/agent-proxy:pilot"


# --- the container run (fake docker, fake agent CLIs) --------------------------------------------------------------------
FAKE_DOCKER = textwrap.dedent(r'''
    #!PYTHON
    import json, os, sys
    from pathlib import Path
    st = Path("#STATE"); st.mkdir(exist_ok=True)
    a = sys.argv[1:]
    with open(st / "calls.jsonl", "a") as f:
        f.write(json.dumps(a) + "\n")
    if a[0] == "version": print("29.0"); sys.exit(0)
    if a[:2] == ["image", "inspect"]:
        print(json.dumps([{"Id": "sha256:fakeimage", "RepoDigests": [], "Config": {"Labels": {}}}])); sys.exit(0)
    if a[0] == "network":
        if a[1] == "inspect": print("[{}]")
        sys.exit(0)
    if a[0] == "inspect":
        name = a[-1]
        if name.startswith("eipbench-agent-proxy"): print("true"); sys.exit(0)
        if (st / name).exists(): print('{"Running": true, "OOMKilled": false}' if "json" in a[2] else "true"); sys.exit(0)
        sys.exit(1)
    if a[0] == "run":
        (st / a[a.index("--name") + 1]).write_text("up"); print("cid"); sys.exit(0)
    if a[0] == "rm":
        (st / a[-1]).unlink(missing_ok=True); sys.exit(0)
    if a[0] == "ps": sys.exit(0)
    if a[0] == "exec":
        if "-w" not in a:          # the harness's setup inside the container: recorded, never run on this host
            sys.exit(int(os.environ.get("FAKE_SETUP_RC", "0")))
        i = 1; cwd = None
        while a[i].startswith("-"):
            if a[i] == "-w": cwd = a[i + 1]; i += 2
            else: i += 1
        os.chdir(cwd); os.execvp(a[i + 1], a[i + 1:])
    sys.exit(0)
''').replace("#!PYTHON", f"#!{sys.executable}").lstrip()

PI_EVENTS = [
    {"type": "session", "version": 3, "id": "s"},
    {"type": "agent_start"},
    {"type": "message_start", "message": {"role": "assistant", "content": []}},
    *({"type": "message_update", "message": {"role": "assistant", "content": [{"type": "text", "text": "x" * i}]},
       "assistantMessageEvent": {"type": "text_delta", "delta": "x"}} for i in range(1, 50)),
    {"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}],
                                        "usage": {"input": 10, "output": 5, "cacheRead": 100, "cacheWrite": 0}}},
    {"type": "tool_execution_start", "toolCallId": "t", "toolName": "bash", "args": {}},
    {"type": "tool_execution_update", "toolCallId": "t", "toolName": "bash", "args": {}, "partialResult": "o" * 1000},
    {"type": "tool_execution_end", "toolCallId": "t", "toolName": "bash", "result": "ok", "isError": False},
    {"type": "agent_end", "messages": [{"role": "assistant", "content": [{"type": "text", "text": "All done.\nCOMPLETE"}],
                                        "stopReason": "stop"}]},
]


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    b = tmp_path / "bin"
    b.mkdir()
    (b / "docker").write_text(FAKE_DOCKER.replace("#STATE", str(tmp_path / "docker")))
    (b / "docker").chmod(0o755)
    fake_pi = b / "fake-pi"
    fake_pi.write_text(f"#!{sys.executable}\nimport json, sys\n"
                       f"for e in {PI_EVENTS!r}:\n    print(json.dumps(e, separators=(',', ':')), flush=True)\n")
    fake_pi.chmod(0o755)
    (b / "agy").write_text(f"#!{sys.executable}\nimport json\n"
                           "print(json.dumps({'event': 'init', 'init': {}}, separators=(',', ':')))\n"
                           "print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'response': 'ok\\nCOMPLETE'}},"
                           " separators=(',', ':')))\n")
    (b / "agy").chmod(0o755)
    monkeypatch.setenv("PATH", f"{b}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(sb, "DOCKER", str(b / "docker"))
    monkeypatch.setattr(sb, "PI_BIN_IN", str(fake_pi))
    run = tmp_path / "runs" / "t-pi-split1-1"
    (run / "geth").mkdir(parents=True)
    return tmp_path, run


def _docker_calls(tmp_path):
    return [json.loads(x) for x in (tmp_path / "docker" / "calls.jsonl").read_text().splitlines()]


def test_pi_transcript_keeps_whole_messages_not_the_streaming_deltas(fake_docker, pi):
    tmp_path, run = fake_docker
    cmd = ["pi", "-p", "--mode", "json", "--no-session", "--offline", "--provider", "ef", "--model", "qwen3.8-27b", "P"]
    rc, extra = sb.run_in_container("pi", cmd, run / "geth", [run], run / "transcript.jsonl", 60, run.name)
    assert rc == 0 and "infra" not in extra
    kinds = [json.loads(x)["type"] for x in (run / "transcript.jsonl").read_text().splitlines()]
    assert kinds == ["session", "agent_start", "message_start", "message_end", "tool_execution_start",
                     "tool_execution_end", "agent_end"]
    calls = _docker_calls(tmp_path)
    setup = [c for c in calls if c[0] == "exec" and "-w" not in c]
    assert setup and setup[0][-1] == sb.HARNESS_SETUP["pi"]
    assert extra["agent_sandbox"]["auth"] == ["EF_API_KEY"] and extra["agent_sandbox"]["agent_cli"]["version"] == "0.73.1"
    assert extra["agent_sandbox"]["transcript_dropped"]["lines"] == 50                 # 49 message + 1 tool updates
    for f in run.rglob("*"):
        if f.is_file():
            assert EF_KEY not in f.read_text(errors="ignore"), f
    assert not list(sb.SECRETS_DIR.glob(f"{extra['agent_sandbox']['container']}.*"))   # the key file went with it


def test_agy_transcript_is_recorded_as_is(fake_docker, agy):
    tmp_path, run = fake_docker
    rc, extra = sb.run_in_container("antigravity", ["agy", "-p", "P"], run / "geth", [run], run / "transcript.jsonl",
                                    60, run.name)
    assert rc == 0 and [json.loads(x)["event"] for x in (run / "transcript.jsonl").read_text().splitlines()] == ["init", "result"]
    assert any(c[0] == "exec" and c[-1] == sb.HARNESS_SETUP["antigravity"] for c in _docker_calls(tmp_path))
    assert tm.agent_end("antigravity", run / "transcript.jsonl") == {"text": "ok\nCOMPLETE", "error": None}


def test_a_failed_setup_is_a_sandbox_error(fake_docker, agy, monkeypatch):
    tmp_path, run = fake_docker
    monkeypatch.setenv("FAKE_SETUP_RC", "1")
    with pytest.raises(sb.SandboxError, match="setup"):
        sb.run_in_container("antigravity", ["agy", "-p", "P"], run / "geth", [run], run / "transcript.jsonl", 60, run.name)
    assert any(c[:2] == ["rm", "-f"] for c in _docker_calls(tmp_path))     # nothing left behind


def test_filtered_run_times_out_like_subprocess_run(tmp_path):
    out = tmp_path / "t.jsonl"
    with open(out, "wb") as f, pytest.raises(subprocess.TimeoutExpired):
        sb._run_filtered([sys.executable, "-c", "import time; print('{\"type\":\"x\"}', flush=True); time.sleep(60)"],
                         f, 1, (b"nothing",))
    assert out.read_text() == '{"type":"x"}\n'


# --- how the run ended -------------------------------------------------------------------------------------------------
def _w(p: Path, events) -> Path:
    p.write_text("".join(json.dumps(e, separators=(",", ":")) + "\n" for e in events))
    return p


def test_agent_end_reads_the_final_message_or_the_failure(tmp_path):
    p = tmp_path / "transcript.jsonl"
    _w(p, PI_EVENTS)
    assert tm.agent_end("pi", p) == {"text": "All done.\nCOMPLETE", "error": None}
    _w(p, [{"type": "agent_end", "messages": [{"role": "user", "content": []}, {"role": "assistant", "content": [],
            "stopReason": "error", "errorMessage": "401 Authentication Error, Invalid API key provided."}]}])
    assert tm.agent_end("pi", p) == {"text": "", "error": "401 Authentication Error, Invalid API key provided."}
    _w(p, PI_EVENTS[:5])                                                   # killed: no agent_end
    assert tm.agent_end("pi", p) is None
    p.write_text("Authentication required. Please visit the URL to log in:\n" + json.dumps(
        {"event": "result", "result": {"status": "ERROR", "response": "", "error": "authentication failed or timed out",
                                       "finished_reason": "error"}}) + "\n")
    assert tm.agent_end("antigravity", p) == {"text": "", "error": "authentication failed or timed out"}
    assert tm.agent_end("claude", p) is None and tm.agent_end("codex", p) is None


def test_final_line_has_claude_code_shape_and_never_follows_a_symlink(tmp_path):
    p = tmp_path / "transcript.jsonl"
    p.write_text('{"event":"init"}')                                       # no trailing newline
    assert tm.append_final(p, "antigravity", 'Done "x".\nCOMPLETE')
    last = p.read_text().splitlines()[-1]
    assert json.loads(last) == {"type": "result", "subtype": "eipbench_final", "harness": "antigravity",
                                "result": 'Done "x".\nCOMPLETE'}
    assert last.startswith('{"type":"result","subtype":"eipbench_final"') and '"result":"Done \\"x\\".\\nCOMPLETE"' in last
    victim = tmp_path / "victim"
    victim.write_text("keep")
    (tmp_path / "link.jsonl").symlink_to(victim)
    assert not tm.append_final(tmp_path / "link.jsonl", "pi", "x") and victim.read_text() == "keep"


@pytest.fixture
def attempt_env(tmp_path, monkeypatch):
    """An attempt whose agent run is a canned transcript (eip_bench.runtime.attempt.finish end to end)."""
    w = tmp_path / "work"
    monkeypatch.setattr(at, "WORK", w)
    monkeypatch.setenv("EIPBENCH_AGENT_SANDBOX", "docker")
    monkeypatch.setattr(at.agent_sandbox, "assert_gone", lambda run_name: None)
    canned = {}

    def run_in_container(harness, cmd, cwd, mounts, transcript, timeout, run_name, model=None, **kw):
        _w(Path(transcript), canned["events"])
        return canned.get("rc", 0), {"agent_sandbox": {"mode": "docker"}}
    monkeypatch.setattr(at.agent_sandbox, "run_in_container", run_in_container)

    def make(harness, model, events, rc=0):
        canned.update(events=events, rc=rc)
        run = w / "runs" / f"t-{harness}-{len(list((w / 'runs').glob('*'))) if (w / 'runs').exists() else 0}"
        (run / "geth").mkdir(parents=True)
        subprocess.run("git init -q && git -c user.email=a@b -c user.name=x commit -q --allow-empty -m base",
                       shell=True, cwd=run / "geth", check=True)
        hid = w / "private" / "hidden" / run.name
        hid.mkdir(parents=True)
        return at.Attempt("access-list-cap", harness, model, "1", ("el",), run, run / "geth", None,
                          run / "fixtures-visible", hid, {}, "P", 600)
    return make


def test_a_pi_run_that_ended_on_a_provider_error_is_infra_although_pi_exits_0(attempt_env):
    a = attempt_env("pi", "deepseek-v4.1-flash", [
        {"type": "auto_retry_start", "attempt": 1, "maxAttempts": 3, "delayMs": 2000, "errorMessage": "Connection error."},
        {"type": "auto_retry_end", "success": False, "attempt": 3, "finalError": "Connection error."},
        {"type": "agent_end", "messages": [{"role": "assistant", "content": [], "stopReason": "error",
                                            "errorMessage": "Connection error."}]}])
    res = at.finish(a)
    assert res["exit"] == 0 and res["agent_error"] == "Connection error." and res["effort"] == "high"
    assert at.agent_infra_failure(a.run) == "Connection error."


@pytest.mark.parametrize("err", [
    "401 Authentication Error, Invalid API key provided.",                                   # pi, a bad EF key
    "429 litellm.RateLimitError: RateLimitError: OpenAIException - Rate limit reached",     # LiteLLM rate limit
    "503 litellm.ServiceUnavailableError: upstream unavailable",
    "400 Budget has been exceeded! Current cost: 10.0, Max budget: 10.0",
    "Connection error.",                                                                     # pi, egress blocked
    "Request timed out.",
])
def test_pi_provider_errors_are_infra(tmp_path, err):
    (tmp_path / "result.json").write_text(json.dumps({"harness": "pi", "exit": 0, "agent_error": err}))
    assert at.agent_infra_failure(tmp_path)


@pytest.mark.parametrize("harness,err", [
    ("pi", "400 litellm.BadRequestError: This model's maximum context length is 196608 tokens"),
    ("pi", "Provider finish_reason: content_filter"),
    ("antigravity", "agy status ERROR"),
])
def test_other_agent_errors_stay_model_outcomes(tmp_path, harness, err):
    (tmp_path / "result.json").write_text(json.dumps({"harness": harness, "exit": 0, "agent_error": err}))
    assert at.agent_infra_failure(tmp_path) is None
    (tmp_path / "result.json").write_text(json.dumps({"harness": harness, "exit": 124, "timed_out": True,
                                                       "agent_error": "Connection error."}))
    assert at.agent_infra_failure(tmp_path) is None                        # a timeout is never retried


@pytest.mark.parametrize("err", [
    "authentication failed or timed out",                                                    # no / invalid login
    'Eligibility check failed: Post "https://daily-cloudcode-pa.googleapis.com/v1internal:loadCodeAssist": Filtered',
    "You have exhausted your quota on this model.",
    "Authentication expired. Please log back in.",
    "Our servers are experiencing high traffic right now, please try again in a minute.",
    "RESOURCE_EXHAUSTED: Resource has been exhausted (e.g. check quota).",
    'invalid model selection (--model "gemini-4-carbon-xhigh" --effort ""): model gemini-4-carbon-xhigh is not recognized',
])
def test_agy_account_and_api_failures_are_infra(attempt_env, err):
    a = attempt_env("antigravity", "gemini-4-carbon", [
        {"event": "result", "result": {"conversation_id": "", "status": "ERROR", "response": "", "error": err,
                                       "finished_reason": "error"}}], rc=1)
    res = at.finish(a)
    assert res["exit"] == 1 and res["agent_error"] == err and at.agent_infra_failure(a.run)
    assert "eipbench_final" not in (a.run / "transcript.jsonl").read_text()   # no final message: no line


def test_a_finished_agy_run_gets_its_final_message_line(attempt_env):
    a = attempt_env("antigravity", "gemini-4-carbon", [
        {"event": "init"}, {"event": "result", "result": {"status": "SUCCESS", "response": "Implemented.\n\nCOMPLETE\n"}}])
    res = at.finish(a)
    assert "agent_error" not in res and at.agent_infra_failure(a.run) is None
    assert res["effort"] == "medium" and res["harness"] == "antigravity"
    last = json.loads((a.run / "transcript.jsonl").read_text().splitlines()[-1])
    assert last == {"type": "result", "subtype": "eipbench_final", "harness": "antigravity", "result": "Implemented.\n\nCOMPLETE\n"}


def test_claude_and_codex_classification_is_unchanged(tmp_path):
    """The new patterns apply to antigravity / pi only: a codex run ending on pi's / agy's wording stays a model outcome."""
    (tmp_path / "result.json").write_text(json.dumps({"harness": "codex", "exit": 1}))
    (tmp_path / "transcript.jsonl").write_text(json.dumps({"type": "turn.failed", "error": {"message": "Connection error."}}) + "\n")
    assert at.agent_infra_failure(tmp_path) is None
    (tmp_path / "result.json").write_text(json.dumps({"harness": "pi", "exit": 1}))
    assert at.agent_infra_failure(tmp_path) == "Connection error."


# --- an empty reply with no token counted: the model API answered nothing (2026-12-10) -------------------------------------
def _reply(content=(), *, stop="stop", err=None, tokens=(0, 0)):
    """An assistant message as pi 0.73.1 records it (openai-completions: content [], usage 0 and stopReason "stop" until
    the provider's stream says otherwise)."""
    usage = {"input": tokens[0], "output": tokens[1], "cacheRead": 0, "cacheWrite": 0, "totalTokens": sum(tokens),
             "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}}
    m = {"role": "assistant", "content": list(content), "api": "openai-completions", "provider": "openrouter",
         "model": "qwen/qwen4-35b-a3b", "usage": usage, "stopReason": stop, "timestamp": 1796921346450}
    return {**m, "errorMessage": err} if err else m


def _pi_run(*replies):
    """A pi run's events: each reply's message_end and turn_end, then agent_end with all the messages."""
    ev = [{"type": "agent_start"}]
    for r in replies:
        ev += [{"type": "message_end", "message": r}, {"type": "turn_end", "message": r, "toolResults": []}]
    user = {"role": "user", "content": [{"type": "text", "text": "P"}]}
    return ev + [{"type": "agent_end", "messages": [user, *replies]}]


WORKED = _reply([{"type": "thinking", "thinking": "Read the spec."},
                 {"type": "toolCall", "id": "t1", "name": "bash", "arguments": {"command": "cat spec.md"}}],
                stop="toolUse", tokens=(9137, 203))
FINISHED = _reply([{"type": "text", "text": "Done.\nCOMPLETE"}], tokens=(9500, 40))
OUT_OF_CREDIT = ("402 This request would exceed your available credits given your current in-flight requests. Retry "
                 "after in-flight requests settle, or add credits.")
NO_KEY = 'Failed to resolve API key for provider "ef" from shell command: cat /run/eipbench/ef-api-key'


PROVIDER_ERROR = "Provider finish_reason: error"


def test_a_pi_run_whose_openrouter_provider_failed_mid_reply_is_infra(attempt_env):
    """2026-12-10 19:0x: 12 of 13 Qwen attempts ended on "Provider finish_reason: error" (every one served by the
    provider Io Net) after a partial reply that carries content and tokens: the provider's failure, not the model's."""
    partial = _reply([{"type": "text", "text": "Now edit the"}], stop="error", tokens=(41000, 120), err=PROVIDER_ERROR)
    a = attempt_env("pi", "qwen4-35b-a3b", _pi_run(WORKED, partial))
    at.finish(a)
    assert at.agent_infra_failure(a.run) == PROVIDER_ERROR


def test_a_pi_run_whose_openrouter_account_ran_out_of_credit_is_infra(attempt_env):
    """2026-12-10 ~17:30: the OpenRouter account's credits ran out; Qwen's next request got HTTP 402 and pi ended on an
    empty reply (0 tokens, the 402 as its error) with exit 0: 138 attempts were scored as the model's work."""
    a = attempt_env("pi", "qwen4-35b-a3b", _pi_run(WORKED, _reply(stop="error", err=OUT_OF_CREDIT)))
    res = at.finish(a)
    assert res["exit"] == 0 and res["agent_error"] == OUT_OF_CREDIT
    assert at.agent_infra_failure(a.run) == "402 "


@pytest.mark.parametrize("last,why", [
    (_reply(), "no error recorded"),                         # the stream ended without a choice: no error at all
    (_reply(stop="error", err=NO_KEY), NO_KEY),              # the provider key file unreadable: 23 rows scored so
    (_reply([{"type": "text", "text": " "}], stop="error", err="Invalid request"), "Invalid request"),
], ids=["no-error", "key-unreadable", "blank-text"])
def test_a_pi_run_that_ended_on_an_empty_reply_with_no_token_is_infra(attempt_env, last, why):
    """A reply the model gave counts tokens (its input at least): no content and 0 tokens is the model API answering
    nothing, whatever pi recorded for it."""
    a = attempt_env("pi", "qwen4-35b-a3b", _pi_run(WORKED, last))
    res = at.finish(a)
    assert res["exit"] == 0 and "eipbench_final" not in (a.run / "transcript.jsonl").read_text()
    assert at.agent_infra_failure(a.run) == f"empty reply with 0 tokens: {why}"


@pytest.mark.parametrize("replies", [
    (_reply(stop="error", err="500 litellm.InternalServerError: OpenAIException - Connection error."), WORKED, FINISHED),
    (WORKED, _reply(stop="error", err="400 litellm.ContextWindowExceededError: litellm.BadRequestError: "
                                      "ContextWindowExceededError: OpenAIException - This model's maximum context "
                                      "length is 131072 tokens.")),
    (WORKED, _reply(stop="error", err='400 Provider returned error\n{"error":{"message":"This model\'s maximum '
                                      'context length is 131072 tokens. However, your prompt contains 140211 input '
                                      'tokens."}}')),
    (WORKED, _reply(stop="error", err="Provider finish_reason: content_filter")),
    (WORKED, _reply(tokens=(9800, 1))),
    (_reply([{"type": "text", "text": "Done.\nCOMPLETE"}]),),
], ids=["pi-retried-then-finished", "context-window-litellm", "context-window-openrouter", "content-filter",
        "empty-reply-with-tokens", "reply-without-usage"])
def test_pi_endings_that_stay_model_outcomes(attempt_env, replies):
    """Not the API answering nothing: a 0-token reply pi retried itself mid-run (the model then finished); a request
    that outgrew the context window or that the content filter stopped (model outcomes, as before); an empty reply the
    model gave (tokens counted); a reply with content from a provider that reports no usage."""
    a = attempt_env("pi", "qwen4-35b-a3b", _pi_run(*replies))
    at.finish(a)
    assert at.agent_infra_failure(a.run) is None


def test_an_empty_reply_never_makes_a_timeout_infra(tmp_path):
    _w(tmp_path / "transcript.jsonl", _pi_run(WORKED, _reply(stop="error", err="Invalid request")))
    (tmp_path / "result.json").write_text(json.dumps({"harness": "pi", "exit": 124, "timed_out": True,
                                                       "agent_error": "Invalid request"}))
    assert at.agent_infra_failure(tmp_path) is None
    (tmp_path / "result.json").write_text(json.dumps({"harness": "codex", "exit": 0}))   # pi's rule only
    assert at.agent_infra_failure(tmp_path) is None


# --- token usage -----------------------------------------------------------------------------------------------------------
def test_agy_usage_counts_each_model_step_once(tmp_path):
    u = {"input_tokens": 9137, "output_tokens": 203, "thinking_tokens": 163, "cache_read_tokens": 0, "total_tokens": 9340}
    step = {"conversation_id": "c", "step_index": 1, "state": "DONE", "step_type": "agent_response", "usage": u}
    _w(tmp_path / "transcript.jsonl", [
        {"event": "init"}, {"event": "step_update", "step_update": step}, {"event": "step_update", "step_update": step},
        {"event": "step_update", "step_update": {**step, "step_index": 3, "usage": {**u, "input_tokens": 2272,
                                                                                   "cache_read_tokens": 7088, "output_tokens": 47}}},
        {"event": "result", "result": {"status": "SUCCESS", "usage": {"input_tokens": 1}}}])   # the sum: not counted again
    assert run_usage(tmp_path) == {"input": 11409, "cache_read": 7088, "cache_write": 0, "output": 250, "requests": 2,
                                   "total": 18747, "cost_usd": None, "cost_by_kind": None}


def test_pi_usage_counts_assistant_messages_not_their_repeats(tmp_path):
    _w(tmp_path / "transcript.jsonl", [
        *PI_EVENTS,
        {"type": "message_end", "message": {"role": "assistant", "content": [], "stopReason": "error",
                                            "usage": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}},
        {"type": "turn_end", "message": next(e for e in PI_EVENTS if e["type"] == "message_end")["message"],
         "toolResults": []}])
    assert run_usage(tmp_path) == {"input": 10, "cache_read": 100, "cache_write": 0, "output": 5, "requests": 1,
                                   "total": 115, "cost_usd": None, "cost_by_kind": None}


def test_claude_token_pool_spreads_attempts_over_the_subs(tmp_path):
    """Several setup tokens per host (2026-12-05): each attempt takes the least recently used pool token that may run
    its model; a token whose <id>.no lists the model is skipped; an empty pool falls back to the host token."""
    import time as _t
    pool = tmp_path / "claude-tokens"
    pool.mkdir()
    for name in ("aaaa1111", "bbbb2222", "cccc3333"):
        (pool / f"{name}.token").write_text(f"sk-ant-oat01-{name}")
    (pool / "cccc3333.no").write_text("claude-fable-5-2\n")
    got = []
    for _ in range(3):
        t = sb.pick_claude_token("claude-opus-5-5", pool)
        got.append(t.stem)
        _t.sleep(0.01)
    assert sorted(got) == ["aaaa1111", "bbbb2222", "cccc3333"]           # three attempts, three different subs
    fable = {sb.pick_claude_token("claude-fable-5-2", pool).stem for _ in range(4)}
    assert "cccc3333" not in fable                                        # that token cannot run Fable
    assert sb.pick_claude_token("x", tmp_path / "none") is None           # no pool: the host token is used
