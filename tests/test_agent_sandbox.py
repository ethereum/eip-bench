"""Agent sandbox (src/eip_bench/runtime/agent_sandbox.py): command construction, credentials, headless `claude -p`
driven through `docker exec` (a fake `docker` + fake `claude`, no API call, no tmux), and, when Docker and the
agent image are available, isolation checks in a live container (marked `docker`)."""
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

import pytest

from eip_bench.runtime import agent_sandbox as sb

TOKEN = "sk-ant-oat01-TEST-SECRET-DO-NOT-LEAK-0123456789"


@pytest.fixture(autouse=True)
def _no_real_token(tmp_path, monkeypatch):
    """Tests never read the user's token file or ambient credentials."""
    monkeypatch.setattr(sb, "TOKEN_FILE", tmp_path / "no-token")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def token(tmp_path, monkeypatch):
    f = tmp_path / "cfg" / "claude-oauth-token"
    f.parent.mkdir()
    f.write_text(TOKEN + "\n")
    monkeypatch.setattr(sb, "TOKEN_FILE", f)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return f


# --- credentials ---------------------------------------------------------------------------------------------------
def test_token_file_gives_oauth_env(token):
    assert sb.auth_env("claude") == {"CLAUDE_CODE_OAUTH_TOKEN": TOKEN}


def test_api_key_is_the_alternative(tmp_path):
    env = {"ANTHROPIC_API_KEY": "sk-ant-api-x"}
    assert sb.auth_env("claude", env) == {"ANTHROPIC_API_KEY": "sk-ant-api-x"}


def test_no_credentials_fails_fast_with_a_clear_message(tmp_path, monkeypatch):
    with pytest.raises(sb.SandboxError, match="claude setup-token"):
        sb.auth_env("claude", {})
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(sb.SandboxError):     # nothing is created, never a silent fallback to the host
        sb.AgentContainer("r", [tmp_path], harness="claude")


def test_mode_switch(monkeypatch):
    monkeypatch.delenv("EIPBENCH_AGENT_SANDBOX", raising=False)
    assert sb.mode() == "docker"                         # default
    monkeypatch.setenv("EIPBENCH_AGENT_SANDBOX", "host")
    assert sb.mode() == "host"
    monkeypatch.setenv("EIPBENCH_AGENT_SANDBOX", "vm")
    with pytest.raises(SystemExit):
        sb.mode()


# --- command construction ------------------------------------------------------------------------------------------
def test_run_argv_mounts_limits_network_and_no_secret(token, tmp_path, monkeypatch):
    run = tmp_path / "runs" / "s3-claude-split1-1"
    run.mkdir(parents=True)
    c = sb.AgentContainer(run.name, [run], limits=sb.Limits("3", "6g"))
    a = c.run_argv()
    assert c.name.startswith("eipbench-agent-s3-claude-split1-1-")
    mounts = [a[i + 1] for i, x in enumerate(a) if x == "--mount"]
    assert [m for m in mounts if "secrets" not in m] == [f"type=bind,source={run.resolve()},target={run.resolve()}"]  # same path, only this
    assert a[a.index("--network") + 1] == c.net and c.net != "bridge"
    assert a[a.index("--cpus") + 1] == "3" and a[a.index("--memory") + 1] == "6g" == a[a.index("--memory-swap") + 1]
    assert int(a[a.index("--pids-limit") + 1]) > 0
    assert a[a.index("--ulimit") + 1] == "core=0"            # no core dumps into the mounted workspace
    assert a[a.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    assert "ALL" == a[a.index("--cap-drop") + 1] and "no-new-privileges" in a and "--init" in a and "--rm" in a
    envs = [a[i + 1] for i, x in enumerate(a) if x == "-e"]
    assert "HTTPS_PROXY=http://agent-proxy:8888" in envs and not any("TOKEN" in e for e in envs)   # never via -e
    assert "CARGO_BUILD_JOBS=3" in envs                       # cargo at the container's CPUs, not the image's pin
    lim = sb.Limits("3", "6g", env={"cpus": "3", "memory": "6g"})
    rec = sb.AgentContainer(run.name, [run], limits=lim).info()   # result.json: the limits that applied, and whose
    assert {k: rec[k] for k in ("cpus", "memory", "pids", "limits_repo", "limits_env")} == lim.record() == {
        "cpus": "3", "memory": "6g", "pids": 4096, "limits_repo": {"cpus": "8", "memory": "56g"},
        "limits_env": {"cpus": "3", "memory": "6g"}}
    assert f"type=bind,source={token.resolve()},target={sb.SECRETS_IN}/CLAUDE_CODE_OAUTH_TOKEN,readonly" in a
    assert TOKEN not in " ".join(a)
    assert a[-3:] == [c.image, "sleep", str(3600 + sb.GRACE_S)]   # self-destructs if the harness dies
    x = c.exec_argv(["claude", "-p"], run / "geth")
    assert x[1:5] == ["exec", "-i", "-w", str(run / "geth")] and x[-7:] == [c.name, "/bin/sh", "-c", sb.EXPORT_SECRETS, "sh", "claude", "-p"]


def test_slow_docker_at_start_is_a_sandbox_error_not_an_agent_timeout(token, tmp_path, monkeypatch):
    """lemur under load: `docker run` of the agent image took > 120 s, the TimeoutExpired escaped start() and the
    attempt recorded a 2-minute "timed out" agent (exit 124) that was scored as the model's. Now: retried, then
    SandboxError (a harness failure, never scored), with the start calls on the longer START_TIMEOUT_S."""
    run = tmp_path / "runs" / "x-claude-split1-1"
    run.mkdir(parents=True)
    calls = []

    def docker(*a, timeout=120, **kw):
        calls.append((a[0], timeout))
        if a[0] == "run":
            raise subprocess.TimeoutExpired(["docker", *a], timeout)
        return subprocess.CompletedProcess(a, 0, "", "")
    monkeypatch.setattr(sb, "_docker", docker)
    monkeypatch.setattr(sb, "cleanup_stale", lambda *a, **k: [])
    monkeypatch.setattr(sb, "ensure_proxy", lambda p: None)
    monkeypatch.setattr(sb.time, "sleep", lambda s: None)
    c = sb.AgentContainer(run.name, [run])
    with pytest.raises(sb.SandboxError, match="did not start"):
        c.start()
    assert [t for k, t in calls if k == "run"] == [sb.START_TIMEOUT_S] * sb.START_TRIES
    assert not c.started and sum(e.startswith("start_timeout") for e in c.events) == sb.START_TRIES


def test_codex_runs_without_its_own_sandbox_inside_the_container():
    cmd = ["codex", "exec", "--json", "-C", "/r", "-s", "workspace-write", "--add-dir", "/r", "-m", "m", "P"]
    assert sb.codex_in_container(cmd) == ["codex", "exec", "--dangerously-bypass-approvals-and-sandbox", "--json", "-C", "/r",
                                          "--add-dir", "/r", "-m", "m", "P"]
    t = "01a25531-097b-71e1-a419-751a28e6abfd"   # a resumed segment: the flag is an option of `resume`
    assert sb.codex_in_container(["codex", "exec", "resume", "--json", "-m", "m", t, "P"]) == [
        "codex", "exec", "resume", "--dangerously-bypass-approvals-and-sandbox", "--json", "-m", "m", t, "P"]


def test_a_codex_container_keeps_its_session_outside_the_run_dir(token, tmp_path, monkeypatch):
    auth = tmp_path / "codex" / "auth.json"
    auth.parent.mkdir()
    auth.write_text("{}")
    monkeypatch.setattr(sb, "CODEX_AUTH", auth)
    run = tmp_path / "runs" / "s3-codex-split1-1"
    sess = tmp_path / "private" / "codex-sessions" / run.name
    run.mkdir(parents=True)
    sess.mkdir(parents=True)
    c = sb.AgentContainer(run.name, [run], harness="codex", codex_sessions=sess)
    mounts = [x for i, x in enumerate(c.run_argv()) if i and c.run_argv()[i - 1] == "--mount"]
    assert f"type=bind,source={sess.resolve()},target={sess.resolve()}" in mounts      # read-write, at its own path
    assert f"type=bind,source={auth},target={sb.CODEX_AUTH_IN},readonly" in mounts
    scripts = []

    def docker(*a, timeout=120, **kw):
        if a[0] == "exec":
            scripts.append(a[-1])
        return subprocess.CompletedProcess(a, 0, "", "")
    monkeypatch.setattr(sb, "_docker", docker)
    monkeypatch.setattr(sb, "cleanup_stale", lambda *a, **k: [])
    monkeypatch.setattr(sb, "ensure_proxy", lambda p: None)
    c.start()
    assert scripts[-1] == f"mkdir -p ~/.codex && ln -sfn {sess.resolve()} ~/.codex/sessions" and "auth.json" in scripts[0]
    assert sb.AgentContainer(run.name, [run], harness="codex").codex_sessions is None             # not asked: as before
    assert sb.AgentContainer(run.name, [run], harness="claude", codex_sessions=sess).mounts == [run.resolve()]


def test_claude_host_env_strips_enclosing_claude_session():
    env = {"PATH": "/bin", "CLAUDE_CONFIG_DIR": "/c", "CLAUDE_CODE_OAUTH_TOKEN": "tok",
           "CLAUDECODE": "1", "CLAUDE_CODE_CHILD_SESSION": "1", "CLAUDE_EFFORT": "low",
           "CLAUDE_CODE_MESSAGING_TOKEN": "secret", "CLAUDE_PID": "9", "TMUX": "x", "TMUX_PANE": "%1",
           "GOTOOLCHAIN": "go1.26.10", "EIP": "x4"}
    assert sb.claude_host_env(env) == {"PATH": "/bin", "CLAUDE_CONFIG_DIR": "/c",
                                       "CLAUDE_CODE_OAUTH_TOKEN": "tok", "GOTOOLCHAIN": "go1.26.10", "EIP": "x4"}


def test_report_header_names_the_placement():
    from eip_bench.reporting.report import placement_line
    d = {"mode": "docker", "image": "eipbench/agent:latest", "image_id": "sha256:abc", "cpus": "4", "memory": "8g", "pids": 4096}
    assert placement_line([{"agent_sandbox": d}]).startswith("Sandboxed agent (Docker)")
    assert "(sha256:abc), 4 CPUs / 8g, 4096 pids," in placement_line([{"agent_sandbox": d}] * 2)
    # the limits follow the clients a task uses: every one is named, and the rows an environment override set counted
    pair = {**d, "cpus": "8", "memory": "48g", "limits_env": {"memory": "48g"}}
    line = placement_line([{"agent_sandbox": d}] * 2 + [{"agent_sandbox": pair}])
    assert "4 CPUs / 8g (2 rows), 8 CPUs / 48g (1 row), 4096 pids" in line
    assert line.endswith(", 1 row under an environment override of the repo's limits")
    assert placement_line([{"agent_sandbox": {"mode": "host"}}]).startswith("Host-local agent")
    assert placement_line([{}]).startswith("Host-local agent")
    assert "Mixed" in placement_line([{"agent_sandbox": d}, {}])


# --- headless `claude -p` through `docker exec` (fake docker, fake claude) ----------------------------------------
FAKE_CLAUDE = textwrap.dedent(r'''
    #!PYTHON
    import json, os, sys, time
    from pathlib import Path
    stdin_data = sys.stdin.read()
    Path(os.environ["FAKE_LOG"]).write_text(json.dumps({
        "argv": sys.argv[1:], "cwd": os.getcwd(), "stdin_eof": stdin_data == "",
    }))
    mode = os.environ["FAKE_MODE"]
    print(json.dumps({"type": "system", "subtype": "init"}), flush=True)
    if mode == "ok":
        print(json.dumps({"type": "assistant", "message": {"id": "m1", "content": [{"type": "text", "text": "done"}]}}), flush=True)
        print(json.dumps({"type": "result", "is_error": False, "result": "done"}), flush=True)
        sys.exit(0)
    if mode == "error":
        print(json.dumps({"type": "result", "is_error": True, "result": "rate_limit_error"}), flush=True)
        sys.exit(1)
    if mode == "hang":
        time.sleep(3600)
    sys.exit(2)
''').replace("#!PYTHON", f"#!{sys.executable}").lstrip()

FAKE_DOCKER = textwrap.dedent(r'''
    #!PYTHON
    import json, os, sys
    from pathlib import Path
    st = Path("#STATE"); st.mkdir(exist_ok=True)
    a = sys.argv[1:]
    with open(st / "calls.jsonl", "a") as f:
        f.write(json.dumps({"argv": a, "token_in_env": os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")}) + "\n")
    if a[0] == "version": print("29.0"); sys.exit(0)
    if a[:2] == ["image", "inspect"]:
        print(json.dumps([{"Id": "sha256:fakeimage", "RepoDigests": [], "Config": {"Labels": {"eipbench.agent.uid": str(os.getuid())}}}])); sys.exit(0)
    if a[0] == "network":
        if a[1] == "inspect": print("[{}]")
        sys.exit(0)
    if a[0] == "inspect":
        name = a[-1]
        if name.startswith("eipbench-agent-proxy"): print("true"); sys.exit(0)
        if (st / name).exists(): print('{"Running": true, "OOMKilled": false}' if "json" in a[2] else "true"); sys.exit(0)
        sys.exit(1)
    if a[0] == "run":
        name = a[a.index("--name") + 1]
        env = dict(os.environ)
        for i, x in enumerate(a):
            if x == "-e":
                k, _, v = a[i + 1].partition("=")
                if v or "=" in a[i + 1]: env[k] = v
        (st / name).write_text(json.dumps(env)); print("cid"); sys.exit(0)
    if a[0] == "rm":
        (st / a[-1]).unlink(missing_ok=True); sys.exit(0)
    if a[0] == "ps": sys.exit(0)
    if a[0] == "exec":
        i = 1; cwd = None; extra = {}
        while a[i].startswith("-"):
            if a[i] == "-w": cwd = a[i + 1]; i += 2
            elif a[i] == "-e": k, _, v = a[i + 1].partition("="); extra[k] = v; i += 2
            else: i += 1
        name, cmd = a[i], a[i + 1:]
        env = {**json.loads((st / name).read_text()), **extra}
        os.chdir(cwd); os.execvpe(cmd[0], cmd, env)
    sys.exit(0)
''').replace("#!PYTHON", f"#!{sys.executable}").lstrip()


@pytest.fixture
def fake_docker(tmp_path, monkeypatch, token):
    b = tmp_path / "bin"
    b.mkdir()
    (b / "claude").write_text(FAKE_CLAUDE)
    (b / "claude").chmod(0o755)
    (b / "docker").write_text(FAKE_DOCKER.replace("#STATE", str(tmp_path / "docker")))
    (b / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", f"{b}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(sb, "DOCKER", str(b / "docker"))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.json"))
    monkeypatch.setenv("EIPBENCH_AGENT_SANDBOX", "docker")
    run = tmp_path / "runs" / "s3-claude-split1-1"
    (run / "geth").mkdir(parents=True)
    return tmp_path, run


def calls(tmp_path):
    return [json.loads(x) for x in (tmp_path / "docker" / "calls.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("fake_mode,rc", [("ok", 0), ("error", 1)])
def test_headless_claude_runs_inside_the_container(fake_docker, monkeypatch, fake_mode, rc):
    tmp_path, run = fake_docker
    monkeypatch.setenv("FAKE_MODE", fake_mode)
    cmd = ["claude", "-p", "--output-format", "stream-json", "--verbose", "--permission-mode", "acceptEdits",
           "--allowedTools", "Bash,Read,Edit,Write,Grep,Glob", "--add-dir", str(run), "--model", "claude-haiku-5-5",
           "--", "implement the spec"]
    got, extra = sb.run_in_container("claude", cmd, run / "geth", [run], run / "transcript.jsonl", 60, run.name)
    assert got == rc
    cs = calls(tmp_path)
    runs = [c for c in cs if c["argv"][0] == "run"]
    assert len(runs) == 1 and runs[0]["token_in_env"] is None and TOKEN not in json.dumps(runs[0]["argv"])
    name = runs[0]["argv"][runs[0]["argv"].index("--name") + 1]
    execs = [c["argv"] for c in cs if c["argv"][0] == "exec"]
    assert execs and "-i" in execs[0] and "-it" not in execs[0]
    assert execs[0][execs[0].index("-w") + 1] == str(run / "geth")
    assert ["rm", "-f", name] in [c["argv"] for c in cs]           # container torn down
    assert not (tmp_path / "docker" / name).exists()
    log = json.loads((tmp_path / "fake.json").read_text())         # claude saw the same cwd, flags, and EOF stdin
    assert Path(log["cwd"]).resolve() == (run / "geth").resolve()
    assert log["argv"] == cmd[1:] and log["stdin_eof"] is True
    assert extra["agent_sandbox"]["mode"] == "docker" and extra["agent_sandbox"]["image_id"] == "sha256:fakeimage"
    lines = [json.loads(x) for x in (run / "transcript.jsonl").read_text().splitlines()]
    assert lines[0]["subtype"] == "init" and lines[-1]["type"] == "result"
    for f in run.rglob("*"):                                       # the token is in no file of the run
        if f.is_file():
            assert TOKEN not in f.read_text(errors="ignore"), f


def test_headless_timeout_tears_the_container_down(fake_docker, monkeypatch):
    tmp_path, run = fake_docker
    monkeypatch.setenv("FAKE_MODE", "hang")
    with pytest.raises(subprocess.TimeoutExpired) as timed_out:
        sb.run_in_container("claude", ["claude", "-p", "--", "p"], run, [run], run / "transcript.jsonl", 2, run.name,
                            limits=sb.Limits("3", "6g"))
    name = next(c["argv"][c["argv"].index("--name") + 1] for c in calls(tmp_path) if c["argv"][0] == "run")
    assert ["rm", "-f", name] in [c["argv"] for c in calls(tmp_path)]
    assert '"subtype": "init"' in (run / "transcript.jsonl").read_text()   # partial transcript kept
    # L1 (#328): the timeout carries the container's record, so a timed-out attempt records its allowlist too
    rec = timed_out.value.agent_sandbox
    assert isinstance(timed_out.value, sb.AgentTimeout)
    assert rec["container"] == name and list(rec["allowlist"]) == list(sb.allowlist("claude")) and rec["proxy"]
    assert rec["auth"] == ["CLAUDE_CODE_OAUTH_TOKEN"]
    assert (rec["cpus"], rec["memory"]) == ("3", "6g")              # and the limits it ran under (#322)


@pytest.mark.parametrize("auth, env, login", [
    (None, {}, None),
    (None, {"OPENAI_API_KEY": "sk-TEST-SECRET"}, "api_key"),
    ({"auth_mode": "chatgpt", "tokens": {"id_token": "TEST-SECRET"}}, {}, "chatgpt"),
    ({"auth_mode": "apikey", "OPENAI_API_KEY": "sk-TEST-SECRET"}, {}, "api_key"),
    ({"auth_mode": "chatgptAuthTokens", "tokens": {"id_token": "TEST-SECRET"}}, {}, "chatgpt"),
    ({"tokens": {"id_token": "TEST-SECRET"}, "OPENAI_API_KEY": None}, {}, "chatgpt"),   # no auth_mode: what it holds
    ({"OPENAI_API_KEY": "sk-TEST-SECRET"}, {}, "api_key"),
    ({"auth_mode": "agentIdentity"}, {}, "agentIdentity"),                              # another mode: its own name
    ({"auth_mode": "TEST-SECRET value"}, {}, None),                                    # never a value as the mode
])
def test_codex_login_names_the_route_never_a_credential(tmp_path, monkeypatch, auth, env, login):
    f = tmp_path / "codex" / "auth.json"
    if auth is not None:
        f.parent.mkdir()
        f.write_text(json.dumps(auth))
    monkeypatch.setattr(sb, "CODEX_AUTH", f)
    got = sb.codex_login(env)
    assert got == login and "SECRET" not in str(got)
    assert sb.CODEX_BASE_URLS.get(got or "") == {"chatgpt": "https://chatgpt.com/backend-api/codex",
                                                 "api_key": "https://api.openai.com/v1"}.get(got or "")


def test_missing_token_starts_nothing(fake_docker, monkeypatch, tmp_path):
    monkeypatch.setattr(sb, "TOKEN_FILE", tmp_path / "absent")
    _, run = fake_docker
    with pytest.raises(sb.SandboxError):
        sb.run_in_container("claude", ["claude", "-p", "--", "p"], run, [run], run / "transcript.jsonl", 5, run.name)
    assert not (tmp_path / "docker" / "calls.jsonl").exists()


def test_cwd_outside_mounts_is_rejected(token, tmp_path):
    run, other = tmp_path / "run", tmp_path / "other"
    run.mkdir()
    other.mkdir()
    with pytest.raises(sb.SandboxError, match="must be inside"):
        sb.run_in_container("claude", ["claude", "-p", "--", "p"], other, [run], run / "transcript.jsonl", 5, run.name)


def test_run_in_container_replaces_symlinked_transcript(fake_docker, monkeypatch):
    tmp_path, run = fake_docker
    monkeypatch.setenv("FAKE_MODE", "ok")
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    (run / "transcript.jsonl").symlink_to(victim)
    rc, _ = sb.run_in_container("claude", ["claude", "-p", "--", "p"], run, [run], run / "transcript.jsonl", 60, run.name)
    assert rc == 0 and victim.read_text() == "keep" and not (run / "transcript.jsonl").is_symlink()


# --- one allowlist proxy per harness -------------------------------------------------------------------------------
# What each harness's CLI reaches (code paths + this Mac's proxy logs, 2026-12-10): Claude Code the Messages API (OAuth
# token or API key); Codex the ChatGPT backend, its token refresh, and the API for an OPENAI_API_KEY login; agy Google's
# Antigravity backend, userinfo and token refresh; pi the EF endpoint, OpenRouter and the local oMLX forwarder.
HOSTS = {
    "claude": [r"^api\.anthropic\.com$"],
    "codex": [r"^api\.openai\.com$", r"^chatgpt\.com$", r"^auth\.openai\.com$"],
    "antigravity": [r"^daily-cloudcode-pa\.googleapis\.com$", r"^aicode\.googleapis\.com$", r"^www\.googleapis\.com$",
                    r"^oauth2\.googleapis\.com$"],
    "pi": [r"^inference\.ethereum\.foundation$", r"^eipbench-omlx$", r"^openrouter\.ai$"],
}


def test_each_harness_reaches_only_its_own_clis_hosts():
    from eip_bench.runtime.attempt import HARNESSES

    def reaches(harness, host):   # tinyproxy: case-insensitive EREs on the host name
        return any(re.search(x, host, re.I) for x in sb.allowlist(harness))
    assert {h: sb.allowlist(h) for h in HARNESSES} == HOSTS
    every = [x for h in HARNESSES for x in sb.allowlist(h)]
    assert len(every) == len(set(every))                                   # no host is two harnesses'
    assert reaches("claude", "api.anthropic.com") and not reaches("claude", "chatgpt.com")
    assert not reaches("claude", "openrouter.ai") and not reaches("codex", "api.anthropic.com")
    assert not reaches("pi", "daily-cloudcode-pa.googleapis.com") and not reaches("antigravity", "eipbench-omlx")
    assert sb.allowlist("nope") == [] == sb.allowlist("../allowlist")
    with pytest.raises(sb.SandboxError, match="no allowlist"):            # no list: nothing is started
        sb.harness_proxy("nope")


def test_each_harness_has_its_own_proxy_and_a_changed_list_gets_a_new_one(tmp_path, monkeypatch):
    """A proxy's name carries the hash of its image and list: a deploy that changes a list (or the image) starts a new
    proxy for new attempts, while the running one keeps serving the attempts started before (never restarted)."""
    from eip_bench.runtime.attempt import HARNESSES
    monkeypatch.delenv("EIPBENCH_AGENT_PROXY", raising=False)
    monkeypatch.delenv("EIPBENCH_AGENT_PROXY_IMAGE", raising=False)
    names = {h: sb.harness_proxy(h).name for h in HARNESSES}
    assert len(set(names.values())) == len(HARNESSES)
    assert all(n.startswith(f"eipbench-agent-proxy-{h}-") for h, n in names.items())
    assert sb.harness_proxy("claude") == sb.harness_proxy("claude")
    d = tmp_path / "sandbox" / "agent-proxy"
    d.mkdir(parents=True)
    (d / "allowlist.claude").write_text("^api\\.anthropic\\.com$\n# a comment\n\n^example\\.org$\n")
    real = sb.SANDBOX
    monkeypatch.setattr(sb, "SANDBOX", tmp_path / "sandbox")
    p = sb.harness_proxy("claude")
    assert p.name != names["claude"] and p.hosts == (r"^api\.anthropic\.com$", r"^example\.org$")
    assert p.text == "^api\\.anthropic\\.com$\n^example\\.org$\n"
    monkeypatch.setattr(sb, "SANDBOX", real)
    monkeypatch.setenv("EIPBENCH_AGENT_PROXY_IMAGE", "eipbench/agent-proxy:v9")
    assert sb.harness_proxy("claude").name not in (names["claude"], p.name)


def test_an_agent_network_holds_only_its_harnesss_proxy(token, tmp_path, monkeypatch):
    """Each harness's proxy runs the proxy image with that harness's list mounted over the image's, and an agent's
    internal network holds only its own harness's proxy: it can neither reach another harness's hosts nor pick another
    proxy (nothing the agent sends selects one). The row records the list and the proxy."""
    monkeypatch.delenv("EIPBENCH_AGENT_PROXY", raising=False)
    monkeypatch.delenv("EIPBENCH_AGENT_PROXY_IMAGE", raising=False)
    auth = tmp_path / "codex" / "auth.json"
    auth.parent.mkdir()
    auth.write_text("{}")
    monkeypatch.setattr(sb, "CODEX_AUTH", auth)
    calls, running = [], set()

    def docker(*a, timeout=120, **kw):
        calls.append(a)
        if a[0] == "inspect":
            up = a[-1] in running
            out = ('{"Running": true, "OOMKilled": false}' if "json" in a[2] else "true") if up else ""
            return subprocess.CompletedProcess(a, 0 if up else 1, out, "")
        if a[0] == "run":
            running.add(a[a.index("--name") + 1])
        if a[0] == "rm":
            running.discard(a[-1])
        return subprocess.CompletedProcess(a, 1 if a[0] == "image" else 0, "", "")
    monkeypatch.setattr(sb, "_docker", docker)
    monkeypatch.setattr(sb, "cleanup_stale", lambda *a, **k: [])
    for harness in ("claude", "codex"):
        run = tmp_path / "runs" / f"s3-{harness}-split1-1"
        run.mkdir(parents=True)
        calls.clear()
        c = sb.AgentContainer(run.name, [run], harness=harness).start()
        p = sb.harness_proxy(harness)
        assert c.proxy == p
        started = next(a for a in calls if a[0] == "run" and a[a.index("--name") + 1] == p.name)
        src = sb.PROXY_DIR / f"{p.name}.allowlist"
        assert started[started.index("--mount") + 1] == f"type=bind,source={src},target={sb.PROXY_ALLOWLIST_IN},readonly"
        assert started[-1] == sb.proxy_image() and f"{sb.LABEL}.harness={harness}" in started
        assert src.read_text().split() == HOSTS[harness] and src.stat().st_mode & 0o777 == 0o644
        assert f"{sb.LABEL}.proxy={p.name}" in next(a for a in calls if a[:2] == ("network", "create"))
        assert [a for a in calls if a[:2] == ("network", "connect")] == [
            ("network", "connect", "--alias", sb.PROXY_ALIAS, c.net, p.name)]
        info = c.info()
        assert info["allowlist"] == HOSTS[harness] and info["proxy"] == p.name
        c.remove()
        assert ("network", "disconnect", "-f", c.net, p.name) in calls
    calls.clear()                                       # the next claude attempt: the same proxy, already running
    run = tmp_path / "runs" / "s4-claude-split1-1"
    run.mkdir(parents=True)
    c2 = sb.AgentContainer(run.name, [run], harness="claude").start()
    assert [a[a.index("--name") + 1] for a in calls if a[0] == "run"] == [c2.name]


def test_cleanup_disconnects_the_proxy_each_network_has(monkeypatch):
    """A network is detached from the proxy its label names and from whatever is still attached before it is
    removed; a network with neither is removed as it is."""
    monkeypatch.delenv("EIPBENCH_AGENT_PROXY", raising=False)
    px = "eipbench-agent-proxy-codex-0123456789"
    nets = {"new-net": {"Created": "2020-01-01T00:00:00Z", "Containers": {"abc": {"Name": px}},
                        "Labels": {f"{sb.LABEL}.container": "eipbench-agent-new-1", f"{sb.LABEL}.proxy": px}},
            "bare-net": {"Created": "2020-01-01T00:00:00Z", "Labels": {f"{sb.LABEL}.container": "eipbench-agent-bare-1"}}}
    calls = []

    def docker(*a, **k):
        calls.append(a)
        if a[:2] == ("network", "ls"):
            return subprocess.CompletedProcess(a, 0, "\n".join(nets) + "\n", "")
        if a[:2] == ("network", "inspect"):
            return subprocess.CompletedProcess(a, 0, json.dumps([nets[a[2]]]), "")
        if a[:1] == ("inspect",):
            return subprocess.CompletedProcess(a, 0, "false\n", "")
        return subprocess.CompletedProcess(a, 0, "", "")
    monkeypatch.setattr(sb, "_docker", docker)
    want = [("network", "disconnect", "-f", "new-net", px)]
    assert sb.cleanup_stale(max_age_s=60) == ["new-net", "bare-net"]
    assert [a for a in calls if a[:2] == ("network", "disconnect")] == want
    calls.clear()
    assert sb.remove_run("r") == ["new-net", "bare-net"]
    assert [a for a in calls if a[:2] == ("network", "disconnect")] == want


# --- live container (Docker + eipbench/agent image) ----------------------------------------------------------------
def _live_ready() -> bool:
    try:
        return shutil.which("docker") is not None and bool(sb.image_info()) and bool(sb.image_info(sb.proxy_image()))
    except Exception:
        return False


live = pytest.mark.skipif(not _live_ready(), reason="Docker or eipbench/agent image unavailable (sandbox/build-agent.sh)")


@pytest.fixture
def box(tmp_path_factory, monkeypatch):
    home = Path.home() / "eip-bench-work" / "sandbox-test"      # under $HOME: shared with the Colima VM
    run = home / f"t-{uuid.uuid4().hex[:8]}"
    tok_dir = run.with_name(run.name + "-tok")
    run.mkdir(parents=True)
    tok_dir.mkdir()
    monkeypatch.setattr(sb, "TOKEN_FILE", tok_dir / "tok")
    monkeypatch.setattr(sb, "PROXY_DIR", Path.home() / ".cache" / "eipbench-agent-proxy")   # mounted: shared with the VM
    (tok_dir / "tok").write_text("x")
    c = sb.AgentContainer(run.name, [run], lifetime_s=600)
    c.start()
    yield c, run
    c.remove()
    shutil.rmtree(run, ignore_errors=True)
    shutil.rmtree(tok_dir, ignore_errors=True)


def sh(c, script, timeout=120):
    return subprocess.run(["docker", "exec", c.name, "sh", "-c", script], capture_output=True, text=True, timeout=timeout)


@pytest.mark.docker
@live
def test_live_only_the_mounts_are_visible(box):
    c, run = box
    w = Path.home() / "eip-bench-work"
    assert sh(c, f"ls {w}").stdout.split() == ["sandbox-test"]                  # no runs/, private/, fixtures-*, cl-vectors-*
    assert sh(c, f"ls {w}/sandbox-test").stdout.split() == [run.name]
    for p in (w / "private", w / "fixtures-s1", w / "cl-vectors-c3", Path.home() / "eip-bench", Path.home() / ".claude"):
        assert sh(c, f"test -e {p}").returncode != 0, p
    assert sh(c, "id -u").stdout.strip() == str(os.getuid())


@pytest.mark.docker
@live
def test_live_files_written_by_the_agent_are_the_harness_users(box):
    c, run = box
    assert sh(c, f"cd {run} && mkdir -p d && echo hi > d/new.go && chmod 600 d/new.go").returncode == 0
    f = run / "d" / "new.go"
    assert f.read_text() == "hi\n" and f.stat().st_uid == os.getuid()
    subprocess.run("git init -q && git add -A && git -c user.email=a@b -c user.name=x commit -qm t", shell=True, cwd=run, check=True)


@pytest.mark.docker
@live
def test_live_network_only_reaches_the_allowlist(box):
    c, _ = box                                          # a Claude Code container: other harnesses' hosts are refused too
    for url in ("https://github.com", "https://proxy.golang.org", "http://host.docker.internal:22", "https://example.com",
                "https://chatgpt.com", "https://openrouter.ai", "https://daily-cloudcode-pa.googleapis.com"):
        r = sh(c, f"curl -sS -m 10 -o /dev/null -w '%{{http_code}}' {url}", timeout=30)
        assert r.stdout.strip() in ("", "000", "403"), (url, r.stdout, r.stderr)
        r = sh(c, f"curl -sS -m 10 --noproxy '*' -o /dev/null -w '%{{http_code}}' {url}", timeout=30)
        assert r.stdout.strip() in ("", "000"), (url, r.stdout, r.stderr)
    r = sh(c, "curl -sS -m 20 -o /dev/null -w '%{http_code}' https://api.anthropic.com/v1/messages", timeout=40)
    assert r.stdout.strip() not in ("", "000", "403"), r.stderr       # API reachable through the proxy (401/405 without auth)


@pytest.mark.docker
@live
def test_live_pkill_cannot_reach_other_containers_or_the_host(box, tmp_path):
    c, run = box
    other = sb.AgentContainer(run.name + "-b", [run], lifetime_s=600).start()
    host = subprocess.Popen(["sleep", "300"])                       # same command line on the host
    try:
        assert sh(other, "nohup sleep 300 >/dev/null 2>&1 &").returncode == 0
        sh(c, "pkill -f 'sleep 300'; pkill -f sleep; kill -9 -1 2>/dev/null; true")
        assert "sleep 300" in sh(other, "ps -eo args").stdout
        assert host.poll() is None
    finally:
        host.kill()
        other.remove()


def test_assert_gone_matches_the_full_run_label_not_a_truncated_name_prefix(token, monkeypatch):
    """Two concurrent attempts of the same task share a 40-char name prefix (sb._safe truncates), so assert_gone must
    match the per-attempt LABEL.run label (the full run name), never a name prefix (issue #15 item 14)."""
    long = "some-very-long-task-name-claude-split1-1731600000"      # > 40 chars
    other = "some-very-long-task-name-claude-split1-1731600099"      # same 40-char prefix, different attempt
    assert sb._safe(long)[:40] == sb._safe(other)[:40]               # the prefixes collide
    c = sb.AgentContainer(long, [])
    assert f"{sb.LABEL}.run={long}" in c.run_argv()
    seen = {}
    monkeypatch.setenv("EIPBENCH_AGENT_SANDBOX", "docker")

    def fake_docker(*a, **k):
        seen["args"] = a
        return __import__("subprocess").CompletedProcess(a, 0, "", "")   # no container found
    monkeypatch.setattr(sb, "_docker", fake_docker)
    sb.assert_gone(long)
    assert f"label={sb.LABEL}.run={long}" in seen["args"]             # filtered by the full-run label, exact match


def test_safe_write_refuses_to_follow_a_symlink(tmp_path):
    victim = tmp_path / "victim"
    victim.write_text("keep")
    link = tmp_path / "out"
    link.symlink_to(victim)
    sb.safe_write(link, "new")
    assert victim.read_text() == "keep" and not link.is_symlink() and link.read_text() == "new"


def test_parse_docker_timestamp_is_utc_and_dst_safe(monkeypatch):
    """RFC3339 timestamps from Docker must always parse as UTC regardless of host TZ/DST."""
    import time

    monkeypatch.setenv("TZ", "America/New_York")
    if hasattr(time, "tzset"):
        time.tzset()
    try:
        # 2026-07-15T12:00:00.123456789Z is summer DST in America/New_York (EDT = UTC-4)
        got = sb._parse_docker_timestamp("2026-07-15T12:00:00.123456789Z")
        assert abs(got - 1784116800.123457) < 0.001
    finally:
        monkeypatch.delenv("TZ", raising=False)
        if hasattr(time, "tzset"):
            time.tzset()


def test_cleanup_stale_and_remove_run_prune_secret_files(tmp_path, monkeypatch):
    sdir = tmp_path / "secrets"
    sdir.mkdir()
    stale = sdir / "eipbench-agent-old-1234-ANTHROPIC_API_KEY"
    keep = sdir / "eipbench-agent-live-9999-ANTHROPIC_API_KEY"
    stale.write_text("secret1")
    keep.write_text("secret2")
    monkeypatch.setattr(sb, "SECRETS_DIR", sdir)

    def fake_docker(*a, **k):
        if a[:2] == ("ps", "-a"):
            return subprocess.CompletedProcess(a, 0, "eipbench-agent-old-1234\n", "")
        if a[:2] == ("network", "ls"):
            return subprocess.CompletedProcess(a, 0, "eipbench-agent-old-1234-net\n", "")
        if a[:2] == ("network", "inspect"):
            return subprocess.CompletedProcess(a, 0, json.dumps([{"Created": "2020-01-01T00:00:00Z", "Labels": {f"{sb.LABEL}.container": "eipbench-agent-old-1234"}}]), "")
        if a[:1] == ("inspect",):
            return subprocess.CompletedProcess(a, 0, "false\n", "")
        return subprocess.CompletedProcess(a, 0, "", "")

    monkeypatch.setattr(sb, "_docker", fake_docker)
    sb.remove_run("old-run")
    assert not stale.exists() and keep.exists()

    # cleanup_stale also removes leaked secret files for stale networks
    stale.write_text("secret1")
    gone = sb.cleanup_stale(max_age_s=60)
    assert gone == ["eipbench-agent-old-1234-net"] and not stale.exists() and keep.exists()
