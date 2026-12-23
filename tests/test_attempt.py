"""eip_bench.runtime.attempt pinned against the agent-run scripts it replaced (EL-only and CL-layer tasks, since removed).

tests/fixtures/attempt_golden.json `cases` pin the prompt, fixture split, and headless agent command
(`agent_sandbox.run_in_container` replaced by a recorder) with salt SALT and the fake EL fixtures of
make_fake_fixtures. `layout` is the run dir an attempt leaves now (no host build: building and scoring are the plugins'
job). Paths are normalised: <RUN> = the run dir, <W> = the work dir. Offline and fast: no Docker, no agent, tiny git
repos instead of the geth / Prysm trees."""
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

import eip_bench.runtime.attempt as at
from eip_bench.config import task_dir
from eip_bench.errors import HarnessError

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "tests" / "fixtures" / "attempt_golden.json").read_text())
SALT = "5eed" * 8
MODEL = {"claude": "claude-haiku-5-5", "codex": "gpt-5.5"}

def make_fake_fixtures(task: str, dest: Path) -> Path:
    """EL fixtures for every group of the task's tags.json (+ one group of another EIP, which must be ignored):
    state_tests/<g>.json with 2 tests for every group, blockchain_tests/<g>.json with 1 test for every other group."""
    tf = task_dir(task) / "tags.json"
    groups = [g["group"] for g in json.loads(tf.read_text())["groups"]] if tf.exists() else []
    for i, g in enumerate(groups + ["not_this_eip"]):
        for kind, n in (("state_tests", 2), ("blockchain_tests", 1 if i % 2 == 0 else 0)):
            if n:
                d = dest / kind / "for_benchfork" / "eip"
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{g}.json").write_text(json.dumps({f"{g}#{j}": {} for j in range(n)}))
    return dest


def norm(x, run: Path, w: Path):
    if isinstance(x, str):
        return x.replace(str(run), "<RUN>").replace(str(w), "<W>").replace(run.name, "<NAME>")
    if isinstance(x, list):
        return [norm(v, run, w) for v in x]
    if isinstance(x, dict):
        return {k: norm(v, run, w) for k, v in x.items()}
    return x


def listing(d: Path) -> list[str]:
    return sorted(str(p.relative_to(d)) for p in d.rglob("*.json")) if d.is_dir() else []


def _git_repo(d: Path) -> None:
    d.mkdir(parents=True)
    (d / "README").write_text("base\n")
    subprocess.run("git init -q && git add -A && git -c user.email=a@b -c user.name=x commit -qm base", shell=True,
                   cwd=d, check=True)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Work dir in tmp, fixed salt, tiny workspace repos, fake fixtures, stubbed docker container runner."""
    w = tmp_path / "work"
    monkeypatch.setattr(at, "WORK", w)
    monkeypatch.setenv("EIPBENCH_AGENT_SANDBOX", "docker")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))   # no models cache: effort passed as asked
    monkeypatch.setattr(at, "fixtures_dir", lambda task: make_fake_fixtures(task, tmp_path / "fx" / task))

    def workspace(task, run, pair, clients=None):
        run.mkdir(parents=True)
        for name in ("geth", "prysm") if pair else ("geth",):
            _git_repo(run / name)
        return run / "geth", (run / "prysm" if pair else None)
    monkeypatch.setattr(at, "_workspace", workspace)
    monkeypatch.setattr(at.agent_sandbox, "assert_gone", lambda run_name: None)
    monkeypatch.setattr(at.agent_sandbox, "image_info", lambda img=None: {})
    monkeypatch.setattr(at.agent_sandbox, "CODEX_AUTH", tmp_path / "codex-home" / "auth.json")   # never the user's login
    calls = []

    def run_in_container(harness, cmd, cwd, mounts, transcript, timeout, run_name, model=None, env=None, append=False,
                         codex_sessions=None, limits=None):
        run_dir = mounts[0]
        hidden = {p.stem.split(".")[0] for p in (w / "private" / "hidden" / Path(run_dir).name).rglob("*.json")}
        calls.append({"harness": harness, "cmd": cmd, "cwd": str(cwd), "mounts": [str(m) for m in mounts],
                      "exec_env": env, "append": append, "codex_sessions": codex_sessions, "limits": limits,
                      "transcript": str(transcript), "timeout": timeout, "run_name": run_name,
                      "visible": listing(Path(run_dir) / "fixtures-visible"),
                      "hidden": listing(w / "private" / "hidden" / Path(run_dir).name),
                      "hidden_in_run": (Path(run_dir) / "hidden").exists(),
                      # every file of the mounted run dir the agent could read that names a hidden test group
                      "hidden_named_in_run": sorted(str(f.relative_to(run_dir)) for f in Path(run_dir).rglob("*")
                                                    if f.is_file() and ".git" not in f.parts
                                                    and any(g in f.read_text(errors="ignore") for g in hidden))})
        return 0, {"agent_sandbox": {"mode": "docker"}}
    monkeypatch.setattr(at.agent_sandbox, "run_in_container", run_in_container)
    return w, calls


def _salt(w: Path, task: str) -> None:
    (w / "private" / at.task_name(task)).mkdir(parents=True, exist_ok=True)
    (w / "private" / at.task_name(task) / "salt").write_text(SALT)


def _prepare(w: Path, task: str, n: int = 1000, **kw):
    _salt(w, task)
    return at.prepare(task, w / "runs" / f"{at.task_name(task)}-claude-split1-{n}", **{"harness": "claude", **kw})


def test_an_el_only_attempt_names_the_default_cl_client(env, monkeypatch):
    """L2 (#329): an EL-only task uses no CL client, so its attempt (result.json `clients`) names the default one
    whatever the run chose: runs that differ only in their CL client attempt one task and client pair."""
    from eip_bench import clients as C
    w, _ = env

    def no_base(task, checkout):
        raise FileNotFoundError(checkout)
    monkeypatch.setattr(C, "base_tree", no_base)    # no client base export: the fake workspace stands in for it
    a = _prepare(w, "access-list-cap", clients=C.select("nethermind", "lighthouse"))
    assert a.clients == C.select("nethermind") and a.clients.to_json() == {"el": "nethermind", "cl": "prysm"}
    assert _prepare(w, "access-list-cap", n=1001, clients=C.select(cl_client="lighthouse")).clients == C.DEFAULT


@pytest.mark.parametrize("key", sorted(GOLDEN["cases"]))
def test_prompt_split_and_agent_call_match_golden(env, key):
    w, calls = env
    task, vis, harness = key.split("|")
    a = _prepare(w, task, harness=harness, model=MODEL[harness], visible=int(vis))
    g = GOLDEN["cases"][key]
    if "prompt" in g:
        assert norm(a.prompt, a.run, w) == g["prompt"]
    at.run_agent(a)
    got = norm(calls[0], a.run, w)
    assert got["harness"] == harness
    assert {k: got[k] for k in g["agent"]} == g["agent"]
    if "visible" in g:
        assert got["visible"] == g["visible"] and not got["hidden_in_run"]
        # Pin the complete sorted list without publishing the private group names.
        assert hashlib.sha256(json.dumps(got["hidden"]).encode()).hexdigest() == g["hidden_sha256"]


@pytest.mark.parametrize("task", sorted(GOLDEN["layout"]))
def test_run_dir_layout_and_result_keys(env, task):
    w, _ = env
    a = _prepare(w, task, model="claude-haiku-5-5", visible=2)
    res = at.finish(a)
    exp = GOLDEN["layout"][task]
    assert sorted(p.name for p in a.run.iterdir()) == exp["top"]
    assert sorted(p.name for p in (a.run / "hidden").iterdir()) == ["block", "state"] == sorted(p.name for p in a.vis.iterdir())
    assert list(res) == exp["result_keys"] == list(json.loads((a.run / "result.json").read_text()))
    assert not (w / "private" / "hidden" / a.run.name).exists()
    hid = {p.stem.split(".")[0] for p in (a.run / "hidden").rglob("*.json")}
    vis = {p.stem.split(".")[0] for p in a.vis.rglob("*.json")}
    assert res["hidden_groups"] == sorted(hid) and not hid & vis
    assert res["time_limit_s"] == at.agent_timeout(task) and res["exit"] == 0


def test_visible_n_takes_exactly_n_groups_and_time_limit_override(env):
    w, _ = env
    a = _prepare(w, "access-list-cap", model=None, visible=3, time_limit_s=420)
    assert sum(s == "visible" for s in a.sides.values()) == 3 and a.timeout == 420
    assert "not_this_eip" not in a.sides


def test_final_diffs_include_committed_work(env):
    w, _ = env
    a = _prepare(w, "payload-stipend", model=None, visible=0)
    (a.el / "README").write_text("geth edit\n")
    (a.cl / "README").write_text("prysm edit\n")
    subprocess.run("git -c user.email=a@b -c user.name=x commit -qam w", shell=True, cwd=a.cl, check=True)
    at.finish(a)
    assert "+geth edit" in (a.run / "final.geth.diff").read_text()
    assert "+prysm edit" in (a.run / "final.prysm.diff").read_text()


def test_agent_timeout_keeps_the_tree(env, monkeypatch):
    w, _ = env

    def slow(*a, **k):
        raise subprocess.TimeoutExpired("claude", 1)
    monkeypatch.setattr(at.agent_sandbox, "run_in_container", slow)
    a = _prepare(w, "access-list-cap", model=None, visible=0)
    res = at.finish(a)
    assert res["exit"] == 124 and res["timed_out"] and res["agent_sandbox"]["mode"] == "docker"
    assert (a.run / "final.geth.diff").is_file() and (a.run / "result.json").is_file()


def test_a_timed_out_attempt_records_the_sandbox_it_ran_in(env, monkeypatch):
    """L1 (#328): 191 rows of the results backup name no allowlist, every one of them a timeout. The container's record
    went down with the TimeoutExpired, and result.json got the image alone. run_in_container now raises the timeout
    with the record (agent_sandbox.AgentTimeout), and result.json keeps it."""
    w, _ = env
    rec = {"mode": "docker", "allowlist": [r"^api\.anthropic\.com$"], "proxy": "eipbench-agent-proxy-claude",
           "auth": ["CLAUDE_CODE_OAUTH_TOKEN"]}

    def slow(*a, **k):
        raise at.agent_sandbox.AgentTimeout(subprocess.TimeoutExpired("claude", 1), rec)
    monkeypatch.setattr(at.agent_sandbox, "run_in_container", slow)
    a = _prepare(w, "access-list-cap", model="claude-haiku-5-5", visible=0)
    res = at.finish(a)
    assert res["exit"] == 124 and res["timed_out"] and res["agent_sandbox"] == rec
    assert json.loads((a.run / "result.json").read_text())["agent_sandbox"] == rec


# --- what result.json records of the prompt and the model (H2 #313, L1 #328) --------------------------------------------
def test_result_records_the_prompt_the_agent_got(env):
    """H2 (#313): 89 published rows ran with per-task notes in their prompt, and only the harness's history could tell
    which. result.json now records the sha256 and the length of the exact prompt, and its run-neutral sha256 (the run
    dir written as <run>): the same for two attempts whose prompt text is the same, another one for another text."""
    import hashlib
    w, calls = env
    a = _prepare(w, "access-list-cap", 1000, model="claude-haiku-5-5", visible=0)
    b = _prepare(w, "access-list-cap", 2000, model="claude-haiku-5-5", visible=0)
    c = _prepare(w, "access-list-cap", 3000, model="claude-haiku-5-5", visible=0, time_limit_s=a.timeout + 3600)
    pa, pb, pc = (at.finish(x)["prompt"] for x in (a, b, c))
    assert calls[0]["cmd"][-1] == a.prompt                        # the text hashed is the text the agent got
    raw = a.prompt.encode()
    assert pa == {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
                  "run_neutral_sha256": hashlib.sha256(a.prompt.replace(str(a.run), "<run>").encode()).hexdigest()}
    assert pa["sha256"] != pb["sha256"] and pa["run_neutral_sha256"] == pb["run_neutral_sha256"]
    assert pc["run_neutral_sha256"] != pa["run_neutral_sha256"]   # another time limit, another prompt text
    assert json.loads((a.run / "result.json").read_text())["prompt"] == pa


def test_a_resumed_attempt_records_its_first_prompt_and_the_resume_prompt(env):
    """A resumed segment gets a short resume prompt: result.json keeps the first segment's record (what the task
    prompt was) and adds the resume prompt's under `resume`."""
    w, calls = env
    a = _prepare(w, "access-list-cap", model="claude-fable-5-2", time_limit_s=3600)
    first = at.finish(a)["prompt"]
    b = at.resume_prepare("access-list-cap", a.run, harness="claude", model="claude-fable-5-2", time_limit_s=3600)
    rec = at.finish(b)["prompt"]
    assert calls[1]["cmd"][-1] == b.prompt and b.prompt != a.prompt
    assert rec == {**first, "resume": at.prompt_record(b.prompt, b.run)}


def test_the_agent_container_gets_the_repo_limits(env):
    """run_agent's container: the repo's limits, one for every agent (main resolves them before the workspace and hands
    them over in Attempt.limits)."""
    w, calls = env
    a = _prepare(w, "payload-stipend", model=None, visible=0)
    at.run_agent(a)
    assert calls[0]["limits"] == at.agent_sandbox.Limits() and calls[0]["limits"].env is None
    a.limits = given = at.agent_sandbox.Limits("3", "5g")
    at.run_agent(a)
    assert calls[1]["limits"] is given


def test_cli_writes_the_given_run_dir(env, monkeypatch, capsys):
    w, _ = env
    task = "access-list-cap"
    _salt(w, task)
    import eip_bench.runtime.preflight as pf
    monkeypatch.setattr(pf, "pin_go", lambda: None)
    run = w / "runs" / "chosen-by-the-caller"
    at.main([task, "--run-dir", str(run), "--harness", "claude", "--visible", "0", "--sandbox", "docker"])
    assert json.loads(capsys.readouterr().out)["run"] == str(run) and (run / "result.json").is_file()


def test_host_sandbox_runs_claude_with_cleaned_env_and_signal_is_infra(env, monkeypatch):
    w, _ = env
    monkeypatch.setenv("EIPBENCH_AGENT_SANDBOX", "host")
    monkeypatch.setenv("CLAUDE_CODE_CHILD_SESSION", "1")
    monkeypatch.setenv("CLAUDE_EFFORT", "low")
    monkeypatch.setenv("CLAUDE_CODE_MESSAGING_TOKEN", "secret-token")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/cfg")
    seen = []

    def fake_run(cmd, cwd=None, env=None, stdin=None, stdout=None, stderr=None, timeout=None):
        seen.append({"cmd": cmd, "cwd": cwd, "env": env, "stdin": stdin, "stderr": stderr, "timeout": timeout})
        stdout.write('{"type":"result","result":"ok"}\n')
        return subprocess.CompletedProcess(cmd, -9 if len(seen) == 2 else 0)
    a = _prepare(w, "access-list-cap", model="claude-haiku-5-5", visible=0)
    monkeypatch.setattr(at.subprocess, "run", fake_run)
    rc, extra, _ = at.run_agent(a)
    assert rc == 0 and extra == {"agent_sandbox": {"mode": "host"}}
    assert seen[0]["stdin"] is subprocess.DEVNULL and seen[0]["stderr"] is subprocess.STDOUT
    assert seen[0]["env"]["CLAUDE_CONFIG_DIR"] == "/cfg"
    assert not any(k in seen[0]["env"] for k in ("CLAUDE_CODE_CHILD_SESSION", "CLAUDE_EFFORT", "CLAUDE_CODE_MESSAGING_TOKEN"))
    assert '"result":"ok"' in (a.run / "transcript.jsonl").read_text()
    rc2, extra2, _ = at.run_agent(a)
    assert rc2 == -9 and "signal 9" in extra2["infra"]


# --- run_attempt: subprocess, resume, infra retries, quota gate ---------------------------------------------------------
def _fake_exec(monkeypatch, tmp_path, outcomes, write_result=True):
    w = tmp_path / "work"
    calls, clock = [], [1000]

    class P:
        async def wait(self): return 0

    async def fake_exec(*args, stdout=None, env=None, cwd=None, **kw):
        exit_code, tail = outcomes[len(calls)]
        calls.append({"args": args, "env": env, "cwd": cwd})
        clock[0] += 1
        d = Path(args[args.index("--run-dir") + 1])
        assert d.is_dir() and not any(d.iterdir())   # reserved by the caller
        if write_result:
            (d / "result.json").write_text(json.dumps({"exit": exit_code}))
        (d / "transcript.jsonl").write_text(tail)
        return P()

    async def no_sleep(_): return None
    monkeypatch.setattr(at, "WORK", w)
    monkeypatch.setattr(at.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(at.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(at.time, "time", lambda: clock[0])
    return calls


def _run(state, **kw):
    return asyncio.run(at.run_attempt("cl-priced-exit-requests", harness="claude", model="claude-sonnet-5", state=state, **kw))


def test_run_attempt_spawns_cli_in_a_run_dir_it_chose(tmp_path, monkeypatch):
    calls = _fake_exec(monkeypatch, tmp_path, [(0, "done")])
    (tmp_path / "work" / "runs" / "cl-priced-exit-requests-claude-claude-sonnet-5-split1-1000").mkdir(parents=True)     # taken: the next free name is used
    r = _run(at.State(None), sandbox="host", time_limit_s=420)
    assert r.name == "cl-priced-exit-requests-claude-claude-sonnet-5-split1-1001"
    c = calls[0]
    assert c["args"][1:4] == ("-m", "eip_bench.runtime.attempt", "cl-priced-exit-requests") and c["cwd"] == at.REPO
    assert c["args"][c["args"].index("--run-dir") + 1] == str(r) and "--time-limit-s" in c["args"]
    assert c["env"]["EIPBENCH_AGENT_SANDBOX"] == "host" and c["env"]["EIPBENCH_WORK"] == str(tmp_path / "work")
    assert c["env"]["PYTHONPATH"].split(":")[0] == str(at.REPO / "src")
    assert (tmp_path / "work" / "logs" / "attempts" / f"{r.name}.log").is_file()


def test_run_attempt_without_result_is_a_harness_error(tmp_path, monkeypatch):
    _fake_exec(monkeypatch, tmp_path, [(0, "done")], write_result=False)
    st = at.State(tmp_path / "state.json")
    with pytest.raises(HarnessError, match="no result.json"):
        _run(st)
    assert not st.d["done"]                           # a crashed attempt is never checkpointed as done


def test_run_attempt_resume_and_infra_retry(tmp_path, monkeypatch):
    calls = _fake_exec(monkeypatch, tmp_path, [(1, '{"error":"rate_limit_error"}'), (0, "done"), (0, "x")])
    st = at.State(tmp_path / "state.json")
    r = _run(st)
    assert len(calls) == 2 and r.name.endswith("1001")
    d = json.loads((tmp_path / "state.json").read_text())
    assert d["infra_retries"]["cl-priced-exit-requests"] == 1 and d["abandoned"][0]["reason"].startswith("infra")
    assert _run(at.State(tmp_path / "state.json")) == r and len(calls) == 2     # resumed, no second attempt


def test_run_attempt_infra_retries_are_bounded_and_model_failures_kept(tmp_path, monkeypatch):
    calls = _fake_exec(monkeypatch, tmp_path, [(1, "usage_limit_reached")] * 3)
    st = at.State(tmp_path / "state.json")
    with pytest.raises(HarnessError, match="API/account error"):   # never scored as the model's work
        _run(st, max_infra_retries=2)
    assert len(calls) == 3 and not st.d["done"] and len(st.d["abandoned"]) == 3
    calls = _fake_exec(monkeypatch, tmp_path / "b", [(1, "panic: index out of range"), (0, "")])
    assert _run(at.State(None)).name.endswith("1000") and len(calls) == 1


def test_run_attempt_rejects_unknown_harness():
    with pytest.raises(ValueError):
        asyncio.run(at.run_attempt("access-list-cap", harness="bogus", model=None))


@pytest.mark.parametrize("model", [None, "claude-haiku-5-5", "claude-haiku-4-5-20251001", "gpt-6.2-sol", "gpt-5.5",
                                   "deepseek-v4.1-flash", "qwen4-35b-a3b", "glm-5.3-flash-uncensored", "ergo",
                                   "gemini-4-carbon", "claude-sonnet-5"])
def test_benchmark_model_ids_pass(model):
    assert at.check_model(model) == model


@pytest.mark.parametrize("model, why", [
    ("claude-haiku-5-5-el-l1-geth-claude-haiku-5-5", "holds el, geth"),   # L1 (#328): a run label glued onto the id
    ("gpt-6.2-sol-access-list-cap", "holds access-list-cap"),            # a task name
    ("claude-sonnet-5-5-prysm", "holds prysm"),                           # a client name
    ("gpt-6-cross", "holds cross"),                                       # a layer
    ("Qwen4-35B-A3B-oQ8e-mtp", "lower-case"), ("qwen/qwen4-35b-a3b", "lower-case"),   # a provider's own ids
    ("gpt_6", "lower-case"), ("gpt--6", "lower-case"), ("gpt-6-", "lower-case"), ("-gpt", "lower-case"),
    ("6-gpt", "lower-case"), ("gpt 6", "lower-case"), ("", "lower-case"), ("a" * 65, "at most 64"),
])
def test_malformed_model_ids_are_refused(model, why):
    with pytest.raises(ValueError, match=why):
        at.check_model(model)


def test_a_malformed_model_id_starts_nothing(env, monkeypatch):
    """The model id is checked before an attempt starts: prepare, run_attempt (before it names a run dir after the
    model) and the eip_bench task (before its preflight) refuse it, and no run dir or agent exists."""
    from eip_bench.runtime import benchmark
    w, calls = env
    bad = "claude-haiku-5-5-el-l1-geth-claude-haiku-5-5"
    with pytest.raises(ValueError, match="holds el, geth"):
        _prepare(w, "access-list-cap", model=bad)
    with pytest.raises(ValueError, match="holds el, geth"):
        asyncio.run(at.run_attempt("access-list-cap", harness="claude", model=bad, state=at.State(None)))
    monkeypatch.setattr(benchmark, "_prepare_host", lambda *a, **k: pytest.fail("preflight ran"))
    with pytest.raises(ValueError, match="lower-case"):
        benchmark.eip_bench(tasks="access-list-cap", agent_model="Qwen4-35B-A3B-oQ8e-mtp")
    assert not calls and not list((w / "runs").glob("*"))


def test_error_text_with_exit_0_is_not_infra(tmp_path, monkeypatch):
    # exit 0 but the transcript mentions rate_limit (e.g. code the agent read): not an infra failure
    calls = _fake_exec(monkeypatch, tmp_path, [(0, "// rate_limit handling in geth"), (0, "")])
    assert _run(at.State(None)).name.endswith("1000") and len(calls) == 1


def test_gate_must_pass_before_agent_start(tmp_path, monkeypatch):
    calls = _fake_exec(monkeypatch, tmp_path, [(0, "done")])
    flag = tmp_path / "ok"
    seen = []
    real_shell = asyncio.create_subprocess_shell

    async def shell(cmd, **kw):
        seen.append(len(calls))
        if len(seen) == 2:
            flag.write_text("1")   # quota recovers after one wait
        return await real_shell(cmd, **kw)
    monkeypatch.setattr(at.asyncio, "create_subprocess_shell", shell)
    _run(at.State(None), gate_cmd=f"test -e {flag}")
    assert seen[:2] == [0, 0] and len(calls) == 1   # no agent started while the gate failed


def test_finish_refuses_a_planted_hidden_dir(env):
    """The agent must not pre-create run/hidden: shutil.move would nest the real fixtures inside it and `direct`
    would score the agent's planted fixtures (issue #15 item 2)."""
    w, _ = env
    a = _prepare(w, "access-list-cap", model=None, visible=0)
    (a.run / "hidden" / "state").mkdir(parents=True)   # agent planted an all-pass hidden/state
    (a.run / "hidden" / "state" / "g.json").write_text("{}")
    with pytest.raises(HarnessError, match="run/hidden already exists"):
        at.finish(a)
    assert (w / "private" / "hidden" / a.run.name).exists()   # the real hidden fixtures were NOT moved/clobbered


def test_finish_does_not_follow_a_symlinked_final_diff(env, tmp_path):
    """The agent can plant a symlink at run/final.geth.diff (the run dir was its mount); the host write must not
    follow it and clobber the target (issue #15 item 4)."""
    w, _ = env
    a = _prepare(w, "access-list-cap", model=None, visible=0)
    victim = tmp_path / "victim.txt"
    victim.write_text("important")
    (a.run / "final.geth.diff").symlink_to(victim)
    at.finish(a)
    assert victim.read_text() == "important"               # untouched
    assert (a.run / "final.geth.diff").is_file() and not (a.run / "final.geth.diff").is_symlink()


def test_finish_does_not_follow_a_symlinked_result_json(env, tmp_path):
    w, _ = env
    a = _prepare(w, "access-list-cap", model=None, visible=0)
    victim = tmp_path / "queue-state.json"
    victim.write_text("{}")
    (a.run / "result.json").symlink_to(victim)
    at.finish(a)
    assert victim.read_text() == "{}"
    assert (a.run / "result.json").is_file() and not (a.run / "result.json").is_symlink()
    assert json.loads((a.run / "result.json").read_text())["exit"] == 0


# --- reasoning effort (eip_bench.runtime.effort) ----------------------------------------------------------------------------
def _agent_cmd(env, harness, model, n=1000, **kw):
    w, calls = env
    a = _prepare(w, "access-list-cap", n=n, harness=harness, model=model, **kw)
    at.run_agent(a)
    return calls[-1]["cmd"], a


def test_codex_gets_medium_effort_by_default(env):
    cmd, a = _agent_cmd(env, "codex", "gpt-6.1-sol")
    i = cmd.index("-c")
    assert cmd[i:i + 2] == ["-c", 'model_reasoning_effort="medium"'] and cmd[-1] == a.prompt
    assert at.effort_mod.record(a.effort, a.level) == {"effort": "medium"}


def test_effort_default_passes_nothing(env):
    cmd, a = _agent_cmd(env, "codex", "gpt-6.1-sol", effort="default")
    assert "-c" not in cmd and not any("reasoning" in x for x in cmd)
    assert at.effort_mod.record(a.effort, a.level) == {"effort": "default"}
    ccmd, ca = _agent_cmd(env, "claude", "claude-haiku-5-5", n=1001, effort="default")
    assert "--effort" not in ccmd and ccmd[-2:] == ["--", ca.prompt]


def test_codex_falls_back_to_the_models_highest_level(env, tmp_path):
    (tmp_path / "codex-home").mkdir()
    (tmp_path / "codex-home" / "models_cache.json").write_text(json.dumps({"models": [
        {"slug": "gpt-small", "supported_reasoning_levels": [{"effort": e} for e in ("low", "medium", "high")]},
        {"slug": "gpt-big", "supported_reasoning_levels": [{"effort": e} for e in ("low", "max", "ultra")]}]}))
    cmd, a = _agent_cmd(env, "codex", "gpt-small", effort="max")
    assert 'model_reasoning_effort="high"' in cmd
    assert at.effort_mod.record(a.effort, a.level) == {"effort": "high", "effort_requested": "max"}
    assert at.effort_mod.resolve("codex", "gpt-big", "max") == "max"          # never escalated to "ultra"
    assert at.effort_mod.resolve("codex", "gpt-big", "high") == "low"         # highest supported not above the ask
    assert at.effort_mod.resolve("codex", "gpt-unknown", "xhigh") == "xhigh"  # not in the cache: passed as asked


def test_claude_gets_effort_except_haiku_4_5(env):
    w, calls = env
    cmd, a = _agent_cmd(env, "claude", "claude-haiku-5-5")
    assert cmd[cmd.index("--effort"):cmd.index("--effort") + 2] == ["--effort", "medium"]
    assert cmd[-2:] == ["--", a.prompt]
    a2 = _prepare(w, "access-list-cap", 1001, model="claude-haiku-4-5-20251001", effort="high")
    res = at.finish(a2)
    assert "--effort" not in calls[-1]["cmd"] and res["effort"] == "default" and res["effort_requested"] == "high"
    # Even without --model or --effort, "--" separates the prompt from variadic --add-dir / --allowedTools
    cmd3, a3 = _agent_cmd(env, "claude", None, n=1002, effort="default")
    assert "--model" not in cmd3 and "--effort" not in cmd3 and cmd3[-2:] == ["--", a3.prompt]


def test_unknown_effort_is_rejected(env):
    w, _ = env
    with pytest.raises(ValueError, match="effort"):
        _prepare(w, "access-list-cap", model="claude-haiku-5-5", effort="ultra")


def test_run_attempt_passes_effort_to_the_attempt_process(tmp_path, monkeypatch):
    calls = _fake_exec(monkeypatch, tmp_path, [(0, "done"), (0, "done")])
    _run(at.State(None))
    _run(at.State(None), effort="high")
    assert [c["args"][c["args"].index("--effort") + 1] for c in calls] == ["medium", "high"]


# --- resuming an attempt an account limit ended (user 2026-12-05: "just resume the attempt") ------------------------
def test_claude_resume_segment_continues_the_session_with_the_time_left(env):
    w, calls = env
    a = _prepare(w, "access-list-cap", model="claude-fable-5-2", time_limit_s=3600)
    first = at.finish(a)                                    # the agent's run, then hidden fixtures moved into the run
    assert (a.run / "hidden").is_dir() and calls[0]["exec_env"] == {"CLAUDE_CONFIG_DIR": str(a.run / at.CLAUDE_SESSION_DIR)}
    assert calls[0]["append"] is False and "--continue" not in calls[0]["cmd"]
    res = json.loads((a.run / "result.json").read_text())
    res["wall_s"] = 2500                                     # the account limit ended it after 2500 s
    (a.run / "result.json").write_text(json.dumps(res))
    b = at.resume_prepare("access-list-cap", a.run, harness="claude", model="claude-fable-5-2", time_limit_s=3600)
    assert not (a.run / "hidden").exists() and b.hid.is_dir()   # hidden fixtures out of the agent's reach again
    assert not (a.run / "result.json").exists() and not list(a.run.glob("final.*.diff"))
    assert json.loads((at.segments_dir(a.run) / "result.seg1.json").read_text())["wall_s"] == 2500
    assert b.resume == 1 and b.timeout == 3600 - 2500 and b.limit_total == 3600 and b.prev_wall == 2500
    at.finish(b)
    c = calls[1]
    assert c["append"] is True and "--continue" in c["cmd"] and c["cmd"][-1] == b.prompt and "interrupted" in b.prompt
    r = json.loads((b.run / "result.json").read_text())
    assert r["resumes"] == 1 and r["time_limit_s"] == 3600 and r["wall_s"] >= 2500 and (b.run / "hidden").is_dir()
    assert json.loads((b.run / "result.seg1.json").read_text())["wall_s"] == 2500   # back next to result.json
    assert first["time_limit_s"] == 3600


def test_earlier_segment_results_stay_out_of_the_resumed_agents_reach(env):
    """A segment's result.json names the hidden test groups (`hidden_groups`). Kept as result.seg<N>.json in the run
    dir, it was readable by the agent of every later segment (the run dir is the container's mount). Now the earlier
    segments' results wait in private/segments/<run> while the agent runs, and come back next to result.json (as
    before) once its container is gone; the time still adds up over the segments."""
    w, calls = env
    task = "access-list-cap"
    a = _prepare(w, task, model="claude-fable-5-2", time_limit_s=7200)
    first = at.finish(a)
    assert first["hidden_groups"] and calls[0]["hidden_named_in_run"] == []
    walls = [1000]
    for n in (1, 2):                                    # two resumed segments, each after an account limit
        res = json.loads((a.run / "result.json").read_text())
        res["wall_s"] = walls[-1]
        (a.run / "result.json").write_text(json.dumps(res))
        b = at.resume_prepare(task, a.run, harness="claude", model="claude-fable-5-2", time_limit_s=7200)
        assert not list(a.run.glob("result.seg*")) and not (a.run / "result.json").exists()
        assert sorted(p.name for p in at.segments_dir(a.run).iterdir()) == [f"result.seg{k}.json" for k in range(1, n + 1)]
        assert b.timeout == 7200 - walls[-1] and b.prev_wall == walls[-1]
        r = at.finish(b)
        seen = calls[-1]
        assert seen["append"] is True and seen["hidden_named_in_run"] == []   # nothing the agent could read names them
        assert r["resumes"] == n and r["wall_s"] >= walls[-1] and r["hidden_groups"] == first["hidden_groups"]
        segs = [json.loads((a.run / f"result.seg{k}.json").read_text()) for k in range(1, n + 1)]
        assert [s["wall_s"] for s in segs] == walls and all(s["hidden_groups"] == first["hidden_groups"] for s in segs)
        assert not at.segments_dir(a.run).exists()
        walls.append(walls[-1] + 1000)


def test_segment_results_left_in_the_run_dir_are_moved_out(env):
    """A run dir holding its earlier segments' results (result.seg<N>.json, restored there when the attempt finished)
    resumes with nothing naming the hidden groups in the agent's reach; a symlink the agent planted under such a name is
    neither moved nor followed."""
    w, calls = env
    task = "access-list-cap"
    a = _prepare(w, task, model="claude-fable-5-2", time_limit_s=7200)
    at.finish(a)
    res = json.loads((a.run / "result.json").read_text())
    (a.run / "result.seg1.json").write_text(json.dumps({**res, "wall_s": 900}))   # the first segment's result
    (a.run / "result.json").write_text(json.dumps({**res, "wall_s": 1800, "resumes": 1}))
    host_file = w / "host-file"
    host_file.write_text("not the agent's")
    (a.run / "result.seg7.json").symlink_to(host_file)
    b = at.resume_prepare(task, a.run, harness="claude", model="claude-fable-5-2", time_limit_s=7200)
    assert b.resume == 2 and b.prev_wall == 1800
    assert sorted(p.name for p in at.segments_dir(a.run).iterdir()) == ["result.seg1.json", "result.seg2.json"]
    r = at.finish(b)
    assert calls[-1]["hidden_named_in_run"] == [] and r["resumes"] == 2
    assert [json.loads((a.run / f"result.seg{k}.json").read_text())["wall_s"] for k in (1, 2)] == [900, 1800]
    assert (a.run / "result.seg7.json").is_symlink() and host_file.read_text() == "not the agent's"


def test_resume_gives_at_least_the_minimum_time_and_needs_the_hidden_fixtures(env):
    w, calls = env
    a = _prepare(w, "access-list-cap", model="claude-fable-5-2", time_limit_s=3600)
    at.finish(a)
    res = json.loads((a.run / "result.json").read_text())
    res["wall_s"] = 3590
    (a.run / "result.json").write_text(json.dumps(res))
    assert at.resume_prepare("access-list-cap", a.run, harness="claude", time_limit_s=3600).timeout == at.RESUME_MIN_S
    c = _prepare(w, "access-list-cap", n=2000, model="claude-fable-5-2")
    at.finish(c)
    shutil.rmtree(c.run / "hidden")                          # fixtures lost: nothing touched, a fresh attempt instead
    with pytest.raises(HarnessError, match="hidden fixtures"):
        at.resume_prepare("access-list-cap", c.run, harness="claude")
    assert (c.run / "result.json").is_file()
    with pytest.raises(ValueError):
        at.resume_prepare("access-list-cap", c.run, harness="antigravity")


def test_pool_token_exclusion(tmp_path, monkeypatch):
    pool = tmp_path / "pool"
    pool.mkdir()
    for k in ("aaaa1111", "bbbb2222"):
        (pool / f"{k}.token").write_text("sk-ant-oat01-" + k)
    monkeypatch.setenv(at.agent_sandbox.TOKEN_EXCLUDE_ENV, "aaaa1111")
    assert [t[1] for t in at.agent_sandbox._pool_tokens("claude-fable-5-2", pool)] == ["bbbb2222.token"]
    assert at.agent_sandbox.pick_claude_token("claude-fable-5-2", pool).stem == "bbbb2222"


def test_run_attempt_resumes_a_limit_ended_claude_attempt_in_its_run_dir(tmp_path, monkeypatch):
    w = tmp_path / "work"
    calls = []

    class P:
        async def wait(self): return 0

    async def fake_exec(*args, stdout=None, env=None, cwd=None, **kw):
        calls.append({"args": args, "env": env})
        d = Path(args[args.index("--run-dir") + 1])
        if len(calls) == 1:                                  # the first segment: Fable limit after a while
            (d / at.CLAUDE_SESSION_DIR / "projects" / "p").mkdir(parents=True)
            (d / at.CLAUDE_SESSION_DIR / "projects" / "p" / "s.jsonl").write_text("{}")
            (d / "result.json").write_text(json.dumps({"exit": 1, "wall_s": 900,
                                                        "agent_sandbox": {"token_pool": "aaaa1111"}}))
            (d / "transcript.jsonl").write_text(json.dumps({"type": "result", "is_error": True,
                                                            "result": "You've reached your Fable limit. Switch to another model to continue."}) + "\n")
        else:
            assert "--resume" in args and any(d.iterdir())   # the same run dir, with the first segment's work
            (d / "result.json").write_text(json.dumps({"exit": 0, "wall_s": 1500}))
            with open(d / "transcript.jsonl", "a") as f:
                f.write(json.dumps({"type": "result", "is_error": False, "result": "done"}) + "\n")
        return P()

    async def no_sleep(_): return None
    gated = []

    async def gate(cmd, task): gated.append(task)
    monkeypatch.setattr(at, "WORK", w)
    monkeypatch.setattr(at.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(at.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(at, "wait_gate", gate)
    r = asyncio.run(at.run_attempt("access-list-cap", harness="claude", model="claude-fable-5-2",
                                   state=at.State(tmp_path / "state.json"), sandbox="docker"))
    a1, a2 = calls[0]["args"], calls[1]["args"]
    assert a1[a1.index("--run-dir") + 1] == a2[a2.index("--run-dir") + 1] == str(r) and "--resume" not in a1
    assert calls[1]["env"][at.agent_sandbox.TOKEN_EXCLUDE_ENV] == "aaaa1111"   # never the sub that ran out
    assert len(gated) == 1                                                      # the resume skipped the gate
    st = json.loads((tmp_path / "state.json").read_text())
    assert st["done"]["access-list-cap"] == str(r)


def test_a_resume_waits_for_a_sub_with_quota_without_using_a_retry(tmp_path, monkeypatch):
    pool = tmp_path / "pool"
    pool.mkdir()
    (pool / "aaaa1111.token").write_text("sk-ant-oat01-a")         # the sub that ran out: the only one, at first
    monkeypatch.setattr(at.agent_sandbox, "TOKEN_POOL", pool)
    naps = []

    async def nap(s):
        naps.append(s)
        if len(naps) == 3:                                          # the token pool adds a sub back meanwhile
            (pool / "bbbb2222.token").write_text("sk-ant-oat01-b")
    monkeypatch.setattr(at.asyncio, "sleep", nap)
    assert asyncio.run(at._wait_for_sub("claude-fable-5-2", "aaaa1111", "t")) is True
    assert naps == [60, 60, 60] and at.agent_sandbox.TOKEN_EXCLUDE_ENV not in os.environ
    (pool / "bbbb2222.no").write_text("claude-fable-5-2\n")       # it may not run Fable: still waiting
    clock = [0.0]
    monkeypatch.setattr(at.time, "time", lambda: clock[0])

    async def tick(s):
        clock[0] += s
    monkeypatch.setattr(at.asyncio, "sleep", tick)
    assert asyncio.run(at._wait_for_sub("claude-fable-5-2", "aaaa1111", "t")) is False   # gives up after RESUME_WAIT_S
    monkeypatch.setattr(at.agent_sandbox, "TOKEN_POOL", tmp_path / "none")                 # no pool: nothing to wait for
    assert asyncio.run(at._wait_for_sub("claude-fable-5-2", "aaaa1111", "t")) is True


def test_a_resumed_segment_waits_in_its_own_process_too(task_release, tmp_path, monkeypatch):
    waited = []
    monkeypatch.setattr(at, "_wait_for_sub_blocking", lambda model, task: waited.append((model, task)) or True)
    monkeypatch.setattr(at, "resume_prepare", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    monkeypatch.setattr("eip_bench.runtime.lifecycle.exit_on_sigterm", lambda: None)
    monkeypatch.setattr("eip_bench.runtime.preflight.pin_go", lambda: None)
    with pytest.raises(BaseException):
        at.main(["access-list-cap", "--run-dir", str(tmp_path / "r"), "--harness", "claude", "--model",
                 "claude-fable-5-2", "--sandbox", "docker", "--resume"])
    assert waited == [("claude-fable-5-2", "access-list-cap")]


# --- resuming a codex attempt the API connection or account ended (user 2026-12-08: "resume") ----------------------
THREAD = "01a25531-097b-71e1-a419-751a28e6abfd"


def _codex_first_segment(w, *, thread=THREAD, rollout=True, n=1000):
    """A codex attempt whose agent lost the API connection: its transcript, and its rollout in the run's session dir."""
    a = _prepare(w, "access-list-cap", n=n, harness="codex", model="gpt-6.2-sol", time_limit_s=3600)
    at.finish(a)
    (a.run / "transcript.jsonl").write_text(
        json.dumps({"type": "thread.started", "thread_id": thread}) + "\n"
        + json.dumps({"type": "turn.failed", "error": {"message": "workspace routing discovery timed out"}}) + "\n")
    if rollout:
        d = at.codex_sessions_dir(a.run) / "2026" / "12" / "08"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"rollout-2026-12-08T10-26-47-{thread}.jsonl").write_text("{}\n")
    return a


def test_codex_resume_segment_continues_its_thread_with_the_time_left(env):
    w, calls = env
    a = _codex_first_segment(w)
    sessions = at.codex_sessions_dir(a.run)
    assert calls[0]["codex_sessions"] == sessions and calls[0]["append"] is False and "resume" not in calls[0]["cmd"]
    assert not sessions.is_relative_to(a.run)                    # the rollout names the account: never in the run dir
    res = json.loads((a.run / "result.json").read_text())
    res.update(exit=1, wall_s=1800)
    (a.run / "result.json").write_text(json.dumps(res))
    b = at.resume_prepare("access-list-cap", a.run, harness="codex", model="gpt-6.2-sol", time_limit_s=3600)
    assert b.session == THREAD and b.resume == 1 and b.timeout == 1800 and b.prompt == at.CODEX_RESUME_PROMPT.format(m=30)
    assert not (a.run / "hidden").exists() and b.hid.is_dir()   # hidden fixtures out of the agent's reach again
    at.finish(b)
    c = calls[1]
    assert c["cmd"] == ["codex", "exec", "resume", "--json", "--skip-git-repo-check", "-m", "gpt-6.2-sol",
                        "-c", 'model_reasoning_effort="medium"', THREAD, b.prompt]
    assert c["append"] is True and c["codex_sessions"] == sessions and c["cwd"] == str(a.run / "geth")
    r = json.loads((b.run / "result.json").read_text())
    assert r["resumes"] == 1 and r["time_limit_s"] == 3600 and r["wall_s"] >= 1800 and (b.run / "hidden").is_dir()


def test_codex_resume_needs_its_saved_session(env):
    w, _ = env
    a = _codex_first_segment(w, rollout=False)                    # the rollout never reached the session dir
    with pytest.raises(HarnessError, match="no codex session"):
        at.resume_prepare("access-list-cap", a.run, harness="codex")
    assert (a.run / "result.json").is_file() and (a.run / "hidden").is_dir()   # nothing touched: a fresh attempt instead
    b = _codex_first_segment(w, thread="--last", n=2000)          # not a thread id: never passed to codex
    assert at.codex_thread(b.run) is None
    c = _codex_first_segment(w, n=3000)
    assert at.codex_thread(c.run) == THREAD
    at.drop_codex_session(c.run)
    assert at.codex_thread(c.run) is None and not at.codex_sessions_dir(c.run).exists()


def _codex_caller(tmp_path, monkeypatch, first: dict):
    """run_attempt on a codex task whose first segment ends with `first` (result.json) after a lost connection; every
    later segment finishes. Returns (calls, naps, gated, run, state)."""
    w = tmp_path / "work"
    calls, naps, gated = [], [], []

    class P:
        async def wait(self): return 0

    async def fake_exec(*args, stdout=None, env=None, cwd=None, **kw):
        calls.append(args)
        d = Path(args[args.index("--run-dir") + 1])
        if len(calls) == 1:
            sd = at.codex_sessions_dir(d) / "2026" / "12" / "08"
            sd.mkdir(parents=True)
            (sd / f"rollout-x-{THREAD}.jsonl").write_text("{}\n")
            (d / "result.json").write_text(json.dumps(first))
            (d / "transcript.jsonl").write_text(
                json.dumps({"type": "thread.started", "thread_id": THREAD}) + "\n"
                + json.dumps({"type": "turn.failed", "error": {"message": "workspace routing discovery timed out"}}) + "\n")
        else:
            (d / "result.json").write_text(json.dumps({"exit": 0, "wall_s": 1500}))
            with open(d / "transcript.jsonl", "a") as f:
                f.write(json.dumps({"type": "turn.completed", "usage": {}}) + "\n")
        return P()

    async def nap(s): naps.append(s)

    async def gate(cmd, task): gated.append(task)

    async def docker_ready(*a, **k): return True
    monkeypatch.setattr(at, "WORK", w)
    monkeypatch.setattr(at.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(at.asyncio, "sleep", nap)
    monkeypatch.setattr(at, "wait_gate", gate)
    monkeypatch.setattr(at, "_docker_ready", docker_ready)
    st = at.State(tmp_path / "state.json")
    r = asyncio.run(at.run_attempt("access-list-cap", harness="codex", model="gpt-6.2-sol", state=st, sandbox="docker"))
    return calls, naps, gated, r, json.loads((tmp_path / "state.json").read_text())


def test_run_attempt_resumes_a_codex_attempt_the_api_connection_ended(tmp_path, monkeypatch):
    calls, naps, gated, r, st = _codex_caller(tmp_path, monkeypatch, {"exit": 1, "wall_s": 900})
    a1, a2 = calls
    assert a1[a1.index("--run-dir") + 1] == a2[a2.index("--run-dir") + 1] == str(r)   # the same run dir and workspace
    assert "--resume" not in a1 and "--resume" in a2
    assert naps == [at.CODEX_RESUME_WAIT_S] and len(gated) == 2   # after the outage, through the quota gate
    assert st["done"]["access-list-cap"] == str(r) and st["infra_retries"]["access-list-cap"] == 1
    assert not at.codex_sessions_dir(r).exists()                 # finished: nothing resumes it any more


def test_a_codex_attempt_cut_from_outside_starts_again_from_scratch(tmp_path, monkeypatch):
    calls, naps, gated, r, st = _codex_caller(tmp_path, monkeypatch, {"exit": None, "infra": "agent container stopped"})
    first = Path(calls[0][calls[0].index("--run-dir") + 1])
    assert str(r) != str(first) and not any("--resume" in a for a in calls)   # its hidden fixtures are gone: no resume
    assert naps == [60] and not at.codex_sessions_dir(first).exists()


def test_new_codex_session_prunes_the_dirs_nothing_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(at, "WORK", tmp_path / "work")
    root = tmp_path / "work" / "private" / at.CODEX_SESSIONS
    old, young = root / "old-run", root / "young-run"
    for d in (old, young):
        (d / "2026").mkdir(parents=True)
    t = time.time() - at.CODEX_SESSIONS_MAX_AGE_S - 60
    os.utime(old, (t, t))
    d = at.new_codex_session(Path("/x/runs/new-run"))
    assert d == root / "new-run" and d.is_dir() and young.is_dir() and not old.exists()
