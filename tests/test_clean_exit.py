"""Clean exits (issues #27, #15): a host crash, a VM restart or a killed process is infra, never a model failure.

Offline: Docker and the agent are stubbed. The strings are the ones of the 2026-11-19 incidents."""
import asyncio
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import eip_bench.runtime.attempt as at
from eip_bench import infra
from eip_bench.errors import HarnessError
from eip_bench.runtime import agent_sandbox as sb
from eip_bench.scorers import container as boxmod
from eip_bench.scorers.container import Result

ROOT = Path(__file__).resolve().parents[1]

NO_EXEC = "Error response from daemon: No such exec instance: 02d8f09e91fb4ca5480c2120c7844ec4391e2e89e15276672da411048bcfe904\n"
# 2026-11-19, missed-slot-basefee-decay: 1476 s of `go test`, cut by the VM restart; only `ok` lines in the output
ONLY_OK = ("?   \tgithub.com/ethereum/go-ethereum/cmd/blsync\t[no test files]\n"
           "ok  \tgithub.com/ethereum/go-ethereum/cmd/devp2p\t0.075s\n"
           "ok  \tgithub.com/ethereum/go-ethereum/cmd/geth\t94.525s\n"
           "ok  \tgithub.com/ethereum/go-ethereum/consensus/misc/eip1559\t0.611s\n")


# ------------------------------------------------------------------ the classification

@pytest.mark.parametrize("text", [
    NO_EXEC,
    "Cannot connect to the Docker daemon at unix:///Users/example/.colima/default/docker.sock. Is the docker daemon running?",
    "Error response from daemon: No such container: eipbench-score-0123456789ab",
    "Error response from daemon: container 3f2a9c1d7e5b is not running",
    "OCI runtime exec failed: exec failed: unable to start container process: error executing setns process",
    'error during connect: Post "http://%2FUsers%2Fexample%2F.colima%2Fdefault%2Fdocker.sock/v1.47/exec/x/start": EOF',
])
def test_docker_daemon_errors_are_infra(text):
    assert infra.docker_error(text) and infra.classify_failure("ok  \tx\t1s\n" + text, "go").startswith("docker error")


@pytest.mark.parametrize("text,kind", [
    ("ok  \tgithub.com/ethereum/go-ethereum/core\t12.1s\nsignal: killed\nFAIL\tgithub.com/ethereum/go-ethereum/eth\t300.2s\n", "go"),
    ("xargs: go: terminated by signal 9\n", "go"),
    ("error: test failed, to rerun pass `-p reth-evm --lib`\n\nCaused by:\n  process didn't exit successfully: "
     "`/opt/target/debug/deps/reth_evm-1a2b` (signal: 9, SIGKILL: kill)\n", "cargo"),
    ("Nethermind.Blockchain.Test: exit code 137 with 0 failed test lines", "dotnet"),
    ('{"State": {"OOMKilled": true}}', None),
])
def test_killed_processes_are_infra(text, kind):
    assert infra.classify_failure(text, kind).startswith("process killed")


def test_a_failed_run_with_no_failing_test_is_infra_but_real_failures_stay():
    assert "no failing test" in infra.classify_failure(ONLY_OK, "go")
    assert "no failing test" in infra.classify_failure("", "go")
    for real in ("--- FAIL: TestFoo (0.01s)\n    foo_test.go:12: got 1 want 2\nFAIL\nFAIL\tgithub.com/x/core\t1.2s\n",
                 "panic: runtime error: index out of range [3] with length 3\n\ngoroutine 7 [running]:\n",
                 "# github.com/ethereum/go-ethereum/core/vm\ncore/vm/eips.go:41:2: undefined: params.BenchFork\n",
                 "panic: test timed out after 8m0s\n"):
        assert infra.classify_failure(ONLY_OK + real, "go") is None, real
    assert infra.classify_failure("test result: ok. 3 passed\n", "cargo")
    assert infra.classify_failure("test evm::x ... FAILED\n\nfailures:\n", "cargo") is None
    assert infra.classify_failure("error[E0425]: cannot find value `x` in this scope\n", "cargo") is None
    assert infra.classify_failure("thread 'main' panicked at src/lib.rs:3:5:\n", "cargo") is None
    assert infra.classify_failure("  failed Nethermind.Evm.Test.Foo (12ms)\n", "dotnet") is None
    assert infra.classify_failure("Foo.cs(1,2): error CS0103: The name 'x' does not exist\n", "dotnet") is None
    assert infra.classify_failure("Stack overflow.\n   at Nethermind.Evm.X()\n", "dotnet") is None
    assert infra.classify_failure("Passed!  - Failed: 0, Passed: 12\n", "dotnet")
    assert infra.classify_failure(ONLY_OK, None) is None      # no kind: only positive evidence counts


@pytest.mark.parametrize("text,kind", [
    # a test that fails and logs its child's exit status: the failing test is the evidence, not the 137
    ("--- FAIL: TestNodeRestart (3.10s)\n    node_test.go:88: node exited: exit status 137\nFAIL\n"
     "FAIL\tgithub.com/ethereum/go-ethereum/node\t3.4s\n", "go"),
    # candidate output that prints a daemon error
    ("--- FAIL: TestPeer (0.20s)\n    peer_test.go:31: Error response from daemon: boom\nFAIL\n", "go"),
    (ONLY_OK + "panic: runtime error: index out of range [3] with length 3\n\ngoroutine 7 [running]:\nsignal: killed\n", "go"),
    ("core/vm/eips.go:41:2: undefined: params.BenchFork\nxargs: go: terminated by signal 9\n", "go"),
    ("test evm::tests::x ... FAILED\n\nfailures:\n\n---- evm::tests::x stdout ----\nchild: exit status 137\n", "cargo"),
    ("thread 'main' panicked at crates/evm/src/lib.rs:3:5:\nError response from daemon: No such container: x\n", "cargo"),
    ("error[E0425]: cannot find value `x` in this scope\n --> src/lib.rs:3:5\n\nerror: could not compile `x` (lib)\n\n"
     "Caused by:\n  process didn't exit successfully: `rustc --crate-name y` (signal: 9, SIGKILL: kill)\n", "cargo"),
    ("Foo.cs(1,2): error CS0103: The name 'x' does not exist\nNethermind.Evm: exit code 137\n", "dotnet"),
    ("  Failed Nethermind.Evm.Test.Foo [12 ms]\n  Error Message:\n   Error response from daemon: x\n", "dotnet"),
])
def test_explicit_candidate_evidence_outweighs_infra_evidence(text, kind):
    """A named failing test, a panic or a compile error is the candidate's even when the output also carries a
    daemon error or a killed process (a child the test ran, another package's binary, text the candidate printed)."""
    assert infra.infra_evidence(text) and infra.explicit_failure(text, kind)
    assert infra.classify_failure(text, kind) is None


@pytest.mark.parametrize("text,kind", [
    ("panic: test timed out after 8m0s\nrunning tests:\n\tTestSync (8m0s)\nsignal: killed\n", "go"),   # a starved host
    (ONLY_OK + "signal: killed\nFAIL\tgithub.com/ethereum/go-ethereum/eth\t300.2s\n", "go"),
    ("ok  \tx\t1s\n" + NO_EXEC, "go"),
    ("error: could not compile `reth-evm` (lib)\n\nCaused by:\n  process didn't exit successfully: "
     "`rustc --crate-name reth_evm` (signal: 9, SIGKILL: kill)\n", "cargo"),
    ("Failed to start the test host: exit code 137\n", "dotnet"),
])
def test_infra_evidence_without_explicit_evidence_stays_infra(text, kind):
    assert not infra.explicit_failure(text, kind) and infra.classify_failure(text, kind)


# ------------------------------------------------------------------ the scoring container

def test_box_sh_raises_when_the_container_died(monkeypatch):
    async def run(*a, **k):
        return Result(137, "ok  \tx\t1s\n", "")
    monkeypatch.setattr(boxmod, "_run", run)
    monkeypatch.setattr(boxmod, "container_problem", lambda name: f"container {name} is gone: No such object")
    with pytest.raises(HarnessError, match="is gone"):
        asyncio.run(boxmod.Box().sh("go test ./..."))
    monkeypatch.setattr(boxmod, "container_problem", lambda name: None)   # alive: the command's own failure stands
    assert asyncio.run(boxmod.Box().sh("go test ./...")).rc == 137

    async def daemon(*a, **k):
        return Result(1, "", NO_EXEC)
    monkeypatch.setattr(boxmod, "_run", daemon)
    with pytest.raises(HarnessError, match="No such exec instance"):
        asyncio.run(boxmod.Box().sh("go build ./cmd/geth"))


# ------------------------------------------------------------------ the agent side

def test_agent_container_that_vanished_is_noted(monkeypatch):
    monkeypatch.setattr(sb, "auth_env", lambda h, environ=None, model=None: {"ANTHROPIC_API_KEY": "k"})
    calls = []

    def docker(*a, **k):
        calls.append(a)
        return subprocess.CompletedProcess(a, 1, "", "Error: No such object")   # inspect fails: the container is gone
    monkeypatch.setattr(sb, "_docker", docker)
    c = sb.AgentContainer("run-x", [], harness="claude")
    c.started = True
    c.remove()
    assert c.died and "disappeared" in c.died and any(e.startswith("container_died") for e in c.events)
    c2 = sb.AgentContainer("run-y", [], harness="claude")
    c2.remove()                                    # never started (or already removed): nothing to note
    assert c2.died is None


@pytest.mark.parametrize("rc,out,cut", [(137, "", True), (-9, "", True), (143, "", True), (1, NO_EXEC, True),
                                        (1, "plain failure", False), (0, NO_EXEC, False), (124, "", False)])
def test_exec_failure(rc, out, cut):
    assert bool(sb.exec_failure(rc, out)) is cut


@pytest.mark.parametrize("harness,cmd", [
    ("claude", ["claude", "-p", "--output-format", "stream-json", "--verbose", "--", "x"]),
    ("codex", ["codex", "exec", "x"]),
])
def test_container_run_whose_container_died_is_infra(monkeypatch, tmp_path, harness, cmd):
    monkeypatch.setattr(sb, "auth_env", lambda h, environ=None, model=None: {"ANTHROPIC_API_KEY": "k"} if h == "claude" else {"OPENAI_API_KEY": "k"})
    monkeypatch.setattr(sb, "CODEX_AUTH", tmp_path / "none.json")
    monkeypatch.setattr(sb.AgentContainer, "start", lambda self: setattr(self, "started", True) or self)
    monkeypatch.setattr(sb, "_docker", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "No such object"))
    monkeypatch.setattr(sb, "image_info", lambda img=None: {})

    def run(argv, stdout=None, **k):
        stdout.write('{"type":"system","subtype":"init"}\n' + NO_EXEC)
        return subprocess.CompletedProcess(argv, 1)
    monkeypatch.setattr(sb.subprocess, "run", run)
    rc, extra = sb.run_in_container(harness, cmd, tmp_path, [tmp_path], tmp_path / "t.jsonl", 60, "run-z")
    assert rc == 1 and "disappeared" in extra["infra"]

    # Alive container, but `docker exec` itself failed (daemon error in non-JSON tail of transcript)
    monkeypatch.setattr(sb, "_docker", lambda *a, **k: subprocess.CompletedProcess(a, 0, '{"Running": true}', ""))
    rc2, extra2 = sb.run_in_container(harness, cmd, tmp_path, [tmp_path], tmp_path / "t2.jsonl", 60, "run-z2")
    assert rc2 == 1 and "No such exec instance" in extra2["infra"]


# ------------------------------------------------------------------ the attempt process and its caller

@pytest.fixture
def work(tmp_path, monkeypatch):
    w = tmp_path / "work"
    monkeypatch.setattr(at, "WORK", w)
    monkeypatch.setenv("EIPBENCH_AGENT_SANDBOX", "host")
    import eip_bench.runtime.preflight as pf
    monkeypatch.setattr(pf, "pin_go", lambda: None)
    return w


@pytest.mark.parametrize("exc,code,why", [
    (at.AttemptCut("agent container disappeared", 1, {"agent_sandbox": {"mode": "docker"}}, 58.0), 75, "disappeared"),
    (SystemExit(143), 143, "SIGTERM"),
    (sb.SandboxError("agent proxy failed to start: Cannot connect to the Docker daemon"), 75, "Cannot connect"),
])
def test_attempt_cut_writes_an_infra_result(work, monkeypatch, exc, code, why):
    run = work / "runs" / "r1"
    hid = work / "private" / "hidden" / "r1"
    hid.mkdir(parents=True)

    def prepare(task, run_dir, **kw):
        run_dir.mkdir(parents=True)
        return SimpleNamespace(timeout=3600, layers=("el",))

    def finish(a):
        raise exc
    monkeypatch.setattr(at, "prepare", prepare)
    monkeypatch.setattr(at, "finish", finish)
    with pytest.raises(SystemExit) as e:
        at.main(["access-list-cap", "--run-dir", str(run), "--harness", "claude", "--sandbox", "host"])
    assert e.value.code == code
    r = json.loads((run / "result.json").read_text())
    assert why in r["infra"] and not hid.exists()
    assert at.agent_infra_failure(run).startswith("cut from outside")


def test_a_harness_bug_still_crashes_without_a_result(work, monkeypatch):
    def prepare(task, run_dir, **kw):
        run_dir.mkdir(parents=True)
        raise KeyError("bug")
    monkeypatch.setattr(at, "prepare", prepare)
    with pytest.raises(KeyError):
        at.main(["access-list-cap", "--run-dir", str(work / "runs" / "r2"), "--harness", "claude", "--sandbox", "host"])
    assert not (work / "runs" / "r2" / "result.json").exists()


def test_finish_raises_attempt_cut(monkeypatch, tmp_path):
    monkeypatch.setattr(at, "run_agent", lambda a: (1, {"infra": "agent container disappeared", "agent_sandbox": {}}, 61.0))
    with pytest.raises(at.AttemptCut, match="disappeared") as e:
        at.finish(SimpleNamespace(run=tmp_path, harness="claude", model=None, prompt="p", resume=0, task_prompt=None))
    assert e.value.rc == 1 and e.value.wall == 61.0 and not (tmp_path / "result.json").exists()


def _fake_attempts(monkeypatch, tmp_path, results):
    w = tmp_path / "work"
    calls = []

    class P:
        async def wait(self): return 0

    async def fake_exec(*args, **kw):
        d = Path(args[args.index("--run-dir") + 1])
        (d / "result.json").write_text(json.dumps(results[len(calls)]))
        calls.append(args)
        return P()

    async def no_sleep(_): return None

    async def ready(*a, **k): return True
    monkeypatch.setattr(at, "WORK", w)
    monkeypatch.setattr(at.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(at.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(at, "_docker_ready", ready)
    return calls


def test_an_infra_attempt_is_retried_and_never_checkpointed(tmp_path, monkeypatch):
    calls = _fake_attempts(monkeypatch, tmp_path, [{"exit": 1, "infra": "agent container disappeared"}, {"exit": 0}])
    st = at.State(tmp_path / "state.json")
    run = asyncio.run(at.run_attempt("access-list-cap", harness="claude", model="m", state=st, label="lab"))
    assert len(calls) == 2 and st.d["done"]["access-list-cap"] == str(run)
    assert st.d["abandoned"][0]["reason"].startswith("infra: cut from outside") and st.d["infra_retries"]
    assert calls[0][calls[0].index("--label") + 1] == "lab"              # external runners match attempts by --label
    calls = _fake_attempts(monkeypatch, tmp_path / "b", [{"exit": 1, "infra": "docker error"}] * 3)
    st = at.State(tmp_path / "b" / "state.json")
    with pytest.raises(HarnessError, match="infra"):
        asyncio.run(at.run_attempt("access-list-cap", harness="claude", model="m", state=st, max_infra_retries=2))
    assert len(calls) == 3 and not st.d["done"]


def test_a_checkpointed_agent_infra_failure_is_attempted_again(tmp_path, monkeypatch):
    """H6 (#317): a checkpointed run that the harness reads as an agent infra failure now (checkpointed before it knew
    the error) is not reused: a new attempt replaces it, as it would replace one that ends so now. Any other finished
    run is reused, whatever it scored."""
    calls = _fake_attempts(monkeypatch, tmp_path, [{"exit": 0}])
    prev = tmp_path / "prev"
    prev.mkdir()
    (prev / "result.json").write_text(json.dumps({"exit": 1, "infra": "agent container disappeared"}))
    st = at.State(tmp_path / "state.json")
    st.update(lambda d: d["done"].update({"access-list-cap": str(prev)}))
    run = asyncio.run(at.run_attempt("access-list-cap", harness="claude", model="m", state=st))
    assert len(calls) == 1 and run != prev and st.d["done"]["access-list-cap"] == str(run)
    (prev / "result.json").write_text(json.dumps({"exit": 1, "timed_out": True}))   # a model outcome
    st.update(lambda d: d["done"].update({"access-list-cap": str(prev)}))
    assert asyncio.run(at.run_attempt("access-list-cap", harness="claude", model="m", state=st)) == prev
    assert len(calls) == 1


def test_drain_starts_no_new_attempt(tmp_path, monkeypatch):
    calls = _fake_attempts(monkeypatch, tmp_path, [{"exit": 0}])
    monkeypatch.setattr(at, "_DRAINING", False)
    at.request_drain()
    with pytest.raises(HarnessError, match="draining"):
        asyncio.run(at.run_attempt("access-list-cap", harness="claude", model="m", state=at.State(None)))
    assert not calls and at.draining()


def test_cancelled_attempt_is_recorded_as_abandoned(tmp_path, monkeypatch):
    w = tmp_path / "work"
    monkeypatch.setattr(at, "WORK", w)
    stopped = []

    class P:
        pid = 1
        returncode = None

        async def wait(self):
            await asyncio.sleep(3600)

    async def fake_exec(*a, **k): return P()

    async def stop(p, run, sandbox): stopped.append(run)
    monkeypatch.setattr(at.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(at, "_stop_attempt", stop)
    st = at.State(tmp_path / "state.json")

    async def main():
        t = asyncio.ensure_future(at.run_attempt("access-list-cap", harness="claude", model="m", state=st))
        await asyncio.sleep(0.2)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    asyncio.run(main())
    assert stopped and st.d["abandoned"][0]["reason"] == "infra: harness stopped mid-attempt" and not st.d["done"]


# ------------------------------------------------------------------ eip_bench run: SIGTERM / SIGUSR1

def test_run_exit_codes(monkeypatch):
    import eip_bench.__main__ as m
    monkeypatch.setattr(m, "_STOPPED", False)
    monkeypatch.setattr(at, "_DRAINING", False)
    assert m._exit_code([]) == 0
    at.request_drain()
    assert m._exit_code([]) == m.EXIT_DRAINED == 75
    monkeypatch.setattr(m, "_STOPPED", True)
    assert m._exit_code([]) == m.EXIT_STOPPED == 143


def test_cleanup_survives_anyio_cancellation():
    """Inspect cancels samples through anyio task groups, which re-deliver the cancellation at every await: the cleanup
    of a cancelled attempt / worker must still run to its end (2026-11-19: it was dropped, the container left)."""
    import anyio

    from eip_bench.runtime.lifecycle import finish_anyway
    done = []

    async def cleanup():
        for _ in range(5):
            await asyncio.sleep(0.01)
        done.append(1)
        return "ok"

    async def sample():
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            assert await finish_anyway(cleanup()) == "ok"
            raise

    async def main():
        async with anyio.create_task_group() as tg:
            tg.start_soon(sample)
            await asyncio.sleep(0.05)
            tg.cancel_scope.cancel()
    anyio.run(main)
    assert done == [1]


def test_a_codex_connection_failure_is_infra_not_a_model_outcome(tmp_path):
    """codex exec loses the OpenAI connection mid-run: five reconnects, turn.failed, exit 1 (2026-12-02, every host at
    once). The caller retries it like a usage limit; a run whose model ended its turn itself (turn.completed) is not."""
    run = tmp_path / "r"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"exit": 1, "wall_s": 233}))
    events = [{"type": "item.completed", "item": {"type": "agent_message", "text": "I'll read the specification first."}},
              *({"type": "error", "message": f"Reconnecting... {i}/5 (workspace routing discovery timed out)"}
                for i in range(1, 6)),
              {"type": "turn.failed", "error": {"message": "workspace routing discovery timed out"}}]
    (run / "transcript.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    assert at.agent_infra_failure(run) == "workspace routing discovery timed out"
    (run / "transcript.jsonl").write_text(json.dumps({"type": "turn.completed", "usage": {}}) + "\n")
    assert at.agent_infra_failure(run) is None


def test_a_codex_usage_limit_is_infra_whatever_the_apostrophe(tmp_path):
    """codex writes "You’ve hit your usage limit" with a curly apostrophe (2026-12-03: 17 Large attempts died on it and
    were checkpointed as model outcomes because INFRA_RE only knew "You've")."""
    run = tmp_path / "r"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"exit": 1, "wall_s": 4}))
    msg = "You\u2019ve hit your usage limit. Visit https://chatgpt.com/settings/usage to purchase more credits or try again at Dec 9th, 2026 4:42 AM."
    (run / "transcript.jsonl").write_text(json.dumps({"type": "turn.failed", "error": {"message": msg}}) + "\n")
    assert at.agent_infra_failure(run)


def test_a_codex_spend_cap_is_an_account_limit(tmp_path):
    """2026-12-10 18:03: the active ChatGPT login, a workspace seat, hit the spend cap its workspace owner set; 257
    codex attempts died on it in seconds (exit 1) and were checkpointed as model outcomes, because INFRA_RE knew "spend
    limit" and "You've hit your ... limit" but not "You hit your spend cap"."""
    run = tmp_path / "r"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"harness": "codex", "exit": 1, "wall_s": 5}))
    msg = ("You hit your spend cap set by the owner of your workspace. Ask an owner to increase your spend cap to "
           "continue.")
    (run / "transcript.jsonl").write_text("".join(json.dumps(e) + "\n" for e in [
        {"type": "thread.started", "thread_id": "019b0a6e-5c1d-7f42-9e3a-2b8c4d6f0a1e"}, {"type": "turn.started"},
        {"type": "error", "message": msg}, {"type": "turn.failed", "error": {"message": msg}}]))
    why = at.agent_infra_failure(run)
    assert why == "You hit your spend cap"   # the reason logged: "agent ended with 'You hit your spend cap'"
    assert at.RESUMABLE_RE.search(why)       # an account limit like the usage limits (Claude: resumed on another sub)
    (run / "transcript.jsonl").write_text(json.dumps({"type": "turn.completed", "usage": {}}) + "\n")
    assert at.agent_infra_failure(run) is None


def test_a_codex_login_that_cannot_refresh_is_infra(tmp_path):
    """2026-12-03 14:0x: the codex ChatGPT login expired; the agent containers' copies of auth.json raced to refresh it
    and 5 Large attempts ended on "refresh token was already used", then were checkpointed as model outcomes."""
    run = tmp_path / "r"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"exit": 1, "wall_s": 9}))
    msg = ("Your access token could not be refreshed because your refresh token was already used. Please log out and "
           "sign in again.")
    (run / "transcript.jsonl").write_text(json.dumps({"type": "turn.failed", "error": {"message": msg}}) + "\n")
    assert at.agent_infra_failure(run)


def _events(run, *events, raw=""):
    (run / "transcript.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events) + raw)


# a Claude Code tool result and a codex command output that name a rate limit and a 429 of their own
READ_RATE_LIMIT = {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content":
                   "p2p/server.go:88: // rate_limit_error: a peer over its HTTP 429 budget is dropped"}]}}
CURL_429 = {"type": "item.completed", "item": {"type": "command_execution", "command": "curl -si localhost:8545",
            "aggregated_output": "HTTP/1.1 429 Too Many Requests\nusage_limit reached for this key\n", "exit_code": 0,
            "status": "completed"}}


def test_tool_output_is_never_read_as_the_clis_api_error(tmp_path):
    """agent_infra_failure reads the error the CLI itself ended on (transcript.final_error), not the transcript's last
    6,000 characters: tool output there (a file the agent read, a command's log) can name a rate limit or a 429."""
    run = tmp_path / "r"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"harness": "claude", "exit": 1, "wall_s": 900}))
    _events(run, READ_RATE_LIMIT, {"type": "result", "subtype": "error_max_turns", "is_error": True, "result": ""})
    assert at.agent_infra_failure(run) is None
    _events(run, READ_RATE_LIMIT, {"type": "result", "subtype": "success", "is_error": True,
                                   "result": 'API Error: 429 {"type":"error","error":{"type":"rate_limit_error"}}'})
    assert at.agent_infra_failure(run) == "rate_limit"
    (run / "result.json").write_text(json.dumps({"harness": "codex", "exit": 1, "wall_s": 900}))
    ctx = "Codex ran out of room in the model's context window. Start a new thread or clear earlier history."
    _events(run, CURL_429, {"type": "turn.failed", "error": {"message": ctx}})
    assert at.agent_infra_failure(run) is None
    _events(run, CURL_429, {"type": "turn.failed", "error": {"message": ctx}},
            raw="ERROR: unexpected status 503 Service Unavailable\n")      # the CLI's own stderr line
    assert at.agent_infra_failure(run) == "unexpected status 503"


def test_final_error_is_the_last_events_error_and_the_clis_own_lines(tmp_path):
    from eip_bench.runtime import transcript as T
    t = tmp_path / "transcript.jsonl"
    assert T.final_error(t) == ""                                              # no transcript
    t.write_text("".join(json.dumps(e) + "\n" for e in [
        {"type": "error", "message": "Reconnecting... 1/5"}, CURL_429,
        {"type": "turn.failed", "error": {"message": "stream disconnected before completion"}},
        {"type": "result", "subtype": T.FINAL_SUBTYPE, "harness": "codex", "result": "done"}]) + "Error: exit 1\n")
    got = T.final_error(t)
    assert got.startswith('{"message": "stream disconnected before completion"}') and got.endswith("\nError: exit 1")
    assert "Reconnecting" not in got and "429" not in got and "done" not in got
    t.write_text(json.dumps({"error": {"type": "rate_limit_error", "message": "Number of requests over the limit"}}) + "\n")
    assert "rate_limit_error" in T.final_error(t)
    t.write_text(json.dumps(CURL_429) + "\n")
    assert T.final_error(t) == ""


# ------------------------------------------------------------------ the limit a run ended on, past bookkeeping events

# 2026-12-14, studio, post-quantum-fri-das (Claude Haiku 5.5, reth + Prysm): the run ended at 642 s on "You've hit your
# org's monthly spend limit" (a failed result: is_error, api_error usage_limit_reached, HTTP 429), then Claude Code wrote
# five results of background-task notifications that never ran (8.5 KB). The transcript's last 12 events, ids and paths
# replaced.
SPEND_LIMIT_TAIL = ROOT / "tests" / "fixtures" / "claude_spend_limit_tail.jsonl"
SPEND_LIMIT = "You've hit your org's monthly spend limit"


def _claude_run(tmp_path, events=None, text=None, exit_code=1):
    run = tmp_path / "r"
    run.mkdir(exist_ok=True)
    (run / "result.json").write_text(json.dumps({"harness": "claude", "exit": exit_code, "wall_s": 642}))
    (run / "transcript.jsonl").write_text(text if text is not None else "".join(json.dumps(e) + "\n" for e in events))
    return run


def _noop_result(i):
    """A queued background-task notification drained after the run stopped: no turn ran (num_turns 0, no result)."""
    return {"type": "result", "subtype": "success", "is_error": False, "num_turns": 0, "duration_api_ms": 0,
            "result": "", "stop_reason": None, "result_index": i, "origin": {"kind": "task-notification"},
            "subagent_stats": {"refused": {"depth_limit": 0, "concurrency_limit": 0, "budget": 0}},
            "session_id": "00000000-0000-4000-8000-000000000000"}


LIMIT_RESULT = {"type": "result", "subtype": "success", "is_error": True, "num_turns": 1, "terminal_reason": "api_error",
                "api_error_status": 429, "api_error": "usage_limit_reached",
                "result": SPEND_LIMIT + " · ask your admin to raise it · your 5-hour limit resets 8:50pm (UTC)"}
DONE_RESULT = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 52, "terminal_reason": "completed",
               "api_error_status": None, "result": "All done.\nCOMPLETE"}
SUBAGENT_LIMIT = [   # a background subagent that ended on the limit: its API-error message, then the task's failure
    {"type": "assistant", "parent_tool_use_id": "toolu_1", "error": "rate_limit", "is_api_error_message": True,
     "api_error": "usage_limit_reached", "message": {"model": "<synthetic>", "content": [{"type": "text",
                                                                                          "text": SPEND_LIMIT}]}},
    {"type": "system", "subtype": "task_updated", "patch": {"status": "failed", "error": "Agent terminated early due "
                                                                                          "to an API error: " + SPEND_LIMIT}},
    {"type": "system", "subtype": "task_notification", "status": "failed", "summary": SPEND_LIMIT}]


def test_the_2026_12_14_spend_limit_is_found_past_8_kb_of_notifications(tmp_path):
    """The incident: the error is followed by 8.5 KB of results of notifications that never ran, so the check that read
    the transcript's last 6,000 characters found nothing and the attempt was scored as the model's work. The error the
    run ended on is the last failed result, however much bookkeeping follows it: the attempt resumes on another sub."""
    from eip_bench.runtime import transcript as T
    text = SPEND_LIMIT_TAIL.read_text()
    lines = text.splitlines()
    i = max(n for n, ln in enumerate(lines) if json.loads(ln).get("is_error"))
    assert len("\n".join(lines[i + 1:]).encode()) > 8000                       # the 5 results after the error
    assert all(json.loads(ln)["num_turns"] == 0 for ln in lines[i + 1:])
    assert not at.INFRA_RE.search(text[-6000:])                                # the old check's window: nothing
    run = _claude_run(tmp_path, text=text)
    final = T.final_error(run / "transcript.jsonl")
    assert final.startswith(SPEND_LIMIT) and "usage_limit_reached" in final and "HTTP 429" in final
    why = at.agent_infra_failure(run)
    assert why == SPEND_LIMIT and at.RESUMABLE_RE.search(why)


@pytest.mark.parametrize("trailing", [0, 5, 200, 2000])
def test_a_limit_is_found_whatever_bookkeeping_follows_it(tmp_path, trailing):
    """Drained notifications, task and quota events and harness lines after the failed result: never read, never in
    the way (no fixed tail, however many follow it)."""
    after = []
    for i in range(trailing):
        after += [{"type": "system", "subtype": "task_notification", "status": "completed", "summary": "ok"},
                  {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed"}},
                  {"type": "command_lifecycle", "state": "completed"}, _noop_result(i + 2)]
    run = _claude_run(tmp_path, [*SUBAGENT_LIMIT, DONE_RESULT, LIMIT_RESULT, *after])
    why = at.agent_infra_failure(run)
    assert why == SPEND_LIMIT and at.RESUMABLE_RE.search(why)


def test_the_api_error_message_the_cli_wrote_last_is_the_limit(tmp_path):
    """No result after it (the CLI stopped there): the API-error assistant message of the main thread is the event the
    run ended on, its text and kind are read."""
    from eip_bench.runtime import transcript as T
    msg = {**SUBAGENT_LIMIT[0], "parent_tool_use_id": None}
    run = _claude_run(tmp_path, [DONE_RESULT, msg, {"type": "system", "subtype": "background_tasks_changed"}])
    assert at.agent_infra_failure(run) == "rate_limit"
    final = T.final_error(run / "transcript.jsonl")
    assert SPEND_LIMIT in final and "usage_limit_reached" in final


def test_a_run_that_ended_by_itself_is_never_a_limit(tmp_path):
    """The model's own outcome stays the model's, whatever a subagent hit before it or whatever bookkeeping follows:
    the main thread finished (a completed result), or stopped on an error of its own (max turns). Exit 0 is never
    read at all."""
    from eip_bench.runtime import transcript as T
    trailing = [{"type": "system", "subtype": "task_notification", "status": "completed", "summary": "rate_limit"},
                {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected"}}, _noop_result(1), _noop_result(2)]
    for exit_code in (0, 1):
        run = _claude_run(tmp_path, [*SUBAGENT_LIMIT, DONE_RESULT, *trailing], exit_code=exit_code)
        assert at.agent_infra_failure(run) is None
        assert T.final_error(run / "transcript.jsonl") == ""
    max_turns = {"type": "result", "subtype": "error_max_turns", "is_error": True, "num_turns": 80, "result": ""}
    run = _claude_run(tmp_path, [*SUBAGENT_LIMIT, max_turns, *trailing])
    assert at.agent_infra_failure(run) is None
    assert T.final_error(run / "transcript.jsonl") == "error_max_turns"
    # the tool output and the subagent's failure before the main thread's last result are never read
    run = _claude_run(tmp_path, [READ_RATE_LIMIT, *SUBAGENT_LIMIT, {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "Agent failed: " + SPEND_LIMIT}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "The subagent hit a limit; I finished "
                                                                             "the work myself.\nCOMPLETE"}]}},
        {"type": "result", "subtype": "success", "is_error": False, "num_turns": 9, "terminal_reason": "completed",
         "result": "The subagent hit a limit; I finished the work myself.\nCOMPLETE"}])
    assert at.agent_infra_failure(run) is None


@pytest.mark.parametrize("text,why", [
    (SPEND_LIMIT + " · ask your admin to raise it", SPEND_LIMIT),
    ("You’ve hit your org’s monthly spend limit", "You’ve hit your org’s monthly spend limit"),
    ("You've reached your organization's monthly usage limit.", "You've reached your organization's monthly usage limit"),
    ("You've reached your Fable limit. Switch to another model to continue.", "You've reached your Fable limit"),
    ("You've hit your usage limit. Visit https://chatgpt.com/settings/usage", "You've hit your usage limit"),
])
def test_hit_your_limit_with_words_between_is_an_account_limit(text, why):
    m = at.INFRA_RE.search(text)
    assert m and m.group(0) == why and at.RESUMABLE_RE.search(m.group(0))


@pytest.mark.parametrize("text", ["the rate limiter has a limit of 5", "hit the block gas limit",
                                  "Context limit reached", "error_max_turns"])
def test_other_limits_are_not_account_limits(text):
    assert not at.INFRA_RE.search(text) and not at.RESUMABLE_RE.search(text)


def test_lines_from_end_reads_every_line_backwards(tmp_path):
    """The reverse reader (final_error's) gives the lines of splitlines(), last first, whatever the block size: lines
    longer than a block, multibyte characters across blocks, CRLF, no final newline."""
    from eip_bench.runtime import transcript as T
    t = tmp_path / "t.jsonl"
    for text in ["", "\n", "a", "a\n", "a\n\nb\n", "x" * 50 + "\n" + "é€" * 9 + "\r\n" + '{"k": "ü"}\nlast',
                 "".join(json.dumps({"i": i, "s": "€" * i}) + "\n" for i in range(40))]:
        t.write_bytes(text.encode())
        want = [ln.rstrip("\r") for ln in text.split("\n")] if text else []
        want = want[:-1] if text.endswith("\n") else want
        assert want == [ln.rstrip("\r") for ln in text.replace("\r\n", "\n").splitlines()]
        for block in (1, 3, 7, 64, 1 << 16):
            assert list(T._lines_from_end(t, block)) == want[::-1], (text[:20], block)
