"""The agent container's limits (issue #322): one limit for every agent (config.AGENT_LIMITS), the same for every
client, client pair, layer, bucket, task and model. No task.yaml may set its own. An environment override is refused in
strict mode, the default, and applied and recorded with strict mode off, and result.json records the limits that
applied (agent_sandbox)."""
import types

import pytest
import yaml

from eip_bench import clients as C
from eip_bench import config
from eip_bench.runtime import agent_sandbox as sb
from eip_bench.runtime import attempt as at
from eip_bench.runtime import preflight as pf
from eip_bench.runtime.provenance import STRICT_ENV, STRICT_OFF_HINT

EL_TASK, CL_TASK, X_TASK = "access-list-cap", "attester-seed-lookback", "payload-stipend"
REPO = {"cpus": "8", "memory": "56g"}


def test_one_limit_for_every_agent():
    """The owner's choice (#322): the highest limit a per-client table gave any agent (Nethermind + Lighthouse on a CL
    or cross-layer task), for every agent."""
    assert config.AGENT_LIMITS == REPO
    lim = sb.attempt_limits()
    assert (lim.cpus, lim.memory, lim.pids, lim.env) == ("8", "56g", 4096, None) and lim == sb.Limits()
    assert lim.record() == {"cpus": "8", "memory": "56g", "pids": 4096, "limits_repo": REPO}
    assert all(config.limit_value(k, v) for k, v in REPO.items())


def test_a_task_yaml_that_sets_agent_limits_is_refused(monkeypatch):
    """task.yaml agent_cpus / agent_memory are no longer read: a task.yaml that still sets one fails every caller."""
    for cfg, keys in (({"layers": ["el"], "agent_cpus": 8}, "agent_cpus"),
                      ({"agent_cpus": 8, "agent_memory": "24g"}, "agent_cpus and agent_memory")):
        monkeypatch.setattr(config, "_task_yaml", lambda path, cfg=cfg: cfg)
        with pytest.raises(ValueError, match=f"{EL_TASK}: task.yaml sets {keys}, which no task may set"):
            config.task_config(EL_TASK)
        with pytest.raises(ValueError, match="no task may set"):
            config.task_layers(EL_TASK)


def test_no_task_sets_agent_limits():
    for task in config.all_tasks():
        raw = yaml.safe_load((config.task_dir(task) / "task.yaml").read_text()) or {}
        assert not set(config.RETIRED_TASK_YAML) & set(raw), task
        config.task_config(task)


def test_an_env_override_applies_and_is_recorded_with_strict_mode_off(monkeypatch):
    monkeypatch.setenv(STRICT_ENV, "0")
    monkeypatch.setenv(sb.CPUS_ENV, "4")
    lim = sb.attempt_limits()
    assert lim.record() == {"cpus": "4", "memory": "56g", "pids": 4096, "limits_repo": REPO,
                            "limits_env": {"cpus": "4"}}
    monkeypatch.setenv(sb.MEMORY_ENV, "48g")
    assert sb.attempt_limits().env == {"cpus": "4", "memory": "48g"}


@pytest.mark.strict_mode
def test_an_env_value_equal_to_the_repo_value_is_no_override(monkeypatch):
    monkeypatch.delenv(STRICT_ENV, raising=False)            # strict mode is the default
    monkeypatch.setenv(sb.CPUS_ENV, "8.0")
    monkeypatch.setenv(sb.MEMORY_ENV, "56GiB")
    lim = sb.attempt_limits()
    assert (lim.cpus, lim.memory, lim.env) == ("8", "56g", None) and "limits_env" not in lim.record()


@pytest.mark.strict_mode
def test_strict_mode_refuses_an_env_override(monkeypatch):
    monkeypatch.delenv(STRICT_ENV, raising=False)            # strict mode is the default
    monkeypatch.setenv(sb.MEMORY_ENV, "16g")
    with pytest.raises(sb.SandboxError) as e:
        sb.attempt_limits()
    assert str(e.value).startswith(f"strict mode: refusing {sb.MEMORY_ENV}=16g: every agent gets 8 CPUs and 56g")
    assert STRICT_OFF_HINT in str(e.value)


@pytest.mark.parametrize("var,value", [(sb.CPUS_ENV, "two"), (sb.CPUS_ENV, "0"), (sb.MEMORY_ENV, "lots"),
                                       (sb.MEMORY_ENV, "24")])
def test_an_env_value_an_agent_cannot_run_under_is_refused_in_any_mode(monkeypatch, var, value):
    monkeypatch.setenv(STRICT_ENV, "0")
    monkeypatch.setenv(var, value)
    with pytest.raises(sb.SandboxError, match=f"{var}='{value}'"):
        sb.attempt_limits()


def test_cargo_runs_one_job_per_cpu_of_the_container():
    assert [sb.Limits(c).jobs for c in ("8", "2", "1.5", "0.5")] == [8, 2, 2, 1]


@pytest.mark.strict_mode
def test_preflight_refuses_a_strict_override_and_a_vm_that_cannot_give_one_agent_its_limits(monkeypatch, capsys):
    monkeypatch.delenv(STRICT_ENV, raising=False)
    monkeypatch.setattr(sb, "docker_capacity", lambda: (8.0, 64 * 2**30))
    assert sb.check_limits() == []
    monkeypatch.setattr(sb, "docker_capacity", lambda: (6.0, 40 * 2**30))
    assert sb.check_limits() == [
        "agent sandbox: an agent gets 8 CPUs but the Docker VM has 6: give the VM more CPUs (config.AGENT_LIMITS)",
        "agent sandbox: an agent gets 56g of memory but the Docker VM has 40.0 GiB: give the VM more memory "
        "(config.AGENT_LIMITS)"]
    monkeypatch.setenv(sb.CPUS_ENV, "2")
    errs = sb.check_limits()
    assert len(errs) == 1 and errs[0].startswith(f"strict mode: refusing {sb.CPUS_ENV}=2: ")
    monkeypatch.setenv(STRICT_ENV, "0")
    monkeypatch.setattr(sb, "docker_capacity", lambda: None)       # Docker does not say: nothing to compare
    assert sb.check_limits() == [] and "limits_env" in capsys.readouterr().err


@pytest.mark.strict_mode
def test_the_benchmark_preflight_refuses_a_strict_override_before_anything_starts(monkeypatch, tmp_path):
    from eip_bench.runtime import benchmark, provenance
    monkeypatch.delenv(STRICT_ENV, raising=False)
    monkeypatch.setattr(benchmark, "WORK", tmp_path)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(provenance, "require_clean", lambda: None)
    monkeypatch.setattr(provenance, "require_locked", lambda tasks: None)
    monkeypatch.setattr(pf, "pin_go", lambda *a, **k: None)
    monkeypatch.setattr(pf, "pin_docker_host", lambda *a, **k: None)
    monkeypatch.setattr(pf, "check", lambda **k: [])
    monkeypatch.setattr(sb, "check_image", lambda img: [])
    benchmark._prepare_host(["el"], "claude", C.DEFAULT, [EL_TASK])
    monkeypatch.setenv(sb.MEMORY_ENV, "100g")
    with pytest.raises(RuntimeError, match=f"(?s)preflight failed.*refusing {sb.MEMORY_ENV}=100g"):
        benchmark._prepare_host(["el"], "claude", C.DEFAULT, [EL_TASK])
    benchmark._prepare_host(["el"], None, C.DEFAULT, [EL_TASK])     # replay / host agents: no agent container


@pytest.fixture
def attempt_main(monkeypatch):
    """attempt.main up to its workspace: no SIGTERM handler, no Go pin, its environment restored after the test."""
    from eip_bench.runtime import lifecycle
    for v in (sb.IMAGE_ENV, sb.MODE_ENV):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(lifecycle, "exit_on_sigterm", lambda: None)
    monkeypatch.setattr(pf, "pin_go", lambda *a, **k: None)
    return at.main


def test_every_client_pair_layer_and_bucket_hands_its_agent_the_same_limits(attempt_main, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(at, "prepare", lambda task, run, **kw: types.SimpleNamespace())
    monkeypatch.setattr(at, "finish", lambda att: seen.append(att.limits) or {})
    large = next(t for t in config.all_tasks() if config.task_bucket(t) == "large")
    runs = [(EL_TASK, "reth", "prysm"), (EL_TASK, "geth", "prysm"), (CL_TASK, "nethermind", "lighthouse"),
            (CL_TASK, "geth", "prysm"), (X_TASK, "reth", "lighthouse"), (large, "nethermind", "prysm")]
    for i, (task, el, cl) in enumerate(runs):
        attempt_main([task, "--run-dir", str(tmp_path / str(i)), "--harness", "codex", "--el-client", el,
                      "--cl-client", cl])
    assert seen == [sb.Limits()] * len(runs)


@pytest.mark.strict_mode
def test_the_attempt_refuses_a_strict_override_before_its_workspace(attempt_main, monkeypatch, tmp_path):
    monkeypatch.delenv(STRICT_ENV, raising=False)
    monkeypatch.setattr(at, "prepare", lambda *a, **k: pytest.fail("prepared a workspace"))
    monkeypatch.setenv(sb.CPUS_ENV, "16")
    with pytest.raises(sb.SandboxError, match=f"refusing {sb.CPUS_ENV}=16"):
        attempt_main([EL_TASK, "--run-dir", str(tmp_path / "r"), "--harness", "claude"])
    assert not (tmp_path / "r").exists()
