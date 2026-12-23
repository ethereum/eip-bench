"""Hive dev-server start: an image build that races the Docker daemon (a concurrent prune / build) restarts hive, and the
restarts rebuild the server's own images without the (possibly broken) build cache."""
import re
from pathlib import Path

import pytest

from eip_bench.errors import HarnessError
from eip_bench.hive import runner
from eip_bench.runtime import preflight
from eip_bench.workspace import base_trees as bases

RACE = ('ERR image build failed image=hive/hiveproxy err="failed to get digest sha256:0c41: open '
        '/srv/eipbench/docker/image/overlay2/imagedb/content/sha256/0c41: no such file or directory"\n')


def test_nocache_pattern_selects_only_this_servers_images():
    c = runner.CandidateClient("att-91ea614448", "eipbench/cand-reth:x", 0, Path("/s"), Path("/r"), client="reth")
    pat = re.compile(runner.nocache_pattern(c.client_image))
    assert pat.search("hive/hiveproxy") and pat.search("hive/clients/reth_att-91ea614448:latest")
    assert not pat.search("hive/clients/reth_att-0000000000:latest")          # another process's client image
    assert not pat.search("hive/simulators/foo:latest")


def test_image_build_raced():
    assert runner.image_build_raced(RACE)
    assert runner.image_build_raced('ERR image build failed image=hive/clients/reth_att-a0:latest err="NotFound: lease '
                                    'does not exist: not found"\nall clients failed to build\n')
    assert not runner.image_build_raced("ERR client failed to start\n")


class _Proc:
    def __init__(self, rc):
        self.rc = rc

    def poll(self):
        return self.rc


def _start(monkeypatch, tmp_path, outcomes):
    """build_candidate with every external step faked; `outcomes`: per hive start, 'race' | 'up' | 'dead'."""
    calls = []
    htree = tmp_path / "hive-e1ad81006c63+1b1799d32b4e"
    (htree / "clients" / "go-ethereum").mkdir(parents=True)
    (tmp_path / "work" / "bin").mkdir(parents=True)
    (tmp_path / "work" / "bin" / htree.name).write_text("")   # sandbox/build-hive.sh's binary for this base tree
    monkeypatch.setattr(runner, "WORK", tmp_path / "work")
    monkeypatch.setattr(runner, "ensure_image", lambda kind, src: ("eipbench/cand-geth:x", None, None))
    monkeypatch.setattr(bases, "hive_tree", lambda: htree)
    monkeypatch.setattr(preflight, "pin_docker_host", lambda: None)
    monkeypatch.setattr(runner, "_proxies", lambda: set())
    monkeypatch.setattr(runner, "register", lambda *a: None)
    monkeypatch.setattr(runner, "_quiet", lambda *a, **k: "")
    monkeypatch.setattr(runner, "stop_group", lambda *a: None)
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    monkeypatch.setattr(runner, "_free_port", lambda: 40000 + len(calls))

    def popen(cmd, cwd, stdout, stderr, env):
        calls.append(cmd)
        what = outcomes[len(calls) - 1]
        port = cmd[cmd.index("--dev.addr") + 1].rsplit(":", 1)[1]
        stdout.write(RACE if what == "race" else f"INF serving on 0.0.0.0:{port}\n" if what == "up" else "ERR boom\n")
        stdout.flush()
        return _Proc(None if what == "up" else 1)
    monkeypatch.setattr(runner, "popen_group", popen)

    class _Sock:
        def close(self):
            pass
    monkeypatch.setattr(runner.socket, "create_connection", lambda *a, **k: _Sock())
    return calls


def test_raced_builds_restart_without_cache_until_up(monkeypatch, tmp_path):
    calls = _start(monkeypatch, tmp_path, ["race", "race", "race", "up"])
    c = runner.build_candidate(tmp_path / "src", "att-1", memory_bytes=1 << 30)
    assert len(calls) == 4
    assert {cmd[0] for cmd in calls} == {str(tmp_path / "work" / "bin" / "hive-e1ad81006c63+1b1799d32b4e")}
    assert "--docker.nocache" not in calls[0]                    # first start: cached builds, as before
    for cmd in calls[1:]:
        assert cmd[cmd.index("--docker.nocache") + 1] == runner.nocache_pattern(c.client_image)
    assert c.port == 40003


def test_raced_builds_give_up_as_infra_after_the_last_start(monkeypatch, tmp_path):
    calls = _start(monkeypatch, tmp_path, ["race"] * runner.HIVE_STARTS)
    with pytest.raises(HarnessError, match="hive exited"):
        runner.build_candidate(tmp_path / "src", "att-1", memory_bytes=1 << 30)
    assert len(calls) == runner.HIVE_STARTS


def test_other_hive_exits_are_not_retried(monkeypatch, tmp_path):
    calls = _start(monkeypatch, tmp_path, ["dead", "up"])
    with pytest.raises(HarnessError, match="hive exited"):
        runner.build_candidate(tmp_path / "src", "att-1", memory_bytes=1 << 30)
    assert len(calls) == 1


def test_a_started_server_records_its_client_and_proxy_images(monkeypatch, tmp_path):
    """L5 (#363): the row's provenance lists the client image and the proxy image this dev server built at its start,
    inspected while the start lock keeps another start from rebuilding the proxy image under the same tag."""
    _start(monkeypatch, tmp_path, ["up"])
    seen = []
    monkeypatch.setattr(runner, "image_used", seen.append)
    c = runner.build_candidate(tmp_path / "src", "att-1", memory_bytes=1 << 30)
    assert seen == [c.client_image, runner.HIVEPROXY_IMAGE]
