"""A rescore after the task's hidden fixtures changed (hardening) is judged on the current set, never the stale copy."""
from pathlib import Path

import pytest

from eip_bench import config
from eip_bench.runtime import attempt
from eip_bench.workspace import scored_tree as S


def _fx(root: Path, groups: dict[str, str]) -> dict:
    """Task fixtures: group -> content of its one state fixture file; returns split_fixtures' `files`."""
    files = {}
    for g, body in groups.items():
        p = root / "fx" / "state_tests" / f"{g}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
        files[g] = {"state": [p]}
    return files


def _run(root: Path, visible: dict[str, str], hidden: dict[str, str] | None) -> Path:
    """A run dir: the groups the agent saw and its hidden copy (None: no run/hidden, as scripts/restore_rows.py leaves
    a run dir restored from the results backup)."""
    run = root / "run"
    for side, gs in (("fixtures-visible", visible), ("hidden", hidden)):
        if gs is None:
            continue
        for k in S.KINDS:
            (run / side / k).mkdir(parents=True, exist_ok=True)
        for g, body in gs.items():
            (run / side / "state" / f"{g}.json").write_text(body)
    return run


@pytest.fixture
def task_fx(monkeypatch, tmp_path):
    def setup(groups):
        files = _fx(tmp_path, groups)
        monkeypatch.setattr(config, "fixtures_dir", lambda t: tmp_path / "fx")
        monkeypatch.setattr(config, "task_layers", lambda t: ("el",))
        monkeypatch.setattr(config, "hidden_exclude", lambda t: ())
        monkeypatch.setattr(attempt, "split_fixtures", lambda *a, **k: ({g: "hidden" for g in files}, files))
        monkeypatch.setattr(S, "TREES", tmp_path / "work" / "tmp" / "scored-trees")
        monkeypatch.setattr(config, "task_tests", lambda t: {"direct": pin[0]})
    pin = [None]
    setup.pin = pin
    return setup


def test_unchanged_hidden_set_scores_the_run_copy(task_fx, tmp_path):
    task_fx({"a": "A", "b": "B", "c": "C"})
    run = _run(tmp_path, {"a": "A"}, {"b": "B", "c": "C"})
    with S.hidden_fixtures(run, "t") as hf:
        assert hf.path == run / "hidden" and not hf.refreshed


def test_hardened_task_rescore_uses_the_current_hidden_groups(task_fx, tmp_path):
    # after the attempt: group c regenerated with more cases, new group d; a (seen by the agent) stays visible
    task_fx({"a": "A", "b": "B", "c": "C2", "d": "D"})
    run = _run(tmp_path, {"a": "A"}, {"b": "B", "c": "C"})
    with S.hidden_fixtures(run, "t") as hf:
        assert hf.refreshed and hf.path != run / "hidden"
        got = {f.stem: f.read_text() for f in (hf.path / "state").glob("*.json")}
        assert got == {"b": "B", "c": "C2", "d": "D"}       # never the group the agent saw
        tmp = hf.path
    assert not tmp.exists()                                  # temporary, removed after scoring
    assert (run / "hidden" / "state" / "c.json").read_text() == "C"   # the run dir is never written


def test_missing_visible_record_is_a_harness_error(task_fx, tmp_path):
    task_fx({"b": "B2"})
    run = _run(tmp_path, {}, {"b": "B"})
    import shutil
    shutil.rmtree(run / "fixtures-visible")
    with pytest.raises(S.ScoredTreeError, match="no fixtures-visible record"):
        with S.hidden_fixtures(run, "t"):
            pass


def test_no_host_fixtures_keeps_the_run_copy(task_fx, tmp_path, monkeypatch):
    task_fx({"b": "B2"})
    run = _run(tmp_path, {}, {"b": "B"})
    monkeypatch.setattr(config, "fixtures_dir", lambda t: tmp_path / "nowhere")
    with S.hidden_fixtures(run, "t") as hf:
        assert hf.path == run / "hidden" and not hf.refreshed


def test_a_host_with_older_fixtures_keeps_the_copy_that_matches_the_pin(task_fx, tmp_path):
    task_fx({"a": '{"a1": 1}', "b": '{"b1": 1}'})            # this host: group c not generated yet
    task_fx.pin[0] = 2
    run = _run(tmp_path, {"a": '{"a1": 1}'}, {"b": '{"b1": 1}', "c": '{"c1": 1}'})
    with S.hidden_fixtures(run, "t") as hf:
        assert hf.path == run / "hidden" and not hf.refreshed
    task_fx.pin[0] = 3                                       # neither matches a pin of 3: the current set (fails loudly)
    with S.hidden_fixtures(run, "t") as hf:
        assert hf.refreshed


def test_missing_hidden_copy_is_rebuilt_from_the_host_fixtures(task_fx, tmp_path):
    # a run dir restored from the results backup: fixtures-visible/ only (issue #326)
    task_fx({"a": "A", "b": "B", "c": "C"})
    run = _run(tmp_path, {"a": "A"}, None)
    with S.hidden_fixtures(run, "t") as hf:
        assert hf.refreshed and hf.path != run / "hidden"
        assert {f.stem: f.read_text() for f in (hf.path / "state").glob("*.json")} == {"b": "B", "c": "C"}
        tmp = hf.path
    assert not tmp.exists() and not (run / "hidden").exists()   # temporary, and the run dir is never written
    task_fx.pin[0] = 1          # a host whose fixtures are not the task's: scored, direct's tests.json check fails it
    with S.hidden_fixtures(run, "t") as hf:
        assert hf.refreshed and len(list((hf.path / "state").glob("*.json"))) == 2


def test_missing_hidden_copy_with_nothing_to_rebuild_it_from_is_a_harness_error(task_fx, tmp_path, monkeypatch):
    task_fx({"a": "A"})
    run = _run(tmp_path, {"a": "A"}, None)
    with pytest.raises(S.ScoredTreeError, match="no hidden fixtures.*no hidden group"):   # the agent saw every group
        with S.hidden_fixtures(run, "t"):
            pass
    (run / "hidden" / "state").mkdir(parents=True)           # an empty copy is no copy
    monkeypatch.setattr(config, "fixtures_dir", lambda t: tmp_path / "nowhere")
    with pytest.raises(S.ScoredTreeError, match="no hidden fixtures.*none of t on this host"):
        with S.hidden_fixtures(run, "t"):
            pass


def test_missing_hidden_copy_whose_groups_are_all_excluded_is_a_harness_error(task_fx, tmp_path, monkeypatch):
    task_fx({"a": '{"a1": 1}', "b": '{"b1": 1}'})
    monkeypatch.setattr(config, "hidden_exclude", lambda t: ("b1",))
    run = _run(tmp_path, {"a": '{"a1": 1}'}, None)
    with pytest.raises(S.ScoredTreeError, match="no hidden fixtures.*hidden_exclude"):
        with S.hidden_fixtures(run, "t"):
            pass
    assert not list(S.TREES.parent.glob("hidden-*"))         # the temporary set is removed
