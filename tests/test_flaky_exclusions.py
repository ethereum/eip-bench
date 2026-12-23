"""The per-task exclusions of broken hidden tests (user 2026-12-06: "remove all those") name real tasks."""
from eip_bench.config import task_dir, task_tests
from eip_bench.scorers.cl_spectest import EXCLUDED_RUNNERS
from eip_bench.scorers.hive import ENGINE_ONLY_TASKS


def test_engine_only_hive_tasks_exist_and_have_hive():
    for t in ENGINE_ONLY_TASKS:
        assert task_dir(t).is_dir(), t
        assert task_tests(t).get("hive"), t


def test_excluded_cl_runner_tasks_exist_and_have_cl():
    for t, runners in EXCLUDED_RUNNERS.items():
        assert task_dir(t).is_dir(), t
        assert task_tests(t).get("cl"), t
        assert runners, t
