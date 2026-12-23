"""tasks/<suite>/<layer>/<bucket>/<name>/: the path is consistent with task.yaml, and a task is named by its directory
name only."""
import re
import subprocess
from pathlib import Path

import pytest

from eip_bench.config import (
    BUCKETS,
    LAYERS,
    TASKS,
    all_tasks,
    task_bucket,
    task_config,
    task_dir,
    task_layers,
    task_name,
    task_path,
    task_suite,
)
from eip_bench.runtime.benchmark import select_tasks

REPO = Path(__file__).resolve().parents[1]


def test_every_task_is_suite_layer_bucket_name():
    for t in all_tasks():
        suite, layer, bucket, name = task_dir(t).relative_to(TASKS).parts
        assert (suite, name) == ("eip", t) and bucket in BUCKETS and layer in LAYERS, task_path(t)
        assert tuple(sorted(task_layers(t))) == tuple(sorted(LAYERS[layer])), f"{task_path(t)}: layers {task_layers(t)}"


def test_path_is_the_only_bucket_and_no_id_prefixes():
    for t in all_tasks():
        cfg = task_config(t)
        assert "bucket" not in cfg and "id" not in cfg, t
        # the old bucket ids (s11-, m1-, l3-, x5-, c7-); a new name may start with letters and digits (p256-...)
        assert not re.match(r"^[smlxc]\d+-", t), t
    assert not [p for p in TASKS.iterdir() if (p / "task.yaml").exists()]     # nothing left flat under tasks/


def test_names_and_selection():
    assert [len(select_tasks("", b)) for b in BUCKETS] == [75, 75, 45]
    assert len(select_tasks("eip/cl")) == 65 and len(select_tasks("eip/el/small")) == 25
    assert select_tasks("access-list-cap,activation-queue-cap") == ["access-list-cap", "activation-queue-cap"]
    assert task_path("access-list-cap") == "eip/el/small/access-list-cap" and task_suite("access-list-cap") == "eip"
    assert task_bucket("request-outcome-receipts") == "large" and task_bucket("block-settled-tips") == "medium"
    for other in ("s1", "s1-access-list-cap", "zz9"):      # no old names or short ids
        with pytest.raises(ValueError):
            task_name(other)
        with pytest.raises(ValueError):
            select_tasks(other)


def test_nothing_outside_config_builds_task_paths():
    src = subprocess.run(["git", "grep", "-nE", r'TASKS ?/|TASKS\.(glob|iterdir)|"tasks" ?/|/ ?"tasks"|glob\("tasks', "--", "src",
                          "sandbox"], cwd=REPO, capture_output=True, text=True).stdout
    assert [line for line in src.splitlines() if not line.startswith("src/eip_bench/config.py")] == []
