"""task.yaml `hardened_after_results` (issue #310): the commits that made a task's hidden tests harder against a named
model after results on the task existed. Metadata for the published boards (with and without these tasks): no scorer
and no prompt reads it."""
from pathlib import Path

import pytest

from eip_bench import config
from eip_bench.config import all_tasks, hardened_after_results

PR68 = "e6a3ff27272419c80e6ac887a4852169d2794fe6"   # bid-burn and blob-inclusion-reward after GPT and Fable results
PR73 = "5f62778eb06b7acb962e4c71c7f938c7be43dd69"   # added checks after Claude Fable 5.2 results
PR75 = "742a9711a0d3f521a895381ba4aed51d9b27c37c"   # additional coverage after Fable results
PR77 = "ff42cd1cd93a68f2ee33563aee919fc31bea18f9"   # additional coverage after Fable results
IN77 = "e4c5ab5cb1b1d45c3444893ddf284d3e2b6861bf"   # validator-pause retuned on claude-fable-5-2's patch (in PR #77)
PR70 = "5e4bb5722fcd4156e3cc0ac978245952330480dc"   # additional coverage after GPT 6.2 results
PR72 = "2d694b064a88869a1973bad976e6ca44f439e044"   # additional coverage after GPT 6.2 results
HARDENED = {
    "compact-attester-slashings": (PR73,), "exit-cancellation": (PR73,),
    "validator-key-rotation": (PR75,), "operator-key-delegation": (PR75,),
    "validator-pause": (PR77, IN77),
    "blob-inclusion-reward": (PR68,), "bid-burn": (PR68,),
    "zk-precompile-repricing": (PR70, PR72),
}


def test_the_tasks_hardened_after_results_name_their_commits():
    """Every task.yaml parses (a malformed entry raises), and exactly these tasks carry the key."""
    assert {t: c for t in all_tasks() if (c := hardened_after_results(t))} == HARDENED


@pytest.mark.parametrize("raw", ["5f62778eb06b7acb962e4c71c7f938c7be43dd69", [], ["5f62778e"], [5],
                                 ["5F62778EB06B7ACB962E4C71C7F938C7BE43DD69"], {"pr": 73}])
def test_only_a_list_of_full_commit_ids_is_accepted(monkeypatch, raw):
    monkeypatch.setattr(config, "task_config", lambda task: {"hardened_after_results": raw})
    with pytest.raises(ValueError, match="hardened_after_results"):
        hardened_after_results("bid-burn")


def test_a_task_without_the_key_has_none(monkeypatch):
    monkeypatch.setattr(config, "task_config", lambda task: {"layers": ["cl"]})
    assert hardened_after_results("bid-burn") == ()


def test_no_scorer_or_prompt_reads_it():
    """Only config knows the key: a task's score and prompt never depend on it."""
    src = Path(config.__file__).resolve().parent
    assert sorted(p.relative_to(src).as_posix() for p in src.rglob("*.py")
                  if "hardened_after_results" in p.read_text()) == ["config.py"]
