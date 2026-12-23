"""Offline checks of the validator-pause Beacon API scenarios."""
from types import SimpleNamespace

import pytest

from eip_bench.devnet import scenarios

pause = scenarios.load_task("validator-pause")


@pytest.mark.parametrize("field", ["exit_epoch", "withdrawable_epoch", "status"])
def test_pause_keeps_lifecycle_fields(field):
    data = {"status": "active_ongoing", "validator": {"exit_epoch": str(pause.FAR), "withdrawable_epoch": str(pause.FAR)}}
    node = SimpleNamespace(beacon_api=lambda path: {"data": data})
    pause._check_record(node, 5, "paused")
    if field == "status":
        data["status"] = "active_exiting"
    else:
        data["validator"][field] = "10"
    with pytest.raises(scenarios.Fail, match=field):
        pause._check_record(node, 5, "paused")


@pytest.mark.parametrize("late", [False, True])
def test_staggered_duties_resume_at_end_epoch(monkeypatch, late):
    # All pauses land in epoch 4. At epoch 9 they start, then one validator returns each epoch.
    start = 9
    records = [{"validator_index": str(v), "start_epoch": str(start), "end_epoch": str(start + duration)}
               for v, duration in pause.END_PAUSES]
    included = {"slot": "33", "paused_validators": records}
    states = iter([{"paused_validators": []}, included])
    node = SimpleNamespace(head_slot=lambda: 32, patience=lambda _: SimpleNamespace(over=lambda: False),
                           wait_slot=lambda *a, **kw: None)
    ctx = SimpleNamespace(d=node, sched=SimpleNamespace(slots_per_epoch=8, seconds_per_slot=6, benchfork_epoch=2))
    monkeypatch.setattr(pause, "debug_state", lambda *a: next(states))
    monkeypatch.setattr(pause, "cached_state", lambda ctx, slot: included if slot == 33 else {"paused_validators": []})
    monkeypatch.setattr(pause, "check_interop_key", lambda *a: None)
    monkeypatch.setattr(pause, "_signed_pause", lambda *a: {})
    queried = []

    def api(path, payload=None):
        if path.endswith("/validator_pauses"):
            return
        if "/duties/attester/" in path:
            epoch = int(path.split("/")[-1])
            queried.append(epoch)
            return {"data": [{"validator_index": str(v)} for v, duration in pause.END_PAUSES
                             if epoch >= start + duration + int(late)]}
        return {"data": {"status": "active_ongoing", "validator": {"exit_epoch": str(pause.FAR),
                                                                     "withdrawable_epoch": str(pause.FAR)}}}

    node.beacon_api = api
    if late:
        with pytest.raises(scenarios.Fail, match="epoch 10"):
            pause._staggered(ctx)
    else:
        pause._staggered(ctx)
        assert queried == list(range(9, 16))


def test_updated_reference_and_vectors():
    from eip_bench import config
    assert config.pyspec_tree("validator-pause") == "5cc1506f858fcbaacfb35343cf1aacfc1ef7c880"
    assert config.task_data("validator-pause", "cl-vectors").parent.name == "cl-vectors-wholechain-v3"
    assert config.task_tests("validator-pause") == {"cl": 66, "pair": 4}
