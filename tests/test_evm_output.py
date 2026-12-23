import json

import pytest

from eip_bench.workspace.evm_output import parse_report

REPORT = [{"name": "t1", "pass": True}, {"name": "t2", "pass": False, "error": "x"}]


def test_plain_report():
    assert parse_report(json.dumps(REPORT, indent=2)) == REPORT


def test_report_after_accepted_invalid_block_diagnostics():
    # what `evm blocktest` prints when a block that should be invalid is accepted: message, header dump, report
    header = json.dumps({"parentHash": "0x00", "withdrawals": [], "logsBloom": "0x00"}, indent=2)
    out = ("block (index 2) insertion should have failed due to: TransactionException.X:\n" + header + "\n"
           + json.dumps(REPORT, indent=2) + "\n")
    assert parse_report(out, {"t1", "t2"}) == REPORT


def test_names_must_belong_to_the_fixture_file():
    out = "noise\n" + json.dumps([{"name": "other", "pass": True}], indent=2)
    with pytest.raises(ValueError):
        parse_report(out, {"t1", "t2"})


def test_no_report_is_an_error():
    with pytest.raises(ValueError):
        parse_report("panic: runtime error\n[goroutine 1 [running]:\n")
    with pytest.raises(ValueError):
        parse_report("")


def test_text_after_report_is_not_accepted():
    with pytest.raises(ValueError):
        parse_report(json.dumps(REPORT) + "\ntrailing output\n")


def test_duplicate_names_rejected_when_expected_given():
    """A candidate evm must not pad its denominator or flip a verdict by repeating a name (issue #15 item 5). With
    expected_names given (direct), a report with a duplicate name is not accepted."""
    dup = [{"name": "t1", "pass": True}, {"name": "t1", "pass": False}]
    with pytest.raises(ValueError):
        parse_report(json.dumps(dup), {"t1", "t2"})
    # without expected_names (attacks collapses forks itself) duplicates are allowed
    assert parse_report(json.dumps(dup)) == dup
