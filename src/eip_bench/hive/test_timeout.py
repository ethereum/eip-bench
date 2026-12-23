"""pytest plugin loaded into `consume` (``-p test_timeout``) when EIPBENCH_TEST_TIMEOUT is set (seconds).

Resource-capped Hive runs: a candidate client that stalls (or is OOM-killed while the simulator waits on
it) must fail its test, not hang the run. The pinned consume has no pytest-timeout and its JSON-RPC
read timeout is 300 s per request, so a stalled client costs minutes per test. This arms SIGALRM for
the setup + call phases of every test (xdist workers run tests in their main thread) and raises inside
whatever is blocking; the test fails and its Hive verdict is `pass: false` (or it is missing from the
result JSON, which the scorer also counts as failed). Teardown is not timed, so the Hive test/client
is still ended and cleaned up normally.
"""
from __future__ import annotations

import os
import signal

import pytest

_T = int(os.environ.get("EIPBENCH_TEST_TIMEOUT", "0") or 0)


class EipBenchTestTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise EipBenchTestTimeout(f"eip-bench per-test timeout ({_T}s) exceeded")


if _T > 0:
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_setup(item):
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(_T)
        yield

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_teardown(item, nextitem):
        signal.alarm(0)
        yield
