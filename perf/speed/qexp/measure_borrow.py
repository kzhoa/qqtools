"""Pytest plugin to time one borrow regression with fresh state on a selected mount."""

import json
import tempfile
import time
from pathlib import Path

import pytest

from tests.helpers.qexp.borrow_admission import admission_outcome


def pytest_addoption(parser):
    parser.addoption(
        "--borrow-root", type=Path, help="Existing directory for temporary MachineRuntime and Project state"
    )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    root = item.config.getoption("--borrow-root")
    if (
        root is None
        or getattr(item, "originalname", None) != "test_isolated_dispatch_admits_borrow_after_complete_primary_absence"
    ):
        return (yield)

    suite = item.module
    dispatch = suite.dispatch_machine_cycle_locked
    verify = suite.verified_borrow
    describe = suite.describe_project_io_workers
    start = end = None
    verified = False
    turns = 0

    def turn(*args, **kwargs):
        nonlocal start, turns
        if start is None:
            start = time.monotonic()
        turns += 1
        return dispatch(*args, **kwargs)

    def observe(*args, **kwargs):
        nonlocal end, verified
        verified = verify(*args, **kwargs)
        if verified:
            end = time.monotonic()
        return verified

    def diagnose(*args, **kwargs):
        nonlocal end
        end = time.monotonic()
        return describe(*args, **kwargs)

    with tempfile.TemporaryDirectory(dir=root) as directory, pytest.MonkeyPatch.context() as patch:
        patch.setitem(item.funcargs, "tmp_path", Path(directory))
        patch.setattr(suite, "dispatch_machine_cycle_locked", turn)
        patch.setattr(suite, "verified_borrow", observe)
        patch.setattr(suite, "describe_project_io_workers", diagnose)
        try:
            return (yield)
        finally:
            if start is not None and end is not None:
                elapsed = end - start
                print(
                    json.dumps(
                        {
                            "case": item.name,
                            "turns": turns,
                            "elapsed_s": elapsed,
                            "outcome": admission_outcome(verified, elapsed),
                        }
                    )
                )
