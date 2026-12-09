"""Disabled removal preserves real obligations and repairs old diagnostic capture."""

import errno
import json
import shlex
import sys
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.agent import context
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.project_drain import cleanup_pass
from qqtools.plugins.qexp.runtime.locks import exclusive
from qqtools.plugins.qexp.runtime.paths import local_paths
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.responsibility import responsibility_root
from qqtools.plugins.qexp.runtime.responsibility_backfill import ResponsibilityBackfill
from qqtools.plugins.qexp.runtime.responsibility_capture import CAPTURE_FILE, _capture_parent_guard
from qqtools.plugins.qexp.runtime.responsibility_completion import COMPLETION_FILE
from qqtools.plugins.qexp.runtime.responsibility_evidence import is_advisory_control_plane_file
from qqtools.plugins.qexp.runtime.responsibility_store import Ledger
from qqtools.plugins.qexp.runtime.store import atomic_replace
from tests.integration.qexp.test_unified_machine_naming import _cli, _diverge, _json, enrolled

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def write_diagnostic(root: Path, **overrides) -> Path:
    path = local_paths(root)["authority_diagnostics"] / "control-plane.json"
    atomic_replace(
        path,
        {
            "authority_diagnostic": {
                "attempt_id": "control-plane",
                "reason": "claim_archive_replay_unavailable",
                "at": utc_now(),
                "error_type": "OSError",
                "error": "past failure",
                **overrides,
            },
        },
    )
    return path


@pytest.mark.parametrize("has_membership", [False, True])
@pytest.mark.parametrize("has_shared_root", [False, True])
def test_name_mismatch_drain_and_remove(enrolled, capsys, has_membership, has_shared_root):
    runtime, project = enrolled
    _diverge(runtime, "g3")
    assert main(_cli(runtime, "project", "list", "--format=json")) == 0
    assert _json(capsys)["projects"][0]["status"] == "name_mismatch"
    assert main(_cli(runtime, "project", "disable", str(project))) == 0
    _, (binding,) = runtime.load_registry()
    root = runtime.project_paths(binding.project_id)["root"]
    path = write_diagnostic(root)
    if has_membership:
        Ledger.open_or_create(responsibility_root(root)).capture_local(
            "control-plane", {"task_id": None, "attempt_number": None}
        )
    offline = project.with_name("offline")
    if not has_shared_root:
        project.rename(offline)

    assert main(_cli(runtime, "project", "drain", str(project), "--wait", "--timeout", "8")) == 0
    assert path.exists()
    assert main(_cli(runtime, "project", "remove", str(project))) == 0
    assert runtime.load_registry()[1] == []
    assert not root.exists()
    if not has_shared_root:
        offline.rename(project)
    assert main(_cli(runtime, "project", "register", str(project))) == 0
    assert runtime.load_registry()[1][0].machine_name == "g3"


@pytest.mark.parametrize(
    "reason",
    [
        "cleanup_replay_unavailable",
        "claim_archive_replay_unavailable",
        "active_unavailable",
        "cleanup_unavailable",
        "responsibilities_unavailable",
        "termination_unavailable",
        "registrations_unavailable",
        "supervision_unavailable",
        "observations_unavailable",
        "intents_unavailable",
    ],
)
def test_capture_skips_known_producer_diagnostic_and_keeps_attempt_evidence(tmp_path, reason):
    path = write_diagnostic(tmp_path, reason=reason)
    attempt = path.with_name("task-attempt-1.json")
    atomic_replace(attempt, {"authority_diagnostic": {"attempt_id": "task-attempt-1", "reason": reason}})
    backfill = ResponsibilityBackfill(tmp_path)
    try:
        assert backfill.take(should_cross_lanes=True).is_sweep_complete
    finally:
        backfill.close()
    ledger = Ledger(responsibility_root(tmp_path))
    assert path.is_file() and ledger.find("control-plane") is None
    assert ledger.find("task-attempt-1")["payload"] == {"task_id": "task", "attempt_number": 1}


@pytest.mark.parametrize(
    "overrides",
    [
        {"reason": "future_unavailable"},
        {"at": "2026-02-30T12:00:00Z"},
        {"error": None},
        {"task_id": None},
        {"attempt_id": "another-attempt"},
    ],
)
def test_unknown_shape_is_not_advisory(tmp_path, overrides):
    path = write_diagnostic(tmp_path, **overrides)
    assert not is_advisory_control_plane_file(tmp_path, path)


def test_redirected_diagnostic_is_not_advisory(tmp_path):
    path = write_diagnostic(tmp_path)
    alternate = tmp_path / "other.json"
    path.rename(alternate)
    path.symlink_to(alternate)
    assert not is_advisory_control_plane_file(tmp_path, path)


@pytest.mark.parametrize("proof_changes", [False, True])
def test_interrupted_handoff_rechecks_diagnostic_after_restart(enrolled, monkeypatch, proof_changes):
    runtime, project = enrolled
    project_id = runtime.load_registry()[1][0].project_id
    binding = runtime.set_enabled(project_id, False)
    root = runtime.project_paths(project_id)["root"]
    path = write_diagnostic(root)
    ledger = Ledger.open_or_create(responsibility_root(root))
    ledger.capture_local("control-plane", {"task_id": None, "attempt_number": None})
    with monkeypatch.context() as failing:

        def interrupt(*args):
            raise OSError("interrupted before retirement")

        failing.setattr(Ledger, "retire", interrupt)
        result = cleanup_pass(runtime, binding)
        assert result["retired"] == 0 and any("interrupted before retirement" in error for error in result["errors"])
    assert ledger.find("control-plane")["stage"] == "maintenance"
    if proof_changes:
        write_diagnostic(root, reason="unknown")
    project.rename(project.with_name("offline"))
    restarted = context.MachineRuntime(runtime.root)
    progress = cleanup_pass(restarted, binding)
    assert progress["retired"] == int(not proof_changes)
    assert (ledger.find("control-plane") is not None) == proof_changes
    assert path.exists()
    if proof_changes:
        assert any("lacks a recognized diagnostic" in error for error in progress["errors"])


@pytest.mark.parametrize(
    "kind",
    [
        "enabled",
        "malformed",
        "ledger",
        "gpu",
        "cpu",
        "reservation_depth",
        "capture",
        "migration",
        "completion",
        "runtime_busy",
    ],
)
def test_remove_refusal_has_scoped_remediation(enrolled, capsys, monkeypatch, kind):
    runtime, project = enrolled
    binding = runtime.load_registry()[1][0]
    root = runtime.project_paths(binding.project_id)["root"]
    write_diagnostic(root)
    if kind != "enabled":
        runtime.set_enabled(binding.project_id, False)
    if kind == "malformed":
        write_diagnostic(root, reason="future_unavailable")
    if kind == "ledger":
        Ledger.open_or_create(responsibility_root(root)).capture_local(
            "real-attempt-1", {"task_id": "real", "attempt_number": 1}
        )
    if kind in {"gpu", "cpu"}:
        lane = "active" if kind == "gpu" else "cpu_provisional"
        for index in range(8):
            reservation_id = f"sample-{index}"
            atomic_replace(
                runtime.paths[lane] / f"{reservation_id}.json",
                {"reservation": {"project_id": binding.project_id, "reservation_id": reservation_id}},
            )
    if kind == "reservation_depth":
        depth = sys.getrecursionlimit()
        (runtime.paths["active"] / "deep.json").write_text('{"reservation":' + "[" * depth + "0" + "]" * depth + "}")
    if kind == "migration":
        atomic_replace(runtime.migration_path(binding.project_id), {"migration": {"legacy_runtime_root": "relative"}})
    if kind == "completion":
        atomic_replace(root / COMPLETION_FILE, {"corrupt": True})
    rmtree_calls = []
    retries = []
    if kind == "runtime_busy":

        def crowded(path):
            rmtree_calls.append(path)
            raise OSError(errno.ENOTEMPTY, "another staging write", path)

        monkeypatch.setattr(context, "shutil", SimpleNamespace(rmtree=crowded))
        elapsed = count(step=11.0)
        monkeypatch.setattr(context, "time", SimpleNamespace(monotonic=lambda: next(elapsed), sleep=retries.append))

    expected, verb = {
        "enabled": ("enabled", "disable"),
        "malformed": ("local_evidence", "drain"),
        "ledger": ("local_evidence", "drain"),
        "gpu": ("local_evidence", "drain"),
        "cpu": ("local_evidence", "drain"),
        "reservation_depth": ("local_evidence", "drain"),
        "capture": ("capture_busy", "remove"),
        "migration": ("migration_unavailable", "drain"),
        "completion": ("capture_unavailable", "drain"),
        "runtime_busy": ("runtime_busy", "remove"),
    }[kind]
    guard = (
        _capture_parent_guard(root.parent, is_exclusive=True)
        if kind == "capture"
        else exclusive(runtime.paths["scheduler_lock"])
    )
    with guard as acquired:
        assert acquired
        for option in ((), ("--format=json",)):
            assert main(_cli(runtime, "project", "remove", str(project), *option)) == 1
            captured = capsys.readouterr()
            if option:
                error = json.loads(captured.out)["error"]
                assert error["code"] == f"project_remove_{expected}"
                command = error["remediation"][0]["command"]
                if kind in {"gpu", "cpu"}:
                    assert len(error["cause"].split(", ")) == 5
                if kind == "reservation_depth":
                    assert error["cause"] == "reservation_unavailable:deep"
            else:
                assert "Traceback" not in captured.err
                command = captured.err.split("Next: ", 1)[1].strip()
            assert shlex.split(command)[:6] == ["qexp", *_cli(runtime, "project", verb, str(binding.shared_root))]
    assert runtime.load_registry()[1][0].project_id == binding.project_id
    if kind == "runtime_busy":
        assert rmtree_calls == [root] * 6
        assert retries == [0.05] * 4


@pytest.mark.parametrize("conflict", ["damaged_backfill", "redirected_backfill", "process_manifest"])
def test_historical_membership_requires_complete_and_unambiguous_proof(enrolled, conflict):
    from qqtools.plugins.qexp.runtime.responsibility_backfill import FORMAT, LANES

    runtime, _project = enrolled
    project_id = runtime.load_registry()[1][0].project_id
    disabled = runtime.set_enabled(project_id, False)
    root = runtime.project_paths(project_id)["root"]
    write_diagnostic(root)
    ledger = Ledger.open_or_create(responsibility_root(root))
    ledger.capture_local("control-plane", {"task_id": None, "attempt_number": None})
    if conflict == "damaged_backfill":
        atomic_replace(
            root / "responsibility-backfill.json",
            {"format": FORMAT, "instance": ledger.instance, "lane": len(LANES), "pending": [], "at_end": False},
        )
        expected = "invalid local backfill checkpoint"
    elif conflict == "redirected_backfill":
        (root / "responsibility-backfill.json").symlink_to(root / "missing.json")
        expected = "requires regular capture metadata: responsibility-backfill.json"
    else:
        atomic_replace(local_paths(root)["processes"] / "control-plane.json", {"process": {}})
        expected = "conflicts with processes evidence"
    progress = cleanup_pass(runtime, disabled)
    assert any(expected in error for error in progress["errors"])
    assert progress["retired"] == 0
    assert ledger.lookup("control-plane")["stage"] == "active"
