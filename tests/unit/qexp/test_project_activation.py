"""Durable wake discovery for dormant qexp Project bindings."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.commands.task import submit
from qqtools.plugins.qexp.runtime import maintenance_outbox as maintenance_outbox_module
from qqtools.plugins.qexp.runtime import maintenance_service as maintenance_module
from qqtools.plugins.qexp.runtime import project_activation as journal
from qqtools.plugins.qexp.runtime.group_discovery import discovery as group_service
from qqtools.plugins.qexp.runtime.group_discovery import locator
from qqtools.plugins.qexp.runtime.locks import group_writer_lock
from qqtools.plugins.qexp.runtime.maintenance import advance_maintenance_work
from qqtools.plugins.qexp.runtime.observation import maintenance as observation_maintenance
from qqtools.plugins.qexp.runtime.observation import projection as observation_projection
from qqtools.plugins.qexp.runtime.project_activation import (
    activation_checkpoint_path,
    activation_event_path,
    project_activation_transaction,
    publish_project_activation,
    read_project_activation,
    read_project_activation_events,
    recover_project_activation,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from tests.helpers.qexp_discovery import isolated_group


def _activation(cfg) -> dict[str, object]:
    return read_project_activation(cfg.shared_root)["project_activation"]


def test_activation_checkpoint_retains_epoch_and_serializes_publishers(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    initial = read_project_activation(cfg.shared_root)
    base_seq = initial["project_activation"]["sequence"] if initial is not None else 0

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(lambda index: publish_project_activation(cfg, f"test_{index}"), range(32)))

    persisted = _activation(cfg)
    epochs = {record["project_activation"]["epoch"] for record in records}
    sequences = sorted(record["project_activation"]["sequence"] for record in records)
    assert len(epochs) == 1
    assert sequences == list(range(base_seq + 1, base_seq + 33))
    assert persisted["epoch"] in epochs
    assert persisted["sequence"] == base_seq + 32
    assert persisted["reason"].startswith("test_")

    events = read_project_activation_events(
        cfg.shared_root, epoch=persisted["epoch"], after_sequence=base_seq, limit=64
    )
    assert [event["project_activation_event"]["sequence"] for event in events] == list(
        range(base_seq + 1, base_seq + 33)
    )


def test_activation_replay_rejects_a_missing_suffix_event(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    first = publish_project_activation(cfg, "first")["project_activation"]
    second = publish_project_activation(cfg, "second")["project_activation"]
    activation_event_path(cfg.shared_root, first["epoch"], first["sequence"]).unlink()

    with pytest.raises((RuntimeError, ValueError, FileNotFoundError)):
        read_project_activation_events(
            cfg.shared_root, epoch=first["epoch"], after_sequence=first["sequence"] - 1, limit=2
        )
    assert _activation(cfg)["sequence"] == second["sequence"]
    activation_event_path(cfg.shared_root, second["epoch"], second["sequence"]).unlink()
    with pytest.raises(RuntimeError, match="missing event"):
        recover_project_activation(cfg.shared_root)


def test_event_write_failure_never_advances_the_visible_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    before = read_project_activation(cfg.shared_root)
    from qqtools.plugins.qexp.runtime import project_activation as activation_module

    original_replace = activation_module.atomic_replace

    def fail_event(path, value):
        if path.parent.parent.name == "events":
            raise OSError("event storage unavailable")
        return original_replace(path, value)

    monkeypatch.setattr(activation_module, "atomic_replace", fail_event)
    with pytest.raises(OSError, match="event storage unavailable"):
        publish_project_activation(cfg, "interrupted")

    assert read_project_activation(cfg.shared_root) == before


def test_activation_transaction_hides_prepared_event_until_truth_handoff(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    before = read_project_activation(cfg.shared_root)

    with project_activation_transaction(cfg, "covered_change") as prepared:
        activation = prepared["project_activation"]
        assert read_project_activation(cfg.shared_root) == before
        assert activation_event_path(cfg.shared_root, activation["epoch"], activation["sequence"]).is_file()

    assert _activation(cfg) == activation


@pytest.mark.parametrize("field", ["reason", "identity"])
def test_mutating_transaction_view_cannot_change_the_prepared_event(tmp_path, field):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    before = _activation(cfg)
    with pytest.raises(RuntimeError, match="did not commit its pending record"):
        with project_activation_transaction(cfg, "original") as record:
            view = record["project_activation"]
            if field == "identity":
                view["identity"]["project_id"] = "another-project"
            else:
                view["reason"] = "altered"

    committed = _activation(cfg)
    assert committed["identity"] == before["identity"]
    assert committed["reason"] == "original"
    assert committed["sequence"] == before["sequence"] + 1
    event = read_json(activation_event_path(cfg.shared_root, committed["epoch"], committed["sequence"]))
    assert event["project_activation_event"] == committed
    assert recover_project_activation(cfg.shared_root) == {"project_activation": committed}


def test_checkpoint_failure_is_recovered_before_the_next_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    before = read_project_activation(cfg.shared_root)
    before_seq = before["project_activation"]["sequence"] if before is not None else 0
    from qqtools.plugins.qexp.runtime import project_activation as activation_module

    original_replace = activation_module.atomic_replace
    failed = False

    def fail_checkpoint_once(path, value):
        nonlocal failed
        if path == activation_checkpoint_path(cfg.shared_root) and not failed:
            failed = True
            raise OSError("checkpoint storage unavailable")
        return original_replace(path, value)

    monkeypatch.setattr(activation_module, "atomic_replace", fail_checkpoint_once)
    with pytest.raises(OSError, match="checkpoint storage unavailable"):
        publish_project_activation(cfg, "interrupted")

    assert read_project_activation(cfg.shared_root) == before
    recovered = recover_project_activation(cfg.shared_root)["project_activation"]
    assert recovered["reason"] == "interrupted"
    second = publish_project_activation(cfg, "next")["project_activation"]
    assert second["epoch"] == recovered["epoch"]
    assert second["sequence"] == recovered["sequence"] + 1
    events = read_project_activation_events(
        cfg.shared_root,
        epoch=second["epoch"],
        after_sequence=before_seq,
        limit=2,
    )
    assert [event["project_activation_event"]["reason"] for event in events] == ["interrupted", "next"]


def test_checkpoint_without_event_rotates_to_a_replayable_epoch(tmp_path: Path) -> None:
    import shutil

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    shutil.rmtree(cfg.shared_root / "operations" / "project-activation-v1" / "events", ignore_errors=True)
    legacy_epoch = "12345678123456781234567812345678"
    project_id = read_json(cfg.shared_root / "project" / "identity.json")["project"]["project_id"]
    atomic_replace(
        activation_checkpoint_path(cfg.shared_root),
        {
            "project_activation": {
                "version": 1,
                "identity": {"project_id": project_id},
                "epoch": legacy_epoch,
                "sequence": 7,
                "reason": "legacy_checkpoint",
                "updated_at": "2026-09-25T00:00:00+00:00",
            }
        },
    )

    with pytest.raises(RuntimeError, match="missing event"):
        read_project_activation(cfg.shared_root)
    reconstructed = recover_project_activation(cfg.shared_root)["project_activation"]

    assert reconstructed["epoch"] != legacy_epoch
    assert reconstructed["sequence"] == 1
    assert reconstructed["reason"] == "checkpoint_reconstruction"
    assert (
        read_project_activation_events(
            cfg.shared_root,
            epoch=reconstructed["epoch"],
            after_sequence=0,
            limit=1,
        )[0]["project_activation_event"]
        == reconstructed
    )


def test_corrupt_activation_checkpoint_fails_closed_without_replacement(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    path = activation_checkpoint_path(cfg.shared_root)
    atomic_replace(
        path,
        {
            "project_activation": {
                "version": 1,
                "identity": {"project_id": "wrong-project"},
                "epoch": "0" * 32,
                "sequence": 9,
                "reason": "submission_commit",
                "updated_at": "2026-09-25T00:00:00+00:00",
            }
        },
    )
    before = path.read_bytes()

    with pytest.raises((RuntimeError, ValueError)):
        publish_project_activation(cfg, "submission_commit")

    assert path.read_bytes() == before


def test_submission_commit_advances_project_activation(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    before = _activation(cfg)

    submit(cfg, ["echo", "first"])
    first = _activation(cfg)
    submit(cfg, ["echo", "second"])
    second = _activation(cfg)

    assert first["epoch"] == before["epoch"]
    assert first["sequence"] > before["sequence"]
    assert first["reason"] == "submission_commit"
    assert second["epoch"] == first["epoch"]
    assert second["sequence"] > first["sequence"]
    assert second["reason"] == "submission_commit"


def test_group_transition_publishes_locator_and_wakes_project(tmp_path: Path) -> None:
    cfg = isolated_group(tmp_path, tail=0)

    before = _activation(cfg)

    with group_writer_lock(cfg, "experiment"):
        assert (
            group_service.publish_group_locator_for_transition(
                cfg,
                "experiment",
                "control",
                "task_change",
            )
            is not None
        )
    published = _activation(cfg)

    with group_writer_lock(cfg, "experiment"), pytest.raises(ValueError, match="unsupported Group service lane"):
        group_service.publish_group_locator_for_transition(cfg, "experiment", "invalid", "task_change")

    assert _activation(cfg) == published
    assert published["epoch"] == before["epoch"]
    assert published["sequence"] == before["sequence"] + 1
    assert published["reason"] == "group_locator_control"


def test_fenced_group_locator_failure_stops_transition_after_wake(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = isolated_group(tmp_path, tail=0)

    def unavailable(*_args, **_kwargs):
        raise OSError("locator storage unavailable")

    monkeypatch.setattr(locator, "publish_group_locator_locked", unavailable)

    with group_writer_lock(cfg, "experiment"), pytest.raises(OSError, match="locator storage unavailable"):
        group_service.publish_group_locator_for_transition(
            cfg,
            "experiment",
            "maintenance",
            "metadata_cleanup",
        )

    assert _activation(cfg)["reason"] == "group_locator_maintenance"


def test_observation_rebuild_request_commits_wake_after_state_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = isolated_group(tmp_path, tail=0)
    before = read_project_activation(cfg.shared_root)
    original_write = observation_projection.write_state
    published = []

    def observe_write(project_cfg, state):
        published.append(read_project_activation(project_cfg.shared_root))
        return original_write(project_cfg, state)

    monkeypatch.setattr(observation_projection, "write_state", observe_write)

    result = observation_maintenance.request_rebuild(cfg)

    assert result["reason"] == "rebuild_requested"
    assert published == [before]
    assert _activation(cfg)["sequence"] == before["project_activation"]["sequence"] + 1
    assert _activation(cfg)["reason"] == "observation_rebuild_request"


def test_business_wake_provenance_survives_crash_before_descriptor_activation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = isolated_group(tmp_path, tail=0)
    action = lambda: observation_maintenance.request_rebuild(cfg)
    expected_reason = "observation_rebuild_request"

    real_activate = maintenance_outbox_module.activate_work

    def crash_after_business_wake(*_args, **_kwargs):
        raise OSError("synthetic producer exit")

    monkeypatch.setattr(maintenance_outbox_module, "activate_work", crash_after_business_wake)
    with pytest.raises(OSError, match="synthetic producer exit"):
        action()
    committed = _activation(cfg)
    assert committed["reason"] == expected_reason
    monkeypatch.setattr(maintenance_outbox_module, "activate_work", real_activate)
    monkeypatch.setattr(
        maintenance_module,
        "_advance_projection_work",
        lambda *_args, **_kwargs: {"state": "completed", "proof": {"source": "test"}},
    )

    advance_maintenance_work(cfg, reservation_runtime_root=cfg.runtime_root)

    recovered = _activation(cfg)
    assert recovered["sequence"] == committed["sequence"]
    assert recovered["reason"] == expected_reason


def test_business_wake_provenance_upgrades_reused_prepared_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = isolated_group(tmp_path, tail=0)
    prepared = maintenance_outbox_module.prepare_target_work(
        cfg,
        kind="task_observation",
        target_id="project",
        phase="rebuild_request",
    )
    assert prepared["state"] == "prepared"
    assert prepared["cursor"] == {}
    real_activate = maintenance_outbox_module.activate_work

    def crash_after_business_wake(*_args, **_kwargs):
        raise OSError("synthetic producer exit")

    monkeypatch.setattr(maintenance_outbox_module, "activate_work", crash_after_business_wake)
    with pytest.raises(OSError, match="synthetic producer exit"):
        observation_maintenance.request_rebuild(cfg)
    committed = _activation(cfg)
    assert committed["reason"] == "observation_rebuild_request"
    persisted = maintenance_outbox_module.read_work(
        cfg,
        kind="task_observation",
        target_id="project",
        work_generation=prepared["identity"]["work_generation"],
    )
    assert persisted is not None
    assert persisted["cursor"]["activation_mode"] == "business"

    monkeypatch.setattr(maintenance_outbox_module, "activate_work", real_activate)
    monkeypatch.setattr(
        maintenance_module,
        "_advance_projection_work",
        lambda *_args, **_kwargs: {"state": "completed", "proof": {"source": "test"}},
    )
    advance_maintenance_work(cfg, reservation_runtime_root=cfg.runtime_root)

    recovered = _activation(cfg)
    assert recovered["sequence"] == committed["sequence"]
    assert recovered["reason"] == "observation_rebuild_request"


def test_prepared_descriptor_before_business_transaction_recovers_with_maintenance_wake(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = isolated_group(tmp_path, tail=0)
    obs_state = observation_projection.read_state(cfg)
    observation_projection.write_state(cfg, {**obs_state, "dirty": True})
    before = _activation(cfg)

    @contextmanager
    def crash_before_business_transaction(*_args, **_kwargs):
        raise OSError("synthetic pre-transaction exit")
        yield

    real_transaction = observation_maintenance.project_activation_transaction
    monkeypatch.setattr(
        observation_maintenance,
        "project_activation_transaction",
        crash_before_business_transaction,
    )
    with pytest.raises(OSError, match="synthetic pre-transaction exit"):
        observation_maintenance.request_rebuild(cfg)
    monkeypatch.setattr(
        observation_maintenance,
        "project_activation_transaction",
        real_transaction,
    )
    monkeypatch.setattr(
        maintenance_module,
        "_advance_projection_work",
        lambda *_args, **_kwargs: {"state": "completed", "proof": {"source": "test"}},
    )

    prepared = maintenance_outbox_module.prepare_target_work(
        cfg,
        kind="task_observation",
        target_id="project",
        phase="rebuild_request",
    )
    assert prepared["cursor"].get("activation_mode") is None
    for _ in range(32):
        advance_maintenance_work(cfg, reservation_runtime_root=cfg.runtime_root)
        current = maintenance_outbox_module.read_work(
            cfg,
            kind="task_observation",
            target_id="project",
            work_generation=prepared["identity"]["work_generation"],
        )
        assert current is not None
        if current["state"] != "prepared":
            break
    else:
        raise AssertionError("prepared task_observation descriptor was not recovered")

    recovered = _activation(cfg)
    assert recovered["sequence"] > before["sequence"]
    assert recovered["reason"].startswith("mw:")


def test_uninitialized_project_has_no_activation_checkpoint(tmp_path: Path) -> None:
    root = tmp_path / "missing"

    assert read_project_activation(root) is None
    assert not activation_checkpoint_path(root).exists()


def test_activation_transaction_fences_before_recovery_or_publication(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    before = read_project_activation(cfg.shared_root)
    activation_root = cfg.shared_root / "operations" / "project-activation-v1"
    before_files = {
        path.relative_to(activation_root): path.read_bytes() for path in activation_root.rglob("*") if path.is_file()
    }

    def fenced() -> None:
        raise RuntimeError("executor epoch fenced")

    with pytest.raises(RuntimeError, match="epoch fenced"):
        with project_activation_transaction(cfg, "group_locator_control", before_write=fenced):
            raise AssertionError("fenced transaction entered its body")

    assert read_project_activation(cfg.shared_root) == before
    assert {
        path.relative_to(activation_root): path.read_bytes() for path in activation_root.rglob("*") if path.is_file()
    } == before_files


def _stage_activation(cfg, **changes):
    previous = _activation(cfg)
    activation = {**previous, "sequence": previous["sequence"] + 1, **changes}
    atomic_replace(journal.activation_pending_path(cfg.shared_root), {"project_activation_pending": activation})
    return activation


def _repair(cfg, require_current=lambda: None):
    journal.recover_pending_activation(
        cfg.shared_root, journal.read_project_id(cfg.shared_root), require_current=require_current
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("sequence", True),
        ("version", True),
        ("reason", ""),
        ("extra", None),
        ("identity", {"project_id": "wrong"}),
        ("updated_at", "invalid"),
    ],
)
def test_activation_envelopes_reject_the_same_malformed_body(tmp_path, field, value):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    activation = _activation(cfg)
    project = activation["identity"]["project_id"]
    body = {**activation, field: value}
    with pytest.raises(ValueError):
        journal._validate_event(
            {"project_activation_event": body},
            project_id=project,
            epoch=activation["epoch"],
            sequence=activation["sequence"],
        )
    with pytest.raises(ValueError):
        journal._validate_pending({"project_activation_pending": body}, project)
    with pytest.raises(ValueError):
        journal._validate_checkpoint({"project_activation": body}, project)


@pytest.mark.parametrize("case", ["gap", "compacted", "snapshot_only", "conflict"])
def test_pending_activation_requires_contiguous_evidence(tmp_path, case):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    root = cfg.shared_root
    previous = _activation(cfg)
    if case in ("compacted", "snapshot_only"):
        journal.compact_project_activation(root)
    pending = _stage_activation(cfg)
    if case == "gap":
        activation_event_path(root, previous["epoch"], previous["sequence"]).unlink()
    elif case == "snapshot_only":
        _stage_activation(cfg, sequence=1)
        activation_checkpoint_path(root).unlink()
    elif case == "conflict":
        atomic_replace(
            activation_event_path(root, pending["epoch"], pending["sequence"]),
            {"project_activation_event": {**pending, "reason": "wrong"}},
        )
    else:
        _repair(cfg)
        assert _activation(cfg) == pending
        assert not journal.has_pending_project_activation(root)
        return
    evidence = journal.activation_pending_path(root).read_bytes()
    with pytest.raises(RuntimeError, match="missing event|no matching checkpoint|conflicts"):
        _repair(cfg)
    assert journal.activation_pending_path(root).read_bytes() == evidence
    if case == "snapshot_only":
        assert not activation_checkpoint_path(root).exists()
    else:
        assert read_json(activation_checkpoint_path(root))["project_activation"] == previous


@pytest.mark.parametrize("layout", ["absent", "empty", "new", "old", "snapshot"])
def test_reconstruction_retry_requires_a_legacy_origin(tmp_path, layout):
    import shutil
    import uuid

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    root = cfg.shared_root
    previous = _activation(cfg)
    events = activation_event_path(root, previous["epoch"], previous["sequence"]).parent.parent
    if layout == "snapshot":
        journal.compact_project_activation(root)
    pending = _stage_activation(cfg, reason="checkpoint_reconstruction", epoch=uuid.uuid4().hex, sequence=1)
    if layout != "old":
        shutil.rmtree(events)
    if layout == "empty":
        events.mkdir()
    elif layout == "new":
        atomic_replace(activation_event_path(root, pending["epoch"], 1), {"project_activation_event": pending})
    if layout in ("old", "snapshot"):
        with pytest.raises(RuntimeError, match="reconstruction conflicts"):
            _repair(cfg)
        assert journal.has_pending_project_activation(root)
        assert _activation(cfg) == previous
    else:
        _repair(cfg)
        assert _activation(cfg) == pending
        assert recover_project_activation(root) == {"project_activation": pending}


@pytest.mark.parametrize("already_visible", [False, True])
def test_recovery_reestablishes_directory_barriers_before_retirement(tmp_path, monkeypatch, already_visible):
    from qqtools.plugins.qexp.runtime import store

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    root = cfg.shared_root
    previous = _activation(cfg)
    pending = _stage_activation(cfg)
    event = activation_event_path(root, pending["epoch"], pending["sequence"])
    atomic_replace(event, {"project_activation_event": pending})
    checkpoint = activation_checkpoint_path(root)
    if already_visible:
        atomic_replace(checkpoint, {"project_activation": pending})
    inode = checkpoint.stat().st_ino
    sync = store.sync_directory_fenced

    def fail_barrier(path):
        if path == (checkpoint.parent if already_visible else event.parent):
            raise OSError("interrupted directory sync")
        sync(path)

    with monkeypatch.context() as m:
        m.setattr(store, "sync_directory_fenced", fail_barrier)
        for _ in range(2):
            with pytest.raises(store.AtomicReplaceError):
                _repair(cfg)
            assert journal.has_pending_project_activation(root)
            assert _activation(cfg) == (pending if already_visible else previous)
    _repair(cfg)
    assert not journal.has_pending_project_activation(root)
    assert _activation(cfg) == pending
    if already_visible:
        assert checkpoint.stat().st_ino == inode


def test_activation_recovery_respects_writer_identity_and_fences(tmp_path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    root = cfg.shared_root
    before = _activation(cfg)
    with project_activation_transaction(cfg, "busy"):
        _repair(cfg)
        assert journal.has_pending_project_activation(root)
        assert _activation(cfg) == before
    previous = _activation(cfg)
    pending = _stage_activation(cfg)
    with pytest.raises(RuntimeError, match="identity changed"):
        journal.recover_pending_activation(root, "wrong", require_current=lambda: None)

    def fence():
        if activation_event_path(root, pending["epoch"], pending["sequence"]).exists():
            raise RuntimeError("lost authority")

    with pytest.raises(RuntimeError, match="lost authority"):
        _repair(cfg, fence)
    assert _activation(cfg) == previous
    assert journal.has_pending_project_activation(root)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(_repair, [cfg, cfg]))
    assert _activation(cfg) == pending
    assert not journal.has_pending_project_activation(root)


def test_group_truth_survives_interrupted_checkpoint(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.commands.group import group_control
    from qqtools.plugins.qexp.runtime.paths import group_path

    cfg = isolated_group(tmp_path, tail=0)
    root = cfg.shared_root
    previous = _activation(cfg)
    replace = journal.atomic_replace

    def cut(path, value):
        if path == activation_checkpoint_path(root):
            raise OSError("checkpoint interrupted")
        return replace(path, value)

    with monkeypatch.context() as m:
        m.setattr(journal, "atomic_replace", cut)
        with pytest.raises(OSError, match="checkpoint interrupted"):
            group_control(cfg, "experiment", "pause", reservation_runtime_root=tmp_path / "runtime")
    path = group_path(root, "experiment")
    assert read_json(path)["group"]["dispatch_state"] == "paused"
    committed = path.read_bytes()
    assert _activation(cfg) == previous
    _repair(cfg)
    assert _activation(cfg)["reason"] == "group_dispatch_change"
    assert path.read_bytes() == committed


def test_pending_probe_does_not_recreate_a_missing_writer_lock(tmp_path):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    previous = _activation(cfg)
    _stage_activation(cfg)
    lock = cfg.shared_root / "locks" / "project-activation-v1.lock"
    lock.unlink()
    _repair(cfg)
    assert not lock.exists()
    assert journal.has_pending_project_activation(cfg.shared_root)
    assert _activation(cfg) == previous
