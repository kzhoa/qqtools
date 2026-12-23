"""Integration tests for read-only ``idle_config`` I/O, ``O_NOFOLLOW``, 64 KiB cap, and strict v1 status."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import IdleJobState, InstanceId, Revision, RuntimeId
from qqtools.plugins.qexp.machine.capacity import CapacityLedger
from qqtools.plugins.qexp.machine.errors import MachineConfigError
from qqtools.plugins.qexp.machine.idle_config import (
    IDLE_CONFIG_MAX_BYTES,
    MAX_IDLE_STATUS_BYTES,
    IdleJobConfig,
    assess_idle_job_capability,
    load_idle_job_config_readonly,
    read_idle_job_status_readonly,
)
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.storage import read_only_guard

_RID = RuntimeId("a" * 64)
_OTHER_RID = RuntimeId("b" * 64)
_INST = InstanceId("1" * 32)
_OTHER_INST = InstanceId("2" * 32)
_BASE_EPOCH = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc).timestamp()


def _make_paths(tmp_path: Path) -> MachinePaths:
    return MachinePaths.resolve(tmp_path / "rt", allow_volatile_for_test=True)


def _v1_status(
    *,
    state: str = "waiting",
    reason: str = "idle_delay",
    runtime_id: str | None = _RID.value,
    **overrides: object,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "version": 1,
        "state": state,
        "reason": reason,
        "configured_gpu_ids": [-1],
        "resolved_gpu_ids": [3],
        "process": None,
        "started_at": None,
        "last_exit_reason": None,
        "next_retry_at": None,
        "log_path": None,
        "config_revision": 1,
        "supervision_active": False,
        "runtime_id": runtime_id,
        "failure_count": 0,
    }
    payload.update(overrides)
    return payload


def _envelope(inner: dict[str, object] | None = None, **extras: object) -> dict[str, object]:
    env: dict[str, object] = {
        "schema_version": 2,
        "startup_sequence": 4,
        "sample_seq": 19,
        "idle_job_status": _v1_status() if inner is None else inner,
    }
    env.update(extras)
    return env


def _demand_detail(
    *,
    observed_at: str = "2026-12-20T12:00:00Z",
    since: str | None = "2026-12-20T11:58:00Z",
    agent_instance_id: str = _INST.value,
    code: object = "demand_census_unknown",
    reason: object = "lock_busy",
    project_count: int | None = 1,
    projects: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    if projects is None and project_count == 1:
        projects = [
            {
                "project_id": "proj-alpha",
                "migration": None,
                "phase": None,
                "state": None,
                "last_progress_at": "2026-12-20T11:59:00Z",
                "detail_command": "qexp status --project proj-alpha",
                "blocker": "lock_busy",
                "machines": ["node-a"],
                "evidence_path": "evidence/proj-alpha/a1.json",
            }
        ]
    detail: dict[str, object] = {
        "code": code,
        "agent_instance_id": agent_instance_id,
        "observed_at": observed_at,
        "since": since,
        "project_count": project_count,
        "projects": [] if projects is None else projects,
    }
    if reason is not None:
        detail["reason"] = reason
    return detail


def _interval_detail(
    *,
    elapsed: float = 42.5,
    reset_at: str = "2026-12-20T11:59:17Z",
    stopped_at: str = "2026-12-20T11:50:00Z",
) -> dict[str, object]:
    return {
        "idle_elapsed_seconds": elapsed,
        "last_reset": {"check": "demand_revision_changed", "elapsed_seconds": 12.0, "reset_at": reset_at},
        "last_stop": {"check": "busy", "instance_id": "idle-1", "stopped_at": stopped_at},
    }


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


# ---------------------------------------------------------------------------
# Zero-write / read_only_guard() guarantees
# ---------------------------------------------------------------------------


def test_readonly_missing_runtime_creates_nothing(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    with read_only_guard("test_missing"):
        assert load_idle_job_config_readonly(paths) is None
        obs = read_idle_job_status_readonly(paths)
        assert obs.present is False
        assert obs.valid is False
        assert obs.status is None
    assert not paths.root.exists()


def test_readonly_valid_config_and_status_under_guard(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    cfg = IdleJobConfig(revision=Revision(2), enabled=True, command="python -m idle", gpu_ids=(-1,))
    _write_json(paths.idle_job_config_file, cfg.to_dict())
    _write_json(
        paths.idle_job_status_file,
        _envelope(
            _v1_status(state="waiting", reason="unknown_demand"),
            instance_id=_INST.value,
            runtime_id=_RID.value,
            published_at="2026-12-20T12:00:00Z",
            idle_job_demand_detail=_demand_detail(),
            idle_job_interval_detail=_interval_detail(),
        ),
    )

    with read_only_guard("test_valid_readonly"):
        loaded = load_idle_job_config_readonly(paths)
        obs = read_idle_job_status_readonly(paths, agent_instance_id=_INST, now=_BASE_EPOCH + 30.0)
        lease_obs = CapacityLedger(paths).observe_preemptible_lease_readonly()
        view = assess_idle_job_capability(
            config=loaded,
            lease_observation=lease_obs,
            status_observation=obs,
            agent_live=True,
            runtime_id=_RID,
            now=_BASE_EPOCH + 30.0,
        )

    assert loaded == cfg
    assert obs.present is True
    assert obs.valid is True
    assert obs.schema_version == 2
    assert obs.startup_sequence == 4
    assert obs.sample_seq == 19
    assert obs.instance_id == _INST.value
    assert obs.runtime_id == _RID.value
    assert obs.state is IdleJobState.WAITING
    assert obs.reason == "unknown_demand"
    assert obs.demand_detail is not None
    assert obs.demand_detail["live"] is True
    assert obs.demand_detail["elapsed_seconds"] == pytest.approx(150.0)
    assert obs.interval_detail is not None
    assert obs.interval_detail["idle_elapsed_seconds"] == 42.5
    assert obs.warnings == ()
    assert view.status == "unknown"
    assert view.code == "preemptible_lease_uninitialized"
    assert not paths.locks_dir.exists()


# ---------------------------------------------------------------------------
# O_NOFOLLOW symlink & non-regular file rejection
# ---------------------------------------------------------------------------


def test_symlink_and_nondir_rejection(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    real_dir = tmp_path / "real-idle"
    real_dir.mkdir(parents=True)
    cfg = IdleJobConfig(revision=Revision(1), enabled=False)
    _write_json(real_dir / "config.json", cfg.to_dict())
    _write_json(real_dir / "status.json", _envelope())

    paths.root.mkdir(parents=True)
    os.symlink(real_dir, paths.idle_job_dir)
    with read_only_guard("test_symlink_dir"):
        with pytest.raises(MachineConfigError) as exc_info:
            load_idle_job_config_readonly(paths)
        assert exc_info.value.code == "idle_job_config_corrupt"
        obs = read_idle_job_status_readonly(paths)
        assert obs.present is True
        assert obs.valid is False
        assert obs.error_code == "symlink_rejected"

    paths.idle_job_dir.unlink()
    paths.idle_job_dir.mkdir()
    os.symlink(real_dir / "config.json", paths.idle_job_config_file)
    os.symlink(real_dir / "status.json", paths.idle_job_status_file)
    with read_only_guard("test_symlink_files"):
        with pytest.raises(MachineConfigError) as exc_info:
            load_idle_job_config_readonly(paths)
        assert exc_info.value.code == "idle_job_config_corrupt"
        obs = read_idle_job_status_readonly(paths)
        assert obs.present is True
        assert obs.valid is False
        assert obs.error_code == "symlink_rejected"

    paths.idle_job_status_file.unlink()
    paths.idle_job_status_file.mkdir()
    with read_only_guard("test_dir_as_status"):
        obs = read_idle_job_status_readonly(paths)
        assert obs.present is True
        assert obs.valid is False
        assert obs.error_code == "invalid_file_type"


# ---------------------------------------------------------------------------
# Byte-size caps (16 KiB config, 64 KiB status)
# ---------------------------------------------------------------------------


def test_size_caps_enforced(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    paths.idle_job_dir.mkdir(parents=True)

    paths.idle_job_config_file.write_bytes(b"{" + b" " * IDLE_CONFIG_MAX_BYTES + b"}")
    with pytest.raises(MachineConfigError) as exc_info:
        load_idle_job_config_readonly(paths)
    assert exc_info.value.code == "idle_job_config_corrupt"

    base_bytes = json.dumps(_envelope()).encode("utf-8")
    exact_payload = base_bytes + b" " * (MAX_IDLE_STATUS_BYTES - len(base_bytes))
    assert len(exact_payload) == MAX_IDLE_STATUS_BYTES
    paths.idle_job_status_file.write_bytes(exact_payload)
    assert read_idle_job_status_readonly(paths).valid is True

    paths.idle_job_status_file.write_bytes(exact_payload + b" ")
    obs_big = read_idle_job_status_readonly(paths)
    assert obs_big.present is True
    assert obs_big.valid is False
    assert obs_big.error_code == "record_too_large"


# ---------------------------------------------------------------------------
# Outer & inner strict v1 validation (including required outer metadata)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_envelope",
    [
        {},
        {"idle_job_status": _v1_status()},  # missing schema_version, startup_sequence, sample_seq
        {"startup_sequence": 1, "sample_seq": 1, "idle_job_status": _v1_status()},  # missing schema_version
        {"schema_version": 2, "sample_seq": 1, "idle_job_status": _v1_status()},  # missing startup_sequence
        {"schema_version": 2, "startup_sequence": 1, "idle_job_status": _v1_status()},  # missing sample_seq
        _envelope(extra_key=1),
        _envelope(schema_version=1),
        _envelope(schema_version=True),
        _envelope(startup_sequence=0),
        _envelope(startup_sequence=True),
        _envelope(sample_seq=0),
        _envelope(sample_seq=-1),
        _envelope(sample_seq=True),
        _envelope(published_at="not-a-timestamp"),
        _envelope(_v1_status(runtime_id=_RID.value), runtime_id=_OTHER_RID.value),
        _envelope({**_v1_status(), "startup_sequence": 1}),
        _envelope(_v1_status(version=2)),
        _envelope(_v1_status(version=True)),
        _envelope(_v1_status(state="launching")),
        _envelope(_v1_status(reason="")),
        _envelope(_v1_status(configured_gpu_ids=[-2])),
        _envelope(_v1_status(resolved_gpu_ids=[0, 0])),
        _envelope(_v1_status(resolved_gpu_ids=[True])),
        _envelope(_v1_status(supervision_active=1)),
        _envelope(_v1_status(failure_count=-1)),
        _envelope(_v1_status(failure_count=False)),
        _envelope(_v1_status(next_retry_at=True)),
        _envelope(_v1_status(started_at="2026-12-20 12:00:00")),
    ],
)
def test_strict_outer_and_inner_v1_rejections(tmp_path: Path, bad_envelope: dict[str, object]) -> None:
    paths = _make_paths(tmp_path)
    _write_json(paths.idle_job_status_file, bad_envelope)
    obs = read_idle_job_status_readonly(paths)
    assert obs.present is True
    assert obs.valid is False
    assert obs.state is IdleJobState.UNKNOWN
    assert obs.error_code == "malformed_status"


def test_demand_detail_liveness_0_to_60s_and_since(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    _write_json(
        paths.idle_job_status_file,
        _envelope(
            _v1_status(state="waiting", reason="unknown_demand"),
            idle_job_demand_detail=_demand_detail(observed_at="2026-12-20T12:00:00Z", since="2026-12-20T11:58:00Z"),
        ),
    )

    at_0 = read_idle_job_status_readonly(paths, agent_instance_id=_INST, now=_BASE_EPOCH)
    assert at_0.demand_detail is not None
    assert at_0.demand_detail["live"] is True
    assert at_0.demand_detail["elapsed_seconds"] == pytest.approx(120.0)

    at_60 = read_idle_job_status_readonly(paths, agent_instance_id=_INST, now=_BASE_EPOCH + 60.0)
    assert at_60.demand_detail is not None
    assert at_60.demand_detail["live"] is True
    assert at_60.demand_detail["elapsed_seconds"] == pytest.approx(180.0)

    stale = read_idle_job_status_readonly(paths, agent_instance_id=_INST, now=_BASE_EPOCH + 60.1)
    assert stale.demand_detail is not None
    assert stale.demand_detail["live"] is False
    assert stale.demand_detail["elapsed_seconds"] is None

    future = read_idle_job_status_readonly(paths, agent_instance_id=_INST, now=_BASE_EPOCH - 0.1)
    assert future.demand_detail is not None
    assert future.demand_detail["live"] is False
    assert future.demand_detail["elapsed_seconds"] is None

    wrong_agent = read_idle_job_status_readonly(paths, agent_instance_id=_OTHER_INST, now=_BASE_EPOCH + 10.0)
    assert wrong_agent.demand_detail is not None
    assert wrong_agent.demand_detail["live"] is False
    assert wrong_agent.demand_detail["elapsed_seconds"] is None


@pytest.mark.parametrize(
    "bad_demand",
    [
        _demand_detail(code="demand_census_unknown", reason=[]),
        _demand_detail(code=[], reason=None),
        _demand_detail(
            projects=[
                {
                    "project_id": "p1",
                    "migration": None,
                    "phase": [],
                    "state": None,
                    "last_progress_at": None,
                    "detail_command": None,
                }
            ]
        ),
        _demand_detail(
            projects=[
                {
                    "project_id": "p1",
                    "migration": None,
                    "phase": None,
                    "state": None,
                    "last_progress_at": None,
                    "detail_command": None,
                    "evidence_path": "../escape",
                }
            ]
        ),
    ],
)
def test_malformed_optional_demand_detail_never_crashes(tmp_path: Path, bad_demand: dict[str, object]) -> None:
    paths = _make_paths(tmp_path)
    _write_json(
        paths.idle_job_status_file,
        _envelope(_v1_status(state="waiting", reason="unknown_demand"), idle_job_demand_detail=bad_demand),
    )
    obs = read_idle_job_status_readonly(paths, agent_instance_id=_INST, now=_BASE_EPOCH + 10.0)
    assert obs.valid is True
    assert obs.demand_detail is None
    assert "invalid_demand_detail" in obs.warnings


def test_demand_detail_since_after_observed_masking_and_interval_warning(tmp_path: Path) -> None:
    paths = _make_paths(tmp_path)
    _write_json(
        paths.idle_job_status_file,
        _envelope(
            _v1_status(state="stopping", reason="unknown_demand"),
            idle_job_demand_detail=_demand_detail(observed_at="2026-12-20T12:00:00Z", since="2026-12-20T12:01:00Z"),
            idle_job_interval_detail={"idle_elapsed_seconds": -5.0, "last_reset": None, "last_stop": None},
        ),
    )
    obs = read_idle_job_status_readonly(paths, agent_instance_id=_INST, now=_BASE_EPOCH + 10.0)
    assert obs.demand_detail is not None
    assert obs.demand_detail["live"] is True
    assert obs.demand_detail["elapsed_seconds"] is None
    assert obs.interval_detail is None
    assert obs.warnings == ("invalid_interval_detail",)

    _write_json(
        paths.idle_job_status_file,
        _envelope(_v1_status(state="running", reason="running"), idle_job_demand_detail=_demand_detail()),
    )
    obs_masked = read_idle_job_status_readonly(paths, agent_instance_id=_INST, now=_BASE_EPOCH + 10.0)
    assert obs_masked.valid is True
    assert obs_masked.demand_detail is None
    assert obs_masked.warnings == ()
