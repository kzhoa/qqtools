"""v1.5.0 compatibility governance, canonical schema round-trip, and public CLI freeze verification.

Operational compatibility note:
- The Format-7 cutover from v1.4 is an L3 clean break (``QQTOOLS-COMPAT-0029`` retired).
- Unknown fields are intentionally fail-closed on canonical Format-7 records and wire schemas.
- Tests below verify **backward-compatible additive L1 deserialization** (for optional fields added
  within Format-7 / machine config schema v2) alongside strict rejection of unknown/corrupt fields,
  real ``ProjectAuditEngine`` output, and frozen public CLI JSON envelopes.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import tempfile
import tomllib
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.cli import parser as cli_parser
from qqtools.plugins.qexp.app.cli import spec as cli_spec
from qqtools.plugins.qexp.app.cli.output import registry as cli_output_registry
from qqtools.plugins.qexp.app.commands import init_agent_runtime, init_project, register_project
from qqtools.plugins.qexp.app.progress import policy as progress_policy_mod
from qqtools.plugins.qexp.entry import cli as entry_cli
from qqtools.plugins.qexp.isolation import codec as isolation_codec
from qqtools.plugins.qexp.isolation import contracts as isolation_contracts
from qqtools.plugins.qexp.machine import config as machine_config
from qqtools.plugins.qexp.project import _group_control_types as group_ctrl_types
from qqtools.plugins.qexp.project import config as project_config
from qqtools.plugins.qexp.project import execution_lifecycle as exec_lifecycle
from qqtools.plugins.qexp.project import task_cell
from qqtools.plugins.qexp.projections.runner import audit as runner_audit
from qqtools.plugins.qexp.projections.runner import contracts as runner_contracts

_UTC = "2026-12-24T12:00:00Z"
_REPO_ROOT = Path(__file__).resolve().parents[3]
_QEXP_SRC_ROOT = _REPO_ROOT / "src" / "qqtools" / "plugins" / "qexp"
_COMPAT_REGISTRY_PATH = _REPO_ROOT / "docs" / "spec" / "compatibility-registry.toml"
_COMPAT_MARKER_RE = re.compile(r"QQTOOLS-COMPAT-\d{4}")
_STALE_MIGRATION_PHRASES = ("external offline migration", "external migration tool")
_STALE_SANITIZER_ALLOWLIST = frozenset({"app/cli/output/views_admin.py"})


def _sample_digest(seed: str = "a") -> kernel.Digest:
    return kernel.Digest(seed * 64)


def _make_sample_task_aggregate(*, phase: str = "queued", live_progress: bool = False) -> task_cell.TaskAggregate:
    task_id = kernel.TaskId.from_entropy(b"\x01\x02\x03\x04\x05\x06\x07\x08")
    spec_ref = task_cell.TaskSpecRef(
        lane=kernel.Lane.GPU,
        requested_gpus=1,
        requested_cpus=None,
        working_directory="/tmp/work",
        spec_digest=_sample_digest("b"),
        inline_spec={"command": ["python", "-c", "print(1)"]},
    )
    placement = kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP)
    scheduling = task_cell.TaskSchedulingState(queue_rank=1)
    return task_cell.TaskAggregate(
        task_id=task_id,
        name="compat-smoke",
        created_at=_UTC,
        updated_at=_UTC,
        phase=phase,  # type: ignore[arg-type]
        phase_changed_at=_UTC,
        spec_ref=spec_ref,
        placement=placement,
        scheduling=scheduling,
        live_progress=live_progress,
    )


def _make_cell_snapshot(payload: dict[str, object], *, commit_nonce: str = "nonce-001") -> storage.CellSnapshot:
    digest = storage.canonical_json_digest(payload)
    return storage.CellSnapshot(
        cell_incarnation="inc-1",
        rev=1,
        prev_rev=0,
        prev_digest=None,
        tx_id="tx-001",
        commit_nonce=commit_nonce,
        payload_sha256=digest,
        envelope_sha256=digest,
        payload=payload,
    )


# ---------------------------------------------------------------------------
# 1. Backward-compatible additive L1 AgentConfig.log_max_bytes (strict extra keys)
# ---------------------------------------------------------------------------


def test_agent_config_log_max_bytes_additive_roundtrip_and_strict_keys() -> None:
    """Older v2 config JSON without ``log_max_bytes`` loads with default; unknown keys fail closed."""
    legacy_payload = {
        "schema_version": 2,
        "revision": 3,
        "machine_name": "node-a",
        "agent_mode": "daemon",
        "loop_interval_s": 5.0,
        "updated_at": _UTC,
    }
    loaded_legacy = machine_config.AgentConfig.from_dict(legacy_payload)
    assert loaded_legacy.log_max_bytes == machine_config.DEFAULT_LOG_MAX_BYTES == 10 * 1024 * 1024

    for valid_size in (machine_config.MIN_LOG_MAX_BYTES, machine_config.MAX_LOG_MAX_BYTES):
        cfg = machine_config.AgentConfig.from_dict({**legacy_payload, "log_max_bytes": valid_size})
        assert cfg.log_max_bytes == valid_size
        encoded = cfg.to_dict()
        assert encoded["log_max_bytes"] == valid_size
        assert machine_config.AgentConfig.from_dict(encoded) == cfg

    for invalid in (
        machine_config.MIN_LOG_MAX_BYTES - 1,
        machine_config.MAX_LOG_MAX_BYTES + 1,
        True,
        "1048576",
    ):
        with pytest.raises(machine_config.MachineConfigError) as exc_info:
            machine_config.AgentConfig.from_dict({**legacy_payload, "log_max_bytes": invalid})
        assert exc_info.value.code == "invalid_log_max_bytes"

    # Forward-compat across unknown keys is intentionally fail-closed.
    with pytest.raises(machine_config.MachineConfigError) as extra_exc:
        machine_config.AgentConfig.from_dict({**legacy_payload, "future_unknown_field": 1})
    assert extra_exc.value.code == "invalid_config_keys"


# ---------------------------------------------------------------------------
# 2. ProgressPolicy 8 KiB wire ceiling + write enforcement + legacy read tolerance
# ---------------------------------------------------------------------------


def test_progress_policy_enforces_8k_writes_roundtrips_and_reads_legacy_4096(tmp_path: Path) -> None:
    assert project_config.FIXED_PROGRESS_PAYLOAD_BYTES == 8192
    assert project_config.ProgressPolicy().max_payload_bytes == 8192

    for rejected_bytes in (4096, 16384):
        with pytest.raises(kernel.ValidationError) as build_exc:
            progress_policy_mod.build_progress_policy(max_payload_bytes=rejected_bytes, updated_at=_UTC)
        assert build_exc.value.code == "unsupported_progress_payload_limit"

    layout = project.ProjectLayout(tmp_path)
    store = storage.DurableStore()
    layout.project_dir.mkdir(parents=True, exist_ok=True)
    locks = project.ProjectLockManager(layout)
    for key in (locks.schema_key(), locks.project_config_key()):
        key.path.parent.mkdir(parents=True, exist_ok=True)
        key.path.touch(exist_ok=True)
    config_store = project_config.ProjectConfigStore(layout, storage=store, locks=locks)

    for rejected_bytes in (4096, 16384):
        with pytest.raises(kernel.ValidationError) as save_exc:
            config_store.save_progress_policy(
                project_config.ProgressPolicy(max_payload_bytes=rejected_bytes, updated_at=_UTC)
            )
        assert save_exc.value.code == "unsupported_progress_payload_limit"

    # Valid 8192 write persists and round-trips cleanly.
    saved = progress_policy_mod.set_progress_policy(
        layout,
        store=store,
        enabled=True,
        sample_interval_seconds=2.5,
        max_payload_bytes=8192,
        updated_at=_UTC,
    )
    assert saved.source == "configured"
    assert saved.max_payload_bytes == 8192
    assert saved.effective_max_payload_bytes == 8192
    reloaded = progress_policy_mod.show_progress_policy(layout, store=store)
    assert reloaded.max_payload_bytes == 8192
    assert reloaded.sample_interval_seconds == 2.5
    assert reloaded.effective_max_payload_bytes == 8192

    # Pre-existing persisted Format-7 progress-policy.json written with 4096 still reads cleanly.
    legacy_doc = {
        "schema_format": project.FORMAT_VERSION,
        "enabled": True,
        "sample_interval_seconds": 2.0,
        "max_payload_bytes": 4096,
        "live_progress_mode": "auto",
        "updated_at": _UTC,
    }
    layout.progress_policy_file.write_text(json.dumps(legacy_doc), encoding="utf-8")

    view = progress_policy_mod.show_progress_policy(layout, store=store)
    assert view.source == "configured"
    assert view.max_payload_bytes == 4096
    assert view.effective_max_payload_bytes == 8192
    assert view.to_dict()["effective_max_payload_bytes"] == 8192


# ---------------------------------------------------------------------------
# 3. Backward-compatible additive L1 PublishProgressRequestPayload.observed_at
# ---------------------------------------------------------------------------


def test_publish_progress_request_observed_at_additive_wire_roundtrip_and_strict_decode() -> None:
    """Older caller omitting ``observed_at`` decodes cleanly; unknown wire fields fail closed."""
    task_id = kernel.TaskId.from_entropy(b"\x11\x12\x13\x14\x15\x16\x17\x18")
    attempt_id = kernel.AttemptId(task_id=task_id, attempt_number=1)
    common = {
        "task_id": task_id,
        "attempt_id": attempt_id,
        "fencing_token": kernel.FencingToken(1),
        "producer_context_id": "ctx-1",
        "progress_seq": 7,
        "payload_json": '{"step":7}',
        "payload_digest": _sample_digest("c"),
    }

    wire = isolation_codec.SchemaCodec()
    req_legacy = isolation_contracts.PublishProgressRequestPayload(**common)
    raw_legacy = wire.encode_bytes(isolation_contracts.PublishProgressRequestPayload, req_legacy, max_bytes=4096)
    decoded_legacy_dict = json.loads(raw_legacy.decode("utf-8"))
    assert "observed_at" not in decoded_legacy_dict
    assert (
        wire.decode_bytes(isolation_contracts.PublishProgressRequestPayload, raw_legacy, max_bytes=4096) == req_legacy
    )

    req_new = isolation_contracts.PublishProgressRequestPayload(**common, observed_at=_UTC)
    raw_new = wire.encode_bytes(isolation_contracts.PublishProgressRequestPayload, req_new, max_bytes=4096)
    decoded_new_dict = json.loads(raw_new.decode("utf-8"))
    assert decoded_new_dict["observed_at"] == _UTC
    assert wire.decode_bytes(isolation_contracts.PublishProgressRequestPayload, raw_new, max_bytes=4096) == req_new

    with pytest.raises(kernel.ValidationError) as exc_info:
        isolation_contracts.PublishProgressRequestPayload(**common, observed_at="not-a-utc-ts")
    assert exc_info.value.code == "invalid_observed_at"

    # Unknown wire fields are intentionally rejected by the Format-7 codec.
    tampered_bytes = json.dumps({**decoded_new_dict, "unexpected_wire_field": True}).encode("utf-8")
    with pytest.raises(isolation_codec.CodecError):
        wire.decode_bytes(isolation_contracts.PublishProgressRequestPayload, tampered_bytes, max_bytes=4096)


# ---------------------------------------------------------------------------
# 4. Format-7 schema v1 canonical round-trips & real ProjectAuditEngine verification
# ---------------------------------------------------------------------------


def test_task_aggregate_and_attempt_archive_roundtrip_and_strict_rejection(tmp_path: Path) -> None:
    task = _make_sample_task_aggregate(live_progress=True)
    payload = task.to_payload()
    assert payload["schema_format"] == project.FORMAT_VERSION
    assert payload["kind"] == task_cell.TASK_PAYLOAD_KIND

    rebuilt = task_cell.TaskAggregate.from_cell_snapshot(_make_cell_snapshot(payload))
    assert rebuilt.to_payload() == payload
    assert rebuilt.live_progress is True

    # Backward-compatible optional field: omitting live_progress defaults to False.
    payload_without_live = {k: v for k, v in payload.items() if k != "live_progress"}
    rebuilt_default = task_cell.TaskAggregate.from_cell_snapshot(
        _make_cell_snapshot(payload_without_live, commit_nonce="nonce-002")
    )
    assert rebuilt_default.live_progress is False
    assert rebuilt_default.to_payload() == {**payload, "live_progress": False}

    # Reject unknown phase and unknown snapshot field.
    with pytest.raises(kernel.ValidationError) as phase_exc:
        _make_sample_task_aggregate(phase="bogus_phase")
    assert phase_exc.value.code == "invalid_task_phase"

    with pytest.raises(kernel.FailClosedError):
        task_cell.TaskAggregate.from_cell_snapshot(
            _make_cell_snapshot({**payload, "unexpected_field": 123}, commit_nonce="nonce-003")
        )

    # Real TaskCellStore archive pair round-trip + tamper detection via verify_winning_archive_pair.
    attempt_id = kernel.AttemptId(task_id=task.task_id, attempt_number=1)
    archive = exec_lifecycle._build_attempt_archive_payload(
        task,
        attempt_id=attempt_id,
        attempt_number=1,
        phase="succeeded",
        tx_id=kernel.TxId("tx-001"),
        archived_at=_UTC,
        final=True,
        exit_code=0,
    )
    claim_archive = {
        "schema_format": project.FORMAT_VERSION,
        "kind": "claim_archive",
        "task_id": task.task_id.value,
        "attempt_id": attempt_id.value,
        "attempt_number": 1,
        "fencing_token": 1,
        "tx_id": "tx-001",
        "archived_at": _UTC,
    }
    archive["fencing_token"] = 1

    layout = project.ProjectLayout(tmp_path)
    store = storage.DurableStore()
    task_store = task_cell.TaskCellStore(layout, storage=store)
    ref = task_store.write_archive_pair(
        task.task_id,
        1,
        1,
        kernel.TxId("tx-001"),
        archive,
        claim_archive,
    )
    task_with_ref = task_cell.TaskAggregate(
        task_id=task.task_id,
        name=task.name,
        created_at=task.created_at,
        updated_at=task.updated_at,
        phase=task.phase,
        phase_changed_at=task.phase_changed_at,
        spec_ref=task.spec_ref,
        placement=task.placement,
        scheduling=task.scheduling,
        last_archive_ref=ref,
        live_progress=task.live_progress,
    )
    verified = task_store.verify_winning_archive_pair(task_with_ref)
    assert verified.attempt_data == archive
    assert verified.claim_data == claim_archive

    attempt_path = layout.shared_root / ref.attempt_ref
    tampered_archive = {**archive, "exit_code": 99}
    attempt_path.write_text(json.dumps(tampered_archive), encoding="utf-8")
    with pytest.raises(kernel.FailClosedError) as tamper_exc:
        task_store.verify_winning_archive_pair(task_with_ref)
    assert tamper_exc.value.code == "archive_ref_digest_mismatch"

    with pytest.raises(storage.StrictJsonError):
        storage.decode_strict_json_object(b'{"schema_format":7,"schema_format":7}', max_bytes=1024)


def test_audit_cursor_canonical_reencode_and_real_audit_engine_report() -> None:
    with tempfile.TemporaryDirectory(prefix="qexp-w6d-audit-", dir="/tmp") as raw_dir:
        base = Path(raw_dir)
        rt_root = base / "runtime"
        proj_dir = base / "project"
        proj_dir.mkdir()
        init_agent_runtime(rt_root, machine_name="node-a", agent_mode="on_demand")
        res = init_project(proj_dir, machine_name="node-a")
        register_project(rt_root, res.shared_root, enabled=True, machine_name="node-a")

        # _AuditState canonical encode/decode round-trip must be idempotent.
        state = runner_audit._AuditState.new(res.project_id.value, "aud-1", _UTC)
        encoded = state.encode()
        doc = json.loads(encoded)
        assert doc["schema_version"] == runner_audit.AUDIT_CURSOR_SCHEMA_VERSION == 1
        assert doc["project_id"] == res.project_id.value

        decoded = runner_audit._AuditState.decode(encoded, res.project_id)
        assert decoded.d["audit_id"] == "aud-1"
        assert decoded.d["phase_index"] == 0
        assert decoded.encode() == encoded

        # Tamper, schema version, and project mismatch checks.
        with pytest.raises(kernel.ConflictError) as digest_exc:
            runner_audit._AuditState.decode(json.dumps({**doc, "phase_index": 1}), res.project_id)
        assert digest_exc.value.code == "audit_cursor_digest_mismatch"

        bad_ver_body = {k: v for k, v in doc.items() if k != "cursor_digest"}
        bad_ver_body["schema_version"] = 2
        bad_ver = {**bad_ver_body, "cursor_digest": storage.canonical_json_digest(bad_ver_body)}
        with pytest.raises(kernel.ValidationError) as ver_exc:
            runner_audit._AuditState.decode(json.dumps(bad_ver), res.project_id)
        assert ver_exc.value.code == "invalid_audit_cursor"

        with pytest.raises(kernel.ConflictError) as proj_exc:
            runner_audit._AuditState.decode(encoded, kernel.ProjectId("proj-other"))
        assert proj_exc.value.code == "audit_cursor_project_mismatch"

        # Real ProjectAuditEngine run completes all 11 phases and produces a contract-valid AuditReport.
        report = runner_audit.ProjectAuditEngine().verify_shared_integrity(res.shared_root)
        assert isinstance(report, runner_contracts.AuditReport)
        assert report.project_id == res.project_id
        assert report.incomplete is False
        assert tuple(report.phases_completed) == runner_audit.FULL_AUDIT_PHASE_ORDER
        assert report.outcome in {"completed", "blocked"}
        if report.outcome == "completed":
            assert report.healthy is True
            assert report.blocked_count == 0
        else:
            assert report.healthy is False
            assert report.blocked_count > 0
            assert any(f.code == "projection_unverified" for f in report.findings)

        with pytest.raises(kernel.ValidationError) as out_exc:
            runner_contracts.AuditReport(
                project_id=report.project_id,
                healthy=True,
                coverage=report.coverage,
                outcome="blocked",
            )
        assert out_exc.value.code == "invalid_outcome"


def test_group_removal_cursor_roundtrip_and_digest_sensitivity() -> None:
    cursor = group_ctrl_types._ScanCursor(
        obligation_id="ob-1",
        group_name="g1",
        generation=2,
    )
    raw = cursor.to_dict()
    rebuilt = group_ctrl_types._parse_scan_cursor(raw)
    assert rebuilt == cursor
    assert group_ctrl_types._is_initial_cursor(rebuilt) is True
    base_digest = group_ctrl_types._cursor_semantic_digest(cursor)
    assert group_ctrl_types._cursor_semantic_digest(rebuilt) == base_digest

    changed = group_ctrl_types._ScanCursor(
        obligation_id="ob-2",
        group_name="g1",
        generation=2,
    )
    assert group_ctrl_types._cursor_semantic_digest(changed) != base_digest

    with pytest.raises(kernel.ValidationError):
        group_ctrl_types._parse_scan_cursor({**raw, "interval_source": "invalid"})


# ---------------------------------------------------------------------------
# 5. Public CLI parser, real JSON envelopes, and registry/stale-phrase hygiene
# ---------------------------------------------------------------------------


def _invoke_cli_json(argv: list[str], *, runtime_root: Path, cwd: Path) -> tuple[int, dict[str, object]]:
    buf = io.StringIO()
    rc = entry_cli.main(
        argv,
        runtime_root=runtime_root,
        stdout=buf,
        cwd=cwd,
        env={"TERM": "dumb", "NO_COLOR": "1", "QEXP_MACHINE_RUNTIME_ROOT": str(runtime_root)},
    )
    return rc, json.loads(buf.getvalue())


def test_cli_command_inventory_task_list_fields_and_real_json_envelopes() -> None:
    groups = dict(cli_spec.TOP_LEVEL_COMMAND_GROUPS)
    assert list(groups.keys()) == [
        "Everyday Commands",
        "Management Commands",
        "Admin & Recovery Commands",
    ]
    assert set(groups["Everyday Commands"]) == {
        "up",
        "down",
        "status",
        "doctor",
        "ps",
        "queue",
        "history",
        "run",
        "clone",
        "logs",
        "show",
        "why",
        "cancel",
        "retry",
        "wait",
        "gpus",
        "cpus",
        "notify",
        "use",
        "completion",
    }
    assert set(groups["Management Commands"]) == {"project", "task", "group", "machine", "agent"}
    assert set(groups["Admin & Recovery Commands"]) == {"admin"}

    # Full canonical TASK_LIST_FIELDS set freeze (all 25 fields).
    expected_task_list_fields = {
        "task",
        "state",
        "phase",
        "name",
        "group",
        "resources",
        "requested-gpus",
        "placement",
        "queue-rank",
        "rank",
        "location",
        "claimed-machine",
        "paused",
        "updated",
        "dependency",
        "dependencies",
        "progress",
        "activity",
        "report-age",
        "overall-progress",
        "overall",
        "metrics",
        "eta",
        "reason",
        "note",
    }
    assert cli_parser.TASK_LIST_FIELDS == expected_task_list_fields
    assert set(cli_parser.TASK_LIST_FIELD_NAMES) == expected_task_list_fields

    for kind in (
        cli_output_registry.OutputKind.STATUS,
        cli_output_registry.OutputKind.MACHINE_DOCTOR,
        cli_output_registry.OutputKind.PROJECT_DOCTOR,
        cli_output_registry.OutputKind.DOCTOR_REPAIR,
        cli_output_registry.OutputKind.DOCTOR_VERIFY,
        cli_output_registry.OutputKind.SUBMISSION,
    ):
        assert kind in cli_output_registry.OUTPUT_CONTRACTS

    # Verify real serialized JSON envelope keys for status, doctor, and admin repair.
    with tempfile.TemporaryDirectory(prefix="qexp-w6d-cli-", dir="/tmp") as raw_dir:
        base = Path(raw_dir)
        rt_root = base / "runtime"
        proj_dir = base / "project"
        proj_dir.mkdir()
        init_agent_runtime(rt_root, machine_name="node-a", agent_mode="on_demand")
        res = init_project(proj_dir, machine_name="node-a")
        register_project(rt_root, res.shared_root, enabled=True, machine_name="node-a")

        status_rc, status_doc = _invoke_cli_json(["status", "--json"], runtime_root=rt_root, cwd=proj_dir)
        assert status_rc in (0, 1)
        assert {
            "kind",
            "healthy",
            "agent_mode",
            "agent_running",
            "machine_name",
            "project",
            "projects",
            "gpu_policy",
            "cpu_policy",
            "coverage",
            "issues",
            "warnings",
            "hints",
            "recovery",
            "scope",
        } <= set(status_doc.keys())

        doctor_rc, doctor_doc = _invoke_cli_json(["doctor", "--json"], runtime_root=rt_root, cwd=proj_dir)
        assert doctor_rc in (0, 1)
        assert {
            "kind",
            "healthy",
            "status",
            "checks",
            "coverage",
            "issues",
            "warnings",
            "hints",
            "recovery",
            "repair",
            "scope",
            "schema_format",
            "project_id",
            "shared_root",
        } <= set(doctor_doc.keys())

        repair_rc, repair_doc = _invoke_cli_json(
            ["-p", str(proj_dir), "admin", "repair", "--json"], runtime_root=rt_root, cwd=proj_dir
        )
        assert repair_rc in (0, 1)
        assert {
            "complete",
            "incomplete",
            "healthy",
            "outcome",
            "blocked",
            "blocked_count",
            "budget",
            "coverage",
            "findings",
            "phases_completed",
            "repaired",
            "repaired_count",
            "rerun_required",
            "scope",
            "shared_root",
        } <= set(repair_doc.keys())


def test_project_drain_timeout_duration_grammar() -> None:
    parser = cli_parser.build_parser()
    for raw, expected in (("0", 0.0), ("30", 30.0), ("30s", 30.0), ("1.5s", 1.5), ("5m", 300.0)):
        ns = parser.parse_args(["project", "drain", "/tmp/proj", "--wait", "--timeout", raw])
        assert ns.timeout == pytest.approx(expected)

    for bad in ("-1s", "nan", "inf", "abc"):
        with pytest.raises((SystemExit, argparse.ArgumentTypeError)):
            parser.parse_args(["project", "drain", "/tmp/proj", "--wait", "--timeout", bad])


def test_qexp_source_stale_phrase_and_registered_compat_marker_hygiene() -> None:
    registry = tomllib.loads(_COMPAT_REGISTRY_PATH.read_text(encoding="utf-8"))
    registered_ids = {item["id"] for item in registry.get("items", ())}

    py_files = sorted(_QEXP_SRC_ROOT.rglob("*.py"))
    assert len(py_files) > 50, f"Expected full qexp source tree, found only {len(py_files)} files."

    offenders: list[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(_QEXP_SRC_ROOT).as_posix()
        text = py_file.read_text(encoding="utf-8")
        low = text.lower()
        if rel not in _STALE_SANITIZER_ALLOWLIST:
            for phrase in _STALE_MIGRATION_PHRASES:
                if phrase in low:
                    offenders.append(f"{rel}: stale phrase {phrase!r}")
        for marker in _COMPAT_MARKER_RE.findall(text):
            if marker not in registered_ids:
                offenders.append(f"{rel}: unregistered compat marker {marker!r}")
    assert offenders == []
