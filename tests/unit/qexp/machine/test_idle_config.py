"""Pure unit tests for ``qexp_v2.machine.idle_config`` (ZERO subprocess/multiprocessing)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import IdleJobState, ReasonRef, Revision, RuntimeId, ValidationError
from qqtools.plugins.qexp.machine.capacity import _validate_idle_job_config, resolve_preemptible_gpu_ids
from qqtools.plugins.qexp.machine.errors import MachineConfigError
from qqtools.plugins.qexp.machine.idle_config import (
    DEFAULT_IDLE_DELAY_SECONDS,
    DEFAULT_STOP_TIMEOUT_SECONDS,
    MAX_IDLE_JOB_COMMAND_LENGTH,
    MAX_IDLE_JOB_STOP_TIMEOUT_SECONDS,
    MAX_IDLE_STATUS_BYTES,
    IdleJobConfig,
    IdleJobStatusObservation,
    assess_idle_job_capability,
    parse_idle_command_argv,
    resolve_idle_gpu_ids,
    validate_idle_job_config,
)
from qqtools.plugins.qexp.storage import canonical_json_digest

_IDLE_CONFIG_PATH = Path(__file__).resolve().parents[4] / "src/qqtools/plugins/qexp/machine/idle_config.py"
_RID_A = RuntimeId("a" * 64)
_RID_B = RuntimeId("b" * 64)


@dataclass(frozen=True, slots=True)
class _FakeRetry:
    outcome: str
    failure_count: int = 0
    exit_code: int | None = None
    next_retry_at: str | None = None


@dataclass(frozen=True, slots=True)
class _FakeLease:
    phase: str
    resolved_gpu_ids: tuple[int, ...] = (3,)


@dataclass(frozen=True, slots=True)
class _FakeSlot:
    runtime_id: RuntimeId = _RID_A
    lease: _FakeLease | None = None
    retry_receipt: _FakeRetry | None = None


@dataclass(frozen=True, slots=True)
class _FakeLeaseObs:
    present: bool
    valid: bool
    slot: _FakeSlot | None = None
    reason: ReasonRef | None = None
    matches_bound_generation: bool | None = True


def _enabled_cfg(*, gpu_ids: tuple[int, ...] = (-1,), command: str = "python -m idle") -> IdleJobConfig:
    return IdleJobConfig(revision=Revision(1), enabled=True, command=command, gpu_ids=gpu_ids)


def _disabled_cfg() -> IdleJobConfig:
    return IdleJobConfig(revision=Revision(1), enabled=False, command="")


def _absent_status() -> IdleJobStatusObservation:
    return IdleJobStatusObservation(present=False, valid=False)


def _valid_status(state: IdleJobState, reason: str, *, runtime_id: str | None = None) -> IdleJobStatusObservation:
    return IdleJobStatusObservation(
        present=True,
        valid=True,
        state=state,
        reason=reason,
        runtime_id=runtime_id,
        status={"version": 1, "state": state.value, "reason": reason},
    )


def _clean_lease_obs(*, lease: _FakeLease | None = None, retry: _FakeRetry | None = None) -> _FakeLeaseObs:
    return _FakeLeaseObs(
        present=True,
        valid=True,
        slot=_FakeSlot(runtime_id=_RID_A, lease=lease, retry_receipt=retry),
        reason=None,
        matches_bound_generation=True,
    )


# ---------------------------------------------------------------------------
# Strict M1 pure leaf AST / import hygiene
# ---------------------------------------------------------------------------


def test_idle_config_is_strict_m1_pure_leaf() -> None:
    source = _IDLE_CONFIG_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_IDLE_CONFIG_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("qqtools.plugins.qexp"), f"forbidden absolute import: {mod}"
            assert mod not in {"config", "capacity", "json", "fcntl", "asyncio"}, f"forbidden import: {mod}"
            if node.level == 1:
                assert mod in {"errors", "paths"}, f"forbidden sibling import: .{mod}"
            elif node.level == 2:
                assert mod in {"kernel", "storage"}, f"forbidden L0 import: ..{mod}"
            else:
                assert node.level == 0
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in {"json", "fcntl", "asyncio"}, f"forbidden import: {alias.name}"
                assert not alias.name.startswith("qqtools.plugins.qexp"), f"forbidden absolute import: {alias.name}"
        elif isinstance(node, ast.Attribute) and node.attr in {"loads", "dumps", "flock", "resolve"}:
            raise AssertionError(f"forbidden attribute call/reference: .{node.attr}")


def test_constants_aligned_with_capacity() -> None:
    assert MAX_IDLE_STATUS_BYTES == 65536
    assert MAX_IDLE_JOB_COMMAND_LENGTH == 4096


# ---------------------------------------------------------------------------
# parse_idle_command_argv positive & negative boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("python -m my_idle --steps 10", ("python", "-m", "my_idle", "--steps", "10")),
        ("python -c 'a=1;b=2'", ("python", "-c", "a=1;b=2")),
        ("echo '$(id)'", ("echo", "$(id)")),
        ("echo '|'", ("echo", "|")),
        ("echo '&>'", ("echo", "&>")),
        ("/usr/bin/env FOO=bar python -u worker.py", ("/usr/bin/env", "FOO=bar", "python", "-u", "worker.py")),
        ("env -- python -S script.py", ("env", "--", "python", "-S", "script.py")),
        ("env -u OLD python script.py --flag='x|y'", ("env", "-u", "OLD", "python", "script.py", "--flag=x|y")),
        ("env FOO=1 python -S script.py", ("env", "FOO=1", "python", "-S", "script.py")),
    ],
)
def test_parse_idle_command_argv_valid(command: str, expected: tuple[str, ...]) -> None:
    assert parse_idle_command_argv(command) == expected


@pytest.mark.parametrize(
    ("command", "expected_code"),
    [
        ("", "empty_idle_command"),
        ("   \t  ", "empty_idle_command"),
        ("''", "empty_idle_command"),
        ("'' arg", "empty_idle_command"),
        ("echo a\necho b", "multiline_idle_command"),
        ("echo a\recho b", "multiline_idle_command"),
        ("echo a\x00b", "invalid_idle_command"),
        ("echo 'unterminated", "invalid_idle_command_quoting"),
        ("x" * (MAX_IDLE_JOB_COMMAND_LENGTH + 1), "idle_command_too_long"),
        ("cmd | grep foo", "shell_operator_forbidden"),
        ("cmd || true", "shell_operator_forbidden"),
        ("cmd |& tee out", "shell_operator_forbidden"),
        ("cmd && other", "shell_operator_forbidden"),
        ("cmd &", "shell_operator_forbidden"),
        ("cmd ; id", "shell_operator_forbidden"),
        ("cmd > out.log", "shell_operator_forbidden"),
        ("cmd >> out.log", "shell_operator_forbidden"),
        ("cmd >| out.log", "shell_operator_forbidden"),
        ("cmd < in.txt", "shell_operator_forbidden"),
        ("cmd << EOF", "shell_operator_forbidden"),
        ("cmd <> rw", "shell_operator_forbidden"),
        ("cmd 2> err.log", "shell_operator_forbidden"),
        ("cmd 2>&1", "shell_operator_forbidden"),
        ("cmd;more", "shell_operator_forbidden"),
        ("cmd>file", "shell_operator_forbidden"),
        ("cmd&>file", "shell_operator_forbidden"),
        ("cmd<<<text", "shell_operator_forbidden"),
        ("cmd|other", "shell_operator_forbidden"),
        ("cmd&", "shell_operator_forbidden"),
        ("cmd (sub)", "shell_operator_forbidden"),
        ("echo $(id)", "shell_operator_forbidden"),
        ("echo `id`", "shell_operator_forbidden"),
        ('echo "$(id)"', "shell_operator_forbidden"),
        ('echo "`id`"', "shell_operator_forbidden"),
        ("FOO=1 python x.py", "shell_env_prefix_forbidden"),
        ("CUDA_VISIBLE_DEVICES=0 python x.py", "cuda_visible_devices_override"),
        ("env CUDA_VISIBLE_DEVICES=0,1 python x.py", "cuda_visible_devices_override"),
        ("env -S 'python x.py'", "env_split_string_forbidden"),
        ("env -Spython", "env_split_string_forbidden"),
        ("env --split-string 'python x.py'", "env_split_string_forbidden"),
        ("env --split-string='python x.py'", "env_split_string_forbidden"),
        ("env --split='python x.py'", "env_split_string_forbidden"),
        ("env --split 'python x.py'", "env_split_string_forbidden"),
        ("env --sp='python x.py'", "env_split_string_forbidden"),
        ("env --ch /tmp --sp='python x.py'", "env_split_string_forbidden"),
        ("env --default-signal --sp='python x.py'", "env_split_string_forbidden"),
        ("env --block-signal -S 'python x.py'", "env_split_string_forbidden"),
        ("env --ignore-signal --split-string='python x.py'", "env_split_string_forbidden"),
        ("env -iS 'python x.py'", "env_split_string_forbidden"),
        ("env -u BAR -S 'python x.py'", "env_split_string_forbidden"),
        ("env -S 'CUDA_VISIBLE_DEVICES=0 python x.py'", "cuda_visible_devices_override"),
        ("env --split-string='CUDA_VISIBLE_DEVICES=1 python x.py'", "cuda_visible_devices_override"),
    ],
)
def test_parse_idle_command_argv_rejected(command: str, expected_code: str) -> None:
    with pytest.raises(MachineConfigError) as exc_info:
        parse_idle_command_argv(command)
    assert exc_info.value.code == expected_code


def test_parse_idle_command_argv_accepts_exact_4096_bytes_and_rejects_non_str() -> None:
    exact = "x" * MAX_IDLE_JOB_COMMAND_LENGTH
    assert parse_idle_command_argv(exact) == (exact,)
    with pytest.raises(MachineConfigError) as exc_info:
        parse_idle_command_argv(["python"])  # type: ignore[arg-type]
    assert exc_info.value.code == "invalid_idle_command"


# ---------------------------------------------------------------------------
# resolve_idle_gpu_ids positive/negative & strict parity with capacity.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("selectors", "visible", "draining", "expected"),
    [
        ((-1,), (0, 1, 2, 3), (), (3,)),
        ((-1,), (0, 1, 2, 3), (3,), (2,)),
        ((0, 2), (0, 1, 2, 3), (), (0, 2)),
        ((2, 0), (0, 1, 2, 3), (), (0, 2)),
        ((-1,), (5,), (), (5,)),
    ],
)
def test_resolve_idle_gpu_ids_matches_capacity_valid(
    selectors: tuple[int, ...],
    visible: tuple[int, ...],
    draining: tuple[int, ...],
    expected: tuple[int, ...],
) -> None:
    assert resolve_idle_gpu_ids(selectors, visible_gpu_ids=visible, draining_gpu_ids=draining) == expected
    assert resolve_preemptible_gpu_ids(selectors, visible_gpu_ids=visible, draining_gpu_ids=draining) == expected


@pytest.mark.parametrize(
    ("selectors", "visible", "draining", "expected_code"),
    [
        ((), (0, 1), (), "empty_gpu_ids"),
        ((-1, 3), (0, 1, 2, 3), (), "invalid_gpu_ids"),
        ((0, -1), (0, 1, 2, 3), (), "invalid_gpu_ids"),
        ((-1, -1), (0, 2), (), "invalid_gpu_ids"),
        ((0, 0), (0, 1), (), "duplicate_gpu_ids"),
        ((-2,), (0, 1), (), "invalid_gpu_ids"),
        ((True,), (0, 1), (), "invalid_gpu_ids"),  # type: ignore[arg-type]
        ((-1,), (), (), "gpu_inventory_unavailable"),
        ((-1,), (0, 1), (0, 1), "gpu_inventory_unavailable"),
        ((2,), (0, 1), (), "gpu_selector_unavailable"),
        ((1,), (0, 1), (1,), "gpu_selector_unavailable"),
    ],
)
def test_resolve_idle_gpu_ids_matches_capacity_rejections(
    selectors: tuple[int, ...],
    visible: tuple[int, ...],
    draining: tuple[int, ...],
    expected_code: str,
) -> None:
    with pytest.raises(MachineConfigError) as exc_info:
        resolve_idle_gpu_ids(selectors, visible_gpu_ids=visible, draining_gpu_ids=draining)
    assert exc_info.value.code == expected_code

    # Verify capacity.resolve_preemptible_gpu_ids also rejects (raises ValidationError or returns None).
    try:
        cap_result = resolve_preemptible_gpu_ids(selectors, visible_gpu_ids=visible, draining_gpu_ids=draining)
    except ValidationError:
        return
    assert cap_result is None


def test_gpu_selector_core_private_and_no_selector_limit_leak() -> None:
    from qqtools.plugins.qexp.machine import idle_config

    assert "_resolve_gpu_selector_core" not in idle_config.__all__
    oversized = tuple(range(idle_config.MAX_IDLE_JOB_GPU_SELECTORS + 1))
    with pytest.raises(MachineConfigError) as exc_info:
        resolve_idle_gpu_ids(oversized, visible_gpu_ids=oversized)
    assert exc_info.value.code == "too_many_gpu_ids"
    assert resolve_preemptible_gpu_ids(oversized, visible_gpu_ids=oversized) == oversized


# ---------------------------------------------------------------------------
# IdleJobConfig digest parity & capacity._validate_idle_job_config parity
# ---------------------------------------------------------------------------


def test_idle_job_config_roundtrip_and_raw_digest_parity() -> None:
    raw: dict[str, object] = {
        "schema_version": 2,
        "revision": 3,
        "enabled": True,
        "command": "python -m idle_worker",
        "gpu_ids": [2, 0],
        "idle_delay_seconds": DEFAULT_IDLE_DELAY_SECONDS,
        "stop_timeout_seconds": DEFAULT_STOP_TIMEOUT_SECONDS,
        "working_directory": "/tmp/work/",
    }
    cfg = IdleJobConfig.from_dict(raw)
    assert cfg.working_directory == "/tmp/work/"
    assert cfg.gpu_ids == (2, 0)
    assert type(cfg.idle_delay_seconds) is int
    assert type(cfg.stop_timeout_seconds) is int
    assert cfg.command_argv == ("python", "-m", "idle_worker")
    assert cfg.to_dict() == raw
    assert cfg.config_digest.value == canonical_json_digest(raw)

    cap_valid, cap_enabled, cap_rev, cap_gpus, cap_digest = _validate_idle_job_config(raw)
    assert cap_valid is True
    assert cap_enabled is True
    assert cap_rev == Revision(3)
    assert cap_gpus == (0, 2)
    assert cap_digest == cfg.config_digest


@pytest.mark.parametrize(
    "bad_raw",
    [
        {
            "schema_version": 2,
            "revision": 0,
            "enabled": True,
            "command": "python x",
            "gpu_ids": [-1],
            "idle_delay_seconds": 60,
            "stop_timeout_seconds": 10,
            "working_directory": None,
        },
        {
            "schema_version": 2,
            "revision": 1,
            "enabled": True,
            "command": "python x",
            "gpu_ids": [-1, 3],
            "idle_delay_seconds": 60,
            "stop_timeout_seconds": 10,
            "working_directory": None,
        },
        {
            "schema_version": 2,
            "revision": 1,
            "enabled": True,
            "command": "python x",
            "gpu_ids": [-1, -1],
            "idle_delay_seconds": 60,
            "stop_timeout_seconds": 10,
            "working_directory": None,
        },
        {
            "schema_version": 2,
            "revision": 1,
            "enabled": True,
            "command": "python x",
            "gpu_ids": [0, 0],
            "idle_delay_seconds": 60,
            "stop_timeout_seconds": 10,
            "working_directory": None,
        },
        {
            "schema_version": 2,
            "revision": 1,
            "enabled": True,
            "command": "x" * 4097,
            "gpu_ids": [-1],
            "idle_delay_seconds": 60,
            "stop_timeout_seconds": 10,
            "working_directory": None,
        },
    ],
)
def test_idle_job_config_rejects_same_invalid_configs_as_capacity(bad_raw: dict[str, object]) -> None:
    with pytest.raises(MachineConfigError):
        IdleJobConfig.from_dict(bad_raw)
    cap_valid, *_ = _validate_idle_job_config(bad_raw)
    assert cap_valid is False


def test_idle_job_config_validation_failures() -> None:
    with pytest.raises(MachineConfigError):
        IdleJobConfig(schema_version=1)  # type: ignore[arg-type]
    with pytest.raises(MachineConfigError):
        IdleJobConfig(revision=Revision(0))
    with pytest.raises(MachineConfigError):
        IdleJobConfig(enabled=True, command="")
    with pytest.raises(MachineConfigError):
        IdleJobConfig(idle_delay_seconds=-1)
    with pytest.raises(MachineConfigError):
        IdleJobConfig(stop_timeout_seconds=0)
    with pytest.raises(MachineConfigError):
        IdleJobConfig(stop_timeout_seconds=MAX_IDLE_JOB_STOP_TIMEOUT_SECONDS + 1.0)
    with pytest.raises(MachineConfigError):
        IdleJobConfig(stop_timeout_seconds=float("nan"))
    with pytest.raises(MachineConfigError):
        IdleJobConfig(working_directory="relative/path")
    with pytest.raises(MachineConfigError):
        IdleJobConfig.from_dict({"schema_version": 2, "enabled": False})


def test_validate_idle_job_config_mutual_exclusion() -> None:
    enabled = _enabled_cfg()
    disabled = _disabled_cfg()
    assert validate_idle_job_config(enabled, agent_mode="daemon") == enabled
    assert validate_idle_job_config(disabled, agent_mode="on_demand") == disabled
    assert validate_idle_job_config(enabled.to_dict(), agent_mode="daemon") == enabled
    with pytest.raises(MachineConfigError) as exc_info:
        validate_idle_job_config(enabled, agent_mode="on_demand")
    assert exc_info.value.code == "idle_job_conflict"
    with pytest.raises(MachineConfigError) as exc_info:
        validate_idle_job_config(disabled, agent_mode="invalid")
    assert exc_info.value.code == "invalid_agent_mode"


# ---------------------------------------------------------------------------
# assess_idle_job_capability matrix, conflict precedence & non-authority
# ---------------------------------------------------------------------------


def test_capability_clean_disabled() -> None:
    view = assess_idle_job_capability(
        config=_disabled_cfg(),
        lease_observation=_FakeLeaseObs(present=False, valid=False),
        status_observation=_absent_status(),
        agent_live=False,
    )
    assert view.status == "disabled"
    assert view.state is IdleJobState.DISABLED
    assert view.requires_action is False
    assert view.training_admission_impact == "none"
    assert "training_admission_impact" not in view.to_dict()["detail"]  # type: ignore[operator]


def test_capability_bad_states_and_conflicts_override_disabled_and_active_lease() -> None:
    disabled = _disabled_cfg()
    enabled = _enabled_cfg()

    v_legacy = assess_idle_job_capability(
        config=disabled,
        lease_observation=_clean_lease_obs(),
        status_observation=_absent_status(),
        agent_live=False,
        legacy_markers=("idle-job/ownership.json",),
    )
    assert v_legacy.status == "blocked"
    assert v_legacy.code == "legacy_idle_layout_detected"
    assert v_legacy.training_admission_impact == "may_block"

    v_cfg_err = assess_idle_job_capability(
        config=None,
        lease_observation=_clean_lease_obs(),
        status_observation=_absent_status(),
        agent_live=True,
        config_error="idle_job_config_corrupt",
    )
    assert v_cfg_err.status == "blocked"
    assert v_cfg_err.code == "idle_job_config_corrupt"
    assert v_cfg_err.training_admission_impact == "may_block"

    v_corrupt_lease = assess_idle_job_capability(
        config=disabled,
        lease_observation=_FakeLeaseObs(
            present=True, valid=False, reason=ReasonRef(namespace="machine", code="capacity_uncertain")
        ),
        status_observation=_absent_status(),
        agent_live=True,
    )
    assert v_corrupt_lease.status == "blocked"
    assert v_corrupt_lease.training_admission_impact == "may_block"

    v_foreign_lease = assess_idle_job_capability(
        config=disabled,
        lease_observation=_FakeLeaseObs(
            present=True, valid=True, slot=_FakeSlot(runtime_id=_RID_B, lease=None), matches_bound_generation=False
        ),
        status_observation=_absent_status(),
        agent_live=True,
        runtime_id=_RID_A,
    )
    assert v_foreign_lease.status == "blocked"
    assert v_foreign_lease.code == "foreign_ownership"
    assert v_foreign_lease.training_admission_impact == "may_block"

    # Regression: enabled + on_demand conflict with active RUNNING lease MUST NOT report healthy.
    v_conflict_active = assess_idle_job_capability(
        config=enabled,
        lease_observation=_clean_lease_obs(lease=_FakeLease(phase="RUNNING", resolved_gpu_ids=(1,))),
        status_observation=_absent_status(),
        agent_live=True,
        agent_mode="on_demand",
    )
    assert v_conflict_active.status == "blocked"
    assert v_conflict_active.code == "idle_job_conflict"
    assert v_conflict_active.training_admission_impact == "may_block"

    v_active_disabled = assess_idle_job_capability(
        config=disabled,
        lease_observation=_clean_lease_obs(lease=_FakeLease(phase="RUNNING", resolved_gpu_ids=(2,))),
        status_observation=_absent_status(),
        agent_live=True,
    )
    assert v_active_disabled.status == "blocked"
    assert v_active_disabled.code == "disabled_with_active_lease"
    assert v_active_disabled.training_admission_impact == "may_block"

    # Regression: unknown retry outcome MUST take precedence over disabled.
    v_unknown_retry_disabled = assess_idle_job_capability(
        config=disabled,
        lease_observation=_clean_lease_obs(retry=_FakeRetry(outcome="unknown", failure_count=1)),
        status_observation=_absent_status(),
        agent_live=True,
    )
    assert v_unknown_retry_disabled.status == "blocked"
    assert v_unknown_retry_disabled.code == "exit_outcome_unknown"

    v_corrupt_status = assess_idle_job_capability(
        config=disabled,
        lease_observation=_clean_lease_obs(),
        status_observation=IdleJobStatusObservation(
            present=True,
            valid=False,
            state=IdleJobState.UNKNOWN,
            reason="malformed_status",
            error_code="malformed_status",
        ),
        agent_live=True,
    )
    assert v_corrupt_status.status == "blocked"
    assert v_corrupt_status.code == "malformed_status"
    assert v_corrupt_status.training_admission_impact == "none"

    v_foreign_status = assess_idle_job_capability(
        config=disabled,
        lease_observation=_clean_lease_obs(),
        status_observation=_valid_status(IdleJobState.WAITING, "idle_delay", runtime_id=_RID_B.value),
        agent_live=True,
        runtime_id=_RID_A,
    )
    assert v_foreign_status.status == "blocked"
    assert v_foreign_status.code == "foreign_status"
    assert v_foreign_status.training_admission_impact == "none"


@pytest.mark.parametrize(
    ("phase", "agent_live", "expected_status", "expected_state", "expected_code"),
    [
        ("PREPARING", True, "healthy", IdleJobState.WAITING, "preparing"),
        ("ARMED", True, "healthy", IdleJobState.RUNNING, "armed"),
        ("RUNNING", True, "healthy", IdleJobState.RUNNING, "running"),
        ("STOPPING", True, "healthy", IdleJobState.STOPPING, "stopping"),
        ("RUNNING", False, "blocked", IdleJobState.BLOCKED, "agent_unavailable"),
        ("STOPPING", False, "blocked", IdleJobState.STOPPING, "agent_unavailable"),
    ],
)
def test_capability_active_lease_phases(
    phase: str,
    agent_live: bool,
    expected_status: str,
    expected_state: IdleJobState,
    expected_code: str,
) -> None:
    view = assess_idle_job_capability(
        config=_enabled_cfg(),
        lease_observation=_clean_lease_obs(lease=_FakeLease(phase=phase, resolved_gpu_ids=(1, 3))),
        status_observation=_absent_status(),
        agent_live=agent_live,
        runtime_id=_RID_A,
    )
    assert view.status == expected_status
    assert view.state is expected_state
    assert view.code == expected_code
    assert view.training_admission_impact == "may_block"


def test_capability_status_is_never_authority_and_retry_backoff() -> None:
    enabled = _enabled_cfg()
    now = 1_700_000_000.0

    v_spoofed = assess_idle_job_capability(
        config=enabled,
        lease_observation=_clean_lease_obs(lease=None),
        status_observation=_valid_status(IdleJobState.RUNNING, "running", runtime_id=_RID_A.value),
        agent_live=True,
        runtime_id=_RID_A,
    )
    assert v_spoofed.status == "unknown"
    assert v_spoofed.code == "awaiting_supervision"
    assert v_spoofed.state is IdleJobState.WAITING
    assert v_spoofed.supervision_active is False
    assert v_spoofed.training_admission_impact == "none"

    v_backoff = assess_idle_job_capability(
        config=enabled,
        lease_observation=_clean_lease_obs(
            retry=_FakeRetry(outcome="failed", failure_count=2, exit_code=137, next_retry_at="2023-11-14T22:15:00Z")
        ),
        status_observation=_absent_status(),
        agent_live=True,
        now=now,
    )
    assert v_backoff.status == "degraded"
    assert v_backoff.state is IdleJobState.BACKOFF
    assert v_backoff.failure_count == 2
    assert v_backoff.last_exit_reason == "exit_code_137"

    v_wait = assess_idle_job_capability(
        config=enabled,
        lease_observation=_clean_lease_obs(),
        status_observation=_valid_status(IdleJobState.WAITING, "idle_delay"),
        agent_live=True,
        now=now,
    )
    assert v_wait.status == "healthy"
    assert v_wait.code == "idle_delay"
    assert v_wait.training_admission_impact == "none"

    v_demand = assess_idle_job_capability(
        config=enabled,
        lease_observation=_clean_lease_obs(),
        status_observation=_valid_status(IdleJobState.WAITING, "unknown_demand"),
        agent_live=True,
        now=now,
    )
    assert v_demand.status == "degraded"
    assert v_demand.code == "unknown_demand"
    assert v_demand.training_admission_impact == "none"
