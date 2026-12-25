"""End-to-end tests for ``qexp agent config set --log-max-size`` (D05/P16, O2=A)."""

from __future__ import annotations

import io
import json
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import entry, isolation, kernel, machine
from qqtools.plugins.qexp.agent import AgentDaemon, AgentDaemonConfig, TelemetryReader, VerifiedProcessIdentity
from qqtools.plugins.qexp.app.cli import dispatch as cli_dispatch
from qqtools.plugins.qexp.app.cli import output as cli_output
from qqtools.plugins.qexp.app.cli import parser as cli_parser
from qqtools.plugins.qexp.app.cli.dispatch import CliRuntimeContext
from qqtools.plugins.qexp.app.commands import activation, machine_ctl
from qqtools.plugins.qexp.entry import agent as agent_entry
from qqtools.plugins.qexp.kernel import MachineName, Revision
from qqtools.plugins.qexp.machine.config import (
    DEFAULT_LOG_MAX_BYTES,
    MAX_LOG_MAX_BYTES,
    MIN_LOG_MAX_BYTES,
    AgentConfig,
    MachineConfigError,
    MachineConfigStore,
)
from qqtools.plugins.qexp.storage import atomic_replace_json, os_env

_NODE = MachineName("node-log")
_NOW = "2026-12-24T12:00:00Z"


def _init_runtime(tmp_path: Path) -> tuple[Path, machine.MachinePaths]:
    rt_root = tmp_path / "runtime"
    paths = machine.MachinePaths.resolve(rt_root, allow_volatile_for_test=True)
    ident_rec = machine.MachineIdentity(paths).load_or_initialize(seed="log-max-size-test-seed", now_iso=_NOW)
    machine.AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=ident_rec.runtime_id, registry_revision=Revision(0), now_iso=_NOW
    )
    cfg_store = MachineConfigStore(paths)
    cfg_store.save_config(
        AgentConfig(
            schema_version=2,
            revision=Revision(1),
            machine_name=_NODE,
            agent_mode="daemon",
            loop_interval_s=1.0,
            updated_at=_NOW,
        )
    )
    return rt_root, paths


def _cli_ctx(rt_root: Path, *, output_format: str = "json") -> CliRuntimeContext:
    return CliRuntimeContext(
        runtime_root=rt_root,
        expected_machine=None,
        project_arg=None,
        output_format="json" if output_format == "json" else "human",
        details=False,
        quiet=False,
        yes=False,
        no_input=True,
        color=False,
        unicode=False,
        terminal_width=80,
        is_tty=False,
        stdin=io.StringIO(),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        cwd=rt_root,
        env={"QEXP_MACHINE_RUNTIME_ROOT": str(rt_root)},
    )


def _allow_volatile(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_resolve = machine.MachinePaths.resolve

    def _patched_resolve(
        runtime_root: Any = None,
        *,
        env: Any = None,
        allow_volatile_for_test: bool = False,
        mountinfo_text: str | None = None,
    ) -> machine.MachinePaths:
        return orig_resolve(
            runtime_root,
            env=env,
            allow_volatile_for_test=True,
            mountinfo_text=mountinfo_text,
        )

    monkeypatch.setattr(machine.MachinePaths, "resolve", classmethod(lambda _cls, *a, **kw: _patched_resolve(*a, **kw)))


def _run_cli(rt_root: Path, argv: list[str], *, output_format: str = "json") -> Any:
    parser = cli_parser.build_parser()
    args = parser.parse_args(argv)
    spec = cli_parser.get_command_spec(args)
    handler = cli_dispatch.HANDLER_REGISTRY[spec.handler]
    return handler(args, _cli_ctx(rt_root, output_format=output_format))


def _render(out: Any, *, output_format: str) -> str:
    ctx = cli_output.RenderContext(
        format="json" if output_format == "json" else "human",
        details=True,
        quiet=False,
        color=False,
        unicode=False,
        terminal_width=120,
        is_tty=False,
    )
    return cli_output.render(out, ctx)


def _wait_until(predicate: Any, *, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for condition.")


def test_agent_config_log_max_bytes_bounds_and_validation() -> None:
    default_cfg = AgentConfig(2, Revision(1), _NODE, "daemon", 5.0, _NOW)
    assert default_cfg.log_max_bytes == DEFAULT_LOG_MAX_BYTES == 10 * 1024 * 1024

    min_cfg = AgentConfig(2, Revision(1), _NODE, "daemon", 5.0, _NOW, log_max_bytes=MIN_LOG_MAX_BYTES)
    assert min_cfg.log_max_bytes == 64 * 1024

    max_cfg = AgentConfig(2, Revision(1), _NODE, "daemon", 5.0, _NOW, log_max_bytes=MAX_LOG_MAX_BYTES)
    assert max_cfg.log_max_bytes == 1024 * 1024 * 1024

    for bad in (MIN_LOG_MAX_BYTES - 1, MAX_LOG_MAX_BYTES + 1, 0, -1, True, "64K", float(MIN_LOG_MAX_BYTES)):
        with pytest.raises(MachineConfigError) as exc_info:
            AgentConfig(2, Revision(1), _NODE, "daemon", 5.0, _NOW, log_max_bytes=bad)  # type: ignore[arg-type]
        assert exc_info.value.code == "invalid_log_max_bytes"


def test_legacy_config_missing_log_max_bytes_defaults_cleanly(tmp_path: Path) -> None:
    _, paths = _init_runtime(tmp_path)
    legacy_payload = {
        "schema_version": 2,
        "revision": 3,
        "machine_name": _NODE.value,
        "agent_mode": "daemon",
        "loop_interval_s": 5.0,
        "updated_at": _NOW,
    }
    atomic_replace_json(paths.config_file, legacy_payload, max_bytes=16_384, mode=0o644)

    loaded = MachineConfigStore(paths).load_readonly()
    assert loaded is not None
    assert loaded.revision == Revision(3)
    assert loaded.log_max_bytes == DEFAULT_LOG_MAX_BYTES

    updated = MachineConfigStore(paths).set_agent_mode("on_demand", now_iso=_NOW)
    assert not isinstance(updated, machine.BusyLockYield)
    persisted_raw = json.loads(paths.config_file.read_text(encoding="utf-8"))
    assert persisted_raw["log_max_bytes"] == DEFAULT_LOG_MAX_BYTES


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("64K", 64 * 1024),
        ("64KiB", 64 * 1024),
        ("65536", 64 * 1024),
        ("10M", 10 * 1024 * 1024),
        ("10MiB", 10 * 1024 * 1024),
        ("1G", 1024 * 1024 * 1024),
        ("1GiB", 1024 * 1024 * 1024),
        ("1073741824", 1024 * 1024 * 1024),
    ],
)
def test_cli_parser_accepts_valid_log_max_size_formats(raw: str, expected: int) -> None:
    parser = cli_parser.build_parser()
    args = parser.parse_args(["agent", "config", "set", "--log-max-size", raw])
    assert args.log_max_size == expected


@pytest.mark.parametrize("bad", ["63K", "63KiB", "65535", "1025M", "1073741825", "abc", "10MB", "0", "-64K"])
def test_cli_parser_rejects_out_of_range_or_invalid_log_max_size(bad: str) -> None:
    parser = cli_parser.build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["agent", "config", "set", "--log-max-size", bad])
    assert exc_info.value.code == 2


def test_cli_set_show_and_preserve_across_unrelated_updates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _allow_volatile(monkeypatch)
    rt_root, paths = _init_runtime(tmp_path)

    set_out = _run_cli(rt_root, ["agent", "config", "set", "--log-max-size", "256K"])
    assert set_out.exit_code == 0
    assert set_out.payload["updates"][0]["new_value"]["log_max_bytes"] == 256 * 1024
    assert set_out.payload["updates"][0]["changed"] is True

    # Unrelated CLI update via --agent-mode must preserve log_max_bytes.
    mode_out = _run_cli(rt_root, ["agent", "config", "set", "--agent-mode", "on_demand"])
    assert mode_out.exit_code == 0
    assert mode_out.payload["updates"][0]["new_value"]["agent_mode"] == "on_demand"
    assert mode_out.payload["updates"][0]["new_value"]["log_max_bytes"] == 256 * 1024

    # Unrelated machine_ctl.set_agent_config, set_agent_mode, and rename_machine must preserve it.
    ctl_res = machine_ctl.set_agent_config(rt_root, external_vram_threshold_mib=2048, allow_volatile_for_test=True)
    assert ctl_res.new_value["log_max_bytes"] == 256 * 1024

    cfg_store = MachineConfigStore(paths)
    after_mode = cfg_store.set_agent_mode("daemon", now_iso=_NOW)
    assert not isinstance(after_mode, machine.BusyLockYield)
    assert after_mode.log_max_bytes == 256 * 1024

    renamed = cfg_store.rename_machine(
        MachineName("node-log-renamed"), registry=machine.ProjectRegistry(paths), now_iso=_NOW
    )
    assert not isinstance(renamed, machine.BusyLockYield)
    assert renamed.log_max_bytes == 256 * 1024

    # Show in JSON and human output formats via real renderer (daemon stopped -> no effective_log_max_bytes).
    show_json = _run_cli(rt_root, ["agent", "config", "show"], output_format="json")
    assert show_json.exit_code == 0
    rendered_json = json.loads(_render(show_json, output_format="json"))
    assert rendered_json["config"]["log_max_bytes"] == 256 * 1024
    assert rendered_json["configured_log_max_bytes"] == 256 * 1024
    assert "effective_log_max_bytes" not in rendered_json

    show_human = _run_cli(rt_root, ["agent", "config", "show"], output_format="human")
    assert show_human.exit_code == 0
    rendered_human = _render(show_human, output_format="human")
    assert "262144" in rendered_human
    assert "Effective log max bytes" not in rendered_human


def test_config_show_omits_effective_when_instance_snapshot_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _allow_volatile(monkeypatch)
    rt_root, paths = _init_runtime(tmp_path)
    machine_ctl.set_agent_config(rt_root, log_max_bytes=256 * 1024, allow_volatile_for_test=True)

    # Mark lifecycle ACTIVE for our own live PID, with a corrupt instance.json on disk.
    ident = machine.MachineIdentity(paths).load_readonly()
    assert ident is not None
    scope = os_env.current_process_scope()
    obs = os_env.observe_process_identity(os.getpid())
    assert obs.state == "present" and obs.stat is not None
    owner = machine.LifecycleOwner(
        kernel.InstanceId("c" * 32), kernel.BootId(scope.boot_id), obs.stat.pid, obs.stat.start_time_ticks
    )
    machine.AgentLifecycleStore(paths).locked_update(
        lambda cur: machine.LifecycleHandoffRecord(
            schema_version=2,
            state="ACTIVE",
            runtime_id=ident.runtime_id,
            startup_sequence=1,
            registry_revision=kernel.Revision(0),
            exiting_from_wake_turn=None,
            owner=owner,
            owner_exited=False,
            handover=None,
            updated_at=_NOW,
            local_wake_turn=0,
        ),
        blocking=True,
    )
    paths.diagnostics_instance_file.parent.mkdir(parents=True, exist_ok=True)
    paths.diagnostics_instance_file.write_text("{unreadable", encoding="utf-8")

    show_degraded = _run_cli(rt_root, ["agent", "config", "show"], output_format="json")
    rendered_degraded = json.loads(_render(show_degraded, output_format="json"))
    assert rendered_degraded["configured_log_max_bytes"] == 256 * 1024
    assert "effective_log_max_bytes" not in rendered_degraded

    show_degraded_human = _run_cli(rt_root, ["agent", "config", "show"], output_format="human")
    rendered_degraded_human = _render(show_degraded_human, output_format="human")
    assert "262144" in rendered_degraded_human
    assert "Effective log max bytes" not in rendered_degraded_human


def test_corrupt_config_fails_cleanly_not_suppressed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _allow_volatile(monkeypatch)
    rt_root, paths = _init_runtime(tmp_path)
    paths.config_file.write_text("{corrupt-json", encoding="utf-8")

    with pytest.raises(MachineConfigError) as exc_info:
        machine_ctl.show_agent_config(rt_root, allow_volatile_for_test=True)
    assert exc_info.value.code == "config_corrupt"

    with pytest.raises(MachineConfigError):
        _run_cli(rt_root, ["agent", "config", "show"])

    def _forbid_popen(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Popen must not be called when config.json is corrupt.")

    monkeypatch.setattr(subprocess, "Popen", _forbid_popen)
    start_res = activation.start_local_agent(rt_root, timeout_seconds=5.0, allow_volatile_for_test=True)
    assert start_res.outcome == "failed"
    assert start_res.reason is not None
    assert start_res.reason.code == "config_corrupt"


def test_entry_and_activation_delegate_single_point_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rt_root, paths = _init_runtime(tmp_path)
    machine_ctl.set_agent_config(rt_root, log_max_bytes=128 * 1024, allow_volatile_for_test=True)

    # 1. Foreground entry/agent.py leaves log_max_bytes=None when omitted so AgentDaemon resolves once at startup.
    fg_cfg = agent_entry.parse_agent_args(["--machine-runtime-root", str(rt_root)])
    assert fg_cfg.log_max_bytes is None
    with agent_entry.managed_agent_daemon(fg_cfg, paths=paths) as daemon:
        assert daemon._config.log_max_bytes is None  # noqa: SLF001

    # 2. Explicit CLI override is preserved on AgentDaemonConfig.
    override_cfg = agent_entry.parse_agent_args(
        ["--machine-runtime-root", str(rt_root), "--log-max-bytes", str(512 * 1024)]
    )
    with agent_entry.managed_agent_daemon(override_cfg, paths=paths) as daemon:
        assert daemon._config.log_max_bytes == 512 * 1024  # noqa: SLF001

    # 3. Detached activation._default_spawn_agent does NOT bake persisted --log-max-bytes into child argv.
    captured_argv: list[str] = []

    class _DummyPopen:
        pid = 12345

    def _fake_popen(argv: list[str], **_kwargs: Any) -> _DummyPopen:
        captured_argv.extend(argv)
        return _DummyPopen()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    activation._default_spawn_agent(paths, instance_id=kernel.InstanceId("a" * 32))  # noqa: SLF001
    assert "--log-max-bytes" not in captured_argv


def test_real_daemon_rotates_and_does_not_hot_reload_log_max_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _allow_volatile(monkeypatch)
    rt_root, paths = _init_runtime(tmp_path)
    machine_ctl.set_agent_config(rt_root, log_max_bytes=64 * 1024, allow_volatile_for_test=True)

    ident = machine.MachineIdentity(paths).load_readonly()
    assert ident is not None
    inst_id = kernel.InstanceId("b" * 32)
    log_path = paths.root / "logs" / "agent.log"

    def _make_daemon() -> AgentDaemon:
        dcfg = AgentDaemonConfig(
            runtime_root=paths.root,
            loop_interval_s=0.05,
            instance_id=inst_id,
            log_path=log_path,
            install_signal_handlers=False,
        )
        port = isolation.PooledWorkerPort(
            runtime_root=paths.root, runtime_id=ident.runtime_id, owner_instance_id=inst_id
        )
        return AgentDaemon(
            dcfg,
            paths=paths,
            identity=machine.MachineIdentity(paths),
            config_store=MachineConfigStore(paths),
            registry=machine.ProjectRegistry(paths),
            lifecycle_store=machine.AgentLifecycleStore(paths),
            capacity=machine.CapacityLedger(paths),
            gpu_policy_store=machine.GpuPolicyStore(paths),
            external_vram=machine.ExternalVramObserver(paths, MachineConfigStore(paths), machine.CapacityLedger(paths)),
            port=port,
        )

    daemon = _make_daemon()
    stop_event = threading.Event()
    result_box: list[Any] = []
    thread = threading.Thread(target=lambda: result_box.append(daemon.run(stop_event=stop_event)), daemon=True)
    thread.start()

    try:
        last_seen: dict[str, Any] = {}

        def _is_active_with_telemetry() -> bool:
            if result_box:
                raise AssertionError(f"Daemon exited early: {result_box[0]!r}")
            rec = machine.AgentLifecycleStore(paths).read_lifecycle_readonly()
            last_seen["rec"] = None if rec is None else (rec.state, rec.owner)
            if rec is None or rec.state != "ACTIVE" or rec.owner is None:
                return False
            verified = VerifiedProcessIdentity(rec.owner.boot_id, rec.owner.pid, rec.owner.start_ticks)
            snap = TelemetryReader(paths.root).read_snapshot(
                verified_process=verified, expected_instance_id=rec.owner.instance_id
            )
            last_seen["instance"] = snap.instance
            last_seen["reasons"] = snap.reasons
            log_info = snap.instance.get("log") if snap.instance is not None else None
            return isinstance(log_info, dict) and log_info.get("effective_log_max_bytes") == 64 * 1024

        try:
            _wait_until(_is_active_with_telemetry)
        except AssertionError as exc:
            raise AssertionError(f"{exc} last_seen={last_seen!r}") from exc

        # Update config mid-run to 256 KiB; running daemon must NOT hot-reload.
        _run_cli(rt_root, ["agent", "config", "set", "--log-max-size", "256K"])
        show_mid = _run_cli(rt_root, ["agent", "config", "show"], output_format="json")
        rendered_mid_json = json.loads(_render(show_mid, output_format="json"))
        assert rendered_mid_json["configured_log_max_bytes"] == 256 * 1024
        assert rendered_mid_json["effective_log_max_bytes"] == 64 * 1024

        show_mid_human = _run_cli(rt_root, ["agent", "config", "show"], output_format="human")
        rendered_mid_human = _render(show_mid_human, output_format="human")
        assert "262144" in rendered_mid_human
        assert "65536" in rendered_mid_human

        # Writing past 64 KiB (well below 256 KiB) must rotate agent.log -> agent.log.1.
        writer = daemon._handles.telemetry_writer  # noqa: SLF001
        assert writer is not None
        payload_line = "x" * 16_000
        for _ in range(6):
            writer.append_log(payload_line)

        rotated_path = log_path.with_name("agent.log.1")
        _wait_until(rotated_path.exists)
        assert rotated_path.stat().st_size > 0
        assert log_path.stat().st_size < 256 * 1024
    finally:
        stop_event.set()
        thread.join(timeout=10.0)
        assert not thread.is_alive()

    assert result_box and result_box[0].admitted is True

    # Restarted daemon picks up the newly persisted 256 KiB limit.
    daemon2 = _make_daemon()
    stop_event2 = threading.Event()
    result_box2: list[Any] = []
    thread2 = threading.Thread(target=lambda: result_box2.append(daemon2.run(stop_event=stop_event2)), daemon=True)
    thread2.start()
    try:

        def _restarted_with_new_limit() -> bool:
            if result_box2:
                raise AssertionError(f"Restarted daemon exited early: {result_box2[0]!r}")
            rec = machine.AgentLifecycleStore(paths).read_lifecycle_readonly()
            if rec is None or rec.state != "ACTIVE" or rec.owner is None:
                return False
            verified = VerifiedProcessIdentity(rec.owner.boot_id, rec.owner.pid, rec.owner.start_ticks)
            snap = TelemetryReader(paths.root).read_snapshot(
                verified_process=verified, expected_instance_id=rec.owner.instance_id
            )
            log_info = snap.instance.get("log") if snap.instance is not None else None
            return isinstance(log_info, dict) and log_info.get("effective_log_max_bytes") == 256 * 1024

        _wait_until(_restarted_with_new_limit)
    finally:
        stop_event2.set()
        thread2.join(timeout=10.0)
        assert not thread2.is_alive()

    assert result_box2 and result_box2[0].admitted is True
