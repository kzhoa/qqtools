"""Unit tests for Stage 2C: NVML external VRAM policy, AgentConfig L1, TTY checks, and rendering."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.agent import external_vram
from qqtools.plugins.qexp.agent.config import (
    AGENT_CONFIG_VERSION,
    DEFAULT_EXTERNAL_VRAM_POLICY,
    DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB,
    AgentConfig,
    load_agent_config,
    set_agent_config,
)
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli import interaction
from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.commands import configuration as configuration_commands
from qqtools.plugins.qexp.runtime.locks import exclusive
from qqtools.plugins.qexp.runtime.paths import machine_runtime_paths
from qqtools.plugins.qexp.runtime.resources.idle_job import write_idle_job_ownership
from qqtools.plugins.qexp.runtime.store import atomic_replace


def test_is_interactive_session_checks_stdin_and_stderr_not_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    args = argparse.Namespace(no_input=False, yes=False, format="human")
    monkeypatch.setattr(interaction.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(interaction.sys, "stdout", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(interaction.sys, "stderr", SimpleNamespace(isatty=lambda: True))
    assert interaction.is_interactive_session(args) is True

    monkeypatch.setattr(interaction.sys, "stderr", SimpleNamespace(isatty=lambda: False))
    assert interaction.is_interactive_session(args) is False

    monkeypatch.setattr(interaction.sys, "stderr", SimpleNamespace(isatty=lambda: True))
    assert interaction.is_interactive_session(argparse.Namespace(no_input=True, yes=False, format="human")) is False
    assert interaction.is_interactive_session(argparse.Namespace(no_input=False, yes=False, format="json")) is False


def test_agent_config_l1_defaults_and_machine_scope_applies_to_message(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "rt")
    initialize_machine(runtime, "host-a")

    # Simulate legacy v1 config file without external_vram_* keys.
    atomic_replace(
        runtime.paths["global_config"],
        {
            "agent_config": {
                "version": AGENT_CONFIG_VERSION,
                "name": "host-a",
                "agent_mode": "daemon",
                "log_max_bytes": 10 * 1024 * 1024,
                "revision": 2,
                "provenance": "configured",
            }
        },
    )
    loaded = load_agent_config(runtime)
    assert loaded.external_vram_threshold_mib == DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB
    assert loaded.external_vram_policy == DEFAULT_EXTERNAL_VRAM_POLICY

    with pytest.raises(ValueError, match="non-negative integer"):
        AgentConfig(name="host-a", external_vram_threshold_mib=-1)
    with pytest.raises(ValueError, match="external_vram_policy"):
        AgentConfig(name="host-a", external_vram_policy="invalid-mode")

    updated = set_agent_config(
        runtime,
        external_vram_threshold_mib=2048,
        external_vram_policy="skip-busy",
    )
    assert updated.external_vram_threshold_mib == 2048
    assert updated.external_vram_policy == "skip-busy"

    res = configuration_commands.set_config(
        "agent",
        cfg=None,
        runtime=runtime,
        values={"external_vram_threshold_mib": 512, "external_vram_policy": "prefer-clean"},
    )
    assert res["applies_to"] == "machine host-a only"
    text = render(CliOutput(OutputKind.CONFIG, res), "human")
    assert "applies to" in text.lower()
    assert "machine host-a only" in text


def test_external_vram_probe_exclusions_graceful_fallback_and_lock_discipline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MachineRuntime(tmp_path / "rt")
    initialize_machine(runtime, "g1")

    # Mark GPU 1 as held by Idle Job and GPU 0 as qexp-reserved.
    write_idle_job_ownership(
        runtime.root,
        {
            "version": 1,
            "runtime_id": runtime.observe_instance_id(),
            "boot_id": "00000000-0000-4000-8000-000000000001",
            "instance_id": "a" * 32,
            "phase": "running",
            "config_revision": 1,
            "gpu_ids": [1],
            "parent_pid": 12345,
            "parent_start_ticks": 1,
            "created_at": "2026-12-10T00:00:00Z",
        },
    )

    probed_ids: list[int] = []
    lock_path = machine_runtime_paths(runtime.root)["reservation_lock"]

    def fake_probe(gpu_ids):
        # Verify gpu-reservations.lock is NOT held during NVML probe.
        with exclusive(lock_path, blocking=False) as acquired:
            assert acquired is True
        probed_ids.extend(gpu_ids)
        return "available", {2: 256, 3: 4096}, None

    obs = external_vram.observe_external_vram(
        runtime,
        [0, 1, 2, 3],
        reserved_gpu_ids={0},
        threshold_mib=1024,
        policy="prefer-clean",
        probe_fn=fake_probe,
    )
    assert probed_ids == [2, 3]
    assert obs["gpus"]["0"]["excluded_reason"] == "qexp_reserved"
    assert obs["gpus"]["1"]["excluded_reason"] == "idle_job"
    assert obs["gpus"]["2"]["busy"] is False
    assert obs["gpus"]["3"]["busy"] is True
    assert obs["busy_gpu_ids"] == [3]

    # Policy behaviors:
    prefer_order, prefer_skipped = external_vram.order_free_gpus_by_external_vram([3, 2, 1], obs)
    assert prefer_order == [2, 1, 3]
    assert prefer_skipped == []

    skip_obs = {**obs, "policy": "skip-busy", "blocked_gpu_ids": [3]}
    skip_order, skip_skipped = external_vram.order_free_gpus_by_external_vram([3, 2, 1], skip_obs)
    assert skip_order == [2, 1]
    assert skip_skipped == [3]

    ignore_obs = {**obs, "policy": "ignore", "blocked_gpu_ids": []}
    ignore_order, ignore_skipped = external_vram.order_free_gpus_by_external_vram([3, 2, 1], ignore_obs)
    assert ignore_order == [3, 2, 1]
    assert ignore_skipped == []

    # Graceful fallback when pynvml raises or is missing.
    monkeypatch.setitem(sys.modules, "pynvml", None)
    status, readings, reason = external_vram.probe_nvml_external_vram([0, 1])
    assert status == "unavailable"
    assert readings == {}
    assert reason in {"pynvml_not_installed", "nvml_unavailable"}


def test_machine_list_and_gpus_render_external_vram_and_policy_differences() -> None:
    machines_payload = [
        {
            "machine": {"machine_name": "g1"},
            "state": {
                "freshness": "fresh",
                "agent": {"agent": {"heartbeat_at": "2026-12-10T00:00:00Z"}},
                "gpu": {
                    "gpu": {
                        "visible_gpu_ids": [0, 1],
                        "free_gpu_ids": [0, 1],
                        "gpu_policy": {},
                        "external_vram": {
                            "status": "available",
                            "policy": "skip-busy",
                            "threshold_mib": 1024,
                            "busy_gpu_ids": [1],
                        },
                    }
                },
            },
        }
    ]
    text = render(CliOutput(OutputKind.MACHINES, machines_payload), "human")
    assert "External VRAM" in text
    assert "1 busy (>=1024 MiB) · skip-busy" in text

    gpu_payload = {
        "action": "shown",
        "machine_runtime_root": "/tmp/rt",
        "mode": "auto",
        "source": "discovery",
        "revision": 1,
        "previous_revision": None,
        "current_revision": 1,
        "configured_gpu_ids": None,
        "discovered_gpu_ids": [0, 1],
        "visible_gpu_ids": [0, 1],
        "undiscovered_configured_gpu_ids": None,
        "reserved_gpu_ids": [],
        "unreserved_gpu_ids": [0, 1],
        "draining_gpu_ids": [],
        "entered_draining_gpu_ids": [],
        "discovery_status": "available",
        "visible_status": "available",
        "warnings": [],
        "agent_running": True,
        "external_vram": {
            "status": "available",
            "policy": "prefer-clean",
            "threshold_mib": 1024,
            "busy_gpu_ids": [1],
            "gpus": {
                "0": {"gpu_id": 0, "external_vram_mib": 120, "busy": False, "excluded_reason": None},
                "1": {"gpu_id": 1, "external_vram_mib": 4096, "busy": True, "excluded_reason": None},
            },
        },
    }
    gpu_details = render(CliOutput(OutputKind.GPU_POLICY, gpu_payload, {"details": True}), "human")
    assert "External VRAM policy: prefer-clean" in gpu_details
    assert "External VRAM threshold: 1024 MiB" in gpu_details
    assert "4096 MiB [busy]" in gpu_details


def test_agent_helpers_load_external_vram_from_machine_root_and_heartbeat_stays_nvml_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from qqtools.plugins.qexp.agent import external_vram, helpers
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.runtime.store import atomic_replace

    runtime = MachineRuntime(tmp_path / "machine")
    project_runtime_root = runtime.root / "projects" / "proj-1"
    project_runtime_root.mkdir(parents=True)
    cached_path = external_vram.external_vram_cache_path(runtime.root)
    cached_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        cached_path,
        {
            "external_vram": {
                "status": "available",
                "reason": None,
                "threshold_mib": 1024,
                "policy": "skip-busy",
                "busy_gpu_ids": [1],
                "blocked_gpu_ids": [1],
                "gpus": {"1": {"gpu_id": 1, "external_vram_mib": 2048, "busy": True, "excluded_reason": None}},
            }
        },
    )

    captured_gpu_policies: list[dict] = []
    monkeypatch.setattr(helpers, "load_machine_policy", lambda _cfg: SimpleNamespace(agent_mode="on_demand"))
    monkeypatch.setattr(
        helpers,
        "publish_machine_snapshots",
        lambda _cfg, **kwargs: captured_gpu_policies.append(kwargs["gpu_policy"]),
    )
    cfg = SimpleNamespace(
        shared_root=tmp_path / ".qexp",
        runtime_root=project_runtime_root,
        machine_name="g1",
    )
    (cfg.shared_root / "machines" / "g1" / "state").mkdir(parents=True)
    helpers._publish_project_snapshot(
        cfg,
        instance_id="inst-1",
        pid=123,
        visible=[0, 1],
        reserved=[],
        reservations=[],
        project_id="proj-1",
        heartbeat_interval_seconds=1.0,
        started_at="2026-12-10T00:00:00Z",
        gpu_policy={"mode": "auto"},
    )
    assert len(captured_gpu_policies) == 1
    assert captured_gpu_policies[0]["external_vram"]["busy_gpu_ids"] == [1]

    # Control-plane heartbeat must reuse cached cycle_external_vram_observation without NVML probes.
    from qqtools.plugins.qexp.agent import control_plane

    monkeypatch.setattr(
        external_vram,
        "observe_external_vram",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("heartbeat must not call NVML")),
    )
    runtime.cycle_external_vram_observation = external_vram.load_cached_external_vram(runtime.root)
    intents: list[dict] = []
    fake_plane = SimpleNamespace(
        _runtime=SimpleNamespace(
            root=runtime.root,
            cycle_external_vram_observation=runtime.cycle_external_vram_observation,
            registration_renewal_intent=lambda: None,
            working_set=SimpleNamespace(select_registration_renewals=lambda **_kwargs: ((), 0.0)),
            publish_machine_snapshot_intent=lambda **kwargs: intents.append(kwargs),
        ),
        _instance_id="inst-1",
        _loop_interval=1.0,
        _started_at="2026-12-10T00:00:00Z",
        _registry_revision=1,
        _supervised_bindings=lambda: (),
        _gpu_policy_view=lambda _reserved: SimpleNamespace(visible_gpu_ids=(0, 1), to_dict=lambda: {"mode": "auto"}),
    )
    monkeypatch.setattr(control_plane, "reservation_snapshot", lambda _root: SimpleNamespace(reservations=[]))
    monkeypatch.setattr(control_plane, "_read_pid", lambda _rt: 123)
    status = control_plane._MachineControlPlane._publish_project_heartbeats(fake_plane)
    assert status == "queued"
    assert intents[0]["gpu_policy"]["external_vram"]["busy_gpu_ids"] == [1]


def test_observe_gpu_policy_caches_discovery_and_external_vram_within_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp import gpu_policy
    from qqtools.plugins.qexp.agent import dispatch_loop, external_vram
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.setup import initialize_machine

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "g1")

    now = [100.0]
    monkeypatch.setattr(dispatch_loop.time, "monotonic", lambda: now[0])

    discover_calls = 0

    def fake_discover_a() -> gpu_policy.GpuDiscovery:
        nonlocal discover_calls
        discover_calls += 1
        return gpu_policy.GpuDiscovery((0, 1), "available", None)

    vram_calls = 0

    def fake_vram(_runtime, visible_gpu_ids, **_kwargs):
        nonlocal vram_calls
        vram_calls += 1
        return {"status": "available", "visible": list(visible_gpu_ids)}

    monkeypatch.setattr(gpu_policy, "discover_gpu_inventory", fake_discover_a)
    monkeypatch.setattr(external_vram, "observe_external_vram", fake_vram)

    dispatch_loop._observe_gpu_policy(runtime, available_gpus=None, instance_id="inst-1")
    dispatch_loop._observe_gpu_policy(runtime, available_gpus=None, instance_id="inst-1")
    assert discover_calls == 1
    assert vram_calls == 1

    # Changing reserved GPUs invalidates the external VRAM cache key while keeping GPU discovery cached.
    dispatch_loop._observe_gpu_policy(
        runtime, available_gpus=None, instance_id="inst-1", reserved_gpu_ids=frozenset({1})
    )
    assert discover_calls == 1
    assert vram_calls == 2

    # Monkeypatching discover_gpu_inventory or advancing past TTL re-probes cleanly.
    def fake_discover_b() -> gpu_policy.GpuDiscovery:
        nonlocal discover_calls
        discover_calls += 1
        return gpu_policy.GpuDiscovery((0,), "available", None)

    monkeypatch.setattr(gpu_policy, "discover_gpu_inventory", fake_discover_b)
    dispatch_loop._observe_gpu_policy(
        runtime, available_gpus=None, instance_id="inst-1", reserved_gpu_ids=frozenset({1})
    )
    assert discover_calls == 2
    assert vram_calls == 3

    now[0] += 3.0
    dispatch_loop._observe_gpu_policy(
        runtime, available_gpus=None, instance_id="inst-1", reserved_gpu_ids=frozenset({1})
    )
    assert discover_calls == 3
    assert vram_calls == 4
