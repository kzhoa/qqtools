from __future__ import annotations

import configparser
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import qexp_integration_gate
from scripts.ci import run_preflight, test_workers


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_resolve_worker_count_clamps_affinity_to_cap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("QQTOOLS_TEST_WORKERS", raising=False)
    monkeypatch.setattr(test_workers.os, "sched_getaffinity", lambda _pid: set(range(64)))

    workers = test_workers.resolve_worker_count(cap=8, proc_cgroup_path=tmp_path / "missing-cgroup")

    assert workers == 8


def test_resolve_worker_count_falls_back_when_sched_getaffinity_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("QQTOOLS_TEST_WORKERS", raising=False)
    monkeypatch.delattr(test_workers.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(test_workers.os, "cpu_count", lambda: 3)

    workers = test_workers.resolve_worker_count(cap=8, proc_cgroup_path=tmp_path / "missing-cgroup")

    assert workers == 3


def test_resolve_worker_count_walks_nested_cgroup_v2_ancestors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("QQTOOLS_TEST_WORKERS", raising=False)
    monkeypatch.setattr(test_workers.os, "sched_getaffinity", lambda _pid: set(range(32)))

    proc_cgroup = _write(tmp_path / "proc-cgroup", "0::/kubepods.slice/pod-1/container-2\n")
    v2_root = tmp_path / "cgroup-v2"
    _write(v2_root / "cpu.max", "max 100000\n")
    _write(v2_root / "kubepods.slice/cpu.max", "600000 100000\n")
    _write(v2_root / "kubepods.slice/pod-1/cpu.max", "350000 100000\n")
    _write(v2_root / "kubepods.slice/pod-1/container-2/cpu.max", "max 100000\n")

    workers = test_workers.resolve_worker_count(
        cap=12,
        proc_cgroup_path=proc_cgroup,
        cgroup_v2_root=v2_root,
        cgroup_v1_roots=(tmp_path / "missing-v1",),
    )

    assert workers == 3


def test_resolve_worker_count_ignores_non_positive_v2_quotas_and_floors_sub_core(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("QQTOOLS_TEST_WORKERS", raising=False)
    monkeypatch.setattr(test_workers.os, "sched_getaffinity", lambda _pid: set(range(16)))

    proc_cgroup = _write(tmp_path / "proc-cgroup", "0::/leaf\n")
    v2_root = tmp_path / "cgroup-v2"
    _write(v2_root / "cpu.max", "0 100000\n")
    _write(v2_root / "leaf/cpu.max", "50000 100000\n")

    workers = test_workers.resolve_worker_count(
        cap=8,
        proc_cgroup_path=proc_cgroup,
        cgroup_v2_root=v2_root,
        cgroup_v1_roots=(tmp_path / "missing-v1",),
    )

    assert workers == 1


def test_resolve_worker_count_walks_nested_cgroup_v1_and_ignores_cpuset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("QQTOOLS_TEST_WORKERS", raising=False)
    monkeypatch.setattr(test_workers.os, "sched_getaffinity", lambda _pid: set(range(32)))

    proc_cgroup = _write(
        tmp_path / "proc-cgroup",
        "2:cpuset:/restricted\n5:cpuacct,cpu:/parent/child\n",
    )
    v1_root = tmp_path / "cgroup-v1-cpu"
    _write(v1_root / "cpu.cfs_quota_us", "-1\n")
    _write(v1_root / "cpu.cfs_period_us", "100000\n")
    _write(v1_root / "parent/cpu.cfs_quota_us", "400000\n")
    _write(v1_root / "parent/cpu.cfs_period_us", "100000\n")
    _write(v1_root / "parent/child/cpu.cfs_quota_us", "-1\n")
    _write(v1_root / "parent/child/cpu.cfs_period_us", "100000\n")
    _write(v1_root / "restricted/cpu.cfs_quota_us", "100000\n")
    _write(v1_root / "restricted/cpu.cfs_period_us", "100000\n")

    workers = test_workers.resolve_worker_count(
        cap=12,
        proc_cgroup_path=proc_cgroup,
        cgroup_v2_root=tmp_path / "missing-v2",
        cgroup_v1_roots=(v1_root,),
    )

    assert workers == 4


def test_resolve_worker_count_takes_min_of_affinity_and_cgroup_quota(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("QQTOOLS_TEST_WORKERS", raising=False)
    monkeypatch.setattr(test_workers.os, "sched_getaffinity", lambda _pid: {0, 1})

    proc_cgroup = _write(tmp_path / "proc-cgroup", "0::/job\n")
    v2_root = tmp_path / "cgroup-v2"
    _write(v2_root / "job/cpu.max", "800000 100000\n")

    workers = test_workers.resolve_worker_count(
        cap=12,
        proc_cgroup_path=proc_cgroup,
        cgroup_v2_root=v2_root,
        cgroup_v1_roots=(tmp_path / "missing-v1",),
    )

    assert workers == 2


@pytest.mark.parametrize("raw", ["", "   ", "0", "-1", "1.5", "abc", "+2", "1_0", "true"])
def test_resolve_worker_count_rejects_invalid_env_override(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("QQTOOLS_TEST_WORKERS", raw)

    with pytest.raises(ValueError, match="QQTOOLS_TEST_WORKERS"):
        test_workers.resolve_worker_count(cap=8)


@pytest.mark.parametrize("cap", [0, -1, True, False, "4", 1.5])
def test_resolve_worker_count_rejects_invalid_cap(cap: object) -> None:
    with pytest.raises(ValueError, match="cap"):
        test_workers.resolve_worker_count(cap=cap)  # type: ignore[arg-type]


def test_resolve_worker_count_honors_valid_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QQTOOLS_TEST_WORKERS", " 5 ")

    assert test_workers.resolve_worker_count(cap=8) == 5


def test_xdist_args_omits_flags_in_serial_mode() -> None:
    assert test_workers.xdist_args(1, dist="loadscope") == ()
    assert test_workers.xdist_args(4, dist="loadscope") == ("-n", "4", "--dist", "loadscope")


def test_run_preflight_commands_adapt_dynamically_and_keep_torch_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QQTOOLS_TEST_WORKERS", "1")
    serial_commands = run_preflight._commands("release-source", "base", "head", "kzhoa")
    unit_non_torch = next(cmd for cmd in serial_commands if "tests/unit" in cmd)
    unit_torch = next(cmd for cmd in serial_commands if "tests/unit/torch" in cmd)
    integration = next(cmd for cmd in serial_commands if "tests/integration" in cmd)
    slow = next(cmd for cmd in serial_commands if any("test_local_responsibility_storage.py" in a for a in cmd))
    for cmd in (unit_non_torch, unit_torch, integration, slow):
        assert "-n" not in cmd
        assert "--dist" not in cmd

    monkeypatch.setenv("QQTOOLS_TEST_WORKERS", "4")
    parallel_commands = run_preflight._commands("release-source", "base", "head", "kzhoa")
    unit_non_torch = next(cmd for cmd in parallel_commands if "tests/unit" in cmd)
    unit_torch = next(cmd for cmd in parallel_commands if "tests/unit/torch" in cmd)
    integration = next(cmd for cmd in parallel_commands if "tests/integration" in cmd)
    slow = next(cmd for cmd in parallel_commands if any("test_local_responsibility_storage.py" in a for a in cmd))
    assert unit_non_torch[-5:-1] == ("-n", "4", "--dist", "loadscope")
    assert "-n" not in unit_torch
    assert integration[-6:-2] == ("-n", "4", "--dist", "loadfile")
    assert slow[-6:-2] == ("-n", "4", "--dist", "load")

    # Parallel CI lane manifests preserve identical worker policies and serial torch isolation.
    qexp_unit_cmds = run_preflight._commands("feature", None, None, None, lane="qexp-unit")
    assert len(qexp_unit_cmds) == 1
    assert qexp_unit_cmds[0][-5:-1] == ("-n", "4", "--dist", "loadscope")

    core_ml_cmds = run_preflight._commands("release-source", None, None, None, lane="core-ml")
    core_unit = next(cmd for cmd in core_ml_cmds if "tests/unit" in cmd)
    core_torch = next(cmd for cmd in core_ml_cmds if "tests/unit/torch" in cmd)
    core_int = next(cmd for cmd in core_ml_cmds if "tests/integration" in cmd)
    core_slow = next(cmd for cmd in core_ml_cmds if any("test_local_responsibility_storage.py" in a for a in cmd))
    assert "--ignore=tests/unit/qexp" in core_unit
    assert core_unit[-5:-1] == ("-n", "4", "--dist", "loadscope")
    assert "-n" not in core_torch
    assert core_int[-6:-2] == ("-n", "4", "--dist", "loadfile")
    assert core_slow[-6:-2] == ("-n", "4", "--dist", "load")


def test_run_preflight_sets_bounded_thread_env(monkeypatch: pytest.MonkeyPatch) -> None:
    envs: list[dict[str, str]] = []
    monkeypatch.setenv("QQTOOLS_TEST_WORKERS", "1")
    monkeypatch.setattr(run_preflight, "check_prerequisites", lambda: None)
    monkeypatch.setattr(run_preflight, "_commands", lambda *_args: (("python", "-V"),))
    monkeypatch.setattr(
        run_preflight.subprocess,
        "run",
        lambda _cmd, **kwargs: envs.append(kwargs["env"]) or SimpleNamespace(returncode=0),
    )

    assert run_preflight.main([]) == 0
    assert len(envs) == 1
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert envs[0][key] == "1"


def test_qexp_integration_gate_adapts_phase_workers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("QQTOOLS_TEST_WORKERS", "1")
    serial = dict(qexp_integration_gate._phase_commands([], tmp_path))
    assert "-n" not in serial["ordinary"] and "--dist" not in serial["ordinary"]
    assert serial["epoch_io"][-2:] == ["-n", "0"] and "--dist" not in serial["epoch_io"]
    assert "-n" not in serial["lifecycle"] and "--dist" not in serial["lifecycle"]

    monkeypatch.delenv("QQTOOLS_TEST_WORKERS", raising=False)
    monkeypatch.setattr(test_workers.os, "sched_getaffinity", lambda _pid: set(range(64)))
    monkeypatch.setattr(test_workers, "_cgroup_quota_cpus", lambda **_kw: None)
    capped = dict(qexp_integration_gate._phase_commands([], tmp_path))
    assert capped["ordinary"][capped["ordinary"].index("-n") + 1] == "4"
    assert capped["epoch_io"][-2:] == ["-n", "0"] and "--dist" not in capped["epoch_io"]
    assert capped["lifecycle"][capped["lifecycle"].index("-n") + 1] == "4"


def test_tox_ini_passes_worker_and_tmpdir_env_and_bounds_unit_threads() -> None:
    config = configparser.ConfigParser(interpolation=None)
    config.read(Path(__file__).resolve().parents[2] / "tox.ini")
    passenv = set(config["testenv"]["passenv"].split())
    assert {"QQTOOLS_TEST_WORKERS", "TMPDIR"} <= passenv
    unit_setenv = config["testenv:unit"]["setenv"]
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert f"{key} = 1" in unit_setenv
