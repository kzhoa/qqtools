"""Unit tests for Option D Push coalescing fast-path, log-tail Pull, and precedence."""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.progress_pull import (
    DEFAULT_TAIL_MAX_BYTES,
    parse_progress_from_log_text,
    pull_progress_from_attempt_log,
)
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.records import AttemptRecord, TaskRecord, TaskSpec
from qqtools.plugins.qexp.task_list_observation import enrich_task_rows
from qqtools.qexp import progress


@pytest.fixture
def clean_push_reporter(monkeypatch):
    progress.flush(timeout=0)
    for name in (
        "RANK",
        "SLURM_PROCID",
        "OMPI_COMM_WORLD_RANK",
        "QEXP_PROGRESS_V3_PATH",
        "QEXP_PROGRESS_INTERVAL_SECONDS",
        "QEXP_PROGRESS_DETAIL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(progress, "_reporter", None)
    yield
    progress.flush(timeout=1)


def _sample_task(
    *,
    task_id: str = "task-1",
    projection: str = "running",
    attempt_id: str | None = "attempt-1",
    attempt_number: int = 1,
) -> TaskRecord:
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine="gpu-1",
        spec=TaskSpec(
            command=["python", "train.py"],
            working_directory="/tmp/work",
            requested_gpus=1,
        ),
        queue_rank=1,
        name="train-job",
    )
    task.state["projection"] = projection
    task.attempt_control["current_attempt_id"] = attempt_id
    task.attempt_control["current_attempt_number"] = attempt_number
    return task


def _sample_attempt(
    *,
    task: TaskRecord,
    attempt_id: str = "attempt-1",
    attempt_number: int = 1,
    phase: str = "running",
    machine_name: str = "gpu-1",
) -> AttemptRecord:
    attempt = AttemptRecord.claimed(
        task,
        machine_name,
        [0],
        "res-1",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id=attempt_id,
    )
    attempt.attempt_number = attempt_number
    attempt.phase = phase
    attempt.process["log_references"] = [f"{task.task_id}/{attempt_id}.log"]
    if phase in {"starting", "running"}:
        attempt.process["wrapper_pid"] = 12345
        attempt.process["wrapper_start_time_ticks"] = 67890
    return attempt


def test_push_coalescing_fast_path_skips_metrics_and_bypasses_boundaries(tmp_path, monkeypatch, clean_push_reporter):
    v3_path = tmp_path / "latest-v3.json"
    monkeypatch.setenv("QEXP_PROGRESS_V3_PATH", str(v3_path))
    monkeypatch.setenv("QEXP_PROGRESS_INTERVAL_SECONDS", "60")

    capture_calls = 0
    normalize_calls = 0
    reporter_calls = 0
    orig_capture = progress.capture_metrics
    orig_normalize = progress.normalize_overall

    def tracked_capture(metrics):
        nonlocal capture_calls
        capture_calls += 1
        return orig_capture(metrics)

    def tracked_normalize(overall):
        nonlocal normalize_calls
        normalize_calls += 1
        return orig_normalize(overall)

    monkeypatch.setattr(progress, "capture_metrics", tracked_capture)
    monkeypatch.setattr(progress, "normalize_overall", tracked_normalize)

    # Tick 1 flushes immediately (_next_offer_monotonic == 0.0).
    assert progress.update(stage="train", current=1, total=100, metrics={"loss": 1.0}) is True
    reporter = progress._reporter
    assert reporter is not None
    orig_reporter_update = reporter.update

    def tracked_reporter_update(*args, **kwargs):
        nonlocal reporter_calls
        reporter_calls += 1
        return orig_reporter_update(*args, **kwargs)

    monkeypatch.setattr(reporter, "update", tracked_reporter_update)

    assert capture_calls == 1
    assert normalize_calls == 1

    # Intermediate same-stage ticks within window coalesce before metrics/overall/lock.
    assert progress.update(stage="train", current=2, total=100, metrics={"loss": 0.9}) is True
    assert progress.update(stage="train", current=3, total=100, metrics={"loss": 0.8}) is True
    assert capture_calls == 1
    assert normalize_calls == 1
    assert reporter_calls == 0

    # Completion (current == total) bypasses throttle.
    assert progress.update(stage="train", current=100, total=100, metrics={"loss": 0.1}) is True
    assert reporter_calls == 1
    assert capture_calls == 2

    # Stage transition bypasses throttle.
    assert progress.update(stage="validation", current=1, total=10, metrics={"val_loss": 0.2}) is True
    assert reporter_calls == 2
    assert capture_calls == 3

    # Managed close stops subsequent offers immediately.
    reporter._managed = True
    progress._close_managed_progress()
    assert progress.update(stage="validation", current=2, total=10) is False


def test_managed_offer_coalescing_fast_path(tmp_path, monkeypatch, clean_push_reporter):
    v3_path = tmp_path / "managed-v3.json"
    monkeypatch.setenv("QEXP_PROGRESS_V3_PATH", str(v3_path))
    monkeypatch.setenv("QEXP_PROGRESS_INTERVAL_SECONDS", "60")

    capture_calls = 0
    orig_capture = progress.capture_metrics

    def tracked_capture(metrics):
        nonlocal capture_calls
        capture_calls += 1
        return orig_capture(metrics)

    monkeypatch.setattr(progress, "capture_metrics", tracked_capture)

    assert (
        progress._offer_managed_progress(
            stage="train",
            current=1,
            total=10,
            unit="batch",
            message_parts=("Epoch", 1),
            render_message=lambda parts: f"{parts[0]} {parts[1]}",
            metrics={"loss": 0.5},
        )
        is True
    )
    assert capture_calls == 1
    assert (
        progress._offer_managed_progress(
            stage="train",
            current=2,
            total=10,
            unit="batch",
            message_parts=("Epoch", 1),
            render_message=lambda parts: f"{parts[0]} {parts[1]}",
            metrics={"loss": 0.4},
        )
        is True
    )
    assert capture_calls == 1

    assert (
        progress._offer_managed_progress(
            stage="train",
            current=10,
            total=10,
            unit="batch",
            message_parts=("Epoch", 1),
            render_message=lambda parts: f"{parts[0]} {parts[1]}",
            metrics={"loss": 0.1},
        )
        is True
    )
    assert capture_calls == 2


def test_parse_qpipeline_log_lines_and_eta_and_rank_filter():
    log_text = "\n".join(
        [
            "[2026-12-10 12:00:00,000][progress.py:481][INFO] [Train] Batch 10/100 loss: 0.5000 LR: 0.001000",
            "[2026-12-10 12:00:05,000][progress.py:481][INFO] [rank=1] [Train] Batch 99/100 loss: 0.9999 LR: 0.5",
            "[2026-12-10 12:00:10,000][progress.py:481][INFO] [Train] Batch 30/100 loss: 0.2500 LR: 0.001000",
        ]
    )
    obs = parse_progress_from_log_text(
        log_text,
        task_id="task-1",
        attempt_id="attempt-1",
        attempt_number=1,
        machine_name="gpu-1",
    )
    assert obs is not None
    assert obs["source"] == "log"
    assert obs["parser"] == "qpipeline"
    assert obs["eta_seconds"] == pytest.approx(35.0)
    assert obs["progress"]["activity"] == {
        "stage": "train",
        "current": 30,
        "total": 100,
        "unit": "batch",
        "message": None,
    }
    assert obs["progress"]["metrics"] == {"loss": 0.25, "lr": 0.001}


def test_parse_qpipeline_epoch_reset_and_validation_stage():
    log_text = "\n".join(
        [
            "[2026-12-10 12:00:00] [Train] Epoch 1/2 Batch 100/100 loss: 0.2 LR: 0.001",
            "[2026-12-10 12:00:05] [Train] Epoch 2/2 Batch 10/100 loss: 0.18 LR: 0.001",
            "[2026-12-10 12:00:15] [Train] Epoch 2/2 Batch 30/100 loss: 0.15 LR: 0.001",
        ]
    )
    obs = parse_progress_from_log_text(
        log_text,
        task_id="task-1",
        attempt_id="attempt-1",
        attempt_number=1,
        machine_name="gpu-1",
    )
    assert obs is not None
    # Baseline anchored to Epoch 2/2 Batch 10 (not Epoch 1 Batch 100): (100-30) / (20/10s) = 35s.
    assert obs["eta_seconds"] == pytest.approx(35.0)
    assert obs["progress"]["activity"]["message"] == "Epoch 2/2"

    val_obs = parse_progress_from_log_text(
        "\x1b[32m[Val] Batch 4/10 val_loss: 0.3100\x1b[0m",
        task_id="task-1",
        attempt_id="attempt-1",
        attempt_number=1,
        machine_name="gpu-1",
        default_timestamp=datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc),
    )
    assert val_obs is not None
    assert val_obs["progress"]["activity"]["stage"] == "validation"
    assert val_obs["progress"]["activity"]["current"] == 4
    assert val_obs["progress"]["metrics"] == {"val_loss": 0.31}


def test_parse_tqdm_determinate_open_and_non_progress_text():
    tqdm_text = (
        "Train:  10%|#         | 100/1000 [00:20<03:00, 5.00batch/s]\r"
        "Train:  42%|####2     | 420/1000 [01:20<01:50, 5.23batch/s, loss=0.25, lr=0.001]\r"
    )
    obs = parse_progress_from_log_text(
        tqdm_text,
        task_id="task-1",
        attempt_id="attempt-1",
        attempt_number=1,
        machine_name="gpu-1",
        default_timestamp=datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc),
    )
    assert obs is not None
    assert obs["parser"] == "tqdm"
    assert obs["progress"]["activity"] == {
        "stage": "train",
        "current": 420,
        "total": 1000,
        "unit": "batch",
        "message": None,
    }
    assert obs["eta_seconds"] == 110.0
    assert obs["progress"]["metrics"] == {"loss": 0.25, "lr": 0.001}

    open_obs = parse_progress_from_log_text(
        "Loading: 120it [00:24,  5.00it/s]\r",
        task_id="task-1",
        attempt_id="attempt-1",
        attempt_number=1,
        machine_name="gpu-1",
    )
    assert open_obs is not None
    assert open_obs["progress"]["activity"]["total"] is None
    assert open_obs["progress"]["activity"]["current"] == 120

    assert (
        parse_progress_from_log_text(
            "Starting job\nHTTP 200 OK\n2026-12-10 CUDA device 0 ready\n",
            task_id="task-1",
            attempt_id="attempt-1",
            attempt_number=1,
            machine_name="gpu-1",
        )
        is None
    )


def test_pull_enforces_tail_bound_and_rejects_symlinks(tmp_path):
    cfg = SimpleNamespace(shared_root=tmp_path / ".qexp", machine_name="gpu-1")
    task = _sample_task()
    attempt = _sample_attempt(task=task)
    logs_dir = shared_paths(cfg.shared_root)["logs"] / task.task_id
    logs_dir.mkdir(parents=True)
    log_file = logs_dir / f"{attempt.attempt_id}.log"

    # Progress ONLY before last 64 KiB -> bounded tail ignores stale progress.
    filler = "filler line 0123456789abcdef\n" * ((DEFAULT_TAIL_MAX_BYTES // 28) + 200)
    log_file.write_text("[Train] Batch 1/10 loss: 0.9 LR: 0.001\n" + filler, encoding="utf-8")
    assert pull_progress_from_attempt_log(cfg, task, attempt) is None

    # Progress inside last 64 KiB succeeds even on large log.
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write("[Train] Batch 8/10 loss: 0.2 LR: 0.001\n")
    pulled = pull_progress_from_attempt_log(cfg, task, attempt)
    assert pulled is not None
    assert pulled["progress"]["activity"]["current"] == 8

    # Symlinked log target is rejected safely.
    outside = tmp_path / "outside.log"
    outside.write_text("[Train] Batch 9/10 loss: 0.1 LR: 0.001\n", encoding="utf-8")
    log_file.unlink()
    os.symlink(outside, log_file)
    assert pull_progress_from_attempt_log(cfg, task, attempt) is None


def test_precedence_and_scope_and_details_provenance(tmp_path, monkeypatch):
    from qqtools.plugins.qexp import task_list_observation

    cfg = SimpleNamespace(shared_root=tmp_path / ".qexp", machine_name="gpu-1")
    (cfg.shared_root / "project").mkdir(parents=True)

    # 1) Terminal task NEVER triggers Pull.
    pull_calls = 0
    orig_pull = task_list_observation.pull_progress_from_attempt_log

    def spy_pull(*args, **kwargs):
        nonlocal pull_calls
        pull_calls += 1
        return orig_pull(*args, **kwargs)

    monkeypatch.setattr(task_list_observation, "pull_progress_from_attempt_log", spy_pull)

    terminal_task = _sample_task(projection="succeeded", attempt_id="attempt-1", attempt_number=1)
    terminal_attempt = _sample_attempt(task=terminal_task, phase="succeeded", attempt_id="attempt-1", attempt_number=1)
    active_task = terminal_task
    active_attempt = terminal_attempt
    monkeypatch.setattr(
        task_list_observation,
        "load_task",
        lambda _cfg, _task_id: active_task,
    )
    monkeypatch.setattr(
        task_list_observation,
        "_read_attempt",
        lambda _cfg, _task: (active_attempt, None),
    )
    monkeypatch.setattr(
        task_list_observation,
        "observe_reporting_policies",
        lambda _cfg, tasks: {t.task_id: {"state": "disabled", "reason": None} for t in tasks},
    )
    monkeypatch.setattr(task_list_observation, "_running_registration_generation", lambda _cfg, _m: "gen-1")

    log_dir = shared_paths(cfg.shared_root)["logs"] / terminal_task.task_id
    log_dir.mkdir(parents=True)
    (log_dir / "attempt-1.log").write_text("[Train] Batch 5/10 loss: 0.4 LR: 0.001\n", encoding="utf-8")

    terminal_rows = enrich_task_rows(
        cfg, [terminal_task], [{"task_id": "task-1"}], ["overall-progress", "activity", "summary"]
    )
    assert pull_calls == 0
    assert terminal_rows[0]["progress_scoped"]["observation_state"] == "no_report"

    # 2) Retried running task reads ONLY current_attempt (#2) log.
    (log_dir / "attempt-2.log").write_text("[Train] Batch 3/20 loss: 0.15 LR: 0.0005\n", encoding="utf-8")
    running_task = _sample_task(projection="running", attempt_id="attempt-2", attempt_number=2)
    running_attempt = _sample_attempt(task=running_task, phase="running", attempt_id="attempt-2", attempt_number=2)
    active_task = running_task
    active_attempt = running_attempt

    pulled_rows = enrich_task_rows(
        cfg, [running_task], [{"task_id": "task-1"}], ["overall-progress", "activity", "summary"]
    )
    assert pull_calls == 1
    assert pulled_rows[0]["selected_progress_protocol_version"] == 3
    assert pulled_rows[0]["progress_scoped"]["source"] == "log"
    assert pulled_rows[0]["progress_scoped"]["progress"]["activity"]["current"] == 3
    assert pulled_rows[0]["progress_scoped"]["progress"]["activity"]["total"] == 20

    # 3) Push unavailable diagnostics must NEVER be masked by Pull.
    monkeypatch.setattr(
        task_list_observation,
        "_progress_observations",
        lambda *_args, **_kwargs: (
            {"status": "unavailable", "observation_state": "unavailable", "reason": "identity_mismatch"},
            {"status": "unavailable", "observation_state": "unavailable", "reason": "identity_mismatch"},
            {"status": "unavailable", "observation_state": "unavailable", "reason": "identity_mismatch"},
            None,
        ),
    )
    unavailable_rows = enrich_task_rows(
        cfg, [running_task], [{"task_id": "task-1"}], ["overall-progress", "activity", "summary"]
    )
    assert pull_calls == 1
    assert unavailable_rows[0]["progress_scoped"]["observation_state"] == "unavailable"
    assert unavailable_rows[0]["progress_scoped"]["reason"] == "identity_mismatch"

    # Details output surfaces Progress source: log vs sdk; compact omits Progress source.
    task_payload = {
        **running_task.to_dict(),
        "attempts": [running_attempt.to_dict()],
        "dependency_gate": {"blocked": False, "blocking_task_ids": []},
        **pulled_rows[0],
    }
    details_rendered = render(
        CliOutput(
            kind=OutputKind.TASK_SHOW,
            payload=task_payload,
            presentation={"details": True, "color": False},
        ),
        "human",
    )
    assert "Progress source: log" in details_rendered

    sdk_payload = {
        **task_payload,
        "progress_scoped": {
            **pulled_rows[0]["progress_scoped"],
            "source": "sdk",
        },
    }
    sdk_rendered = render(
        CliOutput(
            kind=OutputKind.TASK_SHOW,
            payload=sdk_payload,
            presentation={"details": True, "color": False},
        ),
        "human",
    )
    assert "Progress source: sdk" in sdk_rendered

    compact_rendered = render(
        CliOutput(
            kind=OutputKind.TASK_SHOW,
            payload=task_payload,
            presentation={"details": False, "color": False},
        ),
        "human",
    )
    assert "Progress source:" not in compact_rendered


def test_trailing_coalesced_update_flushes_on_flush_and_managed_close(tmp_path, monkeypatch, clean_push_reporter):
    from qqtools.qexp._progress_protocol import read_advisory_snapshot

    v3_path = tmp_path / "trailing-v3.json"
    monkeypatch.setenv("QEXP_PROGRESS_V3_PATH", str(v3_path))
    monkeypatch.setenv("QEXP_PROGRESS_INTERVAL_SECONDS", "60")

    capture_calls = 0
    orig_capture = progress.capture_metrics

    def tracked_capture(metrics):
        nonlocal capture_calls
        capture_calls += 1
        return orig_capture(metrics)

    monkeypatch.setattr(progress, "capture_metrics", tracked_capture)

    assert progress.update(stage="train", current=1, total=None, metrics={"loss": 1.0}) is True
    assert progress.update(stage="train", current=2, total=None, metrics={"loss": 0.5}) is True
    assert progress.update(stage="train", current=3, total=None, metrics={"loss": 0.11}) is True
    assert capture_calls == 1

    progress.flush(timeout=1)
    assert capture_calls == 2
    snap = read_advisory_snapshot(v3_path)
    assert snap["activity"]["current"] == 3
    assert snap["metrics"] == {"loss": 0.11}

    managed_path = tmp_path / "managed-trailing-v3.json"
    monkeypatch.setenv("QEXP_PROGRESS_V3_PATH", str(managed_path))
    assert (
        progress._offer_managed_progress(
            stage="train",
            current=1,
            total=None,
            unit="batch",
            message_parts=("Batch", 1),
            render_message=lambda parts: f"{parts[0]} {parts[1]}",
            metrics={"loss": 0.9},
        )
        is True
    )
    assert (
        progress._offer_managed_progress(
            stage="train",
            current=5,
            total=None,
            unit="batch",
            message_parts=("Batch", 5),
            render_message=lambda parts: f"{parts[0]} {parts[1]}",
            metrics={"loss": 0.25},
        )
        is True
    )
    assert capture_calls == 3
    reporter = progress._reporter
    assert reporter is not None
    progress._close_managed_progress()
    reporter.close(timeout=1)
    assert capture_calls == 4
    managed_snap = read_advisory_snapshot(managed_path)
    assert managed_snap["activity"]["current"] == 5
    assert managed_snap["activity"]["message"] == "Batch 5"
    assert managed_snap["metrics"] == {"loss": 0.25}


def test_parse_rich_handler_wrapped_non_tty_qpipeline_output():
    rich_log = "\n".join(
        [
            "[15:27:38] INFO     [Train] Batch 1/4 mse: 2.1000 loss: 2.1000 batch_time:      ",
            "                    0.0010 LR: 0.001000                                         ",
            "           INFO     [Train] Batch 2/4 mse: 1.8436 loss: 1.8436 batch_time:      ",
            "                    0.0006 LR: 0.001000                                         ",
            "[15:27:42] INFO     [Train] Batch 3/4 mse: 1.2000 loss: 1.2000 batch_time:      ",
            "                    0.0005 LR: 0.001000                                         ",
        ]
    )
    obs = parse_progress_from_log_text(
        rich_log,
        task_id="task-1",
        attempt_id="attempt-1",
        attempt_number=1,
        machine_name="gpu-1",
        default_timestamp=datetime(2026, 12, 10, 15, 27, 42, tzinfo=timezone.utc),
    )
    assert obs is not None
    assert obs["parser"] == "qpipeline"
    assert obs["progress"]["activity"]["current"] == 3
    assert obs["progress"]["activity"]["total"] == 4
    assert obs["progress"]["metrics"] == {
        "mse": 1.2,
        "loss": 1.2,
        "batch_time": 0.0005,
        "lr": 0.001,
    }
    # Batch 1 at 15:27:38 -> Batch 3 at 15:27:42 => (4-3) / (2/4s) = 2.0s.
    assert obs["eta_seconds"] == pytest.approx(2.0)


def test_coalesced_offer_isolates_mutable_caller_metrics(tmp_path, monkeypatch, clean_push_reporter):
    from qqtools.qexp._progress_protocol import read_advisory_snapshot

    v3_path = tmp_path / "isolated-v3.json"
    monkeypatch.setenv("QEXP_PROGRESS_V3_PATH", str(v3_path))
    monkeypatch.setenv("QEXP_PROGRESS_INTERVAL_SECONDS", "60")

    assert progress.update(stage="train", current=1, total=None, metrics={"loss": 1.0}) is True
    caller_metrics = {"loss": 0.35}
    assert progress.update(stage="train", current=2, total=None, metrics=caller_metrics) is True
    # Mutating/clearing caller dict after update() must not affect flushed snapshot.
    caller_metrics.clear()
    caller_metrics["loss"] = 99.0

    progress.flush(timeout=1)
    snap = read_advisory_snapshot(v3_path)
    assert snap["activity"]["current"] == 2
    assert snap["metrics"] == {"loss": 0.35}


def test_pull_parses_completed_tail_even_after_deadline_elapses(tmp_path, monkeypatch):
    from qqtools.plugins.qexp import progress_pull

    cfg = SimpleNamespace(shared_root=tmp_path / ".qexp", machine_name="gpu-1")
    task = _sample_task()
    attempt = _sample_attempt(task=task)

    ticks = iter([100.0, 100.5])
    monkeypatch.setattr(progress_pull.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(
        progress_pull,
        "read_confined_log_tail",
        lambda *_args, **_kwargs: (
            "[Train] Batch 4/10 loss: 0.25 LR: 0.001\n",
            datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc),
        ),
    )

    pulled = pull_progress_from_attempt_log(cfg, task, attempt, timeout_seconds=0.1)
    assert pulled is not None
    assert pulled["source"] == "log"
    assert pulled["progress"]["activity"]["current"] == 4
    assert pulled["progress"]["activity"]["total"] == 10


def _stub_enrichment_env(monkeypatch, tmp_path, task_map, attempt_map):
    from qqtools.plugins.qexp import task_list_observation

    cfg = SimpleNamespace(shared_root=tmp_path / ".qexp", machine_name="gpu-1")
    (cfg.shared_root / "project").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(task_list_observation, "load_task", lambda _cfg, task_id: task_map[task_id])
    monkeypatch.setattr(task_list_observation, "_read_attempt", lambda _cfg, task: (attempt_map[task.task_id], None))
    monkeypatch.setattr(
        task_list_observation,
        "observe_reporting_policies",
        lambda _cfg, tasks: {t.task_id: {"state": "disabled", "reason": None} for t in tasks},
    )
    monkeypatch.setattr(task_list_observation, "_running_registration_generation", lambda _cfg, _m: "gen-1")
    return cfg


def test_enrich_rows_pulls_multiple_tasks_concurrently(tmp_path, monkeypatch):
    from qqtools.plugins.qexp import task_list_observation

    tasks = [_sample_task(task_id=f"task-{i}", attempt_id=f"attempt-{i}") for i in range(6)]
    attempts = {t.task_id: _sample_attempt(task=t, attempt_id=f"attempt-{i}") for i, t in enumerate(tasks)}
    task_map = {t.task_id: t for t in tasks}
    cfg = _stub_enrichment_env(monkeypatch, tmp_path, task_map, attempts)

    barrier = threading.Barrier(6, timeout=2.0)

    def concurrent_pull(_cfg, task, attempt, **_kwargs):
        # All 6 workers must enter simultaneously; serial execution would raise BrokenBarrierError.
        barrier.wait()
        return parse_progress_from_log_text(
            f"[Train] Batch {int(task.task_id.split('-')[1]) + 1}/10 loss: 0.2\n",
            task_id=task.task_id,
            attempt_id=attempt.attempt_id,
            attempt_number=attempt.attempt_number,
            machine_name=attempt.machine_name,
        )

    monkeypatch.setattr(task_list_observation, "pull_progress_from_attempt_log", concurrent_pull)

    rows = enrich_task_rows(
        cfg,
        tasks,
        [{"task_id": t.task_id} for t in tasks],
        ["overall-progress", "activity", "summary"],
    )
    assert len(rows) == 6
    for i, row in enumerate(rows):
        assert row["selected_progress_protocol_version"] == 3
        assert row["progress_scoped"]["status"] == "available"
        assert row["progress_scoped"]["progress"]["activity"]["current"] == i + 1
        assert row["selected_progress"]["status"] == "available"


def test_enrich_rows_isolates_hung_pull_and_dedupes_inflight_across_watch_ticks(tmp_path, monkeypatch):
    from qqtools.plugins.qexp import task_list_observation

    tasks = [_sample_task(task_id=f"task-{i}", attempt_id=f"attempt-{i}") for i in range(6)]
    attempts = {t.task_id: _sample_attempt(task=t, attempt_id=f"attempt-{i}") for i, t in enumerate(tasks)}
    task_map = {t.task_id: t for t in tasks}
    cfg = _stub_enrichment_env(monkeypatch, tmp_path, task_map, attempts)

    monkeypatch.setattr(task_list_observation, "DEFAULT_PULL_BATCH_TIMEOUT_SECONDS", 0.15)
    monkeypatch.setattr(task_list_observation, "DEFAULT_PULL_TIMEOUT_SECONDS", 0.15)

    hung_entered = threading.Event()
    release_hung = threading.Event()
    hung_finished = threading.Event()
    hung_calls = 0
    calls_lock = threading.Lock()

    def pull_with_one_hung(_cfg, task, attempt, **_kwargs):
        nonlocal hung_calls
        if task.task_id == "task-0":
            with calls_lock:
                hung_calls += 1
                call_no = hung_calls
            if call_no == 1:
                hung_entered.set()
                try:
                    release_hung.wait(timeout=5.0)
                finally:
                    hung_finished.set()
                return None
        return parse_progress_from_log_text(
            "[Train] Batch 7/10 loss: 0.1\n",
            task_id=task.task_id,
            attempt_id=attempt.attempt_id,
            attempt_number=attempt.attempt_number,
            machine_name=attempt.machine_name,
        )

    monkeypatch.setattr(task_list_observation, "pull_progress_from_attempt_log", pull_with_one_hung)

    try:
        started = time.monotonic()
        rows = enrich_task_rows(
            cfg,
            tasks,
            [{"task_id": t.task_id} for t in tasks],
            ["overall-progress", "activity", "summary"],
        )
        elapsed = time.monotonic() - started
        assert hung_entered.wait(timeout=1.0)
        assert elapsed < 1.0
        # Hung task degrades cleanly while all 5 sibling tasks still populate progress.
        assert rows[0]["progress_scoped"]["observation_state"] == "no_report"
        assert rows[0]["progress_scoped"]["reason"] == "no_snapshot"
        for row in rows[1:]:
            assert row["progress_scoped"]["status"] == "available"
            assert row["progress_scoped"]["progress"]["activity"]["current"] == 7
            assert row["selected_progress"]["status"] == "available"

        # Second watch poll while task-0 is still hung must NOT spawn another pull for task-0.
        rows_second = enrich_task_rows(
            cfg,
            tasks,
            [{"task_id": t.task_id} for t in tasks],
            ["overall-progress", "activity"],
        )
        assert hung_calls == 1
        assert rows_second[0]["progress_scoped"]["observation_state"] == "no_report"
        assert all(row["progress_scoped"]["status"] == "available" for row in rows_second[1:])
    finally:
        release_hung.set()

    # Once the hung worker unwinds and clears the in-flight set, task-0 can be pulled again.
    assert hung_finished.wait(timeout=2.0)
    deadline = time.monotonic() + 2.0
    while (str(cfg.shared_root), "task-0", "attempt-0") in task_list_observation._INFLIGHT_LOG_PULLS:
        assert time.monotonic() < deadline
        time.sleep(0.005)

    rows_recovered = enrich_task_rows(
        cfg,
        [tasks[0]],
        [{"task_id": "task-0"}],
        ["overall-progress", "activity"],
    )
    assert hung_calls == 2
    assert rows_recovered[0]["progress_scoped"]["status"] == "available"


def test_enrich_rows_isolates_worker_exception_and_caps_concurrency(tmp_path, monkeypatch):
    from qqtools.plugins.qexp import task_list_observation

    tasks = [_sample_task(task_id=f"task-{i}", attempt_id=f"attempt-{i}") for i in range(10)]
    attempts = {t.task_id: _sample_attempt(task=t, attempt_id=f"attempt-{i}") for i, t in enumerate(tasks)}
    task_map = {t.task_id: t for t in tasks}
    cfg = _stub_enrichment_env(monkeypatch, tmp_path, task_map, attempts)
    monkeypatch.setattr(task_list_observation, "MAX_CONCURRENT_LOG_PULLS", 3)

    lock = threading.Lock()
    active = 0
    peak = 0

    def bounded_pull(_cfg, task, attempt, **_kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.02)
            if task.task_id == "task-2":
                raise RuntimeError("simulated pull crash")
            return parse_progress_from_log_text(
                "[Train] Batch 5/10 loss: 0.3\n",
                task_id=task.task_id,
                attempt_id=attempt.attempt_id,
                attempt_number=attempt.attempt_number,
                machine_name=attempt.machine_name,
            )
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(task_list_observation, "pull_progress_from_attempt_log", bounded_pull)

    rows = enrich_task_rows(
        cfg,
        tasks,
        [{"task_id": t.task_id} for t in tasks],
        ["overall-progress", "activity"],
    )
    assert 2 <= peak <= 3
    assert rows[2]["progress_scoped"]["observation_state"] == "no_report"
    for i, row in enumerate(rows):
        if i != 2:
            assert row["progress_scoped"]["status"] == "available"


def test_enrich_rows_preserves_revision_fence_and_skips_threads_without_candidates(tmp_path, monkeypatch):
    from qqtools.plugins.qexp import task_list_observation

    # 1) Queued task spawns zero pull threads.
    queued_task = _sample_task(task_id="task-q", projection="queued", attempt_id=None, attempt_number=0)
    cfg = _stub_enrichment_env(monkeypatch, tmp_path, {"task-q": queued_task}, {"task-q": None})

    def fail_if_thread_spawned(*_args, **_kwargs):
        raise AssertionError("No log-pull thread should spawn when there are no pull candidates")

    monkeypatch.setattr(task_list_observation.threading, "Thread", fail_if_thread_spawned)
    queued_rows = enrich_task_rows(
        cfg,
        [queued_task],
        [{"task_id": "task-q"}],
        ["overall-progress", "activity"],
    )
    assert queued_rows[0]["progress_scoped"]["observation_state"] == "pending"

    # 2) Task revision changing during async log pull still triggers changed_during_read fence.
    monkeypatch.undo()
    running_task = _sample_task(task_id="task-r", projection="running", attempt_id="attempt-r")
    running_attempt = _sample_attempt(task=running_task, phase="running", attempt_id="attempt-r")
    mutated_task = _sample_task(task_id="task-r", projection="succeeded", attempt_id="attempt-r")
    cfg2 = _stub_enrichment_env(monkeypatch, tmp_path, {"task-r": mutated_task}, {"task-r": running_attempt})
    monkeypatch.setattr(
        task_list_observation,
        "pull_progress_from_attempt_log",
        lambda _cfg, task, attempt, **_kwargs: parse_progress_from_log_text(
            "[Train] Batch 9/10 loss: 0.05\n",
            task_id=task.task_id,
            attempt_id=attempt.attempt_id,
            attempt_number=attempt.attempt_number,
            machine_name=attempt.machine_name,
        ),
    )
    fenced_rows = enrich_task_rows(
        cfg2,
        [running_task],
        [{"task_id": "task-r"}],
        ["overall-progress", "activity", "summary"],
    )
    assert fenced_rows[0]["progress_scoped"]["observation_state"] == "unavailable"
    assert fenced_rows[0]["progress_scoped"]["reason"] == "changed_during_read"


def test_overlapping_enrich_calls_dedupe_before_worker_starts_and_release_unstarted(tmp_path, monkeypatch):
    from qqtools.plugins.qexp import task_list_observation

    # 1) Overlapping calls racing before worker execution must reserve atomically and start only 1 pull.
    task = _sample_task(task_id="task-overlap", attempt_id="attempt-overlap")
    attempt = _sample_attempt(task=task, attempt_id="attempt-overlap")
    cfg = _stub_enrichment_env(monkeypatch, tmp_path, {"task-overlap": task}, {"task-overlap": attempt})

    start_barrier = threading.Barrier(2, timeout=2.0)
    release_pull = threading.Event()
    pull_calls = 0
    calls_lock = threading.Lock()

    def slow_pull(_cfg, t, a, **_kwargs):
        nonlocal pull_calls
        with calls_lock:
            pull_calls += 1
        release_pull.wait(timeout=2.0)
        return parse_progress_from_log_text(
            "[Train] Batch 4/10 loss: 0.2\n",
            task_id=t.task_id,
            attempt_id=a.attempt_id,
            attempt_number=a.attempt_number,
            machine_name=a.machine_name,
        )

    monkeypatch.setattr(task_list_observation, "pull_progress_from_attempt_log", slow_pull)
    monkeypatch.setattr(task_list_observation, "DEFAULT_PULL_TIMEOUT_SECONDS", 0.2)

    results: list[list[dict]] = [[], []]

    def runner(slot: int) -> None:
        start_barrier.wait()
        results[slot] = enrich_task_rows(cfg, [task], [{"task_id": task.task_id}], ["overall-progress", "activity"])

    t1 = threading.Thread(target=runner, args=(0,))
    t2 = threading.Thread(target=runner, args=(1,))
    t1.start()
    t2.start()
    time.sleep(0.05)
    release_pull.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    assert pull_calls == 1
    assert (str(cfg.shared_root), "task-overlap", "attempt-overlap") not in task_list_observation._INFLIGHT_LOG_PULLS

    # 2) Unstarted queued candidates are released from _INFLIGHT_LOG_PULLS when batch deadline expires.
    tasks = [_sample_task(task_id=f"task-u{i}", attempt_id=f"attempt-u{i}") for i in range(4)]
    attempts = {t.task_id: _sample_attempt(task=t, attempt_id=f"attempt-u{i}") for i, t in enumerate(tasks)}
    cfg2 = _stub_enrichment_env(monkeypatch, tmp_path, {t.task_id: t for t in tasks}, attempts)
    monkeypatch.setattr(task_list_observation, "MAX_CONCURRENT_LOG_PULLS", 1)
    monkeypatch.setattr(task_list_observation, "DEFAULT_PULL_BATCH_TIMEOUT_SECONDS", 0.08)

    release_first = threading.Event()

    def block_first(_cfg, t, a, **_kwargs):
        if t.task_id == "task-u0":
            release_first.wait(timeout=2.0)
        return None

    monkeypatch.setattr(task_list_observation, "pull_progress_from_attempt_log", block_first)
    try:
        enrich_task_rows(cfg2, tasks, [{"task_id": t.task_id} for t in tasks], ["overall-progress", "activity"])
        # Unstarted items task-u1..u3 must already be cleared while task-u0 is still in-flight.
        for i in range(1, 4):
            assert (
                str(cfg2.shared_root),
                f"task-u{i}",
                f"attempt-u{i}",
            ) not in task_list_observation._INFLIGHT_LOG_PULLS
    finally:
        release_first.set()

    deadline = time.monotonic() + 2.0
    while (str(cfg2.shared_root), "task-u0", "attempt-u0") in task_list_observation._INFLIGHT_LOG_PULLS:
        assert time.monotonic() < deadline
        time.sleep(0.005)
