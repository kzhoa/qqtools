"""Unit tests for Stage 2D: why traceback/tail, Feishu UX, progress coercion, .4g, ETA, tqdm."""

from __future__ import annotations

import json
import sys
import types
import warnings
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.commands import watch as watch_commands
from qqtools.plugins.qexp.notification_policy import load_policy, replace_policy
from qqtools.plugins.qexp.notifications import NotificationHook, notification_runtime
from qqtools.plugins.qexp.notifications.feishu import FeishuNotifier, feishu_delivery_context
from qqtools.plugins.qexp.progress_format import (
    ProgressEtaTracker,
    compute_progress_eta_seconds,
    format_progress_compact,
    format_progress_eta,
)
from qqtools.plugins.qexp.runtime.attempt_logs import extract_traceback_or_tail
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.terminal_commit import TaskLifecycleEvent
from qqtools.qexp import _progress_protocol_v2
from qqtools.qexp import progress as progress_sdk
from qqtools.qexp._progress_protocol_v2 import capture_metrics
from qqtools.qexp._progress_protocol_v3 import fit_payload_v3


def test_extract_traceback_or_tail_picks_last_traceback_and_falls_back_cleanly() -> None:
    lines = [
        "step 1 ok",
        "Traceback (most recent call last):",
        '  File "old.py", line 1, in <module>',
        "ValueError: old error",
        "recovered",
        "Traceback (most recent call last):",
        '  File "train.py", line 10, in main',
        "    run_step()",
        '  File "train.py", line 25, in run_step',
        "    raise RuntimeError('boom')",
        "RuntimeError: boom",
        "postmortem cleanup complete",
    ]
    extracted, is_tb = extract_traceback_or_tail(lines, 4)
    assert is_tb is True
    assert extracted[0] == "Traceback (most recent call last):"
    assert extracted[-1] == "RuntimeError: boom"
    assert len(extracted) == 4
    assert any("..." in line for line in extracted)

    plain, plain_tb = extract_traceback_or_tail(["a", "b", "c"], 2)
    assert plain_tb is False
    assert plain == ["b", "c"]


def test_why_human_output_labels_traceback_vs_plain_tail() -> None:
    tb_payload = {
        "schema_version": 1,
        "project_root": "/tmp/proj",
        "shared_root": "/tmp/proj/.qexp",
        "project_id": "proj-1",
        "task": {
            "task": {
                "task_id": "t1",
                "name": "train",
                "spec": {"command": ["python", "train.py"], "requested_gpus": 1, "lane": "gpu"},
                "state": {"projection": "failed", "reason": "nonzero_exit"},
                "placement": {"mode": "machines", "machines": ["gpu-1"]},
                "attempt_control": {"current_attempt_id": "a1", "current_attempt_number": 1},
            },
            "attempts": [{"attempt": {"attempt_id": "a1", "attempt_number": 1, "exit_code": 1}}],
        },
        "log_tail": ["Traceback (most recent call last):", "RuntimeError: boom"],
        "log_tail_kind": "traceback",
        "next_actions": ["qexp logs t1 --tail 200"],
    }
    rendered_tb = render(CliOutput(OutputKind.TASK_WHY, tb_payload), "human")
    assert "Last Traceback (2 lines):" in rendered_tb
    assert "RuntimeError: boom" in rendered_tb

    plain_payload = dict(tb_payload, log_tail=["line1", "line2"], log_tail_kind="tail")
    rendered_plain = render(CliOutput(OutputKind.TASK_WHY, plain_payload), "human")
    assert "Last 2 lines of log:" in rendered_plain


def test_feishu_renders_group_human_duration_and_sanitized_failure_log() -> None:
    seen: dict[str, object] = {}

    class Response:
        status = 200

        def read(self) -> bytes:
            return b'{"code": 0}'

    def urlopen(request, timeout):
        del timeout
        seen["payload"] = json.loads(request.data)
        return Response()

    event = TaskLifecycleEvent(
        event_type="task_terminal",
        task_id="task-1",
        attempt_id="attempt-1",
        attempt_number=1,
        previous_task_phase="running",
        phase="failed",
        reason="nonzero_exit",
        exit_code=1,
        execution_machine_name="gpu-a",
        dispatching_machine_name="gpu-b",
        finished_at="2026-12-10T10:01:05Z",
        task_revision=2,
        execution_started_at="2026-12-10T10:00:00Z",
        duration_ms=65000,
    )
    assert not hasattr(event, "group_name")

    with feishu_delivery_context(group_name="sweep-alpha", failure_tail="Traceback:\n```\nValueError: bad\n```"):
        FeishuNotifier(urlopen=urlopen).send(
            event,
            webhook="https://example.invalid/hook",
            secret=None,
            timeout_seconds=5,
        )

    markdown = seen["payload"]["card"]["elements"][0]["content"]
    assert "- **Group**: `sweep-alpha`" in markdown
    assert "- **Execution Duration**: `1m 05s`" in markdown
    assert "- **Failure Log**:" in markdown
    assert "` ` `" in markdown
    assert "ValueError: bad" in markdown


def test_notification_hook_filters_events_derives_group_and_reads_failure_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    runtime = MachineRuntime(tmp_path / "machine-rt")
    initialize_machine(runtime, "gpu-1")
    register_projects(runtime, [cfg.shared_root])
    replace_policy(
        runtime.root,
        "global",
        0,
        {
            "enabled": True,
            "destination": {
                "provider": "feishu",
                "source": "env",
                "webhook_env": "QEXP_TEST_HOOK",
                "signing": "unsigned",
            },
            "events": "failed",
            "include_failure_tail": True,
        },
    )

    task = submit(cfg, ["false"], name="failing-job", group="exp-group")
    loaded = load_task(cfg, task.task_id)
    loaded.state["projection"] = "failed"
    save_task(cfg, loaded)

    log_dir = shared_paths(cfg.shared_root)["logs"] / task.task_id
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "attempt-1.log").write_text(
        "\x1b[31mTraceback (most recent call last):\n  File 'run.py', line 3\nRuntimeError: oom\x1b[0m\n",
        encoding="utf-8",
    )

    captured_cards: list[str] = []

    class FakeResponse:
        status = 200

        def read(self) -> bytes:
            return b'{"code": 0}'

    def fake_urlopen(request, timeout):
        del timeout
        payload = json.loads(request.data)
        captured_cards.append(payload["card"]["elements"][0]["content"])
        return FakeResponse()

    project_id = runtime.resolve_project_binding(cfg.shared_root).project_id
    diagnostics: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "qqtools.plugins.qexp.notifications._safe_diagnostic",
        lambda _cfg, event_type, _event, _key, reason, _outcome, **_kwargs: diagnostics.append((event_type, reason)),
    )
    monkeypatch.setenv("QEXP_TEST_HOOK", "https://open.feishu.cn/open-apis/bot/v2/hook/abc")
    hook = NotificationHook(registry={"feishu": FeishuNotifier(urlopen=fake_urlopen)})

    with notification_runtime(runtime.root, project_id=project_id):
        # Non-failed event is suppressed cleanly when events="failed".
        hook.handle(
            cfg,
            TaskLifecycleEvent(
                event_type="task_terminal",
                task_id=task.task_id,
                attempt_id="attempt-0",
                attempt_number=1,
                previous_task_phase="running",
                phase="succeeded",
                reason="completed",
                exit_code=0,
                execution_machine_name="gpu-1",
                dispatching_machine_name="gpu-1",
                finished_at="2026-12-10T10:00:00Z",
                task_revision=2,
            ),
        )
        assert captured_cards == []
        assert ("notification_skipped", "filtered_by_event_policy") in diagnostics

        # Failed event delivers with derived group_name + sanitized traceback tail.
        hook.handle(
            cfg,
            TaskLifecycleEvent(
                event_type="task_terminal",
                task_id=task.task_id,
                attempt_id="attempt-1",
                attempt_number=1,
                previous_task_phase="running",
                phase="failed",
                reason="nonzero_exit",
                exit_code=1,
                execution_machine_name="gpu-1",
                dispatching_machine_name="gpu-1",
                finished_at="2026-12-10T10:01:00Z",
                task_revision=2,
                duration_ms=2500,
            ),
        )
    assert len(captured_cards) == 1, f"diagnostics={diagnostics}"
    assert "- **Group**: `exp-group`" in captured_cards[0]
    assert "- **Execution Duration**: `2s`" in captured_cards[0]
    assert "- **Failure Log**:" in captured_cards[0]
    assert "RuntimeError: oom" in captured_cards[0]
    assert "\x1b[" not in captured_cards[0]
    assert load_policy(runtime.root, "global")["override"]["events"] == "failed"


def test_scalar_coercion_numpy_torch_and_cuda_one_time_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeNpBool:
        pass

    class FakeNpInt:
        def __init__(self, value: int) -> None:
            self.value = value

        def __int__(self) -> int:
            return self.value

    class FakeNpFloat:
        def __init__(self, value: float) -> None:
            self.value = value

        def __float__(self) -> float:
            return self.value

    class FakeNpArray:
        def __init__(self, value, kind: str, ndim: int = 0) -> None:
            self._value = value
            self.ndim = ndim
            self.dtype = types.SimpleNamespace(kind=kind)

        def item(self):
            return self._value

    fake_numpy = types.SimpleNamespace(
        bool_=FakeNpBool,
        integer=FakeNpInt,
        floating=FakeNpFloat,
        ndarray=FakeNpArray,
    )

    class FakeTensor:
        def __init__(self, value, *, device_type: str = "cpu", dtype: str = "float32", ndim: int = 0) -> None:
            self._value = value
            self.device = types.SimpleNamespace(type=device_type)
            self.dtype = dtype
            self.ndim = ndim
            self.item_calls = 0

        def is_complex(self) -> bool:
            return self.dtype == "complex64"

        def is_floating_point(self) -> bool:
            return self.dtype in {"float32", "float64"}

        def item(self):
            self.item_calls += 1
            return self._value

    fake_torch = types.SimpleNamespace(
        Tensor=FakeTensor,
        bool="bool",
        int64="int64",
        float32="float32",
    )

    monkeypatch.setitem(sys.modules, "numpy", fake_numpy)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(_progress_protocol_v2, "_warned_non_cpu_tensor", False)

    cuda_tensor = FakeTensor(9.9, device_type="cuda", dtype="float32")
    cuda_tensor_2 = FakeTensor(8.8, device_type="cuda", dtype="float32")
    cpu_tensor = FakeTensor(0.25, device_type="cpu", dtype="float32")
    cpu_int_tensor = FakeTensor(42, device_type="cpu", dtype="int64")

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        captured, completeness = capture_metrics(
            {
                "np_i": FakeNpInt(7),
                "np_f": FakeNpFloat(1.5),
                "np_0d": FakeNpArray(2.25, "f", ndim=0),
                "np_1d": FakeNpArray(2.25, "f", ndim=1),
                "np_bool": FakeNpBool(),
                "cpu_t": cpu_tensor,
                "cpu_it": cpu_int_tensor,
                "cuda_1": cuda_tensor,
                "cuda_2": cuda_tensor_2,
            }
        )

    assert captured == {"np_i": 7, "np_f": 1.5, "np_0d": 2.25, "cpu_t": 0.25, "cpu_it": 42}
    assert cuda_tensor.item_calls == 0
    assert cuda_tensor_2.item_calls == 0
    assert completeness["complete"] is False
    assert completeness["omitted_metrics"] == 4
    assert len(recorded) == 1
    assert ".item()" in str(recorded[0].message)

    # Shared by v3 payload builder as well.
    payload_v3 = fit_payload_v3(
        update_id="u1",
        stage="train",
        current=1,
        total=10,
        unit="step",
        message=None,
        metrics=captured,
        completeness=completeness,
        overall=None,
    )
    assert payload_v3 is not None
    assert payload_v3["metrics"] == captured


def test_detail_zero_skips_metric_coercion_and_cuda_warning(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    snap_path = tmp_path / "progress_v3.json"
    monkeypatch.setenv("QEXP_PROGRESS_V3_PATH", str(snap_path))
    monkeypatch.setenv("QEXP_PROGRESS_DETAIL", "0")
    monkeypatch.setenv("QEXP_TASK_ID", "task-1")
    monkeypatch.setenv("QEXP_ATTEMPT_ID", "attempt-1")
    monkeypatch.setenv("QEXP_ATTEMPT_NUMBER", "1")
    monkeypatch.setenv("QEXP_EXECUTION_MACHINE_NAME", "gpu-1")
    monkeypatch.setattr(progress_sdk, "_reporter", None)

    called = False

    def fail_if_called(_metrics):
        nonlocal called
        called = True
        return {}, {"complete": True, "omitted_metrics": 0, "reasons": []}

    monkeypatch.setattr(progress_sdk, "capture_metrics", fail_if_called)
    assert progress_sdk.update(stage="train", current=1, total=5, metrics={"bad": object()}) is True
    progress_sdk.flush()
    assert called is False


def test_human_4g_formatting_vs_raw_json_floats() -> None:
    obs = {
        "status": "available",
        "observation_state": "available",
        "reported_at": "2026-12-10T10:00:10Z",
        "advanced_at": "2026-12-10T10:00:10Z",
        "progress": {
            "stage": "train",
            "current": 2,
            "total": 10,
            "unit": "step",
            "metrics": {"loss": 0.123456789, "lr": 1.23456e-5, "step_int": 100},
            "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
        },
    }
    compact = dict(
        format_progress_compact(obs, progress_version=2, now=datetime(2026, 12, 10, 10, 0, 15, tzinfo=timezone.utc))
    )
    assert "loss=0.1235" in compact["Metrics"]
    assert "lr=1.235e-05" in compact["Metrics"]
    assert "step_int=100" in compact["Metrics"]

    view = {
        "task": {
            "task_id": "t1",
            "name": "train",
            "group_name": None,
            "depends_on_task_ids": [],
            "spec": {"kind": "gpu", "gpus": 1, "requested_gpus": 1, "command": ["python", "train.py"]},
            "placement": {"mode": "machines", "machines": ["gpu-1"]},
            "scheduling": {"queue_rank": 1, "paused": False, "paused_at": None, "gather": None},
            "state": {"projection": "running", "reason": None},
            "control": {"cancellation_operation_id": None},
            "attempt_control": {},
        },
        "dependency_gate": {"satisfied": True, "blocking_task_ids": []},
        "attempts": [],
        "selected_attempt": {"attempt_id": "a1", "attempt_number": 1, "phase": "running", "machine_name": "gpu-1"},
        "selected_progress_version": 2,
        "progress": obs,
        "progress_extended": obs,
    }
    human = render(CliOutput(OutputKind.TASK_SHOW, view, {"details": True}), "human")
    raw_json = json.loads(render(CliOutput(OutputKind.TASK_SHOW, view, {"details": True}), "json"))
    assert "Metric loss: 0.1235" in human
    assert raw_json["progress_extended"]["progress"]["metrics"]["loss"] == 0.123456789


def test_observer_eta_uses_first_progress_sample_not_started_at_and_watch_renders_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def make_obs(current: int, total: int, ts: str, stage: str = "train") -> dict:
        return {
            "status": "available",
            "observation_state": "available",
            "reported_at": ts,
            "advanced_at": ts,
            "progress": {
                "activity": {"stage": stage, "current": current, "total": total, "unit": "step"},
            },
        }

    t0 = datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc)
    obs_1 = make_obs(10, 100, t0.isoformat().replace("+00:00", "Z"))
    obs_2 = make_obs(30, 100, (t0 + timedelta(seconds=10)).isoformat().replace("+00:00", "Z"))
    # Even if started_at were hours earlier, baseline is strictly first progress sample (t0, 10).
    assert compute_progress_eta_seconds(
        obs_2, baseline_ts=t0, baseline_current=10, progress_version=3
    ) == pytest.approx(35.0)
    assert format_progress_eta(35.0) == "35s"
    assert format_progress_eta(65.0) == "1m 05s"

    tracker = ProgressEtaTracker()
    assert tracker.update(obs_1, progress_version=3, attempt_id="a1") is None
    assert tracker.update(obs_2, progress_version=3, attempt_id="a1") == pytest.approx(35.0)
    # Stage change resets baseline cleanly.
    obs_eval = make_obs(1, 10, (t0 + timedelta(seconds=20)).isoformat().replace("+00:00", "Z"), stage="eval")
    assert tracker.update(obs_eval, progress_version=3, attempt_id="a1") is None

    frames = [
        {
            "task_id": "t1",
            "name": "job",
            "phase": "running",
            "reason": None,
            "terminal": False,
            "revision": 1,
            "observation_state": "available",
            "observation_reason": None,
            "selected_attempt": {
                "attempt_id": "a1",
                "attempt_number": 1,
                "phase": "running",
                "machine_name": "gpu-1",
                "log_path": None,
            },
            "selected_progress_protocol_version": 3,
            "progress": obs_1,
            "progress_scoped": {**obs_1, "attempt_id": "a1", "attempt_number": 1, "protocol_version": 3},
        },
        {
            "task_id": "t1",
            "name": "job",
            "phase": "succeeded",
            "reason": "completed",
            "terminal": True,
            "revision": 2,
            "observation_state": "available",
            "observation_reason": None,
            "selected_attempt": {
                "attempt_id": "a1",
                "attempt_number": 1,
                "phase": "succeeded",
                "machine_name": "gpu-1",
                "log_path": None,
            },
            "selected_progress_protocol_version": 3,
            "progress": obs_2,
            "progress_scoped": {**obs_2, "attempt_id": "a1", "attempt_number": 1, "protocol_version": 3},
        },
    ]
    idx = 0

    def fake_inspect(_cfg, _task_id):
        nonlocal idx
        item = frames[min(idx, len(frames) - 1)]
        idx += 1
        return item

    monkeypatch.setattr(watch_commands.observer, "inspect_current_task", fake_inspect)
    stdout = StringIO()
    stderr = StringIO()
    assert (
        watch_commands.watch_task(
            object(), "t1", interval_seconds=0, stdout=stdout, stderr=stderr, sleep=lambda _s: None
        )
        == 0
    )
    assert "ETA: 35s" in stdout.getvalue()


def test_progress_tqdm_iterable_context_manager_and_outside_noop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Safe no-op outside qexp runtime env.
    monkeypatch.delenv("QEXP_PROGRESS_V3_PATH", raising=False)
    monkeypatch.setattr(progress_sdk, "_reporter", None)
    collected = list(progress_sdk.tqdm([1, 2, 3], desc="noop"))
    assert collected == [1, 2, 3]

    # Active qexp reporting path.
    snap_path = tmp_path / "progress_v3.json"
    monkeypatch.setenv("QEXP_PROGRESS_V3_PATH", str(snap_path))
    monkeypatch.setenv("QEXP_PROGRESS_DETAIL", "1")
    monkeypatch.setenv("QEXP_PROGRESS_INTERVAL_SECONDS", "1")
    monkeypatch.setenv("QEXP_TASK_ID", "task-1")
    monkeypatch.setenv("QEXP_ATTEMPT_ID", "attempt-1")
    monkeypatch.setenv("QEXP_ATTEMPT_NUMBER", "1")
    monkeypatch.setenv("QEXP_EXECUTION_MACHINE_NAME", "gpu-1")
    monkeypatch.setattr(progress_sdk, "_reporter", None)

    seen_updates: list[dict] = []
    orig_update = progress_sdk.update

    def spy_update(**kwargs):
        seen_updates.append(kwargs)
        return orig_update(**kwargs)

    monkeypatch.setattr(progress_sdk, "update", spy_update)

    with progress_sdk.tqdm([10, 20], desc="epoch 1", unit="batch") as bar:
        for _ in bar:
            bar.set_postfix(loss=0.125, refresh=False)

    assert len(seen_updates) >= 2
    assert seen_updates[-1]["current"] == 2
    assert seen_updates[-1]["total"] == 2
    assert seen_updates[-1]["unit"] == "batch"
    assert seen_updates[-1]["message"] == "epoch 1"
    assert seen_updates[-1]["metrics"] == {"loss": 0.125}
    assert snap_path.exists()


def test_read_sanitized_failure_tail_rejects_symlink_and_fifo(tmp_path: Path) -> None:
    import os
    from types import SimpleNamespace

    from qqtools.plugins.qexp.notifications import _read_sanitized_failure_tail
    from qqtools.plugins.qexp.runtime.paths import shared_paths

    cfg = SimpleNamespace(shared_root=tmp_path / ".qexp")
    logs_dir = shared_paths(cfg.shared_root)["logs"] / "task-1"
    logs_dir.mkdir(parents=True)

    outside = tmp_path / "outside.log"
    outside.write_text("RuntimeError: leaked\n", encoding="utf-8")
    symlink_log = logs_dir / "attempt-sym.log"
    os.symlink(outside, symlink_log)
    assert _read_sanitized_failure_tail(cfg, "task-1", "attempt-sym") is None

    fifo_log = logs_dir / "attempt-fifo.log"
    os.mkfifo(fifo_log)
    assert _read_sanitized_failure_tail(cfg, "task-1", "attempt-fifo") is None

    regular_log = logs_dir / "attempt-ok.log"
    regular_log.write_text("line 1\nRuntimeError: boom\n", encoding="utf-8")
    assert _read_sanitized_failure_tail(cfg, "task-1", "attempt-ok") == "line 1\nRuntimeError: boom"
