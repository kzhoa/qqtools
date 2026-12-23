"""Unit tests for ``qexp_v2.app.formatting`` and ``qexp_v2.app.progress``."""

from __future__ import annotations

import ast
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.app import formatting
from qqtools.plugins.qexp.app.progress import (
    ProgressEtaTracker,
    SharedProgressProjectionLockRank,
    build_progress_policy,
    canonical_interval_seconds,
    format_progress_compact,
    format_progress_details,
    format_progress_eta,
    format_scoped_counter,
    normalize_live_progress_option,
    parse_progress_from_log_text,
    reset_progress_policy,
    resolve_progress_policy,
    set_progress_policy,
    show_progress_policy,
    validate_interval_seconds,
    validate_live_progress_request,
    validate_payload_v3,
)
from qqtools.plugins.qexp.kernel import ValidationError
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.storage import DurableStore, StrictJsonCodec

_NOW = datetime(2026, 12, 22, 8, 0, 0, tzinfo=timezone.utc)


def _valid_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "protocol_version": 3,
        "update_id": "upd-1",
        "activity": {"stage": "train", "current": 5, "total": 10, "unit": "batch", "message": "Epoch 1/2"},
        "overall": {"current": 15, "total": 100, "unit": "step", "label": "Run"},
        "metrics": {"loss": 0.42, "step": 15},
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }
    payload.update(overrides)
    return payload


def _available_obs(
    *,
    stage: str = "train",
    current: int = 999,
    total: int = 1000,
    reported_at: str = "2026-12-22T07:59:30Z",
    advanced_at: str = "2026-12-22T07:59:30Z",
    metrics: dict[str, Any] | None = None,
    completeness: dict[str, Any] | None = None,
    overall: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": "available",
        "observation_state": "available",
        "reason": None,
        "source": "push",
        "protocol_version": 3,
        "reported_at": reported_at,
        "advanced_at": advanced_at,
        "progress": {
            "protocol_version": 3,
            "update_id": "u1",
            "activity": {"stage": stage, "current": current, "total": total, "unit": "batch", "message": "ok"},
            "overall": overall,
            "metrics": {"loss": 0.12345} if metrics is None else metrics,
            "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []}
            if completeness is None
            else completeness,
        },
    }


def test_formatting_duration_and_display_text() -> None:
    assert formatting.format_duration(None) == "\u2014"
    assert formatting.format_duration(True) == "\u2014"
    assert formatting.format_duration(-1) == "\u2014"
    assert formatting.format_duration(math.nan) == "\u2014"
    assert formatting.format_duration(math.inf) == "\u2014"
    assert formatting.format_duration(0, empty="-") == "0s"
    assert formatting.format_duration(12.9) == "12s"
    assert formatting.format_duration(250) == "4m 10s"
    assert formatting.format_duration(8100) == "2h 15m"
    assert formatting.format_duration(90000) == "1d 01h"

    raw = "a\\b\nc\rd\te\x00\x1b\x7f\x9f\u2028\u2029\u200b\U000e0001"
    assert (
        formatting.encode_display_text(raw) == "a\\\\b\\nc\\rd\\te\\x00\\x1b\\x7f\\x9f\\u2028\\u2029\\u200b\\U000e0001"
    )
    with pytest.raises(TypeError):
        formatting.encode_display_text(123)  # type: ignore[arg-type]


def test_wire_v3_validation_accepts_valid_and_rejects_bad_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.app.progress import reader as progress_reader

    ok = validate_payload_v3(_valid_payload())
    assert ok["protocol_version"] == 3
    assert ok["overall"]["label"] == "Run"
    assert SharedProgressProjectionLockRank.PROGRESS_PROJECTION == 75
    with_seq = validate_payload_v3(_valid_payload(local_seq=42))
    assert with_seq["local_seq"] == 42
    for bad_seq in (True, -1, 1_000_000_000):
        with pytest.raises(ValidationError):
            validate_payload_v3(_valid_payload(local_seq=bad_seq))

    # Missing key
    missing = _valid_payload()
    del missing["metrics"]
    with pytest.raises(ValidationError):
        validate_payload_v3(missing)

    # Extra key
    extra = _valid_payload(extra_field=1)
    with pytest.raises(ValidationError):
        validate_payload_v3(extra)

    # Bool-as-int in protocol_version, activity, overall, metrics, completeness
    with pytest.raises(ValidationError):
        validate_payload_v3(_valid_payload(protocol_version=True))
    with pytest.raises(ValidationError):
        validate_payload_v3(_valid_payload(activity={**_valid_payload()["activity"], "current": True}))
    with pytest.raises(ValidationError):
        validate_payload_v3(_valid_payload(overall={**_valid_payload()["overall"], "current": False}))
    with pytest.raises(ValidationError):
        validate_payload_v3(_valid_payload(metrics={"flag": True}))
    with pytest.raises(ValidationError):
        validate_payload_v3(
            _valid_payload(completeness={"complete": False, "omitted_metrics": True, "reasons": ["invalid_metrics"]})
        )

    # NaN / Inf
    for bad_float in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValidationError):
            validate_payload_v3(_valid_payload(metrics={"loss": bad_float}))

    # > 32 metric count limit rejection (compact keys, well under 8 KiB)
    with pytest.raises(ValidationError, match="32"):
        validate_payload_v3(_valid_payload(metrics={f"m{i}": i for i in range(33)}))

    # Independent byte-limit rejection with <= 32 metrics (valid field caps, encoded > configured limit)
    sized_metrics = {f"m{i:02d}_" + "k" * 58: 1.25 for i in range(30)}
    assert len(sized_metrics) <= 32
    sized_payload = _valid_payload(
        activity={**_valid_payload()["activity"], "message": "a" * 1024},
        metrics=sized_metrics,
    )
    assert len(StrictJsonCodec(max_depth=16).encode_canonical_bytes(sized_payload)) > 2048
    monkeypatch.setattr(progress_reader, "MAX_PAYLOAD_V3_BYTES", 2048)
    with pytest.raises(ValidationError, match="size limit"):
        validate_payload_v3(sized_payload)
    monkeypatch.undo()

    # Valid message cap (1024B) vs rejected 1025B message and counter bounds
    with pytest.raises(ValidationError):
        validate_payload_v3(_valid_payload(activity={**_valid_payload()["activity"], "message": "a" * 1025}))
    with pytest.raises(ValidationError):
        validate_payload_v3(_valid_payload(activity={**_valid_payload()["activity"], "current": 11, "total": 10}))
    with pytest.raises(ValidationError):
        validate_payload_v3(_valid_payload(overall={**_valid_payload()["overall"], "label": ""}))
    with pytest.raises(ValidationError):
        validate_payload_v3(_valid_payload(overall={**_valid_payload()["overall"], "current": 101, "total": 100}))


def test_format_eta_rounding_guard_and_clock_difference() -> None:
    assert format_scoped_counter({"current": 999, "total": 1000, "unit": "steps"}) == "<100% \u00b7 999/1,000 steps"
    assert format_scoped_counter({"current": 1000, "total": 1000, "unit": "steps"}) == "100% \u00b7 1,000/1,000 steps"
    assert format_scoped_counter({"current": 1200, "total": 2400, "unit": "it", "label": "All"}, label=True) == (
        "All: 50% \u00b7 1,200/2,400 it"
    )
    assert format_progress_eta(None) is None
    assert format_progress_eta(True) is None  # type: ignore[arg-type]
    assert format_progress_eta(-1.0) is None
    assert format_progress_eta(math.inf) is None
    assert format_progress_eta(65.4) == "1m 05s"

    future_ts = (_NOW + timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    details = dict(format_progress_details(_available_obs(reported_at=future_ts, advanced_at=future_ts), now=_NOW))
    assert "unknown (clock difference)" in str(details["Progress reported"])
    assert details["Progress"] == "<100% \u00b7 999/1,000 batch"

    compact = dict(
        format_progress_compact(
            _available_obs(
                metrics={"a": 1, "b": 2, "c": 3.5, "d": 4},
                completeness={"complete": False, "omitted_metrics": 1, "reasons": ["metric_limit"]},
            ),
            now=_NOW,
        )
    )
    assert "+1 more" in str(compact["Metrics"])
    assert "incomplete: metric_limit, 1 omitted" in str(compact["Metrics"])

    tracker = ProgressEtaTracker()
    assert (
        tracker.update(_available_obs(current=10, total=100, advanced_at="2026-12-22T08:00:00Z"), attempt_id="a1")
        is None
    )
    eta = tracker.update(_available_obs(current=20, total=100, advanced_at="2026-12-22T08:00:10Z"), attempt_id="a1")
    assert eta == pytest.approx(80.0)
    # Reset on regression
    assert (
        tracker.update(_available_obs(current=5, total=100, advanced_at="2026-12-22T08:00:20Z"), attempt_id="a1")
        is None
    )


def test_policy_validation_and_persistence(tmp_path: Path) -> None:
    assert validate_interval_seconds(1) == 1
    assert canonical_interval_seconds(5.0) == "5"
    assert canonical_interval_seconds(2.5) == "2.5"
    for bad in (True, "5", 0, 0.5, math.nan, math.inf):
        with pytest.raises(ValidationError):
            validate_interval_seconds(bad)

    assert validate_live_progress_request(None) is None
    assert validate_live_progress_request(True) is True
    with pytest.raises(ValidationError):
        validate_live_progress_request(1)

    assert normalize_live_progress_option("auto") == (None, "auto")
    assert normalize_live_progress_option("on") == (True, "auto")
    assert normalize_live_progress_option("off") == (False, "disabled")
    assert normalize_live_progress_option("disabled") == (False, "disabled")
    assert normalize_live_progress_option(True) == (True, "auto")
    assert normalize_live_progress_option(False) == (False, "disabled")
    with pytest.raises(ValidationError):
        normalize_live_progress_option("maybe")

    layout = ProjectLayout(tmp_path / ".qexp")
    store = DurableStore(codec=StrictJsonCodec())
    # Default when missing
    default_view = show_progress_policy(layout, store=store)
    assert default_view.source == "default"
    assert default_view.sample_interval_seconds == 30.0

    # Set (including explicit 5.0s), read, reset
    layout.locks_dir.mkdir(parents=True, exist_ok=True)
    layout.schema_lock_file.touch()
    explicit_five = set_progress_policy(layout, store=store, sample_interval_seconds=5.0)
    assert explicit_five.source == "configured"
    assert explicit_five.sample_interval_seconds == 5.0
    saved = set_progress_policy(layout, store=store, sample_interval_seconds=10, live_progress_mode="disabled")
    assert saved.source == "configured"
    assert saved.sample_interval_seconds == 10.0
    assert saved.live_progress_mode == "disabled"
    assert show_progress_policy(layout, store=store).source == "configured"

    # Corrupt file fails strict show, falls back on resolve
    layout.progress_policy_file.write_text("{bad json", encoding="utf-8")
    with pytest.raises(Exception):
        show_progress_policy(layout, store=store)
    fallback = resolve_progress_policy(layout, store=store)
    assert fallback.source == "fallback"
    assert fallback.diagnostic_reason is not None

    reset_view = reset_progress_policy(layout, store=store)
    assert reset_view.source == "default"
    assert build_progress_policy(sample_interval_seconds=3).sample_interval_seconds == 3.0


def test_pull_log_parser_ordering_and_rank_filtering() -> None:
    text = "\n".join(
        [
            "[2026-12-22T07:59:00Z] [rank 1] [Train] Epoch 1/2 Batch 99/100 loss=9.9",
            "[2026-12-22T07:59:00Z] \x1b[32m[Train] Epoch 1/2 Batch 10/100 loss=0.8 lr=1e-3\x1b[0m",
            "[2026-12-22T07:59:10Z] [Train] Epoch 1/2 Batch 20/100 loss=0.5 lr=5e-4",
            "Train: 80%|########  | 80/100 [00:20<00:05, 4.00it/s, loss=0.1]",
        ]
    )
    obs = parse_progress_from_log_text(
        text,
        task_id="0123456789ab",
        attempt_id="0123456789ab-attempt-1",
        attempt_number=1,
        machine_name="gpu-01",
        default_timestamp=_NOW,
    )
    assert obs is not None
    assert obs["parser"] == "qpipeline"
    assert obs["progress"]["activity"]["current"] == 20
    assert obs["progress"]["overall"] == {"current": 20, "total": 200, "unit": "batch", "label": "Training"}
    assert obs["progress"]["metrics"] == {"loss": 0.5, "lr": 0.0005}
    assert obs["eta_seconds"] == pytest.approx(180.0)

    # Cross-epoch rollover keeps global progress and ETA monotonic.
    rollover_text = "\n".join(
        [
            "[2026-12-22T07:59:00Z] [Train] Epoch 1/2 Batch 90/100 loss=0.4",
            "[2026-12-22T07:59:10Z] [Train] Epoch 2/2 Batch 10/100 loss=0.3",
        ]
    )
    rollover_obs = parse_progress_from_log_text(
        rollover_text,
        task_id="0123456789ab",
        attempt_id="0123456789ab-attempt-1",
        attempt_number=1,
        machine_name="gpu-01",
        default_timestamp=_NOW,
    )
    assert rollover_obs is not None
    assert rollover_obs["progress"]["overall"] == {"current": 110, "total": 200, "unit": "batch", "label": "Training"}
    assert rollover_obs["eta_seconds"] == pytest.approx(45.0)

    # STEP-mode log with Step cur/tot reports step-unit overall and global ETA,
    # even when accum_grad repeats global_step across consecutive micro-batches.
    step_text = "\n".join(
        [
            "[2026-12-22T07:59:00Z] [Train] Epoch 1 Batch 10/100 Step 25/200 loss=0.4",
            "[2026-12-22T07:59:05Z] [Train] Epoch 1 Batch 15/100 Step 25/200 loss=0.35",
            "[2026-12-22T07:59:10Z] [Train] Epoch 1 Batch 20/100 Step 50/200 loss=0.3",
            "[2026-12-22T07:59:15Z] [Train] Epoch 1 Batch 25/100 Step 50/200 loss=0.28",
        ]
    )
    step_obs = parse_progress_from_log_text(
        step_text,
        task_id="0123456789ab",
        attempt_id="0123456789ab-attempt-1",
        attempt_number=1,
        machine_name="gpu-01",
        default_timestamp=_NOW,
    )
    assert step_obs is not None
    assert step_obs["progress"]["overall"] == {"current": 50, "total": 200, "unit": "step", "label": "Training"}
    assert step_obs["eta_seconds"] == pytest.approx(90.0)

    # Unit mismatch with the same numeric total never produces a mixed-unit ETA.
    mixed_unit_text = "\n".join(
        [
            "[2026-12-22T07:59:00Z] [Train] Batch 10/200 loss=0.8",
            "[2026-12-22T07:59:10Z] [Train] Epoch 1 Batch 20/100 Step 50/200 loss=0.3",
        ]
    )
    mixed_unit_obs = parse_progress_from_log_text(
        mixed_unit_text,
        task_id="0123456789ab",
        attempt_id="0123456789ab-attempt-1",
        attempt_number=1,
        machine_name="gpu-01",
        default_timestamp=_NOW,
    )
    assert mixed_unit_obs is not None
    assert mixed_unit_obs["eta_seconds"] is None

    # Same-unit local vs overall scopes with the same numeric total never mix ETA.
    mixed_scope_text = "\n".join(
        [
            "[2026-12-22T07:59:00Z] [Train] Batch 4/20 loss=0.8",
            "[2026-12-22T07:59:05Z] [Train] Epoch 1/2 Batch 5/10 loss=0.5",
        ]
    )
    mixed_scope_obs = parse_progress_from_log_text(
        mixed_scope_text,
        task_id="0123456789ab",
        attempt_id="0123456789ab-attempt-1",
        attempt_number=1,
        machine_name="gpu-01",
        default_timestamp=_NOW,
    )
    assert mixed_scope_obs is not None
    assert mixed_scope_obs["eta_seconds"] is None

    # Logs without Epoch X/Y or Step X/Y remain batch-local with overall=None.
    batch_only_text = "\n".join(
        [
            "[2026-12-22T07:59:00Z] [Train] Batch 10/100 loss=0.8",
            "[2026-12-22T07:59:10Z] [Train] Batch 20/100 loss=0.5",
        ]
    )
    batch_only_obs = parse_progress_from_log_text(
        batch_only_text,
        task_id="0123456789ab",
        attempt_id="0123456789ab-attempt-1",
        attempt_number=1,
        machine_name="gpu-01",
        default_timestamp=_NOW,
    )
    assert batch_only_obs is not None
    assert batch_only_obs["progress"]["overall"] is None
    assert batch_only_obs["eta_seconds"] == pytest.approx(80.0)

    # Validation stage never fabricates a training overall counter.
    val_obs = parse_progress_from_log_text(
        "[2026-12-22T07:59:10Z] [Val] Epoch 1/2 Batch 5/10 val_loss=0.2\n",
        task_id="0123456789ab",
        attempt_id="0123456789ab-attempt-1",
        attempt_number=1,
        machine_name="gpu-01",
        default_timestamp=_NOW,
    )
    assert val_obs is not None
    assert val_obs["progress"]["activity"]["stage"] == "validation"
    assert val_obs["progress"]["overall"] is None

    tqdm_text = "Val:  50%|█████     | 5/10 [00:10<00:10,  2.00batch/s, val_loss=0.25]\n"
    tqdm_obs = parse_progress_from_log_text(
        tqdm_text,
        task_id="0123456789ab",
        attempt_id="0123456789ab-attempt-1",
        attempt_number=1,
        machine_name="gpu-01",
        default_timestamp=_NOW,
    )
    assert tqdm_obs is not None
    assert tqdm_obs["parser"] == "tqdm"
    assert tqdm_obs["progress"]["activity"]["stage"] == "validation"
    assert tqdm_obs["eta_seconds"] == pytest.approx(10.0)
    assert tqdm_obs["progress"]["metrics"] == {"val_loss": 0.25}


def test_progress_default_interval_parity_with_sdk() -> None:
    from qqtools.plugins.qexp.app.progress.policy import DEFAULT_PROGRESS_INTERVAL_SECONDS as app_default
    from qqtools.plugins.qexp.project.config import DEFAULT_PROGRESS_INTERVAL_SECONDS as project_default
    from qqtools.plugins.qexp.project.config import ProgressPolicy
    from qqtools.qexp.progress import DEFAULT_PROGRESS_INTERVAL_SECONDS as sdk_default

    assert project_default == 30.0
    assert app_default == project_default
    assert sdk_default == project_default
    assert ProgressPolicy().sample_interval_seconds == 30.0
    assert ProgressPolicy(sample_interval_seconds=5.0).sample_interval_seconds == 5.0


def test_app_progress_init_is_lazy_pep562() -> None:
    init_path = Path("src/qqtools/plugins/qexp/app/progress/__init__.py")
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    for node in tree.body:
        assert not isinstance(node, (ast.Import, ast.ImportFrom)) or node.module == "__future__"
    fn_names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert {"__getattr__", "__dir__"}.issubset(fn_names)
