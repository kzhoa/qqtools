"""Integration tests for ``qexp_v2.app.notifications`` (Card G3-N01)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import os
import stat
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, projections, storage
from qqtools.plugins.qexp.app.notifications import cleanup, delivery, feishu, models, store

_VALID_WEBHOOK = "https://open.feishu.cn/open-apis/bot/v2/hook/test-bot-token-123"
_VALID_WEBHOOK_2 = "https://open.feishu.cn/open-apis/bot/v2/hook/second-token-456"
_FIXED_TS = "2026-12-22T07:00:00Z"


class _FakeNotifier:
    name = "feishu"

    def __init__(self, *, error: Exception | None = None, result: dict[str, Any] | None = None) -> None:
        self.error = error
        self.result = result or {"http_status": 200, "business_code": "0"}
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def send(
        self,
        event: Any,
        *,
        webhook: str,
        secret: str | None,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        with self._lock:
            self.calls.append(
                {
                    "event": event,
                    "webhook": webhook,
                    "secret": secret,
                    "timeout_seconds": timeout_seconds,
                    "failure_tail": feishu._feishu_delivery_context.get(),
                }
            )
        if self.error is not None:
            raise self.error
        return dict(self.result)


class _FakeHttpResponse:
    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self._buf = io.BytesIO(body)
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def close(self) -> None:
        self.closed = True


_TASK_1 = "000000000001"
_TASK_2 = "000000000002"
_TASK_3 = "000000000003"
_TASK_4 = "000000000004"
_TASK_5 = "000000000005"


def _make_task_aggregate(
    task_id: str = _TASK_1,
    *,
    phase: str = "failed",
    group_name: str | None = "grp-a",
    reason: str | None = "exit_1",
    next_attempt_number: int = 2,
) -> project.TaskAggregate:
    return project.TaskAggregate(
        task_id=kernel.TaskId(task_id),
        name="train-job",
        created_at=_FIXED_TS,
        updated_at=_FIXED_TS,
        phase=phase,  # type: ignore[arg-type]
        phase_changed_at=_FIXED_TS,
        spec_ref=project.TaskSpecRef(
            lane=kernel.Lane.CPU,
            requested_gpus=0,
            requested_cpus=1,
            working_directory="/tmp",
            spec_digest=kernel.Digest("a" * 64),
        ),
        placement=kernel.TaskPlacement(
            mode=kernel.PlacementMode.GROUP if group_name else kernel.PlacementMode.MACHINES,
            machines=() if group_name else (kernel.MachineName("m1"),),
        ),
        scheduling=project.TaskSchedulingState(queue_rank=1),
        group_name=None if group_name is None else kernel.GroupName(group_name),
        phase_reason=reason,
        next_attempt_number=next_attempt_number,
    )


def _configure_private_policy(
    runtime_root: Path,
    *,
    webhook: str = _VALID_WEBHOOK,
    events: str = "all",
    include_failure_tail: bool = False,
    enabled: bool = True,
) -> str:
    cred_id = store.stage_webhook(runtime_root, webhook)
    store.replace_policy(
        runtime_root,
        "global",
        0,
        {
            "enabled": enabled,
            "events": events,
            "include_failure_tail": include_failure_tail,
            "timeout_seconds": 3.0,
            "destination": {
                "provider": "feishu",
                "source": "private_file",
                "credential_id": cred_id,
                "signing": "unsigned",
            },
        },
    )
    return cred_id


def _make_upserted_event(
    agg: project.TaskAggregate, *, entered_terminal: bool, rev: int = 2
) -> project.TaskUpsertedEvent:
    owner = (
        kernel.ScopeKey(f"ready:group.{agg.group_name.value}")
        if agg.group_name
        else kernel.ScopeKey("ready:machine.m1")
    )
    return project.TaskUpsertedEvent(
        task_id=agg.task_id,
        task_rev=kernel.Revision(rev),
        tx_id=kernel.TxId(f"tx-notif-{rev}"),
        previous_ready_owner=owner,
        current_ready_owner=owner,
        entered_terminal=entered_terminal,
        snapshot=agg,
    )


# ---------------------------------------------------------------------------
# store.py tests
# ---------------------------------------------------------------------------


def test_store_lock_rank_permissions_cas_and_overrides(tmp_path: Path) -> None:
    assert store.LocalNotificationPolicyLockRank.NOTIFICATION_POLICY == 70
    rt = tmp_path / "runtime"
    rt.mkdir()

    cred_id = store.stage_webhook(rt, _VALID_WEBHOOK)
    assert stat.S_IMODE((rt / "notifications").stat().st_mode) == 0o700
    assert stat.S_IMODE((rt / "notifications" / "credentials").stat().st_mode) == 0o700
    assert stat.S_IMODE(store.credential_path(rt, cred_id).stat().st_mode) == 0o600
    assert store.read_webhook(rt, cred_id) == _VALID_WEBHOOK
    assert "test-bot-token-123" not in store.redact_webhook(_VALID_WEBHOOK)

    rec1 = store.replace_policy(rt, "global", 0, {"enabled": True, "events": "failed", "timeout_seconds": 8.0})
    assert rec1["revision"] == 1
    assert store.policy_lock_path(rt).exists()
    assert stat.S_IMODE(store.policy_lock_path(rt).stat().st_mode) == 0o600

    with pytest.raises(kernel.ConflictError):
        store.replace_policy(rt, "global", 0, {"enabled": False})

    rec2 = store.replace_policy(rt, "project", 0, {"events": "group", "timeout_seconds": 12.0}, "proj-a")
    assert rec2["revision"] == 1

    eff = store.resolve_policy(rt, "proj-a")
    assert eff["enabled"] is True
    assert eff["events"] == "group"
    assert eff["timeout_seconds"] == 12.0
    assert eff["provenance"]["enabled"] == "global"
    assert eff["provenance"]["events"] == "project"
    assert eff["provenance"]["include_failure_tail"] == "default"
    assert eff["global_revision"] == 1
    assert eff["project_revision"] == 1

    # Read-only compatibility for App Queries
    with storage.read_only_guard("test_ro", process_wide=False):
        eff_ro = store.resolve_policy(rt, "proj-a")
    assert eff_ro == eff

    # P2 #4: missing policy.lock with absent policy file returns defaults cleanly;
    # existing policy file with absent policy.lock fails closed consistently.
    rt_empty = tmp_path / "rt_empty"
    (rt_empty / "notifications").mkdir(parents=True)
    os.chmod(rt_empty / "notifications", 0o700)
    assert store.load_policy(rt_empty, "global")["revision"] == 0
    unlocked_calls: list[int] = []
    orig_unlocked = store._resolve_policy_unlocked
    store._resolve_policy_unlocked = lambda *a, **kw: unlocked_calls.append(1) or orig_unlocked(*a, **kw)  # type: ignore[assignment]
    try:
        resolved_default = store.resolve_policy(rt_empty, "proj-a")
    finally:
        store._resolve_policy_unlocked = orig_unlocked  # type: ignore[assignment]
    assert resolved_default["enabled"] is False
    assert resolved_default["provenance"] == {k: "default" for k in resolved_default["provenance"]}
    assert resolved_default["global_revision"] == 0 and resolved_default["project_revision"] == 0
    assert unlocked_calls == []
    assert not store.policy_lock_path(rt_empty).exists()

    pol_file = store.policy_path(rt_empty, "global")
    pol_file.write_text('{"schema_version":1,"revision":1,"override":{"enabled":true}}', encoding="utf-8")
    os.chmod(pol_file, 0o600)
    for fn in (lambda: store.load_policy(rt_empty, "global"), lambda: store.resolve_policy(rt_empty, "proj-a")):
        with pytest.raises(store.NotificationResolutionError) as exc_info:
            fn()
        assert exc_info.value.code == "missing_policy_lock"


def test_store_rejects_invalid_webhooks_and_reports_busy_lock(tmp_path: Path) -> None:
    bad_urls = [
        "",
        "http://open.feishu.cn/open-apis/bot/v2/hook/abc",
        "https://user:pass@open.feishu.cn/open-apis/bot/v2/hook/abc",
        "https://evil.example.com/open-apis/bot/v2/hook/abc",
        "https://open.feishu.cn/open-apis/bot/v2/hook/",
        "https://open.feishu.cn/open-apis/bot/v2/hook/abc?x=1",
        "https://open.feishu.cn/open-apis/bot/v2/hook/abc#frag",
        "https://open.feishu.cn/open-apis/bot/v2/hook/abc\n",
    ]
    for url in bad_urls:
        with pytest.raises(ValueError):
            store.validate_webhook(url)

    rt = tmp_path / "runtime"
    rt.mkdir()
    entered = threading.Event()
    release = threading.Event()
    busy_error: list[BaseException] = []

    def _holder() -> None:
        with store.policy_guard(rt):
            entered.set()
            release.wait(timeout=5)

    def _contender() -> None:
        try:
            with store.policy_guard(rt, blocking=False):
                pass
        except BaseException as exc:
            busy_error.append(exc)

    t1 = threading.Thread(target=_holder)
    t1.start()
    assert entered.wait(timeout=5)
    t2 = threading.Thread(target=_contender)
    t2.start()
    t2.join(timeout=5)
    release.set()
    t1.join(timeout=5)
    assert len(busy_error) == 1
    assert isinstance(busy_error[0], store.NotificationPolicyBusyError)


# ---------------------------------------------------------------------------
# feishu.py tests
# ---------------------------------------------------------------------------


def test_feishu_signing_card_formatting_and_lock_stack_guard(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    def _fake_urlopen(req: Any, timeout: float = 0) -> _FakeHttpResponse:
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeHttpResponse(200, b'{"code":0,"StatusCode":0}')

    notifier = feishu.FeishuNotifier(clock=lambda: 1700000000.0, urlopen=_fake_urlopen)
    ev = models.TaskLifecycleEvent(
        task_id="task-1",
        attempt_id="task-1-1",
        phase="failed",
        finished_at=_FIXED_TS,
        task_name="evil`name\nline",
        reason="boom",
        duration_ms=125_000,
    )
    with feishu.feishu_delivery_context(group_name="g1", failure_tail="line1\n```injected\nline2"):
        res = notifier.send(ev, webhook=_VALID_WEBHOOK, secret="top-secret", timeout_seconds=4.5)
    assert res == {"http_status": 200, "business_code": "0"}
    expected_sign = base64.b64encode(hmac.new(b"1700000000\ntop-secret", b"", hashlib.sha256).digest()).decode("ascii")
    assert captured["body"]["timestamp"] == "1700000000"
    assert captured["body"]["sign"] == expected_sign
    md = captured["body"]["card"]["elements"][0]["content"]
    assert "2m 05s" in md
    assert "evil\\`name\\nline" in md
    assert "` ` `injected" in md
    assert "```injected" not in md

    # Must reject sending while any lock is held on the thread lock stack.
    lock_file = tmp_path / "held.lock"
    storage.ensure_lock_file(lock_file)
    captured.clear()
    with storage.LockHierarchy().exclusive(storage.LockKey("local", 70, lock_file)):
        with pytest.raises(storage.LockOrderViolationError):
            notifier.send(ev, webhook=_VALID_WEBHOOK, secret=None, timeout_seconds=2.0)
    assert captured == {}

    # Business error mapping
    err_notifier = feishu.FeishuNotifier(
        clock=lambda: 1700000000.0,
        urlopen=lambda _req, timeout=0: _FakeHttpResponse(200, b'{"code":19001}'),
    )
    with pytest.raises(models.NotificationTransportError) as exc_info:
        err_notifier.send(ev, webhook=_VALID_WEBHOOK, secret=None, timeout_seconds=2.0)
    assert exc_info.value.reason_code == "business_error"


# ---------------------------------------------------------------------------
# delivery.py tests
# ---------------------------------------------------------------------------


def _noop_fence() -> None:
    return None


def test_delivery_entered_terminal_dedup_concurrency_fence_errors_and_test_send(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    rt = tmp_path / "runtime"
    shared.mkdir()
    rt.mkdir()
    _configure_private_policy(rt, include_failure_tail=True)

    # Create a confined failure log with ANSI codes for enrichment.
    log_file = shared / "logs" / _TASK_1 / f"{_TASK_1}-attempt-1.log"
    log_file.parent.mkdir(parents=True)
    log_file.write_text(
        "\x1b[31mTraceback (most recent call last):\n  File 'a.py', line 1\nRuntimeError: boom\x1b[0m\n"
    )

    fake = _FakeNotifier()
    sink = delivery.NotificationEventSink(
        shared, rt, project_id="proj-1", machine_name="m1", registry={"feishu": fake}, delivery_fence=_noop_fence
    )

    # Historical / non-terminal commits must send 0 notifications.
    sink.on_committed_events((_make_upserted_event(_make_task_aggregate(phase="failed"), entered_terminal=False),))
    assert len(fake.calls) == 0

    # Concurrent threads racing on the exact same terminal event send AT MOST ONCE with zero thread exceptions.
    term_ev = _make_upserted_event(_make_task_aggregate(phase="failed"), entered_terminal=True)
    barrier = threading.Barrier(8)
    thread_errors: list[BaseException] = []
    err_lock = threading.Lock()

    def _race() -> None:
        try:
            barrier.wait(timeout=5)
            sink.on_committed_events((term_ev,))
        except BaseException as exc:
            with err_lock:
                thread_errors.append(exc)

    threads = [threading.Thread(target=_race) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
        assert not t.is_alive()
    assert thread_errors == []
    assert len(fake.calls) == 1
    tail_ctx = fake.calls[0]["failure_tail"]
    assert tail_ctx is not None and "RuntimeError: boom" in tail_ctx["failure_tail"]
    assert "\x1b[" not in tail_ctx["failure_tail"]

    # test_send writes ZERO shared dedup files (and requires no delivery_fence).
    before_files = set((shared / "notifications").iterdir())
    test_res = delivery.test_send(rt, project_id="proj-1", shared_root=shared, registry={"feishu": fake})
    assert test_res["http_status"] == 200
    assert set((shared / "notifications").iterdir()) == before_files
    assert len(fake.calls) == 2

    # P1 #2: missing delivery_fence fails closed (0 sends, diagnostic recorded).
    nofence_fake = _FakeNotifier()
    nofence_diags: list[tuple[str, dict[str, Any]]] = []
    nofence_sink = delivery.NotificationEventSink(
        shared,
        rt,
        project_id="proj-1",
        registry={"feishu": nofence_fake},
        diagnostic_sink=lambda et, info: nofence_diags.append((et, dict(info))),
    )
    nofence_ev = _make_upserted_event(_make_task_aggregate(_TASK_2, phase="succeeded"), entered_terminal=True)
    nofence_sink.on_committed_events((nofence_ev,))
    assert len(nofence_fake.calls) == 0
    assert any(d[1].get("reason_code") == "missing_delivery_fence" for d in nofence_diags)

    # R2 P1 #1: ProjectReadinessEvent with missing fence + missing runtime/disabled policy creates ZERO claim files.
    pr_ev = models.ProjectReadinessEvent(
        event_type="project_scheduling_blocked",
        event_id="ev-nofence-1",
        project_id="proj-1",
        machine_name="m1",
        reason="disk_full",
        registration_generation="gen1",
        fault_generation=1,
        fault_event_id="fault-1",
        timestamp=_FIXED_TS,
    )
    pr_key = delivery.notification_key("feishu", pr_ev)
    pr_diags: list[tuple[str, dict[str, Any]]] = []
    rt_empty = tmp_path / "rt_empty_pr"
    rt_empty.mkdir()
    delivery.NotificationHook(
        registry={"feishu": nofence_fake},
        diagnostic_sink=lambda et, info: pr_diags.append((et, dict(info))),
    ).handle(shared, pr_ev, runtime_root=rt_empty, project_id="proj-1", delivery_fence=None)
    delivery.NotificationHook(
        registry={"feishu": nofence_fake},
        diagnostic_sink=lambda et, info: pr_diags.append((et, dict(info))),
    ).handle(shared, pr_ev, runtime_root=None, project_id="proj-1", delivery_fence=None)
    assert not (shared / "notifications" / f"{pr_key}.json").exists()
    assert pr_diags and all(d[1].get("reason_code") == "missing_delivery_fence" for d in pr_diags)

    # R2 P1 #2: transport error fields containing webhook URL/secret are strictly allowlisted/redacted.
    leak_err = models.NotificationTransportError(
        reason_code=_VALID_WEBHOOK,
        business_code=_VALID_WEBHOOK,
        error_type=_VALID_WEBHOOK,
        http_status=500,
    )
    leak_fake = _FakeNotifier(error=leak_err)
    leak_diags: list[tuple[str, dict[str, Any]]] = []
    leak_sink = delivery.NotificationEventSink(
        shared,
        rt,
        project_id="proj-1",
        registry={"feishu": leak_fake},
        delivery_fence=_noop_fence,
        diagnostic_sink=lambda et, info: leak_diags.append((et, dict(info))),
    )
    leak_sink.on_committed_events(
        (_make_upserted_event(_make_task_aggregate("000000000007", phase="failed"), entered_terminal=True),)
    )
    leak_key = delivery.notification_key(
        "feishu", models.TaskLifecycleEvent("000000000007", "000000000007-attempt-1", "failed", _FIXED_TS)
    )
    leak_claim_raw = (shared / "notifications" / f"{leak_key}.json").read_text()
    leak_claim = json.loads(leak_claim_raw)
    assert "test-bot-token-123" not in leak_claim_raw
    assert "test-bot-token-123" not in repr(leak_diags)
    assert leak_claim["reason_code"] == "transport_error"
    assert "business_code" not in leak_claim
    failed_diag = [d for d in leak_diags if d[0] == "notification_failed"][0][1]
    assert failed_diag["reason_code"] == "transport_error"
    assert failed_diag["error_type"] == "transport_error"
    assert failed_diag["http_status"] == 500
    assert "business_code" not in failed_diag

    # R3 P1: bare non-numeric token in business_code is rejected in BOTH response and error paths;
    # numeric business_code ("19021") is preserved.
    bare_ok_diags: list[tuple[str, dict[str, Any]]] = []
    bare_ok_sink = delivery.NotificationEventSink(
        shared,
        rt,
        project_id="proj-1",
        registry={"feishu": _FakeNotifier(result={"http_status": 200, "business_code": "test-bot-token-123"})},
        delivery_fence=_noop_fence,
        diagnostic_sink=lambda et, info: bare_ok_diags.append((et, dict(info))),
    )
    bare_ok_sink.on_committed_events(
        (_make_upserted_event(_make_task_aggregate("000000000008", phase="succeeded"), entered_terminal=True),)
    )
    b8_key = delivery.notification_key(
        "feishu", models.TaskLifecycleEvent("000000000008", "000000000008-attempt-1", "succeeded", _FIXED_TS)
    )
    b8_claim = json.loads((shared / "notifications" / f"{b8_key}.json").read_text())
    assert "business_code" not in b8_claim
    assert "test-bot-token-123" not in repr(bare_ok_diags)
    assert "business_code" not in [d for d in bare_ok_diags if d[0] == "notification_sent"][0][1]

    for tid, raw_bc, expect_bc in (
        ("000000000009", "test-bot-token-123", None),
        ("00000000000a", "19021", "19021"),
    ):
        diags_bc: list[tuple[str, dict[str, Any]]] = []
        err_bc = models.NotificationTransportError("business_error", business_code=raw_bc, error_type="business_error")
        delivery.NotificationEventSink(
            shared,
            rt,
            project_id="proj-1",
            registry={"feishu": _FakeNotifier(error=err_bc)},
            delivery_fence=_noop_fence,
            diagnostic_sink=lambda et, info, _d=diags_bc: _d.append((et, dict(info))),
        ).on_committed_events((_make_upserted_event(_make_task_aggregate(tid, phase="failed"), entered_terminal=True),))
        fd = [d for d in diags_bc if d[0] == "notification_failed"][0][1]
        assert fd.get("business_code") == expect_bc

    # delivery_fence abort prevents network send and marks claim failed.
    fenced_fake = _FakeNotifier()
    fenced_sink = delivery.NotificationEventSink(
        shared,
        rt,
        project_id="proj-1",
        registry={"feishu": fenced_fake},
        delivery_fence=lambda: (_ for _ in ()).throw(RuntimeError("stale_epoch")),
    )
    fenced_ev = _make_upserted_event(_make_task_aggregate(_TASK_2, phase="succeeded"), entered_terminal=True)
    fenced_sink.on_committed_events((fenced_ev,))
    assert len(fenced_fake.calls) == 0
    fenced_key = delivery.notification_key(
        "feishu",
        models.TaskLifecycleEvent(_TASK_2, f"{_TASK_2}-attempt-1", "succeeded", _FIXED_TS),
    )
    fenced_claim = json.loads((shared / "notifications" / f"{fenced_key}.json").read_text())
    assert fenced_claim["state"] == "failed"
    assert fenced_claim["reason_code"] == "delivery_fenced"

    # Transport timeout is swallowed and recorded without raising.
    timeout_fake = _FakeNotifier(error=models.NotificationTransportError("timeout", error_type="timeout"))
    timeout_sink = delivery.NotificationEventSink(
        shared, rt, project_id="proj-1", registry={"feishu": timeout_fake}, delivery_fence=_noop_fence
    )
    timeout_ev = _make_upserted_event(_make_task_aggregate(_TASK_3, phase="failed"), entered_terminal=True)
    timeout_sink.on_committed_events((timeout_ev,))
    assert len(timeout_fake.calls) == 1
    timeout_key = delivery.notification_key(
        "feishu",
        models.TaskLifecycleEvent(_TASK_3, f"{_TASK_3}-attempt-1", "failed", _FIXED_TS),
    )
    timeout_claim = json.loads((shared / "notifications" / f"{timeout_key}.json").read_text())
    assert timeout_claim["state"] == "failed"
    assert timeout_claim["reason_code"] == "timeout"

    # P1 #1: single policy/delivery snapshot (resolve_policy must not be called alongside resolve_delivery).
    snap_calls: list[str] = []
    orig_resolve_policy = store.resolve_policy
    orig_resolve_delivery = store.resolve_delivery

    def _spy_policy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        snap_calls.append("policy")
        return orig_resolve_policy(*args, **kwargs)

    def _spy_delivery(*args: Any, **kwargs: Any) -> dict[str, Any]:
        snap_calls.append("delivery")
        return orig_resolve_delivery(*args, **kwargs)

    single_fake = _FakeNotifier(result={"http_status": 200, "business_code": "0", "webhook": "SECRET", "secret": "S"})
    single_sink = delivery.NotificationEventSink(
        shared, rt, project_id="proj-1", registry={"feishu": single_fake}, delivery_fence=_noop_fence
    )
    orig_pair = (store.resolve_policy, store.resolve_delivery)
    store.resolve_policy = _spy_policy  # type: ignore[assignment]
    store.resolve_delivery = _spy_delivery  # type: ignore[assignment]
    try:
        single_sink.on_committed_events(
            (_make_upserted_event(_make_task_aggregate("000000000006", phase="succeeded"), entered_terminal=True),)
        )
    finally:
        store.resolve_policy, store.resolve_delivery = orig_pair  # type: ignore[assignment]
    assert snap_calls == ["delivery"]
    # P2 #9: arbitrary provider response keys are stripped from shared claim JSON.
    s6_key = delivery.notification_key(
        "feishu", models.TaskLifecycleEvent("000000000006", "000000000006-attempt-1", "succeeded", _FIXED_TS)
    )
    s6_claim = json.loads((shared / "notifications" / f"{s6_key}.json").read_text())
    assert "webhook" not in s6_claim and "secret" not in s6_claim
    assert s6_claim["http_status"] == 200 and s6_claim["business_code"] == "0"


def test_composite_projection_sink_real_fanout_and_isolation(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    shared = tmp_path / "shared"
    rt = tmp_path / "runtime"
    rt.mkdir()
    _configure_private_policy(rt)

    actor = kernel.VerifiedActor(
        principal=kernel.PrincipalKind.CLI,
        machine_name=kernel.MachineName("m1"),
        capabilities=kernel.PrincipalCapabilities.SUBMIT_WORK | kernel.PrincipalCapabilities.MUTATE_REGISTRATION,
    )
    durable = storage.DurableStore()
    project.initialize_shared_root(shared, storage=durable, project_id=kernel.ProjectId("proj-comp"))
    project_store = project.ProjectStore(shared, storage=durable)
    real_proj_sink = projections.ProjectionSinkImpl(project_store, default_actor=actor)
    fake = _FakeNotifier()
    notif_sink = delivery.NotificationEventSink(
        shared, rt, project_id="proj-comp", registry={"feishu": fake}, delivery_fence=lambda: None
    )
    composite = delivery.CompositeProjectionSink(real_proj_sink, notif_sink)

    agg = _make_task_aggregate(_TASK_4, phase="failed", group_name=None)
    ev = _make_upserted_event(agg, entered_terminal=True)
    composite.on_committed_events((ev,))
    assert len(fake.calls) == 1

    # Non-guard exception from primary must NOT block secondary, and secret message text is never logged (P2 #9).
    seen: list[int] = []

    class _BoomSink:
        def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
            raise RuntimeError("https://open.feishu.cn/open-apis/bot/v2/hook/LEAKED-TOKEN")

    class _OkSink:
        def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
            seen.append(len(events))

    with caplog.at_level("WARNING"):
        delivery.CompositeProjectionSink(_BoomSink(), _OkSink()).on_committed_events((ev,))
    assert seen == [1]
    assert "LEAKED-TOKEN" not in caplog.text
    assert "RuntimeError" in caplog.text

    # P2 #6: guard exception raised from diagnostic_sink MUST propagate (never swallowed).
    def _guard_diag(_etype: str, _details: Any) -> None:
        raise storage.IoBoundaryViolationError(shared, "blocked")

    guard_diag_sink = delivery.NotificationEventSink(
        shared,
        rt,
        project_id="proj-comp",
        registry={"feishu": _FakeNotifier()},
        diagnostic_sink=_guard_diag,
    )
    with pytest.raises(storage.IoBoundaryViolationError):
        guard_diag_sink.on_committed_events((ev,))

    # Guard errors MUST always propagate.
    class _GuardSink:
        def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
            raise storage.LockOrderViolationError("guard")

    with pytest.raises(storage.LockOrderViolationError):
        delivery.CompositeProjectionSink(_GuardSink(), _OkSink()).on_committed_events((ev,))


def test_group_settlement_double_read_guard(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    rt = tmp_path / "runtime"
    shared.mkdir()
    rt.mkdir()
    _configure_private_policy(rt, events="group")

    group_stable = SimpleNamespace(
        name=kernel.GroupName("grp-a"),
        pending_submission=None,
        next_seq=3,
        member_intervals_hot=(SimpleNamespace(seq_start=1, op_id=kernel.OperationId("op-g1")),),
        intervals_root=None,
    )
    group_changed = SimpleNamespace(
        name=kernel.GroupName("grp-a"),
        pending_submission=object(),
        next_seq=3,
        member_intervals_hot=(SimpleNamespace(seq_start=1, op_id=kernel.OperationId("op-g1")),),
        intervals_root=None,
    )
    cold_page_1 = SimpleNamespace(
        items=(SimpleNamespace(seq_start=1, op_id=kernel.OperationId("op-cold-origin")),),
        prev_page=None,
    )
    cold_page_2 = SimpleNamespace(
        items=(SimpleNamespace(seq_start=17, op_id=kernel.OperationId("op-cold-mid")),),
        prev_page={"page_ref": "intervals/p000001.json", "digest": "1" * 64},
    )
    group_cold = SimpleNamespace(
        name=kernel.GroupName("grp-a"),
        pending_submission=None,
        next_seq=35,
        member_intervals_hot=(SimpleNamespace(seq_start=33, op_id=kernel.OperationId("op-hot-latest")),),
        intervals_root=SimpleNamespace(page_ref="intervals/p000002.json", digest=kernel.Digest("2" * 64), page_count=2),
    )
    deep_pages = {
        f"intervals/p{idx:06d}.json": SimpleNamespace(
            items=(SimpleNamespace(seq_start=1 if idx == 1 else idx + 1, op_id=kernel.OperationId(f"op-deep-{idx}")),),
            prev_page=None if idx == 1 else {"page_ref": f"intervals/p{idx - 1:06d}.json", "digest": "3" * 64},
        )
        for idx in range(1, 301)
    }
    group_deep = SimpleNamespace(
        name=kernel.GroupName("grp-a"),
        pending_submission=None,
        next_seq=302,
        member_intervals_hot=(SimpleNamespace(seq_start=301, op_id=kernel.OperationId("op-deep-hot")),),
        intervals_root=SimpleNamespace(
            page_ref="intervals/p000300.json", digest=kernel.Digest("3" * 64), page_count=300
        ),
    )
    group_unresolvable = SimpleNamespace(
        name=kernel.GroupName("grp-a"),
        pending_submission=None,
        next_seq=35,
        member_intervals_hot=(SimpleNamespace(seq_start=33, op_id=kernel.OperationId("op-hot-latest")),),
        intervals_root=None,
    )

    class _FlappingReader:
        def __init__(self, seq: list[Any], pages: dict[str, Any] | None = None) -> None:
            self._seq = list(seq)
            self._pages = pages or {}

        def read_group(self, _name: kernel.GroupName) -> Any:
            return self._seq.pop(0)

        def read_group_interval_page(
            self, _name: kernel.GroupName, page_ref: str, *, expected_digest: Any = None
        ) -> Any:
            return self._pages[page_ref]

    class _FakeQueryStore:
        def __init__(self, counts: dict[str, int] | None = None) -> None:
            self._counts = counts or {"succeeded": 1, "failed": 1}

        def dashboard_summary(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(
                coverage=SimpleNamespace(state=projections.CoverageState.VERIFIED),
                phase_counts=self._counts,
                recent_failed_sample=(SimpleNamespace(task_id="task-f", name="bad-job"),),
            )

    fake = _FakeNotifier()
    ev = _make_upserted_event(
        _make_task_aggregate(_TASK_5, phase="succeeded", group_name="grp-a"), entered_terminal=True
    )

    # Read 1 clean, Read 2 sees pending_submission -> MUST suppress premature send.
    sink_abort = delivery.NotificationEventSink(
        shared,
        rt,
        project_id="proj-1",
        truth_reader=_FlappingReader([group_stable, group_changed]),  # type: ignore[arg-type]
        query_store=_FakeQueryStore(),  # type: ignore[arg-type]
        registry={"feishu": fake},
        delivery_fence=lambda: None,
    )
    sink_abort.on_committed_events((ev,))
    assert len(fake.calls) == 0

    # P1 #3: unresolvable creation_operation_id MUST suppress group settlement notification.
    sink_unres = delivery.NotificationEventSink(
        shared,
        rt,
        project_id="proj-1",
        truth_reader=_FlappingReader([group_unresolvable, group_unresolvable]),  # type: ignore[arg-type]
        query_store=_FakeQueryStore({"succeeded": 34}),  # type: ignore[arg-type]
        registry={"feishu": fake},
        delivery_fence=lambda: None,
    )
    sink_unres.on_committed_events((ev,))
    assert len(fake.calls) == 0

    # P1 #3: cold-interval page chain resolves seq_start=1 creation_operation_id.
    cold_pages = {"intervals/p000002.json": cold_page_2, "intervals/p000001.json": cold_page_1}
    sink_cold = delivery.NotificationEventSink(
        shared,
        rt,
        project_id="proj-1",
        truth_reader=_FlappingReader([group_cold, group_cold], cold_pages),  # type: ignore[arg-type]
        query_store=_FakeQueryStore({"succeeded": 34}),  # type: ignore[arg-type]
        registry={"feishu": fake},
        delivery_fence=lambda: None,
    )
    sink_cold.on_committed_events((ev,))
    assert len(fake.calls) == 1
    assert fake.calls[0]["event"].creation_operation_id == "op-cold-origin"

    # R2 P2 #3: >256 cold interval pages resolve without hitting a hardcoded 256-page cutoff.
    sink_deep = delivery.NotificationEventSink(
        shared,
        rt,
        project_id="proj-1",
        truth_reader=_FlappingReader([group_deep, group_deep], deep_pages),  # type: ignore[arg-type]
        query_store=_FakeQueryStore({"succeeded": 301}),  # type: ignore[arg-type]
        registry={"feishu": fake},
        delivery_fence=_noop_fence,
    )
    sink_deep.on_committed_events((ev,))
    assert len(fake.calls) == 2
    assert fake.calls[1]["event"].creation_operation_id == "op-deep-1"

    # Stable double-read sends exactly once.
    sink_ok = delivery.NotificationEventSink(
        shared,
        rt,
        project_id="proj-1",
        truth_reader=_FlappingReader([group_stable, group_stable]),  # type: ignore[arg-type]
        query_store=_FakeQueryStore(),  # type: ignore[arg-type]
        registry={"feishu": fake},
        delivery_fence=lambda: None,
    )
    sink_ok.on_committed_events((ev,))
    assert len(fake.calls) == 3
    assert isinstance(fake.calls[2]["event"], models.GroupSettlementEvent)
    assert fake.calls[2]["event"].total_tasks == 2


# ---------------------------------------------------------------------------
# cleanup.py tests
# ---------------------------------------------------------------------------


def test_cleanup_preserves_referenced_deletes_expired_orphans_and_defers_on_unknown(tmp_path: Path) -> None:
    rt = tmp_path / "runtime"
    rt.mkdir()
    now_ts = datetime.now(timezone.utc).timestamp()

    # P1 #4: credential referenced via replace_policy and unreferenced BEFORE any cleanup run keeps 7d retention.
    # R2 P2 #5: also keep an actively referenced credential (active_ref_id) and confirm it survives past TTLs.
    early_ref_id = _configure_private_policy(rt, webhook=_VALID_WEBHOOK)
    active_ref_id = store.stage_webhook(rt, _VALID_WEBHOOK)
    store.replace_policy(
        rt,
        "global",
        1,
        {
            "enabled": True,
            "destination": {
                "provider": "feishu",
                "source": "private_file",
                "credential_id": active_ref_id,
                "signing": "unsigned",
            },
        },
    )
    orphan_id = store.stage_webhook(rt, _VALID_WEBHOOK_2)

    # Before 24h: all preserved.
    res_early = cleanup.cleanup_credentials(rt, now=now_ts + 3600)
    assert res_early["deleted"] == 0
    assert store.credential_path(rt, early_ref_id).exists()
    assert store.credential_path(rt, active_ref_id).exists()
    assert store.credential_path(rt, orphan_id).exists()

    # After 25h: orphan deleted, both early_ref_id (7d retention) and active_ref_id (actively referenced) preserved.
    res_age = cleanup.cleanup_credentials(rt, now=now_ts + 25 * 3600)
    assert res_age["deleted"] == 1
    assert store.credential_path(rt, early_ref_id).exists()
    assert store.credential_path(rt, active_ref_id).exists()
    assert not store.credential_path(rt, orphan_id).exists()

    # After 7d from first unreferenced mark: early_ref_id deleted, active_ref_id STILL survives.
    assert cleanup.cleanup_credentials(rt, now=now_ts + 26 * 3600 + 8 * 86400)["deleted"] == 1
    assert not store.credential_path(rt, early_ref_id).exists()
    assert store.credential_path(rt, active_ref_id).exists()

    # P2 #8: credential_retention_status() succeeds under read_only_guard(process_wide=True).
    rt_ro = tmp_path / "rt_ro"
    rt_ro.mkdir()
    ro_id = _configure_private_policy(rt_ro, webhook=_VALID_WEBHOOK)
    with storage.read_only_guard("ro_status", process_wide=True):
        st_res = cleanup.credential_retention_status(rt_ro)
    assert st_res["diagnostic"] is None
    assert st_res["retained"] == 1
    assert store.credential_path(rt_ro, ro_id).exists()
    # Missing policy.lock under read_only_guard defers without creating files.
    rt_nolock = tmp_path / "rt_nolock"
    (rt_nolock / "notifications").mkdir(parents=True)
    os.chmod(rt_nolock / "notifications", 0o700)
    with storage.read_only_guard("ro_nolock", process_wide=True):
        nl_res = cleanup.credential_retention_status(rt_nolock)
    assert nl_res["diagnostic"] is not None
    assert not (rt_nolock / "notifications" / "policy.lock").exists()

    # P2 #7: corrupt webhook URL in an expired credential is conservatively deferred (NOT deleted).
    corrupt_id = store.stage_webhook(rt, _VALID_WEBHOOK)
    corrupt_path = store.credential_path(rt, corrupt_id)
    corrupt_doc = json.loads(corrupt_path.read_text())
    corrupt_doc["webhook"] = "http://evil.example.com/bad"
    corrupt_path.write_text(json.dumps(corrupt_doc), encoding="utf-8")
    os.chmod(corrupt_path, 0o600)
    res_corrupt = cleanup.cleanup_credentials(rt, now=now_ts + 40 * 86400)
    assert res_corrupt["deleted"] == 0
    assert res_corrupt["diagnostic"] is not None
    assert corrupt_path.exists()
    corrupt_path.unlink()

    # Unknown policy filename conservatively defers cleanup and deletes 0 files.
    keep_id = store.stage_webhook(rt, _VALID_WEBHOOK)
    weird = rt / "notifications" / "policy-invalid!.json"
    weird.write_text("{}", encoding="utf-8")
    os.chmod(weird, 0o600)
    res_defer = cleanup.cleanup_credentials(rt, now=now_ts + 50 * 86400)
    assert res_defer["deleted"] == 0
    assert res_defer["diagnostic"] is not None
    assert store.credential_path(rt, keep_id).exists()
    weird.unlink()

    # P1 #5: repeated cleanup_credentials calls do NOT leak file descriptors.
    before_fds = len(os.listdir("/proc/self/fd"))
    for step in range(25):
        cleanup.cleanup_credentials(rt, now=now_ts + 60 * 86400 + step)
    after_fds = len(os.listdir("/proc/self/fd"))
    assert after_fds <= before_fds + 1

    # P2 #10: make_credential_cleanup_hook throttles cleanly with explicit call count check.
    invoked: list[float] = []
    orig_cleanup = cleanup.cleanup_credentials

    def _spy_cleanup(*args: Any, **kwargs: Any) -> dict[str, Any]:
        invoked.append(float(len(invoked)))
        return {"retained": 0, "eligible": 0, "deleted": 0, "diagnostic": None}

    cleanup.cleanup_credentials = _spy_cleanup  # type: ignore[assignment]
    try:
        hook = cleanup.make_credential_cleanup_hook(rt, interval_s=60.0)
        hook(10.0)
        hook(20.0)
        hook(71.0)
    finally:
        cleanup.cleanup_credentials = orig_cleanup  # type: ignore[assignment]
    assert len(invoked) == 2


# ---------------------------------------------------------------------------
# PEP 562 lazy import & isolation checks
# ---------------------------------------------------------------------------


def test_lazy_imports_and_store_cleanup_isolation() -> None:
    script = (
        "import sys\n"
        "import qqtools.plugins.qexp.app.notifications as n\n"
        "assert not any(m.startswith('qqtools.plugins.qexp.app.notifications.') for m in sys.modules)\n"
        "from qqtools.plugins.qexp.app.notifications import store, cleanup\n"
        "forbidden = ('.delivery', '.project', '.projections', '.machine', '.agent', '.app.cli', '.app.commands')\n"
        "bad = [m for m in sys.modules if m.startswith('qqtools.plugins.qexp') and any(f in m for f in forbidden)]\n"
        "assert not bad, f'unexpectedly imported: {bad}'\n"
        "assert 'rich' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
