"""At-most-once notification delivery, ``CompositeProjectionSink``, and isolated ``test_send``."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ... import kernel, project
from ... import storage as _st
from ...project.events import ProjectionSink
from ...project.layout import read_confined_log_tail
from ...projections.coverage.vector import CoverageState
from ...projections.observation.query_store import ObservationQueryStore
from . import feishu, models
from . import store as _ns

_LOG = logging.getLogger(__name__)
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_SAFE_CODES = frozenset(
    {
        "timeout",
        "http_error",
        "network_error",
        "invalid_response",
        "business_error",
        "api_error",
        "transport_error",
        "send_failed",
        "provider_error",
    }
)
_SAFE_BC_RE = re.compile(r"-?[0-9]{1,12}", re.ASCII)
_GUARD = (_st.LockOrderViolationError, _st.IoBoundaryViolationError, _st.ReadOnlyViolationError, _st.MutationFenceError)
_TERM = frozenset({"succeeded", "failed", "cancelled"})
_STORE = _st.DurableStore()
REGISTRY: dict[str, models.Notifier] = {"feishu": feishu.FeishuNotifier()}
_rt_ctx: ContextVar[Path | None] = ContextVar("qexp_notif_rt", default=None)
_pid_ctx: ContextVar[str | None] = ContextVar("qexp_notif_pid", default=None)
_fence_ctx: ContextVar[Callable[[], None] | None] = ContextVar("qexp_notif_fence", default=None)


@contextmanager
def notification_runtime(runtime_root: Path, *, project_id: str | None = None) -> Iterator[None]:
    """Select private runtime storage and optional captured project ID for delivery."""
    rt_t, pid_t = _rt_ctx.set(runtime_root), _pid_ctx.set(project_id)
    try:
        yield
    finally:
        _pid_ctx.reset(pid_t)
        _rt_ctx.reset(rt_t)


@contextmanager
def notification_delivery_fence(cb: Callable[[], None] | None = None) -> Iterator[None]:
    """Register a post-claim fencing callback checked immediately before network send."""
    if cb is not None and not callable(cb):
        raise TypeError("notification delivery fence must be callable or None.")
    tok = _fence_ctx.set(cb)
    try:
        yield
    finally:
        _fence_ctx.reset(tok)


def _gkey(notifier: str, pid: str | None, grp: str, op_id: str | None, seq: int) -> str:
    return _st.canonical_json_digest([notifier, "group_settled", pid or "", grp, op_id or "", seq])


def notification_key(notifier: str, ev: Any) -> str:
    """Return the deterministic SHA-256 deduplication key via ``canonical_json_digest``."""
    if isinstance(ev, models.ProjectReadinessEvent):
        return _st.canonical_json_digest([notifier, ev.event_type, ev.event_id])
    if isinstance(ev, models.GroupSettlementEvent):
        return _gkey(notifier, ev.project_id, ev.group_name, ev.creation_operation_id, ev.settlement_seq)
    return _st.canonical_json_digest([notifier, ev.task_id, ev.attempt_id, ev.phase])


def _layout(root: Path | project.ProjectLayout) -> project.ProjectLayout:
    return root if isinstance(root, project.ProjectLayout) else project.ProjectLayout(root)


def _read_tail(layout: project.ProjectLayout, tid: str, aid: str) -> str | None:
    rel = Path(tid) / f"{aid}.log"
    try:
        tail = read_confined_log_tail(layout.logs_dir, rel, max_bytes=32768, deadline=time.monotonic() + 0.1)
    except _GUARD:
        raise
    except (OSError, ValueError, TypeError):
        return None
    if tail is None:
        return None
    lines = _ANSI_RE.sub("", tail[0]).splitlines()
    tb = next((i for i in range(len(lines) - 1, -1, -1) if lines[i].lstrip().startswith("Traceback (")), None)
    sel = lines[-12:] if tb is None else lines[tb:]
    if tb is not None and len(sel) > 12:
        sel = [sel[0], "... (traceback truncated)", *sel[-10:]]
    text = "\n".join(sel).strip()
    return None if not text else (text if len(text) <= 1200 else "...\n" + text[-1196:])


def _read_last_archive(
    layout: project.ProjectLayout,
    ref: Any,
    store: _st.DurableStore | None,
) -> Mapping[str, Any] | None:
    if ref is None or not getattr(ref, "attempt_ref", None):
        return None
    rel = str(ref.attempt_ref)
    if rel.startswith("/") or ".." in Path(rel).parts:
        return None
    reader = store if store is not None else _st.DurableStore()
    try:
        data = reader.read_json_limited(
            layout.shared_root / rel,
            max_bytes=project.ATTEMPT_ARCHIVE_MAX_BYTES,
            record_type="attempt_archive",
        )
    except _GUARD:
        raise
    except Exception:
        return None
    return data if isinstance(data, Mapping) else None


def _archive_matches_terminal_task(
    s: project.TaskAggregate,
    arch: Mapping[str, Any] | None,
    *,
    event_tx_id: str | None = None,
) -> bool:
    """Return True only when ``arch`` belongs to ``s``'s current terminal event."""
    if not isinstance(arch, Mapping):
        return False
    if arch.get("task_id") is not None and arch.get("task_id") != s.task_id.value:
        return False
    if arch.get("phase") != s.phase:
        return False
    if event_tx_id is not None and type(arch.get("tx_id")) is str and arch["tx_id"] != event_tx_id:
        return False
    archived_at = arch.get("archived_at")
    if type(archived_at) is str and archived_at and archived_at != s.phase_changed_at:
        return False
    if s.rev is not None:
        for dec in s.tx_decisions.hot.values():
            if dec.rev == s.rev.value and dec.op_kind == "cancel" and dec.summary.get("immediate_cancel") is True:
                return False
    return True


def _task_event(
    ev: project.TaskUpsertedEvent,
    layout: project.ProjectLayout,
    pid: str | None,
    m: str,
    *,
    store: _st.DurableStore | None = None,
) -> Any:
    s = ev.snapshot
    if not isinstance(s, project.TaskAggregate) or s.phase not in _TERM:
        return None
    tid, att, cl = s.task_id.value, s.current_attempt, s.active_claim
    raw_arch = _read_last_archive(layout, s.last_archive_ref, store) if (att is None or cl is None) else None
    ev_tx = ev.tx_id.value if getattr(ev, "tx_id", None) is not None else None
    arch = raw_arch if _archive_matches_terminal_task(s, raw_arch, event_tx_id=ev_tx) else None
    arch_aid = arch.get("attempt_id") if isinstance(arch, Mapping) and type(arch.get("attempt_id")) is str else None
    if att is not None:
        aid = att.attempt_id.value
    elif cl is not None:
        aid = cl.attempt_id.value
    elif arch_aid is not None:
        aid = arch_aid
    elif s.phase == "cancelled" and (s.last_archive_ref is not None or s.next_attempt_number > 1):
        aid = f"{tid}-queued-cancel-{s.rev.value}" if s.rev is not None else f"{tid}-queued-cancel"
    else:
        aid = f"{tid}-attempt-{max(1, s.next_attempt_number - 1)}"
    t0 = (att.timestamps.get("running_at") or att.timestamps.get("started_at")) if att else None
    if t0 is None and isinstance(arch, Mapping):
        ts_map = arch.get("timestamps")
        if isinstance(ts_map, Mapping):
            for key in ("running_at", "started_at", "claimed_at"):
                raw_ts = ts_map.get(key)
                if type(raw_ts) is str and raw_ts:
                    t0 = raw_ts
                    break
    dur: int | None = None
    if t0:
        try:
            d = int((kernel.parse_utc_strict(s.phase_changed_at) - kernel.parse_utc_strict(t0)).total_seconds() * 1000)
            dur = d if d >= 0 else None
        except Exception:
            pass
    raw_ec = arch.get("exit_code") if isinstance(arch, Mapping) else None
    exit_code = raw_ec if type(raw_ec) is int else None
    arch_m = arch.get("machine_name") if isinstance(arch, Mapping) and type(arch.get("machine_name")) is str else None
    em = cl.machine_name.value if cl else arch_m
    grp = None if s.group_name is None else s.group_name.value
    args = (tid, aid, s.phase, s.phase_changed_at, pid, str(layout.shared_root), grp, s.name, s.phase_reason)
    return models.TaskLifecycleEvent(*args, exit_code, em, m or em, t0, dur)


def _creation_op_id(group: Any, reader: project.ProjectTruthReader) -> str | None:
    for item in group.member_intervals_hot:
        if item.seq_start == 1:
            return item.op_id.value
    root = getattr(group, "intervals_root", None)
    if root is None:
        return None
    max_pages = getattr(root, "page_count", None)
    if type(max_pages) is not int or max_pages < 1:
        return None
    seen: set[str] = set()
    ref, digest = root.page_ref, root.digest.value
    while ref is not None:
        if ref in seen or len(seen) >= max_pages or not digest:
            return None
        seen.add(ref)
        page = reader.read_group_interval_page(group.name, ref, expected_digest=kernel.Digest(digest))
        for item in page.items:
            if item.seq_start == 1:
                return item.op_id.value
        prev = page.prev_page
        ref, digest = (None, None) if prev is None else (prev.get("page_ref"), prev.get("digest"))
    return None


def _group_settled(
    layout: project.ProjectLayout,
    ev: models.TaskLifecycleEvent,
    pid: str | None,
    grp: str,
    reader: project.ProjectTruthReader | None,
    qstore: ObservationQueryStore | None,
    machine: str,
) -> models.GroupSettlementEvent | None:
    if reader is None or qstore is None:
        return None
    try:
        g = reader.read_group(kernel.GroupName(grp))
        if g is None or g.pending_submission is not None or g.next_seq <= 1:
            return None
        seq, total = g.next_seq, g.next_seq - 1
        op_id = _creation_op_id(g, reader)
        if not op_id:
            return None
        rpid = pid if pid is not None else ev.project_id
        if (layout.notifications_dir / f"{_gkey('feishu', rpid, grp, op_id, seq)}.json").exists():
            return None
        sm = qstore.dashboard_summary(
            total_limit=5, active_limit=0, recent_failed_limit=5, recent_terminal_limit=1, group=grp
        )
        if sm.coverage.state is not CoverageState.VERIFIED:
            return None
        c = sm.phase_counts
        if any(int(v) < 0 or (k not in _TERM and int(v) != 0) for k, v in c.items()):
            return None
        ok, bad, canc = int(c.get("succeeded", 0)), int(c.get("failed", 0)), int(c.get("cancelled", 0))
        retained_total = ok + bad + canc
        if not 0 < retained_total <= total:
            return None
        g2 = reader.read_group(kernel.GroupName(grp))
    except _GUARD:
        raise
    except Exception:
        return None
    if g2 is None or g2.next_seq != seq or g2.pending_submission is not None:
        return None
    hl = tuple((r.task_id, r.name or None) for r in sm.recent_failed_sample[:5])
    proj, disp = ev.project or str(layout.shared_root), machine or (ev.dispatching_machine_name or "")
    head = ("group_settled", rpid, proj, grp, op_id, seq, retained_total, ok, bad, canc)
    return models.GroupSettlementEvent(*head, None, ev.finished_at, disp, hl)


def claim_notification(
    root: Path | project.ProjectLayout, notifier: str, ev: Any, key: str, *, store: _st.DurableStore | None = None
) -> bool:
    """Atomically claim ``notifications/<key>.json`` via ``create_if_absent_json`` (``<= 8192 B``)."""
    if isinstance(ev, models.ProjectReadinessEvent):
        extra = {
            "project_event_id": ev.event_id,
            "event_type": ev.event_type,
            "project_id": ev.project_id,
            "machine_name": ev.machine_name,
            "registration_generation": ev.registration_generation,
            "claimed_at": ev.timestamp,
        }
    elif isinstance(ev, models.GroupSettlementEvent):
        extra = {
            "event_type": ev.event_type,
            "project_id": ev.project_id,
            "group_name": ev.group_name,
            "creation_operation_id": ev.creation_operation_id,
            "settlement_seq": ev.settlement_seq,
            "claimed_at": ev.finished_at,
        }
    else:
        extra = {"task_id": ev.task_id, "attempt_id": ev.attempt_id, "phase": ev.phase, "claimed_at": ev.finished_at}
    path = _layout(root).notifications_dir / f"{key}.json"
    rec = {"notification_key": key, "notifier": notifier, "state": "claimed", **extra}
    try:
        (store or _STORE).create_if_absent_json(path, rec, max_bytes=project.NOTIFICATION_MAX_BYTES, private=False)
    except _st.AlreadyExistsError:
        return False
    return True


def _safe_code(value: Any) -> str:
    return value if isinstance(value, str) and value in _SAFE_CODES else "transport_error"


def _safe_bc(value: Any) -> str | None:
    return value if isinstance(value, str) and _SAFE_BC_RE.fullmatch(value) else None


def _safe_result(extra: Any) -> dict[str, Any]:
    if not isinstance(extra, Mapping):
        return {}
    out: dict[str, Any] = {}
    if type(extra.get("http_status")) is int:
        out["http_status"] = extra["http_status"]
    if (bc := _safe_bc(extra.get("business_code"))) is not None:
        out["business_code"] = bc
    return out


def _finish(
    layout: project.ProjectLayout, key: str, state: str, reason: str, st: _st.DurableStore, extra: Any = None
) -> None:
    p, lim = layout.notifications_dir / f"{key}.json", project.NOTIFICATION_MAX_BYTES
    ts = kernel.format_utc_seconds(datetime.now(timezone.utc))
    try:
        cur = st.read_json_limited(p, max_bytes=lim, record_type="notification_claim")
        doc = {**cur, "state": state, "reason_code": reason, "finished_at": ts, **_safe_result(extra)}
        st.atomic_replace_json(p, doc, max_bytes=lim)
    except _GUARD:
        raise
    except Exception:
        pass


@dataclass(slots=True)
class NotificationHook:
    """Resolve policy, atomically claim dedup slot, fence, and deliver outside all locks."""

    name: str = "notifications"
    registry: Mapping[str, models.Notifier] | None = None
    storage: _st.DurableStore | None = None
    truth_reader: project.ProjectTruthReader | None = None
    query_store: ObservationQueryStore | None = None
    diagnostic_sink: Callable[[str, Mapping[str, Any]], None] | None = None
    environ: Mapping[str, str] | None = None
    machine_name: str = ""

    def _emit(self, etype: str, key: str, out: str, reason: str, **kw: Any) -> None:
        if self.diagnostic_sink is not None:
            meta = {"notifier": "feishu", "notification_key": key, "outcome": out, "reason_code": reason}
            try:
                self.diagnostic_sink(etype, {**meta, **{k: v for k, v in kw.items() if v is not None}})
            except _GUARD:
                raise
            except Exception:
                pass

    def _record_end(
        self,
        layout: project.ProjectLayout,
        st: _st.DurableStore,
        key: str,
        state: str,
        reason: str,
        extra: Any = None,
        **kw: Any,
    ) -> None:
        _finish(layout, key, state, reason, st, extra)
        self._emit(f"notification_{state}", key, state, reason, **kw)

    def _skip(self, layout: project.ProjectLayout, st: _st.DurableStore, ev: Any, key: str, reason: str) -> None:
        if isinstance(ev, models.ProjectReadinessEvent):
            if not claim_notification(layout, "feishu", ev, key, store=st):
                return
            return self._record_end(layout, st, key, "skipped", reason)
        self._emit("notification_skipped", key, "skipped", reason)

    def _route_task(
        self, layout: project.ProjectLayout, ev: models.TaskLifecycleEvent, key: str, pid: str | None, eff: Any
    ) -> tuple[Any, str, str | None, str | None] | None:
        scope = eff.get("events", "all")
        if scope == "failed" and ev.phase != "failed":
            self._emit("notification_skipped", key, "skipped", "filtered_by_event_policy")
            return None
        grp = ev.group_name
        if grp is None and self.truth_reader is not None:
            try:
                agg = self.truth_reader.read_task(kernel.TaskId(ev.task_id))
                grp = None if agg is None or agg.group_name is None else agg.group_name.value
            except _GUARD:
                raise
            except Exception:
                grp = None
        if scope == "group":
            self._emit("notification_skipped", key, "skipped", "filtered_by_event_policy")
            if grp is None:
                return None
            settled = _group_settled(layout, ev, pid, grp, self.truth_reader, self.query_store, self.machine_name)
            if settled is None:
                return None
            tkey = notification_key("feishu", settled)
            if (layout.notifications_dir / f"{tkey}.json").exists():
                self._emit("notification_skipped", tkey, "skipped", "already_claimed")
                return None
            return settled, tkey, grp, None
        want_tail = eff.get("include_failure_tail") and ev.phase == "failed"
        return ev, key, grp, (_read_tail(layout, ev.task_id, ev.attempt_id) if want_tail else None)

    def handle(
        self,
        root: Path | project.ProjectLayout,
        event: Any,
        *,
        runtime_root: Path | None = None,
        project_id: str | None = None,
        delivery_fence: Callable[[], None] | None = None,
    ) -> None:
        layout, st = _layout(root), self.storage or _STORE
        reg = self.registry if self.registry is not None else REGISTRY
        key, is_proj = notification_key("feishu", event), isinstance(event, models.ProjectReadinessEvent)
        if is_proj and (layout.notifications_dir / f"{key}.json").exists():
            return
        fence = delivery_fence if delivery_fence is not None else _fence_ctx.get()
        if not callable(fence):
            return self._emit(
                "notification_failed", key, "failed", "missing_delivery_fence", error_type="delivery_fence"
            )
        rt = runtime_root if runtime_root is not None else _rt_ctx.get()
        pid = project_id if project_id is not None else _pid_ctx.get()
        if rt is None:
            return self._skip(layout, st, event, key, "invalid_config")
        if not (_ns.normalize_runtime_root(rt) / "notifications").exists():
            return self._skip(layout, st, event, key, "disabled") if is_proj else None
        try:
            snap = _ns.resolve_delivery(rt, pid, environ=self.environ, store=st)
            if is_proj:
                _ns.validate_webhook(snap["webhook"])
        except _GUARD:
            raise
        except _ns.NotificationResolutionError as exc:
            if exc.code == "disabled" and not is_proj:
                return None
            return self._skip(layout, st, event, key, exc.code)
        except (OSError, ValueError):
            return self._skip(layout, st, event, key, "invalid_config")
        grp, tail, tev, tkey = None, None, event, key
        if not is_proj and isinstance(event, models.TaskLifecycleEvent):
            routed = self._route_task(layout, event, key, pid, snap)
            if routed is None:
                return
            tev, tkey, grp, tail = routed
        prov = reg.get("feishu")
        if prov is None:
            return self._skip(layout, st, tev, tkey, "unknown_provider")
        if not claim_notification(layout, "feishu", tev, tkey, store=st):
            return self._emit("notification_skipped", tkey, "skipped", "already_claimed")
        self._emit("notification_claimed", tkey, "claimed", "send_claimed")
        stage = "fence"
        try:
            fence()
            stage = "send"
            _st.assert_lock_stack_empty()
            gctx = None if isinstance(tev, models.GroupSettlementEvent) else grp
            with feishu.feishu_delivery_context(group_name=gctx, failure_tail=tail):
                res = prov.send(
                    tev, webhook=snap["webhook"], secret=snap["secret"], timeout_seconds=snap["timeout_seconds"]
                )
        except _GUARD:
            raise
        except models.NotificationTransportError as exc:
            hs = exc.http_status if type(exc.http_status) is int else None
            et = _safe_code(exc.error_type) if exc.error_type is not None else "transport_error"
            self._record_end(
                layout,
                st,
                tkey,
                "failed",
                _safe_code(exc.reason_code),
                http_status=hs,
                business_code=_safe_bc(exc.business_code),
                error_type=et,
            )
        except Exception:
            code, etype = (
                ("delivery_fenced", "delivery_fence") if stage == "fence" else ("network_error", "provider_error")
            )
            self._record_end(layout, st, tkey, "failed", code, error_type=etype)
        else:
            safe = _safe_result(res)
            self._record_end(layout, st, tkey, "sent", "delivered", safe, **safe)


class NotificationEventSink:
    """``ProjectionSink`` triggering at-most-once delivery on ``entered_terminal=True``."""

    def __init__(
        self,
        shared_root: Path | project.ProjectLayout,
        runtime_root: Path,
        *,
        project_id: str | None = None,
        delivery_fence: Callable[[], None] | None = None,
        **hook_kwargs: Any,
    ) -> None:
        self._layout, self._rt, self._pid, self._fence = _layout(shared_root), runtime_root, project_id, delivery_fence
        self._hook = NotificationHook(**hook_kwargs)

    def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
        for ev in events:
            if isinstance(ev, project.TaskUpsertedEvent) and ev.entered_terminal:
                if (
                    payload := _task_event(
                        ev,
                        self._layout,
                        self._pid,
                        self._hook.machine_name,
                        store=self._hook.storage,
                    )
                ) is not None:
                    self._hook.handle(
                        self._layout, payload, runtime_root=self._rt, project_id=self._pid, delivery_fence=self._fence
                    )


class CompositeProjectionSink:
    """Fan out committed events to ``primary`` then ``secondary`` with non-guard fault isolation."""

    def __init__(self, primary: ProjectionSink | None, secondary: ProjectionSink | None) -> None:
        self._primary, self._secondary = primary, secondary

    def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
        for sink in (self._primary, self._secondary):
            if sink is not None:
                try:
                    sink.on_committed_events(events)
                except _GUARD:
                    raise
                except Exception as exc:
                    _LOG.warning(
                        "CompositeProjectionSink isolated %s error: %s", type(sink).__name__, type(exc).__name__
                    )


def test_send(
    runtime_root: Path,
    *,
    project_id: str | None = None,
    shared_root: Path | None = None,
    machine_name: str = "local",
    registry: Mapping[str, models.Notifier] | None = None,
    environ: Mapping[str, str] | None = None,
    store: _st.DurableStore | None = None,
) -> dict[str, Any]:
    """Send one explicit test notification without creating or touching shared dedup claims."""
    snap = _ns.resolve_delivery(runtime_root, project_id, environ=environ, store=store)
    prov = (registry if registry is not None else REGISTRY).get("feishu")
    if prov is None:
        raise _ns.NotificationResolutionError("unknown_provider", "Notification provider 'feishu' is unavailable.")
    ts, proj = kernel.format_utc_seconds(datetime.now(timezone.utc)), "" if shared_root is None else str(shared_root)
    base = ("test-notification", "test-notification-1", "succeeded", ts, project_id, proj)
    ev = models.TaskLifecycleEvent(
        *base, None, "qexp notify test", "explicit_test_send", None, machine_name, machine_name
    )
    _st.assert_lock_stack_empty()
    res = prov.send(ev, webhook=snap["webhook"], secret=snap["secret"], timeout_seconds=snap["timeout_seconds"])
    return {"notifier": "feishu", **res}


def deliver_project_readiness_event(
    shared_root: Path | project.ProjectLayout,
    runtime_root: Path,
    project_id: str,
    event: models.ProjectReadinessEvent,
    delivery_fence: Callable[[], None],
    **hook_kwargs: Any,
) -> None:
    """Deliver one Project readiness notification under ``delivery_fence``."""
    try:
        delivery_fence()
        hook = NotificationHook(**hook_kwargs)
        hook.handle(shared_root, event, runtime_root=runtime_root, project_id=project_id, delivery_fence=delivery_fence)
    except _GUARD:
        raise
    except (OSError, RuntimeError, TypeError, ValueError, OverflowError):
        pass


__all__ = (
    "REGISTRY",
    "CompositeProjectionSink",
    "NotificationEventSink",
    "NotificationHook",
    "claim_notification",
    "deliver_project_readiness_event",
    "notification_delivery_fence",
    "notification_key",
    "notification_runtime",
    "test_send",
)
