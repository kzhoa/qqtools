"""Single-writer Idle Job controller driving ``execution.idle_guardian``."""

from __future__ import annotations

import os
import secrets
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Final, Literal

from .. import execution as _ex
from .. import kernel as _k
from .. import machine as _m
from .. import storage as _s
from .._pkg import module_path
from ..machine.gpu_policy import IMPLICIT_AUTO_GPU_POLICY_FINGERPRINT, IMPLICIT_AUTO_GPU_POLICY_REVISION
from . import local_lanes as _ll
from . import local_probes as _lp
from . import state as _st

IDLE_LOG_RETENTION_LIMIT: Final[int] = 5
IDLE_STATUS_SCHEMA_VERSION: Final[int] = 2
IDLE_JOB_STATUS_V1_VERSION: Final[int] = 1
DEFAULT_IDLE_BACKOFF_BASE_SECONDS: Final[float] = 5.0
DEFAULT_IDLE_BACKOFF_MAX_SECONDS: Final[float] = 300.0
DEFAULT_GO_PERMIT_TTL_SECONDS: Final[float] = 10.0
DEFAULT_KILL_DRAIN_GRACE_SECONDS: Final[float] = 1.0
_POLL_MASK: Final[int] = select.POLLIN | select.POLLHUP | select.POLLERR
_GUARDIAN_MOD: Final[str] = module_path("execution.idle_guardian")
_PREEMPT_OK: Final[frozenset[str]] = frozenset({"signal_term", "signal_int", "parent_died"})
_UNSTARTED_OK: Final[frozenset[str]] = frozenset(
    {"revoked_before_go", "go_eof", "signal_term", "signal_int", "deadline_expired_before_go"}
)
_RECEIPT_ERRORS = (FileNotFoundError, _s.StorageError, OSError, _k.ValidationError)

ControllerPhase = Literal[
    "disabled", "waiting", "preparing", "spawning", "armed", "running", "stopping", "backoff", "blocked"
]
TrainingSignal = Literal["busy", "quiet", "unknown"]


def _agent_reason(code: str) -> _k.ReasonRef:
    return _k.ReasonRef("agent", code)


def _require_int(value: object, min_value: int = 0) -> int:
    return _k.require_strict_int(value, "int", min_value=min_value)


def _format_utc(timestamp: float) -> str:
    return _k.format_utc_seconds(datetime.fromtimestamp(timestamp, tz=timezone.utc))


def _parse_utc_epoch(raw: str) -> float | None:
    with suppress(_k.ValidationError):
        return _k.parse_utc_strict(raw).timestamp()
    return None


def _sanitize_token(raw: str, fallback: str) -> str:
    cleaned = "".join(ch if ch.isascii() and (ch.isalnum() or ch in "._-") else "_" for ch in raw)
    return (cleaned[:128].strip("._-") or fallback)[:128]


@dataclass(slots=True)
class _Run:
    idle_id: _m.IdleInstanceId
    rev: _k.Revision | None = None
    lease: _m.PreemptibleLease | None = None
    cfg: _m.IdleJobConfig | None = None
    prep: _m.PreemptiblePrepareRequest | None = None
    go_dl: float | None = None
    started_at: str | None = None
    ready_pi: _k.ProcessIdentity | None = None
    pend_started: _ex.IdleCommandStartedMessage | None = None
    proc: subprocess.Popen[bytes] | None = None
    ready_fd: int | None = None
    ready_buf: bytearray | None = None
    go_gate: _ll.PreemptibleGoGate | None = None
    go_sent: bool = False
    sealed: bool = False
    activate_sent: bool = False
    adopted: bool = False
    stopping: bool = False
    stopped_by_controller: bool = False
    stop_saved: bool = False
    term_sent: bool = False
    stop_reason: _k.ReasonRef | None = None
    stop_dl: float | None = None
    kill_dl: float | None = None
    rel_meta: tuple[float | None, str | None, str] | None = None


@dataclass(frozen=True, slots=True)
class IdleControllerState:
    """Immutable view of ``IdleController`` state for orchestration and tests."""

    phase: ControllerPhase
    reason: str
    idle_instance_id: _m.IdleInstanceId | None
    lease_rev: _k.Revision | None
    resolved_gpu_ids: tuple[int, ...]
    idle_since_mono: float | None
    idle_elapsed_seconds: float
    next_retry_mono: float | None
    next_retry_at_utc: str | None
    failure_count: int
    last_exit_reason: str | None
    last_status_seq: int
    active_process_identity: _k.ProcessIdentity | None
    adopted_on_cold_start: bool
    command_started_at: str | None
    blocked_error: str | None


class IdleController:
    """Single-writer controller managing Idle Job quiescence, ``idle_guardian``, and preemptible leases."""

    def __init__(
        self,
        paths: _m.MachinePaths,
        ledger: _m.CapacityLedger,
        commit_lane: _ll.LocalCommitLane,
        *,
        runtime_id: _k.RuntimeId,
        instance_id: _k.InstanceId,
        executor_epoch: _k.Epoch,
        registry_revision: _k.Revision,
        host_id: _k.HostId,
        boot_id: _k.BootId,
        pid_ns: int,
        pid: int,
        start_ticks: int,
        startup_sequence: int,
        handoff_check: Callable[[], _m.HandoffFenceSnapshot | None],
        runtime_generation: int = 1,
        agent_mode: str = "daemon",
        agent_config_revision: _k.Revision = _k.Revision(1),
        capabilities: _k.PrincipalCapabilities = _k.PrincipalCapabilities.MUTATE_CAPACITY,
        telemetry_writer: _ll.TelemetryWriter | None = None,
        guardian_command_prefix: tuple[str, ...] | None = None,
        go_permit_ttl_s: float = DEFAULT_GO_PERMIT_TTL_SECONDS,
        backoff_base_s: float = DEFAULT_IDLE_BACKOFF_BASE_SECONDS,
        backoff_max_s: float = DEFAULT_IDLE_BACKOFF_MAX_SECONDS,
        retention_limit: int = IDLE_LOG_RETENTION_LIMIT,
        clock_mono: Callable[[], float] = time.monotonic,
        clock_wall: Callable[[], float] = time.time,
    ) -> None:
        self._paths = paths
        self._ledger = ledger
        self._lane = commit_lane
        self._rid = runtime_id
        self._iid = instance_id
        self._boot_id = boot_id
        self._rgen = _require_int(runtime_generation, 1)
        self._epoch = executor_epoch
        self._reg_rev = registry_revision
        self._pid = _require_int(pid, 1)
        self._startup_seq = _require_int(startup_sequence, 1)
        self._mode = agent_mode
        self._acfg_rev = agent_config_revision
        self._caps = capabilities
        self._handoff = handoff_check
        self._writer = telemetry_writer
        self._gprefix = tuple(guardian_command_prefix or (sys.executable, "-m", _GUARDIAN_MOD))
        self._go_ttl = _k.require_finite_float(go_permit_ttl_s, "go_ttl", min_value=0.1)
        self._bbase = _k.require_finite_float(backoff_base_s, "bbase", min_value=0.01)
        self._bmax = _k.require_finite_float(backoff_max_s, "bmax", min_value=self._bbase)
        self._keep = _require_int(retention_limit, 1)
        self._mono = clock_mono
        self._wall = clock_wall
        self._store = _s.DurableStore()
        self._last_mono = clock_mono()
        self._owner = _m.LeaseOwnerIdentity(
            host_id=host_id.value,
            boot_id=boot_id,
            pid_ns=_require_int(pid_ns, 1),
            pid=self._pid,
            start_ticks=_require_int(start_ticks),
        )
        self._cold_done = False
        self._run: _Run | None = None
        self._drev = _k.Revision(0)
        self._last_retry: _m.PreemptibleRetryReceipt | None = None
        self._orphans: list[_Run] = []
        self._pend: tuple[_k.OperationId, _st.IdleCommitKey] | None = None
        self._retiring_pend: tuple[_k.OperationId, _st.IdleCommitKey, _k.InstanceId, _k.Epoch, _k.Revision] | None = (
            None
        )
        self._retiring_rel: (
            tuple[
                _k.OperationId,
                _st.IdleCommitKey,
                _k.InstanceId,
                _k.Epoch,
                _k.Revision,
                tuple[float | None, str | None, str] | None,
            ]
            | None
        ) = None
        self._idle_since: float | None = None
        self._retry_mono: float | None = None
        self._last_reset: dict[str, object] | None = None
        self._last_stop: dict[str, object] | None = None
        self._ddetail: dict[str, object] | None = None
        self._pub_key: tuple[object, ...] | None = None
        self._retry_utc: str | None = None
        self._last_exit: str | None = None
        self._blocked: str | None = None
        self._fails = 0
        self._lseq = 0
        self._seq = 0
        self._reason = "disabled"
        self._phase: ControllerPhase = "disabled"

    @property
    def ledger(self) -> _m.CapacityLedger:
        """Return the ``CapacityLedger`` bound to this controller."""
        return self._ledger

    def has_pending_commit(self) -> bool:
        """Return True while a local commit operation for the idle lease is in flight."""
        return self._pend is not None or self._retiring_pend is not None or self._retiring_rel is not None

    def poll_fds(self) -> tuple[tuple[int, int], ...]:
        if self._run is not None and self._run.ready_fd is not None:
            return ((self._run.ready_fd, _POLL_MASK),)
        return ()

    def set_telemetry_writer(self, writer: _ll.TelemetryWriter | None) -> None:
        """Attach or replace the non-blocking ``TelemetryWriter`` for ``idle-job/status.json``."""
        self._writer = writer

    def has_active_lease(self) -> bool:
        return self._run is not None

    def state(self) -> IdleControllerState:
        run = self._run
        elapsed = max(0.0, self._last_mono - self._idle_since) if self._idle_since is not None else 0.0
        if run is None:
            resolved_gpus: tuple[int, ...] = ()
            active_pi: _k.ProcessIdentity | None = None
        else:
            if run.lease is not None:
                resolved_gpus = run.lease.resolved_gpu_ids
                active_pi = run.lease.process_identity
            else:
                resolved_gpus = run.prep.resolved_gpu_ids if run.prep is not None else ()
                active_pi = run.ready_pi
        return IdleControllerState(
            phase=self._phase,
            reason=self._reason,
            idle_instance_id=run.idle_id if run is not None else None,
            lease_rev=run.rev if run is not None else None,
            resolved_gpu_ids=resolved_gpus,
            idle_since_mono=self._idle_since,
            idle_elapsed_seconds=elapsed,
            next_retry_mono=self._retry_mono,
            next_retry_at_utc=self._retry_utc,
            failure_count=self._fails,
            last_exit_reason=self._last_exit,
            last_status_seq=self._seq,
            active_process_identity=active_pi,
            adopted_on_cold_start=bool(run is not None and run.adopted),
            command_started_at=run.started_at if run is not None else None,
            blocked_error=self._blocked,
        )

    def request_preemption(
        self, reason: _k.ReasonRef | str = "agent:training_demand", *, now_mono: float | None = None
    ) -> None:
        del now_mono
        reason_ref = reason if type(reason) is _k.ReasonRef else _agent_reason(str(reason).split(":", 1)[-1])
        self._latch(reason_ref, by_controller=True)

    def active_stop_deadline_mono(self) -> float | None:
        return None if self._run is None else self._run.stop_dl

    def begin_shutdown(self, *, now_mono: float | None = None) -> None:
        self.request_preemption(_agent_reason("daemon_shutdown"), now_mono=now_mono)
        run = self._run
        if run is None:
            return
        self._drain_pipe(run)
        proc_identity = (run.lease.process_identity if run.lease is not None else None) or run.ready_pi
        if proc_identity is not None or run.proc is not None:
            self._drain_proc(run, proc_identity, reap=True)
        if run.lease is not None and run.rev is not None and not run.stop_saved and run.lease.phase != "STOPPING":
            self._submit(
                _ll.LocalCommitOp.request_preemptible_stop(
                    run.idle_id,
                    reason=run.stop_reason or _agent_reason("daemon_shutdown"),
                    requester="idle_controller",
                    grace_deadline_mono=run.stop_dl,
                    grace_deadline_boot_id=self._boot_id,
                    capabilities=self._caps,
                ),
                admit=False,
            )

    def _close_fds(self, *fds: int) -> None:
        for fd in fds:
            with suppress(OSError):
                os.close(fd)

    @staticmethod
    def _tok(raw: str, fallback: str) -> str:
        return _sanitize_token(raw, fallback)

    def close(self) -> None:
        run = self._run
        if run is not None:
            self._revoke(run, close=True)
            if run.ready_fd is not None:
                self._close_fds(run.ready_fd)
                run.ready_fd = None
        self._orphans = [orphan for orphan in self._orphans if not self._drain_proc(orphan, orphan.ready_pi, reap=True)]

    def _revoke(self, run: _Run, *, close: bool = False) -> None:
        if run.go_gate is not None:
            if run.go_gate.try_revoke() == "definitely_unsent":
                run.sealed = True
            if close:
                run.go_gate.close()
                run.go_gate = None

    def _clear(self) -> None:
        self.close()
        self._run = None
        self._idle_since = None

    def _stop_timeout_for(self, run: _Run) -> float:
        if run.lease is not None:
            return run.lease.stop_timeout_seconds
        if run.cfg is not None:
            return float(run.cfg.stop_timeout_seconds)
        return 10.0

    def _latch(self, reason: _k.ReasonRef, by_controller: bool) -> None:
        run = self._run
        if run is None:
            return
        self._revoke(run)
        if run.go_gate is None and run.proc is None and not (run.adopted or run.go_sent):
            run.sealed = True
        if not run.stopping:
            stop_timeout = self._stop_timeout_for(run)
            run.stopping = True
            if by_controller:
                run.stopped_by_controller = True
            run.stop_reason = reason
            if run.stop_dl is None:
                run.stop_dl = self._mono() + stop_timeout

    def _slot_err(self, obs: _m.PreemptibleLeaseObservation) -> str | None:
        slot = obs.slot
        if not obs.present or not obs.valid or slot is None:
            return "preemptible_lease_corrupt" if obs.present else "ownership_unverified"
        if obs.matches_bound_generation is not True:
            return "ownership_unverified" if obs.matches_bound_generation is None else "foreign_ownership"
        if (slot.runtime_id, slot.runtime_generation) != (self._rid, self._rgen):
            return "foreign_ownership"
        return None

    def _sync(self, slot: _m.PreemptibleLeaseSlot) -> None:
        self._drev = slot.demand_revision
        self._last_retry = slot.retry_receipt
        run = self._run
        if run is not None:
            run.rev = slot.record_rev
            run.lease = slot.lease
            if slot.lease is not None and slot.lease.phase == "STOPPING":
                run.stop_saved = True

    def _drain_proc(self, run: _Run, proc_identity: _k.ProcessIdentity | None, *, reap: bool = False) -> bool:
        if proc_identity is not None:
            verdict = _ex.probe_process_group(proc_identity).verdict
            if verdict is not _ex.ProbeVerdict.ALIVE:
                return verdict is _ex.ProbeVerdict.ABSENT and (
                    not reap or run.proc is None or run.proc.poll() is not None
                )
        elif run.proc is None or run.proc.poll() is not None:
            return True

        now_mono = self._mono()
        term_already_sent = run.term_sent
        stop_timeout = self._stop_timeout_for(run)
        escalate_kill = (
            run.stop_dl is not None and now_mono >= run.stop_dl and (run.kill_dl is None or now_mono >= run.kill_dl)
        )
        if not term_already_sent or escalate_kill:
            sig = signal.SIGKILL if term_already_sent else signal.SIGTERM
            with suppress(OSError):
                if proc_identity is not None:
                    _s.os_env.signal_process_group(proc_identity.process_group_id, sig)
                elif run.proc is not None:
                    os.kill(run.proc.pid, sig)
            run.term_sent = True
            if run.stop_dl is None:
                run.stop_dl = now_mono + stop_timeout
            if term_already_sent:
                run.kill_dl = now_mono + DEFAULT_KILL_DRAIN_GRACE_SECONDS
        return False

    def _retire_released_run(
        self,
        slot: _m.PreemptibleLeaseSlot,
        rel_meta: tuple[float | None, str | None, str] | None,
        run: _Run | None,
    ) -> None:
        self._sync(slot)
        if rel_meta is not None:
            self._retry_mono, self._retry_utc, self._last_exit = rel_meta
        retry_receipt = slot.retry_receipt
        if retry_receipt is not None:
            self._fails = retry_receipt.failure_count
            if retry_receipt.outcome == "succeeded":
                self._retry_mono = None
                self._retry_utc = None
            elif retry_receipt.outcome == "failed" and retry_receipt.exit_code is not None and rel_meta is None:
                self._last_exit = f"exit_code_{retry_receipt.exit_code}"
            elif rel_meta is None:
                self._last_exit = retry_receipt.outcome
            next_retry_str = (
                retry_receipt.next_retry_at if retry_receipt.outcome in ("failed", "unstarted_sealed") else None
            )
            if rel_meta is None and next_retry_str is not None:
                retry_ts = _parse_utc_epoch(next_retry_str)
                wall = self._wall()
                if retry_ts is not None and retry_ts > wall:
                    self._retry_mono = self._last_mono + (retry_ts - wall)
                    self._retry_utc = next_retry_str
        stop_code = run.stop_reason.code if run is not None and run.stop_reason is not None else "released"
        released_id = (
            run.idle_id.value
            if run is not None
            else (retry_receipt.idle_instance_id.value if retry_receipt is not None else "released")
        )
        self._last_stop = {
            "check": _sanitize_token(stop_code, "released"),
            "instance_id": released_id,
            "stopped_at": _format_utc(self._wall()),
        }
        self._blocked = None
        self._retiring_rel = None
        if run is not None:
            self._clear()
        self.prune_completed_instance_dirs()

    def _reload_slot(
        self,
        *,
        need_lease: bool = False,
        err: str | None = None,
        rel_meta: tuple[float | None, str | None, str] | None = None,
    ) -> None:
        obs = self._ledger.observe_preemptible_lease_readonly()
        run = self._run
        slot_err = self._slot_err(obs)
        lease = obs.slot.lease if obs.slot is not None else None
        if slot_err is not None or (run is not None and lease is not None and lease.idle_instance_id != run.idle_id):
            if run is not None and (run.proc is not None or run.ready_pi is not None):
                self._orphans.append(run)
            self._clear()
            self._blocked = slot_err or "foreign_lease_instance"
        elif (
            obs.slot is not None
            and lease is None
            and run is not None
            and obs.slot.retry_receipt is not None
            and obs.slot.retry_receipt.idle_instance_id == run.idle_id
        ):
            self._retire_released_run(obs.slot, rel_meta or run.rel_meta, run)
        elif obs.slot is not None and (not need_lease or lease is not None):
            self._sync(obs.slot)
        elif err is not None:
            self._blocked = err

    def _submit(self, op: _ll.LocalCommitOp, *, admit: bool) -> bool:
        run = self._run
        if run is None or self._pend is not None:
            return False
        commit_key = _st.IdleCommitKey(run.idle_id)
        op_id = _k.OperationId(f"idle-{secrets.token_hex(8)}")
        expected_rev = None if run.rev is None else _k.ExpectedRevision(run.rev)
        now_mono = self._mono()
        if admit:
            ok = self._lane.admit_new_work(
                commit_key,
                expected_rev,
                op_id=op_id,
                owner_instance_id=self._iid,
                executor_epoch=self._epoch,
                registry_revision=self._reg_rev,
                binding_key=None,
                op=op,
                now_mono=now_mono,
            ).enqueued
        else:
            ok = self._lane.submit(
                commit_key,
                expected_rev,
                op_id=op_id,
                owner_instance_id=self._iid,
                executor_epoch=self._epoch,
                registry_revision=self._reg_rev,
                binding_key=None,
                op=op,
                now_mono=now_mono,
            )
        self._pend = (op_id, commit_key) if ok else None
        return ok

    def _drain_pipe(self, run: _Run) -> None:
        fd = run.ready_fd
        if fd is None:
            return
        if run.ready_buf is None:
            run.ready_buf = bytearray()
        buf = run.ready_buf
        while True:
            try:
                chunk = os.read(fd, 4_096)
            except BlockingIOError:
                return
            except OSError:
                chunk = b""
            if not chunk:
                self._close_fds(fd)
                run.ready_fd = None
                return
            buf.extend(chunk)
            while (newline_idx := buf.find(b"\n")) >= 0:
                raw_line = bytes(buf[:newline_idx])
                del buf[: newline_idx + 1]
                with suppress(_s.StrictJsonError, _s.RecordSizeError, _k.ValidationError):
                    obj = _s.decode_strict_json_object(raw_line, max_bytes=4_096, record_type="idle_message")
                    msg_kind = obj.get("kind")
                    if msg_kind == "ready" and set(obj) == {"kind", "process_identity"}:
                        if run.ready_pi is None:
                            run.ready_pi = _k.ProcessIdentity.from_mapping(
                                obj["process_identity"],
                                field_name="process_identity",
                            )
                    elif msg_kind == "command_started" and run.pend_started is None and len(obj) == 4:
                        if {"child_pid", "child_start_ticks", "started_at"} <= obj.keys():
                            child_pid = _require_int(obj["child_pid"], 1)
                            child_start_ticks = _require_int(obj["child_start_ticks"], 1)
                            started_at = str(obj["started_at"])
                            run.pend_started = _ex.IdleCommandStartedMessage(
                                child_pid=child_pid,
                                child_start_ticks=child_start_ticks,
                                started_at=started_at,
                            )
                            run.started_at = started_at

    def _spawn(self, run: _Run, cfg: _m.IdleJobConfig) -> bool:
        inst_dir = self._paths.idle_job_instance_dir(run.idle_id)
        _s.ensure_directory(inst_dir, mode=0o755)
        working_dir = cfg.working_directory or os.fspath(inst_dir)
        go_deadline = self._mono() + self._go_ttl
        ready_r, ready_w = os.pipe2(os.O_CLOEXEC)
        go_r, go_w = os.pipe2(os.O_CLOEXEC)
        os.set_blocking(ready_r, False)
        os.set_inheritable(ready_r, False)
        os.set_inheritable(go_w, False)
        stop_timeout_str = f"{float(cfg.stop_timeout_seconds):.6f}"
        resolved_gpus = (
            run.lease.resolved_gpu_ids
            if run.lease is not None
            else (run.prep.resolved_gpu_ids if run.prep is not None else ())
        )
        argv = [
            *self._gprefix,
            "--instance-dir",
            os.fspath(inst_dir),
            "--working-directory",
            working_dir,
            "--expected-parent-pid",
            str(self._pid),
            "--ready-fd",
            str(ready_w),
            "--go-fd",
            str(go_r),
            "--go-deadline-mono",
            f"{go_deadline:.6f}",
            "--stop-timeout-seconds",
            stop_timeout_str,
            "--",
            *cfg.command_argv,
        ]
        child_env: dict[str, str] | None = None
        if resolved_gpus:
            child_env = dict(os.environ)
            child_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in resolved_gpus)
        try:
            proc = subprocess.Popen(
                argv,
                cwd=working_dir,
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                pass_fds=(ready_w, go_r),
            )
        except OSError:
            self._close_fds(ready_r, go_w)
            run.sealed = True
            self._latch(_agent_reason("guardian_spawn_failed"), by_controller=False)
            return False
        finally:
            self._close_fds(ready_w, go_r)
        run.proc = proc
        run.ready_fd = ready_r
        run.ready_buf = bytearray()
        run.go_gate = _ll.PreemptibleGoGate(go_w)
        run.go_dl = go_deadline
        run.sealed = False
        run.activate_sent = False
        return True

    def _build_exit(
        self,
        run: _Run,
        lease: _m.PreemptibleLease,
        receipt: _ex.IdleExitReceipt | None,
        observed_at: str,
        wall: float,
        mono: float,
    ) -> tuple[dict[str, object], _m.PreemptibleRetryReceipt, float | None, str]:
        proc_identity = lease.process_identity
        origin_phase = lease.stop.origin_phase if lease.stop is not None else lease.phase
        witnessed = lease.phase == "RUNNING" or origin_phase == "RUNNING" or lease.command_started_at is not None
        intentional = run.stopped_by_controller or (
            lease.stop is not None and lease.stop.requester != "idle_controller"
        )
        kind = "unknown"
        exit_code: int | None = None
        reason_text: str | None = None
        fail_count = self._fails
        retry_mono: float | None = None
        retry_utc: str | None = None
        should_backoff = False
        outcome_type: Any = "unknown"
        term_reason = receipt.termination_reason if receipt is not None else self._reason

        if (
            proc_identity is not None
            and receipt is not None
            and receipt.command_started
            and (receipt.exit_code is not None or receipt.signal is not None)
        ):
            kind = "exited"
            exit_code = receipt.exit_code if receipt.exit_code is not None else 128 + int(receipt.signal or 0)
            outcome_type = "succeeded" if exit_code == 0 else "failed"
            summary = term_reason if exit_code == 0 else f"exit_code_{exit_code}"
            if outcome_type == "succeeded" or (intentional and term_reason in _PREEMPT_OK):
                fail_count = 0
                should_backoff = False
            else:
                fail_count += 1
                should_backoff = True
        else:
            unstarted = not witnessed and (
                proc_identity is None or (receipt is not None and not receipt.command_started)
            )
            kind = "unstarted_sealed" if unstarted else "unknown"
            fallback_reason = self._reason if unstarted else "exit_outcome_unknown"
            cleaned_reason = "".join(ch for ch in (term_reason or fallback_reason).strip() if 32 <= ord(ch) != 127)
            reason_text = cleaned_reason.encode()[:256].decode("utf-8", "ignore") or fallback_reason
            outcome_type = kind
            summary = reason_text
            if unstarted and intentional and (proc_identity is None or reason_text in _UNSTARTED_OK):
                should_backoff = False
            else:
                fail_count += 1
                should_backoff = unstarted

        if should_backoff:
            delay = min(self._bmax, self._bbase * (2 ** min(max(fail_count - 1, 0), 20)))
            retry_mono = mono + delay
            retry_utc = _format_utc(wall + delay)

        doc: dict[str, object] = {
            "schema_version": 2,
            "idle_instance_id": lease.idle_instance_id.value,
            "kind": kind,
            "runtime_id": self._rid.value,
            "pgid_absent_verified": True,
            "observed_at": observed_at,
        }
        if proc_identity is not None:
            doc["process_group_id"] = proc_identity.process_group_id
            doc["process_group_start_ticks"] = proc_identity.process_group_start_ticks
        if kind == "exited":
            doc["exit_code"] = exit_code
        else:
            doc["reason"] = reason_text or kind
        if kind == "unstarted_sealed" or (kind == "unknown" and proc_identity is None):
            doc["sender_sealed"] = True

        digest = _k.Digest(_s.canonical_json_digest(doc))
        retry_receipt = _m.PreemptibleRetryReceipt(
            idle_instance_id=lease.idle_instance_id,
            outcome=outcome_type,
            exit_code=exit_code,
            exited_at=observed_at,
            failure_count=fail_count,
            next_retry_at=retry_utc,
            boot_id=self._boot_id,
            terminal_receipt_digest=digest,
        )
        return doc, retry_receipt, retry_mono, summary

    def _adopt(self, idle_read: _lp.IdleReadSnapshot | None, now: float, wall: float) -> None:
        self._cold_done = True
        cached_obs = idle_read.lease_observation if idle_read is not None and not idle_read.timed_out else None
        obs = cached_obs if cached_obs is not None else self._ledger.observe_preemptible_lease_readonly()
        slot_err = self._slot_err(obs)
        if slot_err is not None or obs.slot is None:
            self._blocked = slot_err if obs.present else None
            return
        slot = obs.slot
        self._drev = slot.demand_revision
        self._last_retry = slot.retry_receipt
        retry_receipt = slot.retry_receipt
        if retry_receipt is not None:
            self._fails = retry_receipt.failure_count
            if retry_receipt.outcome == "failed" and retry_receipt.exit_code is not None:
                self._last_exit = f"exit_code_{retry_receipt.exit_code}"
            else:
                self._last_exit = retry_receipt.outcome
            next_retry_str = (
                retry_receipt.next_retry_at if retry_receipt.outcome in ("failed", "unstarted_sealed") else None
            )
            if next_retry_str is not None:
                retry_ts = _parse_utc_epoch(next_retry_str)
                if retry_ts is not None and retry_ts > wall:
                    self._retry_mono = now + (retry_ts - wall)
                    self._retry_utc = next_retry_str
        lease = slot.lease
        if lease is not None:
            stop_info = lease.stop
            valid_deadline = (
                stop_info is not None
                and stop_info.grace_deadline_boot_id == self._boot_id
                and stop_info.grace_deadline_mono is not None
            )
            deadline = (
                stop_info.grace_deadline_mono
                if valid_deadline and stop_info is not None
                else self._mono() + lease.stop_timeout_seconds
            )
            self._run = _Run(
                idle_id=lease.idle_instance_id,
                rev=slot.record_rev,
                lease=lease,
                started_at=lease.command_started_at,
                adopted=True,
                stopping=True,
                stopped_by_controller=True,
                sealed=lease.process_identity is None,
                stop_saved=lease.phase == "STOPPING",
                stop_reason=_agent_reason("cold_start_lease_takeover"),
                stop_dl=deadline,
            )

    def ingest_completion(self, comp: _ll.LocalCommitCompletion) -> bool:
        if type(comp.commit_key) is not _st.IdleCommitKey:
            return False
        got_retiring = (
            comp.op_id,
            comp.commit_key,
            comp.owner_instance_id,
            comp.executor_epoch,
            comp.registry_revision,
        )
        retiring_rel = getattr(self, "_retiring_rel", None)
        if retiring_rel is not None and got_retiring == retiring_rel[:5]:
            rel_meta = retiring_rel[5]
            self._retiring_rel = None
            if (
                comp.kind is _st.LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE
                and isinstance(comp.payload, _m.PreemptibleTransitionCommitted)
                and comp.payload.operation == "release"
            ):
                run_match = (
                    self._run
                    if self._run is not None and self._run.idle_id == comp.commit_key.idle_instance_id
                    else None
                )
                if self._run is None or run_match is not None:
                    self._retire_released_run(comp.payload.slot, rel_meta, run_match)
            return True
        if self._retiring_pend is not None and got_retiring == self._retiring_pend:
            self._retiring_pend = None
            if (
                comp.kind is _st.LocalCommitKind.BEGIN_PREEMPTIBLE_LEASE
                and isinstance(comp.payload, _m.PreemptiblePrepareCommitted)
                and comp.payload.slot.lease is not None
                and comp.payload.slot.lease.phase == "PREPARING"
                and self._run is None
                and self._pend is None
            ):
                slot = comp.payload.slot
                lease = slot.lease
                if (
                    lease.owner_instance_id == self._iid
                    and slot.runtime_generation == self._rgen
                    and lease.idle_instance_id == comp.commit_key.idle_instance_id
                ):
                    self._drev = slot.demand_revision
                    self._last_retry = slot.retry_receipt
                    self._run = _Run(
                        idle_id=lease.idle_instance_id,
                        rev=slot.record_rev,
                        lease=lease,
                        started_at=lease.command_started_at,
                        adopted=False,
                        stopping=True,
                        stopped_by_controller=True,
                        sealed=lease.process_identity is None,
                        stop_saved=False,
                        stop_reason=_agent_reason("generation_changed"),
                        stop_dl=self._mono() + lease.stop_timeout_seconds,
                    )
            return True
        got = ((comp.op_id, comp.commit_key), comp.owner_instance_id, comp.executor_epoch, comp.registry_revision)
        if self._pend is None or got != (self._pend, self._iid, self._epoch, self._reg_rev):
            return True
        self._pend = None
        run = self._run
        if run is None:
            return True

        payload = comp.payload
        kind = comp.kind
        if comp.outcome == "busy_yield":
            if kind is _st.LocalCommitKind.ACTIVATE_PREEMPTIBLE_LEASE_AND_SEND:
                if run.stopping:
                    self._revoke(run, close=True)
                else:
                    run.activate_sent = False
            elif kind is _st.LocalCommitKind.BEGIN_PREEMPTIBLE_LEASE:
                self._clear()
        elif kind is _st.LocalCommitKind.BEGIN_PREEMPTIBLE_LEASE:
            if not isinstance(payload, _m.PreemptiblePrepareCommitted):
                self._clear()
                return True
            self._sync(payload.slot)
            if not run.stopping and run.cfg is not None:
                self._spawn(run, run.cfg)
            else:
                run.sealed = True
        elif kind is _st.LocalCommitKind.ACTIVATE_PREEMPTIBLE_LEASE_AND_SEND:
            run.go_gate = None
            if isinstance(payload, _m.PreemptibleActivated):
                self._sync(payload.slot)
                run.go_sent = True
                run.sealed = False
            else:
                is_rejected = isinstance(payload, _m.PreemptibleActivateRejected)
                if is_rejected and payload.slot is not None:
                    self._sync(payload.slot)
                definitely_unsent = is_rejected and payload.send_status == "definitely_unsent"
                if definitely_unsent:
                    run.sealed = True
                    run.go_sent = False
                else:
                    run.go_sent = True
                    if is_rejected:
                        run.sealed = False
                self._latch(_agent_reason("activate_rejected" if is_rejected else "activate_error"), by_controller=True)
        elif kind is _st.LocalCommitKind.CONFIRM_PREEMPTIBLE_LEASE_RUNNING:
            run.pend_started = None
            if isinstance(payload, _m.PreemptibleTransitionCommitted) and payload.operation == "confirm":
                self._sync(payload.slot)
            elif isinstance(payload, _m.PreemptibleTransitionRejected) and payload.operation == "confirm":
                self._latch(payload.reason, by_controller=True)
        elif kind is _st.LocalCommitKind.REQUEST_PREEMPTIBLE_STOP:
            if isinstance(payload, _m.PreemptibleTransitionCommitted) and payload.operation == "stop":
                self._sync(payload.slot)
                run.stop_saved = True
            else:
                self._reload_slot()
        elif kind is _st.LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE:
            rel_meta = run.rel_meta
            run.rel_meta = None
            if isinstance(payload, _m.PreemptibleTransitionRejected) and payload.operation == "release":
                self._reload_slot(need_lease=True, err=payload.detail, rel_meta=rel_meta)
            elif isinstance(payload, _m.PreemptibleTransitionCommitted) and payload.operation == "release":
                self._retire_released_run(payload.slot, rel_meta, run)
        return True

    def _drive_active(
        self,
        run: _Run,
        signal_state: TrainingSignal,
        cfg: _m.IdleJobConfig | None,
        gpu: _lp.GpuProbeSnapshot | None,
        admission_allowed: bool,
        now: float,
        wall: float,
    ) -> None:
        self._drain_pipe(run)
        exit_rc = run.proc.poll() if run.proc is not None else None
        if exit_rc is not None:
            self._drain_pipe(run)
            if not run.go_sent and run.ready_fd is None:
                run.sealed = True

        if not run.stopping:
            preempt_reason: str | None = None
            selected_gpus = (
                run.lease.resolved_gpu_ids
                if run.lease is not None
                else (run.prep.resolved_gpu_ids if run.prep is not None else ())
            )
            if signal_state == "busy":
                preempt_reason = "training_demand"
            elif signal_state == "unknown":
                preempt_reason = "unknown_demand"
            elif self._mode != "daemon" or cfg is None or not cfg.enabled:
                preempt_reason = "config_disabled"
            elif run.cfg is not None and cfg is not None and cfg.config_digest != run.cfg.config_digest:
                preempt_reason = "config_changed"
            elif selected_gpus and (
                gpu is None or gpu.is_unknown or gpu.gpu_view is None or gpu.gpu_view.visible_gpu_ids is None
            ):
                preempt_reason = "gpu_policy_unknown"
            elif selected_gpus and not (
                set(selected_gpus) <= (set(gpu.gpu_view.visible_gpu_ids) - set(gpu.gpu_view.draining_gpu_ids))
            ):
                preempt_reason = "gpu_policy_changed"

            if preempt_reason is not None or exit_rc is not None:
                self._latch(
                    _agent_reason(preempt_reason or "guardian_exited"), by_controller=preempt_reason is not None
                )

        if self._pend is not None:
            if run.stopping:
                self._phase = "stopping"
                self._reason = run.stop_reason.code if run.stop_reason is not None else "stopping"
            elif run.lease is None:
                self._phase = "preparing"
                self._reason = "preparing"
            else:
                lease_phase = run.lease.phase.lower()
                self._phase = lease_phase  # type: ignore[assignment]
                self._reason = lease_phase
            return

        if run.stopping:
            self._drive_stop(run, now=now, wall=wall)
            return

        lease = run.lease
        if lease is None or run.rev is None:
            return

        if lease.phase == "PREPARING":
            if run.proc is None:
                self._latch(_agent_reason("preparing_orphaned"), by_controller=True)
                return
            if run.ready_pi is not None and run.go_gate is not None and not run.activate_sent:
                now_mono = self._mono()
                prep = run.prep
                if not admission_allowed or (run.go_dl is not None and now_mono >= run.go_dl) or prep is None:
                    reason_code = "admission_degraded" if not admission_allowed else "go_permit_expired"
                    self._latch(_agent_reason(reason_code), by_controller=True)
                    return
                req = _m.PreemptibleActivateRequest(
                    idle_instance_id=run.idle_id,
                    owner_instance_id=self._iid,
                    runtime_id=self._rid,
                    runtime_generation=self._rgen,
                    expected_record_rev=_k.ExpectedRevision(run.rev),
                    owner_identity=self._owner,
                    process_identity=run.ready_pi,
                    resolved_gpu_ids=lease.resolved_gpu_ids,
                    idle_config_revision=prep.idle_config_revision,
                    agent_config_revision=prep.agent_config_revision,
                    gpu_policy_revision=prep.gpu_policy_revision,
                    gpu_policy_fingerprint=prep.gpu_policy_fingerprint,
                    config_digest=prep.config_digest,
                    handoff_membership_rev=prep.handoff_membership_rev,
                    expires_mono=run.go_dl or (now_mono + self._go_ttl),
                    expected_demand_revision=self._drev,
                )
                visible_gpus = gpu.visible_gpu_ids if gpu is not None and gpu.gpu_view is not None else None
                op = _ll.LocalCommitOp.activate_preemptible_lease_and_send(
                    req,
                    capabilities=self._caps,
                    handoff_check=self._handoff,
                    send_go=run.go_gate,
                    visible_gpu_ids=visible_gpus,
                )
                if self._submit(op, admit=True):
                    run.activate_sent = True
                else:
                    self._latch(_agent_reason("admission_degraded"), by_controller=True)
            self._phase = "spawning"
            self._reason = "awaiting_guardian_ready" if run.ready_pi is None else "awaiting_go_commit"
        elif lease.phase == "ARMED":
            if run.pend_started is not None:
                pending_started = run.pend_started
                witness_digest = _k.Digest(_s.canonical_json_digest(pending_started.to_dict()))
                op = _ll.LocalCommitOp.confirm_preemptible_lease_running(
                    run.idle_id,
                    expected_record_rev=_k.ExpectedRevision(run.rev),
                    command_started_at=pending_started.started_at,
                    command_witness_digest=witness_digest,
                    capabilities=self._caps,
                )
                self._submit(op, admit=False)
            self._phase = "armed"
            self._reason = "awaiting_command_started"
        else:
            self._phase = "running"
            self._reason = "running"

    def _drive_stop(self, run: _Run, *, now: float, wall: float) -> None:
        self._phase = "stopping"
        self._reason = run.stop_reason.code if run.stop_reason is not None else "stopping"
        lease = run.lease
        if lease is None or run.rev is None:
            return
        if not run.stop_saved and lease.phase != "STOPPING":
            op = _ll.LocalCommitOp.request_preemptible_stop(
                run.idle_id,
                reason=run.stop_reason or _agent_reason("stop_requested"),
                requester="idle_controller",
                grace_deadline_mono=run.stop_dl,
                grace_deadline_boot_id=self._boot_id,
                capabilities=self._caps,
            )
            self._submit(op, admit=False)
        elif self._drain_proc(run, lease.process_identity or run.ready_pi, reap=True):
            proc_done = run.proc is None or run.proc.poll() is not None
            if proc_done and (lease.process_identity is not None or run.sealed):
                receipt: _ex.IdleExitReceipt | None = None
                with suppress(*_RECEIPT_ERRORS):
                    receipt = _ex.read_exit_receipt(
                        self._paths.idle_job_exit_receipt_file(run.idle_id),
                        storage=self._store,
                    )
                doc, retry_receipt, retry_mono, summary = self._build_exit(
                    run, lease, receipt, _format_utc(wall), wall, now
                )
                run.rel_meta = (retry_mono, retry_receipt.next_retry_at, summary)
                op = _ll.LocalCommitOp.release_preemptible_lease(
                    run.idle_id,
                    expected_record_rev=_k.ExpectedRevision(run.rev),
                    exit_receipt=doc,
                    retry_receipt=retry_receipt,
                    capabilities=self._caps,
                )
                if not self._submit(op, admit=False):
                    run.rel_meta = None

    def _try_begin(self, cfg: _m.IdleJobConfig, gpu: _lp.GpuProbeSnapshot) -> None:
        gpu_view = gpu.gpu_view
        if gpu_view is None or gpu_view.visible_gpu_ids is None:
            self._phase = "waiting"
            self._reason = "gpu_policy_unknown"
            return
        if gpu_view.revision is not None and gpu_view.policy_fingerprint is not None:
            policy_rev = gpu_view.revision
            policy_fp = gpu_view.policy_fingerprint
        elif (
            gpu_view.revision is None
            and gpu_view.policy_fingerprint is None
            and gpu_view.source in ("discovery", "environment")
        ):
            policy_rev = IMPLICIT_AUTO_GPU_POLICY_REVISION
            policy_fp = IMPLICIT_AUTO_GPU_POLICY_FINGERPRINT
        else:
            self._phase = "waiting"
            self._reason = "gpu_policy_unknown"
            return
        visible_gpus = gpu_view.visible_gpu_ids
        draining_gpus = gpu_view.draining_gpu_ids
        resolved_gpus = _m.resolve_preemptible_gpu_ids(
            cfg.gpu_ids,
            visible_gpu_ids=visible_gpus,
            draining_gpu_ids=draining_gpus,
        )
        if resolved_gpus is None:
            self._phase = "waiting"
            self._reason = "gpu_reserved"
            return
        handoff = self._handoff()
        obs = self._ledger.observe_preemptible_lease_readonly()
        handoff_blocked = type(handoff) is not _m.HandoffFenceSnapshot or bool(handoff.pending_count)
        if handoff_blocked or self._slot_err(obs) is not None or obs.slot is None or obs.slot.lease is not None:
            self._phase = "waiting"
            self._reason = "preparing"
            return
        idle_id = _m.IdleInstanceId(f"idle-{secrets.token_hex(8)}")
        self._drev = obs.slot.demand_revision
        req = _m.PreemptiblePrepareRequest(
            idle_instance_id=idle_id,
            owner_instance_id=self._iid,
            owner_identity=self._owner,
            runtime_generation=self._rgen,
            resolved_gpu_ids=resolved_gpus,
            idle_config_revision=cfg.revision,
            agent_config_revision=self._acfg_rev,
            gpu_policy_revision=policy_rev,
            gpu_policy_fingerprint=policy_fp,
            expected_demand_revision=obs.slot.demand_revision,
            handoff_membership_rev=handoff.membership_rev,
            config_digest=cfg.config_digest,
            stop_timeout_seconds=float(cfg.stop_timeout_seconds),
        )
        self._run = _Run(idle_id=idle_id, rev=obs.slot.record_rev, lease=None, cfg=cfg, prep=req)
        op = _ll.LocalCommitOp.begin_preemptible_lease(
            req,
            capabilities=self._caps,
            handoff_check=self._handoff,
            visible_gpu_ids=visible_gpus,
        )
        enqueued = self._submit(op, admit=True)
        if not enqueued:
            self._clear()
        self._phase = "preparing" if enqueued else "waiting"
        self._reason = "preparing"

    def tick(
        self,
        *,
        training_signal: TrainingSignal,
        config: _m.IdleJobConfig | None,
        gpu_probe: _lp.GpuProbeSnapshot | None,
        idle_read: _lp.IdleReadSnapshot | None = None,
        agent_config_revision: _k.Revision | None = None,
        agent_mode: str | None = None,
        executor_epoch: _k.Epoch | None = None,
        registry_revision: _k.Revision | None = None,
        demand_detail: Mapping[str, object] | None = None,
        admission_allowed: bool = True,
        now_mono: float | None = None,
        now_wall: float | None = None,
    ) -> IdleControllerState:
        now = self._mono() if now_mono is None else _k.require_finite_float(now_mono, "now_mono", min_value=0.0)
        wall = self._wall() if now_wall is None else _k.require_finite_float(now_wall, "now_wall", min_value=0.0)
        self._last_mono = now
        self._orphans = [orphan for orphan in self._orphans if not self._drain_proc(orphan, orphan.ready_pi, reap=True)]
        if agent_config_revision is not None:
            self._acfg_rev = agent_config_revision
        if agent_mode is not None:
            self._mode = agent_mode

        prev_epoch, prev_reg_rev = self._epoch, self._reg_rev
        next_epoch = executor_epoch or self._epoch
        next_reg_rev = registry_revision or self._reg_rev
        generation_advanced = (next_epoch, next_reg_rev) != (self._epoch, self._reg_rev)
        self._epoch = next_epoch
        self._reg_rev = next_reg_rev
        if generation_advanced and self._pend is not None:
            pend = self._pend
            prev_run = self._run
            self._pend = None
            prev_rel_meta: tuple[float | None, str | None, str] | None = None
            if prev_run is not None and prev_run.lease is None and prev_run.prep is not None:
                self._retiring_pend = (pend[0], pend[1], self._iid, prev_epoch, prev_reg_rev)
            elif prev_run is not None and prev_run.rel_meta is not None:
                prev_rel_meta = prev_run.rel_meta
                prev_run.rel_meta = None
                self._retiring_rel = (pend[0], pend[1], self._iid, prev_epoch, prev_reg_rev, prev_rel_meta)
            self._reload_slot(rel_meta=prev_rel_meta)
            run = self._run
            if run is not None and run.lease is None:
                self._clear()
            elif run is not None and run.lease is not None and run.lease.phase == "PREPARING":
                self._retiring_pend = None
                self._latch(_agent_reason("generation_changed"), by_controller=True)

        if not self._cold_done:
            self._adopt(idle_read, now, wall)

        if training_signal != "unknown" or demand_detail is None:
            self._ddetail = None
        else:
            code = str(demand_detail.get("code", ""))
            prev = self._ddetail
            since = prev["since"] if prev is not None and prev.get("code") == code else _format_utc(wall)
            raw_projects = demand_detail.get("projects", ())
            projects = list(raw_projects) if isinstance(raw_projects, Iterable) else []
            detail: dict[str, object] = {
                "code": code,
                "agent_instance_id": self._iid.value,
                "observed_at": _format_utc(wall),
                "since": since,
                "project_count": demand_detail.get("project_count"),
                "projects": projects,
            }
            if "reason" in demand_detail:
                detail["reason"] = demand_detail["reason"]
            self._ddetail = detail

        if self._retry_mono is not None and now >= self._retry_mono:
            self._retry_mono = None
            self._retry_utc = None

        reset_reason: str | None = None
        if self._run is not None:
            self._drive_active(self._run, training_signal, config, gpu_probe, admission_allowed, now, wall)
        elif self._retiring_pend is not None:
            self._phase = "waiting"
            self._reason = "preparing"
        elif self._blocked or (self._last_retry is not None and self._last_retry.outcome == "unknown"):
            self._phase = "blocked"
            self._reason = self._blocked or "exit_outcome_unknown"
        elif self._mode != "daemon" or config is None or not config.enabled:
            self._phase = "disabled"
            self._reason = "disabled"
            reset_reason = "config_disabled"
        elif self._retry_mono is not None and now < self._retry_mono:
            self._phase = "backoff"
            self._reason = "backoff"
            reset_reason = "backoff"
        elif training_signal != "quiet" or gpu_probe is None or gpu_probe.is_unknown or gpu_probe.gpu_view is None:
            reset_reason = {"busy": "busy", "unknown": "unknown_demand"}.get(training_signal, "gpu_policy_unknown")
            self._phase = "waiting"
            self._reason = reset_reason
        elif not admission_allowed:
            self._phase = "waiting"
            self._reason = "preparing"
        else:
            self._retry_mono = None
            self._retry_utc = None
            if self._idle_since is None:
                self._idle_since = now
            if now - self._idle_since >= float(config.idle_delay_seconds):
                self._try_begin(config, gpu_probe)
            else:
                self._phase = "waiting"
                self._reason = "idle_delay"

        if reset_reason is not None and self._idle_since is not None:
            elapsed = max(0.0, now - self._idle_since)
            self._idle_since = None
            self._last_reset = {
                "check": _sanitize_token(reset_reason, "reset"),
                "elapsed_seconds": elapsed,
                "reset_at": _format_utc(wall),
            }
        self._publish(config, now, wall)
        return self.state()

    def prune_completed_instance_dirs(self) -> tuple[str, ...]:
        inst_dir = self._paths.idle_job_instances_dir
        active_id = self._run.idle_id.value if self._run is not None else None
        removed: list[str] = []
        with suppress(FileNotFoundError, NotADirectoryError, _s.StorageError, OSError):
            with _s.open_directory_nofollow(inst_dir) as dir_fd, os.scandir(dir_fd) as entries:
                candidates: list[tuple[int, str]] = []
                for entry in entries:
                    with suppress(OSError):
                        if entry.name != active_id and not entry.is_symlink() and entry.is_dir(follow_symlinks=False):
                            candidates.append((entry.stat(follow_symlinks=False).st_mtime_ns, entry.name))
                candidates.sort(reverse=True)
                for _, dir_name in candidates[self._keep :]:
                    with suppress(OSError):
                        sub_fd = os.open(
                            dir_name,
                            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                            dir_fd=dir_fd,
                        )
                        try:
                            with os.scandir(sub_fd) as sub_entries:
                                children = [
                                    (child.name, child.is_symlink() or not child.is_file(follow_symlinks=False))
                                    for child in sub_entries
                                ]
                            if not any(is_invalid for _, is_invalid in children):
                                for child_name, _ in children:
                                    inode = os.lstat(child_name, dir_fd=sub_fd).st_ino
                                    with suppress(FileNotFoundError):
                                        if os.lstat(child_name, dir_fd=sub_fd).st_ino == inode:
                                            os.unlink(child_name, dir_fd=sub_fd)
                                os.rmdir(dir_name, dir_fd=dir_fd)
                                removed.append(dir_name)
                        finally:
                            os.close(sub_fd)
            if removed:
                _s.fsync_directory(inst_dir)
        return tuple(removed)

    def _publish(self, cfg: _m.IdleJobConfig | None, now: float, wall: float) -> None:
        if self._writer is None:
            return
        run = self._run
        phase = self._phase
        v1_state = "waiting" if phase in ("preparing", "spawning") else ("running" if phase == "armed" else phase)
        reset_at = (self._last_reset or {}).get("reset_at")
        stopped_at = (self._last_stop or {}).get("stopped_at")
        demand_code = (self._ddetail or {}).get("code")
        if run is None:
            resolved_gpus: tuple[int, ...] = ()
        elif run.lease is not None:
            resolved_gpus = run.lease.resolved_gpu_ids
        elif run.prep is not None:
            resolved_gpus = run.prep.resolved_gpu_ids
        else:
            resolved_gpus = ()

        publish_key: tuple[object, ...] = (
            v1_state,
            self._reason,
            run.idle_id.value if run is not None else None,
            resolved_gpus,
            run.started_at if run is not None else None,
            self._fails,
            self._last_exit,
            self._retry_utc,
            reset_at,
            stopped_at,
            demand_code,
        )
        if publish_key == self._pub_key or self._lseq >= 999_999_999:
            return
        self._lseq += 1
        seq = _ll.compose_monotonic_status_seq(self._startup_seq, self._lseq)
        if run is None:
            proc_identity: _k.ProcessIdentity | None = None
            log_path: str | None = None
        else:
            proc_identity = run.lease.process_identity if run.lease is not None else run.ready_pi
            log_path = os.fspath(self._paths.idle_job_instance_dir(run.idle_id) / "command.log")
        next_retry_epoch = _parse_utc_epoch(self._retry_utc) if self._retry_utc is not None else None

        inner: dict[str, object] = {
            "version": 1,
            "state": v1_state,
            "reason": self._reason,
            "failure_count": self._fails,
            "configured_gpu_ids": list(cfg.gpu_ids) if cfg is not None else None,
            "resolved_gpu_ids": list(resolved_gpus) or None,
            "process": proc_identity.to_mapping() if proc_identity is not None else None,
            "started_at": run.started_at if run is not None else None,
            "log_path": log_path,
            "last_exit_reason": self._last_exit,
            "next_retry_at": next_retry_epoch,
            "runtime_id": self._rid.value,
            "config_revision": cfg.revision.value if cfg is not None else None,
            "supervision_active": run is not None,
        }
        elapsed = max(0.0, now - self._idle_since) if self._idle_since is not None else 0.0
        envelope: dict[str, object] = {
            "schema_version": 2,
            "startup_sequence": self._startup_seq,
            "sample_seq": seq,
            "instance_id": self._iid.value,
            "runtime_id": self._rid.value,
            "published_at": _format_utc(wall),
            "idle_job_status": inner,
            "idle_job_interval_detail": {
                "idle_elapsed_seconds": elapsed,
                "last_reset": self._last_reset,
                "last_stop": self._last_stop,
            },
        }
        if self._ddetail is not None and v1_state in {"waiting", "stopping"} and self._reason == "unknown_demand":
            envelope["idle_job_demand_detail"] = self._ddetail
        self._writer.publish_coalesced("idle_status", seq, envelope)
        self._seq = seq
        self._pub_key = publish_key


__all__ = (
    "DEFAULT_GO_PERMIT_TTL_SECONDS",
    "DEFAULT_IDLE_BACKOFF_BASE_SECONDS",
    "DEFAULT_IDLE_BACKOFF_MAX_SECONDS",
    "DEFAULT_KILL_DRAIN_GRACE_SECONDS",
    "IDLE_JOB_STATUS_V1_VERSION",
    "IDLE_LOG_RETENTION_LIMIT",
    "IDLE_STATUS_SCHEMA_VERSION",
    "ControllerPhase",
    "IdleController",
    "IdleControllerState",
    "TrainingSignal",
)
