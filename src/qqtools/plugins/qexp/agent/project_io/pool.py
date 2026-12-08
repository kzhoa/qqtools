"""Machine-local subprocesses and sequenced packet transport for Project I/O."""

from __future__ import annotations

import array
import fcntl
import json
import os
import socket
import subprocess
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from ...runtime.work_budget import RuntimeDiagnostics
from .protocol import PROJECT_IO_CAPACITY, ProjectIOProcess, ProjectIOResult
from .transport import ProjectIOProtocolError


@dataclass(eq=False)
class ProjectIOWorker:
    child: subprocess.Popen[bytes]
    channel: socket.socket
    epoch: str
    request_id: str | None = None
    process: ProjectIOProcess | None = None
    previous_result: ProjectIOResult | None = None
    ack_deadline: float | None = None

    @property
    def closed(self) -> bool:
        return self.channel.fileno() < 0

    def dispatch(self, request_id: str, flags: list[str], guard: socket.socket | None) -> None:
        packet = json.dumps({"request_id": request_id, "flags": flags}, separators=(",", ":")).encode("ascii")
        ancillary = (
            [] if guard is None else [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [guard.fileno()]))]
        )
        if self.channel.sendmsg([packet], ancillary) != len(packet):
            raise ProjectIOProtocolError("incomplete Project I/O worker dispatch packet.")

    def acknowledged(self, request_id: str, *, peek: bool = False) -> bool | None:
        """Return None while waiting, or False for EOF or an invalid packet."""
        expected = request_id.encode("ascii")
        try:
            received, _, flags, _ = self.channel.recvmsg(len(expected), 0, socket.MSG_PEEK if peek else 0)
        except BlockingIOError:
            return None
        except OSError:
            return False
        return received == expected and not flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC)


class ProjectIOWorkerPool:
    """Keep owned children until exit, including children whose channels were closed."""

    def __init__(self, slot_directory: Path) -> None:
        self.slot_directory = slot_directory
        self.workers: list[ProjectIOWorker] = []

    @contextmanager
    def _slots(self, *, create: bool = False) -> Iterator[tuple[list[int], list[tuple[int, str] | None]]]:
        free = []
        occupied = []
        with ExitStack() as slots:
            for index in range(PROJECT_IO_CAPACITY):
                flags = os.O_RDWR | os.O_NOFOLLOW
                if create:
                    flags |= os.O_CREAT
                try:
                    fd = os.open(self.slot_directory / f"worker-slot-{index}.lock", flags, 0o600)
                except FileNotFoundError:
                    if create:
                        raise
                    continue
                slots.callback(os.close, fd)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    identity = os.pread(fd, 64, 0).decode("ascii", errors="replace").split()
                    occupied.append(
                        (int(identity[0]), identity[1])
                        if len(identity) == 2 and identity[0].isascii() and identity[0].isdigit()
                        else None
                    )
                else:
                    free.append(fd)
            yield free, occupied

    def untracked_slots(
        self,
        epoch: str,
        request_ids: set[str],
        processes: dict[str, ProjectIOProcess],
    ) -> int:
        known = {process.pid for process in processes.values()}
        known.update(worker.child.pid for worker in self.workers if worker.request_id in request_ids)
        closed = {worker.child.pid for worker in self.workers if worker.closed}
        with self._slots() as (_, occupied):
            return sum(
                identity is None or (identity[0] not in known and (identity[1] != epoch or identity[0] in closed))
                for identity in occupied
            )

    def spawn(
        self, root: Path, epoch: str, diagnostics: RuntimeDiagnostics, processes: dict[str, ProjectIOProcess]
    ) -> ProjectIOWorker | None:
        # A child stuck importing can outlive its controller. Hold a machine-local
        # slot from before exec until the child's final exit.
        with self._slots(create=True) as (free, occupied):
            slotted_pids = {identity[0] for identity in occupied if identity is not None}
            # Outgoing one-shot children have durable process records without slot locks.
            unslotted = sum(process.pid not in slotted_pids for process in processes.values())
            if len(free) <= unslotted:
                return None
            fd = free[0]
            os.ftruncate(fd, 0)
            worker = self._spawn_in_slot(root, epoch, diagnostics, fd)
            try:
                identity = f"{worker.child.pid} {epoch}".encode("ascii")
                if os.pwrite(fd, identity, 0) != len(identity):
                    raise OSError("incomplete Project I/O slot identity")
            except BaseException:
                worker.channel.close()
                raise
            return worker

    def _spawn_in_slot(self, root: Path, epoch: str, diagnostics: RuntimeDiagnostics, slot: int) -> ProjectIOWorker:
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            with child:
                parent.setblocking(False)
                descriptor = child.fileno()
                with diagnostics.measure("project_io.start.popen"):
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "qqtools.plugins.qexp.agent.project_io_worker",
                            "--runtime-root",
                            str(root),
                            "--pool-fd",
                            str(descriptor),
                            "--slot-fd",
                            str(slot),
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                        pass_fds=(descriptor, slot),
                    )
                worker = ProjectIOWorker(process, parent, epoch)
                self.workers.append(worker)
        except BaseException:
            parent.close()
            raise
        return worker

    def reap(self) -> None:
        for worker in tuple(self.workers):
            if worker.child.poll() is not None:
                worker.channel.close()
                self.workers.remove(worker)

    def idle(self) -> ProjectIOWorker | None:
        return next((worker for worker in self.workers if worker.request_id is None and not worker.closed), None)

    def find(self, request_id: str) -> ProjectIOWorker | None:
        return next((worker for worker in self.workers if worker.request_id == request_id), None)

    def release(self, worker: ProjectIOWorker) -> None:
        if self.idle() is not None:
            worker.channel.close()
        worker.request_id = None
        worker.process = None
        worker.previous_result = None
        worker.ack_deadline = None
