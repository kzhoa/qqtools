"""Live Idle Job decision fences. Never persist or reuse an authorization."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from socket import socket

from ..runtime.locks import exclusive
from ..runtime.paths import machine_runtime_paths
from ..runtime.resources.idle_job import idle_job_guard
from .idle_launch_permit import send_idle_launch_permit
from .launch_handoff_state import LaunchHandoffState


class IdleDecisionRejected(RuntimeError):
    """A covered fence could not authorize the current Idle Job decision."""


@dataclass(frozen=True, slots=True)
class IdlePermitTarget:
    """The exact live preparation and demand revision checked under admission."""

    preparation: object
    endpoint: socket
    instance_id: str
    demand_revision: int
    ready_until: float


@dataclass(frozen=True, slots=True)
class IdlePermitAuthorization:
    """One delivery attempt within the issuing decision's local fence scope."""

    _authorization: IdleAuthorization
    _target: IdlePermitTarget
    _expires_at: float

    def deliver(self, preparation: object, endpoint: socket | None, instance_id: str, demand_revision: int) -> None:
        """Consume the authorization before checking identity or sending."""
        self._authorization._consume_permit(self)
        target = self._target
        if (
            preparation is not target.preparation
            or endpoint is not target.endpoint
            or instance_id != target.instance_id
            or type(demand_revision) is not int
            or demand_revision != target.demand_revision
            or not time.monotonic() < self._expires_at
        ):
            raise IdleDecisionRejected("demand_census_unknown")
        send_idle_launch_permit(target.endpoint, target.instance_id, self._expires_at, target.demand_revision)


@dataclass(slots=True)
class _AuthorizationUse:
    entered: bool = False
    local_active: bool = False
    attempted: bool = False
    permit: IdlePermitAuthorization | None = None


@dataclass(frozen=True, slots=True)
class IdleAuthorization:
    """Local handoff revision and deadline, scoped to a single supervisor turn."""

    deadline: float
    handoff_revision: int | None
    _use: _AuthorizationUse = field(default_factory=_AuthorizationUse, init=False, repr=False, compare=False)

    @contextmanager
    def local_fences(
        self, admission: ExitStack, root: Path, handoffs: object, last_revision: int | None
    ) -> Iterator[None]:
        """The caller retains admission through publication after local fences close."""
        use = self._use
        if use.entered:
            raise IdleDecisionRejected("demand_census_unknown")
        use.entered = True
        self._check_deadline(self.deadline)
        expected_revision = self.handoff_revision
        with ExitStack() as machine_admission:
            with ExitStack() as local:
                if not local.enter_context(exclusive(machine_runtime_paths(root)["config_lock"], blocking=False)):
                    raise IdleDecisionRejected("demand_census_unknown")
                if expected_revision is not None:
                    if not isinstance(handoffs, LaunchHandoffState) or not local.enter_context(
                        handoffs.read_guard(blocking=False)
                    ):
                        raise IdleDecisionRejected("launch_handoff_pending")
                if not machine_admission.enter_context(idle_job_guard(root, blocking=False)):
                    raise IdleDecisionRejected("demand_census_unknown")
                if expected_revision is not None:
                    revision, pending = handoffs.snapshot()
                    if pending or revision != expected_revision or last_revision not in (None, revision):
                        raise IdleDecisionRejected("launch_handoff_pending")
                self._check_deadline(self.deadline)
                use.local_active = True
                try:
                    yield
                finally:
                    use.local_active = False
                    use.permit = None
            admission.enter_context(machine_admission.pop_all())

    def authorize_local(
        self,
        *,
        ready_until: float | None = None,
        permit_target: IdlePermitTarget | None = None,
    ) -> IdlePermitAuthorization | None:
        """Check local readiness once within the admission scope."""
        use = self._use
        if not use.local_active or use.attempted:
            raise IdleDecisionRejected("demand_census_unknown")
        use.attempted = True
        expiry = self.deadline
        for readiness in (ready_until, permit_target.ready_until if permit_target is not None else None):
            if readiness is not None:
                self._check_deadline(readiness)
                expiry = min(expiry, readiness)
        self._check_deadline(expiry)
        if permit_target is None:
            return None
        permit = IdlePermitAuthorization(self, permit_target, expiry)
        use.permit = permit
        return permit

    @staticmethod
    def _check_deadline(deadline: float) -> None:
        if not time.monotonic() < deadline:
            raise IdleDecisionRejected("demand_census_unknown")

    def _consume_permit(self, permit: IdlePermitAuthorization) -> None:
        use = self._use
        if not use.local_active or use.permit is not permit:
            raise IdleDecisionRejected("demand_census_unknown")
        use.permit = None
