"""Machine-local authorization deadlines, scope and one-shot permit delivery."""

from contextlib import ExitStack, nullcontext
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.agent import idle_job_authorization as authorization


@pytest.mark.parametrize(
    ("now", "ready_until", "accepted"),
    [(10, 11, False), (9, 9, False), (9, 10, True), (10, None, False), (9, None, True)],
)
def test_local_authorization_expires_at_earlier_deadline(tmp_path, monkeypatch, now, ready_until, accepted):
    clock = [0.0]
    monkeypatch.setattr(authorization, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    decision = authorization.IdleAuthorization(deadline=10, handoff_revision=None)
    with ExitStack() as admission:
        with decision.local_fences(admission, tmp_path, None, None):
            clock[0] = now
            with nullcontext() if accepted else pytest.raises(authorization.IdleDecisionRejected):
                decision.authorize_local(ready_until=ready_until)
            clock[0] = 1
            with pytest.raises(authorization.IdleDecisionRejected):
                decision.authorize_local()
        with pytest.raises(authorization.IdleDecisionRejected), decision.local_fences(admission, tmp_path, None, None):
            pytest.fail("re-entered a spent authorization")


def test_failed_handoff_check_releases_admission_before_caller_cleanup(tmp_path):
    handoffs = authorization.LaunchHandoffState()
    handoffs["project", "attempt"] = object()
    decision = authorization.IdleAuthorization(authorization.time.monotonic() + 2, 0)
    with ExitStack() as admission:
        with (
            pytest.raises(authorization.IdleDecisionRejected, match="launch_handoff_pending"),
            decision.local_fences(admission, tmp_path, handoffs, None),
        ):
            pytest.fail("pending launch accepted")
        with authorization.idle_job_guard(tmp_path, blocking=False) as acquired:
            assert acquired


@pytest.mark.parametrize(
    "mode", ["deliver", "expired", "scope", "revision", "identity", "endpoint", "instance", "uncertain"]
)
def test_permit_is_bound_to_scope_identity_and_first_attempt(tmp_path, monkeypatch, mode):
    from qqtools.plugins.qexp.agent import idle_launch_permit
    from qqtools.plugins.qexp.agent.idle_job_effects import PreparedIdleJob

    clock = [8.0]
    timer = SimpleNamespace(monotonic=lambda: clock[0])
    monkeypatch.setattr(authorization, "time", timer)
    monkeypatch.setattr(idle_launch_permit, "time", timer)
    sender, receiver = idle_launch_permit.create_idle_launch_permit()
    attempts = []
    send = authorization.send_idle_launch_permit

    def send_once(*args):
        attempts.append(args)
        send(*args)
        if mode == "uncertain":
            raise OSError("lost acknowledgement")

    monkeypatch.setattr(authorization, "send_idle_launch_permit", send_once)
    with sender, receiver, ExitStack() as admission:
        prepared = PreparedIdleJob({"instance_id": "job"}, {}, tmp_path, "key", 0, 9.0, endpoint=sender, ready=True)
        target = authorization.IdlePermitTarget(prepared, sender, "job", 2, 9.0)
        decision = authorization.IdleAuthorization(10.0, None)
        with decision.local_fences(admission, tmp_path, None, None):
            permit = decision.authorize_local(permit_target=target)
            assert permit is not None
            clock[0] = 9.0 if mode == "expired" else 8.9
            if mode in {"identity", "endpoint", "instance"}:
                with pytest.raises(authorization.IdleDecisionRejected):
                    permit.deliver(
                        object() if mode == "identity" else prepared,
                        receiver if mode == "endpoint" else sender,
                        "other" if mode == "instance" else "job",
                        2,
                    )
            if mode != "scope":
                expected = OSError if mode == "uncertain" else authorization.IdleDecisionRejected
                with nullcontext() if mode == "deliver" else pytest.raises(expected):
                    prepared.deliver_permit(permit, 3 if mode == "revision" else 2)
                with pytest.raises(authorization.IdleDecisionRejected):
                    permit.deliver(prepared, sender, "job", 2)
        if mode == "scope":
            with pytest.raises(authorization.IdleDecisionRejected):
                prepared.deliver_permit(permit, 2)
        assert prepared.endpoint is None
        assert prepared.permit_sent == (mode == "deliver")
        assert len(attempts) == int(mode in {"deliver", "uncertain"})
        if attempts:
            assert idle_launch_permit.poll_idle_launch_permit(receiver, "job") == (9.0, 2)
        assert receiver.recv(128) == b""
