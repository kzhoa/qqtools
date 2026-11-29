"""Evidence used by the dispatch regression and borrow latency experiment."""


def verified_borrow(claim, reservations, *, task_id, project_id):
    if not isinstance(claim, dict) or len(reservations) != 1:
        return False
    reservation = reservations[0]
    admission = reservation.get("admission") or {}
    return (
        reservation.get("task_id") == task_id
        and reservation.get("project_id") == project_id
        and isinstance(claim.get("reservation_id"), str)
        and reservation.get("reservation_id") == claim["reservation_id"]
        and admission.get("worker_scheduling_role") == claim.get("worker_scheduling_role") == "borrow"
        and admission.get("admitted_as_borrow") is True
        and claim.get("admitted_as_borrow") is True
    )


def admission_outcome(verified, elapsed):
    if not verified:
        return "unverified"
    return "within" if elapsed <= 30.0 else "late"
