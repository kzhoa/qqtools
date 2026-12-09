"""Retire diagnostic-only memberships while preserving capture and writer fences."""

from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from stat import S_ISREG

from ..runtime.authority_scan import is_path_present
from ..runtime.locks import exclusive
from ..runtime.paths import local_paths
from ..runtime.responsibility import responsibility_root
from ..runtime.responsibility_backfill import LOCAL_BACKFILL_FILE, require_completed_local_backfill
from ..runtime.responsibility_capture import CAPTURE_FILE, capture_cleanup_guard, cleanup_runtime_guard
from ..runtime.responsibility_cleanup import FLAT_EVIDENCE, FencedCleanupIO, evidence_write_guard
from ..runtime.responsibility_completion import (
    COMPLETION_FILE,
    is_source_capture_complete,
    read_capture_completion,
    release_completed_source,
)
from ..runtime.responsibility_evidence import CONTROL_PLANE_FILE, CONTROL_PLANE_ID, is_advisory_control_plane_file
from ..runtime.responsibility_store import Ledger, Unavailable
from .context import MachineRuntime, ProjectBinding
from .recovery_capture import recovery_owner, recovery_source


def _diagnostic_path(root: Path) -> Path:
    return local_paths(root)["authority_diagnostics"] / CONTROL_PLANE_FILE


def _assert_no_conflicting_evidence(root: Path, *, has_diagnostic: bool) -> None:
    paths = local_paths(root)
    lanes = tuple(lane for lane in FLAT_EVIDENCE if lane != "authority_diagnostics" or not has_diagnostic)
    for lane in (*lanes, "termination_decisions", "events"):
        directory = paths[lane]
        if not is_path_present(directory):
            continue
        if directory.resolve() != directory or not directory.is_dir():
            raise Unavailable(f"control-plane membership cannot inspect {lane}")
        name = CONTROL_PLANE_FILE if lane in FLAT_EVIDENCE else CONTROL_PLANE_ID
        if is_path_present(directory / name):
            raise Unavailable(f"control-plane membership conflicts with {lane} evidence")


def retire_advisory_membership(
    runtime: MachineRuntime, binding: ProjectBinding, check_current: Callable[[], None]
) -> int | None:
    """Service one known key under the caller's disabled binding guard.

    Return None when waiting for a writer fence, otherwise the retirement count.
    """
    target = runtime.project_paths(binding.project_id)["root"]
    ledger_root = responsibility_root(target)
    if not is_path_present(ledger_root):
        return 0
    with cleanup_runtime_guard(target):
        check_current()
        ledger = Ledger(ledger_root, io=FencedCleanupIO(check_current))
        entry = ledger.find(CONTROL_PLANE_ID)
    if entry is None and not is_path_present(runtime.migration_path(binding.project_id)):
        return 0
    if entry is not None and entry["payload"] != {"task_id": None, "attempt_number": None}:
        return 0  # Normal Attempt cleanup owns resolved locators.

    source = recovery_source(runtime, binding)
    if entry is None and (source is None or not is_path_present(source / CAPTURE_FILE)):
        return 0
    roots = (target,) if source is None else (target, source)
    with capture_cleanup_guard(*roots, owner_root=target) as can_cleanup, ExitStack() as locks:
        if not can_cleanup:
            raise Unavailable("control-plane membership requires completed and owned writer capture")
        for root in sorted(roots):
            if root.resolve() != root or not root.is_dir():
                raise Unavailable("control-plane membership requires canonical evidence roots")
            if not locks.enter_context(evidence_write_guard(root, CONTROL_PLANE_ID)):
                return None
        for name in ("responsibility-backfill.lock", "responsibility-initialize.lock"):
            if not locks.enter_context(exclusive(target / "locks" / name, blocking=False)):
                return None
        check_current()
        if recovery_source(runtime, binding) != source:
            raise Unavailable("control-plane membership legacy source changed")
        entry = ledger.find(CONTROL_PLANE_ID)
        for path in (
            target / COMPLETION_FILE,
            target / CAPTURE_FILE,
            target / "responsibility-capture-backfill.json",
            target / LOCAL_BACKFILL_FILE,
            *((source / CAPTURE_FILE,) if source is not None else ()),
        ):
            try:
                mode = path.lstat().st_mode
            except FileNotFoundError:
                continue
            if not S_ISREG(mode):
                raise Unavailable(f"control-plane membership requires regular capture metadata: {path.name}")
        proof = read_capture_completion(target)
        if proof is None and (source is not None or is_path_present(target / "responsibility-capture-backfill.json")):
            raise Unavailable("control-plane membership requires completed retained capture")
        if proof is not None and (
            any(proof.get(key) != value for key, value in recovery_owner(runtime, binding).items())
            or proof["legacy_source"] != (str(source) if source else None)
        ):
            raise Unavailable("control-plane membership requires this binding's capture completion")
        has_retained_source = (
            source is not None
            and proof is not None
            and is_path_present(source / CAPTURE_FILE)
            and is_source_capture_complete(source, target)
        )
        if entry is None:
            # Replay an interruption after member retirement and before source release.
            should_release = (
                has_retained_source
                and any(is_advisory_control_plane_file(root, _diagnostic_path(root)) for root in roots)
                and not ledger.has_members()
            )
            retired = 0
        else:
            if entry["payload"] != {"task_id": None, "attempt_number": None}:
                return 0
            recorded_source = entry.get("legacy_source")
            if recorded_source is not None and (not has_retained_source or recorded_source != str(source)):
                raise Unavailable("control-plane membership has no matching completed retained source")
            recorded_root = target if recorded_source is None else source
            if not is_advisory_control_plane_file(recorded_root, _diagnostic_path(recorded_root)):
                raise Unavailable("control-plane membership lacks a recognized diagnostic in its recorded root")
            if entry.get("captured_writers") or entry.get("writer_capture_incomplete") or "cleanup_receipt" in entry:
                raise Unavailable("control-plane membership retains a writer or cleanup proof")
            if proof is None:
                require_completed_local_backfill(target)
            for root in roots:
                _assert_no_conflicting_evidence(root, has_diagnostic=(root == recorded_root))
            check_current()
            generation = ledger.handoff(CONTROL_PLANE_ID, entry["generation"])
            check_current()
            retired = int(ledger.retire(CONTROL_PLANE_ID, generation))
            should_release = has_retained_source and not ledger.has_members()
    if should_release:
        check_current()
        release_completed_source(target)
    return retired
