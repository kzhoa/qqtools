"""Unit tests for L4.4 ``app.commands`` foundation (models, context, manifest)."""

from __future__ import annotations

import ast
import json
import os
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.app.commands import (
    MAX_MANIFEST_BYTES,
    PHASE_HANDLES,
    SHARED_ROOT_ENV,
    AmbiguousTargetError,
    BatchMutationItem,
    BatchMutationResult,
    ConfigUpdateResult,
    DownResult,
    DrainResult,
    FrozenTaskTarget,
    MountQualificationCommandResult,
    MultiWaitResult,
    OperationalError,
    ProjectResolution,
    RemediationStep,
    SubmissionCommandResult,
    TargetCandidate,
    TimeoutCommandError,
    UpPlan,
    UpResult,
    UsageError,
    WaitResult,
    build_cli_submission_request,
    clear_saved_context,
    last_pointer_path,
    load_last_pointer,
    load_saved_context,
    parse_manifest_file,
    resolve_project,
    resolve_target,
    save_context,
    save_last_pointer,
    saved_context_path,
)
from qqtools.plugins.qexp.kernel import (
    AttemptId,
    ExpectedRevision,
    FencingToken,
    Incarnation,
    MachineName,
    PlacementMode,
    PrincipalCapabilities,
    PrincipalKind,
    ProjectId,
    ProofVerdict,
    ReasonRef,
    Revision,
    RuntimeId,
    TaskId,
    VerifiedActor,
    format_utc_seconds,
)
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.machine.registry import ProjectBinding, ProjectRegistry
from qqtools.plugins.qexp.project.format import FORMAT_VERSION, SCHEMA_NAME, initialize_shared_root
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.projections.coverage import CoverageEnvelope, CoverageState
from qqtools.plugins.qexp.projections.observation import ObservationRow, PrefixLookupResult, TaskPageResult
from qqtools.plugins.qexp.storage import DurableStore

_NOW = format_utc_seconds(datetime(2026, 12, 22, 9, 0, 0, tzinfo=timezone.utc))
_PID_A = ProjectId("0123456789abcdef")
_PID_B = ProjectId("fedcba9876543210")
_TID_1 = TaskId("000000000001")
_TID_2 = TaskId("000000000002")
_TID_3 = TaskId("00000000000a")
_ATT_1 = AttemptId(_TID_1, 1)
_CLI_ACTOR = VerifiedActor(
    principal=PrincipalKind.CLI,
    machine_name=MachineName("node0"),
    capabilities=PrincipalCapabilities.SUBMIT_WORK | PrincipalCapabilities.OBSERVE,
)


def _init_project(root: Path, pid: ProjectId) -> Path:
    shared = root / ".qexp"
    initialize_shared_root(shared, storage=DurableStore(), project_id=pid)
    return shared


def _register_project(runtime_root: Path, shared_root: Path, pid: ProjectId, *, enabled: bool = True) -> None:
    from qqtools.plugins.qexp.machine import MachineIdentity

    paths = MachinePaths.resolve(runtime_root, allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize()
    registry = ProjectRegistry(paths)
    binding = ProjectBinding(
        project_id=pid,
        shared_root=shared_root.as_posix(),
        machine_name=MachineName("node0"),
        enabled=enabled,
        binding_generation=Incarnation("inc-0001"),
        runtime_id=ident.runtime_id,
        runtime_root=str(paths.root),
    )
    registry.upsert_binding(binding)


def _obs_row(task_id: TaskId, name: str, phase: str = "queued", group: str | None = None) -> ObservationRow:
    return ObservationRow(
        task_id=task_id.value,
        source_task_rev=1,
        tombstone_bit=0,
        submission_op_id=None,
        name=name,
        group_name=group,
        phase=phase,
        paused=False,
        phase_changed_at=_NOW,
        lane="gpu",
        requested_gpus=1,
        requested_cpus=None,
        queue_rank=0,
        claim_machine=None,
        current_attempt_id=None,
        created_at=_NOW,
    )


def _make_fake_query_store(
    rows: list[ObservationRow],
    *,
    coverage: CoverageEnvelope | None = None,
    has_more: bool = False,
) -> SimpleNamespace:
    env = coverage or CoverageEnvelope(state=CoverageState.VERIFIED, verdict=ProofVerdict.VERIFIED)

    def lookup_id_prefix(prefix: str, *, limit: int = 20) -> PrefixLookupResult:
        if env.state is not CoverageState.VERIFIED:
            return PrefixLookupResult(prefix, "unverified", (), None, False, env)
        matches = tuple(r for r in rows if r.task_id.startswith(prefix))
        if not matches:
            return PrefixLookupResult(prefix, "not_found", (), None, False, env)
        if len(matches) == 1:
            return PrefixLookupResult(prefix, "unique", matches, matches[0], False, env)
        return PrefixLookupResult(prefix, "ambiguous", matches[:limit], None, len(matches) > limit, env)

    def lookup_exact_name(name: str, *, limit: int = 20) -> PrefixLookupResult:
        if env.state is not CoverageState.VERIFIED:
            return PrefixLookupResult(name, "unverified", (), None, False, env)
        matches = tuple(r for r in rows if r.name == name)
        if not matches:
            return PrefixLookupResult(name, "not_found", (), None, False, env)
        if len(matches) == 1:
            return PrefixLookupResult(name, "unique", matches, matches[0], False, env)
        return PrefixLookupResult(name, "ambiguous", matches[:limit], None, len(matches) > limit, env)

    def list_tasks(*, page_size: int = 50) -> TaskPageResult:
        if env.state is not CoverageState.VERIFIED:
            return TaskPageResult((), None, False, None, 0, env)
        return TaskPageResult(tuple(rows[:page_size]), None, has_more, len(rows), len(rows), env)

    return SimpleNamespace(
        lookup_id_prefix=lookup_id_prefix,
        lookup_exact_name=lookup_exact_name,
        list_tasks=list_tasks,
    )


# ---------------------------------------------------------------------------
# models.py
# ---------------------------------------------------------------------------


def test_command_errors_and_frozen_dtos_serialize_canonically(tmp_path: Path) -> None:
    step = RemediationStep(label="Inspect queue", command="qexp ps")
    usage = UsageError("bad input", code="bad_input", remediation=(step,), details={"k": [1, 2]})
    assert usage.exit_code == 2
    assert usage.to_dict()["remediation"] == [{"label": "Inspect queue", "command": "qexp ps", "detail": None}]

    timeout = TimeoutCommandError("timed out", timeout_seconds=5.0)
    assert timeout.exit_code == 124
    assert timeout.to_dict()["details"]["timeout_seconds"] == 5.0

    cand = TargetCandidate(task_id=_TID_1, name="train", phase="running")
    ambig = AmbiguousTargetError("000", [cand], truncated=True)
    assert ambig.exit_code == 2
    assert ambig.to_dict()["details"]["truncated"] is True
    assert ambig.to_dict()["details"]["candidates"][0]["task_id"] == _TID_1.value

    frozen = FrozenTaskTarget(_TID_1, ExpectedRevision(Revision(3)), "running", _ATT_1, FencingToken(7), "summary")
    assert frozen.to_dict()["expected_task_rev"] == 3
    assert frozen.to_dict()["fencing_token"] == 7
    with pytest.raises(FrozenInstanceError):
        frozen.phase = "failed"  # type: ignore[misc]

    proj = ProjectResolution(tmp_path / ".qexp", tmp_path, _PID_A, "cli", MachineName("node0"))
    plan = UpPlan(proj, str(tmp_path / "rt"), init_project=True, steps=("init",))
    up_res = UpResult("ready", plan, completed_steps=("init",), agent_started=True)
    drain = DrainResult("drained", proj, drained_attempts=1, stopped_task_ids=(_TID_1.value,))
    down = DownResult("drained", proj, agent_stopped=True, drain=drain)
    batch = BatchMutationResult(
        "cancel",
        (BatchMutationItem(_TID_1, "applied", reason=ReasonRef("project", "ok"), new_rev=Revision(4)),),
        requested_count=1,
        applied_count=1,
        skipped_count=0,
        failed_count=0,
    )
    sub = SubmissionCommandResult("command", "committed", proj, "op-1", "idem-1", None, (_TID_1.value,))
    wait = WaitResult(_TID_1.value, True, "succeeded", 1.25, attempt_id=_ATT_1.value, exit_code=0)
    mwait = MultiWaitResult((wait,), all_terminal=True, succeeded_count=1, elapsed_seconds=1.25)
    cfg = ConfigUpdateResult("project", "interval", previous_value=5, new_value=10)
    mq = MountQualificationCommandResult(str(tmp_path / ".qexp"), "A", True, checks=({"name": "cas", "ok": True},))

    for dto in (proj, plan, up_res, drain, down, batch, sub, wait, mwait, cfg, mq):
        assert json.dumps(dto.to_dict(), sort_keys=True)


# ---------------------------------------------------------------------------
# context.py — saved context & resolve_project
# ---------------------------------------------------------------------------


def test_saved_context_roundtrip_clear_and_corrupt_rejection(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj = _init_project(tmp_path / "proj", _PID_A)
    assert load_saved_context(rt) is None
    assert clear_saved_context(rt) is False

    path = save_context(rt, proj, project_id=_PID_A)
    assert path == saved_context_path(rt)
    loaded = load_saved_context(rt)
    assert loaded is not None and loaded.shared_root == str(proj) and loaded.project_id == _PID_A.value

    assert clear_saved_context(rt) is True
    assert load_saved_context(rt) is None

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(OperationalError) as exc_info:
        load_saved_context(rt)
    assert exc_info.value.code == "corrupt_saved_context"


def test_resolve_project_priority_identity_symlinks_and_lazy_registry(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj_a = _init_project(tmp_path / "a", _PID_A)
    proj_b = _init_project(tmp_path / "b", _PID_B)

    with pytest.raises(OperationalError) as exc_info:
        resolve_project(runtime_root=rt, env={}, allow_volatile_for_test=True)
    assert exc_info.value.code == "no_project_configured"

    _register_project(rt, proj_a, _PID_A, enabled=True)
    res4 = resolve_project(runtime_root=rt, env={}, allow_volatile_for_test=True)
    assert res4.source == "sole_registered" and res4.shared_root == proj_a and res4.project_id == _PID_A

    save_context(rt, proj_b, project_id=_PID_B)
    res3 = resolve_project(runtime_root=rt, env={}, allow_volatile_for_test=True)
    assert res3.source == "saved" and res3.shared_root == proj_b

    res2 = resolve_project(runtime_root=rt, env={SHARED_ROOT_ENV: str(proj_a)}, allow_volatile_for_test=True)
    assert res2.source == "environment" and res2.shared_root == proj_a

    _register_project(rt, proj_b, _PID_B, enabled=True)
    res1_id = resolve_project(
        project_arg=_PID_B.value,
        runtime_root=rt,
        env={SHARED_ROOT_ENV: str(proj_a)},
        allow_volatile_for_test=True,
    )
    assert res1_id.source == "cli" and res1_id.shared_root == proj_b

    res1_path = resolve_project(
        project_arg=proj_b.parent,
        runtime_root=rt,
        env={SHARED_ROOT_ENV: str(proj_a)},
        allow_volatile_for_test=True,
    )
    assert res1_path.source == "cli" and res1_path.shared_root == proj_b

    # Ambiguous multi-project registry fails closed
    clear_saved_context(rt)
    with pytest.raises(OperationalError) as ambig_exc:
        resolve_project(runtime_root=rt, env={}, allow_volatile_for_test=True)
    assert ambig_exc.value.code == "ambiguous_project"
    assert any(step.command == "qexp use <project>" for step in ambig_exc.value.remediation)

    # P1 #2: saved context project_id mismatch fails closed
    save_context(rt, proj_b, project_id=_PID_A)
    with pytest.raises(OperationalError) as pid_exc:
        resolve_project(runtime_root=rt, env={}, allow_volatile_for_test=True)
    assert pid_exc.value.code == "project_id_mismatch"
    clear_saved_context(rt)

    # P1 #2: missing project/identity.json fails closed
    no_id = _init_project(tmp_path / "noid", _PID_A)
    (no_id / "project" / "identity.json").unlink()
    with pytest.raises(OperationalError):
        resolve_project(project_arg=no_id, env={})

    # P1 #3: symlinked .qexp under real parent dir fails closed
    sym_parent = tmp_path / "symparent"
    sym_parent.mkdir()
    (sym_parent / ".qexp").symlink_to(proj_a)
    with pytest.raises(OperationalError) as sym_qexp_exc:
        resolve_project(project_arg=sym_parent, env={})
    assert sym_qexp_exc.value.code == "invalid_project_path"

    # P1 #4: minimum_reader_format > 7 and initializing sentinel fail closed
    bad_fmt = _init_project(tmp_path / "badfmt", _PID_A)
    DurableStore().atomic_replace_json(
        bad_fmt / "schema" / "version.json",
        {"name": SCHEMA_NAME, "format": FORMAT_VERSION, "minimum_reader_format": 8, "created_at": _NOW},
    )
    with pytest.raises(OperationalError) as fmt_exc:
        resolve_project(project_arg=bad_fmt, env={})
    assert fmt_exc.value.code == "unsupported_project_format"

    sentinel_proj = _init_project(tmp_path / "sentinel", _PID_A)
    DurableStore().atomic_replace_json(
        sentinel_proj / ".initializing-project.json",
        {
            "format": FORMAT_VERSION,
            "project_id": _PID_A.value,
            "canonical_shared_root": str(sentinel_proj),
            "created_at": _NOW,
        },
    )
    with pytest.raises(OperationalError):
        resolve_project(project_arg=sentinel_proj, env={})

    # P2 #7: corrupt registry must NOT block explicit path or QEXP_SHARED_ROOT
    corrupt_rt = tmp_path / "corrupt_rt"
    corrupt_rt.mkdir()
    (corrupt_rt / "projects-registry.json").write_text("{corrupt", encoding="utf-8")
    ok_path = resolve_project(project_arg=proj_a, runtime_root=corrupt_rt, env={}, allow_volatile_for_test=True)
    assert ok_path.shared_root == proj_a
    ok_env = resolve_project(runtime_root=corrupt_rt, env={SHARED_ROOT_ENV: str(proj_b)}, allow_volatile_for_test=True)
    assert ok_env.shared_root == proj_b


def test_resolve_project_cwd_and_manifest_ancestor_precedence_fail_closed_and_readonly(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    proj_a = _init_project(tmp_path / "proj_a", _PID_A)
    proj_b = _init_project(tmp_path / "proj_b", _PID_B)
    _register_project(rt, proj_a, _PID_A, enabled=True)
    _register_project(rt, proj_b, _PID_B, enabled=True)

    sub_a = proj_a.parent / "src" / "deep"
    sub_b = proj_b.parent / "exp" / "nested"
    sub_a.mkdir(parents=True)
    sub_b.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()

    # Saved context points to proj_a, while cwd is inside proj_b/exp/nested -> cwd_ancestor beats saved!
    save_context(rt, proj_a, project_id=_PID_A)
    res_cwd_nested = resolve_project(runtime_root=rt, env={}, invocation_cwd=sub_b, allow_volatile_for_test=True)
    assert res_cwd_nested.source == "cwd_ancestor"
    assert res_cwd_nested.shared_root == proj_b
    assert res_cwd_nested.project_root == proj_b.parent
    assert res_cwd_nested.project_id == _PID_B

    # Exact project root, exact .qexp dir, and subdir inside .qexp all discover cwd_ancestor cleanly
    for candidate_cwd in (proj_b.parent, proj_b, proj_b / "tasks"):
        candidate_cwd.mkdir(parents=True, exist_ok=True)
        res_exact = resolve_project(runtime_root=rt, env={}, invocation_cwd=candidate_cwd, allow_volatile_for_test=True)
        assert res_exact.source == "cwd_ancestor" and res_exact.shared_root == proj_b

    # Outside directory falls through to saved context (proj_a)
    res_saved = resolve_project(runtime_root=rt, env={}, invocation_cwd=outside, allow_volatile_for_test=True)
    assert res_saved.source == "saved" and res_saved.shared_root == proj_a

    # Manifest precedence: -p > QEXP_SHARED_ROOT > manifest_ancestor > cwd_ancestor > saved > sole_registered
    manifest_b = sub_b / "run.yaml"
    manifest_b.write_text("tasks:\n  - command: [echo, hi]\n", encoding="utf-8")
    manifest_outside = outside / "run.yaml"
    manifest_outside.write_text("tasks:\n  - command: [echo, hi]\n", encoding="utf-8")

    # Relative manifest path from sub_a pointing into proj_b picks proj_b via manifest_ancestor
    rel_manifest = os.path.relpath(manifest_b, sub_a)
    res_manifest_rel = resolve_project(
        manifest_path=rel_manifest,
        runtime_root=rt,
        env={},
        invocation_cwd=sub_a,
        allow_volatile_for_test=True,
    )
    assert res_manifest_rel.source == "manifest_ancestor" and res_manifest_rel.shared_root == proj_b

    # Absolute manifest path outside any project falls back from manifest ancestry to cwd_ancestor
    res_manifest_fallback_cwd = resolve_project(
        manifest_path=manifest_outside,
        runtime_root=rt,
        env={},
        invocation_cwd=sub_a,
        allow_volatile_for_test=True,
    )
    assert res_manifest_fallback_cwd.source == "cwd_ancestor" and res_manifest_fallback_cwd.shared_root == proj_a

    # QEXP_SHARED_ROOT beats both manifest_ancestor and cwd_ancestor
    res_env_wins = resolve_project(
        manifest_path=manifest_b,
        runtime_root=rt,
        env={SHARED_ROOT_ENV: str(proj_a)},
        invocation_cwd=sub_b,
        allow_volatile_for_test=True,
    )
    assert res_env_wins.source == "environment" and res_env_wins.shared_root == proj_a

    # Explicit --project beats QEXP_SHARED_ROOT, manifest_ancestor, and cwd_ancestor
    res_cli_wins = resolve_project(
        project_arg=proj_b.parent,
        manifest_path=manifest_outside,
        runtime_root=rt,
        env={SHARED_ROOT_ENV: str(proj_a)},
        invocation_cwd=sub_a,
        allow_volatile_for_test=True,
    )
    assert res_cli_wins.source == "cli" and res_cli_wins.shared_root == proj_b

    # Nested initialized projects pick the nearest ancestor
    nested_proj = _init_project(proj_a.parent / "inner_proj", _PID_B)
    nested_sub = nested_proj.parent / "work"
    nested_sub.mkdir()
    res_nearest = resolve_project(runtime_root=rt, env={}, invocation_cwd=nested_sub, allow_volatile_for_test=True)
    assert res_nearest.source == "cwd_ancestor" and res_nearest.shared_root == nested_proj

    # Fail-closed on malformed discovered roots (MUST NOT fall through to parent project or saved context!)
    # 1) Legacy Format 6 under valid parent proj_a
    bad_fmt_dir = proj_a.parent / "bad_fmt_child"
    bad_fmt_qexp = _init_project(bad_fmt_dir, _PID_B)
    DurableStore().atomic_replace_json(
        bad_fmt_qexp / "schema" / "version.json",
        {"name": SCHEMA_NAME, "format": 6, "minimum_reader_format": 6, "created_at": _NOW},
    )
    bad_fmt_sub = bad_fmt_dir / "leaf"
    bad_fmt_sub.mkdir()
    with pytest.raises(OperationalError) as bad_fmt_exc:
        resolve_project(runtime_root=rt, env={}, invocation_cwd=bad_fmt_sub, allow_volatile_for_test=True)
    assert bad_fmt_exc.value.code == "unsupported_project_format"

    # 2) Regular file .qexp under valid parent proj_a
    file_qexp_dir = proj_a.parent / "file_qexp_child"
    file_qexp_dir.mkdir()
    (file_qexp_dir / ".qexp").write_text("not a dir", encoding="utf-8")
    with pytest.raises(OperationalError) as file_qexp_exc:
        resolve_project(runtime_root=rt, env={}, invocation_cwd=file_qexp_dir, allow_volatile_for_test=True)
    assert file_qexp_exc.value.code == "invalid_project_path"

    # 3) Symlinked .qexp under valid parent proj_a
    sym_qexp_dir = proj_a.parent / "sym_qexp_child"
    sym_qexp_dir.mkdir()
    (sym_qexp_dir / ".qexp").symlink_to(proj_b)
    with pytest.raises(OperationalError) as sym_exc:
        resolve_project(runtime_root=rt, env={}, invocation_cwd=sym_qexp_dir, allow_volatile_for_test=True)
    assert sym_exc.value.code == "invalid_project_path"

    # 4) Empty uninitialized .qexp directory under valid parent proj_a
    empty_qexp_dir = proj_a.parent / "empty_qexp_child"
    (empty_qexp_dir / ".qexp").mkdir(parents=True)
    with pytest.raises(OperationalError) as empty_exc:
        resolve_project(runtime_root=rt, env={}, invocation_cwd=empty_qexp_dir, allow_volatile_for_test=True)
    assert empty_exc.value.code == "project_not_initialized"

    # 5) Malformed .qexp in manifest_ancestor fails closed without falling through to valid cwd_ancestor or saved
    bad_manifest = bad_fmt_sub / "job.yaml"
    bad_manifest.write_text("tasks:\n  - command: [echo, hi]\n", encoding="utf-8")
    with pytest.raises(OperationalError) as bad_manifest_exc:
        resolve_project(
            manifest_path=bad_manifest,
            runtime_root=rt,
            env={},
            invocation_cwd=sub_b,
            allow_volatile_for_test=True,
        )
    assert bad_manifest_exc.value.code == "unsupported_project_format"

    # Strictly read-only discovery: creates zero files or directories on miss or hit
    ro_tree = tmp_path / "readonly_empty" / "a" / "b"
    ro_tree.mkdir(parents=True)
    before_entries = sorted(
        p.relative_to(tmp_path / "readonly_empty") for p in (tmp_path / "readonly_empty").rglob("*")
    )
    with pytest.raises(OperationalError) as miss_exc:
        resolve_project(env={}, invocation_cwd=ro_tree)
    assert miss_exc.value.code == "no_project_configured"
    after_entries = sorted(p.relative_to(tmp_path / "readonly_empty") for p in (tmp_path / "readonly_empty").rglob("*"))
    assert before_entries == after_entries

    before_proj = sorted(p.relative_to(proj_b.parent) for p in proj_b.parent.rglob("*"))
    resolved_ro = resolve_project(env={}, invocation_cwd=sub_b)
    assert resolved_ro.source == "cwd_ancestor" and resolved_ro.shared_root == proj_b
    after_proj = sorted(p.relative_to(proj_b.parent) for p in proj_b.parent.rglob("*"))
    assert before_proj == after_proj


# ---------------------------------------------------------------------------
# context.py — last_pointer & resolve_target
# ---------------------------------------------------------------------------


def test_last_pointer_and_resolve_target_modes(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    shared = _init_project(tmp_path / "p", _PID_A)
    ProjectLayout(shared).task_dir(_TID_1).mkdir(parents=True)

    with pytest.raises(OperationalError) as missing_exc:
        resolve_target("@last", shared_root=shared, runtime_root=rt, project_id=_PID_A)
    assert missing_exc.value.code == "target_unavailable"

    assert save_last_pointer(rt, _PID_A, _TID_1, group_name="exp1") == last_pointer_path(rt, _PID_A)
    loaded = load_last_pointer(rt, _PID_A)
    assert loaded is not None and loaded.task_id == _TID_1.value and loaded.group_name == "exp1"
    assert resolve_target("@last", shared_root=shared, runtime_root=rt, project_id=_PID_A).task_id == _TID_1
    assert resolve_target(_TID_1.value, shared_root=shared).kind == "exact_id"

    for handle in PHASE_HANDLES:
        with pytest.raises(UsageError) as deny_exc:
            resolve_target(handle, allow_phase_handle=False)
        assert deny_exc.value.code == "phase_handle_not_allowed"
        assert resolve_target(handle, allow_phase_handle=True).phase_handle == handle
    with pytest.raises(UsageError):
        resolve_target("@unknown", allow_phase_handle=True)

    rows = [
        _obs_row(_TID_1, "train-alpha", "queued"),
        _obs_row(_TID_2, "train-beta", "running"),
        _obs_row(_TID_3, "eval-gamma", "failed"),
    ]
    qstore = _make_fake_query_store(rows)
    assert resolve_target("00000000000a", query_store=qstore).kind == "unique_prefix"

    with pytest.raises(AmbiguousTargetError) as ambig:
        resolve_target("00000000000", query_store=qstore)
    assert {c.task_id for c in ambig.value.candidates} == {_TID_1, _TID_2, _TID_3}

    # P1 #1: name prefix MUST NOT authorize write mutations
    with pytest.raises(UsageError) as name_write_exc:
        resolve_target("eval", query_store=qstore, mode="write")
    assert name_write_exc.value.code == "invalid_mutation_target"
    with pytest.raises(UsageError) as name_write_ambig:
        resolve_target("train", query_store=qstore, mode="write")
    assert name_write_ambig.value.code == "invalid_mutation_target"
    assert resolve_target("eval", query_store=qstore, mode="read").task_id == _TID_3

    # Unverified / incomplete coverage fails closed
    for bad_state, verdict in (
        (CoverageState.UNVERIFIED, ProofVerdict.UNVERIFIED),
        (CoverageState.INCOMPLETE, ProofVerdict.INCOMPLETE),
    ):
        bad_q = _make_fake_query_store(rows, coverage=CoverageEnvelope(bad_state, verdict))
        with pytest.raises(OperationalError) as cov_exc:
            resolve_target("00000000000a", query_store=bad_q)
        assert cov_exc.value.code == "coverage_unverified"

    # P2 #8: has_more=True refuses to claim uniqueness or absence
    trunc_q = _make_fake_query_store(rows, has_more=True)
    with pytest.raises(OperationalError) as trunc_one:
        resolve_target("eval-*", query_store=trunc_q, mode="read")
    assert trunc_one.value.code == "search_incomplete"
    with pytest.raises(OperationalError) as trunc_zero:
        resolve_target("nope-*", query_store=trunc_q, mode="read")
    assert trunc_zero.value.code == "search_incomplete"

    assert resolve_target("eval-*", query_store=qstore, mode="read").kind == "glob"
    with pytest.raises(AmbiguousTargetError):
        resolve_target("train-*", query_store=qstore, mode="read")
    with pytest.raises(UsageError):
        resolve_target("eval-*", query_store=qstore, mode="write")


# ---------------------------------------------------------------------------
# manifest.py
# ---------------------------------------------------------------------------


def test_manifest_yaml_json_entropy_and_preview_submission(tmp_path: Path) -> None:
    yaml_path = tmp_path / "batch.yaml"
    yaml_path.write_text(
        """
group:
  name: sweep1
  workers:
    primary: [node0]
    borrow:
      node1: 2
defaults:
  requested_gpus: 1
  live_progress: auto
  env:
    SHARED: "yes"
    DROP_ME: "1"
tasks:
  - key: prep
    command: ["python", "prep.py"]
    env:
      DROP_ME: null
      STEP: "0"
  - key: train
    depends_on_keys: [prep]
    command: "python train.py --lr 1e-3"
    live_progress: "off"
    placement:
      mode: machines
      machines: [node0]
""",
        encoding="utf-8",
    )
    res = parse_manifest_file(yaml_path, idempotency_key="idem-1")
    assert res.group_name == "sweep1" and res.workers_declared is True and len(res.items) == 2
    assert res.items[0].env == {"SHARED": "yes", "STEP": "0"}
    assert res.items[1].depends_on_task_ids == (res.items[0].task_id,)
    assert res.items[1].placement is not None and res.items[1].placement.mode is PlacementMode.MACHINES
    assert res.live_progress_by_item == (None, False) and res.live_progress_mode_by_item == ("auto", "disabled")

    # P1 #5: fresh per-submission entropy when idempotency_key is None
    run_a = parse_manifest_file(yaml_path)
    run_b = parse_manifest_file(yaml_path)
    assert run_a.items[0].task_id != run_b.items[0].task_id
    assert run_a.items[1].depends_on_task_ids == (run_a.items[0].task_id,)
    assert run_b.items[1].depends_on_task_ids == (run_b.items[0].task_id,)

    # --only filtering modes
    assert len(parse_manifest_file(yaml_path, only=["train"], deps_mode="include").items) == 2
    ign = parse_manifest_file(yaml_path, only=["train"], deps_mode="ignore")
    assert len(ign.items) == 1 and ign.items[0].depends_on_task_ids == ()
    with pytest.raises(UsageError) as only_exc:
        parse_manifest_file(yaml_path, only=["train"], deps_mode="fail")
    assert only_exc.value.code == "missing_upstream_keys"

    # P1 #6: standalone manifest without placement requires submitting_machine and passes preview_submission
    json_path = tmp_path / "batch.json"
    json_path.write_text(
        json.dumps({"tasks": [{"command": ["echo", "hi"], "requested_gpus": 0, "requested_cpus": 2}]}),
        encoding="utf-8",
    )
    with pytest.raises(UsageError) as no_place_exc:
        parse_manifest_file(json_path)
    assert no_place_exc.value.code == "placement_required"

    jres = parse_manifest_file(json_path, submitting_machine="node0")
    assert len(jres.items) == 1 and jres.items[0].requested_cpus == 2
    assert jres.items[0].placement is not None and jres.items[0].placement.mode is PlacementMode.MACHINES

    shared = _init_project(tmp_path / "preview_proj", _PID_A)
    store = ProjectStore(shared, storage=DurableStore())
    preview = store.preview_submission(jres.request, actor=_CLI_ACTOR)
    assert len(preview.items) == 1

    cli = build_cli_submission_request(
        ["python", "run.py"],
        requested_gpus=2,
        name="demo",
        group="g1",
        live_progress="on",
        env={"FOO": "bar"},
        invocation_cwd=tmp_path,
    )
    assert cli.live_progress_by_item == (True,) and cli.items[0].requested_gpus == 2


def test_manifest_rejects_duplicates_merge_legacy_workers_oversize_and_bad_env(tmp_path: Path) -> None:
    dup = tmp_path / "dup.yaml"
    dup.write_text("tasks:\n  - command: [echo, a]\n    command: [echo, b]\n", encoding="utf-8")
    with pytest.raises(UsageError) as dup_exc:
        parse_manifest_file(dup)
    assert dup_exc.value.code == "duplicate_yaml_key"

    # P2 #9: YAML merge tag << rejected
    merge = tmp_path / "merge.yaml"
    merge.write_text(
        "defaults: &d\n  command: [echo, a]\ntasks:\n  - <<: *d\n",
        encoding="utf-8",
    )
    with pytest.raises(UsageError) as merge_exc:
        parse_manifest_file(merge)
    assert merge_exc.value.code == "yaml_merge_rejected"

    # P2 #10: invalid worker list entries & duplicates rejected
    bad_worker_type = tmp_path / "bw_type.yaml"
    bad_worker_type.write_text(
        "group:\n  name: g1\n  workers:\n    primary: [{}]\ntasks:\n  - command: [echo, a]\n", encoding="utf-8"
    )
    with pytest.raises(UsageError) as bwt_exc:
        parse_manifest_file(bad_worker_type)
    assert bwt_exc.value.code == "invalid_placement"

    dup_worker = tmp_path / "bw_dup.yaml"
    dup_worker.write_text(
        "group:\n  name: g1\n  workers:\n    primary: [node0, node0]\ntasks:\n  - command: [echo, a]\n",
        encoding="utf-8",
    )
    with pytest.raises(UsageError) as bwd_exc:
        parse_manifest_file(dup_worker)
    assert bwd_exc.value.code == "invalid_workers"

    non_map = tmp_path / "list.yaml"
    non_map.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(UsageError) as root_exc:
        parse_manifest_file(non_map)
    assert root_exc.value.code == "invalid_manifest"

    legacy = tmp_path / "legacy.yaml"
    legacy.write_text("tasks:\n  - command: [echo, a]\n    cursor_v1: true\n", encoding="utf-8")
    with pytest.raises(UsageError) as leg_exc:
        parse_manifest_file(legacy)
    assert leg_exc.value.code == "legacy_placement_rejected"

    legacy_place = tmp_path / "legacy_place.yaml"
    legacy_place.write_text(
        "defaults:\n  placement:\n    home_machine: node0\ntasks:\n  - command: [echo, a]\n", encoding="utf-8"
    )
    with pytest.raises(UsageError) as lp_exc:
        parse_manifest_file(legacy_place)
    assert lp_exc.value.code == "legacy_placement_rejected"

    big = tmp_path / "big.yaml"
    big.write_bytes(b"tasks: []\n" + b"#" * (MAX_MANIFEST_BYTES + 16))
    with pytest.raises(UsageError) as big_exc:
        parse_manifest_file(big)
    assert big_exc.value.code == "manifest_too_large"

    for bad_key in ("CUDA_VISIBLE_DEVICES", "QEXP_TOKEN", "OPENAI_API_KEY"):
        with pytest.raises(UsageError):
            build_cli_submission_request(["echo", "hi"], env={bad_key: "secret"}, invocation_cwd=tmp_path)

    cyc = tmp_path / "cyc.yaml"
    cyc.write_text(
        "tasks:\n  - key: a\n    depends_on_keys: [b]\n    command: [echo, a]\n"
        "  - key: b\n    depends_on_keys: [a]\n    command: [echo, b]\n",
        encoding="utf-8",
    )
    with pytest.raises(UsageError) as cyc_exc:
        parse_manifest_file(cyc)
    assert cyc_exc.value.code == "dependency_cycle"


def test_app_commands_foundation_has_no_forbidden_imports_or_resolve() -> None:
    cmd_dir = Path("src/qqtools/plugins/qexp/app/commands")
    forbidden_mods = {"json", "fcntl", "asyncio", "importlib", "rich"}
    for py in sorted(cmd_dir.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] not in forbidden_mods, f"{py}: {alias.name}"
                    assert not alias.name.startswith("qqtools.plugins.qexp.app.cli"), f"{py}: {alias.name}"
                    assert not alias.name.startswith("qqtools.plugins.qexp.entry"), f"{py}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 0 and mod:
                    assert mod.split(".", 1)[0] not in forbidden_mods, f"{py}: {mod}"
                    assert not mod.startswith("qqtools.plugins.qexp.app.cli"), f"{py}: {mod}"
                    assert not mod.startswith("qqtools.plugins.qexp.entry"), f"{py}: {mod}"
                elif node.level >= 2:
                    assert not mod.startswith("cli"), f"{py}:{node.lineno}: forbidden relative import {mod}"
                    assert not mod.startswith("entry"), f"{py}:{node.lineno}: forbidden relative import {mod}"
                    assert all(a.name not in {"cli", "entry"} for a in node.names), f"{py}:{node.lineno}"
            elif isinstance(node, ast.Attribute) and node.attr == "resolve":
                assert isinstance(node.value, ast.Name) and node.value.id == "MachinePaths", f"{py}:{node.lineno}"
