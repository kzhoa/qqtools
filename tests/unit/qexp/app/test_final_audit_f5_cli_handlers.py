"""Regression tests for Track F5 Astra High audit fixes (A1-A4, A6, A8-A9, A15-A17, S3, S9, S26)."""

from __future__ import annotations

import argparse
import io
import json
import shlex
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp.app.cli import dispatch, handlers_everyday, handlers_mgmt_admin
from qqtools.plugins.qexp.app.cli.parser import build_parser, preprocess_argv
from qqtools.plugins.qexp.app.commands import admin_ops, setup_lifecycle
from qqtools.plugins.qexp.app.commands.models import OperationalError, UsageError
from qqtools.plugins.qexp.kernel import (
    AttemptId,
    AuthorityMode,
    BootId,
    FencingToken,
    Incarnation,
    InstanceId,
    MachineName,
    PrincipalKind,
    ProjectId,
    ReasonRef,
    Revision,
    RuntimeId,
    TaskId,
)
from qqtools.plugins.qexp.machine import BusyLockYield, ProjectBinding, RegistryError, RegistrySnapshot
from qqtools.plugins.qexp.storage import StorageError


class TestA1RuntimeRootAliases:
    def test_conflicting_aliases_rejected_before_dispatch(self) -> None:
        parser = build_parser()
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--machine-runtime-root", "/a", "agent", "stop", "--runtime-root", "/b", "--json"])
        assert exc_info.value.code == 2

    def test_same_normalized_aliases_allowed_and_unified_dest(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["--machine-runtime-root", "/a/", "agent", "stop", "--runtime-root", "/a"])
        assert args.machine_runtime_root == "/a"

    def test_dispatch_rejects_conflicting_aliases_with_exit_2(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        code = dispatch.dispatch_cli(
            ["--machine-runtime-root", "/a", "agent", "stop", "--runtime-root", "/b", "--json"],
            stdout=out,
            stderr=err,
        )
        assert code == 2

    def test_abbreviated_runtime_root_alias_conflicts(self) -> None:
        parser = build_parser()
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--runtime-ro=/a", "agent", "stop", "--machine-runtime-root=/b"])
        assert exc_info.value.code == 2

    def test_machine_flag_not_treated_as_runtime_root_alias(self) -> None:
        parsed = build_parser().parse_args(["--runtime-root", "/rt", "agent", "init", "--machine", "m1"])
        assert parsed.machine_runtime_root == "/rt"
        assert parsed.init_machine == "m1"


class TestA2OrdinaryEndOfOptions:
    def test_json_after_double_dash_preserved_verbatim(self) -> None:
        normalized = preprocess_argv(["project", "register", "--", "--json"])
        assert normalized == ["project", "register", "--", "--json"]
        parsed = build_parser().parse_args(["project", "register", "--", "--json"])
        assert parsed.paths == ["--json"]

    def test_format_after_double_dash_does_not_conflict_with_prefix_json(self) -> None:
        normalized = preprocess_argv(["project", "register", "--json", "--", "--format", "human"])
        assert normalized == ["project", "register", "--format", "json", "--", "--format", "human"]


class TestA3AndA4AdminUnstick:
    def test_admin_unstick_handler_does_not_override_actor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, object] = {}

        def fake_unstick(*args: object, **kwargs: object) -> dict[str, object]:
            captured["args"] = args
            captured["kwargs"] = kwargs
            return {"action": "close_unconsumed", "outcome": "closed"}

        monkeypatch.setattr(handlers_mgmt_admin, "unstick_attempt", fake_unstick)
        monkeypatch.setattr(
            handlers_mgmt_admin,
            "resolve_project_ctx",
            lambda _ctx, **_kw: SimpleNamespace(
                shared_root=Path("/p"), project_root=Path("/p"), project_id=None, source="explicit"
            ),
        )
        monkeypatch.setattr(handlers_mgmt_admin, "local_machine_name", lambda _ctx: "m1")
        monkeypatch.setattr(handlers_mgmt_admin, "resolve_runtime_root", lambda _ctx: Path("/rt"))

        args = argparse.Namespace(task_id="0123456789ab", expected_target="a0123456789ab")
        ctx = SimpleNamespace(env={})
        handlers_mgmt_admin._admin_unstick(args, ctx)  # type: ignore[arg-type]
        assert "actor" not in captured["kwargs"]  # type: ignore[operator]

    def test_parse_unstick_expected_target_variants(self) -> None:
        aid = AttemptId(TaskId("0123456789ab"), 1)
        parsed_aid, tok = admin_ops._parse_unstick_expected_target(aid.value)
        assert parsed_aid == aid and tok is None

        parsed_aid2, tok2 = admin_ops._parse_unstick_expected_target(f"reservation:{aid.value}:7")
        assert parsed_aid2 == aid and tok2 == FencingToken(7)

        for bad in ("reservation:", f"reservation:{aid.value}:", f"reservation:{aid.value}:0", "reservation:x:y:z"):
            with pytest.raises(UsageError):
                admin_ops._parse_unstick_expected_target(bad)

    def test_validate_reservation_target_checks_mode_attempt_and_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        tid = TaskId("0123456789ab")
        aid = AttemptId(tid, 1)
        other_aid = AttemptId(tid, 2)
        fake_reader = MagicMock()
        monkeypatch.setattr(admin_ops, "ProjectTruthReader", lambda *_a, **_kw: fake_reader)

        fake_reader.read_task.return_value = SimpleNamespace(
            active_claim=SimpleNamespace(
                attempt_id=aid, authority_mode=AuthorityMode.BOUNDED_LEASE, fencing_token=FencingToken(5)
            )
        )
        admin_ops._validate_reservation_target(Path("/p"), tid, aid, FencingToken(5), storage=MagicMock())

        with pytest.raises(OperationalError, match="does not match current attempt"):
            admin_ops._validate_reservation_target(Path("/p"), tid, other_aid, FencingToken(5), storage=MagicMock())

        with pytest.raises(OperationalError, match="does not match current token"):
            admin_ops._validate_reservation_target(Path("/p"), tid, aid, FencingToken(6), storage=MagicMock())

        fake_reader.read_task.return_value = SimpleNamespace(
            active_claim=SimpleNamespace(
                attempt_id=aid, authority_mode=AuthorityMode.HOLDER_BOUND, fencing_token=FencingToken(5)
            )
        )
        with pytest.raises(OperationalError, match="BOUNDED_LEASE"):
            admin_ops._validate_reservation_target(Path("/p"), tid, aid, FencingToken(5), storage=MagicMock())

        fake_reader.read_task.return_value = SimpleNamespace(active_claim=None)
        with pytest.raises(OperationalError, match="no active claim"):
            admin_ops._validate_reservation_target(Path("/p"), tid, aid, FencingToken(5), storage=MagicMock())

    def test_unstick_attempt_reservation_target_selects_expire_prelaunch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        tid = TaskId("0123456789ab")
        aid = AttemptId(tid, 1)
        pid = ProjectId("0123456789abcdef0123456789abcdef")
        tok = FencingToken(9)
        fake_clock = object()
        pstore = MagicMock()
        pstore.expire_prelaunch_claim.return_value = SimpleNamespace(
            status="expired",
            decision=SimpleNamespace(summary={"terminal_phase": "queued"}),
        )

        monkeypatch.setattr(admin_ops, "_resolve_paths", lambda *_a, **_kw: SimpleNamespace(root=tmp_path))
        monkeypatch.setattr(admin_ops, "read_project_identity", lambda *_a, **_kw: SimpleNamespace(project_id=pid))
        monkeypatch.setattr(admin_ops, "MachineIdentity", lambda *_a: SimpleNamespace(load_readonly=lambda: None))
        monkeypatch.setattr(
            admin_ops,
            "ProjectRegistry",
            lambda *_a: SimpleNamespace(load_uncached=lambda: SimpleNamespace(bindings=())),
        )
        monkeypatch.setattr(admin_ops, "_make_delivery_fence", lambda *_a, **_kw: lambda: None)
        monkeypatch.setattr(admin_ops, "_build_notifying_store", lambda *_a, **_kw: pstore)
        monkeypatch.setattr(admin_ops, "_read_bundle", lambda *_a, **_kw: SimpleNamespace())
        monkeypatch.setattr(admin_ops, "_validate_reservation_target", lambda *_a, **_kw: None)
        monkeypatch.setattr(admin_ops, "observe_local_clock", lambda policy=None: fake_clock)
        monkeypatch.setattr(admin_ops, "_find_local_record", lambda *_a, **_kw: None)

        res = admin_ops.unstick_attempt(
            tmp_path / "proj",
            tmp_path / "rt",
            tid.value,
            f"reservation:{aid.value}:{tok.value}",
            machine_name="m1",
        )
        assert res["action"] == "expire_prelaunch"
        assert res["shared_requeued"] is True
        assert res["local_reservation_cleanup"] == "no_local_record"
        call_kwargs = pstore.expire_prelaunch_claim.call_args.kwargs
        assert call_kwargs["reclaimer_clock"] is fake_clock
        assert call_kwargs["actor"].principal is PrincipalKind.CLI_DRAIN

        pstore.expire_prelaunch_claim.return_value = SimpleNamespace(
            status="replayed",
            decision=SimpleNamespace(summary={"terminal_phase": "queued"}),
        )
        res_replayed = admin_ops.unstick_attempt(
            tmp_path / "proj",
            tmp_path / "rt",
            tid.value,
            f"reservation:{aid.value}:{tok.value}",
            machine_name="m1",
        )
        assert res_replayed["shared_requeued"] is True

        pstore.expire_prelaunch_claim.return_value = SimpleNamespace(status="lost", decision=None)
        res_lost = admin_ops.unstick_attempt(
            tmp_path / "proj",
            tmp_path / "rt",
            tid.value,
            f"reservation:{aid.value}:{tok.value}",
            machine_name="m1",
        )
        assert res_lost["shared_requeued"] is False


class TestA6DoctorRemoveHint:
    def test_disabled_clean_project_suggests_project_remove(self, monkeypatch: pytest.MonkeyPatch) -> None:
        binding = SimpleNamespace(
            project_id=SimpleNamespace(value="p1"),
            shared_root="/tmp/my proj",
            enabled=False,
        )
        monkeypatch.setattr(
            handlers_everyday,
            "inspect_reservations",
            lambda *_a, **_kw: SimpleNamespace(
                by_project_gpus={},
                by_project_cpus={},
                census_complete=True,
                capacity_uncertain=False,
                backpressure_active=False,
                drain_shared_count=0,
                cleanup_count=0,
            ),
        )
        hints = handlers_everyday._project_optional_actions(
            SimpleNamespace(),  # type: ignore[arg-type]
            facade=MagicMock(),
            rt_root=Path("/rt"),
            shared_root=Path("/tmp/my proj"),
            bindings=[binding],
            roster_known=True,
        )
        assert hints == [
            {
                "kind": "remove_disabled_project",
                "command": f"qexp --runtime-root /rt project remove {shlex.quote('/tmp/my proj')}",
                "summary": "Remove this already-disabled Project binding locally.",
            }
        ]


class TestA8LiveEffectiveLogMaxBytes:
    def test_suppresses_when_telemetry_instance_id_mismatches(self, monkeypatch: pytest.MonkeyPatch) -> None:
        owner = SimpleNamespace(
            pid=123,
            start_ticks=456,
            boot_id=BootId("00000000-0000-4000-8000-000000000001"),
            instance_id=InstanceId("b" * 32),
        )
        monkeypatch.setattr(
            handlers_mgmt_admin,
            "AgentLifecycleStore",
            lambda _paths: SimpleNamespace(
                read_lifecycle_readonly=lambda: SimpleNamespace(state="ACTIVE", owner=owner, owner_exited=False)
            ),
        )
        monkeypatch.setattr(
            handlers_mgmt_admin.os_env,
            "observe_exact_process",
            lambda *_a, **_kw: SimpleNamespace(state="alive"),
        )
        monkeypatch.setattr(
            handlers_mgmt_admin,
            "TelemetryReader",
            lambda _root: SimpleNamespace(
                read_snapshot=lambda **_kw: SimpleNamespace(
                    telemetry_coverage="complete",
                    reasons=(),
                    instance={
                        "instance_id": "c" * 32,
                        "log": {"effective_log_max_bytes": 123},
                    },
                )
            ),
        )
        assert handlers_mgmt_admin._read_live_effective_log_max_bytes(SimpleNamespace(root=Path("/rt"))) == (None, None)

        monkeypatch.setattr(
            handlers_mgmt_admin,
            "TelemetryReader",
            lambda _root: SimpleNamespace(
                read_snapshot=lambda **_kw: SimpleNamespace(
                    telemetry_coverage="partial",
                    instance={
                        "instance_id": "b" * 32,
                        "log": {"effective_log_max_bytes": 123},
                    },
                    health=None,
                    reasons=(ReasonRef("agent", "telemetry_instance_mismatch"),),
                )
            ),
        )
        assert handlers_mgmt_admin._read_live_effective_log_max_bytes(SimpleNamespace(root=Path("/rt"))) == (None, None)

        monkeypatch.setattr(
            handlers_mgmt_admin,
            "TelemetryReader",
            lambda _root: SimpleNamespace(
                read_snapshot=lambda **_kw: SimpleNamespace(
                    telemetry_coverage="partial",
                    instance={
                        "instance_id": "b" * 32,
                        "log": {"effective_log_max_bytes": 123},
                    },
                    health=None,
                    reasons=(),
                )
            ),
        )
        assert handlers_mgmt_admin._read_live_effective_log_max_bytes(SimpleNamespace(root=Path("/rt"))) == (
            123,
            "b" * 32,
        )

        monkeypatch.setattr(
            handlers_mgmt_admin,
            "TelemetryReader",
            lambda _root: SimpleNamespace(
                read_snapshot=lambda **_kw: SimpleNamespace(
                    telemetry_coverage="partial",
                    instance={
                        "instance_id": "b" * 32,
                        "log": {"effective_log_max_bytes": 123},
                    },
                    health={},
                    reasons=(),
                )
            ),
        )
        assert handlers_mgmt_admin._read_live_effective_log_max_bytes(SimpleNamespace(root=Path("/rt"))) == (
            123,
            "b" * 32,
        )

        monkeypatch.setattr(
            handlers_mgmt_admin,
            "TelemetryReader",
            lambda _root: SimpleNamespace(
                read_snapshot=lambda **_kw: SimpleNamespace(
                    telemetry_coverage="complete",
                    reasons=(),
                    instance={
                        "instance_id": "b" * 32,
                        "log": {"effective_log_max_bytes": 123},
                    },
                )
            ),
        )
        assert handlers_mgmt_admin._read_live_effective_log_max_bytes(SimpleNamespace(root=Path("/rt"))) == (
            123,
            "b" * 32,
        )


class TestA9UntimedMultiTargetWait:
    def test_missing_target_deduplicated_and_passed_via_missing_targets(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, object] = {}
        monkeypatch.setattr(handlers_everyday, "resolve_runtime_root", lambda _ctx: Path("/rt"))
        monkeypatch.setattr(
            handlers_everyday,
            "resolve_project_ctx",
            lambda _ctx: SimpleNamespace(shared_root=Path("/p"), project_id=None, source="explicit"),
        )
        monkeypatch.setattr(handlers_everyday, "make_query_facade", lambda *_a, **_kw: MagicMock())

        def fake_resolve(raw: str, **_kw: object) -> str:
            if raw == "MISSING":
                raise OperationalError("Task missing", code="task_not_found")
            return "0123456789ab"

        def fake_exec(**kwargs: object) -> object:
            captured.update(kwargs)
            return SimpleNamespace()

        monkeypatch.setattr(handlers_everyday, "_resolve_read_target", fake_resolve)
        monkeypatch.setattr(handlers_everyday, "_execute_wait_and_build_output", fake_exec)

        args = argparse.Namespace(timeout=None, interval=None, targets=["VALID", "MISSING", "MISSING"], group=None)
        ctx = SimpleNamespace(project_arg=None, cwd=Path("/p"), env={})
        handlers_everyday._porcelain_wait(args, ctx)  # type: ignore[arg-type]
        assert captured["resolved_targets"] == ["0123456789ab"]
        assert captured["missing_targets"] == ["MISSING"]


class TestA15AttachedFileSubmissionMode:
    def test_attached_f_detected_as_file_mode(self) -> None:
        assert dispatch._detect_submission_mode(["run", "-fmanifest.yaml", "--gpus", "bad", "--json"]) == "file"
        assert dispatch._detect_submission_mode(["run", "-f", "manifest.yaml", "--json"]) == "file"
        assert dispatch._detect_submission_mode(["run", "--", "echo", "hi"]) == "command"


class TestA16PsAllContinuationContext:
    def test_ps_all_payload_preserves_group_and_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        b1 = SimpleNamespace(shared_root="/p1")
        b2 = SimpleNamespace(shared_root="/p2")
        monkeypatch.setattr(handlers_everyday, "resolve_machine_paths", lambda _ctx: MagicMock())
        monkeypatch.setattr(handlers_everyday, "make_query_facade", lambda *_a, **_kw: MagicMock())
        monkeypatch.setattr(
            handlers_everyday,
            "ProjectRegistry",
            lambda _paths: SimpleNamespace(load_snapshot=lambda: SimpleNamespace(bindings=[b1, b2])),
        )
        monkeypatch.setattr(
            handlers_everyday,
            "build_ps_summary",
            lambda *_a, **_kw: SimpleNamespace(to_dict=lambda: {"project": "p1"}),
        )
        args = argparse.Namespace(all=True, limit=1, cursor=None, group="train", watch=False, interval=None)
        out = handlers_everyday._porcelain_ps(args, SimpleNamespace())  # type: ignore[arg-type]
        assert out.payload["group"] == "train"
        assert out.payload["limit"] == 1
        assert out.payload["next_cursor"] == "1"


class TestA17EmptyWebhookEnv:
    def test_empty_webhook_env_rejected(self) -> None:
        args = argparse.Namespace(webhook=None, webhook_stdin=False, webhook_env="")
        ctx = SimpleNamespace(stdin=io.StringIO(""))
        with pytest.raises(UsageError) as exc_info:
            handlers_everyday._read_webhook(args, ctx, required=False)  # type: ignore[arg-type]
        assert exc_info.value.code == "invalid_webhook_env"


class TestS3RegistryDurabilityOutcomes:
    def _binding(self, *, enabled: bool) -> ProjectBinding:
        return ProjectBinding(
            project_id=ProjectId("0123456789abcdef0123456789abcdef"),
            shared_root="/tmp/proj",
            machine_name=MachineName("m1"),
            enabled=enabled,
            binding_generation=Incarnation("gen-1"),
            runtime_id=RuntimeId("a" * 64),
            runtime_root="/rt",
        )

    def _snap(self, rev: int, *, enabled: bool) -> RegistrySnapshot:
        return RegistrySnapshot(
            revision=Revision(rev),
            bindings=(self._binding(enabled=enabled),),
            active_recoveries={},
        )

    def test_pre_replace_and_busy_lock_require_uncached_confirmation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pre_binding = self._binding(enabled=True)
        pre_snap = self._snap(1, enabled=True)
        reg = MagicMock()
        err = RegistryError("io_err", "boom", details={"publication_stage": "pre_replace"})
        reg.set_enabled.side_effect = err
        reg.load_uncached.return_value = pre_snap
        monkeypatch.setattr(
            setup_lifecycle, "_prepare_set_project_enabled", lambda *_a, **_kw: (reg, pre_snap, pre_binding)
        )

        # pre_replace + exact old uncached state -> not_committed
        res = setup_lifecycle.set_project_enabled_outcome(
            "/rt", "/tmp/proj", False, allow_volatile_for_test=True, env={}
        )
        assert res["status"] == "not_committed"
        assert res["reason"] == "registry_not_committed"

        # pre_replace + uncached read error -> outcome_unknown
        reg.load_uncached.side_effect = OSError("unreadable")
        res_unreadable = setup_lifecycle.set_project_enabled_outcome(
            "/rt", "/tmp/proj", False, allow_volatile_for_test=True, env={}
        )
        assert res_unreadable["status"] == "outcome_unknown"
        assert res_unreadable["reason"] == "registry_outcome_unknown"

        # pre_replace + uncached drift (revision bump) -> outcome_unknown
        reg.load_uncached.side_effect = None
        reg.load_uncached.return_value = self._snap(2, enabled=True)
        res_drift = setup_lifecycle.set_project_enabled_outcome(
            "/rt", "/tmp/proj", False, allow_volatile_for_test=True, env={}
        )
        assert res_drift["status"] == "outcome_unknown"
        assert res_drift["registry_revision"] == 2

        # pre_replace + same-revision enabled drift -> outcome_unknown
        reg.load_uncached.return_value = self._snap(1, enabled=False)
        res_same_rev_drift = setup_lifecycle.set_project_enabled_outcome(
            "/rt", "/tmp/proj", False, allow_volatile_for_test=True, env={}
        )
        assert res_same_rev_drift["status"] == "outcome_unknown"
        assert res_same_rev_drift["reason"] == "registry_outcome_unknown"

        # BusyLockYield + exact old uncached state -> not_committed
        reg.set_enabled.side_effect = None
        reg.set_enabled.return_value = BusyLockYield(
            lock_name="registry", reason=ReasonRef("machine", "busy_lock_yield")
        )
        reg.load_uncached.return_value = pre_snap
        res_busy = setup_lifecycle.set_project_enabled_outcome(
            "/rt", "/tmp/proj", False, allow_volatile_for_test=True, env={}
        )
        assert res_busy["status"] == "not_committed"

    def test_post_replace_uncertain_always_returns_outcome_unknown(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pre_binding = self._binding(enabled=True)
        pre_snap = self._snap(1, enabled=True)
        reg = MagicMock()
        reg.set_enabled.side_effect = StorageError("fsync failed")
        monkeypatch.setattr(
            setup_lifecycle, "_prepare_set_project_enabled", lambda *_a, **_kw: (reg, pre_snap, pre_binding)
        )

        # Case 1: uncached read fails -> outcome_unknown
        reg.load_uncached.side_effect = OSError("unreadable")
        res_unknown = setup_lifecycle.set_project_enabled_outcome(
            "/rt", "/tmp/proj", False, allow_volatile_for_test=True, env={}
        )
        assert res_unknown["status"] == "outcome_unknown"
        assert res_unknown["reason"] == "registry_outcome_unknown"
        assert res_unknown["effective_enabled"] is None
        assert res_unknown["inventory_converged"] is None

        # Case 2: even when uncached read sees new enabled, failed fsync stays outcome_unknown
        reg.load_uncached.side_effect = None
        reg.load_uncached.return_value = self._snap(2, enabled=False)
        res_visible = setup_lifecycle.set_project_enabled_outcome(
            "/rt", "/tmp/proj", False, allow_volatile_for_test=True, env={}
        )
        assert res_visible["status"] == "outcome_unknown"
        assert res_visible["reason"] == "registry_outcome_unknown"
        assert res_visible["effective_enabled"] is None
        assert res_visible["inventory_converged"] is None
        assert res_visible["registry_revision"] == 2

        # Case 3: explicit post_replace_uncertain stage stays outcome_unknown even if old rev visible
        reg.set_enabled.side_effect = RegistryError(
            "registry_write_failed", "fsync dir failed", details={"publication_stage": "post_replace_uncertain"}
        )
        reg.load_uncached.return_value = pre_snap
        res_post = setup_lifecycle.set_project_enabled_outcome(
            "/rt", "/tmp/proj", False, allow_volatile_for_test=True, env={}
        )
        assert res_post["status"] == "outcome_unknown"
        assert res_post["reason"] == "registry_outcome_unknown"
        assert res_post["effective_enabled"] is None
        assert res_post["inventory_converged"] is None


class TestS9ParserHelpAndS26TaskListMutualExclusion:
    def test_group_help_no_longer_mentions_working_set(self) -> None:
        parser = build_parser()
        group_sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices["group"]
        sub_actions = next(a for a in group_sub._actions if isinstance(a, argparse._SubParsersAction)).choices
        assert "working set" not in sub_actions["list"].format_help().lower()
        assert "working set" not in sub_actions["wake"].format_help().lower()

    def test_task_list_rejects_page_size_and_limit_together(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            handlers_mgmt_admin,
            "resolve_project_ctx",
            lambda _ctx: (_ for _ in ()).throw(AssertionError("resolve_project_ctx should not be called")),
        )
        args = argparse.Namespace(view=None, fields=None, page_size="10", limit="5", cursor=None, order="task-id")
        ctx = SimpleNamespace(output_format="human")
        with pytest.raises(UsageError, match="cannot be combined"):
            handlers_mgmt_admin._task_list(args, ctx)  # type: ignore[arg-type]
