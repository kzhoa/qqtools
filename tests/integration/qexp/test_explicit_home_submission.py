from __future__ import annotations

import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.commands.task import submit as submit_task
from qqtools.plugins.qexp.layout import load_context
from qqtools.plugins.qexp.observer import inspect_task
from qqtools.plugins.qexp.runtime.paths import group_path, submission_path
from qqtools.plugins.qexp.runtime.store import read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from tests.helpers.qexp.scheduling import claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _setup_project(tmp_path: Path, machines: tuple[str, ...] = ("g3", "g4")) -> tuple[Path, MachineRuntime]:
    shared_root = tmp_path / ".qexp"
    for machine in machines:
        init_shared_root(shared_root, machine, runtime_root=tmp_path / f"{machine}-legacy")
    runtime = MachineRuntime(tmp_path / "g3-machine-runtime")
    runtime.add_binding(shared_root, "g3")
    return shared_root, runtime


def _args(shared_root: Path, runtime: MachineRuntime, *values: str) -> list[str]:
    return [
        "--project",
        str(shared_root),
        "--machine-runtime-root",
        str(runtime.root),
        *values,
    ]


def _submit_remote_task(shared_root: Path, runtime: MachineRuntime, capsys: pytest.CaptureFixture[str]) -> str:
    assert (
        main(
            _args(
                shared_root,
                runtime,
                "run",
                "--no-activate",
                "--home-machine",
                "g4",
                "--quiet",
                "--",
                "echo",
                "ok",
            )
        )
        == 0
    )
    return capsys.readouterr().out.strip()


def test_submit_resolves_local_identity_and_supports_remote_private_home(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, runtime = _setup_project(tmp_path)

    task_id = _submit_remote_task(shared_root, runtime, capsys)
    task = load_task(runtime.verified_execution_context(shared_root).cfg, task_id)
    operation = read_json(submission_path(shared_root, task.submission_operation_id))["submission"]

    assert task.group_name is None
    assert task.placement_policy["home_machine"] == "g4"
    assert task.placement_policy["sharing_mode"] == "private"
    assert operation["original_submitting_machine"] == "g3"
    ready = next((shared_root / "indexes" / "ready" / "home").rglob(f"{task_id}.*.json"))
    assert read_json(ready)["ready_marker"]["home_machine"] == "g4"


def test_remote_private_home_is_not_claimable_by_origin_but_is_claimable_by_home(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, g3_runtime = _setup_project(tmp_path)
    task_id = _submit_remote_task(shared_root, g3_runtime, capsys)
    g3_context = g3_runtime.verified_execution_context(shared_root)

    assert (
        claim_task(
            g3_context.cfg,
            task_id,
            [0],
            reservation_runtime_root=g3_runtime.root,
            project_id=g3_context.project_id,
        )
        is None
    )

    g4_runtime = MachineRuntime(tmp_path / "g4-machine-runtime")
    g4_runtime.add_binding(shared_root, "g4")
    g4_context = g4_runtime.verified_execution_context(shared_root)
    attempt = claim_task(
        g4_context.cfg,
        task_id,
        [0],
        reservation_runtime_root=g4_runtime.root,
        project_id=g4_context.project_id,
    )
    assert attempt is not None
    shown = inspect_task(g3_context.cfg, task_id)
    assert shown["submission"]["original_submitting_machine"] == "g3"
    assert shown["task"]["placement_policy"]["home_machine"] == "g4"
    assert shown["attempts"][0]["attempt"]["machine_name"] == "g4"


def test_remote_home_requires_a_current_generation_machine_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, runtime = _setup_project(tmp_path, machines=("g3",))

    assert (
        main(
            _args(
                shared_root,
                runtime,
                "run",
                "--no-activate",
                "--home-machine",
                "g4",
                "--",
                "echo",
                "missing",
            )
        )
        == 2
    )
    assert "no current-generation Project machine record" in capsys.readouterr().err
    assert not list((shared_root / "tasks").glob("*.json"))


def test_remote_home_missing_record_has_structured_input_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, runtime = _setup_project(tmp_path, machines=("g3",))

    assert (
        main(
            _args(
                shared_root,
                runtime,
                "run",
                "--no-activate",
                "--home-machine",
                "g4",
                "--format",
                "json",
                "--",
                "echo",
                "missing",
            )
        )
        == 2
    )
    result = json.loads(capsys.readouterr().out)
    assert result["outcome"] == "rejected"
    assert result["error"]["code"] == "invalid_input"
    assert "no current-generation Project machine record" in result["error"]["message"]
    assert not list((shared_root / "tasks").glob("*.json"))


def test_empty_home_machine_is_rejected_instead_of_defaulting_to_current(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, runtime = _setup_project(tmp_path)

    assert (
        main(
            _args(
                shared_root,
                runtime,
                "run",
                "--no-activate",
                "--home-machine",
                "",
                "--",
                "echo",
                "invalid",
            )
        )
        == 2
    )
    assert "home_machine must contain only" in capsys.readouterr().err
    assert not list((shared_root / "tasks").glob("*.json"))


@pytest.mark.parametrize("field", ["project_id", "shared_root", "agent_runtime"])
def test_remote_home_rejects_inconsistent_machine_record(
    tmp_path: Path, field: str, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, runtime = _setup_project(tmp_path)
    record_path = shared_root / "machines" / "g4" / "machine.json"
    record = read_json(record_path)
    if field == "project_id":
        record["machine"][field] = "wrong-project"
    elif field == "shared_root":
        record["machine"][field] = str(tmp_path / "other" / ".qexp")
    else:
        record["machine"].pop(field)
    record_path.write_text(json.dumps(record), encoding="utf-8")

    assert (
        main(
            _args(
                shared_root,
                runtime,
                "run",
                "--no-activate",
                "--home-machine",
                "g4",
                "--",
                "echo",
                "invalid",
            )
        )
        == 2
    )
    assert "current-generation Project machine record" in capsys.readouterr().err
    assert not list((shared_root / "tasks").glob("*.json"))


def test_remote_home_does_not_activate_the_target_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, runtime = _setup_project(tmp_path)
    calls: list[tuple[str, Path]] = []

    def activate(cfg, *, reason, machine_runtime):
        calls.append((cfg.machine_name, machine_runtime.root))
        return True

    monkeypatch.setattr("qqtools.plugins.qexp.cli.submission.ensure_local_agent_active", activate)
    assert main(_args(shared_root, runtime, "run", "--home-machine", "g4", "--", "echo", "ok")) == 0
    capsys.readouterr()
    assert calls == [("g3", runtime.root)]
    assert not (tmp_path / "g4-machine-runtime").exists()


def test_environment_machine_assertion_must_match_local_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, runtime = _setup_project(tmp_path)
    monkeypatch.setenv("QEXP_MACHINE", "g4")

    assert main(_args(shared_root, runtime, "run", "--no-activate", "--", "echo", "bad")) == 2
    assert "Local project binding is 'g3'" in capsys.readouterr().err
    assert not list((shared_root / "tasks").glob("*.json"))


def test_binding_frozen_under_another_name_blocks_submission(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root = tmp_path / ".qexp"
    init_shared_root(shared_root, "project-gpu", runtime_root=tmp_path / "legacy-runtime")
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "global-gpu")
    runtime.add_binding(shared_root, "project-gpu")

    args = ("run", "--expect-machine", "project-gpu", "--no-activate", "--quiet", "--", "echo", "ok")
    assert main(_args(shared_root, runtime, *args)) == 1
    error = capsys.readouterr().err
    assert "registered as 'project-gpu'" in error
    assert "agent name --set-to project-gpu" in error
    assert not list((shared_root / "tasks").glob("*.json"))


@pytest.mark.parametrize(
    "argv",
    [["--help-all"], ["run", "--help"]],
)
def test_help_separates_identity_and_home_placement(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(argv)

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "local identity" in output
    assert "home-machine" in output
    assert "remotely start" in output


def test_machine_assertion_conflict_fails_before_mutation_even_without_activation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, runtime = _setup_project(tmp_path)

    assert (
        main(
            _args(
                shared_root,
                runtime,
                "--expect-machine",
                "g4",
                "run",
                "--no-activate",
                "--quiet",
                "--",
                "echo",
                "bad",
            )
        )
        == 2
    )
    assert "Local project binding is 'g3', but --expect-machine asserted 'g4'." in capsys.readouterr().err
    assert not list((shared_root / "tasks").glob("*.json"))
    assert not list((shared_root / "operations" / "submissions").glob("*.json"))


def test_flag_and_environment_machine_assertions_cannot_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, runtime = _setup_project(tmp_path)
    monkeypatch.setenv("QEXP_MACHINE", "g4")

    assert (
        main(
            _args(
                shared_root,
                runtime,
                "--expect-machine",
                "g3",
                "run",
                "--no-activate",
                "--",
                "echo",
                "bad",
            )
        )
        == 2
    )
    assert "conflicts with QEXP_MACHINE" in capsys.readouterr().err
    assert not list((shared_root / "tasks").glob("*.json"))


def test_saved_machine_and_legacy_runtime_do_not_override_verified_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, runtime = _setup_project(tmp_path)
    context_path = tmp_path / "saved-context.json"
    monkeypatch.setattr("qqtools.plugins.qexp.saved_context._CONTEXT_PATH", context_path)
    context_path.write_text(
        json.dumps(
            {
                "shared_root": str(shared_root),
                "machine": "g4",
                "runtime_root": str(tmp_path / "wrong-runtime"),
            }
        ),
        encoding="utf-8",
    )

    assert (
        main(
            [
                "--machine-runtime-root",
                str(runtime.root),
                "--runtime-root",
                str(tmp_path / "another-wrong-runtime"),
                "run",
                "--no-activate",
                "--quiet",
                "--",
                "echo",
                "ok",
            ]
        )
        == 0
    )
    task_id = capsys.readouterr().out.strip()
    context = runtime.verified_execution_context(shared_root)
    assert load_task(context.cfg, task_id).placement_policy["home_machine"] == "g3"
    assert context.local_cfg.runtime_root == runtime.project_paths(context.project_id)["root"]
    assert not (tmp_path / "wrong-runtime").exists()
    assert load_context() == {
        "shared_root": str(shared_root),
        "machine": "g4",
        "runtime_root": str(tmp_path / "wrong-runtime"),
    }


def test_single_submit_rejects_remote_home_not_declared_in_new_group(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, runtime = _setup_project(tmp_path)

    assert (
        main(
            _args(
                shared_root,
                runtime,
                "run",
                "--no-activate",
                "--group",
                "missing",
                "--home-machine",
                "g4",
                "--",
                "echo",
                "bad",
            )
        )
        == 2
    )
    assert "not an active worker" in capsys.readouterr().err
    assert not group_path(shared_root, "missing").exists()
    assert not list((shared_root / "tasks").glob("*.json"))

    assert main(_args(shared_root, runtime, "group", "create", "exp", "--workers", "g4")) == 0
    capsys.readouterr()
    assert (
        main(
            _args(
                shared_root,
                runtime,
                "run",
                "--no-activate",
                "--group",
                "exp",
                "--home-machine",
                "g4",
                "--sharing",
                "spillover",
                "--",
                "echo",
                "ok",
            )
        )
        == 0
    )
    capsys.readouterr()
    assert set(read_json(group_path(shared_root, "exp"))["group"]["worker_set"]) == {"g4"}


def test_group_create_without_workers_defaults_current_and_explicit_workers_are_exact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, runtime = _setup_project(tmp_path)
    assert main(_args(shared_root, runtime, "group", "create", "current-workers")) == 0
    capsys.readouterr()
    assert set(read_json(group_path(shared_root, "current-workers"))["group"]["worker_set"]) == {"g3"}

    assert main(_args(shared_root, runtime, "group", "create", "remote-workers", "--workers", "g4")) == 0
    capsys.readouterr()
    assert set(read_json(group_path(shared_root, "remote-workers"))["group"]["worker_set"]) == {"g4"}


def test_batch_manifest_can_atomically_create_exact_worker_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, runtime = _setup_project(tmp_path)
    manifest = tmp_path / "runs.yaml"
    manifest.write_text(
        "group:\n  workers: [g4]\ntasks:\n  - placement:\n      home_machine: g4\n    command: [echo, ok]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("qqtools.plugins.qexp.cli.submission.ensure_local_agent_active", lambda *args, **kwargs: True)

    assert main(_args(shared_root, runtime, "run", "--file", str(manifest), "--group", "exp", "--format=json")) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["outcome"] == "committed"
    assert set(read_json(group_path(shared_root, "exp"))["group"]["worker_set"]) == {"g4"}


def test_cross_machine_retry_reuses_first_verified_submission_identity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shared_root, g3_runtime = _setup_project(tmp_path)
    first_id = _submit_remote_task(shared_root, g3_runtime, capsys)
    first_task = load_task(g3_runtime.verified_execution_context(shared_root).cfg, first_id)
    operation_id = first_task.submission_operation_id

    init_shared_root(shared_root, "g2", runtime_root=tmp_path / "g2-legacy")
    g2_runtime = MachineRuntime(tmp_path / "g2-machine-runtime")
    g2_runtime.add_binding(shared_root, "g2")
    second = submit_task(
        g2_runtime.verified_execution_context(shared_root).cfg,
        ["echo", "ok"],
        name=first_task.name,
        home_machine="g4",
        idempotency_key=read_json(submission_path(shared_root, operation_id))["submission"]["idempotency_key"],
    )
    assert second.task_id == first_id
    operation = read_json(submission_path(shared_root, operation_id))["submission"]
    assert operation["original_submitting_machine"] == "g3"
    assert second.placement_policy["home_machine"] == "g4"


def test_bare_spillover_immediate_share_and_workers_on_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from qqtools.plugins.qexp.infrastructure import clock as clock_mod
    from qqtools.plugins.qexp.runtime import submission_plan

    shared_root, runtime = _setup_project(tmp_path, machines=("g3", "g4"))
    cfg = runtime.verified_execution_context(shared_root).cfg
    monkeypatch.setattr(
        submission_plan,
        "clock_capability",
        lambda _cfg: clock_mod.ClockCapability("unavailable", "no_chrony", None, ()),
    )

    # 1. Ungrouped spillover and ungrouped --workers are rejected.
    assert main(_args(shared_root, runtime, "run", "--no-activate", "--sharing", "spillover", "--", "echo", "bad")) == 2
    assert "private" in capsys.readouterr().err
    assert main(_args(shared_root, runtime, "run", "--no-activate", "--workers", "g3", "--", "echo", "bad")) == 2
    assert "--workers requires --group" in capsys.readouterr().err

    # 2. CLI --sharing spillover without --offer-after shares immediately + emits stderr notice.
    assert (
        main(
            _args(
                shared_root,
                runtime,
                "run",
                "--no-activate",
                "--group",
                "spill-cli",
                "--workers",
                "g3,g4",
                "--sharing",
                "spillover",
                "--",
                "echo",
                "ok",
            )
        )
        == 0
    )
    captured = capsys.readouterr()
    assert "bare spillover shares immediately at submit time" in captured.err
    assert set(read_json(group_path(shared_root, "spill-cli"))["group"]["worker_set"]) == {"g3", "g4"}
    from qqtools.plugins.qexp.commands.last_pointer import read_last_task_id
    from qqtools.plugins.qexp.layout import project_id

    task_id = read_last_task_id(runtime.root, cfg, project_id=project_id(shared_root))
    task = load_task(cfg, task_id)
    assert task.placement_runtime["queue_scope"] == "shared"
    assert task.placement_policy["offer_after_seconds"] is None
    assert list((shared_root / "indexes" / "ready" / "shared").rglob(f"{task_id}.*.json"))

    # 3. Mismatched --workers on existing Group is rejected cleanly.
    assert (
        main(
            _args(
                shared_root,
                runtime,
                "run",
                "--no-activate",
                "--group",
                "spill-cli",
                "--workers",
                "g3",
                "--",
                "echo",
                "mismatch",
            )
        )
        == 2
    )
    assert "does not match --workers" in capsys.readouterr().err

    # 4. --workers @all creates a Group from all registered Project machines.
    assert (
        main(
            _args(
                shared_root,
                runtime,
                "run",
                "--no-activate",
                "--quiet",
                "--group",
                "spill-all",
                "--workers",
                "@all",
                "--sharing",
                "spillover",
                "--",
                "echo",
                "all",
            )
        )
        == 0
    )
    quiet_out = capsys.readouterr()
    assert "bare spillover" not in quiet_out.err
    assert "relative path" not in quiet_out.err
    all_tid = quiet_out.out.strip()
    assert set(read_json(group_path(shared_root, "spill-all"))["group"]["worker_set"]) == {"g3", "g4"}
    assert load_task(cfg, all_tid).placement_runtime["queue_scope"] == "shared"

    # 5. Manifest spillover without offer.after_seconds enters shared immediately,
    #    and persisted queued_home tasks are never retroactively re-interpreted.
    manifest = tmp_path / "spill.yaml"
    manifest.write_text(
        "group:\n  name: spill-yaml\ntasks:\n  - placement:\n      sharing:\n        mode: spillover\n"
        "    command: [echo, manifest]\n",
        encoding="utf-8",
    )
    assert main(_args(shared_root, runtime, "run", "--no-activate", "--file", str(manifest), "--format=json")) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["outcome"] == "committed"
    manifest_tid = payload["task_ids"][0]
    assert load_task(cfg, manifest_tid).placement_runtime["queue_scope"] == "shared"

    # Simulate historical persisted queued_home spillover task on disk -> remains home on load/inspect.
    from qqtools.plugins.qexp.runtime.store import atomic_replace
    from qqtools.plugins.qexp.runtime.tasks import task_path

    hist_doc = read_json(task_path(shared_root, manifest_tid))
    hist_doc["task"]["placement_runtime"]["queue_scope"] = "home"
    hist_doc["task"]["placement_runtime"]["offered_at"] = None
    hist_doc["task"]["placement_runtime"]["offer_reason"] = None
    hist_doc["task"]["placement_runtime"]["offered_by"] = None
    atomic_replace(task_path(shared_root, manifest_tid), hist_doc)
    assert load_task(cfg, manifest_tid).placement_runtime["queue_scope"] == "home"
    assert inspect_task(cfg, manifest_tid)["task"]["placement_runtime"]["queue_scope"] == "home"


def test_run_emits_cwd_hint_when_relative_script_exists_under_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    proj = tmp_path / "proj"
    subdir = proj / "subdir"
    subdir.mkdir(parents=True)
    (proj / "train.py").write_text("print('ok')\n", encoding="utf-8")
    shared_root = proj / ".qexp"
    init_shared_root(shared_root, "g3", runtime_root=tmp_path / "g3-legacy")
    runtime = MachineRuntime(tmp_path / "g3-rt")
    runtime.add_binding(shared_root, "g3")

    monkeypatch.chdir(subdir)
    assert main(["--machine-runtime-root", str(runtime.root), "run", "--no-activate", "--", "python", "train.py"]) == 0
    err = capsys.readouterr().err
    assert "relative path 'train.py' was not found in cwd" in err
    assert "--cwd" in err

    task_id = read_json(
        shared_root
        / "tasks"
        / f"{load_task(runtime.verified_execution_context(shared_root).cfg, sorted((shared_root / 'tasks').glob('*.json'))[0].stem).task_id}.json"
    )["task"]["task_id"]
    assert load_task(runtime.verified_execution_context(shared_root).cfg, task_id).spec.working_directory == str(subdir)

    # Inline script tokens exceeding PATH/NAME_MAX (>255 bytes) must not raise ENAMETOOLONG.
    long_inline = "print(" + "+".join(["1"] * 150) + ")"
    assert (
        main(
            [
                "--machine-runtime-root",
                str(runtime.root),
                "run",
                "--no-activate",
                "--",
                "python",
                "-c",
                long_inline,
            ]
        )
        == 0
    )
    assert "relative path" not in capsys.readouterr().err
