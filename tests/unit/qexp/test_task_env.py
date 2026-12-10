from __future__ import annotations

import pytest

from qqtools.plugins.qexp.cli.parser import _split_run_argv, build_parser
from qqtools.plugins.qexp.runtime.compact_task_records import admission_baseline
from qqtools.plugins.qexp.runtime.records import new_submission
from qqtools.plugins.qexp.runtime.task_env import (
    CURATED_ENV_KEYS,
    PORTABLE_ENV_KEYS,
    TOOLCHAIN_ENV_KEYS,
    TaskEnvError,
    build_operation_task_env,
    capture_submission_env,
    extract_leading_env_and_command,
    parse_cli_env_assignment,
    resolve_task_env,
    secret_like_env_keys,
    validate_explicit_env,
    validate_operation_task_env,
)

RUNTIME_A = "a" * 64
RUNTIME_B = "b" * 64


def test_curated_allowlist_has_exact_15_keys_and_never_captures_secrets() -> None:
    assert len(TOOLCHAIN_ENV_KEYS) == 8
    assert len(PORTABLE_ENV_KEYS) == 7
    assert len(CURATED_ENV_KEYS) == 15
    assert "CONDA_DEFAULT_ENV" in TOOLCHAIN_ENV_KEYS

    present, unset = capture_submission_env(
        {
            "PATH": "/usr/local/bin:/usr/bin",
            "CONDA_DEFAULT_ENV": "ml-env",
            "HF_ENDPOINT": "https://hf-mirror.com",
            "OPENAI_API_KEY": "sk-secret",
            "HF_TOKEN": "hf_secret",
            "AWS_SECRET_ACCESS_KEY": "aws-secret",
            "HTTPS_PROXY": "http://proxy:8080",
            "NCCL_DEBUG": "INFO",
            "TORCH_EXTENSIONS_DIR": "/tmp/ext",
            "CUDA_VISIBLE_DEVICES": "0,1",
            "NVIDIA_VISIBLE_DEVICES": "0,1",
            "QEXP_SHARED_ROOT": "/tmp/.qexp",
            "TMUX": "/tmp/tmux-1000/default,1,0",
            "SSH_CONNECTION": "1.2.3.4 22 5.6.7.8 22",
            "DISPLAY": ":0",
            "PWD": "/work",
            "SHLVL": "2",
        }
    )
    assert present == {
        "CONDA_DEFAULT_ENV": "ml-env",
        "HF_ENDPOINT": "https://hf-mirror.com",
        "PATH": "/usr/local/bin:/usr/bin",
    }
    assert sorted(set(present) | set(unset)) == sorted(CURATED_ENV_KEYS)


def test_resolve_task_env_same_machine_vs_cross_machine_and_precedence() -> None:
    captured_present = {
        "PATH": "/submit/venv/bin:/usr/bin",
        "CONDA_DEFAULT_ENV": "submit-env",
        "PYTHONPATH": "/submit/src",
        "HF_ENDPOINT": "https://mirror.example",
        "WANDB_MODE": "offline",
    }
    captured_unset = sorted(CURATED_ENV_KEYS - set(captured_present))
    task_env_doc = build_operation_task_env(
        [
            {"task_id": "t_auto", "inherit_mode": "auto", "explicit_env": {"PYTHONPATH": ".", "CUSTOM": "x"}},
            {"task_id": "t_none", "inherit_mode": "none", "explicit_env": {"CUSTOM": "y"}},
            {"task_id": "t_local", "inherit_mode": "local", "explicit_env": {}},
        ],
        submitting_runtime_id=RUNTIME_A,
        captured_present=captured_present,
        captured_unset=captured_unset,
    )
    agent_base = {
        "HOME": "/home/user",
        "PATH": "/agent/bin:/usr/bin",
        "VIRTUAL_ENV": "/agent/venv",
        "CONDA_DEFAULT_ENV": "base",
        "PYTHONPATH": "/agent/src",
        "HF_ENDPOINT": "https://agent.example",
        "OMP_NUM_THREADS": "8",
    }
    qexp_env = {
        "CUDA_VISIBLE_DEVICES": "0",
        "QEXP_TASK_ID": "t_auto",
        "QEXP_GROUP_NAME": "",
        "QEXP_ATTEMPT_NUMBER": "1",
    }

    # 1. Same machine + auto: toolchain & portable vars replaced, unset popped (except PATH).
    same_auto = resolve_task_env(
        base_env=agent_base,
        task_env_doc=task_env_doc,
        task_id="t_auto",
        executing_runtime_id=RUNTIME_A,
        qexp_env=qexp_env,
    )
    assert same_auto["HOME"] == "/home/user"
    assert same_auto["PATH"] == "/submit/venv/bin:/usr/bin"
    assert same_auto["CONDA_DEFAULT_ENV"] == "submit-env"
    assert "VIRTUAL_ENV" not in same_auto  # popped because unset on submit
    assert "OMP_NUM_THREADS" not in same_auto
    assert same_auto["HF_ENDPOINT"] == "https://mirror.example"
    assert same_auto["WANDB_MODE"] == "offline"
    assert same_auto["PYTHONPATH"] == "."  # explicit overrides captured
    assert same_auto["CUSTOM"] == "x"
    assert same_auto["CUDA_VISIBLE_DEVICES"] == "0"
    assert same_auto["QEXP_TASK_ID"] == "t_auto"

    # 1b. PATH is NEVER popped to empty even if PATH was in captured_unset.
    unset_path_doc = build_operation_task_env(
        [{"task_id": "t1", "inherit_mode": "auto", "explicit_env": {}}],
        submitting_runtime_id=RUNTIME_A,
        captured_present={},
        captured_unset=sorted(CURATED_ENV_KEYS),
    )
    kept_path = resolve_task_env(
        base_env=agent_base,
        task_env_doc=unset_path_doc,
        task_id="t1",
        executing_runtime_id=RUNTIME_A,
        qexp_env={},
    )
    assert kept_path["PATH"] == "/agent/bin:/usr/bin"

    # 2. Same machine + none (--no-inherit-env): skips captured env completely.
    same_none = resolve_task_env(
        base_env=agent_base,
        task_env_doc=task_env_doc,
        task_id="t_none",
        executing_runtime_id=RUNTIME_A,
        qexp_env=qexp_env,
    )
    assert same_none["PATH"] == "/agent/bin:/usr/bin"
    assert same_none["VIRTUAL_ENV"] == "/agent/venv"
    assert same_none["OMP_NUM_THREADS"] == "8"
    assert "WANDB_MODE" not in same_none
    assert same_none["CUSTOM"] == "y"

    # 3. Cross-machine + auto: keeps remote toolchain, applies portable present only.
    cross_auto = resolve_task_env(
        base_env=agent_base,
        task_env_doc=task_env_doc,
        task_id="t_auto",
        executing_runtime_id=RUNTIME_B,
        qexp_env=qexp_env,
    )
    assert cross_auto["PATH"] == "/agent/bin:/usr/bin"
    assert cross_auto["VIRTUAL_ENV"] == "/agent/venv"
    assert cross_auto["CONDA_DEFAULT_ENV"] == "base"
    assert cross_auto["OMP_NUM_THREADS"] == "8"  # not popped on cross-machine
    assert cross_auto["HF_ENDPOINT"] == "https://mirror.example"
    assert cross_auto["WANDB_MODE"] == "offline"
    assert cross_auto["PYTHONPATH"] == "."  # explicit still applies

    # 4. Cross-machine + local (--inherit-local-env): forces local toolchain & portable.
    cross_local = resolve_task_env(
        base_env=agent_base,
        task_env_doc=task_env_doc,
        task_id="t_local",
        executing_runtime_id=RUNTIME_B,
        qexp_env=qexp_env,
    )
    assert cross_local["PATH"] == "/submit/venv/bin:/usr/bin"
    assert cross_local["PYTHONPATH"] == "/submit/src"
    assert "VIRTUAL_ENV" not in cross_local


def test_env_validation_rejects_reserved_malformed_smuggled_and_tampered() -> None:
    # Strict KEY=VALUE & reserved rejection (while allowing PYTHONPATH).
    assert parse_cli_env_assignment("PYTHONPATH=src:.") == ("PYTHONPATH", "src:.")
    assert parse_cli_env_assignment("EMPTY=") == ("EMPTY", "")
    with pytest.raises(ValueError, match="KEY=VALUE"):
        parse_cli_env_assignment("BARE_KEY")
    with pytest.raises(ValueError, match="reserved"):
        parse_cli_env_assignment("CUDA_VISIBLE_DEVICES=0")
    with pytest.raises(ValueError, match="reserved"):
        parse_cli_env_assignment("NVIDIA_VISIBLE_DEVICES=0")
    with pytest.raises(ValueError, match="reserved"):
        parse_cli_env_assignment("QEXP_TASK_ID=evil")
    with pytest.raises(ValueError, match="NUL"):
        parse_cli_env_assignment("FOO=bar\x00baz")
    with pytest.raises(ValueError, match="16384"):
        parse_cli_env_assignment("FOO=" + ("x" * 16385))

    # Key count and total size caps.
    with pytest.raises(ValueError, match="128 keys"):
        validate_explicit_env({f"K_{i}": "1" for i in range(129)})
    with pytest.raises(ValueError, match="65536 bytes"):
        validate_explicit_env({f"K_{i}": "x" * 16000 for i in range(5)})

    # Leading KEY=VAL extraction and `env` wrapper smuggling check.
    extracted, cmd = extract_leading_env_and_command(["FOO=1", "BAR=2", "python", "train.py"])
    assert extracted == {"FOO": "1", "BAR": "2"}
    assert cmd == ["python", "train.py"]

    with pytest.raises(ValueError, match="executable"):
        extract_leading_env_and_command(["FOO=1"])
    with pytest.raises(ValueError, match="reserved"):
        extract_leading_env_and_command(["CUDA_VISIBLE_DEVICES=0", "python", "train.py"])
    with pytest.raises(ValueError, match="via env"):
        extract_leading_env_and_command(["env", "CUDA_VISIBLE_DEVICES=0", "python", "train.py"])
    with pytest.raises(ValueError, match="via env"):
        extract_leading_env_and_command(["/usr/bin/env", "-u", "QEXP_TASK_ID", "python", "train.py"])

    # Secret-like key warnings list names only.
    assert secret_like_env_keys(["OPENAI_API_KEY", "FOO", "WANDB_API_KEY", "AWS_ACCESS_KEY_ID"]) == [
        "AWS_ACCESS_KEY_ID",
        "OPENAI_API_KEY",
        "WANDB_API_KEY",
    ]

    # Tampered digest fails closed.
    doc = build_operation_task_env(
        [{"task_id": "t1", "inherit_mode": "auto", "explicit_env": {"A": "1"}}],
        submitting_runtime_id=RUNTIME_A,
        captured_present={"PATH": "/bin"},
        captured_unset=sorted(CURATED_ENV_KEYS - {"PATH"}),
    )
    tampered = {**doc, "captured_present": {"PATH": "/evil"}}
    with pytest.raises(TaskEnvError, match="env_digest"):
        validate_operation_task_env(tampered)


def test_cli_run_parses_attached_env_inherit_flags_and_admission_baseline_preserves_task_env() -> None:
    prefix, payload = _split_run_argv(
        ["run", "-eFOO=bar", "--env", "BAZ=1=2", "--no-inherit-env", "--", "python", "train.py"]
    )
    assert prefix == ["run", "-eFOO=bar", "--env", "BAZ=1=2", "--no-inherit-env"]
    assert payload == ["--", "python", "train.py"]

    parsed = build_parser().parse_args(
        ["run", "-eFOO=bar", "--env", "BAZ=1=2", "--inherit-local-env", "--", "python", "train.py"]
    )
    assert parsed.env_assignments == ["FOO=bar", "BAZ=1=2"]
    assert parsed.inherit_env == "local"

    # admission_baseline() keeps top-level task_env for retained tasks and remaps task_ids cleanly.
    op = new_submission(
        operation_id="op1",
        kind="bulk",
        key="k1",
        raw_digest="raw1",
        machine="g1",
        target_group="exp",
        resolved_context={
            "task_ids": ["old1", "old2"],
            "task_specs": [],
            "create_group": False,
            "worker_set_additions": {},
            "group_precondition": {"exists": False, "revision": None, "worker_set_epoch": None},
            "planned_worker_set": ["g1"],
        },
    )
    op["submission"]["committed_at"] = "2026-01-01T00:00:00Z"
    op["submission"]["state"] = "committed"
    op["submission"]["commit_plan"]["group_membership_sequences"] = [1, 2]
    op["task_env"] = build_operation_task_env(
        [
            {"task_id": "old1", "inherit_mode": "none", "explicit_env": {"X": "1"}},
            {"task_id": "old2", "inherit_mode": "auto", "explicit_env": {"Y": "2"}},
        ],
        submitting_runtime_id=RUNTIME_A,
        captured_present={"PATH": "/bin"},
        captured_unset=sorted(CURATED_ENV_KEYS - {"PATH"}),
    )
    baseline = admission_baseline(op, {"old2": "000000000002"}, {"old2"})
    validated = validate_operation_task_env(baseline["task_env"], ["000000000002"])
    assert validated["tasks"] == [{"task_id": "000000000002", "inherit_mode": "auto", "explicit_env": {"Y": "2"}}]


def test_compaction_preserves_malformed_task_env_and_runner_hides_raw_path(tmp_path, monkeypatch, capsys) -> None:
    import os
    from types import SimpleNamespace

    from qqtools.plugins.qexp import runner as qexp_runner
    from qqtools.plugins.qexp.runtime import submission_plan

    op = new_submission(
        operation_id="op-bad",
        kind="bulk",
        key="k-bad",
        raw_digest="raw-bad",
        machine="g1",
        target_group="exp",
        resolved_context={
            "task_ids": ["old1", "old2"],
            "task_specs": [],
            "create_group": False,
            "worker_set_additions": {},
            "group_precondition": {"exists": False, "revision": None, "worker_set_epoch": None},
            "planned_worker_set": ["g1"],
        },
    )
    op["submission"]["committed_at"] = "2026-01-01T00:00:00Z"
    op["submission"]["state"] = "committed"
    op["submission"]["commit_plan"]["group_membership_sequences"] = [1, 2]
    malformed = {"version": 1, "tampered": True}
    op["task_env"] = malformed
    baseline = admission_baseline(op, {"old2": "000000000002"}, {"old2"})
    assert baseline["task_env"] == malformed

    # _run_guardian must never expose resolved PATH values in stderr.
    monkeypatch.setenv("PATH", "/secret/custom/bin:/usr/bin")
    monkeypatch.setattr(qexp_runner, "_configure_process_group_guardian", lambda _pid: None)
    code = qexp_runner._run_guardian(["definitely_missing_binary_xyz"], os.getpid())
    assert code == 127
    err = capsys.readouterr().err
    assert "set, 2 dirs" in err
    assert "/secret/custom/bin" not in err

    # Non-mapping registration/identity fields must degrade safely to None.
    cfg = SimpleNamespace(shared_root=tmp_path / ".qexp", runtime_root=tmp_path / "rt", machine_name="g1")
    monkeypatch.setattr(qexp_runner, "read_registration_document", lambda _cfg: {"registration": "corrupt"})
    assert qexp_runner._resolve_executing_runtime_id(cfg) is None
    monkeypatch.setattr(
        "qqtools.plugins.qexp.runtime.registration_protocol.read_registration_document",
        lambda _cfg: {"registration": "corrupt"},
    )
    assert submission_plan._resolve_submitting_runtime_id(cfg) is None
