from __future__ import annotations

import configparser
import importlib.machinery
import importlib.util
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.ci import run_preflight

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def entry(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    loader = importlib.machinery.SourceFileLoader("qqtools_dev_entry", str(ROOT / "scripts/dev"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def test_tool_pins_match_script_tox_and_ci():
    script = (ROOT / "scripts/dev").read_text()
    metadata = script.split("# /// script\n", 1)[1].split("# ///", 1)[0]
    config = tomllib.loads("\n".join(line.removeprefix("# ") for line in metadata.splitlines()))
    pins = set(config["dependencies"])
    assert {pin.split("==")[0] for pin in pins} == {"tox", "tox-uv", "uv"}
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    for name in ("dev", "ci-preflight"):
        assert {dep for dep in extras[name] if dep.split("==")[0] in {"tox", "tox-uv", "uv"}} == pins
    tox_config = configparser.ConfigParser(interpolation=None)
    tox_config.read(ROOT / "tox.ini")
    assert set(tox_config["tox"]["requires"].split()) == pins


@pytest.mark.parametrize("args", [["-q"], ["-k", "retry"], ["tests/unit/example.py::test_retry", "-q"]])
def test_entry_forwards_pytest_arguments_and_exit_code(entry, monkeypatch, args):
    calls = []

    def run(command):
        calls.append(command)
        return 5

    monkeypatch.setattr(entry, "run", run)
    monkeypatch.setattr(entry, "resolve_worker_count", lambda *, cap: cap)
    assert entry.main(["test", *args]) == 5
    assert calls == [
        [
            str(entry.unit_python()),
            "-m",
            "pytest",
            "-o",
            "testpaths=tests/unit",
            "-n",
            "2",
            *args,
        ]
    ]


def test_entry_test_respects_worker_env_override_and_explicit_n_flag(entry, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(entry, "run", lambda command: calls.append(command) or 0)

    monkeypatch.setenv("QQTOOLS_TEST_WORKERS", "4")
    assert entry.main(["test", "-q"]) == 0
    assert calls[-1][-3:] == ["-n", "4", "-q"]

    monkeypatch.setenv("QQTOOLS_TEST_WORKERS", "1")
    assert entry.main(["test", "-q"]) == 0
    assert calls[-1][-2:] == ["testpaths=tests/unit", "-q"]

    monkeypatch.setenv("QQTOOLS_TEST_WORKERS", "4")
    for explicit in (["-n", "2", "-q"], ["-n0", "-q"], ["--numprocesses=3", "-q"]):
        assert entry.main(["test", *explicit]) == 0
        assert calls[-1][-len(explicit) - 1 :] == ["testpaths=tests/unit", *explicit]

    monkeypatch.setenv("QQTOOLS_TEST_WORKERS", "invalid")
    assert entry.main(["test", "-q"]) == 2
    assert "QQTOOLS_TEST_WORKERS" in capsys.readouterr().err


def test_tox_work_dir_is_shared_in_user_data_dir(entry, monkeypatch, tmp_path):
    monkeypatch.delenv("QQTOOLS_TOX_WORK_DIR", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setattr(entry.Path, "home", lambda: tmp_path / "home")
    first = entry.tox_work_dir()
    assert first == tmp_path / "home" / ".local" / "share" / "qqtools" / "tox"
    monkeypatch.setattr(entry, "ROOT", tmp_path / "other-checkout")
    assert entry.tox_work_dir() == first

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    assert entry.tox_work_dir() == tmp_path / "xdg-data" / "qqtools" / "tox"

    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path / "custom-tox"))
    assert entry.tox_work_dir() == tmp_path / "custom-tox"


@pytest.mark.parametrize("command", ["env", "preflight"])
def test_gate_and_env_reject_extra_arguments(entry, command):
    with pytest.raises(SystemExit) as exc:
        entry.main([command, "-k", "retry"])
    assert exc.value.code == 2


def test_prerequisite_failure_prevents_tox_setup(entry, monkeypatch):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: "missing prerequisite")
    monkeypatch.setattr(entry, "run", lambda _: pytest.fail("tox must not start"))
    assert entry.main(["preflight"]) == 1


def test_non_313_runner_fails_before_commands(monkeypatch, capsys):
    # Preserve the attributes supplied by the real version_info object.
    class Version(tuple):
        major = 3
        minor = 12

    monkeypatch.setattr(run_preflight, "sys", SimpleNamespace(version_info=Version((3, 12)), stderr=sys.stderr))
    monkeypatch.setattr(run_preflight, "_commands", lambda *_args: (("must-not-run",),))
    assert run_preflight.main([]) == 1
    assert "./scripts/dev preflight" in capsys.readouterr().err


@pytest.mark.parametrize("platform,expected", [("darwin", "Linux"), ("linux", None)])
def test_platform_prerequisites(monkeypatch, platform, expected):
    monkeypatch.setattr(run_preflight, "sys", SimpleNamespace(version_info=(3, 13), platform=platform))
    result = run_preflight.check_prerequisites()
    if expected is None:
        assert result is None
    else:
        assert expected in result


def test_release_source_profile_runs_exact_release_validator_and_slow_integration_nodes(monkeypatch):
    commands = []
    monkeypatch.setattr(run_preflight, "check_prerequisites", lambda: None)
    monkeypatch.setattr(
        run_preflight.subprocess,
        "run",
        lambda command, **kwargs: commands.append(command) or SimpleNamespace(returncode=0),
    )

    assert (
        run_preflight.main(
            [
                "--profile",
                "release-source",
                "--release-base",
                "base",
                "--release-head",
                "head",
                "--release-actor",
                "kzhoa",
            ]
        )
        == 0
    )

    rendered = [" ".join(command) for command in commands]
    validator = next(index for index, command in enumerate(rendered) if "check_release_commit.py validate" in command)
    common = next(index for index, command in enumerate(rendered) if "ruff check" in command)
    slow_integration = next(
        index for index, command in enumerate(rendered) if "test_qexp_live_progress.py::" in command
    )
    assert validator < common < slow_integration
    assert all(node in commands[slow_integration] for node in run_preflight.RELEASE_SLOW_INTEGRATION_NODES)
    assert "--durations=20" in commands[slow_integration]
    assert not any("qexp_integration_gate.py" in command for command in rendered)
    assert not any("--lifecycle-gate=representative" in command for command in rendered)


@pytest.mark.parametrize(
    "argv",
    [
        ["--profile", "release"],
        [
            "--profile",
            "release",
            "--release-base",
            "base",
            "--release-head",
            "head",
            "--release-actor",
            "kzhoa",
        ],
    ],
)
def test_legacy_in_process_release_profile_fails_closed_and_redirects_to_dev_preflight(monkeypatch, capsys, argv):
    monkeypatch.setattr(run_preflight, "check_prerequisites", lambda: None)
    monkeypatch.setattr(
        run_preflight.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("in-process --profile release must never execute commands"),
    )

    with pytest.raises(SystemExit) as exc_info:
        run_preflight.main(argv)

    assert exc_info.value.code == 2
    assert "./scripts/dev preflight --profile release" in capsys.readouterr().err


def test_feature_preflight_reports_twenty_integration_durations_and_excludes_slow_nodes():
    commands = run_preflight._commands("feature", None, None, None)
    integration = next(command for command in commands if "tests/integration" in command)
    assert "--durations=20" in integration
    assert "not slow and not gpu and not ddp" in integration
    assert not any(node in command for command in commands for node in run_preflight.RELEASE_SLOW_INTEGRATION_NODES)


def test_feature_preflight_include_live_progress_slow_appends_only_qpipeline_live_progress_node(monkeypatch):
    commands = run_preflight._commands("feature", None, None, None, include_live_progress_slow=True)
    assert commands[-1] == (
        run_preflight.PYTHON,
        "-m",
        "pytest",
        run_preflight.QPIPELINE_LIVE_PROGRESS_SLOW_NODE,
        "-q",
    )
    other_slow_nodes = set(run_preflight.RELEASE_SLOW_INTEGRATION_NODES) - {
        run_preflight.QPIPELINE_LIVE_PROGRESS_SLOW_NODE
    }
    assert not any(node in command for command in commands for node in other_slow_nodes)

    executed: list[tuple[str, ...]] = []
    monkeypatch.setattr(run_preflight, "check_prerequisites", lambda: None)
    monkeypatch.setattr(
        run_preflight.subprocess,
        "run",
        lambda command, **_kwargs: executed.append(command) or SimpleNamespace(returncode=0),
    )
    assert run_preflight.main(["--profile", "feature", "--include-live-progress-slow"]) == 0
    assert executed[-1] == (
        run_preflight.PYTHON,
        "-m",
        "pytest",
        run_preflight.QPIPELINE_LIVE_PROGRESS_SLOW_NODE,
        "-q",
    )


@pytest.mark.parametrize(
    "argv",
    [
        [
            "--profile",
            "release-source",
            "--release-base",
            "base",
            "--release-head",
            "head",
            "--release-actor",
            "kzhoa",
            "--include-live-progress-slow",
        ],
        [
            "--profile",
            "release",
            "--include-live-progress-slow",
        ],
    ],
)
def test_include_live_progress_slow_is_rejected_outside_feature_profile(monkeypatch, argv):
    monkeypatch.setattr(run_preflight, "check_prerequisites", lambda: None)
    monkeypatch.setattr(
        run_preflight.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("invalid --include-live-progress-slow combination must not run commands"),
    )
    with pytest.raises(SystemExit) as exc_info:
        run_preflight.main(argv)
    assert exc_info.value.code == 2


def test_release_source_profile_requires_complete_release_identity(monkeypatch):
    monkeypatch.setattr(run_preflight, "check_prerequisites", lambda: None)

    with pytest.raises(SystemExit) as exc_info:
        run_preflight.main(["--profile", "release-source"])

    assert exc_info.value.code == 2


def test_existing_incompatible_shared_environment_is_preserved(entry, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    venv = tmp_path / "unit"
    venv.mkdir()
    sentinel = venv / "keep.txt"
    sentinel.write_text("existing environment")
    assert entry.main(["env"]) == 1
    assert sentinel.read_text() == "existing environment"
    assert "Missing" in capsys.readouterr().err


def test_existing_shared_environment_is_reused_and_explicitly_targeted(entry, monkeypatch, tmp_path):
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    python = tmp_path / "unit" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "unrelated"))

    def probe_and_freeze(command, **kwargs):
        if command[0] == "uv":
            assert command == [
                "uv",
                "pip",
                "freeze",
                "--python",
                str(python),
                "--exclude-editable",
                "--exclude",
                "qqtools",
            ]
            kwargs["stdout"].write(b"torch==2.8.0+cu128\n")
        else:
            assert command[0] == str(python)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(entry.subprocess, "run", probe_and_freeze)
    calls = []

    def install(command):
        assert Path(command[6]).read_text() == "torch==2.8.0+cu128\n"
        calls.append(command)
        return 0

    monkeypatch.setattr(entry, "run", install)
    assert entry.main(["env"]) == 0
    (command,) = calls
    assert command[:6] == ["uv", "pip", "install", "--python", str(python), "--constraints"]
    assert command[7:] == ["-e", ".[full]", "pytest-xdist"]
    assert not (tmp_path / ".venv").exists()


@pytest.mark.parametrize("argv", [["preflight"], ["preflight", "--profile", "feature"]])
def test_preflight_reuses_unit_environment(entry, monkeypatch, argv):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    commands = []
    monkeypatch.setattr(entry, "run", lambda command: commands.append(command) or 0)
    assert entry.main(argv) == 0
    assert commands == [
        [
            str(entry.unit_python()),
            "scripts/ci/run_preflight.py",
        ]
    ]


@pytest.mark.parametrize(
    "argv",
    [
        ["preflight", "--release-actor", "kzhoa"],
        ["preflight", "--release-base", "HEAD^"],
        ["preflight", "--release-head", "HEAD"],
        ["preflight", "--profile", "feature", "--release-actor", "kzhoa"],
        ["preflight", "--profile", "feature", "--release-base", ""],
        ["preflight", "--profile", "feature", "-q"],
        ["preflight", "--"],
    ],
)
def test_feature_preflight_rejects_release_identity_flags_and_passthrough_args(entry, monkeypatch, argv):
    monkeypatch.setattr(entry, "run", lambda _: pytest.fail("tox must not start"))
    with pytest.raises(SystemExit) as exc_info:
        entry.main(argv)
    assert exc_info.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["preflight", "--profile", "release", "-k", "li01"],
        ["preflight", "--profile", "release", "tests/unit/test_dev_entry.py"],
        ["preflight", "--profile", "release", "--", "-q"],
        ["preflight", "--profile", "release", "--"],
        ["preflight", "--profile", "release", "--durations=5"],
        ["preflight", "--profile", "release", "--release-actor", "kzhoa", "-q"],
    ],
)
def test_release_preflight_rejects_pytest_selection_and_passthrough_arguments(entry, monkeypatch, argv):
    monkeypatch.setattr(entry, "run", lambda _: pytest.fail("tox must not start"))
    with pytest.raises(SystemExit) as exc_info:
        entry.main(argv)
    assert exc_info.value.code == 2


@pytest.mark.parametrize("env_actor,cli_args", [(None, []), ("   ", []), ("kzhoa", ["--release-actor", "   "])])
def test_release_preflight_fails_closed_when_actor_is_missing_or_empty(entry, monkeypatch, capsys, env_actor, cli_args):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    monkeypatch.setattr(entry, "run", lambda _: pytest.fail("tox must not start"))
    if env_actor is None:
        monkeypatch.delenv("GITHUB_ACTOR", raising=False)
    else:
        monkeypatch.setenv("GITHUB_ACTOR", env_actor)

    assert entry.main(["preflight", "--profile", "release", *cli_args]) == 1
    assert "--release-actor kzhoa" in capsys.readouterr().err


def test_release_preflight_uses_github_actor_when_set_and_prefers_explicit_override(entry, monkeypatch):
    refs = {"HEAD": "head_sha_111", "head_sha_111^": "parent_sha_000"}
    monkeypatch.setattr(entry, "_resolve_git_commit", lambda ref, **_kw: refs[ref])

    monkeypatch.setenv("GITHUB_ACTOR", "  ci-actor  ")
    assert entry.resolve_release_identity(None, None, None) == ("parent_sha_000", "head_sha_111", "ci-actor")
    assert entry.resolve_release_identity(None, None, "kzhoa") == ("parent_sha_000", "head_sha_111", "kzhoa")


def test_release_preflight_defaults_base_to_resolved_release_head_parent(entry, monkeypatch):
    refs = {
        "release-candidate": "candidate_head_sha",
        "candidate_head_sha^": "candidate_parent_sha",
    }

    def resolve_commit(ref, **_kwargs):
        if ref not in refs:
            raise AssertionError(f"unexpected ref lookup: {ref}")
        return refs[ref]

    monkeypatch.setattr(entry, "_resolve_git_commit", resolve_commit)
    assert entry.resolve_release_identity(None, "release-candidate", "kzhoa") == (
        "candidate_parent_sha",
        "candidate_head_sha",
        "kzhoa",
    )


def test_release_preflight_fails_closed_for_parentless_root_commit_default_base(entry, monkeypatch, capsys):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    monkeypatch.setattr(entry, "run", lambda _: pytest.fail("tox must not start"))

    def fake_git_run(command, **_kwargs):
        ref = command[-1]
        if ref in {"root-commit", "root_sha_111^{commit}"}:
            return SimpleNamespace(returncode=0, stdout="root_sha_111\n", stderr="")
        return SimpleNamespace(returncode=128, stdout="", stderr=f"fatal: Needed a single revision ({ref})")

    monkeypatch.setattr(entry.subprocess, "run", fake_git_run)

    assert (
        entry.main(["preflight", "--profile", "release", "--release-head", "root-commit", "--release-actor", "kzhoa"])
        == 1
    )
    stderr = capsys.readouterr().err
    assert "release preflight error:" in stderr
    assert "default --release-base (<release-head>^)" in stderr


@pytest.mark.parametrize(
    "cli_args",
    [
        ["--release-base", "nonexistent-base-ref"],
        ["--release-base", "0000000000000000000000000000000000000000"],
        ["--release-base", "   "],
        ["--release-head", "nonexistent-head-ref"],
        ["--release-head", "0000000"],
    ],
)
def test_release_preflight_fails_closed_on_unresolvable_or_zero_git_refs(entry, monkeypatch, capsys, cli_args):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    monkeypatch.setattr(entry, "run", lambda _: pytest.fail("tox must not start"))

    def fake_git_run(command, **_kwargs):
        ref = command[-1]
        if ref in {"HEAD", "HEAD^{commit}", "head_sha^{commit}"}:
            return SimpleNamespace(returncode=0, stdout="head_sha\n", stderr="")
        return SimpleNamespace(returncode=128, stdout="", stderr=f"fatal: Needed a single revision ({ref})")

    monkeypatch.setattr(entry.subprocess, "run", fake_git_run)

    assert entry.main(["preflight", "--profile", "release", "--release-actor", "kzhoa", *cli_args]) == 1
    assert "release preflight error:" in capsys.readouterr().err


def test_release_preflight_runs_two_isolated_stages_and_preserves_explicit_base(entry, monkeypatch):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    refs = {
        "HEAD": "resolved_head_sha",
        "resolved_head_sha^": "default_parent_sha",
        "series_base_ref": "explicit_series_base_sha",
    }
    monkeypatch.setattr(entry, "_resolve_git_commit", lambda ref, **_kw: refs[ref])

    calls = []
    monkeypatch.setattr(entry, "run", lambda command: calls.append(command) or 0)

    assert entry.main(["preflight", "--profile", "release", "--release-actor", "kzhoa"]) == 0
    workdir = str(entry.tox_work_dir())
    assert calls == [
        [
            str(entry.unit_python()),
            "scripts/ci/run_preflight.py",
            "--profile",
            "release-source",
            "--release-base",
            "default_parent_sha",
            "--release-head",
            "resolved_head_sha",
            "--release-actor",
            "kzhoa",
        ],
        [
            sys.executable,
            "-m",
            "tox",
            "run",
            "--workdir",
            workdir,
            "-e",
            "qexp-integration",
        ],
    ]

    calls.clear()
    assert (
        entry.main(
            [
                "preflight",
                "--profile",
                "release",
                "--release-base",
                "series_base_ref",
                "--release-actor",
                "kzhoa",
            ]
        )
        == 0
    )
    assert "--release-base" in calls[0]
    assert calls[0][calls[0].index("--release-base") + 1] == "explicit_series_base_sha"
    assert len(calls) == 2


def test_release_preflight_stops_after_stage_one_failure_without_running_qexp_stage(entry, monkeypatch):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    monkeypatch.setattr(
        entry,
        "resolve_release_identity",
        lambda *_args, **_kwargs: ("base_sha", "head_sha", "kzhoa"),
    )
    calls = []
    monkeypatch.setattr(entry, "run", lambda command: calls.append(command) or 3)

    assert entry.main(["preflight", "--profile", "release", "--release-actor", "kzhoa"]) == 3
    assert len(calls) == 1
    assert calls[0][:2] == [str(entry.unit_python()), "scripts/ci/run_preflight.py"]


def test_release_preflight_propagates_stage_two_failure(entry, monkeypatch):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    monkeypatch.setattr(
        entry,
        "resolve_release_identity",
        lambda *_args, **_kwargs: ("base_sha", "head_sha", "kzhoa"),
    )
    results = iter((0, 5))
    calls = []
    monkeypatch.setattr(entry, "run", lambda command: calls.append(command) or next(results))

    assert entry.main(["preflight", "--profile", "release", "--release-actor", "kzhoa"]) == 5
    assert len(calls) == 2
    assert calls[1][calls[1].index("-e") + 1] == "qexp-integration"


@pytest.mark.parametrize(
    "stages,return_value",
    [
        ((("release-source", ["tox", "-e", "unit"]),), 0),
        ((("qexp-integration", ["tox", "-e", "qexp-integration"]),), 0),
        (
            (
                ("qexp-integration", ["tox", "-e", "qexp-integration"]),
                ("release-source", ["tox", "-e", "unit"]),
            ),
            0,
        ),
        (
            (
                ("release-source", []),
                ("qexp-integration", ["tox", "-e", "qexp-integration"]),
            ),
            0,
        ),
        (
            (
                ("release-source", ["tox", "-e", "unit"]),
                ("qexp-integration", ["tox", "-e", "qexp-integration"]),
            ),
            None,
        ),
        (
            (
                ("release-source", ["tox", "-e", "unit"]),
                ("qexp-integration", ["tox", "-e", "qexp-integration"]),
            ),
            False,
        ),
    ],
)
def test_release_preflight_rejects_missing_skipped_or_unexecuted_stages(entry, monkeypatch, stages, return_value):
    monkeypatch.setattr(entry, "run", lambda _command: return_value)
    assert entry._run_release_preflight(stages) == 1


def test_feature_qexp_checks_share_one_process_and_release_source_does_not_repeat_them():
    paths = {
        "tests/integration/qexp/test_resource_isolation.py",
        "tests/integration/qexp/test_store_crash_boundaries.py",
        "tests/integration/qexp/test_machine_lab.py",
    }
    feature = run_preflight._commands("feature", None, None, None)
    selected = [command for command in feature if paths.intersection(command)]
    assert len(selected) == 1
    assert paths.issubset(selected[0])
    release_source = run_preflight._commands("release-source", "base", "head", "kzhoa")
    assert not any(paths.intersection(command) for command in release_source)
    assert not any("scripts/qexp_integration_gate.py" in command for command in release_source)


@pytest.mark.parametrize("argv", [["preflight", "--full"], ["preflight", "--profile", "feature", "--full"]])
def test_feature_full_preflight_runs_two_isolated_stages_without_release_identity(entry, monkeypatch, argv):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    calls = []
    monkeypatch.setattr(entry, "run", lambda command: calls.append(command) or 0)

    assert entry.main(argv) == 0
    workdir = str(entry.tox_work_dir())
    assert calls == [
        [
            str(entry.unit_python()),
            "scripts/ci/run_preflight.py",
            "--profile",
            "feature",
            "--include-slow-integration",
        ],
        [
            sys.executable,
            "-m",
            "tox",
            "run",
            "--workdir",
            workdir,
            "-e",
            "qexp-integration",
        ],
    ]
    rendered = [" ".join(command) for command in calls]
    assert not any("--release-" in command for command in rendered)
    assert not any("check_release_commit.py" in command for command in rendered)


def test_feature_full_preflight_stops_after_stage_one_failure_and_propagates_stage_two_failure(entry, monkeypatch):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    calls = []
    monkeypatch.setattr(entry, "run", lambda command: calls.append(command) or 4)

    assert entry.main(["preflight", "--full"]) == 4
    assert len(calls) == 1
    assert calls[0][:2] == [str(entry.unit_python()), "scripts/ci/run_preflight.py"]

    calls.clear()
    results = iter((0, 7))
    monkeypatch.setattr(entry, "run", lambda command: calls.append(command) or next(results))
    assert entry.main(["preflight", "--full"]) == 7
    assert len(calls) == 2
    assert calls[1][calls[1].index("-e") + 1] == "qexp-integration"


@pytest.mark.parametrize(
    "argv",
    [
        ["preflight", "--profile", "release", "--full"],
        ["preflight", "--profile", "release", "--full", "--release-actor", "kzhoa"],
    ],
)
def test_release_preflight_rejects_full_flag(entry, monkeypatch, capsys, argv):
    monkeypatch.setattr(entry, "run", lambda _: pytest.fail("tox must not start"))
    with pytest.raises(SystemExit) as exc_info:
        entry.main(argv)
    assert exc_info.value.code == 2
    assert "--full cannot be combined with --profile release" in capsys.readouterr().err


def test_feature_preflight_include_slow_integration_runs_release_slow_nodes_without_release_commit_check(monkeypatch):
    commands = run_preflight._commands("feature", None, None, None, include_slow_integration=True)
    rendered = [" ".join(command) for command in commands]
    assert not any("check_release_commit.py" in command for command in rendered)
    assert not any("--lifecycle-gate=representative" in command for command in rendered)
    slow_integration = next(
        index for index, command in enumerate(rendered) if "test_qexp_live_progress.py::" in command
    )
    assert all(node in commands[slow_integration] for node in run_preflight.RELEASE_SLOW_INTEGRATION_NODES)
    assert "--durations=20" in commands[slow_integration]

    executed: list[tuple[str, ...]] = []
    monkeypatch.setattr(run_preflight, "check_prerequisites", lambda: None)
    monkeypatch.setattr(
        run_preflight.subprocess,
        "run",
        lambda command, **_kwargs: executed.append(command) or SimpleNamespace(returncode=0),
    )
    assert run_preflight.main(["--profile", "feature", "--include-slow-integration"]) == 0
    assert executed == list(commands)


@pytest.mark.parametrize(
    "argv",
    [
        [
            "--profile",
            "release-source",
            "--release-base",
            "base",
            "--release-head",
            "head",
            "--release-actor",
            "kzhoa",
            "--include-slow-integration",
        ],
        [
            "--profile",
            "release",
            "--include-slow-integration",
        ],
        [
            "--profile",
            "feature",
            "--include-slow-integration",
            "--include-live-progress-slow",
        ],
    ],
)
def test_include_slow_integration_rejects_invalid_combinations(monkeypatch, argv):
    monkeypatch.setattr(run_preflight, "check_prerequisites", lambda: None)
    monkeypatch.setattr(
        run_preflight.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("invalid --include-slow-integration combination must not run commands"),
    )
    with pytest.raises(SystemExit) as exc_info:
        run_preflight.main(argv)
    assert exc_info.value.code == 2


def test_test_and_preflight_never_provision_missing_environment(entry, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    monkeypatch.setattr(entry.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected process"))
    assert entry.main(["test"]) == 1
    assert entry.main(["preflight"]) == 1
    assert not (tmp_path / "unit").exists()
    assert "./scripts/dev env" in capsys.readouterr().err


def test_direct_run_selects_current_worktree_and_bounds_threads(entry, monkeypatch, tmp_path):
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k unrelated")
    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    monkeypatch.setattr(entry, "valid_environment", lambda python: True)
    calls = []

    def capture(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(entry.subprocess, "run", capture)
    assert entry.main(["test", "-n0", "tests/unit"]) == 7
    ((command, kwargs),) = calls
    assert command == [str(entry.unit_python()), "-m", "pytest", "-o", "testpaths=tests/unit", "-n0", "tests/unit"]
    env = kwargs["env"]
    assert env["PYTHONPATH"] == str(ROOT / "src")
    assert env["VIRTUAL_ENV"] == str(tmp_path / "unit")
    assert env["OMP_NUM_THREADS"] == "1"
    assert "PYTEST_ADDOPTS" not in env


def test_preflight_rejects_incomplete_environment_without_installing(entry, monkeypatch):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    monkeypatch.setattr(entry, "valid_environment", lambda python: True)
    monkeypatch.setattr(entry, "full_dependencies_ready", lambda python: False)
    monkeypatch.setattr(entry.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected process"))
    assert entry.main(["preflight", "--full"]) == 1
