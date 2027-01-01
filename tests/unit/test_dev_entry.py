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
from scripts.ci.dev_profiles import EnvironmentMetadata

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def entry(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.delenv("QQTOOLS_DEV_PROFILE", raising=False)
    monkeypatch.delenv("QQTOOLS_DEV_HELD_LOCKS", raising=False)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path / "tox-work"))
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


def _write_synthetic_profiles(root: Path) -> None:
    (root / "dev-profiles.toml").write_text(
        """
default_profile = "cu128"

[profiles.cu128]
description = "Synthetic cu128 profile"
python = "3.13"
platforms = ["linux-x86_64-gnu"]
extras = ["full"]
extra_deps = ["pytest-xdist"]
cuda_family = "cu12"
constraints = ["torch==2.9.1", "triton==3.5.1"]

[profiles.cu132]
description = "Synthetic cu132 profile"
python = "3.13"
platforms = ["linux-x86_64-gnu"]
extras = ["full"]
extra_deps = ["pytest-xdist"]
cuda_family = "cu13"
constraints = ["torch==2.15.0", "triton==3.9.0"]

[profiles.qexp-minimal]
description = "Minimal qexp gate"
role = "qexp-minimal"
python = "3.13"
deps = ["pytest", "pytest-xdist", "PyYAML"]
constraints = []
forbid = ["qqtools", "rich", "torch", "triton"]
forbid_prefixes = ["nvidia-", "cuda-"]
""",
        encoding="utf-8",
    )


def test_existing_incompatible_shared_environment_is_preserved(entry, monkeypatch, tmp_path, capsys):
    _write_synthetic_profiles(tmp_path)
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    venv = tmp_path / "unit"
    venv.mkdir()
    sentinel = venv / "keep.txt"
    sentinel.write_text("existing environment")
    assert entry.main(["env"]) == 1
    assert sentinel.read_text() == "existing environment"
    assert "Missing" in capsys.readouterr().err


def test_existing_shared_environment_is_reused_dependency_only_with_primary_constraints(entry, monkeypatch, tmp_path):
    _write_synthetic_profiles(tmp_path)
    (tmp_path / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("UV_TORCH_BACKEND", "cpu")
    monkeypatch.setattr(entry, "profile_matches_platform", lambda _profile: True)
    python = tmp_path / "unit" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "unrelated"))

    inspect_calls = 0

    def fake_inspect(_py, reqs=()):
        nonlocal inspect_calls
        inspect_calls += 1
        if inspect_calls == 1:
            return EnvironmentMetadata(
                installed={"torch": "2.9.1", "triton": "3.5.1", "nvidia-cuda-runtime-cu12": "12.8.90"},
                markers={r: True for r in reqs},
            )
        installed = {
            "torch": "2.9.1",
            "triton": "3.5.1",
            "nvidia-cuda-runtime-cu12": "12.8.90",
            "pyyaml": "6.0.5",
            "scipy": "1.18.1",
            "rich": "15.0.0",
            "matplotlib": "3.11.2",
            "pandas": "3.1.2",
            "lmdb": "3.0.0",
            "tqdm": "4.70.2",
            "requests": "2.34.2",
            "scikit-learn": "1.10.0",
            "prompt-toolkit": "3.0.53",
            "psutil": "7.2.2",
            "nvidia-ml-py": "13.620.70",
            "tox": "4.61.5",
            "tox-uv": "1.36.0",
            "uv": "0.12.16",
            "pytest": "9.2.0",
            "pytest-xdist": "3.9.0",
            "ruff": "0.17.7",
            "build": "1.6.1",
            "jsonschema": "4.26.0",
        }
        return EnvironmentMetadata(installed=installed, markers={r: True for r in reqs})

    monkeypatch.setattr(entry, "inspect_environment_metadata", fake_inspect)
    monkeypatch.setattr(entry, "_prepare_qexp_minimal_venv", lambda _profile, *, no_wait=False: 0)

    def fake_subprocess(command, **kwargs):
        if command[:3] == ["uv", "pip", "freeze"]:
            return SimpleNamespace(returncode=0, stdout=b"torch==2.9.1\ntriton==3.5.1\n", stderr=b"")
        if "--dry-run" in command:
            assert command[:5] == ["uv", "--color", "never", "pip", "install"]
            assert "UV_TORCH_BACKEND" not in kwargs["env"]
            assert kwargs["env"].get("NO_COLOR") == "1"
            return SimpleNamespace(returncode=0, stdout="", stderr="Would install 1 package\n + rich==15.0.0\n")
        if command[:3] == ["uv", "pip", "check"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        assert command[0] == str(python)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(entry.subprocess, "run", fake_subprocess)
    calls = []

    def install(command):
        assert "UV_TORCH_BACKEND" not in entry.os.environ
        constraints_text = Path(command[6]).read_text(encoding="utf-8")
        assert "torch==2.9.1" in constraints_text
        assert "triton==3.5.1" in constraints_text
        calls.append(command)
        return 0

    monkeypatch.setattr(entry, "run", install)
    assert entry.main(["env"]) == 0
    (command,) = calls
    assert command[:6] == ["uv", "pip", "install", "--python", str(python), "--constraints"]
    assert command[7:] == ["-r", "pyproject.toml", "--extra", "full", "pytest-xdist"]
    assert "-e" not in command
    assert entry.os.environ.get("UV_TORCH_BACKEND") == "cpu"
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


def test_release_preflight_runs_two_isolated_stages_and_preserves_explicit_base(entry, monkeypatch, tmp_path):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    monkeypatch.setattr(entry, "valid_environment", lambda _py, _exp=(3, 13): True)
    monkeypatch.setattr(entry, "qexp_minimal_ready", lambda _py, _profile, **_kw: True)
    report_dir = tmp_path / "qexp-run-1"
    monkeypatch.setattr(entry, "_allocate_qexp_report_dir", lambda: report_dir)
    refs = {
        "HEAD": "resolved_head_sha",
        "resolved_head_sha^": "default_parent_sha",
        "series_base_ref": "explicit_series_base_sha",
    }
    monkeypatch.setattr(entry, "_resolve_git_commit", lambda ref, **_kw: refs[ref])

    calls = []
    monkeypatch.setattr(entry, "run", lambda command: calls.append(command) or 0)

    assert entry.main(["preflight", "--profile", "release", "--release-actor", "kzhoa"]) == 0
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
            str(entry.qexp_minimal_python()),
            "scripts/qexp_integration_gate.py",
            "--check-minimal-env",
        ],
        [
            str(entry.qexp_minimal_python()),
            "scripts/qexp_integration_gate.py",
            "--budget-seconds",
            "600",
            "--report-dir",
            str(report_dir),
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
    assert len(calls) == 3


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
    monkeypatch.setattr(entry, "valid_environment", lambda _py, _exp=(3, 13): True)
    monkeypatch.setattr(entry, "qexp_minimal_ready", lambda _py, _profile, **_kw: True)
    monkeypatch.setattr(
        entry,
        "resolve_release_identity",
        lambda *_args, **_kwargs: ("base_sha", "head_sha", "kzhoa"),
    )
    results = iter((0, 0, 5))
    calls = []
    monkeypatch.setattr(entry, "run", lambda command: calls.append(command) or next(results))

    assert entry.main(["preflight", "--profile", "release", "--release-actor", "kzhoa"]) == 5
    assert len(calls) == 3
    assert calls[1] == [str(entry.qexp_minimal_python()), "scripts/qexp_integration_gate.py", "--check-minimal-env"]
    assert calls[2][:4] == [
        str(entry.qexp_minimal_python()),
        "scripts/qexp_integration_gate.py",
        "--budget-seconds",
        "600",
    ]


@pytest.mark.parametrize(
    "stages,return_value",
    [
        ((("release-source", (["python", "run_preflight.py"],)),), 0),
        ((("qexp-integration", (["python", "scripts/qexp_integration_gate.py"],)),), 0),
        (
            (
                ("qexp-integration", (["python", "scripts/qexp_integration_gate.py"],)),
                ("release-source", (["python", "run_preflight.py"],)),
            ),
            0,
        ),
        (
            (
                ("release-source", ()),
                ("qexp-integration", (["python", "scripts/qexp_integration_gate.py"],)),
            ),
            0,
        ),
        (
            (
                ("release-source", (["python", "run_preflight.py"],)),
                ("qexp-integration", (["python", "scripts/qexp_integration_gate.py"],)),
            ),
            None,
        ),
        (
            (
                ("release-source", (["python", "run_preflight.py"],)),
                ("qexp-integration", (["python", "scripts/qexp_integration_gate.py"],)),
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
        "tests/integration/qexp/test_entrypoint_isolation.py",
        "tests/integration/qexp/p0/test_storage_cas_and_mount.py",
        "tests/integration/qexp/p0/test_project_truth_and_protocols.py",
        "tests/integration/qexp/p0/test_agent_protocols.py",
    }
    feature = run_preflight._commands("feature", None, None, None)
    selected = [command for command in feature if paths.intersection(command)]
    assert len(selected) == 1
    assert paths.issubset(selected[0])
    release_source = run_preflight._commands("release-source", "base", "head", "kzhoa")
    assert not any(paths.intersection(command) for command in release_source)
    assert not any("scripts/qexp_integration_gate.py" in command for command in release_source)


@pytest.mark.parametrize("argv", [["preflight", "--full"], ["preflight", "--profile", "feature", "--full"]])
def test_feature_full_preflight_runs_two_isolated_stages_without_release_identity(entry, monkeypatch, tmp_path, argv):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    monkeypatch.setattr(entry, "valid_environment", lambda _py, _exp=(3, 13): True)
    monkeypatch.setattr(entry, "qexp_minimal_ready", lambda _py, _profile, **_kw: True)
    report_dir = tmp_path / "qexp-run-feature"
    monkeypatch.setattr(entry, "_allocate_qexp_report_dir", lambda: report_dir)
    calls = []
    monkeypatch.setattr(entry, "run", lambda command: calls.append(command) or 0)

    assert entry.main(argv) == 0
    assert calls == [
        [
            str(entry.unit_python()),
            "scripts/ci/run_preflight.py",
            "--profile",
            "feature",
            "--include-slow-integration",
        ],
        [
            str(entry.qexp_minimal_python()),
            "scripts/qexp_integration_gate.py",
            "--check-minimal-env",
        ],
        [
            str(entry.qexp_minimal_python()),
            "scripts/qexp_integration_gate.py",
            "--budget-seconds",
            "600",
            "--report-dir",
            str(report_dir),
        ],
    ]
    rendered = [" ".join(command) for command in calls]
    assert not any("--release-" in command for command in rendered)
    assert not any("check_release_commit.py" in command for command in rendered)


def test_feature_full_preflight_stops_after_stage_one_failure_and_propagates_stage_two_failure(entry, monkeypatch):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    monkeypatch.setattr(entry, "valid_environment", lambda _py, _exp=(3, 13): True)
    monkeypatch.setattr(entry, "qexp_minimal_ready", lambda _py, _profile, **_kw: True)
    calls = []
    monkeypatch.setattr(entry, "run", lambda command: calls.append(command) or 4)

    assert entry.main(["preflight", "--full"]) == 4
    assert len(calls) == 1
    assert calls[0][:2] == [str(entry.unit_python()), "scripts/ci/run_preflight.py"]

    calls.clear()
    results = iter((0, 0, 7))
    monkeypatch.setattr(entry, "run", lambda command: calls.append(command) or next(results))
    assert entry.main(["preflight", "--full"]) == 7
    assert len(calls) == 3
    assert calls[2][:4] == [
        str(entry.qexp_minimal_python()),
        "scripts/qexp_integration_gate.py",
        "--budget-seconds",
        "600",
    ]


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
    monkeypatch.setattr(entry, "valid_environment", lambda python, expected=(3, 13): True)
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


def test_direct_run_sanitizes_qexp_minimal_environment(entry, monkeypatch, tmp_path):
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k filtered")
    monkeypatch.setenv("PYTHONHOME", "/bad")
    monkeypatch.setattr(entry, "valid_environment", lambda python, expected=(3, 13): True)
    calls = []

    def capture(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(entry.subprocess, "run", capture)
    qexp_py = str(entry.qexp_minimal_python())
    assert entry.run([qexp_py, "scripts/qexp_integration_gate.py", "--check-minimal-env"]) == 0
    ((command, kwargs),) = calls
    assert command[0] == qexp_py
    env = kwargs["env"]
    assert env["PYTHONPATH"] == str(ROOT / "src")
    assert env["VIRTUAL_ENV"] == str(tmp_path / "qexp-minimal")
    assert env["OMP_NUM_THREADS"] == "1"
    assert "PYTEST_ADDOPTS" not in env
    assert "PYTHONHOME" not in env


def test_preflight_rejects_incomplete_environment_without_installing(entry, monkeypatch):
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    monkeypatch.setattr(entry, "valid_environment", lambda python, expected=(3, 13): True)
    monkeypatch.setattr(entry, "full_dependencies_ready", lambda python, *a, **kw: False)
    monkeypatch.setattr(entry.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected process"))
    assert entry.main(["preflight", "--full"]) == 1


def test_optional_profile_maps_to_profiles_dir_and_runs_preflight(entry, monkeypatch, tmp_path):
    _write_synthetic_profiles(tmp_path)
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("QQTOOLS_DEV_PROFILE", "cu132")
    monkeypatch.setattr(entry, "check_prerequisites", lambda: None)
    assert entry.unit_python().parent.parent == tmp_path / "profiles" / "cu132"
    calls = []
    monkeypatch.setattr(entry, "run", lambda cmd: (calls.append(cmd), 0)[1])
    assert entry.main(["preflight"]) == 0
    assert calls == [[str(entry.unit_python()), "scripts/ci/run_preflight.py"]]

    # Explicit default profile name maps to shared unit/
    monkeypatch.setenv("QQTOOLS_DEV_PROFILE", "cu128")
    assert entry.unit_python().parent.parent == tmp_path / "unit"


def test_preflight_warns_on_profile_recipe_drift_but_fails_closed_on_missing_pyproject_deps(
    entry, monkeypatch, tmp_path, capsys
):
    _write_synthetic_profiles(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "qqtools"\ndependencies = ["pyyaml>=6.0"]\n'
        '[project.optional-dependencies]\nfull = ["torch>=2.0"]\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(entry, "profile_matches_platform", lambda _profile: True)
    monkeypatch.setattr(
        entry.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0),
    )
    python = tmp_path / "unit" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()

    # Different torch/CUDA recipe than starter profile 'cu128' warns and succeeds when pyproject deps are satisfied.
    monkeypatch.setattr(
        entry,
        "inspect_environment_metadata",
        lambda _py, reqs=(): EnvironmentMetadata(
            installed={
                "pyyaml": "6.0.2",
                "pytest-xdist": "3.8.0",
                "torch": "2.8.0+cu128",
                "triton": "3.4.0",
                "cuda-toolkit": "13.0.3.0",
                "nvidia-cuda-runtime-cu12": "12.8.90",
            },
            markers={r: True for r in reqs},
        ),
    )
    assert entry.full_dependencies_ready(python) is True
    assert "starter profile 'cu128'" in capsys.readouterr().err

    # Missing required pyproject.toml dependency still fails closed.
    monkeypatch.setattr(
        entry,
        "inspect_environment_metadata",
        lambda _py, reqs=(): EnvironmentMetadata(
            installed={"torch": "2.9.1", "triton": "3.5.1"},
            markers={r: True for r in reqs},
        ),
    )
    assert entry.full_dependencies_ready(python) is False
    assert "pyyaml>=6.0" in capsys.readouterr().err


def test_explicit_optional_profile_fails_closed_on_mismatched_platform(entry, monkeypatch, tmp_path, capsys):
    _write_synthetic_profiles(tmp_path)
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("QQTOOLS_DEV_PROFILE", "cu132")
    monkeypatch.setattr(entry, "profile_matches_platform", lambda _profile: False)
    monkeypatch.setattr(entry, "detect_platform_tag", lambda: "darwin-aarch64")
    monkeypatch.setattr(entry.subprocess, "run", lambda *a, **kw: pytest.fail("must not run on mismatched platform"))
    assert entry.main(["env"]) == 1
    assert "requires platform" in capsys.readouterr().err


def test_env_fails_closed_on_incompatible_existing_torch_without_mutating(entry, monkeypatch, tmp_path, capsys):
    _write_synthetic_profiles(tmp_path)
    (tmp_path / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(entry, "profile_matches_platform", lambda _profile: True)
    python = tmp_path / "unit" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(entry, "valid_environment", lambda _py, _exp=(3, 13): True)
    monkeypatch.setattr(
        entry,
        "inspect_environment_metadata",
        lambda _py, reqs=(): EnvironmentMetadata(
            installed={"torch": "2.15.0", "triton": "3.9.0", "cuda-toolkit": "13.2.2"},
            markers={r: True for r in reqs},
        ),
    )
    monkeypatch.setattr(entry, "run", lambda _cmd: pytest.fail("must not install into incompatible environment"))
    assert entry.main(["env"]) == 1
    err = capsys.readouterr().err
    assert "Existing environment was not modified" in err
    assert "QQTOOLS_TOX_WORK_DIR" in err


def test_env_rejects_incompatible_planned_cpu_torch_addition_before_install(entry, monkeypatch, tmp_path, capsys):
    _write_synthetic_profiles(tmp_path)
    (tmp_path / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(entry, "profile_matches_platform", lambda _profile: True)
    python = tmp_path / "unit" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(entry, "valid_environment", lambda _py, _exp=(3, 13): True)
    monkeypatch.setattr(
        entry,
        "inspect_environment_metadata",
        lambda _py, reqs=(): EnvironmentMetadata(installed={}, markers={r: True for r in reqs}),
    )

    def fake_subprocess(command, **kwargs):
        if command[:3] == ["uv", "pip", "freeze"]:
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")
        if "--dry-run" in command:
            return SimpleNamespace(returncode=0, stdout="", stderr="Would install 1 package\n + torch==2.9.1+cpu\n")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(entry.subprocess, "run", fake_subprocess)
    monkeypatch.setattr(entry, "run", lambda _cmd: pytest.fail("must not install incompatible dry-run addition"))
    assert entry.main(["env"]) == 1
    assert "incompatible planned additions" in capsys.readouterr().err


def test_env_cleans_up_newly_created_partial_venv_on_install_failure_and_exception(entry, monkeypatch, tmp_path):
    _write_synthetic_profiles(tmp_path)
    (tmp_path / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(entry, "profile_matches_platform", lambda _profile: True)
    venv = tmp_path / "unit"
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

    def fake_subprocess(command, **kwargs):
        if command[:2] == ["uv", "venv"]:
            python.parent.mkdir(parents=True, exist_ok=True)
            python.touch()
            return SimpleNamespace(returncode=0)
        if command[:3] == ["uv", "pip", "freeze"]:
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")
        if "--dry-run" in command:
            return SimpleNamespace(
                returncode=0,
                stdout="",
                stderr="Would install 2 packages\n + torch==2.9.1\n + triton==3.5.1\n",
            )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(entry.subprocess, "run", fake_subprocess)
    monkeypatch.setattr(entry, "valid_environment", lambda _py, _exp=(3, 13): True)
    monkeypatch.setattr(
        entry,
        "inspect_environment_metadata",
        lambda _py, reqs=(): EnvironmentMetadata(installed={}, markers={r: True for r in reqs}),
    )
    monkeypatch.setattr(entry, "run", lambda _cmd: 9)

    assert entry.main(["env"]) == 9
    assert not venv.exists()

    def raise_interrupt(_py, reqs=()):
        raise KeyboardInterrupt

    monkeypatch.setattr(entry, "inspect_environment_metadata", raise_interrupt)
    with pytest.raises(KeyboardInterrupt):
        entry.main(["env"])
    assert not venv.exists()


def test_qexp_minimal_refuses_unmarked_venv_and_restores_managed_backup_on_failure_or_interrupt(
    entry, monkeypatch, tmp_path, capsys
):
    _write_synthetic_profiles(tmp_path)
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    venv = tmp_path / "qexp-minimal"
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    sentinel = venv / "working.txt"
    sentinel.write_text("previous minimal env", encoding="utf-8")

    monkeypatch.setattr(entry, "valid_environment", lambda _py, _exp=(3, 13): True)
    monkeypatch.setattr(entry, "qexp_minimal_ready", lambda _py, _profile, **_kw: False)
    qexp_profile = entry.get_qexp_minimal_profile(entry.profile_catalog())

    # Without ownership marker, refuse to replace or delete the unrelated venv.
    monkeypatch.setattr(entry, "_install_fresh_qexp_minimal", lambda _venv, _profile: pytest.fail("must not replace"))
    assert entry._prepare_qexp_minimal_venv(qexp_profile, no_wait=True) == 1
    assert sentinel.read_text(encoding="utf-8") == "previous minimal env"
    assert "unmanaged virtual environment" in capsys.readouterr().err

    # With ownership marker, nonzero failure restores the backup cleanly.
    (venv / entry._QEXP_MINIMAL_OWNER_MARKER).write_text("qexp-minimal\n", encoding="utf-8")
    monkeypatch.setattr(entry, "_install_fresh_qexp_minimal", lambda _venv, _profile: 1)
    assert entry._prepare_qexp_minimal_venv(qexp_profile, no_wait=True) == 1
    assert sentinel.read_text(encoding="utf-8") == "previous minimal env"
    assert "previous environment restored" in capsys.readouterr().err

    # KeyboardInterrupt during managed recreation also restores the backup cleanly.
    def interrupted_install(_venv, _profile):
        (_venv / "partial.txt").parent.mkdir(parents=True, exist_ok=True)
        (_venv / "partial.txt").write_text("partial", encoding="utf-8")
        raise KeyboardInterrupt

    monkeypatch.setattr(entry, "_install_fresh_qexp_minimal", interrupted_install)
    with pytest.raises(KeyboardInterrupt):
        entry._prepare_qexp_minimal_venv(qexp_profile, no_wait=True)
    assert sentinel.read_text(encoding="utf-8") == "previous minimal env"
    assert not (venv / "partial.txt").exists()

    # Even if shutil.rmtree fails to remove the partial replacement, it is moved aside so backup is still restored.
    def partial_failure(_venv, _profile):
        (_venv / "stubborn.txt").parent.mkdir(parents=True, exist_ok=True)
        (_venv / "stubborn.txt").write_text("stuck", encoding="utf-8")
        return 1

    monkeypatch.setattr(entry, "_install_fresh_qexp_minimal", partial_failure)
    monkeypatch.setattr(entry.shutil, "rmtree", lambda *_a, **_kw: None)
    assert entry._prepare_qexp_minimal_venv(qexp_profile, no_wait=True) == 1
    assert sentinel.read_text(encoding="utf-8") == "previous minimal env"
    assert not (venv / "stubborn.txt").exists()
    assert list(tmp_path.glob("qexp-minimal.failed-*"))


def test_nested_env_is_rejected_before_acquiring_any_lock(entry, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("QQTOOLS_DEV_HELD_LOCKS", str(tmp_path / "qexp-minimal.lock"))
    monkeypatch.setattr(
        entry,
        "cooperative_environment_lock",
        lambda *_a, **_kw: pytest.fail("nested env must reject before acquiring any lock"),
    )
    assert entry.main(["env"]) == 1
    assert "refusing nested ./scripts/dev env" in capsys.readouterr().err


def test_env_removes_only_confirmed_editable_qqtools_and_rejects_wheel_install(entry, monkeypatch, tmp_path, capsys):
    _write_synthetic_profiles(tmp_path)
    (tmp_path / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(entry, "profile_matches_platform", lambda _profile: True)
    python = tmp_path / "unit" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()

    installed = {
        "qqtools": "1.4.7",
        "torch": "2.9.1",
        "triton": "3.5.1",
        "nvidia-cuda-runtime-cu12": "12.8.90",
        "pyyaml": "6.0.5",
        "scipy": "1.18.1",
        "rich": "15.0.0",
        "matplotlib": "3.11.2",
        "pandas": "3.1.2",
        "lmdb": "3.0.0",
        "tqdm": "4.70.2",
        "requests": "2.34.2",
        "scikit-learn": "1.10.0",
        "prompt-toolkit": "3.0.53",
        "psutil": "7.2.2",
        "nvidia-ml-py": "13.620.70",
        "tox": "4.61.5",
        "tox-uv": "1.36.0",
        "uv": "0.12.16",
        "pytest": "9.2.0",
        "pytest-xdist": "3.9.0",
        "ruff": "0.17.7",
        "build": "1.6.1",
        "jsonschema": "4.26.0",
    }
    monkeypatch.setattr(entry, "valid_environment", lambda _py, _exp=(3, 13): True)
    monkeypatch.setattr(entry, "_prepare_qexp_minimal_venv", lambda _profile, *, no_wait=False: 0)

    # 1. Non-editable wheel installation must NOT be automatically uninstalled.
    monkeypatch.setattr(
        entry,
        "inspect_environment_metadata",
        lambda _py, reqs=(): EnvironmentMetadata(
            installed=installed, markers={r: True for r in reqs}, qqtools_install_kind="non-editable"
        ),
    )
    commands = []

    def fake_subprocess(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(entry.subprocess, "run", fake_subprocess)
    assert entry.main(["env"]) == 1
    assert ["uv", "pip", "uninstall", "--python", str(python), "qqtools"] not in commands
    assert "non-editable qqtools installation" in capsys.readouterr().err

    # 2. Confirmed legacy editable installation IS removed after post-install validation.
    commands.clear()
    monkeypatch.setattr(
        entry,
        "inspect_environment_metadata",
        lambda _py, reqs=(): EnvironmentMetadata(
            installed=installed, markers={r: True for r in reqs}, qqtools_install_kind="editable"
        ),
    )
    assert entry.main(["env"]) == 0
    assert ["uv", "pip", "uninstall", "--python", str(python), "qqtools"] in commands
    uninstall_idx = commands.index(["uv", "pip", "uninstall", "--python", str(python), "qqtools"])
    assert commands[uninstall_idx + 1] == ["uv", "pip", "check", "--python", str(python), "--offline"]


def test_qexp_minimal_backup_rename_collision_preserves_original_venv(entry, monkeypatch, tmp_path):
    _write_synthetic_profiles(tmp_path)
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    venv = tmp_path / "qexp-minimal"
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    (venv / entry._QEXP_MINIMAL_OWNER_MARKER).write_text("qexp-minimal\n", encoding="utf-8")
    (venv / "working.txt").write_text("original env", encoding="utf-8")

    colliding_backup = tmp_path / "qexp-minimal.bak-collision"
    colliding_backup.mkdir()
    (colliding_backup / "foreign.txt").write_text("do not touch", encoding="utf-8")

    monkeypatch.setattr(entry, "valid_environment", lambda _py, _exp=(3, 13): True)
    monkeypatch.setattr(entry, "qexp_minimal_ready", lambda _py, _profile, **_kw: False)
    monkeypatch.setattr(entry, "_unique_backup_path", lambda _venv, *, suffix="bak": colliding_backup)
    monkeypatch.setattr(entry, "_install_fresh_qexp_minimal", lambda _venv, _profile: pytest.fail("must not install"))
    qexp_profile = entry.get_qexp_minimal_profile(entry.profile_catalog())

    with pytest.raises(OSError):
        entry._prepare_qexp_minimal_venv(qexp_profile, no_wait=True)

    assert (venv / "working.txt").read_text(encoding="utf-8") == "original env"
    assert (colliding_backup / "foreign.txt").read_text(encoding="utf-8") == "do not touch"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGTERM shielding test")
def test_qexp_minimal_rollback_is_shielded_from_repeated_sigterm(entry, monkeypatch, tmp_path):
    import os
    import signal

    _write_synthetic_profiles(tmp_path)
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setenv("QQTOOLS_TOX_WORK_DIR", str(tmp_path))
    venv = tmp_path / "qexp-minimal"
    python = venv / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()
    (venv / entry._QEXP_MINIMAL_OWNER_MARKER).write_text("qexp-minimal\n", encoding="utf-8")
    (venv / "working.txt").write_text("original env", encoding="utf-8")

    monkeypatch.setattr(entry, "valid_environment", lambda _py, _exp=(3, 13): True)
    monkeypatch.setattr(entry, "qexp_minimal_ready", lambda _py, _profile, **_kw: False)

    def interrupted_install(target_venv, _profile):
        (target_venv / "partial.txt").parent.mkdir(parents=True, exist_ok=True)
        (target_venv / "partial.txt").write_text("partial", encoding="utf-8")
        raise SystemExit(143)

    real_rmtree = entry.shutil.rmtree
    sigterm_sent = False

    def rmtree_with_second_sigterm(path, *args, **kwargs):
        nonlocal sigterm_sent
        if not sigterm_sent:
            sigterm_sent = True
            os.kill(os.getpid(), signal.SIGTERM)
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(entry, "_install_fresh_qexp_minimal", interrupted_install)
    monkeypatch.setattr(entry.shutil, "rmtree", rmtree_with_second_sigterm)
    qexp_profile = entry.get_qexp_minimal_profile(entry.profile_catalog())

    with pytest.raises(SystemExit) as exc_info:
        entry._prepare_qexp_minimal_venv(qexp_profile, no_wait=True)

    assert exc_info.value.code == 143
    assert sigterm_sent is True
    assert (venv / "working.txt").read_text(encoding="utf-8") == "original env"
    assert not (venv / "partial.txt").exists()


def test_run_mutating_subprocess_delegates_to_graceful_interrupt_when_unpatched(entry, monkeypatch):
    captured = []

    def fake_graceful(command, *, env):
        captured.append((command, env))
        return 0

    monkeypatch.setattr(entry, "_run_with_graceful_interrupt", fake_graceful)
    assert entry._run_mutating_subprocess(["uv", "venv", "/tmp/example"]) == 0
    assert entry.run(["uv", "pip", "install", "pytest"]) == 0
    assert [cmd for cmd, _env in captured] == [
        ["uv", "venv", "/tmp/example"],
        ["uv", "pip", "install", "pytest"],
    ]


def test_run_preflight_lane_matrix_and_flag_validation(monkeypatch):
    monkeypatch.setenv("QQTOOLS_TEST_WORKERS", "4")

    # Feature static lane
    static_feat = run_preflight._commands("feature", None, None, None, lane="static")
    assert len(static_feat) == 5
    assert any("ruff" in cmd for cmd in static_feat)
    assert not any("pytest" in cmd for cmd in static_feat)

    # Release static lane requires release identity and validates before static checks
    static_rel = run_preflight._commands("release-source", "base", "head", "kzhoa", lane="static")
    assert static_rel[0][1] == "scripts/checks/check_release_commit.py"
    assert static_rel[1:] == static_feat

    # Feature qexp-unit lane with and without representative lifecycle 90s budget gate
    qexp_unit = run_preflight._commands("feature", None, None, None, lane="qexp-unit")
    assert len(qexp_unit) == 1
    assert "tests/unit/qexp" in qexp_unit[0]

    qexp_unit_with_lc = run_preflight._commands(
        "feature", None, None, None, lane="qexp-unit", include_lifecycle_representative=True
    )
    assert len(qexp_unit_with_lc) == 2
    assert "--lifecycle-gate=representative" in qexp_unit_with_lc[1]

    # Feature qexp-rep lane runs both P0 and representative lifecycle commands
    qexp_rep = run_preflight._commands("feature", None, None, None, lane="qexp-rep")
    assert len(qexp_rep) == 2
    assert any("test_entrypoint_isolation.py" in arg for arg in qexp_rep[0])
    assert "--lifecycle-gate=representative" in qexp_rep[1]

    # Feature core-ml lane (with and without live_progress_slow)
    core_feat = run_preflight._commands("feature", None, None, None, lane="core-ml")
    assert len(core_feat) == 3
    assert "--ignore=tests/unit/qexp" in core_feat[0]
    core_feat_live = run_preflight._commands(
        "feature", None, None, None, include_live_progress_slow=True, lane="core-ml"
    )
    assert len(core_feat_live) == 4
    assert run_preflight.QPIPELINE_LIVE_PROGRESS_SLOW_NODE in core_feat_live[3]

    # Release qexp-unit and core-ml lanes
    assert run_preflight._commands("release-source", None, None, None, lane="qexp-unit") == qexp_unit
    core_rel = run_preflight._commands("release-source", None, None, None, lane="core-ml")
    assert len(core_rel) == 4
    assert all(node in core_rel[3] for node in run_preflight.RELEASE_SLOW_INTEGRATION_NODES)

    # Invalid combinations fail closed with exit code 2
    invalid_argvs = (
        ["--profile", "feature", "--lane", "static", "--include-live-progress-slow"],
        ["--profile", "feature", "--lane", "qexp-unit", "--include-live-progress-slow"],
        ["--profile", "feature", "--lane", "qexp-rep", "--include-lifecycle-representative"],
        ["--profile", "feature", "--lane", "core-ml", "--include-lifecycle-representative"],
        ["--profile", "feature", "--lane", "all", "--include-lifecycle-representative"],
        ["--profile", "feature", "--lane", "core-ml", "--include-slow-integration"],
        ["--profile", "release-source", "--lane", "qexp-rep"],
        ["--profile", "release-source", "--lane", "static"],
        [
            "--profile",
            "release-source",
            "--lane",
            "qexp-unit",
            "--release-base",
            "b",
            "--release-head",
            "h",
            "--release-actor",
            "kzhoa",
        ],
        [
            "--profile",
            "release-source",
            "--lane",
            "core-ml",
            "--release-base",
            "b",
            "--release-head",
            "h",
            "--release-actor",
            "kzhoa",
        ],
        ["--profile", "release-source", "--lane", "qexp-unit", "--include-lifecycle-representative"],
    )
    for argv in invalid_argvs:
        with pytest.raises(SystemExit) as exc_info:
            run_preflight.main(argv)
        assert exc_info.value.code == 2, f"expected exit 2 for {argv!r}"


def test_dev_preflight_rejects_internal_lane_flag(entry):
    with pytest.raises(SystemExit) as exc_info:
        entry.main(["preflight", "--lane", "static"])
    assert exc_info.value.code == 2
