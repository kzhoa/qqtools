"""Check resolved tox isolation without installing or running product suites."""

from __future__ import annotations

import configparser
import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_resolved_tox_gates_preserve_source_environment_isolation(tmp_path: Path):
    environments = [
        "unit",
        "preflight",
    ]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tox",
            "config",
            "--no-provision",
            "--workdir",
            str(tmp_path / "tox"),
            "-e",
            ",".join(environments),
            "-k",
            "env_dir",
            "extras",
            "base_python",
            "commands",
            "deps",
            "package",
            "set_env",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    config = configparser.ConfigParser(interpolation=None)
    config.read_string(result.stdout)
    unit = config["testenv:unit"]
    preflight = config["testenv:preflight"]
    assert unit["env_dir"] != preflight["env_dir"]
    assert unit["package"] == "editable"
    assert preflight["package"] == "skip"
    assert "torch" not in preflight["deps"]
    assert "pytest" in unit["commands"]
    assert "-e unit" in preflight["commands"]
    assert "testenv:unit.commands=python scripts/ci/run_preflight.py" in preflight["commands"]


def test_default_tox_gate_does_not_repeat_suites_or_erase_diagnostics(tmp_path: Path):
    result = subprocess.run(
        [sys.executable, "-m", "tox", "list", "--no-provision", "--workdir", str(tmp_path / "tox"), "-d", "--no-desc"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.split() == ["preflight"]
    config = configparser.ConfigParser(interpolation=None)
    config.read(ROOT / "tox.ini")
    assert not config.getboolean("tox", "skip_missing_interpreters")
    assert not config.has_section("testenv:cleanup")


def _load_dev_entry():
    loader = importlib.machinery.SourceFileLoader("qqtools_dev_entry_integration", str(ROOT / "scripts/dev"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resolved_qexp_minimal_tox_gates_enforce_no_rich_and_release_source_override(tmp_path: Path):
    tox_workdir = tmp_path / "tox"
    minimal_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tox",
            "config",
            "--no-provision",
            "--workdir",
            str(tox_workdir),
            "-e",
            "qexp-integration,qexp-shard,qexp-unit",
            "-k",
            "env_dir",
            "commands",
            "deps",
            "package",
            "pass_env",
            "set_env",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    minimal_cfg = configparser.ConfigParser(interpolation=None)
    minimal_cfg.read_string(minimal_result.stdout)

    qexp_integration = minimal_cfg["testenv:qexp-integration"]
    qexp_shard = minimal_cfg["testenv:qexp-shard"]
    qexp_unit = minimal_cfg["testenv:qexp-unit"]
    for section in (qexp_integration, qexp_shard, qexp_unit):
        assert section["package"] == "skip"
        assert "rich" not in section["deps"].lower()
        assert "torch" not in section["deps"].lower()
        assert "PyYAML" in section["deps"]
        assert "pytest-xdist" in section["deps"]
        assert "QQTOOLS_TEST_WORKERS" in section["pass_env"]
    for section in (qexp_integration, qexp_shard):
        command_lines = [line.strip() for line in section["commands"].splitlines() if line.strip()]
        assert command_lines[0] == "python scripts/qexp_integration_gate.py --check-minimal-env"
    qexp_unit_commands = [line.strip() for line in qexp_unit["commands"].splitlines() if line.strip()]
    assert qexp_unit_commands[0] == "python scripts/qexp_integration_gate.py --check-minimal-unit-env"
    assert qexp_unit_commands[1].startswith("python scripts/ci/run_preflight.py")
    assert "python scripts/qexp_integration_gate.py --budget-seconds 600" in qexp_integration["commands"]
    assert "python -m scripts.ci.qexp_shards run" in qexp_shard["commands"]

    override_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tox",
            "config",
            "--no-provision",
            "--workdir",
            str(tox_workdir),
            "-e",
            "unit",
            "--override",
            "testenv:unit.commands=python scripts/ci/run_preflight.py {posargs}",
            "-k",
            "commands",
            "--",
            "--profile",
            "release-source",
            "--release-base",
            "base123",
            "--release-head",
            "head456",
            "--release-actor",
            "kzhoa",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    override_cfg = configparser.ConfigParser(interpolation=None)
    override_cfg.read_string(override_result.stdout)
    assert override_cfg["testenv:unit"]["commands"].strip() == (
        "python scripts/ci/run_preflight.py --profile release-source "
        "--release-base base123 --release-head head456 --release-actor kzhoa"
    )


def test_qexp_minimal_entrypoints_fail_closed_with_fake_rich_under_optimized_python(tmp_path: Path):
    fake_site = tmp_path / "fake_site"
    fake_site.mkdir()
    (fake_site / "rich.py").write_text("INSTALLED = True\n", encoding="utf-8")

    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    base_pythonpath = os.pathsep.join((str(ROOT), str(ROOT / "src")))
    env_with_fake_rich = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": os.pathsep.join((str(fake_site), base_pythonpath)),
    }

    gate_report_dir = tmp_path / "gate-reports"
    shard_report_dir = tmp_path / "shard-reports"
    commands = [
        [sys.executable, "-O", "-S", "scripts/qexp_integration_gate.py", "--check-minimal-env"],
        [sys.executable, "-O", "-S", "scripts/qexp_integration_gate.py", "--report-dir", str(gate_report_dir)],
        [
            sys.executable,
            "-O",
            "-S",
            "-m",
            "scripts.ci.qexp_shards",
            "run",
            "--phase",
            "ordinary",
            "--index",
            "0",
            "--sha",
            head_sha,
            "--report-dir",
            str(shard_report_dir),
        ],
    ]
    for command in commands:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=env_with_fake_rich,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode != 0, f"expected nonzero exit for {command}, got 0"
        assert "rich" in result.stderr.lower()

    assert not gate_report_dir.exists()
    assert not (shard_report_dir / "ordinary-0").exists()

    clean_stdlib_only = subprocess.run(
        [sys.executable, "-O", "-S", str(ROOT / "scripts/qexp_integration_gate.py"), "--check-minimal-env"],
        cwd=ROOT,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": base_pythonpath},
        capture_output=True,
        text=True,
        check=False,
    )
    assert clean_stdlib_only.returncode == 0, clean_stdlib_only.stderr

    # Strict qexp-unit minimal precheck accepts PYTHONPATH=src without installed dist metadata
    # and rejects every forbidden non-minimal module plus installed qqtools/CUDA dist-info.
    clean_unit_check = subprocess.run(
        [sys.executable, "-O", "-S", str(ROOT / "scripts/qexp_integration_gate.py"), "--check-minimal-unit-env"],
        cwd=ROOT,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": base_pythonpath},
        capture_output=True,
        text=True,
        check=False,
    )
    assert clean_unit_check.returncode == 0, clean_unit_check.stderr

    for forbidden_mod in ("rich", "torch", "scipy", "numpy", "sklearn", "lmdb", "prompt_toolkit", "tqdm", "triton"):
        mod_site = tmp_path / f"fake_{forbidden_mod}"
        mod_site.mkdir()
        (mod_site / f"{forbidden_mod}.py").write_text("INSTALLED = True\n", encoding="utf-8")
        res = subprocess.run(
            [sys.executable, "-O", "-S", str(ROOT / "scripts/qexp_integration_gate.py"), "--check-minimal-unit-env"],
            cwd=ROOT,
            env={
                "PATH": os.environ.get("PATH", ""),
                "PYTHONPATH": os.pathsep.join((str(mod_site), base_pythonpath)),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0, f"expected fail-closed for forbidden module {forbidden_mod}"
        assert forbidden_mod in res.stderr

    for idx, (raw_name, expected_norm) in enumerate(
        (
            ("qqtools", "qqtools"),
            ("nvidia-cublas-cu12", "nvidia-cublas-cu12"),
            ("NVIDIA.CUBLAS.CU12", "nvidia-cublas-cu12"),
            ("cuda-bindings", "cuda-bindings"),
            ("cuda.bindings", "cuda-bindings"),
        )
    ):
        safe_slug = raw_name.lower().replace("-", "_").replace(".", "_")
        dist_site = tmp_path / f"fake_dist_{idx}_{safe_slug}"
        dist_info = dist_site / f"{safe_slug}-0.0.1.dist-info"
        dist_info.mkdir(parents=True)
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {raw_name}\nVersion: 0.0.1\n", encoding="utf-8"
        )
        res = subprocess.run(
            [sys.executable, "-O", "-S", str(ROOT / "scripts/qexp_integration_gate.py"), "--check-minimal-unit-env"],
            cwd=ROOT,
            env={
                "PATH": os.environ.get("PATH", ""),
                "PYTHONPATH": os.pathsep.join((str(dist_site), base_pythonpath)),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0, f"expected fail-closed for forbidden dist {raw_name}"
        assert expected_norm in res.stderr


def test_legacy_in_process_run_preflight_release_cli_fails_closed():
    result = subprocess.run(
        [
            sys.executable,
            "scripts/ci/run_preflight.py",
            "--profile",
            "release",
            "--release-base",
            "HEAD^",
            "--release-head",
            "HEAD",
            "--release-actor",
            "kzhoa",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "./scripts/dev preflight --profile release" in result.stderr


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write_release_metadata(root: Path, version: str, notes: str) -> None:
    version_path = root / "src/qqtools/version.py"
    version_path.parent.mkdir(parents=True, exist_ok=True)
    version_path.write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    (root / "CHANGELOG.md").write_text(
        f"# History\n\n## Unreleased\n\n## v{version}\n\n- {notes}\n",
        encoding="utf-8",
    )


def test_default_release_base_validates_metadata_commit_above_unreleased_feature_commits(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")

    _write_release_metadata(repo, "1.4.6", "previous release")
    for relative in (
        "src/qqtools/__init__.py",
        "src/qqtools/__init__.pyi",
        "src/qqtools/plugins/qpipeline/__init__.py",
        "src/qqtools/plugins/qpipeline/__init__.pyi",
    ):
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    registry = repo / "docs/spec/compatibility-registry.toml"
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text("next_id = 1\n", encoding="utf-8")

    checks_dir = repo / "scripts/checks"
    checks_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("check_release_commit.py", "check_compatibility_registry.py"):
        shutil.copy2(ROOT / "scripts/checks" / filename, checks_dir / filename)

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "release: v1.4.6 baseline on main")
    main_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", main_sha)

    _git(repo, "checkout", "-b", "dev")
    (repo / "src/qqtools/feature_one.py").write_text("VALUE_ONE = 1\n", encoding="utf-8")
    _git(repo, "add", "src/qqtools/feature_one.py")
    _git(repo, "commit", "-m", "feat: add first unreleased feature")

    (repo / "src/qqtools/feature_two.py").write_text("VALUE_TWO = 2\n", encoding="utf-8")
    _git(repo, "add", "src/qqtools/feature_two.py")
    _git(repo, "commit", "-m", "feat: add second unreleased feature")
    second_feature_sha = _git(repo, "rev-parse", "HEAD")

    _write_release_metadata(repo, "1.4.7", "ship two unreleased features")
    _git(repo, "add", "src/qqtools/version.py", "CHANGELOG.md")
    _git(repo, "commit", "-m", "release: prepare v1.4.7")
    release_head_sha = _git(repo, "rev-parse", "HEAD")

    entry = _load_dev_entry()
    resolved_base, resolved_head, resolved_actor = entry.resolve_release_identity(
        None,
        None,
        "kzhoa",
        repo_root=repo,
    )
    assert resolved_head == release_head_sha
    assert resolved_base == second_feature_sha
    assert resolved_base != main_sha
    assert resolved_actor == "kzhoa"

    default_base_validation = subprocess.run(
        [
            sys.executable,
            "scripts/checks/check_release_commit.py",
            "validate",
            "--base-ref",
            resolved_base,
            "--head-ref",
            resolved_head,
            "--actor",
            resolved_actor,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert default_base_validation.returncode == 0, default_base_validation.stderr
    assert "Release metadata validation passed for 1.4.7." in default_base_validation.stdout

    origin_main_validation = subprocess.run(
        [
            sys.executable,
            "scripts/checks/check_release_commit.py",
            "validate",
            "--base-ref",
            "origin/main",
            "--head-ref",
            resolved_head,
            "--actor",
            resolved_actor,
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert origin_main_validation.returncode != 0
    assert "non-metadata commit" in origin_main_validation.stderr
