from __future__ import annotations

import configparser
from pathlib import Path

import pytest

from scripts.ci.dev_profiles import (
    ProfileConfigError,
    evaluate_profile_compatibility,
    find_unexpected_dry_run_removals,
    get_qexp_minimal_profile,
    infer_installed_cuda_family,
    is_cuda_native_package,
    load_profile_catalog,
    profile_matches_platform,
    select_dev_profile,
    validate_dry_run_plan,
)

ROOT = Path(__file__).resolve().parents[2]

SYNTHETIC_CATALOG_TOML = """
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
"""


def _load_synthetic_catalog(tmp_path: Path):
    path = tmp_path / "dev-profiles.toml"
    path.write_text(SYNTHETIC_CATALOG_TOML, encoding="utf-8")
    return load_profile_catalog(path)


def test_repo_dev_profiles_toml_structural_invariants_and_tox_alignment() -> None:
    catalog = load_profile_catalog(ROOT / "dev-profiles.toml")
    default_cfg, is_default = select_dev_profile(catalog, None)
    assert is_default is True
    assert default_cfg.name == catalog.default_profile
    assert default_cfg.role == "dev"
    assert default_cfg.python == "3.13"
    assert select_dev_profile(catalog, "default") == (default_cfg, True)
    assert select_dev_profile(catalog, catalog.default_profile) == (default_cfg, True)

    qexp = get_qexp_minimal_profile(catalog)
    assert qexp.role == "qexp-minimal"
    assert {"qqtools", "rich", "torch", "triton"}.issubset(set(qexp.forbid))
    assert {"nvidia-", "cuda-"}.issubset(set(qexp.forbid_prefixes))

    tox_cfg = configparser.ConfigParser(interpolation=None)
    tox_cfg.read(ROOT / "tox.ini")
    tox_qexp_deps = {line.strip() for line in tox_cfg["testenv:qexp-integration"]["deps"].splitlines() if line.strip()}
    assert set(qexp.deps) == tox_qexp_deps


def test_select_dev_profile_handles_default_optional_and_invalid_names(tmp_path: Path) -> None:
    catalog = _load_synthetic_catalog(tmp_path)
    cu128, is_default = select_dev_profile(catalog, None)
    assert is_default is True and cu128.name == "cu128"
    assert select_dev_profile(catalog, "default") == (cu128, True)
    assert select_dev_profile(catalog, "cu128") == (cu128, True)

    cu132, is_default_132 = select_dev_profile(catalog, "cu132")
    assert is_default_132 is False and cu132.name == "cu132"

    with pytest.raises(ProfileConfigError, match="Unknown QQTOOLS_DEV_PROFILE"):
        select_dev_profile(catalog, "nonexistent")
    with pytest.raises(ProfileConfigError, match="cannot be selected"):
        select_dev_profile(catalog, "qexp-minimal")


@pytest.mark.parametrize(
    "content,expected_match",
    [
        (
            """
[profiles.cu128]
description = "missing default_profile"
""",
            "default_profile",
        ),
        (
            """
default_profile = "qexp-minimal"

[profiles.qexp-minimal]
description = "minimal"
role = "qexp-minimal"
deps = ["pytest"]
""",
            "role='dev'",
        ),
        (
            """
default_profile = "default"

[profiles.default]
description = "reserved name"
""",
            "reserved",
        ),
        (
            """
default_profile = "cu128"

[profiles.cu128]
description = "ok"

[profiles."bad.lock"]
description = "collides with sibling lockfile"

[profiles.qexp-minimal]
description = "minimal"
role = "qexp-minimal"
deps = ["pytest"]
""",
            r"\.lock",
        ),
        (
            """
default_profile = "cu128"

[profiles.cu128]
description = "legacy default flag"
default = true

[profiles.qexp-minimal]
description = "minimal"
role = "qexp-minimal"
deps = ["pytest"]
""",
            "top-level default_profile",
        ),
        (
            """
default_profile = "cu128"

[profiles.cu128]
description = "bad constraint"
constraints = ["torch >= "]

[profiles.qexp-minimal]
description = "minimal"
role = "qexp-minimal"
deps = ["pytest"]
""",
            "Invalid requirement",
        ),
    ],
)
def test_load_profile_catalog_rejects_invalid_schemas(tmp_path: Path, content: str, expected_match: str) -> None:
    path = tmp_path / "dev-profiles.toml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ProfileConfigError, match=expected_match):
        load_profile_catalog(path)


def test_exact_pins_compound_constraints_and_ranges(tmp_path: Path) -> None:
    path = tmp_path / "dev-profiles.toml"
    path.write_text(
        """
default_profile = "legacy"

[profiles.legacy]
description = "legacy"
python = "3.11"
platforms = ["linux-x86_64-gnu"]
cuda_family = "cu12"
constraints = ["torch==2.9.1,!=2.8.0", "numpy<2.3"]

[profiles.cpu]
description = "cpu"
torch_backend = "cpu"
constraints = ["torch==2.9.1+cpu"]

[profiles.qexp-minimal]
description = "minimal"
role = "qexp-minimal"
deps = ["pytest"]
forbid = ["qqtools", "rich"]
forbid_prefixes = ["nvidia-", "cuda-"]
""",
        encoding="utf-8",
    )
    catalog = load_profile_catalog(path)
    legacy = catalog.profiles["legacy"]
    cpu = catalog.profiles["cpu"]

    ok = evaluate_profile_compatibility(
        {"torch": "2.9.1", "numpy": "2.2.6", "nvidia-cuda-runtime-cu12": "12.8.90"},
        legacy,
    )
    assert ok.is_ready

    # Compound constraint still enforces raw equality for ==2.9.1 (rejects +cu128 and +cpu)
    for bad_torch in ("2.9.1+cu128", "2.9.1+cpu"):
        bad_local = evaluate_profile_compatibility({"torch": bad_torch, "numpy": "2.2.6"}, legacy)
        assert bad_local.has_conflicts
        assert any("torch" in item for item in bad_local.incompatible)

    # Range constraint rejects out-of-range version
    bad_range = evaluate_profile_compatibility({"torch": "2.9.1", "numpy": "2.5.5"}, legacy)
    assert bad_range.has_conflicts
    assert any("numpy" in item for item in bad_range.incompatible)

    # Missing primary constraint is reported as missing (not conflict)
    missing = evaluate_profile_compatibility({"torch": "2.9.1"}, legacy)
    assert not missing.has_conflicts
    assert missing.missing == ("numpy<2.3",)

    # CPU profile accepts +cpu and pure-python nvidia-ml-py, rejects CUDA native packages
    cpu_ok = evaluate_profile_compatibility({"torch": "2.9.1+cpu", "nvidia-ml-py": "13.620.70"}, cpu)
    assert cpu_ok.is_ready

    cpu_bad = evaluate_profile_compatibility(
        {"torch": "2.9.1+cpu", "nvidia-cudnn-cu12": "9.10.2.21"},
        cpu,
    )
    assert cpu_bad.has_conflicts
    assert any("forbids installed CUDA/GPU packages" in err for err in cpu_bad.stack_errors)


@pytest.mark.parametrize(
    "pkg,ver",
    [
        ("cuda-bindings", "13.5.1"),
        ("cuda-pathfinder", "1.10.0"),
        ("cuda-toolkit", "13.2.2"),
        ("nvidia-cublas", "13.4.1.3"),
        ("nvidia-cuda-cccl", "13.3.5.0.6"),
        ("nvidia-cuda-cupti", "13.2.86"),
        ("nvidia-cuda-nvrtc", "13.2.86"),
        ("nvidia-cuda-runtime", "13.2.86"),
        ("nvidia-cudnn-cu13", "9.26.0.51"),
        ("nvidia-cufft", "12.2.0.57"),
        ("nvidia-cufile", "1.17.1.22"),
        ("nvidia-curand", "10.3.9.90"),
        ("nvidia-cusolver", "12.2.0.11"),
        ("nvidia-cusparse", "12.7.10.12"),
        ("nvidia-cusparselt-cu13", "0.8.1"),
        ("nvidia-nccl-cu13", "2.30.7"),
        ("nvidia-nvjitlink", "13.5.79"),
        ("nvidia-nvshmem-cu13", "3.7.2"),
        ("nvidia-nvtx", "13.2.86"),
    ],
)
def test_every_cuda13_native_package_independently_blocks_cu12_without_torch(
    tmp_path: Path, pkg: str, ver: str
) -> None:
    catalog = _load_synthetic_catalog(tmp_path)
    cu128 = catalog.profiles["cu128"]
    assert infer_installed_cuda_family({pkg: ver}) == "cu13"
    report = evaluate_profile_compatibility({pkg: ver}, cu128)
    assert report.has_conflicts
    assert any("installed cu13" in err for err in report.stack_errors)


def test_versioned_cuda12_packages_classify_as_cu12_and_mixed_or_unknown_fail_closed(tmp_path: Path) -> None:
    catalog = _load_synthetic_catalog(tmp_path)
    cu128 = catalog.profiles["cu128"]
    cu132 = catalog.profiles["cu132"]

    # Un-suffixed packages with 12.x major versions belong to CUDA 12, not CUDA 13
    for pkg, ver in (("cuda-bindings", "12.9.4"), ("cuda-toolkit", "12.8.1"), ("nvidia-cublas", "12.8.4.1")):
        assert infer_installed_cuda_family({pkg: ver}) == "cu12"
        assert not evaluate_profile_compatibility({pkg: ver}, cu128).has_conflicts
        assert evaluate_profile_compatibility({pkg: ver}, cu132).has_conflicts

    mixed_inv = {"nvidia-cuda-runtime-cu12": "12.8.90", "nvidia-cufft": "12.2.0.57"}
    assert infer_installed_cuda_family(mixed_inv) == "mixed"
    mixed = evaluate_profile_compatibility(mixed_inv, cu128)
    assert mixed.has_conflicts
    assert any("mixed CUDA 12 and CUDA 13" in err for err in mixed.stack_errors)

    unknown_inv = {"nvidia-future-cu14": "14.0.0"}
    assert infer_installed_cuda_family(unknown_inv) == "unknown"
    unknown = evaluate_profile_compatibility(unknown_inv, cu128)
    assert unknown.has_conflicts
    assert any("unrecognized CUDA/GPU native distributions" in err for err in unknown.stack_errors)

    assert not is_cuda_native_package("nvidia-ml-py")
    assert is_cuda_native_package("triton")
    assert is_cuda_native_package("cuda-toolkit")
    assert is_cuda_native_package("nvidia-nccl-cu12")


def test_qexp_minimal_forbids_rich_qqtools_and_cuda_prefixes(tmp_path: Path) -> None:
    catalog = _load_synthetic_catalog(tmp_path)
    qexp = get_qexp_minimal_profile(catalog)

    clean = evaluate_profile_compatibility(
        {"pytest": "9.2.0", "pytest-xdist": "3.9.0", "PyYAML": "6.0.5"},
        qexp,
        required_packages=qexp.deps,
    )
    assert clean.is_ready

    dirty = evaluate_profile_compatibility(
        {
            "pytest": "9.2.0",
            "pytest-xdist": "3.9.0",
            "PyYAML": "6.0.5",
            "rich": "15.0.0",
            "qqtools": "1.4.7",
            "nvidia-ml-py": "13.620.70",
            "cuda-bindings": "13.5.1",
        },
        qexp,
        required_packages=qexp.deps,
    )
    assert dirty.has_conflicts
    assert len(dirty.forbidden) == 4


def test_dry_run_plan_rejects_removals_reinstalls_ansi_unparseable_and_incomplete_additions(tmp_path: Path) -> None:
    catalog = _load_synthetic_catalog(tmp_path)
    cu128 = catalog.profiles["cu128"]

    removal_output = """
Resolved 80 packages in 0.5s
Would uninstall 2 packages
 - torch==2.9.1
 - qqtools==1.4.7
Would install 1 package
 + torch==2.15.0
"""
    assert find_unexpected_dry_run_removals(removal_output, {"torch": "2.9.1", "qqtools": "1.4.7"}) == ["torch==2.9.1"]
    assert validate_dry_run_plan(removal_output, {"torch": "2.9.1", "qqtools": "1.4.7"}, cu128)

    # Reinstall (~) line on installed package must be rejected
    reinstall_output = " ~ torch==2.9.1\n"
    assert find_unexpected_dry_run_removals(reinstall_output, {"torch": "2.9.1"}) == ["torch==2.9.1"]
    assert validate_dry_run_plan(reinstall_output, {"torch": "2.9.1", "triton": "3.5.1"}, cu128)

    # ANSI-colored incompatible +cpu addition must still be parsed and rejected
    ansi_cpu_output = "\x1b[32m + torch==2.9.1+cpu\x1b[0m\n + triton==3.5.1\n"
    errors = validate_dry_run_plan(ansi_cpu_output, {}, cu128)
    assert any("incompatible planned additions" in err and "torch" in err for err in errors)

    # Direct wheel / unparseable addition must fail closed
    unparseable_output = " + torch @ file:///tmp/torch.whl\n + triton==3.5.1\n"
    unparseable_errors = validate_dry_run_plan(unparseable_output, {}, cu128)
    assert any("unparseable planned additions" in err for err in unparseable_errors)

    # Plan that fails to include required primary constraint on empty env must fail closed
    incomplete_output = " + rich==15.0.0\n"
    incomplete_errors = validate_dry_run_plan(incomplete_output, {}, cu128)
    assert any("does not satisfy primary constraints" in err for err in incomplete_errors)

    # Valid complete dry-run plan passes
    valid_output = " + torch==2.9.1\n + triton==3.5.1\n + rich==15.0.0\n"
    assert validate_dry_run_plan(valid_output, {}, cu128) == []

    assert profile_matches_platform(cu128, "linux-x86_64-gnu") is True
    assert profile_matches_platform(cu128, "linux-x86_64-musl") is False
    assert profile_matches_platform(cu128, "darwin-aarch64") is False
