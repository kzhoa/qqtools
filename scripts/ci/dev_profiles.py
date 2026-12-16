"""Profile catalog, compatibility verification, and cooperative locking for ./scripts/dev."""

from __future__ import annotations

import contextlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

if sys.platform != "win32":
    import fcntl
else:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

PROFILE_CATALOG_FILENAME = "dev-profiles.toml"
DEV_PROFILE_ENV = "QQTOOLS_DEV_PROFILE"
HELD_LOCKS_ENV = "QQTOOLS_DEV_HELD_LOCKS"
LOCK_TIMEOUT_ENV = "QQTOOLS_DEV_LOCK_TIMEOUT_SECONDS"
DEFAULT_LOCK_TIMEOUT_SECONDS = 300.0
_PROFILE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_PYTHON_MINOR_RE = re.compile(r"^(\d+)\.(\d+)$")
_VALID_ROLES = frozenset({"dev", "qexp-minimal", "ci"})
_VALID_CUDA_FAMILIES = frozenset({"cpu", "cu12", "cu13"})
_NON_CUDA_NVIDIA_PACKAGES = frozenset({"nvidia-ml-py"})
_CUDA_VERSIONED_UNSUFFIXED_PACKAGES = frozenset(
    {
        "cuda-bindings",
        "cuda-toolkit",
        "nvidia-cublas",
        "nvidia-cuda-cccl",
        "nvidia-cuda-cupti",
        "nvidia-cuda-nvrtc",
        "nvidia-cuda-runtime",
        "nvidia-nvjitlink",
        "nvidia-nvtx",
    }
)
_CU13_ONLY_UNSUFFIXED_PACKAGES = frozenset(
    {
        "cuda-pathfinder",
        "nvidia-cufft",
        "nvidia-cufile",
        "nvidia-curand",
        "nvidia-cusolver",
        "nvidia-cusparse",
    }
)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class ProfileConfigError(ValueError):
    """Raised when dev-profiles.toml or profile selection is invalid."""


class EnvironmentLockError(RuntimeError):
    """Base error for cooperative environment locking."""


class NestedLockError(EnvironmentLockError):
    """Raised when a nested command attempts to acquire an exclusive lock already held by an ancestor."""


class EnvironmentLockBusyError(EnvironmentLockError):
    """Raised when a lock cannot be acquired within the allowed wait policy."""


@dataclass(frozen=True)
class ProfileConfig:
    """Validated development or validation environment profile."""

    name: str
    description: str
    role: str
    python: str
    python_tuple: tuple[int, int]
    platforms: tuple[str, ...]
    extras: tuple[str, ...]
    extra_deps: tuple[str, ...]
    deps: tuple[str, ...]
    constraints: tuple[str, ...]
    torch_backend: str | None
    cuda_family: str | None
    forbid: tuple[str, ...]
    forbid_prefixes: tuple[str, ...]


@dataclass(frozen=True)
class ProfileCatalog:
    """Loaded dev-profiles.toml catalog."""

    default_profile: str
    profiles: Mapping[str, ProfileConfig]


@dataclass(frozen=True)
class CompatibilityReport:
    """Result of checking installed distributions against a profile."""

    missing: tuple[str, ...]
    incompatible: tuple[str, ...]
    forbidden: tuple[str, ...]
    stack_errors: tuple[str, ...]

    @property
    def has_conflicts(self) -> bool:
        return bool(self.incompatible or self.forbidden or self.stack_errors)

    @property
    def is_ready(self) -> bool:
        return not (self.missing or self.has_conflicts)


def normalize_package_name(name: str) -> str:
    """Return PEP 503 canonical distribution name."""
    return str(canonicalize_name(name))


def _validate_profile_name(name: str) -> None:
    if not isinstance(name, str) or not _PROFILE_NAME_RE.fullmatch(name):
        raise ProfileConfigError(
            f"Invalid profile name {name!r}: must match {_PROFILE_NAME_RE.pattern!r} with no path separators."
        )
    if name == "default":
        raise ProfileConfigError("Profile name 'default' is reserved as an alias for default_profile.")
    if name.endswith(".lock"):
        raise ProfileConfigError(f"Profile name {name!r} must not end with '.lock'.")


def _parse_python_minor(value: object, *, label: str) -> tuple[str, tuple[int, int]]:
    if not isinstance(value, str):
        raise ProfileConfigError(f"{label} must be a string like '3.13'.")
    match = _PYTHON_MINOR_RE.fullmatch(value.strip())
    if match is None:
        raise ProfileConfigError(f"{label} {value!r} must have format 'MAJOR.MINOR' (e.g. '3.13').")
    major, minor = int(match.group(1)), int(match.group(2))
    return f"{major}.{minor}", (major, minor)


def _as_str_tuple(raw: object, *, label: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
        raise ProfileConfigError(f"{label} must be a list of non-empty strings.")
    return tuple(item.strip() for item in raw)


def _validate_requirements(items: Sequence[str], *, label: str) -> tuple[str, ...]:
    validated: list[str] = []
    for item in items:
        try:
            Requirement(item)
        except InvalidRequirement as exc:
            raise ProfileConfigError(f"Invalid requirement in {label}: {item!r} ({exc})") from exc
        validated.append(item)
    return tuple(validated)


def load_profile_catalog(path: Path) -> ProfileCatalog:
    """Load and strictly validate dev-profiles.toml."""
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ProfileConfigError(f"Failed to load {path}: {exc}") from exc

    raw_default = raw.get("default_profile")
    if not isinstance(raw_default, str) or not raw_default.strip():
        raise ProfileConfigError("dev-profiles.toml must define a non-empty top-level default_profile.")
    default_name = raw_default.strip()

    raw_profiles = raw.get("profiles")
    if not isinstance(raw_profiles, dict) or not raw_profiles:
        raise ProfileConfigError("dev-profiles.toml must define a non-empty [profiles] table.")

    profiles: dict[str, ProfileConfig] = {}
    for name, entry in raw_profiles.items():
        _validate_profile_name(name)
        if not isinstance(entry, dict):
            raise ProfileConfigError(f"[profiles.{name}] must be a table.")
        if "default" in entry:
            raise ProfileConfigError(
                f"[profiles.{name}] must not define 'default'; use top-level default_profile instead."
            )
        role = entry.get("role", "dev")
        if not isinstance(role, str) or role not in _VALID_ROLES:
            raise ProfileConfigError(f"[profiles.{name}].role must be one of {sorted(_VALID_ROLES)}, got {role!r}.")
        description = entry.get("description", "")
        if not isinstance(description, str) or not description.strip():
            raise ProfileConfigError(f"[profiles.{name}].description must be a non-empty string.")
        python_str, python_tuple = _parse_python_minor(entry.get("python", "3.13"), label=f"[profiles.{name}].python")
        platforms = _as_str_tuple(entry.get("platforms"), label=f"[profiles.{name}].platforms")
        extras = _as_str_tuple(entry.get("extras"), label=f"[profiles.{name}].extras")
        extra_deps = _validate_requirements(
            _as_str_tuple(entry.get("extra_deps"), label=f"[profiles.{name}].extra_deps"),
            label=f"[profiles.{name}].extra_deps",
        )
        deps = _validate_requirements(
            _as_str_tuple(entry.get("deps"), label=f"[profiles.{name}].deps"),
            label=f"[profiles.{name}].deps",
        )
        constraints = _validate_requirements(
            _as_str_tuple(entry.get("constraints"), label=f"[profiles.{name}].constraints"),
            label=f"[profiles.{name}].constraints",
        )
        raw_backend = entry.get("torch_backend")
        if raw_backend is not None and (not isinstance(raw_backend, str) or not raw_backend.strip()):
            raise ProfileConfigError(f"[profiles.{name}].torch_backend must be a non-empty string when set.")
        torch_backend = raw_backend.strip() if isinstance(raw_backend, str) else None

        raw_cuda_family = entry.get("cuda_family")
        if raw_cuda_family is not None:
            if not isinstance(raw_cuda_family, str) or raw_cuda_family.strip() not in _VALID_CUDA_FAMILIES:
                raise ProfileConfigError(
                    f"[profiles.{name}].cuda_family must be one of {sorted(_VALID_CUDA_FAMILIES)}, "
                    f"got {raw_cuda_family!r}."
                )
            cuda_family: str | None = raw_cuda_family.strip()
        elif torch_backend == "cpu":
            cuda_family = "cpu"
        elif torch_backend and torch_backend.startswith("cu12"):
            cuda_family = "cu12"
        elif torch_backend and torch_backend.startswith("cu13"):
            cuda_family = "cu13"
        else:
            cuda_family = None

        forbid = tuple(
            normalize_package_name(item)
            for item in _as_str_tuple(entry.get("forbid"), label=f"[profiles.{name}].forbid")
        )
        forbid_prefixes = tuple(
            item.lower()
            for item in _as_str_tuple(entry.get("forbid_prefixes"), label=f"[profiles.{name}].forbid_prefixes")
        )
        profiles[name] = ProfileConfig(
            name=name,
            description=description.strip(),
            role=role,
            python=python_str,
            python_tuple=python_tuple,
            platforms=platforms,
            extras=extras,
            extra_deps=extra_deps,
            deps=deps,
            constraints=constraints,
            torch_backend=torch_backend,
            cuda_family=cuda_family,
            forbid=forbid,
            forbid_prefixes=forbid_prefixes,
        )

    if default_name not in profiles:
        raise ProfileConfigError(f"default_profile {default_name!r} is not defined under [profiles].")
    if profiles[default_name].role != "dev":
        raise ProfileConfigError(
            f"default_profile {default_name!r} must have role='dev', got {profiles[default_name].role!r}."
        )
    if "qexp-minimal" not in profiles or profiles["qexp-minimal"].role != "qexp-minimal":
        raise ProfileConfigError("dev-profiles.toml must define [profiles.qexp-minimal] with role = 'qexp-minimal'.")

    return ProfileCatalog(default_profile=default_name, profiles=profiles)


def select_dev_profile(catalog: ProfileCatalog, raw_selector: str | None) -> tuple[ProfileConfig, bool]:
    """Resolve QQTOOLS_DEV_PROFILE to (profile, is_default)."""
    selector = (raw_selector or "").strip()
    if not selector or selector == "default" or selector == catalog.default_profile:
        return catalog.profiles[catalog.default_profile], True
    profile = catalog.profiles.get(selector)
    dev_names = sorted(name for name, cfg in catalog.profiles.items() if cfg.role == "dev")
    if profile is None:
        raise ProfileConfigError(
            f"Unknown {DEV_PROFILE_ENV}={selector!r}. Available dev profiles: {', '.join(dev_names)}."
        )
    if profile.role != "dev":
        raise ProfileConfigError(
            f"Profile {selector!r} has role={profile.role!r} and cannot be selected via {DEV_PROFILE_ENV}. "
            f"Available dev profiles: {', '.join(dev_names)}."
        )
    return profile, False


def get_qexp_minimal_profile(catalog: ProfileCatalog) -> ProfileConfig:
    """Return the validated minimal qexp profile."""
    return catalog.profiles["qexp-minimal"]


def detect_platform_tag() -> str:
    """Return a canonical platform tag distinguishing GNU/Linux from musl."""
    arch = platform.machine().lower()
    if arch in ("amd64", "x86_64"):
        arch = "x86_64"
    elif arch in ("arm64", "aarch64"):
        arch = "aarch64"
    if sys.platform == "linux":
        libc_name = platform.libc_ver()[0].lower()
        libc_tag = "gnu" if libc_name == "glibc" else "musl"
        return f"linux-{arch}-{libc_tag}"
    return f"{sys.platform}-{arch}"


def profile_matches_platform(profile: ProfileConfig, current_platform: str | None = None) -> bool:
    """Return whether current_platform satisfies profile.platforms (empty means all)."""
    if not profile.platforms:
        return True
    tag = detect_platform_tag() if current_platform is None else current_platform
    return tag in profile.platforms


def is_cuda_native_package(name: str) -> bool:
    """Return True for CUDA/GPU native packages (excluding pure-Python nvidia-ml-py)."""
    norm = normalize_package_name(name)
    if norm in _NON_CUDA_NVIDIA_PACKAGES:
        return False
    return norm == "triton" or norm.startswith("nvidia-") or norm.startswith("cuda-")


def infer_installed_cuda_family(installed: Mapping[str, str]) -> str | None:
    """Infer installed CUDA/CPU native family ('cpu', 'cu12', 'cu13', 'mixed', 'unknown', or None)."""
    has_cu12 = False
    has_cu13 = False
    has_unknown_cuda = False
    for raw_name, raw_ver in installed.items():
        norm = normalize_package_name(raw_name)
        if norm == "torch":
            if "+cu12" in raw_ver:
                has_cu12 = True
            elif "+cu13" in raw_ver:
                has_cu13 = True
            continue
        if not is_cuda_native_package(norm):
            continue
        if norm == "triton":
            continue
        if norm.endswith("-cu12"):
            has_cu12 = True
        elif norm.endswith("-cu13") or norm in _CU13_ONLY_UNSUFFIXED_PACKAGES:
            has_cu13 = True
        elif norm in _CUDA_VERSIONED_UNSUFFIXED_PACKAGES:
            if raw_ver.startswith("12."):
                has_cu12 = True
            elif raw_ver.startswith("13."):
                has_cu13 = True
            else:
                has_unknown_cuda = True
        else:
            has_unknown_cuda = True
    if has_unknown_cuda:
        return "unknown"
    if has_cu12 and has_cu13:
        return "mixed"
    if has_cu12:
        return "cu12"
    if has_cu13:
        return "cu13"
    torch_ver = installed.get("torch")
    if torch_ver and "+cpu" in torch_ver:
        return "cpu"
    return None


@dataclass(frozen=True)
class EnvironmentMetadata:
    """Isolated metadata snapshot of a target Python virtual environment."""

    installed: Mapping[str, str]
    markers: Mapping[str, bool]
    qqtools_install_kind: str | None = None
    importable_forbidden: tuple[str, ...] = ()


def inspect_environment_metadata(
    python: Path,
    requirements: Sequence[str] = (),
    *,
    check_importable: Sequence[str] = (),
) -> EnvironmentMetadata | None:
    """Inspect installed distributions, qqtools editable status, and target markers via stdlib-only python -I -B."""
    probe = """
import importlib.util, json, os, platform, sys, sysconfig
from importlib.metadata import distributions

site_paths = list(dict.fromkeys(
    p for p in (sysconfig.get_path("purelib"), sysconfig.get_path("platlib")) if p
))

# Classify qqtools editable status strictly from site-packages metadata so .pth-exposed
# workspace egg-info cannot overwrite a confirmed editable installation.
qqtools_install_kind = None
site_installed = {}
for dist in distributions(path=site_paths):
    name = dist.metadata.get("Name")
    if not name:
        continue
    site_installed[name] = dist.version
    if name.lower().replace("_", "-") == "qqtools":
        kind = "non-editable"
        direct_url = dist.read_text("direct_url.json")
        if direct_url:
            try:
                parsed = json.loads(direct_url)
                if isinstance(parsed, dict) and isinstance(parsed.get("dir_info"), dict) and parsed["dir_info"].get("editable") is True:
                    kind = "editable"
            except ValueError:
                pass
        if kind != "editable":
            files = dist.files or ()
            if any(str(path).endswith(".pth") and "__editable__" in str(path) for path in files):
                kind = "editable"
        if qqtools_install_kind != "editable":
            qqtools_install_kind = kind

# Also collect all distributions visible on isolated sys.path (including .pth and system site-packages)
# so externally exposed forbidden packages (e.g., triton/rich/torch) are always detected.
installed = dict(site_installed)
for dist in distributions():
    name = dist.metadata.get("Name")
    if name and name not in installed:
        installed[name] = dist.version

importable_forbidden = []
for mod in sys.argv[1:]:
    try:
        if importlib.util.find_spec(mod) is not None:
            importable_forbidden.append(mod)
    except (ImportError, ValueError, AttributeError):
        pass

def _format_full_version(info):
    version = f"{info.major}.{info.minor}.{info.micro}"
    if info.releaselevel != "final":
        version += info.releaselevel[0] + str(info.serial)
    return version

marker_env = {
    "os_name": os.name,
    "sys_platform": sys.platform,
    "platform_machine": platform.machine(),
    "platform_python_implementation": platform.python_implementation(),
    "platform_release": platform.release(),
    "platform_system": platform.system(),
    "platform_version": platform.version(),
    "python_version": ".".join(platform.python_version_tuple()[:2]),
    "python_full_version": platform.python_version(),
    "implementation_name": sys.implementation.name,
    "implementation_version": _format_full_version(sys.implementation.version),
}
print(json.dumps({
    "installed": installed,
    "marker_env": marker_env,
    "qqtools_install_kind": qqtools_install_kind,
    "importable_forbidden": importable_forbidden,
}))
"""
    try:
        completed = subprocess.run(
            [str(python), "-I", "-B", "-c", probe, *check_importable],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    try:
        payload = json.loads(completed.stdout)
        installed = {normalize_package_name(k): str(v) for k, v in payload["installed"].items()}
        marker_env = {str(k): str(v) for k, v in payload["marker_env"].items()}
        qqtools_kind = payload.get("qqtools_install_kind")
        if qqtools_kind is not None:
            qqtools_kind = str(qqtools_kind)
        importable = tuple(str(item) for item in payload.get("importable_forbidden", ()))
    except (ValueError, KeyError, TypeError):
        return None
    markers: dict[str, bool] = {}
    for raw in dict.fromkeys(requirements):
        req = Requirement(raw)
        markers[raw] = True if req.marker is None else bool(req.marker.evaluate(marker_env))
    return EnvironmentMetadata(
        installed=installed,
        markers=markers,
        qqtools_install_kind=qqtools_kind,
        importable_forbidden=importable,
    )


def _matches_requirement_version(req: Requirement, installed_version: str) -> bool:
    """Match concrete == specifiers by exact raw version string and remaining specifiers via PEP 440."""
    specifiers = list(req.specifier)
    if not specifiers:
        return True
    remaining = []
    for spec in specifiers:
        if spec.operator == "==" and not spec.version.endswith(".*"):
            if installed_version != spec.version:
                return False
        else:
            remaining.append(str(spec))
    if not remaining:
        return True
    try:
        return Version(installed_version) in SpecifierSet(",".join(remaining))
    except InvalidVersion:
        return False


def evaluate_profile_compatibility(
    installed: Mapping[str, str],
    profile: ProfileConfig,
    *,
    marker_results: Mapping[str, bool] | None = None,
    apply_constraints: bool = True,
    required_packages: Sequence[str] = (),
) -> CompatibilityReport:
    """Evaluate installed packages against a profile's constraints, exclusions, and native stack invariants."""
    norm_installed = {normalize_package_name(k): v for k, v in installed.items()}
    missing: list[str] = []
    incompatible: list[str] = []
    forbidden: list[str] = []
    stack_errors: list[str] = []

    def _marker_active(raw: str, req: Requirement) -> bool:
        if marker_results is not None and raw in marker_results:
            return marker_results[raw]
        return True if req.marker is None else bool(req.marker.evaluate())

    # 1. Explicit forbidden names and prefixes (e.g. qexp-minimal)
    for pkg_name in sorted(norm_installed):
        if pkg_name in profile.forbid or any(pkg_name.startswith(prefix) for prefix in profile.forbid_prefixes):
            forbidden.append(f"{pkg_name}=={norm_installed[pkg_name]}")

    # 2. Required packages (e.g. pyproject.toml requirements or qexp-minimal deps)
    for raw in dict.fromkeys(required_packages):
        req = Requirement(raw)
        if not _marker_active(raw, req):
            continue
        norm = normalize_package_name(req.name)
        installed_ver = norm_installed.get(norm)
        if installed_ver is None:
            missing.append(raw)
        elif not _matches_requirement_version(req, installed_ver):
            incompatible.append(f"{norm}: installed {installed_ver}, required {raw}")

    # 3. Profile primary constraints (when platform matches)
    if apply_constraints:
        for raw in dict.fromkeys(profile.constraints):
            req = Requirement(raw)
            if not _marker_active(raw, req):
                continue
            norm = normalize_package_name(req.name)
            installed_ver = norm_installed.get(norm)
            if installed_ver is None:
                if raw not in missing:
                    missing.append(raw)
            elif not _matches_requirement_version(req, installed_ver):
                msg = f"{norm}: installed {installed_ver}, profile '{profile.name}' requires {raw}"
                if msg not in incompatible:
                    incompatible.append(msg)

        # 4. Native CUDA / CPU stack family invariants
        installed_family = infer_installed_cuda_family(norm_installed)
        if profile.cuda_family == "cpu":
            cuda_pkgs = sorted(f"{name}=={ver}" for name, ver in norm_installed.items() if is_cuda_native_package(name))
            if cuda_pkgs:
                stack_errors.append(
                    f"CPU profile '{profile.name}' forbids installed CUDA/GPU packages: {', '.join(cuda_pkgs)}"
                )
        elif profile.cuda_family in ("cu12", "cu13"):
            if installed_family == "mixed":
                stack_errors.append(
                    f"Environment contains mixed CUDA 12 and CUDA 13 native distributions; "
                    f"reprovision a clean environment for profile '{profile.name}'."
                )
            elif installed_family == "unknown":
                stack_errors.append(
                    f"Environment contains unrecognized CUDA/GPU native distributions; "
                    f"refusing to mix with profile '{profile.name}'."
                )
            elif installed_family is not None and installed_family != profile.cuda_family:
                stack_errors.append(
                    f"Incompatible native stack: installed {installed_family}, "
                    f"profile '{profile.name}' requires {profile.cuda_family}."
                )

    return CompatibilityReport(
        missing=tuple(missing),
        incompatible=tuple(incompatible),
        forbidden=tuple(forbidden),
        stack_errors=tuple(stack_errors),
    )


def parse_dry_run_plan(output: str) -> tuple[list[str], dict[str, str], list[str]]:
    """Parse uv pip install --dry-run output into (removals_or_reinstalls, additions, unparseable)."""
    removals: list[str] = []
    additions: dict[str, str] = {}
    unparseable: list[str] = []
    for raw_line in output.splitlines():
        stripped = _ANSI_ESCAPE_RE.sub("", raw_line).strip()
        if stripped.startswith(("- ", "~ ")):
            token = stripped[2:].strip().split()[0]
            removals.append(token)
        elif stripped.startswith("+ "):
            rest = stripped[2:].strip()
            token = rest.split()[0] if rest else ""
            if "==" in token and not rest.startswith(("/", ".")):
                pkg_name, pkg_ver = token.split("==", 1)
                if pkg_name and pkg_ver:
                    additions[normalize_package_name(pkg_name)] = pkg_ver
                    continue
            unparseable.append(stripped)
    return removals, additions, unparseable


def find_unexpected_dry_run_removals(output: str, installed: Mapping[str, str]) -> list[str]:
    """Parse uv pip install --dry-run output for unexpected package removals/reinstalls."""
    norm_installed = {normalize_package_name(k): v for k, v in installed.items()}
    raw_removals, _, _ = parse_dry_run_plan(output)
    removals: list[str] = []
    for token in raw_removals:
        pkg_name = token.split("==", 1)[0]
        norm = normalize_package_name(pkg_name)
        if norm in norm_installed and norm != "qqtools":
            removals.append(token)
    return removals


def validate_dry_run_plan(
    output: str,
    installed: Mapping[str, str],
    profile: ProfileConfig,
    *,
    marker_results: Mapping[str, bool] | None = None,
    apply_constraints: bool = True,
) -> list[str]:
    """Validate planned removals, reinstalls, and additions from uv pip install --dry-run before mutating."""
    errors: list[str] = []
    unexpected_removals = find_unexpected_dry_run_removals(output, installed)
    if unexpected_removals:
        errors.append(f"unexpected removals/replacements: {', '.join(unexpected_removals)}")

    _, additions, unparseable = parse_dry_run_plan(output)
    if unparseable:
        errors.append(f"unparseable planned additions: {', '.join(unparseable)}")

    planned = {normalize_package_name(k): v for k, v in installed.items()}
    planned.update(additions)
    planned_report = evaluate_profile_compatibility(
        planned,
        profile,
        marker_results=marker_results,
        apply_constraints=apply_constraints,
        required_packages=(),
    )
    if planned_report.has_conflicts:
        details = [*planned_report.stack_errors, *planned_report.incompatible, *planned_report.forbidden]
        errors.append(f"incompatible planned additions: {'; '.join(details)}")
    if apply_constraints and planned_report.missing:
        errors.append(f"planned installation does not satisfy primary constraints: {', '.join(planned_report.missing)}")
    return errors


def has_ancestor_environment_lock() -> list[str]:
    """Return any environment lock paths held by ancestor ./scripts/dev processes."""
    return [entry for entry in os.environ.get(HELD_LOCKS_ENV, "").split(os.pathsep) if entry]


def _resolve_lock_timeout(timeout_seconds: float | None) -> float:
    if timeout_seconds is not None:
        return timeout_seconds
    raw = os.environ.get(LOCK_TIMEOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_LOCK_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_LOCK_TIMEOUT_SECONDS
    return max(0.0, value)


@contextlib.contextmanager
def cooperative_environment_lock(
    lock_path: Path,
    *,
    exclusive: bool,
    no_wait: bool = False,
    timeout_seconds: float | None = None,
) -> Iterator[None]:
    """Acquire a cooperative POSIX flock RWLock on a sibling lockfile.

    Propagates HELD_LOCKS_ENV while held so nested `./scripts/dev env`
    invocations fail fast instead of deadlocking.
    """
    resolved = lock_path.expanduser().resolve()
    resolved_str = str(resolved)
    previous_env = os.environ.get(HELD_LOCKS_ENV)
    existing_held = [entry for entry in (previous_env or "").split(os.pathsep) if entry]

    if exclusive and existing_held:
        raise NestedLockError(
            f"Refusing nested exclusive lock on {resolved}: ancestor ./scripts/dev holds {', '.join(existing_held)}."
        )

    resolved.parent.mkdir(parents=True, exist_ok=True)
    updated_held = os.pathsep.join(dict.fromkeys([*existing_held, resolved_str]))

    if fcntl is None:  # pragma: no cover - Windows fallback
        os.environ[HELD_LOCKS_ENV] = updated_held
        try:
            yield
        finally:
            if previous_env is None:
                os.environ.pop(HELD_LOCKS_ENV, None)
            else:
                os.environ[HELD_LOCKS_ENV] = previous_env
        return

    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    timeout = _resolve_lock_timeout(timeout_seconds)
    fd = os.open(str(resolved), os.O_CREAT | os.O_RDWR, 0o666)
    try:
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            if no_wait:
                kind = "exclusive" if exclusive else "shared"
                raise EnvironmentLockBusyError(
                    f"Environment lock {resolved} is busy; cannot acquire {kind} lock with --no-wait."
                ) from None
            kind = "exclusive provisioning" if exclusive else "shared read"
            print(f"Waiting for {kind} lock ({resolved})...", file=sys.stderr, flush=True)
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fcntl.flock(fd, mode | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise EnvironmentLockBusyError(
                            f"Timed out after {timeout:.0f}s waiting for {kind} lock ({resolved})."
                        ) from None
                    time.sleep(0.1)
        os.environ[HELD_LOCKS_ENV] = updated_held
        try:
            yield
        finally:
            if previous_env is None:
                os.environ.pop(HELD_LOCKS_ENV, None)
            else:
                os.environ[HELD_LOCKS_ENV] = previous_env
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
