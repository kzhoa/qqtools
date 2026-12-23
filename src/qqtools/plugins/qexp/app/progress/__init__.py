"""PEP 562 lazy public facade for ``qexp.app.progress``.

Submodules load only on explicit attribute access via in-function relative
imports (zero ``importlib`` and zero eager heavy imports).
"""

from __future__ import annotations

_EXPORTS: dict[str, tuple[str, str]] = {
    # policy
    "DEFAULT_PROGRESS_INTERVAL_SECONDS": ("policy", "DEFAULT_PROGRESS_INTERVAL_SECONDS"),
    "LIVE_PROGRESS_CLI_MODES": ("policy", "LIVE_PROGRESS_CLI_MODES"),
    "MIN_PROGRESS_INTERVAL_SECONDS": ("policy", "MIN_PROGRESS_INTERVAL_SECONDS"),
    "PolicySource": ("policy", "PolicySource"),
    "ProgressPolicyView": ("policy", "ProgressPolicyView"),
    "build_progress_policy": ("policy", "build_progress_policy"),
    "canonical_interval_seconds": ("policy", "canonical_interval_seconds"),
    "load_progress_policy": ("policy", "load_progress_policy"),
    "normalize_live_progress_option": ("policy", "normalize_live_progress_option"),
    "reset_progress_policy": ("policy", "reset_progress_policy"),
    "resolve_progress_policy": ("policy", "resolve_progress_policy"),
    "set_progress_policy": ("policy", "set_progress_policy"),
    "show_progress_policy": ("policy", "show_progress_policy"),
    "validate_interval_seconds": ("policy", "validate_interval_seconds"),
    "validate_live_progress_request": ("policy", "validate_live_progress_request"),
    # format
    "ProgressEtaTracker": ("format", "ProgressEtaTracker"),
    "compute_progress_eta_seconds": ("format", "compute_progress_eta_seconds"),
    "format_progress_compact": ("format", "format_progress_compact"),
    "format_progress_details": ("format", "format_progress_details"),
    "format_progress_eta": ("format", "format_progress_eta"),
    "format_scoped_counter": ("format", "format_scoped_counter"),
    # pull_log
    "DEFAULT_PULL_BATCH_TIMEOUT_SECONDS": ("pull_log", "DEFAULT_PULL_BATCH_TIMEOUT_SECONDS"),
    "DEFAULT_PULL_TIMEOUT_SECONDS": ("pull_log", "DEFAULT_PULL_TIMEOUT_SECONDS"),
    "DEFAULT_TAIL_MAX_BYTES": ("pull_log", "DEFAULT_TAIL_MAX_BYTES"),
    "MAX_CONCURRENT_LOG_PULLS": ("pull_log", "MAX_CONCURRENT_LOG_PULLS"),
    "MAX_METRICS": ("pull_log", "MAX_METRICS"),
    "LogPullRequest": ("pull_log", "LogPullRequest"),
    "parse_progress_from_log_text": ("pull_log", "parse_progress_from_log_text"),
    "pull_progress_batch": ("pull_log", "pull_progress_batch"),
    "pull_progress_from_attempt_log": ("pull_log", "pull_progress_from_attempt_log"),
    "read_confined_log_tail": ("pull_log", "read_confined_log_tail"),
    "set_late_guard_error_hook": ("pull_log", "set_late_guard_error_hook"),
    # projector
    "MAX_PAYLOAD_V3_BYTES": ("projector", "MAX_PAYLOAD_V3_BYTES"),
    "MAX_SNAPSHOT_V3_BYTES": ("projector", "MAX_SNAPSHOT_V3_BYTES"),
    "PROTOCOL_VERSION_V3": ("projector", "PROTOCOL_VERSION_V3"),
    "SharedProgressProjectionLockRank": ("projector", "SharedProgressProjectionLockRank"),
    "progress_projection_lock_key": ("projector", "progress_projection_lock_key"),
    "progress_snapshot_path": ("projector", "progress_snapshot_path"),
    "publish_v3_snapshot": ("projector", "publish_v3_snapshot"),
    "semantic_key_v3": ("projector", "semantic_key_v3"),
    "validate_payload_v3": ("projector", "validate_payload_v3"),
    "validate_snapshot_v3": ("projector", "validate_snapshot_v3"),
    # reader
    "PullCallable": ("reader", "PullCallable"),
    "arbitrate_progress": ("reader", "arbitrate_progress"),
    "observe_attempt_progress": ("reader", "observe_attempt_progress"),
    "observe_task_progress": ("reader", "observe_task_progress"),
    "read_push_v3_snapshot": ("reader", "read_push_v3_snapshot"),
}

__all__ = tuple(sorted(_EXPORTS))


def _load_submodule(mod_name: str) -> object:
    if mod_name == "policy":
        from . import policy

        return policy
    if mod_name == "format":
        from . import format as progress_format

        return progress_format
    if mod_name == "pull_log":
        from . import pull_log

        return pull_log
    if mod_name == "projector":
        from . import projector

        return projector
    if mod_name == "reader":
        from . import reader

        return reader
    raise AttributeError(f"Unknown progress submodule {mod_name!r}")


def __getattr__(name: str) -> object:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    value = getattr(_load_submodule(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
