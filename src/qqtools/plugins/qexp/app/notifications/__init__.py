"""PEP 562 lazy public facade for ``qexp.app.notifications``.

Zero eager top-level submodule imports so ``entry/agent.py`` importing only
``cleanup`` or ``store`` never loads ``delivery``, ``project``, or ``projections``.
Uses explicit in-function relative imports (no ``importlib``).
"""

from __future__ import annotations

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "models": (
        "GroupSettlementEvent",
        "NotificationEvent",
        "NotificationTransportError",
        "Notifier",
        "ProjectReadinessEvent",
        "TaskLifecycleEvent",
    ),
    "store": (
        "LocalNotificationPolicyLockRank",
        "NotificationPolicyBusyError",
        "NotificationResolutionError",
        "credential_path",
        "load_policy",
        "load_policy_unlocked",
        "policy_guard",
        "policy_lock_path",
        "policy_path",
        "policy_read_guard",
        "read_webhook",
        "redact_webhook",
        "replace_policy",
        "replace_policy_unlocked",
        "resolve_delivery",
        "resolve_policy",
        "stage_webhook",
        "validate_override",
        "validate_webhook",
    ),
    "feishu": ("FeishuNotifier", "feishu_delivery_context"),
    "delivery": (
        "REGISTRY",
        "CompositeProjectionSink",
        "NotificationEventSink",
        "NotificationHook",
        "claim_notification",
        "deliver_project_readiness_event",
        "notification_delivery_fence",
        "notification_key",
        "notification_runtime",
        "test_send",
    ),
    "cleanup": (
        "cleanup_credentials",
        "credential_retention_status",
        "make_credential_cleanup_hook",
        "mark_reference",
    ),
}
_EXPORT_TO_SUBMODULE = {name: mod for mod, names in _SUBMODULE_EXPORTS.items() for name in names}
__all__: tuple[str, ...] = tuple(sorted(_EXPORT_TO_SUBMODULE))


def _load_submodule(mod_name: str) -> object:
    if mod_name == "models":
        from . import models

        return models
    if mod_name == "store":
        from . import store

        return store
    if mod_name == "feishu":
        from . import feishu

        return feishu
    if mod_name == "delivery":
        from . import delivery

        return delivery
    if mod_name == "cleanup":
        from . import cleanup

        return cleanup
    raise AttributeError(f"Unknown notifications submodule {mod_name!r}")


def __getattr__(name: str) -> object:
    mod_name = _EXPORT_TO_SUBMODULE.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_load_submodule(mod_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
