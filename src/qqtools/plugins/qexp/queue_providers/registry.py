"""Static built-in QueueProvider registry and test-only scoped override."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from ..runtime.queue_contracts import QueueProviderProtocol
from .ranked_v1 import RankedV1QueueProvider

DEFAULT_QUEUE_PROVIDER_NAME = "ranked_v1"

_RANKED_V1_PROVIDER = RankedV1QueueProvider()
_BUILTIN_QUEUE_PROVIDERS: dict[str, QueueProviderProtocol] = {
    DEFAULT_QUEUE_PROVIDER_NAME: _RANKED_V1_PROVIDER,
}
_TEST_PROVIDER_OVERRIDE: ContextVar[QueueProviderProtocol | None] = ContextVar(
    "qexp_test_queue_provider_override",
    default=None,
)


def get_queue_provider(name: str | None = None) -> QueueProviderProtocol:
    """Return a static built-in QueueProvider (or the active test override)."""
    override = _TEST_PROVIDER_OVERRIDE.get()
    if name is None:
        return override if override is not None else _RANKED_V1_PROVIDER
    if override is not None and override.provider_name == name:
        return override
    provider = _BUILTIN_QUEUE_PROVIDERS.get(name)
    if provider is None:
        raise ValueError(f"Unknown static QueueProvider: {name!r}.")
    return provider


def list_builtin_queue_providers() -> tuple[str, ...]:
    """Return the tuple of statically registered built-in QueueProvider names."""
    return tuple(sorted(_BUILTIN_QUEUE_PROVIDERS))


@contextmanager
def override_queue_provider(provider: QueueProviderProtocol) -> Iterator[QueueProviderProtocol]:
    """Test-only scoped context manager binding an alternate static QueueProvider."""
    if not isinstance(provider, QueueProviderProtocol):
        raise TypeError(f"Expected QueueProviderProtocol, got {type(provider).__name__}.")
    token = _TEST_PROVIDER_OVERRIDE.set(provider)
    try:
        yield provider
    finally:
        _TEST_PROVIDER_OVERRIDE.reset(token)


__all__ = [
    "DEFAULT_QUEUE_PROVIDER_NAME",
    "get_queue_provider",
    "list_builtin_queue_providers",
    "override_queue_provider",
]
