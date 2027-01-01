"""Shared public exceptions for built-in ``qqtools.torch.optim`` optimizers."""

from __future__ import annotations

__all__ = ["NonFiniteGradientError"]


class NonFiniteGradientError(FloatingPointError):
    """Non-finite gradients detected before any optimizer-owned mutation.

    This is the sole exception granting the optimizer's pre-write zero-mutation
    guarantee: parameters, optimizer state keys/tensors, step counters, and
    group metadata remain untouched. All other exceptions carry no rollback
    guarantee.
    """
