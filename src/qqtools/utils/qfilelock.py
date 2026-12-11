from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

# PyTorch declares filelock as a runtime dependency, so it is available with torch.
from filelock import FileLock

__all__ = ["_FileLockWriteGuard"]


class _FileLockWriteGuard:
    """Serialize idempotent artifact writes across processes using a filesystem lock.

    The readiness predicate is checked before and after locking. The writer must make its
    outputs atomically visible before the predicate can return ``True``.
    """

    def __init__(
        self,
        lock_path: str | Path,
        is_ready: Callable[[], bool],
        *,
        timeout: float = -1,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.is_ready = is_ready
        self.timeout = float(timeout)

    def ensure(self, writer: Callable[[], Any]) -> bool:
        """Run ``writer`` once and return whether this process performed the write."""
        if self.is_ready():
            return False

        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.lock_path), timeout=self.timeout):
            if self.is_ready():
                return False
            writer()
            if not self.is_ready():
                raise RuntimeError(
                    f"Guarded writer completed, but the readiness check is still false: {self.lock_path}"
                )
        return True
