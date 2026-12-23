"""Isolated integration fixtures for ``qqtools.plugins.qexp``.

Overrides ``_qexp_integration_prerequisites`` from ``tests/integration/qexp/conftest.py``
so v2 integration tests retain ``qexp_resource_scope`` teardown and isolated temp roots
without pulling in legacy ``qqtools.plugins.qexp`` fixtures or monkeypatching ``os.fsync``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _qexp_integration_prerequisites(
    qexp_resource_scope,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Isolate process environment and temp roots via ``qexp_resource_scope``."""
    environment = qexp_resource_scope.child_environment()
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.delenv("TMUX_PANE", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("QEXP_CACHE_ROOT", raising=False)
    for name in (
        "TMPDIR",
        "TMP",
        "TEMP",
        "HOME",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "QEXP_MACHINE_RUNTIME_ROOT",
    ):
        monkeypatch.setenv(name, environment[name])

    for dir_key in ("XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
        Path(environment[dir_key]).mkdir(parents=True, exist_ok=True)

    local_temp_root = str(qexp_resource_scope.local_temp_root)
    monkeypatch.setattr(tempfile, "tempdir", local_temp_root)

    original_mkdtemp = tempfile.mkdtemp

    def _scoped_mkdtemp(suffix=None, prefix=None, dir=None):
        resolved_dir = local_temp_root if dir is None else dir
        return original_mkdtemp(suffix=suffix, prefix=prefix, dir=resolved_dir)

    monkeypatch.setattr(tempfile, "mkdtemp", _scoped_mkdtemp)

    original_temp_dir = tempfile.TemporaryDirectory

    class _ScopedTemporaryDirectory(original_temp_dir):
        def __init__(
            self,
            suffix=None,
            prefix=None,
            dir=None,
            ignore_cleanup_errors=False,
            *,
            delete=True,
        ):
            resolved_dir = local_temp_root if dir is None else dir
            super().__init__(
                suffix=suffix,
                prefix=prefix,
                dir=resolved_dir,
                ignore_cleanup_errors=ignore_cleanup_errors,
                delete=delete,
            )

    monkeypatch.setattr(tempfile, "TemporaryDirectory", _ScopedTemporaryDirectory)
