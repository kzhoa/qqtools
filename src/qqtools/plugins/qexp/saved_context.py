"""Local fallback Project selection shared by CLI and runtime callers."""

import json
import os
from pathlib import Path
from typing import Any

_CONTEXT_PATH = Path.home() / ".qqtools" / "qexp-context.json"


def normalize_project_path(value: str | os.PathLike[str]) -> Path:
    """Normalize a project directory or a ``.qexp`` control directory."""
    path = Path(value).expanduser()
    if path.name != ".qexp":
        path /= ".qexp"
    return path.resolve()


def context_path() -> Path:
    """Return the current local Project-context file locator."""
    return _CONTEXT_PATH


def save_context(shared_root: str | Path) -> Path:
    """Save the canonical local default-project locator."""
    locator = context_path()
    from .runtime.store import atomic_replace

    root = Path(shared_root).expanduser().resolve()

    atomic_replace(locator, {"shared_root": str(root)})
    return locator


def load_context() -> dict[str, Any] | None:
    locator = context_path()
    try:
        context = json.loads(locator.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as exc:
        from .cli.project_presentation import encode_display_text

        raise ValueError(
            f"qexp CLI context at {encode_display_text(str(locator))} is malformed: {encode_display_text(str(exc))}"
        ) from exc
    if not isinstance(context, dict):
        raise ValueError(f"Expected JSON object at {locator!r}.")
    shared_root = context.get("shared_root")
    if not isinstance(shared_root, str) or not shared_root:
        raise ValueError(f"qexp CLI context at {locator!r} shared_root must be a non-empty string.")
    return context


def clear_context() -> bool:
    locator = context_path()
    try:
        locator.unlink()
    except FileNotFoundError:
        return False
    return True


def describe_context(shared_root: str | None) -> str:
    if not shared_root:
        return "Saved Project: none (cwd discovery applies inside a Project)"
    from .cli.project_presentation import encode_display_text

    return f"Default project: {encode_display_text(shared_root.removesuffix('/.qexp'))}"
