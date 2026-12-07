"""Control-operation coverage for empty Groups created before service activation."""

from __future__ import annotations

from pathlib import Path

from .paths import shared_paths
from .records import validate_group_name, validate_identifier
from .responsibility_store import DurableIO
from .store import atomic_replace, check_mutation_fence


def _directory(root: Path, name: str) -> Path:
    return shared_paths(root)["indexes"] / "group-early-controls" / validate_group_name(name)


def begin_empty_group(root: Path, name: str) -> None:
    from .group_discovery.activation import is_group_service_active

    if is_group_service_active(root):
        return
    directory = _directory(root, name)
    check_mutation_fence(directory)
    directory.mkdir(parents=True, exist_ok=True)
    io = DurableIO()
    io.sync_directory(directory.parent, "group_control_coverage")
    io.sync_directory(directory.parent.parent, "group_control_coverage")


def prepare_control(root: Path, name: str, operation_id: str) -> None:
    directory = _directory(root, name)
    if directory.is_dir():
        path = directory / f"{validate_identifier(operation_id, 'operation_id')}.json"
        if not path.exists():
            atomic_replace(path, {"operation_id": operation_id})


def finish_control(root: Path, name: str, operation_id: str) -> None:
    path = _directory(root, name) / f"{validate_identifier(operation_id, 'operation_id')}.json"
    check_mutation_fence(path)
    try:
        path.unlink()
    except FileNotFoundError:
        return
    DurableIO().sync_directory(path.parent, "group_control_coverage")
