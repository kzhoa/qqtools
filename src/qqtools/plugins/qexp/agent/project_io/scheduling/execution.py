"""Worker-side Project mutations for ready-index builds."""

from collections.abc import Callable
from typing import Any

from ....config_types import RootConfig
from ....runtime.project_format import validate_project_format
from ....runtime.ready_v3 import advance_ranked_ready_index_build
from ....runtime.store import fenced_mutations


def run(kind: str, cfg: RootConfig, before_shared_mutation: Callable[[], None]) -> dict[str, Any]:
    if kind != "scheduler_ready_index_build":
        raise ValueError(f"Unknown scheduling operation {kind!r}.")
    validate_project_format(cfg)
    with fenced_mutations(cfg.shared_root, before_shared_mutation):
        return advance_ranked_ready_index_build(cfg, max_markers=64, mutation_fence=before_shared_mutation)
