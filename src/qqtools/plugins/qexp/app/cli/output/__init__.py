"""Output registry, rendering contracts, and pure-stdlib CLI presentation facade."""

from __future__ import annotations

from .registry import (
    OUTPUT_CONTRACTS,
    CliOutput,
    OutputContract,
    OutputKind,
    RenderContext,
    format_reason_ref,
    register_renderer,
    render,
    serialize_json,
)

__all__ = (
    "OUTPUT_CONTRACTS",
    "CliOutput",
    "OutputContract",
    "OutputKind",
    "RenderContext",
    "format_reason_ref",
    "register_renderer",
    "render",
    "serialize_json",
)
