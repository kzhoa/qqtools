from __future__ import annotations

from qqtools.plugins.qexp.commands.configuration import show_config


def test_agent_config_source_normalizes_internal_provenance(monkeypatch) -> None:
    monkeypatch.setattr(
        "qqtools.plugins.qexp.commands.configuration.agent_config_payload",
        lambda _runtime: {"agent_name": "gpu-1", "agent_mode": "daemon", "provenance": "init_explicit"},
    )

    result = show_config("agent", cfg=None, runtime=object())

    assert result["source"] == "configured"
    assert result["values"]["provenance"] == "init_explicit"
