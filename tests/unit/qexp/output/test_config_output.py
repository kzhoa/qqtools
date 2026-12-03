from __future__ import annotations

import json

from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render


def test_config_show_expands_nested_values_into_readable_sections() -> None:
    result = {
        "action": "show",
        "section": "lease",
        "scope": "project",
        "source": "configured",
        "applies_to": "new_claims",
        "effective_values": {
            "lease_policy": {
                "ttl_seconds": 120,
                "clock_provider_priority": ["chrony", "linux_adjtimex"],
            },
            "revision": 3,
        },
    }

    human = render(CliOutput(OutputKind.CONFIG, result), "human")

    assert "Configuration\n  Action: show\n  Section: lease" in human
    assert "Values\n  Lease policy\n    TTL seconds: 120" in human
    assert "Clock provider priority: chrony, linux_adjtimex" in human
    assert "  Revision: 3" in human
    assert "Values:" not in human
    assert "Retention" not in human
    assert json.loads(render(CliOutput(OutputKind.CONFIG, result), "json")) == result
