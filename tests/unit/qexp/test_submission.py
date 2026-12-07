from __future__ import annotations

import pytest

from qqtools.plugins.qexp.runtime.submission_plan import _resolved_specs


def test_resolved_specs_rejects_string_command() -> None:
    with pytest.raises(ValueError, match="command must be a non-empty list of strings"):
        _resolved_specs([{"command": "echo hello"}], "gpu-1")


@pytest.mark.parametrize(
    ("entries", "error"),
    [
        ([{"key": "same"}, {"key": "same"}], "duplicate"),
        ([{"depends_on_keys": ["absent"]}], "unknown"),
        ([{"key": "self", "depends_on_keys": ["self"]}], "cycle"),
        ([{"key": "a", "depends_on_keys": ["b"]}, {"key": "b", "depends_on_keys": ["a"]}], "cycle"),
        ([{"key": "x" * 65}], "64"),
        ([{"key": None}], "identifier"),
        ([{"task_id": "custom"}], "not allowed"),
    ],
)
def test_manifest_rejects_invalid_logical_references(tmp_path, entries, error):
    import json

    from qqtools.plugins.qexp.manifest import parse_submission_manifest

    manifest = tmp_path / "tasks.json"
    manifest.write_text(json.dumps({"tasks": [dict(command=["true"], **entry) for entry in entries]}))
    with pytest.raises(ValueError, match=error):
        parse_submission_manifest(manifest)


def test_generated_task_ids_use_lowercase_crockford_base32():
    import re

    from qqtools.plugins.qexp.runtime.records import new_task_id

    ids = {new_task_id() for _ in range(128)}
    assert len(ids) == 128
    assert all(re.fullmatch(r"[0123456789abcdefghjkmnpqrstvwxyz]{12}", task_id) for task_id in ids)
