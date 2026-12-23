"""Integration test verifying ``stable_shard_index`` is independent of PYTHONHASHSEED."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = str(REPO_ROOT / "src")

_HASHSEEDS = ("0", "1", "42", "999999")
_SHARD_COUNTS = (1, 7, 16, 64, 257)
_KEYS = ("task-alpha", "0123456789ab", "unicode-键", "ready:group.train", "obs:0f")

_PROBE_SCRIPT = """
import json, sys
sys.path.insert(0, sys.argv[1])
from qqtools.plugins.qexp.kernel.ids import stable_shard_index
keys = json.loads(sys.argv[2])
counts = json.loads(sys.argv[3])
out = {key: {str(c): stable_shard_index(key, c) for c in counts} for key in keys}
print(json.dumps({"probe_hash": hash("probe"), "shards": out}, sort_keys=True))
"""


def _run_probe(seed: str) -> dict[str, object]:
    env = {"PYTHONHASHSEED": seed, "PATH": os.environ.get("PATH", "")}
    proc = subprocess.run(
        [sys.executable, "-s", "-c", _PROBE_SCRIPT, SRC_DIR, json.dumps(_KEYS), json.dumps(_SHARD_COUNTS)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return json.loads(proc.stdout)


@pytest.mark.integration
def test_stable_shard_index_identical_across_pythonhashseeds() -> None:
    seed_zero_first = _run_probe("0")
    seed_zero_second = _run_probe("0")
    assert seed_zero_first["probe_hash"] == seed_zero_second["probe_hash"]

    baseline: dict[str, dict[str, int]] | None = None
    probe_hashes: set[int] = set()
    for seed in _HASHSEEDS:
        payload = seed_zero_first if seed == "0" else _run_probe(seed)
        probe_hash = payload["probe_hash"]
        assert type(probe_hash) is int
        probe_hashes.add(probe_hash)
        observed = payload["shards"]
        assert isinstance(observed, dict)
        for key in _KEYS:
            for count in _SHARD_COUNTS:
                idx = observed[key][str(count)]
                assert type(idx) is int
                assert 0 <= idx < count
        if baseline is None:
            baseline = observed
        else:
            assert observed == baseline, f"Shard mismatch for PYTHONHASHSEED={seed}"
    assert len(probe_hashes) > 1, "Expected distinct PYTHONHASHSEED values to change built-in hash('probe')"
