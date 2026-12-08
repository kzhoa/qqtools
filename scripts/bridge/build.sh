#!/usr/bin/env bash
# Build the schema 6 maintenance candidate from the released, immutable source.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
output=$(realpath -m "${1:-dist}")
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
sources=(src pyproject.toml README.md LICENSE)
if [[ ${2:-} == --test ]]; then
    sources+=(tests pytest.ini)
fi
git -C "$repo" archive 28d60b67a7d62dccf671491e07f5936bae616e60 "${sources[@]}" | tar -x -C "$stage"
git -C "$stage" apply "$repo/scripts/bridge/schema6.patch"
qexp=src/qqtools/plugins/qexp
for source in agent/drain_inspection.py project_drain.py offline_records.py offline_inventory.py migration_inspection.py runtime/responsibility_evidence.py runtime/supersession.py runtime/worker_lock_wait.py; do
    cp "$repo/$qexp/$source" "$stage/$qexp/$source"
done
cp "$repo/scripts/bridge/bridge_maintenance.py" "$stage/$qexp/"
if [[ ${2:-} == --test ]]; then
    cp "$repo/scripts/bridge/tests/bridge_abandon.py" "$stage/tests/integration/qexp/test_bridge_abandon.py"
    (cd "$stage" && PYTHONPATH="$stage/src:$stage" "${PYTHON:-python3}" -m pytest -q tests/integration/qexp/test_bridge_abandon.py)
fi
uv build --wheel --out-dir "$output" "$stage"
