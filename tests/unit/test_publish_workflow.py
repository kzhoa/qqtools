from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
PUBLISH_WORKFLOW_PATH = ROOT / ".github" / "workflows" / "publish.yml"

BUILD_STEP_NAME = "Build package"
SMOKE_STEP_NAME = "Smoke test built wheel in isolated venv"
RELEASE_STEP_NAME = "Release"
PYPI_STEP_NAME = "Publish package distributions to PyPI"


def _load_publish_workflow() -> dict[str, Any]:
    loaded = yaml.safe_load(PUBLISH_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _release_steps(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    jobs = workflow["jobs"]
    assert list(jobs) == ["release"]
    steps = jobs["release"]["steps"]
    assert isinstance(steps, list)
    return steps


def _step_index_by_name(steps: list[dict[str, Any]], name: str) -> int:
    matches = [idx for idx, step in enumerate(steps) if step.get("name") == name]
    assert len(matches) == 1, f"Expected exactly one step named {name!r}, found {len(matches)}"
    return matches[0]


def _extract_python_heredocs(script: str) -> list[str]:
    pattern = re.compile(r"<<'PY'\n(.*?)\nPY\b", re.DOTALL)
    return [match.group(1) for match in pattern.finditer(script)]


def test_publish_workflow_preserves_triggers_permissions_and_environment() -> None:
    workflow = _load_publish_workflow()
    triggers = workflow.get("on") or workflow.get(True)
    assert triggers == {"push": {"tags": ["v*.*.*"]}}
    assert workflow["permissions"] == {"contents": "read"}

    release_job = workflow["jobs"]["release"]
    assert release_job["runs-on"] == "ubuntu-latest"
    assert release_job["environment"] == "pub"
    assert release_job["permissions"] == {
        "id-token": "write",
        "contents": "write",
    }


def test_publish_workflow_orders_wheel_smoke_between_build_and_publications() -> None:
    workflow = _load_publish_workflow()
    steps = _release_steps(workflow)

    build_idx = _step_index_by_name(steps, BUILD_STEP_NAME)
    smoke_idx = _step_index_by_name(steps, SMOKE_STEP_NAME)
    release_idx = _step_index_by_name(steps, RELEASE_STEP_NAME)
    pypi_idx = _step_index_by_name(steps, PYPI_STEP_NAME)

    assert build_idx < smoke_idx < release_idx < pypi_idx

    release_step = steps[release_idx]
    assert release_step["uses"] == "softprops/action-gh-release@v3"
    assert release_step["with"]["body_path"] == "RELEASE_BODY.md"
    assert "./dist/**" in release_step["with"]["files"]

    pypi_step = steps[pypi_idx]
    assert pypi_step["uses"] == "pypa/gh-action-pypi-publish@release/v1"


def test_publish_smoke_failure_blocks_both_github_release_and_pypi_upload() -> None:
    """Acceptance #25: failed wheel smoke step must halt the job before any release or PyPI upload."""
    workflow = _load_publish_workflow()
    release_job = workflow["jobs"]["release"]
    steps = _release_steps(workflow)

    assert "continue-on-error" not in release_job

    smoke_idx = _step_index_by_name(steps, SMOKE_STEP_NAME)
    release_idx = _step_index_by_name(steps, RELEASE_STEP_NAME)
    pypi_idx = _step_index_by_name(steps, PYPI_STEP_NAME)

    smoke_step = steps[smoke_idx]
    assert "continue-on-error" not in smoke_step
    assert "if" not in smoke_step
    assert smoke_step.get("shell") == "bash"
    assert "set -euo pipefail" in smoke_step["run"]

    for prior_step in steps[:smoke_idx]:
        uses = str(prior_step.get("uses", ""))
        assert "action-gh-release" not in uses
        assert "gh-action-pypi-publish" not in uses

    for downstream_idx in range(smoke_idx + 1, len(steps)):
        downstream_step = steps[downstream_idx]
        condition = str(downstream_step.get("if", ""))
        for bypass_token in ("always()", "failure()", "cancelled()"):
            assert bypass_token not in condition, (
                f"Downstream step {downstream_step.get('name', downstream_idx)!r} must not bypass "
                f"a failed wheel smoke step via {bypass_token}"
            )

    assert steps[release_idx].get("if") == "github.ref_type == 'tag'"
    assert "if" not in steps[pypi_idx]


def test_publish_smoke_step_enforces_isolated_exact_wheel_verification_without_rebuild() -> None:
    workflow = _load_publish_workflow()
    steps = _release_steps(workflow)

    build_idx = _step_index_by_name(steps, BUILD_STEP_NAME)
    smoke_idx = _step_index_by_name(steps, SMOKE_STEP_NAME)

    assert steps[build_idx]["run"].strip() == "python -m build --sdist --wheel"
    for idx, step in enumerate(steps):
        if idx == build_idx:
            continue
        run_script = str(step.get("run", ""))
        assert "python -m build" not in run_script
        assert "pip wheel" not in run_script

    script = steps[smoke_idx]["run"]

    # Expected version resolved from src/qqtools/version.py before leaving repo root.
    assert "src/qqtools/version.py" in script
    assert script.index("src/qqtools/version.py") < script.index('cd "$smoke_root/work"')

    # Exact single wheel check and absolute wheel path resolution before leaving repo root.
    assert "wheels=(dist/qqtools-*.whl)" in script
    assert "(( ${#wheels[@]} != 1 ))" in script
    assert '[[ ! -f "${wheels[0]}" ]]' in script
    assert 'wheel_path="$(realpath "${wheels[0]}")"' in script
    assert script.index('wheel_path="$(realpath "${wheels[0]}")"') < script.index('cd "$smoke_root/work"')

    # Fresh isolated venv and working directory outside the repository with PYTHONPATH unset.
    assert 'repo_root="$(pwd -P)"' in script
    assert 'smoke_root="$(mktemp -d "${RUNNER_TEMP:-/tmp}/qqtools-wheel-smoke.XXXXXX")"' in script
    assert "trap 'rm -rf \"$smoke_root\"' EXIT" in script
    assert 'python -m venv "$smoke_root/venv"' in script
    assert 'cd "$smoke_root/work"' in script
    assert "unset PYTHONPATH" in script

    # CPU-only torch plus exact wheel path installation (never editable/repo or unpinned name).
    assert (
        '"$smoke_root/venv/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch' in script
    )
    assert '"$smoke_root/venv/bin/python" -m pip install "$wheel_path"' in script
    assert "pip install ." not in script
    assert "pip install -e" not in script

    # Core imports, site-packages / non-repo origin check, version match, and qexp CLI smoke.
    for required_snippet in (
        "import qqtools",
        "import qqtools.o3",
        "import qqtools.plugins.qexp",
        "pathlib.Path(qqtools.__file__).resolve()",
        "installed.is_relative_to(venv_root)",
        "not installed.is_relative_to(repo_root)",
        '"site-packages" in installed.parts',
        "qqtools.__version__ != expected_version",
        '"$smoke_root/venv/bin/qexp" --help >/dev/null',
    ):
        assert required_snippet in script

    heredocs = _extract_python_heredocs(script)
    assert len(heredocs) == 2
    for snippet in heredocs:
        ast.parse(snippet)
