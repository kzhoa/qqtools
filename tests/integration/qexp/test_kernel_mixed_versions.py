"""Foundation Card F0: real separate-process mixed-version wire interop baseline."""

from __future__ import annotations

from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.layout import shared_paths
from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
from qqtools.plugins.qexp.runtime.project_format import project_id as compute_project_id
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.submission import submit_specs
from tests.integration.qexp.kernel_test_support import (
    has_git_commit,
    materialize_git_src,
    run_python_in_src,
    verify_subprocess_version_identity,
)

HIST_MAIN_REF = "0ab74a18"
DEV_BASE_REF = "d39d94c7"


def _setup_project(
    root: Path,
    *,
    name: str,
    machine: str = "g1",
) -> tuple[Path, Path, str, str]:
    project_root = (root / name / "proj").resolve()
    shared_root = project_root / ".qexp"
    runtime_root = (root / name / f"runtime-{machine}").resolve()
    runtime = MachineRuntime(runtime_root)
    initialize_machine(runtime, machine)
    cfg = init_shared_root(shared_root, machine, runtime_root=runtime_root)
    proj_id = compute_project_id(cfg.shared_root)
    initialize_empty_log_inventory(cfg.shared_root, proj_id)
    atomic_replace(
        shared_paths(cfg.shared_root)["machines"] / f"{machine}.json",
        {
            "machine": {
                "machine_name": machine,
                "project_id": proj_id,
                "shared_root": str(cfg.shared_root),
                "agent_runtime": "machine",
                "runtime_root": str(runtime_root),
                "visible_gpu_ids": [0, 1, 2, 3],
            }
        },
    )
    binding = runtime.add_binding(cfg.shared_root, machine)
    return shared_root, runtime_root, proj_id, binding.registration_generation


def test_mixed_version_v146_controller_current_worker_scheduler_observe_interop(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    hist = materialize_git_src(repo_root, HIST_MAIN_REF, tmp_path / "hist_main")
    hist_src = hist.src_path
    hist_sha = hist.commit_sha
    current_src = repo_root / "src"

    # Build 3 real ranked-queue-v1 projects for candidate_ready, slice_exhausted, and no_candidate.
    shared_ready, rt_ready, pid_ready, gen_ready = _setup_project(tmp_path, name="p_ready")
    cfg_ready = init_shared_root(shared_ready, "g1", runtime_root=rt_ready)
    submit_specs(
        cfg_ready,
        [{"command": ["echo", "ready"], "working_directory": str(cfg_ready.project_root), "requested_gpus": 1}],
    )

    shared_slice, rt_slice, pid_slice, gen_slice = _setup_project(tmp_path, name="p_slice")
    cfg_slice = init_shared_root(shared_slice, "g1", runtime_root=rt_slice)
    blocker = submit_specs(
        cfg_slice,
        [{"command": ["echo", "blocker"], "working_directory": str(cfg_slice.project_root), "requested_gpus": 4}],
    )[0]
    submit_specs(
        cfg_slice,
        [
            {
                "command": ["echo", f"dep-{i}"],
                "working_directory": str(cfg_slice.project_root),
                "requested_gpus": 1,
                "depends_on_task_ids": [blocker.task_id],
            }
            for i in range(70)
        ],
    )

    shared_empty, rt_empty, pid_empty, gen_empty = _setup_project(tmp_path, name="p_empty")

    scenarios = {
        "candidate_ready": {
            "shared_root": str(shared_ready),
            "runtime_root": str(rt_ready),
            "project_id": pid_ready,
            "reg_gen": gen_ready,
        },
        "slice_exhausted": {
            "shared_root": str(shared_slice),
            "runtime_root": str(rt_slice),
            "project_id": pid_slice,
            "reg_gen": gen_slice,
        },
        "no_candidate": {
            "shared_root": str(shared_empty),
            "runtime_root": str(rt_empty),
            "project_id": pid_empty,
            "reg_gen": gen_empty,
        },
    }

    # Process A (v1.4.6 controller from 0ab74a18): emits real scheduler_observe requests with cursor_namespace.
    controller_emit_script = """
import json, os, sys, uuid
import qqtools
from qqtools.plugins.qexp.agent.project_io.protocol.records import PROJECT_IO_PROTOCOL_VERSION, ProjectIORequest
from qqtools.plugins.qexp.runtime.records import utc_now

inp = json.loads(sys.stdin.read())
requests = {}
for name, sc in inp["scenarios"].items():
    req = ProjectIORequest(
        protocol_version=PROJECT_IO_PROTOCOL_VERSION,
        runtime_id="a" * 64,
        executor_epoch="b" * 32,
        request_id=uuid.uuid4().hex,
        operation_kind="scheduler_observe",
        project_id=sc["project_id"],
        canonical_shared_root=sc["shared_root"],
        registration_generation=sc["reg_gen"],
        registry_revision=0,
        source_revisions={},
        provisional_offer_id=None,
        prepared_at=utc_now(),
        parameters={
            "machine_name": "g1",
            "lane": "gpu",
            "admission_role": "primary",
            "cursor_namespace": f"scheduler-{sc['project_id']}-primary-gpu",
            "free_capacity": 1,
        },
    )
    requests[name] = req.to_dict()

print(json.dumps({
    "pid": os.getpid(),
    "qqtools_file": qqtools.__file__,
    "version": qqtools.__version__,
    "requests": requests,
}))
"""
    ctrl_out = run_python_in_src(hist_src, controller_emit_script, {"scenarios": scenarios})
    assert str(hist_src) in ctrl_out["qqtools_file"]
    assert ctrl_out["version"] == "1.4.6"

    # Process B (current worker): parses v1.4.6 requests via QQTOOLS-COMPAT-0037, runs _scheduler_observe,
    # emits real ProjectIOResult envelopes, and verifies legacy cursor_v1 observation evidence is rejected.
    worker_exec_script = """
import json, os, sys
from pathlib import Path
import qqtools
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_observe
from qqtools.plugins.qexp.agent.project_io.protocol.records import ProjectIORequest, ProjectIOResult
from qqtools.plugins.qexp.runtime.records import utc_now

inp = json.loads(sys.stdin.read())
results = {}
for name, raw_req in inp["requests"].items():
    req = ProjectIORequest.from_dict(raw_req)
    rt_root = Path(inp["scenarios"][name]["runtime_root"])
    ev = _scheduler_observe(req, rt_root)
    res = ProjectIOResult(
        request=req,
        status="completed",
        reason_code=None,
        completed_at=utc_now(),
        evidence=ev,
    )
    results[name] = res.to_dict()

# Verify QQTOOLS-COMPAT-0037 boundary: legacy cursor_v1 observation evidence must fail closed.
sample_req = ProjectIORequest.from_dict(inp["requests"]["no_candidate"])
legacy_rejected = False
try:
    ProjectIOResult(
        request=sample_req,
        status="completed",
        reason_code=None,
        completed_at=utc_now(),
        evidence={
            "outcome": "none",
            "reason": "no_candidate",
            "source_revisions": {"ready_index": 0},
            "candidate": None,
            "cursor": None,
        },
    )
except ValueError:
    legacy_rejected = True

print(json.dumps({
    "pid": os.getpid(),
    "qqtools_file": qqtools.__file__,
    "results": results,
    "legacy_rejected": legacy_rejected,
}))
"""
    worker_out = run_python_in_src(
        current_src,
        worker_exec_script,
        {"requests": ctrl_out["requests"], "scenarios": scenarios},
    )
    assert str(current_src) in worker_out["qqtools_file"]
    assert worker_out["pid"] != ctrl_out["pid"]
    assert worker_out["legacy_rejected"] is True

    # Process C (v1.4.6 controller from 0ab74a18): parses all 3 ProjectIOResult envelopes from current worker.
    controller_parse_script = """
import json, os, sys
import qqtools
from qqtools.plugins.qexp.agent.project_io.protocol.records import ProjectIOResult

inp = json.loads(sys.stdin.read())
parsed = {}
for name, raw_res in inp["results"].items():
    res = ProjectIOResult.from_dict(raw_res)
    parsed[name] = {
        "scheduling_model": res.evidence["scheduling_model"],
        "outcome": res.evidence["outcome"],
        "reason": res.evidence["reason"],
        "cursor": res.evidence["cursor"],
        "has_candidate": res.evidence["candidate"] is not None,
        "has_continuation": res.evidence["continuation"] is not None,
    }

print(json.dumps({
    "pid": os.getpid(),
    "qqtools_file": qqtools.__file__,
    "parsed": parsed,
}))
"""
    parse_out = run_python_in_src(hist_src, controller_parse_script, {"results": worker_out["results"]})
    assert str(hist_src) in parse_out["qqtools_file"]
    assert parse_out["pid"] != worker_out["pid"]
    assert hist_sha.startswith("0ab74a18")

    parsed = parse_out["parsed"]
    assert parsed["candidate_ready"] == {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "candidate",
        "reason": "candidate_ready",
        "cursor": None,
        "has_candidate": True,
        "has_continuation": False,
    }
    assert parsed["slice_exhausted"] == {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "none",
        "reason": "slice_exhausted",
        "cursor": None,
        "has_candidate": False,
        "has_continuation": True,
    }
    assert parsed["no_candidate"] == {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "none",
        "reason": "no_candidate",
        "cursor": None,
        "has_candidate": False,
        "has_continuation": False,
    }


def test_materialize_git_src_shallow_clone_fallback_and_snapshot_match(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shallow clones without 0ab74a18 fall back to the frozen v1.4.6 snapshot matching git archive."""
    repo_root = Path(__file__).resolve().parents[3]
    git_available = has_git_commit(repo_root, HIST_MAIN_REF)

    if git_available:
        git_src = materialize_git_src(repo_root, HIST_MAIN_REF, tmp_path / "git_full")
    else:
        git_src = None

    monkeypatch.setattr(
        "tests.integration.qexp.kernel_test_support.git_archive.has_git_commit",
        lambda _repo_root, _git_ref: False,
    )
    fallback_src = materialize_git_src(repo_root, HIST_MAIN_REF, tmp_path / "shallow_fallback")
    assert fallback_src.commit_sha.startswith(HIST_MAIN_REF)

    identity = verify_subprocess_version_identity(
        fallback_src.src_path,
        expected_sha=fallback_src.commit_sha,
    )
    assert str(fallback_src.src_path) in identity.qqtools_file

    if git_src is not None:
        frozen_files = sorted(
            p for p in (fallback_src.src_path / "qqtools").rglob("*") if p.is_file() and "__pycache__" not in p.parts
        )
        assert frozen_files, "frozen v1.4.6 snapshot must contain files"
        for frozen_file in frozen_files:
            rel = frozen_file.relative_to(fallback_src.src_path)
            git_file = git_src.src_path / rel
            assert git_file.is_file(), f"Missing {rel} in git archive {HIST_MAIN_REF}"
            assert frozen_file.read_bytes() == git_file.read_bytes(), f"Mismatch in {rel}"
