"""Wave 3 Card C2: real separate-process historical main (0ab74a18) <-> queue_adapter wire interop."""

from __future__ import annotations

from pathlib import Path

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.layout import shared_paths
from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
from qqtools.plugins.qexp.runtime.project_format import project_id as compute_project_id
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.submission import submit_specs
from tests.integration.qexp.kernel_test_support import materialize_git_src, run_python_in_src

HIST_MAIN_REF = "0ab74a18"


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


def test_historical_main_envelope_queue_adapter_roundtrip_subprocesses(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    hist = materialize_git_src(repo_root, HIST_MAIN_REF, tmp_path / "hist_main")
    hist_src = hist.src_path
    hist_sha = hist.commit_sha
    current_src = repo_root / "src"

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

    # Process A (real historical main 0ab74a18): emit ProjectIORequest envelopes with cursor_namespace.
    emit_script = """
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
    ctrl_out = run_python_in_src(hist_src, emit_script, {"scenarios": scenarios})
    assert str(hist_src) in ctrl_out["qqtools_file"]
    assert ctrl_out["version"] == "1.4.6"

    # Process B (current code): decode historical request via queue_adapter, run _scheduler_observe,
    # round-trip through SelectionResult <-> ProjectIOResult via queue_adapter, plus synthetic L0 outcomes.
    adapter_script = """
import json, os, sys
from pathlib import Path
from types import MappingProxyType
import qqtools
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_observe
from qqtools.plugins.qexp.agent.project_io.protocol.queue_adapter import (
    request_to_selection_context,
    selection_result_to_project_io_result,
    wire_to_selection_result,
)
from qqtools.plugins.qexp.agent.project_io.protocol.records import ProjectIORequest
from qqtools.plugins.qexp.runtime.queue_contracts import (
    NoFreeCapacity,
    RepairRequired,
    RepairScope,
    SelectionResult,
    Unresolved,
)
from qqtools.plugins.qexp.runtime.records import utc_now

inp = json.loads(sys.stdin.read())
results = {}
for name, raw_req in inp["requests"].items():
    req = ProjectIORequest.from_dict(raw_req)
    sel_ctx = request_to_selection_context(req)
    assert sel_ctx.machine_name == "g1"
    assert sel_ctx.lane == "gpu"
    assert sel_ctx.admission_role == "primary"
    assert sel_ctx.free_capacity == 1
    assert sel_ctx.binding_generation == req.registration_generation

    rt_root = Path(inp["scenarios"][name]["runtime_root"])
    raw_ev = _scheduler_observe(req, rt_root)
    sel_res = wire_to_selection_result(raw_ev)
    if name == "candidate_ready":
        # Exercise candidate_ready + compaction_needed coexistence through queue_adapter.
        sel_res = SelectionResult(
            outcome=sel_res.outcome,
            witness=sel_res.witness,
            maintenance_hint=MappingProxyType({"compaction_needed": True}),
        )
    pio_res = selection_result_to_project_io_result(
        req,
        sel_res,
        completed_at=utc_now(),
        source_revisions=raw_ev.get("source_revisions"),
    )
    roundtripped = wire_to_selection_result(pio_res.to_dict())
    assert roundtripped.outcome == sel_res.outcome
    results[name] = pio_res.to_dict()

# Also round-trip remaining 4 L0 outcomes using the historical request envelope.
base_req = ProjectIORequest.from_dict(inp["requests"]["no_candidate"])
extra_cases = {
    "no_free_capacity": SelectionResult(outcome=NoFreeCapacity()),
    "ready_index_inactive": SelectionResult(outcome=RepairRequired(scope=RepairScope.INDEX_REBUILD)),
    "ready_v3_dirty": SelectionResult(outcome=RepairRequired(scope=RepairScope.DIRTY_RECOVERY)),
    "candidate_unresolved": SelectionResult(outcome=Unresolved(reason="candidate_unresolved")),
}
for name, sel_res in extra_cases.items():
    pio_res = selection_result_to_project_io_result(base_req, sel_res, completed_at=utc_now())
    results[name] = pio_res.to_dict()

print(json.dumps({
    "pid": os.getpid(),
    "qqtools_file": qqtools.__file__,
    "results": results,
}))
"""
    worker_out = run_python_in_src(
        current_src,
        adapter_script,
        {"requests": ctrl_out["requests"], "scenarios": scenarios},
    )
    assert str(current_src) in worker_out["qqtools_file"]
    assert worker_out["pid"] != ctrl_out["pid"]

    # Process C (real historical main 0ab74a18): parse all 7 L0 ProjectIOResult envelopes with old parser.
    parse_script = """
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
        "compaction_needed": (res.evidence.get("witness") or {}).get("compaction_needed"),
    }

print(json.dumps({
    "pid": os.getpid(),
    "qqtools_file": qqtools.__file__,
    "parsed": parsed,
}))
"""
    parse_out = run_python_in_src(hist_src, parse_script, {"results": worker_out["results"]})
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
        "compaction_needed": True,
    }
    assert parsed["slice_exhausted"]["reason"] == "slice_exhausted"
    assert parsed["slice_exhausted"]["has_continuation"] is True
    assert parsed["no_candidate"]["reason"] == "no_candidate"
    assert parsed["no_free_capacity"]["reason"] == "no_free_capacity"
    assert parsed["ready_index_inactive"]["reason"] == "ready_index_inactive"
    assert parsed["ready_v3_dirty"]["reason"] == "ready_v3_dirty"
    assert parsed["candidate_unresolved"]["reason"] == "candidate_unresolved"
