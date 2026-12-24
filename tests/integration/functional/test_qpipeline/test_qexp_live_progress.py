"""Cross-plugin qPipeline progress integration through a real Format-7 qexp attempt."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.progress_mailbox import LiveAttemptRef, ProgressMailboxReader
from qqtools.plugins.qexp.agent.telemetry import FaultStore
from qqtools.plugins.qexp.app.progress.projector import publish_v3_snapshot
from qqtools.plugins.qexp.app.progress.reader import observe_task_progress, progress_snapshot_path
from qqtools.plugins.qexp.app.queries import inspect_task
from qqtools.plugins.qexp.app.queries.facade import QueryFacade
from qqtools.plugins.qexp.entry.runner import ProjectRunnerLaunchGatePort, build_guardian_argv
from qqtools.plugins.qexp.execution.evidence import attempt_evidence_dir, progress_mailbox_path, read_exit
from qqtools.plugins.qexp.execution.process_probe import current_process_identity_parts
from qqtools.plugins.qexp.execution.runner import run_attempt
from qqtools.plugins.qexp.execution.runner_port import RunnerClaimantSeed
from qqtools.plugins.qexp.isolation.contracts import PublishProgressRequestPayload
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AuthorityMode,
    ClockObservation,
    ClockProviderKind,
    Digest,
    Epoch,
    ExpectedRevision,
    Incarnation,
    Lane,
    LaunchId,
    MachineName,
    PlacementMode,
    PrincipalKind,
    ProjectId,
    RuntimeId,
    TaskEnvSpec,
    TaskPlacement,
    TxId,
    VerifiedActor,
)
from qqtools.plugins.qexp.machine import MachinePaths
from qqtools.plugins.qexp.project.config import ProgressPolicy
from qqtools.plugins.qexp.project.execution_claim import AuthorizeLaunchRequest, CommitClaimRequest
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.storage.codec import StrictJsonCodec, thaw_json_value
from qqtools.plugins.qexp.storage.store import DurableStore

pytestmark = pytest.mark.integration

_PROJECT_ID = ProjectId("proj-qpipeline-progress")
_RUNTIME_ID = RuntimeId("e" * 64)
_MACHINE = MachineName("cpu-host")
_BINDING_GEN = Incarnation("bind-gen-qp-0001")
_CODEC = StrictJsonCodec(max_depth=16)


def _clock_obs(suffix: str = "default") -> ClockObservation:
    _host_id, boot_id, _pid_ns, _pid, _ticks = current_process_identity_parts()
    return ClockObservation(
        observation_id=f"obs-qpipeline-progress-{suffix}",
        provider=ClockProviderKind.CHRONY,
        observed_at=datetime.now(timezone.utc),
        monotonic_observed_at=time.monotonic(),
        boot_id=boot_id,
        lower_error_seconds=-0.002,
        upper_error_seconds=0.002,
        max_drift_rate=1e-6,
        provider_margin_seconds=0.001,
    )


def _cli_actor() -> VerifiedActor:
    return VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE)


def _agent_actor() -> VerifiedActor:
    return VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(1),
        registration_generation=_BINDING_GEN,
    )


@pytest.fixture(autouse=True)
def _qexp_integration_prerequisites(qexp_resource_scope, monkeypatch):
    """Retain qexp's process and filesystem isolation outside its test subtree."""
    environment = qexp_resource_scope.child_environment()
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.delenv("TMUX_PANE", raising=False)
    for name in (
        "TMPDIR",
        "TMP",
        "TEMP",
        "HOME",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "QEXP_MACHINE_RUNTIME_ROOT",
    ):
        monkeypatch.setenv(name, environment[name])


def _run_fixture_attempt(
    store: ProjectStore,
    shared_root: Path,
    runtime_root: Path,
    workdir: Path,
    fixture: Path,
    *,
    source_root: str,
    live_progress: bool,
    suffix: str,
):
    cli_actor = _cli_actor()
    agent_actor = _agent_actor()
    policy = ProgressPolicy(
        enabled=True,
        sample_interval_seconds=1.0,
        live_progress_mode="auto",
    )
    store.save_progress_policy(policy, actor=cli_actor)

    prepared = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=(sys.executable, str(fixture)),
                    working_directory=str(workdir),
                    lane=Lane.CPU,
                    requested_cpus=1,
                    env=TaskEnvSpec(
                        inherit_mode="local",
                        explicit_env={"PYTHONPATH": source_root + os.pathsep + os.environ.get("PYTHONPATH", "")},
                    ),
                    placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE,)),
                    live_progress=live_progress,
                ),
            ),
            idempotency_key=f"qp-live-progress-{suffix}",
        ),
        actor=cli_actor,
    )
    submitted = store.continue_submission(
        prepared.operation_id, ExpectedRevision(prepared.prepared_rev), actor=cli_actor
    )
    task_id = submitted.task_ids[0]
    acq_id = AcquisitionId(f"acq-qp-{suffix}")
    launch_id = LaunchId(f"lnch-qp-{suffix}-0001")
    obs = _clock_obs(suffix)

    claim = store.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=TxId(f"tx-claim-qp-{suffix}"),
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            assigned_gpus=(),
            assigned_cpus=1,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs,
        ),
        actor=agent_actor,
    )
    assert claim.status == "committed" and claim.active_claim is not None
    attempt_id = claim.active_claim.attempt_id
    attempt_number = claim.active_claim.attempt_number
    fencing_token = claim.active_claim.fencing_token

    auth = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=task_id,
            tx_id=TxId(f"tx-auth-qp-{suffix}"),
            attempt_id=attempt_id,
            fencing_token=fencing_token,
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            launch_id=launch_id,
            caller_clock=obs,
        ),
        actor=agent_actor,
    )
    assert auth.status == "authorized"

    ev_dir = attempt_evidence_dir(runtime_root, _PROJECT_ID, attempt_id)
    ev_dir.mkdir(parents=True, exist_ok=True)
    log_path = store.layout.attempt_log_file(task_id, attempt_id)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    seed = RunnerClaimantSeed(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=acq_id,
        task_id=task_id,
        attempt_id=attempt_id,
        attempt_number=attempt_number,
        fencing_token=fencing_token,
        launch_id=launch_id,
    )
    gate_port = ProjectRunnerLaunchGatePort(
        shared_root=shared_root,
        runtime_root=runtime_root,
        machine_name=_MACHINE,
        store=store,
    )
    outcome = run_attempt(
        machine_root=runtime_root,
        seed=seed,
        gate_port=gate_port,
        guardian_command_builder=build_guardian_argv,
    )
    assert outcome.exit_code == 0, f"runner outcome failed: {outcome}"
    exit_rec = read_exit(runtime_root, _PROJECT_ID, attempt_id)
    assert exit_rec is not None and exit_rec.observed_exit_code == 0
    return task_id, attempt_id, fencing_token, progress_mailbox_path(runtime_root, _PROJECT_ID, attempt_id)


@pytest.mark.slow
def test_unchanged_qpipeline_command_reaches_task_show_progress(monkeypatch):
    if not sys.platform.startswith("linux"):
        pytest.fail("qexp process guardian requires Linux")

    source_root = str(Path(__file__).resolve().parents[4] / "src")
    monkeypatch.setenv("PYTHONPATH", source_root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    fixture = Path(__file__).resolve().parents[3] / "fixtures" / "qexp_progress_qpipeline.py"

    with tempfile.TemporaryDirectory(prefix="qexp-qpipeline-live-", dir="/tmp") as raw_dir:
        base = Path(raw_dir)
        shared_root = base / "proj" / ".qexp"
        runtime_root = base / "rt"
        workdir = base / "work"
        shared_root.mkdir(parents=True, exist_ok=True)
        runtime_root.mkdir(parents=True, exist_ok=True)
        workdir.mkdir(parents=True, exist_ok=True)

        durable = DurableStore(codec=_CODEC)
        store = ProjectStore(shared_root, storage=durable, require_class_a_for_multiwriter=False)
        store.initialize_project(actor=_cli_actor(), project_id=_PROJECT_ID)
        host_id, _boot_id, _pid_ns, _pid, _ticks = current_process_identity_parts()
        store.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RUNTIME_ID,
                shared_root=shared_root,
                host_id=host_id,
                registration_generation=_BINDING_GEN,
            ),
            actor=_cli_actor(),
        )
        paths = MachinePaths.resolve(runtime_root, allow_volatile_for_test=False)
        paths.ensure_layout()

        # 1. Default submission (live_progress=False): zero Push writes, Pull parses log cleanly.
        default_tid, default_aid, _default_ft, default_mb = _run_fixture_attempt(
            store,
            shared_root,
            runtime_root,
            workdir,
            fixture,
            source_root=source_root,
            live_progress=False,
            suffix="default",
        )
        assert not default_mb.exists()
        assert not progress_snapshot_path(store.layout, default_tid, default_aid).exists()
        default_task = store.reader.read_task(default_tid, ensure_durable=True)
        assert default_task is not None
        pulled = observe_task_progress(store.layout, default_task, enable_pull=True)
        assert pulled["status"] == "available"
        assert pulled["source"] == "log"
        assert pulled["progress"]["activity"]["stage"] == "validation"

        # 2. Opted-in submission (live_progress=True): emits Push v3 progress cleanly and surfaces in task show.
        tid, aid, ft, mailbox = _run_fixture_attempt(
            store,
            shared_root,
            runtime_root,
            workdir,
            fixture,
            source_root=source_root,
            live_progress=True,
            suffix="optin",
        )
        assert mailbox.is_file()
        reader = ProgressMailboxReader(paths, startup_sequence=1, fault_store=FaultStore())
        samples = reader.poll_batch((LiveAttemptRef(_PROJECT_ID, tid, aid, ft, mailbox),))
        assert len(samples) == 1
        sample = samples[0]
        thawed = thaw_json_value(sample.payload)
        raw_json = _CODEC.encode_canonical_bytes(thawed).decode("utf-8")
        digest = Digest(_CODEC.digest(thawed))
        pub = publish_v3_snapshot(
            store,
            PublishProgressRequestPayload(
                task_id=tid,
                attempt_id=aid,
                fencing_token=ft,
                producer_context_id="qpipeline-test:1",
                progress_seq=sample.progress_seq,
                payload_json=raw_json,
                payload_digest=digest,
            ),
            actor=_agent_actor(),
            registration_generation=_BINDING_GEN,
        )
        assert pub.superseded is False
        assert pub.accepted_progress_seq == sample.progress_seq

        facade = QueryFacade(runtime_root=runtime_root, shared_root=shared_root)
        view = inspect_task(facade, tid)
        assert view.progress is not None
        assert view.progress.status == "available"
        assert view.progress.source == "push"
        assert view.progress.protocol_version == 3
        activity = view.progress.activity
        assert activity is not None
        assert activity["stage"] == "train"
        assert "Epoch 1" in (activity.get("message") or "")
