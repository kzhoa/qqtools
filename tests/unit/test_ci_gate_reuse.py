from __future__ import annotations

from datetime import datetime, timezone

import pytest

from scripts.ci import reuse_gate

NOW = datetime(2026, 9, 18, tzinfo=timezone.utc)
ENV = {"GITHUB_SHA": "candidate", "GITHUB_RUN_ID": "20"}


def run_fixture(**updates):
    return {
        "id": 10,
        "head_sha": "candidate",
        "head_branch": "dev",
        "event": "push",
        "path": ".github/workflows/preflight.yml",
        "actor": {"login": "kzhoa"},
        "triggering_actor": {"login": "kzhoa"},
        "created_at": "2026-09-17T23:00:00Z",
        "run_attempt": 1,
        "html_url": "https://github.com/kzhoa/qqtools/actions/runs/10",
        "status": "completed",
        "conclusion": "success",
        **updates,
    }


@pytest.mark.parametrize(
    "updates",
    [
        {"id": 20},
        {"head_sha": "other"},
        {"head_branch": "main"},
        {"event": "pull_request"},
        {"path": ".github/workflows/publish.yml"},
        {"path": ".github/workflows/dev-preflight.yml"},
        {"actor": {"login": "other"}},
        {"triggering_actor": {"login": "other"}},
        {"triggering_actor": {}},
        {"created_at": "2026-09-16T00:00:00Z"},
        {"created_at": "2026-09-19T00:00:00Z"},
    ],
)
def test_ineligible_evidence(updates):
    assert not reuse_gate.eligible_run(run_fixture(**updates), ENV, NOW)


def test_dev_push_is_eligible():
    assert reuse_gate.eligible_run(run_fixture(), ENV, NOW)


@pytest.mark.parametrize("conclusion", ["failure", "skipped", "cancelled", "timed_out"])
def test_unsuccessful_jobs_are_not_evidence(conclusion):
    assert reuse_gate.gate_state([{"name": "a", "status": "completed", "conclusion": conclusion}], ("a",)) == "failed"


def test_all_required_jobs_must_finish():
    success = {"name": "a", "status": "completed", "conclusion": "success"}
    assert reuse_gate.gate_state([success], ("a",)) == "passed"
    assert reuse_gate.gate_state([success], ("a", "b")) == "pending"
    assert reuse_gate.gate_state([success, success], ("a", "b")) == "pending"
    assert reuse_gate.gate_state([{**success, "status": "in_progress", "conclusion": None}], ("a",)) == "pending"


def test_attested_promotion_is_not_reusable_preflight_evidence():
    jobs = [
        {"name": reuse_gate.PROMOTION_PROVENANCE_JOB, "status": "completed", "conclusion": "success"},
        {"name": reuse_gate.GATES["feature-preflight"][0], "status": "completed", "conclusion": "skipped"},
    ]
    assert reuse_gate.is_attested_promotion_without_preflight(jobs, reuse_gate.GATES["feature-preflight"])
    assert not reuse_gate.is_attested_promotion_without_preflight(jobs[:1], reuse_gate.GATES["feature-preflight"])


def setup_api(monkeypatch, runs, states):
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(reuse_gate, "eligible_run", lambda run, *args: True)
    replies = iter(states)

    def get_json(path):
        if path.startswith("actions/runs?"):
            return {"workflow_runs": runs}
        return next(replies)

    monkeypatch.setattr(reuse_gate, "get_json", get_json)
    monkeypatch.setattr(reuse_gate.time, "sleep", lambda _: None)


def test_waits_for_running_gate(monkeypatch):
    run = run_fixture(status="in_progress", conclusion=None)
    name = reuse_gate.GATES["feature-preflight"][0]
    setup_api(
        monkeypatch,
        [run],
        [run, {"jobs": []}, run_fixture(), {"jobs": [{"name": name, "status": "completed", "conclusion": "success"}]}],
    )
    assert reuse_gate.find_evidence("feature-preflight").endswith("/10/attempts/1")


def test_waits_when_gate_job_passed_until_workflow_run_completes_successfully(monkeypatch):
    in_progress = run_fixture(status="in_progress", conclusion=None)
    completed = run_fixture(status="completed", conclusion="success")
    passed_job = {
        "name": reuse_gate.GATES["release-preflight"][0],
        "status": "completed",
        "conclusion": "success",
    }
    slept: list[int] = []
    setup_api(
        monkeypatch,
        [in_progress],
        [
            in_progress,
            {"jobs": [passed_job]},
            completed,
            {"jobs": [passed_job]},
        ],
    )
    monkeypatch.setattr(reuse_gate.time, "sleep", lambda seconds: slept.append(seconds))
    assert (
        reuse_gate.find_evidence("release-preflight") == "https://github.com/kzhoa/qqtools/actions/runs/10/attempts/1"
    )
    assert slept == [20]


@pytest.mark.parametrize("workflow_conclusion", ["failure", "cancelled", "timed_out", None])
def test_fails_closed_when_gate_job_passed_but_workflow_run_did_not_succeed(monkeypatch, workflow_conclusion):
    failed_run = run_fixture(status="completed", conclusion=workflow_conclusion)
    passed_job = {
        "name": reuse_gate.GATES["release-preflight"][0],
        "status": "completed",
        "conclusion": "success",
    }
    setup_api(monkeypatch, [failed_run], [failed_run, {"jobs": [passed_job]}])
    with pytest.raises(RuntimeError, match="Evidence workflow did not succeed"):
        reuse_gate.find_evidence("release-preflight")


def test_paginates_jobs_api_across_pages(monkeypatch):
    run = run_fixture()
    page1_jobs = [{"name": f"other-job-{idx}", "status": "completed", "conclusion": "success"} for idx in range(100)]
    page2_jobs = [
        {
            "name": reuse_gate.GATES["release-preflight"][0],
            "status": "completed",
            "conclusion": "success",
        }
    ]
    requested_paths: list[str] = []
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(reuse_gate, "eligible_run", lambda *_args: True)

    def get_json(path: str):
        requested_paths.append(path)
        if path.startswith("actions/runs?"):
            return {"workflow_runs": [run]}
        if path == "actions/runs/10":
            return run
        if path == "actions/runs/10/attempts/1/jobs?per_page=100&page=1":
            return {"total_count": 101, "jobs": page1_jobs}
        if path == "actions/runs/10/attempts/1/jobs?per_page=100&page=2":
            return {"total_count": 101, "jobs": page2_jobs}
        raise AssertionError(f"unexpected API path: {path}")

    monkeypatch.setattr(reuse_gate, "get_json", get_json)
    assert (
        reuse_gate.find_evidence("release-preflight") == "https://github.com/kzhoa/qqtools/actions/runs/10/attempts/1"
    )
    assert "actions/runs/10/attempts/1/jobs?per_page=100&page=2" in requested_paths


def test_incomplete_jobs_pagination_fails_closed(monkeypatch):
    run = run_fixture()
    setup_api(
        monkeypatch,
        [run],
        [
            run,
            {
                "total_count": 150,
                "jobs": [
                    {
                        "name": reuse_gate.GATES["release-preflight"][0],
                        "status": "completed",
                        "conclusion": "success",
                    }
                ],
            },
        ],
    )
    with pytest.raises(RuntimeError, match="Incomplete jobs pagination"):
        reuse_gate.find_evidence("release-preflight")


@pytest.mark.parametrize("bad_total_count", [True, False, -1, "10", 1.5, {}])
def test_get_attempt_jobs_rejects_malformed_total_count(monkeypatch, bad_total_count):
    monkeypatch.setattr(
        reuse_gate,
        "get_json",
        lambda _path: {"total_count": bad_total_count, "jobs": []},
    )
    with pytest.raises(RuntimeError, match="Malformed total_count"):
        reuse_gate.get_attempt_jobs(10, 1)


def test_partially_rerun_attempt_reuses_latest_successful_release_preflight(monkeypatch):
    rerun_in_progress = run_fixture(run_attempt=2, status="in_progress", conclusion=None)
    rerun_completed = run_fixture(run_attempt=2, status="completed", conclusion="success")
    partial_rerun_jobs = [
        {"name": "qexp ordinary shard 0", "run_attempt": 1, "status": "completed", "conclusion": "success"},
        {"name": "qexp lifecycle shard 1", "run_attempt": 2, "status": "completed", "conclusion": "success"},
        {
            "name": reuse_gate.GATES["release-preflight"][0],
            "run_attempt": 2,
            "status": "completed",
            "conclusion": "success",
        },
    ]
    setup_api(
        monkeypatch,
        [rerun_in_progress],
        [
            rerun_in_progress,
            {"jobs": partial_rerun_jobs},
            rerun_completed,
            {"jobs": partial_rerun_jobs},
        ],
    )
    assert (
        reuse_gate.find_evidence("release-preflight") == "https://github.com/kzhoa/qqtools/actions/runs/10/attempts/2"
    )


@pytest.mark.parametrize("run", [run_fixture(run_attempt=2), run_fixture(conclusion="cancelled")])
def test_reruns_and_cancelled_sources_fail(monkeypatch, run):
    setup_api(monkeypatch, [run_fixture()], [run, {"jobs": []}])
    with pytest.raises(RuntimeError):
        reuse_gate.find_evidence("feature-preflight")


def test_no_candidate_requires_fresh_gate(monkeypatch):
    setup_api(monkeypatch, [], [])
    assert reuse_gate.find_evidence("feature-preflight") is None


def test_attested_dev_push_selects_fresh_feature_preflight(monkeypatch):
    run = run_fixture()
    jobs = [
        {"name": reuse_gate.PROMOTION_PROVENANCE_JOB, "status": "completed", "conclusion": "success"},
        {"name": reuse_gate.GATES["feature-preflight"][0], "status": "completed", "conclusion": "skipped"},
    ]
    setup_api(monkeypatch, [run], [run, {"jobs": jobs}])
    assert reuse_gate.find_evidence("feature-preflight") is None


def test_attested_feature_promotion_selects_fresh_release_preflight(monkeypatch):
    run = run_fixture()
    jobs = [
        {"name": reuse_gate.PROMOTION_PROVENANCE_JOB, "status": "completed", "conclusion": "success"},
        {"name": reuse_gate.GATES["release-preflight"][0], "status": "completed", "conclusion": "skipped"},
    ]
    setup_api(monkeypatch, [run], [run, {"jobs": jobs}])
    assert reuse_gate.find_evidence("release-preflight") is None


@pytest.mark.parametrize("include_skipped_release", [False, True])
def test_successful_feature_job_selects_fresh_release_preflight(monkeypatch, include_skipped_release):
    run = run_fixture()
    jobs = [
        {
            "name": reuse_gate.GATES["feature-preflight"][0],
            "status": "completed",
            "conclusion": "success",
        }
    ]
    if include_skipped_release:
        jobs.append(
            {
                "name": reuse_gate.GATES["release-preflight"][0],
                "status": "completed",
                "conclusion": "skipped",
            }
        )
    setup_api(monkeypatch, [run], [run, {"jobs": jobs}])
    assert reuse_gate.find_evidence("release-preflight") is None


def test_gates_match_preflight_workflow_terminal_job_names():
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[2]
    jobs = yaml.safe_load((root / ".github/workflows/preflight.yml").read_text(encoding="utf-8"))["jobs"]
    assert reuse_gate.GATES["feature-preflight"] == ("Feature preflight (Python 3.13)",)
    assert reuse_gate.GATES["release-preflight"] == ("Release preflight (Python 3.13)",)
    assert jobs["feature-preflight"]["name"] == reuse_gate.GATES["feature-preflight"][0]
    assert jobs["release-preflight"]["name"] == reuse_gate.GATES["release-preflight"][0]


def test_six_shard_feature_preflight_never_masquerades_as_release_evidence(monkeypatch):
    """Acceptance Matrix #14: A 6-shard feature run with green qexp-aggregate never emits release evidence."""
    run = run_fixture()
    jobs = [
        {"name": "CPU-only preflight (Python 3.13)", "status": "completed", "conclusion": "success"},
        {"name": "qexp ordinary shard 0", "status": "completed", "conclusion": "success"},
        {"name": "qexp ordinary shard 1", "status": "completed", "conclusion": "success"},
        {"name": "qexp ordinary shard 2", "status": "completed", "conclusion": "success"},
        {"name": "qexp ordinary shard 3", "status": "completed", "conclusion": "success"},
        {"name": "qexp lifecycle shard 0", "status": "completed", "conclusion": "success"},
        {"name": "qexp lifecycle shard 1", "status": "completed", "conclusion": "success"},
        {"name": "Aggregate qexp shard evidence", "status": "completed", "conclusion": "success"},
        {"name": "Feature preflight (Python 3.13)", "status": "completed", "conclusion": "success"},
        {"name": "Release preflight (Python 3.13)", "status": "completed", "conclusion": "skipped"},
    ]
    setup_api(monkeypatch, [run], [run, {"jobs": jobs}])
    assert reuse_gate.find_evidence("release-preflight") is None

    setup_api(monkeypatch, [run], [run, {"jobs": jobs}])
    assert (
        reuse_gate.find_evidence("feature-preflight") == "https://github.com/kzhoa/qqtools/actions/runs/10/attempts/1"
    )


def test_cpu_only_source_job_alone_does_not_satisfy_feature_preflight_when_terminal_job_failed(monkeypatch):
    run = run_fixture()
    jobs = [
        {"name": "CPU-only preflight (Python 3.13)", "status": "completed", "conclusion": "success"},
        {"name": "Aggregate qexp shard evidence", "status": "completed", "conclusion": "failure"},
        {"name": "Feature preflight (Python 3.13)", "status": "completed", "conclusion": "failure"},
    ]
    setup_api(monkeypatch, [run], [run, {"jobs": jobs}])
    with pytest.raises(RuntimeError, match="unsuccessful"):
        reuse_gate.find_evidence("feature-preflight")


@pytest.mark.parametrize("conclusion", ["failure", "skipped", "cancelled"])
def test_unexplained_unsuccessful_release_job_fails_closed(monkeypatch, conclusion):
    run = run_fixture()
    jobs = [
        {
            "name": reuse_gate.GATES["release-preflight"][0],
            "status": "completed",
            "conclusion": conclusion,
        }
    ]
    setup_api(monkeypatch, [run], [run, {"jobs": jobs}])
    with pytest.raises(RuntimeError, match="unsuccessful"):
        reuse_gate.find_evidence("release-preflight")


def test_latest_failure_does_not_fall_back_to_older_success(monkeypatch):
    latest = run_fixture(id=11, conclusion="failure")
    setup_api(monkeypatch, [run_fixture(), latest], [latest, {"jobs": []}])
    with pytest.raises(RuntimeError):
        reuse_gate.find_evidence("feature-preflight")


def test_api_unavailable_selects_full_execution(monkeypatch, tmp_path):
    import urllib.error

    output = tmp_path / "output"
    summary = tmp_path / "summary"
    monkeypatch.setenv("ALLOW_REUSE", "true")
    monkeypatch.setenv("GATE", "release-preflight")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    def unavailable(_):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(reuse_gate, "find_evidence", unavailable)
    reuse_gate.main()
    assert output.read_text() == "reused=false\n"
    assert "fresh execution required" in summary.read_text()


def test_wait_timeout_fails_instead_of_starting_duplicate_gate(monkeypatch):
    run = run_fixture(status="in_progress", conclusion=None)
    setup_api(monkeypatch, [run], [run, {"jobs": []}])
    clock = iter([0, 1201])
    monkeypatch.setattr(reuse_gate.time, "monotonic", lambda: next(clock))
    with pytest.raises(RuntimeError, match="Timed out"):
        reuse_gate.find_evidence("feature-preflight")
