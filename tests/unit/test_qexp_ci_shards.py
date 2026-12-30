from __future__ import annotations

import hashlib
import io
import json
import stat
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest
import yaml

from scripts import qexp_integration_gate
from scripts.ci import qexp_shards, run_preflight

ROOT = Path(__file__).resolve().parents[2]


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _populate_shard_tree(
    base_dir: Path,
    *,
    sha: str = "source",
    repository: str = "kzhoa/qqtools",
    run_id: str = "9001",
    attempts: dict[str, int] | None = None,
    candidate_tree: str = "tree-abc123",
    validation_profile: str = "release",
    base_epoch: float = 1000.0,
) -> Path:
    attempt_map = attempts or {}
    for phase, count in qexp_shards.PHASE_COUNTS.items():
        path = qexp_shards.LIFECYCLE_PATH if phase == "lifecycle" else "tests/integration/qexp/test_example.py"
        full = [f"{path}::test_case_{index}" for index in range(8)]
        for index in range(count):
            shard_key = f"{phase}-{index}"
            attempt = attempt_map.get(shard_key, 1)
            directory = base_dir / shard_key
            directory.mkdir(parents=True, exist_ok=True)
            workers = ("gw0", "gw1") if phase == "ordinary" else ("main",)
            for worker in workers:
                (directory / f"full-collection-{worker}.txt").write_text("\n".join(full) + "\n", encoding="utf-8")
            selected = full[index::count]
            (directory / f"{phase}-collection.txt").write_text("\n".join(selected) + "\n", encoding="utf-8")
            (directory / f"{phase}-junit.xml").write_text("<testsuite><testcase/></testsuite>", encoding="utf-8")
            started = base_epoch + (attempt - 1) * 900 + index
            _write_json(
                directory / "shard.json",
                {
                    "phase": phase,
                    "index": index,
                    "count": count,
                    "git_sha": sha,
                    "source_sha": sha,
                    "repository": repository,
                    "run_id": run_id,
                    "run_attempt": attempt,
                    "candidate_tree": candidate_tree,
                    "validation_profile": validation_profile,
                    "started_epoch": started,
                    "finished_epoch": started + 100,
                    "cpu_count": 4,
                    "result": {"status": "passed", "exit_code": 0, "duration_seconds": 100},
                },
            )
            _write_json(
                directory / f"{phase}-timing.json",
                {
                    "exit_code": 0,
                    "has_skipped": False,
                    "reports": [
                        {"nodeid": nodeid, "when": when, "outcome": "passed"}
                        for nodeid in selected
                        for when in ("setup", "call", "teardown")
                    ],
                },
            )
    return base_dir


def _pack_shard_zip(shard_dir: Path, shard_key: str, *, prefixed: bool = True) -> tuple[bytes, str]:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in sorted(shard_dir.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(shard_dir).as_posix()
                arcname = f"{shard_key}/{rel}" if prefixed else rel
                archive.write(file_path, arcname)
    raw = buffer.getvalue()
    return raw, f"sha256:{hashlib.sha256(raw).hexdigest()}"


@pytest.fixture
def reports(tmp_path: Path) -> Path:
    return _populate_shard_tree(tmp_path / "reports")


def test_full_partition_passes_with_parallel_wall_time(reports: Path) -> None:
    summary = qexp_shards.aggregate(reports, "source")
    assert summary["status"] == "passed"
    assert summary["case_counts"] == {"ordinary": 8, "lifecycle": 8}
    assert summary["duration_seconds"] == 103
    assert summary["attempts_used"] == [1]
    assert summary["mixed_attempts"] is False
    assert summary["wall_time_warning"] is False
    assert summary["warnings"] == []


@pytest.mark.parametrize("damage", ["missing", "duplicate", "skipped", "failed", "extra", "has_skipped_flag"])
def test_aggregate_rejects_incomplete_execution(reports: Path, damage: str) -> None:
    path = reports / "ordinary-0/ordinary-timing.json"
    timing = json.loads(path.read_text(encoding="utf-8"))
    if damage == "missing":
        timing["reports"].pop()
    elif damage == "duplicate":
        timing["reports"].append(timing["reports"][0])
    elif damage in {"skipped", "failed"}:
        timing["reports"][0]["outcome"] = damage
    elif damage == "has_skipped_flag":
        timing["has_skipped"] = True
    else:
        timing["reports"].append({"nodeid": "uncollected", "when": "call", "outcome": "passed"})
    _write_json(path, timing)
    with pytest.raises(ValueError, match="test reports"):
        qexp_shards.aggregate(reports, "source")


@pytest.mark.parametrize(
    "damage",
    [
        "missing-shard",
        "wrong-git-sha",
        "wrong-source-sha",
        "wrong-index",
        "bool-index",
        "collector",
        "partition",
        "full-collection",
        "nan",
        "inf",
        "negative-start",
        "zero-start",
        "finish-before-start",
        "negative-duration",
        "bool-clock",
        "clock-drift",
    ],
)
def test_aggregate_rejects_invalid_evidence_and_clocks(reports: Path, damage: str) -> None:
    directory = reports / "ordinary-0"
    path = directory / "shard.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if damage == "missing-shard":
        path.unlink()
    elif damage == "wrong-git-sha":
        payload["git_sha"] = "other"
    elif damage == "wrong-source-sha":
        payload["source_sha"] = "other"
    elif damage == "wrong-index":
        payload["index"] = 1
    elif damage == "bool-index":
        payload["index"] = False
    elif damage == "collector":
        (directory / "full-collection-gw1.txt").unlink()
    elif damage == "partition":
        (directory / "ordinary-collection.txt").write_text(
            "tests/integration/qexp/test_example.py::test_case_1\n", encoding="utf-8"
        )
    elif damage == "full-collection":
        for manifest in directory.glob("full-collection-*"):
            manifest.write_text(
                manifest.read_text(encoding="utf-8") + "tests/integration/qexp/test_example.py::test_case_z\n",
                encoding="utf-8",
            )
    elif damage == "nan":
        payload["finished_epoch"] = float("nan")
    elif damage == "inf":
        payload["finished_epoch"] = float("inf")
    elif damage == "negative-start":
        payload["started_epoch"] = -10.0
        payload["finished_epoch"] = 90.0
    elif damage == "zero-start":
        payload["started_epoch"] = 0.0
        payload["finished_epoch"] = 100.0
    elif damage == "finish-before-start":
        payload["started_epoch"] = 1200.0
        payload["finished_epoch"] = 1100.0
    elif damage == "negative-duration":
        payload["finished_epoch"] = payload["started_epoch"] - 1.0
        payload["result"]["duration_seconds"] = -1.0
    elif damage == "bool-clock":
        payload["started_epoch"] = True
    elif damage == "clock-drift":
        payload["finished_epoch"] = 1001.0
    if damage != "missing-shard":
        _write_json(path, payload)
    with pytest.raises(ValueError):
        qexp_shards.aggregate(reports, "source")


def test_aggregate_wall_span_over_600s_passes_with_warning_and_step_summary(
    reports: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary_file = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    shard_path = reports / "lifecycle-1/shard.json"
    payload = json.loads(shard_path.read_text(encoding="utf-8"))
    payload["started_epoch"] = 1800.0
    payload["finished_epoch"] = 1900.0
    _write_json(shard_path, payload)

    summary = qexp_shards.aggregate(reports, "source")
    assert summary["status"] == "passed"
    assert summary["duration_seconds"] == 900.0
    assert summary["wall_time_warning"] is True
    assert summary["mixed_attempts"] is False
    assert any("exceeds 600s" in warning for warning in summary["warnings"])

    rendered = summary_file.read_text(encoding="utf-8")
    assert "> [!WARNING]" in rendered
    assert "exceeds 600s" in rendered
    assert "| `lifecycle-1` | 1 | 100.00 |" in rendered


@pytest.mark.parametrize(
    "tamper_field,tamper_value,cli_kwargs",
    [
        ("repository", "other/repo", {}),
        ("run_id", "9999", {}),
        ("candidate_tree", "tree-other", {}),
        ("validation_profile", "feature", {}),
        ("run_attempt", True, {}),
        ("run_attempt", 0, {}),
        ("run_attempt", "1", {}),
        ("repository", "kzhoa/qqtools", {"repository": "expected/other"}),
        ("run_id", "9001", {"run_id": "1234"}),
        ("candidate_tree", "tree-abc123", {"candidate_tree": "tree-expected"}),
        ("validation_profile", "release", {"validation_profile": "feature"}),
    ],
)
def test_aggregate_rejects_mismatched_or_malformed_shard_provenance(
    reports: Path,
    tamper_field: str,
    tamper_value: object,
    cli_kwargs: dict[str, object],
) -> None:
    shard_path = reports / "ordinary-2/shard.json"
    payload = json.loads(shard_path.read_text(encoding="utf-8"))
    payload[tamper_field] = tamper_value
    _write_json(shard_path, payload)

    with pytest.raises(ValueError):
        qexp_shards.aggregate(reports, "source", **cli_kwargs)


def test_aggregate_require_authoritative_fails_closed_when_manifest_missing_or_mismatched(reports: Path) -> None:
    with pytest.raises(ValueError, match="missing authoritative shard manifest"):
        qexp_shards.aggregate(reports, "source", require_authoritative=True)

    bad_manifest = {
        "repository": "kzhoa/qqtools",
        "run_id": "9001",
        "max_attempt": 2,
        "shards": {
            f"{phase}-{index}": {
                "phase": phase,
                "index": index,
                "run_attempt": 2 if (phase == "lifecycle" and index == 1) else 1,
                "job_id": 100 + idx,
                "artifact_id": 200 + idx,
                "artifact_name": (f"qexp-{2 if (phase == 'lifecycle' and index == 1) else 1}-{phase}-{index}"),
                "digest": "sha256:" + "a" * 64,
            }
            for idx, (phase, index) in enumerate(qexp_shards.EXPECTED_SHARD_JOBS)
        },
    }
    _write_json(reports / qexp_shards.AUTHORITATIVE_MANIFEST_NAME, bad_manifest)
    # lifecycle-1 shard.json still has run_attempt=1 while authoritative manifest requires 2.
    with pytest.raises(ValueError, match="run_attempt"):
        qexp_shards.aggregate(reports, "source", require_authoritative=True)


def test_run_shard_records_full_provenance_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report_dir = tmp_path / "run-reports"
    monkeypatch.setattr(qexp_shards, "ensure_minimal_qexp_environment", lambda: None)
    monkeypatch.setattr(qexp_shards, "_source_sha", lambda: "abc123sha")
    monkeypatch.setattr(qexp_shards, "_candidate_tree", lambda: "tree987")
    monkeypatch.setattr(
        qexp_shards,
        "_run_phase",
        lambda phase, _cmd, _dir, _deadline: {
            "phase": phase,
            "status": "passed",
            "exit_code": 0,
            "duration_seconds": 1.2,
        },
    )
    monkeypatch.setenv("GITHUB_REPOSITORY", "kzhoa/qqtools")
    monkeypatch.setenv("GITHUB_RUN_ID", "777")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")

    rc = qexp_shards.main(
        [
            "run",
            "--phase",
            "lifecycle",
            "--index",
            "1",
            "--sha",
            "abc123sha",
            "--report-dir",
            str(report_dir),
            "--validation-profile",
            "release",
        ]
    )
    assert rc == 0
    recorded = json.loads((report_dir / "lifecycle-1/shard.json").read_text(encoding="utf-8"))
    assert recorded["phase"] == "lifecycle"
    assert recorded["index"] == 1
    assert recorded["count"] == 2
    assert recorded["git_sha"] == "abc123sha"
    assert recorded["source_sha"] == "abc123sha"
    assert recorded["repository"] == "kzhoa/qqtools"
    assert recorded["run_id"] == "777"
    assert recorded["run_attempt"] == 2
    assert type(recorded["run_attempt"]) is int
    assert recorded["candidate_tree"] == "tree987"
    assert recorded["validation_profile"] == "release"


@pytest.mark.parametrize("carried_forward_listing", [False, True])
@pytest.mark.parametrize("caller_prefix", [None, "preflight-dev-release", "preflight-feature-promotion"])
def test_fetch_shards_and_aggregate_partial_rerun_across_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    carried_forward_listing: bool,
    caller_prefix: str | None,
) -> None:
    """Acceptance Matrix #1 & #6: 5 shards pass in Attempt 1 + 1 failed shard passes in Attempt 2."""
    attempt1_tree = _populate_shard_tree(tmp_path / "attempt1", attempts={}, base_epoch=1000.0)
    attempt2_tree = _populate_shard_tree(
        tmp_path / "attempt2",
        attempts={"lifecycle-1": 2},
        base_epoch=1000.0,
    )

    attempt1_jobs = []
    attempt2_jobs = []
    artifacts = []
    zip_by_artifact_id: dict[int, bytes] = {}
    downloaded_urls: list[str] = []

    for idx, (phase, index) in enumerate(qexp_shards.EXPECTED_SHARD_JOBS, start=1):
        shard_key = f"{phase}-{index}"
        base_name = f"qexp {phase} shard {index}"
        job_name = f"{caller_prefix} / {base_name}" if caller_prefix is not None else base_name
        is_rerun_shard = shard_key == "lifecycle-1"
        a1_conclusion = "failure" if is_rerun_shard else "success"
        a1_job = {
            "id": 1000 + idx,
            "name": job_name,
            "run_attempt": 1,
            "status": "completed",
            "conclusion": a1_conclusion,
        }
        attempt1_jobs.append(a1_job)

        # Alternate prefixed vs flat zip layouts to exercise both archive normalizations.
        a1_bytes, a1_digest = _pack_shard_zip(attempt1_tree / shard_key, shard_key, prefixed=(idx % 2 == 0))
        a1_art_id = 5000 + idx
        artifacts.append(
            {
                "id": a1_art_id,
                "name": f"qexp-1-{phase}-{index}",
                "expired": False,
                "digest": a1_digest,
            }
        )
        zip_by_artifact_id[a1_art_id] = a1_bytes

        if is_rerun_shard:
            attempt2_jobs.append(
                {
                    "id": 2000 + idx,
                    "name": job_name,
                    "run_attempt": 2,
                    "status": "completed",
                    "conclusion": "success",
                }
            )
            a2_bytes, a2_digest = _pack_shard_zip(attempt2_tree / shard_key, shard_key, prefixed=True)
            a2_art_id = 6000 + idx
            artifacts.append(
                {
                    "id": a2_art_id,
                    "name": f"qexp-2-{phase}-{index}",
                    "expired": False,
                    "digest": a2_digest,
                }
            )
            zip_by_artifact_id[a2_art_id] = a2_bytes
        elif carried_forward_listing:
            attempt2_jobs.append(dict(a1_job))

    def fake_get_json(url: str, token: str) -> dict[str, object]:
        assert token == "secret-token"
        if "/attempts/1/jobs?" in url:
            return {"total_count": len(attempt1_jobs), "jobs": attempt1_jobs}
        if "/attempts/2/jobs?" in url:
            return {"total_count": len(attempt2_jobs), "jobs": attempt2_jobs}
        if "/artifacts?" in url:
            return {"total_count": len(artifacts), "artifacts": artifacts}
        raise AssertionError(f"unexpected URL: {url}")

    def fake_download(url: str, token: str) -> bytes:
        assert token == "secret-token"
        downloaded_urls.append(url)
        art_id = int(url.rstrip("/").split("/")[-2])
        return zip_by_artifact_id[art_id]

    monkeypatch.setenv("GH_TOKEN", "secret-token")
    summary_path = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))
    monkeypatch.setattr(qexp_shards, "_github_get_json", fake_get_json)
    monkeypatch.setattr(qexp_shards, "_github_download_bytes", fake_download)

    out_dir = tmp_path / "fetched-reports"
    assert (
        qexp_shards.main(
            [
                "fetch-shards",
                "--repository",
                "kzhoa/qqtools",
                "--run-id",
                "9001",
                "--max-attempt",
                "2",
                "--report-dir",
                str(out_dir),
            ]
        )
        == 0
    )
    # Attempt 1's failed lifecycle-1 artifact (5006) must NEVER be downloaded.
    assert len(downloaded_urls) == 6
    assert not any("/5006/zip" in url for url in downloaded_urls)
    assert any("/6006/zip" in url for url in downloaded_urls)

    assert (
        qexp_shards.main(
            [
                "aggregate",
                "--sha",
                "source",
                "--repository",
                "kzhoa/qqtools",
                "--run-id",
                "9001",
                "--candidate-tree",
                "tree-abc123",
                "--validation-profile",
                "release",
                "--require-authoritative",
                "--report-dir",
                str(out_dir),
            ]
        )
        == 0
    )
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "passed"
    assert summary["attempts_used"] == [1, 2]
    assert summary["mixed_attempts"] is True
    assert summary["wall_time_warning"] is True
    assert any("non-comparable" in warning for warning in summary["warnings"])
    step_md = summary_path.read_text(encoding="utf-8")
    assert "> [!WARNING]" in step_md
    assert "non-comparable" in step_md


@pytest.mark.parametrize(
    "latest_status,latest_conclusion,upload_latest_artifact",
    [
        ("completed", "failure", False),
        ("completed", "cancelled", False),
        ("completed", "timed_out", False),
        ("completed", "skipped", False),
        ("in_progress", None, False),
        ("completed", "failure", True),
    ],
)
def test_fetch_shards_never_falls_back_when_latest_attempt_did_not_succeed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    latest_status: str,
    latest_conclusion: str | None,
    upload_latest_artifact: bool,
) -> None:
    """Acceptance Matrix #2 & #3: Latest shard failure/cancel/skip never falls back to Attempt 1 green artifact."""
    attempt1_tree = _populate_shard_tree(tmp_path / "attempt1")
    attempt1_jobs = []
    artifacts = []
    for idx, (phase, index) in enumerate(qexp_shards.EXPECTED_SHARD_JOBS, start=1):
        shard_key = f"{phase}-{index}"
        attempt1_jobs.append(
            {
                "id": 100 + idx,
                "name": f"qexp {phase} shard {index}",
                "run_attempt": 1,
                "status": "completed",
                "conclusion": "success",
            }
        )
        raw, digest = _pack_shard_zip(attempt1_tree / shard_key, shard_key)
        artifacts.append({"id": 500 + idx, "name": f"qexp-1-{phase}-{index}", "expired": False, "digest": digest})
        if upload_latest_artifact and shard_key == "ordinary-2":
            artifacts.append({"id": 999, "name": "qexp-2-ordinary-2", "expired": False, "digest": digest})

    attempt2_jobs = [
        {
            "id": 203,
            "name": "qexp ordinary shard 2",
            "run_attempt": 2,
            "status": latest_status,
            "conclusion": latest_conclusion,
        }
    ]

    def fake_get_json(url: str, _token: str) -> dict[str, object]:
        if "/attempts/1/jobs?" in url:
            return {"jobs": attempt1_jobs}
        if "/attempts/2/jobs?" in url:
            return {"jobs": attempt2_jobs}
        if "/artifacts?" in url:
            return {"artifacts": artifacts}
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(qexp_shards, "_github_get_json", fake_get_json)
    monkeypatch.setattr(
        qexp_shards,
        "_github_download_bytes",
        lambda *_args: pytest.fail("must not download artifacts when latest shard job did not succeed"),
    )

    with pytest.raises(ValueError, match="did not succeed"):
        qexp_shards.fetch_shards(
            repository="kzhoa/qqtools",
            run_id="9001",
            max_attempt=2,
            root=tmp_path / "out",
            token="secret-token",
        )


@pytest.mark.parametrize(
    "failure_mode",
    [
        "missing-artifact",
        "expired-artifact",
        "duplicate-artifact",
        "missing-digest",
        "malformed-digest",
        "digest-mismatch",
        "corrupted-zip",
        "duplicate-job",
        "missing-job",
        "missing-token",
    ],
)
def test_fetch_shards_fails_closed_on_artifact_and_job_anomalies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    """Acceptance Matrix #5 & #18: Missing, duplicate, expired, digest-mismatched, or corrupted artifacts fail closed."""
    source_tree = _populate_shard_tree(tmp_path / "src")
    jobs = []
    artifacts = []
    zips: dict[int, bytes] = {}
    for idx, (phase, index) in enumerate(qexp_shards.EXPECTED_SHARD_JOBS, start=1):
        shard_key = f"{phase}-{index}"
        jobs.append(
            {
                "id": 100 + idx,
                "name": f"qexp {phase} shard {index}",
                "run_attempt": 1,
                "status": "completed",
                "conclusion": "success",
            }
        )
        raw, digest = _pack_shard_zip(source_tree / shard_key, shard_key)
        if failure_mode == "corrupted-zip" and idx == 1:
            corrupted = b"not-a-valid-zip-archive"
            zips[500 + idx] = corrupted
            digest = f"sha256:{hashlib.sha256(corrupted).hexdigest()}"
        else:
            zips[500 + idx] = raw
        artifacts.append({"id": 500 + idx, "name": f"qexp-1-{phase}-{index}", "expired": False, "digest": digest})

    if failure_mode == "missing-artifact":
        artifacts.pop()
    elif failure_mode == "expired-artifact":
        artifacts[0]["expired"] = True
    elif failure_mode == "duplicate-artifact":
        artifacts.append({**artifacts[0], "id": 9999})
    elif failure_mode == "missing-digest":
        artifacts[0]["digest"] = None
    elif failure_mode == "malformed-digest":
        artifacts[0]["digest"] = "sha256:not-64-hex"
    elif failure_mode == "digest-mismatch":
        zips[501] = b"tampered-bytes"
    elif failure_mode == "duplicate-job":
        jobs.append({**jobs[0], "id": 8888})
    elif failure_mode == "missing-job":
        jobs.pop()

    monkeypatch.setattr(
        qexp_shards,
        "_github_get_json",
        lambda url, _tok: {"jobs": jobs} if "/jobs?" in url else {"artifacts": artifacts},
    )
    monkeypatch.setattr(
        qexp_shards,
        "_github_download_bytes",
        lambda url, _tok: zips[int(url.rstrip("/").split("/")[-2])],
    )
    if failure_mode == "missing-token":
        monkeypatch.delenv("GH_TOKEN", raising=False)
    else:
        monkeypatch.setenv("GH_TOKEN", "secret-token")

    rc = qexp_shards.main(
        [
            "fetch-shards",
            "--repository",
            "kzhoa/qqtools",
            "--run-id",
            "9001",
            "--max-attempt",
            "1",
            "--report-dir",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 1


def test_fetch_shards_paginates_jobs_and_artifacts_across_multiple_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_tree = _populate_shard_tree(tmp_path / "src")
    noise_jobs = [
        {"id": idx + 1, "name": f"other-job-{idx}", "run_attempt": 1, "status": "completed", "conclusion": "success"}
        for idx in range(100)
    ]
    shard_jobs = [
        {
            "id": 500 + idx,
            "name": f"qexp {phase} shard {index}",
            "run_attempt": 1,
            "status": "completed",
            "conclusion": "success",
        }
        for idx, (phase, index) in enumerate(qexp_shards.EXPECTED_SHARD_JOBS, start=1)
    ]
    noise_artifacts = [
        {"id": idx + 1, "name": f"unrelated-{idx}", "expired": False, "digest": "sha256:" + "0" * 64}
        for idx in range(100)
    ]
    shard_artifacts = []
    zips: dict[int, bytes] = {}
    for idx, (phase, index) in enumerate(qexp_shards.EXPECTED_SHARD_JOBS, start=1):
        shard_key = f"{phase}-{index}"
        raw, digest = _pack_shard_zip(source_tree / shard_key, shard_key)
        art_id = 900 + idx
        zips[art_id] = raw
        shard_artifacts.append({"id": art_id, "name": f"qexp-1-{phase}-{index}", "expired": False, "digest": digest})

    seen_urls: list[str] = []

    def fake_get_json(url: str, _tok: str) -> dict[str, object]:
        seen_urls.append(url)
        if "/attempts/1/jobs?per_page=100&page=1" in url:
            return {"total_count": 106, "jobs": noise_jobs}
        if "/attempts/1/jobs?per_page=100&page=2" in url:
            return {"total_count": 106, "jobs": shard_jobs}
        if "/artifacts?per_page=100&page=1" in url:
            return {"total_count": 106, "artifacts": noise_artifacts}
        if "/artifacts?per_page=100&page=2" in url:
            return {"total_count": 106, "artifacts": shard_artifacts}
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(qexp_shards, "_github_get_json", fake_get_json)
    monkeypatch.setattr(
        qexp_shards,
        "_github_download_bytes",
        lambda url, _tok: zips[int(url.rstrip("/").split("/")[-2])],
    )

    out_dir = tmp_path / "paginated-out"
    manifest = qexp_shards.fetch_shards(
        repository="kzhoa/qqtools",
        run_id="9001",
        max_attempt=1,
        root=out_dir,
        token="secret-token",
    )
    assert len(manifest["shards"]) == 6
    assert any("jobs?per_page=100&page=2" in u for u in seen_urls)
    assert any("artifacts?per_page=100&page=2" in u for u in seen_urls)


@pytest.mark.parametrize(
    "bad_entry",
    [
        "../evil.txt",
        "ordinary-0/../../evil.txt",
        "/etc/passwd",
        "./shard.json",
        "ordinary-0\\shard.json",
        "ordinary-1/shard.json",
        "missing-shard-json.txt",
        "symlink",
    ],
)
def test_extract_shard_zip_rejects_zip_slip_symlinks_and_unexpected_layouts(tmp_path: Path, bad_entry: str) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        if bad_entry == "symlink":
            info = zipfile.ZipInfo("ordinary-0/shard.json")
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, "/etc/passwd")
        else:
            archive.writestr(bad_entry, "{}")
    target = tmp_path / "ordinary-0"
    with pytest.raises(ValueError):
        qexp_shards._extract_shard_zip(buffer.getvalue(), target, "ordinary-0")
    assert not (tmp_path / "evil.txt").exists()


def test_cross_host_redirect_handler_strips_authorization_and_blocks_https_downgrade() -> None:
    handler = qexp_shards._CrossHostAuthStrippingRedirectHandler()
    req = urllib.request.Request(
        "https://api.github.com/repos/kzhoa/qqtools/actions/artifacts/1/zip",
        headers={"Authorization": "Bearer secret-token", "Accept": "application/vnd.github+json"},
    )
    req.add_unredirected_header("Authorization", "Bearer secret-token")

    cross_host = handler.redirect_request(
        req,
        None,
        302,
        "Found",
        {},
        "https://results-receiver.actions.githubusercontent.com/blob.zip?sig=xyz",
    )
    assert cross_host is not None
    assert not cross_host.has_header("Authorization")

    same_host = handler.redirect_request(
        req,
        None,
        302,
        "Found",
        {},
        "https://api.github.com/repos/kzhoa/qqtools/actions/artifacts/1/zip2",
    )
    assert same_host is not None
    assert same_host.get_header("Authorization") == "Bearer secret-token"

    with pytest.raises(urllib.error.URLError, match="downgrade"):
        handler.redirect_request(
            req,
            None,
            302,
            "Found",
            {},
            "http://results-receiver.actions.githubusercontent.com/blob.zip",
        )


def test_release_source_runs_source_and_slow_gates_while_in_process_release_is_closed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    partial = run_preflight._commands("release-source", "base", "head", "kzhoa")
    rendered = [" ".join(command) for command in partial]
    assert any("check_release_commit.py validate" in command for command in rendered)
    assert any("test_qexp_live_progress.py::" in command for command in rendered)
    assert not any("scripts/qexp_integration_gate.py" in command for command in rendered)

    with pytest.raises(SystemExit) as exc_info:
        run_preflight._commands("release", "base", "head", "kzhoa")

    assert exc_info.value.code == 2
    assert "./scripts/dev preflight --profile release" in capsys.readouterr().err


def test_run_shard_fails_closed_before_creating_shard_directory_when_rich_is_importable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report_dir = tmp_path / "reports"
    monkeypatch.setattr(
        qexp_integration_gate.importlib.util,
        "find_spec",
        lambda name: object() if name == "rich" else None,
    )
    monkeypatch.setattr(
        qexp_shards,
        "_run_phase",
        lambda *_args: pytest.fail("shard pytest must not start when rich is importable"),
    )

    with pytest.raises(SystemExit) as exc_info:
        qexp_shards.main(
            ["run", "--phase", "ordinary", "--index", "0", "--sha", "source", "--report-dir", str(report_dir)]
        )

    assert exc_info.value.code == 1
    assert "rich" in capsys.readouterr().err
    assert not (report_dir / "ordinary-0").exists()


def test_reusable_release_evidence_requires_source_shards_and_aggregation() -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows/preflight.yml").read_text(encoding="utf-8"))["jobs"]

    aggregate_job = jobs["qexp-aggregate"]
    assert aggregate_job["name"] == "Aggregate qexp shard evidence"
    assert set(aggregate_job["needs"]) >= {"classify_profile", "promotion-provenance", "select-evidence", "qexp-shards"}
    assert "always()" in aggregate_job["if"]
    aggregate_commands = "\n".join(step.get("run", "") for step in aggregate_job["steps"])
    normalized_aggregate = " ".join(aggregate_commands.replace("\\\n", " ").split())
    assert "qexp_shards fetch-shards" in normalized_aggregate
    assert 'qexp_shards aggregate --sha "$SOURCE_SHA"' in normalized_aggregate
    assert '--candidate-tree "$EXPECTED_CANDIDATE_TREE"' in normalized_aggregate
    assert '--validation-profile "$VALIDATION_PROFILE"' in normalized_aggregate
    assert "--require-authoritative" in normalized_aggregate
    assert '[[ "$SHARD_RESULT" == "success" ]]' in aggregate_commands
    verify_step = next(
        step for step in aggregate_job["steps"] if step.get("name") == "Verify exact full coverage and shard provenance"
    )
    assert verify_step["env"]["GITHUB_REPOSITORY"] == "${{ github.repository }}"
    assert verify_step["env"]["GITHUB_RUN_ID"] == "${{ github.run_id }}"
    assert verify_step["env"]["EXPECTED_CANDIDATE_TREE"] == "${{ needs.classify_profile.outputs.candidate_tree }}"

    feature_gate = jobs["feature-preflight"]
    assert feature_gate["name"] == "Feature preflight (Python 3.13)"
    assert set(feature_gate["needs"]) >= {
        "classify_profile",
        "promotion-provenance",
        "select-evidence",
        "preflight-static",
        "preflight-qexp-unit",
        "preflight-qexp-rep",
        "preflight-core",
        "qexp-aggregate",
    }
    assert "always()" in feature_gate["if"]
    assert "needs.classify_profile.outputs.profile == 'feature'" in feature_gate["if"]

    release_gate = jobs["release-preflight"]
    assert release_gate["name"] == "Release preflight (Python 3.13)"
    assert set(release_gate["needs"]) >= {
        "classify_profile",
        "promotion-provenance",
        "select-evidence",
        "preflight-static",
        "preflight-qexp-unit",
        "preflight-qexp-rep",
        "preflight-core",
        "qexp-aggregate",
    }
    assert "always()" in release_gate["if"]
    assert "needs.classify_profile.outputs.profile == 'release'" in release_gate["if"]
    assert "feature" not in release_gate["if"]
    release_commands = "\n".join(step.get("run", "") for step in release_gate["steps"])
    for result in ("STATIC_RESULT", "QEXP_UNIT_RESULT", "CORE_ML_RESULT", "AGGREGATE_RESULT"):
        assert f'[[ "${result}" == "success" ]]' in release_commands
    assert '[[ "$QEXP_REP_RESULT" == "skipped" ]]' in release_commands

    assert {
        "preflight-static",
        "preflight-qexp-unit",
        "preflight-qexp-rep",
        "preflight-core",
        "feature-preflight",
        "release-preflight",
        "qexp-aggregate",
    } <= set(jobs["gate-result"]["needs"])

    shards = jobs["qexp-shards"]
    assert shards["strategy"]["fail-fast"] is False
    assert {(item["phase"], item["index"]) for item in shards["strategy"]["matrix"]["include"]} == {
        (phase, index) for phase, count in qexp_shards.PHASE_COUNTS.items() for index in range(count)
    }
    shard_steps = shards["steps"]
    assert any(step.get("if") == "inputs.strip_dev_state" and step.get("run") == "rm -rf .dev" for step in shard_steps)
    assert any(
        'scripts.ci.path_classifier verify-tree --expected-tree "$EXPECTED_CANDIDATE_TREE"' in step.get("run", "")
        for step in shard_steps
    )


def test_feature_profile_shard_aggregation_binds_stripped_candidate_tree_and_rejects_release_profile_mismatch(
    tmp_path: Path,
) -> None:
    stripped_tree = "a" * 40
    feature_reports = _populate_shard_tree(
        tmp_path / "feature-reports",
        sha="feat_sha_123",
        candidate_tree=stripped_tree,
        validation_profile="feature",
    )
    summary = qexp_shards.aggregate(
        feature_reports,
        "feat_sha_123",
        repository="kzhoa/qqtools",
        run_id="9001",
        candidate_tree=stripped_tree,
        validation_profile="feature",
    )
    assert summary["status"] == "passed"
    assert summary["candidate_tree"] == stripped_tree
    assert summary["validation_profile"] == "feature"

    with pytest.raises(ValueError, match="validation_profile"):
        qexp_shards.aggregate(
            feature_reports,
            "feat_sha_123",
            repository="kzhoa/qqtools",
            run_id="9001",
            candidate_tree=stripped_tree,
            validation_profile="release",
        )


@pytest.mark.parametrize(
    "anomaly",
    [
        "mixed-caller-same-attempt",
        "mixed-prefixed-and-unprefixed",
        "mixed-caller-across-attempts",
        "duplicate-prefixed-job",
    ],
)
def test_resolve_authoritative_jobs_rejects_mixed_caller_prefixes_and_duplicate_prefixed_jobs(
    monkeypatch: pytest.MonkeyPatch,
    anomaly: str,
) -> None:
    attempt1_jobs = [
        {
            "id": 100 + idx,
            "name": f"preflight-dev-release / qexp {phase} shard {index}",
            "run_attempt": 1,
            "status": "completed",
            "conclusion": "success",
        }
        for idx, (phase, index) in enumerate(qexp_shards.EXPECTED_SHARD_JOBS, start=1)
    ]
    attempt2_jobs: list[dict[str, object]] = []
    max_attempt = 1

    if anomaly == "mixed-caller-same-attempt":
        attempt1_jobs[-1]["name"] = "preflight-feature-promotion / qexp lifecycle shard 1"
    elif anomaly == "mixed-prefixed-and-unprefixed":
        attempt1_jobs[-1]["name"] = "qexp lifecycle shard 1"
    elif anomaly == "mixed-caller-across-attempts":
        max_attempt = 2
        attempt1_jobs[-1]["conclusion"] = "failure"
        attempt2_jobs = [
            {
                "id": 206,
                "name": "other-caller / qexp lifecycle shard 1",
                "run_attempt": 2,
                "status": "completed",
                "conclusion": "success",
            }
        ]
    elif anomaly == "duplicate-prefixed-job":
        attempt1_jobs.append({**attempt1_jobs[0], "id": 999})

    def fake_get_json(url: str, _token: str) -> dict[str, object]:
        if "/attempts/1/jobs?" in url:
            return {"total_count": len(attempt1_jobs), "jobs": attempt1_jobs}
        if "/attempts/2/jobs?" in url:
            return {"total_count": len(attempt2_jobs), "jobs": attempt2_jobs}
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(qexp_shards, "_github_get_json", fake_get_json)

    expected_match = "duplicate job record" if anomaly == "duplicate-prefixed-job" else "inconsistent caller prefix"
    with pytest.raises(ValueError, match=expected_match):
        qexp_shards._resolve_authoritative_jobs("kzhoa/qqtools", "9001", max_attempt, "secret-token")


@pytest.mark.parametrize(
    "bad_run_id",
    ["", "   ", ".", "..", "9001/extra", "../9001", "9001 2", "9001\n", "abc"],
)
def test_fetch_shards_rejects_invalid_run_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_run_id: str,
) -> None:
    monkeypatch.setattr(
        qexp_shards,
        "_github_get_json",
        lambda *_args: pytest.fail("must not call GitHub API for invalid run_id"),
    )
    with pytest.raises(ValueError, match="run_id"):
        qexp_shards.fetch_shards(
            repository="kzhoa/qqtools",
            run_id=bad_run_id,
            max_attempt=1,
            root=tmp_path / "out",
            token="secret-token",
        )


def test_fetch_shards_and_aggregate_reindexed_carried_forward_failed_rerun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GitHub Actions `--failed` reruns reindex unchanged jobs with new IDs and run_attempt=2."""
    attempt1_tree = _populate_shard_tree(tmp_path / "attempt1", attempts={}, base_epoch=1000.0)
    attempt2_tree = _populate_shard_tree(
        tmp_path / "attempt2",
        attempts={"ordinary-2": 2},
        base_epoch=1000.0,
    )

    attempt1_jobs = []
    attempt2_jobs = []
    artifacts = []
    zip_by_artifact_id: dict[int, bytes] = {}
    downloaded_urls: list[str] = []

    for idx, (phase, index) in enumerate(qexp_shards.EXPECTED_SHARD_JOBS, start=1):
        shard_key = f"{phase}-{index}"
        job_name = f"qexp {phase} shard {index}"
        is_rerun_shard = shard_key == "ordinary-2"
        started_a1 = f"2026-12-14T17:19:0{idx}Z"
        completed_a1 = f"2026-12-14T17:21:1{idx}Z"

        attempt1_jobs.append(
            {
                "id": 1000 + idx,
                "name": job_name,
                "run_attempt": 1,
                "status": "completed",
                "conclusion": "failure" if is_rerun_shard else "success",
                "started_at": started_a1,
                "completed_at": completed_a1,
            }
        )
        a1_bytes, a1_digest = _pack_shard_zip(attempt1_tree / shard_key, shard_key)
        a1_art_id = 5000 + idx
        artifacts.append(
            {
                "id": a1_art_id,
                "name": f"qexp-1-{phase}-{index}",
                "expired": False,
                "digest": a1_digest,
            }
        )
        zip_by_artifact_id[a1_art_id] = a1_bytes

        if is_rerun_shard:
            attempt2_jobs.append(
                {
                    "id": 2000 + idx,
                    "name": job_name,
                    "run_attempt": 2,
                    "status": "completed",
                    "conclusion": "success",
                    "started_at": "2026-12-14T17:23:36Z",
                    "completed_at": "2026-12-14T17:26:42Z",
                }
            )
            a2_bytes, a2_digest = _pack_shard_zip(attempt2_tree / shard_key, shard_key)
            a2_art_id = 6000 + idx
            artifacts.append(
                {
                    "id": a2_art_id,
                    "name": f"qexp-2-{phase}-{index}",
                    "expired": False,
                    "digest": a2_digest,
                }
            )
            zip_by_artifact_id[a2_art_id] = a2_bytes
        else:
            # Carried-forward job: GitHub assigns a new id and run_attempt=2 while
            # keeping the exact started_at/completed_at of the attempt-1 execution.
            attempt2_jobs.append(
                {
                    "id": 2000 + idx,
                    "name": job_name,
                    "run_attempt": 2,
                    "status": "completed",
                    "conclusion": "success",
                    "started_at": started_a1,
                    "completed_at": completed_a1,
                }
            )

    def fake_get_json(url: str, _token: str) -> dict[str, object]:
        if "/attempts/1/jobs?" in url:
            return {"total_count": len(attempt1_jobs), "jobs": attempt1_jobs}
        if "/attempts/2/jobs?" in url:
            return {"total_count": len(attempt2_jobs), "jobs": attempt2_jobs}
        if "/artifacts?" in url:
            return {"total_count": len(artifacts), "artifacts": artifacts}
        raise AssertionError(f"unexpected URL: {url}")

    def fake_download(url: str, _token: str) -> bytes:
        downloaded_urls.append(url)
        return zip_by_artifact_id[int(url.rstrip("/").split("/")[-2])]

    monkeypatch.setenv("GH_TOKEN", "secret-token")
    monkeypatch.setattr(qexp_shards, "_github_get_json", fake_get_json)
    monkeypatch.setattr(qexp_shards, "_github_download_bytes", fake_download)

    out_dir = tmp_path / "fetched-reports"
    manifest = qexp_shards.fetch_shards(
        repository="kzhoa/qqtools",
        run_id="9001",
        max_attempt=2,
        root=out_dir,
        token="secret-token",
    )
    assert manifest["shards"]["ordinary-2"]["run_attempt"] == 2
    assert manifest["shards"]["ordinary-0"]["run_attempt"] == 1
    assert manifest["shards"]["ordinary-0"]["job_id"] == 1001
    assert len(downloaded_urls) == 6
    assert any("/6003/zip" in url for url in downloaded_urls)
    assert not any("/5003/zip" in url for url in downloaded_urls)

    summary = qexp_shards.aggregate(
        out_dir,
        "source",
        repository="kzhoa/qqtools",
        run_id="9001",
        candidate_tree="tree-abc123",
        validation_profile="release",
        require_authoritative=True,
    )
    assert summary["status"] == "passed"
    assert summary["attempts_used"] == [1, 2]
    assert summary["mixed_attempts"] is True


def test_fetch_shards_does_not_treat_genuine_rerun_as_carried_forward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A genuinely re-executed shard with new timestamps must still require its attempt-2 artifact."""
    attempt1_tree = _populate_shard_tree(tmp_path / "attempt1", attempts={}, base_epoch=1000.0)
    attempt1_jobs = []
    attempt2_jobs = []
    artifacts = []

    for idx, (phase, index) in enumerate(qexp_shards.EXPECTED_SHARD_JOBS, start=1):
        shard_key = f"{phase}-{index}"
        job_name = f"qexp {phase} shard {index}"
        started_a1 = f"2026-12-14T17:19:0{idx}Z"
        completed_a1 = f"2026-12-14T17:21:1{idx}Z"
        attempt1_jobs.append(
            {
                "id": 1000 + idx,
                "name": job_name,
                "run_attempt": 1,
                "status": "completed",
                "conclusion": "success",
                "started_at": started_a1,
                "completed_at": completed_a1,
            }
        )
        _, a1_digest = _pack_shard_zip(attempt1_tree / shard_key, shard_key)
        artifacts.append(
            {
                "id": 5000 + idx,
                "name": f"qexp-1-{phase}-{index}",
                "expired": False,
                "digest": a1_digest,
            }
        )
        # ordinary-0 actually re-ran in attempt 2 (new timestamps) but did not upload qexp-2-ordinary-0.
        attempt2_jobs.append(
            {
                "id": 2000 + idx,
                "name": job_name,
                "run_attempt": 2,
                "status": "completed",
                "conclusion": "success",
                "started_at": "2026-12-14T17:30:00Z" if shard_key == "ordinary-0" else started_a1,
                "completed_at": "2026-12-14T17:32:00Z" if shard_key == "ordinary-0" else completed_a1,
            }
        )

    def fake_get_json(url: str, _token: str) -> dict[str, object]:
        if "/attempts/1/jobs?" in url:
            return {"total_count": len(attempt1_jobs), "jobs": attempt1_jobs}
        if "/attempts/2/jobs?" in url:
            return {"total_count": len(attempt2_jobs), "jobs": attempt2_jobs}
        if "/artifacts?" in url:
            return {"total_count": len(artifacts), "artifacts": artifacts}
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(qexp_shards, "_github_get_json", fake_get_json)
    monkeypatch.setattr(
        qexp_shards,
        "_github_download_bytes",
        lambda *_args: pytest.fail("must not download artifacts when a re-executed shard is missing its artifact"),
    )

    with pytest.raises(ValueError, match="missing artifact 'qexp-2-ordinary-0'"):
        qexp_shards.fetch_shards(
            repository="kzhoa/qqtools",
            run_id="9001",
            max_attempt=2,
            root=tmp_path / "out",
            token="secret-token",
        )


def test_select_nodeids_balances_heavy_tests_deterministically_and_matches_aggregate(tmp_path: Path) -> None:
    from tests.helpers.qexp.sharding import select_nodeids

    # 1. Equal-weight tests match sorted modulo slicing identically.
    plain = [f"tests/integration/qexp/test_plain.py::test_case_{i}" for i in range(12)]
    for index in range(4):
        assert select_nodeids(list(reversed(plain)), index, 4) == sorted(plain)[index::4]

    # 2. Heaviest weighted tests spread across all 4 shards instead of colliding on one shard.
    heavy_nodes = sorted(
        qexp_shards._SHARD_NODE_WEIGHT_DS,
        key=lambda n: (-qexp_shards._SHARD_NODE_WEIGHT_DS[n], n),
    )[:4]
    mixed = plain + heavy_nodes
    shards = [select_nodeids(mixed, index, 4) for index in range(4)]
    shards_reversed = [select_nodeids(list(reversed(mixed)), index, 4) for index in range(4)]
    assert shards == shards_reversed
    flattened = [nodeid for shard in shards for nodeid in shard]
    assert sorted(flattened) == sorted(mixed)
    assert len(flattened) == len(set(flattened))
    for shard in shards:
        assert shard == sorted(shard)
        assert sum(1 for nodeid in shard if nodeid in heavy_nodes) == 1

    # 3. aggregate() validates weighted ordinary partitions identically to CollectionShard.
    reports = _populate_shard_tree(tmp_path / "weighted-reports")
    full_ordinary = sorted(mixed)
    for index in range(4):
        directory = reports / f"ordinary-{index}"
        for worker in ("gw0", "gw1"):
            (directory / f"full-collection-{worker}.txt").write_text("\n".join(full_ordinary) + "\n", encoding="utf-8")
        selected = select_nodeids(full_ordinary, index, 4)
        (directory / "ordinary-collection.txt").write_text("\n".join(selected) + "\n", encoding="utf-8")
        _write_json(
            directory / "ordinary-timing.json",
            {
                "exit_code": 0,
                "has_skipped": False,
                "reports": [
                    {"nodeid": nodeid, "when": when, "outcome": "passed"}
                    for nodeid in selected
                    for when in ("setup", "call", "teardown")
                ],
            },
        )
    summary = qexp_shards.aggregate(reports, "source")
    assert summary["status"] == "passed"
    assert summary["case_counts"]["ordinary"] == len(full_ordinary)
