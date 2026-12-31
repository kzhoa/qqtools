"""Run, fetch, and reconcile the six release qexp shards for one exact source commit."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from scripts.qexp_integration_gate import (
    _phase_evidence_errors,
    _print_failure_log_tails,
    _run_phase,
    _write_json,
    ensure_minimal_qexp_environment,
)

PHASE_COUNTS = {"ordinary": 4, "lifecycle": 2}
LIFECYCLE_PATH = "tests/integration/qexp/test_agent_lifecycle_independence.py"
BUDGET_SECONDS = 600
AUTHORITATIVE_MANIFEST_NAME = "authoritative-shards.json"
API_PER_PAGE = 100
DIGEST_RE = re.compile(r"sha256:([0-9a-fA-F]{64})")
EXPECTED_SHARD_JOBS: dict[tuple[str, int], str] = {
    (phase, index): f"qexp {phase} shard {index}" for phase, count in PHASE_COUNTS.items() for index in range(count)
}
JOB_NAME_TO_SHARD: dict[str, tuple[str, int]] = {job_name: shard for shard, job_name in EXPECTED_SHARD_JOBS.items()}

# Deterministic integer weights (in deciseconds) derived from CI shard timings
# so heavy daemon/stress tests distribute evenly instead of clustering under
# unweighted modulo slicing. Unknown tests receive _DEFAULT_SHARD_WEIGHT_DS.
_DEFAULT_SHARD_WEIGHT_DS = 2
_SHARD_FILE_WEIGHT_DS: dict[str, int] = {
    "tests/integration/qexp/protocols/test_agent_channels.py": 45,
    "tests/integration/qexp/protocols/test_agent_protocols.py": 40,
    "tests/integration/qexp/protocols/test_cli_protocols_and_cutover_rehearsal.py": 35,
    "tests/integration/qexp/protocols/test_entrypoint_isolation_and_cli_parity.py": 30,
    "tests/integration/qexp/protocols/test_execution_launch.py": 25,
    "tests/integration/qexp/protocols/test_execution_lifecycle.py": 25,
    "tests/integration/qexp/protocols/test_isolation_and_lanes_protocols.py": 20,
    "tests/integration/qexp/protocols/test_project_truth_and_protocols.py": 18,
    "tests/integration/qexp/protocols/test_machine_and_cross_layer.py": 15,
    "tests/integration/qexp/protocols/test_projections_coverage.py": 15,
    "tests/integration/qexp/protocols/test_projections_runner.py": 15,
    "tests/integration/qexp/protocols/test_storage_cas_and_mount.py": 12,
    "tests/integration/qexp/protocols/test_storage_guards_locks_os.py": 12,
    "tests/integration/qexp/entry/test_entry_agent.py": 15,
    "tests/integration/qexp/entry/test_entry_worker.py": 15,
    "tests/integration/qexp/entry/test_entry_runner.py": 12,
    "tests/integration/qexp/agent/test_daemon.py": 15,
    "tests/integration/qexp/agent/test_idle_controller.py": 12,
    "tests/integration/qexp/machine/test_capacity_ledger.py": 10,
}
_SHARD_NODE_WEIGHT_DS: dict[str, int] = {
    "tests/integration/qexp/protocols/test_execution_launch.py::test_consume_wins_then_105_supersedes_and_historical_a1_settlement": 768,
    "tests/integration/qexp/protocols/test_project_truth_and_protocols.py::test_105_consecutive_supersessions_and_historical_a1_settlement": 674,
    "tests/integration/qexp/projections/test_observation_bounded_queries.py::test_fragmented_128_fence_versions_phase2_retry_deadlines_240_exhaustion_and_stray_files": 474,
    "tests/integration/qexp/app/test_commands_ops_and_wait_logs.py::test_real_oneshot_worker_fragmented_group_wait_verified_short_pages": 390,
    "tests/integration/qexp/protocols/test_isolation_and_lanes_protocols.py::test_real_20s_fsync_stall_isolation_epoch_flip_and_telemetry_monotonicity": 211,
    "tests/integration/qexp/protocols/test_execution_lifecycle.py::test_slow_local_commit_lane_safety_path_under_1s_and_stale_completion": 205,
    "tests/integration/qexp/protocols/test_agent_channels.py::test_slow_local_commit_and_telemetry_isolation_and_stale_completion": 203,
    "tests/integration/qexp/protocols/test_storage_guards_locks_os.py::test_twenty_second_hold_sub_ms_nonblocking_yield": 200,
    "tests/integration/qexp/protocols/test_project_truth_and_protocols.py::test_phantom_win_and_indeterminate_verification_zero_unlink": 177,
    "tests/integration/qexp/project/test_group_control.py::test_advance_group_cancel_traverses_cold_interval_pages": 175,
    "tests/integration/qexp/entry/test_entry_worker.py::test_oneshot_worker_registration_observe_obligation_and_fencing": 138,
    "tests/integration/qexp/project/test_task_cell.py::test_tx_decisions_overflow_count_and_bytes_with_dotdot_tx_id": 129,
    "tests/integration/qexp/app/test_cli_dispatch_and_entry.py::test_implicit_project_notice_emitted_before_submission_errors_and_not_duplicated_on_success": 127,
    "tests/integration/qexp/project/test_dependency_graph.py::test_high_fan_in_1150_prereqs_chunks_across_pages_and_recovers": 105,
    "tests/integration/qexp/protocols/test_storage_cas_and_mount.py::TestMountQualification::test_distinct_host_short_run_denied_and_production_strength_certifies": 98,
    "tests/integration/qexp/app/test_commands_ops_and_wait_logs.py::test_real_oneshot_worker_group_wait_600_under_concurrent_unrelated_writes": 82,
    "tests/integration/qexp/protocols/test_agent_channels.py::test_two_hung_workers_healthy_b_renewal_and_primary_claim_under_15s": 81,
    "tests/integration/qexp/isolation/test_pool_and_ports.py::test_stalled_assignment_and_idle_writes_and_epoch_read_stay_bounded": 69,
    "tests/integration/qexp/isolation/test_pool_and_ports.py::test_cold_slot_lease_creation_bounded_under_fsync_stall": 63,
}


def _shard_weight_ds(nodeid: str) -> int:
    node_weight = _SHARD_NODE_WEIGHT_DS.get(nodeid)
    if node_weight is not None:
        return node_weight
    file_path = nodeid.split("::", 1)[0]
    return _SHARD_FILE_WEIGHT_DS.get(file_path, _DEFAULT_SHARD_WEIGHT_DS)


def select_nodeids(nodeids: list[str], index: int, count: int) -> list[str]:
    """Deterministically partition node IDs across shards via LPT greedy bin-packing.

    Independent of input order; for collections of equal-weight tests this reduces
    identically to ``sorted(nodeids)[index::count]``.
    """
    if count < 1 or not 0 <= index < count:
        raise ValueError(f"qexp shard requires 0 <= index < count, got {index}/{count}")
    buckets: list[list[str]] = [[] for _ in range(count)]
    loads = [0] * count
    counts = [0] * count
    for nodeid in sorted(nodeids, key=lambda item: (-_shard_weight_ds(item), item)):
        target = min(range(count), key=lambda shard_idx: (loads[shard_idx], counts[shard_idx], shard_idx))
        buckets[target].append(nodeid)
        loads[target] += _shard_weight_ds(nodeid)
        counts[target] += 1
    return sorted(buckets[index])


def _strict_positive_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be an integer >= 1, got {value!r}")
    return value


def _require_non_empty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _read_manifest(path: Path) -> list[str]:
    nodeids = path.read_text(encoding="utf-8").splitlines()
    if not nodeids or any(not nodeid for nodeid in nodeids) or len(nodeids) != len(set(nodeids)):
        raise ValueError(f"empty or duplicate collection: {path}")
    return sorted(nodeids)


def _source_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def _candidate_tree() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], text=True).strip()


def run_shard(
    phase: str,
    index: int,
    root: Path,
    sha: str,
    *,
    repository: str = "local",
    run_id: str = "local",
    run_attempt: int = 1,
    candidate_tree: str | None = None,
    validation_profile: str = "release",
) -> int:
    ensure_minimal_qexp_environment()
    if phase not in PHASE_COUNTS:
        raise ValueError(f"unknown shard phase: {phase!r}")
    count = PHASE_COUNTS[phase]
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < count:
        raise ValueError(f"{phase} shard index must be in [0, {count})")
    sha = _require_non_empty_str(sha, "sha")
    repository = _require_non_empty_str(repository, "repository")
    run_id = _require_non_empty_str(run_id, "run_id")
    run_attempt = _strict_positive_int(run_attempt, "run_attempt")
    validation_profile = _require_non_empty_str(validation_profile, "validation_profile")
    if _source_sha() != sha:
        raise ValueError("checkout does not match expected source SHA")
    resolved_tree = _require_non_empty_str(
        candidate_tree if candidate_tree is not None else _candidate_tree(),
        "candidate_tree",
    )
    directory = root / f"{phase}-{index}"
    # A stale result must never survive a retry or partial subprocess failure.
    directory.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-m", "pytest", "-q"]
    if phase == "ordinary":
        command += ["tests/integration/qexp", f"--ignore={LIFECYCLE_PATH}", "-n", "2", "--dist", "load"]
    else:
        command += [LIFECYCLE_PATH, "--lifecycle-gate=full", "-n", "0"]
    command += [
        f"--qexp-shard={index}/{count}",
        f"--qexp-shard-directory={directory}",
        f"--qexp-collection-manifest={directory / (phase + '-collection.txt')}",
        f"--qexp-timing-json={directory / (phase + '-timing.json')}",
        f"--junitxml={directory / (phase + '-junit.xml')}",
    ]
    started = time.time()
    result = _run_phase(phase, command, directory, time.monotonic() + 1200)
    finished = time.time()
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
            "run_attempt": run_attempt,
            "candidate_tree": resolved_tree,
            "validation_profile": validation_profile,
            "started_epoch": started,
            "finished_epoch": finished,
            "cpu_count": os.cpu_count(),
            "result": result,
        },
    )
    if result["status"] != "passed":
        _print_failure_log_tails([result], directory)
        return 1
    return 0


class _CrossHostAuthStrippingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip GitHub bearer credentials when redirected to external artifact storage."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        orig = urllib.parse.urlsplit(req.full_url)
        dest = urllib.parse.urlsplit(newurl)
        if orig.scheme == "https" and dest.scheme != "https":
            raise urllib.error.URLError(f"refusing HTTPS downgrade on redirect to {newurl}")
        if (orig.hostname, orig.port) != (dest.hostname, dest.port):
            for mapping in (redirected.headers, redirected.unredirected_hdrs):
                for key in [header for header in mapping if header.lower() == "authorization"]:
                    mapping.pop(key, None)
        return redirected


def _github_get_json(url: str, token: str) -> dict[str, object]:
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object from {url}")
    return payload


def _github_download_bytes(url: str, token: str) -> bytes:
    opener = urllib.request.build_opener(_CrossHostAuthStrippingRedirectHandler())
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with opener.open(request, timeout=60) as response:
        return response.read()


def _paginate_github_list(
    base_url: str,
    list_key: str,
    token: str,
    *,
    per_page: int = API_PER_PAGE,
) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    page = 1
    total_count: int | None = None
    separator = "&" if "?" in base_url else "?"
    while True:
        url = f"{base_url}{separator}per_page={per_page}&page={page}"
        payload = _github_get_json(url, token)
        batch = payload.get(list_key)
        if not isinstance(batch, list) or not all(isinstance(entry, dict) for entry in batch):
            raise ValueError(f"malformed {list_key!r} list from {url}")
        raw_total = payload.get("total_count")
        if raw_total is not None:
            if isinstance(raw_total, bool) or not isinstance(raw_total, int) or raw_total < 0:
                raise ValueError(f"malformed total_count from {url}")
            total_count = raw_total
        items.extend(batch)
        if len(batch) < per_page:
            break
        page += 1
    if total_count is not None and len(items) < total_count:
        raise ValueError(f"incomplete pagination for {base_url}: received {len(items)} of {total_count}")
    return items


def _encode_repository(repository: str) -> str:
    repository = _require_non_empty_str(repository, "repository")
    parts = repository.split("/")
    if len(parts) != 2 or not all(parts) or any(part in {".", ".."} for part in parts):
        raise ValueError(f"repository must have 'owner/repo' form, got {repository!r}")
    return f"{urllib.parse.quote(parts[0], safe='')}/{urllib.parse.quote(parts[1], safe='')}"


def _encode_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id or not (run_id.isascii() and run_id.isdigit()):
        raise ValueError(f"run_id must be a non-empty ASCII digit string, got {run_id!r}")
    return run_id


def _match_shard_job_name(name: object) -> tuple[tuple[str, int], str | None] | None:
    if not isinstance(name, str):
        return None
    if name in JOB_NAME_TO_SHARD:
        return JOB_NAME_TO_SHARD[name], None
    if " / " in name:
        caller_prefix, base_name = name.rsplit(" / ", 1)
        if caller_prefix.strip() and base_name in JOB_NAME_TO_SHARD:
            return JOB_NAME_TO_SHARD[base_name], caller_prefix
    return None


def _is_reindexed_carried_forward_job(
    prior_executions: dict[int, dict[str, object]],
    record: dict[str, object],
) -> bool:
    """Detect GitHub Actions `--failed` rerun jobs carried forward with a new job_id and run_attempt.

    When a workflow run is rerun with `--failed`, GitHub Actions synthesizes job records under the
    new attempt number (with new job IDs) for previously-succeeded jobs without re-executing them
    or re-uploading their artifacts. Those carried-forward records preserve the exact `started_at`
    and `completed_at` timestamps of the prior successful execution.
    """
    if not prior_executions:
        return False
    if record.get("status") != "completed" or record.get("conclusion") != "success":
        return False
    started_at = record.get("started_at")
    completed_at = record.get("completed_at")
    if not (isinstance(started_at, str) and started_at and isinstance(completed_at, str) and completed_at):
        return False
    latest_prior = prior_executions[max(prior_executions)]
    return (
        latest_prior.get("status") == "completed"
        and latest_prior.get("conclusion") == "success"
        and latest_prior.get("started_at") == started_at
        and latest_prior.get("completed_at") == completed_at
    )


def _resolve_authoritative_jobs(
    encoded_repo: str,
    encoded_run_id: str,
    max_attempt: int,
    token: str,
) -> dict[tuple[str, int], dict[str, object]]:
    executions: dict[tuple[str, int], dict[int, dict[str, object]]] = {shard: {} for shard in EXPECTED_SHARD_JOBS}
    prefix_seen = False
    expected_caller_prefix: str | None = None
    for queried_attempt in range(1, max_attempt + 1):
        url = (
            f"https://api.github.com/repos/{encoded_repo}/actions/runs/{encoded_run_id}/attempts/{queried_attempt}/jobs"
        )
        jobs = _paginate_github_list(url, "jobs", token)
        seen_in_response: set[tuple[str, int]] = set()
        for job in jobs:
            name = job.get("name")
            matched = _match_shard_job_name(name)
            if matched is None:
                continue
            shard, caller_prefix = matched
            if shard in seen_in_response:
                raise ValueError(f"duplicate job record for {name!r} in attempt {queried_attempt}")
            seen_in_response.add(shard)
            if not prefix_seen:
                expected_caller_prefix = caller_prefix
                prefix_seen = True
            elif caller_prefix != expected_caller_prefix:
                raise ValueError(
                    f"inconsistent caller prefix for {name!r} in attempt {queried_attempt}: "
                    f"expected {expected_caller_prefix!r}, got {caller_prefix!r}"
                )
            job_id = _strict_positive_int(job.get("id"), f"{name}.id")
            raw_attempt = job.get("run_attempt", queried_attempt)
            job_attempt = _strict_positive_int(raw_attempt, f"{name}.run_attempt")
            if job_attempt > queried_attempt:
                raise ValueError(
                    f"job {name!r} in attempt {queried_attempt} reported invalid run_attempt {job_attempt}"
                )
            started_at = job.get("started_at")
            completed_at = job.get("completed_at")
            record = {
                "job_id": job_id,
                "run_attempt": job_attempt,
                "status": job.get("status"),
                "conclusion": job.get("conclusion"),
                "started_at": started_at if isinstance(started_at, str) and started_at else None,
                "completed_at": completed_at if isinstance(completed_at, str) and completed_at else None,
            }
            if job_attempt < queried_attempt:
                # GitHub Actions may carry forward non-rerun jobs from an earlier attempt into a
                # later attempt's job listing; accept only an identical carried-forward record.
                if executions[shard].get(job_attempt) != record:
                    raise ValueError(
                        f"conflicting carried-forward job record for {name!r} in attempt {queried_attempt}"
                    )
            else:
                if job_attempt in executions[shard]:
                    raise ValueError(f"duplicate job record for {name!r} in attempt {job_attempt}")
                if _is_reindexed_carried_forward_job(executions[shard], record):
                    continue
                executions[shard][job_attempt] = record

    authoritative: dict[tuple[str, int], dict[str, object]] = {}
    for shard, job_name in EXPECTED_SHARD_JOBS.items():
        shard_executions = executions[shard]
        if not shard_executions:
            raise ValueError(f"missing job execution for {job_name!r}")
        highest_attempt = max(shard_executions)
        latest = shard_executions[highest_attempt]
        if latest["status"] != "completed" or latest["conclusion"] != "success":
            raise ValueError(
                f"latest job for {job_name!r} in attempt {highest_attempt} did not succeed "
                f"(status={latest['status']!r}, conclusion={latest['conclusion']!r})"
            )
        authoritative[shard] = latest
    return authoritative


def _extract_shard_zip(zip_bytes: bytes, target_dir: Path, shard_key: str) -> None:
    if target_dir.exists():
        raise ValueError(f"destination shard directory already exists: {target_dir}")
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        file_entries: list[tuple[zipfile.ZipInfo, tuple[str, ...]]] = []
        for info in archive.infolist():
            raw_name = info.filename
            if not raw_name or "\\" in raw_name or "\x00" in raw_name:
                raise ValueError(f"unsafe path in shard archive for {shard_key}: {raw_name!r}")
            raw_parts = [part for part in raw_name.split("/") if part]
            posix_path = PurePosixPath(raw_name)
            parts = posix_path.parts
            if (
                raw_name.startswith("/")
                or posix_path.is_absolute()
                or ".." in raw_parts
                or "." in raw_parts
                or ".." in parts
                or (parts and ":" in parts[0])
            ):
                raise ValueError(f"unsafe path in shard archive for {shard_key}: {raw_name!r}")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ValueError(f"symlink entry forbidden in shard archive for {shard_key}: {raw_name!r}")
            if info.is_dir():
                continue
            if not parts:
                raise ValueError(f"empty file path in shard archive for {shard_key}")
            file_entries.append((info, parts))

        if not file_entries:
            raise ValueError(f"empty shard archive for {shard_key}")

        entry_paths = {parts for _, parts in file_entries}
        has_prefixed_shard_json = (shard_key, "shard.json") in entry_paths
        has_flat_shard_json = ("shard.json",) in entry_paths
        if has_prefixed_shard_json and has_flat_shard_json:
            raise ValueError(f"ambiguous shard.json layout in archive for {shard_key}")
        if has_prefixed_shard_json:
            if any(parts[0] != shard_key or len(parts) < 2 for _, parts in file_entries):
                raise ValueError(f"archive for {shard_key} contains files outside {shard_key}/")
            normalized = [(info, Path(*parts[1:])) for info, parts in file_entries]
        elif has_flat_shard_json:
            other_shard_keys = {f"{p}-{i}" for p, i in EXPECTED_SHARD_JOBS}
            if any(parts[0] in other_shard_keys and len(parts) >= 2 for _, parts in file_entries):
                raise ValueError(f"flat archive for {shard_key} contains nested shard directories")
            normalized = [(info, Path(*parts)) for info, parts in file_entries]
        else:
            raise ValueError(f"archive for {shard_key} is missing shard.json")

        seen_rel_paths: set[Path] = set()
        for _, rel_path in normalized:
            if rel_path in seen_rel_paths:
                raise ValueError(f"duplicate file {rel_path} in archive for {shard_key}")
            seen_rel_paths.add(rel_path)

        target_dir.mkdir(parents=True, exist_ok=False)
        resolved_target = target_dir.resolve()
        for info, rel_path in normalized:
            destination = (target_dir / rel_path).resolve()
            if not destination.is_relative_to(resolved_target):
                raise ValueError(f"unsafe extraction target outside {target_dir}: {rel_path}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(info))

    if not (target_dir / "shard.json").is_file():
        raise ValueError(f"extracted shard {shard_key} is missing shard.json")


def fetch_shards(
    *,
    repository: str,
    run_id: str,
    max_attempt: int,
    root: Path,
    token: str | None = None,
) -> dict[str, object]:
    """Resolve authoritative cross-attempt shard jobs and extract their exact verified artifacts."""
    encoded_repo = _encode_repository(repository)
    encoded_run_id = _encode_run_id(run_id)
    max_attempt = _strict_positive_int(max_attempt, "max_attempt")
    resolved_token = os.environ.get("GH_TOKEN", "") if token is None else token
    if not isinstance(resolved_token, str) or not resolved_token.strip():
        raise ValueError("GH_TOKEN environment variable is required for fetch-shards")
    resolved_token = resolved_token.strip()

    if (root / AUTHORITATIVE_MANIFEST_NAME).exists() or any(root.glob("*/shard.json")):
        raise ValueError(f"report directory {root} already contains shard artifacts or manifest")
    for phase, index in EXPECTED_SHARD_JOBS:
        shard_dir = root / f"{phase}-{index}"
        if shard_dir.exists():
            raise ValueError(f"destination shard directory already exists: {shard_dir}")

    authoritative_jobs = _resolve_authoritative_jobs(encoded_repo, encoded_run_id, max_attempt, resolved_token)

    artifacts_url = f"https://api.github.com/repos/{encoded_repo}/actions/runs/{encoded_run_id}/artifacts"
    artifacts = _paginate_github_list(artifacts_url, "artifacts", resolved_token)

    resolved_artifacts: dict[str, dict[str, object]] = {}
    expected_artifact_ids: set[int] = set()
    for (phase, index), job_info in authoritative_jobs.items():
        shard_key = f"{phase}-{index}"
        attempt = int(job_info["run_attempt"])
        expected_name = f"qexp-{attempt}-{phase}-{index}"
        matches = [artifact for artifact in artifacts if artifact.get("name") == expected_name]
        if not matches:
            raise ValueError(f"missing artifact {expected_name!r} for authoritative shard {shard_key}")
        if len(matches) > 1:
            raise ValueError(f"duplicate artifacts ({len(matches)}) matched {expected_name!r}")
        artifact = matches[0]
        if artifact.get("expired", False) is not False:
            raise ValueError(f"artifact {expected_name!r} is expired")
        artifact_id = _strict_positive_int(artifact.get("id"), f"{expected_name}.id")
        if artifact_id in expected_artifact_ids:
            raise ValueError(f"duplicate artifact ID {artifact_id} across authoritative shards")
        raw_digest = artifact.get("digest")
        digest_match = DIGEST_RE.fullmatch(raw_digest) if isinstance(raw_digest, str) else None
        if digest_match is None:
            raise ValueError(f"artifact {expected_name!r} has missing or malformed sha256 digest: {raw_digest!r}")
        expected_hex = digest_match.group(1).lower()
        expected_artifact_ids.add(artifact_id)
        resolved_artifacts[shard_key] = {
            "phase": phase,
            "index": index,
            "run_attempt": attempt,
            "job_id": int(job_info["job_id"]),
            "artifact_id": artifact_id,
            "artifact_name": expected_name,
            "digest": f"sha256:{expected_hex}",
        }

    downloaded_artifact_ids: set[int] = set()
    root.mkdir(parents=True, exist_ok=True)
    for shard_key, meta in resolved_artifacts.items():
        artifact_id = int(meta["artifact_id"])
        download_url = f"https://api.github.com/repos/{encoded_repo}/actions/artifacts/{artifact_id}/zip"
        zip_bytes = _github_download_bytes(download_url, resolved_token)
        actual_hex = hashlib.sha256(zip_bytes).hexdigest()
        expected_digest = str(meta["digest"])
        if f"sha256:{actual_hex}" != expected_digest:
            raise ValueError(
                f"digest mismatch for {meta['artifact_name']!r} (artifact {artifact_id}): "
                f"expected {expected_digest}, got sha256:{actual_hex}"
            )
        _extract_shard_zip(zip_bytes, root / shard_key, shard_key)
        downloaded_artifact_ids.add(artifact_id)

    if downloaded_artifact_ids != expected_artifact_ids or len(downloaded_artifact_ids) != len(EXPECTED_SHARD_JOBS):
        raise ValueError("downloaded artifact ID set does not match authoritative 6-shard map")

    manifest: dict[str, object] = {
        "repository": repository,
        "run_id": run_id,
        "max_attempt": max_attempt,
        "shards": resolved_artifacts,
    }
    _write_json(root / AUTHORITATIVE_MANIFEST_NAME, manifest)
    return manifest


def _load_authoritative_manifest(
    manifest_path: Path,
    *,
    expected_repository: str | None,
    expected_run_id: str | None,
) -> dict[str, object]:
    if not manifest_path.is_file():
        raise ValueError(f"missing authoritative shard manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"invalid authoritative shard manifest: {manifest_path}")
    manifest_repo = _require_non_empty_str(manifest.get("repository"), "manifest.repository")
    manifest_run_id = _require_non_empty_str(manifest.get("run_id"), "manifest.run_id")
    max_attempt = _strict_positive_int(manifest.get("max_attempt"), "manifest.max_attempt")
    if expected_repository is not None and manifest_repo != expected_repository:
        raise ValueError(
            f"authoritative manifest repository {manifest_repo!r} does not match expected {expected_repository!r}"
        )
    if expected_run_id is not None and manifest_run_id != expected_run_id:
        raise ValueError(
            f"authoritative manifest run_id {manifest_run_id!r} does not match expected {expected_run_id!r}"
        )
    shards = manifest.get("shards")
    expected_keys = {f"{phase}-{index}" for phase, index in EXPECTED_SHARD_JOBS}
    if not isinstance(shards, dict) or set(shards.keys()) != expected_keys:
        raise ValueError("authoritative manifest shards do not match expected 6-shard set")
    job_ids: set[int] = set()
    artifact_ids: set[int] = set()
    for phase, index in EXPECTED_SHARD_JOBS:
        shard_key = f"{phase}-{index}"
        entry = shards[shard_key]
        if not isinstance(entry, dict):
            raise ValueError(f"invalid manifest entry for {shard_key}")
        if entry.get("phase") != phase:
            raise ValueError(f"manifest {shard_key}: wrong phase")
        if isinstance(entry.get("index"), bool) or entry.get("index") != index:
            raise ValueError(f"manifest {shard_key}: wrong index")
        attempt = _strict_positive_int(entry.get("run_attempt"), f"manifest.{shard_key}.run_attempt")
        if attempt > max_attempt:
            raise ValueError(f"manifest {shard_key}: run_attempt {attempt} exceeds max_attempt {max_attempt}")
        job_id = _strict_positive_int(entry.get("job_id"), f"manifest.{shard_key}.job_id")
        artifact_id = _strict_positive_int(entry.get("artifact_id"), f"manifest.{shard_key}.artifact_id")
        if entry.get("artifact_name") != f"qexp-{attempt}-{phase}-{index}":
            raise ValueError(f"manifest {shard_key}: wrong artifact_name")
        digest = entry.get("digest")
        if not isinstance(digest, str) or DIGEST_RE.fullmatch(digest) is None:
            raise ValueError(f"manifest {shard_key}: invalid digest")
        job_ids.add(job_id)
        artifact_ids.add(artifact_id)
    if len(job_ids) != len(EXPECTED_SHARD_JOBS) or len(artifact_ids) != len(EXPECTED_SHARD_JOBS):
        raise ValueError("authoritative manifest contains duplicate job or artifact IDs")
    return manifest


def _validate_shard(
    directory: Path,
    phase: str,
    index: int,
    sha: str,
) -> tuple[list[str], float, float, float, dict[str, object]]:
    payload = json.loads((directory / "shard.json").read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{directory}: shard.json must be a JSON object")
    count = PHASE_COUNTS[phase]
    if payload.get("phase") != phase:
        raise ValueError(f"{directory}: wrong phase")
    if isinstance(payload.get("index"), bool) or payload.get("index") != index:
        raise ValueError(f"{directory}: wrong index")
    if isinstance(payload.get("count"), bool) or payload.get("count") != count:
        raise ValueError(f"{directory}: wrong count")
    if payload.get("git_sha") != sha:
        raise ValueError(f"{directory}: wrong git_sha")
    if payload.get("source_sha") != sha:
        raise ValueError(f"{directory}: wrong source_sha")
    provenance: dict[str, object] = {
        "source_sha": sha,
        "repository": _require_non_empty_str(payload.get("repository"), f"{directory}: repository"),
        "run_id": _require_non_empty_str(payload.get("run_id"), f"{directory}: run_id"),
        "run_attempt": _strict_positive_int(payload.get("run_attempt"), f"{directory}: run_attempt"),
        "candidate_tree": _require_non_empty_str(payload.get("candidate_tree"), f"{directory}: candidate_tree"),
        "validation_profile": _require_non_empty_str(
            payload.get("validation_profile"), f"{directory}: validation_profile"
        ),
    }
    result = payload.get("result")
    if not isinstance(result, dict) or result.get("status") != "passed" or result.get("exit_code") != 0:
        raise ValueError(f"{directory}: shard did not pass")
    start, finish = payload.get("started_epoch"), payload.get("finished_epoch")
    duration = result.get("duration_seconds")
    if not all(type(value) in (int, float) and math.isfinite(value) for value in (start, finish, duration)):
        raise ValueError(f"{directory}: invalid timing")
    if start <= 0 or finish < start or duration < 0 or abs(finish - start - duration) > 5:
        raise ValueError(f"{directory}: inconsistent wall/monotonic timing")
    errors = _phase_evidence_errors(phase, directory)
    if errors:
        raise ValueError("; ".join(errors))
    full_paths = sorted(directory.glob("full-collection-*.txt"))
    expected_workers = {"gw0", "gw1"} if phase == "ordinary" else {"main"}
    if {path.stem.removeprefix("full-collection-") for path in full_paths} != expected_workers:
        raise ValueError(f"{directory}: missing or extra collector manifests")
    full = _read_manifest(full_paths[0])
    for path in full_paths[1:]:
        if _read_manifest(path) != full:
            raise ValueError(f"{directory}: collectors disagree")
    for nodeid in full:
        path = nodeid.split("::", 1)[0]
        if not path.startswith("tests/integration/qexp/") or (path == LIFECYCLE_PATH) != (phase == "lifecycle"):
            raise ValueError(f"{directory}: node outside phase: {nodeid}")
    selected = _read_manifest(directory / f"{phase}-collection.txt")
    if selected != select_nodeids(full, index, count):
        raise ValueError(f"{directory}: selected collection does not match complete partition")
    timing = json.loads((directory / f"{phase}-timing.json").read_text(encoding="utf-8"))
    expected_reports = Counter(
        (nodeid, when, "passed") for nodeid in selected for when in ("setup", "call", "teardown")
    )
    actual_reports = Counter((report["nodeid"], report["when"], report["outcome"]) for report in timing["reports"])
    if timing.get("has_skipped") is not False or actual_reports != expected_reports:
        raise ValueError(f"{directory}: missing, duplicate, skipped, or failed test reports")
    return full, float(start), float(finish), float(duration), provenance


def _write_step_summary(
    *,
    sha: str,
    shard_attempts: dict[str, int],
    shard_durations: dict[str, float],
    attempts_used: list[int],
    duration_seconds: float,
    warnings: list[str],
) -> None:
    summary_env = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_env:
        return
    summary_path = Path(summary_env)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["### qexp Shard Evidence Summary", ""]
    if warnings:
        lines.append("> [!WARNING]")
        for message in warnings:
            lines.append(f"> - {message}")
        lines.append("")
    lines.extend(
        [
            "| Shard | Attempt | Duration (s) |",
            "| --- | ---: | ---: |",
        ]
    )
    for phase, index in EXPECTED_SHARD_JOBS:
        shard_key = f"{phase}-{index}"
        lines.append(f"| `{shard_key}` | {shard_attempts[shard_key]} | {shard_durations[shard_key]:.2f} |")
    lines.extend(
        [
            "",
            f"- Source SHA: `{sha}`",
            f"- Attempts used: `{attempts_used}`",
            f"- Cross-shard wall span: `{duration_seconds:.2f}s` (advisory target: `{BUDGET_SECONDS}s`)",
            "",
        ]
    )
    with summary_path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def aggregate(
    root: Path,
    sha: str,
    *,
    repository: str | None = None,
    run_id: str | None = None,
    candidate_tree: str | None = None,
    validation_profile: str | None = None,
    authoritative_manifest: Path | None = None,
    require_authoritative: bool = False,
) -> dict[str, object]:
    """Reject incomplete coverage, failed execution, invalid clocks, or mismatched shard provenance."""
    sha = _require_non_empty_str(sha, "sha")
    if repository is not None:
        repository = _require_non_empty_str(repository, "repository")
    if run_id is not None:
        run_id = _require_non_empty_str(run_id, "run_id")
    if candidate_tree is not None:
        candidate_tree = _require_non_empty_str(candidate_tree, "candidate_tree")
    if validation_profile is not None:
        validation_profile = _require_non_empty_str(validation_profile, "validation_profile")

    manifest_path = (
        authoritative_manifest if authoritative_manifest is not None else (root / AUTHORITATIVE_MANIFEST_NAME)
    )
    manifest: dict[str, object] | None = None
    if require_authoritative or authoritative_manifest is not None or manifest_path.exists():
        manifest = _load_authoritative_manifest(
            manifest_path,
            expected_repository=repository,
            expected_run_id=run_id,
        )

    expected = {f"{phase}-{index}" for phase, count in PHASE_COUNTS.items() for index in range(count)}
    actual = {path.parent.name for path in root.glob("*/shard.json")}
    if actual != expected:
        raise ValueError(f"missing/extra shards: expected {sorted(expected)}, got {sorted(actual)}")

    starts: list[float] = []
    finishes: list[float] = []
    totals: dict[str, int] = {}
    shard_durations: dict[str, float] = {}
    shard_attempts: dict[str, int] = {}
    shared_provenance: dict[str, str] | None = None

    for phase, count in PHASE_COUNTS.items():
        collection: list[str] | None = None
        for index in range(count):
            shard_key = f"{phase}-{index}"
            directory = root / shard_key
            full, start, finish, shard_duration, prov = _validate_shard(directory, phase, index, sha)
            if collection is not None and full != collection:
                raise ValueError(f"{phase}: shards disagree on full collection")
            collection = full

            if repository is not None and prov["repository"] != repository:
                raise ValueError(f"{directory}: repository {prov['repository']!r} != expected {repository!r}")
            if run_id is not None and prov["run_id"] != run_id:
                raise ValueError(f"{directory}: run_id {prov['run_id']!r} != expected {run_id!r}")
            if candidate_tree is not None and prov["candidate_tree"] != candidate_tree:
                raise ValueError(
                    f"{directory}: candidate_tree {prov['candidate_tree']!r} != expected {candidate_tree!r}"
                )
            if validation_profile is not None and prov["validation_profile"] != validation_profile:
                raise ValueError(
                    f"{directory}: validation_profile {prov['validation_profile']!r} != expected {validation_profile!r}"
                )

            if manifest is not None:
                manifest_shards = manifest["shards"]
                assert isinstance(manifest_shards, dict)
                manifest_entry = manifest_shards[shard_key]
                assert isinstance(manifest_entry, dict)
                if prov["repository"] != manifest["repository"]:
                    raise ValueError(f"{directory}: repository does not match authoritative manifest")
                if prov["run_id"] != manifest["run_id"]:
                    raise ValueError(f"{directory}: run_id does not match authoritative manifest")
                if prov["run_attempt"] != manifest_entry["run_attempt"]:
                    raise ValueError(
                        f"{directory}: run_attempt {prov['run_attempt']} != "
                        f"authoritative attempt {manifest_entry['run_attempt']}"
                    )

            invariant_prov = {
                "source_sha": str(prov["source_sha"]),
                "repository": str(prov["repository"]),
                "run_id": str(prov["run_id"]),
                "candidate_tree": str(prov["candidate_tree"]),
                "validation_profile": str(prov["validation_profile"]),
            }
            if shared_provenance is None:
                shared_provenance = invariant_prov
            elif invariant_prov != shared_provenance:
                raise ValueError(f"{directory}: shard provenance disagrees across shards")

            starts.append(start)
            finishes.append(finish)
            shard_durations[shard_key] = shard_duration
            shard_attempts[shard_key] = int(prov["run_attempt"])
        assert collection is not None
        totals[phase] = len(collection)

    assert shared_provenance is not None
    duration_seconds = max(finishes) - min(starts)
    attempts_used = sorted(set(shard_attempts.values()))
    mixed_attempts = len(attempts_used) > 1
    warnings: list[str] = []
    if mixed_attempts:
        warnings.append(
            f"Mixed shard attempts {attempts_used}: global cross-shard wall span "
            f"({duration_seconds:.2f}s) is non-comparable across rerun attempts."
        )
    if duration_seconds > BUDGET_SECONDS:
        warnings.append(
            f"Cross-shard qexp wall span {duration_seconds:.2f}s exceeds {BUDGET_SECONDS}s advisory budget."
        )
    wall_time_warning = bool(warnings)
    _write_step_summary(
        sha=sha,
        shard_attempts=shard_attempts,
        shard_durations=shard_durations,
        attempts_used=attempts_used,
        duration_seconds=duration_seconds,
        warnings=warnings,
    )
    return {
        "status": "passed",
        "git_sha": sha,
        "source_sha": sha,
        "repository": shared_provenance["repository"],
        "run_id": shared_provenance["run_id"],
        "candidate_tree": shared_provenance["candidate_tree"],
        "validation_profile": shared_provenance["validation_profile"],
        "attempts_used": attempts_used,
        "mixed_attempts": mixed_attempts,
        "duration_seconds": duration_seconds,
        "budget_seconds": BUDGET_SECONDS,
        "shard_durations": shard_durations,
        "shard_attempts": shard_attempts,
        "wall_time_warning": wall_time_warning,
        "warnings": warnings,
        "case_counts": totals,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--phase", choices=tuple(PHASE_COUNTS), required=True)
    run_parser.add_argument("--index", type=int, required=True)
    run_parser.add_argument("--sha", required=True)
    run_parser.add_argument("--report-dir", type=Path, default=Path("qexp-shard-reports"))
    run_parser.add_argument("--repository", default=None)
    run_parser.add_argument("--run-id", default=None)
    run_parser.add_argument("--run-attempt", type=int, default=None)
    run_parser.add_argument("--candidate-tree", default=None)
    run_parser.add_argument("--validation-profile", default="release")

    fetch_parser = subparsers.add_parser("fetch-shards")
    fetch_parser.add_argument("--repository", required=True)
    fetch_parser.add_argument("--run-id", required=True)
    fetch_parser.add_argument("--max-attempt", type=int, required=True)
    fetch_parser.add_argument("--report-dir", type=Path, default=Path("qexp-shard-reports"))

    aggregate_parser = subparsers.add_parser("aggregate")
    aggregate_parser.add_argument("--sha", required=True)
    aggregate_parser.add_argument("--report-dir", type=Path, default=Path("qexp-shard-reports"))
    aggregate_parser.add_argument("--repository", default=None)
    aggregate_parser.add_argument("--run-id", default=None)
    aggregate_parser.add_argument("--candidate-tree", default=None)
    aggregate_parser.add_argument("--validation-profile", default=None)
    aggregate_parser.add_argument("--authoritative-manifest", type=Path, default=None)
    aggregate_parser.add_argument("--require-authoritative", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.operation == "fetch-shards":
        try:
            manifest = fetch_shards(
                repository=args.repository,
                run_id=args.run_id,
                max_attempt=args.max_attempt,
                root=args.report_dir,
            )
        except (ValueError, RuntimeError, OSError, KeyError, TypeError, zipfile.BadZipFile) as exc:
            print(f"fetch-shards failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(manifest, indent=2))
        return 0

    try:
        if args.operation == "run":
            repository = (
                args.repository if args.repository is not None else (os.environ.get("GITHUB_REPOSITORY") or "local")
            )
            run_id = args.run_id if args.run_id is not None else (os.environ.get("GITHUB_RUN_ID") or "local")
            run_attempt = (
                args.run_attempt if args.run_attempt is not None else int(os.environ.get("GITHUB_RUN_ATTEMPT") or "1")
            )
            return run_shard(
                args.phase,
                args.index,
                args.report_dir,
                args.sha,
                repository=repository,
                run_id=run_id,
                run_attempt=run_attempt,
                candidate_tree=args.candidate_tree,
                validation_profile=args.validation_profile,
            )
        summary = aggregate(
            args.report_dir,
            args.sha,
            repository=args.repository,
            run_id=args.run_id,
            candidate_tree=args.candidate_tree,
            validation_profile=args.validation_profile,
            authoritative_manifest=args.authoritative_manifest,
            require_authoritative=args.require_authoritative,
        )
    except (ValueError, OSError, KeyError, TypeError) as exc:
        summary = {"status": "failed", "error": str(exc), "git_sha": args.sha}
    args.report_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.report_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
