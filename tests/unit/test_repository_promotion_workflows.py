from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _workflow(name: str) -> str:
    return (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")


def test_feature_promotion_preflights_stripped_candidate_before_advancing_dev() -> None:
    governance = _workflow("repository-governance.yml")
    preflight = _workflow("preflight.yml")

    assert "workflow_call:" in preflight
    assert "strip_dev_state:" in preflight
    assert "if: inputs.strip_dev_state" in preflight
    assert "run: rm -rf .dev" in preflight

    preflight_job = governance.index("preflight-feature-promotion:")
    advance_step = governance.index("- name: Advance dev with squash commit")
    assert preflight_job < advance_step
    assert "uses: ./.github/workflows/preflight.yml" in governance[preflight_job:advance_step]
    assert "strip_dev_state: true" in governance[preflight_job:advance_step]
    assert "gh workflow run preflight.yml" not in governance


def test_promoted_commit_is_attested_and_dev_verifies_exact_provenance() -> None:
    governance = _workflow("repository-governance.yml")
    preflight = _workflow("preflight.yml")

    assert "id-token: write" in governance
    assert "attestations: write" in governance
    assert "uses: actions/attest@v4" in governance
    assert "Promotion-source: %s" in governance
    assert "Promotion-run: %s" in governance
    assert "Promotion-attempt: %s" in governance
    assert "Promotion-provenance: github-attestation-v1" in governance
    assert governance.index("- name: Attest exact promotion commit") < governance.index(
        "- name: Advance dev with squash commit"
    )

    assert "Trusted promotion provenance" in preflight
    assert "github.ref == 'refs/heads/dev'" in preflight
    assert 'signer_workflow="$GITHUB_REPOSITORY/.github/workflows/repository-governance.yml"' in preflight
    for option in (
        "--signer-workflow",
        "--signer-digest",
        "--source-digest",
        "--source-ref",
        "--deny-self-hosted-runners",
    ):
        assert option in preflight
    assert "needs.promotion-provenance.outputs.attested != 'true'" in preflight

    jobs = yaml.safe_load(governance)["jobs"]
    assert jobs["preflight-feature-promotion"]["permissions"]["attestations"] == "read"
    assert jobs["preflight-dev-release"]["permissions"]["attestations"] == "read"


def test_promotion_provenance_helper_is_owner_protected() -> None:
    governance = _workflow("repository-governance.yml")
    codeowners = (ROOT / ".github/CODEOWNERS").read_text(encoding="utf-8")

    assert "scripts/ci/promotion_provenance\\.py" in governance
    assert "path === 'scripts/ci/promotion_provenance.py'" in governance
    assert "/scripts/ci/promotion_provenance.py @kzhoa" in codeowners


def test_release_commit_gate_is_owner_protected() -> None:
    governance = _workflow("repository-governance.yml")

    assert "scripts/checks/check_release_commit\\.py" in governance
    assert "path === 'scripts/checks/check_release_commit.py'" in governance


def test_dev_release_runs_release_preflight_and_fast_forwards_exact_validated_sha() -> None:
    governance = _workflow("repository-governance.yml")
    assert "preflight-dev-release:" in governance
    assert "uses: ./.github/workflows/preflight.yml" in governance
    assert "profile: release" in governance
    assert 'if [[ "$dev_sha" != "$EXPECTED_DEV_SHA" ]]' in governance
    assert 'git merge-base --is-ancestor "$main_sha" "$dev_sha"' in governance
    assert 'git push origin "$dev_sha:refs/heads/main"' in governance
    assert "--force" not in governance


def test_dev_preflight_selects_distinct_feature_and_release_profiles() -> None:
    preflight = _workflow("preflight.yml")

    assert "check_release_commit.py classify" in preflight
    assert "feature-preflight" in preflight
    assert "release-preflight" in preflight
    assert "Release preflight (Python 3.13)" in preflight
    assert "--profile" in preflight
    assert "--release-base" in preflight
    assert "--release-head" in preflight
    assert "--release-actor" in preflight


def test_preflight_wires_cross_attempt_shard_provenance_and_exact_fetch() -> None:
    preflight_doc = yaml.safe_load(_workflow("preflight.yml"))
    jobs = preflight_doc["jobs"]

    shard_steps = jobs["qexp-shards"]["steps"]
    run_shard = next(step for step in shard_steps if step.get("name") == "Run complete phase shard")
    assert run_shard["env"]["VALIDATION_PROFILE"] == "${{ needs.classify_profile.outputs.profile }}"
    assert run_shard["env"]["EXPECTED_CANDIDATE_TREE"] == "${{ needs.classify_profile.outputs.candidate_tree }}"
    for flag in (
        '--phase "$SHARD_PHASE"',
        '--index "$SHARD_INDEX"',
        '--sha "$SOURCE_SHA"',
        '--repository "$GITHUB_REPOSITORY"',
        '--run-id "$GITHUB_RUN_ID"',
        '--run-attempt "$GITHUB_RUN_ATTEMPT"',
        '--candidate-tree "$EXPECTED_CANDIDATE_TREE"',
        '--validation-profile "$VALIDATION_PROFILE"',
    ):
        assert flag in run_shard["run"]

    aggregate_steps = jobs["qexp-aggregate"]["steps"]
    assert not any(str(step.get("uses", "")).startswith("actions/download-artifact@") for step in aggregate_steps)
    fetch_step = next(
        step for step in aggregate_steps if step.get("name") == "Fetch authoritative shard evidence across attempts"
    )
    assert fetch_step["env"]["GH_TOKEN"] == "${{ github.token }}"
    for flag in (
        "scripts.ci.qexp_shards fetch-shards",
        '--repository "$GITHUB_REPOSITORY"',
        '--run-id "$GITHUB_RUN_ID"',
        '--max-attempt "$GITHUB_RUN_ATTEMPT"',
        "--report-dir qexp-shard-reports",
    ):
        assert flag in fetch_step["run"]

    aggregate_step = next(
        step for step in aggregate_steps if step.get("name") == "Verify exact full coverage and shard provenance"
    )
    for flag in (
        'scripts.ci.qexp_shards aggregate --sha "$SOURCE_SHA"',
        '--repository "$GITHUB_REPOSITORY"',
        '--run-id "$GITHUB_RUN_ID"',
        '--candidate-tree "$EXPECTED_CANDIDATE_TREE"',
        '--validation-profile "$VALIDATION_PROFILE"',
        "--require-authoritative",
        "--report-dir qexp-shard-reports",
    ):
        assert flag in aggregate_step["run"]


def test_feature_promotion_wires_closed_loop_classification_outputs_and_tree_verification() -> None:
    preflight_doc = yaml.safe_load(_workflow("preflight.yml"))
    governance_doc = yaml.safe_load(_workflow("repository-governance.yml"))

    workflow_call = preflight_doc[True]["workflow_call"]
    assert workflow_call["inputs"]["classify_base_ref"]["default"] == ""
    assert workflow_call["outputs"]["base_dev_sha"]["value"] == "${{ jobs.classify_profile.outputs.base_dev_sha }}"
    assert workflow_call["outputs"]["candidate_tree"]["value"] == "${{ jobs.classify_profile.outputs.candidate_tree }}"
    assert (
        workflow_call["outputs"]["run_qexp_shards"]["value"] == "${{ jobs.classify_profile.outputs.run_qexp_shards }}"
    )

    preflight_jobs = preflight_doc["jobs"]
    for job_name in ("preflight-static", "preflight-qexp-unit", "preflight-qexp-rep", "preflight-core", "qexp-shards"):
        steps = preflight_jobs[job_name]["steps"]
        strip_index = next(
            idx
            for idx, step in enumerate(steps)
            if step.get("if") == "inputs.strip_dev_state" and step.get("run") == "rm -rf .dev"
        )
        verify_index = next(
            idx
            for idx, step in enumerate(steps)
            if 'scripts.ci.path_classifier verify-tree --expected-tree "$EXPECTED_CANDIDATE_TREE"'
            in step.get("run", "")
        )
        assert strip_index < verify_index

    static_checkout = preflight_jobs["preflight-static"]["steps"][0]
    assert static_checkout.get("uses", "").startswith("actions/checkout@")
    assert static_checkout.get("with", {}).get("fetch-depth") == 0

    assert "promotion-provenance" in preflight_jobs["release-preflight"]["needs"]

    run_preflight_step = next(
        step
        for step in preflight_jobs["preflight-core"]["steps"]
        if step.get("name") == "Run shared preflight core-ml lane in CI tox shell"
    )
    assert (
        run_preflight_step["env"]["RUN_LIVE_PROGRESS_SLOW"]
        == "${{ needs.classify_profile.outputs.run_live_progress_slow }}"
    )
    assert "--include-live-progress-slow" in run_preflight_step["run"]

    gov_jobs = governance_doc["jobs"]
    assert gov_jobs["preflight-feature-promotion"]["with"] == {
        "profile": "feature",
        "strip_dev_state": True,
        "classify_base_ref": "origin/dev",
    }
    prepare_step = next(
        step for step in gov_jobs["promote-feature"]["steps"] if step.get("name") == "Prepare promotion"
    )
    assert (
        prepare_step["env"]["VALIDATED_BASE_DEV_SHA"] == "${{ needs.preflight-feature-promotion.outputs.base_dev_sha }}"
    )
    assert (
        prepare_step["env"]["VALIDATED_CANDIDATE_TREE"]
        == "${{ needs.preflight-feature-promotion.outputs.candidate_tree }}"
    )
    assert '[[ "$dev_sha" != "$VALIDATED_BASE_DEV_SHA" ]]' in prepare_step["run"]
    assert '[[ "$tree_sha" != "$VALIDATED_CANDIDATE_TREE" ]]' in prepare_step["run"]


def test_select_evidence_skips_when_reuse_disabled_without_cascade_skipping_downstream_jobs() -> None:
    jobs = yaml.safe_load(_workflow("preflight.yml"))["jobs"]
    assert jobs["select-evidence"]["if"] == "inputs.reuse_existing"

    downstream_of_evidence = [
        name
        for name, job in jobs.items()
        if "select-evidence" in ([job["needs"]] if isinstance(job.get("needs"), str) else job.get("needs", []))
    ]
    assert set(downstream_of_evidence) == {
        "preflight-static",
        "preflight-qexp-unit",
        "preflight-qexp-rep",
        "preflight-core",
        "qexp-shards",
        "qexp-aggregate",
        "feature-preflight",
        "release-preflight",
        "gate-result",
    }
    for name in downstream_of_evidence:
        condition = jobs[name].get("if", "")
        assert "always()" in condition, f"{name} depends on conditional select-evidence and must use always()"
        if name != "gate-result":
            assert "!inputs.reuse_existing && needs.select-evidence.result == 'skipped'" in condition


def test_pull_request_target_keeps_protected_path_checks_inline_without_checkout() -> None:
    inspect_job = yaml.safe_load(_workflow("repository-governance.yml"))["jobs"]["inspect-pull-request"]
    assert inspect_job["if"] == "github.event_name == 'pull_request_target'"
    assert not any(str(step.get("uses", "")).startswith("actions/checkout@") for step in inspect_job["steps"])


def test_publish_rejects_tags_that_are_not_reachable_from_main() -> None:
    publish = _workflow("publish.yml")

    assert "fetch-depth: 0" in publish
    assert 'tag_commit="$(git rev-parse "${GITHUB_SHA}^{commit}")"' in publish
    assert 'git merge-base --is-ancestor "$tag_commit" origin/main' in publish


def test_owner_credential_is_confined_to_gated_promotion_jobs() -> None:
    jobs = yaml.safe_load(_workflow("repository-governance.yml"))["jobs"]
    expected_gates = {
        "promote-feature": {"validate-push", "preflight-feature-promotion"},
        "promote-dev-to-main": {"validate-release-request", "preflight-dev-release"},
    }
    for name, job in jobs.items():
        if name not in expected_gates:
            assert "OWNER_PROMOTION_TOKEN" not in str(job)
            continue
        assert set(job["needs"]) == expected_gates[name]
        assert job["permissions"]["contents"] == "read"
        steps = job["steps"]
        verify, checkout = steps[:2]
        assert verify["env"]["GH_TOKEN"] == "${{ secrets.OWNER_PROMOTION_TOKEN }}"
        assert "gh api user --jq .login" in verify["run"]
        assert checkout["uses"].startswith("actions/checkout@")
        assert checkout["with"]["token"] == "${{ secrets.OWNER_PROMOTION_TOKEN }}"
        assert "workflow token cannot" not in str(job)
