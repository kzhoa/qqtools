"""Execute promotion credential guards without network access or real secrets."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("job_name", ["promote-feature", "promote-dev-to-main"])
@pytest.mark.parametrize(
    ("actor", "rerunner", "token", "login", "api_status", "expected_success", "calls_api"),
    [
        ("kzhoa", "kzhoa", "test-only", "kzhoa", 0, True, True),
        ("other", "kzhoa", "test-only", "kzhoa", 0, False, False),
        ("kzhoa", "other", "test-only", "kzhoa", 0, False, False),
        ("kzhoa", "kzhoa", "", "kzhoa", 0, False, False),
        ("kzhoa", "kzhoa", "test-only", "other", 0, False, True),
        ("kzhoa", "kzhoa", "test-only", "", 1, False, True),
        ("kzhoa", "kzhoa", "test-only", "kzhoa", 1, False, True),
    ],
)
def test_promotion_guard(
    tmp_path: Path,
    job_name: str,
    actor: str,
    rerunner: str,
    token: str,
    login: str,
    api_status: int,
    expected_success: bool,
    calls_api: bool,
) -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows/repository-governance.yml").read_text())["jobs"]
    guard = jobs[job_name]["steps"][0]["run"]
    gh = tmp_path / "gh"
    gh.write_text(
        "#!/bin/bash\n"
        '[[ "$*" == "api user --jq .login" ]] || exit 99\n'
        'touch "$API_MARKER"\n'
        'printf "%s\\n" "$API_LOGIN"\n'
        'exit "$API_STATUS"\n'
    )
    gh.chmod(0o755)
    marker = tmp_path / "api-called"
    result = subprocess.run(
        ["bash", "-c", guard],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "GH_TOKEN": token,
            "REQUEST_ACTOR": actor,
            "TRIGGERING_ACTOR": rerunner,
            "API_LOGIN": login,
            "API_STATUS": str(api_status),
            "API_MARKER": str(marker),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) is expected_success, result.stdout + result.stderr
    assert marker.exists() is calls_api
    assert "test-only" not in result.stdout + result.stderr


@pytest.mark.parametrize("state", ["ready", "advanced", "diverged", "already-promoted"])
def test_release_push_preserves_validated_sha_and_ancestry(tmp_path: Path, state: str) -> None:
    """Run the actual release shell against a local bare remote, including workflow edits."""
    jobs = yaml.safe_load((ROOT / ".github/workflows/repository-governance.yml").read_text())["jobs"]
    script = jobs["promote-dev-to-main"]["steps"][-1]["run"]
    remote = tmp_path / "remote.git"
    repo = tmp_path / "checkout"

    def git(*args: str, cwd: Path = tmp_path) -> str:
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "--bare", str(remote))
    git("init", "-b", "main", str(repo))
    git("config", "user.name", "Test", cwd=repo)
    git("config", "user.email", "test@example.invalid", cwd=repo)
    git("commit", "--allow-empty", "-m", "base", cwd=repo)
    base = git("rev-parse", "HEAD", cwd=repo)
    git("remote", "add", "origin", str(remote), cwd=repo)
    git("push", "origin", "main", cwd=repo)
    git("switch", "-c", "dev", cwd=repo)
    workflow = repo / ".github/workflows/example.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text("name: updated\n")
    git("add", ".", cwd=repo)
    git("commit", "-m", "approved workflow change", cwd=repo)
    validated = git("rev-parse", "HEAD", cwd=repo)
    if state == "advanced":
        git("commit", "--allow-empty", "-m", "new dev change", cwd=repo)
    git("push", "origin", "dev", cwd=repo)
    if state == "diverged":
        git("switch", "main", cwd=repo)
        git("commit", "--allow-empty", "-m", "divergent main", cwd=repo)
        git("push", "origin", "main", cwd=repo)
    elif state == "already-promoted":
        git("push", "origin", "dev:main", cwd=repo)
    before = git("rev-parse", "refs/heads/main", cwd=remote)
    result = subprocess.run(
        ["bash", "-c", script],
        cwd=repo,
        env={**os.environ, "EXPECTED_DEV_SHA": validated},
        capture_output=True,
        text=True,
        check=False,
    )
    after = git("rev-parse", "refs/heads/main", cwd=remote)
    if state in {"ready", "already-promoted"}:
        assert result.returncode == 0, result.stdout + result.stderr
        assert after == validated
        assert after != base
    else:
        assert result.returncode != 0
        assert after == before


def _setup_promotion_repo(
    tmp_path: Path, *, touch_path: str = "feature.txt", with_dev_state: bool = True
) -> dict[str, object]:
    remote = tmp_path / "remote.git"
    repo = tmp_path / "checkout"

    def git(*args: str, cwd: Path = tmp_path) -> str:
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "--bare", str(remote))
    git("init", "-b", "dev", str(repo))
    git("config", "user.name", "Test", cwd=repo)
    git("config", "user.email", "test@example.invalid", cwd=repo)
    for rel in (".gitignore", "scripts/ci/promotion_provenance.py", "scripts/ci/path_classifier.py"):
        dest = repo / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
    (repo / "base.txt").write_text("base\n", encoding="utf-8")
    git("add", ".", cwd=repo)
    git("commit", "-m", "base", cwd=repo)
    parent = git("rev-parse", "HEAD", cwd=repo)
    git("remote", "add", "origin", str(remote), cwd=repo)
    git("push", "origin", "dev", cwd=repo)

    git("switch", "-c", "feat/example", cwd=repo)
    target = repo / touch_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("feature\n", encoding="utf-8")
    if with_dev_state:
        dev_note = repo / ".dev/work-item.md"
        dev_note.parent.mkdir(parents=True, exist_ok=True)
        dev_note.write_text("disposable state\n", encoding="utf-8")
    git("add", ".", cwd=repo)
    git("commit", "-m", "promote: feature", cwd=repo)
    source = git("rev-parse", "HEAD", cwd=repo)
    return {"remote": remote, "repo": repo, "parent": parent, "source": source, "git": git}


def _run_classify_profile_shell(
    repo: Path,
    tmp_path: Path,
    *,
    requested_profile: str,
    head_ref: str,
    classify_base_ref: str = "",
    strip_dev_state: str = "false",
    event_name: str = "push",
    github_ref: str = "refs/heads/feat/example",
    event_before: str = "",
) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    jobs = yaml.safe_load((ROOT / ".github/workflows/preflight.yml").read_text(encoding="utf-8"))["jobs"]
    classify_step = next(step for step in jobs["classify_profile"]["steps"] if step.get("id") == "classify")
    out_file = tmp_path / f"classify-output-{os.urandom(4).hex()}"
    out_file.touch()
    result = subprocess.run(
        ["bash", "-c", classify_step["run"]],
        cwd=repo,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT),
            "REQUESTED_PROFILE": requested_profile,
            "CLASSIFY_BASE_REF": classify_base_ref,
            "STRIP_DEV_STATE": strip_dev_state,
            "EVENT_NAME": event_name,
            "GITHUB_REF": github_ref,
            "EVENT_BEFORE": event_before,
            "HEAD_REF": head_ref,
            "GITHUB_OUTPUT": str(out_file),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    outputs = dict(line.split("=", 1) for line in out_file.read_text(encoding="utf-8").splitlines() if "=" in line)
    return result, outputs


def test_prepare_promotion_builds_attested_subject_for_exact_squash_commit(tmp_path: Path) -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows/repository-governance.yml").read_text(encoding="utf-8"))["jobs"]
    prepare = next(step for step in jobs["promote-feature"]["steps"] if step["name"] == "Prepare promotion")
    ctx = _setup_promotion_repo(tmp_path, with_dev_state=True)
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    parent: str = ctx["parent"]  # type: ignore[assignment]
    source: str = ctx["source"]  # type: ignore[assignment]
    git = ctx["git"]  # type: ignore[assignment]

    classify_res, classified = _run_classify_profile_shell(
        repo,
        tmp_path,
        requested_profile="feature",
        classify_base_ref="origin/dev",
        strip_dev_state="true",
        head_ref=source,
    )
    assert classify_res.returncode == 0, classify_res.stdout + classify_res.stderr
    assert classified["profile"] == "feature"
    assert classified["base_dev_sha"] == parent
    assert classified["run_qexp_shards"] == "false"
    assert classified["run_live_progress_slow"] == "false"
    # Candidate tree must differ from unstripped HEAD^{tree} because .dev/** was stripped.
    assert classified["candidate_tree"] != git("rev-parse", f"{source}^{{tree}}", cwd=repo)

    output = tmp_path / "github-output"
    provenance = tmp_path / "qqtools-promotion-provenance.json"

    result = subprocess.run(
        ["bash", "-c", prepare["run"]],
        cwd=repo,
        env={
            **os.environ,
            "BRANCH": "feat/example",
            "ACTOR": "kzhoa",
            "HEAD_MESSAGE": "promote: feature",
            "SOURCE_SHA": source,
            "PROMOTION_RUN": "123",
            "PROMOTION_ATTEMPT": "1",
            "REPOSITORY": "kzhoa/qqtools",
            "PROVENANCE_PATH": str(provenance),
            "VALIDATED_BASE_DEV_SHA": classified["base_dev_sha"],
            "VALIDATED_CANDIDATE_TREE": classified["candidate_tree"],
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    values = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    promoted = values["commit_sha"]
    subject = json.loads(provenance.read_text(encoding="utf-8"))
    assert subject["target_commit"] == promoted
    assert subject["target_parent"] == parent
    assert subject["target_tree"] == classified["candidate_tree"]
    assert subject["target_tree"] == git("rev-parse", f"{promoted}^{{tree}}", cwd=repo)
    assert subject["source_commit"] == source
    assert subject["source_ref"] == "refs/heads/feat/example"


@pytest.mark.parametrize(
    "tamper_mode",
    [
        "dev_advanced",
        "tree_mismatch",
        "worktree_tampered",
        "empty_base_dev_sha",
        "malformed_base_dev_sha",
        "empty_candidate_tree",
        "malformed_candidate_tree",
    ],
)
def test_prepare_promotion_fails_closed_on_base_dev_or_candidate_tree_mismatch(
    tmp_path: Path,
    tamper_mode: str,
) -> None:
    """Acceptance Matrix #19: Block promotion if origin/dev or squash tree differs from validated outputs."""
    jobs = yaml.safe_load((ROOT / ".github/workflows/repository-governance.yml").read_text(encoding="utf-8"))["jobs"]
    prepare = next(step for step in jobs["promote-feature"]["steps"] if step["name"] == "Prepare promotion")
    ctx = _setup_promotion_repo(tmp_path, with_dev_state=True)
    remote: Path = ctx["remote"]  # type: ignore[assignment]
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    source: str = ctx["source"]  # type: ignore[assignment]
    git = ctx["git"]  # type: ignore[assignment]

    classify_res, classified = _run_classify_profile_shell(
        repo,
        tmp_path,
        requested_profile="feature",
        classify_base_ref="origin/dev",
        strip_dev_state="true",
        head_ref=source,
    )
    assert classify_res.returncode == 0, classify_res.stdout + classify_res.stderr

    validated_base = classified["base_dev_sha"]
    validated_tree = classified["candidate_tree"]

    if tamper_mode == "dev_advanced":
        other = tmp_path / "other-dev-push"
        git("clone", "-b", "dev", str(remote), str(other))
        git("config", "user.name", "Test", cwd=other)
        git("config", "user.email", "test@example.invalid", cwd=other)
        (other / "concurrent.txt").write_text("concurrent\n", encoding="utf-8")
        git("add", ".", cwd=other)
        git("commit", "-m", "concurrent dev commit", cwd=other)
        git("push", "origin", "dev", cwd=other)
    elif tamper_mode == "tree_mismatch":
        validated_tree = "f" * 40 if validated_tree != "f" * 40 else "e" * 40
    elif tamper_mode == "worktree_tampered":
        (repo / "unvalidated.txt").write_text("sneaky\n", encoding="utf-8")
    elif tamper_mode == "empty_base_dev_sha":
        validated_base = ""
    elif tamper_mode == "malformed_base_dev_sha":
        validated_base = "not-a-40-hex-sha"
    elif tamper_mode == "empty_candidate_tree":
        validated_tree = ""
    elif tamper_mode == "malformed_candidate_tree":
        validated_tree = "ABCDEF"

    output = tmp_path / "github-output"
    provenance = tmp_path / "qqtools-promotion-provenance.json"
    result = subprocess.run(
        ["bash", "-c", prepare["run"]],
        cwd=repo,
        env={
            **os.environ,
            "BRANCH": "feat/example",
            "ACTOR": "kzhoa",
            "HEAD_MESSAGE": "promote: feature",
            "SOURCE_SHA": source,
            "PROMOTION_RUN": "123",
            "PROMOTION_ATTEMPT": "1",
            "REPOSITORY": "kzhoa/qqtools",
            "PROVENANCE_PATH": str(provenance),
            "VALIDATED_BASE_DEV_SHA": validated_base,
            "VALIDATED_CANDIDATE_TREE": validated_tree,
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert not provenance.exists()
    assert not output.exists() or output.read_text(encoding="utf-8") == ""


@pytest.mark.parametrize(
    ("touch_path", "expected_shards", "expected_live_slow"),
    [
        ("docs/notes.md", "false", "false"),
        ("src/qqtools/plugins/qexp/runner.py", "true", "false"),
        ("src/qqtools/qexp/shim.py", "true", "false"),
        ("src/qqtools/plugins/qpipeline/progress.py", "false", "true"),
        ("tests/fixtures/qexp_progress_qpipeline.py", "true", "true"),
    ],
)
def test_classify_profile_shell_detects_qexp_and_live_progress_paths_and_verifies_stripped_worktree(
    tmp_path: Path,
    touch_path: str,
    expected_shards: str,
    expected_live_slow: str,
) -> None:
    ctx = _setup_promotion_repo(tmp_path, touch_path=touch_path, with_dev_state=True)
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    source: str = ctx["source"]  # type: ignore[assignment]

    res, outputs = _run_classify_profile_shell(
        repo,
        tmp_path,
        requested_profile="feature",
        classify_base_ref="origin/dev",
        strip_dev_state="true",
        head_ref=source,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert outputs["profile"] == "feature"
    assert outputs["run_qexp_shards"] == expected_shards
    assert outputs["run_live_progress_slow"] == expected_live_slow

    jobs = yaml.safe_load((ROOT / ".github/workflows/preflight.yml").read_text(encoding="utf-8"))["jobs"]
    verify_cmd = next(
        step["run"]
        for step in jobs["qexp-shards"]["steps"]
        if step.get("name") == "Verify stripped candidate tree matches classification"
    )
    # Without stripping .dev on disk first, verify-tree must fail closed!
    unstripped_verify = subprocess.run(
        ["bash", "-c", verify_cmd],
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(ROOT), "EXPECTED_CANDIDATE_TREE": outputs["candidate_tree"]},
        capture_output=True,
        text=True,
        check=False,
    )
    assert unstripped_verify.returncode != 0

    shutil.rmtree(repo / ".dev")
    stripped_verify = subprocess.run(
        ["bash", "-c", verify_cmd],
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(ROOT), "EXPECTED_CANDIDATE_TREE": outputs["candidate_tree"]},
        capture_output=True,
        text=True,
        check=False,
    )
    assert stripped_verify.returncode == 0, stripped_verify.stdout + stripped_verify.stderr


def test_classify_profile_shell_handles_release_and_standalone_dispatch_and_diverged_dev(tmp_path: Path) -> None:
    ctx = _setup_promotion_repo(tmp_path, touch_path="docs/notes.md", with_dev_state=False)
    remote: Path = ctx["remote"]  # type: ignore[assignment]
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    source: str = ctx["source"]  # type: ignore[assignment]
    git = ctx["git"]  # type: ignore[assignment]
    expected_tree = git("rev-parse", f"{source}^{{tree}}", cwd=repo)

    rel_res, rel_out = _run_classify_profile_shell(
        repo,
        tmp_path,
        requested_profile="release",
        head_ref=source,
        event_name="workflow_dispatch",
        github_ref="refs/heads/dev",
    )
    assert rel_res.returncode == 0, rel_res.stdout + rel_res.stderr
    assert rel_out["profile"] == "release"
    assert rel_out["base_dev_sha"] == ""
    assert rel_out["candidate_tree"] == expected_tree
    assert rel_out["run_qexp_shards"] == "true"
    assert rel_out["run_live_progress_slow"] == "false"

    disp_res, disp_out = _run_classify_profile_shell(
        repo,
        tmp_path,
        requested_profile="auto",
        head_ref=source,
        event_name="workflow_dispatch",
        github_ref="refs/heads/dev",
    )
    assert disp_res.returncode == 0, disp_res.stdout + disp_res.stderr
    assert disp_out["profile"] == "feature"
    assert disp_out["base_dev_sha"] == ""
    assert disp_out["candidate_tree"] == expected_tree
    assert disp_out["run_qexp_shards"] == "false"
    assert disp_out["run_live_progress_slow"] == "false"

    # Advance origin/dev independently so feat/example is no longer an ancestor descendant of origin/dev.
    other = tmp_path / "diverged-dev"
    git("clone", "-b", "dev", str(remote), str(other))
    git("config", "user.name", "Test", cwd=other)
    git("config", "user.email", "test@example.invalid", cwd=other)
    (other / "dev-only.txt").write_text("diverged\n", encoding="utf-8")
    git("add", ".", cwd=other)
    git("commit", "-m", "dev moved ahead", cwd=other)
    git("push", "origin", "dev", cwd=other)

    div_res, _ = _run_classify_profile_shell(
        repo,
        tmp_path,
        requested_profile="feature",
        classify_base_ref="origin/dev",
        strip_dev_state="true",
        head_ref=source,
    )
    assert div_res.returncode != 0


def test_classify_profile_shell_auto_classifies_dev_feature_and_release_pushes(tmp_path: Path) -> None:
    ctx = _setup_promotion_repo(tmp_path, touch_path="docs/notes.md", with_dev_state=False)
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    git = ctx["git"]  # type: ignore[assignment]

    git("switch", "dev", cwd=repo)
    for rel in (
        "scripts/checks/check_release_commit.py",
        "scripts/checks/check_compatibility_registry.py",
        "src/qqtools/version.py",
    ):
        dest = repo / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
    (repo / "CHANGELOG.md").write_text("# Changelog\n\n## Unreleased\n\n- pending\n", encoding="utf-8")
    git("add", ".", cwd=repo)
    git("commit", "-m", "seed dev metadata helpers", cwd=repo)
    dev_base = git("rev-parse", "HEAD", cwd=repo)

    (repo / "src/feature_mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    git("add", ".", cwd=repo)
    git("commit", "-m", "feature push on dev", cwd=repo)
    feature_head = git("rev-parse", "HEAD", cwd=repo)

    feat_res, feat_out = _run_classify_profile_shell(
        repo,
        tmp_path,
        requested_profile="auto",
        head_ref=feature_head,
        event_name="push",
        github_ref="refs/heads/dev",
        event_before=dev_base,
    )
    assert feat_res.returncode == 0, feat_res.stdout + feat_res.stderr
    assert feat_out["profile"] == "feature"
    assert feat_out["base_ref"] == dev_base
    assert feat_out["base_dev_sha"] == ""
    assert feat_out["candidate_tree"] == git("rev-parse", f"{feature_head}^{{tree}}", cwd=repo)
    assert feat_out["run_qexp_shards"] == "false"
    assert feat_out["run_live_progress_slow"] == "false"

    (repo / "src/qqtools/version.py").write_text('__version__ = "9.9.9"\n', encoding="utf-8")
    (repo / "CHANGELOG.md").write_text("# Changelog\n\n## Unreleased\n\n## v9.9.9\n\n- shipped\n", encoding="utf-8")
    git("add", "src/qqtools/version.py", "CHANGELOG.md", cwd=repo)
    git("commit", "-m", "release: prepare v9.9.9", cwd=repo)
    release_head = git("rev-parse", "HEAD", cwd=repo)

    rel_res, rel_out = _run_classify_profile_shell(
        repo,
        tmp_path,
        requested_profile="auto",
        head_ref=release_head,
        event_name="push",
        github_ref="refs/heads/dev",
        event_before=feature_head,
    )
    assert rel_res.returncode == 0, rel_res.stdout + rel_res.stderr
    assert rel_out["profile"] == "release"
    assert rel_out["base_ref"] == feature_head
    assert rel_out["base_dev_sha"] == ""
    assert rel_out["candidate_tree"] == git("rev-parse", f"{release_head}^{{tree}}", cwd=repo)
    assert rel_out["run_qexp_shards"] == "true"
    assert rel_out["run_live_progress_slow"] == "false"


def _run_preflight_job_shell(job_name: str, env_updates: dict[str, str]) -> subprocess.CompletedProcess[str]:
    jobs = yaml.safe_load((ROOT / ".github/workflows/preflight.yml").read_text(encoding="utf-8"))["jobs"]
    script = jobs[job_name]["steps"][0]["run"]
    return subprocess.run(
        ["bash", "-c", script],
        env={**os.environ, **env_updates},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("scenario_name", "env_vars"),
    [
        # 1a. Lightweight feature promote / standalone feature dispatch (live_progress=false)
        (
            "lightweight_feature_promote",
            {
                "CLASSIFICATION_RESULT": "success",
                "PROVENANCE_RESULT": "success",
                "EVIDENCE_RESULT": "skipped",
                "STATIC_RESULT": "success",
                "QEXP_UNIT_RESULT": "success",
                "QEXP_REP_RESULT": "success",
                "CORE_ML_RESULT": "success",
                "AGGREGATE_RESULT": "skipped",
                "FEATURE_RESULT": "success",
                "RELEASE_RESULT": "skipped",
                "PROFILE": "feature",
                "RUN_QEXP_SHARDS": "false",
                "RUN_LIVE_PROGRESS_SLOW": "false",
                "ATTESTED": "false",
                "REUSE_EXISTING": "false",
                "REUSED": "",
                "IS_DEV_PUSH": "false",
            },
        ),
        # 1b. Lightweight feature promote with live_progress=true (e.g. qpipeline)
        (
            "lightweight_feature_promote_live_progress",
            {
                "CLASSIFICATION_RESULT": "success",
                "PROVENANCE_RESULT": "success",
                "EVIDENCE_RESULT": "skipped",
                "STATIC_RESULT": "success",
                "QEXP_UNIT_RESULT": "success",
                "QEXP_REP_RESULT": "success",
                "CORE_ML_RESULT": "success",
                "AGGREGATE_RESULT": "skipped",
                "FEATURE_RESULT": "success",
                "RELEASE_RESULT": "skipped",
                "PROFILE": "feature",
                "RUN_QEXP_SHARDS": "false",
                "RUN_LIVE_PROGRESS_SLOW": "true",
                "ATTESTED": "false",
                "REUSE_EXISTING": "false",
                "REUSED": "",
                "IS_DEV_PUSH": "false",
            },
        ),
        # 2a. Qexp feature promote (live_progress=false)
        (
            "qexp_feature_promote",
            {
                "CLASSIFICATION_RESULT": "success",
                "PROVENANCE_RESULT": "success",
                "EVIDENCE_RESULT": "skipped",
                "STATIC_RESULT": "success",
                "QEXP_UNIT_RESULT": "success",
                "QEXP_REP_RESULT": "skipped",
                "CORE_ML_RESULT": "success",
                "AGGREGATE_RESULT": "success",
                "FEATURE_RESULT": "success",
                "RELEASE_RESULT": "skipped",
                "PROFILE": "feature",
                "RUN_QEXP_SHARDS": "true",
                "RUN_LIVE_PROGRESS_SLOW": "false",
                "ATTESTED": "false",
                "REUSE_EXISTING": "false",
                "REUSED": "",
                "IS_DEV_PUSH": "false",
            },
        ),
        # 2b. Qexp feature promote with live_progress=true
        (
            "qexp_feature_promote_live_progress",
            {
                "CLASSIFICATION_RESULT": "success",
                "PROVENANCE_RESULT": "success",
                "EVIDENCE_RESULT": "skipped",
                "STATIC_RESULT": "success",
                "QEXP_UNIT_RESULT": "success",
                "QEXP_REP_RESULT": "skipped",
                "CORE_ML_RESULT": "success",
                "AGGREGATE_RESULT": "success",
                "FEATURE_RESULT": "success",
                "RELEASE_RESULT": "skipped",
                "PROFILE": "feature",
                "RUN_QEXP_SHARDS": "true",
                "RUN_LIVE_PROGRESS_SLOW": "true",
                "ATTESTED": "false",
                "REUSE_EXISTING": "false",
                "REUSED": "",
                "IS_DEV_PUSH": "false",
            },
        ),
        # 3. Unattested dev feature push
        (
            "unattested_dev_feature_push",
            {
                "CLASSIFICATION_RESULT": "success",
                "PROVENANCE_RESULT": "success",
                "EVIDENCE_RESULT": "skipped",
                "STATIC_RESULT": "success",
                "QEXP_UNIT_RESULT": "success",
                "QEXP_REP_RESULT": "success",
                "CORE_ML_RESULT": "success",
                "AGGREGATE_RESULT": "skipped",
                "FEATURE_RESULT": "success",
                "RELEASE_RESULT": "skipped",
                "PROFILE": "feature",
                "RUN_QEXP_SHARDS": "false",
                "RUN_LIVE_PROGRESS_SLOW": "false",
                "ATTESTED": "false",
                "REUSE_EXISTING": "false",
                "REUSED": "",
                "IS_DEV_PUSH": "true",
            },
        ),
        # 4. Attested dev feature push
        (
            "attested_dev_feature_push",
            {
                "CLASSIFICATION_RESULT": "success",
                "PROVENANCE_RESULT": "success",
                "EVIDENCE_RESULT": "skipped",
                "STATIC_RESULT": "skipped",
                "QEXP_UNIT_RESULT": "skipped",
                "QEXP_REP_RESULT": "skipped",
                "CORE_ML_RESULT": "skipped",
                "AGGREGATE_RESULT": "skipped",
                "FEATURE_RESULT": "skipped",
                "RELEASE_RESULT": "skipped",
                "PROFILE": "feature",
                "RUN_QEXP_SHARDS": "false",
                "RUN_LIVE_PROGRESS_SLOW": "false",
                "ATTESTED": "true",
                "REUSE_EXISTING": "false",
                "REUSED": "",
                "IS_DEV_PUSH": "true",
            },
        ),
        # 5a-5f. All 6 fresh release variants
        *(
            (
                f"fresh_release_dev={is_dev}_reuse={reuse}_att={att}",
                {
                    "CLASSIFICATION_RESULT": "success",
                    "PROVENANCE_RESULT": "success",
                    "EVIDENCE_RESULT": "success" if reuse == "true" else "skipped",
                    "STATIC_RESULT": "success",
                    "QEXP_UNIT_RESULT": "success",
                    "QEXP_REP_RESULT": "skipped",
                    "CORE_ML_RESULT": "success",
                    "AGGREGATE_RESULT": "success",
                    "FEATURE_RESULT": "skipped",
                    "RELEASE_RESULT": "success",
                    "PROFILE": "release",
                    "RUN_QEXP_SHARDS": "true",
                    "RUN_LIVE_PROGRESS_SLOW": "false",
                    "ATTESTED": att,
                    "REUSE_EXISTING": reuse,
                    "REUSED": "false" if reuse == "true" else "",
                    "IS_DEV_PUSH": is_dev,
                },
            )
            for is_dev, reuse, att in (
                ("true", "false", "false"),
                ("true", "false", "true"),
                ("false", "false", "false"),
                ("false", "false", "true"),
                ("false", "true", "false"),
                ("false", "true", "true"),
            )
        ),
        # 6. Reused release (Acceptance #21)
        (
            "reused_release",
            {
                "CLASSIFICATION_RESULT": "success",
                "PROVENANCE_RESULT": "success",
                "EVIDENCE_RESULT": "success",
                "STATIC_RESULT": "skipped",
                "QEXP_UNIT_RESULT": "skipped",
                "QEXP_REP_RESULT": "skipped",
                "CORE_ML_RESULT": "skipped",
                "AGGREGATE_RESULT": "skipped",
                "FEATURE_RESULT": "skipped",
                "RELEASE_RESULT": "skipped",
                "PROFILE": "release",
                "RUN_QEXP_SHARDS": "true",
                "RUN_LIVE_PROGRESS_SLOW": "false",
                "ATTESTED": "false",
                "REUSE_EXISTING": "true",
                "REUSED": "true",
                "IS_DEV_PUSH": "false",
            },
        ),
    ],
)
def test_gate_result_accepts_exact_six_scenario_state_table(scenario_name: str, env_vars: dict[str, str]) -> None:
    result = _run_preflight_job_shell("gate-result", env_vars)
    assert result.returncode == 0, f"{scenario_name} failed: {result.stdout}{result.stderr}"


@pytest.mark.parametrize("bad_aggregate_result", ["failure", "skipped", "cancelled", ""])
def test_feature_qexp_shard_failure_or_unexpected_skip_fails_closed(bad_aggregate_result: str) -> None:
    """Acceptance Matrix #13: Feature qexp shard/aggregate failure or unexpected skip fails closed."""
    feature_res = _run_preflight_job_shell(
        "feature-preflight",
        {
            "PROFILE": "feature",
            "PROVENANCE_RESULT": "success",
            "RUN_QEXP_SHARDS": "true",
            "RUN_LIVE_PROGRESS_SLOW": "false",
            "ATTESTED": "false",
            "REUSE_EXISTING": "false",
            "EVIDENCE_RESULT": "skipped",
            "STATIC_RESULT": "success",
            "QEXP_UNIT_RESULT": "success",
            "QEXP_REP_RESULT": "skipped",
            "CORE_ML_RESULT": "success",
            "AGGREGATE_RESULT": bad_aggregate_result,
        },
    )
    assert feature_res.returncode != 0

    for feature_job_result in ("failure", "skipped", "success"):
        gate_res = _run_preflight_job_shell(
            "gate-result",
            {
                "CLASSIFICATION_RESULT": "success",
                "PROVENANCE_RESULT": "success",
                "EVIDENCE_RESULT": "skipped",
                "STATIC_RESULT": "success",
                "QEXP_UNIT_RESULT": "success",
                "QEXP_REP_RESULT": "skipped",
                "CORE_ML_RESULT": "success",
                "AGGREGATE_RESULT": bad_aggregate_result,
                "FEATURE_RESULT": feature_job_result,
                "RELEASE_RESULT": "skipped",
                "PROFILE": "feature",
                "RUN_QEXP_SHARDS": "true",
                "RUN_LIVE_PROGRESS_SLOW": "false",
                "ATTESTED": "false",
                "REUSE_EXISTING": "false",
                "REUSED": "",
                "IS_DEV_PUSH": "false",
            },
        )
        assert gate_res.returncode != 0


def test_feature_six_shard_run_passes_feature_terminal_job_and_never_runs_release_preflight() -> None:
    """Acceptance Matrix #14 & #20: Feature 6-shard and lightweight runs pass feature-preflight only."""
    for run_shards, rep_result, agg_result in (("true", "skipped", "success"), ("false", "success", "skipped")):
        feature_res = _run_preflight_job_shell(
            "feature-preflight",
            {
                "PROFILE": "feature",
                "PROVENANCE_RESULT": "success",
                "RUN_QEXP_SHARDS": run_shards,
                "RUN_LIVE_PROGRESS_SLOW": "false",
                "ATTESTED": "false",
                "REUSE_EXISTING": "false",
                "EVIDENCE_RESULT": "skipped",
                "STATIC_RESULT": "success",
                "QEXP_UNIT_RESULT": "success",
                "QEXP_REP_RESULT": rep_result,
                "CORE_ML_RESULT": "success",
                "AGGREGATE_RESULT": agg_result,
            },
        )
        assert feature_res.returncode == 0, feature_res.stdout + feature_res.stderr

    # Release terminal job shell itself rejects feature profile even if invoked directly.
    release_on_feature = _run_preflight_job_shell(
        "release-preflight",
        {
            "PROFILE": "feature",
            "PROVENANCE_RESULT": "success",
            "ATTESTED": "false",
            "RUN_QEXP_SHARDS": "true",
            "RUN_LIVE_PROGRESS_SLOW": "false",
            "REUSE_EXISTING": "false",
            "EVIDENCE_RESULT": "skipped",
            "STATIC_RESULT": "success",
            "QEXP_UNIT_RESULT": "success",
            "QEXP_REP_RESULT": "skipped",
            "CORE_ML_RESULT": "success",
            "AGGREGATE_RESULT": "success",
        },
    )
    assert release_on_feature.returncode != 0

    # Release terminal job passes on a genuine release run (regardless of feature attestation).
    for attested in ("false", "true"):
        release_ok = _run_preflight_job_shell(
            "release-preflight",
            {
                "PROFILE": "release",
                "PROVENANCE_RESULT": "success",
                "ATTESTED": attested,
                "RUN_QEXP_SHARDS": "true",
                "RUN_LIVE_PROGRESS_SLOW": "false",
                "REUSE_EXISTING": "true",
                "EVIDENCE_RESULT": "success",
                "STATIC_RESULT": "success",
                "QEXP_UNIT_RESULT": "success",
                "QEXP_REP_RESULT": "skipped",
                "CORE_ML_RESULT": "success",
                "AGGREGATE_RESULT": "success",
            },
        )
        assert release_ok.returncode == 0, release_ok.stdout + release_ok.stderr

    # gate-result rejects any feature run where RELEASE_RESULT is success instead of skipped.
    masquerade = _run_preflight_job_shell(
        "gate-result",
        {
            "CLASSIFICATION_RESULT": "success",
            "PROVENANCE_RESULT": "success",
            "EVIDENCE_RESULT": "skipped",
            "STATIC_RESULT": "success",
            "QEXP_UNIT_RESULT": "success",
            "QEXP_REP_RESULT": "skipped",
            "CORE_ML_RESULT": "success",
            "AGGREGATE_RESULT": "success",
            "FEATURE_RESULT": "success",
            "RELEASE_RESULT": "success",
            "PROFILE": "feature",
            "RUN_QEXP_SHARDS": "true",
            "RUN_LIVE_PROGRESS_SLOW": "false",
            "ATTESTED": "false",
            "REUSE_EXISTING": "false",
            "REUSED": "",
            "IS_DEV_PUSH": "false",
        },
    )
    assert masquerade.returncode != 0


@pytest.mark.parametrize(
    "overrides",
    [
        # Acceptance #15: Attested feature promotion cannot skip release preflight
        {
            "IS_DEV_PUSH": "true",
            "PROFILE": "release",
            "RUN_QEXP_SHARDS": "true",
            "ATTESTED": "true",
            "REUSE_EXISTING": "false",
            "EVIDENCE_RESULT": "skipped",
            "REUSED": "",
            "STATIC_RESULT": "skipped",
            "QEXP_UNIT_RESULT": "skipped",
            "QEXP_REP_RESULT": "skipped",
            "CORE_ML_RESULT": "skipped",
            "AGGREGATE_RESULT": "skipped",
            "FEATURE_RESULT": "skipped",
            "RELEASE_RESULT": "skipped",
        },
        # Acceptance #15: Attestation cannot combine with REUSED=true to skip release preflight
        {
            "IS_DEV_PUSH": "false",
            "PROFILE": "release",
            "RUN_QEXP_SHARDS": "true",
            "ATTESTED": "true",
            "REUSE_EXISTING": "true",
            "EVIDENCE_RESULT": "success",
            "REUSED": "true",
            "STATIC_RESULT": "skipped",
            "QEXP_UNIT_RESULT": "skipped",
            "QEXP_REP_RESULT": "skipped",
            "CORE_ML_RESULT": "skipped",
            "AGGREGATE_RESULT": "skipped",
            "FEATURE_RESULT": "skipped",
            "RELEASE_RESULT": "skipped",
        },
        # Acceptance #22: Unexpectedly skipped or missing source lane on lightweight feature promote
        {"STATIC_RESULT": "skipped"},
        {"STATIC_RESULT": ""},
        {"QEXP_UNIT_RESULT": "skipped"},
        {"QEXP_UNIT_RESULT": "failure"},
        {"QEXP_REP_RESULT": "skipped"},
        {"QEXP_REP_RESULT": "failure"},
        {"CORE_ML_RESULT": "skipped"},
        {"CORE_ML_RESULT": "cancelled"},
        # Acceptance #22: Unexpectedly skipped feature-preflight terminal job
        {"FEATURE_RESULT": "skipped"},
        # Acceptance #22: Empty/malformed PROFILE, RUN_QEXP_SHARDS, RUN_LIVE_PROGRESS_SLOW
        {"PROFILE": ""},
        {"PROFILE": "auto"},
        {"RUN_QEXP_SHARDS": ""},
        {"RUN_QEXP_SHARDS": "maybe"},
        {"RUN_LIVE_PROGRESS_SLOW": ""},
        {"RUN_LIVE_PROGRESS_SLOW": "maybe"},
        # Acceptance #22: RUN_LIVE_PROGRESS_SLOW=true forbidden on dev push or release
        {"IS_DEV_PUSH": "true", "RUN_LIVE_PROGRESS_SLOW": "true"},
        {
            "PROFILE": "release",
            "RUN_QEXP_SHARDS": "true",
            "RUN_LIVE_PROGRESS_SLOW": "true",
            "QEXP_REP_RESULT": "skipped",
            "AGGREGATE_RESULT": "success",
            "FEATURE_RESULT": "skipped",
            "RELEASE_RESULT": "success",
        },
        # Acceptance #22: Empty/malformed ATTESTED, REUSE_EXISTING, IS_DEV_PUSH
        {"ATTESTED": ""},
        {"REUSE_EXISTING": ""},
        {"IS_DEV_PUSH": ""},
        # Acceptance #22: Failed or skipped classify_profile or promotion-provenance
        {"CLASSIFICATION_RESULT": "failure"},
        {"CLASSIFICATION_RESULT": "skipped"},
        {"PROVENANCE_RESULT": "failure"},
        {"PROVENANCE_RESULT": "skipped"},
        # Acceptance #22: select-evidence result contradicts REUSE_EXISTING
        {"REUSE_EXISTING": "false", "EVIDENCE_RESULT": "success", "REUSED": "false"},
        {"REUSE_EXISTING": "true", "EVIDENCE_RESULT": "skipped", "REUSED": ""},
        {"REUSE_EXISTING": "true", "EVIDENCE_RESULT": "failure", "REUSED": "false"},
        {"REUSE_EXISTING": "true", "EVIDENCE_RESULT": "success", "REUSED": ""},
        # Acceptance #22: Attested skip attempted outside dev push
        {
            "IS_DEV_PUSH": "false",
            "ATTESTED": "true",
            "STATIC_RESULT": "skipped",
            "QEXP_UNIT_RESULT": "skipped",
            "QEXP_REP_RESULT": "skipped",
            "CORE_ML_RESULT": "skipped",
            "AGGREGATE_RESULT": "skipped",
            "FEATURE_RESULT": "skipped",
            "RELEASE_RESULT": "skipped",
        },
        # Acceptance #22: Shards unexpectedly enabled on dev feature push
        {
            "IS_DEV_PUSH": "true",
            "RUN_QEXP_SHARDS": "true",
            "QEXP_REP_RESULT": "skipped",
            "AGGREGATE_RESULT": "success",
        },
        # Acceptance #22: Release run missing aggregate, release-preflight, or unexpectedly running qexp-rep
        {
            "PROFILE": "release",
            "RUN_QEXP_SHARDS": "true",
            "QEXP_REP_RESULT": "skipped",
            "AGGREGATE_RESULT": "skipped",
            "FEATURE_RESULT": "skipped",
            "RELEASE_RESULT": "success",
        },
        {
            "PROFILE": "release",
            "RUN_QEXP_SHARDS": "true",
            "QEXP_REP_RESULT": "skipped",
            "AGGREGATE_RESULT": "success",
            "FEATURE_RESULT": "skipped",
            "RELEASE_RESULT": "skipped",
        },
        {
            "PROFILE": "release",
            "RUN_QEXP_SHARDS": "true",
            "QEXP_REP_RESULT": "success",
            "AGGREGATE_RESULT": "success",
            "FEATURE_RESULT": "skipped",
            "RELEASE_RESULT": "success",
        },
    ],
)
def test_gate_result_rejects_unexpected_skips_attestation_bypass_and_malformed_outputs(
    overrides: dict[str, str],
) -> None:
    """Acceptance Matrix #15 & #22: Any unexpected skip, missing job, or malformed output fails closed."""
    baseline = {
        "CLASSIFICATION_RESULT": "success",
        "PROVENANCE_RESULT": "success",
        "EVIDENCE_RESULT": "skipped",
        "STATIC_RESULT": "success",
        "QEXP_UNIT_RESULT": "success",
        "QEXP_REP_RESULT": "success",
        "CORE_ML_RESULT": "success",
        "AGGREGATE_RESULT": "skipped",
        "FEATURE_RESULT": "success",
        "RELEASE_RESULT": "skipped",
        "PROFILE": "feature",
        "RUN_QEXP_SHARDS": "false",
        "RUN_LIVE_PROGRESS_SLOW": "false",
        "ATTESTED": "false",
        "REUSE_EXISTING": "false",
        "REUSED": "",
        "IS_DEV_PUSH": "false",
    }
    result = _run_preflight_job_shell("gate-result", {**baseline, **overrides})
    assert result.returncode != 0, f"expected fail-closed for {overrides}, got rc=0"


@pytest.mark.parametrize("invalid_flag", ["", "maybe", "TRUE", "1", "yes"])
def test_preflight_shell_fails_closed_on_invalid_run_live_progress_slow(
    tmp_path: Path,
    invalid_flag: str,
) -> None:
    """Feature core-ml preflight shell must fail closed on empty or malformed RUN_LIVE_PROGRESS_SLOW."""
    jobs = yaml.safe_load((ROOT / ".github/workflows/preflight.yml").read_text(encoding="utf-8"))["jobs"]
    step = next(
        s
        for s in jobs["preflight-core"]["steps"]
        if s.get("name") == "Run shared preflight core-ml lane in CI tox shell"
    )
    marker = tmp_path / "python-invoked"
    python_stub = tmp_path / "python"
    python_stub.write_text(f'#!/bin/bash\ntouch "{marker}"\nprintf "%s\\n" "$*"\n', encoding="utf-8")
    python_stub.chmod(0o755)

    result = subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "PROFILE": "feature",
            "RUN_LIVE_PROGRESS_SLOW": invalid_flag,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0, f"expected fail-closed for RUN_LIVE_PROGRESS_SLOW={invalid_flag!r}"
    assert "RUN_LIVE_PROGRESS_SLOW" in result.stderr
    assert not marker.exists()


@pytest.mark.parametrize(
    ("flag_value", "expect_include"),
    [("true", True), ("false", False)],
)
def test_preflight_shell_passes_live_progress_flag_only_when_true(
    tmp_path: Path,
    flag_value: str,
    expect_include: bool,
) -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows/preflight.yml").read_text(encoding="utf-8"))["jobs"]
    step = next(
        s
        for s in jobs["preflight-core"]["steps"]
        if s.get("name") == "Run shared preflight core-ml lane in CI tox shell"
    )
    python_stub = tmp_path / "python"
    python_stub.write_text('#!/bin/bash\nprintf "%s\\n" "$*"\n', encoding="utf-8")
    python_stub.chmod(0o755)

    result = subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "PROFILE": "feature",
            "RUN_LIVE_PROGRESS_SLOW": flag_value,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--lane core-ml" in result.stdout
    assert ("--include-live-progress-slow" in result.stdout) is expect_include


@pytest.mark.parametrize(
    ("run_shards", "expect_lifecycle_flag"),
    [("true", True), ("false", False)],
)
def test_preflight_qexp_unit_shell_preserves_90s_lifecycle_gate_on_sharded_features(
    tmp_path: Path,
    run_shards: str,
    expect_lifecycle_flag: bool,
) -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows/preflight.yml").read_text(encoding="utf-8"))["jobs"]
    step = next(s for s in jobs["preflight-qexp-unit"]["steps"] if s.get("name") == "Run minimal-env qexp unit lane")
    python_stub = tmp_path / "python"
    python_stub.write_text('#!/bin/bash\nprintf "%s\\n" "$*"\n', encoding="utf-8")
    python_stub.chmod(0o755)

    result = subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "PROFILE": "feature",
            "RUN_QEXP_SHARDS": run_shards,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--lane qexp-unit" in result.stdout
    assert ("--include-lifecycle-representative" in result.stdout) is expect_lifecycle_flag


@pytest.mark.parametrize("invalid_shards", ["", "maybe", "TRUE"])
def test_preflight_qexp_unit_shell_fails_closed_on_invalid_run_qexp_shards(
    tmp_path: Path,
    invalid_shards: str,
) -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows/preflight.yml").read_text(encoding="utf-8"))["jobs"]
    step = next(s for s in jobs["preflight-qexp-unit"]["steps"] if s.get("name") == "Run minimal-env qexp unit lane")
    python_stub = tmp_path / "python"
    python_stub.write_text('#!/bin/bash\nprintf "%s\\n" "$*"\n', encoding="utf-8")
    python_stub.chmod(0o755)

    result = subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "PROFILE": "feature",
            "RUN_QEXP_SHARDS": invalid_shards,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "RUN_QEXP_SHARDS" in result.stderr
