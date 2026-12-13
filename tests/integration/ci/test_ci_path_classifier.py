from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci.path_classifier import compute_candidate_tree, compute_worktree_tree

REPO_ROOT = Path(__file__).resolve().parents[3]
CLASSIFIER_SCRIPT = REPO_ROOT / "scripts/ci/path_classifier.py"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write(repo: Path, relative: str, content: str = "x = 1\n") -> Path:
    target = repo / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def _init_repo_with_dev_base(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "dev")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    _write(repo, "docs/readme.md", "# qqtools\n")
    _write(repo, "src/qqtools/plugins/qexp/a.py", "VALUE = 1\n")
    _write(repo, "src/qqtools/o3/ops.py", "OP = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial dev baseline")
    base_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/dev", base_sha)
    _git(repo, "checkout", "-b", "feat/test-branch")
    return repo, base_sha


def _run_classifier_cli(
    *args: str,
    cwd: Path = REPO_ROOT,
    via_module: bool = True,
) -> subprocess.CompletedProcess[str]:
    entry = (
        [sys.executable, "-m", "scripts.ci.path_classifier"] if via_module else [sys.executable, str(CLASSIFIER_SCRIPT)]
    )
    return subprocess.run(
        [*entry, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _parse_github_output(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines())


def test_cli_supports_both_module_and_direct_script_invocation(tmp_path: Path) -> None:
    repo, base_sha = _init_repo_with_dev_base(tmp_path)
    _write(repo, "docs/readme.md", "# updated\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "docs update")
    expected_tree = _git(repo, "rev-parse", "HEAD^{tree}")

    for via_module in (True, False):
        gh_out = tmp_path / f"gh_output_{via_module}.txt"
        proc = _run_classifier_cli(
            "classify",
            "--base-ref",
            "origin/dev",
            "--repo-root",
            str(repo),
            "--github-output",
            str(gh_out),
            via_module=via_module,
        )
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["base_dev_sha"] == base_sha
        assert payload["candidate_tree"] == expected_tree
        assert payload["run_qexp_shards"] is False
        assert payload["run_live_progress_slow"] is False
        assert payload["classification_fallback"] is False
        assert _parse_github_output(gh_out) == {
            "base_dev_sha": base_sha,
            "candidate_tree": expected_tree,
            "run_qexp_shards": "false",
            "run_live_progress_slow": "false",
        }


def test_acceptance_9_rename_out_of_plugins_qexp_triggers_shards(tmp_path: Path) -> None:
    """Acceptance #9: git mv out of plugins/qexp/ is caught via --no-renames."""
    repo, base_sha = _init_repo_with_dev_base(tmp_path)
    (repo / "src/qqtools/misc").mkdir(parents=True, exist_ok=True)
    _git(repo, "mv", "src/qqtools/plugins/qexp/a.py", "src/qqtools/misc/a.py")
    _git(repo, "commit", "-m", "move qexp module out of plugins/qexp")

    gh_out = tmp_path / "github_output.txt"
    proc = _run_classifier_cli(
        "classify",
        "--base-ref",
        "origin/dev",
        "--repo-root",
        str(repo),
        "--github-output",
        str(gh_out),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["base_dev_sha"] == base_sha
    assert payload["run_qexp_shards"] is True
    assert payload["run_live_progress_slow"] is False
    assert payload["classification_fallback"] is False
    assert any("src/qqtools/plugins/qexp/a.py" in reason for reason in payload["qexp_reasons"])
    assert _parse_github_output(gh_out)["run_qexp_shards"] == "true"


def test_acceptance_10_top_level_src_qqtools_qexp_triggers_shards(tmp_path: Path) -> None:
    """Acceptance #10: commit touching only src/qqtools/qexp/foo.py sets run_qexp_shards=true."""
    repo, base_sha = _init_repo_with_dev_base(tmp_path)
    _write(repo, "src/qqtools/qexp/foo.py", "FOO = True\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "touch top-level qexp package")

    gh_out = tmp_path / "github_output.txt"
    proc = _run_classifier_cli(
        "classify",
        "--base-ref",
        "origin/dev",
        "--repo-root",
        str(repo),
        "--github-output",
        str(gh_out),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["base_dev_sha"] == base_sha
    assert payload["run_qexp_shards"] is True
    assert payload["run_live_progress_slow"] is False
    assert _parse_github_output(gh_out) == {
        "base_dev_sha": base_sha,
        "candidate_tree": _git(repo, "rev-parse", "HEAD^{tree}"),
        "run_qexp_shards": "true",
        "run_live_progress_slow": "false",
    }


@pytest.mark.parametrize(
    "touched_path",
    [
        "tests/conftest.py",
        "tests/fixtures/qexp/sample.json",
        "tests/fixtures/qexp_foo.py",
    ],
)
def test_acceptance_11_conftest_and_qexp_fixtures_trigger_shards(tmp_path: Path, touched_path: str) -> None:
    """Acceptance #11: tests/conftest.py, tests/fixtures/qexp/**, and tests/fixtures/qexp*.py trigger shards."""
    repo, _base_sha = _init_repo_with_dev_base(tmp_path)
    _write(repo, touched_path, "{}\n" if touched_path.endswith(".json") else "FIXTURE = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", f"touch {touched_path}")

    gh_out = tmp_path / "github_output.txt"
    proc = _run_classifier_cli(
        "classify",
        "--base-ref",
        "origin/dev",
        "--repo-root",
        str(repo),
        "--github-output",
        str(gh_out),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["run_qexp_shards"] is True
    assert payload["run_live_progress_slow"] is False
    assert _parse_github_output(gh_out)["run_qexp_shards"] == "true"


def test_qpipeline_and_shared_live_progress_fixture_triggers(tmp_path: Path) -> None:
    repo, _base_sha = _init_repo_with_dev_base(tmp_path)
    _write(repo, "src/qqtools/plugins/qpipeline/run.py", "RUN = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "touch qpipeline")

    proc_qpipeline = _run_classifier_cli("classify", "--base-ref", "origin/dev", "--repo-root", str(repo))
    assert proc_qpipeline.returncode == 0, proc_qpipeline.stderr
    qpipeline_payload = json.loads(proc_qpipeline.stdout)
    assert qpipeline_payload["run_qexp_shards"] is False
    assert qpipeline_payload["run_live_progress_slow"] is True

    _write(repo, "tests/fixtures/qexp_progress_qpipeline.py", "SHARED = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "touch shared qexp_progress_qpipeline fixture")

    proc_both = _run_classifier_cli("classify", "--base-ref", "origin/dev", "--repo-root", str(repo))
    assert proc_both.returncode == 0, proc_both.stderr
    both_payload = json.loads(proc_both.stdout)
    assert both_payload["run_qexp_shards"] is True
    assert both_payload["run_live_progress_slow"] is True


def test_acceptance_12_valid_ancestor_with_forced_git_diff_error_falls_back(tmp_path: Path) -> None:
    """Acceptance #12: valid ancestor baseline + diff error conservatively enables both heavy gates."""
    repo, base_sha = _init_repo_with_dev_base(tmp_path)
    base_root_tree = _git(repo, "rev-parse", f"{base_sha}^{{tree}}")

    # Modify a root-level file so HEAD has a distinct root tree object from base_sha.
    _write(repo, "root_note.md", "new root blob\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "lightweight root change")
    head_tree = _git(repo, "rev-parse", "HEAD^{tree}")
    assert head_tree != base_root_tree

    # Remove only base_sha's loose root tree object: commit ancestry and HEAD's tree remain intact,
    # while `git diff --no-renames --name-only -z <base>..<head>` fails reading base_root_tree.
    base_tree_object = repo / ".git" / "objects" / base_root_tree[:2] / base_root_tree[2:]
    assert base_tree_object.is_file()
    base_tree_object.chmod(0o644)
    base_tree_object.unlink()

    gh_out = tmp_path / "github_output.txt"
    proc = _run_classifier_cli(
        "classify",
        "--base-ref",
        "origin/dev",
        "--repo-root",
        str(repo),
        "--github-output",
        str(gh_out),
    )
    assert proc.returncode == 0, proc.stderr
    assert "warning:" in proc.stderr

    payload = json.loads(proc.stdout)
    assert payload["base_dev_sha"] == base_sha
    assert payload["candidate_tree"] == head_tree
    assert payload["classification_fallback"] is True
    assert payload["run_qexp_shards"] is True
    assert payload["run_live_progress_slow"] is True
    assert _parse_github_output(gh_out) == {
        "base_dev_sha": base_sha,
        "candidate_tree": head_tree,
        "run_qexp_shards": "true",
        "run_live_progress_slow": "true",
    }


def test_acceptance_19_missing_or_non_ancestor_base_ref_exits_nonzero(tmp_path: Path) -> None:
    """Acceptance #19: unresolvable or diverged base_ref fails closed without fallback outputs."""
    repo, _base_sha = _init_repo_with_dev_base(tmp_path)
    _write(repo, "docs/readme.md", "# feature edit\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feature commit")

    missing_out = tmp_path / "missing_output.txt"
    missing_proc = _run_classifier_cli(
        "classify",
        "--base-ref",
        "origin/nonexistent-branch",
        "--repo-root",
        str(repo),
        "--github-output",
        str(missing_out),
    )
    assert missing_proc.returncode != 0
    assert missing_proc.stdout == ""
    assert "cannot resolve base-ref" in missing_proc.stderr
    assert not missing_out.exists()

    # Advance dev independently so origin/dev is no longer an ancestor of feat/test-branch.
    _git(repo, "checkout", "dev")
    _write(repo, "docs/dev_only.md", "advanced dev\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "advance dev")
    advanced_dev_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/dev", advanced_dev_sha)
    _git(repo, "checkout", "feat/test-branch")

    diverged_out = tmp_path / "diverged_output.txt"
    diverged_proc = _run_classifier_cli(
        "classify",
        "--base-ref",
        "origin/dev",
        "--repo-root",
        str(repo),
        "--github-output",
        str(diverged_out),
    )
    assert diverged_proc.returncode != 0
    assert diverged_proc.stdout == ""
    assert "not an ancestor" in diverged_proc.stderr
    assert not diverged_out.exists()


def test_acceptance_19_stripped_candidate_tree_and_verify_tree_closed_loop(tmp_path: Path) -> None:
    """Acceptance #19: .dev/** stripped candidate_tree matches rm -rf .dev && git add -A && git write-tree."""
    repo, base_sha = _init_repo_with_dev_base(tmp_path)
    _write(repo, "docs/readme.md", "# feature docs\n")
    _write(repo, ".dev/work-item.md", "disposable agent notes\n")
    _write(repo, ".dev/nested/scratch.txt", "nested disposable state\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "lightweight docs + .dev state")

    unstripped_head_tree = _git(repo, "rev-parse", "HEAD^{tree}")
    index_file = repo / ".git" / "index"
    index_bytes_before = index_file.read_bytes()

    gh_out = tmp_path / "github_output.txt"
    classify_proc = _run_classifier_cli(
        "classify",
        "--base-ref",
        "origin/dev",
        "--strip-dev-state",
        "--repo-root",
        str(repo),
        "--github-output",
        str(gh_out),
    )
    assert classify_proc.returncode == 0, classify_proc.stderr
    payload = json.loads(classify_proc.stdout)
    stripped_tree = payload["candidate_tree"]

    assert stripped_tree != unstripped_head_tree
    assert payload["base_dev_sha"] == base_sha
    assert payload["run_qexp_shards"] is False
    assert payload["run_live_progress_slow"] is False
    assert payload["classification_fallback"] is False

    # Neither the working tree nor .git/index may be mutated by candidate_tree computation.
    assert (repo / ".dev/work-item.md").is_file()
    assert index_file.read_bytes() == index_bytes_before
    assert compute_candidate_tree(repo, "HEAD", strip_dev_state=False) == unstripped_head_tree
    assert compute_candidate_tree(repo, "HEAD", strip_dev_state=True) == stripped_tree
    assert compute_worktree_tree(repo, strip_dev_state=True) == stripped_tree
    assert index_file.read_bytes() == index_bytes_before

    # Before `rm -rf .dev`, unstripped verify-tree must reject the workspace, while --strip-dev-state passes.
    unstripped_verify = _run_classifier_cli(
        "verify-tree",
        "--expected-tree",
        stripped_tree,
        "--repo-root",
        str(repo),
    )
    assert unstripped_verify.returncode != 0
    assert ".dev/work-item.md" in unstripped_verify.stderr

    stripped_flag_verify = _run_classifier_cli(
        "verify-tree",
        "--expected-tree",
        stripped_tree,
        "--strip-dev-state",
        "--repo-root",
        str(repo),
    )
    assert stripped_flag_verify.returncode == 0, stripped_flag_verify.stderr

    # Simulate the downstream CI step `rm -rf .dev` and verify exact tree agreement without touching .git/index.
    shutil.rmtree(repo / ".dev")
    post_rm_verify = _run_classifier_cli(
        "verify-tree",
        "--expected-tree",
        stripped_tree,
        "--repo-root",
        str(repo),
    )
    assert post_rm_verify.returncode == 0, post_rm_verify.stderr
    assert index_file.read_bytes() == index_bytes_before

    # Any workspace drift (modified or untracked file) must fail verify-tree closed.
    tampered_file = _write(repo, "docs/tampered.md", "unexpected edit\n")
    tampered_verify = _run_classifier_cli(
        "verify-tree",
        "--expected-tree",
        stripped_tree,
        "--repo-root",
        str(repo),
    )
    assert tampered_verify.returncode != 0
    assert "workspace candidate tree mismatch" in tampered_verify.stderr
    assert "docs/tampered.md" in tampered_verify.stderr
    tampered_file.unlink()

    # Exact equivalence with `rm -rf .dev && git add -A && git write-tree` in repository-governance.yml.
    _git(repo, "add", "-A")
    real_write_tree = _git(repo, "write-tree")
    assert stripped_tree == real_write_tree
