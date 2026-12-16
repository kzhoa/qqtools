from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from scripts.ci import path_classifier
from scripts.ci.path_classifier import (
    BaselineResolutionError,
    CandidateTreeError,
    ClassificationResult,
    classify_changed_paths,
    classify_git_range,
)

BASE_SHA = "1" * 40
HEAD_SHA = "2" * 40
TREE_SHA = "3" * 40


def test_classification_result_is_frozen_dataclass() -> None:
    result = classify_changed_paths([])
    assert result == ClassificationResult(
        run_qexp_shards=False,
        run_live_progress_slow=False,
        qexp_reasons=(),
        live_progress_reasons=(),
    )
    with pytest.raises(FrozenInstanceError):
        result.run_qexp_shards = True  # type: ignore[misc]


@pytest.mark.parametrize(
    "trigger_path",
    [
        "src/qqtools/plugins/qexp/cli.py",
        "src/qqtools/plugins/qexp/authority/control.py",
        "src/qqtools/plugins/qexp",
        "src/qqtools/qexp/foo.py",
        "src/qqtools/qexp/nested/bar.py",
        "src/qqtools/qexp",
        "src/qqtools/__init__.py",
        "src/qqtools/plugins/__init__.py",
        "src/qqtools/version.py",
        "tests/integration/qexp/test_agent_lifecycle_independence.py",
        "tests/helpers/qexp/world.py",
        "tests/helpers/qexp_discovery.py",
        "tests/helpers/__init__.py",
        "tests/__init__.py",
        "tests/fixtures/qexp/data.json",
        "tests/fixtures/qexp/nested/sample.yaml",
        "tests/fixtures/qexp.py",
        "tests/fixtures/qexp_extra.py",
        "tests/fixtures/qexp_fault_worlds.py",
        "tests/conftest.py",
        "scripts/ci/run_preflight.py",
        "scripts/ci/path_classifier.py",
        "scripts/ci/nested/helper.py",
        "scripts/qexp_integration_gate.py",
        "scripts/dev",
        "dev-profiles.toml",
        ".github/workflows/preflight.yml",
        ".github/workflows/repository-governance.yml",
        "pytest.ini",
        "pyproject.toml",
        "tox.ini",
    ],
)
def test_qexp_shard_triggers_match_conservatively(trigger_path: str) -> None:
    result = classify_changed_paths([trigger_path])
    assert result.run_qexp_shards is True
    assert result.run_live_progress_slow is False
    assert len(result.qexp_reasons) == 1
    assert result.live_progress_reasons == ()


@pytest.mark.parametrize(
    "trigger_path",
    [
        "src/qqtools/plugins/qpipeline/run.py",
        "src/qqtools/plugins/qpipeline/entry_utils/io.py",
        "src/qqtools/plugins/qpipeline",
        "tests/integration/functional/test_qpipeline/test_runner.py",
        "tests/integration/functional/test_qpipeline",
    ],
)
def test_live_progress_only_triggers(trigger_path: str) -> None:
    result = classify_changed_paths([trigger_path])
    assert result.run_qexp_shards is False
    assert result.run_live_progress_slow is True
    assert result.qexp_reasons == ()
    assert len(result.live_progress_reasons) == 1


def test_qexp_progress_qpipeline_fixture_triggers_both_gates() -> None:
    result = classify_changed_paths(["tests/fixtures/qexp_progress_qpipeline.py"])
    assert result.run_qexp_shards is True
    assert result.run_live_progress_slow is True
    assert result.qexp_reasons == ("tests/fixtures/qexp*.py:tests/fixtures/qexp_progress_qpipeline.py",)
    assert result.live_progress_reasons == (
        "tests/fixtures/qexp_progress_qpipeline.py:tests/fixtures/qexp_progress_qpipeline.py",
    )


@pytest.mark.parametrize(
    "non_trigger_path",
    [
        "src/qqtools/o3/ops.py",
        "src/qqtools/__init__.pyi",
        "src/qqtools/qdict.py",
        "src/qqtools/qexp_unrelated.py",
        "src/qqtools/plugins/qexp_unrelated/mod.py",
        "src/qqtools/plugins/qpipeline_extra/mod.py",
        "docs/guide.md",
        "docs/development/test-governance.md",
        "CHANGELOG.md",
        ".dev/work-item.md",
        ".github/CODEOWNERS",
        ".github/publish.md",
        "scripts/checks/check_test_lanes.py",
        "scripts/dev_helper.py",
        "tests/unit/test_o3.py",
        "tests/unit/qexp/test_model.py",
        "tests/integration/torch/test_qdataset_process_boundaries.py",
        "tests/fixtures/qdataset_process_probe.py",
        "tests/fixtures/qpipeline/qexp_nested.py",
        "tests/fixtures/qexp_non_python.json",
    ],
)
def test_non_trigger_paths_skip_optional_heavy_gates(non_trigger_path: str) -> None:
    result = classify_changed_paths([non_trigger_path])
    assert result.run_qexp_shards is False
    assert result.run_live_progress_slow is False
    assert result.qexp_reasons == ()
    assert result.live_progress_reasons == ()


def test_normalization_strips_dot_slash_and_normalizes_separators() -> None:
    lightweight = classify_changed_paths(["./src/qqtools/o3/ops.py", r".\docs\guide.md"])
    assert lightweight.run_qexp_shards is False
    assert lightweight.run_live_progress_slow is False

    triggered = classify_changed_paths(
        [
            "./src/qqtools/qexp/foo.py",
            r"src\qqtools\qexp\foo.py",
            r".\src\qqtools\plugins\qpipeline\run.py",
        ]
    )
    assert triggered.run_qexp_shards is True
    assert triggered.run_live_progress_slow is True
    assert triggered.qexp_reasons == ("src/qqtools/qexp/**:src/qqtools/qexp/foo.py",)
    assert triggered.live_progress_reasons == ("src/qqtools/plugins/qpipeline/**:src/qqtools/plugins/qpipeline/run.py",)


@pytest.mark.parametrize(
    "malformed_path",
    [
        "",
        " ",
        "\t",
        "\n",
        ".",
        "./",
        "..",
        "../secret.py",
        "src/../docs/guide.md",
        "./../docs/guide.md",
        "docs/v1..v2.md",
        "src/qqtools/\x00foo.py",
        "src/qqtools/foo.py\nbar.py",
        "src/qqtools/foo.py\rbar.py",
        "/src/qqtools/o3/ops.py",
        "src/qqtools/o3/",
        "src//qqtools/o3/ops.py",
        "src/./qqtools/o3/ops.py",
        "src/ /ops.py",
        "C:/src/qqtools/o3/ops.py",
    ],
)
def test_malformed_paths_fail_closed(malformed_path: str) -> None:
    result = classify_changed_paths(["docs/guide.md", malformed_path])
    assert result.run_qexp_shards is True
    assert result.run_live_progress_slow is True
    assert any(reason.startswith("malformed_path:") for reason in result.qexp_reasons)
    assert any(reason.startswith("malformed_path:") for reason in result.live_progress_reasons)


def test_bare_string_or_non_string_element_fails_closed() -> None:
    bare_str_result = classify_changed_paths("docs/guide.md")
    assert bare_str_result.run_qexp_shards is True
    assert bare_str_result.run_live_progress_slow is True

    bad_element_result = classify_changed_paths(["docs/guide.md", None])  # type: ignore[list-item]
    assert bad_element_result.run_qexp_shards is True
    assert bad_element_result.run_live_progress_slow is True


def test_conservative_fallback_when_diff_raises_after_valid_ancestor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(path_classifier, "resolve_verified_baseline", lambda *_args, **_kwargs: (BASE_SHA, HEAD_SHA))
    monkeypatch.setattr(path_classifier, "compute_candidate_tree", lambda *_args, **_kwargs: TREE_SHA)

    def _broken_diff(*_args: object, **_kwargs: object) -> list[str]:
        raise RuntimeError("simulated git diff failure")

    monkeypatch.setattr(path_classifier, "diff_changed_paths", _broken_diff)

    github_output = tmp_path / "github_output.txt"
    exit_code = path_classifier.main(
        [
            "classify",
            "--base-ref",
            "origin/dev",
            "--head-ref",
            "HEAD",
            "--strip-dev-state",
            "--repo-root",
            str(tmp_path),
            "--github-output",
            str(github_output),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "warning:" in captured.err
    assert "simulated git diff failure" in captured.err

    payload = json.loads(captured.out)
    assert payload["base_dev_sha"] == BASE_SHA
    assert payload["head_sha"] == HEAD_SHA
    assert payload["candidate_tree"] == TREE_SHA
    assert payload["strip_dev_state"] is True
    assert payload["run_qexp_shards"] is True
    assert payload["run_live_progress_slow"] is True
    assert payload["classification_fallback"] is True

    output_lines = dict(line.split("=", 1) for line in github_output.read_text(encoding="utf-8").splitlines())
    assert output_lines == {
        "base_dev_sha": BASE_SHA,
        "candidate_tree": TREE_SHA,
        "run_qexp_shards": "true",
        "run_live_progress_slow": "true",
    }


def test_conservative_fallback_when_classifier_raises_after_valid_ancestor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(path_classifier, "resolve_verified_baseline", lambda *_args, **_kwargs: (BASE_SHA, HEAD_SHA))
    monkeypatch.setattr(path_classifier, "compute_candidate_tree", lambda *_args, **_kwargs: TREE_SHA)
    monkeypatch.setattr(path_classifier, "diff_changed_paths", lambda *_args, **_kwargs: ["docs/guide.md"])

    def _broken_classifier(_paths: object) -> ClassificationResult:
        raise ValueError("unexpected classifier error")

    monkeypatch.setattr(path_classifier, "classify_changed_paths", _broken_classifier)

    report = classify_git_range(tmp_path, base_ref="origin/dev", head_ref="HEAD")
    assert report.classification_fallback is True
    assert report.run_qexp_shards is True
    assert report.run_live_progress_slow is True
    assert report.base_dev_sha == BASE_SHA
    assert report.candidate_tree == TREE_SHA


def test_baseline_failure_never_falls_back_or_writes_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _unresolvable_baseline(*_args: object, **_kwargs: object) -> tuple[str, str]:
        raise BaselineResolutionError("origin/dev is not an ancestor of HEAD")

    monkeypatch.setattr(path_classifier, "resolve_verified_baseline", _unresolvable_baseline)
    github_output = tmp_path / "github_output.txt"

    exit_code = path_classifier.main(
        [
            "classify",
            "--base-ref",
            "origin/dev",
            "--repo-root",
            str(tmp_path),
            "--github-output",
            str(github_output),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "not an ancestor" in captured.err
    assert not github_output.exists()


def test_candidate_tree_failure_never_falls_back_or_writes_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(path_classifier, "resolve_verified_baseline", lambda *_args, **_kwargs: (BASE_SHA, HEAD_SHA))

    def _broken_tree(*_args: object, **_kwargs: object) -> str:
        raise CandidateTreeError("failed to compute candidate tree")

    monkeypatch.setattr(path_classifier, "compute_candidate_tree", _broken_tree)
    github_output = tmp_path / "github_output.txt"

    exit_code = path_classifier.main(
        [
            "classify",
            "--base-ref",
            "origin/dev",
            "--repo-root",
            str(tmp_path),
            "--github-output",
            str(github_output),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "failed to compute candidate tree" in captured.err
    assert not github_output.exists()


def test_verify_tree_cli_checks_expected_sha_and_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(path_classifier, "compute_worktree_tree", lambda *_args, **_kwargs: TREE_SHA)
    monkeypatch.setattr(
        path_classifier, "_describe_tree_diff", lambda *_args, **_kwargs: "\ndiffering paths:\n  M a.py"
    )

    assert (
        path_classifier.main(
            [
                "verify-tree",
                "--expected-tree",
                TREE_SHA,
                "--repo-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    ok_out = json.loads(capsys.readouterr().out)
    assert ok_out == {"candidate_tree": TREE_SHA, "strip_dev_state": False, "verified": True}

    assert (
        path_classifier.main(
            [
                "verify-tree",
                "--expected-tree",
                "4" * 40,
                "--repo-root",
                str(tmp_path),
            ]
        )
        == 1
    )
    mismatch_err = capsys.readouterr().err
    assert "workspace candidate tree mismatch" in mismatch_err
    assert "M a.py" in mismatch_err

    assert (
        path_classifier.main(
            [
                "verify-tree",
                "--expected-tree",
                "not-a-sha",
                "--repo-root",
                str(tmp_path),
            ]
        )
        == 1
    )
    invalid_err = capsys.readouterr().err
    assert "40-hex lowercase tree SHA" in invalid_err


@pytest.mark.parametrize("bad_ref", ["HEAD\nmain", "HEAD\rmain", "HEAD\x00main", "-HEAD", "", "   "])
def test_compute_candidate_tree_rejects_invalid_and_control_character_refs(tmp_path: Path, bad_ref: str) -> None:
    with pytest.raises(CandidateTreeError, match="invalid git revision for candidate tree"):
        path_classifier.compute_candidate_tree(tmp_path, bad_ref)
