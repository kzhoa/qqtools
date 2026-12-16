#!/usr/bin/env python3
"""Path-aware CI gate classification and immutable candidate-tree verification."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
GIT_ENV_SCRUB_KEYS = frozenset({"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"})

QEXP_EXACT_TRIGGERS = frozenset(
    {
        "src/qqtools/__init__.py",
        "src/qqtools/plugins/__init__.py",
        "src/qqtools/version.py",
        "tests/__init__.py",
        "tests/conftest.py",
        "tests/helpers/__init__.py",
        "scripts/qexp_integration_gate.py",
        "scripts/dev",
        "dev-profiles.toml",
        "pytest.ini",
        "pyproject.toml",
        "tox.ini",
    }
)

QEXP_PREFIX_TRIGGERS = (
    "src/qqtools/plugins/qexp",
    "src/qqtools/qexp",
    "tests/integration/qexp",
    "tests/helpers/qexp",
    "tests/fixtures/qexp",
    "scripts/ci",
    ".github/workflows",
)

LIVE_PROGRESS_EXACT_TRIGGERS = frozenset(
    {
        "tests/fixtures/qexp_progress_qpipeline.py",
    }
)

LIVE_PROGRESS_PREFIX_TRIGGERS = (
    "src/qqtools/plugins/qpipeline",
    "tests/integration/functional/test_qpipeline",
)


class PathClassifierError(RuntimeError):
    """Base fail-closed error for baseline resolution or candidate-tree checks."""


class BaselineResolutionError(PathClassifierError):
    """Raised when base/head commit resolution or ancestor verification fails."""


class CandidateTreeError(PathClassifierError):
    """Raised when candidate-tree computation or workspace tree verification fails."""


@dataclass(frozen=True)
class ClassificationResult:
    """Pure path-classification result for conditional feature preflight gates."""

    run_qexp_shards: bool
    run_live_progress_slow: bool
    qexp_reasons: tuple[str, ...]
    live_progress_reasons: tuple[str, ...]


@dataclass(frozen=True)
class GitClassificationReport:
    """Git-bound path classification and immutable candidate-tree report."""

    base_dev_sha: str
    head_sha: str
    candidate_tree: str
    strip_dev_state: bool
    run_qexp_shards: bool
    run_live_progress_slow: bool
    qexp_reasons: tuple[str, ...]
    live_progress_reasons: tuple[str, ...]
    classification_fallback: bool


def _normalize_changed_path(raw_path: object) -> str | None:
    """Normalize a repository-relative path or return None when malformed."""
    if not isinstance(raw_path, str):
        return None
    if not raw_path or not raw_path.strip():
        return None
    if "\x00" in raw_path or "\n" in raw_path or "\r" in raw_path:
        return None

    normalized = raw_path.replace("\\", "/")
    if normalized.startswith("/"):
        return None
    if len(normalized) >= 2 and normalized[1] == ":":
        return None

    while normalized.startswith("./"):
        normalized = normalized[2:]

    if not normalized or not normalized.strip():
        return None
    if ".." in normalized:
        return None

    parts = normalized.split("/")
    if any(part in ("", ".", "..") or not part.strip() for part in parts):
        return None
    return normalized


def _matches_prefix(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(f"{prefix}/")


def _matches_qexp_fixture_glob(path: str) -> bool:
    parent, separator, basename = path.rpartition("/")
    return separator == "/" and parent == "tests/fixtures" and basename.startswith("qexp") and basename.endswith(".py")


def _matches_qexp_helper_glob(path: str) -> bool:
    parent, separator, basename = path.rpartition("/")
    return separator == "/" and parent == "tests/helpers" and basename.startswith("qexp") and basename.endswith(".py")


def _match_qexp_trigger(path: str) -> str | None:
    if path in QEXP_EXACT_TRIGGERS:
        return path
    for prefix in QEXP_PREFIX_TRIGGERS:
        if _matches_prefix(path, prefix):
            return f"{prefix}/**"
    if _matches_qexp_fixture_glob(path):
        return "tests/fixtures/qexp*.py"
    if _matches_qexp_helper_glob(path):
        return "tests/helpers/qexp*.py"
    return None


def _match_live_progress_trigger(path: str) -> str | None:
    if path in LIVE_PROGRESS_EXACT_TRIGGERS:
        return path
    for prefix in LIVE_PROGRESS_PREFIX_TRIGGERS:
        if _matches_prefix(path, prefix):
            return f"{prefix}/**"
    return None


def _dedupe_preserving_order(items: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))


def classify_changed_paths(paths: Iterable[str]) -> ClassificationResult:
    """Classify changed repository-relative paths conservatively.

    Any malformed, empty, whitespace-only, traversal, or non-string entry fails
    closed by enabling both ``run_qexp_shards`` and ``run_live_progress_slow``.
    """
    if isinstance(paths, (str, bytes)):
        reason = "malformed_path:non_iterable_path_collection"
        return ClassificationResult(
            run_qexp_shards=True,
            run_live_progress_slow=True,
            qexp_reasons=(reason,),
            live_progress_reasons=(reason,),
        )

    qexp_reasons: list[str] = []
    live_progress_reasons: list[str] = []

    for raw_path in paths:
        normalized = _normalize_changed_path(raw_path)
        if normalized is None:
            reason = f"malformed_path:{raw_path!r}"
            qexp_reasons.append(reason)
            live_progress_reasons.append(reason)
            continue

        qexp_rule = _match_qexp_trigger(normalized)
        if qexp_rule is not None:
            qexp_reasons.append(f"{qexp_rule}:{normalized}")

        live_rule = _match_live_progress_trigger(normalized)
        if live_rule is not None:
            live_progress_reasons.append(f"{live_rule}:{normalized}")

    qexp_tuple = _dedupe_preserving_order(qexp_reasons)
    live_tuple = _dedupe_preserving_order(live_progress_reasons)
    return ClassificationResult(
        run_qexp_shards=bool(qexp_tuple),
        run_live_progress_slow=bool(live_tuple),
        qexp_reasons=qexp_tuple,
        live_progress_reasons=live_tuple,
    )


def _git_env(*, index_file: Path | None = None) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in GIT_ENV_SCRUB_KEYS}
    if index_file is not None:
        env["GIT_INDEX_FILE"] = str(index_file)
    return env


def _run_git_bytes(
    cwd: Path,
    *args: str,
    index_file: Path | None = None,
) -> subprocess.CompletedProcess[bytes]:
    if not cwd.exists():
        raise PathClassifierError(f"repository path does not exist: {cwd}")
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=_git_env(index_file=index_file),
        capture_output=True,
        check=False,
    )


def _decode_git_error(result: subprocess.CompletedProcess[bytes]) -> str:
    stderr = result.stderr.decode("utf-8", errors="replace").strip()
    stdout = result.stdout.decode("utf-8", errors="replace").strip()
    return stderr or stdout or f"exit status {result.returncode}"


def _validate_ref_argument(ref: str, *, label: str) -> str:
    if not isinstance(ref, str) or not ref.strip():
        raise BaselineResolutionError(f"{label} must be a non-empty git revision")
    if ref.startswith("-"):
        raise BaselineResolutionError(f"{label} must not start with '-': {ref!r}")
    if "\x00" in ref or "\n" in ref or "\r" in ref:
        raise BaselineResolutionError(f"{label} contains invalid control characters: {ref!r}")
    return ref


def _resolve_commit(repo_root: Path, ref: str, *, label: str) -> str:
    checked_ref = _validate_ref_argument(ref, label=label)
    try:
        result = _run_git_bytes(repo_root, "rev-parse", "--verify", f"{checked_ref}^{{commit}}")
    except PathClassifierError as exc:
        raise BaselineResolutionError(str(exc)) from exc
    if result.returncode != 0:
        raise BaselineResolutionError(f"cannot resolve {label} {ref!r} to a commit: {_decode_git_error(result)}")
    sha = result.stdout.decode("utf-8", errors="replace").strip()
    if not SHA_PATTERN.fullmatch(sha):
        raise BaselineResolutionError(f"resolved {label} {ref!r} is not a 40-hex commit SHA: {sha!r}")
    return sha


def resolve_verified_baseline(repo_root: Path, base_ref: str, head_ref: str = "HEAD") -> tuple[str, str]:
    """Resolve base and head commit SHAs and enforce ``base`` is an ancestor of ``head``."""
    base_dev_sha = _resolve_commit(repo_root, base_ref, label="base-ref")
    head_sha = _resolve_commit(repo_root, head_ref, label="head-ref")

    ancestor_check = _run_git_bytes(repo_root, "merge-base", "--is-ancestor", base_dev_sha, head_sha)
    if ancestor_check.returncode == 1:
        raise BaselineResolutionError(
            f"base-ref {base_ref!r} ({base_dev_sha}) is not an ancestor of head-ref {head_ref!r} ({head_sha})"
        )
    if ancestor_check.returncode != 0:
        raise BaselineResolutionError(
            f"failed to verify ancestor relationship {base_dev_sha}..{head_sha}: {_decode_git_error(ancestor_check)}"
        )
    return base_dev_sha, head_sha


def _resolve_worktree_or_repo_dir(repo_root: Path, *, require_worktree: bool) -> Path:
    try:
        toplevel = _run_git_bytes(repo_root, "rev-parse", "--show-toplevel")
    except PathClassifierError as exc:
        raise CandidateTreeError(str(exc)) from exc

    if toplevel.returncode == 0:
        resolved = toplevel.stdout.decode("utf-8", errors="strict").strip()
        if resolved:
            return Path(resolved)

    if require_worktree:
        raise CandidateTreeError(f"cannot resolve git working tree at {repo_root}: {_decode_git_error(toplevel)}")

    git_dir = _run_git_bytes(repo_root, "rev-parse", "--git-dir")
    if git_dir.returncode != 0:
        raise CandidateTreeError(f"not a git repository at {repo_root}: {_decode_git_error(git_dir)}")
    return repo_root.resolve()


def compute_candidate_tree(repo_root: Path, ref: str = "HEAD", *, strip_dev_state: bool = False) -> str:
    """Compute the tree SHA of ``ref`` using a temporary index without mutating repository state."""
    if (
        not isinstance(ref, str)
        or not ref.strip()
        or ref.startswith("-")
        or "\x00" in ref
        or "\n" in ref
        or "\r" in ref
    ):
        raise CandidateTreeError(f"invalid git revision for candidate tree: {ref!r}")

    git_cwd = _resolve_worktree_or_repo_dir(repo_root, require_worktree=False)
    tree_lookup = _run_git_bytes(git_cwd, "rev-parse", "--verify", f"{ref}^{{tree}}")
    if tree_lookup.returncode != 0:
        raise CandidateTreeError(f"cannot resolve tree for {ref!r}: {_decode_git_error(tree_lookup)}")
    base_tree_sha = tree_lookup.stdout.decode("utf-8", errors="replace").strip()
    if not SHA_PATTERN.fullmatch(base_tree_sha):
        raise CandidateTreeError(f"resolved tree for {ref!r} is not a 40-hex SHA: {base_tree_sha!r}")

    with tempfile.TemporaryDirectory(prefix="qqtools-candidate-index-") as tmp_dir:
        temp_index = Path(tmp_dir) / "index"
        read_tree = _run_git_bytes(git_cwd, "read-tree", base_tree_sha, index_file=temp_index)
        if read_tree.returncode != 0:
            raise CandidateTreeError(f"git read-tree failed for {ref!r}: {_decode_git_error(read_tree)}")

        if strip_dev_state:
            strip_result = _run_git_bytes(
                git_cwd,
                "rm",
                "-rf",
                "--cached",
                "--ignore-unmatch",
                "--",
                ".dev",
                index_file=temp_index,
            )
            if strip_result.returncode != 0:
                raise CandidateTreeError(f"git rm --cached .dev failed: {_decode_git_error(strip_result)}")

        write_tree = _run_git_bytes(git_cwd, "write-tree", index_file=temp_index)
        if write_tree.returncode != 0:
            raise CandidateTreeError(f"git write-tree failed: {_decode_git_error(write_tree)}")
        tree_sha = write_tree.stdout.decode("utf-8", errors="replace").strip()
        if not SHA_PATTERN.fullmatch(tree_sha):
            raise CandidateTreeError(f"git write-tree returned invalid SHA: {tree_sha!r}")
        return tree_sha


def compute_worktree_tree(repo_root: Path, *, strip_dev_state: bool = False) -> str:
    """Compute the tree SHA of the checked-out working tree without mutating ``.git/index``."""
    worktree_root = _resolve_worktree_or_repo_dir(repo_root, require_worktree=True)
    index_path_lookup = _run_git_bytes(worktree_root, "rev-parse", "--git-path", "index")
    existing_index: Path | None = None
    if index_path_lookup.returncode == 0:
        raw_index_path = index_path_lookup.stdout.decode("utf-8", errors="strict").strip()
        if raw_index_path:
            candidate_index = (worktree_root / Path(raw_index_path)).resolve()
            if candidate_index.is_file():
                existing_index = candidate_index

    with tempfile.TemporaryDirectory(prefix="qqtools-worktree-index-") as tmp_dir:
        temp_index = Path(tmp_dir) / "index"
        if existing_index is not None:
            shutil.copyfile(existing_index, temp_index)
        else:
            head_tree = _run_git_bytes(worktree_root, "rev-parse", "--verify", "HEAD^{tree}")
            if head_tree.returncode == 0:
                head_tree_sha = head_tree.stdout.decode("utf-8", errors="replace").strip()
                if SHA_PATTERN.fullmatch(head_tree_sha):
                    read_tree = _run_git_bytes(worktree_root, "read-tree", head_tree_sha, index_file=temp_index)
                    if read_tree.returncode != 0:
                        raise CandidateTreeError(f"git read-tree HEAD failed: {_decode_git_error(read_tree)}")

        add_all = _run_git_bytes(worktree_root, "add", "-A", index_file=temp_index)
        if add_all.returncode != 0:
            raise CandidateTreeError(f"git add -A failed: {_decode_git_error(add_all)}")

        if strip_dev_state:
            strip_result = _run_git_bytes(
                worktree_root,
                "rm",
                "-rf",
                "--cached",
                "--ignore-unmatch",
                "--",
                ".dev",
                index_file=temp_index,
            )
            if strip_result.returncode != 0:
                raise CandidateTreeError(f"git rm --cached .dev failed: {_decode_git_error(strip_result)}")

        write_tree = _run_git_bytes(worktree_root, "write-tree", index_file=temp_index)
        if write_tree.returncode != 0:
            raise CandidateTreeError(f"git write-tree failed: {_decode_git_error(write_tree)}")
        tree_sha = write_tree.stdout.decode("utf-8", errors="replace").strip()
        if not SHA_PATTERN.fullmatch(tree_sha):
            raise CandidateTreeError(f"git write-tree returned invalid SHA: {tree_sha!r}")
        return tree_sha


def diff_changed_paths(repo_root: Path, base_dev_sha: str, head_sha: str) -> list[str]:
    """Return NUL-delimited changed paths for ``base_dev_sha..head_sha`` with rename detection disabled."""
    if not SHA_PATTERN.fullmatch(base_dev_sha):
        raise ValueError(f"base_dev_sha must be a 40-hex commit SHA, got {base_dev_sha!r}")
    if not SHA_PATTERN.fullmatch(head_sha):
        raise ValueError(f"head_sha must be a 40-hex commit SHA, got {head_sha!r}")

    result = _run_git_bytes(
        repo_root,
        "diff",
        "--no-renames",
        "--name-only",
        "-z",
        f"{base_dev_sha}..{head_sha}",
    )
    if result.returncode != 0:
        raise RuntimeError(f"git diff --no-renames failed: {_decode_git_error(result)}")

    payload = result.stdout
    if not payload:
        return []
    if not payload.endswith(b"\x00"):
        raise ValueError("git diff -z output was not NUL-terminated")
    return [entry.decode("utf-8", errors="strict") for entry in payload[:-1].split(b"\x00")]


def classify_git_range(
    repo_root: Path,
    *,
    base_ref: str,
    head_ref: str = "HEAD",
    strip_dev_state: bool = False,
) -> GitClassificationReport:
    """Resolve baseline, compute candidate tree, and classify changed paths.

    Step 1 (baseline resolution & ancestor check) and Step 2 (candidate tree
    computation) fail closed by raising ``PathClassifierError``.
    Step 3 (diff & path classification) falls back conservatively to running
    both qexp shards and the live-progress slow node only after Steps 1 and 2
    have succeeded.
    """
    base_dev_sha, head_sha = resolve_verified_baseline(repo_root, base_ref, head_ref)
    candidate_tree = compute_candidate_tree(repo_root, head_sha, strip_dev_state=strip_dev_state)

    classification_fallback = False
    try:
        changed_paths = diff_changed_paths(repo_root, base_dev_sha, head_sha)
        classification = classify_changed_paths(changed_paths)
        if any(reason.startswith("malformed_path:") for reason in classification.qexp_reasons):
            classification_fallback = True
            print(
                f"path-classifier: warning: malformed path in git diff {base_dev_sha}..{head_sha}; "
                "conservatively enabling qexp shards and live-progress slow node",
                file=sys.stderr,
            )
    except Exception as exc:
        classification_fallback = True
        print(
            f"path-classifier: warning: diff or classification failed after valid baseline "
            f"{base_dev_sha}..{head_sha} ({exc}); conservatively enabling qexp shards and live-progress slow node",
            file=sys.stderr,
        )
        fallback_reason = f"classification_fallback:{type(exc).__name__}"
        classification = ClassificationResult(
            run_qexp_shards=True,
            run_live_progress_slow=True,
            qexp_reasons=(fallback_reason,),
            live_progress_reasons=(fallback_reason,),
        )

    return GitClassificationReport(
        base_dev_sha=base_dev_sha,
        head_sha=head_sha,
        candidate_tree=candidate_tree,
        strip_dev_state=strip_dev_state,
        run_qexp_shards=classification.run_qexp_shards,
        run_live_progress_slow=classification.run_live_progress_slow,
        qexp_reasons=classification.qexp_reasons,
        live_progress_reasons=classification.live_progress_reasons,
        classification_fallback=classification_fallback,
    )


def _append_github_output(path: Path, report: GitClassificationReport) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"base_dev_sha={report.base_dev_sha}\n")
        handle.write(f"candidate_tree={report.candidate_tree}\n")
        handle.write(f"run_qexp_shards={'true' if report.run_qexp_shards else 'false'}\n")
        handle.write(f"run_live_progress_slow={'true' if report.run_live_progress_slow else 'false'}\n")


def _describe_tree_diff(repo_root: Path, expected_tree: str, actual_tree: str) -> str:
    result = _run_git_bytes(repo_root, "diff-tree", "-r", "--name-status", expected_tree, actual_tree)
    if result.returncode != 0:
        return ""
    lines = [line.strip() for line in result.stdout.decode("utf-8", errors="replace").splitlines() if line.strip()]
    if not lines:
        return ""
    preview = "\n".join(f"  {line}" for line in lines[:50])
    if len(lines) > 50:
        preview = f"{preview}\n  ... ({len(lines) - 50} more)"
    return f"\ndiffering paths:\n{preview}"


def verify_worktree_tree(repo_root: Path, *, expected_tree: str, strip_dev_state: bool = False) -> str:
    """Verify the current workspace tree equals ``expected_tree``, raising ``CandidateTreeError`` on mismatch."""
    if not isinstance(expected_tree, str) or not SHA_PATTERN.fullmatch(expected_tree):
        raise CandidateTreeError(f"expected-tree must be a 40-hex lowercase tree SHA, got {expected_tree!r}")

    actual_tree = compute_worktree_tree(repo_root, strip_dev_state=strip_dev_state)
    if actual_tree != expected_tree:
        diff_summary = _describe_tree_diff(repo_root, expected_tree, actual_tree)
        raise CandidateTreeError(
            f"workspace candidate tree mismatch (strip_dev_state={strip_dev_state}): "
            f"expected {expected_tree}, got {actual_tree}{diff_summary}"
        )
    return actual_tree


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    classify_parser = subparsers.add_parser(
        "classify",
        help="Verify baseline ancestry, compute candidate tree, and classify changed paths.",
    )
    classify_parser.add_argument("--base-ref", required=True, help="Required ancestor baseline ref (e.g. origin/dev).")
    classify_parser.add_argument("--head-ref", default="HEAD", help="Candidate head ref (default: HEAD).")
    classify_parser.add_argument(
        "--strip-dev-state",
        action="store_true",
        help="Strip .dev/** when computing candidate_tree.",
    )
    classify_parser.add_argument("--repo-root", type=Path, default=Path("."), help="Repository root directory.")
    classify_parser.add_argument("--github-output", type=Path, help="Optional GITHUB_OUTPUT file to append outputs to.")

    verify_parser = subparsers.add_parser(
        "verify-tree",
        help="Verify the checked-out workspace tree matches an expected candidate_tree SHA.",
    )
    verify_parser.add_argument("--expected-tree", required=True, help="Expected 40-hex lowercase tree SHA.")
    verify_parser.add_argument(
        "--strip-dev-state",
        action="store_true",
        help="Strip .dev/** from the temporary index before comparing.",
    )
    verify_parser.add_argument("--repo-root", type=Path, default=Path("."), help="Repository root directory.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "classify":
            report = classify_git_range(
                args.repo_root,
                base_ref=args.base_ref,
                head_ref=args.head_ref,
                strip_dev_state=args.strip_dev_state,
            )
            if args.github_output is not None:
                _append_github_output(args.github_output, report)
            print(json.dumps(asdict(report), sort_keys=True))
            return 0

        if args.command == "verify-tree":
            verified_tree = verify_worktree_tree(
                args.repo_root,
                expected_tree=args.expected_tree,
                strip_dev_state=args.strip_dev_state,
            )
            print(
                json.dumps(
                    {
                        "candidate_tree": verified_tree,
                        "strip_dev_state": args.strip_dev_state,
                        "verified": True,
                    },
                    sort_keys=True,
                )
            )
            return 0
    except (OSError, PathClassifierError) as exc:
        print(f"path-classifier: {exc}", file=sys.stderr)
        return 1

    print(f"path-classifier: unknown subcommand {args.command!r}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
