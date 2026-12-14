"""Historical git-archive materialization and subprocess version-identity verifier."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

FROZEN_V146_COMMIT_SHA = "0ab74a188d16b95d109682e9182553f8c581ca5f"
FROZEN_V146_ARCHIVE_PATH = Path(__file__).resolve().with_name("v146_0ab74a18_src.tar.xz")


@dataclass(frozen=True, slots=True)
class MaterializedGitSource:
    """Materialized source tree extracted from a specific git commit."""

    git_ref: str
    commit_sha: str
    src_path: Path


@dataclass(frozen=True, slots=True)
class VersionIdentity:
    """Verified import path and process identity from an isolated subprocess."""

    pid: int
    qqtools_file: str
    commit_sha: str | None


def has_git_commit(repo_root: Path, git_ref: str) -> bool:
    """Return True if *git_ref* resolves to a commit object in *repo_root*."""
    proc = subprocess.run(
        ["git", "cat-file", "-e", f"{git_ref}^{{commit}}"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def materialize_frozen_v146_src(
    dest_dir: Path,
    *,
    git_ref: str = FROZEN_V146_COMMIT_SHA,
) -> MaterializedGitSource:
    """Materialize the frozen v1.4.6 (0ab74a18) minimal qqtools package tree into *dest_dir*."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(FROZEN_V146_ARCHIVE_PATH, mode="r:xz") as tf:
        tf.extractall(dest, filter="data")
    return MaterializedGitSource(
        git_ref=git_ref,
        commit_sha=FROZEN_V146_COMMIT_SHA,
        src_path=dest / "src",
    )


def materialize_git_src(
    repo_root: Path,
    git_ref: str,
    dest_dir: Path,
    *,
    subpath: str = "src/qqtools",
) -> MaterializedGitSource:
    """Materialize *subpath* from an exact *git_ref* into *dest_dir* via git archive, with v1.4.6 shallow-clone fallback."""
    if has_git_commit(repo_root, git_ref):
        resolved_sha = subprocess.check_output(
            ["git", "rev-parse", git_ref],
            cwd=repo_root,
            text=True,
        ).strip()
        archive_bytes = subprocess.check_output(
            ["git", "archive", "--format=tar", resolved_sha, subpath],
            cwd=repo_root,
        )
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=BytesIO(archive_bytes), mode="r:") as tf:
            tf.extractall(dest, filter="data")
        return MaterializedGitSource(
            git_ref=git_ref,
            commit_sha=resolved_sha,
            src_path=dest / "src",
        )

    if subpath == "src/qqtools" and FROZEN_V146_COMMIT_SHA.startswith(git_ref):
        return materialize_frozen_v146_src(dest_dir, git_ref=git_ref)

    raise RuntimeError(
        f"Git commit {git_ref!r} is unavailable in {repo_root} and no frozen snapshot matches subpath={subpath!r}."
    )


def run_python_in_src(
    src_path: Path,
    script: str,
    payload: Mapping[str, Any] | None = None,
    *,
    check: bool = True,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Run *script* in a fresh Python subprocess with PYTHONPATH=*src_path*."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(src_path)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        input=json.dumps(dict(payload) if payload is not None else {}),
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout,
        check=check,
    )
    return json.loads(proc.stdout)


def verify_subprocess_version_identity(
    src_path: Path,
    *,
    expected_sha: str | None = None,
    timeout: float = 30.0,
) -> VersionIdentity:
    """Verify in a fresh subprocess that `qqtools` resolves inside *src_path*."""
    script = "import json, os, qqtools; print(json.dumps({'pid': os.getpid(), 'qqtools_file': qqtools.__file__}))"
    result = run_python_in_src(src_path, script, timeout=timeout)
    resolved_file = Path(result["qqtools_file"]).resolve()
    resolved_src = Path(src_path).resolve()
    if resolved_src not in resolved_file.parents:
        raise AssertionError(f"Expected qqtools to import from {resolved_src}, but imported {resolved_file}.")
    return VersionIdentity(
        pid=int(result["pid"]),
        qqtools_file=str(resolved_file),
        commit_sha=expected_sha,
    )


__all__ = [
    "FROZEN_V146_ARCHIVE_PATH",
    "FROZEN_V146_COMMIT_SHA",
    "MaterializedGitSource",
    "VersionIdentity",
    "has_git_commit",
    "materialize_frozen_v146_src",
    "materialize_git_src",
    "run_python_in_src",
    "verify_subprocess_version_identity",
]
