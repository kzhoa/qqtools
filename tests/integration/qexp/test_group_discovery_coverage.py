"""Consecutive membership coverage uses committed source provenance, not EOF."""

import pytest

from qqtools.plugins.qexp.runtime.group_discovery import coverage as coverage_module
from qqtools.plugins.qexp.runtime.group_discovery.coverage import GroupCoverage
from qqtools.plugins.qexp.runtime.group_namespace import group_directory
from tests.helpers.qexp_discovery import confirmed_source, isolated_group, set_tail

pytestmark = pytest.mark.integration


def publish_all(coverage, source):
    for _ in range(source.task_count + 20):
        step = coverage.publish(source, max_members=1)
        if step.state in {"complete", "blocked", "waiting"}:
            return step
    raise AssertionError("membership publication did not converge")


def advance_all(coverage, tail):
    for _ in range(tail + 3):
        status = coverage.advance(max_members=1)
        if status.is_complete:
            return status
    return status


def test_out_of_order_sources_never_certify_a_hole(tmp_path):
    cfg = isolated_group(tmp_path, tail=3)
    coverage = GroupCoverage(cfg.shared_root, "experiment")
    later = confirmed_source(cfg, coverage, "later", ["task-c"], [3])
    assert publish_all(coverage, later).state == "complete"
    assert coverage.advance().prefix == 0
    assert not coverage.status().is_complete
    earlier = confirmed_source(cfg, coverage, "earlier", ["task-a", "task-b"], [1, 2])
    assert publish_all(coverage, earlier).state == "complete"
    status = advance_all(coverage, 3)
    assert (status.prefix, status.tail, status.is_complete) == (3, 3, True)
    restored = GroupCoverage(cfg.shared_root, "experiment").status()
    assert (restored.prefix, restored.tail, restored.is_complete) == (3, 3, True)


def test_duplicate_publication_is_idempotent_and_conflict_blocks(tmp_path):
    cfg = isolated_group(tmp_path)
    coverage = GroupCoverage(cfg.shared_root, "experiment")
    first = confirmed_source(cfg, coverage, "first", ["task-a"], [1])
    assert publish_all(coverage, first).state == "complete"
    assert publish_all(coverage, first).state == "complete"
    assert coverage.advance().is_complete
    conflicting = confirmed_source(cfg, coverage, "conflicting", ["task-b"], [1])
    assert publish_all(coverage, conflicting).state == "blocked"
    assert not coverage.status().is_complete
    assert not GroupCoverage(cfg.shared_root, "experiment").status().is_complete


def test_crash_after_member_before_cursor_replays_exactly_once(tmp_path, monkeypatch):
    cfg = isolated_group(tmp_path, tail=2)
    coverage = GroupCoverage(cfg.shared_root, "experiment")
    source = confirmed_source(cfg, coverage, "batch", ["task-a", "task-b"], [1, 2])
    original = coverage_module.atomic_replace
    has_cut = False

    def cut(path, record):
        nonlocal has_cut
        original(path, record)
        if path.parent.name == "members" and not has_cut:
            has_cut = True
            raise OSError("member durable before cursor")

    with monkeypatch.context() as crashing:
        crashing.setattr(coverage_module, "atomic_replace", cut)
        with pytest.raises(OSError, match="before cursor"):
            coverage.publish(source, max_members=1)
    assert has_cut
    resumed = GroupCoverage(cfg.shared_root, "experiment")
    assert publish_all(resumed, source).state == "complete"
    assert advance_all(resumed, 2).is_complete
    assert len(list((resumed.directory / "members").glob("*.json"))) == 2


def test_pending_group_finalization_never_reports_complete(tmp_path):
    cfg = isolated_group(tmp_path)
    coverage = GroupCoverage(cfg.shared_root, "experiment")
    source = confirmed_source(cfg, coverage, "batch", ["task-a"], [1])
    assert publish_all(coverage, source).state == "complete"
    assert coverage.advance().is_complete
    set_tail(cfg, 1, pending={"operation_id": "new-batch", "membership_sequences": [2]})
    assert not coverage.status().is_complete
    set_tail(cfg, 2)
    assert not coverage.status().is_complete
    assert coverage.status().prefix == 1


def test_replaced_source_cannot_publish_members(tmp_path):
    cfg = isolated_group(tmp_path)
    coverage = GroupCoverage(cfg.shared_root, "experiment")
    source = confirmed_source(cfg, coverage, "batch", ["task-a"], [1])
    replacement = source.source.with_suffix(".new")
    replacement.write_bytes(source.source.read_bytes())
    replacement.replace(source.source)
    with pytest.raises((ValueError, RuntimeError)):
        coverage.publish(source)
    assert coverage.status().prefix == 0


def test_new_directory_identity_cannot_reuse_old_coverage(tmp_path):
    cfg = isolated_group(tmp_path)
    coverage = GroupCoverage(cfg.shared_root, "experiment")
    source = confirmed_source(cfg, coverage, "batch", ["task-a"], [1])
    publish_all(coverage, source)
    assert coverage.advance().is_complete
    directory = group_directory(cfg.shared_root)
    directory.rename(directory.with_name("retired-authority"))
    directory.mkdir()
    with pytest.raises((ValueError, RuntimeError, OSError)):
        coverage.status()


def test_large_task_identifier_stays_a_reference(tmp_path):
    cfg = isolated_group(tmp_path)
    coverage = GroupCoverage(cfg.shared_root, "experiment")
    source = confirmed_source(cfg, coverage, "large", ["x" * 160005], [1])
    assert publish_all(coverage, source).state == "complete"
    assert coverage.advance().is_complete
    slot = next((coverage.directory / "members").glob("*.json"))
    assert slot.stat().st_size < 16384


def test_sequence_beyond_current_tail_waits_for_group_finalization(tmp_path):
    cfg = isolated_group(tmp_path, tail=0)
    coverage = GroupCoverage(cfg.shared_root, "experiment")
    source = confirmed_source(cfg, coverage, "batch", ["task-a"], [1])
    assert coverage.publish(source).state == "waiting"
    set_tail(cfg, 1)
    assert publish_all(coverage, source).state == "complete"
    assert coverage.advance().is_complete


def test_same_task_under_a_different_submission_is_a_conflict(tmp_path):
    cfg = isolated_group(tmp_path)
    coverage = GroupCoverage(cfg.shared_root, "experiment")
    first = confirmed_source(cfg, coverage, "first", ["task-a"], [1])
    second = confirmed_source(cfg, coverage, "second", ["task-a"], [1])
    assert publish_all(coverage, first).state == "complete"
    assert publish_all(coverage, second).state == "blocked"
    assert not GroupCoverage(cfg.shared_root, "experiment").status().is_complete


def test_empty_group_coverage_is_identity_bound(tmp_path):
    first = isolated_group(tmp_path / "first", tail=0)
    second = isolated_group(tmp_path / "second", tail=0)
    first_coverage = GroupCoverage(first.shared_root, "experiment")
    second_coverage = GroupCoverage(second.shared_root, "experiment")
    assert first_coverage.status().is_complete
    assert second_coverage.status().is_complete
    assert first_coverage.directory != second_coverage.directory
    set_tail(second, 1)
    assert first_coverage.status().is_complete
    assert not second_coverage.status().is_complete


def _record_directory_syncs(monkeypatch):
    import os
    import stat
    from pathlib import Path

    synced = set()
    original = os.fsync

    def observe(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            synced.add(Path(os.readlink(f"/proc/self/fd/{fd}")))
        return original(fd)

    monkeypatch.setattr(os, "fsync", observe)
    return synced


def test_first_debt_durably_links_ancestors_before_return(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.group_discovery.discovery import publish_submission_debt

    cfg = isolated_group(tmp_path, tail=0)
    synced = _record_directory_syncs(monkeypatch)
    path = publish_submission_debt(cfg.shared_root, "experiment", "new-batch")
    assert {path.parent, path.parent.parent, path.parent.parent.parent, cfg.shared_root / "operations"} <= synced


def test_member_and_cursor_directory_links_precede_cursor_ack(tmp_path, monkeypatch):
    cfg = isolated_group(tmp_path)
    coverage = GroupCoverage(cfg.shared_root, "experiment")
    source = confirmed_source(cfg, coverage, "batch", ["task-a"], [1])
    synced = _record_directory_syncs(monkeypatch)
    original = coverage_module.atomic_replace
    acknowledged = False

    def observe(path, record):
        nonlocal acknowledged
        if path.parent.name == "publications":
            assert {
                coverage.directory,
                coverage.directory.parent,
                coverage.directory.parent.parent,
            } <= synced
            acknowledged = True
        return original(path, record)

    monkeypatch.setattr(coverage_module, "atomic_replace", observe)
    assert coverage.publish(source).state == "complete"
    assert acknowledged


def test_runtime_source_projection_and_resume_without_scripts(tmp_path):
    import json
    import subprocess
    import sys
    import textwrap

    source = tmp_path / "submission.json"
    source.write_text(
        json.dumps(
            {
                "meta": {"schema_version": 6},
                "submission": {
                    "operation_id": "op-runtime",
                    "state": "committed",
                    "target_group": "runtime-group",
                    "resolved_context": {"task_ids": ["task-a", "task-b"]},
                    "commit_plan": {"group_membership_sequences": [1, 2]},
                },
            },
            ensure_ascii=False,
        )
    )
    program = textwrap.dedent(
        """
        import importlib.abc
        import json
        import sys
        from pathlib import Path

        class RejectDevelopmentScripts(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == 'scripts' or fullname.startswith('scripts.'):
                    raise AssertionError('runtime imported development code: ' + fullname)

        sys.meta_path.insert(0, RejectDevelopmentScripts())
        from qqtools.plugins.qexp.runtime.group_discovery.checkpoint import (
            _encode_json, _validate_cross_consistency,
        )
        from qqtools.plugins.qexp.runtime.group_discovery.json_stream import Scanner
        from qqtools.plugins.qexp.runtime.group_discovery.source_revision import BoundSource
        from qqtools.plugins.qexp.runtime.group_discovery.submission_projection import SubmissionProjection

        path = Path(sys.argv[1])
        chunks = []
        ends = []
        projection = SubmissionProjection('op-runtime', 'runtime-group', chunks.append, ends.append)
        source = BoundSource.open(path)
        try:
            scanner = Scanner(source, lambda span: None, chunk_bytes=7, emit_bytes=projection.feed)
            for _ in range(12):
                scanner.step(13, max_fragments=2)
            lexer_state = scanner.snapshot()
            parser_state = projection.snapshot()
            _validate_cross_consistency(lexer_state, parser_state, source.revision)
            saved = json.loads(_encode_json({'lexer': lexer_state, 'parser': parser_state}))
            revision = source.revision
        finally:
            source.close()
        source = BoundSource.open(path, expected_revision=revision)
        try:
            source.seek(saved['lexer']['offset'])
            projection = SubmissionProjection.from_snapshot(
                'op-runtime', 'runtime-group', chunks.append, ends.append, saved['parser'],
            )
            scanner = Scanner.from_snapshot(
                source, lambda span: None, saved['lexer'], emit_bytes=projection.feed,
            )
            for _ in range(1000):
                if scanner.step(13, max_fragments=2).is_complete:
                    break
            else:
                raise AssertionError('runtime source projection did not complete')
            summary = projection.finish()
            source.verify()
            _validate_cross_consistency(scanner.snapshot(), projection.snapshot(), source.revision)
            values = {}
            for chunk in chunks:
                key = f'{chunk.kind}:{chunk.ordinal}'
                values.setdefault(key, bytearray()).extend(chunk.data)
            print(json.dumps({
                'schema': projection.source_schema_version,
                'values': {key: bytes(value).decode() for key, value in values.items()},
                'ends': len(ends),
                'summary': repr(summary),
                'scripts_loaded': any(name == 'scripts' or name.startswith('scripts.') for name in sys.modules),
            }))
        finally:
            source.close()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", program, str(source)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    observed = json.loads(result.stdout)
    assert observed["schema"] == 6
    assert observed["ends"] == 4
    assert sorted(observed["values"].values()) == ["1", "2", "task-a", "task-b"]
    assert not observed["scripts_loaded"]
