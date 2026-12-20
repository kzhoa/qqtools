"""Valid retained-Task fixtures for explicit observation scale qualification.

Fixture generation is not a writer-throughput benchmark. It writes terminal
Task records and constructs the index using the production radix-node builder;
all timed query calls subsequently use normal production I/O and validation.
"""

import hashlib
import json
from collections import defaultdict
from copy import deepcopy

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.runtime.observation import event_log, projection
from qqtools.plugins.qexp.runtime.paths import group_path, submission_path, task_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import semantic_digest
from qqtools.plugins.qexp.runtime.submission_control import publish_submission
from qqtools.plugins.qexp.runtime.tasks import load_task


def retained_tasks(root, history_count):
    cfg = init_shared_root(root / "project/.qexp", "worker", runtime_root=root / "runtime")
    templates = {}
    operations = {}
    members = defaultdict(list)
    expected = {}
    for group in ("dense", "sparse"):
        create_group(cfg, group)
        task = submit(cfg, ["true"], task_id="a00000000001" if group == "dense" else "a00000000002", group=group)
        templates[group] = task.to_dict()
        operations[group] = read_json(submission_path(cfg.shared_root, task.submission_operation_id))
        members[group].append(task.task_id)
        expected[task.task_id] = ("queued", group)
    for index in range(history_count):
        group = "sparse" if index % 997 == 0 else "dense"
        record = deepcopy(templates[group])
        task = record["task"]
        identifier = f"history-{index:06d}"
        task["task_id"] = identifier
        task["state"].update({"projection": "cancelled", "reason": "scale_fixture_completed_cancellation"})
        task["group_membership_sequence"] = len(members[group]) + 1
        task_path(cfg.shared_root, identifier).write_text(json.dumps(record), encoding="utf-8")
        members[group].append(identifier)
        expected[identifier] = ("cancelled", group)
    for group, identifiers in members.items():
        operation = operations[group]
        submission = operation["submission"]
        context = submission["resolved_context"]
        template = context["task_specs"][0]
        context["task_ids"] = identifiers
        context["task_specs"] = [dict(template, task_id=identifier) for identifier in identifiers]
        submission["resolved_context_digest"] = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
        submission["staged_task_count"] = len(identifiers)
        submission["kind"] = "batch" if len(identifiers) > 1 else "single"
        submission["raw_request_digest"] = semantic_digest(
            {"group": group, "tasks": context["task_specs"], "worker_set": {}}
        )
        submission["commit_plan"]["group_membership_sequences"] = list(range(1, len(identifiers) + 1))
        publish_submission(cfg, operation)
        path = group_path(cfg.shared_root, group)
        group_record = read_json(path)
        group_record["group"]["next_membership_sequence"] = len(identifiers) + 1
        atomic_replace(path, group_record)
    build_observation(cfg, expected)
    return cfg, expected


def build_observation(cfg, expected):
    """Construct an active legacy observation epoch for a quiescent fixture truth set."""
    state = projection.new_state(cfg, state="active")
    initial_tasks: dict[str, dict[str, object]] = {}
    for identifier in sorted(expected):
        task = load_task(cfg, identifier)
        event = event_log.task_to_upsert_event(task)
        event_log.merge_event_into_map(initial_tasks, event)
        phase = event["phase"]
        state["counts"][phase] = state["counts"].get(phase, 0) + 1
    event_log.initialize_epoch(cfg, state["generation"], initial_tasks=initial_tasks)
    projection.write_state(cfg, state)
