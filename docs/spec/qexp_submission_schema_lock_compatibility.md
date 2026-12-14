---
doc_type: spec
status: active
updated_at: 2026-12-13
archived_at:
---

# qexp Submission Schema-Lock & Idempotency Replay Compatibility

This document defines the `1.5.0` (`ranked-queue-v1`) narrow schema-writer fence, the Fork B+
`SubmissionPlan` / `SubmissionOperation` persistence shape, and the `1.4.6 -> 1.5.0` submission
idempotency digest replay contract, followed by the historical `1.3.x` member-projection record.
See also the [upgrade guide](qexp_upgrade_guide.md).

## 1. `ranked-queue-v1` narrow schema-writer fence (`1.5.0+`)

On `1.5.0+`, `validate_project_schema()` and `is_schema_narrow_protocol_active()` require Project
format `7` with `"ranked-queue-v1"` in `schema/version.json::required_capabilities` (legacy
`indexes/ready/group-members/state.json` is retired and removed). Un-activated `cursor_v1` Projects
and Projects carrying the `"ranked-queue-activating-v1"` fence fail closed for ordinary readers and
writers before any mutation.

Active `ranked-queue-v1` writers hold a shared schema lock (`schema_writer_lock(cfg, require_narrow=True)`).
Schema/capability activation (`ranked_queue_activation.py`) and `scheduling/rank-authority.json`
repair hold the exclusive `schema_lock`, preventing interleaving with in-flight Task, Group, or
Submission mutations. Within the shared schema fence:

1. Submission acquires its keyed `idempotency_lock`, optional Project `dependency_lock`, target
   Group lock (when grouped), and sorted Task locks.
2. Before writing staged Task truth, submission calls `ReadyIndex.prepare_submission(...)` to
   pre-validate `MAX_SUBSETS_PER_OWNER` and persist a write-ahead dirty marker at
   `ready_v3/dirty/sub_<operation_id>.json`.
3. `commit_plan.allocated_ranks` reserves a contiguous monotonic `queue_rank` block from
   `scheduling/rank-authority.json` (under leaf `rank_authority.lock`).
4. After `operations/submissions/<operation_id>.json` commits (`state: "committed"`),
   `ReadyIndex.commit_submission(...)` publishes indexable entries under normative `ready_v3` leaf
   lock order (`ready_v3_catalog.lock -> sorted ready_v3_owner -> sorted ready_v3_bucket`), bumps
   `index_revision`, verifies membership, and clears only `sub_<operation_id>.json`.
5. `ReadyIndex.abort_submission(...)` rolls back staged `ready_v3` entries only for proven
   non-committed operations; `committed`, unreadable, or `OutcomeUnknown` submissions are never
   routed into abort/delete.

## 2. Fork B+ submission plan and persisted operation shape

`SubmissionPlanInput` (`runtime/submission_plan.py`) normalizes single-command (`qexp run`),
clone (`qexp clone`), and YAML manifest (`qexp run -f`) requests into one canonical `raw_request`
dictionary hashed by `semantic_digest()` (`SHA-256` over compact sorted-key JSON):

- `group`: `str | null`
- `tasks`: ordered normalized task mappings carrying Fork B+ `placement: {"mode": "group" | "machines", "machines": [...]}` (with `"current"` preserved prior to plan resolution), `command`, `working_directory`, `requested_gpus` / `requested_cpus`, and optional `name`, `key`, `depends_on_keys`, `depends_on_task_ids`, `live_progress`, `env`, and non-default `inherit_env`
- `worker_set`: sorted mapping of `{machine: {"scheduling_role": "primary" | "borrow", "gpu_limit_gpus": int | null}}`
- `worker_set_declared`: `true` included only when an explicitly empty Worker Set was declared
- `position_intent`: `"front"` included only when `--front` was requested
- `default_grouped_placement`: `"group"` included when grouped CLI defaults apply

Persisted `operations/submissions/<operation_id>.json` (`submission` envelope) stores:

- `raw_request_digest` and `resolved_context_digest` (verified on decode without consulting live runtime state)
- `original_submitting_machine`, `target_group`, `state`, and optional `scheduling_model: "ranked_queue_v1"`
- `resolved_context`: `task_ids`, `task_specs` (recording resolved `placement_mode` and `placement_machines` alongside compatible canonical fields so `decode_submission_plan()` validates deterministically), `create_group`, `worker_set_additions`, `worker_set_declared`, `default_grouped_placement`, `group_precondition`, and `planned_worker_set`
- `commit_plan`: `group_membership_sequences`, `pending_group_revision`, and `allocated_ranks: list[int] | null`
- Additive top-level `live_progress_selection` and optional `task_env`

## 3. `1.4.6 -> 1.5.0` submission idempotency digest replay compatibility

In `v1.4.6`, ranked-Project submissions hashed legacy/defaulted placement keys (`home_machine` as
`"current"` or `<original_submitting_machine>`, `sharing_mode`, `fallback_machines`,
`offer_after_seconds`, plus `placement_mode`, `placement_machines`, and
`default_grouped_placement`) into `raw_request_digest`. In `1.5.0`, legacy CLI flags and legacy
YAML placement keys are removed in favor of canonical Fork B+ `placement`.

To prevent `IdempotencyConflict` when a client retries `--idempotency-key` or when `doctor` /
agent recovery reconciles an in-flight `preparing` or `committing` `v1.4.6` operation after
upgrading to `1.5.0`, `submission_request_matches_existing()` enforces a strict two-stage check:

1. **Exact digest match:** Return `True` immediately when `existing_digest == effective_request.raw_request_digest` (or matches the pre-activation `ranked=False` digest for historical `scheduling_model is None` operations).
2. **Bounded `v1.4.6` semantic + SHA-256 verification (`_matches_v146_persisted_digest`):**
   - Verify `target_group` and task count match `resolved_context`.
   - Resolve both the incoming `1.5.0` spec and the persisted `resolved_context.task_specs[i]` into canonical Fork B+ `(mode, machines)` using `original_submitting_machine` for `"current"` and require exact placement equivalence (allowing only the pre-activation grouped default transition on `scheduling_model is None` records).
   - Strip placement-only keys from the incoming task specs, reconstruct the bounded `v1.4.6` `"full"` and `"minimal"` raw-request shapes (with `"current"` vs `<original_submitting_machine>` `home_machine` representations), and require exact `SHA-256` equality against `existing_digest`.

This guarantees that genuine semantic differences (such as `run --group G` group-pool placement vs
`run --group G --worker g1` machine-pinned placement, or any command/resource/env/front change)
never conflate under the same idempotency key, while identical logical requests replay cleanly
across `1.4.6 -> 1.5.0`.

---

## Historical `1.3.x` member-projection lock transition (archived reference)

The section below records the historical transition through the `1.3.35` bridge (`1.3.16–1.3.18`),
where `group-ready-members-v1` originally selected the shared schema lock before `ranked-queue-v1`
replaced `.qexp/indexes/ready/` in `1.5.0`.

### Historical lock protocol (`1.3.16–1.4.6`)

Legacy roots used the exclusive schema lock for the whole submission and cleanup identity workflow
until `group-ready-members-v1` and `indexes/ready/group-members/state.json` reported
`group_ready_members.state: active`. Once active, narrow writers held a shared schema lock, keyed
idempotency lock, Group lock when applicable, and sorted Task locks.

| Release | Ordinary root behavior | Temporary behavior |
| --- | --- | --- |
| 1.3.16 | Active member-projection roots use the narrow protocol | Legacy roots retain the wide lock |
| 1.3.17 | Only active narrow protocol permits ordinary mutation | Restricted upgrader/repair may activate legacy roots |
| 1.3.18 | Narrow protocol only | Remove `QQTOOLS-COMPAT-0008` / `QQTOOLS-COMPAT-0009` markers and legacy path |

