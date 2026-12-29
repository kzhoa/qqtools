---
doc_type: spec
status: active
updated_at: 2026-12-24
archived_at:
---

# qexp Upgrade and Recovery Guide

Operational cutover runbook for the Format-7 L3 clean break, projection recovery (`admin check` /
`admin repair`), and historical anchor pointers for pre-Format-7 releases archived in git history.

## Queue and renewal update (Format 7)

Check the installed build against the deployment record or wheel SHA-256.
Released 1.5.1 and cleanup-compatible builds can report the same version.
For released 1.5.1 or unknown provenance, follow the
[L2 cleanup cutover](qexp_acceptance.md#format-7-cleanup-upgrade-from-151).
Stop all agents before replacing any installation. Install the same wheel
everywhere before restarting any agent. Apply the same barrier for rollback
across the cleanup boundary.

Between cleanup-compatible builds, the queue and renewal update targets L1.
Keep each agent and its local QXP2 workers on the same build. With separate
installations, run `qexp agent stop` on one machine, install with
`python -m pip install --no-index --no-deps --force-reinstall "$WHEEL"`,
verify the installed build against the selected artifact, then run
`qexp agent start`. Repeat per machine. For a shared installation stop all
agents using it before replacement. Roll back with the prior compatible wheel.
Obsolete versions can accumulate again. No project migration or training drain
is required. Qualify each interruption within one lease TTL with no lost
supervision or terminal updates before rollout.

## Queue Priority Update (Format 7, Owner-Approved L2)

- **Declared operational level:** **L2 (Coordinated agent stop)**, approved by repository owner `kzhoa` (no mixed-version active window).
- **Supported source versions:** Existing Format-7 installations (`1.5.0`–`1.5.3`) in place with **zero offline project migration** and **zero training drain** (`workload_continuity = true`). Source versions `1.5.0`–`1.5.1` also cross the existing [L2 cleanup cutover](qexp_acceptance.md#format-7-cleanup-upgrade-from-151).
- **Cutover procedure:**
  1. Pause new submissions and administrative writes.
  2. Stop all agents (`qexp agent stop`) on every host sharing the Project root (detached `runner` workloads continue uninterrupted).
  3. Install the identical new `qqtools` wheel on every host (`python -m pip install --no-index --no-deps --force-reinstall "$WHEEL"`).
  4. Start all agents (`qexp agent start`). Existing Format-7 records load with byte-identical default digests under [permanent sparse additive-default encoding](qexp_runtime_spec.md#116-queue-priority-and-sparse-format-7-encoding).
- **Rollback boundary:** Before any non-default `priority` (`high`/`low`) or `expedited=True` record is written, sparse encoding keeps written records readable by `1.5.3` (rollback via the same all-stopped L2 barrier; for `<= 1.5.1`, the existing `1.5.1` cleanup rollback barrier applies). Once any non-default `priority` or `expedited=True` record is written, rollback to pre-priority builds is unsupported (forward recovery only).

## Format-7 Clean-Break Cutover (Owner-Approved L3)

The clean-break Format-7 architecture replaces the legacy nested `schema/version.json`
layout, legacy `MachineRuntime` schema v1, `SOCK_SEQPACKET` project I/O workers,
SQLite local observation caches, historical Format 5/6 migration/upgrade coordinators,
and multi-version progress bridges with:

- **Flat Project schema (`schema/version.json`):** `{"name": "qexp-runtime", "format": 7, "minimum_reader_format": 7, "created_at": "..."}` (zero `required_capabilities` wrapper; fail-closed `FailClosedError` with `unsupported_project_format` or `corrupt_project_format` on any legacy Format 5/6 or nested-7 root). Persisted Project identity (`project/identity.json`) uses `canonical_shared_root`.
- **Local `MachineRuntime` schema v2:** `projects-registry.json` (`schema_version: 2`), single-file 10-state `LocalResponsibilityRecord` ledger, Option C single-file `preemptible-lease.json`, `AF_UNIX SOCK_STREAM` `QXP2` 4-slot isolated workers, and pure-stdlib wire-v3 `qqtools.qexp.progress` SDK (`QEXP_PROGRESS_PATH` -> `<MachineRuntime>/evidence/<project_id>/<attempt_id>/progress.json`).
- **Pure shared-FS CoW projections (zero SQLite):** `ScopeFence`-fenced CoW page stores for Ready, Dependency, and 6-view Format-7 Observation (`obs:00..0f`), removing `LocalObservationCache` and Local Lock Rank `90`.
- **Optional mount diagnostics (L1)** — Existing Format-7 reports need no migration. Upgrade and restart agents one machine at a time. Older clients and agents can still enforce the previous gate until upgraded. Run optional probes with matching versions on both endpoints.
- **`admin upgrade` shell:** `qexp admin upgrade` is a static Format-7 `NoActiveUpgrade` shell (`app/cli/parser.py`, `app/cli/handlers_mgmt_admin.py`). Argument requirements differ by action:

  | Action | Explicit `-p/--project` | Additional required option |
  | --- | --- | --- |
  | `status` | Optional *(when supplied, inspects target root and fails closed if missing, corrupt, or non-Format-7)* | — |
  | `advance` | No | — *(optional `--enable-idle-job-activation-writers`, `--enable-task-env-writers`)* |
  | `pause` | Yes | `--reason` |
  | `plan` | Yes | `--target` |
  | `apply` | Yes | `--repair-id` |
  | `validate` | Yes | `--repair-id` |
  | `resume` | Yes | — |

### Operational Compatibility Declaration

- **Normal & recovery level:** **L3** (workload drain; explicitly approved by repository owner `kzhoa`).
- **Supported in-place source versions:** None (archive-and-reinitialize clean break; no offline migration converter is shipped; legacy Format 5/6/nested-7 roots fail closed).
- **Mixed-version active window:** None (all legacy agents, runners, workers, and CLIs must be drained and stopped before switching package installations).
- **Workload continuity & interruption budget:** `workload_continuity = false` (drain required; operator-scheduled maintenance window).
- **Abort authority:** Repository owner or designated cluster operator may abort at any step prior to the last safe rollback point.

### L3 Cutover & Recovery Procedure

1. **Stop admission:** Pause groups/queues or stop submitting new workloads across all participating hosts.
2. **Drain running workloads:** Wait for active training Attempts to complete (or explicitly cancel/stop them) and stop every legacy agent (`qexp agent stop` on all machines).
3. **Verify zero legacy writers:** Confirm no legacy `qexp` agent, runner, worker, or CLI process remains alive on any host sharing the Project root.
4. **Snapshot dual roots & package version:** Record the currently installed `qqtools` version (`python -m pip show qqtools`) and create immutable backup copies of both each shared `<project>/.qexp/` root and each host's local `MachineRuntime` (`~/.qqtools/qexp-machine`).
5. **Upgrade package:** Install the Format-7 `qqtools` release on all participating hosts.
6. **Archive legacy roots & initialize Format-7 roots:**
   - Move aside or archive **both** each host's legacy local runtime root (e.g., `mv ~/.qqtools/qexp-machine ~/.qqtools/qexp-machine.legacy-bak`) **and** each shared legacy Project `.qexp` directory (e.g., `mv <project>/.qexp <project>/.qexp.legacy-bak`) before initializing at the same path.
   - On each host, initialize the local runtime root: `qexp agent init --machine <name>`.
   - Initialize a fresh Format-7 Project root: `qexp project init <project>`.
   - To diagnose shared storage, optionally run two-endpoint Class A qualification concurrently from two distinct physical hosts using the same `--probe-run-id`:
     - Host A: `qexp admin qualify-mount --project <project> --mode two_endpoint --role alpha --probe-run-id <run-id> --json`
     - Host B: `qexp admin qualify-mount --project <project> --mode two_endpoint --role beta --probe-run-id <run-id> --json`
     - Confirm both outputs report `"qualification_class": "class_a"` and `"qualified": true` (exit code `0`) for a passing diagnostic. *(Single-host tests and `single_host_simulation` mode validate probe logic only and never certify multi-host NFS/shared-FS semantics.)*
   - Enroll each host (`qexp project register <project>`) and start agents (`qexp agent start`).
7. **Verify health & ownership:** Run `qexp status --check`, `qexp doctor`, and `qexp doctor --project <project>` on every host before resuming submissions.

### Rollback Boundary & Forward Recovery

- **Last safe rollback point:** Until the first Format-7 write mutates a live production root (or while legacy roots remain archived separately from newly initialized Format-7 roots), operators may reinstall the recorded prior `qqtools` version, restore the snapshotted dual roots, and restart legacy agents.
- **Post-write forward recovery:** Once workloads have been submitted to a Format-7 root, rollback to legacy `1.4.x` (`v1.4.13` and earlier) is unsupported; resume interrupted setup or reconciliation forward using Format-7 `qexp doctor`, `qexp admin check`, `qexp admin repair`, and `qexp agent start`.

## Recovering Degraded Format-7 Projections

If `qexp status`, `qexp doctor`, or `qexp admin check` reports a degraded Ready, Dependency, or
Format-7 Observation projection (such as corrupt CoW pages, stale `ScopeFence` pending entries, or
out-of-range `rank-authority`), `qexp` fails closed on affected scheduling/indexed queries rather
than serving inconsistent state:

1. Inspect the Project read-only (never delete files under `.qexp/indexes/` or `.qexp/scheduling/`):
   ```bash
   qexp --project PROJECT_ROOT admin check --format json
   ```
2. Run resumable full-audit and projection rebuild from authoritative truth:
   ```bash
   qexp --project PROJECT_ROOT admin repair --format json
   ```
   Repeat while `complete=false` and `rerun_required=true`. The JSON envelope reports
   `complete`, `incomplete`, `healthy`, `outcome`, `rerun_required`, `scope`, `phase`,
   `phases_completed`, `next_cursor`, `budget`, authoritative `blocked_count`, bounded `findings`,
   `findings_omitted`, `next_due_at`, and `coverage`. Exit matrix: `completed` with `healthy=true`
   exits `0` (even with `--strict` and warnings); `partial` exits `0` (`1` under `--strict`);
   `blocked` (or non-zero `blocked_count`) exits `1`. Stop and inspect any `outcome=blocked`
   finding before continuing. See [qexp_maintenance.md](qexp_maintenance.md#retry-and-service-rules)
   for bounded audit stepping and `ScopeFence` compaction.
3. Restart the local agent (`qexp agent restart`) and confirm readiness via `qexp project status`.

## Historical Pointers (Pre-Format-7 Releases)

Pre-Format-7 rolling upgrade procedures (`1.3.x` and `1.4.x`, through `v1.4.13`) are retired by the
Format-7 L3 clean break and preserved in git history (`v1.4.13` and earlier tags). The headings
below remain as stable reference targets for historical `CHANGELOG.md` entries.

### One machine name per MachineRuntime

Since `1.4.1` (and retained in Format-7), every Project binding on a `MachineRuntime` uses its
single `agent.name` (`qexp agent init --machine NAME`). Renaming via `qexp agent name --set-to`
requires draining and removing bindings under another name first. Replacement hardware taking over
an expired registration initializes under that machine's name and registers explicitly with
`qexp project register PATH --adopt-existing`.

### Retired 1.4.0 offline Task ID migration (`QQTOOLS-COMPAT-0029`)

The `1.3.35 -> 1.4.0` single-Project offline Task ID converter (`qexp admin migrate` and
`qqtools.plugins.qexp.task_id_migration`) is removed in `1.5.0` (Format-7).
Pre-Format-7 installations follow the drained L3 clean-break cutover above.

### Updating CLI scripts for 1.4.x and 1.5.0

The canonical single-command CLI surface (Everyday `ps`/`queue`/`history`/`run`/`clone`/`show`/
`why`/`logs`/`cancel`/`retry`/`wait`/`gpus`/`cpus`/`notify`/`use`/`up`/`down`/`status`/`doctor`,
Management `project`/`agent`/`task`/`group`/`machine`, and `admin`) replaced legacy `1.3.x`–`1.4.x`
spellings (`--after` -> `--depends-on`, `--queued`/`--failed` -> `@queued`/`@failed`, unsuffixed
durations `--timeout 30m`, `--home-machine`/`--sharing` -> `--worker` / `task placement set`,
`task logs` -> `logs`, `admin repair identity --dry-run` -> `admin check --identity`, global
`--machine` assertion -> `--expect-machine`). See [qexp_cli_design.md](qexp_cli_design.md) for the
current grammar.

### Historical migration support matrix

Direct in-place upgrades from pre-Format-7 releases (`schema 5`, `schema 6`, `1.3.35` bridge,
and `1.4.x` through `v1.4.13`) are retired under the Format-7 L3 clean break starting in `1.5.0`.
Consult the `v1.4.13` release tag in git history for the historical `1.2.30`–`1.4.x` migration matrix
and use [Format-7 Clean-Break Cutover (Owner-Approved L3)](#format-7-clean-break-cutover-owner-approved-l3)
for all current deployments.
