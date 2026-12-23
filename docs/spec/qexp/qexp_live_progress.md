# qexp live application progress

New Attempts publish wire `protocol_version = 3` activity progress. The submission-frozen
`live_progress` selection authorizes additional scoped and metric reports via
`QEXP_PROGRESS_DETAIL` (`"1"` / `"0"`). The public Python API (`qqtools.qexp.progress`) remains
`update`, `flush`, and `Counter`. Producers using the wire format write only to
`QEXP_PROGRESS_PATH` (`<MachineRuntime>/evidence/<project_id>/<attempt_id>/progress.json`); see
[V3 storage and whole-report selection](#v3-storage-and-whole-report-selection).

Live agents and viewers observe only wire `protocol_version = 3` progress records.

## Wire bounds and completeness contract

Producer offers are complete replacements (`update_id` 1–128 ASCII chars; `stage`
≤ 64 UTF-8 bytes; `unit` ≤ 32 bytes; `message` ≤ 1,024 bytes; `current` and
`total` null or nonnegative signed 64-bit integers with `current <= total` when
known; `0/0` valid with no percentage). Control characters, `NaN`/`Infinity`,
duplicate/unknown keys, booleans as counts, and symlink/FIFO/device payload files
are rejected.

Optional `metrics` accepts only a built-in `dict` (never mutated by the caller
during the call), inspecting at most the first 32 entries in insertion order.
Metric names match `[A-Za-z_][A-Za-z0-9_.:/-]{0,63}`. On the serialized wire
format, metric values must be exact signed 64-bit JSON integers or finite
binary64 floats (booleans, `null`, strings, and nested containers are rejected);
the Python producer (`capture_metrics()` / `_coerce_scalar_metric()`) accepts
built-in scalars as well as supported NumPy integer/floating scalars (including
0-D numeric arrays) and CPU-only 0-D PyTorch tensors and converts them into
those JSON primitives (ignoring non-CPU/CUDA tensors with a warning to avoid GPU
synchronization). `completeness` carries exact `complete` (bool), `omitted_metrics`
(nonnegative int or null when `invalid_metrics` yields empty metrics), and
`reasons` (subset of `invalid_metrics`, `metric_limit`, `size_limit`). The
background writer drops trailing accepted metrics until the encoded payload fits
8 KiB (adding `size_limit`), and discards a base that cannot fit. Shared snapshots
are capped at 16 KiB. Readers strictly reject oversized or malformed records as a
whole without partial normalization.

Each Attempt's mailbox lives under an Attempt-owned local directory; cleanup
removes the context first and then deletes the mailbox directory with race-safe
deletion (`missing_ok`) so late producers (which never create parent directories)
cannot recreate cleaned mailboxes. Projector cache writes recheck context
existence after replace and delete themselves if cleanup won the race.

## Scope and ownership

This implements Phase 0 (TTY-aware automatic qPipeline rendering) and Phase 1
(attempt-scoped live progress). Progress is optional, best-effort **advisory
observation**, never execution truth. It cannot renew a lease, change a claim,
retry/cancel a Task, publish terminal truth, or release resources.

`TaskAggregate.live_progress` (frozen per-Task boolean) and `GroupObservationPolicy`
(`live_progress_mode: "off" | "on"`, `source: "default" | "configured"`) are part of the
single pre-release Format-7 L3 clean-break schema (`feat/qexp-v2-clean-break`). No required
capability, CI workflow, or default `task list` format changes are introduced; commands
without an accepted report show `Progress status: no_report` with a short explanation.

```text
application -> machine-local mailbox -> agent observation thread
                                    -> shared advisory snapshot -> task show
stdout/stderr -------------------------------------------------> attempt log
```

The runner validates launch authority first, releases launch authority locks,
then provisions only machine-local progress state. It never creates or writes a
shared progress path. When policy validation succeeds, the application receives
`QEXP_PROGRESS_PATH`, the frozen `QEXP_PROGRESS_INTERVAL_SECONDS`, and
`QEXP_PROGRESS_DETAIL` (`"1"` or `"0"` from the Task's submission-frozen
`live_progress` boolean); nested submissions have inherited `QEXP_PROGRESS_*`
variables stripped. Producers never choose a Task ID, Attempt ID, fencing token,
or machine registration generation.

The agent observation thread is the sole shared progress writer. Shared progress
writes are fenced independently from Task/Attempt authority and cannot delay the
agent heartbeat or lease-renewal threads.

## Python API

```python
from qqtools.qexp import progress

for completed in range(1, 101):
    do_work()
    progress.update(stage="indexing", current=completed, total=100, unit="shard")
progress.flush()
```

The supported application surface is `update()` and `flush()`. The implementation
is standard-library-only (`src/qqtools/qexp/progress.py` and `_wire_v3.py`) and
does not import qexp scheduling or a training framework. Without
`QEXP_PROGRESS_PATH`, `update()` is a no-op returning `False`.
String fields accept strings and string subclasses (including `StrEnum`); the
producer extracts plain text without invoking overridden conversion methods.
Arbitrary objects are not implicitly converted to text.
The return value means only that a latest-value report was accepted in process;
it does not prove that the value reached disk, the agent, or a viewer.

One process singleton owns one daemon writer. qPipeline uses the same singleton
rather than creating a second writer, so framework facts and explicit user calls
cannot race as independent mailbox writers. `flush()` closes the singleton; if
the daemon is still blocked in filesystem I/O after the bounded timeout, the
closing reporter remains the singleton sentinel and new reports are rejected
until that daemon actually exits. This preserves both bounded shutdown and the
single-writer invariant.

An explicit application `flush(timeout=...)` retains its bounded wait for a final
write. qPipeline's automatic connector cleanup and its process-exit handler only
request close and do not wait for a blocked writer or handoff lock. The last
advisory position may therefore be absent when training exits; training success
and failure are independent of delivery.
Processes that use only the public `update()` retain the bounded exit flush;
the nonwaiting exit policy applies after qPipeline has accepted a managed report.

Application updates use a non-blocking state lock and never perform mailbox file
I/O on the application thread. The first accepted update may pay normal Python
thread-startup cost. There is one pending latest-value slot, not an unbounded
queue. Ordinary local writes use the Attempt's reporting interval, including
stage and message changes. The default is 30 seconds. One initial write and one
final flush may bypass the ordinary interval; repeated flushes and unchanged
values do not create recurring writes. Intermediate updates and short stages may
be lost under this latest-value contract.

Only canonical global rank zero should report. The helper recognizes `RANK`,
`SLURM_PROCID`, and `OMPI_COMM_WORLD_RANK` without importing torch. An inherited
reporter is disabled after fork. This is not a multi-writer election protocol.

## Shared projection and cleanup fencing

Shared readers consume:

```text
<shared-root>/progress-v3/<task-id>/<attempt-id>.json
```

The runner never creates this namespace. Immediately before a shared write the
agent acquires a dedicated per-Task advisory progress lock, revalidates current
Task/Attempt authority and machine registration eligibility, creates the shared
progress directory if still valid, then atomically replaces the snapshot.

Task cleanup marks the Task as cleaning through the existing authoritative
workflow and later acquires the same progress lock before removing the shared
Task progress directory. Therefore:

- a projector that wins the progress lock first finishes before cleanup removes
  its result;
- a projector that arrives after cleanup was marked fails revalidation and does
  not recreate the directory;
- cleanup and projection never rely on a racy `exists() -> unlink()` contract.

The progress lock is not a Task/Attempt authority lock. Projectors never acquire
Task/lease locks, never renew a lease, and never mutate execution truth.

## Projection identity and fencing

The shared snapshot contains:

- runner-derived Task/Attempt/launch/process identity;
- current Attempt fencing token;
- **machine registration generation** owned by the projecting agent;
- source update ID and agent sequence;
- `reported_at` and `advanced_at`;
- normalized progress payload.

The machine registration generation is not producer-controlled. Each
`ProgressProjector` is permanently bound to the registration generation of the
agent binding that created it. Before every shared write, the agent checks that
that binding is still write-eligible.

Running-task readers require both the current Attempt fencing token and the
current shared machine registration generation. If a machine registration is
superseded in the narrow check-to-write window, an old-generation snapshot may
briefly exist on disk but a running reader rejects it. Terminal snapshots keep
registration generation as provenance but are not invalidated by a later machine
adoption, preserving historical final progress.

Retry isolation remains Attempt-scoped: queued retry never displays the previous
Attempt as current progress. Terminal Task publication deliberately clears
`current_attempt_id`, so terminal progress is joined using the preserved current
Attempt number and its AttemptRecord.

## Polling and I/O behavior

The progress observation loop runs as a bounded agent lane (`agent/progress_mailbox.py`).
Before it touches any shared machine-registration state, it checks the local
evidence directory for a real producer mailbox
(`<MachineRuntime>/evidence/<project_id>/<attempt_id>/progress.json`). Projects
that have never emitted a progress update therefore add no progress-specific
shared registration polling.

Projects are rotated and local contexts are processed with bounded work per
cycle. Cheap machine-local file signatures avoid reparsing unchanged producer
mailboxes. For new policy contexts, producer mailboxes, accepted-observation
caches, and shared snapshots each apply the same per-Attempt interval to ordinary
successful replacements. A changed mailbox remains one pending latest value
until the observation-cache slot is due; the cache is persisted before the
corresponding shared publication can use its acceptance timestamp.

Stage and message changes do not bypass the interval. Each output permits one
bounded initial and one bounded final publication per continuous Attempt
lifetime. Restarted projectors restore accepted identity and timestamps, defer
ordinary publication by the interval plus a stable Attempt-derived phase, and do
not replay the initial exception. Missed slots do not cause catch-up bursts.
Diagnostics are coalesced per Attempt for at least `max(60, interval)` seconds.
These rules reduce per-Attempt load; they do not create a project-wide I/O quota
or a visibility deadline.

Advisory snapshots use same-directory temporary files and `os.replace` without
file/directory fsync. This primitive is intentionally separate from authoritative
`runtime.store.atomic_replace`.

## Freshness and presentation

`qexp show TASK_ID` adds Progress status, Stage, Progress, Message,
Progress reported, and Progress advanced. JSON contains a separate top-level
`progress` object. Its legacy `status` remains `available|unavailable`; additive
fields are `observation_state` (`pending|no_report|available|unavailable`) and a
nullable `reason`.

The bounded reason codes are `not_started`, `no_snapshot`, `invalid_snapshot`,
`read_failed`, `identity_mismatch`, `cleanup`, and `unknown`. A queued Task with
no current execution is pending. A selected Attempt with no snapshot is
`no_report`, which does not claim that the application lacks integration. Invalid
identity, cleanup, malformed data, or an evidenced read failure is unavailable.
Only an accepted and currently authorized snapshot is available. A queued retry
never falls back to its preceding Attempt, and age alone never changes state.

`reported_at` advances when the agent accepts and checkpoints a newly observed
producer `update_id`. It is not the producer call time, query time, or an
unchanged republish time. `advanced_at` changes only when
stage/current/total/unit changes; message-only updates do not count as business
advancement. Agent restart, configuration changes, repeated reads, fencing-token
recovery, or registration metadata alone do not fabricate progress time.

Human output renders each accepted timestamp as an absolute UTC time with a
relative age. Clock differences never produce a negative age: the absolute time
is retained and the relative part becomes `unknown (clock difference)`. A
last-good shared snapshot remains available while it still passes current
identity checks, even if a later local reporting operation failed. With no valid
snapshot, the CLI fabricates neither timestamp nor freshness.

These timestamps are observations, not a health verdict. No stale threshold,
automatic cancellation, speed, or ETA is included in Phase 1.

## qPipeline

A rank-zero best-effort observation plugin consumes committed runner facts. It
shares the process-level reporter used by `qqtools.qexp.progress.update()` calls
from user code. There is no qPipeline-owned Reporter and no second mailbox writer.
A configured v3 channel on rank zero creates this connector.

`train_runner(..., *, observation_plugins=None)` selects the explicit default
integration providers. An empty sequence disables optional connectors; a
nonempty sequence uses exactly those factories in order. Existing built-in
rendering and checkpoint observers remain active. Each factory receives a
read-only `ObservationContext` with rank, max steps, and max epochs, then returns
an inactive result or an instance with a stable identifier, immutable
event/callback subscriptions, and `close()`. Optional plugins may subscribe to
committed facts with best-effort callback failure handling. They cannot subscribe
to `progress_tick`, `table_update`, or control events, because those events can
change metric-reduction demand or execution policy. A failed plugin is skipped
atomically; acquired instances close in reverse order. Callback failures disable
the failing callback while peers continue. Plugins must perform only bounded
primitive extraction and nonblocking handoff in synchronous callbacks; the
interface does not preempt arbitrary Python callback code.

Training uses optimizer `global_step`, reliable `max_steps` when available, and
`unit=step`. Human messages use one-based active epoch and batch positions while
preserving the optimizer counter, for example `Epoch 4/10 · Batch 40/100`.
Completed epoch boundaries are labeled completed rather than inventing an active
batch position.

Evaluation orchestration emits internal loader/model boundary facts before each
loader starts, including empty loaders. The facts identify validation/test,
loader name or zero-based fallback index, and standard/EMA model variant. The
adapter reports counts per loader and emits no invented completion for an empty
loader. After evaluation it restores the latest known training context. The
adapter never reads Rich/Tqdm renderer state, and external producers continue to
use the framework-neutral progress API with optional declared overall scope.

`evaluation_batch_committed` is a rank-local fact emitted after each successfully
processed evaluation loader iteration, including a dedup padding iteration. It
contains only validation/test stage, epoch, global step, zero-based batch index,
and loader-local total batches. It carries no metrics or tensors and adds no
distributed reduction. The connector maps its index to one-based progress using
the matching loader and standard/EMA context. A missing matching start falls back
to the fact counters without a loader message. A failed evaluation emits no
synthetic completion; count alone does not mean its metric aggregation succeeded.

## Project reporting policy

The project-level commands are:

```bash
qexp project config show progress
qexp project config set progress --interval 30
```

The dedicated `<shared-root>/project/progress-policy.json` record carries
`schema_format: 7`, `enabled` / `live_progress_mode`, and one finite numeric
`sample_interval_seconds` value greater than or equal to `1`. Missing
configuration resolves to the `30.0`-second default (`DEFAULT_PROGRESS_INTERVAL_SECONDS = 30.0`
across Project config, App policy, and SDK fallback; explicit values such as `5.0s`
remain valid). `show` reports the effective value, whether its source is `default`
or `configured`, and `applies_to: new_launches`. Explicit commands reject malformed
or unreadable configuration. At launch time, `entry/runner.py` enforces **fail-closed
no-mailbox** semantics: if reading or validating `project/progress-policy.json`
times out or encounters malformed data, or if the local
`<MachineRuntime>/evidence/` directory fails symlink/safety checks, the runner
omits `QEXP_PROGRESS_PATH` (granting no progress mailbox rather than risking a
silent override of a `disabled` policy or unsafe local path) while allowing the
Attempt itself to launch normally. Configuration writes use `SharedLockRank.PROJECT_CONFIG`
(`locks/project-config.lock`) and durable atomic replacement.

The runner freezes the effective value at first successful provisioning of each
new Attempt. Changes apply to later launches, including retries, but never rewrite
running contexts. Inherited progress variables are removed before a nested
launch. Updated agents preserve legacy contexts without policy metadata, while
old agents may ignore the new advisory metadata; configured end-to-end cadence
therefore requires a new launch with both updated producer and agent code.

The interval controls write frequency, not arbitrary application I/O and not a
visibility service-level agreement. Independent producer and agent stages,
bounded scans, lock contention, and filesystem latency can delay visibility by
more than one interval. Initial/final exceptions can also create bounded startup
or shutdown bursts.

Deterministic scale acceptance uses 1,000 continuously changing synthetic
Attempts over the half-open 10T ordinary window after initialization. Each
producer, observed-cache, and shared output made exactly 10,000 ordinary
replacements (10 per Attempt). The measured one-second peaks were 43 producer
and 46 cache/shared replacements at T=30, and 26 producer and 29 cache/shared
replacements at T=60. Lifecycle exceptions are counted separately; these
controlled-clock distributions are not a filesystem IOPS guarantee.

Automatic rendering probes actual streams: Rich requires stdout TTY, tqdm uses
stderr TTY, otherwise auto resolves to plain. Explicit renderer requests retain
existing dependency fallbacks. This does not redesign plain-log verbosity.

## Validation

Run the focused live-progress suite:

```bash
./scripts/dev test \
  tests/unit/qexp/app/test_formatting_and_progress.py \
  tests/unit/plugins/qpipeline/runner/test_runner_contracts.py \
  tests/unit/plugins/qpipeline/runner/test_observation_plugins.py \
  tests/unit/plugins/qpipeline/runner/test_qexp_progress.py \
  tests/integration/qexp/app/test_progress_sdk.py \
  tests/integration/qexp/entry/test_entry_runner.py \
  tests/integration/functional/test_qpipeline/test_qexp_live_progress.py
```

Delivered observation: `qexp show TASK_ID --watch` repeatedly presents the existing
Attempt-scoped snapshot with refreshed relative ages. It does not change reporting cadence,
infer completion, or provide a structured event stream, and therefore rejects `--format`.
`qexp logs` and `logs --follow` preserve raw application bytes on stdout while qexp
diagnostics and stream boundaries use stderr. Continuous JSON/events, FD transport,
history, ETA, multiple streams, stale policy, stdout parsers,
and third-party framework adapters remain deferred.

## Scoped progress and Task lists

```bash
qexp task list --group experiment --view progress
qexp task list --group experiment --view placement
qexp task list --fields state,reason,dependency
qexp task list --view overall
```

`--view` and `--fields` are alternatives for human output, and cannot accompany
`--format=json`. `default` keeps the existing table. Explicit field lists are
ordered, with `task` inserted first. Progress includes Task, State, Overall,
Activity, Report age and Location. Placement includes Task, State, GPUs, Home,
Queue and Location. Overall includes Task, State, Overall and Location.
`task list --help` lists all available fields. Continuation commands preserve
the normalized presentation; changing fields does not invalidate a cursor.

New views preserve all selected fields at narrow widths by wrapping or using
labeled blocks. IDs remain complete and copyable. Names are limited to 32
display cells, messages and reasons to 48; an ellipsis and a Project-aware
`show TASK_ID --details` action expose shortened content. Redirected tables
are deterministic and unwrapped. Numbered legends distinguish unavailable
observations from failed Tasks, deduplicate the reason and provide a read-only
next action. Existing blocked/failed Task reasons need no log reads.

Location is the selected current Attempt's physical machine/GPU allocation.
Active/current `orphaned` Attempts are retired and fail closed. A claim machine
is not allocation evidence; terminal placement is historical and is omitted.
Missing evidence never causes history fallback. Only explicitly requested
dependencies are read. Enriched views require a limit from 1 through 1000 or
pagination.

### Producer integration

New and unconfigured Groups default to `live_progress_mode = "off"`
(`effective_live_progress = false`). Opt in per submission with `--live-progress`,
or enable the Group default beforehand with `qexp group set <NAME> --live-progress`
(`"on"`). Explicit submission intent freezes in the `PREPARED` manifest while
inheriting grouped submissions freeze the authoritative Group default under
`SharedLockRank.GROUP` (`40`) on `Group.pending_submission` and the `COMMITTED`
manifest (`invocation > task > manifest defaults > Group default > false`,
surviving finalization recovery and retries), then emit `QEXP_PROGRESS_DETAIL`
(`"1"` / `"0"`) whenever a launch receives a mailbox. Report explicit overall counters from the application:

```python
from qqtools.qexp.progress import Counter, update, validate_update

training = Counter(current=33574, total=42000, unit="step", label="Training")
errors = validate_update(stage="train", current=33574, total=42000,
                         unit="step", overall=training)
assert not errors
update(stage="train", current=33574, total=42000, unit="step", overall=training)
update(stage="validation", current=184, total=256, unit="batch", overall=training)
update(stage="test", current=8, total=10, unit="batch")
```

Jobs running in a foreign virtual environment or container that import `qqtools.qexp.progress` must have `qqtools` installed in that job environment (or explicitly configured on `PYTHONPATH`); the machine agent no longer propagates its own `PYTHONPATH` or `PYTHONFAULTHANDLER` into launched user processes.

Use validation while integrating, rather than on every step. Errors identify
invalid fields; an empty tuple proves input validity only. Next check launch
configuration and `show TASK_ID --details`. `update` returning True means
accepted in process, not durable publication. No channel, rejected offers and
invalid inputs return False. Metric omission remains valid input.

Each offer replaces the whole report. The last example clears overall scope.
Carry a known training counter explicitly during validation; standalone
evaluation needs no training counter. Counts represent completed work, so an
active first epoch is not one completed epoch. Counter construction stores
fields without validation; malformed values safely reject at offer time.

Overall and Activity remain separate even if their numbers match. Counters
show percentages first, with comma-grouped counts. Rounding incomplete work
to 100 displays `<100%`; only positive exact completion displays `100%`. Zero
and unknown totals produce no percentage. Training at 100% can coexist with
validation and a running Task. No counter controls Task outcome.

Report age uses agent acceptance time, never refresh/publication time or
producer time. It is not a heartbeat or stall detector. Future timestamps
show Clock difference. An activity-only v3 report shows
Not provided for Overall. A validated frozen opt-out shows Not enabled for
Overall; without `--live-progress`, `qpipeline` skips Push SDK registration
and zero-overhead Push writes, and `qqtools.qexp.progress.update()` coalesces
in-window intermediate ticks in an unlocked `time.monotonic()` fast-path
(flushing first ticks immediately and auto-bypassing on `stage` transitions or
`current == total`). Missing legacy policy means unknown, with a diagnostic
rather than an opt-out claim. Queued Tasks show Not started, active Attempts
No report yet when neither Push nor Pull finds progress, and terminal Tasks
without reports No report recorded. Existing processes cannot gain a Push
channel by changing policy or restarting an agent.

### Pull-first log-tail fallback and precedence

Readers (`ps`, `task list`, `show`, `show -w`) enforce strict **Accepted Push >
On-Demand Pull > No report yet** precedence without mixing sources. Any
accepted Push report always wins (never merged with Pull), and any Push
`unavailable` failure (`identity_mismatch`, `invalid_snapshot`, `read_failed`,
`cleanup`) is never masked by Pull. Only when an active `running` Task's current
Attempt (`starting`/`running`) has `no_report` does the reader perform a
bounded, read-only, symlink-safe (`O_NOFOLLOW`, `<= 64 KiB` tail, bounded
wall-clock budget) on-demand log-tail parse over ordered `(1) qpipeline`
rank-0 non-TTY lines and `(2) tqdm` bars. Detailed views (`show --details`,
`show -w --details`) report `Progress source: sdk` or `Progress source: log`.

### V3 storage and whole-report selection

The producer payload carries wire `protocol_version = 3` JSON with required keys
`protocol_version`, `update_id`, `activity`, `overall`, `metrics`, and
`completeness`. `activity` carries `stage`, `current`, `total`, `unit`, and
`message`; nullable `overall` carries `current`, `total`, `unit`, and `label`.
Every key is required, unknown keys reject, and metrics retain omission semantics
and bounds. Payloads are limited to 8 KiB, shared snapshots to 16 KiB, and
metrics to 32. The local environment variable is `QEXP_PROGRESS_PATH`, pointing
to `<MachineRuntime>/evidence/<project_id>/<attempt_id>/progress.json`; shared
snapshots live at `<shared-root>/progress-v3/<task-id>/<attempt-id>.json`
(serialized by `SharedLockRank.PROGRESS_PROJECTION = 75` at `locks/progress/<task-id>.lock`).

New offers write to the `QEXP_PROGRESS_PATH` mailbox. Overall-only changes advance
semantic observation; label/message/metric-only changes retain `advanced_at`.
Cleanup uses `SharedLockRank.PROGRESS_PROJECTION` and removes local evidence
under `LocalCleanupPort` before retiring the Task.

Human views select the authorized wire-v3 report (or on-demand log-tail fallback
when no Push report is present). Additive `progress_scoped` and
`selected_progress_protocol_version` expose wire v3 without changing list JSON.

New Attempts receive wire-v3 reporting whenever `project/progress-policy.json`
permits it, including basic progress with detail disabled (`QEXP_PROGRESS_DETAIL=0`).
Restart and reconciliation boundaries follow
[startup reconciliation](qexp_runtime_spec.md#173-agent-startup-reconciliation).
