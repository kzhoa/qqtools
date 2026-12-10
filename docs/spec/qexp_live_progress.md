# qexp live application progress

New Attempts publish v3 activity progress. The frozen live-progress selection
authorizes additional scoped and metric reports. The public Python API remains
`update`, `flush` and `Counter`. Producers using the wire format write only to
`QEXP_PROGRESS_V3_PATH`; see [V3 storage and whole-report selection](#v3-storage-and-whole-report-selection).

The v1 and v2 wire descriptions below document the read-only rollout transition
for already-running Attempts (QQTOOLS-COMPAT-0031). Outgoing runners keep their
original environment and an already-imported writer continues publishing.
An outgoing workload that first imports the upgraded helper after package
replacement can lose progress until its next Attempt supplies a v3 mailbox.
Older viewers may omit basic progress from a v3-only Attempt until their
package is upgraded.

## Outgoing v2 metric snapshots and independent viewer

This section describes v2 reports from outgoing runners, including their original
v1 compatibility contract.
Extended reporting is selected per Task; it adds no required execution
capability, training PTY, mandatory stdout/stderr sink, delivery acknowledgement,
or historical metric store. qexp owns display. A framework-neutral producer
offers already-computed CPU primitives, and no reader or renderer feeds back to
training. Supported rolling validation targets the released 1.3.21 source and
the next release. A 1.3.21 machine can operate on a project initialized by
1.3.21 during rollout. A project newly initialized by the next release already
requires `submission-group-publication-v1`, so 1.3.21 cannot join that new
project; this existing root-capability boundary is outside the progress
extension. Old/new producer, agent, Operation writer, and reader cases must
be exercised with installed source versions before claiming L1 continuity.

`progress.update(stage, current=None, total=None, unit=None, message=None,
metrics=None)` adds only the optional keyword `metrics`; `flush()` remains.
Without a v2 channel, metrics are ignored without inspection and v1 reporting
continues. Without either channel, update is a no-op. An invalid base rejects
the whole offer (`False`); metric-only errors can accept base progress with
explicit incompleteness. Return `True` still means only process-local handoff.
Updates replace the whole metric set, including when metrics is omitted or null.

The v2 producer wire payload has exactly nine fields: `protocol_version` (exact
integer 2), `update_id` (the v1 1–128 character ASCII identifier), `stage`,
`current`, `total`, `unit`, `message`, `metrics`, and `completeness`. Base fields
retain v1 types, control-character rejection, and UTF-8 byte limits (stage 64,
unit 32, message 1024); current and total are null or exact nonnegative signed
64-bit integers with current no greater than known total. Metric names match
`[A-Za-z_][A-Za-z0-9_.:/-]{0,63}`. Values are exact built-in signed-64-bit
integers or finite built-in binary64 floats; bool, null, strings, nested data,
Tensor/NumPy scalars, and custom conversions are rejected. A producer accepts
only a built-in dict, inspects at most its first 32 entries in insertion order,
and retains no mutable caller container. Cheap length/type guards precede
potentially costly primitive scans. Detected concurrent dict mutation rejects
the offer; callers must keep it stable during the call.

`completeness` has exactly `complete` (bool), `omitted_metrics` (nonnegative
signed-64-bit integer or null), and `reasons` (unique list from
`invalid_metrics`, `metric_limit`, `size_limit`). Complete requires zero
omissions and no reasons. Incomplete requires a reason and positive omissions
or null; null is allowed only with `invalid_metrics` and empty metrics.
`metric_limit` and `size_limit` require a known positive count. A bad metrics
container yields empty metrics, null omission count, and `invalid_metrics`.
Otherwise omissions equal original dict length minus retained entries; more
than 32 inputs adds `metric_limit`. The background writer removes accepted
metrics from the end until encoded payload fits 8 KiB, adds `size_limit`, and
discards a base that cannot fit. Readers strictly reject oversized records,
duplicate or unknown keys, invalid types/completeness, and more than 32 metrics
as a whole. They never perform producer-style partial normalization.

The outgoing runner provides `QEXP_PROGRESS_V2_PATH` only for a frozen-enabled Task with
a provisioned v2 context. The existing `QEXP_PROGRESS_PATH` and interval remain;
nested launch strips both path variables. The new local paths are
`progress/<attempt-id>/latest-v2.json`,
`progress-v2-contexts/<attempt-id>.json`, and
`progress-v2-observed/<attempt-id>.json`; the shared path is
`progress-v2/<task-id>/<attempt-id>.json`. Existing v1 paths and formats never
change. A single process singleton captures once and uses one latest slot and
one daemon writer for both outputs, deriving v1 and v2 with the same update ID.
Each output keeps independent success and 1/2/4/.../60-second failure backoff
bookkeeping. One failed output cannot force repeated writes of a successful
one. There is no atomic pair, guaranteed delivery, automatic writer respawn, or
new synchronous observation wait. Ordinary 30-second publication and 2-second
viewer refresh remain independent.

The v2 shared envelope has the same exact outer keys, identity, fencing, and
timestamps as v1 with outer `protocol_version: 2`. Its `progress` contains the
seven base/metrics/completeness fields, omitting inner version and update ID;
`source_update_id` remains outside. The complete shared record is at most
16 KiB. `advanced_at` changes only with stage/current/total/unit, while
`reported_at` may change for metrics. Agent projection is independent of
heartbeat/leases, uses the same per-Task advisory lock, context-first cleanup,
byte-bounded regular-file reads, and Attempt/registration authorization as v1.
Only enabled Attempts add v2 scanning state. Old cleanup may leave v2 files;
readers still reject cleaned Tasks and unauthorized Attempts.

For one authorized Attempt, compare valid v1 and v2 candidates by original
accepted `reported_at`, preferring v2 on a tie. Render one whole candidate. A
newer v1 has metrics unavailable; never join it to older v2 metrics. Failed v2
validation does not refresh v1 timestamps. Finite JSON preserves the existing
`progress` object and adds independent `progress_extended` with matching
status/reason conventions plus `selected_progress_version`. A viewer reads at
a bounded cadence, never acknowledges delivery, and can be killed or stopped
without affecting training. With no valid report it shows absence; with a read
or validation failure it shows an explicit unavailable reason; stale accepted
values keep their original age. Rich and text renderers expose the same data.

Acceptance includes a non-qPipeline producer with custom stage, known/unknown
total, metrics and message; old API and v1-only paths; exact protocol limits;
malformed wire cases; one-output failure; old/new package combinations;
Attempt/retry/registration mismatch; and Torch single-process/distributed
fixtures with unchanged steps, checkpoints, collectives, FDs, and outcomes.
Measure disabled/enabled throughput at 1/4/16 Tasks and 0/1/2 clients,
producer-call latency, CPU/RSS, I/O, and process/thread count. Measure
synchronized tail-step latency in one representative cell and briefly verify
the actual qexp viewer with read-only clients. Each matrix cell must take less
than ten minutes. The steady-state median throughput target is at most 3%
regression in repeated comparable runs; excessive noise or uncertainty at the
threshold is inconclusive, not a pass. Confirm that the selected GPU has no
unrelated compute process during accepted measurements. One bounded, stable
confirmation series may resolve an inconclusive cell; retain and report the
initial uncertainty rather than silently discarding it.

## Scope and ownership

This implements Phase 0 (TTY-aware automatic qPipeline rendering) and Phase 1
(attempt-scoped live progress). Progress is optional, best-effort **advisory
observation**, never execution truth. It cannot renew a lease, change a claim,
retry/cancel a Task, publish terminal truth, or release resources.

No Task/Attempt schema, required capability, CI workflow, or default `task list`
format changes. Old readers ignore the additional namespace; commands without an
accepted report show `Progress status: no_report` with a short explanation.

```text
application -> machine-local mailbox -> agent observation thread
                                    -> shared advisory snapshot -> task show
stdout/stderr -------------------------------------------------> attempt log
```

The runner validates launch authority first, releases launch authority locks,
then provisions only machine-local progress state. It never creates or writes a
shared progress path. The application receives `QEXP_PROGRESS_V3_PATH` and the frozen
`QEXP_PROGRESS_INTERVAL_SECONDS`; nested submissions have inherited progress
variables removed. Producers never choose a
Task ID, Attempt ID, fencing token, or machine registration generation.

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
is standard-library-only and does not import qexp scheduling or a training
framework. Without `QEXP_PROGRESS_V3_PATH`, `update()` is a no-op returning `False`.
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

## Outgoing v1 complete replacement protocol

```json
{
  "protocol_version": 1,
  "update_id": "a-new-identifier-per-publication",
  "stage": "train",
  "current": 7340,
  "total": 15000,
  "unit": "step",
  "message": "epoch 0"
}
```

Updates replace the whole state; omitted optional fields become null. `stage` and
`update_id` are required. Counts are null or nonnegative signed-64-bit integers
(not booleans); current cannot exceed a known total. Unknown totals and `0/0` are
valid, but `0/0` has no percentage.

Limits: 8 KiB wire record, stage 64 UTF-8 bytes, unit 32 bytes, message 1024
bytes, identifier 128 ASCII characters. NaN, Infinity, duplicate JSON keys,
unsupported versions, unknown payload fields, nested metrics, and control
characters are rejected. Readers bound bytes and refuse symlink/FIFO/device
payload files. Malformed reports never fail the application.

## Outgoing v1 local storage and cleanup fencing

The local project runtime holds:

```text
progress/<attempt-id>/latest.json       # application mailbox
progress-contexts/<attempt-id>.json     # runner-owned launch/process identity and frozen policy
progress-observed/<attempt-id>.json     # last accepted agent observation
progress-diagnostics/<attempt-id>.json  # bounded latest diagnostic
```

New contexts include `reporting_policy_version: 1` and `interval_seconds`. The
runner resolves those values once before local channel provisioning and injects
both `QEXP_PROGRESS_PATH` and `QEXP_PROGRESS_INTERVAL_SECONDS` into the
application. Provisioning itself performs no shared-root read. A context without
policy fields is the legacy-v1 interpretation during the transition and retains its original
agent projection cadence; restarting an agent does not resample project policy
for an existing Attempt.

The mailbox lives inside an Attempt-owned directory. Cleanup removes the context
first and then removes the entire Attempt mailbox directory. Advisory writers do
not create parent directories, so a late producer cannot recreate
`progress/<attempt-id>/latest.json` after cleanup removed its parent.

Local cleanup uses race-safe deletion (`missing_ok`/ignored missing directories)
rather than `exists() -> unlink()` sequences. Projector cache writes recheck the
context after replace and delete themselves if cleanup won the race.

## Shared projection and cleanup fencing

Shared readers consume:

```text
<shared-root>/progress/<task-id>/<attempt-id>.json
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

The progress observation loop is a dedicated daemon thread. Before it touches any
shared machine-registration state, it checks the project-local runtime for a real
producer mailbox (`progress/*/latest.json`). Projects that have never emitted a
progress update therefore add no progress-specific shared registration polling.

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

The dedicated `<shared-root>/progress-policy.json` record has version 1 and one
finite numeric `interval_seconds` value greater than or equal to 1. Missing
configuration resolves to the 30-second default. `show` reports the effective
value, whether its source is `default` or `configured`, and
`applies_to: new_launches`. Explicit commands reject malformed or unreadable
configuration; launch-time consumption falls back to 30 with a bounded local
diagnostic so advisory configuration cannot prevent execution. Configuration
writes use a dedicated lock and durable atomic replacement.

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

Run the focused feature suite:

```bash
./scripts/dev test \
  tests/unit/qexp/test_progress_policy.py \
  tests/unit/qexp/test_progress_protocol.py \
  tests/unit/qexp/test_progress_producer.py \
  tests/unit/qexp/test_progress_projector.py \
  tests/unit/plugins/qpipeline/runner/test_runner_contracts.py \
  tests/unit/plugins/qpipeline/runner/test_observation_plugins.py \
  tests/unit/plugins/qpipeline/runner/test_qexp_progress.py \
  tests/integration/qexp/test_live_progress.py \
  tests/integration/qexp/test_output_format.py \
  tests/integration/functional/test_runner/test_multi_eval_loaders.py \
  tests/integration/functional/test_runner/test_observation_collectives.py \
  tests/integration/functional/test_runner/test_progress_render_mode.py
```

Then run the related regression surface:

```bash
./scripts/dev test \
  tests/unit/qexp \
  tests/integration/qexp \
  tests/integration/functional/test_runner
```

Delivery status was reconciled on 2026-09-20 against dev commit
`3a5b39bebdf5f97958b0d15f6ab72374cb025630`, which includes the producer
concurrency hardening. All 10 live-progress Integration cases passed in the
retained full qexp run. That broader run had two unrelated test-boundary failures;
it is not reported as wholly green. Complete candidate preflight subsequently
passed (2,766 tests, two unrelated conditional skips), including Unit and
non-qexp Integration coverage. The promoted commit's
[Dev Preflight](https://github.com/kzhoa/qqtools/actions/runs/35488255866)
also passed. This closes the earlier pending post-hardening verification note;
it does not claim implementation of the deferred features below.

For the reporting-policy and usability extension, the focused suite passed 137
tests on 2026-09-20. Independent review found four cadence, large-value,
integration-fixture, and documentation defects; all were repaired, and follow-up
review reported no findings. The complete candidate preflight remains the
promotion gate rather than being claimed by this focused evidence.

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

Location is the selected current Attempt's physical machine/GPU allocation,
with an orphaned suffix when appropriate. A claim machine is not allocation
evidence; terminal placement is historical and is omitted. Missing evidence
never causes history fallback. Only explicitly requested dependencies are read.
Enriched views require a limit from 1 through 1000 or pagination.

### Producer integration

Select `--live-progress` for a new submission, or configure the Group default
before submission, and report explicit overall counters from the application:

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
show Clock difference. A selected v1/v2 or activity-only v3 report shows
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

V3 retains the exact v2 context/snapshot identity envelope with version 3.
The producer payload has protocol_version/update_id/activity/overall/metrics/
completeness. Activity has the existing stage/current/total/unit/message fields;
nullable overall has current/total/unit/label. Every key is required, unknown
keys reject, and metrics retain v2 omission semantics and bounds. Payloads
are limited to 8 KiB, snapshots to 16 KiB, metrics to 32. The local environment
variable is QEXP_PROGRESS_V3_PATH; mailbox progress/<attempt>/latest-v3.json,
context progress-v3-contexts/, cache progress-v3-observed/, shared snapshot
progress-v3/<task>/<attempt>.json and cadence progress-coordinator/v3/.

New offers write to the v3 channel. Overall-only
changes advance semantic observation; label/message/metric-only changes retain
advanced_at. V3 shares the v2 cadence state machine and the coordinator's
unchanged total work budget. Cleanup uses the existing Task progress lock and
retains existing durable cursor stages and artifact positions.

Human views select the newest authorized complete report by reported_at, with
higher version winning ties. They then prefer a higher version proven to be
the same update by full Attempt/process identity, fencing token, registration
generation, nonempty source ID and equal activity. The selected report retains
its original timestamp. Matching numbers alone are insufficient. A distinct
newer v1/v2 report replaces the older v3 report, including its overall/metrics.
Legacy JSON selectors remain v1/v2-only; additive progress_scoped and
selected_progress_protocol_version expose v3 without changing list JSON.

The L1 rollout installs the package and restarts the global agent one machine
at a time while workloads continue. New Attempts receive v3, including basic
progress with detail disabled. Already-running producers keep their existing
channels. The v1/v2 readers are registered for removal in 1.5.0 after verifying
that the supported outgoing Attempts no longer need them.


### Scoped-progress qualification status

The executable [released-source fixture](../../tests/fixtures/qexp_progress_rollout.py)
extracts a named release with `git archive`, verifies subprocess imports, records
source digests, and isolates its Project, machine runtime, home, temporary files
and tmux sockets. It uses deterministic injected GPU discovery and a bounded
`chronyc` provider fixture; it does not exercise physical accelerators or remote
filesystems. Run the two scenarios in fresh, short directories:

```sh
python tests/fixtures/qexp_progress_rollout.py --ref v1.3.22 --scenario new-attempt --output /tmp/qexp-v3-new
python tests/fixtures/qexp_progress_rollout.py --ref v1.3.22 --scenario rollout --output /tmp/qexp-v3-rollout
```

The 2026-10-03 `rollout` and `new-attempt` scenarios passed against released v1.3.22
(`fbb73594a2c502a3f3234c376f178ae7a3c5a8cb`) with candidate source SHA-256
`dec64f2d2438b4f333c4278d18770f35b14def0b61b7ec99fca82d33f7d6b4a1`
and fixture SHA-256
`e6729504943c1e14a50111fbae1efaaf07155a2a9fc415da26678bd0d59d701b`.
The source digest covers sorted Python source paths and bytes, as defined by the
fixture. Evidence includes the same PID and Attempt across agent restart,
continued v1/v2 reports accepted after restart, new v3 activation while the old
producer remains running, released-client reads and cleanup, frozen opt-out,
and convergence of offline completion after a second agent restart.

Qualification exposed existing restart defects: released manifests omitted their
reservation locator, healthy termination probes remained pending, and continuous
progress reset background fairness ahead of upgrade discovery. The delivery repairs
these while preserving strict shared authority checks and immutable registrations;
see [startup reconciliation](qexp_runtime_spec.md#173-agent-startup-reconciliation).
No compatibility break or manual recovery step is required for the protected
lifecycle-independence workflow.
