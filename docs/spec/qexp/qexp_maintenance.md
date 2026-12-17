# qexp resumable maintenance

qexp separates routine recovery, explicitly targeted repair, and full-history
audit. Routine service consumes durable active obligations and affected
projection regions. It does not enumerate retained Task or operation history.
A targeted repair certifies only its declared object or partition. A full audit
may read all retained authoritative truth, but its capture and audit cursors are
durable and every invocation is bounded.

## `admin repair` compatibility contract

`qexp --project PATH admin repair` remains the explicit whole-Project repair
operation. The resumable implementation does not silently narrow an existing
successful repair to active records. A new invocation either creates a durable
full-audit request or attaches to the current unfinished request. Completion
certifies every phase in that request's captured scope; writes after its capture
watermark are successor work.

`--max-work-items` retains its integer range of 1 through 64. It limits semantic
items across the complete invocation, rather than granting that allowance to
each nested phase. A source record costs one item before it is examined,
including skipped, invalid, terminal, and replayed records. A durable capture,
empty-phase transition, descriptor initialization, or completion proof also
costs one item when it advances persisted work.

A partial non-strict invocation retains exit status 0 for compatibility and
sets `complete=false`, `outcome=partial`, and `rerun_required=true`. With
`--strict`, the same incomplete result exits 1. A genuine blocked repair exits
1 in either mode. Human output never describes a partial slice as a completed
repair.

JSON results retain the established repair fields and add:

- `scope.kind`, `scope.capture_id`, and `scope.work_generation`;
- semantic-item, filesystem-operation, elapsed-time, remaining-budget, and
  exhaustion evidence under `budget`;
- the current `phase` and phase-specific `cursor`;
- a bounded `deferred_phases` page and its total count;
- `next_due_at`; and
- `remaining_work`, which is `null` when no captured inventory supports an
  estimate.

Remaining budget is not an estimate of remaining work.

## Invocation ledger

One ledger starts before descriptor resolution and covers setup, capture,
operation reconciliation, projection validation and rebuild, and final status.
The default limits are the requested semantic-item count, 256 initiated
filesystem operations, and a 50 ms cooperative admission deadline. Context
resolution, bounded descriptor loading, lock handling, one admitted checkpoint
commit, and bounded rendering cost no semantic items, but still consume the
operation and elapsed-time budgets.

Before descriptor or execution-context resolution, the caller admits the first
semantic step by reserving its worst-case operations together with setup and
status costs. Outbox service transfers that same reservation to full audit;
subdivision transfers existing allowance without resetting the deadline or
increasing the operation limit. Each later semantic step independently reserves
the maximum operations required for its safe checkpoint. Unused reservations are
released. After the deadline, no new semantic step is admitted; the already
admitted first step may finish its work and reserved commit and report an overrun. This is not a hard syscall
timeout. Indefinitely blocked I/O requires separate execution isolation.

An N=1 invocation can advance every phase over repeated calls. It may initialize
one descriptor, examine one source record and checkpoint its cursor, advance one
empty phase, or commit one completion proof. No phase runs an unmetered
transition loop, and ready-index reconstruction no longer loops to completion
inside one repair invocation.

## Runtime ownership boundaries

`runtime.maintenance` is the stable internal entry surface for existing callers.
Full-audit orchestration owns capture, phase rotation, successor policy, ordered
audit checkpoint publication, and repair progress. Outbox service orchestration
separately owns due-work selection, prepared producer handoff, and per-kind
descriptor outcomes. A full audit selected from the outbox delegates to the same
full-audit implementation used by explicit repair and retains the caller's
invocation ledger.

Bounded domain steps accept only their required continuation and context and
return explicit progress and evidence updates. They do not import full-audit,
outbox-service, repair-command, or CLI orchestration. Cleanup's bounded domain
step likewise belongs to the runtime rather than the cleanup command module.
These dependency rules are enforced by runtime-organization tests.

Audit descriptor validation and checkpoint publication stay
cohesive with full-audit orchestration. One checkpoint operation preserves the
existing descriptor-write, current-pointer publication, and outbox synchronization
order; these separate durable writes are not claimed to be atomic.

## Descriptor identity and persistence

The shared descriptor identity is
`(project_id, kind, target_id, work_generation)`. Machine-local work additionally
includes runtime and registration generation. There is no maintenance authority
epoch. The Project activation epoch and sequence identify wake transport only.

Operation-backed work uses its immutable operation ID as both `target_id` and
`work_generation`. Repeatable projection repair and audit requests allocate one
maintenance-only request token with the existing identifier allocator. Tokens
have no ordering meaning. A current-target pointer and durable retirement or
supersession evidence fence older work.

Descriptors live under `operations/maintenance-v1/` and contain their identity,
source capture or revision, applicable projection/build generation, phase,
cursor, monotonic progress revision, last meaningful progress, due time, retry
count, sanitized failure evidence, and lifecycle state. Descriptor records are
bounded to 64 KiB. Missing or untrusted identity is unknown work requiring
scoped reconstruction; it never means complete.

The JSON identity index, active or retired descriptor, immutable queue-slot
record, and `queue.json` active-slot table are authoritative recovery evidence.
`queue.json` is protected by the maintenance outbox lock, tracks `next_position`,
`revision`, `selection_revision`, active slot mappings, due order,
negative scan position, remaining entries and earliest delayed due time, and may be reconstructed
from immutable JSON queue slots and active descriptors if absent. Every enqueue,
state/due-time update, and retirement advances `selection_revision`, allowing
process-local `select_due_work` polling to skip redundant reads when idle or
delayed. Legacy `queue-index.sqlite3` files are retired under the outbox lock
during L2 upgrade.

Selection releases the outbox lock before execution. A consumer settling a
step through the service must match the selected descriptor progress revision
under the lock. A late result cannot rewind a peer checkpoint, postpone it,
or retire the newer revision. Full audit owns its own checkpoint synchronization.

Descriptor preparation writes immutable JSON slot evidence first, commits the
active-slot allocation in `queue.json`, writes the active descriptor, and
publishes its identity index before the authoritative mutation. A retry after
any interrupted preparation reattaches to that exact identity and queue
position; it does not allocate a duplicate slot.
A prepared descriptor is not executable until the matching truth mutation is
provable. After truth commits, activation publishes a recoverable Project wake
transaction before advancing the descriptor revision. Its bounded reason is
`mw:<descriptor-identity-sha256>:<progress-revision>`. A crash before explicit
activation is recovered from kind-specific truth evidence; a descriptor with
no such proof remains prepared and retries rather than applying an uncommitted
intent.

When the authoritative mutation itself publishes the business wake, its activation
transaction first persists the pending wake and then marks the prepared descriptor
with `cursor.activation_mode=business` before changing authoritative truth. The
producer and prepared-descriptor recovery then advance the descriptor silently:
they must not publish a second `mw:*` wake that overwrites the business reason.
Crashing before the activation transaction leaves no marker and recovery publishes
the ordinary `mw:*` wake. Crashing after the marker therefore keeps
both the committed wake and enough durable provenance to recover the descriptor.
Later meaningful maintenance progress may publish its ordinary descriptor wake.

Agent and CLI advancement use the existing authority locks plus current-work
and projection/build fences. Effects and replay evidence commit before cursor
advancement. If an indexed active descriptor loses its latest JSON progress,
the immutable initial queue slot supports fail-closed intervention; recovery
never resets it to the initial cursor. Terminal retirement writes the retired
descriptor first, flips the identity index second, then removes active queue
evidence. Recovery adopts a terminal descriptor left before the index flip.

Completed or superseded evidence remains until every relevant activation
consumer permits compaction, or an authoritative checkpoint retains outstanding
descriptors and retirement fences. A stale notification cannot reopen a retired
generation.

## Retry and service rules

Routine resident service gives maintenance a turn independently of free CPU or
GPU capacity. It rotates due Projects, then due descriptors within each Project;
new arrivals and retries join the tail and cannot overtake already due work. One
turn advances at most one descriptor with the same ledger primitive used by the
CLI. Routine service reserves a bounded descriptor-step cost, including audit
setup and status costs, before queue selection. Selection, prepared-truth
verification, and the selected domain step form one admitted unit: slow queue I/O may overrun the soft deadline
but cannot repeatedly prevent the selected obligation from making progress. The
256-operation hard limit still includes setup and the reserved step. Empty or
uncommitted selections release the reservation. Full-audit selections transfer
it to the audit, which keeps per-step admission checks for subsequent steps on
the same ledger. An invocation that could not examine the audit because of a
budget boundary or lock contention is pending work, not evidence of idleness.
Only a successfully checked absent audit scope can return idle. Full audit owns
its outbox checkpoint updates; a yielded invocation does not create a second
synthetic progress revision. A complete pass over active descriptors with none
due returns the persisted earliest `next_due_at` instead of keeping the Project
hot.

**L1 machine rolling.** The optional `ready_order` array records active positions
in service order. The queue lock protects selection and rotation. A selection
moves to the tail before returning and invalidates any negative scan. It cannot
commit the business effect. A deferred retry rejoins behind already eligible
peers. With stable membership evidence and continued successful turns, an item
with k eligible entries ahead is visited after at most k such entries. New
arrivals cannot extend that prefix. Unknown metadata requires inspection.
Changes to a descriptor's state or due time invalidate its old summary durably
before replacement. Retirement, activation and replay retain their own fences.

A future-only pass checks descriptors in position order. Its optional
`pass_revision` binds the consecutive `verified_prefix` to the current selection
revision. A hit, repair, changed membership, missing proof or elapsed deadline
invalidates the pass. The current slot summary can veto waiting. A selected
descriptor's own delay covers a Project only when its just-checked identity,
state and due time match the sole active slot. Otherwise the worker requires
another turn before publishing a Project timer. An absent audit scope retires
only the corresponding unchanged obligation and requires confirmation too.

These fields are expendable. Older writers can discard both. New readers
reconstruct order and restart verification when hints are lost. Finite revisit
bounds apply after the last such reset. Mixed installations retain the old
binary's scheduling limitations until restarted. Queue files remain bounded to
512 KiB. New registration checks the previous indented representation without
hints before writing an immutable slot. Compact JSON can accommodate extra
metadata within the same limit. Legacy cycle counters stay neutral. Downgrade
readers ignore the optional fields. An older writer still needs enough room for
its own indented encoding when timestamps or revision numbers grow. At the
limit, drain entries with an upgraded writer before downgrading.
No descriptor or execution format changes are required.

Indexed Group control writers hold the Group writer fence while admitting and
settling a step. Operation metadata carries an optional `group_effect_revision`.
A domain transition records its revision and timestamp (`group_effect_at`) in
the same atomic replacement as its
cursor or receipt. A strengthened intent also saves that revision as
`group_service_revision` so recovery can request immediate service. Maintenance stores the last accounted
revision in the descriptor cursor. A later step can register outstanding progress
even when it only finds a dependency. Registration preserves the committed
effect timestamp across delayed recovery. Missing revisions mean zero for both new
and existing operations. These are permanent optional metadata fields.

The descriptor's progress revision identifies a particular retry schedule.
A step samples its deadline before examining dependencies and settles against
that exact revision. Only an unchanged, admitted due retry advances an existing
wait. Early checks retain the sampled deadline. Rotation persists independently
of progress. A certified member, journal entry or pending policy pass gets
another scheduling turn even when another Task already blocks completion.

Transient failure k uses a capped exponential base
`min(60 seconds, 1 second * 2^k)` and persists one jittered due time in
`[0.8 * base, base]`. Restart does not redraw an already persisted retry.
Meaningful committed progress resets k and clears the current failure. Group
control steps waiting for unchanged membership coverage or acknowledgment
report a dependency wait; timestamp updates and lane rotation alone do not count
as progress. An omitted failure update preserves existing evidence, while an
explicit null clears it. Successful completion or supersession clears retry and
failure state; intervention retains its diagnostic evidence. Malformed
authority, incompatible schema, ambiguous ownership, and unrecoverable storage
evidence enter
intervention instead of retrying forever.

An ordinary rerun attaches to the same intervention descriptor and remains
blocked. After inspecting the intervention evidence, the operator may run
`qexp --project PATH admin repair --retry-intervention` to leave that descriptor
as terminal evidence and create a fresh full-audit generation with a new source
capture. The flag does not reinterpret the legacy cursor or discard Task and
Attempt truth.

The full phase set covers Submission, cleanup, availability, Group cancellation,
deadline indexes, orphan recovery, ready audit/build, group-ready members, Task
observation, Submission control, and final verification. Phase rotation and
per-phase cursors persist across CLI calls and agent restarts.
