# qexp binding working set

The machine agent keeps a process-local working set for each registered binding.
Residency is keyed by `(runtime_id, project_id, registration_generation)`, so a
Project can be resident on one machine and dormant on another. Dormancy releases
hot service state. It does not disable, unregister, drain, move, or revoke the
binding.

## Work and residency

Runtime work has three obligation classes:

- **active**: running or starting execution, actionable candidates, terminal
  collection, and immediate control operations;
- **waiting**: dependency, capacity, Group limit, deadline, retry, and recovery
  conditions represented by durable indexes or compact retry state; and
- **history**: terminal work whose execution, accounting, and cleanup fences are
  complete.

A resident binding participates in high-frequency service. A dormant binding
retains its identity, durable consumer progress, activation checkpoint, and
recoverable waiting records, but does not retain a Project supervisor or Group
source session. Running processes, reservations, launch handoffs, incomplete
source traversals, local progress mailboxes, unresolved recovery, or unreadable
state keep the binding resident.

## Recoverable activation publication

Project activation state is stored under
`operations/project-activation-v1/`. The checkpoint contains a random nonzero
epoch and a sequence that increases within that epoch. Every committed sequence
has an event in `events/<epoch>/`. Supported current writers cover ready-route
changes, Group locator changes, offer/retry/recheck deadline changes, observation
rebuild requests, and the submission and dependency transitions that update
those indexes.

A new queued Task staged under a verified `committing` Submission has no
claimable route yet. Its Submission already has durable maintenance work.
The writer can omit the individual `task_ready` wake. The batch publishes
`submission_commit` when its members become visible. Older writers may
emit extra wakes. Consumers must still check committed membership. The
separate observation wake makes an interrupted publication discoverable
before visible Task truth changes.

A writer holds `locks/project-activation-v1.lock` and performs this transaction:

1. durably write `pending.json` and its exact event;
2. commit the covered authoritative index or request;
3. replace `checkpoint.json` with the same event identity; and
4. remove the pending record.

Recovery completes any prepared event before another writer advances the
sequence. A missing event in an existing journal is corruption and leaves demand
unknown. A root created before the journal format may rotate once into a new
reconstruction epoch only when the complete event directory is absent. Activation
selects work for reconciliation; claims still validate authoritative Task,
registration, ownership, and eligibility state.

The next admitted descriptor maintenance slice also checks for a pending
activation, even when another service lane has already settled. The fenced
worker tries the writer lock without waiting, rechecks the Project and pending
record, and releases the lock before descriptor work. A busy writer keeps
ownership. A vanished pending record requires no action. Recovery verifies
the predecessor event or its snapshot coverage and restores directory
durability before publishing the checkpoint or retiring pending evidence.
An interrupted legacy rotation may resume with only its own new epoch
present. Conflicting evidence stops the slice and leaves the journal for
diagnosis. A recovered wake never proves the business mutation completed.

Checkpoint observation stays read-only. The next observation of a changed
checkpoint clears all six local lane acknowledgements. The existing maintenance
schedule still applies, including the 30-second settled recheck, waiting
deadlines and failure backoff. Long waits can delay recovery. Dormant and
stopped bindings retain the guarantees below.

Older writers that do not publish a compatible activation remain covered by the
bounded periodic cold reconciliation described below. That fallback has a longer
latency envelope and cannot authorize borrow admission while the binding is
omitted.

## Per-consumer handoff

Each exact consumer stores fenced progress at
`consumers/<runtime-id>/<registration-generation>.json`. A process restart
re-fences the same generation and preserves only same-epoch progress. A new
registration generation starts without an acknowledgement. Retired generations
cannot register or acknowledge again.

Six service lanes participate in the handoff: `scheduler`, `authority`, `group`,
`observation`, `submission`, and `maintenance`. A lane acknowledges quiescence
only after its bounded reconciliation has persisted any active or waiting
obligation. A binding becomes dormant only after all six lanes acknowledge the
same checkpoint and the shared consumer cursor is durably advanced. A checkpoint
change during the final handoff rejects dormancy.

Local handoff state is stored in
`<machine-runtime>/projects/<project-id>/working-set-v1.json`. It is disposable
coordination metadata. Restart always begins resident and repeats reconciliation;
missing or corrupt local progress leaves work unknown.

Binding removal first writes a machine-local retirement intent, commits registry
removal, and then retires the exact shared consumer generation. Recovery rechecks
registry absence under the registry lock before retirement. Re-registration
performs a direct recovery barrier for the target generation, so it cannot reuse
a generation whose retirement is pending. Shared-root disappearance preserves
the intent for retry.

## Snapshot compaction and reconstruction

`snapshot.json` declares a retention floor, the checkpoint sequence captured for
that pass, the activation epoch, the consumer-membership revision, and coverage
of the five authoritative active/waiting business-index lanes: `scheduler`,
`authority`, `group`, `observation`, and `submission`. This persisted snapshot
coverage is distinct from the six process-local handoff lanes.
`membership.json` advances when an exact consumer is created or retired.
Consumer membership mutation and snapshot creation use the same activation
lock.

Compaction advances by at most 256 events. It writes and syncs the new snapshot
before deleting the covered prefix, records the previous floor until deletion is
complete, and resumes an interrupted deletion idempotently. Publication starts a
bounded compaction pass when the retained suffix reaches 256 events. A corrupt or
mismatched snapshot fails closed.

A consumer below the floor cannot acknowledge the current tail directly. After
the five business-index sources are durably reconstructed at the exact snapshot
floor, it replays the retained suffix in batches of at most 256. The consumer
acknowledges only after those sources are reconciled and the maintenance lane
has durably classified its current outbox turn, so all six local handoff lanes
are quiescent against the same checkpoint. This applies to offline, new, and
locally damaged consumers. Repeated compaction does not retire an offline
consumer by age or timeout.

The current durable maintenance descriptor protocol is specified in
[qexp resumable maintenance](qexp_maintenance.md). Descriptor preparation,
progress, retirement, and successor generations publish through the Project
activation transaction. The maintenance lane discovers outstanding work from
the descriptor outbox's authoritative JSON identity, queue-slot, and lifecycle
evidence; that evidence remains durable independently of the snapshot's fixed
five-lane business-index coverage. An activation acknowledgement transfers
discovery responsibility; it does not complete or retire maintenance work.

## Running, startup, and stopped guarantees

On initial start and readiness, the agent validates every captured enabled entry
and current registration authority. This O(N) cold pass is preserved by design.
It restores obligations from durable indexes without scanning retained Task
history.

During steady state, an immutable registry tuple is reused while the file witness
and revision are unchanged. Working-set reconciliation then returns without
walking registered bindings. Resident loops enumerate resident bindings only.
The scheduler cold-polls at most four enabled dormant bindings per cycle using a
fair rotating roster. In daemon mode, checkpoint observations become due every five seconds. On-demand agents keep the 60-second reconciliation schedule so a checkpoint poll does not interrupt idle exit. Once due, the revisit envelope is
`ceil(dormant_enabled_bindings / 4)` scheduler cycles plus filesystem latency.
An unchanged dormant binding is also reconciled after 60 seconds when selected,
which covers compatible older writers and lost activation.

A stopped on-demand agent has no remote wake promise. Activation, snapshots,
consumer progress, and authoritative indexes survive shutdown. The next explicit
start performs the full readiness and initial reconciliation contract before it
can report ready or return to dormancy.

## Admission and resource bounds

Dormancy alone cannot prove absence of primary demand. A dormant enabled binding
may authorize borrow admission **only** when it holds a watermark-pinned
`PrimaryEmptinessProof` recording all four witnesses — Project activation
`(epoch, sequence)` plus `(shared, home)` `primary_lane_revisions`,
`min_aggregation_needed` / `min_exceeded_visible_needed`,
`limit_blocked_group_usage` (invalidating immediately if local usage for any
listed Group decreases), and `earliest_offer_deadline_utc` (invalidating once
`now_utc >= earliest_offer_deadline_utc`) — and a fresh batched
`scheduler_verify_primary_emptiness` check confirms every Project's durable
watermarks are unchanged. If any enabled binding lacks a valid verified proof,
or any activation/index state is unreadable, a new borrow claim is denied.
Existing borrow Attempts continue under their normal ownership fences. The
dormant-enabled summary is maintained with the roster, so this guard does not
reread every dormant Project when no borrow demand exists.

The recurring budgets are four dormant checkpoint probes per scheduler cycle,
64 dormant registration renewals per heartbeat, scheduled early enough to
cover the bounded roster revisit horizon, 16 machine-local progress
mailbox probes per progress cycle, 16 authority bindings per authority slice,
256 activation replay events per acknowledgement, and 256 events per compaction
pass. Group discovery retains its existing caps of 64 resident entries and 256
descriptors and closes binding-owned sessions when the resident set changes.
Compact binding state and the registry remain O(N) in registered bindings;
shared Project truth reads, supervisors, open descriptors, and hot service scale
with resident work plus the fixed cold budgets.

Measured scale and replay evidence is recorded in the
[working-set acceptance report](qexp_acceptance.md#working-set-scale).
