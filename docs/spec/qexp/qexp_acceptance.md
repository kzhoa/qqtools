---
doc_type: spec
status: active
updated_at: 2026-12-26
archived_at:
---

# qexp Acceptance Budgets and Qualification Snapshots

Consolidated acceptance budgets, current Format-7 gate scope, and dated historical qualification
snapshots for `qexp` lifecycle independence, bounded Format-7 Observation queries, and binding
working-set scale. Governing contracts live in [qexp_runtime_spec.md](qexp_runtime_spec.md),
[qexp_product_spec.md](qexp_product_spec.md), and [qexp_maintenance.md](qexp_maintenance.md).
Test selection, isolation, and execution procedures live in
[test-governance.md](../../development/test-governance.md).

## Lifecycle acceptance

Governing budgets (Linux, Python 3.13, healthy local storage, default 120s bounded lease):

| Budget / Gate | Limit | Enforcement / Live Path |
| --- | --- | --- |
| Format-7 static architecture & lock-rank gates | Fast unit gate | `tests/unit/qexp/gates/` (`test_layer_dag.py`, `test_l4_boundaries.py`, `test_lock_ranks.py`) & `tests/unit/qexp/project/test_group_control_boundaries.py` |
| Return-to-convergence (4 healthy-storage Attempts) | < 15 s | Real-process 4-Attempt cross-restart convergence assertion (`elapsed < 15.0`) in `tests/integration/qexp/protocols/test_execution_lifecycle.py`; do not raise to accept failures |
| Representative lifecycle performance target | ≤ 90 s (target) | `tests/integration/qexp/test_agent_lifecycle_independence.py` enforces individual convergence deadlines; `scripts/qexp_integration_gate.py` applies the aggregate hard deadline below (no separately enforced 90 s lifecycle gate) |
| Complete `qexp-integration` aggregate gate | ≤ 600 s soft / 1200 s hard | `scripts/qexp_integration_gate.py` (`DEFAULT_BUDGET_SECONDS = 600.0`, `DEFAULT_HARD_TIMEOUT_SECONDS = 1200.0`, local `ordinary` + serial `epoch_io` + `lifecycle` phases; CI shards preserve 2-phase `ordinary` + `lifecycle`) |

Invariants:
- Unresolved local launch, registration, process, and exit evidence under
  `<MachineRuntime>/evidence/<project_id>/<attempt_id>/` and `responsibilities/` is never expired
  by agent downtime; it is removed only after durable terminal truth and required claim/accounting
  convergence.
- Verified local absence permits capacity release while preserving evidence records.
- `scripts/qexp_integration_gate.py` writes per-phase JUnit XML (`*-junit.xml`), stdout/stderr
  logs, collection manifests (`*-collection.txt`), raw timing JSON (`*-timing.json`), and
  `summary.json` under `QEXP_GATE_REPORT_DIR` (default `qexp-gate-reports`), clearing only its own
  known report files on startup. Skipped tests inside the `qexp` integration gate are forbidden;
  over-budget runs fail as `budget_exceeded` and stuck runs terminate as `hard_timeout`.
- Coverage matrix in `tests/integration/qexp/test_agent_lifecycle_independence.py`:
  - `LI-01`: `test_li01_training_remains_live_and_is_not_relaunched`
  - `LI-02`: `test_li02_offline_completion_preserves_exit_results`
  - `LI-03`: `test_li03_real_peer_cannot_expire_durable_execution`
  - `LI-04`: `test_li04_sigkill_agent_does_not_kill_runner`
  - `LI-05`: `test_li05_launch_boundary_has_no_duplicate_authorized_process`, `test_li05_crash_before_and_after_authorization_recovers_without_stranding`, `test_li05_crash_between_process_creation_and_registration_no_duplicate_launch`
  - `LI-06`: `test_li06_terminal_publication_is_idempotent`, `test_li06_crash_during_terminal_publication_is_idempotent`
  - `LI-07`: `test_li07_cold_start_and_dynamic_bindings_isolate_identity`
  - `LI-08`: `test_li08_offline_cancellation_is_honored`
  - `LI-09`: *Unmapped* (no `LI-09` test label currently exists under `tests/`).
- Additional lifecycle coverage (global idle exit in `tests/integration/qexp/test_agent_lifecycle_independence.py` and `tests/integration/qexp/agent/test_reactor.py`, storage/capacity outage isolation, and protocol contracts) remains enforced across `tests/integration/qexp/test_agent_lifecycle_independence.py`, `tests/integration/qexp/protocols/`, and `tests/integration/qexp/`.

## Format-7 cleanup upgrade from 1.5.1

Use L2 coordinated upgrade. Old Agents can block on their own pending dependency writes
and expect the previous ACK cursor digest. Pause submissions and administrative writes.
Run `qexp agent stop` everywhere before replacing any installation. Install the identical
wheel on all hosts with `python -m pip install --no-index --no-deps --force-reinstall "$WHEEL"`
in each qexp environment. Only then run `qexp agent start` everywhere. On timeout or a
premature restart, re-establish the all-stopped barrier and finish installation. No project
migration or training drain. Mixed Agent versions are unsupported.

Require zero interrupted or duplicate trainers, unchanged live Attempt and fencing identity,
registration renewal, and the lifecycle budget above for offline exits. Test interrupted cleanup
after tombstone publication and graph commit. Honor the stored retry deadline (up to 60 s)
and verify retirement, retained tombstone, and observation, ready and reverse coverage
without manual repair. Unrelated pending writes must survive.

### Queue Priority acceptance and L2 upgrade qualification

- **Scheduling & orthogonality:** Verify `(role_rank, priority_band, queue_rank, task_id)` order (`primary` always ahead of expedited `borrow`, including `kernel.first_fit_select`), `expedited > high > normal > low`, First-Fit allowing narrow `low` Tasks when wide `high`/`expedited` Tasks do not fit, and unchanged Gather surplus/barrier semantics.
- **Continuation cutoff:** Single-page / single-hydration continuation stepping from `(primary, high, rank=100)` into `(primary, normal, rank=-500)` must not skip negative-rank `normal` Tasks; mid-continuation Group priority change invalidates continuation/proof cleanly without false `Exhausted`.
- **Bounded inspection:** Low-priority `group.aaa` (100 tasks) + high-priority `group.zzz` (1 task) under `limit=64` surfaces `group.zzz` first while preserving `budget_exhausted=True` / `CoverageState.PARTIAL` and completing sibling machines + final `V_after` verification; 64 high-priority CPU tasks do not starve `--lane gpu`.
- **Read-only dry-run:** `task expedite --dry-run` under `storage.read_only_guard()` performs 0 writes and creates 0 lock files; `task expedite @queued` is rejected.
- **L2 upgrade qualification:** Verify cutover from released `1.5.3` and the `1.5.1` cleanup boundary covering a running detached Attempt + offline exit settlement, terminal `shared_proof_digest` stability and interrupted cleanup receipt convergence, pre-upgrade `COMMITTED` submission replay, explicit `PREPARED` draft continue/replay (while background `submission_finalize` still returns `await_disclosure`), and immediate post-cutover `group set --priority` / `task expedite` dispatch.

## Active work and indexed history

*Historical reference qualification snapshot (pre-Format-7 baseline, `2026-09-20`, Linux, Python
3.13.15, real isolated processes, real `fsync`, warm-cache `/tmp` overlay; same-host envelope
only, retained as a historical reference point rather than a Format-7 benchmark):*

- **Startup/history scale** (4 registered Projects, 1 live Attempt per Project, up to 100,000
  retained historical Tasks per Project / 400,000 total): all-running latency `8.14–10.60 s`,
  accounting complete `9.84–12.21 s` (within 15s stage limit), `0` unrelated retained-history
  opens across agent threads.
- **Surviving-Task bulk admission** (source sizes `1.7 KB` to `48.1 MB`): sources `< 64 KiB` read
  directly; larger cases read `0` source payload bytes in `0.019–0.033 s`.
- **Indexed Task-ID keyset pagination** (`0 / 1k / 10k / 100k` retained Tasks): bounded first-page
  reads of `563 / 7,957 / 8,231 / 8,494` bytes without directory enumeration.
- **Format-7 Observation & Group-wait bounds:** Format-7 replaces legacy SQLite caches with 6
  key-prefixed CoW views (`0` primary, `1` `by_group`, `2` `by_history`, `3` `by_active`, `4`
  `by_name`, `5` `deletion_floors`) inside 16 `obs:00..0f` shards governed by `kernel.WorkBudget`
  and paginated `#3 ObserveScopeState` (supporting Groups `> 200` tasks within the 64 KiB default
  request/response payload limits, 128 KiB observation response cap, and 256 KiB global `QXP2`
  frame bound).

### Queue and renewal regression gates

- At fixed live load, queue inspection must avoid historical Group and Ready
  owner directory walks. Check routed and standalone Tasks, concurrent catalog
  changes, active and paused rows, and partial results on budget exhaustion.
  Test each watch refresh with a fresh timeout.
- Check that an expired claim cannot reach a mutating handler. Include delayed
  slot acquisition, stop deadlines and a clean subsequent request.
- Exercise 128 retained registrations, a deep backlog, limited spare work and
  interruption. Require net progress while behind, durable readback and no
  claim or renewal starvation. Qualify rolling restart with released writers
  and concurrent projects before release. A single-host timing is insufficient.

### Current gate scope

Integration tests isolate runtime roots and check for leaked resources ([ADR-QEXP-0006](../../adr/qexp/0006-main-first-test-architecture.md)).

- **Feature preflight (`./scripts/dev preflight`):** Runs static/governance checks, Unit tests
  (including `tests/unit/qexp/gates/`), `tests/unit/torch`, non-`qexp` integration tests, and the
  representative `qexp` integration subset.
- **Release preflight (`./scripts/dev preflight --profile release --release-actor kzhoa`):** Runs
  `release-source` checks plus the full `scripts/qexp_integration_gate.py` in a minimal `qexp`
  environment (no optional `rich`), enforcing the `600 s` soft / `1200 s` hard wall-clock budget
  and zero skips. Release approval requires evidence for the exact candidate
  ([ADR-0003](../../adr/0003-exact-sha-release-gate.md)).
- **Routine bounded-scale coverage:** Routine integration tests verify multi-page CoW pagination,
  Group-wait pagination beyond 200 tasks through the real `QXP2` worker codec, `WorkBudget`
  exhaustion fail-closed guarantees, and two-endpoint Class A mount qualification logic (noting
  single-host tests validate probe logic and state machines, not physical multi-host NFS semantics).
  Targeted W6 suites under `tests/integration/qexp/` cover authority races
  (`project/test_authority_races.py`), progress registration fencing races
  (`app/test_progress_registration_races.py`), maintenance convergence
  (`projections/test_maintenance_convergence.py`), public CLI/JSON contracts
  (`app/test_public_contracts.py`), timed wait setup (`app/test_timed_wait_setup.py`), and
  v1.5.0 compatibility freeze checks (`test_v150_compatibility_and_freeze.py`).
- Task pagination is opt-in live keyset traversal (`ObservationCursor`, not a frozen snapshot);
  unlimited full-history dumps remain outside the bounded-history promise.

## Working-set scale

*Historical reference qualification snapshot (`2026-10-03`, Linux, Python 3.13, warm-cache `/tmp`,
stubbed lease eligibility isolating roster selection; retained as a reference envelope):*

Current Format-7 selection caps (not standalone end-to-end latency guarantees):
- ≤ `4` dormant cold probes per cycle (`DORMANT_COLD_PROBES_PER_CYCLE = 4` in `agent/working_set.py`, gated by `DAEMON_COLD_RESCAN_SECONDS = 5.0` / `ON_DEMAND_COLD_RESCAN_SECONDS = 60.0`, exclusions, and busy bindings)
- ≤ `64` dormant registration renewals per selection window (`RENEWAL_ROTATION_WINDOW = 64` in `agent/dispatch.py`)
- Selection passes iterate `tuple(self._dormant_roster)` / `tuple(self._roster)` (`O(N)` traversal per pass); wake latency depends on eligible-probe rounds, cold-rescan interval delay, and host/storage contention.

The dated `2026-10-03` table below is preserved as a **historical warm-cache reference envelope**,
not a current Format-7 benchmark or proof that `O(N)` work is confined to startup/handoff.
Requalification is required before citing the `100 ms` p95 or `ceil(N / 4)` figures as Format-7
guarantees.

| Registered Projects | Startup (s) | Steady mean / p95 (ms) | Project truth probes (200 cycles) | Lease renewals | Wake rounds / bound | FD delta | RSS delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.001 | 0.251 / 0.384 | 200 | 200 | 1 / 1 | 0 | 0 B |
| 100 | 0.106 | 0.872 / 1.334 | 800 | 12,800 | 18 / 25 | 0 | 0 B |
| 1,000 | 1.074 | 1.065 / 1.866 | 800 | 12,800 | 22 / 250 | 0 | 8,192 B |

- 1,000-Project accelerated soak (`10,000` cycles): `3.278 s`, zero FD growth, constant truth-probe
  count between `100` and `1,000` dormant bindings.
- 1,000-registration TTL soak (`120 s` TTL, `119 s` renewal interval, `64`-binding per-heartbeat
  budget) verified proactive renewal keeps every exact registration generation eligible.
