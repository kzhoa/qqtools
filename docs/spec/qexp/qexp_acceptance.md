---
doc_type: spec
status: active
updated_at: 2026-12-23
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
| Return-to-convergence (4 healthy-storage Attempts) | ≤ 15 s | Real-process lifecycle convergence assertions in `tests/integration/qexp/test_agent_lifecycle_independence.py`; do not raise to accept failures |
| Representative lifecycle pytest gate | ≤ 90 s | `tests/integration/qexp/test_agent_lifecycle_independence.py` |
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
- Coverage matrix (LI-01 through LI-09, global idle exit, storage/capacity outage isolation, and
  protocol contracts) is enforced across `tests/integration/qexp/test_agent_lifecycle_independence.py`,
  `tests/integration/qexp/p0/`, and `tests/integration/qexp/`.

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
  and paginated `#3 ObserveScopeState` (supporting Groups `> 200` tasks within the 128 KiB / 256 KiB
  `QXP2` worker frame bounds).

### Current gate scope

- **Feature preflight (`./scripts/dev preflight`):** Runs static/governance checks, Unit tests
  (including `tests/unit/qexp/gates/`), `tests/unit/torch`, non-`qexp` integration tests, and the
  representative `qexp` integration subset.
- **Release preflight (`./scripts/dev preflight --profile release --release-actor kzhoa`):** Runs
  `release-source` checks plus the full `scripts/qexp_integration_gate.py` in a minimal `qexp`
  environment (no optional `rich`), enforcing the `600 s` soft / `1200 s` hard wall-clock budget
  and zero skips.
- **Routine bounded-scale coverage:** Routine integration tests verify multi-page CoW pagination,
  Group-wait pagination beyond 200 tasks through the real `QXP2` worker codec, `WorkBudget`
  exhaustion fail-closed guarantees, and two-endpoint Class A mount qualification logic (noting
  single-host tests validate probe logic and state machines, not physical multi-host NFS semantics).
- Task pagination is opt-in live keyset traversal (`ObservationCursor`, not a frozen snapshot);
  unlimited full-history dumps remain outside the bounded-history promise.

## Working-set scale

*Historical reference qualification snapshot (`2026-10-03`, Linux, Python 3.13, warm-cache `/tmp`,
stubbed lease eligibility isolating roster selection; retained as a reference envelope):*

Declared steady-state agent bounds:
- ≤ `4` dormant checkpoint/hint probes per scheduler cycle
- ≤ `64` dormant registration renewals per heartbeat
- `ceil(N / 4)` probe rounds worst-case to observe a wake
- ≤ `100 ms` p95 for one unchanged steady cycle (`O(N)` work confined to startup/handoff)

| Registered Projects | Startup (s) | Steady mean / p95 (ms) | Project truth probes (200 cycles) | Lease renewals | Wake rounds / bound | FD delta | RSS delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.001 | 0.251 / 0.384 | 200 | 200 | 1 / 1 | 0 | 0 B |
| 100 | 0.106 | 0.872 / 1.334 | 800 | 12,800 | 18 / 25 | 0 | 0 B |
| 1,000 | 1.074 | 1.065 / 1.866 | 800 | 12,800 | 22 / 250 | 0 | 8,192 B |

- 1,000-Project accelerated soak (`10,000` cycles): `3.278 s`, zero FD growth, constant truth-probe
  count between `100` and `1,000` dormant bindings.
- 1,000-registration TTL soak (`120 s` TTL, `119 s` renewal interval, `64`-binding per-heartbeat
  budget) verified proactive renewal keeps every exact registration generation eligible.
