---
doc_type: spec
status: active
updated_at: 2026-12-17
archived_at:
---

# qexp Acceptance Budgets and Qualification Snapshots

Consolidated acceptance budgets, current gate scope, and reference qualification snapshots for
`qexp` lifecycle independence, active-work/indexed-history scale, and binding working-set scale.
Governing contracts live in [qexp_runtime_spec.md](qexp_runtime_spec.md),
[qexp_product_spec.md](qexp_product_spec.md), [qexp_local_responsibility.md](qexp_local_responsibility.md),
and [qexp_working_set.md](qexp_working_set.md). Reproducible profiling commands live in
[scripts/qualification/README.md](../../../scripts/qualification/README.md).

## Lifecycle acceptance

Governing budgets (Linux, healthy local storage, default 120s bounded lease):

| Budget | Limit | Enforcement / notes |
| --- | --- | --- |
| Return-to-convergence (4 healthy-storage Attempts) | ≤ 15 s | Measured by `tests/fixtures/qexp/lifecycle_probe.py`; do not raise to accept failures |
| Representative lifecycle pytest gate | ≤ 90 s | `tests/integration/qexp/test_agent_lifecycle_independence.py` |
| Installed-wheel lifecycle gate | ≤ 90 s | `tests/e2e/qexp/test_agent_lifecycle_independence.py` (excludes build/install) |
| Complete `qexp-integration` aggregate gate | ≤ 600 s soft / 1200 s hard | `scripts/qexp_integration_gate.py` (ordinary + lifecycle phases, 4 workers each) |

Invariants:
- Unresolved local launch/registration/process/exit evidence is never expired by agent downtime; it
  is removed only after durable terminal truth and required claim/accounting convergence.
- Verified local absence permits capacity release while preserving evidence records.
- `scripts/qexp_integration_gate.py` writes per-phase JUnit XML, stdout/stderr logs, collection
  manifests, raw timing JSON, and `summary.json`, clearing only its own known report files on
  startup. Over-budget runs fail as `budget_exceeded`; stuck runs terminate as `hard_timeout`.
- Coverage matrix (LI-01 through LI-09, global idle exit, storage/capacity outage isolation, and
  gate negative tests) is enforced by `tests/integration/qexp/test_agent_lifecycle_independence.py`,
  `tests/e2e/qexp/test_agent_lifecycle_independence.py`, and `tests/unit/test_lifecycle_gate.py`.

## Active work and indexed history

Reference qualification snapshot: `2026-09-20` (Linux, Python 3.13.15, real isolated processes,
real `fsync`, warm-cache `/tmp` overlay; same-host envelope only).

- **Startup/history scale** (4 registered Projects, 1 live Attempt per Project, up to 100,000
  retained historical Tasks per Project / 400,000 total):
  - All-running latency: `8.14–10.60 s`; accounting complete: `9.84–12.21 s` (within 15s stage limit).
  - Unrelated retained-history opens across all agent threads: `0` in every case.
- **Surviving-Task bulk admission** (`test_submission_control_scale.py`, source sizes `1.7 KB` to
  `48.1 MB`): sources `< 64 KiB` may be read directly; larger cases read `0` source payload bytes,
  completing classification + claim in `0.019–0.033 s`.
- **Indexed Task-ID keyset pagination**: bounded to 50 results/page, ≤ 1,089 counted index pages,
  `< 13 MiB` counted index reads, and zero directory enumeration. Unfiltered first-page index reads
  at `0 / 1k / 10k / 100k` retained Tasks measured `563 / 7,957 / 8,231 / 8,494` bytes.
- **Active-set publish/retire soak** (10,000 cycles, 4 active members): steady `39` files total,
  median/p95 publish `5.23 / 8.63 ms`, retirement `4.17 / 6.95 ms`.

### Current gate scope

- Routine indexed-pagination validation covers `0` and `129` retained Tasks (including multi-page
  traversal and index splitting); bulk admission covers `0` and `256` retained declarations.
- Larger `1,000 / 10,000 / 100,000` scale parameters run as manual `stress` qualification
  (`--run-stress -m stress` on the target test file) and are excluded from routine feature/release
  gates. The `100,000`-record pagination parameter was removed from the matrix; routine releases do
  not revalidate that large-scale envelope.
- Task pagination is opt-in live Task-ID keyset traversal (not a snapshot); unlimited lists and full
  Attempt details remain outside the bounded-history promise.

## Working-set scale

Reference qualification snapshot: `2026-10-03` (Linux, Python 3.13, `scripts.qualification.profile_qexp_working_set`,
warm-cache `/tmp`, stubbed lease eligibility isolating roster selection).

Declared running-agent thresholds:
- ≤ `4` dormant checkpoint probes per scheduler cycle
- ≤ `64` dormant registration renewals per heartbeat
- `ceil(N / 4)` checkpoint-poll rounds worst-case to observe a wake
- ≤ `100 ms` p95 for one unchanged steady cycle (`O(N)` work confined to startup/handoff)

| Registered Projects | Startup (s) | Steady mean / p95 (ms) | Project truth probes (200 cycles) | Lease renewals | Wake rounds / bound | FD delta | RSS delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.001 | 0.251 / 0.384 | 200 | 200 | 1 / 1 | 0 | 0 B |
| 100 | 0.106 | 0.872 / 1.334 | 800 | 12,800 | 18 / 25 | 0 | 0 B |
| 1,000 | 1.074 | 1.065 / 1.866 | 800 | 12,800 | 22 / 250 | 0 | 8,192 B |

- 1,000-Project accelerated soak (`10,000` cycles): `3.278 s`, zero FD growth, constant truth-probe
  count between `100` and `1,000` dormant bindings.
- Separate 1,000-registration TTL stress test (`120 s` TTL, `119 s` renewal interval, `64`-binding
  per-heartbeat budget over `32` 5-second heartbeats) verifies proactive renewal keeps every exact
  registration generation eligible.
