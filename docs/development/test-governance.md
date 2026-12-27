# Test governance

Rules for test placement, selection, execution, and reporting. Sources of truth: [scripts/dev](../../scripts/dev), [pytest.ini](../../pytest.ini), [tox.ini](../../tox.ini), [run_preflight.py](../../scripts/ci/run_preflight.py), [CONTRACT_MATRIX.md](../../tests/CONTRACT_MATRIX.md). See [AGENTS.md](../../AGENTS.md), [developer tooling](developer-tooling.md), and [development workflow](development-workflow.md).

## Layers and asset placement

| Path | Contents |
| --- | --- |
| `tests/unit/` | Fast deterministic local logic, models, decisions, state transitions (no real network, long training, or full multi-component workflows) |
| `tests/integration/` | Real component collaboration: filesystem, locks, processes, lightweight training (must assert state/output/side effects, not just no-exception). Legacy `tests/integration/functional/` remains Integration |
| `tests/helpers/` | Shared fixtures, mocks, assertion helpers (no test cases) |
| `tests/fixtures/` | Static or executable test fixtures |
| `tests/demo/` | Manual demos, not regression protection |
| `perf/speed/<component>/` | On-demand operator numerical, cross-backend, GPU/kernel, and performance suites excluded from routine unit and preflight runs |
| `scripts/checks/` | Repository, config, and governance checks |

Rules:
- Name test modules `test_*.py`; place by behavior boundary, never directly under `tests/` or `tests/helpers/`.
- Place low-churn operator verification suites (exhaustive reference checks, cross-backend parity, GPU/precision/scale matrices, and benchmarks) under `perf/speed/<component>/` rather than `tests/unit/`. Keep only lightweight public-contract, import-boundary, and minimal CPU smoke checks in `tests/unit/` or `tests/integration/` so routine unit and preflight runs stay fast. Run the affected `perf/speed/<component>/` suite explicitly whenever that operator's implementation, numerical bounds, or backend kernels change.
- Register all markers in `pytest.ini`. Never use markers to hide flaky tests or misclassify layers.
- Do not add permanent regression tests asserting only that deleted legacy files/imports/names remain absent after a refactor; retire migration-only checks once their migration purpose ends.

## Development validation loop

Run the smallest test set that disproves each change; writing or collecting a test is not execution evidence.

```bash
# Targeted check
./scripts/dev test tests/unit/test_dev_entry.py -q

# 1. Fast unit loop
./scripts/dev test tests/unit

# 2. Fast qexp in-process loop
./scripts/dev test tests/integration/qexp -m "qexp_fast_io and not machine_lab" -n auto

# 3. Standard feature preflight (representative qexp/lifecycle subset)
./scripts/dev preflight

# 4. Full local feature preflight (adds slow integration + isolated minimal-env qexp-integration)
./scripts/dev preflight --full
```

- Expand scope when changing public CLI/API, schemas, persisted state, process protocols, shared fixtures/helpers, or when impact is unbounded.
- Doc/format-only edits need static/path/consistency checks during iteration, not product suites (mandatory promotion/release gates still apply).
- Pre-existing baseline failures may be recorded without expanding scope, but never waive a mandatory gate.

## Integration, CI, and release gates

- Public preflight profiles (Python 3.13 + Linux required; missing prerequisites must fail closed):
  - **Feature preflight** (`./scripts/dev preflight`): static/governance, Unit, `tests/unit/torch`, non-`qexp` Integration, representative `qexp` subset in `.[full]`. Add `--full` to include `RELEASE_SLOW_INTEGRATION_NODES` and minimal-env `qexp-integration` without `check_release_commit.py`.
  - **Release preflight** (`./scripts/dev preflight --profile release --release-actor kzhoa`): `release-source` (incl. `check_release_commit.py validate`, static/governance, Unit, `tests/unit/torch`, non-`qexp` Integration, `RELEASE_SLOW_INTEGRATION_NODES`) + isolated minimal-env `qexp-integration` (no `rich`).
- In CI (`preflight.yml`), `qexp` splits into 4 ordinary shards (2 workers each) + 2 serial lifecycle shards. Aggregation enforces identical full collections, disjoint complete partitions, exact-SHA/stripped-tree provenance, 100% nodeid coverage (skipped/duplicate/missing fail), per-case lifecycle budgets, and 1200s process-group hard timeout (600s cross-shard wall span logs a warning; local sequential `qexp-integration` retains 600s total budget). Partial reruns (`gh run rerun --failed`) use each shard's latest attempt and fail closed on any non-success.
- **Slow tests excluded from feature preflight (run manually when changing affected areas; always run in release preflight):**
  - `qpipeline`/`qexp` real-training and LMDB GC/child-process cases;
  - `tests/integration/torch/test_qdataset_process_boundaries.py` (`spawn`/`forkserver` cases);
  - full local-responsibility storage crash/replay matrices (feature preflight keeps representative durable-intent crash points).
- Use `--durations=100` when profiling slow cases (default prints top 20).

## Optional stress qualification

Classify expensive tests by purpose, not runtime alone:

- `@pytest.mark.slow`: functional/correctness/crash-recovery tests too slow for the fast loop (kept in Unit or release preflight; never move crash-recovery/durability/lifecycle correctness to `stress`).
- `@pytest.mark.stress`: scale, throughput, sustained-load, or large working-set capacity qualifications (deselected by default in feature & release preflight). For mixed parametrized tests, mark only the large parameters via `pytest.param(..., marks=pytest.mark.stress)`.

Opt in explicitly (both `--run-stress` and `-m stress` required; keep each case `<= 10 min`):

```bash
./scripts/dev test tests/integration/qexp --run-stress -m stress -q --durations=20
```

## qexp resource and lifecycle protection

- Every qexp Integration test must own isolated temp roots, `HOME`/`XDG`, `MachineRuntime` roots, and ledger cleanup checks—never touch production defaults. Leaked processes/groups/diagnostics must fail the test.
- qexp Integration injects a test-owned `chronyc` provider on `PATH` for bounded-clock prerequisites while keeping production TTL/lease/fail-closed logic; clock-failure tests must explicitly override it.
- `machine_lab` is Integration-only; `qexp_fast_io` alters fixture I/O behavior.
- Functional timing bounds: 30s startup wait for multi-project cold start/recovery/default authority workload (10s idle shutdown after quiescence); 15s foreground completion / 2s worker bounds for already-recovered latency qualification. Default authority workload runs uninstrumented (`--authority-measure-operations` opts in).
- Never rewrite protected tests or specs ([compatibility policy](../spec/qexp/qexp_product_spec.md#compatibility-policy)) to hide a regression. Never report non-Linux/lightweight checks as real Linux lifecycle evidence.

## Failures and reporting

- Classify failures as product regression, test defect, or environment issue; diagnose the smallest failing case. A passing retry never proves flakiness is fixed.
- Rerun failed tests and any checks invalidated by subsequent edits.
- Report: changed behavior, validation scope, exact commands + results, and any unrun checks/limitations.
