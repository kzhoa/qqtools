# Test governance

This guide defines how contributors and coding agents place, select, execute,
and report validation. The root [AGENTS.md](../../AGENTS.md) owns mandatory
integration and release gates. [Development workflow](development-workflow.md)
describes promotion; [developer tooling](developer-tooling.md) describes setup.

## Executable sources of truth

- [scripts/dev](../../scripts/dev) is the standard local entry point.
- [pytest.ini](../../pytest.ini) defines source collection and markers;
  [tox.ini](../../tox.ini) defines test environments.
- [run_preflight.py](../../scripts/ci/run_preflight.py) is the shared preflight
  command manifest. Local and CI setup must run the same gate.
- [CONTRACT_MATRIX.md](../../tests/CONTRACT_MATRIX.md) maps public behavior to
  regression evidence. Coverage alone does not prove a public contract.
- The exact-SHA release profile defines versioned-release validation.

Historical main-first ADRs are background, not an alternative to the current
feature/dev/main contract. Investigate and repair drift between current policy
and executable configuration rather than bypassing either.

## Layers and asset placement

Placement follows the behavior boundary, not the source directory or desired
execution frequency. The formal test layers are Unit and Integration.

| Location | Evidence or asset |
| --- | --- |
| `tests/unit/` | Deterministic local logic, models, decisions, and state transitions |
| `tests/integration/` | Real component collaboration, including filesystem, locks, processes, and lightweight training |
| `tests/helpers/` | Shared fixture construction, mock data, and assertion helpers; no test cases |
| `tests/fixtures/` | Static or executable fixtures consumed by tests |
| `tests/demo/` | Manual demonstrations, not regression protection |
| `scripts/checks/` | Stable repository, configuration, and test-governance checks |

Unit tests should be fast and repeatable, without real network access, long
training, or complete multi-component workflows. Integration tests must assert
effective state, output, or side effects, not merely absence of exceptions.

Do not add regression tests solely to preserve the cleanup history of a completed
refactor, such as asserting that old module files, imports, names, or source text
remain absent. Verify these cleanup tasks with a one-time search or review; do
not turn them into recurring repository scans. Retire existing checks when their
migration purpose ends instead of moving them behind `slow` or `stress` markers.
Keep tests that protect current behavior, supported compatibility contracts, or
explicit architectural boundaries; those tests must identify the continuing
contract they enforce rather than merely forbid a historical implementation.

Historical `tests/integration/functional/` remains Integration; do not create a
fourth layer. Do not add test cases directly under `tests/` or into helpers.
Exploratory scripts are not sufficient long-term regression protection; move
durable behavior checks into the appropriate formal layer.

Use `test_*.py` filenames and group tests by behavior. Register markers in the
applicable pytest configuration. Markers describe ownership, capabilities, or
runtime constraints; they must not conceal flaky tests or misclassify a layer.

## Development validation

For each executable-behavior increment, run the smallest test set that can
disprove the change. Relevant tests directly exercise the changed behavior,
assert its state/output/side effects, or protect a contract it implements.
Directory proximity alone is not evidence that a whole suite is affected.

Use the standard entry point with explicit paths or node IDs for narrow checks:

```bash
./scripts/dev test tests/unit/test_dev_entry.py -q
./scripts/dev test tests/integration/qexp/test_resource_isolation.py -q
```

Use this three-tier local feedback loop during development:

```bash
# 1. Fast inner loop (pure unit suite)
./scripts/dev test tests/unit

# 2. Fast qexp in-process loop (excluding multi-participant machine labs)
./scripts/dev test tests/integration/qexp -m "qexp_fast_io and not machine_lab" -n auto

# 3. Standard feature preflight (representative qexp/lifecycle subset)
./scripts/dev preflight

# 4. Full local feature preflight (adds slow integration + isolated qexp-integration gate)
./scripts/dev preflight --full
```

Without explicit paths, `test` selects Unit tests. Maintainers may invoke tox or
pytest directly with the correct interpreter and dependencies; source checks
must import the current checkout. Do not widen a check solely to use a named
tox environment.

Run added or changed tests; writing a test or collecting it is not execution
evidence. For moves, renames, or marker changes, collect the affected paths and
then run them. For shared fixtures, hooks, and helpers, identify actual consumers
and run representative affected tests; expand when consumers cannot be reliably
enumerated. Add or update effective regression coverage for executable-behavior
defects fixed in the task. Record unrelated defects without automatically
expanding scope; documentation defects use applicable static checks.

During iteration, pure documentation, formatting, and non-behavioral metadata
changes need applicable static/path/consistency checks, not product suites.
This does not waive mandatory integration or release gates.

## Expand verification when impact requires it

Expand beyond the directly changed tests when public API/CLI behavior, schema,
persisted state, process protocols, or shared infrastructure changes; when a
refactor's impact cannot be bounded; or when narrow checks reveal adjacent
regressions. Run the smallest broader set that addresses that impact. Cross-module
protocol changes need Integration or equivalent protocol evidence.

User requests and mandatory integration, compatibility, CI, or release policies
also require the corresponding broader checks. Review or commit preparation
alone does not justify unrelated suites. Development stopping rules must never
be used to omit a configured candidate gate.

## Integration, CI, and release gates

`./scripts/dev preflight` supports two public profiles (`--profile feature`,
the default, and `--profile release`), plus `--full` on `--profile feature` to
run `RELEASE_SLOW_INTEGRATION_NODES` and the isolated minimal-dependency
`qexp-integration` gate on a feature branch without invoking
`check_release_commit.py`. Formal release validation uses
`./scripts/dev preflight --profile release --release-actor kzhoa`. All
preflight modes require Python 3.13 and Linux. Missing prerequisites must fail
explicitly; do not skip real lifecycle coverage.

Before requesting feature promotion, run repository governance,
`ruff check src tests scripts`, `ruff format --check src tests scripts`, and all
relevant focused tests locally. A local `./scripts/dev preflight` run is
recommended for broad or high-risk changes and may be required by an explicit
task or policy, but it is not a universal local prerequisite for promotion.

A pre-existing baseline failure may be documented and investigated while work
continues, but it does not waive a mandatory integration or release gate.

The configured feature-promotion workflow must run complete preflight against
the exact candidate with `.dev/**` removed and must not change `dev` unless it
succeeds. It attests the resulting squash commit through GitHub OIDC/Sigstore;
the `dev` push verifies that provenance instead of repeating the identical source
gate. Promotion validates the release preflight against the exact `dev` commit before the fast-forward. A
provenance-only Preflight push run is not reusable preflight evidence, so the
release runs the complete source gate.
Post-push checks are not substitutes for these pre-promotion gates. The sole
exception is the standard administrator release's owner-only commit limited to
`src/qqtools/version.py` and `CHANGELOG.md`: compatibility planning runs before
the version bump, then the direct `dev` push must obtain complete release-profile
Preflight evidence for its exact SHA before `dev`-to-`main` promotion can
begin.

For a versioned release, Preflight recognizes the owner-only metadata commit
and runs the release source profile against its exact SHA. That profile checks
version and changelog consistency, compatibility and export contracts, static and
governance rules, Unit, general Integration, the marked slow qpipeline/qexp
real-training and LMDB process cases, and qexp Integration.
In GitHub Actions (`preflight.yml`), the partial `release-source` command runs
metadata, static, Unit, general Integration, and slow process checks. It is not
complete release evidence. Four independent ordinary qexp shards use two pytest
workers each; two independent lifecycle shards execute serially. Each shard
collects the full phase before deterministic partitioning, and lifecycle
collection still checks the mandatory matrix. `Release preflight (Python 3.13)`
succeeds only after source checks, all six authoritative latest-attempt shards,
and exact-SHA provenance and coverage aggregation pass. Aggregation cross-verifies
shard provenance (`repository`, `run_id`, `run_attempt`, `source_sha`,
`candidate_tree`, `validation_profile`) against the authoritative Jobs and
Artifacts API manifest and requires identical full collections, disjoint complete
partitions, and exactly one passed setup/call/teardown report per selected case;
skipped, duplicate, or missing cases fail.

In CI shard aggregation, the 600-second cross-shard UTC wall span (from the first
shard's pytest start to the last shard's completion, including collection and
teardown) is tracked as a visible Actions step-summary warning rather than a hard
failure, noting when mixed rerun attempts make global wall span non-comparable.
Per-shard finite and monotonic duration checks still fail closed on invalid clock
evidence, and the 1200-second subprocess hard timeout still terminates a stuck
process group. All test assertions and the 15-second foreground/two-second worker
qualification bounds remain unchanged. Reports, full collection manifests, JUnit,
and stdout/stderr diagnostics are retained for seven days even on failure. Partial
failed-shard reruns (`gh run rerun --failed`) resolve each shard's highest
executed attempt from the Actions Jobs API and download its exact non-expired
artifact by ID and digest; a shard absent from a partial rerun retains its prior
successful attempt, whereas any failed, cancelled, timed-out, or skipped latest
attempt fails closed without falling back to older artifacts. Local
`--profile release` and `qexp-integration` retain the complete sequential
two-phase gate and its 600-second total budget.

The qpipeline/qexp real-training case and LMDB child-process/GC cases are marked
`slow`. Feature preflight excludes them from the general Integration collection;
run their nodes explicitly when changing those workflows. Release preflight runs
them once. The source pytest configuration prints the 20 slowest
setup/call/teardown durations in every phase. Override with `--durations=100`
when investigating a larger set.

The complete local responsibility storage crash/replay, power-cut, persisted-image,
initialization, cleanup, and stage-build matrices are marked `slow`. Feature
preflight retains representative real-process crashes immediately before and at
the durable-intent barrier for publication, handoff, and cross-page retirement.
Run the complete storage file when changing storage/recovery behavior; release
preflight explicitly selects every slow matrix once. The randomized removal and
page-reuse test keeps a 65-record, one-reuse-round functional case; its original
140-record, four-round qualification is opt-in `stress`.

## Avoid repeated test startup work

Feature preflight collects qexp resource isolation, store crash boundaries, and
machine-lab checks in one pytest process. Torch multiprocessing tests and the
lifecycle gate retain separate processes for their isolation and gate semantics.
Release runs the full qexp gate instead of repeating the feature subset.

The local responsibility storage crash matrix preloads pytest and storage module
definitions into the forkserver before its first child. Each crash boundary still
uses a fresh child, real filesystem operations, and the original recovery
assertions. If a forkserver is already running, the preload request does not
change it; this optimization is not required for correctness.

The qdataset process checks share one parent probe per start method, while graph
collation and file-lock serialization still use separate fresh workers. Both
`spawn` and `forkserver` remain covered; the forkserver preloads module definitions.
These two cases are marked `slow` and selected explicitly by release preflight.
Feature preflight keeps the lightweight `fork` multi-worker read check. When
changing Dataset, DataLoader, file-lock behavior, or their dependencies, run
`./scripts/dev test tests/integration/torch/test_qdataset_process_boundaries.py`.
This selection is manual; feature preflight does not detect affected files.
Progress retry tests use short per-reporter retry delays while preserving retry,
backoff, cap, reset, and bounded shutdown assertions. Production timing defaults
are unchanged.

The real-agent lifecycle matrix keeps 1/2-Project cases and a three-Project case
with a two-intent window in normal validation. The reduced-window case retains both
Task waves, terminal outcomes, reservation cleanup, and background publication for
every owner; the full lifecycle gate explicitly requires it. The unchanged 8-Project
and 65-Project workloads are opt-in `stress` capacity qualifications with one shared
ten-minute deadline per case. Moving those capacity experiments does not remove the
cross-window real-process correctness boundary from the normal gate.

The JSON scanner keeps a three-block fragmentation case in normal validation;
the two 8 MiB memory qualifications are `stress`. Authority overload coverage
keeps a small saturated-cache/backlog scenario with a reduced test work budget;
the original 256-active-attempt scenario is `stress`. Both retain mixed lease
modes, renewal deadlines, deferred admission, continued discovery, and stale-clock
isolation assertions. These scale cases remain available with `--run-stress`.

## Optional stress qualification

When adding or maintaining tests, contributors must classify expensive cases:

- Apply `@pytest.mark.stress` to scale, sustained-load, throughput, and large
  working-set qualifications whose purpose is measuring capacity or performance.
- Apply `@pytest.mark.slow` to functional correctness tests whose execution cost
  makes them unsuitable for the fast development loop. Use pytest duration
  reports to inform this classification; do not classify by filename alone.
- For mixed parameter matrices, mark only the expensive parameters with
  `pytest.param(..., marks=pytest.mark.stress)` or `pytest.mark.slow`; retain
  ordinary functional and boundary parameters in normal validation.

Choose markers by test purpose, not merely elapsed time. A slow crash-recovery
correctness test requires `slow`, not `stress`. Neither marker permits weakening
assertions or removing required lifecycle coverage.

`stress` marks scale, sustained-load, throughput, and large working-set
qualification. Source pytest runs deselect these cases by default, including
feature and release preflight. Opt in explicitly:

```bash
./scripts/dev test tests/integration/qexp --run-stress -m stress -q --durations=20
```

Select a file or node to bound an experiment; `--run-stress` permits stress cases,
while `-m stress` selects only those cases. A path or `-m stress` alone does not
opt in. Deselected cases are not passing evidence. These experiments are manual,
not an additional release gate. Keep each selected case within ten minutes.

`slow` is separate: it describes functional tests unsuitable for a fast loop and
does not globally exclude them. Unit currently includes slow functional tests;
general Integration and the release profile use their documented selections.
Keep small functional and boundary regressions in normal validation when moving
large parameters to `stress`. Crash-recovery, durability, and lifecycle tests
must not be reclassified solely because they start subprocesses or run slowly.

## qexp resource and lifecycle protection

Before implementing or changing qexp Integration tests, apply the isolation and
cleanup requirements in this section. Lightweight checks on restricted platforms
must not be reported as real Linux lifecycle evidence.

Use `./scripts/dev test tests/unit/qexp -q` for qexp Unit tests and select
Integration files by changed collaboration, persistence, CLI, or scheduling
behavior. Use complete `qexp-integration` when impact requires it or the user
requests it; [tests/readme.md](../../tests/readme.md) lists entry points. The
release profile also excludes opt-in `stress` cases. Machine lab tests
remain part of qexp Integration and can be selected by path.

qexp Integration supplies the healthy bounded-clock prerequisite in both the
pytest process and fresh child interpreters. Child agents and I/O workers use a
test-owned `chronyc` provider on PATH; wall time, TTL calculations, lease checks,
and fail-closed behavior remain production code. Clock-failure cases must
explicitly replace the provider evidence they exercise.

Multi-Project first-launch checks (including newly added bindings), initial
idle-policy quiescence, five-Project registration/recovery enrollment, and the
default authority workload use a 30-second functional startup wait, approved on
2026-10-04. Registration preparation and recovery enrollment share one deadline
measured from agent launch. Idle shutdown retains its separate ten-second bound
after confirmed initial quiescence. This is separate
from the product's already-recovered, two-blocked-worker latency qualification:
its 15-second foreground completion and two-second worker bounds remain intact.
Restart recovery, terminal convergence, identity, and resource-accounting
assertions retain their existing requirements.

The default authority workload invokes the same real agent loop without
per-operation filesystem/lock sampling. Sampling is observational overhead,
not part of the functional cold-start contract. Explicit workload dimensions,
startup profiling, or `--authority-measure-operations` enable it; requesting only
`--authority-workload-output` records uninstrumented timing and outcome evidence.
Reports declare `operations_instrumented`, and failure diagnostics include each
Task's state before cleanup. The 30-second startup, 15-second terminal/accounting,
identity, single-launch, and resource assertions are unchanged.

Every qexp Integration test must own isolated temporary roots, HOME/XDG,
runtime roots, and ledger-based cleanup checks. Never use the
production default authority or resources that can collide
with a developer's real qexp agents. Leaked participants, process groups, or cleanup
diagnostics must fail the owning test.

`machine_lab` belongs only to Integration. `qexp_fast_io` changes fixture I/O behavior.

Read the [product compatibility policy](../spec/qexp_product_spec.md#compatibility-policy)
and runtime invariants before changing protected behavior. Do not rewrite a
protected test to accommodate a regression. Refactoring test infrastructure
must preserve the protected behavior.

Non-Linux or restricted environments provide only the evidence they can
actually execute. Distinguish static/lightweight checks from real Linux process
and lifecycle coverage; never report a platform limitation as a passing test.

## Failures, reruns, and reporting

Classify failures as product regressions, test defects, or environment problems,
then diagnose the smallest failing case. Record reproductions for flaky tests;
a passing retry is not proof of stability. Never weaken assertions or hide real
collaboration boundaries to make a lane pass.

After a fix, rerun failed tests and checks whose evidence the fix invalidated.
Expand when it touches shared behavior or reveals adjacent risk. Avoid repeating
unaffected checks without a reason. During development, stop once relevant
behavior and applicable escalation conditions have sufficient evidence and no
later edit has invalidated it. Record blocked checks and residual risk; a blocked
mandatory gate remains a blocker to integration or release.

Report the behavior changed, the reason for the validation scope, actual commands
and results, and required checks that could not run with their limitations.
Collection, a new test file, or a manual observation alone cannot replace
behavioral assertions. Unrelated suites need not be listed as missing evidence.
