# History

## v1.6.0

- **Built-in optimizers (`qqtools.torch.optim`)**:
  - Add `HybridMuon` (`optim.optimizer: hybrid_muon`) with vectorized Newton-Schulz updates, automatic 2D/non-2D parameter partitioning, phased optimization support, DDP layout agreement, and lazy torch-free imports.
  - Add `ScheduleFreeAdamW` (`optim.optimizer: schedule_free_adamw`) with Defazio et al. (2024) three-sequence `(x, y, z)` training/evaluation projections, internal linear warmup, two-rank DDP lifecycle settlement, and lazy torch-free exports.
- **Unified `OptimPlan`, 2-kind `OptimRuntime`, and `v1.6.0` checkpoint envelope (`qpipeline` & `qConfigGen`)**:
  - Unify declarative scheduling (`optim.scheduler`, stage-local arrow DSL, `optim.phases`, `warmup_params`) onto `OptimPlan` / `OptimController` / `PlanScheduler`, and split runner execution cleanly into two runtime kinds (`"plan"` and `"bound"` for `plateau` and Python-injected optimizers/schedulers).
  - Standardize training checkpoints on the `v1.6.0` envelope (`qqtools_version`, `optim_runtime_kind`, single progress clock in `state.global_step`, `optim_plan_state`) with preflight integrity checks and bidirectional `resume`/`fork`.
  - Enforce strict `qConfig` YAML keys (`ADR-QPIPELINE-0012`), align `qConfigGen` schemas and torch-free interactive wizard flows with public `qConfig` (including `hybrid_muon` and `schedule_free_adamw`), and preserve default `load_yaml` failure on non-mapping roots.
  - **Breaking module path change**: relocate `qqtools.plugins.qpipeline.entry_utils.type_qconfig` to `qqtools.plugins.qpipeline.qconfig`, with torch-free lazy top-level re-exports (`qConfig` and all typed config dataclasses) on `qqtools.plugins.qpipeline`.
- **Scheduled `1.6.0` compatibility removals (`QQTOOLS-COMPAT-0033`–`0049`)**:
  - Remove all 11 deprecated compatibility shims scheduled for `1.6.0`, including `qEMA` `get_init_args()` fallback, `qqtools.softmax` / `qqtools.torch.qscatter.softmax` aliases, legacy `lambda` scheduler (`get_lambda_lr`), `qWarmupScheduler.re_init()`, `build_null_scheduler()`, `NullOptimizer`, `extra_ckp_caches`, `ComboLoss` / `parse_comboloss_params()` / legacy `natoms` & `batch_size` DDP loss arguments, and legacy `qexp` `machine_scope` cleanup cursor handoff.
- **`qexp` and operational compatibility**:
  - Polish `qexp` status UX (`ps` / `show` / `queue`). Existing Format-7 `qexp` projects remain operational level L0 from `v1.5.6`.
  - For `qpipeline`, use one `1.6.0` build across all DDP ranks; checkpoints written prior to `v1.6.0` (without `optim_runtime_kind`) are not resumed directly by `1.6.0`.

## v1.5.6

- **qpipeline training behavior change** ([migration guide](docs/guides/qpipeline.md#training-loss-and-counts)). Return a local mean and its effective count. Remove task-side DDP scaling before upgrading. The runner now uses that count for ordinary DDP steps and training reports, including unequal batches. For fixed-width `[N, 3]` MSE this corrects a threefold gradient error. A custom cubic example with counts 1 and 3 gives gradient 61.5 instead of 42 with equal rank weights or 91.5 with duplicate scaling.
- Named loss pairs support independent denominators with accumulation disabled. The guide's example gives 8.5 for independent means and 7 for a shared per-graph mean. Each head has its own `loss.<name>` average. Invalid counts, malformed loss pairs, and entirely empty optimizer windows fail before updates. Built-in training means handle empty selections and no longer replace nonfinite predictions.
- Built-in loss hyperparameters (`optim.loss_params` and per-head `params` in multi-head dict `optim.loss`) are now validated and passed through to built-in losses (`huber.delta`, `smooth_l1.beta`, `ce.label_smoothing`, `focal.alpha`/`gamma`). Previously ignored `loss_params` now activate or fail fast; set `loss_params: null` when overriding inherited parameterized configs to a parameterless loss. `optim.loss: comboloss` (and aliases), `parse_comboloss_params()`, `ComboLoss`, legacy DDP loss arguments `natoms`/`batch_size`, and extra `ComboLoss` keywords emit `FutureWarning` pending removal in 1.6.0 (`QQTOOLS-COMPAT-0047`–`0049`).
- **qpipeline EMA, DDP, and resume updates**:
  - Preserve DDP gradient synchronization across EMA evaluation (`ADR-QPIPELINE-0010`) and change the default `optim.ema_params.auto_offload` from `true` to `false`. Unchanged configs with EMA enabled now keep training weights in place and evaluate on the EMA copy, which may require GPU memory for a second model copy during evaluation unless `auto_offload: true` is set explicitly.
  - Add `optim.ema_params.device` placement (`"cpu"` default or `"model"` co-located with training weights; mutually exclusive with `auto_offload: true`) and vectorized native `qEMA` updates.
  - Pack DDP metric reductions, tighten runner startup and checkpoint tracker-policy validation, and skip mid-epoch resume batch I/O at the sampler layer for standard map-style `DataLoader`s.
- **Retired APIs and removals**:
  - `qPipeline.regist_extra_ckp_caches()`, `qPipeline.extra_ckp_caches`, and `train_runner(extra_ckp_caches=...)` now fail fast with `RuntimeError` until removal in 1.6.0 (`QQTOOLS-COMPAT-0046`); persist task state via `qTaskBase.state_dict()` or model `state_dict()`.
  - Remove legacy `qqtools.plugins.qpipeline.middleware` (`bspm`, `ef`) and duplicate `qqtools.utils.AvgBank`.
- Operational level L0 from 1.5.5. Upgrade the package for new jobs, using one version across ranks. Checkpoint formats are unchanged. Existing jobs continue with zero interruption and no migration command.

## v1.5.5

- `qpipeline` and `qConfig` (compatibility level L0):
  - Add the `one_minus_sqrt` phased decay curve, shared safe AST expression evaluator, and `qSafeExprLR` (`optim.scheduler: expr` with `T_max` and phased `expr` curves), and deprecate standard-mode `lambda` (`get_lambda_lr`), `qWarmupScheduler.re_init()`, `build_null_scheduler()`, and `NullOptimizer` with `FutureWarning` until removal in `1.6.0` (`QQTOOLS-COMPAT-0043`–`0045`).
  - Add unified read-only `BatchContext` and `Stage` (`TRAIN`, `VAL`, `TEST`, `INFER`) opt-in `ctx` injection for `batch_forward` and `batch_loss` (masking training-only fields during evaluation and inference), align `infer_runner` distributed/mode handling, and remove dead eval/hook state.
  - Add opt-in higher-precision `qEMA` accumulation (`optim.ema_params.accum_dtype`) and consolidate EMA restore/offload context handling.
  - Clean up standard scheduler setup, `warmup_epochs`, and checkpoint preflight; default omitted `weight_decay` to `0.0` across optimizers and guard standard checkpoint param-group layouts on restore. See the [qpipeline guide](docs/guides/qpipeline.md#higher-precision-ema-accumulation-accum_dtype) and [qConfig reference](docs/spec/qconfig.md#qsafeexprlr-expr).
- `qexp` (compatibility level L0 from v1.5.4) decouples queue observation query budgets from scheduling budgets, adds converging maintenance-only `ScopeFence` compaction (bounded nonblocking background rotation with lock-separated local cursor at `MAINTENANCE_SCOPE_COMPACTION(81)` plus resumable full-scope `qexp admin repair` compaction), and guards unit tests against accidental daemon spawns.
- `qneighbor` (compatibility level L0) adds adaptive count-first cap tightening for Warp periodic/OBC neighbor searches.
- CI splits CPU-only preflight into parallel coverage-preserving lanes.

## v1.5.4

- **qexp upgrade from v1.5.3 requires a coordinated Agent stop (L2, owner-approved).** Pause submissions and administrative writes, run `qexp agent stop` on every host sharing the Project root (running training workloads continue uninterrupted), install the same `1.5.4` wheel everywhere, then run `qexp agent start` on all hosts. Existing Format-7 projects (`1.5.0`–`1.5.3`) upgrade in place without offline migration; once any non-default `priority` or `expedited` record is written, rollback to pre-priority builds is unsupported. See the [upgrade guide](docs/spec/qexp/qexp_upgrade_guide.md#queue-priority-update-format-7-owner-approved-l2).
- `qexp` adds Group scheduling priorities (`low`, `normal`, `high` via `qexp group create --priority` / `qexp group set --priority`) and single-task urgency (`qexp run --expedite`, `qexp clone --expedite`, batch manifest `expedited`, and `qexp task expedite [--clear]`) ordered by `(role_rank, priority_band, queue_rank, task_id)` using sparse additive Format-7 encoding, and redesigns `qexp queue` with a compact machine strip and deduplicated rows.
- `qpipeline` and `qConfig` (compatibility level L0) add phased optimization (`optim.phases`) and warmup–stable–decay (WSD) DSL (`optim.scheduler`) with step/epoch/relative durations, optimizer switches/resets, per-phase `ema_decay` overrides, `$BASE` named-phase merges, dotted CLI overrides, and standalone `OptimPhaseController` / `ParamGroupLayout` / `compile_optim_phase_plan` APIs; add `runner.resume_mode: fork` and `runner.early_stop.enabled: false`; publish `regular` and `best` checkpoints atomically via shared `qqtools.utils.atomic_file` (also reused by `qqtools.config`); and fix explicit `ckp_file` validation across `qpipeline`, `runner`, and `CheckpointManager` to fail fast with `FileNotFoundError` when `ckp_file` is empty, missing, or a directory instead of silently starting from scratch. See the [qpipeline guide](docs/guides/qpipeline.md#phased-optimization--checkpoint-forking) and [qConfig reference](docs/spec/qconfig.md#phased-optimization).
- `qneighbor` (compatibility level L0) adds unbounded radius neighbor search (`max_neighbors=None`) for COO (`neighbor_list*`) and direct CSR (`neighbor_csr*`) APIs across CPU, Warp, and Triton backends with hardened uncapped kernels and benchmark reporting (`neighbor_matrix*` rejects `max_neighbors=None` with `TypeError`). See the [qneighbor guide](docs/guides/qneighbor.md#dedicated-boundary-calls).

## v1.5.3

- qneighbor adds exact `knn_list` and `knn_matrix` searches, including dedicated `_obc` and `_pbc` variants. **Breaking change** — replace imports and calls of `radius_graph` or `open_radius_graph` with `neighbor_list_obc` using the same arguments. See the [qneighbor guide](docs/guides/qneighbor.md#exact-knn-without-a-cutoff).
- qneighbor adds direct target-major CSR radius neighbor APIs (`neighbor_csr`, `neighbor_csr_obc`, and `neighbor_csr_pbc`) across CPU, Warp, and Triton backends, standardizes working-precision squared-cutoff comparisons (`< cutoff_working^2`), and improves Warp large-`k` OBC routing. See the [qneighbor guide](docs/guides/qneighbor.md#dedicated-boundary-calls).
- qexp (compatibility level L0 from v1.5.2) hardens cancel supervision against external submit failures and shared backoff, reaps `SIGKILL`-orphaned guardian process-group children in the detached runner, and unifies remote machine summary decoding for `qexp queue`.
- `qqtools.o3` aligns `Irrep` parity comparison ordering (`__lt__`/`__gt__`) with `e3nn`.

## v1.5.2

- **qexp upgrade from v1.5.1 requires a coordinated Agent stop (L2).** Pause submissions and administrative writes. Run `qexp agent stop` on every host before replacing any installation. Install the same 1.5.2 wheel everywhere, then run `qexp agent start` on all hosts. Keep training processes running. Mixed Agent versions are unsupported. Use the same coordination for rollback. See the [upgrade guide](docs/spec/qexp/qexp_upgrade_guide.md#queue-and-renewal-update-format-7).
- qexp now accepts submissions with local intake disabled while preserving registration checks. Enabled machines can claim the work. Queue scans refresh available work, registration history is bounded, and health and fault data are published together. Progress percentages and terminal-width-aware layouts improve `ps`, `show` and task listings.

- qEMA now supports an optional `model.clone_structure()` hook for models that need custom copying. Selecting `get_init_args()` emits a `FutureWarning` until qEMA drops support in 1.6.0. Models without hooks use deepcopy. Initialization now reports copying failures and rejects unsafe parameter or buffer ordering. See [the migration guide](docs/guides/qpipeline.md#how-qema-copies-a-model).
- When updating Python callers of qexp, remove the `require_class_a_for_multiwriter` keyword from calls such as `submit`, `batch_submit`, `clean`, and `ProjectStore`, even when passing `False`. Omit `check_multiwriter_qualification` when calling `ProjectStore.validate_project_contract()`. For an explicit storage diagnostic, run `qexp admin qualify-mount` separately. CLI usage and stored data are unchanged.

## v1.5.1

- `qexp` (compatibility level L1 from v1.5.0):
  - Register additional machines directly with `qexp project register PATH`. Missing or failed Class A mount reports no longer block registration, submission, or scheduling. Shared storage still needs reliable cross-host locking, atomic hard links, visibility after lock handoff, and durable file and directory sync.
  - Keep `qexp admin qualify-mount` as an optional diagnostic. The probe uses Linux boot UUIDs to avoid comparing monotonic timestamps across hosts whose containers share an image machine ID. Run both endpoints with the same qexp version.
  - Accept symlinks to Project directories in the CLI and save the physical path. Continue to reject linked `.qexp` directories and archive paths. Guard physical path resolution under machine locks.
  - Upgrade from v1.5.0 one machine at a time with `python -m pip install --upgrade qqtools==1.5.1` and `qexp agent restart`. Existing Format-7 projects need no migration. Older clients and agents may still enforce mount qualification until upgraded.

## v1.5.0

- `qexp` (compatibility level L3 workload-drain clean-break cutover; owner-approved):
  - Ship the Format-7 clean-break architecture: flat `schema/version.json` (`format: 7`, `minimum_reader_format: 7`, fail-closed `unsupported_project_format` on legacy Format 5/6/nested-7 roots), `MachineRuntime` schema v2 (`projects-registry.json`, single-file 10-state `LocalResponsibilityRecord` ledger, single-file `preemptible-lease.json`), `AF_UNIX SOCK_STREAM` `QXP2` 4-slot isolated workers, pure shared-FS `ScopeFence`-fenced CoW projections (Ready, Dependency, and 6-view Observation `obs:00..0f`, removing SQLite `LocalObservationCache`), Class A two-endpoint mount qualification (`qexp admin qualify-mount`), and pure-stdlib wire-v3 `qqtools.qexp.progress` SDK. No in-place migration or mixed-version window is supported; drain workloads, stop all legacy agents, archive legacy roots, and reinitialize per `docs/spec/qexp/qexp_upgrade_guide.md`.
  - Default new machine initialization to a `1`-slot CPU lane capacity, republish machine snapshots immediately on async GPU probe transitions with bounded `qexp up` readiness-probe retries, and polish CLI output (`qexp up` agent-status deduplication, `qexp ps` `queued` vs `blocked` count and hero reconciliation, validation-stage display alongside global progress, and pull-log ETA estimation across gradient accumulation).
- `qpipeline` (compatibility level L0):
  - Align `qpipeline` progress hooks (`qpipeline/integrations/qexp_progress.py`, `runner/agent.py`, `runner/runner_utils/progress.py`) with the Format-7 wire-v3 `qexp` progress contract and emit global step/epoch progress in default training logs so `qexp ps` pull-log progress and ETA work without requiring `--live-progress`.
- `qqtools.nn` (compatibility level L0):
  - Remove the deprecated top-level `qqtools.nn` forwarding shim (`QQTOOLS-COMPAT-0036`, deprecated in `v1.4.4` in favor of `qqtools.o3`).

## v1.4.13

- `qexp` (compatibility level L0):
  - Consolidate scheduling eligibility predicates, attempt-identity checks, the cancellation commit protocol, and claim replay across `domain/policies.py`, `domain/attempt_invariants.py`, `ranked_v1/provider.py`, `runtime/execution_transitions.py`, `runtime/attempt_supersession.py`, `runtime/group_cancellation.py`, `scheduling/project_io_transitions.py`, `scheduling/offline_authority.py`, and `observer.py`.
  - Retire offline pre-launch lease renewal writes and the unused `resolve_execution_authority` resolver (`scheduling/offline_authority.py`, `runtime/lease.py`), and remove redundant `DriverServices` hooks while unifying recovery I/O entry (`agent/project_io/controller.py`, `drivers/`, `agent/recovery_enrollment.py`).
  - Harden read-only snapshot observation (`ProjectIOExecutor.read_only_snapshot` and transient missing-file handling in `binding_blockers` / `inspect_local_drain`), reuse `owners_doc` and group metadata during `ready_v3` bounded scans, and balance `qexp` CI shards with deterministic timing weights (`scripts/ci/qexp_shards.py`).
- `qqtools` core (compatibility level L0):
  - Defer top-level root exports (`ctx`, `use_ctx`, `LazyImport`, `qDict`, `hasattr_safe`, `getmultiattr`, `is_override`) via `lazy_export` in `src/qqtools/__init__.py` to reduce CLI cold-start overhead and stabilize the `qexp` startup budget test.

## v1.4.12

- `qexp` (compatibility level L2 coordinated agent stop for Wave 1 cutover; L0 for concurrent log progress pull):
  - Retire active `orphaned` Attempt lifecycle and both orphan recovery pipelines (`attempt_recovery.py`, `orphan_recovery.py`, `authority_orphan_recovery`, and `full_audit` phase `"orphan_recovery"`), bump `full_audit` descriptor schema to v3 (8 phases), and preserve read-only inspection for historical detached `orphaned` records and completed v2 descriptors (owner-approved **L2** cutover: stop all agents, upgrade from `v1.4.11` to `v1.4.12`, then start agents; passive runners and training workloads remain uninterrupted; see `docs/spec/qexp/qexp_upgrade_guide.md`).
  - Purge five completed compatibility shims (`QQTOOLS-COMPAT-0035` v1-to-v2 `inventory.json` auto-migration, `QQTOOLS-COMPAT-0037` `ranked-queue-v1` transition/auto-activation/wire shim, `QQTOOLS-COMPAT-0038` legacy Idle Job demand and idle-guard worker paths, `QQTOOLS-COMPAT-0039` `task-events-v2` upgrade coordinator and pre-v2 paths, and `QQTOOLS-COMPAT-0041` legacy `machine_scope` cleanup cursor handoff) while retaining permanent decoding for historical terminal Tasks.
  - Pull fallback Option-D log-tail progress concurrently per task (`progress_pull.py`, `task_list_observation.py`) with bounded daemon workers (`MAX_CONCURRENT_LOG_PULLS = 8`, widened `0.30s` per-task / `1.0s` batch budgets), atomic in-flight deduplication across overlapping polls, and parsing of completed tail reads so slow or stalled shared-FS log files no longer starve sibling tasks into `unavailable (no report yet)`.

## v1.4.11

- `qexp` (compatibility level L0 / L1):
  - Replace shared cleanup backoff with per-host local eligibility (`cleanup-local-<operation_id>.json`) and machine-affine cleanup scheduling (`runtime/cleanup_maintenance.py`, `runtime/maintenance_service.py`, `runtime/maintenance_outbox.py`) so unreachable peers no longer starve other machines, while retaining bounded L1 handoff adoption for legacy `v1.4.10` `machine_scope` cursors (`QQTOOLS-COMPAT-0041`, scheduled for removal in `1.6.0`).
  - Normalize `task_observation` cross-client directory stamps (`runtime/observation/maintenance.py`) by setting device slot `0` to `0`, preventing multi-client NFS/FUSE mounts with differing `st_dev` values from causing repeated full-scan rebuild loops.
  - Refine CLI visual hierarchy and progressive feedback (`cli/activity.py`, `cli/output/components.py`, `docs/spec/qexp/qexp_cli_design.md`): add a column-0 LED rail with aligned context lines, unified segment-boundary path elision, and delay-gated transient `stderr` spinners/progress bars for slow lifecycle, `doctor`, `wait`, and bulk commands.

## v1.4.10

- `qexp` (compatibility level L0):
  - Unify machine GPU resource observation (`runtime/gpu_resources.py`, `runtime/machine_resource_observation.py`) and group worker listing across `machine list`, `queue`, `group`, `ps`, `observer`, `gather`, and scheduling readiness, consistently distinguishing unknown or stale GPU capacity in CLI views.
- `qqtools.plugins.qgraph` (compatibility level L0):
  - Rename canonical edge-order terminology and `Topology.with_source(..., input_order=...)` from `"canonical"` to `"csr"` across `qgraph` APIs, docs, and benchmarks.

## v1.4.9

- `qexp` (compatibility level L0 / L1):
  - Unify execution ownership, transactional Attempt supersession (`runtime/attempt_supersession.py`), and shared authority scanning (`runtime/supersession.py`, `runtime/authority_scan.py`), add `qexp cancel --supersede-attempt ATTEMPT_ID` as an explicit L1 operator escape hatch for orphaned `holder_bound` Tasks after machine state loss, align detached-Attempt observation across `wait`, `observer`, `doctor`, `historical_retry`, `offline_records`, and worker removal, and let returning-host natural exits and committed `SIGKILL` decisions release GPUs cleanly.
  - Unify lock-free machine liveness observation (`runtime/machine_observation.py`), persist L1-safe additive owner provenance (`owner_registration_generation`, `owner_runtime_instance_id`) on claims and Attempts plus best-effort `adopted_from_*` provenance on `registration.json`, and surface read-only ownership/supervision diagnostics (`runtime/ownership_observation.py`) across `ps`, `why`, `show`, `doctor`, `cancel`, and `up --adopt-existing`.
  - Lock the Core CLI visual language (`cli/output/components.py`), add a Task spinner and visual regression suite, and consolidate `qexp` specifications under `docs/spec/qexp/`.
- `qqtools.plugins.qgraph` / `qqtools.q3g` / `qqtools.torch.qscatter` (compatibility level L0):
  - Rename `qqtools.torch.qscatter.softmax` to `scatter_softmax` (retaining `qqtools.softmax` and `qqtools.torch.qscatter.softmax` `FutureWarning` aliases under `QQTOOLS-COMPAT-0040` until `1.6.0`) and `qqtools.plugins.qgraph.softmax` to `segment_softmax`.
  - Flatten the `qqtools.q3g` lazy facade, add `RowLayout`, `Topology.from_csr`, `Topology.from_coo`, and bare `segment_softmax` / `segment_sum` row ops, and add `docs/guides/qgraph.md`.

## v1.4.8

- `qexp` (compatibility level L0 / L1; L2 coordinated agent stop for `QQTOOLS-COMPAT-0039`):
  - Fence Task observation publication with durable invalidation before authority mutations, detect lost event tails, unify bounded live Task pagination, and ship the owner-approved L2 machine coordinator `qexp admin upgrade advance --enable-task-events-v2` (`QQTOOLS-COMPAT-0039`, preserving running workloads; see `docs/spec/qexp_upgrade_guide.md`).
  - Unify ordinary Project I/O request lifecycles (`OrdinaryPass`), decide grants from current executor facts, settle completions and replay resolutions safely, preserve stale receipts on retry, and recover admission turns and clean read conflicts.
  - Guarantee bounded ranked scheduling progress under slow returning I/O, add L1 machine-rolling fair maintenance rotation and negative-scan coverage proofs, unify activation checkpoint publication and interrupted activation recovery, and fix the `GroupMaintenance` source-capture loop.
  - Harden Agent shutdown, replacement ownership evidence, and publication attribution; simplify Idle Job training-demand driving and pre-spawn revocation (`QQTOOLS-COMPAT-0038`); unify Worker GPU limits and Retry writes; show CLI and running Agent versions in `qexp agent status`; and polish CLI visual hierarchy, progress bars, and long-path layout.
- `qqtools.plugins.qgraph` / `qqtools.q3g` (compatibility level L0):
  - Add unified `Topology` and closed differentiable sparse graph plugin with vectorized Triton kernels using hardware grids and grid-stride loops.
- `qqtools.o3` (compatibility level L0):
  - Add `JointNorm`, `SeparableNorm`, `DegreeNorm`, and `DegreeMagnitude`.
- Developer tooling, branding, and documentation (compatibility level L0):
  - Add declarative `dev-profiles.toml` for shared multi-worktree development environments via `./scripts/dev env`.
  - Switch `README.md` to Cobalt light/dark logos, add `docs/development/qexp-architecture.md` and `ADR-QEXP-0012`, update `docs/guides/qexp.md` for `ranked-queue-v1`, fix broken documentation links and anchors, and condense `docs/development/` into high-density agent-oriented references.

## v1.4.7

- qexp (compatibility level L0 / L1):
  - Complete Phase 3 `ranked-queue-v1` cutover (`QQTOOLS-COMPAT-0037`, `legacy_removed` in `1.4.7`, L1 machine-rolling compatible from `1.4.6`): purge legacy `cursor_v1` scheduling paths while retaining peer-gated automatic activation hooks, migrated-claim provenance reads, and the bounded single-host `1.4.6`-controller/`1.4.7`-worker wire-envelope shim until final purge in `1.6.0`.
  - Introduce the core kernel product abstraction architecture, extract pure `project_io` cores, tighten internal layering boundaries, and implement project-scoped task gather with stabilized ranked scheduling.
  - Add terminal cleanup waivers for retired and unregistered peers, surface recent failed-task recency in `qexp ps`, and harden `qexp doctor --fix` intake wait convergence.
- Packaging, branding, and documentation (compatibility level L0):
  - Restructure root `README.md` into a concise overview and quick-start entry point, split detailed guides into `docs/guides/{qexp,qneighbor,qpipeline}.md` (with a `qexp` architecture diagram), and add font-independent SVG brand logos (`static/logo-{light,dark}.svg`, `static/colorways/`, and `scripts/generate_logo.py`).
  - Remove the redundant `qneighbor-triton` optional extra from `pyproject.toml` and update `qneighbor` missing-backend guidance and tests accordingly.
- Developer tooling and CI:
  - Unify local and CI `release preflight` with minimal-environment `qexp` shards, wheel smoke validation, fail-closed skipped-nodeid checks, cross-attempt shard reruns, restored `li06` lifecycle gate matrix, and faster hotspot unit/integration test execution.

## v1.4.6

- qexp (compatibility level L0 / L1):
  - Add `ranked-queue-v1` opt-in core scheduling contract and bounded First-Fit `ready_v3` sidecar index (`QQTOOLS-COMPAT-0037`, L1 machine-rolling compatible): Fork B+ Task placement (`group` / `machines` / `private`), `qexp run` / `clone` `--worker` and `--front` controls, `qexp task move` (`--front`/`--back`), `qexp task pause`, `qexp task resume`, and `qexp task placement set` (`--group-pool`/`--worker`), monotonic `queue_rank` authority, single-bucket/subset-capped `ready_v3` traversal with resumable compaction and crash-consistent rebuilds, `primary_demand` quiescence and cross-lane reservation guards, and online Project activation (`--enable-ranked-queue`) while preserving legacy `cursor_v1` Projects.
  - Add strictly read-only `qexp queue` visualization (L0) for inspecting queued Tasks, placement eligibility, machine capacity/budget summaries, and blockers (reporting `completeness: "unsupported"` on `ranked-queue-v1` / `ranked-queue-activating-v1` Projects).
  - Gate enabled Project dormancy on persisted initial snapshot-observation receipts, re-validate resident bindings on `registry_revision` advances, preserve completed orphan-recovery results when a runner exits mid-recovery, retag `process_registration` fencing tokens on orphan recovery, and retire abandoned `scheduler_launch_authorize` requests once their reservation is absent.
- `qqtools.o3` (compatibility level L0):
  - Add per-path `path_scales` support and CUDA zero-copy per-output-bucket fused GEMM for `mode="uvw"`, `c_in2 == 1` (`learned` and shared `external` weights) in `CGTP` with strict ordered-sequence/finiteness validation, `device="meta"` compatibility, and `extra_repr` reporting.
  - Add CUDA `matmul` fast path for `S2Grid` (`to_grid`/`from_grid`), analytic low-degree (`l=0, 1`) `wigner_D` with second-order autograd preservation, and order-invariant `autocast` dtype handling in `Irreps.D`.
- `qqtools.torch.qscatter` (compatibility level L0):
  - Add dispatch-free atomic scatter operations (`scatter_add`, `scatter_sum`, `scatter_mean`, `scatter_max`, `scatter_min`, `scatter_prod`), `SoftmaxLayout`, and `padded_softmax`.

## v1.4.5

- qexp (compatibility level L0 / L1):
  - Prune non-queued Tasks from the `offer-deadlines` index under `task_lock` with flat-locator revalidation so stale deadline entries do not block quiescence or maintenance.
  - Bound `group_cancel` membership-coverage waits with bounded escalation to `intervention`, isolate waiting `group_cancel` descriptors from Idle Job blocking, schedule the earliest project-wide retry deadline across mixed descriptors, and persist crash-consistent additive `active_slots` scheduling metadata in `queue.json` (L1 machine-rolling compatible) for zero-read outbox idle classification.
  - Pause Idle Job countdown across brief transient observation-time unknown demand instead of resetting immediately (while preserving immediate resets on `IdleGuardRejection`, `executor_unready`, and `launch_handoff_pending`), and raise the quiescence probe slice deadline for slow shared storage.
  - Surface Idle Job and maintenance blockers in `qexp status`, `qexp agent status`, and `qexp agent diagnostics active` via machine-local `maintenance-blockers.json` snapshots (L1 compatible) carrying freshness, coverage (`complete`/`partial`/`unavailable`), truncation, omission, and `work_generation` metadata.
  - Ensure test-mode detached agents exit cleanly when their parent process dies.
- `qqtools.o3` (compatibility level L0):
  - Optimize `CGTP` in `qqtools.o3.nn.tensor_product` with guarded dense fusion for unweighted `uvu` (`c_in2 == 1`) contractions and pre-scaled Clebsch–Gordan buffers.

## v1.4.4

- `qqtools.o3` / `qqtools.nn` (compatibility level L0):
  - Add `qqtools.o3` equivariant SO(3)/O(3) tensor and neural-network package (`Irreps`, spherical harmonics, Wigner-D rotations, S2 grid transforms, `Linear`, `TensorProduct`, `EquivariantDropout`, and functional helpers), unify top-level `lazy_submodule` exports, and deprecate the top-level `qqtools.nn` forwarding shim (`QQTOOLS-COMPAT-0036`, emitting `FutureWarning` until removal in `1.5.0`).
- qexp (compatibility level L0 / L1):
  - Add strictly local-only `qexp status` (with `--check`, `--details`, `--json`, and `-p` Project targeting) and Project-optional `qexp doctor` (with guarded interactive `doctor --fix`, unavailable-Project retirement/drain guidance, and single-read/single-lock I/O and cold-start optimizations).
  - Add automatic L1 machine-local `inventory.json` v1-to-v2 migration (`QQTOOLS-COMPAT-0035`, `transition_purged_in = "1.5.0"`) during `agent start`, `agent restart`, and `agent run` for provably equivalent entries, with `0o600` byte-exact backups, strict read-only `status`/`doctor` diagnosis, and guarded `doctor --fix` recovery for enablement divergence.
  - Add Phase 1 machine capability health reporting (`capabilities.idle_job`) across `qexp status`, `machine_doctor`, and `project_doctor` without mutating core `intake` verdicts or `qexp status --check` exit semantics, while flagging `training_admission_impact` when unresolved Idle Job ownership or cleanup faults may block training admission.
  - Preserve readiness and snapshot-observation validity for validated dormant Projects, prune dormant bindings from snapshot publication health on empty intents, wake enabled dormant bindings when `registry_revision` advances, resolve stale `project_snapshot_overdue` findings when a binding is disabled, and isolate the `qexp ps --watch` sleep hook from global `time.sleep`.
  - Document the qexp machine-local scheduling boundary (§15.7) and global multi-machine dispatch non-goal (§18) in `docs/spec/qexp_product_spec.md`.

## v1.4.3

- qpipeline:
  - Fail fast on missing `ema_state_dict` during checkpoint resume when EMA is enabled, rather than silently skipping EMA state restoration.
- Developer tooling and CI:
  - Clamp `qexp` machine-agent wait intervals on transient `agent_lifecycle_guard` contention, pending partition observation, and bounded startup readiness convergence, and harden `qexp` integration tests against ANSI color output on TTY terminals, deferred cross-test GC finalizers, and continuous-observation quiescence races.

- torch.qdataset (compatibility level L0):
  - Consolidate `qDictDataset`, `qLmdbDataset`, `qLmdbDatasetBase`, and `_BalancedDatasetProvider` under `qqtools.torch.qdataset`, with `FutureWarning` forwarding shims at `qqtools.torch.qlmdbdataset` and `qqtools.torch.qbalanceddataset` (`QQTOOLS-COMPAT-0033`, scheduled for removal in `1.6.0`).
  - Add `qSubView` deterministic index-subset artifact format (`subview.yaml` + `indices.npz`) and integrate `from_subview()` / `with_subview()` / `load_data()` across `qDictDataset` and `qLmdbDataset`, including single-pass `data.lmdb` / `data.pt` materialization, `balance_meta.npz` (`logical_costs` + `sample_costs`) caching, seed-independent `rewrite` reload, and one-time `FutureWarning` for legacy `qDictDataset` subclasses without `load_data()` (`QQTOOLS-COMPAT-0034`, scheduled for removal in `1.6.0`).

- qexp (compatibility level L0):
  - Add `qexp clone <TARGET>` Everyday command to fork any committed Task into a new Task via existing `submit_specs` without mutating source Tasks, Attempts, or downstream dependencies: supports `--name` (no `-n`), `--gpus` / `--cpus` / `--cpu` cross-lane switching, `--cwd` verbatim inheritance/override, `-e/--env` + `--unset-env` + `--no-inherit-env`/`--inherit-local-env` with task-layer `task_env` inheritance and submit-side runtime capture resampling, `--group` / `--no-group` / `--workers` (append-only on existing Groups) / `--sharing` / `--offer-after` / `--home-machine` placement sanitization and cross-machine Group worker checks, `--live-progress` / `--no-live-progress`, `--depends-on` (source dependencies not copied by default), `-- <NEW_COMMAND...>` with leading `KEY=VALUE` extraction and `env` wrapper smuggling guards, `--dry-run`, `--idempotency-key`, `--no-activate`, `-q/--quiet`, `--format`/`--json`, 3-way fail-closed `SubmissionOperation` handling, strict `env` value redaction, and atomic `@last` updates.
  - Add 7 L0 UX enhancements: `[N1]` `Cloned <src> -> <new>` human receipt and `--dry-run` `cloned from:` + compact redacted `overrides:` summary; `[N2]` `cli/completion.py` `porcelain_clone` target (`@last` + Task IDs, excluding batch handles) and `--home-machine` tab completion; `[N3]` non-blocking `Note: Group '<g>' is paused...` in `clone` human output; `[N4]` bounded `stderr` note when source dependencies are not copied; `[C1]` `clone` `Next:` hints in `show`/`why` and gated `retry` remediation for `retry_not_eligible`/`unsupported_evidence` cancelled Tasks; `[C2]` `Next: qexp clone <id>` on multi-target `retry` skipping cancelled Tasks; `[C3a]` zero-I/O redacted `Env keys` display in `qexp show`.

- qexp (1.4.3 compatibility purge of `QQTOOLS-COMPAT-0030`, `QQTOOLS-COMPAT-0031`, and `QQTOOLS-COMPAT-0032`):
  - Remove `QQTOOLS-COMPAT-0030` (`qexp.project-io-worker` outgoing one-shot `--request-id` / `--idle-guard-fd` / reconcile-flag CLI path and unslotted worker capacity bridge); `project_io_worker` now requires `--pool-fd` and `--slot-fd`.
  - Remove `QQTOOLS-COMPAT-0031` (`qexp.live-progress` v1/v2 read-only transition channels, `ProgressProjector` / `prepare_progress_channel` / `prepare_progress_v2_channel` / `inspect_progress` / `inspect_progress_v2`, and v1/v2 coordinator/observer polling); v3 Push and Option D Pull-First progress remain active.
  - Remove `QQTOOLS-COMPAT-0032` (`qexp.unified-machine-name` 1.4.0 transition fences, `legacy_naming.py`, version-1 inventory decoding, `project-registration-replacement.json` checks, and the retired `project register --machine` hint).

- qexp (compatibility level L1; clean cut with zero compatibility shims):
  - Remove `libtmux` dependency, system `tmux` prerequisite, and all tmux observer support (`qexp attach`, `qexp run --tmux`/`--no-tmux`, manifest `defaults.tmux`/`tasks[].tmux`, `qexp project config {show,set,reset} tmux`, `qexp show --observer-attempt-id`, and `show` `observation.tmux_override` / `admin attempts` `tmux_reference` / `run --dry-run` `tmux_override` output fields). Use `qexp logs -f` and `qexp show -w` for continuous observation; `TMUX`/`TMUX_PANE` remain excluded from auto-captured task environments.
  - Legacy 1.4.x `.qexp/tmux-policy.json`, `AttemptRecord.process["tmux_reference"]`, and `operations/submissions/<op>.json["task_observation"]` remain read-tolerant (L1-safe). Documented CLI boundary: `--idempotency-key` request digests do not span 1.4.x -> 1.5.0 CLI upgrades.

- qexp / qpipeline (compatibility level L0):
  - Implement Pull-First Log Tail + Push SDK Coalescing (Option D): gate `qexp_progress_factory` on `QEXP_PROGRESS_DETAIL=1` so non-opted `qpipeline` runs incur zero Push writes; add an unlocked `time.monotonic()` coalescing fast-path in `qqtools.qexp.progress.update()` / `_offer_managed_progress()` (immediate first-tick flush, bypassing on `stage` transitions, `current == total`, `flush()`, and close); add bounded (`<= 64 KiB`, `O_NOFOLLOW`, per-row/batch timeout) on-demand log-tail parsing in `progress_pull.py` (ordered `qpipeline` rank-0 non-TTY lines then `tqdm` bars) wired into `task_list_observation.py` under strict `Accepted Push > On-Demand Pull > No report yet` precedence for active `running` Tasks only; surface `Progress source: sdk|log` and pulled ETA in `qexp show --details` / `qexp show -w --details`.
- qexp (compatibility level L1 for per-Task environment; L0 for Stage 2A / Stage 2C):
  - Surface `claim_machine`, `home_machine`, and `group` columns in `qexp ps` with `--group` filtering on `ps`, `cancel`, and `retry`; reserve per-phase minimums inside `read_dashboard_summary` (`total_limit=50`) so `running` cannot starve `queued`, `blocked`, or `failed`; add `@blocked` phase handle (supported on `cancel` and `wait`, rejected on ordinary `retry`); add agent-side NVML external GPU VRAM probing outside `gpu-reservations.lock` (excluding qexp reservations and Idle Job) with `external_vram_threshold_mib` (default `1024`) and `external_vram_policy` (`prefer-clean` / `skip-busy` / `ignore`) published to `machine list`, `gpus --details`, `ps`, and `why`; try exact unique Task name before failing on ambiguous/incomplete read-only prefix scans; check `stdin` + `stderr` TTY in `interaction.py`; validate initialized `.qexp` projects and registered project names/IDs on `qexp use`; recognize `-c`/`--config` in auto task naming and derive omitted manifest Task names after computing `raw_request_digest`.
  - Add per-Task environment support (`-e`/`--env`, attached `-eKEY=VAL`, leading `KEY=VAL`, `--no-inherit-env`, `--inherit-local-env`, Manifest `defaults.env` and `tasks[i].env` with `null` unsetting defaults) via immutable top-level `operation["task_env"]` and `resolve_task_env()` 15-key allowlist (`runtime/task_env.py`), protected by `<project>/.qexp/project/writer-capabilities.json` (`task_env_v1` enabled on fresh Projects and via `qexp admin upgrade advance --project PATH --enable-task-env-writers`), fail-closed runner launch (exit `78` / `127`), `PYTHONPATH` user override, reserved-key checks, redacted `env_keys` previews, secret-like key warnings, and injected `QEXP_TASK_ID` / `QEXP_GROUP_NAME` / `QEXP_ATTEMPT_NUMBER`.
  - Make bare `--sharing spillover` (CLI and manifest without `offer.after_seconds` / `--offer-after`) share new submissions immediately at submit time (`queue_scope="shared"`) with a concise `stderr` notice while preserving historical `--idempotency-key` digests and existing `queued_home` tasks; add `--workers <m1,m2|@all>` to `qexp run` (enforcing private ungrouped Tasks and rejecting mismatched existing Group Worker Sets).
  - Change interactive bootstrap project creation prompt default to `[y/N]` with enclosing `.git` root detection; add opt-in `--init` to `qexp up` (preserving preview-before-confirm) and skip redundant confirmation when the Project is registered and its agent is healthy; feature `qexp up` in `README.md`; emit a concise `stderr` hint when a relative command script is missing in `cwd` but exists under `project_root`.
  - Extract the last bounded `Traceback (most recent call last):` block in `qexp why` before falling back to trailing lines and add `-n`/`--tail`; upgrade Feishu notifications with derived `group_name`, `_format_duration` execution durations, `--on {all,failed,group}`, and opt-in `--include-failure-tail` sanitized failure snippets; coerce NumPy numeric scalars and CPU-only 0-d PyTorch tensors in `qqtools.qexp.progress` (warning once on non-CPU/CUDA tensors without syncing, skipped when `QEXP_PROGRESS_DETAIL=0`), format human float metrics with `.4g` (preserving raw JSON floats), compute observer-side ETA from the first observed progress sample in `qexp show --watch`, and provide a lightweight `qqtools.qexp.progress.tqdm` wrapper.
  - Accept POSIX `shlex.split()` string `command:` values in YAML submission manifests, add `--only <key_glob>` and `--deps {fail,include,ignore}` (default `fail`) manifest filtering to `qexp run -f` (computing distinct `--idempotency-key` digests per subset), and add zero-dependency shell tab completion (`qexp completion <bash|zsh|fish>` and hidden `qexp __complete` leaf).
  - Implement `--on group` Feishu Group settlement summaries: suppress per-task terminal cards and emit one idempotent Group summary card (counts, human duration, and bounded failed task highlights) once a Group cohort has no pending submission commit and all members are terminal, deduplicated across machines by `(project_id, group_name, creation_operation_id, settlement_seq)` outside all authority and policy locks.
  - Exit `qexp logs -f` and `qexp show -w` with status `0` and a concise terminal summary on `stderr` by default on terminal state (keeping open on active retry transition), and add `--follow-retries` on both commands.
  - Restore pre-agent `PYTHONPATH` and `PYTHONFAULTHANDLER` inside the Attempt guardian before spawning user workloads; jobs in foreign virtual environments importing `qqtools.qexp.progress` must have `qqtools` installed in the job environment.
  - Fix `logs -f` and `show -w` claim-phase race (`claimed` Attempt phase under `running` Task projection, bounded retries in `show -w`), emit a one-line `stderr` notice on terminal state when following for retries, populate `started_at`/`finished_at`/`exit_code` in `qexp history`, align `agent status` Idle Job states (`backoff` and `running`), auto-resolve unique `target_resolver` matches with bounded-search notes, wire `* (default context)` in `qexp project list`, and fix retired `--machine` and timed-offer command hints.
- qexp (compatibility level L0): simplify the CLI into one canonical surface
  (`Everyday`, `Management`, and `Admin & Recovery`) by removing dual
  Porcelain/Plumbing mirrors and low-frequency top-level shortcuts. Removed
  commands exit with status 2 (syntax error). Owner-approved Protected Workflow
  updates replace `qexp init` with `qexp agent init` and `qexp submit` with
  `qexp run` (documented in `docs/spec/qexp_product_spec.md`).
  - Migration table:
    - `qexp init` -> `qexp agent init`
    - `qexp submit` -> `qexp run` (`--idempotency-key` now visible under Advanced Options)
    - `qexp status` -> `qexp project status`
    - `qexp config <show|set|reset>` -> `qexp project config <show|set|reset>`
    - `qexp top` -> `qexp ps --watch`
    - `qexp notifications <setup|show|test|set|reset>` -> `qexp notify <setup|show|test|set|reset>`, and `qexp notifications set --enabled|--disabled` -> `qexp notify enable|disable` (`--expect-machine` enforced on global scope)
    - `qexp resolve` -> removed
    - `qexp task show` -> `qexp show`
    - `qexp task cancel` -> `qexp cancel`
    - `qexp task retry` -> `qexp retry` (now supports `--supersede-attempt ATTEMPT_ID` and `-q`/`--quiet`)
    - `qexp task wait` -> `qexp wait`
    - `qexp agent config gpus <show|set|reset>` -> `qexp gpus [all|none|0,1,...]` (now supports `--expected-revision`)
    - `qexp agent config cpu <show|set>` -> `qexp cpus [N]`
    - `qexp project binding` -> `qexp admin binding`
    - `qexp admin ready inspect` -> `qexp admin ready`
    - `qexp admin operation show` -> `qexp admin operation`
    - `qexp task log-read` -> `qexp admin log`
    - `qexp task attempts TASK [N]` / `qexp task attempt show TASK N` -> `qexp admin attempts TASK [N]`
    - `qexp admin machine retire` -> `qexp admin retire`
    - `qexp admin recover` -> `qexp admin rebind`
    - `qexp admin recover-prelaunch` -> `qexp admin unstick`

## v1.4.2

- qexp: reduce shared-filesystem metadata and synchronous-write amplification on
  Lustre and parallel storage through unified durable write batching, compact
  observation snapshots paired with framed append-only event segments and local
  SQLite read caches, and watermark-pinned `BorrowAdmissionGrant` admission.
- qexp: decompose core agent, Project I/O worker/controller, supervision
  coordinator, and scheduling modules around unified execution primitives
  (`MutationFence`, `OperationSpec`, `OperationLedger`, and write-through turn
  tracking), retire unused in-process agent dispatch paths, enforce clean
  infrastructure/runtime/domain layering, wait for active writer-capture
  enrollment completion before stopping a drained machine agent, and retain
  authorized launch reservations across transient revalidation and
  reconciliation rechecks.
- Developer tooling and CI: relocate the default local tox workdir to
  `~/.local/share/qqtools/tox` (respecting `XDG_DATA_HOME` and
  `QQTOOLS_TOX_WORK_DIR`), parallelize static test-lane and compatibility
  registry checks, add container-aware adaptive `pytest-xdist` worker sizing
  for preflight and `qexp` integration gates, and document optional `/dev/shm`
  `TMPDIR` acceleration.

## v1.4.1

- qexp: every Project on a MachineRuntime now registers under its single machine
  name (`agent.name`). `qexp project register` drops `--machine` and
  `--name-source`, and its `--replace-current` and `--cancel-replacement` options
  are removed along with `qexp admin takeover`. `qexp agent name --set-to` refuses
  to rename while any Project binding uses another name. A 1.4.0 binding frozen
  under an older name is reported as `name_mismatch` and admits no new Tasks until
  you run `qexp agent name --set-to <binding name>` or re-register the Project.
  `qexp run` now echoes the Task's actual home machine. Submissions to a remote
  `--home-machine` without a write-eligible registration warn in the dry-run
  preview and in scheduling readiness. Finish pending 1.4.0 renames or takeovers
  before upgrading. See the
  [upgrade guide](docs/spec/qexp/qexp_upgrade_guide.md#one-machine-name-per-machineruntime).
- qexp: use a persistent isolated Project I/O worker pool, consolidate live
  progress onto the v3 writer format (preserving read-only v1/v2 observation for
  Attempts launched by outgoing 1.4.0 runners), preserve ready-scan progress on
  slow storage, and tighten cleanup backoff and inotify scaling.
- qexp: add `qexp project drain` and offline conversion readiness verification,
  retire orphaned terminal observation requests after local drain completes,
  harden disabled Project removal evidence checks with structured diagnostics and
  remediation guidance, and polish human-readable CLI output and porcelain
  lifecycle workflows.

## v1.4.0

- Upgrade every existing installation through the released 1.3.35 bridge before
  installing 1.4.0. Verify every registered Project has completed migration and
  has current Attempt log readiness. The historical schema, schema6, agent, and
  private-log migration commands belong to the bridge. Verify each machine's
  scheduler history index has layout version 2 before upgrading an existing
  store. See the [upgrade guide](docs/spec/qexp/qexp_upgrade_guide.md).
- `qexp run` and `qexp submit` now allocate random 12-character Task IDs. Replace
  `--task-id` with `--name` for labels. In manifests use `key` and `depends_on_keys`
  for local dependencies, and keep `depends_on_task_ids` for existing Tasks.
  Existing Projects require an offline Task ID conversion after the 1.3.35
  bridge via `qexp admin migrate PATH` (or `python -m qqtools.plugins.qexp.task_id_migration`).
  It retires old idempotency keys. See the
  [offline procedure](docs/spec/qexp/qexp_upgrade_guide.md#retired-140-offline-task-id-migration-qqtools-compat-0029).
- qexp accepts the released 1.3.35 bridge for offline conversion. Current Projects
  pin their Group directory and indexes directly. Ready index repair requires a
  current writer floor. The online upgrade coordinator stays available for new
  plugins. Isolated binding checks report idle without an upgrade worker when
  the registry and upgrade state are empty.
- `qexp ps` and `top` show active work and recent failures with exact Project-wide
  counts when the Dashboard index is ready. Idle Projects show their latest terminal Tasks.
- Improved qexp CLI startup latency, human-readable output formatting, and `history`
  viewing and pagination. Detailed status and upgrade diagnostics remain available
  with `--details`.
- Use `run --depends-on`, `cancel @queued`, `retry @failed`, and unsuffixed durations.
  For cleanup, `--older-than 30d` means thirty days and `--older-than 30` means thirty seconds.
  Plumbing Task commands accept unique ID prefixes and `@last`. Machine-wide commands
  reject ignored Project selectors. Use `qexp attach TASK_ID` for the read-only tmux viewer.
  Replace `task share`, `task unshare`, and `task offer` with `task availability set TASK_ID`
  and `--sharing spillover`, `--sharing private`, or `--offer-now` respectively.
  Replace ordinary `--machine NAME` identity assertions with `--expect-machine NAME`.
  Move notification settings to `qexp notifications show`, `set`, and `reset`, adding
  `--scope project` for Project policies. See the
  [CLI migration table](docs/spec/qexp/qexp_upgrade_guide.md#updating-cli-scripts-for-14x-and-150).
- Ignore retired timeout evidence during recovery and startup without replaying signals
  or validating historical retirement proofs. Upgrade status now reports missing
  current Project capabilities and activation evidence. Task and ready-marker
  writes use explicit CPU/GPU lanes.
- Bounded scheduler dependency scans and deferred settled terminal rechecks.
  Recover interrupted qexp registrations after machine retirement and clarify
  machine retirement CLI help. Bound daemon startup waits while recovery
  enrollment advances for disabled Projects, allow absent ready-index repair
  without blocking on online upgrade checks, and surface divergent enablement
  mirrors in `qexp project list`.

## v1.3.35

- Use `qexp run`, `ps`, `top`, `logs`, `why`, and `wait` for everyday Task
  operations. Use `@last` to refer to the most recently submitted Task in the
  current Project on this machine. Log reads can continue from a byte offset,
  and wait reports when its Task selection exceeds the scan budget.
- qexp reuses reservation snapshots and preserves Group maintenance progress
  across scheduler rounds. Restart each machine's agent after upgrading to
  compact its local diagnostic history, and use the upgraded CLI to read it.
- qexp supports recovery of retired Project bindings and migration of historical
  Projects and Attempt logs. See the [upgrade guide](docs/spec/qexp/qexp_upgrade_guide.md)
  for source-version requirements, participant attestations, and the evidence
  needed to recover machine-local logs.
- New qexp Projects start with verified empty Attempt log history. Retrying an
  interrupted legacy agent migration now enables the recovered binding once
  reservation import completes and preserves explicitly disabled inventory entries.
- qexp now records the required Attempt log writer protocol when a machine
  first registers with an upgraded Project, avoiding an extra lease publication
  on the first guarded operation.
- qexp records scheduling incidents before publishing Project readiness and
  preserves the original incident time if publication is interrupted.
- Release validation exercises qexp idle-job launch after a renewed idle
  interval and recovery of an interrupted prelaunch reservation.
- Legacy qexp migration waits for a competing registration to expire before
  adopting the Project. Fresh Project I/O workers defer loading Group commands
  until takeover needs them.
- qneighbor adds the `neighbor_matrix` API and optimizes its CUDA neighbor
  searches. The performance suite covers the Warp and Triton backends.

## v1.3.34

- Fixed qexp recovery after an Attempt exits. When supervision restarts, it
  resumes the pending terminal update for the original Attempt even if it finds
  another Attempt from the same Project first. Other Projects can finish while
  qexp waits for matching local exit evidence.

## v1.3.33

- Renamed `qqtools.plugins.qexp.tail_log` to `write_log_to_stream`. Use
  `from qqtools.plugins.qexp import write_log_to_stream` for full or tail output.
- Removed the four CUDA search aliases with `_warp` or `_triton` suffixes.
  Import `neighbor_list_obc` or `neighbor_list_pbc` from
  `qqtools.plugins.qneighbor.cuda.warp` or `qqtools.plugins.qneighbor.cuda.triton`.
- Breaking change in qneighbor: removed the `build_neighbor_list_batch` and
  `build_neighbor_list_batch_full_pbc` entry points, including their Warp variants.
  Use `neighbor_list_pbc(positions, cutoff, batch, max_neighbors, cell=cell, pbc=pbc)`.
  Omit `pbc` for full periodicity. To select Warp explicitly, import the function
  from `qqtools.plugins.qneighbor.cuda.warp`.
- qexp log output now copies a finite snapshot in bounded chunks and preserves
  application bytes on binary streams. Project I/O keeps the worker launch
  command available to running agents during a package upgrade.
- JSON saves and Google Drive downloads now publish completed files atomically.
  A failed write, HTTP response, or checksum check preserves an existing file.
- The log reader now parses scientific notation and Fortran D exponents,
  retains matched lines for rules without callbacks, and handles trailing
  optional rules. Balanced sampling consumes shuffled bins in constant time
  per pop while preserving seeded order.

## v1.3.32

- feat: add CPU, Warp and Triton neighbor searches for open and periodic
  boundaries. `neighbor_list` returns edge indices and integer cell offsets on
  the positions device. Use `neighbor_list_obc` or its alias `radius_graph`
  when only edges are needed. The default cap is 32 neighbors per target.
  All three entry points share `positions, cutoff, batch=None, max_neighbors=32`,
  with `cell` and `pbc` passed by keyword. The `qneighbor` extra accepts any
  `warp-lang` version.
- feat: add `qexp project takeover` to preview and apply recovery after machine
  loss, inspect affected Group Tasks and track the operation through completion.
- feat: improve qexp command results and guide machine setup and sampled
  readiness checks to the intended Project.
- fix: recover stalled pre-launch claims and scheduler diagnostics after agent
  turnover. Verify current binding and agent evidence during recovery and
  isolate registration renewal preparation failures.
- fix: refresh dormant Project activation observations when the Idle Job guard
  detects a changed checkpoint, so queued CPU and GPU training can preempt the
  Idle Job. Keep observations bounded and preserve training admission checks.
- fix: let termination recovery finish interrupted reservation releases while
  retaining replay support for expired pre-launch claims. Show active Project
  I/O separately from blocking conditions in human-readable agent status.
- fix: preserve startup recovery evidence across scheduler rotations, complete
  interrupted releases for missing Tasks and claims, and refresh dormant
  Project snapshots until post-recovery coverage is verified.
- fix: finish local cleanup for confirmed historical terminations. Preserve
  Group cancellation backoff while membership coverage is unchanged.
- fix: preserve subsecond heartbeat evidence for pre-launch recovery and
  pace repeated checks of confirmed signal exits so shared offers can proceed.
- breaking: rename the balanced sampler and batch grouping strategy
  `lpt-medium` to `lpt_medium`. The existing short alias `lpt` still selects
  the medium tier.

## v1.3.31

- feat: show recorded Project upgrade repairs in qexp status and explain the
  observed checks that keep a machine Idle Job waiting, with bounded diagnostics
  and agent-instance freshness.
- fix: recheck training demand before starting a prepared qexp Idle Job and
  prevent execution after writer cutover. Bound the work spent checking demand
  and explaining rejected launches. Preserve scheduler acknowledgements while
  probing for idle capacity across registered Projects.
- fix: keep qexp maintenance eligible during slow queue selection and report
  progress accurately.
- fix: resume qexp dependency projection migration within high-degree Tasks during
  backfill and both audits, preserving the per-slice metadata budget.
- perf: amortize qexp daemon upgrade worker startup across bounded windows of
  runnable slices, preserving per-slice locks, pause checks and Project fairness.

## v1.3.30

- breaking: remove the deprecated `v1`, `v2`, and `v3` strategies and the
  `sample_order` argument from both balanced samplers. Use an LPT tier for
  sampling. Dataset ordering continues to support all three V strategies.
- compat: require the activated qexp protocols before writing new dependency
  edges or preparing Submission-owned Groups and Worker Set additions. Preserve
  in-flight recovery and historical readers through the final 1.3.x migration.
- fix: honor the installed Group-service fence when activation metadata is lost
  and discard historical discovery candidates after locator activation.
- breaking: qexp Groups accept later submissions. Remove uses of `group seal`,
  `group reopen`, and `admission_state`. The default Group listing shows the
  working set. For a full inventory, use `group list --all` and follow every cursor.
- upgrade: coordinate the 1.3.30 switch across qexp clients, agents, and workers.
  Pause Group mutations during the switch and keep launched training and its runner
  alive. Finish Project conversion on 1.3.30 before installing 1.4.0.
  See the [qexp upgrade guide](docs/spec/qexp/qexp_upgrade_guide.md).
- fix: preserve pagination context in qexp Group commands and improve their
  safeguards and error reporting.
- feat: simplify human-readable qexp status output and show guidance based on the
  observed evidence and runtime.
- fix: preserve the recovery journal when a qexp Group control record has a malformed payload.
- refactor: separate qexp runtime responsibilities while preserving recovery behavior.

## v1.3.29

- fix: resume qpipeline training from a completed epoch boundary without repeating the epoch.
- fix: reduce qpipeline distributed metrics on the configured runner device.
- fix: keep qexp progress publication and maintenance eligible while a deadline scan yields
  to supervision. Reduce repeated executor reads and decoding during scheduling.
- fix: allow a running qexp task to finish under its old machine name when registration
  replacement fences a pending running-state publication.
- fix: keep qexp launch authorizations consumable across transient binding validation gaps.
  Drain outstanding Idle Job probes during training and pace repeat checks of settled Attempts.
- compat: require qexp registration writes to use protocol v3 and retain conversion of
  v1/v2 registrations. Historical Attempt renewal replay and timeout-decision retirement
  remain available through 1.3.30.

## v1.3.28

- breaking: upgrading the qexp registration protocol from 1.3.27 requires one coordinated
  fleet downtime: stop training and all old qexp processes on every participating machine,
  prohibit old-process restart, and upgrade all packages before starting any new agent.
  Agents then convert registered Projects automatically; see the
  [upgrade guide](docs/spec/qexp/qexp_upgrade_guide.md#historical-migration-support-matrix).
- feat: support resumable replacement of a Project registration's machine name while preserving
  Project identity, historical attribution, and explicit drain/cancellation recovery.
- feat: allow machine-level qexp daemon startup before Project registration, and add opt-in
  Idle Job commands with GPU selection, training preemption, independent status, and bounded logs.
- feat: add optional Gaussian harmonic-frequency parsing through the `freq` rule, including
  ordinary and high-precision mode blocks, negative frequencies, and consistency validation.
- fix: reserve early qexp startup admission before snapshot preference so competing Project
  snapshot work cannot consume the grant intended for startup progress.
- fix: preserve qexp root validation across an atomic Group namespace activation, while
  retaining canonical-directory identity checks and rejecting missing Group storage.
- fix: keep bounded foreign-home deadline scans eligible after local ready routes become
  quiescent, allowing a live Group helper to offer and execute a stopped home's elapsed Tasks.
- fix: exclude current holder-bound processes from historical orphan recovery, preventing
  repeated recovery probes from blocking restart readiness and pending launch handoffs.
- fix: serialize periodic foreign-home deadline scans and yield their binding slot to due
  authority, finite scheduler launch chains, and authorized runner handoffs, preserving
  startup, idle closure, and terminal publication progress under parallel load.
- fix: keep foreign-home deadline scans from occupying a binding's admission slot while
  finite non-critical scheduler work is still pending, preserving startup and idle convergence.
- fix: prioritize finite quiescence checks ahead of recurring foreign-home deadline scans.
- fix: cap machine snapshot publication at one heartbeat per second so fast polling cannot
  keep on-demand qexp agents alive after finite Group and recovery work has converged.
- compat: remove post-launch lease renewal/expiry writers and deadline-only termination decision
  creation for the 1.3.28 lifecycle boundary; retain exact historical ownership adoption,
  already-committed renewal recovery, and timeout-decision retirement through the transition window.
  Claim lease renewal and expiry before launch remain enforced.

## v1.3.27

- feat: give launched qexp Attempts durable holder-bound ownership, preserving exact running
  processes across agent restarts and expired historical leases; suppress historical deadline-only
  termination decisions without replaying signals or discarding evidence.
- fix: unblock qexp startup after exact runner-termination evidence has converged.
- compat: align the first durable-ownership and timeout-retirement release with 1.3.27,
  extending legacy removal to 1.3.28 and temporary-transition purge to 1.3.29. Preserve direct
  rolling upgrades from 1.3.23, 1.3.25, and 1.3.26 without interrupting training; see the
  [upgrade guide](docs/spec/qexp/qexp_upgrade_guide.md#historical-migration-support-matrix).
- feat: let qexp Group helpers offer eligible elapsed Tasks across machine homes through bounded,
  resumable deadline scans without making historical sweeps part of steady-state scheduling.
- fix: reconcile qexp agent termination with durable runner exits, preserving exact terminal
  evidence and recovering supervision without relaunching completed work.
- fix: expose durable diagnostics when a cancelled qexp retry cannot be reconstructed safely,
  including actionable CLI status instead of silently discarding historical evidence.
- feat: add explicit qexp machine-identity assertions to applicable CLI commands and align the
  consolidated help tree and examples with their actual identity requirements.
- feat: add qexp heartbeat, control-plane, Project I/O, and scheduler health diagnostics with
  bounded watchdog evidence and human-readable agent status output.
- fix: report qexp Project I/O health from actual worker activity and completion state, avoiding
  stale healthy or busy status after executor transitions.
- feat: support Project-wide qexp Task dependencies across grouped and ungrouped Tasks, backed by
  a rebuildable reverse projection and machine-rolling activation protocol.
- fix: reconcile interrupted qexp Project I/O prevalidation requests so recovered work preserves
  authoritative request identity and publication ordering.
- fix: recover a committed qexp Submission's owned dependency projection during same-key replay,
  restoring active coverage after a process exits between durable commit and projection activation.
- ci: isolate scheduler-observation fairness timing from asynchronous binding prevalidation so the
  65-Project release regression retains its 15-second observation budget under parallel CI load.
- ci: establish live machine-agent binding validation before timing continuous viewer behavior,
  preserving the existing 15-second training-start assertion under parallel CI load.

## v1.3.26

- fix: make qexp restart readiness use explicit termination-convergence evidence,
  preserve valid integer exit results including signals, and surface bounded repair
  diagnostics instead of leaving affected Projects indefinitely recovering.
- feat: improve finite qexp status and configuration output readability, including
  selectable and paginated Group status listings.
- breaking: purge the completed 1.3.22 machine-inventory, global-agent-residency,
  enrollment-CLI, and notification-policy compatibility transitions.
- ci: align the qexp lifecycle release gate with the machine-global residency
  cases used after the compatibility purge, and initialize release integration
  fixtures through the canonical machine setup and Project enrollment paths,
  including paginated CLI artifact output.

## v1.3.25

- compat: defer the final purge of the 1.3.22 machine-enrollment and notification
  transitions to 1.3.26 so the urgent 1.3.25 repair keeps existing recovery paths.
- fix: stream valid qexp bulk Submission sources larger than the 64 KiB
  direct-read boundary during Group-service activation, with revision-bound
  restart checkpoints and automatic recovery from the released size failure.

## v1.3.24

- compat: defer the final purge of the 1.3.22 machine-enrollment and notification
  transitions to 1.3.25 so the urgent 1.3.24 repair keeps existing recovery paths.
- fix: refresh each enabled qexp Project registration's `client_version` under
  the existing generation and write fences when a replacement agent starts,
  allowing machine-rolling upgrades to converge without re-registering Projects.
- fix: let qexp Group-service activation read valid Submission sources through
  their 64 KiB direct-source boundary and automatically retry the exact 1.3.23
  16 KiB false-positive failure without editing Project truth or upgrade journals.
- fix: report machine-level qexp upgrade status as blocked when a registered
  Project requires repair instead of presenting the aggregate as ordinary waiting.

## v1.3.23

- perf: reduce repeated qexp executor archive scans within each scheduling turn while
  retaining fresh worker ownership, epoch, and capacity checks before admission.
- fix: retain exact qexp authority replay across an agent restart between retry reset and
  worker launch, completing partial terminal publication without authorizing stale writes.
- perf: prioritize finite qexp ready-index build slices after Project activation so scheduler
  discovery converges before resumable periodic background services.
- fix: preserve qexp retry deadlines during transient executor lock contention, preventing
  duplicate recovery workers before their backoff expires.
- fix: reclaim completed qexp scheduler observations after capacity or Project activation changes,
  preserving supervision, background progress, and other-lane candidates without advancing
  unconsumed ready cursors.
- ci: isolate release qexp tests across runners and require complete, exact-commit coverage
  reconciliation within the parallel wall-time budget; keep per-operation profiling opt-in
  for functional startup checks.

- fix: keep eligible qexp Tasks discoverable after concurrent ready-index or Task changes,
  and replay the same launch authorization when a Project binding needs revalidation, including
  after dynamic Project registration changes.
- fix: retain qexp agent identity before reporting active status so an immediate crash remains
  diagnosable after restart.
- perf: avoid unrelated service imports in fresh qexp Project I/O workers.
- fix: recover qexp Project I/O after interrupted atomic writes without treating uncommitted
  temporary files as authoritative records or consuming executor capacity.
- feat: isolate blocking qexp Project I/O in a bounded worker pool and retain exact recovery
  evidence across agent restarts; running training continues during machine-by-machine upgrades.
- feat: keep active qexp bindings in a working set with recoverable wake and dormant reconciliation,
  reducing repeated historical scans while preserving scheduling and recovery obligations.
- feat: make qexp maintenance and index repair resumable with bounded work slices and durable
  progress; incomplete `admin repair` results require continuation rather than claiming completion.
- feat: add qexp scheduler diagnostics and configurable agent log rotation for runtime diagnosis.
- fix: make implicit Project selection visible and allow explicit adoption during Project registration.
- upgrade: release the new maintenance protocols in 1.3.23 with 1.3.22 as the released source.
  Upgrade the package and restart each machine agent; see the
  [upgrade and recovery guide](docs/spec/qexp/qexp_upgrade_guide.md#historical-migration-support-matrix).

- fix: recover released qexp runner reservation identity after agent upgrade, preserve restart
  readiness and new-Task admission, and prevent continuous progress from starving upgrade discovery.

- fix: record SIGHUP as an orderly qexp agent shutdown with signal diagnostics and a private log
  entry, preserving running training processes and restoring signal handlers after cleanup.
- feat: add selectable human qexp Task list fields and progress, placement, and overall views,
  with bounded observation reads and width-aware output.
- feat: add independent overall/activity progress counters and v3 transport while retaining
  v1/v2 producers and readers; qPipeline reports committed training progress during evaluation.

## v1.3.22

- feat: make qexp dependency validation read only the candidate-reachable same-Group closure and
  replace recurring historical Group sweeps with a generation-fenced three-lane locator service,
  bounded fair maintenance, upgrade-coordinator activation, and explicit degraded repair.
- fix: preserve qexp shared-Task home eligibility and submission failure diagnostics across
  placement, availability, and transactional Group publication paths.
- fix: let idle on-demand qexp agents defer healthy Group-service activation while retaining
  damaged upgrades, recovery obligations, queued demand, and durable stop publication.
- fix: retry bounded transient qexp log-follow observations across Task claim and Attempt
  publication while preserving strict failure for persistent inconsistent state.
- fix: serialize the final on-demand qexp idle dispatch with agent activation so newly queued Tasks
  are either claimed by the current process or start a replacement after bounded multi-Project
  shutdown completes.
- ci: stop testing Python 3.11; the minimum tested version is Python 3.12.
  Package metadata continues to permit Python 3.11 installations.
- breaking: remove the ineffective `qexp agent run --format human|json` surface and define
  foreground agent execution as a debug stream without a finite startup document.
- fix: derive finite qexp human and JSON output from the same typed command result and exit policy;
  report configured agent mode and readiness, preserve raw/continuous stream boundaries, and use
  actionable accepted, waiting, blocked, no-change, and completed outcomes.
- feat: separate qexp machine initialization, shared Project creation, local enrollment, and agent
  activation; add reusable Project inventory, guarded runtime detachment, mutable global agent
  naming, daemon-default residency, and readiness-aware idempotent startup.
- breaking: replace Project-bound `init` and agent-namespaced Project management with explicit
  `project init/register/list/enable/disable/remove` workflows. Release 1.3.22 retains only bounded
  non-executing migration diagnostics for the retired spellings.
- breaking: unify qexp command and manifest submission under `qexp submit`, add read-only previews,
  explicit override and Project-resolution contracts, and transactionally publish missing Groups.
- feat: make qexp-created tmux log observers a project option disabled by default, with durable
  per-Task and batch submission overrides while preserving detached execution and live viewers.
- feat: expose qexp configuration source and application timing in the typed result envelope while
  retaining `values` and adding the explicit `effective_values` compatibility alias.

## v1.3.21

- feat: launch qexp runners directly with the agent environment and project working directory,
  using tmux only as an optional post-handoff log observer; add a configurable, bounded launch
  handoff timeout with fenced recovery and capacity retention for uncertain starts.
- fix: derive finite qexp JSON and human output from one canonical bounded result, preventing
  presentation-only history reads and keeping summaries consistent when observations are absent.
- fix: preserve runnable primary demand across dependency rechecks, keep recovery enrollment
  progressing through unrelated process entries, and retry transient binding-removal races.
- fix: validate balanced sampler costs once per window-based plan instead of once per window,
  preserving window index checks and rejecting invalid shared costs on epoch rebuilds.

## v1.3.19

- feat: separate qexp active responsibility from indexed Task history, with resumable local and
  Group discovery, bounded history pagination, fair maintenance, and crash-safe upgrade boundaries.
- feat: improve qexp and qpipeline live-progress reporting with bounded producers, terminal-state
  retention, clearer inspection output, and hardened concurrent writer cleanup.
- fix: bound qexp authority and recovery work, renew registrations independently, preserve useful
  terminal evidence, and avoid redundant advisory-state writes.
- fix: automatically reactivate expired qexp project registrations even when the local agent has
  no tasks, restoring renewal without requiring manual re-registration.
- fix: accelerate qualified qexp startup recovery and preserve foreign legacy-named reservations
  during project migration, keeping lifecycle convergence and cross-project capacity isolated.
- chore: consolidate feature and release validation into distinct exact-commit GitHub Actions gates
  and document the standard administrator release path.

## v1.3.18

- fix: roll back a rejected qexp legacy-migration registration attempt before fencing its stale
  owner, so the replacement machine runtime can safely adopt the project.
- fix: make qexp ready-marker publication explicit and recoverable with bounded marker-read
  retries, pending-slot isolation, and idempotent publication commits.
- breaking: complete the qexp group-ready-members, submission schema-lock, and ready-index
  diagnostics compatibility transitions; remove the temporary group-ready-members upgrade CLI.

## v1.3.17

- breaking: retire the qexp ready-index diagnostics, Group ready-member, and submission schema-lock
  compatibility transitions. Ordinary mutation now requires the active narrow protocol; legacy
  roots must complete the explicit Group ready-member upgrade before they can be used.
- chore: purge the completed qexp Task-dependencies compatibility transition and its legacy marker.
- refactor: split the qexp machine agent and runtime into dependency-directed `agent/` modules while preserving CLI commands and behavior.
- fix: warn qpipeline users when torchrun environment variables are detected without
  `--ddp` or `--ddp-detect`, including the recognized environment keys and DDP initialization guidance.
- feat: add explicit balanced-sampler tail padding control and automatically pad one-step DDP
  evaluation/inference tails in a temporary execution view before deduplicating metrics and outputs.
- docs: archive the completed qPipeline distributed evaluation and inference padding pitch.

## v1.3.16

- feat: add structured, bounded qexp ready-index degradation diagnostics across scheduling,
  traversal, rebuild, and doctor flows, including safe legacy-reason display and preservation of
  pre-repair evidence.
- fix: allow schema-5 roots to complete schema-6 migration and interrupted-migration recovery
  before `cpu-lane-v1` activation, while continuing to reject normal runtime access until the
  capability is active.
- breaking: retire the qexp CPU-lane compatibility transition. The `upgrade cpu-lane` CLI,
  temporary upgrader, legacy diagnostic cursor aliases, and compatibility registry item are removed;
  ordinary access now rejects roots that have not been converted to the permanent `cpu-lane-v1`
  capability.
- feat: add the qexp Group live-ready membership projection with resumable activation, bounded
  rebuild audits, exact primary-candidate updates, and the three-release schema compatibility
  transition required before narrow schema writers become active.
- fix: keep Group member-projection repair within its paging budget by advancing only one slice per
  `doctor repair` invocation and returning `building` until the operator resumes it.

## v1.3.15

- feat: add qexp Task dependencies with validated DAG submission and editing, claim-time dependency
  gates, scheduler and observer diagnostics, and cleanup protection for referenced Tasks.
- feat: coordinate schema-6 activation of `task-dependencies-v1` with the same-release
  `cpu-lane-v1` capability, including resumable, participant-bound upgrade attestation.
- fix: keep machine-agent primary-demand probing fair and bounded when dependency-blocked Tasks
  are present. Dependency rechecks no longer count as resource aggregation demand, cannot starve
  baseline scans in later projects, and rotate through every blocked candidate in a route.

## v1.3.14

- feat: automatically canonicalize qexp primary/borrow Worker encoding and per-machine GPU limits
  on agent startup or Group mutation; normal runtime paths now require the canonical representation.
- breaking: remove deprecated `qexp use` machine/runtime inputs, legacy saved-context recovery
  fallback, and the qexp Group `--max-gpus` alias.
- chore: retire the 1.3.14 compatibility boundaries for primary/borrow encoding, CLI context, and
  Group GPU-limit fields; remove the completed CLI alias registry item.
- fix: report the machine-agent startup failure cause when scheduler authority is already held.

## v1.3.13

- test: run installed-wheel E2E only for the exact tagged release artifact; retain its JUnit report
  and temporary runtime evidence for seven days when it fails.
- chore: add a project-wide compatibility registry and make the explicit target-version local
  release preflight enforce due compatibility transitions before regression and build work; keep
  the registry bounded to unfinished items while release tags audit retirement and ID continuity;
  require local implementation-pitch references for deferred compatibility work.
- feat: make `qexp use` a canonical default-project selector, keeping machine identity binding-owned
  while temporarily warning for legacy context and CLI recovery inputs.
- feat: add qexp Group primary/borrow Worker roles, optional per-machine borrow GPU limits, and
  machine-agent admission that preserves primary demand before launching new borrowed work.
- docs: archive the completed qexp Group primary/borrow resource-pool pitch.

## v1.3.12

- fix: remove qexp's shared-filesystem qualification-file gate so eligible cross-machine work can
  be claimed, authorized, and recovered without deployment-specific probe evidence. Legacy
  qualification records are ignored.

## v1.3.11

- fix: report the previous machine-agent process id in `qexp agent restart` structured output,
  including restart paths that clear active identity before the replacement starts.
- fix: skip stale deadline-index offers for tasks that are no longer queued or already have an
  active claim, preventing invalid placement attempts from creating blocked availability
  operations.

## v1.3.10

- fix: archive settled qexp active operations so blocked availability controls and unrecoverable
  Group-control failures no longer remain in the active operation directory, and worker-removal
  operations complete once their blockers clear.

## v1.3.9

- feat: replace history-sized qexp scheduling scans with a bounded ready index, capacity-first
  admission, fair multi-project dispatch, resumable activation and repair, and in-memory runtime
  diagnostics. Scheduling work is now bounded by portable record, operation, and deadline budgets.
- fix: fail closed before cross-machine claim, launch authorization, or `starting` recovery unless
  the project has valid deployment-specific shared-filesystem qualification evidence. Failed
  requalification revokes earlier evidence while preserving same-machine scheduling.
- fix: isolate machine-agent heartbeat and authority control loops from blocking dispatch work,
  preserve active-operation recovery, and avoid ordinary ready-candidate reads when local qexp GPU
  capacity is fully reserved.
- fix: ignore the offer-deadline layout control record during `qexp doctor verify`, preventing a
  healthy project from being reported as stale after deadline-index migration.
- test: separate fast qexp unit checks from release-only integration coverage, add deterministic
  `qexp-unit` and `qexp-integration` tox environments, and require the complete qexp source suite
  plus installed-wheel E2E before publishing. Cleanup E2E now waits only for the
  expected local process-evidence convergence window while continuing to fail on other blockers.

## v1.3.8

- breaking: replace qexp's per-project standalone agent runtime with one machine-global
  `qexp agent` that owns scheduling, GPU reservations, and local process supervision across all
  registered projects. `qexp init` registers new projects automatically; `qexp agent add-project`
  is reserved for operational recovery, while agent start never registers the current project
  implicitly.
- feat: add qexp machine-agent project lifecycle commands for listing, disabling, and safely
  removing registered projects. Disabled projects drain existing local supervision before removal,
  while enabled projects share deterministic fair scheduling.
- feat: add the explicit, recoverable `qexp agent migrate-project` handoff for projects created by
  older qqtools releases. Migration verifies and stops only the matching legacy agent, preserves
  running training processes and reservations, drains late runner evidence, and resumes safely
  after interruption.
- fix: serialize machine-agent start, stop, restart, and automatic activation through one lifecycle
  lock, preventing concurrent commands from spawning competing agent processes or failing after
  another invocation wins startup.
- fix: make machine-agent restart wait for the previous process identity to exit before starting
  its replacement, preventing an early identity cleanup from racing scheduler-authority release.
- fix: prevent a project from creating new claims in a machine-agent cycle when legacy-evidence
  draining, durable maintenance, or authority supervision failed earlier in that cycle.
- fix: preserve per-project authority supervision and agent lifecycle timestamps across dispatch
  cycles so lease-renewal throttling, failure state, uptime, and continuous idle duration remain
  accurate.
- fix: reject legacy project metadata before `qexp init` can overwrite it, preserving the explicit
  `qexp agent migrate-project` migration handoff.

## v1.3.7

- fix: accept comma-separated machine names in `qexp task share --with` alongside repeated flags
- fix: keep a qexp task that exits successfully as `succeeded` when a cancellation request
  races with completion but no termination signal was sent; the cancellation acknowledgement
  now records that the process had already exited.
- feat: add `qexp clean --group <group>` for retention- and limit-bounded cleanup of terminal
  qexp metadata in one group, while preserving experiment work directories.
- breaking: make finite structured qexp command results human-readable by default; machine
  consumers must now request `--format=json`, and the legacy `--format=text` value is rejected.
- fix: recover a qexp launch authorization interrupted between Task and Attempt writes with the
  original Attempt and fencing token; launch generations and local intent evidence prevent stale
  or cancelled starts from spawning training processes.
- docs: archive the completed qexp command-output-format pitch.

## v1.3.6

- breaking: replace qpipeline's public mutable runner-events API with frozen typed extension
  contracts: task lifecycle reactions, committed observers, and single-owner runner hook slots.
  The legacy `runner.events` package, mutable `LoopSignal`, generic command dispatch, and
  listener registration on `RunningAgent` are removed.
- breaking: move checkpoint restore, persistence scheduling, completion saving, and regular
  retention policy into `CheckpointPlugin`. `train_runner` now resolves qConfig once and passes
  narrow runtime and checkpoint-policy values to their actual consumers.
- fix: strictly validate qpipeline boolean configuration at the runner boundary, including
  `runner.ddp_eval_dedup`; evaluation summaries again show the current `Best` value on a new
  best result; remove obsolete progress/event migration state.
- feat: add `qexp submit --no-activate` to persist a Task without requesting local agent
  activation from that invocation
- feat: add `runner.completion.eval` and `runner.completion.save` so successful qpipeline
  terminal boundaries can run a final normal evaluation and/or persist one complete regular
  checkpoint when periodic intervals did not select that work.
- breaking: replace qpipeline's public `on_checkpoint_request` listener with the internally
  registered, single-handler `SAVE_CHECKPOINT` command. The post-commit
  `ON_CHECKPOINT_SAVED` notification is also internal; task and external listeners can no longer
  register checkpoint writers or observers through the lifecycle listener API.
- breaking: require the `SAVE_CHECKPOINT` `CheckpointCommandHandler` to receive a
  `CheckpointManager`; a missing manager now fails at construction instead of silently discarding
  checkpoint requests.
- fix: finalize every completed qpipeline training boundary in one ordered path, committing a
  completed epoch before resolving simultaneous run-limit and early-stop outcomes.
- fix: commit the best-checkpoint path to every qpipeline rank immediately after persistence and
  before post-commit notifications. A notification failure therefore no longer leaves ranks with
  divergent `best_ckp_file` state, while the checkpoint's saved state points to the new best file.
- fix: synchronize qpipeline checkpoint persistence failures and post-commit notification errors
  through their separate distributed protocol stages, without using `LoopSignal` as a checkpoint
  result side channel.

## v1.3.5

- breaking: replace `qLmdbDataset` `enable_balance`, `enable_rewrite`, and
  `rewrite_io_strategy` with `balance_mode={"none", "runtime", "rewrite"}`. In rewrite mode,
  an optional `rewrite_staging_dir` selects sequential staged materialization; without it,
  direct materialization remains the default.
- feat: add sequential staged LMDB rewrite with cursor metadata/payload scans, scoped reuse of
  cursor-read blobs through `get_sample_cost(idx)`, bounded staging transactions, continuity
  validation, and atomic final LMDB publication. Staged scans reject non-canonical numeric sample
  keys such as `b"01"`.
- feat: render qexp Feishu terminal notifications as status-coloured interactive cards with
  Markdown task metadata.

## v1.3.4

- breaking: replace `task.eval.ddp_dedup` with `runner.ddp_eval_dedup` and flatten graph output
  declarations to `task.node_aligned_output_keys`.
- fix: validate DDP evaluation loader topology and per-rank batch counts before batch-level
  collectives, and apply sampler-padding dedup to training-period validation/test evaluation.

## v1.3.3

- fix: collect qpipeline DDP eval/infer dedup audit IDs in the main-process loader iterator so
  natural-completion assertions work with multi-worker DataLoaders
- feat: expose `qLmdbDatasetBase.get_raw_blob(idx)` for reading stored LMDB values without
  training-sample parsing or field conversion
- breaking: change the qLmdbDataset balance hook to `get_sample_cost(idx)`; implementations that
  previously accepted a parsed sample must load it explicitly with `self.get(idx)`

## v1.3.2

- fix: advance custom DataLoader samplers and batch samplers at every qpipeline training epoch,
  including single-process runs, while avoiding duplicate calls for a shared sampler object
- feat: add qexp terminal lifecycle notifications with a built-in Feishu webhook provider,
  unified terminal-transition events, at-most-one send-attempt claims, and failure-isolated
  dispatch from the process that commits terminal state
- feat: add machine-scoped notification configuration through `qexp config notifications`, with
  environment-backed credentials by default and an explicitly acknowledged shared-root webhook
  storage option for operators who choose it
- test: add qexp regression coverage for lifecycle dispatch, notification configuration, Feishu
  response handling, and terminal scheduling paths

## v1.3.1

- Implemented the qexp batch manifest nested `placement` contract for defaults and per-Task
  overrides, with strict allow-list validation, frozen `current` home resolution, planned Worker
  Set checks, and deprecation warnings for legacy flat Task sharing fields.
- qexp schema 6 now evaluates clock-capability evidence and permits holder-bound local-safe
  execution when cross-machine lease expiry cannot be proven.
- Added `qexp task share` and `qexp task keep-local`; delayed sharing is conservatively gated by
  creator and evaluator clock bounds.
- Added durable queued-availability operations, deterministic availability audit events, advisory
  offer-deadline indexes, and text/JSON result envelopes for `task share`, `task keep-local`, and
  `task offer`.

## v1.3.0

- fix: mark qexp agent-owned local process manifests exited after terminal publication so
  cleanup does not retain finished Attempts as running processes
- test: make the qexp installed-wheel release E2E provide a deterministic bounded-clock
  observation instead of depending on the GitHub runner's chrony service
- breaking: make qexp schema-6 runner a passive process registration/exit-observation wrapper;
  agent exclusively owns lease authority, Recovery, termination, terminal publication, and GPU release
- fix: retain training and reservations through transient or prolonged shared-filesystem loss using
  the schema-6 `suspect` and `isolated` lease states; only explicit authority changes terminate
- fix: require PGID/start-time identity absence before confirming durable qexp termination decisions
- breaking: upgrade qexp shared roots to schema 6; migrate drained schema-5 roots with
  `qexp migrate --to-schema 6` before starting any schema-6 agent
- fix: classify qexp lease renewal failures and retry transient shared-state errors within the
  authoritative lease instead of immediately terminating a healthy training process
- feat: add durable qexp termination decisions, local diagnostic event spooling, recovery
  fencing, and structured lease-policy management through `qexp lease-policy`
- feat: add qexp lease/recovery fault-injection coverage for retryable renewal failures,
  chrony clock bounds, schema migration, and irreversible local termination commitments
- docs: archive the completed qexp lease-renewal and Recovery-race hardening pitch
- feat: support named multi-loader validation and test evaluation through `val_loader` and
  `test_loader` mappings, with task-owned stage-level canonical metrics and runtime-safe loader
  replacement between evaluation boundaries
- breaking: qpipeline evaluation event contexts now expose structured `EvaluationResult`; migrate
  listener reads to model, stage, loader, and score fields
- docs: add the v1.2.34 qpipeline multi-evaluation-loader upgrade guide
- breaking: replace the temporary dynamic CSV sheet logger with structured `metrics.jsonl` events
- breaking: qpipeline `qTask.post_metrics_to_value` now validates its signature during runner
  setup; use the required parameter name `result` (not `metrics` or another alias), and declare
  optional execution context explicitly as `stage`. Positional-only parameters, `*args`, and
  `**kwargs` are no longer accepted for this hook.
- feat: bind qpipeline task metric hooks once during initialization, allowing stage-aware
  `post_metrics_to_value(result, *, stage)` implementations while preserving the legacy
  `post_metrics_to_value(result)` form; standalone evaluation now accepts explicit `stage`.
- breaking: replace qpipeline flat evaluation metric dictionaries with structured `EvaluationResult`
  objects and use the stable score targets `val_metric`, `test_metric`, `train_metric`,
  `ema_val_metric`, or `ema_test_metric`

## v1.2.33

- perf: lazily resolve root `qqtools` and `qpipeline` exports to avoid importing `torch` during
  package import; add IDE stubs and release-preflight validation for export/stub drift
- breaking: make `qexp agent start` always launch in the background, remove `--background`, and
  add explicit `agent run` and `agent restart` lifecycle commands
- feat: automatically activate a stopped local qexp agent for eligible submitted work in both
  `on_demand` and `daemon` modes; lifecycle commands now return structured JSON status
- fix: keep on-demand qexp agents alive while a local GPU reservation remains active, preventing
  the idle timeout from ending task coordination during long-running attempts
- fix: store qexp-captured Attempt stdout/stderr logs under the shared root so `qexp logs` works
  across machines; cleanup now removes shared logs only after required machines acknowledge
  local resource cleanup
- feat: publish shared qexp agent/GPU/summary snapshots for cross-machine observation and retain
  immutable fenced-claim archives after Task cleanup
- fix: resolve explicit qpipeline runner eval/save epoch suffixes before policy validation

## v1.2.32

- breaking: reject the legacy qexp `persistent` agent mode; configure machines with `daemon` or `on_demand`
- fix: require qexp's optional `libtmux` dependency at version 0.62.0 or later for pytest 9-compatible release E2E collection
- fix: make NumPy array annotations compatible with Python 3.13 and NumPy 2.5 or later
- refactor: separate qexp configuration types, policy, layout storage, and machine metadata normalization responsibilities
- test: add release-only qexp E2E coverage that builds, installs, and exercises the exact wheel selected for publication

## v1.2.31

- fix: allow `qexp init` to succeed when saving the default CLI context under `~/.qqtools/qexp-context.json` fails; shared-root initialization still completes and the CLI now emits a warning instead of aborting
- fix: allow `qexp` to execute tasks without `tmux` by falling back to a detached local runner process when the tmux launch stack is unavailable, while still recording the runtime log path and process manifest through the standard runner path
- fix: harden background `qexp agent` lifecycle handling for non-interactive and sandboxed environments by detaching stdio, persisting a parent-visible pid file, and clearing stale pid files during `agent stop`
- test: add regression coverage for the split context-save contract so `qexp init` tolerates context write failure while `qexp use` still fails strictly
- test: add executor and agent lifecycle regression coverage for no-tmux fallback launch, preserved pid-file semantics, and stale-pid cleanup

## v1.2.30

- breaking: upgrade `qexp` to schema 5 group/task/attempt runtime; existing Batch-era `.qexp` roots are rejected instead of being migrated, so this release requires initializing a fresh shared root
- breaking: remove the public Batch identity and related package surface from `qexp`; `batch-submit` remains as a bulk input command only, while runtime management now centers on tasks, groups, and attempts
- feat: add the schema 5 shared-filesystem runtime for `qexp`, including dedicated submission, record, reservation, claim, recovery, lock, placement, and task modules under `qqtools.plugins.qexp.runtime`
- feat: add task- and group-oriented CLI flows for `qexp`, including grouped submission, task retry/cancel handling, group control commands, and a slimmer command router built around explicit command modules
- feat: add cleanup orchestration that waits for required machine acknowledgements before deleting shared task artifacts, blocks conflicting operations while cleanup is pending, and permanently tombstones cleaned task IDs
- refactor: simplify the `qexp` public package surface around `TaskRecord`, `AttemptRecord`, `TaskSpec`, task/group observers, and the new schema 5 command modules while removing legacy batch/index/lifecycle APIs
- docs: add the shared-filesystem coordination ADR, document the schema 5 product/runtime contract, and refresh the root README with the new `qexp` workflow and cleanup semantics
- test: add regression coverage for schema-version rejection, runtime store/submission/record helpers, task/group CLI contracts, cleanup flows, submission freezing, scheduling recovery, and the updated package surface

## v1.2.29

- breaking: remove `qLmdbDataset` from `qqtools.torch.qdataset`; use the supported `from qqtools import qLmdbDataset` or `from qqtools.torch import qLmdbDataset` entry points instead, with no compatibility forwarding from the old module
- breaking: remove the legacy `qbalanced_partition` helper and its package exports; use `assign_window_to_ranks` and the balanced sampler APIs for cost-aware distributed assignment
- feat: add a reusable `qLmdbDataset` foundation with sorted multi-shard reads, lazy PID-safe LMDB handles, customizable payload decoding, balance metadata, deterministic sample ordering, and optional physical rewrite materialization
- feat: make LMDB balance and rewrite artifact initialization safe across DDP processes through a reusable file-lock write guard with lock-free readiness checks, lock-scoped double checking, and post-write validation
- feat: add `qLmdbDataset.to_dataloader` with balance-aware batching and automatic worker context selection that prefers `forkserver` and falls back to `spawn`
- feat: add `compute_global_even_sort_order`, `assign_window_to_ranks`, and `validate_balance_strategy` as the balance-planning primitives under `qqtools.data`
- feat: add `BalancedDistributedSampler` and `BalancedBatchSampler` under `qqtools.torch.ddp` with deterministic epoch reseeding, rank-aware cost balancing, optional fixed sample order, and drop-or-pad handling for incomplete global windows
- feat: add standalone `evaluate_runner` and `infer_runner` entry points with DDP sampler-padding deduplication, globally reduced metrics, gathered outputs, and graph output alignment validation
- feat: add `task.eval.ddp_dedup` and `task.dataloader.eval_batch_size` to qpipeline configuration and qConfigGen schemas
- feat: add `optim.ema_params.auto_offload` (default `true`) to control main-model offloading during EMA evaluation through QPipeline YAML configuration
- refactor: rename the QPipeline and `train_runner` EMA offload parameter to `auto_offload`; when enabled, EMA evaluation always offloads the main model without model-size heuristics
- refactor: extend `qDictDataloader` with explicit `batch_sampler` support so balanced and ordinary dictionary datasets share the same collation and worker-validation path
- fix: make the stateful graph collator pickle-safe under `spawn` and `forkserver`, and reject non-pickleable custom collators before worker startup only when the selected multiprocessing context requires pickling
- test: add regression coverage for all balance strategies, multi-rank sampling, epoch reseeding, padding, drop-last behavior, invalid sampler inputs, real `spawn` and `forkserver` graph collation, LMDB reads, and concurrent rewrite initialization
- feat: add qConfigGen support and documentation for EMA `auto_offload`

## v1.2.28

- chore: squash dev/qq history (v1.2.8 through v1.2.27) onto main as a single commit for cleaner git lineage

## v1.2.27

- refactor: replace `LoopSignal.stop_message` with structured `stop_reasons: List[StopReason]` — each stop event now records source and message independently, preventing multiple abort reasons from overwriting each other
- feat: add `LoopSignal.request_stop(source, message)` as the single entry point for signaling training stop
- style: change `qDict.__repr__` indentation from tab to 2 spaces
- docs: add §3.1 "Default Monitored Target Contract" to qConfig spec — formalize `val_metric` as the canonical default monitored target and document per-component `target` as optional override
- refactor: replace `print` calls in `create_pipeline` with `pipe.logger.info` for consistent logging

## v1.2.26

- breaking: remove `QPipeline.prepare_optim` — optimizer and scheduler creation is now exclusively owned by `train_runner`
- breaking: `QPipeline` no longer holds `self.optimizer` or `self.scheduler` attributes
- feat: `train_runner` is now fully self-contained — when called independently (without QPipeline), it auto-creates optimizer, scheduler, and resolves epoch-suffix config from `args`
- feat: add `logger` parameter to `train_runner`, `evaluate_runner`, and `infer_runner` — QPipeline passes its logger so all diagnostics flow into the same `debug.log`
- feat: QPipeline creates `qLogger` in `_ensure_runtime_ready` (after `prepare_env` determines `log_dir`), replacing all `main_print` calls with structured logger output
- feat: add no-weight-decay parameter group auto-discovery — models can implement `no_decay()` or `no_decay_deep()` convention methods on `nn.Module` submodules to automatically split optimizer param groups into decay and no-decay groups
- feat: auto-reset training metrics (avg_bank) after warmup phase completes, using self-removing event listener on `on_train_batch_end`
- refactor: move epoch-suffix resolution from QPipeline into `train_runner` config standardization phase, exposed as `standardize_epoch_suffixes` in `runner_utils.epoch_suffix`
- refactor: `train_runner` validates illegal `scheduler` without `optimizer` combination
- refactor: add `remove_listener` to `EventDispatcher` and `RunningAgent` for symmetric listener lifecycle management
- refactor: remove dead-code forwarding methods `_run_evaluation` and `_run_evaluation_loop` from `RunningAgent`
- refactor: remove `main_print` and `rank_zero_only` from qpipeline module surface
- test: add 22 functional tests covering no-decay traversal algorithm, param group construction, edge cases (frozen params, non-existent names, zero weight_decay no-op, None children), and end-to-end optimizer integration
- test: add functional coverage for warmup avg_bank reset (listener registration, self-removal, reset behavior, warmup-period persistence)
- docs: document `no_decay` / `no_decay_deep` convention methods in qpipeline readme

## v1.2.25

- feat: add epoch-suffix auto-compute for qpipeline step-mode fields — config values like `T_max: 0.5epoch` or `eval_interval: 1epoch` are automatically converted to optimizer step counts based on `len(train_loader)` and `accum_grad`
- feat: implement `EpochSuffixResolver` with full validation for `step_on`/`run_mode` constraint matrix, warmup coupling warning, and DDP `all_gather` consistency check
- test: add 43 functional tests covering epoch-suffix resolution, `step_on=valid_end` rejection, `run_mode=epoch` field restrictions, warmup coupling detection, and plateau scheduler inference
- docs: add pitch for epoch-suffix auto-compute design and resume silent-override detection

## v1.2.24

- feat: add framework-owned qpipeline dotted CLI config overrides with strict validation, type-aware coercion, bool-safe flag-only handling, and post-YAML highest-precedence application
- docs: document qpipeline dotted override usage and CLI constraints in plugin readme and root README
- test: add functional coverage for dotted override parsing, reserved-key rejection, path/type safety, negative-value handling, and patch-parser interaction

## v1.2.23

- refactor: unify qPipeline into mode-based API — replace boolean `train` flag with explicit `mode` parameter (`"train"` / `"test"`) and rename `general_train` to `create_pipeline`
- refactor: introduce lazy `_ensure_runtime_ready` initialization in qPipeline for deferred env/task/model setup
- refactor: extract `_place_model` helper and add `evaluate_runner` entry point
- refactor: introduce `Stage` enum (`TRAIN`, `VAL`, `TEST`) in qpipeline runner to replace raw string `stage` literals and remove the redundant `stage="eval"` from lifecycle events (`eval_start`, `eval_end`, `validation_end`)
- feat: add `init_train_model` task hook for custom model weight initialization in qpipeline, with precedence over `args.init_file` and double-init warning when `ckp_file` is also set
- fix: correct `pipe_middle_ware` invocation to use `self.task` with `has_implemented` guard instead of raw `_opt_impl` dict access
- fix: correct qtriplets unit test expectations that were wrong since initial commit — fix periodic offset setup (combined offset must be non-zero), fix manual graph expected values, and fix no-chain test to use a truly disconnected graph
- fix: replace mock-based eval listener in `test_runner_accum_grad` with direct context capture for `on_eval_start`
- fix: remove `sys.modules` purge in `test_progress_render_mode` that caused cross-test pollution

## v1.2.22

- fix: keep qpipeline step-mode epoch-end summaries logging `[train]` metrics even when no evaluation fires at the boundary by normalizing epoch train aggregates into `train_*` results
- test: add functional coverage for step-mode epoch summaries with oversized `eval_interval` and no boundary evaluation

## v1.2.21

- breaking: formalize qpipeline event-context state handling so `context.runner.run_state` is exposed directly as the live `RunningState`, while `signal` remains the default write-back channel
- feat: split qpipeline runner events into typed public/internal contexts under `runner.events` and add explicit contracts for validation, checkpoint, progress, and loss-computed payloads
- refactor: remove legacy `EventContext` / `EventType` plumbing, precompile event emitters at dispatcher init, and drop runtime frozen-state wrapping from the qpipeline event path
- docs: document qpipeline event context access rules, internal `on_epoch_start_internal` usage, and the intended freedom to mutate `run_state` and other payload objects when callers explicitly choose to
- test: add functional coverage for typed event contracts, live `run_state` behavior, pre-backward loss hooks, and updated lifecycle bridge semantics

## v1.2.20

- fix: return stable graph-batch `num_graphs` metadata for graph-only batches and reserve the field from sample payload collision

## v1.2.19

- feat: formalize supported qpipeline task lifecycle hooks with explicit snake_case hook contracts bridged through runner listener registration
- docs: document the official qpipeline task lifecycle hook surface and supported runner listener events
- test: add functional coverage for task lifecycle hook bridging, early-stop callbacks, and unsupported legacy hook names

## v1.2.18

- fix: suppress rich/tqdm progress rendering on non-rank-0 DDP processes to prevent garbled console output in multi-GPU training

## v1.2.17

- feat: add qexp task `working_dir` support across submit/resubmit flows, batch manifests, subprocess execution, and tmux window startup directories
- fix: allow qpipeline step mode to infer `max_steps` from `max_epochs` and loader length, including accumulated-gradient runs, while preserving secondary epoch stopping boundaries

## v1.2.16

- feat: add `use_ctx` decorator for scoped runtime context mutation
- docs: document the `qt.ctx` mutation contract in README
- test: add unit coverage for decorator-based context mutation flows

## v1.2.15

- feat: expose `qt.ctx` as a first-class package instance for scoped runtime context access
- fix: remove `qcontext` package-init circular import and isolate fresh `ContextVar` contexts from shared default-state pollution
- test: add unit coverage for qcontext initialization, scoped merging, reset, and fresh-context isolation

## v1.2.14

- feat: restore qpipeline step mode secondary epoch boundary support so `max_epochs` can again act as an optional secondary stop limit while `max_steps` remains required
- feat: restructure qpipeline loss specs to support RMSE alongside the refreshed loss-entry configuration flow

## v1.2.13

- feat: allow `run_mode=step` to treat `max_epochs` as an optional secondary stopping boundary while keeping `max_steps` required
- fix: harden qexp machine GPU live view with safer agent/observer handling and add regression coverage for the live machine status path

## v1.2.12

- docs: archive completed qexp truth-domain and derived-index pitch documents under `docs/archive/pitch`
- docs: keep unfinished qexp machine-gpu-view-repair and PTY stdio contract proposals active under `docs/pitch`

## v1.2.11

- breaking: remove qexp v1 compatibility shims and the transitional `qqtools.plugins.qexp.v2` package surface; only the unified shared-root qexp API/CLI remains
- feat: add `qexp resubmit` to replace one terminal non-batch task in place with the same `task_id`, persist resubmit operation truth, and surface unfinished replacement state through `inspect`
- feat: add `qexp doctor repair` to converge unfinished resubmit operations and repair batch metadata inconsistencies in one recovery entrypoint
- fix: reconcile qexp batch commit-state truth so incomplete `preparing` batches are repaired to committed or aborted with refreshed batch summaries and indexes
- feat: fail qpipeline runs with `reason=nan_detected` when periodic eval/save boundaries observe NaN training loss
- feat: synchronize NaN-failure signals across DDP ranks and report source ranks from rank0 logs before unified failed exit
- docs: sync qexp README/manual/specs with the unified shared-root package surface, project-root `.qexp` contract, `group` semantics, `resubmit`, and `doctor repair`
- docs: add qpipeline timing manual and update log-format docs for periodic NaN interception behavior
- test: add qexp coverage for unified package surface, doctor integrity/repair flows, batch commit-state reconciliation, and resubmit transaction semantics
- test: add functional coverage for NaN terminal events, periodic interception, and distributed NaN-failure signal synchronization

## v1.2.10

- breaking: qpipeline standard config field `runner.keep_latest_ckp` is replaced by `runner.checkpoint.regular_latest_only`
- feat: qpipeline regular checkpoints now default to keeping only the latest file unless `runner.checkpoint.regular_latest_only: false`
- feat: upgrade qexp agent lifecycle to machine-scoped `active` / `draining` / `idle` semantics with `state/agent.json` as the single lifecycle source of truth
- feat: add formal qexp lifecycle contracts for machine worksets, agent snapshots, and machine summary caches
- fix: prevent on-demand qexp agents from auto-exiting while the current machine still owns `running` task responsibility
- fix: stop cross-machine qexp status and orphan repair flows from misclassifying healthy remote agents via local PID probes
- docs: update qConfig docs and standard config generator output for `runner.checkpoint.regular_latest_only`
- docs: sync qexp manual and runtime/product specs with the final lifecycle contract and lifecycle-state observability rules
- test: add coverage for regular checkpoint latest-only rotation and config parsing
- test: add qexp coverage for lifecycle state transitions, cross-machine observer behavior, orphan repair, and contract serialization

## v1.2.9

- feat: add `qexp use` command for CLI context persistence so `--shared-root`, `--machine`, and `--runtime-root` no longer need to be repeated on every command
- feat: `qexp init` now auto-saves CLI context after successful initialization
- feat: `_resolve_cfg` fallback chain extended to flags → env vars → context file (`~/.qqtools/qexp-context.json`) → error
- feat: log learning rate in qpipeline eval summary blocks and summary-table headers
- docs: refresh qpipeline log-format examples to show eval-summary learning rate output
- test: add eval-summary formatter coverage for learning-rate rendering

## v1.2.8

- fix: handle libtmux `ObjectDoesNotExist` exception in tmux session/window lookup to support newer libtmux versions where `.get()` raises instead of returning `None`

## v1.2.7

- breaking: qexp now uses the shared-root engine as the only supported runtime
- feat: qexp — shared-root multi-machine experiment queue with explicit machine identity, CAS-based concurrency, batch support, retry lineage, on-demand agent, and scheduling events
- feat: qexp subcommands: `init`, `submit`, `cancel`, `retry`, `batch-submit`, `batch-retry-failed`, `batch-retry-cancelled`, `list`, `inspect`, `top`, `batches`, `batch`, `machines`, `logs`, `clean`, `agent start/stop/status`, `doctor verify/rebuild-index/repair-orphans/cleanup-locks`
- breaking: qexp v1 single-machine engine has been removed
- docs: add qexp user manual and release workflow checks that publish changelog-backed release notes

## v1.2.6

- breaking: `train_runner().early_stopped` is now strictly derived from `terminal_event.reason == "early_stop"`; user interruption is exposed as `terminal_event.status=\"stopped\"` and `reason=\"user_interrupt\"`
- feat: add explicit `terminal_event` and `TrainRunnerResult` typed return contracts for qpipeline runner exits
- feat: add explicit epoch-result metric provenance in qpipeline logs with `source=current_eval|latest_eval_reuse|missing`
- fix: emit one unified terminal event across normal finish, early stop, user interrupt, OOM, and generic exception paths
- docs: add qpipeline log-format documentation and phase planning notes for terminal-event and epoch-result semantics
- test: add functional coverage for terminal-event classification and epoch-result provenance reporting

## v1.2.5

- breaking: `train_runner().early_stopped` now means only `terminal_event.reason == "early_stop"`; user interrupts must be consumed from `terminal_event.status/reason`
- breaking: qpipeline non-plateau schedulers now default to stepping on completed optimizer updates instead of `on_validation_end`
- feat: add `optim.scheduler_params.step_on` to control non-plateau scheduler stepping with `optimizer_step` or `valid_end`; plateau remains validation-driven
- fix: align qpipeline train-event LR reporting with post-step scheduler state so batch/progress listeners observe the current learning rate
- docs: update qConfig docs and add an ADR for scheduler stepping semantics and `step_on`
- test: add functional coverage for scheduler policy validation/defaulting, qcgen scheduler prompts, and LR event timing under accumulation

## v1.2.4

- feat: add `runner.accum_grad` support across qpipeline runtime, qConfig schema, and qcgen prompts
- fix: align step-mode eval/save/global-step semantics with completed optimizer updates under gradient accumulation
- fix: weight accumulated gradients by loss sample counts so uneven micro-batches match grouped-batch updates
- refactor: enforce mutual-exclusive runner boundaries so epoch mode uses `max_epochs` and step mode uses `max_steps`
- refactor: remove unused `qoptim` module exports from package surface
- docs: document accum-grad semantics, run-boundary policy, and add ADR for optimizer-step semantics
- test: add functional coverage for accum-grad scheduling, checkpoint/eval triggers, qcgen schema rules, and qpipeline forwarding

## v1.2.3

- feat: add `qbalanced_partition` as a data helper for fast NumPy-based balanced bucket assignment
- feat: add `qtriplets` as a formal pure-PyTorch graph utility under `qqtools.torch`
- feat: expose new data and torch helpers through package exports
- fix: remove invalid Rich progress-bar f-string syntax in runner progress rendering
- refactor: refresh qpipeline runner internals and related utility modules
- refactor: update yaml/config loader internals and package wiring
- test: add benchmark coverage for balanced partition strategies
- test: add CUDA benchmark coverage for `qtriplets`
- test: add unit coverage for `qtriplets`
- test: refresh functional runner / qpipeline / demo test suites and benchmark scripts

## v1.2.2

- feat: add eval summary formatter

## v1.2.1

- feat: add sheet log listener
- feat: auto offload model when evaluation
- feat: progress bar slide to bottom
- refactor: max epochs and steps remove from runstate while preserve in config
- refactor: qema update fn
- fix: separate progress tick with update table to keep real batch idx as completed
- tests: cover ckp and evaluation trigger

## v1.2.0

- refactor: handly refresh live progresstracker
- fix: evaluation now trigger correctly with eval_interval under epoch mode

## v1.1.34

- feat: add qconfiggen and cli command
- fix: qdict copy now correctly pass defaultfunction
- refactor: change jit.script to compile for qscatter
- refactor: update runner package to support step mode
- docs: qconfig schema to qcgen
- docs: qconfig format under docs/

## v1.1.33

- feat: add lmdb env proxy
- feat: enhance qlist with plot
- feat: separate key types inference from graph collate fn
- feat: allow qdictdataloader to cached key types for graph data
- feat: add gdown into fetch module
- fix: LazyImport support subscription operator for typing annotations

## v1.1.32

- feat: add calc refe fast implementation
- fix: qtimer cuda mode record end before sync
- test: add speed test for scatter mean operator
- test: add speed test for calc refe implementations

## v1.1.29

- feat: add to_graph_dataloader for qdictdataset
- feat: getitem support for lazyimport
- feat: add qLmdbDataset

## v1.1.28

- feat: add qread script under cli, support g16 mode
- feat: lazyimporterror for rich
- feat: g16 support electro properties
- fix: g16 reader now support jump table with optional rules
- fix: g16 reader now add end line to read lines

## v1.1.27

- feat: add plugin qchem
- feat: add hyperconnect
- fix: pipeline task opt impl check

## v1.1.26

- feat: add attr-related functions is_override
- feat: under test: add plugin qpipeline

## v1.1.25

- chore: switch to pyproject.toml build system

## v1.1.22

- feat: to device support for qData, automatically adapt single/double precision
- doc: qDataset init

## v1.1.21

- feat: add fn binary_metrics for a set of useful indicators
- fix: qDataList check bool before int

## v1.1.20

- feat: add BatchList class

## v1.1.19

- feat: rank zero only
- fix: qdict init for kv tuple list

## v1.1.17

- feat: qdatalist plot_counts, support iter
- feat: add smart_combine for qDictDataset's collate fn
- refactor: data.qdatalist filename
- refactor: add staticmethod collate_dict_samples & graph in qDictDataset for convenience
- fix: qimport for matplotlib.pyplot

## v1.1.16

- fix: qtyping np.bool*
- fix: qData initialize for backward compatibility
- fix: qData init signature inconsist with parent which causes `copy.copy()` problem

## v1.1.12

- add: numpy type annotation in qtyping
- refactor: change qData `__init__` into kwargs style
- refactor: change qDictDataset interject name to raw_files_exist

## v1.1.10

- feat: qlistdata
- feat: avgbank
- feat: more qimports
- feat: set seed argument to naive split implementations
- feat: naive initialization for qdictdataset
- feat: naive & graph collate fn for qdictdataloader
- refactor: get_data_split moved to qsplit module

## v1.1.9

- add: numeric check and convert from str input
- add: alias for scatter mean&add
- add: staticmethod `qData.get*data_splits`
- fix: get nonlinearity discriminate str and callable activation

## v1.1.7

- add: more import common packages
- fix: qdict `_copy*` compatible with `copy.copy()`

## v1.1.6

- add: ensure numpy
- fix: unfreeze import relationship

## v1.1.5

- add: qdict fetch
- add: unfreeze module

## v1.1.4

- add: qmlp
- fix: qdict deepcopy memo

## v1.1.3

- fix: qdataset fetch logics

## v1.1.2

- feat: add functional donothing
- feat: recover support lr scheduler
- feat: add get_data_splits tool function
- feat: add freeze_module
- fix: qcontextprovider apply to general object instance
- refactor: find root return Path by default

## v1.1.1

- feat: global import nn.funtional as F
- feat: add nn submdule
- feat: add nn.DoNothing
- feat: add qcontextprovider

## v1.1.0

- refactor: module organization

## v1.0.15

- add: early stop support to ckp save&load
- add: pickle i/o
- add: lazyimport for class or function & transfer import common to lazy style

## v1.0.14

- add: find_root optional return type
- change: inherit loader to $base

## v1.0.13

- add: qDict from_args
- style: typing alias
- fix: qDict subclass copy bug with dataloader while pin_memory is True

## v1.0.12

- add: yaml inherit loader
- fix: find*root function

## v1.0.11

- add: qtyping

## v1.0.10

- add: find root

## v1.0.9

- donot sort keys by default when dump yaml

## v1.0.8

- ddp safe & time format

## v1.0.7

- add freeze random seed

## v1.0.6

- enhance timer

## v1.0.5

- refactor torch ops

## v1.0.3

- add assert

## v1.0.2

- add cuda synchronization for qtimer

## v1.0.0

- first version
- feat: import common support custom global
- feat: save ckp allow verbose control


# TODO

## Feature

- plugin/mol
  - is there a need to retain a unified intermediate form class?

## Tests

- tests/unit/timer
- tests/unit/lazyimporterrorproxy
- tests/functional/qlmdbdataset
# Unreleased

- Replaced qexp Batch-era truth with schema-5 Experiment Group, Task, Attempt, claim, and
  submission-operation records.
- Removed public Batch, resubmit, and peer-task retry paths without compatibility readers.
- Added atomic shared records, fencing-aware claims, Group controls, and shared-filesystem
  qualification checks.
