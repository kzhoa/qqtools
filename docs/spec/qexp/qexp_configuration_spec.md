# qexp Configuration Specification

Status: Authoritative configuration contract (verified against `origin/dev` `d88d04da`)
Related specifications: [Product Spec](qexp_product_spec.md), [Runtime Spec](qexp_runtime_spec.md), [CLI Design](qexp_cli_design.md), [Live Progress](qexp_live_progress.md), [Compatibility Governance](../../development/compatibility-governance.md)

## 1. Purpose

This specification defines every configurable field in `qexp`: its logical binding scope, physical storage location, type and allowed values, default, behavioral effect, and modification surface. It also establishes the normative rules for deciding where new knobs belong and which options must remain CLI/Manifest flags rather than persisted configuration.

Implemented fields (§3) are strictly separated from planned roadmap changes (§4).

---

## 2. Scope Binding Rules (Normative)

Every configurable field in `qexp` MUST bind to exactly one primary scope according to **who reads it, what physical or logical fact it describes, and whose consent it represents** ("The SSH Test": *if a user SSHs into another machine enrolled in the same Project, should this setting follow them?*):

| Logical Scope | Physical Storage | Owned By / Shared Across | What Belongs Here | Canonical CLI Surface |
| --- | --- | --- | --- | --- |
| **Machine** | `<machine_runtime_root>/...` (default `~/.qqtools/qexp-machine`) | Single host; applies across all Projects bound to this MachineRuntime | Local hardware & noise floor, GPU/CPU budgets, daemon residency & diagnostics, Idle Job, per-Project enrollment toggle, private notification credentials/policies | `qexp agent config`, `qexp gpus`, `qexp cpus`, `qexp notify`, `qexp project enable/disable` |
| **Project** | `<project>/.qexp/...` (shared filesystem) | All machines enrolled in the Project | Protocol & correctness parameters that every machine MUST agree on (lease/clock bounds, launch-handoff timeout, progress publish interval) and one-way L1 upgrade activation gates | `qexp project config`, `qexp admin upgrade` |
| **Group** | `<project>/.qexp/groups-v2/` & `group-observation/` | Single experiment sweep within a Project | Sweep-scoped dispatch state, Worker Set membership/roles/GPU caps, and sweep submission defaults (`live_progress`) | `qexp group set`, `qexp group pause/resume`, `qexp group worker` |
| **Task** *(post-submission)* | `<project>/.qexp/tasks/<task_id>.json` | Single Task | Post-submission unclaimed queue rank, pause state, placement eligibility, and dependency edges | `qexp task move`, `qexp task pause/resume`, `qexp task placement set`, `qexp task dependencies` |
| **User Context** | `~/.qqtools/qexp-context.json` | Single OS user on current host | Lowest-precedence default Project pointer | `qexp use` |
| **Process Env** | Ephemeral OS environment | Single CLI invocation or agent process | Runtime root overrides, fallback GPU allowlist, Project/machine assertions, terminal rendering | `QEXP_*`, `NO_COLOR`, `TERM` |

### 2.1 Anti-Patterns (Normative Prohibitions)

1. **No generic `qexp config set`:** Every mutation command MUST name its scope explicitly (`agent config`, `project config`, `group set`, `notify`) so scope is unambiguous at the moment of change.
2. **No 2-layer `Project default + Machine override` for scheduler-local knobs:** A single machine agent serves multiple Projects simultaneously. Binding host-hardware or etiquette knobs (such as visible GPUs or external VRAM thresholds) to Project scope causes contradictory state on the same physical GPU and opaque resolution chains. Machine-local differences MUST be handled via **cross-host visibility** (publishing effective machine settings in `machine list` / `gpus --details` / `why`), never via silent cross-machine overrides.
3. **No secrets in shared `.qexp/` storage:** Webhook URLs, signing secrets, and API tokens MUST live only in owner-private MachineRuntime files (`0700`/`0600`) or environment variables referenced by name.
4. **CLI/Manifest-Only Options (MUST NOT become persisted config):**
   - Per-invocation viewer behavior: `--follow-retries` (`logs -f`/`show -w`), `-n/--tail` (`why`), `--format json`, `--watch`
   - Per-submission intent: `-e/--env`, `env:`, `--no-inherit-env`, `--inherit-local-env`, `--worker`, `--front`, `placement:`, `--workers`, `--only`, `--deps`
   - Fixed specification constants: `resolve_task_env()` curated key-env allowlist, read-time Live Progress precedence (`Push > Pull > No report yet`)

---

## 3. Implemented Configurable Fields (`origin/dev` `d88d04da`)

### 3.1 Machine-Global Agent Config (`Machine`)

- **Storage:** `<machine_runtime_root>/config.json` (envelope `"agent_config"`, `version: 1`)
- **Reset:** Not supported (`agent` section cannot be reset).

| Field | Type & Allowed Values | Default | Effect & Application Timing | View / Modify |
| --- | --- | --- | --- | --- |
| `name` *(payload `agent_name`)* | `str`, non-empty trimmed, no `/`, `\`, or `..` | Required at init | Canonical logical machine name for all Project bindings on this MachineRuntime. Rename is blocked if any registered Project binding uses a different name. | View: `qexp agent config show`, `qexp agent name`<br>Modify: `qexp agent init --machine NAME`, `qexp agent name --set-to NAME`, `qexp agent config set --name NAME` |
| `agent_mode` | `str` in `{"daemon", "on_demand"}` | `"daemon"` | Agent residency policy (`on_demand` exits when idle). Cannot be set to `on_demand` while Idle Job is enabled. Applies to `new_agent_processes`. | View: `qexp agent config show`<br>Modify: `qexp agent init --agent-mode MODE`, `qexp agent config set --agent-mode MODE` |
| `log_max_bytes` *(CLI `--log-max-size`)* | `int` bytes in `[65536, 1073741824]` (64 KiB – 1 GiB); CLI accepts bytes or `<int>(KiB\|MiB\|GiB)` | `10485760` (10 MiB) | Rotation trigger size for private agent diagnostic logs. Applies to `new_agent_processes`. | View: `qexp agent config show`<br>Modify: `qexp agent config set --log-max-size SIZE` |
| `external_vram_threshold_mib` | `int >= 0` (MiB) | `1024` | Non-qexp VRAM usage below this threshold is ignored as host baseline noise (e.g., desktop `gdm`/`Xorg`). Excludes qexp reservations and qexp's own Idle Job; sampled strictly outside `gpu-reservations.lock`. | View: `qexp agent config show`, `qexp gpus --details`, `qexp machine list`<br>Modify: `qexp agent config set --external-vram-threshold-mib N` *(applies to machine `<name>` only)* |
| `external_vram_policy` | `str` in `{"prefer-clean", "skip-busy", "ignore"}` | `"prefer-clean"` | Scheduling behavior when unreserved GPUs exceed `external_vram_threshold_mib`: `prefer-clean` prefers clean GPUs without refusing work; `skip-busy` holds tasks with a `qexp why` reason naming machine/policy/VRAM; `ignore` disables external VRAM checks. | View: `qexp agent config show`, `qexp gpus --details`, `qexp machine list`<br>Modify: `qexp agent config set --external-vram-policy {prefer-clean,skip-busy,ignore}` *(applies to machine `<name>` only)* |

### 3.2 Machine-Local Idle Job Config (`Machine`)

- **Storage:** `<machine_runtime_root>/idle-job/config.json` (envelope `"idle_job"`, `version: 1`, max 64 KiB)
- **View:** `qexp agent config idle-job show`

| Field | Type & Allowed Values | Default | Effect | Modify / Reset |
| --- | --- | --- | --- | --- |
| `enabled` | `bool` (requires valid `command` and `agent_mode == "daemon"`) | `false` | Enables [Idle Job](../../guides/qexp-idle-job.md) when local CPU and GPU dispatch observes no training work. | `qexp agent config idle-job set --enabled\|--enable` / `--no-enabled\|--disable` |
| `command` | `str`, single-line UTF-8 ≤ 16,384 bytes, valid POSIX `shlex.split`, no shell operators (`\|`, `\|\|`, `&&`, `;`, `>`, `<`), no leading `KEY=VAL`, no `env -S`, no `CUDA_VISIBLE_DEVICES=` | `""` | Direct shell-free (`shell=False`) argv executed for the Idle Job. | `qexp agent config idle-job set --command CMD` |
| `gpu_ids` | `list[int]`, 1–256 ints, each `>= -1` (`-1` selects highest eligible GPU ID at runtime) | `[-1]` | GPU selector list resolved against effective visible GPU inventory. | `qexp agent config idle-job set --gpu-ids IDS` (comma-separated) |
| `idle_delay_seconds` | `float`, finite `>= 0` (CLI accepts float or `s/m/h/d`) | `60.0` | Required quiet interval before launch, including on machines without registered Projects. | `qexp agent config idle-job set --idle-delay DUR` |
| `stop_timeout_seconds` | `float`, finite `0 < x <= 300.0` (CLI accepts float or `s/m/h/d`) | `10.0` | Grace timeout before force-stopping the Idle Job upon preemption. | `qexp agent config idle-job set --stop-timeout DUR` |
| `working_directory` | `str \| null`, absolute existing directory | `null` | Working directory for the Idle Job process. | Modify: `--working-directory PATH`<br>Clear: `--working-directory ""` |

### 3.3 Machine-Local GPU & CPU Resource Policies (`Machine`)

| Field | Storage | Type & Allowed Values | Default | Effect | View / Modify / Reset |
| --- | --- | --- | --- | --- | --- |
| `gpu_policy.mode` & `configured_gpu_ids` | `<machine_runtime_root>/gpu-policy.json` (`schema_version: 1`) | `mode`: `"auto"` \| `"explicit"`.<br>`configured_gpu_ids`: `null` (`auto`) or sorted unique non-negative `list[int]` (including `[]`) | `mode="auto"`, `configured_gpu_ids=null` | Machine-local GPU allowlist. Precedence: persisted `explicit` > `QEXP_VISIBLE_GPUS` > hardware discovery. Removing a reserved GPU drains it without killing running tasks. | View: `qexp gpus [--details]`<br>Modify: `qexp gpus <IDs>`, `qexp gpus none` (optional `--expected-revision N`)<br>Reset: `qexp gpus all [--expected-revision N]` |
| `cpu_lane.capacity` | `<machine_runtime_root>/cpu-lane/policy.json` | `int >= 0` (must be `>=` currently reserved CPU slots) | `0` | Machine-global logical CPU slot budget for CPU-lane (`--cpu`/`--cpus`) Tasks across all bound Projects. | View: `qexp cpus [--details]`<br>Modify: `qexp cpus <N>`<br>Reset: `qexp cpus 0` |

### 3.4 Machine-Local Project Enrollment (`Machine`)

| Field | Storage | Type & Allowed Values | Default | Effect | View / Modify / Remove |
| --- | --- | --- | --- | --- | --- |
| `ProjectBinding.enabled` | `<machine_runtime_root>/registry.json` | `bool` | `true` (on register) | Controls whether this machine agent claims new work for the registered Project (disabling halts new claims while allowing active work to drain). | View: `qexp project list [--details]`, `qexp admin binding [SELECTOR]`<br>Modify: `qexp project enable/disable [SELECTOR]`, `qexp up [PATH]`, `qexp down [PATH]`<br>Remove: `qexp project remove <SELECTOR>` |

### 3.5 Notifications Policy & Credentials (`Machine`-Private; `global` + Per-`Project` Sparse Override)

- **Storage:** Owner-private (`0700`/`0600`) under `<machine_runtime_root>/notifications/`:
  - `policy-global.json` (`schema_version: 1`)
  - `policy-project-<project_id>.json` (`schema_version: 1`)
  - `credentials/<credential_id>.json` (staged Feishu webhook URL)
- **Precedence:** Sparse per-field inheritance: `project` override > `global` override > built-in defaults.
- **CLI Scope:** `--scope {global,project}` (defaults to `global` unless `-p/--project` is supplied).

| Field | Type & Allowed Values | Default | Effect | View / Modify / Reset |
| --- | --- | --- | --- | --- |
| `override.enabled` | `bool` | `false` | Enables/disables Feishu lifecycle notifications for the scope. | View: `qexp notify show`, `qexp project config show`<br>Modify: `qexp notify enable`, `qexp notify disable`, `qexp notify setup ...`<br>Reset: `qexp notify reset` |
| `override.destination` | `dict \| null`: `provider="feishu"`, `source` in `{"private_file","env"}`, `credential_id` (32 lowercase hex) or `webhook_env` (`[A-Za-z_][A-Za-z0-9_]*`), `signing` (`"unsigned"` or `{"env": NAME}`) | `null` | Feishu bot webhook and optional HMAC signing secret source (always redacted in `show`). | View: `qexp notify show`<br>Test: `qexp notify test`<br>Modify: `qexp notify setup (--webhook URL \| --webhook-stdin \| --webhook-env NAME) [--secret-env NAME \| --unsigned]`, `qexp notify set ...`<br>Reset: `qexp notify reset` |
| `override.timeout_seconds` | `int \| float`, finite in `[0.5, 30.0]` | `5` | HTTP timeout for webhook delivery. | View: `qexp notify show`<br>Modify: `qexp notify set --timeout SECONDS`<br>Reset: `qexp notify reset` |
| `override.events` (`--on`) | `"all" \| "failed" \| "group"` | `"all"` | Filters Task lifecycle notifications (`all`: all terminal notifications; `failed`: failed tasks only; `group`: suppress per-task terminal cards and emit one idempotent Group settlement summary when a Group cohort has all members terminal). | View: `qexp notify show`<br>Modify: `qexp notify setup --on ...`, `qexp notify set --on ...`<br>Reset: `qexp notify reset` |
| `override.include_failure_tail` | `bool` | `false` | Opts into attaching a bounded, markdown-sanitized failure Traceback or tail snippet to failed-task Feishu cards. | View: `qexp notify show`<br>Modify: `qexp notify setup --include-failure-tail \| --no-include-failure-tail`, `qexp notify set --include-failure-tail \| --no-include-failure-tail`<br>Reset: `qexp notify reset` |

### 3.6 Project Shared Configuration Policies (`Project`)

- **CLI:** `qexp project config {show,set,reset} <section>` (`lease`, `progress`, `launch-handoff`).

#### Section `lease` (`<project>/.qexp/project/lease-policy.json`, `applies_to: "new_claims"`)

*Constraint: Cannot be modified or reset while any active claim exists.*

| Field | Type & Constraints | Default | CLI Flag (`project config set lease`) |
| --- | --- | --- | --- |
| `ttl_seconds` | `int > 0`, `> renew_interval_seconds`, `> 2*max_clock_skew_seconds + renewal_commit_margin_seconds + retry_max_seconds` | `120` | `--ttl` |
| `renew_interval_seconds` | `float > 0`, `< ttl_seconds` | `10.0` | `--renew-interval` |
| `max_clock_skew_seconds` | `float > 0` | `1.0` | `--max-clock-skew` |
| `renewal_commit_margin_seconds` | `float > 0` | `5.0` | `--renewal-commit-margin` |
| `clock_observation_max_age_seconds` | `float > 0` | `30.0` | `--clock-observation-max-age` |
| `clock_provider_margin_seconds` | `float >= 0` | `0.001` | `--clock-provider-margin` |
| `clock_provider_priority` | Non-empty unique subset of `{"chrony", "linux_adjtimex"}` | `["chrony", "linux_adjtimex"]` | `--clock-provider-priority` (comma-separated) |
| `retry_initial_seconds` | `float > 0`, `<= retry_max_seconds` | `0.25` | *(Python API / JSON only)* |
| `retry_max_seconds` | `float >= retry_initial_seconds` | `5.0` | *(Python API / JSON only)* |
| `retry_jitter_ratio` | `float` in `[0, 1]` | `0.20` | *(Python API / JSON only)* |
| `lease_loss_action` | `"isolate"` only | `"isolate"` | *(Python API / JSON only)* |

#### Sections `progress` and `launch-handoff`

| Section / Field | Storage | Type & Allowed Values | Default | Effect & Timing | View / Modify / Reset |
| --- | --- | --- | --- | --- | --- |
| `progress.interval_seconds` | `<project>/.qexp/progress-policy.json` | `int \| float`, finite `>= 1` | `30` | Reporting cadence frozen into `QEXP_PROGRESS_INTERVAL_SECONDS` at launch (`new_launches`). | `qexp project config {show,set,reset} progress [--interval SECONDS]` |
| `launch-handoff.timeout_seconds` | `<project>/.qexp/launch-handoff-policy.json` | `int \| float`, finite in `[1, 300]` | `10` | Runner launch handoff timeout (`new_launches`). | `qexp project config {show,set,reset} launch-handoff [--timeout SECONDS]` |
| `task_env_v1` | `<project>/.qexp/project/writer-capabilities.json` | `bool` | `true` on fresh Projects (`false` when absent on 1.4.x Projects) | One-way L1 submit-side gate for per-Task `env` (`-e/--env`, `KEY=VAL`, manifest `env:`) and `--no-inherit-env`/`--inherit-local-env`. | `qexp admin upgrade advance --project PATH --enable-task-env-writers` |

### 3.7 Group-Scoped Configuration (`Group`)

| Field | Storage | Type & Allowed Values | Default | Effect | View / Modify / Reset |
| --- | --- | --- | --- | --- | --- |
| `live_progress` | `<project>/.qexp/group-observation/<group>.json` | `bool` | `false` | Default live-progress detail opt-in for `new_submissions` in the Group (overridable per submission via `run --live-progress/--no-live-progress` or manifest `live_progress`). | View: `qexp group show <NAME> --progress`<br>Modify: `qexp group set <NAME> --live-progress\|--no-live-progress` |
| `dispatch_state` | `<project>/.qexp/groups-v2/<group>.json` | `{"active", "paused"}` | `"active"` | Pauses or resumes dispatch of queued Tasks in the Group. | View: `qexp group show/list`<br>Modify: `qexp group pause/resume <NAME>` |
| `worker_set.<machine>.scheduling_role` | `<project>/.qexp/groups-v2/<group>.json` | `{"primary", "borrow"}` | `"primary"` | Controls whether the worker claims primary Group work or only borrows spillover work. | View: `qexp group worker list <GROUP>`<br>Modify: `qexp group worker set <GROUP> <MACHINE> [--add] --role {primary,borrow}` |
| `worker_set.<machine>.gpu_limit_gpus` | `<project>/.qexp/groups-v2/<group>.json` | `int >= 1` or `null` (`"unlimited"`) | `null` | Per-worker concurrent GPU cap for this Group. | Modify: `qexp group worker set <GROUP> <MACHINE> --gpu-limit-gpus {N,unlimited}` |
| `worker_set.<machine>.state` | `<project>/.qexp/groups-v2/<group>.json` | `{"active", "draining", "removing"}` | `"active"` | Per-worker admission lifecycle in the Group. | Modify: `qexp group worker {drain,resume,remove} <GROUP> <MACHINE>` |

### 3.8 Task-Scoped Post-Submission Mutable Fields (`Task`)

- **Storage:** `<project>/.qexp/tasks/<task_id>.json` (unclaimed queued Tasks only; retired `qexp task availability set` is removed in `1.5.0`)
- **Placement (`qexp task placement set <TASK_ID> (--group-pool | --worker MACHINE...)`):** `placement.mode` (`"group"` \| `"machines"`) and sorted unique `placement.machines` (`[]` when `mode == "group"`).
- **Queue ordering & pause (`qexp task move <TASK_ID> (--front | --back)`, `qexp task pause/resume <TASK_ID>`):** `scheduling.queue_rank` (monotonic signed integer), `scheduling.paused` (`bool`), and `scheduling.paused_at` (UTC timestamp or `null`).
- **Dependencies (`qexp task dependencies {show,replace,add,remove} <TASK_ID>`):** `depends_on_task_ids` (unclaimed queued/blocked Tasks only).

#### 3.8.1 Canonical Fork B+ YAML Manifest Placement Grammar (`manifest.py`)

Batch submission manifests (`qexp run -f MANIFEST`) use a canonical `placement` mapping matching `TaskRecord.placement` and `qexp run --worker`:

```yaml
group:
  name: stage-c1
  workers: [g1, g2]

defaults:
  placement:
    mode: group            # "group" | "machines"
    # machines: [g1, g2]   # required iff mode == "machines"; forbidden (omit or []) for "group"

tasks:
  - key: train
    command: ["python", "train.py"]
    placement:
      mode: machines
      machines: [g1]
```

- **Inheritance & overrides:** `tasks[i].placement` inherits from and overrides `defaults.placement` (when `defaults.placement.mode == "machines"`, `tasks[i].placement` may override `machines: [...]` without repeating `mode: machines`). CLI `--worker MACHINE` (repeatable) overrides manifest `placement` across all submitted Tasks to `{"mode": "machines", "machines": sorted(unique(workers))}`.
- **Omitted `placement` defaults:** When `placement` is omitted (or `null`), grouped manifests (`group.name` or CLI `--group`) default to `{"mode": "group", "machines": []}` and ungrouped manifests default to `{"mode": "machines", "machines": [<submitting_machine>]}`.
- **`"current"` token:** `"current"` inside `placement.machines` resolves to the verified submitting machine and is deduplicated and sorted canonically with any other listed machine identifiers.
- **Mode constraints:** `mode: "group"` requires a grouped submission and forbids non-empty `machines` (`machines` must be omitted or `[]`); `mode: "machines"` requires a non-empty `machines` list of valid machine names.
- **Legacy key rejection:** Removed `cursor_v1` placement keys (`home_machine`, `sharing`, `sharing_mode`, `fallback_machines`, `offer_after_seconds`) anywhere in `defaults`, `defaults.placement`, `tasks[i]`, or `tasks[i].placement` fail validation before Project mutation with an explicit error pointing to `placement: {mode: group | machines, machines: [...]}`.

### 3.9 User Saved CLI Context (`User Context`)

| Field | Storage | Type & Allowed Values | Default | Effect & Precedence | View / Modify / Reset |
| --- | --- | --- | --- | --- | --- |
| `shared_root` | `~/.qqtools/qexp-context.json` | Canonical absolute path to `<project>/.qexp` | Unset | Lowest-precedence Project selector (`-p/--project` > `QEXP_SHARED_ROOT` > cwd `.qexp` > saved context). | View: `qexp use [--show]`<br>Modify: `qexp use <PATH>`<br>Reset: `qexp use --clear` |

### 3.10 Process Environment Variables (`Process Env`)

| Variable | Allowed Values | Default | Effect | CLI Equivalent / Override |
| --- | --- | --- | --- | --- |
| `QEXP_MACHINE_RUNTIME_ROOT` | Directory path (must not be a `.qexp` Project root) | `~/.qqtools/qexp-machine` | Overrides MachineRuntime root directory. | `--machine-runtime-root PATH` |
| `QEXP_VISIBLE_GPUS` | Comma-separated ASCII non-negative ints (`0,1`); malformed blocks GPU admission | Unset | Fallback GPU allowlist when `gpu-policy.json` is `auto`/absent. | Overridden by `qexp gpus <IDs\|none>` |
| `QEXP_SHARED_ROOT` | Project dir or `.qexp` path | Unset | Active Project selector. | `-p/--project PATH` |
| `QEXP_MACHINE` | Logical machine name | Unset | Machine identity assertion (conflicts with differing `--expect-machine`). | `--expect-machine NAME` |
| `QEXP_RUNTIME_ROOT` | Directory path | Unset | Overrides project-local runtime root for unbound observation. | `--runtime-root PATH` |
| `QEXP_CACHE_ROOT` | Verified local-filesystem directory path | Unset | Explicit local override for `LocalObservationCache` SQLite WAL storage when `runtime_root` resides on a network/parallel filesystem (fallback order: local `runtime_root` → local `QEXP_CACHE_ROOT` → local `0o700` `XDG_RUNTIME_DIR` → local `/tmp/qqtools-qexp-<uid>` → `:memory:` with warning). | None (env or `cache_root` kwarg) |
| `NO_COLOR` | Any non-empty string | Unset | Disables ANSI color output in human CLI views. | `--json` / `--format json` |
| `TERM` | Standard terminal type (`"dumb"` disables color/curses) | OS default | Controls ANSI color and interactive watch rendering. | None |
| `<webhook_env>`, `<signing.env>` | User-chosen `[A-Za-z_][A-Za-z0-9_]*` | None | Dynamically read at notification delivery when configured via `qexp notify`. | `qexp notify setup/set` |

*(Internal runner-injected variables such as `QEXP_PROGRESS_V3_PATH`, `QEXP_PROGRESS_INTERVAL_SECONDS`, `QEXP_PROGRESS_DETAIL`, and `QEXP_PROJECT_IO_SCAN_YIELD_REQUEST` are runtime internals, not user configuration knobs.)*

### 3.11 Implemented Fixed Spec Constants (`resolve_task_env()`)

- **`resolve_task_env()` Key Environment Variable Allowlist (15 keys total)** (`runtime/task_env.py`, frozen per submission in top-level `operation["task_env"]` alongside 64-hex `submitting_runtime_id`, `captured_present`, and `captured_unset`):
  - *Machine-Local Toolchain & Paths (8)*: `CONDA_DEFAULT_ENV`, `CONDA_PREFIX`, `CUDA_HOME`, `CUDA_PATH`, `LD_LIBRARY_PATH`, `PATH`, `PYTHONPATH`, `VIRTUAL_ENV` — replace agent values on same-machine execution (`--no-inherit-env` opts out; `PATH` is never popped to empty); keep executing machine's agent values on cross-machine spillover (`--inherit-local-env` opts in).
  - *Portable DL Runtime & Threading (7)*: `HF_ENDPOINT`, `HF_HUB_OFFLINE`, `MKL_NUM_THREADS`, `OMP_NUM_THREADS`, `TOKENIZERS_PARALLELISM`, `TRANSFORMERS_OFFLINE`, `WANDB_MODE` — replace agent values on same-machine runs; apply `captured_present` only on cross-machine runs.
  - *Explicit User Env (`-e`/`--env`, leading `KEY=VAL`, manifest `defaults.env` / `tasks[i].env`)*: any valid non-reserved key (including `PYTHONPATH`; `tasks[i].env.KEY: null` unsets `defaults.env.KEY`), always applied over captured and agent env.
  - *qexp-Owned Env (applied last, un-overridable)*: `CUDA_VISIBLE_DEVICES`, `QEXP_TASK_ID`, `QEXP_GROUP_NAME` (`""` if ungrouped), `QEXP_ATTEMPT_NUMBER`, `QEXP_PROGRESS_*`.
  - *Never Auto-Captured*: secrets (`*_API_KEY`, `*_TOKEN`, `*_SECRET`, `*_PASSWORD`, `AWS_*`), proxies (`*_PROXY`), `NCCL_*`, `TORCH_EXTENSIONS_DIR`, GPU isolation (`CUDA_VISIBLE_DEVICES`, `NVIDIA_VISIBLE_DEVICES`), `QEXP_*`, ephemeral session vars (`TMUX*`, `SSH_*`, `DISPLAY`, `XAUTHORITY`, `PWD`, `SHLVL`).

---

## 4. Planned Configuration Changes (Roadmap — Not Yet Implemented)

The following changes are approved in design pitches and will move into §3 upon implementation.

### 4.1 Planned Additions

| Field | Logical Scope & Storage | Type & Allowed Values | Default | Effect & Multi-Machine Visibility | Planned CLI Surface |
| --- | --- | --- | --- | --- | --- |
| L1 writer activation gate (`edit`) | **Project** (upgrade capability ledger under `<project>/.qexp/`) | One-way monotonic activation boolean | Inactive until advanced | Submit-side mixed-version safety gate blocking `TaskEditOperation` env edits until all bound machines are upgraded (`task_env_v1` is implemented in §3.6). | `qexp admin upgrade advance ...` (one-way admin gate, not a user tunable) |

### 4.2 Planned Removals

None currently planned (`tmux.enabled` and `<project>/.qexp/tmux-policy.json` were removed in `v1.5.0` alongside `libtmux`, `qexp attach`, and `--observer-attempt-id`; legacy persisted 1.4.x `tmux` files/fields remain read-tolerant at L1).

### 4.3 Planned Fixed Spec Constants (Explicitly Non-Configurable)

- **Live Progress Read-Time Precedence:** `Accepted Push (v3) > On-Demand Pull (running Attempt log tail ≤ 64 KiB) > "No report yet"`. Zero mode config, zero transport flags.

---

## 5. Compatibility & Governance

- Adding a new Machine config field MUST preserve `AGENT_CONFIG_VERSION = 1` (unknown keys are ignored by 1.4.x readers; document that a downgraded `agent config set` re-serializes known keys only).
- Adding or removing any persisted Project/Group config field MUST declare an operational compatibility level (**L0–L3**, default ceiling **L1**) per [Compatibility Governance](../../development/compatibility-governance.md).
- Every public `qexp` configuration command MUST document its scope, validation bounds, default value, and `applies_to` timing in this specification before release.
