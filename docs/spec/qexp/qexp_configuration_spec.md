---
doc_type: spec
status: active
updated_at: 2026-12-26
archived_at:
---

# qexp Configuration Specification

Status: Authoritative Format-7 configuration and environment-variable contract
Related specifications: [Product Spec](qexp_product_spec.md), [Runtime Spec](qexp_runtime_spec.md), [CLI Design](qexp_cli_design.md), [Live Progress](qexp_live_progress.md), [Compatibility Governance](../../development/compatibility-governance.md)

## 1. Purpose

This specification defines every configurable field and process environment variable in Format-7
`qexp`: its logical binding scope, physical storage location, type and allowed values, default,
behavioral effect, and modification surface, together with the normative rules deciding where new
knobs belong.

---

## 2. Scope Binding Rules (Normative)

Every configurable field in `qexp` MUST bind to exactly one primary scope according to **who reads
it, what physical or logical fact it describes, and whose consent it represents** ("The SSH Test":
*if a user SSHs into another machine enrolled in the same Project, should this setting follow them?*):

| Logical Scope | Physical Storage | Owned By / Shared Across | What Belongs Here | Canonical CLI Surface |
| --- | --- | --- | --- | --- |
| **Machine** | `<machine_runtime_root>/...` (default `~/.qqtools/qexp-machine`) | Single host; applies across all Projects bound to this `MachineRuntime` | Local hardware & VRAM noise floor, GPU/CPU budgets, daemon residency & diagnostics, Idle Job, per-Project enrollment toggle, private notification credentials/policies | `qexp agent config`, `qexp gpus`, `qexp cpus`, `qexp notify`, `qexp project enable/disable` |
| **Project** | `<project>/.qexp/project/...` (shared filesystem) | All machines enrolled in the Project | Protocol & correctness parameters every machine MUST agree on (lease/clock bounds, launch-handoff timeout, progress publish interval) and optional mount diagnostics (Class A evidence) | `qexp project config`, `qexp admin qualify-mount` |
| **Group** | `<project>/.qexp/groups/<group>/` | Single experiment sweep within a Project | Sweep-scoped dispatch state, Worker Set membership/roles/GPU caps, and sweep `observation_policy` (`live_progress_mode`) | `qexp group set`, `qexp group pause/resume`, `qexp group worker` |
| **Task** *(post-submission)* | `<project>/.qexp/tasks/<task_id>/` | Single Task | Post-submission unclaimed queue rank, pause state, placement eligibility, and dependency edges | `qexp task move`, `qexp task pause/resume`, `qexp task placement set`, `qexp task dependencies` |
| **User Context** | `<machine_runtime_root>/cli/saved-context.json` | Single OS user on current `MachineRuntime` | Low-precedence saved default Project pointer | `qexp use` |
| **Process Env** | Ephemeral OS environment | Single CLI invocation or agent process | Runtime root overrides, fallback GPU allowlist, Project/machine assertions, terminal rendering | `QEXP_*`, `NO_COLOR`, `TERM`, `COLUMNS`, `LC_*`/`LANG` |

### 2.1 Anti-Patterns (Normative Prohibitions)

1. **No generic `qexp config set`:** Every mutation command MUST name its scope explicitly (`agent config`, `project config`, `group set`, `notify`) so scope is unambiguous at the moment of change.
2. **No 2-layer `Project default + Machine override` for scheduler-local knobs:** One machine agent serves multiple Projects simultaneously. Machine-local hardware and etiquette settings (visible GPUs, CPU capacity, external VRAM thresholds) live exclusively at Machine scope (external VRAM settings are inspected via `qexp agent config show`).
3. **No secrets in shared `.qexp/` storage:** Webhook URLs, signing secrets, and API tokens MUST live only in owner-private `MachineRuntime` files (`0700`/`0600`) or environment variables referenced by name.
4. **CLI/Manifest-Only Options (MUST NOT become persisted config):**
   - Per-invocation viewer behavior: `--follow-retries` (`logs -f`/`show -w`), `-n/--tail` (`why`), `--format json`, `--watch`
   - Per-submission intent: `-e/--env`, `env:`, `--no-inherit-env`, `--inherit-local-env`, `--worker`, `--front`, `placement:`, `--workers`, `--only`, `--depends-on`, `--live-progress`/`--no-live-progress`
   - Fixed specification constants: `resolve_task_env()` curated 15-key submit allowlist and read-time Live Progress precedence (`Accepted Push > On-Demand Pull > No report yet`)

---

## 3. Format-7 Configurable Fields

### 3.1 Machine-Global Agent Config (`Machine`)

- **Storage:** `<machine_runtime_root>/config.json` (`schema_version: 2`, serialized by `LocalConfigLockRank.CONFIG = 20` at `locks/config.lock`)
- **Reset:** Not supported (`agent` section cannot be reset).

| Field | Type & Allowed Values | Default | Effect & Application Timing | View / Modify |
| --- | --- | --- | --- | --- |
| `name` *(payload `machine_name`)* | `str`, non-empty trimmed, valid `MachineName` | Required at init | Canonical logical machine name for all Project bindings on this `MachineRuntime`. Rename is blocked if any registered Project binding uses a different name. | View: `qexp agent config show`, `qexp agent name`<br>Modify: `qexp agent init --machine NAME`, `qexp agent name --set-to NAME`, `qexp agent config set --name NAME` |
| `agent_mode` | `str` in `{"daemon", "on_demand"}` | `"daemon"` | Agent residency policy (`on_demand` exits when idle). Cannot be set to `on_demand` while Idle Job is enabled. Reloaded and applied live by the running reactor during phase 1. | View: `qexp agent config show`<br>Modify: `qexp agent init --agent-mode MODE`, `qexp agent config set --agent-mode MODE` |
| `loop_interval_s` | `float`, finite `> 0.0` | `5.0` | Agent loop cadence in seconds (persisted API/JSON field; not exposed as a `qexp agent config set` flag). | View: `qexp agent config show` *(JSON)*<br>Modify: Python API / JSON only |
| `log_max_bytes` *(CLI `--log-max-size`)* | `int` bytes in `[65536, 1073741824]` (64 KiB – 1 GiB); CLI accepts bytes or `<int>(K\|M\|G\|KiB\|MiB\|GiB)` | `10485760` (`DEFAULT_LOG_MAX_BYTES`, 10 MiB) | Rotation trigger size for private agent diagnostic logs. Applies on next daemon launch (`new_agent_processes`). | View: `qexp agent config show`<br>Modify: `qexp agent config set --log-max-size SIZE` |
| `external_vram_threshold_mib` | `int >= 1` (MiB) | `1024` | Non-qexp VRAM usage below this threshold is ignored as host baseline noise. Excludes qexp reservations and Idle Job; sampled strictly outside `locks/local_admission.lock`. | View: `qexp agent config show`<br>Modify: `qexp agent config set --external-vram-threshold-mib N` |
| `external_vram_policy` | `str` in `{"prefer-clean", "skip-busy", "ignore"}` | `"prefer-clean"` | Scheduling behavior when unreserved GPUs exceed `external_vram_threshold_mib`: `prefer-clean` prefers clean GPUs; `skip-busy` skips busy GPUs during scheduling; `ignore` disables external VRAM checks. | View: `qexp agent config show`<br>Modify: `qexp agent config set --external-vram-policy {prefer-clean,skip-busy,ignore}` |

### 3.2 Machine-Local Idle Job Config (`Machine`)

- **Storage:** `<machine_runtime_root>/idle-job/config.json` (`schema_version: 2`, max 16 KiB; active ownership lease lives at `<machine_runtime_root>/preemptible-lease.json` under `LocalAdmissionLockRank.LOCAL_ADMISSION = 40`)
- **View:** `qexp agent config idle-job show`

| Field | Type & Allowed Values | Default | Effect | Modify / Reset |
| --- | --- | --- | --- | --- |
| `enabled` | `bool` (requires valid `command` and `agent_mode == "daemon"`) | `false` | Enables [Idle Job](../../guides/qexp-idle-job.md) when local CPU and GPU dispatch observes no training work. | `qexp agent config idle-job set --enabled\|--enable` / `--no-enabled\|--disable` |
| `command` | `str`, single-line UTF-8 ≤ 4,096 bytes, valid POSIX `shlex.split`, no shell operators (`\|`, `\|\|`, `&&`, `;`, `>`, `<`), no leading `KEY=VAL`, no `env -S`, no `CUDA_VISIBLE_DEVICES=` | `""` | Direct shell-free (`shell=False`) argv executed for the Idle Job. | `qexp agent config idle-job set --command CMD` |
| `gpu_ids` | `list[int]`, either exactly `[-1]` (`-1` selects highest eligible GPU ID at runtime) or 1–256 unique nonnegative ints (mixed negative lists and duplicates are invalid) | `[-1]` | GPU selector list resolved against effective visible GPU inventory. | `qexp agent config idle-job set --gpu-ids IDS` (comma-separated) |
| `idle_delay_seconds` | `float`, finite `>= 0` (CLI accepts float or `s/m/h/d`) | `60.0` | Required quiet interval before launch, including on machines without registered Projects. | `qexp agent config idle-job set --idle-delay DUR` |
| `stop_timeout_seconds` | `float`, finite `0 < x <= 300.0` (CLI accepts float or `s/m/h/d`) | `10.0` | Grace timeout before force-stopping the Idle Job upon preemption. | `qexp agent config idle-job set --stop-timeout DUR` |
| `working_directory` | `str \| null`, absolute path syntax validated at config time (directory availability checked at launch time) | `null` | Working directory for the Idle Job process (defaults to `<MachineRuntime>/idle-job/instances/<id>/` when `null`). | Modify: `--working-directory PATH`<br>Clear: `--working-directory ""` |

### 3.3 Machine-Local GPU & CPU Resource Policies (`Machine`)

CPU and GPU Tasks use separate admission budgets. A GPU reservation never consumes CPU-lane slots.
See [ADR-QEXP-0007](../../adr/qexp/0007-cpu-only-lane-isolation.md).

| Field | Storage | Type & Allowed Values | Default | Effect | View / Modify / Reset |
| --- | --- | --- | --- | --- | --- |
| `gpu_policy.mode` & `configured_gpu_ids` | `<machine_runtime_root>/gpu-policy.json` (`schema_version: 2`) | `mode`: `"auto"` \| `"explicit"`.<br>`configured_gpu_ids`: `null` (`auto`) or sorted unique non-negative `list[int]` (including `[]`) | `mode="auto"`, `configured_gpu_ids=null` | Machine-local GPU allowlist. Precedence: persisted `explicit` > `QEXP_VISIBLE_GPUS` > hardware discovery. Removing a reserved GPU drains it without killing running tasks. | View: `qexp gpus [--details]`<br>Modify: `qexp gpus <IDs>`, `qexp gpus none` (optional `--expected-revision N`)<br>Reset: `qexp gpus all [--expected-revision N]` |
| `cpu_lane.capacity` | `<machine_runtime_root>/cpu-policy.json` (`schema_version: 2`) | `int >= 0` (must be `>=` currently reserved CPU slots) | `1` | Machine-global logical CPU slot budget for CPU-lane (`--cpu`/`--cpus`) Tasks across all bound Projects (`0` disables CPU scheduling). | View: `qexp cpus [--details]`<br>Modify: `qexp cpus <N>`<br>Disable: `qexp cpus 0` |

### 3.4 Machine-Local Project Enrollment (`Machine`)

| Field | Storage | Type & Allowed Values | Default | Effect | View / Modify / Remove |
| --- | --- | --- | --- | --- | --- |
| `ProjectBinding.enabled` | `<machine_runtime_root>/projects-registry.json` (`schema_version: 2`, serialized by `LocalRegistryLockRank.REGISTRY = 30`) | `bool` | `true` (on register) | Controls new local claims and submission-triggered local activation. Disabling drains active work and preserves the binding for submission and preview. | View: `qexp project list [--details]`, `qexp admin binding [SELECTOR]`<br>Modify: `qexp project enable/disable [SELECTOR]`, `qexp up [PATH]`, `qexp down [PATH]`<br>Remove: `qexp project remove <SELECTOR>` |

Registration and binding validation enforce strict remote registration admission when enabling a binding (registration itself creates missing shared registrations or supersedes existing ones via `--adopt-existing`): only active shared registrations whose `machine_name`, `runtime_id`, and `registration_generation` match the local binding pass admission; missing, mismatched, or superseded remote registrations fail closed.

### 3.5 Notifications Policy & Credentials (`Machine`-Private; `global` + Per-`Project` Sparse Override)

- **Storage:** Owner-private (`0700`/`0600`) under `<machine_runtime_root>/notifications/` (serialized by `LocalNotificationPolicyLockRank.NOTIFICATION_POLICY = 70` at `notifications/policy.lock`):
  - `policy-global.json`
  - `policy-project-<project_id>.json`
  - `credentials/<credential_id>.json` (immutable staged Feishu webhook URL)
- **Precedence:** Sparse per-field inheritance: `project` override > `global` override > built-in defaults.
- **CLI Scope:** `--scope {global,project}` (defaults to `global` unless `-p/--project` is supplied).

| Field | Type & Allowed Values | Default | Effect | View / Modify / Reset |
| --- | --- | --- | --- | --- |
| `override.enabled` | `bool` | `false` | Enables/disables Feishu lifecycle notifications for the scope. | View: `qexp notify show`, `qexp project config show`<br>Modify: `qexp notify enable`, `qexp notify disable`, `qexp notify setup ...`<br>Reset: `qexp notify reset` |
| `override.destination` | `dict \| null`: `provider="feishu"`, `source` in `{"private_file","env"}`, `credential_id` (32 lowercase hex) or `webhook_env` (`[A-Za-z_][A-Za-z0-9_]*`), `signing` (`"unsigned"` or `{"env": NAME}`) | `null` | Feishu bot webhook and optional HMAC signing secret source (always redacted in `show`). | View: `qexp notify show`<br>Test: `qexp notify test`<br>Modify: `qexp notify setup (--webhook URL \| --webhook-stdin \| --webhook-env NAME) [--secret-env NAME \| --unsigned]`, `qexp notify set ...`<br>Reset: `qexp notify reset` |
| `override.timeout_seconds` | `int \| float`, finite in `[0.5, 30.0]` | `5` | HTTP timeout for webhook delivery. | View: `qexp notify show`<br>Modify: `qexp notify set --timeout SECONDS`<br>Reset: `qexp notify reset` |
| `override.events` (`--on`) | `"all" \| "failed" \| "group"` | `"all"` | Filters Task lifecycle notifications (`all`: all terminal notifications; `failed`: failed tasks only; `group`: one idempotent Group settlement summary when all Group members are terminal). | View: `qexp notify show`<br>Modify: `qexp notify setup --on ...`, `qexp notify set --on ...`<br>Reset: `qexp notify reset` |
| `override.include_failure_tail` | `bool` | `false` | Opts into attaching a bounded, markdown-sanitized failure Traceback or tail snippet to failed-task Feishu cards. | View: `qexp notify show`<br>Modify: `qexp notify setup --include-failure-tail \| --no-include-failure-tail`, `qexp notify set ...`<br>Reset: `qexp notify reset` |

### 3.6 Project Shared Configuration Policies (`Project`)

- **CLI:** `qexp project config {show,set,reset} <section>` (`lease`, `progress`, `launch-handoff`). All shared Project config files live under `<project>/.qexp/project/` (`schema_format: 7`, serialized by `SharedProjectConfigLockRank.PROJECT_CONFIG = 69` at `locks/project-config.lock`).

#### Section `lease` (`<project>/.qexp/project/lease-policy.json`, `applies_to: "new_claims"`)

*Constraint: Cannot be modified or reset while any active claim exists.*

| Field | Type & Constraints | Default | CLI Flag (`project config set lease`) |
| --- | --- | --- | --- |
| `ttl_seconds` | `int > 0`, `> renew_interval_seconds`, `> 2*max_clock_skew_seconds + renewal_commit_margin_seconds + retry_max_seconds` | `120` | `--ttl` |
| `renew_interval_seconds` | `float > 0`, `< ttl_seconds` | `10.0` | `--renew-interval` |
| `max_clock_skew_seconds` | `float >= 0` *(zero permitted for controlled environments; positive bound recommended in production)* | `1.0` | `--max-clock-skew` |
| `renewal_commit_margin_seconds` | `float >= 0` *(zero permitted for controlled environments; positive margin recommended in production)* | `5.0` | `--renewal-commit-margin` |
| `clock_observation_max_age_seconds` | `float > 0` | `30.0` | `--clock-observation-max-age` |
| `clock_provider_margin_seconds` | `float >= 0` *(zero permitted for controlled environments; positive margin recommended in production)* | `0.0` | `--clock-provider-margin` |
| `clock_provider_priority` | Non-empty unique subset of `{"chrony", "linux_adjtimex"}` | `["chrony", "linux_adjtimex"]` | `--clock-provider-priority` (comma-separated) |
| `retry_initial_seconds` | `float > 0`, `<= retry_max_seconds` | `0.25` | *(Python API / JSON only)* |
| `retry_max_seconds` | `float >= retry_initial_seconds` | `5.0` | *(Python API / JSON only)* |
| `retry_jitter_ratio` | `float` in `[0, 1]` | `0.20` | *(Python API / JSON only)* |
| `lease_loss_action` | `"isolate"` only | `"isolate"` | *(Python API / JSON only)* |

#### Sections `progress`, `launch-handoff`, and Class A Mount Qualification

| Section / Field | Storage | Type & Allowed Values | Default | Effect & Timing | View / Modify / Reset |
| --- | --- | --- | --- | --- | --- |
| `progress` (`enabled`, `live_progress_mode`, `sample_interval_seconds`, `max_payload_bytes`) | `<project>/.qexp/project/progress-policy.json` | `enabled: bool`; `live_progress_mode: {"auto", "disabled"}`; `sample_interval_seconds: int \| float`, finite `>= 1.0`; `max_payload_bytes: int` fixed at `8192` on writes (other values rejected with `unsupported_progress_payload_limit`); pre-existing configs retain read tolerance `[256, 16384]` and report `effective_max_payload_bytes: 8192` | `enabled=true`, `live_progress_mode="auto"`, `sample_interval_seconds=30.0`, `max_payload_bytes=8192` | Reporting cadence frozen into `QEXP_PROGRESS_INTERVAL_SECONDS` at launch (`new_launches`). Malformed or timed-out launch-time policy reads fail closed with no progress mailbox. | `qexp project config {show,reset} progress`; `qexp project config set progress --interval SECONDS` |
| `launch-handoff` (`handoff_timeout_seconds`, `max_handoff_timeout_seconds`) | `<project>/.qexp/project/launch-handoff-policy.json` | `int \| float`, finite in `[1.0, max_handoff_timeout_seconds]` (ceiling validated within `[1.0, 300.0]`, default ceiling `300.0`) | `30.0` | Runner launch handoff timeout frozen at shared launch authorization (`authorize_launch`) into authorized Attempts (`new_launches`). | `qexp project config {show,set,reset} launch-handoff [--timeout SECONDS]` |
| `mount_qualification` | `<project>/.qexp/project/mount-qualification.json` | Class A two-endpoint probe report (`qualification_mode: "two_endpoint"`, 2 distinct endpoints, all 5 `REQUIRED_CLASS_A_CHECKS` passing) | Absent | Diagnostic only. No effect on registration or scheduling. | `qexp admin qualify-mount --project PATH --mode two_endpoint --role {alpha,beta} --probe-run-id ID` |

### 3.7 Group-Scoped Configuration (`Group`)

Stored in the Group `VersionedCasCell` under `<project>/.qexp/groups/<group>/` (serialized by `SharedGroupLockRank.GROUP = 40`):

| Field | Type & Allowed Values | Default | Effect | View / Modify |
| --- | --- | --- | --- | --- |
| `observation_policy.live_progress_mode` | Writer: `{"off", "on"}`; persisted legacy reader also accepts `"auto"` and `"disabled"` (preserving the original serialized mode; both evaluate to effective `false`) | `"off"` (`effective_live_progress = false`) | Default live-progress detail opt-in for `new_submissions` in the Group. Explicit submission choices freeze in `PREPARED`; inheriting grouped submissions freeze authoritative Group policy under Rank `40` on `Group.pending_submission` and the `COMMITTED` manifest (`invocation > task > manifest defaults > Group default > false`, surviving finalization recovery and retries) and emit `QEXP_PROGRESS_DETAIL` (`"1"` / `"0"`). | View: `qexp group show <NAME> --progress`<br>Modify: `qexp group set <NAME> --live-progress\|--no-live-progress` |
| `dispatch_state` | `{"active", "paused"}` | `"active"` | Pauses or resumes dispatch of queued Tasks in the Group. | View: `qexp group show/list`<br>Modify: `qexp group pause/resume <NAME>` |
| `worker_set.<machine>.scheduling_role` | `{"primary", "borrow"}` | `"primary"` | Controls whether the worker claims primary Group work or only borrows spillover work. | View: `qexp group worker list <GROUP>`<br>Modify: `qexp group worker set <GROUP> <MACHINE> [--add] --role {primary,borrow}` |
| `worker_set.<machine>.gpu_limit_gpus` | `int >= 1` or `null` (`"unlimited"`) | `null` | Per-worker concurrent GPU cap for this Group. | Modify: `qexp group worker set <GROUP> <MACHINE> --gpu-limit-gpus {N,unlimited}` |
| `worker_set.<machine>.state` | `{"active", "draining", "removing"}` | `"active"` | Per-worker admission lifecycle in the Group. | Modify: `qexp group worker {drain,resume,remove} <GROUP> <MACHINE>` |

### 3.8 Task-Scoped Post-Submission Mutable Fields (`Task`)

- **Storage:** `<project>/.qexp/tasks/<task_id>/` (unclaimed queued Tasks only; serialized by shared `TASK` rank `50`)
- **Placement (`qexp task placement set <TASK_ID> (--group-pool | --worker MACHINE...)`):** `placement.mode` (`"group"` \| `"machines"`) and sorted unique `placement.machines` (`[]` when `mode == "group"`).
- **Queue ordering & pause (`qexp task move <TASK_ID> (--front | --back)`, `qexp task pause/resume <TASK_ID>`):** `scheduling.queue_rank` (monotonic signed integer), `scheduling.paused` (`bool`), and `scheduling.paused_at` (UTC timestamp or `null`).
- **Dependencies (`qexp task dependencies {show,replace,add,remove} <TASK_ID>`):** `depends_on_task_ids` (unclaimed queued/blocked Tasks only).

#### 3.8.1 Canonical YAML Manifest Placement Grammar (`app/commands/manifest.py`)

Batch submission manifests (`qexp run -f MANIFEST`) use a canonical `placement` mapping matching `TaskPlacement` and `qexp run --worker`:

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

- **Inheritance & overrides:** `tasks[i].placement` inherits from and overrides `defaults.placement`. CLI `--worker MACHINE` (repeatable) overrides manifest `placement` across all submitted Tasks to `{"mode": "machines", "machines": sorted(unique(workers))}`.
- **Omitted `placement` defaults:** Grouped manifests default to `{"mode": "group", "machines": []}`; ungrouped manifests default to `{"mode": "machines", "machines": [<submitting_machine>]}`.
- **`"current"` token:** Resolves to the verified submitting machine and is deduplicated and sorted canonically.
- **Mode constraints:** `mode: "group"` requires a grouped submission and forbids non-empty `machines`; `mode: "machines"` requires a non-empty `machines` list. Legacy placement keys (`home_machine`, `sharing`, `sharing_mode`, `fallback_machines`, `offer_after_seconds`) fail validation before Project mutation.

### 3.9 User Saved CLI Context & Project Discovery Precedence (`User Context`)

- **Storage:** `<machine_runtime_root>/cli/saved-context.json` (`shared_root`: canonical absolute path to `<project>/.qexp`).
- **View / Modify / Reset:** `qexp use [--show]` / `qexp use <PATH>` / `qexp use --clear`.
- **Ordinary Project discovery precedence:**
  1. Explicit `-p` / `--project PATH`
  2. `QEXP_SHARED_ROOT`
  3. `manifest_ancestor` (read-only upward `.qexp` discovery from `-f MANIFEST` parent directory; fails closed on malformed `.qexp`)
  4. `cwd_ancestor` (read-only `git`-style upward `.qexp` discovery from current working directory; fails closed on malformed `.qexp`)
  5. Saved context (`<machine_runtime_root>/cli/saved-context.json`)
  6. Sole enabled registered Project in `<machine_runtime_root>/projects-registry.json`

Implicit Project selection follows [qexp_cli_design.md §6.2](qexp_cli_design.md#62-human-output-rules): single-Project human `ps` and `ps --watch` (and other inline-header views) integrate the `Project:` line and source suffix on stdout once per visible frame; finite JSON and non-inline-header human views emit the notice on stderr; raw streams (`logs`, `-q`) never emit `Project:` on stdout; explicit `-p` commands suppress the notice.

### 3.10 Process Environment Variables (`Process Env`)

#### User-Facing Runtime & CLI Environment Variables

| Variable | Allowed Values | Default | Effect | CLI Equivalent / Override |
| --- | --- | --- | --- | --- |
| `QEXP_MACHINE_RUNTIME_ROOT` | Directory path (must not be a `.qexp` Project root) | `~/.qqtools/qexp-machine` | Overrides `MachineRuntime` root directory. Precedence: `--runtime-root` / `--machine-runtime-root` (equal aliases; differing normalized values fail parsing) > `QEXP_MACHINE_RUNTIME_ROOT` > default. | `--machine-runtime-root PATH` (alias `--runtime-root`) |
| `QEXP_VISIBLE_GPUS` | Comma-separated ASCII non-negative ints (`0,1`); malformed blocks GPU admission | Unset | Fallback GPU allowlist when `gpu-policy.json` is `auto`/absent. | Overridden by `qexp gpus <IDs\|none>` |
| `QEXP_SHARED_ROOT` | Project dir or `.qexp` path | Unset | Active Project selector (below `-p/--project`). | `-p/--project PATH` |
| `QEXP_MACHINE` | Logical machine name | Unset | Fail-closed local machine identity assertion on operational paths honoring `--expect-machine`. Conflicting CLI and env values fail before mutation. | `--expect-machine NAME` |
| `NO_COLOR` | Any non-empty string | Unset | Disables ANSI color output in human CLI views. | `--json` / `--format json` |
| `TERM` | Standard terminal type (`"dumb"` disables color/spinner; redirected `show --watch` and `TERM=dumb` use supported append-mode viewing, while explicit `--format`/`--json` remain invalid) | OS default | Controls ANSI color, spinner, and watch rendering mode. | None |
| `COLUMNS` | Positive integer | Terminal width (fallback `120`, clamped `>= 40`) | Overrides table/display wrapping width in CLI output. | None |
| `LC_ALL`, `LC_CTYPE`, `LANG` | Locale string | OS default | Fallback UTF-8 capability detection when stream `.encoding` is absent. | None |
| `HOME` | Directory path | OS default | Used for `~` expansion in runtime root resolution. | `--machine-runtime-root PATH` |
| `RANK`, `SLURM_PROCID`, `OMPI_COMM_WORLD_RANK` | Integer rank string | Unset | Checked by `qqtools.qexp.progress` to restrict progress reporting to canonical global rank `0`. | None |
| `<webhook_env>`, `<signing.env>` | User-chosen `[A-Za-z_][A-Za-z0-9_]*` | None | Dynamically read at notification delivery when configured via `qexp notify`. | `qexp notify setup/set` |

#### Internal Runner / SDK / Guardian Protocol Variables (Not User Config)

| Variable / Prefix | Producer → Consumer | Contract |
| --- | --- | --- |
| `QEXP_TASK_ID`, `QEXP_GROUP_NAME`, `QEXP_ATTEMPT_NUMBER` | `execution/env.py` → launched child process | Stale inherited values are stripped from `base_env`; verified values from `LaunchExecutionPayload` are injected on every launch (`QEXP_GROUP_NAME=""` when ungrouped). |
| `QEXP_PROGRESS_PATH` | `entry/runner.py` → `qqtools.qexp.progress` / `qpipeline` | Local mailbox path `<MachineRuntime>/evidence/<project_id>/<attempt_id>/progress.json` carrying wire `protocol_version = 3` JSON. Omitted (fail-closed) when `progress-policy.json` disables progress or fails to read/validate. |
| `QEXP_PROGRESS_INTERVAL_SECONDS` | `entry/runner.py` → `qqtools.qexp.progress` | Frozen reporting interval (default `30.0` seconds) resolved from `project/progress-policy.json`. |
| `QEXP_PROGRESS_DETAIL` | `entry/runner.py` → `qqtools.qexp.progress` / `qpipeline` | `"1"` or `"0"` from the Task's submission-frozen `live_progress` boolean, emitted whenever a progress mailbox is granted. |
| `QEXP_GUARDIAN_TARGET_*` | `execution/runner.py` → `execution/guardian.py` | Internal child-env transport fallback when a custom guardian command builder omits `--child-env-fd`. |
| `QEXP_*` (reserved prefix) | `kernel/models.py`, `project/task_env.py`, `execution/env.py` | Rejected in user-supplied `task_env` (`-e/--env` and manifest `env:`). `CUDA_VISIBLE_DEVICES` and `NVIDIA_VISIBLE_DEVICES` are likewise reserved (`CUDA_VISIBLE_DEVICES` is overwritten last by `qexp`; inherited `NVIDIA_VISIBLE_DEVICES` is preserved). |

### 3.11 Fixed Spec Constants (`resolve_task_env()` and Live Progress Precedence)

- **`resolve_task_env()` Curated 15-Key Submit Allowlist** (`execution/env.py`, captured at submit time alongside `submitting_runtime_id`, `captured_present`, and `captured_unset`):
  - *Machine-Local Toolchain & Paths (8):* `CONDA_DEFAULT_ENV`, `CONDA_PREFIX`, `CUDA_HOME`, `CUDA_PATH`, `LD_LIBRARY_PATH`, `PATH`, `PYTHONPATH`, `VIRTUAL_ENV` — under `auto`, replace executing-agent values on same-runtime execution (`PATH` is never popped to empty) and drop foreign toolchain keys on cross-runtime spillover so the executing agent's toolchain remains intact; `--inherit-local-env` (`inherit_mode="local"`) forces applying the submitter's captured curated `TOOLCHAIN_ENV_KEYS` (and `PORTABLE_ENV_KEYS`, plus `captured_unset` except `PATH`) even across runtimes; `--no-inherit-env` (`inherit_mode="none"`) skips submitter capture so the executing agent environment remains the base.
  - *Portable DL Runtime & Threading (7):* `HF_ENDPOINT`, `HF_HUB_OFFLINE`, `MKL_NUM_THREADS`, `OMP_NUM_THREADS`, `TOKENIZERS_PARALLELISM`, `TRANSFORMERS_OFFLINE`, `WANDB_MODE` — under `auto`, replace agent values on same-runtime runs and apply `captured_present` on cross-host spillover.
  - *Explicit User Env (`-e`/`--env`, manifest `defaults.env` / `tasks[i].env`):* any valid non-reserved, non-sensitive key (`tasks[i].env.KEY: null` unsets `defaults.env.KEY`), always applied over captured and agent env. Sensitive credential-like keys are additionally rejected with `sensitive_env_key`.
  - *qexp-Owned Env (applied last, un-overridable):* `CUDA_VISIBLE_DEVICES`, `QEXP_TASK_ID`, `QEXP_GROUP_NAME`, `QEXP_ATTEMPT_NUMBER`, `QEXP_PROGRESS_*`.
  - *Never Auto-Captured:* secrets (`*_API_KEY`, `*_TOKEN`, `*_SECRET`, `*_PASSWORD`, `AWS_*`), proxies (`*_PROXY`), `NCCL_*`, `TORCH_EXTENSIONS_DIR`, `CUDA_VISIBLE_DEVICES`, `NVIDIA_VISIBLE_DEVICES`, `QEXP_*`, ephemeral session vars (`TMUX*`, `SSH_*`, `DISPLAY`, `XAUTHORITY`, `PWD`, `SHLVL`).
- **Live Progress Read-Time Precedence:** `Accepted Push (wire v3) > On-Demand Pull (running Attempt log tail ≤ 64 KiB) > "No report yet"`. Not user-configurable.

---

## 4. Compatibility & Governance

- Adding or changing any persisted Project, Group, Task, or Machine config field MUST declare an operational compatibility level (**L0–L3**, default ceiling **L1**) per [Compatibility Governance](../../development/compatibility-governance.md).
- Temporary compatibility shims MUST be registered in [compatibility-registry.toml](../compatibility-registry.toml) before integration.
- Every public `qexp` configuration command MUST document its scope, storage path, validation bounds, default value, and `applies_to` timing in this specification before release.
