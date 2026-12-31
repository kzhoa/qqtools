# qexp CLI Design Specification

Status: Normative (Format-7 single-canonical-command surface)
Authority: This specification owns *how* the `qexp` command surface is shaped, evaluated, and
changed—including story-line evaluation, concept tiers, Everyday/Management/Admin surface rules,
option and target grammar, human-output rules, help contracts, and conformance tests.
[qexp_product_spec.md](qexp_product_spec.md) continues to own *what* each command does
(semantics, state transitions, and safety invariants), and
[qexp_runtime_spec.md](qexp_runtime_spec.md) continues to own persistence and runtime protocols.

---

## 0. Why This Specification Exists

`qexp`'s CLI evolved in three passes that each answered a different question without being
reconciled into one contract:

| Pass | Question it answered | Historical location | What it left open |
| --- | --- | --- | --- |
| 1. Story lines | "Can a user go from a fresh machine to a running Project?" | Product spec *Protected workflows* (`agent init -> project init -> project register -> agent start/run`) and §11 *Typical User Scenarios* | Covered setup and submission only. Observation, diagnosis, recovery, configuration, and scripting had no story lines. Steps listed commands without specifying what the user sees or decides. |
| 2. Resource/action rule | "How are commands named?" | Product spec §16: *"Create work with `run`; operate an existing object with resource then action."* | Did not govern option grammar, target selectors, human output, or help formatting. |
| 3. Single canonical surface | "How do daily and management commands stay cohesive?" | `v1.4.3` surface simplification: flat Everyday verbs (`ps/run/logs/show/why/...`) alongside Management (`project/task/group/machine/agent`) and Admin (`admin`) | Eliminates Porcelain/Plumbing mirrors so each operation has one canonical spelling. |

This specification keeps all three ideas and assigns each a clear role:

- **Story lines** are the primary evaluation method (§2). A command surface is judged by whether
  its story lines are short, guided, and low-concept.
- **The resource/action rule** governs Management commands (§4.2).
- **Everyday commands** (§4.1) provide flat daily verbs; **Admin commands** (§4.3) provide single-word maintenance and recovery actions.
- **One grammar** (§5), **one output contract** (§6), and **one help contract** (§7) apply across
  tiers.
- **Conformance is enforced by automated tests** (§9), not review memory.

---

## 1. Principles

1. **Story first.** Every command and option exists because a story line requires it. Changes
   that cannot name the story-line step they improve are out of scope.
2. **Guided, not memorized.** After every successful or failed step, human output provides one or
   two plausible next commands that are copy-pasteable as printed.
3. **Small concept budget.** Daily stories use only Tier-1 concepts (§3). Internal concepts
   appear only in Management/Admin output, `--details`, or JSON.
4. **One concept, one spelling.** Every operation has one canonical command spelling. A concept
   uses the same command word, option name, value syntax, and target syntax across the surface.
5. **Ergonomics and safety together.** Everyday commands select ergonomic defaults, accept
   friendlier targets, and render for humans while preserving full scripting, JSON, error-envelope,
   and safety capabilities.
6. **Machine contracts are sacred; human output is designed.** JSON payloads, exit codes, and
   raw stdout byte streams are stable contracts. Human output follows §6 and is snapshot-tested,
   while remaining free to improve within those rules.
7. **Safe by construction.** Mutations retain frozen IDs, revision checks, and
   structured batch outcomes (`applied`/`skipped`/`conflict`/`not_found`/`failed`). Friendlier syntax never weakens safety guards.

---

## 2. Story Lines: The Evaluation Method

### 2.1 Story Line Format

Each story line is an ordered sequence of steps. Every step records:

| Field | Meaning |
| --- | --- |
| Actor and situation | Who, on which machine, knowing what |
| Intent | What the user wants at this moment, in user words |
| Command | The exact command the user types |
| Sees | Key lines of human output, including any `Next:` hint |
| Decides | What the user must choose next and which output line informs that choice |
| Failure branch | The most likely failure at this step, its message, and its next action |

### 2.2 Story Line Metrics

Every story line is evaluated against these targets:

| Metric | Target |
| --- | --- |
| Steps from intent to outcome | Minimal; every mandatory step is justified |
| Commands not suggested by the previous step's output | 0 after the first command |
| Concepts introduced beyond Tier 1 (§3) | 0 for daily stories |
| Tiers crossed | Daily stories stay in Porcelain; crossing into Plumbing must be suggested by output |
| Required flags a newcomer cannot guess | 0, or printed by the previous step |
| Printed hints that fail when pasted | 0 |

### 2.3 Story Line Catalog

| ID | Story | Tier | Status |
| --- | --- | --- | --- |
| S1 | Fresh machine, first Project: init -> create Project -> enroll -> submit -> observe running | Porcelain + setup | Normative (§2.4) |
| S2 | Second machine joins an existing shared Project | Porcelain + setup | Normative (§2.4.1) |
| S3 | Daily loop: submit -> inspect -> read logs -> diagnose failure -> retry | Porcelain | Normative (§2.5) |
| S3b | Inspect per-machine GPU occupancy, waiting order, and why a Task is waiting with `qexp queue` (or live `qexp queue --watch`) | Porcelain | Normative |
| S4 | Parameter sweep: submit manifest as Group, watch progress, cancel subset, add controls | Porcelain | Planned (behavior in product spec §11.2, §11.5) |
| S5 | Pool capacity across workers: group-pool or multi-worker placement, idle workers pick up queued work | Porcelain + Plumbing | Planned (behavior in product spec §11.3, §11.4) |
| S6 | Tune this machine: visible GPUs, CPU slots, idle job, agent mode | Porcelain + Plumbing | Planned |
| S7 | Notifications: configure once, test, override per Project | Porcelain | Planned |
| S8 | Something is wrong: Task stuck queued, agent stopped/stale, snapshot overdue; diagnose and recover | Porcelain -> Plumbing | Normative (§2.6) |
| S8b | Join or restore a Project through its directory or symlink with `qexp up [PATH]`. Confirm the named local binding and wait for that Project to become ready. | Porcelain | Normative |
| S8c | Use `qexp down [PATH]` to disable new work. Observe draining with `ps` and use `down --wait --stop-agent` to finish maintenance when all local Projects are disabled and drained. | Porcelain | Normative |
| S9 | Machine lost: take over Project, recover Tasks | Admin | Covered by [qexp-project-recovery.md](../../guides/qexp-project-recovery.md) |
| S10 | Upgrade qexp across machines | Admin | Covered by [qexp_upgrade_guide.md](qexp_upgrade_guide.md) |
| S11 | Scripting: CI or notebook submits, waits, and parses JSON | Plumbing (JSON) | Planned |

---

### 2.4 Story Line S1: Fresh Machine to First Observed Task

**Protected workflows (updated for v1.4.3):**
- `qexp agent init --machine NAME -> qexp project init -> qexp project register -> qexp agent start`
- `qexp agent init --machine NAME -> qexp project init -> qexp project register -> qexp run -- <command> -> qexp ps / qexp show @last / qexp logs @last`.

**Actor and situation:** A researcher on a fresh Linux host `g3` with `qexp` installed and a
shared directory `/shared/proj` (not yet initialized).

#### Step 1: Initialize the local machine
- **Intent:** Give this machine a name so `qexp` can schedule on it.
- **Command:** `qexp agent init --machine g3`
- **Target Sees:**
  - Confirmation of machine name `g3` and agent mode (`daemon`).
  - Clear note that no Project is registered and no agent is started yet.
  - A `Next:` command to initialize the current directory, or register an already discovered Project.
- **Decides:** Whether to create a new Project or enroll an existing one.
- **Failure branch:** Machine already initialized -> prints clear message that identity exists and suggests keeping it or replacing explicitly with `--yes` (never silently overwrites).
- **Observed baseline gap (historical S1 baseline, resolved):** Earlier output exposed `MachineRuntime root:` (Tier 3) and printed `--machine-runtime-root ...` in the hint even when using the default runtime; initialization now gates runtime details behind `--details`.

#### Step 2: Create the shared Project
- **Intent:** Initialize `/shared/proj` as a shared `qexp` Project.
- **Command:** `qexp project init /shared/proj`
- **Target Sees:**
  - Confirmation that Project `proj` was initialized at `/shared/proj`.
  - `Next: qexp project register /shared/proj`
- **Decides:** Run the printed registration command.
- **Failure branch:** Path is unreadable or already malformed -> prints path and cause, suggests fixing permissions or inspecting with `qexp admin check`.

#### Step 3: Enroll the Project on this machine
- **Intent:** Let `g3` run Tasks for `/shared/proj`.
- **Command:** `qexp project register /shared/proj`
- **Target Sees:**
  - One-line summary confirming `/shared/proj` is registered on `g3`.
  - A `Next:` command to view the registered Project with `ps`.
- **Decides:** `cd` into `/shared/proj` (or save default context with `qexp use /shared/proj`) and submit the first command.
- **Failure branch:** Name conflict or uninitialized Project -> prints cause and suggests `project init` or choosing another machine name.

#### Step 4: Submit the first Task
- **Intent:** Run a command in `/shared/proj` (after `cd /shared/proj`).
- **Command:** `qexp run -- python train.py`
- **Target Sees:**
  - Single confirmation line with full Task ID, derived name, resource request, and machine (`g3`).
  - `Next: qexp ps`
  - `Next: qexp logs c5zxbmxv5h0m -f`
- **Decides:** Watch overall status (`ps`) or follow logs (`logs -f`).
- **Failure branch:** Local agent fails to start -> clearly states the Task **is submitted** (do not resubmit), states the failure cause in Tier-1/2 terms, and prints separate commands to start the agent and inspect the saved Task.
- Human output gives the cause and a scoped recovery command. The prepared operation and retry key remain available to scripting clients.

#### Step 5: Observe the Task running
- **Intent:** Verify the Task actually started and see its output.
- **Command:** `qexp ps` (followed by `qexp logs @last -f` or `qexp show @last`)
- **Target Sees:**
  - Single `Project:` header (not duplicated on stdout and stderr), machine/agent state, GPU/CPU occupancy, accurate active summary, and the running Task row with a copyable ID.
- **Decides:** Leave it running, stream logs with `qexp logs @last -f`, or inspect details with `qexp show @last`.
- **Failure branch:** Run outside `/shared/proj` with no higher-precedence selector (no `-p`, `QEXP_SHARED_ROOT`, ancestor `.qexp`, or saved `use` context) and either absent or ambiguous enabled registered bindings (when exactly one enabled binding exists, resolution succeeds via `sole_registered`) -> fails with `no_project_configured` (no enabled Project registered) or `ambiguous_project` (multiple enabled bindings without explicit selection) and explains how to pass `--project`, set `QEXP_SHARED_ROOT`, or run `qexp use`.

**S1 Metrics (historical baseline vs. target):**
- Mandatory steps: 5 (init, project init, project register, run, ps) — justified by separation of machine identity, shared truth, and local enrollment.
- Unsuggested commands after Step 1: 2 in the initial baseline (Steps 3 and 4) -> target 0.
- Tier-3 concepts exposed: 5 in the initial baseline (`MachineRuntime`, `Project ID`, `Shared root`, `operation_id`, `idempotency_key`) -> target 0 on the happy path.
- Tiers crossed: 1 in the initial baseline (`submit` in README/protected chain; `task show` in hints; submission hints now use `show`) -> target 0 (stays in Porcelain + setup).

---

### 2.4.1 Story Line S2: Join an Existing Project

A researcher on a second machine has the mounted Project at `/shared/proj`.

| Intent | Command | Sees and decides | Failure branch |
| --- | --- | --- | --- |
| Identify this machine | `qexp agent init --machine g4` | The machine name and enrollment guidance. Select the existing Project. | An existing identity requires explicit replacement confirmation. |
| Enroll this machine | `qexp project register /shared/proj` | Registration result and a command to inspect the Project. | Resolve conflicting registrations. No mount probe is required. |
| Observe shared work | `qexp ps -p /shared/proj` | Shared phase counts, active Tasks and recent failures (last 24h when active work exists; older historical failures remain in the settled footer count). Select a Task by its displayed ID. | An unavailable index reports partial observation. |

The dashboard acceptance stories exercise fresh setup (§2.4), failure and retry (§2.5),
and operational triage (§2.6), respectively.

### 2.5 Story Line S3: Daily Loop (Submit, Watch, Logs, Failure, Retry)

**Actor and situation:** A researcher inside an enrolled Project directory `/shared/proj` with an
active local agent on `g3`.

#### Step 1: Submit work
- **Intent:** Launch a training run with a recognizable name.
- **Command:** `qexp run --gpus 2 -n "mix-c s233" -- python train.py -c mix_c.yaml`
- **Target Sees:**
  - `Submitted <task_id>  (mix-c s233 · 2 GPU · g3)`
  - `Next: qexp ps`
  - `Next: qexp logs c5zxbmxv5h0m -f`
- **Decides:** Follow logs or check queue overview.
- **Failure branch:** Invalid resource spec or syntax -> exit 2 with concise cause and example.

#### Step 2: Check active work
- **Intent:** See what is running and queued right now (even with 50+ completed or older failed historical Tasks).
- **Command:** `qexp ps`
- **Target Sees:**
  - Single Project header, GPU/CPU occupancy, observation-revision phase counts (preserving exact historical `phase_counts["failed"]` in footer/JSON), Active Tasks plus up to 5 newest failed Tasks within the 24-hour window with full, copyable IDs, and a dimmed settled footer retaining older historical failure counts (`qexp history`). On an idle Project (`active_count == 0`), a single merged `recent_terminal_sample` shows up to 5 newest terminal Tasks across `succeeded`/`failed`/`cancelled` while suppressing stale `why`/`retry` failure hints when idle, unverified, or older than 24h (`ps --watch` refreshes the cutoff per tick).
- **Decides:** Pick a Task to inspect (`show`/`logs`) or diagnose (`why`).
- **Failure branch:** Index rebuilding -> shows explicit `(partial)` indicator without inventing zero counts.

#### Step 3: Stream or inspect logs
- **Intent:** Check training output or pipe it to `grep`.
- **Command:** `qexp logs @last -n 50` (or `qexp logs @last -f`)
- **Target Sees:**
  - Raw application log bytes on stdout; no `Project:` line injected into stdout.
- **Decides:** Continue waiting, cancel, or diagnose a crash.
- **Failure branch:** No Attempt started yet -> stderr states Task has not started yet and prints `Next: qexp why <task_id>` (omitting `--project` when cwd resolves to the same Project).

#### Step 4: Diagnose a failed Task
- **Intent:** Understand why the Task failed.
- **Command:** `qexp why @last`
- **Target Sees:**
  - Full Task ID and name, `failed` state with exit code, machine, attempt number, elapsed time, truncated one-line command, and the last N lines of log.
  - `Next: qexp logs c5zxbmxv5h0m --tail 100`
  - `Next: qexp retry c5zxbmxv5h0m`
- **Decides:** Fix code/config and retry, or inspect more logs.
- **Failure branch:** With a missing log, show the recorded exit code and identify the unavailable log. Offer `show --details` and `retry` on separate lines with the failed Task ID.

#### Step 5: Retry the failed Task
- **Intent:** Re-run the Task after fixing the issue.
- **Command:** `qexp retry @last`
- **Target Sees:**
  - Single-target ordinary `retry` executes immediately without interrupting the operator (multi-target batches `>1` still prompt on TTY or require `--yes` non-interactively; superseding retry `--supersede-attempt` requires confirmation or `--yes` and warns about duplicate external execution), then prints a one-line outcome summary (`applied` / `skipped` / `conflict` / `not_found` / `failed`) and copyable Task ID.
  - `Next: qexp logs c5zxbmxv5h0m -f`
  - `Next: qexp ps`
- **Decides:** Watch the new Attempt.
- **Failure branch:** Task is not in a retryable state -> reports `status="conflict"` (`task_not_retryable`), exit 1, and suggests `qexp show <task_id>` (or `qexp clone <task_id>` when cancelled).

**S3 Metrics (target):** 5 steps, 0 unsuggested commands, 0 Tier-3 concepts, 0 tier crossings, 0 failing hints.

---

### 2.6 Story Line S8: Something Is Wrong (Stuck Task, Stopped Agent, Stale Snapshot)

**Actor and situation:** A researcher submitted Tasks, but `qexp ps` shows them staying `queued`
or `blocked`.

#### Step 1: Spot the symptom
- **Intent:** Check why nothing is making progress.
- **Command:** `qexp ps`
- **Target Sees:**
  - Header shows agent state (`agent stopped` or `agent active`) and GPU/CPU usage.
  - Queued/blocked rows show concise reason (`waiting on <full-task-id>`, `ready (waiting for capacity)`, or `agent stopped`).
- **Decides:** If a specific Task is stuck, run `qexp why <id>`; if the whole Project/agent looks unhealthy, run `qexp project status`.
- **Failure branch:** Project not found from cwd -> prints Project selection error and `Next: qexp use <path>`.

#### Step 2: Diagnose a stuck Task
- **Intent:** Find out why a specific Task has not launched.
- **Command:** `qexp why <id>`
- **Target Sees:**
  - Full Task ID, state (`queued`/`blocked`), explicit blocking reason, and upstream dependency states (if any).
  - When the agent or capacity blocks dispatch, print `Next: qexp project status` followed on a separate line by `Next: qexp show c5zxbmxv5h0m --details`.
- **Decides:** Wait for upstream dependency, adjust machine resources (`gpus`/`cpus`), or inspect Project/agent health (`project status`).
- **Failure branch:** Target ambiguous -> interactive TTY picker or clear disambiguation list (exit 2).

#### Step 3: Check Project and local agent health
- **Intent:** See whether the local agent is running, healthy, and seeing this Project.
- **Command:** `qexp project status`
- **Target Sees:**
  - Single Project header with binding status, agent health (heartbeat + snapshot freshness), and deduplicated numbered findings (no duplicate overdue block and no raw hashes by default).
  - `Next:` tailored to the finding (e.g., `qexp agent start` if stopped, `qexp agent status --details` if snapshot is overdue).
- **Decides:** Start/restart the agent, or drill into agent diagnostics (`--details` / Management).
- **Failure branch:** Machine identity missing or damaged -> directs user to `qexp agent init --machine NAME` (if fresh) or `qexp admin check --identity` (if damaged).

#### Step 4: Remediate and verify
- **Intent:** Restore scheduling and confirm Tasks begin running.
- **Command:** The `Next:` command from Step 3 (e.g., `qexp agent start` or `qexp gpus 0,1`), followed by `qexp ps`.
- **Target Sees:**
  - Confirmation that the agent is ready (or GPUs updated), then `qexp ps` shows Tasks moving to `running`.
- **Decides:** Return to S3 (daily loop), or escalate to `qexp project status --details` / `qexp agent diagnostics active` if findings persist.
- **Failure branch:** Agent fails to reach readiness within timeout -> non-destructive timeout with per-Project reason and `Next: qexp agent status --details`.

**S8 Metrics (target):** 3–4 steps, 0 unsuggested commands, Tier-3 concepts deferred until `--details` or Plumbing escalation, 0 failing hints.

---

### S8b. Restore or join a Project

Run `qexp up [PATH]` from the Project or supply its directory, symlink, registered ID or unique local basename. On a fresh runtime, `--machine NAME` chooses the Project registration name. Up previews changes before interactive confirmation. A script can replay the scoped `--yes` command shown in the error. Adopting another runtime's inactive registration requires explicit authorization. A write-eligible foreign registration retains its owner.

An unreachable enabled sibling is reported separately during `up`. A healthy selected Project can continue dispatching tasks. Machine Idle Job follows ordinary local training dispatch. An unreachable sibling alone does not prevent it from running.

### S8c. Drain for maintenance

`qexp down [PATH]` closes admission. While local work is draining, `ps` shows the binding as draining. Use `down --wait --stop-agent` to wait for existing work and recovery evidence to settle. Stopping requires every local Project to be disabled and the machine-wide drain to complete.

`qexp status` answers “Can this machine accept new tasks?” Restoring this
Everyday verb intentionally revises the v1.4.3 simplification. It is not an alias:
`qexp project status` inspects one Project in depth, while `qexp agent status`
inspects the agent process and runtime.

- `status` uses local evidence only, including with `--details`, `--json` and
  `--check`. The machine remains the default target even inside a Project.
  A recognized current Project adds a second verdict. Use `-p PATH` to target it.
  Relative paths start at the physical working directory. Match the deepest
  unique registered directory lexically; never probe the shared path for aliases.
- `doctor` is read-only by default. It diagnoses the machine and, when recognized,
  the current Project. `doctor -p PATH` (also `doctor PATH`) can inspect shared
  maintenance records. Check external lock ownership on the holding node.
  Neither command inherits `qexp use` or `QEXP_SHARED_ROOT`. An invalid explicit
  target or failed `--expect-machine` assertion never falls back to another target.
- A completed `status` query exits 0. `status --check` exits 0 only for ready
  intake without required intervention in scope; otherwise it exits 1. A blocked
  `doctor` exits 1; clean maintenance can exit 0 even without enabled Projects.
  `--json` does not change exit behavior. Usage and operational errors remain distinct.
- `status --json` has `kind: status`, `scope: machine|project`, a machine assessment
  at the top level and an optional `project` assessment. `check` is null unless
  requested, then contains `passed`, `reason`, and `scope` for the selected scope
  (`--details` never changes JSON). Assessments
  separate `intake` (ready, degraded, blocked, starting, unknown, inactive) from
  `recovery` and `requires_action`. `projects` and `issues` supply the breakdown;
  an unknown roster is not an empty roster (`roster_known: false`). Top-level
  `capabilities.idle_job` (`disabled`, `healthy`, `degraded`, `blocked`, `unknown`)
  reports read-only Idle Job health without affecting `intake`, `requires_action`,
  `issues`, or `--check` exit codes. Human `status` is quiet when `disabled`,
  renders a compact phase line below the regular context line when `healthy`
  (e.g., `Idle job running (GPU 7)`, `Idle job stopping`, `Idle job preparing`,
  or `Idle job waiting`), and surfaces translated Tier-1/2 guidance
  (plus a training-admission warning when `training_admission_impact: "may_block"`
  and a `Next:` command) when unhealthy; compact `-p` project scope and `--check`
  surface unhealthy capability warnings only when `training_admission_impact: "may_block"`
  applies, and top-level `next_action` promotes capability remediation only when
  `--check` is not requested and the selected target is `ready` or `inactive`
  without required intake action.
- Machine-only `doctor --json` uses `kind: machine_doctor`, `scope: machine`,
  the machine assessment, diagnostic `status` and `repair`. With a Project it
  retains the Project Doctor fields and adds `kind: project_doctor`, `scope: project`,
  and shell-quoted `optional_actions` (on an already-disabled Project using its exact
  registered absolute path: incomplete census, backpressure, held reservations, or
  outstanding drain/cleanup produce a `drain_disabled_project` suggestion, whereas
  positive safety proofs gate `remove_disabled_project`).
  Both doctor variants include `capabilities.idle_job` as separate machine context in JSON
  and render unhealthy capability sections without adding capability findings to
  `issues`, Project `findings`, `doctor --fix` repair selection, or exit codes.
  `doctor --fix` requires an interactive terminal. `-y` can skip confirmation
  only for an authorized repair confined to an explicitly selected Project.
  It cannot select a target or authorize a machine-wide repair.

These commands use existing registration, reservation and recovery records. The initial Format-7 transition is an owner-approved L3 cutover (no mixed-version active window; see [qexp_upgrade_guide.md](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3)). Subsequent Format-7 protocol changes resume the normal L1 compatibility ceiling.

## 3. Concept Tiers

| Tier | Concepts | Allowed in |
| --- | --- | --- |
| 1 (daily) | Project, Task, Group, machine, agent, GPU, CPU slot, log, progress | All human output |
| 2 (operator) | placement (group pool / machine set), queue rank, paused Task, worker, dependency, Attempt, drain, idle job, notification scope | Porcelain when the user opted in, plus Plumbing |
| 3 (internal) | MachineRuntime, runtime ID, binding, registration generation, revision, fencing token, lease, lane, snapshot, `ready` CoW projection, `ScopeFence`, rank authority, Submission Operation, idempotency key | Plumbing/Admin human output, `--details`, JSON, or error diagnostics accompanied by a `Next:` action |

Rules:
- Porcelain default human output uses Tier 1, plus Tier 2 when the command directly addresses a
  Tier-2 concept.
- Tier-3 terms in Porcelain default human output are a conformance failure unless they appear
  inside an error diagnostic that also prints a `Next:` action.
- Help text for Porcelain commands uses Tier-1/2 vocabulary.

---

## 4. Surface Structure

### 4.1 Everyday Commands

- **Purpose:** Daily stories (S1, S3, S3b, S4, S6, S7, S8, S8b, S8c) and scripting. Flat verbs (20):
  `ps` (`--watch`), `queue` (`--watch`), `history`, `run`, `clone`, `show`, `why`, `logs`, `cancel`, `retry`, `wait`,
  `gpus`, `cpus`, `notify`, `use`, `completion`, `up`, `down`, `status`, `doctor`. (`__complete` is a hidden `OutputMode.RAW`, `CommandAudience.DEBUG` leaf backing shell tab completion.)
- **Capabilities:** Each everyday command carries both human-friendly defaults/targets and the full
  machine-contract options (such as `run` / `clone` `--worker` (repeatable), `--front`, `--workers`, and `--idempotency-key`; `clone --name` / `--unset-env` / `--no-group`; `queue --worker` / `--group` / `--watch` / `--details`; `cancel --supersede-attempt`; `retry --quiet` / `--supersede-attempt`;
  `wait --json`; `gpus --expected-revision`; and `notify set`/`reset`). Legacy `cursor_v1` placement flags (`--home-machine`, `--sharing`, `--offer-after`, `--fallback-machines`, `--fallback-group`) are retired.
- **Stability:** Command names, option names, JSON payloads, exit codes, and stdout byte streams
  are stable. Human wording follows §6.

### 4.2 Management Commands

- **Purpose:** Resource-scoped setup, inspection, and batch/topology operations (5 resource nouns):
  - `project`: `init`, `register`, `list`, `status`, `config <show|set|reset>`, `enable`, `disable`, `drain`, `remove`
  - `agent`: `init`, `start`, `stop`, `restart`, `status`, `run`, `name`, `config <show|set|idle-job>`, `reservations`, `diagnostics <active|history|repair>`
  - `task`: `list` (`--view {default,progress,placement,overall}`, `--fields` drawn from the canonical 25-field `TASK_LIST_FIELDS` in `app/cli/parser.py` with generated `--fields` help and directly re-executable pagination continuation preserving `--view`/`--fields`/filters/`--page-size` using `--flag=<value>` for leading-hyphen values while the cursor stays presentation-independent; JSON includes `stop_reason`), `move` (`--front|--back`), `pause`, `resume`, `expedite` (`[--clear] [--dry-run]`), `placement set` (`--group-pool|--worker`), `gather <TASK_ID> --worker <MACHINE>` (`--dry-run`, `--format {human,json}`), `ungather <TASK_ID>` (`--dry-run`, `--format {human,json}`), `dependencies <show|replace|add|remove>` (there is no `qexp run --gather`)
  - `group`: `create` (`[--priority {low,normal,high}]`), `list`, `show`, `set` (`[--live-progress|--no-live-progress] [--priority {low,normal,high}]`), `pause`, `resume`, `retry`, `cancel`, `wake`, `worker <list|set|drain|resume|remove>` (no 7-day Group auto-eviction: all published Groups remain visible)
  - `machine`: `list`, `show`
- **Naming rule (retained from product spec §16):** Create work with `run`; operate an existing
  object with `<resource> <action>` (or an Everyday verb).
- **Human output:** A uniform renderer for result objects (key/value and tables) following §6.
  Bespoke hand-written layouts are reserved for commands in a story line.

### 4.3 Admin Commands

- **Purpose:** Recovery, qualification, repair, and maintenance (S9, S10). Lives under
  `admin` with single-word subcommands (plus multi-action `admin upgrade`):
  - Read-only nouns: `check`, `binding`, `ready`, `operation`, `log`, `attempts`
  - Write single verbs: `qualify-mount`, `repair`, `clean`, `retire`, `rebind`, `unstick`
  - Lifecycle/upgrade group: `upgrade <status|advance|pause|plan|apply|validate|resume>` (Format-7 static `NoActiveUpgrade` shell; see [qexp_upgrade_guide.md](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3) for the exact per-action Project and option requirements)
- Always prints preview, confirmation, and replay information where applicable. Never suggested
  by Everyday output except as the `Next:` action of a diagnosed failure.

### 4.4 Canonical Operation Pairs

The parser/conformance checks (`tests/unit/qexp/app/test_cli_parser_and_completion.py`) verify the
retained Task/Group operation pairs:

| Task command | Group command | Documented option differences |
| --- | --- | --- |
| `cancel` | `group cancel` | `--supersede-attempt`, `--yes`, `--no-input` |
| `retry` | `group retry` | `--quiet`, `--supersede-attempt`, `--yes`, `--no-input` |

---

## 5. Grammar

### 5.1 Commands

- Resource nouns are singular (`task`, `group`, `machine`, `agent`, `project`). Everyday resource
  pool commands are plural (`gpus`, `cpus`).
- Collection reads use `list`; single reads use `show`. Settings use `show`/`set`/`reset`.
  Membership uses `add`/`remove`. Lifecycle uses `start`/`stop`/`restart` (processes),
  `pause`/`resume` (admission), and `enable`/`disable` (participation).
- Sub-resources that inspect Attempts live under `admin attempts <TASK> [N]` (omitting `N` lists
  Attempts; passing `N` inspects one numbered Attempt).

### 5.2 Reserved Options

A reserved option has exactly one meaning everywhere. New commands must not reuse these names for
other meanings.

| Option | Meaning |
| --- | --- |
| `-p, --project PATH` | Select the Project (directory or its `.qexp`) |
| `--format {human,json}`, `--json` | Output mode for finite results |
| `--details` | Add Tier-2/3 evidence to human output; never changes JSON |
| `-y, --yes` | Confirm a guarded action non-interactively |
| `--no-input` | Never prompt; fail deterministically instead |
| `-q, --quiet` | Print only primary identifiers to stdout |
| `-w, --watch` | Continuously re-render a finite view |
| `-f, --follow` | Stream an append-only source (logs). Exception: `run -f/--file` (established alias) |
| `--interval DURATION` | Refresh or poll period |
| `--timeout DURATION` | Upper bound on waiting |
| `--dry-run` | Validate and preview without writing |
| `--limit N`, `--cursor TOKEN` | Bounded paging |
| `-a, --all` | Command-specific scope widening (`-a` alias is restricted to `ps`). Ordinary `cancel --all` includes queued, running, and blocked Tasks. `group cancel --all` includes launch-authorized and running Tasks, and `group worker remove --all` requests termination; both require the full `--all` spelling. |
| `--expect-machine NAME` | Assert local machine identity (also honored via `QEXP_MACHINE`; conflicting CLI vs env values fail closed before mutation) |

### 5.3 Values

- **Durations:** Unsuffixed option names (`--interval`, `--timeout`, `--idle-delay`,
  `--stop-timeout`, `--older-than`) accepting `90`, `90s`, `5m`, `2h`, `1d`; bare numbers mean
  seconds. `project drain --timeout` uses shared non-negative fractional duration syntax
  (`30s`, `5m`, `1.5s`, `0`), rejecting negative, `NaN`, and `inf` values with exit 2.
  Cleanup defaults to `30d`. The CLI accepts only the unsuffixed names.
- **Boolean settings:** `--X` / `--no-X` pairs (`--live-progress/--no-live-progress`,
  `--enabled/--no-enabled`). Idle Job also accepts `--enable`/`--disable` aliases;
  `--disabled` is not supported.
- **Participation state** (Project, notification channel) uses `enable`/`disable`
  subcommands. Group Workers use `set`/`drain`/`resume`/`remove`.
- **Lists:** Comma-separated values (`--gpu-ids 0,1` for Idle Job; `qexp gpus 0,1` for
  machine GPU visibility) or a repeatable option—never both forms for the same option,
  except `--only` on `qexp run -f MANIFEST`, which explicitly accepts both comma-separated
  and repeatable forms. `run --gpus` takes an integer GPU count.

### 5.4 Target Grammar

One selector grammar governs every command that takes a Task target:

| Form | Example | Read-only Porcelain | Mutating Porcelain | Plumbing |
| --- | --- | --- | --- | --- |
| Full ID | `c5zxbmxv5h0m` | yes | yes | yes |
| Proven-unique prefix (unique within a complete scan) | `0bebed43` | yes | yes | no (`admin log` and `admin attempts` require full 12-char ID) |
| Last submission | `@last` | yes | yes | no (`admin log` and `admin attempts` require full 12-char ID) |
| Phase handle | `@queued`, `@running`, `@blocked`, `@failed` | where meaningful | `cancel` (`@queued`, `@running`, `@blocked`), `retry` (`@failed` only), `task move` / `task pause` / `task resume` / `task placement set` (`@queued` only) | where meaningful |
| Name or glob | `"MIX-C*"` | yes (with TTY picker) | no | no |

Rules:
- Phase handles (`@queued`, `@running`, `@blocked`, `@failed`) are the canonical bulk phase selectors.
  Use `cancel @queued` / `cancel @blocked` / `cancel @running`, `wait @blocked`, `retry @failed` (`@blocked` is rejected on ordinary `retry`), and `task move` / `task pause` / `task resume` / `task placement set` on `@queued` (unclaimed queued Tasks, including single-Task paused Tasks; Task names are rejected).
- `qexp task gather <TASK_ID> --worker <MACHINE> [-p PATH] [--dry-run] [--format {human,json} | --json]` and `qexp task ungather <TASK_ID> [-p PATH] [--dry-run] [--format {human,json} | --json]` use `resolve_target(..., mode="write")` for a single Task (accepting exact Task ID, proven-unique prefix, or `@last`; rejecting names, globs, `@queued`, multiple targets, duplicate `--worker`, and invalid Machine names). `--dry-run` is strictly side-effect free (zero directories, lock files, generations, or repair requests created). Both reuse `TASK_QUEUE_CONTROL` exit/JSON envelope conventions for `applied` / `skipped` / `conflict` / `not_found` / `failed` outcomes, with JSON receipts (real and `--dry-run`) carrying `preserved_placement_mode` / `preserved_placement_machines` (restored automatically on ungather) and human receipts disclosing Project scope, preserved durable placement, and a scoped `Next: qexp queue --worker <MACHINE>` hint on `gather`.
- `qexp run` (single-Task and `-f manifest.yaml`) and `qexp clone` support `--front` for front-of-queue `queue_rank` allocation, `--expedite` for single-Task urgency (`expedited=True`), and repeatable `--worker MACHINE` for explicit machine-set Task placement eligibility (`placement.mode = "machines"`), while `--workers` retains its Group Worker Set meaning. Batch manifests follow `CLI --expedite > task.expedited > defaults.expedited > False`.
- `qexp task expedite <targets...> [--clear] [--dry-run]` accepts explicit Task IDs, proven-unique prefixes, or `@last` and rejects all phase handles (including `@queued`); `--dry-run` is strictly read-only.
- `qexp group set <name>` accepts `--live-progress|--no-live-progress` and `--priority {low,normal,high}` and requires at least one flag: live-progress-only preserves `OutputKind.GROUP_PROGRESS_POLICY`, while passing `--priority` emits `OutputKind.GROUP_STATE_CHANGE` (rendering `priority` and applying to existing and future tasks).
- Proven-unique prefixes keep highest precedence across both read-only and mutating commands so
  `qexp show <prefix>` and `qexp cancel <prefix>` never resolve to different Tasks. In read-only
  mode only, if a prefix scan is ambiguous or incomplete, resolution tries an exact unique Task
  name match before opening a prefix picker or failing on ambiguity.
- Every ID rendered as copyable (in tables, diagnostics, or `Next:` hints) must be printed as the
  full Task ID so it resolves unambiguously under the *mutating* column without depending on an
  observation prefix proof.

---

## 6. Output Contract

### 6.1 Channels and Modes

- **stdout** carries the primary result: human rendering, one finite JSON value, quiet
  identifiers, or raw application log bytes.
- **stderr** carries everything else: implicit Project selection notice, warnings, progress, and
  diagnostics.
- Finite commands support `--format {human,json}` and `--json`. Continuous/raw commands (`--watch`,
  `logs`, `agent run`) reject them before domain work.
- `--details` adds Tier-2/3 evidence to human output and must emit **identical** JSON to
  non-`--details` calls.

### 6.2 Human Output Rules

1. **Project identity once:** Single-Project human `ps` and `ps --watch` integrate the
   selection line and source suffix on stdout, once per visible frame, including redirected output.
   Failures before the first flushed frame use stderr. Finite JSON keeps its stderr notice.
   Raw streams (`logs`, `-q`) never emit `Project:` on stdout.
2. **Copyable Task IDs:** Always print the full Task ID anywhere an ID is presented as copyable
   (single-Task headers, tables, diagnostics, and `Next:` hints). Never slice Task IDs to a fixed
   length (such as `[:6]`) or emit unverified short prefixes. When terminal width is tight, wrap or
   switch to card layout rather than truncating copyable IDs. Suffix elision (`…mix-c-s233`) is
   permitted only in non-copyable chips (such as GPU slots) and must begin with `…`. (User-entered
   proven-unique prefixes remain accepted on input per §5.4.)
3. **Context-aware `Next:` hints:** Choose candidate actions by *(current view, object state)*
   rather than a static state-only table, and format them through a shared helper that omits
   `--project <path>` only when an argument-free invocation in the same cwd and environment would
   resolve to the same Project. Print at most two copyable commands, each on its own labelled line. Use the full Task ID and shell-quote operands.
   Never recommend an action semantically equivalent to the current invocation (progressive
   drill-downs such as `show X` -> `show X --details` or `logs X --tail 50` -> `logs X -f` remain
   allowed).
   Commands requiring an explicit Project keep their locator.
4. **Honest placeholders:** Use `—` (em-dash) for *unknown or not applicable*. State known zeros
   or empty sets explicitly (`0 free`, `none`, `0/2`). Never conflate "known zero" with "stale or
   unknown".
5. **No Tier-3 noise by default:** Hide control-plane internals (`Outcome`, `Revision`, `Source`,
   `Runtime ID`, generations, protocol versions, `Overall: Not enabled`) from default Porcelain
   human views; expose them under `--details` and `--json`.
6. **Terminal width:** Render cleanly at 120 columns without unintended wrapping and degrade
   gracefully at 80 columns. Truncate free-text columns with `…`; never truncate copyable IDs.
7. **Structured progress only:** Format progress strictly from structured fields (stage,
   current/total, unit, percent). Never parse free-form message strings to synthesize fields.

A complete, idle Project shows up to five recent terminal Tasks in `ps`. Partial
observation reports unavailable counts. In a multi-Project overview each history
hint selects its own Project. `history --page-size N` merges terminal phases by
newest transition, retains the selected phase and Group in its continuation,
reports `stop_reason` in `--json`, and reports no exact total on multi-page
residual-filtered continuations. An empty page with a cursor still has more to inspect.

For example, an empty history in the current Project renders as follows.

```text
Project: /shared/proj
No completed tasks match this filter.
Next: qexp ps
```

### 6.3 Errors

A human error prints:
1. one line stating what failed, in Tier-1/2 terms;
2. at most one line of cause;
3. one `Next:` action.

Tier-3 evidence belongs in `--details` or structured JSON `error` fields. Exit codes retain the
precedence and meanings defined in [qexp_product_spec.md](qexp_product_spec.md).

### 6.4 Visual Language and Core Command Surface

Human output across `qexp`'s high-frequency commands follows one restrained visual language:

1. **Typography before color:** Build hierarchy with **Bold** (noun labels such as `Machine`,
   `Project`, `Agent`, `Idle job`, and key capacity numerals/ratios via `style_num`), Regular
   (variable identifiers such as machine names, project paths, versions, facts, and copyable
   commands), and Dim (separators `·`, caveats like `(not a free GPU count)`, secondary metadata,
   and `Next:` hints). Avoid full-line yellow or red prose blocks; reserve color for punctual
   signals.
2. **Column-0 LED rail, list anchors, and path elision:** Shared visual components live in
   [components.py](../../../src/qqtools/plugins/qexp/app/cli/output/components.py) alongside the
   framed progress bar (pure stdlib ANSI, zero `rich` dependency):
   - **Stacked status & lifecycle heroes (`status`, `doctor`, `agent status|stop|restart`, `up`,
     `down`)** place a static 1-character status LED at column 0 (`●` green for
     running/ready/healthy/active/enabled/online, cyan for starting, yellow for
     degraded/draining/paused/unknown, red for blocked/unverified/failed/error; `○` dim hollow
     circle for stopped/inactive/disabled/idle/free) and indent immediately adjacent supporting
     context lines by 2 spaces (`rail_indent`) in colored Unicode TTY so text aligns vertically at
     column 2. Non-TTY, `NO_COLOR`, and ASCII modes omit the LED and indent flush-left.
   - **Enrolled-project list rows (`project list`, `agent status`)** lead with indented semantic
     LED anchors (`  ● ` / `  ○ `) in colored Unicode TTY and uniform `  * ` / `  - ` markers in
     plain/ASCII/non-TTY output.
   - **Unified path elision (`format_display_path` / `format_display_paths`)** elides overly long
     project paths on segment boundaries using middle-ellipsis (`/mount/…/proj/name`, degrading to
     left-ellipsis `…/proj/name` when narrow, collision-safe in multi-row lists) on interactive
     colored TTY views with per-surface `terminal_width` budgets. Copyable commands (`Next:`, `›`),
     confirmation prompts, `--details`, `--json`, and non-TTY output never truncate paths.
   - **Completed states (`succeeded`/`completed`)** use a green checkmark (`✓`, degrading to `[ok]`
     in colored ASCII TTY) instead of a live dot.
   - **Live Task execution & transient stderr activity (`ps --watch`, `show --watch`,
     `queue --watch`, `wait`, slow lifecycle/doctor/bulk commands)** use a green Braille spinner
     (`⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏`, degrading to `|`, `/`, `-`, `\` in colored ASCII TTY), complemented by
     compact progress bars (`[█████░░░░░]   2/4`) when deterministic progress is known and terminal
     width is at least 60 columns. Transient `stderr` indicators are delay-gated (150ms), require
     both `stdout` and `stderr` to be color-eligible TTYs in human non-quiet mode, suspend cleanly
     around interactive prompts/notices, and erase (`\r\x1b[2K`) before final `stdout`.
   - Keep state text monochrome or understated, and omit decorative markers and spinners in
     non-TTY / `NO_COLOR` output.
3. **Understated `›` cues:** Surface secondary advisories (such as CLI/Agent version mismatch,
   unsupervised running claims in `ps` or `--adopt-existing` adoption notices, progress/note lines,
   or actionable attention) on a dedicated indented cue line (`  › ...`, ASCII `  -> ...`) where
   only the `›` glyph carries accent color, prose stays dim/regular, and any copyable command
   remains crisp and wraps cleanly onto an indented line when narrow (`width < 70` using
   display-width-aware wrapping). Healthy `ps` rows use the phase-grouped borderless aligned layout
   (`● Running (N)`, `◌ Queued (N)`, `◇ Blocked (N)`, `✕ Failed (N)`) with optional `›` 2nd-line
   progress/note cues; `why`, `show`, `doctor`, and ordinary `cancel` surface copyable
   `qexp cancel <task-id> --supersede-attempt <attempt-id>` actions when an active claim is
   unsupervised. Adoption disclosure distinguishes `verified` vs `unknown` (never rendering
   `unknown` as `0` affected claims), and `--supersede-attempt` is emitted **only** with a
   verified post-launch `HOLDER_BOUND` `task_id` and `attempt_id`.
4. **Conversational hero-first layout over key-value forms:** Default Core views lead with a single
   conversational hero line (subject, state, key scalar), followed by optional `›` cue(s), a
   `·`-joined context line (e.g., `Machine gpu-1 · ...`), concise grouped items, and copyable
   `Next:` lines. Padded key-value dumps belong under `--details` or Admin/Expert commands.

Good vs. bad default output:

```text
# Good: column-0 LED rail, bold nouns & numerals, restrained cue, parallel Machine context
● qexp agent v1.4.6 · running · PID 4321
  › CLI is v1.4.7 — run qexp agent restart to switch

  Machine gpu-1 · GPUs 0 reserved, 1 unreserved · Projects 2 enabled

# Bad: padded form table, full-line yellow warning, ambiguous "on gpu-1" wording
Machine  gpu-1 · ●Ready
Agent    ●Running
Version  1.4.6 (CLI 1.4.7)
Action required              # <-- whole line painted yellow
```

**High-Frequency ("Core") Command Surface:** The single executable authority for `qexp`'s
high-frequency commands is `CORE_COMMAND_FAMILIES` in
[spec.py](../../../src/qqtools/plugins/qexp/app/cli/spec.py), grouped into four review
families:

- **Agent & Machine Health (`agent_health`)** — `status`, `doctor`, `agent status|start|restart|stop`, `gpus`, `cpus`, `machine list`
- **Setup & Project Lifecycle (`project_lifecycle`)** — `agent init`, `project init`, `project register`, `up`, `down`, `project status`, `use`
- **Task Observation & Triage (`task_observation`)** — `ps`, `queue`, `show`, `why`, `history`, `logs` *(non-raw error/empty notices only)*
- **Task Submission & Mutation (`task_mutation`)** — `run`, `clone`, `cancel`, `retry`, `wait`

When changing human output or adding user-facing fields to a Core command, check sibling commands
in the same family for shared concepts and protect the rendered output with exact plain-text and
targeted ANSI regression tests exercised through CLI dispatch (§9).

### 6.5 Queue Priority Output Contracts

- **`qexp queue`:** `--worker <M>` renders candidates in exact 4-tuple `(role_rank, priority_band, queue_rank, task_id)` order matching machine `M`'s scheduler. Cross-machine aggregate view (no `--worker`) aligns with upstream per-machine `role_rank`-first truncation via `(0 if any_primary_observation else 1, priority_band, queue_rank, task_id)`. Human rows keep `normal` unobtrusive and surface explicit `expedited`, `high`, and `low` indicators; `#<rank>` remains the rank identifier.
- **`qexp why` and `qexp show`:** Expose `group_priority`, `expedited`, `effective_priority` (`expedited` | `high` | `normal` | `low`), and `queue_rank` (human labels and JSON fields).
- **`qexp group list` / `qexp group show`:** Include Group `priority` (`low` | `normal` | `high`).

---

## 7. Help Contract

- `qexp --help` groups commands into Everyday Commands, Management Commands, and Admin & Recovery
  Commands. Subcommand help must never inherit top-level group headings.
- Expert global options (`--runtime-root`, `--machine-runtime-root`, `--expect-machine`) are hidden from
  default per-command help and exposed via `qexp help options` or `--help-all`. (`--machine` is not a
  global option; it is command-specific to `up`, `agent init`, and `admin retire`.)
- Per-command help contains: a one-line purpose in Tier-1/2 terms, options, and one or two
  examples. Repeated boilerplate (such as `Activation:` on every command) is printed only when a
  command differs from the default.
- A command must not accept an option it silently ignores (e.g., `-p` on machine-wide commands).

---

## 8. Change Process

Every proposal that adds or modifies a command, option, target selector, or human output must
include:

1. **Story impact:** Affected story-line steps with before/after rows (§2.1) and metrics (§2.2).
2. **Surface placement:** Everyday, Management, or Admin.
3. **Grammar check:** Compliance with §5, or a documented exception.
4. **Compatibility decision:** Renamed or retired spellings become aliases registered in
   [compatibility-registry.toml](../compatibility-registry.toml) with a removal version, or are
   explicitly hard-removed under an owner-approved release decision.
   Protected-workflow changes follow the compatibility policy in
   [qexp_product_spec.md](qexp_product_spec.md) and require owner approval.
5. **Conformance:** Updated lint expectations, story-line tests, and output snapshots (§9).

---

## 9. Conformance Tests

| Test | Mechanism | Fails when |
| --- | --- | --- |
| Parser lint | Walk `build_parser()` | A reserved option has a conflicting meaning; a duration option carries a unit suffix outside registered aliases; an operation pair (§4.4) diverges outside the allowlist; a command accepts an ignored option |
| Help lint | Render every `--help` | Expert globals appear in default help; Everyday help uses Tier-3 vocabulary (except allowlisted `--idempotency-key` on `run` and `clone`); examples are missing; top-level headings leak into subcommands |
| Story-line & hint tests | Integration tests driving the real CLI and parsing emitted `Next:` hints | A step's `Next:` omits the story's next command; a printed hint fails when parsed or executed |
| Output snapshots | Golden human outputs per command/state at 80 cols, 120 cols, and non-TTY | Unreviewed human-output regression |
| Contract tests | Existing JSON, exit-code, and stdout-byte tests | Any machine-contract change without a recorded decision |

The parser and help lints start with an explicit allowlist seeded from Appendix A. The allowlist
may only shrink. `tests/unit/qexp/app/test_cli_parser_and_completion.py` currently enforces the
99-leaf parser table and generated-example parsing; conformance items without a dedicated test in
the current suite are tracked as pending in Appendix C rather than inferred from retired modules.

---

## Appendix A: Retained exceptions

- Submission accepts `-f/--file` and `-n/--name` on `run`, plus `--idempotency-key` under Advanced Options.
- Machine naming requires visible `--machine` help on `agent init`, `up`, and `admin retire`. `project register` takes no machine name: every Project uses the MachineRuntime's `agent.name`. Ordinary identity assertions use `--expect-machine`.
- Participation uses enable/disable commands (`project enable|disable`, `notify enable|disable`). Existing settings commands retain their documented enable/disable switches.
- `ps --all` expands Project scope. Task and Group cancellation and worker removal retain their documented scope and confirmation rules.
- `use -p PATH` selects the saved Project. Project-scoped notification commands also consume the locator.

## Appendix B: Adoption Order

The 1.4.0 CLI uses compact Task IDs, the Dashboard projection and the human output conventions.
Parser/help conformance runs in the Unit lane. Integration exercises fresh setup, failure triage and
operational diagnostics. Stories S4–S7 and S11 remain in the catalog for their respective surfaces.

---

## Appendix C: Reviewed Human-Output CLI Commands

This ledger tracks which CLI commands have been audited for human-friendly default output against
§6 (concise human sentences, actionable evidence on the default view, grouped anomalies, and
copyable `Next:` / error remediation). **Reviewed** covers the documented daily and lifecycle
paths verified by tests; commands in **Partially Reviewed** already have targeted summaries or
disclosure but still have specific §6 gaps; **Not Yet Reviewed** covers remaining command groups
that have not yet had a dedicated HCI pass.

### 1. Reviewed

| Command | Tier | Coverage / Notes |
| --- | --- | --- |
| `qexp ps` | Porcelain | Phase-grouped borderless aligned summary (`Running`/`Queued`/`Blocked`/`Failed`), bounded read-only enrichment, compact settled footer, inline project header, and 40/60/80/120-col Unicode + ASCII layouts (`test_cli_views_core.py`, `test_queries_tasks_and_summary.py`). |
| `qexp queue` | Everyday | Strictly zero-side-effect queue view over Format-7 `ready` projections with unified `Queue` hero, compact `Machines` availability strip, deduplicated rank-ordered GPU/CPU/dependency queues with candidate-machine pools and collision-safe middle-truncation, Gather cues, coverage notices, a positive `--timeout DURATION` per snapshot (default 2s, renewed on each watch refresh, partial coverage on exhaustion, no interruption of blocked I/O), responsive ASCII/`NO_COLOR` layouts, `--watch`, and unclipped copyable Task IDs (`test_cli_views_core.py`, `test_queries_queue_and_groups.py`). |
| `qexp history` | Porcelain | Newest-first terminal task list with cursor continuation and empty-page hint (`test_cli_views_core.py`: `test_empty_history_exact_spec_6_2_output`, `test_r2_polish_render_context_history_filters_version_hint_and_registry`). |
| `qexp run` / `qexp run --dry-run` | Porcelain | Submission confirmation, dry-run preview, placement flags (`--worker`, `--front`, group-pool defaults), and grouped `--help` (`test_cli_views_core.py`: `test_visual_polish_queue_lanes_ps_hero_submission_and_why`; `test_cli_parser_and_completion.py`; `test_commands_submission_and_activation.py`). |
| `qexp clone` / `qexp clone --dry-run` | Porcelain | Parser and command contract covered in `test_cli_parser_and_completion.py` and `test_commands_submission_and_activation.py`. *Human-output snapshot audit pending.* |
| `qexp why` | Porcelain | Read-only failure and scheduling diagnostic summary (`test_cli_views_core.py`: `test_visual_polish_queue_lanes_ps_hero_submission_and_why`; `test_commands_ops_and_wait_logs.py`). *Dedicated Gather-diagnostic journey snapshot pending.* |
| `qexp cancel` / `qexp retry` | Porcelain | Batch mutation outcomes and command contracts (`test_commands_ops_and_wait_logs.py`, `test_cli_core_and_watch.py`). *Dedicated `Next:` hint snapshot audit pending.* |
| `qexp use` | Porcelain | Context selection and rendering (`test_cli_dispatch_and_entry.py::test_entry_cli_fast_path_help_complete_use_and_completion_isolated`, `test_cli_views_lifecycle_admin.py::test_context_renderer_all_actions`). *Dedicated human-output snapshot pending.* |
| `qexp status` | Everyday | Local-only machine intake and status queries (`test_queries_health_and_doctor.py`: `test_machine_status_is_strictly_local_under_shared_io_guard`, `test_machine_status_surfaces_idle_conflict_from_lease_and_config`, `test_r1_health_and_doctor_strictness`). |
| `qexp up` / `qexp down` / `qexp doctor` | Porcelain | Stacked lifecycle heroes, confirmation guards, and doctor verification (`test_cli_views_lifecycle_admin.py`: `test_project_up_and_down_stacked_heroes`, `test_doctor_verify_repair_and_clean_coverage_and_ids`; `test_commands_lifecycle_ctl_and_admin.py`; `test_queries_health_and_doctor.py`). |
| `qexp project list` | Plumbing | List anchors and collision-safe path elision (`test_cli_views_lifecycle_admin.py`: `test_project_list_anchors_and_collision_safe_elision`). |
| `qexp project enable` / `disable` / `register` / `remove` | Plumbing | Project operation and registration DTO/mapping (`test_cli_views_lifecycle_admin.py`: `test_project_operation_and_register_dto_and_mapping`; `test_commands_lifecycle_ctl_and_admin.py`). |
| `qexp project drain` | Plumbing | Local drain command guards and lifecycle (`test_commands_lifecycle_ctl_and_admin.py`: `test_setup_lifecycle_init_plan_up_drain_and_down_guards`). |
| `qexp agent status` | Plumbing | Concise `qexp agent` hero line with verified Agent/CLI version reporting, single-character TTY status LED (`●`/`○`), understated mismatch cue (`›`), `Machine <name>` + health context line (hiding `Telemetry coverage` until `--details` unless abnormal), Idle job status line below regular health (`Idle job not configured` / `disabled` / live phase / unhealthy remediation cue), labelled `Projects (N):` binding list with collision-safe path elision, and process/telemetry details under `--details` (`test_cli_views_core.py`, `test_cli_views_lifecycle_admin.py`, `test_queries_health_and_doctor.py`). |
| `qexp admin qualify-mount` | Admin | Two-endpoint Class A shared-filesystem mount qualification (`--project`, `--mode`, `--role {alpha,beta}`, `--probe-run-id`) emitting `OutputKind.MOUNT_QUALIFICATION` (`mount-qualification`) and persisting `MountQualificationRecord` for multi-writer Projects (`test_cli_views_lifecycle_admin.py`, `test_commands_lifecycle_ctl_and_admin.py`). |
| `qexp admin binding` | Admin | Binding inspection view and doctor contract (`test_cli_views_lifecycle_admin.py`: `test_operation_ready_binding_attempts_and_log_read`; `test_queries_health_and_doctor.py`). |
| `qexp machine list` | Management | Machine query coverage (`test_queries_queue_and_groups.py::test_groups_and_machines_verified_missing_dirty_and_truncated`). *Dedicated peer-observation snapshot audit pending.* |
| `qexp project status` | Management | Project status and readiness truth (`test_queries_tasks_and_summary.py::test_summary_history_project_status_and_readiness`, `test_r1_project_status_machine_registration_truth`). *Dedicated human-output snapshot audit pending.* |
| `qexp gpus` / `qexp cpus` | Everyday | Policy management and expected-revision guards (`test_commands_lifecycle_ctl_and_admin.py`: `test_machine_ctl_policies_project_config_and_notify_isolation`). *Dedicated 80/120-col human-output snapshot audit pending.* |
| `qexp admin check` / `repair` | Admin | Coverage, issue codes, and bounded repair output (`test_cli_views_lifecycle_admin.py`: `test_doctor_verify_repair_and_clean_coverage_and_ids`; `test_commands_lifecycle_ctl_and_admin.py`: `test_admin_ops_qualify_retire_rebind_repair_clean_unstick_and_upgrade_stub`). |
| `qexp admin clean` | Admin | Scoped preview/apply summaries, coverage, and copyable IDs (`test_cli_views_lifecycle_admin.py`: `test_doctor_verify_repair_and_clean_coverage_and_ids`; `test_commands_lifecycle_ctl_and_admin.py`). |

### 2. Partially Reviewed

| Command | Surface | Remaining Gaps |
| --- | --- | --- |
| `qexp agent init` | Management | Default runtime locators are omitted from human initialization hints and confirmation errors. Audit remaining setup errors and interactive confirmations, including runtime-root labels. |
| `qexp project init` | Management | Concise happy-path confirmation and next steps in place; error-path and 80/120-col snapshot audit still pending. |
| `qexp show` / `qexp logs` / `qexp wait` | Everyday | Daily ergonomics in place; audit `show --watch`, `logs --follow`, and finite `wait` outcomes plus edge/error summaries at 80/120 cols and non-TTY. |
| `qexp agent start` / `restart` | Management | Concise lifecycle summaries exist; clarify disabled-project startup and readiness-scope phrasing. |
| `qexp machine show` | Management | Detailed peer observations exist; dedicated snapshot test and review of the default detail view and its remediation remain pending. |
| `qexp project config show` | Management | Grouped config display exists; audit error remediation and 80/120-col snapshots. |

### 3. Not Yet Reviewed

| Command Group | Surface | Notable Current Issues |
| --- | --- | --- |
| `qexp notify ...` | Everyday | Not yet audited against §6 human-voice rules, 80/120-col snapshots, and error remediation. |
| `qexp agent stop` | Management | Needs clearer active-task drain warnings when work is still running. |
| `qexp agent run` | Management | Foreground debugging stream; audit startup banner and fatal error phrasing separately from finite commands. |
| `qexp agent config ...` / `reservations` / `diagnostics` / `name` | Management | Raw key/value and diagnostic struct dumps; not yet audited for human readability. |
| `qexp task ...` / `qexp group ...` / `qexp project config set/reset` | Management | Uniform key/value and table renderers; not yet audited for §6 human ergonomics. |
| `qexp admin upgrade ...` / `rebind` / `unstick` / `retire` / `operation` / `ready` / `log` / `attempts` | Admin | Separate operator renderers and contracts; not yet audited for concise plain-language remediation walkthroughs. |
