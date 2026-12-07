# qexp CLI Design Specification

Status: Normative (approved 2026-12-07)
Authority: This specification owns *how* the `qexp` command surface is shaped, evaluated, and
changed—including story-line evaluation, concept tiers, Porcelain/Plumbing/Admin tier rules,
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
| 1. Story lines | "Can a user go from a fresh machine to a running Project?" | Product spec *Protected workflows* (`init -> project init -> project register -> agent start/submit`) and §11 *Typical User Scenarios* | Covered setup and submission only. Observation, diagnosis, recovery, configuration, and scripting had no story lines. Steps listed commands without specifying what the user sees or decides. |
| 2. Resource/action rule | "How are commands named?" | Product spec §16: *"Create work with `submit`; operate an existing object with resource then action."* | Did not govern option grammar, target selectors, human output, or help formatting. |
| 3. Porcelain over Plumbing | "How do daily commands stay short?" | Product spec *Dual-surface CLI*: flat `ps/run/logs/show/why/...` alongside Plumbing | Conflicted with §16 without amending it and left Porcelain/Plumbing option parity undefined. |

This specification keeps all three ideas and assigns each a clear role:

- **Story lines** are the primary evaluation method (§2). A command surface is judged by whether
  its story lines are short, guided, and low-concept.
- **The resource/action rule** governs Plumbing (§4.2).
- **Porcelain composes Plumbing** (§4.1); it never introduces parallel semantics.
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
   appear only in Plumbing/Admin output, `--details`, or JSON.
4. **One concept, one spelling.** A concept uses the same command word, option name, value
   syntax, and target syntax across all tiers.
5. **Porcelain composes, Plumbing defines.** Domain semantics live in Plumbing. Porcelain selects
   defaults, accepts friendlier targets, and renders for humans.
6. **Machine contracts are sacred; human output is designed.** JSON payloads, exit codes, and
   raw stdout byte streams are stable contracts. Human output follows §6 and is snapshot-tested,
   while remaining free to improve within those rules.
7. **Safe by construction.** Mutations retain frozen IDs, revision checks, and
   `accepted`/`skipped`/`failed` outcomes. Friendlier syntax never weakens safety guards.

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
| S2 | Second machine joins an existing shared Project | Porcelain + setup | Planned |
| S3 | Daily loop: submit -> inspect -> read logs -> diagnose failure -> retry | Porcelain | Normative (§2.5) |
| S4 | Parameter sweep: submit manifest as Group, watch progress, cancel subset, add controls | Porcelain | Planned (behavior in product spec §11.2, §11.5) |
| S5 | Borrow capacity: home machine busy, share work, other machines pick it up | Porcelain + Plumbing | Planned (behavior in product spec §11.3, §11.4) |
| S6 | Tune this machine: visible GPUs, CPU slots, idle job, agent mode | Porcelain + Plumbing | Planned |
| S7 | Notifications: configure once, test, override per Project | Porcelain | Planned |
| S8 | Something is wrong: Task stuck queued, agent stopped/stale, snapshot overdue; diagnose and recover | Porcelain -> Plumbing | Normative (§2.6) |
| S9 | Machine lost: take over Project, recover Tasks | Admin | Covered by [qexp-project-recovery.md](../qexp-project-recovery.md) |
| S10 | Upgrade qexp across machines | Admin | Covered by [qexp_upgrade_guide.md](qexp_upgrade_guide.md) |
| S11 | Scripting: CI or notebook submits, waits, and parses JSON | Plumbing (JSON) | Planned |

---

### 2.4 Story Line S1: Fresh Machine to First Observed Task

**Baseline protected workflows:**
- Plumbing: `qexp init --machine NAME -> qexp project init -> qexp project register -> qexp submit -- <command>` (and `-> qexp agent start`).
- Porcelain (added 2026-12-07): `qexp init --machine NAME -> qexp project init -> qexp project register -> qexp run -- <command> -> qexp ps / qexp show @last / qexp logs @last`.

**Actor and situation:** A researcher on a fresh Linux host `g3` with `qexp` installed and a
shared directory `/shared/proj` (not yet initialized).

#### Step 1: Initialize the local machine
- **Intent:** Give this machine a name so `qexp` can schedule on it.
- **Command:** `qexp init --machine g3`
- **Target Sees:**
  - Confirmation of machine name `g3` and agent mode (`daemon`).
  - Clear note that no Project is registered and no agent is started yet.
  - `Next:` commands for creating a new Project (`qexp project init <path>`) or registering an existing one (`qexp project register <path>`).
- **Decides:** Whether to create a new Project or enroll an existing one.
- **Failure branch:** Machine already initialized -> prints clear message that identity exists and suggests keeping it or replacing explicitly with `--yes` (never silently overwrites).
- **Observed baseline gap:** Current output exposes `MachineRuntime root:` (Tier 3) and prints `--machine-runtime-root ...` in the hint even when using the default runtime.

#### Step 2: Create the shared Project
- **Intent:** Initialize `/shared/proj` as a shared `qexp` Project.
- **Command:** `qexp project init /shared/proj`
- **Target Sees:**
  - Confirmation that Project `proj` was initialized at `/shared/proj`.
  - `Next: qexp project register /shared/proj`
- **Decides:** Run the printed registration command.
- **Failure branch:** Path is unreadable or already malformed -> prints path and cause, suggests fixing permissions or inspecting with `qexp admin check`.
- **Observed baseline gap:** Current output prints `Action: project initialized`, `Status: completed`, `Project ID: ...`, `Shared root: .../.qexp` with **no `Next:` hint**.

#### Step 3: Enroll the Project on this machine
- **Intent:** Let `g3` run Tasks for `/shared/proj`.
- **Command:** `qexp project register /shared/proj`
- **Target Sees:**
  - One-line summary confirming `/shared/proj` is registered on `g3`.
  - `Next: cd /shared/proj && qexp run -- <command>  |  qexp use /shared/proj`
- **Decides:** `cd` into `/shared/proj` (or save default context with `qexp use /shared/proj`) and submit the first command.
- **Failure branch:** Name conflict or uninitialized Project -> prints cause and suggests `project init` or choosing another machine name.
- **Observed baseline gap:** Current output prints a 5-column table with `Project ID`, `Shared root`, `Reason: -` and **no `Next:` hint**. README also teaches `qexp use --project <dir>/.qexp` as a fourth step requiring `.qexp`.

#### Step 4: Submit the first Task
- **Intent:** Run a command in `/shared/proj` (after `cd /shared/proj`).
- **Command:** `qexp run -- python train.py`
- **Target Sees:**
  - Single confirmation line with full Task ID, derived name, resource request, and machine (`g3`).
  - `Next: qexp ps  |  qexp logs <id> -f`
- **Decides:** Watch overall status (`ps`) or follow logs (`logs -f`).
- **Failure branch:** Local agent fails to start -> clearly states the Task **is submitted** (do not resubmit), states the failure cause in Tier-1/2 terms, and prints `Next: qexp agent start  |  qexp show <id>`.
- **Observed baseline gap:** Current failure path prints Tier-3 `operation_id`/`idempotency_key` on stderr, prints `Scheduling readiness: unknown`, and mixes Plumbing `task show` with Porcelain `logs` in its hints.

#### Step 5: Observe the Task running
- **Intent:** Verify the Task actually started and see its output.
- **Command:** `qexp ps` (followed by `qexp logs @last -f` or `qexp show @last`)
- **Target Sees:**
  - Single `Project:` header (not duplicated on stdout and stderr), machine/agent state, GPU/CPU occupancy, accurate active summary, and the running Task row with a copyable ID.
- **Decides:** Leave it running, stream logs with `qexp logs @last -f`, or inspect details with `qexp show @last`.
- **Failure branch:** Run outside `/shared/proj` without `use` -> prints `Project is required` and `Next: cd <project>  |  qexp use <project>`.
- **Observed baseline gap:** `ps` prints `Project:` twice (stdout + stderr) and slices the Task ID to 6 characters.

**S1 Metrics (baseline vs. target):**
- Mandatory steps: 5 (init, project init, project register, run, ps) — justified by separation of machine identity, shared truth, and local enrollment.
- Unsuggested commands after Step 1: 2 today (Steps 3 and 4) -> target 0.
- Tier-3 concepts exposed: 5 today (`MachineRuntime`, `Project ID`, `Shared root`, `operation_id`, `idempotency_key`) -> target 0 on the happy path.
- Tiers crossed: 1 today (`submit` in README/protected chain; `task show` in hints) -> target 0 (stays in Porcelain + setup).

---

### 2.5 Story Line S3: Daily Loop (Submit, Watch, Logs, Failure, Retry)

**Actor and situation:** A researcher inside an enrolled Project directory `/shared/proj` with an
active local agent on `g3`.

#### Step 1: Submit work
- **Intent:** Launch a training run with a recognizable name.
- **Command:** `qexp run --gpus 2 -n "mix-c s233" -- python train.py -c mix_c.yaml`
- **Target Sees:**
  - `Submitted <task_id>  (mix-c s233 · 2 GPU · g3)`
  - `Next: qexp logs <task_id> -f  |  qexp show <task_id> --watch`
- **Decides:** Follow logs or check queue overview.
- **Failure branch:** Invalid resource spec or syntax -> exit 2 with concise cause and example.

#### Step 2: Check active work
- **Intent:** See what is running and queued right now (even with 50+ completed historical Tasks).
- **Command:** `qexp ps`
- **Target Sees:**
  - Single Project header, GPU/CPU occupancy, observation-revision phase counts, and Active + recent failure Tasks with full, copyable IDs.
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
  - `Next: qexp logs <task_id> --tail 100  |  qexp retry <task_id>`
- **Decides:** Fix code/config and retry, or inspect more logs.
- **Failure branch:** Log file missing -> states log is unavailable and prints `Next: qexp show <task_id> --details`.
- **Observed baseline gap:** Current `why` slices Task ID to 6 chars, repeats `--project <abs-path>` in `Next:`, and suggests Plumbing `task attempts` instead of `retry` for failed Tasks.

#### Step 5: Retry the failed Task
- **Intent:** Re-run the Task after fixing the issue.
- **Command:** `qexp retry @last`
- **Target Sees:**
  - Confirmation prompt on TTY (or `--yes` non-interactively), then one-line outcome summary (`Retry: 1 accepted · 0 skipped · 0 failed`) and copyable Task ID.
  - `Next: qexp logs <task_id> -f  |  qexp ps`
- **Decides:** Watch the new Attempt.
- **Failure branch:** Task is not in a retryable state -> reports `skipped` with reason, exit 1, and suggests `qexp show <task_id>`.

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
- **Decides:** If a specific Task is stuck, run `qexp why <id>`; if the whole Project/agent looks unhealthy, run `qexp status`.
- **Failure branch:** Project not found from cwd -> prints Project selection error and `Next: qexp use <path>`.

#### Step 2: Diagnose a stuck Task
- **Intent:** Find out why a specific Task has not launched.
- **Command:** `qexp why <id>`
- **Target Sees:**
  - Full Task ID, state (`queued`/`blocked`), explicit blocking reason, and upstream dependency states (if any).
  - If blocked on agent/capacity/health: `Next: qexp status  |  qexp show <id> --details`.
- **Decides:** Wait for upstream dependency, adjust machine resources (`gpus`/`cpus`), or inspect Project/agent health (`status`).
- **Failure branch:** Target ambiguous -> interactive TTY picker or clear disambiguation list (exit 2).

#### Step 3: Check Project and local agent health
- **Intent:** See whether the local agent is running, healthy, and seeing this Project.
- **Command:** `qexp status`
- **Target Sees:**
  - Single Project header with binding status, agent health (heartbeat + snapshot freshness), and deduplicated numbered findings (no duplicate overdue block, no raw hashes or irrelevant takeover help by default).
  - `Next:` tailored to the finding (e.g., `qexp agent start` if stopped, `qexp agent status --details` if snapshot is overdue).
- **Decides:** Start/restart the agent, or drill into agent diagnostics (`--details` / Plumbing).
- **Failure branch:** Machine identity missing or damaged -> directs user to `qexp init --machine NAME` (if fresh) or `qexp admin check --identity` (if damaged).
- **Observed baseline gap:** Current `status` prints 25+ lines of Tier-3 diagnostics, repeats overdue findings, and prints `admin takeover --help` even on a healthy registration.

#### Step 4: Remediate and verify
- **Intent:** Restore scheduling and confirm Tasks begin running.
- **Command:** The `Next:` command from Step 3 (e.g., `qexp agent start` or `qexp gpus 0,1`), followed by `qexp ps`.
- **Target Sees:**
  - Confirmation that the agent is ready (or GPUs updated), then `qexp ps` shows Tasks moving to `running`.
- **Decides:** Return to S3 (daily loop), or escalate to `qexp status --details` / `qexp agent diagnostics active` if findings persist.
- **Failure branch:** Agent fails to reach readiness within timeout -> non-destructive timeout with per-Project reason and `Next: qexp agent status --details`.

**S8 Metrics (target):** 3–4 steps, 0 unsuggested commands, Tier-3 concepts deferred until `--details` or Plumbing escalation, 0 failing hints.

---

## 3. Concept Tiers

| Tier | Concepts | Allowed in |
| --- | --- | --- |
| 1 (daily) | Project, Task, Group, machine, agent, GPU, CPU slot, log, progress | All human output |
| 2 (operator) | home machine, sharing/spillover, worker, dependency, Attempt, drain, idle job, notification scope | Porcelain when the user opted in, plus Plumbing |
| 3 (internal) | MachineRuntime, runtime ID, binding, registration generation, revision, fencing token, lease, lane, snapshot, Ready index, Submission Operation, idempotency key | Plumbing/Admin human output, `--details`, JSON, or error diagnostics accompanied by a `Next:` action |

Rules:
- Porcelain default human output uses Tier 1, plus Tier 2 when the command directly addresses a
  Tier-2 concept.
- Tier-3 terms in Porcelain default human output are a conformance failure unless they appear
  inside an error diagnostic that also prints a `Next:` action.
- Help text for Porcelain commands uses Tier-1/2 vocabulary.

---

## 4. Surface Tiers

### 4.1 Porcelain

- **Purpose:** Daily stories (S1, S3, S4, S6, S7). Flat verbs: `run`, `ps`, `top`, `show`,
  `logs`, `why`, `cancel`, `retry`, `wait`, `gpus`, `cpus`, `notify`, `use`.
- **Composition rule:** Each Porcelain command declares its Plumbing equivalent(s) in its help
  text and in §4.4. Porcelain may:
  - choose ergonomic defaults (`run` derives a name; `logs` follows retries);
  - accept the extended target grammar (§5.4);
  - render human summaries and `Next:` hints.

  Porcelain must not add domain semantics that no Plumbing command can express. A Porcelain-only
  domain capability is a design defect: add the Plumbing capability first.
- **Parity rule:** When Porcelain and Plumbing expose the same concept, they use the same option
  name and value syntax. Porcelain may add a short alias (`-f`, `-n`, `-q`), but must not invent
  a different long option name for the same concept.
- **Stability:** Command names, option names, JSON payloads, exit codes, and stdout byte streams
  are stable. Human wording follows §6.

### 4.2 Plumbing

- **Purpose:** Precise operations, operators, and scripting (S5, S8, S11).
- **Naming rule (retained from product spec §16):** Create work with `submit`; operate an
  existing object with `<resource> <action>`.
- **Targets:** Exact identifiers, plus proven-unique prefixes and `@` handles per §5.4, so every
  copyable ID or handle printed by Porcelain also works in Plumbing. Plumbing always rejects
  names and globs.
- **Human output:** A uniform renderer for result objects (key/value and tables) following §6.
  Bespoke hand-written layouts are reserved for commands in a story line.

### 4.3 Admin

- **Purpose:** Recovery, migration, upgrade, repair, and maintenance (S9, S10). Lives under
  `admin`.
- Always prints preview, confirmation, and replay information where applicable. Never suggested
  by Porcelain output except as the `Next:` action of a diagnosed failure.

### 4.4 Porcelain–Plumbing Registry

Maintain this table alongside the parser. The parity lint (§9) reads it.

| Porcelain | Plumbing equivalent | Known parity gaps (allowlisted until resolved) |
| --- | --- | --- |
| `run` | `submit` | `--after` vs `--depends-on`; `--cpu` shortcut; `-n` alias |
| `show` | `task show` | `--interval` vs `--interval-seconds` |
| `logs` | `task logs` | `--interval` vs `--interval-seconds`; retry-follow default differs; `--attempt` missing on Plumbing |
| `cancel` | `task cancel`, `group cancel` | Multi-target and phase handles are Porcelain-only; `--all` meanings differ |
| `retry` | `task retry`, `group retry` | `-q` alias missing on Plumbing; `--supersede-attempt` is Plumbing-only (acceptable: operator option) |
| `wait` | `task wait` | Multi-target and Group snapshot are Porcelain-only |
| `gpus [SPEC]` | `agent config gpus show/set/reset` | Value syntax differs; revision guard is Plumbing-only (acceptable) |
| `cpus [N]` | `agent config cpu show/set` | Singular vs plural resource word |
| `notify ...` | `notifications ...` | Verb sets differ (`enable/disable` vs `set --enabled/--disabled`, `reset`) |
| `ps`, `top` | `task list`, `machine list`, `agent status` | Composite view (acceptable) |
| `why` | `task show --details`, `task log-read` | Composite view (acceptable) |
| `use` | none (local context) | Local CLI preference, not domain semantics (acceptable) |

---

## 5. Grammar

### 5.1 Commands

- Resource nouns are singular (`task`, `group`, `machine`, `agent`, `project`). Porcelain resource
  pool commands may be plural (`gpus`, `cpus`); matching Plumbing resources must use the same word
  (`agent config cpus`, not `cpu`).
- Collection reads use `list`; single reads use `show`. Settings use `show`/`set`/`reset`.
  Membership uses `add`/`remove`. Lifecycle uses `start`/`stop`/`restart` (processes),
  `pause`/`resume` (admission), and `enable`/`disable` (participation).
- Sub-resources that list children use `<singular> list` / `<singular> show` (e.g., prefer
  `task attempt list TASK` and `task attempt show TASK N` over mixing plural `task attempts` with
  singular `task attempt show`).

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
| `-a, --all` | Widen scope to everything visible to this command (all Projects, all phases, or including history). Never "include more dangerous targets"; use an explicit flag such as `--include-running` for that. |
| `--expect-machine NAME` | Assert local machine identity |

### 5.3 Values

- **Durations:** Unsuffixed option names (`--interval`, `--timeout`, `--offer-after`,
  `--idle-delay`, `--older-than`) accepting `90`, `90s`, `5m`, `2h`, `1d`; bare numbers mean
  seconds. Existing `*-seconds` and `*-days` options become registered compatibility aliases.
- **Boolean settings:** `--X` / `--no-X` pairs (`--live-progress/--no-live-progress`,
  `--tmux/--no-tmux`, `--enabled/--no-enabled`). Existing `--enabled/--disabled` and
  `--enable/--disable` spellings are migrated via compatibility aliases.
- **Participation state** (Project, notification channel, worker) uses `enable`/`disable`
  subcommands.
- **Lists:** Comma-separated values (`--gpus 0,1`) or a repeatable option—never both forms for
  the same option.

### 5.4 Target Grammar

One selector grammar governs every command that takes a Task target:

| Form | Example | Read-only Porcelain | Mutating Porcelain | Plumbing |
| --- | --- | --- | --- | --- |
| Full ID | `lf-stab-01-mix-c-s233` | yes | yes | yes |
| Proven-unique prefix (unique within a complete scan) | `0bebed43` | yes | yes | yes |
| Last submission | `@last` | yes | yes | yes |
| Phase handle | `@queued`, `@running`, `@failed` | where meaningful | yes (bulk with confirmation) | where meaningful |
| Name or glob | `"MIX-C*"` | yes (with TTY picker) | no | no |

Rules:
- Phase handles (`@queued`, `@running`, `@failed`) are the canonical bulk phase selectors.
  Duplicate phase flags (`cancel --queued`, `retry --failed`) become compatibility aliases to be
  retired per [compatibility-registry.toml](compatibility-registry.toml).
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
- Finite commands support `--format {human,json}` and `--json`. Continuous/raw commands (`top`,
  `--watch`, `logs`, `agent run`) reject them before domain work.
- `--details` adds Tier-2/3 evidence to human output and must emit **identical** JSON to
  non-`--details` calls.

### 6.2 Human Output Rules

1. **Project identity once:** On a terminal, Project identity appears at most once per invocation
   across stdout and stderr combined. Raw streams (`logs`, `-q`) never emit `Project:` on stdout.
2. **Copyable Task IDs:** Always print the full Task ID anywhere an ID is presented as copyable
   (single-Task headers, tables, diagnostics, and `Next:` hints). Never slice Task IDs to a fixed
   length (such as `[:6]`) or emit unverified short prefixes. When terminal width is tight, wrap or
   switch to card layout rather than truncating copyable IDs. Suffix elision (`…mix-c-s233`) is
   permitted only in non-copyable chips (such as GPU slots) and must begin with `…`. (User-entered
   proven-unique prefixes remain accepted on input per §5.4.)
3. **Context-aware `Next:` hints:** Choose candidate actions by *(current view, object state)*
   rather than a static state-only table, and format them through a shared helper that omits
   `--project <path>` only when an argument-free invocation in the same cwd and environment would
   resolve to the same Project. Print at most two copy-pasteable commands separated by `  |  `.
   Never recommend an action semantically equivalent to the current invocation (progressive
   drill-downs such as `show X` -> `show X --details` or `logs X --tail 50` -> `logs X -f` remain
   allowed).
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

### 6.3 Errors

A human error prints:
1. one line stating what failed, in Tier-1/2 terms;
2. at most one line of cause;
3. one `Next:` action.

Tier-3 evidence belongs in `--details` or structured JSON `error` fields. Exit codes retain the
precedence and meanings defined in [qexp_product_spec.md](qexp_product_spec.md).

---

## 7. Help Contract

- `qexp --help` groups commands into Porcelain, Plumbing, and Admin. Subcommand help must never
  inherit top-level group headings.
- Expert global options (`--runtime-root`, `--machine-runtime-root`, `--expect-machine`,
  `--machine`) are hidden from default per-command help and exposed via `qexp help options` or
  `--help-all`.
- Per-command help contains: a one-line purpose in Tier-1/2 terms, options, one or two examples,
  and (for Porcelain) its Plumbing equivalent. Repeated boilerplate (such as `Activation:` on
  every command) is printed only when a command differs from the default.
- A command must not accept an option it silently ignores (e.g., `-p` on machine-wide commands).

---

## 8. Change Process

Every proposal that adds or modifies a command, option, target selector, or human output must
include:

1. **Story impact:** Affected story-line steps with before/after rows (§2.1) and metrics (§2.2).
2. **Tier placement:** Porcelain, Plumbing, or Admin, plus the Plumbing equivalent for Porcelain.
3. **Grammar check:** Compliance with §5, or a documented exception.
4. **Compatibility decision:** Renamed or retired spellings become aliases registered in
   [compatibility-registry.toml](compatibility-registry.toml) with a removal version.
   Protected-workflow changes follow the compatibility policy in
   [qexp_product_spec.md](qexp_product_spec.md) and require owner approval.
5. **Conformance:** Updated lint expectations, story-line tests, and output snapshots (§9).

---

## 9. Conformance Tests

| Test | Mechanism | Fails when |
| --- | --- | --- |
| Parser lint | Walk `build_parser()` | A reserved option has a conflicting meaning; a duration option carries a unit suffix outside registered aliases; a §4.4 Porcelain/Plumbing pair diverges outside the allowlist; a command accepts an ignored option |
| Help lint | Render every `--help` | Expert globals appear in default help; Porcelain help uses Tier-3 vocabulary; examples are missing; top-level headings leak into subcommands |
| Story-line tests | Integration tests driving the real CLI in an isolated Project (one per story line) | A step's `Next:` omits the story's next command; a printed hint fails when executed |
| Output snapshots | Golden human outputs per command/state at 80 cols, 120 cols, and non-TTY | Unreviewed human-output regression |
| Contract tests | Existing JSON, exit-code, and stdout-byte tests | Any machine-contract change without a recorded decision |

The parser and help lints start with an explicit allowlist seeded from Appendix A. The allowlist
may only shrink.

---

## Appendix A: Known Deviations at Adoption

Seed the conformance lint allowlist with these items. Each item is tracked to resolution (fix,
compatibility alias, or documented exception).

| Area | Deviation | Target disposition |
| --- | --- | --- |
| Parity | `run --after` vs `submit --depends-on` / `task dependencies --depends-on` | Unify option name; register the other as an alias |
| Durations | `--interval-seconds`, `--timeout-seconds`, `--offer-after-seconds`, `--idle-delay-seconds`, `--stop-timeout-seconds`, `--older-than-days` alongside unsuffixed `--offer-after` | Unify to unsuffixed duration options with registered aliases |
| Toggles | `enable/disable` subcommands, `--enabled/--disabled`, `--enable/--disable`, extra `idle-job disable` | Apply §5.3 |
| `--all` | Four meanings across `ps`, `cancel`, `group cancel`, `group worker remove` | Apply §5.2 |
| `--machine` | Expect-machine alias, setup naming, and takeover target | Keep for setup naming; retire the alias through the compatibility registry |
| Duplicate phase handles | `cancel --queued` / `@queued`; `retry --failed` / `@failed` | Keep `@` handles; alias flags for retirement |
| Plumbing targets | Plumbing Task commands accept exact IDs only, not proven-unique prefixes or `@last` | Extend Plumbing resolver per §5.4 |
| Notifications | Three entry points: `notify`, `notifications`, `config ... notifications` | Keep `notifications` (Plumbing) and `notify` (Porcelain) with parity; retire `config` path |
| Resource words | `agent config cpu` vs `cpus`; `task attempts` vs `task attempt show` | Apply §5.1 |
| Help | Expert globals and `Activation:` boilerplate on every command; Porcelain headings leak into `notify --help` | Apply §7 |
| Ignored options | `-p` accepted on machine-wide commands (`agent status`, etc.) | Reject or explicitly scope |
| Spec drift | Product spec mentions `agent config show/set --name`; parser exposes `agent config gpus/cpu/idle-job` and `config show agent` | Reconcile product spec and parser |
| Story coverage | S2, S4–S7, S11 not yet written in §2.1 format | Write before changing those surfaces |

---

## Appendix B: Adoption Order

1. **Normative spec (this change):** Land `docs/spec/qexp_cli_design.md` with S1, S3, and S8, and
   update `docs/spec/qexp_product_spec.md` to reference it.
2. **Automated conformance:** Add parser lint and help lint seeded with Appendix A, plus S1 and
   S3 story-line integration tests.
3. **Human-output governance (presentation only):** Remove all `[:6]` slicing (full copyable IDs),
   add shared `(view, state)` `Next:` and placeholder helpers, hide Tier-3 noise on everyday
   commands, and resolve the protected Project-header channel contract for `ps`/`top`.
4. **Task ID and Dashboard projection upgrades (separate pitches):** Separate compact generated
   Task IDs from human `--name` (with manifest-local dependency refs), and upgrade the Task
   observation projection with phase-transition recency and a single-revision bounded Dashboard
   query API for `ps`/`top`.
5. **Surface consolidation and story catalog:** Fold parity, duration, toggle, and phase-flag
   migrations into the next cleanup window as registered compatibility aliases, write S2, S4–S7,
   and S11, and shrink the Appendix A allowlist as each area is updated.
