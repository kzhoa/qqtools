# qexp User Guide

`qexp` is a lightweight, shared-filesystem experiment queue and scheduler for Linux hosts. It coordinates GPU and CPU workloads across single-machine or multi-machine clusters without requiring a central database or external job scheduler such as Slurm.

Install the experiment queue extras before using the `qexp` CLI:

```bash
pip install "qqtools[exp]"
```

## Architecture

Each participating Linux host runs a single global `qexp agent` managed by its local `MachineRuntime` (normally `~/.qqtools/qexp-machine`). Enrolled Projects live on a shared filesystem (`<project>/.qexp/`) and coordinate Task placement, ranked scheduling, leases, and terminal cleanup without a central server.

```mermaid
flowchart TB
    CLI["qexp CLI / Python API<br/>(run, ps, show, logs, gpus)"]

    subgraph SharedFS["Shared Project Root (&lt;project&gt;/.qexp/)"]
        State["Groups, Tasks &amp; Attempts<br/>(Format 7 flat schema)"]
        Queue["Ready Index &amp; Leases<br/>(Ranked claim coordination)"]
        Registrations["Machine Registrations,<br/>Mount Qualification &amp; Tombstones"]
    end

    subgraph HostA["Linux Host A (MachineRuntime: gpu-a)"]
        AgentA["Global qexp agent<br/>(Lease renewal, Recovery, GPU/CPU pool)"]
        RunnerA["Detached Runner"]
        ProcA["Training Process<br/>(stdout/stderr &amp; live progress)"]
        AgentA -->|"launches &amp; supervises"| RunnerA
        RunnerA -->|"spawns &amp; observes exit"| ProcA
    end

    subgraph HostB["Linux Host B (MachineRuntime: gpu-b)"]
        AgentB["Global qexp agent<br/>(Group pool &amp; local resource pool)"]
        RunnerB["Detached Runner"]
        ProcB["Training Process"]
        AgentB -->|"launches &amp; supervises"| RunnerB
        RunnerB -->|"spawns &amp; observes exit"| ProcB
    end

    Notify["Optional Feishu Webhook<br/>(MachineRuntime private credential)"]

    CLI -->|"submit / inspect / control"| SharedFS
    AgentA <-->|"claim, renew lease, publish terminal state"| SharedFS
    AgentB <-->|"claim, renew lease, ack cleanup"| SharedFS
    AgentA -.->|"terminal card"| Notify
```

## Quick Start

```bash
cd /mnt/share/myproject
qexp up --init                 # create .qexp, register this machine, and start the agent
qexp run --name demo1 -- python train.py -c config1.yaml
qexp run --name demo2 -- python train.py -c config2.yaml
qexp run --name demo3 -- python train.py -c config3.yaml
# 3 tasks will be queued and run sequentially
```

`qexp up` is the recommended one-step onboarding command: pass `--init` for a brand-new Project, or run `qexp up /mnt/share/myproject` on another machine to register an existing Project and ensure the local agent is running. You can also manage each setup step explicitly with `qexp agent init --machine gpu-a`, `qexp project init /mnt/share/myproject`, `qexp project register /mnt/share/myproject`, and `qexp use --project /mnt/share/myproject/.qexp`. Selection neither creates nor enrolls a Project.

When an ordinary command selects one Project implicitly (via manifest ancestor, current-directory ancestor, saved context under `<machine_runtime_root>/cli/saved-context.json`, or sole enabled registered Project), `qexp` prints the canonical Project directory and its source to stderr before work begins, for example `Project: /mnt/share/myproject (from cwd)`. Explicit `--project` commands do not add this notice. JSON, quiet Task IDs, and application logs remain unchanged on stdout.

## Daily CLI Workflows

Everyday commands provide concise workflows alongside management resources:

```bash
qexp ps
qexp run -- python train.py -c config1.yaml
qexp show @last
qexp logs @last
qexp why @last
qexp cancel @last
qexp retry @last
qexp wait @last --timeout 30m
qexp gpus
qexp cpus
qexp notify show
```

`run` accepts either an inline command or `-f MANIFEST`, derives a Task name when one is not provided, and supports dependency shortcuts such as `--depends-on @last`. `ps` is a bounded summary; `ps --watch` is its continuous terminal view. `logs` writes application bytes to stdout, while `qexp` diagnostics use stderr. Finite commands accept `--format json` or `--json`; raw logs and watch modes reject structured output. `show`, `ps`, and `why` accept `--details` for human-readable diagnostic evidence and copyable follow-up commands; their finite JSON result is unchanged.

For a queued GPU Task, read each `Wait (MACHINE)` line in `qexp why` separately.
For example, a Task requesting three GPUs can show `infeasible_width` on a
Machine with four free GPUs if its Group Worker permits only two. Waiting for
other Tasks to finish cannot change that limit. Check the other eligible
Machines or review the Worker limit. The sample may be incomplete.

### Target Resolution and `@last`

Read-only targets (`logs`, `show`, `why`, and `wait`) accept `@last`, full IDs, unique ID prefixes, and names or globs. An interactive terminal can choose from a numbered picker when a read-only target is ambiguous. The guarded `cancel` and `retry` mutations accept full IDs, unique prefixes, and `@last`; `cancel` also supports `@running`/`@queued`, while `retry` supports `@failed`. Names, substrings, globs, and incomplete or ambiguous prefixes are rejected even on a TTY.

After a fresh committed `run`, `qexp` records the committed Task as a machine-local `@last` pointer for that Project. Dry-runs, failed submissions, and idempotent replays do not replace it. The pointer is keyed by `MachineRuntime` and Project, so switching either does not change another Project's target.

### Control-Plane Diagnostics

For bounded control-plane diagnostics and machine-local inspection:

```bash
qexp admin attempts TASK_ID
qexp admin attempts TASK_ID NUMBER
qexp admin log TASK_ID --offset 0 --bytes 65536
qexp task placement set TASK_ID --group-pool
qexp agent reservations
qexp admin ready --project PATH
qexp admin binding --project PATH
```

## MachineRuntime, Global Agent, and Resource Pool

Each `qexp` machine has one global `qexp agent` process and one resource pool shared by all enrolled Projects. `qexp agent start` starts or reuses the global agent and waits for every enabled Project to become ready. `qexp agent run` is a foreground debugging stream: it has no `--format` option or structured startup document. `Ctrl+C` stops that foreground agent, but does not signal detached runners that it already launched.

```bash
qexp agent init --machine gpu-a --agent-mode daemon
qexp project register /mnt/share/myproject
qexp agent start
qexp agent status
qexp agent restart
qexp agent status  # observe readiness after process replacement
qexp agent stop
```

To drain a registered Project on the local machine, run `qexp project disable PATH` followed by `qexp project drain PATH --wait`. Keep the agent running so it can supervise owned Attempts. Drain reports outstanding reservations and local recovery evidence and reclaims settled evidence when the archived claim and writer state establish that cleanup is safe.

`agent restart` returns after process replacement and reports the Project evidence available at that time. Follow the scoped inspection command if readiness is still unverified. Use `qexp project status` from a Project to see its verified local binding, snapshot freshness, and diagnostic coverage. `qexp agent status` shows the machine-level summary and any mode mismatch.

Daemon mode also supports `agent start` before any Project is registered. Optional [Idle Job commands](qexp-idle-job.md) can use selected GPUs when ordinary dispatch observes no local training. Local training admission waits for Idle Job cleanup. Configure them with `qexp agent config idle-job` and inspect their independent state in `qexp agent status`.

### Agent Diagnostic Logs

Detached agents keep owner-private diagnostic output in a per-instance directory below `/tmp/qqtools-qexp-<uid>/`. Configure the rotation trigger for the next agent instance, then restart to apply it:

```bash
qexp agent config set --log-max-size 10MiB
qexp agent config show
qexp agent restart
qexp agent status --format json
```

The size is a rotation trigger, not a strict cap: concurrent native writes can overshoot it before the next one-second check. Rotated `_agent_*.log` files are retained beside `agent.log`; `qexp` does not delete archives or old instance directories. The operating system may clean `/tmp`, including on reboot. `agent status --format json` reports the current or latest log path, capture health, effective size, and bounded exit evidence without reading log contents. An unexplained disappearance is reported as unknown rather than being guessed as an OOM or signal exit. Foreground `agent run` preserves terminal output and records only `qexp`-managed diagnostics in its instance log.

### Persistent GPU Allowlist

The `MachineRuntime` owns one persistent GPU allowlist shared by every registered Project. Change it while the agent is running; no restart is required:

```bash
qexp gpus
qexp gpus 0,2,3
qexp gpus none
qexp gpus all
```

`qexp gpus none` intentionally disables new GPU work, while CPU-lane work remains independent. `all` returns to the agent's inherited nonempty `QEXP_VISIBLE_GPUS` value or automatic discovery. Removing a GPU drains existing `qexp` reservations there instead of terminating their Attempts. Configured IDs missing from local discovery stay configured but are not admitted, and `status`/`show` report an actionable warning. `unreserved` means only "not reserved by `qexp`"; `qexp` does not detect external CUDA processes or physical GPU utilization.

Upgrade `qexp` and restart each machine's global agent before relying on this policy. Downgrading to an older policy-unaware agent can expose GPUs again because the older agent ignores the policy file.

### Project Enrollment, Identity, and Placement

Use `qexp project list|enable|disable|remove` to manage local enrollment. The saved Project pool can be reconciled after a deliberate fresh identity with `qexp project register --from-pool`.

`qexp agent init` always creates a fresh runtime identity when one already exists, even when the name is unchanged. It therefore requires confirmation or `--yes`. Every Project on a machine uses its one name; `qexp agent name --set-to NAME` renames only while no Project binding uses another name. Copied images with unfinished evidence require the explicit `--detach-old-runtime` decision; do not use it when the copy is the only recovery environment.

If a new runtime must take over an expired Project registration for the same logical machine, initialize it with that name (`qexp agent init --machine NAME`) and register one Project explicitly with `qexp project register PATH --adopt-existing`. An actively eligible registration still blocks takeover. Ordinary `project register` never adopts another runtime's registration.

Use `--expect-machine NAME` (or `QEXP_MACHINE=NAME`) on operational commands to verify local machine identity before any mutation; conflicting CLI and environment values fail closed before mutation. Use `--worker MACHINE` (repeatable) to pin a Task to specific machines:

```bash
# Submit from g3; only the registered g4 Project machine may claim this Task.
qexp run --worker g4 -- python train.py -c config1.yaml
```

Omitting `--worker` defaults to the verified local machine for ungrouped submissions, or the Group's Worker Set (`mode: group`) for grouped submissions. Each listed remote worker must have a valid current-generation Project machine record (and active Group membership when grouped), though `qexp` does not remotely start its agent or transfer files. `--no-activate` only suppresses local activation; it does not bypass identity or placement validation.

## Ranked Queue Operation, Controls, and Manifests

Projects initialize flat Format 7 (`schema/version.json`) directly using the Group, Task, and Attempt runtime. Register each additional machine directly with `qexp project register /mnt/share/myproject`. No handshake is required.

Shared storage must support cross-host file locks, atomic hard links, visibility after lock handoff, and durable file and directory sync. Unreliable locking can cause duplicate execution or inconsistent state. To investigate these guarantees, optionally run the following commands concurrently on two hosts with matching qexp versions. A failed or missing report does not block registration or scheduling.

```bash
# Host A
qexp admin qualify-mount --project /mnt/share/myproject --mode two_endpoint --role alpha --probe-run-id run1 --json
# Host B
qexp admin qualify-mount --project /mnt/share/myproject --mode two_endpoint --role beta --probe-run-id run1 --json
```

For the Format-7 L3 clean-break cutover runbook and projection recovery procedures, see [the qexp upgrade guide](../spec/qexp/qexp_upgrade_guide.md).

The agent owns lease renewal, recovery, termination, terminal publication, and GPU reservation release. The runner only starts the training process and writes local process registration and exit-observation records. Inspect or change the shared lease policy only while no active claim exists:

```bash
qexp project config show lease
qexp project config set lease --ttl 180 --renew-interval 10
qexp admin check --project /path/to/project
```

`qexp` detects clock capability instead of requiring `chronyc` on every host. A qualified provider permits full bounded-lease coordination; otherwise eligible work runs in holder-bound local-safe mode and is never expired, remotely recovered, or automatically replaced. `qexp admin check --project PATH` and `qexp agent status` expose the provider, authority mode, and blocker.

### Placement, Queue Order, Pause, and Gather

Modify committed, unclaimed queued Tasks in place without changing Task IDs or disrupting running Attempts:

```bash
qexp task placement set TASK_ID --group-pool
qexp task placement set TASK_ID --worker gpu-b --worker gpu-c
qexp task move TASK_ID --front
qexp task move TASK_ID --back
qexp task pause TASK_ID
qexp task resume TASK_ID
qexp task gather WIDE_TASK_ID --worker gpu-a
qexp task ungather WIDE_TASK_ID
```

`--group-pool` allows any active worker in the Task's Group to claim the Task, while `--worker` restricts eligibility to the listed machines. `move`, `pause`, `resume`, and `placement set` also support `@queued` bulk selection and `--dry-run` previews. `task gather` attaches a Project-scoped single-machine aggregation overlay for a multi-GPU Task so narrower Tasks do not starve it, without preempting running work. Scripts and other machine consumers must request structured output from finite commands explicitly with `--format=json`; raw and continuous commands do not accept a structured format.

### Normal Task and Cleanup Workflows

```bash
qexp run --group sweep -- python train.py --config a.yaml
qexp run -f runs.yaml --group sweep
qexp group pause sweep
qexp retry TASK_ID
qexp wait TASK_ID --timeout 30m
qexp task list --name demo1 --page-size 50
qexp logs TASK_ID -n 100
qexp project status
qexp admin clean --project /path/to/project --task-id TASK_ID --dry-run
qexp admin clean --project /path/to/project --older-than 30d --limit 100
```

### YAML Manifests (`run -f`)

`run -f` (`--file`) manifests may name a Group, set Group workers and nested placement defaults, with per-Task overrides:

```yaml
group:
  name: sweep
  workers: [g1, g2]
defaults:
  placement:
    mode: group
tasks:
  - key: train
    command: [python, train.py]
  - depends_on_keys: [train]
    placement:
      mode: machines
      machines: [current]
    command: [python, control.py]
```

Each submitted Task receives a 12-character random ID. Use `key` for a reference within this manifest, `name` for an experiment label, and `depends_on_task_ids` for prerequisites already submitted to this Project.

Group membership is explicit: `group create` defaults to the current machine only when `--workers` is omitted, while an explicit list is exact. Either submission mode can create a missing named Group atomically. A new Group without a worker declaration starts with the verified submitting machine; an explicit manifest declaration is exact. `--group` overrides `group.name`.

File mode is only a bulk-input mode and does not create a public Batch identity. Use `run --dry-run` for a read-only normalized preview and `run --quiet` for committed Task IDs only.

### Shared-Filesystem Outages and Cleanup Convergence

During a shared-filesystem outage, the owning agent retains the training process and GPU reservation in `suspect` and then `isolated` state; it does not create a replacement Attempt or impose an automatic kill deadline. When shared authority becomes available again, the agent renews the same claim, recovers the same orphaned Attempt with a new token, or terminates the old process through its durable termination-decision path if authority changed.

Cleanup waits for required machines to acknowledge removal of matching local GPU reservations, process manifests, and logs before deleting shared Task and Attempt records. Required machines are the Task home machine, historical Attempt machines, and the machine that prepared cleanup. Pending operations report `waiting_ack` and the remaining machine names. Cleanup blocks retry, claim, cancel, and offer, and its tombstone permanently reserves the Task ID.

Operation summaries use `accepted` or `waiting_ack` while durable convergence remains, `blocked` when operator action is required, and `completed` only after the command's convergence boundary. Pending results include an operation reference and exact follow-up command when one exists.

## Terminal Notifications (Feishu)

Terminal notifications are disabled by default. After `qexp agent init --machine NAME` has initialized the selected `MachineRuntime`, set up Feishu once without selecting a Project:

```bash
qexp notify setup    # Hidden webhook prompt; enables the global default.
qexp notify test     # Optional: send a labeled test from this CLI process.
```

For automation, supply a webhook through standard input. A direct `--webhook URL` argument also works, but can be recorded in shell history and process arguments; use it only when that exposure is acceptable. Missing input without an interactive terminal fails rather than hanging.

```bash
qexp notify setup --webhook-stdin < /path/to/webhook-input
qexp notify show
```

The default webhook is saved in an owner-private immutable credential under the selected `MachineRuntime` (normally `~/.qqtools/qexp-machine`), not copied into each Project. Its location may itself be backed by shared storage; the path is not proof of host isolation. New and existing Projects without overrides inherit the global setting. To select a different Project robot, run `qexp notify setup --scope project` inside that Project (or pass `--project PATH`). To disable just that Project, run `qexp notify disable --scope project`; to restore inheritance, run `qexp notify reset --scope project`. Notification commands default to global even when invoked inside a Project.

For optional Feishu signing, pass `--secret-env NAME` to setup and provide that variable to the sending process. Replacing a signed destination requires choosing a new `--secret-env NAME` or explicit `--unsigned`. `notify` redacts URLs and secret values. A test verifies the invoking CLI's effective policy and environment only; it does not establish another agent's environment readiness or verify every Project when testing the global default.

The webhook and secret are read by the process that commits the terminal transition. Non-sensitive configuration and private-file credentials are read at dispatch time, so changing those files does not require an agent restart. Environment variable value changes require restarting the agent process; restarting the agent does not terminate the running task process. Delivery is synchronous and no-throw with at-most-one send attempt: crashes or network ambiguity can permanently lose a notification, and `qexp` does not retry it.

Notification configuration uses only the canonical private `MachineRuntime` policy; legacy shared notification records and mixed-writer conflict states are unsupported. Private credentials removed by reset or replacement are retained until eligible for bounded maintenance cleanup (24 hours for never-used staging orphans; seven days after a formerly active credential becomes unreferenced). A reset does not delete secrets immediately. Check `qexp notify show` for the selected runtime's state.

Feishu notifications are sent as interactive cards with status color, Markdown field labels, and terminal Task metadata. The card's `Notification Machine Time` field is the event's `finished_at` value from the machine clock; `qexp` does not query an external time source or convert it to the recipient's timezone.

## Live Progress Reporting

When `qexp` launches a standard `qpipeline` training script, live progress is connected automatically via the runner-injected `QEXP_PROGRESS_PATH` mailbox (`protocol_version = 3`, default interval `30s`; Group default `live_progress` is off unless enabled via `qexp group set --live-progress` or per submission). Generic Python applications can also report already-computed numeric metrics with `qqtools.qexp.progress.update(...)`. See [qpipeline User Guide](qpipeline.md#live-progress-with-qexp) for `show --watch`, `logs --follow`, `--live-progress`, and progress interval configuration.

## Python API

```python
from qqtools.plugins import qexp

task = qexp.submit(
    qexp.load_root_config("/mnt/share/myproject/.qexp", "gpu-a"),
    command=["python", "train.py", "--epochs", "10"],
    name="demo",
)
print(task.task_id)
```

## Related Guides and Specifications

- [Idle Job Commands](qexp-idle-job.md)
- [Project Recovery Guide](qexp-project-recovery.md)
- [qexp Upgrade Guide](../spec/qexp/qexp_upgrade_guide.md)
- [qexp Configuration Spec](../spec/qexp/qexp_configuration_spec.md)
- [qexp Product Spec](../spec/qexp/qexp_product_spec.md)
- [qexp Runtime Spec](../spec/qexp/qexp_runtime_spec.md)
- [qexp Architecture](../development/qexp-architecture.md) (contributor map and extension paths)
