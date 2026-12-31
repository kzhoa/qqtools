# Machine Idle Job

Idle Job runs one disposable command when ordinary CPU and GPU dispatch
observes no local training work. It belongs to the MachineRuntime across
all registered Projects and creates no experiment Task or Attempt.
External training processes are outside this feature's admission coordination.

A daemon agent can start without registered Projects, with or without Idle Job.
Projects registered later use the normal scheduling path. Idle Job is opt-in and
requires daemon mode; enabling it in on-demand mode reports a configuration
conflict. Agent readiness does not wait for the idle delay or command startup.

## Configure

Use an initialized MachineRuntime in daemon mode. The following command assumes
that `/opt/jobs/occupy.py`, its interpreter, and its working directory already
exist on the machine; qqtools does not provide the example workload.

```sh
qexp agent config idle-job set --enable \
  --command '/opt/jobs/.venv/bin/python /opt/jobs/occupy.py' \
  --working-directory /opt/jobs \
  --gpu-ids=-1 --idle-delay 60 --stop-timeout 10
qexp agent config idle-job show --format=json
qexp agent start
qexp agent status --format=json
```

Use the global `--machine-runtime-root PATH` option when selecting a nondefault
MachineRuntime. Configuration is revisioned under the `idle_job` key in
`<machine-runtime>/idle-job/config.json`.

The command is split into arguments with shell quoting and executed without a
shell. There is no shell expansion, pipeline, redirection, or implicit activation
of a virtual environment. Use an explicit interpreter path. An omitted working
directory defaults to the MachineRuntime root. The command inherits the agent's
environment, with GPU visibility supplied by Idle Job. A direct environment
prefix can use `env NAME=value executable`; shell-prefix assignments and `env -S`
are unsupported. Commands must remain in their inherited process group: do not
daemonize, call `setsid`, or detach children into another session.

Select GPUs only through `--gpu-ids`. The default `-1` selects the final ID in the
sorted set allowed by machine policy and successful hardware discovery. It never
means CUDA's hide-all-devices value. Explicit selections such as `--gpu-ids=1,3`
set `CUDA_VISIBLE_DEVICES=1,3`; the program normally sees logical devices 0 and 1.
The program must itself use those devices. Invalid IDs, empty allowed inventory,
and unavailable discovery block execution visibly.

Detectable `CUDA_VISIBLE_DEVICES` assignments inside the command are rejected.
Move those values to `--gpu-ids`. Static validation cannot detect changes hidden
inside scripts; commands must honor the injected environment. GPU visibility and
process groups are lifecycle mechanisms, not security or hardware isolation.

## Training handoff and shutdown

The delay starts after a quiet dispatch cycle and a clear local ownership
scan. A training candidate offered for a claim, a pending claim or launch,
or a training reservation interrupts the delay and stops the command.
Background maintenance, a pending Gather, and queued work that dispatch
has yet to discover or cannot offer here can coexist with Idle Job.
Failed dispatch or unavailable local occupancy evidence resets the delay.
Even with zero delay, an incomplete local partition scan prevents startup.
An incomplete continuation check stops a running command.

A submission on another machine can commit between a quiet observation and
command startup. The command may start or continue until ordinary dispatch
discovers work or local admission intervenes. **There is no fixed preemption
deadline from remote submission.** Check ordinary training dispatch if work
remains undiscovered. Idle Job occupancy does not reduce training eligibility.

Any eligible qexp training admission requests termination of the entire Idle Job,
including CPU training and training on other GPUs. Admission waits until owned
process cleanup is confirmed. The supervisor requests graceful termination,
then forces termination after the configured timeout. Uncertain cleanup keeps
training blocked; it does not silently release ownership.

```sh
qexp agent config idle-job set --disable
qexp agent stop
```

Disable requests cleanup through the running agent. Agent stop also reclaims its
Idle Job, including retained ownership after an agent crash. Its bounded wait
includes the configured Idle Job graceful timeout and cleanup allowance.
Changing the command or GPU selection replaces the old instance only
after cleanup. Removing a selected GPU from machine policy stops the current
instance and reevaluates selection. Linux parent-death guards reclaim the command
process group after abrupt agent or supervisor death. Restart reconciles durable
ownership before launching another instance.

A `waiting` instance with reason `preparing` already owns cleanup responsibility.
The command can start once the agent rechecks training and issues a one-time
permission. Restarting the agent during preparation reclaims the instance.
Training submitted from another machine can commit during local ownership
writes. Training admission on this machine may still wait for local storage
and verified cleanup.

## Format-7 Lease Ownership and Cutover

In Format-7 (`MachineRuntime` schema v2), Idle Job ownership is stored in the
single atomic lease file `<machine-runtime>/preemptible-lease.json` under
`LocalLockRank.LOCAL_ADMISSION` (`locks/local_admission.lock`). Starting,
stopping, and releasing the Idle Job are serialized with GPU and CPU training
admission so preemption completes cleanly before training claims proceed.

Upgrading from pre-Format-7 installations (which stored `idle-job/ownership.json`)
follows the drained L3 clean-break cutover in the
[upgrade guide](../spec/qexp/qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3):
disable Idle Job, wait for `disabled`, stop the legacy agent, archive the legacy
`MachineRuntime`, and initialize a fresh Format-7 `MachineRuntime`.

## Status and troubleshooting

Idle Job status is separate from experiment progress and completion rates.

| State | Meaning |
| --- | --- |
| `disabled` | Disabled and owned processes cleaned up |
| `waiting` | Waiting for training, local checks, or idle delay |
| `running` | Verified owned process active |
| `stopping` | Termination or cleanup in progress |
| `backoff` | Delayed retry after command exit or launch failure |
| `blocked` | Configuration, discovery, ownership, or cleanup prevents progress |

Status reports configured and resolved GPU IDs, process identity, start time,
last exit reason, retry time, and the independent log path. A ready agent does
not imply a running Idle Job. Stop failures must remain visible as stopping or
blocked, rather than disabled.

`qexp status` and `qexp doctor` also surface `capabilities.idle_job` (`disabled`,
`healthy`, `degraded`, `blocked`, or `unknown`) independently of primary task
intake: human `status` stays quiet when `disabled`, prints a single compact
runtime phase line below the regular context line when `healthy` (such as
`Idle job running (GPU 7)`, `Idle job stopping`, `Idle job preparing`, or
`Idle job waiting`), and shows translated guidance with a `Next:` command (plus
an admission-impact warning when unresolved ownership or cleanup faults can block
GPU or CPU training admission) when unhealthy. `qexp agent status` renders the
same live phase and unhealthy guidance below the agent health line, and also
reports `Idle job not configured` or `Idle job disabled` when inactive. Compact
`-p` project status and `qexp status --check` stay focused on the selected scope
unless a `training_admission_impact: "may_block"` warning applies, and
`qexp status --check` and `qexp doctor --fix` remain strictly isolated from Idle
Job capability status.

When `reason=unknown_demand`, check the latest dispatch errors and local
ownership evidence. Inspect any reported unregistered partition path under
the MachineRuntime. Current agents do not scan Projects to attribute this
condition. `idle_delay` means the configured delay is running after a quiet
observation. A more specific ownership failure takes precedence.

Ordinary `qexp agent status` shows the idle time observed at publication.
After an established interval restarts, the display keeps the latest reset's
check, elapsed seconds, and UTC time alongside the current reason. For example,
a training reservation acquired and released between ticks can leave the agent
waiting in `idle_delay` with `demand_revision_changed` as the last reset.
Reading status does not advance the displayed interval. A new supervisor starts
with a fresh interval and reset history.

Older agents and retained status files can still show Project guard reasons
such as `lock_busy` or upgrade blockers with up to three sampled Projects.
Check `qexp project status` and the [upgrade guide](../spec/qexp/qexp_upgrade_guide.md)
for migration issues. Project lock contention has no special timer grace
on current agents.

Demand observations carry the publishing agent's per-start identity and UTC
`observed_at`. They are live only when that identity matches the verified running
agent and their age is between zero and 60 seconds inclusive. Other valid details
are labeled last observed, without an elapsed duration. Heartbeats and status
reads do not refresh demand observations. `since` tracks continuous observations
of the same check and attributed scope within one agent instance; it resets on a
changed blocker, intervening known demand, or restart. If continuity cannot be
established cheaply, it is null. Duration additionally requires
`since <= observed_at`. Old or malformed optional diagnostics remain null without
making the base Idle Job state unreadable.

Each instance writes `command.log` under
`<machine-runtime>/idle-job/instances/<instance-id>/`. Output rotates at 1 MiB,
retaining one rotated file. Completed instance retention is bounded; unresolved
ownership is retained for recovery. Unexpected exits retry with exponential
backoff capped at 60 seconds. Normal exits also wait before restarting. Every
retry rechecks training demand; training-driven stops do not count as failures.

For a blocked instance, inspect its status reason and log first. Correct GPU
policy, command, or working-directory errors through configuration. Do not delete
ownership records or signal a process by an unverified numeric PID to bypass
cleanup. Runtime identity, boot identity, and process start identity protect
against stale records and PID reuse.
