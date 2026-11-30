# Recover a retired Project binding

On the affected machine, use the original runtime administrator account. Run
`qexp project recover --help` and preview the affected binding using the same MachineRuntime
root. Verify the Project, shared path, runtime identity, generation, frozen name and retirement
evidence. Resolve running work, resource reservations and outstanding local evidence first.
Explicitly authorize rebind only after verifying ownership and permission to reissue the binding.

Keep the operation identifier. Resume that operation after interruption. The replacement stays
disabled until its offline precheck passes and an administrator confirms the exact new generation.
Use the returned agent status and start commands for this runtime. If startup fails, correct the
reported problem and retry startup. Check Project readiness for verified intake. Queued Tasks
keep their IDs throughout recovery.

A typical operation starts with the following command. Substitute the MachineRuntime root
and Project ID reported on the affected machine. Each successful step provides the next
command with the appropriate arguments and quoting.

```sh
qexp --machine-runtime-root "$runtime" project recover "$project_id" --format=json
qexp --machine-runtime-root "$runtime" project recover "$project_id" --operation-id "$operation" --expected "$expected" --authorize-rebind
qexp --machine-runtime-root "$runtime" project recover "$project_id" --operation-id "$operation"
qexp --machine-runtime-root "$runtime" project recover "$project_id" --operation-id "$operation" --confirm-generation "$successor"
qexp --machine-runtime-root "$runtime" agent status
qexp --machine-runtime-root "$runtime" agent start
```

After confirmation, running the initial query again shows the agent commands for the
confirmed binding. If that generation is subsequently retired, the same query previews
a new recovery operation.

Run the last command only when the target agent is stopped. A failed offline precheck
leaves the binding disabled. Correct the reported cause and resume with the same
operation ID. Machine heartbeat and free GPUs remain independently observable through
`qexp machine show` while the Project recovers.

Upgrade the affected host's CLI and agent together. A running agent must advertise recovery
support before the administrator can authorize rotation. If it predates recovery support,
use the normal machine rolling restart and repeat the preview. On the first authorized repair,
the local binding registry adopts version 3 so older CLI writers reject it. Peer machines
can continue their normal scheduling during rollout.
