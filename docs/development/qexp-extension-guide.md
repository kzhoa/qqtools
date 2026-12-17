# Extending qexp

Use the [architecture map](qexp-architecture.md) to locate the decision you
need to change. Before adding state, describe what a second process should
do if the first one exits immediately after the business effect. That answer
usually identifies the record and fence the extension needs.

## Add an ordinary Project I/O operation

Trace `maintenance_flush_event` in [Project I/O](../../src/qqtools/plugins/qexp/agent/project_io/).
It takes one local event to shared storage. The names below are relative to
that directory. The example includes a source-retirement step specific to
this operation.

| Step | Where to look | What to supply |
| --- | --- | --- |
| Describe the request | `protocol/records.py`, `protocol/request_params.py` | Register the kind and validate the exact input. The driver supplies bucket, filename, event ID and SHA-256 digest. Preparation adds `machine_name` from the binding. |
| Bind the result | `protocol/evidence_validation.py` | Validate outcome and reason together. Reject a result for another event or digest. |
| Declare failure semantics | `protocol/operation_policy.py`, `operations.py` | Declare mutation once in the policy. Register the handler and any special validation or replay rules in the operation spec. Worker loss for this write can leave `outcome_unknown`. |
| Execute | `handlers/maintenance_ops.py` | Implement the fenced effect and return its evidence. Define what a repeated request can safely observe or finish. |
| Prepare at grant | `executor.py` | Provide `prepare_<kind>` with the arguments supplied by the driver. The ordinary grant looks it up by name. |
| Route work | `drivers/request_decisions.py`, `drivers/common.py`, `drivers/ordinary.py` | Choose the service class, stale handling and exactly one retry scope. This binding service uses `("events", "flush")`. Background activation uses `BACKGROUND_FIELDS`. Prevalidation authority work has separate routing. |
| Interpret the result | `drivers/maintenance_and_upgrade.py` | Decide when the exact source can be retired, when to clear failure state and when to retry. |

**Decide whether an ambiguous result can be reset.** Trace
`result_for_consumption` in `drivers/common.py` through to the executor.
For a binding service using the generic reset path, the executor checks
`_SERVICE_RESET_OPERATIONS`. Its activation subset is
`ACTIVATION_RESET_OPERATIONS`. A missing grant can leave an ambiguous
request unresolved. Grant reset only when retrying the same request is safe.
Otherwise implement a dedicated reconciliation path. Exercise both admitted
and rejected kinds in `test_executor_exact_service_reset_grant` in the
[lifecycle suite](../../tests/unit/qexp/test_project_io_request_lifecycle.py).

Read [the driver](../../src/qqtools/plugins/qexp/agent/project_io/drivers/maintenance_and_upgrade.py)
alongside [OrdinaryPass](../../src/qqtools/plugins/qexp/agent/project_io/drivers/ordinary.py).
For this service a visit works as follows.

1. Build the current enabled, validated binding map. Visit `completed()` over
   unresolved requests before considering fresh work. Handle each consumed
   result before requesting the next one.
2. A completed request can report `flushed`, or a reason such as
   `invalid_event` or `identity_mismatch` that permits source retirement.
   Call `retire_maintenance_event_source` and check its return value. A failed
   retirement still needs a retry. Other operations need their own rules.
3. If the executor can start work, check `due()`, select one input and call
   `offer()`. The grant callback prepares the request. Reuse the existing
   admission, outstanding request, backoff and consumption paths.

Check the operation inventory and exercise invalid input, a stale binding,
worker loss after the effect, a delayed result and the next retry. Run from
the repository root.

```bash
./scripts/dev test tests/unit/qexp/test_project_io_request_lifecycle.py \
  tests/unit/qexp/test_project_io_worker_operations.py \
  tests/unit/qexp/test_project_io_driver_decisions.py
```

If the operation grants launch or replaces an owner, first identify its
special proof order. `scheduler_launch_authorize` is deliberately excluded
from the ordinary pass. A new wire kind also needs a mixed-version assessment
under [compatibility governance](compatibility-governance.md).

## Change scheduling policy

Start with [QueueProviderProtocol](../../src/qqtools/plugins/qexp/runtime/queue_contracts.py).
Decide which of selection, validation, primary demand, quiescence and witness
verification can change. Keep their answers consistent. Return a bounded
continuation when the scan runs out of budget. Invalidate obsolete evidence
when its generation changes. Preserve the final claim and launch checks.

Use the [scoped test override](../../src/qqtools/plugins/qexp/queue_providers/registry.py)
to challenge a policy without changing production registration. Test a pause
between selection and claim, a higher-priority arrival and a dependency scan
where setup alone consumes the soft deadline. Compare checkpoint positions
over repeated turns in [ranked progress tests](../../tests/unit/qexp/test_kernel_ranked_progress.py).

## Add a derived index

Write down the authoritative records, visibility point, coverage scope and
each writer, including recovery. Define how a writer invalidates coverage
before a visible change, how it publishes completion and how a rebuild
handles overlapping commits. Use [observation publication](../adr/qexp/0013-observation-publication.md)
as an example. Choose a failure outcome appropriate to the consumer.

Interrupt publication after the authoritative write. Verify that an exact
negative answer is withheld and that repair restores the missing member.
Also test a stale candidate, a truncated committed tail and an empty page
with a continuation. Check [runtime §4.1](../spec/qexp_runtime_spec.md#41-coverage-of-derived-data)
before allowing any consumer to infer absence.

## Add background maintenance

Follow the [maintenance boundaries](../spec/qexp_maintenance.md#runtime-ownership-boundaries).
Define the obligation identity, producer handoff, due condition, smallest
safe checkpoint and evidence of completion. Charge selection and execution
to the same invocation. Reserve enough work to commit the checkpoint. Reject
a delayed update that would overwrite newer progress.

With a one-item budget, insert new work on every turn and track when an
already due peer is revisited. Then set every entry in the future and make
one due during the scan. Check that an obsolete partial pass cannot authorize
sleep. See [rotation tests](../../tests/integration/qexp/test_maintenance_rotation.py).

## Add persistent state

Identify the record that resolves disagreement after restart. If a value can
be rebuilt, specify its invalidation and recovery rules. For a new durable
fact, document its identity, writer, lock order, commit point and retirement
condition. Trace a crash before and after each write. Test duplicate recovery
and replacement of the target between attempts. Preserve uncertain evidence
when absence would authorize a destructive action.

Check older readers **and writers**. For example, a reader may accept an
optional queue field while a writer silently drops it or expands the file.
Use the [upgrade guide](../spec/qexp_upgrade_guide.md#rolling-changes-to-maintenance-queue-ordering)
for that case. Record operational impact and any temporary behavior under
[compatibility governance](compatibility-governance.md) before integration.
