# qexp qualification tools

These maintained tools run against isolated, newly created roots. Production
never imports them. Use Python 3.13 from the repository root; preserve real fsync.
They qualify same-host filesystem/process behavior, not cross-host durability.

## Active responsibility cost and churn

```bash
PYTHONPATH=src ~/.local/share/qqtools/tox/unit/bin/python -m scripts.qualification.profile_local_responsibility \
  --output /tmp/responsibility-profile --cycles 10000 --samples 3 --live 4 64 65 256
```

The output directory must not exist. `results.json` retains source hashes,
transition reads/writes/fsyncs, lock time, traversal and retained-file counts.
The production-ledger fault adapter is in `tests/helpers/qexp/local_responsibility.py`;
its regression tests are in `tests/integration/test_local_responsibility_storage.py`.
Initialization and fixture population are outside transition timings. Counters
exclude metadata probes and are not physical device I/O. Warm uncontrolled caches
and small samples do not establish cold-start or tail-latency guarantees.

## Retained history and Task pagination

```bash
PYTHONPATH=src ~/.local/share/qqtools/tox/unit/bin/python -m pytest \
  -p tests.helpers.qexp.authority_measurement \
  -p tests.helpers.qexp.history_qualification \
  tests/integration/qexp/test_authority_workload.py \
  --settled-history-count=100000 --settled-history-submissions=bulk \
  --authority-workload-output=/tmp/history-100000-bulk.json
PYTHONPATH=src ~/.local/share/qqtools/tox/unit/bin/python -m pytest \
  tests/integration/qexp/test_observation_scale.py --run-stress -m stress -q
```

Routine pagination covers 0 and 129 retained Tasks; manual stress qualification
covers 1,000 and 10,000.
Run machine counts 0, 1000, 10000 and 100000, with both bulk and single Submission
shapes at nonzero counts. The fixture prepares quiescent authoritative records and
complete observation indexes before measurement. It is not a benchmark of creating
100000 Tasks through public lifecycle calls. The real measured workload retains
runners, persistence and its original 15-second deadlines. Reports require primary
discovery and zero opens of unrelated retained Task records across agent threads;
runner I/O is excluded. Pagination asserts complete truth traversal and bounded
index work for each page. Run large qualifications sequentially to avoid workload
interference.

## Group service quiescence

```bash
PYTHONPATH=src ~/.local/share/qqtools/tox/unit/bin/python \
  -m scripts.qualification.profile_group_service_quiescence \
  --output /tmp/qexp-group-service-quiescence
```

The output directory must not exist. The default qualification measures locator
traversal with 0, 1,000, 10,000, and 100,000 retained Groups, performs 100,000
accelerated locator lifecycles, and runs a 24-hour real-process soak. It retains
source hashes, filesystem/cache conditions, descriptor, thread, RSS, traversal,
churn, and soak samples in `results.json`. Run the large profile sequentially and
retain its output as release evidence. Smaller `--histories`, `--cycles`, and
`--soak-seconds` values are development smoke checks rather than Phase C evidence.

## Dormant Project working set

```bash
PYTHONPATH=src ~/.local/share/qqtools/tox/unit/bin/python \
  -m scripts.qualification.profile_qexp_working_set \
  --output /tmp/qexp-working-set --projects 1 100 1000 \
  --cycles 200 --soak-cycles 10000
```

The profile creates isolated Project identities and real activation consumers,
retires every binding through all six service lanes, and then measures the
production dormant roster. It asserts four checkpoint reads per cycle, 64 lease
renewals per heartbeat, a `ceil(N / 4)` wake bound, and a 100 ms steady-cycle p95.
The reported checkpoint count is the logical production probe count; the timing
captures the bounded observer's internal reads. Setup and retirement are reported
separately. The accelerated soak records its
actual wall duration and is not long-duration uptime evidence.

## Released writer gate qualification

`probe_qexp_writer_fences.py` characterizes actual source from local release refs,
without installing it or accessing existing project runtimes:

```bash
PYTHONPATH=src ~/.local/share/qqtools/tox/unit/bin/python -m scripts.qualification.probe_qexp_writer_fences \
  --output /tmp/qexp-writer-fences --ref v1.3.18 --ref v1.3.17
```

The output directory must not exist. Each release is extracted from its resolved
Git commit and every case runs in a fresh subprocess with isolated HOME, XDG,
temporary and machine runtime paths. Module provenance is checked. The dispatch
executor records launch requests without spawning a process; rejected runner
cases forbid process creation. The three continuity cases run a real released
wrapper/guardian with a lightweight, test-owned Python child and bounded waits. Real persistence and locks remain enabled. Results retain
the release SHA, probe hash, imported source path, errors and Task mutation outcome;
each case also retains stdout/stderr and its isolated fixture.

The `live_namespace_upgrade` and `paused_namespace_upgrade` cases run actual
released machine agents and a released runner, then restart with current source.
They require a short output path for tmux sockets, for example:

```bash
PYTHONPATH=src ~/.local/share/qqtools/tox/unit/bin/python -m scripts.qualification.probe_qexp_writer_fences \
  --output /tmp/qgn-rollout --ref v1.3.17 --ref v1.3.18 \
  --case live_namespace_upgrade --case paused_namespace_upgrade
```

They assert automatic Group isolation while the original workload is alive,
the replacement agent's package version under the unchanged registration
generation, unchanged process/Attempt identity, one launch, exit evidence while
its agent is offline, and terminal reconciliation after restart. The paused case
retains a second released participant across multiple target enrollment passes
before upgrading it. Each logical participant uses its own temporary namespace
for the host-global scheduler lock. This qualifies same-host multi-process
ordering, not cross-host filesystem semantics or installed-wheel delivery. No production
machine runtime is used. Cleanup releases the test workload, stops owned agents,
and removes only tmux servers under the probe's isolated socket directory.

## Historical upgrade bridge

Install the released wheels in separate environments, including the 1.3.35
bridge. The command creates disposable
Projects, launches actual runner children, and propels the historical drained
activation through the installed CLI. The 1.3.34 live workload uses a logical
GPU allocation and executes a CPU-only process. The original process must exit
successfully after the machine agent switches versions.

```sh
python scripts/qualification/qexp_historical_activation.py \
  --schema5-python /path/to/1.2.30/bin/python \
  --legacy-agent-python /path/to/1.3.7/bin/python \
  --schema6-python /path/to/1.3.14/bin/python \
  --activation-python /path/to/1.3.15/bin/python \
  --member-activation-python /path/to/1.3.17/bin/python \
  --rolling-source-qexp /path/to/1.3.34/bin/qexp \
  --candidate-qexp /path/to/1.3.35/bin/qexp
```

The 1.2.30 positive log case captures the original runner file descriptor at
launch and grants publication to its Project. The negative case withholds the
grant. These cases exercise different data states of the same released package.

To also qualify a post-bridge candidate, build its wheel, install it in a
separate environment, and add `--post-bridge-qexp /path/to/post-bridge/bin/qexp`
to the command. In each drained case the bridge reaches readiness and stops its
agent before the candidate uses the same Project and machine runtime. The
candidate must commit a Submission with `--no-activate` and report a healthy
Project with an active ready index. For the 1.2.30 and 1.3.7 cases it also reads
the original log bytes. For 1.3.7 it verifies that the original successful
Attempt is still the sole Attempt, numbered 1. The JSON result includes a
`post_bridge` object for each drained case.

The 1.3.34 live case first checks that the post-bridge candidate rejects the
unprepared Project without changing it. It then upgrades both machines through
1.3.35, verifies the original process and Attempt, and uses the candidate to
read the original log bytes and commit a new Submission.

### Installed results for the 1.4.0 compatibility cleanup

The development wheel had SHA256
`40ef526a56a3bd75b33f56de5f62de54751283a41942e2f4258f500ccf1809ee`.
The released 1.3.35 bridge had SHA256
`8d9c1a7402e82b331d25d523e7d10dfa1c2793274fba915c93619fe33090e0cf`.

| Released source | Result after bridging and installing the development wheel |
| --- | --- |
| 1.2.30 | Rejected submission without changing the Project while the source log was unavailable. After restoring the log and completing the bridge, read the original bytes and committed a submission. |
| 1.3.7 | Read the original log bytes, verified the original terminal Attempt remained the sole Attempt, and committed a submission. |
| 1.3.14 | Verified an active ready index and committed a submission. |
| 1.3.15 | Verified an active ready index and committed a submission after resuming activation. |
| 1.3.17 | Verified an active ready index and committed a submission after Group activation. |
| 1.3.34 | Rejected direct upgrade. After the bridge, the live workload succeeded with one launch, the original log bytes were readable, and a new submission committed. |

The same wheel passed all eight installed-artifact lifecycle tests.
