# CPU borrow admission on local and shared storage

Admission snapshots now scan the executor records once per usable snapshot.
Across the local paired trials, the median saving was 0.810 s, below the
prespecified 1.059 s threshold. On shared storage, only one candidate trial
verified the claim and its reservation. The shared-storage timeout remains reproducible.

## Acceptance trials

Each row covers ten fresh trials. Times are seconds from immediately before
the first dispatch to observation of the verified pair. Medians and maxima
only include verified successes. Every unsuccessful trial reached the deadline
for starting another turn. No watchdog was used.

| Storage and version | Within 30 s | Late | Unverified | Median | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial local baseline | 10 | 0 | 0 | 6.023 | 12.970 |
| Initial shared baseline | 0 | 0 | 10 | — | — |
| Paired local baseline | 10 | 0 | 0 | 6.182 | 9.870 |
| Paired local candidate | 10 | 0 | 0 | 5.232 | 9.778 |
| Paired shared baseline | 0 | 0 | 10 | — | — |
| Paired shared candidate | 1 | 0 | 9 | 23.230 | 23.230 |

The candidate met the local regression tolerance. Shared storage yielded no
pair with two verified observations and one additional timely success against
a threshold of eight. Keep the scan reduction for its measured cost per
snapshot. The paired measurements are inconclusive about a reduction in
verified admission latency. [Frozen criteria](acceptance.md) · [All trial times and pytest outcomes](trials.csv)

## What happened before a claim

The first phase run on local storage prepared its first primary probe at
2.842 s, started its worker at 2.845 s, published the result at 3.056 s and
consumed it at 3.145 s. Verification produced a grant at 5.011 s. The worker
returned from the Task claim write at 5.272 s and dispatch observed the
matching reservation at 5.353 s. On shared storage the first probe was prepared
at 6.568 s and published its result at 6.846 s. Four primary probes published
during the loop, one was consumed by the observed consumer, and no grant was
issued. These traces distinguish delay before preparation from worker execution
and gaps between publication and consumption. They do not isolate why the CI
probe was delayed. [Per-request timings](primary-probes.csv) · [Dispatch and worker events](dispatch-events.csv.gz)

| First phase run | Usable snapshots | Scans inside snapshots | Scan ms per usable snapshot | Second scan total | Snapshot lock hold total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local baseline | 2,343 | 4,686 | 0.380 | 0.426 s | 2.030 s |
| Local candidate | 3,319 | 3,319 | 0.215 | 0 s | 1.931 s |
| Shared baseline | 3,307 | 6,614 | 0.996 | 1.528 s | 7.520 s |
| Shared candidate | 3,066 | 3,066 | 0.668 | 0 s | 5.462 s |

The eight original and syscall-timed phase trials acquired a usable snapshot
within 15 ms of the first dispatch. All observed unknown snapshots came from nonblocking acquisition
failures. In the first shared baseline run there were 154 misses in 37 sequences.
The longest recovery took 0.789 s, including polling gaps and other work.
Successful acquisition remained frequent. In the supplemental shared trials,
blocking executor-lock syscalls accumulated 5.822 s on baseline and 6.179 s
on candidate across parent and worker processes. These durations can overlap.
Neither acquisition misses nor cumulative syscall time identify a single lock
holder or establish that the second scan caused the timeout. [Phase totals](snapshot-phases.csv) · [Every failure sequence](acquisition-recovery.csv) · [Every admission acquisition](snapshot-acquisitions.csv.gz)

Two additional baseline trials measured worker lifetimes from the return of
process creation to the first observed exit. On local storage the three
primary workers lived 0.239–0.247 s by this measure. CPU verification was
invalidated once before eventual success at 7.456 s. On shared storage the
three scan workers lived 0.297–0.490 s. The controller invalidated the CPU
round during verification at 18.65 s and during three later scans. This run
ended without a grant at 30.038 s. Polling can delay observation of exit.
[Worker lifetimes and probe phases](worker-lifetimes.csv)

## Measurement conditions

- Host `g3--017ff43c99d9-nq25es4yfm`, Linux, CPython 3.13.15 and pytest 9.1.1.
  Multiple users shared the host. Development, phase experiments and regression
  checks overlapped portions of the runs. CPU and storage load were uncontrolled.
  One load-average sample during measurement was 28.21 / 25.73 / 24.93. [Installed distributions](packages.txt)
- MachineRuntime and the Project were both created in a fresh directory on the
  selected filesystem. Local storage used the container's writable overlay at
  `/tmp` (rw, relatime, lower/upper/work directories). Shared storage used
  `hcufs` (rw, checksum, flock, nouser_xattr, lruresize, lazystatfs, nouser_fid2path,
  verbose, encrypt). Source copies and trace files were on local storage.
  Normal OS caches remained enabled without deliberate warming or flushing.
- Baseline source was commit `d30938c9`. The candidate changed only the executor
  file in the measurement checkout (Git blob `0b95661b371c8dd7ce835152929a2d39e2d0de19`).
  Both used the CPU/no-primary regression fixture, its parent fast-I/O marker,
  real worker subprocesses, and the same launch-ticket stub. Every paired trial
  used a fresh pytest process. The ten initial trials per mount used one pytest
  invocation per mount. No instrumentation was enabled for the acceptance trials.
- The existing 30-second turn-start limit and 20 ms polling interval were
  retained. The final admitted turn was observed even if it returned late. The
  observer required exactly one active reservation, the correct Project and
  Task, the claim's reservation ID and borrow evidence in both records.
  `trials.csv` separates fixture setup, in-test setup, observation, post-observation
  cleanup and total pytest call time. Paired and instrumented call durations
  use pytest's rounded timing output. Blank fixture times fell below the printed
  resolution. `unverified` retains actual elapsed time and the stopping reason.
- Phase traces use monotonic timestamps relative to the first dispatch, grouped
  by run and executor epoch. Each snapshot lock record includes acquisition-call
  duration, successful hold duration, outcome and consecutive failures. Recovery
  runs from the first failed acquisition to the next success. A blank endpoint
  denotes an unresolved sequence. The worker-main duration covers entry to
  return of the worker's run function. Interpreter startup is included in the
  separate start-to-publication interval. Phase totals cover the dispatch window.
  The four additional `flock` trials timed the blocking syscall directly.

To repeat the uninstrumented observer on the current tree, create a fresh-state
parent directory on the chosen mount and run the regression with the timing plugin.

```bash
./scripts/dev test -s -p perf.speed.qexp.measure_borrow --borrow-root=/tmp \
  'tests/integration/qexp/test_project_io_controller.py::test_isolated_dispatch_admits_borrow_after_complete_primary_absence[False-cpu]'
```

The subsequent reservation snapshot experiment measures CPU and GPU lane reads,
lock occupancy and primary capacity digest cost. [Reservation snapshot measurements](reservation-snapshots/README.md)
