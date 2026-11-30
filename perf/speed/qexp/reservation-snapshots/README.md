# Reservation observation cost

On shared storage with four active and four provisional records per lane, the
primary capacity digest took a median 17.98 ms on the baseline and 13.17 ms on
the candidate. The median of the ten paired reductions was **34.21%**, above
the prespecified 5.58% threshold. Separate instrumentation counted eight
directory inventories and 34 JSON reads on the baseline, and four inventories
and 17 reads on the candidate. These measurements end when the operation
returns. Borrow claim and reservation publication latency was outside the experiment.

| Operation on that population | Baseline inventories / reads | Candidate inventories / reads |
| --- | ---: | ---: |
| Primary digest | 8 / 34 | 4 / 17 |
| Reconcile both lanes | 6 / 25 | 4 / 17 |
| Default combined snapshot | 5 / 21 | 4 / 17 |
| CPU snapshot, CPU reservation, unchanged capacity update | 3 / 13 | 2 / 9 |
| GPU reservation | 3 / 12 | 2 / 8 |

## Conditions

The baseline was `294a01c797a56f0201078e256b758395e32ac025`. The measured candidate source matches
`0e6fb769d381e0fee1a90efe11dc9f1f3e39b46a`. An initial implementation draft preceded the pilot.
The final production implementation was written from the baseline after the
first pilot. The overlap experiment had its own pilot before its paired trials.

- Host `g3--017ff43c99d9-nq25es4yfm`, Linux 5.15.0-41-generic, x86_64, CPython
  3.13.15. MachineRuntime state was placed either under local `/tmp` on overlay
  or under the checkout on shared hcufs. Code was imported once per persistent
  worker. The baseline source was on local storage. The candidate source was
  on shared storage in the first experiment and local storage for overlap.
- Every operation started in a fresh temporary root. Fixtures were identical
  across versions, with CPU capacity one greater than the record count per
  lane. The five synthetic populations had zero records, two active, eight
  evenly split between active and provisional, two expired provisional, or
  four executor-owned provisional with elapsed TTLs. Reserve operations
  requested one unoccupied slot or GPU. Capacity updates set the existing value.
- The page cache remained enabled with no eviction. Freshly written records
  were available to the cache. The host was shared, with concurrent integration
  testing during portions of the experiment and no CPU pinning. These samples
  characterize this setup and have no population-level confidence interval.

## Timing and contention

Seven operations, two filesystems, five populations and three contention
conditions produced 210 cells. Each cell had ten uninstrumented baseline pilot
trials, then ten fresh pairs alternating baseline-first and candidate-first.
Every stage also had a separate attributed operation per version and cell.
All 210 paired duration ratios met their respective regression tolerances.

- **None** timed the operation directly.
- **After busy** held the CPU lock through a nonblocking combined snapshot,
  observed its failure, released the lock and timed the selected operation.
  The recovery interval also includes the gap before that operation completed.
- **Overlap** held the first applicable capacity lock in a second thread.
  Blocking operations started with the holder scheduled to release after
  2 ms. Nonblocking CPU and combined snapshots made their first attempt while
  the lock was held, signaled the holder to release after 2 ms, then retried
  with 0.5 ms polling gaps. Total duration includes contention and retries.
  Recovery runs from the first observed failure to successful completion.
  Every failed interval closed. Blocking calls record zero nonblocking failures.

The primary endpoint was the median candidate/baseline duration ratio for the
uncontended shared-storage mixed-population digest. Its minimum reduction was
the larger of 5% and twice the pilot median absolute deviation divided by the
pilot median. Each other cell allowed the larger of 10% and three times its own
relative pilot median absolute deviation. The same regression formula was
frozen before measuring the overlap candidate. Unexpected errors or unresolved
intervals invalidate the affected cell.

## Trial data

[Download all 6,930 observations (compressed CSV)](trials.csv.gz)

Durations are nanoseconds. Instrumented rows count calls to the lane modules'
directory inventory, record read (including CPU policy), and atomic replacement
functions. Each successful expired-record archive also removes its source.
A reserve operation adds one ordinary creation write to the archive writes.
Acquisition and successful hold times are summed across capacity lock calls,
including retries when instrumented. Acquisition includes opening the lock
file. The idle-job guard and fixture setup are outside these lock counters.
After-busy rows include the preliminary failed observation in attributed
counters. Blank attribution fields identify timing-only trials. The paired
statistics use only those timing-only trials.
