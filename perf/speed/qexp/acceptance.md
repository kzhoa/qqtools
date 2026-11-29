# Paired acceptance protocol

Frozen after 10 baseline trials per mount and before building the snapshot candidate.
The local median was 6.023 s and median absolute deviation was 1.059 s.
Shared storage produced zero verified successes. Use ten new sequential pairs
per mount, alternating baseline/candidate and candidate/baseline. Use local
storage first and fresh MachineRuntime and Project state on the selected mount
for every trial. Keep 20 ms polling, the 30 s turn-start deadline and the same
dual-record observer. No watchdog. Separate instrumented runs.

Count within-deadline, late and unverified outcomes, and report every runtime.
A time improvement requires at least eight pairs with two verified observations
and a median paired saving greater than 1.059 s. Allow at most 1.059 s median
local regression and no fewer within-deadline successes. For the shared mount,
also report whether the candidate adds at least eight within-deadline successes
over its paired baseline. Without enough paired times, a latency improvement
remains inconclusive. Treat verification-rate changes separately. Retain the
bounded optimization only if the admission-time second scans disappear, measured
scan cost per usable snapshot falls, and safety checks and local tolerance pass.
