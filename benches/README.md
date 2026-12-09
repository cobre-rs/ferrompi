# ferrompi Benchmarks

This directory holds three [Criterion](https://github.com/bheisler/criterion.rs)-adjacent
benchmarks for ferrompi's MPI paths. They measure ferrompi on MPICH and are not packaged
with the crate. CI runs only `ffi_overhead`, once at one rank, to check that it builds and
runs; it reads none of the numbers.

## Requirements

- An MPI implementation as `mpiexec` in `PATH`:
  - `persistent_vs_iallreduce` needs persistent collectives (MPICH 4.x or Open MPI 5).
    On Open MPI 4.1 the bench exits with an `allreduce_init needs persistent collectives`
    error.
  - `ffi_overhead`'s raw arm needs MPICH below MPI 5; on any other library it skips the
    cases that have a raw arm and runs the rest.
  - `allreduce_roundtrip` runs on any MPI implementation.
- A stable Rust toolchain.

## Build and run

Build the bench binaries first, then launch the printed executable under `mpiexec`:

```
cargo bench --no-run
```

```
mpiexec -n 2 target/release/deps/allreduce_roundtrip-<hash> --bench [--quick] [--noplot]
mpiexec -n 2 target/release/deps/persistent_vs_iallreduce-<hash> --bench [--quick] [--noplot]
mpiexec -n 1 target/release/deps/ffi_overhead-<hash>
```

`ffi_overhead` can also run as a singleton with `cargo bench --bench ffi_overhead`.

Launching `cargo bench` itself under `mpiexec` is **wrong**: each rank would start its own
`cargo` process (and its own Criterion driver) instead of two ranks of one MPI job running
the same binary, so `cargo bench` must never be the command handed to `mpiexec`.

If Open MPI refuses to oversubscribe cores on a single-host machine, add `--oversubscribe`
to the binary invocation:

```
mpiexec --oversubscribe -n 2 target/release/deps/allreduce_roundtrip-<hash> --bench
```

Only rank 0 constructs a `Criterion` instance and writes output, under
`target/criterion/<group>/`; non-root ranks run a mirror loop and produce no output.

## Bench table

| Binary                     | Measures                                                         | Ranks |
| --------------------------- | ----------------------------------------------------------------- | ----- |
| `allreduce_roundtrip`      | `allreduce` latency/throughput for `f64`, three sizes             | 2+    |
| `persistent_vs_iallreduce` | 100-iteration persistent allreduce vs. `iallreduce`, seven sizes  | 2+    |
| `ffi_overhead`             | Fixed per-call FFI cost, ferrompi vs. direct `MPI_*`               | 1     |

## `allreduce_roundtrip`

Group `allreduce_f64` measures `world.allreduce(&send, &mut recv, ReduceOp::Sum)` for
three `f64` buffer sizes: 2 elements (16 B), 131 072 elements (1 MiB), and 2 097 152
elements (16 MiB).

**Command caveat.** Each `b.iter` sample issues one 16 B `u64` sentinel allreduce (via
`common::lead`) before the measured `f64` allreduce, to keep non-root ranks in lockstep
with rank 0's Criterion driver. At the 16 B size point the sentinel is comparable to the
measured call, so read that point as a relative trend, not an absolute latency.

## `persistent_vs_iallreduce`

Group `iterative_allreduce_100x` sweeps seven `f64` sizes — 8, 64, 512, 4 096, 32 768,
262 144 and 1 048 576 bytes (8 B to 256 KiB in steps of 8x, then 1 MiB) — and compares 100
consecutive iterations of two strategies per size: `persistent` (one `allreduce_init`
outside the loop, then 100x `start`+`wait`) against `iallreduce` (100x fresh
`iallreduce`+`wait`). This produces 14 benchmark ids:
`iterative_allreduce_100x/persistent/<bytes>` and
`iterative_allreduce_100x/iallreduce/<bytes>`.

**SETUP ordering.** Rank 0 sends a `SETUP` command before each size's `allreduce_init`,
and every rank re-initializes its persistent request only in response to that command, so
every `allreduce_init` call is issued in the same collective order on every rank.
MPI-4.1 §7.13 requires this: initialization calls for persistent collective operations are
nonlocal and follow the existing collective-operation ordering rules.

**Measured results.** np 2, 3 full runs each, local MPICH 4.2.3 (`ch4:ofi`, shm) and an
apt MPICH 4.2.1 + UCX container (`UCX_TLS=self,sm,tcp`). ns per allreduce is Criterion's
middle `time:` estimate divided by 100. "Faster by" is reported only when all three
persistent runs are below all three iallreduce runs; otherwise "none".

| Size | MPICH 4.2.3 ch4:ofi (shm): persistent / iallreduce | faster by | MPICH 4.2.1 + UCX (`self,sm,tcp`) | faster by |
|---|---|---|---|---|
| 8 B | 305 / 499 ns | 39 % | 239 / 564 ns | 58 % |
| 64 B | 323 / 507 ns | 36 % | 247 / 572 ns | 57 % |
| 512 B | 403 / 586 ns | 31 % | 369 / 711 ns | 48 % |
| 4 KiB | 1.14 / 1.43 µs | 20 % | 1.08 / 1.51 µs | 28 % |
| 32 KiB | 5.94 / 6.17 µs | none | 6.10 / 6.60 µs | 8 % |
| 256 KiB | 28.21 / 28.47 µs | none | 26.49 / 27.59 µs | none |
| 1 MiB | 148.75 / 148.61 µs | none | 113.23 / 114.39 µs | none |

On MPICH at 2 ranks, a persistent allreduce was 20–58 % faster per call than
`iallreduce` up to 4 KiB, at most 8 % faster at 32 KiB, and no faster from 256 KiB. The
table above shows the 8 % separation at 32 KiB holds only over UCX; the local `ch4:ofi`
run shows no separation at that size.

The bench also runs on Open MPI 5, but its regime there is unmeasured: the table above
was measured on MPICH only. Open MPI 4.1 lacks the MPI 4.0 `MPI_*_init` entry points, so
ferrompi does not enable persistent collectives there.

This benchmark is not a pass/fail gate — the reported numbers are inspected by a human.

## `ffi_overhead`

A plain, `harness = false` program run at one rank. It alternates 21 interleaved rounds
of a direct `MPI_*` call and the matching ferrompi call per case (ABBA order: direct then
ferrompi on even rounds, the reverse on odd rounds), after a warm-up round of each arm,
and reports each arm's median ns/call plus their delta. The first case,
`A/A direct iallreduce+wait`, runs the direct call on both arms to give the noise floor
the other cases' deltas are judged against.

**Twenty-four cases** (18 at `funneled`, see Thread level), in run order:
`A/A direct iallreduce+wait` (noise floor), then the blocking collectives
`allreduce f64 sum`, `allreduce u64 bor`, `allgatherv u8 x64`, `broadcast f64` and
`barrier`, then `isend+irecv+wait`, `8x(isend+irecv)+waitall`, `iallreduce+wait`,
`persistent start+wait`, and `8x persistent start_all+wait_all`, then the six group-query
cases `group size T=1`, `group rank T=1`, `group size T=4`, `group size T=8`,
`group rank T=4` and `group rank T=8`, then `scope empty T=1` and `scope empty T=8`, then
the four request cases with a shim arm, `shim isend+irecv+wait`,
`shim 8x(isend+irecv)+waitall`, `rust/shim isend+irecv+wait` and
`rust/shim 8x(isend+irecv)+waitall`, and last `8x(isend+irecv)+waitall T=8`.

The group-query cases compare `MPI_Group_size` / `MPI_Group_rank` with `Group::size` /
`Group::rank` on one shared group, 20 000 calls per thread. `T=n` is the thread count:
each round runs one arm on `n` scoped threads released together by a barrier, and the
round's value is the median of the threads' ns/call. The `T=4` and `T=8` cases run only at
`multiple`: at `funneled` a thread other than the initializing one cannot call MPI through
ferrompi. The `T=8` cases are meant to run pinned, for example under `taskset -c 0-7`.

`8x(isend+irecv)+waitall T=8` runs only at `multiple` and only where the raw arm runs, and each
of its 8 threads uses its own duplicated communicator, on which it posts 8 receives and 8 sends
to itself and then one wait-all, 5 000 times. It is meant to run under the set Z pinning
(`taskset -c 0,2,4,6,8,10,12,14`).

The `scope empty` cases time `ferrompi::scope` around an empty closure, 200 000 scopes per
thread, with the same `T=n` rounds. They have no direct arm: there is no `MPI_*` call to
compare with, and the scope holds no request, so the time is the scope's own open and close.

Y and Z, the thread-level overhead budgets, are read from the group cases; the 0.7 section below gives their limits and the reference build each is measured against:

- Y is the T=1 delta at multiple minus the same case's multiple delta recorded for the reference build (`0.6.0`, or `pre-counter` for `group rank`), with the sum of both sessions' A/A deltas as tolerance; it is never a same-session multiple-minus-funneled difference.
- Z is the same difference at T=8: the T=8 delta at multiple minus the same case's T=8 delta recorded for the reference build, with the same tolerance.

**Thread level.** The environment variable `FERROMPI_BENCH_LEVEL` selects the level MPI
is initialized with: `funneled` (the default when unset) or `multiple`. Any other value
panics with `FERROMPI_BENCH_LEVEL must be funneled or multiple, got <value>`. If the
library grants a different level than requested, the bench prints
`ffi_overhead: <level> not provided; skipped` and exits 0. The eleven original cases, the
two `T=1` group cases, `scope empty T=1` and the four request cases with a shim arm run at
either level, 18 case lines at `funneled`; `multiple` adds the four `T=4` and `T=8` group
cases, `scope empty T=8` and `8x(isend+irecv)+waitall T=8`, 24 case lines.

```
FERROMPI_BENCH_LEVEL=multiple mpiexec -n 1 target/release/deps/ffi_overhead-<hash>
```

**Output.** A header line, `# <library line>; level <Level>; 21 interleaved rounds per
arm; median ns per call`, then one line per case:
`<case> direct <a> ns   ferrompi <b> ns   delta <±d> ns`. The `scope empty` lines have no
direct arm and read `<case> ferrompi <b> ns`.

**Three arms.** The `direct` arm of the older cases is the raw arm: it declares MPICH's
integer handle values and calls only MPI-1/MPI-3 symbols, so the binary links on every MPI
implementation. The shim arm calls the `ferrompi_*` C functions that the Rust layer calls,
through `extern` declarations the bench makes itself; `check-ffi-signatures.py` compares
them with `csrc/ferrompi.h`. The Rust arm is the ferrompi API. The two `shim` cases put raw
against shim, the C layer's share of a request's cost; the two `rust/shim` cases put shim,
printed as `direct`, against Rust. Before its first timed round each shim arm runs once with
every return code and every received value checked; the timed calls ignore return codes.

The raw arm runs only when the first line of `Mpi::library_version()` starts with `MPICH`
and `Mpi::version()` reports a standard below MPI 5. On any other library the bench prints
`ffi_overhead: the raw arm needs MPICH's handle values below MPI 5; raw cases skipped on <line>`,
skips every case that has a raw arm, and runs the rest: `scope empty T=1` (and `T=8` at
`multiple`) and the two `rust/shim` cases, then exits 0.

**Measured results.** `mpiexec -n 1`, 7 runs. Values are the median delta, ferrompi minus
direct, in ns per call:

| Case | MPICH 4.2.3 ch4:ofi | MPICH 4.2.1 + UCX |
|---|---|---|
| A/A iallreduce+wait (noise floor) | −0.1 | +0.2 |
| isend+irecv+wait | +37.5 | +37.5 |
| 8x(isend+irecv)+waitall | +387.9 | +402.1 |
| iallreduce+wait | +12.2 | +15.5 |
| persistent start+wait | +10.1 | +6.4 |
| 8x persistent start_all+wait_all | +113.6 | +103.6 |

The noise floor ranged from 3.5 ns locally to 0.9 ns under UCX, and every other case's
minimum delta cleared its floor on both. On Open MPI 4.1.6 and 5.0.7 the bench of that time
printed the skip line.

**Blocking and thread-level results.** The 0.6.0 library on local MPICH 4.2.3 (`ch4:ofi`),
run as a singleton pinned with `taskset -c 0-7`: three runs per level, taken alternately at
`funneled` and `multiple`. Values are the median of the three runs' deltas, ferrompi minus
direct, in ns per call, for the 13 cases at `funneled` and the 17 at `multiple`; `n/a` marks
a case the level does not run.

| Case | funneled | multiple |
|---|---|---|
| A/A direct iallreduce+wait | +0.3 | −0.8 |
| allreduce f64 sum | +1.7 | +1.4 |
| allreduce u64 bor | +1.5 | +1.4 |
| allgatherv u8 x64 | +3.6 | +3.4 |
| broadcast f64 | +0.8 | +1.0 |
| barrier | +1.2 | +1.2 |
| isend+irecv+wait | +36.9 | +38.8 |
| 8x(isend+irecv)+waitall | +359.0 | +374.4 |
| iallreduce+wait | +12.2 | +12.3 |
| persistent start+wait | +8.6 | +5.6 |
| 8x persistent start_all+wait_all | +135.7 | +124.9 |
| group size T=1 | +2.0 | +1.8 |
| group rank T=1 | +2.0 | +2.0 |
| group size T=4 | n/a | +1.8 |
| group size T=8 | n/a | +3.3 |
| group rank T=4 | n/a | +2.0 |
| group rank T=8 | n/a | +3.0 |

The `A/A direct iallreduce+wait` delta of the three runs was +0.4, +0.2 and +0.3 ns at
`funneled` and −0.1, −0.8 and −1.3 ns at `multiple`. A run whose A/A delta exceeded 2 ns in
absolute value would have been re-run; none was. On the measuring machine (an i7-12700KF)
CPUs 0-7 are four physical cores with two hardware threads each, so the `T=8` cases run two
threads per core.

### 0.7 in-flight accounting and scopes

The in-flight counter and the nonblocking scope, measured on 2026-10-03 against three
builds in one session: local MPICH 4.2.3 (`ch4:ofi`), a singleton, on an i7-12700KF.

- `0.6.0` is the 0.6.0 behaviour (`2802bf9`).
- `pre-counter` is the build before the counter and the scope landed (`030b3a5`).
- `head` is the build measured (`6e834be`).

The letters B, X, Y and Z name budgets only.

Each set runs the binaries as `0.6.0` `head` `head` `0.6.0` four times, then `pre-counter`
`head` `head` `pre-counter` twice, so it holds 8 slots of `0.6.0`, 12 of `head` and 4 of
`pre-counter`, and the medians below are over those slots. Values are the
median of each binary's deltas, ferrompi minus direct, in ns per call. A slot whose
`A/A direct iallreduce+wait` delta exceeded 2 ns in absolute value would have been
re-run; none was.

The budgets:

- B: a blocking collective at `funneled` costs at most 1 ns more than at 0.6.0. Those arms
  hold no scope, so B also shows the in-flight count stays off the blocking path.
- X: a nonblocking scope costs at most 5 ns per request at `funneled`, with no heap
  allocation per iteration while 64 or fewer requests are in flight
  (`examples/test_scope_alloc.rs`).
- Y: one enter/exit pair of the in-flight counter at `multiple`, uncontended, costs at
  most 15 ns. It is the `multiple` delta at `head` minus the `multiple` delta of the
  `0.6.0` reference, never a `multiple` minus `funneled` difference in one session.
- Z: the same call at 8 threads costs at most 30 ns per call, twice Y.

A budget is met when the increase is at most the budget plus the A/A allowance. For B and
X the allowance is the largest |A/A| of the set, since both sides are measured together.
For Y and Z it is the sum of the largest |A/A| of each side's slots in the set. The
`group rank` reference is `pre-counter`, not `0.6.0`: `Group::rank` returns an
`Option<i32>` and costs 1.4-1.7 ns more than at 0.6.0.

| Budget | Case | Level, pinning | Reference | Reference Δ | Head Δ | Increase | Limit | Verdict |
|---|---|---|---|---|---|---|---|---|
| B | allreduce f64 sum | funneled, `taskset -c 0-7` | `0.6.0` | +1.3 | +1.9 | +0.6 | ≤ 1 + 1.8 = 2.8 | met |
| B | allreduce u64 bor | funneled, `taskset -c 0-7` | `0.6.0` | +1.3 | +2.1 | +0.8 | ≤ 1 + 1.8 = 2.8 | met |
| B | allgatherv u8 x64 | funneled, `taskset -c 0-7` | `0.6.0` | +3.7 | +4.7 | +1.0 | ≤ 1 + 1.8 = 2.8 | met |
| B | broadcast f64 | funneled, `taskset -c 0-7` | `0.6.0` | +1.0 | +1.2 | +0.2 | ≤ 1 + 1.8 = 2.8 | met |
| B | barrier | funneled, `taskset -c 0-7` | `0.6.0` | +1.2 | +1.05 | −0.15 | ≤ 1 + 1.8 = 2.8 | met |
| X | 8x(isend+irecv)+waitall | funneled, `taskset -c 0-7` | `pre-counter` | +362.95 | +384.95 | +22.0 (1.38 per request over 16) | ≤ 16 × 5 + 1.8 = 81.8 | met |
| X | iallreduce+wait | funneled, `taskset -c 0-7` | `pre-counter` | +12.35 | +16.55 | +4.2 | ≤ 5 + 1.8 = 6.8 | met |
| Y | group size T=1 | multiple, `taskset -c 0-7` | `0.6.0` | +1.9 | +10.7 | +8.8 | ≤ 15 + 0.9 + 0.5 = 16.4 | met |
| Y | group rank T=1 | multiple, `taskset -c 0-7` | `pre-counter` | +3.9 | +13.6 | +9.7 | ≤ 15 + 0.1 + 0.5 = 15.6 | met |
| Z | group size T=8 | multiple, `taskset -c 0,2,4,6,8,10,12,14` | `0.6.0` | +1.9 | +9.0 | +7.1 | ≤ 30 + 1.6 + 1.1 = 32.7 | met |
| Z | group rank T=8 | multiple, `taskset -c 0,2,4,6,8,10,12,14` | `pre-counter` | +4.1 | +12.3 | +8.2 | ≤ 30 + 0.9 + 1.1 = 32.0 | met |
| context | isend+irecv+wait | funneled, `taskset -c 0-7` | `pre-counter` | +36.15 | +40.4 | +4.25 (2.13 per request over 2) | none | n/a |
| context | persistent start+wait | funneled, `taskset -c 0-7` | `pre-counter` | +9.6 | +10.5 | +0.9 | none | n/a |
| context | 8x persistent start_all+wait_all | funneled, `taskset -c 0-7` | `pre-counter` | +127.65 | +116.6 | −11.05 | none | n/a |
| context | persistent start+wait | multiple, `taskset -c 0-7` | `pre-counter` | +5.4 | +50.8 | +45.4 | none | n/a |
| context | 8x persistent start_all+wait_all | multiple, `taskset -c 0-7` | `pre-counter` | +137.1 | +129.9 | −7.2 | none | n/a |

The context rows have no limit: no budget covers the persistent requests or the
two-request arm. Persistent `start+wait` at `multiple` reads about +45 ns over
`pre-counter`. The arm makes four counted calls (two `start`, two `wait`), about 11 ns
each, in line with budget Y's per-call figure.

The largest |A/A| per binary, for `0.6.0`, `pre-counter` and `head`, was 0.4, 1.2 and
1.8 ns in the `funneled` set, 0.9, 0.1 and 0.5 ns in the `multiple` set, and 1.6, 0.9
and 1.1 ns in the set pinned to one thread per physical core.

The Z rows run pinned to `taskset -c 0,2,4,6,8,10,12,14`, one thread per physical core of
the measuring machine. There the direct call's T=8/T=1 ratio is 1.08 for `group size` and
1.18 for `group rank` (medians over the 24 slots; `head` alone gives 1.08 and 1.15), so
the call qualifies for the 8-thread budget. Under `taskset -c 0-7`, which puts two
threads on each of four cores, the same ratios are 1.64 and 1.77. The T=8/T=1 ratio of
ferrompi at `head` is 0.90 for `group size` and 0.96 for `group rank`.

**Scope count across threads.** `scope empty T=1` and `scope empty T=8` time a scope that holds
no request, so they show the scope's own open and close. No budget covers them, and neither
`0.6.0` nor `pre-counter` has `ferrompi::scope`. The table compares the build before the open
scopes were counted per thread (`before`, `c9c5649`) with the build that counts them per thread
(`after`). One session on 2026-10-03, local MPICH 4.2.3 (`ch4:ofi`), a singleton, the binaries
run as `before` `after` `after` `before`. Values are the median ns per scope over the slots.

| Case | Level, pinning | Slots each | before | after |
|---|---|---|---|---|
| scope empty T=1 | funneled, `taskset -c 0-7` | 60 | 2.9 | 2.9 |
| scope empty T=1 | multiple, `taskset -c 0,2,4,6,8,10,12,14` | 48 | 10.8 | 10.8 |
| scope empty T=8 | multiple, `taskset -c 0,2,4,6,8,10,12,14` | 48 | 165.5 | 10.8 |

The largest |A/A| of a slot was 1.6 ns (`before`) and 1.4 ns (`after`) at `funneled`, and 1.4 and
2.0 ns at `multiple`. Budget X is a `Single`/`Funneled` budget: at `Multiple` a scope costs two
SeqCst read-modify-writes, about 10 ns, and counting per thread removes the cross-thread
contention between them. At `funneled` the init thread's scope is uncounted, so that row does
not move.

`examples/test_scope_alloc.rs` counts the heap allocations Rust code makes, not MPI's own,
with a counting global allocator. After 10 warm-up iterations, 1000 scopes of 64 requests
each (32 self receives and 32 self sends, completed by `Request::wait_all`) allocate
nothing; one scope of 65 requests does allocate, which marks the 64-slot boundary.

**Persistent requests.** Budget P: each persistent arm costs at most 15 ns per request at
`funneled` over `E`, the build before persistent requests owned their buffers (`250c7b1`),
plus the largest |A/A| of the slots. `H` is the build with owned buffers, the extent token
and the returned `Status`. One session on 2026-10-03, local MPICH 4.2.3 (`ch4:ofi`), a
singleton, `taskset -c 0-7`: the binaries run as `E` `H` `H` `E` twice, then 30 interleaved
rounds of both, so 34 slots each at `funneled` and, with 20 rounds, 24 at `multiple`. Values
are the median ns per call, ferrompi minus direct; the increase is `H` minus `E` divided by
the arm's requests (2 in `persistent start+wait`, a send and a receive; 16 in the 8x arm).

| Case | Level, pinning | Slots each | E | H | Increase per request |
|---|---|---|---|---|---|
| persistent start+wait | funneled, `taskset -c 0-7` | 34 | +9.2 | +30.6 | +10.70 (limit 15 + 1.4 = 16.4, met) |
| 8x persistent start_all+wait_all | funneled, `taskset -c 0-7` | 34 | +139.7 | +215.6 | +4.74 (limit 15 + 1.4 = 16.4, met) |
| persistent start+wait | multiple, `taskset -c 0-7` | 24 | +50.75 | +66.75 | +8.00 (no limit) |
| 8x persistent start_all+wait_all | multiple, `taskset -c 0-7` | 24 | +98.6 | +182.1 | +5.22 (no limit) |

The increase is the extent token, two atomic read-modify-writes per request (one when it is
taken, one when it is released), plus, for a receive, the status fill. `multiple` has no
limit: each call is counted (budget Y), and the 8x arm there depends on code placement.

### 0.7.0 release check

The budgets B, X, Y, Z and P were measured again on the release candidate on 2026-10-31, on local
MPICH 4.2.3 (`ch4:ofi`), a singleton, on an i7-12700KF. Four bench binaries ran: `0.6.0`
(`2802bf9`), `pre-counter` (`030b3a5`), `E` (`250c7b1`, the build before persistent requests
owned their buffers) and `H` (`78fb28e`), the release candidate.

A session runs set F (`funneled`, `taskset -c 0-7`), set M (`multiple`, `taskset -c 0-7`) and
set Z (`multiple`, `taskset -c 0,2,4,6,8,10,12,14`), in that order. Set F runs the binaries as
`0.6.0` `H` `H` `0.6.0` four times, then `pre-counter` `H` `H` `pre-counter` twice, then `E` `H`
`H` `E` twice: 8 slots of `0.6.0`, 4 of `pre-counter`, 4 of `E` and 16 of `H`. Sets M and Z drop
the `E` rounds and hold 8, 4 and 12 slots. A slot whose `A/A direct iallreduce+wait` delta
exceeded 2 ns in absolute value was re-run, at most four attempts. Three such sessions ran at
least 15 minutes apart. In each session the increase is the median delta of `H` minus that of
the reference, in ns per call; the table gives the three increases and their median, and a
budget is met when the median is at most the budget plus the A/A allowance, by the rule above.
P is gated on these default builds. The increases of the two 8x arms (16 requests) and of
`persistent start+wait` (2 requests) are per request; the X limit over 16 requests is 5 plus the
allowance divided by 16, and the P limits are 15 plus the largest |A/A| of the `E` and `H`
slots, as in the persistent table above.

| Budget | Case | Level, pinning | Reference | Session increases | Median increase | Limit | Verdict |
|---|---|---|---|---|---|---|---|
| B | allreduce f64 sum | funneled, `taskset -c 0-7` | `0.6.0` | +0.70, +0.75, +0.65 | +0.70 | ≤ 1 + 1.60 = 2.60 | met |
| B | allreduce u64 bor | funneled, `taskset -c 0-7` | `0.6.0` | +0.50, +0.50, +0.50 | +0.50 | ≤ 1 + 1.60 = 2.60 | met |
| B | allgatherv u8 x64 | funneled, `taskset -c 0-7` | `0.6.0` | +0.20, +0.50, +0.80 | +0.50 | ≤ 1 + 1.60 = 2.60 | met |
| B | broadcast f64 | funneled, `taskset -c 0-7` | `0.6.0` | +0.40, +0.50, +0.45 | +0.45 | ≤ 1 + 1.60 = 2.60 | met |
| B | barrier | funneled, `taskset -c 0-7` | `0.6.0` | −0.45, −0.50, −0.40 | −0.45 | ≤ 1 + 1.60 = 2.60 | met |
| X | 8x(isend+irecv)+waitall (per request, over 16) | funneled, `taskset -c 0-7` | `pre-counter` | +3.00, +2.78, +2.58 | +2.78 | ≤ 5 + 1.60 / 16 = 5.10 | met |
| X | iallreduce+wait | funneled, `taskset -c 0-7` | `pre-counter` | +1.65, +1.85, +1.50 | +1.65 | ≤ 5 + 1.60 = 6.60 | met |
| Y | group size T=1 | multiple, `taskset -c 0-7` | `0.6.0` | +8.80, +9.30, +8.85 | +8.85 | ≤ 15 + 1.70 + 1.50 = 18.20 | met |
| Y | group rank T=1 | multiple, `taskset -c 0-7` | `pre-counter` | +9.50, +10.10, +9.70 | +9.70 | ≤ 15 + 0.60 + 1.50 = 17.10 | met |
| Z | group size T=8 | multiple, `taskset -c 0,2,4,6,8,10,12,14` | `0.6.0` | +7.10, +7.10, +7.10 | +7.10 | ≤ 30 + 1.50 + 1.50 = 33.00 | met |
| Z | group rank T=8 | multiple, `taskset -c 0,2,4,6,8,10,12,14` | `pre-counter` | +8.45, +8.40, +8.50 | +8.45 | ≤ 30 + 1.90 + 1.50 = 33.40 | met |
| P | persistent start+wait (per request, over 2) | funneled, `taskset -c 0-7` | `E` | +10.68, +10.78, +10.60 | +10.68 | ≤ 15 + 1.20 = 16.20 | met |
| P | 8x persistent start_all+wait_all (per request, over 16) | funneled, `taskset -c 0-7` | `E` | +4.94, +5.26, +4.87 | +4.94 | ≤ 15 + 1.20 = 16.20 | met |

The largest |A/A| of a kept slot over the three sessions, for `0.6.0`, `pre-counter`, `E` and
`H`, was 1.6, 0.9, 0.5 and 1.2 ns in set F; for `0.6.0`, `pre-counter` and `H`, it was 1.7,
0.6 and 1.5 ns in set M and 1.5, 1.9 and 1.5 ns in set Z. Two slots of the second session exceeded 2 ns (−2.3 ns in set F,
−2.1 ns in set M) and were re-run once each; the re-runs read −0.1 and −0.3 ns.

### 0.8.0 release check

The budgets were measured again on the release candidate on 2026-12-09, on local MPICH 4.2.3
(`ch4:ofi`), a singleton, on an i7-12700KF. Two bench binaries ran: `H0` (`ec40113`), the commit
before handles started to become plain values, which still carries the 0.7.0 request path, and
`head` (`4b3229e`), the release candidate. Both were built with one pinned toolchain, rustc
1.100.1 (20ddd0171 2026-11-25) with its bundled LLD 23.1.5 and GCC 15.2.0 (Ubuntu
15.2.0-16ubuntu1), and `readelf -p .comment` shows the same three lines on both binaries: the
toolchain alone moves some cases by several ns. `H0` is never rebuilt.

A session runs set F (`funneled`, `taskset -c 0-7`), set M (`multiple`, `taskset -c 0-7`) and
set Z (`multiple`, `taskset -c 0,2,4,6,8,10,12,14`), in that order, each as `H0` `head` `head`
`H0` four times: 8 slots of each binary per set. A session starts only when the one-minute load
is below 0.9 and at least 8 GiB of memory is available. A slot whose
`A/A direct iallreduce+wait` delta exceeded 2 ns in absolute value would have been re-run, at
most four attempts; none was. Three such sessions ran at least 15 minutes apart. In each session
a binary's value for a case is the median of its 8 slots' deltas, ferrompi minus direct. The
shim share is the head's own raw-against-shim delta, with no reference build, and the report
rows are the head's own deltas; every other row is the increase over `H0`, the head's median
delta minus that of `H0`. Rows marked per request are divided by their request count. The table
gives the three session values, to three decimals, and their median, rounded to two, which
decides the verdict.

The shim share is at most 2 ns per request plus the case's A/A allowance divided by its request
count, the allowance being the head's largest set F |A/A|. X must improve: the increase over
`H0` is at most −max(5, the larger set F allowance) ns per request. B, Y, Z and P keep their
0.7.0 limits, with `H0` in the reference's place and the allowances of these sessions. The
8-thread request row compares `8x(isend+irecv)+waitall T=8` with `H0`, which stands in for the
0.7.0 library on that case; its allowance is noise-aware, the larger of the two binaries' set Z
allowances summed and 53.10 ns, the spread of `H0`'s own session medians on the case. The two
rust/shim growth rows hold the increase over `H0` of the Rust layer's own cost above the shim to
the shim-share cap, with the larger set F allowance of the two binaries. They are not release
budgets: a row past its cap is attributed to a part of the Rust request path and reviewed.

| Budget | Case | Level, pinning | Reference | Session values | Median | Limit | Verdict |
|---|---|---|---|---|---|---|---|
| shim share | shim isend+irecv+wait (per request, over 2) | funneled, `taskset -c 0-7` | none (raw arm) | +4.275, +4.400, +4.275 | +4.28 | ≤ 2 + 1.70 / 2 = 2.85 | MISSED |
| shim share | shim 8x(isend+irecv)+waitall (per request, over 16) | funneled, `taskset -c 0-7` | none (raw arm) | +4.169, +4.263, +4.256 | +4.26 | ≤ 2 + 1.70 / 16 = 2.11 | MISSED |
| X | 8x(isend+irecv)+waitall (per request, over 16) | funneled, `taskset -c 0-7` | `H0` | −12.669, −12.309, −12.653 | −12.65 | ≤ −max(5, 1.70) = −5.00 | met |
| B | allreduce f64 sum | funneled, `taskset -c 0-7` | `H0` | −0.200, −0.200, −0.050 | −0.20 | ≤ 1 + max(0.90, 1.70) = 2.70 | met |
| B | allreduce u64 bor | funneled, `taskset -c 0-7` | `H0` | −0.300, −0.150, 0.000 | −0.15 | ≤ 1 + max(0.90, 1.70) = 2.70 | met |
| B | allgatherv u8 x64 | funneled, `taskset -c 0-7` | `H0` | −1.000, −1.150, −0.400 | −1.00 | ≤ 1 + max(0.90, 1.70) = 2.70 | met |
| B | broadcast f64 | funneled, `taskset -c 0-7` | `H0` | −0.100, −0.200, −0.050 | −0.10 | ≤ 1 + max(0.90, 1.70) = 2.70 | met |
| B | barrier | funneled, `taskset -c 0-7` | `H0` | −0.200, −0.200, −0.200 | −0.20 | ≤ 1 + max(0.90, 1.70) = 2.70 | met |
| Y | group size T=1 | multiple, `taskset -c 0-7` | `H0` | +0.100, +0.100, +0.100 | +0.10 | ≤ 15 + 0.90 + 0.80 = 16.70 | met |
| Y | group rank T=1 | multiple, `taskset -c 0-7` | `H0` | −0.200, −0.200, −0.200 | −0.20 | ≤ 15 + 0.90 + 0.80 = 16.70 | met |
| Z | group size T=8 | multiple, `taskset -c 0,2,4,6,8,10,12,14` | `H0` | −0.200, −0.200, −0.150 | −0.20 | ≤ 30 + 0.90 + 1.30 = 32.20 | met |
| Z | group rank T=8 | multiple, `taskset -c 0,2,4,6,8,10,12,14` | `H0` | −0.200, −0.200, −0.200 | −0.20 | ≤ 30 + 0.90 + 1.30 = 32.20 | met |
| P | persistent start+wait (per request, over 2) | funneled, `taskset -c 0-7` | `H0` | −1.475, −1.225, −1.325 | −1.33 | ≤ 15 + max(0.90, 1.70) = 16.70 | met |
| P | 8x persistent start_all+wait_all (per request, over 16) | funneled, `taskset -c 0-7` | `H0` | −8.512, −8.378, −8.441 | −8.44 | ≤ 15 + max(0.90, 1.70) = 16.70 | met |
| report | iallreduce+wait | funneled, `taskset -c 0-7` | none (own delta) | +11.450, +10.950, +11.650 | +11.45 | report only | report |
| report | rust/shim isend+irecv+wait (per request, over 2) | funneled, `taskset -c 0-7` | none (own delta) | +10.825, +10.775, +10.750 | +10.78 | report only | report |
| report | rust/shim 8x(isend+irecv)+waitall (per request, over 16) | funneled, `taskset -c 0-7` | none (own delta) | +9.703, +9.675, +9.331 | +9.68 | report only | report |
| report | 8x(isend+irecv)+waitall T=8 | multiple, `taskset -c 0,2,4,6,8,10,12,14` | none (own delta) | +1040.550, +932.700, +976.750 | +976.75 | report only | report |
| 8-thread requests | 8x(isend+irecv)+waitall T=8 | multiple, `taskset -c 0,2,4,6,8,10,12,14` | `H0` | −474.700, −557.450, −471.450 | −474.70 | ≤ max(0.90 + 1.30, 53.10) = 53.10 | met |
| rust/shim growth | rust/shim isend+irecv+wait (per request, over 2) | funneled, `taskset -c 0-7` | `H0` | +3.950, +3.950, +3.825 | +3.95 | ≤ 2 + 1.70 / 2 = 2.85 | PAST |
| rust/shim growth | rust/shim 8x(isend+irecv)+waitall (per request, over 16) | funneled, `taskset -c 0-7` | `H0` | +0.434, +0.519, −0.338 | +0.43 | ≤ 2 + 1.70 / 16 = 2.11 | within |

The largest |A/A| of a kept slot over the three sessions, for `H0` and `head`, was 0.9 and
1.7 ns in set F, 0.9 and 0.8 ns in set M and 0.9 and 1.3 ns in set Z.

**Interim reading.** After requests became plain values (commit `0af4aeb`), the same protocol
read the shim share at +4.33 and +4.03 ns per request, above that run's limits of 2.35 and 2.04.
Every other budget was met, and the verdict on the shim share was deferred to this check.

**First reading and the shim change that followed.** With every handle kind a plain value
(commit `7fd8f17`), the shim share read +3.65 and +4.67 ns per request, above 2.50 and 2.06. The
C shim's request path was then trimmed (commit `8e2de0e`): the wait-all now writes each request
back, settles its done flag and finds the first failed request in one pass instead of three, and
no longer zero-fills its done flags first. The single-request send, receive and wait hold only
the MPI call, the handle conversions and the compiler's default hardening, and were left alone.

**rust/shim growth.** At `0af4aeb` the single-request growth row read +3.45 ns per request
against 2.35. Two builds of that commit, one without the receive datatype that the scope stores
for each receive request and one without the scope's copy of the request handle as well, split
the row: the stored datatype accounted for 3.70 per request and the handle copy for −0.75, below
the A/A term, so the row was assigned to the stored datatype. Removing it also skipped the
receive's status conversion, which `H0` pays as well; with the conversion kept, the stored
datatype alone accounted for −0.65 per request, below the A/A term. The row was recorded, with
no change to the code. At `7fd8f17` it read +4.88 against 2.60, and at this check it reads +3.95
against 2.85; the shim change in between did not touch the receive datatype's path, and both
readings are recorded the same way.

**Verdict at the release candidate.** At `4b3229e`, X, B, Y, Z and P are met, and so is the
8-thread request row (−474.70 against 53.10); a reading of the request path at that commit
(every send and receive posting, the six completion calls and the wait-all, in the Rust layer
and the C shim) finds no process-wide object that every thread writes. The shim share misses on
both cases, +4.28 and +4.26 ns per request against 2.85 and 2.11, down from about 14.7 and 16.2
for `H0` in the same sessions. What is left in the shim around the MPI call is structural (the
handle conversions, the datatype lookup, the count checks and the handle write-back), and a
32-byte code shift with no instruction changed moved these rows by up to 0.70 ns per request.
The maintainer accepted the measured shim share for 0.8.0, and the 2 ns budget stays for later
releases.

## Design notes

- `criterion_main!` is intentionally **not** used. That macro defines its own `fn main`
  which calls `Criterion::default()` before `Mpi::init()` can run. Collective operations
  in subsequent benchmarks would then deadlock on non-root ranks because MPI was never
  initialized on them.
- Criterion's `rayon` feature is disabled (`default-features = false`). Rayon worker
  threads calling MPI without `MPI_THREAD_MULTIPLE` will abort.
- `benches/common` provides `init_mpi_for_bench` and the `lead`/`follow`/`STOP` command
  protocol: rank 0 sends a command via `lead` before each measured call, and non-root
  ranks run `follow`'s loop to stay in step with rank 0's Criterion driver until `STOP`.
