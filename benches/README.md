# ferrompi Benchmarks

This directory holds three [Criterion](https://github.com/bheisler/criterion.rs)-adjacent
benchmarks for ferrompi's MPI paths. They measure ferrompi on MPICH and are not packaged
with the crate. CI runs only `ffi_overhead`, at one rank in each MPI test job, to check that
it builds and runs; it reads none of the numbers.

The measured results below are for ferrompi 0.8.0. The measurements and overhead checks of
earlier releases, up to the 0.8.0 release check, are in this file's history:
`git show v0.8.0:benches/README.md`.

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

Build the bench binaries first; cargo prints the path of each one on an `Executable` line:

```
cargo bench --no-run
```

Then launch the printed executable under `mpiexec`:

```
mpiexec -n 2 <path to allreduce_roundtrip> --bench [--quick] [--noplot]
mpiexec -n 2 <path to persistent_vs_iallreduce> --bench [--quick] [--noplot]
mpiexec -n 1 <path to ffi_overhead>
```

A script can ask cargo for one path, as CI does:

```
cargo bench --bench ffi_overhead --no-run --message-format=json \
  | jq -r 'select(.executable != null and .target.name == "ffi_overhead") | .executable'
```

`ffi_overhead` can also run as a singleton with `cargo bench --bench ffi_overhead`.

Launching `cargo bench` itself under `mpiexec` is **wrong**: each rank would start its own
`cargo` process (and its own Criterion driver) instead of two ranks of one MPI job running
the same binary, so `cargo bench` must never be the command handed to `mpiexec`.

If Open MPI refuses to oversubscribe cores on a single-host machine, add `--oversubscribe`
to the binary invocation:

```
mpiexec --oversubscribe -n 2 <path to allreduce_roundtrip> --bench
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

**Measured results.** ferrompi 0.8.0 on 2026-12-17, built with rustc 1.100.1: np 2, three
full runs, local MPICH 4.2.3 (`ch4:ofi`, shared memory) on an i7-12700KF, pinned with
`taskset -c 0-7`. ns per allreduce is Criterion's middle `time:` estimate divided by 100,
the median of the three runs. "Faster by" is reported only when all three persistent runs
are below all three iallreduce runs; otherwise "none".

| Size | persistent / iallreduce | faster by |
|---|---|---|
| 8 B | 358 / 529 ns | 32 % |
| 64 B | 365 / 543 ns | 33 % |
| 512 B | 440 / 629 ns | 30 % |
| 4 KiB | 1.22 / 1.56 µs | 22 % |
| 32 KiB | 6.24 / 6.51 µs | 4 % |
| 256 KiB | 28.01 / 28.35 µs | none |
| 1 MiB | 158.87 / 158.10 µs | none |

On MPICH at 2 ranks, a persistent allreduce was 22–33 % faster per call than `iallreduce`
up to 4 KiB, 4 % faster at 32 KiB, and no faster from 256 KiB.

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
ferrompi. The `T=8` cases are meant to run pinned with one thread per physical core: on a
machine whose sibling hardware threads are numbered in pairs (0-1, 2-3, …), that is
`taskset -c 0,2,4,6,8,10,12,14`.

`8x(isend+irecv)+waitall T=8` runs only at `multiple` and only where the raw arm runs, and each
of its 8 threads uses its own duplicated communicator, on which it posts 8 receives and 8 sends
to itself and then one wait-all, 5 000 times. It is meant to run pinned like the `T=8` group
cases.

The `scope empty` cases time `ferrompi::scope` around an empty closure, 200 000 scopes per
thread, with the same `T=n` rounds. They have no direct arm: there is no `MPI_*` call to
compare with, and the scope holds no request, so the time is the scope's own open and close.

**Thread level.** The environment variable `FERROMPI_BENCH_LEVEL` selects the level MPI
is initialized with: `funneled` (the default when unset) or `multiple`. Any other value
panics with `FERROMPI_BENCH_LEVEL must be funneled or multiple, got <value>`. If the
library grants a different level than requested, the bench prints
`ffi_overhead: <level> not provided; skipped` and exits 0. The eleven original cases, the
two `T=1` group cases, `scope empty T=1` and the four request cases with a shim arm run at
either level, 18 case lines at `funneled`; `multiple` adds the four `T=4` and `T=8` group
cases, `scope empty T=8` and `8x(isend+irecv)+waitall T=8`, 24 case lines.

```
FERROMPI_BENCH_LEVEL=multiple mpiexec -n 1 <path to ffi_overhead>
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

**Measured results.** ferrompi 0.8.0 on 2026-12-17, built with rustc 1.100.1: local MPICH
4.2.3 (`ch4:ofi`) on an i7-12700KF, `mpiexec -n 1`, seven runs per level. The `funneled`
runs were pinned with `taskset -c 0-7`, the `multiple` runs with
`taskset -c 0,2,4,6,8,10,12,14`, one thread per physical core. Values are medians over the
seven runs, in ns per call: the direct arm's time, and the delta, ferrompi minus direct. In
the `shim` rows the direct arm is the raw arm, so the delta is the C layer's share; in the
`rust/shim` rows it is the shim arm, so the delta is the Rust layer's share above the C
layer. `n/a` marks a case the level does not run.

| Case | funneled: direct | funneled: delta | multiple: direct | multiple: delta |
|---|---|---|---|---|
| A/A direct iallreduce+wait (noise floor) | 24.4 | +0.1 | 24.0 | +0.6 |
| allreduce f64 sum | 15.6 | +1.8 | 15.6 | +5.8 |
| allreduce u64 bor | 15.7 | +1.8 | 16.3 | +4.8 |
| allgatherv u8 x64 | 14.8 | +4.8 | 15.1 | +9.2 |
| broadcast f64 | 3.4 | +1.3 | 3.4 | +10.6 |
| barrier | 1.9 | +1.3 | 2.1 | +10.8 |
| isend+irecv+wait | 50.8 | +29.2 | 107.2 | +75.9 |
| 8x(isend+irecv)+waitall | 415.8 | +226.2 | 861.3 | +397.5 |
| iallreduce+wait | 24.1 | +10.9 | 24.0 | +29.0 |
| persistent start+wait | 48.2 | +29.7 | 104.8 | +71.4 |
| 8x persistent start_all+wait_all | 424.7 | +71.7 | 869.3 | +92.7 |
| group size T=1 | 3.0 | +2.1 | 3.0 | +11.2 |
| group rank T=1 | 2.8 | +4.1 | 2.8 | +14.2 |
| group size T=4 | n/a | n/a | 3.0 | +8.8 |
| group size T=8 | n/a | n/a | 3.0 | +8.9 |
| group rank T=4 | n/a | n/a | 3.0 | +12.4 |
| group rank T=8 | n/a | n/a | 3.0 | +12.3 |
| shim isend+irecv+wait | 50.7 | +8.6 | 106.8 | +5.5 |
| shim 8x(isend+irecv)+waitall | 417.5 | +72.7 | 868.1 | +55.0 |
| rust/shim isend+irecv+wait | 59.9 | +23.3 | 112.2 | +71.8 |
| rust/shim 8x(isend+irecv)+waitall | 490.9 | +158.4 | 930.6 | +347.2 |
| 8x(isend+irecv)+waitall T=8 | n/a | n/a | 53170.8 | +1349.7 |

The A/A delta of every run stayed between −0.7 and +0.7 ns at `funneled` and between −0.5 and
+1.0 ns at `multiple`.

At `multiple` each call through ferrompi also counts itself in and out of its thread's shard
of an in-flight counter, which adds about 9 ns per call here: a barrier adds 1.3 ns at
`funneled` and 10.8 ns at `multiple`. MPICH's own request path costs about twice as much at
`multiple` as well: the direct `isend+irecv+wait` takes 50.8 ns at `funneled` and 107.2 ns
at `multiple`.

With one thread per physical core the cost per call does not grow from one thread to eight:
`group size` adds 11.2 ns at T=1 and 8.9 ns at T=8, and an empty scope takes 10.8 ns at both
(3.2 ns at `funneled`). Under `taskset -c 0-7`, which on this machine puts two threads on
each of four cores, the 8-thread rows read higher: `group size T=8` adds 15.7 ns to a direct
4.7 ns, and an empty scope takes 21.2 ns.

`8x(isend+irecv)+waitall T=8` is the noisiest case: its delta ranged from +920.5 to
+1680.6 ns across the runs, 1.7–3.2 % of the direct arm's 53 µs.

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
