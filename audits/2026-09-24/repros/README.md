# Repro programs: 2026-09-24 assessment evidence

These programs are the evidence behind the findings in `../findings/`. Each one shows a defect in ferrompi v0.5.0 (commit `755497b`), or confirms that a suspected problem is not real (rows marked `VER-*`).

They are meant to become regression tests during the 0.5.x plan. Once a finding is fixed and has its own test in `examples/` or `src/`, delete the matching repro.

> **Warning.** Many of these programs deliberately corrupt the heap, write outside buffer bounds, hang, or abort.
> - Run them only by hand, one at a time.
> - Wrap anything that can hang in `timeout`.
> - Never run them in CI as-is.

## Prerequisites

- **MPI:** results were collected with MPICH 4.2.3 installed at `/opt/mpich` (ch4:ofi, one node, x86_64 Fedora).
- **Library path:** `build.rs` does not embed an RPATH, so export the MPI paths first:
  ```bash
  export PATH=/opt/mpich/bin:$PATH
  export LD_LIBRARY_PATH=/opt/mpich/lib:$LD_LIBRARY_PATH
  ```
- **Tools:** `valgrind` for the rows that say so, and `clang` for the cross-target layout probe.

## Building

Building the non_exhaustive cast check:

```bash
rustc --edition 2021 --crate-type lib --crate-name lib_ne api-checks/lib_ne.rs --out-dir /tmp/ne
rustc --edition 2021 api-checks/main_ne.rs --extern lib_ne=/tmp/ne/liblib_ne.rlib -o /tmp/ne/main_ne && /tmp/ne/main_ne
```

## Program index

Finding IDs refer to `../findings/`. In the "How to run" column, `np` is the `mpiexec -n` value, and "valgrind" means the finding was confirmed by running `mpiexec -n <np> valgrind ./prog`.

### api-checks/: `#[non_exhaustive]` cast check

| Program | Finding | What it does | How to run | Observed | Expected |
|---|---|---|---|---|---|
| `api-checks/lib_ne.rs` + `api-checks/main_ne.rs` | ARC-02 | A downstream crate casts a `#[non_exhaustive] #[repr(i32)]` enum from another crate with `as i32` | two `rustc` invocations (see Building) | Compiles and prints `0` on rustc 1.95. Adding `#[non_exhaustive]` to `DatatypeTag`/`ReduceOp` does not break numeric casts; only the documented discriminant "contract" is a lock-in | Reference only |

## Retired crates

`c-shim/` and `perf/` were removed after v0.7.0. `benches/ffi_overhead.rs` now carries their measurements: the raw → C shim → Rust split of the request cases and the 8-thread request case. Their VER programs are covered by `examples/test_group_basic.rs` (Test 6), `examples/test_collectives.rs` (Test 9) and `examples/test_after_finalize.rs`, or are obsolete. `tools/ffi_cmp.py` went with them: `.github/scripts/check-ffi-signatures.py` replaces it. To read a retired program, run `git show e57a29b:audits/2026-09-24/repros/<crate>/<path>`.

## evidence/

| File | What it shows |
|---|---|
| `r11.out` | Historical: output of the `soundness` r11 program, deleted when SND-13 was marked fixed. Rank 1 never observes the flag |
| `bt.out` | VER: last iteration of a 300× stress run (`--test-threads=2`) of the `buffer_attach`/`buffer_detach` unit tests in `src/lib.rs`. 4 passed, 0 failures across all 300 iterations; the shared `ATTACHED_BUFFER` static does not race in practice |

Not archived:
- Criterion output from `cargo bench` (`ffi_overhead` and the 1 MiB `persistent_vs_iallreduce` runs behind PRF-03 and PRF-04). The PRF-04 figure at 1 MiB, 2 ranks, 100 iterations was persistent 14.77 ms vs `iallreduce` 14.68 ms.
- The rustc 1.74 MSRV check, which was run against a scratch copy of the repo.
