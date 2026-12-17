---
paths:
  - "src/**/*.rs"
  - "examples/**/*.rs"
  - "tests/**"
  - ".github/scripts/**"
  - "build.rs"
---

# ferrompi Testing Rules

How ferrompi is tested. This file adds what is specific to ferrompi: its test
tiers, the MPI test runner and the fixture tests of its scripts.

## Use the cheapest tier that catches the regression

| Tier              | Catches                                                                                                | Lives in                                                                                                                                      | Runs with                                      |
| ----------------- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| Compile time      | layout drift, API misuse                                                                               | `const _: () = assert!(..)` on the `#[repr(C)]` mirrors in `src/ffi.rs`; `_Static_assert` in `csrc/ferrompi.h`; `compile_fail,E0xxx` doctests | build, doctests                                |
| Static gates      | an extern that disagrees with the header; plan references                                              | `check-ffi-signatures.py`, `check-no-plan-leaks.sh`                                                                                           | pre-commit, CI                                 |
| Unit tests        | argument checks, error mapping, state that changes before the first FFI call                           | `#[cfg(test)] mod tests` in `src/`                                                                                                            | `cargo test --lib`, Miri                       |
| The MPI unit test | a crate-private item that needs a live MPI                                                             | `tests::checks_that_need_mpi` in `src/lib.rs`                                                                                                 | `cargo test --lib --features rma -- --ignored` |
| Doctests          | public examples compile; misuse fails to compile                                                       | rustdoc, `README.md`, `docs/*.md`, ADRs                                                                                                       | `cargo test --doc`                             |
| MPI tests         | behaviour that depends on MPI: data movement, completion, finalize, thread levels, library differences | `examples/test_*.rs`                                                                                                                          | `tests/run_mpi_tests.sh`                       |
| Tutorial programs | the tutorial still runs and prints what it shows                                                       | `docs/tutorial/*.html`                                                                                                                        | `check-tutorial.sh`                            |

Take the first row that can see the bug. A new buffer-length check is a unit test on
`test_comm`; a new shim needs an MPI test; a new `#[repr(C)]` field needs an offset
assert on both sides of the FFI.

## Unit tests do not reach MPI

- A unit test covers only code that returns before the first FFI call. Build the
  receiver from a stub: `test_comm(rank, size)` in `src/comm/mod.rs`, whose handle is
  `NULL_HANDLE` so its `Drop` makes no FFI call, or `stub_mpi()` in `src/lib.rs`'s
  tests. Anything past the FFI call belongs in an MPI test.
- CI runs the unit tests under Miri, with stacked and with tree borrows. A test that
  calls the C layer carries `#[cfg_attr(miri, ignore = "calls the C layer")]`.
- The tests of one binary run on parallel threads of one process. A test that touches
  process-wide state (`ATTACHED_BUFFER` in `src/lib.rs`, the user-op `REGISTRY`, the
  lifecycle state in `src/rt.rs`) covers all its cases in one test, so no other test
  interleaves (`buffer_attach_detach_guards_refuse_misuse`).
- Other unit tests need a process in which MPI was never initialized, so
  `checks_that_need_mpi` is the only one that initializes it. Add a new check to it, or
  to a function it calls; never add a second `#[ignore]`d MPI test. Run ignored tests
  with `-- --ignored`, never `--include-ignored`. (`src/rt.rs` has one more ignored
  test, which runs alone under Miri by its exact name.)

## MPI tests

- An MPI test is an `examples/test_*.rs` binary with one `// mpi-test:` directive;
  `tests/run_mpi_tests.sh` discovers it. The directive grammar and the outcome rules
  are in CONTRIBUTING.md, "Writing an MPI test". Read them before writing one.
- `tests/` holds no `*.rs` files: an MPI test needs `mpiexec` at chosen process
  counts, which `cargo test` cannot provide.
- MPI initializes once per process. A test that needs its own thread level, a
  finalize path, an abort (`expect=abort`) or an exit without `MPI_Finalize`
  (`expect=unfinalized`) needs its own binary. Otherwise add the check to the
  `test_*.rs` that covers the same subject: each binary is built, then launched at
  every `np` in `MPI_NP_LIST`.
- Report each verdict through `common::check(&world, ok, "name")`, which agrees the
  verdict across ranks with `allreduce(Min)` and prints `FAIL: name` from rank 0. The
  runner fails any run whose output has `FAIL`, because `mpiexec` can return 0 for a
  job whose ranks failed. Run every check before dropping `Mpi`.
- A library that lacks a feature prints `SKIP:` through `common::skip`, and the
  directive names that library in `skip-ok=`; a SKIP from any other library fails.
  `common::has_mpi4_collectives` and `common::mpi_major` decide whether to skip.
- Examples build with debug assertions. Add the `release` flag only to an example that
  does not depend on debug-only diagnostics.
- An `rma`-only example also needs an `[[example]]` entry with
  `required-features = ["rma"]` in `Cargo.toml`.

## Assert behaviour, not incidentals

- Match the `Error` variant and its fields:
  `matches!(result, Err(Error::BufferSize { arg: "recv", required: 10, actual: 5 }))`,
  not `result.is_err()`.
- Across MPI libraries, assert the error class (`common::class_of`, `common::is_count`),
  the data that arrived and the state of the request. Never assert an MPI error
  string, an MPI error code or a handle value: they differ between MPICH and Open MPI.
- An expected value states its source: a C define (`datatype_tag_values_match_c_defines`),
  a rule of the standard, or arithmetic written in the test. A value copied from a run
  pins whatever the code did, defects included.

## See it fail first

- Unit test: run `cargo test --lib <name>` on the unfixed code and see it fail for
  the reason you expect.
- MPI test: build and launch it by hand before the fix, and see `FAIL: <name>` for
  the reason you expect. Add `--features rma` to the build for an `rma` example:

  ```bash
  cargo build --example test_x
  mpiexec -n 2 target/debug/examples/test_x
  ```

- Gate script: add the fixture case first and see its fixture test report it.

## Scripts have fixture tests

A change to a script's behaviour adds a fixture case in the same change.

| Script                                    | Fixture test                                   |
| ----------------------------------------- | ---------------------------------------------- |
| `.github/scripts/check-no-plan-leaks.sh`  | `.github/scripts/check-no-plan-leaks-test.sh`  |
| `.github/scripts/check-ffi-signatures.py` | `.github/scripts/check-ffi-signatures-test.sh` |
| `.github/scripts/check-tutorial.sh`       | `.github/scripts/check-tutorial-test.sh`       |
| `.github/scripts/check-deny.sh`           | `.github/scripts/check-deny-test.sh`           |
| `.github/scripts/release-notes.sh`        | `.github/scripts/release-notes-test.sh`        |
| `.github/scripts/mpich-hotfix.sh`         | `.github/scripts/mpich-hotfix-test.sh`         |
| `tests/run_mpi_tests.sh`                  | `tests/runner_selftest.sh`                     |
| MPI detection in `build.rs`               | `tests/build_probe.sh` (needs `mpicc`)         |

`check-ffi-signatures-test.sh` edits copies of `src/ffi.rs`, `csrc/ferrompi.h` and
`benches/ffi_overhead.rs`, and fails when one of its edits no longer applies. A
change to those files can therefore need a matching change to that fixture test.

## Benchmarks are not tests

Benchmarks run by hand (CONTRIBUTING.md, "Benchmarks"). CI runs `ffi_overhead` once
at one rank to see that it builds and runs, and reads none of its numbers. Prove a
behaviour with a test, not a bench.
