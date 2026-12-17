# Contributing to FerroMPI

This file lists the commands and policies FerroMPI's CI actually enforces.

## Getting started

1. Fork the repository.
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/ferrompi.git`.
3. Create a branch: `git checkout -b feature/my-feature`.
4. Make your changes.
5. Run the commands in [Before opening a PR](#before-opening-a-pr).
6. Push and open a pull request.

## Setup

- Rust 1.85 or newer (the MSRV: `Cargo.toml`'s `rust-version`).
- An MPI library with its development headers, and `pkg-config`. See
  [`docs/mpi-compatibility.md`](docs/mpi-compatibility.md) to choose an
  implementation and select or override it at build time.

Ubuntu/Debian:

```bash
sudo apt-get install mpich libmpich-dev pkg-config
```

macOS (not CI-tested): `brew install mpich pkg-config`

## Before opening a PR

Run every command CI runs, with its exact flags:

```bash
cargo fmt --all -- --check
bash .github/scripts/check-no-plan-leaks-test.sh
bash .github/scripts/check-no-plan-leaks.sh
bash .github/scripts/check-ffi-signatures-test.sh
python3 .github/scripts/check-ffi-signatures.py
bash .github/scripts/release-notes-test.sh
bash .github/scripts/mpich-hotfix-test.sh
bash .github/scripts/check-deny.sh   # needs cargo-deny 0.20.2, see CI

cargo clippy --all-targets -- -D warnings
cargo clippy --all-targets --features rma -- -D warnings
cargo clippy --all-targets --features slurm -- -D warnings

cargo test --lib --features slurm,rma
cargo test --lib --features rma -- --ignored   # the one unit test that initializes MPI
cargo build --examples --features rma
cargo test --doc
cargo test --doc --all-features
cargo +nightly-2026-09-30 test --doc --all-features   # enforces compile_fail error codes
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
bash .github/scripts/check-tutorial-test.sh
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
bash .github/scripts/check-tutorial.sh   # after the all-features docs: runs the tutorial's programs, checks its excerpts and links
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features --document-private-items   # after the tutorial check
RUSTDOCFLAGS="--cfg docsrs -D warnings" cargo +nightly doc --no-deps --all-features   # as docs.rs builds it
cargo package --locked --all-features

bash tests/runner_selftest.sh
bash tests/build_probe.sh

MPI_NP_LIST="2 3 4" ./tests/run_mpi_tests.sh
MPI_NP_LIST="2 3 4" ./tests/run_mpi_tests.sh rma
./tests/run_mpi_tests.sh --valgrind rma   # optional, needs valgrind
MPI_NP_LIST="2 3 4" CARGO_PROFILE_RELEASE_LTO=fat ./tests/run_mpi_tests.sh --release rma

cargo +1.85 build --locked --all-features --lib --tests --examples

cargo +nightly-2026-09-30 miri test --lib --features slurm,rma
MIRIFLAGS=-Zmiri-tree-borrows cargo +nightly-2026-09-30 miri test --lib --features slurm,rma
cargo +nightly-2026-09-30 miri test --lib --features slurm,rma -- --ignored --exact rt::tests::activate_orders_init_writes_before_a_counted_call
```

CI also runs the MPI suite against MPICH and Open MPI built for the MPI ABI (`.github/scripts/build-abi-mpi.sh`); those legs build MPI from source and are not part of the local list.

Lint policy: `clippy::all` at `-D warnings`, not pedantic strictness. Every `unsafe`
block needs a `// SAFETY:` comment (`clippy::undocumented_unsafe_blocks` is denied).
Every public item needs a doc comment (`missing_docs`, fatal under `-D warnings`).
Code under `src/` returns an `Error` instead of panicking: `clippy::unwrap_used` is
denied, and `clippy::expect_used` and `clippy::panic` warn, so CI fails on them; unit
tests are exempt. A deliberate exception is an `#[allow(clippy::NAME, reason = "...")]`
at the call site, and every `allow` states its reason
(`clippy::allow_attributes_without_reason`).

Formatting follows `rustfmt.toml` (`style_edition = "2024"`). The commit that applied
it is listed in `.git-blame-ignore-revs`; run
`git config blame.ignoreRevsFile .git-blame-ignore-revs` so that `git blame` skips it.

Shipped files (source, examples, benches, tests, docs, README, CHANGELOG) describe
behaviour, not how the work was planned: no work-item, requirement or audit-register
identifiers and no paths into planning notes. `check-no-plan-leaks.sh` enforces this;
commit messages are exempt.

`src/ffi.rs` declares the C layer's functions by hand, and a declaration that disagrees
with `csrc/ferrompi.h` still compiles and links. `check-ffi-signatures.py` (Python 3.10+,
standard library only) requires an extern for every `ferrompi_*` prototype and a
prototype for every extern, with the same parameter count and corresponding types:
`int` is `c_int`, `int32_t` is `int32_t` or `i32`, `const T*` is `*const T`, `T*` is
`*mut T`. A prototype with no Rust caller by design goes in its `UNBOUND_PROTOTYPES`,
with the reason. It also checks the `ferrompi_*` externs that `benches/ffi_overhead.rs`
declares for its shim arm; those need not cover every prototype.

To run both checks with `cargo fmt --check` before every commit, plus `check-deny.sh`
when the commit stages `Cargo.toml`, `Cargo.lock` or `deny.toml` and cargo-deny is
installed:
`ln -sf ../../.github/scripts/pre-commit .git/hooks/pre-commit`.

## Writing an MPI test

An MPI-exercising test is an `examples/test_*.rs` binary, discovered and run by
`tests/run_mpi_tests.sh`. It carries one directive comment:

```
// mpi-test: np=<N>|<N>.. [timeout=<s>] [skip-ok=<impl>[,<impl>]] [expect=abort|expect=unfinalized] [valgrind] [release]
```

and at most one:

```
// mpi-test-stderr: <literal>
```

`mpi-test-stderr` is required when `expect=` is set. `expect=unfinalized` accepts any `np`;
every rank that skips `MPI_Finalize` prints the marker, and a rank that fails prints `FAIL`
and exits 2. At `np` of 2 or more the launcher may stop the other ranks once one exits, so
run every check before dropping `Mpi` (with `common::check`) or immediately after it; the
exit status of a failing rank can be lost, and only its `FAIL` line is reliable.

Examples run in a build with debug assertions: an example may check debug-only
diagnostics, and the runner refuses to run when cargo reports the `ferrompi`
library built without them. `--release` builds in release and runs only the
examples whose directive has the `release` flag, at every `np` the directive
expands to; those examples must not depend on debug-only diagnostics. CI
runs this mode with fat link-time optimization (`CARGO_PROFILE_RELEASE_LTO=fat`).

Outcome rules:

- A run that times out, or a `--valgrind` run whose process exits 99, fails.
- A `SKIP: <reason>` line is reported as SKIP only when the running implementation
  matches one of `skip-ok`'s prefixes; otherwise it fails.
- When present, the `mpi-test-stderr` literal must appear in the run's output on
  every non-SKIP run, or the run fails.
- A run whose output contains `MPI_Finalize skipped` fails unless the example
  declares `expect=unfinalized`.
- A run whose output contains `FAIL` as a word fails in every mode, whatever
  the exit status: `mpiexec` can return 0 for a job whose ranks all exited
  non-zero, and a program that falls through to its own failure path after an
  `MPI_Abort` that returned must still fail.
- An `expect=abort` run passes when it exits non-zero with the `mpi-test-stderr`
  literal in its output. One that exits 0 after a `SKIP:` line follows the
  SKIP rule above.

`examples/common/mod.rs` has the shared helpers: `check` (aggregate a per-rank
verdict via `allreduce(Min)` and report `FAIL: <name>` from rank 0), `skip` (print
`SKIP: <reason>` from rank 0), `mpi_major` (the running library's major version),
`is_count` (match a `Count`-class MPI error), `has_mpi4_collectives` (the MPI-4
collectives capability, mirroring the C gate), `class_of` (the class of an
`Error::Mpi` result), `PAYLOAD` (four elements that truncate into a one-element
receive), and `displs_from_counts` (the exclusive prefix sum of v-collective
counts).

A check that needs a crate-private item and an initialized MPI goes into
`tests::checks_that_need_mpi` in `src/lib.rs`, or into a function it calls. It is the
only unit test that initializes MPI, so it is `#[ignore]`d and runs alone, as a
singleton, with the features CI uses: `cargo test --lib --features rma -- --ignored`.
Never pass `--include-ignored`: some of the other unit tests need a process in which
MPI was never initialized.

## Writing the tutorial

The tutorial is HTML, one page per chapter in `docs/tutorial/`, sharing
`tutorial.css` and `tutorial.js`; `docs.yml` publishes it beside the rustdoc.
A Rust block in it is either a complete program, marked with the process count
it runs at, or an excerpt of a file in this repository, marked with that file;
an output block can name the program whose lines it shows.
`.github/scripts/check-tutorial.sh` builds and runs each program under
`mpiexec`, compares the output blocks with the runs, checks that each excerpt
still matches its file, and checks that every relative link resolves; its
header gives the exact markup. An excerpt can skip lines with a comment that
starts with an ellipsis, `// …` or `/* … */`, so when a change to the source
breaks one, update the excerpt to the new code. Links into the API
reference are relative (`../ferrompi/struct.Mpi.html#method.init`), so the
check fails when an item they name is renamed or removed.

To preview a page, run the check, which copies the tutorial into
`target/doc/tutorial/`, then serve that directory:

```bash
python3 -m http.server --directory target/doc 8000
```

and open `http://localhost:8000/tutorial/`.

## Benchmarks

Benchmarks run by hand. CI runs only `ffi_overhead`, at one rank in each MPI test job, to
check that it builds and runs; it reads none of the numbers. Build without running, then launch
the compiled binary under `mpiexec` yourself — running `mpiexec cargo bench`
starts one `cargo` process per rank instead of one coordinated run:

```bash
cargo bench --no-run   # prints the path of each bench executable
mpiexec -n 2 <path to allreduce_roundtrip or persistent_vs_iallreduce> --bench
mpiexec -n 1 <path to ffi_overhead>   # ffi_overhead runs as a singleton
```

See [`benches/README.md`](benches/README.md) for the binary names and output layout.

## CI

Pull requests to `main`, and pushes to it, run:

- the test matrix (MPICH 4.2.1 and Open MPI 4.1.6, default and `rma` features),
  Open MPI 5.0.7 (`rma` only, with a ULFM check of a receive left pending by a
  process failure), the MSRV (1.85) build, the MPI Forum ABI-stubs build, the
  MPI suite on MPICH 5.0.2 and Open MPI 6.0.0rc4 built for the MPI 5 standard
  ABI, the large-count example, code coverage, the documentation and package
  build with the tutorial check, Miri over the unit tests, and a Valgrind
  memcheck run (`.github/workflows/test.yml`);
- `cargo audit`, cargo-deny and a Dependency Review
  (`.github/workflows/security.yml`); `cargo audit` and cargo-deny also run on
  pushes to `main` and monthly on a schedule;
- automatic PR labeling by changed files (`.github/workflows/pr-labels.yml`).

cargo-deny checks advisories, licenses, banned crates and sources against
`deny.toml`. `bash .github/scripts/check-deny.sh` runs the same check locally;
it needs cargo-deny 0.20.2 (`cargo install cargo-deny --version 0.20.2 --locked`).
Dependabot opens monthly update pull requests for Cargo dependencies and
GitHub Actions (`.github/dependabot.yml`), and a security update pull request
when an advisory affects a dependency.

## Changelog and releases

A user-visible change adds an entry under `## [Unreleased]` in `CHANGELOG.md`; do
not reference internal tracking IDs. The release commit renames that
heading to `## [X.Y.Z] - YYYY-MM-DD`. `.github/scripts/release-notes.sh <version>`
extracts that section; `publish.yml` runs it before publishing and fails the tag
if the section is missing or empty, and a CI fixture test requires notes for
every released heading. `publish.yml` publishes through crates.io Trusted
Publishing: its `publish` job exchanges the run's OIDC token for a crates.io
token that lasts only for the job, so publishing needs no stored crates.io token.

## Adding features

For a large or architecture-changing feature, open an issue to discuss the
approach before implementing.

## Reporting issues

Include:

- Rust version (`rustc --version`)
- MPI version (`mpiexec --version`)
- Operating system
- A minimal reproduction
- Error messages and backtraces

## License

By contributing, you agree that your contributions will be licensed under the
same license as the project (Apache-2.0).
