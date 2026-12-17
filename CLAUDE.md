# ferrompi: Development Guidelines

Project rules for Claude Code. They add only what is specific to ferrompi; general Rust
conventions come from user-level rules. Where this file and `CONTRIBUTING.md` disagree
on commands or policy, `CONTRIBUTING.md` wins.

## Project overview

- Safe, generic Rust bindings for MPI over a thin hand-written C layer. A build needs
  an MPI library with headers; `build.rs` finds it (`docs/mpi-compatibility.md`).
- Rust 2021 edition, MSRV 1.85 (`rust-version` in `Cargo.toml`). Apache-2.0.
- Features: `rma` (RMA and shared-memory windows), `slurm` (SLURM job topology); no default.
- Linux is the only CI-tested platform: MPICH 4.2, Open MPI 4.1 and 5.0, and MPICH and
  Open MPI built for the MPI 5 standard ABI.
- `Cargo.toml`'s `include` list decides what ships. A file that rustdoc pulls in with
  `include_str!` must be on it; CI's package step fails on any other example.

## Layers

```
public API          src/, every module but ffi.rs
  -> src/ffi.rs     guarded_extern! wrappers take the lifecycle guard (rt::enter, or
                    rt::enter_completion for calls that finish work already pending),
                    then call the extern in ffi::raw
  -> C shim         csrc/ferrompi.h, csrc/ferrompi.c (by-value handles, large counts)
  -> MPI library
```

`docs/architecture.md` is the internal reference. Its "Entry-point pattern" lists the
five steps of a new MPI call; `docs/tutorial/14-adding-an-mpi-call.html` follows one.

## Commands (CONTRIBUTING.md, "Before opening a PR", and `.github/workflows/test.yml`)

```bash
cargo fmt --all -- --check
bash .github/scripts/check-no-plan-leaks.sh
python3 .github/scripts/check-ffi-signatures.py

cargo clippy --all-targets -- -D warnings
cargo clippy --all-targets --features rma -- -D warnings
cargo clippy --all-targets --features slurm -- -D warnings

cargo test --lib --features slurm,rma
cargo test --lib --features rma -- --ignored   # the one unit test that initializes MPI
cargo test --doc
cargo test --doc --all-features
cargo +nightly-2026-09-30 test --doc --all-features   # enforces compile_fail error codes

RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo doc --no-deps --all-features
bash .github/scripts/check-tutorial.sh   # after the all-features docs
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features --document-private-items   # after the tutorial check
cargo package --locked --all-features
bash tests/runner_selftest.sh
bash tests/build_probe.sh
MPI_NP_LIST="2 3 4" ./tests/run_mpi_tests.sh
MPI_NP_LIST="2 3 4" ./tests/run_mpi_tests.sh rma
MPI_NP_LIST="2 3 4" CARGO_PROFILE_RELEASE_LTO=fat ./tests/run_mpi_tests.sh --release rma
cargo +1.85 build --locked --all-features --lib --tests --examples
cargo +nightly-2026-09-30 miri test --lib --features slurm,rma
bash .github/scripts/check-deny.sh   # needs cargo-deny 0.20.2
```

## Hard rules

- **Lints are errors.** CI runs clippy with `-D warnings`. `src/lib.rs` denies
  `clippy::undocumented_unsafe_blocks` and `clippy::unwrap_used`, and warns
  `clippy::expect_used`, `clippy::panic` and `clippy::allow_attributes_without_reason`,
  so `.expect()` and `panic!` in library code fail CI too. `#[cfg(test)]` relaxes
  `unwrap_used`, `expect_used` and `panic`. The policy is `clippy::all`, not pedantic.
  These attributes cover the library; examples and benches are separate crates.
- **A suppression carries a reason, at the call site.** Every `#[allow]` and `#[expect]`
  has `reason = "..."`; nothing is suppressed crate-wide except the unit-test
  exemption in `src/lib.rs`.
- **Every `unsafe` block has a `// SAFETY:` comment**, and every `unsafe fn` a
  `# Safety` section.
- **Every public item has a doc comment.** `missing_docs` is fatal under `-D warnings`.
  CI also builds the docs with `--document-private-items` under `-D warnings`, so a
  broken intra-doc link in a private item fails too.
- **rustfmt formats with `style_edition = "2024"`** (`rustfmt.toml`).
- **FFI declarations match the header.** `src/ffi.rs`, and the `ferrompi_*` externs in
  `benches/ffi_overhead.rs`, must agree with `csrc/ferrompi.h`; the compiler and linker
  do not compare them. `check-ffi-signatures.py` does, and a hook runs it after every
  edit to one of the three files. A constant shared across the FFI carries a sync
  comment on each side (`FERROMPI_OP_USER`, `MAX_OPS`, the `DatatypeTag` values):
  change both sides together.
- **Every MPI call goes through the guard.** Call `ffi::ferrompi_x`, the guarded
  wrapper. `ffi::raw::ferrompi_x` skips `rt::enter`: use it only under a token the
  caller already holds (a `Drop` behind `rt::drop_guard`), and say so beside the call.
- **Shipped files carry no plan references.** `check-no-plan-leaks.sh` scans `src`,
  `csrc`, `build.rs`, `examples`, `benches`, `tests`, `docs`, `README.md`, `CHANGELOG.md`,
  `CONTRIBUTING.md` and `Cargo.toml`. Its header lists what it rejects; `.claude/rules/comments.md` has the
  summary. This file and `.claude/` are not scanned and may name each other; a shipped
  file never cites either.
- **ADRs are append-only.** Never rewrite accepted text in `docs/adr/`. Add a dated
  `### YYYY-MM-DD — Title` entry under `## Amendments`; after each paragraph it corrects,
  put `> **Amended YYYY-MM-DD — Title.** See [Amendments](#amendments).`; and update
  both Status lines (`**Status:**` at the top, `## Status` at the end).
- **Markdown guides are doctested.** `src/doc.rs` puts the `docs/*.md` guides and the
  ADRs into rustdoc with `include_str!`, and `src/lib.rs` doctests `README.md`. A Rust
  block in any of them must compile; one that calls MPI is `no_run`.
- **The tutorial quotes the source.** `docs/tutorial/*.html` quotes files verbatim
  (`data-source="src/ffi.rs"`), and `check-tutorial.sh` fails when a quoted region
  changes. Before editing a file, run `grep -l 'data-source="<path>"' docs/tutorial/*.html`
  and update any excerpt the edit breaks in the same change; renaming an item breaks
  its API links.
- **Unit tests never initialize MPI**, except `tests::checks_that_need_mpi` in
  `src/lib.rs`, which is `#[ignore]`d and runs alone. Never pass `--include-ignored`.
- **A user-visible change adds a `CHANGELOG.md` entry** under `## [Unreleased]`.

## Layout

```
src/lib.rs               Mpi, ThreadLevel, crate lints, re-exports, checks_that_need_mpi
src/ffi.rs, rt.rs        extern declarations and guarded_extern!; lifecycle state and guard
src/comm/                Communicator by operation family; argument validators in mod.rs
src/scope.rs, request.rs, persistent.rs, message.rs, status.rs
                         nonblocking scope, Request, PersistentRequest, Message, Status
src/datatype.rs, datatype_builder.rs, op.rs
                         MpiDatatype family, CustomDatatype, op enums and UserOp
src/window.rs            RMA windows (feature rma)
src/group.rs, topology.rs, slurm.rs, error.rs; doc.rs embeds docs/*.md in rustdoc
csrc/, build.rs          the C shim; MPI detection and the C build
examples/                examples; test_*.rs are the MPI tests; common/mod.rs helpers
benches/                 run by hand; CI runs ffi_overhead once at one rank
tests/                   MPI test runner, its self-test, build probe, valgrind suppressions
docs/                    architecture.md, guides, adr/, tutorial/ (HTML)
.github/scripts/         CI gates and their fixture tests
```

## Where the rules live

- `.claude/rules/comments.md`: comments, rustdoc, the leak gate (`src`, `csrc`,
  `examples`, `benches`, `build.rs`).
- `.claude/rules/testing.md`: test tiers, MPI tests, fixture tests (`src`, `examples`,
  `tests`, `.github/scripts`, `build.rs`).
- `.claude/rules/imports.md`: imports and qualified paths (Rust files).
- `.claude/settings.json`: runs `.claude/hooks/check-ffi-signatures.sh` after each edit.
- CONTRIBUTING.md, "Writing an MPI test" and "Writing the tutorial": the MPI test
  directive and the tutorial markup.
