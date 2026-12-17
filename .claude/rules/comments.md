---
paths:
  - "src/**/*.rs"
  - "csrc/**"
  - "examples/**/*.rs"
  - "benches/**/*.rs"
  - "build.rs"
---

# ferrompi Comment and Documentation Rules

Covers every comment and doc comment in ferrompi's Rust and C code.

**Default: no comment.** A comment costs reader attention and drifts from the code
it describes. Keep the few that prevent a bug or carry a fact the code cannot show,
and delete the rest.

## Before you write a comment

1. **Refactor.** Rename, extract a well-named function, or introduce a type. A
   comment that a better name would carry is a skipped refactor.
2. **Relocate.** Put the fact where it lasts:

   | The fact is about                             | It lives in                                                 |
   | --------------------------------------------- | ----------------------------------------------------------- |
   | why this change was made                      | the commit message                                          |
   | a contract that spans files or layers         | `docs/architecture.md`, the module doc, or an ADR amendment |
   | an expected behaviour                         | a test name                                                 |
   | how the code used to work                     | git                                                         |
   | a line-local trap none of the above can carry | a short inline comment                                      |

3. **Hoist.** A clause repeated on siblings (fields, match arms, extern
   declarations) is stated once on the enclosing item. `src/ffi.rs` says once, above
   each unguarded `extern "C"` block, why those calls skip the lifecycle guard; no
   single extern repeats it.
4. **Only then comment**, in the shortest form that passes the Deletion Test.

## The Deletion Test

> Delete the comment. Reading only the code, would a competent engineer (a) introduce
> a bug, (b) "simplify" something correct into something wrong, or (c) lose a fact
> that lives outside this file: in the MPI standard, in an MPI library's behaviour,
> on the other side of the FFI, or in a test?
> None: leave it deleted. Any: restore it, then cut it to the clause that makes it so.

Worked on ferrompi code:

- "forcing it inline keeps the guard's measured cost under a nanosecond per call",
  above `#[inline(always)]` in `guarded_extern!`: without it, someone drops the
  attribute as noise (b). Keep.
- "Mirror of the C `ferrompi_status`" on `FerrompiStatus`: names the type on the
  other side of the FFI whose layout this one must match (c). Keep.
- "MPI_Waitsome returns only after a completion (MPI-4.1 §3.7.5)" in
  `csrc/ferrompi.c`: a fact from the standard that the code relies on (c). Keep.
- "different length" after `let mut recv = vec![0.0f64; 5];` in
  `reduce_mismatched_buffers_returns_buffer_size`, whose assertion spells out
  `required: 10, actual: 5`: the test name and the assertion say it. Delete.

When in doubt, delete, and put the thought in the commit message.

### It applies everywhere, not only to fields

- A doc that narrates its function's body: keep a one-line purpose and the
  `# Errors`, `# Panics`, `# Safety` and `# Dropping` sections; delete the steps.
- A comment above a call that names the callee: delete it, or rename the callee.
- Step labels or banners that fence parts of one long function: extract functions.
  Dividers between groups of extern declarations, and inside test modules, are fine.
- The same clause on several lines of one function: keep it once, where it matters.

## Protected contracts: tighten, never delete

Bloat is only noise; a deleted contract becomes an unsound call or a hang that
compiles and passes most tests. These comments stay. A cleanup pass that would remove
one reports it instead of deleting it.

- **`// SAFETY:` on every `unsafe` block** (clippy denies a missing one). It says why
  each precondition of the call holds: the caller's contract, the in-flight token that
  keeps `MPI_Finalize` from starting, the handle the type owns. `# Safety` on an
  `unsafe fn` lists what the caller must uphold (`rust_user_op_invoke` in `src/op.rs`).
- **MPI-standard citations**, with the version on the same line: `MPI-4.1 §11.2.1`,
  and a page where it helps (`MPI-4.1 §3.8.2, p.98`).
- **MPI library behaviour**, such as the error class MPICH and Open MPI report for a
  case. The code cannot show it.
- **Sync comments across the FFI**: `FERROMPI_OP_USER` ("Keep in sync"), the slot
  count that must match `MAX_OPS` in `csrc/ferrompi.c`, and the pair-type defines in
  `csrc/ferrompi.h` that must match the `DatatypeTag` discriminants. Change both sides,
  and both comments, together.
- **Guard exemptions**: the rationale above the unguarded extern blocks in
  `src/ffi.rs`, and the comment beside any `ffi::raw::` call elsewhere that names the
  token the caller already holds (`PersistentRequest`'s `Drop`). Moving an extern into
  or out of those blocks updates the rationale.
- **Rustdoc contract sections**: `# Errors`, `# Panics`, `# Safety`, `# Dropping`.
- **`reason = "..."`** on `#[allow]` and `#[expect]`, which
  `clippy::allow_attributes_without_reason` requires. It says why the change that
  would silence the lint is wrong here: `reason = "the signature mirrors the C function"`.

When the full statement lives in `docs/architecture.md` or an ADR, the inline copy may
shrink to a pointer. It never loses the invariant.

## What a surviving comment says

- **Contract**: a present-tense invariant and the plausible wrong alternative it
  forbids, naming the owning symbol. "Calls the unguarded raw wrapper (not the
  lifecycle-guarded one): `rt::drop_guard` above already handles the FFI lifecycle
  check" in `PersistentRequest`'s `Drop`.
- **Rationale**: why a non-obvious choice was made, in one clause. "X instead of Y"
  stays only while Y is still a tempting wrong simplification. In
  `rust_user_op_invoke`, a null slot aborts "rather than deref a null pointer".
- **Never**: what the next line does, how the code used to work, which change
  introduced it, or the date of a project event.

## Rustdoc

- **The `missing_docs` floor.** Every publicly reachable item needs a doc, and
  `-D warnings` makes a missing one fatal. Pay it with one terse line, put shared
  context on the type or module doc, and make an internal item `pub(crate)` instead of
  suppressing the lint. Never `#[allow(missing_docs)]`.
- **Links, not paths.** Name items with intra-doc links (``[`Error::Mpi`]``). CI builds
  the docs with and without `--document-private-items` under `-D warnings`, so a
  broken link fails even in a private item's doc.
- **Code blocks are doctests**, in rustdoc and in `README.md`, the `docs/*.md` guides
  and the ADRs. A block that calls MPI is `no_run`. A block that shows misuse the
  compiler rejects is `compile_fail,E0xxx` with the error code, which the pinned
  nightly doctest run checks.
- **C prototypes and Rust externs describe one contract.** A comment on a prototype
  in `csrc/ferrompi.h` and the doc on its extern in `src/ffi.rs` must agree; when you
  change one, read the other.

## Comment edits can break the tutorial

`docs/tutorial/*.html` quotes source regions verbatim, comments included
(`data-source="src/op.rs"`). Deleting or rewording a comment inside a quoted region
fails `check-tutorial.sh`. Before a comment cleanup, run
`grep -l 'data-source="<path>"' docs/tutorial/*.html` and update the excerpts the
cleanup breaks in the same change.

## References that cannot rot, and the leak gate

A shipped comment refers only to things that stay true: a symbol or intra-doc link, a
named test, a heading of `docs/architecture.md`, an ADR
(`adr/0005-mpi-op-create.md`, `[ADR-0006](crate::doc::adr_0006_mpi5_abi_direction)`),
or a standard section with its version. Never `file.rs:NNN`, a commit hash or the date
of a project event.

`.github/scripts/check-no-plan-leaks.sh` scans every shipped file: `src`, `csrc`,
`build.rs`, `examples`, `benches`, `tests`, `docs`, `README.md`, `CHANGELOG.md`,
`CONTRIBUTING.md` and `Cargo.toml`. It fails on:

- the words epic, ticket and sprint, "the campaign", "Fix 1", "Requirement 3", and AC
  tags;
- work-item ids (`T0NN`, `F<n>-NNN`, `W-<n>`), audit-register ids (`SND-01`,
  `COR-12`, ...), decision ids (`D-7`, "decision D-11"), `PERF-<n>`, plan ADR ids
  (`ADR-0NN`; the public `ADR-00NN` is fine) and requirement ids (`R12`);
- `plans/` paths, `MEMORY.md` and `.claude/` paths;
- "Option A" and the like outside `docs/adr/`;
- a `§` number without its source (`MPI-4.1`, `C11`, a spec, an `.md` file) on the
  same line.

So, in shipped code and docs:

- **Never cite these rule files, `CLAUDE.md`, a rule heading or a `.claude/` path.**
  The gate catches `.claude/` paths, but a bare "comments.md" or "CLAUDE.md" passes
  it, and a reader of the crate still cannot open it.
- Write the behaviour or the invariant, never the work item, register row or decision
  that produced it. When a banned token trails a contract line, cut the token and keep
  the contract.
- A test name states the property it pins. The gate reads prose, not identifiers
  (`fn regression_ticket_042` passes it), so review checks the names.
