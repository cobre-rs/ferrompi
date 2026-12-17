---
paths:
  - "src/**/*.rs"
  - "examples/**/*.rs"
  - "benches/**/*.rs"
  - "build.rs"
---

# ferrompi Import Rules

How Rust code in ferrompi names an item from another module: a `use` import or a
qualified path.

## Default: import what a signature names

A type, trait or function named in a signature (parameters, return type, a `pub` or
`pub(crate)` field, a type alias, a trait or trait-impl method) is imported and
written bare. A name used more than once in a file should be imported too; that part
is a guideline.

`rust_user_op_invoke` in `src/op.rs` writes `std::ffi::c_int` twice in its signature,
in a file that imports `c_void` from `std::os::raw`: import `c_int` beside `c_void`
and write it bare.

## Where a qualified path is right

- **A name collision in the file.** Qualify the rarer name; do not add an `as` alias.
  ferrompi's own `ffi` module is the common case: a file with `use crate::ffi;` cannot
  also `use std::ffi;`, so it imports the C types it needs by name
  (`use std::ffi::c_void;`).
- **A macro body.** A path in a `macro_rules!` body resolves where the macro expands,
  so `guarded_extern!` writes `crate::rt::begin_call` and takes
  `crate::rt::enter` as a full path. Keep full `crate::` paths in macro bodies.
- **A single use deep in a large test module**, such as `crate::ffi::NULL_HANDLE` in
  `checks_that_need_mpi`. Never in a signature.
- **A doc example** that shows the full path on purpose.

## Calls into the C layer stay module-qualified

Import the module, not the shims: `use crate::ffi;`, then `ffi::ferrompi_allreduce(..)`.
The `ffi::` prefix marks each crossing into C at the call site, and resolves to the
guarded wrapper. `ffi::raw::` holds the unguarded declarations: never import from it,
so every bypass of the guard stays visible as `ffi::raw::ferrompi_*`. Types and
constants of `ffi` may be imported by name (`use crate::ffi::FerrompiStatus;`).

## Extern declarations use the bare C type names

In the `extern "C"` blocks of `src/ffi.rs` and `benches/ffi_overhead.rs`, write each
parameter and return type with a name `check-ffi-signatures.py` knows: `c_int`,
`c_char`, `c_void`, `c_double`, `int32_t`, `int64_t`, `i32`, `i64`, `u8`, `f64`,
`FerrompiStatus`, `FerrompiComm`, behind `*const` or `*mut`. The check reports any
other spelling, `std::ffi::c_int` included, as a type it cannot read.

## Prelude collisions: import the module, qualify one level

ferrompi has its own `Result` alias (`crate::error::Result`), which most files import.
In a `Display` or `Debug` impl, import `std::fmt` and write `fmt::Formatter<'_>` and
`fmt::Result`, as `impl fmt::Display for TopologyInfo` in `src/topology.rs` does.
Importing `std::fmt::Result` bare would shadow the crate's `Result`, and an `as` alias
hides which one is meant. The `Debug` impls in `src/op.rs` and
`src/datatype_builder.rs` spell out `std::fmt::Formatter<'_>` and `std::fmt::Result`;
move them to this form when you touch them.

## Canonical paths

- Examples and benches are separate crates and see only the public API. Import from
  the crate root: `use ferrompi::{Mpi, ReduceOp};`. Every module but `doc` and
  `slurm` is private.
- Inside the crate, import from the module that defines the item
  (`use crate::error::{Error, Result};`, `use crate::datatype::MpiDatatype;`), as most
  files do.

## Feature-gated imports carry the gate

An import whose every use sits behind `#[cfg(feature = "rma")]`,
`#[cfg(feature = "slurm")]` or the target `cfg` of `LongInt` and `LongDoubleInt` carries
the same attribute: the tests in `src/datatype.rs` write
`#[cfg(feature = "rma")] use super::AtomicMpiDatatype;`. CI runs clippy with
`-D warnings` for the default, `rma` and `slurm` feature sets, so an import that
ignores the gate fails one of them as unresolved or unused.

## No wildcard imports

No `use path::*;`, in test modules too: a test module imports the items it uses by
name (`use super::Group;` in `src/group.rs`), as every test module in `src/` does
today. The one wildcard is `use super::*;` in the `raw` module that `guarded_extern!`
generates in `src/ffi.rs`: generated code that must see every type its extern
declarations name. It is not a test module, and it stays.

## Order is rustfmt's

`rustfmt.toml` sets `style_edition = "2024"`, which decides the order of `use` items
and of the names inside braces. Do not hand-sort against it; CI's
`cargo fmt --all -- --check` fails on any difference.

## Not required

Rewriting a test module's existing qualified paths as imports is a should, not a
must. Do it when you touch the file for another reason.
