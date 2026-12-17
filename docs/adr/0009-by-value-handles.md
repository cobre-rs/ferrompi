# ADR-0009: By-Value Handles

**Status:** Accepted — 2026-12-09; amended 2026-12-17
**Date:** 2026-12-09
**Deciders:** Rogerio Alves
**Supersedes:** ADR-0002 (`docs/adr/0002-handle-tables.md`)

## Context

Through 0.7.0 the C shim in `csrc/ferrompi.c` kept every MPI handle in a fixed table
and Rust held an index into it: communicators (256 slots), requests (16,384),
windows (256), groups (63), derived datatypes (64) and user ops (16). Every
nonblocking call claimed a request slot and every completion released it. At
`Mpi`'s drop, `ferrompi_finalize` swept the tables to free whatever was left
before it called `MPI_Finalize`.

The tables cost more than the handles they held:

- **Stale indices.** A slot index outlives the object it named. After a release, the
  same index can name a different object, so ADR-0002 had to add handle generations
  to tell them apart.
- **A per-request cost.** The claim and the release ran on every nonblocking call, on
  an atomic path that ADR-0002 measured under contention.
- **Fixed caps.** A program with more than 16,384 requests in flight, or more than 63
  groups, got a table-full error that no MPI library would have raised.
- **The finalize sweep.** The shim had to know every live object of every kind to free
  it, which is per-handle state in C.
- **The standard ABI.** The MPI 5.0 standard ABI (ADR-0006) gives every handle a
  defined representation. A table index adds a translation layer that the library's
  own handle makes unnecessary.

The library's handle itself is small enough to cross the FFI: an integer in MPICH, a
pointer in Open MPI and in the standard ABI. This ADR records the design that holds
the handle by value and keeps no table.

## Decision

1. **Every handle is an `int64_t` (`i64` in Rust).** For a communicator, request,
   window, group, derived datatype, user op and matched message, the shim zero-fills
   an `int64_t` and `memcpy`s `sizeof(MPI_X)` bytes into it, and back the same way.
   One `_Static_assert(sizeof(MPI_X) <= sizeof(int64_t))` per kind stops the build
   against a library whose handle is larger. Predefined datatypes and ops stay
   `int32_t` tags that the stateless `get_datatype` and `get_op` switches resolve.
   Rust adds no typedef, newtype, trait or macro layer. The encoding is private to
   the crate (`mod ffi` is private and `ferrompi.h` is not installed), so a later
   encoding can replace it without a change a user can see.

2. **`-1` is the one null value.** It is `FERROMPI_HANDLE_NULL` in C and
   `ffi::NULL_HANDLE` in Rust, and code compares it only with `==`. The shim maps
   `MPI_COMM_NULL`, `MPI_REQUEST_NULL` and `MPI_GROUP_NULL` to and from it, and maps a
   completion shim's receive-datatype argument of `-1` to `MPI_DATATYPE_NULL`. A
   posting shim never returns `-1`. No live handle encodes as `-1`, by case:
   - MPICH: a 4-byte integer handle is zero-extended, so it is never all ones.
   - Open MPI: a handle is an aligned pointer, which is never all ones.
   - MPI 5.0 ABI, predefined handles: the values are small integers.
   - MPI 5.0 ABI in MPICH's build, user handles: a user handle may be an integer
     sign-extended to pointer width, and its object-kind bits exclude all ones.

3. **Predefined handles need no table either.** `ferrompi_comm_world` reads
   `MPI_COMM_WORLD` once, before activation, and Rust caches it in the write-once
   static `WORLD`; `Communicator`'s drop skips the FFI call for it. The C
   `ferrompi_group_free` guards `MPI_GROUP_EMPTY` and `MPI_GROUP_NULL` against the
   `mpi.h` constants, so it returns success for them without an MPI call. An empty
   `Group`'s drop passes the lifecycle guard like any other `Group`.

4. **A nonblocking request has one ownership token.** The `MPI_Request` lives in two
   copies: `Request.handle` and a slot of its scope's registry. The slot's used bit
   plus `Request.completed` is the single token. A value reaches MPI only from a
   `Request` that is not completed and whose slot is used, or from the scope's pass
   over the used slots after every `Request` of the scope is gone. Slot identity is
   by index, never by value, because requests to `MPI_PROC_NULL` can share a value.
   `PersistentRequest` holds its handle alone and stores the value the shim writes back
   after every wait and test; its drop frees nothing when the handle is `-1`.

5. **Completion writes back on every path.** `ferrompi_wait` and `ferrompi_test` take
   the request as `int64_t*`, in and out, and write `-1` back whenever MPI nulled
   it, whatever the return code. The batch calls copy the entries into a native
   `MPI_Request` scratch (on the stack up to 64 entries, on the heap above), map `-1`
   to `MPI_REQUEST_NULL`, call MPI and write every entry back whatever the return code.
   They never cast the `int64_t` array to `MPI_Request*`: that breaks strict aliasing,
   and an MPICH request is 4 bytes. `ferrompi_request_free` returns success on `-1`
   without calling MPI. The write-back holds on the error path because Open MPI's
   `MPI_Wait` and `MPI_Test` free a failed request, a persistent one included, and
   null the caller's handle. A wait that did not write back would leave
   `PersistentRequest` holding a freed value.

6. **`REGISTRY` owns the user-op slots.** The Rust `REGISTRY` in `src/op.rs` (16
   `AtomicPtr` slots) is the only owner: a slot goes from null to its closure by
   compare-and-swap with Release ordering. The 16 trampolines stay in C.
   `ferrompi_op_create_user` writes the `MPI_Op` by value and `ferrompi_op_free` only
   frees it. `OpRegistration` has a hand-written `Debug` that prints only the slot, so
   `CollectiveOp`'s `Debug` never prints the `MPI_Op`. The cap of 16 and
   `ResourceExhausted { resource: Operation }` stay.

7. **The error surface shrank, and a window leak has its own flag.** `ResourceKind`
   keeps only `Operation`; the six table-full return codes are gone.
   `ferrompi_win_allocate` and `ferrompi_win_allocate_shared` report a window that MPI
   created but ferrompi could not zero through an `int32_t* leaked` out-flag, and not
   through an in-band handle value. An in-band value would be a second sentinel in
   the by-value handle space beside `-1`, and `-1` is the only value the
   non-collision argument of item 2 covers. `ferrompi_win_create` has no leak path and
   takes no flag.

8. **Finalize is stateless.** `ferrompi_finalize` is `MPI_Finalize` and nothing else.
   `ferrompi_init_thread` maps the thread level, calls `MPI_Init_thread`, sets
   `group_calls_overlap` and installs `MPI_ERRORS_RETURN` on `MPI_COMM_WORLD` and
   `MPI_COMM_SELF`. The only shim state left is `group_mutex` plus
   `group_calls_overlap`. A communicator, group, derived datatype, user op or inactive
   persistent request still alive at `Mpi`'s drop is left to `MPI_Finalize`, which
   MPI-4.1 §11.2.2 does not require to free it. Active persistent requests, matched
   messages, live windows and an open scope still make `Mpi` skip `MPI_Finalize`, as
   before.

## Consequences

- No cap applies except the 16 user ops. Requests, communicators, windows, groups and
  derived datatypes are bounded only by what the MPI library allows.
- The C layer makes no per-request claim or release. A request crosses as the library's
  own handle and returns to Rust as one.
- One Rust API runs across implementations, now including run-time ABI builds: the same
  `i64` carries an MPICH integer, an Open MPI pointer or a standard ABI handle.
- What a library's `MPI_Finalize` does with objects left to it is the library's
  choice. ferrompi no longer promises to free them first.
- The two copies of a nonblocking request make the ownership token of item 4 a
  contract that every completion path must keep.
- The cost of the design is measured in `benches/README.md`, section "0.8.0 release
  check"; this ADR restates no number.

> **Amended 2026-12-17 — Release-check record moved.** See [Amendments](#amendments).

## Alternatives considered

- **Per-kind C typedefs and Rust newtypes.** Rejected: it adds a type per kind across
  about 150 externs and every call site, for a check that no defect asked for.
- **A uniform encoding of predefined datatypes and ops too.** Rejected: it re-signs
  about 164 shim functions for no gain, because the stateless switches already resolve
  the `int32_t` tags.
- **No sentinel, reading nullness from a rank of `-1`.** Rejected: it ties a second
  field to the null test.
- **The registry slot as the single owner of a request.** Rejected: it puts an
  indirection on every wait and test.
- **Passing the `int64_t` array to MPI in place.** Rejected: it breaks strict aliasing,
  and an MPICH request is 4 bytes.
- **Writing back on the batch calls only.** Rejected: Open MPI nulls a failed request on
  the single-request calls too, so `PersistentRequest` would hold a freed value.
- **Storing the `MPI_Op` in C per trampoline.** Rejected: it is per-handle C state
  again.
- **Dynamic trampolines.** Rejected: they would remove the cap of 16, which is out of
  scope here.
- **A sweep over a per-kind live list at finalize.** Rejected: it is per-handle C state
  again.

## Amendments

### 2026-12-17 — Release-check record moved

`benches/README.md` no longer has the section "0.8.0 release check": it gives only the
measurements of the current release. The release check that measured this design's cost is
in `git show v0.8.0:benches/README.md`.

## Status

Accepted — 2026-12-09; amended 2026-12-17.
