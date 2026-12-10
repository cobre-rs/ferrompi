# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0] - 2026-12-10

### Breaking Changes

- **The deprecated `numa` feature alias is removed.** It meant `slurm` plus
  `rma` since 0.7.0. Migration: replace `features = ["numa"]` with
  `features = ["slurm", "rma"]`.
- **A derived datatype is no longer held in a 64-slot table.** A
  `CustomDatatype` owns its committed `MPI_Datatype` outright, so its
  constructors never return `Error::ResourceExhausted`, and
  `ResourceKind::Datatype` is removed. Migration: delete any match arm that
  names `ResourceKind::Datatype`.
- **Requests are no longer held in a 16,384-slot table.** A request is the
  `MPI_Request` the library returned, passed by value, so no nonblocking or
  persistent call returns `Error::ResourceExhausted`, and
  `ResourceKind::Request` is removed. Migration: delete any match arm that
  names `ResourceKind::Request`.
- **Communicators are no longer held in a 256-slot table.** A communicator is
  the `MPI_Comm` the library returned, passed by value, so no constructor
  returns `Error::ResourceExhausted` for a full table, and
  `ResourceKind::Communicator` is removed. Migration: delete any match arm that
  names `ResourceKind::Communicator`.
- **Groups are no longer held in a 63-slot table.** A group is the
  `MPI_Group` the library returned, passed by value, so no group constructor
  returns `Error::ResourceExhausted` for a full table, and
  `ResourceKind::Group` is removed. Migration: delete any match arm that names
  `ResourceKind::Group`.
- **Windows are no longer held in a 256-slot table.** A window is the
  `MPI_Win` the library returned, passed by value, so no window constructor
  returns `Error::ResourceExhausted` for a full table, and
  `ResourceKind::Window` is removed. Migration: delete any match arm that names
  `ResourceKind::Window`.
- **Dropping an empty `Group` follows the thread rule of every other `Group`.**
  The empty group (`MPI_GROUP_EMPTY`) is still never freed, but its drop now
  passes the lifecycle guard: below `ThreadLevel::Serialized`, dropping it on a
  thread other than the one that called `Mpi::init` or `Mpi::init_thread`
  aborts the process, as dropping any other `Group` does. Migration: drop it on
  the thread that initialised MPI, or initialise at `ThreadLevel::Serialized`
  or above.

### Added

- **MPI 5 standard ABI at run time.** ferrompi builds and runs against two
  libraries that implement the MPI 5 standard ABI: MPICH 5.0.2 configured with
  `--enable-mpi-abi` (select it with `MPICC=<prefix>/bin/mpicc_abi`) and Open
  MPI 6.0.0rc4 configured with `--enable-standard-abi` (select it with
  `MPI_PKG_CONFIG=ompi-forum-abi`). CI runs the whole suite on both. The shim
  answers four calls locally, as the standard allows, because those
  libraries do not: `MPI_Comm_create_group` and `MPI_Comm_create_from_group`
  by a process outside the group, and `MPI_Mprobe` and `MPI_Improbe` of
  `MPI_PROC_NULL`. An out-of-range tag is still refused.
  See "Building" in `docs/mpi-compatibility.md`.
- **By-value handles design record.** `ferrompi::doc::adr_0009_by_value_handles`
  in the API reference records why handles cross the C layer by value.
- **Tutorial.** An HTML tutorial with diagrams, published beside the API
  reference at <https://cobre-rs.github.io/ferrompi/tutorial/>, teaches MPI
  through ferrompi programs. Its first chapter covers the MPI model: the
  standard, launching a job, initialization and finalization, and
  communicators. The second covers point-to-point communication: matching,
  the eager and rendezvous protocols, deadlock, nonblocking calls in a scope,
  probing, persistent requests and send modes. The third covers collective
  communication: barrier, broadcast, scatter and gather, all-to-all,
  reductions and scans, variable counts, how libraries implement collectives,
  and their nonblocking and persistent forms. The fourth covers datatypes and
  reductions: type signatures, derived datatypes for structs, columns and
  strided data, MAXLOC and MINLOC, reduce-scatter, and user-defined
  operations. The fifth covers one-sided communication: windows, fence,
  post-start-complete-wait and lock epochs, accumulates and atomic
  operations, and shared-memory windows. The sixth covers threads and hybrid
  MPI: the four thread levels, funneled, serialized and multiple programs,
  which handles may cross threads, and binding processes and threads to CPUs.
  The seventh covers MPI implementations: the MPICH and Open MPI families,
  error classes and missing features, how messages move over shared memory,
  TCP and RDMA, the ABI problem, and how ferrompi builds against one library.
  The eighth covers building and running: what the build script does, choosing
  the MPI library, how the loader finds it, launching through Cargo and Slurm,
  and debugging a job in which one process panics or hangs. The ninth follows
  one call through ferrompi's layers, in a debugger and in the source, down to
  MPI's profiling interface and back, and shows which layer refuses which
  mistake, what a program links, what the layers cost, and where the code for
  each lives. CI builds and runs every program in it, with the `rma` and
  `slurm` features, and checks that every excerpt of ferrompi's source in it
  still matches the file it quotes. The tenth reads the C layer: the interface
  Rust calls, the table that holds the closures of user operations, how
  threads share it, what happens when it is full, the values it translates
  and the codes it returns itself, the user-operation trampolines, finalize,
  and a C program that calls the layer without Rust. CI runs its Rust
  programs and checks its excerpts the same way. The eleventh covers the
  safety model: why a request whose drop waits is not enough, the scope and
  its invariant lifetimes, what a panic does to a pending operation, the
  requests and windows that own their buffers, the lifecycle states behind
  handles without a lifetime, every case in which `MPI_Finalize` is skipped,
  and the `unsafe` left to the caller.
  The twelfth opens the datatypes and reductions: the sealed traits behind the
  datatype tag, the address of an empty buffer, the types that match an
  operation to its buffers and the one check left to run time, how a closure
  becomes an `MPI_Op` through the trampolines and a registry, when MPI calls
  it and when it is freed, and the layout check on derived datatypes.
  The thirteenth covers the tests: unit tests that never start MPI, the one
  test that does and why it runs alone, doctests that must fail to compile
  with the right error, MPI tests that run as jobs and give every process
  one verdict, how the runner judges a run, and what CI adds. The
  fourteenth follows one MPI call that was added, `create_group`, through
  the header, the C function, a new error code, the Rust declaration, the
  safe method and its test, then through what review added, what changes
  when a call moves data, and what a reviewer checks in each place. The
  fifteenth reads the communication of the SDDP example for the patterns an
  iterative solver is built from: the rule they all keep, dividing the work
  without exchanging counts, results whose length only their rank knows,
  stopping every rank at the same iteration, sums with the same bits on every
  rank, and stopping together when one rank fails.

### Changed

- **`Error::Finalized` displays "MPI has been finalized or the Mpi handle
  dropped"** instead of "MPI has been finalized": it is also returned after
  a dropped `Mpi` skipped `MPI_Finalize`, when MPI is still initialized. The
  new text keeps the old one as its prefix. Migration: a prefix match on the old
  text and `matches!(err, Error::Finalized)` need no change; a comparison with
  the whole old string must use the new text.
- **Dropping `Mpi` no longer frees MPI objects that are still alive.**
  Communicators, groups, derived datatypes, user ops and inactive persistent
  requests (point-to-point and collective) are left to `MPI_Finalize`, which
  the MPI standard allows. A user op's closure is dropped when its last
  `UserOp` or request is dropped, also after finalize. Active persistent
  requests and unreceived matched messages still make `Mpi` skip
  `MPI_Finalize`, as do, as before, a live window (`rma`) and an open `scope`
  on the dropping thread. MPICH 4.2.3's `MPI_Finalize` frees each inactive
  persistent request still on `MPI_COMM_WORLD` or `MPI_COMM_SELF` and prints a
  line for each one:
  `MPICH: freeing inactive persistent request … on communicator ….` It
  reports no request on another communicator. Dropping the persistent requests
  before `Mpi` avoids the line. Migration: no change is needed; where an
  object must be freed before `MPI_Finalize`, drop it before `Mpi`.
- **A user-op `CollectiveOp`'s `Debug` prints `OpRegistration { slot: N, .. }`**
  instead of `OpRegistration { slot: N }`: the registration now also holds the
  `MPI_Op`, which `Debug` leaves out. Migration: no change is needed unless a
  test compares the `Debug` text; update the expected string.
- **`CustomDatatype`'s `Debug` prints `extent`, `true_lb` and `true_extent`**
  and no longer prints the handle. Migration: no change is needed unless a test
  compares the `Debug` text; update the expected string.

### Fixed

- **After a failed `MPI_Init_thread`, `Mpi::init` and `Mpi::init_thread` return
  `Error::InvalidState`** without calling MPI again. They used to call
  `MPI_Init_thread` a second time, which MPI does not permit. Migration: no
  change is needed; treat the first failed initialization as final.

## [0.7.0] - 2026-10-31

### Breaking Changes

- **`Error` gains `InvalidArgument`, `BufferSize` and `InvalidState`, and
  its struct variants are `#[non_exhaustive]`.** Migration: see "Errors" in
  `docs/migrating-0.6-to-0.7.md`.
- **Collective buffer-length errors are `Error::BufferSize { arg,
  required, actual }`** (or `Error::InvalidArgument` for a length that is
  not a multiple of the communicator size) instead of
  `Error::InvalidBuffer`; the variable-count collectives report `BufferSize`
  for a counts or displacements array of the wrong length or a block past
  the buffer, and `InvalidArgument` for a negative count or displacement.
  Migration: see "Errors" in `docs/migrating-0.6-to-0.7.md`.
- **Derived datatypes take their base type as a type parameter:**
  `CustomDatatype::contiguous::<T>(count)`,
  `CustomDatatype::vector::<T>(count, blocklength, stride)` and
  `StructField::new::<T>(blocklength, displacement)`. `DatatypeTag` and the
  `TAG` constants of `MpiDatatype` and `MpiIndexedDatatype` are removed.
  `StructField`'s fields are private: it is built only with
  `StructField::new` and has no accessors. A pair type as a base type is a
  compile error (it was `Error::InvalidOp`), and `MPI_BYTE` is no longer a
  base type. Migration: see "Derived datatypes" in
  `docs/migrating-0.6-to-0.7.md`.
- **The `*_custom` methods reject a datatype that does not fit `T` with
  `Error::InvalidArgument { arg: "datatype", .. }`** instead of
  `Error::InvalidBuffer`. Migration: see "Errors" in
  `docs/migrating-0.6-to-0.7.md`.
- **RMA target and window-size checks return `Error::InvalidArgument` or
  `Error::BufferSize`** naming the argument (`target_rank`, `target_disp`,
  `target_count`, `origin`, `result`, `count`) instead of
  `Error::InvalidBuffer`. Migration: see "Errors" in
  `docs/migrating-0.6-to-0.7.md`.
- **Misuse errors name the state or argument:**
  - `buffer_attach`/`buffer_detach` and `PersistentRequest::start`/`start_all`
    return `Error::InvalidState`;
  - an empty or oversized attach buffer, a NUL in `create_from_group`'s tag,
    and a wrong op for `allreduce_bytes` return `Error::InvalidArgument`;

  these replace `InvalidOp`, `InvalidBuffer` and `Internal`. Migration: see
  "Errors" in `docs/migrating-0.6-to-0.7.md`.
- **Point-to-point sources, destinations and tags are typed:** receives and
  probes take `impl Into<Source>` (`Source::Any`, `Source::ProcNull`,
  `Source::Rank(r)`) and `impl Into<Tag>` (`Tag::Any`, `Tag::Value(t)`); sends
  take `dest: impl Into<Source>`. `PROC_NULL` behaves the same on every MPI.
  A negative rank or tag, or `Source::Any` as a destination, now returns
  `Error::InvalidArgument` before any MPI call, whose reason names the
  replacement; a `-1` still compiles, so search for it rather than relying on
  compile errors. Migration: see "Sources, destinations and tags" in
  `docs/migrating-0.6-to-0.7.md`.
- **`Communicator::split` takes `color: Option<i32>`** (`None` opts out) and
  **`Group::rank` returns `Result<Option<i32>>`** (`None` for a non-member);
  `Communicator::UNDEFINED` and `Group::undefined()` are removed. A negative
  `Some` color returns `Error::InvalidArgument` before any MPI call. Migration:
  see "Sources, destinations and tags" in `docs/migrating-0.6-to-0.7.md`.
- **`Status` is `#[non_exhaustive]` with typed fields:** `source: Source`,
  `tag: Tag`, `count: Option<usize>` (`None` when the message is not a whole
  number of elements) and a new `error: Option<MpiErrorClass>`. A `PROC_NULL`
  receive reports `Source::ProcNull`, `Tag::Any`, `Some(0)` on every MPI.
  Migration: see "Receive status" in `docs/migrating-0.6-to-0.7.md`.
- **`recv` and `sendrecv` return `Status`** instead of a `(source, tag,
  count)` tuple. Migration: see "Receive status" in
  `docs/migrating-0.6-to-0.7.md`.
- **`ReduceOp::MaxLoc` and `ReduceOp::MinLoc` are replaced by
  `CollectiveOp::MAX_LOC` and `CollectiveOp::MIN_LOC`**, which exist only for
  the pair types; `allreduce_indexed` takes `impl Into<CollectiveOp<T>>`, so
  any other op on a pair type, or `MAX_LOC` on a primitive type, is a compile
  error instead of an `Error::InvalidArgument` or an MPI error. Migration: see
  "Reduction operations" in `docs/migrating-0.6-to-0.7.md`.
- **The blocking reductions take `op: impl Into<CollectiveOp<T>>`, and
  `allreduce_with_op` is removed:** `reduce`, `allreduce`, `scan`, `exscan`,
  `reduce_scatter_block` and their scalar and in-place forms accept a
  `ReduceOp`, a `&UserOp<T>` or a `CollectiveOp`. A user op above `i32::MAX`
  elements (for `reduce_scatter_block`, a `send.len()` above it) returns
  `Error::Mpi` with class `Count` on every MPI version.
  Migration: see "Reduction operations" in `docs/migrating-0.6-to-0.7.md`.
- **`ReduceOp::Replace` and `ReduceOp::NoOp` are replaced by
  `AccumulateOp::REPLACE`, `FetchOp::REPLACE` and `FetchOp::NO_OP`**, present
  with and without the `rma` feature; `accumulate`/`raccumulate` take `impl
  Into<AccumulateOp>` and `get_accumulate`/`fetch_and_op` take `impl
  Into<FetchOp>`, so a user op in an accumulate, `NO_OP` in `accumulate`, or
  `REPLACE` in a collective is a compile error. Migration: see "Reduction
  operations" in `docs/migrating-0.6-to-0.7.md`.
- **A bitwise or logical op on `f32`/`f64` returns `Error::InvalidArgument {
  arg: "op", .. }` before any MPI call** in the blocking reductions and the RMA
  accumulate calls, instead of `Error::Mpi` with class `Op` (blocking
  reductions) or a hang or abort at the target (RMA accumulates on MPICH).
  Migration: see "Errors" in `docs/migrating-0.6-to-0.7.md`.
- **`Request` has a lifetime (`Request<'s>`) and is no longer `Send`**, and
  **`ibarrier` takes the scope:** `world.ibarrier(s)` inside
  `ferrompi::scope(|s| ...)`. Migration: see "Nonblocking requests and scopes"
  in `docs/migrating-0.6-to-0.7.md`.
- **`Request::wait` returns `Status`, `test` returns `Option<Status>`, and
  `wait_any`/`test_any` return `Option<(usize, Status)>`.** A send, collective
  or RMA request reports the empty status (`Source::Any`, `Tag::Any`,
  `count: Some(0)`). Migration: see "Nonblocking requests and scopes" in
  `docs/migrating-0.6-to-0.7.md`.
- **`Request::wait_some`/`test_some` return `Vec<(usize, Status)>`**, and a
  failed request in the batch is reported in its `Status.error` (an
  `MpiErrorClass`) instead of failing the whole call. Migration: see
  "Nonblocking requests and scopes" in `docs/migrating-0.6-to-0.7.md`.
- **`isend`, `irecv`, `isend_custom` and `irecv_custom` take the scope first
  and borrow their buffers (and datatype) for it:** `world.isend(s, &data,
  dest, tag)` inside `ferrompi::scope(|s| ...)`; the buffers are usable again
  when `scope` returns. Migration: see "Nonblocking requests and scopes" in
  `docs/migrating-0.6-to-0.7.md`.
- **The nonblocking reductions take the scope and
  `op: impl Into<CollectiveOp<T>>`:** `iallreduce`, `ireduce`, `iscan`,
  `iexscan` and `ireduce_scatter_block` accept a `ReduceOp` or a `&UserOp<T>`
  (borrowed until the scope returns), and a bitwise or logical op on
  `f32`/`f64` returns `Error::InvalidArgument` before MPI. Migration: see
  "Nonblocking requests and scopes" in `docs/migrating-0.6-to-0.7.md`.
- **The non-reducing nonblocking collectives take the scope:** `ibroadcast`,
  `igather`, `iallgather`, `iscatter`, `ialltoall`, their in-place forms and
  `igatherv`, `iscatterv`, `iallgatherv`, `ialltoallv` take `s` first and
  borrow their buffers, and the v-forms their count and displacement arrays,
  until the scope returns. Migration: see "Nonblocking requests and scopes" in
  `docs/migrating-0.6-to-0.7.md`.
- **`iscatterv` and `ialltoallv` take their parameters in the order of
  `scatterv` and `alltoallv`, which is MPI's:** `iscatterv(s, send,
  sendcounts, displs, recv, root)` and `ialltoallv(s, send, sendcounts,
  sdispls, recv, recvcounts, rdispls)`. `recv` came directly after `send`
  before. Migration: see "Nonblocking requests and scopes" in
  `docs/migrating-0.6-to-0.7.md`.
- **Persistent point-to-point requests own their buffer:** `send_init`,
  `bsend_init`, `rsend_init`, `ssend_init` and `recv_init` take a `Vec<T>` and
  return `PersistentRequest<T>`. `buffer()`/`buffer_mut()` reach the buffer
  while the request is inactive (`Error::InvalidState` while active), and
  `into_buffer()` returns it. `start_all` and `wait_all` take requests of one
  element type. Migration: see "Persistent requests" in
  `docs/migrating-0.6-to-0.7.md`.
- **The non-reducing persistent collectives own their buffers:**
  `broadcast_init`, `gather_init`, `scatter_init`, `allgather_init`,
  `alltoall_init`, their in-place forms and `gatherv_init`, `scatterv_init`,
  `allgatherv_init`, `alltoallv_init` take `Vec<T>` buffers by value.
  `send_buffer_mut()` reaches a two-buffer request's send buffer while it is
  inactive, and `into_buffers()` returns both. The v-forms copy their count and
  displacement arrays, which the caller may reuse after the call. Migration: see
  "Persistent requests" in `docs/migrating-0.6-to-0.7.md`.
- **`bcast_init` is renamed `broadcast_init`**, following `broadcast` and
  `ibroadcast`. Migration: see "Persistent requests" in
  `docs/migrating-0.6-to-0.7.md`.
- **The persistent reductions own their buffers and take
  `op: impl Into<CollectiveOp<T>>`:** `allreduce_init`, `allreduce_init_inplace`,
  `reduce_init`, `scan_init`, `exscan_init` and `reduce_scatter_block_init`
  take `Vec<T>` buffers by value and accept a `ReduceOp` or a `&UserOp<T>`,
  which the request keeps alive until it is freed; the op keeps its slot (one of
  the 16 user-op slots a process has) for that time. A bitwise or logical op on
  `f32`/`f64` returns `Error::InvalidArgument` before MPI. Migration: see
  "Persistent requests" in `docs/migrating-0.6-to-0.7.md`.
- **`PersistentRequest::wait` returns `Status` and `test` returns
  `Option<Status>`**, as `Request`'s do. A persistent receive reports the
  matched source, tag and count on every start. A persistent send or
  collective reports the empty status, as does an inactive request.
  Migration: see "Persistent requests" in `docs/migrating-0.6-to-0.7.md`.
- **`Win::create` takes ownership of its buffer:** `Win<T>` has no lifetime
  parameter, `Win::create` takes a `Vec<T>`, and `Win::into_buffer`
  (collective) frees the window and returns the buffer (`None` for
  `Win::allocate` and `Win::allocate_shared`). A dropped or forgotten window
  never frees a buffer MPI may still use: the buffer is released only after a
  successful `MPI_Win_free`, and is leaked otherwise. Migration: see "RMA
  epochs" in `docs/migrating-0.6-to-0.7.md`.
- **Fence and PSCW access epochs are closures:** `Win::fence(open, close,
  |e| ..)` and `Win::start(group, assert, |e| ..)` run the closure with an
  `ActiveEpoch` and always issue the closing fence or `MPI_Win_complete`;
  `Win::complete` is removed. A panic inside either closure aborts the
  process. `fence` rejects `no_succeed()` on the opening fence and
  `no_precede()` on the closing one with `Error::InvalidArgument`. Migration:
  see "RMA epochs" in `docs/migrating-0.6-to-0.7.md`.
- **Passive-target epochs are closures:** `Win::lock(kind, rank, |e| ..)` and
  `Win::lock_all(|e| ..)` run the closure with a `PassiveEpoch` and always
  unlock, even when the closure panics. `flush`, `flush_all`, `flush_local`,
  `flush_local_all` and `sync` are `PassiveEpoch` methods; `Win::flush_local`,
  `Win::flush_local_all`, `Win::sync`, `WinLockGuard` and `WinLockAllGuard` are
  removed. Migration: see "RMA epochs" in `docs/migrating-0.6-to-0.7.md`.
- **`put`, `get`, `accumulate` and `get_accumulate` are epoch-handle methods**
  (`ActiveEpoch`, `PassiveEpoch`) that borrow their buffers until the epoch
  closes and take their count from the slice: `e.put(&origin, rank, disp)`.
  `get_accumulate` requires `result` as long as `origin`. Migration: see "RMA
  epochs" in `docs/migrating-0.6-to-0.7.md`.
- **`fetch_and_op` and `compare_and_swap` write into caller storage:** they
  are epoch-handle methods taking `origin: &T` (and `compare: &T`) and
  `result: &mut T`, borrowed until the epoch closes, and return `Result<()>`.
  `PendingFetchResult` is removed. Migration: see "RMA epochs" in
  `docs/migrating-0.6-to-0.7.md`.
- **Request-based RMA is passive-epoch only:** `rput`, `rget` and `raccumulate`
  are `PassiveEpoch` methods that take their count from the slice and return a
  `Request` the epoch completes before it unlocks; `Win::rput`, `Win::rget` and
  `Win::raccumulate` are removed. Migration: see "RMA epochs" in
  `docs/migrating-0.6-to-0.7.md`.
- **A transfer's target must be in its epoch's access set:** `put`, `get`,
  `accumulate`, `get_accumulate`, `fetch_and_op`, `compare_and_swap` and the
  request calls return `Error::InvalidArgument` with `arg: "target_rank"`,
  before any MPI call, for a rank the epoch does not give access to: any rank
  but the locked one in `Win::lock`, any rank outside the `group` of
  `Win::start`. A fence and `Win::lock_all` epoch cover every rank, and
  `flush` and `flush_local` still take any rank of the window's communicator.
  `Win::start` translates its group into window ranks once, takes one
  group-table slot for that call, and returns `Error::InvalidArgument` with
  `arg: "group"`, before opening the epoch, for a member outside the window's
  communicator. Migration: see "RMA epochs" in `docs/migrating-0.6-to-0.7.md`.
- **Window memory is reached through a view:** `Win::local_slice` and
  `Win::local_slice_mut` are removed. `win.local()`, and `e.local()` on
  `ActiveEpoch` and `PassiveEpoch`, return a `WinView` whose `read`, `write`,
  `copy_to_slice` and `copy_from_slice` are Relaxed atomic accesses that stay
  sound while peers write the window. Migration: see "Window memory and shared
  windows" in `docs/migrating-0.6-to-0.7.md`.
- **`SharedWindow`, `LockGuard` and `LockAllGuard` are removed:**
  `Win::allocate_shared` creates a shared-memory window as an ordinary `Win`.
  Migration: see "Window memory and shared windows" in
  `docs/migrating-0.6-to-0.7.md`.
- **`MpiErrorClass`, `ResourceKind`, `ReduceOp` and `SplitType` are
  `#[non_exhaustive]`, and so are the structs `HostEntry` and `SlurmInfo`.**
  `ThreadLevel`, `GroupComparison`, `Source`, `Tag` and `LockType` stay
  exhaustive, and `RankRange` keeps its three public fields: MPI fixes
  them. Migration: see "Non-exhaustive enums" in `docs/migrating-0.6-to-0.7.md`.
- **`Communicator::create_from_group` is renamed `Communicator::create`.**
  It wraps `MPI_Comm_create`, and shared its name with
  `Mpi::create_from_group`, which wraps `MPI_Comm_create_from_group`. Each
  method now has the name of its MPI call, and an error from `create` names
  the operation `comm_create`. Migration: see "Communicators from groups" in
  `docs/migrating-0.6-to-0.7.md`.
- **`Mpi::create_from_group` returns `Result<Option<Communicator>>`.** A rank
  outside the group, and every rank with the empty group, gets `Ok(None)`,
  as from `Communicator::create` and `create_group`; it used to get an
  `Error::Mpi` with class `Other`. Migration: see "Communicators from groups" in
  `docs/migrating-0.6-to-0.7.md`.

### Added

- `WinView`, the view of a window's memory.
- **Zero-copy window slices:** `WinView::as_slice` and `WinView::as_mut_slice`
  (`unsafe`) give a `&[T]`/`&mut [T]` over a window region under the
  synchronization contract their documentation states.
- **`Win::allocate_shared` and `remote(rank)`:** a shared-memory window as an
  ordinary `Win`, with every rank's region cached at creation;
  `win.remote(rank)`, and `e.remote(rank)` on both epoch handles, return a
  `WinView` of that rank's region, or `Error::NotSupported` on a window that is
  not shared or whose memory model is not `MPI_WIN_UNIFIED`. Ranks that pass
  element types of different sizes get `Error::InvalidArgument`.
- `CollectiveOp<'a, T>`, the op type of the reducing collectives.
- `AccumulateOp` and `FetchOp`, the op types of the RMA accumulate calls.
- **`ferrompi::scope` and `Scope`**: nonblocking requests are created inside a
  closure scope that completes every request before it returns or unwinds; a
  request error at scope end is returned. Dropping `Mpi` waits, with no
  timeout, for the scopes open on other threads to end.
- **`Communicator::iallreduce_inplace` and `ireduce_inplace`:** the in-place
  forms of `iallreduce` and `ireduce`, created inside a `ferrompi::scope`.
  `ireduce_inplace` replaces `data` with the result at the root; at every
  other rank `data` is only sent, as for `reduce_inplace`.
- **`Communicator::reduce_init_inplace` and `barrier_init`** (MPI 4.0, or Open
  MPI 5): the persistent in-place reduce and the persistent barrier. A
  barrier request is a `PersistentRequest<()>`, which owns no data. On a
  library without persistent collectives both return `Error::NotSupported`.
- **Matched probes:** `Communicator::mprobe` and `improbe` take a message out of
  the receive queue as a `Message`: `mprobe` waits for a matching message and
  returns it with its `Status`, and `improbe` returns `None` when none matches;
  `Message::mrecv` receives exactly that message, so probe-then-receive is
  correct when several threads receive on one communicator. Dropping a `Message`
  receives and discards it. While one is unreceived, dropping `Mpi` skips
  `MPI_Finalize`.
- **`Communicator::create_group`** (`MPI_Comm_create_group`): creates a
  sub-communicator collectively over the members of the group only. A rank
  outside the group gets `Ok(None)` from a call that is then local. Like
  `create`, it returns `Error::InvalidArgument` with `arg: "group"`, before the
  MPI call, on a rank that passes a group with a member outside the
  communicator.
- **Documentation.** `docs/migrating-0.6-to-0.7.md`, ADR-0007 and ADR-0008,
  published in rustdoc under `ferrompi::doc`.

### Changed

- **`gather_inplace`, `igather_inplace` and `gather_init_inplace`
  accept non-root ranks**, where `data` is the rank's own block, like
  `scatter_inplace` and `reduce_inplace`; they no longer return an error
  there.
- **`reduce` checks `recv`'s length only at the root**; another rank may pass
  an empty buffer, as for `gather` and `scatter`.
- **`ireduce` checks `recv`'s length only at the root**; another rank may pass
  an empty buffer.
- **`reduce_init` checks `recv`'s length only at the root**; another rank may
  pass an empty `Vec`.
- **After a skipped `MPI_Finalize` (a window still alive when `Mpi` is
  dropped), `wait`/`test` on a pending request still complete it, and
  `cancel` still reaches it,** instead of returning `Error::Finalized` and
  leaving it pending; every other call still returns `Error::Finalized`.
  Dropping `Mpi` inside a `scope` on the same thread also skips
  `MPI_Finalize`, with a warning: the scope's requests complete at scope end.
- **The text of an MPI error is no longer asked from MPI while
  `MPI_Finalize` is running or after it returned**, or on a thread the thread
  level does not allow to call MPI: the error has class `Raw` and the message
  `MPI error code N`. An error converted on a worker thread could previously
  overlap `MPI_Finalize`, which MPI 3.1 libraries need not allow (Open MPI 4.1
  crashes).
- **Dropping a request does not wait for it; its `scope`, or the passive epoch
  that returned it from `rput`, `rget` or `raccumulate`, completes it.**
- **Dropping `Mpi` while a `PersistentRequest` is active skips
  `MPI_Finalize`**, on whatever thread the request is, with a stderr warning,
  instead of finalizing with the request pending. The request can still be
  completed afterwards; dropping it then makes no MPI call.
- **`Win::create` on a full window table returns `Error::ResourceExhausted`**
  instead of aborting the process; the window and its buffer are leaked, and
  `Mpi` then skips `MPI_Finalize`.

### Deprecated

- **The `numa` feature is renamed `slurm`**, after what it gates: the
  `slurm` module and `SlurmInfo`. `slurm` does not imply `rma`. `numa` stays
  for this release as an alias for `slurm` plus `rma`, its 0.6 meaning, and
  is removed in 0.8.0. Migration: see "The slurm feature" in
  `docs/migrating-0.6-to-0.7.md`.

### Removed

- **`Error::InvalidBuffer` and `Error::InvalidOp`.** Migration: see "Errors" in
  `docs/migrating-0.6-to-0.7.md`.
- **The debug-build note `MPI_Finalize leaves N active request(s) unfreed`**:
  no request can be left pending at finalize any more.
- **`raw_handle()` on `Communicator`, `Group`, `Request`,
  `PersistentRequest`, `CustomDatatype` and `Win`.** The value was an index
  into a private table: it could not be passed to MPI, and another object
  could get the same value after a drop. Migration: see "Removed without
  replacement" in `docs/migrating-0.6-to-0.7.md`.
- **`Error::from_code`, `Error::from_code_with_op`, `Error::check` and
  `Error::check_with_op`.** They interpret return codes of the crate's own
  C layer, which no code outside the crate can produce. Migration: see "Errors"
  in `docs/migrating-0.6-to-0.7.md`.
- **`MpiErrorClass::from_raw`.** It maps a class number of the linked MPI
  library, which no ferrompi call returns. Migration: see "Errors" in
  `docs/migrating-0.6-to-0.7.md`.
- **`WinFenceAssert::bits()` and `WinPscwAssert::bits()`.** They returned the
  library's `MPI_MODE_*` values, which differ between MPI implementations.
  Migration: see "Removed without replacement" in
  `docs/migrating-0.6-to-0.7.md`.
- **`Info` and `ResourceKind::Info`.** No ferrompi call took an `Info`, so it
  could only create, fill and read an info object, and no MPI hint could be
  set through it. Every ferrompi call with an MPI info argument (the window
  constructors, `split_type`, `split_shared`, `Mpi::create_from_group` and the
  persistent collectives) passes `MPI_INFO_NULL`, as it always did. Migration:
  see "Removed without replacement" in `docs/migrating-0.6-to-0.7.md`.

### Fixed

- **`UserOp::new`, `UserOp::new_noncommutative`, `CustomDatatype::contiguous`,
  `CustomDatatype::vector` and `CustomDatatype::create_struct` return
  `Error::InvalidState` before `Mpi::init`.** They take no handle, so they
  could be called before `Mpi::init` or `Mpi::init_thread` had returned, and
  they reached MPI, which does not allow them before `MPI_Init_thread`:
  MPICH 4.2 and Open MPI 4.1 and 5.0 abort the process. They now return `Err`
  with the reason `MPI is not initialized` without calling MPI; so does a call
  another thread makes while `Mpi::init` is still running.
- **`UserOp::new` and `UserOp::new_noncommutative` take a slot of the
  user-op table only after the call has passed the checks of the
  initialization state and the thread level.** Called on another thread
  while `Mpi::init` was running, they could take a slot that `Mpi::init`
  then marked free, so two user ops could share one slot and a reduction
  could run the other op's closure on its buffers. A refused call now
  touches no slot: it returns `Error::InvalidState`,
  `Error::ThreadLevelViolation` or `Error::Finalized` even when the table is
  full, where it returned the error of a full table.
- **A full user-op table returns `Error::ResourceExhausted` with resource
  `Operation` instead of `Error::Mpi` with class `Other`; an
  `MPI_Init_thread` failure reports class `Unknown` instead of its return
  code.**
- **At `Serialized`/`Multiple`, dropping `Mpi` waits for MPI calls in
  progress on other threads** before `MPI_Finalize`; a call that starts after
  the drop began returns `Error::Finalized` without calling MPI (it could
  previously reach MPI after `MPI_Finalize`), except a completion, test or
  cancel call on a request that a scope open on another thread still holds,
  which the drop waits for. `Mpi::is_finalized()` is `true` from the start of
  the drop.
- **A window is not freed while its `post` exposure epoch is open.** A peer's
  `start` epoch could still write into it, yet dropping the window freed it on
  Open MPI 5 and ended the borrow of its buffer. Such a window is now leaked
  instead, and `Mpi` then skips `MPI_Finalize`; `Win::into_buffer` returns
  `Error::InvalidState` in that state without calling `MPI_Win_free`. Close
  the epoch first with `wait_exposure` or a `test_exposure` that returns `true`.
- **A zero-length `u8` buffer no longer reaches MPI as `MPI_IN_PLACE`.** An
  empty `Vec<u8>` points at address 1, which is `MPI_IN_PLACE` in Open MPI. On
  Open MPI, every blocking and nonblocking collective that takes a buffer,
  except `exscan` and `iexscan`, returned `Error::Mpi` on every rank when all
  its buffers were empty `u8` buffers; `gatherv` with data on the other ranks
  returned it only on a non-root rank whose send buffer was empty; and on
  Open MPI 5 so did every persistent collective except `exscan_init`.
- **`Mpi::world()` makes no MPI call and can no longer panic.** It asked MPI
  for the rank and size on every call, and panicked when that call was
  refused: in a debug build at `ThreadLevel::Serialized`, while another
  thread's MPI call was in progress. The rank and size are now read once,
  when MPI is initialized; if that read fails, `Mpi::init` and
  `Mpi::init_thread` return its error and finalize MPI.
- **`alltoallv` and `ialltoallv` accept an empty buffer at the other buffer's
  address, and `reduce_init` accepts two empty buffers.** An empty slice can
  share its address with the other buffer: two empty buffers of one element type
  usually do, and so do the two halves of `split_at_mut(0)`. MPICH refused such
  a pair with class `Buffer` in `alltoallv` and `ialltoallv` when one slice
  served as both count arrays, and Open MPI 5 refused two empty buffers in
  `reduce_init` at the root. In `alltoallv` and `ialltoallv`, an empty buffer of
  such a pair now reaches MPI at a fixed address that is never the other
  buffer's; in `reduce_init` the receive buffer does.
- **Group calls made by several threads on one group no longer race.**
  `Group` is `Sync`, and MPICH 4.2 builds a group's ordered member list on
  its first use by `difference`, `intersection`, `union`, `compare` or
  `translate_ranks` without locking the group: two threads that made such a
  call on a group they shared, at `ThreadLevel::Multiple`, could crash or
  block. These calls, the calls that make a group, and the group work of
  `Communicator::create`, `create_group` and `Mpi::create_from_group` are
  now serialised when MPI grants `Serialized` or `Multiple`. `Group::size`
  and `Group::rank` take no lock.
- **`Communicator::create` refuses a group with a member outside the
  communicator.** MPI requires the group to be a subset of the communicator's,
  and a library need not check it: with such a group `MPI_Comm_create` returned
  class `Group` to a member on MPICH and a communicator on Open MPI. `create`
  now returns `Error::InvalidArgument` with `arg: "group"` on every rank that
  passes such a group, before the MPI call.
- **An empty `Group` is no longer passed to `MPI_Group_free`.** A group call
  with an empty result returns MPI's predefined `MPI_GROUP_EMPTY`, which the
  user must not free (MPI-4.1 §2.5.1). The crate stored it like any other
  group and freed it on drop. An empty group now takes no slot of the group
  table and is never freed.
- **`Mpi::create_from_group` refuses a string tag longer than the library
  allows.** MPI bounds the tag: with its terminating NUL it must fit in
  `MPI_MAX_STRINGTAG_LEN` bytes (MPI-4.1 §7.4.2), 256 in MPICH 4.2 and, by
  default, 1024 in Open MPI 5.0. The crate passed a tag of any length, and
  both libraries accepted it. A tag that does not fit now returns
  `Error::InvalidArgument` with `arg: "stringtag"` before any MPI call. A
  tag of up to 62 bytes fits in every library.

## [0.6.0] - 2026-10-01

This release hardens soundness and MPI correctness: argument validation,
request completion, error classes, RMA bounds, large counts and the
finalize lifecycle. It also makes MPI selection at build time explicit.

### Breaking Changes

- **ferrompi is now licensed under Apache-2.0 only.** Earlier releases
  were dual-licensed MIT OR Apache-2.0 and remain so; from 0.6.0 the MIT
  option is dropped, so ferrompi can no longer be combined with
  GPL-2.0-only code.
- **`Error` is now `#[non_exhaustive]`** and gains two new variants,
  `Finalized` and `ThreadLevelViolation`. Migration: an exhaustive `match`
  on `Error` now needs a trailing `_` arm.
- **`send_custom`, `recv_custom`, `isend_custom` and `irecv_custom` now
  require `T: PlainData`**, a new public `unsafe trait PlainData: Copy +
  'static`, implemented for every `MpiDatatype` and for `[T; N]`.
  Migration: `unsafe impl PlainData for MyType {}` for a `#[repr(C)]` type
  with no padding-sensitive invariants.
- **The `*_custom` methods now return `Err(InvalidBuffer)`** unless the
  datatype's extent equals `size_of::<T>()` and its true bounds lie within
  one `T` (a smaller extent also fails).
- **`LongInt`/`LongDoubleInt` now exist only on Linux x86_64, aarch64 and
  little-endian powerpc64**; the `DatatypeTag` variants stay. Linux is the
  supported platform; macOS builds but is untested and lacks the two pair
  types; Windows is not a supported target.
- **MSRV is now 1.85** (the previously declared 1.74 did not build the
  crate).
- **The crate now declares `links = "ferrompi"`**, so two
  semver-incompatible ferrompi versions in one build now fail at dependency
  resolution instead of silently linking one of them.
- **Below `ThreadLevel::Serialized`, a call from a thread other than the
  one that initialized MPI now returns `Err(ThreadLevelViolation)`**
  without calling MPI. The provided thread level is honored, `Single` is
  enforced like `Funneled`, and `Mpi::init()` now requests `Single`.
- **Below `Serialized`, dropping an MPI-calling handle on a non-init
  thread now prints `ferrompi: <Type> dropped on thread <name or id>` to
  stderr and aborts the process.**
- **Feature `rma`: dropping `Mpi` while any window is still alive now
  skips `MPI_Finalize`**, printing `ferrompi: MPI_Finalize skipped: N
  window(s) still alive; …` to stderr; those windows are never freed, and
  `Mpi::is_finalized()` still returns `true`.
- **MPI selection at build time is now explicit.** The first set,
  non-empty variable among `MPI_PKG_CONFIG`, `MPICC` and `CRAY_MPICH_DIR`
  selects the MPI installation; if it fails, the build now fails naming
  that variable instead of falling back to auto-detection.
- **`CRAY_MPICH_DIR` now outranks auto-detection** (pkg-config, `mpicc` on
  `PATH`, fixed prefixes). `MPICC` set to the Cray `cc` driver now fails
  the build, because `cc` answers neither `-show` nor `--showme`.
- **An RMA call with target rank `-1` now returns `Err(InvalidBuffer)`**;
  MPICH used to treat `-1` as `MPI_PROC_NULL`, a silent no-op.
- **Invalid arguments that used to reach MPI unchecked now return `Err`**
  in more cases; see Fixed below for the specific checks.
- **`WinKind` is removed.** No function returned or accepted it; code that
  only named the type can drop the reference.
- **`Mpi::wtime` now takes `&self`**, so it runs only while MPI is
  initialized; MPICH aborted the process when `MPI_Wtime` was called before
  init or after finalize. Migration: `Mpi::wtime()` becomes `mpi.wtime()`;
  code without the `Mpi` handle, such as worker threads, can use
  `std::time::Instant`.

### Added

- **`Group::undefined` is now a `const fn`.**
- **docs.rs now builds with all features** and badges feature- and
  target-gated items, so `Win`, `SharedWindow` and `slurm` now appear in
  the published documentation.
- **The build script now queries a compiler wrapper with `-show`, then
  `--showme`**, passes every `-D` define from the wrapper or pkg-config
  through to the C shim's compile, and strips surrounding quotes from
  paths.
- **The build script now reruns when `MPI_PKG_CONFIG`, `MPICC`,
  `CRAY_MPICH_DIR` or `PATH` changes** (any `PATH` change now rebuilds the
  crate).
- **`CRAY_MPICH_DIR` now resolves through its `lib/pkgconfig/mpich.pc`**,
  falling back to `include/mpi.h` with `libmpich` or `libmpi` present
  under `lib` or `lib64`.
- **Building against the draft MPI ABI is now a compile error.**
  `MPI_ABI_VERSION` defined with `MPI_VERSION < 5` (as produced by MPICH
  4.3 built with `-DMPI_ABI`) fails to compile; native headers and the
  ratified MPI 5.0 ABI still build (the latter untested at run time).
- **New `ferrompi::doc::adr_0006_mpi5_abi_direction` module** documents
  ADR-0006, the MPI 5.0 standard-ABI direction.
- **Persistent collectives and `Mpi::create_from_group` work on Open MPI
  5**, which implements them while its `mpi.h` reports MPI 3.1. A count
  above `i32::MAX` there returns `Err(Count)`, as on any library below
  MPI 4.0.

### Changed

- **After `Mpi` is dropped, MPI-calling methods now return
  `Err(Finalized)` instead of calling MPI**, and their own drops become
  silent no-ops. `version`, `library_version`, `is_initialized` and
  `is_finalized` still answer.
- **`Mpi::init`/`init_thread` called after finalize now returns
  `Err(Finalized)`** (MPICH used to abort).
- **In debug builds at `ThreadLevel::Serialized`, two overlapping MPI
  calls now return `Err(ThreadLevelViolation)`**; release builds do not
  perform this check.
- **`MPI_ERRORS_RETURN` is now also installed on `MPI_COMM_SELF`**, so
  errors the MPI standard does not attribute to any communicator or
  window now return `Err` on MPI-4 libraries instead of aborting.
- **`Request::cancel` on a nonblocking-collective or RMA request now
  returns `Err(NotSupported)`** without calling MPI.
- **Built against MPI older than 4.0 (other than Open MPI 5), the
  persistent collectives and `create_from_group` now return
  `Err(NotSupported(op))`.**
- **`Status.count` is now `-1` when the message is not a whole number of
  elements** (MPI reports `MPI_UNDEFINED`).
- **`Request::raw_handle()` values now carry a generation counter** and
  name no request once that request completes, because completion frees
  the underlying table slot for reuse.
- **Batch methods now skip already-completed requests left in a slice**;
  both `wait_all` implementations mark exactly the requests MPI completed,
  whether the call as a whole succeeds or fails.
- **A failed batch completion (`wait_all`, `wait_any`, `wait_some`, `test_any`,
  `test_some` and `PersistentRequest::wait_all`) now reports the failing
  request's own class and code**; when the MPI library reports which request
  failed, the message also ends in `(request N)`.
- **On MPI 4.0 and later, persistent point-to-point and non-v persistent
  collective inits above `INT_MAX` now use the MPI 4.0 large-count
  variants**; `gatherv_init`, `scatterv_init` and `allgatherv_init` still
  return `Err(Count)`.
- **Window creation now runs one allgather of the window lengths across
  the communicator**; `Win::allocate` and `SharedWindow::allocate` add two
  barriers and zero the whole segment, committing every page at
  construction.
- **`Win::sync` must now be called inside a passive-target epoch** (the
  documentation used to say the opposite).
- **The `SharedWindow` slice accessors now document that other ranks may
  write the memory concurrently.**
- **The published crates.io package now holds only `src`, `csrc`, `docs`,
  `build.rs`, the README, the CHANGELOG and the license files.**
- **The `DatatypeTag`/`ReduceOp` discriminant stability promise is
  withdrawn.** The discriminant values are an internal contract between
  the Rust enums and the C shim; any future release may change them. No
  discriminant value changed in this release.
- **Documentation corrected to the shipped behavior.** `ADR-0001` through
  `ADR-0005` carry dated amendments; the architecture guide, the rsmpi
  migration guide and the MPI compatibility reference are corrected; the
  `numa` feature is documented as the SLURM job-topology helpers only,
  with no NUMA or hwloc code; the README is trimmed, with the API tables
  living on docs.rs.
- **Dependencies refreshed:** `criterion` dev-dependency 0.5 → 0.7 (the
  newest release that builds on Rust 1.85; the benches now use
  `std::hint::black_box`), `cargo update` to the latest Rust 1.85
  compatible versions (thiserror 2.0.21, cc 1.5.1, pkg-config 0.3.34,
  rand 0.10.3, …), and CI actions bumped (checkout v7, cache v6,
  labeler v7, dependency-review-action v5, codecov-action v7).

### Removed

- **The `[profile.release]` section added in 0.5.0 is gone.** Cargo never
  applied a dependency's own profile settings to its dependents, so it had
  no effect outside this repository's own builds.

### Fixed

- **`MpiErrorClass` now decodes correctly on MPICH-derived libraries.** 13
  of 19 classes previously used Open MPI's numbering.
- **A stale request handle can no longer act on an unrelated request that
  reused its slot.**
- **A failed batch completion no longer leaves freed MPI requests that
  can be waited or tested on again.**
- **`gather`, `allgather` and `scatter` (blocking, nonblocking and
  persistent) now return `Err(InvalidBuffer)` for a buffer too small to
  hold one slot per rank.**
- **The v-collectives (all three families) now validate the arrays MPI
  reads on the calling rank**: array length equal to the communicator
  size, non-negative counts, and each non-empty block inside the buffer.
- **`CustomDatatype::create_struct` with an empty field list now returns
  an error before calling MPI.**
- **The nine RMA data calls now bounds-check target rank, displacement
  and count against the target's window.**
- **A `Win::create`/`Win::allocate` with an unrepresentable length now
  fails on every rank** instead of hanging or aborting.
- **Freshly allocated `Win::allocate`/`SharedWindow::allocate` memory now
  reads as zero.**
- **`SharedWindow::allocate(comm, 0)` now succeeds** (it used to return
  `Err(Internal)` and leak the window).
- **Counts above `INT_MAX` no longer truncate.** Below MPI 4.0, an
  oversized count now returns `Err(Count)`; the v-collectives and
  `allreduce_with_op` return `Err(Count)` on every MPI version (MPICH
  narrowed a user op's length to `int` without splitting the reduction);
  RMA calls now use the MPI 4.0 large-count variants on MPI 4.0 and later.
- **A `UserOp` still alive at finalize is now freed and its closure
  dropped** instead of leaking.
- **The finalize sweep now frees only inactive persistent requests**; a
  debug build prints `ferrompi: MPI_Finalize leaves N active request(s)
  unfreed`.
- **A failure to install `MPI_ERRORS_RETURN` right after `MPI_Init_thread`
  now aborts the process** instead of returning `Err` with MPI left
  initialized, where a retry called `MPI_Init_thread` a second time.
- **A window that `Win::allocate` or `SharedWindow::allocate` fails to
  zero, or gets a null base for, now counts as alive**, so dropping `Mpi`
  skips `MPI_Finalize` instead of finalizing with the leaked window still
  live.
- **Under fault-tolerant MPI, a receive that a process failure leaves
  pending now aborts the process** instead of being reported complete
  while MPI still owns its buffer.
- **`PersistentRequest::wait_all` and `Request::wait_all` now report a
  failed request that the MPI library completed behind a success return**
  (seen with Open MPI's persistent requests).
- **A `PersistentRequest` whose `wait` or `test` fails is no longer left
  active.** MPI completed it with the error; on Open MPI, which frees it,
  `start` now reports `Err` with class `Request` instead of "already
  active".
- **`PersistentRequest::wait_all` skips inactive requests**, so it
  completes the others even when Open MPI freed a request whose earlier
  `wait` failed.
- **After a failed `PersistentRequest::start_all`, every request counts as
  started**, so dropping one waits for it instead of freeing a request MPI
  may have started.
- **Under fault-tolerant MPI, a wildcard receive started while the request
  table is full now aborts the process when a process failure leaves it
  pending**, instead of returning `ResourceExhausted` while MPI still owns
  its buffer.
- **A rank that cannot return a new communicator (the handle table is full,
  or its error handler cannot be installed) no longer frees it alone** with
  the collective `MPI_Comm_free`, which could hang; the communicator is left
  for `MPI_Finalize`.
- **`Win::allocate` and `SharedWindow::allocate` no longer free the new
  window on one rank alone when the window table is full**; the window is
  leaked and counted as alive, so `Mpi` skips `MPI_Finalize`, as for a
  window whose zeroing failed.
- **`Win::create` on a rank whose window table is full now aborts the
  process** instead of freeing the new window on that rank alone, which
  could hang; the window already exposes the caller's buffer to its
  peers, so it cannot be returned.
- **In debug builds at `ThreadLevel::Serialized`, a `PersistentRequest::wait`
  rejected as overlapping another thread's MPI call now leaves the request
  active**, instead of marking it inactive while MPI still holds it.
- **In debug builds at `ThreadLevel::Serialized`, a `Request::wait` that
  overlaps another thread's MPI call now aborts the process with a
  message**, instead of marking the request completed while MPI still holds
  it and its buffer.
- **The `# Errors` documentation of `Win::rput`, `Win::rget` and
  `Win::raccumulate` now names `Error::ResourceExhausted` (resource `Request`)
  for a full request table**; it previously named `Error::Mpi` with class
  `Other`, which these methods never return for that case.
- **`TopologyInfo::library_version()` now holds each rank's own full
  library version string**, instead of rank 0's string
  truncated to 512 bytes and broadcast; `Communicator::topology` no longer
  broadcasts the version strings, so a version query that fails on rank 0
  can no longer leave the other ranks blocked.
- **`Communicator::topology` now returns `Err` on every rank when the
  processor-name or version query fails on any rank**, instead of leaving
  the other ranks blocked in the hostname exchange or returning `Ok` on
  them.
- **`Mpi::library_version()` and `TopologyInfo::library_version()` no longer
  end in a NUL character on Open MPI**, whose `MPI_Get_library_version`
  counts the terminator in the length it reports; processor names and MPI
  error messages also end at the first NUL.
- **`Request::wait_any`, `test_any`, `wait_some` and `test_some` no longer
  write past their buffers when the MPI library reports a completed index
  or count outside the request slice (or read past the scratch arrays)**;
  they return `Error::Mpi` instead, with class `Intern` unless MPI itself
  returned an error.
- **The `Communicator` documentation now states that MPI may return an
  error from a collective call on some ranks only**, which can leave the
  others blocked in their next collective call; `Win::create`,
  `Win::allocate` and `SharedWindow::allocate` say so for the calls they
  make.
- **`Request::wait_some` returns `Error::Mpi` instead of `Ok(vec![])` when
  the MPI library reports zero completions**, which `MPI_Waitsome` never
  may; the class is `Intern` unless MPI itself returned an error.

## [0.5.0] - 2026-06-18

This release resolves all 11 findings from a 2026 architecture & performance
assessment (soundness, FFI overhead, lock-free allocator, typed errors), plus
dependency refreshes and documentation work.

### Breaking Changes

- **`Request::wait_all` now takes `&mut [Request]`** instead of consuming a
  `Vec<Request>`, so one backing buffer can be reused across a drain loop
  (mirroring `PersistentRequest::wait_all`). Migration: pass `&mut [r1, r2, r3]`
  or `&mut my_vec` instead of `vec![r1, r2, r3]`. On success each request is
  marked completed in place; on error they are left active so `Drop` re-waits.
- **New `Error::ResourceExhausted { resource: ResourceKind }` variant.** The
  `Error` enum is not `#[non_exhaustive]`, so consumers matching it without a
  trailing `_` arm will fail to compile. Adds the public `ResourceKind` enum
  (`Request`, `Communicator`, `Datatype`, `Operation`, `Window`, `Group`,
  `Info`).

### Added

- **Typed handle-table-exhaustion errors.** Each internal handle table
  now returns a distinct sentinel on overflow, surfaced as
  `Error::ResourceExhausted { resource }` instead of an opaque
  `Error::Mpi { class: Other, .. }`, so a long-running job can distinguish an
  internal cap from a genuine MPI fault and back off.
- **`[profile.release]`** with `lto = "thin"` and `codegen-units = 1` for
  this repository's own release builds and benches. Cargo ignores a
  dependency's profiles, so crates depending on ferrompi were unaffected.

### Changed

- **Request handle table is now a lock-free 64-bit occupancy bitmap**,
  replacing the dense `atomic_int` slot array. Removes the cache-line false
  sharing and O(N) scan that affected concurrent posting under
  `MPI_THREAD_MULTIPLE`; allocation uses an `acq_rel` `fetch_or` claim with a
  hardware find-first-zero. The six small fixed tables keep the simpler
  CAS-scan design.
- **Hot paths are now inlinable:** `#[inline]` on `Error::check`/
  `check_with_op` and the non-generic `Request` / `PersistentRequest`
  completion methods; `#[cold]` + `#[inline(never)]` on the cold
  error-construction helpers.
- **Per-call allocations removed from completion paths:** `start_all` /
  `wait_all` / `wait_any` / `wait_some` / `test_any` / `test_some` use stack
  scratch buffers (both the Rust and C sides) instead of allocating on every
  call.
- **`gather_topology` host de-duplication is now O(size)**, down from
  O(size × distinct_hosts), allocating one `String` per distinct host.
- **Dependencies refreshed:** `rand` dev-dependency 0.9 → 0.10 (uses the new
  `RngExt` trait), `cargo update` to latest compatible (cc 1.2.64,
  pkg-config 0.3.33, …), and CI actions bumped (codecov-action v6,
  action-gh-release v3, size-label-action v0.5.7).
- **README repositioned** around FerroMPI's own capabilities rather than a
  scorecard against other crates; ADR-0002 amended for the bitmap design.

### Fixed

- **Use-after-free window on request-table exhaustion closed.** When a
  nonblocking/RMA initiator had already started a transfer but the request
  table was full, the C shim called `MPI_Request_free` — which does not
  cancel an active operation — and returned an error, letting the caller
  drop a buffer MPI was still using. It now drives the orphaned request to
  completion with `MPI_Wait` before returning. Persistent `*_init` shims,
  whose requests are inactive, still use `MPI_Request_free`.
- **ADR-0002 memory-ordering claim corrected:** the alloc-path rationale
  wrongly stated the `acq_rel` claim publishes the subsequent table write;
  the real (external-happens-before) contract is now documented.
- **Broken intra-doc link** in `Error::from_code` that failed the `-D warnings`
  documentation build.
- **CHANGELOG comparison links** repaired: the `[0.4.1]` link was missing and
  `[Unreleased]` still compared from `v0.4.0`.

## [0.4.1] - 2026-05-18

### Added

- **Groups.** `Group` (from `Communicator::group()`, freed on drop) with
  `size`, `rank`, the set operations (`include`, `exclude`, `union`,
  `intersection`, `difference`, `range_include`, `range_exclude` over
  `RankRange` progressions), `compare` (returning `GroupComparison`) and
  `translate_ranks`. `Mpi::create_from_group` builds a communicator from a
  group on MPI 4.0 and later.
- **Custom datatypes.** `CustomDatatype`, committed on construction and
  freed on drop, built with `contiguous`, `vector`, `create_struct` (from
  `StructField`s) and `resized`. `send_custom`, `recv_custom`,
  `isend_custom` and `irecv_custom` send and receive with it; the sealed
  `BytePermutable` trait marks the types they accept.
- **User-defined reductions.** `UserOp<T>` registers a
  `Fn(&[T], &mut [T]) + Send + Sync + 'static` closure with `MPI_Op_create`
  (commutative or not, at most 16 live per process), used by
  `Communicator::allreduce_with_op`.
- **RMA windows (feature `rma`).** `Win<T>` over caller-owned or
  MPI-allocated memory: fence, post/start/complete/wait and passive-target
  lock/lock-all epochs (`WinFenceAssert`, `WinPscwAssert`, `LockType`,
  `WinLockGuard`, `WinLockAllGuard`), flush and sync, blocking and
  request-based put, get and accumulate, and the atomic `get_accumulate`,
  `fetch_and_op` and `compare_and_swap`. `fetch_and_op` and
  `compare_and_swap` return a `PendingFetchResult<T>`; `compare_and_swap`
  takes integer types only (`AtomicMpiDatatype`).
- **Buffered and persistent point-to-point.** `Mpi::buffer_attach` (buffers
  above `i32::MAX` bytes return `Err(InvalidBuffer)`) and `buffer_detach`,
  and the persistent `send_init`, `bsend_init`, `rsend_init`, `ssend_init`
  and `recv_init`.
- **Documentation.** `docs/architecture.md`, `docs/migrating-from-rsmpi.md`,
  `docs/mpi-compatibility.md`, ADR-0001, ADR-0003, ADR-0004 and ADR-0005,
  published in rustdoc under `ferrompi::doc`.
- **V-collective length validation.** `gatherv`, `scatterv`,
  `allgatherv`, `alltoallv`, and their nonblocking variants now return
  `Err(Error::InvalidBuffer)` when `counts.len() != displs.len()`. The
  persistent `*_init` variants already had this guard; the new guards
  bring blocking and nonblocking into parity.
- **Persistent collectives reject oversized counts.** All persistent
  `*_init` shims now return `MPI_ERR_COUNT` when `count > INT_MAX`
  instead of silently truncating the cast to `int`. Full `_c` dispatch
  for persistent operations is deferred.
- **5 new direct-FFI integration tests** for boundary conditions:
  `test_comm_table_concurrency` (4-thread duplicate stress under
  `MPI_THREAD_MULTIPLE`), `test_persistent_count_overflow`,
  `test_waitall_count_overflow`, `test_get_group_invalid_handle`,
  `test_create_from_group_null_handle`. Also new tests in
  `test_user_op.rs` (non-commutative reduction) and `test_waitany.rs`
  (`test_any` / `test_some` polling loops).
- **Send/Sync status table** in the crate-level rustdoc enumerating
  every public type's auto-trait status and rationale (see lib.rs
  "Send/Sync Status of Public Types").
- **37 new SAFETY comments** across `src/comm/{blocking,persistent,
  v_collective}.rs` documenting pointer validity, type-tag mapping,
  and handle ownership at each `unsafe` FFI block.

### Changed

- **`Error::from_code(0)` no longer panics.** Previously
  `assert!(code != 0, ...)`; now returns
  `Error::Internal("from_code called with success code 0")`. Library
  code must not panic — `check_with_op` remains the canonical
  success-vs-error idiom.
- **`Communicator::allreduce_indexed` error tag corrected.** Errors
  now carry `operation: Some("allreduce_indexed")` instead of the
  generic `"allreduce"`. Defensive audit also corrected
  `allreduce_bytes` (was `"allreduce"`, now `"allreduce_bytes"`).
- **`supports_create_from_group` no longer caches transient
  failures.** If `Mpi::version()` fails (e.g., called pre-init), the
  result is not cached; a subsequent call can re-probe.
- **`src/error.rs` migrated to `thiserror v2`.** Both `MpiErrorClass`
  and `Error` now derive `thiserror::Error`. All existing `Display`
  strings preserved byte-for-byte (cobre parsers are safe).
- **Request::Drop documented as blocking.** Added loud `# Drop
  Behavior` rustdoc sections to `Request` and `PersistentRequest`
  explaining the `MPI_Wait`-in-Drop semantics and deadlock risk.
  ADR-0004 gained a Drop-behavior subsection. Cancel-then-wait is
  deferred to v0.5.

### Fixed

- **`Win::fetch_and_op` and `Win::compare_and_swap` are now sound under
  non-blocking RMA semantics.** Previously these methods passed
  stack-local pointers (`addr_of!(origin)`, `result.as_mut_ptr()`) to
  `MPI_Fetch_and_op` / `MPI_Compare_and_swap`, but MPI may not actually
  read/write those buffers until the closing fence/complete/unlock —
  by which time the stack frames have been reused. OpenMPI tolerated
  it; MPICH 4.2.x exhibited the UB as zeroed returns. The fix boxes
  origin (and `compare`, for CAS) and result on the heap; the returned
  `PendingFetchResult<T>` owns the `Box`es so MPI's pointers remain
  valid until `resolve()` is called.
- **`install_errors_return_win` is now best-effort.** Per MPI-3 §9.4.4,
  newly-created windows default to `MPI_ERRORS_ARE_FATAL`. The C shim
  attempts to upgrade to `MPI_ERRORS_RETURN`, but OpenMPI 4.x has been
  observed to reject `MPI_Win_set_errhandler` with `MPI_ERR_WIN` on
  freshly-created windows in some configurations (e.g., `--btl=self,tcp`
  in CI). The shim now logs the failure to `stderr` and keeps the
  window with its MPI default error handler, instead of failing
  `Win::create`/`Win::allocate` outright.
- **Persistent P2P integration tests now add a post-init barrier**
  before issuing `start()`. Without this barrier, OpenMPI 4.x can
  deadlock under `--btl=self,tcp` when rank 0's `start()` issues before
  rank 1's `recv_init` has completed. `test_persistent_p2p`,
  `test_persistent_ssend`, and `test_persistent_bsend` were updated;
  the existing `test_persistent_rsend` already had this barrier.
- **`test_persistent_count_overflow` now skips on MPI < 4.0.**
  Persistent collectives are stubbed (return `MPI_ERR_OTHER`) on
  pre-MPI-4 runtimes like OpenMPI 4.1.x (which reports
  `MPI_VERSION = 3`), so the count guard is never reached.
- **`test_rma_win_create` now gracefully skips when `MPI_Win_create`
  is unsupported.** OpenMPI 4.x with `--btl=self,tcp` (the CI fallback
  when UCX/rdma is unavailable) returns `MPI_ERR_WIN` from
  `MPI_Win_create` over caller-owned memory. `Win::allocate` (which
  uses MPI-managed memory) still tests cleanly.
- **`comm_table` is now thread-safe under `MPI_THREAD_MULTIPLE`.** The
  communicator handle table joined the other 6 handle tables in
  using C11 atomic-CAS slot allocation. Two threads calling
  `world.duplicate()` or `world.split()` concurrently no longer race
  on slot indices.
- **`op_table` reads are now atomic.** The user-defined op table
  joined the others; `op_table[handle]` is `_Atomic(MPI_Op)` and
  accessed via `atomic_store/load_explicit` everywhere.
- **`tables_initialized` is now atomic.** The init guard uses a
  CAS so concurrent first-time initialization is safe (the previous
  plain-int flag was UB-prone under `MPI_THREAD_MULTIPLE`).
- **3 non-atomic acquire-loads in `info_free`/`group_free`/
  `type_free` upgraded to `memory_order_acquire`** for parity with
  the get-side acquire loads.
- **`ferrompi_op_free` preserves the live op on `MPI_Op_free` error**
  instead of unconditionally dropping the Rust closure. If MPI
  rejects the free, the slot remains valid so the trampoline cannot
  invoke a null closure pointer.
- **Window error handlers' return code is now propagated.** All 3
  Win creators (`win_allocate_shared`, `win_create`, `win_allocate`)
  now check `MPI_Win_set_errhandler`'s return code; failures free
  the partial window and surface as `Err`.
- **Overflow guards moved above `malloc` in `waitall`/`startall`.**
  The `count > INT_MAX` check now runs before the allocation
  attempt, preventing wasted allocations on overflow paths.
- **`get_group` sentinel mismatch fixed.** Invalid group handles
  now return `MPI_GROUP_NULL` (was incorrectly returning
  `MPI_GROUP_EMPTY`); 7+ callers' `MPI_GROUP_NULL` guards now fire
  correctly. Slot 0 still returns `MPI_GROUP_EMPTY` as intended.
- **MPI-4 `comm_create_from_group` NULL guard added.** Returns
  `MPI_ERR_OTHER` if the call yields `MPI_COMM_NULL` instead of
  allowing a NULL communicator into the handle table.
- **`reduce_inplace` non-root passes `buf` as `recvbuf`** instead
  of `NULL`, satisfying strict MPI implementations that reject NULL
  for the not-significant-but-must-be-valid `recvbuf` argument.
- **`lib.rs` Capabilities list and Send/Sync table** brought into
  alignment with the actual public API (Groups, CustomDatatype,
  UserOp, distributed Win RMA, Info, persistent P2P).
- **6 doc-precision fixes**: ADR-0005 function rename
  (`ferrompi_call_rust_closure` → `rust_user_op_invoke`), 6
  malformed rustdoc link suffixes in `src/datatype.rs`, 3 stale
  "4561 LOC" citations updated to 4629, migration guide
  `Request::Drop` paragraph corrected, ADR-0004 Drop-behavior
  subsection added.

## [0.4.0] - 2026-04-24

### Breaking Changes

- **`Error::Mpi` gains an `operation` field.** A new field
  `operation: Option<&'static str>` is appended to the `Error::Mpi`
  variant. Consumers pattern-matching `Error::Mpi { class, code, message }`
  without a trailing `..` will fail to compile. Recommended migrations:
  `Error::Mpi { class, code, message, .. }` if the operation tag is
  not needed, or `Error::Mpi { class, code, message, operation }` to
  read it. This bundles the breaking-change boundary that motivates
  the v0.4.0 minor bump.
- **`Display` format change.** When `operation.is_some()`, the error
  message now reads `"MPI error in {op}: ..."` (e.g.
  `"MPI error in bcast: invalid rank (class=ERR_RANK, code=6)"`)
  instead of `"MPI error: ..."`. Consumers parsing the human-readable
  `Display` output (not recommended, but extant) must account for the
  new prefix.

### Added

- **`Error::from_code_with_op(code, op)`** -- Constructs `Error::Mpi`
  with the operation tag pre-populated. Replaces the pattern of
  constructing `Error::from_code` and patching `operation` separately.
- **`Error::check_with_op(code, op)`** -- Mirror of `check` that
  propagates the operation tag on the error path.
- **`examples/test_error_context.rs`** -- Integration example that
  triggers an out-of-range broadcast root and asserts the new
  operation-tagged error format end-to-end.
- **`examples/test_request_table_concurrency.rs`** -- Multi-threaded
  isend/irecv stress test (4 threads × 100 iterations) that exercises
  the request table under `MPI_THREAD_MULTIPLE`.
- **`docs/adr/0002-handle-tables.md`** -- Architecture Decision Record
  explaining the C11-atomics-with-CAS strategy chosen for the request
  handle table and the rejected alternatives (pthread mutex, Treiber
  stack).

### Changed

- **All 101 internal FFI call sites now tag errors with the underlying
  C function name** (e.g., `"bcast"`, `"allreduce"`,
  `"allreduce_init"`, `"wait"`, `"isend"`). When an MPI call fails,
  the resulting `Error::Mpi.operation` is populated with the tag,
  giving downstream code (notably cobre) structured error context
  without needing to invent sentinel values.

### Fixed

- **Request handle table is now safe under `MPI_THREAD_MULTIPLE`.**
  Previously, concurrent `alloc_request` calls could observe the same
  `request_used[i] == 0` slot and both write `1`, with the second
  thread's `request_table[i]` write clobbering the first -- a silent
  lost-request data race that TSan would flag. The C wrapper now uses
  `atomic_compare_exchange_strong_explicit` on `request_used[i]` with
  `memory_order_acq_rel` semantics, paired with an
  `atomic_store_explicit(..., memory_order_release)` on free and an
  `atomic_load_explicit(..., memory_order_acquire)` on read. The
  comm/win/info tables retain their existing implementations and are
  scheduled for hardening in a later release.

## [0.3.0] - 2026-04-10

### Added

- **Topology reporting** -- New `Communicator::topology(&mpi)` collective that
  gathers rank-to-host mapping across all processes and returns a `TopologyInfo`
  struct. The `Display` implementation produces a human-readable report showing
  MPI library version, standard version, thread level, process distribution
  across nodes, and (with the `numa` feature) SLURM job metadata.
- **`Mpi::library_version()`** -- Returns the MPI implementation version string
  (e.g. "Open MPI v4.1.6") by wrapping `MPI_Get_library_version`.
- **`TopologyInfo`**, **`HostEntry`**, and **`SlurmInfo`** public types with
  accessors for programmatic inspection of job topology.
- **`topology` example** -- Demonstrates one-liner topology reporting and
  programmatic access to host/rank mapping.

### Fixed

- 34 findings from security/correctness assessment addressed.

## [0.2.2] - 2026-03-27

### Fixed

- **aarch64 compatibility** -- All `c_char` casts now use `std::ffi::c_char`
  instead of hardcoded `i8`. On aarch64 (ARM), `c_char` is `u8` (unsigned),
  while on x86_64 it is `i8` (signed). The previous `.cast::<i8>()` calls
  caused type mismatches on ARM targets. Affected: `get_version`,
  `get_processor_name`, `error_info`, `info_get`.

## [0.2.1] - 2026-03-27

### Fixed

- **Remove RPATH from linked binaries** -- Build script no longer embeds
  `-Wl,-rpath` with the build machine's library paths. Pre-built release
  binaries were failing on HPC clusters and containers where MPI is installed
  in a different path. Users must ensure `libmpi` is discoverable at runtime
  via `LD_LIBRARY_PATH`, `ldconfig`, or their cluster's module system.

### Changed

- **Repository URLs** -- Updated all URLs after migration to `cobre-rs` org.

## [0.2.0] - 2026-02-13

### Breaking Changes

- Removed all type-specific methods (`_f64`, `_i32`, etc.) in favor of generic `MpiDatatype` API
- `Communicator` is now `Send + Sync` for hybrid MPI+threads programs
- Error type restructured: `Error::MpiError(i32)` → `Error::Mpi { class, code, message }` with `MpiErrorClass` enum providing rich error categorization
- Removed `InvalidRank`, `InvalidCommunicator`, etc. (now covered by `MpiErrorClass` variants)

### Added

- Generic `MpiDatatype` trait for `f32`, `f64`, `i32`, `i64`, `u8`, `u32`, `u64`
- Communicator management: `split()`, `split_type()`, `split_shared()`, `duplicate()`
- MPI_Info object support with RAII lifecycle (`Info` type)
- Complete nonblocking point-to-point: `isend`, `irecv`, `sendrecv`
- Probe/Iprobe: `probe<T>`, `iprobe<T>` with `Status` struct (source, tag, count)
- Scalar reduce variants: `reduce_scalar`, `allreduce_scalar`
- In-place reduce variants: `reduce_inplace`, `allreduce_inplace`
- Scan/Exscan: `scan`, `exscan`, `scan_scalar`, `exscan_scalar` (blocking, nonblocking, persistent)
- V-collectives: `gatherv`, `scatterv`, `allgatherv`, `alltoallv` (blocking, nonblocking, persistent)
- Alltoall: `alltoall` (blocking, nonblocking, persistent)
- Reduce-scatter-block: `reduce_scatter_block` (blocking, nonblocking, persistent)
- All 15 nonblocking collective variants (`i`-prefixed)
- All 15 persistent collective variants (`*_init`, MPI 4.0+)
- Shared memory windows: `SharedWindow<T>` with RAII lock guards (`LockGuard`, `LockAllGuard`) (feature: `rma`)
- Window synchronization: `fence`, `lock`, `lock_all`, `flush`, `flush_all`
- SLURM environment helpers: `is_slurm_job`, `job_id`, `local_rank`, `local_size`, `num_nodes`, `cpus_per_task`, `node_name`, `node_list` (feature: `numa`)
- Comprehensive test suite: unit tests for `slurm` module, MPI integration test runner (`tests/run_mpi_tests.sh`)
- CI matrix: MPICH × OpenMPI × default/rma feature combinations
- New examples: `comm_split`, `scan`, `gatherv`, `shared_memory`, `hybrid_openmp`

### Changed

- C handle table limits expanded: 256 communicators, 16384 requests, 256 windows, 64 infos
- Rich error messages via `MPI_Error_class` + `MPI_Error_string`
- C wrapper layer significantly expanded (~2400 lines, up from ~700)

## [0.1.0] - 2026-01-13

### Added

- Initial release
- MPI 4.0+ support with persistent collectives
- Safe Rust API for MPI operations
- Examples: hello_world, ring, allreduce, nonblocking, persistent_bcast, pi_monte_carlo
- Comprehensive documentation
- Initial CI/CD setup with GitHub Actions

[Unreleased]: https://github.com/cobre-rs/ferrompi/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/cobre-rs/ferrompi/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/cobre-rs/ferrompi/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/cobre-rs/ferrompi/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/cobre-rs/ferrompi/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/cobre-rs/ferrompi/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/cobre-rs/ferrompi/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/cobre-rs/ferrompi/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/cobre-rs/ferrompi/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/cobre-rs/ferrompi/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/cobre-rs/ferrompi/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/cobre-rs/ferrompi/releases/tag/v0.1.0
