//! # ferrompi
//!
//! Safe, generic Rust bindings for MPI (Message Passing Interface).
//!
//! This crate wraps MPI functionality through a thin C layer.
//!
//! ## Capabilities
//!
//! - **Generic API**: All operations work with any [`MpiDatatype`] (`f32`, `f64`, `i32`, `i64`, `u8`, `u32`, `u64`)
//! - **Blocking collectives**: barrier, broadcast, reduce, allreduce, gather, scatter, allgather,
//!   alltoall, scan, exscan, reduce\_scatter\_block, plus V-variants (gatherv, scatterv, allgatherv, alltoallv)
//! - **Nonblocking collectives**: all 15 `i`-prefixed variants, plus six in-place forms, created inside a [`scope`](fn@crate::scope)
//! - **Persistent collectives** (MPI 4.0, or Open MPI 5): `*_init` forms of every blocking collective,
//!   plus six in-place forms, with [`PersistentRequest`] handles
//! - **Large counts**: with an MPI 4.0 library, a count above `i32::MAX` uses MPI's `_c` call
//!   (point-to-point, collectives including persistent ones, RMA); below
//!   MPI 4.0 it returns [`Error::Mpi`] with class [`MpiErrorClass::Count`]. On such a library, a
//!   matched message above `i32::MAX` bytes cannot be discarded by dropping its [`Message`], and
//!   [`Message::mrecv`] tells MPI of at most `i32::MAX` elements of room. The V-collectives
//!   (`gatherv`, `scatterv`, `allgatherv`, `alltoallv`, and their persistent forms), which take
//!   counts as `i32` arrays, and every reduction with a user op, whose user function takes an
//!   `int` length, return that error on every MPI version.
//! - **Scalar and in-place variants**: `reduce_scalar`, `allreduce_scalar`, `reduce_inplace`,
//!   `allreduce_inplace`, `scan_scalar`, `exscan_scalar`
//! - **Point-to-point**: `send`, `recv`, `isend`, `irecv`, `sendrecv`, `probe`, `iprobe`, and the
//!   matched probes `mprobe` and `improbe`, whose [`Message`] only its own `mrecv` can receive
//! - **Persistent point-to-point**: `send_init`, `bsend_init`, `rsend_init`, `ssend_init`,
//!   `recv_init` methods on [`Communicator`], each returning a [`PersistentRequest`]
//! - **Communicator management**: `split`, `split_type`, `split_shared`, `duplicate`
//! - **Group operations**: [`Group`] with incl/excl/union/intersection/difference,
//!   [`RankRange`] for range constructors, [`GroupComparison`].
//!
//!   Note: [`Mpi::create_from_group`] needs MPI 4.0, or Open MPI 5.
//! - **Custom datatypes**: [`CustomDatatype`]
//!   (contiguous/vector/struct/resized) and [`StructField`]
//!   for struct-type builders.
//! - **User-defined reduction operations**: [`UserOp`] wraps `MPI_Op_create`
//!   with safe closure storage and trampoline.
//! - **RMA and shared-memory windows** (feature `rma`): `Win<T>` with
//!   `WinFenceAssert`, `WinPscwAssert`, and closure epochs over
//!   `ActiveEpoch` and `PassiveEpoch`; `Win::allocate_shared` for intra-node
//!   shared memory; `WinView` for access to a window's memory.
//! - **SLURM helpers** (feature `slurm`): Job topology queries via `slurm` module
//! - **Rich error handling**: [`MpiErrorClass`] categorization with messages from the MPI runtime
//!
//! ## Supported Types
//!
//! All communication operations are generic over [`MpiDatatype`]:
//! `f32`, `f64`, `i32`, `i64`, `u8`, `u32`, `u64`
//!
//! ## Quick Start
//!
//! ```no_run
//! use ferrompi::{Mpi, ReduceOp};
//!
//! fn main() -> Result<(), ferrompi::Error> {
//!     let mpi = Mpi::init()?;
//!     let world = mpi.world();
//!
//!     let rank = world.rank();
//!     let size = world.size();
//!     println!("Hello from rank {} of {}", rank, size);
//!
//!     // Generic broadcast — works with any MpiDatatype
//!     let mut data = vec![0.0f64; 100];
//!     if rank == 0 {
//!         data.fill(42.0);
//!     }
//!     world.broadcast(&mut data, 0)?;
//!
//!     // Generic all-reduce
//!     let sum = world.allreduce_scalar(rank as f64, ReduceOp::Sum)?;
//!     println!("Rank {rank}: sum of all ranks = {sum}");
//!
//!     Ok(())
//! }
//! ```
//!
//! ## Feature Flags
//!
//! | Feature | Description | Dependencies |
//! |---------|-------------|--------------|
//! | `rma`   | RMA and shared-memory windows (`Win`, epoch handles, views, RMA operations) | — |
//! | `slurm` | The `slurm` module and `SlurmInfo` | — |
//!
//! `slurm` reads the job's SLURM environment variables and needs no system
//! library.
//!
//! ## Thread Safety
//!
//! [`Communicator`], [`Group`], [`PersistentRequest`], [`Message`], [`Status`],
//! [`CustomDatatype`] and [`UserOp`] are `Send + Sync`; [`Mpi`], [`Request`],
//! `Win<T>`, its epoch handles and `WinView` (feature `rma`) are not.
//!
//! Which thread may call MPI is set by the provided [`ThreadLevel`]; see its
//! documentation for the per-level rules.
//!
//! ## Hybrid MPI+OpenMP
//!
//! For hybrid parallelism, use [`Mpi::init_thread()`] with the appropriate level:
//!
//! - **[`Funneled`](ThreadLevel::Funneled)** (recommended): Only the main thread makes MPI calls.
//!   OpenMP threads handle computation between MPI calls.
//! - **[`Serialized`](ThreadLevel::Serialized)**: Any thread can make MPI calls, but only one at a time.
//! - **[`Multiple`](ThreadLevel::Multiple)**: Full concurrent MPI from any thread (highest overhead).
//!
//! ```no_run
//! use ferrompi::{Mpi, ThreadLevel, ReduceOp};
//!
//! // Request funneled support for hybrid MPI + threads
//! let mpi = Mpi::init_thread(ThreadLevel::Funneled).unwrap();
//! assert!(mpi.thread_level() >= ThreadLevel::Funneled);
//!
//! let world = mpi.world();
//! // Worker threads compute locally, main thread calls MPI
//! let local = 42.0_f64;
//! let global = world.allreduce_scalar(local, ReduceOp::Sum).unwrap();
//! ```
//!
//! ### SLURM Configuration
//!
//! ```bash
//! #SBATCH --ntasks-per-node=4        # MPI ranks per node
//! #SBATCH --cpus-per-task=8          # OpenMP threads per rank
//! export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
//! srun --cpu-bind=cores ./my_program
//! ```
//!
//! Use the `slurm` module (with the `slurm` feature) to read these values at runtime.
//! See `examples/hybrid_openmp.rs` for the full pattern.
//!
//! ## Lifecycle
//!
//! [`Mpi::init`] or [`Mpi::init_thread`] comes first: until one has returned,
//! any other call that would reach MPI returns [`Error::InvalidState`]
//! instead, except the queries MPI allows at any time ([`Mpi::version`],
//! [`Mpi::library_version`], [`Mpi::is_initialized`], [`Mpi::is_finalized`]).
//! Dropping the [`Mpi`] handle finalizes MPI. See [`Mpi`] for what happens to
//! other handles afterwards, and [`Error`] for which failures return `Err`
//! and which abort the process.
//!
//! ## Extended documentation
//!
//! The [`doc`] module embeds the long-form guides and the architecture
//! decision records.

#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]
#![deny(clippy::undocumented_unsafe_blocks, clippy::unwrap_used)]
#![warn(
    clippy::expect_used,
    clippy::panic,
    clippy::allow_attributes_without_reason
)]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        reason = "a unit test fails by panicking"
    )
)]
// Clippy suppressions live at the call site, as `#[allow(clippy::NAME, reason = "...")]`,
// rather than crate-wide.

use std::ffi::{CString, c_char};
use std::io::Write;
use std::marker::PhantomData;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

mod comm;
mod datatype;
mod datatype_builder;
pub mod doc;
mod error;
mod ffi;
mod group;
mod message;
mod op;
mod persistent;
mod request;
mod rt;
mod scope;
#[cfg(feature = "slurm")]
pub mod slurm;
mod status;
mod topology;
#[cfg(feature = "rma")]
mod window;

pub use comm::{Communicator, SplitType};
#[cfg(feature = "rma")]
pub use datatype::AtomicMpiDatatype;
pub use datatype::{
    BytePermutable, DoubleInt, FloatInt, Int2, MpiDatatype, MpiIndexedDatatype, PlainData, ShortInt,
};
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "powerpc64", target_endian = "little")
    )
))]
pub use datatype::{LongDoubleInt, LongInt};
pub use datatype_builder::{CustomDatatype, StructField};
pub use error::{Error, MpiErrorClass, ResourceKind, Result};
pub use group::{Group, GroupComparison, RankRange};
pub use message::Message;
pub use op::{AccumulateOp, CollectiveOp, FetchOp, ReduceOp, UserOp};
pub use persistent::PersistentRequest;
pub use request::Request;
pub use scope::{Scope, scope};
pub use status::{Source, Status, Tag};
#[cfg(feature = "slurm")]
pub use topology::SlurmInfo;
pub use topology::{HostEntry, TopologyInfo};
#[cfg(feature = "rma")]
pub use window::{
    ActiveEpoch, LockType, PassiveEpoch, Win, WinFenceAssert, WinPscwAssert, WinView,
};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// Process-wide buffer attached for buffered sends (`MPI_Buffer_attach`).
///
/// MPI allows at most one attached buffer per process. This static holds the
/// `Box<[u8]>` so that the allocation remains valid for the duration of the
/// attachment. The `Mutex` is held only briefly during `buffer_attach` and
/// `buffer_detach` transitions; MPI itself manages the buffer between those
/// two calls.
static ATTACHED_BUFFER: Mutex<Option<Box<[u8]>>> = Mutex::new(None);

/// MPI thread support levels.
///
/// | Level | Who may call MPI | Synchronization |
/// |-------|-------------------|------------------|
/// | [`Single`](ThreadLevel::Single) | Only the thread that called [`Mpi::init_thread`] | N/A |
/// | [`Funneled`](ThreadLevel::Funneled) | Only the thread that called [`Mpi::init_thread`] | N/A |
/// | [`Serialized`](ThreadLevel::Serialized) | Any thread | Caller serializes; debug builds detect an overlap |
/// | [`Multiple`](ThreadLevel::Multiple) | Any thread | Collective calls on one communicator must be issued in the same order on every process |
///
/// A call from any other thread at [`Single`](ThreadLevel::Single) or
/// [`Funneled`](ThreadLevel::Funneled) returns
/// `Err(`[`Error::ThreadLevelViolation`]`)` without calling MPI. At
/// [`Serialized`](ThreadLevel::Serialized), the caller must serialize its own
/// calls; a debug build that detects two calls overlapping also returns that
/// error (a consuming [`Request::wait`](crate::Request::wait), the final wait
/// of a [`scope`](crate::scope()) and the closing call of an RMA epoch abort
/// the process instead), but a release build does not check.
///
/// [`Mpi::thread_level()`] reports the level MPI actually granted, which may
/// be lower than the level requested to [`Mpi::init_thread`]; it is the
/// granted level, not the requested one, that these rules apply to.
///
/// At [`Serialized`](ThreadLevel::Serialized) and
/// [`Multiple`](ThreadLevel::Multiple), MPI matches collective calls on a
/// communicator in the order each process issues them (MPI-4.1 §11.6.2), so
/// threads that share a communicator must issue its collective calls in the
/// same order on every process. A mutex alone does not ensure that: the threads
/// can take turns in a different order on each process. Give each thread its
/// own communicator ([`Communicator::duplicate`](crate::Communicator::duplicate)),
/// or make every collective call on one communicator from one thread.
/// `Communicator` is `Sync`, so the compiler does not prevent the mismatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(i32)]
pub enum ThreadLevel {
    /// Only single-threaded execution
    Single = 0,
    /// Multi-threaded, but MPI calls only from main thread
    Funneled = 1,
    /// Multi-threaded, but MPI calls serialized by user
    Serialized = 2,
    /// Full multi-threaded support
    Multiple = 3,
}

/// MPI environment handle.
///
/// # Lifecycle
///
/// There is one `Mpi` per process. While a handle is alive,
/// [`Mpi::init`]/[`Mpi::init_thread`] return
/// `Err(`[`Error::AlreadyInitialized`]`)`; once it is dropped, they return
/// `Err(`[`Error::Finalized`]`)`. MPI cannot be re-initialized.
///
/// Until one of the two has returned, the constructors that take no handle
/// ([`UserOp::new`], [`UserOp::new_noncommutative`],
/// [`CustomDatatype::contiguous`], [`CustomDatatype::vector`] and
/// [`CustomDatatype::create_struct`]) return
/// `Err(`[`Error::InvalidState`]`)` without calling MPI, on every thread.
///
/// Dropping this handle finalizes MPI. Afterward, every method that calls
/// MPI through a communicator, group, request, window, datatype or
/// user op returns `Err(`[`Error::Finalized`]`)` without calling MPI. The
/// queries the MPI standard allows at any time ([`Mpi::version`],
/// [`Mpi::library_version`], [`Mpi::is_initialized`],
/// [`Mpi::is_finalized`]) still answer. A communicator, request, window,
/// datatype, group or user op that outlives this handle makes no
/// MPI call when it is dropped.
///
/// If any window (feature `rma`) is still alive when this handle is
/// dropped — whatever constructed it — `MPI_Finalize` is skipped instead,
/// with a stderr warning, because some MPI implementations free
/// MPI-allocated window memory inside `MPI_Finalize` itself, and some abort
/// while tearing down internal state that still tracks a live window;
/// window memory stays valid until the process exits. Launchers can report
/// such an exit differently from a clean one; see
/// [`doc::mpi_compatibility`].
///
/// `MPI_Finalize` is also skipped, with a stderr warning, if any
/// [`PersistentRequest`] is active, whatever thread holds it: finalizing with a
/// request pending is erroneous (MPI-4.1 §11.2.2), and the request can be moved
/// to a thread this drop cannot wait for. The request can still be completed
/// with `wait`/`test` afterwards; dropping it then makes no MPI call and leaks
/// its handle and, if it is still active, its buffers.
///
/// The same holds while a [`Message`] from a matched probe is unreceived,
/// whatever thread holds it: MPI requires every matched message to be received
/// before `MPI_Finalize` (MPI-4.1 §11.2.2). It can still be received with
/// `mrecv`, or dropped, afterwards.
///
/// The same holds while a nonblocking [`scope`](crate::scope()) is open on the
/// thread that drops this handle: its requests complete when the scope ends.
/// A scope open on another thread is waited for instead, with no timeout, at
/// every thread level.
///
/// A `wait` or `test` of a persistent request, an `mrecv`, a [`Message`] drop
/// or a probe that matches nothing, run on another thread while this handle is
/// dropped, can make the drop skip `MPI_Finalize`, although nothing is left
/// outstanding once that call returns.
///
/// When `MPI_Finalize` is skipped, MPI stays initialized: a `wait` or `test`
/// on a request still pending completes it, a `cancel` on one still reaches
/// MPI, a matched [`Message`] can still be received, an open RMA epoch still
/// issues its closing call (fence, `MPI_Win_complete`, unlock; it can wait
/// for a peer that no longer calls MPI), and an exposure epoch can still be
/// waited for or tested; every other call returns
/// `Err(`[`Error::Finalized`]`)`, and handles dropped afterwards are leaked
/// without an MPI call, except a [`Message`], whose drop still receives it.
///
/// At [`ThreadLevel::Single`]/[`ThreadLevel::Funneled`], dropping a handle
/// whose `Drop` calls MPI — a [`PersistentRequest`], a communicator other than
/// the world, a window, a datatype, group or user op — on a
/// thread other than the one that called [`Mpi::init`]/[`Mpi::init_thread`]
/// prints `ferrompi: <Type> dropped on thread <name or id>` to stderr and
/// aborts the process. A [`Message`] is the exception: dropped there, it makes
/// no MPI call and stays unreceived, so this handle's drop skips
/// `MPI_Finalize`.
///
/// At [`ThreadLevel::Serialized`]/[`ThreadLevel::Multiple`], dropping this
/// handle waits for every MPI call that other threads have in progress
/// through this crate to return; a call that starts after the drop began
/// returns `Err(`[`Error::Finalized`]`)` without calling MPI, except a
/// completion, test or cancel call on a request that a scope open on another
/// thread still holds, which the drop waits for. A `wait` or `test` on an
/// active [`PersistentRequest`] is admitted too, and the drop does not wait for
/// the request. So is the `mrecv` or the drop of a matched [`Message`]. The
/// closing call of a fence, PSCW access or passive-target epoch (the unlock),
/// `Win::wait_exposure` and `Win::test_exposure` (feature `rma`) are admitted
/// too: the drop does not wait for an epoch, because the epoch's window keeps
/// it on the skip path. A thread blocked forever inside an MPI call, for
/// example in a collective its peers never enter, blocks the drop; MPI requires
/// every thread's MPI calls to complete before `MPI_Finalize`.
///
/// A call that would fail one of the checks above (finalized, wrong
/// thread) and is also given invalid arguments may return the argument
/// error (for example [`Error::BufferSize`]) instead of
/// `Err(`[`Error::Finalized`]`)`/`Err(`[`Error::ThreadLevelViolation`]`)`;
/// the order in which these checks run is not part of the API.
///
/// # Example
///
/// ```no_run
/// use ferrompi::Mpi;
///
/// let mpi = Mpi::init().expect("Failed to initialize MPI");
/// let world = mpi.world();
/// println!("Running on {} processes", world.size());
/// // MPI is finalized when `mpi` goes out of scope
/// ```
pub struct Mpi {
    /// The thread level that was provided
    thread_level: ThreadLevel,
    /// This process's rank in `MPI_COMM_WORLD`, read once at init
    world_rank: i32,
    /// The size of `MPI_COMM_WORLD`, read once at init
    world_size: i32,
    /// Marker to make Mpi !Send and !Sync
    _marker: PhantomData<*const ()>,
}

impl Mpi {
    /// Initialize MPI with single-threaded support.
    ///
    /// # Errors
    ///
    /// Returns `Err(`[`Error::AlreadyInitialized`]`)` while an `Mpi` handle
    /// exists or another thread is initializing, `Err(`[`Error::Finalized`]`)`
    /// once an `Mpi` handle has been dropped or MPI has been finalized,
    /// `Err(`[`Error::InvalidState`]`)` once an earlier
    /// `MPI_Init_thread` in this process failed: MPI permits no second call,
    /// or `Err(`[`Error::Mpi`]`)` if `MPI_Init_thread` itself fails. An error
    /// inside `MPI_Init_thread` itself usually aborts the process before
    /// `Err(`[`Error::Mpi`]`)` can be returned; see [`Error`]. If MPI then
    /// fails to report this process's rank or the size of `MPI_COMM_WORLD`,
    /// that error is returned and MPI is finalized, as it is when an `Mpi`
    /// handle is dropped.
    pub fn init() -> Result<Self> {
        Self::init_thread(ThreadLevel::Single)
    }

    /// Initialize MPI with the specified thread support level.
    ///
    /// # Arguments
    ///
    /// * `required` - The minimum thread support level required
    ///
    /// # Returns
    ///
    /// Returns the MPI handle. The actual thread support level provided can be
    /// queried with [`thread_level()`](Self::thread_level).
    ///
    /// # Errors
    ///
    /// Returns `Err(`[`Error::AlreadyInitialized`]`)` while an `Mpi` handle
    /// exists or another thread is initializing, `Err(`[`Error::Finalized`]`)`
    /// once an `Mpi` handle has been dropped or MPI has been finalized,
    /// `Err(`[`Error::InvalidState`]`)` once an earlier
    /// `MPI_Init_thread` in this process failed: MPI permits no second call,
    /// or `Err(`[`Error::Mpi`]`)` if `MPI_Init_thread` itself fails. An error
    /// inside `MPI_Init_thread` itself usually aborts the process before
    /// `Err(`[`Error::Mpi`]`)` can be returned; see [`Error`]. That error's
    /// class is [`MpiErrorClass::Unknown`], because MPI cannot be asked for
    /// the class of an error from its own initialization. If MPI then fails
    /// to report this process's rank or the size of `MPI_COMM_WORLD`, that
    /// error is returned and MPI is finalized, as it is when an `Mpi` handle
    /// is dropped.
    pub fn init_thread(required: ThreadLevel) -> Result<Self> {
        rt::begin_init()?;

        let mut already_finalized: i32 = 0;
        // SAFETY: already_finalized is a local out-parameter that
        // ferrompi_finalized writes before this reads it below;
        // ferrompi_finalized is legal to call at any point in the process
        // lifecycle, including before MPI_Init_thread.
        unsafe { ffi::ferrompi_finalized(&mut already_finalized) };
        if already_finalized != 0 {
            rt::init_found_finalized();
            return Err(Error::Finalized);
        }

        let mut provided: i32 = 0;
        // SAFETY: provided is a local out-parameter written by MPI_Init_thread;
        // rt::begin_init's compare-exchange above guarantees this is the only
        // MPI_Init_thread call in the process at a time, and the finalized
        // check above guarantees MPI has not already been finalized.
        let ret = unsafe { ffi::ferrompi_init_thread(required as i32, &mut provided) };

        if ret != 0 {
            rt::init_failed();
            return Err(Error::Mpi {
                class: MpiErrorClass::Unknown,
                code: ret,
                message: format!("MPI_Init_thread failed with code {ret}"),
                operation: Some("init_thread"),
            });
        }

        let thread_level = match provided {
            0 => ThreadLevel::Single,
            1 => ThreadLevel::Funneled,
            2 => ThreadLevel::Serialized,
            _ => ThreadLevel::Multiple,
        };

        // Read before `rt::activate`: until then the guard admits this thread
        // and no other, so only MPI itself can fail this.
        let mut world = ffi::FerrompiComm::default();
        // SAFETY: `world` is a local out-parameter that `ferrompi_comm_world`
        // writes whole on success; MPI is initialized and no other thread can
        // call MPI yet.
        let ret = unsafe { ffi::ferrompi_comm_world(&mut world) };
        let world_read = Error::check_with_op(ret, "comm_world");
        if world_read.is_ok() {
            comm::WORLD.store(world.handle, Ordering::Release);
        }

        rt::activate(thread_level);

        let mpi = Mpi {
            thread_level,
            world_rank: world.rank,
            world_size: world.size,
            _marker: PhantomData,
        };
        // If the read failed, `?` drops `mpi`, which finalizes MPI.
        world_read?;
        Ok(mpi)
    }

    /// Get the thread support level that was provided.
    pub fn thread_level(&self) -> ThreadLevel {
        self.thread_level
    }

    /// Get a handle to `MPI_COMM_WORLD`.
    ///
    /// Makes no MPI call: the rank and size were read when MPI was
    /// initialized, and neither changes afterwards.
    pub fn world(&self) -> Communicator {
        Communicator {
            handle: comm::WORLD.load(Ordering::Acquire),
            rank: self.world_rank,
            size: self.world_size,
        }
    }

    /// Get the current wall-clock time (`MPI_Wtime`), in seconds.
    ///
    /// This is a high-resolution timer suitable for benchmarking. It takes
    /// `&self` because MPI must be initialized and not yet finalized; code
    /// without the handle can use [`std::time::Instant`].
    pub fn wtime(&self) -> f64 {
        // SAFETY: ferrompi_wtime takes no pointer arguments and touches no
        // Rust-owned memory; `&self` proves MPI is initialized and not
        // finalized, and `Mpi` is neither `Send` nor `Sync`, so this runs on
        // the thread that initialized MPI.
        unsafe { ffi::ferrompi_wtime() }
    }

    /// Get the MPI library version string (implementation-specific).
    ///
    /// Returns a string such as `"Open MPI v4.1.6"` or `"Intel(R) MPI Library 2021.7"`.
    /// This wraps `MPI_Get_library_version`.
    /// The string ends before the first NUL character, with trailing whitespace removed.
    pub fn library_version() -> Result<String> {
        let mut buf = [0u8; 8192];
        let mut len: i32 = 0;
        // SAFETY: buf is a local 8192-byte buffer; MPI writes at most
        // MPI_MAX_LIBRARY_VERSION_STRING bytes, which the C layer asserts at build time
        // is at most 8192, and reports the length through the local `len`.
        let ret = unsafe {
            ffi::ferrompi_get_library_version(buf.as_mut_ptr().cast::<c_char>(), &mut len)
        };
        Error::check_with_op(ret, "get_library_version")?;
        let len = (len.max(0) as usize).min(buf.len());
        // Open MPI counts the terminating NUL in `len`; some implementations
        // append trailing whitespace.
        let len = buf[..len].iter().position(|&b| b == 0).unwrap_or(len);
        let s = std::str::from_utf8(&buf[..len])
            .map_err(|_| Error::Internal("Invalid UTF-8 in library version string".into()))?;
        Ok(s.trim_end().to_string())
    }

    /// Get the MPI standard version string (e.g., "MPI 4.0").
    pub fn version() -> Result<String> {
        let mut buf = [0u8; 256];
        let mut len: i32 = 0;
        // SAFETY: buf is a local 256-byte buffer, large enough for an MPI
        // version string ("MPI x.y"); the C layer writes at most buf.len()
        // bytes into it and reports the written length through `len`.
        let ret = unsafe { ffi::ferrompi_get_version(buf.as_mut_ptr().cast::<c_char>(), &mut len) };
        Error::check_with_op(ret, "get_version")?;

        let len = (len.max(0) as usize).min(buf.len());
        let s = std::str::from_utf8(&buf[..len])
            .map_err(|_| Error::Internal("Invalid UTF-8 in version string".into()))?;
        Ok(s.to_string())
    }

    /// Check if MPI has been initialized.
    pub fn is_initialized() -> bool {
        let mut flag: i32 = 0;
        // SAFETY: flag is a local out-parameter that ferrompi_initialized writes
        // before this function reads it below.
        unsafe { ffi::ferrompi_initialized(&mut flag) };
        flag != 0
    }

    /// Check if MPI has been finalized.
    ///
    /// Returns `true` from the start of the `Mpi` handle's drop, including
    /// when `MPI_Finalize` itself was skipped (see [`Mpi`]'s lifecycle section
    /// for when it is).
    pub fn is_finalized() -> bool {
        if rt::is_finalized() {
            return true;
        }
        let mut flag: i32 = 0;
        // SAFETY: flag is a local out-parameter that ferrompi_finalized writes
        // before this function reads it below.
        unsafe { ffi::ferrompi_finalized(&mut flag) };
        flag != 0
    }

    /// Create a communicator from a group without requiring a parent
    /// communicator (MPI 4.0, or Open MPI 5).
    ///
    /// Every member of `group` must make the call, with a group of the same
    /// members in the same order and with the same `stringtag`
    /// (MPI-4.1 §7.4.2, p.339). These rules are not checked, here or by MPICH
    /// and Open MPI: if the members pass different groups or string tags, the
    /// call can block, or return communicators on which a later call blocks.
    ///
    /// MPI bounds the length of `stringtag`: with its terminating NUL it must
    /// fit in `MPI_MAX_STRINGTAG_LEN` bytes, a limit of at least 63
    /// (MPI-4.1 §7.4.2, p.339), so up to 62 bytes are portable. A tag that
    /// does not fit in the linked library's limit is refused before any MPI
    /// call: the limit is 256 in MPICH 4.2 and, unless the library was built
    /// with another, 1024 in Open MPI 5.0.
    ///
    /// Returns `Ok(Some(comm))` to a member of `group`, and `Ok(None)` when
    /// the caller gets no communicator:
    /// - with the empty group, where the call is local
    ///   (MPI-4.1 §7.4.2, p.339);
    /// - on a rank that is not a member of a non-empty `group`. MPI-4.1 does
    ///   not spell this case out for `MPI_Comm_create_from_group`: it calls the
    ///   function similar to `MPI_Comm_create_group`, which returns no
    ///   communicator to such a rank (MPI-4.1 §7.4.2, p.328). Both cases are
    ///   answered without an MPI call, so the result is the same on every
    ///   library: MPICH 5.0.x and Open MPI 6.0.0rc4 do not handle that call
    ///   for such a rank.
    ///
    /// # Errors
    ///
    /// - Returns `Err(`[`Error::InvalidArgument`]`)` if `stringtag` contains a
    ///   NUL byte, or does not fit in the library's `MPI_MAX_STRINGTAG_LEN`
    ///   bytes with its terminating NUL (no MPI call is made in either case).
    /// - Returns `Err(Error::NotSupported(_))` when ferrompi was built
    ///   against an MPI older than 4.0 other than Open MPI 5, whatever the
    ///   length of the tag: such a library defines no limit.
    /// - Returns `Err(Error::Mpi { .. })` if the underlying MPI call fails.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use ferrompi::Mpi;
    ///
    /// let mpi = Mpi::init().unwrap();
    /// let world = mpi.world();
    /// let g = world.group().unwrap();
    /// // All ranks participate with the same tag.
    /// let comm = mpi
    ///     .create_from_group(&g, "my-tag")
    ///     .unwrap()
    ///     .expect("every rank is in the group");
    /// assert_eq!(comm.size(), world.size());
    /// ```
    pub fn create_from_group(
        &self,
        group: &group::Group,
        stringtag: &str,
    ) -> Result<Option<Communicator>> {
        let c_tag = CString::new(stringtag).map_err(|_| Error::InvalidArgument {
            arg: "stringtag",
            reason: "contains a NUL byte",
        })?;
        // SAFETY: the call takes no argument and makes no MPI call.
        let limit = unsafe { ffi::ferrompi_max_stringtag_len() };
        // The limit counts the terminating NUL (MPI-4.1 §19.3.9, p.847). An
        // allocation is at most `isize::MAX` bytes, so the cast is exact.
        if c_tag.as_bytes_with_nul().len() as i64 > limit {
            return Err(Error::InvalidArgument {
                arg: "stringtag",
                reason: "longer than MPI_MAX_STRINGTAG_LEN allows",
            });
        }
        let mut new_comm = ffi::FerrompiComm::default();
        // SAFETY: c_tag.as_ptr() is a valid, null-terminated C string that
        // lives for the duration of this call. group.handle is the MPI_Group of
        // a live Group.
        // &mut new_comm is a pointer to a stack-allocated FerrompiComm.
        let ret = unsafe {
            ffi::ferrompi_comm_create_from_group(group.handle, c_tag.as_ptr(), &mut new_comm)
        };
        Error::check_with_op(ret, "comm_create_from_group")?;
        Ok(Communicator::from_info(new_comm))
    }

    /// Attach a user-provided buffer for use by buffered sends.
    ///
    /// This wraps `MPI_Buffer_attach`. Once attached, the buffer is owned by
    /// MPI until [`buffer_detach`](Self::buffer_detach) is called. Only one
    /// buffer may be attached per process at a time; attempting to attach a
    /// second buffer without first detaching returns
    /// `Err(`[`Error::InvalidState`]`)`.
    ///
    /// The `buffer` is stored in a process-wide static so its allocation
    /// remains valid for the lifetime of the attachment. You must not access
    /// the raw bytes of `buffer` between `buffer_attach` and `buffer_detach` —
    /// MPI owns the contents during that window.
    ///
    /// # Buffer Sizing
    ///
    /// The recommended buffer size for `N` buffered sends of `count` elements
    /// of type `T` is:
    ///
    /// ```text
    /// N * (MPI_BSEND_OVERHEAD + count * size_of::<T>())
    /// ```
    ///
    /// `MPI_BSEND_OVERHEAD` is implementation-specific; use at least a few
    /// hundred extra bytes per buffered send. For safety, use a generous margin.
    ///
    /// Buffers larger than `i32::MAX` bytes are rejected with
    /// `Err(`[`Error::InvalidArgument`]`)` before the FFI call; the
    /// underlying `MPI_Buffer_attach` takes an `int` count and cannot
    /// address larger buffers. An empty buffer is rejected the same way:
    /// every MPI refuses it, each with an error of its own.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidArgument`] if `buffer` is empty or
    ///   `buffer.len() > i32::MAX as usize`.
    /// - [`Error::InvalidState`] if a buffer is already attached.
    /// - [`Error::Mpi`] if `MPI_Buffer_attach` fails.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use ferrompi::Mpi;
    /// let mpi = Mpi::init().unwrap();
    /// mpi.buffer_attach(vec![0u8; 64 * 1024].into_boxed_slice()).unwrap();
    /// // ... buffered sends here ...
    /// let _ = mpi.buffer_detach().unwrap();
    /// ```
    pub fn buffer_attach(&self, buffer: Box<[u8]>) -> Result<()> {
        let mut guard = ATTACHED_BUFFER
            .lock()
            .map_err(|_| Error::Internal("ATTACHED_BUFFER mutex poisoned".into()))?;
        if guard.is_some() {
            return Err(Error::InvalidState {
                reason: "a buffer is already attached",
            });
        }
        if buffer.is_empty() {
            return Err(Error::InvalidArgument {
                arg: "buffer",
                reason: "empty",
            });
        }
        if buffer.len() > i32::MAX as usize {
            return Err(Error::InvalidArgument {
                arg: "buffer",
                reason: "longer than i32::MAX bytes",
            });
        }
        let ptr = buffer.as_ptr() as *mut std::ffi::c_void;
        let size = buffer.len() as i64;
        // Store the box in the static BEFORE calling MPI so the memory is
        // guaranteed alive when MPI begins using the buffer.
        *guard = Some(buffer);
        // SAFETY: ptr points to the boxed slice we just stored in the static;
        // the allocation remains valid until buffer_detach drops it. size is
        // the exact byte length of that allocation.
        let ret = unsafe { ffi::ferrompi_buffer_attach(ptr, size) };
        if ret != 0 {
            // Roll back: reclaim the box so the caller can retry.
            guard.take();
            return Err(Error::from_code_with_op(ret, "buffer_attach"));
        }
        Ok(())
    }

    /// Detach the previously attached buffer and return it to the caller.
    ///
    /// This wraps `MPI_Buffer_detach`. The call **blocks** until all buffered
    /// sends that are currently using the buffer have completed. Once this
    /// returns, the returned `Box<[u8]>` is owned by the caller again and
    /// may be dropped or reused.
    ///
    /// Do **not** call this from a `Drop` implementation (e.g., on a wrapper
    /// around `Mpi`). `MPI_Buffer_detach` blocks until pending sends drain;
    /// blocking inside `Drop` can produce hard-to-diagnose hangs.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidState`] if no buffer is currently attached.
    /// - [`Error::Mpi`] if `MPI_Buffer_detach` fails.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use ferrompi::Mpi;
    /// let mpi = Mpi::init().unwrap();
    /// mpi.buffer_attach(vec![0u8; 64 * 1024].into_boxed_slice()).unwrap();
    /// // ... buffered sends ...
    /// let _buf = mpi.buffer_detach().unwrap(); // dropped here
    /// ```
    pub fn buffer_detach(&self) -> Result<Box<[u8]>> {
        let mut guard = ATTACHED_BUFFER
            .lock()
            .map_err(|_| Error::Internal("ATTACHED_BUFFER mutex poisoned".into()))?;
        // The lock is held until the end, so no other thread sees the static
        // empty while MPI still holds the buffer.
        let Some(buffer) = guard.take() else {
            return Err(Error::InvalidState {
                reason: "no buffer is attached",
            });
        };
        let mut out_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let mut out_size: i64 = 0;
        // SAFETY: out_ptr and out_size are valid stack-allocated output parameters.
        // MPI_Buffer_detach writes the buffer pointer and its size into them.
        let ret = unsafe { ffi::ferrompi_buffer_detach(&mut out_ptr, &mut out_size) };
        if ret != 0 {
            *guard = Some(buffer);
            return Err(Error::from_code_with_op(ret, "buffer_detach"));
        }
        Ok(buffer)
    }
}

impl Drop for Mpi {
    fn drop(&mut self) {
        // rt::begin_finalize() moves the lifecycle state from Active to
        // Finalizing, which refuses new calls, frees and scope opens but
        // still admits the completion calls of requests already pending, and
        // at Serialized/Multiple waits for the calls other threads have in
        // progress. If finalize_skip_reason() names a reason, the state stays
        // Finalizing for the rest of the process and MPI stays initialized.
        // Otherwise rt::end_finalize() stores Finalized, waits for the
        // completion calls admitted meanwhile, and only then does
        // ferrompi_finalize run, so a handle dropped from then on observes
        // Finalized and makes no MPI call. begin_finalize returns false for a
        // stub Mpi built without init (Uninit) and for a second call on an
        // already-finalized state, so this runs ferrompi_finalize at most once.
        if !rt::begin_finalize() {
            return;
        }
        if let Some(reason) = finalize_skip_reason() {
            // A single write so concurrent ranks' output cannot interleave mid-line.
            let msg = format!("ferrompi: MPI_Finalize skipped: {reason}\n");
            let _ = std::io::stderr().write_all(msg.as_bytes());
            return;
        }
        rt::end_finalize();
        // SAFETY: rt::begin_finalize() just returned true, so state was Active —
        // MPI_Init(_thread) succeeded and MPI_Finalize has not yet been
        // called for this process.
        unsafe {
            ffi::ferrompi_finalize();
        }
    }
}

/// Why `Mpi::drop` must not call `MPI_Finalize`, or `None` when it may: a
/// nonblocking scope open on the dropping thread, an active persistent request
/// or an unreceived matched message on any thread, or a live window (feature
/// `rma`). This is the one place the skip is decided.
fn finalize_skip_reason() -> Option<String> {
    if rt::scopes_on_this_thread() > 0 {
        return Some(
            "a nonblocking scope is still open on this thread; its requests complete when the scope ends"
                .into(),
        );
    }
    let live = rt::live_handle_tokens();
    if live > 0 {
        return Some(format!(
            "{live} persistent request(s) still active or matched message(s) not yet received; request buffers stay valid until the process exits"
        ));
    }
    #[cfg(feature = "rma")]
    {
        let live = window::live_windows();
        if live > 0 {
            return Some(format!(
                "{live} window(s) still alive; their memory stays valid until the process exits"
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{ATTACHED_BUFFER, Error, Mpi, ThreadLevel, group};
    use std::marker::PhantomData;

    /// Minimal stub `Mpi` handle for tests that never call `Mpi::init`
    /// because their early-return path fires before any MPI call.
    fn stub_mpi() -> Mpi {
        Mpi {
            thread_level: ThreadLevel::Single,
            world_rank: 3,
            world_size: 8,
            _marker: PhantomData,
        }
    }

    /// `world()` on a stub handle: any MPI call here would run before
    /// `MPI_Init_thread`.
    #[test]
    fn world_is_built_from_the_rank_and_size_read_at_init() {
        let world = stub_mpi().world();
        assert_eq!((world.rank(), world.size()), (3, 8));
    }

    // ── ThreadLevel tests ──────────────────────────────────────────────

    #[test]
    fn thread_level_repr_values() {
        assert_eq!(ThreadLevel::Single as i32, 0);
        assert_eq!(ThreadLevel::Funneled as i32, 1);
        assert_eq!(ThreadLevel::Serialized as i32, 2);
        assert_eq!(ThreadLevel::Multiple as i32, 3);
    }

    // ── Mpi::buffer_attach / buffer_detach unit tests ─────────────────────

    /// Three guard paths of the attached-buffer static in one test, so no other
    /// test can interleave with the shared state: detach with nothing attached
    /// and attach while a buffer is attached return `Err(InvalidState)`, and
    /// an empty buffer returns `Err(InvalidArgument)` and is not stored, all
    /// without reaching MPI (the static is seeded directly).
    #[test]
    fn buffer_attach_detach_guards_refuse_misuse() {
        let mpi = stub_mpi();

        *ATTACHED_BUFFER.lock().unwrap() = None;
        let result = mpi.buffer_detach();
        assert!(
            matches!(
                result,
                Err(Error::InvalidState {
                    reason: "no buffer is attached"
                })
            ),
            "expected Err(InvalidState) on detach without attach, got: {result:?}"
        );

        *ATTACHED_BUFFER.lock().unwrap() = Some(vec![0u8; 4].into_boxed_slice());
        let result = mpi.buffer_attach(vec![0u8; 8].into_boxed_slice());
        assert!(
            matches!(
                result,
                Err(Error::InvalidState {
                    reason: "a buffer is already attached"
                })
            ),
            "expected Err(InvalidState) on double attach, got: {result:?}"
        );

        ATTACHED_BUFFER.lock().unwrap().take();
        let result = mpi.buffer_attach(Box::new([]));
        assert!(
            matches!(
                result,
                Err(Error::InvalidArgument {
                    arg: "buffer",
                    reason: "empty"
                })
            ),
            "expected Err(InvalidArgument) for an empty buffer, got: {result:?}"
        );
        assert!(
            ATTACHED_BUFFER.lock().unwrap().is_none(),
            "a refused buffer must not be stored"
        );
    }

    // ── finalize_skip_reason unit tests ───────────────────────────────────

    #[test]
    fn finalize_skip_reason_names_an_open_scope() {
        let reason =
            crate::scope(|_| Ok(super::finalize_skip_reason())).expect("an empty scope returns Ok");
        assert_eq!(
            reason.as_deref(),
            Some(
                "a nonblocking scope is still open on this thread; its requests complete when the scope ends"
            )
        );
        assert_eq!(crate::rt::scopes_on_this_thread(), 0);
    }

    #[test]
    fn finalize_skip_reason_names_an_active_persistent_request() {
        let before = crate::rt::live_handle_tokens();
        let token = crate::rt::open_handle_tokens(1)
            .expect("an uninitialized process opens a token")
            .take()
            .expect("one token was opened");
        let reason = super::finalize_skip_reason().expect("an active request skips the finalize");
        assert!(
            reason.contains("persistent request(s) still active"),
            "unexpected reason: {reason}"
        );
        drop(token);
        // Other tests hold tokens for a moment too, so wait for the sum to come
        // back to its earlier value instead of asserting zero.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut live = crate::rt::live_handle_tokens();
        while live > before && std::time::Instant::now() < deadline {
            std::thread::yield_now();
            live = crate::rt::live_handle_tokens();
        }
        assert!(live <= before);
    }

    // ── public enum shapes ────────────────────────────────────────────────

    /// Each match has no wildcard arm and no `cfg`, so a variant that exists
    /// under one feature set only stops this test compiling in the other.
    #[test]
    fn public_enums_have_one_shape_in_every_feature_set() {
        use crate::{
            GroupComparison, MpiErrorClass, ReduceOp, ResourceKind, Source, SplitType, Tag,
        };

        let _ = |e: &Error| match e {
            Error::AlreadyInitialized
            | Error::Finalized
            | Error::ThreadLevelViolation
            | Error::InvalidArgument { .. }
            | Error::BufferSize { .. }
            | Error::InvalidState { .. }
            | Error::Mpi { .. }
            | Error::NotSupported(_)
            | Error::ResourceExhausted { .. }
            | Error::Internal(_) => {}
        };
        let _ = |c: MpiErrorClass| match c {
            MpiErrorClass::Success
            | MpiErrorClass::Buffer
            | MpiErrorClass::Count
            | MpiErrorClass::Type
            | MpiErrorClass::Tag
            | MpiErrorClass::Comm
            | MpiErrorClass::Rank
            | MpiErrorClass::Request
            | MpiErrorClass::Root
            | MpiErrorClass::Group
            | MpiErrorClass::Op
            | MpiErrorClass::Topology
            | MpiErrorClass::Dims
            | MpiErrorClass::Arg
            | MpiErrorClass::Unknown
            | MpiErrorClass::Truncate
            | MpiErrorClass::Other
            | MpiErrorClass::Intern
            | MpiErrorClass::InStatus
            | MpiErrorClass::Pending
            | MpiErrorClass::Win
            | MpiErrorClass::Info
            | MpiErrorClass::File
            | MpiErrorClass::Raw(_) => {}
        };
        let _ = |r: ResourceKind| match r {
            ResourceKind::Operation => {}
        };
        let _ = |op: ReduceOp| match op {
            ReduceOp::Sum
            | ReduceOp::Max
            | ReduceOp::Min
            | ReduceOp::Prod
            | ReduceOp::BitwiseOr
            | ReduceOp::BitwiseAnd
            | ReduceOp::BitwiseXor
            | ReduceOp::LogicalOr
            | ReduceOp::LogicalAnd
            | ReduceOp::LogicalXor => {}
        };
        let _ = |t: SplitType| match t {
            SplitType::Shared => {}
        };
        let _ = |l: ThreadLevel| match l {
            ThreadLevel::Single
            | ThreadLevel::Funneled
            | ThreadLevel::Serialized
            | ThreadLevel::Multiple => {}
        };
        let _ = |c: GroupComparison| match c {
            GroupComparison::Identical | GroupComparison::Similar | GroupComparison::Unequal => {}
        };
        let _ = |s: Source| match s {
            Source::Any | Source::ProcNull | Source::Rank(_) => {}
        };
        let _ = |t: Tag| match t {
            Tag::Any | Tag::Value(_) => {}
        };
    }

    // ── checks that need an initialized MPI ───────────────────────────────

    /// The one test that initializes MPI. Other tests of this binary need a
    /// process in which MPI was never initialized, so this one is ignored by
    /// default and runs alone, as a singleton: `cargo test --lib -- --ignored`.
    #[test]
    #[ignore = "initializes MPI; run alone with `cargo test --lib -- --ignored`"]
    fn checks_that_need_mpi() {
        use crate::{CustomDatatype, MpiDatatype, MpiErrorClass, StructField};

        let mpi = Mpi::init_thread(ThreadLevel::Multiple).expect("MPI init failed");
        let world = mpi.world();
        // The threads below duplicate the world communicator with no order
        // between their calls, which is valid only in a world of one process.
        assert_eq!(world.size(), 1, "this test needs a world of one process");

        // A count above INT_MAX is refused before either array is read.
        let mut handle = crate::ffi::NULL_HANDLE;
        let mut done: u8 = 0;
        let mut failed: i64 = -1;
        // SAFETY: the count guard returns before the two arrays are read or written.
        let ret =
            unsafe { crate::ffi::ferrompi_waitall(i64::MAX, &mut handle, &mut done, &mut failed) };
        assert!(
            matches!(
                Error::from_code(ret),
                Error::Mpi {
                    class: MpiErrorClass::Count,
                    ..
                }
            ),
            "waitall(i64::MAX) returned {ret}"
        );

        // A refused create-from-group call writes nothing: the null group handle
        // is refused before any MPI call, and where the library lacks
        // MPI_Comm_create_from_group the shim refuses every call.
        let mut out = crate::ffi::FerrompiComm {
            handle: -2,
            rank: -2,
            size: -2,
        };
        // SAFETY: the tag is a C string and `out` is a valid out-parameter.
        let ret = unsafe {
            crate::ffi::ferrompi_comm_create_from_group(
                crate::ffi::NULL_HANDLE,
                c"refused".as_ptr(),
                &mut out,
            )
        };
        assert!(
            ret != 0 && (out.handle, out.rank, out.size) == (-2, -2, -2),
            "create_from_group(NULL_HANDLE) returned {ret}, handle {}, rank {}, size {}",
            out.handle,
            out.rank,
            out.size
        );

        // Four threads duplicate the world communicator at once: every live
        // duplicate has its own handle.
        if mpi.thread_level() == ThreadLevel::Multiple {
            let comms = std::sync::Mutex::new(Vec::new());
            std::thread::scope(|s| {
                for _ in 0..4 {
                    s.spawn(|| {
                        let local: Vec<_> = (0..50)
                            .map(|_| world.duplicate().expect("duplicate failed"))
                            .collect();
                        comms.lock().expect("mutex poisoned").extend(local);
                    });
                }
            });
            let comms = comms.into_inner().expect("mutex poisoned");
            let unique: std::collections::HashSet<i64> = comms.iter().map(|c| c.handle).collect();
            assert_eq!((comms.len(), unique.len()), (200, 200));
        }

        fn contiguous<T: MpiDatatype>() {
            CustomDatatype::contiguous::<T>(4).expect("contiguous failed");
        }
        contiguous::<f32>();
        contiguous::<f64>();
        contiguous::<i32>();
        contiguous::<i64>();
        contiguous::<u8>();
        contiguous::<u32>();
        contiguous::<u64>();
        let _vector = CustomDatatype::vector::<f64>(3, 2, 5).expect("vector failed");
        let _empty_blocks = CustomDatatype::vector::<f64>(3, 0, 5).expect("vector failed");
        let s = CustomDatatype::create_struct(&[
            StructField::new::<f64>(1, 0),
            StructField::new::<i32>(1, 8),
        ])
        .expect("create_struct failed");
        let r = s.resized(0, 16).expect("resized failed");
        assert_ne!(r.handle, s.handle);

        // No limit on the datatypes alive at once.
        let many: Vec<_> = (0..65)
            .map(|_| CustomDatatype::contiguous::<f64>(1).expect("contiguous failed"))
            .collect();
        drop(many);

        crate::request::tests::completed_requests_report_completed(&world);
        crate::request::tests::any_calls_mark_a_request_mpi_freed_unreported_as_done(&world);
        crate::request::tests::batch_calls_report_done_per_entry(&world);

        #[cfg(feature = "rma")]
        {
            crate::window::tests::window_handles_and_put_count(&world);
            crate::window::tests::into_buffer_takes_the_window_off_the_count_once(&world);
            crate::window::tests::leak_flag_decides_whether_a_failed_call_keeps_its_count();
            crate::request::tests::epoch_completes_pending_rput(&world);
        }
    }

    // ── Mpi::create_from_group unit tests ─────────────────────────────────

    /// Verify that a `stringtag` containing a null byte is rejected before
    /// the FFI call is ever invoked.  We test the null-byte path directly
    /// by calling the public method on a `Group` stub with the null handle;
    /// the early-return on bad tag means MPI is never touched, so no running
    /// MPI environment is needed. Dropping a `Group` calls into MPI, so the
    /// stub is forgotten.
    #[test]
    fn create_from_group_null_byte_in_tag() {
        let mpi = stub_mpi();
        let g = group::Group {
            handle: crate::ffi::NULL_HANDLE,
        };
        let result = mpi.create_from_group(&g, "bad\0tag");
        assert!(
            matches!(
                result,
                Err(Error::InvalidArgument {
                    arg: "stringtag",
                    reason: "contains a NUL byte"
                })
            ),
            "expected Err(InvalidArgument) for a NUL byte in the tag"
        );
        std::mem::forget(g);
    }

    /// The longest `stringtag` the linked library allows passes the length
    /// check, and one byte more is refused by it. MPI is never initialized
    /// here: a tag that passes goes on to the lifecycle guard, which refuses
    /// the call, so no MPI call is made either way.
    #[test]
    #[cfg_attr(miri, ignore = "calls the C layer")]
    fn create_from_group_checks_the_length_of_the_tag() {
        let mpi = stub_mpi();
        let g = group::Group {
            handle: crate::ffi::NULL_HANDLE,
        };
        // SAFETY: the call takes no argument and makes no MPI call.
        let limit = unsafe { crate::ffi::ferrompi_max_stringtag_len() };
        // Without `MPI_Comm_create_from_group` the library defines no limit,
        // and no length is refused.
        let longest = if limit == i64::MAX {
            4096
        } else {
            assert!(limit >= 63, "MPI-4.1 requires at least 63, got {limit}");
            usize::try_from(limit).expect("the limit is positive") - 1
        };

        let result = mpi.create_from_group(&g, &"t".repeat(longest));
        assert!(
            matches!(
                result,
                Err(Error::InvalidState {
                    reason: "MPI is not initialized"
                })
            ),
            "a tag of {longest} bytes passes the length check"
        );
        if limit != i64::MAX {
            let result = mpi.create_from_group(&g, &"t".repeat(longest + 1));
            assert!(
                matches!(
                    result,
                    Err(Error::InvalidArgument {
                        arg: "stringtag",
                        reason: "longer than MPI_MAX_STRINGTAG_LEN allows"
                    })
                ),
                "a tag of {} bytes is refused",
                longest + 1
            );
        }
        std::mem::forget(g);
    }
}
