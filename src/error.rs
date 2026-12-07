//! Error types for ferrompi.
//!
//! This module provides structured MPI error handling with error class
//! categorization and human-readable messages obtained from the MPI runtime.

use crate::ffi;

/// Result type for MPI operations.
pub type Result<T> = std::result::Result<T, Error>;

// Internal resource-exhaustion sentinels returned by the C layer when a
// fixed-size handle table is full. Negative so they never collide with MPI
// return codes (which are non-negative); intercepted in [`Error::from_code`]
// and mapped to [`Error::ResourceExhausted`]. These MUST match the
// `FERROMPI_ERR_*_FULL` defines in `csrc/ferrompi.h`.
const FERROMPI_ERR_REQUESTS_FULL: i32 = -7001;
const FERROMPI_ERR_COMMS_FULL: i32 = -7002;
const FERROMPI_ERR_DATATYPES_FULL: i32 = -7003;
const FERROMPI_ERR_OPS_FULL: i32 = -7004;
const FERROMPI_ERR_WINDOWS_FULL: i32 = -7005;
const FERROMPI_ERR_GROUPS_FULL: i32 = -7006;
// -7007 is retired: it was the info table's sentinel, removed in 0.7.0. Do
// not reuse it.

// Returned by the persistent-collective and comm_create_from_group stubs
// compiled without FERROMPI_HAVE_MPI4_COLLECTIVES (the library lacks the
// MPI 4.0 operation). Intercepted in [`Error::from_code`]/
// [`Error::from_code_with_op`] and mapped to [`Error::NotSupported`]. This
// MUST match `FERROMPI_ERR_NOT_SUPPORTED` in `csrc/ferrompi.h`.
const FERROMPI_ERR_NOT_SUPPORTED: i32 = -7008;

// Returned by the `ferrompi_comm_create` and `ferrompi_comm_create_group`
// shims, before their MPI call, for a group with a member that is not in the
// communicator. Intercepted in [`Error::from_code`] and mapped to
// [`Error::InvalidArgument`]. This MUST match
// `FERROMPI_ERR_GROUP_NOT_IN_COMM` in `csrc/ferrompi.h`.
const FERROMPI_ERR_GROUP_NOT_IN_COMM: i32 = -7009;

// Rust-only lifecycle-guard sentinels. Produced only by the Rust lifecycle
// guard (never returned by the C layer), and outside the -7001..-7099 range
// the C sentinels above use. A handle reaches a caller only after
// `rt::activate`, and the state never goes back from `Active`, so a call on
// one never returns the third: the call sites that tell a refused call from
// one MPI ran test for the first two only.
pub(crate) const FERROMPI_ERR_FINALIZED: i32 = -7101;
pub(crate) const FERROMPI_ERR_THREAD_LEVEL: i32 = -7102;
pub(crate) const FERROMPI_ERR_NOT_INITIALIZED: i32 = -7103;

/// Identifies which internal ferrompi handle table was exhausted in an
/// [`Error::ResourceExhausted`].
///
/// Each variant corresponds to a fixed-size table in the C layer (e.g.
/// `MAX_COMMS`, `MAX_DATATYPES`, `MAX_OPS`, `MAX_REQUESTS`). The `Display`
/// form is the lowercase resource noun used in the error message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum ResourceKind {
    /// Nonblocking / persistent request table (`MAX_REQUESTS`).
    #[error("request")]
    Request,
    /// Communicator table (`MAX_COMMS`).
    #[error("communicator")]
    Communicator,
    /// Custom datatype table (`MAX_DATATYPES`).
    #[error("datatype")]
    Datatype,
    /// Custom reduction-operation table (`MAX_OPS`).
    #[error("operation")]
    Operation,
    /// RMA window table.
    #[error("window")]
    Window,
    /// Group table.
    #[error("group")]
    Group,
}

impl ResourceKind {
    /// Map a C-layer resource-exhaustion sentinel to its `ResourceKind`, or
    /// `None` if `code` is not one of the `FERROMPI_ERR_*_FULL` sentinels.
    fn from_sentinel(code: i32) -> Option<Self> {
        match code {
            FERROMPI_ERR_REQUESTS_FULL => Some(ResourceKind::Request),
            FERROMPI_ERR_COMMS_FULL => Some(ResourceKind::Communicator),
            FERROMPI_ERR_DATATYPES_FULL => Some(ResourceKind::Datatype),
            FERROMPI_ERR_OPS_FULL => Some(ResourceKind::Operation),
            FERROMPI_ERR_WINDOWS_FULL => Some(ResourceKind::Window),
            FERROMPI_ERR_GROUPS_FULL => Some(ResourceKind::Group),
            _ => None,
        }
    }
}

/// MPI error class, categorizing the type of MPI error.
///
/// The named variants correspond to the MPI error classes, compared against
/// the linked MPI library's own `MPI_ERR_*` constants.
/// [`Self::Raw`] carries a class value this enum does not name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum MpiErrorClass {
    /// `MPI_SUCCESS` — no error
    #[error("SUCCESS")]
    Success,
    /// `MPI_ERR_BUFFER` — invalid buffer pointer
    #[error("ERR_BUFFER")]
    Buffer,
    /// `MPI_ERR_COUNT` — invalid count argument
    #[error("ERR_COUNT")]
    Count,
    /// `MPI_ERR_TYPE` — invalid datatype argument
    #[error("ERR_TYPE")]
    Type,
    /// `MPI_ERR_TAG` — invalid tag argument
    #[error("ERR_TAG")]
    Tag,
    /// `MPI_ERR_COMM` — invalid communicator
    #[error("ERR_COMM")]
    Comm,
    /// `MPI_ERR_RANK` — invalid rank
    #[error("ERR_RANK")]
    Rank,
    /// `MPI_ERR_REQUEST` — invalid request handle
    #[error("ERR_REQUEST")]
    Request,
    /// `MPI_ERR_ROOT` — invalid root
    #[error("ERR_ROOT")]
    Root,
    /// `MPI_ERR_GROUP` — invalid group
    #[error("ERR_GROUP")]
    Group,
    /// `MPI_ERR_OP` — invalid operation
    #[error("ERR_OP")]
    Op,
    /// `MPI_ERR_TOPOLOGY` — invalid topology
    #[error("ERR_TOPOLOGY")]
    Topology,
    /// `MPI_ERR_DIMS` — invalid dimension argument
    #[error("ERR_DIMS")]
    Dims,
    /// `MPI_ERR_ARG` — invalid argument
    #[error("ERR_ARG")]
    Arg,
    /// `MPI_ERR_UNKNOWN` — unknown error
    #[error("ERR_UNKNOWN")]
    Unknown,
    /// `MPI_ERR_TRUNCATE` — message truncated
    #[error("ERR_TRUNCATE")]
    Truncate,
    /// `MPI_ERR_OTHER` — other error
    #[error("ERR_OTHER")]
    Other,
    /// `MPI_ERR_INTERN` — internal MPI error
    #[error("ERR_INTERN")]
    Intern,
    /// `MPI_ERR_IN_STATUS` — error code is in status
    #[error("ERR_IN_STATUS")]
    InStatus,
    /// `MPI_ERR_PENDING` — pending request
    #[error("ERR_PENDING")]
    Pending,
    /// `MPI_ERR_WIN` — invalid window
    #[error("ERR_WIN")]
    Win,
    /// `MPI_ERR_INFO` — invalid info object
    #[error("ERR_INFO")]
    Info,
    /// `MPI_ERR_FILE` — invalid file handle
    #[error("ERR_FILE")]
    File,
    /// Unrecognized error class from the MPI implementation
    #[error("ERR_CLASS({0})")]
    Raw(i32),
}

impl MpiErrorClass {
    /// Map a class value of the linked MPI library (as returned by
    /// `MPI_Error_class`) to the enum variant.
    ///
    /// Only `MPI_SUCCESS = 0` is fixed by the MPI standard; every other class
    /// value is implementation-defined and differs between MPI libraries
    /// (e.g. MPICH numbers `MPI_ERR_ROOT` 7, Open MPI numbers it 8). This
    /// delegates to the C layer, which compares `class` against the linked
    /// library's own `MPI_ERR_*` constants, so the mapping is correct on
    /// MPICH-derived libraries, Open MPI and the MPI 5 standard ABI.
    pub(crate) fn from_raw(class: i32) -> Self {
        // SAFETY: ferrompi_error_class_index only compares its argument
        // against compile-time MPI_ERR_* constants; there is no pointer,
        // buffer, or initialization precondition to uphold.
        let index = unsafe { ffi::ferrompi_error_class_index(class) };
        match index {
            0 => MpiErrorClass::Success,
            1 => MpiErrorClass::Buffer,
            2 => MpiErrorClass::Count,
            3 => MpiErrorClass::Type,
            4 => MpiErrorClass::Tag,
            5 => MpiErrorClass::Comm,
            6 => MpiErrorClass::Rank,
            7 => MpiErrorClass::Request,
            8 => MpiErrorClass::Root,
            9 => MpiErrorClass::Group,
            10 => MpiErrorClass::Op,
            11 => MpiErrorClass::Topology,
            12 => MpiErrorClass::Dims,
            13 => MpiErrorClass::Arg,
            14 => MpiErrorClass::Unknown,
            15 => MpiErrorClass::Truncate,
            16 => MpiErrorClass::Other,
            17 => MpiErrorClass::Intern,
            18 => MpiErrorClass::InStatus,
            19 => MpiErrorClass::Pending,
            20 => MpiErrorClass::Win,
            21 => MpiErrorClass::Info,
            22 => MpiErrorClass::File,
            _ => MpiErrorClass::Raw(class),
        }
    }
}

fn fmt_mpi(
    class: &MpiErrorClass,
    code: &i32,
    message: &str,
    operation: &Option<&'static str>,
) -> String {
    match operation {
        Some(op) => format!("MPI error in {op}: {message} (class={class}, code={code})"),
        None => format!("MPI error: {message} (class={class}, code={code})"),
    }
}

/// Error types for MPI operations.
///
/// This enum is non-exhaustive: downstream `match`es need a wildcard arm.
///
/// # Which failures return `Err`
///
/// `ferrompi` installs `MPI_ERRORS_RETURN` on `MPI_COMM_WORLD`, on
/// `MPI_COMM_SELF` (which receives errors the MPI standard does not
/// attribute to any communicator or window), and on every communicator and
/// window it creates (windows on a best-effort basis — see below), so
/// failures on those objects return `Err` instead of aborting through MPI's
/// default handler.
///
/// These paths end the process instead of returning `Err`:
/// - an error inside `MPI_Init_thread` itself, before any error handler is
///   installed: MPI's default handler is `MPI_ERRORS_ARE_FATAL`, so
///   [`Mpi::init`](crate::Mpi::init)/[`Mpi::init_thread`](crate::Mpi::init_thread)
///   return `Err(Error::Mpi)` only when MPI's initial error handler returns
///   instead of aborting;
/// - a failure to install `MPI_ERRORS_RETURN` on `MPI_COMM_WORLD` or
///   `MPI_COMM_SELF` right after `MPI_Init_thread` succeeds calls
///   `MPI_Abort`, since MPI cannot be initialized a second time; if
///   `MPI_Abort` itself returns on a non-conforming implementation, the
///   process ends by `SIGABRT` from a fallback abort instead;
/// - a window whose own `MPI_Win_set_errhandler` call failed (a stderr
///   warning is printed; a known Open MPI 4.x quirk) keeps MPI's default
///   handler, so a later RMA error on that window aborts instead of
///   returning `Err`;
/// - a panic inside a [`UserOp`](crate::UserOp) reduction closure aborts
///   the process;
/// - a fence or PSCW epoch still open while its closure unwinds aborts the
///   process, since closing it is collective or synchronizing;
/// - dropping a handle on the wrong thread aborts the process; see the
///   [`Mpi`](crate::Mpi) lifecycle section;
/// - under a fault-tolerant MPI, a receive from any source that a process
///   failure leaves pending (`MPI_ERR_PROC_FAILED_PENDING`) makes the
///   completion call that reports it print a message and abort the
///   process, since no `ferrompi` call can complete it; so does the
///   nonblocking receive call itself when the request table was full,
///   since it then waits for the receive before returning;
/// - in a debug build at
///   [`ThreadLevel::Serialized`](crate::ThreadLevel::Serialized), a
///   [`Request::wait`](crate::Request::wait), the final wait of a nonblocking
///   [`scope`](crate::scope) or of a passive-target epoch, or an RMA epoch's
///   closing call, that overlaps another thread's MPI call aborts the process,
///   since it can neither run nor hand the request or epoch back;
/// - the final wait of a nonblocking [`scope`](crate::scope) or of a
///   passive-target epoch that completes none of its pending requests aborts
///   the process, since the borrowed buffers cannot be released;
/// - [`Communicator::abort`](crate::Communicator::abort) aborts the process
///   by design.
///
/// `Drop` implementations that call MPI never return an error from that
/// call; apart from a stderr line when freeing a [`UserOp`](crate::UserOp)
/// fails, an error during drop is not reported.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// MPI has already been initialized.
    #[error("MPI has already been initialized")]
    AlreadyInitialized,

    /// MPI has been finalized, or the [`Mpi`](crate::Mpi) handle dropped.
    ///
    /// Returned by any MPI-calling method invoked after the [`Mpi`](crate::Mpi)
    /// handle was dropped, whether or not its drop called `MPI_Finalize`, and
    /// by `Mpi::init`/`Mpi::init_thread` once an `Mpi` handle has been dropped
    /// or MPI has been finalized. The refused call makes no MPI call. A method
    /// that makes several MPI calls can be refused after an earlier one ran: a
    /// window constructor after its length exchange, which leaves no window on
    /// this rank while the other ranks can block creating theirs, and a
    /// communicator constructor after its creating call, which loses the new
    /// communicator (it is never freed, and keeps its handle-table slot). After
    /// a skipped `MPI_Finalize`, `wait` and `test` on a request still pending
    /// complete it, and `cancel` reaches it, instead.
    #[error("MPI has been finalized or the Mpi handle dropped")]
    Finalized,

    /// MPI call not permitted on this thread at the provided thread level.
    ///
    /// Returned by any MPI-calling method invoked from a thread other than
    /// the one that called `Mpi::init_thread` while the provided level is
    /// below [`ThreadLevel::Serialized`](crate::ThreadLevel::Serialized),
    /// and, in debug builds only, by a call that overlaps another thread's
    /// call at [`ThreadLevel::Serialized`](crate::ThreadLevel::Serialized).
    /// The refused call makes no MPI call. A method that makes several MPI
    /// calls can be refused after an earlier one ran: a window constructor
    /// after its length exchange, which leaves no window on this rank while the
    /// other ranks can block creating theirs, and a communicator constructor
    /// after its creating call, which loses the new communicator (it is never
    /// freed, and keeps its handle-table slot).
    #[error("MPI call not permitted on this thread at the provided thread level")]
    ThreadLevelViolation,

    /// An argument outside what the call accepts, detected before any MPI call
    /// other than the local calls the check itself makes. The constructors of
    /// a window are the exception: they first exchange each rank's length and
    /// displacement unit with one allgather, and report such an argument after
    /// it.
    #[error("invalid argument `{arg}`: {reason}")]
    #[non_exhaustive]
    InvalidArgument {
        /// The name of the offending argument.
        arg: &'static str,
        /// Why the call rejects the argument.
        reason: &'static str,
    },

    /// A buffer whose length does not match what the call needs, detected
    /// before any MPI call.
    #[error("buffer `{arg}` has {actual} elements, {required} required")]
    #[non_exhaustive]
    BufferSize {
        /// The name of the offending buffer argument.
        arg: &'static str,
        /// The exact length the call needs, or the minimum when the method
        /// documents that a longer buffer is accepted.
        required: usize,
        /// The length the caller passed.
        actual: usize,
    },

    /// The object, or MPI itself, is not in a state that allows the call.
    ///
    /// Also returned, with the reason `MPI is not initialized`, by a
    /// constructor that takes no handle and would call MPI, when it is invoked
    /// before `Mpi::init`/`Mpi::init_thread` has returned; the
    /// [`Mpi`](crate::Mpi) lifecycle section lists them. No MPI call is made.
    #[error("invalid state: {reason}")]
    #[non_exhaustive]
    InvalidState {
        /// Why the current state rejects the call.
        reason: &'static str,
    },

    /// MPI error with class, code, descriptive message, and optional operation name.
    #[error("{}", fmt_mpi(.class, .code, .message, .operation))]
    #[non_exhaustive]
    Mpi {
        /// The error class (category of error).
        class: MpiErrorClass,
        /// The raw MPI error code.
        code: i32,
        /// Human-readable error message from `MPI_Error_string`.
        message: String,
        /// The ferrompi operation that produced the error, if known.
        operation: Option<&'static str>,
    },

    /// Operation not supported. Three sources:
    /// - an MPI 4.0 operation (a persistent collective or
    ///   [`Mpi::create_from_group`](crate::Mpi::create_from_group)) when
    ///   ferrompi was built against an MPI older than 4.0 other than Open
    ///   MPI 5, which implements both;
    /// - [`Request::cancel`](crate::Request::cancel) on a nonblocking-collective
    ///   or RMA request;
    /// - `remote` on a window (feature `rma`) that is not from
    ///   `Win::allocate_shared`, or whose memory model MPI does not report as
    ///   `MPI_WIN_UNIFIED`.
    ///
    /// The string names the operation or what it needs.
    #[error("Operation not supported: {0}")]
    NotSupported(String),

    /// An internal ferrompi handle table is full (too many concurrently live
    /// requests / communicators / datatypes / etc.).
    ///
    /// Distinct from a genuine MPI fault ([`Error::Mpi`] with class
    /// `ERR_OTHER`) so a long-running caller can recognize an internal cap,
    /// release handles, back off, or retry rather than treating it as fatal.
    ///
    /// A communicator or window constructor that returns this error ran its
    /// collective MPI call first: MPI created the object on every rank whose
    /// call succeeded, and this rank leaks its copy (never freed; a window
    /// counts as alive, so [`Mpi`](crate::Mpi) skips `MPI_Finalize`). Peers
    /// whose call succeeded hold theirs, so collective calls on it cannot
    /// complete; retrying is a new collective call on every rank.
    #[error("ferrompi {resource} table is full")]
    #[non_exhaustive]
    ResourceExhausted {
        /// Which internal handle table overflowed.
        resource: ResourceKind,
    },

    /// Internal ferrompi error.
    #[error("Internal error: {0}")]
    Internal(String),
}

impl Error {
    /// Create a structured error from an MPI error code.
    ///
    /// Calls `ferrompi_error_info` to obtain the error class and human-readable
    /// message from the MPI runtime. That lookup is refused before MPI is
    /// initialized, once `MPI_Finalize` is running or has returned, and on a
    /// thread the thread level does not allow to call MPI; the error then has
    /// class [`MpiErrorClass::Raw`] and the message `MPI error code {code}`.
    ///
    /// # Returns
    ///
    /// If called with `MPI_SUCCESS` (code 0), returns
    /// `Error::Internal("from_code called with success code 0")`.
    /// Callers should use [`Error::check_with_op`] for the standard "Ok on
    /// success, Err on failure" idiom.
    ///
    /// Marked `#[cold]` + `#[inline(never)]`: this is only reached on the error
    /// path of [`Error::check_with_op`], and its body (a 512-byte
    /// stack buffer, an FFI call to `ferrompi_error_info`, and a `format!`
    /// fallback) must stay out of line so the inlined success-path check folds
    /// to a single return-code branch in the caller.
    #[cold]
    #[inline(never)]
    pub(crate) fn from_code(code: i32) -> Self {
        if code == 0 {
            return Error::Internal("from_code called with success code 0".into());
        }

        // Resource-exhaustion sentinels from the C layer are negative; MPI
        // codes are non-negative. Map them before touching the MPI runtime —
        // MPI_Error_class on a synthetic negative code is undefined behavior.
        if let Some(resource) = ResourceKind::from_sentinel(code) {
            return Error::ResourceExhausted { resource };
        }
        if code == FERROMPI_ERR_FINALIZED {
            return Error::Finalized;
        }
        if code == FERROMPI_ERR_THREAD_LEVEL {
            return Error::ThreadLevelViolation;
        }
        if code == FERROMPI_ERR_NOT_INITIALIZED {
            return Error::InvalidState {
                reason: "MPI is not initialized",
            };
        }
        if code == FERROMPI_ERR_NOT_SUPPORTED {
            return Error::NotSupported("MPI 4.0 operation".into());
        }
        if code == FERROMPI_ERR_GROUP_NOT_IN_COMM {
            return Error::InvalidArgument {
                arg: "group",
                reason: "member outside the communicator",
            };
        }

        let mut class: i32 = 0;
        let mut msg_buf = [0u8; 512];
        let mut msg_len: i32 = 0;

        // SAFETY: class and msg_len are local out-parameters; msg_buf is a
        // local 512-byte buffer; MPI writes at most MPI_MAX_ERROR_STRING bytes,
        // which the C layer asserts at build time is at most 512, reporting
        // the written length through msg_len.
        let ret = unsafe {
            ffi::ferrompi_error_info(
                code,
                &mut class,
                msg_buf.as_mut_ptr().cast::<std::ffi::c_char>(),
                &mut msg_len,
            )
        };

        if ret == 0 {
            let len = (msg_len.max(0) as usize).min(msg_buf.len());
            let len = msg_buf[..len].iter().position(|&b| b == 0).unwrap_or(len);
            let message = std::str::from_utf8(&msg_buf[..len])
                .unwrap_or("unknown error")
                .to_string();
            Error::Mpi {
                class: MpiErrorClass::from_raw(class),
                code,
                message,
                operation: None,
            }
        } else {
            // ferrompi_error_info failed or was refused — provide a fallback
            Error::Mpi {
                class: MpiErrorClass::Raw(code),
                code,
                message: format!("MPI error code {code}"),
                operation: None,
            }
        }
    }

    /// Create a structured error from an MPI error code with an operation name.
    ///
    /// Behaves identically to [`Error::from_code`] but populates `operation:
    /// Some(operation)` on the resulting [`Error::Mpi`] variant, so callers can
    /// record which ferrompi wrapper produced the error.
    ///
    /// # Contract
    ///
    /// Callers must not pass `code = 0`. The canonical success-vs-error
    /// idiom is [`Error::check_with_op`], which short-circuits to `Ok(())`
    /// when `code == 0`. Passing 0 here returns `Error::Internal("from_code
    /// called with success code 0")` as a defensive fallback — this signals
    /// a misuse of the API, not an MPI error condition.
    ///
    /// # Returns
    ///
    /// - `Error::Mpi { .. }` for an MPI error code, with the `operation`
    ///   field populated; a ferrompi sentinel maps to the same variant as
    ///   in [`Error::from_code`] (`NotSupported` carries `operation`).
    /// - `Error::Internal` if called with `code = 0` (delegated from
    ///   [`Error::from_code`]; treat this as a programming error in the
    ///   caller, not a runtime MPI failure).
    ///
    /// Marked `#[cold]` + `#[inline(never)]` for the same reason as
    /// [`Error::from_code`]: it is only invoked on the error path, so keeping
    /// it out of line lets [`Error::check_with_op`] inline to a bare branch.
    #[cold]
    #[inline(never)]
    pub(crate) fn from_code_with_op(code: i32, operation: &'static str) -> Self {
        if code == FERROMPI_ERR_NOT_SUPPORTED {
            return Error::NotSupported(operation.into());
        }
        match Error::from_code(code) {
            Error::Mpi {
                class,
                code,
                message,
                ..
            } => Error::Mpi {
                class,
                code,
                message,
                operation: Some(operation),
            },
            // Every other variant (a sentinel's variant, or Internal for
            // code 0) is preserved verbatim.
            other => other,
        }
    }

    /// Check an MPI return code with an operation name, returning `Ok(())` for
    /// success.
    ///
    /// Returns `Err(Error::from_code_with_op(code, operation))` for a
    /// non-zero code: `Error::Mpi` for an MPI error code, or the variant
    /// [`Error::from_code_with_op`] maps a ferrompi sentinel to.
    ///
    /// `#[inline]` so the success-path check folds into each call site; the
    /// cold error construction stays out of line in the `#[cold]`
    /// [`Error::from_code_with_op`].
    #[inline]
    pub(crate) fn check_with_op(code: i32, operation: &'static str) -> Result<()> {
        if code == 0 {
            Ok(())
        } else {
            Err(Error::from_code_with_op(code, operation))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Error, MpiErrorClass, ResourceKind, FERROMPI_ERR_FINALIZED, FERROMPI_ERR_GROUP_NOT_IN_COMM,
        FERROMPI_ERR_NOT_INITIALIZED, FERROMPI_ERR_NOT_SUPPORTED, FERROMPI_ERR_THREAD_LEVEL,
    };

    #[test]
    fn check_success_returns_ok() {
        assert!(Error::check_with_op(0, "barrier").is_ok());
    }

    #[test]
    #[cfg_attr(miri, ignore = "calls the C layer")]
    fn error_class_success_is_zero() {
        assert_eq!(MpiErrorClass::from_raw(0), MpiErrorClass::Success);
    }

    #[test]
    #[cfg_attr(miri, ignore = "calls the C layer")]
    fn error_class_unknown_raw_value() {
        assert_eq!(MpiErrorClass::from_raw(999), MpiErrorClass::Raw(999));
        assert_eq!(MpiErrorClass::from_raw(-1), MpiErrorClass::Raw(-1));
    }

    #[test]
    fn error_display_formats_correctly() {
        let err = Error::AlreadyInitialized;
        assert_eq!(format!("{err}"), "MPI has already been initialized");

        let err = Error::NotSupported("persistent collectives".to_string());
        assert_eq!(
            format!("{err}"),
            "Operation not supported: persistent collectives"
        );

        let err = Error::Internal("test failure".to_string());
        assert_eq!(format!("{err}"), "Internal error: test failure");

        let err = Error::Mpi {
            class: MpiErrorClass::Rank,
            code: 6,
            message: "invalid rank".to_string(),
            operation: None,
        };
        assert_eq!(
            format!("{err}"),
            "MPI error: invalid rank (class=ERR_RANK, code=6)"
        );
    }

    #[test]
    fn error_class_display_all_variants() {
        // Covers the Display output of every MpiErrorClass variant.
        let cases = [
            (MpiErrorClass::Success, "SUCCESS"),
            (MpiErrorClass::Buffer, "ERR_BUFFER"),
            (MpiErrorClass::Count, "ERR_COUNT"),
            (MpiErrorClass::Type, "ERR_TYPE"),
            (MpiErrorClass::Tag, "ERR_TAG"),
            (MpiErrorClass::Comm, "ERR_COMM"),
            (MpiErrorClass::Rank, "ERR_RANK"),
            (MpiErrorClass::Request, "ERR_REQUEST"),
            (MpiErrorClass::Root, "ERR_ROOT"),
            (MpiErrorClass::Group, "ERR_GROUP"),
            (MpiErrorClass::Op, "ERR_OP"),
            (MpiErrorClass::Topology, "ERR_TOPOLOGY"),
            (MpiErrorClass::Dims, "ERR_DIMS"),
            (MpiErrorClass::Arg, "ERR_ARG"),
            (MpiErrorClass::Unknown, "ERR_UNKNOWN"),
            (MpiErrorClass::Truncate, "ERR_TRUNCATE"),
            (MpiErrorClass::Other, "ERR_OTHER"),
            (MpiErrorClass::Intern, "ERR_INTERN"),
            (MpiErrorClass::InStatus, "ERR_IN_STATUS"),
            (MpiErrorClass::Pending, "ERR_PENDING"),
            (MpiErrorClass::Win, "ERR_WIN"),
            (MpiErrorClass::Info, "ERR_INFO"),
            (MpiErrorClass::File, "ERR_FILE"),
            (MpiErrorClass::Raw(100), "ERR_CLASS(100)"),
        ];
        for (class, expected) in &cases {
            assert_eq!(
                format!("{class}"),
                *expected,
                "Display mismatch for {class:?}"
            );
        }
    }

    #[test]
    fn error_mpi_display_with_operation_some() {
        let err = Error::Mpi {
            class: MpiErrorClass::Rank,
            code: 6,
            message: "invalid rank".to_string(),
            operation: Some("allreduce"),
        };
        assert_eq!(
            format!("{err}"),
            "MPI error in allreduce: invalid rank (class=ERR_RANK, code=6)"
        );
    }

    #[test]
    fn from_code_with_zero_returns_internal_error() {
        let err = Error::from_code(0);
        match err {
            Error::Internal(msg) => {
                assert_eq!(msg, "from_code called with success code 0");
            }
            other => panic!("expected Error::Internal, got {other:?}"),
        }
    }

    #[test]
    fn from_code_maps_resource_exhaustion_sentinels() {
        // Sentinels are intercepted before any MPI FFI call, so this is safe
        // to run without an initialized MPI runtime.
        let cases = [
            (-7001, ResourceKind::Request),
            (-7002, ResourceKind::Communicator),
            (-7003, ResourceKind::Datatype),
            (-7004, ResourceKind::Operation),
            (-7005, ResourceKind::Window),
            (-7006, ResourceKind::Group),
        ];
        for (code, expected) in cases {
            match Error::from_code(code) {
                Error::ResourceExhausted { resource } => assert_eq!(resource, expected),
                other => panic!("expected ResourceExhausted for code {code}, got {other:?}"),
            }
        }
    }

    #[test]
    fn from_code_maps_guard_sentinels() {
        // Guard sentinels are intercepted before any MPI FFI call, so this is
        // safe to run without an initialized MPI runtime.
        match Error::from_code(FERROMPI_ERR_FINALIZED) {
            Error::Finalized => {}
            other => panic!("expected Error::Finalized, got {other:?}"),
        }
        match Error::from_code_with_op(FERROMPI_ERR_THREAD_LEVEL, "barrier") {
            Error::ThreadLevelViolation => {}
            other => panic!("expected Error::ThreadLevelViolation, got {other:?}"),
        }
        match Error::from_code_with_op(FERROMPI_ERR_NOT_INITIALIZED, "op_create") {
            Error::InvalidState {
                reason: "MPI is not initialized",
            } => {}
            other => panic!("expected Error::InvalidState, got {other:?}"),
        }
    }

    #[test]
    fn from_code_maps_group_not_in_comm_sentinel() {
        // The sentinel is intercepted before any MPI FFI call, so this is
        // safe to run without an initialized MPI runtime.
        for err in [
            Error::from_code(FERROMPI_ERR_GROUP_NOT_IN_COMM),
            Error::from_code_with_op(FERROMPI_ERR_GROUP_NOT_IN_COMM, "comm_create_group"),
        ] {
            match err {
                Error::InvalidArgument {
                    arg: "group",
                    reason: "member outside the communicator",
                } => {}
                other => panic!("expected Error::InvalidArgument, got {other:?}"),
            }
        }
    }

    #[test]
    fn from_code_maps_not_supported_sentinel() {
        // The sentinel is intercepted before any MPI FFI call, so this is
        // safe to run without an initialized MPI runtime.
        match Error::from_code(FERROMPI_ERR_NOT_SUPPORTED) {
            Error::NotSupported(_) => {}
            other => panic!("expected Error::NotSupported, got {other:?}"),
        }
        match Error::from_code_with_op(FERROMPI_ERR_NOT_SUPPORTED, "broadcast_init") {
            Error::NotSupported(op) => assert_eq!(op, "broadcast_init"),
            other => panic!("expected Error::NotSupported, got {other:?}"),
        }
    }

    #[test]
    fn from_code_with_op_preserves_resource_exhaustion() {
        // The operation name is dropped (ResourceExhausted carries no operation
        // field) but the resource must survive the with_op delegation.
        match Error::from_code_with_op(-7002, "comm_split") {
            Error::ResourceExhausted { resource } => {
                assert_eq!(resource, ResourceKind::Communicator);
            }
            other => panic!("expected ResourceExhausted, got {other:?}"),
        }
    }

    #[test]
    fn resource_exhausted_display() {
        let err = Error::ResourceExhausted {
            resource: ResourceKind::Request,
        };
        assert_eq!(format!("{err}"), "ferrompi request table is full");
        let err = Error::ResourceExhausted {
            resource: ResourceKind::Window,
        };
        assert_eq!(format!("{err}"), "ferrompi window table is full");
    }

    #[test]
    fn invalid_argument_display() {
        let err = Error::InvalidArgument {
            arg: "root",
            reason: "negative rank",
        };
        assert_eq!(format!("{err}"), "invalid argument `root`: negative rank");
    }

    #[test]
    fn buffer_size_display() {
        let err = Error::BufferSize {
            arg: "recv",
            required: 4,
            actual: 3,
        };
        assert_eq!(format!("{err}"), "buffer `recv` has 3 elements, 4 required");
    }

    #[test]
    fn invalid_state_display() {
        let err = Error::InvalidState {
            reason: "request is already active",
        };
        assert_eq!(format!("{err}"), "invalid state: request is already active");
    }
}
