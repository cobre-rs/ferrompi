//! Raw FFI bindings to the C wrapper layer.
//!
//! These are low-level unsafe functions. Use the safe wrappers in the parent module.

#![allow(
    non_camel_case_types,
    reason = "int32_t and int64_t keep the C header's type names"
)]

use std::os::raw::{c_char, c_double, c_int, c_void};

// Type aliases matching the C header
pub type int32_t = i32;
pub type int64_t = i64;

/// The FFI's one null handle, `FERROMPI_HANDLE_NULL` in the C header: a request
/// MPI nulled, the receive datatype of a request that is not a receive, the
/// handle of a `FerrompiComm` for `MPI_COMM_NULL`, `MPI_GROUP_NULL`,
/// `MPI_WIN_NULL`, and the `user_op` of a reduction that names no user op.
/// Compare it only with `==` and `!=`.
pub const NULL_HANDLE: i64 = -1;

/// `FERROMPI_OP_USER` in the C header: the op code with which a reduction shim
/// takes its op from its `user_op` argument, the `MPI_Op` of a live user op,
/// and ignores `user_op` for every other code. Keep in sync.
pub const FERROMPI_OP_USER: int32_t = 64;

/// Mirror of the C `ferrompi_status`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FerrompiStatus {
    pub source: int32_t,
    pub tag: int32_t,
    pub count: int64_t,
    pub error: int32_t,
}

const _: () = assert!(std::mem::size_of::<FerrompiStatus>() == 24);
const _: () = assert!(std::mem::offset_of!(FerrompiStatus, source) == 0);
const _: () = assert!(std::mem::offset_of!(FerrompiStatus, tag) == 4);
const _: () = assert!(std::mem::offset_of!(FerrompiStatus, count) == 8);
const _: () = assert!(std::mem::offset_of!(FerrompiStatus, error) == 16);

/// Mirror of the C `ferrompi_comm_info`: a communicator by value, with this
/// process's rank and size in it. `handle` is the `MPI_Comm` widened to an
/// `int64_t`, or `NULL_HANDLE` (with rank and size 0) when MPI gave this
/// process no communicator.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FerrompiComm {
    pub handle: int64_t,
    pub rank: int32_t,
    pub size: int32_t,
}

/// What an out-parameter holds until a shim writes it: the null handle, with a
/// rank and size no communicator has, so a call that returns success without
/// writing gives no communicator rather than handle 0.
impl Default for FerrompiComm {
    fn default() -> Self {
        FerrompiComm {
            handle: NULL_HANDLE,
            rank: -1,
            size: -1,
        }
    }
}

const _: () = assert!(std::mem::size_of::<FerrompiComm>() == 16);
const _: () = assert!(std::mem::offset_of!(FerrompiComm, handle) == 0);
const _: () = assert!(std::mem::offset_of!(FerrompiComm, rank) == 8);
const _: () = assert!(std::mem::offset_of!(FerrompiComm, size) == 12);

// Lock type constants matching the C header defines
#[cfg(feature = "rma")]
pub const FERROMPI_LOCK_EXCLUSIVE: int32_t = 0;
#[cfg(feature = "rma")]
pub const FERROMPI_LOCK_SHARED: int32_t = 1;

// Never routed through the `crate::rt` lifecycle guard: calls legal before
// init or after finalize (init, lifecycle and version queries), calls that
// make no MPI call (error-class mapping, the limit on a string tag's length),
// `wtime`, which only a live `Mpi` reaches, calls made only from a `Drop`
// impl, and `ferrompi_op_create_user`, which `UserOp`'s constructors call
// under an in-flight token they hold from before they claim a slot until they
// have created its op or given the slot back. The error lookup is guarded by
// hand after this block: MPI 3.1 libraries need not allow it before MPI is
// initialized, nor during or after `MPI_Finalize`.
extern "C" {
    pub fn ferrompi_init_thread(required: c_int, provided: *mut c_int) -> c_int;
    pub fn ferrompi_finalize() -> c_int;
    pub fn ferrompi_initialized(flag: *mut c_int) -> c_int;
    pub fn ferrompi_finalized(flag: *mut c_int) -> c_int;
    pub fn ferrompi_comm_free(comm: int64_t) -> c_int;
    pub fn ferrompi_group_free(group_handle: int64_t) -> c_int;
    pub fn ferrompi_request_free(request: int64_t) -> c_int;
    pub fn ferrompi_get_library_version(buf: *mut c_char, len: *mut int32_t) -> c_int;
    pub fn ferrompi_get_version(version: *mut c_char, len: *mut int32_t) -> c_int;
    pub fn ferrompi_wtime() -> c_double;
    pub fn ferrompi_type_free(type_handle: int64_t) -> c_int;
    /// Create the `MPI_Op` whose function is the C trampoline of `slot`.
    /// `commute = 1` → commutative; `commute = 0` → non-commutative.
    /// Writes the op to `*op` on success and leaves it alone otherwise.
    /// Refuses a `slot` outside `0..MAX_OPS` before any MPI call.
    pub fn ferrompi_op_create_user(slot: int32_t, commute: int32_t, op: *mut int64_t) -> c_int;
    /// Free the `MPI_Op`; `NULL_HANDLE` returns success with no MPI call. The
    /// slot's closure is released only after this returns success.
    pub fn ferrompi_op_free(op: int64_t) -> c_int;
    /// Compare `error_class` against the linked MPI library's own
    /// `MPI_ERR_*` constants and return a ferrompi-stable index in
    /// `MpiErrorClass`'s declaration order, or -1 if unrecognized.
    pub fn ferrompi_error_class_index(error_class: c_int) -> int32_t;
    /// The most bytes the string tag of `ferrompi_comm_create_from_group` may
    /// take, its terminating NUL included (the library's
    /// `MPI_MAX_STRINGTAG_LEN`), or `i64::MAX` where the library lacks
    /// `MPI_Comm_create_from_group` and so defines no limit. Makes no MPI call.
    pub fn ferrompi_max_stringtag_len() -> int64_t;
}

// RMA counterpart of the block above: a non-status return with no MPI call
// (mode-value constants), or called from a `Drop` impl or under an in-flight
// token its caller holds (`ferrompi_win_free`, the window constructors, and
// `ferrompi_win_shared_query`, which `Win::allocate_shared` calls inside its
// creating call's span). `Win::into_buffer` and the constructors also take the
// debug `Serialized` overlap check; `Drop for Win` cannot report a refusal, so
// its free is not checked.
#[cfg(feature = "rma")]
extern "C" {
    pub fn ferrompi_win_allocate_shared(
        size: int64_t,
        disp_unit: int32_t,
        comm: int64_t,
        baseptr: *mut *mut c_void,
        win: *mut int64_t,
        unified: *mut int32_t,
        leaked: *mut int32_t,
    ) -> c_int;
    pub fn ferrompi_win_create(
        base: *mut c_void,
        size: int64_t,
        disp_unit: int32_t,
        comm: int64_t,
        win: *mut int64_t,
    ) -> c_int;
    pub fn ferrompi_win_allocate(
        size: int64_t,
        disp_unit: int32_t,
        comm: int64_t,
        baseptr: *mut *mut c_void,
        win: *mut int64_t,
        leaked: *mut int32_t,
    ) -> c_int;
    pub fn ferrompi_win_shared_query(
        win: int64_t,
        rank: int32_t,
        size: *mut int64_t,
        disp_unit: *mut int32_t,
        baseptr: *mut *mut c_void,
    ) -> c_int;
    pub fn ferrompi_win_free(win: int64_t) -> c_int;
    pub fn ferrompi_win_fence_mode_values(out: *mut int32_t);
    pub fn ferrompi_win_pscw_mode_values(out: *mut int32_t);
}

extern "C" {
    #[link_name = "ferrompi_error_info"]
    fn error_info(
        code: c_int,
        error_class: *mut int32_t,
        message: *mut c_char,
        msg_len: *mut int32_t,
    ) -> c_int;
}

/// Looks up the class and text of an MPI error code, under an in-flight token
/// so that it cannot overlap `MPI_Finalize`. Takes the completion entry: it is
/// admitted while finalizing, and refused before MPI is initialized (except on
/// the init thread), once finalized, or on a thread the thread level does not
/// allow, with the refusal code as the result. Unlike the other wrappers it
/// skips the debug overlap check: MPI-4.1 §11.6 and Table 11.1 make
/// `MPI_Error_class` and `MPI_Error_string` always thread-safe, so
/// `Error::from_code` needs no serialization from its callers, and a refusal
/// would only lose the message.
///
/// # Safety
///
/// The pointers must be valid for the writes of `ferrompi_error_info` in
/// `csrc/ferrompi.c`: `message` for `MPI_MAX_ERROR_STRING` bytes, the other two
/// for one `int32_t`.
pub unsafe fn ferrompi_error_info(
    code: c_int,
    error_class: *mut int32_t,
    message: *mut c_char,
    msg_len: *mut int32_t,
) -> c_int {
    let _call = match crate::rt::enter_completion() {
        Ok(token) => token,
        Err(refused) => return refused,
    };
    // SAFETY: the caller upholds the C function's contract, and the token keeps
    // `MPI_Finalize` from starting until this call returns.
    unsafe { error_info(code, error_class, message, msg_len) }
}

/// The same C call as [`ferrompi_win_fence`], for the fence that closes an
/// epoch. `MPI_Win_fence` both closes and opens, so the ordinary wrapper refuses
/// it while finalizing; this one takes the completion entry, which admits it,
/// because an epoch left open would leave its origin buffers in MPI's hands.
/// Like the other wrappers it makes the debug overlap check.
///
/// # Safety
///
/// `win` must be a live window handle, and `assert_val` a mode value of the
/// linked MPI implementation, as for `ferrompi_win_fence`.
#[cfg(feature = "rma")]
pub(crate) unsafe fn ferrompi_win_fence_close(assert_val: int32_t, win: int64_t) -> c_int {
    let _call = match crate::rt::enter_completion() {
        Ok(token) => token,
        Err(code) => return code,
    };
    #[cfg(debug_assertions)]
    let _flag = match crate::rt::begin_call() {
        Ok(flag) => flag,
        Err(code) => return code,
    };
    // SAFETY: the caller upholds the C function's contract, and the token keeps
    // `MPI_Finalize` from starting until this call returns.
    unsafe { raw::ferrompi_win_fence(assert_val, win) }
}

/// Wraps every other extern declaration in [`crate::rt::enter`]'s lifecycle
/// check, forwarding to the same-named function in [`raw`] on success and
/// holding the returned in-flight token until the call returns. The raw
/// declarations live in `raw` so call sites (`ffi::ferrompi_x`) keep
/// resolving to the guarded wrapper without any change.
///
/// The externs after the trailing marker complete, test or cancel a request that
/// is already pending, receive a message that is already matched, or close an
/// epoch that is already open. Their wrappers take the completion entry
/// instead, which admits them while finalizing; both lists share one `raw`
/// module and one wrapper body.
macro_rules! guarded_extern {
    (@wrappers $enter:path; $(
        $(#[$meta:meta])*
        pub fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> c_int;
    )*) => {
        $(
            $(#[$meta])*
            // Every MPI call goes through a wrapper; forcing it inline keeps the
            // guard's measured cost under a nanosecond per call.
            #[inline(always)]
            #[allow(clippy::too_many_arguments, reason = "the signature mirrors the C function")]
            pub unsafe fn $name($($arg: $ty),*) -> c_int {
                let _call = match $enter() {
                    Ok(token) => token,
                    Err(code) => return code,
                };
                #[cfg(debug_assertions)]
                let _flag = match crate::rt::begin_call() {
                    Ok(flag) => flag,
                    Err(code) => return code,
                };
                // SAFETY: the wrapper forwards the caller's arguments unchanged;
                // the caller upholds the C function's contract.
                unsafe { raw::$name($($arg),*) }
            }
        )*
    };
    ($(
        $(#[$meta:meta])*
        pub fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> c_int;
    )*
    @completion
    $(
        $(#[$cmeta:meta])*
        pub fn $cname:ident($($carg:ident: $cty:ty),* $(,)?) -> c_int;
    )*) => {
        pub(crate) mod raw {
            use super::*;
            extern "C" {
                $(
                    $(#[$meta])*
                    pub fn $name($($arg: $ty),*) -> c_int;
                )*
                $(
                    $(#[$cmeta])*
                    pub fn $cname($($carg: $cty),*) -> c_int;
                )*
            }
        }

        guarded_extern! {
            @wrappers crate::rt::enter;
            $(
                $(#[$meta])*
                pub fn $name($($arg: $ty),*) -> c_int;
            )*
        }
        guarded_extern! {
            @wrappers crate::rt::enter_completion;
            $(
                $(#[$cmeta])*
                pub fn $cname($($carg: $cty),*) -> c_int;
            )*
        }
    };
}

guarded_extern! {
    // ============================================================
    // Communicator Operations
    // ============================================================
    /// Writes `MPI_COMM_WORLD` with this process's rank and size in it. Runs while
    /// MPI is initializing, on the init thread, before the guard admits any other.
    pub fn ferrompi_comm_world(out: *mut FerrompiComm) -> c_int;

    pub fn ferrompi_comm_dup(comm: int64_t, newcomm: *mut FerrompiComm) -> c_int;

    pub fn ferrompi_comm_split(
        comm: int64_t,
        color: int32_t,
        key: int32_t,
        newcomm: *mut FerrompiComm,
    ) -> c_int;

    pub fn ferrompi_comm_split_type(
        comm: int64_t,
        split_type: int32_t,
        key: int32_t,
        newcomm: *mut FerrompiComm,
    ) -> c_int;

    pub fn ferrompi_comm_create(
        comm: int64_t,
        group: int64_t,
        newcomm: *mut FerrompiComm,
    ) -> c_int;

    pub fn ferrompi_comm_create_group(
        comm: int64_t,
        group: int64_t,
        tag: int32_t,
        newcomm: *mut FerrompiComm,
    ) -> c_int;

    pub fn ferrompi_comm_create_from_group(
        group: int64_t,
        stringtag: *const c_char,
        newcomm: *mut FerrompiComm,
    ) -> c_int;

    // ============================================================
    // Group Operations
    // ============================================================
    pub fn ferrompi_comm_group(comm: int64_t, group: *mut int64_t) -> c_int;

    pub fn ferrompi_group_incl(
        group_handle: int64_t,
        n: int32_t,
        ranks: *const int32_t,
        newgroup: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_group_excl(
        group_handle: int64_t,
        n: int32_t,
        ranks: *const int32_t,
        newgroup: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_group_size(group_handle: int64_t, size: *mut int32_t) -> c_int;

    pub fn ferrompi_group_rank(group_handle: int64_t, rank: *mut int32_t) -> c_int;

    pub fn ferrompi_group_union(
        group1_handle: int64_t,
        group2_handle: int64_t,
        newgroup: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_group_intersection(
        group1_handle: int64_t,
        group2_handle: int64_t,
        newgroup: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_group_difference(
        group1_handle: int64_t,
        group2_handle: int64_t,
        newgroup: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_group_range_incl(
        group_handle: int64_t,
        n: int32_t,
        ranges_flat: *const int32_t,
        newgroup: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_group_range_excl(
        group_handle: int64_t,
        n: int32_t,
        ranges_flat: *const int32_t,
        newgroup: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_group_compare(
        group1_handle: int64_t,
        group2_handle: int64_t,
        result: *mut int32_t,
    ) -> c_int;

    pub fn ferrompi_group_translate_ranks(
        group1_handle: int64_t,
        n: int32_t,
        ranks1: *const int32_t,
        group2_handle: int64_t,
        ranks2: *mut int32_t,
    ) -> c_int;

    // ============================================================
    // Synchronization
    // ============================================================
    pub fn ferrompi_barrier(comm: int64_t) -> c_int;

    // ============================================================
    // Generic Point-to-Point Communication
    // ============================================================
    pub fn ferrompi_send(
        buf: *const c_void,
        count: int64_t,
        datatype_tag: int32_t,
        dest: int32_t,
        tag: int32_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_recv(
        buf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        source: int32_t,
        tag: int32_t,
        comm: int64_t,
        status: *mut FerrompiStatus,
    ) -> c_int;

    pub fn ferrompi_isend(
        buf: *const c_void,
        count: int64_t,
        datatype_tag: int32_t,
        dest: int32_t,
        tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_irecv(
        buf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        source: int32_t,
        tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
        recv_type: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_sendrecv(
        sendbuf: *const c_void,
        sendcount: int64_t,
        send_datatype_tag: int32_t,
        dest: int32_t,
        sendtag: int32_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        recv_datatype_tag: int32_t,
        source: int32_t,
        recvtag: int32_t,
        comm: int64_t,
        status: *mut FerrompiStatus,
    ) -> c_int;

    // ============================================================
    // Message Probing
    // ============================================================
    pub fn ferrompi_probe(
        source: int32_t,
        tag: int32_t,
        comm: int64_t,
        status: *mut FerrompiStatus,
        datatype_tag: int32_t,
    ) -> c_int;

    pub fn ferrompi_iprobe(
        source: int32_t,
        tag: int32_t,
        comm: int64_t,
        flag: *mut int32_t,
        status: *mut FerrompiStatus,
        datatype_tag: int32_t,
    ) -> c_int;

    pub fn ferrompi_mprobe(
        source: int32_t,
        tag: int32_t,
        comm: int64_t,
        message: *mut int64_t,
        bytes: *mut int64_t,
        status: *mut FerrompiStatus,
        datatype_tag: int32_t,
    ) -> c_int;

    pub fn ferrompi_improbe(
        source: int32_t,
        tag: int32_t,
        comm: int64_t,
        flag: *mut int32_t,
        message: *mut int64_t,
        bytes: *mut int64_t,
        status: *mut FerrompiStatus,
        datatype_tag: int32_t,
    ) -> c_int;

    // ============================================================
    // Generic Collective Operations - Blocking
    // ============================================================
    pub fn ferrompi_bcast(
        buf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_reduce(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        root: int32_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_allreduce(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_scan(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_exscan(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_gather(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_allgather(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_scatter(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_alltoall(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_reduce_scatter_block(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        comm: int64_t,
    ) -> c_int;

    // ============================================================
    // Generic V-Collectives (variable-count)
    // ============================================================
    pub fn ferrompi_gatherv(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcounts: *const int32_t,
        displs: *const int32_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_scatterv(
        sendbuf: *const c_void,
        sendcounts: *const int32_t,
        displs: *const int32_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_allgatherv(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcounts: *const int32_t,
        displs: *const int32_t,
        datatype_tag: int32_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_alltoallv(
        sendbuf: *const c_void,
        sendcounts: *const int32_t,
        sdispls: *const int32_t,
        recvbuf: *mut c_void,
        recvcounts: *const int32_t,
        rdispls: *const int32_t,
        datatype_tag: int32_t,
        comm: int64_t,
    ) -> c_int;

    // ============================================================
    // Generic Collective Operations - Nonblocking
    // ============================================================
    pub fn ferrompi_ibcast(
        buf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_iallreduce(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_ireduce(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        root: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_igather(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_iallgather(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_iscatter(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_ibarrier(comm: int64_t, request: *mut int64_t) -> c_int;

    pub fn ferrompi_iscan(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_iexscan(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_ialltoall(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_igatherv(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcounts: *const int32_t,
        displs: *const int32_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_iscatterv(
        sendbuf: *const c_void,
        sendcounts: *const int32_t,
        displs: *const int32_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_iallgatherv(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcounts: *const int32_t,
        displs: *const int32_t,
        datatype_tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_ialltoallv(
        sendbuf: *const c_void,
        sendcounts: *const int32_t,
        sdispls: *const int32_t,
        recvbuf: *mut c_void,
        recvcounts: *const int32_t,
        rdispls: *const int32_t,
        datatype_tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_ireduce_scatter_block(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    // ============================================================
    // Persistent Point-to-Point (MPI 1.1+)
    // ============================================================
    pub fn ferrompi_send_init(
        buf: *const c_void,
        count: int64_t,
        datatype_tag: int32_t,
        dest: int32_t,
        tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_recv_init(
        buf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        source: int32_t,
        tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
        recv_type: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_rsend_init(
        buf: *const c_void,
        count: int64_t,
        datatype_tag: int32_t,
        dest: int32_t,
        tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_ssend_init(
        buf: *const c_void,
        count: int64_t,
        datatype_tag: int32_t,
        dest: int32_t,
        tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_buffer_attach(buffer: *mut c_void, size: int64_t) -> c_int;

    pub fn ferrompi_buffer_detach(buffer: *mut *mut c_void, size: *mut int64_t) -> c_int;

    pub fn ferrompi_bsend_init(
        buf: *const c_void,
        count: int64_t,
        datatype_tag: int32_t,
        dest: int32_t,
        tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    // ============================================================
    // Generic Persistent Collectives (MPI 4.0, or Open MPI 5)
    // ============================================================
    pub fn ferrompi_barrier_init(comm: int64_t, request: *mut int64_t) -> c_int;

    pub fn ferrompi_bcast_init(
        buf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_allreduce_init(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_gather_init(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_reduce_init(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        root: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_scatter_init(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_allgather_init(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_scan_init(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_exscan_init(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_alltoall_init(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_gatherv_init(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcounts: *const int32_t,
        displs: *const int32_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_scatterv_init(
        sendbuf: *const c_void,
        sendcounts: *const int32_t,
        displs: *const int32_t,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        root: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_allgatherv_init(
        sendbuf: *const c_void,
        sendcount: int64_t,
        recvbuf: *mut c_void,
        recvcounts: *const int32_t,
        displs: *const int32_t,
        datatype_tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_alltoallv_init(
        sendbuf: *const c_void,
        sendcounts: *const int32_t,
        sdispls: *const int32_t,
        recvbuf: *mut c_void,
        recvcounts: *const int32_t,
        rdispls: *const int32_t,
        datatype_tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_reduce_scatter_block_init(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        recvcount: int64_t,
        datatype_tag: int32_t,
        op: int32_t,
        user_op: int64_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    // ============================================================
    // Persistent Request Management
    // ============================================================
    pub fn ferrompi_start(request: int64_t) -> c_int;

    pub fn ferrompi_startall(count: int64_t, requests: *mut int64_t, started: *mut u8) -> c_int;

    // ============================================================
    // Utility Functions
    // ============================================================
    pub fn ferrompi_get_processor_name(name: *mut c_char, len: *mut int32_t) -> c_int;

    pub fn ferrompi_abort(comm: int64_t, errorcode: int32_t) -> c_int;

    // ============================================================
    // Custom Datatype Operations
    // ============================================================
    pub fn ferrompi_type_contiguous(
        count: int32_t,
        basetype_tag: int32_t,
        newtype_handle: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_type_vector(
        count: int32_t,
        blocklength: int32_t,
        stride: int32_t,
        basetype_tag: int32_t,
        newtype_handle: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_type_create_struct(
        count: int32_t,
        blocklengths: *const int32_t,
        displacements: *const int64_t,
        basetype_tags: *const int32_t,
        newtype_handle: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_type_create_resized(
        old_handle: int64_t,
        lb: int64_t,
        extent: int64_t,
        newtype_handle: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_type_get_extents(
        type_handle: int64_t,
        extent: *mut int64_t,
        true_lb: *mut int64_t,
        true_extent: *mut int64_t,
    ) -> c_int;

    // ============================================================
    // Custom-Datatype Point-to-Point
    // ============================================================
    pub fn ferrompi_send_custom(
        buf: *const c_void,
        count: int64_t,
        datatype_handle: int64_t,
        dest: int32_t,
        tag: int32_t,
        comm: int64_t,
    ) -> c_int;

    pub fn ferrompi_recv_custom(
        buf: *mut c_void,
        count: int64_t,
        datatype_handle: int64_t,
        source: int32_t,
        tag: int32_t,
        comm: int64_t,
        status: *mut FerrompiStatus,
    ) -> c_int;

    pub fn ferrompi_isend_custom(
        buf: *const c_void,
        count: int64_t,
        datatype_handle: int64_t,
        dest: int32_t,
        tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_irecv_custom(
        buf: *mut c_void,
        count: int64_t,
        datatype_handle: int64_t,
        source: int32_t,
        tag: int32_t,
        comm: int64_t,
        request: *mut int64_t,
    ) -> c_int;

    // ============================================================
    // RMA / Window Synchronization
    // ============================================================
    #[cfg(feature = "rma")]
    pub fn ferrompi_win_fence(assert_val: int32_t, win: int64_t) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_win_lock(
        lock_type: int32_t,
        rank: int32_t,
        assert_val: int32_t,
        win: int64_t,
    ) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_win_lock_all(assert_val: int32_t, win: int64_t) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_win_flush(rank: int32_t, win: int64_t) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_win_flush_all(win: int64_t) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_win_flush_local(rank: int32_t, win: int64_t) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_win_flush_local_all(win: int64_t) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_win_sync(win: int64_t) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_win_post(group: int64_t, assert_val: int32_t, win: int64_t) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_win_start(group: int64_t, assert_val: int32_t, win: int64_t) -> c_int;

    /// Write a duplicate of the group of the communicator that created `win` to
    /// `*group`. The caller owns it and frees it with `ferrompi_group_free`.
    #[cfg(feature = "rma")]
    pub fn ferrompi_win_get_group(win: int64_t, group: *mut int64_t) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_put(
        origin: *const c_void,
        count: int64_t,
        dt_tag: int32_t,
        target_rank: int32_t,
        target_disp: int64_t,
        win_handle: int64_t,
    ) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_rput(
        origin: *const c_void,
        count: int64_t,
        dt_tag: int32_t,
        target_rank: int32_t,
        target_disp: int64_t,
        win_handle: int64_t,
        request_handle: *mut int64_t,
    ) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_get(
        origin: *mut c_void,
        count: int64_t,
        dt_tag: int32_t,
        target_rank: int32_t,
        target_disp: int64_t,
        win_handle: int64_t,
    ) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_rget(
        origin: *mut c_void,
        count: int64_t,
        dt_tag: int32_t,
        target_rank: int32_t,
        target_disp: int64_t,
        win_handle: int64_t,
        request_handle: *mut int64_t,
    ) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_accumulate(
        origin: *const c_void,
        count: int64_t,
        dt_tag: int32_t,
        target_rank: int32_t,
        target_disp: int64_t,
        op_tag: int32_t,
        win_handle: int64_t,
    ) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_raccumulate(
        origin: *const c_void,
        count: int64_t,
        dt_tag: int32_t,
        target_rank: int32_t,
        target_disp: int64_t,
        op_tag: int32_t,
        win_handle: int64_t,
        request_handle: *mut int64_t,
    ) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_get_accumulate(
        origin: *const c_void,
        result: *mut c_void,
        count: int64_t,
        dt_tag: int32_t,
        target_rank: int32_t,
        target_disp: int64_t,
        op_tag: int32_t,
        win_handle: int64_t,
    ) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_fetch_and_op(
        origin: *const c_void,
        result: *mut c_void,
        dt_tag: int32_t,
        target_rank: int32_t,
        target_disp: int64_t,
        op_tag: int32_t,
        win_handle: int64_t,
    ) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_compare_and_swap(
        origin: *const c_void,
        compare: *const c_void,
        result: *mut c_void,
        dt_tag: int32_t,
        target_rank: int32_t,
        target_disp: int64_t,
        win_handle: int64_t,
    ) -> c_int;

    // ============================================================
    // Request Completion and Cancellation
    // Complete, test or cancel a request that is already pending, or receive
    // a message that is already matched: admitted while finalizing, unlike
    // every call above.
    // ============================================================
    @completion
    pub fn ferrompi_wait(
        request: *mut int64_t,
        recv_type: int64_t,
        status: *mut FerrompiStatus,
    ) -> c_int;

    pub fn ferrompi_test(
        request: *mut int64_t,
        recv_type: int64_t,
        flag: *mut int32_t,
        status: *mut FerrompiStatus,
    ) -> c_int;

    pub fn ferrompi_waitall(
        count: int64_t,
        requests: *mut int64_t,
        done: *mut u8,
        failed_index: *mut int64_t,
    ) -> c_int;

    pub fn ferrompi_request_get_status(request: int64_t, flag: *mut int32_t) -> c_int;

    pub fn ferrompi_waitany(
        count: int64_t,
        requests: *mut int64_t,
        recv_types: *const int64_t,
        index: *mut int32_t,
        done: *mut u8,
        status: *mut FerrompiStatus,
    ) -> c_int;

    pub fn ferrompi_waitsome(
        count: int64_t,
        requests: *mut int64_t,
        recv_types: *const int64_t,
        outcount: *mut int64_t,
        indices: *mut int32_t,
        done: *mut u8,
        statuses: *mut FerrompiStatus,
    ) -> c_int;

    pub fn ferrompi_testany(
        count: int64_t,
        requests: *mut int64_t,
        recv_types: *const int64_t,
        index: *mut int32_t,
        flag: *mut int32_t,
        done: *mut u8,
        status: *mut FerrompiStatus,
    ) -> c_int;

    pub fn ferrompi_testsome(
        count: int64_t,
        requests: *mut int64_t,
        recv_types: *const int64_t,
        outcount: *mut int64_t,
        indices: *mut int32_t,
        done: *mut u8,
        statuses: *mut FerrompiStatus,
    ) -> c_int;

    pub fn ferrompi_cancel(request: int64_t) -> c_int;

    pub fn ferrompi_mrecv(
        buf: *mut c_void,
        count: int64_t,
        datatype_tag: int32_t,
        message: int64_t,
        status: *mut FerrompiStatus,
    ) -> c_int;

    // ============================================================
    // RMA / Epoch Closing
    // Close an access, exposure or passive-target epoch that is already open:
    // admitted while finalizing, unlike the calls that open one.
    // ============================================================
    #[cfg(feature = "rma")]
    pub fn ferrompi_win_complete(win: int64_t) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_win_wait(win: int64_t) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_win_test(win: int64_t, flag: *mut int32_t) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_win_unlock(rank: int32_t, win: int64_t) -> c_int;

    #[cfg(feature = "rma")]
    pub fn ferrompi_win_unlock_all(win: int64_t) -> c_int;
}
