/**
 * ferrompi.h - the C interface between ferrompi's Rust code and MPI. Rust
 * calls only these functions. Messages, datatypes, requests, communicators,
 * groups, windows and user operations cross the FFI by value, as an int64_t
 * holding the MPI object itself (FERROMPI_BY_VALUE). Every status-returning
 * function returns an MPI error code (MPI_SUCCESS = 0) or one of the negative
 * ferrompi sentinels below. MPI 4.0 operations are compiled only where the
 * library provides them. Fixed-width types are used at the FFI boundary.
 */

#ifndef ferrompi_H
#define ferrompi_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================
 * Datatype Tags
 * ============================================================ */

/* Must match the Rust DatatypeTag enum discriminants. */
#define FERROMPI_F32  0
#define FERROMPI_F64  1
#define FERROMPI_I32  2
#define FERROMPI_I64  3
#define FERROMPI_U8   4
#define FERROMPI_U32  5
#define FERROMPI_U64  6

/* Paired value+index types for MPI_MAXLOC / MPI_MINLOC.
 * These must match the Rust DatatypeTag enum discriminants 7-12. */
#define FERROMPI_FLOAT_INT        7
#define FERROMPI_DOUBLE_INT       8
#define FERROMPI_LONG_INT         9
#define FERROMPI_2INT            10
#define FERROMPI_SHORT_INT       11
#define FERROMPI_LONG_DOUBLE_INT 12

/* Opaque 1-byte unit for type-erased bitwise reductions (MPI_BYTE).
 * Must match Rust DatatypeTag::Byte = 13. */
#define FERROMPI_BYTE            13

/* ============================================================
 * Communicator Split Type Constants
 * ============================================================ */

/* Must match the Rust SplitType enum discriminants. */
#define FERROMPI_COMM_TYPE_SHARED 0

/* ============================================================
 * Return Sentinels
 * ============================================================ */

/* Retired resource-exhaustion sentinels. The C layer once returned one of these
 * negative codes, which never collide with MPI return codes (which are
 * non-negative), when a fixed-size table was full. No table is left, so no code
 * of this block is returned or mapped; none is to be reused. */
/* -7001 is retired: it was the request table's full code, removed in 0.8.0.
 * Do not reuse it. */
/* -7002 is retired: it was the communicator table's full code, removed in 0.8.0.
 * Do not reuse it. */
/* -7003 is retired: it was the datatype table's full code, removed in 0.8.0.
 * Do not reuse it. */
/* -7004 is retired: it was the operation table's full code, removed in 0.8.0.
 * Do not reuse it. */
/* -7005 is retired: it was the window table's full code, removed in 0.8.0.
 * Do not reuse it. */
/* -7006 is retired: it was the group table's full code, removed in 0.8.0.
 * Do not reuse it. */
/* -7007 is retired: it was the info table's sentinel, removed in 0.7.0.
 * Do not reuse it. */

/* Returned by the persistent-collective and comm_create_from_group stubs
 * compiled without FERROMPI_HAVE_MPI4_COLLECTIVES (the library lacks the
 * MPI 4.0 operation). src/error.rs maps it to Error::NotSupported. This
 * MUST stay in sync with the mirrored const in src/error.rs. */
#define FERROMPI_ERR_NOT_SUPPORTED   (-7008)

/* Returned by ferrompi_comm_create and ferrompi_comm_create_group, before the
 * MPI call, for a group with a member that is not in the communicator.
 * src/error.rs maps it to Error::InvalidArgument. This MUST stay in sync with
 * the mirrored const in src/error.rs. */
#define FERROMPI_ERR_GROUP_NOT_IN_COMM (-7009)

/* Private codes for the wildcard receive sources and tags. The C layer
 * translates them to the linked MPI's MPI_ANY_SOURCE, MPI_PROC_NULL and
 * MPI_ANY_TAG, whose values differ per implementation. These MUST stay in
 * sync with the mirrored consts in src/status.rs. */
#define FERROMPI_ANY_SOURCE (-1)
#define FERROMPI_PROC_NULL  (-2)
#define FERROMPI_ANY_TAG    (-1)

/* The one null handle of the FFI, for every handle that crosses by value (a
 * request, a receive datatype, a communicator, a group, a window, a user op). A
 * completion shim writes it back into a request MPI nulled, and takes it for
 * MPI_REQUEST_NULL and, as a receive datatype, for MPI_DATATYPE_NULL. A
 * communicator shim takes it for MPI_COMM_NULL, and a constructor writes it as
 * the handle of the ferrompi_comm_info it fills when MPI gives this process no
 * communicator. A group shim takes it for MPI_GROUP_NULL, which no group
 * constructor writes. A window shim takes it for MPI_WIN_NULL, which no window
 * constructor writes. An op shim takes it for MPI_OP_NULL, which
 * ferrompi_op_create_user never writes. A posting shim never returns it.
 * Compare it only with == and !=. */
#define FERROMPI_HANDLE_NULL (-1)

/* The op code of a reduction shim for a user op: the shim then reduces with the
 * MPI_Op in its user_op argument, and ignores user_op for every other code. The
 * codes below it, 0-13, are the predefined ops get_op switches on. MUST stay
 * in sync with the mirrored const in src/ffi.rs. */
#define FERROMPI_OP_USER 64

/* ============================================================
 * Initialization and Finalization
 * ============================================================ */

int ferrompi_init_thread(int required, int* provided);

int ferrompi_finalize(void);

int ferrompi_initialized(int* flag);

int ferrompi_finalized(int* flag);

/* ============================================================
 * Communicator Operations
 * ============================================================ */

/* A communicator by value, with this process's rank and size in it, as the
 * calls below write it. handle is the MPI_Comm in an int64_t, or
 * FERROMPI_HANDLE_NULL for MPI_COMM_NULL, with rank and size 0. The layout
 * MUST stay in sync with FerrompiComm in src/ffi.rs. */
typedef struct {
    int64_t handle;
    int32_t rank;
    int32_t size;
} ferrompi_comm_info;

/* _Static_assert is not C++; the shim's C build still checks the layout. */
#ifndef __cplusplus
_Static_assert(sizeof(ferrompi_comm_info) == 16, "ferrompi_comm_info size");
_Static_assert(offsetof(ferrompi_comm_info, handle) == 0, "handle offset");
_Static_assert(offsetof(ferrompi_comm_info, rank) == 8, "rank offset");
_Static_assert(offsetof(ferrompi_comm_info, size) == 12, "size offset");
#endif

/* ferrompi_comm_world and the constructors below (dup, split, split_type,
 * create, create_group, create_from_group) write their ferrompi_comm_info
 * only on success, with MPI_ERRORS_RETURN installed on the communicator. If
 * MPI created a communicator and installing the handler, or reading its rank
 * or size, then fails, the error is returned, *out is left alone and the
 * communicator is not freed: MPI_Comm_free is collective, and freeing it on
 * this rank alone can hang or mismatch collectives. */

/* MPI_COMM_WORLD. Called once, after ferrompi_init_thread returns and before
 * the Rust lifecycle guard admits any other thread. */
int ferrompi_comm_world(ferrompi_comm_info* out);

int ferrompi_comm_dup(int64_t comm, ferrompi_comm_info* newcomm);

/* Frees the communicator it is given. Rust never passes MPI_COMM_WORLD or
 * MPI_COMM_NULL. */
int ferrompi_comm_free(int64_t comm);

/** Split a communicator (MPI_Comm_split). color=-1 opts out (MPI_UNDEFINED); newcomm->handle is then FERROMPI_HANDLE_NULL. */
int ferrompi_comm_split(int64_t comm, int32_t color, int32_t key, ferrompi_comm_info* newcomm);

/** Split a communicator by type (MPI_Comm_split_type). newcomm->handle is FERROMPI_HANDLE_NULL if the split yields MPI_COMM_NULL. */
int ferrompi_comm_split_type(int64_t comm, int32_t split_type, int32_t key, ferrompi_comm_info* newcomm);

/**
 * Create a sub-communicator from a parent communicator and a group (MPI_Comm_create).
 * Collective over comm_handle: every rank in comm_handle must call, even ranks
 * not in group_handle. Ranks not in group_handle receive
 * out->handle = FERROMPI_HANDLE_NULL.
 * Returns FERROMPI_ERR_GROUP_NOT_IN_COMM, before the MPI call, when group_handle
 * has a member that is not in comm_handle.
 */
int ferrompi_comm_create(int64_t comm_handle,
                         int64_t group_handle,
                         ferrompi_comm_info* out);

/**
 * Create a sub-communicator from a parent communicator and a group
 * (MPI_Comm_create_group). Collective over group_handle only: its members
 * call with the same group and tag. For a rank not in group_handle the call
 * is local and out->handle is FERROMPI_HANDLE_NULL. A tag below 0
 * or above MPI_TAG_UB returns MPI_ERR_TAG on every rank, one not in
 * group_handle included.
 * Returns FERROMPI_ERR_GROUP_NOT_IN_COMM, before the MPI call, when group_handle
 * has a member that is not in comm_handle.
 */
int ferrompi_comm_create_group(int64_t comm_handle,
                               int64_t group_handle,
                               int32_t tag,
                               ferrompi_comm_info* out);

/**
 * Create a communicator from a group without a parent communicator
 * (MPI_Comm_create_from_group, MPI 4.0, or Open MPI 5). Collective only over the processes
 * sharing the same group and stringtag, not over an existing communicator.
 * For the empty group, and for a caller that is not in group_handle, the call
 * is local: it makes no MPI call and out->handle is
 * FERROMPI_HANDLE_NULL.
 * Returns FERROMPI_ERR_NOT_SUPPORTED when built against a library without
 * MPI_Comm_create_from_group.
 */
int ferrompi_comm_create_from_group(int64_t group_handle,
                                    const char* stringtag,
                                    ferrompi_comm_info* out);

/**
 * The most bytes the stringtag of ferrompi_comm_create_from_group may take,
 * its terminating NUL included: the library's MPI_MAX_STRINGTAG_LEN
 * (MPI-4.1 7.4.2). INT64_MAX when built against a library without
 * MPI_Comm_create_from_group, which defines no such limit. Makes no MPI call.
 * The caller checks the length against it; the shim above does not.
 */
int64_t ferrompi_max_stringtag_len(void);

/* ============================================================
 * Synchronization
 * ============================================================ */

int ferrompi_barrier(int64_t comm);

/* ============================================================
 * Generic Point-to-Point Communication
 * ============================================================ */

/* A receive, probe or completion status. source and tag are what MPI
 * reported, except that MPI_PROC_NULL, MPI_ANY_SOURCE and MPI_ANY_TAG are
 * replaced by FERROMPI_PROC_NULL, FERROMPI_ANY_SOURCE and FERROMPI_ANY_TAG;
 * count is in elements of the call's datatype, -1 when the
 * message is not a whole number of them; error is an MPI error class
 * (MPI_Error_class of MPI_Status.MPI_ERROR), never an error code:
 * MPI_SUCCESS unless ferrompi_waitsome/ferrompi_testsome report this
 * request's own error. A send, collective or RMA request, a cancelled
 * receive and an already-completed request have no source, tag or count of
 * their own: they report source FERROMPI_ANY_SOURCE, tag FERROMPI_ANY_TAG and
 * count 0. */
typedef struct {
    int32_t source;
    int32_t tag;
    int64_t count;
    int32_t error;
} ferrompi_status;

int ferrompi_send(
    const void* buf,
    int64_t count,
    int32_t datatype_tag,
    int32_t dest,
    int32_t tag,
    int64_t comm
);

int ferrompi_recv(
    void* buf,
    int64_t count,
    int32_t datatype_tag,
    int32_t source,
    int32_t tag,
    int64_t comm,
    ferrompi_status* status
);

int ferrompi_isend(
    const void* buf,
    int64_t count,
    int32_t datatype_tag,
    int32_t dest,
    int32_t tag,
    int64_t comm,
    int64_t* request
);

/* *request and *recv_type are written only on success: the MPI_Request by value
 * and the datatype the receive was posted with, which the completion calls
 * take back. */
int ferrompi_irecv(
    void* buf,
    int64_t count,
    int32_t datatype_tag,
    int32_t source,
    int32_t tag,
    int64_t comm,
    int64_t* request,
    int64_t* recv_type
);

int ferrompi_sendrecv(
    const void* sendbuf,
    int64_t sendcount,
    int32_t send_datatype_tag,
    int32_t dest,
    int32_t sendtag,
    void* recvbuf,
    int64_t recvcount,
    int32_t recv_datatype_tag,
    int32_t source,
    int32_t recvtag,
    int64_t comm,
    ferrompi_status* status
);

/* ============================================================
 * Message Probing
 * ============================================================ */

int ferrompi_probe(
    int32_t source,
    int32_t tag,
    int64_t comm,
    ferrompi_status* status,
    int32_t datatype_tag
);

int ferrompi_iprobe(
    int32_t source,
    int32_t tag,
    int64_t comm,
    int32_t* flag,
    ferrompi_status* status,
    int32_t datatype_tag
);

/* ============================================================
 * Matched Probe and Receive
 * ============================================================ */

/**
 * Matched probe (MPI_Mprobe). On success *message holds the MPI_Message by
 * value, *bytes its length in bytes (-1 if MPI cannot report it) and *status
 * its status counted in datatype_tag elements. The message stays matched until
 * ferrompi_mrecv receives it. A source of FERROMPI_PROC_NULL is answered
 * without calling MPI, with MPI_MESSAGE_NO_PROC, 0 bytes and the empty status
 * (MPI-4.1 3.10); a tag out of range returns MPI_ERR_TAG, as for any probe.
 */
int ferrompi_mprobe(
    int32_t source,
    int32_t tag,
    int64_t comm,
    int64_t* message,
    int64_t* bytes,
    ferrompi_status* status,
    int32_t datatype_tag
);

/**
 * Nonblocking matched probe (MPI_Improbe). *flag is 0 when nothing matched;
 * message, bytes and status are then left untouched. A source of
 * FERROMPI_PROC_NULL is answered as ferrompi_mprobe does, with *flag set to 1.
 */
int ferrompi_improbe(
    int32_t source,
    int32_t tag,
    int64_t comm,
    int32_t* flag,
    int64_t* message,
    int64_t* bytes,
    ferrompi_status* status,
    int32_t datatype_tag
);

/**
 * Matched receive (MPI_Mrecv) of a message from ferrompi_mprobe or
 * ferrompi_improbe. status may be NULL. A call that reached MPI consumed the
 * message whatever it returned, so a message is never passed twice.
 */
int ferrompi_mrecv(
    void* buf,
    int64_t count,
    int32_t datatype_tag,
    int64_t message,
    ferrompi_status* status
);

/* ============================================================
 * Generic Collective Operations - Blocking
 * ============================================================ */

int ferrompi_bcast(void* buf, int64_t count, int32_t datatype_tag, int32_t root, int64_t comm);

/**
 * Every reduction below (reduce, allreduce, scan, exscan, reduce_scatter_block,
 * their nonblocking forms and their persistent forms) takes op, a predefined
 * code or FERROMPI_OP_USER, then user_op, the MPI_Op of a live user op, which
 * it reads only when op is FERROMPI_OP_USER.
 */

/**
 * In-place collectives (generic): reduce, allreduce, gather, allgather,
 * alltoall, ireduce, iallreduce, igather, iallgather, ialltoall, reduce_init,
 * allreduce_init, gather_init, allgather_init and alltoall_init substitute
 * MPI_IN_PLACE for sendbuf when sendbuf == NULL; scatter, iscatter and
 * scatter_init substitute MPI_IN_PLACE for recvbuf when recvbuf == NULL.
 * Rust slices never produce a NULL pointer, so NULL is an unambiguous in-place
 * marker here.
 */

/** Reduce (generic). NULL sendbuf maps to MPI_IN_PLACE (valid only at root). */
int ferrompi_reduce(const void* sendbuf, void* recvbuf, int64_t count, int32_t datatype_tag, int32_t op, int64_t user_op, int32_t root, int64_t comm);

/** All-reduce (generic). NULL sendbuf maps to MPI_IN_PLACE. */
int ferrompi_allreduce(const void* sendbuf, void* recvbuf, int64_t count, int32_t datatype_tag, int32_t op, int64_t user_op, int64_t comm);

int ferrompi_scan(const void* sendbuf, void* recvbuf, int64_t count, int32_t datatype_tag, int32_t op, int64_t user_op, int64_t comm);

int ferrompi_exscan(const void* sendbuf, void* recvbuf, int64_t count, int32_t datatype_tag, int32_t op, int64_t user_op, int64_t comm);

/** Gather (generic). NULL sendbuf maps to MPI_IN_PLACE (valid only at root). */
int ferrompi_gather(const void* sendbuf, int64_t sendcount, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int32_t root, int64_t comm);

/** All-gather (generic). NULL sendbuf maps to MPI_IN_PLACE. */
int ferrompi_allgather(const void* sendbuf, int64_t sendcount, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int64_t comm);

/** Scatter (generic). NULL recvbuf maps to MPI_IN_PLACE (valid only at root). */
int ferrompi_scatter(const void* sendbuf, int64_t sendcount, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int32_t root, int64_t comm);

/** All-to-all (generic, MPI_Alltoall). NULL sendbuf maps to MPI_IN_PLACE. */
int ferrompi_alltoall(const void* sendbuf, int64_t sendcount, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int64_t comm);

int ferrompi_reduce_scatter_block(const void* sendbuf, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int32_t op, int64_t user_op, int64_t comm);

/* ============================================================
 * Generic V-Collectives (variable-count)
 * ============================================================ */

int ferrompi_gatherv(
    const void* sendbuf, int64_t sendcount,
    void* recvbuf, const int32_t* recvcounts, const int32_t* displs,
    int32_t datatype_tag, int32_t root, int64_t comm
);

int ferrompi_scatterv(
    const void* sendbuf, const int32_t* sendcounts, const int32_t* displs,
    void* recvbuf, int64_t recvcount,
    int32_t datatype_tag, int32_t root, int64_t comm
);

int ferrompi_allgatherv(
    const void* sendbuf, int64_t sendcount,
    void* recvbuf, const int32_t* recvcounts, const int32_t* displs,
    int32_t datatype_tag, int64_t comm
);

int ferrompi_alltoallv(
    const void* sendbuf, const int32_t* sendcounts, const int32_t* sdispls,
    void* recvbuf, const int32_t* recvcounts, const int32_t* rdispls,
    int32_t datatype_tag, int64_t comm
);

/* ============================================================
 * Generic Collective Operations - Nonblocking
 * ============================================================ */

int ferrompi_ibcast(void* buf, int64_t count, int32_t datatype_tag, int32_t root, int64_t comm, int64_t* request);

/** Nonblocking all-reduce (generic). NULL sendbuf maps to MPI_IN_PLACE. */
int ferrompi_iallreduce(const void* sendbuf, void* recvbuf, int64_t count, int32_t datatype_tag, int32_t op, int64_t user_op, int64_t comm, int64_t* request);

/** Nonblocking reduce (generic). NULL sendbuf maps to MPI_IN_PLACE (valid only at root). */
int ferrompi_ireduce(const void* sendbuf, void* recvbuf, int64_t count, int32_t datatype_tag, int32_t op, int64_t user_op, int32_t root, int64_t comm, int64_t* request);

/** Nonblocking gather (generic). NULL sendbuf maps to MPI_IN_PLACE (valid only at root). */
int ferrompi_igather(const void* sendbuf, int64_t sendcount, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int32_t root, int64_t comm, int64_t* request);

/** Nonblocking all-gather (generic). NULL sendbuf maps to MPI_IN_PLACE. */
int ferrompi_iallgather(const void* sendbuf, int64_t sendcount, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int64_t comm, int64_t* request);

/** Nonblocking scatter (generic). NULL recvbuf maps to MPI_IN_PLACE (valid only at root). */
int ferrompi_iscatter(const void* sendbuf, int64_t sendcount, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int32_t root, int64_t comm, int64_t* request);

int ferrompi_ibarrier(int64_t comm, int64_t* request);

int ferrompi_iscan(const void* sendbuf, void* recvbuf, int64_t count, int32_t datatype_tag, int32_t op, int64_t user_op, int64_t comm, int64_t* request);

int ferrompi_iexscan(const void* sendbuf, void* recvbuf, int64_t count, int32_t datatype_tag, int32_t op, int64_t user_op, int64_t comm, int64_t* request);

/** Nonblocking all-to-all (generic). NULL sendbuf maps to MPI_IN_PLACE. */
int ferrompi_ialltoall(const void* sendbuf, int64_t sendcount, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int64_t comm, int64_t* request);

int ferrompi_igatherv(const void* sendbuf, int64_t sendcount, void* recvbuf, const int32_t* recvcounts, const int32_t* displs, int32_t datatype_tag, int32_t root, int64_t comm, int64_t* request);

int ferrompi_iscatterv(const void* sendbuf, const int32_t* sendcounts, const int32_t* displs, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int32_t root, int64_t comm, int64_t* request);

int ferrompi_iallgatherv(const void* sendbuf, int64_t sendcount, void* recvbuf, const int32_t* recvcounts, const int32_t* displs, int32_t datatype_tag, int64_t comm, int64_t* request);

int ferrompi_ialltoallv(const void* sendbuf, const int32_t* sendcounts, const int32_t* sdispls, void* recvbuf, const int32_t* recvcounts, const int32_t* rdispls, int32_t datatype_tag, int64_t comm, int64_t* request);

int ferrompi_ireduce_scatter_block(const void* sendbuf, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int32_t op, int64_t user_op, int64_t comm, int64_t* request);

/* ============================================================
 * Persistent Point-to-Point (MPI 1.1+)
 * ============================================================ */

int ferrompi_send_init(
    const void* buf,
    int64_t count,
    int32_t datatype_tag,
    int32_t dest,
    int32_t tag,
    int64_t comm_handle,
    int64_t* request_handle
);

/* *request_handle and *recv_type as for ferrompi_irecv. */
int ferrompi_recv_init(
    void* buf,
    int64_t count,
    int32_t datatype_tag,
    int32_t source,
    int32_t tag,
    int64_t comm_handle,
    int64_t* request_handle,
    int64_t* recv_type
);

int ferrompi_rsend_init(
    const void* buf,
    int64_t count,
    int32_t datatype_tag,
    int32_t dest,
    int32_t tag,
    int64_t comm_handle,
    int64_t* request_handle
);

int ferrompi_ssend_init(
    const void* buf,
    int64_t count,
    int32_t datatype_tag,
    int32_t dest,
    int32_t tag,
    int64_t comm_handle,
    int64_t* request_handle
);

/* ============================================================
 * Buffered Send Buffer Management and Persistent Buffered Send (MPI 1.1+)
 * ============================================================ */

/**
 * Attach a user buffer for buffered sends (MPI_Buffer_attach). Only one
 * buffer may be attached at a time; it must remain valid until detach.
 */
int ferrompi_buffer_attach(void* buffer, int64_t size);

/** Detach the previously attached buffer (MPI_Buffer_detach). Blocks until all buffered sends using it complete. */
int ferrompi_buffer_detach(void** buffer, int64_t* size);

int ferrompi_bsend_init(
    const void* buf,
    int64_t count,
    int32_t datatype_tag,
    int32_t dest,
    int32_t tag,
    int64_t comm_handle,
    int64_t* request_handle
);

/* ============================================================
 * Generic Persistent Collectives (MPI 4.0, or Open MPI 5)
 * ============================================================ */

int ferrompi_barrier_init(int64_t comm, int64_t* request);

int ferrompi_bcast_init(void* buf, int64_t count, int32_t datatype_tag, int32_t root, int64_t comm, int64_t* request);

/** Initialize persistent all-reduce (generic). NULL sendbuf maps to MPI_IN_PLACE. */
int ferrompi_allreduce_init(const void* sendbuf, void* recvbuf, int64_t count, int32_t datatype_tag, int32_t op, int64_t user_op, int64_t comm, int64_t* request);

/** Initialize persistent gather (generic). NULL sendbuf maps to MPI_IN_PLACE (valid only at root). */
int ferrompi_gather_init(const void* sendbuf, int64_t sendcount, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int32_t root, int64_t comm, int64_t* request);

/** Initialize persistent reduce (generic). NULL sendbuf maps to MPI_IN_PLACE (valid only at root). */
int ferrompi_reduce_init(const void* sendbuf, void* recvbuf, int64_t count, int32_t datatype_tag, int32_t op, int64_t user_op, int32_t root, int64_t comm, int64_t* request);

/** Initialize persistent scatter (generic). NULL recvbuf maps to MPI_IN_PLACE (valid only at root). */
int ferrompi_scatter_init(const void* sendbuf, int64_t sendcount, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int32_t root, int64_t comm, int64_t* request);

/** Initialize persistent all-gather (generic). NULL sendbuf maps to MPI_IN_PLACE. */
int ferrompi_allgather_init(const void* sendbuf, int64_t sendcount, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int64_t comm, int64_t* request);

int ferrompi_scan_init(const void* sendbuf, void* recvbuf, int64_t count, int32_t datatype_tag, int32_t op, int64_t user_op, int64_t comm, int64_t* request);

int ferrompi_exscan_init(const void* sendbuf, void* recvbuf, int64_t count, int32_t datatype_tag, int32_t op, int64_t user_op, int64_t comm, int64_t* request);

/** Initialize persistent all-to-all (generic). NULL sendbuf maps to MPI_IN_PLACE. */
int ferrompi_alltoall_init(const void* sendbuf, int64_t sendcount, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int64_t comm, int64_t* request);

int ferrompi_gatherv_init(const void* sendbuf, int64_t sendcount, void* recvbuf, const int32_t* recvcounts, const int32_t* displs, int32_t datatype_tag, int32_t root, int64_t comm, int64_t* request);

int ferrompi_scatterv_init(const void* sendbuf, const int32_t* sendcounts, const int32_t* displs, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int32_t root, int64_t comm, int64_t* request);

int ferrompi_allgatherv_init(const void* sendbuf, int64_t sendcount, void* recvbuf, const int32_t* recvcounts, const int32_t* displs, int32_t datatype_tag, int64_t comm, int64_t* request);

int ferrompi_alltoallv_init(const void* sendbuf, const int32_t* sendcounts, const int32_t* sdispls, void* recvbuf, const int32_t* recvcounts, const int32_t* rdispls, int32_t datatype_tag, int64_t comm, int64_t* request);

int ferrompi_reduce_scatter_block_init(const void* sendbuf, void* recvbuf, int64_t recvcount, int32_t datatype_tag, int32_t op, int64_t user_op, int64_t comm, int64_t* request);

/* ============================================================
 * Group Operations
 * ============================================================ */

/* A group crosses by value: the MPI_Group in an int64_t. A constructor
 * (ferrompi_comm_group, ferrompi_win_get_group, incl, excl, the set and range
 * calls) writes its out-parameter only on success. MPI_GROUP_EMPTY, which a
 * constructor can return, crosses as its own value like any other group. */
int ferrompi_comm_group(int64_t comm_handle, int64_t* group);

int ferrompi_group_incl(int64_t group_handle, int32_t n, const int32_t* ranks, int64_t* newgroup);

int ferrompi_group_excl(int64_t group_handle, int32_t n, const int32_t* ranks, int64_t* newgroup);

/* Frees a group. MPI_GROUP_EMPTY, which is predefined, and MPI_GROUP_NULL
 * (FERROMPI_HANDLE_NULL) return MPI_SUCCESS without an MPI call. */
int ferrompi_group_free(int64_t group_handle);

int ferrompi_group_size(int64_t group_handle, int32_t* size);

/** Get the calling process's rank in a group (MPI_Group_rank). Returns MPI_UNDEFINED (-1) if not a member. */
int ferrompi_group_rank(int64_t group_handle, int32_t* rank);

int ferrompi_group_union(int64_t group1_handle, int64_t group2_handle, int64_t* newgroup);

int ferrompi_group_intersection(int64_t group1_handle, int64_t group2_handle, int64_t* newgroup);

int ferrompi_group_difference(int64_t group1_handle, int64_t group2_handle, int64_t* newgroup);

int ferrompi_group_range_incl(int64_t group_handle, int32_t n,
                               const int32_t* ranges_flat,
                               int64_t* newgroup);

int ferrompi_group_range_excl(int64_t group_handle, int32_t n,
                               const int32_t* ranges_flat,
                               int64_t* newgroup);

int ferrompi_group_compare(int64_t group1_handle, int64_t group2_handle,
                           int32_t* result);

/**
 * Translate ranks between groups (MPI_Group_translate_ranks). Ranks present in
 * group1 but not group2 are written as -1 (normalised from MPI_UNDEFINED).
 */
int ferrompi_group_translate_ranks(int64_t group1_handle, int32_t n,
                                   const int32_t* ranks1,
                                   int64_t group2_handle,
                                   int32_t* ranks2);

/* ============================================================
 * Error Information
 * ============================================================ */

int ferrompi_error_info(int code, int32_t* error_class, char* message, int32_t* msg_len);

/* Error class VALUES are not fixed by the MPI standard (only MPI_SUCCESS = 0
 * is); MPICH-derived and Open MPI libraries number the rest differently.
 * This compares `error_class` against the linked library's own MPI_ERR_*
 * constants and returns a ferrompi-stable index in MpiErrorClass's Rust
 * declaration order, or -1 if unrecognized. It makes no MPI call. */
int32_t ferrompi_error_class_index(int error_class);

/* ============================================================
 * Request Management
 * ============================================================ */

/* A request crosses the FFI by value: the MPI_Request copied into an int64_t,
 * written by the posting call on success only. A completion call that takes
 * int64_t* requests writes every request back after the MPI call, whatever it
 * returns (a call that fails before MPI is called, on a count or an
 * allocation, writes nothing): FERROMPI_HANDLE_NULL where MPI nulled the
 * request, MPI's own value otherwise (a persistent request MPI completed stays
 * valid and inactive). Open MPI 4.1 and 5.0 free a failed persistent request,
 * which then comes back as FERROMPI_HANDLE_NULL; Open MPI 6 leaves it
 * inactive. A request holding FERROMPI_HANDLE_NULL is MPI_REQUEST_NULL, which
 * a wait or test completes at once and a start or cancel refuses with
 * MPI_ERR_REQUEST, before MPI is called.
 *
 * recv_type is the datatype a receive was posted with (written by
 * ferrompi_irecv and ferrompi_recv_init; ferrompi_irecv_custom takes its
 * datatype from the caller), FERROMPI_HANDLE_NULL for any other request, which
 * has no source, tag or count to report. The batch calls take one per request;
 * ferrompi_waitall returns no status and takes none.
 *
 * status may be NULL (MPI_STATUS_IGNORE) in the four single-completion calls
 * below (wait, test, waitany, testany). It is filled only when the call
 * returns MPI_SUCCESS and completes a request: for waitany and testany, with
 * the status of the returned index. */
int ferrompi_wait(int64_t* request, int64_t recv_type, ferrompi_status* status);

int ferrompi_test(int64_t* request, int64_t recv_type, int32_t* flag,
                  ferrompi_status* status);

/* done[i] is set only for a request that was not FERROMPI_HANDLE_NULL on entry
 * and that MPI completed. */
int ferrompi_waitall(int64_t count, int64_t* requests, uint8_t* done,
                      int64_t* failed_index);

/* Returns MPI_SUCCESS for FERROMPI_HANDLE_NULL without calling MPI. */
int ferrompi_request_free(int64_t request);

/** Non-destructive status query (MPI_Request_get_status). Does not free the request handle.
 *  Writes *flag only when it returns MPI_SUCCESS. */
int ferrompi_request_get_status(int64_t request, int32_t* flag);

/** Request cancellation of a pending operation (MPI_Cancel). Does not free the request handle. */
int ferrompi_cancel(int64_t request);

int ferrompi_waitany(int64_t count, int64_t* requests, const int64_t* recv_types,
                      int32_t* index, uint8_t* done, ferrompi_status* status);

/* statuses has count entries; entry k belongs to indices[k] and is filled for
 * k < *outcount when the call returns MPI_SUCCESS. A request that MPI reported
 * through MPI_ERR_IN_STATUS has its class in statuses[k].error, and the call
 * returns MPI_SUCCESS. Every other return, MPI_ERR_IN_STATUS with no reported
 * request failed included, passes through unchanged. */
int ferrompi_waitsome(int64_t count, int64_t* requests, const int64_t* recv_types,
                       int64_t* outcount, int32_t* indices, uint8_t* done,
                       ferrompi_status* statuses);

int ferrompi_testany(int64_t count, int64_t* requests, const int64_t* recv_types,
                      int32_t* index, int32_t* flag, uint8_t* done,
                      ferrompi_status* status);

/* statuses as for ferrompi_waitsome. */
int ferrompi_testsome(int64_t count, int64_t* requests, const int64_t* recv_types,
                       int64_t* outcount, int32_t* indices, uint8_t* done,
                       ferrompi_status* statuses);

int ferrompi_start(int64_t request);

/** started[i] is set to 1 for every request passed to MPI_Startall, whatever it
 * returns; left untouched when the shim fails before calling it. The requests
 * are written back after the call. */
int ferrompi_startall(int64_t count, int64_t* requests, uint8_t* started);

/* ============================================================
 * RMA Window Operations (MPI 3.0+)
 * ============================================================ */

/* Lock type constants for MPI_Win_lock / MPI_Win_lock_all. Must match the FERROMPI_LOCK_* consts in src/ffi.rs. */
#define FERROMPI_LOCK_EXCLUSIVE 0
#define FERROMPI_LOCK_SHARED    1

/* A window crosses by value: the MPI_Win in an int64_t. The three creating shims write *win only on success and leave it unchanged when MPI created no window. ferrompi_win_allocate and ferrompi_win_allocate_shared also write *leaked: 0 on entry, then 1 only when MPI created the window but zeroing it failed, which leaves the window created and never freed, so the caller counts it as alive; *win is not written then. ferrompi_win_create has no such path and takes no flag. ferrompi_win_allocate_shared also writes *unified: 0 on entry, then 1 only when MPI created the window and its MPI_WIN_MODEL attribute is MPI_WIN_UNIFIED, so it is 0 when no window was created or the query failed or found no attribute. */
int ferrompi_win_allocate_shared(int64_t size, int32_t disp_unit, int64_t comm,
                                  void** baseptr, int64_t* win, int32_t* unified,
                                  int32_t* leaked);

int ferrompi_win_create(void* base, int64_t size, int32_t disp_unit, int64_t comm,
                         int64_t* win);

int ferrompi_win_allocate(int64_t size, int32_t disp_unit, int64_t comm,
                           void** baseptr, int64_t* win, int32_t* leaked);

int ferrompi_win_shared_query(int64_t win, int32_t rank,
                               int64_t* size, int32_t* disp_unit, void** baseptr);

/** Free an MPI window (MPI_Win_free). FERROMPI_HANDLE_NULL returns MPI_SUCCESS without an MPI call. */
int ferrompi_win_free(int64_t win);

int ferrompi_win_fence(int32_t assert_val, int64_t win);

void ferrompi_win_fence_mode_values(int32_t* out);

int ferrompi_win_lock(int32_t lock_type, int32_t rank, int32_t assert_val, int64_t win);

int ferrompi_win_unlock(int32_t rank, int64_t win);

int ferrompi_win_lock_all(int32_t assert_val, int64_t win);

int ferrompi_win_unlock_all(int64_t win);

int ferrompi_win_flush(int32_t rank, int64_t win);

int ferrompi_win_flush_all(int64_t win);

int ferrompi_win_flush_local(int32_t rank, int64_t win);

int ferrompi_win_flush_local_all(int64_t win);

int ferrompi_win_sync(int64_t win);

int ferrompi_win_post(int64_t group, int32_t assert_val, int64_t win);

int ferrompi_win_start(int64_t group, int32_t assert_val, int64_t win);

/* Writes a duplicate of the group of the communicator that created the window to *group; the caller frees it with ferrompi_group_free. */
int ferrompi_win_get_group(int64_t win, int64_t* group);

int ferrompi_win_complete(int64_t win);

int ferrompi_win_wait(int64_t win);

int ferrompi_win_test(int64_t win, int32_t* flag);

void ferrompi_win_pscw_mode_values(int32_t* out);

/* Each transfer shim below takes one count and one datatype tag and uses them as the origin, target (and result) count and type. A count above INT_MAX calls the _c variant on MPI >= 4 and returns MPI_ERR_COUNT below. */
int ferrompi_put(const void* origin, int64_t count, int32_t dt_tag,
                 int32_t target_rank, int64_t target_disp, int64_t win_handle);

int ferrompi_rput(const void* origin, int64_t count, int32_t dt_tag,
                  int32_t target_rank, int64_t target_disp, int64_t win_handle,
                  int64_t* request_handle);

int ferrompi_get(void* origin, int64_t count, int32_t dt_tag,
                 int32_t target_rank, int64_t target_disp, int64_t win_handle);

int ferrompi_rget(void* origin, int64_t count, int32_t dt_tag,
                  int32_t target_rank, int64_t target_disp, int64_t win_handle,
                  int64_t* request_handle);

int ferrompi_accumulate(const void* origin, int64_t count, int32_t dt_tag,
                        int32_t target_rank, int64_t target_disp, int32_t op_tag,
                        int64_t win_handle);

int ferrompi_raccumulate(const void* origin, int64_t count, int32_t dt_tag,
                         int32_t target_rank, int64_t target_disp, int32_t op_tag,
                         int64_t win_handle, int64_t* request_handle);

int ferrompi_get_accumulate(const void* origin, void* result, int64_t count,
                            int32_t dt_tag, int32_t target_rank, int64_t target_disp,
                            int32_t op_tag, int64_t win_handle);

int ferrompi_fetch_and_op(const void* origin, void* result, int32_t dt_tag,
                          int32_t target_rank, int64_t target_disp,
                          int32_t op_tag, int64_t win_handle);

int ferrompi_compare_and_swap(const void* origin, const void* compare, void* result,
                               int32_t dt_tag, int32_t target_rank, int64_t target_disp,
                               int64_t win_handle);

/* ============================================================
 * Utility Functions
 * ============================================================ */

int ferrompi_get_library_version(char* buf, int32_t* len);

int ferrompi_get_version(char* version, int32_t* len);

int ferrompi_get_processor_name(char* name, int32_t* len);

double ferrompi_wtime(void);

int ferrompi_abort(int64_t comm, int32_t errorcode);

/* ============================================================
 * Custom Datatype Operations
 * ============================================================ */

/**
 * ferrompi_type_contiguous, ferrompi_type_vector, ferrompi_type_create_struct
 * and ferrompi_type_create_resized return the new datatype by value, committed:
 * the MPI_Datatype copied into *newtype. Write it only on success. The caller
 * frees it once, with ferrompi_type_free.
 */
int ferrompi_type_contiguous(int32_t count, int32_t basetype_tag,
                              int64_t* newtype);

int ferrompi_type_vector(int32_t count, int32_t blocklength, int32_t stride,
                         int32_t basetype_tag, int64_t* newtype);

int ferrompi_type_create_struct(int32_t count,
                                const int32_t* blocklengths,
                                const int64_t* displacements,
                                const int32_t* basetype_tags,
                                int64_t* newtype);

int ferrompi_type_create_resized(int64_t old,
                                 int64_t lb,
                                 int64_t extent,
                                 int64_t* newtype);

/**
 * Query the extent and true extent of a committed custom datatype
 * (MPI_Type_get_extent + MPI_Type_get_true_extent). Writes the three
 * outputs only on success.
 */
int ferrompi_type_get_extents(int64_t type, int64_t* extent,
                              int64_t* true_lb, int64_t* true_extent);

int ferrompi_type_free(int64_t type);

/* ============================================================
 * Custom-Datatype Point-to-Point
 * ============================================================ */

int ferrompi_send_custom(
    const void* buf,
    int64_t count,
    int64_t datatype,
    int32_t dest,
    int32_t tag,
    int64_t comm
);

int ferrompi_recv_custom(
    void* buf,
    int64_t count,
    int64_t datatype,
    int32_t source,
    int32_t tag,
    int64_t comm,
    ferrompi_status* status
);

int ferrompi_isend_custom(
    const void* buf,
    int64_t count,
    int64_t datatype,
    int32_t dest,
    int32_t tag,
    int64_t comm,
    int64_t* request
);

int ferrompi_irecv_custom(
    void* buf,
    int64_t count,
    int64_t datatype,
    int32_t source,
    int32_t tag,
    int64_t comm,
    int64_t* request
);

/* ============================================================
 * User-Defined Reduction Op (MPI_Op_create)
 * ============================================================ */

/**
 * Create the MPI_Op whose function is the trampoline of `slot` (0 <= slot <
 * 16, else MPI_ERR_ARG before any MPI call). commute is 1 for a commutative op.
 * Writes the op to *op on success and leaves *op alone otherwise; the op is the
 * user_op argument of the reduction shims, with op == FERROMPI_OP_USER.
 */
int ferrompi_op_create_user(int32_t slot, int32_t commute, int64_t* op);

/**
 * Free the MPI_Op. FERROMPI_HANDLE_NULL returns MPI_SUCCESS with no MPI call.
 * The Rust side releases the slot's closure only after this returns MPI_SUCCESS.
 */
int ferrompi_op_free(int64_t op);

#ifdef __cplusplus
}
#endif

#endif /* ferrompi_H */
