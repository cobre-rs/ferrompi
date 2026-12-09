//! Request handles for nonblocking MPI operations.

use crate::error::{Error, Result, FERROMPI_ERR_FINALIZED, FERROMPI_ERR_THREAD_LEVEL};
use crate::ffi;
use crate::rt;
use crate::scope::Registry;
use crate::status::Status;
#[cfg(debug_assertions)]
use std::io::Write;

/// Element count at or below which request-handle scratch buffers live on the
/// stack. Draining a handful-to-few-dozen in-flight requests on the completion
/// path (halo exchange, ping-pong, progress loops) then incurs no allocator
/// traffic; larger batches fall back to the heap. Used by both `Request` and
/// `PersistentRequest`. Mirrors `FERROMPI_REQ_STACK` in `csrc/ferrompi.c`.
const HANDLE_STACK_CAP: usize = 64;

/// Run `f` with the handles of `items` copied into a stack buffer when the
/// batch is small, falling back to a heap `Vec` only for large batches, and
/// a same-length zeroed `done` buffer for `f` to report completions into.
/// `f` may write a handle back. After `f` returns, calls `after` on every
/// item with the value `f` left in its handle and whether its `done` byte is
/// non-zero, whatever `f`'s result. Removes the per-call `Vec<i64>`
/// allocation on the completion path. Shared by `Request` and
/// `PersistentRequest`.
#[inline]
pub(crate) fn with_handles<E, R>(
    items: &mut [E],
    handle: impl Fn(&E) -> i64,
    f: impl FnOnce(&mut [i64], &mut [u8]) -> R,
    after: impl Fn(&mut E, i64, bool),
) -> R {
    let len = items.len();
    if len <= HANDLE_STACK_CAP {
        let mut hbuf = [0i64; HANDLE_STACK_CAP];
        let mut dbuf = [0u8; HANDLE_STACK_CAP];
        for (slot, item) in hbuf[..len].iter_mut().zip(items.iter()) {
            *slot = handle(item);
        }
        let result = f(&mut hbuf[..len], &mut dbuf[..len]);
        for ((item, &value), &done) in items.iter_mut().zip(&hbuf[..len]).zip(&dbuf[..len]) {
            after(item, value, done != 0);
        }
        result
    } else {
        let mut hvec: Vec<i64> = items.iter().map(&handle).collect();
        let mut dvec = vec![0u8; len];
        let result = f(&mut hvec, &mut dvec);
        for ((item, &value), &done) in items.iter_mut().zip(&hvec).zip(&dvec) {
            after(item, value, done != 0);
        }
        result
    }
}

/// The handle a batch call passes for `r`: the null handle once `r` has
/// completed.
fn handle_or_skip(r: &Request<'_>) -> i64 {
    if r.completed {
        ffi::NULL_HANDLE
    } else {
        r.handle
    }
}

/// Records that MPI completed `r` when `done`. The value MPI wrote back is
/// ignored: a completed `Request` never passes its handle again.
fn mark_completed(r: &mut Request<'_>, _value: i64, done: bool) {
    if done {
        r.completed = true;
        r.release();
    }
}

/// Run `f` with zeroed `i32` index and status scratch buffers, both of length
/// `len` and stack-allocated when small. Used for the `*some` outputs: the
/// shim writes `statuses[k]` for each reported index.
#[inline]
fn with_index_buf<R>(len: usize, f: impl FnOnce(&mut [i32], &mut [ffi::FerrompiStatus]) -> R) -> R {
    if len <= HANDLE_STACK_CAP {
        let mut buf = [0i32; HANDLE_STACK_CAP];
        let mut statuses = [ffi::FerrompiStatus::default(); HANDLE_STACK_CAP];
        f(&mut buf[..len], &mut statuses[..len])
    } else {
        let mut buf = vec![0i32; len];
        let mut statuses = vec![ffi::FerrompiStatus::default(); len];
        f(&mut buf, &mut statuses)
    }
}

/// The `(index, Status)` pairs a `*some` shim reported. Empty unless `ret` is
/// success and `outcount` is positive.
fn some_results(
    ret: i32,
    outcount: i64,
    indices: &[i32],
    statuses: &[ffi::FerrompiStatus],
) -> Vec<(usize, Status)> {
    if ret != 0 || outcount <= 0 {
        return Vec::new();
    }
    let n = outcount as usize;
    indices[..n]
        .iter()
        .zip(&statuses[..n])
        .map(|(&index, &raw)| (index as usize, Status::from_ffi(raw)))
        .collect()
}

/// Check a batch wait/test return code, appending the failing request's
/// slice index to an `Error::Mpi` message. `failed` is the caller-slice
/// index of the failing request as the C shim wrote it (`-1` when it
/// found none). Shared by `Request::wait_all`, `Request::wait_any`,
/// `Request::test_any` and `PersistentRequest::wait_all`.
pub(crate) fn check_batch(ret: i32, operation: &'static str, failed: i64) -> Result<()> {
    match Error::check_with_op(ret, operation) {
        Err(Error::Mpi {
            class,
            code,
            message,
            operation,
        }) if failed >= 0 => Err(Error::Mpi {
            class,
            code,
            message: format!("{message} (request {failed})"),
            operation,
        }),
        other => other,
    }
}

/// The operation family a [`Request`] came from; only point-to-point
/// requests can be cancelled, and only a receive has a datatype to report.
pub(crate) enum RequestKind {
    Send,
    Recv,
    Collective,
    #[cfg(feature = "rma")]
    Rma,
}

/// A handle to a nonblocking MPI operation.
///
/// A request is created inside a [`scope`](crate::scope), or with the `rma`
/// feature inside a passive epoch (`PassiveEpoch::rput`, `rget` and
/// `raccumulate`), and borrows its buffers until the scope returns (the epoch,
/// until its unlock), even after the request has completed. It is completed by
/// [`wait`](Request::wait), [`test`](Request::test) or a batch call such as
/// [`wait_all`](Request::wait_all) or, at the latest, by its scope or epoch,
/// which waits for every request still pending before it returns or unwinds
/// (the epoch, before it unlocks). Dropping or forgetting a request does not
/// complete it early, and the scope or epoch still waits.
///
/// A request is not `Send`, so it cannot be moved to another thread:
///
/// ```compile_fail,E0277
/// # use ferrompi::{Mpi, ThreadLevel};
/// # fn main() -> ferrompi::Result<()> {
/// # let mpi = Mpi::init_thread(ThreadLevel::Multiple)?;
/// # let world = mpi.world();
/// ferrompi::scope(|s| {
///     let req = world.ibarrier(s)?;
///     std::thread::scope(|t| {
///         t.spawn(move || req.wait());
///     });
///     Ok(())
/// })?;
/// # Ok(())
/// # }
/// ```
///
/// A thread that needs a request opens its own scope and creates and waits it
/// there:
///
/// ```no_run
/// # use ferrompi::{Mpi, ThreadLevel};
/// # fn main() -> ferrompi::Result<()> {
/// # let mpi = Mpi::init_thread(ThreadLevel::Multiple)?;
/// # let world = mpi.world();
/// std::thread::scope(|t| {
///     t.spawn(|| {
///         ferrompi::scope(|s| {
///             let req = world.ibarrier(s)?;
///             req.wait()?;
///             Ok(())
///         })
///     });
/// });
/// # Ok(())
/// # }
/// ```
///
/// A request cannot be copied:
///
/// ```compile_fail,E0599
/// # fn f(world: &ferrompi::Communicator) -> ferrompi::Result<()> {
/// ferrompi::scope(|s| {
///     let req = world.ibarrier(s)?;
///     let _copy = req.clone();
///     Ok(())
/// })
/// # }
/// ```
///
/// and `wait` takes it by value, so a request that was waited for cannot be named
/// again:
///
/// ```compile_fail,E0382
/// # fn f(world: &ferrompi::Communicator) -> ferrompi::Result<()> {
/// ferrompi::scope(|s| {
///     let req = world.ibarrier(s)?;
///     req.wait()?;
///     req.wait()?;
///     Ok(())
/// })
/// # }
/// ```
///
/// # Example
///
/// ```no_run
/// use ferrompi::{Mpi, ReduceOp};
///
/// let mpi = Mpi::init().unwrap();
/// let world = mpi.world();
///
/// let send = vec![world.rank() as f64; 10];
/// let mut recv = vec![0.0; 10];
///
/// ferrompi::scope(|s| {
///     // Start nonblocking all-reduce
///     let request = world.iallreduce(s, &send, &mut recv, ReduceOp::Sum)?;
///
///     // Do other work while communication proceeds...
///
///     // Wait for completion
///     request.wait()?;
///     Ok(())
/// })
/// .unwrap();
///
/// // Now recv contains the result
/// println!("Sum: {:?}", recv);
/// ```
pub struct Request<'s> {
    handle: i64,
    completed: bool,
    kind: RequestKind,
    registry: &'s Registry,
    // PERF: `usize`, not `u32`. With a `u32` the request is 24 bytes, its last
    // word (slot, `completed`, `kind`) is stored in pieces and loaded whole, and
    // ffi_overhead's `isend+irecv+wait` reads 7 ns slower.
    slot: usize,
}

impl<'s> Request<'s> {
    /// Create a request owned by `registry`, which holds its handle in `slot`.
    pub(crate) fn scoped(
        handle: i64,
        kind: RequestKind,
        registry: &'s Registry,
        slot: u32,
    ) -> Self {
        Request {
            handle,
            completed: false,
            kind,
            registry,
            slot: slot as usize,
        }
    }
}

impl Request<'_> {
    /// Frees this request's registry slot, once MPI completed the request.
    fn release(&self) {
        self.registry.release(self.slot as u32);
    }

    /// The datatype this request's receive was posted with, or the null handle
    /// for a request that is not a receive or has completed, whose slot is
    /// released.
    fn recv_type(&self) -> i64 {
        match self.kind {
            RequestKind::Recv if !self.completed => self.registry.recv_type(self.slot as u32),
            _ => ffi::NULL_HANDLE,
        }
    }

    /// Check if this request has been completed.
    pub fn is_completed(&self) -> bool {
        self.completed
    }

    /// Wait for this operation to complete.
    ///
    /// Blocks until the operation is finished. After this returns successfully,
    /// MPI no longer uses the request's buffers; a request keeps them borrowed
    /// until its scope returns (an epoch's, until its unlock).
    ///
    /// For a receive the returned [`Status`] holds the matched source, tag and
    /// element count. For a send, collective or RMA request the `Status` is the
    /// empty status, and so is a cancelled receive or a request that was
    /// already completed (a [`test`](Request::test) that failed after MPI
    /// completed it, say); only `error` has meaning, and this single-request
    /// call leaves it `None`.
    ///
    /// A request cannot leave the thread that created it, so the thread-level
    /// check cannot refuse its wait from safe code. Once `Mpi` is finalized the
    /// call returns `Err(`[`Error::Finalized`]`)`.
    ///
    /// In a debug build at `Serialized`, a wait that overlaps another
    /// thread's MPI call can neither run nor hand the request back, so it
    /// prints a message and aborts the process.
    #[inline]
    pub fn wait(self) -> Result<Status> {
        if self.completed {
            return Ok(Status::EMPTY);
        }
        let mut status = ffi::FerrompiStatus::default();
        self.wait_raw(&mut status)?;
        Ok(Status::from_ffi(status))
    }

    /// The body of [`wait`](Request::wait) for a request that is not yet
    /// completed, out of line so that the inline wrapper decodes `status` only
    /// when its caller uses the result.
    #[inline(never)]
    fn wait_raw(self, status: &mut ffi::FerrompiStatus) -> Result<()> {
        Error::check_with_op(rt::check_completion(), "wait")?;
        let mut handle = self.handle;
        // SAFETY: handle is the MPI request this Request owns, copied here
        // because the shim writes it back; self.completed was false on entry
        // (checked by wait), so MPI_Wait has not already consumed it. The
        // receive datatype is the one the registry slot holds for this
        // request, or the null handle. status is a valid out-parameter.
        let ret = unsafe { ffi::ferrompi_wait(&mut handle, self.recv_type(), status) };
        #[cfg(debug_assertions)]
        if ret == FERROMPI_ERR_THREAD_LEVEL {
            // rt::check_completion() above already returns this same sentinel
            // for a call from a non-init thread below Serialized, and
            // propagates it via `?` before reaching here; so this can only be
            // the Serialized overlap check rejecting the call before MPI saw
            // it. `self` cannot be handed back, and the final wait of the
            // scope or epoch that owns it would overlap the other thread's MPI
            // call.
            let _ = std::io::stderr().write_all(
                b"ferrompi: Request::wait overlapped another thread's MPI call at ThreadLevel::Serialized\n",
            );
            std::process::abort();
        }
        // A refused call leaves the request pending, so its slot stays live
        // for the final wait of the scope or epoch that owns it.
        if ret != FERROMPI_ERR_FINALIZED && ret != FERROMPI_ERR_THREAD_LEVEL {
            self.release();
        }
        Error::check_with_op(ret, "wait")
    }

    /// Test if this operation has completed without blocking.
    ///
    /// Returns `Some(`[`Status`]`)` if the operation is complete, `None`
    /// otherwise. For a receive the `Status` holds the matched source, tag and
    /// element count. For a send, collective or RMA request the `Status` is the
    /// empty status, and so is a cancelled receive or a request that was
    /// already completed; only `error` has meaning, and these single-request
    /// calls leave it `None`.
    ///
    /// # Note
    ///
    /// If this returns `Some`, the request is consumed and you should not call
    /// `wait()` or `test()` again. A test that fails with an error still marks
    /// the request completed when MPI completed it (e.g. a truncated
    /// receive), so a later `wait` or the scope does not complete it a second
    /// time.
    #[inline]
    pub fn test(&mut self) -> Result<Option<Status>> {
        if self.completed {
            return Ok(Some(Status::EMPTY));
        }
        let mut status = ffi::FerrompiStatus::default();
        Ok(self
            .test_raw(&mut status)?
            .then(|| Status::from_ffi(status)))
    }

    /// The body of [`test`](Request::test) for a request that is not yet
    /// completed, out of line like [`wait_raw`](Request::wait_raw). Returns
    /// whether MPI completed it.
    #[inline(never)]
    fn test_raw(&mut self, status: &mut ffi::FerrompiStatus) -> Result<bool> {
        let mut flag: i32 = 0;
        let recv_type = self.recv_type();
        // SAFETY: self.handle is the MPI request this Request owns, written
        // back by the shim; self.completed was false on entry (checked by
        // test), so MPI_Test has not already consumed it. recv_type is the
        // datatype the registry slot holds for this request, or the null
        // handle. flag is a local out-parameter written before this function
        // reads it below; status is a valid out-parameter.
        let ret = unsafe { ffi::ferrompi_test(&mut self.handle, recv_type, &mut flag, status) };
        // Set completed from flag BEFORE the `?` below: ferrompi_test reports
        // flag=1 whenever MPI completed the request, even when it returns an
        // error (e.g. MPI_ERR_TRUNCATE), so a later `wait`, or the final wait
        // of the scope or epoch that owns the request, must not wait on that
        // now-completed request.
        if flag != 0 {
            self.completed = true;
            self.release();
        }
        Error::check_with_op(ret, "test")?;
        Ok(flag != 0)
    }

    /// Wait for any one request in a collection to complete.
    ///
    /// Blocks until at least one not-yet-completed request completes and
    /// returns its index and [`Status`]. Completed entries are skipped;
    /// `wait_any` returns `Ok(None)` once every entry in the slice is completed
    /// (or the slice was empty), which is what lets the standard MPI Waitany
    /// loop idiom — calling `wait_any` repeatedly on the same slice without
    /// removing completed entries — terminate.
    ///
    /// For a receive the `Status` holds the matched source, tag and element
    /// count. For a send, collective or RMA request the `Status` is the empty
    /// status, and so is a cancelled receive; only `error` has meaning, and
    /// this call leaves it `None`.
    ///
    /// The completed `Request` is marked completed in place. Removing it
    /// from the vector is optional, not required for correctness.
    ///
    /// On a failed request, the returned error carries that request's own
    /// class and code. When the MPI library reports which request failed
    /// (MPICH and Open MPI do), the message also ends with `(request N)`,
    /// `N` being its index in `requests`.
    ///
    /// # Portability
    ///
    /// On Open MPI, when `requests` holds more than one failed request, this
    /// call may complete the failed requests it does not report as well, and
    /// their errors are lost: the next [`test`](Request::test) on such a request
    /// returns `Ok` with no error. This was run on Open MPI 5.0.7 and read in the
    /// source of 4.1. MPICH 4.2.3 leaves them pending and reports each error on
    /// a later call. Use [`wait_some`](Request::wait_some) or
    /// [`test_some`](Request::test_some) when every error matters.
    pub fn wait_any(requests: &mut [Request<'_>]) -> Result<Option<(usize, Status)>> {
        if requests.is_empty() {
            return Ok(None);
        }
        let mut tbuf = [ffi::NULL_HANDLE; HANDLE_STACK_CAP];
        let mut tvec = Vec::new();
        let recv_types: &mut [i64] = if requests.len() <= HANDLE_STACK_CAP {
            &mut tbuf[..requests.len()]
        } else {
            tvec.resize(requests.len(), ffi::NULL_HANDLE);
            &mut tvec
        };
        for (t, r) in recv_types.iter_mut().zip(requests.iter()) {
            *t = r.recv_type();
        }
        let mut index: i32 = 0;
        let mut status = ffi::FerrompiStatus::default();
        // SAFETY: with_handles provides a valid, contiguous [i64] of the request
        // handles to read and write back and a same-length [u8] done buffer;
        // recv_types has the same length; all are sized to the count we pass.
        // index and status are valid stack-allocated output parameters.
        let ret = with_handles(
            requests,
            handle_or_skip,
            |handles, done| unsafe {
                ffi::ferrompi_waitany(
                    handles.len() as i64,
                    handles.as_mut_ptr(),
                    recv_types.as_ptr(),
                    &mut index,
                    done.as_mut_ptr(),
                    &mut status,
                )
            },
            mark_completed,
        );
        check_batch(ret, "waitany", index as i64)?;
        if index < 0 {
            return Ok(None);
        }
        Ok(Some((index as usize, Status::from_ffi(status))))
    }

    /// Wait until at least one request in a collection completes.
    ///
    /// Returns each completed request's index in `requests` and [`Status`], in
    /// completion order. A request that failed has `error: Some(class)`, and
    /// the others in the same call still complete and are reported. `Err` is
    /// returned only when the call itself fails. Returns `Ok(vec![])` when no
    /// requests were active (all null, all already completed, or a mix of the
    /// two).
    ///
    /// For a receive the `Status` holds the matched source, tag and element
    /// count. For an entry with `error: Some(_)` they are as MPI reported them,
    /// defined when the receive matched (a `Truncate`, say); a failed receive
    /// whose source MPI left at `MPI_ANY_SOURCE` reads `Source::ProcNull`. For a
    /// send, collective or RMA request it is the empty status, and so is a
    /// cancelled receive; only `error` has meaning.
    ///
    /// Completed entries are skipped. The completed `Request`s are marked
    /// completed in place. Removing them from the vector is optional, not
    /// required for correctness.
    pub fn wait_some(requests: &mut [Request<'_>]) -> Result<Vec<(usize, Status)>> {
        if requests.is_empty() {
            return Ok(vec![]);
        }
        let mut tbuf = [ffi::NULL_HANDLE; HANDLE_STACK_CAP];
        let mut tvec = Vec::new();
        let recv_types: &mut [i64] = if requests.len() <= HANDLE_STACK_CAP {
            &mut tbuf[..requests.len()]
        } else {
            tvec.resize(requests.len(), ffi::NULL_HANDLE);
            &mut tvec
        };
        for (t, r) in recv_types.iter_mut().zip(requests.iter()) {
            *t = r.recv_type();
        }
        let len = requests.len();
        let mut outcount: i64 = 0;
        let (ret, completed) = with_handles(
            requests,
            handle_or_skip,
            |handles, done| {
                with_index_buf(len, |indices, statuses| {
                    // SAFETY: with_handles / with_index_buf supply valid,
                    // appropriately-sized [i64] handle, [u8] done, [i32] index
                    // and status buffers, and recv_types is as long, all with
                    // lengths matching `count`; outcount is a valid
                    // stack-allocated output parameter.
                    let ret = unsafe {
                        ffi::ferrompi_waitsome(
                            handles.len() as i64,
                            handles.as_mut_ptr(),
                            recv_types.as_ptr(),
                            &mut outcount,
                            indices.as_mut_ptr(),
                            done.as_mut_ptr(),
                            statuses.as_mut_ptr(),
                        )
                    };
                    // outcount == -1 means all null or a rejected result.
                    (ret, some_results(ret, outcount, indices, statuses))
                })
            },
            mark_completed,
        );
        Error::check_with_op(ret, "waitsome")?;
        Ok(completed)
    }

    /// Test whether any one request in a collection has completed (non-blocking).
    ///
    /// Returns `Ok(Some((idx, status)))` if a request completed, `Ok(None)` if
    /// no request has completed yet or all requests were already null.
    ///
    /// For a receive the [`Status`] holds the matched source, tag and element
    /// count. For a send, collective or RMA request the `Status` is the empty
    /// status, and so is a cancelled receive; only `error` has meaning, and
    /// this call leaves it `None`.
    ///
    /// Completed entries are skipped, so calling `test_any` again after every
    /// entry has completed keeps returning `Ok(None)` rather than erroring.
    /// The completed `Request` is marked completed in place. Removing it
    /// from the vector is optional, not required for correctness.
    ///
    /// On a failed request, the returned error carries that request's own
    /// class and code. When the MPI library reports which request failed
    /// (MPICH and Open MPI do), the message also ends with `(request N)`,
    /// `N` being its index in `requests`.
    ///
    /// # Portability
    ///
    /// On Open MPI, when `requests` holds more than one failed request, this
    /// call may complete the failed requests it does not report as well, and
    /// their errors are lost: the next [`test`](Request::test) on such a request
    /// returns `Ok` with no error. This was run on Open MPI 5.0.7 and read in the
    /// source of 4.1. MPICH 4.2.3 leaves them pending and reports each error on
    /// a later call. Use [`wait_some`](Request::wait_some) or
    /// [`test_some`](Request::test_some) when every error matters.
    pub fn test_any(requests: &mut [Request<'_>]) -> Result<Option<(usize, Status)>> {
        if requests.is_empty() {
            return Ok(None);
        }
        let mut tbuf = [ffi::NULL_HANDLE; HANDLE_STACK_CAP];
        let mut tvec = Vec::new();
        let recv_types: &mut [i64] = if requests.len() <= HANDLE_STACK_CAP {
            &mut tbuf[..requests.len()]
        } else {
            tvec.resize(requests.len(), ffi::NULL_HANDLE);
            &mut tvec
        };
        for (t, r) in recv_types.iter_mut().zip(requests.iter()) {
            *t = r.recv_type();
        }
        let mut index: i32 = 0;
        let mut flag: i32 = 0;
        let mut status = ffi::FerrompiStatus::default();
        // SAFETY: with_handles provides a valid, contiguous [i64] of the request
        // handles to read and write back and a same-length [u8] done buffer;
        // recv_types has the same length; all are sized to the count we pass.
        // index, flag and status are valid stack-allocated output parameters.
        let ret = with_handles(
            requests,
            handle_or_skip,
            |handles, done| unsafe {
                ffi::ferrompi_testany(
                    handles.len() as i64,
                    handles.as_mut_ptr(),
                    recv_types.as_ptr(),
                    &mut index,
                    &mut flag,
                    done.as_mut_ptr(),
                    &mut status,
                )
            },
            mark_completed,
        );
        check_batch(ret, "testany", index as i64)?;
        // No request completed, or every one was null: nothing to mark.
        if flag == 0 || index < 0 {
            return Ok(None);
        }
        Ok(Some((index as usize, Status::from_ffi(status))))
    }

    /// Test how many requests in a collection have completed (non-blocking).
    ///
    /// Returns each request that has completed at the moment of the call, as
    /// its index in `requests` and [`Status`], in completion order. A request
    /// that failed has `error: Some(class)`, and the others in the same call
    /// still complete and are reported. `Err` is returned only when the call
    /// itself fails. Returns `Ok(vec![])` when none have completed or all were
    /// null.
    ///
    /// For a receive the `Status` holds the matched source, tag and element
    /// count. For an entry with `error: Some(_)` they are as MPI reported them,
    /// defined when the receive matched (a `Truncate`, say); a failed receive
    /// whose source MPI left at `MPI_ANY_SOURCE` reads `Source::ProcNull`. For a
    /// send, collective or RMA request it is the empty status, and so is a
    /// cancelled receive; only `error` has meaning.
    ///
    /// Completed entries are skipped. The completed `Request`s are marked
    /// completed in place. Removing them from the vector is optional, not
    /// required for correctness.
    pub fn test_some(requests: &mut [Request<'_>]) -> Result<Vec<(usize, Status)>> {
        if requests.is_empty() {
            return Ok(vec![]);
        }
        let mut tbuf = [ffi::NULL_HANDLE; HANDLE_STACK_CAP];
        let mut tvec = Vec::new();
        let recv_types: &mut [i64] = if requests.len() <= HANDLE_STACK_CAP {
            &mut tbuf[..requests.len()]
        } else {
            tvec.resize(requests.len(), ffi::NULL_HANDLE);
            &mut tvec
        };
        for (t, r) in recv_types.iter_mut().zip(requests.iter()) {
            *t = r.recv_type();
        }
        let len = requests.len();
        let mut outcount: i64 = 0;
        let (ret, completed) = with_handles(
            requests,
            handle_or_skip,
            |handles, done| {
                with_index_buf(len, |indices, statuses| {
                    // SAFETY: with_handles / with_index_buf supply valid,
                    // appropriately-sized [i64] handle, [u8] done, [i32] index
                    // and status buffers, and recv_types is as long, all with
                    // lengths matching `count`; outcount is a valid
                    // stack-allocated output parameter.
                    let ret = unsafe {
                        ffi::ferrompi_testsome(
                            handles.len() as i64,
                            handles.as_mut_ptr(),
                            recv_types.as_ptr(),
                            &mut outcount,
                            indices.as_mut_ptr(),
                            done.as_mut_ptr(),
                            statuses.as_mut_ptr(),
                        )
                    };
                    // outcount == -1 means all null; 0 means none completed yet.
                    (ret, some_results(ret, outcount, indices, statuses))
                })
            },
            mark_completed,
        );
        Error::check_with_op(ret, "testsome")?;
        Ok(completed)
    }

    /// Non-destructive query: check whether this request has completed
    /// without consuming it. Unlike [`test`](Request::test), this does NOT
    /// free the request on completion; it only probes.
    ///
    /// Returns `Ok(true)` if the MPI runtime reports the request is complete,
    /// `Ok(false)` otherwise. Does NOT mutate `completed` — this is a probe,
    /// not a commit.
    pub fn get_status(&self) -> Result<bool> {
        if self.completed {
            return Ok(true);
        }
        let mut flag: i32 = 0;
        // SAFETY: self.handle is the MPI request this Request owns, and
        // self.completed is false. flag is a valid stack-allocated i32 output
        // parameter.
        let ret = unsafe { ffi::ferrompi_request_get_status(self.handle, &mut flag) };
        Error::check_with_op(ret, "request_get_status")?;
        Ok(flag != 0)
    }

    /// Request cancellation of a pending point-to-point operation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotSupported`] without calling into MPI when `self`
    /// is a nonblocking-collective or RMA request: the MPI standard defines
    /// `MPI_Cancel` only for point-to-point requests, and both MPICH and
    /// Open MPI reject it for other request kinds. The request is left
    /// pending; follow up with [`wait`](Request::wait) as usual.
    ///
    /// # Portability
    ///
    /// Per the MPI 4.0 standard, `MPI_Cancel` is effectively deprecated for
    /// send requests. Open MPI refuses to cancel sends; MPICH may report
    /// success but not actually cancel the send. Cancellation reliably works
    /// only for receives.
    ///
    /// # Usage
    ///
    /// `cancel` does NOT complete the request. The caller must follow up with
    /// [`wait`](Request::wait) to reclaim the handle:
    ///
    /// ```no_run
    /// # use ferrompi::{Mpi, Result};
    /// # fn main() -> Result<()> {
    /// # let mpi = Mpi::init()?;
    /// # let world = mpi.world();
    /// # let mut buf = vec![0u8; 10];
    /// ferrompi::scope(|s| {
    ///     let mut req = world.irecv(s, &mut buf, 0, 0)?;
    ///     req.cancel()?;
    ///     req.wait()?;
    ///     Ok(())
    /// })?;
    /// # Ok(()) }
    /// ```
    pub fn cancel(&mut self) -> Result<()> {
        match self.kind {
            RequestKind::Send | RequestKind::Recv => {}
            RequestKind::Collective => {
                return Err(Error::NotSupported(
                    "cancel of a nonblocking collective request".into(),
                ));
            }
            #[cfg(feature = "rma")]
            RequestKind::Rma => {
                return Err(Error::NotSupported("cancel of an RMA request".into()));
            }
        }
        if self.completed {
            return Ok(());
        }
        // SAFETY: self.handle is the MPI request this Request owns, and
        // self.completed is false.
        let ret = unsafe { ffi::ferrompi_cancel(self.handle) };
        Error::check_with_op(ret, "cancel")
    }

    /// Wait for all requests in a slice to complete.
    ///
    /// This is more efficient than waiting for each request individually.
    ///
    /// Takes the requests by `&mut [Request]` (rather than consuming a
    /// `Vec<Request>`) so a caller can reuse one backing buffer across a drain
    /// loop, mirroring
    /// [`PersistentRequest::wait_all`](crate::PersistentRequest::wait_all).
    /// Whatever the result, every request MPI completed — one that completed
    /// with an error included — is marked completed in place; the others
    /// stay pending. The same policy applies to `PersistentRequest::wait_all`.
    ///
    /// On a failed request, the returned error carries that request's own
    /// class and code, and its message ends with `(request N)`, `N` being
    /// its index in `requests`.
    ///
    /// # Portability
    ///
    /// With more than one failed request, the call returns the error of the
    /// failed request with the lowest index on every library; what becomes of
    /// the others depends on the library. MPICH 4.2.3 leaves them pending, and
    /// a later call reports each. Open MPI completes the ones that had failed by
    /// the time the call returned, and their errors are lost: the next
    /// [`test`](Request::test) on such a request returns `Ok` with no error. One
    /// still in flight stays pending, as on MPICH. This was run on Open MPI 5.0.7
    /// and read in the source of 4.1. Use [`wait_some`](Request::wait_some) or
    /// [`test_some`](Request::test_some) when every error matters.
    pub fn wait_all(requests: &mut [Request<'_>]) -> Result<()> {
        if requests.is_empty() {
            return Ok(());
        }

        let mut failed: i64 = -1;
        // SAFETY: with_handles provides a valid, contiguous [i64] of the request
        // handles to read and write back and a same-length [u8] done buffer,
        // both sized to the count we pass; failed is a valid stack-allocated
        // i64 output parameter.
        let ret = with_handles(
            requests,
            handle_or_skip,
            |handles, done| unsafe {
                ffi::ferrompi_waitall(
                    handles.len() as i64,
                    handles.as_mut_ptr(),
                    done.as_mut_ptr(),
                    &mut failed,
                )
            },
            mark_completed,
        );

        check_batch(ret, "waitall", failed)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{
        some_results, with_handles, with_index_buf, Request, RequestKind, HANDLE_STACK_CAP,
    };
    use crate::error::Error;
    use crate::ffi;
    use crate::ffi::FerrompiStatus;
    use crate::scope::Registry;
    use crate::status::{Source, Status, Tag};
    use crate::Communicator;

    fn test_request(registry: &Registry, completed: bool, kind: RequestKind) -> Request<'_> {
        Request {
            handle: 0,
            completed,
            kind,
            registry,
            slot: 0,
        }
    }

    #[test]
    fn test_when_already_completed_returns_empty_status() {
        let registry = Registry::new();
        let mut req = test_request(&registry, true, RequestKind::Send);
        let result = req.test();
        assert!(matches!(result, Ok(Some(Status::EMPTY))));
    }

    #[test]
    fn wait_when_already_completed_returns_ok() {
        // With completed: true, wait() returns Ok(Status::EMPTY) before any FFI call.
        let registry = Registry::new();
        let req = test_request(&registry, true, RequestKind::Send);
        let result = req.wait();
        assert!(matches!(result, Ok(Status::EMPTY)));
    }

    #[test]
    fn wait_all_empty_slice_returns_ok() {
        let result = Request::wait_all(&mut []);
        assert!(result.is_ok());
    }

    #[test]
    fn with_handles_passes_every_handle_in_order() {
        let mut stack: Vec<i64> = (0..3).collect();
        let expected = stack.clone();
        let seen = with_handles(
            &mut stack,
            |h| *h,
            |handles, _done| handles.to_vec(),
            |_, _, _| {},
        );
        assert_eq!(seen, expected);

        let mut heap: Vec<i64> = (0..(HANDLE_STACK_CAP as i64 + 1)).collect();
        let expected = heap.clone();
        let seen = with_handles(
            &mut heap,
            |h| *h,
            |handles, _done| handles.to_vec(),
            |_, _, _| {},
        );
        assert_eq!(seen, expected);
    }

    #[test]
    fn with_handles_calls_on_done_for_done_items() {
        // Stack path (len=3): the C side writes every handle back and reports
        // index 1 done; `after` sees each written value, `done` only for index 1.
        let mut marks = vec![(0i64, false); 3];
        with_handles(
            &mut marks,
            |_| 0i64,
            |handles, done| {
                for (i, h) in handles.iter_mut().enumerate() {
                    *h = 10 + i as i64;
                }
                done[1] = 1;
            },
            |item, value, done| *item = (value, done),
        );
        assert_eq!(marks, vec![(10, false), (11, true), (12, false)]);

        // Heap path (len=HANDLE_STACK_CAP+1=65): index 64 done.
        let len = HANDLE_STACK_CAP + 1;
        let mut marks = vec![(0i64, false); len];
        with_handles(
            &mut marks,
            |_| 0i64,
            |handles, done| {
                for (i, h) in handles.iter_mut().enumerate() {
                    *h = 10 + i as i64;
                }
                done[len - 1] = 1;
            },
            |item, value, done| *item = (value, done),
        );
        let expected: Vec<(i64, bool)> = (0..len).map(|i| (10 + i as i64, i == len - 1)).collect();
        assert_eq!(marks, expected);
    }

    #[test]
    fn with_index_buf_hands_out_len_entries_on_both_paths() {
        for len in [3, HANDLE_STACK_CAP, HANDLE_STACK_CAP + 1] {
            let lens = with_index_buf(len, |indices, statuses| (indices.len(), statuses.len()));
            assert_eq!(lens, (len, len));
        }
    }

    #[test]
    fn some_results_reports_only_the_filled_entries_on_success() {
        let raw = |source, tag, error| FerrompiStatus {
            source,
            tag,
            count: 2,
            error,
        };
        let statuses = [raw(1, 21, 0), raw(4, 9, 0), FerrompiStatus::default()];
        let indices = [2, 0, 0];
        let got = some_results(0, 2, &indices, &statuses);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].0, 2);
        assert_eq!(got[0].1.source, Source::Rank(1));
        assert_eq!(got[0].1.tag, Tag::Value(21));
        assert_eq!(got[1].0, 0);
        assert_eq!(got[1].1.source, Source::Rank(4));
        assert!(some_results(0, 0, &indices, &statuses).is_empty());
        assert!(some_results(0, -1, &indices, &statuses).is_empty());
        assert!(some_results(1, 2, &indices, &statuses).is_empty());
    }

    #[test]
    fn wait_any_empty_vec_returns_none() {
        let mut v: Vec<Request> = vec![];
        assert_eq!(Request::wait_any(&mut v).unwrap(), None);
    }

    #[test]
    fn wait_some_empty_vec_returns_empty() {
        let mut v: Vec<Request> = vec![];
        assert!(Request::wait_some(&mut v).unwrap().is_empty());
    }

    #[test]
    fn test_any_empty_vec_returns_none() {
        let mut v: Vec<Request> = vec![];
        assert_eq!(Request::test_any(&mut v).unwrap(), None);
    }

    #[test]
    fn test_some_empty_vec_returns_empty() {
        let mut v: Vec<Request> = vec![];
        assert!(Request::test_some(&mut v).unwrap().is_empty());
    }

    #[test]
    fn get_status_on_completed_request_returns_true_without_ffi() {
        let registry = Registry::new();
        let req = test_request(&registry, true, RequestKind::Send);
        let result = req.get_status();
        assert!(matches!(result, Ok(true)));
    }

    #[test]
    fn cancel_on_completed_request_returns_ok_without_ffi() {
        let registry = Registry::new();
        let mut req = test_request(&registry, true, RequestKind::Send);
        let result = req.cancel();
        assert!(matches!(result, Ok(())));
    }

    fn assert_cancel_not_supported(kind: RequestKind) {
        let registry = Registry::new();
        let mut req = test_request(&registry, false, kind);
        let result = req.cancel();
        assert!(matches!(result, Err(Error::NotSupported(_))));
    }

    #[test]
    fn cancel_on_collective_request_returns_not_supported_without_ffi() {
        assert_cancel_not_supported(RequestKind::Collective);
    }

    #[cfg(feature = "rma")]
    #[test]
    fn cancel_on_rma_request_returns_not_supported_without_ffi() {
        assert_cancel_not_supported(RequestKind::Rma);
    }

    fn spin(what: &str, mut done: impl FnMut() -> bool) {
        use std::time::{Duration, Instant};

        let start = Instant::now();
        while !done() {
            assert!(
                start.elapsed() < Duration::from_secs(30),
                "{what} did not complete"
            );
        }
    }

    /// Called by the one test that initializes MPI, in a world of one process.
    /// Whichever call completed a request, the request then reports itself
    /// completed and a `test` on it returns at once, so a completed request's
    /// handle value never reaches MPI again. That holds when the completing call
    /// failed too, and a request still pending when its scope ends is completed
    /// by the scope.
    pub(crate) fn completed_requests_report_completed(world: &Communicator) {
        use crate::MpiErrorClass;

        const N: usize = 3;
        let me = world.rank();

        // Posts N receives and N sends of one `i32` to this rank, lets `drive`
        // complete them, and checks every request `drive` left in the vector.
        let round = |what: &str, drive: &dyn Fn(&mut Vec<Request<'_>>)| {
            let sent = [[1i32], [2], [3]];
            let mut got = [[0i32]; N];
            crate::scope(|s| {
                let mut reqs = Vec::new();
                for (tag, buf) in got.iter_mut().enumerate() {
                    reqs.push(world.irecv(s, buf, me, tag as i32)?);
                }
                for (tag, buf) in sent.iter().enumerate() {
                    reqs.push(world.isend(s, buf, me, tag as i32)?);
                }
                drive(&mut reqs);
                for (i, req) in reqs.iter_mut().enumerate() {
                    assert!(req.is_completed(), "{what}: request {i} is not completed");
                    assert!(
                        matches!(req.test(), Ok(Some(Status::EMPTY))),
                        "{what}: test on completed request {i} did not return at once"
                    );
                }
                Ok(())
            })
            .unwrap_or_else(|e| panic!("{what}: scope failed: {e}"));
            assert_eq!(got, sent, "{what}: a receive did not complete");
        };

        // Consuming: the request cannot be named again, so only its effect is checked.
        round("wait", &|reqs| {
            for req in reqs.drain(..) {
                req.wait().expect("wait failed");
            }
        });
        round("test", &|reqs| {
            for req in reqs.iter_mut() {
                spin("test", || req.test().expect("test failed").is_some());
                assert!(req.is_completed(), "test left a request incomplete");
            }
        });
        round("wait_all", &|reqs| {
            Request::wait_all(reqs).expect("wait_all failed");
        });
        round("wait_any", &|reqs| {
            while let Some((i, _)) = Request::wait_any(reqs).expect("wait_any failed") {
                assert!(
                    reqs[i].is_completed(),
                    "wait_any left request {i} incomplete"
                );
            }
        });
        round("wait_some", &|reqs| loop {
            let done = Request::wait_some(reqs).expect("wait_some failed");
            if done.is_empty() {
                break;
            }
            for (i, _) in done {
                assert!(
                    reqs[i].is_completed(),
                    "wait_some left request {i} incomplete"
                );
            }
        });
        round("test_any", &|reqs| {
            let mut seen = 0;
            spin("test_any", || {
                if let Some((i, _)) = Request::test_any(reqs).expect("test_any failed") {
                    assert!(
                        reqs[i].is_completed(),
                        "test_any left request {i} incomplete"
                    );
                    seen += 1;
                }
                seen == reqs.len()
            });
        });
        round("test_some", &|reqs| {
            let mut seen = 0;
            spin("test_some", || {
                for (i, _) in Request::test_some(reqs).expect("test_some failed") {
                    assert!(
                        reqs[i].is_completed(),
                        "test_some left request {i} incomplete"
                    );
                    seen += 1;
                }
                seen == reqs.len()
            });
        });
        // Dropping a request completes nothing: the scope completes the pending receives.
        round("scope pass", &|reqs| {
            Request::wait_all(&mut reqs[N..]).expect("wait_all failed");
            reqs.clear();
        });

        // A message longer than the receive buffer is an overflow error
        // (MPI-4.1 §3.2.4); MPICH and Open MPI report it in class
        // `MPI_ERR_TRUNCATE`. MPI completed the receive all the same.
        let two = [1i32, 2];
        let mut one = [0i32; 1];
        crate::scope(|s| {
            let send = world.isend(s, &two, me, 9)?;
            let mut recv = world.irecv(s, &mut one, me, 9)?;
            let mut result = Ok(None);
            spin("test of a truncated receive", || {
                result = recv.test();
                !matches!(result, Ok(None))
            });
            assert!(
                matches!(
                    result,
                    Err(Error::Mpi {
                        class: MpiErrorClass::Truncate,
                        ..
                    })
                ),
                "the truncated receive returned {result:?}"
            );
            assert!(
                recv.is_completed(),
                "a failed test left the receive pending"
            );
            assert!(matches!(recv.test(), Ok(Some(Status::EMPTY))));
            send.wait()?;
            Ok(())
        })
        .expect("truncation scope failed");
    }

    /// Called by the one test that initializes MPI, in a world of one process.
    /// Two receives that overflow their buffers are complete in MPI, and
    /// `ferrompi_testany` and `ferrompi_waitany` run over both. Open MPI frees
    /// every failed request of the array, not only the one the call reports, so
    /// the shim must write each request MPI freed back as completed, or the
    /// caller keeps a value MPI freed and hands it back to MPI. MPICH frees only
    /// the request it reports and leaves the other one pending, so the assertion
    /// holds there with nothing to see: it can fail on Open MPI only.
    pub(crate) fn any_calls_mark_a_request_mpi_freed_unreported_as_done(world: &Communicator) {
        use crate::datatype::{buf, buf_mut};
        use crate::MpiErrorClass;

        let me = world.rank();
        let truncate = |ret: i32| {
            matches!(
                Error::from_code(ret),
                Error::Mpi {
                    class: MpiErrorClass::Truncate,
                    ..
                }
            )
        };

        for call in ["testany", "waitany"] {
            let sent = [[1i32, 2], [3, 4]];
            let mut got = [[0i32; 1]; 2];
            let mut sends = [ffi::NULL_HANDLE; 2];
            let mut recvs = [ffi::NULL_HANDLE; 2];
            let mut recv_types = [ffi::NULL_HANDLE; 2];
            for tag in 0..2 {
                let (p, n, dt) = buf(&sent[tag]);
                // SAFETY: p is valid for reading n elements of sent[tag], which
                // outlives the send: it is waited below, before this iteration
                // of the outer loop ends. The request is a valid out-parameter.
                let ret = unsafe {
                    ffi::ferrompi_isend(p, n, dt, me, tag as i32, world.handle, &mut sends[tag])
                };
                Error::check_with_op(ret, "isend").expect("isend failed");
                let (p, n, dt) = buf_mut(&mut got[tag]);
                // SAFETY: p is valid for writing n elements of got[tag], which
                // outlives the receive: the call under test or the wait below
                // completes it before this iteration of the outer loop ends, and
                // nothing else touches got. The request and the receive type are
                // valid out-parameters.
                let ret = unsafe {
                    ffi::ferrompi_irecv(
                        p,
                        n,
                        dt,
                        me,
                        tag as i32,
                        world.handle,
                        &mut recvs[tag],
                        &mut recv_types[tag],
                    )
                };
                Error::check_with_op(ret, "irecv").expect("irecv failed");
            }

            // The status probe frees nothing. MPICH returns the overflow from
            // it and leaves flag alone; Open MPI returns success with flag set.
            for recv in recvs {
                spin("an overflowing receive", || {
                    let mut flag = 0;
                    // SAFETY: recv is a request posted above and not yet freed,
                    // and flag is a valid out-parameter.
                    let ret = unsafe { ffi::ferrompi_request_get_status(recv, &mut flag) };
                    assert!(ret == 0 || truncate(ret), "get_status returned {ret}");
                    ret != 0 || flag != 0
                });
            }
            for send in &mut sends {
                // SAFETY: send is a request posted above and not yet freed; the
                // null status is allowed.
                let ret =
                    unsafe { ffi::ferrompi_wait(send, ffi::NULL_HANDLE, std::ptr::null_mut()) };
                Error::check_with_op(ret, "wait").expect("wait of a send failed");
            }

            let before = recvs;
            let mut done = [0u8; 2];
            let mut index = 0;
            let mut flag = 0;
            let mut status = FerrompiStatus::default();
            let ret = if call == "testany" {
                // SAFETY: recvs, recv_types and done each hold the two entries
                // the count names; index, flag and status are valid out-parameters.
                unsafe {
                    ffi::ferrompi_testany(
                        2,
                        recvs.as_mut_ptr(),
                        recv_types.as_ptr(),
                        &mut index,
                        &mut flag,
                        done.as_mut_ptr(),
                        &mut status,
                    )
                }
            } else {
                // SAFETY: as for testany, without flag.
                unsafe {
                    ffi::ferrompi_waitany(
                        2,
                        recvs.as_mut_ptr(),
                        recv_types.as_ptr(),
                        &mut index,
                        done.as_mut_ptr(),
                        &mut status,
                    )
                }
            };
            assert_ne!(ret, 0, "{call}: two overflowing receives reported success");
            for i in 0..2 {
                if before[i] != ffi::NULL_HANDLE && recvs[i] == ffi::NULL_HANDLE {
                    assert_eq!(
                        done[i], 1,
                        "{call}: request {i} was freed by MPI but is written back as not completed"
                    );
                }
            }

            for i in 0..2 {
                if recvs[i] != ffi::NULL_HANDLE {
                    // SAFETY: recvs[i] is a request posted above that MPI did
                    // not free; the null status is allowed.
                    let ret = unsafe {
                        ffi::ferrompi_wait(&mut recvs[i], recv_types[i], std::ptr::null_mut())
                    };
                    assert!(truncate(ret), "{call}: wait of request {i} returned {ret}");
                }
            }
        }
    }

    /// Called by the one test that initializes MPI, in a world of one process.
    /// Over [the null handle, a started persistent receive], each batch
    /// completion call reports the receive done and the null entry not done, and
    /// leaves the receive's handle as it was: MPI leaves a completed persistent
    /// request inactive, not null, on MPICH and on Open MPI alike, so only the
    /// call's own report can mark it done. A batch of null entries completes
    /// with none done. The check fails on both libraries when a call reports a
    /// null entry done or a completed persistent request not done.
    pub(crate) fn batch_calls_report_done_per_entry(world: &Communicator) {
        use crate::datatype::{buf, buf_mut};

        let me = world.rank();
        let null = ffi::NULL_HANDLE;

        let mut handles = [null];
        let mut done = [u8::MAX];
        let mut failed = -1;
        // SAFETY: handles and done hold the one entry the count names; failed
        // is a valid out-parameter.
        let ret = unsafe {
            ffi::ferrompi_waitall(1, handles.as_mut_ptr(), done.as_mut_ptr(), &mut failed)
        };
        assert_eq!(
            (ret, handles, done),
            (0, [null], [0]),
            "waitall over a null entry"
        );

        for (tag, call) in ["waitall", "waitany", "testany", "waitsome", "testsome"]
            .into_iter()
            .enumerate()
        {
            let tag = tag as i32;
            let sent = [tag + 1];
            let mut got = [0i32];
            let (mut send, mut recv, mut recv_type) = (null, null, null);

            let (p, n, dt) = buf(&sent);
            // SAFETY: p is valid for reading n elements of sent, which outlives
            // the send: it is completed and freed below. The request is a valid
            // out-parameter.
            let ret =
                unsafe { ffi::ferrompi_send_init(p, n, dt, me, tag, world.handle, &mut send) };
            Error::check_with_op(ret, "send_init").expect("send_init failed");
            let (p, n, dt) = buf_mut(&mut got);
            // SAFETY: p is valid for writing n elements of got, which outlives
            // the receive: it is freed below, and nothing else touches got until
            // then. The request and the receive type are valid out-parameters.
            let ret = unsafe {
                ffi::ferrompi_recv_init(p, n, dt, me, tag, world.handle, &mut recv, &mut recv_type)
            };
            Error::check_with_op(ret, "recv_init").expect("recv_init failed");
            for request in [recv, send] {
                // SAFETY: request is a persistent request created above and
                // not yet started.
                let ret = unsafe { ffi::ferrompi_start(request) };
                Error::check_with_op(ret, "start").expect("start failed");
            }

            let mut handles = [null, recv];
            let types = [null, recv_type];
            let mut done = [u8::MAX; 2];
            spin(call, || {
                let mut index = -2;
                let mut flag = 0;
                let mut outcount = -2;
                let mut indices = [0i32; 2];
                let mut statuses = [FerrompiStatus::default(); 2];
                // SAFETY: handles, types, done, indices and statuses each hold
                // the two entries the count names; failed, index, flag and
                // outcount are valid out-parameters; the null status is
                // allowed.
                let ret = unsafe {
                    match call {
                        "waitall" => ffi::ferrompi_waitall(
                            2,
                            handles.as_mut_ptr(),
                            done.as_mut_ptr(),
                            &mut failed,
                        ),
                        "waitany" => ffi::ferrompi_waitany(
                            2,
                            handles.as_mut_ptr(),
                            types.as_ptr(),
                            &mut index,
                            done.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ),
                        "testany" => ffi::ferrompi_testany(
                            2,
                            handles.as_mut_ptr(),
                            types.as_ptr(),
                            &mut index,
                            &mut flag,
                            done.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ),
                        "waitsome" => ffi::ferrompi_waitsome(
                            2,
                            handles.as_mut_ptr(),
                            types.as_ptr(),
                            &mut outcount,
                            indices.as_mut_ptr(),
                            done.as_mut_ptr(),
                            statuses.as_mut_ptr(),
                        ),
                        _ => ffi::ferrompi_testsome(
                            2,
                            handles.as_mut_ptr(),
                            types.as_ptr(),
                            &mut outcount,
                            indices.as_mut_ptr(),
                            done.as_mut_ptr(),
                            statuses.as_mut_ptr(),
                        ),
                    }
                };
                assert_eq!(ret, 0, "{call} returned {ret}");
                match call {
                    "testany" => flag != 0,
                    "testsome" => outcount > 0,
                    _ => true,
                }
            });
            assert_eq!(
                done,
                [0, 1],
                "{call}: done over [null, a completed persistent receive]"
            );
            assert_eq!(
                handles,
                [null, recv],
                "{call}: handles over [null, a completed persistent receive]"
            );
            assert_eq!(got, sent, "{call}: the receive's data");

            // SAFETY: send is the persistent send started above; the null
            // status is allowed.
            let ret = unsafe { ffi::ferrompi_wait(&mut send, null, std::ptr::null_mut()) };
            Error::check_with_op(ret, "wait").expect("wait of the send failed");
            for request in [send, recv] {
                // SAFETY: request is an inactive persistent request created
                // above.
                let ret = unsafe { ffi::ferrompi_request_free(request) };
                Error::check_with_op(ret, "request_free").expect("request_free failed");
            }
        }
    }

    /// Called by the one test that initializes MPI. An `rput` request the
    /// closure never waits is completed by its epoch, whatever the closure does.
    #[cfg(feature = "rma")]
    pub(crate) fn epoch_completes_pending_rput(world: &Communicator) {
        use crate::{LockType, Win};
        use std::panic::{catch_unwind, set_hook, take_hook, AssertUnwindSafe};

        const ROUNDS: usize = 300;
        let me = world.rank();
        let mut win = Win::<i32>::allocate(world, 4).expect("Win::allocate failed");
        let buf = [10i32, 20, 30, 40];
        for exit in 0..3 {
            let mut ended_as_asked = true;
            // Silent only while the closures run (exit 2 panics once per round).
            // Nothing is asserted until the default hook is back, so a failed
            // assertion prints its message.
            set_hook(Box::new(|_| {}));
            for _ in 0..ROUNDS {
                let ended = catch_unwind(AssertUnwindSafe(|| {
                    win.lock(LockType::Exclusive, me, |e| {
                        let _req = e.rput(&buf, me, 0)?;
                        match exit {
                            0 => Ok(()),
                            // Rank 99 is outside the window's communicator.
                            1 => e.rput(&buf, 99, 0).map(|_| ()),
                            _ => panic!("closure panics with a request pending"),
                        }
                    })
                }));
                ended_as_asked &= matches!(
                    (exit, ended),
                    (0, Ok(Ok(()))) | (1, Ok(Err(_))) | (2, Err(_))
                );
            }
            drop(take_hook());
            assert!(ended_as_asked, "exit {exit}: an epoch did not end as asked");
        }
    }
}
