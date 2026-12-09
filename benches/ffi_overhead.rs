//! Interleaved A/B FFI-overhead benchmark: ferrompi vs direct `MPI_*`, at one rank.
//!
//! Each case alternates rounds of a direct `MPI_*` call and the matching ferrompi
//! call, then reports each arm's median ns/call and their delta. The first case,
//! `A/A direct iallreduce+wait`, runs the direct arm on both sides; its delta is
//! the noise floor the other cases' deltas are judged against.
//!
//! `FERROMPI_BENCH_LEVEL` selects the thread level MPI is initialized with:
//! `funneled` (the default) or `multiple`. The binary prints one line and exits 0
//! when the library does not provide the requested level.
//!
//! Three arms exist. The raw arm calls the `MPI_*` functions directly with MPICH's
//! integer handle values, and calls only MPI-1/MPI-3 symbols, so the binary links on
//! every MPI implementation. The shim arm calls the `ferrompi_*` C functions
//! directly, through externs this file declares. The Rust arm calls the ferrompi API.
//! The `shim` cases compare raw against shim, the C layer's share of a request's
//! cost; the `rust/shim` cases compare shim, printed as `direct`, against Rust, the
//! Rust layer's share.
//!
//! The raw arm runs only when the first line of `Mpi::library_version()` starts with
//! `MPICH` and `Mpi::version()` reports a standard below MPI 5: the handle values
//! below are those of MPICH's `mpi.h`. On any other library the binary prints one
//! line, skips every case that has a raw arm, and runs the rest: the `scope empty`
//! cases and the two `rust/shim` cases.
//!
//! Run with `cargo bench --bench ffi_overhead` as a singleton, or build with
//! `cargo bench --bench ffi_overhead --no-run` and launch the binary under
//! `mpiexec -n 1`.

#![allow(non_snake_case)]

use ferrompi::{Mpi, PersistentRequest, ReduceOp, Request, ThreadLevel};
use std::ffi::{c_int, c_void};
use std::hint::black_box;
use std::sync::Barrier;
use std::time::Instant;

/// MPICH's `MPI_Request` is a plain `int`.
type MpiRequest = c_int;

/// MPICH handle values from `mpi.h`.
const MPI_COMM_WORLD: c_int = 0x4400_0000;
const MPI_DOUBLE: c_int = 0x4c00_080b;
const MPI_SUM: c_int = 0x5800_0003;
const MPI_UINT8_T: c_int = 0x4c00_013b;
const MPI_UINT64_T: c_int = 0x4c00_083e;
const MPI_BOR: c_int = 0x5800_0008;

/// Interleaved rounds per case.
const ROUNDS: usize = 21;
/// Messages per batch in the 8x cases.
const BATCH: usize = 8;

extern "C" {
    fn MPI_Isend(
        buf: *const c_void,
        count: c_int,
        datatype: c_int,
        dest: c_int,
        tag: c_int,
        comm: c_int,
        request: *mut MpiRequest,
    ) -> c_int;
    fn MPI_Irecv(
        buf: *mut c_void,
        count: c_int,
        datatype: c_int,
        source: c_int,
        tag: c_int,
        comm: c_int,
        request: *mut MpiRequest,
    ) -> c_int;
    fn MPI_Send_init(
        buf: *const c_void,
        count: c_int,
        datatype: c_int,
        dest: c_int,
        tag: c_int,
        comm: c_int,
        request: *mut MpiRequest,
    ) -> c_int;
    fn MPI_Recv_init(
        buf: *mut c_void,
        count: c_int,
        datatype: c_int,
        source: c_int,
        tag: c_int,
        comm: c_int,
        request: *mut MpiRequest,
    ) -> c_int;
    fn MPI_Iallreduce(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: c_int,
        datatype: c_int,
        op: c_int,
        comm: c_int,
        request: *mut MpiRequest,
    ) -> c_int;
    fn MPI_Allreduce(
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: c_int,
        datatype: c_int,
        op: c_int,
        comm: c_int,
    ) -> c_int;
    fn MPI_Allgatherv(
        sendbuf: *const c_void,
        sendcount: c_int,
        sendtype: c_int,
        recvbuf: *mut c_void,
        recvcounts: *const c_int,
        displs: *const c_int,
        recvtype: c_int,
        comm: c_int,
    ) -> c_int;
    fn MPI_Bcast(
        buffer: *mut c_void,
        count: c_int,
        datatype: c_int,
        root: c_int,
        comm: c_int,
    ) -> c_int;
    fn MPI_Barrier(comm: c_int) -> c_int;
    fn MPI_Comm_dup(comm: c_int, newcomm: *mut c_int) -> c_int;
    fn MPI_Comm_free(comm: *mut c_int) -> c_int;
    fn MPI_Comm_group(comm: c_int, group: *mut c_int) -> c_int;
    fn MPI_Group_size(group: c_int, size: *mut c_int) -> c_int;
    fn MPI_Group_rank(group: c_int, rank: *mut c_int) -> c_int;
    fn MPI_Group_free(group: *mut c_int) -> c_int;
    fn MPI_Start(request: *mut MpiRequest) -> c_int;
    fn MPI_Startall(count: c_int, requests: *mut MpiRequest) -> c_int;
    fn MPI_Wait(request: *mut MpiRequest, status: *mut c_void) -> c_int;
    fn MPI_Waitall(count: c_int, requests: *mut MpiRequest, statuses: *mut c_void) -> c_int;
    fn MPI_Request_free(request: *mut MpiRequest) -> c_int;
}

/// Stands for the C layer's `ferrompi_status`. The bench passes a null status and
/// never reads one; the signature check compares this type's name with the header's,
/// and the crate's own `FerrompiStatus` is not public.
#[repr(C)]
struct FerrompiStatus {
    _opaque: [u8; 0],
}

/// Stands for the C layer's `ferrompi_comm_info`; the signature check compares this
/// type's name with the header's. The bench passes `handle` to the shim arm as its
/// world communicator and checks `rank` and `size` against the library's.
#[repr(C)]
struct FerrompiComm {
    handle: i64,
    rank: i32,
    size: i32,
}

extern "C" {
    fn ferrompi_comm_world(out: *mut FerrompiComm) -> c_int;
    fn ferrompi_isend(
        buf: *const c_void,
        count: i64,
        datatype_tag: i32,
        dest: i32,
        tag: i32,
        comm: i64,
        request: *mut i64,
    ) -> c_int;
    fn ferrompi_irecv(
        buf: *mut c_void,
        count: i64,
        datatype_tag: i32,
        source: i32,
        tag: i32,
        comm: i64,
        request: *mut i64,
        recv_type: *mut i64,
    ) -> c_int;
    fn ferrompi_wait(request: *mut i64, recv_type: i64, status: *mut FerrompiStatus) -> c_int;
    fn ferrompi_waitall(
        count: i64,
        requests: *mut i64,
        done: *mut u8,
        failed_index: *mut i64,
    ) -> c_int;
}

/// The shim's own value, not an MPI handle: the `f64` datatype tag.
const SHIM_F64: i32 = 1;
/// `FERROMPI_HANDLE_NULL`: the receive datatype a send passes to `ferrompi_wait`.
const SHIM_NULL: i64 = -1;

/// MPICH's `MPI_STATUS_IGNORE` and `MPI_STATUSES_IGNORE` are both `(MPI_Status *)1`.
fn status_ignore() -> *mut c_void {
    std::ptr::without_provenance_mut(1)
}

/// Run `f` `iters` times, return ns/call.
#[inline(never)]
fn ns_per_call(iters: usize, mut f: impl FnMut()) -> f64 {
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    start.elapsed().as_nanos() as f64 / iters as f64
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// One `MPI_Iallreduce`+`MPI_Wait` round trip. A plain `fn`, not a closure, so the
/// A/A control case can run it from both arms without two closures capturing the
/// same buffer mutably.
fn direct_iallreduce(send: &[f64], recv: &mut [f64]) {
    let mut request: MpiRequest = 0;
    // SAFETY: send/recv outlive this call; MPI_Iallreduce issues the operation and
    // MPI_Wait blocks until it completes before this function returns.
    unsafe {
        MPI_Iallreduce(
            black_box(send.as_ptr()).cast(),
            black_box(recv.as_mut_ptr()).cast(),
            send.len() as c_int,
            MPI_DOUBLE,
            MPI_SUM,
            MPI_COMM_WORLD,
            &mut request,
        );
        MPI_Wait(&mut request, status_ignore());
    }
}

/// Alternate `direct` and `ferrompi` across `ROUNDS` rounds — direct then ferrompi
/// on even rounds, the reverse on odd rounds — after one warm-up round of each arm,
/// and print the per-arm median ns/call and their delta.
fn compare(name: &str, iters: usize, mut direct: impl FnMut(), mut ferrompi: impl FnMut()) {
    ns_per_call(iters / 4 + 1, &mut direct);
    ns_per_call(iters / 4 + 1, &mut ferrompi);

    let mut direct_ns = Vec::with_capacity(ROUNDS);
    let mut ferrompi_ns = Vec::with_capacity(ROUNDS);
    for round in 0..ROUNDS {
        if round % 2 == 0 {
            direct_ns.push(ns_per_call(iters, &mut direct));
            ferrompi_ns.push(ns_per_call(iters, &mut ferrompi));
        } else {
            ferrompi_ns.push(ns_per_call(iters, &mut ferrompi));
            direct_ns.push(ns_per_call(iters, &mut direct));
        }
    }

    let a = median(&mut direct_ns);
    let b = median(&mut ferrompi_ns);
    println!(
        "{name:<34} direct {a:>8.1} ns   ferrompi {b:>8.1} ns   delta {:>+7.1} ns",
        b - a
    );
}

/// Run `f` on `threads` scoped threads released together by a barrier; each worker
/// times its own `iters` calls and the result is the median of their ns/call. Worker
/// `i` of `0..threads` calls `f(i)`. A single thread runs on the caller as worker 0,
/// the one thread that may call MPI at `Funneled`.
fn ns_per_call_threads(threads: usize, iters: usize, f: &(impl Fn(usize) + Sync)) -> f64 {
    if threads == 1 {
        return ns_per_call(iters, || f(0));
    }
    let barrier = &Barrier::new(threads);
    let mut per_thread: Vec<f64> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|i| {
                s.spawn(move || {
                    barrier.wait();
                    ns_per_call(iters, || f(i))
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    median(&mut per_thread)
}

/// `compare` with each round run on `threads` threads (see `ns_per_call_threads`).
fn compare_threads(
    name: &str,
    threads: usize,
    iters: usize,
    direct: impl Fn(usize) + Sync,
    ferrompi: impl Fn(usize) + Sync,
) {
    ns_per_call_threads(threads, iters / 4 + 1, &direct);
    ns_per_call_threads(threads, iters / 4 + 1, &ferrompi);

    let mut direct_ns = Vec::with_capacity(ROUNDS);
    let mut ferrompi_ns = Vec::with_capacity(ROUNDS);
    for round in 0..ROUNDS {
        if round % 2 == 0 {
            direct_ns.push(ns_per_call_threads(threads, iters, &direct));
            ferrompi_ns.push(ns_per_call_threads(threads, iters, &ferrompi));
        } else {
            ferrompi_ns.push(ns_per_call_threads(threads, iters, &ferrompi));
            direct_ns.push(ns_per_call_threads(threads, iters, &direct));
        }
    }

    let a = median(&mut direct_ns);
    let b = median(&mut ferrompi_ns);
    println!(
        "{name:<34} direct {a:>8.1} ns   ferrompi {b:>8.1} ns   delta {:>+7.1} ns",
        b - a
    );
}

/// A case with no direct arm: the median over `ROUNDS` rounds of
/// `ns_per_call_threads`, after one warm-up round.
fn ferrompi_threads(name: &str, threads: usize, iters: usize, ferrompi: impl Fn(usize) + Sync) {
    ns_per_call_threads(threads, iters / 4 + 1, &ferrompi);
    let mut ns: Vec<f64> = (0..ROUNDS)
        .map(|_| ns_per_call_threads(threads, iters, &ferrompi))
        .collect();
    println!("{name:<34} ferrompi {:>8.1} ns", median(&mut ns));
}

/// One pass of each shim arm outside the timing: every return code is 0 and every
/// receive got what was sent. The timed closures ignore return codes, as the raw arm
/// does, so this is the only place a shim failure shows.
fn check_shim_arm(shim_world: i64) {
    let ok = |call: &str, rc: c_int| assert_eq!(rc, 0, "{call} returned {rc}");
    let send: [f64; BATCH] = std::array::from_fn(|i| (i + 1) as f64);
    let (mut recv1, mut recv8) = ([0.0f64], [0.0f64; BATCH]);
    let (sp, rp1, rp8) = (send.as_ptr(), recv1.as_mut_ptr(), recv8.as_mut_ptr());
    let status = std::ptr::null_mut();

    let (mut rreq, mut sreq, mut rtype) = (0i64, 0i64, 0i64);
    // SAFETY: sp/rp1 point into send/recv1, which outlive rreq/sreq; the two
    // ferrompi_wait calls complete both requests before the block ends.
    unsafe {
        let rc = ferrompi_irecv(
            rp1.cast(),
            1,
            SHIM_F64,
            0,
            0,
            shim_world,
            &mut rreq,
            &mut rtype,
        );
        ok("ferrompi_irecv", rc);
        let rc = ferrompi_isend(sp.cast(), 1, SHIM_F64, 0, 0, shim_world, &mut sreq);
        ok("ferrompi_isend", rc);
        ok("ferrompi_wait", ferrompi_wait(&mut rreq, rtype, status));
        ok("ferrompi_wait", ferrompi_wait(&mut sreq, SHIM_NULL, status));
    }
    assert_eq!(recv1[0], send[0], "isend+irecv+wait received {}", recv1[0]);

    let mut reqs = [0i64; 2 * BATCH];
    let (mut done, mut failed) = ([0u8; 2 * BATCH], -1i64);
    let mut rtypes = [0i64; BATCH];
    let n = reqs.len() as i64;
    let (rreqs, sreqs) = reqs.split_at_mut(BATCH);
    // SAFETY: sp/rp8 point into send/recv8, which outlive reqs; done and failed are
    // the sizes ferrompi_waitall writes; it completes every request this block posts
    // before the block ends.
    unsafe {
        for (i, (req, rtype)) in rreqs.iter_mut().zip(&mut rtypes).enumerate() {
            let buf = rp8.add(i).cast();
            let rc = ferrompi_irecv(buf, 1, SHIM_F64, 0, i as i32, shim_world, req, rtype);
            ok("ferrompi_irecv", rc);
        }
        for (i, req) in sreqs.iter_mut().enumerate() {
            let rc = ferrompi_isend(sp.add(i).cast(), 1, SHIM_F64, 0, i as i32, shim_world, req);
            ok("ferrompi_isend", rc);
        }
        let rc = ferrompi_waitall(n, reqs.as_mut_ptr(), done.as_mut_ptr(), &mut failed);
        ok("ferrompi_waitall", rc);
    }
    assert_eq!(recv8, send, "8x(isend+irecv)+waitall received {recv8:?}");
}

fn main() {
    let requested =
        std::env::var_os("FERROMPI_BENCH_LEVEL").map(|v| v.to_string_lossy().into_owned());
    let level = match requested.as_deref() {
        None | Some("funneled") => ThreadLevel::Funneled,
        Some("multiple") => ThreadLevel::Multiple,
        Some(other) => panic!("FERROMPI_BENCH_LEVEL must be funneled or multiple, got {other}"),
    };

    let mpi = Mpi::init_thread(level).unwrap();
    if mpi.thread_level() != level {
        println!("ffi_overhead: {level:?} not provided; skipped");
        return;
    }
    let world = mpi.world();

    assert_eq!(world.size(), 1, "ffi_overhead runs at one rank");

    let version = Mpi::library_version().unwrap();
    let line = version.lines().next().unwrap_or("").trim();
    println!("# {line}; level {level:?}; {ROUNDS} interleaved rounds per arm; median ns per call");

    // The raw arm's literals are MPICH's, and MPI 5 changes the handle values.
    let standard = Mpi::version().unwrap();
    let major = standard
        .split_once(' ')
        .and_then(|(_, rest)| rest.split('.').next())
        .and_then(|major| major.parse::<u32>().ok());
    let raw = line.starts_with("MPICH") && major.is_some_and(|major| major < 5);
    if !raw {
        println!(
            "ffi_overhead: the raw arm needs MPICH's handle values below MPI 5; raw cases skipped on {line}"
        );
    }

    if raw {
        // A/A direct iallreduce+wait: both arms run the direct code, on separate
        // buffers, to establish the noise floor the other cases are judged against.
        {
            let (send_a, mut recv_a) = ([1.0f64], [0.0f64]);
            let (send_b, mut recv_b) = ([1.0f64], [0.0f64]);
            compare(
                "A/A direct iallreduce+wait",
                20_000,
                || direct_iallreduce(&send_a, &mut recv_a),
                || direct_iallreduce(&send_b, &mut recv_b),
            );
        }

        // allreduce f64 sum: blocking MPI_Allreduce against world.allreduce.
        {
            let (send_d, mut recv_d) = ([1.0f64], [0.0f64]);
            let (send_f, mut recv_f) = ([1.0f64], [0.0f64]);
            compare(
                "allreduce f64 sum",
                20_000,
                || {
                    // SAFETY: send_d/recv_d are live, distinct one-element f64 buffers;
                    // the blocking MPI_Allreduce is done with them when it returns.
                    unsafe {
                        MPI_Allreduce(
                            black_box(send_d.as_ptr()).cast(),
                            black_box(recv_d.as_mut_ptr()).cast(),
                            1,
                            MPI_DOUBLE,
                            MPI_SUM,
                            MPI_COMM_WORLD,
                        );
                    }
                },
                || {
                    world
                        .allreduce(black_box(&send_f), black_box(&mut recv_f), ReduceOp::Sum)
                        .unwrap();
                },
            );
        }

        // allreduce u64 bor: blocking MPI_Allreduce with MPI_BOR on u64.
        {
            let (send_d, mut recv_d) = ([1u64], [0u64]);
            let (send_f, mut recv_f) = ([1u64], [0u64]);
            compare(
                "allreduce u64 bor",
                20_000,
                || {
                    // SAFETY: send_d/recv_d are live, distinct one-element u64 buffers;
                    // the blocking MPI_Allreduce is done with them when it returns.
                    unsafe {
                        MPI_Allreduce(
                            black_box(send_d.as_ptr()).cast(),
                            black_box(recv_d.as_mut_ptr()).cast(),
                            1,
                            MPI_UINT64_T,
                            MPI_BOR,
                            MPI_COMM_WORLD,
                        );
                    }
                },
                || {
                    world
                        .allreduce(
                            black_box(&send_f),
                            black_box(&mut recv_f),
                            ReduceOp::BitwiseOr,
                        )
                        .unwrap();
                },
            );
        }

        // allgatherv u8 x64: one rank contributes 64 bytes; counts/displs are
        // read-only and shared by both arms.
        {
            let send_d = [7u8; 64];
            let mut recv_d = [0u8; 64];
            let send_f = [7u8; 64];
            let mut recv_f = [0u8; 64];
            let (counts, displs) = ([64 as c_int], [0 as c_int]);
            compare(
                "allgatherv u8 x64",
                20_000,
                || {
                    // SAFETY: send_d/recv_d are live, distinct 64-byte buffers; counts and
                    // displs hold one entry for the one rank and outlive the call; the
                    // blocking MPI_Allgatherv is done with all four when it returns.
                    unsafe {
                        MPI_Allgatherv(
                            black_box(send_d.as_ptr()).cast(),
                            64,
                            MPI_UINT8_T,
                            black_box(recv_d.as_mut_ptr()).cast(),
                            counts.as_ptr(),
                            displs.as_ptr(),
                            MPI_UINT8_T,
                            MPI_COMM_WORLD,
                        );
                    }
                },
                || {
                    world
                        .allgatherv(black_box(&send_f), black_box(&mut recv_f), &counts, &displs)
                        .unwrap();
                },
            );
        }

        // broadcast f64: root 0 is the only rank.
        {
            let mut data_d = [1.0f64];
            let mut data_f = [1.0f64];
            compare(
                "broadcast f64",
                20_000,
                || {
                    // SAFETY: data_d is a live one-element f64 buffer; the blocking
                    // MPI_Bcast is done with it when it returns.
                    unsafe {
                        MPI_Bcast(
                            black_box(data_d.as_mut_ptr()).cast(),
                            1,
                            MPI_DOUBLE,
                            0,
                            MPI_COMM_WORLD,
                        );
                    }
                },
                || {
                    world.broadcast(black_box(&mut data_f), 0).unwrap();
                },
            );
        }

        // barrier: no buffers.
        compare(
            "barrier",
            20_000,
            || {
                // SAFETY: MPI_Barrier borrows no buffers; MPI_COMM_WORLD is valid while
                // `mpi` is alive.
                unsafe {
                    MPI_Barrier(MPI_COMM_WORLD);
                }
            },
            || {
                world.barrier().unwrap();
            },
        );

        // isend+irecv+wait: one self message each way.
        {
            let send_d = [1.0f64];
            let mut recv_d = [0.0f64];
            let direct = || {
                let mut rreq: MpiRequest = 0;
                let mut sreq: MpiRequest = 0;
                // SAFETY: send_d/recv_d outlive rreq/sreq; the two MPI_Wait calls below
                // complete both requests before this closure returns.
                unsafe {
                    MPI_Irecv(
                        black_box(recv_d.as_mut_ptr()).cast(),
                        1,
                        MPI_DOUBLE,
                        0,
                        0,
                        MPI_COMM_WORLD,
                        &mut rreq,
                    );
                    MPI_Isend(
                        black_box(send_d.as_ptr()).cast(),
                        1,
                        MPI_DOUBLE,
                        0,
                        0,
                        MPI_COMM_WORLD,
                        &mut sreq,
                    );
                    MPI_Wait(&mut rreq, status_ignore());
                    MPI_Wait(&mut sreq, status_ignore());
                }
            };

            let send_f = [1.0f64];
            let mut recv_f = [0.0f64];
            let ferrompi = || {
                ferrompi::scope(|s| {
                    let rreq = world.irecv(s, black_box(&mut recv_f), 0, 0).unwrap();
                    let sreq = world.isend(s, black_box(&send_f), 0, 0).unwrap();
                    rreq.wait().unwrap();
                    sreq.wait().unwrap();
                    Ok(())
                })
                .unwrap();
            };

            compare("isend+irecv+wait", 20_000, direct, ferrompi);
        }

        // 8x(isend+irecv)+waitall: 8 self messages each way, one batched wait.
        {
            let send_d = [1.0f64; BATCH];
            let mut recv_d = [0.0f64; BATCH];
            let direct = || {
                let mut reqs: [MpiRequest; 2 * BATCH] = [0; 2 * BATCH];
                let (rreqs, sreqs) = reqs.split_at_mut(BATCH);
                // SAFETY: send_d/recv_d outlive reqs; MPI_Waitall below completes every
                // request this loop posts before the closure returns.
                unsafe {
                    for (i, req) in rreqs.iter_mut().enumerate() {
                        MPI_Irecv(
                            recv_d.as_mut_ptr().add(i).cast(),
                            1,
                            MPI_DOUBLE,
                            0,
                            i as c_int,
                            MPI_COMM_WORLD,
                            req,
                        );
                    }
                    for (i, req) in sreqs.iter_mut().enumerate() {
                        MPI_Isend(
                            send_d.as_ptr().add(i).cast(),
                            1,
                            MPI_DOUBLE,
                            0,
                            i as c_int,
                            MPI_COMM_WORLD,
                            req,
                        );
                    }
                    MPI_Waitall(reqs.len() as c_int, reqs.as_mut_ptr(), status_ignore());
                }
            };

            let send_f = [1.0f64; BATCH];
            let mut recv_f = [0.0f64; BATCH];
            let ferrompi = || {
                ferrompi::scope(|s| {
                    let mut recv_chunks = recv_f.chunks_mut(1);
                    let mut send_chunks = send_f.chunks(1);
                    let mut reqs: [Request<'_>; 2 * BATCH] = std::array::from_fn(|i| {
                        if i < BATCH {
                            let x = recv_chunks.next().unwrap();
                            world.irecv(s, x, 0, i as i32).unwrap()
                        } else {
                            let x = send_chunks.next().unwrap();
                            world.isend(s, x, 0, (i - BATCH) as i32).unwrap()
                        }
                    });
                    Request::wait_all(&mut reqs).unwrap();
                    Ok(())
                })
                .unwrap();
            };

            compare("8x(isend+irecv)+waitall", 5_000, direct, ferrompi);
        }

        // iallreduce+wait: direct_iallreduce against the ferrompi wrapper.
        {
            let (send_d, mut recv_d) = ([1.0f64], [0.0f64]);
            let (send_f, mut recv_f) = ([1.0f64], [0.0f64]);
            compare(
                "iallreduce+wait",
                20_000,
                || direct_iallreduce(&send_d, &mut recv_d),
                || {
                    ferrompi::scope(|s| {
                        world
                            .iallreduce(
                                s,
                                black_box(&send_f),
                                black_box(&mut recv_f),
                                ReduceOp::Sum,
                            )?
                            .wait()?;
                        Ok(())
                    })
                    .unwrap();
                },
            );
        }

        // persistent start+wait: one receive/send pair to self, initialized once.
        {
            let mut recv_d = [0.0f64];
            let send_d = [1.0f64];
            let mut rreq_d: MpiRequest = 0;
            let mut sreq_d: MpiRequest = 0;
            // SAFETY: recv_d/send_d outlive rreq_d/sreq_d; both persistent requests are
            // freed with MPI_Request_free below before recv_d/send_d go out of scope.
            unsafe {
                MPI_Recv_init(
                    black_box(recv_d.as_mut_ptr()).cast(),
                    1,
                    MPI_DOUBLE,
                    0,
                    0,
                    MPI_COMM_WORLD,
                    &mut rreq_d,
                );
                MPI_Send_init(
                    black_box(send_d.as_ptr()).cast(),
                    1,
                    MPI_DOUBLE,
                    0,
                    0,
                    MPI_COMM_WORLD,
                    &mut sreq_d,
                );
            }

            let mut recv_preq = world.recv_init(vec![0.0f64], 0, 0).unwrap();
            let mut send_preq = world.send_init(vec![1.0f64], 0, 0).unwrap();

            compare(
                "persistent start+wait",
                20_000,
                || {
                    // SAFETY: rreq_d/sreq_d name the persistent requests initialized
                    // above; the two MPI_Wait calls complete both before this closure
                    // returns, and recv_d/send_d stay alive and untouched meanwhile.
                    unsafe {
                        MPI_Start(&mut rreq_d);
                        MPI_Start(&mut sreq_d);
                        MPI_Wait(&mut rreq_d, status_ignore());
                        MPI_Wait(&mut sreq_d, status_ignore());
                    }
                },
                || {
                    recv_preq.start().unwrap();
                    send_preq.start().unwrap();
                    recv_preq.wait().unwrap();
                    send_preq.wait().unwrap();
                },
            );

            // SAFETY: rreq_d/sreq_d are inactive after the last MPI_Wait above;
            // MPI_Request_free releases both handles while recv_d/send_d are still in
            // scope, before the ferrompi PersistentRequests are dropped below.
            unsafe {
                MPI_Request_free(&mut rreq_d);
                MPI_Request_free(&mut sreq_d);
            }
        }

        // 8x persistent start_all+wait_all: 8 receive/send pairs to self.
        {
            let mut recv_d = [0.0f64; BATCH];
            let send_d = [1.0f64; BATCH];
            let mut reqs_d: [MpiRequest; 2 * BATCH] = [0; 2 * BATCH];
            {
                let (rreqs, sreqs) = reqs_d.split_at_mut(BATCH);
                // SAFETY: recv_d/send_d outlive reqs_d; every persistent handle this
                // loop creates is freed with MPI_Request_free below before recv_d/send_d
                // go out of scope.
                unsafe {
                    for (i, req) in rreqs.iter_mut().enumerate() {
                        MPI_Recv_init(
                            recv_d.as_mut_ptr().add(i).cast(),
                            1,
                            MPI_DOUBLE,
                            0,
                            i as c_int,
                            MPI_COMM_WORLD,
                            req,
                        );
                    }
                    for (i, req) in sreqs.iter_mut().enumerate() {
                        MPI_Send_init(
                            send_d.as_ptr().add(i).cast(),
                            1,
                            MPI_DOUBLE,
                            0,
                            i as c_int,
                            MPI_COMM_WORLD,
                            req,
                        );
                    }
                }
            }

            let mut preqs_f: Vec<PersistentRequest<f64>> = Vec::with_capacity(2 * BATCH);
            for i in 0..BATCH {
                preqs_f.push(world.recv_init(vec![0.0f64], 0, i as i32).unwrap());
            }
            for i in 0..BATCH {
                preqs_f.push(world.send_init(vec![1.0f64], 0, i as i32).unwrap());
            }

            compare(
                "8x persistent start_all+wait_all",
                5_000,
                || {
                    // SAFETY: reqs_d names the persistent requests initialized above;
                    // MPI_Waitall below completes every one of them before this closure
                    // returns.
                    unsafe {
                        MPI_Startall(reqs_d.len() as c_int, reqs_d.as_mut_ptr());
                        MPI_Waitall(reqs_d.len() as c_int, reqs_d.as_mut_ptr(), status_ignore());
                    }
                },
                || {
                    PersistentRequest::start_all(&mut preqs_f).unwrap();
                    PersistentRequest::wait_all(&mut preqs_f).unwrap();
                },
            );

            // SAFETY: every entry in reqs_d is inactive after the last MPI_Waitall
            // above; MPI_Request_free releases each persistent handle while
            // recv_d/send_d are still in scope, before the ferrompi PersistentRequests
            // are dropped below.
            unsafe {
                for req in &mut reqs_d {
                    MPI_Request_free(req);
                }
            }
        }

        // group size / group rank: local group queries with no peer. One shared
        // ferrompi Group; the direct arm's handle is copied into each closure. T>1 runs
        // only at Multiple: at Funneled a non-init thread gets ThreadLevelViolation.
        {
            let mut g: c_int = 0;
            // SAFETY: MPI_COMM_WORLD is valid while `mpi` is alive; g is an exclusive
            // output.
            unsafe {
                MPI_Comm_group(MPI_COMM_WORLD, &mut g);
            }
            let group = world.group().unwrap();

            let size_direct = move |_| {
                let mut n: c_int = 0;
                // SAFETY: g names the group created above, freed only after the last
                // case; n is an exclusive output.
                unsafe {
                    MPI_Group_size(g, &mut n);
                }
                black_box(n);
            };
            let size_ferrompi = |_| {
                black_box(group.size().unwrap());
            };
            let rank_direct = move |_| {
                let mut r: c_int = 0;
                // SAFETY: g names the group created above, freed only after the last
                // case; r is an exclusive output.
                unsafe {
                    MPI_Group_rank(g, &mut r);
                }
                black_box(r);
            };
            let rank_ferrompi = |_| {
                black_box(group.rank().unwrap());
            };

            compare_threads("group size T=1", 1, 20_000, size_direct, size_ferrompi);
            compare_threads("group rank T=1", 1, 20_000, rank_direct, rank_ferrompi);
            if level == ThreadLevel::Multiple {
                compare_threads("group size T=4", 4, 20_000, size_direct, size_ferrompi);
                compare_threads("group size T=8", 8, 20_000, size_direct, size_ferrompi);
                compare_threads("group rank T=4", 4, 20_000, rank_direct, rank_ferrompi);
                compare_threads("group rank T=8", 8, 20_000, rank_direct, rank_ferrompi);
            }

            // SAFETY: g is a live group handle and every thread that used it has been
            // joined.
            unsafe {
                MPI_Group_free(&mut g);
            }
        }
    }

    // scope empty: a scope that holds no request, so the cost is the scope's own
    // open and close; there is no direct arm. T=8 runs only at Multiple.
    {
        let empty = |_| {
            ferrompi::scope(|_| Ok(())).unwrap();
        };
        ferrompi_threads("scope empty T=1", 1, 200_000, empty);
        if level == ThreadLevel::Multiple {
            ferrompi_threads("scope empty T=8", 8, 200_000, empty);
        }
    }

    // The request cases with a shim arm. The raw and Rust arms repeat the arms of the
    // isend+irecv and 8x cases above on buffers of their own; the shim arm is checked
    // once first, and its timed closures ignore return codes.
    let mut info = FerrompiComm {
        handle: 0,
        rank: -1,
        size: -1,
    };
    // SAFETY: `info` is a local out-parameter that `ferrompi_comm_world` writes whole
    // on success; MPI is initialized and this is the thread that initialized it.
    let rc = unsafe { ferrompi_comm_world(&mut info) };
    assert_eq!(rc, 0, "ferrompi_comm_world returned {rc}");
    assert_eq!(
        (info.rank, info.size),
        (world.rank(), world.size()),
        "ferrompi_comm_world disagrees with the world communicator"
    );
    let shim_world = info.handle;
    check_shim_arm(shim_world);
    {
        let (send_r, mut recv_r) = ([1.0f64], [0.0f64]);
        let (sp_r, rp_r) = (send_r.as_ptr(), recv_r.as_mut_ptr());
        let raw1 = move || {
            let (mut rreq, mut sreq): (MpiRequest, MpiRequest) = (0, 0);
            let (rbuf, sbuf) = (black_box(rp_r).cast(), black_box(sp_r).cast());
            // SAFETY: sp_r/rp_r point into send_r/recv_r, which outlive this closure;
            // the two MPI_Wait calls below complete both requests before it returns.
            unsafe {
                MPI_Irecv(rbuf, 1, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, &mut rreq);
                MPI_Isend(sbuf, 1, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, &mut sreq);
                MPI_Wait(&mut rreq, status_ignore());
                MPI_Wait(&mut sreq, status_ignore());
            }
        };

        let (send_s, mut recv_s) = ([1.0f64], [0.0f64]);
        let (sp_s, rp_s) = (send_s.as_ptr(), recv_s.as_mut_ptr());
        let shim1 = move || {
            let (mut rreq, mut sreq, mut rtype) = (0i64, 0i64, 0i64);
            let (rbuf, sbuf) = (black_box(rp_s).cast(), black_box(sp_s).cast());
            // SAFETY: sp_s/rp_s point into send_s/recv_s, which outlive this closure; each wait
            // completes its request and nulls its handle. The null status skips the status fill
            // Request::wait pays; it stays so the arm compares with the frozen reference builds.
            unsafe {
                ferrompi_irecv(rbuf, 1, SHIM_F64, 0, 0, shim_world, &mut rreq, &mut rtype);
                ferrompi_isend(sbuf, 1, SHIM_F64, 0, 0, shim_world, &mut sreq);
                ferrompi_wait(&mut rreq, rtype, std::ptr::null_mut());
                ferrompi_wait(&mut sreq, SHIM_NULL, std::ptr::null_mut());
            }
        };

        let send_f = [1.0f64];
        let mut recv_f = [0.0f64];
        let rust1 = || {
            ferrompi::scope(|s| {
                let rreq = world.irecv(s, black_box(&mut recv_f), 0, 0).unwrap();
                let sreq = world.isend(s, black_box(&send_f), 0, 0).unwrap();
                rreq.wait().unwrap();
                sreq.wait().unwrap();
                Ok(())
            })
            .unwrap();
        };

        let (send_r8, mut recv_r8) = ([1.0f64; BATCH], [0.0f64; BATCH]);
        let (sp_r8, rp_r8) = (send_r8.as_ptr(), recv_r8.as_mut_ptr());
        let raw8 = move || {
            let mut reqs: [MpiRequest; 2 * BATCH] = [0; 2 * BATCH];
            let (rreqs, sreqs) = reqs.split_at_mut(BATCH);
            // SAFETY: sp_r8/rp_r8 point into send_r8/recv_r8, which outlive this
            // closure; MPI_Waitall below completes every request this loop posts
            // before it returns.
            unsafe {
                for (i, req) in rreqs.iter_mut().enumerate() {
                    let buf = rp_r8.add(i).cast();
                    MPI_Irecv(buf, 1, MPI_DOUBLE, 0, i as c_int, MPI_COMM_WORLD, req);
                }
                for (i, req) in sreqs.iter_mut().enumerate() {
                    let buf = sp_r8.add(i).cast();
                    MPI_Isend(buf, 1, MPI_DOUBLE, 0, i as c_int, MPI_COMM_WORLD, req);
                }
                MPI_Waitall(reqs.len() as c_int, reqs.as_mut_ptr(), status_ignore());
            }
        };

        let (send_s8, mut recv_s8) = ([1.0f64; BATCH], [0.0f64; BATCH]);
        let (sp_s8, rp_s8) = (send_s8.as_ptr(), recv_s8.as_mut_ptr());
        let shim8 = move || {
            let mut reqs = [0i64; 2 * BATCH];
            let mut rtypes = [0i64; BATCH];
            let (mut done, mut failed) = ([0u8; 2 * BATCH], -1i64);
            let n = reqs.len() as i64;
            let (rreqs, sreqs) = reqs.split_at_mut(BATCH);
            // SAFETY: sp_s8/rp_s8 point into send_s8/recv_s8, which outlive this
            // closure; done and failed are the sizes ferrompi_waitall writes; it
            // completes every request this loop posts before the closure returns,
            // and writes back the null handle, so nothing frees them again.
            unsafe {
                for (i, (req, rtype)) in rreqs.iter_mut().zip(&mut rtypes).enumerate() {
                    let buf = rp_s8.add(i).cast();
                    ferrompi_irecv(buf, 1, SHIM_F64, 0, i as i32, shim_world, req, rtype);
                }
                for (i, req) in sreqs.iter_mut().enumerate() {
                    let buf = sp_s8.add(i).cast();
                    ferrompi_isend(buf, 1, SHIM_F64, 0, i as i32, shim_world, req);
                }
                ferrompi_waitall(n, reqs.as_mut_ptr(), done.as_mut_ptr(), &mut failed);
            }
        };

        let send_f8 = [1.0f64; BATCH];
        let mut recv_f8 = [0.0f64; BATCH];
        let rust8 = || {
            ferrompi::scope(|s| {
                let mut recv_chunks = recv_f8.chunks_mut(1);
                let mut send_chunks = send_f8.chunks(1);
                let mut reqs: [Request<'_>; 2 * BATCH] = std::array::from_fn(|i| {
                    if i < BATCH {
                        let x = recv_chunks.next().unwrap();
                        world.irecv(s, x, 0, i as i32).unwrap()
                    } else {
                        let x = send_chunks.next().unwrap();
                        world.isend(s, x, 0, (i - BATCH) as i32).unwrap()
                    }
                });
                Request::wait_all(&mut reqs).unwrap();
                Ok(())
            })
            .unwrap();
        };

        if raw {
            compare("shim isend+irecv+wait", 20_000, raw1, shim1);
            compare("shim 8x(isend+irecv)+waitall", 5_000, raw8, shim8);
        }
        compare("rust/shim isend+irecv+wait", 20_000, shim1, rust1);
        compare("rust/shim 8x(isend+irecv)+waitall", 5_000, shim8, rust8);
    }

    // 8x(isend+irecv)+waitall on 8 threads, each on its own duplicated communicator,
    // so the 8 workers never share a communicator. It has a raw arm, so it runs only
    // where the raw arm does, and only at Multiple.
    if raw && level == ThreadLevel::Multiple {
        const THREADS: usize = 8;
        let mut raw_comms = [0 as c_int; THREADS];
        for comm in &mut raw_comms {
            // SAFETY: MPI_COMM_WORLD is valid while `mpi` is alive; comm is an exclusive
            // output.
            let rc = unsafe { MPI_Comm_dup(MPI_COMM_WORLD, comm) };
            assert_eq!(rc, 0, "MPI_Comm_dup returned {rc}");
        }
        let rust_comms: Vec<_> = (0..THREADS)
            .map(|_| world.duplicate().expect("world.duplicate"))
            .collect();

        let direct = |worker: usize| {
            let comm = raw_comms[worker];
            let send = [1.0f64; BATCH];
            let mut recv = [0.0f64; BATCH];
            let mut reqs: [MpiRequest; 2 * BATCH] = [0; 2 * BATCH];
            let (rreqs, sreqs) = reqs.split_at_mut(BATCH);
            // SAFETY: send/recv/reqs are this call's own stack arrays; MPI_Waitall below
            // completes every request this loop posts before the closure returns.
            unsafe {
                for (i, req) in rreqs.iter_mut().enumerate() {
                    let buf = recv.as_mut_ptr().add(i).cast();
                    MPI_Irecv(buf, 1, MPI_DOUBLE, 0, i as c_int, comm, req);
                }
                for (i, req) in sreqs.iter_mut().enumerate() {
                    let buf = send.as_ptr().add(i).cast();
                    MPI_Isend(buf, 1, MPI_DOUBLE, 0, i as c_int, comm, req);
                }
                MPI_Waitall(reqs.len() as c_int, reqs.as_mut_ptr(), status_ignore());
            }
        };

        let ferrompi = |worker: usize| {
            let comm = &rust_comms[worker];
            let send = [1.0f64; BATCH];
            let mut recv = [0.0f64; BATCH];
            ferrompi::scope(|s| {
                let mut recv_chunks = recv.chunks_mut(1);
                let mut send_chunks = send.chunks(1);
                let mut reqs: [Request<'_>; 2 * BATCH] = std::array::from_fn(|i| {
                    if i < BATCH {
                        let x = recv_chunks.next().unwrap();
                        comm.irecv(s, x, 0, i as i32).unwrap()
                    } else {
                        let x = send_chunks.next().unwrap();
                        comm.isend(s, x, 0, (i - BATCH) as i32).unwrap()
                    }
                });
                Request::wait_all(&mut reqs).unwrap();
                Ok(())
            })
            .unwrap();
        };

        compare_threads(
            "8x(isend+irecv)+waitall T=8",
            THREADS,
            5_000,
            direct,
            ferrompi,
        );

        for comm in &mut raw_comms {
            // SAFETY: comm is a live communicator created above, and compare_threads has
            // returned, so every thread that used it has been joined.
            unsafe {
                MPI_Comm_free(comm);
            }
        }
        drop(rust_comms);
    }
}
