//! Integration test for concurrent communicator creation under
//! MPI_THREAD_MULTIPLE.
//!
//! Spawns 4 std::thread workers on a single MPI rank; each thread calls
//! `world.duplicate()` 50 times and collects all 50 live Communicator objects
//! before appending them to a shared list.  Each `duplicate()` is one
//! concurrent `MPI_Comm_dup` through the shim, and each communicator is a
//! value held by its owner, so the threads share no communicator state in the C
//! layer.  All 200 communicators are kept alive until every thread has
//! finished creating them, so they are all live at once when we count them.
//! That every live duplicate has its own handle is checked by the
//! `checks_that_need_mpi` unit test in `src/lib.rs`, which can read the
//! handles.
//!
//! With 4 threads × 50 duplications = 200 concurrent `MPI_Comm_dup` calls, this
//! example races them.  The communicators are freed one after another, on the
//! main thread, when `comms` drops at the end of `main`.
//!
//! Run with: mpiexec -n 1 ./target/debug/examples/test_comm_concurrency
//!
//! TSan manual verification (pre-release step, not CI-gated because libmpi
//! internals trigger false positives):
//!   RUSTFLAGS="-Zsanitizer=thread" CFLAGS="-fsanitize=thread" \
//!   cargo +nightly build --target x86_64-unknown-linux-gnu --examples && \
//!   mpiexec -n 1 \
//!     ./target/x86_64-unknown-linux-gnu/debug/examples/test_comm_concurrency
//! Expected result: no TSan diagnostics from ferrompi C code; any reports
//! from libmpi internals are known benign.
// mpi-test: np=1

use ferrompi::{Communicator, Mpi, ThreadLevel};
use std::sync::{Arc, Mutex};

mod common;

const NUM_THREADS: usize = 4;
const DUPS_PER_THREAD: usize = 50;
const TOTAL_HANDLES: usize = NUM_THREADS * DUPS_PER_THREAD;

fn main() {
    let mpi = Mpi::init_thread(ThreadLevel::Multiple).expect("MPI init failed");
    let world = mpi.world();

    // If the MPI library cannot provide MPI_THREAD_MULTIPLE, skip gracefully.
    // Some builds (e.g. certain Cray MPT configurations) deliberately refuse it.
    if mpi.thread_level() < ThreadLevel::Multiple {
        common::skip(
            &world,
            &format!(
                "MPI provided {:?}, MPI_THREAD_MULTIPLE required; skipping test",
                mpi.thread_level()
            ),
        );
        return;
    }

    // Shared collection: each thread appends its Communicators (still live) so
    // all 200 are simultaneously live when we count them.
    let comms: Arc<Mutex<Vec<Communicator>>> =
        Arc::new(Mutex::new(Vec::with_capacity(TOTAL_HANDLES)));

    // std::thread::scope borrows `world` and `comms` for all workers.
    std::thread::scope(|s| {
        for _thread_id in 0..NUM_THREADS {
            let comms_ref = Arc::clone(&comms);
            let world_ref = &world;

            s.spawn(move || {
                // Create all 50 communicators before touching the shared vec so
                // that threads race in MPI_Comm_dup for as long as possible.
                let mut local: Vec<Communicator> = Vec::with_capacity(DUPS_PER_THREAD);
                for _ in 0..DUPS_PER_THREAD {
                    let dup = world_ref
                        .duplicate()
                        .expect("world.duplicate() must not fail");
                    local.push(dup);
                }
                // Transfer all live communicators to the shared collection.
                // The Mutex acquisition happens only once per thread, after all
                // duplications are done, keeping the duplicate loop lock-free.
                comms_ref.lock().expect("mutex poisoned").extend(local);
            });
        }
        // All threads join here (scope exit).  All 200 Communicators are now
        // alive inside `comms`.
    });

    // Check that all 200 communicators are simultaneously live.
    let collected = comms.lock().expect("mutex poisoned");
    assert_eq!(
        collected.len(),
        TOTAL_HANDLES,
        "expected {TOTAL_HANDLES} communicators, got {}",
        collected.len()
    );

    // A duplicate has the rank and size of the communicator it copies, and a
    // rank inside it.
    for dup in collected.iter() {
        assert!(
            (0..dup.size()).contains(&dup.rank()),
            "duplicate rank {} is outside 0..{}",
            dup.rank(),
            dup.size()
        );
        assert_eq!(
            (dup.rank(), dup.size()),
            (world.rank(), world.size()),
            "a duplicate must keep the rank and size of its parent"
        );
    }

    // Release the lock. The communicators are freed when `comms` drops at the
    // end of `main`.
    drop(collected);

    println!("OK: communicator concurrency test passed ({TOTAL_HANDLES} communicators)");
}
