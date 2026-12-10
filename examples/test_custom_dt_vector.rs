//! Integration test for `CustomDatatype::vector`.
//!
//! Exercises:
//! 1. `vector::<f64>(3, 2, 5)` returns `Ok`.
//! 2. `vector::<f64>(0, 2, 5)` returns `Ok`: MPI defines the count as a
//!    non-negative integer, so zero is valid.
//! 4. `vector::<f64>(3, 0, 5)` returns `Ok`: a blocklength of 0 gives a type
//!    with empty blocks.
//!
//! Each datatype drops at the end of its test, freeing the MPI handle.
//!
//! All assertions are protected by a sentinel allreduce(Min) before any
//! `process::exit` call so that no rank exits while others are still inside MPI.
//!
//! Run with: mpiexec -n 2 ./target/debug/examples/test_custom_dt_vector
// mpi-test: np=2

use ferrompi::{CustomDatatype, Mpi};

mod common;

fn main() {
    let mpi = Mpi::init().expect("MPI init failed");
    let world = mpi.world();
    let rank = world.rank();

    // local_ok tracks whether this rank passed all its assertions.
    let mut local_ok = true;

    // ========================================================================
    // Test 1: vector::<f64>(3, 2, 5) returns Ok
    // ========================================================================
    {
        if let Err(e) = CustomDatatype::vector::<f64>(3, 2, 5) {
            eprintln!("rank {rank}: FAIL Test 1 — vector::<f64>(3, 2, 5) returned Err: {e}");
            local_ok = false;
        }
        common::check(&world, local_ok, "test_custom_dt_vector: Test 1");
        if rank == 0 {
            println!("PASS: Test 1 — vector::<f64>(3, 2, 5) returned Ok");
        }
    }

    // ========================================================================
    // Test 2: vector::<f64>(0, 2, 5) returns Ok.
    //
    // MPI defines the count as a non-negative integer, so zero is valid, and
    // MPICH 4.2.3 returns Ok for it.
    // ========================================================================
    {
        if let Err(e) = CustomDatatype::vector::<f64>(0, 2, 5) {
            eprintln!("rank {rank}: FAIL Test 2 — vector::<f64>(0, 2, 5) returned Err: {e}");
            local_ok = false;
        }
        common::check(&world, local_ok, "test_custom_dt_vector: Test 2");
        if rank == 0 {
            println!("PASS: Test 2 — vector::<f64>(0, 2, 5) returned Ok");
        }
    }

    // ========================================================================
    // Test 4: vector with blocklength=0 is accepted (produces an empty-block type)
    // ========================================================================
    {
        if let Err(e) = CustomDatatype::vector::<f64>(3, 0, 5) {
            eprintln!("rank {rank}: FAIL Test 4 — vector::<f64>(3, 0, 5) returned Err: {e}");
            local_ok = false;
        }
        common::check(&world, local_ok, "test_custom_dt_vector: Test 4");
        if rank == 0 {
            println!("PASS: Test 4 — vector::<f64>(3, 0, 5) accepted");
        }
    }
}
