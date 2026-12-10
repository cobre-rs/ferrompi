//! Integration test for `CustomDatatype::contiguous`.
//!
//! Exercises:
//! 1. `contiguous::<f64>(10)` returns `Ok`.
//! 2. `contiguous::<f64>(0)` returns `Ok`: MPI defines the count as a
//!    non-negative integer, so zero is valid.
//! 4. `contiguous::<T>(4)` returns `Ok` for each primitive base type, and the
//!    datatypes drop cleanly.
//!
//! Each datatype drops at the end of its test, freeing the MPI handle.
//!
//! All assertions are protected by a sentinel allreduce(Min) before any
//! `process::exit` call so that no rank exits while others are still inside MPI.
//!
//! Run with: mpiexec -n 2 ./target/debug/examples/test_custom_dt_contiguous
// mpi-test: np=2

use ferrompi::{CustomDatatype, Mpi, MpiDatatype};

mod common;

/// Builds `contiguous::<T>(4)` and drops it; reports a failure on this rank.
fn builds<T: MpiDatatype>(rank: i32, name: &str) -> bool {
    match CustomDatatype::contiguous::<T>(4) {
        Ok(_) => true,
        Err(e) => {
            eprintln!("rank {rank}: FAIL Test 4 — contiguous::<{name}>(4) failed: {e}");
            false
        }
    }
}

fn main() {
    let mpi = Mpi::init().expect("MPI init failed");
    let world = mpi.world();
    let rank = world.rank();

    // local_ok tracks whether this rank passed all its assertions.
    let mut local_ok = true;

    // ========================================================================
    // Test 1: contiguous::<f64>(10) returns Ok
    // ========================================================================
    {
        if let Err(e) = CustomDatatype::contiguous::<f64>(10) {
            eprintln!("rank {rank}: FAIL Test 1 — contiguous::<f64>(10) returned Err: {e}");
            local_ok = false;
        }
        common::check(&world, local_ok, "test_custom_dt_contiguous: Test 1");
        if rank == 0 {
            println!("PASS: Test 1 — contiguous::<f64>(10) returned Ok");
        }
    }

    // ========================================================================
    // Test 2: contiguous::<f64>(0) returns Ok.
    //
    // MPI defines the count as a non-negative integer, so zero is valid, and
    // MPICH 4.2.3 returns Ok for it.
    // ========================================================================
    {
        if let Err(e) = CustomDatatype::contiguous::<f64>(0) {
            eprintln!("rank {rank}: FAIL Test 2 — contiguous::<f64>(0) returned Err: {e}");
            local_ok = false;
        }
        common::check(&world, local_ok, "test_custom_dt_contiguous: Test 2");
        if rank == 0 {
            println!("PASS: Test 2 — contiguous::<f64>(0) returned Ok");
        }
    }

    // ========================================================================
    // Test 4: Multiple CustomDatatype instances all drop cleanly
    // ========================================================================
    {
        local_ok &= [
            builds::<f32>(rank, "f32"),
            builds::<f64>(rank, "f64"),
            builds::<i32>(rank, "i32"),
            builds::<i64>(rank, "i64"),
            builds::<u8>(rank, "u8"),
            builds::<u32>(rank, "u32"),
            builds::<u64>(rank, "u64"),
        ]
        .iter()
        .all(|&built| built);
        common::check(&world, local_ok, "test_custom_dt_contiguous: Test 4");
        if rank == 0 {
            println!("PASS: Test 4 — all primitive base types construct and drop cleanly");
        }
    }
}
