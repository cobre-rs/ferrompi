//! Integration test for `CustomDatatype::resized`.
//!
//! Exercises:
//! 1. `resized(0, 16)` of a `{ f64, i32 }` struct type returns `Ok`.
//! 2. The original struct type remains valid (not consumed) after the resize:
//!    a second `resized(0, 16)` returns `Ok` while the first resized type is
//!    alive.
//! 4. `resized(0, -1)`, a negative extent, returns `Ok`.
//!
//! Each datatype drops at the end of its test, freeing the MPI handle.
//!
//! All assertions are protected by a sentinel allreduce(Min) before any
//! `process::exit` call so that no rank exits while others are still inside MPI.
//!
//! Run with: mpiexec -n 2 ./target/debug/examples/test_custom_dt_resized
// mpi-test: np=2

use ferrompi::{CustomDatatype, Mpi, ReduceOp, StructField};

mod common;

fn main() {
    let mpi = Mpi::init().expect("MPI init failed");
    let world = mpi.world();
    let rank = world.rank();

    // local_ok tracks whether this rank passed all its assertions.
    let mut local_ok: bool = true;

    // Build the base struct type used by tests 1, 2 and 4.
    // Models `{ f64, i32 }`: 8-byte f64 at offset 0, i32 at offset 8.
    let s = match CustomDatatype::create_struct(&[
        StructField::new::<f64>(1, 0),
        StructField::new::<i32>(1, 8),
    ]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("rank {rank}: FAIL — create_struct({{f64,i32}}) returned Err: {e}");
            // Propagate failure to all ranks via the sentinel allreduce before
            // exiting so no rank is left waiting inside MPI.
            let _ = world.allreduce_scalar(0_i32, ReduceOp::Min);
            std::process::exit(1);
        }
    };

    // ========================================================================
    // Test 1: resized(0, 16) returns Ok
    // ========================================================================
    {
        match s.resized(0, 16) {
            Ok(_first) => {
                // ============================================================
                // Test 2: with the first resized type alive, a second
                //         resized(0, 16) is Ok too: the original `s` was not
                //         consumed
                // ============================================================
                if let Err(e) = s.resized(0, 16) {
                    eprintln!("rank {rank}: FAIL Test 2 — second resized(0, 16) returned Err: {e}");
                    local_ok = false;
                }
                // Both resized types drop here, freeing their MPI handles
            }
            Err(e) => {
                eprintln!("rank {rank}: FAIL Test 1 — resized(0, 16) returned Err: {e}");
                local_ok = false;
            }
        }
        // One check covers Tests 1 and 2: Test 2 runs inside Test 1's Ok arm.
        common::check(&world, local_ok, "test_custom_dt_resized: Test 1");
        if rank == 0 {
            println!("PASS: Test 1 — resized(0, 16) returned Ok");
            println!("PASS: Test 2 — original still usable after resize");
        }
    }

    // ========================================================================
    // Test 4: resized(0, -1) returns Ok.
    //
    // MPICH 4.2.3 accepts a negative extent.
    // ========================================================================
    {
        if let Err(e) = s.resized(0, -1) {
            eprintln!("rank {rank}: FAIL Test 4 — resized(0, -1) returned Err: {e}");
            local_ok = false;
        }
        common::check(&world, local_ok, "test_custom_dt_resized: Test 4");
        if rank == 0 {
            println!("PASS: Test 4 — resized(0, -1) returned Ok");
        }
    }
}
