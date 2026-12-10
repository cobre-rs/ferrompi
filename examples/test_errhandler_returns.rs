//! Integration test for MPI_ERRORS_RETURN error handler installation.
//!
//! Verifies that MPI errors on COMM_WORLD, derived communicators, and
//! MPI_COMM_SELF (the handler MPI uses for errors not associated with any
//! communicator, such as group construction) return as `Err` carrying the
//! exact error class of the MPI library the test ran on, rather than
//! aborting the process via the default `MPI_ERRORS_ARE_FATAL` handler.
//!
//! Run with: mpiexec -n 4 ./target/debug/examples/test_errhandler_returns
// mpi-test: np=2..

use ferrompi::{Communicator, Error, Mpi, MpiErrorClass, ReduceOp};

mod common;

/// Returns `true` only if `result` is `Err(Error::Mpi { class, .. })` with
/// `class == expected`; otherwise prints the expected and actual outcome.
fn expect_class<T>(result: Result<T, Error>, expected: MpiErrorClass) -> bool {
    match result {
        Err(Error::Mpi { class, .. }) if class == expected => true,
        Err(e) => {
            println!("expected class {expected:?}, got error: {e:?}");
            false
        }
        Ok(_) => {
            println!("expected class {expected:?}, got Ok");
            false
        }
    }
}

/// Runs `common::check`, then prints `PASS: {name}` from rank 0. Shared by
/// every test block below, each of which otherwise repeats this same
/// check-then-announce sequence.
fn report(world: &Communicator, rank: i32, ok: bool, name: &str) {
    common::check(world, ok, name);
    if rank == 0 {
        println!("PASS: {name}");
    }
}

fn main() {
    let mpi = Mpi::init().expect("MPI init failed");
    let world = mpi.world();
    let rank = world.rank();
    let size = world.size();

    assert!(
        size >= 2,
        "test_errhandler_returns requires at least 2 processes, got {size}"
    );

    // ========================================================================
    // Test 1: broadcast with invalid root returns Err(class: Root)
    // ========================================================================
    {
        let mut data = vec![0.0f64; 10];
        let ok = expect_class(world.broadcast(&mut data, 999), MpiErrorClass::Root);
        report(&world, rank, ok, "broadcast root=999 -> Root");
    }

    // ========================================================================
    // Test 2: send with dest = size() (out-of-range rank) returns
    //         Err(class: Rank)
    //
    // A local check (detectable before any network I/O), so only rank 0
    // issues the send; every rank still verifies through common::check.
    // ========================================================================
    {
        let ok = if rank == 0 {
            let data = vec![1.0f64; 4];
            expect_class(world.send(&data, size, 0), MpiErrorClass::Rank)
        } else {
            true
        };
        report(&world, rank, ok, "send dest=size -> Rank");
    }

    // ========================================================================
    // Test 3: errors on a dup'd communicator also return with class Root
    //
    // dup inherits the errhandler; this verifies the belt-and-braces install
    // in ferrompi_comm_dup is in effect.
    // ========================================================================
    {
        let dup = world.duplicate().expect("comm_dup failed");
        let mut data = vec![0.0f64; 10];
        let ok = expect_class(dup.broadcast(&mut data, 999), MpiErrorClass::Root);
        report(&world, rank, ok, "dup broadcast root=999 -> Root");
    }

    // ========================================================================
    // Test 4: errors on a split communicator also return with class Root
    //
    // Split all ranks into a single group (color=0). The new comm covers all
    // ranks, so an invalid root still triggers MPI_ERR_ROOT.
    // ========================================================================
    {
        let split_comm = world
            .split(Some(0), rank)
            .expect("comm_split failed")
            .expect("expected Some communicator, got None");

        let mut data = vec![0.0f64; 10];
        let ok = expect_class(split_comm.broadcast(&mut data, 999), MpiErrorClass::Root);
        report(&world, rank, ok, "split broadcast root=999 -> Root");
    }

    // ========================================================================
    // Test 5: group construction is not associated with any communicator
    //
    // MPI_Group_incl takes no communicator argument. Open MPI 5 raises an
    // out-of-range rank through MPI_COMM_WORLD's error handler, so this test
    // does not depend on the handler of MPI_COMM_SELF (see Test 5b). Rank 999
    // is out of range for every group size used in this test suite.
    // ========================================================================
    {
        let group = world.group().expect("group failed");
        let ok = expect_class(group.include(&[999]), MpiErrorClass::Rank);
        report(&world, rank, ok, "group include rank=999 -> Rank");
    }

    // ========================================================================
    // Test 5b: an out-of-range rank in MPI_Group_excl returns Err(class: Rank)
    //
    // MPI-4.1 section 9.3 delivers an error that no object is associated
    // with through MPI_COMM_SELF's error handler, whose default is
    // MPI_ERRORS_ARE_FATAL, and Open MPI 5 raises this one that way when its
    // mpi_compat_mpi3 parameter is false. By default Open MPI 5 uses
    // MPI_COMM_WORLD's handler, and MPICH 4.2 falls back to it while
    // MPI_COMM_SELF's is unset, so the test pins the MPI_ERRORS_RETURN
    // install on MPI_COMM_SELF only under OMPI_MCA_mpi_compat_mpi3=0;
    // anywhere else it checks that the error returns.
    // ========================================================================
    {
        let group = world.group().expect("group failed");
        let ok = expect_class(group.exclude(&[999]), MpiErrorClass::Rank);
        report(&world, rank, ok, "group exclude rank=999 -> Rank");
    }

    // ========================================================================
    // Test 6: a bitwise reduction on f64 is not defined for floating-point
    //         types and is rejected before MPI with Err(InvalidArgument)
    // ========================================================================
    {
        let send = [1.0f64];
        let mut recv = [0.0f64];
        let result = world.allreduce(&send, &mut recv, ReduceOp::BitwiseOr);
        let ok = matches!(result, Err(Error::InvalidArgument { arg: "op", .. }));
        if !ok {
            println!("expected InvalidArgument for op, got {result:?}");
        }
        report(
            &world,
            rank,
            ok,
            "allreduce f64 BitwiseOr rejected before MPI (InvalidArgument)",
        );
    }

    // ========================================================================
    // Test 7: a truncated blocking receive returns Err(class: Truncate)
    //
    // A truncated nonblocking receive of a self-message returns success on
    // Open MPI 4.1.6 and 5.0.7, while the blocking form reports
    // MPI_ERR_TRUNCATE everywhere; this posts a nonblocking self-send and
    // completes it with an undersized blocking recv.
    // ========================================================================
    {
        let outgoing = [1i32; 4];
        let mut incoming = [0i32; 1];
        let ok = ferrompi::scope(|s| {
            let req = world.isend(s, &outgoing, rank, 7).expect("isend failed");
            let ok = expect_class(world.recv(&mut incoming, rank, 7), MpiErrorClass::Truncate);
            req.wait().expect("wait failed");
            Ok(ok)
        })
        .expect("scope failed");
        report(&world, rank, ok, "recv truncate -> Truncate");
    }

    world.barrier().expect("final barrier failed");
    if rank == 0 {
        println!("\n========================================");
        println!("All errhandler tests passed! (8 tests)");
        println!("========================================");
    }
}
