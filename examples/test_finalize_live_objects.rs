//! Dropping `Mpi` with one live object of each kind leaves them to `MPI_Finalize`.
//! Dropping them afterwards must not call MPI, and dropping the user op frees its
//! closure.
//!
//! The example creates, and uses once before the drop:
//! - a duplicate communicator, with a barrier;
//! - a group, with `Group::size`;
//! - a derived datatype, `CustomDatatype::contiguous::<f64>(2)`, whose extent it
//!   reads through its `Debug` output;
//! - a user op, with an `allreduce`. Its closure captures a value that records
//!   when it is dropped;
//! - an idle `send_init`, never started;
//! - when the library has persistent collectives, an idle `allreduce_init` with
//!   `ReduceOp::Sum`, never started. On a library without them (Open MPI 4.1),
//!   `allreduce_init` returns `Error::NotSupported`; the example then prints that
//!   it omitted the request and goes on with five objects. Any other error fails
//!   the example, as does `NotSupported` where the library has them.
//!
//! None of them is started, because an active persistent request makes the drop
//! skip `MPI_Finalize`.
//!
//! The drop runs with all of them alive. ferrompi frees nothing there and leaves
//! the objects to `MPI_Finalize`, which the standard allows (MPI-4.1 §11.2.2).
//! The runner fails an example that prints the `MPI_Finalize skipped` warning, so
//! a pass shows that `MPI_Finalize` ran with the objects alive.
//!
//! After the drop every MPI call is refused, so no check can use `common::check`,
//! whose allreduce is refused too. The checks are rank-local:
//! - the drop left the user op's closure alive, because `op` is still held;
//! - the requests, the datatype, the group and the duplicate are dropped. None of
//!   them may make an MPI call; MPI itself is the oracle: a call that reaches MPI
//!   after `MPI_Finalize` aborts the process on MPICH and Open MPI, which fails
//!   the run;
//! - dropping `op` drops its closure, which the captured value reports. This is
//!   the only effect of a late drop that the example reads itself.
//!
//! A failed check prints `FAIL:` and exits with status 2, which the runner reports
//! as a failure.
//!
//! Run with: mpiexec -n 2 ./target/debug/examples/test_finalize_live_objects
// mpi-test: np=2

use std::sync::atomic::{AtomicBool, Ordering};

use ferrompi::{CustomDatatype, Error, Mpi, ReduceOp, UserOp};

mod common;

const TAG: i32 = 7;

static CLOSURE_DROPPED: AtomicBool = AtomicBool::new(false);

struct ReportsDrop;

impl Drop for ReportsDrop {
    fn drop(&mut self) {
        CLOSURE_DROPPED.store(true, Ordering::SeqCst);
    }
}

fn check(ok: bool, name: &str) {
    if !ok {
        eprintln!("FAIL: {name}");
        std::process::exit(2);
    }
}

fn main() {
    let mpi = Mpi::init().expect("MPI init failed");
    let world = mpi.world();
    let peer = (world.rank() + 1) % world.size();

    let dup = world.duplicate().expect("duplicate failed");
    let group = world.group().expect("group failed");
    let dt = CustomDatatype::contiguous::<f64>(2).expect("contiguous failed");
    let guard = ReportsDrop;
    let op = UserOp::<f64>::new(move |invec: &[f64], inoutvec: &mut [f64]| {
        let _keep = &guard;
        for (x, y) in invec.iter().zip(inoutvec.iter_mut()) {
            *y += *x;
        }
    })
    .expect("UserOp::new failed");
    let idle = world
        .send_init(vec![1i32], peer, TAG)
        .expect("send_init failed");
    let coll = match world.allreduce_init(vec![1.0f64; 2], vec![0.0f64; 2], ReduceOp::Sum) {
        Ok(request) => Some(request),
        Err(Error::NotSupported(op))
            if op == "allreduce_init" && !common::has_mpi4_collectives() =>
        {
            println!("persistent collective: not supported by this MPI, omitted");
            None
        }
        Err(e) => panic!("allreduce_init failed: {e}"),
    };

    let mut sum = [0.0f64];
    world
        .allreduce(&[f64::from(world.rank() + 1)], &mut sum, &op)
        .expect("allreduce with the user op failed");
    let n = f64::from(world.size());
    common::check(
        &world,
        sum[0] == n * (n + 1.0) / 2.0,
        "the user op reduces across the ranks",
    );
    common::check(
        &world,
        format!("{dt:?}").starts_with("CustomDatatype { extent: 16,"),
        "the datatype spans two f64",
    );
    common::check(
        &world,
        group.size().is_ok_and(|size| size == world.size()),
        "the group holds every rank",
    );
    common::check(&world, dup.barrier().is_ok(), "barrier on the duplicate");

    drop(mpi);

    check(
        !CLOSURE_DROPPED.load(Ordering::SeqCst),
        "dropping Mpi leaves the user op's closure alive",
    );
    let live = if coll.is_some() { "six" } else { "five" };
    println!("PASS: {live} live objects at finalize");

    drop(coll);
    drop(idle);
    drop(dt);
    drop(group);
    drop(dup);
    check(
        !CLOSURE_DROPPED.load(Ordering::SeqCst),
        "dropping the other objects leaves the user op's closure alive",
    );

    drop(op);
    check(
        CLOSURE_DROPPED.load(Ordering::SeqCst),
        "dropping the user op after finalize drops its closure",
    );
    println!("PASS: user op closure dropped after finalize without MPI");
}
