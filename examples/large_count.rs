//! Opt-in large-count example: moves 2^31 + 16 bytes through send/recv,
//! broadcast, allreduce, the nonblocking in-place allreduce and reduce, a
//! matched receive and one RMA put, and checks the transferred bytes.
//!
//! On MPI >= 4, each call takes the large-count path and the transfer is
//! verified byte-for-byte. With one rank the in-place reductions return their
//! input, so their checks show only that the call is accepted and leaves the
//! data unchanged. Below MPI 4, the same calls have no large-count path, so
//! each one but the matched receive is expected to fail with
//! `Err(Mpi { class: Count, .. })` instead. The matched receive has no
//! large-count call there either, but it accepts a buffer of that length:
//! it is checked by receiving a 16-byte message into one.
//!
//! Needs about 4.3 GB resident on MPI >= 4 (two ~2 GiB buffers) and about
//! 6.4 GB below MPI 4, where the put check adds a ~2 GiB `Win::allocate`
//! window. It takes a few seconds in a release build, so this file carries
//! no runner directive and the default test runner never picks it up. Run it
//! manually:
//!
//! ```text
//! cargo build --release --features rma --example large_count
//! mpiexec -n 1 ./target/release/examples/large_count
//! ```

use ferrompi::{Mpi, ReduceOp, Win, WinFenceAssert};

mod common;

const N: usize = (1 << 31) + 16;

/// Prints `PASS: {name}` or `FAIL: {name}` and returns `ok`, so callers can
/// accumulate the overall result while still reporting every check.
fn report(name: &str, ok: bool) -> bool {
    if ok {
        println!("PASS: {name}");
    } else {
        println!("FAIL: {name}");
    }
    ok
}

fn main() {
    let mpi = Mpi::init().expect("MPI init failed");
    let world = mpi.world();
    assert_eq!(world.size(), 1, "large_count requires exactly 1 process");

    let mut a = vec![0u8; N];
    let mut b = vec![0u8; N];
    let mut all_ok = true;

    if common::mpi_major() >= 4 {
        for (i, x) in a.iter_mut().enumerate() {
            *x = (i % 251) as u8;
        }

        ferrompi::scope(|s| {
            let req = world.isend(s, &a, 0, 1).expect("isend failed");
            world.recv(&mut b, 0, 1).expect("recv failed");
            req.wait().expect("wait failed");
            Ok(())
        })
        .expect("scope failed");
        all_ok &= report("isend/recv of 2^31+16 bytes", b == a);

        world.broadcast(&mut b, 0).expect("broadcast failed");
        all_ok &= report("broadcast of 2^31+16 bytes", b == a);

        b.fill(0);
        world
            .allreduce(&a, &mut b, ReduceOp::Max)
            .expect("allreduce failed");
        all_ok &= report("allreduce of 2^31+16 bytes", b == a);

        ferrompi::scope(|s| {
            let req = world
                .iallreduce_inplace(s, &mut b, ReduceOp::Max)
                .expect("iallreduce_inplace failed");
            req.wait().expect("wait failed");
            Ok(())
        })
        .expect("scope failed");
        all_ok &= report("iallreduce_inplace of 2^31+16 bytes", b == a);

        ferrompi::scope(|s| {
            let req = world
                .ireduce_inplace(s, &mut b, ReduceOp::Max, 0)
                .expect("ireduce_inplace failed");
            req.wait().expect("wait failed");
            Ok(())
        })
        .expect("scope failed");
        all_ok &= report("ireduce_inplace of 2^31+16 bytes", b == a);

        b.fill(0);
        let status = ferrompi::scope(|s| {
            let req = world.isend(s, &a, 0, 2).expect("isend failed");
            let (message, _) = world.mprobe::<u8>(0, 2).expect("mprobe failed");
            let status = message.mrecv(&mut b).expect("mrecv failed");
            req.wait().expect("wait failed");
            Ok(status)
        })
        .expect("scope failed");
        all_ok &= report(
            "mprobe/mrecv of 2^31+16 bytes",
            status.count == Some(N) && b == a,
        );

        b.fill(0);
        let mut win = Win::create(&world, b).expect("Win::create failed");
        win.fence(WinFenceAssert::default(), WinFenceAssert::default(), |e| {
            e.put(&a, 0, 0)
        })
        .expect("put epoch failed");
        let b = win
            .into_buffer()
            .expect("into_buffer failed")
            .expect("Win::create must return its buffer");
        all_ok &= report("put of 2^31+16 bytes", b == a);
    } else {
        all_ok &= report(
            "isend of 2^31+16 bytes below MPI 4 returns Count",
            common::is_count(&ferrompi::scope(|s| world.isend(s, &a, 0, 1).map(|_| ()))),
        );

        all_ok &= report(
            "broadcast of 2^31+16 bytes below MPI 4 returns Count",
            common::is_count(&world.broadcast(&mut b, 0)),
        );

        all_ok &= report(
            "allreduce of 2^31+16 bytes below MPI 4 returns Count",
            common::is_count(&world.allreduce(&a, &mut b, ReduceOp::Max)),
        );

        all_ok &= report(
            "iallreduce_inplace of 2^31+16 bytes below MPI 4 returns Count",
            common::is_count(&ferrompi::scope(|s| {
                world
                    .iallreduce_inplace(s, &mut b, ReduceOp::Max)
                    .map(|_| ())
            })),
        );

        all_ok &= report(
            "ireduce_inplace of 2^31+16 bytes below MPI 4 returns Count",
            common::is_count(&ferrompi::scope(|s| {
                world
                    .ireduce_inplace(s, &mut b, ReduceOp::Max, 0)
                    .map(|_| ())
            })),
        );

        for (i, x) in a[..16].iter_mut().enumerate() {
            *x = (i + 1) as u8;
        }
        let status = ferrompi::scope(|s| {
            let req = world.isend(s, &a[..16], 0, 2).expect("isend failed");
            let (message, _) = world.mprobe::<u8>(0, 2).expect("mprobe failed");
            let status = message.mrecv(&mut b).expect("mrecv failed");
            req.wait().expect("wait failed");
            Ok(status)
        })
        .expect("scope failed");
        all_ok &= report(
            "mprobe/mrecv into 2^31+16 bytes below MPI 4",
            status.count == Some(16) && b[..16] == a[..16],
        );

        let mut win = Win::<u8>::allocate(&world, N).expect("Win::allocate failed");
        let put_ok = win
            .fence(WinFenceAssert::default(), WinFenceAssert::default(), |e| {
                Ok(common::is_count(&e.put(&a, 0, 0)))
            })
            .expect("fence epoch failed");
        all_ok &= report("put of 2^31+16 bytes below MPI 4 returns Count", put_ok);
    }

    if !all_ok {
        std::process::exit(1);
    }
}
