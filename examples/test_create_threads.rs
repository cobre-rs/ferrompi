//! Integration test for communicator construction from one group by two
//! threads at `ThreadLevel::Multiple`.
//!
//! `Communicator::create` and `Mpi::create_from_group` first prepare the group
//! they are given, in the C shim, and only then make the collective call.
//! MPICH 4.2 builds a group's ordered member list on its first use and does
//! not lock the group while it does so, so two threads that first use the
//! same group race on that build unless the crate serialises it. Every round
//! here makes a fresh group, so every round is a first use, and releases its
//! two threads together. The two threads never use the same communicator, so
//! their collectives never match each other across ranks.
//!
//! 1. Both threads call `create` on the same group, each on its own duplicate
//!    of the world communicator.
//! 2. The main thread calls `create_from_group` on the group while a second
//!    thread calls `create` on it. `Mpi` is not `Sync`, so only the main
//!    thread can make that call. The step is skipped on a library without
//!    `MPI_Comm_create_from_group`, such as Open MPI 4.1, and on Open MPI 5.0.0
//!    through 5.0.11, whose ob1 can hold a fragment for a communicator it has
//!    not yet added and never match it (fixed in 5.0.12); the directive
//!    registers both skips.
//!
//! The ordered list matters from three members on, so the test needs at least
//! 3 processes.
//!
//! Run with: mpiexec -n 4 ./target/debug/examples/test_create_threads
// mpi-test: np=3.. timeout=60 skip-ok=openmpi-4,openmpi-5

use ferrompi::{Communicator, Mpi, ReduceOp, Result, ThreadLevel};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

mod common;

/// Rounds of step 1, two communicators each.
const CREATE_ROUNDS: usize = 100;
/// Rounds of step 2, two communicators each.
const FROM_GROUP_ROUNDS: usize = 50;

/// Spins, giving the processor away now and then so that a machine with fewer
/// cores than threads still makes progress.
fn wait_until(done: impl Fn() -> bool) {
    let mut spins = 0u32;
    while !done() {
        std::hint::spin_loop();
        spins += 1;
        if spins % 256 == 0 {
            std::thread::yield_now();
        }
    }
}

/// Runs `first` and `second` on two threads released together. True if both
/// return true.
fn together(first: impl Fn() -> bool + Sync, second: impl Fn() -> bool + Sync) -> bool {
    let ready = AtomicUsize::new(0);
    let go = AtomicBool::new(false);
    let run = |call: &(dyn Fn() -> bool + Sync)| {
        ready.fetch_add(1, Ordering::Release);
        wait_until(|| go.load(Ordering::Acquire));
        call()
    };
    std::thread::scope(|s| {
        let a = s.spawn(|| run(&first));
        let b = s.spawn(|| run(&second));
        wait_until(|| ready.load(Ordering::Acquire) == 2);
        go.store(true, Ordering::Release);
        let a = a.join().unwrap_or(false);
        let b = b.join().unwrap_or(false);
        a && b
    })
}

/// Every world rank, in descending order from a start that moves with the
/// round.
fn rotated(round: usize, size: i32) -> Vec<i32> {
    let start = round as i32 % size;
    (0..size)
        .map(|i| (start + size - 1 - i).rem_euclid(size))
        .collect()
}

/// True if `created` is a communicator of all `members`, in their order, that
/// carries a collective. It is dropped here, on the thread that made it.
fn built(created: Result<Option<Communicator>>, members: &[i32], rank: i32) -> bool {
    let size = members.len() as i32;
    let position = members.iter().position(|&r| r == rank).map(|p| p as i32);
    match created {
        Ok(Some(sub)) => {
            let sum = sub.allreduce_scalar(1i32, ReduceOp::Sum).ok();
            sub.size() == size && Some(sub.rank()) == position && sum == Some(size)
        }
        _ => false,
    }
}

/// The major, minor and patch numbers of a version such as `5.0.12rc1`, whose
/// patch number may carry a suffix; `None` if one of the three is missing.
fn parse_version(version: &str) -> Option<(u32, u32, u32)> {
    let mut parts = version.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?;
    let digits = patch
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(patch.len());
    Some((major, minor, patch[..digits].parse().ok()?))
}

/// The version of Open MPI named by `library` (what `Mpi::library_version`
/// returns) if it is 5.0.0 through 5.0.11, and `None` for any other library.
///
/// Those releases can hang step 2. ob1 holds a fragment that arrives for a
/// communicator it has not yet added, with its extra communicator-id header in
/// front, and never matches it once the activation of `create_from_group`
/// races the progress another thread drives. Open MPI fixed the matching of
/// such a fragment in 5.0.12 (open-mpi/ompi PR #14805), so the gate stops
/// firing from 5.0.12.
///
/// # Panics
///
/// Panics if `library` names Open MPI but its version does not parse: a failed
/// parse must not turn into a silent skip.
fn open_mpi_5_before_fix(library: &str) -> Option<&str> {
    let rest = library.strip_prefix("Open MPI v")?;
    let version = rest
        .split(|c: char| c == ',' || c.is_whitespace())
        .next()
        .unwrap_or(rest);
    let (major, minor, patch) = parse_version(version)
        .unwrap_or_else(|| panic!("cannot parse the Open MPI version in {library:?}"));
    (major == 5 && minor == 0 && patch <= 11).then_some(version)
}

fn main() {
    let mpi = Mpi::init_thread(ThreadLevel::Multiple).expect("MPI init failed");
    let world = mpi.world();
    let rank = world.rank();
    let size = world.size();
    assert!(
        size >= 3,
        "test_create_threads requires at least 3 processes, got {size}"
    );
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
    let world_group = world.group().expect("world.group() failed");
    let dup_a = world.duplicate().expect("duplicate failed");
    let dup_b = world.duplicate().expect("duplicate failed");

    // 1. `create` on both duplicates from a group made for the round.
    let mut ok = true;
    for round in 0..CREATE_ROUNDS {
        let members = rotated(round, size);
        let g = world_group.include(&members).expect("include failed");
        let on_a = || built(dup_a.create(&g), &members, rank);
        let on_b = || built(dup_b.create(&g), &members, rank);
        ok &= together(on_a, on_b);
    }
    common::check(
        &world,
        ok,
        "create on two communicators from one fresh group",
    );

    // 2. `create_from_group` on the main thread, `create` on a second one.
    let library = Mpi::library_version().expect("library_version failed");
    let hang = open_mpi_5_before_fix(&library);
    if common::has_mpi4_collectives() && hang.is_none() {
        let mut ok = true;
        for round in 0..FROM_GROUP_ROUNDS {
            let members = rotated(round, size);
            let g = world_group.include(&members).expect("include failed");
            let tag = format!("ferrompi-create-threads-{round}");
            let ready = AtomicUsize::new(0);
            let go = AtomicBool::new(false);
            ok &= std::thread::scope(|s| {
                let other = s.spawn(|| {
                    ready.fetch_add(1, Ordering::Release);
                    wait_until(|| go.load(Ordering::Acquire));
                    built(dup_a.create(&g), &members, rank)
                });
                ready.fetch_add(1, Ordering::Release);
                wait_until(|| ready.load(Ordering::Acquire) == 2);
                go.store(true, Ordering::Release);
                let here = built(mpi.create_from_group(&g, &tag), &members, rank);
                let there = other.join().unwrap_or(false);
                here && there
            });
        }
        common::check(
            &world,
            ok,
            "create_from_group while another thread creates from the same group",
        );
    } else if let Some(version) = hang {
        common::skip(
            &world,
            &format!(
                "Open MPI {version} can hang while create_from_group races another \
                 thread (fixed in 5.0.12, open-mpi/ompi PR #14805); step 2 skipped"
            ),
        );
    } else {
        common::skip(
            &world,
            "MPI_Comm_create_from_group not provided; step 2 skipped",
        );
    }

    if rank == 0 {
        println!("PASS: test_create_threads");
    }
}
