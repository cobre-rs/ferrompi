#![allow(
    dead_code,
    reason = "each example binary uses a subset of these helpers"
)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ferrompi::{Communicator, Error, Mpi, MpiErrorClass, ReduceOp, Result, Source, Status, Tag};

/// Aggregates this rank's verdict across `world` via `allreduce(Min)`. If any
/// rank reports failure, rank 0 prints `FAIL: {name}` and every rank exits
/// with status 2. Status 1 is not a failure under `expect=unfinalized`, where
/// Open MPI turns a clean exit without `MPI_Finalize` into 1.
pub fn check(world: &Communicator, ok: bool, name: &str) {
    let global_ok = world
        .allreduce_scalar(i32::from(ok), ReduceOp::Min)
        .expect("check: allreduce failed");

    if global_ok == 0 {
        if world.rank() == 0 {
            eprintln!("FAIL: {name}");
        }
        std::process::exit(2);
    }
}

/// Prints `SKIP: {reason}` from rank 0.
pub fn skip(world: &Communicator, reason: &str) {
    if world.rank() == 0 {
        println!("SKIP: {reason}");
    }
}

/// True iff `r` is `Err(Error::Mpi { class: MpiErrorClass::Count, .. })`.
pub fn is_count<T>(r: &Result<T>) -> bool {
    matches!(
        r,
        Err(Error::Mpi {
            class: MpiErrorClass::Count,
            ..
        })
    )
}

/// True iff `st` is the empty status: `Source::Any`, `Tag::Any`, a count of 0
/// and no error.
pub fn is_empty_status(st: &Status) -> bool {
    st.source == Source::Any && st.tag == Tag::Any && st.count == Some(0) && st.error.is_none()
}

/// Parses the major version number from `Mpi::version()` (format `MPI
/// <major>.<minor>`).
///
/// # Panics
///
/// Panics if the version string cannot be parsed. Never defaults to 0,
/// because a 0 would turn a version-parse failure into a silent SKIP.
pub fn mpi_major() -> u32 {
    let version = Mpi::version().expect("mpi_major: Mpi::version() failed");
    version
        .split_whitespace()
        .nth(1)
        .and_then(|v| v.split('.').next())
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("mpi_major: could not parse version string {version:?}"))
}

/// True iff the library provides the MPI 4.0 persistent collectives and
/// `MPI_Comm_create_from_group`: it reports MPI 4.0 or later, or it is
/// Open MPI 5 or later, which implements them while reporting MPI 3.1.
/// Mirrors the C shim's compile-time gate.
pub fn has_mpi4_collectives() -> bool {
    if mpi_major() >= 4 {
        return true;
    }
    let library =
        Mpi::library_version().expect("has_mpi4_collectives: Mpi::library_version() failed");
    library
        .strip_prefix("Open MPI v")
        .and_then(|v| v.split('.').next())
        .and_then(|major| major.parse::<u32>().ok())
        .is_some_and(|major| major >= 5)
}

/// A 4-element payload rank 1 sends into a 1-element ("small") receive
/// buffer to force `MPI_ERR_TRUNCATE`, or into a 4-element ("big") buffer,
/// which it fits exactly.
pub const PAYLOAD: [i32; 4] = [1, 2, 3, 4];

/// The class of `result`'s `Error::Mpi`, or `None` for `Ok` and every other error.
pub fn class_of<T>(result: &Result<T>) -> Option<MpiErrorClass> {
    match result {
        Err(Error::Mpi { class, .. }) => Some(*class),
        _ => None,
    }
}

/// `MPI_TAG_UB`, which the crate does not expose: the largest tag that `iprobe`
/// accepts, found by bisection, since MPI refuses a tag above it with class
/// `Tag`. It is `i32::MAX` when no tag is refused, as with Open MPI's default
/// PML, whose bound is `INT_MAX`.
pub fn tag_ub(world: &Communicator) -> i32 {
    let rank = world.rank();
    let accepted = |tag: i32| match world.iprobe::<u8>(rank, tag) {
        Ok(_) => true,
        Err(Error::Mpi {
            class: MpiErrorClass::Tag,
            ..
        }) => false,
        Err(e) => panic!("tag_ub: iprobe of tag {tag} failed: {e}"),
    };
    if accepted(i32::MAX) {
        return i32::MAX;
    }
    // MPI accepts every tag up to 32767.
    let (mut low, mut high) = (32767, i32::MAX);
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if accepted(mid) {
            low = mid;
        } else {
            high = mid;
        }
    }
    low
}

/// Exclusive prefix sum of `counts`: each rank's displacement in a packed buffer.
pub fn displs_from_counts(counts: &[i32]) -> Vec<i32> {
    counts
        .iter()
        .scan(0, |acc, &c| {
            let d = *acc;
            *acc += c;
            Some(d)
        })
        .collect()
}

/// Drops `mpi` while `workers` threads call `Group::size` in a loop, each
/// until the call returns `Err`. Prints `{name}: PASS` only if every worker
/// stopped on `Error::Finalized`; otherwise prints `FAIL: {name}` and exits
/// with status 1. MPI itself is the oracle for the other failure: a call that
/// reaches MPI after `MPI_Finalize` aborts the process.
pub fn finalize_under_load(mpi: Mpi, workers: usize, name: &str) {
    let started = Instant::now();
    let group = mpi
        .world()
        .group()
        .expect("finalize_under_load: group failed");
    let calls: Vec<AtomicUsize> = (0..workers).map(|_| AtomicUsize::new(0)).collect();

    let all_finalized = std::thread::scope(|s| {
        let group = &group;
        let handles: Vec<_> = calls
            .iter()
            .map(|count| {
                s.spawn(move || {
                    loop {
                        match group.size() {
                            Ok(_) => {
                                count.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(e) => return matches!(e, Error::Finalized),
                        }
                    }
                })
            })
            .collect();

        while calls.iter().any(|c| c.load(Ordering::Relaxed) < 1000) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_nanos(u64::from(
            started.elapsed().subsec_nanos() % 2_000_000,
        )));
        drop(mpi);

        handles
            .into_iter()
            .all(|h| h.join().expect("finalize_under_load: worker panicked"))
    });

    if all_finalized {
        println!("{name}: PASS");
    } else {
        eprintln!("FAIL: {name}");
        std::process::exit(1);
    }
}
