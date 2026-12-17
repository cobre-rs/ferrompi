# MPI Implementation Compatibility

This is ferrompi's reference for selecting an MPI implementation, building
against it, and running under it. Each fact below is stated once; what an
individual method does lives in that method's own rustdoc on docs.rs, not
here.

## Platforms and MPI libraries

Linux is the supported platform and the only one CI tests (x86_64,
`ubuntu-24.04` runners). macOS builds but is not CI-tested. `LongDoubleInt`
and `LongInt` are available only on Linux, and only on x86_64, aarch64 and
little-endian powerpc64. Windows is not supported.

ferrompi needs an MPI 3.1 library. It enables the persistent collectives and
`Mpi::create_from_group` when the library's `mpi.h` reports `MPI_VERSION >= 4`,
or when the library is Open MPI 5 or later, which implements both while
reporting MPI 3.1; elsewhere they return `Error::NotSupported`. It uses the
`_c` large-count calls only when `mpi.h` reports `MPI_VERSION >= 4`; below
that, Open MPI 5 included, a count above `i32::MAX` returns `Error::Mpi` with
class `Count`. The variable-count collectives (`gatherv`, `scatterv`,
`allgatherv`, `alltoallv` and their nonblocking and persistent forms) take their counts as
`i32` arrays; a count above `i32::MAX` returns that same `Count` error on every
MPI, including one with `MPI_VERSION >= 4`. A reduction with a user op
(`&UserOp<T>` passed as the op) does too: a `UserOp` is a classic MPI user
function with an `int` length, which MPICH narrows a larger count into without
splitting.

The table below is the outcome of ferrompi's five CI builds: MPICH 4.2.1
(`ubuntu-24.04`, the Noble package hotfixed to that version, np 2/3/4,
default and `rma`), Open MPI 4.1.6 (`ubuntu-24.04`, np 4, default and
`rma`), Open MPI 5.0.7 (a pinned `debian:trixie` container, np 4, `rma`),
and two MPI 5 standard-ABI builds, MPICH 5.0.2 and Open MPI 6.0.0rc4, each
built from a pinned source release on `ubuntu-24.04` and run with `rma` at
np 4 (an example whose `// mpi-test:` directive fixes another process count
runs at that count; see [Building](#building)). Every other MPI — MPICH 3.x, Intel MPI, Cray MPICH, or
any other Open MPI version — is untested; expect it to behave like the MPICH
4.2.1 column if it reports `MPI_VERSION` 4, like the Open MPI 5.0.7 column if
it is Open MPI 5, and like the Open MPI 4.1.6 column otherwise. Another
implementation of the MPI 5 standard ABI should behave like the two ABI
columns; `not run` there means CI has no result, not that the feature fails.

| Feature family                                          | MPICH 4.2.1 | Open MPI 4.1.6        | Open MPI 5.0.7        | MPICH 5.0.2 (ABI) | Open MPI 6.0.0rc4 (ABI) |
| ------------------------------------------------------- | ----------- | --------------------- | --------------------- | ----------------- | ----------------------- |
| Blocking and nonblocking collectives and point-to-point | tested      | tested                | tested                | tested            | tested                  |
| Persistent point-to-point                               | tested      | tested                | tested                | tested            | tested                  |
| Persistent collectives                                  | tested      | `NotSupported`        | tested                | tested            | tested                  |
| `create_from_group`                                     | tested      | `NotSupported`        | tested                | tested            | tested                  |
| Counts above `i32::MAX`                                 | tested      | `Err` (class `Count`) | `Err` (class `Count`) | not run           | not run                 |
| RMA windows (`rma`)                                     | tested      | tested                | tested                | tested            | tested                  |

MPICH 4.2.1 reports `MPI_VERSION` 4; Open MPI 4.1.6 and 5.0.7 both report MPI
3.1 (`MPI_VERSION` 3). ferrompi recognizes Open MPI 5 or later from the
header's `OMPI_MAJOR_VERSION`. The two ABI headers report `MPI_VERSION` 5.

## Known implementation issues

One item each: the symptom, the affected library, and what to do.

- MPICH 4.2.x: `scatter_init_inplace` (persistent `scatter` with
  `MPI_IN_PLACE` at the root) deadlocks. Fixed in MPICH 4.3. Use
  `scatter_init` with a separate send buffer on 4.2.x instead;
  `examples/test_inplace.rs` detects the affected version string at
  runtime and skips only this one case, not the other in-place persistent
  collectives.
- Ubuntu 24.04's `mpich` 4.2.0 package starts every rank as a singleton —
  each sees a world of size 1 — once more than one process is launched. CI
  installs MPICH 4.2.1 from a pinned Ubuntu snapshot instead
  ([Launchpad bug 2072338](https://bugs.launchpad.net/ubuntu/+source/mpich/+bug/2072338)).
  To avoid it, use an MPICH 4.2.1 or later package;
  `.github/scripts/mpich-hotfix.sh` shows the exact packages CI installs.
- MPICH's Hydra 4.2.3 launcher: when one rank exits without `MPI_Finalize`
  (a leaked window), a peer blocked in the collective free of that window
  can keep running until something else kills it, such as the job's time
  limit. This happened in 3 of 37 runs on one host; Hydra 4.2.0 and the
  Open MPI launchers killed the peer in 20 of 20 runs each. Set a job time
  limit, and drop every window before a rank can exit.
- MPICH 4.2.3: a `Win::allocate` far beyond the node's memory (`1 << 52`
  `u64` elements, measured at one process on one host) aborts the process
  inside `MPI_Win_allocate` on an internal assertion instead of returning
  `Err`. Bound window sizes by the node's memory before allocating.
- After a failed `wait_all`, which of the other requests are still pending
  depends on the library and on timing. On MPICH, the requests that come
  after the failed one in the slice stay pending. ferrompi's own rule — a
  request is marked completed only once MPI actually completes it,
  successfully or not — holds on every library; rely on that rather than an
  implementation's particular pending behaviour. To finish the rest, call
  `Request::wait_all` again on the same slice; completed entries are
  skipped.
- Open MPI 4.1.6 and 5.0.7: a nonblocking receive truncated by a send from a
  rank to itself is not reported as an error; the receive returns success.
  A blocking `recv` of the same message does report `Truncate`; use it for
  self-messages where truncation must be detected.
- Open MPI 4.1.6 and 5.0.7: a persistent request that fails inside `wait`,
  `test` or `wait_all` is freed by MPI. ferrompi marks the owning
  `PersistentRequest` inactive; a later `start` on it returns `Err` with
  class `Request`. Create a new request to run the operation again. Open MPI
  6.0.0rc4 instead leaves the failed request inactive and valid; the
  `PersistentRequest` rustdoc says what ferrompi does on each library.
- Open MPI `Testany`, `Waitany` and `Waitall` (4.1, 5.0.7; read in the source
  of 4.1 and run on 5.0.7): the call frees every request that had failed by
  the time it returned, so the errors of the ones it does not report are lost
  and the next `test` on such a request returns `Ok`. MPICH 4.2.3 leaves them
  pending and a later call reports each. When every error matters, use
  `Request::wait_some` or `Request::test_some`; the rustdoc of
  `Request::wait_any`, `Request::test_any`, `Request::wait_all` and
  `PersistentRequest::wait_all` holds the details.
- MPICH 5.0.2 and Open MPI 6.0.0rc4 (standard-ABI builds): a process outside
  the group that calls `MPI_Comm_create_from_group` crashes inside MPICH
  (`MPIR_Comm_set_errhandler_impl` on a null communicator); Open MPI's ABI
  wrappers return success without writing the new communicator for a
  non-member of `MPI_Comm_create_group` or `MPI_Comm_create_from_group`, and
  without writing the message for `MPI_Mprobe` or `MPI_Improbe` of
  `MPI_PROC_NULL`. ferrompi answers each of these four locally, as the
  standard allows, without calling MPI, so no ferrompi call reaches the
  defect. A C program that calls MPI directly does.
- Open MPI 5.0.0 through 5.0.11: `MPI_Comm_create_from_group` racing
  `MPI_Comm_create` on another thread can hang. Fixed in Open MPI 5.0.12
  (open-mpi/ompi pull request 14805). Serialize communicator creation across
  threads, or use 5.0.12 or later.
- Open MPI 6.0.0rc4 (ob1 point-to-point layer): concurrent communicator
  creation from two threads, as `examples/test_create_threads.rs` runs it at
  4 processes, hangs in 2 to 6 percent of runs, and a C program shows the same
  without ferrompi. Every rank waits inside the activation of the new
  communicator. Avoid creating communicators from several threads at once on
  that build.
- Open MPI 4.1: `Win::create` over a self/TCP-only transport fails with
  `MPI_ERR_WIN`, even at a single process; restricting the transport to one
  interface does not help. In that configuration, `Win::allocate` works
  when all ranks share one host (CI's setup); prefer it there.
- Open MPI 4.1.6, for `Win::allocate` windows whose ranks all share one
  host (these use Open MPI's shared-memory one-sided component, `osc/sm`):
  once a window has been used for post-start-complete-wait (PSCW) epochs,
  a further PSCW epoch opened with `WinPscwAssert::no_check()` can let
  `wait_exposure` return before the matching put has landed. Open
  `no_check()` PSCW epochs only on a freshly allocated window.
- Open MPI 4.1's TCP transport, on a host where an extra interface sits
  behind a NAT rule (for example Docker's `docker0` bridge and its
  masquerade rule): sends between ranks on the same host can hang. This
  was observed with consecutive persistent sends. Open MPI spreads
  messages across one TCP path per interface, and messages on the
  NAT-rewritten path are never delivered. Same-host ranks use TCP only
  when shared memory is disabled, as CI does with `OMPI_MCA_btl=self,tcp`.
  Restrict TCP to the interfaces that actually connect the ranks. CI's
  ranks share one host, so it sets `OMPI_MCA_btl_tcp_if_include=lo`. A
  multi-host job must name its cluster interface or subnet instead (for
  example `eth0` or `10.0.0.0/16`), never `lo`.
- If the MPI library refuses to install ferrompi's error handler on a
  newly created window (reported for Open MPI 4.x), ferrompi prints a
  warning to stderr, and RMA errors on that window then abort the process
  instead of returning `Err`.
- When `MPI_Finalize` is skipped — a window still alive, a persistent
  request still active, a matched `Message` not yet received, or a
  nonblocking scope still open on the thread that drops `Mpi`; see the `Mpi`
  type's own documentation for the full rule — MPICH's `mpiexec` exits 0.
  Open MPI 4.1.6 and 5.0.7 instead exit 1 and print an "exiting improperly"
  notice. On every library, drop every window, complete every persistent
  request, receive or drop every `Message` and end every scope before
  dropping the `Mpi` handle so `MPI_Finalize` runs; under Open MPI, a
  skipped finalize makes the job exit non-zero, which batch schedulers and CI
  treat as a failure.
- MPICH 4.2.3: `MPI_Finalize` frees each inactive persistent request that is
  still on `MPI_COMM_WORLD` or `MPI_COMM_SELF` and prints
  `MPICH: freeing inactive persistent request … on communicator ….` to
  stderr, one line per request and rank; requests on other communicators get
  no line. The job still exits 0. Drop every persistent request before the
  `Mpi` handle to avoid the lines.
- Fault-tolerant MPI (ULFM): ferrompi exposes no failure-acknowledgement
  API. With the library's process-fault-tolerance mode enabled (Open MPI
  5: `mpiexec --with-ft ulfm`), a receive from any source that a process
  failure leaves pending (`MPI_ERR_PROC_FAILED_PENDING`) cannot complete
  through ferrompi. The `wait` or `test` call that reports it prints
  `ferrompi: receive pending after a process failure` to stderr and aborts
  the process instead of returning. Other failures return `Err` as usual.
  Under the standard-ABI header this abort is compiled out, because the
  header defines neither `MPIX_ERR_PROC_FAILED_PENDING` nor
  `MPI_ERR_PROC_FAILED_PENDING`; such a receive's error is returned as usual.
- Open MPI 5.0.7, shared-memory transport with CMA single-copy: a receive
  truncated by a message above 4096 bytes corrupts the heap, in blocking and
  persistent receives alike, and in plain C too. Truncation is erroneous in
  any case, so size every receive for the largest message; `--mca smsc ^cma`
  also avoids the corruption.
- Open MPI 5.0.7: each persistent collective request that is created and
  freed leaves memory allocated in the library: about 160 bytes for a
  barrier; for a reduce, about 145 at a non-root rank and 270 at the root
  (measured for those two calls in plain C at two ranks on one host).
  MPICH 4.2.3 keeps nothing for the barrier. Create a persistent collective
  once and reuse it.

## Building

`build.rs` detects the MPI installation through two tiers, tried in order.

**Explicit tier.** The first non-empty variable among `MPI_PKG_CONFIG`,
`MPICC` and `CRAY_MPICH_DIR` wins outright: if its probe fails, the build
panics naming that variable (`MPI_PKG_CONFIG=<name>: ...`), with no
fall-through to the next variable or to auto-detection.

**Auto tier**, tried only when none of the three is set: pkg-config for
`mpich`, then `ompi`, then `mpi`; then `mpicc` on `PATH`; then `/usr`,
`/usr/local`, `/opt/mpich` and `/opt/openmpi`, each checked for
`include/mpi.h` plus a matching library under `lib`, `lib64` or the Debian
multiarch `lib` directory.

A compiler wrapper — `mpicc`, or the path named by `MPICC` — is queried with
`-show` first (MPICH, Intel MPI), then `--showme` (Open MPI). Only its
`-I`, `-L`, `-l` and `-D` tokens are used; every other token is ignored.

- **Open MPI**: auto-detected through pkg-config's `ompi` package, or
  select it explicitly with `MPI_PKG_CONFIG=ompi` or `MPICC=<path>/mpicc`
  (an Open MPI wrapper answers `--showme`).
- **Cray**: the `cray-mpich` module sets `CRAY_MPICH_DIR`. As one of the
  three explicit variables, it outranks auto-detection — it does not
  outrank `MPI_PKG_CONFIG` or `MPICC`, which are checked first. `build.rs`
  uses `$CRAY_MPICH_DIR/lib/pkgconfig/mpich.pc` when it exists, otherwise
  `include/mpi.h` together with `libmpich` or `libmpi` under `lib` or
  `lib64`. Never set `MPICC` to Cray's `cc`: it answers neither `-show` nor
  `--showme`, so the build fails.
- **MPI 5 standard ABI**: the selection is the variable; `build.rs` has
  no ABI-specific code. CI runs the whole suite on two builds from pinned
  source releases (`.github/scripts/build-abi-mpi.sh`), and still compiles
  and links the examples against the MPI Forum's reference ABI stubs.
  - MPICH 5.0.2 configured with `--enable-mpi-abi --disable-fortran`: set
    `MPICC=<prefix>/bin/mpicc_abi`.
  - Open MPI 6.0.0rc4 configured with `--enable-standard-abi
--disable-mpi-fortran`: set `MPI_PKG_CONFIG=ompi-forum-abi` and
    `PKG_CONFIG_PATH=<prefix>/lib/pkgconfig`.

  At run time `LD_LIBRARY_PATH` must reach `<prefix>/lib`; the binary needs
  only `libmpi_abi.so` (CI checks the `NEEDED` entries). See ADR-0006
  (`ferrompi::doc::adr_0006_mpi5_abi_direction`) for the direction. The draft
  ABI — `MPI_ABI_VERSION` defined with `MPI_VERSION` below 5, as an
  `-DMPI_ABI` MPICH 4.3 build produces — is rejected at compile time.

Cargo reruns `build.rs`, and therefore recompiles the C shim, whenever
`MPI_PKG_CONFIG`, `MPICC`, `CRAY_MPICH_DIR` or `PATH` changes — including a
`module load` that only changes `PATH`.

Two Cargo features gate optional functionality: `rma` enables RMA and
shared-memory window operations; `slurm` adds the SLURM helpers (the
`slurm` module and `SlurmInfo`), needing no extra system library.

## Running

`build.rs` embeds no rpath in the binary. If the MPI library is not on the
loader's default search path, a binary built against it fails to start with
an error such as `libmpi.so.12: cannot open shared object file`. Make the
library discoverable at run time: set `LD_LIBRARY_PATH` (`DYLD_LIBRARY_PATH`
on macOS), register its directory with `ldconfig`, or load the cluster's MPI
module.

Launch with the library's own `mpiexec` or `srun`, not another
implementation's.

Run-time costs of ferrompi's own checks:

- `Win::create`, `Win::allocate` and `Win::allocate_shared` each perform one
  allgather of 8 bytes per rank, for the RMA bounds check;
- `Win::allocate` and `Win::allocate_shared` also zero their segment,
  which adds a lock-all epoch, two barriers, and a `memset` that commits
  every page at construction time. For example, a 64 MiB window at 4 ranks
  took about 60 ms per create-and-free, against about 18 ms for the raw MPI
  calls without ferrompi's zeroing, measured on MPICH 4.2.3 on one host;
- every transfer on an epoch handle (`ActiveEpoch`, `PassiveEpoch`) adds a
  local bounds and access-set check: a few integer comparisons and checked
  multiplications, with no communication and no MPI call.

### Reporting compatibility

Compatibility reports from implementations outside the five CI builds
above are the primary way this reference improves. When filing a report,
include:

```text
- ferrompi version: (output of `grep '^version' Cargo.toml`)
- MPI implementation and version: (output of `mpiexec --version`)
- OS and distribution:
- Compiler: (output of `mpicc --version`, or the wrapper named by MPICC)
- Cargo features tested: (e.g., default, rma, slurm)
- Test command: (e.g., `MPI_NP_LIST=4 ./tests/run_mpi_tests.sh rma`)
- Test results: the runner's summary line, plus any `FAIL <example> (np=N)`
  lines
```
