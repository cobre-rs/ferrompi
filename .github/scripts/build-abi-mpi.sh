#!/usr/bin/env bash
# Builds an MPI library with the MPI 5.0 standard ABI (libmpi_abi) from a
# pinned release tarball and installs it under <prefix>, for CI's ABI run-time
# legs. CI caches the prefix under this file's hash, so changing a pin
# rebuilds.
#
# Usage: build-abi-mpi.sh <mpich|openmpi> <prefix>
set -euo pipefail

readonly MPICH_URL="https://www.mpich.org/static/downloads/5.0.2/mpich-5.0.2.tar.gz"
# mpich.org publishes no checksum. This is the sha256 GitHub lists for
# mpich-5.0.2.tar.gz on the pmodels/mpich v5.0.2 release; a download from
# MPICH_URL, computed on 2026-12-07, matches it.
readonly MPICH_SHA256=928c2f18d350a91443fe8024ad01ce2c6009e9c551e0a73e797fc567f119137d
readonly OMPI_URL="https://download.open-mpi.org/release/open-mpi/v6.0/openmpi-6.0.0rc4.tar.bz2"
# The SHA256 that open-mpi.org publishes on its v6.0 download page, checked
# against a download on 2026-12-06.
readonly OMPI_SHA256=20b412e8221554624f8a24d914b67970a2d4e95a3e952ddf5d38a04d8d158fb6

usage() {
  echo "usage: $0 <mpich|openmpi> <prefix>" >&2
  exit 2
}

# fetch <url> <sha256> <file>
# Downloads <url> to <file> and fails unless the file's sha256 is <sha256>.
fetch() {
  curl -fsSL --retry 8 --retry-max-time 300 "$1" -o "$3"
  sha256sum -c - <<<"$2  $3"
}

# build <url> <sha256> <prefix> <configure option>...
# Fetches the tarball into a temporary directory, which the EXIT trap removes,
# then configures, builds and installs it under <prefix>.
build() {
  local url="$1" sha256="$2" prefix="$3"
  shift 3
  local dir
  dir=$(mktemp -d)
  # shellcheck disable=SC2064
  trap "rm -rf '$dir'" EXIT

  local tarball="${dir}/${url##*/}"
  fetch "$url" "$sha256" "$tarball"
  tar -xf "$tarball" -C "$dir"
  # Each tarball unpacks into a directory named after the file.
  cd "${tarball%.tar.*}"
  ./configure --prefix="$prefix" "$@"
  make -j"$(nproc)"
  make install
}

# require <path>
# Fails unless the install produced <path>.
require() {
  if [[ ! -e "$1" ]]; then
    echo "error: the install did not produce $1" >&2
    exit 1
  fi
}

main() {
  [[ $# -eq 2 && -n "$2" ]] || usage
  case "$1" in
    mpich)
      build "$MPICH_URL" "$MPICH_SHA256" "$2" --enable-mpi-abi --disable-fortran
      require "$2/bin/mpicc_abi"
      ;;
    openmpi)
      build "$OMPI_URL" "$OMPI_SHA256" "$2" --enable-standard-abi --disable-mpi-fortran
      require "$2/lib/pkgconfig/ompi-forum-abi.pc"
      ;;
    *) usage ;;
  esac
}

main "$@"
