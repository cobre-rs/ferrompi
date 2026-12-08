#!/usr/bin/env bash
# Diagnosis only (ferrompi D-41, throwaway branch): builds the Open MPI tarball
# that build-abi-mpi.sh pins, with the same configure options plus debug info,
# so gdb can read ob1's state in a hung rank, optionally applying a patch first.
#
# Usage: diag-build-ompi.sh <prefix> [patch]
set -euo pipefail

readonly PINS="$(cd "$(dirname "$0")" && pwd)/build-abi-mpi.sh"
readonly PREFIX="$1"
PATCH="${2:-}"
if [[ -n "$PATCH" ]]; then
  PATCH=$(realpath "$PATCH")
fi

url=$(sed -n 's/^readonly OMPI_URL="\(.*\)"$/\1/p' "$PINS")
sha=$(sed -n 's/^readonly OMPI_SHA256=\([0-9a-f]*\)$/\1/p' "$PINS")
if [[ -z "$url" || -z "$sha" ]]; then
  echo "error: no Open MPI pin in $PINS" >&2
  exit 1
fi

dir=$(mktemp -d)
tarball="$dir/${url##*/}"
curl -fsSL --retry 8 --retry-max-time 300 "$url" -o "$tarball"
sha256sum -c - <<<"$sha  $tarball"
tar -xf "$tarball" -C "$dir"
cd "${tarball%.tar.*}"
if [[ -n "$PATCH" ]]; then
  patch -p1 --fuzz=0 <"$PATCH"
fi
./configure --prefix="$PREFIX" --enable-standard-abi --disable-mpi-fortran CFLAGS="-O3 -g"
make -j"$(nproc)"
make install
if [[ ! -e "$PREFIX/lib/pkgconfig/ompi-forum-abi.pc" ]]; then
  echo "error: the install did not produce $PREFIX/lib/pkgconfig/ompi-forum-abi.pc" >&2
  exit 1
fi
