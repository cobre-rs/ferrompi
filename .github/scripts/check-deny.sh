#!/usr/bin/env bash
# Runs cargo-deny's checks (advisories, bans, licenses, sources) against
# deny.toml with --all-features, at the cargo-deny version CI installs.
#
# cargo-deny's command line and configuration format change between releases,
# so the script refuses any version other than CARGO_DENY_VERSION. CI installs
# the version --print-version prints, so a local run executes the same command.
#
# Usage: check-deny.sh [--print-version]
# Exits 0 when every check passes, 1 when a check fails, and 2 on a bad
# argument or when cargo-deny is missing or at another version.
set -euo pipefail

readonly CARGO_DENY_VERSION="0.20.2"

if [[ $# -eq 1 && "$1" == "--print-version" ]]; then
  echo "${CARGO_DENY_VERSION}"
  exit 0
fi
if [[ $# -gt 0 ]]; then
  echo "usage: check-deny.sh [--print-version]" >&2
  exit 2
fi

readonly INSTALL_HINT="install it with: cargo install cargo-deny --version ${CARGO_DENY_VERSION} --locked"

if ! command -v cargo-deny >/dev/null 2>&1; then
  echo "check-deny.sh: cargo-deny not found; ${INSTALL_HINT}" >&2
  exit 2
fi

installed="$(cargo-deny --version | awk '{print $2}')"
if [[ "${installed}" != "${CARGO_DENY_VERSION}" ]]; then
  echo "check-deny.sh: cargo-deny ${installed} found, ${CARGO_DENY_VERSION} required; ${INSTALL_HINT}" >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
cargo-deny --all-features check || exit 1
