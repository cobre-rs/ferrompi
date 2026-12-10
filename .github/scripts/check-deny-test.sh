#!/usr/bin/env bash
# Fixture test for check-deny.sh: runs it against a stub cargo-deny and checks
# its version gate, the command it runs and its exit codes. No network; the
# real check runs in .github/workflows/security.yml.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# The script under test sees the stub directory and then only the tools it
# needs, so a cargo-deny installed on the machine is never found.
mkdir -p "$TMP/bin" "$TMP/sys"
for tool in awk bash dirname; do
  ln -s "$(command -v "$tool")" "$TMP/sys/$tool"
done

PINNED="$(bash "${SCRIPT_DIR}/check-deny.sh" --print-version)"
FAIL_COUNT=0

pass() { echo "PASS: $1"; }
fail() {
  echo "FAIL: $1" >&2
  FAIL_COUNT=$((FAIL_COUNT + 1))
}

# stub <version> <exit code>: a cargo-deny that reports <version> and, when
# it checks, records its directory and arguments in $TMP/called.
stub() {
  {
    echo '#!/usr/bin/env bash'
    echo "if [[ \"\$1\" == --version ]]; then echo 'cargo-deny $1'; exit 0; fi"
    echo "echo \"\$PWD | \$*\" > '$TMP/called'"
    echo "exit $2"
  } > "$TMP/bin/cargo-deny"
  chmod +x "$TMP/bin/cargo-deny"
}

# expect <description> <exit code> <PATH> [argument...]
expect() {
  local description="$1" want="$2" path="$3" got=0
  shift 3
  : > "$TMP/called"
  (cd "$TMP" && PATH="$path" "$TMP/sys/bash" "${SCRIPT_DIR}/check-deny.sh" "$@") > /dev/null 2>&1 || got=$?
  if [[ "$got" == "$want" ]]; then
    pass "$description"
  else
    fail "$description: exited $got, expected $want"
  fi
}

# expect_called <description> <record>
expect_called() {
  local description="$1" want="$2" got
  got="$(cat "$TMP/called")"
  if [[ "$got" == "$want" ]]; then
    pass "$description"
  else
    fail "$description: recorded '$got'"
  fi
}

if [[ "$PINNED" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  pass "--print-version prints $PINNED"
else
  fail "--print-version printed '$PINNED'"
fi

expect "an unknown argument is refused" 2 "$TMP/bin:$TMP/sys" --fix
expect "a missing cargo-deny is refused" 2 "$TMP/sys"

stub 0.19.0 0
expect "another cargo-deny version is refused" 2 "$TMP/bin:$TMP/sys"
expect_called "another version runs no check" ""

stub "$PINNED" 0
expect "passing checks exit 0" 0 "$TMP/bin:$TMP/sys"
expect_called "every check runs from the repository root" "${REPO_ROOT} | --all-features check"

stub "$PINNED" 3
expect "a failing check exits 1" 1 "$TMP/bin:$TMP/sys"

if [[ "$FAIL_COUNT" -ne 0 ]]; then
  echo "$FAIL_COUNT case(s) failed" >&2
  exit 1
fi
