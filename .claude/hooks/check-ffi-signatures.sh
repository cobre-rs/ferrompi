#!/usr/bin/env bash
# PostToolUse hook: after an edit to one of the files check-ffi-signatures.py
# compares, run the check from the repository root. A failure exits 2 with the
# check's output on stderr, which Claude sees; the edit itself already happened.
# Any other file, or input this script cannot read, exits 0.
set -euo pipefail

PROJECT_DIR="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

INPUT=$(cat)

# The edited file relative to the project root, read from tool_input.file_path
# with python3 so the hook needs no jq.
REL_PATH=$(printf '%s' "$INPUT" | python3 -c '
import json, os, sys
try:
    tool_input = json.load(sys.stdin).get("tool_input") or {}
    path = tool_input.get("file_path") or tool_input.get("path") or ""
    if path:
        root = os.path.realpath(sys.argv[1])
        print(os.path.relpath(os.path.realpath(os.path.join(root, path)), root))
except Exception:
    pass
' "$PROJECT_DIR" 2>/dev/null || true)

case "$REL_PATH" in
    src/ffi.rs | csrc/ferrompi.h | benches/ffi_overhead.rs) ;;
    *) exit 0 ;;
esac

if ! OUTPUT=$(cd "$PROJECT_DIR" && python3 .github/scripts/check-ffi-signatures.py 2>&1); then
    {
        echo "check-ffi-signatures.py failed after the edit to $REL_PATH."
        echo "src/ffi.rs and the ferrompi_* externs in benches/ffi_overhead.rs must match csrc/ferrompi.h:"
        printf '%s\n' "$OUTPUT"
    } >&2
    exit 2
fi

exit 0
