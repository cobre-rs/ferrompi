#!/usr/bin/env bash
# Diagnosis only, on a throwaway branch: runs an MPI example in a loop and,
# for a run that outlives the deadline, records the process tree, every
# thread's kernel state and two gdb backtrace samples of every process before
# it kills that run and goes on.
#
# Usage: diag-loop.sh <exe> <iterations> <deadline seconds> <out dir>
# Reads MPIEXEC (the launcher), DIAG_NP (default 4), DIAG_MAX_TRACED
# (default 12: hangs after that many are counted but not attached),
# DIAG_GDB_EXTRA (a gdb command file also run against every rank of a traced
# hang), DIAG_MAX_HANGS (default 0, no limit: stop after that many hangs),
# DIAG_PASS_RE (default '^PASS: test_create_threads': a run passes if it exits
# 0 and its output matches) and DIAG_RANK_COMM (default 'test_create': the
# start of a rank's /proc/<pid>/comm, which picks the ranks for DIAG_GDB_EXTRA
# and the full backtraces).
set -euo pipefail

readonly EXE="$1" ITERS="$2" DEADLINE="$3" OUT="$4"
readonly NP="${DIAG_NP:-4}"
readonly MAX_TRACED="${DIAG_MAX_TRACED:-12}"
readonly GDB_EXTRA="${DIAG_GDB_EXTRA:-}"
readonly MAX_HANGS="${DIAG_MAX_HANGS:-0}"
readonly PASS_RE="${DIAG_PASS_RE:-^PASS: test_create_threads}"
readonly RANK_COMM="${DIAG_RANK_COMM:-test_create}"

mkdir -p "$OUT"
readonly SUMMARY="$OUT/summary.tsv"
readonly CUR="$OUT/current-out.txt"
printf 'iter\tresult\tseconds\trc\n' >"$SUMMARY"

# descendants <pid>: every descendant of <pid>, parents before children.
descendants() {
  local child
  for child in $(ps -o pid= --ppid "$1" 2>/dev/null); do
    echo "$child"
    descendants "$child"
  done
}

# alive <pid>: true while <pid> exists and is not a zombie.
alive() {
  local st
  st=$(ps -o stat= -p "$1" 2>/dev/null || true)
  [[ -n "$st" && "$st" != Z* ]]
}

# tasks <dir> <tag> <pid>: state, wait channel and CPU ticks of every thread.
tasks() {
  local dir="$1" tag="$2" pid="$3" t
  for t in /proc/"$pid"/task/*; do
    printf '%s state=%s wchan=%s utime=%s stime=%s\n' "${t##*/}" \
      "$(awk '{print $3}' "$t/stat" 2>/dev/null)" \
      "$(cat "$t/wchan" 2>/dev/null)" \
      "$(awk '{print $14}' "$t/stat" 2>/dev/null)" \
      "$(awk '{print $15}' "$t/stat" 2>/dev/null)"
  done >"$dir/tasks-$tag-$pid.txt" 2>&1 || true
}

# backtrace <dir> <tag> <brief|full> <pid>: gdb's backtrace of every thread.
backtrace() {
  local dir="$1" tag="$2" kind="$3" pid="$4" comm bt=bt
  [[ -d /proc/$pid ]] || return 0
  comm=$(tr -c 'A-Za-z0-9_.\n-' '_' </proc/"$pid"/comm 2>/dev/null || echo gone)
  if [[ "$kind" == full ]]; then bt='bt full'; fi
  sudo timeout 120 gdb -p "$pid" -batch -nx \
    -ex 'set pagination off' -ex 'set print thread-events off' \
    -ex 'info threads' -ex "thread apply all $bt" \
    >"$dir/bt-$tag-$comm-$pid.txt" 2>&1 || true
}

traced=0
hangs=0
ran=0
for ((i = 1; i <= ITERS; i++)); do
  t0=$(date +%s%N)
  "$MPIEXEC" --oversubscribe -n "$NP" "$EXE" >"$CUR" 2>&1 &
  pid=$!
  hung=0
  while alive "$pid"; do
    if (( ($(date +%s%N) - t0) / 1000000000 >= DEADLINE )); then
      hung=1
      break
    fi
    sleep 0.1
  done
  dir="$OUT/iter-$(printf '%03d' "$i")"
  if ((hung)); then
    hangs=$((hangs + 1))
    mkdir -p "$dir"
    mapfile -t kids < <(descendants "$pid")
    {
      echo "launcher $pid; descendants: ${kids[*]}"
      ps -o pid,ppid,stat,pcpu,etime,wchan:32,comm,args -p "$(IFS=,; echo "$pid,${kids[*]}")"
    } >"$dir/ps.txt" 2>&1 || true
    ps -eLo pid,lwp,stat,pcpu,psr,wchan:32,comm >"$dir/ps-threads.txt" 2>&1 || true
    if ((traced < MAX_TRACED)); then
      traced=$((traced + 1))
      for p in "$pid" "${kids[@]}"; do tasks "$dir" s1 "$p"; backtrace "$dir" s1 brief "$p"; done
      if [[ -n "$GDB_EXTRA" ]]; then
        for p in "${kids[@]}"; do
          if grep -q "^$RANK_COMM" /proc/"$p"/comm 2>/dev/null; then
            sudo timeout 120 gdb -p "$p" -batch -nx -x "$GDB_EXTRA" >"$dir/extra-$p.txt" 2>&1 || true
          fi
        done
      fi
      sleep 5
      for p in "$pid" "${kids[@]}"; do tasks "$dir" s2 "$p"; backtrace "$dir" s2 brief "$p"; done
      for p in "${kids[@]}"; do
        if grep -q "^$RANK_COMM" /proc/"$p"/comm 2>/dev/null; then
          backtrace "$dir" full full "$p"
        fi
      done
    fi
    kill -TERM "$pid" 2>/dev/null || true
    sleep 3
    for p in "$pid" "${kids[@]}"; do kill -KILL "$p" 2>/dev/null || true; done
    wait "$pid" 2>/dev/null || true
    mv "$CUR" "$dir/out.txt"
    result=HANG
    rc=-
  else
    rc=0
    wait "$pid" || rc=$?
    if ((rc == 0)) && grep -q "$PASS_RE" "$CUR"; then
      result=PASS
      mv "$CUR" "$OUT/last-pass-out.txt"
    else
      result=FAIL
      mkdir -p "$dir"
      mv "$CUR" "$dir/out.txt"
    fi
  fi
  secs=$(awk -v n="$(( $(date +%s%N) - t0 ))" 'BEGIN { printf "%.2f", n / 1e9 }')
  printf '%d\t%s\t%s\t%s\n' "$i" "$result" "$secs" "$rc" >>"$SUMMARY"
  echo "iter $i: $result in ${secs}s (rc $rc)"
  ran=$i
  if ((MAX_HANGS > 0 && hangs >= MAX_HANGS)); then
    echo "stopping after $hangs hangs"
    break
  fi
done

pass=$(awk -F'\t' '$2 == "PASS"' "$SUMMARY" | wc -l)
fail=$(awk -F'\t' '$2 == "FAIL"' "$SUMMARY" | wc -l)
echo "iterations=$ran pass=$pass fail=$fail hang=$hangs traced=$traced" | tee "$OUT/counts.txt"
