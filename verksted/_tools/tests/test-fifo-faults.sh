#!/usr/bin/env bash
# Usage: test-fifo-faults.sh
# Runs test-rc-run.sh and test-wait-for.sh whole, each with one FIFO partner missing (TEST_FAULT, FIFO_WAIT=2), and checks that the
# file ends non-zero before its own wall-clock limit (TEST_WALL_SECONDS=60, exit 124 when hit), names the failed check, leaves no
# process behind (the run carries FIFO_META_MARK in its environment) and removes its temp dir.
# Faults: oc-missing (the lock directory is gone before replace-lock), no-b-holds (b-holds is not on PATH for replace-lock and
# release-lock), block-dies (the stub block is killed before it writes its ready line), no-ready (the blocking sleep fake never writes FAKE_READY).
# Writes: a temp dir that it removes.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/lib/machine.sh"
. "$HERE/lib/fakes.sh"
wall_clock_guard "$@"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fails=0
check() {
  if [ "$2" != "$3" ]; then
    echo "FAIL $1: got '$2' want '$3'"
    fails=$((fails + 1))
  fi
}

# strays <marker>: the pids of live processes (zombies excluded) whose environment holds FIFO_META_MARK=<marker>
strays() {
  local e p
  for e in /proc/[0-9]*/environ; do
    grep -qzx "FIFO_META_MARK=$1" "$e" 2> /dev/null || continue
    p=${e#/proc/}
    p=${p%/environ}
    [ "$(cut -d' ' -f3 "/proc/$p/stat" 2> /dev/null)" != Z ] && echo "$p"
  done
}

# run_fault <test file> <fault> <check name>...: one whole-file run with the fault set
run_fault() {
  local file=$1 fault=$2 mark out rc n
  shift 2
  mark=$file-$fault-$$-$RANDOM
  out=$T/$fault.out
  rm -rf "$T/tmp"
  mkdir "$T/tmp"
  env -u TEST_WALL_GUARD TMPDIR="$T/tmp" TEST_FAULT="$fault" FIFO_WAIT=2 TEST_WALL_SECONDS=60 FIFO_META_MARK="$mark" \
    bash "$HERE/$file" > "$out" 2>&1
  rc=$?
  check "$fault-exits-non-zero" "$([ "$rc" -ne 0 ] && echo yes || echo no)" yes
  check "$fault-ends-before-the-limit" "$([ "$rc" -ne 124 ] && echo yes || echo no)" yes
  for n in "$@"; do
    check "$fault-names-$n" "$(grep -c "^FAIL $n: " "$out")" 1
  done
  check "$fault-no-stray-process" "$(strays "$mark" | tr '\n' ' ')" ""
  check "$fault-temp-dir-removed" "$(ls -A "$T/tmp" | wc -l | tr -d ' ')" 0
}

run_fault test-rc-run.sh oc-missing lost-replaced-rc
run_fault test-rc-run.sh no-b-holds lost-replaced-rc lost-released-rc
run_fault test-rc-run.sh block-dies term-ready
run_fault test-wait-for.sh no-ready first-wait-ready

if [ "$fails" -ne 0 ]; then
  echo "test-fifo-faults: $fails failed"
  exit 1
fi
echo "test-fifo-faults: ok"
