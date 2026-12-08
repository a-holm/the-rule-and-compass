#!/usr/bin/env bash
# Usage: test-wait-for.sh
# Hermetic test of wait-for.sh: log match, timeout, file, count, custom pattern, pid and exe waits, usage errors, summary on cargo logs.
# Writes: a temp dir that it removes.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/lib/machine.sh"
. "$HERE/lib/fakes.sh"
wall_clock_guard "$@"
W=$HERE/../wait-for.sh
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
export VCLOCK=$T/clock
export RCSR_WAIT_LOCKS=$T/locks
mkdir -p "$T/locks"
fails=0
check() {
  if [ "$2" != "$3" ]; then
    echo "FAIL $1: got '$2' want '$3'"
    fails=$((fails + 1))
  fi
}

# wait-for runs on a virtual clock: every sleep advances it by whole seconds and counts as one poll
mkdir -p "$T/fake"; fake_clock "$T/fake"
w() { PATH="$T/fake:$PATH" RCSR_POLL=1 bash "$W" "$@"; }

# default pattern: the writer appends RC_DONE at virtual second 3
vclock_reset
: > "$T/a.log"
vclock_at 3 "echo 'RC_DONE rc=0 at=x' >> '$T/a.log'"
out=$(w --log "$T/a.log"); rc=$?
check log-rc "$rc" 0
check log-line "$out" 'RC_DONE rc=0 at=x'
check log-polls "$(polls)" 3

# timeout without a match, also for a missing log: one poll per second of the limit
vclock_reset
: > "$T/b.log"
w --log "$T/b.log" --timeout 3 > /dev/null; check timeout-rc "$?" 124
check timeout-polls "$(polls)" 3
vclock_reset; w --log "$T/missing.log" --timeout 1 > /dev/null; check timeout-missing-log "$?" 124
check timeout-missing-log-polls "$(polls)" 1
vclock_reset; w --file "$T/nofile" --timeout 1 > /dev/null; check timeout-file "$?" 124
check timeout-file-polls "$(polls)" 1
vclock_reset; w --count 1 --dir "$T/nodir" --timeout 1 > /dev/null; check timeout-dir "$?" 124
check timeout-dir-polls "$(polls)" 1
vclock_reset; w --log "$T/b.log" --timeout 0 > /dev/null; check timeout-zero "$?" 124
check timeout-zero-polls "$(polls)" 0

# timeout-callers: the timeout is exit 124 with no output; a caller that ends in "; true" or pipes into tail shows exit 0
vclock_reset
: > "$T/tc.log"
out=$(w --log "$T/tc.log" --timeout 3 2>&1); check timeout-callers-bare-rc "$?" 124
check timeout-callers-bare-out "$out" ''
out=$( { w --log "$T/tc.log" --timeout 3; true; } 2>&1); check timeout-callers-true-rc "$?" 0
check timeout-callers-true-out "$out" ''
out=$(w --log "$T/tc.log" --timeout 3 2>&1 | tail -n 1; echo "${PIPESTATUS[0]}")
check timeout-callers-tail-wait-for-rc "$out" 124
rc=$(set +o pipefail; w --log "$T/tc.log" --timeout 3 > /dev/null 2>&1 | tail -n 1 > /dev/null; echo $?); check timeout-callers-tail-rc "$rc" 0

# a shell that waits on nothing else cannot be held by another process name
check no-pgrep "$(grep -vE '^\s*#' "$W" | grep -cE 'pgrep|pkill|ps ')" 0

# custom ERE
printf 'x\nALLDONE 42\n' > "$T/c.log"
vclock_reset
out=$(w --log "$T/c.log" --pattern 'ALLDONE [0-9]+' --timeout 2); rc=$?
check pattern-rc "$rc" 0
check pattern-line "$out" 'ALLDONE 42'
check pattern-polls "$(polls)" 0
vclock_reset; w --log "$T/c.log" --pattern '^RC_DONE' --timeout 1 > /dev/null; check pattern-nomatch "$?" 124
check pattern-nomatch-polls "$(polls)" 1

# --file waits for a non-empty file
vclock_reset
: > "$T/d.done"
vclock_at 2 "echo ok > '$T/d.done'"
w --file "$T/d.done" --timeout 5; rc=$?
check file-rc "$rc" 0
check file-polls "$(polls)" 2

# --count returns once the third file appears
vclock_reset
mkdir "$T/dir"
touch "$T/dir/f1.out" "$T/dir/skip.txt"
vclock_at 1 "touch '$T/dir/f2.out'"
vclock_at 2 "touch '$T/dir/f3.out'"
w --count 3 --dir "$T/dir" --glob '*.out' --timeout 5; rc=$?
check count-rc "$rc" 0
check count-polls "$(polls)" 2

# cargo log: matching line, then the summary block
cat > "$T/e.log" <<'LOG'
running 2 tests
test a ... ok
test b ... ok
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
RC_DONE rc=0 at=2026-11-03T00:00:00Z
LOG
vclock_reset
out=$(w --log "$T/e.log" --timeout 2); rc=$?
check summary-rc "$rc" 0
case $out in
  *'RC_DONE rc=0'*'tests: passed=2 failed=0 ignored=0 results=1/1'*'verdict: ok'*) ;;
  *) echo "FAIL summary-block: $out"; fails=$((fails + 1)) ;;
esac
# no summary for a plain log
vclock_reset
out=$(w --log "$T/c.log" --pattern "ALLDONE" --timeout 2)
check no-summary "$out" 'ALLDONE 42'

# --pid and --exe: a live process times out, an ended one matches, the wait never matches its own command line
# killwait.sh <pid>: TERM, then return once the process is gone or a zombie, so the next poll always sees it ended
printf 'kill "$1"\nwhile [ -r "/proc/$1/stat" ] && [ "$(cut -d" " -f3 "/proc/$1/stat")" != Z ]; do :; done\n' > "$T/killwait.sh"
hold "true"; check pid-hold-ready $? 0
vclock_reset; w --pid "$HOLD_PID" --timeout 2 > /dev/null; check pid-live-rc "$?" 124
check pid-live-polls "$(polls)" 2
vclock_reset; vclock_at 1 "bash $T/killwait.sh $HOLD_PID"
w --pid "$HOLD_PID" --timeout 5 > /dev/null; check pid-ends-rc "$?" 0
check pid-ends-polls "$(polls)" 1
release
gone=$(bash -c 'echo $$')
vclock_reset; w --pid "$gone" --timeout 2 > /dev/null; check pid-gone-rc "$?" 0
check pid-gone-polls "$(polls)" 0
mkdir "$T/bin"
cp "$(command -v tail)" "$T/bin/blocker"
"$T/bin/blocker" -f /dev/null &
bp=$!
vclock_reset; w --exe "$T/bin/blocker" --timeout 2 > /dev/null; check exe-live-rc "$?" 124
check exe-live-polls "$(polls)" 2
vclock_reset; vclock_at 1 "bash $T/killwait.sh $bp"
w --exe "$T/bin/blocker" --timeout 5 > /dev/null; check exe-ends-rc "$?" 0
check exe-ends-polls "$(polls)" 1
kill "$bp" 2> /dev/null
wait "$bp" 2> /dev/null
vclock_reset; w --exe "$T/bin/blocker" --timeout 2 > /dev/null; check exe-self-rc "$?" 0
check exe-self-polls "$(polls)" 0
vclock_reset; w --exe "$T/bin/other" --timeout 2 > /dev/null; check exe-none-rc "$?" 0


# one wait per target: a second wait on a target that a live wait watches exits 3 and names the first pid; another target starts.
# The first wait blocks in its first poll on fifos, so the lock is held at a known point.
mkdir -p "$T/blk"; fake_blocking_sleep "$T/blk"
fifo_make "$T/ready" "$T/go"
first_wait() { # first_wait <wait-for arguments>: starts the blocked first wait in the background; sets first
  FAKE_READY=$T/ready FAKE_GO=$T/go PATH="$T/blk:$PATH" RCSR_POLL=1 bash "$W" "$@" > /dev/null 2>&1 &
  first=$!
  fifo_read "$T/ready" first-wait-ready
}
end_first() { kill "$first" 2> /dev/null; fifo_put "$T/go" go; wait "$first" 2> /dev/null; }
: > "$T/lock1.log"
first_wait --log "$T/lock1.log" --timeout 600
fault no-ready && { end_first; fault_stop; }
vclock_reset
out=$(w --log "$T/lock1.log" --timeout 2 2>&1); rc=$?
check lock-log-rc "$rc" 3
check lock-log-names-pid "$(grep -c "(pid $first)\$" <<<"$out")" 1
out=$(w --log "$T/./lock1.log" --pattern x --timeout 2 2>&1); rc=$?
check lock-log-spelling-rc "$rc" 3
printf 'RC_DONE rc=0 at=x\n' > "$T/lock2.log"
vclock_reset; w --log "$T/lock2.log" --timeout 2 > /dev/null; check lock-other-log-starts "$?" 0
end_first
vclock_reset; w --log "$T/lock1.log" --timeout 1 > /dev/null 2>&1; check lock-released-rc "$?" 124
# the other target kinds lock too
hold "true"; check lock-pid-hold-ready $? 0
first_wait --pid "$HOLD_PID" --timeout 600
vclock_reset; out=$(w --pid "$HOLD_PID" --timeout 2 2>&1); rc=$?
check lock-pid-rc "$rc" 3
check lock-pid-names-pid "$(grep -c "(pid $first)\$" <<<"$out")" 1
end_first
release
first_wait --file "$T/never.done" --timeout 600
vclock_reset; w --file "$T/never.done" --timeout 2 > /dev/null 2>&1; check lock-file-rc "$?" 3
end_first
first_wait --count 2 --dir "$T/nodir" --glob '*.x' --timeout 600
vclock_reset; w --count 2 --dir "$T/nodir" --glob '*.x' --timeout 2 > /dev/null 2>&1; check lock-count-rc "$?" 3
end_first
"$T/bin/blocker" -f /dev/null &
bp2=$!
first_wait --exe "$T/bin/blocker" --timeout 600
vclock_reset; w --exe "$T/bin/blocker" --timeout 2 > /dev/null 2>&1; check lock-exe-rc "$?" 3
end_first
kill "$bp2" 2> /dev/null
wait "$bp2" 2> /dev/null

# a blocking-sleep fake that never writes its ready line ends the read with a named timeout, not a hang
fifo_line "$T/ready" 1; r=$?
check fifo-dead-writer-ready "$([ "$r" -gt 128 ] && echo timeout || echo "rc=$r")" "timeout"

# usage errors
bash "$W" > /dev/null 2>&1; check usage-none "$?" 2
bash "$W" --log a --file b > /dev/null 2>&1; check usage-two-modes "$?" 2
bash "$W" --log a --timeout x > /dev/null 2>&1; check usage-timeout "$?" 2
bash "$W" --count 2 > /dev/null 2>&1; check usage-count-no-dir "$?" 2
bash "$W" --bogus > /dev/null 2>&1; check usage-unknown "$?" 2
bash "$W" --pid abc > /dev/null 2>&1; check usage-pid "$?" 2
bash "$W" --pid 0 > /dev/null 2>&1; check usage-pid-zero "$?" 2
bash "$W" --exe rel/path > /dev/null 2>&1; check usage-exe-relative "$?" 2
bash "$W" --pid 1 --exe /x > /dev/null 2>&1; check usage-pid-and-exe "$?" 2
bash "$W" --log > /dev/null 2>&1; check usage-missing-value "$?" 2
bash "$W" -h > /dev/null 2>&1; check help "$?" 0

if [ "$fails" -ne 0 ]; then
  echo "test-wait-for: $fails failed"
  exit 1
fi
echo "test-wait-for: ok"
