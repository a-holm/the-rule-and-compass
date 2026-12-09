#!/usr/bin/env bash
# Usage: test-build-slot.sh
# Hermetic test of machine/build-slot.sh: a call inside a slot job runs in the held slot (one slot, two jobs, PAUSE),
# an fd 8 on a foreign file takes the normal path, a plain call, the wait lines (holder shown, cut at 80 characters, free, unreadable lock table),
# and the 7200 s deadline of a call that is not nested.
# Writes: a temp dir that it removes. Never touches the real slots: RCSR_BUILD_SLOT_DIR and RCSR_TEST_PAUSE point into it.
# Hooks for test-build-slot-interrupt.sh: RCSR_TEST_PARENT_HOLD=1 keeps the parent job of nested-keeps-lock open until it is killed; RCSR_TEST_READY_FILE names a file that gets a line when the nested command is up.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/lib/machine.sh"
. "$HERE/lib/fakes.sh"
T=$(mktemp -d)
BG_PIDS=()
trap '[ -z "${HOLD_PID:-}" ] || kill "$HOLD_PID" 2> /dev/null; for p in "${BG_PIDS[@]}"; do kill -KILL -- "-$p" 2> /dev/null; done; rm -rf "$T"' EXIT
export VCLOCK=$T/clock
unset RCSR_BUILD_SLOTS RCSR_BUILD_SLOTS_DISCORD RCSR_CPUS RCSR_CPUS_DISCORD
fails=0
check() {
  if [ "$2" != "$3" ]; then
    echo "FAIL $1: got '$2' want '$3'"
    fails=$((fails + 1))
  fi
}

mkdir -p "$T/fake" "$T/m" "$T/slots"
cp "${RCSR_TEST_BUILD_SLOT:-$HERE/../machine/build-slot.sh}" "$T/m/build-slot.sh"
printf '#!/bin/sh\nexit 1\n' > "$T/m/desktop-busy.sh"
S=$T/m/build-slot.sh
fake_clock "$T/fake"
for c in taskset chrt nice ionice; do
  printf '#!/bin/sh\nshift 2\nexec "$@"\n' > "$T/fake/$c"
done
chmod +x "$T/fake/"* "$T/m/desktop-busy.sh"
slot() {
  PATH="$T/fake:$PATH" RCSR_BUILD_SLOT_DIR=$T/slots RCSR_TEST_PAUSE=$T/PAUSE RCSR_BUILD_MIN_AVAIL_KB=0 \
    RCSR_BUILD_SLOTS=${RCSR_BUILD_SLOTS:-1} RCSR_BUILD_SLOTS_DISCORD=1 RCSR_CPUS=0 bash "$S" "$@"
}
inner="bash '$S' true; echo inner=\$?"

# nested-one-slot: the inner call runs in the held slot, no second slot, no poll
vclock_reset
out=$(RCSR_BUILD_SLOTS=1 slot bash -c "$inner" 2> "$T/err"); rc=$?
check nested-one-slot-rc "$rc" 0
check nested-one-slot-inner "$out" inner=0
check nested-one-slot-line "$(grep -c '^\[build-slot\] nested in slot1.lock: true$' "$T/err")" 1
check nested-one-slot-held "$(grep -c 'slot 1/1 held' "$T/err")" 1
check nested-one-slot-polls "$(polls)" 0

# nested-two-jobs: two jobs one after the other beside an outside holder of slot 2
vclock_reset
hold "exec 9> $(printf %q "$T/slots/slot2.lock") && flock 9"; check nested-two-jobs-holder $? 0
for j in 1 2; do
  out=$(RCSR_BUILD_SLOTS=2 slot bash -c "$inner" 2> "$T/err$j"); check "nested-two-jobs-rc$j" "$?" 0
  check "nested-two-jobs-inner$j" "$out" inner=0
  check "nested-two-jobs-line$j" "$(grep -c 'nested in slot1.lock' "$T/err$j")" 1
done
release
check nested-two-jobs-polls "$(polls)" 0

# nested-pause: the PAUSE wait comes before the nested check
vclock_reset
vclock_at 30 "rm -f '$T/PAUSE'"
out=$(RCSR_BUILD_SLOTS=1 slot bash -c "touch '$T/PAUSE'; $inner" 2> "$T/err"); rc=$?
check nested-pause-rc "$rc" 0
check nested-pause-inner "$out" inner=0
check nested-pause-waited "$(grep -c 'paused while' "$T/err")" 1
check nested-pause-polls "$(polls)" 1
rm -f "$T/PAUSE"

# fd8-other-file: fd 8 on a file outside the slot directory takes the normal path
vclock_reset
out=$( exec 8> "$T/other"; RCSR_BUILD_SLOTS=1 slot bash -c 'echo ran' 2> "$T/err" ); rc=$?
check fd8-other-file-rc "$rc" 0
check fd8-other-file-out "$out" ran
check fd8-other-file-held "$(grep -c 'slot 1/1 held' "$T/err")" 1
check fd8-other-file-nested "$(grep -c 'nested in' "$T/err")" 0
check fd8-other-file-polls "$(polls)" 0

# slot directory given through a symlink: physical paths are compared
ln -s "$T/slots" "$T/slots-link"
vclock_reset
out=$(RCSR_BUILD_SLOT_DIR=$T/slots-link RCSR_BUILD_SLOTS=1 slot bash -c "$inner" 2> "$T/err"); rc=$?
check symlink-inner "$out" inner=0
check symlink-line "$(grep -c 'nested in slot1.lock' "$T/err")" 1

# fd8-other-slot-dir: fd 8 on a slot-named file in another directory takes the normal path
mkdir -p "$T/other-slots"
vclock_reset
out=$( exec 8> "$T/other-slots/slot1.lock"; RCSR_BUILD_SLOTS=1 slot bash -c 'echo ran' 2> "$T/err" ); rc=$?
check fd8-other-slot-dir-out "$out" ran
check fd8-other-slot-dir-held "$(grep -c 'slot 1/1 held' "$T/err")" 1
check fd8-other-slot-dir-nested "$(grep -c 'nested in' "$T/err")" 0

# fd8-held-elsewhere: fd 8 on slot 1 whose lock another open file description holds; the call must not run in it
vclock_reset
hold "exec 9> $(printf %q "$T/slots/slot1.lock") && flock 9"; check fd8-held-elsewhere-holder $? 0
out=$( exec 8> "$T/slots/slot1.lock"; RCSR_BUILD_SLOTS=2 slot bash -c 'echo ran' 2> "$T/err" ); rc=$?
release
check fd8-held-elsewhere-out "$out" ran
check fd8-held-elsewhere-slot2 "$(grep -c 'slot 2/2 held' "$T/err")" 1
check fd8-held-elsewhere-nested "$(grep -c 'nested in' "$T/err")" 0

# nested-keeps-lock: the nested command keeps the slot after its parent job ended, until it ends itself
vclock_reset
fifo_make "$T/up" "$T/go"
parent_hold=
[ -z "${RCSR_TEST_PARENT_HOLD:-}" ] || { mkfifo "$T/hold"; parent_hold=". \"$FIFO_LIB\"; fifo_line \"$T/hold\"; "; }
set -m
( RCSR_BUILD_SLOTS=1 slot bash -c "bash '$S' bash -c '. \"$FIFO_LIB\"; fifo_put \"$T/up\" up; fifo_line \"$T/go\"' & ${parent_hold}exit 0" > /dev/null 2> "$T/err" ) &
parent=$!
set +m
BG_PIDS+=("$parent")
fifo_read "$T/up" nested-up
[ -z "${RCSR_TEST_READY_FILE:-}" ] || echo up > "$RCSR_TEST_READY_FILE"
wait "$parent"
flock -n "$T/slots/slot1.lock" true; check nested-keeps-lock-held $? 1
fifo_put "$T/go" go
flock "$T/slots/slot1.lock" true; check nested-keeps-lock-freed $? 0
check nested-keeps-lock-line "$(grep -c 'nested in slot1.lock' "$T/err")" 1

# plain: one call, no job around it
vclock_reset
slot bash -c 'exit 7' 2> "$T/err"; rc=$?
check plain-rc "$rc" 7
check plain-held "$(grep -c '^\[build-slot\] slot 1/1 held: bash -c exit 7$' "$T/err")" 1
check plain-nested "$(grep -c 'nested in' "$T/err")" 0

# killwait.sh <pid>: TERM, then return once the process is gone or a zombie, so its locks are released
printf 'kill "$1"\nwhile [ -r "/proc/$1/stat" ] && [ "$(cut -d" " -f3 "/proc/$1/stat")" != Z ]; do :; done\n' > "$T/killwait.sh"

# wait-line-long-command: the command line in the line is cut to 80 characters
vclock_reset
long=$(printf 'x%.0s' $(seq 1 100))
exec {HOLD_FD}< <(exec 9> "$T/slots/slot1.lock" && flock 9 && echo ready && exec -a "$long" tail -f /dev/null)
HOLD_PID=$!
hold_ready
vclock_at 5 "bash '$T/killwait.sh' $HOLD_PID"
RCSR_BUILD_SLOTS=1 slot true 2> "$T/err"; rc=$?
release
check wait-line-long-command-rc "$rc" 0
check wait-line-long-command-cut "$(grep -c "(x\{80\})\$" "$T/err")" 1

# wait-line-free-holder: the holder ends between the failed flock and the read of the holders; the line says free
# and the job takes the slot at the next poll. The wrapper around flock stands in for that gap.
mkdir -p "$T/ff"
printf '#!/usr/bin/env bash\n%q "$@"\nrc=$?\nif [ "$rc" -ne 0 ] && [ ! -e "$FF_DONE" ]; then : > "$FF_DONE"; bash %q "$FF_PID"; fi\nexit $rc\n' \
  "$(command -v flock)" "$T/killwait.sh" > "$T/ff/flock"
chmod +x "$T/ff/flock"
vclock_reset
hold "exec 9> $(printf %q "$T/slots/slot1.lock") && flock 9"; check wait-line-free-holder-holder $? 0
out=$(FF_DONE=$T/ff.done FF_PID=$HOLD_PID PATH="$T/ff:$PATH" RCSR_BUILD_SLOTS=1 slot bash -c 'echo ran' 2> "$T/err"); rc=$?
release
check wait-line-free-holder-rc "$rc" 0
check wait-line-free-holder-out "$out" ran
check wait-line-free-holder-line "$(grep -c '^\[build-slot\] waiting for a slot: 0 s so far, 1 slot(s) in force: slot1 free$' "$T/err")" 1
check wait-line-free-holder-held "$(grep -c 'slot 1/1 held' "$T/err")" 1
check wait-line-free-holder-polls "$(polls)" 1

# wait-line-no-proc-locks: an unreadable lock table gives "holder unknown" and leaves the job's exit code alone
vclock_reset
hold "exec 9> $(printf %q "$T/slots/slot1.lock") && flock 9"; check wait-line-no-proc-locks-holder $? 0
vclock_at 5 "bash '$T/killwait.sh' $HOLD_PID"
RCSR_PROC_LOCKS=$T/no-such-locks RCSR_BUILD_SLOTS=1 slot bash -c 'exit 3' 2> "$T/err"; rc=$?
release
check wait-line-no-proc-locks-rc "$rc" 3
check wait-line-no-proc-locks-line "$(grep -c '^\[build-slot\] waiting for a slot: 0 s so far, 1 slot(s) in force: holder unknown$' "$T/err")" 1
check wait-line-no-proc-locks-polls "$(polls)" 1

# gave-up-unchanged and wait-line: a slot held from outside gives up at the deadline, 7200 s in 5 s polls; the line comes
# at the first round and once per 600 s after it, each with the holder
vclock_reset
hold "exec 9> $(printf %q "$T/slots/slot1.lock") && flock 9"; check gave-up-holder $? 0
RCSR_BUILD_SLOTS=1 slot true 2> "$T/err"; rc=$?
holder=$HOLD_PID; hcmd=$(tr "\0" " " < "/proc/$HOLD_PID/cmdline" | sed "s/ *$//")
check wait-line-holder-cmd-read "${hcmd:+ok}" ok
release
check gave-up-unchanged-rc "$rc" 75
check gave-up-unchanged-polls "$(polls)" 1440
check gave-up-unchanged-msg "$(grep -c 'gave up waiting' "$T/err")" 1
check wait-line-count "$(grep -c '^\[build-slot\] waiting for a slot:' "$T/err")" 12
check wait-line-first "$(grep -m 1 '^\[build-slot\] waiting for a slot:' "$T/err")" \
  "[build-slot] waiting for a slot: 0 s so far, 1 slot(s) in force: slot1 held by pid $holder ($hcmd)"
check wait-line-second "$(grep '^\[build-slot\] waiting for a slot:' "$T/err" | sed -n 2p | cut -d, -f1)" \
  '[build-slot] waiting for a slot: 600 s so far'
check wait-line-last "$(grep '^\[build-slot\] waiting for a slot:' "$T/err" | tail -n 1 | cut -d, -f1)" \
  '[build-slot] waiting for a slot: 6600 s so far'
check wait-line-same-holder "$(grep -c "slot1 held by pid $holder ($hcmd)\$" "$T/err")" 12

if [ "$fails" -ne 0 ]; then
  echo "$fails failure(s)"
  exit 1
fi
echo "test-build-slot: ok"
