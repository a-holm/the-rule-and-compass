#!/usr/bin/env bash
# Sourced by verksted/_tools/tests/test-*.sh; not run.
# Writes: fake commands into the directory each fake_* function gets; the clock files under $VCLOCK.
# Stand-ins for real timers, so a script test counts events instead of reading the wall clock.
# A script test never reaches the real machine directory: a test that needs one sets RCSR_MACHINE_DIR itself.
export RCSR_MACHINE_DIR=/nonexistent-machine-dir
export RCSR_TEST_LOCK=/nonexistent-machine-dir/full-suite.lock
FIFO_LIB=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/fifo.sh
export FIFO_LIB
. "$FIFO_LIB"

# fake_timeout <dir>: <dir>/timeout appends "<limit> <cmd...>" to $FAKE_TIMEOUT_LOG and the -k value, when given, to
# $FAKE_TIMEOUT_LOG.kill. A command named hang stands for one that never ends: exit 124 without running it. Any other
# command runs in place of the real timeout.
fake_timeout() {
  cat > "$1/timeout" <<'FAKE'
#!/usr/bin/env bash
if [ "$1" = -k ]; then
  echo "$2" >> "${FAKE_TIMEOUT_LOG:?}.kill"
  shift 2
fi
echo "$*" >> "${FAKE_TIMEOUT_LOG:?}"
shift
[ "$(basename "$1")" = hang ] && exit 124
exec "$@"
FAKE
  chmod +x "$1/timeout"
}

# fake_clock <dir>: <dir>/sleep and <dir>/date share a virtual clock in the directory $VCLOCK. sleep adds its
# argument, rounded up and at least 1, to $VCLOCK/now, counts the call in $VCLOCK/polls, then runs once every line
# "<t> <command>" of $VCLOCK/events whose t has been reached. date +%s prints now; any other date call is the real one.
fake_clock() {
  cat > "$1/sleep" <<'FAKE'
#!/usr/bin/env bash
d=${VCLOCK:?}
s=${1%%.*}
[ "$1" = "$s" ] || s=$((${s:-0} + 1))
[ "${s:-0}" -ge 1 ] || s=1
now=$(( $(cat "$d/now") + s ))
echo "$now" > "$d/now"
echo $(( $(cat "$d/polls") + 1 )) > "$d/polls"
i=0
while IFS= read -r line; do
  i=$((i + 1))
  [ "${line%% *}" -le "$now" ] || continue
  grep -qx "$i" "$d/fired" && continue
  echo "$i" >> "$d/fired"
  bash -c "${line#* }"
done < "$d/events"
FAKE
  printf '#!/usr/bin/env bash\n[ "${1:-}" = +%%s ] && exec cat "${VCLOCK:?}/now"\nexec %q "$@"\n' "$(command -v date)" > "$1/date"
  chmod +x "$1/sleep" "$1/date"
}
vclock_reset() { mkdir -p "$VCLOCK"; echo 0 > "$VCLOCK/now"; echo 0 > "$VCLOCK/polls"; : > "$VCLOCK/events"; : > "$VCLOCK/fired"; }
vclock_at() { printf '%s %s\n' "$1" "$2" >> "$VCLOCK/events"; }
polls() { cat "$VCLOCK/polls"; }

# fake_slot_sleep <dir> <count-file>: <dir>/sleep counts its calls in <count-file>. The first call releases the lock the
# test holds on fd 9 (flock -u acts on the shared open file description). Past 20 calls it fails, which ends
# build-slot.sh under its set -e: a counted guard against a slot that never frees.
fake_slot_sleep() {
  cat > "$1/sleep" <<FAKE
#!/usr/bin/env bash
n=\$(( \$(cat "$2" 2>/dev/null || echo 0) + 1 ))
echo "\$n" > "$2"
[ "\$n" -le 20 ] || exit 1
[ "\$n" -ne 1 ] || flock -u 9
FAKE
  chmod +x "$1/sleep"
}

# hold_ready: reads the holder's first line from $HOLD_FD, waiting at most FIFO_WAIT seconds (default 30). Returns 0 when it is ready.
hold_ready() {
  local line=
  read -t "${FIFO_WAIT:-30}" -r line <&"$HOLD_FD"
  [ "$line" = ready ]
}

# hold <commands>: runs <commands> in a process substitution, then prints ready and execs the blocker there, so the
# holder keeps its cwd, its locks and its pid. Sets HOLD_PID and HOLD_FD. Returns 0 once the holder printed ready,
# 1 when it ended first (end of file) or printed nothing within FIFO_WAIT seconds.
hold() {
  exec {HOLD_FD}< <(eval "$1" && echo ready && exec sleep infinity)
  HOLD_PID=$!
  hold_ready
}
release() {
  kill "$HOLD_PID" 2> /dev/null
  wait "$HOLD_PID" 2> /dev/null
  exec {HOLD_FD}<&-
  HOLD_PID=
}

# fake_blocking_sleep <dir>: <dir>/sleep tells the test that the caller reached its first sleep (a line in the fifo
# $FAKE_READY), then blocks until a line arrives in the fifo $FAKE_GO (exit 98 after FIFO_WAIT seconds). The test body made both with fifo_make. A test uses it to hold one wait-for.sh process
# at a known point while it starts a second one.
fake_blocking_sleep() {
  cat > "$1/sleep" <<'FAKE'
#!/usr/bin/env bash
. "$FIFO_LIB"
fault no-ready || fifo_put "${FAKE_READY:?}" ready
fifo_line "${FAKE_GO:?}" || { echo "fifo-timeout: blocking sleep got no go line" >&2; exit 98; }
FAKE
  chmod +x "$1/sleep"
}

# FAKE_LIB_KEYS: the four keys lib.sh reads; a machine.md written by a test starts with them.
FAKE_LIB_KEYS=$'- GATES: /nonexistent-gates\n- MACHINE_SCRIPTS: /nonexistent-machine-dir\n- SANITIZER: /nonexistent-sanitizer/compute-sanitizer\n- CUDA_ARCH: sm_86\n'

# fake_machine <dir> <local dir>: <dir>/taskset records its mask argument (the value after -c) in "<dir>/taskset.mask" and runs the
# rest; <local dir>/machine.md holds the keys rc-run.sh reads (PIN_CORES_BUILD 0,1, PIN_CORES_BUSY 0, BUILD_JOBS 2).
fake_machine() {
  printf '#!/usr/bin/env bash\necho "$2" >> %q\nshift 2\nexec "$@"\n' "$1/taskset.mask" > "$1/taskset"
  chmod +x "$1/taskset"
  mkdir -p "$2"
  printf -- '%s- PIN_CORES_BUILD: 0,1\n- PIN_CORES_BUSY: 0\n- BUILD_JOBS: 2\n' "$FAKE_LIB_KEYS" > "$2/machine.md"
}
