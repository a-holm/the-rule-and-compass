#!/usr/bin/env bash
# Up to RCSR_BUILD_SLOTS concurrent builds machine-wide (default 3), at the lowest
# CPU and I/O priority, and only while enough memory is free. Builds use the CPU
# only; tests and benchmarks use one-full-suite.sh, one at a time.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
DIR="${RCSR_BUILD_SLOT_DIR:-$HERE/build-slots}"
PAUSE="${RCSR_TEST_PAUSE:-$HERE/PAUSE}"
MIN_KB="${RCSR_BUILD_MIN_AVAIL_KB:-8388608}"
mkdir -p "$DIR"
if [ -e "$PAUSE" ]; then
  echo "[build-slot] paused while $PAUSE exists; waiting" >&2
  while [ -e "$PAUSE" ]; do sleep 30; done
fi
# Called from inside a slot job: fd 8 is inherited and the lock belongs to that open file description, so a
# second open of the slot file would wait for another slot. Run the command in the slot already held.
held=$(readlink "/proc/$$/fd/8" 2> /dev/null || true)
case "$held" in
  "$(cd "$DIR" && pwd -P)"/slot[0-9]*.lock)
    if flock -n 8; then
      echo "[build-slot] nested in ${held##*/}: $*" >&2
      exec "$@"
    fi ;;
esac
PROC_LOCKS="${RCSR_PROC_LOCKS:-/proc/locks}"
DIR_P=$(cd "$DIR" && pwd -P)
# The pid in a /proc/locks row is the exited flock child, so the row only tells held from free; the holder is the
# oldest process with the slot file open.
slot_holders() {
  local i ino file pid best= best_t= t cmd out=
  if [ ! -r "$PROC_LOCKS" ]; then echo "holder unknown"; return; fi
  for i in $(seq 1 "$1"); do
    file=$DIR_P/slot$i.lock
    ino=$(stat -c %i "$file" 2> /dev/null || true)
    if [ -z "$ino" ] || ! awk -v ino="$ino" '$2 == "FLOCK" && $6 ~ (":" ino "$") { f = 1 } END { exit !f }' "$PROC_LOCKS"; then
      out+="${out:+, }slot$i free"
      continue
    fi
    best=; best_t=
    for pid in $(find /proc/[0-9]*/fd -maxdepth 1 -lname "$file" 2> /dev/null | cut -d/ -f3 | sort -un || true); do
      t=$(sed 's/.*) //' "/proc/$pid/stat" 2> /dev/null | cut -d" " -f20 || true)
      [ -n "$t" ] || continue
      if [ -z "$best_t" ] || [ "$t" -lt "$best_t" ]; then best=$pid; best_t=$t; fi
    done
    if [ -z "$best" ]; then out+="${out:+, }slot$i held, pid not found"; continue; fi
    cmd=$(tr '\0' ' ' < "/proc/$best/cmdline" 2> /dev/null | cut -c1-80 | sed 's/ *$//' || true)
    out+="${out:+, }slot$i held by pid $best ($cmd)"
  done
  echo "$out"
}
start=$(date +%s)
deadline=$(( start + 7200 ))
next_report=$start
while :; do
  avail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
  # The desktop has priority: while it streams video, allow fewer concurrent builds.
  if "$HERE/desktop-busy.sh"; then N="${RCSR_BUILD_SLOTS_DISCORD:-1}"; else N="${RCSR_BUILD_SLOTS:-3}"; fi
  if [ "$avail" -ge "$MIN_KB" ]; then
    for i in $(seq 1 "$N"); do
      exec 8>"$DIR/slot$i.lock"
      if flock -n 8; then
        echo "[build-slot] slot $i/$N held: $*" >&2
        echo 19 > /proc/self/autogroup 2>/dev/null || true
        # While the desktop streams video, keep cores 0 and 1 (and their hyperthreads) free.
        if "$HERE/desktop-busy.sh"; then cpus="${RCSR_CPUS_DISCORD:-2,3,6,7}"; else cpus="${RCSR_CPUS:-0-7}"; fi
        export RUST_TEST_THREADS="${RUST_TEST_THREADS:-4}"
        exec taskset -c "$cpus" chrt -i 0 nice -n 19 ionice -c 3 "$@"
      fi
      exec 8>&-
    done
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then echo "[build-slot] gave up waiting" >&2; exit 75; fi
  now=$(date +%s)
  if [ "$now" -ge "$next_report" ]; then
    echo "[build-slot] waiting for a slot: $(( now - start )) s so far, $N slot(s) in force: $(slot_holders "$N")" >&2
    next_report=$(( next_report + 600 ))
  fi
  sleep 5
done
