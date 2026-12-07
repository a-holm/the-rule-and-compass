#!/usr/bin/env bash
# Usage: test-build-slot-interrupt.sh
# Runs test-build-slot.sh with its parent job held open (RCSR_TEST_PARENT_HOLD=1), sends SIGTERM to it while the nested command is blocked, and checks that no process naming its private TMPDIR is left after 2 s.
# RCSR_TEST_SCRIPT replaces the script under test; it must sit next to a lib/ directory like this file.
# Writes: a temp dir that it removes. Signals only processes whose command line names that temp dir.
# Exit: 0 no survivor; 1 a survivor, or the nested command never came up.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WAIT=$HERE/../wait-for.sh
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$T"' EXIT
mkdir "$T/tmp"
export T_PRIVATE=$T/tmp RCSR_POLL=0.1

# Prints "<pid> <args>" of every process whose command line names the private TMPDIR. The path is read from the environment so the awk process does not list itself.
named() {
  ps -eo pid=,args= | awk '$1 != ENVIRON["SELF"] && index($0, ENVIRON["T_PRIVATE"]) { print }'
}
export SELF=$$

TMPDIR=$T/tmp RCSR_TEST_PARENT_HOLD=1 RCSR_TEST_READY_FILE=$T/ready bash "${RCSR_TEST_SCRIPT:-$HERE/test-build-slot.sh}" > "$T/out" 2>&1 &
runner=$!
if ! "$WAIT" --file "$T/ready" --timeout 60 > /dev/null 2>&1; then
  echo "FAIL nested command never came up"
  kill "$runner" 2> /dev/null
  cat "$T/out"
  exit 1
fi
kill -TERM "$runner"
"$WAIT" --pid "$runner" --timeout 30 > /dev/null 2>&1
wait "$runner" 2> /dev/null
listed=$(named)
survivors=
while read -r pid args; do
  [ -n "$pid" ] || continue
  "$WAIT" --pid "$pid" --timeout 2 > /dev/null 2>&1 && continue
  survivors+="$pid $args"$'\n'
  kill -KILL "$pid" 2> /dev/null
done <<< "$listed"
n=$(printf '%s' "$survivors" | grep -c . || true)
printf '%s' "$survivors"
echo "survivors=$n"
[ "$n" -eq 0 ]
