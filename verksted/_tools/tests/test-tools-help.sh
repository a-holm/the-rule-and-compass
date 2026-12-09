#!/usr/bin/env bash
# Usage: test-tools-help.sh
# Hermetic test with an empty local area (no machine.md): every top-level tool of _tools/ exits 0 on -h, rc-run.sh refuses to run and names GATES,
# and crate-dir.sh still prints a crate path. A sourced file (line 2 starts with `# Sourced`) is not a tool.
# Writes: a temp dir that it removes.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TOOLS=$HERE/..
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fails=0
check() {
  local name=$1 got=$2 want=$3
  if [ "$got" != "$want" ]; then
    echo "FAIL $name: got '$got' want '$want'"
    fails=$((fails + 1))
  else
    echo "ok case $name"
  fi
}
mkdir -p "$T/empty"
# Every key and override that could stand in for machine.md is cleared.
bare() {
  env -u RCSR_GATES -u RCSR_MACHINE_DIR -u RCSR_SANITIZER -u RCSR_BASE -u RCSR_SLOT_SCRIPT -u RCSR_LOCK_SCRIPT -u RCSR_CRATE \
    -u NOTES_DIR -u DATA_ROOT -u MEM RCSR_LOCAL="$T/empty" "$@" < /dev/null
}

n=0
for f in "$TOOLS"/*.sh; do
  name=$(basename "$f")
  case $(sed -n 2p "$f") in "# Sourced"*) continue ;; esac
  n=$((n + 1))
  bare bash "$f" -h > "$T/out" 2> "$T/err"
  check "help-$name" "$?" "0"
done
check tools-found "$([ "$n" -ge 20 ] && echo many || echo "$n")" "many"

bare bash "$TOOLS/rc-run.sh" cpu "$T" 1 t -- true > "$T/out" 2> "$T/err"
check rc-run-exit "$?" "2"
check rc-run-names-GATES "$(grep -c 'key GATES missing' "$T/err")" "1"

mkdir -p "$T/wt/pkg"
printf '[package]\nname = "rule-and-compass"\nversion = "0.1.0"\n' > "$T/wt/pkg/Cargo.toml"
check crate-dir-no-machine "$(bare bash "$TOOLS/crate-dir.sh" "$T/wt" 2> /dev/null; echo "rc=$?")" "$T/wt/pkg
rc=0"

if [ "$fails" -ne 0 ]; then
  echo "$fails failed"
  exit 1
fi
echo "all passed"
