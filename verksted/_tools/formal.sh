#!/usr/bin/env bash
# Usage: formal.sh <worktree> <tag>
# The formal step of the full gate on an integration tip: toolchain check, source rules, Lean build with warnings as
# errors, trust audit and theorem inventory, kernel replay, golden vectors, bulk vectors from the release build.
# When formal/math exists: shared Lake packages, Mathlib package build (no source build of Mathlib), audit, inventory, kernel replay.
# When formal/float exists: its shared Lake packages, build with warnings as errors (no source build of Mathlib), audit, inventory, kernel replay.
# Takes the build slot itself; inside a slot job it runs in the held slot.
# Every Lean and cargo command runs through the build slot. No network. No skip mode: a missing toolchain is exit 3.
# The Lean tools come from the directory of machine key ELAN_BIN (override: RCSR_ELAN_BIN).
# Prints: one line per step `<step>: ok|FAILED`, then
#   formal: theorems=<n> bv_decide=<n> vectors=<n> mismatches=<n> lean=<release> mathlib=<revision or none>
#   tested: <sha>
# Writes: $D/<tag>-formal.log (every step under a `=== <step> ===` header), $D/<tag>-formal-theorems.txt (the audit output), $D/<tag>-formal-theorems-math.txt and $D/<tag>-formal-math-build.txt (math package), $D/<tag>-formal-theorems-float.txt and $D/<tag>-formal-float-build.txt (float package)
# Exit: 0 every step passed; 1 a step failed; 2 usage; 3 the toolchain or its release is missing, or the math or float package has no shared Lake packages (formal-packages.sh exit 3).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
esac
[ $# -eq 2 ] || { usage >&2; exit 2; }
need_machine GATES MACHINE_SCRIPTS
W=$1
T=$2
C=$(crate_dir "$W") || { echo "formal: no single engine crate under $W" >&2; exit 2; }
D=${RCSR_GATE_DIR:-$GATES}
[ -d "$D" ] || { echo "gate dir $D missing; link it to the log directory or set RCSR_GATES" >&2; exit 1; }
F=$W/formal
CORE=$F/core
log=$D/$T-formal.log
: > "$log"

jobs=$(machine_key BUILD_JOBS) || exit 2
ELAN=${RCSR_ELAN_BIN:-}
[ -n "$ELAN" ] || ELAN=$(machine_key ELAN_BIN) || { echo "formal: machine key ELAN_BIN is not set (the directory that holds lake and elan)" >&2; exit 3; }
[ -x "$ELAN/lake" ] && [ -x "$ELAN/elan" ] || { echo "formal: no lake or elan in $ELAN (machine key ELAN_BIN)" >&2; exit 3; }
release=$(tr -d '[:space:]' < "$CORE/lean-toolchain" 2> /dev/null)
[ -n "$release" ] || { echo "formal: $CORE/lean-toolchain is missing or empty" >&2; exit 1; }
"$ELAN/elan" toolchain list | grep -qF "$release" || { echo "formal: toolchain $release is not installed; run: elan toolchain install $release" >&2; exit 3; }

bad=0
# run <step> <command>: the command through the build slot, output appended to the log
run() {
  local name=$1 rc
  shift
  echo "=== $name ===" >> "$log"
  "$B" bash -c "$1" >> "$log" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ]; then echo "$name: ok"; else echo "$name: FAILED (rc=$rc)"; bad=1; fi
  return "$rc"
}
# note <step> <rc>: result of a check that ran in this shell
note() {
  if [ "$2" -eq 0 ]; then echo "$1: ok"; else echo "$1: FAILED"; bad=1; fi
}
lean="cd '$CORE' && PATH='$ELAN':\$PATH"

# 1. the packages share one toolchain release
rc=0
echo "=== toolchain ===" >> "$log"
if [ -f "$F/math/lean-toolchain" ]; then cmp "$CORE/lean-toolchain" "$F/math/lean-toolchain" >> "$log" 2>&1 || rc=1; fi
if [ -f "$F/float/lean-toolchain" ]; then cmp "$CORE/lean-toolchain" "$F/float/lean-toolchain" >> "$log" 2>&1 || rc=1; fi
note toolchain "$rc"

# 2. source rules
rc=0
echo "=== source-rules ===" >> "$log"
if grep -rnwE 'sorry|axiom|native_decide|implemented_by|extern|unsafe|csimp|opaque' --include='*.lean' --exclude-dir=.lake "$F" >> "$log"; then rc=1; fi
if grep -rnw 'bv_decide' --include='*.lean' --exclude-dir=.lake "$F" | grep -v -e "^$CORE/Audit.lean:" -e "^$F/math/Audit.lean:" -e "^$CORE/RcsrCore/Prim.lean:[0-9]*:macro \"rcsr_bv\"" >> "$log"; then rc=1; fi
modules=()
while IFS= read -r f; do
  m=${f#"$CORE"/}; m=${m%.lean}; m=${m//\//.}
  modules+=("$m")
  grep -qx "import $m" "$CORE/RcsrCore.lean" || { echo "$f is not imported by RcsrCore.lean" >> "$log"; rc=1; }
done < <(find "$CORE/RcsrCore" -name '*.lean' | LC_ALL=C sort)
if [ -d "$F/math/RcsrMath" ]; then
  while IFS= read -r f; do
    m=${f#"$F/math"/}; m=${m%.lean}; m=${m//\//.}
    grep -qx "import $m" "$F/math/RcsrMath.lean" || { echo "$f is not imported by RcsrMath.lean" >> "$log"; rc=1; }
  done < <(find "$F/math/RcsrMath" -name '*.lean' | LC_ALL=C sort)
fi
if [ -d "$F/float/RcsrFloat" ]; then
  while IFS= read -r f; do
    m=${f#"$F/float"/}; m=${m%.lean}; m=${m//\//.}
    grep -qx "import $m" "$F/float/RcsrFloat.lean" || { echo "$f is not imported by RcsrFloat.lean" >> "$log"; rc=1; }
  done < <(find "$F/float/RcsrFloat" -name '*.lean' | LC_ALL=C sort)
fi
note source-rules "$rc"

# 3. build, warnings are errors
run build "$lean timeout -k $KILL_AFTER 3000 lake build --wfail"

# 4. trust audit and theorem inventory
inv=$D/$T-formal-theorems.txt
run audit "$lean timeout -k $KILL_AFTER 1500 lake env lean --run Audit.lean > '$inv'"
rc=0
echo "=== inventory ===" >> "$log"
diff "$inv" "$F/THEOREMS.txt" >> "$log" 2>&1 || rc=1
note inventory "$rc"

# 5. kernel replay, one module per call
for m in "${modules[@]}"; do
  run "replay-$m" "$lean timeout -k $KILL_AFTER 900 lake env leanchecker $m"
done

# 6. golden vectors
check=$CORE/.lake/build/bin/rcsr_model_check
run golden "'$check' '$F'/vectors/golden/*.vec"

# 7. bulk vectors from the release build of this tree
vec=$(mktemp -d "$D/$T-formal-vec.XXXXXX")
trap 'rm -rf "$vec"' EXIT
seed=$((16#$(git -C "$W" rev-parse HEAD | cut -c1-15)))
run bulk-build "cd '$C' && CARGO_BUILD_JOBS=$jobs timeout -k $KILL_AFTER 5400 cargo build --release --bin rcsr-formal-vectors"
run bulk-write "'$C/target/release/rcsr-formal-vectors' --bulk '$vec' --count 400000 --seed $seed"
run bulk "'$check' '$vec'/*.vec"

# 8. math package: shared packages, build without a source build of Mathlib, audit, inventory
mathlib=none
if [ -f "$F/math/lakefile.toml" ]; then
  mathlib=$(awk '/"rev":/ { gsub(/[",]/, "", $2); rev = $2 } /"name": "mathlib"/ { print substr(rev, 1, 12); exit }' "$F/math/lake-manifest.json" 2> /dev/null)
  mathlib=${mathlib:-unknown}
  echo "=== math-packages ===" >> "$log"
  "${RCSR_FORMAL_PACKAGES:-$(dirname "${BASH_SOURCE[0]}")/formal-packages.sh}" "$W" >> "$log" 2>&1
  rc=$?
  if [ "$rc" -eq 3 ]; then
    echo "math-packages: FAILED (rc=3; no shared Lake packages, see $log)"
    tail -n 8 "$log" >&2
    exit 3
  fi
  note math-packages "$rc"
  MATH=$F/math
  lock=$(dirname "$(readlink -f "$MATH/.lake/packages")")/build.lock
  mb=$D/$T-formal-math-build.txt
  mlean="cd '$MATH' && PATH='$ELAN':\$PATH"
  run math-build "$mlean flock '$lock' timeout -k $KILL_AFTER 3000 lake build > '$mb' 2>&1; rc=\$?; cat '$mb'; [ \$rc -eq 0 ] || exit \$rc; if grep -q 'Built Mathlib\\.' '$mb'; then echo 'math-build: a Mathlib module was built from source'; exit 1; fi; if grep 'warning:' '$mb' | grep -v 'which is designed for use with the module system'; then echo 'math-build: warning other than the allowed Lake line'; exit 1; fi"
  minv=$D/$T-formal-theorems-math.txt
  run math-audit "$mlean timeout -k $KILL_AFTER 1500 lake env lean --run Audit.lean > '$minv'"
  rc=0
  echo "=== math-inventory ===" >> "$log"
  diff "$minv" "$F/THEOREMS.math.txt" >> "$log" 2>&1 || rc=1
  note math-inventory "$rc"
  while IFS= read -r f; do
    m=${f#"$F/math"/}; m=${m%.lean}; m=${m//\//.}
    run "math-replay-$m" "$mlean timeout -k $KILL_AFTER 900 lake env leanchecker $m"
  done < <(find "$F/math/RcsrMath" -name '*.lean' | LC_ALL=C sort)
fi

# 9. float package: shared packages, build with warnings as errors and without a source build of Mathlib, audit, inventory
finv=
if [ -f "$F/float/lakefile.toml" ]; then
  echo "=== float-packages ===" >> "$log"
  "${RCSR_FORMAL_PACKAGES:-$(dirname "${BASH_SOURCE[0]}")/formal-packages.sh}" "$W" float >> "$log" 2>&1
  rc=$?
  if [ "$rc" -eq 3 ]; then
    echo "float-packages: FAILED (rc=3; no shared Lake packages, see $log)"
    tail -n 8 "$log" >&2
    exit 3
  fi
  note float-packages "$rc"
  FLT=$F/float
  flock_f=$(dirname "$(readlink -f "$FLT/.lake/packages")")/build.lock
  fb=$D/$T-formal-float-build.txt
  flean="cd '$FLT' && PATH='$ELAN':\$PATH"
  run float-build "$flean flock '$flock_f' timeout -k $KILL_AFTER 3000 lake build --wfail > '$fb' 2>&1; rc=\$?; cat '$fb'; [ \$rc -eq 0 ] || exit \$rc; if grep -q 'Built Mathlib\\.' '$fb'; then echo 'float-build: a Mathlib module was built from source'; exit 1; fi"
  finv=$D/$T-formal-theorems-float.txt
  run float-audit "$flean timeout -k $KILL_AFTER 1500 lake env lean --run Audit.lean > '$finv'"
  rc=0
  echo "=== float-inventory ===" >> "$log"
  diff "$finv" "$F/THEOREMS.float.txt" >> "$log" 2>&1 || rc=1
  note float-inventory "$rc"
  while IFS= read -r f; do
    m=${f#"$FLT"/}; m=${m%.lean}; m=${m//\//.}
    run "float-replay-$m" "$flean timeout -k $KILL_AFTER 900 lake env leanchecker $m"
  done < <(find "$FLT/RcsrFloat" -name '*.lean' | LC_ALL=C sort)
fi

invs=("$inv"); [ "$mathlib" = none ] || invs+=("$minv"); [ -z "$finv" ] || invs+=("$finv")
theorems=$(cat "${invs[@]}" 2> /dev/null | grep -c .)
sat=$(cat "${invs[@]}" 2> /dev/null | grep -c ' bv_decide$')
vectors=$(grep -aE '^[a-z_0-9]+: [0-9]+ vectors, [0-9]+ mismatches$' "$log" | awk '{ n += $2 } END { print n + 0 }')
mismatches=$(grep -aE '^[a-z_0-9]+: [0-9]+ vectors, [0-9]+ mismatches$' "$log" | awk '{ n += $4 } END { print n + 0 }')
echo "formal: theorems=${theorems:-0} bv_decide=${sat:-0} vectors=$vectors mismatches=$mismatches lean=$release mathlib=$mathlib"
echo "tested: $(git -C "$W" rev-parse HEAD)"
[ "$bad" -eq 0 ] && [ "$mismatches" -eq 0 ] && [ "${theorems:-0}" -gt 0 ] && [ "$vectors" -gt 0 ]
