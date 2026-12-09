#!/usr/bin/env bash
# Usage: test-formal.sh
# Hermetic test of formal.sh with a stub build slot, stub lake, elan, leanchecker and cargo on a fixture worktree.
# Writes: a temp dir that it removes.
set -uo pipefail
export RCSR_CRATE=crate-x
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/lib/machine.sh"
. "$HERE/lib/fakes.sh"
FORMAL=$HERE/../formal.sh
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$T"' EXIT
fails=0
check() {
  if [ "$2" != "$3" ]; then
    echo "FAIL $1: got '$2' want '$3'"
    fails=$((fails + 1))
  fi
}
has() {
  if ! grep -qE -- "$3" "$2"; then
    echo "FAIL $1: '$3' not in $2"
    fails=$((fails + 1))
  fi
}

REL=leanprover/lean4:v9.9.9
mkdir -p "$T/gates" "$T/bin" "$T/elan"
printf '#!/usr/bin/env bash\necho "slot $*" >> "%s/calls"\nexec "$@"\n' "$T" > "$T/slot.sh"
chmod +x "$T/slot.sh"
cat > "$T/elan/elan" <<'STUB'
#!/usr/bin/env bash
echo "${FAKE_ELAN_LIST:-leanprover/lean4:v9.9.9 (default)}"
STUB
cat > "$T/elan/lake" <<'STUB'
#!/usr/bin/env bash
echo "lake $*" >> "$FAKE_DIR/calls"
case "$*" in
  "build --wfail")
    if [ "$(basename "$PWD")" = float ]; then cat "${FAKE_FLOAT_OUT:-$FAKE_DIR/float-out-ok}"; exit "${FAKE_FLOAT_BUILD_RC:-0}"; fi
    mkdir -p .lake/build/bin
    cp "$FAKE_DIR/checker" .lake/build/bin/rcsr_model_check
    exit "${FAKE_BUILD_RC:-0}" ;;
  "build")
    cat "${FAKE_MATH_OUT:-$FAKE_DIR/math-out-ok}"
    exit "${FAKE_MATH_BUILD_RC:-0}" ;;
  "env lean --run Audit.lean")
    if [ "$(basename "$PWD")" = math ]; then cat "${FAKE_MATH_AUDIT:-$FAKE_DIR/math-audit-ok}"; exit "${FAKE_MATH_AUDIT_RC:-0}"; fi
    if [ "$(basename "$PWD")" = float ]; then cat "${FAKE_FLOAT_AUDIT:-$FAKE_DIR/float-audit-ok}"; exit "${FAKE_FLOAT_AUDIT_RC:-0}"; fi
    cat "${FAKE_AUDIT:-$FAKE_DIR/audit-ok}"
    exit "${FAKE_AUDIT_RC:-0}" ;;
  "env leanchecker "*)
    echo "leanchecker ${3}" >> "$FAKE_DIR/replays"
    [ "$3" = "${FAKE_REPLAY_CRASH:-@none@}" ] && exit 139
    exit 0 ;;
esac
echo "fake lake: unexpected $*" >&2
exit 1
STUB
cat > "$T/checker" <<'STUB'
#!/usr/bin/env bash
case "${FAKE_CHECK_MODE:-ok}" in
  empty) exit 0 ;;
  mismatch) for f in "$@"; do echo "$(basename "$f" .vec): 10 vectors, 1 mismatches"; done; exit 1 ;;
esac
for f in "$@"; do echo "$(basename "$f" .vec): 10 vectors, 0 mismatches"; done
STUB
cat > "$T/bin/cargo" <<'STUB'
#!/usr/bin/env bash
echo "cargo $*" >> "$FAKE_DIR/calls"
mkdir -p target/release
cp "$FAKE_DIR/vecbin" target/release/rcsr-formal-vectors
STUB
cat > "$T/vecbin" <<'STUB'
#!/usr/bin/env bash
echo "vecbin $*" >> "$FAKE_DIR/vecbin-calls"
printf 'rcsr-vec 1 cmp_error sig=w,w->w\nend 0\n' > "$2/cmp_error.vec"
STUB
chmod +x "$T/elan/elan" "$T/elan/lake" "$T/checker" "$T/bin/cargo" "$T/vecbin"
fake_timeout "$T/bin"
printf 'Build completed successfully (3 jobs).\nwarning: RcsrMath/Basic.lean: imports `Mathlib` from package `mathlib`, which is designed for use with the module system; consider adding `module` to the start of this file\n' > "$T/math-out-ok"
printf 'Rcsr.Math.m kernel\n' > "$T/math-audit-ok"
printf 'Rcsr.Math.m kernel\nRcsr.Math.n kernel\n' > "$T/math-audit-extra"
printf 'warning: RcsrMath/Basic.lean:7:22: unused variable `m`\n' > "$T/math-out-warn"
printf '\xe2\x9c\x94 [10/12] Built Mathlib.Data.Nat.Basic (1.2s)\n' > "$T/math-out-source"
printf 'Build completed successfully (5 jobs).\n' > "$T/float-out-ok"
printf '\xe2\x9c\x94 [10/12] Built Mathlib.Data.Nat.Basic (1.2s)\nBuild completed successfully (5 jobs).\n' > "$T/float-out-source"
printf 'Rcsr.FloatLaws.f kernel\n' > "$T/float-audit-ok"
printf 'Rcsr.FloatLaws.f kernel\nRcsr.FloatLaws.g kernel\n' > "$T/float-audit-extra"
cat > "$T/fp.sh" <<'STUB'
#!/usr/bin/env bash
echo "formal-packages $*" >> "$FAKE_DIR/calls"
[ "${FAKE_FP_RC:-0}" -eq 3 ] && { echo "formal-packages: no packages" >&2; exit 3; }
[ "${2:-math}" = float ] && [ "${FAKE_FP_FLOAT_RC:-0}" -eq 3 ] && { echo "formal-packages: no float packages" >&2; exit 3; }
pk=pk; [ "${2:-math}" = float ] && pk=pk-float
mkdir -p "$FAKE_DIR/shared/$pk/packages" "$1/formal/${2:-math}/.lake"
ln -sfn "$FAKE_DIR/shared/$pk/packages" "$1/formal/${2:-math}/.lake/packages"
STUB
chmod +x "$T/fp.sh"

W=$T/wt
mkdir -p "$W/formal/core/RcsrCore" "$W/formal/vectors/golden" "$W/crate-x"
echo "$REL" > "$W/formal/core/lean-toolchain"
printf 'import RcsrCore.Prim\nimport RcsrCore.Alpha\n' > "$W/formal/core/RcsrCore.lean"
printf 'macro "rcsr_bv" : tactic => `(tactic| bv_decide)\n' > "$W/formal/core/RcsrCore/Prim.lean"
printf 'theorem alpha : True := trivial\n' > "$W/formal/core/RcsrCore/Alpha.lean"
printf 'Rcsr.alpha kernel\nRcsr.beta bv_decide\n' > "$W/formal/THEOREMS.txt"
printf 'rcsr-vec 1 cmp_error sig=w,w->w\nend 0\n' > "$W/formal/vectors/golden/cmp_error.vec"
touch "$W/crate-x/Cargo.toml"
cp "$W/formal/THEOREMS.txt" "$T/audit-ok"
printf 'Rcsr.alpha kernel\nRcsr.beta bv_decide\nRcsr.gamma kernel\n' > "$T/audit-extra"
git init -q "$W"
git -C "$W" add -A
git -C "$W" -c user.name=t -c user.email=t@t.invalid commit -q -m init
head=$(git -C "$W" rev-parse HEAD)
want_seed=$((16#${head:0:15}))

# run <extra env assignments...>: formal.sh on the fixture; stdout in $T/out, stderr in $T/err
run() {
  rm -rf "$W/formal/core/.lake" "$W/formal/math/.lake" "$W/formal/float/.lake" "$W/crate-x/target" "$T/shared"
  : > "$T/calls"; : > "$T/replays"; : > "$T/vecbin-calls"; : > "$T/timeouts"; rm -f "$T"/gates/*
  env FAKE_DIR="$T" RCSR_MACHINE_DIR="$T/no-machine-dir" RCSR_GATES="$T/gates" RCSR_SLOT_SCRIPT="$T/slot.sh" RCSR_ELAN_BIN="$T/elan" RCSR_FORMAL_PACKAGES="$T/fp.sh" FAKE_TIMEOUT_LOG="$T/timeouts" \
    PATH="$T/bin:$PATH" "$@" bash "$FORMAL" "$W" t1 > "$T/out" 2> "$T/err"
}
log=$T/gates/t1-formal.log

run; check ok "$?" 0
has ok-summary "$T/out" "^formal: theorems=2 bv_decide=1 vectors=20 mismatches=0 lean=$REL mathlib=none\$"
has ok-tested "$T/out" "^tested: $head\$"
check ok-no-failed "$(grep -c FAILED "$T/out")" 0
check ok-theorems-file "$(cat "$T/gates/t1-formal-theorems.txt")" "$(cat "$W/formal/THEOREMS.txt")"
check ok-vec-dir-removed "$(ls "$T/gates" | grep -c formal-vec)" 0

check ok-through-slot-lake "$(grep -c '^lake ' "$T/calls")" "$(grep -c '^slot .*lake ' "$T/calls")"
check ok-through-slot-cargo "$(grep -c '^cargo ' "$T/calls")" "$(grep -c '^slot .*cargo ' "$T/calls")"
check ok-slot-calls "$(grep -c '^slot ' "$T/calls")" 8
has ok-slot-lake "$T/calls" '^slot bash -c .*lake build --wfail'
has ok-slot-cargo "$T/calls" '^slot bash -c .*cargo build --release --bin rcsr-formal-vectors'

check ok-replay-per-module "$(sort "$T/replays" | tr '\n' ' ')" "leanchecker RcsrCore.Alpha leanchecker RcsrCore.Prim "
check ok-replay-calls "$(grep -c '^lake env leanchecker ' "$T/calls")" 2
has ok-seed "$T/vecbin-calls" " --count 400000 --seed $want_seed\$"

run RCSR_ELAN_BIN=; r=$?
check no-key "$r" 3
has no-key-msg "$T/err" ELAN_BIN
mkdir -p "$T/empty"
run RCSR_ELAN_BIN="$T/empty"; check no-lake "$?" 3
run RCSR_ELAN_BIN=/nonexistent; check nonexistent-dir "$?" 3
run FAKE_ELAN_LIST=leanprover/lean4:v1.0.0; r=$?
check no-release "$r" 3
has no-release-msg "$T/err" "elan toolchain install $REL"

printf 'theorem bad : True := by sorry\n' >> "$W/formal/core/RcsrCore/Alpha.lean"
run; r=$?
check refused-word "$r" 1
has refused-word-step "$T/out" '^source-rules: FAILED$'
has refused-word-log "$log" 'RcsrCore/Alpha.lean:2:theorem bad'
printf 'theorem alpha : True := trivial\n' > "$W/formal/core/RcsrCore/Alpha.lean"

printf 'theorem sat : True := by bv_decide\n' >> "$W/formal/core/RcsrCore/Alpha.lean"
run; r=$?
check sat-outside-macro "$r" 1
has sat-outside-macro-step "$T/out" '^source-rules: FAILED$'
printf 'theorem alpha : True := trivial\n' > "$W/formal/core/RcsrCore/Alpha.lean"

printf 'theorem g : True := trivial\n' > "$W/formal/core/RcsrCore/Gamma.lean"
run; r=$?
check not-imported "$r" 1
has not-imported-log "$log" 'Gamma.lean is not imported by RcsrCore.lean'
rm "$W/formal/core/RcsrCore/Gamma.lean"

mkdir -p "$W/formal/math"
echo leanprover/lean4:v1.0.0 > "$W/formal/math/lean-toolchain"
run; r=$?
check toolchains-differ "$r" 1
has toolchains-differ-step "$T/out" '^toolchain: FAILED$'
rm -r "$W/formal/math"

run FAKE_BUILD_RC=1; r=$?
check build-fails "$r" 1
has build-fails-step "$T/out" '^build: FAILED \(rc=1\)$'
has build-fails-later "$T/out" '^bulk: '

run FAKE_AUDIT_RC=1; r=$?
check audit-fails "$r" 1
has audit-fails-step "$T/out" '^audit: FAILED \(rc=1\)$'

run FAKE_AUDIT="$T/audit-extra"; r=$?
check inventory-differs "$r" 1
has inventory-differs-step "$T/out" '^inventory: FAILED$'
has inventory-differs-build "$T/out" '^build: ok$'
has inventory-differs-audit "$T/out" '^audit: ok$'

run FAKE_REPLAY_CRASH=RcsrCore.Alpha; r=$?
check replay-crash "$r" 1
has replay-crash-step "$T/out" '^replay-RcsrCore.Alpha: FAILED \(rc=139\)$'
check replay-crash-no-retry "$(grep -c 'leanchecker RcsrCore.Alpha' "$T/replays")" 1

run FAKE_CHECK_MODE=mismatch; r=$?
check golden-mismatch "$r" 1
has golden-mismatch-summary "$T/out" 'mismatches=2 '
has golden-mismatch-step "$T/out" '^golden: FAILED \(rc=1\)$'

run FAKE_CHECK_MODE=empty; r=$?
check empty-run "$r" 1
has empty-run-summary "$T/out" 'vectors=0 '

mkdir -p "$W/formal/math/RcsrMath"
echo "$REL" > "$W/formal/math/lean-toolchain"
printf 'name = "rcsr_math"\n' > "$W/formal/math/lakefile.toml"
printf '{"packages":\n [{"url": "u",\n   "rev": "fc4f59e577feb1a4956671bc04ac18aaaf8cd842",\n   "name": "mathlib",\n   "inputRev": "v1"}]}\n' > "$W/formal/math/lake-manifest.json"
printf 'import RcsrMath.Basic\n' > "$W/formal/math/RcsrMath.lean"
printf 'theorem m : True := trivial\n' > "$W/formal/math/RcsrMath/Basic.lean"
printf 'Rcsr.Math.m kernel\n' > "$W/formal/THEOREMS.math.txt"

run; r=$?
check math-ok "$r" 0
has math-ok-summary "$T/out" "^formal: theorems=3 bv_decide=1 vectors=20 mismatches=0 lean=$REL mathlib=fc4f59e577fe\$"
has math-ok-packages "$T/out" '^math-packages: ok$'
has math-ok-build "$T/out" '^math-build: ok$'
has math-ok-audit "$T/out" '^math-audit: ok$'
has math-ok-inventory "$T/out" '^math-inventory: ok$'
check math-ok-no-failed "$(grep -c FAILED "$T/out")" 0
check math-ok-packages-call "$(grep -c "^formal-packages $W\$" "$T/calls")" 1
check math-ok-build-call "$(grep -c '^lake build$' "$T/calls")" 1
check math-ok-no-wfail-for-math "$(grep -c '^lake build --wfail$' "$T/calls")" 1
check math-ok-through-slot "$(grep -c '^slot bash -c .*lake build > ' "$T/calls")" 1
check math-ok-slot-calls "$(grep -c '^slot ' "$T/calls")" 11
check math-ok-replays "$(sort "$T/replays" | tr '\n' ' ')" "leanchecker RcsrCore.Alpha leanchecker RcsrCore.Prim leanchecker RcsrMath.Basic "
has math-ok-replay-step "$T/out" '^math-replay-RcsrMath.Basic: ok$'
check math-ok-lock-file "$(test -f "$T/shared/pk/build.lock" && echo yes)" yes
has math-ok-flock-timeout "$T/timeouts" '^3000 lake build$'
check math-ok-audit-file "$(cat "$T/gates/t1-formal-theorems-math.txt")" "Rcsr.Math.m kernel"
check math-ok-core-audit-unchanged "$(cat "$T/gates/t1-formal-theorems.txt")" "$(cat "$W/formal/THEOREMS.txt")"

run FAKE_FP_RC=3; r=$?
check math-no-packages "$r" 3
has math-no-packages-step "$T/out" '^math-packages: FAILED \(rc=3'
check math-no-packages-no-build "$(grep -c '^lake build$' "$T/calls")" 0

run FAKE_MATH_BUILD_RC=1; r=$?
check math-build-fails "$r" 1
has math-build-fails-step "$T/out" '^math-build: FAILED \(rc=1\)$'
has math-build-fails-audit "$T/out" '^math-audit: ok$'

run FAKE_MATH_OUT="$T/math-out-warn"; r=$?
check math-build-warning "$r" 1
has math-build-warning-step "$T/out" '^math-build: FAILED \(rc=1\)$'
has math-build-warning-log "$log" 'unused variable'

run FAKE_MATH_OUT="$T/math-out-source"; r=$?
check math-build-source "$r" 1
has math-build-source-step "$T/out" '^math-build: FAILED \(rc=1\)$'
has math-build-source-log "$log" 'built from source'

run FAKE_MATH_AUDIT_RC=1; r=$?
check math-audit-fails "$r" 1
has math-audit-fails-step "$T/out" '^math-audit: FAILED \(rc=1\)$'

run FAKE_MATH_AUDIT="$T/math-audit-extra"; r=$?
check math-inventory-differs "$r" 1
has math-inventory-differs-step "$T/out" '^math-inventory: FAILED$'
has math-inventory-differs-build "$T/out" '^math-build: ok$'

run FAKE_REPLAY_CRASH=RcsrMath.Basic; r=$?
check math-replay-crash "$r" 1
has math-replay-crash-step "$T/out" '^math-replay-RcsrMath.Basic: FAILED \(rc=139\)$'

printf 'theorem g : True := trivial\n' > "$W/formal/math/RcsrMath/Gamma.lean"
run; r=$?
check math-not-imported "$r" 1
has math-not-imported-log "$log" 'Gamma.lean is not imported by RcsrMath.lean'
rm "$W/formal/math/RcsrMath/Gamma.lean"

printf 'theorem sat : True := by bv_decide\n' >> "$W/formal/math/RcsrMath/Basic.lean"
run; r=$?
check math-sat-refused "$r" 1
has math-sat-refused-step "$T/out" '^source-rules: FAILED$'
printf 'theorem m : True := trivial\n' > "$W/formal/math/RcsrMath/Basic.lean"

mkdir -p "$W/formal/float/RcsrFloat"
echo "$REL" > "$W/formal/float/lean-toolchain"
printf 'name = "rcsr_float"\n' > "$W/formal/float/lakefile.toml"
printf '{"packages": []}\n' > "$W/formal/float/lake-manifest.json"
printf 'import RcsrFloat.Laws\n' > "$W/formal/float/RcsrFloat.lean"
printf 'theorem f : True := trivial\n' > "$W/formal/float/RcsrFloat/Laws.lean"
printf 'Rcsr.FloatLaws.f kernel\n' > "$W/formal/THEOREMS.float.txt"

run; r=$?
check float-ok "$r" 0
has float-ok-summary "$T/out" "^formal: theorems=4 bv_decide=1 vectors=20 mismatches=0 lean=$REL mathlib=fc4f59e577fe\$"
has float-ok-packages "$T/out" '^float-packages: ok$'
has float-ok-build "$T/out" '^float-build: ok$'
has float-ok-audit "$T/out" '^float-audit: ok$'
has float-ok-inventory "$T/out" '^float-inventory: ok$'
has float-ok-replay-step "$T/out" '^float-replay-RcsrFloat.Laws: ok$'
check float-ok-no-failed "$(grep -c FAILED "$T/out")" 0
check float-ok-packages-call "$(grep -c "^formal-packages $W float\$" "$T/calls")" 1
check float-ok-math-packages-call "$(grep -c "^formal-packages $W\$" "$T/calls")" 1
check float-ok-wfail-calls "$(grep -c '^lake build --wfail$' "$T/calls")" 2
check float-ok-through-slot "$(grep -c '^slot bash -c .*lake build --wfail > ' "$T/calls")" 1
check float-ok-slot-calls "$(grep -c '^slot ' "$T/calls")" 14
check float-ok-replays "$(sort "$T/replays" | tr '\n' ' ')" "leanchecker RcsrCore.Alpha leanchecker RcsrCore.Prim leanchecker RcsrFloat.Laws leanchecker RcsrMath.Basic "
check float-ok-lock-file "$(test -f "$T/shared/pk-float/build.lock" && echo yes)" yes
check float-ok-audit-file "$(cat "$T/gates/t1-formal-theorems-float.txt")" "Rcsr.FloatLaws.f kernel"
check float-ok-build-file "$(test -f "$T/gates/t1-formal-float-build.txt" && echo yes)" yes

run FAKE_FP_FLOAT_RC=3; r=$?
check float-no-packages "$r" 3
has float-no-packages-step "$T/out" '^float-packages: FAILED \(rc=3'
has float-no-packages-math-done "$T/out" '^math-inventory: ok$'
check float-no-packages-no-build "$(grep -c '^lake build --wfail$' "$T/calls")" 1

run FAKE_FLOAT_BUILD_RC=1; r=$?
check float-build-fails "$r" 1
has float-build-fails-step "$T/out" '^float-build: FAILED \(rc=1\)$'
has float-build-fails-audit "$T/out" '^float-audit: ok$'

run FAKE_FLOAT_OUT="$T/float-out-source"; r=$?
check float-build-source "$r" 1
has float-build-source-step "$T/out" '^float-build: FAILED \(rc=1\)$'
has float-build-source-log "$log" 'float-build: a Mathlib module was built from source'

run FAKE_FLOAT_AUDIT_RC=1; r=$?
check float-audit-fails "$r" 1
has float-audit-fails-step "$T/out" '^float-audit: FAILED \(rc=1\)$'

run FAKE_FLOAT_AUDIT="$T/float-audit-extra"; r=$?
check float-inventory-differs "$r" 1
has float-inventory-differs-step "$T/out" '^float-inventory: FAILED$'
has float-inventory-differs-build "$T/out" '^float-build: ok$'

run FAKE_REPLAY_CRASH=RcsrFloat.Laws; r=$?
check float-replay-crash "$r" 1
has float-replay-crash-step "$T/out" '^float-replay-RcsrFloat.Laws: FAILED \(rc=139\)$'

printf 'theorem g : True := trivial\n' > "$W/formal/float/RcsrFloat/Gamma.lean"
run; r=$?
check float-not-imported "$r" 1
has float-not-imported-log "$log" 'Gamma.lean is not imported by RcsrFloat.lean'
rm "$W/formal/float/RcsrFloat/Gamma.lean"

printf 'theorem sat : True := by bv_decide\n' >> "$W/formal/float/RcsrFloat/Laws.lean"
run; r=$?
check float-sat-refused "$r" 1
has float-sat-refused-step "$T/out" '^source-rules: FAILED$'
printf 'theorem f : True := trivial\n' > "$W/formal/float/RcsrFloat/Laws.lean"

echo leanprover/lean4:v1.0.0 > "$W/formal/float/lean-toolchain"
run; r=$?
check float-toolchain-differs "$r" 1
has float-toolchain-differs-step "$T/out" '^toolchain: FAILED$'
echo "$REL" > "$W/formal/float/lean-toolchain"

rm -r "$W/formal/float" "$W/formal/THEOREMS.float.txt"

rm -r "$W/formal/math" "$W/formal/THEOREMS.math.txt"
run; r=$?
check math-absent "$r" 0
has math-absent-summary "$T/out" 'mathlib=none$'
check math-absent-no-packages-call "$(grep -c '^formal-packages' "$T/calls")" 0
check math-absent-slot-calls "$(grep -c '^slot ' "$T/calls")" 8

env FAKE_DIR="$T" RCSR_MACHINE_DIR="$T/no-machine-dir" RCSR_GATES="$T/gates" RCSR_SLOT_SCRIPT="$T/slot.sh" bash "$FORMAL" "$W" > /dev/null 2>&1; check usage-one "$?" 2
env FAKE_DIR="$T" RCSR_MACHINE_DIR="$T/no-machine-dir" RCSR_GATES="$T/gates" RCSR_SLOT_SCRIPT="$T/slot.sh" bash "$FORMAL" a b c > /dev/null 2>&1; check usage-three "$?" 2
bash "$FORMAL" --help > "$T/help" 2>&1; check help "$?" 0
has help-usage "$T/help" '^Usage: formal.sh <worktree> <tag>$'

[ "$fails" -eq 0 ] || { echo "$fails failed"; exit 1; }
echo "test-formal: ok"
