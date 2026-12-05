#!/usr/bin/env bash
# Usage: test-formal-packages.sh
# Hermetic test of formal-packages.sh on fixture worktrees and a temp shared directory.
# Writes: a temp dir that it removes.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/lib/machine.sh"
TOOL=$HERE/../formal-packages.sh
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

# mk <name> <manifest text>: a fixture worktree with formal/math/lake-manifest.json
mk() {
  rm -rf "${T:?}/$1"
  mkdir -p "$T/$1/formal/math"
  printf '%s\n' "$2" > "$T/$1/formal/math/lake-manifest.json"
}
hash_of() { sha256sum "$T/$1/formal/math/lake-manifest.json" | cut -c1-16; }
S=$T/shared
run() {
  env RCSR_LEAN_PACKAGES="$S" bash "$TOOL" "$@" > "$T/out" 2> "$T/err"
}

mk a '{"name": "a"}'
ha=$(hash_of a)

run "$T/a"; check nothing-available "$?" 3
has nothing-available-msg "$T/err" 'lake update'
has nothing-available-cache "$T/err" 'lake exe cache get'
check nothing-available-no-link "$(test -e "$T/a/formal/math/.lake/packages" && echo yes || echo no)" no
check nothing-available-no-shared "$(test -e "$S" && echo yes || echo no)" no

mkdir -p "$T/a/formal/math/.lake/packages/pkg"
echo data > "$T/a/formal/math/.lake/packages/pkg/f"
run "$T/a"; check first-population "$?" 0
check first-population-link "$(readlink "$T/a/formal/math/.lake/packages")" "$S/$ha/packages"
check first-population-moved "$(cat "$S/$ha/packages/pkg/f")" data
check first-population-stdout "$(cat "$T/out")" "$S/$ha/packages"

mk b '{"name": "a"}'
run "$T/b"; check link-created "$?" 0
check link-created-link "$(readlink "$T/b/formal/math/.lake/packages")" "$S/$ha/packages"
check link-created-reads "$(cat "$T/b/formal/math/.lake/packages/pkg/f")" data
run "$T/b"; check link-again "$?" 0

mk c '{"name": "c"}'
hc=$(hash_of c)
mkdir -p "$S/$hc/packages"
mkdir -p "$T/c/formal/math/.lake"
ln -s "$S/$ha/packages" "$T/c/formal/math/.lake/packages"
run "$T/c"; check link-replaced "$?" 0
check link-replaced-link "$(readlink "$T/c/formal/math/.lake/packages")" "$S/$hc/packages"
check link-replaced-old-stays "$(cat "$S/$ha/packages/pkg/f")" data

mk d '{"name": "d"}'
mkdir -p "$T/d/formal/math/.lake"
ln -s "$S/$ha/packages" "$T/d/formal/math/.lake/packages"
run "$T/d"; check other-link-no-shared "$?" 3
check other-link-kept "$(readlink "$T/d/formal/math/.lake/packages")" "$S/$ha/packages"

mk e '{"name": "a"}'
mkdir -p "$T/e/formal/math/.lake/packages"
run "$T/e"; check real-dir-and-shared "$?" 1
has real-dir-and-shared-msg "$T/err" 'remove the local one by hand'
check real-dir-and-shared-kept "$(test -d "$T/e/formal/math/.lake/packages" && test ! -L "$T/e/formal/math/.lake/packages" && echo yes)" yes
check shared-never-deleted "$(cat "$S/$ha/packages/pkg/f")" data

run_nokey() { env -u RCSR_LEAN_PACKAGES bash "$TOOL" "$@" > "$T/out" 2> "$T/err"; }
run_nokey "$T/b"; check key-unset "$?" 3
has key-unset-msg "$T/err" 'LEAN_PACKAGES'

run "$T/nonexistent"; check no-manifest "$?" 2
run; check usage-none "$?" 2
run "$T/b" math extra; check usage-three "$?" 2
run "$T/b" other; check usage-unknown-package "$?" 2
bash "$TOOL" --help > "$T/help" 2>&1; check help "$?" 0
has help-usage "$T/help" '^Usage: formal-packages.sh <worktree> \[math\|float\]$'

# mkf <name>: a fixture worktree with the math manifest of `a` and a float manifest that pins FloatLib
mkf() {
  mk "$1" '{"name": "a"}'
  mkdir -p "$T/$1/formal/float"
  printf '{"packages":\n [{"url": "https://github.com/lean-dojo/FloatLib",\n   "rev": "7835e85cafd3cc9af7ebfe194fa36c51f5e7a97c",\n   "name": "FloatLib"}],\n "name": "rcsr_float"}\n' > "$T/$1/formal/float/lake-manifest.json"
}
mkf f
hf=$(sha256sum "$T/f/formal/float/lake-manifest.json" | cut -c1-16)
run "$T/f" float; check float-nothing-available "$?" 3
has float-nothing-available-copy "$T/err" "cp -a $S/$ha/packages formal/float/.lake/packages"
has float-nothing-available-clone "$T/err" 'git clone https://github.com/lean-dojo/FloatLib formal/float/.lake/packages/FloatLib'
has float-nothing-available-rev "$T/err" 'checkout 7835e85cafd3cc9af7ebfe194fa36c51f5e7a97c$'
check float-nothing-available-no-link "$(test -e "$T/f/formal/float/.lake/packages" && echo yes || echo no)" no
check float-nothing-available-math-untouched "$(test -e "$T/f/formal/math/.lake" && echo yes || echo no)" no

mkdir -p "$T/f/formal/float/.lake/packages/FloatLib"
echo float > "$T/f/formal/float/.lake/packages/FloatLib/f"
run "$T/f" float; check float-first-population "$?" 0
check float-first-population-link "$(readlink "$T/f/formal/float/.lake/packages")" "$S/$hf/packages"
check float-first-population-moved "$(cat "$S/$hf/packages/FloatLib/f")" float
check float-own-directory "$(test "$hf" != "$ha" && echo yes)" yes
check float-math-shared-untouched "$(cat "$S/$ha/packages/pkg/f")" data

mkf g
run "$T/g" float; check float-link-created "$?" 0
check float-link-created-link "$(readlink "$T/g/formal/float/.lake/packages")" "$S/$hf/packages"
run "$T/g"; check float-worktree-math-default "$?" 0
check float-worktree-math-link "$(readlink "$T/g/formal/math/.lake/packages")" "$S/$ha/packages"

[ "$fails" -eq 0 ] || { echo "$fails failed"; exit 1; }
echo "test-formal-packages: ok"
