#!/usr/bin/env bash
# Usage: test-bin-pin.sh
# Hermetic test of bin-pin.sh with a scratch git worktree and stub binaries.
# Writes: a temp dir that it removes.
set -uo pipefail
export RCSR_CRATE=crate-x
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/lib/machine.sh"
PIN=$HERE/../bin-pin.sh
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fails=0
check() {
  local name=$1 got=$2 want=$3
  if [ "$got" != "$want" ]; then
    echo "FAIL $name: got '$got' want '$want'"
    fails=$((fails + 1))
  fi
}
git_q() { git -c user.name=t -c user.email=t@t.invalid "$@"; }

wt=$T/wt
rel=$wt/crate-x/target/release
mkdir -p "$rel"
git -C "$wt" init -q
echo target > "$wt/.gitignore"
git_q -C "$wt" add .gitignore
git_q -C "$wt" commit -q -m init
head=$(git -C "$wt" rev-parse HEAD)
printf '#!/bin/sh\necho stub 1\n' > "$rel/rcsr"
printf '#!/bin/sh\necho stub 1\n' > "$rel/other"
chmod +x "$rel/rcsr" "$rel/other"

pin() { bash "$PIN" "$@" > "$T/out" 2>&1; }

# clean pin
pin "$wt" "$T/d1"; rc=$?
check pin-rc "$rc" "0"
check pin-copy "$(cmp -s "$rel/rcsr" "$T/d1/rcsr" && echo same)" "same"
check pin-exec "$([ -x "$T/d1/rcsr" ] && echo yes)" "yes"
check pin-sha "$(cat "$T/d1/rcsr.sha256")" "$(sha256sum "$rel/rcsr" | awk '{print $1}')  rcsr"
check pin-sha-verifies "$(cd "$T/d1" && sha256sum -c rcsr.sha256 > /dev/null 2>&1 && echo ok)" "ok"
check pin-rev "$(cat "$T/d1/rcsr.rev")" "$head"

# second identical pin
pin "$wt" "$T/d1"; rc=$?
check repin-rc "$rc" "0"

# a different existing pin
printf '#!/bin/sh\necho stub 2\n' > "$rel/rcsr"
pin "$wt" "$T/d1"; rc=$?
check different-rc "$rc" "1"
check different-kept "$("$T/d1/rcsr")" "stub 1"

# several names
pin "$wt" "$T/d2" other; rc=$?
check name-rc "$rc" "0"
check name-only "$(ls "$T/d2" | tr '\n' ' ')" "other other.rev other.sha256 "

# dirty tree
echo x > "$wt/dirty.txt"
pin "$wt" "$T/d3"; rc=$?
check dirty-rc "$rc" "0"
check dirty-rev "$(cat "$T/d3/rcsr.rev")" "$head-dirty"
rm "$wt/dirty.txt"

# a binary that fails under env -i
printf '#!/bin/sh\n[ -n "${NEED_BUILD_DIR:-}" ] || exit 127\necho ok\n' > "$rel/rcsr"
NEED_BUILD_DIR=1 bash "$PIN" "$wt" "$T/d4" > "$T/out" 2>&1; rc=$?
check envi-rc "$rc" "1"
check envi-no-pin "$([ -e "$T/d4/rcsr" ] && echo yes || echo no)" "no"
check envi-no-sha "$([ -e "$T/d4/rcsr.sha256" ] && echo yes || echo no)" "no"

# missing binary
pin "$wt" "$T/d5" nothere; rc=$?
check missing-rc "$rc" "1"

# RUNPATH into a build dir and NEEDED librcsrcuda
if command -v readelf > /dev/null && command -v cc > /dev/null; then
  printf 'int main(void){return 0;}\n' > "$T/m.c"
  if cc -o "$rel/rcsr" "$T/m.c" -Wl,--enable-new-dtags -Wl,-rpath,/x/build/y 2> /dev/null; then
    pin "$wt" "$T/d6"; rc=$?
    check runpath-rc "$rc" "1"
    check runpath-msg "$(grep -c RUNPATH "$T/out")" "1"
  else
    echo "skip runpath: cc failed"
  fi
  if cc -shared -fPIC -o "$T/librcsrcuda.so" "$T/m.c" 2> /dev/null &&
    cc -o "$rel/rcsr" "$T/m.c" -Wl,--no-as-needed "$T/librcsrcuda.so" 2> /dev/null; then
    pin "$wt" "$T/d7"; rc=$?
    check needed-rc "$rc" "1"
    check needed-msg "$(grep -c librcsrcuda "$T/out")" "1"
  else
    echo "skip needed: cc failed"
  fi
else
  echo "skip elf checks: readelf or cc missing"
fi

# never pin from default-ab-run
mkdir -p "$T/default-ab-run"
pin "$T/default-ab-run" "$T/d8"; rc=$?
check default-ab-run "$rc" "1"

# the record describes the pinned copy; a source that changes during the copy is refused
real_sha=$(command -v sha256sum)
real_cp=$(command -v cp)
mkdir -p "$T/shim-hash" "$T/shim-cp"
printf '#!/bin/sh\n"%s" "$@" || exit $?\n[ -e "$SHIM_MARK" ] || { : > "$SHIM_MARK"; printf "#!/bin/sh\\necho stub 2\\n" > "$SHIM_SRC"; }\n' "$real_sha" > "$T/shim-hash/sha256sum"
printf '#!/bin/sh\n"%s" "$@" || exit $?\n[ -e "$SHIM_MARK" ] || { : > "$SHIM_MARK"; printf "#!/bin/sh\\necho stub 2\\n" > "$SHIM_SRC"; }\n' "$real_cp" > "$T/shim-cp/cp"
chmod +x "$T/shim-hash/sha256sum" "$T/shim-cp/cp"
for kind in hash cp; do
  printf '#!/bin/sh\necho stub 1\n' > "$rel/rcsr"
  SHIM_MARK=$T/mark-$kind SHIM_SRC=$rel/rcsr PATH="$T/shim-$kind:$PATH" bash "$PIN" "$wt" "$T/race-$kind" > "$T/out" 2>&1; rc=$?
  check "race-$kind-rc" "$rc" "1"
  check "race-$kind-msg" "$(grep -c 'changed during the copy' "$T/out")" "1"
  check "race-$kind-shim-ran" "$([ -e "$T/mark-$kind" ] && echo yes || echo no)" "yes"
  check "race-$kind-no-binary" "$([ -e "$T/race-$kind/rcsr" ] && echo yes || echo no)" "no"
  check "race-$kind-no-sha" "$([ -e "$T/race-$kind/rcsr.sha256" ] && echo yes || echo no)" "no"
  check "race-$kind-no-temp" "$(ls -A "$T/race-$kind" | wc -l | tr -d ' ')" "0"
done

# an identical re-pin keeps the record, also when the worktree has moved on
printf '#!/bin/sh\necho stub 1\n' > "$rel/rcsr"
pin "$wt" "$T/d9"; rc=$?
check pin-sha-of-copy "$(cd "$T/d9" && sha256sum -c rcsr.sha256 > /dev/null 2>&1 && echo ok)" "ok"
first=$(cat "$T/d9/rcsr.rev")
before=$(cd "$T/d9" && sha256sum rcsr rcsr.sha256 rcsr.rev)
pin "$wt" "$T/d9"; rc=$?
check repin-same-rev-rc "$rc" "0"
check repin-same-rev-files "$(cd "$T/d9" && sha256sum rcsr rcsr.sha256 rcsr.rev)" "$before"
git_q -C "$wt" commit -q --allow-empty -m second
second=$(git -C "$wt" rev-parse HEAD)
check repin-rev-moved "$([ "$first" != "$second" ] && echo yes)" "yes"
pin "$wt" "$T/d9"; rc=$?
check repin-rev-kept-rc "$rc" "0"
check repin-rev-kept-rev "$(cat "$T/d9/rcsr.rev")" "$first"
check repin-rev-kept-msg "$(grep -c "already pinned at $first" "$T/out")" "1"
check repin-rev-kept-files "$(cd "$T/d9" && sha256sum rcsr rcsr.sha256 rcsr.rev)" "$before"
check repin-no-temp "$(ls -A "$T/d9" | wc -l | tr -d ' ')" "3"

# a pin directory with the binary but without the record files is repaired by an identical pin
mkdir -p "$T/d10"
cp "$rel/rcsr" "$T/d10/rcsr"
pin "$wt" "$T/d10"; rc=$?
check repair-missing-record-rc "$rc" "0"
check repair-missing-record-sha "$(cd "$T/d10" && sha256sum -c rcsr.sha256 > /dev/null 2>&1 && echo ok)" "ok"
check repair-missing-record-rev "$(cat "$T/d10/rcsr.rev")" "$second"

# usage
pin; rc=$?
check usage-rc "$rc" "2"
pin "$wt"; rc=$?
check usage-one-arg "$rc" "2"
pin -h; rc=$?
check help-rc "$rc" "0"

if [ "$fails" -ne 0 ]; then
  echo "test-bin-pin: $fails failed"
  exit 1
fi
echo "test-bin-pin: ok"
