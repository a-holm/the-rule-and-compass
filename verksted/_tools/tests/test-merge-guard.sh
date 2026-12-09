#!/usr/bin/env bash
# Usage: test-merge-guard.sh
# Hermetic test of merge-guard.sh: a temp bare origin, a clone, a second clone that moves the base, a fake gh and a hand-written stamp.
# Cases: pre_ok, pre_head_moved, pre_no_stamp, pre_incomplete_stamp, pre_base_moved, post_race, post_same_tree, usage.
# Writes: a temp dir that it removes.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/lib/machine.sh"
. "$HERE/lib/fakes.sh"
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$T"' EXIT
fails=0
check() {
  if [ "$2" != "$3" ]; then
    echo "FAIL $1: got '$2' want '$3'"
    fails=$((fails + 1))
  fi
}
git_q() { git -c user.name=t -c user.email=t@t.invalid "$@"; }

mkdir -p "$T/tools"
for f in lib.sh merge-guard.sh; do cp "$HERE/../$f" "$T/tools/$f"; done
git init -q --bare -b main "$T/origin.git"
git clone -q "$T/origin.git" "$T/clone" 2> /dev/null
git_q -C "$T/clone" checkout -q -b main
printf 'base\n' > "$T/clone/shared.txt"
git_q -C "$T/clone" add -A
git_q -C "$T/clone" commit -q -m init
git_q -C "$T/clone" push -q origin main
git_q -C "$T/clone" checkout -q -b feat
printf 'feature\n' > "$T/clone/feat.txt"
git_q -C "$T/clone" add -A
git_q -C "$T/clone" commit -q -m feat
git_q -C "$T/clone" push -q origin feat
head=$(git -C "$T/clone" rev-parse HEAD)
git_q -C "$T/clone" checkout -q main
base=$(git -C "$T/clone" rev-parse HEAD)

# the verified merge: the tree of base plus head
git_q -C "$T/clone" checkout -q --detach main
git_q -C "$T/clone" merge -q --no-ff --no-commit "$head"
tree=$(git -C "$T/clone" write-tree)
git_q -C "$T/clone" merge --abort
git_q -C "$T/clone" checkout -q main

mkdir -p "$T/bin" "$T/local/verifier/7"
cat > "$T/bin/gh" <<'GH'
#!/bin/sh
echo "$FAKE_PR_HEAD"
GH
chmod +x "$T/bin/gh"
export PATH="$T/bin:$PATH" RCSR_ROOT="$T/clone" RCSR_GATES="$T/gates" RCSR_BASE=main RCSR_LOCAL="$T/local" FAKE_PR_HEAD=$head
printf -- "%s" "$FAKE_LIB_KEYS" > "$T/local/machine.md"
G=$T/tools/merge-guard.sh
stamp=$T/local/verifier/7/merged.stamp
printf 'base=%s\nhead=%s\ntree=%s\n' "$base" "$head" "$tree" > "$stamp"
run() { bash "$G" "$@" 2>&1; }

# pre_ok
out=$(run 7 --pre); check pre_ok_rc "$?" 0
check pre_ok_msg "$(grep -c "^guard ok: base ${base:0:12} head ${head:0:12}$" <<<"$out")" 1

# pre_head_moved
out=$(FAKE_PR_HEAD=$base run 7 --pre); check pre_head_moved_rc "$?" 1
check pre_head_moved_msg "$(grep -c '^head moved' <<<"$out")" 1

# pre_no_stamp
out=$(run 8 --pre); check pre_no_stamp_rc "$?" 1
check pre_no_stamp_msg "$(grep -c '^no stamp' <<<"$out")" 1

# pre_incomplete_stamp: a stamp without tree=, then one with an empty tree=
mkdir -p "$T/local/verifier/9"
stamp9=$T/local/verifier/9/merged.stamp
incomplete="no stamp: $stamp9 is incomplete; run verify-merged.sh 9 --lints"
printf 'base=%s\nhead=%s\n' "$base" "$head" > "$stamp9"
out=$(run 9 --pre); check pre_incomplete_stamp_rc "$?" 1
check pre_incomplete_stamp_msg "$(grep -cxF "$incomplete" <<<"$out")" 1
printf 'base=%s\nhead=%s\ntree=\n' "$base" "$head" > "$stamp9"
out=$(run 9 --pre); check pre_incomplete_stamp_empty_tree_rc "$?" 1
check pre_incomplete_stamp_empty_tree_msg "$(grep -cxF "$incomplete" <<<"$out")" 1

# another PR merges into the base after the stamp; $T/clone does not see it until --pre fetches
git_q clone -q "$T/origin.git" "$T/clone2" 2> /dev/null
printf 'other\n' > "$T/clone2/other.txt"
git_q -C "$T/clone2" add -A
git_q -C "$T/clone2" commit -q -m other
git_q -C "$T/clone2" push -q origin main

# pre_base_moved
out=$(run 7 --pre); check pre_base_moved_rc "$?" 1
check pre_base_moved_msg "$(grep -c '^base moved: stamp ' <<<"$out")" 1

# bring $T/clone to the moved base
git_q -C "$T/clone" fetch -q origin
git_q -C "$T/clone" merge -q --ff-only origin/main

# post_race: the merge happened on the moved base, the tree carries the extra file
git_q -C "$T/clone" checkout -q --detach main
git_q -C "$T/clone" merge -q --no-ff -m raced "$head"
racy=$(git -C "$T/clone" rev-parse HEAD)
git_q -C "$T/clone" checkout -q main
out=$(run 7 --post "$racy"); check post_race_rc "$?" 1
check post_race_msg "$(grep -c '^race: ' <<<"$out")" 1

# post_same_tree: a merge commit made on the verified base has the stamp tree
git_q -C "$T/clone" checkout -q --detach "$base"
git_q -C "$T/clone" merge -q --no-ff -m clean "$head"
clean=$(git -C "$T/clone" rev-parse HEAD)
git_q -C "$T/clone" checkout -q main
out=$(run 7 --post "$clean"); check post_same_tree_rc "$?" 0
check post_same_tree_msg "$(grep -c '^guard ok: merge tree ' <<<"$out")" 1
out=$(run 7 --post deadbeef); check post_unknown_rc "$?" 1

# usage
run > /dev/null; check usage_none "$?" 2
run abc --pre > /dev/null; check usage_nonnumeric "$?" 2
run 7 > /dev/null; check usage_no_mode "$?" 2
run 7 --post > /dev/null; check usage_post_no_sha "$?" 2
run 7 --bogus > /dev/null; check usage_unknown "$?" 2
bash "$G" -h > /dev/null 2>&1; check help "$?" 0

if [ "$fails" -ne 0 ]; then
  echo "test-merge-guard: $fails failed"
  exit 1
fi
echo "test-merge-guard: ok"
