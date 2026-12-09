#!/usr/bin/env bash
# Usage: test-verifier-check.sh
# Hermetic test of verifier-check.sh against a temp bare origin and clone, with a fake gh.
# Writes: a temp dir that it removes.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/lib/machine.sh"
TOOLS=$HERE/..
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

git init -q --bare -b main "$T/origin.git"
git clone -q "$T/origin.git" "$T/clone" 2>/dev/null
git_q -C "$T/clone" checkout -q -b main
printf 'base\n' > "$T/clone/shared.txt"
git_q -C "$T/clone" add shared.txt
git_q -C "$T/clone" commit -q -m init
git_q -C "$T/clone" push -q origin main
git_q -C "$T/clone" checkout -q -b feat
printf 'feature\n' > "$T/clone/shared.txt"
mkdir -p "$T/clone/src"
printf 'new\n' > "$T/clone/src/a.rs"
git_q -C "$T/clone" add -A
git_q -C "$T/clone" commit -q -m feat
git_q -C "$T/clone" push -q origin feat
head=$(git -C "$T/clone" rev-parse HEAD)
git_q -C "$T/clone" checkout -q main
printf 'main change\n' > "$T/clone/shared.txt"
git_q -C "$T/clone" commit -q -am "diverge"
git_q -C "$T/clone" push -q origin main

mkdir -p "$T/bin" "$T/gates"
cat > "$T/bin/gh" <<'GH'
#!/bin/sh
n=0
[ -f "$FAKE_GH_COUNT" ] && n=$(cat "$FAKE_GH_COUNT")
echo $((n + 1)) > "$FAKE_GH_COUNT"
if [ "$n" -lt "${FAKE_GH_UNKNOWN:-0}" ]; then
  sed 's/"mergeable": *"[A-Z]*"/"mergeable":"UNKNOWN"/' "$FAKE_GH_JSON"
else
  cat "$FAKE_GH_JSON"
fi
GH
chmod +x "$T/bin/gh"
export PATH="$T/bin:$PATH" RCSR_ROOT="$T/clone" RCSR_GATES="$T/gates" RCSR_BASE=main
export FAKE_GH_COUNT=$T/count RCSR_RETRY_SLEEP=0 RCSR_CRATE=crate-x

pr_json() {
  printf '{"state":"%s","baseRefName":"%s","headRefName":"feat","headRefOid":"%s","mergeable":"%s","files":[{"path":"shared.txt"},{"path":"src/a.rs"}]}\n' \
    "$1" "$2" "${PRHEAD:-$head}" "$3" > "$T/pr.json"
  export FAKE_GH_JSON=$T/pr.json
}
run() { bash "$TOOLS/verifier-check.sh" "$@" 2>&1; }

printf 'ok line\n' > "$T/log-a.log"
printf '%s\n' "unit|$T/log-a.log|ok [a-z]+" > "$T/claims-ok"
printf '%s\n' "unit|$T/log-a.log|ok [a-z]+" "gone|$T/missing.log|x" > "$T/claims-nolog"
printf '%s\n' "unit|$T/log-a.log|zzz" > "$T/claims-nomatch"

pr_json OPEN main MERGEABLE
out=$(run 7 --claims "$T/claims-ok" --scope 'shared.txt' --scope 'src/*'); rc=$?
check ok-rc "$rc" 0
check ok-state "$(grep -c "^state: OPEN  base: main  mergeable: MERGEABLE  head: $head" <<<"$out")" 1
check ok-found "$(grep -c '|found' <<<"$out")" 1
check ok-merge "$(grep -c "^merge: gh pr merge 7 --squash --delete-branch --match-head-commit $head --subject" <<<"$out")" 1
check ok-stat "$(grep -c 'src/a.rs' <<<"$out")" 2
out=$(run 7 --claims "$T/claims-nolog"); rc=$?
check nolog-rc "$rc" 1
check nolog-msg "$(grep -c '|no log$' <<<"$out")" 1
out=$(run 7 --claims "$T/claims-nomatch"); rc=$?
check nomatch-rc "$rc" 1
check nomatch-msg "$(grep -c '|no match$' <<<"$out")" 1
out=$(run 7 --base other); rc=$?
check wrongbase-rc "$rc" 1
out=$(run 7 --scope 'src/*'); rc=$?
check scope-rc "$rc" 1
check scope-msg "$(grep -c '  shared.txt out of scope' <<<"$out")" 1
pr_json MERGED main MERGEABLE
out=$(run 7); rc=$?
check merged-rc "$rc" 1
pr_json OPEN main CONFLICTING
out=$(run 7); rc=$?
check conflict-rc "$rc" 1
check conflict-file "$(sed -n '/^conflicts:/,/^claims:/p' <<<"$out" | grep -c '  shared.txt')" 1
pr_json OPEN main MERGEABLE
rm -f "$FAKE_GH_COUNT"
out=$(FAKE_GH_UNKNOWN=2 run 7); rc=$?
check unknown-retry-rc "$rc" 0
check unknown-retry-count "$(cat "$FAKE_GH_COUNT")" 3
out=$(run); rc=$?
check usage-rc "$rc" 2
out=$(run abc); rc=$?
check usage-nonnumeric-rc "$rc" 2

# worktree section: gh pr merge --delete-branch removes the worktree that has the head branch
pr_json OPEN main MERGEABLE
out=$(run 7); check wt-none-msg "$(grep -c '^  none: gh pr merge --delete-branch has no worktree' <<<"$out")" 1
git_q -C "$T/clone" worktree add -q "$T/wt-feat" feat
out=$(run 7); rc=$?
check wt-clean-rc "$rc" 0
check wt-clean-msg "$(grep -c "^  $T/wt-feat clean at head" <<<"$out")" 1
printf 'x\n' > "$T/wt-feat/untracked.txt"
out=$(run 7); rc=$?
check wt-dirty-rc "$rc" 1
check wt-dirty-msg "$(grep -c "^  $T/wt-feat dirty" <<<"$out")" 1
rm "$T/wt-feat/untracked.txt"
git_q -C "$T/wt-feat" commit -q --allow-empty -m ahead
out=$(run 7); rc=$?
check wt-ahead-rc "$rc" 1
check wt-ahead-msg "$(grep -c "^  $T/wt-feat at " <<<"$out")" 1
git_q -C "$T/wt-feat" reset -q --hard "$head"
pr_json MERGED main MERGEABLE
out=$(run 7); check wt-merged-none "$(grep -c '^  none:' <<<"$out")" 1
pr_json OPEN main MERGEABLE
git_q -C "$T/clone" worktree remove "$T/wt-feat"


# merge line: delete the branch and take the body from a file
pr_json OPEN main MERGEABLE
out=$(run 7)
check merge-delete-branch "$(grep -c '^merge: .*--delete-branch' <<<"$out")" 1
check merge-body-file "$(grep -c "^merge: .*--body-file" <<<"$out")" 1
check merge-no-inline-body "$(grep -c "^merge: .*--body " <<<"$out")" 0

# claims on the commit that merges: RC_HEAD in the log against the PR head over the crate directory and scripts
git_q -C "$T/clone" checkout -q -b feat2 "$head"
mkdir -p "$T/clone/crate-x" "$T/clone/docs" "$T/clone/scripts"
printf 'code\n' > "$T/clone/crate-x/lib.rs"
git_q -C "$T/clone" add -A
git_q -C "$T/clone" commit -q -m "crate"
logsha=$(git -C "$T/clone" rev-parse HEAD)
printf 'doc\n' > "$T/clone/docs/n.md"
git_q -C "$T/clone" add -A
git_q -C "$T/clone" commit -q -m "docs only"
docsha=$(git -C "$T/clone" rev-parse HEAD)
printf 'code 2\n' > "$T/clone/crate-x/lib.rs"
git_q -C "$T/clone" commit -q -am "crate change"
codesha=$(git -C "$T/clone" rev-parse HEAD)
git_q -C "$T/clone" checkout -q --detach "$docsha"
printf '#!/bin/sh\n' > "$T/clone/scripts/run.sh"
git_q -C "$T/clone" add -A
git_q -C "$T/clone" commit -q -m "script change"
scriptsha=$(git -C "$T/clone" rev-parse HEAD)
git_q -C "$T/clone" checkout -q main
printf 'RC_HEAD sha=%s dirty=0\nok line\n' "$logsha" > "$T/log-h.log"
printf '%s\n' "unit|$T/log-h.log|ok [a-z]+" > "$T/claims-h"
PRHEAD=$logsha pr_json OPEN main MERGEABLE
out=$(PRHEAD=$logsha run 7 --claims "$T/claims-h"); rc=$?
check head-same-rc "$rc" 0
check head-same-found "$(grep -c '|found$' <<<"$out")" 1
PRHEAD=$docsha pr_json OPEN main MERGEABLE
out=$(PRHEAD=$docsha run 7 --claims "$T/claims-h"); rc=$?
check head-docs-only-rc "$rc" 0
check head-docs-only-found "$(grep -c '|found$' <<<"$out")" 1
PRHEAD=$codesha pr_json OPEN main MERGEABLE
out=$(PRHEAD=$codesha run 7 --claims "$T/claims-h"); rc=$?
check head-stale-rc "$rc" 1
check head-stale-row "$(grep -c '|stale' <<<"$out")" 1
check head-stale-not-found "$(grep -c '|found$' <<<"$out")" 0
PRHEAD=$scriptsha pr_json OPEN main MERGEABLE
out=$(PRHEAD=$scriptsha run 7 --claims "$T/claims-h"); rc=$?
check head-scripts-stale-rc "$rc" 1
check head-scripts-stale-row "$(grep -c '|stale' <<<"$out")" 1
# a log without RC_HEAD, or with a head the repository does not hold, is an unknown head: not stale, no exit 1
PRHEAD=$codesha pr_json OPEN main MERGEABLE
out=$(PRHEAD=$codesha run 7 --claims "$T/claims-ok"); rc=$?
check head-unknown-rc "$rc" 0
check head-unknown-row "$(grep -c '|found (unknown head)$' <<<"$out")" 1
printf 'RC_HEAD sha=%s dirty=0\nok line\n' 0123456789012345678901234567890123456789 > "$T/log-x.log"
printf '%s\n' "unit|$T/log-x.log|ok [a-z]+" > "$T/claims-x"
out=$(PRHEAD=$codesha run 7 --claims "$T/claims-x"); rc=$?
check head-missing-commit-rc "$rc" 0
check head-missing-commit-row "$(grep -c '|found (unknown head)$' <<<"$out")" 1
# a log whose test result line ran nothing is empty, also when the claim pattern matches that line
printf 'RC_HEAD sha=%s dirty=0\ntest golden_a ... ignored\ntest result: ok. 0 passed; 0 failed; 2 ignored; 0 measured; 0 filtered out\n' "$logsha" > "$T/log-e.log"
printf '%s\n' "golden|$T/log-e.log|test result: ok" > "$T/claims-e"
PRHEAD=$logsha pr_json OPEN main MERGEABLE
out=$(PRHEAD=$logsha run 7 --claims "$T/claims-e"); rc=$?
check empty-rc "$rc" 1
check empty-row "$(grep -c '|empty$' <<<"$out")" 1
# no match stays no match, whatever the head
printf '%s\n' "unit|$T/log-h.log|zzz" > "$T/claims-z"
out=$(PRHEAD=$codesha run 7 --claims "$T/claims-z"); rc=$?
check nomatch-before-stale-rc "$rc" 1
check nomatch-before-stale-row "$(grep -c '|no match$' <<<"$out")" 1
unset PRHEAD
pr_json OPEN main MERGEABLE

# read-only: the clone's refs and worktree are unchanged apart from the fetch
check readonly-status "$(git -C "$T/clone" status --porcelain)" ""
check readonly-no-worktrees "$(git -C "$T/clone" worktree list | wc -l)" 1

if [ "$fails" -ne 0 ]; then
  echo "test-verifier-check: $fails failed"
  exit 1
fi
echo "test-verifier-check: ok"
