#!/usr/bin/env bash
# Usage: test-wt.sh
# Hermetic test of wt-new.sh and wt-done.sh against a temp bare origin and clone, with a fake gh.
# Writes: a temp dir that it removes.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/lib/machine.sh"
. "$HERE/lib/fakes.sh"
TOOLS=$HERE/..
T=$(cd "$(mktemp -d)" && pwd -P)
cleanup() {
  [ -z "${HOLD_PID:-}" ] || release
  rm -rf "$T"
}
trap cleanup EXIT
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
git_q -C "$T/clone" commit -q --allow-empty -m init
git_q -C "$T/clone" push -q origin main
mkdir -p "$T/gates" "$T/bin"
cat > "$T/bin/gh" <<'GH'
#!/bin/sh
case "$*" in
  *headRefOid*) printf '%s %s\n' "${FAKE_GH_STATE:-OPEN}" "${FAKE_GH_HEAD:-}" ;;
  *) printf '%s\n' "${FAKE_GH_STATE:-OPEN}" ;;
esac
GH
chmod +x "$T/bin/gh"
export PATH="$T/bin:$PATH" RCSR_ROOT="$T/clone" RCSR_GATES="$T/gates" RCSR_BASE=main
WT=$T/clone/worktrees
sha=$(git -C "$T/clone" rev-parse origin/main)
export FAKE_GH_HEAD=$sha

new() { bash "$TOOLS/wt-new.sh" "$@" 2>&1; }
done_() { bash "$TOOLS/wt-done.sh" "$@" 2>&1; }

# wt-new
out=$(new 5 alpha-one); rc=$?
check new-rc "$rc" 0
check new-W "$(grep '^W=' <<<"$out")" "W=$WT/issue-5-alpha-one"
check new-BRANCH "$(grep '^BRANCH=' <<<"$out")" "BRANCH=issue/5-alpha-one"
check new-BASE_SHA "$(grep '^BASE_SHA=' <<<"$out")" "BASE_SHA=$sha"
check new-SCRATCH "$(grep '^SCRATCH=' <<<"$out")" "SCRATCH=$T/gates/issue5-scratch"
check new-scratch-dir "$([ -d "$T/gates/issue5-scratch" ] && echo yes)" yes
check new-head "$(git -C "$WT/issue-5-alpha-one" rev-parse HEAD)" "$sha"
check new-no-upstream "$(git -C "$T/clone" config --get branch.issue/5-alpha-one.merge)" ""
out=$(new 5 alpha-one); rc=$?
check new-again-rc "$rc" 1
out=$(new 6 Bad_Slug); rc=$?
check new-badslug-rc "$rc" 1
check new-badslug-nothing "$([ -e "$WT/issue-6-Bad_Slug" ] && echo yes || echo no)" no
out=$(new 7 x --base nosuch); rc=$?
check new-nobase-rc "$rc" 1
out=$(new 7); rc=$?
check new-usage-rc "$rc" 2
git_q -C "$T/clone" branch --no-track issue/8-taken origin/main
out=$(new 8 taken); rc=$?
check new-branch-exists-rc "$rc" 1
out=$(new --research probe-a); rc=$?
check research-rc "$rc" 0
check research-detached "$(git -C "$WT/research-probe-a" symbolic-ref -q HEAD || echo detached)" detached
check research-scratch "$([ -d "$T/gates/research-probe-a-scratch" ] && echo yes)" yes
check research-no-branch "$(git -C "$T/clone" branch --list 'issue/*probe*')" ""

# wt-done refusals
printf 'x\n' > "$WT/issue-5-alpha-one/untracked.txt"
out=$(FAKE_GH_STATE=MERGED done_ 5); rc=$?
check done-dirty-rc "$rc" 1
check done-dirty-msg "$(grep -c 'not clean' <<<"$out")" 1
rm "$WT/issue-5-alpha-one/untracked.txt"
out=$(FAKE_GH_STATE=OPEN done_ 5); rc=$?
check done-open-rc "$rc" 1
check done-open-msg "$(grep -c 'not MERGED' <<<"$out")" 1
hold "cd $(printf %q "$WT/issue-5-alpha-one")"; check done-busy-ready $? 0
out=$(FAKE_GH_STATE=MERGED done_ 5); rc=$?
check done-busy-rc "$rc" 1
check done-busy-msg "$(grep -c "process $HOLD_PID has its cwd" <<<"$out")" 1
release
out=$(FAKE_GH_STATE=MERGED done_ 99); rc=$?
check done-none-rc "$rc" 1
out=$(done_); rc=$?
check done-usage-rc "$rc" 2

# dry run changes nothing
git_q -C "$WT/issue-5-alpha-one" push -q -u origin issue/5-alpha-one 2>/dev/null
out=$(FAKE_GH_STATE=MERGED done_ 5 --dry-run); rc=$?
check dry-rc "$rc" 0
check dry-remote-line "$(grep -c 'would: git push origin --delete issue/5-alpha-one' <<<"$out")" 1
check dry-worktree "$([ -d "$WT/issue-5-alpha-one" ] && echo yes)" yes
check dry-branch "$(git -C "$T/clone" branch --list issue/5-alpha-one | wc -l)" 1
check dry-remote "$(git -C "$T/origin.git" branch --list issue/5-alpha-one | wc -l)" 1

# real removal
out=$(FAKE_GH_STATE=MERGED done_ 5); rc=$?
check done-rc "$rc" 0
check done-worktree "$([ -e "$WT/issue-5-alpha-one" ] && echo yes || echo no)" no
check done-branch "$(git -C "$T/clone" branch --list issue/5-alpha-one | wc -l)" 0
check done-remote "$(git -C "$T/origin.git" branch --list issue/5-alpha-one | wc -l)" 0
check done-other-kept "$([ -d "$WT/research-probe-a" ] && echo yes)" yes

# research needs no PR
out=$(FAKE_GH_STATE=OPEN done_ --research probe-a); rc=$?
check research-done-rc "$rc" 0
check research-done-gone "$([ -e "$WT/research-probe-a" ] && echo yes || echo no)" no

# gh pr merge --delete-branch already removed the worktree: absent is expected, leftovers are cleaned
new 11 gone-case > /dev/null
git_q -C "$WT/issue-11-gone-case" push -q -u origin issue/11-gone-case 2>/dev/null
git_q -C "$T/clone" worktree remove "$WT/issue-11-gone-case"
out=$(FAKE_GH_STATE=OPEN done_ 11); rc=$?
check gone-open-rc "$rc" 1
check gone-open-branch-kept "$(git -C "$T/clone" branch --list issue/11-gone-case | wc -l)" 1
out=$(FAKE_GH_STATE=MERGED done_ 11 --dry-run); rc=$?
check gone-dry-rc "$rc" 0
check gone-dry-branch-kept "$(git -C "$T/clone" branch --list issue/11-gone-case | wc -l)" 1
out=$(FAKE_GH_STATE=MERGED done_ 11); rc=$?
check gone-leftover-rc "$rc" 0
check gone-leftover-msg "$(grep -c '^already gone: no worktree for issue 11' <<<"$out")" 1
check gone-leftover-local "$(git -C "$T/clone" branch --list issue/11-gone-case | wc -l)" 0
check gone-leftover-remote "$(git -C "$T/origin.git" branch --list issue/11-gone-case | wc -l)" 0
out=$(FAKE_GH_STATE=MERGED done_ 12 --pr 40); rc=$?
check gone-clean-rc "$rc" 0
check gone-clean-msg "$(grep -c '^already gone: no worktree for issue 12' <<<"$out")" 1
out=$(FAKE_GH_STATE=OPEN done_ 12 --pr 40); rc=$?
check gone-clean-open-rc "$rc" 1
out=$(done_ 12 --pr x); rc=$?
check gone-pr-usage-rc "$rc" 2
out=$(done_ --research probe-b --pr 40); rc=$?
check gone-research-pr-usage-rc "$rc" 2

# wt-done keeps commits that the merged PR does not contain
exists() { [ -e "$1" ] && echo yes || echo no; }
commit() { git_q -C "$1" commit -q --allow-empty -m "$2"; git -C "$1" rev-parse HEAD; }
new 21 unpushed > /dev/null
w=$WT/issue-21-unpushed
a=$(commit "$w" a)
git_q -C "$w" push -q -u origin issue/21-unpushed 2>/dev/null
commit "$w" b > /dev/null
check done-unpushed-clean "$(git -C "$w" status --porcelain)" ""
out=$(FAKE_GH_STATE=MERGED FAKE_GH_HEAD=$a done_ 21 --dry-run); rc=$?
check dry-unpushed-rc "$rc" 1
check dry-unpushed-would-lines "$(grep -c '^would:' <<<"$out")" 0
out=$(FAKE_GH_STATE=MERGED FAKE_GH_HEAD=$a done_ 21); rc=$?
check done-unpushed-rc "$rc" 1
check done-unpushed-msg "$(grep -c 'not in the merged PR' <<<"$out")" 1
check done-unpushed-worktree "$(exists "$w")" yes
check done-unpushed-local "$(git -C "$T/clone" branch --list issue/21-unpushed | wc -l)" 1
check done-unpushed-remote "$(git -C "$T/origin.git" branch --list issue/21-unpushed | wc -l)" 1

new 22 pushed-after-merge > /dev/null
w=$WT/issue-22-pushed-after-merge
a=$(commit "$w" a)
commit "$w" b > /dev/null
git_q -C "$w" push -q -u origin issue/22-pushed-after-merge 2>/dev/null
git_q -C "$w" reset -q --hard "$a"
out=$(FAKE_GH_STATE=MERGED FAKE_GH_HEAD=$a done_ 22); rc=$?
check done-pushed-after-merge-rc "$rc" 1
check done-pushed-after-merge-msg "$(grep -c 'not in the merged PR' <<<"$out")" 1
check done-pushed-after-merge-worktree "$(exists "$w")" yes
check done-pushed-after-merge-local "$(git -C "$T/clone" branch --list issue/22-pushed-after-merge | wc -l)" 1
check done-pushed-after-merge-remote "$(git -C "$T/origin.git" branch --list issue/22-pushed-after-merge | wc -l)" 1

new 23 behind > /dev/null
w=$WT/issue-23-behind
a=$(commit "$w" a)
c=$(commit "$w" c)
git_q -C "$w" push -q -u origin issue/23-behind 2>/dev/null
git_q -C "$w" reset -q --hard "$a"
out=$(FAKE_GH_STATE=MERGED FAKE_GH_HEAD=$c done_ 23); rc=$?
check done-behind-rc "$rc" 0
check done-behind-worktree "$(exists "$w")" no
check done-behind-local "$(git -C "$T/clone" branch --list issue/23-behind | wc -l)" 0
check done-behind-remote "$(git -C "$T/origin.git" branch --list issue/23-behind | wc -l)" 0

new 24 head-missing > /dev/null
w=$WT/issue-24-head-missing
commit "$w" a > /dev/null
missing=1111111111111111111111111111111111111111
out=$(FAKE_GH_STATE=MERGED FAKE_GH_HEAD=$missing done_ 24); rc=$?
check done-head-missing-rc "$rc" 1
check done-head-missing-msg "$(grep -c 'is not in this clone' <<<"$out")" 1
check done-head-missing-worktree "$(exists "$w")" yes
check done-head-missing-local "$(git -C "$T/clone" branch --list issue/24-head-missing | wc -l)" 1

new 25 leftover-unpushed > /dev/null
w=$WT/issue-25-leftover-unpushed
commit "$w" a > /dev/null
git_q -C "$T/clone" worktree remove "$w"
out=$(FAKE_GH_STATE=MERGED FAKE_GH_HEAD=$sha done_ 25 --pr 1); rc=$?
check leftover-unpushed-rc "$rc" 1
check leftover-unpushed-msg "$(grep -c 'not in the merged PR' <<<"$out")" 1
check leftover-unpushed-local "$(git -C "$T/clone" branch --list issue/25-leftover-unpushed | wc -l)" 1

new 26 leftover-remote-ahead > /dev/null
w=$WT/issue-26-leftover-remote-ahead
a=$(commit "$w" a)
commit "$w" b > /dev/null
git_q -C "$w" push -q -u origin issue/26-leftover-remote-ahead 2>/dev/null
git_q -C "$w" reset -q --hard "$a"
git_q -C "$T/clone" worktree remove "$w"
out=$(FAKE_GH_STATE=MERGED FAKE_GH_HEAD=$a done_ 26 --pr 1); rc=$?
check leftover-remote-ahead-rc "$rc" 1
check leftover-remote-ahead-msg "$(grep -c 'not in the merged PR' <<<"$out")" 1
check leftover-remote-ahead-local "$(git -C "$T/clone" branch --list issue/26-leftover-remote-ahead | wc -l)" 1
check leftover-remote-ahead-remote "$(git -C "$T/origin.git" branch --list issue/26-leftover-remote-ahead | wc -l)" 1

if [ "$fails" -ne 0 ]; then
  echo "test-wt: $fails failed"
  exit 1
fi
echo "test-wt: ok"
