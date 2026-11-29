#!/usr/bin/env bash
# Usage: verifier-check.sh <pr> [--base <branch>] [--claims <file>] [--scope <glob>]...
# Read-only evidence check for the verifier. git fetch origin, then prints:
#   state: <OPEN|MERGED|CLOSED>  base: <name>  mergeable: <MERGEABLE|CONFLICTING|UNKNOWN>  head: <sha>
#   files: one changed path per line, `out of scope` after a path that matches no --scope glob
#   stat:  git diff --stat origin/<base>...<head>
#   worktree: for an OPEN PR, the worktree that has the head branch checked out: none | clean at head | dirty | at another commit than the PR head.
#     `gh pr merge --delete-branch` removes that worktree after the merge (gh 2.103.3), so dirty or behind is exit 1 and none is expected after it.
#   conflicts: on CONFLICTING, git merge-tree --write-tree --name-only origin/<base> <head>
#   claims: one row per line `<label>|<log path>|<ERE>` of the claims file: found | no match | no log | empty | stale | found (unknown head)
#     empty: the log matches but test-summary.sh gives `verdict: empty` (no test ran, rule 70). stale: the first line `RC_HEAD sha=<commit>` of the log names a commit whose
#     <crate dir> or scripts differ from the PR head (rule 71). unknown head: no RC_HEAD line, or a commit this repository lacks; not stale, the verifier decides.
#   guard: the merge-guard.sh --pre and --post commands, to run directly before and after the merge (verify-merged.sh without --tip writes the stamp they read)
#   merge: the command to run, with subject and body-file placeholders and --delete-branch; never executed
# Retries while an OPEN PR has mergeable UNKNOWN, every 5 s for up to 60 s.
# Writes: nothing (git fetch only).
# Exit: 0 when state OPEN, base matches (default $BASE), MERGEABLE, every claim found (or found with an unknown head), nothing out of scope and the worktree (if any) clean at the PR head; 1 otherwise; 2 usage.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
base=$BASE
SUMMARY=$(dirname "${BASH_SOURCE[0]}")/test-summary.sh
claims=
scopes=()
pr=
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --base) [ $# -ge 2 ] || { usage >&2; exit 2; }; base=$2; shift ;;
    --claims) [ $# -ge 2 ] || { usage >&2; exit 2; }; claims=$2; shift ;;
    --scope) [ $# -ge 2 ] || { usage >&2; exit 2; }; scopes+=("$2"); shift ;;
    -*) usage >&2; exit 2 ;;
    *) [ -z "$pr" ] || { usage >&2; exit 2; }; pr=$1 ;;
  esac
  shift
done
case "$pr" in ''|*[!0-9]*) usage >&2; exit 2 ;; esac
if [ -n "$claims" ] && [ ! -r "$claims" ]; then
  echo "claims file $claims unreadable" >&2
  exit 2
fi
sleep_s=${RCSR_RETRY_SLEEP:-5}
bad=0
git -C "$ROOT" fetch -q origin || { echo "git fetch origin failed" >&2; exit 1; }
tries=0
while :; do
  json=$(cd "$ROOT" && gh pr view "$pr" --json state,baseRefName,headRefName,headRefOid,mergeable,files) \
    || { echo "gh pr view $pr failed" >&2; exit 1; }
  mergeable=$(jq -r .mergeable <<<"$json")
  [ "$mergeable" = UNKNOWN ] && [ "$(jq -r .state <<<"$json")" = OPEN ] && [ "$tries" -lt 12 ] || break
  tries=$((tries + 1))
  sleep "$sleep_s"
done
state=$(jq -r .state <<<"$json")
pbase=$(jq -r .baseRefName <<<"$json")
head=$(jq -r .headRefOid <<<"$json")
echo "state: $state  base: $pbase  mergeable: $mergeable  head: $head"
[ "$state" = OPEN ] || bad=1
[ "$pbase" = "$base" ] || { echo "base: PR targets $pbase, expected $base"; bad=1; }
[ "$mergeable" = MERGEABLE ] || bad=1

echo "files:"
while IFS= read -r f; do
  [ -n "$f" ] || continue
  mark=
  if [ "${#scopes[@]}" -gt 0 ]; then
    mark=" out of scope"
    for g in "${scopes[@]}"; do
      # shellcheck disable=SC2254
      case "$f" in $g) mark=; break ;; esac
    done
    [ -z "$mark" ] || bad=1
  fi
  echo "  $f$mark"
done < <(jq -r '.files[].path' <<<"$json")

if ! git -C "$ROOT" cat-file -e "$head^{commit}" 2>/dev/null; then
  git -C "$ROOT" fetch -q origin "pull/$pr/head" 2>/dev/null
fi
echo "stat:"
git -C "$ROOT" diff --stat "origin/$base...$head" | sed 's/^/  /'
if [ "$mergeable" = CONFLICTING ]; then
  echo "conflicts:"
  git -C "$ROOT" merge-tree --write-tree --name-only "origin/$base" "$head" | sed 's/^/  /'
fi

echo "worktree:"
hbranch=$(jq -r '.headRefName // empty' <<<"$json")
wpath=
if [ "$state" = OPEN ] && [ -n "$hbranch" ]; then
  wpath=$(git -C "$ROOT" worktree list --porcelain \
    | awk -v want="branch refs/heads/$hbranch" '/^worktree / { p = substr($0, 10) } $0 == want { print p; exit }')
fi
if [ -z "$wpath" ]; then
  echo "  none: gh pr merge --delete-branch has no worktree to remove"
else
  whead=$(git -C "$wpath" rev-parse HEAD 2>/dev/null)
  if [ -n "$(git -C "$wpath" status --porcelain 2>/dev/null)" ]; then
    echo "  $wpath dirty: gh pr merge --delete-branch removes this worktree"
    bad=1
  elif [ "$whead" != "$head" ]; then
    echo "  $wpath at ${whead:0:12}, PR head ${head:0:12}: gh pr merge --delete-branch removes this worktree"
    bad=1
  else
    echo "  $wpath clean at head"
  fi
fi

echo "claims:"
if [ -n "$claims" ]; then
  crate=$(crate_dir "$RCSR_ROOT" 2> /dev/null)
  crate=${crate##*/}
  while IFS='|' read -r label log ere; do
    case "$label" in ''|'#'*) continue ;; esac
    if [ ! -f "$log" ]; then
      res="no log"
    elif ! grep -qE -- "$ere" "$log"; then
      res="no match"
    elif sum=$("$SUMMARY" "$log"); [[ $sum == *$'\nverdict: empty' ]]; then
      res=empty
    else
      res=found
      lhead=$(sed -n 's/^RC_HEAD sha=\([0-9a-f]\{40\}\) .*/\1/p;/^RC_HEAD /q' "$log" | head -n 1)
      if [ -z "$lhead" ] || ! git -C "$ROOT" cat-file -e "$lhead^{commit}" 2> /dev/null; then
        res="found (unknown head)"
      elif [ -n "$crate" ] && ! git -C "$ROOT" diff --quiet "$lhead" "$head" -- "$crate" scripts; then
        res=stale
      fi
    fi
    case "$res" in found | "found (unknown head)") ;; *) bad=1 ;; esac
    echo "  $label|$log|$ere|$res"
  done < "$claims"
fi
echo "guard: verksted/_tools/merge-guard.sh $pr --pre   (then, after the merge: merge-guard.sh $pr --post <merge sha>)"
echo "merge: gh pr merge $pr --squash --delete-branch --subject '<subject>' --body-file '<file>'"
exit "$bad"
