#!/usr/bin/env bash
# Usage: merge-guard.sh <PR> --pre
#        merge-guard.sh <PR> --post <merge sha>
# Reads: $VLOCAL/verifier/<PR>/merged.stamp (written by verify-merged.sh without --tip: base, head and tree of the verified merge).
# Writes: nothing (git fetch only).
# --pre: run directly before `gh pr merge`. git fetch origin, then compare origin/$BASE and the PR head with the stamp. `no stamp`, `base moved` or
#   `head moved` is exit 1: do not merge, rerun verify-merged.sh <PR> --lints. Otherwise prints `guard ok: base <sha12> head <sha12>`.
# --post <sha>: run directly after the merge. Compares the tree of <sha> with the stamp tree. A different tree is `race:` and exit 1: run
#   verify-merged.sh <PR> --tip --lints --build and report the race. Squash and merge commits both carry the tree of base plus head.
# A residual window of seconds between --pre and the server side merge stays; --post closes it by detection.
# Exit: 0 ok; 1 refused or race; 2 usage.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

bad_usage() { echo "merge-guard: $1" >&2; usage >&2; exit 2; }
pr= mode= sha=
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --pre) mode=pre ;;
    --post) mode=post; [ $# -ge 2 ] || bad_usage "--post needs a merge sha"; sha=$2; shift ;;
    -*) bad_usage "unknown option $1" ;;
    *) [ -z "$pr" ] || bad_usage "one pull request number"; pr=$1 ;;
  esac
  shift
done
case "$pr" in ''|*[!0-9]*) bad_usage "a pull request number is required" ;; esac
[ -n "$mode" ] || bad_usage "select --pre or --post"

stamp=$VLOCAL/verifier/$pr/merged.stamp
[ -s "$stamp" ] || { echo "no stamp: $stamp; run verify-merged.sh $pr --lints"; exit 1; }
field() { sed -n "s/^$1=//p" "$stamp" | head -n 1; }
sbase=$(field base) shead=$(field head) stree=$(field tree)
[ -n "$sbase" ] && [ -n "$shead" ] && [ -n "$stree" ] || { echo "no stamp: $stamp is incomplete; run verify-merged.sh $pr --lints"; exit 1; }

git -C "$RCSR_ROOT" fetch -q origin || { echo "merge-guard: git fetch origin failed" >&2; exit 1; }
if [ "$mode" = pre ]; then
  base=$(git -C "$RCSR_ROOT" rev-parse "origin/$BASE") || { echo "merge-guard: no origin/$BASE" >&2; exit 1; }
  head=$(cd "$RCSR_ROOT" && gh pr view "$pr" --json headRefOid -q .headRefOid) || { echo "merge-guard: gh pr view $pr failed" >&2; exit 1; }
  if [ "$base" != "$sbase" ]; then
    echo "base moved: stamp ${sbase:0:12}, origin/$BASE ${base:0:12}; rerun verify-merged.sh $pr --lints"
    exit 1
  fi
  if [ "$head" != "$shead" ]; then
    echo "head moved: stamp ${shead:0:12}, PR head ${head:0:12}; rerun verify-merged.sh $pr --lints"
    exit 1
  fi
  echo "guard ok: base ${base:0:12} head ${head:0:12}"
  exit 0
fi

tree=$(git -C "$RCSR_ROOT" rev-parse "$sha^{tree}" 2> /dev/null) || { echo "merge-guard: unknown commit $sha" >&2; exit 1; }
if [ "$tree" != "$stree" ]; then
  echo "race: merge tree ${tree:0:12} is not the verified tree ${stree:0:12}; run verify-merged.sh $pr --tip --lints --build and report it"
  exit 1
fi
echo "guard ok: merge tree ${tree:0:12} is the verified tree"
