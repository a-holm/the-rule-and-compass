#!/usr/bin/env bash
# Usage: test-h1-swap-guard.sh
# Hermetic test of h1-swap-guard.sh: all 16 states of ok, refused, binH1 and addendum against ub and check_bin; step 3 refusal;
# every operation sequence up to length 3 (refuse, reset, post addendum 2, write ok) never leaves ok and refused together; mutants of the guard each fail a named check.
# Writes: a temp dir that it removes.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/lib/machine.sh"
GUARD=$HERE/../h1-swap-guard.sh
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
P=$T/p; RUNS=$P/runs
names=""
check() {
  local name=$1 got=$2 want=$3
  [ "$got" = "$want" ] || names="$names $name:'$got'!='$want'"
}

# fresh <ok> <refused> <binH1> <addendum>: a pilot root in the given file state; the sha256 files always exist.
fresh() {
  rm -rf "$P"; mkdir -p "$P/bin" "$P/h1-swap" "$RUNS"
  echo pre > "$P/bin/rcsr"; echo h1 > "$P/bin/rcsr-h1"
  (cd "$P/bin" && sha256sum rcsr > rcsr.sha256 && sha256sum rcsr-h1 > rcsr-h1.sha256)
  [ "$3" = 1 ] || rm "$P/bin/rcsr-h1"
  [ "$3" != 1 ] || chmod +x "$P/bin/rcsr-h1"
  [ "$1" = 0 ] || echo ok > "$P/h1-swap.ok"
  [ "$2" = 0 ] || : > "$P/h1-swap.refused"
  [ "$4" = 0 ] || echo url > "$P/h1-swap/addendum2.url"
  return 0
}
both() { [ -e "$P/h1-swap.ok" ] && [ -e "$P/h1-swap.refused" ] && echo both || echo no; }

# suite <guard file>: appends the failing checks to $names.
suite() {
  local g=$1 o r b a want_ok want_ub want_chk n h1 ub_bin chk_h1 chk_pre chk_other
  for o in 0 1; do for r in 0 1; do for b in 0 1; do for a in 0 1; do
    n=tt-ok$o-ref$r-bin$b-add$a
    fresh $o $r $b $a
    want_ok=0; [ "$o" = 1 ] && [ "$r" = 0 ] && want_ok=1
    want_ub=pre; [ $want_ok = 1 ] && [ "$b" = 1 ] && want_ub=h1
    want_chk=1; [ $want_ok = 1 ] && [ "$b" = 1 ] && want_chk=0
    read -r ub_bin chk_h1 chk_pre chk_other < <(
      BIN=$P/bin/rcsr; . "$g"
      ub h1; ub_bin=$(basename "$BIN")
      BIN=$BIN_H1 HZ=h1 check_bin 2> /dev/null; c1=$?
      BIN=$BIN_PRE HZ=h24a check_bin 2> /dev/null; c2=$?
      BIN=$BIN_H1 HZ=h24a check_bin 2> /dev/null; c3=$?
      echo "$ub_bin $c1 $c2 $c3")
    check "$n-ub" "$ub_bin" "$([ $want_ub = h1 ] && echo rcsr-h1 || echo rcsr)"
    check "$n-check-h1" "$chk_h1" "$want_chk"
    check "$n-check-pre" "$chk_pre" 0
    check "$n-check-h24a-on-h1" "$chk_other" 1
    (BIN=$P/bin/rcsr; . "$g"; ub h24a; [ "$(basename "$BIN") $HZ" = "rcsr h24a" ]); check "$n-ub-h24a" $? 0
  done; done; done; done

  # an empty ok file is absent
  fresh 0 0 1 1; : > "$P/h1-swap.ok"
  (BIN=$P/bin/rcsr; . "$g"; h1_ok); check empty-ok-is-absent $? 1

  # step 3 refuses while refused exists, with proof and addendum 2 present
  fresh 0 0 1 1
  (BIN=$P/bin/rcsr; . "$g"; h1_refuse "#9 not in C" 2> /dev/null; h1_write_ok 1 2> /dev/null); check step3-refused-rc $? 1
  check step3-refused-no-ok "$([ -e "$P/h1-swap.ok" ] && echo ok || echo none)" none
  check step3-refused-stays "$([ -e "$P/h1-swap.refused" ] && echo refused || echo none)" refused
  # step 3 needs the proof and addendum 2
  fresh 0 0 1 1
  (BIN=$P/bin/rcsr; . "$g"; h1_write_ok 0 2> /dev/null); check step3-no-proof-rc $? 1
  fresh 0 0 1 0
  (BIN=$P/bin/rcsr; . "$g"; h1_write_ok 1 2> /dev/null); check step3-no-addendum-rc $? 1
  fresh 0 0 1 1
  (BIN=$P/bin/rcsr; . "$g"; h1_write_ok 1); check step3-clean-rc $? 0
  (BIN=$P/bin/rcsr; . "$g"; h1_ok); check step3-clean-ok $? 0

  # a corrected rerun of step 1 clears refused, ok and addendum 2; step 3 then needs a new addendum 2
  fresh 0 0 1 1
  (BIN=$P/bin/rcsr; . "$g"; h1_refuse "#9 not in C" 2> /dev/null; h1_reset); check rerun-reset-rc $? 0
  check rerun-refused-cleared "$([ -e "$P/h1-swap.refused" ] && echo refused || echo none)" none
  (BIN=$P/bin/rcsr; . "$g"; h1_write_ok 1 2> /dev/null); check rerun-needs-new-addendum $? 1
  echo url > "$P/h1-swap/addendum2.url"
  (BIN=$P/bin/rcsr; . "$g"; h1_write_ok 1); check rerun-then-ok $? 0
  # a rerun that finds a cause again ends with refused and no ok
  (BIN=$P/bin/rcsr; . "$g"; h1_reset; h1_refuse "gate record missing" 2> /dev/null)
  check rerun-refuse-no-ok "$(ls "$P"/h1-swap.* | tr '\n' ' ')" "$P/h1-swap.refused "
  (BIN=$P/bin/rcsr; . "$g"; BIN=$BIN_H1 HZ=h1 check_bin 2> /dev/null); check rerun-refuse-check $? 1
  fresh 1 0 1 1
  (BIN=$P/bin/rcsr; . "$g"; h1_reset); check reset-clears-ok "$(ls "$P"/h1-swap.* 2> /dev/null | wc -l)" 0
  # a refusal after ok removes ok
  fresh 1 0 1 1
  (BIN=$P/bin/rcsr; . "$g"; h1_refuse "gate record missing" 2> /dev/null)
  check refuse-removes-ok "$(ls "$P"/h1-swap.* | tr '\n' ' ')" "$P/h1-swap.refused "
  # old cal2-* run dirs stop the reset and change nothing
  fresh 0 1 1 1; mkdir "$RUNS/cal2-h1-s11"
  (BIN=$P/bin/rcsr; . "$g"; h1_reset 2> /dev/null); check reset-cal2-rc $? 1
  check reset-cal2-keeps "$(ls "$P"/h1-swap.* "$P"/h1-swap/* | tr '\n' ' ')" "$P/h1-swap.refused $P/h1-swap/addendum2.url "

  # every sequence of up to three operations leaves ok and refused apart
  local len k ops i op bad=0 seqs=0
  for len in 1 2 3; do for ((k = 0; k < 4 ** len; k++)); do
    fresh 0 0 1 0; ops=""
    for ((i = 0; i < len; i++)); do ops="$ops $(( (k >> (2 * i)) & 3 ))"; done
    for op in $ops; do
      (BIN=$P/bin/rcsr; . "$g"
       case $op in
         0) h1_refuse "cause" ;;
         1) h1_reset ;;
         2) echo url > "$P/h1-swap/addendum2.url" ;;
         3) h1_write_ok 1 ;;
       esac) > /dev/null 2>&1
      [ "$(both)" = no ] || { bad=$((bad + 1)); break; }
    done
    seqs=$((seqs + 1))
  done; done
  check seq-never-both "$bad/$seqs" "0/84"
}

suite "$GUARD"
fails=0
for f in $names; do echo "FAIL $f"; fails=$((fails + 1)); done
[ "$fails" -eq 0 ] || { echo "test-h1-swap-guard: $fails failure(s)"; exit 1; }

# mutant <name> <sed script> <check name that must fail>
mutant() {
  local name=$1 script=$2 want=$3
  sed "$script" "$GUARD" > "$T/mut-$name.sh"
  if cmp -s "$GUARD" "$T/mut-$name.sh"; then echo "FAIL mutant-$name: the script changed nothing"; fails=$((fails + 1)); return; fi
  names=""; suite "$T/mut-$name.sh" 2> /dev/null
  case "$names" in *" $want:"*) ;; *) echo "FAIL mutant-$name: check $want did not fail"; fails=$((fails + 1)) ;; esac
}
mutant ub-ok-only '/^ub()/s/h1_ok/[ -s "$P\/h1-swap.ok" ]/' 'tt-ok1-ref1-bin1-add1-ub'
mutant check-ok-only '/^check_bin()/,/^ub()/s/|| h1_ok ||/|| [ -s "$P\/h1-swap.ok" ] ||/' 'tt-ok1-ref1-bin1-add1-check-h1'
mutant ok-ignores-refused '/^h1_ok()/s/ && \[ ! -e "\$P\/h1-swap.refused" \]//' 'tt-ok1-ref1-bin1-add1-ub'
mutant ok-empty-file '/^h1_ok()/s/-s /-e /' 'empty-ok-is-absent'
mutant write-ignores-refused '/h1-swap.refused exists/d' 'step3-refused-rc'
mutant reset-keeps-refused '/^  rm -f /s/ "\$P\/h1-swap.refused"//' 'rerun-refused-cleared'
mutant reset-keeps-ok '/^  rm -f /s/ "\$P\/h1-swap.ok"//' 'reset-clears-ok'
mutant refuse-keeps-ok '/^h1_refuse()/s/rm -f "\$P\/h1-swap.ok"; //' 'refuse-removes-ok'
mutant reset-keeps-url '/^  rm -f /s/ "\$P\/h1-swap\/addendum2.url"//' 'rerun-needs-new-addendum'
mutant write-no-proof-check '/^  \[ "\$1" = 1 \]/d' 'step3-no-proof-rc'

[ "$fails" -eq 0 ] && echo "test-h1-swap-guard: pass" && exit 0
echo "test-h1-swap-guard: $fails failure(s)"
exit 1
