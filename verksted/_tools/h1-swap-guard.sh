#!/usr/bin/env bash
# Sourced by pilot-env.sh and by tests/test-h1-swap-guard.sh; not run.
# The h1 swap files of the pilot (runbook 3.11, D70, D71): $P/h1-swap.ok and $P/h1-swap.refused.
# One reader decides: h1_ok. check_bin, ub and runbook step 4 call it and read no swap file themselves.
# h1_refuse writes refused and removes ok, h1_reset removes both, h1_write_ok writes ok and refuses while refused exists: both files never exist together.
# Needs: P, BIN (the pre-registered binary) and, for h1_reset, RUNS.
# Writes: files under $P/h1-swap.* and $P/h1-swap/addendum2.url only.
HZ="h24a h72 h168"
BIN_PRE=$BIN; BIN_H1=$P/bin/rcsr-h1
h1_ok() { [ -s "$P/h1-swap.ok" ] && [ ! -e "$P/h1-swap.refused" ]; }
h1_refuse() { echo "$1: swap refused" >&2; rm -f "$P/h1-swap.ok"; touch "$P/h1-swap.refused"; }
h1_reset() { local d
  for d in "$RUNS"/cal2-*; do [ -e "$d" ] && { echo "h1_reset: move $d aside first" >&2; return 1; }; done
  rm -f "$P/h1-swap.ok" "$P/h1-swap.refused" "$P/h1-swap/addendum2.url"; }
h1_write_ok() { # $1: proof, 1 when all nine hash lines are equal
  [ ! -e "$P/h1-swap.refused" ] || { echo "h1-swap.refused exists: no ok" >&2; return 1; }
  [ "$1" = 1 ] && [ -s "$P/h1-swap/addendum2.url" ] || { echo "proof or addendum 2 missing: no ok" >&2; return 1; }
  { sha256sum "$BIN_H1"; cat "$P/h1-swap/addendum2.url"; } > "$P/h1-swap.ok"; }
check_bin() { local want
  case $BIN in
    "$BIN_PRE") want=$BIN_PRE.sha256 ;;
    "$BIN_H1") case $HZ in h1|proof) ;; *) echo "h1 binary refused for HZ=$HZ" >&2; return 1 ;; esac
      [ "$HZ" = proof ] || h1_ok || { echo "h1 swap gate not passed" >&2; return 1; }; want=$BIN_H1.sha256 ;;
    *) echo "unknown binary $BIN" >&2; return 1 ;; esac
  [ "$(sha256sum "$BIN" | cut -d' ' -f1)" = "$(cut -d' ' -f1 "$want")" ] || { echo "binary changed" >&2; return 1; }; }
ub() { if [ "$1" = h1 ] && h1_ok && [ -x "$BIN_H1" ]; then BIN=$BIN_H1; HZ=h1; else BIN=$BIN_PRE; HZ=$1; fi; }
