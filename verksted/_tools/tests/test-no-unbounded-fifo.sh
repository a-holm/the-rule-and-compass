#!/usr/bin/env bash
# Usage: test-no-unbounded-fifo.sh
# Lint over tests/test-*.sh (this file excepted) and tests/lib/fakes.sh, line by line, comments and redirects to /dev/null ignored.
# A line fails on any of:
#   R1  a `read` command that takes input from a redirect (`< path`, `<&fd`) and has no -t option;
#   R2  a redirect from or to a path that the same file passes to `mkfifo` or `fifo_make`, with any fd number (`< p`, `> p`, `>> p`, `2> p`);
#       `<>` is the helper form and passes;
#   R3  a read redirect from a path named *fifo*, *ready*, *go* or $FAKE_GO, or an echo/printf write to *fifo/*, */ready, */go or $FAKE_READY.
# It does not parse shell: a FIFO opened by a command other than read, or reached through a variable that no mkfifo or fifo_make line names, is not seen.
# A self-check at the end runs the same scan on fixture lines and fails when a plain read, a read on a line with `2>`, a read from an fd,
# a write or `2>` to a declared FIFO, or a `done <` loop on a declared FIFO is not reported, or when a helper call is reported.
# Writes: a temp dir that it removes.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fails=0
self=$(basename "${BASH_SOURCE[0]}")

# scan <file>: prints "<line>: <rule>: <text>" for each violation.
scan() {
  awk '
    function clean(s) { gsub(/[0-9]*[<>]+ *\/dev\/null/, "", s); return s }
    function strip(w) { gsub(/^["\047]+|["\047;})]+$/, "", w); return w }
    function touches(s, t,    ops, sps, qs, i, j, k, p, pos, rel, at, pre, post) {
      split("> >> <", ops, " ")
      split(" |", sps, "|")
      split("|\042", qs, "|")
      for (i = 1; i <= 3; i++) for (j = 1; j <= 2; j++) for (k = 1; k <= 2; k++) {
        p = ops[i] sps[j] qs[k] t
        pos = 1
        while ((rel = index(substr(s, pos), p)) > 0) {
          at = pos + rel - 1
          pre = at > 1 ? substr(s, at - 1, 1) : " "
          post = substr(s, at + length(p), 1)
          if (pre !~ /[<>]/ && post !~ /[[:alnum:]_]/) return 1
          pos = at + 1
        }
      }
      return 0
    }
    NR == FNR {
      if ($0 ~ /^[ \t]*#/) next
      n = split($0, w, /[ \t]+/)
      for (i = 1; i <= n; i++) if (w[i] == "mkfifo" || w[i] == "fifo_make") {
        for (j = i + 1; j <= n; j++) {
          if (w[j] ~ /^(&&|\|\||;|\}|\))$/) break
          v = strip(w[j])
          if (v != "" && v !~ /^-/) tok[++nt] = v
          if (w[j] ~ /[;})]$/) break
        }
      }
      next
    }
    {
      if ($0 ~ /^[ \t]*#/) next
      s = clean($0)
      if (s ~ /(^|[^[:alnum:]_-])read[ ;]/ && s ~ /(^|[^<[:digit:]])<[ ]*[^ <(>]/ && s !~ /(^|[ ])-[a-z]*t[ ]/) print FNR ": R1 read from a redirect without a bound: " $0
      for (i = 1; i <= nt; i++) if (touches(s, tok[i])) { print FNR ": R2 redirect on the FIFO " tok[i] ": " $0; break }
      if (s ~ /(^|[^_[:alnum:]])read .*< *"?[^ ]*(fifo|ready|go|FAKE_GO)/ || s ~ /(echo|printf) .*> *"?[^ ]*(fifo\/|\/ready|\/go([^[:alnum:]_]|$)|FAKE_READY)/) print FNR ": R3 FIFO name: " $0
    }
  ' "$1" "$1"
}

for f in "$HERE"/test-*.sh "$HERE"/lib/fakes.sh; do
  [ "$(basename "$f")" != "$self" ] || continue
  hits=$(scan "$f")
  if [ -n "$hits" ]; then
    echo "FAIL unbounded-fifo $f:"
    echo "$hits"
    fails=$((fails + 1))
  fi
done

# expect <name> <want hits> <fixture text>: the scan reports exactly <want> lines.
expect() {
  printf '%s\n' "$3" > "$T/fixture.sh"
  local got
  got=$(scan "$T/fixture.sh" | cut -d: -f1 | sort -u | grep -c .)
  if [ "$got" -ne "$2" ]; then
    echo "FAIL fixture $1: $got hits, want $2"
    fails=$((fails + 1))
  fi
}
expect plain-read 1 'read -r _ < "$T/go"'
expect read-on-a-line-with-2-redirect 1 '( slot bash -c "read -r _ < \"$T/hold\"" > /dev/null 2> "$T/err" ) &'
expect read-from-fd 1 'read -r _ <&"$HOLD_FD"'
expect read-after-redirect-word 1 'read -r _ < "$T/x" 2> "$T/err"'
expect declared-write 1 $'mkfifo "$T/q"\necho up > "$T/q"'
expect declared-write-on-a-line-with-2-redirect 1 $'fifo_make "$T/q"\necho up > "$T/q" 2> "$T/err"'
expect declared-stderr-write 1 $'mkfifo "$T/q"\ncmd 2> "$T/q"'
expect declared-append 1 $'mkfifo "$T/q"\necho up >> "$T/q"'
expect declared-loop-input 1 $'mkfifo "$T/q"\nwhile IFS= read -r l; do\n  :\ndone < "$T/q"'
expect declared-in-a-brace-list 1 $'{ mkfifo "$T/hold"; p="x"; }\ncat < "$T/hold"'
expect helper-calls 0 $'fifo_make "$T/q"\nfifo_put "$T/q" go\nfifo_read "$T/q" name\nexec {fd}<> "$T/q"\nprintf "%s\\n" go 1<> "$T/q"'
expect here-string-and-process-substitution 0 $'while read -r a b; do :; done <<< "$x"\nwhile read -r a; do :; done < <(ls)\nread -r a < /dev/null\nread -r a <<< "$x"'
expect comment-only 0 '# read -r _ < "$T/go"'
expect plain-file-loop 0 $'while IFS= read -r l; do\n  :\ndone < "$d/events"'
expect one-line-read-from-a-file 1 'while IFS= read -r l; do :; done < "$d/events"'
expect longer-name 0 $'mkfifo "$T/q"\necho up > "$T/quiet"'

if [ "$fails" -ne 0 ]; then
  echo "test-no-unbounded-fifo: $fails failed"
  exit 1
fi
echo "test-no-unbounded-fifo: ok"
