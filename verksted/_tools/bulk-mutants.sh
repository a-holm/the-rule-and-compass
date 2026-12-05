#!/usr/bin/env bash
# Usage: bulk-mutants.sh <command> ...
# Writes: the directory argument of the command (`<dir>`, the `<tree>` of apply, the `<work>` of time) and a temp file of summary that it removes.
#   list                              print the number of Rust and Lean mutants and the count per model
#   apply <tree>                      turn the Rust mutants of the list into schemas inside <tree>
#   prepare <dir>                     copy the engine crate, formal and docs of HEAD to <dir>/tree and turn every Rust mutant of
#                                     bulk-mutants.list into a schema; build it with the printed command
#   scan <dir> <count> <jobs> <seed>...   write the reference files (kept when `done.<count>` exists) and one run per mutant and seed,
#                                     print `id seed model first_row` (first_row is `-` when identical)
#   table <results> <size>...         per mutant the fraction of seeds that catch it at each size
#   summary <results> <eq> <size>...  per size the non-equivalent mutants caught in every seed, the mean detection and the seeds that
#                                     catch every one; per model the smallest listed size that catches all of its mutants
#   validate <dir> <count> <jobs> <seed>...   replay the mutated files with the unmutated Lean checker (needs lean-build); prints
#                                     `id seed mismatches`
#   lean-build <dir>                  one checker binary per Lean mutant and one for the base (needs a built formal/core)
#   lean-scan <dir> <rows> <seed>...  `id seed model first_row` of every Lean mutant on the reference files and the golden files;
#                                     <rows> above 0 cuts each reference file to its first <rows> rows
#   time <bin> <checker> <work> <reps> <seed> <count>...   wall and CPU time of the bulk write and the replay
#   time-table <timing>               medians of the `write` and `replay` lines of `time`
# A schema build holds every Rust mutant behind `crate::mutant::on(K)`, selected by RCSR_MUT=K. The rows of a seed at
# one count are the first rows of its file at every larger count (for `settle_slot` only on one side of 50,000; docs, Choice of
# the bulk vector count), so the first differing row of a run at the largest count says which smaller counts catch the
# mutant, except when the mutant makes the generator fail: the run prints `id seed - FAILED`, and `table` and `summary`
# count it as caught at row 0 only for a seed with no other line for that id.
# A Rust mutant counts as caught when its file differs from the reference file.
# RCSR_ONLY=<regex> limits `scan` and `validate` to the matching mutant ids. `scan` and `validate` need a built <dir>/tree (see `prepare`).
# Exit: 0 done; 1 a missing argument, a Rust mutant that does not apply (apply, prepare), a failed run of scan or a failed base
# Lean build; 2 no command or an unknown command, no checkout (prepare, lean-build, lean-scan), no built schema binary in <dir>/tree (scan) or no
# built formal/core (lean-build). validate prints FAILED for a failed run, time for a failed replay, and lean-build names a Lean mutant that
# does not apply or does not build; these three go on.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LIST=${RCSR_MUTANT_LIST:-$HERE/bulk-mutants.list}
CPUS=${RCSR_CPUS:-2,3,6,7}
LEAN_IMPORTS='import RcsrCore.Prim
import RcsrCore.F64
import RcsrCore.ErrorOrder
import RcsrCore.TradingGpu.Band
import RcsrCore.FlatBound.Rows
import RcsrCore.FlatBound.Settle
import RcsrCore.FlatBound.Classify
import RcsrCore.FlatBound.Interval.Rules
import RcsrCore.Intervals
import RcsrCore.Lockbox
import RcsrCore.Cpcv'

source "$HERE/lib.sh"
crate_name() { basename "$(crate_dir "$1")"; }

die() { echo "bulk-mutants: $*" >&2; exit "${2:-1}"; }

rows() { grep -v '^#' "$LIST" | grep -v '^$'; }

cmd_list() {
  rows | awk -F' @@ ' '{ n[$3 ~ /\.lean$/ ? "lean" : "rust"]++; split($2, m, ","); for (i in m) c[m[i]]++ }
    END { for (k in n) print k, n[k]; for (k in c) print "model", k, c[k] }' | sort
}

# Apply the Rust mutants of $LIST to the tree $1 as schemas; print `ordinal id models` per mutant.
apply_rust() {
  RCSR_LIST=$LIST perl -e '
    use strict; use warnings;
    my $tree = shift; my (%byfile, @ids); my $k = 0;
    open my $l, "<", $ENV{RCSR_LIST} or die "list: $!";
    while (<$l>) {
      chomp; next if /^#/ || /^$/;
      my ($id, $models, $file, $occ, $old, $new) = split / \@\@ /, $_, 6;
      next unless defined $new && $file =~ /\.rs$/;
      $file =~ s{^<crate>/}{$ENV{CRATE}/};
      my ($kk, $n) = split m{/}, $occ;
      $k++;
      push @ids, "$k\t$id\t$models";
      push @{ $byfile{$file} }, { k => $k, id => $id, kk => $kk, n => $n, old => $old, new => $new };
    }
    my $bad = 0;
    for my $file (sort keys %byfile) {
      open my $f, "<", "$tree/$file" or die "$file: $!";
      local $/; my $t = <$f>; close $f;
      my %span;
      for my $m (@{ $byfile{$file} }) {
        my @pos; my $p = 0;
        while ((my $i = index($t, $m->{old}, $p)) >= 0) { push @pos, $i; $p = $i + length $m->{old}; }
        if (@pos != $m->{n}) { print STDERR "$m->{id}: expected $m->{n} occurrences in $file, found ", scalar(@pos), "\n"; $bad++; next; }
        my $at = $pos[$m->{kk} - 1];
        push @{ $span{"$at:" . length $m->{old}} }, $m;
      }
      my @keys = sort { (split /:/, $a)[0] <=> (split /:/, $b)[0] } keys %span;
      my $end = -1;
      for my $key (@keys) {
        my ($s, $len) = split /:/, $key;
        if ($s < $end) { print STDERR "$file: overlapping spans at $s\n"; $bad++; }
        $end = $s + $len;
      }
      for my $key (reverse @keys) {
        my ($s, $len) = split /:/, $key;
        my @ms = @{ $span{$key} };
        my $old = substr($t, $s, $len);
        my $r = "(";
        for my $m (@ms) { $r .= "if crate::mutant::on($m->{k}) { $m->{new} } else "; }
        $r .= "{ $old })";
        substr($t, $s, $len) = $r;
      }
      open my $o, ">", "$tree/$file" or die "$file: $!";
      print $o $t; close $o;
    }
    print "$_\n" for @ids;
    exit($bad ? 1 : 0);
  ' "$1"
}

cmd_prepare() {
  local dir=${1:?usage: prepare <dir>}
  local root; root=$(git -C "$HERE" rev-parse --show-toplevel) || die "not in a checkout" 2
  CRATE=$(crate_name "$root"); export CRATE
  rm -rf "$dir/tree"; mkdir -p "$dir/tree"
  git -C "$root" archive HEAD "$(crate_name "$root")" formal docs | tar -x -C "$dir/tree" || die "archive failed"
  apply_rust "$dir/tree" > "$dir/ids.tsv" || die "a Rust mutant does not apply"
  cat > "$dir/tree/$CRATE/src/mutant.rs" <<'EOF'
use std::sync::OnceLock;

static SELECTED: OnceLock<u32> = OnceLock::new();

pub fn on(k: u32) -> bool {
    *SELECTED.get_or_init(|| std::env::var("RCSR_MUT").ok().and_then(|s| s.parse().ok()).unwrap_or(0)) == k
}
EOF
  echo 'pub mod mutant;' >> "$dir/tree/$CRATE/src/lib.rs"
  perl -0777 -i -pe 's/for model in MODELS \{\n/for model in MODELS {\n        if let Ok(only) = std::env::var("RCSR_MODELS") {\n            if !only.split(\x27,\x27).any(|m| m == *model) {\n                continue;\n            }\n        }\n/' "$dir/tree/$CRATE/src/bin/rcsr_formal_vectors.rs"
  grep -q RCSR_MODELS "$dir/tree/$CRATE/src/bin/rcsr_formal_vectors.rs" || die "bin patch failed"
  echo "prepared $(wc -l < "$dir/ids.tsv") Rust mutants in $dir/tree"
  echo "build: cd $dir/tree/$CRATE && cargo build --release --bin rcsr-formal-vectors"
}

# One run: scan_one <dir> <count> <ordinal> <id> <models> <seed>
scan_one() {
  local dir=$1 count=$2 k=$3 id=$4 models=$5 seed=$6
  local bin=$dir/tree/$CRATE/target/release/rcsr-formal-vectors
  local tmp; tmp=$(mktemp -d "$dir/run.XXXXXX") || exit 1
  RCSR_MUT=$k RCSR_MODELS=$models taskset -c "$CPUS" nice -n 19 "$bin" --bulk "$tmp" --count "$count" --seed "$seed" > /dev/null || { echo "$id $seed - FAILED"; rm -rf "$tmp"; exit 1; }
  local m out line
  for m in ${models//,/ }; do
    out=$(cmp "$dir/ref/$seed/$m.vec" "$tmp/$m.vec" 2>&1)
    if [ -z "$out" ]; then echo "$id $seed $m -"; else
      line=${out##*line }
      echo "$id $seed $m $((line - 2))"
    fi
  done
  rm -rf "$tmp"
}

# Comma list of the models of the mutants that RCSR_ONLY selects, for the reference files; without RCSR_ONLY the value of RCSR_MODELS (empty: every model).
ref_models() {
  if [ -z "${RCSR_ONLY:-}" ]; then echo "${RCSR_MODELS:-}"; return; fi
  awk -F'\t' -v re="$RCSR_ONLY" '$2 ~ re { n = split($3, a, ","); for (i = 1; i <= n; i++) seen[a[i]] = 1 } END { for (m in seen) { printf "%s%s", sep, m; sep = "," } print "" }' "$1/ids.tsv"
}

cmd_scan() {
  local dir=${1:?usage: scan <dir> <count> <jobs> <seed>...} count=${2:?} jobs=${3:?}
  shift 3
  local seeds=("$@") bin=$dir/tree/$CRATE/target/release/rcsr-formal-vectors
  [ -x "$bin" ] || die "no built schema binary at $bin; run prepare and build" 2
  mkdir -p "$dir/ref"
  local s
  for s in "${seeds[@]}"; do
    mkdir -p "$dir/ref/$s"
    [ -e "$dir/ref/$s/done.$count" ] && continue
    env $(rm=$(ref_models "$dir"); [ -z "$rm" ] || echo "RCSR_MODELS=$rm") RCSR_MUT=0 taskset -c "$CPUS" nice -n 19 "$bin" --bulk "$dir/ref/$s" --count "$count" --seed "$s" > /dev/null || die "reference run failed (seed $s)"
    : > "$dir/ref/$s/done.$count"
  done
  export -f scan_one; export CPUS
  local k id models
  while IFS=$'\t' read -r k id models; do
    [[ -n ${RCSR_ONLY:-} && ! $id =~ $RCSR_ONLY ]] && continue
    for s in "${seeds[@]}"; do printf '%s\0%s\0%s\0%s\0%s\0%s\0' "$dir" "$count" "$k" "$id" "$models" "$s"; done
  done < "$dir/ids.tsv" | xargs -0 -n 6 -P "$jobs" bash -c 'scan_one "$@"' _ || exit 1
}

cmd_table() {
  local res=${1:?usage: table <results> <size>...}
  shift
  awk -v sizes="$*" -v golden="${RCSR_GOLDEN_SEED:-1592590337}" '
    BEGIN { ns = split(sizes, S, " ") }
    $3 == "FAILED" || $4 == "NOBUILD" { next }
    $2 == "golden" || $2 == golden { next }
    $4 == "FAILED" { seen[$1] = 1; seeds[$2] = 1; failed[$1 SUBSEP $2] = 1; next }
    {
      key = $1 SUBSEP $2
      seen[$1] = 1; seeds[$2] = 1
      if ($4 != "-" && (!(key in first) || first[key] == "-" || $4 + 0 < first[key] + 0)) first[key] = $4
      if (!(key in first)) first[key] = "-"
    }
    END {
      for (k in failed) if (!(k in first)) first[k] = 0
      nseeds = 0; for (s in seeds) nseeds++
      printf "mutant"; for (i = 1; i <= ns; i++) printf "\t%s", S[i]; printf "\n"
      for (id in seen) {
        printf "%s", id
        for (i = 1; i <= ns; i++) {
          c = 0
          for (s in seeds) { k = id SUBSEP s; if ((k in first) && first[k] != "-" && first[k] + 0 < S[i] + 0) c++ }
          printf "\t%.2f", c / nseeds
        }
        printf "\n"
      }
    }' "$res" | { read -r head; echo "$head"; sort; }
}

field() { awk -F' @@ ' -v n="$2" '{ print $n }' <<< "$1"; }

# replace_text <file> <k/n> <old> <new>: replace the k-th of n occurrences of old by new in file as literal text; exit 1 when the count is not n.
replace_text() {
  RCSR_FILE=$1 RCSR_OCC=$2 RCSR_OLD=$3 RCSR_NEW=$4 perl -e '
    local $/; open my $f, "<", $ENV{RCSR_FILE} or die "$ENV{RCSR_FILE}: $!"; my $t = <$f>; close $f;
    my ($k, $n) = split m{/}, $ENV{RCSR_OCC}; my $o = $ENV{RCSR_OLD}; my @pos; my $p = 0;
    while ((my $i = index($t, $o, $p)) >= 0) { push @pos, $i; $p = $i + length $o; }
    if (@pos != $n) { print STDERR "expected $n occurrences, found ", scalar(@pos), "\n"; exit 1; }
    substr($t, $pos[$k - 1], length $o) = $ENV{RCSR_NEW};
    open my $w, ">", $ENV{RCSR_FILE} or die; print $w $t; close $w;'
}

# Build one checker binary per Lean mutant, and one for the base, in a scratch copy of formal/core at <dir>/lean/core.
cmd_lean_build() {
  local dir=${1:?usage: lean-build <dir>}
  local root; root=$(git -C "$HERE" rev-parse --show-toplevel) || die "not in a checkout" 2
  [ -d "$root/formal/core/.lake" ] || die "build formal/core first (lake build)" 2
  local core=$dir/lean/core
  rm -rf "$dir/lean"; mkdir -p "$dir/lean/bin"
  cp -a "$root/formal/core" "$core"
  perl -0777 -i -pe 'BEGIN { $r = $ENV{RCSR_IMPORTS} } s/^import RcsrCore\n/$r\n/m' "$core/Check.lean"
  local lake="env PATH=$HOME/.elan/bin:$PATH taskset -c $CPUS nice -n 10 lake"
  (cd "$core" && $lake build rcsr_model_check > "$dir/lean/base.log" 2>&1) || die "base Lean build failed, see $dir/lean/base.log"
  cp "$core/.lake/build/bin/rcsr_model_check" "$dir/lean/bin/base"
  local line id file rel
  while IFS= read -r line; do
    file=$(field "$line" 3)
    case $file in *.lean) ;; *) continue ;; esac
    id=$(field "$line" 1)
    rel=${file#formal/core/}
    cp "$core/$rel" "$dir/lean/orig.lean"
    if ! replace_text "$core/$rel" "$(field "$line" 4)" "$(field "$line" 5)" "$(field "$line" 6)"; then
      echo "$id: does not apply" >&2; cp "$dir/lean/orig.lean" "$core/$rel"; continue
    fi
    if (cd "$core" && $lake build rcsr_model_check > "$dir/lean/$id.log" 2>&1); then
      cp "$core/.lake/build/bin/rcsr_model_check" "$dir/lean/bin/$id"
      echo "$id built"
    else
      echo "$id: Lean build failed, see $dir/lean/$id.log"
    fi
    cp "$dir/lean/orig.lean" "$core/$rel"
  done < <(rows)
}

# `id seed model first_row` of every Lean mutant on the reference files of each seed and on the golden files.
cmd_lean_scan() {
  local dir=${1:?usage: lean-scan <dir> <rows> <seed>...} rows=${2:?}
  shift 2
  local root; root=$(git -C "$HERE" rev-parse --show-toplevel) || die "not in a checkout" 2
  local line id models file bin s m f out
  while IFS= read -r line; do
    file=$(field "$line" 3)
    case $file in *.lean) ;; *) continue ;; esac
    id=$(field "$line" 1); models=$(field "$line" 2)
    bin=$dir/lean/bin/$id
    if [ ! -x "$bin" ]; then echo "$id - - NOBUILD"; continue; fi
    for s in golden "$@"; do
      for m in ${models//,/ }; do
        if [ "$s" = golden ]; then f=$root/formal/vectors/golden/$m.vec; else f=$dir/ref/$s/$m.vec; fi
        if [ "$s" != golden ] && [ "$rows" -gt 0 ]; then
          { head -n $((rows + 1)) "$f"; echo "end $rows"; } > "$dir/lean/cut.vec"; f=$dir/lean/cut.vec
        fi
        out=$(taskset -c "$CPUS" nice -n 19 "$bin" "$f" 2>&1 > /dev/null | grep -m1 -o '\.vec:[0-9]*:')
        if [ -z "$out" ]; then echo "$id $s $m -"; else out=${out#.vec:}; echo "$id $s $m $((${out%:} - 2))"; fi
      done
    done
  done < <(rows)
}

# Per count and rep: `write <count> <rep> <model> <wall_s> <cpu_s>` per model of the bulk write and a `TOTAL` line, and
# `replay <count> <rep> <model> <wall_s> <cpu_s>` per model file (one checker call each). Per count also
# `load <count> - - <load average>` and, in rep 1, `size <count> - <model> <bytes>`.
cmd_time() {
  local bin=${1:?usage: time <vectors-bin> <checker> <workdir> <reps> <seed> <count>...} chk=${2:?} work=${3:?} reps=${4:?} seed=${5:?}
  shift 5
  local count rep m t0 t1 c0 c1 pid fifo tick stat tm
  tick=$(getconf CLK_TCK)
  mkdir -p "$work"
  for count in "$@"; do
    echo "load $count - - $(cut -d' ' -f1-3 /proc/loadavg)"
    for rep in $(seq 1 "$reps"); do
      rm -rf "$work/vec"; mkdir "$work/vec"
      fifo=$work/fifo; rm -f "$fifo"; mkfifo "$fifo"
      tm=$work/time.txt
      local tw0 tw1 wcpu
      tw0=$(date +%s.%N); wcpu=0
      taskset -c "$CPUS" nice -n 19 "$bin" --bulk "$work/vec" --count "$count" --seed "$seed" > "$fifo" &
      pid=$!
      t0=$tw0; c0=0
      while read -r m _; do
        m=${m%:}
        t1=$(date +%s.%N)
        stat=$(cut -d" " -f14,15 "/proc/$pid/stat" 2> /dev/null)
        if [ -n "$stat" ]; then c1=$(awk -v s="$stat" -v tick="$tick" 'BEGIN { split(s, a, " "); print (a[1] + a[2]) / tick }'); else c1=$c0; fi
        echo "write $count $rep $m $(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", b - a }') $(awk -v a="$c0" -v b="$c1" 'BEGIN { printf "%.2f", b - a }')"
        wcpu=$(awk -v a="$wcpu" -v b="$c1" -v c="$c0" 'BEGIN { print a + b - c }')
        t0=$t1; c0=$c1
      done < "$fifo"
      wait "$pid"
      rm -f "$fifo"
      tw1=$(date +%s.%N)
      echo "write $count $rep TOTAL $(awk -v a="$tw0" -v b="$tw1" 'BEGIN { printf "%.3f", b - a }') $(awk -v r="$wcpu" 'BEGIN { printf "%.2f", r }')"
      for f in "$work"/vec/*.vec; do
        m=$(basename "$f" .vec)
        if [ "$rep" = 1 ]; then echo "size $count - $m $(stat -c %s "$f")"; fi
        /usr/bin/time -f '%e %U %S' -o "$tm" taskset -c "$CPUS" nice -n 19 "$chk" "$f" > /dev/null || echo "replay $count $rep $m FAILED" >&2
        awk '{ printf "replay %s %s %s %s %.2f\n", c, r, m, $1, $2 + $3 }' c="$count" r="$rep" m="$m" "$tm"
      done
    done
    rm -rf "$work/vec"
  done
}

# Per `<kind> <count> <model>` of the `write` and `replay` lines of cmd_time: the number of runs, the median wall seconds and the median CPU seconds.
cmd_time_table() {
  local f=${1:?usage: time-table <timing.txt>}
  awk '
    $1 == "write" || $1 == "replay" { k = $1 " " $2 " " $4; n[k]++; w[k, n[k]] = $5; c[k, n[k]] = $6 }
    function med(a, k, m,   i, j, t, arr) {
      for (i = 1; i <= m; i++) arr[i] = a[k, i]
      for (i = 1; i <= m; i++) for (j = i + 1; j <= m; j++) if (arr[j] + 0 < arr[i] + 0) { t = arr[i]; arr[i] = arr[j]; arr[j] = t }
      return (m % 2) ? arr[(m + 1) / 2] : (arr[m / 2] + arr[m / 2 + 1]) / 2
    }
    END { for (k in n) printf "%s\t%d\t%.2f\t%.2f\n", k, n[k], med(w, k, n[k]), med(c, k, n[k]) }' "$f" | sort -k1,1 -k2,2n -k3,3
}

# One run: validate_one <dir> <count> <ordinal> <id> <models> <seed>: write the mutant files and replay them with the
# unmutated checker; prints `id seed mismatches` (the sum over the models).
validate_one() {
  local dir=$1 count=$2 k=$3 id=$4 models=$5 seed=$6
  local tmp; tmp=$(mktemp -d "$dir/val.XXXXXX") || exit 1
  local bin=$dir/tree/$CRATE/target/release/rcsr-formal-vectors chk=$dir/lean/bin/base m files=()
  if ! RCSR_MUT=$k RCSR_MODELS=$models taskset -c "$CPUS" nice -n 19 "$bin" --bulk "$tmp" --count "$count" --seed "$seed" > /dev/null 2>&1; then echo "$id $seed FAILED"; rm -rf "$tmp"; exit 0; fi
  for m in ${models//,/ }; do files+=("$tmp/$m.vec"); done
  taskset -c "$CPUS" nice -n 19 "$chk" "${files[@]}" 2> /dev/null | awk -v id="$id" -v seed="$seed" '{ n += $(NF - 1) } END { print id, seed, n + 0 }'
  rm -rf "$tmp"
}

cmd_validate() {
  local dir=${1:?usage: validate <dir> <count> <jobs> <seed>...} count=${2:?} jobs=${3:?}
  shift 3
  export -f validate_one; export CPUS
  local k id models s
  while IFS=$'\t' read -r k id models; do
    [[ -n ${RCSR_ONLY:-} && ! $id =~ $RCSR_ONLY ]] && continue
    for s in "$@"; do printf '%s\0%s\0%s\0%s\0%s\0%s\0' "$dir" "$count" "$k" "$id" "$models" "$s"; done
  done < "$dir/ids.tsv" | xargs -0 -n 6 -P "$jobs" bash -c 'validate_one "$@"' _
}

# Per size: the non-equivalent mutants caught in every seed, the mean detection and the number of seeds in which every
# non-equivalent mutant is caught. Per model (the first model of each mutant): the smallest listed size at which every
# non-equivalent mutant is caught in every seed. `<results>` holds the `id seed model first_row` lines of `scan` and
# `lean-scan` (lines of seed `golden` and of the golden seed are left out); `<eq>` holds `id reason` lines of the
# equivalent mutants. A generator failure (`id seed - FAILED`) counts as caught at row 0 only when the results hold no
# other line for that id and seed; a missing id and seed pair counts as not caught.
cmd_summary() {
  local res=${1:?usage: summary <results> <eq> <size>...} eq=${2:?}
  shift 2
  local prim; prim=$(mktemp)
  rows | awk -F' @@ ' '{ split($2, m, ","); print $1, m[1] }' > "$prim"
  awk -v sizes="$*" -v golden="${RCSR_GOLDEN_SEED:-1592590337}" -v eqf="$eq" -v primf="$prim" '
    BEGIN {
      ns = split(sizes, S, " ")
      while ((getline l < eqf) > 0) { split(l, a, " "); if (a[1] != "" && a[1] !~ /^#/) eq[a[1]] = 1 }
      while ((getline l < primf) > 0) { split(l, a, " "); prim[a[1]] = a[2] }
    }
    $4 == "NOBUILD" { next }
    $2 == "golden" || $2 == golden { next }
    $4 == "FAILED" { seen[$1] = 1; seeds[$2] = 1; failed[$1 SUBSEP $2] = 1; next }
    {
      key = $1 SUBSEP $2; seen[$1] = 1; seeds[$2] = 1
      if ($4 != "-" && (!(key in first) || first[key] == "-" || $4 + 0 < first[key] + 0)) first[key] = $4
      if (!(key in first)) first[key] = "-"
    }
    END {
      for (k in failed) if (!(k in first)) first[k] = 0
      for (s in seeds) nseeds++
      printf "size\tcaught_in_all_seeds\tof\tmean_detection\tseeds_with_full_catch\n"
      for (i = 1; i <= ns; i++) {
        n = S[i]; all = 0; tot = 0; sum = 0; delete bad
        for (id in seen) {
          if (id in eq) continue
          tot++; c = 0
          for (s in seeds) { k = id SUBSEP s; if ((k in first) && first[k] != "-" && first[k] + 0 < n + 0) c++; else bad[s] = 1 }
          sum += c / nseeds; if (c == nseeds) all++
        }
        full = 0; for (s in seeds) if (!(s in bad)) full++
        printf "%s\t%d\t%d\t%.4f\t%d/%d\n", n, all, tot, sum / tot, full, nseeds
      }
      printf "model\tmin_size_all_caught\n"
      for (id in seen) {
        if (id in eq) continue
        m = prim[id]; worst = 0
        for (s in seeds) { k = id SUBSEP s; if (!(k in first) || first[k] == "-") { worst = -1; break } if (first[k] + 1 > worst) worst = first[k] + 1 }
        if (worst < 0) need[m] = -1; else if (need[m] != -1 && worst > need[m]) need[m] = worst
        seen_model[m] = 1
      }
      for (m in seen_model) {
        r = "above the largest scan"; v = need[m]
        if (v >= 0) { r = "none listed"; for (i = ns; i >= 1; i--) if (S[i] + 0 >= v) r = S[i] }
        printf "%s\t%s\t(first row index + 1 needed: %s)\n", m, r, v < 0 ? "never" : v
      }
    }' "$res"
  rm -f "$prim"
}

case ${1:-} in
  apply) [ -d "${2:-}" ] && { CRATE=$(crate_name "$2"); export CRATE; } ;;
  prepare|list|-h|--help|"") ;;
  *) [ -d "${2:-}/tree" ] && { CRATE=$(crate_name "$2/tree"); export CRATE; } ;;
esac
case ${1:-} in
  validate) shift; cmd_validate "$@" ;;
  summary) shift; cmd_summary "$@" ;;
  time) shift; cmd_time "$@" ;;
  time-table) shift; cmd_time_table "$@" ;;
  lean-build) shift; RCSR_IMPORTS=$LEAN_IMPORTS cmd_lean_build "$@" ;;
  lean-scan) shift; cmd_lean_scan "$@" ;;
  list) cmd_list ;;
  apply) shift; apply_rust "${1:?usage: apply <tree>}" ;;
  prepare) shift; cmd_prepare "$@" ;;
  scan) shift; cmd_scan "$@" ;;
  table) shift; cmd_table "$@" ;;
  -h|--help) sed -n '2,/^set -u/p' "${BASH_SOURCE[0]}" | grep '^#' | sed 's/^# \{0,1\}//' ;;
  *) sed -n '2,/^set -u/p' "${BASH_SOURCE[0]}" | grep '^#' | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
esac
