#!/usr/bin/env bash
# Usage: test-bulk-mutants.sh
# Hermetic test of bulk-mutants.sh with a fake source tree and a fake vector generator: the schema text, the
# refusal of a wrong occurrence count, the identical files of one seed, the first differing row of a seeded
# mutant and the detection fractions of `table`.
# Writes: a temp dir that it removes.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BM=$HERE/../bulk-mutants.sh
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

# schemas
mkdir -p "$T/tree/rcsr-engine/src"
printf 'fn f(x: i32) -> bool {\n    x < 3 && x > 0\n}\n' > "$T/tree/rcsr-engine/src/a.rs"
cat > "$T/good.list" <<'LIST'
# comment
m1 @@ ma @@ rcsr-engine/src/a.rs @@ 1/1 @@ x < 3 @@ x <= 3
m2 @@ ma @@ rcsr-engine/src/a.rs @@ 1/1 @@ x < 3 @@ x < 4
m3 @@ ma,mb @@ rcsr-engine/src/a.rs @@ 1/1 @@ x > 0 @@ x >= 0
LIST
RCSR_MUTANT_LIST=$T/good.list bash "$BM" apply "$T/tree" > "$T/ids" 2> "$T/err"; rc=$?
check apply-rc "$rc" "0"
check apply-ids "$(tr '\t' ' ' < "$T/ids" | tr '\n' ';')" "1 m1 ma;2 m2 ma;3 m3 ma,mb;"
check apply-text "$(sed -n 2p "$T/tree/rcsr-engine/src/a.rs")" "    (if crate::mutant::on(1) { x <= 3 } else if crate::mutant::on(2) { x < 4 } else { x < 3 }) && (if crate::mutant::on(3) { x >= 0 } else { x > 0 })"
printf 'm1 @@ ma @@ rcsr-engine/src/a.rs @@ 1/2 @@ x < 3 @@ x <= 3\n' > "$T/bad.list"
RCSR_MUTANT_LIST=$T/bad.list bash "$BM" apply "$T/tree" > /dev/null 2> "$T/err"; rc=$?
check apply-bad-rc "$rc" "1"
check apply-bad-msg "$(grep -c 'expected 2 occurrences' "$T/err")" "1"

# scan and table with a fake generator: row i of a file is seed * i mod 9973; mutant 1 changes row 40 of
# `ma`, mutant 2 changes row 5 of `mb`
D=$T/d
FAKE=$D/tree/rcsr-engine/target/release/rcsr-formal-vectors
mkdir -p "$D/tree/rcsr-engine/target/release"
cat > "$FAKE" <<'FAKE_BIN'
#!/usr/bin/env bash
dir=$2 count=$4 seed=$6 models=${RCSR_MODELS:-ma,mb}
for m in ${models//,/ }; do
  {
    echo "rcsr-vec 1 $m sig=w->w"
    for ((i = 0; i < count; i++)); do
      v=$((seed * i % 9973))
      [ "${RCSR_MUT:-0}" = 1 ] && [ "$m" = ma ] && [ "$i" = 40 ] && v=-1
      [ "${RCSR_MUT:-0}" = 2 ] && [ "$m" = mb ] && [ "$i" = 5 ] && v=-1
      echo "$v"
    done
    echo "end $count"
  } > "$dir/$m.vec"
done
FAKE_BIN
chmod +x "$FAKE"
printf '1\tm1\tma\n2\tm2\tmb\n' > "$D/ids.tsv"
mkdir "$T/g1" "$T/g2" "$T/g3"
RCSR_MODELS=ma,mb "$FAKE" --bulk "$T/g1" --count 60 --seed 7
RCSR_MODELS=ma,mb "$FAKE" --bulk "$T/g2" --count 60 --seed 7
RCSR_MODELS=ma,mb "$FAKE" --bulk "$T/g3" --count 60 --seed 8
check same-seed "$(cmp "$T/g1/ma.vec" "$T/g2/ma.vec" && echo same)" "same"
check other-seed "$(cmp -s "$T/g1/ma.vec" "$T/g3/ma.vec" && echo same || echo differ)" "differ"
RCSR_CPUS=0 bash "$BM" scan "$D" 100 1 3 5 > "$T/results" 2> "$T/err"; rc=$?
check scan-rc "$rc" "0"
check scan-rows "$(sort "$T/results" | tr '\n' ';')" "m1 3 ma 40;m1 5 ma 40;m2 3 mb 5;m2 5 mb 5;"
check scan-cleanup "$(find "$D" -maxdepth 1 -name 'run.*' | wc -l)" "0"
bash "$BM" table "$T/results" 5 41 100 > "$T/table"
check table "$(tr '\t' ' ' < "$T/table" | tr '\n' ';')" "mutant 5 41 100;m1 0.00 1.00 1.00;m2 0.00 1.00 1.00;"
bash "$BM" table "$T/results" 5 6 > "$T/table"
check table-edge "$(tr '\t' ' ' < "$T/table" | tr '\n' ';')" "mutant 5 6;m1 0.00 0.00;m2 0.00 1.00;"
printf 'm3 7 mx -\nm3 7 my 9\nm3 8 mx 2\nm3 8 my -\n' > "$T/results3"
bash "$BM" table "$T/results3" 3 10 > "$T/table"
check table-minimum "$(tr '\t' ' ' < "$T/table" | tr '\n' ';')" "mutant 3 10;m3 0.50 1.00;"
if [ "$fails" -ne 0 ]; then echo "test-bulk-mutants: $fails failures"; exit 1; fi
echo "test-bulk-mutants: ok"
