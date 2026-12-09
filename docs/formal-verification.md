# Formal verification

## What this is

Lean 4 models of single Rust functions, with machine-checked theorems. A model is written by hand. The proofs are about the model, not about the Rust code. The Aeneas trial of #1513 translates 15 of the 16 integer split functions to Lean mechanically. Its adoption rule gives 10 of them "adopt" and 6 "keep"; no extracted model is in `formal/core`: see [formal-aeneas-trial.md](formal-aeneas-trial.md).

## Layout

```
formal/
  .gitignore          ignores .lake/
  README.md           build commands
  THEOREMS.txt        theorem inventory
  THEOREMS.math.txt   theorem inventory of the math package
  THEOREMS.float.txt  theorem inventory of the float package
  models.toml         source-span manifest of the models
  vectors/golden/     tracked golden vector files, written by rcsr-formal-vectors
  core/               Lake package rcsr_core, no Mathlib
    lean-toolchain    pinned Lean release
    lakefile.toml
    lake-manifest.json
    RcsrCore.lean     root module, imports every module
    RcsrCore/Prim.lean  shared bit-pattern primitives
    RcsrCore/ErrorOrder.lean  model of error_order.rs
    RcsrCore/FlatBound/Rows.lean  model of ulps_step and rc_ulps
    RcsrCore/FlatBound/Classify.lean  models of RowIv, Thresholds::new, classify, class_of_value; the P3 to P4 interface
    RcsrCore/FlatBound/Settle.lean  model of settle_slot: the two loops, the planes of each state, the composition with classify_sound
    RcsrCore/Trading/Book.lean  model of FitnessBook::totals, block_totals and band_pass: one loop skeleton, two row deciders
    RcsrCore/FloatOrder.lean  order key against the value order of doubles
    RcsrCore/FlatBound/Interval/Order.lean  NanSt, RowIv, comparisons, constants, step laws of ulps_step
    RcsrCore/FlatBound/Interval/Laws.lean  Ops and the structure ArithLaws of arithmetic hypotheses
    RcsrCore/FlatBound/Interval/Rules.lean  model of the row rules of flat_bound/rows.rs
    RcsrCore/FlatBound/Interval/Basic.lean  point, nanRow, full row, NaN-state joins
    RcsrCore/FlatBound/Interval/AddSub.lean  soundness of add and sub, the shared tail finishNan
    RcsrCore/FlatBound/Interval/Select.lean  soundness of min, max, greater and select
    RcsrCore/FlatBound/Interval/Unary.lean  soundness of neg, abs and square, the shared head unaryNan
    RcsrCore/FlatBound/Interval/Mul.lean  soundness of mul, the shared corner hull corners
    RcsrCore/FlatBound/Interval/Div.lean  soundness of div against the evaluator arm evalDiv, the division guard
    RcsrCore/FlatBound/Interval/Libm.lean  libm hypotheses, soundness of exp, tanh, logistic and gauss
    RcsrCore/FlatBound/Interval/Tree.lean  Tree, the evaluator eval, the recursion ivOfTree, soundness of a whole tree
    RcsrCore/FlatBound/Interval/Congr.lean  congruence of eval over zero signs and NaN payloads
    Audit.lean        trust audit program
    Check.lean        rcsr_model_check, replays vector files against the models
  math/               Lake package rcsr_math, depends on Mathlib and on core by path
    lean-toolchain    same release as core
    lakefile.toml
    lake-manifest.json  tracked, pins every package by commit
    RcsrMath.lean     root module, imports every module
    RcsrMath/Basic.lean  link check of the two dependencies
    Audit.lean        trust audit program, namespace Rcsr.Math
  float/              Lake package rcsr_float, depends on Mathlib, FloatLib and core by path (Float laws: route)
    lean-toolchain    same release as core
    lakefile.toml     FloatLib by its full 40-digit revision
    lake-manifest.json  tracked, pins every package by commit
    RcsrFloat.lean    root module, imports every module
    RcsrFloat/Basic.lean  bit patterns against FloatLib words: order key, NaN test, classes, zeros, sign flip
    RcsrFloat/Value.lean  the value of a rounded result as a monotone function of the exact result (ov, G)
    RcsrFloat/Adapted.lean  lemmas adapted from FloatLib's native bridges, with the FloatLib MIT notice
    RcsrFloat/Add.lean  laws A1 to A3, S1 and S2 for natAdd and natSub
    RcsrFloat/Mul.lean  laws M1 to M6 for natMul
    RcsrFloat/Div.lean  laws D1 to D5 for natDiv
    RcsrFloat/MinMax.lean  natMin and natMax, laws X1 and X2
    RcsrFloat/Laws.lean  nativeOps and the theorem nativeLaws : ArithLaws nativeOps
    Audit.lean        trust audit program, namespace Rcsr.FloatLaws, allow-list the three standard names
```

## Trust base

A theorem under the namespace `Rcsr` may depend only on:

- `propext`, `Classical.choice`, `Quot.sound`
- names of the form `<declaration>._native.bv_decide.ax_<n>_<m>`, one per use of `bv_decide`

`bv_decide` trusts an LRAT certificate checked by a verified checker that runs as compiled code. Assumptions of a proof are hypotheses or structure fields, never declared facts. The theorems of `formal/float` (namespace `Rcsr.FloatLaws`) may depend on the three standard names only: its audit has no SAT entry, and no theorem of `formal/core` is used there.

## Source rules

- Refused words in `formal/**/*.lean`, comments included: `sorry`, `axiom`, `native_decide`, `implemented_by`, `extern`, `unsafe`, `csimp`, `opaque`. Check with `grep -w`.
- `bv_decide` appears only in the macro `rcsr_bv` of `Prim.lean` (timeout 600 s) and in the `Audit.lean` files of `core` and `math`. Every proof calls `rcsr_bv`. No file of `formal/float` contains it.
- Models that feed the SAT tactic use `bif` or Boolean operators, not nested `if` on a `Bool` used as a `Prop`.
- One module per Rust module. `RcsrCore.lean`, `RcsrMath.lean` and `RcsrFloat.lean` import every module of their package; an unimported file is neither built nor audited.
- Each module starts with a doc comment that has a `Limits` paragraph.
- Names: `Rcsr.<Module>`, lower camel case functions.

## Theorem inventory

`formal/THEOREMS.txt` is the exact stdout of the audit: one line `<full name> <kernel|bv_decide>` per theorem, sorted. A deleted or weakened theorem changes the file. Regenerate with the audit command below and commit the result. `formal/THEOREMS.math.txt` and `formal/THEOREMS.float.txt` are the same for the math and float packages.

## Build and audit

```sh
cd formal/core
lake build --wfail
lake env lean --run Audit.lean > /tmp/audit.out
diff /tmp/audit.out ../THEOREMS.txt
```

The audit is a program, not an elaboration-time command, because Lake replays a cached build without running commands. It exits 1 and names every dependency outside the trust base.

## Source-span manifest

`formal/models.toml` lists for each model the source spans it was written from, with the SHA-256 of each span. `rcsr-engine/tests/formal_sync.rs` recomputes the hashes. It is in the fast lint set and needs no Lean toolchain. The hash ties text to a review. It does not show that the model equals the code. A change of a std function that a model mirrors (`partial_cmp`, `saturating_add`) changes no span; only the golden vectors guard that.

Accepted lines, after trimming: an empty line; a line that starts with `#`; `version = 1` as the first entry; the headers `[[model]]` and `[[model.span]]`; `key = "value"`. A value has no escapes: a `"` or a backslash inside a value is an error. Anything else is an error.

Model keys: `id` (unique), `project` (`P0` to `P9`), `lean` (path of the Lean module from the repository root; the file must exist), `vectors` (optional; the name of the vector file without `.vec`). Span keys: `role`, `file` (path from the repository root), `anchor`, `close` (optional), `sha256` (64 hex digits).

| Role | Meaning |
|---|---|
| `modelled` | the Lean definition is a model of this text |
| `mirror` | a second implementation that must equal the modelled one (a CUDA copy) |
| `assumption` | text a proof relies on without modelling it (a constant, a compiler flag line) |

Every crate-local function that a modelled function calls is itself a span of the same model.

Span rule:

1. The start is the one line of `file` that equals `anchor` after leading and trailing white space is removed. Zero or several matches are an error.
2. With `close`, the end is the first later line that equals the start line's indentation followed by `close` (trailing white space ignored). Without `close` the span is the start line alone.
3. The hashed text is the lines from start to end, each with trailing white space removed and the start line's indentation removed, joined by `\n`, with a final `\n`.
4. The hash is the SHA-256 of that text, lowercase hex.

Moving a function or changing its indentation changes no hash. A doc comment above the function is outside the span. A comment inside the function is part of it. Renaming the function is "anchor matches 0 lines", a failure. A missing file, a missing anchor or a repeated anchor is a failure, never a skip.

## Vectors

The Lean model of a function is compared with the Rust function on vectors. `rcsr-engine/src/formal_vectors.rs` calls the real library function and writes inputs and outputs. The Lean program `rcsr_model_check` (`formal/core/Check.lean`) replays them against the compiled model. The models with vectors are the `vectors` keys of `formal/models.toml`, and `formal_vectors::MODELS` names the same set.

Format `rcsr-vec 1`: UTF-8 text, one file per model, `<model>.vec`.

```
rcsr-vec 1 <model> sig=<inputs>-><outputs>
<field> <field> ...
end <number of vector lines>
```

- A word field `w` is 16 lower-case hex digits of a `u64`. An `f64` is `to_bits`. A signed integer is its two's complement, sign-extended. A narrower integer is zero-extended. A `bool` is 0 or 1. An `Ordering` is 0 for `Less`, 1 for `Equal`, 2 for `Greater`.
- `sig` lists the field kinds, inputs before `->`, outputs after, separated by commas. `cmp_error` is `sig=w,w->w`, `band_next` is `sig=w,w,w,w,w,w->w,w`. `formal_vectors::sig` gives the signature of each model and the shape test pins it.
- A list field `[w]` is the token `[`, the words, the token `]`. An empty list is `[ ]`. The checker accepts list fields in inputs and outputs. A list of intervals is the flat list `start end start end ...`; an odd number of words is malformed.
- The checker reads the field kinds from the `sig` of its registry, not from the file. A line whose tokens do not fit the kinds (wrong count, a bad word, a missing `]`) is malformed.
- Fields are separated by one space. The last line `end <n>` makes a cut-off file an error.

Two flows share one generator:

- Golden. `formal/vectors/golden/<model>.vec` is tracked. The test `golden_vectors_match_rust` regenerates it in memory and compares bytes. The checker replays the same file.
- Bulk. `rcsr-formal-vectors --bulk <dir> --count <n> --seed <s>` writes `<n>` vectors per model to a scratch directory. Nothing is tracked. The checker replays the files.

List models of project P3: `settle_slot`, `book_totals`, `book_block_totals` and `book_band_pass`. A line of `settle_slot` holds a whole slot and a line of a book model a whole book, so a list model of P3 writes `count / 64` lines (`formal_vectors::LIST_SCALE`): 64 lines in a golden file, 1,562 for `--count 100000`. `formal_vectors::lines_for` gives the line count of each model; the 12 split models keep `count` lines. The cases with thousands of rows are written only for `count >= 50000` (`formal_vectors::BULK_MIN`), so the bulk flow holds them and the golden file does not.

`F64.add` and `F64.sub` (`formal/core/RcsrCore/F64.lean`) are executable definitions of the Rust operators `a + b` and `a - b` on `f64`, on bit patterns. They have no theorems. The vector models `f64_add` and `f64_sub` tie them to the hardware, and the models of project P3 take the addition as a parameter. Rust does not fix the sign or payload of a NaN result, so the generator writes every NaN result as `0x7ff8000000000000` and the Lean model returns that pattern.

Directed set. Every file starts with directed rows, so a bulk file holds them too. For a float input: both zeros, both smallest subnormals, the largest subnormal, the smallest normal, plus and minus 1, plus and minus `MAX`, both infinities, a signalling NaN, a quiet NaN, a quiet NaN with payload and the all-ones pattern, each with both signs, and the 64 bit-pattern neighbours of zero and of `+inf` on each side. The rest of a file is random rows from SplitMix64 with a fixed seed, biased toward the directed set and toward one-bit differences.

Split models. The 12 models of `intervals.rs`, `lockbox.rs` and the interval layer of `cpcv.rs` (`rcsr-engine/src/formal_vectors/split.rs`) write an `i64` as its two's complement and a `bool` as 0 or 1. Their directed rows are hand-written splits (the unit-test fixtures of `intervals.rs`, an empty split, touching intervals, a zone that swallows a piece, negative purge and embargo, overlapping training and validation intervals) probed at every interval edge and zone edge with the offsets -2 to 2, and rows at the magnitude `2^40`. The seeded rows come from four kinds of splits: small sorted splits near stamp 0, splits in epoch seconds with hour and day lengths, splits scaled to `2^40`, and unsorted, overlapping splits for the functions whose theorems need no shape. Stamps are drawn from the edge set of the split. Interval edges, purges and embargoes are at most `2^40` in magnitude and a stamp at most an edge plus a purge or an embargo, so every field of a golden file is below `2^42` in magnitude and no sum in the Rust functions wraps or saturates; the `i64` edge behaviour is proven in `RcsrCore/Intervals/Bounds.lean`, not tested by vectors. `role` and `effective` take the split as three lists and build it with `IntervalSplit::new`, so the clamps of `new` are on the compared path. `lockbox_guard` builds the guard with `Guard::for_writer`, or with `Guard::for_run` and a flag declaration for a report-only guard.

| Model | `sig` | Outputs |
|---|---|---|
| `intervals_reaches` | `w,w,w,w,w->w` | `reaches(start, end, t, purge, embargo)` |
| `intervals_interval_reaches` | `w,w,w,w,w,w->w` | `interval_reaches(start, end, a, b, purge, embargo)` |
| `intervals_inside` | `[w],w->w` | `inside(intervals, t)` |
| `intervals_role` | `[w],[w],[w],w,w,w->w` | role of `t`: 0 none, 1 train, 2 validation, 3 test |
| `intervals_effective` | `[w],[w],[w],w,w,w->[w]` | `effective(role)`, role code 1 to 3 |
| `intervals_window_in_sample` | `[w],w,w,w,w->w` | `window_in_sample(kept, start, end, purge, embargo)` |
| `lockbox_box` | `w,w,w,w,w,w,w->w,w,w,w` | `reaches`, `first_reaching`, `contains`, `check` is `Ok` |
| `lockbox_guard` | `w,w,w,w,w,w,w,w,w,[w]->w,w` | `Guard::check` is `Ok`, `Guard::check_times` is `Ok` |
| `lockbox_declared` | `w,w,w,w,w,w,w,[w]->w` | `Declared::check_times` is `Ok` |
| `cpcv_hole` | `w,w,w,w->w,w` | `hole`: start and end |
| `cpcv_usable` | `w,w,[w]->[w]` | `usable(start, end, holes)` |
| `cpcv_slice` | `[w],w,w->[w]` | `slice(pieces, lo, hi)` |

```sh
cd rcsr-engine
cargo run --release --bin rcsr-formal-vectors -- --golden ../formal/vectors/golden
cargo run --release --bin rcsr-formal-vectors -- --bulk "$T" --count 400000 --seed 7
cd ../formal/core
lake build --wfail
.lake/build/bin/rcsr_model_check ../vectors/golden/cmp_error.vec "$T/cmp_error.vec"
```

`rcsr-formal-vectors` exit codes: 0 written, 1 a file could not be written, 2 usage or a count below the directed set. `rcsr_model_check` prints `<model>: <n> vectors, <m> mismatches` per file and the first 5 mismatching lines on stderr. Exit 0 when every file parses, has the signature of its model, has the right `end` count and every line is reproduced; 1 otherwise; 2 without arguments.

### Choice of the bulk vector count

The gate writes 400,000 bulk vectors per model (6,250 lines for each of the four list models of P3). The count is the smallest timed size at which every non-equivalent mutant below is caught in all 10 seeds of the table. In a 50-seed sample of 10 slow `row_rule` mutants (listed below) it catches all 10 in 47 of 50 runs, and 800,000 in 50 of 50. The Cost column below gives the price of each timed size.

The measurement seeds faults into the code and counts what each size catches. It covers 18 of the 25 vector models: no mutant names `thresholds_new`, `classify`, `class_of_value`, `settle_slot`, `book_totals`, `book_block_totals` or `book_band_pass`, and they are not measured. `verksted/_tools/bulk-mutants.list` holds 181 single-point behaviour mutants: 153 of the Rust functions that the 18 measured models call and 28 of the Lean models and the replay (`Rules.lean`, `Check.lean`, `F64.lean`); 16 of the 181 are equivalent (no input changes the output, reason per mutant in `verksted/_tools/bulk-mutants.eq`), which leaves 165. Rust mutants run as schemas: one build holds all of them behind `RCSR_MUT`. The rows of a seed at count `n` are the first rows of the file at every larger count (for a list model of P3 only when both counts are below 50,000 or both at or above it: from 50,000 on, the large cases follow the directed lines), so one run at the largest count gives the first differing row of every mutant that changes the output and answers every smaller count. One mutant, `rr-27`, makes the generator fail (`row_rule` returns a NaN endpoint and the generator asserts): its run prints `FAILED` in 10 of 10 seeds and has no first differing row. The table uses the first failing row of each seed, found by a bisection of the count by hand: row 1,039 to row 22,306, counted from 0, so `rr-27` is missed at 4,096 rows in 4 seeds and at 10,000 rows in 1 seed. The rerun has no bisected rows, and `summary` counts a failure with no other line for that mutant and seed as caught at row 0: with the 10 seeds of the table the rerun below prints 141 and 146 at 4,096 and 10,000 where the table has 140 and 145, and 159 at 100,000 and 165 at 400,000 like the table.

| Vectors per model | Bulk files of the 18 measured models | Cost against 100,000 | Mutants caught in all 10 seeds (of 165) | Mean detection | Seeds that catch all 165 |
|---|---|---|---|---|---|
| 4,096 (golden size) | | | 140 | 89.6% | 0 of 10 |
| 10,000 | 23 MB | 0.09 | 145 | 93.0% | 0 of 10 |
| 25,000 | 58 MB | 0.23 | 152 | 96.2% | 0 of 10 |
| 50,000 | 116 MB | 0.50 | 157 | 97.8% | 0 of 10 |
| 100,000 | 232 MB | 1.0 | 159 | 98.7% | 0 of 10 |
| 200,000 | 464 MB | 2.0 | 164 | 99.94% | 9 of 10 |
| 400,000 | 929 MB | 4.4 | 165 | 100% | 10 of 10 |
| 1,000,000 | 2.3 GB | 13 | 165 | 100% | 10 of 10 |

Cost is the median of 3 runs of the wall time of the bulk write plus the replay of the 18 measured models; `bulk-mutants.sh time` also records CPU seconds (user plus sys). Against 100,000, the cost per vector is 0.91 at 10,000, 0.94 at 25,000, 1.00 from 50,000 to 200,000, 1.09 at 400,000 and 1.28 at 1,000,000. The 10 seeds are the first 15 hex digits of 10 commits of the integration branch, the way `formal.sh` derives its seed.

What the bulk step catches that the golden files do not. The 4,096-row golden size catches 127 of the 139 non-equivalent Rust mutants and 24 of the 26 non-equivalent Lean mutants. The remaining 14 are all in `row_rule`: 12 Rust mutants and 2 Lean mutants. The first differing row of the four slowest mutants (`rr-08`, `rr-64`, `rr-65` and `rr-66`, each drops one side of the NaN condition of `add` or `sub`) has a mean of about 100,000 rows over 50 seeds. In those 200 runs a size of 100,000 misses the fault in 81 (40.5 percent) and 400,000 in 3 (1.5 percent). The 50 seeds are the 10 seeds of the table and 40 more commits of the integration branch. The 10 mutants of the 50-seed sample are `rr-04`, `rr-08`, `rr-09`, `rr-13`, `rr-14`, `rr-64`, `rr-65`, `rr-66`, `rr-68` and `rr-76`: 10 of the 12 Rust `row_rule` mutants that the 4,096-row golden file misses. `rr-06` and `rr-71` are not in the sample.

| Vectors per model | Runs (of 50) that catch all 10 sampled mutants |
|---|---|
| 50,000 | 2 |
| 100,000 | 6 |
| 200,000 | 34 |
| 300,000 | 46 |
| 400,000 | 47 |
| 600,000 | 49 |
| 800,000 | 50 |

Every non-equivalent mutant of the other 17 measured models (a mutant belongs to the first model in its list row) is caught within 4,517 rows in every one of the 10 seeds (`intervals_role` is the largest). `row_rule` needs 295,487 rows in the 10-seed sample, and 708,101 rows (`rr-66`) in the 50-seed sample.

Rerun:

```sh
verksted/_tools/bulk-mutants.sh prepare "$S"
(cd "$S/tree/rcsr-engine" && cargo build --release --bin rcsr-formal-vectors)
verksted/_tools/bulk-mutants.sh scan "$S" 1000000 4 <seed>...
(cd formal/core && lake build)
verksted/_tools/bulk-mutants.sh lean-build "$S"
verksted/_tools/bulk-mutants.sh lean-scan "$S" 200000 <seed>...
verksted/_tools/bulk-mutants.sh summary <scan and lean-scan output> verksted/_tools/bulk-mutants.eq 4096 10000 100000 400000
verksted/_tools/bulk-mutants.sh time <vectors binary> <checker> "$T" 3 <seed> 100000 400000
```

`bulk-mutants.sh -h` describes every command. The test `bulk_vectors_are_deterministic_and_prefix_stable` checks both properties for every model at a count `n` and at `2n` with seed 7 (`n` depends on the model), and `verksted/_tools/tests/test-bulk-mutants.sh` tests the runner on a fake generator.

## When a modelled function changes

The pull request that changes a span sees `manifest_spans_match_sources` fail. The failure message prints the new hash. The author does one of two things in the same pull request and says which in the pull request text.

- Behaviour unchanged: update the `sha256` and state why the model still matches.
- Behaviour changed: update the Lean model and the proofs, update `formal/THEOREMS.txt` if statements changed, regenerate the golden file with `rcsr-formal-vectors --golden`, then update the `sha256`.

`golden_vectors_match_rust` also fails when the function changes behaviour with no span change (for example a std function it calls). The same two statements apply; the model check `rcsr_model_check` on the regenerated file must print 0 mismatches.

A hash update without one of the two statements is a review failure.

## Mathlib package

`formal/math` is a second Lake package, `rcsr_math`. It requires Mathlib and `rcsr_core` (by path, `../core`). Use it for a model or theorem that needs real numbers, `Finset`, permutations or a Mathlib tactic.

Split rule: `core` never imports `math`. A model that needs only `BitVec`, `Int`, `Nat`, `List`, `Array`, `omega`, `simp`, `decide` and the SAT tactic stays in `core`, which has no Mathlib and builds cold in about a minute.

Pin: `lakefile.toml` requires Mathlib by the release tag equal to the toolchain release (`v4.36.0`). The tracked `lake-manifest.json` fixes the commit of all 9 git packages; the `mathlib` entry has `"rev": "fc4f59e577feb1a4956671bc04ac18aaaf8cd842"`. `lake update` runs only when the toolchain changes.

Mathlib is never compiled from source on this machine. `lake build` loads prebuilt objects. If its output shows a `Built Mathlib.` line, stop it: the objects are missing or stale. `formal.sh` fails the step `math-build` on such a line.

Network steps, run once per manifest and machine (set `MATHLIB_CACHE_DIR` first; without it the cache goes under the home directory):

```sh
cd formal/math
lake update          # writes lake-manifest.json, clones the packages into .lake/packages
lake exe cache get   # unpacks the prebuilt Mathlib objects
```

Shared packages: each worktree would otherwise hold its own 7.4 GB copy of `.lake/packages`. The machine key `LEAN_PACKAGES` (override `RCSR_LEAN_PACKAGES`) names a directory on the large volume. The packages of one manifest live in `<LEAN_PACKAGES>/<first 16 hex digits of sha256 of formal/<package>/lake-manifest.json>/packages/`; the cache key is the manifest hash, not the Mathlib tag, because the manifest pins the 8 other packages too. A manifest change gives a new directory; the old one stays until removed by hand. `formal/float` has its own manifest (FloatLib added), so it has its own shared directory.

`verksted/_tools/formal-packages.sh <worktree> [math|float]` links `formal/<package>/.lake/packages` (default `math`) to the shared directory. If the shared directory is missing and `.lake/packages` is a real directory (after the network steps), it moves that directory there and links it. If neither exists it prints the network commands and exits 3. A link to another hash is replaced. It never deletes a shared directory.

First population of the float packages, with network, in the private directory `formal/float/.lake/packages`: copy the shared packages of `formal/math` there (Mathlib with its prebuilt objects; the 9 package revisions are those of `formal/math`), clone FloatLib and check out the revision of `formal/float/lake-manifest.json`, then run `formal-packages.sh <worktree> float`. `formal-packages.sh` prints these commands with the paths filled in. FloatLib has no prebuilt objects: the first `lake build` in `formal/float` builds them into the shared directory, under the lock below.

Remove the `.lake/packages` link before running `lake update` or editing the manifest by hand: an update through the link would change the shared directory of the old hash. Run `formal-packages.sh` again afterwards.

Lake writes a few small files into the shared packages on a build (`.git/index` of each package, `.hash` files). Builds of one shared directory are serialised with `flock` on `build.lock` next to `packages`. A build by hand uses the same lock:

```sh
cd formal/math
flock "$(readlink -f .lake/packages)/../build.lock" lake build
```

`lake build` runs without `--wfail`. Lake prints one warning for a plain file that imports Mathlib, which is designed for use with the module system. Making the file a `module` fails because `RcsrCore.Prim` is not one. The check that replaces `--wfail`: the build exits 0 and `grep 'warning:' <output> | grep -v 'which is designed for use with the module system'` prints nothing. Every Lean warning has a line and column after the file name, so the filter never hides one.

The audit is `lake env lean --run Audit.lean` in `formal/math`. It lists theorems under `Rcsr.Math` only, and its output equals `formal/THEOREMS.math.txt`. The allow-list is the one of `core`; Mathlib theorems use the three standard names.

`formal/float` builds with `lake build --wfail`; Lake prints no warning for it. Its audit lists theorems under `Rcsr.FloatLaws` only, and its output equals `formal/THEOREMS.float.txt`. Its allow-list is the three standard names.

```sh
verksted/_tools/formal-packages.sh . float
cd formal/float
flock "$(readlink -f .lake/packages)/../build.lock" lake build --wfail
lake env lean --run Audit.lean > /tmp/audit-float.out
diff /tmp/audit-float.out ../THEOREMS.float.txt
```

## Toolchain

`formal/core/lean-toolchain` pins `leanprover/lean4:v4.36.0`; `formal/math/lean-toolchain` and `formal/float/lean-toolchain` are identical. elan installs it. A toolchain change is its own issue, re-runs every proof and updates `formal/math/lake-manifest.json` and `formal/float/lake-manifest.json` (a new Mathlib release and new shared packages directories).

## Gate

`verksted/_tools/formal.sh <worktree> <tag>` runs every Lean-side check once on an integration tip. Stage `03_full_gate` calls it after `gate.sh`. A pull request runs only the Rust lint `formal_sync`; it needs no Lean.

Steps, in order. Every step runs even when an earlier one failed, except that `math-packages` and `float-packages` exit 3 at once when no shared packages exist.

| Step | Check |
|---|---|
| toolchain | `formal/core/lean-toolchain`, `formal/math/lean-toolchain` and `formal/float/lean-toolchain` (when present) are identical |
| source-rules | no refused word; `bv_decide` only in the macro of `Prim.lean` and in the `Audit.lean` files of `core` and `math`; every file under `formal/core/RcsrCore/` is imported by `RcsrCore.lean`, every file under `formal/math/RcsrMath/` by `RcsrMath.lean`, every file under `formal/float/RcsrFloat/` by `RcsrFloat.lean` |
| build | `lake build --wfail` |
| audit | `lake env lean --run Audit.lean` exits 0 |
| inventory | the audit output equals `formal/THEOREMS.txt` |
| replay | `lake env leanchecker <module>`, one call per module, no retry |
| golden | `rcsr_model_check formal/vectors/golden/*.vec` |
| bulk | `rcsr-formal-vectors --bulk` from the release build of the tested tree, 400,000 vectors per model (`count / 64` lines for a list model of P3, 6,250 lines), seeded by the first 15 hex digits of HEAD, then `rcsr_model_check` |
| math-packages | runs only when `formal/math/lakefile.toml` exists: `formal-packages.sh` links the shared packages; exit 3 of it is exit 3 of the gate |
| math-build | `lake build` in `formal/math` under `flock`; fails on a nonzero exit, a `Built Mathlib.` line or a warning other than the one allowed Lake line |
| math-audit | `lake env lean --run Audit.lean` in `formal/math` exits 0 |
| math-inventory | the math audit output equals `formal/THEOREMS.math.txt` |
| math-replay | `lake env leanchecker <module>` for each module under `formal/math/RcsrMath/`, no retry |
| float-packages | runs only when `formal/float/lakefile.toml` exists: `formal-packages.sh <worktree> float` links the shared packages; exit 3 of it is exit 3 of the gate |
| float-build | `lake build --wfail` in `formal/float` under `flock`; fails on a nonzero exit or a `Built Mathlib.` line |
| float-audit | `lake env lean --run Audit.lean` in `formal/float` exits 0 |
| float-inventory | the float audit output equals `formal/THEOREMS.float.txt` |
| float-replay | `lake env leanchecker <module>` for each module under `formal/float/RcsrFloat/`, no retry |

Lean and cargo commands run through the build slot. The script prints `<step>: ok` or `<step>: FAILED (rc=<n>)` per step, then

```
formal: theorems=<n> bv_decide=<n> vectors=<n> mismatches=<n> lean=<release> mathlib=<revision or none>
tested: <sha>
```

It writes `<tag>-formal.log`, `<tag>-formal-theorems.txt` and, with `formal/math`, `<tag>-formal-theorems-math.txt` and `<tag>-formal-math-build.txt`, with `formal/float`, `<tag>-formal-theorems-float.txt` and `<tag>-formal-float-build.txt` to the gates directory. `mathlib=` is the first 12 hex digits of the Mathlib revision in `formal/math/lake-manifest.json`; `theorems` and `bv_decide` count every inventory. The script fails when `mismatches` is not 0, when no theorem is listed or when no vector was replayed.

Exit codes: 0 every step passed; 1 a step failed; 2 usage; 3 the Lean toolchain is missing (no `ELAN_BIN`, no `lake` or `elan` there, or the release is not installed) or the math or float package has no shared packages.

The machine key `ELAN_BIN` in the local `machine.md` names the directory that holds `lake` and `elan`; `RCSR_ELAN_BIN` overrides it. The key `LEAN_PACKAGES` names the shared packages directory of the math and float packages. There is no skip mode: a machine without the toolchain fails the gate with exit 3.

## What is proven

| Rust function | Lean module | Theorems | Limit |
|---|---|---|---|
| `cmp_error`, `class` in `rcsr-engine/src/error_order.rs` | `RcsrCore/ErrorOrder.lean` | `le_refl`, `le_total`, `le_trans`, `lt_trans`, `eqv_symm`, `eqv_trans`, `lt_eqv_congr`, `eqv_lt_congr`, `trichotomy`, `cmpError_swap`, `cmpError_eq_iff`, `neg_inf_least`, `nan_greatest`, `signed_zeros_equal` | the model is flattened by hand |
| row-check bit planes: `settle_slot` in `rcsr-engine/src/flat_bound/rows.rs`, `CheckRows::settle` in `rcsr-engine/src/check_rows_gpu.rs`, `check_rows_kernel` in `rcsr-engine/src/cuda/check_rows.h` | `RcsrCore/FlatBound/Planes.lean` | `setbit_test`, `row_split`, `word_in_bounds`, `lane_lt`, `row_inj`, `int_words_no_overflow`, `shift_mask_nat`, `word_lt`, `bitAt_zeros`, `getD_setRow_same`, `getD_setRow_other`, `bitAt_setRow`, `bitAt_of_size_le`, `bitAt_setRows`, `setRows_cons`, `setRows_nil`, `size_setRow`, `size_setRows`, `size_zeros` | out-of-bounds `setRow` is a no-op in the model and a panic in Rust; every theorem that uses it carries the bound as a hypothesis |
| front comparators: `Archive::canonicalize`, `Archive::hash`, `Archive::prune`, `Archive::sorted` in `rcsr-engine/src/pareto.rs`, `canonical_front` in `rcsr-engine/src/search.rs`, `QdCell::insert`, `QdCell::best` in `rcsr-engine/src/qd.rs`, `canonical_order` of #1465 | `RcsrCore/Pareto/Order.lean` | `sortLe_total`, `sortLe_trans`, `sortLe_antisymm_iff`, `canonLe_antisymm`, `eqv_iff_bits`, `mergeSort_eq_of_perm` | `total_cmp` and the `then` chain are restated by hand; the tie to the code is the vector check of the functions that sort |
| `Archive::canonicalize`, `Archive::hash` in `rcsr-engine/src/pareto.rs` (comparator `canonLe`, four keys; index rule `trimIdxEnds`, `k * (n - 1) / (cap - 1)`, index 0 for a cap of 1) | `RcsrCore/Pareto/Canonical.lean`, `RcsrCore/Pareto/Shape.lean` | `canonicalizeBy_perm_of_noTie`, `archiveHashBy_perm_of_noTie`, `canonicalizeBy_sortLe_perm_quot`, `canonicalizeBy_canonLe_perm`, `archiveHashBy_canonLe_perm`, `canonicalize_perm`, `archiveHash_perm`, `zero_tie_bits_differ`, `zero_tie_hash_differs`, `zero_tie_hash_blind_before_canonicalize`, `zero_tie_closed_by_canonLe`, `canonicalize_sublist`, `canonicalize_length`, `canonicalize_step`, `canonicalize_idempotent`, `canonicalize_head?`, `canonicalizeBy_nan_head`, `trimIdx_drops_last`, `trimBy_trimIdxEnds_getLast?` | the tree is not modelled; `sort_by` is `List.mergeSort`; that two runs hold the same member multiset is not stated; a NaN error in the first sorted member leaves one member |
| `Archive::try_insert_view`, `Archive::prune`, `Archive::admits` in `rcsr-engine/src/pareto.rs` | `RcsrCore/Pareto/Insert.lean` | `tryInsertBy_antichain`, `tryInsertBy_length`, `tryInsertBy_subset`, `tryInsertBy_finite`, `tryInsert_no_nan_cost`, `admits_nan_cost`, `tryInsertBy_of_not_admits` | binding: `rejectNonFiniteOrNanCost` (a non-finite error or a NaN cost), `pruneLe` order; dominance and the duplicate test are parameters; arrival-order dependence is by design and not excluded |
| `canonical_front` in `rcsr-engine/src/search.rs` (comparator `canonLe`, first test `rejectNonFiniteOrNanCost`, index rule `trimIdxEnds`) | `RcsrCore/Search/CanonicalFront.lean` | `canonicalFrontBy_perm_of_noTie`, `canonicalFrontBy_canonLe_perm`, `canonicalFront_perm`, `foldl_tryInsertBy_subset`, `foldl_tryInsertBy_length`, `epsDomZ_not_transitive` | dominance is a parameter; the theorem is about one call: that two runs pass the same candidate multiset is a property of the search loop; `epsDomZ` is the formula over exact integers, not `f64` rounding |
| `QdCell::insert` (entry list), equal-cost branch of `QdCell::dominates` in `rcsr-engine/src/qd.rs` | `RcsrCore/Qd/Cell.lean` | `cellInsertBy_antichain`, `cellInsertBy_length`, `cellInsertBy_subset`, `cellInsert_no_nan_cost`, `cellDom_equal_cost_total`, `cellShrink_length`, `cellShrink_subset` | the returned `bool` is not modelled (#1464); no order independence; the tolerance comparison is a parameter; `QdArchive::recenter` is not modelled; it rebuilds cells through `QdCell::insert`, so the antichain invariant holds after a Lloyd step (#1580) |
| `reaches`, `interval_reaches`, `inside`, `IntervalSplit::new`, `IntervalSplit::role`, `IntervalSplit::effective`, `window_in_sample` in `rcsr-engine/src/intervals.rs` | `RcsrCore/Intervals.lean`, `RcsrCore/Intervals/Effective.lean`, `RcsrCore/Intervals/Trim.lean`, `RcsrCore/Intervals/Bounds.lean` | `role_no_leak`, `role_train_clear_of_validation`, `mem_effective_train`, `mem_effective_validation`, `inside_iff_mem`, `intervalReaches_sound`, `intervalReaches_complete`, `effective_inside_iff_role`, `effective_chain`, `effective_roles_disjoint`, `effective_clear_of_test`, `wellFormed_of_table_check`, `trim_wellformed`, `effective_idempotent`, `role_trim_invariant`, `reachesWide_exact`, `reachesWrap_refines`, `reachesWrap_wraps`, `intervalReachesWide_exact`, `intervalReachesWrap_refines`, `zoneStartSat_refines`, `zoneStartSat_clamp`, `zoneEndSat_refines`, `zoneEndSat_clamp`, `maxSeconds_le` | model on unbounded integers; `inside` only on lists sorted by start; the `i64` forms (plain, wide `i128`, saturating) are proven against the integer model for a bound `B <= 2^61`, instance `MAX_SECONDS` (`2^40`); `reachesWrap_wraps` is the counterexample that motivated #1467; one theorem per expression, no composed theorem for a whole function on `i64`; vector models `intervals_reaches`, `intervals_interval_reaches`, `intervals_inside`, `intervals_role`, `intervals_effective`, `intervals_window_in_sample`; manifest ids the same six plus `intervals_table_check` (`Declared::validate`) and `intervals_bounds` (`MAX_SECONDS` as `assumption`); the span of `intervals_inside` includes the closure `at` of `interval_split` in `data.rs`; `WellFormed` is three conditions: each of the three lists is a chain (every interval ends at or before the start of every later one, none is empty), no stamp is in both a training and a validation interval, and purge and embargo are not negative; a split that is not built by `parse_table` is not proven well-formed here; trim invariance (`effective_idempotent`, `role_trim_invariant`, `trim_wellformed`): same purge and embargo in both trims; the split before the trim must be well-formed |
| `floor_day`, `ceil_day`, `hole`, `subtract`, `usable`, `slice`, group bounds of `calendar_groups` in `rcsr-engine/src/cpcv.rs` | `RcsrCore/Cpcv.lean` | `hole_covers_reach`, `usable_clear_of_locked`, `usable_chain`, `mem_slice`, `slice_disjoint`, `slice_cover`, `groupBound_mono` | interval functions only; `generate`, the partition into `n` groups and the combinatorics are not proven; model on unbounded integers; vector models and manifest ids `cpcv_hole`, `cpcv_usable`, `cpcv_slice`; manifest id `cpcv_groups` without vectors (`calendar_groups`, `slice`); `DAY` is an `assumption` span |
| `Lockbox::check`, `contains`, `reaches`, `first_reaching`, `Guard::check`, `Guard::check_times`, `Declared::check_times` in `rcsr-engine/src/lockbox.rs` | `RcsrCore/Lockbox.lean` | `check_no_row_inside`, `guard_checkTimes_ok_iff`, `declared_checkTimes_ok_iff`, `reaches_iff_firstReaching`, `guard_open` | armed guards only; the construction of guards and the call sites are not proven; model on unbounded integers; vector models and manifest ids `lockbox_box`, `lockbox_guard`, `lockbox_declared`; `intervals::reaches` is a span of all three; `Lockbox::overlap` is no span, because its signature line occurs twice in `lockbox.rs` (`Lockbox` and `Guard`); it is the one-line delegation `self.overlap_reaching(times, 0, 0)` and the vectors of `lockbox_guard` cover it; the helpers that only build messages or the coverage record (`Guard::describe`, `span`, `group_digits`, `date`, `protocol::iso`, `civil_from_days`) are no spans |
| `pareto_fronts`, `nan_low` in `rcsr-engine/src/trials_table.rs` | `RcsrCore/TrialsTable/Fronts.lean` | `paretoFrontsK_total`, `paretoFrontsK_first`, `paretoFrontsK_equal_rows`, `rowDom_lex` | values are read through the order key (`key_lt_iff_sval_lt` ties the key to the value order of doubles); fronts after the first are characterised only by the loop; no permutation law |
| `afp::dominates`, `afp::fronts` in `rcsr-engine/src/afp.rs` | `RcsrCore/Afp.lean`, `RcsrCore/AfpLoop.lean` | `Dom_irrefl`, `Dom_trans`, `Dom_asymm`, `Dom_equal_points`, `edge_iff`, `dominatedBy_spec`, `sortNat_perm`, `sortNat_sorted`, `fronts_isSome`, `fronts_partition`, `fronts_sorted`, `fronts_nonempty`, `fronts_rank`, `fronts_first` | `fronts_isSome`: no `dominated_by[j] -= 1` goes below zero and the loop ends within `n` rounds for every input; `rank` with a fuel of `n` is the specification of the front number; `crowding`, `survivors` and `tournament` are not modelled; the caller maps a NaN error to `+inf` (assumption span `afp_points`) |
| `ulps_step` in `rcsr-engine/src/flat_bound/rows.rs`, its device copy `rc_ulps` in `rcsr-engine/src/cuda/check_rows.h` | `RcsrCore/FlatBound/Rows.lean` | `inf_fixed`, `not_nan`, `key_spec`, `key_int_raw`, `key_int`, `key_bounds`, `mono`, `strict_up`, `strict_down`, `device_eq_host`, `rc_add_no_overflow`, `step_one_next_up`, `step_minus_one_next_down`, `compose_up`, `zero_step`, `step_keeps_non_nan`, `step_one_key`, `step_minus_one_key`, `step_up_not_neg_inf`, `step_down_not_pos_inf`, `succ_step`, `pred_step`, `ofNat_toInt`, `step_iter_next_up`, `step_iter_next_down` | all 2^64 inputs and every `i64` step; `ulps_step(-0.0, 0)` is `+0.0` and the smallest negative subnormal steps up to `+0.0` where `next_up` gives `-0.0` (`zero_step`, `step_one_next_up`): no proof may assume that `ulps_step` keeps the sign of a zero; `rc_ulps` is modelled as source text, not as compiled code; the Rust function is tied to the model by vectors and the span hash; `step_iter_next_up` and `step_iter_next_down` hold for a finite start and `n <= 64` and compare keys, so a zero may differ in sign; `succ_step` and `pred_step` hold up to 2^62 steps |
| `BandParams::next` in `rcsr-engine/src/trading_gpu.rs` | `RcsrCore/TradingGpu/Band.lean`, with the order class in `RcsrCore/FloatOrd.lean` and the fold lemmas in `RcsrCore/Fold.lean` | `FloatOrd.fin_not_nan`, `fin_key`, `gt_key`, `le_key`, `le_eq_not_gt`, `fin_bits`, `Prim.key_range`, `Prim.isFinite_iff_key`, `Fold.foldl_invariant`, `foldl_congr_mem`, `foldl_rel`, `foldl_establish`, `nextThr_eq_nextObs`, `next_factors_obs3`, `inv_nextThr`, `reach_flat`, `reach_nextThr`, `nextThr_plain`, `nextThr_long_congr` | `next_factors_obs3`: two scores with the same three bits (finite, above `threshold + band`, above `threshold - band`) give the same next state from every state, for every pair of thresholds, NaN included; the theorems are about `nextThr`, which takes the two thresholds; the tie to the Rust function is the `band_next` vectors (which include parameters outside the validated range) and the span hash |
| `RowIv`, `Thresholds::new`, `classify`, `class_of_value` in `rcsr-engine/src/flat_bound/rows.rs` | `RcsrCore/FlatBound/Classify.lean` | `thresholdsNew_ok`, `classify_sound`, `classOfValue_ne_undecided`, `classOfValue_nonfinite_iff`, `obs3_eq_classBits`, `next_factors_class`, `classify_unsound_without_order`, `next_class_counterexample` | `classify_sound`: a decided row interval that contains the CPU value gives the class of the CPU value; it assumes `Contains`, `WF` and `stay <= enter` (see Book check: classify and the interface to P4); the tie to the Rust functions is the `thresholds_new`, `classify` and `class_of_value` vectors (which include reversed and NaN thresholds) and the span hashes |
| `settle_slot`, `SlotState`, `SlotPlanes` in `rcsr-engine/src/flat_bound/rows.rs` | `RcsrCore/FlatBound/Settle.lean` | `decide_fold_bad`, `decide_fold_clean`, `patch_fold_hit`, `patch_fold_clean`, `plInv_zeros`, `plInv_set_both`, `plInv_set_stay`, `decideStep_inv`, `patchStep_inv`, `decide_fold_und_lt`, `settle_shape`, `settleSlot_clean`, `settle_state`, `settle_undecided`, `settled_facts`, `settle_planes`, `settle_resolved_finite`, `settle_inf`, `settle_cap_boundary`, `settle_patched_le_one`, `settle_planes_cpu`, `settle_inf_cpu` | the row decisions enter as two functions (`cls`, the class of the interval of a row; `cov`, the class of the CPU value); `row_iv` is not modelled and the vectors take its intervals as inputs; `settle_planes_cpu` and `settle_inf_cpu` assume `RowsSound` and `ThrOk` (see Book check: settle_slot); the cap is a parameter, the checker passes 4,096; the tie to the Rust function is the `settle_slot` vectors and the span hashes |
| `FitnessBook::totals`, `FitnessBook::block_totals`, `FitnessBook::band_pass` and `band_pass_forced` in `rcsr-engine/src/trading.rs` | `RcsrCore/Trading/Book.lean` | `rowStep_congr`, `segStep_congr`, `pass_congr`, `bandPass_factors`, `rowStep_sim`, `segStep_sim`, `pass_sim`, `thr_plain`, `plain_eq_band`, `totals_eq_bandPass`, `blockTotals_eq_bandPass`, `nf_bump_keep`, `nf_bump_set`, `size_bump`, `segStep_out_size`, `segStep_nf_keep`, `pass_nonfinite` | a book without regime mask, position layer and sd-unit band only (see Book check: the reductions of FitnessBook); `gross` is the lane and warp tree with the addition as a parameter, not a sum; `plain_eq_band`, `totals_eq_bandPass` and `blockTotals_eq_bandPass` assume `ThrLaws` and a non-NaN threshold; counters are unbounded `Nat`; the tie to the Rust functions is the `book_totals`, `book_block_totals` and `book_band_pass` vectors and the span hashes |
| order key of a double (`Prim.key`) | `RcsrCore/FloatOrder.lean` | `mag_strictMono`, `mag_lt_iff`, `mag_zero`, `magBits_lt`, `key_eq`, `key_lt_iff_sval_lt`, `key_eq_iff` | the key is strictly monotone in the exact value of a double in both directions (`sval` is the value times 2^1074; for infinities and NaN patterns it is an order-preserving stand-in, so a caller that needs a value adds `isFinite`); two bit patterns share a key exactly when they are equal or both are zeros; IEEE 754 arithmetic (rounding of `+`, `*`, `/`, `sqrt`, libm) is not covered |
| row interval rules of `rcsr-engine/src/flat_bound/rows.rs` (`point`, `dn`, `up`, `join_nan`, `clean`, `div` and the other row rules), the device copy in `rcsr-engine/src/cuda/check_rows.h` | `RcsrCore/FlatBound/Interval/Order.lean`, `RcsrCore/FlatBound/Interval/Laws.lean`, `RcsrCore/FlatBound/Interval/Rules.lean`, `RcsrCore/FlatBound/Interval/Basic.lean` | `key_range`, `key_nan`, `key_fneg`, `isNaN_fneg`, `key_fabs`, `isNaN_fabs`, `step_nan`, `step_key`, `step_inf`, `key_GUARD`, `key_EXP_LIMIT`, `feq_iff`, `flt_iff`, `fle_iff`, `point_sound`, `contains_nanRow`, `contains_full`, `wf_nanRow`, `wf_full`, `joinNan_eq_nmax` | definitions and basic lemmas only; the soundness of each rule is not proven here; every arithmetic law is a field of `ArithLaws`; the model is tied to `rows.rs` by the `row_rule` vectors and the `row_rules` span hashes (Row rules: tie to the code) |
| `rule`, the operator arms of `row_iv`, in `rcsr-engine/src/flat_bound/rows.rs` | `RcsrCore/FlatBound/Interval/Rules.lean`, replayed by `runRule` in `formal/core/Check.lean` | none: the tie is the 4,096-vector golden file `formal/vectors/golden/row_rule.vec`, the bulk vectors of the gate (Choice of the bulk vector count) and the `row_rules` manifest entry (60 spans) | the replay runs the model on Lean's native `Float` operations and takes the `exp` and `tanh` values from the vector, so it does not check the libm calls; the device copy is tied by `mirror` hashes only |
| soundness of the row rules `add`, `sub`, `min`, `max`, `greater`, `select` (`if`), `neg`, `abs`, `square` (`finish_nan`, `add`, `sub`, `square_iv`, `unary_nan`, `min_max`, `greater`, `select` and the `neg`, `abs`, `square` arms of `row_iv` in `rcsr-engine/src/flat_bound/rows.rs`), against the evaluator arms of `eval` in `rcsr-engine/src/expr.rs` | `RcsrCore/FlatBound/Interval/AddSub.lean`, `RcsrCore/FlatBound/Interval/Select.lean`, `RcsrCore/FlatBound/Interval/Unary.lean` | `add_sound`, `sub_sound`, `minMax_sound`, `greater_sound`, `select_sound`, `neg_sound`, `abs_sound`, `square_sound`, `finishNan_sound`, `unaryNan_sound`, `squareIv_sound` | for operand intervals that contain the operand values, the result interval contains the evaluator value, NaN state included, and is well-formed; laws used from `ArithLaws`: `add_nan_iff`, `add_mono`, `sub_nan_iff`, `sub_mono`, `min_key`, `max_key`, `mul_nan_iff`, `mul_mono_left`, `mul_anti_left`, `mul_comm`, `mul_self_nonneg`; `min`, `max` and `greater` model the evaluator arms that return NaN for a NaN operand; `square` is `O.mul x x`; the evaluator arms are restated by hand and have no vectors; the model is tied to `rows.rs` by the `row_rule` vectors and the `row_rules` span hashes (Row rules: tie to the code) |
| soundness of the row rules `mul` and `div` (`corners`, `mul`, `div` in `rcsr-engine/src/flat_bound/rows.rs`), against the `Mul` and `Div` arms of `eval` in `rcsr-engine/src/expr.rs` | `RcsrCore/FlatBound/Interval/Mul.lean`, `RcsrCore/FlatBound/Interval/Div.lean` | `corners_wf`, `corners_keys`, `mul_sound`, `evalDiv_nan_of_nan`, `evalDiv_guard`, `evalDiv_out`, `div_part_sound`, `divS2_flag_keys`, `divS2_cov`, `div_sound` | for operand intervals that contain the operand values, the result interval contains the evaluator value, NaN state included, and is well-formed; laws used from `ArithLaws`: `min_key`, `max_key`, `mul_nan_iff`, `mul_mono_left`, `mul_anti_left`, `mul_comm`, `div_nan_iff`, `div_mono_num`, `div_anti_num`, `div_den_pos`, `div_den_neg`; `evalDiv` is `NAN` for `fabs y < GUARD` (`1e-12`) and `O.div x y` otherwise; no law divides by a value of key 0, because each divisor part is clamped with `O.min b.hi NEG_GUARD` or `O.max b.lo GUARD`; the possible-NaN flags are `0 * inf` (`containsZero`, `hasInf`), the guard zone and `inf / inf`; the evaluator arms are restated by hand and have no vectors; the model is tied to `rows.rs` by the `row_rule` vectors and the `row_rules` span hashes (Row rules: tie to the code) |
| soundness of the libm row rules `exp`, `tanh`, `logistic`, `gauss` (`exp_guarded`, `exp_raw`, `tanh`, `logistic`, `gauss` in `rcsr-engine/src/flat_bound/rows.rs`), against the evaluator arms `Exp`, `Tanh`, `Logistic`, `Gauss` of `eval` in `rcsr-engine/src/expr.rs` | `RcsrCore/FlatBound/Interval/Libm.lean` | `exp_sound`, `tanh_sound`, `logistic_sound`, `gauss_sound`, `expRaw_sound`, `dn_le_value`, `value_le_up`, `one_add_ge_one`, `toInt_neg_of_nonneg` | for operand intervals that contain the operand values, the result interval contains the evaluator value, NaN state included, and is well-formed, under the libm hypotheses `LibmPair ivf cpuf u.toInt` with `0 <= u.toInt` and `ExpRange` or `TanhRange` (see Libm hypotheses of the row check); the widening `u` is a parameter, `CHECK_ULPS = 64` is one instance; laws used from `ArithLaws`: `add_nan_iff`, `add_mono`, `add_zero`, `div_nan_iff`, `div_den_pos`, `min_key`, `max_key`, `mul_self_nonneg`, `neg_mul`, and those of `squareIv_sound`; `evalExp` (`+inf` above 700), `evalLogistic` (`1 / (1 + cpuExp (-x))`) and `evalGauss` (`cpuExp ((-x) * x)`) restate the evaluator arms by hand, and no vector covers them; no theorem says that a libm satisfies the hypotheses; the model is tied to `rows.rs` by the `row_rule` vectors and the `row_rules` span hashes (Row rules: tie to the code) |
| soundness of the row check for a whole tree: the recursion of `row_iv` over a tree of the 15 operators `compile_check_program` accepts (`rcsr-engine/src/flat_bound/rows.rs`), against `eval` in `rcsr-engine/src/expr.rs` on those operators; congruence of `eval` over zero signs and NaN payloads | `RcsrCore/FlatBound/Interval/Tree.lean`, `RcsrCore/FlatBound/Interval/Congr.lean` | `ivOfTree_sound`, `device_sound`, `mirror_sound`, `eval_congr`, `contains_congr`, `evalUn_congr`, `evalBin_congr`, `cpu_congr`, `same_of`, `same_trans` | for every tree, constants and inputs included, and every row, `ivOfTree` contains the `eval` value, NaN state included, and no endpoint is NaN; `ivOfTree_sound`: every widening `u` with `0 <= u.toInt`, hypotheses `ArithLaws O`, `LibmPair ivExp cpuExp u.toInt`, `LibmPair ivTanh cpuTanh u.toInt`, `ExpRange cpuExp`, `TanhRange cpuTanh`; `device_sound`: `u = CHECK_ULPS = 64`, device libm at the endpoints and CPU libm in the evaluator, hypotheses `ArithLaws O`, `LibmPair devExp cpuExp 64`, `LibmPair devTanh cpuTanh 64`, `ExpRange cpuExp`, `TanhRange cpuTanh`; `mirror_sound`: one libm on both sides (the host mirror in `rows.rs`), hypotheses `LibmPair cpuExp cpuExp 64`, `LibmPair cpuTanh cpuTanh 64` and the same laws and ranges; `eval_congr`: rows that are `Same` at every input give `Same` values, hypotheses `ArithLaws O`, `CpuFn cpuExp`, `CpuFn cpuTanh`, `ExpRange cpuExp`; the fields `CpuFn.nan` and `CpuFn.zero_sign` are assumptions about the CPU libm; `contains_congr`: `Contains v p` and `Same p q` give `Contains v q`; `eval` restates 17 arms of the Rust `eval` by hand; see What the tree theorem does not say |
| exactness of the row check for a libm-free tree: the recursion of `row_iv` over a tree of constants, inputs and the 11 operators `neg`, `abs`, `square`, `add`, `sub`, `mul`, `div`, `min`, `max`, `greater`, `if` (`rcsr-engine/src/flat_bound/rows.rs`), against `eval` in `rcsr-engine/src/expr.rs` | `RcsrCore/FlatBound/Interval/Pure.lean` | `pure_tree_point`, `point_exact`, `finishNan_exact`, `add_exact`, `sub_exact`, `mul_exact`, `div_exact`, `corners_exact`, `unaryNan_exact`, `neg_exact`, `abs_exact`, `square_exact`, `minMax_exact`, `greater_exact`, `select_exact` | a statement about the Lean model, not about the compiled code: for every tree with `Tree.libmFree` and every row, `ivOfTree` is exactly the `eval` value (`PointOf`): the certain-NaN row when the value is NaN, else state `no` and both endpoints with the key of the value, so no widening and no `maybe`; hypothesis `ArithLaws O` only, for any libm functions and any widening `u`, because such a tree reads neither; keys only, so the sign of a zero is not stated (`zero_step`); trees with `exp`, `tanh`, `logistic` or `gauss` widen by design and are not covered; the tie to `rows.rs` is the one of the tree theorem, see What the tree theorem does not say |
| the 18 arithmetic laws (`ArithLaws`) for `+ - * /` of Lean's `Float` on bit patterns and for `f64::min`, `f64::max` restated through the order key (the operations `Ops` of the interval proofs) | `formal/float/RcsrFloat/Laws.lean`, with `Add.lean`, `Mul.lean`, `Div.lean`, `MinMax.lean` | `nativeLaws`, `natAdd_nan_iff`, `natAdd_mono`, `natAdd_zero`, `natSub_nan_iff`, `natSub_mono`, `natMul_nan_iff`, `natMul_mono_left`, `natMul_anti_left`, `natMul_comm`, `natMul_self_nonneg`, `natMul_neg`, `natDiv_nan_iff`, `natDiv_mono_num`, `natDiv_anti_num`, `natDiv_den_pos`, `natDiv_den_neg`, `natMin_key`, `natMax_key` | a statement about Lean's logical model of `Float` (`Float.Model`): that compiled Rust, CUDA or Lean arithmetic equals the model is not proven; the operands are read with `Float.ofBits`, which maps every NaN pattern to one NaN; `natMin` and `natMax` restate `f64::min` and `f64::max` by hand, tied to Rust by the test fields `min_key` and `max_key` of `ieee_order_laws`; no theorem of `formal/core` is used, only its definitions; see Float laws: route |

### Interval soundness: model and hypotheses

`RcsrCore/FlatBound/Interval/` holds the base of the interval soundness proofs of the exact-bits book check. Values are bit patterns (`W`), the order is `Prim.key`, and `Contains v p` says that the row interval `v` describes the double `p`, NaN state included. No real numbers and no Mathlib.

Three kinds of hypothesis stand behind every later soundness theorem:

- 18 arithmetic laws, the fields of `ArithLaws` for the operations `+ - * /`, `f64::min` and `f64::max` in the structure `Ops`. They are assumptions about IEEE 754 round-to-nearest arithmetic. Each theorem that needs a law takes it as an argument. All 18 are theorems for Lean's `Float`: `nativeLaws : ArithLaws nativeOps` in `formal/float` (see Float laws: route), with `+ - * /` of Lean's `Float` read through `Float.ofBits` and `f64::min`, `f64::max` restated through the order key. The theorem is about Lean's logical model `Float.Model`; that the compiled Rust or CUDA arithmetic equals that model is not proven, so for the code the laws stay hypotheses. Evidence for the code: the Rust test `ieee_order_laws` (see Float laws: evidence).
- Libm hypotheses: `exp` and `tanh` enter the rules as function parameters `ivExp` and `ivTanh`, constrained by the structures `LibmPair`, `ExpRange` and `TanhRange` of `Libm.lean` (see Libm hypotheses of the row check).
- Hand-written models: `feq`, `flt`, `fle` (IEEE comparisons), `fneg` and `fabs` (sign-bit operations), the 9 constants of `Order.lean` (`PINF`, `NINF`, `ZERO`, `ONE`, `NEG_ONE`, `GUARD`, `NEG_GUARD`, `EXP_LIMIT` in the rules, `NAN` in the evaluator models) and the rule definitions of `Rules.lean` restate the Rust text by hand. The model is tied to `rows.rs` by the `row_rule` vectors and the `row_rules` span hashes. Evidence for the constants: `model_constants` in `ieee_order_laws` compares the bits of the literals `1e-12` and `700.0` (GUARD and EXP_LIMIT) and the order keys of 1.0, +inf and -0.0 with numbers typed into the test. The other constants have no test of their own, and no test reads the constants of `Order.lean` or compares them with the Rust literals; the `row_rule` replay of #1516 uses the eight rule constants through the rule definitions, and `NAN` is outside the replay.

The widening of `dn` and `up` is a parameter `u`; the tree theorem sets it to `CHECK_ULPS = 64`. No statement can see the sign of a zero, because both zeros have the key 0.

### Row rules: tie to the code

`rule(op, a, b, c)` in `rows.rs` holds the operator arms of `row_iv`, so the generator and the checker call the same function as the evaluator. Model `row_rule`, `sig=w,w,w,w,w,w,w,w,w,w,w,w->w,w,w`. One vector is one rule application:

| Field | Content |
|---|---|
| 1 | operator word (`CK_ADD = 2` to `CK_GREATER = 37`) |
| 2-4 | operand `a`: `lo` bits, `hi` bits, NaN state (0 no, 1 maybe, 2 certain) |
| 5-7 | operand `b`, ignored by one-operand rules |
| 8-10 | operand `c`, used by `if` only (`a` is the condition) |
| 11-12 | the two libm values the rule reads, in call order; 0 for a rule without a libm call |
| 13-15 | result: `lo`, `hi` (a zero of either sign is written as `+0.0`), NaN state |

What the replay checks: `runRule` runs the Lean rule definitions with `Ops` set to Lean's native `+ - * /` and the min and max helpers, and with the widening 64. Every result must equal the Rust result bit for bit, so it covers the guards, the widening, the clamps and the arithmetic around each libm call, and it checks that the native `Float` operations agree with Rust on the vectors.

What it does not check: the libm calls. Lean has no `exp` or `tanh`; the replay returns the vector fields 11 and 12 at the first and the other libm argument. A rule that does not call libm ignores them (`exp` above its guard). Other limits: the signs of zero results are not compared; the operands come from 28 endpoint values; the device copy is not run.

The directed rows are every one-operand rule on every endpoint as a point in each NaN state, and `div` on every divisor interval with ends in or next to the guard zone, for a point numerator and the full line. The golden file holds host libm values. A change of the host libm can make `golden_vectors_match_rust` fail; regenerate the file in that pull request, and the replay must still print 0 mismatches.

Hashes. The model `row_rules` in `formal/models.toml` has the 26 Rust functions as `modelled` spans, the 5 constants as `assumption` spans, and the 26 CUDA functions and 3 `#define` lines as `mirror` spans. When a hash changes, compare the new text with `Rules.lean` line by line and update the `sha256` and the Lean model together; a change of behaviour also regenerates `row_rule.vec`. A change of `exp_raw` changes the `logistic` and `gauss` vectors, and `Rules.lean` follows in the same pull request.

### Float laws: evidence

The 18 laws of `ArithLaws` are hypotheses of the P4 theorems. `nativeLaws` proves them for Lean's `Float.Model` (Float laws: route); for the compiled arithmetic of Rust and CUDA they are not proven. `rcsr-engine/tests/ieee_order_laws.rs` checks each one on the hardware arithmetic, one test per field with the same name. Each test runs the full directed grid of 29 values (all 1 to 4 operand tuples) and 1,000,000 random tuples from a fixed seed. `model_constants` checks the bits of two Rust literals and three order keys against typed numbers (see Interval soundness: model and hypotheses). `law_fields_have_tests` in `formal_sync.rs` fails when a field of `ArithLaws` has no test, a law test names no field, or a law test is marked `#[ignore]`. The test runs in the default round-to-nearest mode and must not be built with a fast-math flag; the crate has none. No law fixes the sign of a zero result or a NaN payload, and no law divides by a zero.

### Float laws: route

Decision A of #1502: FloatLib in the package `formal/float`. `nativeLaws : ArithLaws nativeOps` in `RcsrFloat/Laws.lean` proves all 18 fields of `ArithLaws`:

| Fields | Operation of `nativeOps` | Theorems |
|---|---|---|
| A1 to A3 | `natAdd a b = (Float.ofBits ⟨a⟩ + Float.ofBits ⟨b⟩).toBits.toBitVec` | `natAdd_nan_iff`, `natAdd_mono`, `natAdd_zero` |
| S1, S2 | `natSub`, Lean's `-` the same way; `natSub x y = natAdd x (fneg y)` (`natSub_eq_natAdd`) | `natSub_nan_iff`, `natSub_mono` |
| M1 to M6 | `natMul`, Lean's `*` | `natMul_nan_iff`, `natMul_mono_left`, `natMul_anti_left`, `natMul_comm`, `natMul_self_nonneg`, `natMul_neg` |
| D1 to D5 | `natDiv`, Lean's `/` | `natDiv_nan_iff`, `natDiv_mono_num`, `natDiv_anti_num`, `natDiv_den_pos`, `natDiv_den_neg` |
| X1, X2 | `natMin`, `natMax`: a NaN operand is ignored, else the operand with the smaller (larger) key, the left one on equal keys | `natMin_key`, `natMax_key` |

Proof shape: a bit pattern is read as a FloatLib word of `binary64`. The order key is FloatLib's `adjacencyRank` minus 2^63 (`rank_key`), so on non-NaN words the key order is the order of `toEReal` (`key_le_iff`). For non-NaN operands and a non-NaN result, the value of the result is `G` of the exact extended-real result (`toEReal_natAdd`, `toEReal_natMul`, `toEReal_natDiv`), and `G` is monotone (`G_mono`). `G` covers overflow: a result is the nearest-even rounding of the exact value while that rounding is at most the largest finite value, else the infinity of its sign (`toEReal_round` for sums and products, `toEReal_div_finite` for quotients).

Limits of the result:

- The theorem is about Lean's logical model of `Float` (`Float.Model`). That compiled Rust, CUDA or Lean arithmetic equals the model is not proven; for the code the laws stay hypotheses with the evidence above.
- The operands are read with `Float.ofBits`, which maps every NaN pattern to one NaN, and every NaN result of `Float.Model` is the canonical NaN. No law states a NaN payload or the sign of a zero result.
- `natMin` and `natMax` restate `f64::min` and `f64::max` through the key by hand; the tie to Rust is the test fields `min_key` and `max_key`. `nativeOps` of `formal/core/Check.lean` (the replay of the row rules) has the same `+ - * /` but defines min and max through `Float.isNaN` and the comparison of Lean's `Float`; that definition is not covered by `nativeLaws`.
- Only definitions of `formal/core` are used (`Prim.lean`, `Order.lean`, `Laws.lean`), no theorem: core theorems proven with `bv_decide` fall outside the allow-list of `formal/float`.
- FloatLib's public bridges `IEEE754.Native.AddSub` and `IEEE754.Native.MulDiv` raise the import closure to 417 FloatLib modules. `RcsrFloat/Adapted.lean` restates the steps the laws need on the modules below them (from `add_eq_ofModel_add_of_isFinite`, `toModel_neg`, `mul_eq_ofModel_mul_of_isFinite` and the overflow lemmas behind `div_eq_ofModel_div_of_isFinite`), under the FloatLib MIT notice. The closure of `RcsrFloat` is 293 FloatLib modules.

FloatLib: `github.com/lean-dojo/FloatLib`, revision `7835e85cafd3cc9af7ebfe194fa36c51f5e7a97c`, MIT licence, 1,833 Lean files and 389,410 lines under `FloatLib/` and `FloatLib.lean`, Lean `v4.36.0`. `lakefile.toml` needs the full 40-digit revision: Lake 5.0.0 does not resolve the short form. `lake-manifest.json` has one Mathlib revision, `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`; all 9 package revisions equal those of `formal/math`.

Mutations: `natMul_nan_iff` without the disjunct `key x = 0 ∧ (key y = TOPi ∨ key y = -TOPi)`, and `natDiv_mono_num` with `0 ≤ key y` in place of `0 < key y`, each make `lake build --wfail` exit 1, and the kernel refutes both statements (`+0.0 * +inf` is NaN; `-1.0 / -0.0` is `+inf` and `1.0 / -0.0` is `-inf`, and `-0.0` has key 0). The same two changes in the fields of `ArithLaws` make the build of `nativeLaws` exit 1.

Build and audit: see Mathlib package.

### Libm hypotheses of the row check

The soundness of `exp`, `tanh`, `logistic` and `gauss` in `Libm.lean` rests on 9 hypothesis fields about closed or unverified library code. None of them is proven: glibc and the CUDA libm publish tested error figures, not proven bounds. Each field is an assumption; the evidence column names the issue or test that measures it. `LibmPair ivf cpuf U` relates the function at the interval endpoints (`ivf`: the device libm on the device, the host libm in the mirror, where the pair is `LibmPair f f U`) and the function of the CPU evaluator (`cpuf`, glibc), with a defect of `U` steps of the order key. The theorems take `U = u.toInt` for the widening `u` of `dn` and `up`.

| Field | Statement | Evidence |
|---|---|---|
| `LibmPair.nan_cpu` | the CPU function is NaN exactly on NaN | host unit test of the range points in #1501, #1478 |
| `LibmPair.num_iv` | the endpoint function gives a number on a number | #1488 |
| `LibmPair.lo` | for `key l <= key x`: `key (ivf l) <= key (cpuf x) + U` | #1477 (host), #1488 (device), with the condition `E_c + E_d + max(E_c, E_d) <= U` of epic #1472, corrected statement 13 |
| `LibmPair.hi` | for `key x <= key h`: `key (cpuf x) <= key (ivf h) + U` | the same as `lo` |
| `LibmPair.ovf` | where the endpoint function gives `+inf` at `l`, the CPU function gives `+inf` at every `x` with `key l <= key x` | #1501 (overflow point) |
| `LibmPair.no_neg_inf` | the endpoint function never gives `-inf` | #1488 |
| `ExpRange.nonneg` | `0 <= key (cpuExp x)` for a non-NaN `x` | #1501 (the clamp ranges); `libm_stays_inside_the_clamps` does not check it |
| `ExpRange.le_one` | `key (cpuExp x) <= key 1.0` for a non-NaN `x <= 0` | host test `libm_stays_inside_the_clamps` in `rcsr-engine/src/flat_bound.rs` (a grid on `[-200, 0]`), extended by #1501 |
| `TanhRange.bound` | `key (-1.0) <= key (cpuTanh x) <= key 1.0` for a non-NaN `x` | the same as `le_one` (a grid on `[-200, 200]`) |

`lo` and `hi` are cross-monotonicity defects: weaker than "both functions are monotone and within `E` ulps of the true value". That ulp error bounds `E_c`, `E_d` with `E_c + E_d + max(E_c, E_d) <= U` imply them is not proven here; that proof needs real numbers and Mathlib (`formal/math`, #1500). `ovf` is used by `dn_le_value`, so formally by all four rules, because `ulps_step` leaves `+inf` in place; an infinite endpoint value is reachable only in `logistic`, since the argument of `exp` is at most 700 in `exp`, at most 0 in `gauss`, and `tanh` is bounded.

### What the tree theorem does not say

- It is a theorem about the Lean model of the rules. The tie to `rows.rs` is the vector replay and the span hashes of #1516; the tie to `check_rows.h` is the `mirror` span hash and the device tests of #1051.
- It assumes the 18 arithmetic laws (evidence: the Rust test `ieee_order_laws`, #1505; `nativeLaws` proves them for Lean's `Float.Model`, not for the compiled code) and the libm hypotheses (evidence: #1477, #1488, #1501).
- It assumes IEEE arithmetic on the CPU side: no flush-to-zero worker (#1503).
- It does not cover the encoder, the stack machine, the thresholds or the settle rule.

### Book check: classify and the interface to P4

`classify(v, t)` in `rcsr-engine/src/flat_bound/rows.rs` decides a row from its interval: `Enter`, `Stay`, `Neither`, `Nonfinite` or `Undecided`. A decided row never sees its CPU value again: its plane bits go straight into the fitness. `classify_sound` in `RcsrCore/FlatBound/Classify.lean` says: if the interval contains the CPU value and the row is decided, the decision is the class of the CPU value (`class_of_value`). `classify_sound` needs `WF` (no NaN endpoint) and `stay <= enter` besides `Contains`. Without `WF` the key order says nothing about `v.lo > enter` on a NaN endpoint. Without the order the theorem is false: `classify_unsound_without_order` is the counterexample as a checked theorem (the interval `[-1, 5]` contains 5; with `enter = 0`, `stay = 10` `classify` says `neither` and the class of 5 is `enter`). `next_class_counterexample` shows that without the order the class does not determine the transition of the band automaton.

The carrier is the class `FloatOrd`; the bits instance serves the vectors and the counterexamples. Project P3 (the book check) does not prove that the intervals contain the CPU value: that is project P4 (the interval rules). P3 states what it needs as three `Prop` structures. Each theorem that uses one takes it as an argument, so every statement shows what it rests on.

| Structure | Says | Who delivers the instance |
|---|---|---|
| `ThrOk t` | `enter` and `stay` are finite and `key stay <= key enter` | `thresholdsNew_ok` in `Classify.lean`, from `ThrLaws` |
| `ThrLaws A zero` | for the addition and subtraction `A`: `band >= 0` and finite results give `thr - band <= thr + band`; adding or subtracting a zero band keeps the key | P4, not delivered: `ordered` follows from `sub_mono` and `add_mono` of `ArithLaws` (both against `thr ± 0`), `add_zero` from `ArithLaws.add_zero` and `add_mono` (for `-0.0`); `sub_zero` needs a law that `ArithLaws` does not have (`key (sub x ZERO) = key x`) |
| `RowsSound n iv val` | for every row `r < n`: `Contains (iv r) (val r)` and `WF (iv r)` | P4, not delivered: `mirror_sound` (host mirror) and `device_sound` (device) in `Interval/Tree.lean` give `Contains` and `WF` per row for the interval of a tree; that `row_iv` computes that interval is the stack machine (P5 of epic #1472) |

`Contains` and `WF` of `Classify.lean` are the definitions of `RcsrCore/FlatBound/Interval/` with the carrier as a class parameter. At the instance `instFloatOrdW` they unfold to the same expressions (`Prim.isNaN`, `Prim.key`). The bridge between the two `RowIv` structures is not written.

The projections of `ThrOk`, `ThrLaws` and `RowsSound` are lines of `formal/THEOREMS.txt`, because a field of a `Prop` structure is a theorem-kind constant. They are hypotheses, not proven facts: read them as "assumed where the structure is an argument".

Vectors. `thresholds_new` (`sig=w,w->w,w,w`): `threshold`, `band` to `ok` (0 or 1), `enter`, `stay` (zeros when refused). `classify` (`sig=w,w,w,w,w->w`): `lo`, `hi`, `nan` (0 no, 1 maybe, 2 certain), `enter`, `stay` to the class code. `class_of_value` (`sig=w,w,w->w`): `p`, `enter`, `stay` to the class code. Class codes: 0 `Nonfinite`, 1 `Enter`, 2 `Stay`, 3 `Neither`, 4 `Undecided`. The directed rows of `classify` (3,042) are 13 endpoint values squared (both infinities, `MAX`, `MIN`, both zeros, a subnormal, values around the thresholds, a NaN), the three NaN states and six threshold pairs: equal, ordered, reversed, the two zeros, the extremes, a NaN `enter`. Reversed and NaN thresholds are there on purpose: the models must equal the functions outside `ThrOk` too.

Hashes. The model `thresholds_new` has `Thresholds::new` as its `modelled` span. The model `classify` has `classify` as its `modelled` span and `RowClass`, `FULL` and the three `NAN_*` constants as `mirror` spans. The model `class_of_value` has `class_of_value` as its `modelled` span.

### Book check: settle_slot

`settle_slot` in `rcsr-engine/src/flat_bound/rows.rs` classifies every row of a slot from its interval, lists the undecided rows and resolves each listed row with the CPU value. It returns `Inf` (the slot scores `+inf`), `Settled` (two bit planes `enter` and `stay` that replace the prediction vector) or `Unsettled` (more than `SLOT_UNDECIDED_CAP` undecided rows: the full CPU pass). `settleSlot` in `RcsrCore/FlatBound/Settle.lean` follows the two loops; an early exit is a flag that makes the remaining steps do nothing. The class of each row enters as two functions: `cls r` (the class of the interval of row `r`) and `cov r` (the class of the CPU value of row `r`).

`settle_planes_cpu`: if `RowsSound n iv val` holds (every interval contains its CPU value and has no NaN endpoint) and `ThrOk t` holds (both thresholds finite, `key t.stay <= key t.enter`), then in a settled slot every row `r < n` has a finite CPU value, bit `r` of `enter` is set exactly when the CPU class of row `r` is `enter`, and bit `r` of `stay` exactly when it is `enter` or `stay`. `settle_inf_cpu`: under the same hypotheses an `Inf` slot has a row whose CPU value is not finite. `settle_shape` holds in every state: both planes have `nWords n` words, `enter` implies `stay`, and no bit at or past row `n` is set. `settle_cap_boundary`: exactly `cap` undecided rows still settle.

Vectors. `settle_slot` (`sig=w,w,w,[w],[w],[w],[w]->w,[w],[w],[w],w`): `n`, `enter`, `stay` (threshold bits), then four lists of length `n`: `lo`, `hi` and NaN state of the interval of each row, and the value the patch reads for each row; outputs: the state (0 `Inf`, 1 `Settled`, 2 `Unsettled`), the `enter` plane and the `stay` plane (one 32-bit word per list entry, zero-extended), the undecided rows and `patched_nonfinite`. The generator calls the real `compile_check_program`, `row_iv` and `settle_slot` on the program `exp(x0)` with the thresholds `(e^1, e^0.5)`; a column value of 1 or 0.5 makes the widened interval straddle a threshold, so the row is undecided. The directed lines are the row counts 0, 1, 31, 32, 33, 64 and 65, each with only decided rows, with undecided rows patched finite and, from 5 rows on, with one NaN patch value. From `count >= 50000` on the file also holds slots of 4,096, 4,097 and 8,193 rows that are all or half undecided, so the cap is checked by the bulk flow only.

Hashes. The model `settle_slot` has `settle_slot`, `classify` and `class_of_value` as `modelled` spans, `row_iv` as an `assumption` span (`RowsSound` is the hypothesis about its intervals) and `SLOT_UNDECIDED_CAP`, `SlotState` and `SlotPlanes` as `mirror` spans.

### Book check: the reductions of FitnessBook

`FitnessBook::totals`, `block_totals` and `band_pass` in `rcsr-engine/src/trading.rs` reduce a prediction vector to `FitnessTotals`: `gross`, `flips`, `exits`, `long_rows` and `nonfinite`, for the whole book or per time block. The three loops share one shape: segments of `FITNESS_SEGMENT_ROWS` rows; the excess of a long row goes to lane `(row - segment start) % 32` of its block; at the segment end the 32 lanes fold by halving and the result goes to warp `segment % 8`; at the end the 8 warps fold by halving. `pass` in `RcsrCore/Trading/Book.lean` is that shape once, with the row decision as a parameter (`Decider`): the plain rule (`is_finite() && p > threshold`) or the band automaton `nextThr`. `gross` has a type parameter with its zero and addition (`GOps`), so the theorems hold for every addition; the lane and warp trees are kept as they are, because float addition is not associative.

`bandPass_factors`: two prediction vectors with the same three bits `obs3` (finite; finite and above `threshold + band`; finite and above `threshold - band`) on every row give the same list of totals, `gross` bit for bit, for every addition and without a hypothesis on the thresholds. That is why the two bit planes of a settled slot (see Book check: settle_slot), whose rows are all finite, give the same totals as its prediction vector. `totals_eq_bandPass` and `blockTotals_eq_bandPass`: the plain loops equal the band loop at the book's band; the step from `band == 0.0` and `min_hold == 1` to the plain rule (`plain_eq_band`) assumes `ThrLaws` and a non-NaN threshold. `pass_nonfinite`: when every row's block is below the block count, a row with a non-finite prediction sets `nonfinite` in at least one entry of the returned totals.

Scope: a book without regime mask and position layer (`force_flat` returns the prediction unchanged) and with the band in score units (`resolve_band` returns the band). The theorems say nothing about masked, layered or sd-unit books. #1080 plans that `check_begin` sends only books of this scope to the device check.

Vectors. `book_totals`, `book_block_totals` and `book_band_pass` (`sig=w,w,w,w,w,[w],[w],[w],[w]->[w],[w],[w],[w],[w]`): `threshold`, `band` (bits), `min_hold`, `per_block` (0 or 1), `blocks`, then four lists of length `n`: `excess` (bits), `flags`, `block_of` and the prediction (bits); outputs, one entry per returned `FitnessTotals`: `gross` (bits, a NaN as `0x7ff8000000000000`), `flips`, `exits`, `long_rows` and `nonfinite`. For `book_totals` and `book_block_totals` the band field is the book's band; for `book_band_pass` the band and `per_block` are the arguments of `band_pass`, another band than the book's in about 3 lines in 8. The generator builds a real book with `FitnessBook::with_blocks` from seeded synthetic returns (one to three groups, one to four blocks, 900-second steps, `cost_bps = 2`) and reads `excess()`, `flags()` and `block_of()` back; a draw whose hindsight bound is not positive is refused by the constructor and drawn again. Predictions lie on the thresholds, one step next to them and around them; in the directed lines of the pair `(0.25, 1)` and in a quarter of the random lines, one row in 16 on average is NaN or infinite. The directed lines are the row counts 1, 2, 31, 32, 33 and 40, each with the `(band, min_hold)` pairs `(0, 1)`, `(0, 12)`, `(0.001, 8)` and `(0.25, 1)`. From `count >= 50000` on a file also holds, for each of the pairs `(0, 1)`, `(0, 12)` and `(0.001, 8)`, books of 8,191, 8,192 and 8,193 rows (the segment edges), 41,060 rows (six segments) and three of 70,000 rows (nine segments, so the warp index wraps), with 8 groups and 8 blocks (21 lines), so the segment size and the warp count are checked by the bulk flow only.

Hashes. Each book model has its function and `band_pass_forced` (with `band_pass` for `book_band_pass`), `force_flat`, `blocks`, `block_of` and `BandParams::next` as `modelled` spans, `is_plain` and `resolve_band` too for `book_totals` and `book_block_totals`; `check_len` as an `assumption` span; and `TradingRows::FIRST`, `TradingRows::LAST`, `FITNESS_SEGMENT_ROWS`, `FITNESS_LANES`, `FITNESS_WARPS`, `FITNESS_MASK_OFF`, `DEFAULT_SEGMENT_ROWS`, `PNL_LANES` and `BandState` as `mirror` spans. `force_flat` and `resolve_band` are modelled on the branch without mask, layer and sd units only, so a change of the other branches fails the hash.

### Device mirrors

A CUDA copy of a modelled function is never modelled alone. Its text is a `mirror` span of the model of the Rust function, so a text change fails `manifest_spans_match_sources`.

- A copy with a different structure gets a second Lean definition that follows the C text line by line, and one theorem `<c name>_eq_host` that states equality with the host definition for every input (`device_eq_host` for `rc_ulps`).
- A line-by-line copy has only the `mirror` hash.

The compiled device code is not proven. The ties are the `mirror` hash, the `_eq_host` theorem and the device tests under the sanitizer-first rule.

## Assumptions

`sval` in `RcsrCore/FloatOrder.lean` is the value of a finite binary64 pattern times 2^1074, the integer `(-1)^s * m * 2^(e + 1074)`, so that every finite double has an integer `sval`. That is the definition of the format, read from the standard, not a theorem. It is the only step based on reading between the order keys of the models and the values of doubles. With it, `key_lt_iff_sval_lt` gives the value order, and `step_iter_next_up` and `step_iter_next_down` turn a step of `n` into `n` neighbours (`next_up`, `next_down`) for `n <= 64`.
