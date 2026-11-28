# Formal verification

## What this is

Lean 4 models of single Rust functions, with machine-checked theorems. A model is written by hand. The proofs are about the model, not about the Rust code.

## Layout

```
formal/
  .gitignore          ignores .lake/
  README.md           build commands
  THEOREMS.txt        theorem inventory
  THEOREMS.math.txt   theorem inventory of the math package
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
    RcsrCore/FloatOrder.lean  order key against the value order of doubles
    RcsrCore/FlatBound/Interval/Order.lean  NanSt, RowIv, comparisons, constants, step laws of ulps_step
    RcsrCore/FlatBound/Interval/Laws.lean  Ops and the structure ArithLaws of arithmetic hypotheses
    RcsrCore/FlatBound/Interval/Rules.lean  model of the row rules of flat_bound/rows.rs
    RcsrCore/FlatBound/Interval/Basic.lean  point, nanRow, full row, NaN-state joins
    Audit.lean        trust audit program
    Check.lean        rcsr_model_check, replays vector files against the models
  math/               Lake package rcsr_math, depends on Mathlib and on core by path
    lean-toolchain    same release as core
    lakefile.toml
    lake-manifest.json  tracked, pins every package by commit
    RcsrMath.lean     root module, imports every module
    RcsrMath/Basic.lean  link check of the two dependencies
    Audit.lean        trust audit program, namespace Rcsr.Math
```

## Trust base

A theorem under the namespace `Rcsr` may depend only on:

- `propext`, `Classical.choice`, `Quot.sound`
- names of the form `<declaration>._native.bv_decide.ax_<n>_<m>`, one per use of `bv_decide`

`bv_decide` trusts an LRAT certificate checked by a verified checker that runs as compiled code. Assumptions of a proof are hypotheses or structure fields, never declared facts.

## Source rules

- Refused words in `formal/**/*.lean`, comments included: `sorry`, `axiom`, `native_decide`, `implemented_by`, `extern`, `unsafe`, `csimp`, `opaque`. Check with `grep -w`.
- `bv_decide` appears only in the macro `rcsr_bv` of `Prim.lean` (timeout 600 s) and in `Audit.lean`. Every proof calls `rcsr_bv`.
- Models that feed the SAT tactic use `bif` or Boolean operators, not nested `if` on a `Bool` used as a `Prop`.
- One module per Rust module. `RcsrCore.lean` imports every module; an unimported file is neither built nor audited.
- Each module starts with a doc comment that has a `Limits` paragraph.
- Names: `Rcsr.<Module>`, lower camel case functions.

## Theorem inventory

`formal/THEOREMS.txt` is the exact stdout of the audit: one line `<full name> <kernel|bv_decide>` per theorem, sorted. A deleted or weakened theorem changes the file. Regenerate with the audit command below and commit the result.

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
- `sig` lists the field kinds, inputs before `->`, outputs after, separated by commas. `cmp_error` is `sig=w,w->w`.
- A list field `[w]` is the token `[`, the words, the token `]`. The checker does not accept list fields yet.
- Fields are separated by one space. The last line `end <n>` makes a cut-off file an error.

Two flows share one generator:

- Golden. `formal/vectors/golden/<model>.vec` is tracked. The test `golden_vectors_match_rust` regenerates it in memory and compares bytes. The checker replays the same file.
- Bulk. `rcsr-formal-vectors --bulk <dir> --count <n> --seed <s>` writes `<n>` vectors per model to a scratch directory. Nothing is tracked. The checker replays the files.

`F64.add` and `F64.sub` (`formal/core/RcsrCore/F64.lean`) are executable definitions of the Rust operators `a + b` and `a - b` on `f64`, on bit patterns. They have no theorems. The vector models `f64_add` and `f64_sub` tie them to the hardware, and the models of project P3 take the addition as a parameter. Rust does not fix the sign or payload of a NaN result, so the generator writes every NaN result as `0x7ff8000000000000` and the Lean model returns that pattern.

Directed set. Every file starts with directed rows, so a bulk file holds them too. For a float input: both zeros, both smallest subnormals, the largest subnormal, the smallest normal, plus and minus 1, plus and minus `MAX`, both infinities, a signalling NaN, a quiet NaN, a quiet NaN with payload and the all-ones pattern, each with both signs, and the 64 bit-pattern neighbours of zero and of `+inf` on each side. The rest of a file is random rows from SplitMix64 with a fixed seed, biased toward the directed set and toward one-bit differences.

```sh
cd rcsr-engine
cargo run --release --bin rcsr-formal-vectors -- --golden ../formal/vectors/golden
cargo run --release --bin rcsr-formal-vectors -- --bulk "$T" --count 100000 --seed 7
cd ../formal/core
lake build --wfail
.lake/build/bin/rcsr_model_check ../vectors/golden/cmp_error.vec "$T/cmp_error.vec"
```

`rcsr-formal-vectors` exit codes: 0 written, 1 a file could not be written, 2 usage or a count below the directed set. `rcsr_model_check` prints `<model>: <n> vectors, <m> mismatches` per file and the first 5 mismatching lines on stderr. Exit 0 when every file parses, has the signature of its model, has the right `end` count and every line is reproduced; 1 otherwise; 2 without arguments.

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

Shared packages: each worktree would otherwise hold its own 7.4 GB copy of `.lake/packages`. The machine key `LEAN_PACKAGES` (override `RCSR_LEAN_PACKAGES`) names a directory on the large volume. The packages of one manifest live in `<LEAN_PACKAGES>/<first 16 hex digits of sha256 of formal/math/lake-manifest.json>/packages/`; the cache key is the manifest hash, not the Mathlib tag, because the manifest pins the 8 other packages too. A manifest change gives a new directory; the old one stays until removed by hand.

`verksted/_tools/formal-packages.sh <worktree>` links `formal/math/.lake/packages` to the shared directory. If the shared directory is missing and `.lake/packages` is a real directory (after the network steps), it moves that directory there and links it. If neither exists it prints the two commands and exits 3. A link to another hash is replaced. It never deletes a shared directory.

Lake writes a few small files into the shared packages on a build (`.git/index` of each package, `.hash` files). Builds of one shared directory are serialised with `flock` on `build.lock` next to `packages`. A build by hand uses the same lock:

```sh
cd formal/math
flock "$(readlink -f .lake/packages)/../build.lock" lake build
```

`lake build` runs without `--wfail`. Lake prints one warning for a plain file that imports Mathlib, which is designed for use with the module system. Making the file a `module` fails because `RcsrCore.Prim` is not one. The check that replaces `--wfail`: the build exits 0 and `grep 'warning:' <output> | grep -v 'which is designed for use with the module system'` prints nothing. Every Lean warning has a line and column after the file name, so the filter never hides one.

The audit is `lake env lean --run Audit.lean` in `formal/math`. It lists theorems under `Rcsr.Math` only, and its output equals `formal/THEOREMS.math.txt`. The allow-list is the one of `core`; Mathlib theorems use the three standard names.

## Toolchain

`formal/core/lean-toolchain` pins `leanprover/lean4:v4.36.0`; `formal/math/lean-toolchain` is identical. elan installs it. A toolchain change is its own issue, re-runs every proof and updates `formal/math/lake-manifest.json` (a new Mathlib release and a new shared packages directory).

## Gate

`verksted/_tools/formal.sh <worktree> <tag>` runs every Lean-side check once on an integration tip. Stage `03_full_gate` calls it after `gate.sh`. A pull request runs only the Rust lint `formal_sync`; it needs no Lean.

Steps, in order. Every step runs even when an earlier one failed, except that `math-packages` exits 3 at once when no shared packages exist.

| Step | Check |
|---|---|
| toolchain | `formal/core/lean-toolchain` and `formal/math/lean-toolchain` (when present) are identical |
| source-rules | no refused word; `bv_decide` only in the macro of `Prim.lean` and in the two `Audit.lean` files; every file under `formal/core/RcsrCore/` is imported by `RcsrCore.lean`, every file under `formal/math/RcsrMath/` by `RcsrMath.lean` |
| build | `lake build --wfail` |
| audit | `lake env lean --run Audit.lean` exits 0 |
| inventory | the audit output equals `formal/THEOREMS.txt` |
| replay | `lake env leanchecker <module>`, one call per module, no retry |
| golden | `rcsr_model_check formal/vectors/golden/*.vec` |
| bulk | `rcsr-formal-vectors --bulk` from the release build of the tested tree, 100,000 vectors per model, seeded by the first 15 hex digits of HEAD, then `rcsr_model_check` |
| math-packages | runs only when `formal/math/lakefile.toml` exists: `formal-packages.sh` links the shared packages; exit 3 of it is exit 3 of the gate |
| math-build | `lake build` in `formal/math` under `flock`; fails on a nonzero exit, a `Built Mathlib.` line or a warning other than the one allowed Lake line |
| math-audit | `lake env lean --run Audit.lean` in `formal/math` exits 0 |
| math-inventory | the math audit output equals `formal/THEOREMS.math.txt` |
| math-replay | `lake env leanchecker <module>` for each module under `formal/math/RcsrMath/`, no retry |

Lean and cargo commands run through the build slot. The script prints `<step>: ok` or `<step>: FAILED (rc=<n>)` per step, then

```
formal: theorems=<n> bv_decide=<n> vectors=<n> mismatches=<n> lean=<release> mathlib=<revision or none>
tested: <sha>
```

It writes `<tag>-formal.log`, `<tag>-formal-theorems.txt` and, with `formal/math`, `<tag>-formal-theorems-math.txt` and `<tag>-formal-math-build.txt` to the gates directory. `mathlib=` is the first 12 hex digits of the Mathlib revision in `formal/math/lake-manifest.json`; `theorems` and `bv_decide` count both inventories. The script fails when `mismatches` is not 0, when no theorem is listed or when no vector was replayed.

Exit codes: 0 every step passed; 1 a step failed; 2 usage; 3 the Lean toolchain is missing (no `ELAN_BIN`, no `lake` or `elan` there, or the release is not installed) or the math package has no shared packages.

The machine key `ELAN_BIN` in the local `machine.md` names the directory that holds `lake` and `elan`; `RCSR_ELAN_BIN` overrides it. The key `LEAN_PACKAGES` names the shared packages directory of the math package. There is no skip mode: a machine without the toolchain fails the gate with exit 3.

## What is proven

| Rust function | Lean module | Theorems | Limit |
|---|---|---|---|
| `cmp_error`, `class` in `rcsr-engine/src/error_order.rs` | `RcsrCore/ErrorOrder.lean` | `le_refl`, `le_total`, `le_trans`, `lt_trans`, `eqv_symm`, `eqv_trans`, `lt_eqv_congr`, `eqv_lt_congr`, `trichotomy`, `cmpError_swap`, `cmpError_eq_iff`, `neg_inf_least`, `nan_greatest`, `signed_zeros_equal` | the model is flattened by hand |
| row-check bit planes: `settle_slot` in `rcsr-engine/src/flat_bound/rows.rs`, `CheckRows::settle` in `rcsr-engine/src/check_rows_gpu.rs`, `check_rows_kernel` in `rcsr-engine/src/cuda/check_rows.h` | `RcsrCore/FlatBound/Planes.lean` | `setbit_test`, `row_split`, `word_in_bounds`, `lane_lt`, `row_inj`, `int_words_no_overflow`, `shift_mask_nat`, `word_lt`, `bitAt_zeros`, `getD_setRow_same`, `getD_setRow_other`, `bitAt_setRow`, `bitAt_of_size_le`, `bitAt_setRows`, `setRows_cons`, `setRows_nil`, `size_setRow`, `size_setRows`, `size_zeros` | out-of-bounds `setRow` is a no-op in the model and a panic in Rust; every theorem that uses it carries the bound as a hypothesis |
| front comparators: `Archive::canonicalize`, `Archive::hash`, `Archive::prune`, `Archive::sorted` in `rcsr-engine/src/pareto.rs`, `canonical_front` in `rcsr-engine/src/search.rs`, `QdCell::insert`, `QdCell::best` in `rcsr-engine/src/qd.rs`, `canonical_order` of #1465 | `RcsrCore/Pareto/Order.lean` | `sortLe_total`, `sortLe_trans`, `sortLe_antisymm_iff`, `canonLe_antisymm`, `eqv_iff_bits`, `mergeSort_eq_of_perm` | `total_cmp` and the `then` chain are restated by hand; the tie to the code is the vector check of the functions that sort |
| `Archive::canonicalize`, `Archive::hash` in `rcsr-engine/src/pareto.rs` (binding at `ad228547`: comparator `sortLe`, three keys; index rule `trimIdx`, `k * n / cap`) | `RcsrCore/Pareto/Canonical.lean` | `canonicalizeBy_perm_of_noTie`, `archiveHashBy_perm_of_noTie`, `canonicalizeBy_sortLe_perm_quot`, `canonicalizeBy_canonLe_perm`, `archiveHashBy_canonLe_perm`, `zero_tie_bits_differ`, `zero_tie_hash_differs`, `zero_tie_hash_blind_before_canonicalize`, `zero_tie_closed_by_canonLe` | the tree is not modelled; `sort_by` is `List.mergeSort`; that two runs hold the same member multiset is not stated |
| `Archive::try_insert_view`, `Archive::prune`, `Archive::admits` in `rcsr-engine/src/pareto.rs` | `RcsrCore/Pareto/Insert.lean` | `tryInsertBy_antichain`, `tryInsertBy_length`, `tryInsertBy_subset`, `tryInsertBy_finite`, `tryInsertBy_of_not_admits` | binding: `rejectNonFinite` (the NaN-cost guard of #1466 is not on the base), `pruneLe` order; dominance and the duplicate test are parameters; arrival-order dependence is by design and not excluded |
| `QdCell::insert` (entry list), equal-cost branch of `QdCell::dominates` in `rcsr-engine/src/qd.rs` | `RcsrCore/Qd/Cell.lean` | `cellInsertBy_antichain`, `cellInsertBy_length`, `cellInsertBy_subset`, `cellDom_equal_cost_total`, `cellShrink_length`, `cellShrink_subset` | the returned `bool` is not modelled (#1464); no order independence; the tolerance comparison is a parameter; `QdArchive::recenter` is not modelled and does not keep the cell antichain (#1580) |
| `reaches`, `interval_reaches`, `inside`, `IntervalSplit::new`, `IntervalSplit::role`, `IntervalSplit::effective`, `window_in_sample` in `rcsr-engine/src/intervals.rs` | `RcsrCore/Intervals.lean`, `RcsrCore/Intervals/Effective.lean`, `RcsrCore/Intervals/Trim.lean`, `RcsrCore/Intervals/Bounds.lean` | `role_no_leak`, `role_train_clear_of_validation`, `mem_effective_train`, `mem_effective_validation`, `inside_iff_mem`, `intervalReaches_sound`, `intervalReaches_complete`, `effective_inside_iff_role`, `effective_chain`, `effective_roles_disjoint`, `effective_clear_of_test`, `wellFormed_of_table_check`, `trim_wellformed`, `effective_idempotent`, `role_trim_invariant`, `reachesWide_exact`, `reachesWrap_refines`, `reachesWrap_wraps`, `intervalReachesWide_exact`, `intervalReachesWrap_refines`, `zoneStartSat_refines`, `zoneStartSat_clamp`, `zoneEndSat_refines`, `zoneEndSat_clamp`, `maxSeconds_le` | model on unbounded integers; `inside` only on lists sorted by start; the `i64` forms (plain, wide `i128`, saturating) are proven against the integer model for a bound `B <= 2^61`, instance `MAX_SECONDS` (`2^40`); `reachesWrap_wraps` is the counterexample that motivated #1467; one theorem per expression, no composed theorem for a whole function on `i64`; not tied to the Rust text before #1512; `WellFormed` is three conditions: each of the three lists is a chain (every interval ends at or before the start of every later one, none is empty), no stamp is in both a training and a validation interval, and purge and embargo are not negative; a split that is not built by `parse_table` is not proven well-formed here; trim invariance (`effective_idempotent`, `role_trim_invariant`, `trim_wellformed`): same purge and embargo in both trims; the split before the trim must be well-formed |
| `floor_day`, `ceil_day`, `hole`, `subtract`, `usable`, `slice`, group bounds of `calendar_groups` in `rcsr-engine/src/cpcv.rs` | `RcsrCore/Cpcv.lean` | `hole_covers_reach`, `usable_clear_of_locked`, `usable_chain`, `mem_slice`, `slice_disjoint`, `slice_cover`, `groupBound_mono` | interval functions only; `generate`, the partition into `n` groups and the combinatorics are not proven; model on unbounded integers; not tied to the Rust text before #1512 |
| `Lockbox::check`, `contains`, `reaches`, `first_reaching`, `Guard::check`, `Guard::check_times`, `Declared::check_times` in `rcsr-engine/src/lockbox.rs` | `RcsrCore/Lockbox.lean` | `check_no_row_inside`, `guard_checkTimes_ok_iff`, `declared_checkTimes_ok_iff`, `reaches_iff_firstReaching`, `guard_open` | armed guards only; the construction of guards and the call sites are not proven; model on unbounded integers |
| `pareto_fronts`, `nan_low` in `rcsr-engine/src/trials_table.rs` | `RcsrCore/TrialsTable/Fronts.lean` | `paretoFrontsK_total`, `paretoFrontsK_first`, `paretoFrontsK_equal_rows`, `rowDom_lex` | values are read through the order key (`key_lt_iff_sval_lt` ties the key to the value order of doubles); fronts after the first are characterised only by the loop; no permutation law |
| `afp::dominates`, `afp::fronts` in `rcsr-engine/src/afp.rs` | `RcsrCore/Afp.lean` | `Dom_irrefl`, `Dom_trans`, `Dom_asymm`, `Dom_equal_points`, `edge_iff` | the loop theorems are in #1528; `crowding`, `survivors` and `tournament` are not modelled; the caller maps a NaN error to `+inf` (assumption span `afp_points`) |
| `ulps_step` in `rcsr-engine/src/flat_bound/rows.rs`, its device copy `rc_ulps` in `rcsr-engine/src/cuda/check_rows.h` | `RcsrCore/FlatBound/Rows.lean` | `inf_fixed`, `not_nan`, `key_spec`, `key_int_raw`, `key_int`, `key_bounds`, `mono`, `strict_up`, `strict_down`, `device_eq_host`, `rc_add_no_overflow`, `step_one_next_up`, `step_minus_one_next_down`, `compose_up`, `zero_step`, `step_keeps_non_nan`, `step_one_key`, `step_minus_one_key`, `step_up_not_neg_inf`, `step_down_not_pos_inf`, `succ_step`, `pred_step`, `ofNat_toInt`, `step_iter_next_up`, `step_iter_next_down` | all 2^64 inputs and every `i64` step; `ulps_step(-0.0, 0)` is `+0.0` and the smallest negative subnormal steps up to `+0.0` where `next_up` gives `-0.0` (`zero_step`, `step_one_next_up`): no proof may assume that `ulps_step` keeps the sign of a zero; `rc_ulps` is modelled as source text, not as compiled code; the Rust function is tied to the model by vectors and the span hash; `step_iter_next_up` and `step_iter_next_down` hold for a finite start and `n <= 64` and compare keys, so a zero may differ in sign; `succ_step` and `pred_step` hold up to 2^62 steps |
| order key of a double (`Prim.key`) | `RcsrCore/FloatOrder.lean` | `mag_strictMono`, `mag_lt_iff`, `mag_zero`, `magBits_lt`, `key_eq`, `key_lt_iff_sval_lt`, `key_eq_iff` | the key is strictly monotone in the exact value of a double in both directions (`sval` is the value times 2^1074; for infinities and NaN patterns it is an order-preserving stand-in, so a caller that needs a value adds `isFinite`); two bit patterns share a key exactly when they are equal or both are zeros; IEEE 754 arithmetic (rounding of `+`, `*`, `/`, `sqrt`, libm) is not covered |
| row interval rules of `rcsr-engine/src/flat_bound/rows.rs` (`point`, `dn`, `up`, `join_nan`, `clean`, `div` and the other row rules), the device copy in `rcsr-engine/src/cuda/check_rows.h` | `RcsrCore/FlatBound/Interval/Order.lean`, `RcsrCore/FlatBound/Interval/Laws.lean`, `RcsrCore/FlatBound/Interval/Rules.lean`, `RcsrCore/FlatBound/Interval/Basic.lean` | `key_range`, `key_nan`, `key_fneg`, `isNaN_fneg`, `key_fabs`, `isNaN_fabs`, `step_nan`, `step_key`, `step_inf`, `key_GUARD`, `key_EXP_LIMIT`, `feq_iff`, `flt_iff`, `fle_iff`, `point_sound`, `contains_nanRow`, `contains_full`, `wf_nanRow`, `wf_full`, `joinNan_eq_nmax` | definitions and basic lemmas only; the soundness of each rule is not proven here; every arithmetic law is a field of `ArithLaws`; the model is tied to `rows.rs` by review only, the span manifest entry and the vectors are not in place yet |

### Interval soundness: model and hypotheses

`RcsrCore/FlatBound/Interval/` holds the base of the interval soundness proofs of the exact-bits book check. Values are bit patterns (`W`), the order is `Prim.key`, and `Contains v p` says that the row interval `v` describes the double `p`, NaN state included. No real numbers and no Mathlib.

Three kinds of hypothesis stand behind every later soundness theorem:

- 18 arithmetic laws, the fields of `ArithLaws` for the operations `+ - * /`, `f64::min` and `f64::max` in the structure `Ops`. They are assumptions about IEEE 754 round-to-nearest arithmetic. Each theorem that needs a law takes it as an argument. Evidence: the Rust test `ieee_order_laws` (#1505) and the Tier B spike (#1502).
- Libm hypotheses: `exp` and `tanh` enter the rules as function parameters `ivExp` and `ivTanh`, constrained by hypotheses in #1517.
- Hand-written models: `feq`, `flt`, `fle` (IEEE comparisons), `fneg` and `fabs` (sign-bit operations), the 8 constants and the rule definitions of `Rules.lean` restate the Rust text by hand. The model is tied to `rows.rs` by review only until #1516 adds the span manifest entry and the vectors. Evidence for the constants: `model_constants` in #1505.

The widening of `dn` and `up` is a parameter `u`; the tree theorem sets it to `CHECK_ULPS = 64`. No statement can see the sign of a zero, because both zeros have the key 0.

### Device mirrors

A CUDA copy of a modelled function is never modelled alone. Its text is a `mirror` span of the model of the Rust function, so a text change fails `manifest_spans_match_sources`.

- A copy with a different structure gets a second Lean definition that follows the C text line by line, and one theorem `<c name>_eq_host` that states equality with the host definition for every input (`device_eq_host` for `rc_ulps`).
- A line-by-line copy has only the `mirror` hash.

The compiled device code is not proven. The ties are the `mirror` hash, the `_eq_host` theorem and the device tests under the sanitizer-first rule.

## Assumptions

`sval` in `RcsrCore/FloatOrder.lean` is the value of a finite binary64 pattern as `(-1)^s * m * 2^e`. That is the definition of the format, read from the standard, not a theorem. It is the only step based on reading between the order keys of the models and the values of doubles. With it, `key_lt_iff_sval_lt` gives the value order, and `step_iter_next_up` and `step_iter_next_down` turn a step of `n` into `n` neighbours (`next_up`, `next_down`) for `n <= 64`.
