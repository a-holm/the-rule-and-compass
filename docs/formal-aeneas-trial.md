# Aeneas and Charon trial on the integer split functions

Report of the one-day trial of issue #1513 (epic #1472, decision D7). The trial asks whether Aeneas, with its front end Charon, can replace the hand-written Lean models of the 16 integer split functions of `rcsr-engine/src/intervals.rs` and `rcsr-engine/src/cpcv.rs`. Nothing under `formal/` or `rcsr-engine/` changes. All trial files live in a scratch directory outside the repository.

## Outcome

Charon accepts the whole trial crate. Aeneas translates 15 of the 16 functions and fails on `effective` with an internal error. The extracted Lean builds with exit 0 when Aeneas runs with `-filter-trait-methods`; without that option the output does not compile. All 10 refinement theorems of tiers T1 and T2 build with exit 0, contain no `sorry`, and depend only on `propext`, `Classical.choice` and `Quot.sound`. The adoption rule gives 10 functions "adopt" and 6 functions "keep". The trial ends inside the time box: 1 h 17 min from the first command to the last green theorem, of which about 40 min is waiting for the shared build slot.

| Function | Tier | Result | External models | Proof minutes | Decision |
|---|---|---|---|---|---|
| `reaches` | T1 | translated as is | none | 2, shared with `interval_reaches` | adopt |
| `interval_reaches` | T1 | translated as is | none | 2, shared with `reaches` | adopt |
| `floor_day` | T1 | translated with external models | `i64::div_euclid` | 5, shared with `ceil_day` and `hole` | keep |
| `ceil_day` | T1 | translated with external models | `i64::div_euclid` | 5, shared | keep |
| `hole` | T1 | translated with external models | `i64::div_euclid` (through `floor_day`, `ceil_day`) | 5, shared | keep |
| `binomial` | T1 | translated as is | none | 3 | adopt |
| `subtract` | T2 | translated as is | none | 5 | adopt |
| `usable` | T2 | translated with external models | `Vec::retain` | 3 | keep |
| `slice` | T2 | translated as is | none | 4 | adopt |
| `overlap_seconds` | T2 | translated as is | none | 2 | adopt |
| `inside` | T3 | translated with external models | `partition_point` | not required | adopt |
| `role` | T3 | translated with external models | `partition_point`, `Iterator::any` (on `slice::Iter`) | not required | adopt |
| `window_in_sample` | T3 | translated with external models | `Iterator::any` (on `slice::Iter`) | not required | adopt |
| `effective` | T4 | rejected: `Internal error, please file an issue` | none reached | not required | keep |
| `combinations` | T4 | translated as is | none | not required | adopt |
| `assignment` | T4 | translated with external models | `Iterator::map`, `Iterator::filter`, `Filter::next`, `Map::next`, type `Filter` | not required | keep |

The external models of each function are read from `#print axioms` on the extracted definition, not from the source text.

Notes that qualify the table:

- Proof minutes are wall time between the first edit and the green check of each group, read from file and log times. An automated agent wrote the proofs; the numbers say nothing about a human author.
- `floor_day`, `ceil_day`, `hole` and `usable` have green theorems, but only against models of `div_euclid` and `Vec::retain` that the trial writes itself. The rule keeps them because those two models are not in the allowed list.
- `binomial` and `overlap_seconds` have no model in `formal/core`. The `binomial` theorem is stated against `Nat.choose` of Mathlib. The `overlap_seconds` theorem is stated against a model written in the trial. Both rows follow the letter of the rule; the follow-up issue decides whether a theorem against a model outside `formal/core` is enough. `combinations` and `assignment` have no model in `formal/core` either: for these four functions "adopt" adds an extracted model and "keep" leaves the function without a model; no hand-written model is replaced.
- For T3 and T4 the trial shows "translates" only. No theorem about `inside`, `role`, `window_in_sample` or `combinations` exists, and `partition_point` and `Iterator::any` are axioms without a body in the trial package.

## Versions

| Fact | Value used |
|---|---|
| Aeneas | commit `b434e6e83413c88a359dd15a2068885ccc4744c2`; `aeneas -version` prints `aeneas nightly-2026.11.28-b434e6e` |
| Charon | commit `d8d7ce8db0d39b017f79d139ecf838134e22c14e`; `charon version` prints `0.1.329 (d8d7ce8db0d39b017f79d139ecf838134e22c14e)` |
| Source of both binaries | release `nightly-2026.11.28-b434e6e` of `AeneasVerif/aeneas`, asset `aeneas-linux-x86_64.tar.gz`, SHA-256 `76e94f459aadbe7b36403078d08f6e26618ed7ab86a10887d2de7cb2233e5a89`. The archive holds `aeneas`, `charon`, `charon-driver`, the file `rust-toolchain` and the Lean library |
| Rust toolchain of Charon | `nightly-2026-11-25` (`rustc 1.102.0-nightly (739adecd4 2026-11-24)`), profile minimal with `rustc-dev`, `llvm-tools`, `rust-src`, installed with rustup 1.29.1 into a scratch `RUSTUP_HOME` |
| Lean toolchain | `leanprover/lean4:v4.36.0` (commit `611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`), the toolchain already installed for `formal/core`; elan 4.4.0 |
| Aeneas Lean library | required from git at `b434e6e83413c88a359dd15a2068885ccc4744c2`, `subDir = "backends/lean"`; Lake fetches its prebuilt release archive |
| Mathlib | tag `v4.36.0`, revision `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`, from the Mathlib cache |
| Container images | none run. `nixos/nix:2.36.0` is pulled and not used: index digest `sha256:746280551ddc1c72177d1a597c05eacac86dfaa18d5d649bf86411278bcd5470`, amd64 manifest digest `sha256:9b6a776642088021e9251e7cdb47988747008178ca2f7398cb3e1b365bde3372`. `ubuntu:24.04` is not pulled |
| Copied Rust code | `integration/gpu-hardening` at `a467d53eb4bf90904a13d268bc93bb302359898c` |
| Trial crate | `split-trial`, 218 lines, written by `copy-spans.sh` of the issue with two anchors updated (`inside` and `slice` are `pub(crate)`) |

Span hashes (SHA-256 of each copied span, printed by `copy-spans.sh`):

| Hash | File | Function |
|---|---|---|
| `27a01df44f493536373a9cc2041f5a8ce1f641dcdacc794ce4981c2fe7937a04` | `src/intervals.rs` | `reaches` |
| `86c07475675767929ccbbd472d5d5bc4f5bfada93229ab953db5cde48bbd4b2f` | `src/intervals.rs` | `interval_reaches` |
| `22e31c0565d6ccac9aa48e426e6951ce35d0f1f3808f7216dc31ee15f8811912` | `src/cpcv.rs` | `floor_day` |
| `3384f67146d43d1d06556f607d8ded110205af01bd964c4f88cbd263b1cb53b3` | `src/cpcv.rs` | `ceil_day` |
| `21cfc2015478f08021f4d57e1a3f298fe5bd73987279fdaad345684c3f70e1ca` | `src/cpcv.rs` | `hole` |
| `9bcee157ca72090f1c95d94fdfef26d3df490aff75bd55d9c7ae8aac8041e4ab` | `src/cpcv.rs` | `binomial` |
| `d4cb0b938df6a14552e7425d927e94ef1cc9c016a1a78fafff078c29e016b17c` | `src/cpcv.rs` | `subtract` |
| `1b891d9c8bc4858472149f8ec9c415495823b2adc429de85d4920b8ccdee642a` | `src/cpcv.rs` | `usable` |
| `9b53b2666be18228ec91374ede5307c6cebd14db5021c08151086d868e4f40f4` | `src/cpcv.rs` | `slice` |
| `70026731f60be4d76975100b513f59b445c7f2e844d475e1ea7af2bc508bf4ae` | `src/cpcv.rs` | `overlap_seconds` |
| `1b02307365ddde06ba275114775b2be3841fb13df2a205e05728de858afb4a9d` | `src/intervals.rs` | `inside` |
| `2f3098f1e4e4e3407484465f860fad8aa7e240d33ad9bd07e0b8be8e050e7734` | `src/intervals.rs` | `role` |
| `b48380c1b6ab6f2b9550682ab002d2bdf375ae6e015e1cfdefd5a6278e3ac732` | `src/intervals.rs` | `window_in_sample` |
| `11b6547d3ee5e415bf40e88a84443250a024dde868ef6b50d95782ea2815b33c` | `src/intervals.rs` | `effective` |
| `cb202b88efcccb6920f6049f57c4ab877ded059a473b2764a964ade8b41f2c5f` | `src/cpcv.rs` | `combinations` |
| `5fc1ce7624a64cf4dd7ceeb0eae8072cb88e8914570146011006ff035d0a1a27` | `src/cpcv.rs` | `assignment` |

The copied functions differ from `ad228547`, the commit the issue was written against: #1467 is merged, so `reaches` and `interval_reaches` compute in `i128`, and `ceil_day` and `hole` use saturating sums.

## Commands

`T` is the scratch directory `/mnt/lager/tmp/rcsr-aeneas-trial`. `SLOT` is the shared build slot with 2 slots and the CPU set `2,3,6,7`. Lean and Aeneas run under `taskset -c 2,3,6,7 nice -n 10`. `charon` stands for `$T/dl/aeneas/charon` and `aeneas` for `$T/dl/aeneas/aeneas`. Charon runs with `RUSTUP_HOME=$T/rustup CARGO_HOME=$T/cargo-home` (script `run-charon.sh`). Lake runs in `$T/proofs` with `$HOME/.elan/bin` first on `PATH`. Each log is copied to `/mnt/lager/tmp/rcsr-gates/issue1513-aeneas-<name>.log`; the trial sources (crate, scripts, extracted Lean, proofs, Lake files) are in `/mnt/lager/tmp/rcsr-gates/issue1513-aeneas-trial-src.tar.gz`.

| Step | Command | Exit | Log name |
|---|---|---|---|
| Trial crate | `bash $T/copy-spans.sh <worktree>/rcsr-engine > $T/split-trial/src/lib.rs` | 0, 16 hash lines | `spans` |
| Image | `docker pull nixos/nix:2.36.0` | 0 | `docker-pull-nix` |
| Binaries | `gh release download nightly-2026.11.28-b434e6e -R AeneasVerif/aeneas -p aeneas-linux-x86_64.tar.gz -D $T/dl/tar`, then `tar -xzf $T/dl/tar/aeneas-linux-x86_64.tar.gz -C $T/dl/aeneas` | 0 | none (hash in Versions) |
| Aeneas options | `aeneas -help` | 0 | `aeneas-help` |
| Toolchain | `RUSTUP_HOME=$T/rustup rustup toolchain install nightly-2026-11-25 --profile minimal -c rustc-dev -c llvm-tools -c rust-src --no-self-update` | 0 | `rustup-nightly` |
| Lake package | `lake update` in `$T/proofs` (fetches Aeneas, Mathlib and the Mathlib cache) | 0 | `lake-update` |
| Charon, run 1, whole crate | `$SLOT charon cargo --preset=aeneas` in `$T/split-trial` | 0 | `charon-run1-all` |
| Aeneas, run 1, whole crate | `aeneas -backend lean -split-files -dest $T/out $T/split-trial/split_trial.llbc` | 1 | `aeneas-run1-all` |
| Aeneas, run 1 again with diagnostics | the same with `-no-progress-bar -print-error-emitters -print-error-diagnostics` | 1 | `aeneas-run1-diag` |
| Charon, run 2, `effective` behind the Cargo feature `t4-effective` | `$SLOT charon cargo --preset=aeneas` in `$T/split-trial` | 0 | `charon-run2-no-effective` |
| Aeneas Lean library | `$SLOT lake build Aeneas` | 0, 3611 jobs | `lake-build-aeneas` |
| Aeneas, run 2 | `aeneas -backend lean -split-files -no-progress-bar -dest $T/out $T/split-trial/split_trial.llbc` | 0 | `aeneas-run2-no-effective` |
| Lean build of run 2 | `lake build SplitTrial` | 1 | `lake-build-extracted-as-is` |
| Aeneas, run 3 | run 2 plus `-filter-trait-methods` | 0 | `aeneas-run3-filter-trait-methods` |
| Lean build of run 3, templates unchanged | `lake build SplitTrial` | 0, 3621 jobs | `lake-build-extracted-run3` |
| External models per function | `lake env lean $T/scratch-lean/Axioms.lean` (`#print axioms` on the 15 definitions of run 3, templates unchanged) | 0 | `print-axioms-extracted` |
| Placeholder check | `lake env lean $T/scratch-lean/Red.lean` (a theorem closed by `sorry`) | 0, warning `declaration uses sorry`, `sorryAx` in the axiom list | `red-sorry-placeholder` |
| Refinement theorems | `lake build` | 0, 3641 jobs | `lake-build-refine` |
| Axioms of the theorems | `lake env lean $T/scratch-lean/AxiomsRefine.lean` | 0 | `print-axioms-refine` |
| `sorry` count | `grep -c sorry SplitTrial/Refine*.lean SplitTrial/Funs*.lean SplitTrial/Types*.lean` | 1 (no match), count 0 in each of the 9 files | `grep-sorry-axiom` |
| Probe without `assignment`: Charon | `$SLOT charon cargo --preset=aeneas` in `$T/probe-noassign` | 0 | `charon-probe-noassign` |
| Probe without `assignment`: Aeneas, default options | `aeneas -backend lean -split-files -no-progress-bar -dest $T/out-probe-noassign $T/probe-noassign/probe_noassign.llbc` | 0 | `aeneas-probe-noassign` |
| Probe without `assignment`: Lean build | `lake build ProbeNoassign` | 0, 3621 jobs | `lake-build-ProbeNoassign` |
| Probe `effective` variants: Charon | `$SLOT charon cargo --preset=aeneas` in `$T/probe-effective` | 0 | `charon-probe-effective` |
| Probe `effective` variants: Aeneas, default options | `aeneas -backend lean -split-files -no-progress-bar -print-error-emitters -dest $T/out-probe-effective $T/probe-effective/probe_effective.llbc` | 0 after 842 s | `aeneas-probe-effective` |
| Probe `effective` variants: Lean build | `lake build ProbeEffective` | 1 | `lake-build-ProbeEffective` |
| Probe `effective` variants: Aeneas with `-filter-trait-methods` | `aeneas -backend lean -split-files -no-progress-bar -filter-trait-methods -dest $T/out-probe-effective-ftm $T/probe-effective/probe_effective.llbc` | 0 after 687 s | `aeneas-probe-effective-ftm` |
| Probe `effective` variants: Lean build | `lake build ProbeEffective` | 0, 3621 jobs | `lake-build-ProbeEffective-ftm` |
| Probe `effective` variants: external models | `lake env lean $T/scratch-lean/AxiomsProbe.lean` | 0 | `print-axioms-probe-effective` |

Charon prints one warning in both runs: `cargo miri setup failed ... falling back to rustc's default sysroot`, because the `miri` component of the `rust-toolchain` file is not installed. The run continues and writes the LLBC file.

The Lean statements Aeneas produces: one `def` in the `Result` monad per function, one `loop` body and one `loop` definition per Rust loop, one structure per type, one definition per closure with its `FnOnce` and `FnMut` instances, and an `axiom` per library item without a model in `FunsExternal_Template.lean` and `TypesExternal_Template.lean`. The output is 1089 lines of functions for 218 lines of Rust. `effective` is a `def` whose body is `sorry` in run 1.

Refinement theorems, in `proofs/SplitTrial/Refine*.lean` of the trial package (5 files, 694 lines with their lemmas). Each states that the extracted function returns `ok`, so it cannot overflow or panic under the hypotheses, and that the result equals the model:

| Theorem | Hypotheses | Conclusion |
|---|---|---|
| `reaches_refines` | none | the result is `true` exactly when `Rcsr.Intervals.reaches` holds on the integer values |
| `interval_reaches_refines` | none | the same for `Rcsr.Intervals.intervalReaches` |
| `floor_day_refines` | `-2^63 + 86399 <= t` | the result equals `Rcsr.Cpcv.floorDay t` |
| `ceil_day_refines` | `t <= 2^63 - 1 - 86399` | the result equals `Rcsr.Cpcv.ceilDay t` |
| `hole_refines` | start and end within `2^61` of zero, purge and embargo at most `2^61` | the pair equals `Rcsr.Cpcv.hole` |
| `binomial_refines` | none | the result equals `min (Nat.choose n k) u64::MAX` |
| `subtract_refines` | `2 * len(pieces) < usize::MAX` | the output equals `Rcsr.Intervals.cut (za, zb) pieces` |
| `usable_refines` | no intermediate piece list is longer than half of `usize::MAX` | the output equals `Rcsr.Cpcv.usable` |
| `slice_refines` | every piece is ordered and within `2^60` of zero, `lo` and `hi` within `2^60`, summed length at most `2^60`, `len(pieces) < usize::MAX` | the output equals `Rcsr.Cpcv.slice` |
| `overlap_seconds_refines` | every stamp within `2^61` of zero, the model sum at most `2^62` | the result equals the trial model `overlapModel` |

Facts the theorems make explicit:

- `reaches` and `interval_reaches` are total on all of `i64`: the `i128` arithmetic of #1467 cannot overflow, and the theorem needs no bound.
- `floor_day` fails in the Aeneas model for the 55808 smallest values of `i64` (`t < -106751991167300 * 86400`): the product `t.div_euclid(DAY) * DAY` leaves `i64`. The theorem assumes the simpler bound `i64::MIN + 86399 <= t`. The bound checks `bounded_stamp` and `bounded_span` at the command-line entry of `cpcv.rs` keep real inputs far from that range; `hole` and `floor_day` themselves do not check. Issue #1555 tracks this defect of `floor_day`.
- The Aeneas model of `Vec::push` fails at `usize::MAX` elements, so every theorem about a function that pushes carries a length hypothesis.

## What failed

`effective` (run 1, whole crate):

```
[Error] Internal error, please file an issue
Source: 'src/lib.rs', lines 162:8-164:9
Compiler source: interp/InterpBorrowsCore.ml, line 1492
[Warn ] Could not translate the body of function 'split_trial::{split_trial::IntervalSplit}::effective because of previous error
```

Lines 162 to 164 of the run 1 crate (before `effective` moves behind the feature) are the statement `if role == Role::Train { zones.extend(d.validation.iter().map(...)); }`. Aeneas exits 1 and still writes all four Lean files; the other 15 functions are present and `effective` has the body `sorry`. Moving `effective` behind a Cargo feature gives exit 0 (run 2).

Lean build of run 2 (Aeneas default options):

```
error: SplitTrial/Funs.lean:42:2: `map` is not a field of structure `core.iter.traits.iterator.Iterator`
error: SplitTrial/Funs.lean:49:2: `filter` is not a field of structure `core.iter.traits.iterator.Iterator`
error: SplitTrial/Funs.lean:56:2: `collect` is not a field of structure `core.iter.traits.iterator.Iterator`
error: SplitTrial/Funs.lean:62:2: `any` is not a field of structure `core.iter.traits.iterator.Iterator`
```

Aeneas emits `Iterator` instances for `Filter` and `Map` (used by `assignment`) with methods that the `Iterator` structure of its Lean library does not have. Aeneas warns about this during extraction (`could not find the information for item 'map'`). The option `-filter-trait-methods` removes those fields and the build passes (run 3).

Two probes after the trial proper, on crates that are not verbatim copies. They inform the recommendation and change no row of the decision table.

- `probe-noassign`: the trial crate without `effective` and without `assignment`. Aeneas with default options exits 0 and the Lean build exits 0. The option `-filter-trait-methods` is needed only when a function uses an iterator adapter (`map`, `filter`).
- `probe-effective`: two hand-edited variants of `effective`. Variant A replaces the conditional `extend` over a mapped iterator by a `for` loop with `push`. Variant B replaces every iterator adapter and every `extend` by a `for` loop with `push` and keeps `sort_unstable`. Aeneas translates both with exit 0 and no `sorry`, in 842 s (default options) and 687 s (`-filter-trait-methods`), against 8 s for the trial crate; the two functions take 1852 lines of Lean. The Lean build exits 1 with default options (`map` is not a field) and 0 with `-filter-trait-methods`. `#print axioms`: variant B depends on `sort_unstable`, the comparison of pairs (`cmp`, `partial_cmp`, `eq`) and `into_iter` for `&Vec`; variant A adds `Vec::extend`, `Iterator::map` and `Map::next`. The internal error comes from the conditional `extend`, not from the nested loops or the `continue`.

Library items without a model in the Aeneas Lean library at the pinned commit, as listed in `FunsExternal_Template.lean` and `TypesExternal_Template.lean` of run 3: `i64::div_euclid`, `Vec::retain`, `slice::partition_point`, `Iterator::any` (default method and the `slice::Iter` method), `Iterator::map`, `Iterator::filter`, `Filter::next`, `Map::next`, `Vec::default`, the types `Filter` and `MaybeUninit`. Run 1 adds for `effective`: `sort_unstable`, `Vec::extend`, `into_iter` for `&Vec`, and `cmp`, `partial_cmp` and `eq` on pairs. `saturating_add`, `saturating_sub`, `max`, `min`, the casts, `Vec::push`, `Vec::clone`, range and slice iteration and `collect` on a range have models.

Not run: the Nix build of Charon and Aeneas, any container, Charon with the `miri` sysroot, a theorem for any T3 or T4 function, a theorem for a variant of `effective`.

## Costs

| Step | Wall time | Disk |
|---|---|---|
| Release archive, download and unpack | under 1 min | 736 MB |
| Rust nightly toolchain for Charon | 1 min 17 s | 1.5 GB |
| `lake update` with the Mathlib cache download | 5 min 0 s | 7.9 GB in `proofs/.lake`, plus 458 MB of cache archives |
| `lake build Aeneas` (prebuilt archive, no compilation) | 39 s | 518 MB, inside the 7.9 GB |
| Charon on the crate | 5 s and 2 s | 2.6 MB |
| Aeneas on the crate | 34 s (run 1), 9 s, 8 s | under 1 MB |
| Aeneas on the two `effective` variants (probe) | 14 min 2 s and 11 min 27 s | under 1 MB |
| Lean build of the extracted files | 1 min 24 s | inside `proofs/.lake` |
| Lean build of the 5 proof files | 45 s | inside `proofs/.lake` |
| Waiting for the shared build slot, two jobs | about 20 min each | none |
| Proof work, 10 theorems | 25 min | none |
| Total, first command to last green theorem | 1 h 17 min | 11 GB of scratch |
| Probes after the last theorem, with one slot wait of 76 min | 1 h 46 min | none |

Hours per step: setup until `charon`, `aeneas` and the Aeneas library work, 0.8 h (of which about 0.65 h is slot waiting); the last extraction runs and the builds of the extracted files, 0.05 h; refinement proofs, 0.4 h; probes, 1.8 h (of which 1.3 h is slot waiting). The total is 3.1 h, under the 8 h box. No stop rule ends the trial; tier T4 is reached and does not fail as a tier.

Costs that weigh against adoption:

- The trial crate is a copy. The 16 span hashes tie it to the source; a manifest entry and a regeneration step are still needed.
- Extraction brings Mathlib and the Aeneas library into the build of the extracted part: 7.9 GB of Lake packages. `formal/core` requires no package.
- Every extracted definition depends on `Classical.choice`, because the `Result` and `loop` definitions of the Aeneas library do. The trust base of `formal/core` allows it.
- The translator, its Lean library and the external models are trusted. Aeneas arithmetic fails on overflow, which is the debug semantics; the release build wraps.
- The pin is a nightly. The Lean library has no model for common items (`div_euclid`, `retain`, `partition_point`, `Iterator::any`), and one function hits an internal error.
- The extracted Lean needs a non-default option to compile, and the files use the Lean module system, while the models of `formal/core` are plain files. A plain file can import both, as the proof files of the trial do.

## Recommendation

Write one follow-up issue under #1472 for a partial adoption, and keep the hand-written models as the default until it lands. Its content:

1. A third Lake package for the extracted code and its theorems, with Mathlib, outside `formal/core` and outside the P1 gate.
2. The 6 functions that translate as is and have a green theorem (`reaches`, `interval_reaches`, `binomial`, `subtract`, `slice`, `overlap_seconds`), and `combinations` after it gets a theorem. For the 4 with a model in `formal/core` (`reaches`, `interval_reaches`, `subtract`, `slice`) the refinement theorem lets the existing theorems speak about the extracted code.
3. Lean definitions for `partition_point`, `Iterator::any` and `div_euclid` with their specifications, before any theorem about `inside`, `role`, `window_in_sample`, `floor_day`, `ceil_day` or `hole` counts. The trial definition of `div_euclid` is 2 lines and its specification 20.
4. A generator step that pins the release archive by SHA-256, regenerates the crate and the Lean files, and fails when a span hash or the generated text changes.
5. A decision on `effective`, `assignment` and `usable`: keep the hand-written model, or change the Rust text to loops that Aeneas accepts. The probe shows that `effective` translates once the conditional `extend` is a loop, at about 12 min of Aeneas time per run. The second choice changes `rcsr-engine` and needs its own issue.

The issue also has to settle the two open points of the table: whether `Nat.choose` and a trial-written model are acceptable targets for `binomial` and `overlap_seconds`, and whether "translates" is enough for the T3 rows before `partition_point` and `Iterator::any` have a model.
