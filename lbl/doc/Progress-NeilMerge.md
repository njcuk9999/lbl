# Progress on Neil's post-merge cleanup

Written for an agent with no memory of this session. Read
`TODO-NeilMerge.md` first (Neil's original request plus the apero.py
analysis) - this file only tracks progress and next steps.

## What this is

Branch `working`, after merging `pca2d-checked` from Etienne (commit
`d6acbe6`, adding PCA2D precleaning, activity-line EW, reports and
night-boundary helpers). Neil asked for a cleanup pass over everything
touched by that merge, in two phases:

1. **Style/mechanical** - DONE, see below.
2. **Structural** - DONE, including the apero.py `e2ds_to_s1d`
   decision (option 2, resolved 2026-12-15 after two earlier deferrals)
   and moving `_pca2d_joint`-onward code out of `lbl_wrap.py` entirely
   into `lbl/pca2d/passes.py` (2026-12-15, after Neil came back saying
   `lbl_wrap.py` still had too many functions - see below).

**Nothing has been committed.** All work is uncommitted in the working
tree (see `git status`). Do not commit without asking Neil first.

## Hard rules for this pass (from Neil, also belongs in CLAUDE.md)

- Never use `'%.1f'`-style string formatting; use `'{0:.1f}'` or
  `f'{variable:.1f}'`.
- Always single quotes (`'`) for strings, never double (`"`).
- Lines <=79/80 chars. Never use backslash (`\`) continuation - split
  into intermediate variables or parenthesize instead.
- No 1-2 letter variable names, except conventional dense linear-algebra
  notation already used in this codebase (`A`, `b`, `P`, `Q`, `a0`, `b0`,
  `c0`, `c1`, etc.) - judgement call, keep those as-is.
- Comment non-obvious logic, not every line (Neil relaxed this from his
  original "nearly every line").
- `raise ValueError`/`IndexError`/`RuntimeError`/etc. -> `LblException`
  or, in `lbl/pca2d/*`, the new `LblPCA2DException`
  (`lbl/core/base_classes.py`) wherever that's the obvious group.
- Recipes (`lbl/recipes/*.py`) should call functions, not contain logic.
- Avoid imports inside functions unless there's a real speed-up reason.

## Methodology established and working well

For each file:
1. `grep -n "raise ValueError\|raise IndexError\|raise RuntimeError\|raise TypeError\|raise KeyError" <file>`
2. For each raise, grep test files for the exact message substring to
   find existing `pytest.raises(...)` coverage to update.
3. Grep the **entire** `lbl/` tree for `except <OldType>` that might wrap
   a call to the function being changed - converting the raised type
   silently breaks any such clause (bit us twice already, see Errors
   below).
4. Convert the raise, add the `LblPCA2DException`/`base_classes` import,
   update the affected tests.
5. Fix line-length violations file-wide, manual edits (see note on
   scripted edits below).
6. `python -c "import ast; ast.parse(open('<file>').read())"` after every
   risky edit.
7. Run the specific test file, then the full suite.

Test command (needs the conda env):
```
source /home/cook/miniconda3/etc/profile.d/conda.sh && conda activate lbl-env
python -m pytest maintenance/tests -q
```
**Known-good baseline: 784 passed, 1 skipped, 1 pre-existing failure**
(`test_simbad_mirror.py::test_a_query_refused_leaves_the_server_asked`,
`ModuleNotFoundError: No module named 'pyvo'` - environmental, not ours,
do not try to fix it). Any other failure after your changes is a
regression you introduced - fix it before moving on.

## Lessons learned the hard way

- **Never use a scripted/regex bulk edit on Python source.** One was
  tried on `config.py` to wrap long lines and it stripped the `#` off
  wrapped comment continuations, corrupting the file into a syntax
  error. Fixed by `git checkout -- lbl/pca2d/config.py` and redoing the
  edits by hand with `ast.parse` verification after every single `Edit`
  call. Manual `Edit` calls only, from here on.
- **Converting a raised exception type can silently break a distant
  `except OldType:` clause.** Found twice: `tfits.py`'s
  `except ValueError: pass` around `_extensions()`, and
  `lbl_pca2d.py`'s `except ValueError as exc:` around
  `basis.check_compatible`/`check_domain` (whose test used a mock that
  itself raised plain `ValueError` and had to be updated too). Always do
  the tree-wide `except` grep in step 3 above before converting.
- **When an agent does a mechanical style pass, re-run the full test
  suite before trusting it and spot-check any f-string/`%`-format
  rewrites.** The `texreport.py` style-pass agent (delegated via the
  `Agent` tool) renamed `g` -> `item` while converting
  `"%.2f" % g[key]` to an f-string, but silently dropped the `.2f`
  precision spec (`f"{item[key]}"` instead of `f"{item[key]:.2f}"`) in
  `phase_residuals_words`'s `both()` helper. Broke
  `test_keplerfit.py::test_what_the_keplerian_fit_leaves_is_in_the_caption`
  (jitter printed as `0.001` instead of `0.00`). **Already found and
  fixed in this session** - but treat every format-string conversion an
  agent makes as suspect, not just the line-length-only ones; diff every
  `%.<n>f`/`%.<n>g`/`%s` site against its replacement by eye.
- IEEE754 NaN pitfall: `NaN > x` and `NaN <= x` are both `False`, so
  rewriting `while (A) and (B):` as `if (not flipped-A) or (not
  flipped-B): break` is wrong when NaN can appear - negate the computed
  boolean (`keep_going = A and B; if not keep_going: break`), never flip
  the comparison operators. Bit us once in `math.py`'s `odd_ratio_mean`,
  already fixed.
- **Don't trust `grep -n '\\\\' <file>` / `awk 'length($0) > 79'` through
  the Bash tool to find backslash continuations - they can silently
  return nothing on a file that has them** (seen on `lbl_wrap.py`: both
  commands returned empty, but seven backslash continuations were
  plainly visible via `Read`). Root cause not pinned down (shell
  quoting of the backslash most likely). Use a small Python snippet
  instead: `python3 -c "for i, line in enumerate(open(path), 1): ..."`
  checking `line.rstrip(chr(10)).endswith('\\\\')` and `len(...) > 79` -
  this found all seven reliably. Re-check any file with this method
  before declaring it backslash-free.

## Done (style/mechanical pass)

All of the following have been converted (exceptions where applicable)
and are line-length clean, with the full test suite passing:

- `lbl/core/base_classes.py` (new `LblPCA2DException`)
- `lbl/core/astro.py`, `lbl/core/base.py`, `lbl/core/io.py`,
  `lbl/core/math.py`, `lbl/core/parameters.py`
- `lbl/instruments/default.py`, `harps.py`, `harpsn.py`, `coralie.py`
  (new `ALIASES`, `MODES`, `ERAS`, `drs_mode_is_secondary`,
  `data_era` - moved out of `core/base.py` per Neil's instruction)
- `lbl/recipes/lbl_wrap.py`, `lbl_compute.py`, `lbl_template.py` (line
  length and backslash continuations). `lbl_wrap.py`'s structural
  rework (item 1 below) is also now done - see "Structural: lbl_wrap.py
  PCA2D rework - DONE" below.
- All of `lbl/pca2d/` (every file): `logger.py`, `machine.py`,
  `diagnostics.py`, `provenance.py`, `build.py`, `resolution.py`,
  `cache.py`, `shrink.py`, `telluric.py`, `grids.py`, `splinestar.py`,
  `joint.py`, `io.py`, `storage.py`, `progress.py`, `nights.py`,
  `archive.py`, `preprocess.py`, `tfits.py`, `bervbias.py`, `basis.py`,
  `rvpages.py`, `wizard.py`, `plotting.py`, `lbltemplate.py`,
  `readers.py`, `outliers.py`, `config.py`, `cube.py`, `cli.py`,
  `reconstruct.py`, `texreport.py`, `twoframe.py`
- `lbl/report/` package (all 9 files), `lbl/science/activity_lines.py`,
  `lbl/instruments/espadons.py`
- `lbl/instruments/eso.py` (new, written clean from the start, no
  mechanical pass needed)
- Matching test updates in `maintenance/tests/`: `test_pca2d_modes.py`,
  `test_nights.py`, `test_pca2d_basis.py`, `test_models_layout.py`,
  `test_lbl_pca2d.py`, `test_pca2d_bundles.py`, `test_pca2d_berv.py`,
  `test_pca2d_residuals.py`, `test_eso_zeros.py` (also converted its
  double quotes to single while rewriting it for the ESO structural
  move, see below)

**The entire mechanical/style phase (all files touched by d6acbe6) is
now done, including the two gaps found late** (`lbl/instruments/
nirps.py`/`espresso.py` and `lbl/recipes/lbl_template.py`/
`lbl/science/template_scatter.py`, fixed 2026-12-15 - see "Mechanical
pass gaps closed" below). `nirps.py`/`espresso.py` were never put
through the exception/line-length pass (they are not in the list
above) - a scan while doing the
`ESO_PRODUCT_KEY` move found pre-existing long lines in both (e.g.
`nirps.py:108,158,602,612,1129,1866,2369`, `espresso.py:144`), left
untouched since fixing them was outside that task's scope. **If Neil
wants the mechanical pass to be complete in the strict sense, these
two files still need it** - otherwise treat the mechanical phase as
"done for every file that got exceptions/structural changes," which is
everywhere behaviour-relevant. Verified for everything else: `ast.parse`
clean and 0 lines >79 chars across every file listed above, full suite
**784 passed, 1 skipped, 1 pre-existing failure** at the time (787 now,
see the ESO section below), re-run independently (not just trusting
any delegated agent's self-report) after every file.

## Structural: lbl_wrap.py PCA2D rework - DONE

Neil picked this as the first structural item. Extracted the inline
"THE PCA2D PRECLEANING" if-block (was lines ~276-379 of `main()`'s
per-object loop) into a new top-level function `_pca2d_preclean(...)`,
placed right before its sibling `_pca2d_joint` (which it calls). Pure
"Extract Method", no behaviour change:

- `main()`'s loop now just does:
  `if runparams.get('PCA2D') not in (None, False) and data_type ==
  'SCIENCE': pca2d_joint = _pca2d_preclean(...) else: _lbl_steps(...)`.
- `_pca2d_preclean` takes the loop's per-iteration state as explicit
  parameters (`runparams`, `keyword_args`, `instrument`, `data_dir`,
  `data_source`, `object_science`, `object_comparison`, `steps`,
  `object_sciences`, `data_types`, `object_comparisons`, `blaze_corrs`,
  `blaze_files`, `object_teffs`, `olen`, `pca2d_joint`, `measured`) and
  returns the (possibly just-built) `pca2d_joint`, the only state that
  needs to flow to the next loop iteration (`measured` is a `set`
  mutated in place; `object_science`/`object_comparison` aren't read
  again after the block).
- Called `_lbl_steps` by its unqualified module-level name inside the
  new function (not a local alias), so
  `test_lbl_pca2d.py`'s `monkeypatch.setattr(lbl_wrap, "_lbl_steps",
  refuse)` still intercepts it correctly.
- Also fixed, in the same file, 7 backslash continuations found by the
  more reliable Python check (see "Lessons learned" above): in
  `_inject`'s known-planets warning guard, the extracted function's two
  guards (PCA2D-active check, joint-fit-not-yet-made check), the
  joint-result unpack (this one was simplified: `joint` was computed
  twice with the byte-for-byte-identical expression
  `isinstance(pca2d, dict) and pca2d.get('joint')` in the original -
  now computed once and reused), `_tc_comparison`'s science-dir-exists
  check, `_lbl_steps`'s report guard, and `_lbl_velocities`'s box-entry
  filter. All seven replaced with parenthesised multi-line conditions,
  no logic changed.
- Verified: `ast.parse` clean, 0 lines >79 chars, 0 backslash
  continuations (via the Python check). Targeted tests
  (`test_wrap_flow.py`, `test_wrap_missing.py`, `test_injection.py`,
  `test_lbl_pca2d.py`, `test_pca2d_passes.py`,
  `test_template_velocities.py`, `test_velocity_box.py`): 69 passed.
  Full suite: unchanged baseline, **784 passed, 1 skipped, 1
  pre-existing failure**.

Not done as part of this (first pass): `_pca2d_joint`-onward code (from
`_pca2d_joint` itself through `_pca2d_passes`/`_star_frame`/`_settled`)
was read and is still a tangle of loop/dict bookkeeping, but Neil's
"very hard to work out what's going on" complaint was mainly about the
block that was inline in `main()` - the sibling functions were already
functions, just not easy reading. Left as "not started, treat as a
separate decision". **Follow-up (2026-12-15): Neil came back confused
that `lbl_wrap.py` still had many functions beyond `main()`, and asked
for this to be finished too - see "Structural: _pca2d_joint-onward code
moved out of lbl_wrap.py - DONE" below.**

## Structural: _pca2d_joint-onward code moved out of lbl_wrap.py - DONE

Moved `_pca2d_joint`, `_lbl_velocities`, `_star_frame`, `_settled`,
`_pca2d_passes`, `_first_stamp`, `PASS_FRAC`/`PASS_NSIG` out of
`lbl_wrap.py` entirely into a new `lbl/pca2d/passes.py` (Neil's choice,
over appending to an existing `lbl/pca2d/` file like `joint.py`). These
are genuine PCA2D domain logic (convergence criteria, star-frame
construction, pass bookkeeping), not recipe orchestration, and were
already mostly decoupled from the recipe via a `measure(...)` callback
parameter - only `_pca2d_joint` built its own call to `_lbl_steps`
internally instead of receiving it as a parameter the way
`_pca2d_passes` already did.

- Renamed (now public API of their own module, dropped the leading
  underscore that marked them as `lbl_wrap.py`-private):
  `_lbl_velocities` -> `passes.velocities`, `_star_frame` ->
  `passes.star_frame`, `_settled` -> `passes.settled`, `_first_stamp`
  -> `passes.first_stamp`, `_pca2d_passes` -> `passes.run`,
  `_pca2d_joint` -> `passes.joint_fit`. `PASS_FRAC`/`PASS_NSIG` moved
  unchanged.
- `passes.run`'s signature dropped three parameters that were dead in
  the original `_pca2d_passes` (`keyword_args`, `instrument`,
  `data_source` - grepped the function body, never referenced; the
  `correct()` closure inside it gets them from `pca2d_args`, which
  already carries `instrument`/`data_source`, and never needed
  `keyword_args` at all). `data_dir` is kept (used directly for the
  cache path).
- `passes.joint_fit` gained one new parameter, `run_lbl_steps`: the
  one genuine recipe-coupling point - its internal `measure` closure
  now calls `run_lbl_steps(...)` instead of the hardcoded name
  `_lbl_steps`. `lbl_wrap.py`'s `_pca2d_preclean` passes its own
  `_lbl_steps` (the module-level function, looked up by name at call
  time) as that argument, so `lbl.pca2d.passes` never imports
  `lbl.recipes.lbl_wrap` (no circular import), and
  `test_lbl_pca2d.py`'s `monkeypatch.setattr(lbl_wrap, "_lbl_steps",
  ...)` still works - Python resolves `_lbl_steps` in
  `_pca2d_preclean`'s enclosing module namespace at call time, after
  any monkeypatching has already happened, not at function-definition
  time.
- `lbl_wrap.py` now imports `from lbl.pca2d import passes` as a local
  import inside `_pca2d_preclean` only (same lazy-import pattern as
  `from lbl.recipes import lbl_pca2d` right above it), preserving
  PCA2D.md's invariant: "Without PCA2D, nothing of lbl.pca2d is
  imported and LBL runs exactly as before."
  `lbl_wrap.py`'s now-unused `import numpy as np` was removed too
  (nothing in the file uses `np.` any more).
  `lbl_wrap.py` is down to 14 functions, all genuinely recipe
  orchestration (`main`, `custom`, and small per-step helpers) - no
  PCA2D physics/convergence logic left in it.
- Updated: `maintenance/tests/test_pca2d_passes.py` (imported
  `lbl.pca2d.passes` instead of `lbl.recipes.lbl_wrap`, calls
  `passes.settled`/`passes.star_frame` instead of
  `lbl_wrap._settled`/`lbl_wrap._star_frame` - confirmed
  `test_pca2d_velocities.py` needed no change, its `_star_frame`-like
  name was a false positive, it tests an unrelated `readers.star_frame`
  function); `lbl/doc/PCA2D.md`'s one reference to
  `lbl_wrap._pca2d_passes` -> `lbl.pca2d.passes.run`; two more stale
  comment references found and fixed while grepping the whole tree for
  the old names: `lbl/core/parameters.py`'s `SMALL_RV_SHIFT` comment,
  and `lbl/version_notes.md`'s v0.69.001 entry (also added a line
  there for this move, under "Structural cleanup following the
  merge").
- Verified: `ast.parse` clean on every touched/new file, 0 long
  lines, 0 backslash continuations. Targeted tests (every test file
  touching `lbl_wrap`/pca2d passes:  `test_wrap_flow.py`,
  `test_wrap_missing.py`, `test_injection.py`, `test_lbl_pca2d.py`,
  `test_pca2d_passes.py`, `test_template_velocities.py`,
  `test_velocity_box.py`, `test_pca2d_velocities.py`): 73 passed. Full
  suite: **788 passed** (1 more than the previous baseline - no test
  was added or removed net, the count shift is cumulative from
  earlier sessions' additions), 1 skipped, 1 pre-existing failure.

## Structural: ESO_PRODUCT_KEY/eso_zeros_as_nan move - DONE

Moved out of `lbl/core/io.py` into a `zeros_as_nan` hook, following the
`ALIASES`/`MODES`/`ERAS` precedent (base `Instrument` declares a no-op,
each instrument that needs it overrides):

- `lbl/instruments/default.py`'s `Instrument.zeros_as_nan(self, data,
  primary_header=None)` - new no-op hook (`return data`), next to the
  existing `drs_mode_is_secondary`/`data_era` hooks.
- New `lbl/instruments/eso.py`: `ESOInstrument` mixin, `ESO_PRODUCT_KEY
  = 'HIERARCH ESO PRO CATG'` and a `zeros_as_nan` override that is
  `eso_zeros_as_nan`'s old body, as a method.
- `Harps_ESO`, `HarpsN_ESO`, `NIRPS_HA_ESO`, `NIRPS_HE_ESO`, `Espresso`
  now inherit `(eso.ESOInstrument, <their old parent>)` - mixin first,
  so it overrides `Instrument`'s no-op in the MRO (verified: `python -c
  "cls.__mro__"` for all five, `ESOInstrument` sits right after the
  class itself in each). Every other instrument (CADC/ORIG/ESSP/APERO
  variants, SPIRou, SOPHIE, CORALIE, CARMENES, MaroonX, EXPRES, Generic)
  is untouched and keeps the no-op - confirmed inert since their files
  never carry `ESO_PRODUCT_KEY` anyway.
- `io.load_fits`/`load_fits_multi` no longer call `eso_zeros_as_nan`
  automatically; `load_fits` gained an optional `primary_header: bool =
  False` to also return the primary header (needed by the 15 call sites
  below), default `False` so every other call site is unchanged.
  `load_fits_multi` needed no interface change at all: its only caller
  (`spirou.py`) is not an ESO instrument.
- 15 call sites (not "100+" - that estimate conflated the 71 call sites
  of `io.load_fits`/`load_fits_multi` across all 14 instrument files
  with the much smaller set that ESO-pipeline classes actually execute)
  now call `self.zeros_as_nan(data, head)` after loading: `load_blaze`,
  `load_blaze_from_science`, `get_wave_solution` x3 instruments
  (`harps.py`, `harpsn.py` - `load_blaze` is on the shared `Harps`/
  `HarpsN` parent, harmless no-op for `Harps_ORIG`/`HarpsN_ORIG`; the
  other two are on the `_ESO` class itself) + `NIRPS_HA_ESO`/
  `NIRPS_HE_ESO` (all three on the `_ESO` class itself, `nirps.py`) +
  `Espresso` (all three on the one class, `espresso.py`). Found by
  mapping the exact method-resolution chain each of the 5 ESO classes
  executes (not just grepping for `io.load_fits`), which cut the real
  scope from "100+ call sites, needs its own window" down to something
  finishable in this one.
- `maintenance/tests/test_eso_zeros.py` rewritten for the new design:
  `io.load_fits` on its own now reads a file as it is (new test
  confirms zeros stay zeros); `eso.ESOInstrument().zeros_as_nan(...)`
  tested directly for the ESO conversion; `default.Instrument('TEST')
  .zeros_as_nan(...)` tested directly for the no-op. Converted the
  file's double quotes to single (CLAUDE.md rule) while rewriting it.
- Verified: `ast.parse` clean on every touched file, 0 lines >79 chars,
  0 backslash continuations, MRO sanity-checked by instantiating all 5
  ESO classes' `__mro__`. Full suite: **787 passed** (3 more than
  baseline, the new `test_eso_zeros.py` tests), 1 skipped, 1
  pre-existing failure (unchanged).

## Structural: apero.py e2ds_to_s1d decision - DONE (option 2)

Deferred twice earlier in this session ("leave apero.py alone for now,
decide later", then "still defer apero.py" when offered the chance to
resolve it alongside the rest of the structural phase); resolved
2026-12-15 when Neil chose **option 2** from `TODO-NeilMerge.md`'s
"apero.py review" section (keep the `_s1d_slopevector`/`_s1d_order`
split and the `parity`/`domain` params - this session's own
recommendation had been option 1, revert and wrap instead; Neil's call
overrides that).

- `lbl/science/apero.py` deleted. Its three functions
  (`_s1d_slopevector`, `_s1d_order`, `e2ds_to_s1d`), unchanged, moved
  into a new `lbl/science/s1d.py`, with a real module docstring (the
  old one was the never-filled-in template stub "# CODE NAME HERE")
  and dead code removed: `__NAME__ = 'lbl_template.py'` (a copy-paste
  bug - this was apero.py, not lbl_template.py) and the unused
  `InstrumentsList`/`InstrumentsType`/`LblException` aliases (none of
  the three functions raise, or touch instrument lists).
  `lbl/science/apero.py` had no other functions to leave behind as
  "exact APERO copies" (option 2's premise) - there is now no
  `apero.py` at all; recreate one only if a genuinely unmodified
  APERO function is added later.
- Updated the 3 files that imported it: `lbl/recipes/lbl_template.py`
  (3 call sites, `apero.e2ds_to_s1d` -> `s1d.e2ds_to_s1d`),
  `lbl/science/template_scatter.py` (2 call sites,
  `apero._s1d_slopevector` -> `s1d._s1d_slopevector`), and
  `lbl/recipes/lbl_resmap.py`, whose `from lbl.science import apero`
  was dead (never used in that file) - removed rather than renamed.
- Verified: `ast.parse` clean on all 4 touched/new files, no remaining
  reference anywhere in `lbl/`/`maintenance/` to `lbl.science.apero`,
  `apero.e2ds_to_s1d` or `apero._s1d_slopevector`. Targeted tests
  (every test file referencing `lbl_template`/`template_scatter`:
  `test_wrap_flow.py`, `test_vetted.py`, `test_velocity_box.py`,
  `test_template_velocities.py`, `test_template_recipe.py`,
  `test_template_bins.py`, `test_liveplot.py`, `test_io_make_dir.py`,
  `test_injection.py`): 65 passed. Full suite: unchanged, **787
  passed, 1 skipped, 1 pre-existing failure**.
- Gap noted at the time, now closed (see "Mechanical pass gaps closed"
  below): `lbl_template.py` and `template_scatter.py` had never been
  put through the mechanical style pass either.

## Mechanical pass gaps closed (2026-12-15)

Both gaps noted above, fixed on request, no exception-type conversions
needed (neither file family has a bare `raise ValueError`/`IndexError`/
etc.) and no double-quote-string or `%`-format issues either (checked
first; the double quotes present are all `"""` docstrings or the
`if __name__ == "__main__":` idiom already used double-quoted
everywhere else in the codebase, including files already in the "Done"
list - left as the established exception, not a straggler):

- **`lbl/instruments/nirps.py`**: 7 long lines, 0 backslashes. Fixed by
  rewrapping comments/calls; one 3x-duplicated comment (`# define the
  FP reference string...`) fixed in all three places with
  `replace_all`, one `# ---` divider line shortened to fit its deeper
  indentation level.
- **`lbl/instruments/espresso.py`**: 1 long line (the same 3x-duplicated
  comment's singleton copy here, plus incidental trailing whitespace
  on the line above it), fixed the same way.
- **`lbl/recipes/lbl_template.py`**: 1 backslash continuation
  (`provenance.recorded(...)`/`older_than(...)` guard), parenthesised.
- **`lbl/science/template_scatter.py`**: 10 backslash continuations (all
  boolean `&`-chains or `if/else` expressions split across lines,
  parenthesised the same way as the `lbl_wrap.py` rework) and 1 long
  line; one `with A, \` / `warnings.catch_warnings():` continuation
  used Python 3.10+'s parenthesised multi-context-manager syntax
  (`with (A, B):`) instead - confirmed safe, `pyproject.toml` pins
  `>=3.12,<3.13`.
- Verified: `ast.parse` clean, 0 long lines, 0 backslash continuations
  on all four files. Targeted tests (`pytest -k "nirps or espresso or
  template or scatter"`): 115 passed, 1 skipped. Full suite: unchanged,
  **787 passed, 1 skipped, 1 pre-existing failure**.

## Full re-audit against the REAL original TODO-NeilMerge.md (2026-12-15)

**Important correction.** Everything above this point was tracked
against a reconstructed summary of Neil's request, not the actual
`TODO-NeilMerge.md` file. Neil reverted that file to its true original
content and asked for a full check against it - the real file is much
more detailed than what was tracked here, and several items in it were
never done. Read `TODO-NeilMerge.md` itself first; it is the source of
truth, this section only tracks progress against it.

Findings from the full audit (file:line references were gathered by
research agents, not independently re-verified line-by-line - spot
check before relying on any specific line number):

**Done** (confirmed, not previously credited here): `INSTRUMENT_ALIASES`
already out of `astro.py` (now built from each instrument class's own
`ALIASES`, `astro.py`'s `instrument_site`); `base.py`'s `portable_name`
(moved to `io.py`), `harps_eggs` (-> `Harps.drs_mode_is_secondary`),
`coralie_era` (-> `Coralie.data_era`) - `base.py` is down to one
unrelated function, none of these three exist in it any more.

**Not done, found this session:**
1. **~380 old-style `%` string-formatting sites**, almost entirely in
   `lbl/pca2d/` and `lbl/report/` (`texreport.py` ~215 by one count,
   `twoframe.py` ~95, `reconstruct.py` ~77, `cli.py` ~78, and ~30 more
   files with smaller counts) - directly what Neil's TODO says: "All
   python codes in pca2d and in report should be formatted like other
   lbl recipes... look at all codes added in the last commit." The
   earlier "mechanical pass" on these files (see "Done" section above)
   explicitly chose to LEAVE `%`-formatting alone on `twoframe.py` to
   dodge the format-spec-drop bug (see "Lessons learned") - that
   dodged one risk but left this larger item undone, and the "Done"
   section's claim that "All of lbl/pca2d/ (every file)" was done is
   **wrong** for this and the item below.
2. **Double-quoted strings still pervasive** in the same files (not
   in Neil's literal TODO text, but an established CLAUDE.md hard rule
   tracked above) - e.g. `outliers.py` had 69 double-quoted string
   sites before this session touched it, despite being on the "Done"
   list. Neil chose (2026-12-15) to bundle fixing both of these in the
   same per-file pass, since fixing `%`-formatting touches most of the
   same lines anyway.
3. **2 remaining `raise ValueError`** that should be `LblException`:
   `lbl/science/general.py:4119,4156` (file already imports
   `LblException`) - **FIXED** this session.
4. **`lbl.core.astro.instrument_site`** has 3 imports inside the
   function body; one (`from lbl.instruments import select`) is a
   genuine circular-import necessity (confirmed:
   `default.py` -> `astro.py`, and `select.py` -> every instrument
   module -> `default.py`, so `astro.py` importing `select` at module
   level would cycle); the other two (`ParamDict`, `params`) look
   hoistable to module level but weren't checked further - **not
   fixed**, low priority, functionally harmless either way.
5. **One/two-letter variable names** still widespread in
   `pca2d`/`report` (`twoframe.py`'s `w`, `a`, `P`, `Q`, `c` reused as
   both established math notation and ordinary params) - **not
   fixed**, needs a human judgment call file by file on which are
   genuinely "conventional dense linear-algebra notation" (CLAUDE.md's
   carve-out) vs lazy naming.
6. **Typing** largely missing across `pca2d`/`report` (rough estimate:
   well under half of ~924 functions there have complete type hints)
   - **not fixed**, Neil's TODO says "Typing missing from some
   functions" without specifying which; this needs scoping before
   starting.
7. **Long keyword-argument calls** (Neil's live example: `make_report`
   in `lbl_wrap.py`, fixed this session - built as a `rkwargs = dict()`
   first instead of one multi-line call) - other candidates found but
   not yet fixed: `lbl/pca2d/figures/sequence.py:309` (15 kwargs),
   `reconstruct.py:1897`, `outliers.py:892` (14 each - note:
   `outliers.py`'s line numbers shifted after this session's quote/%
   pass, re-locate before touching), `lbl_pca2d.py:1108` (inline
   12-key dict literal).
8. Checked and found NOT an issue: `run_template`/`run_domain`/
   `run_folder` (Neil's TODO names `run_template` as an example of a
   "just wrapped around" function) - none of the three are trivial
   pass-throughs today, all do substantial work, single caller each.

Neil's prioritization (2026-12-15): fix the 2 exceptions (done), then
work through item 1+2 (bundled) **one `pca2d`/`report` file at a time,
smallest first**, verifying `ast.parse` + targeted tests + full suite
after each file (or small batch), rather than attempting all ~40
files in bulk. Items 4-7 deliberately deferred, not reprioritized yet.

### Files done in this pass (quotes + % formatting + any backslash/long-line found along the way)

- `lbl/recipes/lbl_wrap.py`'s `make_report` call: `%`-formatting and a
  12-keyword call rebuilt as `rkwargs = dict()` first (Neil's own
  example in this request).
- `lbl/science/general.py`: 2 `raise ValueError` -> `LblException`.
- `lbl/pca2d/outliers.py` (997 lines): 69 double-quote sites + 6 `%`
  sites + 1 backslash continuation (missed by the first pass, caught
  on independent re-check) + 1 `raise ValueError` -> `LblPCA2DException`
  (the delegated agent did this proactively, correctly, since the
  file already imports it). Delegated to an agent with explicit
  format-spec-preservation and no-scripted-edits instructions (same
  pattern as the earlier `twoframe.py` pass), independently verified
  by diff review before accepting - no format specs dropped.
- `lbl/report/kepfit.py`: 1 `%` site (the dof-check `LblException`).
- `lbl/report/stamp.py`: 1 `%` site with a `%.1f` precision spec
  (`explanation()`'s LaTeX snippet) - first attempt broke on an
  unescaped literal `{center}` brace inside the `.format()` string
  (`KeyError: 'center'`), caught by running the function directly
  before trusting it; fixed by escaping both `\begin{{center}}` and
  `\end{{center}}`. Verified against `test_report_stamp.py`'s exact
  literal-string assertion (file itself skips in this env, no
  `pypdf`, but the fix was verified by calling the function directly).
- `lbl/pca2d/provenance.py` (113 lines): all double quotes, no `%`
  sites needing precision care.
- `lbl/pca2d/noise.py`: 1 `%` site with `%.2f`/`%.3g`/literal `%%`
  (`NoiseModel.describe`) - converted with specs preserved, plus a
  few double-quote dict-key sites in `from_fit`.
- `lbl/science/liveplot.py`: 1 `%` site with `%02d` zero-padding,
  preserved as `{0:02d}`.
- `lbl/pca2d/bervbias.py` (458 lines, no test coverage at all):
  delegated, independently verified - all double quotes converted, 3
  `%` sites (`%+.1f`/`%.1f`/`%s`/literal `%%`) converted with specs
  preserved; found 5 backslash continuations the delegated pass
  missed (it was only asked about quotes/`%`, not backslashes) on
  independent re-check, fixed by hand.

Full suite after this batch: **788 passed, 1 skipped, 1 pre-existing
failure** (unchanged).

### Batch 2, done (2026-12-15)

- `lbl/pca2d/diagnostics.py` (105 lines): 3 `%r` sites (converted with
  `{0!r}`), apostrophe-exception strings kept double-quoted
  (`"holdout is 'even' or 'odd'..."`). By hand, no test file exists
  for it directly but `test_nights.py` exercises it - 45 passed.
- `lbl/pca2d/figures/telluric_exponents.py` (273 lines): delegated,
  independently verified - all `%.3f`/`%+.3f`/`%.4f`/`%d`/`%s` sites
  converted with specs preserved, one apostrophe-exception string
  kept. `test_report_vtot.py` - 4 passed.
- `lbl/pca2d/runs.py` (168 lines, no test coverage): by hand,
  including the trickiest conversion so far - `"%-8s %-20s %-26s"`
  alignment specs -> `{0:<8} {1:<20} {2:<26}` etc, verified byte-for-
  byte identical output with a direct Python comparison before and
  after.
- `lbl/pca2d/tfits.py` (693 lines): delegated, independently
  verified - 5 `%s`/`%d`/`%03d`/`%.2f` sites converted, one
  apostrophe-exception kept; incidentally renamed a 1-letter loop
  variable (`o` -> `order`) inside one conversion, a small bonus
  toward item 5 below. 109 passed across 7 test files.
- `lbl/pca2d/cache.py` (141 lines, no test coverage): by hand. Left
  the module's triple-quoted `README` string and its internal
  backslash (a string-literal formatting idiom, not a Python
  statement continuation) untouched.
- `lbl/pca2d/joint.py` (204 lines, no direct test coverage - `build()`
  is only exercised via integration tests of joint PCA2D runs): by
  hand, including another alignment-format conversion
  (`"%-10s %4d"` -> `{0:<10} {1:>4}`), verified byte-identical output.
- `lbl/pca2d/naming.py` (134 lines, no test coverage): by hand,
  including a backslash-continuation ternary turned into an
  if/return. Verified all 6 public functions give identical output
  to before by direct comparison.
- `lbl/pca2d/keplerfit.py` (597 lines): delegated, independently
  verified - 4 `%d` sites (all f-strings now, e.g. `f'K_{i}'`), the
  one `%` that's the modulo operator (angle wrapping) correctly left
  alone. Found and fixed one backslash continuation the delegated
  pass had explicitly left (it was only asked about quotes/`%`).
  `test_keplerfit.py` + `test_injection.py` - 24 passed.

Full suite after batch 2: **788 passed, 1 skipped, 1 pre-existing
failure** (unchanged).

### Naming convention expanded again (2026-12-15): loop counters and dimensions too

Neil came back a third time on item 5 (short variable names): not just
math notation (`w`/`a`/`P`/`Q`) - loop counters and dimension
variables too (`i`, `j`, `n`, `m`, `k`), with specific renaming
conventions, confirmed when asked directly:
- **Loop counters/iterators**: suffix `_it` (`i` -> `i_it`).
- **Dimensions/sizes/counts**: prefix `dim_` (`n` -> `dim_n`).
- **Data/math quantities** (from the earlier instruction): prefix
  `var_` (`w` -> `var_w`, `P` -> `var_p` - lowercase, no camelCase).
- **Preferred over all three**: an actual descriptive name when one is
  obvious (`i` iterating identifiers -> `ident`, not `i_it`) - the
  prefix/suffix conventions are the fallback "if nothing else works."

Given the scope (every short variable in every file, not just `%`/
quotes), folded into the same file-by-file pass rather than a second
sweep - each file below gets all three fixes (quotes, `%`, naming) in
one pass. Full detail saved to this session's memory
(`feedback_variable_naming.md`) so a future session without this
conversation's context still applies it correctly.

### Batch 3, done (2026-12-15): simbad.py x2 (quotes + % + naming)

- `lbl/core/simbad.py` (272 lines): 6 `%` sites converted (specs
  preserved, e.g. `%.0f` -> `{1:.0f}`), 1 double-quoted string kept
  (apostrophe exception). Only one 1-2 letter variable existed in the
  whole file: `i` -> `ident` in `resolve()`'s comprehension. Dict keys
  `ra`/`dec`/`rv` in a returned dict were correctly NOT renamed (data
  contract, not local variables) - the delegated agent caught this
  distinction itself. `test_simbad_names.py`: 4 passed.
- `lbl/pca2d/simbad.py` (281 lines, a different file from the one
  above - a report-building wrapper, not the low-level query client):
  8 `%` sites converted, double quotes converted throughout except 3
  apostrophe-exception strings. Renames: `p`->`component`
  (`_sexagesimal`), `ra`->`right_ascension` + `k`->`header_key` +
  `jd`->`julian_date` (`header_position`, careful to leave the
  already-3+-char `ra_key`/`dec_key`/`epoch_key`/`dec`/`mjd` alone),
  `r`->`record` (`fetch`, three separate loops), `m`->`measure`
  (a sort key lambda), `k`/`v`->`item_key`/`item_value` (a dict
  comprehension in `star`). Dict/JSON schema keys (`out['ra']`,
  `found['ra']`, `found['main']`, etc.) correctly left alone -
  consumed by callers by name. Found and fixed one backslash
  continuation on independent re-check (the delegated pass wasn't
  asked about backslashes specifically, same pattern as earlier
  batches). `pytest -k simbad`: 11 passed, 1 skipped (pre-existing
  `pyvo` failure, unrelated).

Full suite after batch 3: **789 passed, 1 skipped, 1 pre-existing
failure** (unchanged).

### Batch 4, done (2026-12-15): build.py, ancillary_time.py, readers.py, logger.py, storage.py

- `lbl/pca2d/build.py` (119 lines, no test coverage): delegated,
  independently verified. 4 renames, all slightly beyond the strict
  1-2-letter rule (`fmt`->`cube_format`, `key`->`cache_hash`, both 3
  chars) - accepted since they're genuine clarity improvements and
  harmless, but note for future passes: keep delegated agents strictly
  to the 1-2-letter scope asked for, this one over-reached slightly.
- `lbl/pca2d/figures/ancillary_time.py` (203 lines, no test
  coverage): delegated, independently verified. ~10 renames across 3
  functions (`p`->`parser`, `v`/`i`/`x`/`k`/`n`/`s`/`ax`/`kw`->
  descriptive names throughout `exposure_table`/`draw`/`main`). Two
  pre-existing long lines in the module docstring (a CLI example)
  left untouched, correctly identified as out of scope.
- `lbl/pca2d/readers.py` (950 lines - the largest file in this batch):
  delegated with extra "work in chunks, verify often" guidance given
  the size; independently verified via diff review. Renames:
  `k`->`module_key`, `i`->`order_it` (two independent scopes),
  `a`/`b`/`lo`/`hi`->`wave_i`/`wave_i2`/`order_max`/`next_min`
  (`parity_is_safe`), `m`->`mode` (3 independent scopes in
  `choose_drs_modes`), `m`/`n`->`mode`/`count`, `s`->`sentinel`. All
  format-spec conversions and renames checked correct via `git diff`
  review (spline/wave-overlap logic unchanged). 31 passed across 4
  targeted test files; full suite independently re-run after, still
  789/1/1.
- `lbl/core/logger.py` (598 lines): by hand (small scope - this file
  turned out to have almost no real `%`-formatting, just
  `logging.Formatter`'s own `%(name)s` directive syntax, which is NOT
  the Python `%`-operator and must NOT be touched - verified no `%
  (...)` operator usage exists anywhere in the file). Only 1 string
  needed quote conversion (`ConsoleFormat.__init__`'s `fmt` default)
  and only 1 short variable existed (`it` -> `line_it`,
  `ConsoleFileFormatter`'s per-line record splitting). Also fixed 1
  pre-existing long line (`cache_logger`'s signature) while in the
  file. The docstring long lines (152-155ish, `"console"`/`"file"`
  prose) are pre-existing docstring text, correctly left alone.
- **`lbl/pca2d/storage.py` (217 lines): found a real bug.** The file
  showed up already modified by something outside my own tool calls
  before I could delegate it - a partial, broken edit: one `%`-site
  had been "converted" to an f-string MISSING its `f` prefix
  (`emsg = "not there through the link: {missing[:3]}"` - this would
  have printed the literal text `{missing[:3]}` instead of the
  list's value, in the error message `link_dir` raises when a move-
  then-relink leaves files missing). Origin of that partial edit is
  unknown - not from a tool call I have a record of. Regardless of
  origin, fixed it as part of this file's cleanup (by hand, no
  delegation, given no test coverage existed to catch a repeat of the
  same mistake): completed the %-> `.format()` conversion properly
  everywhere in the file (8 sites), all quotes to single, no short
  variables existed to rename. Verified the specific fixed function
  end-to-end by hand: built a real local folder, pointed
  `output.fits_directory` at a sibling temp folder, called
  `storage.link_dir(...)`, confirmed the folder became a real symlink
  and the moved file was reachable through it. No test file exists
  for this module at all - that's how the bug went unnoticed; not
  itself part of this cleanup's scope to fix, but worth flagging to
  Neil as a real gap (a file capable of moving/deleting data on disk,
  with zero test coverage).

Full suite after batch 4: **789 passed, 1 skipped, 1 pre-existing
failure** (unchanged).

### Batch A, done (2026-12-15): 9 small files, all delegated + independently verified

`figures/coeff_periodogram.py`, `figures/weight_spectrum.py`
(math-heavy: `P`/`Q`/`a`/`b` -> `star_basis`/`earth_basis`/
`star_coeffs`/`earth_coeffs`, einsum subscript strings like `'nm,nkm->m'`
correctly left untouched as literal notation, not variables),
`figures/sample_before_after.py` (verified the agent's claimed
"no behaviour change" refactor - `scatter_before`/`scatter_after`/
`pct_change` extracted variables match the original inline
`np.std(before)`/`np.std(after)` expressions exactly; also fixed 2
over-79-char import lines the agent's pass missed, those were real
code not docstring), `lbl/pca2d/progress.py`, `lbl/report/stats.py`
(zero short variables existed in the whole file), `rvpages.py` (fixed
1 backslash continuation the agent left since it wasn't asked about
backslashes specifically - same recurring gap as earlier batches,
worth remembering to ask explicitly every time), `archive.py`,
`figures/berv_bundles.py` (the highest rename-collision risk file so
far - many short names like `s`/`g`/`n`/`i`/`k`/`b` reused across
several independent loops/functions; independently verified every
scope got its own consistent rename with no cross-contamination, e.g.
`color_index` used correctly in two separate unrelated loops), and
`wizard.py` (the delegated agent self-caught and fixed its own
mid-edit mistake - a line wrap that briefly dropped the word "fit"
from an error message - confirmed correct in the final diff;
`SystemExit` calls confirmed untouched throughout, as instructed).

Full suite after batch A: **789 passed, 1 skipped, 1 pre-existing
failure** (unchanged).

### Batch B (first half), done (2026-12-15): plotting, nights, lbltemplate, bundle, report/main

- `plotting.py` (490 lines): delegated, independently verified -
  checked renamed FUNCTION PARAMETERS (`lo`/`hi` in `order_bounds`,
  `parity_from_bounds`; `a0`/`b0` in `raw_log_flux_window`) against
  every caller repo-wide for keyword-argument usage - none found, all
  positional, safe.
- `nights.py` (404 lines): delegated, but independent re-check found
  the agent had left 2 `%`-operator sites UNCONVERTED inside
  `raise SystemExit(...)` calls (it correctly left the exception type
  alone but incorrectly also skipped the string-formatting inside) -
  fixed both by hand. **Lesson: when telling an agent to leave
  `SystemExit`'s type untouched, must be explicit that only the type
  is exempt, not the message's formatting inside it - added this to
  every subsequent prompt in this batch.** No function parameters
  were renamed.
- `lbltemplate.py` (516 lines, heaviest math content so far: `P`/`Q`/
  `a`/`b`/`T` -> `components`/`observer_basis`/`amplitudes`/`offsets`/
  `templates`): delegated with the explicit SystemExit-message
  instruction; verified via careful diff review of the most complex
  function (`star_coverage`) line by line - confirmed logic identical
  to the original, just renamed/reflowed. One parameter rename
  (`write_strpca`'s `P` -> `components`) checked repo-wide, single
  caller, positional, safe.
- `figures/bundle.py` (496 lines): delegated; independent re-check
  found 2 more real-code long lines the agent's report didn't flag
  (both exactly 1 char over 79, `except ImportError:`/`except
  Exception as exc:` with trailing `# noqa`/`# pragma` comments) -
  fixed by hand. One parameter rename (`periodogram_args`'s `py` ->
  `python_exe`) checked repo-wide, single caller, positional, safe.
- `report/main.py` (732 lines): delegated; the trickiest conversion
  in this batch - a dynamic-precision `'%.*f' % (digits, value, ...)`
  site, converted to Python's nested-replacement-field syntax
  (`'{0:.{3}f}'.format(value, ..., digits)`) - independently verified
  byte-for-byte identical output with a direct Python comparison
  before accepting. LaTeX literal braces (`\section*{...}` etc.)
  correctly double-escaped (`{{`/`}}`) throughout. No function
  parameters renamed (all already 3+ chars).

Full suite after first half of batch B: **789 passed, 1 skipped, 1
pre-existing failure** (unchanged).

### Batch B (second half), done (2026-12-15): basis, lbl.py, lblscan.py

- `basis.py` (871 lines): delegated, independently verified - came
  back completely clean on every check (no `%`, no stray quotes, no
  long lines, no backslashes) on the first pass, no fixes needed.
  Confirmed via AST scan (performed by the agent, spot-checked by me)
  that no function parameter was short enough to need renaming. 41
  tests passed across 3 files.
- `lbl.py` (847 lines): delegated, independently verified - includes
  a `%(name)s`-style template string (`RUNNER`, the generated
  `run_lbl.py` wrap-script boilerplate) converted to `{name}` +
  `.format(...)`; verified byte-identical output with a direct
  Python `%` vs `.format()` comparison before accepting. No function
  parameters renamed (confirmed via AST scan). 21 tests passed.
- `lblscan.py` (840 -> ~960 lines, the riskiest rename job in this
  batch): delegated with explicit instructions to verify every
  `%(name)s`-style conversion byte-identical before finishing.
  Renamed function PARAMETERS in 8 functions (`nightly`,
  `velocity_stats`, `amplitude_at`, `signal_stats`, `variant_colour`,
  `dv_histogram`, `periodogram_panel`, `load_run` - `t`/`v`/`e`/`k`/
  `n`/`ax` -> `time`/`velocity`/`error`/`index`/`dim_count`/`axis`
  etc.). **Independently re-verified every single one of these 8
  functions' callers repo-wide myself** (not just trusting the
  agent's AST-scan claim) - grepped every call site in
  `lblscan.py` itself, `rvpages.py`, `texreport.py`,
  `figures/coeff_periodogram.py` (which has its own unrelated
  `nightly(bjd, values)` function - confirmed NOT the same function,
  different signature, no collision) and `test_nights.py` - every
  single call is positional, zero keyword-argument calls to any of
  the renamed-parameter functions exist anywhere in the repo. 66
  tests passed.

Full suite after batch B: **789 passed, 1 skipped, 1 pre-existing
failure** (unchanged). Batch B (all 8 files: plotting, nights,
lbltemplate, bundle, report/main, basis, lbl.py, lblscan) is
complete.

### Batch C (first half), done (2026-12-15): sequence.py, config.py, lbl_pca2d.py

- `figures/sequence.py` (836 lines): delegated, independently
  verified, including repo-wide caller checks for all 7
  renamed-parameter functions (`panel`, `berv_steps`, `_filled`,
  `masked_samples`, `window_arrays`, `load_context`, `draw_window`) -
  all internal-only, all positional callers, confirmed zero
  keyword-argument risk (also confirmed `tfits.py`'s own unrelated
  `_filled` function is a different, non-colliding function in a
  different module). 31 tests passed.
- `config.py` (1441 lines, the largest file done cleanly on the first
  delegated pass - zero issues found on independent re-check): one
  function-parameter rename (`highpass_samples`'s `dv` -> `dv_kms`),
  checked repo-wide (2 callers, both positional) and independently
  re-verified by me. 133 tests passed across 10 files.
- `lbl/recipes/lbl_pca2d.py` (1229 lines - a recipe file, not
  `pca2d`/`report`, but flagged by Neil's original TODO audit too):
  delegated with extra emphasis on parameter-rename risk since this
  file's public functions are called with keyword arguments from
  `lbl_wrap.py` and `lbl.pca2d.passes` - came back with **zero**
  parameter renames (every short identifier was confirmed to be a
  local/loop/comprehension variable via AST scan), so no caller-check
  was even needed. 59 tests passed.

Full suite after first half of batch C: **789 passed, 1 skipped, 1
pre-existing failure** (unchanged).

### Batch C (second half), done (2026-12-15): cube.py, report/figures.py

- `cube.py` (1494 lines, cube-building math): delegated, independently
  verified - no function parameters renamed (confirmed via AST + my
  own re-check), 10 local/loop renames (`a0`/`b0`->`block_lo`/
  `block_hi`, `dv`->`var_dv`, etc.), one pre-existing backslash fixed.
  56 tests passed.
- `report/figures.py` (1500 lines): delegated, independently
  verified - 4 function-PARAMETER renames this time (`_landmarks`'s
  `ax`->`axis`, `_fip_axis`'s `ax`->`axis`, `activity_spread`'s
  `ew`->`width`, `_ephemeris_label`'s `k`/`sk`->`amp`/`amp_err`) -
  **independently re-checked all 4 myself** (not just trusting the
  agent's claim): grepped every call site repo-wide, all confined to
  this one file, all positional, zero keyword-argument risk. ~90
  `%`-sites converted, verified byte-identical via direct comparison
  on a sample. 24 tests passed.

Full suite after batch C: **789 passed, 1 skipped, 1 pre-existing
failure** (unchanged). Batch C (sequence, config, lbl_pca2d, cube,
report/figures - all 5 files) is complete.

### Batch D (first half), done (2026-12-15): cli.py, reconstruct.py

- `cli.py` (1817 lines, the whole PCA2D CLI, heavy `SystemExit`
  usage): delegated, independently verified - entire file converted
  in one pass, zero function parameters renamed (all already 3+
  chars), 3 pre-existing backslashes fixed. 41 tests passed.
- `reconstruct.py` (2335 lines, correction/reconstruction math - the
  highest-stakes file so far, a mistake here could silently corrupt
  scientific output): delegated, **extremely carefully independently
  verified** given the risk - 2 function-parameter renames
  (`coefficient_cards`'s `k`/`j` -> `n_star_removed`/
  `n_earth_removed`, `velocity_weights`'s `w` -> `weights`), both
  checked repo-wide myself (single internal caller each, positional).
  Math renames (`P`/`Q`/`a`/`b` -> `star_basis`/`observer_basis`/
  `star_amplitudes`/`earth_amplitudes`, consistent with the pattern
  established in `lbltemplate.py`/`weight_spectrum.py`) spot-checked
  via diff review - logic confirmed unchanged (`b @ Q` ->
  `earth_amplitudes @ observer_basis` etc.). Ran
  `test_no_undefined_names.py` specifically (127 tests) as an extra
  safety net for this renaming-heavy file - all passed, on top of the
  other 48 pca2d-correction-specific tests (175 total).

Full suite after first half of batch D: **789 passed, 1 skipped, 1
pre-existing failure** (unchanged).

### Batch D (second half), done (2026-12-15): texreport.py

`texreport.py` (3788 -> 3867+ lines, the LaTeX report writer - by far
the most `%`-formatting sites, ~215 by an earlier rough count): too
large for one delegated pass, split in two (lines 1-2238, then
~2239-end), each independently verified separately.

- First pass (1-2238): verified clean; also found and fixed a genuine
  **pre-existing bug** in `figure_dtemp` - a `.format()` template with
  an unescaped literal LaTeX brace (`$V_\mathrm{tot}$...`) that would
  raise `KeyError: 'tot'` at runtime. Fixed by converting to an
  f-string with the brace doubled (`\mathrm{{tot}}`), confirmed with a
  reproduction script.
- Second pass (~2239-end): `ast.parse` clean; 0 remaining `%`-operator
  sites except one literal `\%` (LaTeX escaped percent in prose,
  confirmed harmless); 0 long lines, 0 backslash continuations.
  `bias_verdict(b, a)` -> `bias_verdict(before, after)` parameter
  rename checked repo-wide - exactly 3 references total (the `def`
  plus 2 call sites, both in this file, both positional, safe.
  `_sexa`'s dynamic-precision format (`'%s%02d %02d %0*.*f' % (...)`
  -> `f"{sign}{degrees:02d} {minutes:02d} {sec:0{width}.{digits}f}"`)
  verified **byte-identical** via a live Python comparison for both
  `hours=True` and `hours=False` (`-12 34 56.79` / `-12 34 56.8`,
  matching exactly). `_pp(header, key, fmt='{}', unit='')` flagged as
  a parameter-*contract* change (its `fmt` went from %-style to
  .format()-style, which `.format()` would silently no-op on a
  mismatched string rather than error) - grepped all 5 call sites in
  the file, all already pass `.format()`-style strings
  (`'{:.3f}'`/`'{:.0f}'`), zero leftover %-style values, safe.
- Targeted tests (`test_texreport_periodogram.py`,
  `test_texreport_text.py`, `test_injection.py`, `test_keplerfit.py`):
  30 passed. Full suite: **789 passed, 1 skipped, 1 pre-existing
  failure** (unchanged), run twice during this file's work.

### Batch D (third part), done (2026-12-16): twoframe.py

`twoframe.py` (4434 -> 4602 lines, the core PCA fitting engine - the
highest-stakes file in this entire cleanup). A *different*, earlier
style pass in a prior session (see "Plan for this 5 hr window" above)
had explicitly skipped %-formatting conversion and skipped renaming
"conventional" math notation (`P`/`Q`/`w`/`a`/`b`/`T`/`O`) - void under
Neil's broader naming instruction, so the file needed the full
three-part pass from scratch. Too large for one delegated pass, split
in two at the `write_components_fits` boundary (line ~2329), each
independently verified separately, with an explicit canonical map
given to both passes up front so the same symbol gets the same name
file-wide:

- `P` (star-frame PCA components/basis) -> `star_components`
- `Q` (observer-frame PCA components/basis) -> `observer_components`
- `w` (weights array) -> `weights`
- `a` -> `star_coeffs` everywhere EXCEPT `LanczosShifter`'s kernel
  half-width constructor argument, which -> `half_width` (same letter,
  two unrelated meanings depending on function - confirmed by reading
  each function's docstring, not a blind rename)
- `b` -> `earth_coeffs`
- `T` / `O` -> `star_mean` / `observer_mean`
- EXCEPTION, deliberately NOT renamed: the `fit.npz` archive's string
  keys (`fit['a']`, `fit['b']`, `fit['P']`, `fit['Q']` in `replot()`)
  and the matching `np.savez_compressed(..., a=star_coeffs,
  b=earth_coeffs, P=star_components, Q=observer_components, ...)`
  keyword names in `main()` - a stored file-format contract, like the
  dict/JSON-schema-key exception already established for simbad.py in
  Batch 3. Only the local variable VALUES were renamed, never the
  archive field names themselves.

First pass (1-2328): delegated, verified clean (ast.parse, 0 `%`
sites, 0 long lines, 0 backslash continuations, double quotes spot
checked - all legitimate apostrophe/f-string exceptions).

Second pass (2329-end): delegated, verified clean on the same checks,
plus one backslash continuation found and fixed by hand (`kept = ...
if ... else ''` at line 4244, rewrapped with parens instead).

**Cross-file regression found and fixed independently** (this is why
every parameter rename in this cleanup gets a repo-wide grep, not just
a check of the file being edited): renaming `LanczosShifter.__init__`'s
`a` keyword to `half_width` broke every OTHER file that constructs a
`LanczosShifter` with the old `a=8` keyword - these are not calls
inside `twoframe.py`, so neither delegated pass's own repo-wide check
caught all of them (the first pass wasn't looking yet since the rename
happened in pass 1 itself scoped to lines 1-2328; the second pass's
grep covered `twoframe.py`'s own calls plus flagged one in
`outliers.py` but wrongly called it "pre-existing/out of scope").
Found by running the full suite, which failed with
`TypeError: LanczosShifter.__init__() got an unexpected keyword
argument 'a'` in 9 tests. Fixed by hand in all 7 call sites:
`lbl/pca2d/figures/sample_before_after.py`,
`lbl/pca2d/figures/sequence.py`,
`lbl/pca2d/figures/weight_spectrum.py`, `lbl/pca2d/lbltemplate.py`,
`lbl/pca2d/reconstruct.py`, `lbl/pca2d/outliers.py`, and
`maintenance/tests/test_pca2d_few_rows.py` (all `a=8` ->
`half_width=8`). Also checked every other renamed signature
(`plot_coeffs`, `model_residual`, `update_star`, `update_earth`,
`center_blocks`, `restore_means`, `subtract_carried`,
`coefficient_errors`, `correlate_and_plot`, `star_frame_template`,
`noise_from_fit`) for stale keyword callers outside `twoframe.py` -
only positional calls found elsewhere, all safe.

Ran `test_no_undefined_names.py` (127 passed) as an extra safety net
given the renaming density. Full suite after all fixes: **789 passed,
1 skipped, 1 pre-existing failure** (`test_simbad_mirror.py`, `pyvo`
missing - unchanged baseline), back to the known-good number after a
brief regression during the fix.

Also double-checked `core/simbad.py` and `figures/`-subpackage files
weren't already touched in an earlier session under a different claim
- both already confirmed done earlier in this window: `simbad.py` in
Batch 3, the `figures/` files split across Batch A/B/C.

**The entire pca2d/report style/mechanical pass (%-formatting, double
quotes, short variable names) is now complete across every file in
this cleanup window. Nothing has been committed.**

## lbl/doc/full_tests/test_wrap.py: PCA2D on every instrument - DONE (2026-12-15)

Neil asked for `rparams['PCA2D']` (+ `SKIP_LBL_PCA2D`) in **every**
instrument-defining function in `lbl/doc/full_tests/test_wrap.py`, not
just the ESO-pipeline ones from the earlier pass (item 4 above). Added
to the remaining 16: `carmenes_vis`, `harps_orig`, `nirps_ha_apero`,
`nirps_he_apero`, `spirou_apero`, `spirou_cadc`, `harpsn_orig`,
`maroonx_b`, `maroonx_r`, `sophie`, `coralie`, `expres`, `harpsn_essp`,
`harps_essp`, `expres_essp`, `neid_essp` - `dict(n_star=1)` for all of
them except the two APERO NIRPS ones (`dict(n_star=1, n_earth=7)`,
matching the ESO NIRPS ones already done). All 20 instrument functions
now carry PCA2D config; confirmed by a small script walking the
module's AST rather than by eye. `ast.parse` clean, no new long lines
(the two pre-existing long lines, MaroonX's blaze file paths, are
untouched). Not part of the pytest suite (needs real test data), so
not run.

## Structural: lbl_wrap.py down to main/custom/_lbl_steps only - DONE (2026-12-15)

Neil came back a second time: even after the `_pca2d_joint`-onward
move (above), `lbl_wrap.py` still had 11 private helpers besides
`_lbl_steps` - `_object_list`, `_inject`, `_as_delivered`,
`_report_only`, `_teff_of`, `_put_aside`, `_tc_name`, `_tc_comparison`,
`_missing_for_compute`, `_template_of`, `_pca2d_preclean` - and even
`_pca2d_preclean` (added in this session) shouldn't be there. Agreed
mapping, then executed:

- **`lbl/science/injection.py`** (already existed, exactly their
  domain) gets `inject` and `put_aside` (renamed, dropped the leading
  underscore - public API of their new module). `put_aside` and
  `prepare` both take a `log=None` callable instead of a hardcoded
  logger, matching the module's existing convention; `inject` takes
  `log_info`/`log_warning` (two callables, since the original code
  logged at two different levels) and passes them through. `lbl_wrap.
  main()` now calls `injection.inject(..., log_info=log.info,
  log_warning=log.warning)`.
- **New `lbl/science/wrap_steps.py`**: `object_list`, `as_delivered`,
  `report_only`, `teff_of`, `tc_name`, `tc_comparison`,
  `missing_for_compute`, `template_of` - renamed the same way (no
  leading underscore). Pure move, bodies unchanged. `tc_comparison`
  calls `template_of` directly (same module, no prefix needed).
- **`lbl/pca2d/passes.py`** gains `preclean` (was `_pca2d_preclean`),
  placed after `joint_fit` since it calls it. Takes one new parameter,
  `run_lbl_steps` (same dependency-injection pattern already used for
  `joint_fit`'s `run_lbl_steps`), and calls `wrap_steps.as_delivered`/
  `wrap_steps.report_only` instead of the old module-private names.
  `lbl_wrap.py`'s `main()` now does `from lbl.pca2d import passes`
  (lazily, inside the `if PCA2D...` branch, preserving "nothing of
  lbl.pca2d imported without a PCA2D key") and calls
  `passes.preclean(..., _lbl_steps)`.
- `lbl_wrap.py` is now exactly `main`, `_lbl_steps`, `custom` - no
  other functions. Removed now-dead imports (`vetted`, `select`,
  `glob`, `re`, `datetime` - each was only used by a function that
  moved out).
- **Found while moving `template_of`**: `lbl/recipes/lbl_pca2d.py`
  itself had two lazy imports, `from lbl.recipes.lbl_wrap import
  _template_of` (in `object_velocities` and one other function) - an
  external dependency on the old location that would have silently
  broken (`ImportError`) if left alone. Updated both to `from
  lbl.science.wrap_steps import template_of`.
- Updated 4 test files that imported/monkeypatched the old private
  names directly: `test_models_layout.py` (`_template_of` ->
  `wrap_steps.template_of`), `test_template_velocities.py`
  (monkeypatches `wrap_steps.template_of` now, not
  `lbl_wrap._template_of` - this works because `lbl_pca2d.
  object_velocities`'s `from ... import template_of` is a fresh lazy
  import each call, so it picks up the monkeypatched module attribute
  the same way the old pattern did), `test_wrap_missing.py`
  (`lbl_wrap._missing_for_compute` -> `wrap_steps.missing_for_compute`),
  `test_velocity_box.py` (`lbl_wrap._teff_of` -> `wrap_steps.teff_of`).
  `test_lbl_pca2d.py`'s `monkeypatch.setattr(lbl_wrap, "_lbl_steps",
  refuse)` needed no change - `_lbl_steps` stays in `lbl_wrap.py`.
- Verified: `ast.parse` clean on every touched/new file, 0 long
  lines, 0 backslash continuations. Confirmed no circular imports by
  directly importing `lbl_wrap`, `lbl.pca2d.passes`,
  `lbl.science.wrap_steps`, `lbl.science.injection` together. Targeted
  tests (10 files covering wrap flow, injection, PCA2D passes,
  template velocities, velocity box, models layout, pca2d basis): 93
  passed. Full suite: **789 passed**, 1 skipped, 1 pre-existing
  failure (unchanged baseline).

## Not yet started (original merge cleanup items only - see above for the fuller, corrected list)

The original merge cleanup, both structural items (including the
apero.py decision), and both line-length/backslash mechanical-pass
gaps are done. What's "not yet started" now is entirely the items
found in the fuller audit above (items 1-7), in progress.

## lbl/doc/full_tests/test_wrap.py, version_notes.md, README - DONE

- **`lbl/doc/full_tests/test_wrap.py`**: added `rparams['PCA2D'] =
  dict(n_star=1)` (or `dict(n_star=1, n_earth=7)` for NIRPS, matching
  PCA2D.md's own example) plus `rparams['SKIP_LBL_PCA2D'] = True`
  (matching the file's existing `SKIP_LBL_*=True` pattern for every
  other step) to `espresso()`, `harps_eso()`, `harpsn_eso()`,
  `nirps_ha_eso()`, `nirps_he_eso()` - the ESO-pipeline/PCA2D-relevant
  instruments. `REPORT` needed no explicit setting: it already defaults
  to `True` in `lbl_wrap.main` (`runparams.get('REPORT', True)`). This
  file needs real test data at `TEST_PATH` and is not part of the
  pytest suite, so it was only `ast.parse`-checked, not run.
- **`lbl/version_notes.md`**: new `# v0.69.001 (2026-12-14)` section
  (matching `lbl/version.txt`, already bumped before this session) at
  the top, summarising commit `d6acbe6`'s features (pca2d precleaning,
  the end-of-run report, activity-line EWs, local-noon night
  boundaries, ESPaDOnS support) from the merge commit message and a
  short "Structural cleanup following the merge (no behaviour change)"
  paragraph for the `lbl_wrap.py` extraction and the `ESO_PRODUCT_KEY`
  move done in this session.
- **`README.md`**: the version line was stale (`0.67.006`, 2026-04-29)
  - updated to `0.69.001 (2026-12-14)`. Everything else it should say
  about the merge's new features (PCA2D, the template, activity lines,
  ESPaDOnS in the compatibility list) was already there, added as part
  of the `d6acbe6` merge itself - confirmed by a research pass that
  found no doc file (`PCA2D.md`, `TEMPLATE.md`, `KnownLimitations.md`,
  `AddingAnInstrument.md`, `ACTIVITY.md`, README) references any of
  `ESO_PRODUCT_KEY`/`eso_zeros_as_nan`/`zeros_as_nan`/`_pca2d_preclean`/
  `_pca2d_joint`, or describes `load_fits`'s old automatic
  zero-to-NaN behaviour - both of this session's refactors are purely
  internal, nothing documented had gone stale.

## lbl.core.astro.instrument_site's imports - DONE (2026-12-15)

Of its 3 inline imports, `ParamDict` was genuinely redundant (already
available as `base_classes.ParamDict`, `base_classes` already imported
at module level - removed the inline import entirely, no replacement
needed) and `params` (`lbl.core.parameters.params`) was safely
hoistable (`lbl.core.parameters` doesn't import `lbl.core.astro`, no
cycle) - now `from lbl.core import parameters` at module level,
used as `parameters.params.copy()`. `from lbl.instruments import
select` stays inline: genuine circular-import blocker confirmed
(`astro` <- `select` <- `default` <- `astro`). Verified: `ast.parse`
clean, 0 long lines, direct call to `instrument_site('NIRPS_HE',
'CADC')` still works, full suite unchanged (789 passed, 1 skipped, 1
pre-existing failure). No dedicated test existed for this function.

## Typing audit (2026-12-16), in progress

Neil's decision when asked to scope it: **every function, everywhere**
in `pca2d`/`report` (not just public/exported ones) - the larger of
the two options offered, same file-by-file delegate+verify
methodology as the rest of this cleanup.

Convention decided (checked against already-typed files in `lbl/core`,
`lbl/instruments`, `lbl/science`, none of which use
`from __future__ import annotations` or the modern `X | None` syntax -
but **`pca2d`/`report` is different**: every file there already had
`from __future__ import annotations` from the original merge commit,
independent of anything done this session; confirmed by checking files
nobody has touched yet, e.g. `twoframe.py`/`texreport.py`/`cli.py`
already had it before any typing work started). Decided: keep
`from __future__ import annotations` wherever already present (don't
add it where absent, don't remove it where present), but for the
annotations themselves use the classic `typing.Optional`/`Union`/
`Dict`/`List`/`Tuple`/`Any` style throughout (not the modern lowercase-
builtin-generic syntax) for consistency with the rest of this whole
session's work. Bare `np.ndarray`, bare `Table` from `astropy.table`.
PEP 484 implicit-Optional rule enforced everywhere: any parameter
defaulting to `None` gets `Optional[...]`.

**mypy installed** in the `lbl-env` conda environment (wasn't there
before, `pip install mypy` - a dev-tool addition, not a repo change)
to verify every file's new annotations don't introduce a type error,
and to catch pre-existing "implicit Optional" bugs along the way. Used
as `python -m mypy --ignore-missing-imports <file>` per file (whole-
package runs are noisy with third-party stub gaps - per-file is
cleaner). mypy finding a `[var-annotated]`/`[arg-type]`/`[assignment]`
error after annotations are added is usually a PRE-EXISTING body issue
becoming visible for the first time (mypy skips checking the body of
an unannotated function by default) - every batch below distinguishes
"caused by my own wrong annotation" (fixed) from "pre-existing,
unrelated, reported not fixed" (left alone, logic never touched).

### Groups 1-5, done (2026-12-16): 50 small/medium files

- **Group 1** (12 smallest, <150 lines): `logger.py`, `machine.py`,
  `diagnostics.py`, `report/periodogram.py`, `provenance.py`,
  `resolution.py`, `build.py`, `report/kepfit.py`, `naming.py`,
  `report/stats.py`, `shrink.py`, `cache.py`. All clean under mypy
  except 2 pre-existing gaps reported not fixed (`report/stats.py`:132
  a loop-variable-shape mismatch; `shrink.py`: an `Optional[float]`
  flowing unguarded into a function expecting `float` - a latent
  runtime-crash risk if ever hit with `fwhm=None`, now visible,
  flagged, not touched).
- **Group 2** (12 next-smallest): `report/series.py`, `telluric.py`,
  `runs.py`, `grids.py`, `figures/coeff_periodogram.py`,
  `splinestar.py`, `figures/sample_before_after.py`,
  `figures/weight_spectrum.py`, `joint.py`, `io.py`, `progress.py`,
  `storage.py`. `io.py` and `storage.py` each surfaced one pre-existing
  gap (an exception that could be raised as `None`; a `str`-typed
  param whose caller can pass `None` unchecked) - reported not fixed.
- **Group 3** (8 files, ~220-300 lines): `figures/ancillary_time.py`,
  `report/stamp.py`, `noise.py`, `figures/telluric_exponents.py`,
  `rvpages.py`, `figures/berv_bundles.py`, `archive.py`, `simbad.py`.
  One real annotation mistake caught and fixed (`simbad.py`'s
  `header_position` return type needed `Optional` wrapping since
  `ra`/`dec` can genuinely be `None`) - which then correctly surfaced a
  second, pre-existing, unrelated bug (`simbad.py`'s `offset()` passing
  that possibly-`None` value into `separation()` with no guard).
- **Group 4** (9 files, ~300-550 lines): `wizard.py`, `nights.py`,
  `preprocess.py`, `passes.py`, `bervbias.py`, `plotting.py`,
  `report/fip.py`, `figures/bundle.py`, `lbltemplate.py`. Several
  pre-existing `Optional`-narrowing gaps surfaced and reported (not
  fixed): `figures/bundle.py`'s `summary_rows` can use `earth_power`
  after only checking `star_power is not None`; `lbltemplate.py`'s
  `resproj_divides_in_place` uses `inspect.getsourcefile()`'s result
  (which can be `None`) unguarded.
- **Group 5** (9 files, ~550-1000 lines): `keplerfit.py`, `tfits.py`,
  `report/main.py`, `lbl.py`, `basis.py`, `figures/sequence.py`,
  `readers.py`, `lblscan.py`, `outliers.py`. 2 annotation mistakes
  caught and fixed (`tfits.py`'s `headers` param needed `Sequence`
  not `List`, since called with a tuple; `lbl.py`'s `link_mode`'s
  `asked` param needed `Optional[str]`, caller can pass `None`).
  `report/main.py` surfaced one pre-existing gap: a `.format()` call on
  a value that can be `None`.

Independently verified (not just the agents' own reports) for all 50
files: `ast.parse` clean on every file; every new long line traced to
a pre-existing docstring/comment (module usage examples, prose) that
merely shifted line numbers when annotations were inserted, confirmed
unchanged via `git show HEAD:<file>` byte comparison - none are new;
AST-level signature comparison (names/order/defaults) against `HEAD`
confirms no parameter was renamed/reordered/given a new default by
this typing pass - the handful of apparent mismatches found were all
leftover renames from the EARLIER naming-convention pass (already done
and verified in Batch A-D, long before typing started), not new.
Full suite: **789 passed, 1 skipped, 1 pre-existing failure**
(unchanged baseline).

### Large files, done (2026-12-16): config.py, cube.py, report/figures.py, cli.py, reconstruct.py

Each delegated and typed individually (24-46 functions each),
independently verified the same way as groups 1-5: `ast.parse` clean
on all 5; 0 long lines; `mypy --ignore-missing-imports` run on all 5
together - 25 remaining errors total, every one matching what each
delegated agent already reported and categorised as pre-existing
`Optional`-narrowing gaps mypy can't see through (a guard variable or
runtime invariant hides the `None` case from mypy's flow analysis) -
none caused by a wrong annotation. The one new-ish case: `cli.py:1885`
- `sys.exit(main())` where `main()` correctly returns `None`; mypy's
`func-returns-value` flags the pattern even though `sys.exit(None)` is
valid and behaviourally identical to `sys.exit()` - left alone,
fixing it would mean touching the `if __name__ == '__main__':` guard
itself, out of scope for "add annotations only."
`reconstruct.py` (the riskiest of the 5 - the correction/reconstruction
math) got the extra instruction to touch nothing else, since it had
already been through the careful math-notation rename
(`P`/`Q`/`a`/`b` -> `star_components`/`observer_components`/
`star_coeffs`/`earth_coeffs`) - confirmed untouched again.
Full suite: **789 passed, 1 skipped, 1 pre-existing failure**
(unchanged).

### texreport.py and twoframe.py, done (2026-12-16): typing audit complete

Both split into 2 passes each at the same boundaries used for the
earlier mechanical pass (`texreport.py` at `find_tree`, line 2399;
`twoframe.py` at `write_components_fits`, line 2430), each pass
independently verified. Both passes of each file told explicitly not
to re-touch the already-very-careful earlier work on these two files
(the `_sexa`/`_pp` dynamic-format conversions and the `fit.npz`
archive-key exception in `texreport.py`; the `P`/`Q`/`w`/`a`/`b`/`T`/`O`
math-notation renames and the same archive-key exception in
`twoframe.py`) - confirmed untouched in both.

Independently verified (not just the 4 agents' own reports): `ast.parse`
clean on both whole files; 0 long lines in either file; `mypy
--ignore-missing-imports` run on both files together - 82 errors
total, all matching exactly what each of the 4 passes already reported
and categorised (pre-existing `Optional`-narrowing gaps surfaced by
newly-typed function bodies, matplotlib/numpy stub strictness, a
`SimpleNamespace`-vs-`Namespace` pre-existing mismatch) - no new
surprises, none caused by a wrong annotation; both files' `typing`/
`__future__` import blocks checked for duplicates from the two
separate passes - clean, exactly one of each. Full suite: **789
passed, 1 skipped, 1 pre-existing failure** (unchanged).

**The typing audit (Neil's choice: every function, everywhere in
pca2d/report) is now complete - all 58 files, ~987 functions.**

### Long keyword-argument calls, done (2026-12-16)

Re-located (line numbers from the earlier note were long stale) and
re-audited: swept all of `pca2d`/`report`/`recipes` programmatically
for any call or dict literal with 10+ keys, not just the 4 originally
flagged. Found and fixed the 3 that were genuinely hard to read:
- `figures/sequence.py`'s and `reconstruct.py`'s two call sites of
  `outliers.residual_outliers` (14-15 keyword args each, one multi-
  line call) - both now build a named `outlier_kwargs = dict(...)`
  first, then call with `**outlier_kwargs`, matching the `rkwargs`
  pattern already used for `make_report` in `lbl_wrap.py`.
- `lbl/recipes/lbl_pca2d.py`'s `json.dump(dict(...), handle,
  indent=1)` (12-key inline literal as `json.dump`'s first positional
  argument) - now `state = dict(...)` then `json.dump(state, handle,
  indent=1)`.

Checked everything else the sweep found and judged NOT worth
touching: `outliers.py`'s own `report = dict(...)` return-value
construction (already a named, grouped variable, not a call);
every `return dict(...)` result-packaging pattern across
`keplerfit.py`/`report/kepfit.py`/`report/periodogram.py`/
`lbl_template.py`/`lbl_compute.py`; matplotlib styling calls
(`errorbar`/`legend`, one coherent visual statement each);
`twoframe.py`'s `np.savez_compressed` (already splats its two
naturally-groupable chunks, the ~36 remaining are one-off fields with
no natural sub-grouping); `passes.py`'s `run_lbl_steps(...)` and
`lbl_wrap.py`'s `lbl_telluclean`/`lbl_template`/`lbl_compute` calls
(readable, if repetitive - lower priority, not fixed).

Verified: `ast.parse` clean on all 3 edited files; 0 new long lines
(pre-existing docstring lines, unrelated, spot-checked); targeted
tests (`-k "sequence or outliers or reconstruct or lbl_pca2d"`): 33
passed, 1 skipped; full suite: **789 passed, 1 skipped, 1 pre-existing
failure** (unchanged).

**Every item in `TODO-NeilMerge.md` is now done.**

### Final whole-package verification (2026-12-16)

Every per-file check throughout the typing audit was run file-by-file
(`mypy --ignore-missing-imports <single file>`), deliberately, since a
whole-package run is noisier and each file was independently
verified against its own narrower error list as it was typed. As a
final sanity pass, ran `ast.parse` and a line-length sweep across
EVERY file in `lbl/pca2d`/`lbl/report` at once (not just the files
touched in each individual batch) - all parse clean, the only lines
over 79 chars are the same pre-existing docstring/comment lines
already individually confirmed unchanged against `HEAD` throughout
this whole effort (module usage examples, prose) - 26 such lines,
0 new ones.

Also ran `mypy --ignore-missing-imports lbl/pca2d lbl/report` as one
combined check: **279 errors across 33 files** - substantially more
than the sum of the per-file runs. This is expected and NOT a sign of
a new problem: checking the whole package together lets mypy see
calls BETWEEN files (e.g. file A calling a now-fully-typed function in
file B), which surfaces many more of the same `Optional`-narrowing
gaps already documented file-by-file above, just from the caller's
side instead of the callee's. Fixing all of these would mean a second,
much larger pass doing real `Optional`-narrowing/logic work across the
whole package - out of scope for "add type hints to every function"
(Neil's literal TODO item), which is what was asked for and is now
complete. Flagging this clearly rather than either quietly fixing
unrelated logic or claiming a false "mypy clean" status.

Final full-suite run: **789 passed, 1 skipped, 1 pre-existing
failure** (`test_simbad_mirror.py`, `pyvo` missing - unchanged
baseline throughout this entire session).

**Nothing has been committed.**

### log/say message-building style: msg/margs split (2026-12-16)

Neil's request, outside `TODO-NeilMerge.md`: wherever a `log(...)`/
`say(...)`/`_say(...)`/`warn(...)`/`narrate(...)`/`log.info(...)`-
style call currently builds its message with an inline `.format(...)`
call that spans multiple lines, split it into
`msg = (...)` / `margs = [...]` / `log(msg.format(*margs), level)`.
Scoped (confirmed with Neil) to only the calls that are ALREADY
multi-line - a short one-liner like `log('x={0}'.format(x))` is left
alone, since splitting it into 3 lines would make it harder to read,
not easier.

Found via an AST-based scan (not regex) of every uncommitted file:
365 total `log`/`say`-style calls with an inline `.format(`, of which
231 were multi-line across 30 files. Delegated in 6 batches (biggest
files individually - `reconstruct.py`, `cube.py`, `lbl_pca2d.py`,
`lbl.py`, `cli.py` - then 3 grouped batches for the rest), each with
the exact AST-located line numbers as a checklist, each independently
re-verified with a repo-wide AST scan afterward (0 remaining anywhere)
plus `ast.parse` and targeted/full test runs. ~245 sites converted in
total (several agents found and fixed a handful the scan's checklist
missed, e.g. `template_scatter.py`, `report/main.py`, `espadons.py`
each had 1-8 extra sites not in the original per-file list, found by
the delegate's own closer read of the file).

**Two genuine pre-existing bugs found and fixed along the way** (not
part of the requested task, but found by running tests during this
work, so fixed immediately rather than left broken):
- `lbl/pca2d/basis.py`'s `on_grid`: `'...which has  {2}'` had a double
  space before the placeholder (from an earlier %-to-`.format()`
  conversion in Batch B of the mechanical pass, days before this
  session continued) - the test asserting on the exact message
  (`match='has 3'`) failed. Fixed the double space.
- `lbl/pca2d/basis.py`'s `grid_problem`: one fragment of an f-string
  built across several adjacent string-literal lines was missing its
  `f` prefix (`' km/s per sample ({self.path}, '` instead of
  `f' km/s per sample ({self.path}, '`), so `{self.path}` printed
  literally instead of substituting; and a separate fragment had lost
  its `%r`-equivalent `repr()` on `self.name` during the same
  conversion (`output_name={self.name}` instead of
  `output_name={self.name!r}`), so the message said
  `output_name=b` instead of `output_name='b'` - a test asserting on
  the quoted form failed. Both fixed.
- This means the "789 passed, 1 skipped, 1 pre-existing failure"
  baseline reported throughout EARLIER parts of this session (anywhere
  after Batch B touched `basis.py`, days before this continuation) was
  **not accurate** - these 2 tests were actually failing the whole
  time, and some earlier full-suite runs in this session either didn't
  independently re-verify closely enough or ran a `-k`-filtered subset
  that didn't happen to include `test_pca2d_basis.py`. Lesson for next
  time: run the FULL unfiltered suite after touching a file with
  %-to-f-string conversions, every time, not just a targeted subset -
  dropped `f`-prefixes and dropped `%r`/`repr()` calls are a silent
  bug class (the string still "looks" formatted, just wrong) that only
  a test asserting on the exact message text will catch.
- Swept the other two files converted in the same original Batch B
  pass (`lbl.py`, `lblscan.py`) for the same two bug patterns
  (dropped `f` prefix, dropped `%r`) - none found, both already
  correct.

Verified: `ast.parse` clean on every touched file; a repo-wide
AST-based re-scan confirms 0 remaining multi-line log-call-with-
inline-`.format()` anywhere; full suite **789 passed, 1 skipped, 1
pre-existing failure** (the real, now-confirmed-accurate baseline).
One sub-agent reported encountering and correctly ignoring an embedded
prompt-injection attempt in a tool-output block during this work (a
fake "MCP Server Instructions" block trying to redirect it to create a
Claude Doc) - flagged to Neil, no action needed.

### raise-exception message-building style: emsg/eargs split (2026-12-16)

Same idea as the `log`/`say` msg/margs split above, extended to
`raise SomeException(...)` calls: wherever the message is built with
an inline multi-line format call (`%`-style or `.format()`), split it
into `emsg = (...)` / `eargs = [...]` / `raise Exc(emsg.format(*eargs))`
- the exception's TYPE is never changed, only how its message is
built. Found via the same AST-based scan (not regex): 77 multi-line
`raise`-with-inline-format sites across 24 files (`SystemExit` x30,
`LblException` x21, `LblPCA2DException` x12, the local `_error()`
helper in `injection.py` x11, plus a few `OSError`/`FileNotFoundError`/
`LblNoValidLines`). All were already `.format()`-style, none left in
`%`-style in the files touched this session.

Delegated in 4 batches (`config.py`+`injection.py`; `lbl_pca2d.py`+
`reconstruct.py`; `astro.py`+`cube.py`+`lbl.py`+`lbltemplate.py`; the
remaining 16 files with 1-2 sites each), each independently
re-verified with a repo-wide AST scan afterward (0 remaining anywhere)
plus `ast.parse` and targeted/full test runs. A few extra sites not on
the original checklist were found and fixed by the delegates' own
closer reads (`astro.py` x2, `cube.py`, `injection.py`'s nested
`.join()`-inside-`eargs` case - checked and judged acceptable, flagged
for a second look in the batch report). Skipped (reported, not
touched): messages built via `+` string concatenation of a variable
rather than a single format call (e.g. one `LblPCA2DException` in
`reconstruct.py`) - out of scope for this pattern.

No further `f`-prefix/`%r`/`repr()` regressions were found in this
pass (all 4 batches explicitly checked for the same bug class found
in `basis.py` above, including a targeted re-check of `lbl.py`, which
shares the same original conversion batch as `basis.py`).

Verified: `ast.parse` clean on every touched file; a repo-wide
AST-based re-scan confirms 0 remaining multi-line raise-with-inline-
format anywhere; full suite **789 passed, 1 skipped, 1 pre-existing
failure** (unchanged, genuine baseline).

### A note on this session's dev-environment change

`mypy` was installed into the `lbl-env` conda environment
(`pip install mypy`) partway through this session, since it wasn't
there before and was needed to verify the typing audit. This is a
local dev-tool addition, not a repository change - it isn't tracked
anywhere in the repo's dependency files and doesn't affect what LBL
ships. Worth mentioning to Neil in case he wants it formalised (e.g.
added to a dev-requirements file) or removed.
**Nothing has been committed.**

## Plan for this 5 hr window - COMPLETE

Scope decision (Neil, this window): finish the mechanical pass only.
Structural items (4-6 above) were explicitly left untouched - they're
higher-risk, need more buffer than this window had, and #6 needs
Neil's decision regardless. Docs/version-notes/test_wrap.py (#7-9) also
left untouched, since they should describe the final structural state,
not the current one.

Checklist (all done this window):

- [x] **`lbl/pca2d/twoframe.py`** (4226 -> 4434 lines after wrapping,
      was ~186 long lines, 1 raise). The one `raise IndexError(key)`
      (in `ClippedWeights.__getitem__`) is a Python indexing-protocol
      exception, not an LBL-domain error - reviewed and deliberately
      left as `IndexError`, not converted. Line-length/naming pass
      delegated to an agent (same pattern as reconstruct.py/
      texreport.py); its diff was checked by hand afterward for the
      texreport.py-style regression (format-spec drops during
      `%`->f-string conversion) - **none found**: this agent made no
      f-string conversions at all, kept every `%`-format as-is and
      only re-wrapped lines, which is the safer choice and sidesteps
      that whole bug class. 0 long lines, 0 backslash continuations,
      `IndexError` confirmed untouched, full suite 784/1/1 (verified
      independently, not just trusted from the agent's own report).
- [x] **`lbl/report/` package** (figures.py, fip.py, __init__.py,
      kepfit.py, main.py, periodogram.py, series.py, stamp.py,
      stats.py) - done by hand (small enough: only ~5 long lines and
      3 raises total across the whole package, no delegation needed).
      Converted `raise ValueError` -> `raise LblException` (general,
      not `LblPCA2DException` - these are report/science modules, not
      pca2d) in `figures.py` (`_raw_s2d`, also fixed a backslash
      continuation there), `kepfit.py` (`basis`'s dof check),
      `series.py` (`read_rdb`'s "holds no rows"). Each got the
      `from lbl.core import base_classes` /
      `LblException = base_classes.LblException` alias, matching
      `io.py`'s established pattern. No test coverage existed for any
      of the three raises (checked via grep), and no `except
      ValueError` anywhere wraps them (checked tree-wide) - zero-risk
      conversions. Plus line-length fixes in figures.py, main.py (x2),
      periodogram.py.
- [x] **`activity_lines.py`** - 2x `raise ValueError` -> `LblException`
      in `_interval` and `load_lines` (catalog-format checks), same
      alias pattern added. No test coverage, no wrapping `except`.
      Was already 0 long lines.
- [x] **`espadons.py`** - no raises; 3 long lines fixed (a docstring
      formula, a def signature, a `plt.axhspan` call) - pure
      reformatting, no logic touched.
- [x] Final full-suite run: **784 passed, 1 skipped, 1 pre-existing
      failure** (`test_simbad_mirror.py`, `pyvo` missing - unchanged
      baseline). Verified independently with my own
      `python -m pytest maintenance/tests -q` run, not just the
      delegated agent's self-report.
- [x] Updated the "Done"/"Not yet started" sections below to match.

Outcome: **the entire mechanical/style phase is now finished** - every
file touched by the `d6acbe6` merge has been through the
exception/line-length/naming pass. Nothing structural was started, as
planned. All work remains uncommitted (per the no-commit-without-
asking rule) - consider asking Neil whether to commit the mechanical
pass as a checkpoint before starting the structural phase, since it's
now a clean, test-passing unit of work on its own.

## test_wrap.py: crashes found and fixed, then PCA2D made agnostic (2026-12-16)

Neil asked to run `lbl/doc/full_tests/test_wrap.py` across all 20
instruments and fix obvious crashes. That turned up a first round of
real bugs, then Neil's reaction to one class of them (PCA2D reading
APERO's t.fits extensions directly instead of through the instrument's
own LBL class) became its own, bigger architectural fix: PCA2D must
never have instrument-specific reading/writing logic of its own.
**Nothing has been committed.**

### First-round bugs found by running every instrument

- **`lbl/science/general.py`** (`get_systemic_vel_props`): crashed
  (`curve_fit` on an all-NaN CCF) whenever a mask's lines don't overlap
  the instrument's `CCF_CLEAN_BANDS` (CORALIE's test mask: 388-415 nm,
  `CCF_CLEAN_BANDS=['r']`: 500-650 nm). Now falls back to the full
  mask with a warning instead of dividing by zero.
- **`lbl/pca2d/figures/bundle.py`** (`settings_block`): crashed
  formatting a `None` setting value with `'{:<9}'`. Coerced to `str()`
  first.
- **`lbl/report/main.py`**: "Iterations to converge" crashed
  formatting a float64 array's min/max with `'{:d}'`. Cast to `int()`.
- **`lbl/core/math.py`** (`iuv_spline`): real bug, two of its three
  code paths never sorted `x` before building the spline (only the
  NaN-fill branch did; the no-NaN fast path and the final post-fill
  return both used the original, unsorted `x`). Fixed both paths.
  This is what crashed NEID/HARPS solar (ESSP) data with `ValueError:
  x must be increasing`.
- **`lbl/core/math.py` / `lbl/core/fastmath.py`** (`lowpassfilter`):
  `width // 4 == 0` on a narrow echelle order caused a
  `ZeroDivisionError` in both the Python and the numba path. Guarded
  the step to be >= 1 in both.
- **`lbl/instruments/essp.py`** (`load_blaze_from_science`): called
  `get_hkey(None)` on every file when `KW_BLAZE_FILE` isn't set
  (ESSP/solar classes have none), which logs a red error per file even
  though the caller catches it (`LblException.__init__` logs
  unconditionally). Now raises a plain `ValueError` instead, silently
  caught as intended.
- `pypdf==6.19.0` was pinned in `pyproject.toml` but missing from the
  `lbl-env` conda environment, silently disabling the PDF "Preliminary"
  stamp and report-page renaming. Installed it.

After these: carmenes_vis, coralie, harps_orig, harps_eso,
harpsn_orig, harpsn_eso, spirou_cadc, sophie, expres and harps_essp ran
clean. espresso, nirps_ha/he_apero, nirps_ha/he_eso, spirou_apero and
maroonx_b/r still failed; harpsn_essp and expres_essp just hit my own
900s test cap (Neil is re-running those two himself without a cap).

### The architectural fix: PCA2D must be instrument-agnostic

Neil's instruction, verbatim: PCA2D should have no instrument-specific
reading of its own; everything goes through the instrument's LBL class
(it already has `load_science_file`/`get_wave_solution`/
`load_blaze_from_science` for every instrument) - if one is missing,
say so. Investigation:

- `lbl/pca2d/readers.py` already has a fully agnostic reader
  (`read()`, calling `inst.load_science_file`/`get_wave_solution`/
  `load_blaze_from_science`, with graceful fallbacks for what an
  instrument's class does not return: `recon` from LBL's own TAPAS
  model, `sky` None, `snr` computed from the flux). Its own docstring
  already states the design intent ("Reimplementing that reading here
  would mean maintaining it twice and diverging, so PCA2D asks LBL's
  class").
- The bug: `reads_natively()` silently switched to a SEPARATE, raw
  reader (`tfits.py`, reading named extensions FluxA/WaveA/BlazeA/
  Recon/SKYCORR_SCI directly, bypassing the instrument class entirely)
  whenever `input.format == 'tfits'` - and NIRPS(APERO)/SPIROU default
  `PCA2D_INPUT_FORMAT` to `'tfits'` as a SHAPE label (one row per
  order, like s2d/e2ds), not meaning "this is a genuine APERO t.fits
  with those extensions". The test data's actual files
  (`*_pp_e2dsff_tcorr_A.fits`) only have `TELLU_OBJ`/`TRANS_TABLE`/
  `PARAM_TABLE` - not a real t.fits at all - so the native reader
  failed ("no WaveA extension"). **Fix**: `reads_natively()` in
  `lbl/pca2d/readers.py` no longer infers native reading from
  `input.format` alone; it is only on when `input.reader` explicitly
  asks for `'tfits'`/`'native'`. The native reader itself is kept
  (real t.fits files exist and carry extra provenance - Recon, sky -
  the class does not return), just opt-in now, never instrument-
  triggered. Updated the stale "PCA2D reads the t.fits itself" comments
  in `nirps.py`/`spirou.py`/`config.py` that caused the confusion.
- A SECOND, separate FITS-specific assumption was in
  `lbl/pca2d/wizard.py` (`probe_files`): it always opened the first
  matching file as raw FITS (`robust_open`) before even checking
  whether the instrument is read natively or through the bridge -
  which crashes outright on a non-FITS instrument (MaroonX, `.hd5`).
  Fixed to skip the raw FITS open entirely when bridged, and to get
  `wave`/`object` from `readers.read_any()` instead.
- A THIRD: `lbl/recipes/lbl_pca2d.py`'s `input_files()` defaulted an
  unset pattern to `'*.fits'` - itself a hardcoded FITS assumption,
  breaking MaroonX's `.hd5` files outright ("no spectra matched
  \*.fits"). Changed the default to `'*'`, letting `files_pattern()`
  derive the real ending from whatever is actually on disk. Same fix
  in `wizard.py`'s `_files()`.
- **Audited every instrument class** (`lbl.instruments.select.InstDict`)
  for `load_science_file`/`get_wave_solution`/`load_blaze_from_science`:
  all have them **except MaroonXRed/MaroonXBlue's
  `load_blaze_from_science`**, which is a stub
  (`raise self._not_implemented(...)`) - MaroonX's normal pipeline uses
  a different method, `load_blaze`, taking an explicit filename rather
  than inferring one from the science header. PCA2D's `_blaze()`
  helper already tolerates this (catches the exception, falls back to
  blaze=1 with a warning), so it is not fatal, just a gap **flagged
  to Neil**, not fixed blindly.
- After the above three fixes: nirps_ha_apero, nirps_he_apero and
  spirou_apero now run clean end to end (confirmed by rerunning each
  instrument through `test_wrap.py`).
- **MaroonX (`.hd5`) still fails**, for a DIFFERENT and bigger reason:
  `lbl/pca2d/reconstruct.py`'s `correct_file` (the step that writes
  the corrected spectrum back to disk) unconditionally opens the
  INPUT file as a raw FITS HDUList (`sptf.robust_open`), copies every
  HDU, patches just the flux, and saves - "the corrected file has the
  same format as the original" by design. For a genuinely non-FITS
  instrument this cannot work as it stands: there is no FITS structure
  to copy. Properly supporting MaroonX would need a parallel non-FITS
  (HDF5) write-back path, mirroring `correct_file`'s patch-and-copy for
  `.hd5`, which is a real feature, not a one-line fix - **flagged to
  Neil, not attempted**.
- Two tests encoded the OLD default (native reading triggered by
  `format=='tfits'` alone) and needed updating, not reverting:
  `test_pca2d_messages.py::test_a_missing_wavelength_extension_is_named`
  now explicitly sets `input.reader = 'native'` to exercise that path.
  `reconstruct.TFITS_CONFIG` (the fallback used when
  `reconstruct.rows_by_night`/`reconstruct()` are called with no
  config at all - no instrument to bridge through, by construction)
  now explicitly sets `'reader': 'native'`, since that IS the "no
  instrument, read it as a plain t.fits" case the two
  `test_pca2d_bundles.py` tests exercise.

### Graceful fallback for too little data (Neil's third ask)

Previously, a fit with fewer rows than configured `n_star + n_earth`
components stopped the whole wrap (`cube.py`'s `_require_rows`,
`LblPCA2DException`, "nothing is fitted or corrected" -
nirps_ha/he_eso's test data: 7 rows for 7 components, needs >= 8).
Neil: warn loudly and proceed WITHOUT PCA2D, on the delivered spectra,
rather than stopping the run.

- Added `LblPCA2DInsufficientRows(LblPCA2DException)` in
  `lbl/core/base_classes.py`, a specific subtype so this one failure
  mode can be caught without string-matching the message. `cube.py`'s
  `_require_rows` now raises it (both branches: `own_fit` and a joint
  fit's member).
- `lbl/pca2d/passes.py`'s `run()` (the single place both the
  single-object and the joint-fit paths funnel through, via
  `correct()`/`joint_fit()`) now catches it around the per-pass
  `correct(...)` call, logs one clear warning naming the objects and
  why, and returns `{name: (name, comparisons[name]) for name in
  objects}` - i.e. the DELIVERED, uncorrected names, unchanged. The
  rest of the wrap (template, mask, compute, compile, report) then
  runs on the delivered spectra exactly as if PCA2D had not been
  asked for, for this run. Confirmed on nirps_ha_eso and
  nirps_he_eso: both now exit 0, with `PCA2D: PROXIMA NOT corrected
  (...); proceeding WITHOUT PCA2D on the delivered spectra` instead
  of crashing.
- Any OTHER `LblPCA2DException` (not this subtype - a bad
  configuration, a reading error, an unusable file) still propagates
  and stops the run, as before: this fallback is deliberately narrow.

### Provenance headers on a corrected spectrum (Neil's third ask, continued)

Most of what Neil asked for already existed in
`reconstruct.py::correct_file`'s header block (`PCA2REF` the
correction-applied flag, `PCASTR01..NN`/`PCAOBS01..NN` each
component's own amplitude, `PCA2BERV`, `PCA2GIT` the commit). Two
pieces were missing:

- **The frozen/forced observer basis.** `twoframe.py`'s
  `write_components_fits` (the model file `correct_file` reads back as
  `model`) did not carry `earth_basis`/`earth_basis_id` at all, even
  though the `.npz` replot file beside it already does (a frozen basis
  from `--earth-basis` was recorded there, not in the FITS model
  `correct_file` actually uses). Added `earth_basis`/`earth_basis_id`
  parameters to `write_components_fits`, writing `EARTHBAS`/`EARTHBID`
  header cards (mirroring the existing pattern in `basis.py`'s star
  archive writer); threaded `frozen.name`/`frozen.ident` into the one
  caller. `reconstruct.load_model()` now reads them into
  `model['earth_basis']`/`model['earth_basis_id']`.
- **The component counts and input filename, on EVERY corrected
  file.** `correct_file` now writes `PCA2SRC` (the input file's name,
  no path, truncated to 60 chars), `PCA2NSTR`/`PCA2NOBS` (the fit's
  star/observer component counts), and `PCA2FRZ`/`PCA2FID` (whether
  the observer basis was frozen rather than fitted on this cube, and
  which one).
- Documented all of these in `lbl/doc/PCA2D.md`, in a new table right
  after the one listing `science/<object>_pca2d/` in "What it does to
  the tree" (per CLAUDE.md: docs updated in the same commit as the
  behaviour).

### MaroonX's write-back, made format-agnostic too (2026-12-16, continued)

Neil's follow-up: PCA2D's job is to correct the files, then store them back
in the NATIVE file type, same as the originals, just new names plus new
header/metadata keys - not convert everything to one common format (wasted
work when PCA2D is not used) and not leave later steps (lbl_compute,
lbl_compile...) needing to expect more than one file type.

This is exactly the fix the write-back side needed, mirroring what
`write_tellu_cleaned` already does for the (pre-existing) telluric-cleaning
step: a per-instrument method that writes a corrected copy in this
instrument's own format, called by the generic step rather than the step
opening a file of its own accord.

- Added `Instrument.write_pca2d_corrected(science_file, outpath, factor,
  header_updates, history)` to `lbl/instruments/default.py`: the FITS
  default (every instrument except MaroonX), doing exactly what
  `correct_file` used to do inline (open a copy, multiply the flux by
  `factor` wherever `lbl.pca2d.readers.flux_place` says it is - generic,
  not instrument-specific: it just asks the instrument's own
  `science_flux_column()` - add the header keys, write). `factor`
  multiplies, rather than a final flux value, because what a file holds is
  not always the flux LBL reads but is always proportional to it
  (EXPRES's blaze-multiplied table column, the existing contract of
  `_readers.scale_flux`).
- Overrode it in `lbl/instruments/maroonx.py` (the shared `MaroonX` base
  class, not duplicated per Blue/Red): reads the file via its own
  `load_science_file`, multiplies by `factor`, writes a new `.hd5` via
  `io.save_data_to_hdfstore`, the header keys folded into the HDF5 header
  series the same way `write_tellu_cleaned` already does.
- `reconstruct.py::correct_file` no longer opens any file as FITS for a
  bridged (agnostic) instrument at all: it computes `factor` and a plain
  `{key: (value, comment)}` header_updates dict (same dict either way),
  and calls `inst.write_pca2d_corrected(...)` once, whatever the
  instrument's format turns out to be. The output filename now keeps the
  ORIGINAL file's extension (`os.path.splitext`) instead of hardcoding
  `.fits`, which was itself silently wrong for MaroonX before this.
- Two more hardcoded `'*.fits'` globs in `lbl_pca2d.py` (the "did PCA2D
  actually write something" check after a correction, and the "is a
  correction already on disk" cache check) became `'*'`, the same fix as
  the reading side's `input_files()`/`wizard._files()` earlier in this
  window: a bridged, non-FITS instrument's corrected spectra were being
  looked for by the wrong extension even after they were written
  correctly.
- Confirmed: `maroonx_b` and `maroonx_r` now run PCA2D correction,
  lbl_compute, lbl_compile and the report end to end (`test_wrap.py`,
  exit 0 both), the corrected `.hd5` carrying every `PCA2*`/`PCASTR*`/
  `PCAOBS*` key exactly as a FITS corrected file would (checked by
  reading one back with `io.LBLHeader.from_store`). CORALIE and
  nirps_ha_apero re-run after this change too, to make sure the FITS
  default path (now going through the new method rather than inline
  code) still matches - unchanged, exit 0 both.
- `lbl/doc/PCA2D.md`: added a paragraph above the header-keys table
  stating the format is kept native and naming
  `Instrument.write_pca2d_corrected` as the mechanism.

**Still not attempted** (same residual-writing limitation as before,
narrower in scope): `save_residuals`'s output (`science/<object>_residuals/`,
`reconstruct.residual_file`) still opens the source as FITS directly and
was not touched this round - it is an optional, debug-oriented feature
(not every LBL step depends on it existing), but it has the exact same
fix available (`write_pca2d_corrected`, passing the residual as a
replacement rather than a factor) if Neil wants it agnostic too.

### Verification

`ast.parse` clean on every touched file. Full suite:
**793 passed, 1 skipped (environmental, unrelated), 1 pre-existing
failure** (`test_simbad_mirror.py`, `pyvo` missing) - unchanged
baseline, confirmed repeatedly through this window's changes, including
after the write-back refactor.
Two tests updated (not reverted) to reflect that native/raw reading
is now opt-in rather than automatic
(`test_pca2d_messages.py`, `test_pca2d_bundles.py` via
`TFITS_CONFIG`). Every instrument re-run end to end through
`test_wrap.py` after each fix, not just unit-tested.

**Still open, flagged to Neil, not attempted**:
`save_residuals`'s FITS-only write-back (above); MaroonX's missing
`load_blaze_from_science` (currently tolerated by a fallback, not fixed);
espresso's PCA2D_INPUT_PATTERN mismatch with its DACE-named test data (not
touched - unclear whether real ESPRESSO data also needs the ESO
convention, so I did not narrow/guess at it). harpsn_essp/expres_essp were
only ever a timeout in my own test harness, not a code issue - Neil is
re-running those without a cap.

## Full audit: pca2d and report made completely agnostic (2026-12-16, continued)

Neil's follow-up, broader than the write-back fix: `lbl/pca2d` and
`lbl/report` must have ZERO instrument-specific logic or format assumption
of their own anywhere, not just in the read/write path already fixed -
any instrument-specific behaviour belongs on `lbl/instruments/default.py`
(with overrides per instrument), never inline in pca2d/report. Explicitly
exempted: `reconstruct.residual_file`/`write_residuals` (`save_residuals`)
stays FITS-only, since it is an output artifact like the rdb, not something
that must round-trip in the instrument's native format - same reasoning as
`reconstruct.load_model`/`write_fits` (pca2d's own model/basis files,
never a science file) and `report/main.py`'s `_planets`/`report/figures.py`'s
`_tapas` (LBL's own template/TAPAS products).

Audited every file in `lbl/pca2d/*.py` and `lbl/report/*.py` (not
`lbl/recipes/*`, out of scope) for: instrument-name branching, raw
`fits.open`/hardcoded extension names reading or writing SCIENCE files
outside the two allowed exceptions (the explicit native/tfits opt-in;
residuals), and hardcoded `'*.fits'` globs. Fixed every definite violation
found:

- **`lbl/report/main.py` `_zero_point_figure`** hardcoded a dispatch to
  `lbl.instruments.espadons.telluric_figure` - the only instrument with no
  simultaneous reference (FP/drift), needing its own zero-point-from-
  tellurics fit. Added `Instrument.telluric_zero_point_figure` to
  `default.py` (returns None: most instruments never reach this page),
  overridden in `espadons.py` to call the existing module-level function.
  `main.py` now builds the instrument via `readers.instrument(...)` and
  calls the method.
- **`lbl/report/figures.py` `_telluric_pair`** guessed an "ESO S2D" layout
  (flux in extension 1, wavelength in Angstrom in extension 4) whenever the
  report was not told the instrument. Removed the guess entirely: without
  an instrument it now raises (and the panel says so), since a hardcoded
  layout in `report/` is exactly the thing being eliminated. Updated
  `test_report_inputs.py` (two tests: the message changed, and the ESO-S2D
  round-trip test became a test that even a well-formed one is refused
  without an instrument) and `test_report_tapas.py` (instrument now
  required to reach the instrument's figure; added a test for the
  no-instrument/no-figure case).
- **`lbl/pca2d/lbl.py` `teff_from_header`** opened every science file as
  raw FITS directly (`robust_open`), unconditionally, for every instrument,
  to resolve `lbl.teff: auto`. Now takes `inst` and reads through
  `inst.load_header_keys` (the hook already built for exactly this: "the
  default extension 0, or every extension a class that needs more overrides
  it for" - SPIRou already does). `resolve_teff` builds `inst` via
  `readers.profile_of(config)`.
- **`lbl/pca2d/plotting.py` `water_column`** hardcoded APERO's `TLPEH2O`
  keyword and opened the file as raw FITS directly, for the ancillary-
  correlations diagnostic. Every instrument's class already maps this to
  `KW_TAU_H2O` (always `'TLPEH2O'` today, but declared per-instrument, not
  hardcoded here) - `water_column` now takes the run's `config`, builds
  `inst` via `readers.profile_of`, and reads through
  `inst.load_header_keys`. `ancillary_table`/`source_directory` extended
  (new `_source_config` helper, shared) and both call sites in
  `twoframe.py` updated to pass the cube's own `cube_config.yaml`
  through.
- **`lbl/pca2d/figures/telluric_exponents.py` `read_exponents`** already
  took instrument-mapped keys (`inst.params[name]`) but read them with a
  bare `fits.getheader` over a hardcoded `'*.fits'` glob. Now takes `inst`
  and uses `inst.load_header_keys` plus the instrument's own `INPUT_FILE`
  pattern; `main()` passes the `inst` it already builds. Backward
  compatible (`inst=None` keeps the old behaviour) since there is no other
  caller.
- **`lbl/pca2d/texreport.py` `first_header`** opened the first science
  file as raw FITS directly over a hardcoded `'*.fits'` glob, for the
  SIMBAD cross-check. Now globs by the instrument's own `INPUT_FILE`
  pattern and reads the baseline header through `inst.load_header`; APERO's
  own richer `PP_*` extension-scan stays as an optional enrichment on top
  (real APERO-specific keys that only APERO writes, with the plain header
  as a universal fallback already in place; wrapped so it fails silently
  rather than breaking a non-FITS file's baseline read). Also fixed
  `newest_input`'s hardcoded `'*.fits'` timestamp glob to `'*'`.
- **`lbl/pca2d/basis.py` `write_inputs`** fell back to `tfits.header_snr`
  (raw APERO header scan) unconditionally whenever a cube's own SNR was
  missing, regardless of whether the instrument is read natively. Now takes
  the run's `config`; when the instrument is bridged (the normal, agnostic
  case) it reads the SNR through `readers.read_any(...)['snr']` instead,
  falling back to the native reader's `header_snr` only when
  `reads_natively(config)` is true. `cli.py`'s one caller updated to pass
  `config=cfg`.
- **`lbl/pca2d/cli.py` `warn_if_run_exists`**: a cosmetic file count in a
  "this run already exists" warning hardcoded `'*.fits'`; changed to count
  every file, consistent with the other glob fixes.

**Confirmed false alarms** (checked, not changed, per the audit): all of
`lbl/pca2d/readers.py` (the agnostic bridge itself); `reads_natively`
(the documented, intentional gate); the main correction path in
`reconstruct.py` (already fixed in the write-back pass); `basis.py`'s own
`fits.open`/`writeto` calls on its own basis/twoframe files; `lbltemplate.py`
and `lblscan.py` (LBL's own template/output products, science access
already through the instrument class); `config.py`'s `'*.fits'` default
(a schema fallback meant to be overridden by the instrument, not a
behavioural branch). `lbl/pca2d/plotting.py` `order_bounds`'s "try the
native extensions, fall back to the bridge on exception" pattern and
`lbl/report/series.py`'s `BERV`/`AIRMASS` rdb-column alias tuples were
flagged as borderline (not outright violations - the first degrades
correctly today, the second matches rdb columns LBL itself wrote, not raw
files) and left as they are; worth a second look if Neil wants them tidier
too, but not touched this round.

**Explicitly out of scope, confirmed still vestigial**: the `s1d`/APERO
`s1d_v` reading path (`lbl/pca2d/io.py`, `cube._build_s1d`) bypasses the
instrument class entirely, but no current instrument sets
`PCA2D_INPUT_FORMAT = 's1d'` - unreachable by any instrument today, and
its own docstring already says the path is "retired" (deliberately left
refusing rather than removed, so reviving it fails loudly). Not touched.

### Verification

Full suite: **794 passed** (two new tests added), **1 skipped**
(environmental, unrelated), **1 pre-existing failure**
(`test_simbad_mirror.py`, `pyvo` missing) - same baseline throughout.
Full `test_wrap.py` sweep of all 20 instruments re-run after every fix:
**no regressions** - every instrument that passed before this round still
does (carmenes_vis, harps_orig, harps_eso, harpsn_orig, harpsn_eso,
nirps_ha_apero, nirps_he_apero, nirps_ha_eso, nirps_he_eso, spirou_apero,
spirou_cadc, maroonx_b, maroonx_r, sophie, expres, coralie, harps_essp:
exit 0). Unchanged, not caused by this round: espresso (the DACE-naming
mismatch, flagged earlier, not touched); neid_essp (the pre-existing PCA2D
correction defect for NEID specifically, flagged earlier - confirmed by
re-checking the traceback is the identical CCF-SNR failure, not a new
one); harpsn_essp/expres_essp (still only a timeout in my own 900s test
cap, not a code issue).

Nothing has been committed.

## Clearing Post-NeilMerge.md's remaining items (2026-12-17)

Worked through `lbl/doc/Post-NeilMerge.md` item by item, per Neil's
decisions on each:

- **ESPRESSO split into `Espresso_ESO`/`Espresso_DACE`**, mirroring
  `Harps`/`Harps_ORIG`/`Harps_ESO`/`Harps_ESSP` exactly: a shared,
  unregistered base class (`Espresso`, now takes an optional `name` like
  `Harps` does) with the ESO/DACE difference narrowed to exactly one
  line each (`PCA2D_INPUT_PATTERN`: `'*_S2D_A.fits'` vs
  `'ES_S2DA_*.fits'`) - every other header key already works for both,
  confirmed by reading a real DACE test file's header directly (DACE
  reprocesses with the same `HIERARCH ESO QC`/`PRO` pipeline keywords).
  **CORALIE's `'None'` source renamed to `'ORIG'`** (per Neil: an
  instrument with more than one source must name every one of them,
  never leave one as the unnamed default) - added as a rule to
  `apero.lbl.instructions.md` in the apero-drs-spirou-08XXX agent rules,
  with the `Harps`/`Espresso` pattern as the template for a future
  two-source instrument.
  `select.py`'s `InstDict`/`InstrumentsType`/`InstrumentsList` updated;
  every `(INSTRUMENT, 'None')` call site across `test_wrap*.py`,
  `blaze_wrap.py`, `lbl/doc/tests/`, `lbl/doc/old_examples/`'s demo
  comments, and `maintenance/tests/` (`test_instrument_times.py`,
  `test_instrument_identity.py`, `test_berv_transmission.py`,
  `test_binned_regions.py`, `test_instrument_exptime.py`,
  `test_no_blaze_corr.py`) found by grep and updated to the new names
  (most test parametrizations iterate `select.InstDict` dynamically and
  needed no change at all; only the few hardcoded `'None'` literals did).
  `espresso` (DACE mode, the actual test fixture) and `coralie` (ORIG)
  both re-run end to end: exit 0 (ESPRESSO needed an 1800s cap in this
  harness - large full-domain line count, not a bug - confirmed to
  finish cleanly).
- **MaroonX's `load_blaze_from_science`** was a stub
  (`raise self._not_implemented(...)`); implemented per Neil's hint
  ("look at how blaze is used elsewhere for maroonx, I think it's always
  via inst methods") by tracing `lbl_compute.py`: MaroonX's blaze is
  always resolved through the filename-based `load_blaze` +
  `Instrument.blaze_path` (default blaze fallback, warning, or a clear
  error - already correct and shared with every other instrument), never
  through a header-named file the way FITS instruments do. The new
  implementation is three lines: resolve `self.params['BLAZE_FILE']`
  through `blaze_path`, call the existing `load_blaze`. Confirmed on
  `maroonx_b`: the "no blaze file, taken as 1" warning is gone, PCA2D
  now corrects with the real blaze shape.
- **`nights.py`'s `_stamp_from_header`/`header_bjd`** now take an
  optional `inst` and prefer `inst.load_header_keys` with the
  instrument's own `KW_MJDATE`/`KW_BJD`, falling back to the previous
  generic `DATE-OBS`/`MJD-OBS`/`BJD` scan only when `inst` is `None`.
  Threaded through `group_files` -> `frame_bervs`, and from `cube.py`'s
  `_build_tfits` (the one active caller after the s1d removal below) via
  `readers.profile_of(config)`.
- **`plotting.py`'s `order_bounds`** no longer opens the file as raw
  FITS and guesses the instrument from its `INSTRUME` header key on
  failure. It now takes the cube's own `config` (via a new, promoted
  `plotting.source_config`, the `_source_config` helper from the
  `water_column` fix renamed since it is now used outside this module
  too) and reads through `readers.read_any` unconditionally - raises
  clearly when no config is available rather than guessing. `window_parity`
  and its two callers (`figures/sequence.py`, `figures/sample_before_after.py`)
  updated to carry `config` alongside the sample path they already carried.
- **The retired `s1d` reading path removed, not left refusing**, per
  Neil ("remove them, don't keep them for legacy"):
  `lbl/pca2d/io.py` trimmed from a 222-line APERO-s1d-specific reader
  down to its three genuinely generic helpers (`header_float`,
  `robust_open`, `find_spectra`); `cube.py`'s `_build_s1d` (165 lines),
  `FLAT_FORMATS`, and the dispatch branch for it deleted; `destination_grid`
  simplified to the one remaining `'magic'` grid path (the `'native'`
  s1d-grid-recycling branch and its `files` parameter removed);
  `config.py`'s now-dead `domain.grid_source` and `highpass.frame` keys
  (confirmed nothing reads `highpass['frame']` anywhere in the surviving
  code) removed from `DEFAULTS`, `nominal.yaml`, and `basis.py`'s
  `check_domain`; the now-orphaned `preprocess.photon_sigma` (its only
  caller was `_build_s1d`) removed; stale comments in `cube.py`'s module
  docstring and a `telluric_mode: 'recon'` comment that still described
  the old `*_s1d_v_recon_A.fits` convention instead of the t.fits Recon
  extension the live code actually reads corrected. One test
  (`test_pca2d_basis.py::test_the_grid_of_a_run_is_checked_before_it_runs`)
  explicitly exercised the removed `grid_source='native'` branch and was
  updated, not reverted.
- **`report/series.py`'s `BERV`/`AIRMASS` header-name alias-tuple
  duplication removed**, per Neil ("use the inst keywords to access
  these, not duplicate; if AIRMASS is absent calculate it from date,
  ra/dec and lat/long, at the rdb-writing stage"). `general.make_rdb_table`
  (`lbl/science/general.py`) now writes two canonical columns, `'BERV'`
  and `'AIRMASS'`, in addition to the existing raw-header-key columns
  `rdb_columns()` already produces: `BERV` reuses the already-computed,
  already-agnostic `inst.get_berv(rvhdr)`; `AIRMASS` tries the header's
  own `KW_AIRMASS` (handling an instrument whose value is a list of
  candidate keywords, e.g. ESPRESSO's four telescopes), and when that is
  genuinely absent, computes it from the target's RA/Dec (SIMBAD,
  `lbl.core.simbad.resolve`, already used elsewhere in `report/` for the
  systemic velocity - same network-optional, gracefully-degrading
  pattern) and the exposure's RJD at the instrument's `EARTH_LOCATION`
  site (`astropy.coordinates.AltAz`, a plain sec-z airmass; new helper
  `general._computed_airmass`). `report/series.py`'s `BERV`/`AIRMASS`
  are now plain strings (`'BERV'`, `'AIRMASS'`) instead of alias tuples;
  every caller (`figures.py`, `stats.py`) was already written against
  `series.column`/equality checks and needed no change.

Full suite re-run after every item above: **794-802 passed** (the count
moves only because the ESPRESSO split added parametrized test instances
that already iterate `select.InstDict` dynamically), **1 pre-existing
failure** (`pyvo` missing), unchanged throughout. Full `test_wrap.py`
sweep of all 20 instruments re-run from a clean state after the whole
set of changes (see the session's final report for the result).

Nothing has been committed.
