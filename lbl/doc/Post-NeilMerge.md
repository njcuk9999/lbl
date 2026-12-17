# Post-merge cleanup: issues still open

What is left after the `pca2d-checked` merge (`d6acbe6`) and the cleanup
pass that followed it (mechanical style, the structural move of PCA2D's
passes out of `lbl_wrap.py`, `test_wrap.py` fixes, and making `pca2d` and
`report` instrument-agnostic). See `Progress-NeilMerge.md` for the full
history of what was done and how. This file is forward-looking only: each
item below is still open, with a proposed fix where one is clear enough to
write down. Nothing here has been committed.

## Needs a decision, not just code

### ESPRESSO's PCA2D file pattern does not match its own test data

`lbl/instruments/espresso.py` sets `PCA2D_INPUT_PATTERN = '*_S2D_A.fits'`
(ESO pipeline naming). The ESPRESSO test fixture
(`doc/old_examples/ESPRESSO_demo/README.md` and
`/scratch3/lbl/data/test/ESPRESSO/science/*`) is DACE-named instead
(`ES_S2DA_<id>_<date>_HR_2x1_U3.fits`), so PCA2D finds no files
(`test_wrap.py --instruments espresso` fails: "no spectra matched").

Not fixed because I do not know whether real ESPRESSO campaigns also need
the ESO convention. Narrowing the pattern to match the test fixture alone
risks breaking production runs on ESO-named files; widening it to match
both is not possible with one glob pattern (`*_S2D_A.fits` and
`ES_S2DA_*.fits` share no useful substring).

**Proposed fix**: ask whether ESPRESSO data PCA2D is actually run on is
ESO-named, DACE-named, or both.
- If only one: fix `PCA2D_INPUT_PATTERN` to match it (or fix the test
  fixture if it is the ESO-named one that is correct, and the test data
  is simply stale).
- If both: add an `Espresso_DACE` subclass, the same way
  `lbl/instruments/coralie.py` has `Coralie_DACE` beside `Coralie` with
  its own `PCA2D_INPUT_PATTERN` - `Coralie_DACE`'s `param_override` is a
  short, direct template for this (`lbl/instruments/coralie.py:794-860`).

### NEID (ESSP) corrected spectra fail the CCF SNR cut after PCA2D

`test_wrap.py --instruments neid_essp` runs PCA2D to completion with no
crash, but `lbl_compute` then rejects every one of the 10 corrected
spectra: the model CCF velocity comes back near -204 km/s (it should be
near 0, as it is on the delivered spectra, CCF SNR 119.90), so CCF SNR
drops to 3.67 against the SNR > 7.00 threshold and nothing is measured
("No lblrv files found").

This was found, not diagnosed: the systemic-velocity CCF genuinely looks
wrong on the PCA2D-corrected flux for this instrument/dataset, not merely
noisy. HARPS (ESSP) and HARPSN (ESSP), the other solar datasets, do not
show this.

**Proposed fix** (next session's starting point, in order):
1. Compare the NEID (ESSP) cube/fit against HARPS (ESSP)'s side by side:
   same `n_star`/`n_earth`, same 10 exposures of the Sun. If NEID's fit
   quality (`R2`, `chi2_best/chi2_null` in `twoframe_components.fits`'s
   primary header) is markedly worse, the fit itself is likely
   degenerate for this instrument's domain/resolution, not a correction
   bug.
2. If the fit looks fine, suspect `correction_on_grid`/`order_correction`
   in `lbl/pca2d/reconstruct.py`: a wavelength-grid or parity mismatch
   specific to NEID's order layout would show up exactly as "the
   correction is applied at the wrong velocity".
3. Either way, this is also a good candidate for the kind of guard added
   this session for insufficient rows
   (`base_classes.LblPCA2DInsufficientRows`,
   `lbl/pca2d/passes.py::run`): a sanity check comparing the corrected
   and delivered CCF velocities before committing to the correction, and
   falling back to the delivered spectra with a loud warning if they
   disagree by more than some tolerance, rather than silently producing
   unusable corrected spectra.

## Smaller, well-scoped fixes

### MaroonX has no `load_blaze_from_science`

`lbl/instruments/maroonx.py`'s `MaroonX.load_blaze_from_science` is a
stub (`raise self._not_implemented(...)`). PCA2D's `readers._blaze()`
tolerates this (catches the exception, falls back to blaze = 1 with a
once-per-instrument warning), so nothing crashes, but MaroonX's PCA2D
correction currently runs without its real blaze shape.

**Proposed fix**: implement it using the instrument's existing
filename-based `load_blaze` (`maroonx.py`, takes an explicit blaze
filename) together with its own default blaze file
(`self.params['BLAZE_FILE']`, already set in `param_override`):
```python
def load_blaze_from_science(self, science_file, sci_image, sci_hdr,
                            calib_directory, normalize=True):
    if self.params['BLAZE_CORRECTED']:
        return np.ones_like(sci_image), True
    blaze_file = os.path.join(calib_directory, self.params['BLAZE_FILE'])
    blaze = self.load_blaze(blaze_file, science_file, normalize)
    return blaze, False
```
Check `self.load_blaze`'s exact return shape/signature before using this
verbatim - it returns `Union[np.ndarray, None]`, so the `None` case
(no `BLAZE_FILE` configured) needs a fallback to `np.ones_like`, too.

### `nights.py`'s header-timestamp fallback is not instrument-aware

`lbl/pca2d/nights.py`'s `_stamp_from_header` and `header_bjd` read
`DATE-OBS`/`DATE_OBS`/`MJD-OBS`/`BJD` directly, hardcoded, bypassing the
instrument's own `KW_MJDATE`/`KW_BJD`/`KW_MID_EXP_TIME` mapping used
everywhere else (`readers.read`, `teff_from_header`, `water_column`,
fixed this session). This is a fallback only - `group_files` tries
`timestamp_from_name` first, and only reaches the header for filenames
that carry no timestamp - but it is reachable today: HARPSN (ESSP)'s
solar test data hits it ("9 filenames carry no timestamp; reading their
headers instead").

**Proposed fix**: thread an optional `inst` through `group_files` ->
`_stamp_from_header` (and `frame_bervs` -> `header_bjd`), built via
`readers.profile_of(config)` at `cube.py`'s two `group_files` call sites
(`cube.py:777`, `cube.py:938`, both already have `config`). Prefer
`inst.load_header_keys(path, keys)` with the instrument's own
`KW_MID_EXP_TIME`/`KW_MJDATE`/`KW_BJD`, falling back to the current
generic `DATE-OBS`/`MJD-OBS`/`BJD` scan only when `inst` is `None` - the
same pattern already used for `teff_from_header` and `water_column`
(`lbl/pca2d/lbl.py`, `lbl/pca2d/plotting.py`).

### `plotting.py`'s `order_bounds` tries the native reader first, unconditionally

`lbl/pca2d/plotting.py::order_bounds` tries APERO's extension names
first (`tfits.extensions_for`), falling back to the generic bridge
(`readers.read`) only on exception - rather than checking
`readers.reads_natively(config)` up front the way every other read path
in `pca2d` now does. It degrades correctly today (the `except` catches a
non-APERO file and falls through), so this is cosmetic/consistency only,
not a bug.

**Proposed fix**: swap the order - check `reads_natively(config)` first,
call the matching reader directly, drop the try/except. Low risk, no
behaviour change expected; worth doing only for consistency with the
rest of the package.

## Left alone on purpose (confirm before touching)

- **`reconstruct.residual_file`/`write_residuals`** (the optional
  `save_residuals` feature) still writes FITS only, using the same
  open/copy/patch pattern `correct_file` had before this session's fix.
  Explicitly kept this way: residuals are an output artifact (like an
  rdb file), not something that must round-trip in the instrument's own
  format. If this should change, the fix is the same shape as
  `Instrument.write_pca2d_corrected` (`lbl/instruments/default.py`),
  generalised to take a `mode` (`'scale'` for a correction factor,
  `'replace'` for the residual itself) or added as a sibling method.
- **The `s1d`/APERO `s1d_v` reading path** (`lbl/pca2d/io.py`,
  `cube._build_s1d`, `FLAT_FORMATS`) bypasses the instrument class
  entirely and is explicitly self-documented as retired
  (`io.band_snr`'s docstring: "the s1d reader this belongs to has been
  retired... left in place, refusing, rather than removed, so that
  reviving it fails loudly"). No current instrument sets
  `PCA2D_INPUT_FORMAT = 's1d'`; unreachable. Leave as is unless reviving
  s1d support is actually wanted, in which case it needs the same
  agnostic treatment as the rest of `pca2d` (route through
  `inst.load_science_file` rather than `io.read_spectrum`).
- **`report/series.py`'s `BERV`/`AIRMASS` header-name alias tuples**
  duplicate instrument-keyword knowledge, but they match already-written
  **rdb columns** (LBL's own output), not raw science files - a narrower
  and lower-risk kind of duplication than the violations fixed this
  session. Leave unless the list grows awkward to maintain, in which case
  the real fix is normalising the rdb column name across instruments so
  no alias list is needed.

## Environment / process, not code

- **`harpsn_essp`/`expres_essp`** only ever hit my own 900 s cap in
  `test_wrap.py` runs during this cleanup; not a code issue found. If a
  real run is still slow once not capped, profile the PCA2D fit stage
  (`lbl/pca2d/twoframe.py`) on the full-resolution solar echelle cube
  before assuming anything is wrong - the cube is large (346902 pixels)
  even for few exposures.
- **`pyvo` is missing from `lbl-env`**, the one pre-existing test failure
  (`test_simbad_mirror.py::test_a_query_refused_leaves_the_server_asked`)
  throughout this entire cleanup. Install it, or mark the test skipped
  when the module is absent, so the suite's one red line stops being
  "known, ignore it" by habit.
- **`mypy` was `pip install`ed into `lbl-env`** during the typing-audit
  phase of this cleanup, as a verification tool, not a repo dependency.
  Decide whether to formalise it (a `dev-requirements.txt` or similar)
  or remove it from the environment.
