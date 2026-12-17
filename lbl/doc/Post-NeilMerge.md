# Post-merge cleanup: issues still open

What is left after the `pca2d-checked` merge (`d6acbe6`) and the cleanup
pass that followed it (mechanical style, the structural move of PCA2D's
passes out of `lbl_wrap.py`, `test_wrap.py` fixes, making `pca2d` and
`report` instrument-agnostic, and the instrument-naming/data-source split
that followed). See `Progress-NeilMerge.md` for the full history of what
was done and how. This file is forward-looking only: each item below is
still open. Nothing here has been committed.

## Needs Neil's own check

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
show this. Neil is checking the NEID (ESSP) data himself.

**A starting point, if it is still needed**:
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
   for insufficient rows (`base_classes.LblPCA2DInsufficientRows`,
   `lbl/pca2d/passes.py::run`): a sanity check comparing the corrected
   and delivered CCF velocities before committing to the correction, and
   falling back to the delivered spectra with a loud warning if they
   disagree by more than some tolerance, rather than silently producing
   unusable corrected spectra.

## Left alone on purpose (confirm before touching)

- **`reconstruct.residual_file`/`write_residuals`** (the optional
  `save_residuals` feature) still writes FITS only, using the same
  open/copy/patch pattern `correct_file` had before it was made
  format-agnostic. Explicitly kept this way (Neil): residuals are an
  output artifact (like an rdb file), not something that must round-trip
  in the instrument's own format. If this should change, the fix is the
  same shape as `Instrument.write_pca2d_corrected`
  (`lbl/instruments/default.py`), generalised to take a `mode`
  (`'scale'` for a correction factor, `'replace'` for the residual
  itself) or added as a sibling method.

## Environment / process, not code

- **`harpsn_essp`/`expres_essp`** only ever hit a 900 s-1800 s cap in
  `test_wrap.py` runs during this cleanup; no code issue found (both run
  to completion with a longer cap, including ESPRESSO's DACE mode, which
  is slow for the same reason: a large full-domain line count). Neil is
  re-running these without a cap. If a real run is still too slow,
  profile the PCA2D fit stage (`lbl/pca2d/twoframe.py`) on the
  full-resolution echelle cube before assuming anything is wrong.
- **`pyvo` is missing from `lbl-env`**, the one pre-existing test failure
  (`test_simbad_mirror.py::test_a_query_refused_leaves_the_server_asked`)
  throughout this entire cleanup. Install it, or mark the test skipped
  when the module is absent, so the suite's one red line stops being
  "known, ignore it" by habit.
- **`mypy` was `pip install`ed into `lbl-env`** during the typing-audit
  phase of this cleanup, as a verification tool, not a repo dependency.
  Decide whether to formalise it (a `dev-requirements.txt` or similar)
  or remove it from the environment.

## Done since the last pass (for reference, not action)

- **ESPRESSO split into `Espresso_ESO`/`Espresso_DACE`**, mirroring
  `Harps`/`Harps_ORIG`/`Harps_ESO`. **CORALIE's unnamed `'None'` source
  renamed to `'ORIG'`** (it already had `'DACE'` beside it; an instrument
  with more than one source now names every one of them - see the new
  rule in the apero agent instructions, `apero.lbl.instructions.md`).
- **MaroonX's `load_blaze_from_science` implemented**, through the same
  `load_blaze`/`blaze_path` every other MaroonX step already used.
- **`nights.py`'s header-timestamp fallback made instrument-aware**
  (`KW_MJDATE`/`KW_BJD`, through `inst.load_header_keys`, with the old
  generic `DATE-OBS`/`MJD-OBS`/`BJD` scan kept only as the fallback when
  no instrument is given).
- **`plotting.py`'s `order_bounds`/`window_parity`** no longer try the
  native APERO extensions first and guess the instrument from the header
  on failure; they take the cube's own configuration
  (`plotting.source_config`) and read through it unconditionally.
- **The retired `s1d`/APERO `s1d_v` reading path removed** (not just
  left refusing): `lbl/pca2d/io.py` trimmed to its three generic
  helpers, `cube._build_s1d`/`FLAT_FORMATS` deleted, the now-dead
  `domain.grid_source`/`highpass.frame` config keys removed, and the
  now-orphaned `preprocess.photon_sigma` removed with it.
- **`report/series.py`'s `BERV`/`AIRMASS` alias-tuple duplication
  removed**: `general.make_rdb_table` now writes both under one
  canonical column name per run, whatever header keyword the instrument
  actually used (`inst.params['KW_BERV']`/`KW_AIRMASS`), and computes
  AIRMASS from the target's SIMBAD RA/Dec, the exposure's RJD and the
  instrument's site when no header carries one at all
  (`general._computed_airmass`).
