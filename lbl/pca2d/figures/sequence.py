#!/usr/bin/env python
"""Every step from the file to the corrected spectrum, on one page per window.

    python -m lbl.pca2d.figures.sequence --cube <cube> --fit <fit.npz> \
        --windows 1267:2 1669.5:5 --out sequence.pdf

The other figures each show one stage. This shows the chain, in the order the
pipeline applies it, on the same rows and the same wavelength axis, so that
what each stage removed is the difference between two panels the eye can put
side by side.

    1  the high pass: ln(f) minus a Savitzky-Golay of ln(f), and nothing else
    2  the reconstruction: both blocks and the observer frame's parity mean
       (and the star frame's too, under --mean iterate)
    3  minus the OBSERVER block: what a corrected file holds
    4  minus the STAR block: everything that is not the star
    5  minus everything: what nobody explained

Panel 3 is the product. The correction removes the observer block, its mean
per parity included, and nothing else: the star block, its own per-parity mean
and components, is the spectrum LBL is about to measure.

Yellow is what is not there. In every panel, what the fit did not weight and
the corrected files blank; in panels 3 and 5, also what the correct stage
masks as outliers (correct.nsig_cut and the column and star-frame tests that
go with it), found here on each window by the call the correct stage makes,
since this figure is drawn before it runs. Panel 1 keeps those samples, so
the two side by side show what was masked and panel 5 what was not.

Everything is in the STAR'S rest frame with the rows ordered by barycentric
velocity (plus the star's known Keplerian velocity, when it has orbits:
registration.orbits), so a stellar feature is vertical and anything anchored
to the Earth slants.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.table import Table
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


from lbl.pca2d.logger import log  # noqa: E402
from lbl.pca2d.nights import row_unit  # noqa: E402
from lbl.pca2d.grids import (log_shift, parse_window,  # noqa: E402
                             pixel_shift, window_block)
from lbl.pca2d.plotting import (rows_of,  # noqa: F401
                                live_mask, nan_cmap,  # noqa: E402
                                raw_log_flux_window, sample_source_file,
                                source_config, window_parity, NAN_COLOUR)
from lbl.pca2d.twoframe import (LanczosShifter, cube_grid,  # noqa: E402
                                fit_means, fit_weight_settings, load_cube,
                                mean_rows, row_parity, star_model,
                                carried_means, fit_templates)


#: before and after in the flux traces: slots 1 and 2 of a validated
#: colour-blind safe categorical palette (CVD delta E 24.7 between them)
BEFORE, AFTER = '#2a78d6', '#eb6834'

#: the panels that show what is left once a block is taken out, and the
#: correction itself, all a few times smaller than the spectrum: they get their
#: own stretch, twice the width of their 5-95 percentile range, centred on zero
RESIDUAL_PANELS = ('nostar', 'resid', 'applied')
#: the panels where what the correct stage masks as outliers is NaN, so yellow:
#: what a corrected file holds, and the residual the masks are found on. The
#: others keep those samples, so that what was masked can be seen there
MASKED_PANELS = ('corrected', 'resid')
#: the options of the correct stage's outlier masks, as reconstruct takes them
#: (cli.clip_args hands the same flags to both)
CLIP_KEYS = ('clip_window', 'nsig_cut', 'excursion_nsig', 'excursion_samples',
             'weight_floor', 'bias_nsig', 'bias_samples', 'excess_nsig',
             'excess_chi2', 'excess_samples', 'column_frac', 'column_chi2',
             'column_min_rows', 'star_column_frac', 'star_column_chi2',
             'star_bias_nsig')
#: the page: the report prints a figure at the text's width, A4 less two
#: 2.2 cm margins (texreport.WIDTH), and no taller than 0.82 of the text's
#: height, 8.2 inches (texreport.figure_block). Drawn at that width and at
#: most that height, a page is printed at its own size, its text at the size
#: it is written at, and the river plots run across the whole page. Drawn
#: larger, it would be shrunk by its height to fit, narrower than the text
#: and with its titles printed in a smaller font than they were written at
PAGE_WIDTH, PAGE_HEIGHT = 6.6, 8.1


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cube', required=True)
    parser.add_argument('--fit', required=True)
    parser.add_argument('--windows', nargs='+', required=True,
                        help='centre:width pairs in nm')
    parser.add_argument('--source-dir', default=None)
    parser.add_argument('--n-overplot', type=int, default=5)
    parser.add_argument('--out', required=True)
    # what the correct stage divides out, so that panels 3 and 6 show exactly
    # that; cli.shrink_args hands the same flags to both
    parser.add_argument('--shrink', action='store_true')
    parser.add_argument('--shrink-smooth', action='store_true')
    parser.add_argument('--smooth-components', default=None)
    parser.add_argument('--resolution', type=float, default=None)
    # The correction's options are shared with this figure ON PURPOSE, so that
    # panel 3 is what a corrected file holds (cli.shrink_args). Two of them are
    # about how the amplitudes were MEASURED rather than about what is divided
    # out, and this figure draws the fit's own amplitudes: it takes them so that
    # the shared list parses, and says on the page which ones it drew. Without
    # them, argparse would stop the whole figure on "unrecognized arguments"
    # and the report would have no river plot at all.
    parser.add_argument('--weight', choices=('flux', 'velocity'),
                        default='flux')
    parser.add_argument('--velocity-floor', type=float, default=None)
    parser.add_argument('--mask', default=None,
                        choices=('exposure', 'common', 'none'),
                        help='which samples the corrected files blank, so'
                             ' the panels hide the same ones'
                             ' (reconstruct --mask)')
    parser.add_argument('--mask-share', type=float, default=1.0,
                        help='with --mask common, the fraction of exposures'
                             ' that must have weighted a sample for it to be'
                             ' kept (reconstruct --mask-share), so the'
                             ' panels hide exactly what the corrected files'
                             ' hide')
    # What the correct stage NaNs as outliers, reconstruct's flags as
    # cli.clip_args builds them, so that panels 3 and 5 show it in yellow
    parser.add_argument('--clip-window', type=int, default=151)
    for flag in ('--nsig-cut', '--excursion-nsig', '--weight-floor',
                 '--bias-nsig', '--excess-nsig', '--excess-chi2',
                 '--column-frac', '--column-chi2', '--star-column-frac',
                 '--star-column-chi2', '--star-bias-nsig'):
        parser.add_argument(flag, type=float, default=None)
    for flag in ('--excursion-samples', '--bias-samples', '--excess-samples',
                 '--column-min-rows'):
        parser.add_argument(flag, type=int, default=None)
    return parser.parse_args(argv)


def _filled(block: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """`block` with its gaps at each row's own median, ready to be shifted.

    A shift operator has to be handed finite numbers, and which finite number
    matters: in ln flux zero means a flux of one, which can be far from the
    continuum level of the raw flux, and the Lanczos kernel spreads it over
    sixteen samples on either side. The row's own median is the value that
    disturbs nothing.
    """
    block = np.asarray(block, dtype=float)
    with np.errstate(invalid='ignore'):
        fill = np.nanmedian(np.where(valid, block, np.nan), axis=-1,
                            keepdims=True)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    return np.where(valid, block, np.broadcast_to(fill, block.shape))


#: +1 or -1: which way a feature fixed in the observer's frame runs in the
#: star's frame as the BERV grows; a telluric line, fixed in the observer's
#: frame, runs along the line this draws
BERV_SIGN = 1.0
#: the BERV line's colour, in no palette of these panels: not the red-blue of
#: the images, not the gold of the samples left out, not the blue and orange
#: of the flux panel. A thin black edge keeps it on pale and saturated alike
BERV_LINE = '#00c853'
BERV_EDGE = [patheffects.Stroke(linewidth=4.6, foreground='black'),
             patheffects.Normal()]
#: the images are rasterised at this resolution in the PDF: a 5 nm window is
#: about 2500 samples at 0.5 km/s, and the panels are 5.5 inches wide, so at
#: the default 100 dpi most samples would be dropped by the nearest-neighbour
#: resampling rather than drawn
RIVER_DPI = 500


def berv_track(centre: float, berv: np.ndarray) -> np.ndarray:
    """The star-frame wavelength, row by row, of a feature fixed in the
    observer's frame at `centre` for the median row: relativistic Doppler,
    the shift being atanh(v/c) on a log-wavelength grid."""
    berv_arr = np.asarray(berv, dtype=float)
    return float(centre) * np.exp(
        BERV_SIGN * (log_shift(berv_arr) - log_shift(np.median(berv_arr))))


def river_rows(keep: np.ndarray, berv_obs: np.ndarray) -> np.ndarray:
    """The rows a river plot draws, in the order it draws them: those kept,
    by the OBSERVER'S BERV, the one the green line follows (berv_track), so
    that the line always runs one way down the page, whatever frame the
    spectra came in. Not by the BERV the fit applied: on a grid already
    barycentric (ESO's S2D, NIRPS ESO's S2D_BLAZE_TELL_CORR_A) that one is
    zero for every row, and the rows would come in the order of the cube
    (time), the line zigzagging across the page. With known orbits, the
    star's frame differs from the observer's BERV by the Keplerian velocity
    (m/s), which does not change the order. Ties keep the cube's order."""
    keep = np.asarray(keep, dtype=bool)
    order = np.asarray(berv_obs, dtype=float)[keep]
    return np.where(keep)[0][np.argsort(order, kind='stable')]


def berv_steps(track: np.ndarray,
               wavelength: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The BERV line as a staircase on the image's pixels: (xs, ys).

    Each row's position snapped to the nearest column centre of
    `wavelength`, held from the row's top edge (i - 0.5) to its bottom
    one (i + 0.5); the line then steps sideways at the edge to the next
    row's column."""
    wavelength = np.asarray(wavelength, dtype=float)
    track = np.asarray(track, dtype=float)
    column = np.clip(np.searchsorted(wavelength, track), 1,
                     wavelength.size - 1)
    nearer = np.where(np.abs(wavelength[column - 1] - track)
                      <= np.abs(wavelength[column] - track),
                      column - 1, column)
    snapped = wavelength[nearer]
    rows = np.arange(track.size, dtype=float)
    var_xs = np.repeat(snapped, 2)
    var_ys = np.ravel(np.column_stack([rows - 0.5, rows + 0.5]))
    return var_xs, var_ys


def observer_bervs(meta: Table) -> np.ndarray:
    """The observer's BERV of each row [km/s], as LBL's instrument profile
    gives it (the cube's berv_obs, readers.observer_berv); a cube without
    that column has only the BERV the fit applied, which is the same on a
    grid in the observer's frame"""
    berv = np.asarray(meta['berv'], dtype=float)
    if 'berv_obs' not in getattr(meta, 'colnames', []):
        return berv
    observed = np.asarray(meta['berv_obs'], dtype=float)
    return np.where(np.isfinite(observed), observed, berv)


def order_label(meta: Table) -> str:
    """What the rows are ordered by, said on the river plots: the BERV, or,
    when the star's frame follows known orbits (a vstar that is not zero),
    the BERV and the Keplerian velocity together."""
    if 'vstar' in getattr(meta, 'colnames', []):
        vstar = np.asarray(meta['vstar'], dtype=float)
        if np.any(np.isfinite(vstar) & (vstar != 0)):
            return 'BERV + known Keplerian velocity'
    return 'BERV'


def panel(axis: Any, image: np.ndarray, wavelength: np.ndarray,
          scale: float, title: str, cmap: Any = None, unit: str = 'rows',
          ylabel: bool = True, ordered_by: str = 'BERV',
          note: str = '') -> Any:
    # NOT INTERPOLATED: every row and every sample is a block of its own, and
    # a row of ten nights is not smeared into the next
    artist = axis.imshow(image, aspect='auto', cmap=cmap or nan_cmap('RdBu_r'),
                         interpolation='nearest',
                         vmin=-scale, vmax=scale, origin='upper',
                         extent=[wavelength[0], wavelength[-1],
                                 image.shape[0] - 0.5, -0.5])
    # what the panel is on the left, its numbers on the right: on one line
    # they would run past the panel's width at the size the page is printed
    axis.set_title(title, fontsize=8, loc='left')
    if note:
        axis.set_title(note, fontsize=7, loc='right', color='#5f6368')
    # WHICH rows: a cube built with nightly stacking has one row per night,
    # not one per spectrum, and the label says which, so that the count of
    # rows is not read as a count of spectra.
    # On ONE panel, not on every one: the label is longer than a panel is tall,
    # so five of them written down the same axis overlap each other and the
    # panels between them. The caller labels the middle image.
    if ylabel:
        axis.set_ylabel('{0}, ordered by {1}'.format(unit, ordered_by),
                        fontsize=8)
    axis.tick_params(labelsize=7)
    return artist


def clip_tests(clip: Optional[Dict]) -> bool:
    """Whether `clip` asks for any outlier mask, as reconstruct decides it."""
    if not clip:
        return False
    get = clip.get
    return bool(get('nsig_cut') or get('weight_floor')
                or (get('excursion_nsig') and get('excursion_samples'))
                or (get('excess_nsig') and get('excess_samples'))
                or ((get('bias_nsig') or get('star_bias_nsig'))
                    and get('bias_samples')))


def masked_samples(cube: str, fit: Any, clip: Dict, col_start: int,
                   col_stop: int, names: Sequence[str],
                   parity: np.ndarray,
                   select: Optional[np.ndarray] = None
                   ) -> Optional[np.ndarray]:
    """What the correct stage will NaN as outliers on the grid's columns
    col_start:col_stop, row by row in the observer's frame:
    (rows, col_stop - col_start) bool, or None.

    The figures stage runs before the correct stage, so these masks are not
    on disk yet: this is reconstruct's own call (outliers.residual_outliers)
    on the window and a margin as wide as the largest shift and the widest
    test window, which makes the window's masks the whole grid's. The
    residual's autocorrelation, which some tests need, is measured once, on
    the grid's first block as there, and kept in `clip` for the next window.
    What the fit's loop weighed below weight_floor is read from the fit.
    """
    if select is not None:
        log("  the fit used some of the cube's rows only: the outlier masks"
            " are not drawn", 'warn')
        return None
    # one window is drawn on a page per object of a joint cube and on one of
    # them all: its masks are found once
    done = clip.setdefault('masks', {})
    if (col_start, col_stop) in done:
        return done[(col_start, col_stop)]
    from lbl.pca2d.outliers import residual_outliers
    get = clip.get
    hidden = np.zeros((len(names), col_stop - col_start), dtype=bool)
    if clip_tests({key: val for key, val in clip.items()
                   if key != 'weight_floor'}):
        reach = int(np.ceil(np.abs(pixel_shift(
            np.asarray(fit['berv'], dtype=float),
            float(fit['dv']))).max())) + 2
        widest = max(int(get(key_it) or 0) for key_it in
                     ('excursion_samples', 'bias_samples', 'excess_samples'))
        window = int(get('clip_window') or 151)
        pad = reach + 2 * widest + window + 32
        first = max(0, col_start - pad)
        outlier_kwargs = dict(
            column_frac=get('column_frac'),
            column_chi2=get('column_chi2'),
            column_min_rows=int(get('column_min_rows') or 10),
            excursion_nsig=get('excursion_nsig'),
            excursion_samples=get('excursion_samples'),
            excess_nsig=get('excess_nsig'),
            excess_chi2=get('excess_chi2'),
            excess_samples=get('excess_samples'),
            bias_nsig=get('bias_nsig'),
            bias_samples=get('bias_samples'),
            star_frac=get('star_column_frac'),
            star_chi2=get('star_column_chi2'),
            star_bias_nsig=get('star_bias_nsig'),
            rho=get('rho'),
            within=(first, col_stop + pad))
        try:
            out, report = residual_outliers(
                cube, fit, get('nsig_cut'), window, **outlier_kwargs)
        except SystemExit as exc:
            msg = ('  the outlier masks could not be found ({0}): they are'
                   ' not drawn')
            margs = [exc]
            log(msg.format(*margs), 'warn')
            return None
        if report['rho']:
            clip['rho'] = report['rho']
        for row_it, name in enumerate(names):
            hidden[row_it] = out[name][int(parity[row_it]) % 2][
                col_start - first:col_stop - first]
    floor = get('weight_floor')
    if floor and 'clip_factor' in getattr(fit, 'files', []):
        below = np.asarray(fit['clip_factor'], dtype=float) < float(floor)
        rows = np.asarray(fit['clip_rows'], dtype=np.int64)[below]
        cols = np.asarray(fit['clip_cols'], dtype=np.int64)[below]
        inside = ((cols >= col_start) & (cols < col_stop)
                  & (rows < len(names)))
        hidden[rows[inside], cols[inside] - col_start] = True
    done[(col_start, col_stop)] = hidden
    return hidden


def window_arrays(cube: str, fit: Any, means: np.ndarray, group: np.ndarray,
                  grid: np.ndarray, var_dv: float, delta: np.ndarray,
                  centre: float, width: float,
                  templates: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                  correct: Optional[Dict] = None,
                  select: Optional[np.ndarray] = None,
                  clip: Optional[Dict] = None,
                  names: Optional[Sequence[str]] = None,
                  parity: Optional[np.ndarray] = None) -> Optional[Dict]:
    """The panels of one window, on the grid block around it, in the star's frame.

    Everything one page needs, computed on window_block's columns alone: the
    cube read there through a memory map, the star and observer blocks
    evaluated there, and every panel carried there by each exposure's BERV.
    The block is wide enough for the largest shift the Earth can produce, so
    inside the window this is the full-grid computation it replaces; in the
    margin around it it is not, and nothing there is drawn.

    With `clip`, the correct stage's outlier options, and the rows' `names`
    and `parity`, panels 3 and 5 hide what it will mask (masked_samples).

    Not the whole grid for every panel: that would be eight full (rows x
    samples) arrays, minutes of work and gigabytes of memory, for a page
    that shows a few thousand columns. None when the window misses
    the grid.
    """
    block = window_block(grid, centre, width, var_dv)
    if block is None:
        return None
    col_start, col_stop = block
    block_grid, data, var_weights, _ = load_cube(
        cube, columns=np.arange(col_start, col_stop), min_snr_frac=0.0,
        **fit_weight_settings(fit))
    if select is not None:
        data, var_weights = data[select], var_weights[select]
    dim_rows, dim_samples = data.shape
    shifter = LanczosShifter(
        dim_samples, half_width=8,
        max_shift=int(np.ceil(np.abs(delta).max())) + 2)
    offset = mean_rows(means[:, col_start:col_stop], group, dim_rows)
    star = star_model(fit['P'][:, col_start:col_stop], fit['a'], shifter,
                      delta, dim_rows, dim_samples)
    star_mean = (templates is not None
                and bool(np.any(templates[0][:, col_start:col_stop])))
    if star_mean:
        # the star-frame mean of each row's parity is part of the star block
        star = star + carried_means(
            shifter.prepare(templates[0][:, col_start:col_stop]),
            templates[1], shifter, delta, 0, dim_rows)
    earth = fit['b'] @ fit['Q'][:, col_start:col_stop]
    n_star, n_earth = int(fit['P'].shape[0]), int(fit['Q'].shape[0])
    # What the correct stage divides out of the files: the observer block as
    # the fit has it, or shrunk where it is not significant (--shrink and
    # its variants), by the very function reconstruct.correct_many calls.
    # Column by column, so this block with its margin gives the window what
    # the whole grid gives the files.
    applied = offset + earth
    shrunk = bool(correct) and bool(correct.get('shrink')
                                    or correct.get('smooth_which'))
    if shrunk:
        from lbl.pca2d.shrink import correction_basis
        q_correct, _ = correction_basis(
            fit['Q'][:, col_start:col_stop], fit['b'], var_weights,
            correct.get('chi2_scale', 1.0), bool(correct.get('shrink')),
            bool(correct.get('shrink_smooth')),
            correct.get('smooth_which') or (), correct.get('fwhm'))
        applied = offset + fit['b'] @ q_correct
    # what the correct stage will mask as outliers, carried into the star's
    # frame like everything else: a sample a flagged one reaches with a
    # quarter of its weight or more is hidden, as the NaN reaches it there
    hidden = None
    if clip_tests(clip) and names is not None:
        flagged = masked_samples(cube, fit, clip, col_start, col_stop,
                                 names, parity, select)
        if flagged is not None:
            hidden = shifter.rows(flagged.astype(np.float64), -delta) > 0.25

    # the star side spelled as n_star is (config.describe_star): with a
    # template, the star's spectrum and its free components, if any; "0 star"
    # would say there is no star at all where the star is the template itself
    parity_mean = bool(np.any(means[:, col_start:col_stop]))
    if star_mean:
        components = (', {0} free star component{1}'.format(
            n_star, 's' if n_star > 1 else '') if n_star else '')
        model_parts = (
            "the star's spectrum per parity{0} + {1} observer{2}".format(
                components, n_earth,
                " + both frames' parity means" if parity_mean else ''))
    else:
        model_parts = ('{0} star + {1} observer, and the observer parity'
                       ' mean'.format(n_star, n_earth))

    # Panel 4 is panel 3's mirror: the star block taken out instead of the
    # observer one, so what is left is everything that is not the star. In the
    # star's frame that is the slanted part, the atmosphere and the instrument.
    # Each array is built only when it is about to be carried and dropped once
    # it has been; the carried copies are float32, several digits more than a
    # colour map shows.
    steps = [
        ('given', lambda: data,
         '1. the high pass: $\\ln(f)$ minus a Savitzky-Golay of $\\ln(f)$'),
        ('model', lambda: star + offset + earth,
         '2. the reconstruction: ' + model_parts),
        ('corrected', lambda: data - applied,
         '3. minus the OBSERVER block: what a corrected file holds'),
        ('nostar', lambda: data - star,
         '4. minus the STAR block: everything that is not the star'),
        ('resid', lambda: data - offset - star - earth,
         '5. minus everything: what nobody explained'),
        ('applied', lambda: applied,
         '6. what the correction divides out{0}'.format(
             ': shrunk where not significant' if shrunk
             else ', the observer block and its mean')),
    ]
    home = {}
    alive = live_mask(shifter.rows(var_weights, -delta))
    if correct and str(correct.get('mask')) == 'common':
        # the files blank every sample any exposure left unweighted, so the
        # panels hide it in every row too, carried the same way.
        #
        # WITHIN A GROUP, which is what a corrected file's mask is taken over:
        # one order parity of one object. Taken over every row instead, this
        # would ask a sample to be alive in rows of the OTHER parity, which
        # never cover that wavelength at all, since orders n and n+2 do not
        # overlap. The intersection would then be empty everywhere the two
        # parities do not meet: a window inside one order would have no row
        # to draw, and one where two orders meet would keep only the columns
        # both reach.
        live = live_mask(var_weights)
        shared = np.empty_like(var_weights)
        # the loop's variable is `label`, NOT `block_grid`, which is this
        # function's grid: named that, the loop would replace the grid with
        # a group number and every window would come back "too few columns"
        # `share` IS THE FRACTION OF EXPOSURES that must have weighted a
        # sample, as in reconstruct.fit_weights_mask: 1.0 is the strict
        # intersection, and below it the line set stays UNIQUE but is
        # decided by majority. The panels must hide exactly what the
        # corrected files hide, otherwise they show something else.
        share = float(correct.get('mask_share') or 1.0)
        for label in np.unique(group):
            rows_here = group == label
            if share >= 1.0:
                keep = live[rows_here].all(axis=0)
            else:
                votes = live[rows_here].sum(axis=0)
                keep = votes >= max(
                    1, int(np.ceil(share * int(rows_here.sum()))))
            shared[rows_here] = keep.astype(var_weights.dtype)
        alive &= live_mask(shifter.rows(shared, -delta))
    for name, build, _ in steps:
        step_array = shifter.rows(build(), -delta)
        step_array[~alive] = np.nan
        if hidden is not None and name in MASKED_PANELS:
            step_array[hidden] = np.nan
        home[name] = step_array.astype(np.float32)
        del step_array
    return {'a0': col_start, 'b0': col_stop, 'grid': block_grid, 'home': home,
            'earth': earth + offset, 'shifter': shifter,
            'titles': [(name, title_it) for name, _, title_it in steps],
            'hidden': hidden}


def load_context(cube: str, fit_path: str,
                 source_dir: Optional[str] = None, shrink: bool = False,
                 shrink_smooth: bool = False,
                 smooth_components: Optional[str] = None,
                 resolution: Optional[float] = None,
                 mask: Optional[str] = None, mask_share: float = 1.0,
                 clip: Optional[Dict] = None) -> Dict:
    """What every page shares: the fit, its means, the rows and their BERV, and
    how the correct stage divides the observer block out (panels 3 and 6):
    the same options reconstruct takes, the weights scaled by the fit's median
    reduced chi2 as it scales them. `clip`, the outlier options reconstruct
    takes (CLIP_KEYS), for what panels 3 and 5 hide."""
    fit = np.load(fit_path)
    var_dv = float(fit['dv'])
    which = [int(val_it) - 1
             for val_it in str(smooth_components or '').split(',')
             if val_it.strip()]
    correct = None
    if shrink or which or (mask and mask != 'exposure'):
        from lbl.pca2d.resolution import fwhm_samples
        chi2 = np.asarray(fit['chi2_red'], dtype=float)
        good = np.isfinite(chi2) & (chi2 > 0)
        correct = {'shrink': bool(shrink),
                   'shrink_smooth': bool(shrink_smooth),
                   'smooth_which': which,
                   'fwhm': (fwhm_samples(resolution, var_dv)
                            if resolution else None),
                   'chi2_scale': (float(np.median(chi2[good]))
                                  if good.any() else 1.0),
                   'mask': str(mask or 'exposure'),
                   'mask_share': float(mask_share or 1.0)}
    grid = cube_grid(cube)
    # the rows and their metadata; one column is the cheapest way to get them
    # NO cut here: the fit's own row list decides what is drawn. Re-deriving the
    # selection would tie a figure to the cut as it is now rather than to the
    # one the fit was made with, and a changed cut would leave every existing
    # fit undrawable.
    _, _, _, meta = load_cube(cube, columns=np.arange(1), min_snr_frac=0.0)
    select = rows_of(meta, fit)
    if select is not None:
        msg = "  keeping the {0} rows the fit used, of the cube's {1}"
        margs = [len(select), len(meta)]
        log(msg.format(*margs))
        meta = meta[select]
    dim_rows = len(meta)
    means, group = fit_means(fit, meta, dim_rows, grid.size)
    return {'cube': cube, 'fit': fit, 'dv': var_dv, 'grid': grid,
            'delta': -pixel_shift(np.asarray(fit['berv'], dtype=float),
                                  var_dv),
            'parity': row_parity(meta, dim_rows),
            'berv': np.asarray(meta['berv'], dtype=float),
            # the observer's BERV, which the telluric lines follow in the
            #   star's frame: LBL's profile's (readers.observer_berv), not
            #   the BERV the fit applied, zero on a barycentric grid (spectra
            #   delivered in the barycentric frame, without
            #   input.to_observer)
            'berv_obs': observer_bervs(meta),
            # what the rows are ordered by: the observer's BERV, which the
            #   green line follows (river_rows)
            'order_by': 'BERV',
            'means': means, 'group': group, 'select': select,
            'templates': fit_templates(fit, meta, dim_rows, grid.size),
            'names': [os.path.basename(str(name_it))
                      for name_it in meta['filename']],
            'objects': (np.asarray([str(obj_it) for obj_it in meta['object']])
                        if 'object' in getattr(meta, 'colnames', [])
                        else None),
            'unit': row_unit(meta),
            'per_row': (np.asarray(meta['n_exposures'], dtype=float)
                        if 'n_exposures' in getattr(meta, 'colnames', [])
                        else np.ones(dim_rows)),
            'sample_path': sample_source_file(cube, meta, source_dir),
            'sample_config': source_config(cube),
            'source_dir': source_dir, 'correct': correct,
            'clip': dict(clip) if clip_tests(clip) else None}


def pages_for(objects: Optional[np.ndarray]
             ) -> List[Tuple[Optional[np.ndarray], Optional[str]]]:
    """[(row mask or None, label or None)]: the pages one window is drawn on.

    One per object and then one of all of them together when the cube holds
    several, since rows of three stars on one axis are three sets of lines at
    three systemic velocities, which nobody can read; the page of all of them
    stays because what the observer block does is common to them. One page,
    unlabelled, when there is one object, which is every solo run.
    """
    names = ([name_it for name_it in dict.fromkeys(objects) if name_it]
             if objects is not None else [])
    if len(names) < 2:
        return [(None, names[0] if names else None)]
    objects = np.asarray(objects)
    return ([(objects == name_it, name_it) for name_it in names]
            + [(None, ' + '.join(names) + '   (all)')])


def draw_window(ctx: Dict, centre: float, width: float,
                n_overplot: int = 5, only: Optional[np.ndarray] = None,
                label: Optional[str] = None,
                panels: Optional[int] = None) -> Optional[Any]:
    """One page: the five panels, then a few of the rows in flux.

    `panels` keeps the first few of them and drops the rest, with the flux row
    underneath either way: the first three ARE the method (what arrives, what
    the model says is there, what a corrected file holds), and the two after
    them are diagnostics that a page explaining the idea does not need.

    Returns the figure, or None when the window has nothing to draw. The
    caller saves it: the report puts it in its PDF, and any other use of the
    same figure shows the same thing.

    `only` keeps the rows of one object of a joint cube and `label` names it in
    the title: several campaigns drawn on one axis, ordered by BERV, interleave
    different stars' lines at different systemic velocities, which nobody can
    read. The page of all of them together is drawn as well, since what the
    observer block does is common to them.
    """
    fit, grid, var_dv, delta = (ctx['fit'], ctx['grid'], ctx['dv'],
                                ctx['delta'])
    parity, berv = ctx['parity'], ctx['berv']
    lo_nm, hi_nm = centre - 0.5 * width, centre + 0.5 * width
    arrays = window_arrays(ctx['cube'], fit, ctx['means'], ctx['group'],
                           grid, var_dv, delta, centre, width,
                           templates=ctx['templates'],
                           correct=ctx.get('correct'),
                           select=ctx.get('select'), clip=ctx.get('clip'),
                           names=ctx.get('names'), parity=parity)
    if arrays is None:
        msg = '  {0:.1f}-{1:.1f} nm: outside the grid, skipped'
        margs = [lo_nm, hi_nm]
        log(msg.format(*margs), 'warn')
        return None
    win_grid, home = arrays['grid'], arrays['home']
    win = (win_grid >= lo_nm) & (win_grid <= hi_nm)
    if win.sum() < 10:
        msg = '  {0:.1f}-{1:.1f} nm: too few columns, skipped'
        margs = [lo_nm, hi_nm]
        log(msg.format(*margs))
        return None
    wavelength = win_grid[win]
    cover = np.isfinite(home['given'][:, win]).sum(axis=1) / win.sum()
    keep = cover > 0.5 * max(cover.max(), 1e-9)
    own, off, ncov = (window_parity(centre, ctx['sample_path'],
                                    ctx['sample_config'])
                      if ctx['sample_path'] else (None, float('nan'), 0))
    # Where two orders reach this window, keep the one whose middle it
    # sits nearest: the other measures the same wavelengths at an order
    # edge, where the blaze has fallen away.
    # parity % 2, not parity: a joint cube labels its rows 2 * object + parity,
    # so comparing the label itself to an ORDER parity of 0 or 1 would keep the
    # first object alone and leave every other object's page with no row to
    # draw
    if (own is not None and ncov > 1
            and (keep & (parity % 2 == own)).sum() >= 6):
        keep &= parity % 2 == own
        msg = ('  {0:.1f}-{1:.1f} nm: two orders reach it, drawing the one'
               ' {2:.2f} of a half-width from its centre')
        margs = [lo_nm, hi_nm, off]
        log(msg.format(*margs))
    if only is not None:
        keep = keep & np.asarray(only, dtype=bool)
    rows = river_rows(keep, ctx['berv_obs'])
    if rows.size < 6:
        msg = '  {0:.1f}-{1:.1f} nm: too few rows, skipped'
        margs = [lo_nm, hi_nm]
        log(msg.format(*margs))
        return None
    per_row = np.asarray(ctx.get('per_row', np.ones(len(berv))), dtype=float)
    spectra = int(np.nansum(per_row[rows]))
    stacked = spectra > rows.size
    unit = ctx.get('unit', 'nights') if stacked else 'exposures'
    count = ('{0} {1} of {2} spectra'.format(rows.size, unit, spectra)
             if stacked else '{0} exposures'.format(rows.size))
    win_cols = np.where(win)[0]
    block = {key_it: home[key_it][np.ix_(rows, win_cols)] for key_it in home}
    finite = block['given'][np.isfinite(block['given'])]
    scale = float(np.percentile(np.abs(finite), 98)) if finite.size else 1.0
    pooled = np.concatenate([block[key_it][np.isfinite(block[key_it])]
                             for key_it in RESIDUAL_PANELS
                             if key_it in block] or [np.zeros(0)])
    resid_scale = (float(np.diff(np.percentile(pooled, [5, 95]))[0])
                   if pooled.size else scale)

    # what the outlier masks take of the samples drawn, panels 3 and 5
    shown = np.isfinite(block['given'])
    hidden = arrays.get('hidden')
    masked = (float((hidden[np.ix_(rows, win_cols)] & shown).sum())
              / max(float(shown.sum()), 1.0) if hidden is not None else None)

    titles = arrays['titles']
    if panels:
        titles = titles[:int(panels)]
    n_img = len(titles)
    height = min(PAGE_HEIGHT, 2.4 + 0.95 * n_img)
    # the header, in inches from the top: the star's name, two lines of what
    # the page is and a third on what yellow is when outliers are masked
    head = (0.3 if label else 0.06) + (0.48 if masked is not None else 0.34)
    fig, axes = plt.subplots(n_img + 1, 1,
                             figsize=(PAGE_WIDTH, height),
                             sharex=True,
                             gridspec_kw={'height_ratios':
                                          [1.0] * n_img + [1.6],
                                          'left': 0.085, 'right': 0.87,
                                          'bottom': 0.42 / height,
                                          'top': 1 - (head + 0.3) / height,
                                          'hspace': 0.42})
    image_main = im_resid = None
    middle = n_img // 2
    for panel_it, (name, title) in enumerate(titles):
        note = ('' if name in ('given', 'model')
                else 'scatter {0:.4f}'.format(np.nanstd(block[name])))
        if masked is not None and name in MASKED_PANELS:
            note += ', {0:.2f}% masked'.format(100 * masked)
        if name in RESIDUAL_PANELS:
            im_resid = panel(axes[panel_it], block[name], wavelength,
                             resid_scale, title, unit=unit,
                             ylabel=panel_it == middle,
                             ordered_by=ctx.get('order_by', 'BERV'),
                             note=note)
        else:
            image_main = panel(axes[panel_it], block[name], wavelength,
                               scale, title, unit=unit,
                               ylabel=panel_it == middle,
                               ordered_by=ctx.get('order_by', 'BERV'),
                               note=note)

    # THE BERV, as a thick line through the middle of every image: where a
    # feature that stands still in the OBSERVER'S frame, at the window's
    # centre in the median row, falls in each row. Whatever runs parallel to
    # it moves with the BERV, which is what the observer block is for; what
    # stands vertical is the star's.
    # ON THE PIXELS, NOT BETWEEN THEM: in each row the line stands on the
    # column nearest the track, from the row's top edge to its bottom one, and
    # steps sideways at the edge between two rows. Drawn from row centre to
    # row centre, a few rows would make long diagonals that cut across pixels
    # the feature is not in
    var_xs, var_ys = berv_steps(berv_track(centre, ctx['berv_obs'][rows]),
                                wavelength)
    for panel_it in range(n_img):
        axes[panel_it].plot(var_xs, var_ys, color=BERV_LINE, lw=2.8,
                            solid_capstyle='butt', solid_joinstyle='miter',
                            zorder=5, path_effects=BERV_EDGE)
        axes[panel_it].set_xlim(wavelength[0], wavelength[-1])
        axes[panel_it].set_ylim(rows.size - 0.5, -0.5)
    # what the line is, once, above the top image on the right
    axes[0].legend(handles=[Line2D([], [], color=BERV_LINE, lw=2.8,
                                   path_effects=BERV_EDGE,
                                   label="Fixed in observer's frame")],
                   loc='lower right', bbox_to_anchor=(1.0, 1.0),
                   frameon=False, fontsize=8, handlelength=2.6,
                   borderaxespad=0.15)

    # the same rows in flux, before and after, from the raw flux the
    # cube build kept around this window (see cache.py)
    axis = axes[-1]
    pick = min(n_overplot, rows.size)
    spread = rows[np.linspace(0, rows.size - 1, pick).astype(int)]
    raw = raw_log_flux_window(ctx['cube'], ctx['source_dir'], ctx['names'],
                              parity, grid, arrays['a0'], arrays['b0'])
    sub, earth = arrays['shifter'], arrays['earth']
    drawn = 0
    for cube_row in spread:
        blk = raw[cube_row]
        if not np.isfinite(blk).any():
            continue
        valid = np.isfinite(blk)
        lnf = sub.rows(_filled(blk[None, :], valid[None, :]),
                       -delta[[cube_row]])[0]
        live = sub.rows(valid.astype(float)[None, :],
                        -delta[[cube_row]])[0] > 0.99
        lnf = np.where(live, lnf, np.nan)
        atm = sub.rows(earth[[cube_row]], -delta[[cube_row]])[0]
        f_in = np.exp(lnf[win_cols])
        f_out = np.exp((lnf - atm)[win_cols])
        norm = np.nanmedian(f_in)
        if not np.isfinite(norm) or norm <= 0:
            continue
        # the first two slots of a colour-blind safe categorical palette,
        # validated as a pair: before blue, after orange
        axis.plot(wavelength, f_in / norm, lw=0.8, color=BEFORE, alpha=0.6,
                 label='before' if drawn == 0 else None)
        axis.plot(wavelength, f_out / norm, lw=0.8, color=AFTER, alpha=0.6,
                 label='observer block removed' if drawn == 0 else None)
        drawn += 1
    if drawn:
        axis.set_ylabel('flux / its own median', fontsize=8)
        axis.legend(fontsize=8, loc='lower right', framealpha=0.9)
        axis.set_title(
            '{0} of those rows in FLUX, spread over {1} {2:+.1f} to'
            ' {3:+.1f} km/s'.format(
                drawn, ctx.get('order_by', 'BERV'),
                ctx['berv_obs'][spread].min(),
                ctx['berv_obs'][spread].max()),
            fontsize=8, loc='left')
        axis.grid(alpha=0.15)
        axis.tick_params(labelsize=8)
    else:
        axis.text(0.5, 0.5, 'could not re-read the source spectra',
                 ha='center', va='center', fontsize=8,
                 transform=axis.transAxes)
    axes[-1].set_xlabel('wavelength (nm), star frame', fontsize=9)
    # attached to EVERY axes, the trace panel included. A colourbar
    # steals width from the axes it is given, so leaving one out makes
    # it wider than the rest and the wavelength axes stop lining up
    # down the page, which is the whole point of the figure.
    bar = fig.colorbar(image_main, ax=list(axes), fraction=0.022, pad=0.015,
                       label=r'$\ln(f/\mathrm{savgol}\,f)$')
    # laid out beside every panel so that the wavelength axes still line up;
    # then made to span only the panels it describes, and the residual
    # stretch gets a bar of its own beside panels 4 and 5, in the same column
    box = bar.ax.get_position()
    span = lambda names: [
        axes[panel_it].get_position()
        for panel_it, (name, _) in enumerate(titles)
        if (name in RESIDUAL_PANELS) == names]
    top, low = span(False), span(True)
    if top:
        bottom_y = min(pos_it.y0 for pos_it in top)
        top_y = max(pos_it.y1 for pos_it in top)
        bar.ax.set_position([box.x0, bottom_y, box.width,
                             top_y - bottom_y])
    if low and im_resid is not None:
        bottom_y = min(pos_it.y0 for pos_it in low)
        top_y = max(pos_it.y1 for pos_it in low)
        fig.colorbar(im_resid, cax=fig.add_axes(
            [box.x0, bottom_y, box.width, top_y - bottom_y]),
            label='residual, ln f')
    # what yellow is, on every page, whether this window has any or not: a
    #   little square above the colour bar (beside the line's legend there
    #   is no room left by the first panel's title)
    bar.ax.legend(handles=[Patch(facecolor=NAN_COLOUR, edgecolor='black',
                                 linewidth=0.5, label='NaN')],
                  loc='lower left', bbox_to_anchor=(0.0, 1.0),
                  frameon=False, fontsize=8, handlelength=1.0,
                  handleheight=1.0, borderaxespad=0.2, borderpad=0.0,
                  handletextpad=0.4)
    # the star's name on its own line, big and bold and centred: with a page
    # per star and per window, which star a page is about has to be readable
    # at a glance and not found inside a sentence
    if label:
        fig.suptitle(label, fontsize=14, fontweight='bold',
                     y=1 - 0.04 / height)
    lines = (
        "{0:.2f}-{1:.2f} nm, {2}: every step, in order, in the STAR'S REST"
        " FRAME\nvertical structure belongs to the star; anything slanted"
        " does not".format(lo_nm, hi_nm, count))
    if masked is not None:
        lines += ('\nyellow: no data, and in panels 3 and 5 the outliers the'
                  ' correct stage masks ({0:.2f}%)'.format(100 * masked))
    fig.text(0.5, 1 - (0.3 if label else 0.06) / height, lines,
             ha='center', va='top', fontsize=9, linespacing=1.3)
    msg = ('  {0}{1:.1f}-{2:.1f} nm: given {3:.4f} | corrected {4:.4f}'
           ' ({5:+.0f}%) | residual {6:.4f}{7}')
    margs = [
        '{0} '.format(label) if label else '', lo_nm, hi_nm,
        np.nanstd(block['given']), np.nanstd(block['corrected']),
        100 * (np.nanstd(block['corrected'])
              / max(np.nanstd(block['given']), 1e-30) - 1),
        np.nanstd(block['resid']),
        ' | {0:.2f}% masked as outliers'.format(100 * masked)
        if masked is not None else '']
    log(msg.format(*margs))
    return fig


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    ctx = load_context(args.cube, args.fit, args.source_dir, args.shrink,
                       args.shrink_smooth, args.smooth_components,
                       args.resolution, args.mask, args.mask_share,
                       clip={key_it: getattr(args, key_it)
                             for key_it in CLIP_KEYS})
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    pages = pages_for(ctx.get('objects'))
    with PdfPages(args.out) as pdf:
        for centre, width in (parse_window(spec) for spec in args.windows):
            for only, label in pages:
                fig = draw_window(ctx, centre, width, args.n_overplot, only,
                                  label)
                if fig is None:
                    continue
                if args.weight != 'flux':
                    # Said on the page, because it is the one thing here that
                    # panel 3 does NOT show: with correct.weight: velocity the
                    # files are corrected with amplitudes refitted per exposure
                    # in that metric, and these panels are drawn with the fit's
                    # own. The blocks are the same; the amplitudes in front of
                    # them are measured differently.
                    fig.text(
                        0.01, 0.003,
                        "panels drawn with the FIT's amplitudes; the files"
                        ' were corrected with amplitudes refitted on'
                        ' (dF/dv)\u00b2 (correct.weight: {0})'.format(
                            args.weight),
                        fontsize=7, color='#b26a00', ha='left')
                pdf.savefig(fig, dpi=RIVER_DPI)
                plt.close(fig)
    log('wrote {0}'.format(args.out))
    return None


if __name__ == '__main__':
    main()
