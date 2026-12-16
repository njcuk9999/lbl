#!/usr/bin/env python
"""Rebuild or correct an exposure from a two-frame fit, on its own wavelengths.

The `correct` stage of `lbl_pca2d`. Reads `twoframe_components.fits` and
puts the model back where the data came from: order by order, on the t.fits
file's native wavelengths, with each order taking the means of *its own
parity*.

    python -m lbl.pca2d.reconstruct \
        --fits outputs/<object>/<run>/twoframe_components.fits \
        --file data/<object>/<odometer>t.fits --out model.fits --plot model.pdf
    python -m lbl.pca2d.reconstruct --correct --all \
        --cube cache/cube_tfits_<key> \
        --fits outputs/<object>/<run>/twoframe_components.fits \
        --source-dir data/<object> \
        --corrected-dir outputs/<object>/<run>/corrected

WHAT THE NUMBERS ARE. The cube was high-passed in the log, so every quantity
here is `ln f - savgol(ln f)`: zero in the continuum, negative in a line. The
Savitzky-Golay continuum was never stored, by anyone, so this cannot be turned
back into a flux. It is the right quantity to subtract from a fresh spectrum
that has been through the same high-pass, and the wrong one to multiply
anything by.

THE MODEL, per exposure n and order parity p:

    y_n = S_n (T_p + P^T a_n)  +  mu[p]  +  Q^T b_n

`S_n` carries the star block from the stellar rest frame into the observer
frame, a translation of -pixel_shift(BERV) samples because the grid is
log-uniform. `T_p` is the star-frame mean: zero by default, a median template
with the fit's --template, one per parity with --mean iterate. The observer
block and its mean `mu[p]` do not move.

WHAT A CORRECTED FILE HOLDS is panel 3 of the sequence figure, exactly: the
flux with the observer block and its per-parity mean divided out, and NaN
wherever the fit gave the sample no weight (fit_weights_mask). The star block
stays, T_p included.

THE PARITY WRAPPING is the part that is easy to get wrong. A t.fits row set is
split into even and odd orders, and `mu_earth` was fitted once per parity, so
order k must take `mean_even` if k is even and `mean_odd` if it is odd. Using
one mean for both puts a static even-minus-odd offset into every
reconstructed order, which is exactly the artefact the per-parity means are
there to avoid. The star and Earth *components* have no parity: they are
single vectors over the whole grid, and only the means are per parity.
"""

from __future__ import annotations

import argparse
import os
from typing import (Any, Dict, List, Optional, Sequence, Set, Tuple,
                   Union)

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.interpolate import CubicSpline

from lbl.core.base_classes import LblPCA2DException
from .grids import pixel_shift
from .logger import log
from . import readers as _readers
from . import tfits as sptf
from . import twoframe as _bcd
from .nights import night_number, run_longitude
from .progress import bar as _bar

#: the same treatment twoframe.load_cube gives the cube, so a refitted
#: coefficient is comparable with the fit's own rather than to its own scale
RAMP_ZERO = _bcd.DEFAULT_RAMP_ZERO


#: how to read a file when no configuration is given, and so no instrument
#: to bridge through: a plain APERO t.fits, read natively (its own
#: FluxA/WaveA/BlazeA/Recon extensions), not agnostically
TFITS_CONFIG = {'input': {'format': 'tfits', 'reader': 'native'}}


def parse_args(
        argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--fits', required=True,
        help='the twoframe_components.fits the fit stage wrote')
    parser.add_argument(
        '--file', default=None,
        help='the t.fits to act on; matched to COEFFS by basename')
    parser.add_argument('--all', action='store_true',
                         help='every exposure in the fit, not just --file')
    parser.add_argument('--out', default=None,
                         help='write the model to this FITS')
    parser.add_argument('--plot', default=None,
                         help='write a check figure here')
    parser.add_argument(
        '--kernel-halfwidth', type=int, default=8,
        help='Lanczos support, must match the fit (default 8)')

    parser.add_argument(
        '--correct', action='store_true',
        help='divide the components out of the flux and write a'
             ' new t.fits named <stem>t_M-N.fits, M star'
             ' components and N Earth components removed. The'
             ' template and the observer means stay in: the'
             ' filename names components, so components are what'
             ' comes out')
    parser.add_argument('--n-star', type=int, default=None,
                         help='M, star components to remove (default: all in'
                              ' the fit)')
    parser.add_argument('--n-earth', type=int, default=None,
                         help='N, Earth components to remove (default: all'
                              ' in the fit)')
    parser.add_argument(
        '--max-sky-ratio', type=float, default=None,
        help="set to NaN any sample where the subtracted sky's"
             ' emission lines (the sky less its smooth background)'
             ' exceeded this many times the stellar flux.'
             ' Must match quality.max_sky_ratio of the fit, or the'
             ' corrected files carry samples the model never saw')
    parser.add_argument('--corrected-dir', default='corrected',
                         help='where the t_M-N.fits files go')
    parser.add_argument(
        '--residuals-dir', default=None,
        help="with --correct, also write the fit's residual of"
             ' every exposure there, in the source\'s format and'
             ' under its name: the flux replaced by ln f -'
             ' savgol(ln f) - the model, star and observer; needs'
             ' --cube and the fit\'s archive (fit.npz)')
    parser.add_argument(
        '--keep-name', action='store_true',
        help="write each corrected file under its source's own"
             ' name rather than <stem>t_M-N.fits: what LBL needs'
             ' when the corrected folder is one of its science'
             ' objects (lbl.recipes.lbl_pca2d), since its glob is'
             " the instrument's and the folder already says what"
             ' they are')
    parser.add_argument(
        '--source-dir', default=None,
        help='where to find the input t.fits when using --all or'
             ' --by-night')
    parser.add_argument(
        '--refit', action='store_true',
        help="fit each exposure's OWN coefficients against the"
             ' saved basis instead of reusing its night\'s. The'
             ' basis is the campaign\'s and stays fixed; only the'
             ' amplitudes are re-estimated. This is what'
             ' --by-night needs to be'
             ' honest: the sky changes within a night, so the'
             ' airglow amplitude of a 3-exposure visit is not one'
             ' number. Needs --config, the same YAML the cube was'
             ' built from, because the exposure has to be'
             ' resampled and high-passed exactly as the fit saw'
             ' it')
    parser.add_argument('--config', default=None,
                         help="the cube's YAML, required by --refit")
    parser.add_argument(
        '--by-night', action='store_true',
        help='correct EVERY t.fits in --source-dir, not only the'
             ' one file per night that carries coefficients. With'
             ' a nightly-stacked cube the fit sees one row per'
             ' night but the night was built from several'
             " exposures; this applies that night's coefficients"
             " to each of them, using each exposure's own BERV"
             ' to place the star basis. Nights absent from the'
             ' fit are skipped')
    parser.add_argument(
        '--nsig-cut', type=float, default=None,
        help='also NaN every sample whose residual, panel 5 of the'
             ' sequence figure, is beyond this many running robust'
             ' sigmas (outliers.residual_outliers); needs --cube')
    parser.add_argument(
        '--clip-window', type=int, default=151,
        help="the running sigma's box in grid samples; the"
             " high pass's own window is what the pipeline"
             ' passes')
    parser.add_argument(
        '--excursion-nsig', type=float, default=None,
        help='with --excursion-samples: flag every window of the'
             ' residual up to that many samples wide whose'
             ' aggregate significance is beyond this, the whole'
             ' window (outliers.excursions). The variance of a'
             " window's sum is measured from the residual's own"
             ' autocorrelation')
    parser.add_argument(
        '--excursion-samples', type=int, default=None,
        help='how wide those windows go, in grid samples; the'
             " pipeline passes the instrument's resolution element"
             ' times correct.excursion_elements')
    parser.add_argument(
        '--weight-floor', type=float, default=None,
        help='NaN where the LOOP down-weighted the sample below'
             " this fraction of its nominal weight: the fit's"
             ' weight is the mask (clipped_weights_mask). 0.5 ='
             ' |z| > 4.24 sigma with the clip at 3')
    parser.add_argument(
        '--bias-nsig', type=float, default=None,
        help='with --bias-samples: drop from every exposure the'
             ' columns whose MEAN residual over the exposures'
             ' exceeds this many sigmas (outliers.coherent_bias)')
    parser.add_argument('--bias-samples', type=int, default=None,
                         help='the width over which that mean is summed, in'
                              ' grid samples')
    parser.add_argument(
        '--excess-nsig', type=float, default=None,
        help='with --excess-samples: drop from every exposure the'
             ' observer columns whose chi2 over the exposures is'
             ' this many sigmas above the noise'
             ' (outliers.excess_rms)')
    parser.add_argument('--excess-chi2', type=float, default=None,
                         help='and whose windowed chi2 is above this')
    parser.add_argument('--excess-samples', type=int, default=None,
                         help='the width that chi2 is averaged over, in grid'
                              ' samples')
    parser.add_argument(
        '--column-frac', type=float, default=None,
        help='with --column-chi2: drop an observer column from'
             ' EVERY exposure when more than this fraction of'
             ' them is clipped there and the survivors are still'
             ' noisy')
    parser.add_argument(
        '--column-min-rows', type=int, default=10,
        help='the fewest exposures of a parity over which a'
             ' column gets a verdict from the column, bias and'
             ' excess tests (correct.column_min_rows)')
    parser.add_argument(
        '--column-chi2', type=float, default=None,
        help="the survivors' reduced chi2 above which such a"
             ' column goes; pure noise gives 0.97 after a 3 sigma'
             ' clip (outliers.expected_chi2)')
    parser.add_argument(
        '--star-column-frac', type=float, default=None,
        help='with --star-column-chi2 and --nsig-cut: the same as'
             " --column-frac in the STAR's frame, each exposure"
             ' carried by its shift; a star column flagged so is'
             ' masked in every exposure where it falls')
    parser.add_argument(
        '--star-column-chi2', type=float, default=None,
        help="the survivors' reduced chi2 above which such a star"
             ' column goes')
    parser.add_argument(
        '--star-bias-nsig', type=float, default=None,
        help='with --bias-samples: mask the star columns whose'
             ' MEAN residual over the exposures is beyond this'
             ' many sigmas, in every exposure where they fall'
             " (what the star's spectrum, or another star's"
             ' template, describes wrongly)')
    parser.add_argument(
        '--shrink', action='store_true',
        help='keep each observer component at a column only'
             ' where it is significant there, all exposures'
             ' together: Q_ji times max(0, 1 - 1/z^2), z the'
             " significance of Q_ji from every row's own weight,"
             " the weights scaled by the fit's reduced chi2"
             " (pca2d.shrink). Needs --cube and the fit's"
             ' archive')
    parser.add_argument(
        '--shrink-smooth', action='store_true',
        help='with --shrink: average each component\'s z^2 over'
             ' one resolution element before its factor is'
             ' taken, so a telluric line is judged over its'
             ' width. Needs --resolution')
    parser.add_argument(
        '--smooth-components', default=None,
        help="observer components, 1-based and comma-separated,"
             " to smooth by LBL's template filter over one"
             ' resolution element before they are shrunk and'
             ' divided out; for the components that are mostly'
             ' noise. Needs --resolution')
    parser.add_argument('--resolution', type=float, default=None,
                         help="the instrument's resolving power, the unit of"
                              ' the two smoothings above')
    parser.add_argument(
        '--weight', choices=('flux', 'velocity'), default='flux',
        help='the metric the REFITTED amplitudes are measured in.'
             " 'flux', every sample as the fit saw it. 'velocity',"
             " every sample weighted by the star's own derivative"
             ' there, (dT/dv)^2: what a contaminant does to a'
             ' radial velocity is set by its overlap with that'
             ' derivative, and a contaminant that is flat where'
             ' the star has structure moves no line. What is'
             ' divided out of the flux does not change, nor does'
             ' which samples are blanked; only how b is'
             ' measured. Implies --refit, and needs --resolution'
             " for the derivative's width")
    parser.add_argument(
        '--velocity-floor', type=float, default=VELOCITY_FLOOR,
        help='with --weight velocity, the weight a sample with'
             ' no velocity information keeps, as a fraction of'
             ' the median. Zero would leave a component that'
             ' lives only where the star is flat with no'
             ' amplitude at all')
    parser.add_argument(
        '--star-group', type=int, default=0,
        help='the first star-spectrum group of this object in a'
             ' joint fit, 2 x its index among the objects'
             ' (pca2d.joint); the order parity is added to it. 0'
             ' for one object')
    parser.add_argument(
        '--mask', choices=('exposure', 'common', 'none'),
        default='exposure',
        help='which samples a corrected file blanks: the ones'
             " its own exposure's fit gave no weight (exposure),"
             " the ones any exposure's did (common, so every"
             ' epoch carries the same set of lines), or none,'
             ' keeping the delivered flux there')
    parser.add_argument(
        '--mask-share', type=float, default=1.0,
        help='with --mask common, the fraction of exposures'
             ' that must have weighted a sample for it to be'
             ' kept. 1.0, the default, is the strict'
             ' intersection; below it the line set is still ONE'
             ' for the whole campaign, decided by a majority'
             ' rather than unanimously')
    parser.add_argument(
        '--permute-b', type=int, default=None, metavar='SEED',
        help='NULL TEST (pca2d.diagnostics): each night receives'
             ' the observer amplitudes of ANOTHER night, drawn'
             ' with this seed. This is not a correction')
    parser.add_argument(
        '--q-support', type=float, default=None, metavar='T',
        help='divide out the observer basis only where the'
             " cube's telluric transmission drops below T in at"
             ' least one exposure (pca2d.diagnostics). Needs'
             ' --cube')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument(
        '--workers', type=int, default=1,
        help='exposures corrected at once, in threads (1: one after'
             ' the other). The same files either way: each one is'
             ' read, refitted and written on its own')
    parser.add_argument(
        '--cube', default=None,
        help='the cube the fit was made from. With it, every sample'
             ' the fit gave no weight to is NaN in the corrected'
             ' file, exactly the samples panel 3 of the sequence'
             ' figure hides')
    args = parser.parse_args(argv)
    if not args.file and not args.all and not args.by_night:
        parser.error('give --file, or --all for every exposure in the fit,'
                      ' or --by-night for every exposure in --source-dir')
    return args


def load_model(path: str) -> Dict[str, Any]:
    """The basis, the means and the coefficient table, as plain arrays."""
    with fits.open(path) as handle:
        head = handle[0].header
        basis = handle['BASIS'].data
        coeffs = Table(handle['COEFFS'].data)
        n_star, n_earth = int(head['NSTAR']), int(head['NEARTH'])
        model = {
            'grid': np.asarray(basis['wavelength'], dtype=np.float64),
            'template': np.asarray(basis['template'], dtype=np.float64),
            # (n_star, M) even with no star component at all: an empty list
            # gives a one-dimensional array, and everything downstream (the
            # refit of every exposure first) asks the basis how many columns
            # it has.
            'P': (np.array(
                      [basis['star_pc{}'.format(comp_it + 1)]
                       for comp_it in range(n_star)],
                      dtype=np.float64) if n_star else
                  np.zeros((0, len(basis['wavelength'])), dtype=np.float64)),
            'Q': np.array(
                [basis['earth_pc{}'.format(comp_it + 1)]
                 for comp_it in range(n_earth)],
                dtype=np.float64),
            'dv': float(head['DV']),
            'n_star': n_star, 'n_earth': n_earth,
            'content': head.get('CONTENT', '?'),
            'coeffs': coeffs,
            # the fit's MAD cut, in sigma (0: none), for what is said of the
            #   exposures it rejected
            'max_mad': float(head.get('MAXMAD', 0.0) or 0.0),
            # the observer basis, when it was frozen from an earlier fit
            #   (--earth-basis) rather than fitted on this cube: carried into
            #   every corrected spectrum's own header (PCA2FRZ, correct_file)
            'earth_basis': str(head.get('EARTHBAS', '') or ''),
            'earth_basis_id': str(head.get('EARTHBID', '') or ''),
        }
        names = [col for col in basis.columns.names
                 if col.startswith('mean_')]
        # ordered even, odd -- the same order parity % 2 indexes
        model['means'] = {
            name_it.split('_', 1)[1]: np.asarray(basis[name_it],
                                                  dtype=np.float64)
            for name_it in names}
        # the star-frame mean of each parity, from a --mean iterate fit; None
        # from any other, which has the single `template` instead
        names = [col for col in basis.columns.names
                 if col.startswith('template_')]
        model['templates'] = ({name_it.split('_', 1)[1]:
                               np.asarray(basis[name_it], dtype=np.float64)
                               for name_it in names} or None)
        # where the fit had data, from its own weight sums per parity: the
        # correction may touch a grid sample only there. Not read off the
        # observer mean (mean != 0), which a fit that keeps no observer mean
        # (--mean star) has at zero everywhere.
        sums = [col for col in basis.columns.names
                 if col.startswith('weight_sum_')]
        model['support'] = (
            np.any([np.asarray(basis[col], dtype=np.float64) > 0
                    for col in sums], axis=0) if sums else None)
    return model


def group_of(
        model: Dict[str, Any], parity: int, groups: int) -> int:
    """Which star-spectrum group an order of this parity belongs to.

    One object has two, the even orders and the odd ones. A joint fit of
    several objects has two per object, labelled 2 * index + parity, since
    every star has its own spectrum while a parity means the same thing for
    all of them. The correction of one object's files is told which pair is
    its own, in model['star_group'] (reconstruct --star-group).
    """
    return ((int(model.get('star_group', 0)) + int(parity) % 2)
            % max(int(groups), 1))


def template_for(model: Dict[str, Any], parity: int) -> np.ndarray:
    """The star-frame mean for an order of this parity (0 even, 1 odd)."""
    per_parity = model.get('templates')
    if per_parity:
        names = list(per_parity.keys())
        return per_parity[names[group_of(model, parity, len(names))]]
    return model['template']


def exposure_row(coeffs: Table, filename: str, max_mad: float = 0.0,
                 refit: bool = False, plotted: bool = False) -> Any:
    """The COEFFS row for this file, matched on basename.

    An exposure the fit's MAD cut rejected is said BY NAME, with its date,
    its BERV and the cut, and with what happens to it here, which depends
    on the correction:

        refit      its coefficients are fitted again on its own spectrum,
                   and its observer components divided out as for any other
        no refit   its coefficients are the fit's zeros: nothing of the
                   observer components is divided out of it
        plotted    the model drawn for it (reconstruct of one file) is the
                   template plus the means, nothing else
    """
    want = os.path.basename(filename)
    names = [os.path.basename(str(entry)) for entry in coeffs['filename']]
    if want not in names:
        stem = want.replace('t.fits', '')
        near = [name for name in names if stem[:20] in name][:3]
        nearest = '; nearest: {}'.format(', '.join(near)) if near else ''
        raise SystemExit('{} is not in the fit{}'.format(want, nearest))
    row = coeffs[names.index(want)]
    if bool(row['rejected']):
        cut = ' at {:.1f} sigma'.format(max_mad) if max_mad else ''
        who = ("{} (BJD {:.5f}, BERV {:+.2f} km/s) was rejected by the fit's"
               ' MAD cut{} and left out of its basis'.format(
                   want, float(row['bjd']), float(row['berv']), cut))
        if refit:
            msg = ('  {}: its coefficients are fitted again on its own'
                   ' spectrum (refit), and its observer components divided'
                   ' out as for the others')
            margs = [who]
            log(msg.format(*margs), 'info')
        elif plotted:
            msg = ('{}: its coefficients are zeros, and the model drawn'
                   ' below is the template plus the means, nothing else')
            margs = [who]
            log(msg.format(*margs), 'warn')
        else:
            msg = ('  {}: its coefficients are zeros, so none of the'
                   ' observer components is divided out of it (its'
                   ' corrected file is the delivered spectrum, less the'
                   ' observer-frame mean when the fit keeps one)')
            margs = [who]
            log(msg.format(*margs), 'warn')
    return row


def model_on_grid(
        model: Dict[str, Any], row: Any
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The full model on the grid, split into what moves and what does not.

    Returned separately because only the star half is shifted, and keeping
    them apart is what lets the caller add the right parity's means
    afterwards: the star-frame one (template_for) before the carry, the
    observer one after.
    """
    n_star, n_earth = model['n_star'], model['n_earth']
    star_amplitudes = np.array(
        [row['a{}'.format(comp_it + 1)] for comp_it in range(n_star)])
    earth_amplitudes = np.array(
        [row['b{}'.format(comp_it + 1)] for comp_it in range(n_earth)])
    # the parity's template goes on per order
    star_rest = star_amplitudes @ model['P']
    earth = earth_amplitudes @ model['Q']
    return star_rest, earth, star_amplitudes, earth_amplitudes


def carry_star(star_rest: np.ndarray, berv: float, dv: float,
               halfwidth: int = 8) -> np.ndarray:
    """S_n applied to the star-frame vector: translate by -pixel_shift(BERV).

    Exactly the operator the fit used, taken from twoframe so the two can never
    drift apart. A stellar feature sits at lambda_bary = lambda_obs D(BERV), D
    the relativistic Doppler factor, so star -> observer is minus
    grids.pixel_shift(BERV, dv).
    """
    delta = np.array([-float(pixel_shift(float(berv), dv))])
    shifter = _bcd.SHIFTERS['lanczos'](
        star_rest.size, a=halfwidth,
        max_shift=int(np.ceil(abs(delta[0]))) + 2)
    prepared = shifter.prepare(star_rest[None, :])
    return shifter.carry(prepared, delta)[0, 0]


def reconstruct(
        model: Dict[str, Any], row: Any, halfwidth: int = 8,
        path: Optional[str] = None, config: Optional[Dict[str, Any]] = None
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The model resampled onto every order of the file's own wavelength grid.

    Returns (wave, recon, parity): each (n_orders, n_pixels), parity per order.
    Samples the basis does not cover come back NaN rather than zero: zero is a
    meaningful value in a high-passed spectrum, "continuum", and handing back a
    flat continuum where the model has nothing to say would be a lie.

    `config` says how to read the file; without one it is a t.fits.
    """
    payload = _readers.read_any(path, config or TFITS_CONFIG)
    wave = payload['wave']
    n_orders, n_pixels = wave.shape
    grid = model['grid']

    star_rest, earth, _, _ = model_on_grid(model, row)
    star_obs = [carry_star(template_for(model, parity_it) + star_rest,
                           row['berv'], model['dv'], halfwidth)
                for parity_it in (0, 1)]

    names = list(model['means'].keys())          # even, odd
    recon = np.full((n_orders, n_pixels), np.nan)
    parity = np.arange(n_orders) % 2
    for order in range(n_orders):
        group = group_of(model, parity[order], len(names))
        mean = model['means'][names[group]]
        total = star_obs[parity[order]] + earth + mean
        # the basis has no support where the mean is exactly zero, and that is
        # per parity, so the mask has to be rebuilt for each order's parity
        support = mean != 0.0
        if model.get('support') is not None:
            support = support | model['support']     # see order_correction
        order_wave = wave[order]
        finite = np.isfinite(order_wave)
        if not finite.any():
            continue
        lo_idx = max(np.searchsorted(grid, np.nanmin(order_wave)) - 4, 0)
        hi_idx = min(np.searchsorted(grid, np.nanmax(order_wave)) + 4,
                     grid.size)
        if hi_idx - lo_idx < 4:
            continue
        seg_g = grid[lo_idx:hi_idx]
        seg_v = total[lo_idx:hi_idx]
        seg_s = support[lo_idx:hi_idx]
        spline = CubicSpline(seg_g, np.where(seg_s, seg_v, 0.0),
                              extrapolate=False)
        values = spline(order_wave)
        # drop any sample whose neighbourhood on the grid was not supported
        nearest = np.clip(np.searchsorted(seg_g, order_wave) - 1, 0,
                           seg_s.size - 2)
        covered = seg_s[nearest] & seg_s[nearest + 1]
        recon[order] = np.where(finite & covered, values, np.nan)
    return wave, recon, parity


def correction_on_grid(
        model: Dict[str, Any], row: Any, n_star: Optional[int] = None,
        n_earth: Optional[int] = None, halfwidth: int = 8
        ) -> Tuple[np.ndarray, int, int]:
    """The part of the model a correction removes, on the magic grid.

    The components only: M star and N Earth, the pair `t_M-N.fits` is named
    after. Never the template, the star's mean spectrum, whose removal would
    not be a correction but a different product. The observer-frame mean the
    fit took out of each parity is not here either, only because which one
    applies depends on the order: order_correction adds it, order by order,
    together with the observer components.

    M and N may be smaller than the fit's, which is the point of naming the
    file after them: t_5-5, t_0-5 and t_5-0 are three different corrections
    of the same exposure and the filename is what tells them apart.
    """
    star_removed = model['n_star'] if n_star is None else int(n_star)
    earth_removed = model['n_earth'] if n_earth is None else int(n_earth)
    if (not 0 <= star_removed <= model['n_star']
            or not 0 <= earth_removed <= model['n_earth']):
        emsg = ('the fit has {} star and {} Earth components; asked for'
               ' {} and {}')
        eargs = [model['n_star'], model['n_earth'], star_removed,
                earth_removed]
        raise SystemExit(emsg.format(*eargs))
    star_rest = np.zeros(model['grid'].size)
    if star_removed:
        star_amplitudes = np.array(
            [row['a{}'.format(comp_it + 1)]
             for comp_it in range(star_removed)])
        star_rest = star_amplitudes @ model['P'][:star_removed]
    earth = np.zeros(model['grid'].size)
    if earth_removed:
        earth_amplitudes = np.array(
            [row['b{}'.format(comp_it + 1)]
             for comp_it in range(earth_removed)])
        # the observer basis as the correct stage divides it out: shrunk by
        # its significance, some components smoothed first (--shrink,
        # --smooth-components); the fit's own Q otherwise
        observer_basis = model.get('Q_correct')
        observer_basis = (model['Q'] if observer_basis is None
                           else observer_basis)[:earth_removed]
        earth = earth_amplitudes @ observer_basis
    star_obs = (carry_star(star_rest, row['berv'], model['dv'], halfwidth)
                if star_removed else star_rest)
    return star_obs + earth, star_removed, earth_removed


def _field(row: Any, name: str) -> Optional[float]:
    """row[name] as a float, None when the row has no such field.

    Not `name in row`: on a FITS or astropy table row that asks whether the
    name is one of the row's VALUES, which it never is, and a card guarded
    that way (PCASTR_V) would never be written to a corrected file.
    """
    try:
        return float(row[name])
    except (KeyError, ValueError, IndexError, TypeError):
        return None


def coefficient_cards(
        model: Dict[str, Any], row: Any, n_star_removed: int,
        n_earth_removed: int
        ) -> List[Tuple[str, Union[float, int], str]]:
    """The fit's coefficients for one exposure, as (keyword, value, comment).

    Every component the fit HAS, not only the ones divided out. With
    correct.n_star = 0 the star coefficients are exactly what stays in the
    corrected flux, and they are the thing a velocity is worth correlating
    against afterwards; nothing downstream carries them otherwise, since an rdb
    knows only what LBL measured.

    Every keyword here is PCASTR or PCAOBS and then either a two-digit index or
    _N and _D, so one prefix names the frame and the suffix names the number.
    The PCA2xxxx keywords beside them are the ones that belong to the run as a
    whole rather than to one frame: PCA2BERV, PCA2NPIX, PCA2REJ.

    Two digits and not three. A FITS keyword is eight characters: PCASTR001
    would be nine, and astropy would write it as a HIERARCH card, which is not
    what a file whose whole point is to stay an ordinary t.fits should carry.
    Ninety-nine components is already twice what the validator calls sane.
    """
    cards = []
    # The velocity the fit took out of the observer block's reach. Reported and
    # NOT applied: the corrected flux is the delivered flux with the observer
    # components divided out, and this number is what would have been written
    # into it had the term not been fitted.
    vrad = _field(row, 'vrad_fit')
    if vrad is not None and np.isfinite(vrad):
        cards.append(('PCASTR_V', vrad, 'm/s, star shift the fit absorbed'))
    for prefix, letter, count, removed, frame in (
            ('PCASTR', 'a', model['n_star'], n_star_removed, 'star'),
            ('PCAOBS', 'b', model['n_earth'], n_earth_removed, 'observer')):
        if count > 99:
            msg = ('{} {} components is more than the {}01..99 keywords'
                   ' can name; the rest are not written to the header')
            margs = [count, frame, prefix]
            log(msg.format(*margs), 'warn')
        listed = min(int(count), 99)
        # Two counts, and they are different numbers: _N is how many amplitude
        # cards follow, so a reader loops without guessing, and _D is how many
        # of those components were actually divided out of the flux. With
        # correct.n_star = 0 the first is 2 and the second is 0.
        cards.append(('{}_N'.format(prefix), listed,
                      '{}-frame comps listed, {}01..{:02d}'.format(
                          frame, prefix, listed)))
        cards.append(('{}_D'.format(prefix), int(removed),
                      '{}-frame comps divided out of the flux'.format(
                          frame)))
        for comp_it in range(listed):
            key = '{}{:02d}'.format(prefix, comp_it + 1)
            value = float(row['{}{}'.format(letter, comp_it + 1)])
            cards.append((key, value, '{}-frame comp {} amplitude, {}'.format(
                          frame, comp_it + 1, 'divided out'
                          if comp_it < removed else 'left in the flux')))
    return cards


def mean_divided(model: Dict[str, Any], n_earth: int) -> bool:
    """Whether an observer-frame mean was actually taken out of this file.

    Not whether one would have been ADDED: the nominal, `mean: star`, keeps no
    observer mean at all, so its means are zero everywhere and order_correction
    adds nothing. bool(n_earth) would read True on every nominal file while
    no mean of the kind exists. A provenance card that has to be interpreted
    is worse than no card, because it is read by whoever was not there when
    the run was made.
    """
    if not n_earth:
        return False
    return any(np.any(np.asarray(mean_it) != 0.0)
               for mean_it in (model.get('means') or {}).values())


def order_correction(
        model: Dict[str, Any], correction: np.ndarray, n_earth: int,
        order: int, wave: np.ndarray
        ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """What correct_file divides out of one order, on that order's own pixels.

    Returns (values, live): the model in ln f at each pixel, and where it may
    be applied, or None when the order misses the grid. `correction` is
    correction_on_grid's, the components. To it goes the mean the fit
    subtracted from this order's parity before solving for them, whenever any
    observer component is divided out: panel 3 of the sequence figure, "what a
    corrected file holds", is the data minus that mean minus the observer
    block, and a file that kept the mean would keep a static observer-frame
    pattern the panel shows removed (stripes along the telluric bands). It
    belongs to the observer block, so a file that divides none of it out,
    t_k-0, keeps it.
    """
    names = list(model['means'].keys())
    grid = model['grid']
    mean = model['means'][names[group_of(model, order, len(names))]]
    # where the fit had data: its own weight sums, and also wherever the
    # observer mean is not zero. A fit that keeps no observer mean (--mean
    # star) has one that is zero everywhere, and the mean alone would then
    # leave nothing to correct.
    support = mean != 0.0
    if model.get('support') is not None:
        support = support | model['support']
    finite = np.isfinite(wave)
    if not finite.any():
        return None
    lo_idx = max(np.searchsorted(grid, np.nanmin(wave)) - 4, 0)
    hi_idx = min(np.searchsorted(grid, np.nanmax(wave)) + 4, grid.size)
    if hi_idx - lo_idx < 4:
        return None
    total = correction + mean if n_earth else correction
    seg_g, seg_s = grid[lo_idx:hi_idx], support[lo_idx:hi_idx]
    spline = CubicSpline(seg_g, np.where(seg_s, total[lo_idx:hi_idx], 0.0),
                         extrapolate=False)
    values = spline(wave)
    nearest = np.clip(np.searchsorted(seg_g, wave) - 1, 0, seg_s.size - 2)
    live = (finite & seg_s[nearest] & seg_s[nearest + 1]
            & np.isfinite(values))
    return values, live


def refit_weights(
        values: np.ndarray, good: np.ndarray, sigma: np.ndarray,
        trans: Optional[np.ndarray],
        weights: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """The weights of an exposure refitted at correction time: those the fit
    read from the cube (twoframe.load_cube), sample by sample. 1/sigma^2
    where the sample is good; zero under the pixel SNR threshold
    (weights.min_pixel_snr, 1/sigma being the SNR of the log flux), or, when
    a configuration asks for it, under the DEPTH threshold
    (weights.ln_clip_low); the telluric ramp; the grid's edges.

    THE DEPTH THRESHOLD IS OFF UNLESS ASKED FOR, as in the fit, and the two
    must agree: at -0.5 it gives no weight to the bottom of every line
    deeper than 39% of its continuum, and with mask: exposure, the mask a
    refit file writes, those line cores would be NaN in every corrected
    file."""
    weights = weights or {}
    sigma = np.asarray(sigma, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        sample_weights = np.where(
            good & np.isfinite(sigma) & (sigma > 0),
            1.0 / np.where(sigma > 0, sigma, 1.0) ** 2, 0.0)
    sample_weights[~np.isfinite(values)] = 0.0
    min_snr = weights.get('min_pixel_snr', _bcd.DEFAULT_MIN_PIXEL_SNR)
    if min_snr is not None:
        with np.errstate(divide='ignore', invalid='ignore'):
            sample_weights[~(1.0 / sigma >= float(min_snr))] = 0.0
    elif weights.get('ln_clip_low') is not None:
        sample_weights[values < float(weights['ln_clip_low'])] = 0.0
    if trans is not None:
        ramp_zero = float(weights.get('telluric_ramp_zero', RAMP_ZERO))
        sample_weights *= np.clip(
            (trans - ramp_zero) / (1.0 - ramp_zero), 0.0, 1.0)
    sample_weights[:, :_bcd.EDGE] = 0.0
    sample_weights[:, -_bcd.EDGE:] = 0.0
    return sample_weights


def mask_for(
        mode: str, own_alive: Optional[np.ndarray],
        alive_by_file: Optional[Dict[str, np.ndarray]], name: str,
        row_name: Optional[str] = None) -> Optional[np.ndarray]:
    """Which samples a corrected file blanks, under correct --mask.

    `none` blanks nothing. `common` blanks every sample too few of the star's
    exposures weighted, one set for all of them, and it says so even in the
    refit path: that path computes a mask from the exposure's own weights, and
    leaving it in charge would make the option do nothing at all on a
    nightly-stacked target, where every file goes through it. `exposure` blanks
    what that exposure lost, the refit's own mask when it has one.

    `alive_by_file` is by the cube's rows, each object of a joint fit with its
    own set (fit_weights_mask). A file is looked up by its own name, then by
    `row_name`, the row it went into on a stacked cube (cut_key). A file of
    neither is out of the cube, and takes the set of a one-object cube's only
    campaign.
    """
    if mode == 'none':
        return None
    known = None
    if alive_by_file:
        known = alive_by_file.get(name)
        if known is None and row_name is not None:
            known = alive_by_file.get(row_name)
    if mode == 'common' and alive_by_file:
        return (known if known is not None
                else next(iter(alive_by_file.values())))
    if own_alive is not None:
        return own_alive
    return known


def star_support(model: Dict[str, Any]) -> Optional[np.ndarray]:
    """The grid samples the star basis constrains, or None when the fit has no
    star component at all.

    A fit with n_star 0 stores an empty P, and np.any over the first axis of an
    empty array gives a scalar, which the refit of every exposure cannot use.
    There is nothing to guard then: gap_guard falls back on the weights' own
    support.
    """
    # not atleast_2d: an empty P of one dimension becomes (1, 0) under it, and
    # the answer would be an empty vector rather than "there is no support"
    star_basis = np.asarray(model['P'])
    if star_basis.ndim != 2 or not star_basis.size:
        return None
    return np.any(star_basis != 0, axis=0)


def clipped_weights_mask(
        cube: str, fit_path: str, floor: float = 0.5
        ) -> Optional[Dict[str, np.ndarray]]:
    """The samples the LOOP down-weighted below `floor`: name -> (2, grid).

    The loop's weight IS the mask: a sample listened to at less
    than half its nominal weight is not half a measurement, it is a
    measurement the model did not describe, and handing it to LBL corrected
    by a model it did not help build makes no sense.

    PER EXPOSURE, and not common to all, because that is what the thing is:
    the factor falls below 0.5 for a fraction of a percent of an exposure's
    samples, and hardly ever in the same column for more than a few
    exposures. These are local accidents, not regions, and masking them
    everywhere would throw away hundreds of times too much. The common line
    set, for its part, still comes from fit_weights_mask.

    A factor of 0.5 is |z| > clip * sqrt(2), i.e. 4.24 sigma at clip = 3.
    """
    fit = np.load(fit_path)
    if 'clip_factor' not in getattr(fit, 'files', []):
        return None
    factor = np.asarray(fit['clip_factor'], dtype=float)
    if not factor.size:
        return {}
    rows = np.asarray(fit['clip_rows'], dtype=np.int64)
    cols = np.asarray(fit['clip_cols'], dtype=np.int64)
    below = factor < float(floor)
    rows, cols = rows[below], cols[below]
    _, _, weights_cube, meta = _bcd.load_cube(cube, dtype=np.float32,
                                              columns=np.arange(0, 1))
    n_rows = weights_cube.shape[0]
    grid = np.asarray(fit['grid']) if 'grid' in fit.files else None
    n_cols = int(grid.size) if grid is not None else int(cols.max() + 1)
    parity = _bcd.row_parity(meta, n_rows)
    names = [os.path.basename(str(entry)) for entry in meta['filename']]
    out: Dict[str, np.ndarray] = {}
    for name in names:
        out.setdefault(name, np.zeros((2, n_cols), dtype=bool))
    for row_idx, col_idx in zip(rows, cols):
        if row_idx < n_rows and col_idx < n_cols:
            out[names[row_idx]][int(parity[row_idx]) % 2][col_idx] = True
    return out


def fit_weights_mask(
        cube: str, mode: str = 'exposure', share: float = 1.0,
        weighting: Optional[Dict[str, Any]] = None
        ) -> Dict[str, np.ndarray]:
    """The grid samples the fit weighted, per exposure: file name -> (2, grid).

    With mode "common" every exposure gets the same mask, the samples EVERY
    exposure weighted: a file otherwise blanks its own, so each epoch is
    measured on its own set of lines and the set moves from one to the next.
    That alone adds scatter to the velocities with no correction applied at
    all, while the error per exposure does not move: a line set that moves is
    not lost information, it is scatter. The common mask costs a few percent
    more of each exposure's samples in exchange.

    Exactly what panel 3 of the sequence figure shows and nothing else: the
    weights the fit read from the cube (twoframe.load_cube, with the figure's
    own defaults) and, as the figure does, not a sample stranded between gaps
    (plotting.live_mask). Row 0 is the even orders, row 1 the odd ones.
    """
    from .plotting import live_mask
    _, _, weights_cube, meta = _bcd.load_cube(cube, dtype=np.float32,
                                              **(weighting or {}))
    parity = _bcd.row_parity(meta, weights_cube.shape[0])
    names = [os.path.basename(str(entry)) for entry in meta['filename']]
    out: Dict[str, np.ndarray] = {}
    for row_it, name in enumerate(names):
        out.setdefault(name, np.zeros((2, weights_cube.shape[1]), dtype=bool))
        out[name][int(parity[row_it]) % 2] = live_mask(
            weights_cube[row_it:row_it + 1])[0]
    if str(mode) == 'common':
        # one set of lines per CAMPAIGN, and a joint cube holds several of
        # them. Intersected over all of them instead, a sample lost by one
        # night of the faintest star would be blanked in every exposure of
        # the brightest, nearly doubling the NaN of its corrected files in
        # the worst bands. Each object keeps its own.
        names_of: Dict[str, Set[str]] = {}
        # an astropy Table or a FITS record array, depending on the caller
        dtype_names = getattr(getattr(meta, 'dtype', None), 'names', None)
        columns = (list(getattr(meta, 'colnames', None) or [])
                   or list(dtype_names or []))
        objects = (np.asarray(meta['object']) if 'object' in columns
                   else np.zeros(weights_cube.shape[0], dtype=int))
        for row_it, name in enumerate(names):
            names_of.setdefault(str(objects[row_it]), set()).add(name)
        # `share` IS THE FRACTION OF EXPOSURES NEEDED TO KEEP A SAMPLE, and
        # 1.0 is the strict intersection.
        #
        # Why make it a setting: the intersection requires the agreement of
        # ALL exposures, which is cheap when they cover the same interval,
        # and very expensive when they do not: with input.to_observer each
        # exposure is shifted by its own BERV, the intersection of many
        # shifted intervals is much smaller than each of them, and the share
        # of NaN pixels can double against the delivered grid.
        #
        # Lowering the threshold does not give a per-exposure mask (mask:
        # exposure, which degrades the velocities badly because each
        # exposure then keeps a DIFFERENT set of lines): the set stays ONE
        # for the campaign, it is only decided by majority rather than
        # unanimously.
        fraction = float(share)
        for group in names_of.values():
            if fraction >= 1.0:
                shared = np.ones((2, weights_cube.shape[1]), dtype=bool)
                for name in group:
                    shared &= out[name]
            else:
                votes = np.zeros((2, weights_cube.shape[1]), dtype=np.int32)
                for name in group:
                    votes += out[name]
                shared = votes >= max(1, int(np.ceil(fraction * len(group))))
            _enough_in_common(shared, group, out, fraction,
                              joint=len(names_of) > 1)
            for name in group:
                out[name] = shared.copy()
    return out


#: the least the common mask keeps of the samples a campaign's exposures
#: weighted (any of them): below it, the corrected files are all but empty
MIN_COMMON_SHARE = 0.05


def _enough_in_common(
        shared: np.ndarray, group: Any, alive: Dict[str, np.ndarray],
        fraction: float, joint: bool = False) -> None:
    """Stop when the common mask keeps under MIN_COMMON_SHARE of what the
    campaign's exposures weighted: its corrected files would be all but NaN,
    and LBL's template and mask, made from them, fail further on with
    nothing said of why. It happens when a few exposures weight almost
    nothing (a pixel SNR under the fit's floor nearly everywhere): those are
    named. In a joint fit, a warning, and the run goes on: the basis is the
    others' too."""
    weighted = np.zeros_like(shared)
    for name in group:
        weighted |= alive[name]
    if not weighted.any():
        return
    kept = float(shared.sum()) / float(weighted.sum())
    if kept >= MIN_COMMON_SHARE:
        return
    own = sorted((float(alive[name].sum()) / float(weighted.sum()), name)
                 for name in group)
    faintest = ', '.join('{} {:.1f}%'.format(name, 100 * part)
                         for part, name in own[:3])
    message = (
        'the corrected files would keep {:.2f}% of the samples the {}'
        ' exposures weighted: a sample is kept where {:.0f}% of them'
        ' weighted it (mask_share {:.2f}), and the faintest weight almost'
        ' nothing ({}, of those samples). Leave the faintest exposures'
        " out of the object's folder, or lower mask_share in the PCA2D"
        ' settings'.format(100 * kept, len(group), 100 * fraction,
                            fraction, faintest))
    if joint:
        log('  ' + message, 'warn')
        return
    raise LblPCA2DException(message + '; nothing is written')


def weighted_on_pixels(
        alive: np.ndarray, wave: np.ndarray, grid: np.ndarray
        ) -> np.ndarray:
    """Which of an order's pixels fall on grid samples the fit weighted.

    A pixel counts as weighted when both grid samples around it were, the rule
    order_correction uses for the basis support. Pixels outside the grid are
    outside the fit altogether and come back True, since there is no panel 3
    there to match.
    """
    inside = np.isfinite(wave) & (wave >= grid[0]) & (wave <= grid[-1])
    near = np.clip(np.searchsorted(grid, np.where(inside, wave, grid[0])) - 1,
                   0, grid.size - 2)
    return ~inside | (alive[near] & alive[near + 1])


def flux_and_wave(
        path: str, config: Optional[Dict[str, Any]], out: fits.HDUList
        ) -> Tuple[np.ndarray, np.ndarray, bool, Any]:
    """The flux of a spectrum and its wavelengths, and where the flux is in
    its open copy `out`: (flux, wave, bridged, place). Through LBL's class
    (bridged) for an instrument pca2d does not read itself: the flux and the
    wavelengths as the class reads them, in the frame the fit was made in
    (input.to_observer), and the place of that flux in the file
    (readers.flux_place: (extension, column)); otherwise from the
    extension table the reader uses (a file that holds both a fibre-combined
    (AB) flux and a single-fibre (A) one has the AB extensions read), the
    place being the flux's extension."""
    bridged = config is not None and not _readers.reads_natively(config)
    if bridged:
        payload = _readers.read_any(path, config)
        flux = np.atleast_2d(np.asarray(payload['flux'], dtype=np.float64))
        wave = np.atleast_2d(np.asarray(payload['wave'], dtype=np.float64))
        place = _readers.flux_place(_readers.profile_of(config), path, flux)
        if place is None:
            emsg = ('{}: cannot find where the flux is in the file, so'
                   ' nothing is written rather than writing in the wrong'
                   ' place')
            eargs = [os.path.basename(path)]
            raise SystemExit(emsg.format(*eargs))
        return flux, wave, True, place
    e_flux, e_wave, _, _ = sptf.extensions_for(out)
    flux = np.asarray(out[e_flux].data, dtype=np.float64)
    wave = np.asarray(out[e_wave].data, dtype=np.float64)
    return flux, wave, False, e_flux


def correct_file(
        model: Dict[str, Any], row: Any, path: str, outdir: str,
        n_star: Optional[int] = None, n_earth: Optional[int] = None,
        halfwidth: int = 8, overwrite: bool = False,
        max_sky: Optional[float] = None,
        alive: Optional[np.ndarray] = None,
        clipped: Optional[np.ndarray] = None,
        clip_nsig: Optional[float] = None, refit: bool = False,
        weight: str = 'flux',
        clip_columns: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None,
        keep_name: bool = False) -> Tuple[str, int, int]:
    """Write a t.fits with the model divided out. Returns the new path.

    The model lives in `ln f - savgol(ln f)`, so removing it from the flux is a
    division, not a subtraction:

        f_corrected = f * exp(-model)

    with the model the components and, with any observer component, the parity
    mean the fit removed first (order_correction). That leaves the
    Savitzky-Golay continuum exactly where it was. That matters:
    the continuum was never part of the fit and never stored, so anything that
    claimed to reconstruct it would be inventing it.

    Every other extension is copied untouched, including Recon and the
    blaze, so the result is still a t.fits and still reducible by anything
    that reads one. Samples outside the basis support keep their original
    flux rather than being blanked: the correction has nothing to say
    there, which is not the same as the flux being unknown.
    """
    correction, star_removed, earth_removed = correction_on_grid(
        model, row, n_star, n_earth, halfwidth)

    # THE CORRECTED FILE HAS THE SAME FORMAT AS THE ORIGINAL. It is a copy
    # whose flux is replaced, and nothing else: a t.fits stays a t.fits, a
    # pipeline's 2D product stays that product, an HDF5 stays an HDF5,
    # every one of them readable by whatever reads the original, with no
    # later LBL step (lbl_compute, lbl_compile...) needing to know a
    # correction was ever applied. For an instrument pca2d does not read
    # itself (bridged), that copy is made by the instrument's own class
    # (Instrument.write_pca2d_corrected), never by pca2d opening a FITS
    # file of its own accord: only a file read NATIVELY (input.reader
    # explicitly 'tfits'/'native') is opened here, by its known
    # extensions. A FITS opened only for the native path, or not opened
    # at all here for the bridged one.
    bridged = config is not None and not _readers.reads_natively(config)
    inst = _readers.profile_of(config) if bridged else None
    out = None
    if bridged:
        payload = _readers.read_any(path, config)
        flux = np.atleast_2d(np.asarray(payload['flux'], dtype=np.float64))
        wave = np.atleast_2d(np.asarray(payload['wave'], dtype=np.float64))
        place = None
    else:
        with sptf.robust_open(path) as hdulist:
            out = fits.HDUList([hdu_it.copy() for hdu_it in hdulist])
        flux, wave, _, place = flux_and_wave(path, config, out)
    e_flux = None if bridged else place
    n_orders = flux.shape[0]
    touched = 0
    blanked = 0
    n_clipped = 0
    # WHAT THE FLUX IS MULTIPLIED BY, sample by sample: exp(-model) where the
    # model applies, 1 where it has nothing to say, NaN where the sample is
    # blanked. A factor rather than the corrected flux, because what a file
    # holds is not always the flux LBL reads but is proportional to it
    # (_readers.scale_flux)
    factor = np.ones_like(flux)
    for order in range(n_orders):
        got = order_correction(model, correction, earth_removed, order,
                               wave[order])
        if got is None:
            continue
        values, live = got
        factor[order] = np.where(live, np.exp(-values), 1.0)
        if alive is not None:
            # NaN wherever the fit gave the sample no weight: exactly the
            # samples panel 3 of the sequence figure hides. The model there
            # was constrained by nothing, and a flux corrected by it is not
            # one.
            bad = ~weighted_on_pixels(alive[order % 2], wave[order],
                                       model['grid'])
            blanked += int((bad & np.isfinite(flux[order])).sum())
            factor[order][bad] = np.nan
        if clipped is not None:
            # NaN wherever the residual, panel 5, put a grid sample beside the
            # pixel beyond the clip: the model explains the rest of the order
            # and not that, whatever it is
            cut = ~weighted_on_pixels(~clipped[order % 2], wave[order],
                                       model['grid'])
            n_clipped += int((cut & np.isfinite(flux[order])
                              & np.isfinite(factor[order])).sum())
            factor[order][cut] = np.nan
        touched += int(live.sum())
    if bridged:
        # a sample LBL's class does not read (NaN in its flux: outside
        # Excalibur's range for EXPRES) is left in the file exactly as it was
        factor[~np.isfinite(flux)] = 1.0
    flux = flux * factor

    # Propagate the sky mask: samples the airglow drowned were excluded from
    # the fit, so leaving them in the corrected file would hand LBL data the
    # model never saw and could not correct. NaN, not zero: a zero is a
    # measurement of no flux and would be believed.
    masked = 0
    if max_sky and not bridged:
        # no visible spectrograph delivers the sky emission per exposure:
        # there is no extension to read, and max_sky does not apply
        e_sky = sptf.sky_extension_for(out)
        if e_sky:
            sky = np.asarray(out[e_sky].data, dtype=np.float64)
            if sky.shape == flux.shape:
                # the sky's lines only, not its smooth background: the mask
                #   the fit's cube was made with (tfits.sky_drowned)
                drown = sptf.sky_drowned(sky, flux, max_sky)
                flux[drown] = np.nan
                masked = int(drown.sum())

    if not bridged:
        out[e_flux].data = flux

    # EVERY PCA2xxx KEY GOES INTO A PLAIN {key: (value, comment)} DICT, not
    #   a fits.Header directly: a bridged, non-FITS instrument's own
    #   write_pca2d_corrected reads the same dict (it builds its own native
    #   header/metadata from it), so this provenance is identical whatever
    #   the file turns out to be.
    header_updates: Dict[str, Tuple[Any, str]] = {}
    history: List[str] = []
    if max_sky:
        header_updates['PCA2SKYR'] = (
            float(max_sky), 'sky lines/flux above this were set to NaN')
        header_updates['PCA2SKYN'] = (masked,
                                      'samples removed as sky-dominated')
    header_updates['PCA2REF'] = (True, 'two-frame PCA correction applied')
    header_updates['PCA2SRC'] = (
        os.path.basename(path)[:60],
        'input file this correction was applied to')
    header_updates['PCA2NSTR'] = (int(model['n_star']),
                                  'star-frame components (fit)')
    header_updates['PCA2NOBS'] = (int(model['n_earth']),
                                  'observer-frame comps (fit)')
    if model.get('earth_basis'):
        # the observer basis was frozen from an earlier fit, not fitted on
        #   this cube (twoframe.write_components_fits, --earth-basis)
        header_updates['PCA2FRZ'] = (
            True, 'observer basis frozen, not fitted here')
        header_updates['PCA2FID'] = (str(model['earth_basis'])[:60],
                                     'the frozen observer basis')
    else:
        header_updates['PCA2FRZ'] = (
            False, 'observer basis frozen, not fitted here')
    header_updates['PCA2BERV'] = (float(row['berv']),
                                  'km/s used to carry the star basis')
    if 'vstar' in getattr(row, 'colnames', row):
        # the companions' part of it (registration.orbits); row is a Table
        #   Row or, after a refit, a plain dict
        header_updates['PCA2VKEP'] = (float(row['vstar']),
                                      'km/s, Keplerian of the star')
    header_updates['PCA2NPIX'] = (touched, 'samples corrected')
    header_updates['PCA2MEAN'] = (mean_divided(model, earth_removed),
                                  'observer-frame parity mean divided out')
    if alive is not None:
        header_updates['PCA2WNAN'] = (
            blanked, 'samples the fit gave no weight, set to NaN')
    if clipped is not None and clip_columns and clip_columns.get('excess'):
        header_updates['PCA2ESIG'] = (
            float(clip_columns['excess']),
            'observer column dropped above this excess sigma')
        header_updates['PCA2ECHI'] = (
            float(clip_columns.get('excess_chi2') or 0),
            'and above this windowed chi2 of the column')
        header_updates['PCA2EWID'] = (
            int(clip_columns.get('excess_samples') or 0),
            'that chi2 averaged over this many samples')
        header_updates['PCA2ECOL'] = (
            int(clip_columns.get('excess_columns') or 0),
            'columns standing still in the observer frame')
    if (clipped is not None and clip_columns
            and clip_columns.get('excursion')):
        header_updates['PCA2XSIG'] = (
            float(clip_columns['excursion']),
            'excursion flagged beyond this aggregate sigma')
        header_updates['PCA2XWID'] = (
            int(clip_columns.get('samples') or 0),
            'widest excursion window, in grid samples')
        header_updates['PCA2XRHO'] = (
            float(clip_columns.get('rho1') or 0),
            "the residual's autocorrelation at lag 1")
    if clip_columns and clip_columns.get('floor'):
        header_updates['PCA2WFLR'] = (
            float(clip_columns['floor']),
            "NaN below this fraction of the fit's own weight")
    if clipped is not None:
        header_updates['PCA2RSIG'] = (
            float(clip_nsig or 0), 'residual clip, in running robust sigma')
        header_updates['PCA2RNAN'] = (
            n_clipped, 'samples beyond it in panel 5, set to NaN')
    # the columns every exposure lost together, and the two thresholds that
    # sent them: a file says by itself whether it was cleaned this way
    if clip_columns and clip_columns.get('frac'):
        header_updates['PCA2CFRC'] = (
            float(clip_columns.get('frac') or 0),
            'column goes above this clipped fraction')
        header_updates['PCA2CCHI'] = (
            float(clip_columns.get('chi2') or 0),
            'and above this reduced chi2 of the survivors')
        header_updates['PCA2CCOL'] = (
            int(clip_columns.get('columns') or 0),
            'observer columns dropped from every exposure')
    header_updates['PCA2REJ'] = (bool(row['rejected']),
                                 'exposure was MAD-rejected')
    header_updates['PCA2RFIT'] = (
        bool(refit), 'coefficients solved for this file, basis fixed')
    header_updates['PCA2WGHT'] = (
        str(weight), 'metric the amplitudes were measured in')
    header_updates['PCA2SHRK'] = (
        model.get('shrink') is not None,
        'observer comps kept only where significant')
    header_updates['PCA2SSIG'] = (
        bool(model.get('shrink_smooth')),
        'significance averaged over a resolution element')
    smoothed = model.get('smoothed_components') or []
    header_updates['PCA2SMTH'] = (
        ','.join(str(comp_it) for comp_it in smoothed),
        'observer comps smoothed before division')
    from .provenance import stamp as code_stamp
    header_updates['PCA2GIT'] = (
        code_stamp(), 'pca2d commit that wrote it, + if modified')
    for key, value, comment in coefficient_cards(model, row, star_removed,
                                                 earth_removed):
        header_updates[key] = (value, comment)
    history.append(
        'two-frame PCA: {} star-frame + {} observer-frame'
        ' components{} divided out'.format(
            star_removed, earth_removed,
            ' and the parity mean' if earth_removed else ''))
    history.append(
        'f_corrected = f * exp(-model), model in ln f - savgol(ln f)')

    # THE NEW NAME KEEPS THE ORIGINAL'S EXTENSION, whatever it is: a t.fits
    #   stays .fits, MaroonX's .hd5 stays .hd5
    ext = os.path.splitext(path)[1]
    stem = os.path.basename(path)
    stem = (stem[:-len('t.fits')] if stem.endswith('t.fits')
            else stem.rsplit('.', 1)[0])
    new = os.path.join(outdir, '{}t_{}-{}{}'.format(
        stem, star_removed, earth_removed, ext))
    if bridged:
        # LBL finds its files by their name: an instrument class may look
        # for a fixed suffix such as *_S2D_A.fits, and a file called
        # ..._S2D_At_0-7.fits would no longer be read by anyone. So the
        # suffix the instrument expects is kept and the signature goes
        # before it.
        base, _, tail = stem.rpartition('_')
        if base and tail:
            new = os.path.join(outdir, '{}_{}-{}_{}{}'.format(
                base, star_removed, earth_removed, tail, ext))
    if keep_name:
        # THE SOURCE'S NAME, AS IS: the folder science/<object>_pca2d already
        # says what these files are, and LBL finds them with the
        # instrument's pattern, like those of science/<object>_tc
        new = os.path.join(outdir, os.path.basename(path))
    os.makedirs(outdir, exist_ok=True)
    if os.path.exists(new) and not overwrite:
        raise SystemExit('{} exists; pass --overwrite'.format(new))
    if bridged:
        inst.write_pca2d_corrected(path, new, factor, header_updates,
                                   history)
    else:
        head = out[0].header
        for key, (value, comment) in header_updates.items():
            head[key] = (value, comment)
        for line in history:
            head.add_history(line)
        out.writeto(new, overwrite=True)
        out.close()
    return new, touched, flux.size


def write_fits(
        path: str, wave: np.ndarray, recon: np.ndarray,
        parity: np.ndarray, row: Any, model: Dict[str, Any],
        source: str) -> None:
    primary = fits.PrimaryHDU()
    primary.header['SOURCE'] = (os.path.basename(source), 't.fits rebuilt')
    primary.header['CONTENT'] = (model['content'], 'ln f - savgol(ln f)')
    primary.header['BERV'] = (float(row['berv']),
                              'km/s, used for the star shift')
    primary.header['BJD'] = (float(row['bjd']), '')
    primary.header['REJECTED'] = (bool(row['rejected']), 'MAD cut')
    hdus = [primary,
            fits.ImageHDU(recon, name='MODEL'),
            fits.ImageHDU(wave, name='WAVE'),
            fits.ImageHDU(parity.astype(np.int16), name='PARITY')]
    fits.HDUList(hdus).writeto(path, overwrite=True)
    log('wrote {}'.format(path))


def on_pixels(
        grid: np.ndarray, values: np.ndarray, wave: np.ndarray
        ) -> np.ndarray:
    """Values on the grid at the wavelengths `wave`, linearly between the
    two grid samples around each, NaN outside the grid or beside a NaN
    sample. Linear and not a spline: a residual is mostly noise, and a
    spline through it would put structure where there is none."""
    out = np.full(np.shape(wave), np.nan)
    finite = np.isfinite(wave) & (wave >= grid[0]) & (wave <= grid[-1])
    if not finite.any():
        return out
    pos = np.interp(wave[finite], grid, np.arange(grid.size, dtype=float))
    base_idx = np.clip(np.floor(pos).astype(int), 0, grid.size - 2)
    frac = pos - base_idx
    out[finite] = (values[base_idx] * (1.0 - frac)
                   + values[base_idx + 1] * frac)
    return out


def residual_file(
        model: Dict[str, Any], path: str, rows: np.ndarray,
        members: Dict[int, int], grid: np.ndarray, outdir: str,
        config: Optional[Dict[str, Any]] = None,
        berv: Optional[float] = None) -> str:
    """Write one exposure's residual, in the format of its source: a copy of
    the file whose flux is replaced by the fit's residual on its own pixels,
    every other extension (the wavelengths, the blaze...) untouched, under
    the source's name in `outdir`. Returns the new path.

    THE RESIDUAL IS A LOG, panel 5 of the sequence figure:
    ln f - savgol(ln f) - model, the model being the whole of it, the star
    block carried into the exposure's frame and its star-frame means, the
    observer block and its per-parity mean. Zero where the model explains
    the data, -0.01 where the flux is 1 % below it; NaN where the fit gave
    the sample no weight, and wherever the grid does not reach. `rows` are
    residual_rows', on the cube's `grid`, `members` the rows of this file by
    the parity of the orders they hold."""
    with sptf.robust_open(path) as hdulist:
        out = fits.HDUList([hdu_it.copy() for hdu_it in hdulist])
    flux, wave, bridged, place = flux_and_wave(path, config, out)
    resid = np.full(flux.shape, np.nan)
    for order in range(flux.shape[0]):
        # a cube of two rows per exposure (even and odd orders, t.fits), or
        #   of one (no parity: row_parity), which holds every order
        row = (members.get(order % 2) if len(members) > 1
               else next(iter(members.values())))
        if row is None:
            continue
        resid[order] = on_pixels(grid, np.asarray(rows[row], dtype=float),
                                 wave[order])
    if bridged:
        _readers.put_flux(out, place, resid)
    else:
        out[place].data = resid
    head = out[0].header
    head['PCA2RES'] = (True, 'flux holds the log residual of the fit')
    head['PCA2RNST'] = (int(model['n_star']), 'star components in the model')
    head['PCA2RNEA'] = (int(model['n_earth']), 'observer components in it')
    if berv is not None:
        head['PCA2BERV'] = (float(berv), 'km/s used to carry the star basis')
    head['PCA2RFIN'] = (int(np.isfinite(resid).sum()),
                        'samples with a residual (the rest NaN)')
    from .provenance import stamp as code_stamp
    head['PCA2GIT'] = (code_stamp(),
                       'pca2d commit that wrote it, + if modified')
    head.add_history('two-frame PCA residual: the flux extension holds'
                     ' ln f - savgol(ln f) - model, star and observer')
    head.add_history('not a flux: zero where the model explains the data;'
                     ' NaN where the fit gave no weight')
    os.makedirs(outdir, exist_ok=True)
    new = os.path.join(outdir, os.path.basename(path))
    out.writeto(new, overwrite=True)
    out.close()
    return new


def write_residuals(
        model: Dict[str, Any], args: argparse.Namespace,
        config: Optional[Dict[str, Any]], paths: List[str]) -> int:
    """The residual of every exposure of `paths` the fit has rows for, into
    args.residuals_dir (residual_file). Returns how many were written.

    From the cube and the fit's archive (fit.npz) beside the components:
    the residual is the fit's own, its amplitudes as fitted (an exposure
    refitted at correction time keeps the fit's residual). Built on the
    cube's grid column block by column block (outliers.residual_rows) into a
    temporary array on disk beside the residuals, of the cube's size,
    removed at the end. A fit whose rows are nights or bundles has no
    residual of any one exposure: none is written then, which the log says."""
    outdir = args.residuals_dir
    if args.by_night:
        log("  residuals not written: the fit's rows are nights (or"
            " bundles), and no exposure has a residual of its own", 'warn')
        return 0
    fit_path = os.path.join(os.path.dirname(os.path.abspath(args.fits)),
                             'fit.npz')
    if not getattr(args, 'cube', None) or not os.path.exists(fit_path):
        msg = ('  residuals not written: they need the cube (--cube) and'
               " the fit's archive beside {}")
        margs = [args.fits]
        log(msg.format(*margs), 'warn')
        return 0
    from .outliers import residual_rows
    from .twoframe import cube_grid
    grid = np.asarray(cube_grid(args.cube), dtype=float)
    fit = np.load(fit_path)
    os.makedirs(outdir, exist_ok=True)
    tmp = os.path.join(outdir, '.residual_rows.{}.npy'.format(os.getpid()))
    rows = None
    written = 0
    msg = ('  the residual of the fit, star and observer components'
           ' removed, to {}')
    margs = [outdir]
    log(msg.format(*margs))
    try:
        rows = np.lib.format.open_memmap(
            tmp, mode='w+', dtype=np.float32,
            shape=(len(fit['berv']), grid.size))
        rows, names, parity = residual_rows(args.cube, fit, rows)
        where: Dict[str, Dict[int, int]] = {}
        for row_it, (name, kind) in enumerate(zip(names, parity)):
            where.setdefault(name, {})[int(kind)] = row_it
        bervs = dict(zip([os.path.basename(str(name_it)) for name_it in
                          model['coeffs']['filename']],
                         np.asarray(model['coeffs']['berv'], dtype=float)))
        for path in paths:
            name = os.path.basename(path)
            if name not in where or not os.path.exists(path):
                continue
            residual_file(model, path, rows, where[name], grid, outdir,
                          config, bervs.get(name))
            written += 1
    finally:
        del rows
        if os.path.exists(tmp):
            os.remove(tmp)
    msg = 'wrote {} residual file{} to {}'
    margs = [written, '' if written == 1 else 's', outdir]
    log(msg.format(*margs))
    return written


def plot(
        path: str, wave: np.ndarray, recon: np.ndarray, row: Any,
        source: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    finite = np.isfinite(recon)
    if not finite.any():
        log('nothing to plot: the model covers none of this file')
        return
    plt.rcParams.update(
        {'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.25})
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    axes[0].plot(wave[finite], recon[finite], '.', ms=0.6, alpha=0.4,
                 color='tab:blue')
    axes[0].set_xlabel('wavelength (nm)')
    axes[0].set_ylabel('model, ln f - savgol(ln f)')
    axes[0].set_title('{}   BERV {:.3f} km/s'.format(
        os.path.basename(source), row['berv']))
    # one order of each parity, side by side, to show the wrapping is right
    orders = [order for order in range(recon.shape[0])
              if np.isfinite(recon[order]).sum() > 100]
    for order in orders[len(orders) // 2: len(orders) // 2 + 2]:
        axes[1].plot(wave[order], recon[order], lw=0.7,
                     label='order {} ({})'.format(
                         order, 'even' if order % 2 == 0 else 'odd'))
    axes[1].set_xlabel('wavelength (nm)')
    axes[1].set_ylabel('model')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    log('wrote {}'.format(path))


def night_index(coeffs: Table, longitude: float) -> Dict[int, int]:
    """Map a night number to its COEFFS row.

    The night is nights.night_number at east longitude `longitude` [deg],
    the boundary the cube builder groups by (local noon at the observatory),
    so an exposure taken after midnight belongs to the night it started in.
    """
    nights = {}
    for row_it, bjd in enumerate(np.asarray(coeffs['bjd'], dtype=float)):
        nights[int(night_number(bjd, longitude))] = row_it
    return nights


class NightNames(dict):
    """{night: name of its cube row}, and the east longitude [deg] its nights
    were cut at (`longitude`), which travels with it: a time looked up in it
    (cut_key) has to be cut into a night at the same place as its keys."""

    def __init__(self, longitude: float, *args: Any,
                **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.longitude = longitude

    def night_of(self, bjd: float) -> int:
        return int(night_number(bjd, self.longitude))


def night_row_names(cube: str, longitude: float) -> NightNames:
    """The name the cube gives each night: {night: name of its row}.

    On a cube stacked per night, a night's row carries the name of its FIRST
    exposure (meta.fits, filename column), and everything computed per row
    (the residual's cuts, the loop's floor) is stored under that name. The
    night is nights.night_number at east longitude `longitude` [deg], the
    convention of night_index and of the cube builder (local noon at the
    observatory). The two parities of a night share the same name.
    """
    from astropy.table import Table
    meta = Table.read(os.path.join(cube, 'meta.fits'))
    names = NightNames(longitude)
    bjds = np.asarray(meta['bjd'], dtype=float)
    for name, bjd in zip(meta['filename'], bjds):
        names.setdefault(names.night_of(bjd), os.path.basename(str(name)))
    return names


def member_row_names(cube: Optional[str]) -> Optional[Dict[str, str]]:
    """{exposure: the name of its cube row}, from the cube's members.csv, or
    None for a cube without one.

    The exact membership, as the coadder recorded it: what an exposure is
    matched by once a night is cut into bundles (nights.split_nights), where
    its night alone no longer says which row it went into. On a cube of whole
    nights it says what night_row_names says.
    """
    from .cube import MEMBERS_FILE
    path = os.path.join(cube, MEMBERS_FILE) if cube else None
    if not path or not os.path.exists(path):
        return None
    members = Table.read(path, format='ascii.csv')
    return {str(filename): str(rowname) for filename, rowname in
            zip(members['filename'], members['row'])}


def cut_key(
        path: str, row: Any, names_by_night: Optional[NightNames],
        members: Optional[Dict[str, str]] = None) -> str:
    """Under which name to look up an exposure's cuts.

    Without a stacked cube (names_by_night None), the file's own name: each
    exposure has its row. With one, the name of the row of ITS night, found
    from the BJD of the coefficient row that rows_by_night gave it. The
    file's own name would match only the first exposure of each night, the
    one whose name the row carries, and the others would receive none of
    the cuts.
    """
    own = os.path.basename(path)
    if members:
        return members.get(own, own)
    if not names_by_night:
        return own
    night = names_by_night.night_of(float(row['bjd']))
    return names_by_night.get(night, own)


def rows_by_night(
        model: Dict[str, Any], args: argparse.Namespace,
        config: Optional[Dict[str, Any]] = None
        ) -> Tuple[List[Tuple[str, Any]], int]:
    """One (path, row) pair per spectrum in --source-dir, matched on its night.

    The spectra are those of the configuration's input.pattern, read by
    readers.read_any: a t.fits or a file of any instrument LBL reads.

    The row's coefficients are the night's; the BERV is the exposure's own,
    read from its header, because the star basis has to be placed where that
    exposure actually saw the star and exposures within a night differ by a
    fraction of a km/s. With orbits in the configuration it is the star's
    frame of that exposure, the BERV composed with the companions' velocity
    (readers.star_frame), as everywhere else.
    """
    import glob
    coeffs = model['coeffs']
    # BY MEMBERSHIP when the cube says which row each exposure went into:
    # with bundles a night has several rows, and its night is not enough
    members = member_row_names(getattr(args, 'cube', None))
    # otherwise by night, cut at local noon at the observatory: the
    #   configuration's instrument's, or the cube's record
    longitude = None if members else run_longitude(
        config, getattr(args, 'cube', None), need='--by-night')
    index = night_index(coeffs, longitude) if not members else {}
    by_row = {}
    if members:
        for row_it, name in enumerate(coeffs['filename']):
            by_row[os.path.basename(str(name))] = row_it
    out, missing = [], 0
    config = config or TFITS_CONFIG
    pattern = (config.get('input') or {}).get('pattern') or '*t.fits'
    paths = sorted(glob.glob(os.path.join(args.source_dir, pattern)))
    # every spectrum read (its BJD, its BERV): half a minute for two
    #   hundred, said and shown as it goes rather than in silence
    msg = "  matching the {} spectra of {} to the fit's rows"
    margs = [len(paths),
             os.path.basename(os.path.normpath(args.source_dir))]
    log(msg.format(*margs))
    for path in _bar(paths, desc="matching to the fit's rows", unit='file'):
        try:
            payload = _readers.read_any(path, config)
        except Exception as exc:                              # noqa: BLE001
            # said once: on one bad file it is that file, on all of them it
            #   is why the run ends up writing nothing
            if not missing:
                msg = '  could not read {}, skipped ({}: {})'
                margs = [os.path.basename(path), type(exc).__name__, exc]
                log(msg.format(*margs), 'warn')
            missing += 1
            continue
        meta = payload['meta']
        if members:
            name = members.get(os.path.basename(path))
            if name is None or name not in by_row:
                missing += 1
                continue
            row = Table(coeffs)[by_row[name]]
            row['berv'] = float(meta['berv'])  # this exposure, not the row
            if 'vstar' in row.colnames:
                # 0 for a star with no orbits: a joint member beside one that
                #   has some
                row['vstar'] = float(meta.get('vstar', 0.0))
            out.append((path, row))
            continue
        night = int(night_number(float(meta['bjd']), longitude))
        if night not in index:
            missing += 1
            continue
        row = Table(coeffs)[index[night]]
        row['berv'] = float(meta['berv'])      # this exposure, not the night
        if 'vstar' in row.colnames:
            row['vstar'] = float(meta.get('vstar', 0.0))
        out.append((path, row))
    return out, missing


#: The weight a sample keeps in the amplitude fit when it carries no velocity
#: information at all, as a fraction of the median velocity weight. Not zero: a
#: component living only where the star is flat would have no amplitude at all,
#: and an unconstrained amplitude is divided out of the flux like any other.
VELOCITY_FLOOR = 0.05


def velocity_weights(
        weights: np.ndarray, derivative: np.ndarray,
        floor: float = VELOCITY_FLOOR) -> np.ndarray:
    """`weights` weighted by (dT/dv)^2: where the measurement of velocity
    lives.

    What a contaminant does to a radial velocity is set by its overlap with the
    DERIVATIVE of the star, since that is what LBL projects a residual on: a
    contaminant that is flat where the star has structure moves no line. So the
    amplitudes of the observer components are measured in that metric rather
    than on the flux, where a broad residual with no velocity content weighs as
    much as a line wing.

    The weights are normalised by the WEIGHTED MEAN of (dT/dv)^2, so their
    total is the total they had and the covariance stays the size it was, and
    floored, so that a column the star says nothing about still constrains a
    component a little. The mean and not the median: most of a spectrum is
    between lines, so the median derivative is nearly zero and dividing by it
    turns the handful of samples that carry the information into infinities.
    Samples with no weight keep none: this changes what the fit BELIEVES, never
    which samples exist.
    """
    weights = np.asarray(weights, dtype=float)
    deriv_sq = np.asarray(derivative, dtype=float) ** 2
    live = weights > 0
    if not live.any():
        return weights
    total = float(weights[live].sum())
    scale = (float((weights[live] * deriv_sq[live]).sum()) / total
             if total > 0 else 0.0)
    if not np.isfinite(scale) or scale <= 0:
        return weights             # a star with no structure: nothing to say
    out = weights * (deriv_sq / scale + float(floor))
    out[~live] = 0.0
    return out


def star_derivative(carried: np.ndarray, fwhm: float) -> np.ndarray:
    """d/d(sample) of the star as this exposure sees it, row by row.

    The Savitzky-Golay derivative of the template-making filter, never
    np.gradient: on noisy data the difference is not cosmetic.
    """
    from .resolution import smooth

    out = np.zeros_like(np.asarray(carried, dtype=float))
    for row in range(out.shape[0]):
        if np.any(carried[row]):
            out[row] = smooth(np.asarray(carried[row], dtype=float),
                              float(fwhm), deriv=1)
    return out


def refit_row(
        model: Dict[str, Any], path: str, config: Dict[str, Any],
        shifter: Any, base_row: Any, weight: str = 'flux',
        floor: float = VELOCITY_FLOOR, fwhm: Optional[float] = None
        ) -> Tuple[Optional[Dict[str, Any]], Optional[np.ndarray]]:
    """This exposure's own coefficients, against the campaign's fixed basis.

    The alternative is to hand every exposure of a night the night's
    coefficients and change only its BERV. That is defensible for the star,
    which does not vary over three hours, and wrong for everything the
    observer block describes: OH and O2 airglow rise and fall through a night
    by factors, and the water column moves with the airmass. A visit of
    several exposures would be corrected with one sky amplitude.

    The basis P and Q is NOT refitted, only the amplitudes a and b. Refitting
    the basis per exposure would be a different method, and a single spectrum
    does not constrain five components of anything.

    Returns a copy of `base_row` with fresh a1..ak, b1..bj and this exposure's
    BERV, or None if the file cannot be resampled onto the grid.
    """
    grid = model['grid']
    payload = _readers.read_any(path, config)
    values, sigma, trans, good, n_written, segments = sptf.resample_exposure(
        payload, grid, config)
    if not n_written or not good.any():
        return None, None

    # THE SAME HIGH-PASS AS THE CUBE, and not another one. With
    # highpass.against_template, resample_exposure returns raw ln(flux) and
    # leaves the filter to the second pass; so it has to be redone here, with
    # THE SAME template, otherwise components fitted on a high-passed
    # residual are subtracted from a spectrum that is not: the values would
    # be raw log fluxes, far from zero, and the noise of the corrected
    # spectra would double, while the river plots, made from the cube, stay
    # clean and show nothing of it.
    if (config.get('highpass') or {}).get('against_template'):
        from . import cube as _cube
        from . import preprocess as _prep

        template = _cube.load_template(config, model.get('cube_path'))
        if template is None:
            raise SystemExit(
                'highpass.against_template is on but the cube kept no'
                ' template: rebuild the cube (--rebuild-cube) so that'
                ' `correct` filters the spectra the same way the fit did')
        reg = config['registration']
        berv = float(payload['meta']['berv'])
        here = np.empty_like(template)
        for parity in range(template.shape[0]):
            finite = np.isfinite(template[parity])
            shifted, shifted_good = _prep.register(
                grid, np.where(finite, template[parity], 0.0), finite, 0.0,
                berv, grid, spline_order=reg['spline_order'],
                mask_threshold=reg['mask_threshold'])
            here[parity] = np.where(shifted_good, shifted, np.nan)
        hip = config['highpass']
        out = np.zeros_like(values)
        keep = np.zeros(good.shape, dtype=bool)
        for parity, start, stop in segments:
            seg, seg_good = _prep.highpass_against_template(
                values[parity, start:stop], good[parity, start:stop],
                here[parity, start:stop], hip['window'], hip['polyorder'],
                already_log=True)
            out[parity, start:stop] = seg
            keep[parity, start:stop] = seg_good
        values, good = np.where(keep, out, 0.0), keep

    # The SAME weights the fit used, not merely 1/sigma^2. twoframe.load_cube
    # also zeroes every sample below weights.min_pixel_snr in SNR (below
    # ln_clip_low when that is null), ramps by the telluric transmission from
    # weights.telluric_ramp_zero and blanks the grid edges, and the ramp in
    # particular matters here: it is near zero exactly where the atmosphere is
    # opaque, which is where the observer block does most of its work. Leaving
    # it out would shift the refitted amplitude by tens of per cent against the
    # fit's own, a method difference masquerading as a measurement.
    cube_weights = refit_weights(values, good, sigma, trans,
                                 config.get('weights'))
    # and, as the fit does, nothing whose Lanczos taps reach a hole in the star
    # basis: the model there is built partly from samples the fit never
    # constrained (twoframe.gap_guard, against the support the basis has)
    berv = float(payload['meta']['berv'])
    delta = np.full(2, -float(pixel_shift(berv, model['dv'])))
    _bcd.gap_guard(cube_weights, delta, 8, verbose=False,
                  live=star_support(model))
    data = np.where(cube_weights > 0, values, 0.0)

    # take out exactly what the fit took out before it solved for coefficients:
    # the mean it stored per order parity, and the template carried into this
    # exposure's frame
    names = list(model['means'].keys())
    for parity in (0, 1):
        group = group_of(model, parity, len(names))
        data[parity] -= model['means'][names[group]]
    berv = float(payload['meta']['berv'])
    delta = np.full(2, -float(pixel_shift(berv, model['dv'])))
    carried = np.zeros_like(data)
    for parity in (0, 1):
        template = template_for(model, parity)
        if template is not None and np.any(template):
            carried[parity] = _bcd.carry_template(template, shifter,
                                                  delta[parity:parity + 1])[0]
    data -= carried
    data[cube_weights <= 0] = 0.0

    # The metric the amplitudes are measured in. `flux` is every sample as the
    # fit saw it; `velocity` weighs each sample by the star's own derivative
    # there, which is what decides whether a contaminant moves a line at all.
    # The correction itself is unchanged: this is how b is MEASURED, not what
    # is divided out, and the mask below is still the flux weights'.
    solve_w = cube_weights
    if str(weight) == 'velocity' and fwhm:
        solve_w = velocity_weights(cube_weights,
                                   star_derivative(carried, fwhm), floor)

    tie = np.zeros(2, dtype=int)          # the two parities are one exposure
    # No velocity column here on purpose: this path re-solves ONE exposure
    # against a basis the fit already fixed, and the shift it would find has
    # nowhere to go. What the fit found is in the COEFFS row, and that is what
    # the header reports.
    star_amplitudes, earth_amplitudes, _, _ = _bcd.joint_coeffs(
        data, solve_w, model['P'], model['Q'], shifter, delta, exposure=tie)
    if base_row is None:
        return None, None
    # this exposure's own no-weight mask, by the rule fit_weights_mask applies
    # to the cube's rows: on a cube of nights those rows are not this file
    from .plotting import live_mask
    alive = np.vstack([live_mask(cube_weights[parity:parity + 1])[0]
                        for parity in (0, 1)])
    # a plain dict, not a Table Row: a Row is a view into its table, so writing
    # coefficients into it would edit the fit's own coefficient table and the
    # next exposure would inherit them
    try:
        row = {name: base_row[name] for name in base_row.colnames}
    except AttributeError:
        row = dict(base_row)
    for comp_it in range(model['n_star']):
        row['a{}'.format(comp_it + 1)] = float(star_amplitudes[0, comp_it])
    for comp_it in range(model['n_earth']):
        row['b{}'.format(comp_it + 1)] = float(earth_amplitudes[0, comp_it])
    row['berv'] = berv
    if 'vstar' in payload['meta'] or 'vstar' in row:
        # 0 for a star with no orbits, whatever a joint table holds there
        row['vstar'] = float(payload['meta'].get('vstar', 0.0))
    return row, alive


def shrink_model(
        model: Dict[str, Any], fits_path: str, cube: Optional[str],
        shrink: bool = True, shrink_smooth: bool = False,
        smooth_which: Sequence[int] = (),
        resolution: Optional[float] = None
        ) -> Tuple[float, Optional[float], np.ndarray]:
    """Give the model the observer basis the correct stage divides out.

    Each observer component kept at a column only where it is significant
    there, all exposures together (pca2d.shrink): not where one exposure's
    share of it is below its noise, since a pattern at half a sigma in every
    exposure is well detected in the basis. The components asked for
    smoothed over a resolution element first, their significance taken
    after. Held apart from Q, which a
    refit still solves against, and applied where the correction is built
    (correction_on_grid). The same function the sequence figure's panels 3 and
    6 call. Returns (the chi2 scale, the FWHM or None, the factors).
    """
    from .resolution import fwhm_samples
    from .shrink import correction_basis
    fit_path = os.path.join(os.path.dirname(os.path.abspath(fits_path)),
                             'fit.npz')
    if not cube or not os.path.exists(fit_path):
        emsg = ('--shrink and --smooth-components need --cube and the'
               " fit's archive beside {}: {}")
        eargs = [fits_path, fit_path]
        raise SystemExit(emsg.format(*eargs))
    b_rows = np.asarray(np.load(fit_path)['b'], dtype=float)
    _, _, weights_cube, _ = _bcd.load_cube(
        cube, dtype=np.float32, **_bcd.fit_weight_settings(fit_path))
    if b_rows.shape[0] != weights_cube.shape[0]:
        emsg = 'the fit has {} rows and the cube {}'
        eargs = [b_rows.shape[0], weights_cube.shape[0]]
        raise SystemExit(emsg.format(*eargs))
    chi2 = np.asarray(model['coeffs']['chi2_red'], dtype=float)
    good = np.isfinite(chi2) & (chi2 > 0)
    scale = float(np.median(chi2[good])) if good.any() else 1.0
    fwhm = fwhm_samples(resolution, model['dv']) if resolution else None
    observer_basis = np.asarray(model['Q'], dtype=float)
    observer_basis_correct, factors = correction_basis(
        observer_basis, b_rows, weights_cube, scale, shrink, shrink_smooth,
        smooth_which, fwhm)
    del weights_cube
    model['Q_correct'] = observer_basis_correct
    model['shrink'] = factors if shrink else None
    model['shrink_smooth'] = shrink_smooth
    model['smoothed_components'] = [comp_it + 1 for comp_it in smooth_which]
    return scale, fwhm, factors


def _cube_objects(cube: str) -> Set[str]:
    """The objects of a cube (several in a joint fit's)."""
    _, _, _, meta = _bcd.load_cube(cube, dtype=np.float32,
                                    columns=np.arange(0, 1))
    if 'object' not in getattr(meta, 'colnames', []):
        return set()
    return {str(entry) for entry in meta['object']}


def correct_many(model: Dict[str, Any], args: argparse.Namespace) -> int:
    """--correct over one file or over every exposure in the fit."""
    if (args.all or args.by_night) and not args.source_dir:
        raise SystemExit(
            '--source-dir is required with --all or --by-night:'
            ' where the delivered t.fits are')
    # the configuration first: rows_by_night places each exposure in the
    #   star's frame it describes (its orbits)
    config = None
    if args.config:
        from .config import load_config
        config = load_config(args.config)
    if args.by_night:
        pairs, missing = rows_by_night(model, args, config)
        msg = '  {} exposures matched to a fitted row, {} skipped'
        margs = [len(pairs), missing]
        log(msg.format(*margs))
    elif args.all:
        names = [os.path.basename(str(entry))
                 for entry in model['coeffs']['filename']]
        # A JOINT FIT holds every star's exposures, and each star is corrected
        #   from its own folder: there the others' files are not missing, they
        #   are another star's. Each folder corrects what it holds
        if getattr(args, 'cube', None) and len(_cube_objects(args.cube)) > 1:
            here = [name for name in names
                    if os.path.exists(os.path.join(args.source_dir, name))]
            msg = ("  {} of the joint fit's {} exposures are this star's"
                   " ({})")
            margs = [len(here), len(names),
                     os.path.basename(os.path.normpath(args.source_dir))]
            log(msg.format(*margs), 'info')
            names = here
        pairs = [(os.path.join(args.source_dir, name), None)
                 for name in names]
    else:
        pairs = [(args.file, None)]
    covered: List[float] = []
    shifter = None
    # THE CONFIGURATION IS ALSO USED TO WRITE, NOT ONLY TO REFIT. It says by
    # which reader the spectrum was read, hence which extension carries the
    # flux to replace and in which frame its wavelengths are. Loaded only
    # under --refit, a correction without a refit (correct.weight: flux)
    # would fall back on APERO's extension table and stop on any instrument
    # that table does not know.
    if getattr(args, 'weight', 'flux') == 'velocity':
        # measuring b in another metric means measuring it again
        args.refit = True
    if args.refit:
        if not args.config:
            raise SystemExit(
                '--refit needs --config, the YAML the cube was built'
                ' from: the exposure has to be resampled and high-passed'
                ' exactly as the fit saw it')
        grid_size = model['grid'].size
        top = int(np.ceil(np.abs(np.asarray(model['coeffs']['berv'],
                                            dtype=float)).max()
                          / model['dv'])) + 2
        shifter = _bcd.LanczosShifter(grid_size, half_width=8, max_shift=top)
        log('  refitting coefficients per exposure against the fixed basis')
    elif args.by_night:
        log("  WARNING: every exposure of a night gets that night's"
              " coefficients. The sky is not constant over a night; --refit"
              ' solves for each exposure\'s own amplitudes')

    # which of the fit's star spectra are this object's, when several were
    # fitted together against one observer basis (pca2d.joint)
    model['star_group'] = int(getattr(args, 'star_group', 0) or 0)
    # the cube the refit takes its high-pass template from: the one this
    # stage was handed, whatever key the configuration gives today
    model['cube_path'] = getattr(args, 'cube', None)
    alive_by_file = None
    mask_mode = str(getattr(args, 'mask', None) or 'exposure')
    if mask_mode == 'none':
        log("  --mask none: a sample the fit gave no weight keeps its"
            ' delivered flux rather than being blanked, so nothing is lost'
            ' and nothing there is corrected either', 'warn')
    elif getattr(args, 'cube', None):
        share = float(getattr(args, 'mask_share', 1.0) or 1.0)
        if mask_mode == 'common' and share < 1.0:
            what = ('every sample fewer than {:.0f}% of the exposures'
                    ' weighted, one line set for them all'.format(
                        100 * share))
        elif mask_mode == 'common':
            what = ('every sample any exposure did not weight, one line'
                    ' set for them all')
        else:
            what = 'every sample the fit gave no weight, as panel 3 hides it'
        msg = "  reading the fit's weights from {}: {} will be NaN"
        margs = [args.cube, what]
        log(msg.format(*margs))
        # weighed as the fit weighed them, from its archive beside the basis
        alive_by_file = fit_weights_mask(
            args.cube, mask_mode, getattr(args, 'mask_share', 1.0) or 1.0,
            _bcd.fit_weight_settings(os.path.join(os.path.dirname(
                os.path.abspath(args.fits)), 'fit.npz')))
    else:
        log('  no --cube: samples the fit gave no weight to keep their flux,'
            ' which panel 3 of the sequence figure does not show', 'warn')
    # what the LOOP down-weighted below the floor: a mask per exposure, read
    # from the fit itself and not recomputed here
    floor = getattr(args, 'weight_floor', None)
    floored_by_file = None
    if floor:
        fit_path = os.path.join(os.path.dirname(os.path.abspath(args.fits)),
                                'fit.npz')
        if not getattr(args, 'cube', None) or not os.path.exists(fit_path):
            emsg = '--weight-floor needs --cube and the fit beside {}'
            eargs = [args.fits]
            raise SystemExit(emsg.format(*eargs))
        floored_by_file = clipped_weights_mask(args.cube, fit_path, floor)
        if floored_by_file is None:
            log("  the fit does not carry the loop's factor (no clip_factor"
                ' in its archive): --weight-floor cannot mask anything',
                'warn')
        else:
            total = sum(int(mask.sum())
                        for mask in floored_by_file.values())
            msg = ('  the loop down-weighted {} samples below {:.2f} of'
                   ' their nominal weight, i.e. {:.0f} per exposure: they'
                   ' become NaN')
            margs = [total, float(floor),
                     total / max(len(floored_by_file), 1)]
            log(msg.format(*margs), 'value')
    clipped_by_file = None
    clip_report = None
    excursion = getattr(args, 'excursion_nsig', None)
    samples = getattr(args, 'excursion_samples', None)
    excess = getattr(args, 'excess_nsig', None)
    wide = getattr(args, 'excess_samples', None)
    bias = getattr(args, 'bias_nsig', None)
    bias_wide = getattr(args, 'bias_samples', None)
    star_frac = getattr(args, 'star_column_frac', None)
    star_chi2 = getattr(args, 'star_column_chi2', None)
    star_bias = getattr(args, 'star_bias_nsig', None)
    if (getattr(args, 'nsig_cut', None) or (excursion and samples)
            or (excess and wide) or (bias and bias_wide)
            or (star_bias and bias_wide)):
        if not getattr(args, 'cube', None):
            raise SystemExit(
                '--nsig-cut and --excursion-nsig need --cube: the'
                ' residual they read is the cube less the model')
        from .outliers import residual_outliers
        fit_path = os.path.join(os.path.dirname(os.path.abspath(args.fits)),
                                 'fit.npz')
        if not os.path.exists(fit_path):
            emsg = "--nsig-cut needs the fit's archive beside {}: {}"
            eargs = [args.fits, fit_path]
            raise SystemExit(emsg.format(*eargs))
        if excursion and samples:
            msg = ('  flagging every excursion of the residual, panel 5,'
                   ' from 1 to {} samples wide, beyond {:.1f} sigma of'
                   ' aggregate significance')
            margs = [int(samples), float(excursion)]
            log(msg.format(*margs))
        if getattr(args, 'nsig_cut', None):
            msg = ('  clipping the residual, panel 5, beyond {:.1f}'
                   ' running robust sigmas over {} samples')
            margs = [args.nsig_cut, args.clip_window]
            log(msg.format(*margs))
        frac = getattr(args, 'column_frac', None)
        chi2 = getattr(args, 'column_chi2', None)
        if frac and chi2:
            from .outliers import expected_chi2
            # what noise itself leaves behind: a per-sample clip takes the
            # tails with it and the survivors carry less than one, while
            # flagging whole excursions barely touches the noise at all
            null = (expected_chi2(args.nsig_cut)
                    if getattr(args, 'nsig_cut', None) else 1.0)
            msg = ('  and dropping from every exposure each observer'
                   " column where more than {:.0f}% of them is flagged"
                   " and the survivors' reduced chi2 is still above"
                   ' {:.2f} (noise gives {:.3f})')
            margs = [100 * float(frac), float(chi2), null]
            log(msg.format(*margs))
        if excess and wide:
            msg = ("  and looking for what stands still in the"
                   " observer's frame: the columns whose scatter over the"
                   ' exposures, averaged over {} samples, is {:.0f}'
                   ' sigmas above the noise{}')
            margs = [
                int(wide), float(excess),
                ' and above a chi2 of {:.2f}'.format(
                    float(args.excess_chi2))
                if getattr(args, 'excess_chi2', None) else '']
            log(msg.format(*margs))
        outlier_kwargs = dict(
            column_frac=frac, column_chi2=chi2,
            column_min_rows=int(getattr(args, 'column_min_rows', 10) or 10),
            excursion_nsig=excursion, excursion_samples=samples,
            excess_nsig=excess,
            excess_chi2=getattr(args, 'excess_chi2', None),
            excess_samples=wide, bias_nsig=bias, bias_samples=bias_wide,
            star_frac=star_frac, star_chi2=star_chi2,
            star_bias_nsig=star_bias, narrate=True)
        clipped_by_file, clip_report = residual_outliers(
            args.cube, np.load(fit_path), args.nsig_cut, args.clip_window,
            **outlier_kwargs)
        if clip_report['rho']:
            rho = clip_report['rho']
            msg = ("  the residual's own autocorrelation: rho_1 ="
                   ' {:.3f}, rho_2 = {:.3f}, rho_4 = {:.3f}, a'
                   ' correlation length of {:.1f} samples')
            margs = [
                rho[0], rho[1] if len(rho) > 1 else float('nan'),
                rho[3] if len(rho) > 3 else float('nan'),
                1 + 2 * sum(rho)]
            log(msg.format(*margs), 'value')
            if clip_report['variance']:
                wide = clip_report['variance'][-1]
                msg = ('    so a window of {} samples has variance'
                       ' {:.1f}, i.e. {:.1f} independent samples, and a'
                       ' flat excursion needs {:.2f} sigma of depth to'
                       ' reach {:.1f}')
                margs = [
                    int(samples), wide, int(samples) ** 2 / wide,
                    float(excursion) * wide ** 0.5 / int(samples),
                    float(excursion)]
                log(msg.format(*margs), 'value')
        flagged = sum(int(mask.sum())
                      for mask in clipped_by_file.values())
        msg = '  {} grid samples flagged, over {} exposures'
        margs = [
            flagged - clip_report['added']
            - (clip_report['excess'] or {}).get('added', 0),
            len(clipped_by_file)]
        log(msg.format(*margs), 'value')
        drift = clip_report.get('bias')
        if drift:
            msg = ('  {} of the {} measured columns carry a significant'
                   ' MEAN residual over the exposures, {:.2f}% of the'
                   ' domain; that is {} more samples over the {}'
                   ' exposures')
            margs = [
                drift['n_columns'], drift['measured'],
                100.0 * drift['n_columns'] / max(drift['measured'], 1),
                drift['added'], len(clipped_by_file)]
            log(msg.format(*margs), 'value')
        got = clip_report['excess']
        if got:
            msg = ("  {} of the {} measured columns stand still in the"
                   " observer's frame, {:.2f}% of them, over a"
                   ' correlation length of {:.1f} samples; that is {}'
                   ' more samples over the {} exposures')
            margs = [
                got['n_columns'], got['measured'],
                100.0 * got['n_columns'] / max(got['measured'], 1),
                got['length'], got['added'], len(clipped_by_file)]
            log(msg.format(*margs), 'value')
        star = clip_report.get('star')
        if star:
            if 'by_frac' in star:
                msg = ("  STAR'S FRAME: {} of the {} measured star"
                       ' columns have more than {:.0f}% of the exposures'
                       ' beyond {:.1f} sigma and survivors still above a'
                       " chi2 of {:.2f}; the spectrum's own flagging"
                       ' rate is {:.2f}%, against which their binomial'
                       ' p-values are {:.1e} at most and {:.1e} in the'
                       ' median')
                margs = [
                    star['n_frac'], star['measured'],
                    100 * star['thresholds'][0], args.nsig_cut,
                    star['thresholds'][1], 100 * star['rate'],
                    star['worst_p'], star['median_p']]
                log(msg.format(*margs), 'value')
            if 'by_bias' in star:
                msg = ("  STAR'S FRAME: {} of the {} measured star"
                       ' columns carry a mean residual over the'
                       ' exposures beyond {:.0f} sigmas, summed over {}'
                       ' samples')
                margs = [
                    star['n_bias'], star['measured'],
                    star['bias_threshold'], star['bias_samples']]
                log(msg.format(*margs), 'value')
            msg = ('  masked in every exposure where they fall: {} star'
                   ' columns, {:.2f}% of the measured ones; {} more'
                   ' samples over the {} exposures')
            margs = [
                star['n_columns'],
                100.0 * star['n_columns']
                / max(star['measured'], 1), star['added'],
                len(clipped_by_file)]
            log(msg.format(*margs), 'value')
        if frac and chi2:
            seen = clip_report['seen']
            measured = int((seen > 0).sum())
            msg = ('  {} of the {} measured columns go whole, {:.2f}% of'
                   ' them; that is {} more samples over the {}'
                   ' exposures')
            margs = [
                clip_report['n_columns'], measured,
                100.0 * clip_report['n_columns'] / max(measured, 1),
                clip_report['added'], len(clipped_by_file)]
            log(msg.format(*margs), 'value')
    # what the header will say about the column test and the weight floor,
    # once per run
    column_cards = None
    if floor:
        column_cards = dict(column_cards or {}, floor=float(floor))
    if clip_report:
        column_cards = dict(column_cards or {}, excursion=excursion,
                            samples=samples,
                            rho1=(clip_report['rho'] or [0])[0])
        if clip_report.get('excess'):
            column_cards.update(
                excess=clip_report['excess']['thresholds'][0],
                excess_chi2=clip_report['excess']['thresholds'][1],
                excess_columns=clip_report['excess']['n_columns'],
                excess_samples=clip_report['excess']['samples'])
        if clip_report.get('thresholds'):
            column_cards.update(frac=clip_report['thresholds'][0],
                                chi2=clip_report['thresholds'][1],
                                columns=clip_report['n_columns'])
    smooth_spec = str(getattr(args, 'smooth_components', None) or '')
    smooth_which = [int(token) - 1 for token in smooth_spec.split(',')
                    if token.strip()]
    shrink = bool(getattr(args, 'shrink', False))
    shrink_smooth = bool(getattr(args, 'shrink_smooth', False))
    if ((shrink_smooth or smooth_which)
            and not getattr(args, 'resolution', None)):
        raise SystemExit(
            '--shrink-smooth and --smooth-components are measured in'
            ' resolution elements: pass --resolution')
    if shrink_smooth and not shrink:
        raise SystemExit(
            '--shrink-smooth smooths the significance --shrink uses:'
            ' pass --shrink')
    if any(comp_it < 0 or comp_it >= model['n_earth']
           for comp_it in smooth_which):
        emsg = '--smooth-components: the fit has {} observer components'
        eargs = [model['n_earth']]
        raise SystemExit(emsg.format(*eargs))
    if shrink or smooth_which:
        # the observer basis as the files will have it divided out
        # (shrink_model), by the function the sequence figure's panels 3 and 6
        # call
        scale, fwhm, factors = shrink_model(
            model, args.fits, getattr(args, 'cube', None), shrink,
            shrink_smooth, smooth_which, getattr(args, 'resolution', None))
        observer_basis = np.asarray(model['Q'], dtype=float)
        live = np.any(observer_basis != 0, axis=0)
        msg = ('  observer components shrunk by their significance at'
               " each column, the weights scaled by the fit's median"
               ' reduced chi2, {:.2f}{}{}')
        margs = [
            scale, '; significance averaged over {} samples'.format(fwhm)
            if shrink_smooth else '',
            '; components {} smoothed over {} samples first'.format(
                ','.join(str(comp_it + 1) for comp_it in smooth_which),
                fwhm)
            if smooth_which else '']
        log(msg.format(*margs))
        for comp_it, factor in enumerate(factors):
            kept = factor[live]
            msg = ('    component {}{}: kept in full (factor > 0.9) at'
                   ' {:.1f}% of the columns, dropped (0) at {:.1f}%,'
                   ' mean factor {:.2f}')
            margs = [
                comp_it + 1,
                ' (smoothed)' if comp_it in smooth_which else '',
                100 * np.mean(kept > 0.9), 100 * np.mean(kept == 0),
                float(kept.mean())]
            log(msg.format(*margs), 'value')
    # THE TELLURIC SUPPORT (diagnostic). Applied to the basis that is
    # DIVIDED out, not to the one the refit solves against: like the
    # shrinkage, it changes what comes out of the files, not the measurement
    # of the amplitudes.
    q_support = getattr(args, 'q_support', None)
    if q_support:
        if not getattr(args, 'cube', None):
            raise SystemExit("--q-support needs --cube: the transmission it"
                             " reads is the cube's trans.npy")
        from .diagnostics import support_columns
        trans = np.load(os.path.join(args.cube, 'trans.npy'), mmap_mode='r')
        base = model.get('Q_correct')
        base = np.asarray(model['Q'] if base is None else base, dtype=float)
        if trans.shape[1] != base.shape[1]:
            emsg = ("the cube's transmission has {} columns and the"
                   " basis {}")
            eargs = [trans.shape[1], base.shape[1]]
            raise SystemExit(emsg.format(*eargs))
        keep = support_columns(trans, float(q_support))
        model['Q_correct'] = base * keep[None, :]
        live = np.any(base != 0, axis=0)
        msg = ('  --q-support {:.4f}: the observer basis is divided out'
               ' only where the transmission falls below it on some'
               ' exposure, {:.1f}% of the columns the basis covers')
        margs = [
            float(q_support),
            100.0 * keep[live].mean() if live.any() else 0.0]
        log(msg.format(*margs), 'value')
        del trans
    # the derivative's width, one resolution element of this instrument on this
    # grid, exactly as every other Savitzky-Golay here is measured
    velocity_fwhm = None
    if getattr(args, 'weight', 'flux') == 'velocity':
        from .resolution import fwhm_samples
        if not args.resolution:
            raise SystemExit(
                '--weight velocity needs --resolution: the derivative is'
                ' taken over one resolution element, and c/R is what says'
                ' how many samples that is')
        velocity_fwhm = fwhm_samples(float(args.resolution),
                                      float(model['dv']))
        msg = ('amplitudes measured on (dT/dv)^2 weights, the derivative'
               ' over {} samples of {:.2f} km/s, with a floor of'
               " {:.2f}: what a contaminant does to a velocity is its"
               " overlap with the star's derivative")
        margs = [
            velocity_fwhm, float(model['dv']),
            float(getattr(args, 'velocity_floor', VELOCITY_FLOOR))]
        log(msg.format(*margs), 'info')
    # on a cube stacked per night, the cuts and the masks are stored per night
    names_by_night = None
    members = None
    if args.by_night and getattr(args, 'cube', None) and (
            clipped_by_file is not None or floored_by_file is not None
            or alive_by_file is not None):
        members = member_row_names(args.cube)
        if members:
            msg = ("  the cube's rows are coadds: each exposure gets the"
                   ' masks of the row it went into, {} rows for {}'
                   ' exposures')
            margs = [len(set(members.values())), len(members)]
            log(msg.format(*margs), 'info')
        else:
            names_by_night = night_row_names(args.cube, run_longitude(
                config, args.cube, need='--by-night'))
            msg = ("  the cube's rows are nights: each exposure gets the"
                   ' masks of its night\'s row, {} nights')
            margs = [len(names_by_night)]
            log(msg.format(*margs), 'info')
    written = skipped = refitted = 0
    permute = getattr(args, 'permute_b', None)
    prepared = []
    # every file asked for, kept for the residuals: the threaded path empties
    #   `pairs` once it has corrected them (so that the loop below has none)
    asked = [path for path, _ in pairs]
    workers = int(getattr(args, 'workers', 1) or 1)
    if workers > 1 and permute is None:
        # IN THREADS, NOT PROCESSES: every exposure reads the same model and
        # the same per-file masks (half a gigabyte for a few hundred files),
        # which threads share and processes would each copy; the reading,
        # the resampling and the solving are numpy, scipy and FITS, which
        # let go of the interpreter. Nothing shared is written: each exposure
        # gets its own row, its own arrays and its own output file
        written, skipped, refitted = _correct_threaded(
            model, args, config, pairs, shifter, mask_mode, alive_by_file,
            names_by_night, members, clipped_by_file, floored_by_file,
            column_cards, velocity_fwhm, covered, workers)
        pairs = []
    progress = _bar(pairs, desc='correcting', unit='file')
    for path, preset in progress:
        if not os.path.exists(path):
            log('  missing, skipped: {}'.format(path))
            skipped += 1
            continue
        row = preset if preset is not None else exposure_row(
            model['coeffs'], path, model.get('max_mad', 0.0),
            refit=bool(args.refit))
        own_alive = None
        if args.refit:
            fresh, own_alive = refit_row(
                model, path, config, shifter, row,
                weight=getattr(args, 'weight', 'flux'),
                floor=getattr(args, 'velocity_floor', VELOCITY_FLOOR),
                fwhm=velocity_fwhm)
            if fresh is None:
                msg = '  could not resample, skipped: {}'
                margs = [os.path.basename(path)]
                log(msg.format(*margs))
                skipped += 1
                continue
            row = fresh
            refitted += 1
        # THE NIGHT'S CUTS, NOT THOSE OF THE FILE: on a stacked cube they
        # are stored under the name of the night's row (cut_key)
        key = cut_key(path, row, names_by_night, members)
        # a refitted exposure has its own weights and so its own no-weight
        # mask; on a cube of nights the cube's rows are not this file
        alive = mask_for(mask_mode, own_alive, alive_by_file,
                         os.path.basename(path), key)
        clipped = (clipped_by_file.get(key)
                   if clipped_by_file is not None else None)
        if floored_by_file is not None:
            floored = floored_by_file.get(key)
            if floored is not None:
                clipped = floored if clipped is None else (clipped | floored)
        if permute is not None:
            # the amplitudes of another night are known only once all
            # exposures are refitted: keep now, write afterwards
            prepared.append((path, row, alive, clipped))
            continue
        new, touched, total = correct_file(
            model, row, path, args.corrected_dir, args.n_star, args.n_earth,
            args.kernel_halfwidth, args.overwrite, max_sky=args.max_sky_ratio,
            alive=alive, clipped=clipped,
            clip_nsig=getattr(args, 'nsig_cut', None),
            refit=bool(args.refit), weight=getattr(args, 'weight', 'flux'),
            clip_columns=column_cards, config=config,
            keep_name=getattr(args, 'keep_name', False))
        written += 1
        # onto the bar, not onto its own line: three hundred of these scroll
        # the narration off the screen and say nothing a total cannot
        covered.append(100.0 * touched / max(total, 1))
        if hasattr(progress, 'set_postfix_str'):
            progress.set_postfix_str('{}  {:.0f}% covered'.format(
                os.path.basename(new), covered[-1]))
    if permute is not None and prepared:
        from .diagnostics import night_derangement
        longitude = run_longitude(config, getattr(args, 'cube', None),
                                  need='--permute-b')
        nights = [int(night_number(float(entry_row['bjd']), longitude))
                  for _, entry_row, _, _ in prepared]
        source = night_derangement(nights, permute)
        msg = ('  --permute-b {}: every exposure gets the observer'
               ' amplitudes of an exposure from ANOTHER night, {}'
               ' exposures over {} nights. A null test, not a'
               ' correction')
        margs = [permute, len(prepared), len(set(nights))]
        log(msg.format(*margs), 'warn')
        n_earth_fit = int(model['n_earth'])
        # THE ORIGINAL AMPLITUDES, FROZEN BEFORE WRITING A SINGLE ONE:
        # otherwise an exposure served after its donor would receive what
        # the donor already received from a third one
        original = np.array(
            [[float(entry_row['b{}'.format(comp_it + 1)])
              for comp_it in range(n_earth_fit)]
             for _, entry_row, _, _ in prepared])
        for exposure_it, (path, row, alive, clipped) in enumerate(prepared):
            for comp_it in range(n_earth_fit):
                row['b{}'.format(comp_it + 1)] = float(
                    original[int(source[exposure_it]), comp_it])
            new, touched, total = correct_file(
                model, row, path, args.corrected_dir, args.n_star,
                args.n_earth, args.kernel_halfwidth, args.overwrite,
                max_sky=args.max_sky_ratio, alive=alive, clipped=clipped,
                clip_nsig=getattr(args, 'nsig_cut', None),
                refit=bool(args.refit), weight=getattr(args, 'weight',
                                                        'flux'),
                clip_columns=column_cards, config=config,
                keep_name=getattr(args, 'keep_name', False))
            written += 1
            covered.append(100.0 * touched / max(total, 1))
    if getattr(args, 'residuals_dir', None):
        write_residuals(model, args, config, asked)
    if covered:
        import numpy as _np
        msg = '  samples corrected per file: median {:.1f}%, worst {:.1f}%'
        margs = [float(_np.median(covered)), float(_np.min(covered))]
        log(msg.format(*margs))
    msg = 'wrote {} file{} to {}{}{}'
    margs = [
        written, '' if written == 1 else 's', args.corrected_dir,
        ', {} missing'.format(skipped) if skipped else '',
        ', {} refitted individually'.format(refitted) if refitted
        else '']
    log(msg.format(*margs))
    return written


def _correct_threaded(
        model: Dict[str, Any], args: argparse.Namespace,
        config: Optional[Dict[str, Any]],
        pairs: List[Tuple[str, Optional[Any]]], shifter: Any,
        mask_mode: str,
        alive_by_file: Optional[Dict[str, np.ndarray]],
        names_by_night: Optional[NightNames],
        members: Optional[Dict[str, str]],
        clipped_by_file: Optional[Dict[str, np.ndarray]],
        floored_by_file: Optional[Dict[str, np.ndarray]],
        column_cards: Optional[Dict[str, Any]],
        velocity_fwhm: Optional[float], covered: List[float],
        workers: int) -> Tuple[int, int, int]:
    """correct_many's loop over exposures, `workers` at a time, in threads.

    Each exposure is what the sequential loop does to it: refit (with
    --refit), its masks and cuts, then correct_file; the results counted as
    they come (`covered` in the order the files are done). Returns
    (written, skipped, refitted) and appends to `covered`.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def one(
            pair: Tuple[str, Optional[Any]]
            ) -> Tuple[str, str, Optional[Tuple[Any, ...]]]:
        path, preset = pair
        if not os.path.exists(path):
            return 'missing', path, None
        row = (preset if preset is not None
               else exposure_row(model['coeffs'], path,
                                 model.get('max_mad', 0.0),
                                 refit=bool(args.refit)))
        own_alive = None
        refit = False
        if args.refit:
            fresh, own_alive = refit_row(
                model, path, config, shifter, row,
                weight=getattr(args, 'weight', 'flux'),
                floor=getattr(args, 'velocity_floor', VELOCITY_FLOOR),
                fwhm=velocity_fwhm)
            if fresh is None:
                return 'unresampled', path, None
            row = fresh
            refit = True
        key = cut_key(path, row, names_by_night, members)
        alive = mask_for(mask_mode, own_alive, alive_by_file,
                         os.path.basename(path), key)
        clipped = (clipped_by_file.get(key)
                   if clipped_by_file is not None else None)
        if floored_by_file is not None:
            floored = floored_by_file.get(key)
            if floored is not None:
                clipped = floored if clipped is None else (clipped | floored)
        new, touched, total = correct_file(
            model, row, path, args.corrected_dir, args.n_star, args.n_earth,
            args.kernel_halfwidth, args.overwrite, max_sky=args.max_sky_ratio,
            alive=alive, clipped=clipped,
            clip_nsig=getattr(args, 'nsig_cut', None),
            refit=bool(args.refit), weight=getattr(args, 'weight', 'flux'),
            clip_columns=column_cards, config=config,
            keep_name=getattr(args, 'keep_name', False))
        return 'written', path, (new, touched, total, refit)

    written = skipped = refitted = 0
    msg = '  correcting {} exposures, {} at a time'
    margs = [len(pairs), workers]
    log(msg.format(*margs))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # each file as it is done, whichever thread did it: the bar moves
        #   with the first one finished, not with the first of the list
        futures = [pool.submit(one, pair) for pair in pairs]
        progress = _bar(as_completed(futures), desc='correcting',
                        unit='file', total=len(pairs))
        for future in progress:
            status, path, out = future.result()
            if status == 'missing':
                log('  missing, skipped: {}'.format(path))
                skipped += 1
                continue
            if status == 'unresampled':
                msg = '  could not resample, skipped: {}'
                margs = [os.path.basename(path)]
                log(msg.format(*margs))
                skipped += 1
                continue
            new, touched, total, refit = out
            written += 1
            refitted += int(refit)
            covered.append(100.0 * touched / max(total, 1))
            if hasattr(progress, 'set_postfix_str'):
                progress.set_postfix_str(
                    '{}  {:.0f}% covered'.format(
                        os.path.basename(new), covered[-1]))
    return written, skipped, refitted


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    model = load_model(args.fits)
    msg = ('{}: {} star + {} earth components, dv = {:.4f} km/s,'
           ' content = {}')
    margs = [os.path.basename(args.fits), model['n_star'],
             model['n_earth'], model['dv'], model['content']]
    log(msg.format(*margs))
    if args.correct:
        star_removed = (model['n_star'] if args.n_star is None
                        else args.n_star)
        earth_removed = (model['n_earth'] if args.n_earth is None
                         else args.n_earth)
        msg = ('correcting: removing {} star + {} Earth components ->'
               ' t_{}-{}.fits')
        margs = [star_removed, earth_removed, star_removed, earth_removed]
        log(msg.format(*margs))
        # not `return correct_many(...)`: this is a console_script entry
        # point, so the count of files written would become the exit status,
        # and any nonzero count reads as a failure.
        correct_many(model, args)
        return None
    row = exposure_row(model['coeffs'], args.file, model.get('max_mad', 0.0),
                       plotted=True)
    msg = '  BJD {:.5f}   BERV {:+.4f} km/s   star shift {:+.2f} samples'
    margs = [row['bjd'], row['berv'],
             -float(pixel_shift(float(row['berv']), model['dv']))]
    log(msg.format(*margs))
    config = None
    if args.config:
        from .config import load_config
        config = load_config(args.config)
    wave, recon, parity = reconstruct(model, row, args.kernel_halfwidth,
                                      args.file, config)
    good = np.isfinite(recon)
    msg = '  rebuilt {} of {} samples ({:.1f}%) over {} orders'
    margs = [good.sum(), recon.size, 100 * good.mean(), recon.shape[0]]
    log(msg.format(*margs))
    log('  model rms {:.5f} in ln flux'.format(np.nanstd(recon[good])))
    if args.out:
        write_fits(args.out, wave, recon, parity, row, model, args.file)
    if args.plot:
        plot(args.plot, wave, recon, row, args.file)
    return None          # exit status, not a value; see above


if __name__ == '__main__':
    main()
