#!/usr/bin/env python
"""Two-frame (star + observer) weighted PCA, by block coordinate descent.

The `fit` stage of `lbl_pca2d`. The blocks are updated one at a time, with
the coefficients of both solved *jointly* per spectrum, so the fit decides
which frame a feature belongs to rather than the analyst choosing a
registration.

    python -m lbl.pca2d.twoframe --cube cache/cube_tfits_<key> \
        --outdir outputs/<object>/<M>-<N> --config <resolved_config.yaml>
    python -m lbl.pca2d.twoframe --replot --outdir outputs/<object>/<M>-<N>

Working frame is the OBSERVER frame, so the weights (photon noise, telluric
ramp) never move. The star basis is carried into each spectrum's frame by an
exact Lanczos translation: on the log-uniform grid a Doppler shift is a
translation of atanh(v/c) / (dv/c) samples (grids.pixel_shift), and the
operator's adjoint is the same taps scattered rather than gathered.
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from typing import (Any, Callable, Dict, Iterable, List, Optional, Sequence,
                    Tuple, Union, cast)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .logger import log
from .progress import bar as _bar
from .progress import set_label as _set_label
from .grids import pixel_shift, shift_velocity
from .nights import row_unit
import numpy as np
from astropy import constants
from astropy.io import fits
from astropy.table import Table
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import irfft, next_fast_len, rfft
from lbl.core.math import mad_to_sigma

C_KMS = constants.c.to('km/s').value
PARITY_NAMES = ('even', 'odd')
EDGE = 64          # samples zeroed at each end; the FFT wraps, shifts are <=43


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=None,
                   help='YAML whose `twoframe:` section supplies every option'
                        ' below. Anything given on the command line wins over'
                        ' it, and anything in neither falls back to'
                        ' pca2d/config.py:DEFAULTS')
    parser.add_argument('--cube', default=None,
                   help='observer-frame cube, log_sub high-pass (build'
                        ' with registration.frame: observer)')
    parser.add_argument('--order', choices=['star_first', 'earth_first'],
                   default=None,
                   help='which block is updated first in each sweep')
    parser.add_argument('--iters', type=int, default=None)
    parser.add_argument('--patience', type=int, default=None,
                   help='sweeps in a row allowed to be worse than the best'
                        ' before the fit stops; 2 by default')
    parser.add_argument('--keep', choices=('best', 'last'), default=None,
                   help='which iterate the fit keeps: the one of lowest chi2'
                        ' (default) or the last one run. The soft clip changes'
                        ' the weights every sweep, so successive chi2 are not'
                        ' strictly comparable, and the velocity term may still'
                        ' be converging when the best chi2 is reached')
    parser.add_argument('-k', '--n-star', type=int, default=None,
                   help='M, components in the STELLAR rest frame')
    parser.add_argument('-j', '--n-earth', type=int, default=None,
                   help='N, components in the OBSERVER frame')
    parser.add_argument('--no-observer-first', dest='observer_first',
                   action='store_false', default=None,
                   help="with --earth-basis: estimate the star's spectrum from"
                        ' the data as they are, as without a frozen basis,'
                        ' instead of after taking the basis out')
    parser.add_argument('--earth-basis', default=None,
                   help='a saved observer basis (pca2d.basis): its components'
                        ' are taken as they are and never updated; only the'
                        " star's block and the amplitudes are fitted")
    parser.add_argument('--leakage', action='store_true', default=None,
                   help='report the cross-block leakage matrix at the end'
                        ' (slow)')
    parser.add_argument('--velocity-min-transmission', type=float,
                   default=None,
                   help='measure the shift only where the telluric'
                        ' transmission stays above this; 0 keeps the band'
                        ' cut alone')
    parser.add_argument('--star-basis', choices=('grid', 'spline'),
                   default=None,
                   help='how the star-side vectors are carried and updated:'
                        " 'spline', one cubic B-spline evaluated at each"
                        " exposure's shifted positions and updated exactly"
                        ' (pca2d.splinestar), which is the default and the'
                        " only one the window offers; 'grid', samples"
                        ' carried by the Lanczos kernel and updated from'
                        ' the normal diagonal, kept for comparison')
    parser.add_argument('--resolution', type=float, default=None,
                   help="the instrument's resolving power, lambda/dlambda:"
                        ' the unit --star-smooth is measured in')
    parser.add_argument('--star-smooth', type=float, default=None,
                   help="smooth the star's spectra and components to this"
                        " FWHM, in resolution elements, by LBL's template"
                        ' filter; the observer components are not. Off by'
                        ' default')
    parser.add_argument('--star-resolution', type=float, default=None,
                   help='an alternative spelling: smooth the star to one'
                        ' resolution element of this resolving power')
    parser.add_argument('--velocity-term', dest='velocity_term',
                   action='store_true', default=None,
                   help='fit one velocity per exposure beside the components;'
                        ' off by default (twoframe.velocity_term)')
    parser.add_argument('--no-velocity-term', dest='velocity_term',
                   action='store_false', default=None,
                   help='do not fit one velocity per exposure. The observer'
                        " block then describes the star's own motion and the"
                        ' correction divides it out of the flux; kept only so'
                        ' the two can be compared')
    parser.add_argument('--shift', choices=['lanczos', 'fft'], default=None,
                   help='shift operator; fft is kept only for comparison'
                        ' (FourierShifter)')
    parser.add_argument('-a', '--kernel-halfwidth', type=int, default=None,
                   help='Lanczos support in samples')
    parser.add_argument('--chunk', type=int, default=None,
                   help='spectra per carry block; default keeps the'
                        ' (chunk, K, M) buffer near 128 MB, which is what'
                        ' keeps a fit with many star components from'
                        ' swapping')
    parser.add_argument('--no-gap-guard', dest='gap_guard',
                   action='store_false', default=None,
                   help='keep samples whose tap window reaches into a hole'
                        ' in the basis support (see gap_guard); only'
                        ' useful to measure what the guard is buying')
    parser.add_argument('--min-snr-frac', type=float, default=None,
                   help='drop spectra below this fraction of the median'
                        ' band SNR')
    parser.add_argument('--clip', type=float, default=None,
                   help='soft-clip threshold in sigma; 0 disables')
    parser.add_argument('--mean',
                   choices=('iterate', 'offset', 'full', 'star'),
                   default=None,
                   help="the static part of the model. 'offset' (default) and"
                        " 'full' are observer-frame means taken out once"
                        ' before the fit, and put back into the correction:'
                        " 'offset' the even-minus-odd half-difference, 'full'"
                        " the whole mean per parity. 'iterate', experimental:"
                        " one mean per order parity in EACH frame, the star's"
                        " and the observer's, re-estimated at every sweep from"
                        ' the residual of everything else, the components'
                        ' centred so static content can live only in the'
                        ' means. It converges on synthetic data and on short'
                        ' slices of spectrum, but not reliably on a full cube')
    parser.add_argument('--no-template', dest='template',
                   action='store_false', default=None,
                   help='skip the star-frame median template. The star'
                        ' block then spends its first component rebuilding'
                        ' the mean spectrum instead of describing'
                        ' variability')
    parser.add_argument('--outdir', default=None,
                   help='where to write coefficients.csv and'
                        ' coefficients_vs_time.pdf')
    parser.add_argument('--dtype', choices=('float64', 'float32'),
                   default=None,
                   help='storage for the two (rows, pixels) arrays the fit'
                        ' lives in. float32 halves them, and their two model'
                        ' temporaries with them, which is what lets every'
                        ' exposure be fitted rather than nightly means. The'
                        ' weighted sums accumulate in float64 either way')
    parser.add_argument('--no-tie-parities', dest='tie_parities',
                   action='store_false', default=None,
                   help='solve a separate coefficient vector for each'
                        ' parity row. The two rows of an exposure are one'
                        ' measurement, so this is only meaningful as a'
                        ' diagnostic')
    # --max-mad is an alias of --max-sigma, so that commands and
    # configurations written with it keep their meaning. The cut is in
    # robust sigmas, 1.4826 x MAD, and not in MADs: the default of 10 is
    # 14.83 plain MADs. LBL's own values, so the two steps of the chain
    # bin the same way; see lbl/recipes/lbl_template.py, "bin cube by
    # BERV (to give equal weighting to epochs)". 0 restores the plain
    # median over all spectra.
    parser.add_argument('--template-berv-bin', type=float, default=None,
                   help='BERV bin width in m/s for the hierarchical'
                        ' template; 0 or unset gives the plain median')
    parser.add_argument('--template-berv-min-entries', type=int, default=None,
                   help='exposures a BERV bin needs before it gets a vote')
    parser.add_argument('--max-sigma', '--max-mad', dest='max_mad', type=float,
                   default=None,
                   help='drop a spectrum whose coefficient on ANY of the K+J'
                        ' components sits more than this many robust sigmas'
                        " (1.4826 x MAD) from that component's median, then"
                        ' refit; 0 disables the cut. 10 sigma = 14.83 MAD')
    parser.add_argument('--max-mad-rounds', type=int, default=None,
                   help='how many times to reject and refit at most')
    parser.add_argument('--noise-model', dest='noise_model', default=None,
                   action=argparse.BooleanOptionalAction,
                   help='after a first fit, weigh the samples by the noise its'
                        ' residuals show (photon scale, modal and additive'
                        ' terms, pca2d.noise) and fit again')
    parser.add_argument('--holdout', choices=('even', 'odd'), default=None,
                   help='CROSS-VALIDATION: hold out of the fit the nights of'
                        ' even or odd rank (pca2d.diagnostics). They keep'
                        ' their place, with no weight, and the correct step'
                        ' corrects them by refitting their amplitudes against'
                        ' a basis that has never seen them')
    parser.add_argument('--replot', action='store_true',
                   help='regenerate the figures from <outdir>/fit.npz and'
                        ' exit, without loading a cube or refitting')
    args = parser.parse_args(argv)
    return _resolve(args)


# every option the YAML can supply; the CLI still wins over it
CONFIGURABLE = ('n_star', 'n_earth', 'iters', 'order', 'tie_parities',
                'max_mad',
                'template_berv_bin', 'template_berv_min_entries',
                'max_mad_rounds', 'noise_model', 'clip', 'min_snr_frac',
                'template', 'shift',
                'kernel_halfwidth', 'gap_guard', 'leakage', 'chunk', 'dtype',
                'velocity_term', 'velocity_min_transmission', 'mean',
                'patience', 'keep', 'star_resolution', 'star_basis',
                'resolution', 'star_smooth', 'holdout', 'earth_basis',
                'observer_first', 'star_templates')


def _resolve(args: argparse.Namespace) -> argparse.Namespace:
    """Fill anything the command line left unset from the YAML, then DEFAULTS.

    Three layers, and the order matters: an explicit flag must beat the
    config file, or a one-off experiment silently inherits the nominal
    settings and the run is not what its command line says it is. Options
    default to None rather than to a value so "not given" is
    distinguishable from "given the default".
    """
    from .config import DEFAULTS, load_config

    section = dict(DEFAULTS['twoframe'])
    if args.config:
        section.update(load_config(args.config).get('twoframe', {}) or {})
        msg = 'options from {}: {}'
        margs = [args.config, ', '.join(
            f"{k}={section[k]}" for k in ('n_star', 'n_earth', 'iters',
                                           'tie_parities', 'max_mad'))]
        log(msg.format(*margs))
        from .config import describe_star
        log(f"star side: {describe_star(section['n_star'])}")
    for name in CONFIGURABLE:
        if getattr(args, name, None) is None:
            setattr(args, name, section[name])
    return args


# --------------------------------------------------------------------------
# the shift operator
# --------------------------------------------------------------------------
class FourierShifter:
    """Translation by a fractional number of samples, via a Fourier phase ramp.

    KEPT FOR COMPARISON ONLY, `--shift fft`. A phase ramp is a valid
    translation only for a band-limited, gap-free signal. The spectra qualify
    (7.5 samples per FWHM); the weight maps do not, being a mask with a step
    edge at each of ~22 gaps per row. Shifting w this way drives 0.63% of
    samples negative, and the exact diag(S^T W S) under a global operator is
    flat straight through a gap rather than gapped.
    """

    banded = False

    def __init__(self, n_pixels: int, pad: int = 256, **_: Any) -> None:
        self.n = n_pixels
        self.n_pad = next_fast_len(n_pixels + pad)
        self.freq = np.fft.rfftfreq(self.n_pad)

    def rows(self, arr: np.ndarray, pix: np.ndarray, chunk: int = 64,
             desc: Optional[str] = None) -> np.ndarray:
        out = np.empty_like(arr)
        for start in range(0, arr.shape[0], chunk):
            stop = min(start + chunk, arr.shape[0])
            buf = np.zeros((stop - start, self.n_pad))
            buf[:, :self.n] = arr[start:stop]
            spec = rfft(buf, axis=1)
            ramp = np.exp(-2j * np.pi * self.freq[None, :]
                          * pix[start:stop, None])
            spec *= ramp
            out[start:stop] = irfft(spec, n=self.n_pad, axis=1)[:, :self.n]
        return out

    def prepare(self, basis: np.ndarray) -> np.ndarray:
        buf = np.zeros((basis.shape[0], self.n_pad))
        buf[:, :self.n] = basis
        return rfft(buf, axis=1)

    def carry(self, prepared: np.ndarray, pix: np.ndarray) -> np.ndarray:
        ramp = np.exp(-2j * np.pi * self.freq[None, None, :]
                      * pix[:, None, None])
        carried = irfft(prepared[None] * ramp, n=self.n_pad, axis=2)
        return carried[:, :, :self.n]

    def adjoint(self, arr: np.ndarray, pix: np.ndarray,
                desc: Optional[str] = None) -> np.ndarray:
        """S^T x. Only equal to shift(-pix) because the operator is
        (nearly) unitary."""
        return self.rows(arr, -pix)

    def diag_normal(self, weights: np.ndarray, pix: np.ndarray,
                     desc: Optional[str] = None) -> np.ndarray:
        """diag(S^T W S), approximated by the shifted weight map. This is the
        step that is wrong; the clip exists only to hide the ringing."""
        return np.clip(self.rows(weights, -pix), 0.0, None)


class LanczosShifter:
    """Translation by a compactly supported windowed-sinc kernel.

    out[m] = sum_t c_t y[m - base + t],  base = floor(p), t in [-a, a)

    so S[m, j] = c_{j - m + base} and the adjoint is a scatter with the
    *same* taps, exact by construction. Nothing here relies on unitarity,
    which is what the FFT would be wanted for and which it does not
    actually deliver on real input at fractional shift anyway.

    Two properties the FFT does not have:

      * a gap contaminates only +-a samples, exactly zero beyond, against
        a 61 px span with a 1/k tail for the FFT;
      * S^T W S is banded with bandwidth 2a, so its diagonal -- which is
        what the M-step uses -- is a good approximation rather than a
        crude one, and is computable exactly as
        sum_t c_t^2 w[j + base - t]. It is non-negative by construction,
        so no clipping is needed anywhere.

    Accuracy costs nothing at this sampling: a = 8 gives an rms error
    1.2% of the per-pixel photon noise.

    Everything is done on a zero-padded copy so that no sample wraps
    around; the FFT version needs apodisation for the same reason and
    gets it from EDGE.
    """

    banded = True

    #: worker threads for carry(); set to 1 to serialise, None to autodetect
    threads = None

    def __init__(self, n_pixels: int, half_width: int = 8,
                 max_shift: int = 64,
                 threads: Optional[int] = None) -> None:
        self.n = n_pixels
        self.half_width = int(half_width)
        self.pad = int(max_shift) + self.half_width + 2
        if threads is None:
            threads = min(8, (os.cpu_count() or 1))
        self.threads = int(threads)

    def _taps(self, shift_pix: float) -> Tuple[int, np.ndarray]:
        """(base, c) with c[i] the weight on y[m - base + t], t = i - a."""
        base = int(np.floor(shift_pix))
        frac = shift_pix - base
        tap_offsets = np.arange(-self.half_width, self.half_width)
        sinc_arg = -(frac + tap_offsets)
        taps = np.sinc(sinc_arg) * np.sinc(sinc_arg / self.half_width)
        return base, taps / taps.sum()

    def _padded(self, arr: np.ndarray) -> np.ndarray:
        pad_width = [(0, 0)] * (arr.ndim - 1) + [(self.pad, self.pad)]
        return np.pad(arr, pad_width)

    def _apply(self, padded: np.ndarray, base: int, tap_weights: np.ndarray,
               sign: int) -> np.ndarray:
        """sum_t c_t padded[..., off + t], with off placing the shift.

        sign=+1 is the forward operator, sign=-1 the adjoint (same taps,
        the offset reflected), which is exactly the transpose of the same
        band.

        Written as one contraction over a sliding-window view rather than
        as 2a accumulating passes. The taps are a contiguous, overlapping
        band, so the window view costs nothing to build and the sum
        becomes a single matmul over the tap axis. Close to twice as fast
        on a grid of a few hundred thousand columns, and bit-identical:
        the same 16 products in the same order.
        """
        off = self.pad - sign * base
        taps = tap_weights if sign > 0 else tap_weights[::-1]
        lo = off - self.half_width if sign > 0 else off - self.half_width + 1
        segment = padded[..., lo:lo + self.n + 2 * self.half_width - 1]
        window = sliding_window_view(segment, 2 * self.half_width, axis=-1)
        return window @ taps

    # `desc`, where it appears below, is a progress bar and nothing else.
    # These three loops run once per spectrum and are where the seventy
    # seconds of a basis update actually go; a caller that wants the
    # wait to be visible names the step, and a caller that does not
    # passes nothing and sees no bar.

    def rows(self, arr: np.ndarray, pix: np.ndarray,
             desc: Optional[str] = None) -> np.ndarray:
        padded = self._padded(arr)
        out = np.empty((arr.shape[0], self.n))
        rows = (_bar(range(arr.shape[0]), desc=desc, unit='row') if desc
                else range(arr.shape[0]))
        for row in rows:
            base, taps = self._taps(pix[row])
            out[row] = self._apply(padded[row], base, taps, +1)
        return out

    def adjoint(self, arr: np.ndarray, pix: np.ndarray,
                desc: Optional[str] = None) -> np.ndarray:
        """S^T x, exactly: the same taps scattered rather than gathered."""
        padded = self._padded(arr)
        out = np.empty((arr.shape[0], self.n))
        rows = (_bar(range(arr.shape[0]), desc=desc, unit='row') if desc
                else range(arr.shape[0]))
        for row in rows:
            base, taps = self._taps(pix[row])
            out[row] = self._apply(padded[row], base, taps, -1)
        return out

    def diag_normal(self, weights: np.ndarray, pix: np.ndarray,
                     desc: Optional[str] = None) -> np.ndarray:
        """diag(S^T W S)[j] = sum_t c_t^2 w[j + base - t]. Exact, never
        negative."""
        padded = self._padded(weights)
        out = np.empty((weights.shape[0], self.n))
        rows = (_bar(range(weights.shape[0]), desc=desc, unit='row') if desc
                else range(weights.shape[0]))
        for row in rows:
            base, taps = self._taps(pix[row])
            out[row] = self._apply(padded[row], base, taps ** 2, -1)
        return out

    def prepare(self, basis: np.ndarray) -> np.ndarray:
        return self._padded(basis)

    def carry(self, prepared: np.ndarray, pix: np.ndarray,
              threads: Optional[int] = None) -> np.ndarray:
        """S_n applied to a whole basis, for a chunk of spectra.

        The rows are independent, and after the sliding-window rewrite of
        `_apply` the work is a matmul that releases the GIL, so a thread pool
        helps, about five times on ten cores for a grid of a few hundred
        thousand columns, with an identical result since each row writes its
        own slice. Written as 2a accumulating passes, the loop would be limited
        by allocating sixteen temporaries per row rather than by arithmetic,
        and the same pool would buy much less.
        """
        out = np.empty((pix.size, prepared.shape[0], self.n))
        if not prepared.shape[0]:
            return out                      # an empty basis carries to nothing
        n_threads = self.threads if threads is None else threads
        if n_threads and n_threads > 1 and pix.size > 1:
            from concurrent.futures import ThreadPoolExecutor

            def one(i_it: int) -> None:
                base, taps = self._taps(pix[i_it])
                out[i_it] = self._apply(prepared, base, taps, +1)

            with ThreadPoolExecutor(min(n_threads, pix.size)) as pool:
                list(pool.map(one, range(pix.size)))
            return out
        for i_it in range(pix.size):
            base, taps = self._taps(pix[i_it])
            out[i_it] = self._apply(prepared, base, taps, +1)
        return out


SHIFTERS = {'fft': FourierShifter, 'lanczos': LanczosShifter}


# --------------------------------------------------------------------------
# the three steps
# --------------------------------------------------------------------------
def clean_columns(path: str, threshold: float = 0.95, quantile: float = 0.1,
                   chunk: int = 20000) -> Optional[np.ndarray]:
    """Grid columns whose telluric transmission stays above `threshold`.

    Read from the cube's own trans.npy, which is the Recon extension carried
    through the identical resampling, so it is already on the magic grid and no
    t.fits has to be reopened.

    Reduced to one boolean vector at load time and never held per exposure: the
    full array is (rows x samples) and 2.9 GB on a campaign cube, which is the
    same reason load_cube folds it into the weights and drops it. Read in
    column blocks through a memory map so the reduction costs a few hundred MB
    rather than the whole thing.

    A column counts as clean when it is above the threshold in 90% of the
    exposures, not in the median one: telluric depth follows airmass and water,
    so a column that sits at 0.96 on a good night can be half absorbed on a bad
    one, and the median would call it clean. The 10th percentile asks the
    question the velocity term needs answered, which is whether the column is
    reliably stellar rather than usually stellar.
    """
    if not os.path.isdir(path):
        return None
    full = os.path.join(path, 'trans.npy')
    if not os.path.exists(full):
        return None
    trans = np.load(full, mmap_mode='r')
    out = np.zeros(trans.shape[1], dtype=bool)
    for start in range(0, trans.shape[1], chunk):
        stop = min(start + chunk, trans.shape[1])
        block = np.asarray(trans[:, start:stop], dtype=np.float64)
        with np.errstate(invalid='ignore'):
            low = np.nanquantile(block, quantile, axis=0)
        out[start:stop] = low > threshold
    return out


def equilibrated_solve(amat: np.ndarray, bvec: np.ndarray,
                        ridge: float = 1e-12) -> Tuple[np.ndarray, float]:
    """Solve amat c = bvec with the columns put on the same scale first.

    The design's columns do not have comparable norms. P and Q are orthonormal,
    so theirs are 1; the velocity column is d/dpix of the reconstructed star,
    whose amplitude is the star's own divided by the width of a line, which at
    the grid's usual sampling is a factor of ten away. The normal matrix then
    has diagonal entries spread over two decades and a condition number to
    match, without a single pair of columns being collinear: it is a scaling
    problem, not a degeneracy.

    So each column is scaled to unit diagonal, the system is solved, and the
    scaling is undone on the coefficients. In exact arithmetic that is the same
    y to the digit; in floating point it is the difference between a
    condition number of 400 and one of 8. It also makes the ridge mean the same
    thing for every column, which it would not if one column dominated the
    trace.
    """
    diag = np.diag(amat).copy()
    scale = np.sqrt(np.where(diag > 0, diag, 1.0))
    inv = 1.0 / scale
    scaled = amat * np.outer(inv, inv)
    # the diagonal is now 1 wherever the column is constrained, so the ridge is
    # a fixed fraction of every column rather than of the largest one
    scaled.flat[:: scaled.shape[0] + 1] += ridge
    try:
        solution = np.linalg.solve(scaled, bvec * inv)
    except np.linalg.LinAlgError:
        solution = np.linalg.lstsq(scaled, bvec * inv, rcond=None)[0]
    return solution * inv, float(np.linalg.cond(scaled))


def velocity_column(star_row: np.ndarray,
                     mask: Optional[np.ndarray] = None) -> np.ndarray:
    """d(star model)/d(pixel): the shape a small shift of the star has.

    First order, and exact at first order: f(x + eps) = f + eps f'(x), the
    star moved by eps samples towards the BLUE. On the magic grid a pixel
    IS a velocity, dv km/s of it, so the amplitude alpha that multiplies
    this column is a shift in pixels and -alpha * dv is the star's
    velocity in km/s, receding positive. It is also why d/d(ln lambda)
    needs nothing but np.gradient: the grid is uniform in ln lambda by
    construction, which is the whole reason it was built that way.

    WHAT IS HANDED IN HERE IS ALWAYS A RECONSTRUCTION, the carried a.P of one
    exposure, and never a measured spectrum. The reconstruction is the sum of
    every exposure that went into the basis, so its derivative is as clean as
    the basis; np.gradient of a single observed spectrum would be a derivative
    of its noise, and at the SNR per sample of a typical exposure that is most
    of what it would be. The column would then be noise, alpha would fit noise
    against noise, and the term would inject exactly the velocity error it
    exists to prevent.

    WHERE IT IS ALLOWED TO SPEAK. With `mask` given the column is zero outside
    it, which is how the shift is estimated from clean stellar lines only: the
    columns inside a photometric band whose telluric transmission stays high
    across the campaign. Estimating it anywhere else means fitting the star's
    velocity to a place where the flux is mostly atmosphere and the star model
    is least trustworthy: unmasked, the term is found empirically to come out
    nearly twice as large as what LBL measures.

    Masked in the model too, and not only in the solve. A term fitted under one
    model and removed under another is how a residual acquires a shape nobody
    put there.
    """
    column = np.gradient(star_row)
    if mask is not None:
        column = column * mask
    return column


def joint_coeffs(data: np.ndarray, weights: np.ndarray,
                  star_components: np.ndarray,
                  observer_components: np.ndarray, shifter: Any,
                  delta: np.ndarray, chunk: int = 64,
                  exposure: Optional[np.ndarray] = None,
                  velocity_from: Optional[np.ndarray] = None,
                  velocity_mask: Optional[np.ndarray] = None,
                  desc: Optional[str] = None,
                  star_mean: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Step 1 of the block descent: solve [a_n ; b_n ; alpha_n] together, per
    spectrum.

    B_n = [ S_n P^T , Q^T ] is M x (K+J); the off-diagonal blocks of
    B_n^T W_n B_n are the cross-frame overlaps and are the whole point.

    With `exposure` given, the rows sharing an id are solved as ONE
    measurement. For a t.fits cube those rows are the even and the odd
    orders of a single exposure: one spectrum, of one star, at one
    instant, split across the detector. It has one coefficient vector,
    and this is how that is imposed.

    THE CONSTRAINT. Per row r the normal equations are

        (B_r^T W_r B_r) c = B_r^T W_r y_r,   B_r = [ S_r P^T | Q^T ]

    with W_r the diagonal weights of that row. Rather than solving that
    twice per exposure, the two systems are SUMMED and solved once,

        (sum_r B_r^T W_r B_r) c_n = sum_r B_r^T W_r y_r

    and the single c_n is written back to both rows.

    WHY THAT IS EXACT, not an approximation. B_r depends on the row only
    through S_r, and S_r depends only on the BERV. Both rows are the
    same exposure, so they carry the same BERV to machine precision and
    B_even = B_odd. The two systems therefore differ only through their
    weights, which say which columns each parity covers, and those
    supports are disjoint outside the order overlaps. Summing them is
    then exactly the normal equation of the single least-squares problem
    in which every sample of the exposure, from either parity,
    constrains one coefficient vector. The sum reassembles the exposure;
    it does not average two estimates of it.

    NOTE what is and is not per parity. The components are not: P and Q are
    single vectors over the whole grid, and there is no such thing as an even
    component or an odd one. Only the means are per parity, both of them with
    --mean iterate, the star's and the observer's: the two parities see the
    same lines at different resolutions, a static property of the instrument,
    and only the weights know which columns a row covers.

    THE VELOCITY COLUMN. With `velocity_from` given the design gains one more
    column per spectrum, the derivative of the star model those coefficients
    describe, carried into this exposure's frame. It is there to keep a
    velocity OUT of the observer block.

    The star is never exactly where the BERV alone would put it: it has its own
    motion, the planet and the activity, and the carry operator leaves a
    residual of its own. Whatever the cause, that residual has one shape, f',
    and the observer block has seven free vectors and an amplitude per exposure
    with which to describe it. It does. Dividing that block out of the flux
    then moves the star's lines, which is a velocity written into the corrected
    spectrum by the correction itself, and found empirically to account for a
    large share (up to about half) of the variance of what the correction
    changes in LBL's velocities. And
    when the star has a real signal, the observer block absorbs the planet and
    the correction subtracts it: the thing being looked for, removed by the
    tool meant to clear the way to it.

    So the shift gets a name and a column of its own. It is FITTED and it is
    never divided out. The term exists to keep the velocity out of Q, not to
    take it out of the data; taking it out of the data would erase exactly the
    signal the pipeline is for.

    Tied by exposure like everything else here, because a velocity is a
    property of the exposure and not of a detector parity.

    With `star_mean` = (T, group), the derivative is of T_g + a_n P, the whole
    star: with --mean iterate the star's static part lives in its per-parity
    mean and the components hold only its variations, so a derivative of the
    components alone would be the derivative of almost nothing.
    """
    n_spectra = data.shape[0]
    n_star, n_earth = star_components.shape[0], observer_components.shape[0]
    n_vel = 1 if velocity_from is not None else 0
    n_tot = n_star + n_earth + n_vel
    coeffs = np.zeros((n_spectra, n_tot))
    cond = np.zeros(n_spectra)
    eye = np.eye(n_tot)
    # nothing to carry when the fit has no star component
    star_components_prepared = (shifter.prepare(star_components)
                                 if n_star else None)
    star_mean_prepared = (shifter.prepare(star_mean[0])
          if n_vel and star_mean is not None else None)
    design = np.empty((n_tot, data.shape[1]))
    weighted_design = np.empty((n_tot, data.shape[1]))
    tied = exposure is not None
    amats = np.zeros((n_spectra, n_tot, n_tot)) if tied else None
    bvecs = np.zeros((n_spectra, n_tot)) if tied else None
    steps = range(0, n_spectra, chunk)
    for start in (_bar(steps, desc=desc, unit='chunk') if desc else steps):
        stop = min(start + chunk, n_spectra)
        star_components_carried = (
            shifter.carry(star_components_prepared, delta[start:stop])
            if star_components_prepared is not None else None)
        star_mean_carried = (
            carried_means(star_mean_prepared, star_mean[1], shifter, delta,
                           start, stop)
            if star_mean_prepared is not None else None)
        for i_it in range(stop - start):
            row_index = start + i_it
            if n_star:
                design[:n_star] = star_components_carried[i_it]
            design[n_star:n_star + n_earth] = observer_components
            if n_vel:
                # linearised around the star model the previous solve found: a
                # lagged Jacobian, which converges with the sweeps like every
                # other block here
                star_row = (velocity_from[row_index]
                            @ star_components_carried[i_it] if n_star
                            else np.zeros(data.shape[1]))
                if star_mean_carried is not None:
                    star_row = star_row + star_mean_carried[i_it]
                design[-1] = velocity_column(star_row, velocity_mask)
            # into a buffer allocated once: B * w[n] is (K+J, n_pixels), 34 MB
            # at these sizes, and allocating it per row is 11% of the loop
            np.multiply(design, weights[row_index], out=weighted_design)
            amat = weighted_design @ design.T
            bvec = weighted_design @ data[row_index]
            if tied:
                amats[row_index], bvecs[row_index] = amat, bvec
                continue
            if np.trace(amat) <= 0:
                continue
            coeffs[row_index], cond[row_index] = equilibrated_solve(amat, bvec)
    if tied:
        exposure = np.asarray(exposure)
        for value in np.unique(exposure):
            rows = np.where(exposure == value)[0]
            amat = amats[rows].sum(axis=0)
            if np.trace(amat) <= 0:
                continue
            # the ridge is 1e-12 of each column after equilibration: far below
            # any real curvature, but enough to keep the solve finite when a
            # component is unconstrained for this exposure, which happens when
            # its support is fully masked
            solved, cond_value = equilibrated_solve(
                amat, bvecs[rows].sum(axis=0))
            coeffs[rows] = solved
            cond[rows] = cond_value
    alpha = coeffs[:, -1] if n_vel else np.zeros(n_spectra)
    return coeffs[:, :n_star], coeffs[:, n_star:n_star + n_earth], alpha, cond


def star_support(weights: np.ndarray, delta: np.ndarray, shifter: Any,
                  chunk: int = 64, floor_frac: float = 1e-2) -> np.ndarray:
    """The star-frame columns the star basis is constrained at.

    The star update's normal diagonal carried home and summed over the rows,
    above the floor `mstep` applies to it: where it is below, mstep sets the
    basis to zero, and that is what a hole in the basis support is. Summed a
    chunk of rows at a time, so no (rows x samples) array is ever held.
    """
    total = np.zeros(weights.shape[1])
    for start in range(0, weights.shape[0], chunk):
        stop = min(start + chunk, weights.shape[0])
        diag = shifter.diag_normal(weights[start:stop], delta[start:stop])
        total += np.asarray(diag).sum(axis=0)
    positive = total[total > 0]
    floor = floor_frac * float(np.median(positive)) if positive.size else 0.0
    return total > floor


def gap_guard(weights: np.ndarray, delta: np.ndarray, half_width: int,
              verbose: bool = True,
              live: Optional[np.ndarray] = None) -> np.ndarray:
    """Zero the weight wherever the carried star basis would reach into a hole.

    `live` is the STAR frame's support, star_support, and not
    w.sum(axis=0) > 0, which on an observer-frame cube is the observer
    frame's support: an OH core masked in every exposure is a hole there and
    never one in the star frame, where the exposures at other BERVs see it.
    With the observer's support the guard would cut a hole 2a wide into every
    row at the star column equal to the OH line's observer column, mstep
    would zero the basis there, and the first column past it, just above
    mstep's floor, would grow a spike: vertical lines in the report's panels
    2, 4 and 5, each touching an OH river at the BERV where the two frames
    coincide. Without `live`, w.sum(axis=0) > 0 is used, for a cube
    registered in the star's frame, where the two supports are the same.

    This is what it takes to run the two-frame model over a domain that
    is mostly holes. The M-step side is already safe: `diag_normal`
    reports an honest near-zero star-frame weight inside a gap and
    `mstep` floors it away, so the basis is simply not defined there.
    The *forward* side is not. The model at sample m is
    sum_t c_t P[m - base + t], t in [-a, a), so a sample within a of a
    hole edge is built partly from basis samples that were never
    constrained and are therefore zero. The model comes out too small,
    the fit sees a residual it cannot explain in the star frame, and the
    Earth block obligingly absorbs a rim of star-frame structure around
    every gap.

    The exact fix is to stop using those samples: a sample is
    admissible only if its whole tap window lands on constrained basis
    samples. Note this acts on the weights, never on the operator, so
    the forward map, its adjoint and `diag_normal` stay the same
    object, which matters: an operator whose adjoint is not the
    transpose of its forward map breaks the descent in ways that are
    hard to trace.

    Apodising the taps at the hole edge, or renormalising them over the
    live subset, would retain those samples instead of dropping them.
    It is not worth it here: on a near-infrared domain the holes are a
    few dozen wide blocks, so the rim is a fraction of a percent of the
    data, and the price would be a shift operator whose adjoint has to
    be rederived.
    """
    if live is None:
        live = weights.sum(axis=0) > 0
    n_pixels = live.size
    window = np.lib.stride_tricks.sliding_window_view(
        np.concatenate([np.zeros(half_width, bool), live,
                        np.zeros(half_width, bool)]), 2 * half_width)
    # eroded[j] = all(live[j-a:j+a])
    eroded = window.all(axis=1)[:n_pixels]

    before = int(np.count_nonzero(weights > 0))
    base = np.floor(delta).astype(int)
    index = np.arange(n_pixels)
    for value in np.unique(base):
        rows = base == value
        # sample m needs eroded[m - base]
        source = index - value
        ok = (source >= 0) & (source < n_pixels)
        admissible = np.zeros(n_pixels, dtype=bool)
        admissible[ok] = eroded[source[ok]]
        weights[rows] *= admissible
    after = int(np.count_nonzero(weights > 0))

    if verbose:
        edges = int(np.count_nonzero(np.diff(live.astype(np.int8)) != 0))
        log(f"gap guard: {edges // 2 + 1} holes in the basis support"
            f" ({100 * np.mean(~live):.1f}% of the grid),"
            f" {np.unique(base).size} distinct integer shifts")
        dropped_frac = 100 * (before - after) / max(before, 1)
        log(f"  dropped {before - after} of {before} weighted samples"
            f" ({dropped_frac:.3f}%) within {half_width} of a hole")
    return weights


#: Where the sweep's own (rows, columns) array goes when it will not fit in
#: memory. A file, mapped: the kernel then pages it instead of killing the
#: process, and the arithmetic is the same arithmetic on the same numbers.
SPILL_NAME = 'pca2d-spill'


def workspace(shape: Tuple[int, ...], dtype: Any,
              spill: Optional[str] = None, tag: str = 'tmp') -> np.ndarray:
    """An array of that shape: in memory, or mapped onto a file under `spill`.

    The fit holds three arrays of (rows, columns): the data, the weights, and
    one temporary per sweep. On a machine that cannot hold them, holding them
    anyway is how a run dies with exit -9 and nothing said. Mapped onto a file
    they page instead, which is slower and finishes.
    """
    if not spill:
        return np.zeros(shape, dtype=dtype)
    import shutil

    os.makedirs(spill, exist_ok=True)
    path = os.path.join(
        spill, f"{SPILL_NAME}-{tag}-{_host()}-{os.getpid()}.dat")
    # A new file reads as zeros already, and writing them would be one
    # more pass over the whole of it, a slow one on a machine that is
    # paging. Writing them would also claim the disk space; without it a
    # disk that fills during the fit kills the process at its next
    # write, so the space is checked here instead, where there is still
    # something useful to say.
    need = int(np.prod(shape)) * np.dtype(dtype).itemsize
    free = shutil.disk_usage(spill).free
    if need > 0.95 * free:
        raise SystemExit(
            f"the fit's {tag} array needs {need / 1e9:.1f} GB on disk and"
            f" {spill} has {free / 1e9:.1f} GB free. Free some space (the"
            ' cleanup tab lists what can go) or fit less at once')
    return np.memmap(path, dtype=dtype, mode='w+', shape=tuple(shape))


def _host() -> str:
    """This machine's name as it can sit in a file name."""
    import socket

    name = socket.gethostname().split('.')[0] or 'host'
    return ''.join(c if c.isalnum() else '_' for c in name)


def sweep_spill(spill: Optional[str]) -> int:
    """Remove the mapped files of fits on this machine that have ended.

    A fit removes its own files when it finishes, and one that is killed, by
    the kernel or by a Stop, cannot, and leaves gigabytes behind in the spill
    folder. The file names carry the machine and the process, so only files
    of this machine whose process is gone are touched; a folder shared with
    another machine keeps that machine's files whatever their number says.
    """
    import re

    if not spill or not os.path.isdir(spill):
        return 0
    pattern = re.compile(
        rf"^{re.escape(SPILL_NAME)}-[a-z0-9]+-(.+)-(\d+)\.dat$")
    freed = 0
    for name in sorted(os.listdir(spill)):
        found = pattern.match(name)
        if not found or found.group(1) != _host():
            continue
        pid = int(found.group(2))
        if pid == os.getpid() or _alive(pid):
            continue
        path = os.path.join(spill, name)
        try:
            size = os.path.getsize(path)
            os.remove(path)
        except OSError:
            continue
        freed += size
    if freed:
        log(f"removed {freed / 1e9:.1f} GB of mapped files left in {spill}"
            ' by fits that had ended', 'value')
    return freed


def _alive(pid: int) -> bool:
    """Whether a process of that number exists on this machine."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:                    # it exists and belongs to someone else
        return True
    return True


def drop_workspace(array: np.ndarray) -> None:
    """Let a mapped workspace go, and take its file with it."""
    path = getattr(array, 'filename', None)
    del array
    if path and SPILL_NAME in os.path.basename(path):
        try:
            os.remove(path)
        except OSError:
            pass


def star_model(star_components: np.ndarray, star_coeffs: np.ndarray,
               shifter: Any, delta: np.ndarray, n_spectra: int,
               n_pixels: int, chunk: int = 64,
               desc: Optional[str] = None,
               alpha: Optional[np.ndarray] = None,
               velocity_mask: Optional[np.ndarray] = None,
               star_mean: Optional[Tuple[np.ndarray, np.ndarray]] = None,
               out: Optional[np.ndarray] = None) -> np.ndarray:
    """sum_k a_nk (S_n P_k), never materialising S_n P^T for all n at once.

    With `alpha` given, each row also gets alpha_n times its own
    derivative: the whole star-side model, shift included, which is what
    the observer block must be shown the residual of.

    With `star_mean` the derivative is of the whole star, its carried
    per-parity mean included; the mean itself is not in what comes back, which
    is the components' model.
    """
    # `out` lets the caller say where this goes: on a big cube it is a mapped
    # workspace rather than another (rows, columns) float64 array in memory
    if out is None:
        out = np.zeros((n_spectra, n_pixels))
    star_components_prepared = shifter.prepare(star_components)
    star_mean_prepared = (shifter.prepare(star_mean[0])
          if alpha is not None and star_mean is not None else None)
    steps = range(0, n_spectra, chunk)
    for start in (_bar(steps, desc=desc, unit='chunk') if desc else steps):
        stop = min(start + chunk, n_spectra)
        block = np.einsum(
            'nk,nkm->nm', star_coeffs[start:stop],
            shifter.carry(star_components_prepared, delta[start:stop])
        )
        if alpha is not None:
            star_mean_carried = (
                carried_means(star_mean_prepared, star_mean[1], shifter,
                               delta, start, stop)
                if star_mean_prepared is not None else None)
            # row by row: np.gradient over a whole chunk would allocate a
            # second (chunk x samples) array beside the one we just built
            for offset in range(stop - start):
                if alpha[start + offset]:
                    whole = (block[offset] if star_mean_carried is None
                             else block[offset] + star_mean_carried[offset])
                    block[offset] += alpha[start + offset] * velocity_column(
                        whole, velocity_mask)
        out[start:stop] = block
    return out


def model_residual(data: np.ndarray, star_components: np.ndarray,
                    observer_components: np.ndarray,
                    star_coeffs: np.ndarray, earth_coeffs: np.ndarray,
                    shifter: Any, delta: np.ndarray, chunk: int,
                    alpha: Optional[np.ndarray] = None,
                    velocity_mask: Optional[np.ndarray] = None,
                    star_mean: Optional[Tuple[np.ndarray,
                                               np.ndarray]] = None,
                    weights: Optional[np.ndarray] = None,
                    out: Optional[np.ndarray] = None,
                    ) -> Tuple[float, Optional[np.ndarray]]:
    """data - (star model + b Q), a chunk of ROWS at a time, and its chi2.

    Returns (chi2, residual): the chi2 against `w` when w are given, and
    the residual itself only when `out` is given to hold it. Spelled the
    obvious way,

        model = star_model(...) + b @ Q
        chi2 = np.sum(w * (data - model) ** 2)

    allocates five arrays of (rows, columns) for one number, and on a large
    joint cube that is five times tens of GB. A chunk of
    rows at a time it is five times a chunk, and the sum is float64 either way.
    """
    rows, cols = data.shape
    step = max(1, int(chunk))
    star_components_prepared = shifter.prepare(star_components)
    chi2 = 0.0
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        block = star_model(star_components, star_coeffs[start:stop], shifter,
                           delta[start:stop],
                           stop - start, cols, chunk,
                           alpha=None if alpha is None else alpha[start:stop],
                           velocity_mask=velocity_mask,
                           star_mean=None if star_mean is None else
                           (star_mean[0], star_mean[1][start:stop]))
        block += earth_coeffs[start:stop] @ observer_components
        block *= -1.0
        block += data[start:stop]             # in place: data - model
        if weights is not None:
            chi2 += float(np.sum(weights[start:stop] * block ** 2,
                                  dtype=np.float64))
        if out is not None:
            out[start:stop] = block
    del star_components_prepared
    return chi2, out


def deflate_velocity(resid: np.ndarray, star_components: np.ndarray,
                      star_coeffs: np.ndarray,
                      alpha: Optional[np.ndarray], shifter: Any,
                      delta: np.ndarray, chunk: int = 64,
                      desc: Optional[str] = None,
                      velocity_mask: Optional[np.ndarray] = None,
                      star_mean: Optional[Tuple[np.ndarray,
                                                 np.ndarray]] = None,
                      ) -> np.ndarray:
    """resid -= alpha_n d/dpix(S_n P a_n), in place and a chunk at a time.

    In place for the same reason star_model is chunked: the residual is a
    (rows x samples) array and there is no room for a second one.

    Why the star basis update needs this at all: the velocity term lives in the
    star's frame, so a residual that still contains it teaches P the derivative
    of its own first component. P would then describe the shift, alpha would
    describe it too, and the two would trade amplitude from sweep to sweep.
    """
    if alpha is None or not np.any(alpha):
        return resid
    star_components_prepared = shifter.prepare(star_components)
    star_mean_prepared = (shifter.prepare(star_mean[0])
                           if star_mean is not None else None)
    steps = range(0, resid.shape[0], chunk)
    for start in (_bar(steps, desc=desc, unit='chunk') if desc else steps):
        stop = min(start + chunk, resid.shape[0])
        star_components_carried = shifter.carry(star_components_prepared,
                                                  delta[start:stop])
        star_mean_carried = (
            carried_means(star_mean_prepared, star_mean[1], shifter, delta,
                           start, stop)
            if star_mean_prepared is not None else None)
        for i_it in range(stop - start):
            row_index = start + i_it
            if alpha[row_index]:
                whole = (star_coeffs[row_index]
                         @ star_components_carried[i_it])
                if star_mean_carried is not None:
                    whole = whole + star_mean_carried[i_it]
                resid[row_index] -= alpha[row_index] * velocity_column(
                    whole, velocity_mask)
    return resid


def mstep(residual: np.ndarray, weights: np.ndarray, coeffs: np.ndarray,
          basis: np.ndarray, floor_frac: float = 1e-2, chunk: int = 64,
          desc: Optional[str] = None) -> np.ndarray:
    """One EMPCA eigenvector sweep, in whatever frame the residual lives in.

    `denominator > 0` is not a sufficient guard. With an honest banded
    operator the star-frame weight really does fall to ~1e-15 of nominal
    inside a telluric gap (which is what an exact banded operator says
    there), and dividing by it puts a huge spike in the eigenvector:
    without a floor cond(A) goes from about 6 to some 1e10, and a 1e-8
    floor still leaves max|v|/rms an order of magnitude above the
    input's. The FFT operator does not trip on this only because its
    smearing fills the gaps back in with fictitious weight.

    floor_frac = 1e-2 costs essentially nothing here, because the
    denominator is strongly bimodal: constrained samples sit within a
    factor of ~1.3 of the maximum and only about **0.1%** of samples
    fall below 1% of it, while a floor six decades lower still drops two
    thirds as many. There is no population in between to lose; the
    spikes come entirely from the handful of samples sitting just above
    whatever floor is chosen.

    The floor is a fraction of the **median** of the positive
    denominators, not of their maximum. Over a narrow band those two
    differ by a factor 1.3 and the choice is immaterial. Over a domain
    of an octave they do not: the per-order extraction SNR can vary by a
    factor of about three across it, so the weight alone spans a factor
    of seven before the telluric ramp and the per-column exposure count
    are applied, and a floor set at 1% of the global maximum would
    silently delete legitimately constrained samples at the faint end.
    What the floor has to separate is real data from numerical residue,
    and residue sits at ~1e-15 of nominal; the typical constrained
    weight is the right yardstick for that, the largest one is not.
    """
    basis = basis.copy()
    # NOTE: `residual` is consumed in place. Every caller passes a
    # freshly built temporary, and copying it costs an N x M float64
    # array we cannot spare.
    #
    # IN ROW CHUNKS, both sums. Spelled `(weights * residual).T @ ck`
    # they are one BLAS call and one more (rows, columns) array per
    # component, which on a cube that barely fits is the allocation
    # that ends it. The chunk sums
    # are float64 whatever the arrays are, and they differ from the single call
    # only by the order of the additions, which is last-bit.
    rows = residual.shape[0]
    step = max(1, int(chunk))
    # a bar over the chunks of both passes of every component: on a cube in
    # mapped files this is minutes of reading with nothing else to show
    passes = 2 * basis.shape[0] * len(range(0, rows, step))
    progress = _bar(total=passes, desc=desc, unit='chunk') if desc else None
    for component_it in range(basis.shape[0]):
        component_coeffs = coeffs[:, component_it]
        numerator = np.zeros(residual.shape[1], dtype=np.float64)
        denominator = np.zeros(residual.shape[1], dtype=np.float64)
        for start in range(0, rows, step):
            stop = min(start + step, rows)
            wb = weights[start:stop]
            numerator += ((wb * residual[start:stop]).T
                          @ component_coeffs[start:stop])
            denominator += wb.T @ (component_coeffs[start:stop] ** 2)
            if progress is not None:
                progress.update()
        positive = denominator[denominator > 0]
        scale = float(np.median(positive)) if positive.size else 0.0
        floor = floor_frac * scale
        with np.errstate(invalid='ignore', divide='ignore'):
            vec = np.where(denominator > floor,
                           numerator / np.maximum(denominator, floor), 0.0)
        norm = np.linalg.norm(vec)
        if norm > 1e-12:
            basis[component_it] = vec / norm
        # the deflation, in chunks too
        for start in range(0, rows, step):
            stop = min(start + step, rows)
            residual[start:stop] -= np.outer(
                component_coeffs[start:stop], basis[component_it])
            if progress is not None:
                progress.update()
    if progress is not None:
        progress.close()
    for i_it in range(basis.shape[0]):          # modified Gram-Schmidt
        for j_it in range(i_it):
            basis[i_it] -= np.dot(basis[i_it], basis[j_it]) * basis[j_it]
        basis[i_it] /= np.linalg.norm(basis[i_it])
    return basis


def update_star(data: np.ndarray, weights: np.ndarray,
                 star_components: np.ndarray,
                 observer_components: np.ndarray,
                 star_coeffs: np.ndarray, earth_coeffs: np.ndarray,
                 shifter: Any, delta: np.ndarray, chunk: int,
                 alpha: Optional[np.ndarray] = None,
                 velocity_mask: Optional[np.ndarray] = None,
                 star_mean: Optional[Tuple[np.ndarray,
                                            np.ndarray]] = None,
                 star_fwhm: Optional[float] = None,
                 work: Optional[np.ndarray] = None) -> np.ndarray:
    """Step 3: deflate the Earth model, carry the weighted residual home.

    The normal equation wants sum_n c^2 S_n^T W_n S_n; we use its
    diagonal. With a banded operator that matrix has bandwidth 2a and
    the diagonal is a fair approximation to it; with the FFT it is dense
    and the diagonal is not. With the Lanczos operator the diagonal is
    computed exactly by `diag_normal` rather than approximated by a
    shifted weight map, and needs no clipping.

    With `star_fwhm`, one resolution element in samples, every updated
    vector is smoothed to it by LBL's template filter and made
    orthonormal again: the star has nothing finer (pca2d.resolution).
    update_earth has no such step, since an observer component may
    carry pixel-level detector structure.
    """
    # built in place: `data - b @ Q`, then `w * that`, then the adjoint.
    # Spelled the obvious way this holds four N x M float64 arrays at
    # once. `work` is the fit's one scratch array of that shape, in
    # memory or mapped onto a file: without it, every sweep allocates
    # another one.
    resid = np.empty_like(data, dtype=np.float64) if work is None else work
    np.matmul(earth_coeffs, observer_components, out=resid)
    resid *= -1.0
    resid += data
    shift_desc = ('star basis, taking the shift out'
                  if alpha is not None and np.any(alpha) else None)
    deflate_velocity(resid, star_components, star_coeffs, alpha, shifter,
                      delta, chunk,
                      desc=shift_desc, velocity_mask=velocity_mask,
                      star_mean=star_mean)
    if getattr(shifter, 'spline', False):
        # the star as one B-spline (--star-basis spline): the same residual,
        # and the exact solution of the banded normal equations in place of
        # their diagonal
        from .splinestar import solve_components
        star_components_new = solve_components(resid, weights, star_coeffs,
                                                 delta, shifter.pad)
        if star_fwhm:
            from .resolution import smooth_rows
            star_components_new = smooth_rows(star_components_new, star_fwhm)
        return star_components_new
    # the grid star basis works on whole arrays: clipped weights stored
    # sparsely (ClippedWeights) are assembled for it
    weights = np.asarray(weights)
    resid *= weights
    resid_star = shifter.adjoint(resid, delta,
                                 desc='star basis, carrying home')
    del resid
    w_star = shifter.diag_normal(weights, delta,
                                 desc='star basis, normal diagonal')
    with np.errstate(invalid='ignore', divide='ignore'):
        resid_star /= np.where(w_star > 1e-12, w_star, 1.0)
    resid_star[w_star <= 1e-12] = 0.0
    star_components_new = mstep(resid_star, w_star, star_coeffs,
                  star_components, chunk=chunk,
                  desc='star basis, eigenvectors')
    if star_fwhm:
        from .resolution import smooth_rows
        star_components_new = smooth_rows(star_components_new, star_fwhm)
    return star_components_new


def update_earth(data: np.ndarray, weights: np.ndarray,
                  star_components: np.ndarray,
                  observer_components: np.ndarray,
                  star_coeffs: np.ndarray, earth_coeffs: np.ndarray,
                  shifter: Any, delta: np.ndarray, chunk: int,
                  alpha: Optional[np.ndarray] = None,
                  velocity_mask: Optional[np.ndarray] = None,
                  star_mean: Optional[Tuple[np.ndarray,
                                             np.ndarray]] = None,
                  work: Optional[np.ndarray] = None) -> np.ndarray:
    """Step 2: deflate the star model, shift included. No shifting of weights.

    `alpha` is what keeps the velocity out of Q: the residual this hands
    to the basis update no longer contains the star's shift, so there is
    nothing of that shape left for an observer component to describe.
    """
    model = star_model(star_components, star_coeffs, shifter, delta,
                        data.shape[0], data.shape[1],
                        chunk,
                        desc='observer basis, carrying the star out',
                        alpha=alpha, velocity_mask=velocity_mask,
                        star_mean=star_mean, out=work)
    model *= -1.0
    model += data                       # in place: data - model
    return mstep(model, weights, earth_coeffs, observer_components,
                 chunk=chunk,
                 desc='observer basis, eigenvectors')


# --------------------------------------------------------------------------
#: how much of one column block to hold while the weights are built. 256 MB is
#: small beside any cube this reads and large enough that the loop is not the
#: cost: the whole point is that sigma and trans are never resident.
_LOAD_BLOCK_BYTES = 256 * 1024 * 1024


#: THE PER-PIXEL THRESHOLD, IN SNR. A pixel whose noise is below this ratio
#: brings nothing to the fit; above it, it counts by its weight 1/sigma^2,
#: and the bottom of a deep line therefore stays in. 5 is low on purpose: the
#: aim is to set aside the dead pixel, not to sort by brightness. A DEPTH
#: threshold instead (weights.ln_clip_low) removes the bottom of every deep
#: line, where the velocity information is: it leaves a large share of NaN in
#: the corrected spectra and can cost LBL a sizeable fraction of its lines.
DEFAULT_MIN_PIXEL_SNR = 5.0


#: the transmission at which the telluric ramp of the weights reaches zero
DEFAULT_RAMP_ZERO = 0.5


def weight_settings(config: Optional[Dict] = None) -> Dict[str, Any]:
    """load_cube's settings of the weights, from a configuration's `weights`
    section: weights.min_pixel_snr, weights.ln_clip_low (read when the first
    is null) and weights.telluric_ramp_zero. Without one, the defaults."""
    weights = (config or {}).get('weights') or {}
    return dict(min_pixel_snr=weights.get('min_pixel_snr',
                                          DEFAULT_MIN_PIXEL_SNR),
                ln_clip_low=weights.get('ln_clip_low'),
                ramp_zero=float(weights.get('telluric_ramp_zero',
                                            DEFAULT_RAMP_ZERO)))


def fit_weight_settings(fit: Union[str, os.PathLike, Any]) -> Dict[str, Any]:
    """The settings of the weights a fit was made with, from its fit.npz (a
    path or what np.load gave), for every later reader of its cube to weigh
    the samples as the fit did. A fit that does not record them was made
    with the defaults, and one without a noise model (pca2d.noise) with the
    photon sigma alone."""
    if isinstance(fit, (str, os.PathLike)):
        if not os.path.exists(fit):
            return weight_settings()
        fit = np.load(fit)
    files = list(getattr(fit, 'files', None) or [])

    def stored(name: str,
               default: Optional[float]) -> Optional[float]:
        if name not in files:
            return default
        value = float(np.asarray(fit[name]))
        return None if not np.isfinite(value) else value
    from .noise import from_fit
    out = dict(min_pixel_snr=stored('min_pixel_snr', DEFAULT_MIN_PIXEL_SNR),
               ln_clip_low=stored('ln_clip_low', None),
               ramp_zero=stored('ramp_zero', DEFAULT_RAMP_ZERO))
    # the noise model the fit measured on its residuals, when it did
    model = from_fit(fit)
    if model is not None:
        out['noise_model'] = model
    return out


def read_cube_files(path: str, dtype: Any = np.float64,
                     columns: Optional[np.ndarray] = None,
                     lazy: bool = False,
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                Optional[np.ndarray], Table]:
    """Read a cached cube, in either of the two formats `cube.py` has written.

    The cache is a directory holding `grid.npy`, `data.npy`, `sigma.npy`, an
    optional `trans.npy` and `meta.fits`: a full-domain t.fits cube is several
    GB, and `savez_compressed` on that would spend minutes in zlib for a
    payload that is float32 noise and does not compress. A cube saved as a
    single compressed `.npz`, the other format, is read as well.
    """
    # With `columns`, only those grid columns are read, through a memory map:
    # a figure of one window then reads its few thousand columns rather than
    # the whole cube, 79 MB for the eight windows of a campaign against 4.4 GB.
    # `lazy` keeps sigma and trans as memory maps for a caller that reads them
    # in blocks; the data is materialised either way, since the fit works in it
    mmap = 'r' if (columns is not None or lazy) else None
    if os.path.isdir(path):
        def _load(name: str,
                  required: bool = True) -> Optional[np.ndarray]:
            full = os.path.join(path, name)
            if os.path.exists(full):
                return np.load(full, mmap_mode=mmap)
            if required:
                raise FileNotFoundError(f"{path} has no {name}")
            return None
        grid = _load('grid.npy')
        data = _load('data.npy')
        sigma = _load('sigma.npy')
        trans = _load('trans.npy', required=False)
        meta = Table.read(os.path.join(path, 'meta.fits'))
    else:
        blob = np.load(path, allow_pickle=True)
        grid = blob['grid']
        data = blob['data']
        sigma = blob['sigma']
        trans = blob['trans'] if 'trans' in blob.files else None
        meta = Table(blob['meta'])
    if columns is not None:
        columns = np.asarray(columns)
        grid = np.asarray(grid)[columns]
        data, sigma = data[:, columns], sigma[:, columns]
        if trans is not None:
            trans = trans[:, columns]
    grid = np.asarray(grid)
    data = np.asarray(data, dtype=dtype)
    if not lazy:
        sigma = np.asarray(sigma, dtype=dtype)
        if trans is not None:
            trans = np.asarray(trans, dtype=dtype)
    return grid, data, sigma, trans, meta


def cube_grid_size(path: str) -> int:
    """Columns of a cached cube's grid, without reading anything else."""
    if os.path.isdir(path):
        grid_path = os.path.join(path, 'grid.npy')
        return int(np.load(grid_path, mmap_mode='r').shape[0])
    return int(np.load(path, allow_pickle=True)['grid'].shape[0])


def cube_grid(path: str) -> np.ndarray:
    """A cached cube's wavelength grid, and nothing else from it."""
    if os.path.isdir(path):
        return np.load(os.path.join(path, 'grid.npy'))
    return np.asarray(np.load(path, allow_pickle=True)['grid'])


def group_names(n_groups: int) -> List[str]:
    """A name per star-spectrum group, unique and readable.

    One object has two, the even orders and the odd ones. A joint fit of
    several objects has two per object, labelled 2 * index + parity
    (pca2d.joint), and they all need a column of their own: naming them all
    "all" would write one mean and drop the rest, or have the file refused
    outright for using a name twice.
    """
    if n_groups <= 1:
        return ['all']
    if n_groups == 2:
        return list(PARITY_NAMES)
    return [f"g{i_it // 2}_{PARITY_NAMES[i_it % 2]}"
            for i_it in range(n_groups)]


def row_parity(meta: Table, n_rows: int) -> np.ndarray:
    """Which half of the echellogram each cube row came from.

    A t.fits cube carries two rows per exposure, the even orders and the odd
    ones. An s1d cube, or any cube without a `parity` column, has one row per
    exposure; those get a single group, so everything downstream can be
    written once.
    """
    if 'parity' in getattr(meta, 'colnames', []):
        return np.asarray(meta['parity'], dtype=int)
    return np.zeros(n_rows, dtype=int)


def row_exposure(meta: Table, n_rows: int) -> np.ndarray:
    """Which original exposure each cube row came from.

    The two parity rows of a t.fits exposure share this id, which is what ties
    them together in the coefficient solve. Without an `exposure` column every
    row is its own exposure and the tie is a no-op.
    """
    if 'exposure' in getattr(meta, 'colnames', []):
        return np.asarray(meta['exposure'], dtype=int)
    return np.arange(n_rows, dtype=int)


def parity_means(data: np.ndarray, weights: np.ndarray,
                  parity: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted mean spectrum per parity, one row per group, in the cube frame.

    Not a refinement: with a t.fits cube a single global mean leaves a
    static even-minus-odd offset in the residual, which is the order
    overlaps not being at the same resolution, and it is the largest
    coherent structure in the cube, and left in it takes the whole of
    the first component. It is fixed in the instrument frame, so the
    observer-frame mean is exactly where it belongs and removing it per
    parity kills it outright.
    """
    groups = np.unique(parity)
    means = np.zeros((groups.size, data.shape[1]))
    for index, value in enumerate(groups):
        # one row at a time, in numpy's order and dtype, so that the sums are
        # sum(axis=0)'s to the bit without three copies of half the cube
        total, weighted = column_sums(
            [(lambda row: weights[row], data.shape[0]),
             (lambda row: weights[row] * data[row], data.shape[0])],
            rows=np.flatnonzero(parity == value))
        with np.errstate(invalid='ignore', divide='ignore'):
            means[index] = np.where(
                total > 0, weighted / np.where(total > 0, total, 1.0), 0.0)
    return means, groups


def fit_means(blob: Any, meta: Table, n_rows: int,
              n_pixels: int) -> Tuple[np.ndarray, np.ndarray]:
    """The mean spectrum a saved fit removed, as (means, group_per_row).

    `means[group]` is what was subtracted from each cube row. A fit.npz
    stores one mean per order parity and the parity of every row; a
    file with a single `mean` instead is read back as one group so the
    caller needs no special case.
    """
    files = list(getattr(blob, 'files', []))
    if 'means' in files:
        means = np.atleast_2d(blob['means'])
        parity = (np.asarray(blob['parity'], dtype=int)
                  if 'parity' in files else None)
        if parity is None or parity.size != n_rows:
            # the fit and this cube disagree on which rows survived the
            # SNR cut; the parity of a row is a property of the cube,
            # so take it from there
            parity = row_parity(meta, n_rows)
        groups = np.unique(parity)
        if groups.size != means.shape[0]:
            raise SystemExit(
                f"the fit removed {means.shape[0]} mean spectra but this"
                f" cube has {groups.size} order parities: mismatched runs")
        return means, np.searchsorted(groups, parity)
    mean = blob['mean'] if 'mean' in files else np.zeros(n_pixels)
    return np.atleast_2d(mean), np.zeros(n_rows, dtype=int)


def fit_templates(blob: Any, meta: Table, n_rows: int,
                   n_pixels: int) -> Tuple[np.ndarray, np.ndarray]:
    """The star-frame means a saved fit holds, as (templates, group_per_row).

    One per parity from a --mean iterate fit (`templates`); from any other fit
    the single `template`, zero unless its one-shot median was used, as one
    group, so a caller needs no special case.
    """
    files = list(getattr(blob, 'files', []))
    if 'templates' in files:
        templates = np.atleast_2d(blob['templates'])
        parity = (np.asarray(blob['parity'], dtype=int)
                  if 'parity' in files else None)
        if parity is None or parity.size != n_rows:
            parity = row_parity(meta, n_rows)
        return templates, np.searchsorted(np.unique(parity), parity)
    template = blob['template'] if 'template' in files else np.zeros(n_pixels)
    return np.atleast_2d(template), np.zeros(n_rows, dtype=int)


def mean_rows(means: np.ndarray, group: np.ndarray,
               n_rows: int) -> np.ndarray:
    """`means[group]` as a broadcast view when there is only one group.

    With a single mean this is a zero-copy view; fancy-indexing it instead
    would allocate a full (N, M) array, which on a cube of several hundred
    rows by a hundred thousand columns is hundreds of MB of pure waste.
    """
    if means.shape[0] == 1:
        return np.broadcast_to(means[0], (n_rows, means.shape[1]))
    return means[group]


def subtract_means(data: np.ndarray, means: np.ndarray,
                    group: np.ndarray) -> np.ndarray:
    """data -= means[group], in place and without an (N, M) temporary."""
    if not np.any(means):              # x - 0 is x: a pass over the cube saved
        return data
    if means.shape[0] == 1:
        data -= means[0][None, :]
        return data
    # a block of rows at a time: data[rows] on a mask is a copy of the rows,
    # half the cube at once, written back afterwards
    group = np.asarray(group)
    step = _row_step(data.shape[1])
    for start in range(0, data.shape[0], step):
        stop = min(start + step, data.shape[0])
        block = data[start:stop]
        here = group[start:stop]
        for group_value in np.unique(here):
            rows = here == group_value
            block[rows] -= means[group_value][None, :]
    return data


def carried_means(prepared: np.ndarray, group: np.ndarray, shifter: Any,
                   delta: np.ndarray, start: int, stop: int) -> np.ndarray:
    """S_n T_g for rows start..stop, each row carrying the mean of its parity.

    `prepared` is shifter.prepare(T) for the (groups, samples) array T, so a
    caller looping over chunks prepares it once.
    """
    out = shifter.carry(prepared, delta[start:stop])        # (rows, groups, M)
    return out[np.arange(stop - start), np.asarray(group)[start:stop]]


def subtract_carried(data: np.ndarray, star_mean: np.ndarray,
                      group: np.ndarray, shifter: Any, delta: np.ndarray,
                      chunk: int, weights: Optional[np.ndarray] = None,
                      desc: Optional[str] = None) -> np.ndarray:
    """data -= S_n T_g, a chunk of rows at a time; zero again where w <= 0."""
    star_mean_prepared = shifter.prepare(np.atleast_2d(star_mean))
    starts = range(0, data.shape[0], chunk)
    for start in (_bar(starts, desc=desc, unit='chunk') if desc else starts):
        stop = min(start + chunk, data.shape[0])
        data[start:stop] -= carried_means(star_mean_prepared, group, shifter,
                                           delta, start, stop)
        if weights is not None:
            data[start:stop][weights[start:stop] <= 0] = 0.0
    return data


#: alternations of the two means, before any component exists
MEAN_INIT_ROUNDS = 3
#: alternations of the two means per sweep, on that sweep's residual
MEAN_SWEEP_ROUNDS = 1
#: what the star-frame step divides by: "diag", the diagonal of
#: sum_n S_n^T W_n S_n as update_star uses it, or "lumped", its row sums,
#: sum_n S_n^T w_n, exact for a smooth feature and smaller than any step that
#: could overshoot for a sharp one
MEAN_STAR_NORMAL = 'diag'
#: where the means start. "template": the star-frame median of each parity
#: first and the observer mean of what it leaves, component zero of each block
#: as it has to be; "zero": the observer mean alone. On a synthetic cube whose
#: star and tellurics are known: from "template" chi2 descends at every sweep,
#: each frame's mean correlates 1.00 with its truth, the smeared star stays out
#: of the observer mean (-0.07) and the observer component follows the
#: telluric depth (-1.00). From "zero" the fit turns over after one sweep, the
#: observer component follows the BERV (+0.97) and the smeared star is still in
#: the observer mean (+0.22): the observer block has taken the star smeared
#: over the BERV, and the star block spends itself undoing it (see
#: star_frame_template). "diag" against "lumped", and one against three rounds
#: per sweep, change nothing from "template".
MEAN_INIT = 'template'


def update_means(data: np.ndarray, weights: np.ndarray,
                  star_mean: np.ndarray, observer_mean: np.ndarray,
                  group: np.ndarray, shifter: Any, delta: np.ndarray,
                  chunk: int, resid: Optional[np.ndarray] = None,
                  desc: Optional[str] = None,
                  ) -> Tuple[float, float]:
    """One step of the two per-parity means: T in the star's frame, O in the
    observer's, each from the residual of everything else.

    `data` holds the cube minus S_n T_g minus O_g and is updated in place, as
    T and O are. `resid` is the residual of the components, data minus their
    model, and is consumed; None means nothing else is in the model yet and the
    residual is the data itself.

    The observer mean first, then the star mean on what the new observer mean
    left: block coordinate descent, each step the weighted least-squares one
    given the rest, up to the same diagonal of sum_n S_n^T W_n S_n that
    update_star uses in the star's frame. Re-estimated at every sweep,
    which is what stops the frames trading static content: a star
    smeared over the BERV that sits in the observer mean shows up in
    the residual as soon as the star-frame mean holds the star, and the
    next observer step takes it back out. One mean per parity in both
    frames, never shared: the even and the odd orders see the same star
    and the same sky at different resolutions, more so on some
    instruments than on others, and a shared mean would hand that
    difference to whichever block could reach it.

    Returns the rms of the two steps, which is how convergence is judged.
    """
    same = resid is None
    if same:
        resid = data
    group = np.asarray(group)
    n_groups, n_rows = star_mean.shape[0], data.shape[0]
    # ---- observer frame: a weighted mean per parity, column by column
    num = np.zeros_like(observer_mean)
    tot = np.zeros_like(observer_mean)
    for start in range(0, n_rows, chunk):
        stop = min(start + chunk, n_rows)
        weight_chunk = np.asarray(weights[start:stop], dtype=np.float64)
        weighted_residual_chunk = weight_chunk * resid[start:stop]
        for group_index in range(n_groups):
            sel = group[start:stop] == group_index
            if sel.any():
                num[group_index] += weighted_residual_chunk[sel].sum(axis=0)
                tot[group_index] += weight_chunk[sel].sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        step_o = np.where(tot > 0, num / np.where(tot > 0, tot, 1.0), 0.0)
    # ---- star frame, on what that left: the weighted residual carried home
    # with the adjoint, over the exact diagonal of the normal matrix
    num = np.zeros_like(star_mean)
    den = np.zeros_like(star_mean)
    steps = range(0, n_rows, chunk)
    for start in (_bar(steps, desc=desc, unit='chunk') if desc else steps):
        stop = min(start + chunk, n_rows)
        rows_g = group[start:stop]
        data[start:stop] -= step_o[rows_g]
        if not same:
            resid[start:stop] -= step_o[rows_g]
        weight_chunk = np.asarray(weights[start:stop], dtype=np.float64)
        home = shifter.adjoint(weight_chunk * resid[start:stop],
                                delta[start:stop])
        if MEAN_STAR_NORMAL == 'lumped':
            norm = np.maximum(
                shifter.adjoint(weight_chunk, delta[start:stop]), 0.0)
        else:
            norm = shifter.diag_normal(weight_chunk, delta[start:stop])
        for group_index in range(n_groups):
            sel = rows_g == group_index
            if sel.any():
                num[group_index] += home[sel].sum(axis=0)
                den[group_index] += norm[sel].sum(axis=0)
    step_t = np.zeros_like(star_mean)
    for group_index in range(n_groups):
        positive = den[group_index][den[group_index] > 0]
        # mstep's floor, for mstep's reason: inside a telluric gap the
        # star-frame weight is numerical residue, and dividing by it is
        # a spike
        floor = 1e-2 * float(np.median(positive)) if positive.size else 0.0
        with np.errstate(invalid='ignore', divide='ignore'):
            step_t[group_index] = np.where(
                den[group_index] > floor,
                num[group_index] / np.maximum(den[group_index], floor),
                0.0)
    subtract_carried(data, step_t, group, shifter, delta, chunk,
                      weights=weights)
    if not same:
        # so that another round can start from this one's residual
        subtract_carried(resid, step_t, group, shifter, delta, chunk)
    observer_mean += step_o
    star_mean += step_t
    return (float(np.sqrt(np.mean(step_t ** 2))),
            float(np.sqrt(np.mean(step_o ** 2))))


def center_blocks(data: np.ndarray, star_coeffs: np.ndarray,
                   earth_coeffs: np.ndarray,
                   star_components: np.ndarray,
                   observer_components: np.ndarray,
                   star_mean: np.ndarray, observer_mean: np.ndarray,
                   group: np.ndarray, shifter: Any, delta: np.ndarray,
                   chunk: int, rows: np.ndarray,
                   weights: Optional[np.ndarray] = None,
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Move the components' average into the means. Returns the centred
    star_coeffs, earth_coeffs.

    Exact: the model does not change, only which block holds what. It is what
    gives the means' re-estimation its grip. A component with a non-zero
    average carries static content, and a static pattern in a component can
    cancel a wrong assignment between the two means before the residual ever
    shows it. Centred, static content has nowhere to live but the means.

    One average over every good row, added to every parity's mean alike, not
    one per parity: the two parity rows of an exposure share one coefficient
    set (joint_coeffs, `exposure`), and per-parity averages would untie them.
    """
    if not np.any(rows):
        return star_coeffs, earth_coeffs
    star_coeffs_mean = star_coeffs[rows].mean(axis=0)
    earth_coeffs_mean = earth_coeffs[rows].mean(axis=0)
    star_part = star_coeffs_mean @ star_components
    obs_part = earth_coeffs_mean @ observer_components
    star_mean += star_part[None, :]
    observer_mean += obs_part[None, :]
    data -= obs_part[None, :]
    subtract_carried(data, star_part, np.zeros(data.shape[0], dtype=int),
                      shifter, delta, chunk, weights=weights)
    return star_coeffs - star_coeffs_mean, earth_coeffs - earth_coeffs_mean


def restore_means(data: np.ndarray, star_mean: np.ndarray,
                   observer_mean: np.ndarray, star_mean_to: np.ndarray,
                   observer_mean_to: np.ndarray, group: np.ndarray,
                   shifter: Any, delta: np.ndarray, chunk: int,
                   weights: Optional[np.ndarray] = None) -> None:
    """Put the means back to an earlier state, the data following them."""
    group = np.asarray(group)
    back_observer = observer_mean - observer_mean_to
    for start in range(0, data.shape[0], chunk):
        stop = min(start + chunk, data.shape[0])
        data[start:stop] += back_observer[group[start:stop]]
    subtract_carried(data, star_mean_to - star_mean, group, shifter, delta,
                      chunk, weights=weights)
    star_mean[:] = star_mean_to
    observer_mean[:] = observer_mean_to


def _per_row(meta: Table) -> Optional[np.ndarray]:
    """meta's n_exposures, or None when the rows are single exposures.

    A cube with no such column, and one that was not stacked and has it all
    ones, both mean "the rows ARE exposures".
    """
    names = (getattr(meta, 'colnames', None)
             or getattr(meta, 'files', None) or [])
    if 'n_exposures' not in names:
        return None
    per_row = np.asarray(meta['n_exposures'], dtype=float)
    return per_row if np.nanmax(per_row) > 1 else None


def count_exposures(meta: Union[Table, Dict],
                     rows: Optional[np.ndarray] = None) -> int:
    """How many distinct exposures a set of rows belongs to.

    A t.fits cube has one row per order parity, so two rows per
    exposure, and a count of rows is not a count of spectra. Every
    message that tells a person how many were dropped, rejected or kept
    goes through here, so the number in the log is the number of
    exposures, which is what they will go and count, with the row count
    beside it.
    """
    names = np.asarray(meta['filename'])
    if rows is not None:
        names = names[np.asarray(rows)]
    return len({str(name).strip() for name in names})


def exposures_label(names: Optional[np.ndarray], keep: np.ndarray,
                     per_row: Optional[np.ndarray] = None,
                     unit: str = 'nights') -> str:
    """'316 exposures' for the rows `keep` selects, counted as exposures.

    What a figure says about how many points went into it. keep.sum() would
    count rows, which on a t.fits cube is twice the exposures, two rows each,
    and a reader rightly asks where the other half of the data came from.
    Without file names only rows can be counted, and the label says rows.

    On a nightly-stacked cube a "file name" is a NIGHT, not an exposure, and
    calling the nights exposures invites exactly the reading it is meant to
    prevent: a campaign of a few thousand spectra coadded into a few hundred
    nights would look like it had thrown most of its data away. `per_row`
    is meta's n_exposures; when it says the rows hold more spectra than there
    are rows, the label says so, in the words the sequence figures already use.
    """
    keep = np.asarray(keep, dtype=bool)
    if names is None:
        return f"{int(keep.sum())} rows"
    count = count_exposures({'filename': np.asarray(names)}, keep)
    if per_row is None:
        return f"{count} exposures"
    per_row = np.asarray(per_row, dtype=float)
    # one row per (night, parity): summing n_exposures over the kept
    # rows would count every night twice, so collapse to one entry per
    # distinct name first
    seen, spectra = set(), 0.0
    for name, row_count, take in zip(np.asarray(names), per_row, keep):
        key = str(name).strip()
        if take and key not in seen:
            seen.add(key)
            spectra += row_count
    if not np.isfinite(spectra) or spectra <= count:
        return f"{count} exposures"
    return f"{count} {unit} of {int(round(spectra))} spectra"


def cube_shape(path: str) -> Tuple[int, int]:
    """(rows, columns) of a cached cube, read from the array header alone.

    The first thing the fit opens, so it is where a cube that is not there is
    said in words. cli.check_cubes looks for one before any stage announces
    itself and puts the cube stage back when it is gone, but this module is
    also run on its own with --cube, and then nothing has looked: a cache
    emptied between two runs would otherwise arrive here as a bare
    FileNotFoundError out of np.load, three frames deep.
    """
    missing = None
    if os.path.isdir(path):
        data = os.path.join(path, 'data.npy')
        if not os.path.exists(data):
            missing = f"the cube directory {path} holds no data.npy"
        else:
            shape = np.load(data, mmap_mode='r').shape
            return int(shape[0]), int(shape[1])
    elif not os.path.exists(path):
        missing = f"there is no cube at {path}"
    if missing:
        raise SystemExit(
            f"{missing}. That is the cube stage's output, and it is gone or"
            ' was never built. Run this configuration with the cube stage'
            ' as well: tick `cube` among the stages in the window, or'
            ' pass --stages cube,fit on the command line. It reads'
            ' every spectrum once and takes a few minutes.')
    with np.load(path, allow_pickle=True) as handle:
        shape = handle['data'].shape
    return int(shape[0]), int(shape[1])


def memory_needed(rows: int, columns: int, dtype: Any,
                   margin: float = 1.05) -> float:
    """GB a fit peaks at, and WHERE that peak is.

    Two arrays of (rows, columns) live from the read to the end: the
    data and the weights, at the storage dtype. On top of them, each
    sweep allocates ONE full float64 array of the same shape and frees
    it again: `b @ Q` in
    update_star, the carried star model in update_earth. The bases are
    float64, so those temporaries are float64 whatever the cube is stored as,
    and they are the reason a float32 cube still costs 16 bytes a sample.

    Checked against a fit's measured peak: the read alone takes about half of
    this count, and the sweeps bring the resident memory to within a few
    percent of it.

    NOT counted: the model is carried in chunks of rows (`chunk`, hundreds of
    MB) and the bases are (K, columns), tens of MB.

    That count is what the fit actually holds, and it stays so only because
    nothing else of that shape is: the weights are never copied, the gap
    guard works on them in place, the clip stores only the samples it changed
    (ClippedWeights), and the star spectra, the medians and the means are
    taken a block at a time. One more copy of a (rows, columns) array beside
    a fit that went to mapped files would put it back in swap.
    """
    item = np.dtype(dtype).itemsize
    return rows * columns * (2 * item + 8) * float(margin) / 1e9


def spill_dir(rows: int, columns: int, dtype: Any, cube: str, outdir: str,
              fraction: Optional[float] = None) -> Optional[str]:
    """Where the fit's big arrays go: None for memory, a folder for a file.

    Half of the machine, never more, and the arithmetic does not change
    either way: the same numbers in the same order, either in memory or
    on a mapped file the kernel pages. A run that does not fit would
    otherwise be killed with exit -9 and nothing said; this way it
    runs, more slowly, and says why.
    """
    from .machine import DEFAULT_FRACTION, describe

    need = memory_needed(rows, columns, dtype)
    total, budget = describe(
        DEFAULT_FRACTION if fraction is None else fraction)
    where = os.path.join(os.path.dirname(os.path.abspath(cube)), 'spill')
    sweep_spill(where)
    if total is None:
        log(f"this fit needs about {need:.1f} GB; the machine's memory"
            ' could not be read, so it is kept in memory and nothing is'
            ' checked', 'warn')
        return None
    if need <= budget:
        log(f"memory: this fit needs about {need:.1f} GB of the"
            f" {budget:.1f} GB allowed (half of this machine's"
            f" {total:.1f} GB), so it is held in memory", 'value')
        return None
    log(f"memory: this fit needs about {need:.1f} GB and may use"
        f" {budget:.1f}, half of this machine's {total:.1f} GB. Its"
        f" arrays go to a mapped file in {where} instead, and the kernel"
        ' pages them: the same arithmetic, slower, and it finishes.',
        'warn')
    log('  (the ways to make it FIT in memory, cheapest first: coadd'
        ' nights (input.nightly_stack: true), narrow the domain, fit'
        ' fewer objects at once, or store the cube as float32)', 'info')
    return where


def check_memory(rows: int, columns: int, dtype: Any,
                  fraction: Optional[float] = None) -> float:
    """Refuse a fit that cannot fit, BEFORE it has read anything.

    The alternative is a joint cube of many objects, more arrays than the
    machine has memory, half an hour of cube and ten minutes of preparation,
    and then exit -9 from the kernel with nothing said. A number and a list
    of ways out cost a second.
    """
    from .machine import DEFAULT_FRACTION, describe

    need = memory_needed(rows, columns, dtype)
    total, budget = describe(
        DEFAULT_FRACTION if fraction is None else fraction)
    if total is None:
        log(f"this fit needs about {need:.1f} GB; the machine's memory"
            ' could not be read, so nothing is checked against it',
            'warn')
        return need
    log(f"memory: this fit peaks at about {need:.1f} GB while the cube is"
        f" read, of {budget:.1f} GB allowed (half of the machine's"
        f" {total:.1f} GB)", 'value')
    if need > budget:
        raise MemoryError(
            f"this fit peaks at about {need:.1f} GB and may use"
            f" {budget:.1f}, half of this machine's {total:.1f} GB. Its"
            f" arrays are {rows} rows x {columns} columns.\n"
            'Ways out, cheapest first: coadd nights (input.nightly_stack:'
            ' true), narrow the domain (domain.wave_min/wave_max), fit fewer'
            ' objects at once, or drop the storage to float32'
            ' (twoframe.dtype) if it is not already.')
    return need


#: the cubes whose SNR cut was said already, in this process (load_cube)
_SNR_CUT_SAID = set()


def load_cube(path: str, ln_clip_low: Optional[float] = None,
              ramp_zero: float = DEFAULT_RAMP_ZERO,
              min_snr_frac: float = 0.5,
              dtype: Any = np.float64,
              columns: Optional[np.ndarray] = None,
              spill: Optional[str] = None,
              min_pixel_snr: Optional[float] = DEFAULT_MIN_PIXEL_SNR,
              with_sigma: bool = False,
              with_trans: bool = False, noise_model: Any = None,
              weights_only: bool = False) -> Tuple[Any, ...]:
    """The observer-frame cube plus the weights, condensed from cube.py.

    `min_snr_frac` drops spectra whose band SNR is below that fraction
    of the median. The pipeline's `quality.min_snr` is an *absolute*
    floor, which only catches outright extraction failures; this is the
    relative cut. A spectrum at a third of the usual SNR is not wrong,
    it is just nine times less
    informative, and the weights already know that -- but it still gets a full
    vote in the median template and contributes a row of mostly-noise
    coefficients, so it is cheaper to drop it than to carry it.

    `min_pixel_snr` is the per-PIXEL threshold, in SNR. The alternative, a
    DEPTH threshold (`ln_clip_low`, which acts only with
    `min_pixel_snr=None`), kills every pixel below exp(ln_clip_low) of the
    continuum: at -0.5, 0.607, hence the bottom of every line deeper than
    39%, that is the place richest in velocity content.

    `with_sigma` returns the photon sigma of every sample too (NaN where the
    weight is zero), fifth: (grid, data, weights, meta, sigma). The weights
    carry the telluric ramp as well; what is noise alone is the sigma.
    `with_trans` (with `with_sigma`) returns the telluric transmission of
    every sample too, sixth, None for a cube that has none.

    `noise_model` (pca2d.noise.NoiseModel, the one a fit measured on its
    residuals and saved in fit.npz) weighs each sample by the inverse of its
    modelled variance, alpha sigma^2 + gamma + beta sigma^4, rather than of
    the photon sigma^2; the cut on the pixel SNR stays on the photon sigma,
    so that the same samples are masked. `weights_only` builds the weights
    alone and returns (grid, None, weights, meta), the data not copied.
    """
    grid, data, sigma, trans, meta = read_cube_files(
        path, dtype, columns, lazy=True)
    rows = None                         # which rows survive the relative cut

    if min_snr_frac:
        snr = np.asarray(meta['snr_band'], dtype=float)
        # PER OBJECT. The cut is relative by design: it drops the bad
        # nights OF A CAMPAIGN, a spectrum at a third of that
        # campaign's usual SNR. Taken over a joint cube it becomes
        # "below half the BRIGHTEST stars' median" and punishes the
        # faintest star for the others' brightness: it would lose a
        # large part of its rows where its own threshold drops a few.
        objects = (np.asarray([str(value) for value in meta['object']])
                   if 'object' in getattr(meta, 'colnames', [])
                   else np.zeros(len(snr), dtype=int))
        keep = np.isfinite(snr)
        thresholds = {}
        for name in np.unique(objects):
            here = objects == name
            thresholds[name] = float(min_snr_frac * np.nanmedian(snr[here]))
            keep &= ~here | (snr >= thresholds[name])
        if not keep.all():
            # said once per cube: the fit, the figures, the masks and the
            #   correction each read the cube again, and each read makes the
            #   same cut and would say it again
            said = (os.path.abspath(str(path)), float(min_snr_frac))
            if said not in _SNR_CUT_SAID:
                _SNR_CUT_SAID.add(said)
                shown = ', '.join(f"{value:.1f}"
                                  for value in thresholds.values())
                log(f"dropping {count_exposures(meta, ~keep)} exposures with"
                    f" band SNR below {100 * min_snr_frac:.0f}% of the"
                    f" median of their own object ({shown}):"
                    f" {count_exposures(meta, keep)} of"
                    f" {count_exposures(meta)} exposures left")
            rows = np.flatnonzero(keep)
            meta = meta[keep]

    # ONE PASS, IN COLUMN BLOCKS, and neither sigma nor the transmission ever
    # resident. Read whole, a cube costs four arrays of its own size at the
    # peak (data, sigma, transmission, weights), and that peak is what a kernel
    # kills on: a large joint cube can ask twice the machine's memory and die
    # with nothing said. Block by block the peak is the two arrays that survive
    # the read, plus one block of each of the others. The arithmetic per column
    # is untouched, so the answer is the same to the bit as a whole read.
    n_rows = len(rows) if rows is not None else data.shape[0]
    n_cols = data.shape[1]
    # in memory, or mapped onto a file under `spill` when they will not fit
    out = None if weights_only else workspace(
        (n_rows, n_cols), dtype, spill, tag='data')
    w = workspace((n_rows, n_cols), dtype, spill, tag='weights')
    noise = (workspace((n_rows, n_cols), dtype, spill, tag='sigma')
             if with_sigma else None)
    tr_out = (workspace((n_rows, n_cols), dtype, spill, tag='trans')
              if with_trans and trans is not None else None)
    item_size = np.dtype(dtype).itemsize
    step = max(1, int(_LOAD_BLOCK_BYTES // max(1, n_rows * item_size)))
    grid_size = cube_grid_size(path) if columns is not None else n_cols
    cols = np.asarray(columns) if columns is not None else None
    for first in range(0, n_cols, step):
        last = min(first + step, n_cols)
        sl = slice(first, last)
        # np.array and not np.asarray: a slice of a memory map of the same
        # dtype is a READ-ONLY view of it, and this block is written into
        if rows is not None:
            def take(arr: np.ndarray) -> np.ndarray:
                indices = np.ix_(rows, np.arange(first, last))
                return np.array(arr[indices], dtype=dtype)
        else:
            def take(arr: np.ndarray) -> np.ndarray:
                return np.array(arr[:, sl], dtype=dtype)
        d_blk = take(data)
        s_blk = take(sigma)
        # over="ignore": the square of a sigma close to the dtype's maximum
        # overflows and gives a zero weight, which is the right answer (a
        # sample whose uncertainty saturates the dtype weighs nothing) but
        # numpy would report it many times per campaign. THE ARITHMETIC IS
        # LEFT AS IT IS: writing (1/s)^2 instead of 1/s^2 would avoid the
        # overflow but would change the last bit of every other weight, and
        # the whole and the blocked read must agree bit for bit. Such sigmas
        # come from order overlaps that leave samples at the dying edge of
        # an order.
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            if noise_model is None:
                wb = np.where(np.isfinite(s_blk) & (s_blk > 0),
                              1.0 / s_blk ** 2, 0.0)
            else:
                var = noise_model.variance(s_blk, grid[first:last])
                wb = np.where(np.isfinite(s_blk) & (s_blk > 0)
                              & np.isfinite(var) & (var > 0), 1.0 / var, 0.0)
        wb[~np.isfinite(d_blk)] = 0.0
        # THE PER-PIXEL THRESHOLD, and it is HERE that it acts: the cube
        # keeps only raw data and sigma, never the weights, so they are
        # rebuilt at every read. It applies to the pixel's SNR (1/sigma) and
        # not to its depth, so as not to throw away the bottom of deep lines,
        # which is the place richest in velocity content. min_pixel_snr at
        # None hands control to ln_clip_low, the depth threshold.
        if min_pixel_snr is not None:
            with np.errstate(invalid='ignore', divide='ignore'):
                wb[~(1.0 / s_blk >= float(min_pixel_snr))] = 0.0
        elif ln_clip_low is not None:
            wb[d_blk < ln_clip_low] = 0.0
        if trans is not None:
            t_blk = take(trans)
            wb *= np.clip((t_blk - ramp_zero) / (1.0 - ramp_zero), 0.0, 1.0)
            if tr_out is not None:
                tr_out[:, sl] = t_blk
        # the EDGE columns of the GRID, not of whatever slice of it was read: a
        # window in the middle of the domain must not lose its own first and
        # last 64 columns because they happen to be the ends of the array it
        # came in
        here = np.arange(first, last) if cols is None else cols[first:last]
        wb[:, (here < EDGE) | (here >= grid_size - EDGE)] = 0.0
        w[:, sl] = wb
        if out is not None:
            d_blk[wb <= 0] = 0.0
            out[:, sl] = d_blk
        if noise is not None:
            noise[:, sl] = np.where(wb > 0, s_blk, np.nan)
    del sigma, trans, data
    if weights_only:
        return grid, None, w, meta
    if with_trans and noise is not None:
        return grid, out, w, meta, noise, tr_out
    if noise is not None:
        return grid, out, w, meta, noise
    return grid, out, w, meta


def leakage(data: np.ndarray, weights: np.ndarray,
            star_components: np.ndarray, observer_components: np.ndarray,
            shifter: Any, delta: np.ndarray,
            chunk: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """How much of each block can the *other* block reproduce, averaged
    over n."""
    n_spectra, n_pixels = data.shape
    n_star, n_earth = star_components.shape[0], observer_components.shape[0]
    to_earth = np.zeros(n_star)
    to_star = np.zeros(n_earth)
    star_components_prepared = shifter.prepare(star_components)
    for start in range(0, n_spectra, chunk):
        stop = min(start + chunk, n_spectra)
        star_components_carried = shifter.carry(star_components_prepared,
                                                  delta[start:stop])
        for row in range(stop - start):
            row_weights = weights[start + row]
            gram_q = ((observer_components * row_weights)
                      @ observer_components.T + 1e-10 * np.eye(n_earth))
            gram_p = ((star_components_carried[row] * row_weights)
                      @ star_components_carried[row].T
                      + 1e-10 * np.eye(n_star))
            for k_it in range(n_star):
                vec = star_components_carried[row, k_it]
                norm = float(vec @ (row_weights * vec))
                if norm > 0:
                    rhs = (observer_components * row_weights) @ vec
                    to_earth[k_it] += float(
                        np.linalg.solve(gram_q, rhs) @ rhs) / norm
            for j_it in range(n_earth):
                vec = observer_components[j_it]
                norm = float(vec @ (row_weights * vec))
                if norm > 0:
                    rhs = (star_components_carried[row] * row_weights) @ vec
                    to_star[j_it] += float(
                        np.linalg.solve(gram_p, rhs) @ rhs) / norm
    return to_earth / n_spectra, to_star / n_spectra


# --------------------------------------------------------------------------
# post-processing and output
# --------------------------------------------------------------------------
def block_power(weights: np.ndarray, coeffs: np.ndarray,
                 carried: Callable[[int, int], np.ndarray],
                 chunk: int = 64) -> np.ndarray:
    """Weighted power carried by each component of one block.

    sum_nm w_nm (c_nk V_nkm)^2, with V the block's vectors as they
    appear in the observer frame: fixed for the Earth block, shifted
    per spectrum for the star block. Same quantity
    `wpca.component_power` computes for the single-frame case, and the
    right thing to rank on for the same reason: the pixels a component
    acts on can carry very different weights from one component to the
    next.
    """
    n_spectra = weights.shape[0]
    n_comp = coeffs.shape[1]
    power = np.zeros(n_comp)
    for start in range(0, n_spectra, chunk):
        stop = min(start + chunk, n_spectra)
        vecs = carried(start, stop)                      # (n, k, m)
        if vecs.ndim == 2:                               # fixed basis
            power += ((coeffs[start:stop] ** 2)
                      * (weights[start:stop] @ (vecs ** 2).T)).sum(axis=0)
        else:
            weighted = np.einsum('nm,nkm->nk', weights[start:stop], vecs ** 2)
            power += ((coeffs[start:stop] ** 2) * weighted).sum(axis=0)
    return power


def tidy_block(basis: np.ndarray, coeffs: np.ndarray,
                power: np.ndarray,
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort by decreasing weighted power and pin the sign of each vector.

    The sign of an eigenvector is arbitrary; fixing it (largest excursion
    positive) is what `wpca.sign_convention` does, and keeps runs comparable.
    """
    order = np.argsort(power)[::-1]
    basis = basis[order].copy()
    coeffs = coeffs[:, order].copy()
    power = power[order]
    for k in range(basis.shape[0]):
        if basis[k][np.argmax(np.abs(basis[k]))] < 0:
            basis[k] *= -1.0
            coeffs[:, k] *= -1.0
    return basis, coeffs, power


def night_longitude(args: argparse.Namespace,
                     need: Optional[str] = None) -> Optional[float]:
    """The longitude this fit's nights are cut at (local noon there): the
    instrument of --config, else what --cube records (nights.run_longitude).
    None when neither says, unless `need` names what needs it."""
    from .nights import run_longitude
    config = None
    if getattr(args, 'config', None):
        from .config import load_config
        config = load_config(args.config)
    return run_longitude(config, getattr(args, 'cube', None), need=need)


def nightly_bin(bjd: np.ndarray, coeffs: np.ndarray,
                 longitude: float) -> Tuple[np.ndarray, np.ndarray]:
    """The coefficients' means per night, cut at local noon at east
    longitude `longitude` [deg] (nights.night_number)."""
    from .nights import night_number
    night = night_number(bjd, longitude)
    unique = np.unique(night)
    out_t = np.zeros(unique.size)
    out_c = np.zeros((unique.size, coeffs.shape[1]))
    for index, value in enumerate(unique):
        sel = night == value
        out_t[index] = np.mean(bjd[sel])
        out_c[index] = np.mean(coeffs[sel], axis=0)
    return out_t, out_c


def plot_coeffs(bjd: np.ndarray, star_coeffs: np.ndarray,
                 earth_coeffs: np.ndarray, power_star: np.ndarray,
                 power_earth: np.ndarray, chi2_null: float, path: str,
                 star_err: Optional[np.ndarray] = None,
                 earth_err: Optional[np.ndarray] = None,
                 longitude: Optional[float] = None) -> None:
    """Both blocks' coefficients against time, star on the left, Earth
    on the right.

    Side by side and on a shared time axis on purpose: the question
    this figure exists to answer is whether a feature in one block also
    appears in the other, which is what cross-frame leakage looks like
    from the coefficient side.

    The nightly means are cut at local noon at east longitude
    `longitude` [deg] (night_longitude); without it they are not drawn,
    and the log says so.
    """
    if longitude is None:
        log('  no observatory known (no --config naming the instrument,'
            ' and a cube that records no night longitude): the'
            ' coefficients are drawn without their nightly means',
            'warn')
    plt.rcParams.update(
        {'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.25})
    n_rows = max(star_coeffs.shape[1], earth_coeffs.shape[1])
    t = bjd - 2400000.5
    fig, axes = plt.subplots(n_rows, 2, figsize=(13, 1.7 * n_rows + 1.2),
                              sharex=True, squeeze=False)
    blocks = [('star rest frame', star_coeffs, power_star, 'tab:blue',
               star_err),
              ('observer (Earth) rest frame', earth_coeffs, power_earth,
               'tab:red', earth_err)]
    for col, (title, coeffs, power, colour, err) in enumerate(blocks):
        if longitude is not None:
            bt, bc = nightly_bin(bjd, coeffs, longitude)
        # the nightly error is the per-exposure error added in quadrature and
        # divided by the count, i.e. sqrt(sum e^2)/n -- not e/sqrt(n), because
        # the exposures in a night do not all carry the same weight
        if err is not None and longitude is not None:
            from .nights import night_number
            night = night_number(bjd, longitude)
            uniq = np.unique(night)
            be = np.zeros((uniq.size, coeffs.shape[1]))
            for index, value in enumerate(uniq):
                sel = night == value
                be[index] = (np.sqrt(np.nansum(err[sel] ** 2, axis=0))
                             / sel.sum())
        for row in range(n_rows):
            ax = axes[row][col]
            if row >= coeffs.shape[1]:
                ax.axis('off')
                continue
            ax.plot(t, coeffs[:, row], '.', ms=2.5, alpha=0.35, color=colour)
            if err is not None and longitude is not None:
                ax.errorbar(bt - 2400000.5, bc[:, row], yerr=be[:, row],
                            fmt='none', ecolor='0.35', elinewidth=0.6,
                            capsize=0, alpha=0.8, zorder=2)
            if longitude is not None:
                ax.plot(bt - 2400000.5, bc[:, row], 'o', ms=3.2, mfc='none',
                        mew=0.8, color='k', label='nightly mean', zorder=3)
            ax.axhline(0.0, color='k', lw=0.6, alpha=0.4)
            ax.set_ylabel(f"{'a' if col == 0 else 'b'}{row + 1}")
            ax.text(0.995, 0.95,
                    f"{100 * power[row] / chi2_null:.1f}% of weighted"
                    ' variance',
                    transform=ax.transAxes, ha='right', va='top', fontsize=7,
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='0.7',
                              lw=0.5, alpha=0.85))
            # the panel spans what this coefficient does, not the way to zero:
            # a coefficient sitting at -6 and moving by one reads as flat when
            # the axis has to reach zero, and the line at zero autoscales too
            span = (np.concatenate([coeffs[:, row], bc[:, row]])
                    if longitude is not None else coeffs[:, row])
            span = span[np.isfinite(span)]
            if span.size:
                lo, hi = float(span.min()), float(span.max())
                pad = 0.05 * (hi - lo) if hi > lo else 0.05 * max(abs(lo), 1.0)
                ax.set_ylim(lo - pad, hi + pad)
            if row == 0:
                ax.set_title(title)
                if longitude is not None:
                    ax.legend(fontsize=7, loc='lower left')
        axes[-1][col].set_xlabel('MJD (days)')
    fig.suptitle('Two-frame PCA: coefficients versus time\n'
                 'left = star-anchored block (fitted first), '
                 'right = Earth-anchored block, same fit', y=0.998,
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    log(f"  wrote {path}")


def plot_variance(power_star: np.ndarray, power_earth: np.ndarray,
                   chi2_null: float, chi2_best: float, path: str) -> None:
    """Weighted variance carried by each component of both blocks.

    A single-frame PCA has one bar per component because it fits one
    basis. This model fits two, so the figure carries K + J bars: how
    the power divides between the star-anchored and the Earth-anchored
    block is the whole question the two-frame model exists to answer.

    Everything is quoted against `chi2_null`, the cube after the
    star-frame median template and the per-parity observer mean have
    been taken out. That is what the blocks actually fit and it is the
    only reference that means anything here: the raw pre-template
    variance is dominated by the stellar spectrum itself, which no
    component is trying to describe, so a share of it says nothing
    about the model. The headline number is the RMS of the residual
    against the RMS of that median-subtracted cube.

    DO NOT read these bars against a single-frame PCA's.
    Neither half of the fraction is the same quantity. The numerator
    here is `block_power`, a component's own weighted power, which a
    single-frame PCA would use only to *rank* components; its bars are
    the incremental chi2 removed when a component is added on top of
    the previous ones. The two agree only when the coefficients are
    weighted-uncorrelated, which they are not. The denominator differs
    too: there, the mean-subtracted cube; here, the cube after a
    star-frame template that already takes out most of the variance.
    """
    plt.rcParams.update(
        {'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.25})
    n_star, n_earth = power_star.size, power_earth.size
    power = np.concatenate([power_star, power_earth])
    share = 100 * power / chi2_null                  # of what the blocks fit
    # RMS of the residual over RMS of the median-subtracted cube
    rms_ratio = (np.sqrt(max(chi2_best / chi2_null, 0.0))
                 if chi2_best else np.nan)
    labels = ([f"a{k_it + 1}" for k_it in range(n_star)]
              + [f"b{j_it + 1}" for j_it in range(n_earth)])
    colours = ['tab:blue'] * n_star + ['tab:red'] * n_earth
    x = np.arange(power.size)

    fig, ax = plt.subplots(figsize=(1.0 * power.size + 3.0, 4.2))
    # on a log scale: the first star component carries tens of per cent and
    # the last observer one a few thousandths, and on a linear axis the small
    # ones are bars nobody can see
    ax.bar(x, share, color=colours, alpha=0.85, log=True)
    for xi, s in zip(x, share):
        ax.text(xi, s, f"{s:.3g}", ha='center', va='bottom',
                fontsize=6.5, color='0.25')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(
        'component  (a = star rest frame, b = observer rest frame)')
    ax.set_ylabel("component's own weighted power\n"
                  '(% of the median-subtracted cube)')
    ax.margins(y=0.16)

    twin = ax.twinx()
    twin.plot(x, np.cumsum(share), 'k.-', lw=1)
    twin.set_ylabel('cumulative (%)')
    twin.grid(False)

    handles = [plt.Rectangle((0, 0), 1, 1, color='tab:blue', alpha=0.85),
               plt.Rectangle((0, 0), 1, 1, color='tab:red', alpha=0.85)]
    ax.legend(handles,
              [f"star block, {n_star} components"
               f" ({share[:n_star].sum():.2f}% together)",
               f"Earth block, {n_earth} components"
               f" ({share[n_star:].sum():.2f}% together)"],
              fontsize=7.5, loc='upper right')
    fig.suptitle(
        f"Two-frame PCA: contribution to variance, {n_star} + {n_earth}"
        ' components', fontsize=10)
    ax.set_title(
        "bars are each component's own weighted power, as % of the"
        f" median-subtracted cube.\nThe {power.size} together take the"
        f" residual RMS to {rms_ratio:.4f} of its starting value:"
        f" a {100 * (1 - rms_ratio):.2f}% reduction.",
        fontsize=7.5, color='0.35')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    log(f"  wrote {path}")


def write_components_fits(
        path: str, grid: np.ndarray, star_components: np.ndarray,
        observer_components: np.ndarray, template: np.ndarray,
        means: np.ndarray, power_star: np.ndarray, power_earth: np.ndarray,
        chi2_null: float, chi2_best: float, table: Table, dv: float,
        tied: bool = True, max_mad: float = 0.0, frame: str = 'observer',
        highpass: str = 'log_sub', weights: Optional[np.ndarray] = None,
        parity: Optional[np.ndarray] = None, min_fraction: float = 0.2,
        templates: Optional[np.ndarray] = None,
        mean_mode: Optional[str] = None, earth_basis: str = '',
        earth_basis_id: str = '') -> None:
    """Everything needed to rebuild a spectrum, in one file.

    Three extensions. BASIS carries the magic grid, the star-frame
    template, one observer-frame mean per parity and the K + J basis
    vectors, all on the same grid and all in the same units as the
    cube. COEFFS carries one row per exposure: the coefficients, their
    errors, the BERV needed to place the star basis, and the MAD-cut
    flag. VARIANCE carries the weighted power of each component, which
    is what "eigenvalue" means for a weighted PCA where the vectors are
    orthonormal in wavelength but their coefficients need not be.

    The quantity is the *high-passed* log flux, ln f - savgol(ln f),
    because that is what the cube holds and therefore all the fit ever
    saw. The Savitzky-Golay continuum is not stored anywhere, so
    nothing here can be turned back into a flux; see
    pca2d/reconstruct.py.
    """
    n_star, n_earth = star_components.shape[0], observer_components.shape[0]
    primary = fits.PrimaryHDU()
    header = primary.header
    header['INFORMAT'] = ('tfits', 'input format the cube was built from')
    header['CONTENT'] = ('hp-log-flux',
                          'ln f - savgol(ln f); no continuum stored')
    header['NSTAR'] = (n_star, 'star-frame components')
    header['NEARTH'] = (n_earth, 'observer-frame components')
    header['NPARITY'] = (means.shape[0], 'means stored, one per order parity')
    header['MEANMODE'] = (str(mean_mode or 'offset'),
                           'static part: iterate, offset or full')
    header['FRAME'] = (frame, 'frame the cube was registered in')
    header['HIGHPASS'] = (highpass, 'high-pass mode')
    header['WAVE0'] = (float(grid[0]), 'nm, first sample of the magic grid')
    header['DV'] = (float(dv), 'km/s per sample; a shift is a translation')
    header['TIED'] = (bool(tied), 'parity rows share one coefficient set')
    header['MAXMAD'] = (float(max_mad),
                         'MAD cut applied to the coefficients')
    header['CHI2NULL'] = (float(chi2_null),
                           'weighted var of the median-subtracted cube')
    header['CHI2BEST'] = (float(chi2_best), 'weighted var of the residual')
    ratio = float(np.sqrt(max(chi2_best / chi2_null, 0.0)))
    header['RMSRATIO'] = (ratio, 'residual RMS / median-subtracted RMS')
    header['CONSTRAI'] = (f'n_spectra/n_rows >= {min_fraction:.2f}',
                           'definition of the `constrained` flag')
    header['R2'] = (1.0 - chi2_best / chi2_null,
                     'on the median-subtracted cube')
    if earth_basis:
        # the observer basis was frozen from an earlier fit (--earth-basis),
        #   not fitted on this cube: correct_file carries this into every
        #   corrected spectrum's own header (PCA2FRZ)
        header['EARTHBAS'] = (str(earth_basis), 'observer basis, frozen')
        header['EARTHBID'] = (str(earth_basis_id), 'its BASISID')

    cols = [fits.Column(name='wavelength', format='D', unit='nm',
                         array=grid),
            fits.Column(name='template', format='D', array=template)]
    names = group_names(means.shape[0])
    for index, name in enumerate(names[:means.shape[0]]):
        cols.append(fits.Column(name=f'mean_{name}', format='D',
                                 array=means[index]))
    if templates is not None:
        # the star-frame mean of each parity, from --mean iterate;
        # `template` above is then zero and a reader takes these
        # (reconstruct.template_for)
        for index, name in enumerate(names[:templates.shape[0]]):
            cols.append(fits.Column(name=f'template_{name}', format='D',
                                     array=templates[index]))
    for component_it in range(n_star):
        cols.append(fits.Column(name=f'star_pc{component_it + 1}',
                                 format='D',
                                 array=star_components[component_it]))
    for component_it in range(n_earth):
        cols.append(fits.Column(name=f'earth_pc{component_it + 1}',
                                 format='D',
                                 array=observer_components[component_it]))

    # How well each column is determined, and by how much of the data.
    # Without this a reader cannot tell a column carried by 250 spectra
    # from one carried by three, and the vectors look equally
    # trustworthy everywhere. Counted per parity because half the
    # domain is reached by the even orders only.
    if weights is not None:
        # a row at a time: `weights > 0` and `weights[rows]` would be a boolean
        # of the cube's size and a copy of half of it, for two numbers a column
        n_rows = weights.shape[0]
        groups = ([0] if parity is None
                  else list(np.unique(np.asarray(parity))))
        total = 0
        for index, value in enumerate(groups):
            rows = (np.arange(n_rows) if parity is None
                    else np.flatnonzero(np.asarray(parity) == value))
            name = group_names(len(groups))[index]
            count, wsum = column_sums(
                [(lambda r: (np.asarray(weights[r]) > 0).astype(np.int64),
                  n_rows),
                 (lambda r: np.asarray(weights[r]), n_rows)], rows=rows)
            count = count.astype(np.int32)
            cols.append(fits.Column(name=f'n_spectra_{name}', format='J',
                                     array=count))
            cols.append(fits.Column(name=f'weight_sum_{name}', format='D',
                                     array=wsum))
            total += count
        fraction = total / float(n_rows)
        cols.append(fits.Column(name='constrained', format='L',
                                 array=fraction >= min_fraction))
    basis = fits.BinTableHDU.from_columns(cols, name='BASIS')

    # one row per exposure, not per cube row: with the parities tied the two
    # rows of an exposure carry byte-identical coefficients, errors and chi2,
    # so keeping both would only invite someone to average a number with itself
    tab = Table(table)
    if tied and 'filename' in tab.colnames:
        _, first = np.unique(np.asarray(tab['filename']), return_index=True)
        tab = tab[np.sort(first)]
    coeffs = fits.BinTableHDU(tab, name='COEFFS')

    power = np.concatenate([power_star, power_earth])
    var = Table()
    var['component'] = ([f'a{star_it + 1}' for star_it in range(n_star)]
                         + [f'b{earth_it + 1}'
                            for earth_it in range(n_earth)])
    var['block'] = ['star'] * n_star + ['earth'] * n_earth
    var['weighted_power'] = power
    var['percent_of_median_subtracted'] = 100 * power / chi2_null
    variance = fits.BinTableHDU(var, name='VARIANCE')

    fits.HDUList([primary, basis, coeffs, variance]).writeto(
        path, overwrite=True)
    log(f'  wrote {path}')


def plot_components(grid: np.ndarray, star_components: np.ndarray,
                     observer_components: np.ndarray,
                     power_star: np.ndarray, power_earth: np.ndarray,
                     chi2_null: float, path: str) -> None:
    """The basis vectors themselves, star block left, Earth block right.

    The coefficients say when something happened; only this says what.
    Reading the two columns against each other is how a component is
    identified: a star vector should carry stellar lines, an Earth
    vector should carry telluric residuals, and a vector that looks
    like the other block's is leakage.

    Samples no row covers are stored as exact zeros. They are masked to
    NaN before plotting so the line breaks at a gap instead of diving
    to zero and drawing hundreds of spurious spikes across the domain.
    """
    plt.rcParams.update(
        {'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.25})
    n_rows = max(star_components.shape[0], observer_components.shape[0])
    fig, axes = plt.subplots(n_rows, 2, figsize=(13, 1.7 * n_rows + 1.2),
                              sharex=True, squeeze=False)
    blocks = [('star rest frame', star_components, power_star, 'tab:blue',
               'a'),
              ('observer (Earth) rest frame', observer_components,
               power_earth, 'tab:red', 'b')]
    for col, (title, basis, power, colour, letter) in enumerate(blocks):
        for row in range(n_rows):
            ax = axes[row][col]
            if row >= basis.shape[0]:
                ax.axis('off')
                continue
            v = np.where(basis[row] != 0.0, basis[row], np.nan)
            ax.plot(grid, v, lw=0.25, color=colour)
            ax.axhline(0.0, color='k', lw=0.6, alpha=0.4)
            ax.set_ylabel(f'{letter}{row + 1}')
            ax.text(0.995, 0.95,
                    f'{100 * power[row] / chi2_null:.2f}% of the'
                    ' median-subtracted cube',
                    transform=ax.transAxes, ha='right', va='top', fontsize=7,
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='0.7',
                              lw=0.5, alpha=0.85))
            if row == 0:
                ax.set_title(title)
        axes[-1][col].set_xlabel('wavelength (nm)')
    fig.suptitle('Two-frame PCA: the basis vectors', y=0.998, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    log(f'  wrote {path}')


def write_variance_table(power_star: np.ndarray, power_earth: np.ndarray,
                          chi2_null: float, chi2_best: float,
                          path: str) -> None:
    """The same numbers as plot_variance, machine-readable."""
    n_star = power_star.size
    power = np.concatenate([power_star, power_earth])
    share = 100 * power / chi2_null
    table = Table()
    table['component'] = (
        [f'a{star_it + 1}' for star_it in range(n_star)]
        + [f'b{earth_it + 1}' for earth_it in range(power_earth.size)])
    table['block'] = ['star'] * n_star + ['earth'] * power_earth.size
    table['weighted_power'] = power
    table['percent_of_median_subtracted'] = share
    table['cumulative_percent'] = np.cumsum(share)
    table.meta['residual_rms_ratio'] = float(
        np.sqrt(max(chi2_best / chi2_null, 0.0)))
    table.write(path, format='csv', overwrite=True)
    log(f'  wrote {path}')


def _hierarchical_median(
        home: np.ndarray, berv: np.ndarray, bin_kms: float,
        min_entries: int, desc: Optional[str] = None) -> np.ndarray:
    """Median within each BERV bin, then median across bins.

    A plain median over spectra is robust to a minority, and that is
    exactly the assumption that fails here. Anything fixed in the
    OBSERVER frame, an OH airglow residual above all, lands at the same
    STAR-frame column for every exposure sharing a barycentric
    velocity. A season easily puts a quarter or more of the exposures
    within one resolution element of each other, and that whole
    fraction then votes for the same wrong value and pulls the median
    toward it.

    Giving each BERV bin one vote removes that. Found empirically,
    against a template built without the dominant group: the excess
    deviation on OH-affected columns, relative to control columns,
    falls by about half, and the template's own noise rises by a few
    per cent.

    This is LBL's approach, not ours: see lbl/recipes/lbl_template.py,
    "bin cube by BERV (to give equal weighting to epochs)", whose
    BERVBIN_SIZE of 3000 m/s and BERVBIN_MIN_ENTRIES of 3 are the
    defaults used here so that the two steps of the chain bin the same
    way.
    """
    labels = np.floor((berv - np.nanmin(berv)) / bin_kms).astype(int)
    groups = []
    for value in np.unique(labels):
        rows = np.flatnonzero(labels == value)
        if rows.size >= min_entries:
            groups.append(rows)
    if len(groups) < 2:                        # not enough bins to be worth it
        return _nanmedian_over_rows(home, desc=desc)
    # a block of columns at a time: each column's medians are its own, and a
    # bin's rows copied whole would be another array of the carried cube's size
    n_cols = home.shape[1]
    out = np.empty(n_cols)
    step = _col_step(home.shape[0])
    starts = range(0, n_cols, step)
    for first in (_bar(starts, desc=desc, unit='block') if desc else starts):
        last = min(first + step, n_cols)
        part = home[:, first:last]
        per_bin = np.vstack(
            [_nanmedian_over_rows(part[rows], step=last - first)
             for rows in groups])
        out[first:last] = _nanmedian_over_rows(per_bin, step=last - first)
    return out


#: the speed of light [m/s]
C_MS = constants.c.value


def _live_segments(live: np.ndarray) -> List[Tuple[int, int]]:
    """(start, stop) of each run of True in a boolean vector: the order
    segments a parity's rows cover on the grid"""
    edges = np.diff(np.concatenate([[0], live.astype(np.int8), [0]]))
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def external_star_template(
        spec: Dict[str, Any], grid: np.ndarray, parity: int,
        live: np.ndarray, window: int, polyorder: int,
        mode: str = 'log_sub') -> Tuple[np.ndarray, str]:
    """
    The star's spectrum for one order parity from another star's template
    (an LBL template, or APERO's s1d one), in the cube's space: shifted
    from the template's velocity to the object's, put on the grid, and
    high-passed as the cube is (pca2d.preprocess.highpass), segment by
    segment of the columns this parity's rows cover.

    :param spec: dict, file (the template, a FITS table: wavelength [nm],
                 flux, and flux_even / flux_odd when it has them) and
                 velocity (m/s: the object's velocity minus the template's,
                 composed relativistically; positive moves the lines red)
    :param grid: np.ndarray, the cube's grid [nm]
    :param parity: int, 0 for the even orders, 1 for the odd ones
    :param live: np.ndarray of bool, the columns this parity's rows cover
    :param window: int, the high-pass window in samples
    :param polyorder: int, the high-pass polynomial order
    :param mode: str, the high-pass mode of the cube

    :return: (template on the grid, 0 where undefined; the column used)
    """
    from . import preprocess as prep

    # the template's table is the file's first (an LBL template has the
    #   spectra it was made of in a second, SCI_TABLE): named, so that
    #   astropy does not warn that it chose
    table = Table.read(spec['file'], hdu=1)
    column = ('flux_even', 'flux_odd')[int(parity)]
    used = column if column in table.colnames else 'flux'
    wave = np.asarray(table['wavelength'], dtype=float)
    flux = np.asarray(table[used], dtype=float)
    beta = float(spec.get('velocity', 0.0)) / C_MS
    wave = wave * np.sqrt((1 + beta) / (1 - beta))
    finite = np.isfinite(wave)
    wave, flux = wave[finite], flux[finite]
    order = np.argsort(wave)
    wave, flux = wave[order], flux[order]
    good = np.isfinite(flux) & (flux > 0)
    # ON THE CUBE'S GRID FIRST, filtered there after: the window is in
    #   samples of this grid (highpass.window, width_kms at domain.dv), and
    #   the template's own sampling is another one
    on_grid = np.interp(grid, wave[good], flux[good], left=np.nan,
                        right=np.nan)
    # no interpolation across the template's holes
    covered = np.interp(grid, wave, good.astype(float), left=0.0, right=0.0)
    on_grid[covered < 0.999] = np.nan
    out = np.zeros_like(grid)
    for s0, s1 in _live_segments(np.asarray(live, dtype=bool)):
        segment = on_grid[s0:s1]
        if np.sum(np.isfinite(segment)) < max(int(window), 8):
            continue
        values, ok = prep.highpass(segment, window, polyorder, mode)
        out[s0:s1] = np.where(ok & np.isfinite(segment), values, 0.0)
    return out, used


#: the fewest weighted rows whose median is a star spectrum
MIN_TEMPLATE_ROWS = 3


def star_frame_template(
        data: np.ndarray, weights: np.ndarray, shifter: Any,
        delta: np.ndarray, min_spectra: int = 20,
        berv: Optional[np.ndarray] = None,
        berv_bin: Optional[float] = None, berv_min_entries: int = 3,
        rows: Optional[np.ndarray] = None, spill: Optional[str] = None,
        desc: Optional[str] = None) -> np.ndarray:
    """Component zero of the star block: the median spectrum in the star frame.

    With only an observer-frame mean removed, the star block spends its first
    component (a large share of the weighted variance, strongly anti-correlated
    with that mean) turning that mean into this template. Removing it up front
    hands that component back to the fit.

    Median rather than mean so flares and cosmics do not set the template, and
    samples a spectrum does not constrain are masked before the median rather
    than contributing a zero, which would pull the template toward zero exactly
    under the tellurics.

    `rows`, a mask or a list of indices, takes the template over those rows
    only; `data`, `weights`, `delta` and `berv` are then the whole cube's.
    The rows
    are read and carried a block at a time, so neither the selection nor its
    weights are ever held whole, and with `spill` the carried copy, the one
    array of that size this needs, is a mapped file like the fit's own. The
    medians are the same to the bit as over the whole array at once.
    """
    index = np.arange(data.shape[0]) if rows is None else np.asarray(rows)
    if index.dtype == bool:
        index = np.flatnonzero(index)
    n_cols = data.shape[1]
    delta = np.asarray(delta)
    home = workspace((index.size, n_cols), np.float64, spill, tag='home')
    # two carried blocks, the data's and the weights', and their padded copies
    step = max(1, _row_step(n_cols) // 2)
    starts = range(0, index.size, step)
    for start in (_bar(starts, desc=desc and desc + ", to the star's frame",
                       unit='block') if desc else starts):
        pick = index[start:start + step]
        shift = -delta[pick]
        # observer -> star
        carried = shifter.rows(np.asarray(data[pick]), shift)
        carried[shifter.rows(np.asarray(weights[pick]), shift) <= 0] = np.nan
        home[start:start + pick.size] = carried
        del carried
    with warnings.catch_warnings():
        # a t.fits cube has columns no row covers at all (dead orders, and the
        # half of the domain the other parity owns); those are all-NaN by
        # construction and are zeroed by the count cut below
        warnings.simplefilter('ignore', RuntimeWarning)
        median_desc = desc and desc + ', median'
        if berv_bin and berv is not None:
            template = _hierarchical_median(
                home, np.asarray(berv, dtype=float)[index],
                float(berv_bin) / 1000.0, int(berv_min_entries),
                desc=median_desc)
        else:
            template = _nanmedian_over_rows(home, desc=median_desc)
    count = np.zeros(n_cols, dtype=np.int64)
    live_rows = 0
    for start in starts:
        finite = np.isfinite(home[start:start + step])
        count += np.sum(finite, axis=0)
        live_rows += int(np.any(finite, axis=1).sum())
    drop_workspace(home)
    del home
    template = np.where(np.isfinite(template), template, 0.0)
    # A COLUMN NEEDS min_spectra ROWS, OR ALL THE ROWS THERE ARE. With fewer
    #   weighted rows than min_spectra, a fixed limit would zero every column
    #   and the fit would run on the star itself, its observer components
    #   taking a share of the star's lines that the correction then divides
    #   out. Below MIN_TEMPLATE_ROWS a median is not one.
    need = max(min(int(min_spectra), live_rows), MIN_TEMPLATE_ROWS)
    template[count < need] = 0.0
    if live_rows < int(min_spectra):
        desc_suffix = f' ({desc})' if desc else ''
        if live_rows >= MIN_TEMPLATE_ROWS:
            detail = (
                "the star's spectrum is their median on the"
                f' {int(np.count_nonzero(template))} columns all of'
                ' them weight, and zero elsewhere. A fit of so few spectra'
                ' is fragile')
        else:
            detail = (
                'NO STAR SPECTRUM, so the fit runs on the star itself and'
                " its observer components take part of the star's lines,"
                ' which the correction divides out')
        log(f'only {live_rows} weighted rows{desc_suffix}, fewer than the'
            f' {int(min_spectra)} a star-frame median asks for: {detail}',
            'warn')
    return template


def carry_template(template: np.ndarray, shifter: Any,
                    delta: np.ndarray) -> np.ndarray:
    """S_n T for every spectrum: the template in each observer frame."""
    return shifter.carry(shifter.prepare(template[None, :]), delta)[:, 0, :]



#: samples in one block when a (rows, columns) array is worked through a piece
#: at a time: 256 MB at float64. The blocks below exist so that no step of the
#: fit holds a second array of the cube's size, and the arithmetic in each is
#: the whole-array arithmetic restricted to the block, so the numbers do not
#: change.
_BLOCK_SAMPLES = 32 * 1024 * 1024


def _row_step(n_columns: int) -> int:
    """Rows per block for arrays of `n_columns` columns."""
    return max(1, int(_BLOCK_SAMPLES // max(1, int(n_columns))))


def _col_step(n_rows: int) -> int:
    """Columns per block for arrays of `n_rows` rows."""
    return max(1, int(_BLOCK_SAMPLES // max(1, int(n_rows))))


def zero_unweighted(data: np.ndarray, weights: np.ndarray,
                     step: Optional[int] = None) -> np.ndarray:
    """data = 0 wherever weights is not positive, in place and a block at a
    time.

    `data[weights <= 0] = 0` spelled on the whole array holds a boolean of
    the cube's size, and `np.where(weights > 0, data, 0)` a copy of it,
    which on a mapped cube is the copy that puts it back in memory.
    """
    step = step or _row_step(data.shape[1])
    for start in range(0, data.shape[0], step):
        stop = min(start + step, data.shape[0])
        block = data[start:stop]
        block[~(np.asarray(weights[start:stop]) > 0)] = 0.0
    return data


def weighted_power_rows(data: np.ndarray, weights: np.ndarray,
                         step: Optional[int] = None) -> np.ndarray:
    """sum_m weights data^2 for each row, in float64, a block of rows at a
    time."""
    step = step or _row_step(data.shape[1])
    out = np.empty(data.shape[0], dtype=np.float64)
    for start in range(0, data.shape[0], step):
        stop = min(start + step, data.shape[0])
        out[start:stop] = np.sum(
            weights[start:stop] * data[start:stop] ** 2,
            axis=1, dtype=np.float64)
    return out


def weighted_power(data: np.ndarray, weights: np.ndarray,
                    chunk: int) -> float:
    """sum weights data^2 over the cube, in float64, `chunk` rows at a time.

    The blocks are the fit's own chunks and are summed in that order, so the
    total is the one the fit has always quoted, to the bit.
    """
    total = 0.0
    step = max(1, int(chunk))
    for start in range(0, data.shape[0], step):
        stop = min(start + step, data.shape[0])
        total += float(np.sum(
            weights[start:stop] * data[start:stop] ** 2, dtype=np.float64))
    return total


def column_sums(
        arrays: List[Tuple[Callable[[int], np.ndarray], int]],
        rows: Optional[Iterable[int]] = None) -> List[np.ndarray]:
    """Sum over rows of each array, per column, one row at a time.

    numpy's sum(axis=0) adds the rows in order into an accumulator of the
    array's own dtype; so does this, so a float32 total comes out as numpy's
    to the bit, without a copy of the rows it is taken over. `arrays` are
    callables of a row index giving that row, so a product of two arrays is
    formed one row at a time too.
    """
    rows = range(arrays[0][1]) if rows is None else rows
    totals: List[Optional[np.ndarray]] = [None] * len(arrays)
    for row_it in rows:
        for index_it, (get, _count) in enumerate(arrays):
            value = get(row_it)
            if totals[index_it] is None:
                totals[index_it] = np.zeros(value.shape, dtype=value.dtype)
            totals[index_it] += value
    return cast(List[np.ndarray], totals)


try:                                    # optional, and worth having
    import bottleneck as _bn
except ImportError:                     # pragma: no cover
    _bn = None


def _nanmedian_over_rows(values: np.ndarray, step: Optional[int] = None,
                          desc: Optional[str] = None) -> np.ndarray:
    """Median over spectra, per wavelength column, ignoring NaN.

    This is the single most expensive operation in an iteration after
    the carry: two calls per clip step over an (n_spectra, n_columns)
    array, and numpy's nanmedian sorts every column. Bottleneck's does
    the same job five to six times faster, but only reduces over the
    LAST axis, so the array is transposed first. That copy costs 0.05 s
    against the 1.9 s it saves, and it is exact: measured difference
    from numpy, 0.

    A block of columns at a time: the transposed copy, and bottleneck's own
    copy inside the call, are each the size of the array, and on a cube that
    barely fits two more of those is what sends the machine into swap (a
    joint fit can then hold several times its cube's size in memory). A
    column's median does not depend on its neighbours, so the result is the
    same to the bit.

    Falls back to numpy when bottleneck is absent, so the package keeps working
    without it and merely runs slower.
    """
    n_rows, n_cols = values.shape
    step = step or _col_step(n_rows)
    out = None
    starts = range(0, n_cols, step)
    for first in (_bar(starts, desc=desc, unit='block') if desc else starts):
        last = min(first + step, n_cols)
        part = values[:, first:last]
        if _bn is None:
            got = np.nanmedian(part, axis=0)
        else:
            got = _bn.nanmedian(np.ascontiguousarray(part.T), axis=1)
        if out is None:
            out = np.empty(n_cols, dtype=got.dtype)
        out[first:last] = got
    return out if out is not None else np.empty(0)


class ClippedWeights:
    """The clipped weights, stored as the original ones plus what changed.

    The clip lowers a few per cent of the samples at most (the run log's
    "clipped" column), and a float64 array of the cube's size to hold them is
    the largest thing a sweep would allocate, twice the size of a float32
    cube. Here
    only the samples whose factor is not exactly 1 are stored, as (row,
    column, weight), and a row or a block of rows is assembled when it is
    read: the original weights in float64, with the stored ones written over
    them. Those are the numbers the dense array held, to the bit, since a
    factor of exactly 1 times weights0 is weights0.

    Read by row (`weights[n]`) or by block of rows (`weights[start:stop]`),
    which is how every step of a sweep reads its weights; anything else
    assembles the whole array, as np.asarray does.
    """

    ndim = 2
    dtype = np.dtype(np.float64)

    def __init__(self, weights0: np.ndarray, rows: np.ndarray,
                 cols: np.ndarray, values: np.ndarray) -> None:
        self.weights0 = weights0
        self.shape = tuple(weights0.shape)
        order = np.argsort(rows, kind='stable')
        self.cols = np.asarray(cols, dtype=np.int32)[order]
        self.values = np.asarray(values, dtype=np.float64)[order]
        counts = np.bincount(np.asarray(rows), minlength=self.shape[0])
        self.ptr = np.concatenate([[0], np.cumsum(counts)])

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def nbytes(self) -> int:
        return int(self.cols.nbytes + self.values.nbytes + self.ptr.nbytes)

    def _block(self, start: int, stop: int) -> np.ndarray:
        out = np.array(self.weights0[start:stop], dtype=np.float64)
        lo, hi = self.ptr[start], self.ptr[stop]
        if hi > lo:
            local = np.repeat(np.arange(stop - start),
                              np.diff(self.ptr[start:stop + 1]))
            out[local, self.cols[lo:hi]] = self.values[lo:hi]
        return out

    def __getitem__(
            self, key: Union[int, np.integer, slice]) -> np.ndarray:
        n = self.shape[0]
        if isinstance(key, (int, np.integer)):
            row = int(key) + n if key < 0 else int(key)
            if not 0 <= row < n:
                raise IndexError(key)
            return self._block(row, row + 1)[0]
        if isinstance(key, slice) and key.step in (None, 1):
            start, stop, _ = key.indices(n)
            return self._block(start, max(start, stop))
        return np.asarray(self)[key]

    def __array__(self, dtype: Optional[Any] = None,
                  copy: Optional[bool] = None) -> np.ndarray:
        out = self._block(0, self.shape[0])
        return out if dtype is None else out.astype(dtype, copy=False)


def clip_weights(
        weights0: np.ndarray, residual: np.ndarray, clip: float = 3.0,
        min_spectra: int = 20, sparse: bool = False,
        desc: Optional[str] = None
) -> Tuple[Union[np.ndarray, ClippedWeights], float]:
    """Iterative soft down-weighting of local >clip-sigma outliers.

    Returns weights0 scaled by a factor that is 1 inside the clip and falls
    as (clip/|sigma_resid|)^2 outside it. That exponent is not arbitrary: it
    is what you get by inflating the variance of an outlying sample until it
    *is* a clip-sigma sample, so a 6-sigma point is kept with a quarter
    of its weight rather than thrown away. Nothing is ever hard-rejected,
    which matters because a flare is real data and a hard cut on
    residual would sculpt the very variability the PCA is here to find.

    "Local" is per wavelength column: sigma_resid is the residual in units
    of the per-pixel photon sigma, rescaled by a robust MAD over spectra
    *at that wavelength*. So a region the model fits badly does not have
    its whole column clipped, only the spectra that are outliers within it.

    Always applied to the original weights, never compounded, so this is
    iterative re-weighting and not a ratchet that slowly deletes the data.

    A block of columns at a time, twice: the column medians first, then the
    factors, since the fallback scale of a poorly covered column is a median
    over every column. Each column's arithmetic is the whole-array arithmetic,
    so the weights are the same to the bit; what is avoided is the
    sigma_resid array of the cube's size and the two copies of it the
    medians would make. With `sparse` the weights come back as a
    ClippedWeights, which stores only the samples the clip changed;
    otherwise as an array.
    """
    n_rows, n_cols = weights0.shape
    step = _col_step(n_rows)

    def sigma_block(
            first: int, last: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # sigma_resid = residual * sqrt(weights0), NaN where there is no
        # weight
        weight_block = np.asarray(weights0[:, first:last])
        good = weight_block > 0
        sigma_resid = np.sqrt(weight_block, dtype=np.float64)
        sigma_resid *= residual[:, first:last]
        sigma_resid[~good] = np.nan
        return sigma_resid, good, weight_block

    centre = np.empty(n_cols)
    scale = np.empty(n_cols)
    live = np.zeros(n_cols, dtype=np.int64)
    starts = range(0, n_cols, step)
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        # columns no row constrains are all-NaN; the min_spectra test below is
        # what handles them, so the median's complaint is noise
        warnings.simplefilter('ignore', RuntimeWarning)
        blocks = _bar(starts, desc=desc, unit='block') if desc else starts
        for first in blocks:
            last = min(first + step, n_cols)
            sigma_resid, good, _ = sigma_block(first, last)
            centre[first:last] = _nanmedian_over_rows(sigma_resid,
                                                        step=last - first)
            sigma_resid -= centre[None, first:last]
            np.abs(sigma_resid, out=sigma_resid)
            mad = _nanmedian_over_rows(sigma_resid, step=last - first)
            scale[first:last] = mad_to_sigma * mad
            live[first:last] = np.sum(good, axis=0)
        enough = live >= min_spectra
        fallback = np.nanmedian(scale[enough]) if np.any(enough) else 1.0
    scale = np.where(
        enough & np.isfinite(scale) & (scale > 0), scale, fallback)
    if not np.isfinite(fallback) or fallback <= 0:
        scale = np.ones_like(scale)

    # Stored sparsely only where a factor inside the clip is exactly 1, as it
    # is at clip = 3 (1/9 * 9 rounds to 1). Where it is not, every live sample
    # differs from weights0 and a sparse copy would be larger than the array.
    with np.errstate(invalid='ignore', divide='ignore'):
        unit = np.maximum(np.full(4, float(clip)), clip) ** -2.0 * clip ** 2
    sparse = sparse and bool(np.all(unit == 1.0))
    dense = None
    if not sparse:
        dense = np.empty((n_rows, n_cols), dtype=np.float64)
    rows, cols, values = [], [], []
    beyond = 0
    for first in starts:
        last = min(first + step, n_cols)
        sigma_resid, good, weight_block = sigma_block(first, last)
        with np.errstate(invalid='ignore', divide='ignore'):
            sigma_resid -= centre[None, first:last]
            np.abs(sigma_resid, out=sigma_resid)
            sigma_resid /= scale[None, first:last]
        beyond += int(np.count_nonzero(sigma_resid[good] > clip))
        with np.errstate(invalid='ignore', divide='ignore'):
            # inside the clip -> exactly clip
            np.maximum(sigma_resid, clip, out=sigma_resid)
            sigma_resid **= -2.0
            # -> 1 inside, (clip/|sigma_resid|)^2 outside
            sigma_resid *= clip ** 2
        sigma_resid[~np.isfinite(sigma_resid)] = 1.0
        if dense is not None:
            sigma_resid *= weight_block
            dense[:, first:last] = sigma_resid
            continue
        rows_hit, cols_hit = np.nonzero(sigma_resid != 1.0)
        values.append(sigma_resid[rows_hit, cols_hit]
                       * weight_block[rows_hit, cols_hit])
        rows.append(rows_hit.astype(np.int32))
        cols.append((cols_hit + first).astype(np.int32))
    hit = float(beyond / max(int(live.sum()), 1))
    if dense is not None:
        return dense, hit
    joined = [np.concatenate(x) if x else np.empty(0, dtype=t)
              for x, t in ((rows, np.int32), (cols, np.int32),
                           (values, np.float64))]
    return ClippedWeights(weights0, *joined), hit


def _clip_triplet(
        weights: Optional[Any]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows, columns, factor) of what the last sweep down-weighted.

    The factor is the ratio of the clipped weight to the original weight: 1
    where the loop changed nothing, less where it had doubts. Empty when the
    fit did not clip at all, and empty too for dense weights, which only the
    tests' small cubes produce.
    """
    if weights is None or not hasattr(weights, 'ptr'):
        return (np.empty(0, np.int32), np.empty(0, np.int32),
                np.empty(0, np.float32))
    rows = np.repeat(np.arange(len(weights.ptr) - 1, dtype=np.int32),
                      np.diff(weights.ptr)).astype(np.int32)
    base = np.asarray(weights.weights0)[rows, weights.cols].astype(
        np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        factor = np.where(base > 0, weights.values / base, 1.0)
    return (rows, np.asarray(weights.cols, np.int32),
            factor.astype(np.float32))


def coefficient_errors(
        data: np.ndarray, weights: np.ndarray, star_components: np.ndarray,
        observer_components: np.ndarray, shifter: Any, delta: np.ndarray,
        star_coeffs: np.ndarray, earth_coeffs: np.ndarray, chunk: int = 64,
        exposure: Optional[np.ndarray] = None,
        alpha: Optional[np.ndarray] = None,
        velocity_mask: Optional[np.ndarray] = None,
        star_mean: Optional[Tuple[np.ndarray, np.ndarray]] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Per-spectrum 1-sigma errors on the coefficients, two flavours.

    The coefficient step is a weighted least squares, so under "the weights are
    inverse variances" the covariance of c_n is just the inverse of the normal
    matrix already formed in joint_coeffs:

        Cov(c_n) = (B_n^T W_n B_n)^-1 = A_n^-1

    That is `sigma_formal`. It is optimistic for two reasons, so a
    second column is reported alongside it:

    1. The weights are NOT purely inverse variances. The telluric ramp
       and the soft clip both multiply w by a distrust factor. The clip
       is self-consistent (it *is* a variance inflation, by
       construction), the ramp is not.
    2. The noise model is reconstructed rather than read (a pipeline need not
       deliver a usable per-pixel uncertainty), so its absolute normalisation
       is only as good as the header SNR it was tied to. Measured
       residual/sigma typically comes out a few per cent above 1.

    `sigma_scaled` multiplies by sqrt(chi2_red) per spectrum, the standard fix,
    which absorbs both. Use it.

    With `exposure` given the covariance is formed on the summed normal
    matrix of the group, and chi2_red on the group's pooled residual and
    pooled degrees of freedom, matching the tied solve in joint_coeffs.
    Inverting one row's normal matrix while the coefficient was fitted
    to two would overstate the error by roughly sqrt(2).

    **Neither includes the uncertainty in P and Q.** The bases are
    estimated from the same spectra, and these errors are conditional on
    them being exactly right. Getting that honestly needs a bootstrap
    over spectra, refitting the bases each time. Expect these to be
    underestimates.
    """
    n_spectra, n_pixels = data.shape
    n_star, n_earth = star_components.shape[0], observer_components.shape[0]
    # the velocity column is part of the design that was fitted, so it is part
    # of the design the covariance is taken from; leaving it out would report
    # the errors of a model that was not the one solved, and its own diagonal
    # is a 1-sigma on the shift, which is a formal RV uncertainty for free
    n_vel = 1 if alpha is not None else 0
    n_tot = n_star + n_earth + n_vel
    eye = np.eye(n_tot)
    var = np.full((n_spectra, n_tot), np.nan)
    chi2_red = np.full(n_spectra, np.nan)
    coeffs = np.hstack(
        [star_coeffs, earth_coeffs] + ([alpha[:, None]] if n_vel else []))
    star_components_prepared = shifter.prepare(star_components)
    star_mean_prepared = (shifter.prepare(star_mean[0])
                           if n_vel and star_mean is not None else None)
    design = np.empty((n_tot, n_pixels))
    tied = exposure is not None
    amats = np.zeros((n_spectra, n_tot, n_tot)) if tied else None
    chi2_rows = np.zeros(n_spectra)
    dof_rows = np.zeros(n_spectra)
    for start in range(0, n_spectra, chunk):
        stop = min(start + chunk, n_spectra)
        star_components_carried = shifter.carry(star_components_prepared,
                                                  delta[start:stop])
        star_mean_carried = (
            carried_means(star_mean_prepared, star_mean[1], shifter, delta,
                          start, stop)
            if star_mean_prepared is not None else None)
        for i_it in range(stop - start):
            row_index = start + i_it
            design[:n_star] = star_components_carried[i_it]
            design[n_star:n_star + n_earth] = observer_components
            if n_vel:
                whole = (star_coeffs[row_index] @ star_components_carried[i_it]
                         if star_mean_carried is None else
                         star_coeffs[row_index] @ star_components_carried[i_it]
                         + star_mean_carried[i_it])
                design[-1] = velocity_column(whole, velocity_mask)
            weights_row = weights[row_index]
            amat = (design * weights_row) @ design.T
            resid = data[row_index] - coeffs[row_index] @ design
            chi2_rows[row_index] = float(
                np.sum(weights_row * resid ** 2, dtype=np.float64))
            dof_rows[row_index] = int(np.count_nonzero(weights_row))
            if tied:
                amats[row_index] = amat
                continue
            trace = np.trace(amat)
            if trace <= 0:
                continue
            try:
                cov = np.linalg.inv(amat + 1e-12 * trace * eye)
            except np.linalg.LinAlgError:
                cov = np.linalg.pinv(amat)
            var[row_index] = np.clip(np.diag(cov), 0.0, None)
            dof = dof_rows[row_index] - n_tot
            if dof > 0:
                chi2_red[row_index] = chi2_rows[row_index] / dof
    if tied:
        exposure = np.asarray(exposure)
        for value in np.unique(exposure):
            rows = np.where(exposure == value)[0]
            amat = amats[rows].sum(axis=0)
            trace = np.trace(amat)
            if trace <= 0:
                continue
            try:
                cov = np.linalg.inv(amat + 1e-12 * trace * eye)
            except np.linalg.LinAlgError:
                cov = np.linalg.pinv(amat)
            var[rows] = np.clip(np.diag(cov), 0.0, None)
            dof = dof_rows[rows].sum() - n_tot
            if dof > 0:
                chi2_red[rows] = chi2_rows[rows].sum() / dof
    sigma_formal = np.sqrt(var)
    sigma_scaled = sigma_formal * np.sqrt(chi2_red)[:, None]
    # The velocity sigma travels on its own and NOT as one more column of the
    # matrix. Every caller slices [:, n_star:] for the observer block, and an
    # extra column on the end would silently become one more observer error
    # bar, and the plotting would then fail on a broadcast after the whole fit
    # had been paid for.
    sigma_vel = sigma_scaled[:, -1] if n_vel else None
    if n_vel:
        sigma_formal = sigma_formal[:, :-1]
        sigma_scaled = sigma_scaled[:, :-1]
    return sigma_formal, sigma_scaled, chi2_red, sigma_vel


def mad_outliers(
        coeffs: np.ndarray, parity: np.ndarray, threshold: float,
        already: Optional[np.ndarray] = None) -> np.ndarray:
    """Rows whose coefficient on ANY component sits too far from the others.

    Robust z-score, |c - median| / (1.4826 MAD), component by component; a row
    is flagged if any single component exceeds the threshold.

    THE THRESHOLD IS IN SIGMAS, NOT IN MADS. The 1.4826 puts the MAD on the
    scale of a standard deviation for Gaussian data, so `threshold=10` rejects
    beyond 10 robust sigmas, which is 14.83 plain MADs. --max-mad is an alias
    for --max-sigma, kept so that configurations written with it keep their
    exact behaviour: the name is misleading, the value is not.
    Nothing here reports a "MAD" that carries the factor: where a MAD is
    reported, in the RV compilation and the run summaries, it is
    median(|x - median x|) with no scaling.

    Computed within each parity group rather than over the pooled rows.
    The two parities are different populations here -- the star block's
    coefficients are very nearly pure even-minus-odd -- and pooling
    them makes each component's distribution bimodal, which inflates
    the MAD by roughly the separation of the two modes and hides every
    real outlier inside it. With an s1d cube there is one group and
    this reduces to the plain cut.
    """
    n_rows = coeffs.shape[0]
    flag = np.zeros(n_rows, dtype=bool)
    if threshold <= 0:
        return flag
    if already is None:
        live = np.ones(n_rows, dtype=bool)
    else:
        live = ~np.asarray(already)
    for value in np.unique(parity):
        rows = (parity == value) & live
        if rows.sum() < 5:                 # too few for a robust scale
            continue
        block = coeffs[rows]
        centre = np.median(block, axis=0)
        mad = mad_to_sigma * np.median(np.abs(block - centre), axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            robust_z = (np.abs(block - centre)
                        / np.where(mad > 0, mad, np.inf))
        flag[np.where(rows)[0][robust_z.max(axis=1) > threshold]] = True
    return flag


def correlate_and_plot(
        outdir: str, star_coeffs: np.ndarray, earth_coeffs: np.ndarray,
        labels: Sequence[str], values: np.ndarray, title: str = ''
) -> Optional[Tuple[np.ndarray, List[Tuple[str, np.ndarray]]]]:
    """Write correlations.pdf and correlations.csv for one fit.

    This runs on every fit rather than living in a diagnostic script
    somebody has to remember. A component carries no label: that a1
    varies with some period is a result only for as long as it is not
    simply tracking the water column, and the cheapest way to keep that
    honest is to draw the matrix every time.
    """
    from .plotting import (plot_correlations, rank_correlations,
                           report_correlations, write_correlation_table)

    comps = [(f'a{star_it + 1}', star_coeffs[:, star_it])
             for star_it in range(star_coeffs.shape[1])]
    comps += [(f'b{earth_it + 1}', earth_coeffs[:, earth_it])
              for earth_it in range(earth_coeffs.shape[1])]
    if not labels:
        log('  no ancillary quantity available, skipping correlations.pdf')
        return None
    rho = rank_correlations(comps, np.asarray(values, dtype=float))
    plot_correlations(rho, comps, list(labels),
                      os.path.join(outdir, 'correlations.pdf'), title=title)
    write_correlation_table(rho, comps, list(labels),
                            os.path.join(outdir, 'correlations.csv'))
    report_correlations(rho, comps, list(labels))
    return rho, comps


def live_fit_plot(
        outdir: str, power_star: np.ndarray, power_earth: np.ndarray,
        chi2_null: float, rho: Optional[np.ndarray],
        comps: List[Tuple[str, np.ndarray]],
        labels: Sequence[str]) -> None:
    """The fit at a glance, for the LBL window that watches the run
    (lbl.science.liveplot; nothing otherwise): the share of the weighted
    variance each component takes (its eigenvalue), star and observer
    blocks, and the rank correlation of each component's amplitude with the
    observing conditions (BERV, airmass, SNR, humidity, water...). Once per
    fit: a second pass of the correction gets its own. Never fatal."""
    from lbl.science import liveplot
    if not liveplot.active():
        return
    try:
        obj = os.path.basename(os.path.dirname(os.path.abspath(outdir)))
        star = 100.0 * np.asarray(power_star, dtype=float) / chi2_null
        earth = 100.0 * np.asarray(power_earth, dtype=float) / chi2_null
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(12, 5.2), gridspec_kw=dict(width_ratios=[1, 1.6]))
        names = ([f'a{star_it + 1}' for star_it in range(star.size)]
                 + [f'b{earth_it + 1}' for earth_it in range(earth.size)])
        share = np.concatenate([star, earth])
        colours = ['C0'] * star.size + ['C1'] * earth.size
        left.bar(np.arange(share.size), np.where(share > 0, share, np.nan),
                 color=colours)
        left.set_yscale('log')
        left.set_xticks(np.arange(share.size))
        left.set_xticklabels(names, fontsize=8)
        left.set_ylabel('share of the weighted variance [%]')
        left.set_title(
            'eigenvalues: star (a, blue) and observer (b, orange)'
            f'\nblocks, {float(np.nansum(share)):.1f} % of the variance'
            ' in all', fontsize=9)
        left.grid(color='lightgrey', linestyle='--', axis='y')
        if rho is not None and len(labels):
            image = right.imshow(rho, cmap='RdBu_r', vmin=-1, vmax=1,
                                 aspect='auto')
            right.set_xticks(np.arange(len(labels)))
            right.set_xticklabels(list(labels), rotation=45, ha='right',
                                  fontsize=8)
            right.set_yticks(np.arange(len(comps)))
            right.set_yticklabels([name for name, _ in comps], fontsize=8)
            for row_it in range(rho.shape[0]):
                for col_it in range(rho.shape[1]):
                    if (np.isfinite(rho[row_it, col_it])
                            and abs(rho[row_it, col_it]) >= 0.3):
                        right.text(col_it, row_it,
                                   f'{rho[row_it, col_it]:+.2f}',
                                   ha='center', va='center', fontsize=7,
                                   fontweight='bold')
            fig.colorbar(image, ax=right, label='Spearman rho')
            right.set_title("each component's amplitude against the observing"
                            ' conditions\n(values shown where |rho| >= 0.3)',
                            fontsize=9)
        else:
            right.text(0.5, 0.5, 'no observing condition to correlate',
                       ha='center', va='center', transform=right.transAxes)
            right.set_axis_off()
        fig.suptitle(f'PCA2D fit of {obj}')
        fig.tight_layout()
        done = sum(1 for row in liveplot.read_index()
                   if str(row.get('key', '')).startswith('pca2d_fit_' + obj))
        liveplot.save(
            fig, f"pca2d_fit_{obj}{f'_{done + 1}' if done else ''}",
            'PCA2D fit: eigenvalues, correlations with the'
            ' conditions' + (f', pass {done + 1}' if done else ''),
            'pca2d', obj)
    except Exception as exc:                                  # noqa: BLE001
        log(f'  the plot of the fit for the window was not made: {exc}',
            'warn')


def replot(outdir: str, cube: Optional[str] = None) -> None:
    """Regenerate every figure from a saved fit.npz, without touching the cube.

    fit.npz is what makes "re-plot without refitting" possible, and this is the
    switch for it. It buys more than convenience: the figures are written only
    after the last iteration, so without it a half-hour fit that produced a
    plot nobody liked would have to be run again from the top to change a
    label. Everything plot_coeffs and plot_variance need is in the archive.
    """
    path = os.path.join(outdir, 'fit.npz')
    fit = np.load(path)
    n_star = fit['a'].shape[1]
    log(f"re-plotting {path}: {n_star} star + {fit['b'].shape[1]} Earth"
        f" components, {fit['bjd'].size} rows, iterate {fit['best_iter']}")
    sigma = fit['sigma_scaled']
    chi2_null = float(fit['chi2_null'])
    chi2_best = (float(fit['chi2_best']) if 'chi2_best' in fit.files
                 else np.nan)
    keep = ~fit['rejected'] if 'rejected' in fit.files else np.ones(
        fit['bjd'].size, dtype=bool)
    if not keep.all():
        log(f'  {int((~keep).sum())} of {keep.size} rows were rejected by'
            ' the MAD cut and are not plotted')
    # the nights as the run cut them: the instrument of the configuration
    #   the run wrote beside its fit, else what the cube records
    resolved = os.path.join(outdir, 'resolved_config.yaml')
    config = None
    if os.path.exists(resolved):
        import yaml
        with open(resolved, encoding='utf-8') as handle:
            config = yaml.safe_load(handle)
    from .nights import run_longitude
    plot_coeffs(fit['bjd'][keep], fit['a'][keep], fit['b'][keep],
                fit['power_star'], fit['power_earth'], chi2_null,
                os.path.join(outdir, 'coefficients_vs_time.pdf'),
                star_err=sigma[keep][:, :n_star],
                earth_err=sigma[keep][:, n_star:],
                longitude=run_longitude(config, cube))
    plot_variance(fit['power_star'], fit['power_earth'], chi2_null, chi2_best,
                  os.path.join(outdir, 'variance.pdf'))
    write_variance_table(fit['power_star'], fit['power_earth'], chi2_null,
                         chi2_best, os.path.join(outdir, 'variance.csv'))
    if 'grid' in fit.files:
        plot_components(fit['grid'], fit['P'], fit['Q'], fit['power_star'],
                        fit['power_earth'], chi2_null,
                        os.path.join(outdir, 'components.pdf'))
    else:
        log('  no grid in the archive, skipping components.pdf')
    # the ancillary quantities are stored in the archive, so the correlation
    # matrix redraws without the cube or the source spectra being present
    if 'anc_values' in fit.files and fit['anc_values'].size:
        correlate_and_plot(outdir, fit['a'][keep], fit['b'][keep],
                           [str(x) for x in fit['anc_labels']],
                           fit['anc_values'][:, keep],
                           title=exposures_label(fit['filename'] if 'filename'
                                                 in fit.files else None, keep,
                                                 _per_row(fit),
                                                 row_unit(cube) if cube
                                                 else 'nights'))
    elif cube and 'filename' in fit.files:
        # an archive that does not hold the ancillary table: rebuild it
        # from the cube, matching on filename so a rejected row cannot
        # shift the columns against the coefficients
        from astropy.table import Table
        from .plotting import ancillary_table, source_directory
        meta_path = os.path.join(cube, 'meta.fits')
        if not os.path.exists(meta_path):
            log(f'  no {meta_path}, skipping correlations.pdf')
            return
        names = [os.path.basename(str(v)) for v in fit['filename']]
        meta = Table.read(meta_path)
        labels, values = ancillary_table(meta, names,
                                         source_dir=source_directory(cube),
                                         cube_path=cube)
        # the cube's rows are not the fit's rows once a quality cut has dropped
        # one, so n_exposures is matched on the file name, the way the
        # ancillary columns just were, and never by position
        per_row = _per_row(fit)
        if per_row is None and _per_row(meta) is not None:
            by_name = {os.path.basename(str(filename_it)).strip(): count_it
                       for filename_it, count_it
                       in zip(meta['filename'], _per_row(meta))}
            per_row = np.array(
                [by_name.get(str(name_it).strip(), 1.0) for name_it in names])
        correlate_and_plot(outdir, fit['a'][keep], fit['b'][keep], labels,
                           values[:, keep] if len(labels) else values,
                           title=exposures_label(names, keep, per_row,
                                                 row_unit(meta)))
    else:
        log('  no ancillary quantities in the archive and no --cube given,'
              ' skipping correlations.pdf')


def noise_from_fit(cube: str, residual: np.ndarray, weights: np.ndarray,
                    n_params: int, weighting: Dict[str, Any],
                    min_snr_frac: float) -> Optional[Any]:
    """The noise model (pca2d.noise) from a fit's residuals, on a sample of
    the grid's columns (noise.measure_columns): their photon sigma read from
    the cube, the residual and the weights the fit's. None when too few."""
    from . import noise as _noise

    cols = _noise.measure_columns(residual.shape[1], EDGE)
    grid_sample, _, weights_sample, _, sigma_sample = load_cube(
        cube, min_snr_frac=min_snr_frac, dtype=np.float64, columns=cols,
        with_sigma=True, **weighting)
    live = (np.asarray(weights[:, cols]) > 0) & (weights_sample > 0)
    residual_sample = np.where(
        live, np.asarray(residual[:, cols], dtype=float), np.nan)
    sigma_sample = np.where(live, sigma_sample, np.nan)
    rows = np.sum(live, axis=0)
    rows = float(np.median(rows[rows > 0])) if np.any(rows > 0) else 0.0
    # the fit's parameters per column over the rows it has there: the share
    #   of each column's variance the fit itself took
    dof = float(n_params) / rows if rows > 0 else 0.0
    return _noise.measure(residual_sample, sigma_sample, grid_sample, dof)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if not args.outdir:
        raise SystemExit("--outdir is required: where the fit's products go")
    if args.replot:
        replot(args.outdir, args.cube)
        return None                  # exit status, not a value; see below
    if not args.cube:
        raise SystemExit('--cube is required: the cache/cube_<format>_<key>'
                         ' directory the cube stage wrote')
    # float32 halves the two (rows, pixels) arrays the fit lives in, and the
    # two temporaries the model costs with them. On a few hundred individual
    # exposures over a full domain that is the difference between about 12 GB
    # and 6 GB, which is the difference between fitting every file and
    # coadding nights. Every weighted
    # sum still accumulates in float64: a float32 accumulator over 3.7e8 terms
    # loses the low bits of the very totals the fit is judged by.
    rows, columns = cube_shape(args.cube)
    spill = spill_dir(rows, columns, args.dtype, args.cube, args.outdir)
    # THE CONFIGURATION'S WEIGHTS, the ones the refit of the correct stage
    #   reads too (reconstruct.refit_weights), saved with the fit for every
    #   later reader of the cube (fit_weight_settings)
    weighting = weight_settings()
    if args.config:
        from .config import load_config
        weighting = weight_settings(load_config(args.config))
    snr_floor = ('none '
                 f"(ln f above {weighting['ln_clip_low']})"
                 if weighting['min_pixel_snr'] is None
                 else weighting['min_pixel_snr'])
    log(f'weights: pixel SNR above {snr_floor}, telluric ramp from'
        f" {weighting['ramp_zero']:.2f}")
    grid, data, weights, meta = load_cube(
        args.cube, min_snr_frac=args.min_snr_frac,
        dtype=np.dtype(args.dtype), spill=spill, **weighting)
    # THE CROSS-VALIDATION, BEFORE ANY MEAN. The nights held out lose their
    # weight here, so before the per-parity means, the mean star and the
    # first sweep: the basis must learn nothing from them, not even their
    # contribution to the mean spectrum. They keep their place in every
    # array, like a row rejected by the MAD cut, and come out marked
    # `rejected` in fit.npz.
    held = None
    if getattr(args, 'holdout', None):
        from .diagnostics import holdout_rows
        held = holdout_rows(
            np.asarray(meta['bjd'], dtype=float), args.holdout,
            night_longitude(args, need='twoframe.holdout'))
        weights[held] = 0.0
        data[held] = 0.0
        log(f'HOLDOUT: {int(held.sum())} of {held.size} rows (the'
            f' {args.holdout}-ranked nights) held out of the fit; the'
            ' correct stage refits their amplitudes against a basis that'
            ' never saw them', 'warn')
    log(f'fit arrays in {data.dtype.name}:'
        f' {2 * data.nbytes / 1e9:.1f} GB for the data and the weights'
        ' together')
    n_spectra, n_pixels = data.shape
    parity = row_parity(meta, n_spectra)
    n_parities = np.unique(parity).size
    if n_parities > 1:
        log(f't.fits cube: {n_spectra} rows ='
            f' {n_spectra // n_parities} exposures x {n_parities} order'
            ' parities, two measurements of the same photons at two'
            ' places on the detector, carrying the same BERV.')
    tie = row_exposure(meta, n_spectra) if args.tie_parities else None
    if tie is not None and n_parities > 1:
        log(f'tying the {n_parities} parity rows of each exposure to one'
            ' set of coefficients (--no-tie-parities to undo)')
    dv = float(np.median(np.diff(np.log(grid))) * C_KMS)
    # delta is the STAR -> OBSERVER shift in samples, i.e. what S_n applies.
    #
    # The cube's wavelengths are in the observer frame, and a stellar feature
    # sits at lambda_bary = lambda_obs * D(BERV), D the relativistic Doppler
    # factor (grids.doppler). On a log-uniform grid that is a translation of
    # +atanh(BERV/c) / (dv/c) samples (grids.pixel_shift), so observer -> star
    # is +pixel_shift(BERV) and the inverse, star -> observer, is **minus** it.
    #
    # An error in this sign is silent: the fit still converges, to a "star"
    # block anchored to a mirror frame moving at -BERV, which corresponds to
    # nothing physical. Checked against a pipeline's own barycentric cube:
    # rows(observer, +BERV/dv) reproduces it to about 1% of the data rms,
    # rows(observer, -BERV/dv) does not.
    delta = -pixel_shift(np.asarray(meta['berv'], dtype=np.float64), dv)
    shifter = SHIFTERS[args.shift](
        n_pixels, half_width=args.kernel_halfwidth,
        max_shift=int(np.ceil(np.abs(delta).max())) + 2,
    )
    # spline unless something asks for the grid basis: the default lives
    # in config.DEFAULTS, and this fallback is for a caller that built
    # its own args
    if getattr(args, 'star_basis', None) in (None, 'spline'):
        # the star side as one cubic B-spline, carried by evaluating it
        # at each row's shifted positions and updated exactly; data and
        # weights still go through the Lanczos kernel (pca2d.splinestar)
        from .splinestar import SplineStar
        shifter = SplineStar(shifter)
        log('the star as one cubic B-spline with a knot per sample,'
            " evaluated at each exposure's shifted positions and"
            ' updated by the exact banded normal equations; the data'
            ' and weights are still carried by the Lanczos kernel',
            'value')
    if args.gap_guard and getattr(shifter, 'banded', False):
        # the holes are the star frame's: columns the basis cannot be
        # constrained at once every row is carried home. Twice, since
        # dropping the samples beside a hole can take a column next to
        # it under the floor
        for _ in range(2):
            gap_guard(weights, delta, args.kernel_halfwidth,
                      live=star_support(weights, delta, shifter))
        # in place: the data may be mapped
        zero_unweighted(data, weights)
    elif args.gap_guard:
        log('gap guard skipped: it is defined for a compactly supported'
            f' kernel, and {args.shift} is not one')
    n_max = max(args.n_star, args.n_earth)
    # The carried basis is (chunk, K, n_pixels) float64 and is the
    # single largest transient in the run: at K=5 and 420 000 columns
    # one spectrum costs 17 MB, so the chunk is sized to keep that
    # buffer near 128 MB rather than to any round number. Bigger is not
    # faster; the loop is bandwidth-bound, which is also why threading
    # carry() helps and why the tap loop is a single contraction over a
    # sliding-window view.
    chunk = args.chunk or max(4, int(128e6 / (8 * n_max * n_pixels)))
    log(f'carry chunk {chunk} rows ->'
        f' {8 * chunk * n_max * n_pixels / 1e6:.0f} MB per (chunk, K, M)'
        ' buffer')
    log(f'cube {os.path.basename(args.cube)}: N={n_spectra} M={n_pixels}'
        f' dv={dv:.3f} km/s  shifts {delta.min():.1f}..{delta.max():.1f} pix')
    shift_kernel = (f' (a={args.kernel_halfwidth})'
                    if args.shift == 'lanczos' else '')
    log(f'shift operator: {args.shift}{shift_kernel}')

    # Everything is scored against the raw high-passed cube so that the numbers
    # are comparable across runs and against the template baseline.
    tick = time.time()
    log('scoring the cube as it is read: its weighted variance, row by row')
    chi2_raw_rows = weighted_power_rows(data, weights)
    chi2_raw = float(chi2_raw_rows.sum())
    log(f'  raw weighted variance {chi2_raw:.6g}, in'
        f' {time.time() - tick:.1f} s', 'value')
    # The weights as read, which the clip starts from at every sweep and the
    # scores are taken against. The SAME array, not a copy: the clip writes
    # its weights elsewhere (ClippedWeights), and the MAD cut, the only thing
    # that changes these, changes them for both. A copy would be one more
    # array of the cube's size in memory, a mapped cube's included.
    weights0 = weights

    iterate = args.mean == 'iterate'
    if args.template and iterate:
        log('the one-shot star-frame template is not used with --mean iterate:'
            ' a star-frame mean per parity replaces it, re-estimated at every'
            ' sweep', 'warn')
    if args.template and not iterate:
        template = star_frame_template(
            data, weights, shifter, delta,
            berv=np.asarray(meta['berv'], dtype=float),
            berv_bin=args.template_berv_bin,
            berv_min_entries=args.template_berv_min_entries)
        template_model = carry_template(template, shifter, delta)
        data = data - template_model
        zero_unweighted(data, weights)
        weighted_variance = float(
            np.sum(weights * data ** 2, dtype=np.float64))
        log('subtracted the star-frame median template:'
            f' {weighted_variance / chi2_raw:.4f} of the raw weighted'
            ' variance left')
    else:
        template = np.zeros(n_pixels)
        template_model = None

    # component zero of the *Earth* block, on whatever the template
    # left behind.
    # One mean per parity, not one overall: a t.fits cube holds two rows per
    # exposure and they carry a static even-minus-odd offset, fixed in the
    # instrument frame, which a single mean would leave in the residual for a
    # component to spend itself on. With an s1d cube there is one group and a
    # single mean.
    if args.mean == 'star' and not iterate:
        # zeroed below before anything reads them: the pass over the cube that
        # would compute them is saved
        parity_groups = np.unique(parity)
        means = np.zeros((parity_groups.size, n_pixels))
    else:
        tick = time.time()
        log('the observer-frame mean of each order parity, row by row')
        means, parity_groups = parity_means(data, weights, parity)
        log(f'  in {time.time() - tick:.1f} s')
    mean = means[0] if means.shape[0] == 1 else np.average(
        means, axis=0,
        weights=[np.sum(parity == group_value)
                 for group_value in parity_groups])
    group = np.searchsorted(parity_groups, parity)
    # What that mean holds splits in two, and only one half should come out
    # here. The even-minus-odd offset is instrumental and has to go, for the
    # reason above. The part the two parities SHARE is whatever is static in
    # the observer's frame, which is the atmosphere: the airglow emission that
    # sits at the same wavelength every night lands in it at full amplitude.
    # Subtracting that before the fit hides it from the components, so it has
    # to come out of the files with them: the correction divides out the parity
    # mean as well as the components (reconstruct.order_correction), and what
    # is subtracted here comes out of the corrected files too.
    # the star's spectra and components smoothed to star_smooth resolution
    # elements, as LBL smooths its templates (pca2d.resolution); the observer
    # block is not. star_resolution is an alternative spelling: one element
    # of it
    star_fwhm = None
    resolution = getattr(args, 'resolution', None)
    fraction = getattr(args, 'star_smooth', None)
    if getattr(args, 'star_resolution', None) and not fraction:
        resolution, fraction = args.star_resolution, 1.0
    if resolution and fraction:
        from .resolution import fwhm_samples
        star_fwhm = fwhm_samples(resolution, dv, fraction)
        log(f'the star side smoothed to {float(fraction):.2f} of a'
            f' resolution element of R = {float(resolution):.0f}:'
            f" {star_fwhm} samples of {dv:.2f} km/s FWHM, LBL's template"
            ' filter; the observer components are not smoothed',
            'value')
    # A FROZEN OBSERVER BASIS (pca2d.basis): the components a fit learned on
    # stars whose two frames separate, taken as they are and never updated,
    # for a star whose BERV barely moves and cannot separate them itself.
    # Only the star's block and the amplitudes are fitted. Read here, before
    # the star's spectrum, so that it can come first (observer_first)
    frozen = None
    if getattr(args, 'earth_basis', None):
        from .basis import Basis
        frozen = Basis(args.earth_basis)
        observer_components_frozen = frozen.on_grid(grid, args.n_earth)
        log('observer basis FROZEN,'
            f' {observer_components_frozen.shape[0]} components of'
            f' {frozen.describe()}', 'info')
        outside = frozen.check_dates(
            np.asarray(meta['bjd'], dtype=float) - 2400000.5)
        if outside:
            log(f'{outside} of {n_spectra} rows are more than 60 days'
                ' outside the dates the basis was trained on', 'warn')
    observer_first = frozen is not None and bool(
        getattr(args, 'observer_first', True))
    templates = np.zeros_like(means)
    # which star spectra are ANOTHER STAR'S template: their static mismatch
    #   to this star (metallicity) is expected, and the rejection takes it
    #   out before testing (outliers.star_static)
    external_templates = np.zeros(templates.shape[0], dtype=bool)
    star_mean = None
    if args.mean == 'star':
        # ONE STAR SPECTRUM PER ORDER PARITY, in the star's frame, and no mean
        # in the observer's. Where the orders overlap the two parities see the
        # same lines at different depths (every line shallower in one parity
        # than in the other), a difference that moves with the star and that
        # no observer-frame mean can hold. Outside the overlaps the 'offset'
        # mean is half of the observer-frame mean, a BERV-smeared copy of the
        # star the observer block then has to give back; dividing out either
        # one alone is found empirically to degrade the velocities badly.
        # Estimated once, before any component, from each parity's own rows
        # (the BERV-binned median that also starts --mean iterate), carried to
        # every row and taken out. Nothing is re-estimated afterwards.
        berv_rows = np.asarray(meta['berv'], dtype=float)
        names = group_names(templates.shape[0])
        if observer_first:
            # THE OBSERVER FIRST. With little BERV, what is fixed on the
            # detector is nearly fixed on the star too, and a star spectrum
            # estimated from the data as they are takes its MEAN in: the
            # components then describe only the variations around it, the
            # mean is never divided out, and LBL finds it in its template (a
            # share of the BERV, or of the OH the sky leaves, then shows in
            # the velocities). With the observer
            # components known beforehand, their amplitudes are fitted on the
            # data as they are, the star's lines being noise to components
            # that never saw them at this velocity, taken out, and the star's
            # spectrum estimated only then; they are put back for the sweeps
            tick = time.time()
            _, earth_coeffs_first, _, _ = joint_coeffs(
                data, weights, np.zeros((0, n_pixels)),
                observer_components_frozen, shifter, delta, chunk=chunk,
                exposure=tie, desc='observer first, amplitudes')
            for chunk_start in range(0, n_spectra, chunk):
                chunk_stop = min(chunk_start + chunk, n_spectra)
                data[chunk_start:chunk_stop] -= (
                    earth_coeffs_first[chunk_start:chunk_stop]
                    @ observer_components_frozen).astype(data.dtype)
            amplitudes_rms = np.array2string(
                np.std(earth_coeffs_first, axis=0), precision=3)
            log('the OBSERVER FIRST: the'
                f' {observer_components_frozen.shape[0]} frozen components'
                ' fitted on the data as they are and taken out'
                f' (amplitudes {amplitudes_rms} rms) before'
                f" the star's spectrum is estimated, in"
                f' {time.time() - tick:.1f} s', 'info')
        # ANOTHER STAR'S TEMPLATE for a member whose OBJECT_COMPARISON is
        #   another star (twoframe.star_templates, one entry per member of
        #   the fit, None for the members estimated from their own data)
        external = list(getattr(args, 'star_templates', None) or [])
        hp_window = hp_order = hp_mode = None
        if any(external):
            from .config import highpass_samples, load_config
            hp_cfg = (load_config(args.config).get('highpass')
                      if args.config else None) or {}
            hp_order = int(hp_cfg.get('polyorder', 2))
            hp_mode = str(hp_cfg.get('mode', 'log_sub'))
            # THE SAME FILTER IN VELOCITY as the cube's: width_kms at this
            #   grid's own step, measured on the grid, not a number of samples
            #   carried over from elsewhere
            width = hp_cfg.get('width_kms')
            hp_window = (highpass_samples(float(width), dv, hp_order) if width
                         else int(hp_cfg.get('window') or 201))
            log("another star's template high-passed as the cube:"
                f' {hp_window} samples of {dv:.3f} km/s,'
                f' {hp_window * dv:.1f} km/s', 'value')
        for group_index in range(templates.shape[0]):
            rows_g = group == group_index
            value = int(parity_groups[group_index])
            member, parity_index = ((value // 2, value % 2)
                                     if templates.shape[0] > 2
                                     else (0, value % 2))
            spec = external[member] if member < len(external) else None
            if spec:
                tick = time.time()
                live = np.asarray(weights[rows_g].sum(axis=0) > 0)
                templates[group_index], used = external_star_template(
                    spec, grid, parity_index, live, hp_window, hp_order,
                    hp_mode)
                external_templates[group_index] = True
                # how well it matches this star's own star-frame median, as a
                #   check of the velocity it was placed at (not applied)
                own = star_frame_template(
                    data, weights, shifter, delta, rows=rows_g,
                    berv=berv_rows, berv_bin=args.template_berv_bin,
                    berv_min_entries=args.template_berv_min_entries,
                    spill=spill,
                    desc=f'check, {names[group_index]} rows')
                both = (templates[group_index] != 0) & (own != 0)
                lags = np.arange(-20, 21)
                corr = [np.corrcoef(np.roll(templates[group_index], lag)[both],
                                    own[both])[0, 1] if both.sum() > 100
                        else np.nan for lag in lags]
                best = int(lags[int(np.nanargmax(corr))]) if np.isfinite(
                    corr).any() else 0
                log(f'star spectrum of the {names[group_index]} rows from'
                    " ANOTHER STAR'S TEMPLATE"
                    f" {os.path.basename(spec['file'])} (column {used}),"
                    f" moved by {float(spec.get('velocity', 0.0)):+.0f} m/s"
                    " to this star's velocity; correlation with this"
                    f" star's own star-frame median {corr[20]:.3f}, best"
                    f' {np.nanmax(corr):.3f} at {best * dv * 1000.0:+.0f}'
                    f' m/s more (not applied), in {time.time() - tick:.1f} s',
                    'value')
                continue
            tick = time.time()
            if args.template_berv_bin:
                berv_bin_kms = float(args.template_berv_bin) / 1000.0
                carry_desc = (f'a median per {berv_bin_kms:.1f} km/s of'
                              ' BERV and a median of those')
            else:
                carry_desc = 'their median'
            log(f'star spectrum of the {names[group_index]} rows'
                f' ({group_index + 1} of {templates.shape[0]}):'
                f' {int(rows_g.sum())} rows carried into the'
                f" star's frame, then {carry_desc}")
            templates[group_index] = star_frame_template(
                data, weights, shifter, delta, rows=rows_g,
                berv=berv_rows, berv_bin=args.template_berv_bin,
                berv_min_entries=args.template_berv_min_entries,
                spill=spill,
                desc=f'star spectrum, {names[group_index]} rows')
            if star_fwhm:
                from .resolution import smooth
                templates[group_index] = smooth(templates[group_index],
                                                star_fwhm)
            log(f'  {names[group_index]} rows done in'
                f' {time.time() - tick:.1f} s,'
                f' {int(np.count_nonzero(templates[group_index]))} columns'
                ' defined', 'value')
        if observer_first:
            # the observer components back in: the sweeps fit them with the
            #   star's spectrum, which no longer holds their mean
            for chunk_start in range(0, n_spectra, chunk):
                chunk_stop = min(chunk_start + chunk, n_spectra)
                data[chunk_start:chunk_stop] += (
                    earth_coeffs_first[chunk_start:chunk_stop]
                    @ observer_components_frozen).astype(data.dtype)
            zero_unweighted(data, weights)
        tick = time.time()
        log(f'carrying the {templates.shape[0]} star spectra to each of the'
            f' {n_spectra} rows and subtracting them')
        subtract_carried(data, templates, group, shifter, delta, chunk,
                          weights=weights,
                         desc='star spectra, out of every row')
        zero_unweighted(data, weights)
        log(f'  in {time.time() - tick:.1f} s')
        means = np.zeros_like(means)
        star_mean = (templates, group)
        both = np.all(templates != 0.0, axis=0)
        parity_rms = (float(np.std((templates[0] - templates[-1])[both]))
                      if both.any() else np.nan)
        log("one star spectrum per order parity, in the star's frame, and no"
            ' observer-frame mean; where both parities have one they differ'
            f' by {parity_rms:.4g} rms', 'value')
    if iterate:
        # Component zero of each block before any component exists. With
        # MEAN_INIT "template", the star-frame median of each
        # parity first and the observer mean of what it leaves; with "zero",
        # the observer mean alone. Then alternations between the two frames,
        # so the components start on data whose static content each frame
        # already holds.
        if MEAN_INIT == 'template':
            berv_rows = np.asarray(meta['berv'], dtype=float)
            for group_index in range(templates.shape[0]):
                rows_in_group = group == group_index
                templates[group_index] = star_frame_template(
                    data, weights, shifter, delta, rows=rows_in_group,
                    berv=berv_rows, berv_bin=args.template_berv_bin,
                    berv_min_entries=args.template_berv_min_entries,
                    spill=spill,
                    desc=f'star-frame mean {group_index + 1}')
            subtract_carried(data, templates, group, shifter, delta,
                              chunk, weights=weights)
            means, _ = parity_means(data, weights, parity)
        subtract_means(data, means, group)
        zero_unweighted(data, weights)
        for _ in range(MEAN_INIT_ROUNDS):
            step_t, step_o = update_means(
                data, weights, templates, means, group, shifter, delta, chunk,
                desc='per-parity means, both frames')
        star_mean = (templates, group)
        log('one mean per order parity in EACH frame, re-estimated at'
            f' every sweep with the components centred; after'
            f' {MEAN_INIT_ROUNDS} alternations the last moved the'
            f' star-frame mean by {step_t:.2e} and the observer-frame one'
            f' by {step_o:.2e} rms', 'value')
    common = means.mean(axis=0)
    if args.mean == 'offset':
        means = means - common
    if not iterate:
        subtract_means(data, means, group)
        if np.any(means):
            zero_unweighted(data, weights)
    if args.mean == 'offset':
        live_any = weights.sum(axis=0) > 0
        log('left the shared part of the observer-frame mean IN the data,'
            f' {float(np.std(common[live_any])):.4g} rms, for the Earth'
            ' block to describe')
    if means.shape[0] > 1 and not iterate and args.mean != 'star':
        both = np.ones(n_pixels, dtype=bool)
        for value in parity_groups:
            both &= weights[parity == value].sum(axis=0) > 0
        if both.any():
            offset_rms = float(np.std((means[0] - means[1])[both]))
        else:
            offset_rms = np.nan
        log('subtracted one mean per parity; the even/odd offset it'
            f' removed is {offset_rms:.4g} rms over the {int(both.sum())}'
            ' columns both cover')
    # ONE scratch array of (rows, columns), made here and reused by every step
    # that needs one: the two basis updates, the re-weighting and the scoring.
    # Each of them allocating its own would cost one more array the size of
    # the data itself, every time.
    scratch_location = f'in a mapped file in {spill}' if spill else 'in memory'
    log(f"the sweeps' scratch array, {n_spectra} x {n_pixels} float64:"
        f' {8 * n_spectra * n_pixels / 1e9:.1f} GB {scratch_location}')
    work = workspace((n_spectra, n_pixels), np.float64, spill, tag='work')
    tick = time.time()
    chi2_null = weighted_power(data, weights, chunk)
    mean_kind = ('per-parity means of both frames' if iterate
                 else "star's spectrum per parity" if args.mean == 'star'
                 else 'observer-frame mean')
    log(f'after the {mean_kind} as well:'
        f' {chi2_null / chi2_raw:.4f} of the raw weighted variance left'
        f' (scored in {time.time() - tick:.1f} s)')
    if args.clip > 0:
        log(f'soft clip at {args.clip:.1f} sigma, local per wavelength'
            ' column')

    # Random orthonormal start. Orthonormal because the update steps
    # re-orthonormalise anyway and starting inside the constraint set
    # avoids a first iteration spent getting there; random because the
    # fit converges in a dozen iterations from anywhere, so a cleverer
    # seed buys nothing and would tie the result to whatever produced
    # it. The seed is fixed, so a rerun with the same cube and options
    # reproduces the same basis.
    rng = np.random.default_rng(0)
    star_components = np.linalg.qr(
        rng.normal(size=(n_pixels, args.n_star)))[0].T.copy()
    observer_components = np.linalg.qr(
        rng.normal(size=(n_pixels, args.n_earth)))[0].T.copy()
    log('starting from a random orthonormal basis, seed fixed so a'
        ' rerun on the same cube reproduces it')
    if frozen is not None:
        observer_components = observer_components_frozen

    # The velocity column of joint_coeffs. `a_lin` is the star model it is
    # linearised around, so there is none to build on the very first solve and
    # the term joins from the second one on, which is also when there is
    # anything for it to describe. With the term off it stays None throughout
    # and every solve is the plain one, components only.
    velocity_term = bool(getattr(args, 'velocity_term', False))
    a_lin = None
    alpha = np.zeros(n_spectra)
    alpha_prev = alpha
    velocity_mask = None
    if velocity_term:
        # Where the shift is allowed to be measured: inside a photometric band
        # and clear of tellurics. Both halves matter. The bands are LBL's
        # (lbl.core.astro.bands, u to K) and one the grid does not reach is
        # skipped, so an instrument that does not cover K drops it without
        # anyone remembering to; and a column whose transmission collapses on a
        # bad night is a column where the flux is atmosphere, the star model is
        # least trustworthy, and a velocity fitted there is fitted to the wrong
        # thing.
        from . import grids as _grids
        from .config import DEFAULTS as _D
        cfg_dom = {}
        if args.config:
            from .config import load_config as _load
            cfg_dom = (_load(args.config).get('domain') or {})
        bands = cfg_dom.get('bands') or _D['domain']['bands']
        band_ok, used = _grids.band_mask(grid, bands)
        threshold = float(
            getattr(args, 'velocity_min_transmission', 0.95) or 0)
        clean = clean_columns(args.cube, threshold) if threshold > 0 else None
        velocity_mask = band_ok if clean is None else (band_ok & clean)
        live = weights0.sum(axis=0) > 0
        if clean is not None:
            transmission_desc = (
                f' transmission above {threshold:.2f} in 90% of exposures')
        else:
            transmission_desc = ' (no transmission in the cube)'
        live_fraction = (100.0 * (velocity_mask & live).sum()
                          / max(int(live.sum()), 1))
        log(f'shift measured on {int((velocity_mask & live).sum())} of'
            f' {int(live.sum())} columns: bands {"+".join(used)},'
            f'{transmission_desc}, and {live_fraction:.0f}% of the grid'
            ' survives both', 'value')
        velocity_mask = velocity_mask.astype(np.float64)
    if velocity_term:
        log('fitting one velocity per exposure alongside the components,'
            ' as the derivative of the reconstructed star: it keeps the'
            " star's own motion out of the observer block, which would"
            ' otherwise describe it and the correction would then'
            ' divide it back out of the flux',
            'info')
    else:
        log("velocity term OFF: whatever the star's own motion leaves in the"
            ' residual is free to end up in the observer block, and to be'
            ' divided out of the corrected flux with it', 'warn')
    log('each sweep solves the coefficients of both blocks jointly, then'
        f' updates each basis; on {n_spectra} rows x {n_pixels} samples'
        ' that is minutes, and one line is printed at the end of each')

    # This alternation is NOT guaranteed to decrease chi2, and on real data it
    # may not: it can peak after a few iterations and then degrade while the
    # condition number runs away. Two approximations are responsible: the
    # diagonal stand-in for S_n^T W_n S_n in update_star (with the grid star
    # basis; the spline one solves its normal equations exactly), and the
    # re-orthonormalisation after each M-step. So the best iterate is kept
    # rather than the last one, and the fit stops once it has clearly turned
    # over.
    rejected = (held.copy() if held is not None
                else np.zeros(n_spectra, dtype=bool))
    # THE NOISE MODEL (pca2d.noise): after the first round, the noise its
    #   residuals show replaces the photon sigma in the weights, and the fit
    #   goes on from where it is. One round more than the MAD cut alone
    noise_pending = bool(getattr(args, 'noise_model', False))
    noise_model = None
    mad_done = 0
    for mad_round in range(int(args.max_mad_rounds) + 1 + int(noise_pending)):
        best = None
        best_chi2 = best_at = None
        worse = 0
        prev_chi2, flat = None, 0
        hit = 0.0
        # carried between iterations, see the clip step
        star_coeffs_prev = earth_coeffs_prev = None
        # what the last sweep will have down-weighted, for the correction:
        # None as long as the loop has not clipped (sweep 0, or clip off)
        last_clip = None
        # A sweep on a few hundred exposures takes minutes. There is no bar
        # over the sweeps: each phase INSIDE a sweep has its own, labelled
        # "sweep N: <phase>", which vanishes when the phase ends, and the
        # sweep's one-line summary is printed once they are all gone, so
        # nothing draws over it. A slow sweep and a wedged one still look
        # different, which is what the bars are for.
        for iteration in range(args.iters):
            _set_label(f'sweep {iteration}')
            # Re-weight before fitting, using the model as it stands.
            # Iteration 0 has no model yet, so the residual is the data
            # itself, which is the right thing: it catches cosmics and
            # flares against the template before the components ever
            # see them.
            if args.clip > 0:
                # The coefficients this needs are the ones the previous
                # iteration ended on: same star_components, same
                # observer_components, same weights, so solving again
                # returns the same numbers. Reusing them removes one of
                # the four coefficient solves per iteration, which is the
                # single most expensive call in the loop. Only iteration 0
                # has nothing to reuse.
                if star_coeffs_prev is None:
                    star_coeffs_prev, earth_coeffs_prev, alpha_prev, _ = (
                        joint_coeffs(
                            data, weights, star_components,
                            observer_components, shifter, delta,
                            chunk=chunk, exposure=tie, velocity_from=a_lin,
                            velocity_mask=velocity_mask,
                            star_mean=star_mean,
                            desc='re-weighting, coefficients'))
                # the residual straight into the workspace: `star_model(...)
                # + earth_coeffs @ observer_components` and then
                # `data - model` is three arrays of this shape for one
                # that is used once
                _chi2, resid_prev = model_residual(
                    data, star_components, observer_components,
                    star_coeffs_prev, earth_coeffs_prev, shifter, delta,
                    chunk, alpha=alpha_prev, velocity_mask=velocity_mask,
                    star_mean=star_mean, out=work)
                # stored as weights0 and the samples the clip changed: a
                # float64 array of the cube's size otherwise, the largest
                # one a sweep would hold
                weights, hit = clip_weights(
                    weights0, resid_prev, clip=args.clip, sparse=True,
                    desc='re-weighting, clip')
                # WHAT THE LOOP CONCLUDED, kept for the correction. Were the
                # factor recomputed and thrown away at every sweep, the
                # corrected files would know nothing of what the fit had
                # given up describing: a sample judged unfit to constrain the
                # model would still be handed to LBL, corrected by a model it
                # had not helped build. Sparse: typically well under one
                # sample in a hundred.
                last_clip = weights

            # ---- E-step: coefficients for both blocks at fixed bases --------
            # Solved JOINTLY, never one block then the other. The off-diagonal
            # part of the normal matrix is the overlap between the carried star
            # basis and the fixed Earth basis, and it is exactly what lets the
            # fit attribute a feature to one frame rather than the other. Solve
            # the blocks separately and each one claims whatever it can reach.
            tick = time.time()
            star_coeffs, earth_coeffs, alpha, cond = joint_coeffs(
                data, weights, star_components, observer_components,
                shifter, delta, chunk=chunk, exposure=tie,
                velocity_from=a_lin, velocity_mask=velocity_mask,
                star_mean=star_mean, desc='coefficients')
            a_lin = star_coeffs if velocity_term else None
            t_coeff = time.time() - tick

            # ---- M-step: one basis, then re-solve, then the other -----
            # The re-solve in the middle is not optional. update_earth
            # needs the coefficients that go with the basis update_star
            # has just produced; feeding it the stale ones makes the
            # second update fit a residual that no longer exists, and
            # the alternation stops descending.
            tick = time.time()
            if args.order == 'star_first':
                star_components = update_star(
                    data, weights, star_components, observer_components,
                    star_coeffs, earth_coeffs, shifter, delta, chunk,
                    work=work, alpha=alpha, velocity_mask=velocity_mask,
                    star_mean=star_mean, star_fwhm=star_fwhm)
                star_coeffs, earth_coeffs, alpha, _ = joint_coeffs(
                    data, weights, star_components, observer_components,
                    shifter, delta, chunk=chunk, exposure=tie,
                    velocity_from=a_lin, velocity_mask=velocity_mask,
                    star_mean=star_mean, desc='coefficients')
                a_lin = star_coeffs if velocity_term else None
                if frozen is None:
                    observer_components = update_earth(
                        data, weights, star_components,
                        observer_components, star_coeffs, earth_coeffs,
                        shifter, delta, chunk, work=work, alpha=alpha,
                        velocity_mask=velocity_mask, star_mean=star_mean)
            else:
                if frozen is None:
                    observer_components = update_earth(
                        data, weights, star_components,
                        observer_components, star_coeffs, earth_coeffs,
                        shifter, delta, chunk, work=work, alpha=alpha,
                        velocity_mask=velocity_mask, star_mean=star_mean)
                star_coeffs, earth_coeffs, alpha, _ = joint_coeffs(
                    data, weights, star_components, observer_components,
                    shifter, delta, chunk=chunk, exposure=tie,
                    velocity_from=a_lin, velocity_mask=velocity_mask,
                    star_mean=star_mean, desc='coefficients')
                a_lin = star_coeffs if velocity_term else None
                star_components = update_star(
                    data, weights, star_components, observer_components,
                    star_coeffs, earth_coeffs, shifter, delta, chunk,
                    work=work, alpha=alpha, velocity_mask=velocity_mask,
                    star_mean=star_mean, star_fwhm=star_fwhm)
            t_basis = time.time() - tick

            star_coeffs, earth_coeffs, alpha, cond = joint_coeffs(
                data, weights, star_components, observer_components,
                shifter, delta, chunk=chunk, exposure=tie,
                velocity_from=a_lin, velocity_mask=velocity_mask,
                star_mean=star_mean, desc='coefficients')
            a_lin = star_coeffs if velocity_term else None
            # these are what the next iteration's clip step would recompute
            star_coeffs_prev, earth_coeffs_prev = star_coeffs, earth_coeffs
            # scored on weights0: the clip weights change every iteration,
            # so scoring on them would be a moving target and the
            # monotonicity check meaningless.
            # A chunk of rows at a time, and the residual kept only when the
            # means step below is going to want it: spelled as one expression
            # this is five arrays of (rows, columns) for one number.
            chi2, model = model_residual(
                data, star_components, observer_components, star_coeffs,
                earth_coeffs, shifter, delta, chunk, alpha=alpha,
                velocity_mask=velocity_mask, star_mean=star_mean,
                weights=weights0, out=work if iterate else None)
            if iterate:
                # the components' residual, which centring leaves as it is;
                # centred before the state is kept, so that the kept state has
                # its static content in the means, where the next step of the
                # means has to find it. model_residual already handed back
                # data - model, so `model` here IS that residual.
                good_rows = (~rejected) & (weights0.sum(axis=1) > 0)
                star_coeffs, earth_coeffs = center_blocks(
                    data, star_coeffs, earth_coeffs, star_components,
                    observer_components, templates, means, group, shifter,
                    delta, chunk, good_rows, weights=weights0)
                star_coeffs_prev, earth_coeffs_prev = (
                    star_coeffs, earth_coeffs)
                a_lin = star_coeffs if velocity_term else None
            flag = ''
            if best_chi2 is None or chi2 < best_chi2:
                best_chi2, best_at = chi2, iteration
                worse = 0
            else:
                worse += 1
                flag = f'   <- worse than iter {best_at}'
                # the last sweep the patience allows: the fit stops on it
                if worse >= int(args.patience):
                    flag += ', we have converged'
            # what is kept: the iterate of lowest chi2, or, with --keep last,
            # whichever ran last; the stopping rule counts against the best
            # either way
            if best_at == iteration or args.keep == 'last':
                best = (chi2, star_components.copy(),
                        observer_components.copy(), iteration,
                        templates.copy(), means.copy())
            step = ''
            if iterate:
                tick = time.time()
                for _ in range(MEAN_SWEEP_ROUNDS):
                    step_t, step_o = update_means(
                        data, weights, templates, means, group, shifter, delta,
                        chunk, resid=model,
                        desc='per-parity means, both frames')
                step = f'  means moved {step_t:.1e}/{step_o:.1e}'
                t_basis += time.time() - tick
            del model
            # `data` here is already template- and mean-subtracted, so
            # this chi2 is the residual of the *full* model and can be
            # quoted against chi2_raw.
            shift = ''
            if velocity_term:
                velocity = shift_velocity(
                    -alpha[~rejected], dv) * 1000.0                      # m/s
                if velocity.size:
                    velocity_rms = mad_to_sigma * np.median(
                        np.abs(velocity - np.median(velocity)))
                else:
                    velocity_rms = 0.0
                shift = f'  shift {velocity_rms:.1f} m/s rms'
            # left/raw keeps a digit more than seems necessary: convergence is
            # read off it, and on a fit that settles slowly four decimals can
            # hold it still for several sweeps in a row, which says "stopped"
            # for something still moving. The rest to the digits that are
            # read (R2 to three), and the sweep
            # number as wide as the last one, so that iter 9 and iter 10
            # keep the columns aligned
            iter_width = len(str(max(int(args.iters) - 1, 0)))
            log(f'  iter {iteration:{iter_width}d}'
                f'  R2={1 - chi2 / chi2_null:.3f}'
                f'  left/raw={chi2 / chi2_raw:.5f}'
                f'  clipped={100 * hit:.2f}%'
                f'  cond(A) med/max {np.median(cond):.1f}/{cond.max():.1f}'
                f'{shift}{step}  [{t_coeff:.1f}s coeff, {t_basis:.1f}s'
                f' bases]{flag}')
            # With the means iterated chi2 descends and settles, rather than
            # turning over, and a settled fit gains nothing from more sweeps
            settling = (
                iterate and prev_chi2 is not None
                and 0 <= prev_chi2 - chi2 < 1e-4 * chi2)
            if settling:
                flat += 1
            else:
                flat = 0
            prev_chi2 = chi2
            if flat >= 2:
                log('  we have converged: chi2 has settled, less than'
                    ' 0.01% per sweep twice in a row; stopping at'
                    f' iteration {iteration}')
                break
            if worse >= int(args.patience):
                kept = (' (the last, --keep last)'
                       if args.keep == 'last' else '')
                log('  chi2 has turned over; stopping and keeping'
                    f' iteration {best[3]}{kept}')
                break
        _set_label(None)

        chi2, star_components, observer_components, best_iter = best[:4]
        if iterate:
            # back to the means of the kept iterate, the data following
            # them
            restore_means(data, templates, means, best[4], best[5],
                          group, shifter, delta, chunk, weights=weights0)
        log(f'  best iterate: {best_iter}, R2 = {1 - chi2 / chi2_null:.6f},'
            f' {chi2 / chi2_raw:.4f} of the raw weighted variance left')

        # ---- the noise model: once, after the first round -----------------
        reweighted = False
        if noise_pending:
            noise_pending = False
            star_coeffs_now, earth_coeffs_now, alpha_now, _ = joint_coeffs(
                data, weights, star_components, observer_components,
                shifter, delta, chunk=chunk, exposure=tie,
                velocity_from=a_lin, velocity_mask=velocity_mask,
                star_mean=star_mean, desc='noise model, coefficients')
            model_residual(
                data, star_components, observer_components,
                star_coeffs_now, earth_coeffs_now, shifter, delta, chunk,
                alpha=alpha_now, velocity_mask=velocity_mask,
                star_mean=star_mean, out=work)
            n_params = (np.shape(star_components)[0]
                        + np.shape(observer_components)[0] + 2
                        + int(bool(velocity_term)))
            noise_model = noise_from_fit(args.cube, work, weights0, n_params,
                                         weighting, args.min_snr_frac)
            if noise_model is None:
                log('  noise model: too few weighted samples to measure it;'
                    ' the photon weights stay', 'warn')
            else:
                _, _, weights_new, _ = load_cube(
                    args.cube, min_snr_frac=args.min_snr_frac,
                    dtype=np.dtype(args.dtype), spill=spill,
                    noise_model=noise_model, weights_only=True, **weighting)
                weights_new[rejected] = 0.0
                with np.errstate(invalid='ignore', divide='ignore'):
                    change = np.nanmedian(np.where(
                        weights0 > 0, weights_new / weights0,
                        np.nan)[:, ::97])
                log('  noise model from the residuals: var(ln f) = alpha'
                    f' sigma^2 + modal + additive sigma^4;'
                    f' {noise_model.describe()}. Median weight now'
                    f' {change:.2f} of the photon one; fitting again with'
                    ' these weights', 'value')
                chi2_before = chi2_null
                weights0[...] = weights_new
                del weights_new
                weights = weights0
                chi2_null = weighted_power(data, weights0, chunk)
                # the raw variance in the same weights (the data before the
                #   means are gone): scaled as the null one was
                chi2_raw = chi2_raw * chi2_null / chi2_before
                reweighted = True

        # ---- MAD cut: retire a spectrum the components disagree about ------
        # After the fit, not before: an outlier is only definable against the
        # other spectra's coefficients, which is what the fit just produced.
        # The rejected rows keep their place in every array and simply lose
        # their weight, so nothing downstream has to be re-indexed and
        # joint_coeffs leaves their coefficients at zero of its own accord.
        if args.max_mad <= 0 or mad_done == int(args.max_mad_rounds):
            if reweighted:
                continue
            break
        mad_done += 1
        star_coeffs_now, earth_coeffs_now, _, _ = joint_coeffs(
            data, weights, star_components, observer_components, shifter,
            delta, chunk=chunk, exposure=tie, velocity_from=a_lin,
            velocity_mask=velocity_mask, star_mean=star_mean)
        fresh = mad_outliers(np.hstack([star_coeffs_now, earth_coeffs_now]),
                             parity, args.max_mad, rejected)
        if not fresh.any():
            log(f'  MAD cut at {args.max_mad:.1f} sigma: nothing left to'
                ' reject')
            if reweighted:
                continue
            break
        rejected |= fresh
        log(f'  MAD cut at {args.max_mad:.1f} sigma: rejecting'
            f' {int(fresh.sum())} rows ({count_exposures(meta, fresh)}'
            f' exposures) this round, {int(rejected.sum())} of {n_spectra}'
            f' rows in total ({100 * rejected.mean():.1f}%); refitting')
        weights0[fresh] = 0.0
        weights = weights0
        data[fresh] = 0.0
        # the per-parity mean moved when those rows left; take out the
        # difference, and in offset mode only the part of that difference that
        # separates the parities, so the shared term stays in the data. With
        # --mean iterate the next round's sweeps re-estimate both means anyway.
        # --mean star keeps no observer mean to move, and its star spectra are
        # a median, which a handful of retired rows does not shift
        if not iterate and args.mean != 'star':
            residual_means, _ = parity_means(data, weights0, parity)
            if args.mean == 'offset':
                residual_means = residual_means - residual_means.mean(axis=0)
            subtract_means(data, residual_means, group)
            zero_unweighted(data, weights0)
            means = means + residual_means
        chi2_raw = float(chi2_raw_rows[~rejected].sum())
        # in the fit's chunks, as the first chi2_null was, rather than a
        # product and a square of the cube's size each
        chi2_null = weighted_power(data, weights0, chunk)

    chi2, star_components, observer_components, best_iter = best[:4]
    if rejected.any():
        log(f'  MAD cut kept {n_spectra - int(rejected.sum())} of'
            f' {n_spectra} rows; {int(rejected.sum())} rows from'
            f' {count_exposures(meta, rejected)} exposures rejected at'
            f' {args.max_mad:.1f} sigma')

    if args.leakage:
        to_earth, to_star = leakage(data, weights, star_components,
                                    observer_components, shifter, delta,
                                    chunk)
        log(f'  leakage star -> Earth block:'
            f' {np.array2string(np.round(to_earth, 4))}', 'value')
        log(f'  leakage Earth -> star block:'
            f' {np.array2string(np.round(to_star, 4))}', 'value')

    # ------------------------------------------------------- outputs -------
    star_coeffs, earth_coeffs, alpha, _ = joint_coeffs(
        data, weights, star_components, observer_components, shifter, delta,
        chunk=chunk, exposure=tie, velocity_from=a_lin,
        velocity_mask=velocity_mask, star_mean=star_mean)
    star_components_prepared = shifter.prepare(star_components)
    power_star = block_power(
        weights, star_coeffs,
        lambda chunk_start, chunk_stop: shifter.carry(
            star_components_prepared, delta[chunk_start:chunk_stop]))
    power_earth = block_power(
        weights, earth_coeffs,
        lambda chunk_start, chunk_stop: observer_components)
    star_components, star_coeffs, power_star = tidy_block(
        star_components, star_coeffs, power_star)
    # a frozen basis keeps its order and signs: its amplitudes are then
    #   those of the basis' components, comparable to the training's
    if frozen is None:
        observer_components, earth_coeffs, power_earth = tidy_block(
            observer_components, earth_coeffs, power_earth)

    sig_formal, sig_scaled, chi2_red, sig_vel = coefficient_errors(
        data, weights0, star_components, observer_components, shifter,
        delta, star_coeffs, earth_coeffs, chunk, exposure=tie,
        alpha=alpha if velocity_term else None,
        velocity_mask=velocity_mask, star_mean=star_mean)
    n_star = star_coeffs.shape[1]
    log(f'  median reduced chi2 per spectrum: {np.nanmedian(chi2_red):.3f}'
        '   (1.0 would mean the noise model is exactly right)')
    log('  median error scaling sqrt(chi2_red):'
        f' {np.nanmedian(np.sqrt(chi2_red)):.3f}')
    with np.errstate(invalid='ignore', divide='ignore'):
        snr_star = np.nanmedian(
            np.abs(star_coeffs) / sig_scaled[:, :n_star], axis=0)
        snr_earth = np.nanmedian(
            np.abs(earth_coeffs) / sig_scaled[:, n_star:], axis=0)
    log('  median |coefficient| / sigma, star block :'
        f' {np.array2string(snr_star, precision=1)}')
    log('  median |coefficient| / sigma, Earth block:'
        f' {np.array2string(snr_earth, precision=1)}')

    os.makedirs(args.outdir, exist_ok=True)
    bjd = np.asarray(meta['bjd'], dtype=float)
    table = Table()
    table['filename'] = meta['filename']
    table['bjd'] = bjd
    table['berv'] = np.asarray(meta['berv'], dtype=float)
    # with orbits, berv is the star's frame; the BERV itself and the
    #   companions' velocity beside it (readers.star_frame)
    for key in ('berv_bary', 'vstar'):
        if key in getattr(meta, 'colnames', meta):
            table[key] = np.asarray(meta[key], dtype=float)
    table['airmass'] = np.asarray(meta['airmass'], dtype=float)
    table['snr_band'] = np.asarray(meta['snr_band'], dtype=float)
    table['chi2_red'] = chi2_red
    table['rejected'] = rejected      # MAD cut; their coefficients are zeros
    for star_it in range(star_coeffs.shape[1]):
        # star-frame block
        table[f'a{star_it + 1}'] = star_coeffs[:, star_it]
        # 1-sigma, chi2-scaled
        table[f'ea{star_it + 1}'] = sig_scaled[:, star_it]
    for earth_it in range(earth_coeffs.shape[1]):
        # observer-frame block
        table[f'b{earth_it + 1}'] = earth_coeffs[:, earth_it]
        table[f'eb{earth_it + 1}'] = sig_scaled[:, n_star + earth_it]
    if velocity_term:
        # the shift the fit absorbed rather than let the observer block have.
        # In pixels because that is what the solve works in, and in m/s because
        # that is what it means, read back through the relativistic Doppler
        # (grids.shift_velocity). The star moved by -alpha samples
        # (velocity_column), so a receding star is positive, as every velocity
        # of LBL. Its error is the derivative there: dv km/s per pixel, to
        # 1e-13 at these few pixels.
        table['alpha'] = alpha
        table['vrad_fit'] = shift_velocity(-alpha, dv) * 1000.0
        table['evrad_fit'] = sig_vel * dv * 1000.0
        velocity = shift_velocity(-alpha[~rejected], dv) * 1000.0
        if velocity.size:
            worst_velocity = velocity[np.argmax(np.abs(velocity))]
        else:
            worst_velocity = 0.0
        velocity_rms = mad_to_sigma * np.median(
            np.abs(velocity - np.median(velocity)))
        log(f'  velocity absorbed by the shift term: {velocity_rms:.1f}'
            f' m/s rms, median {np.median(velocity):+.1f}, worst'
            f' {worst_velocity:+.1f}', 'value')
    csv_path = os.path.join(args.outdir, 'coefficients.csv')
    table.write(csv_path, format='csv', overwrite=True)
    log(f'  wrote {csv_path}')

    log('  star  block weighted variance share:'
        f' {np.array2string(100 * power_star / chi2_null, precision=2)}')
    log('  Earth block weighted variance share:'
        f' {np.array2string(100 * power_earth / chi2_null, precision=2)}')
    # the ancillary quantities, gathered once and stored in the archive so that
    # --replot can redraw the correlation matrix on its own
    from .plotting import ancillary_table, source_directory
    anc_labels, anc_values = ancillary_table(
        meta, [os.path.basename(str(v)) for v in meta['filename']],
        source_dir=source_directory(args.cube), cube_path=args.cube)

    mean = means[0] if means.shape[0] == 1 else np.average(
        means, axis=0,
        weights=[np.sum(parity == group_value)
                 for group_value in parity_groups])
    npz_path = os.path.join(args.outdir, 'fit.npz')
    from .provenance import stamp as code_stamp
    # the last sweep's factor, as (row, column, factor): what the correction
    # reads to mask below correct.weight_floor
    clip_rows, clip_cols, clip_factor = _clip_triplet(last_clip)
    weighting_keys = (
        ('min_pixel_snr', 'min_pixel_snr'),
        ('ln_clip_low', 'ln_clip_low'),
        ('ramp_zero', 'ramp_zero'),
    )
    weighting_settings = {
        name: np.nan if weighting[key] is None else float(weighting[key])
        for name, key in weighting_keys
    }
    np.savez_compressed(
        npz_path, bjd=bjd, a=star_coeffs, b=earth_coeffs,
        P=star_components, Q=observer_components, alpha=alpha,
        # the weights' settings, NaN for one not set
        **weighting_settings,
        clip_rows=clip_rows, clip_cols=clip_cols,
        clip_factor=clip_factor, clip_nsig=float(args.clip),
        # the noise model the weights came from, for every
        #   later reader of the cube (fit_weight_settings)
        **(noise_model.arrays() if noise_model is not None
           else {}),
        velocity_term=bool(velocity_term),
        anc_labels=np.asarray(anc_labels, dtype='U32'),
        anc_values=np.asarray(anc_values, dtype=float),
        power_star=power_star, power_earth=power_earth,
        chi2_null=chi2_null, chi2_raw=chi2_raw,
        best_iter=best_iter, template=template, mean=mean,
        means=means, parity=parity,
        used_template=bool(args.template),
        # the parity groups (2 x member + parity) whose star
        #   is another star's template: the rows' own
        #   `parity` says which rows they are
        external_parities=np.asarray(
            parity_groups)[external_templates],
        sigma_formal=sig_formal, sigma_scaled=sig_scaled,
        chi2_red=chi2_red, rejected=rejected,
        max_mad=float(args.max_mad), chi2_best=chi2, grid=grid,
        tied=bool(args.tie_parities), dv=dv,
        filename=np.asarray(meta['filename'], dtype='U64'),
        berv=np.asarray(meta['berv'], dtype=float),
        # how many spectra each row holds: 1 unless the night
        # was coadded. Without it a --replot cannot tell a
        # nightly-stacked fit from a fit of single exposures,
        # and would label its nights as exposures
        n_exposures=np.asarray(
            meta['n_exposures']
            if 'n_exposures' in meta.colnames
            else np.ones(len(meta)), dtype=float),
        mean_mode=str(args.mean),
        # R the star side was smoothed to; 0 when it was not
        star_resolution=float(
            getattr(args, 'star_resolution', None) or 0),
        # the FWHM, in samples, the star side was smoothed to
        star_fwhm=int(star_fwhm or 0),
        # how the star side was carried and updated
        star_basis=str(getattr(args, 'star_basis', None)
                       or 'spline'),
        # the pca2d commit that made the fit, + if modified
        pca2d_code=code_stamp(),
        # the frozen observer basis, if there was one
        earth_basis=str(frozen.name if frozen else ''),
        earth_basis_id=str(frozen.ident if frozen else ''),
        # the star-frame spectra per parity, from
        # --mean iterate or --mean star; every reader
        # takes them from here
        **({'templates': templates}
           if star_mean is not None else {}))
    log(f'  wrote {npz_path} (re-plot without refitting)')

    # the rejected rows carry zero weight, so their coefficients are zeros and
    # plotting them would draw a spurious line on the axis
    keep = ~rejected
    plot_coeffs(bjd[keep], star_coeffs[keep], earth_coeffs[keep],
                power_star, power_earth, chi2_null,
                os.path.join(args.outdir, 'coefficients_vs_time.pdf'),
                star_err=sig_scaled[keep][:, :n_star],
                earth_err=sig_scaled[keep][:, n_star:],
                longitude=night_longitude(args))
    plot_variance(power_star, power_earth, chi2_null, chi2,
                  os.path.join(args.outdir, 'variance.pdf'))
    write_variance_table(power_star, power_earth, chi2_null, chi2,
                         os.path.join(args.outdir, 'variance.csv'))
    plot_components(grid, star_components, observer_components, power_star,
                    power_earth, chi2_null,
                    os.path.join(args.outdir, 'components.pdf'))
    found = correlate_and_plot(
        args.outdir, star_coeffs[keep], earth_coeffs[keep], anc_labels,
        anc_values[:, keep] if len(anc_labels) else anc_values,
        title=exposures_label(table['filename'], keep, _per_row(table),
                              row_unit(meta)))
    rho, comps = found if found else (None, [])
    live_fit_plot(args.outdir, power_star, power_earth, chi2_null, rho, comps,
                  anc_labels)
    write_components_fits(
        os.path.join(args.outdir, 'twoframe_components.fits'),
        grid, star_components, observer_components, template, means,
        power_star, power_earth,
        chi2_null, chi2, table, dv, tied=bool(args.tie_parities),
        max_mad=float(args.max_mad),
        frame='observer', highpass='log_sub',
        weights=weights0, parity=parity,
        templates=templates if star_mean is not None else None,
        mean_mode=str(args.mean),
        earth_basis=str(frozen.name if frozen else ''),
        earth_basis_id=str(frozen.ident if frozen else ''))
    # the mapped arrays go with the run that made them: they are scratch, they
    # are the size of the cube, and a folder of them left behind fills a disk
    if spill:
        for array in (work, data, weights0):
            try:
                drop_workspace(array)
            except Exception:                                 # noqa: BLE001
                pass
        log(f'removed the mapped workspace in {spill}')

    # Nothing, on purpose. This is a console_script entry point, so whatever it
    # returns is handed to sys.exit: returning the two bases would print a
    # pair of arrays and exit 1 on a successful fit, so that nothing could be
    # chained after it and a `set -e` script would stop at the first one.
    return None


if __name__ == '__main__':
    main()
