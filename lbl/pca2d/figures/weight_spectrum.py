#!/usr/bin/env python
"""Which parts of the spectrum actually drive the fit, and do they drive the RVs.

    python -m lbl.pca2d.figures.weight_spectrum --cube <cube> --fit <fit.npz> \
        --mask lbl/masks/<the object's LBL mask>.fits \
        --out outputs/<object>/<tag>/weight_spectrum.pdf

A weighted fit is not democratic. A tenth of the columns can carry half the
weight, and if they do, that tenth is what the components describe, whatever the
rest of the spectrum looks like. This figure says where the weight is, where
each block's power ends up, and, when an LBL mask is given, where the velocities
come from.

The overlay of the last two is the point. The PCA and LBL both weight by their
own idea of the noise, and if they disagree about which region is informative,
then the correction is being applied where the velocities are not measured.
With photon-noise weights alone, for instance, the star block can put nearly
all of its weighted power in one band while LBL takes most of its lines from
another; the overlap in the last panel measures how far the two agree.
"""

from __future__ import annotations

import argparse
import os
from typing import Optional, Sequence, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from lbl.pca2d.grids import pixel_shift
from lbl.pca2d.logger import log
from lbl.pca2d.plotting import rows_of
from lbl.pca2d.twoframe import LanczosShifter, fit_weight_settings, load_cube


def parse_args(argv: Optional[Sequence[str]] = None
               ) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cube', required=True)
    parser.add_argument('--fit', required=True)
    parser.add_argument('--mask', default=None,
                         help='an LBL mask, to overlay where the'
                              ' velocities come from')
    parser.add_argument('--bin', type=float, default=20.0,
                         help='binning in nm')
    parser.add_argument('--out', required=True)
    return parser.parse_args(argv)


def binned(grid: np.ndarray, values: np.ndarray, step: float,
           how: str = 'sum') -> Tuple[np.ndarray, np.ndarray]:
    """Bin a per-column quantity. `sum` for extensive things like weight and
    power, `mean` for intensive ones like coverage, which is a fraction and
    would otherwise grow with the number of columns in the bin."""
    edges = np.arange(grid[0], grid[-1] + step, step)
    idx = np.clip(np.digitize(grid, edges) - 1, 0, edges.size - 2)
    total = np.bincount(idx, weights=values, minlength=edges.size - 1)
    if how == 'mean':
        count = np.bincount(idx, minlength=edges.size - 1)
        total = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return 0.5 * (edges[:-1] + edges[1:]), total


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    # the cube whole, then the rows the FIT used: its own list is the
    # authority, and re-deriving the selection would tie the figure to the
    # signal-to-noise cut as it is now rather than to the one the fit was
    # made with
    fit = np.load(args.fit)
    grid, data, weights, meta = load_cube(args.cube, min_snr_frac=0.0,
                                           **fit_weight_settings(fit))
    select = rows_of(meta, fit)
    if select is not None:
        data, weights, meta = data[select], weights[select], meta[select]
    star_basis, earth_basis, star_coeffs, earth_coeffs = (
        fit['P'], fit['Q'], fit['a'], fit['b'])
    velocity_shift = float(fit['dv'])
    delta = -pixel_shift(np.asarray(fit['berv'], dtype=float),
                          velocity_shift)
    shifter = LanczosShifter(
        data.shape[1], half_width=8,
        max_shift=int(np.ceil(np.abs(delta).max())) + 2)

    # weighted power each block puts on each column, which is what decides
    # what the components describe. With NO star component (n_star 0, the
    # default), there is no star block to weigh, and the einsum would be asked
    # to contract a zero-length axis: the star's power is left at zero.
    star = np.zeros(data.shape[1])
    if star_basis.ndim == 2 and star_basis.shape[0]:
        prepared = shifter.prepare(star_basis)
        for start in range(0, data.shape[0], 32):
            stop = min(start + 32, data.shape[0])
            carried = shifter.carry(prepared, delta[start:stop])
            star += np.einsum(
                'nm,nkm->m', weights[start:stop],
                (star_coeffs[start:stop, :, None] * carried) ** 2)
    earth = np.einsum('nm,nm->m', weights,
                       (earth_coeffs @ earth_basis) ** 2)

    bin_centers, weight_total = binned(grid, weights.sum(axis=0), args.bin)
    _, star_power = binned(grid, star, args.bin)
    _, earth_power = binned(grid, earth, args.bin)
    coverage = (weights > 0).sum(axis=0) / max(data.shape[0], 1)
    _, coverage_binned = binned(grid, coverage, args.bin, how='mean')

    lines = None
    if args.mask and os.path.exists(args.mask):
        from astropy.io import fits
        mask_table = fits.getdata(args.mask, 1)
        names = mask_table.dtype.names or []
        for column_name in ('ll_mask_s', 'wavelength', 'wave', 'll'):
            if column_name in names:
                mask_wavelengths = np.asarray(
                    mask_table[column_name], dtype=float)
                _, lines = binned(grid, np.zeros_like(grid), args.bin)
                lines, _ = np.histogram(
                    mask_wavelengths,
                    bins=np.arange(grid[0], grid[-1] + args.bin, args.bin))
                break

    dim_panels = 4 if lines is not None else 3
    fig, axes = plt.subplots(dim_panels, 1,
                              figsize=(8.4, 2.0 * dim_panels + 1.0),
                              sharex=True)

    axis = axes[0]
    axis.fill_between(bin_centers,
                       100 * weight_total / weight_total.sum(),
                       color='#1f4e9c', alpha=0.75, lw=0)
    axis.set_ylabel(f'weight\n(% per {args.bin:.0f} nm)', fontsize=8)
    order = np.argsort(-weight_total)
    cum = np.cumsum(weight_total[order]) / weight_total.sum()
    half = bin_centers[order][:np.searchsorted(cum, 0.5) + 1]
    axis.set_title(
        f'half the weight comes from {half.min():.0f}-'
        f'{half.max():.0f} nm; {half.size} of {bin_centers.size}'
        ' bins carry it', fontsize=9)

    axis = axes[1]
    axis.fill_between(bin_centers,
                       100 * star_power / max(star_power.sum(), 1e-30),
                       color='0.3', alpha=0.8, lw=0, label='star block')
    axis.plot(bin_centers,
              100 * earth_power / max(earth_power.sum(), 1e-30),
              color='#b3261e', lw=1.2, label='observer block')
    axis.set_ylabel(f'weighted power\n(% per {args.bin:.0f} nm)',
                     fontsize=8)
    axis.legend(fontsize=7.5)

    axis = axes[2]
    axis.plot(bin_centers, 100 * coverage_binned, color='#1f8f4e', lw=1.2)
    axis.set_ylabel('coverage\n(% of rows)', fontsize=8)
    axis.set_ylim(0, 105)

    if lines is not None:
        axis = axes[3]
        axis.fill_between(bin_centers, 100 * lines / lines.sum(),
                           color='#e08a00', alpha=0.8, lw=0)
        axis.set_ylabel(f'LBL lines\n(% per {args.bin:.0f} nm)',
                         fontsize=8)
        # the number that matters: do the two agree about where to look
        overlap = float(np.sum(np.minimum(
            star_power / max(star_power.sum(), 1e-30),
            lines / max(lines.sum(), 1))))
        axis.set_title(
            "overlap between the star block's power and the LBL lines:"
            f' {100 * overlap:.0f}%', fontsize=9)

    axes[-1].set_xlabel('wavelength (nm)', fontsize=9)
    for axis in axes:
        axis.tick_params(labelsize=8)
        axis.grid(alpha=0.15)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    log(f'wrote {args.out}')

    msg = '  {:<14} {:>9} {:>9} {:>9} {:>9}'
    margs = ['band (nm)', 'weight', 'star', 'observer', 'LBL lines']
    log(msg.format(*margs))
    # LBL's photometric bands (u to K), those the grid reaches
    from lbl.core import astro
    for band in astro.bands:
        wavelength_low, wavelength_high = band.minimum, band.maximum
        band_mask = ((bin_centers >= wavelength_low) &
                     (bin_centers < wavelength_high))
        if not band_mask.any():
            continue
        row = (
            100 * weight_total[band_mask].sum() / weight_total.sum(),
            100 * star_power[band_mask].sum() /
            max(star_power.sum(), 1e-30),
            100 * earth_power[band_mask].sum() /
            max(earth_power.sum(), 1e-30))
        extra = (f'{100 * lines[band_mask].sum() / lines.sum():8.1f}%'
                 if lines is not None else '        -')
        log(f'  {wavelength_low:5.0f} - {wavelength_high:<6.0f} '
            f'{row[0]:8.1f}% {row[1]:8.1f}% {row[2]:8.1f}% {extra}')


if __name__ == '__main__':
    main()
