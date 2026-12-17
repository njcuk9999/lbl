#!/usr/bin/env python
"""One exposure, before and after the correction, in each window of interest.

Drawn in the STAR'S rest frame, like every other figure in the set, so the same
wavelength means the same stellar feature from one page to the next.

    python -m lbl.pca2d.figures.sample_before_after --cube <cube> --fit <fit.npz> \
        --windows 1200.3:2 1593.6:2 1669.5:5 --out sample.pdf

The river plots of the sequence figure show all the spectra as an image. This
shows what the correction did to ONE spectrum, which is the thing an eye reads
fastest: the flux as it arrived, the flux as it leaves, and the model that was
taken out between them.

One page per window. The exposure drawn is the one whose correction has the
median amplitude, so the page is representative rather than flattering: picking
the largest correction would show the method at its most impressive and tell you
nothing about a typical night.
"""

from __future__ import annotations

import argparse
import os
from typing import Optional, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from lbl.pca2d.logger import log  # noqa: E402
from lbl.pca2d.twoframe import (carried_means, fit_means,  # noqa: E402
                                fit_templates, mean_rows)
from lbl.pca2d.grids import parse_window, pixel_shift, window_block
from lbl.pca2d.plotting import (live_mask, sample_source_file,
                                source_config, window_parity)
from lbl.pca2d.twoframe import (LanczosShifter, cube_grid, load_cube,
                                row_parity, star_model)


def parse_args(argv: Optional[Sequence[str]] = None
               ) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cube', required=True)
    parser.add_argument('--fit', required=True)
    parser.add_argument('--windows', nargs='+', required=True,
                         help='centre:width pairs in nm, e.g. 1200.3:2 '
                              '1669.5:5')
    parser.add_argument('--row', type=int, default=None,
                         help='cube row to draw; default is the median '
                              'correction')
    parser.add_argument('--frame', choices=['star', 'observer'],
                         default='star',
                         help="which rest frame to draw in; the star's "
                              "by default")
    parser.add_argument('--out', required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    fit = np.load(args.fit)
    var_dv = float(fit['dv'])
    delta = -pixel_shift(np.asarray(fit['berv'], dtype=float), var_dv)
    grid = cube_grid(args.cube)
    _, _, _, meta = load_cube(args.cube, columns=np.arange(1))
    dim_rows = len(meta)
    parity = row_parity(meta, dim_rows)
    means, group = fit_means(fit, meta, dim_rows, grid.size)
    templates = fit_templates(fit, meta, dim_rows, grid.size)
    # for windows an order overlap covers twice, see window_parity
    sample_path = sample_source_file(args.cube, meta)
    sample_config = source_config(args.cube)
    names = ([str(value_it) for value_it in fit['filename']]
             if 'filename' in fit.files else [])
    pages = [parse_window(spec) for spec in args.windows]

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with PdfPages(args.out) as pdf:
        for centre, width in pages:
            low, high = centre - 0.5 * width, centre + 0.5 * width
            # The block around the window and nothing else: the cube read there
            # and the model evaluated there, exact inside the window for any
            # shift the Earth can produce (see grids.window_block).
            block = window_block(grid, centre, width, var_dv)
            if block is None:
                log(f'  {low:.1f}-{high:.1f} nm: outside the grid, skipped',
                    'warn')
                continue
            block_start, block_end = block
            wave_grid, data, weights, _ = load_cube(
                args.cube, columns=np.arange(block_start, block_end))
            block_size = block_end - block_start
            shifter = LanczosShifter(
                block_size, half_width=8,
                max_shift=int(np.ceil(np.abs(delta).max())) + 2)
            model = (star_model(fit['P'][:, block_start:block_end],
                                 fit['a'], shifter, delta, dim_rows,
                                 block_size)
                     + fit['b'] @ fit['Q'][:, block_start:block_end])
            # both means are part of the model: with --mean iterate the
            # components are centred and hold none of the static content
            model += np.asarray(
                mean_rows(means[:, block_start:block_end], group, dim_rows))
            if np.any(templates[0][:, block_start:block_end]):
                model += carried_means(
                    shifter.prepare(templates[0][:, block_start:block_end]),
                    templates[1], shifter, delta, 0, dim_rows)
            if args.frame == 'star':
                weights = shifter.rows(weights, -delta)
                # see plotting.live_mask
                weights = np.where(live_mask(weights), weights, 0.0)
                data = shifter.rows(data, -delta)
                model = shifter.rows(model, -delta)
                data[weights <= 0] = 0.0
            live = live_mask(weights)
            band = (wave_grid >= low) & (wave_grid <= high)
            # The row with the median correction IN THIS WINDOW, not over the
            # whole spectrum, which would need the model on the whole grid;
            # for a page about this window, this window's is the more telling
            # choice anyway.
            with np.errstate(invalid='ignore'):
                amplitude = np.array([
                    np.nanstd(np.where(live[row_it] & band, model[row_it],
                                        np.nan))
                    for row_it in range(dim_rows)])
            covers = (live[:, band].sum(axis=1) > 0.5 * band.sum())
            # In an order overlap both parities cover the window, one near its
            # order's middle and one at an edge. Draw the middle one, so the
            # page is not a picture of the worse of two measurements.
            own, off, n_cov = (window_parity(centre, sample_path,
                                             sample_config)
                                if sample_path else (None, float('nan'), 0))
            if (own is not None and n_cov > 1
                    and (covers & (parity == own)).any()):
                covers = covers & (parity == own)
                log(f'  {low:.1f}-{high:.1f} nm: two orders reach it, '
                    f'drawing parity {own} ({off:.2f} of a half-width '
                    f'from the order centre)')
            if args.row is not None:
                row = args.row
            elif covers.any():
                candidates = np.where(covers)[0]
                order = candidates[np.argsort(amplitude[candidates])]
                row = int(order[order.size // 2])
            else:
                log(f'  {low:.1f}-{high:.1f} nm: no row covers this '
                    f'window, skipped')
                continue
            label = names[row] if row < len(names) else f'row {row}'
            win = band & live[row]
            if win.sum() < 10:
                log(f'  {low:.1f}-{high:.1f} nm: only {win.sum()} live '
                    f'columns, skipped')
                continue
            wavelength = wave_grid[win]
            before = data[row][win]
            corr = model[row][win]
            after = before - corr
            scatter_before = np.std(before)
            scatter_after = np.std(after)
            pct_change = 100 * (scatter_after
                                 / max(scatter_before, 1e-30) - 1)

            fig, axes = plt.subplots(
                2, 1, figsize=(9.0, 5.4), sharex=True,
                gridspec_kw={'height_ratios': [2.0, 1.0]})
            axis = axes[0]
            axis.plot(wavelength, before, lw=0.9, color='0.35',
                      label='before')
            axis.plot(wavelength, after, lw=0.9, color='#1f4e9c',
                      label='after')
            axis.axhline(0, color='0.85', lw=0.6)
            axis.set_ylabel(r'$\ln(f/\mathrm{savgol}\,f)$', fontsize=9)
            axis.legend(fontsize=8, loc='upper right', framealpha=0.9)
            axis.set_title(
                f'{label}   {low:.2f}-{high:.2f} nm\n'
                f'scatter {scatter_before:.4f} before, '
                f'{scatter_after:.4f} after  ({pct_change:+.1f}%)',
                fontsize=9)

            axis = axes[1]
            axis.plot(wavelength, corr, lw=0.9, color='#b3261e')
            axis.axhline(0, color='0.85', lw=0.6)
            axis.set_ylabel('removed', fontsize=9)
            axis.set_xlabel(f'wavelength (nm), {args.frame} frame',
                             fontsize=9)
            axis.text(0.005, 0.06, f'rms {np.std(corr):.4f}', fontsize=7.5,
                      transform=axis.transAxes, color='0.35')

            for axis_it in axes:
                axis_it.tick_params(labelsize=8)
                axis_it.grid(alpha=0.15)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
            log(f'  {low:.2f}-{high:.2f} nm: scatter '
                f'{scatter_before:.4f} -> {scatter_after:.4f} '
                f'({pct_change:+.1f}%), removed rms {np.std(corr):.4f}')
    log(f'wrote {args.out}')


if __name__ == '__main__':
    main()
