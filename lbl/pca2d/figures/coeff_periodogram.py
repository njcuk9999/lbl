#!/usr/bin/env python
"""Periodogram of every coefficient, with the star's known signals marked.

    python -m lbl.pca2d.figures.coeff_periodogram --fit outputs/<object>/<tag>/fit.npz \
        --planets <period in days> ... --out outputs/<object>/<tag>/coeff_periodogram.pdf

The question this answers is the one that decides whether a correction is safe
to apply: does any component of the basis vary on the period of a known planet?

A component that does is a component that will subtract that planet out of the
spectra, and the velocities will come back cleaner precisely because the signal
is gone. The MAD would improve. Nothing in the residuals would look wrong. This
plot is the cheapest place to catch it, before any LBL pass is spent.

Marked on every panel: the known planet periods in red, one year and half a
year in blue, since BERV, the water column and solar elevation are all annual
and a component tracking them is expected rather than alarming.

Power is Lomb-Scargle on the nightly coefficient series, normalised so that the
false-alarm level from a bootstrap can be drawn on the same axis. The bootstrap
shuffles the coefficient values against fixed dates, which preserves the window
function; that matters here because these are ground-based series with a strong
one-day and one-year sampling structure.
"""

from __future__ import annotations

import argparse
import os
from typing import Optional, Sequence, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.timeseries import LombScargle

from lbl.pca2d.logger import log

SEASONAL = [(365.25, '1 yr'), (182.6, '1/2 yr')]


def parse_args(argv: Optional[Sequence[str]] = None
               ) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fit', required=True,
                         help='fit.npz written by the fit')
    parser.add_argument('--planets', type=float, nargs='*', default=[],
                         help='known planet periods in days, marked in red')
    parser.add_argument('--prot', type=float, default=None,
                         help='published rotation period in days, marked'
                              ' in orange')
    parser.add_argument('--pmin', type=float, default=1.2)
    parser.add_argument('--pmax', type=float, default=1000.0)
    parser.add_argument('--bootstrap', type=int, default=500,
                         help='trials for the false-alarm level; 0 skips it')
    parser.add_argument('--out', default=None)
    return parser.parse_args(argv)


def nightly(bjd: np.ndarray,
            values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One point per night, since that is the unit the fit works in."""
    nights = np.unique(bjd)
    return nights, np.array([values[bjd == night_it].mean()
                              for night_it in nights])


def fap_level(times: np.ndarray, values: np.ndarray, freq: np.ndarray,
              trials: int, rng: np.random.Generator,
              quantile: float = 0.99) -> float:
    """Bootstrap false-alarm level: the 99th percentile of the highest peak.

    Values are shuffled against FIXED dates, so every trial keeps the real
    window function. Shuffling the dates instead would destroy it and give a
    threshold far too optimistic for a ground-based series.
    """
    if trials <= 0:
        return np.nan
    peaks = np.empty(trials)
    for i_it in range(trials):
        peaks[i_it] = LombScargle(
            times, rng.permutation(values)).power(freq).max()
    return float(np.quantile(peaks, quantile))


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    fit = np.load(args.fit)
    keep = (~fit['rejected'] if 'rejected' in fit.files
            else np.ones(fit['bjd'].size, bool))
    bjd = fit['bjd'][keep]
    star_coeffs, earth_coeffs = fit['a'][keep], fit['b'][keep]
    n_star = star_coeffs.shape[1]
    n_earth = earth_coeffs.shape[1]
    comps = ([(f'a{k_it + 1}', star_coeffs[:, k_it])
              for k_it in range(n_star)]
             + [(f'b{j_it + 1}', earth_coeffs[:, j_it])
                for j_it in range(n_earth)])
    if not comps:
        log('no coefficients to draw: the fit has no component at all',
            'warn')
        return

    # the nights, which belong to the exposures and not to any one
    # coefficient: a fit with NO star coefficient (n_star 0, the default)
    # has no star_coeffs[:, 0] to take the dates from
    times = np.unique(bjd)
    baseline = times.max() - times.min()
    freq = np.linspace(1.0 / args.pmax, 1.0 / args.pmin, 20000)
    per = 1.0 / freq
    rng = np.random.default_rng(1)

    n_components = len(comps)
    fig, axes = plt.subplots(n_components, 1,
                              figsize=(8.6, 1.15 * n_components + 1.2),
                              sharex=True, squeeze=False)
    msg = '  {:<4} {:>10} {:>10} {:>10}'
    margs = ['comp', 'peak (d)', 'power', '> FAP 1%']
    log(msg.format(*margs))
    for axis, (name, values) in zip(axes[:, 0], comps):
        _, nightly_values = nightly(bjd, values)
        power = LombScargle(times, nightly_values).power(freq)
        level = fap_level(times, nightly_values, freq, args.bootstrap, rng)
        axis.plot(per, power, lw=0.8,
                  color='#1f4e9c' if name[0] == 'b' else 'k')
        if np.isfinite(level):
            axis.axhline(level, color='0.55', lw=0.6, ls=':')
        for planet_period in args.planets:
            axis.axvline(planet_period, color='#b3261e', lw=0.9, ls='--',
                         alpha=0.75)
        if args.prot:
            axis.axvline(args.prot, color='#e08a00', lw=0.9, ls='--',
                         alpha=0.75)
        for seasonal_period, _label in SEASONAL:
            axis.axvline(seasonal_period, color='#1f4e9c', lw=0.7, ls='-.',
                         alpha=0.4)
        axis.set_xscale('log')
        axis.set_xlim(args.pmin, args.pmax)
        axis.set_ylabel(name, fontsize=8, rotation=0, labelpad=12,
                        va='center')
        axis.tick_params(labelsize=7)
        axis.set_yticks([])
        peak = per[np.argmax(power)]
        flag = ''
        for planet_period in args.planets:
            # "at the planet" means within one frequency resolution element
            if abs(1.0 / peak - 1.0 / planet_period) < 1.0 / baseline:
                flag = '  <-- AT A PLANET PERIOD'
        axis.text(0.995, 0.86, f'peak {peak:.3f} d{flag}', fontsize=6.5,
                  ha='right', va='top', transform=axis.transAxes,
                  color='#b3261e' if flag else '0.3')
        msg = '  {:<4} {:>10.3f} {:>10.4f} {:>10}{}'
        margs = [
            name, peak, power.max(),
            'yes' if np.isfinite(level) and power.max() > level else 'no',
            flag]
        log(msg.format(*margs))

    axes[-1, 0].set_xlabel('period (d)', fontsize=9)
    title = 'coefficient periodograms, nightly'
    if args.planets:
        title += '   red: known planets at {} d'.format(
            ', '.join('{:.4g}'.format(planet_period)
                      for planet_period in args.planets))
    if args.prot:
        title += f'   orange: $P_{{rot}}$ {args.prot:.1f} d'
    fig.suptitle(title + '\nblue dash-dot: 1 yr and 1/2 yr;'
                 ' dotted: bootstrap 1% false-alarm level', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out = args.out or (os.path.splitext(args.fit)[0].replace('fit', '')
                       + 'coeff_periodogram.pdf')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    log(f'wrote {out}')


if __name__ == '__main__':
    main()
