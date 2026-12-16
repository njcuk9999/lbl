#!/usr/bin/env python
"""LBL velocities of runs that differ only in their component counts, in one PDF.

    python -m lbl.pca2d.lblscan --object NAME \
        --tags s2-o2v s2-o3v s2-o4v s3-o2v s3-o3v s3-o4v s4-o3v \
        --suffix _PCA2D_{tag} --out outputs/NAME/lbl_scan.pdf

A scan changes one count at a time, and the scans are read from the tags:
every star count that two runs or more share is an observer scan, and every
observer count that three runs or more share is a star scan (with two, its runs
are already in the observer scans). Every run is compared on the exposures all
of them have, and against the delivered spectra on those same exposures.

    the numbers   rms, robust sigma, nightly rms and median error of each run,
                  and the two things that say whether its fit can be trusted:
                  how far its velocity term moved the star (rms of vrad_fit)
                  and how closely a star coefficient follows the barycentric
                  velocity
    the counts    those numbers against the component count, one scan per row
    the matrix    rms and nightly rms on the grid of star by observer counts
    each scan     one panel of velocities per run
    the sky       every star coefficient against the observing conditions
    STRPCA        LBL's STRPCA amplitudes against the fit's own coefficients
"""

from __future__ import annotations

import argparse
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import spearmanr

from .logger import log
from lbl.core.math import mad_to_sigma

#: delivered and corrected: slots 1 and 2 of the validated colour-blind safe
#: categorical palette the report's flux traces use (figures.sequence)
BEFORE, AFTER = '#2a78d6', '#eb6834'
#: a run's tag: s<M>-o<N>[v], M the star's spectra with the template (n_star),
#: N the observer components, v for the velocity term; also read in the short
#: form <K>-<N>[v], K the free star components alone (M - 1)
TAG = re.compile(r'^s(\d+)-o(\d+)(v?)$')
OLD_TAG = re.compile(r'^(\d+)-(\d+)(v?)$')
#: the numbers every run is summarised by, in the order they are shown
METRICS = (('rms', 'rms'), ('robust', 'robust sigma'),
           ('nightly_rms', 'nightly rms'), ('median_error', 'median error'))
#: the variants of a compilation: a colour-blind safe categorical palette
#: (Okabe and Ito, without its yellow); the original is always neutral grey
VARIANTS = ('#D55E00', '#0072B2', '#009E73', '#CC79A7', '#E69F00', '#56B4E9')
ORIGINAL = '#4d4d4d'


# ------------------------------------------------------------- the velocities
def rdb_rows(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Table]:
    """(rjd, vrad, svrad, table) of an LBL rdb, the finite rows only."""
    table = Table.read(path, format='ascii.rdb')
    rjd = np.asarray(table['rjd'], float)
    velocity = np.asarray(table['vrad'], float)
    error = np.asarray(table['svrad'], float)
    finite = (np.isfinite(rjd) & np.isfinite(velocity)
              & np.isfinite(error) & (error > 0))
    return rjd[finite], velocity[finite], error[finite], table[finite]


def read_rdb(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rjd, vrad, svrad) of an LBL rdb, the finite rows only."""
    return rdb_rows(path)[:3]


def rdb_longitude(path: str) -> float:
    """The east longitude [deg] of the observatory of an LBL rdb's spectra,
    where its nights are cut (local noon there): the instrument its FITS
    twin (lbl_*.fits, written beside the rdb) names in INSTRUME, by its LBL
    class's EARTH_LOCATION (lbl.core.astro.observatory_longitude)."""
    from lbl.core.astro import observatory_longitude
    twin = os.path.splitext(path)[0] + '.fits'
    instrument = None
    if os.path.exists(twin):
        instrument = fits.getheader(twin).get('INSTRUME')
    if not instrument:
        raise SystemExit(
            f'{path}: no instrument named (INSTRUME of {twin}), so no'
            ' observatory: the nights are cut at local noon there')
    return observatory_longitude(str(instrument).strip())


def nightly(rjd: np.ndarray, velocity: np.ndarray, error: np.ndarray,
           longitude: float) -> np.ndarray:
    """Weighted nightly means as (rjd, velocity, error), the nights of
    nights.night_number, cut at local noon at east longitude `longitude`
    [deg]."""
    from .nights import night_number
    night = night_number(rjd, longitude)
    out = []
    for night_it in np.unique(night):
        night_mask = night == night_it
        var_weight = 1 / error[night_mask] ** 2
        out.append((rjd[night_mask].mean(),
                    np.sum(var_weight * velocity[night_mask])
                    / var_weight.sum(),
                    1 / np.sqrt(var_weight.sum())))
    return np.array(out).T


def velocity_stats(time: np.ndarray, velocity: np.ndarray, error: np.ndarray,
                   longitude: float) -> Dict:
    """rms, robust sigma (1.4826 MAD), median error and the rms of nightly
    weighted means, all about the median; the nights are cut at local noon
    at east longitude `longitude` [deg]."""
    deviation = velocity - np.median(velocity)
    nightly_stats = nightly(time, velocity, error, longitude)
    return {'n': deviation.size, 'rms': float(np.std(deviation)),
            'robust': float(mad_to_sigma
                             * np.median(np.abs(deviation
                                                 - np.median(deviation)))),
            'median_error': float(np.median(error)),
            'nightly_rms': float(np.std(nightly_stats[1]
                                        - np.median(nightly_stats[1]))),
            'nights': int(nightly_stats.shape[1])}


def amplitude_at(time: np.ndarray, velocity: np.ndarray, error: np.ndarray,
                 period: float) -> Tuple[float, float]:
    """(K, sigma_K) of a sinusoid at a FIXED period, weighted by 1/error^2.

    Used to ask the only question that matters about a correction applied to a
    star that has a signal: is the signal still there afterwards?
    """
    var_weight = 1.0 / np.maximum(np.asarray(error, float), 1e-6) ** 2
    var_phase = 2 * np.pi * np.asarray(time, float) / float(period)
    design_matrix = np.column_stack([np.cos(var_phase), np.sin(var_phase),
                                      np.ones_like(var_phase)])
    cov = np.linalg.inv(
        design_matrix.T @ (design_matrix * var_weight[:, None]))
    coeffs = cov @ ((design_matrix * var_weight[:, None]).T
                     @ np.asarray(velocity, float))
    amplitude = float(np.hypot(coeffs[0], coeffs[1]))
    dof = max(len(var_phase) - 3, 1)
    # the reduced chi^2, and nothing else: dividing it by the mean weight as
    # well would scale the error by the noise itself, which a test at a noise
    # of 1 m/s cannot see
    scale = float(np.sum(var_weight * (velocity - design_matrix @ coeffs) ** 2)
                  / dof)
    var = (coeffs[0] ** 2 * cov[0, 0] + coeffs[1] ** 2 * cov[1, 1]
           + 2 * coeffs[0] * coeffs[1] * cov[0, 1])
    return amplitude, float(np.sqrt(max(scale * var, 0.0))
                             / max(amplitude, 1e-9))


def signal_stats(time: np.ndarray, velocity: np.ndarray, error: np.ndarray,
                 longitude: float, periods: Tuple[float, ...] = (),
                 degree: int = 2) -> Dict:
    """What a correction did to a star that MOVES, which the rms cannot say.

    A correction can absorb part of a long-term astrophysical trend (the
    curvature a companion on a long orbit draws over a season): the raw rms
    then falls while the scatter within a night and the error per exposure do
    not improve, or get worse. A lower rms alone is therefore not a figure of
    merit, since it rewards eating astrophysics, so this reports, beside the
    rms:

      drift        peak-to-peak of a low-order polynomial in time, which is what
                   a companion on a long orbit looks like over one campaign
      residual     the scatter once that is removed: the honest number
      in_night     what one night's exposures disagree by, which no signal of
                   months can touch, and the cleanest measure of a correction
      amplitudes   K at each period the target is KNOWN to have
                   (target.planets in the configuration)

    A correction that shrinks `drift` or any amplitude is removing signal,
    whatever it does to the rms. The nights are cut at local noon at east
    longitude `longitude` [deg].
    """
    time = np.asarray(time, float)
    velocity = np.asarray(velocity, float)
    from .nights import night_number
    nights = night_number(time, longitude)
    centered_time = time - time.mean()
    trend = (np.polyval(np.polyfit(centered_time, velocity, degree),
                         centered_time)
             if time.size > degree + 1 else np.zeros_like(velocity))
    inside = [float(np.std(velocity[nights == night_it], ddof=1))
              for night_it in np.unique(nights)
              if (nights == night_it).sum() > 2]
    out = dict(velocity_stats(time, velocity, error, longitude))
    out.update({'drift': float(np.ptp(trend)),
                'residual': float(np.std(velocity - trend, ddof=1)),
                'in_night': (float(np.median(inside)) if inside
                             else float('nan')),
                'amplitudes': [amplitude_at(time, velocity, error, period_it)
                               for period_it in periods]})
    return out


# -------------------------------------------------------------------- the runs
def parse_tag(tag: str) -> Tuple[int, int]:
    """(n_star, observer components) of a run's tag, n_star the star's spectra
    with the template: s1-o7 -> (1, 7), and the short form 0-7 -> (1, 7)."""
    match = TAG.match(str(tag))
    if match:
        return int(match.group(1)), int(match.group(2))
    match = OLD_TAG.match(str(tag))
    if not match:
        raise SystemExit(f'{tag!r} is not a run tag like s1-o7')
    return int(match.group(1)) + 1, int(match.group(2))


def scan_groups(tags: List[str]) -> List[Tuple[str, int, List[str]]]:
    """The scans a set of runs holds, as [(kind, fixed count, tags)].

    An observer scan for every star count that two runs or more share, its runs
    by observer count; a star scan for every observer count that three runs or
    more share, its runs by star count. Observer scans first, by star count.
    """
    counts = {tag_it: parse_tag(tag_it) for tag_it in tags}
    out = []
    for n_star in sorted({pair_it[0] for pair_it in counts.values()}):
        members = sorted(
            (tag_it for tag_it in tags if counts[tag_it][0] == n_star),
            key=lambda tag_it: counts[tag_it][1])
        if len(members) >= 2:
            out.append(('observer', n_star, members))
    for n_earth in sorted({pair_it[1] for pair_it in counts.values()}):
        members = sorted(
            (tag_it for tag_it in tags if counts[tag_it][1] == n_earth),
            key=lambda tag_it: counts[tag_it][0])
        if len(members) >= 3:
            out.append(('star', n_earth, members))
    return out


def load_run(obj: str, tag: str, suffix: str, outputs: str,
            lbl_dir: str) -> Optional[Dict]:
    """What one run left: its LBL velocities, its fit and its coefficients.

    None when LBL has not measured it yet.
    """
    name = obj + suffix.format(tag=tag)
    rdb = os.path.join(lbl_dir, 'lblrdb', f'lbl_{name}_{name}.rdb')
    if not os.path.exists(rdb):
        log(f'no LBL velocities for {tag} yet ({rdb}): left out', 'warn')
        return None
    time, velocity, error, table = rdb_rows(rdb)
    n_star, n_earth = parse_tag(tag)
    run = {'tag': tag, 'name': name, 'n_star': n_star, 'n_earth': n_earth,
           't': time, 'v': velocity, 'e': error, 'table': table,
           'longitude': rdb_longitude(rdb)}
    folder = os.path.join(outputs, obj, tag)
    if os.path.exists(os.path.join(folder, 'fit.npz')):
        run['fit'] = np.load(os.path.join(folder, 'fit.npz'),
                             allow_pickle=True)
    components = os.path.join(folder, 'twoframe_components.fits')
    if os.path.exists(components):
        coeffs = fits.getdata(components, 'COEFFS')
        if 'vrad_fit' in coeffs.columns.names:
            keep = (~np.asarray(coeffs['rejected'], bool)
                    & np.isfinite(np.asarray(coeffs['vrad_fit'], float)))
            run['vrad_fit'] = np.asarray(coeffs['vrad_fit'], float)[keep]
            # the BERV itself: with orbits, berv is the star's frame
            berv = np.asarray(coeffs['berv'], float)
            if 'berv_bary' in coeffs.columns.names:
                bary = np.asarray(coeffs['berv_bary'], float)
                berv = np.where(np.isfinite(bary), bary, berv)
            run['berv'] = berv[keep]
    return run


def on_common(runs: List[Dict], delivered: Dict) -> int:
    """Every run, and the delivered spectra, cut to the exposures all have."""
    key = lambda time_it: np.round(time_it, 6)
    common = key(delivered['t'])
    for run in runs:
        common = np.intersect1d(common, key(run['t']))
    for run in [delivered] + runs:
        keep = np.isin(key(run['t']), common)
        for name in ('t', 'v', 'e'):
            run[name] = run[name][keep]
        run['table'] = run['table'][keep]
        run['stats'] = velocity_stats(run['t'], run['v'], run['e'],
                                      run['longitude'])
    return len(common)


def star_conditions(run: Dict
                    ) -> Optional[Tuple[List[str], List[str], np.ndarray]]:
    """(labels, names, rho): Spearman rho of every star coefficient of a run's
    fit against the observing conditions the fit recorded."""
    from .plotting import rank_correlations
    fit = run.get('fit')
    if fit is None:
        return None
    keep = ~np.asarray(fit['rejected'], bool)
    star_coeffs = np.asarray(fit['a'], float)[keep]
    comps = [(f'a{comp_it + 1}', star_coeffs[:, comp_it])
             for comp_it in range(star_coeffs.shape[1])]
    rho = np.asarray(rank_correlations(
        comps, np.asarray(fit['anc_values'])[:, keep]))
    return ([str(label_it) for label_it in fit['anc_labels']],
            [comp_name_it for comp_name_it, _ in comps], rho)


def trust(run: Dict) -> List[Any]:
    """(rms of vrad_fit in m/s, its rho with BERV, the star coefficient that
    follows BERV most closely and its rho)."""
    out = [np.nan, np.nan, '', np.nan]
    if 'vrad_fit' in run:
        out[0] = float(np.std(run['vrad_fit']))
        out[1] = float(spearmanr(run['vrad_fit'], run['berv'])[0])
    conditions = star_conditions(run)
    if conditions is not None and 'BERV' in conditions[0]:
        col = conditions[2][:, conditions[0].index('BERV')]
        best_index = int(np.argmax(np.abs(col)))
        out[2], out[3] = conditions[1][best_index], float(col[best_index])
    return out


def strpca_pairs(
        run: Dict
) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """[(key, the fit's a_k less its mean, LBL's STRPCAk, its error)] of a run,
    exposure by exposure, matched by file name."""
    fit, table = run.get('fit'), run['table']
    keys = sorted(
        (col_it for col_it in table.colnames
         if re.fullmatch(r'STRPCA\d+', col_it)),
        key=lambda col_it: int(col_it[6:]))
    if fit is None or not keys:
        return []
    rejected = np.asarray(fit['rejected'], bool)
    first = {}
    for row_it, name in enumerate(
            str(filename_it) for filename_it in fit['filename']):
        first.setdefault(name.split('t.fits')[0], row_it)
    stems = [os.path.basename(str(file_it)).split('t_')[0]
             for file_it in table['FILENAME']]
    hit = np.array([stem_it in first and not rejected[first[stem_it]]
                    for stem_it in stems])
    rows = np.array([first[stem_it] for stem_it, hit_it in zip(stems, hit)
                     if hit_it], dtype=int)
    star_coeffs = np.asarray(fit['a'], float)
    out = []
    for key in keys:
        comp_index = int(key[6:]) - 1
        fit_values = (star_coeffs[rows, comp_index]
                      - star_coeffs[~rejected, comp_index].mean())
        strpca_values = np.asarray(table[key], float)[hit]
        strpca_error = np.asarray(table['s' + key], float)[hit]
        finite = np.isfinite(fit_values) & np.isfinite(strpca_values)
        out.append((key, fit_values[finite], strpca_values[finite],
                    strpca_error[finite]))
    return out


# ------------------------------------------------------------------- the pages
def summary_page(delivered: Dict, runs: List[Dict], n_common: int,
                 title: str) -> Any:
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.04, 0.95, title, fontsize=13, weight='bold')
    fig.text(0.04, 0.915,
             f'{n_common:d} exposures that every run has; velocities in m/s,'
             ' each about its median; robust sigma = 1.4826 MAD',
             fontsize=9)
    head = ('{:<10s} {:>5s} {:>5s} {:>8s} {:>8s} {:>9s} {:>9s}   {:>12s}'
            ' {:>9s}   {}').format(
        'run', 'star', 'obs', 'rms', 'robust', 'nightly', 'median',
        'vrad_fit rms', 'vs BERV', 'star coef. most like BERV')
    lines = [head, '-' * len(head)]
    stats = delivered['stats']
    lines.append(
        '{:<10s} {:>5s} {:>5s} {:>8.2f} {:>8.2f} {:>9.2f} {:>9.2f}'.format(
            'delivered', '', '', stats['rms'], stats['robust'],
            stats['nightly_rms'], stats['median_error']))
    for run in runs:
        stats = run['stats']
        vrad_rms, vrad_berv_rho, which, rho = trust(run)
        lines.append(
            ('{:<10s} {:>5d} {:>5d} {:>8.2f} {:>8.2f} {:>9.2f} {:>9.2f}'
             '   {:>12.1f} {:>+9.2f}   {}').format(
                run['tag'], run['n_star'], run['n_earth'], stats['rms'],
                stats['robust'], stats['nightly_rms'], stats['median_error'],
                vrad_rms, vrad_berv_rho,
                '{} {:+.2f}'.format(which, rho) if which else ''))
    fig.text(0.04, 0.86, '\n'.join(lines), family='monospace', fontsize=8.6,
             va='top')
    fig.text(0.04, 0.18,
             "vrad_fit is the star shift each fit's velocity term took out of"
             ' the observer'
             ' block\'s reach, written to every corrected file as PCASTR_V.'
             ' A fit whose\n'
             "velocity term moves the star by far more than LBL measures, in"
             ' step with the'
             " barycentric velocity, or whose star coefficient follows the"
             ' barycentric\n'
             'velocity, the seeing or the sun, has let the star and the sky'
             ' trade places, and'
             ' its correction leaves the difference in the flux as'
             ' velocity.',
             fontsize=8.5, va='top')
    return fig


def group_name(kind: str, fixed: int) -> str:
    """'observer scan at 2 star components', 'star scan at 3 observer components'."""
    return (f'observer scan at {fixed} star'
            f' component{"" if fixed == 1 else "s"}'
            if kind == 'observer' else
            f'star scan at {fixed} observer'
            f' component{"" if fixed == 1 else "s"}')


def metrics_page(delivered: Dict,
                 groups: List[Tuple[str, int, List[Dict]]]) -> Any:
    """One row of metric panels per scan, against the count it varies."""
    fig, axes = plt.subplots(len(groups), len(METRICS),
                             figsize=(11, 0.9 + 2.5 * len(groups)),
                             squeeze=False)
    for row, (kind, fixed, runs) in enumerate(groups):
        count = 'n_earth' if kind == 'observer' else 'n_star'
        for col, (key, name) in enumerate(METRICS):
            axis = axes[row, col]
            component_counts = [run_it[count] for run_it in runs]
            axis.plot(component_counts,
                      [run_it['stats'][key] for run_it in runs], 'o-',
                      color=AFTER, lw=1.2, ms=5, label='corrected')
            axis.set_xticks(component_counts)
            axis.axhline(delivered['stats'][key], color=BEFORE, ls='--',
                         lw=1.0, label='delivered')
            axis.set_xlabel(f'{kind} components', fontsize=8)
            axis.set_title(f'{name} (m/s)' if row == 0 else '', fontsize=9)
            axis.tick_params(labelsize=7.5)
            axis.grid(alpha=0.2)
        axes[row, 0].set_ylabel(
            group_name(kind, fixed).replace(' at ', '\nat '), fontsize=8)
    axes[0, 0].legend(fontsize=7.5, frameon=False)
    fig.suptitle('the numbers against the component count, one scan per row',
                fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def matrix_page(delivered: Dict, runs: List[Dict]) -> Optional[Any]:
    """rms and nightly rms on the grid of star by observer counts."""
    stars = sorted({run_it['n_star'] for run_it in runs})
    earths = sorted({run_it['n_earth'] for run_it in runs})
    if len(stars) < 2 or len(earths) < 2:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.2 + 0.55 * len(stars)))
    for axis, (key, name) in zip(
            axes, (('rms', 'rms'), ('nightly_rms', 'nightly rms'))):
        grid = np.full((len(stars), len(earths)), np.nan)
        for run_it in runs:
            grid[stars.index(run_it['n_star']),
                 earths.index(run_it['n_earth'])] = run_it['stats'][key]
        image = axis.imshow(
            np.ma.masked_invalid(grid), cmap='cividis', aspect='auto',
            vmin=np.nanmin(grid),
            vmax=max(np.nanmax(grid), delivered['stats'][key]))
        for row_it in range(len(stars)):
            for col_it in range(len(earths)):
                if np.isfinite(grid[row_it, col_it]):
                    dark = (grid[row_it, col_it]
                            < np.nanmin(grid)
                            + 0.5 * (np.nanmax(grid) - np.nanmin(grid)))
                    axis.text(col_it, row_it, f'{grid[row_it, col_it]:.1f}',
                             ha='center', va='center', fontsize=9,
                             color='white' if dark else 'black')
        axis.set_xticks(range(len(earths)))
        axis.set_xticklabels(earths)
        axis.set_yticks(range(len(stars)))
        axis.set_yticklabels(stars)
        axis.set_xlabel('observer components', fontsize=8.5)
        axis.set_ylabel('star components', fontsize=8.5)
        delivered_value = delivered['stats'][key]
        axis.set_title(
            f'{name} (m/s); delivered {delivered_value:.1f}, blank not run',
            fontsize=9)
        fig.colorbar(image, ax=axis, fraction=0.04, pad=0.02)
    fig.suptitle('the matrix: every run on the grid of component counts',
                fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def series_page(delivered: Dict, runs: List[Dict], which: str) -> Any:
    panels = [delivered] + runs
    fig, axes = plt.subplots(len(panels), 1,
                             figsize=(11, 1.2 + 1.75 * len(panels)),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes[:, 0]
    for panel_it, (axis, run) in enumerate(zip(axes, panels)):
        colour = BEFORE if panel_it == 0 else AFTER
        deviation = run['v'] - np.median(run['v'])
        axis.errorbar(run['t'], deviation, yerr=run['e'], fmt='o', ms=2.2,
                      lw=0.5, color=colour, ecolor=colour, alpha=0.55,
                      capsize=0)
        nightly_stats = nightly(run['t'], run['v'], run['e'],
                                run['longitude'])
        axis.plot(nightly_stats[0],
                  nightly_stats[1] - np.median(run['v']), 'o', ms=3.2,
                  mfc='white', mec='0.15', mew=0.8, label='nightly mean')
        axis.axhline(0, color='0.6', lw=0.6)
        stats = run['stats']
        tag = run.get('tag', 'delivered spectra')
        axis.set_title(
            f"{tag}: rms {stats['rms']:.2f}, robust sigma"
            f" {stats['robust']:.2f}, nightly rms {stats['nightly_rms']:.2f},"
            f" median error {stats['median_error']:.2f} m/s", fontsize=8.5)
        axis.set_ylabel('m/s', fontsize=8)
        axis.tick_params(labelsize=7.5)
        axis.grid(alpha=0.15)
    lim = np.percentile(
        np.abs(np.concatenate(
            [run_it['v'] - np.median(run_it['v']) for run_it in panels])),
        99.5)
    axes[0].set_ylim(-1.15 * lim, 1.15 * lim)
    axes[0].legend(fontsize=7.5, frameon=False, loc='upper right')
    axes[-1].set_xlabel('rjd (BJD - 2400000)', fontsize=9)
    fig.suptitle(
        f'the {which}: LBL velocities of each run, and of the delivered'
        ' spectra on the same exposures', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def conditions_page(runs: List[Dict]) -> Optional[Any]:
    rows, names, labels = [], [], None
    for run in runs:
        conditions = star_conditions(run)
        if conditions is None:
            continue
        labels = conditions[0]
        for name, rho_it in zip(conditions[1], conditions[2]):
            rows.append(rho_it)
            names.append(f"{run['tag']}  {name}")
    if not rows:
        return None
    rho = np.array(rows)
    fig, axis = plt.subplots(figsize=(11, 1.6 + 0.36 * len(rows)))
    image = axis.imshow(rho, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    for row_it in range(rho.shape[0]):
        for col_it in range(rho.shape[1]):
            if abs(rho[row_it, col_it]) >= 0.3:
                axis.text(col_it, row_it, f'{rho[row_it, col_it]:+.2f}',
                         ha='center', va='center', fontsize=7.5,
                         color='white' if abs(rho[row_it, col_it]) > 0.6
                         else 'black')
    axis.set_xticks(range(len(labels)))
    axis.set_xticklabels(labels, fontsize=8, rotation=30, ha='right')
    axis.set_yticks(range(len(names)))
    axis.set_yticklabels(names, fontsize=8)
    fig.colorbar(image, ax=axis, fraction=0.03, pad=0.01,
                label='Spearman rho')
    axis.set_title(
        'every star coefficient against the observing conditions, |rho|'
        ' printed above 0.30: a star coefficient has no business following'
        ' these', fontsize=9.5)
    fig.tight_layout()
    return fig


def strpca_page(runs: List[Dict], aliased: bool) -> Optional[Any]:
    pairs = [(run['tag'], pair_it) for run in runs
             for pair_it in strpca_pairs(run)]
    if not pairs:
        return None
    ncol = min(4, len(pairs))
    nrow = int(np.ceil(len(pairs) / ncol))
    fig, axes = plt.subplots(nrow, ncol,
                             figsize=(0.6 + 2.7 * ncol, 0.8 + 2.9 * nrow),
                             squeeze=False)
    for axis_it in axes.ravel()[len(pairs):]:
        axis_it.axis('off')
    for axis, (tag, (key, fit_values, strpca_values,
                     strpca_error)) in zip(axes.ravel(), pairs):
        correlation = (float(np.corrcoef(fit_values, strpca_values)[0, 1])
                       if fit_values.size > 2 else np.nan)
        slope = (float(np.sum(fit_values * strpca_values)
                       / np.sum(fit_values * fit_values))
                 if fit_values.size else np.nan)
        axis.errorbar(fit_values, strpca_values, yerr=strpca_error, fmt='o',
                      ms=2, lw=0.4, color=AFTER, ecolor=AFTER, alpha=0.5,
                      capsize=0)
        lim = (1.1 * np.percentile(np.abs(np.r_[fit_values, strpca_values]),
                                   99.5)
               if fit_values.size else 1)
        axis.plot([-lim, lim], [-lim, lim], color='0.45', lw=0.8)
        axis.set(xlim=(-lim, lim), ylim=(-lim, lim))
        axis.set_aspect('equal', adjustable='box')
        late = aliased and int(key[6:]) >= 3
        suffix = '\nLBL divides this residual twice' if late else ''
        axis.set_title(
            f'{tag} {key}: r {correlation:.3f}, slope {slope:.2f}{suffix}',
            fontsize=8)
        axis.set_xlabel(f"the fit's a{key[6:]}", fontsize=7.5)
        axis.set_ylabel("LBL's " + key, fontsize=7.5)
        axis.tick_params(labelsize=7)
    fig.suptitle("LBL's STRPCA amplitudes against the fit's own coefficients,"
                 ' exposure by exposure', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def variant_colour(index: int, dim_count: int) -> Any:
    """The k-th of n variants' colour: the categorical palette, or a
    sequential map once there are more variants than it has colours."""
    if dim_count <= len(VARIANTS):
        return VARIANTS[index]
    return plt.get_cmap('viridis')(index / max(dim_count - 1, 1))


def dv_histogram(axis: Any, runs: List[Dict], colours: List[Any]) -> Any:
    """Every series' velocities as a histogram, on ONE set of bins.

    The time panels say where the two differ; this says by how much, which is
    the number a correction is judged on. Shared bins, because two histograms
    binned differently are two pictures and not a comparison, and the range is
    the 99th percentile of everything drawn, so one wild exposure does not
    squeeze the distribution into the middle bin.
    """
    values = [run['v'] - np.median(run['v']) for run in runs]
    lim = float(np.percentile(np.abs(np.concatenate(values)), 99)) * 1.25
    lim = lim if np.isfinite(lim) and lim > 0 else 1.0
    bins = np.linspace(-lim, lim, 41)
    for run, value, colour in zip(runs, values, colours):
        stats = run.get('stats') or velocity_stats(
            run['t'], run['v'], run['e'], run['longitude'])
        axis.hist(value, bins=bins, histtype='stepfilled', color=colour,
                 alpha=0.18, lw=0.0)
        axis.hist(value, bins=bins, histtype='step', color=colour, lw=1.3,
                 label='{}: rms {:.2f}, robust {:.2f} m/s'.format(
                     run['label'], stats['rms'], stats['robust']))
    axis.axvline(0, color='0.7', lw=0.6)
    axis.set_xlabel('velocity - median (m/s)', fontsize=8.5)
    axis.set_ylabel('exposures', fontsize=8.5)
    axis.legend(fontsize=7, frameon=False, loc='upper left')
    axis.grid(alpha=0.15)
    axis.tick_params(labelsize=7.5)
    return axis


def periodogram_panel(axis: Any, runs: List[Dict], colours: List[Any],
                      pmin: float = 1.1, samples: int = 4000) -> Any:
    """Lomb-Scargle of every series, overplotted on one axis.

    Overplotted and not stacked: the question is whether a peak SURVIVED the
    correction or was made by it, and two panels answer that by eye and badly.
    Every exposure, weighted by LBL's own error bar, over periods from `pmin`
    days to the campaign's baseline; the power is the standard normalisation,
    so the two curves are on one scale. The peak period of each is in the
    legend, which is the number one reads off a plot like this anyway.
    """
    from astropy.timeseries import LombScargle

    time = runs[0]['t']
    baseline = float(np.max(time) - np.min(time))
    if not np.isfinite(baseline) or baseline <= pmin:
        axis.text(0.5, 0.5, 'the campaign is too short for a periodogram',
                 fontsize=8, ha='center', va='center',
                 transform=axis.transAxes, color='0.4')
        axis.set_xticks([])
        axis.set_yticks([])
        return axis
    freq = np.linspace(1.0 / baseline, 1.0 / pmin, samples)
    period = 1.0 / freq
    for run, colour in zip(runs, colours):
        power = LombScargle(run['t'], run['v'], run['e']).power(freq)
        peak = period[int(np.argmax(power))]
        axis.plot(period, power, lw=0.9, color=colour, alpha=0.9,
                 label=f"{run['label']}: peak {peak:.3g} d")
    # annual and half-annual: the BERV, the water column and the solar
    # elevation all live there, so a peak at either is expected rather than
    # alarming. Drawn only when the campaign is long enough to reach them.
    for marker_period_it in (365.25, 182.6):
        if baseline > marker_period_it:
            axis.axvline(marker_period_it, color='#1f4e9c', lw=0.7, ls='-.',
                         alpha=0.35)
    axis.set_xscale('log')
    axis.set_xlim(pmin, baseline)
    axis.set_xlabel('period (d)', fontsize=8.5)
    axis.set_ylabel('Lomb-Scargle power', fontsize=8.5)
    axis.legend(fontsize=7, frameon=False, loc='upper right')
    axis.grid(alpha=0.15)
    axis.tick_params(labelsize=7.5)
    return axis


def compilation_figure(original: Dict, variants: List[Dict],
                       title: Optional[str] = None) -> Any:
    """RV time series of every variant against the original, in one figure.

    `original` and each of `variants` carry t, v, e, stats and a "label", on
    the same exposures (on_common). Top: the nightly means of all of them,
    each about its own median, the original in grey and every variant in its
    colour, with its rms and nightly rms in the legend. Below: one panel per
    variant, its exposures in its colour over the original's in light grey.
    Last row, the two ways of looking at the same velocities without time:
    the distribution of all of them, and their periodograms overplotted.
    """
    dim_count = len(variants)
    runs = [original] + list(variants)
    colours = [ORIGINAL] + [variant_colour(variant_it, dim_count)
                            for variant_it in range(dim_count)]
    fig = plt.figure(figsize=(11, 6.1 + 1.9 * dim_count))
    grid = fig.add_gridspec(dim_count + 2, 1,
                            height_ratios=[2.3] + [1.0] * dim_count + [1.5])
    axes = [fig.add_subplot(grid[0])]
    axes += [fig.add_subplot(grid[variant_it + 1], sharex=axes[0])
             for variant_it in range(dim_count)]
    for axis_it in axes[:-1]:
        axis_it.tick_params(labelbottom=False)
    last = grid[dim_count + 1].subgridspec(1, 2, wspace=0.22)
    dv_histogram(fig.add_subplot(last[0]), runs, colours)
    periodogram_panel(fig.add_subplot(last[1]), runs, colours)
    centred = lambda run: run['v'] - np.median(run['v'])
    top = axes[0]
    for run, colour in zip(runs, colours):
        nightly_stats = nightly(run['t'], run['v'], run['e'],
                                run['longitude'])
        stats = run['stats']
        first = run is original
        # points and no line: a line between two nightly means draws a slope
        # across a gap of a fortnight that nothing measured, and on a campaign
        # with gaps that is most of what one ends up looking at
        top.plot(nightly_stats[0], nightly_stats[1] - np.median(run['v']),
                 'o', color=colour, ms=4.0 if first else 3.2, lw=0,
                 alpha=1.0 if first else 0.9, zorder=3 if first else 2,
                 label='{}: rms {:.1f}, nightly rms {:.1f} m/s'.format(
                     run['label'], stats['rms'], stats['nightly_rms']))
    top.axhline(0, color='0.7', lw=0.6)
    top.set_ylabel('nightly mean - median (m/s)', fontsize=8.5)
    top.legend(fontsize=7.5, frameon=False, loc='upper left')
    top.grid(alpha=0.15)
    top.tick_params(labelsize=8)
    lim = np.percentile(
        np.abs(np.concatenate([centred(run_it) for run_it in runs])), 99.5)
    for variant_it, (axis, run) in enumerate(zip(axes[1:], variants)):
        colour = colours[variant_it + 1]
        axis.errorbar(original['t'], centred(original), yerr=original['e'],
                      fmt='o', ms=2, lw=0.4, color='0.72', ecolor='0.8',
                      capsize=0, zorder=1)
        axis.errorbar(run['t'], centred(run), yerr=run['e'], fmt='o', ms=2.4,
                      lw=0.5, color=colour, ecolor=colour, alpha=0.8,
                      capsize=0, zorder=2)
        stats = run['stats']
        axis.set_title(
            '{}: rms {:.2f}, robust sigma {:.2f}, nightly rms {:.2f}, median'
            ' error {:.2f} m/s   (the original in grey)'.format(
                run['label'], stats['rms'], stats['robust'],
                stats['nightly_rms'], stats['median_error']), fontsize=8.2)
        axis.set_ylim(-1.15 * lim, 1.15 * lim)
        axis.axhline(0, color='0.6', lw=0.6)
        axis.set_ylabel('m/s', fontsize=8)
        axis.grid(alpha=0.15)
        axis.tick_params(labelsize=7.5)
    axes[-1].set_xlabel('rjd (BJD - 2400000)', fontsize=9)
    fig.suptitle(
        title
        or 'LBL velocities: the original and every variant, on the same'
           f" {original['t'].size} exposures", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def berv_rho(run: Dict) -> Optional[float]:
    """Spearman rho between a run's velocities and its BERV, or None.

    The number the BERV page exists for: a residual that follows the Earth's
    own motion is the instrument or the tellurics, not the star.
    """
    berv = run.get('berv')
    if berv is None or np.asarray(berv).size < 3:
        return None
    berv = np.asarray(berv, float)
    good = np.isfinite(berv) & np.isfinite(run['v'])
    if good.sum() < 3 or np.ptp(berv[good]) == 0:
        return None
    return float(spearmanr(run['v'][good], berv[good])[0])


def berv_figure(original: Dict, variants: List[Dict],
                title: Optional[str] = None) -> Optional[Any]:
    """The same velocities, against BERV instead of time.

    Time says whether a correction removed scatter; BERV says where the scatter
    came from. A residual that rides the Earth's velocity is telluric or
    instrumental, and on a time axis it hides inside a year: the same points
    against BERV put it on a line. Every panel is points alone, no line joining
    them, since neighbours in BERV are nights apart and a line between them
    would be a shape nothing measured.

    Returns None when the rdb carried no BERV column, so a caller can simply
    not add the page.
    """
    runs = [original] + list(variants)
    if any(run.get('berv') is None for run in runs):
        return None
    dim_count = len(variants)
    colours = [ORIGINAL] + [variant_colour(variant_it, dim_count)
                            for variant_it in range(dim_count)]
    fig = plt.figure(figsize=(11, 3.4 + 1.9 * dim_count))
    grid = fig.add_gridspec(dim_count + 1, 1,
                            height_ratios=[2.0] + [1.0] * dim_count)
    axes = [fig.add_subplot(grid[0])]
    axes += [fig.add_subplot(grid[variant_it + 1], sharex=axes[0])
             for variant_it in range(dim_count)]
    for axis_it in axes[:-1]:
        axis_it.tick_params(labelbottom=False)
    centred = lambda run: run['v'] - np.median(run['v'])       # noqa: E731

    top = axes[0]
    for run, colour in zip(runs, colours):
        rho = berv_rho(run)
        first = run is original
        rho_suffix = '' if rho is None else f', rho with BERV {rho:+.2f}'
        top.errorbar(run['berv'], centred(run), yerr=run['e'], fmt='o',
                     ms=3.4 if first else 2.8, lw=0.4, color=colour,
                     ecolor=colour, alpha=0.9 if first else 0.8,
                     capsize=0, zorder=3 if first else 2,
                     label='{}: rms {:.1f} m/s{}'.format(
                         run['label'], run['stats']['rms'], rho_suffix))
    top.axhline(0, color='0.7', lw=0.6)
    top.set_ylabel('velocity - median (m/s)', fontsize=8.5)
    top.legend(fontsize=7.5, frameon=False, loc='upper left')
    top.grid(alpha=0.15)
    top.tick_params(labelsize=8)

    lim = np.percentile(
        np.abs(np.concatenate([centred(run_it) for run_it in runs])), 99.5)
    for variant_it, (axis, run) in enumerate(zip(axes[1:], variants)):
        colour = colours[variant_it + 1]
        axis.errorbar(original['berv'], centred(original),
                      yerr=original['e'], fmt='o', ms=2, lw=0.4,
                      color='0.72', ecolor='0.8', capsize=0, zorder=1)
        axis.errorbar(run['berv'], centred(run), yerr=run['e'], fmt='o',
                      ms=2.4, lw=0.5, color=colour, ecolor=colour,
                      alpha=0.8, capsize=0, zorder=2)
        rho, was = berv_rho(run), berv_rho(original)
        rho_text = 'n/a' if rho is None else f'{rho:+.2f}'
        was_text = 'n/a' if was is None else f'{was:+.2f}'
        axis.set_title(
            f"{run['label']}: rho with BERV {rho_text} (the original in"
            f' grey, {was_text})', fontsize=8.2)
        axis.set_ylim(-1.15 * lim, 1.15 * lim)
        axis.axhline(0, color='0.6', lw=0.6)
        axis.set_ylabel('m/s', fontsize=8)
        axis.grid(alpha=0.15)
        axis.tick_params(labelsize=7.5)
    axes[-1].set_xlabel('BERV (km/s)', fontsize=9)
    fig.suptitle(title or 'the same velocities against BERV', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def compare_main(args: argparse.Namespace) -> None:
    """--compare: the compilation of named LBL objects against the original."""
    rdb = lambda name: os.path.join(args.lbl_dir, 'lblrdb',
                                    f'lbl_{name}_{name}.rdb')
    time, velocity, error, table = rdb_rows(rdb(args.object))
    original = {'t': time, 'v': velocity, 'e': error, 'table': table,
                'label': args.original_label,
                'longitude': rdb_longitude(rdb(args.object))}
    variants = []
    for item in args.compare:
        name, _, label = item.partition('=')
        time, velocity, error, table = rdb_rows(rdb(name))
        variants.append({'t': time, 'v': velocity, 'e': error,
                         'table': table, 'label': label or name,
                         'longitude': rdb_longitude(rdb(name))})
    n_common = on_common(variants, original)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig = compilation_figure(original, variants, args.title)
    fig.savefig(args.out)
    plt.close(fig)
    log(f'wrote {args.out}: {len(variants)} variants on {n_common} common'
        ' exposures', 'info')
    for run in [original] + variants:
        stats = run['stats']
        msg = ('{:<44s} rms {:6.2f}  robust sigma {:6.2f}  nightly rms'
               ' {:6.2f}  median error {:5.2f}')
        margs = [run['label'], stats['rms'], stats['robust'],
                stats['nightly_rms'], stats['median_error']]
        log(msg.format(*margs), 'value')


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--object', required=True)
    parser.add_argument('--tags', nargs='+', default=None,
                        help='the runs, e.g. s2-o3v s3-o3v')
    parser.add_argument('--compare', nargs='+', default=None,
                        metavar='NAME=LABEL',
                        help='instead of a scan report, the compilation of'
                             ' these LBL objects against the original (the'
                             " object's own)")
    parser.add_argument('--original-label',
                        default='original, no PCA cleanup')
    parser.add_argument('--suffix', default='_PCA2D_{tag}',
                        help="the corrected objects' LBL names, as"
                             ' lbl.suffix spells them')
    parser.add_argument('--outputs', default='outputs')
    parser.add_argument('--lbl-dir', default='lbl')
    parser.add_argument('--title', default=None)
    parser.add_argument('--out', required=True, help='the PDF to write')
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.compare:
        return compare_main(args)
    if not args.tags:
        raise SystemExit(
            '--tags, the runs of a scan, or --compare, named LBL objects')
    tags = list(dict.fromkeys(args.tags))
    delivered_rdb = os.path.join(
        args.lbl_dir, 'lblrdb', f'lbl_{args.object}_{args.object}.rdb')
    if not os.path.exists(delivered_rdb):
        raise SystemExit(
            f'no LBL velocities for the delivered spectra: {delivered_rdb}')
    time, velocity, error, table = rdb_rows(delivered_rdb)
    delivered = {'t': time, 'v': velocity, 'e': error, 'table': table,
                 'longitude': rdb_longitude(delivered_rdb)}
    loaded = {tag: load_run(args.object, tag, args.suffix, args.outputs,
                            args.lbl_dir)
              for tag in tags}
    runs = sorted((loaded[tag] for tag in tags if loaded[tag] is not None),
                  key=lambda run_it: (run_it['n_star'], run_it['n_earth']))
    if not runs:
        raise SystemExit('none of the runs has LBL velocities yet')
    n_common = on_common(runs, delivered)
    groups = [(kind, fixed,
              [loaded[tag_it] for tag_it in members
               if loaded[tag_it] is not None])
              for kind, fixed, members
              in scan_groups([run_it['tag'] for run_it in runs])]
    from .lbltemplate import resproj_divides_in_place
    title = (args.title
             or f'{args.object}: LBL velocities across component counts')
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    delivered['label'] = args.original_label
    for run in runs:
        run['label'] = run['tag']
    pages = [lambda: summary_page(delivered, runs, n_common, title),
             lambda: compilation_figure(delivered, runs),
             lambda: metrics_page(delivered, groups) if groups else None,
             lambda: matrix_page(delivered, runs)]
    pages += [lambda group_it=group_it: series_page(
        delivered, group_it[2], group_name(group_it[0], group_it[1]))
        for group_it in groups]
    pages += [lambda: conditions_page(runs),
              lambda: strpca_page(runs, resproj_divides_in_place())]
    with PdfPages(args.out) as pdf:
        for page in pages:
            fig = page()
            if fig is not None:
                pdf.savefig(fig)
                plt.close(fig)
    log(f'wrote {args.out}: {len(runs)} runs on {n_common} common exposures',
        'info')
    for run in [delivered] + runs:
        stats = run['stats']
        msg = ('{:<10s} rms {:6.2f}  robust sigma {:6.2f}  nightly rms'
               ' {:6.2f}  median error {:5.2f}')
        margs = [run.get('tag', 'delivered'), stats['rms'], stats['robust'],
                stats['nightly_rms'], stats['median_error']]
        log(msg.format(*margs), 'value')


if __name__ == '__main__':
    main()
