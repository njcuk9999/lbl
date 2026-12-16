#!/usr/bin/env python
"""The velocities a run produced, added to that run's own report.

A run ends with LBL, whose velocities are written to an rdb under the LBL
tree's lblrdb folder. A correction is worth what it does to the velocities,
so the numbers belong in the document the run leaves behind, beside
the river plots that show what was subtracted. Every star of the run gets a
page, joint runs included, and when lbl.before was on (the delivered spectra
measured too) each page is the comparison rather than one curve on its own.

Appended to the report after the LBL stage, because that is when the rdb
exists; the report itself is bound at the figures stage, long before.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from .logger import log
from .nights import run_longitude
from .lblscan import (AFTER, BEFORE, berv_figure, compilation_figure,
                      nightly, rdb_rows, velocity_stats)


def rdb_path(data_dir: str, name: str) -> str:
    """Where LBL keeps the rdb of one object."""
    return os.path.join(data_dir, 'lblrdb',
                         'lbl_{0}_{0}.rdb'.format(name))


def load_series(data_dir: str, name: str, label: str,
                longitude: float) -> Optional[Dict[str, Any]]:
    """One rdb as the dict the figures take, or None when it is not there.
    `longitude` is the observatory's east longitude [deg], where its nights
    are cut (local noon there)."""
    path = rdb_path(data_dir, name)
    if not os.path.exists(path):
        return None
    times, velocities, errors, table = rdb_rows(path)
    if times.size == 0:
        msg = '  {0} has no finite velocity in it'
        margs = [os.path.basename(path)]
        log(msg.format(*margs), 'warn')
        return None
    return {'t': times, 'v': velocities, 'e': errors, 'table': table,
            'label': label, 'name': name, 'path': path,
            'berv': berv_of(table), 'longitude': longitude,
            'stats': velocity_stats(times, velocities, errors, longitude)}


def berv_of(table: Table) -> Optional[np.ndarray]:
    """The BERV column of an rdb, or None when it has none.

    LBL spells it BERV; a hand-made rdb, and the ones the tests write, may not
    carry it at all, and that is not an error: it costs the BERV page and
    nothing else.
    """
    for column in table.colnames:
        if column.strip().lower() == 'berv':
            berv = np.asarray(table[column], float)
            return berv if np.isfinite(berv).any() else None
    return None


def on_common(
        series: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], int]:
    """Every series cut to the exposures they all have.

    Two runs compared on different exposures are not compared: a corrected set
    that lost its three worst nights would read as an improvement made of
    nothing. Returns a NEW list, so the callers' own stats stay intact.
    """
    key = lambda time_values: np.round(time_values, 6)        # noqa: E731
    common = key(series[0]['t'])
    for run in series[1:]:
        common = np.intersect1d(common, key(run['t']))
    out = []
    for run in series:
        keep = np.isin(key(run['t']), common)
        cut = dict(run)
        cut['t'] = run['t'][keep]
        cut['v'] = run['v'][keep]
        cut['e'] = run['e'][keep]
        cut['table'] = run['table'][keep]
        if run.get('berv') is not None:
            cut['berv'] = run['berv'][keep]
        cut['stats'] = velocity_stats(cut['t'], cut['v'], cut['e'],
                                       cut['longitude'])
        out.append(cut)
    return out, int(common.size)


def solo_figure(run: Dict[str, Any], title: str) -> Figure:
    """One set of velocities on its own: the exposures, and the nightly means.

    What a run looks like when lbl.before was off. It says the same numbers as
    a comparison page, without the thing to compare against, and says so.
    """
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.0), sharex=True,
                              gridspec_kw={'height_ratios': [1.0, 1.0]})
    centred = run['v'] - np.median(run['v'])
    stats = run['stats']
    axes[0].errorbar(run['t'], centred, yerr=run['e'], fmt='o', ms=2.6,
                      lw=0.5, color=AFTER, ecolor=AFTER, alpha=0.85,
                      capsize=0)
    axes[0].set_title(
        'every exposure: rms {0:.2f}, robust sigma {1:.2f}, median'
        ' error {2:.2f} m/s'.format(stats['rms'], stats['robust'],
                                     stats['median_error']), fontsize=8.5)
    nightly_vals = nightly(run['t'], run['v'], run['e'], run['longitude'])
    # points and no line joining them: consecutive nights can be a fortnight
    # apart, and the line drawn across the gap is a shape nothing measured
    axes[1].errorbar(nightly_vals[0],
                      nightly_vals[1] - np.median(run['v']),
                      yerr=nightly_vals[2], fmt='o',
                      ms=4, lw=0, color=AFTER, ecolor=AFTER, capsize=0)
    axes[1].set_title(
        '{0:d} nightly weighted means: nightly rms {1:.2f} m/s'.format(
            stats['nights'], stats['nightly_rms']), fontsize=8.5)
    for axis in axes:
        axis.axhline(0, color='0.7', lw=0.6)
        axis.set_ylabel('m/s', fontsize=8.5)
        axis.grid(alpha=0.15)
        axis.tick_params(labelsize=8)
    axes[-1].set_xlabel('rjd (BJD - 2400000)', fontsize=9)
    fig.suptitle(
        title + '   (no uncorrected velocities: lbl.before was off)',
        fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def numbers(star: str, series: List[Dict[str, Any]],
           n_common: int) -> str:
    """The stats of one star's series, as text for the report's number page."""
    head = '{0}   {1:d} exposures in common, {2:d} nights'.format(
        star, n_common, series[-1]['stats']['nights'])
    rows = ['  {0:<26} {1:>8} {2:>8} {3:>8} {4:>8} {5:>6}'.format(
        '', 'rms', 'robust', 'nightly', 'med err', 'n')]
    for run in series:
        stats = run['stats']
        rows.append(
            '  {0:<26} {1:>8.2f} {2:>8.2f} {3:>8.2f} {4:>8.2f} {5:>6d}'
            .format(run['label'], stats['rms'], stats['robust'],
                    stats['nightly_rms'], stats['median_error'],
                    stats['n']))
    if len(series) == 2:
        before, after = series[0]['stats'], series[1]['stats']
        for key, what in (('rms', 'rms'), ('nightly_rms', 'nightly rms')):
            if before[key] > 0:
                rows.append(
                    '  {0:<26} {1:>8.2f}x   {2}'.format(
                        'gain in ' + what, before[key] / after[key],
                        'above 1 is better'))
    return head + '\n' + '\n'.join(rows)


def stars_of(plan: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    """[(star, object name in LBL before, after)] for every star of a run.

    A joint run corrects several stars off one observer basis and LBL measures
    each of them on its own, so a joint report needs one page per star. The
    names are built exactly as the LBL stage built them (lbl.object_names), so
    a suffix changed in the config cannot make this look somewhere else.
    """
    from .lbl import object_names
    config, tag = plan['config'], plan['tag']
    members = plan.get('members')
    stars = ([member['object'] for member in members] if members
            else [config['input']['object']])
    return [(star,) + object_names(config, star, tag) for star in stars]


def report_path(plan: Dict[str, Any]) -> Optional[str]:
    """The bundle this run left, or None when the figures stage did not run."""
    from .naming import report_name

    config = plan['config']
    stem = report_name(config['input'].get('object'), plan['tag'],
                        (config.get('provenance') or {}).get('run_hash'))
    path = os.path.join(plan['outdir'], stem + '.pdf')
    return path if os.path.exists(path) else None


def velocity_pages(plan: Dict[str, Any],
                   out: Optional[str] = None) -> Optional[str]:
    """Draw the RV pages of a run and append them to its report.

    Returns the path written, or None when LBL has measured nothing yet.
    """
    config = plan['config']
    block = config.get('lbl') or {}
    data_dir = block.get('directory') or 'lbl'
    asked_before = bool(block.get('before', True))
    # the nights, cut at local noon at the instrument's observatory
    longitude = run_longitude(config, need='the velocity pages')

    pages, text = [], []
    for star, before_name, after_name in stars_of(plan):
        after = load_series(data_dir, after_name, 'corrected', longitude)
        if after is None:
            msg = 'no LBL velocities for {0} yet ({1}): no RV page for it'
            margs = [star, rdb_path(data_dir, after_name)]
            log(msg.format(*margs), 'warn')
            continue
        series = [after]
        if asked_before:
            before = load_series(data_dir, before_name, 'delivered',
                                  longitude)
            if before is None:
                msg = ('lbl.before is on but {0} has no rdb: the page for'
                       ' {1} shows the corrected velocities alone')
                margs = [rdb_path(data_dir, before_name), star]
                log(msg.format(*margs), 'warn')
            else:
                series = [before, after]
        if len(series) == 2:
            cut, n_common = on_common(series)
            fig = compilation_figure(
                cut[0], cut[1:],
                title='{0}: LBL velocities, delivered and corrected, on the'
                      ' same {1:d} exposures'.format(star, n_common))
        else:
            cut, n_common = series, series[0]['stats']['n']
            fig = solo_figure(
                cut[0],
                '{0}: LBL velocities of the corrected spectra'.format(star))
        pages.append(fig)
        # the same points against BERV: time says whether the scatter went
        # down, BERV says whether what is left follows the Earth
        against_berv = berv_figure(
            cut[0], cut[1:],
            title='{0}: the same velocities against BERV'.format(star))
        if against_berv is None:
            msg = '  {0} has no BERV column: no page against BERV for {1}'
            margs = [os.path.basename(cut[-1]['path']), star]
            log(msg.format(*margs), 'warn')
        else:
            pages.append(against_berv)
        text.append(numbers(star, cut, n_common))

    if not pages:
        return None

    out = out or report_path(plan) or os.path.join(
        plan['outdir'], '{0}_{1}_velocities.pdf'.format(
            config['input'].get('object'), plan['tag']))
    tmp = out + '.rv.pdf'
    with PdfPages(tmp) as pdf:
        from .figures.bundle import text_pages
        text_pages(pdf, 'The velocities, in numbers (m/s)',
                   '\n\n'.join(text) + '\n\n'
                   + "rms and robust sigma are about the median; nightly"
                     " rms is the scatter of the weighted nightly means;"
                     " med err is the median of LBL's own error bar."
                     " Every series of a star is cut to the exposures"
                     " they share before anything is measured.", size=8.0)
        for fig in pages:
            pdf.savefig(fig)
            plt.close(fig)

    if os.path.exists(out) and out.endswith('.pdf') and os.path.getsize(out):
        _append(out, tmp)
        os.remove(tmp)
    else:
        os.replace(tmp, out)
    msg = '{0:d} RV page{1} added to {2}'
    margs = [len(pages), '' if len(pages) == 1 else 's', out]
    log(msg.format(*margs), 'value')
    return out


def _append(report: str, extra: str) -> None:
    """Put `extra`'s pages at the end of `report`, keeping its outline."""
    from pypdf import PdfReader, PdfWriter
    base, add = PdfReader(report), PdfReader(extra)
    writer = PdfWriter()
    writer.append(base)
    start = len(base.pages)
    for page in add.pages:
        writer.add_page(page)
    writer.add_outline_item('The velocities LBL measured', start)
    with open(report, 'wb') as handle:
        writer.write(handle)
