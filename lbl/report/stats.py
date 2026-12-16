"""The numbers that head the report, in one table.

Kept apart from the figures so that the same numbers can be read by anything
else that wants them, and so that the table and the plots can never disagree.
"""
import datetime
import os
from statistics import NormalDist
from typing import List, Optional, Tuple

import numpy as np
from astropy.table import Table

from lbl.core.astro import night_number
from lbl.report import series as S

#: the scatter of a gaussian over its median absolute deviation,
#:    1 / Phi^-1(3/4) (about 1.4826): the MAD of a gaussian of sigma 1 is
#:    the quantile 3/4 of the standard normal
MAD_TO_SIGMA = 1.0 / NormalDist().inv_cdf(0.75)


def _now() -> str:
    """The moment the report was written, to the minute."""
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        '%Y-%m-%d %H:%M')


def robust_sigma(values: np.ndarray) -> float:
    """The robust scatter: the median absolute deviation times
    MAD_TO_SIGMA, the standard deviation for a gaussian.

    Quoted beside the plain rms rather than instead of it. The two do not
    measure the same thing: the MAD only sees the core of the distribution,
    the rms weighs the tails, and a correction that straightens the tails
    while spoiling the core makes them disagree. One outlier is enough to
    make an rms unreadable, so neither alone tells the story.
    """
    values = np.asarray(values, dtype=float)
    good = values[np.isfinite(values)]
    if good.size < 2:
        return float('nan')
    return float(MAD_TO_SIGMA * np.median(np.abs(good - np.median(good))))


def _span(values: np.ndarray) -> Optional[Tuple[float, float, float]]:
    values = np.asarray(values, dtype=float)
    good = values[np.isfinite(values)]
    if good.size == 0:
        return None
    return float(np.min(good)), float(np.median(good)), float(np.max(good))


def summarise(table: Table, longitude: Optional[float]
             ) -> List[Tuple[str, str, str]]:
    """Every number the summary table shows, as (label, value, unit) rows.
    The velocities are those with a finite time, value and error bar.

    The nights are cut at local noon at the observatory, at east longitude
    `longitude` [deg] (lbl.core.astro.observatory_longitude). None when it
    is not known: the rows that count nights are then left out, rather than
    counted at another boundary."""
    time = np.asarray(table[S.TIME], dtype=float)
    vrad = np.asarray(table[S.VELOCITY], dtype=float)
    svrad = np.asarray(table[S.ERROR], dtype=float)
    good = np.isfinite(time) & np.isfinite(vrad) & np.isfinite(svrad)
    time, vrad, svrad = time[good], vrad[good], svrad[good]
    centred = vrad - np.median(vrad)

    # WHICH LBL WROTE THIS, and from where: a report that does not say which
    # code produced it cannot be compared with another one six months later.
    rows = []
    try:
        from lbl.core import base
        rows.append(('LBL version',
                     f'{base.__version__} ({base.__date__})', ''))
        rows.append(('LBL path', os.path.dirname(os.path.dirname(
            os.path.abspath(base.__file__))), ''))
    except Exception:                                         # noqa: BLE001
        pass
    rows.append(('Report written', _now(), 'UTC'))
    rows += [('Epochs', f'{len(time)}', ''),
            ('Time span', f'{(np.max(time) - np.min(time)):.1f}', 'days')]
    if longitude is not None:
        rows.append(('Nights',
                     f'{len(np.unique(night_number(time, longitude)))}',
                     ''))
    rows += [('Systemic velocity', f'{np.median(vrad):.1f}', 'm/s'),
            ('rms', f'{np.std(centred, ddof=1):.2f}', 'm/s'),
            ('Robust scatter (MAD)', f'{robust_sigma(centred):.2f}', 'm/s'),
            ('Median error bar', f'{np.median(svrad):.2f}', 'm/s')]

    # the ratio that says whether the scatter is explained by the error bars
    median_err = np.median(svrad)
    if np.isfinite(median_err) and median_err > 0:
        rows.append(('Excess over the error bars',
                     f'{(robust_sigma(centred) / median_err):.2f}', ''))

    # the nightly scatter, which drops anything that varies within a night
    if longitude is not None:
        nights = night_number(time, longitude)
        binned = np.array([np.median(centred[nights == one])
                           for one in np.unique(nights)])
        if binned.size > 2:
            rows.append(('Nightly rms', f'{np.std(binned, ddof=1):.2f}',
                         'm/s'))

    # how far the outliers reach, in units of the robust scatter
    scatter = robust_sigma(centred)
    if np.isfinite(scatter) and scatter > 0:
        reach = np.max(np.abs(centred)) / scatter
        rows.append(('Largest excursion', f'{reach:.1f}', 'MAD'))
        rows.append(('Beyond 5 MAD',
                     f'{int(np.sum(np.abs(centred) > 5 * scatter))}', ''))

    for name, label, unit in ((S.BERV, 'BERV span', 'km/s'),
                              (S.AIRMASS, 'Airmass', '')):
        values = S.column(table, name)
        if values is None:
            continue
        span = _span(values)
        if span is None:
            continue
        if name == S.BERV:
            rows.append((label, f'{span[2] - span[0]:.1f} '
                         f'({span[0]:.1f} to {span[2]:.1f})', unit))
        else:
            rows.append((label, f'{span[0]:.2f} to {span[2]:.2f} '
                         f'(median {span[1]:.2f})', unit))

    # the telluric exponents, only when the correction ran
    for name, label in ((S.WATER, 'Water exponent'),
                        (S.DRY, 'Dry exponent')):
        values = S.column(table, name)
        if values is None:
            continue
        span = _span(values)
        if span is None:
            continue
        rows.append((label, f'{span[0]:.3f} to {span[2]:.3f} '
                     f'(median {span[1]:.3f})', ''))
    return rows
