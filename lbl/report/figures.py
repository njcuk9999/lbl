"""The pages of an LBL run report.

Each function draws one page and returns it; none writes a file, `main`
assembles them. The periodogram is lbl.report.periodogram, the false
inclusion probability lbl.report.fip, the fit of K at published ephemerides
lbl.report.kepfit.
"""
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from lbl.core import base_classes
from lbl.report import series as S
from lbl.report.stats import robust_sigma as _mad

LblException = base_classes.LblException


#: THE PERIODS THE EYE SHOULD RECOGNISE on any periodogram. A peak that sits
#: on one of them is almost always the sampling and not the star: the day is
#: the observing cadence itself, the lunar month is when a target is
#: reachable, and the year is the seasonal window. They are drawn on every
#: page that has a period axis.
LANDMARKS = ((1.0, 'day'), (29.53, 'lunar month'), (365.25, 'year'))


def _landmarks(axis: Any,
               periods: Tuple[Tuple[float, str], ...] = LANDMARKS,
               known: Optional[List[float]] = None) -> None:
    """Draw the day, month and year lines, and any known period."""
    import numpy as np

    low, high = axis.get_xlim()
    for value, name in periods:
        if not (low < value < high):
            continue
        axis.axvline(value, color='0.45', lw=0.9, ls='--', zorder=0)
        axis.annotate(name, xy=(value, 1.0),
                      xycoords=('data', 'axes fraction'),
                      xytext=(2, -2), textcoords='offset points',
                      rotation=90, va='top', ha='left', fontsize=7,
                      color='0.35')
    for one in (known or []):
        value = float(one)
        if not (low < value < high):
            continue
        axis.axvline(value, color='C3', lw=0.9, ls=':', alpha=0.8, zorder=0)
        axis.annotate('{:.4g} d'.format(value), xy=(value, 0.0),
                      xycoords=('data', 'axes fraction'),
                      xytext=(2, 2), textcoords='offset points',
                      rotation=90, va='bottom', ha='left', fontsize=7,
                      color='C3')


#: |V_tot| [km/s] under which the star's lines sit on the telluric lines,
#:    within about one resolution element (lbl.pca2d.bervbias.CLOSE_KMS)
VTOT_CLOSE = 4.0


def vtot_cmap() -> Any:
    """The colours of V_tot: blue below zero, red above, darkest at zero and
    paling away from it, the hue changing abruptly at zero. The epochs whose
    star lines sit on the tellurics are the ones that stand out, and which
    side of them each is reads at a glance; a diverging map pale at zero
    would hide exactly those."""
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    below = LinearSegmentedColormap.from_list('below', ['#d4e2f1', '#08306b'])
    above = LinearSegmentedColormap.from_list('above', ['#67000d', '#f6d3c9'])
    ramp = np.linspace(0.0, 1.0, 128)
    return ListedColormap(np.vstack([below(ramp), above(ramp)]), name='vtot')


def total_velocity(vrad: np.ndarray, berv: np.ndarray,
                   systemic: float) -> Union[float, np.ndarray]:
    """V_tot [km/s], the star's velocity in the telluric frame: its systemic
    velocity [km/s] plus the series less its median [m/s], less the BERV
    [km/s], composed relativistically (lbl.core.math.add_velocities)"""
    from lbl.core import math as mp
    star = systemic * 1000.0 + (vrad - np.nanmedian(vrad))
    return mp.add_velocities(star, -1000.0 * np.asarray(berv, float)) / 1000.0


def page_sequence(plt: Any, table: Dict[str, Any], title: str,
                  systemic: Optional[float] = None) -> Any:
    """The velocity series, with its error bars, each epoch coloured by the
    star's velocity in the telluric frame, V_tot, when its systemic velocity
    is known (systemic, km/s: SIMBAD's, series.systemic_velocity), else by
    its BERV: the report's first figure (main._build puts it before the
    table). The figure's `coloured_by` says which ('V_tot' or 'BERV').

    WHY BY V_TOT. A residual from the telluric lines is largest where the
    star's lines sit on them, |V_tot| of a few km/s, and changes sign with
    V_tot: the epochs near zero, darkest, are the ones to look at, and
    their colours say on which side of the tellurics each one is. Without
    the systemic velocity, the BERV: a residual that follows it is not
    stellar (the Earth's own motion: the atmosphere, the wavelength
    solution, a frame left undone), and shows as a seasonal pattern whose
    colours line up. page_berv measures it.
    """
    time = np.asarray(table[S.TIME], dtype=float)
    vrad = np.asarray(table[S.VELOCITY], dtype=float)
    svrad = np.asarray(table[S.ERROR], dtype=float)
    centred = vrad - np.median(vrad)
    berv = S.column(table, S.BERV)
    has_berv = berv is not None and np.isfinite(berv).any()
    vtot = (total_velocity(vrad, berv, systemic)
            if has_berv and systemic is not None else None)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7),
                             gridspec_kw=dict(height_ratios=[2, 1]))
    fig.coloured_by = None
    if vtot is not None:
        axes[0].errorbar(time, centred, yerr=svrad, fmt='none', ecolor='0.65',
                         lw=0.7, zorder=2)
        # symmetric about zero, so that zero is where the hue changes
        limit = max(10.0, 5.0 * np.ceil(np.nanmax(np.abs(vtot)) / 5.0))
        close = np.abs(vtot) < VTOT_CLOSE
        scatter = axes[0].scatter(time, centred, c=vtot, cmap=vtot_cmap(),
                                  vmin=-limit, vmax=limit, s=20,
                                  edgecolors='0.25', linewidths=0.3,
                                  zorder=3)
        # the epochs on the tellurics, outlined
        axes[0].scatter(time[close], centred[close], s=34, facecolors='none',
                        edgecolors='k', linewidths=0.9, zorder=4)
        bar = fig.colorbar(scatter, ax=axes[0], pad=0.01)
        for sign in (-1, 1):
            bar.ax.axhline(sign * VTOT_CLOSE, color='k', lw=0.8, ls='--')
        bar.set_label('$V_\\mathrm{tot}$ = $V_\\mathrm{sys}$ + vrad - BERV'
                      ' (km s$^{-1}$)')
        fig.coloured_by = 'V_tot'
    elif has_berv:
        axes[0].errorbar(time, centred, yerr=svrad, fmt='none', ecolor='0.65',
                         lw=0.7, zorder=2)
        scatter = axes[0].scatter(time, centred, c=berv, cmap='coolwarm',
                                  s=20, edgecolors='0.25', linewidths=0.3,
                                  zorder=3)
        bar = fig.colorbar(scatter, ax=axes[0], pad=0.01)
        bar.set_label('BERV (km s$^{-1}$)')
        fig.coloured_by = 'BERV'
    else:
        axes[0].errorbar(time, centred, yerr=svrad, fmt='o', ms=3, lw=0.8,
                         capsize=0, alpha=0.85)
    axes[0].axhline(0.0, color='k', lw=0.8, ls=':')
    axes[0].set_xlabel('Reduced Julian date (RJD = BJD - 2400000, days)')
    axes[0].set_ylabel('Radial velocity, median removed (m s$^{-1}$)')
    axes[0].set_title('{:d} epochs: rms {:.2f}, MAD {:.2f}, median error bar'
                      ' {:.2f} (all m s$^{{-1}}$)'.format(
                          len(time), np.std(centred, ddof=1), _mad(centred),
                          np.median(svrad)), fontsize=10)
    # BOTH SCATTERS SIDE BY SIDE, because they do not measure the same thing:
    # the MAD only sees the core, the rms weighs the tails, and a correction
    # that straightens the tails while spoiling the core makes them disagree
    axes[1].hist(centred, bins=max(10, int(np.sqrt(len(centred)))),
                 color='C0', alpha=0.75)
    for sign in (-1, 1):
        axes[1].axvline(sign * _mad(centred), color='k', lw=0.9, ls='--')
    axes[1].set_xlabel('Radial velocity, median removed (m s$^{-1}$)')
    axes[1].set_ylabel('Number of epochs')
    axes[1].set_title('Distribution of the same velocities; dashed lines at'
                      ' plus and minus one MAD', fontsize=9)
    for axis in axes:
        axis.grid(alpha=0.3)
    if fig.coloured_by == 'V_tot':
        coloured = ('each epoch coloured by $V_\\mathrm{{tot}}$, the star\'s'
                    ' velocity in the telluric frame,\n($V_\\mathrm{{sys}}$ ='
                    ' {:.2f} km s$^{{-1}}$ from SIMBAD; outlined: '
                    '$|V_\\mathrm{{tot}}|$ < {:g} km s$^{{-1}}$, the star\'s'
                    ' lines on the tellurics)'.format(systemic, VTOT_CLOSE))
    elif fig.coloured_by == 'BERV':
        coloured = 'each epoch coloured by its BERV,\n'
    else:
        coloured = 'no BERV in the table,\n'
    fig.suptitle('The velocity series, {} and how its scatter is'
                 ' distributed'.format(coloured), fontsize=10)
    fig.tight_layout()
    return fig


def subtract_orbits(table: Dict[str, Any],
                    planets: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of the table whose velocities have the known orbits taken out
    (PLANETS), for the periodogram and the FIP after them"""
    from lbl.science import planets as kepler

    out = dict(table)
    time = np.asarray(table[S.TIME], dtype=float) + 2400000.0
    out[S.VELOCITY] = (np.asarray(table[S.VELOCITY], dtype=float)
                       - kepler.star_velocity(time, planets['orbits']))
    return out


def page_phase(plt: Any, table: Dict[str, Any], title: str,
               planets: Optional[Dict[str, Any]]) -> Optional[Any]:
    """The velocities folded on each orbit the template was made on
    (PLANETS), with its Keplerian. For each orbit, the others and one
    constant (their weighted mean residual) are taken out first."""
    if planets is None:
        return None
    from lbl.science import planets as kepler

    time = np.asarray(table[S.TIME], dtype=float) + 2400000.0
    vrad = np.asarray(table[S.VELOCITY], dtype=float)
    svrad = np.asarray(table[S.ERROR], dtype=float)
    good = np.isfinite(time) & np.isfinite(vrad) & np.isfinite(svrad)
    time, vrad, svrad = time[good], vrad[good], svrad[good]
    orbits = planets['orbits']
    models = [kepler.orbit_velocity(time, orbit) for orbit in orbits]
    total = np.sum(models, axis=0)
    weights = 1.0 / np.maximum(svrad, 1e-3) ** 2
    offset = np.sum(weights * (vrad - total)) / np.sum(weights)
    residual = vrad - offset - total

    fig, axes = plt.subplots(len(orbits), 1, squeeze=False,
                             figsize=(10, 2.0 + 3.2 * len(orbits)))
    for axis, orbit, model in zip(axes[:, 0], orbits, models):
        # phase 0 at the conjunction (the transit) when the orbit gives it,
        #   at periastron otherwise
        at_conj = orbit.get('t0') is not None
        ref = orbit['t0'] if at_conj else kepler.periastron_time(orbit)
        period = float(orbit['period'])
        phase = np.mod((time - ref) / period + 0.5, 1.0) - 0.5
        folded = vrad - offset - (total - model)
        axis.errorbar(phase, folded, yerr=svrad, fmt='o', ms=3, lw=0.8,
                      capsize=0, alpha=0.8, label='LBL velocities')
        grid = np.linspace(-0.5, 0.5, 600)
        axis.plot(grid, kepler.orbit_velocity(ref + grid * period, orbit),
                  color='C3', lw=1.2, label='Keplerian of the catalog')
        axis.axhline(0.0, color='k', lw=0.6, ls=':')
        axis.set_xlim(-0.5, 0.5)
        axis.set_xlabel('Phase (0 = {})'.format(
            'inferior conjunction' if at_conj else 'periastron'))
        axis.set_ylabel('Radial velocity (m s$^{-1}$)')
        axis.set_title('{}: P = {:.6g} d, K = {:.2f} m s$^{{-1}}$, e ='
                       ' {:.3f}; rms about the model {:.2f} m s$^{{-1}}$'
                       .format(orbit.get('name', '?'), period, orbit['k'],
                               orbit['e'], np.std(residual, ddof=1)
                               if len(residual) > 1 else np.nan),
                       fontsize=9)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8, loc='best')
    fig.suptitle('{}: the velocities folded on the orbits the template was '
                 'made on ({}), other companions and a constant of {:.1f} '
                 'm s$^{{-1}}$ taken out'.format(
                     title, planets['catalog'], offset),
                 fontsize=10)
    fig.tight_layout()
    return fig


#: the jitter's search range [m/s], on a log scale
JITTER_RANGE = (1e-3, 1e3)
#: the acceleration's unit: m/s per year
YEAR = 365.25


def fit_orbits_trend(time: np.ndarray, vrad: np.ndarray, svrad: np.ndarray,
                     orbits: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The known orbits and an acceleration fitted together: a constant, a
    slope in time and each orbit's K (its shape, P, e, omega and the time of
    conjunction or periastron, held at the catalogue's), by weighted least
    squares, with a jitter added to the error bars and chosen by maximum
    likelihood. Returns dict(coef, err, cov, jitter, tmid, names, model,
    residual): coef = [constant, slope per day, K of each orbit]."""
    from scipy.optimize import minimize_scalar

    from lbl.science import planets as kepler

    tmid = float(np.mean(time))
    shapes = [kepler.orbit_velocity(time, dict(orbit, k=1.0))
              for orbit in orbits]
    design = np.column_stack([np.ones_like(time), time - tmid] + shapes)

    def solve(jitter: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                      float, np.ndarray]:
        var = svrad ** 2 + jitter ** 2
        root = 1.0 / np.sqrt(var)
        normal = (design * (1.0 / var)[:, None]).T @ design
        cov = np.linalg.inv(normal)
        coef = cov @ ((design * (1.0 / var)[:, None]).T @ vrad)
        resid = vrad - design @ coef
        nll = 0.5 * float(np.sum(resid ** 2 / var + np.log(var)))
        return coef, cov, resid, nll, root

    found = minimize_scalar(
        lambda log_jitter: solve(np.exp(log_jitter))[3],
        bounds=np.log(JITTER_RANGE), method='bounded')
    jitter = float(np.exp(found.x))
    # the bounded search can miss a minimum at its lower edge (no jitter)
    if solve(JITTER_RANGE[0])[3] <= solve(jitter)[3]:
        jitter = JITTER_RANGE[0]
    coef, cov, resid, _, _ = solve(jitter)
    return dict(coef=coef, err=np.sqrt(np.diag(cov)), cov=cov,
                jitter=jitter, tmid=tmid,
                names=[orbit.get('name', '?') for orbit in orbits],
                model=design @ coef, residual=resid, shapes=shapes)


def page_phase_trend(plt: Any, table: Dict[str, Any], title: str,
                     planets: Optional[Dict[str, Any]]) -> Optional[Any]:
    """The known orbits and an acceleration fitted together
    (fit_orbits_trend): the series with the total model, its residuals, and
    each orbit folded with the rest of the model taken out, its fitted K
    beside the catalogue's."""
    if planets is None or not planets.get('orbits'):
        return None
    from lbl.science import planets as kepler

    time = np.asarray(table[S.TIME], dtype=float) + 2400000.0
    vrad = np.asarray(table[S.VELOCITY], dtype=float)
    svrad = np.asarray(table[S.ERROR], dtype=float)
    good = (np.isfinite(time) & np.isfinite(vrad) & np.isfinite(svrad)
            & (svrad > 0))
    orbits = planets['orbits']
    if good.sum() < len(orbits) + 4:
        return None
    time, vrad, svrad = time[good], vrad[good], svrad[good]
    fit = fit_orbits_trend(time, vrad, svrad, orbits)
    coef, err = fit['coef'], fit['err']
    slope, slope_err = coef[1] * YEAR, err[1] * YEAR
    total_err = np.sqrt(svrad ** 2 + fit['jitter'] ** 2)
    rjd = time - 2400000.0

    fig, axes = plt.subplots(2 + len(orbits), 1, squeeze=False,
                             figsize=(10, 5.0 + 3.0 * len(orbits)),
                             gridspec_kw=dict(height_ratios=[2.2, 1.0]
                                              + [2.0] * len(orbits)))
    axes = axes[:, 0]
    # THE SERIES AND THE TOTAL MODEL, on a fine grid in time, and the
    #   acceleration alone
    grid = np.linspace(time.min(), time.max(), 20000)
    shapes = [kepler.orbit_velocity(grid, dict(orbit, k=1.0))
              for orbit in orbits]
    trend = coef[0] + coef[1] * (grid - fit['tmid'])
    total = trend + sum(amp * curve for amp, curve in zip(coef[2:], shapes))
    axes[0].errorbar(rjd, vrad, yerr=total_err, fmt='o', ms=3, lw=0.7,
                     capsize=0, alpha=0.8, label='LBL velocities (errors'
                     ' with the jitter)')
    # a short period over years fills a band: drawn thin, with the model's
    #   value at each epoch, which is what the points are compared with
    axes[0].plot(grid - 2400000.0, total, color='C3', lw=0.4, alpha=0.35,
                 label='total model: orbits + acceleration + constant')
    axes[0].plot(rjd, fit['model'], 's', ms=4, mfc='none', mec='C3',
                 mew=0.9, label='total model at the epochs')
    axes[0].plot(grid - 2400000.0, trend, color='k', lw=1.2, ls='--',
                 label='acceleration {:+.3f} $\\pm$ {:.3f} m s$^{{-1}}$'
                       ' yr$^{{-1}}$'.format(slope, slope_err))
    axes[0].set_ylabel('Radial velocity (m s$^{-1}$)')
    axes[0].legend(fontsize=8, loc='best')
    axes[0].set_title('jitter {:.2f} m s$^{{-1}}$, rms of the residuals'
                      ' {:.2f} m s$^{{-1}}$, {:d} epochs'.format(
                          fit['jitter'], float(np.std(fit['residual'],
                                                      ddof=len(coef))),
                          time.size), fontsize=9)
    axes[1].errorbar(rjd, fit['residual'], yerr=total_err, fmt='o', ms=3,
                     lw=0.7, capsize=0, alpha=0.8, color='0.3')
    axes[1].axhline(0.0, color='k', lw=0.6, ls=':')
    axes[1].set_ylabel('Residual (m s$^{-1}$)')
    axes[1].set_xlabel('Reduced Julian date (RJD = BJD - 2400000, days)')
    # EACH ORBIT FOLDED, the constant, the acceleration and the other
    #   orbits taken out: the fitted K drawn, the catalogue's dashed
    for orbit_it, (axis, orbit) in enumerate(zip(axes[2:], orbits)):
        at_conj = orbit.get('t0') is not None
        ref = orbit['t0'] if at_conj else kepler.periastron_time(orbit)
        period = float(orbit['period'])
        phase = np.mod((time - ref) / period + 0.5, 1.0) - 0.5
        own = coef[2 + orbit_it] * fit['shapes'][orbit_it]
        folded = fit['residual'] + own
        axis.errorbar(phase, folded, yerr=total_err, fmt='o', ms=3, lw=0.7,
                      capsize=0, alpha=0.8, label='LBL velocities, the rest'
                      ' of the model taken out')
        pgrid = np.linspace(-0.5, 0.5, 600)
        unit = kepler.orbit_velocity(ref + pgrid * period, dict(orbit, k=1.0))
        axis.plot(pgrid, coef[2 + orbit_it] * unit, color='C3', lw=1.4,
                  label='fitted K = {:.2f} $\\pm$ {:.2f} m s$^{{-1}}$'
                        .format(coef[2 + orbit_it], err[2 + orbit_it]))
        axis.plot(pgrid, float(orbit['k']) * unit, color='0.4', lw=1.0,
                  ls='--', label='catalogue K = {:.2f} m s$^{{-1}}$'
                                 .format(float(orbit['k'])))
        axis.axhline(0.0, color='k', lw=0.6, ls=':')
        axis.set_xlim(-0.5, 0.5)
        axis.set_xlabel('Phase (0 = {})'.format(
            'inferior conjunction' if at_conj else 'periastron'))
        axis.set_ylabel('Radial velocity (m s$^{-1}$)')
        axis.set_title('{}: P = {:.6g} d, e = {:.3f} (held); K and the'
                       ' acceleration fitted together'.format(
                           orbit.get('name', '?'), period,
                           float(orbit.get('e') or 0.0)),
                       fontsize=9)
        axis.legend(fontsize=8, loc='best')
    for axis in axes:
        axis.grid(alpha=0.3)
    fig.suptitle('{}: the known orbits ({}) and an acceleration fitted'
                 ' together, with a free jitter'.format(
                     title, planets['catalog']),
                 fontsize=10)
    fig.tight_layout()
    return fig


#: the rdb column of the number of iterations compute took (KW_NITERATIONS)
ITERATIONS = 'ITE_RV'


def page_iterations(plt: Any, table: Dict[str, Any],
                    title: str) -> Optional[Any]:
    """How many iterations compute took to converge, epoch by epoch"""
    iterations = S.column(table, ITERATIONS)
    if iterations is None:
        return None
    time = np.asarray(table[S.TIME], dtype=float)
    good = np.isfinite(iterations) & np.isfinite(time)
    time, iterations = time[good], iterations[good].astype(int)
    if len(iterations) == 0:
        return None
    median = np.median(iterations)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7),
                             gridspec_kw=dict(height_ratios=[2, 1]))
    axes[0].plot(time, iterations, 'o', ms=3, alpha=0.8)
    axes[0].axhline(median, color='k', lw=0.8, ls='--',
                    label='median {:g}'.format(median))
    axes[0].set_xlabel('Reduced Julian date (RJD = BJD - 2400000, days)')
    axes[0].set_ylabel('Iterations to converge')
    axes[0].legend(fontsize=8, loc='best')
    axes[0].set_title(
        '{:d} epochs: {:d} to {:d} iterations, median {:g}, mean {:.2f}'
        .format(len(iterations), iterations.min(), iterations.max(),
                median, np.mean(iterations)), fontsize=10)
    from matplotlib.ticker import MaxNLocator
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    bins = np.arange(iterations.min() - 0.5, iterations.max() + 1.5)
    counts, _, _ = axes[1].hist(iterations, bins=bins, color='C0', alpha=0.75,
                                rwidth=0.85)
    # the count on each bar: a few epochs beside hundreds draw no bar at all
    for value, count in zip(bins[:-1] + 0.5, counts):
        if count > 0:
            axes[1].annotate('{:d}'.format(int(count)), xy=(value, count),
                             xytext=(0, 2), textcoords='offset points',
                             ha='center', va='bottom', fontsize=8)
    axes[1].set_ylim(0, 1.15 * max(counts))
    axes[1].set_xlabel('Iterations to converge')
    axes[1].set_ylabel('Number of epochs')
    axes[1].set_xticks(np.arange(iterations.min(), iterations.max() + 1))
    for axis in axes:
        axis.grid(alpha=0.3)
    fig.suptitle('How fast compute converged: iterations per epoch',
                fontsize=10)
    fig.tight_layout()
    return fig


def page_periodogram(plt: Any, table: Dict[str, Any], title: str,
                     known: Optional[List[float]] = None) -> Optional[Any]:
    """The periodogram of the series, the spectral window below it, and the
    false inclusion probability under both: outlier-aware and alias-aware
    (lbl.report.fip.alias_aware), the aliases of its deepest dip marked."""
    from lbl.report import fip as _fip
    from lbl.report.periodogram import frequency_grid, gls
    time = np.asarray(table[S.TIME], dtype=float)
    vrad = np.asarray(table[S.VELOCITY], dtype=float)
    svrad = np.asarray(table[S.ERROR], dtype=float)
    # the epochs with a velocity: the window below would be NaN for all
    good = (np.isfinite(time) & np.isfinite(vrad) & np.isfinite(svrad)
            & (svrad > 0))
    time, vrad, svrad = time[good], vrad[good], svrad[good]
    if len(time) < 10:
        return None
    freq = frequency_grid(time)
    power = gls(time, vrad - np.median(vrad), svrad, freq)
    # THE SPECTRAL WINDOW, and it is NOT computed with gls: gls has a
    # floating mean, so a constant series has no power to give (what it
    # returns is a ratio of rounding errors) and says nothing about the
    # sampling. The window is the transform of the sampling itself,
    #
    #     W(nu) = | sum_k w_k exp(-2i pi nu t_k) | / sum_k w_k,
    #
    # which is 1 at zero frequency and tells where the sampling, on its own,
    # makes up power. A peak of the series that falls on a peak of the
    # window is an alias, not a signal.
    weight = 1.0 / np.asarray(svrad, dtype=float) ** 2
    weight = weight / np.sum(weight)
    phase = np.exp(-2j * np.pi * np.outer(np.asarray(freq, dtype=float),
                                          time - np.mean(time)))
    window = np.abs(phase @ weight)
    # THE FIP ON THE SAME PERIODS, on a grid of its own: uniform in
    #   frequency, which its prior and its intervals need
    period = 1.0 / freq
    fip_freq = _fip.frequency_grid(time, pmin=float(np.min(period)),
                                   pmax=float(np.max(period)))
    robust = _fip.alias_aware(time, vrad, svrad, freq=fip_freq)
    gauss = _fip.alias_aware(time, vrad, svrad, freq=fip_freq,
                             outlier_aware=False)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[1, 0.8, 1.1]))
    axes[0].plot(period, power, lw=0.9)
    axes[0].set_ylabel('GLS power (normalised, 0 to 1)')
    axes[0].set_title('the series', fontsize=9)
    axes[1].plot(period, window, lw=0.9, color='0.4')
    axes[1].set_ylabel('Window power (1 at zero frequency)')
    axes[1].set_title('the window: a peak shared with the series above is an'
                      ' alias, not a signal', fontsize=9)
    curves = []
    if gauss['freq'].size:
        curves.append(_log_fip(gauss['fip']))
        axes[2].plot(1.0 / gauss['freq'], curves[-1], lw=0.8, color='C0',
                     alpha=0.55, label='gaussian')
    if robust['freq'].size:
        curves.append(_log_fip(robust['fip']))
        axes[2].plot(1.0 / robust['freq'], curves[-1], lw=1.2, color='C4',
                     label='outlier-aware ({:d} epochs above one half)'
                           .format(int(np.sum(robust['prob'] > 0.5))))
    _fip_axis(axes[2], curves=curves)
    axes[2].set_title('false inclusion probability over intervals 1/T wide,'
                      ' every period competing for one posterior (Hara et'
                      ' al. 2022): a peak and its alias share it', fontsize=9)
    axes[2].legend(fontsize=7, loc='lower right')
    for axis in axes:
        axis.set_xscale('log')
        axis.grid(alpha=0.3)
        _landmarks(axis, known=known)
    # THE DEEPEST DIP AND ITS ALIASES, with the day and the year, on every
    #   panel: where one of them is the stronger peak of the series, the
    #   period is in doubt, and the FIP says by how much
    low, high = float(np.min(period)), float(np.max(period))
    if robust['freq'].size and robust['best_fip'] < 0.5:
        best = robust['best_period']
        drawn, close = [], []
        for alias, name in _fip.alias_periods(best, low, high):
            index = int(np.argmin(np.abs(robust['freq'] - 1.0 / alias)))
            # an alias within 3% of the peak is the same peak on this axis:
            #   said in the peak's label rather than drawn on top of it
            if abs(np.log(alias / best)) < 0.03:
                close.append('{} alias {:.5g} d: FIP {:.2g}'.format(
                    name, alias, robust['fip'][index]))
            else:
                drawn.append((alias, name, index))
        axes[2].annotate('\n'.join(['{:.5g} d, FIP {:.2g}'.format(
                                        best, robust['best_fip'])] + close),
                         xy=(best, _log_fip(robust['best_fip'])),
                         xytext=(4, -10), textcoords='offset points',
                         fontsize=7, color='C4', va='top')
        for alias, name, index in drawn:
            for axis in axes:
                axis.axvline(alias, color='C1', lw=0.8, ls=':', zorder=0)
            axes[2].annotate('{} alias, FIP {:.2g}'.format(
                                 name, robust['fip'][index]),
                             xy=(alias, 0.0), xycoords=('data', 'data'),
                             xytext=(2, -2), textcoords='offset points',
                             rotation=90, va='top', ha='left', fontsize=6.5,
                             color='C1')
    axes[2].set_xlabel('Period (days)')
    fig.suptitle('Periodogram of the velocities, the spectral window of the'
                 ' sampling, and the false inclusion probability', fontsize=10)
    fig.tight_layout()
    return fig


#: the floor of the log scale. A FIP below this is "certain" as far as any
#: of this machinery can tell, and plotting it lower only stretches noise.
LOG_FIP_FLOOR = 1e-12
#: where the log axis stops when nothing goes lower, in log10 units
DEFAULT_FIP_BOTTOM = -2.0


def _log_fip(values: np.ndarray) -> np.ndarray:
    """log10 of a FIP, floored so that an exact zero still plots."""
    return np.log10(np.clip(np.asarray(values, dtype=float),
                            LOG_FIP_FLOOR, 1.0))


def _fip_axis(axis: Any,
              curves: Sequence[np.ndarray] = ()) -> None:
    """The shared axis of the two FIP pages.

    LOG10 RATHER THAN THE PROBABILITY ITSELF: a FIP of 0.5 and one of 1e-8
    are both "detected" on a linear axis, yet they differ by eight orders of
    magnitude of confidence, and that is the whole content of the number.

    THE AXIS STOPS AT -2 UNLESS SOMETHING GOES LOWER. A series with no
    detection sits between -0.3 and 0, and an axis running down to the
    floor of the scale would squash all of it into the top centimetre. Two
    decades is enough to see the shape; when a real dip goes deeper, the
    axis follows it and the dip is what the page is about.
    """
    bottom = DEFAULT_FIP_BOTTOM
    for values in curves:
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            bottom = min(bottom, float(np.min(values)))
    axis.set_xlabel('Period (days)')
    axis.set_ylabel(r'$\log_{10}$ (false inclusion probability)')
    axis.set_ylim(bottom - 0.1 * abs(bottom), 0.1)
    axis.axhline(np.log10(0.5), color='0.6', lw=0.8, ls='-.')
    axis.annotate('FIP = 0.5', xy=(0.004, np.log10(0.5)),
                  xycoords=('axes fraction', 'data'),
                  xytext=(0, 3), textcoords='offset points', fontsize=7,
                  color='0.4')


def page_fip(plt: Any, table: Dict[str, Any], title: str) -> Optional[Any]:
    """The gaussian FIP, every point taken at its error bar."""
    from lbl.report import fip as _fip
    time = np.asarray(table[S.TIME], dtype=float)
    vrad = np.asarray(table[S.VELOCITY], dtype=float)
    svrad = np.asarray(table[S.ERROR], dtype=float)
    if len(time) < 20:
        return None
    freq, values = _fip.fip(time, vrad, svrad)
    if freq.size == 0:
        return None

    fig, axis = plt.subplots(figsize=(10, 5))
    axis.plot(1.0 / freq, _log_fip(values), lw=1.0, color='C0',
              label='gaussian, one signal')
    axis.set_xscale('log')
    # ON A LOG SCALE (_fip_axis): a FIP near 1 means the signal is almost
    # surely absent and a FIP near 0 that it is almost surely there, and what
    # separates a weak detection from a strong one is the number of decades
    _fip_axis(axis, curves=[_log_fip(values)])
    _landmarks(axis)
    axis.legend(fontsize=8)
    axis.grid(alpha=0.3)
    fig.suptitle('False inclusion probability, every point taken at its error'
                 ' bar\nCompare with the outlier-aware page: where the two'
                 ' differ, the answer depends on how outliers are treated',
                 fontsize=10)
    fig.tight_layout()
    return fig


def strongest_line(spl: Any, wave_min: float, wave_max: float,
                   step: float = 0.002) -> Optional[float]:
    """Where the deepest line of this species sits, in nm.

    Found from TAPAS rather than written down, so that the figure centres
    itself on whatever the instrument actually covers. On the HARPS domain,
    water peaks at 647.76 nm (46% deep) and the dry absorbers at 687.41 nm,
    the saturated O2 B band: the values page_telluric falls back on without
    TAPAS.
    """
    grid = np.arange(wave_min, wave_max, step)
    depth = 1.0 - np.asarray(spl(grid), dtype=float)
    good = np.isfinite(depth)
    if not good.any():
        return None
    return float(grid[good][int(np.argmax(depth[good]))])


def _best_order(wave: np.ndarray, low: float,
                high: float) -> Optional[int]:
    """Which echelle order owns a window, or None if the grid is not 2D.

    The order kept is the one whose middle the window sits closest to,
    measured in units of that order's own half-width so that orders of
    different widths compare: 0 is dead centre, 1 is an edge.
    """
    wave = np.asarray(wave, dtype=float)
    if wave.ndim != 2:
        return None
    centre = 0.5 * (low + high)
    best, score = None, np.inf
    for index in range(wave.shape[0]):
        row = wave[index]
        if not np.isfinite(row).any():
            continue
        first, last = np.nanmin(row), np.nanmax(row)
        if first > high or last < low:
            continue
        half = 0.5 * (last - first)
        if half <= 0:
            continue
        offset = abs(centre - 0.5 * (first + last)) / half
        if offset < score:
            best, score = index, offset
    return best


def _telluric_pair(raw: str, clean: str, instrument: Optional[str] = None,
                   data_source: Optional[str] = None
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(flux before, wavelength in nm, flux after) of a spectrum and its
    telluric-cleaned copy, each (orders, pixels).

    Read by the instrument's LBL class when it is named (lbl.pca2d.readers,
    which reads every instrument PCA2D does); otherwise as an ESO S2D file
    (flux in extension 1, wavelength in Angstrom in extension 4), the one
    layout this page knew. Raises with the reason when neither fits.
    """
    from astropy.io import fits

    if instrument:
        from lbl.pca2d import readers
        before = readers.read(raw, instrument, data_source)
        after = readers.read(clean, instrument, data_source)
        return (np.atleast_2d(before['flux']), np.atleast_2d(before['wave']),
                np.atleast_2d(after['flux']))
    with fits.open(raw) as hdul:
        not_eso = len(hdul) < 5 or np.ndim(hdul[1].data) != 2
        if not_eso or np.shape(hdul[4].data) != np.shape(hdul[1].data):
            raise LblException('not an ESO S2D file (flux in extension 1,'
                               ' its wavelength in 4), and the report was'
                               ' not given the instrument to read it by')
        before = hdul[1].data.astype(float)
        wave = hdul[4].data.astype(float) / 10.0
    return before, wave, fits.getdata(clean, 1).astype(float)


def page_telluric(plt: Any, table: Dict[str, Any], title: str,
                  science_dir: str, tc_dir: str, which: str = 'water',
                  spl_water: Optional[Any] = None,
                  spl_dry: Optional[Any] = None,
                  half_width: float = 1.2,
                  instrument: Optional[str] = None,
                  data_source: Optional[str] = None) -> Optional[Any]:
    """The telluric correction on the best, median and worst epoch.

    `which` picks the column that ranks the epochs: water or dry. One epoch
    from each end and one from the middle, rather than one at random, which
    would not say whether the hard case comes out right. The spectra are
    read by the instrument's class when `instrument` (and `data_source`)
    name it, as ESO S2D files otherwise (_telluric_pair); a spectrum that
    cannot be read says why in its panel.
    """
    column = S.WATER if which == 'water' else S.DRY
    if column not in table:
        return None
    picks = S.extremes(np.asarray(table[column], dtype=float))
    if not picks:
        return None
    # CENTRE ON THE STRONGEST LINE OF THE SPECIES THIS PAGE IS ABOUT: showing
    # the water column on a window dominated by O2, or the other way round,
    # would show whether the wrong species was corrected.
    spl = spl_water if which == 'water' else spl_dry
    centre = None
    if spl is not None:
        centre = strongest_line(spl, 380.0, 692.0)
    if centre is None:
        centre = 647.76 if which == 'water' else 687.41
    low, high = centre - half_width, centre + half_width
    colour = 'C0' if which == 'water' else 'C1'

    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 2.6 * len(picks)),
                             squeeze=False)
    drawn = said = 0
    for row, (tag, index) in enumerate(picks.items()):
        axis = axes[row, 0]
        raw = S.spectrum_path(table, index, science_dir)
        clean = S.spectrum_path(table, index, tc_dir)
        value = float(np.asarray(table[column], dtype=float)[index])
        if raw is None or clean is None:
            axis.text(0.5, 0.5, 'spectrum not found', ha='center',
                      va='center', transform=axis.transAxes)
            continue
        try:
            before, wave, after = _telluric_pair(raw, clean, instrument,
                                                 data_source)
        except Exception as exc:                              # noqa: BLE001
            axis.text(0.5, 0.5, 'cannot read {}:\n{}'.format(
                          os.path.basename(raw), exc), ha='center',
                      va='center', fontsize=8, wrap=True,
                      transform=axis.transAxes)
            said += 1
            continue
        # THE SELECTION DOES NOT REQUIRE THE CORRECTED FLUX TO BE FINITE.
        # LBL sets to NaN every pixel whose modelled absorption is deeper
        # than exp(-1), about 63% absorbed, because nothing there can be
        # divided back out (tellu_clean, TELLUCLEAN_TRANSMISSION_THRESHOLD).
        # Dropping those pixels from the selection would join the points on
        # either side with a straight line, and the figure would show a
        # correction where in truth there is a hole. Keeping the NaNs makes
        # matplotlib break the curve, which is the honest picture.
        # ONE ORDER, THE ONE WHOSE CENTRE THE WINDOW SITS CLOSEST TO.
        # Consecutive echelle orders share their ends, so a window inside an
        # overlap is covered twice: once near the middle of an order, where
        # the blaze peaks and the extraction is at its best, and once at the
        # very edge of its neighbour, where the throughput has fallen off and
        # the same wavelengths are far noisier. Drawing both stacks a
        # measurement on a poor copy of itself. On HARPS, for example, the
        # water window at 647.76 nm falls in the overlap of orders 64 and 65.
        chosen = _best_order(wave, low, high)
        band = ((wave > low) & (wave < high) & np.isfinite(before)
                & (before > 0))
        if chosen is not None:
            keep_order = np.zeros(wave.shape, dtype=bool)
            keep_order[chosen] = True
            band &= keep_order
        if band.sum() < 30:
            continue
        order = np.argsort(wave[band])
        wavelength = wave[band][order]
        flux_before = before[band][order]
        flux_after = after[band][order]
        scale = np.nanpercentile(flux_before, 95)
        dead = int(np.sum(~np.isfinite(flux_after)))
        # HALF OPACITY ON THE THREE CURVES: they lie on top of one another
        # almost everywhere, and at full opacity the last one drawn simply
        # hides the others. At one half the eye sees where they agree (the
        # colours blend) and where they part (one colour shows through).
        axis.plot(wavelength, flux_before / scale, 'k-', lw=0.9, alpha=0.5,
                  label='uncorrected')
        axis.plot(wavelength, flux_after / scale, '-', lw=0.9,
                  color='tab:green', alpha=0.5,
                  label='corrected (gaps: absorption too deep)'
                        if dead else 'corrected')
        # THE CORRECTION ITSELF, which is what the two curves differ by: blue
        # for water, orange for the dry absorbers, so that the species the
        # page is about is the one the eye follows.
        # THE TRANSMISSION ITSELF, which is before/after: 1 where nothing was
        # removed and dipping to the depth of each line. Plotting its inverse
        # would put the dips above the continuum and read as emission.
        with np.errstate(invalid='ignore', divide='ignore'):
            removed = np.where(np.isfinite(flux_after) & (flux_after != 0)
                               & (flux_before > 0),
                               flux_before / flux_after, np.nan)
        axis.plot(wavelength, removed, '-', lw=1.1, color=colour, alpha=0.5,
                  label='transmission divided out ({})'.format(
                      'water' if which == 'water' else 'dry'))
        # and shade where the gaps are, so that a reader sees them as a
        # choice rather than as a plotting accident
        # A THIN BAND ALONG THE BOTTOM, not a full-height wash: around a
        # strong line the gaps are many and scattered, and shading the whole
        # panel would turn the figure into a solid block that hides the curves
        # it is meant to annotate.
        if dead:
            axis.fill_between(wavelength, 0.0, 0.035,
                              where=~np.isfinite(flux_after), color='0.45',
                              transform=axis.get_xaxis_transform(),
                              step='mid', zorder=4)
        axis.axhline(1.0, color='0.6', lw=0.8, ls=':')
        # BOUND THE AXIS ON THE UNCORRECTED SPECTRUM. Dividing by a very low
        # transmission multiplies the noise, so just outside the pixels LBL
        # blanks the corrected flux swings over several units and, left to
        # itself, the axis squashes everything else into a line. The spikes
        # are real and worth seeing, but the scale belongs to the data.
        # THE FLOOR FOLLOWS THE DATA. A window whose deepest line only
        # reaches 0.8 of the continuum wastes four fifths of the panel on
        # empty space if the axis always starts at zero, and the lines one
        # came to look at are squashed into the top. The floor is therefore
        # set a little below the deepest point actually drawn, and only
        # pinned to zero when the spectrum really does go there.
        shown = np.concatenate([
            (flux_before / scale)[np.isfinite(flux_before)],
            (flux_after / scale)[np.isfinite(flux_after)],
            removed[np.isfinite(removed)]])
        bottom = float(np.nanpercentile(shown, 0.5)) if shown.size else 0.0
        top = float(np.nanpercentile(shown, 99.5)) if shown.size else 1.2
        pad = 0.08 * max(top - bottom, 0.05)
        axis.set_ylim(max(-0.05, bottom - pad) if bottom > 0.1 else -0.05,
                      max(1.1, top + pad))
        axis.set_title('{} epoch: {} = {:.4f}{}'.format(
            tag, column, value,
            ', {:d} pixels left uncorrected'.format(dead) if dead else ''),
            fontsize=9)
        axis.set_ylabel('Flux / continuum')
        axis.legend(fontsize=7)
        axis.grid(alpha=0.3)
        drawn += 1
    if not drawn and not said:
        plt.close(fig)
        return None
    axes[-1, 0].set_xlabel('Wavelength in the observatory rest frame (nm)')
    fig.suptitle('Telluric correction around the strongest {} line'
                 ' ({:.2f} nm), epochs ranked by {} column\n'
                 'The best, the median and the worst epoch of the'
                 ' campaign'.format(
                     'water' if which == 'water' else 'dry', centre,
                     'water' if which == 'water' else 'dry'), fontsize=10)
    fig.tight_layout()
    return fig


#: the zero point measured on the tellurics, for instruments without a
#:    simultaneous reference (lbl.instruments.espadons): the RV correction
#:    they gave and its error [m/s]
TELLDV, TELLDVE = 'TELLDV', 'TELLDVE'


#: the water exponent of a spectrum whose derivative cost had nothing to go
#:    on: 0.35 marked by 1e-7 (lbl.science.tellu_derivative.FALLBACK_MARK)
WATER_FALLBACK = 0.35 + 1e-7


def page_telluric_airmass(plt: Any, table: Dict[str, Any],
                          title: str) -> Optional[Any]:
    """The telluric exponents of every epoch against its airmass: the dry
    one (O2, CO2, CH4 together) on the left, the water on the right.

    WHAT THE LEFT PANEL CHECKS. The dry species are well mixed, so their
    column follows the airmass and the points fall on a line; not
    necessarily the line of slope 1 through zero, TAPAS being computed for a
    reference column that an observatory at altitude does not have (its
    slope is then a little below 1). The line drawn is fitted,
    slope and offset free, with the scatter about it; slope 1 through zero
    is drawn beside it for the eye. A cloud off any line says the dry fit
    failed.

    THE RIGHT PANEL. The water column follows the airmass too, but also the
    weather, which changes from night to night: the line is the median
    column (water over airmass) times the airmass, and the spread about it
    is the weather. An exponent at the derivative's fallback (0.35, its
    cost had nothing to go on) is drawn apart and left out of both lines.
    """
    water = S.column(table, S.WATER)
    dry = S.column(table, S.DRY)
    airmass = S.column(table, S.AIRMASS)
    if water is None or dry is None or airmass is None:
        return None
    fallback = np.isclose(water, WATER_FALLBACK, rtol=0, atol=1e-9)
    good = np.isfinite(airmass) & np.isfinite(water) & np.isfinite(dry)
    if good.sum() < 3:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    span = np.linspace(np.nanmin(airmass[good]), np.nanmax(airmass[good]), 20)

    # the dry column
    axis = axes[0]
    fit = good & ~fallback
    if fit.any():
        axis.plot(airmass[fit], dry[fit], 'o', color='C1', ms=4, alpha=0.8,
                  label='epochs ({:d})'.format(fit.sum()))
    if np.any(good & fallback):
        axis.plot(airmass[good & fallback], dry[good & fallback], 'o',
                  mfc='none', mec='0.5', ms=5,
                  label='water at its fallback ({:d})'.format(
                      np.sum(good & fallback)))
    axis.plot(span, span, ':', color='0.4', lw=1,
              label='slope 1 through zero')
    note = ''
    if fit.sum() >= 3 and np.ptp(airmass[fit]) > 0:
        slope, offset = np.polyfit(airmass[fit], dry[fit], 1)
        resid = dry[fit] - (slope * airmass[fit] + offset)
        axis.plot(span, slope * span + offset, '-', color='k', lw=1,
                  label='fitted: {:.3f} x airmass {:+.3f}'.format(
                      slope, offset))
        note = 'scatter about the fit (MAD) {:.3f}'.format(_mad(resid))
        ratio = np.median(dry[fit] / airmass[fit])
        note += '\nmedian dry / airmass {:.3f}'.format(ratio)
    axis.set_xlabel('Airmass')
    axis.set_ylabel('Dry exponent (TLPEOTR)')
    axis.set_title('Dry absorbers (O$_2$, CO$_2$, CH$_4$)', fontsize=10)
    if note:
        axis.text(0.03, 0.97, note, transform=axis.transAxes, va='top',
                  ha='left', fontsize=8)
    axis.legend(fontsize=7, loc='lower right')

    # the water column
    axis = axes[1]
    if fit.any():
        axis.plot(airmass[fit], water[fit], 'o', color='C0', ms=4, alpha=0.8,
                  label='epochs ({:d})'.format(fit.sum()))
    if np.any(good & fallback):
        axis.plot(airmass[good & fallback], water[good & fallback], 'o',
                  mfc='none', mec='0.5', ms=5,
                  label='fallback 0.35 ({:d})'.format(
                      np.sum(good & fallback)))
    if fit.sum() >= 3:
        column = np.median(water[fit] / airmass[fit])
        axis.plot(span, column * span, '-', color='k', lw=1,
                  label='median column: {:.3f} x airmass'.format(column))
        spread = water[fit] / airmass[fit] / column
        axis.text(0.03, 0.97, 'column (water / airmass), relative to its'
                  ' median:\n16th to 84th percentile {:.2f} to {:.2f}'
                  .format(*np.percentile(spread, [16, 84])),
                  transform=axis.transAxes, va='top', ha='left', fontsize=8)
    axis.set_xlabel('Airmass')
    axis.set_ylabel('Water exponent (TLPEH2O)')
    axis.set_title('Water', fontsize=10)
    axis.legend(fontsize=7, loc='lower right')
    for axis in axes:
        axis.grid(alpha=0.3)
    fig.suptitle('{}: the telluric exponents against the airmass'.format(
                     title), fontsize=10)
    fig.tight_layout()
    return fig


def page_telluric_zero_point(plt: Any, table: Dict[str, Any],
                             title: str) -> Optional[Any]:
    """The zero point each exposure got from its tellurics (TELLDV), against
    time and against the BERV, and the velocities against it.

    WHY THIS PAGE. Without a simultaneous reference the wavelengths of an
    exposure are put where its telluric lines sit at rest, and that velocity
    is applied to the whole spectrum. Its scatter is how far the instrument
    drifts; what it follows (the BERV, the season) is what the measurement
    of the tellurics may have picked up from the star; and the velocities
    must not follow it once it is applied: a slope of -1 there means it was
    not applied, a slope of +1 that it was applied twice.
    """
    zero = S.column(table, TELLDV)
    if zero is None or not np.isfinite(zero).any() or not np.any(zero != 0):
        return None
    error = S.column(table, TELLDVE, np.zeros_like(zero))
    time = np.asarray(table[S.TIME], dtype=float)
    berv = S.column(table, S.BERV, np.full_like(zero, np.nan))
    vrad = np.asarray(table[S.VELOCITY], dtype=float)
    svrad = np.asarray(table[S.ERROR], dtype=float)
    centred = vrad - np.median(vrad)
    fig, axes = plt.subplots(3, 1, figsize=(10, 9.5))
    axes[0].errorbar(time, zero, yerr=error, fmt='o', ms=3, lw=0.7,
                     capsize=0)
    axes[0].set_xlabel('Reduced Julian date (RJD = BJD - 2400000, days)')
    axes[0].set_ylabel('TELLDV (m s$^{-1}$)')
    axes[0].set_title('The RV correction each exposure got from its'
                      ' tellurics: rms {:.1f} m s$^{{-1}}$, median error'
                      ' {:.1f} m s$^{{-1}}$'.format(
                          np.nanstd(zero), np.nanmedian(error)),
                      fontsize=9)
    good = np.isfinite(berv) & np.isfinite(zero)
    axes[1].errorbar(berv[good], zero[good], yerr=error[good], fmt='o',
                     ms=3, lw=0.7, capsize=0)
    note = 'Too few epochs to fit a line'
    if good.sum() > 5:
        slope, _ = np.polyfit(berv[good], zero[good], 1)
        note = ('TELLDV against the BERV: {:.2f} m s$^{{-1}}$ per km'
                ' s$^{{-1}}$, r = {:.2f} (the star seen through the'
                ' tellurics would follow it)'.format(
                    slope, np.corrcoef(berv[good], zero[good])[0, 1]))
    axes[1].set_xlabel('Barycentric Earth radial velocity (km s$^{-1}$)')
    axes[1].set_ylabel('TELLDV (m s$^{-1}$)')
    axes[1].set_title(note, fontsize=9)
    good = np.isfinite(zero) & np.isfinite(centred)
    axes[2].errorbar(zero[good], centred[good], yerr=svrad[good], fmt='o',
                     ms=3, lw=0.7, capsize=0)
    axes[2].axhline(0.0, color='k', lw=0.8, ls=':')
    note = 'Too few epochs to fit a line'
    if good.sum() > 5:
        slope, _ = np.polyfit(zero[good], centred[good], 1)
        note = ('The velocities against it: slope {:.3f}, r = {:.2f} (0'
                ' once applied; -1 had it not been)'.format(
                    slope, np.corrcoef(zero[good], centred[good])[0, 1]))
    axes[2].set_xlabel('TELLDV (m s$^{-1}$)')
    axes[2].set_ylabel('Radial velocity, median removed (m s$^{-1}$)')
    axes[2].set_title(note, fontsize=9)
    for axis in axes:
        axis.grid(alpha=0.3)
    fig.suptitle('{}: the zero point from the tellurics\n'
                 'no simultaneous reference: each exposure is moved so that'
                 ' its telluric lines sit at rest'.format(title),
                 fontsize=10)
    fig.tight_layout()
    return fig


def page_berv(plt: Any, table: Dict[str, Any],
              title: str) -> Optional[Any]:
    """Velocity against BERV, and the slope of a line through it.

    WHY THIS PAGE. A residual that follows the BERV is not stellar: the BERV
    is the Earth's own motion, so anything correlated with it comes from the
    atmosphere, from the wavelength solution, or from a frame that was not
    undone properly. The series coloured by BERV (page_sequence, the
    report's first figure, when the star's systemic velocity is not known)
    shows it at a glance; this page measures it.
    """
    berv = S.column(table, S.BERV)
    if berv is None or not np.isfinite(berv).any():
        return None
    vrad = np.asarray(table[S.VELOCITY], dtype=float)
    svrad = np.asarray(table[S.ERROR], dtype=float)
    centred = vrad - np.median(vrad)

    # one panel: the series coloured by BERV is the report's first figure
    fig, axes = plt.subplots(1, 1, figsize=(10, 4.6))
    axes = [None, axes]

    good = np.isfinite(berv) & np.isfinite(centred)
    axes[1].errorbar(berv[good], centred[good], yerr=svrad[good], fmt='o',
                     ms=3, lw=0.7, capsize=0, alpha=0.8)
    axes[1].axhline(0.0, color='k', lw=0.8, ls=':')
    note = 'Too few epochs to fit a line'
    if good.sum() > 5:
        slope, offset = np.polyfit(berv[good], centred[good], 1)
        span = np.linspace(np.min(berv[good]), np.max(berv[good]), 10)
        axes[1].plot(span, slope * span + offset, '-', color='C3', lw=1.2)
        resid = centred[good] - (slope * berv[good] + offset)
        # THE SLOPE IS THE NUMBER TO READ: in m/s per km/s it says how much
        # of the Earth's own motion leaked into the measured velocity, and
        # the product with the BERV span says how many m/s that is in total.
        note = ('Linear fit: {:.3f} m s$^{{-1}}$ per km s$^{{-1}}$, i.e.'
                ' {:.2f} m s$^{{-1}}$ over the {:.1f} km s$^{{-1}}$ span.'
                ' Residual scatter about the line: {:.2f} m s$^{{-1}}$'
                ' (MAD)'.format(slope, abs(slope) * np.ptp(berv[good]),
                                np.ptp(berv[good]), _mad(resid)))
    axes[1].set_xlabel('Barycentric Earth radial velocity (km s$^{-1}$)')
    axes[1].set_ylabel('Radial velocity, median removed (m s$^{-1}$)')
    axes[1].set_title(note, fontsize=9)
    axes[1].grid(alpha=0.3)
    fig.suptitle('Does anything follow the BERV?\n'
                 'A residual that tracks the barycentric velocity is not'
                 ' stellar: it comes from the atmosphere, the wavelength'
                 ' solution, or a frame left undone', fontsize=10)
    fig.tight_layout()
    return fig


def page_oafip(plt: Any, table: Dict[str, Any], title: str,
               known: Optional[List[float]] = None) -> Optional[Any]:
    """The outlier-aware FIP, beside the gaussian one.

    WHY A SECOND FIP. The gaussian FIP of the page before assumes every point
    is drawn from its error bar, so one bad night can either invent a signal
    or bury one, and the only defence is to clip, which is a decision made
    before the question is asked. The outlier-aware FIP instead MODELS the
    outliers: each point is weighted by its probability of belonging to the
    normal population rather than to a wider one, read off its residual to
    the best fit at each frequency against its error bar and that fit's
    jitter (lbl.report.fip.oafip); the bottom panel shows them at the
    frequency of the lowest FIP.

    Reading the two together is the point. Where they agree, the answer does
    not depend on how the outliers were handled. Where they differ, it does,
    and the outlier-aware one is the one to believe.
    """
    from lbl.report import fip as _fip
    time = np.asarray(table[S.TIME], dtype=float)
    vrad = np.asarray(table[S.VELOCITY], dtype=float)
    svrad = np.asarray(table[S.ERROR], dtype=float)
    if len(time) < 20:
        return None
    freq, values, prob = _fip.oafip(time, vrad, svrad)
    if freq.size == 0:
        return None

    fig, axes = plt.subplots(2, 1, figsize=(10, 7),
                             gridspec_kw=dict(height_ratios=[2, 1]))
    # the gaussian curve under it, so the two are read on one axis rather
    # than by flipping pages: where they part, the answer is the outliers'
    plain_freq, plain = _fip.fip(time, vrad, svrad, freq=freq)
    if plain.size:
        axes[0].plot(1.0 / plain_freq, _log_fip(plain), lw=0.9, color='C0',
                     alpha=0.6, label='gaussian')
    axes[0].plot(1.0 / freq, _log_fip(values), lw=1.2, color='C4',
                 label='outlier-aware')
    axes[0].set_xscale('log')
    _fip_axis(axes[0], curves=[_log_fip(values)]
              + ([_log_fip(plain)] if plain.size else []))
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    _landmarks(axes[0], known=known)

    # WHICH EPOCHS THE MODEL CALLS OUTLIERS, which is the other half of the
    # answer: a FIP that moved because three nights were down-weighted is a
    # different statement from one that moved because half the series was
    prob = np.asarray(prob, dtype=float)
    axes[1].plot(time, prob, 'o', ms=4, color='C4')
    axes[1].axhline(0.5, color='0.5', lw=0.9, ls='--')
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].set_ylabel('P(outlier)')
    axes[1].set_xlabel('Reduced Julian date (RJD = BJD - 2400000, days)')
    axes[1].set_title('{:d} epochs above one half, out of {:d}'.format(
                          int(np.sum(prob > 0.5)), prob.size), fontsize=9)
    axes[1].grid(alpha=0.3)
    fig.suptitle('Outlier-aware false inclusion probability\n'
                 'The outliers are modelled rather than clipped: where the'
                 ' two curves part, the answer depends on them',
                 fontsize=10)
    fig.tight_layout()
    return fig


#: THE INDICATORS LBL MEASURES BESIDE THE VELOCITY, with the error column
#: that goes with each. DTEMP* is not listed here: there can be several of
#: them, one per temperature table, and they are found by their name.
INDICATORS = (('d2v', 'sd2v', 'Second derivative projection, d2v'),
              ('d3v', 'sd3v', 'Third derivative projection, d3v'),
              ('dW', 'sdW', 'Line width projection, dW'),
              ('CRX', 'sCRX', 'Chromatic index, CRX'),
              ('fwhm', 'sig_fwhm', 'FWHM'),
              ('contrast', 'sig_contrast', 'Contrast'))


def dtemp_columns(
        table: Dict[str, Any]) -> List[Tuple[str, Optional[str], str]]:
    """Every DTEMP table in this .rdb, as (value, error, label).

    Found by name rather than written down: a run can project onto several
    temperature gradients at once (RESPROJ_TABLES), and each becomes its own
    DTEMP<T> column.
    """
    out = []
    for name in sorted(table):
        if not name.startswith('DTEMP'):
            continue
        error = 's{}'.format(name)
        out.append((name, error if error in table else None,
                    'Temperature projection, {}'.format(name)))
    return out


def page_indicators(plt: Any, table: Dict[str, Any],
                    title: str) -> Optional[Any]:
    """Every indicator LBL measured, as a time series, one panel each.

    WHY ALL OF THEM ON ONE PAGE. A velocity that moves with d2v is a line
    shape changing, not a Doppler shift; one that moves with DTEMP is the
    star's effective temperature; one that moves with dW is the width alone.
    Seeing them under the same time axis is what tells a signal from an
    artefact, and that only works if none is left out.
    """
    time = np.asarray(table[S.TIME], dtype=float)
    wanted = []
    for name, error, label in list(dtemp_columns(table)) + list(INDICATORS):
        values = S.column(table, name)
        if values is None or not np.isfinite(values).any():
            continue
        wanted.append((values, S.column(table, error) if error else None,
                       label))
    if not wanted:
        return None

    height = max(6.0, 1.9 * len(wanted))
    fig, axes = plt.subplots(len(wanted), 1, figsize=(10, height),
                             sharex=True, squeeze=False)
    for row, (values, errors, label) in enumerate(wanted):
        axis = axes[row, 0]
        centred = values - np.nanmedian(values)
        if errors is not None and np.isfinite(errors).any():
            axis.errorbar(time, centred, yerr=errors, fmt='o', ms=3, lw=0.7,
                          capsize=0, alpha=0.85)
        else:
            axis.plot(time, centred, 'o', ms=3, alpha=0.85)
        axis.axhline(0.0, color='k', lw=0.8, ls=':')
        axis.set_ylabel(label, fontsize=8)
        axis.grid(alpha=0.3)
        # the scatter of each indicator, so the page is read and not only
        # looked at: an indicator flat at the level of its error bars says
        # something different from one that moves ten times as much
        scatter = _mad(centred)
        median_err = (float(np.nanmedian(errors))
                      if errors is not None and np.isfinite(errors).any()
                      else float('nan'))
        if np.isfinite(median_err) and median_err > 0:
            axis.set_title('MAD {:.3g}, median error {:.3g}, ratio {:.1f}'
                           .format(scatter, median_err,
                                   scatter / median_err),
                           fontsize=8)
        else:
            axis.set_title('MAD {:.3g}'.format(scatter), fontsize=8)
    axes[-1, 0].set_xlabel('Reduced Julian date (RJD = BJD - 2400000, days)')
    fig.suptitle('Every indicator measured beside the velocity, median'
                 ' removed\nA velocity that follows one of these is a line'
                 ' shape changing, not a Doppler shift', fontsize=10)
    fig.tight_layout()
    return fig


#: activity lines drawn on one page, in two columns
ACTIVITY_PER_PAGE = 8
#: a spectrum this many sigmas from the median of a line is red, a sigma
#:    being its error bar and the line's own variability together
#:    (activity_spread)
ACTIVITY_NSIG = 4.0


def _ew_kind(table: Dict[str, Any]) -> str:
    """'EW' when the rdb has the activity lines' equivalent widths (since
    2026-11-27), 'dEW' for an older one (their change against the template
    only)"""
    return ('EW' if any(str(column).startswith('EW_') for column in table)
            else 'dEW')


def activity_lines(table: Dict[str, Any],
                   labels: Optional[Dict[str, str]] = None
                   ) -> List[Tuple[str, str, str]]:
    """The activity lines of the rdb measured in at least one spectrum
    (lbl_compile, lbl.science.activity_lines), in the rdb's order, as (key,
    name, label).

    The columns of a line are <column>_<key>, the key being its name with
    the space as an underscore: EW_He_1.08333 and sEW_He_1.08333 for
    He 1.08333 (dEW_ and sdEW_ in an rdb of before 2026-11-27).
    """
    labels = labels or dict()
    kind = _ew_kind(table)
    out = []
    for column in table:
        if not str(column).startswith(kind + '_'):
            continue
        key = column[len(kind) + 1:]
        if 's' + column not in table:
            continue
        if not np.isfinite(np.asarray(table[column], dtype=float)).any():
            continue
        name = key.replace('_', ' ', 1)
        out.append((key, name, labels.get(name, name)))
    return out


def activity_stats(table: Dict[str, Any],
                   key: str) -> Tuple[np.ndarray, float, float]:
    """The measures of one activity line: (good, weighted mean, reduced
    chi2 about it), the last two NaN with fewer than two measures."""
    kind = _ew_kind(table)
    width = np.asarray(table[kind + '_' + key], dtype=float)
    sig = np.asarray(table['s' + kind + '_' + key], dtype=float)
    good = np.isfinite(width) & np.isfinite(sig) & (sig > 0)
    if np.sum(good) < 2:
        return good, float('nan'), float('nan')
    weights = 1 / sig[good] ** 2
    mean = float(np.sum(weights * width[good]) / np.sum(weights))
    chi2 = float(np.sum(((width[good] - mean) / sig[good]) ** 2)
                 / (np.sum(good) - 1))
    return good, mean, chi2


def activity_spread(width: np.ndarray, sig: np.ndarray) -> float:
    """The variability of a line beyond its error bars: the robust scatter
    of its measures (the MAD about their median, scaled to a standard
    deviation, stats.robust_sigma) less their median error bar in
    quadrature, 0 when the error bars explain it. A star whose H alpha
    follows its rotation, with a scatter many times its error bars, is then
    not red at every epoch: what stands out is what stands out from that."""
    width = np.asarray(width, dtype=float)
    sig = np.asarray(sig, dtype=float)
    if width.size < 3:
        return 0.0
    scatter = _mad(width)
    return float(np.sqrt(max(scatter ** 2 - np.median(sig) ** 2, 0.0)))


def page_activity(plt: Any, table: Dict[str, Any],
                  lines: List[Tuple[str, str, str]],
                  title: str) -> Optional[Any]:
    """The equivalent width of each activity line, in time.

    WHAT IS PLOTTED. For each line of lbl/resources/activity_lines.yaml that
    the spectra cover, its pseudo-equivalent width in the window and against
    the pseudo-continuum of the catalog (in mA, lbl.science.activity_lines,
    Schofer et al. 2019): the template's is the dotted line, with its
    systematic error from the continuum in the title; a line filling in
    with chromospheric emission goes down, emission is negative. In an rdb
    of before 2026-11-27, its change against the template (dEW, 0 the
    template). The spectra further than
    ACTIVITY_NSIG sigmas from the median are red, a sigma being the error
    bar and the line's own variability together (activity_spread): a flare
    lights He I and the Paschen lines together, an artefact usually one line
    only. Against the error bars alone, a line that varies with the star's
    rotation would be red at every epoch.

    :param table: dict of columns, the rdb
    :param lines: (key, name, label) of the lines on this page
    :param title: str, the name of the run
    """
    if not lines:
        return None
    time = np.asarray(table[S.TIME], dtype=float)
    kind = _ew_kind(table)
    ncol = 2 if len(lines) > 1 else 1
    nrow = int(np.ceil(len(lines) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 1.2 + 2.4 * nrow),
                             sharex=True, squeeze=False)
    for index, (key, name, label) in enumerate(lines):
        axis = axes[index // ncol, index % ncol]
        width = np.asarray(table[kind + '_' + key], dtype=float)
        sig = np.asarray(table['s' + kind + '_' + key], dtype=float)
        good, mean, chi2 = activity_stats(table, key)
        # the template's equivalent width and its systematic error
        level, level_sys = 0.0, None
        if kind == 'EW' and 'EWT_' + key in table:
            ewt = np.asarray(table['EWT_' + key], dtype=float)
            if np.isfinite(ewt).any():
                level = float(np.nanmedian(ewt))
                if 'EWTSYS_' + key in table:
                    level_sys = float(np.nanmedian(np.asarray(
                        table['EWTSYS_' + key], dtype=float)))
        spread = (activity_spread(width[good], sig[good])
                  if good.any() else 0.0)
        centre = np.median(width[good]) if good.any() else mean
        with np.errstate(invalid='ignore', divide='ignore'):
            far = good & (np.abs(width - centre)
                          / np.sqrt(sig ** 2 + spread ** 2) > ACTIVITY_NSIG)
        near = good & ~far
        axis.errorbar(time[near], width[near], yerr=sig[near], fmt='o',
                      ms=3, lw=0.7, capsize=0, alpha=0.85, color='C0')
        if far.any():
            axis.errorbar(time[far], width[far], yerr=sig[far], fmt='o',
                          ms=3.5, lw=0.7, capsize=0, color='C3')
        axis.axhline(level, color='k', lw=0.8, ls=':')
        template = ('\n' if kind != 'EW' else
                    '\ntemplate {:.3g}{} m$\\AA$\n'.format(
                        level, '' if level_sys is None
                        else ' $\\pm$ {:.2g} (continuum)'.format(level_sys)))
        axis.set_title(
            '{} ({}): {:d} spectra{}rms {:.2g}, median error {:.2g},'
            ' variability {:.2g} m$\\AA$, $\\chi^2_r$ {:.2g}, {:d} beyond'
            ' {:g}$\\sigma$'.format(
                label, name, np.sum(good), template,
                np.std(width[good]) if good.any() else np.nan,
                np.median(sig[good]) if good.any() else np.nan,
                spread, chi2, np.sum(far), ACTIVITY_NSIG),
            fontsize=8)
        axis.set_ylabel('EW (m$\\AA$)' if kind == 'EW'
                        else '$\\Delta$EW (m$\\AA$)', fontsize=8)
        axis.tick_params(labelsize=8)
        axis.grid(alpha=0.3)
    for index in range(len(lines), nrow * ncol):
        axes[index // ncol, index % ncol].set_visible(False)
    for col in range(ncol):
        # the lowest panel drawn in each column carries the time axis
        last = (max(line_it for line_it in range(len(lines))
                    if line_it % ncol == col)
                if any(line_it % ncol == col
                       for line_it in range(len(lines))) else None)
        if last is not None:
            axes[last // ncol, col].set_xlabel(
                'Reduced Julian date (RJD = BJD - 2400000, days)', fontsize=8)
            axes[last // ncol, col].xaxis.set_tick_params(labelbottom=True)
    if kind == 'EW':
        head = ('Activity lines: pseudo-equivalent width (Schofer et al.'
                ' 2019 windows and pseudo-continuum), {}\ndotted: the'
                ' template; lower is a line filling in, negative is'
                ' emission'.format(title))
    else:
        head = ('Activity lines: differential equivalent width against the'
                ' template, {}\n0 is the template, negative is a line'
                ' filling in (emission)'.format(title))
    fig.suptitle(head + '; red: beyond {:g} sigmas of the median, error bar'
                 ' and the line\'s own variability together'.format(
                     ACTIVITY_NSIG), fontsize=10)
    fig.tight_layout()
    return fig


def subtract_fit(table: Dict[str, Any],
                 result: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of the table whose velocities have the planets fitted at their
    ephemerides and the known orbits taken out (lbl.report.kepfit), for the
    periodogram and the FIP after them"""
    from lbl.report import kepfit

    out = dict(table)
    time = np.asarray(table[S.TIME], dtype=float) + 2400000.0
    out[S.VELOCITY] = (np.asarray(table[S.VELOCITY], dtype=float)
                       - kepfit.model(result, time, offset=False))
    return out


def _ephemeris_label(planet: Dict[str, Any], amp: float,
                     amp_err: float) -> str:
    """'<name>: P = 10.877 d, K = 1.2 +- 0.4 m/s (3.0 sigma)'"""
    return ('{}: P = {:.6g} d, K = {:.2f} $\\pm$ {:.2f} m s$^{{-1}}$'
            ' ({:.1f}$\\sigma$)'.format(
                planet.get('name', '?'), float(planet['period']), amp,
                amp_err, abs(amp) / amp_err if amp_err > 0 else 0))


def page_ephemeris_fit(plt: Any, table: Dict[str, Any], title: str,
                       result: Dict[str, Any]) -> Any:
    """The velocities in time with the joint fit of the K of the planets at
    their published ephemerides (lbl.report.kepfit), and the residuals
    below."""
    from lbl.report import kepfit

    rjd = np.asarray(table[S.TIME], dtype=float)
    vrad = np.asarray(table[S.VELOCITY], dtype=float)
    svrad = np.asarray(table[S.ERROR], dtype=float)
    good = np.isfinite(rjd) & np.isfinite(vrad) & np.isfinite(svrad)
    rjd, vrad, svrad = rjd[good], vrad[good], svrad[good]
    offset = result['offset']
    resid = vrad - kepfit.model(result, rjd + 2400000.0)
    # the model finely enough for the shortest period, across the span
    step = min(float(planet['period'])
               for planet in result['planets']) / 40.0
    npoint = int(min(200000, (rjd.max() - rjd.min()) / step + 2))
    grid = np.linspace(rjd.min(), rjd.max(), max(npoint, 2))
    curve = kepfit.model(result, grid + 2400000.0) - offset

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 1]))
    axes[0].plot(grid, curve, color='C3', lw=0.6, alpha=0.8,
                 label='joint Keplerian fit', zorder=3)
    axes[0].errorbar(rjd, vrad - offset, yerr=svrad, fmt='o', ms=3, lw=0.7,
                     capsize=0, alpha=0.75, label='LBL velocities', zorder=2)
    axes[0].axhline(0.0, color='k', lw=0.6, ls=':')
    axes[0].set_ylabel('Radial velocity, offset removed (m s$^{-1}$)')
    axes[0].legend(fontsize=8, loc='best')
    axes[0].set_title(
        '\n'.join(_ephemeris_label(planet, amp, amp_err)
                  for planet, amp, amp_err in zip(
                      result['planets'], result['k'], result['sk'])),
        fontsize=9)
    axes[1].errorbar(rjd, resid, yerr=np.sqrt(svrad ** 2 +
                                              result['jitter'] ** 2),
                     fmt='o', ms=3, lw=0.7, capsize=0, alpha=0.75)
    axes[1].axhline(0.0, color='k', lw=0.6, ls=':')
    axes[1].set_ylabel('Residual (m s$^{-1}$)')
    axes[1].set_xlabel('Reduced Julian date (RJD = BJD - 2400000, days)')
    axes[1].set_title('rms {:.2f} m s$^{{-1}}$ before the planets, {:.2f}'
                      ' after; jitter {:.2f} m s$^{{-1}}$ (added to the'
                      ' error bars)'.format(
                          result['rms_before'], result['rms_after'],
                          result['jitter']), fontsize=9)
    for axis in axes:
        axis.grid(alpha=0.3)
    known = (', {:d} known orbit(s) held fixed'.format(len(result['known']))
             if result['known'] else '')
    # the reduced chi2, when the fit gives it (lbl.report.kepfit)
    chi2 = ''
    if result.get('chi2_after') is not None:
        chi2 = ('\nreduced $\\chi^2$ on the error bars alone: {:.2f} before'
                ' the planets, {:.2f} after ({:d} velocities, {:d} degrees'
                ' of freedom); {:.2f} with the jitter'.format(
                    result['chi2_before'], result['chi2_after'],
                    result['nfit'], result['dof'], result['chi2_jitter']))
    fig.suptitle('{}: joint fit of the K of the confirmed planets at their'
                 ' published ephemerides, circular, P and T0 of the catalog'
                 ' fixed{}{}'.format(title, known, chi2), fontsize=10)
    fig.tight_layout()
    return fig


def page_ephemeris_phase(plt: Any, table: Dict[str, Any], title: str,
                         result: Dict[str, Any], nbins: int = 12) -> Any:
    """The velocities folded on each planet fitted at its ephemeris (phase 0
    at the inferior conjunction), the offset, the known orbits and the other
    planets taken out, with the fitted Keplerian and the velocities binned
    in phase."""
    from lbl.report import kepfit

    rjd = np.asarray(table[S.TIME], dtype=float)
    vrad = np.asarray(table[S.VELOCITY], dtype=float)
    svrad = np.asarray(table[S.ERROR], dtype=float)
    good = np.isfinite(rjd) & np.isfinite(vrad) & np.isfinite(svrad)
    bjd = rjd[good] + 2400000.0
    vrad, svrad = vrad[good], svrad[good]
    error = np.sqrt(svrad ** 2 + result['jitter'] ** 2)
    nplanet = len(result['planets'])
    fig, axes = plt.subplots(nplanet, 1, squeeze=False,
                             figsize=(10, 2.0 + 3.0 * nplanet))
    for index, planet in enumerate(result['planets']):
        axis = axes[index, 0]
        period = float(planet['period'])
        t_zero = float(planet['t0'])
        phase = np.mod((bjd - t_zero) / period + 0.5, 1.0) - 0.5
        folded = vrad - kepfit.model(result, bjd, skip=index)
        axis.errorbar(phase, folded, yerr=error, fmt='o', ms=2.5, lw=0.6,
                      capsize=0, alpha=0.35, color='C0',
                      label='LBL velocities (error bars with the jitter)')
        # the velocities binned in phase, weighted
        edges = np.linspace(-0.5, 0.5, nbins + 1)
        which = np.clip(np.digitize(phase, edges) - 1, 0, nbins - 1)
        for ibin in range(nbins):
            sel = which == ibin
            if np.sum(sel) < 2:
                continue
            weights = 1.0 / error[sel] ** 2
            mean = np.sum(weights * folded[sel]) / np.sum(weights)
            axis.errorbar(0.5 * (edges[ibin] + edges[ibin + 1]), mean,
                          yerr=1.0 / np.sqrt(np.sum(weights)), fmt='s',
                          ms=5, color='k', capsize=2, lw=1.0, zorder=5,
                          label='binned' if ibin == 0 else None)
        grid = np.linspace(-0.5, 0.5, 400)
        axis.plot(grid,
                  result['k'][index] * kepfit.basis(t_zero + grid * period,
                                                     planet),
                  color='C3', lw=1.4, label='fitted Keplerian', zorder=6)
        axis.axhline(0.0, color='k', lw=0.6, ls=':')
        axis.axvline(0.0, color='0.5', lw=0.6, ls='--')
        axis.set_xlim(-0.5, 0.5)
        axis.set_xlabel(
            'Phase (0 = inferior conjunction, T0 = {:.5f} BJD)'.format(
                t_zero))
        axis.set_ylabel('Radial velocity (m s$^{-1}$)')
        axis.set_title(_ephemeris_label(planet, result['k'][index],
                                        result['sk'][index]), fontsize=9)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7, loc='best')
    fig.suptitle('{}: the velocities folded on each planet, the offset,'
                 ' the known orbits and the other planets taken out'.format(
                     title), fontsize=10)
    fig.tight_layout()
    return fig
