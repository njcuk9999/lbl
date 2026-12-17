"""Assemble the report of one run: a summary table, then one page per step.

Called at the very end, after `compile`, and driven by the wrapper's REPORT
parameter (true by default).

Nothing here may make a run fail. The report is an account of what happened,
not a step of the calculation, so every page that cannot be drawn is skipped
and named on a last page, and a missing LaTeX leaves the figures behind as a
plain PDF.
"""
import os
import shutil
import subprocess
import tempfile
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from lbl.core import logger
from lbl.report import stamp

log = logger.Log(filename='')

#: where the reports go, under DATA_DIR
FOLDER = 'reports'

#: the LaTeX frame. Deliberately plain: article, no package that a minimal
#: TeX would not have, so that the report builds on a bare machine.
PREAMBLE = r"""\documentclass[a4paper,11pt]{article}
\usepackage[margin=18mm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\setlength{\parindent}{0pt}
\begin{document}
"""


def _longitude(instrument: Optional[str], data_source: Optional[str],
               earth_location: Optional[str]) -> Optional[float]:
    """The observatory's east longitude [deg], where the summary's nights
    are cut (local noon there), or None, said in the log, when it is not
    known: the summary then counts no night."""
    from lbl.core import astro
    try:
        if earth_location:
            return astro.site_longitude(earth_location)
        return astro.observatory_longitude(instrument, data_source)
    except Exception as exc:                                  # noqa: BLE001
        msg = ('the report counts no night: the observatory, where '
               'nights are cut at local noon, is not known ({0})')
        margs = [exc]
        log.warning(msg.format(*margs))
        return None


def _escape(text: Any) -> str:
    """Make a string safe for LaTeX. Object names carry underscores."""
    out = str(text)
    for char in ('\\', '&', '%', '$', '#', '_', '{', '}'):
        out = out.replace(char, '\\' + char)
    return out.replace('~', '\\textasciitilde{}')


def _table(rows: List[Tuple[Any, Any, Any]]) -> str:
    """The summary table, as LaTeX."""
    lines = [r'\begin{center}', r'\begin{tabular}{lrl}', r'\toprule',
             r'Quantity & Value & Unit \\', r'\midrule']
    for label, value, unit in rows:
        lines.append('{0} & {1} & {2} \\\\'.format(
            _escape(label), _escape(value), _escape(unit)))
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{center}']
    return '\n'.join(lines)


def _planets(template_file: Optional[str]) -> Optional[Dict]:
    """The companions whose Keplerian velocities registered the spectra of
    the template (its PLANETS extension, lbl/science/planets.py), or None"""
    if not template_file or not os.path.exists(template_file):
        return None
    try:
        from astropy.io import fits
        with fits.open(template_file) as hdul:
            if 'PLANETS' not in hdul:
                return None
            header = hdul[0].header
            table = hdul['PLANETS'].data
            orbits = []
            for row in table:
                # an epoch not given is NaN in the table, None here
                var_t0 = (float(row['t0']) if row['t0'] == row['t0']
                          else None)
                var_tp = (float(row['tp']) if row['tp'] == row['tp']
                          else None)
                epoch = ('t0 {0:.5f}'.format(var_t0)
                         if var_t0 is not None
                         else 'tp {0:.5f}'.format(var_tp))
                orbits.append(dict(name=str(row['name']),
                                   period=float(row['period']),
                                   k=float(row['k']), e=float(row['e']),
                                   omega=float(row['omega']), t0=var_t0,
                                   tp=var_tp, epoch=epoch,
                                   reference=str(row['reference'])))
        return dict(star=header.get('PLNSTAR', '?'),
                    catalog=header.get('PLNCAT', '?'), orbits=orbits)
    except Exception as exc:                                  # noqa: BLE001
        msg = 'report: cannot read the orbits of {0} ({1})'
        margs = [template_file, exc]
        log.warning(msg.format(*margs))
        return None


def _planet_section(planets: Dict) -> str:
    """The page that says which orbits the template was made on, as LaTeX"""
    lines = [r'\subsection*{Template made on known orbits}',
             'The spectra were registered with their BERV plus the Keplerian '
             'velocity of the star at their time (PLANETS = True), and the '
             'template made in one pass instead of iterating on the '
             'velocities. The velocities reported stay corrected for the '
             'BERV only. Star \\texttt{{{0}}}, orbits from '
             '\\texttt{{{1}}}:'.format(
                 _escape(planets['star']), _escape(planets['catalog'])),
             r'\begin{center}\small', r'\begin{tabular}{lrrrrl}', r'\toprule',
             r'Companion & $P$ (d) & $K$ (m/s) & $e$ & $\omega$ (deg) & '
             r'Epoch (BJD) \\', r'\midrule']
    for orbit in planets['orbits']:
        lines.append(
            '{0} & {1:.6g} & {2:.2f} & {3:.4f} & {4:.1f} & {5} \\\\'.format(
                _escape(orbit['name']), orbit['period'], orbit['k'],
                orbit['e'], orbit['omega'], _escape(orbit['epoch'])))
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{center}',
              r'\begin{itemize}']
    for orbit in planets['orbits']:
        lines.append(r'\item {0}: {1}'.format(
            _escape(orbit['name']), _escape(orbit['reference'] or '?')))
    lines.append(r'\end{itemize}')
    return '\n'.join(lines)


def make_report(data_dir: str, rdb_file: str, title: str,
                science_dir: Optional[str] = None,
                tc_dir: Optional[str] = None,
                known_periods: Optional[List[float]] = None,
                template_file: Optional[str] = None,
                ephemerides_of: Optional[str] = None,
                star: Optional[str] = None,
                instrument: Optional[str] = None,
                data_source: Optional[str] = None,
                earth_location: Optional[str] = None,
                tois_of: Optional[str] = None) -> Optional[str]:
    """Write the report of one run. Returns the path of the PDF, or None.

    :param data_dir: str, the run's DATA_DIR
    :param rdb_file: str, the .rdb that `compile` has just written
    :param title: str, the name of the run, which titles the pages
    :param science_dir: str, the delivered spectra, for the telluric page
    :param tc_dir: str, the cleaned spectra, for the same page
    :param known_periods: periods to mark on the periodogram (by default
                          those of the orbits the template was made on)
    :param template_file: str, the template of the comparison object, to say
                          whether it was made on known orbits (PLANETS)
    :param ephemerides_of: str, the object whose confirmed planets with a
                           published ephemeris (ephemerides.yaml) have their
                           K fitted together (PLANETS), or None for no such
                           fit
    :param tois_of: str, the object whose TESS objects of interest,
                    confirmed or not, have their K fitted at their TESS
                    ephemerides with the planets of ephemerides_of (the NASA
                    Exoplanet Archive, lbl.pca2d.archive.tess_objects), or
                    None
    :param star: str, the science object: with SIMBAD's systemic velocity
                 of it, the velocity series is coloured by the star's
                 velocity in the telluric frame rather than by the BERV
    :param instrument: str, LBL's name of the instrument, and data_source
                       its data source: the telluric pages read the spectra
                       by its class (without it, as ESO S2D files), and the
                       nights are cut at local noon at its observatory
    :param earth_location: str, the observatory as astropy names it, for an
                           instrument whose site is the wrap's (Generic);
                           otherwise the instrument's class gives it
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:                                  # noqa: BLE001
        log.warning('no report: matplotlib is not available ({0})'.format(exc))
        return None

    from lbl.report import figures, series, stats

    if not os.path.exists(rdb_file):
        log.warning('no report: {0} is not there'.format(rdb_file))
        return None
    try:
        table = series.read_rdb(rdb_file)
    except Exception as exc:                                  # noqa: BLE001
        log.warning('no report: cannot read {0} ({1})'.format(rdb_file, exc))
        return None

    # THE ORBITS the template was made on, if it was (PLANETS)
    planets = _planets(template_file)
    if planets is not None and known_periods is None:
        known_periods = [orbit['period'] for orbit in planets['orbits']]

    folder = os.path.join(data_dir, FOLDER)
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, '{0}.pdf'.format(title))

    # WHAT THE REPORT TRIES TO DRAW, in order. A page that fails is noted and
    # the report goes on: better an incomplete report than a run that stops
    # on a figure.
    wanted = [
        ('The velocity series',
         lambda: figures.page_sequence(plt, table, title,
                                       series.systemic_velocity(star))),
        ('Iterations to converge',
         lambda: figures.page_iterations(plt, table, title)),
        ('Velocity against BERV',
         lambda: figures.page_berv(plt, table, title))]
    # THE ZERO POINT FROM THE TELLURICS, for an instrument without a
    #   simultaneous reference (TELLDV in the rdb): its series, and the fit
    #   of the exposure of median SNR drawn
    if series.column(table, figures.TELLDV) is not None:
        wanted.append(('Zero point from the tellurics',
                       lambda: figures.page_telluric_zero_point(plt, table,
                                                                title)))
        example = _zero_point_example(table, data_dir, science_dir)
        if example is not None:
            wanted.append(('Zero point from the tellurics, one exposure',
                           lambda: _zero_point_figure(
                               plt, example, data_dir, title,
                               instrument=instrument,
                               data_source=data_source)))
    # THE CONFIRMED PLANETS OF THE STAR WITH A PUBLISHED EPHEMERIS
    #   (ephemerides.yaml, PLANETS): their K fitted together at their period
    #   and time of conjunction, the known orbits held fixed
    fit = _fit_ephemerides(ephemerides_of, table, planets, tois_of)
    # AN INJECTION TEST (lbl.science.injection): the signals added to the
    #   BERV of the spectra, fitted by MCMC at their periods, and what was
    #   recovered of each against what was injected
    injected = _injection_fit(science_dir, table)
    if fit is not None:
        known_periods = list(known_periods or []) + [
            float(planet['period']) for planet in fit['planets']]
    if planets is not None:
        wanted.append(('Velocities folded on the known orbits',
                       lambda: figures.page_phase(plt, table, title, planets)))
        wanted.append(('The known orbits and an acceleration, fitted together',
                       lambda: figures.page_phase_trend(plt, table, title,
                                                        planets)))
    if fit is not None:
        wanted += [
            ('Joint fit of K at the published ephemerides',
             lambda: figures.page_ephemeris_fit(plt, table, title, fit)),
            ('Velocities folded on the planets with a published ephemeris',
             lambda: figures.page_ephemeris_phase(plt, table, title, fit))]
    # WHAT IS TAKEN OUT for the periodogram and the FIPs: the known orbits
    #   and the planets fitted at their ephemerides, when there are; they are
    #   then drawn twice, as measured and without them, side by side
    if fit is not None:
        residual = figures.subtract_fit(table, fit)
        after = (', known orbits and fitted planets subtracted'
                 if planets is not None else ', fitted planets subtracted')
    elif planets is not None:
        residual = figures.subtract_orbits(table, planets)
        after = ', known orbits subtracted'
    else:
        residual, after = None, ''
    if residual is None:
        wanted += [
            ('Periodogram and spectral window',
             lambda: figures.page_periodogram(plt, table, title,
                                              known_periods)),
            ('False inclusion probability, gaussian',
             lambda: figures.page_fip(plt, table, title)),
            ('False inclusion probability, outlier-aware',
             lambda: figures.page_oafip(plt, table, title, known_periods))]
    else:
        wanted += [
            ('Periodogram and spectral window, as measured',
             lambda: figures.page_periodogram(plt, table, title,
                                              known_periods)),
            ('Periodogram and spectral window' + after,
             lambda: figures.page_periodogram(plt, residual, title + after,
                                              known_periods)),
            ('False inclusion probability, gaussian, as measured',
             lambda: figures.page_fip(plt, table, title)),
            ('False inclusion probability, gaussian' + after,
             lambda: figures.page_fip(plt, residual, title + after)),
            ('False inclusion probability, outlier-aware, as measured',
             lambda: figures.page_oafip(plt, table, title, known_periods)),
            ('False inclusion probability, outlier-aware' + after,
             lambda: figures.page_oafip(plt, residual, title + after,
                                        known_periods))]
    wanted.append(('Indicators and temperature projections',
                   lambda: figures.page_indicators(plt, table, title)))
    # THE ACTIVITY LINES, columns of the rdb (lbl.science.activity_lines):
    #   their time series, a page per ACTIVITY_PER_PAGE lines
    lines = figures.activity_lines(table, _activity_labels())
    per_page = figures.ACTIVITY_PER_PAGE
    for first in range(0, len(lines), per_page):
        chunk = lines[first:first + per_page]
        name = 'Activity lines'
        if len(lines) > per_page:
            name += ', {0} to {1} of {2}'.format(
                first + 1, first + len(chunk), len(lines))
        wanted.append((name, lambda chunk=chunk: figures.page_activity(
            plt, table, chunk, title)))
    # THE TAPAS SPLINES, so that the telluric pages centre themselves on the
    # strongest line of the species they are about rather than on a window
    # written down once for HARPS.
    spl_water, spl_dry = _tapas(data_dir)
    # THE EXPONENTS AGAINST THE AIRMASS, whenever the telluric correction
    #   ran: the dry ones should fall on a line, the water ones about one
    if series.has_telluric(table):
        wanted.append(('Telluric exponents against the airmass',
                       lambda: figures.page_telluric_airmass(plt, table,
                                                             title)))
    if series.has_telluric(table) and science_dir and tc_dir:
        wanted.append(('Telluric correction, water column',
                       lambda: figures.page_telluric(
                           plt, table, title, science_dir, tc_dir, 'water',
                           spl_water, spl_dry, instrument=instrument,
                           data_source=data_source)))
        wanted.append(('Telluric correction, dry column',
                       lambda: figures.page_telluric(
                           plt, table, title, science_dir, tc_dir, 'dry',
                           spl_water, spl_dry, instrument=instrument,
                           data_source=data_source)))

    work = tempfile.mkdtemp(prefix='lbl_report_')
    try:
        drawn, missing = [], []
        for index, (name, draw) in enumerate(wanted):
            try:
                fig = draw()
            except Exception as exc:                          # noqa: BLE001
                missing.append('{0}: {1}'.format(name, exc))
                log.warning('report page "{0}" failed: {1}'.format(name, exc))
                log.warning(traceback.format_exc(limit=2))
                continue
            if fig is None:
                missing.append('{0}: nothing to draw'.format(name))
                continue
            path = os.path.join(work, 'page{0:02d}.pdf'.format(index))
            fig.savefig(path, bbox_inches='tight')
            plt.close(fig)
            # PRELIMINARY: the red warning sign in its upper right corner
            #   (lbl.report.stamp), so that no figure is pasted into a paper
            #   as it is
            try:
                stamp.stamp_pdf(path, path)
            except Exception as exc:                          # noqa: BLE001
                msg = 'report page "{0}" has no Preliminary sign: {1}'
                margs = [name, exc]
                log.warning(msg.format(*margs))
            drawn.append((name, path))
        rows = list(stats.summarise(table, _longitude(
            instrument, data_source, earth_location)))
        iterations = series.column(table, figures.ITERATIONS)
        if iterations is not None and np.isfinite(iterations).any():
            iterations = iterations[np.isfinite(iterations)]
            rows.append(('Iterations to converge',
                         'median {0:g} ({1:d} to {2:d})'.format(
                             np.median(iterations), int(np.min(iterations)),
                             int(np.max(iterations))), ''))
        rows.append(('Template frame',
                     ('BERV + Keplerian, {0:d} orbit(s) of {1}'.format(
                         len(planets['orbits']), planets['star']))
                     if planets is not None else 'BERV, velocities iterated',
                     ''))
        if fit is not None:
            for planet, k_value, sk_value in zip(
                    fit['planets'], fit['k'], fit['sk']):
                rows.append((
                    'K of {0}'.format(planet.get('name', '?')),
                    '{0:.2f} +- {1:.2f} ({2:.1f} sigma)'.format(
                        k_value, sk_value,
                        abs(k_value) / sk_value if sk_value > 0 else 0),
                    'm/s'))
            rows.append(('Jitter of the K fit',
                         '{0:.2f}'.format(fit['jitter']), 'm/s'))
        for row in (injected or dict()).get('rows') or []:
            signal = row['signal']
            rows.append((
                'Injected signal, P = {0:g} d'.format(signal['period']),
                'K {0:.2f} injected, {1:.2f} +{2:.2f} -{3:.2f} recovered '
                '({4:+.1f} sigma)'.format(
                    signal['k'], row['k'][0],
                    row['k'][2] - row['k'][0],
                    row['k'][0] - row['k'][1], row['sigma']),
                'm/s'))
        if lines:
            chi2 = [figures.activity_stats(table, key)[2]
                    for key, name, label in lines]
            top = int(np.nanargmax(chi2)) if np.isfinite(chi2).any() else 0
            rows.append((
                'Activity lines',
                '{0:d} measured, most variable {1} (chi2_r {2:.2g})'.format(
                    len(lines), lines[top][1], chi2[top]), ''))
        built = _build(work, out, title, rdb_file, rows, drawn, missing,
                       planets, fit, injected)
        if built is None:
            built = _fallback(out, drawn, missing)
        return built
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _fit_ephemerides(object_name: Optional[str], table: Dict[str, Any],
                     planets: Optional[Dict],
                     tois_of: Optional[str] = None) -> Optional[Dict]:
    """The joint fit of the K of the star's planets at their published
    ephemerides (lbl.report.kepfit): its confirmed planets of
    ephemerides.yaml (object_name, PLANETS) and its TESS objects of
    interest, confirmed or not (tois_of: lbl.pca2d.archive.tess_objects; a
    TOI whose period is already fitted is not fitted twice), the known orbits
    of the template held fixed; None without planets or velocities to fit"""
    if not object_name and not tois_of:
        return None
    try:
        from lbl.report import kepfit, series
        from lbl.science import planets as kepler
        found = (kepler.ephemerides_for(kepler.star_names(object_name))
                 if object_name else None)
        known = planets['orbits'] if planets is not None else []
        # a planet whose orbit is known (by its name) is not fitted again
        taken = {kepler.normalise(orbit.get('name', '')) for orbit in known}
        fitted = [planet for planet in (found or {}).get('planets', [])
                  if kepler.normalise(planet.get('name', '')) not in taken]
        sources = [os.path.basename(found['catalog'])] if found else []
        if tois_of:
            from lbl.pca2d import archive
            tois = []
            for toi in archive.tess_objects(tois_of):
                period = float(toi['period'])
                if any(abs(float(existing['period']) - period)
                       < archive.SAME_PERIOD * period
                       for existing in fitted + list(known)):
                    continue
                tois.append(dict(name=' '.join(filter(None, (
                    toi['name'], toi.get('disposition')))), period=period,
                    t0=float(toi['t0'])))
            if tois:
                fitted += tois
                sources.append('the NASA Exoplanet Archive (TOI)')
        if not fitted:
            return None
        result = kepfit.fit(series.column(table, series.TIME) + 2400000.0,
                            series.column(table, series.VELOCITY),
                            series.column(table, series.ERROR),
                            fitted, known)
        result.update(star=found['star'] if found else
                      kepler.SUFFIXES.sub('', str(tois_of)),
                      catalog=' and '.join(sources))
        for planet, k_value, sk_value in zip(
                fitted, result['k'], result['sk']):
            msg = ('report: {0}, P = {1:.6g} d: K = {2:.2f} +- {3:.2f} '
                   'm/s')
            margs = [planet.get('name', '?'), float(planet['period']),
                     k_value, sk_value]
            log.general(msg.format(*margs))
        return result
    except Exception as exc:                                  # noqa: BLE001
        msg = ('report: no fit of K at the published ephemerides '
               '({0})')
        margs = [exc]
        log.warning(msg.format(*margs))
        return None


def _injection_fit(science_dir: Optional[str],
                   table: Dict[str, Any]) -> Optional[Dict]:
    """An injection test's signals (lbl.science.injection, recorded for the
    spectra of science_dir) and the MCMC of the velocities at their periods
    (lbl.pca2d.keplerfit.posteriors): dict(signals, rows, error), rows what
    was recovered of each (injection.recovery), None when the fit could not
    be made; None for spectra of no injection test"""
    from lbl.science import injection
    found = injection.read(science_dir) if science_dir else None
    if not found:
        return None
    out = dict(signals=found, rows=None, error=None)
    try:
        from lbl.pca2d import keplerfit
        from lbl.report import series
        post = keplerfit.posteriors(series.column(table, series.TIME),
                                    series.column(table, series.VELOCITY),
                                    series.column(table, series.ERROR),
                                    [signal['period'] for signal in found])
        if post is None:
            out['error'] = 'too few velocities for the fit'
            return out
        out['rows'] = injection.recovery(post, found)
        for row in out['rows']:
            msg = ('report: injected P = {0:g} d, K = {1:.2f} m/s: '
                   'recovered {2:.2f} +- {3:.2f} m/s ({4:+.1f} sigma)')
            margs = [row['signal']['period'], row['signal']['k'],
                     row['k'][0],
                     0.5 * (row['k'][2] - row['k'][1]),
                     row['sigma']]
            log.general(msg.format(*margs))
    except Exception as exc:                                  # noqa: BLE001
        msg = 'report: no fit of the injected signals ({0})'
        margs = [exc]
        log.warning(msg.format(*margs))
        out['error'] = str(exc)
    return out


def _injection_section(injected: Dict) -> str:
    """The page of an injection test: the signals added to the BERV, and
    what the MCMC recovered of each, as LaTeX"""
    from lbl.science import injection
    lines = [r'\subsection*{The injection test}',
             'Keplerian signals were added to the BERV of these spectra '
             '(relativistically, at each spectrum\'s BJD; '
             '\\texttt{{lbl.science.injection}}): {0} (phases at BJD '
             '{1:.1f}, from the inferior conjunction). Each is fitted by '
             'MCMC at its injected period, all at once (circular for a '
             'circular signal, Keplerian otherwise; one offset, a '
             'jitter); $\\Delta K$ is the recovered $K$ less the injected '
             'one, $\\sigma$ the half 16--84 width of $K$\'s posterior, '
             '$\\Delta\\lambda$ the recovered mean longitude less the '
             'injected one at the middle of the campaign.'.format(
                 _escape(injection.describe(injected['signals'])),
                 injection.EPOCH)]
    if not injected.get('rows'):
        lines.append(r'\par No fit: {0}.'.format(
            _escape(injected.get('error') or 'none made')))
        return '\n'.join(lines)
    lines += [r'\begin{center}\small', r'\begin{tabular}{rrrrrr}',
              r'\toprule',
              r'$P$ (d) & $K$ injected & $K$ recovered & $\Delta K$ (m/s) & '
              r'$\Delta K/\sigma$ & $\Delta\lambda$ (deg) \\',
              r'\midrule']

    def spread(values: Tuple[float, float, float], digits: int) -> str:
        mid, low, high = values
        return '${0:.{3}f}^{{+{1:.{3}f}}}_{{-{2:.{3}f}}}$'.format(
            mid, high - mid, mid - low, digits)
    for row in injected['rows']:
        lines.append(
            '{0:g} & {1:.2f} & {2} & {3} & {4:+.1f} & {5} \\\\'.format(
                row['signal']['period'], row['signal']['k'],
                spread(row['k'], 2), spread(row['dk'], 2),
                row['sigma'], spread(row['dlam'], 0)))
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{center}']
    return '\n'.join(lines)


def _ephemeris_section(fit: Dict) -> str:
    """The page that says which planets had their K fitted at their
    published ephemerides and what K they got, as LaTeX"""
    lines = [r'\subsection*{K fitted at the published ephemerides}',
             'The K of the confirmed planets and TESS objects of interest '
             '(candidates included) fitted together on the '
             'velocities (circular orbits, period and time of inferior '
             'conjunction of {0} fixed, one offset, a jitter of '
             '{1:.2f} m/s added to the error bars{2}), {3} velocities. '
             'Star \\texttt{{{4}}}:'.format(
                 _escape(fit['catalog']), fit['jitter'],
                 ', the known orbits held fixed' if fit['known'] else '',
                 fit['nfit'], _escape(fit['star'])),
             r'\begin{center}\small', r'\begin{tabular}{lrrrr}',
             r'\toprule',
             r'Name & $P$ (d) & $T_0$ (BJD) & $K$ (m/s) & '
             r'$K/\sigma_K$ \\', r'\midrule']
    for planet, k_value, sk_value in zip(
            fit['planets'], fit['k'], fit['sk']):
        lines.append(
            '{0} & {1:.6g} & {2:.5f} & {3:.2f} $\\pm$ {4:.2f} & '
            '{5:.1f} \\\\'.format(
                _escape(planet.get('name', '?')),
                float(planet['period']), float(planet['t0']), k_value,
                sk_value, abs(k_value) / sk_value if sk_value > 0 else 0))
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{center}',
              r'\begin{itemize}']
    for planet in fit['planets']:
        lines.append(r'\item {0}: ephemeris from {1}'.format(
            _escape(planet.get('name', '?')),
            _escape(planet.get('reference') or
                    planet.get('source') or '?')))
    lines.append(r'\end{itemize}')
    return '\n'.join(lines)


def _zero_point_example(table: Dict[str, Any], data_dir: str,
                        science_dir: Optional[str]) -> Optional[str]:
    """The delivered file of the exposure of median SNR, whose telluric fit
    the report draws, or None (the science folder may be the cleaned one,
    <object>_tc, whose files hold no tellurics to fit)"""
    from lbl.report import series
    names = table.get('FILENAME') if hasattr(table, 'get') else None
    if names is None or not science_dir:
        return None
    snr = None
    for key in ('SNR31', 'EXTSN060'):
        snr = series.column(table, key)
        if snr is not None:
            break
    names = [str(name).strip() for name in names]
    pick = (int(np.argsort(snr)[len(snr) // 2]) if snr is not None
            else len(names) // 2)
    name = os.path.basename(names[pick])
    folders = [science_dir]
    if science_dir.rstrip('/').endswith('_tc'):
        folders.insert(0, science_dir.rstrip('/')[:-3])
    for folder in folders:
        for filename in (name, name + '.fits'):
            path = os.path.join(folder, filename)
            if os.path.exists(path):
                return path
    return None


def _tapas_file(data_dir: str) -> Optional[str]:
    """The TAPAS file of this DATA_DIR, where the rest of LBL keeps it
    (tellu_clean.get_tapas_lbl): its copy in other/, else
    models/tellurics/ (io.model_path); None when neither is there."""
    from lbl.core import io as lbl_io
    from lbl.core.parameters import params
    name = params['TELLUCLEAN_TAPAS_FILE']
    copied = os.path.join(data_dir, 'other', name)
    if os.path.exists(copied):
        return copied
    models = os.path.join(data_dir, 'models')
    if not os.path.isdir(models):
        return None
    path = lbl_io.model_path(models, 'tellurics', name)
    return path if os.path.exists(path) else None


def _zero_point_figure(plt: Any, path: str, data_dir: str, title: str,
                       instrument: Optional[str] = None,
                       data_source: Optional[str] = None) -> Any:
    """The telluric fit of one exposure (the instrument's own figure,
    Instrument.telluric_zero_point_figure; None for an instrument with a
    simultaneous reference, which never reaches this page)."""
    if not instrument:
        return None
    from lbl.pca2d import readers
    inst = readers.instrument(instrument, data_source)
    return inst.telluric_zero_point_figure(
        plt, path, tapas_file=_tapas_file(data_dir), title=title)


def _activity_labels() -> Dict:
    """The usual name of each activity line ({'He 1.08333': 'He I 10830'}),
    from the catalog; empty if it cannot be read (the pages then name the
    lines by their key)"""
    try:
        from lbl.science.activity_lines import load_lines
        return {line['NAME']: line['LABEL'] for line in load_lines()}
    except Exception:                                         # noqa: BLE001
        return dict()


def _tapas(data_dir: str) -> Tuple[Optional[Any], Optional[Any]]:
    """The TAPAS splines of this run, or (None, None).

    Only used to find where the deepest line of each species sits; a report
    without them falls back to the HARPS values and says so in nothing,
    because the window is then simply the usual one.
    """
    path = _tapas_file(data_dir)
    if path is None:
        return None, None
    try:
        import numpy as np
        from astropy.io import fits
        from scipy.interpolate import InterpolatedUnivariateSpline as spline
        table = fits.getdata(path)
        wave = np.array(table['WAVELENGTH'], dtype=float)
        water = spline(wave, np.array(table['ABSO_WATER'], dtype=float),
                       k=1, ext=3)
        dry = spline(wave, np.array(table['ABSO_OTHERS'], dtype=float),
                     k=1, ext=3)
        return water, dry
    except Exception:                                         # noqa: BLE001
        return None, None


def _build(work: str, out: str, title: str, rdb_file: str,
           rows: List[Tuple[Any, Any, Any]],
           drawn: List[Tuple[str, str]], missing: List[str],
           planets: Optional[Dict] = None, fit: Optional[Dict] = None,
           injected: Optional[Dict] = None) -> Optional[str]:
    """Run pdflatex on the assembled document. None if LaTeX is not there."""
    from lbl.core.io import find_pdflatex
    pdflatex = find_pdflatex()
    if pdflatex is None:
        log.warning('pdflatex not found (install a TeX distribution and put '
                    'pdflatex on the PATH, or set LBL_PDFLATEX to its full '
                    'path): the report falls back to plain pages')
        return None
    body = [PREAMBLE,
            r'\section*{{LBL report: {0}}}'.format(_escape(title)),
            r'\textit{{From {0}}}'.format(
                _escape(os.path.basename(rdb_file))),
            r'\vspace{2mm}']
    # the red sign on every figure, and why (lbl.report.stamp)
    try:
        stamp.write_sign(work)
        body.append(stamp.explanation(stamp.SIGN_NAME))
        body.append(r'\vspace{2mm}')
    except Exception as exc:                                  # noqa: BLE001
        msg = 'the Preliminary sign could not be drawn: {0}'
        margs = [exc]
        log.warning(msg.format(*margs))
    # THE VELOCITY SERIES FIRST, before the table: it is what one opens the
    #   report for
    first = [one for one in drawn if one[0] == 'The velocity series']
    if first:
        body.append(
            r'\begin{{center}}\includegraphics[width=\linewidth,'
            r'height=0.55\textheight,keepaspectratio]{{{0}}}'
            r'\end{{center}}'.format(os.path.basename(first[0][1])))
        drawn = [one for one in drawn if one is not first[0]]
    body += [r'\vspace{2mm}', _table(rows)]
    if planets is not None:
        body.append(_planet_section(planets))
    if fit is not None:
        body.append(_ephemeris_section(fit))
    if injected is not None:
        body.append(_injection_section(injected))
    for name, path in drawn:
        body.append(r'\clearpage')
        body.append(r'\subsection*{{{0}}}'.format(
            _escape(name[:1].upper() + name[1:])))
        body.append(
            r'\begin{{center}}\includegraphics[width=\linewidth,'
            r'height=0.62\textheight,keepaspectratio]{{{0}}}'
            r'\end{{center}}'.format(os.path.basename(path)))
    if missing:
        body.append(r'\clearpage')
        body.append(r'\subsection*{What this report does not show}')
        body.append(r'\begin{itemize}')
        for one in missing:
            body.append(r'\item {0}'.format(_escape(one)))
        body.append(r'\end{itemize}')
    body.append(r'\end{document}')

    source = os.path.join(work, 'report.tex')
    with open(source, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(body))
    for attempt in range(2):    # twice, so the page numbers settle
        done = subprocess.run(
            [pdflatex, '-interaction=nonstopmode', '-halt-on-error',
             'report.tex'], cwd=work, capture_output=True, text=True)
    made = os.path.join(work, 'report.pdf')
    if done.returncode != 0 or not os.path.exists(made):
        log.warning('pdflatex failed; the report falls back to plain pages')
        tail = (done.stdout or '').strip().split('\n')[-6:]
        for line in tail:
            log.warning('    {0}'.format(line))
        return None
    shutil.copyfile(made, out)
    log.general('Report written: {0}'.format(out))
    return out


def _fallback(out: str, drawn: List[Tuple[str, str]],
              missing: List[str]) -> Optional[str]:
    """No LaTeX: bind the figures as they are, so nothing is lost."""
    try:
        from pypdf import PdfWriter
    except Exception:                                         # noqa: BLE001
        try:
            from PyPDF2 import PdfMerger as PdfWriter
        except Exception:                                     # noqa: BLE001
            log.warning('no report: neither pdflatex nor pypdf is available')
            return None
    writer = PdfWriter()
    for name, path in drawn:
        writer.append(path)
    if not drawn:
        return None
    with open(out, 'wb') as handle:
        writer.write(handle)
    log.general('Report written without LaTeX: {0}'.format(out))
    if missing:
        for one in missing:
            log.warning('    not shown: {0}'.format(one))
    return out
