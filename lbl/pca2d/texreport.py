#!/usr/bin/env python
"""A run's report as a document: LaTeX, a table of contents, sections, numbers.

    python -m lbl.pca2d.texreport --run <run folder>    # write it again, now
    python -m lbl.pca2d.texreport --run <run folder> --lbl-dir <LBL tree>

The figures stage binds the figures it draws one after another, with a page of
monospace text in front: a compilation of matplotlib outputs. This writes a
report instead, from templates/report.tex:

    abstract          what was run and what it did to the velocities, in words
    lists             the contents, and every figure by a short name
    velocity series   each star's series as LBL's report draws it, when LBL
                      has measured it
    the stars         SIMBAD's description of each star beside APERO's, and
                      its known planets
    Summary           the gains and losses of every star, one table each,
                      every row saying which way it went
    Velocities        per star: the time series (points, no lines), the same
                      points against BERV, d2v as an activity indicator, what
                      the correction changed, and the periodograms
    The run           every setting, the command, the code, the fit's numbers
    The correction    the figures of the figures stage, each with a caption
    Not drawn         what did not build, and why
    A Parameters      the resolved configuration, verbatim

It is written twice in a run's life: at the figures stage, when there are no
velocities yet, and after LBL, when there are. Both times from what is on disk:
the figures the figures stage keeps in <run>/report/figures, listed in
<run>/report/manifest.json, and LBL's rdb files. A run that has neither folder
nor manifest has its bound PDF cut along its own bookmarks instead, so `--run`
works on it too.

Nothing here is fatal to a run. Without pdflatex, or when it fails, the bound
PDF the figures stage wrote stays the report and the run says why.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
from astropy.table import Table
from matplotlib.ticker import FuncFormatter, MaxNLocator

from . import bervbias, keplerfit
from .lblscan import AFTER, BEFORE, amplitude_at, nightly
from .lblscan import rdb_rows, velocity_stats

from .logger import log
from lbl.core.math import mad_to_sigma

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, 'templates', 'report.tex')
MANIFEST = 'manifest.json'
#: the bound PDF's own text sections. They are written again here, as text,
#: so they are not taken as figures when an old bundle is cut up
TEXT_SECTIONS = ('Front matter', 'Parameters', 'What did not build',
                 'The velocities LBL measured')
#: ink, for everything that is not data (dataviz: text never wears a series
#: colour); the two series colours are lblscan's, validated as a pair
INK, MUTED, GRID = '#1f1f1f', '#5f6368', '#e3e3e3'
#: a figure is drawn at the width it is printed at, so its text prints at the
#: size it was written at: A4 less two 2.2 cm margins
WIDTH = 6.6
#: how the report's figures write their text. Matplotlib's default is a
#: Type 3 font and a Unicode minus sign, which can be in the drawing but not
#: in the PDF's text, so that a viewer shows a signed axis as 20, 10, 0, 10,
#: 20. Embedded TrueType, and the minus sign every keyboard has
STYLE = {'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': False}
#: tick labels that carry their sign, for the axes where the sign is the point
SIGNED = FuncFormatter(lambda value, _pos: '0' if abs(value) < 1e-9
                       else f'{value:+g}')

#: what each figure of the figures stage shows, said under it. Keyed by the
#: bundle's own section titles
CAPTIONS = {
    'Every quantity of the correlations, against time':
        'Every quantity the correlations are measured against, over the'
        ' campaign: the conditions the observer components are compared with.',
    'The rows of the fit: nights and BERV bundles':
        'Which exposures each row of the fit holds. Top: every night, each'
        " exposure at its BERV less the night's median; consecutive bundles of"
        ' a night alternate in colour, and the dashed lines are the widest'
        ' range the bundle limit allows. Bottom: the nights that were cut,'
        ' BERV against time, a vertical line at each cut.',
    'The sequence, step by step':
        'The whole chain in one window: the spectra as read, the fitted'
        ' observer model, what was divided out, and what is left. The thick'
        " black line is where a feature fixed in the observer's frame falls in"
        " each row: the residuals of the observer's frame run parallel to it,"
        " the star's lines stand vertical.",
    'Variance':
        'The weighted variance each component removes, star and observer'
        ' blocks apart.',
    'Coefficients against time':
        "Every component's coefficient per exposure, over the campaign.",
    'Correlations':
        'Every coefficient against every measured quantity, the strongest'
        ' correlations first.',
    'Coefficient periodogram':
        'Periodogram of every coefficient. A component varying at a known'
        " planet's period would subtract that planet: it is marked when the"
        ' configuration gives the period.',
    'Weight spectrum':
        'The weights the fit gave each sample, which is where the model is'
        ' trusted and where it is not.',
}


# ================================================================= LaTeX ===
_TEX = {'\\': r'\textbackslash{}', '{': r'\{', '}': r'\}', '$': r'\$',
        '&': r'\&', '#': r'\#', '^': r'\^{}', '_': r'\_', '%': r'\%',
        '~': r'\textasciitilde{}', '<': r'\textless{}', '>': r'\textgreater{}',
        '|': r'\textbar{}'}
#: characters inputenc does not take in text mode, and what they become. The
#: dashes become hyphens on purpose: no em dash in anything written here
_UNICODE = {'\u00b2': r'\textsuperscript{2}', '\u00b3': r'\textsuperscript{3}',
            '\u03c3': r'$\sigma$', '\u00d7': r'$\times$', '\u00b1': r'$\pm$',
            '\u2265': r'$\geq$', '\u2264': r'$\leq$', '\u2013': '-',
            '\u2014': '-', '\u2212': '-', '\u2026': r'\ldots{}',
            '\u00b0': r'$^\circ$', '\u2192': r'$\rightarrow$',
            '\u0394': r'$\Delta$', '\u00b7': r'$\cdot$', '\u2019': "'",
            '\u2018': '`', '\u201c': '``', '\u201d': "''", '\u00a0': '~'}


#: a terminal's colour and cursor sequences, the whole of each
ANSI_ESCAPE = re.compile(r'\x1b\[[0-9;?]*[ -/]*[@-~]')


def tex(text: Any) -> str:
    """`text` as LaTeX prints it, whatever it holds.

    Object names carry underscores, run names plus signs and paths every
    character there is, and one unescaped one stops the document. A
    character nothing here knows becomes a question mark rather than an
    error: a report with one odd glyph is still a report. Terminal colours
    and other control characters are dropped: a skipped figure's reason can
    come from a coloured log line, and its escape sequence stops pdflatex
    ("Unicode character ^^[ (U+001B)"). A line break becomes a space, which
    is what LaTeX makes of one anyway; but two of them are a new paragraph,
    which stops pdflatex inside a macro or a table cell ("Paragraph ended
    before \\@textcolor was complete"), and an error message can hold them:
    SIMBAD's, when it cannot be reached, went into \\watch{...} of the
    star's table and the report was not made.
    """
    out = []
    for ch in ANSI_ESCAPE.sub('', str(text)):
        if ch in '\t\n\r':
            out.append(' ')
        elif ord(ch) < 32 or 127 <= ord(ch) < 160:
            continue
        elif ch in _TEX:
            out.append(_TEX[ch])
        elif ch in _UNICODE:
            out.append(_UNICODE[ch])
        elif ord(ch) < 256:
            out.append(ch)
        else:
            out.append('?')
    return ''.join(out)


def tex_break(text: Any) -> str:
    """tex(), with a place to break after every _ / + - . in it.

    A run's suffix (_PCA2D_<tag>_<star>_<hash>) is one word to LaTeX, and
    one word wider than its column runs over the next one.
    """
    out = tex(text)
    for mark in (r'\_', '/', '+', '-', '.'):
        out = out.replace(mark, mark + r'\allowbreak{}')
    return out


def find_pdflatex() -> Optional[str]:
    """The pdflatex the report is compiled with, or None: LBL's own lookup
    (lbl.core.io.find_pdflatex: LBL_PDFLATEX, the PATH, the login shell's
    PATH)."""
    from lbl.core.io import find_pdflatex as _find
    return _find()


def slug(text: Any) -> str:
    """A file name LaTeX reads without complaint."""
    return re.sub(r'[^A-Za-z0-9]+', '-', str(text)).strip('-').lower() or 'x'


def number(value: Optional[float], digits: int = 2,
           unit: str = '') -> str:
    """A number as the tables print it, or a dash-free 'n/a'."""
    if value is None or not np.isfinite(value):
        return 'n/a'
    text = f'{value:.{digits}f}'
    return text + (' ' + unit if unit else '')


def wrap_lines(text: Any, width: int = 96) -> str:
    """Hard-wrapped, since verbatim never breaks a line itself."""
    out = []
    for line in str(text).splitlines():
        while len(line) > width:
            out.append(line[:width])
            line = '    ' + line[width:]
        out.append(line)
    return '\n'.join(out) + '\n'


# ============================================================ the figures ===
def pdf_pages(path: str) -> int:
    """How many pages a figure's PDF has: by pypdf, or, without it, by
    counting its page objects, which is exact for what matplotlib writes."""
    try:
        from pypdf import PdfReader
    except ImportError:
        try:
            with open(path, 'rb') as handle:
                return len(re.findall(rb'/Type\s*/Page(?![a-zA-Z])',
                                      handle.read()))
        except OSError:
            return 0
    try:
        return len(PdfReader(path).pages)
    except Exception:                                          # noqa: BLE001
        return 0


def read_manifest(folder: str) -> Optional[Dict]:
    path = os.path.join(folder, MANIFEST)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def write_manifest(folder: str, manifest: Dict) -> None:
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(folder, MANIFEST + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=1)
    os.replace(tmp, os.path.join(folder, MANIFEST))


def keep_figures(order: List[Tuple[str, str]],
                 folder: str) -> List[Dict]:
    """Copy the figures stage's figures where the report can find them again.

    `order` is the bundle's [(section title, path)]. Returns the manifest's
    figure list, in that order, text sections left out.
    """
    figures = os.path.join(folder, 'figures')
    os.makedirs(figures, exist_ok=True)
    kept = []
    for index, (title, path) in enumerate(order):
        if title in TEXT_SECTIONS or not os.path.exists(path):
            continue
        name = f'{index:02d}-{slug(title)}.pdf'
        shutil.copyfile(path, os.path.join(figures, name))
        kept.append({'title': title, 'file': 'figures/' + name,
                     'pages': pdf_pages(path)})
    return kept


def split_bundle(bundle: str, folder: str) -> List[Dict]:
    """Cut a bound PDF from before the report along its own bookmarks.

    Returns the manifest's figure list. The bookmarks were written with page
    indices, so each section runs from its own index to the next one's.
    """
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(bundle)
    refs = {page.indirect_reference.idnum: index
            for index, page in enumerate(reader.pages)}
    marks = []
    for item in reader.outline:
        if isinstance(item, list):
            continue
        page = item.get('/Page')
        index = (int(page) if isinstance(page, (int, float))
                 else refs.get(getattr(page, 'idnum', None)))
        if index is None:
            try:
                index = reader.get_destination_page_number(item)
            except Exception:                                   # noqa: BLE001
                index = None
        if index is not None:
            marks.append((int(index), str(item.title)))
    marks.sort()
    figures = os.path.join(folder, 'figures')
    os.makedirs(figures, exist_ok=True)
    kept = []
    for mark, (start, title) in enumerate(marks):
        end = (marks[mark + 1][0] if mark + 1 < len(marks)
              else len(reader.pages))
        if title in TEXT_SECTIONS or end <= start:
            continue
        writer = PdfWriter()
        for page in reader.pages[start:end]:
            writer.add_page(page)
        name = f'{mark:02d}-{slug(title)}.pdf'
        with open(os.path.join(figures, name), 'wb') as handle:
            writer.write(handle)
        kept.append({'title': title, 'file': 'figures/' + name,
                     'pages': end - start})
    return kept


# ========================================================= the velocities ===
def rdb_file(tree: str, name: str, comparison: Optional[str] = None) -> str:
    """LBL's velocities of `name` measured against `comparison`'s template
    (its own when None): lblrdb/lbl_<name>_<comparison>.rdb."""
    return os.path.join(tree, 'lblrdb',
                        f'lbl_{name}_{comparison or name}.rdb')


def comparisons(config: Dict, stars: Sequence[str]) -> Dict[str, str]:
    """{star: the template LBL measured it against}. Another star's when the
    fit took one as the star's spectrum (twoframe.star_templates, one entry
    per member in the members' order, LBL_Template_<name>_<instrument>.fits),
    else the star's own. Read as the star's own, a star measured against
    another template would find no velocities: its rdb is
    lbl_<star>_<template>.rdb, not lbl_<star>_<star>.rdb."""
    entries = list((config.get('twoframe') or {}).get('star_templates') or [])
    instrument = str((config.get('input') or {}).get('instrument') or '')
    tail = f'_{instrument.lower()}.fits'
    out = {}
    for index, star in enumerate(stars):
        entry = entries[index] if index < len(entries) else None
        name = None
        if isinstance(entry, dict) and entry.get('file'):
            base = os.path.basename(str(entry['file']))
            if base.startswith('LBL_Template_'):
                base = base[len('LBL_Template_'):]
                if instrument and base.endswith(tail):
                    name = base[:-len(tail)]
                else:
                    name = re.sub(r'_[^_]+\.fits$', '', base)
        out[star] = name or star
    return out


def column(table: Table, *names: str) -> Optional[np.ndarray]:
    """A column of an rdb as floats, whatever its case, or None."""
    lower = {col.strip().lower(): col for col in table.colnames}
    for name in names:
        if name.lower() in lower:
            values = np.asarray(table[lower[name.lower()]], float)
            return values if np.isfinite(values).any() else None
    return None


def text_column(table: Table, name: str) -> Optional[np.ndarray]:
    """A column of an rdb as strings, or None."""
    lower = {col.strip().lower(): col for col in table.colnames}
    if name.lower() not in lower:
        return None
    return np.asarray([str(x).strip() for x in table[lower[name.lower()]]])


def snr_column(table: Table
              ) -> Tuple[Optional[str], Optional[np.ndarray]]:
    """(name, values) of the SNR the headers carry, or (None, None).

    APERO writes the extracted SNR of one order, EXTSN<order> (which order
    depends on the instrument), and that measured one is quoted first; a
    column called SNR only when there is none. Never SNRGOAL: a header can
    carry the SNR the observation was asked to reach, which is a target set
    before the exposure, not a measurement of it.
    """
    names = [header_name.strip() for header_name in table.colnames]
    for pattern in (r'EXTSN\d+', r'SNR(?!GOAL)\w*'):
        for name in names:
            if re.fullmatch(pattern, name, re.IGNORECASE):
                values = column(table, name)
                if values is not None:
                    return name, values
    return None, None


def vtot_of(run: Dict) -> Optional[np.ndarray]:
    """V_tot = vrad/1000 - BERV of a series, in km/s, or None without BERV.

    The separation of the star's lines from the telluric ones, which is what
    the bias follows (bervbias.total_velocity).
    """
    if run.get('vtot') is not None:
        return run['vtot']
    if run.get('berv') is None:
        return None
    return bervbias.total_velocity(run['v'], run['berv'])


def load(tree: str, name: str, label: str,
        comparison: Optional[str] = None,
        longitude: Optional[float] = None) -> Optional[Dict]:
    """One LBL object as the figures take it, or None when it has no rdb.
    `longitude` is the observatory's east longitude [deg], where its nights
    are cut (local noon there), carried with the series for its nightly
    statistics."""
    path = rdb_file(tree, name, comparison)
    if not os.path.exists(path):
        return None
    time, velocity, error, table = rdb_rows(path)
    if time.size < 3:
        return None
    # LBL's temperature projection, DTEMP<T>, when the run asked for one
    dtemp = next((c for c in table.colnames if re.fullmatch(r'DTEMP\d+', c)),
                 None)
    berv = column(table, 'BERV')
    snr_name, snr = snr_column(table)
    return {'label': label, 'name': name, 'path': path, 't': time,
            'v': velocity, 'e': error, 'berv': berv, 'longitude': longitude,
            'vtot': (bervbias.total_velocity(velocity, berv)
                     if berv is not None else None),
            'snr': snr, 'snr_name': snr_name,
            'date_obs': text_column(table, 'DATE-OBS'),
            'd2v': column(table, 'd2v'), 'sd2v': column(table, 'sd2v'),
            'dtemp': column(table, dtemp) if dtemp else None,
            'sdtemp': column(table, 's' + dtemp) if dtemp else None,
            'dtemp_name': dtemp, 'mtime': os.path.getmtime(path)}


def common(before: Dict, after: Dict) -> Tuple[Dict, Dict]:
    """Both series cut to the exposures they share, in time order."""
    key = lambda value: np.round(value, 6)                    # noqa: E731
    shared = np.intersect1d(key(before['t']), key(after['t']))
    out = []
    for run in (before, after):
        keep = np.isin(key(run['t']), shared)
        order = np.argsort(run['t'][keep])
        cut = dict(run)
        for name in ('t', 'v', 'e', 'berv', 'vtot', 'snr', 'date_obs', 'd2v',
                     'sd2v', 'dtemp', 'sdtemp'):
            if cut.get(name) is not None:
                cut[name] = np.asarray(run[name])[keep][order]
        out.append(cut)
    return out[0], out[1]


def robust_sigma(values: np.ndarray) -> float:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return np.nan
    return float(mad_to_sigma
                 * np.median(np.abs(values - np.median(values))))


def inliers(values: np.ndarray, nsig: float = 5.0) -> np.ndarray:
    """Where `values` is within nsig robust sigmas of its median."""
    values = np.asarray(values, float)
    ok = np.isfinite(values)
    if ok.sum() < 3:
        return ok
    sig = robust_sigma(values[ok])
    if not np.isfinite(sig) or sig == 0:
        return ok
    return ok & (np.abs(values - np.median(values[ok])) < nsig * sig)


def pearson(var_x: np.ndarray, var_y: np.ndarray) -> float:
    var_x, var_y = np.asarray(var_x, float), np.asarray(var_y, float)
    ok = np.isfinite(var_x) & np.isfinite(var_y)
    if ok.sum() < 4 or np.std(var_x[ok]) == 0 or np.std(var_y[ok]) == 0:
        return np.nan
    return float(np.corrcoef(var_x[ok], var_y[ok])[0, 1])


def binned(var_x: np.ndarray, var_y: np.ndarray, width: float = 2.0,
          least: int = 3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(centres, medians, errors of the medians) of var_y in bins of var_x."""
    var_x, var_y = np.asarray(var_x, float), np.asarray(var_y, float)
    ok = np.isfinite(var_x) & np.isfinite(var_y)
    if ok.sum() < least:
        return np.array([]), np.array([]), np.array([])
    edges = np.arange(np.floor(var_x[ok].min() / width) * width,
                      var_x[ok].max() + width, width)
    centres, medians, errors = [], [], []
    for low, high in zip(edges[:-1], edges[1:]):
        inside = ok & (var_x >= low) & (var_x < high)
        if inside.sum() >= least:
            centres.append(0.5 * (low + high))
            medians.append(np.median(var_y[inside]))
            errors.append(1.2533 * robust_sigma(var_y[inside])
                          / np.sqrt(inside.sum()))
    return np.array(centres), np.array(medians), np.array(errors)


#: false-alarm probabilities whose power levels the periodograms draw
FAP_LEVELS = (1e-2, 1e-3, 1e-4)


#: frequencies per peak width (1/T) of a periodogram, as lbl.report.periodogram
PER_PEAK = 10


def periodogram(
        time: np.ndarray, value: np.ndarray, error: np.ndarray,
        pmin: float = 1.1, samples: Optional[int] = None
) -> Optional[Tuple[np.ndarray, np.ndarray, float, float, float,
                    np.ndarray]]:
    """(periods, power, best period, its power, false-alarm probability,
    the powers of FAP_LEVELS).

    The frequencies are PER_PEAK per peak width 1/T, T the time span, as in
    lbl.report.periodogram, and never fewer than `samples` (6000 down to
    1.1 d by default, more for a shorter pmin). A fixed number would put
    fewer than one frequency per peak width beyond a span of 6600 d, and a
    strong peak could fall between two of them.

    The false alarms are Baluev's (2008) approximation over the frequencies
    searched, astropy's default: the power a peak anywhere in them needs to
    reach that probability.
    """
    from astropy.timeseries import LombScargle

    time, value, error = (np.asarray(item, float)
                          for item in (time, value, error))
    ok = (np.isfinite(time) & np.isfinite(value) & np.isfinite(error)
          & (error > 0))
    baseline = float(np.ptp(time[ok])) if ok.sum() > 3 else 0.0
    if baseline <= 2 * pmin or ok.sum() < 8:
        return None
    fmin, fmax = 1.0 / baseline, 1.0 / pmin
    if samples is None:
        samples = int(6000 * max(1.0, 1.1 / pmin))
    count = max(int(samples),
                int(np.ceil(PER_PEAK * baseline * (fmax - fmin))) + 1)
    freq = np.linspace(fmin, fmax, count)
    model = LombScargle(time[ok], value[ok], error[ok])
    power = model.power(freq)
    best = int(np.nanargmax(power))
    try:
        fap = float(model.false_alarm_probability(
            power[best], minimum_frequency=fmin, maximum_frequency=fmax))
    except Exception:                                          # noqa: BLE001
        fap = np.nan
    try:
        levels = np.asarray(model.false_alarm_level(
            FAP_LEVELS, minimum_frequency=fmin, maximum_frequency=fmax), float)
    except Exception:                                          # noqa: BLE001
        levels = np.full(len(FAP_LEVELS), np.nan)
    return (1.0 / freq, power, float(1.0 / freq[best]), float(power[best]),
            fap, levels)


def bias_row(fitted: Optional[Dict]) -> Dict:
    """The table's view of one BERV-bias fit."""
    if fitted is None:
        return {}
    peak, low, high = fitted['peak']
    return {'bias': fitted, 'bias_peak': float(peak),
            'bias_err': float(0.5 * (high - low)),
            'bias_significance': fitted['significance'],
            'bias_detected': fitted['detected'],
            'bias_upper': fitted['upper'],
            'bias_fwhm': float(fitted['fwhm'][0]),
            'bias_fwhm_err': float(0.5 * (fitted['fwhm'][2]
                                          - fitted['fwhm'][1])),
            'bias_amp_fwhm_r': fitted['amp_fwhm_r'],
            'bias_amp_slope_r': fitted.get('amp_slope_r', np.nan),
            'bias_p_positive': fitted['p_positive'],
            'bias_c': float(fitted['c'][0]),
            'bias_slope': float(fitted['slope'][0]),
            'bias_slope_err': float(0.5 * (fitted['slope'][2]
                                           - fitted['slope'][1])),
            'bias_drift': bool(fitted.get('drift')),
            'bias_delta_bic': fitted.get('delta_bic', np.nan),
            'jitter': float(fitted['jitter'][0])}


def star_numbers(before: Dict, after: Dict,
                 planets: Sequence[Any] = (), seed: int = 0) -> Dict:
    """Everything the summary table says about one star, both ways."""
    out = {'n': int(before['t'].size),
           'nights': int(velocity_stats(after['t'], after['v'], after['e'],
                                        after['longitude'])['nights'])}
    for key, run in (('before', before), ('after', after)):
        stats = velocity_stats(run['t'], run['v'], run['e'],
                               run['longitude'])
        row = {'rms': stats['rms'], 'robust': stats['robust'],
               'nightly_rms': stats['nightly_rms'],
               'median_error': stats['median_error']}
        vtot = vtot_of(run)
        if vtot is not None:
            # against V_tot, the separation of the star's lines from the
            # tellurics, which is what the bias follows; BERV alone is that
            # only for a star at rest
            _, medians, _ = binned(vtot, run['v'] - np.median(run['v']))
            row.update(berv_binned=float(np.std(medians))
                       if medians.size >= 3 else np.nan)
            # the bias's own shape, by MCMC; a straight line has no meaning
            # the DC level free, and free to drift over the campaign
            row.update(bias_row(bervbias.fit(vtot, run['v'], run['e'],
                                             t=run['t'], seed=seed)))
            row['bias_near'] = int(np.sum(np.abs(vtot) < bervbias.FWHM_MAX))
        if run.get('d2v') is not None:
            good = inliers(run['d2v'])
            row.update(d2v_sigma=robust_sigma(run['d2v']),
                       d2v_error=float(np.nanmedian(run['sd2v']))
                       if run.get('sd2v') is not None else np.nan,
                       d2v_r=pearson(run['d2v'][good], run['v'][good]))
        if run.get('dtemp') is not None:
            good = inliers(run['dtemp'])
            _, medians, _ = binned(vtot, run['dtemp'] - np.nanmedian(
                run['dtemp'])) if vtot is not None else (0, [], 0)
            row.update(dtemp_name=run['dtemp_name'],
                       dtemp_sigma=robust_sigma(run['dtemp']),
                       dtemp_error=float(np.nanmedian(run['sdtemp']))
                       if run.get('sdtemp') is not None else np.nan,
                       dtemp_r=pearson(run['dtemp'][good], run['v'][good]),
                       dtemp_berv_binned=float(np.std(medians))
                       if len(medians) >= 3 else np.nan)
        found = periodogram(run['t'], run['v'], run['e'])
        if found:
            row.update(peak_period=found[2], peak_power=found[3],
                       peak_fap=found[4])
        if run.get('d2v') is not None:
            good = inliers(run['d2v'])
            err = run.get('sd2v')
            spot = periodogram(run['t'][good], run['d2v'][good],
                               (err if err is not None
                                else np.ones_like(run['d2v']))[good])
            if spot:
                row.update(d2v_peak_period=spot[2], d2v_peak_fap=spot[4])
        # every known planet at once, circular orbits at their periods
        #   (keplerfit): none read through another's signal. A series too
        #   short for them all, each planet alone
        joint = keplerfit.fit_planets(run['t'], run['v'], run['e'], planets,
                                      with_keplerian=False)
        if joint is not None and len(joint['circular'].planets) == len(
                planets):
            row['planets'] = [(planet['k'], planet['k_err'])
                              for planet in joint['circular'].planets]
            row['planet_bic'] = list(joint['planet_bic'])
        else:
            row['planets'] = [
                amplitude_at(run['t'], for_phase(run, planet), run['e'],
                            planet) for planet in planets]
            row['planet_bic'] = [
                planet_bic(run['t'], for_phase(run, planet), run['e'],
                          planet) for planet in planets]
        out[key] = row
    change = after['v'] - before['v']
    out['change_rms'] = float(np.std(change - np.median(change)))
    rms_before, rms_after = out['before']['rms'], out['after']['rms']
    out['removed'] = (float(np.sqrt(rms_before ** 2 - rms_after ** 2))
                      if rms_before > rms_after else np.nan)
    out['planet_periods'] = [float(planet) for planet in planets]
    out['baseline'] = float(np.ptp(after['t']))
    out['observations'] = observations(before, after, out['nights'])
    return out


def utc_dates(run: Dict) -> np.ndarray:
    """The UT date of each exposure: DATE-OBS's, or the rjd's."""
    if run.get('date_obs') is not None:
        return np.asarray([date_str[:10] for date_str in run['date_obs']])
    from astropy.time import Time

    return np.asarray(Time(np.asarray(run['t'], float) + 2400000.0,
                           format='jd').isot.astype('U10'))


def day_of_year(dates: np.ndarray) -> np.ndarray:
    """Day of a common year, 1 to 365, of 'YYYY-MM-DD' dates; 29 Feb is 28."""
    out = []
    for date in dates:
        month, day = int(date[5:7]), int(date[8:10])
        if (month, day) == (2, 29):
            day = 28
        out.append(datetime.date(2001, month, day).timetuple().tm_yday)
    return np.asarray(out, int)



def calendar_windows(dates: np.ndarray,
                     gap: int = 15) -> List[Tuple[int, int]]:
    """The calendar dates, year left out, that `dates` fall on, as windows.

    V_tot follows the BERV, which repeats every year, so the dates a star's
    lines sit on the tellurics are the same every year. The days of the year
    are joined into one window unless `gap` days or more separate them, and
    a window may run across the new year. Each is (first day, last day), as
    days of a common year.
    """
    days = np.unique(day_of_year(dates))
    if days.size == 0:
        return []
    # start after the widest gap around the year, so a window running
    # through 31 December is one window
    following = np.roll(days, -1)
    gaps = (following - days) % 365
    gaps[gaps == 0] = 365                          # one day only
    widest = int(np.argmax(gaps))
    order = np.roll(days, -(widest + 1))
    windows, first = [], order[0]
    for previous, day in zip(order[:-1], order[1:]):
        if (day - previous) % 365 >= gap:
            windows.append((int(first), int(previous)))
            first = day
    windows.append((int(first), int(order[-1])))
    return windows


def in_windows(dates: np.ndarray,
              windows: List[Tuple[int, int]]) -> np.ndarray:
    """Whether each date's day of the year is inside one of the windows."""
    days = day_of_year(dates)
    inside = np.zeros(days.size, bool)
    for first, last in windows:
        inside |= ((days - first) % 365) <= ((last - first) % 365)
    return inside


def calendar_day(day: Any) -> str:
    """'17 Jun' for a day of a common year."""
    return (datetime.date(2001, 1, 1)
            + datetime.timedelta(days=int(day) - 1)).strftime('%-d %b')


def observations(before: Dict, after: Dict, nights: int) -> Dict:
    """What the headers say about the exposures both series share."""
    dates = utc_dates(after)
    out = {'n': int(after['t'].size), 'nights': int(nights),
           'first': str(dates[0]), 'last': str(dates[-1]),
           'span': float(np.ptp(after['t']))}
    run = before if before.get('snr') is not None else after
    if run.get('snr') is not None:
        out['snr_name'] = run['snr_name']
        out['snr'] = float(np.nanmedian(run['snr']))
    if after.get('berv') is not None:
        berv = np.asarray(after['berv'], float)
        out['berv'] = (float(np.nanmin(berv)), float(np.nanmax(berv)))
    vtot = vtot_of(after)
    if vtot is not None:
        out['systemic'] = float(np.median(after['v']) / 1000.0)
        out['vtot'] = (float(np.nanmin(vtot)), float(np.nanmax(vtot)))
        close = np.abs(vtot) < bervbias.CLOSE_KMS
        out['close_n'] = int(close.sum())
        # the calendar dates, every year alike, and every exposure that
        # falls on them, whatever its own V_tot
        out['windows'] = calendar_windows(dates[close])
        out['window_n'] = int(in_windows(dates, out['windows']).sum())
    return out


def same_period(period_one: Optional[float], period_two: Optional[float],
                baseline: Optional[float]) -> bool:
    """Whether two periods are one peak: within a resolution element."""
    if not (period_one and period_two and baseline
            and np.isfinite(period_one) and np.isfinite(period_two)):
        return False
    return abs(1.0 / period_one - 1.0 / period_two) < 1.0 / baseline


def verdict(before: float, after: float, better: str = 'lower',
           tolerance: float = 0.02) -> str:
    """'gain', 'loss' or 'same' for one row of the table."""
    if not (np.isfinite(before) and np.isfinite(after)):
        return 'same'
    if better == 'lower':
        if after < before * (1 - tolerance):
            return 'gain'
        if after > before * (1 + tolerance):
            return 'loss'
        return 'same'
    # closer to zero is better: a correlation, a slope
    if abs(after) < abs(before) - tolerance:
        return 'gain'
    if abs(after) > abs(before) + tolerance:
        return 'loss'
    return 'same'


# --------------------------------------------------------------- drawing --
def _legend(axis: Any, **kwargs: Any) -> Optional[Any]:
    """axis.legend(**kwargs) when something in it has a label, else None:
    a panel left empty (no V_tot for the star, a curve with no point) has
    no legend, rather than matplotlib's warning that it has nothing to
    put in one"""
    if not axis.get_legend_handles_labels()[0]:
        return None
    return axis.legend(**kwargs)


def _style(axis: Any) -> None:
    axis.grid(True, color=GRID, lw=0.6)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axis.spines[side].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelsize=7.5, labelcolor=INK)


def _limits(*arrays: np.ndarray, pad: float = 1.25,
           percentile: float = 99.0) -> Tuple[float, float]:
    values = np.concatenate([np.abs(np.asarray(item, float))
                             for item in arrays])
    values = values[np.isfinite(values)]
    top = (float(np.percentile(values, percentile)) * pad
           if values.size else 1.0)
    return (-top, top) if top > 0 else (-1.0, 1.0)


def _points(axis: Any, var_x: np.ndarray, var_y: np.ndarray,
           var_e: Optional[np.ndarray], colour: str,
           label: Optional[str], size: float = 3.2, alpha: float = 0.55,
           zorder: int = 2) -> None:
    """Exposures as points: a marker and its bar, never a line between."""
    axis.errorbar(var_x, var_y, yerr=var_e, fmt='o', ls='none', ms=size,
                mfc=colour, mec='white', mew=0.4, ecolor=colour,
                elinewidth=0.5, alpha=alpha, capsize=0, label=label,
                zorder=zorder)


#: inches added above a figure for the star's name
NAME_BAND = 0.34


def _named(fig: Any, name: str) -> None:
    """The star's name above everything in the figure.

    A joint report holds the same figures once per star, and a figure seen
    on its own, or on a page whose caption is on the next, would say nothing
    of whose velocities it draws. The figure is made taller by a band,
    everything already in it keeps its size and moves down, and the name
    goes in the band.
    """
    width, height = fig.get_size_inches()
    total = height + NAME_BAND
    scale = height / total
    fig.set_size_inches(width, total)
    for axis in fig.axes:
        box = axis.get_position()
        axis.set_position([box.x0, box.y0 * scale, box.width,
                         box.height * scale])
    for text in fig.texts:
        x, y = text.get_position()
        text.set_position((x, y * scale))
    fig.text(0.012, 1.0 - 0.5 * NAME_BAND / total, name, ha='left',
             va='center', fontsize=12, fontweight='bold', color=INK)


def _save(fig: Any, path: str, name: Optional[str] = None) -> str:
    """Write the figure, with the star's name above it when one is given."""
    if name:
        _named(fig, name)
    with plt.rc_context(STYLE):
        fig.savefig(path)
    plt.close(fig)
    return path


def straight_line(time: np.ndarray, velocity: np.ndarray,
                  error: np.ndarray) -> Tuple[float, np.ndarray]:
    """(slope in m/s per year, the line at each t): a straight line in time,
    weighted by the error bars, about the middle of the span."""
    time, velocity, error = (np.asarray(item, float)
                             for item in (time, velocity, error))
    mid = 0.5 * (time.min() + time.max())
    tau = (time - mid) / 365.25
    if np.ptp(tau) <= 0:
        return 0.0, np.full(time.size, np.median(velocity))
    slope, level = np.polyfit(tau, velocity, 1, w=1.0 / error)
    return float(slope), level + slope * tau


def _histogram(axis: Any, values: np.ndarray, bins: Any, colour: str,
              label: str) -> None:
    """One series' spread, as a step outline over a light fill."""
    axis.hist(values, bins=bins, color=colour, alpha=0.18, lw=0)
    axis.hist(values, bins=bins, color=colour, histtype='step', lw=1.3,
            label=label)


def figure_time(before: Dict, after: Dict, path: str) -> str:
    """The velocities over the campaign, each less its median, with the
    straight line in time drawn over them; below, their spread, delivered
    against corrected, as they are and with that line taken out."""
    fig = plt.figure(figsize=(WIDTH, 8.0))
    cells = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.85],
                             hspace=0.42, wspace=0.08)
    axes = [fig.add_subplot(cells[0, :])]
    axes.append(fig.add_subplot(cells[1, :], sharex=axes[0], sharey=axes[0]))
    lim = _limits(before['v'] - np.median(before['v']),
                  after['v'] - np.median(after['v']))
    spreads = []
    for axis, run, colour in zip(axes, (before, after), (BEFORE, AFTER)):
        middle = np.median(run['v'])
        nightly_table = nightly(run['t'], run['v'], run['e'],
                                run['longitude'])
        # one exposure a night makes the nightly means the exposures again,
        # drawn over them: one layer then, not two that hide each other
        if nightly_table.shape[1] < 0.8 * run['t'].size:
            _points(axis, run['t'], run['v'] - middle, run['e'], colour,
                    'exposures')
            label = 'nightly means'
        else:
            label = 'exposures (about one a night)'
        axis.errorbar(nightly_table[0], nightly_table[1] - middle,
                    yerr=nightly_table[2], fmt='o', ls='none',
                    ms=5.0, mfc=colour, mec=INK, mew=0.5, ecolor=INK,
                    elinewidth=0.6, capsize=0, label=label, zorder=3)
        slope, line = straight_line(run['t'], run['v'], run['e'])
        order = np.argsort(run['t'])
        axis.plot(run['t'][order], line[order] - middle, color=INK, lw=1.0,
                ls='--', zorder=4,
                label=f'straight line, {slope:+.2f} m/s/yr')
        stats = velocity_stats(run['t'], run['v'], run['e'],
                               run['longitude'])
        axis.set_title(
            f"{run['label']}: rms {stats['rms']:.2f} m/s, nightly rms"
            f" {stats['nightly_rms']:.2f} m/s, median error"
            f" {stats['median_error']:.2f} m/s",
            fontsize=8.5, color=INK, loc='left')
        axis.axhline(0, color=MUTED, lw=0.6)
        axis.set_ylabel(f'velocity - median (m/s)\nmedian = {middle:.1f}'
                      ' m/s', fontsize=8, color=INK)
        axis.set_ylim(*lim)
        _legend(axis, fontsize=7, frameon=False, loc='upper right', ncol=3)
        _style(axis)
        spreads.append((run['v'] - middle, run['v'] - line, slope, colour,
                        run['label']))
    plt.setp(axes[0].get_xticklabels(), visible=False)
    axes[-1].set_xlabel('RJD (BJD - 2400000)', fontsize=8, color=INK)

    # the spread, before and after the correction, and before and after the
    # straight line: one set of bins for all four, so they compare
    bins = np.linspace(lim[0], lim[1], 41)
    left = fig.add_subplot(cells[2, 0])
    right = fig.add_subplot(cells[2, 1], sharex=left, sharey=left)
    for raw, flat, slope, colour, name in spreads:
        _histogram(left, raw, bins, colour,
                  f'{name}: rms {np.std(raw):.2f}, robust'
                  f' {robust_sigma(raw):.2f}')
        _histogram(right, flat, bins, colour,
                  f'{name}: rms {np.std(flat):.2f}, robust'
                  f' {robust_sigma(flat):.2f}')
    left.set_title('as measured, less the median', fontsize=8, color=INK,
                   loc='left')
    right.set_title('less the straight line in time', fontsize=8, color=INK,
                    loc='left')
    left.set_ylabel('exposures', fontsize=8, color=INK)
    for axis in (left, right):
        axis.axvline(0, color=MUTED, lw=0.6)
        axis.set_xlabel('velocity (m/s)', fontsize=8, color=INK)
        axis.set_xlim(*lim)
        axis.set_ylim(0, axis.get_ylim()[1] * 1.35)
        _legend(axis, fontsize=6.5, frameon=False, loc='upper left')
        _style(axis)
    plt.setp(right.get_yticklabels(), visible=False)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.07, top=0.96)
    return _save(fig, path, before.get('star'))


def _bias_band(axis: Any, fitted: Dict, grid: np.ndarray, colour: str,
               label: Optional[str] = None, offset: float = 0.0) -> None:
    """The fitted bias: the band its 16th-84th percentiles span over `grid`,
    and its median when the bias is detected.

    Not the median of one that is not: the median of curves of every width
    the prior allows is a spike nobody fitted, and it reads as a feature.
    """
    low, mid, high = bervbias.envelope(fitted, grid)
    axis.fill_between(grid, low + offset, high + offset, color=colour,
                    alpha=0.22 if fitted['detected'] else 0.14, lw=0,
                    zorder=3, label=None if fitted['detected'] else label)
    if fitted['detected']:
        axis.plot(grid, mid + offset, color=colour, lw=1.6, zorder=4,
                label=label)


VTOT_LABEL = '$V_\\mathrm{tot}$ = vrad - BERV (km/s)'


def _close_band(axis: Any) -> None:
    """|V_tot| < 4 km/s, where the star's lines sit on the tellurics."""
    axis.axvspan(-bervbias.CLOSE_KMS, bervbias.CLOSE_KMS, color=GRID,
               alpha=0.6, lw=0, zorder=0)


def without_dc(run: Dict, fitted: Dict) -> np.ndarray:
    """The velocities less the fitted DC level, drift included."""
    if fitted.get('drift'):
        tau = (np.asarray(run['t'], float) - fitted['t_mid']) / 365.25
        return run['v'] - (fitted['c'][0] + fitted['slope'][0] * tau)
    return run['v'] - fitted['c'][0]


def figure_berv(before: Dict, after: Dict, path: str) -> Optional[str]:
    """The velocities against V_tot with the fitted bias and its 1 sigma
    envelope, each series on its own, then both envelopes on one axis."""
    bias_fits = (before.get('fits') or {})
    vtot_before, vtot_after = vtot_of(before), vtot_of(after)

    if vtot_before is None or vtot_after is None:
        return None
    if bias_fits.get('before') is None or bias_fits.get('after') is None:
        return None
    fits = {'before': bias_fits['before'], 'after': bias_fits['after']}
    fig = plt.figure(figsize=(WIDTH, 6.4))
    grid_spec = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.9])
    top = [fig.add_subplot(grid_spec[0, 0])]
    top.append(fig.add_subplot(grid_spec[0, 1], sharex=top[0], sharey=top[0]))
    both = fig.add_subplot(grid_spec[1, :], sharex=top[0])
    span = np.concatenate([vtot_before, vtot_after])
    grid = np.linspace(np.nanmin(span), np.nanmax(span), 300)
    residuals = []
    for axis, run, vtot, key, colour in zip(
            top, (before, after), (vtot_before, vtot_after),
            ('before', 'after'), (BEFORE, AFTER)):
        fitted = fits[key]
        residual = without_dc(run, fitted)
        residuals.append(residual)
        _close_band(axis)
        _points(axis, vtot, residual, run['e'], colour, 'exposures',
               alpha=0.4)
        centres, medians, errors = binned(vtot, residual)
        if centres.size:
            axis.errorbar(centres, medians, yerr=errors, fmt='s', ls='none',
                        ms=4.5, mfc='white', mec=INK, mew=0.8, ecolor=INK,
                        elinewidth=0.7, capsize=0, zorder=5,
                        label='2 km/s bins, median')
        # in the series' colour, as below: the grey is |V_tot| < 4 km/s
        _bias_band(axis, fitted, grid, colour,
                  label='fitted bias, 1$\\sigma$')
        axis.set_title(f"{run['label']}\n{bervbias.summary(fitted)}",
                     fontsize=7, color=INK, loc='left')
        axis.axhline(0, color=MUTED, lw=0.6)
        axis.set_xlabel(VTOT_LABEL, fontsize=8, color=INK)
        _style(axis)
    lim = _limits(*residuals)
    top[0].set_ylim(*lim)
    top[0].set_ylabel('velocity - fitted DC level (m/s)', fontsize=8,
                      color=INK)
    _legend(top[0], fontsize=6, frameon=False, loc='upper left')
    _close_band(both)
    for run, vtot, key, colour in ((before, vtot_before, 'before', BEFORE),
                                   (after, vtot_after, 'after', AFTER)):
        fitted = fits[key]
        centres, medians, errors = binned(vtot, without_dc(run, fitted))
        if centres.size:
            both.errorbar(centres, medians, yerr=errors, fmt='s', ls='none',
                          ms=4.5, mfc='white', mec=colour, mew=0.9,
                          ecolor=colour, elinewidth=0.7, capsize=0, zorder=5)
        _bias_band(both, fitted, grid, colour,
                   label=f"{run['label']}: {bervbias.summary(fitted)}")
    both.axhline(0, color=MUTED, lw=0.6)
    both.set_xlabel(VTOT_LABEL, fontsize=8, color=INK)
    both.set_ylabel('fitted bias (m/s)', fontsize=8, color=INK)
    # the title is the legend's own: set apart, the two overlapped
    legend = _legend(both, fontsize=6.5, frameon=False, loc='lower left',
                     bbox_to_anchor=(0.0, 1.02), ncol=1,
                     borderaxespad=0.0,
                     title='both fits, 1$\\sigma$ envelopes, over the'
                           ' binned medians', title_fontsize=7.5)
    if legend is not None:
        legend._legend_box.align = 'left'
    _style(both)
    fig.tight_layout()
    return _save(fig, path, before.get('star'))


def amp_range(*fits: Dict) -> Tuple[float, float]:
    """One amp axis for every fit shown side by side.

    Each posterior on its own axis would make a narrow one look as wide as
    one that spans several times more: two panels meant to be compared are
    drawn on the same scale.
    """
    ends = np.array([np.percentile(fit['samples'][:, 0], [0.5, 99.5])
                     for fit in fits])
    # symmetric about zero: amp is signed, and the sign is part of the answer
    reach = 1.08 * float(np.max(np.abs(ends)))
    reach = reach if reach > 0 else 1.0
    return -reach, reach


def slope_range(*fits: Dict) -> Tuple[float, float]:
    """One drift axis for every fit shown side by side, m/s per year."""
    ends = np.array([np.percentile(fit['samples'][:, 4], [0.5, 99.5])
                     for fit in fits])
    low, high = float(ends[:, 0].min()), float(ends[:, 1].max())
    pad = 0.08 * (high - low) if high > low else 1.0
    return low - pad, high + pad


#: the posterior mass the shading encloses, 1, 2 and 3 sigma in two
#: dimensions, and how dark each is: the core darkest, so two posteriors laid
#: over each other still show where each one is dense
MASSES = (0.393, 0.865, 0.989)
SHADES = (0.55, 0.3, 0.12)


def _joint(axis: Any, var_x: np.ndarray, var_y: np.ndarray,
          x_range: Tuple[float, float], y_range: Tuple[float, float],
          colour: str) -> None:
    """Two parameters' joint posterior, drawn so another can lie over it:
    filled regions holding 39%, 86% and 99% of it (1, 2 and 3 sigma in two
    dimensions), lighter outwards, on a histogram smoothed by one bin, and
    the 1 and 2 sigma outlines."""
    from scipy.ndimage import gaussian_filter

    counts, edges_x, edges_y = np.histogram2d(var_x, var_y, bins=50,
                                              range=[x_range, y_range])
    counts = gaussian_filter(counts, 1.0)
    ordered = np.sort(counts.ravel())[::-1]
    if ordered.sum() <= 0:
        return
    cumulative = np.cumsum(ordered) / ordered.sum()
    levels = [float(ordered[min(np.searchsorted(cumulative, mass),
                                ordered.size - 1)]) for mass in MASSES]
    centres_x = 0.5 * (edges_x[1:] + edges_x[:-1])
    centres_y = 0.5 * (edges_y[1:] + edges_y[:-1])
    top = float(ordered[0]) * 1.01
    for level, shade in zip(levels, SHADES):
        if 0 < level < top:
            axis.contourf(centres_x, centres_y, counts.T, levels=[level, top],
                        colors=[colour], alpha=shade * 0.6)
    lines = sorted({value for value in levels[:2] if 0 < value < top})
    if lines:
        axis.contour(centres_x, centres_y, counts.T, levels=lines,
                   colors=[colour], linewidths=[0.8, 1.3][:len(lines)])
    axis.set_xlim(*x_range)
    axis.set_ylim(*y_range)


def _marginal(axis: Any, values: np.ndarray, x_range: Tuple[float, float],
             colour: str, label: Optional[str] = None) -> None:
    """One parameter alone: a light fill under a step outline."""
    axis.hist(values, bins=50, range=x_range, color=colour, alpha=0.2, lw=0,
            density=True)
    axis.hist(values, bins=50, range=x_range, color=colour, histtype='step',
            lw=1.3, density=True, label=label)


def figure_corner(before: Dict, after: Dict, path: str) -> Optional[str]:
    """The two posteriors laid over each other, one triangle: the FWHM, the
    amplitude and, when the DC level drifts, its slope, each pair's joint
    posterior below the diagonal and each parameter alone on it, the FWHM
    with its prior."""
    bias_fits = (before.get('fits') or {})
    if bias_fits.get('before') is None or bias_fits.get('after') is None:
        return None
    fits = [(bias_fits['before'], BEFORE, before['label']),
            (bias_fits['after'], AFTER, after['label'])]
    drift = all(fit.get('drift') for fit, _colour, _label in fits)
    params = [('FWHM (km/s)', 1, (bervbias.FWHM_MIN, bervbias.FWHM_MAX)),
              ('amp ((m/s)/(km/s))', 0,
               amp_range(bias_fits['before'], bias_fits['after']))]
    if drift:
        params.append(('drift (m/s/yr)', 4,
                       slope_range(bias_fits['before'], bias_fits['after'])))
    dim_params = len(params)
    fig = plt.figure(figsize=(WIDTH, 0.86 * WIDTH if dim_params == 3
                              else 0.62 * WIDTH))
    cells = fig.add_gridspec(dim_params, dim_params, wspace=0.08, hspace=0.08)
    for row in range(dim_params):
        for col in range(row + 1):
            axis = fig.add_subplot(cells[row, col])
            x_name, x_index, x_range = params[col]
            if row == col:
                for fitted, colour, label in fits:
                    _marginal(axis, fitted['samples'][:, x_index], x_range,
                              colour, label=label)
                if x_index == 1:
                    # the prior, as a density, for what the data added to it
                    mean, spread = bervbias.FWHM_PRIOR
                    x_grid = np.linspace(*x_range, 200)
                    axis.plot(x_grid, np.exp(-0.5 * ((x_grid - mean)
                                                      / spread) ** 2)
                            / (spread * np.sqrt(2 * np.pi)), color=MUTED,
                            lw=1.0, ls='--', label='FWHM prior')
                axis.set_xlim(*x_range)
                axis.set_yticks([])
                if row == 0:
                    _legend(axis, fontsize=7.5, frameon=False,
                            loc='upper left', bbox_to_anchor=(1.1, 1.0))
            else:
                y_name, y_index, y_range = params[row]
                # the wider posterior first, so the narrower lies on top
                for fitted, colour, _label in sorted(
                        fits, key=lambda fit:
                        -np.std(fit[0]['samples'][:, y_index])):
                    _joint(axis, fitted['samples'][:, x_index],
                           fitted['samples'][:, y_index], x_range, y_range,
                           colour)
                if y_index == 0:
                    axis.axhline(0, color=MUTED, lw=0.6)
                    axis.yaxis.set_major_formatter(SIGNED)
                if x_index == 0:
                    axis.axvline(0, color=MUTED, lw=0.6)
                if col == 0:
                    axis.set_ylabel(y_name, fontsize=8, color=INK)
                else:
                    plt.setp(axis.get_yticklabels(), visible=False)
                if y_index == 1:
                    axis.set_yticks([2, 5, 8])
                else:
                    axis.yaxis.set_major_locator(MaxNLocator(4,
                                                            prune='both'))
            if x_index == 1:
                axis.set_xticks([2, 5, 8])
            else:
                axis.xaxis.set_major_locator(MaxNLocator(4, prune='both'))
            if row == dim_params - 1:
                axis.set_xlabel(x_name, fontsize=8, color=INK)
                if x_index == 0:
                    axis.xaxis.set_major_formatter(SIGNED)
            else:
                plt.setp(axis.get_xticklabels(), visible=False)
            _style(axis)
            axis.tick_params(labelsize=7)
    # the numbers, in the empty upper right
    for slot_it, (fitted, colour, label) in enumerate(fits):
        said = [f"r(amp, FWHM) {fitted['amp_fwhm_r']:.2f}"]
        if drift:
            said += [f"r(amp, drift) {fitted['amp_slope_r']:.2f}",
                     f"r(FWHM, drift) {fitted['fwhm_slope_r']:.2f}"]
        said.append(f"P(amp > 0) {fitted['p_positive']:.2f}")
        fig.text(0.98, 0.72 - 0.13 * slot_it,
                 '{}\n{}'.format(label, '\n'.join(said)),
                 ha='right', va='top', fontsize=7.5, color=colour)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.09, top=0.97)
    return _save(fig, path, before.get('star'))


def figure_d2v(before: Dict, after: Dict, path: str) -> Optional[str]:
    if before.get('d2v') is None or after.get('d2v') is None:
        return None
    scale = 1e3                              # (m/s)^2 -> 10^3 (m/s)^2
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.6))
    both = np.concatenate([before['d2v'], after['d2v']]) / scale
    good = inliers(both)
    low, high = (np.percentile(both[good], [0.5, 99.5]) if good.sum() > 4
             else (np.nanmin(both), np.nanmax(both)))
    pad = 0.08 * (high - low) if high > low else 1.0
    dlim = (low - pad, high + pad)
    vlim = _limits(before['v'] - np.median(before['v']),
                   after['v'] - np.median(after['v']))
    for col, (run, colour) in enumerate(((before, BEFORE), (after, AFTER))):
        d2v = run['d2v'] / scale
        err = run['sd2v'] / scale if run.get('sd2v') is not None else None
        outside = int(np.sum((d2v < dlim[0]) | (d2v > dlim[1])))
        top = axes[0, col]
        _points(top, run['t'], d2v, err, colour, 'exposures')
        top.set_ylim(*dlim)
        top.set_title(
            f"{run['label']} d2v\nrobust sigma {robust_sigma(d2v):.0f},"
            " median error"
            f" {np.nanmedian(err) if err is not None else np.nan:.0f}"
            f"{f'; {outside} off the scale' if outside else ''}",
            fontsize=7.5, color=INK, loc='left')
        top.set_xlabel('RJD (BJD - 2400000)', fontsize=7.5, color=INK)
        _style(top)
        bottom = axes[1, col]
        keep = inliers(run['d2v'])
        _points(bottom, d2v[keep], (run['v'] - np.median(run['v']))[keep],
                run['e'][keep], colour, 'exposures')
        bottom.set_xlim(*dlim)
        bottom.set_ylim(*vlim)
        bottom.set_title(
            f"{run['label']} velocity against d2v\nr ="
            f" {pearson(run['d2v'][keep], run['v'][keep]):.2f}",
            fontsize=7.5, color=INK, loc='left')
        bottom.set_xlabel('d2v ($10^3$ m$^2$/s$^2$)', fontsize=7.5,
                          color=INK)
        _style(bottom)
    axes[0, 0].set_ylabel('d2v ($10^3$ m$^2$/s$^2$)', fontsize=7.5,
                          color=INK)
    axes[1, 0].set_ylabel('velocity - median (m/s)', fontsize=7.5, color=INK)
    fig.tight_layout()
    return _save(fig, path, before.get('star'))


def figure_change(before: Dict, after: Dict, path: str) -> str:
    change = after['v'] - before['v']
    change = change - np.median(change)
    vtot = vtot_of(before)
    panels = 2 if vtot is not None else 1
    fig, axes = plt.subplots(1, panels, figsize=(WIDTH, 3.0), sharey=True,
                             squeeze=False)
    lim = _limits(change)
    axis = axes[0, 0]
    _points(axis, before['t'], change, None, INK, 'exposures', alpha=0.6)
    axis.set_xlabel('RJD (BJD - 2400000)', fontsize=8, color=INK)
    axis.set_ylabel('corrected - delivered (m/s)', fontsize=8, color=INK)
    axis.set_title(f'what the correction moved: rms {np.std(change):.2f}'
                 ' m/s', fontsize=8, color=INK, loc='left')
    axis.set_ylim(*lim)
    axis.axhline(0, color=MUTED, lw=0.6)
    _style(axis)
    if panels == 2:
        axis = axes[0, 1]
        _close_band(axis)
        _points(axis, vtot, change, None, INK, 'exposures', alpha=0.6)
        centres, medians, errors = binned(vtot, change)
        if centres.size:
            axis.errorbar(centres, medians, yerr=errors, fmt='s', ls='none',
                        ms=5, mfc='white', mec=INK, mew=0.9, ecolor=INK,
                        elinewidth=0.8, capsize=0, zorder=4)
        axis.set_xlabel(VTOT_LABEL, fontsize=8, color=INK)
        axis.set_title('against $V_\\mathrm{tot}$, 2 km/s bins', fontsize=8,
                     color=INK, loc='left')
        axis.axhline(0, color=MUTED, lw=0.6)
        _style(axis)
    fig.tight_layout()
    return _save(fig, path, before.get('star'))


def figure_dtemp(before: Dict, after: Dict, path: str) -> Optional[str]:
    """LBL's temperature projection, delivered and corrected, over time and
    against BERV, all four panels on one scale.

    A correction of the observer frame has no business changing the star's
    temperature; what it may change is a telluric residual that DTEMP picked
    up, and that shows against BERV.
    """
    if before.get('dtemp') is None or after.get('dtemp') is None:
        return None
    name = before['dtemp_name']
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.4), sharey=True)
    both = np.concatenate([before['dtemp'] - np.nanmedian(before['dtemp']),
                           after['dtemp'] - np.nanmedian(after['dtemp'])])
    lim = _limits(both[inliers(both)])
    for col, (run, colour) in enumerate(((before, BEFORE), (after, AFTER))):
        dtemp = run['dtemp'] - np.nanmedian(run['dtemp'])
        err = run.get('sdtemp')
        outside = int(np.sum(np.abs(dtemp) > lim[1]))
        top, bottom = axes[0, col], axes[1, col]
        _points(top, run['t'], dtemp, err, colour, 'exposures')
        top.set_title(
            f"{run['label']} {name}\nrobust sigma {robust_sigma(dtemp):.1f}"
            " K, median error"
            f" {np.nanmedian(err) if err is not None else np.nan:.1f} K"
            f"{f'; {outside} off the scale' if outside else ''}",
            fontsize=7.5, color=INK, loc='left')
        top.set_xlabel('RJD (BJD - 2400000)', fontsize=7.5, color=INK)
        vtot = vtot_of(run)
        if vtot is not None:
            _close_band(bottom)
            _points(bottom, vtot, dtemp, err, colour, 'exposures',
                    alpha=0.45)
            centres, medians, errors = binned(vtot, dtemp)
            if centres.size:
                bottom.errorbar(centres, medians, yerr=errors, fmt='s',
                                ls='none', ms=4.5, mfc='white', mec=INK,
                                mew=0.8, ecolor=INK, elinewidth=0.7,
                                capsize=0, zorder=5,
                                label='2 km/s bins, median')
            scatter = np.std(medians) if centres.size >= 3 else np.nan
            bottom.set_title(
                f'against $V_\\mathrm{{tot}}$: binned medians scatter'
                f' {scatter:.1f} K',
                fontsize=7.5, color=INK, loc='left')
        bottom.set_xlabel(VTOT_LABEL, fontsize=7.5, color=INK)
        for axis in (top, bottom):
            axis.axhline(0, color=MUTED, lw=0.6)
            axis.set_ylim(*lim)
            _style(axis)
    axes[0, 0].set_ylabel(f'{name} - median (K)', fontsize=7.5, color=INK)
    axes[1, 0].set_ylabel(f'{name} - median (K)', fontsize=7.5, color=INK)
    _legend(axes[1, 0], fontsize=6.5, frameon=False, loc='upper left')
    fig.tight_layout()
    return _save(fig, path, before.get('star'))


def _mark_peak(axis: Any, periods: np.ndarray, power: np.ndarray,
               colour: str, label: str, above: bool,
               fap: float = np.nan) -> Tuple[float, float]:
    """The highest peak of one curve: a marker on it, and beside it its
    period, its power and its false-alarm probability. No line across the
    panel at its level: it ran through the other curve and the FAP levels."""
    best = int(np.nanargmax(power))
    period, level = periods[best], power[best]
    axis.plot([period], [level], marker='v', ms=7, mfc=colour, mec='white',
            mew=0.8, ls='none', zorder=6)
    # on the side with room: a peak in the right third of a log axis is
    # labelled leftwards, or the label runs off the figure
    low, high = np.log10(np.nanmin(periods)), np.log10(np.nanmax(periods))
    right = (np.log10(period) - low) > 0.66 * (high - low)
    axis.annotate(
        f'{label} {period:.5g} d, power {level:.2f}, FAP {fap:.2g}',
        (period, level), xytext=(-5 if right else 5,
                                 6 if above else -12),
        textcoords='offset points', fontsize=6.5, color=INK,
        ha='right' if right else 'left', va='bottom', zorder=7)
    return period, level


#: the periods the Earth puts in a velocity: the year and its first two
#: harmonics (the BERV, the water column, the seasons), and the synodic month
#: (the Moon's light in the sky)
FAP_NAMES = {1e-2: '1%', 1e-3: '0.1%', 1e-4: '$10^{-4}$'}
REFERENCE_PERIODS = ((365.25, '1 yr'), (365.25 / 2, '1/2 yr'),
                     (365.25 / 3, '1/3 yr'), (29.53, 'month'))


def planet_lines(
        planets: Optional[Sequence[Any]]) -> List[Tuple[str, float]]:
    """[(label, period)] from planet dictionaries or bare periods."""
    out = []
    for index, planet in enumerate(planets or []):
        if isinstance(planet, dict):
            out.append((str(planet.get('short') or planet['name']),
                        float(planet['period'])))
        else:
            out.append(('bcdefgh'[index] if index < 7 else '',
                        float(planet)))
    return out


#: the colour the known planets are drawn in
PLANET = '#1a7f37'


def for_phase(run: Dict, period: float) -> np.ndarray:
    """The velocities to fold at `period`: less their straight line in time,
    unless the period is long enough for the line to take the planet with
    it (a third of the baseline or more)."""
    velocity = np.asarray(run['v'], float)
    if period >= np.ptp(run['t']) / 3.0:
        return velocity - np.median(velocity)
    return velocity - straight_line(run['t'], velocity, run['e'])[1]


def phase_of(time: np.ndarray, planet: Dict) -> np.ndarray:
    """Phase in [-0.5, 0.5): 0 at the transit when the archive gives one."""
    time = np.asarray(time, float)
    zero = planet.get('t0')
    zero = zero - 2400000.0 if zero else float(np.min(time))
    return ((time - zero) / planet['period'] + 0.5) % 1.0 - 0.5


def _profile_lnl(design: np.ndarray, value: np.ndarray,
                 error: np.ndarray) -> float:
    """ln L_max of a linear model with a free jitter: for each jitter the
    weighted least squares, and the jitter that does best (the 2 pi left
    out, as bervbias counts it)."""
    from scipy.optimize import minimize_scalar

    from .bervbias import JITTER_MAX, JITTER_MIN

    def minus(ljit: float) -> float:
        var = error ** 2 + np.exp(2 * ljit)
        root = 1.0 / np.sqrt(var)
        coef, *_ = np.linalg.lstsq(design * root[:, None], value * root,
                                   rcond=None)
        resid = value - design @ coef
        return 0.5 * float(np.sum(resid ** 2 / var + np.log(var)))

    found = minimize_scalar(minus, bounds=(np.log(JITTER_MIN),
                                           np.log(JITTER_MAX)),
                            method='bounded', options={'xatol': 1e-4})
    # the bounded search can miss a minimum at its edge: try both
    best = min(found.fun, minus(np.log(JITTER_MIN)),
              minus(np.log(JITTER_MAX)))
    return -float(best)


def planet_bic(time: np.ndarray, value: np.ndarray, error: np.ndarray,
               period: float) -> float:
    """Delta BIC of a sine at `period`: BIC(constant) - BIC(constant + sine),
    both with a free jitter (k = 2 against 4). Positive when the data prefer
    the sine, on Kass and Raftery's scale as the bias's is."""
    time, value, error = (np.asarray(item, float)
                          for item in (time, value, error))
    ok = (np.isfinite(time) & np.isfinite(value) & np.isfinite(error)
          & (error > 0))
    time, value, error = time[ok], value[ok], error[ok]
    if time.size < 6:
        return np.nan
    ang = 2 * np.pi * time / float(period)
    ones = np.ones_like(time)
    null = _profile_lnl(ones[:, None], value, error)
    sine = _profile_lnl(np.column_stack([ones, np.cos(ang), np.sin(ang)]),
                        value, error)
    return float(2.0 * (sine - null) - 2.0 * np.log(time.size))


def _phase_bins(
        phase: np.ndarray, value: np.ndarray, error: np.ndarray,
        bins: int = 10
) -> Tuple[List[float], List[float], List[float]]:
    """Weighted means of `value` in `bins` tenths of the phase (3 points or
    more), their error the larger of the formal one and the scatter's"""
    edges = np.linspace(-0.5, 0.5, bins + 1)
    centres, means, errors = [], [], []
    for low, high in zip(edges[:-1], edges[1:]):
        inside = ((phase >= low) & (phase < high) & np.isfinite(value)
                  & np.isfinite(error))
        if inside.sum() >= 3:
            weight = 1.0 / error[inside] ** 2
            centres.append(0.5 * (low + high))
            means.append(np.sum(weight * value[inside]) / np.sum(weight))
            errors.append(max(1.0 / np.sqrt(np.sum(weight)),
                              np.std(value[inside]) / np.sqrt(inside.sum())))
    return centres, means, errors


def _bin_marks(axis: Any, centres: Sequence[float], means: Sequence[float],
               errors: Sequence[float],
               label: Optional[str] = None) -> None:
    axis.errorbar(centres, means, yerr=errors, fmt='s', ls='none', ms=4.0,
                mfc='white', mec=INK, mew=0.8, ecolor=INK, elinewidth=0.7,
                capsize=0, zorder=5, label=label)


def figure_phase(
        before: Dict, after: Dict, planets: Optional[Sequence[Any]],
        path: str, most: int = 4,
        residuals: Optional[Dict] = None) -> Optional[str]:
    """The velocities folded at each known planet's period, delivered and
    corrected side by side on one scale, every known planet fitted at once
    (keplerfit), as circular orbits and as full Keplerians: in each panel
    the other planets of the Keplerian fit taken out, this planet's two
    orbits drawn and, for a transiting planet with a published K, the orbit
    it implies; under it, the residuals to the whole Keplerian fit at this
    planet's phase.

    `residuals`, a dict, receives what the Keplerian fit leaves in each
    series, {label: dict(rms, typical, jitter)} in m/s (the rms of the
    residuals, the median error bar, the fit's jitter), for the caption
    (phase_residuals_words)."""
    known = [planet for planet in (planets or []) if isinstance(planet, dict)]
    if not known:
        return None
    periods = [float(planet['period']) for planet in known]
    runs = ((before, BEFORE), (after, AFTER))
    fits = [keplerfit.fit_planets(run['t'], run['v'], run['e'], periods)
            for run, _colour in runs]
    if any(fit is None for fit in fits):
        return None
    shown = known[:most]
    n_planets = len(shown)
    # constrained: each orbit and its residuals one block, close together,
    #   the blocks apart by their titles (tight_layout gives every row the
    #   same gap, the tallest title's)
    fig = plt.figure(figsize=(WIDTH, 3.0 * n_planets + 0.4),
                     layout='constrained')
    outer = fig.add_gridspec(n_planets, 2)
    phases = np.linspace(-0.5, 0.5, 400)
    pairs = []
    for index, planet in enumerate(shown):
        main_row, resid_row = [], []
        for col in range(2):
            inner = outer[index, col].subgridspec(2, 1,
                                                  height_ratios=[3.0, 1.0])
            main = fig.add_subplot(inner[0],
                                   sharey=main_row[0] if col else None)
            resid = fig.add_subplot(inner[1], sharex=main,
                                    sharey=resid_row[0] if col else None)
            main_row.append(main)
            resid_row.append(resid)
            pairs.append((main, resid))
        panels = []
        for (run, colour), fit in zip(runs, fits):
            circular_fit, keplerian_fit = fit['circular'], fit['keplerian']
            time = np.asarray(run['t'], float)
            velocity = np.asarray(run['v'], float)
            velocity = velocity - np.nanmedian(velocity)
            phase = phase_of(time, planet)
            # this planet alone: the others, the offset and the line of the
            #   Keplerian fit taken out
            folded = velocity - keplerian_fit.others(index, time)
            o_c = velocity - keplerian_fit.model(time)
            panels.append((run, colour, fit, phase, folded, o_c))
        # the bulk, not the few exposures far off it: a planet of a few m/s
        #   disappears on an axis stretched to the outliers
        lim = _limits(*[folded for *_rest, folded, _other in panels],
                      percentile=97.0)
        rlim = _limits(*[other for *_rest, other in panels], percentile=97.0)
        zero = planet.get('t0')
        for col, (run, colour, fit, phase, folded, o_c) in enumerate(panels):
            circular_fit, keplerian_fit = fit['circular'], fit['keplerian']
            main, resid = main_row[col], resid_row[col]
            t_zero = ((zero - 2400000.0) if zero
                     else float(np.nanmin(run['t'])))
            times = t_zero + phases * planet['period']
            _points(main, phase, folded, run['e'], colour, 'exposures',
                    size=2.6, alpha=0.45)
            _bin_marks(main, *_phase_bins(phase, folded, run['e']),
                       label='phase bins, weighted mean')
            circular_planet = circular_fit.planets[index]
            keplerian_planet = keplerian_fit.planets[index]
            main.plot(phases, circular_fit.planet(index, times),
                      color=colour, lw=1.6, zorder=6, label='circular')
            main.plot(phases, keplerian_fit.planet(index, times), color=INK,
                      lw=1.0, ls='-.', zorder=7, label='Keplerian')
            if planet.get('k') and zero:
                # circular and transiting: v = -K sin(2 pi phase)
                main.plot(phases, -planet['k'] * np.sin(2 * np.pi * phases),
                          color=MUTED, lw=1.0, ls='--', zorder=4,
                          label=f"published K = {planet['k']:.2f} m/s")
            main.axhline(0, color=MUTED, lw=0.6)
            main.set_ylim(*lim)
            main.set_xlim(-0.5, 0.5)
            angle = ('' if not (keplerian_planet['e_err'] > 0
                                and keplerian_planet['e']
                                > 2 * keplerian_planet['e_err'])
                     else ", $\\omega$ ="
                          f" {keplerian_planet['omega']:.0f} $\\pm$"
                          f" {keplerian_planet['omega_err']:.0f}$^\\circ$")
            ecc = (f"e = {keplerian_planet['e']:.2f} (at its bound)"
                   if keplerian_planet.get('at_bound')
                   else f"e = {keplerian_planet['e']:.2f} $\\pm$"
                        f" {keplerian_planet['e_err']:.2f}")
            # each fit's K and e; their Delta BIC in a table of their own
            #   (bic_table): short titles, short gaps
            main.set_title(
                f"{run['label']}\ncircular: K ="
                f" {circular_planet['k']:.2f} $\\pm$"
                f" {circular_planet['k_err']:.2f} m/s\n"
                f"Keplerian: K = {keplerian_planet['k']:.2f} $\\pm$"
                f" {keplerian_planet['k_err']:.2f} m/s\n    {ecc}{angle}",
                fontsize=6.5, color=INK, loc='left')
            if index == 0 and col == 0:
                legend_from = main
            main.tick_params(labelbottom=False)
            _style(main)
            # what the Keplerian fit of every planet leaves: the rms beside
            #   the median error bar, what the noise alone would leave, and
            #   the fit's jitter. One set per series, the same at every
            #   planet's phase, so in the caption (residuals) rather than in
            #   each panel, where it ran into the gap between the columns
            #   and off the figure on the right
            if residuals is not None and index == 0:
                ok = np.isfinite(o_c)
                residuals[run['label']] = dict(
                    rms=float(np.sqrt(np.mean(o_c[ok] ** 2)))
                    if ok.any() else np.nan,
                    typical=float(np.nanmedian(np.asarray(run['e'])[ok]))
                    if ok.any() else np.nan,
                    jitter=float(keplerian_fit.jitter))
            _points(resid, phase, o_c, run['e'], colour, None, size=2.0,
                    alpha=0.45)
            _bin_marks(resid, *_phase_bins(phase, o_c, run['e']))
            resid.axhline(0, color=MUTED, lw=0.6)
            resid.set_ylim(*rlim)
            _style(resid)
        period_text = (f"{planet['period']:.6f}" if planet['period'] < 100
                       else f"{planet['period']:.3f}")
        main_row[0].set_ylabel(
            f"{planet['name']}\nP = {period_text} d\nvelocity (m/s)",
            fontsize=7.5, color=PLANET)
        resid_row[0].set_ylabel('O $-$ C\n(m/s)', fontsize=7, color=INK)
        for col in (0, 1):
            if index == n_planets - 1:
                resid_row[col].set_xlabel(
                    'phase{}'.format(
                        ' (0 = transit)'
                        if all(planet.get('t0') for planet in shown)
                        else ''), fontsize=8, color=INK)
            else:
                resid_row[col].tick_params(labelbottom=False)
    # one legend for the figure, under it: in a panel it hid the points
    handles, labels = legend_from.get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=len(labels),
               fontsize=6.3, frameon=False)
    fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
    # the layout made once, then held: _named moves every axis down
    fig.canvas.draw()
    # what the second column's tick labels need left of it, as drawn
    renderer = fig.canvas.get_renderer()
    room = 0.0
    for pair_index in range(1, len(pairs), 2):
        for axis in pairs[pair_index]:
            ticks = [label.get_window_extent(renderer)
                     for label in axis.get_yticklabels()
                     if label.get_visible() and label.get_text()]
            if ticks:
                room = max(room, (axis.get_window_extent(renderer).x0
                                  - min(box.x0 for box in ticks))
                           / fig.bbox.width)
    fig.set_layout_engine('none')
    # an orbit and its residuals touch: each residual panel grows up to
    #   the bottom of its orbit's (the layout leaves a pad between them)
    for main, resid in pairs:
        top = main.get_position().y0
        box = resid.get_position()
        resid.set_position([box.x0, box.y0, box.width, top - box.y0])
    # delivered and corrected as wide as each other, and every planet's
    #   panels under the last one's: the layout takes the first column's y
    #   labels (planet, period, velocity, O - C) out of that column, so the
    #   delivered panels came out narrower than the corrected ones, and by
    #   how much depended on each planet's label. One left edge for all (the
    #   widest labels'), one right edge, and between the columns the room
    #   the second one's tick labels need and a little more; never more
    #   than the layout gave
    lefts = [pairs[col][0].get_position()
             for col in range(0, len(pairs), 2)]
    rights = [pairs[col][0].get_position()
              for col in range(1, len(pairs), 2)]
    x0 = max(box.x0 for box in lefts)
    x1 = min(box.x1 for box in rights)
    gap = min(max(right.x0 - left.x1 for left, right in zip(lefts, rights)),
             room + 0.025)
    width = (x1 - x0 - gap) / 2.0
    for col, (main, resid) in enumerate(pairs):
        start = x0 if col % 2 == 0 else x0 + width + gap
        for axis in (main, resid):
            box = axis.get_position()
            axis.set_position([start, box.y0, width, box.height])
    return _save(fig, path, before.get('star'))


def phase_residuals_words(residuals: Optional[Dict],
                          labels: Sequence[str]) -> str:
    """The caption's account of what the Keplerian fit leaves in each series
    (figure_phase's `residuals`), in the order of `labels`; the general
    words when a series has none."""
    got = [(residuals or {}).get(label) for label in labels]
    if not got or not all(got):
        return "their rms beside the median error bar and the fit's jitter"

    def both(key: str) -> str:
        return ' and '.join(f'{item[key]:.2f}' for item in got)
    msg = ('their rms {0}, beside median error bars of {1} m/s and a fitted'
           ' jitter of {2} m/s')
    rmslist = ['{0:.2f} m/s {1}'.format(item['rms'], tex(label))
               for item, label in zip(got, labels)]
    margs = [' and '.join(rmslist), both('typical'), both('jitter')]
    return msg.format(*margs)


def planet_posteriors(before: Dict, after: Dict,
                      planets: Optional[Sequence[Any]]) -> Optional[Dict]:
    """{series label: keplerfit.posteriors} of both series, the circular
    and the Keplerian MCMC of every known planet; None without known
    planets, or when a series has too few points for them"""
    known = [planet for planet in (planets or []) if isinstance(planet, dict)]
    if not known:
        return None
    periods = [float(planet['period']) for planet in known]
    out = {}
    for run in (before, after):
        post = keplerfit.posteriors(run['t'], run['v'], run['e'], periods)
        if post is None:
            return None
        out[run['label']] = post
    return out


def posterior_span(
        samples: Sequence[np.ndarray], truth: Optional[float] = None,
        low: Optional[float] = None, high: Optional[float] = None,
        pad: float = 0.05) -> Tuple[float, float]:
    """The range an axis of posteriors shows: from the 1st to the 99th
    percentile of all of them and the injected value (`truth`), `pad` of
    that span added on either side, kept within [low, high]"""
    span_low = min(float(np.percentile(sample, 1)) for sample in samples)
    span_high = max(float(np.percentile(sample, 99)) for sample in samples)
    if truth is not None and np.isfinite(truth):
        span_low = min(span_low, float(truth))
        span_high = max(span_high, float(truth))
    margin = (pad * (span_high - span_low) if span_high > span_low
             else max(pad * abs(span_high), 1e-3))
    span_low, span_high = span_low - margin, span_high + margin
    if low is not None:
        span_low = max(span_low, low)
    if high is not None:
        span_high = min(span_high, high)
    return span_low, span_high


def figure_mcmc(
        posts: Optional[Dict], planets: Optional[Sequence[Any]],
        before: Dict, after: Dict, path: str,
        most: int = 4) -> Optional[str]:
    """The posteriors of the planets' fits, one row a planet: K of both
    MCMCs (circular dashed, Keplerian solid), e and omega of the
    Keplerian one, delivered and corrected in their colours; K's and e's
    axes over the posteriors (posterior_span), so that a large K is not
    a spike at the end of an axis from 0"""
    known = [planet for planet in (planets or []) if isinstance(planet, dict)]
    if not posts or not known:
        return None
    shown = known[:most]
    fig, axes = plt.subplots(len(shown), 3, figsize=(WIDTH, 1.9 * len(shown)
                                                     + 0.7), squeeze=False)
    for planet_index, planet in enumerate(shown):
        ax_k, ax_e, ax_w = axes[planet_index]
        injected = planet.get('injected') or {}
        # K's axis: the four posteriors' 1st to 99th percentiles and the
        #   injected K, 5% beyond, but a posterior whose 99th percentile is
        #   over three times the next widest's left out of the span (a
        #   Keplerian fit of a few outlying points reaches hundreds of m/s
        #   and would flatten the others); what lies beyond is said
        curves = [(run, colour, scenario, style,
                   posts[run['label']][scenario]['samples']
                   [f'K_{planet_index}'])
                  for run, colour in ((before, BEFORE), (after, AFTER))
                  for scenario, style in (('circular', '--'),
                                          ('keplerian', '-'))]
        tops = sorted(float(np.percentile(k_samples, 99))
                      for *_rest, k_samples in curves)
        wide = 3.0 * tops[-2] if len(tops) > 1 and tops[-2] > 0 else np.inf
        k_lo, k_hi = posterior_span(
            [k_samples for *_rest, k_samples in curves
             if np.percentile(k_samples, 99) <= wide],
            injected.get('k'), low=0.0)
        beyond = []
        for run, colour, scenario, style, k_samples in curves:
            ax_k.hist(k_samples, bins=60, range=(k_lo, k_hi),
                      histtype='step', color=colour, ls=style, lw=1.1,
                      density=True,
                      label="{}, {}".format(run['label'], scenario.replace(
                          'keplerian', 'Keplerian')))
            if not k_lo <= np.median(k_samples) <= k_hi:
                beyond.append(
                    "{}, {}: K = {:.0f} m/s".format(
                        run['label'],
                        scenario.replace('keplerian', 'Keplerian'),
                        np.median(k_samples)))
        # an injected signal: the K (and e) it was given, dotted
        if planet.get('injected'):
            ax_k.axvline(planet['injected']['k'], color=INK, ls=':', lw=1.0,
                         label='injected')
        if beyond:
            ax_k.text(0.98, 0.95, 'off the axis:\n' + '\n'.join(beyond),
                      transform=ax_k.transAxes, ha='right', va='top',
                      fontsize=5.8, color=INK)
        ax_k.set_xlim(k_lo, k_hi)
        # e's axis: the same, within 0 and E_MAX
        e_lo, e_hi = posterior_span(
            [posts[run['label']]['keplerian']['samples']
             [f'e_{planet_index}']
             for run in (before, after)], injected.get('e'), low=0.0,
            high=keplerfit.E_MAX)
        for run, colour in ((before, BEFORE), (after, AFTER)):
            post = posts[run['label']]
            kep = post['keplerian']['samples']
            ax_e.hist(kep[f'e_{planet_index}'], bins=60,
                      range=(e_lo, e_hi), histtype='step', color=colour,
                      lw=1.1, density=True)
            ax_w.hist(kep[f'omega_{planet_index}'], bins=60,
                      histtype='step', color=colour, lw=1.1, density=True)
        ax_e.set_xlim(e_lo, e_hi)
        if planet.get('injected'):
            ax_e.axvline(planet['injected']['e'], color=INK, ls=':', lw=1.0)
            if planet['injected']['e'] > 0:
                ax_w.axvline((planet['injected']['omega'] + 180.0) % 360.0
                             - 180.0, color=INK, ls=':', lw=1.0)
        for axis, label in ((ax_k, 'K (m/s)'), (ax_e, 'e (Keplerian)'),
                          (ax_w, '$\\omega$ (deg, Keplerian)')):
            axis.set_xlabel(label, fontsize=7.5, color=INK)
            axis.set_yticks([])
            _style(axis)
        period_text = (f"{planet['period']:.6f}" if planet['period'] < 100
                       else f"{planet['period']:.3f}")
        ax_k.set_ylabel(f"{planet['name']}\nP = {period_text} d",
                        fontsize=7.5, color=PLANET)
    # every row's labels once (an injected K is marked on its own row)
    legend = {}
    for row in axes:
        for handle, label in zip(*row[0].get_legend_handles_labels()):
            legend.setdefault(label, handle)
    fig.legend(list(legend.values()), list(legend), loc='lower center',
               ncol=5, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    return _save(fig, path, before.get('star'))


#: the most parameters a corner of the posteriors shows: the phases
#:    (lambda) go first, then the planets beyond
CORNER_MAX = 12


def corner_parameters(posts: Dict, planets: Optional[Sequence[Any]],
                      scenario: str) -> List[Tuple[str, str]]:
    """[(key, label)] of a corner of `scenario`'s posteriors: each planet's
    K, e, omega (Keplerian) and lambda, then the offset, the slope and the
    jitter; past CORNER_MAX, without the lambdas, then the last planets"""
    known = [planet for planet in (planets or []) if isinstance(planet, dict)]
    common = set.intersection(*[set(post[scenario]['samples'])
                                for post in posts.values()])

    def build(with_lambda: bool,
             n_planets: int) -> List[Tuple[str, str]]:
        out = []
        for planet_index, planet in enumerate(known[:n_planets]):
            letter = str(planet.get('short') or planet_index)
            for key, label in (('K_{}', 'K$_{{{}}}$ (m/s)'),
                               ('e_{}', 'e$_{{{}}}$'),
                               ('omega_{}', '$\\omega_{{{}}}$ (deg)'),
                               ('lam_{}', '$\\lambda_{{{}}}$ (deg)')):
                if key.startswith('lam') and not with_lambda:
                    continue
                if key.format(planet_index) in common:
                    out.append((key.format(planet_index),
                               label.format(letter)))
        out += [(key, label) for key, label in (
            ('offset', 'offset (m/s)'), ('slope', 'slope (m/s/yr)'),
            ('jitter', 'jitter (m/s)')) if key in common]
        return out

    chosen = build(True, len(known))
    if len(chosen) > CORNER_MAX:
        chosen = build(False, len(known))
    dim_known = len(known)
    while len(chosen) > CORNER_MAX and dim_known > 1:
        dim_known -= 1
        chosen = build(False, dim_known)
    return chosen


def _levels(hist: np.ndarray,
           fractions: Tuple[float, ...] = (0.865, 0.393)
           ) -> Optional[np.ndarray]:
    """The densities above which these fractions of a 2D histogram lie,
    increasing (2 sigma, then 1 sigma of a 2D Gaussian)"""
    flat = np.sort(hist.ravel())[::-1]
    cum = np.cumsum(flat)
    if not cum.size or cum[-1] <= 0:
        return None
    cum /= cum[-1]
    levels = [flat[min(np.searchsorted(cum, fraction), flat.size - 1)]
              for fraction in fractions]
    levels = np.unique(levels)
    return (levels if levels.size == len(fractions) and levels[0] > 0
           else None)


def corner_truths(posts: Dict, planets: Optional[Sequence[Any]],
                  scenario: str, label: str) -> Dict[str, float]:
    """{parameter: value} an injection test gave the parameters of a
    corner of `scenario`'s posteriors (lbl.science.injection): each injected
    signal's K, e, omega and lambda (the mean longitude M + omega at the fit's
    reference time), the angles on the branch of the series `label`'s
    samples; {} without an injected signal"""
    from lbl.science import injection
    known = [planet for planet in (planets or []) if isinstance(planet, dict)]
    post = posts[label]
    samples = post[scenario]['samples']
    t_ref = float(post['fits']['circular'].t_ref) + 2400000.0
    out = {}
    for planet_index, planet in enumerate(known):
        signal = planet.get('injected')
        if not signal:
            continue
        values = {f'K_{planet_index}': signal['k'],
                  f'e_{planet_index}': signal['e'],
                  f'omega_{planet_index}': signal['omega'],
                  f'lam_{planet_index}':
                      injection.mean_longitude(signal, t_ref)}
        for key, value in values.items():
            if key not in samples:
                continue
            if key.startswith(('omega_', 'lam_')):
                centre = np.degrees(np.angle(np.mean(np.exp(
                    1j * np.radians(samples[key])))))
                value = (value - centre + 180.0) % 360.0 - 180.0 + centre
            out[key] = float(value)
    return out


def figure_posterior_corner(
        posts: Optional[Dict], planets: Optional[Sequence[Any]],
        before: Dict, after: Dict, scenario: str,
        path: str) -> Optional[str]:
    """The covariances of one fit's posteriors (`scenario`, circular or
    keplerian): every pair of parameters, delivered and corrected in their
    colours, contours holding 39% and 86% of the samples (1 and 2 sigma of
    a 2D Gaussian) and each series' correlation coefficient; on the
    diagonal, each parameter's posterior"""
    from scipy.ndimage import gaussian_filter
    if not posts:
        return None
    chosen = corner_parameters(posts, planets, scenario)
    if len(chosen) < 2:
        return None
    runs = [(run, colour, posts[run['label']][scenario]['samples'])
            for run, colour in ((before, BEFORE), (after, AFTER))]
    # AN INJECTION TEST: the values the signals were given, a point where
    #   both parameters of a panel have one, a dotted line where one has
    truths = corner_truths(posts, planets, scenario, before['label'])
    # each axis over both series' central 98%, and the injected value
    ranges = {}
    for key, _label in chosen:
        low = min(np.percentile(samples[key], 1)
                 for *_run, samples in runs)
        high = max(np.percentile(samples[key], 99)
                  for *_run, samples in runs)
        if key in truths:
            low, high = min(low, truths[key]), max(high, truths[key])
        pad = 0.05 * (high - low) if high > low else 1.0
        ranges[key] = (low - pad, high + pad)
    dim_n = len(chosen)
    size = WIDTH
    fig, axes = plt.subplots(dim_n, dim_n, figsize=(size, size + 0.3),
                             squeeze=False)
    for row, (key_y, label_y) in enumerate(chosen):
        for col, (key_x, label_x) in enumerate(chosen):
            axis = axes[row, col]
            if col > row:
                axis.set_axis_off()
                continue
            for run, colour, samples in runs:
                samples_x = samples[key_x]
                if col == row:
                    axis.hist(samples_x, bins=40, range=ranges[key_x],
                            histtype='step', color=colour, lw=1.0,
                            density=True)
                    continue
                samples_y = samples[key_y]
                hist, edges_x, edges_y = np.histogram2d(
                    samples_x, samples_y, bins=30,
                    range=[ranges[key_x], ranges[key_y]])
                hist = gaussian_filter(hist, 1.0)
                levels = _levels(hist)
                if levels is not None:
                    axis.contour(0.5 * (edges_x[1:] + edges_x[:-1]),
                               0.5 * (edges_y[1:] + edges_y[:-1]), hist.T,
                               levels=levels, colors=colour,
                               linewidths=[0.6, 1.0])
            if col == row and key_x in truths:
                axis.axvline(truths[key_x], color=INK, ls=':', lw=0.9,
                           zorder=6)
            elif col < row and key_x in truths and key_y in truths:
                axis.plot(truths[key_x], truths[key_y], marker='*', ms=6.5,
                        color=INK, markeredgecolor='white',
                        markeredgewidth=0.4, ls='none', zorder=9)
            elif col < row and key_x in truths:
                axis.axvline(truths[key_x], color=INK, ls=':', lw=0.6,
                           zorder=6)
            elif col < row and key_y in truths:
                axis.axhline(truths[key_y], color=INK, ls=':', lw=0.6,
                           zorder=6)
            if col < row:
                # each series' correlation, its colour, top left
                for run_it, (run, colour, samples) in enumerate(runs):
                    correlation = np.corrcoef(samples[key_x],
                                              samples[key_y])[0, 1]
                    axis.text(0.03 + 0.48 * run_it, 0.97,
                            f'{correlation:+.2f}',
                            transform=axis.transAxes, ha='left', va='top',
                            fontsize=4.8, color=colour, zorder=8,
                            bbox=dict(facecolor='white', edgecolor='none',
                                      alpha=0.75, pad=0.3))
                axis.set_ylim(*ranges[key_y])
            axis.set_xlim(*ranges[key_x])
            if col == row:
                axis.set_yticks([])
            axis.tick_params(labelsize=4.5, length=2, pad=1)
            axis.xaxis.set_major_locator(MaxNLocator(3))
            if col != row:
                axis.yaxis.set_major_locator(MaxNLocator(3))
            for tick in axis.get_xticklabels():
                tick.set_rotation(45)
            if row < dim_n - 1:
                axis.set_xticklabels([])
            else:
                axis.set_xlabel(label_x, fontsize=5.5, color=INK,
                               labelpad=1)
            if col == 0 and row > 0:
                axis.set_ylabel(label_y, fontsize=5.5, color=INK,
                               labelpad=1)
            elif col != row:
                axis.set_yticklabels([])
            _style(axis)
    handles = [plt.Line2D([], [], color=colour, lw=1.2)
               for _run, colour, _samples in runs]
    labels = ['{}, {} fit'.format(run['label'], scenario.replace(
        'keplerian', 'Keplerian')) for run, _colour, _samples in runs]
    if truths:
        handles.append(plt.Line2D([], [], color=INK, marker='*', ms=6.5,
                                  ls=':', lw=0.9))
        labels.append('injected')
    fig.legend(handles, labels, loc='upper right', fontsize=7,
               frameon=False)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.08, top=0.96,
                        wspace=0.08, hspace=0.08)
    return _save(fig, path, before.get('star'))


def bic_table(posts: Optional[Dict], planets: Optional[Sequence[Any]],
              before: Dict, after: Dict, name: str) -> str:
    """The Delta BIC of the planet fits of figure 7, both series: each fit
    against no planet, the Keplerian against the circular, each planet in
    each fit, each planet's eccentricity (keplerfit.fit_planets, as
    planet_posteriors kept them)"""
    known = [planet for planet in (planets or []) if isinstance(planet, dict)]
    if not posts or not known:
        return ''
    fits = [posts[run['label']]['fits'] for run in (before, after)]

    def cell(value: Optional[float], what: str) -> str:
        if value is None or not np.isfinite(value):
            return 'n/a'
        return '{} ({})'.format(tex(f'{value:+.1f}'),
                                bervbias.bic_words(value, what))

    rows = [
        'circular fit, against no planet & {} & {} \\\\'.format(*(
            cell(fit['fit_bic']['circular'], 'orbit') for fit in fits)),
        'Keplerian fit, against no planet & {} & {} \\\\'.format(*(
            cell(fit['fit_bic']['keplerian'], 'orbit') for fit in fits)),
        'Keplerian fit, against the circular one & {} & {} \\\\'.format(*(
            cell(fit['fit_bic']['keplerian'] - fit['fit_bic']['circular'],
                 'eccentric orbit') for fit in fits)),
        '\\midrule']
    for planet_index, planet in enumerate(known):
        letter = tex(str(planet.get('short') or planet['name']))
        rows += [
            '{} in the circular fit & {} & {} \\\\'.format(*(
                (letter,) + tuple(
                    cell(fit['planet_bic'][planet_index], 'planet')
                    for fit in fits))),
            '{} in the Keplerian fit & {} & {} \\\\'.format(*(
                (letter,) + tuple(
                    cell(fit['kep_planet_bic'][planet_index], 'planet')
                    for fit in fits))),
            'eccentricity of {} & {} & {} \\\\'.format(*((letter,) + tuple(
                cell(fit['ecc_bic'][planet_index], 'eccentric orbit')
                for fit in fits)))]
    return (
        f'\\subsubsection*{{{name}: the evidence of the planet fits}}\n'
        '$\\Delta$BIC = BIC(the simpler model) $-$ BIC(the richer one),'
        ' every model with an offset, the straight line of figure 7 and'
        ' a free jitter, positive when the data prefer the richer'
        ' (above 2, 6 and 10: positive, strong, very strong evidence,'
        " Kass and Raftery's scale). A fit against no planet: the"
        ' offset, the line and the jitter alone; a planet in a fit: the'
        ' same fit without it; an eccentricity: the Keplerian fit with'
        ' that planet circular.\n\n'
        '\\begin{longtable}{l c c}\n\\toprule\n$\\Delta$BIC &'
        f" {tex(before['label'])} & {tex(after['label'])}"
        ' \\\\\n\\midrule\n\\endhead\n'
        f"{chr(10).join(rows)}"
        '\n\\bottomrule\n\\end{longtable}\n')


def _posterior(quantiles: Sequence[float], digits: int) -> str:
    """$m^{+u}_{-l}$ of (median, 16th, 84th percentiles)"""
    mid, low, high = quantiles
    return (f'${mid:.{digits}f}^{{+{high - mid:.{digits}f}}}'
           f'_{{-{mid - low:.{digits}f}}}$')


def mcmc_table(posts: Optional[Dict], planets: Optional[Sequence[Any]],
               before: Dict, after: Dict, name: str) -> str:
    """Every parameter of both MCMCs of both series: median and the 16th
    and 84th percentiles"""
    known = [planet for planet in (planets or []) if isinstance(planet, dict)]
    if not posts or not known:
        return ''
    runs = [(run['label'], posts[run['label']]) for run in (before, after)]
    columns = [(label, post[scenario]) for label, post in runs
               for scenario in ('circular', 'keplerian')]
    head = ' & '.join('{}, {}'.format(tex(label), scenario)
                      for label, post in runs
                      for scenario in ('circular', 'Keplerian'))
    rows = []
    for planet_index, planet in enumerate(known):
        letter = tex(str(planet.get('short') or planet['name']))
        for key, label, digits in (
                (f'K_{planet_index}', f'K ({letter}, m/s)', 2),
                (f'e_{planet_index}', f'e ({letter})', 3),
                (f'omega_{planet_index}',
                 f'$\\omega$ ({letter}, deg)', 0),
                (f'lam_{planet_index}',
                 f'$\\lambda$ ({letter}, deg)', 0)):
            cells = [_posterior(post['quantiles'][key], digits)
                     if key in post['quantiles'] else '0 (fixed)'
                     if key.startswith('e_') else 'n/a'
                     for _label, post in columns]
            rows.append('{} & {} \\\\'.format(label, ' & '.join(cells)))
        rows.append('\\midrule')
    for key, label, digits in (('offset', 'offset (m/s)', 2),
                               ('slope', 'slope (m/s/yr)', 2),
                               ('jitter', 'jitter (m/s)', 2)):
        if not any(key in post['quantiles'] for _label, post in columns):
            continue
        rows.append('{} & {} \\\\'.format(label, ' & '.join(
            _posterior(post['quantiles'][key], digits)
            if key in post['quantiles'] else 'n/a'
            for _label, post in columns)))
    rows.append('acceptance & {} \\\\'.format(' & '.join(
        f'{post["acceptance"]:.2f}' for _label, post in columns)))
    first = columns[0][1]
    return (
        f"\\subsubsection*{{{name}: the planets' fits by MCMC}}\n"
        'Median and 16th to 84th percentiles of each parameter of the'
        ' two fits of figure 7, circular and Keplerian, each sampled'
        ' on its own (an affine-invariant ensemble, twice as many'
        f' walkers as parameters and at least {keplerfit.MIN_WALKERS},'
        f' {first["steps"]} steps, the first {first["burn"]}'
        ' dropped), from'
        ' its maximum likelihood. Each planet as $\\sqrt{K}\\cos'
        '\\lambda$, $\\sqrt{K}\\sin\\lambda$ and, Keplerian,'
        ' $\\sqrt{e}\\cos\\omega$, $\\sqrt{e}\\sin\\omega$ (priors uniform'
        ' in $K$, $\\lambda$, $e$ and $\\omega$; $\\lambda$ the mean'
        ' longitude at the middle of the campaign), with the Gaussian of'
        f' width {keplerfit.E_SIGMA:.1f} on $e\\cos\\omega$ and'
        ' $e\\sin\\omega$; the periods'
        ' held at the published ones, the jitter log-uniform.\n\n'
        f"\\begin{{longtable}}{{l c c c c}}\n\\toprule\nparameter & {head}"
        ' \\\\\n'
        f"\\midrule\n\\endhead\n{chr(10).join(rows)}"
        '\n\\bottomrule\n\\end{longtable}\n')


def injection_section(
        posts: Optional[Dict], planets: Optional[Sequence[Any]],
        before: Dict, after: Dict, name: str,
        figures: Optional[str] = None) -> str:
    """An injection test's account (lbl.science.injection): the signals
    added to the BERV, and what the MCMC of the planets' fits recovered of
    each in the delivered and the corrected velocities: K, its difference
    to the injected one (in m/s and in units of its posterior's width), the
    phase's, and K corrected over K delivered. "" for a star of no
    injection test."""
    from lbl.science import injection
    known = [planet for planet in (planets or []) if isinstance(planet, dict)]
    found = [planet['injected'] for planet in known if planet.get('injected')]
    if not found:
        return ''
    first = next(index for index, planet in enumerate(known)
                if planet.get('injected'))
    # in the contents, so that the run's result is found in a long report
    triangles = (
        ' The triangles of the posteriors, figures'
        f' \\ref{{fig:{figures}-corner-circular}} (circular) and'
        f' \\ref{{fig:{figures}-corner-keplerian}} (Keplerian), mark the'
        ' injected values with a star.'
        if figures and posts else '')
    tail = (
        "Each is fitted with the star's other planets, at its"
        " injected period, by the MCMC of the planets' fits below"
        ' (circular for a circular signal, Keplerian otherwise).'
        ' $\\Delta K$ is the recovered $K$ less the injected one,'
        " also in units of the posterior's half 16--84 width"
        ' ($\\sigma$); $\\Delta\\lambda$ the recovered mean longitude'
        ' less the injected one at the middle of the campaign. A'
        ' correction that leaves the signal alone keeps $K$:'
        " corrected over delivered near 1. The star's own velocity"
        ' at the same period, if it has one, is in the recovered'
        f' $K$ too.{triangles}\n')
    parts = [
        f'\\subsubsection*{{{name}: the injection test}}\n'
        f'\\addcontentsline{{toc}}{{subsection}}{{{name}: the injection'
        ' test}\n',
        f'The spectra of {name} carry'
        f" {len(found) if len(found) > 1 else 'one'} injected Keplerian"
        f" signal{'s' if len(found) > 1 else ''},"
        " added to their BERV (relativistically, at each spectrum's"
        " BJD): in the frame LBL and PCA2D take for the star's, its"
        f" lines follow {'them' if len(found) > 1 else 'it'}, and the"
        ' telluric lines stay where they'
        f' are. {tex(injection.describe(found))} (phases at BJD'
        f' {injection.EPOCH:.1f}, from the inferior'
        f' conjunction). {tail}']
    if not posts:
        parts.append(
            "\n\\watch{No MCMC of the planets' fits: too few"
            f" exposures for {len(known)} planet"
            f"{'' if len(known) == 1 else 's'} at once.}}\n")
        return ''.join(parts)
    rows = []
    found_rows = {run['label']: injection.recovery(posts[run['label']],
                                                    found, first)
                  for run in (before, after)}
    for signal_index, signal in enumerate(found):
        letter = tex(str(known[first + signal_index].get('short')))
        for run in (before, after):
            row = found_rows[run['label']][signal_index]
            rows.append(
                "{} & {} & {:.2f} & {} & {} & {:+.1f} & {}{} \\\\".format(
                    letter, tex(run['label']), signal['k'],
                    _posterior(row['k'], 2), _posterior(row['dk'], 2),
                    row['sigma'], _posterior(row['dlam'], 0),
                    (' & e = {}'.format(_posterior(row['e'], 3)))
                    if 'e' in row else ' & '))
        scenario = found_rows[after['label']][signal_index]['scenario']
        rows.append(
            '{} & corrected / delivered & & {} & & & & \\\\'.format(
                letter, _posterior(injection.ratio(
                    posts[after['label']], posts[before['label']],
                    first + signal_index, scenario), 3)))
        rows.append('\\midrule')
    rows = rows[:-1]
    parts.append(
        '\n\\begin{longtable}{l l r c c r c l}\n\\toprule\n'
        'signal & velocities & $K$ injected & $K$ recovered &'
        ' $\\Delta K$ (m/s) & $\\Delta K/\\sigma$ &'
        ' $\\Delta\\lambda$ (deg) & $e$ \\\\\n\\midrule\n'
        '\\endhead\n'
        f"{chr(10).join(rows)}\n\\bottomrule\n\\end{{longtable}}\n")
    return ''.join(parts)


def figure_periodograms(before: Dict, after: Dict,
                        planets: Optional[Sequence[Any]],
                        path: str) -> Optional[str]:
    lines = planet_lines(planets)
    # down to the shortest known period, which may be under a day (an
    # ultra-short-period planet); periodogram makes the grid finer to match
    pmin = min([1.1] + [0.8 * period for _label, period in lines])
    rows = [('velocity', 'v', 'e')]
    if before.get('d2v') is not None and after.get('d2v') is not None:
        rows.append(('d2v', 'd2v', 'sd2v'))
    if before.get('dtemp') is not None and after.get('dtemp') is not None:
        rows.append((before['dtemp_name'], 'dtemp', 'sdtemp'))
    fig, axes = plt.subplots(len(rows), 1,
                             figsize=(WIDTH, 2.5 * len(rows) + 0.4),
                             sharex=True, squeeze=False)
    drawn = False
    for axis, (what, value, error) in zip(axes[:, 0], rows):
        found_both = []
        fap_levels = []
        for run, colour in ((before, BEFORE), (after, AFTER)):
            data, errors = run[value], run.get(error)
            if errors is None:
                errors = np.ones_like(data)
            keep = inliers(data) if value != 'v' else np.isfinite(data)
            found = periodogram(run['t'][keep], data[keep], errors[keep],
                                pmin=pmin)
            if not found:
                continue
            drawn = True
            periods, power, best, level, fap, levels = found
            fap_levels.append(levels)
            # see-through, both: the two series overlap nearly everywhere,
            # and at full ink the one drawn last hid the other
            axis.plot(periods, power, color=colour, lw=0.9, alpha=0.55,
                     label=f"{run['label']}: peak {best:.5g} d at"
                           f" {level:.2f}, FAP {fap:.2g}")
            found_both.append((periods, power, colour, run['label'], fap))
        # each curve's highest peak, where it is and how high, the higher
        # one's label above its marker and the other's below, so they part
        order = sorted(range(len(found_both)),
                       key=lambda pos: -np.nanmax(found_both[pos][1]))
        for rank, pos in enumerate(order):
            periods, power, colour, label, fap = found_both[pos]
            _mark_peak(axis, periods, power, colour, label, above=rank == 0,
                       fap=fap)
        # the power a peak needs for each false-alarm probability: the two
        # series share their dates, so their levels agree to a fraction of a
        # per cent, and the higher of the two is drawn once
        levels = (np.nanmax(np.vstack(fap_levels), axis=0) if fap_levels
                  else np.full(len(FAP_LEVELS), np.nan))
        ceiling = axis.get_ylim()[1]
        if np.isfinite(levels).any():
            ceiling = max(ceiling, 1.05 * float(np.nanmax(levels)))
        axis.set_ylim(0, ceiling * 1.12)
        for probability, power_level in zip(FAP_LEVELS, levels):
            if not np.isfinite(power_level):
                continue
            axis.axhline(power_level, color=MUTED, lw=0.7, ls=':', zorder=1)
            axis.annotate(f"FAP {FAP_NAMES[probability]}",
                         (1.0, power_level), xycoords=('axes fraction',
                                                       'data'),
                         xytext=(-2, 1), textcoords='offset points',
                         fontsize=6, color=MUTED, ha='right', va='bottom')
        top = axis.get_ylim()[1] if drawn else 1.0
        for label, period in lines:
            axis.axvline(period, color=PLANET, lw=1.1, zorder=0)
            axis.text(period, top, ' ' + label, fontsize=7, color=PLANET,
                     va='top', ha='left', fontweight='bold')
        axis.set_xscale('log')
        shown = ((np.nanmin([np.nanmin(found[0]) for found in found_both]),
                 np.nanmax([np.nanmax(found[0]) for found in found_both]))
                if found_both else (0, np.inf))
        for period, name in REFERENCE_PERIODS:
            if not shown[0] <= period <= shown[1]:
                continue
            axis.axvline(period, color=MUTED, lw=0.7, ls='--', zorder=0,
                        alpha=0.8)
            axis.text(period, top, name + ' ', fontsize=6, color=MUTED,
                     va='top', ha='right', rotation=90)
        axis.set_ylabel(f'{what} power', fontsize=8, color=INK)
        _legend(axis, fontsize=6.5, frameon=False, loc='lower left',
               bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2)
        _style(axis)
    if not drawn:
        plt.close(fig)
        return None
    axes[-1, 0].set_xlabel('period (d)', fontsize=8, color=INK)
    fig.tight_layout()
    return _save(fig, path, before.get('star'))


# ============================================================ the context ===
def find_tree(config: Dict, outdir: str,
             given: Optional[str] = None) -> str:
    """The LBL tree this run's rdb files are in, or None.

    lbl.directory when it is an absolute path. A relative one (`lbl` by
    default) is relative to wherever the run was started, which for the
    window is the configuration's folder: that one is read off the recorded
    command, then the working directory, then the output root. The first
    that holds an lblrdb folder wins.
    """
    if given:
        return os.path.abspath(given)
    chosen = str((config.get('lbl') or {}).get('directory') or 'lbl')
    if os.path.isabs(chosen):
        return chosen
    starts = []
    command = (config.get('provenance') or {}).get('command') or ''
    found = re.search(r'--config\s+(\S+)', command)
    if found:
        starts.append(os.path.dirname(os.path.abspath(found.group(1))))
    starts.append(os.getcwd())
    root = (config.get('output') or {}).get('directory')
    if root:
        starts.append(os.path.abspath(root))
    for start in starts:
        tree = os.path.join(start, chosen)
        if os.path.isdir(os.path.join(tree, 'lblrdb')):
            return tree
    return os.path.join(starts[0], chosen)


def stars_of(outdir: str, config: Dict) -> List[str]:
    """The stars a run corrected: one, or the members of a joint run."""
    parent = os.path.dirname(os.path.normpath(outdir))
    if os.path.basename(os.path.dirname(parent)) == 'joint':
        return os.path.basename(parent).split('+')
    return [str(config['input']['object'])]


def planets_of(outdir: str, config: Dict, star: str,
              joint: bool = False) -> List[float]:
    """The published periods of one star, from its OWN configuration.

    A joint run's configuration is its first member's, target included, so
    it answers for that member only: read for the others, it would give each
    of them the first member's planets. A member's own is its cube_config
    beside the run,
    else its `objects:` block in the configuration file the run was given.
    Nothing, rather than another star's periods, when neither says.
    """
    member = os.path.join(outdir, f'cube_config_{star}.yaml')
    if os.path.exists(member):
        with open(member, encoding='utf-8') as handle:
            target = (yaml.safe_load(handle) or {}).get('target') or {}
        return [float(period) for period in target.get('planets') or []]
    if not joint or str(star) == str(stars_first(config)):
        target = config.get('target') or {}
        return [float(period) for period in target.get('planets') or []]
    command = (config.get('provenance') or {}).get('command') or ''
    found = re.search(r'--config\s+(\S+)', command)
    if found and os.path.exists(found.group(1)):
        with open(found.group(1), encoding='utf-8') as handle:
            layered = yaml.safe_load(handle) or {}
        block = ((layered.get('objects') or {}).get(star) or {})
        target = block.get('target') or {}
        return [float(period) for period in target.get('planets') or []]
    return []


def known_planets(outdir: str, config: Dict, star: str, joint: bool,
                  facts: Optional[Dict],
                  folder: str) -> Tuple[List[Dict], Dict]:
    """(planets, status) of one star: the NASA Exoplanet Archive's confirmed
    planets and TESS objects of interest (archive.planets: candidates
    included, false positives left out), and any period its configuration
    gives that the archive does not.

    Each planet is a dictionary (name, short, period in days, t0 in BJD or
    None, k in m/s or None, source), shortest period first. The archive's
    answer is kept beside the report, and used again when the archive cannot
    be reached; `status` says which it was.
    """
    from . import archive

    kept = os.path.join(folder, f'planets_{slug(star)}.json')
    got = archive.planets(facts or {}, folder=star)
    if got.get('ok') and not got.get('stale'):
        with open(kept, 'w', encoding='utf-8') as handle:
            json.dump(got, handle, indent=1)
    elif not got.get('planets') and os.path.exists(kept):
        with open(kept, encoding='utf-8') as handle:
            got = dict(json.load(handle), stale=True)
    planets = [dict(planet) for planet in got.get('planets') or []]
    for period in planets_of(outdir, config, star, joint):
        if not any(abs(planet['period'] - period)
                   < archive.SAME_PERIOD * period for planet in planets):
            planets.append({'name': f'{period:.6g} d',
                            'short': f'{period:.4g} d', 'period': period,
                            't0': None, 'k': None,
                            'source': 'configuration'})
    planets.sort(key=lambda planet: planet['period'])
    return planets, got


def injected_planets(tree: Optional[str], star: str) -> List[Dict]:
    """The Keplerian signals of an injection test (lbl.science.injection),
    as planets of the report: their name, period, conjunction (t0, BJD) and
    injected K, and the signal itself (`injected`). [] for a star of no
    injection test, or without LBL's tree."""
    from lbl.science import injection
    if not tree:
        return []
    found = injection.read(os.path.join(tree, 'science', str(star))) or []
    return [{'name': f'injected {index + 1}',
             'short': f'inj{index + 1}',
             'period': float(signal['period']),
             't0': injection.conjunction(signal), 'k': float(signal['k']),
             'source': 'injected', 'injected': signal}
            for index, signal in enumerate(found)]


def with_injected(known: Sequence[Dict],
                  injected: Sequence[Dict]) -> List[Dict]:
    """The star's planets and an injection test's signals: a period the
    configuration gave (PLANETS with the signals among the known planets
    puts theirs in target.planets) that is an injected signal's is taken
    once, as that signal, rather than fitted twice"""
    from . import archive

    def taken(planet: Dict) -> bool:
        return any(abs(planet['period'] - other['period'])
                   < archive.SAME_PERIOD * other['period']
                   for other in injected)
    return [entry for entry in known
            if not (entry.get('source') == 'configuration'
                    and taken(entry))] + list(injected)


def planet_labels(numbers: Dict) -> List[str]:
    """The short name of each planet the numbers were measured at."""
    names = numbers.get('planet_names')
    if names:
        return list(names)
    return list('bcdefgh')[:len(numbers.get('planet_periods') or [])]


def stars_first(config: Dict) -> str:
    """The member a joint configuration was copied from."""
    command = (config.get('provenance') or {}).get('command') or ''
    found = re.search(r'--objects\s+(\S+)', command)
    if found:
        return found.group(1).split(',')[0]
    return str(config['input'].get('object') or '').split('+')[0]


def newest_input(outdir: str, star: str, joint: bool) -> Optional[float]:
    """When what LBL should have measured last changed: the fit, or the
    corrected spectra, whichever is newer. None when neither is there.

    Velocities older than that are from a previous fit of the same run name,
    which is what the report says of them at the figures stage of a run
    done again, before its LBL stage has caught up. No assumption of a file
    extension: corrected spectra are not always FITS (MaroonX is .hd5), so
    every file in the folder is timed, not only '*.fits'.
    """
    folder = (os.path.join(outdir, 'corrected', star) if joint
             else os.path.join(outdir, 'corrected'))
    pattern = os.path.join(folder, '*')
    times = [os.path.getmtime(path) for path in glob.glob(pattern)]
    fit = os.path.join(outdir, 'fit.npz')
    if os.path.exists(fit):
        times.append(os.path.getmtime(fit))
    return max(times) if times else None


# ============================================================== the stars ===
def first_header(config: Dict, star: str) -> Dict:
    """What one of this star's spectra says of it, as a dictionary, or {}.

    Read through the instrument's own class (load_header), agnostic of
    the file's format here, its folder found by the instrument's own
    pattern (INPUT_FILE), not a hardcoded '*.fits'. Over the plain header,
    APERO's own PP_ keys when the file carries them (a richer, database
    view of the object, each value with its source) - an enrichment, not
    a requirement, since only APERO writes them: every other instrument
    keeps the plain header. PP_RV is in m/s whatever its header comment
    says: a file can label it [km/s] and still hold a star's SIMBAD
    systemic velocity times a thousand. It is given in km/s as PP_RV_KMS.
    """
    from .config import spectra_dir
    from .readers import profile_of

    try:
        inst = profile_of(config)
    except Exception:                                          # noqa: BLE001
        inst = None
    pattern = (str(inst.params['INPUT_FILE'])
              if inst is not None and inst.params.get('INPUT_FILE')
              else '*')
    root = (config.get('input') or {}).get('directory') or ''
    for folder in (os.path.join(root, star), spectra_dir(config)):
        files = sorted(glob.glob(os.path.join(folder, pattern)))
        files = [file for file in files
                if not os.path.basename(file).startswith('.')]
        if not files or inst is None:
            continue
        try:
            out = dict(inst.load_header(files[0]))
        except Exception:                                      # noqa: BLE001
            return {}
        try:
            from astropy.io import fits
            with fits.open(files[0]) as hdulist:
                for hdu in hdulist[1:]:
                    if 'PP_OBJN' in hdu.header:
                        out.update(dict(hdu.header))
                        radial_velocity = hdu.header.get('PP_RV')
                        if isinstance(radial_velocity, (int, float)):
                            out['PP_RV_KMS'] = radial_velocity / 1000.0
                        break
        except Exception:                                      # noqa: BLE001
            pass
        return out
    return {}


def star_facts(star: str, config: Dict, folder: str) -> Dict:
    """SIMBAD's view of one star, kept beside the report for next time."""
    from . import simbad

    header = first_header(config, star)
    kept = os.path.join(folder, f'simbad_{slug(star)}.json')
    facts = simbad.star(star, header)
    if facts.get('ok'):
        with open(kept, 'w', encoding='utf-8') as handle:
            json.dump(facts, handle, indent=1)
    elif os.path.exists(kept):
        with open(kept, encoding='utf-8') as handle:
            facts = json.load(handle)
        facts['stale'] = True
    facts['header'] = {key: header.get(key) for key in header
                       if (key.startswith('PP_') or key in (
                           'OBJECT', 'DRSOBJN', 'ESO OCS TARG SPTYPE',
                           'ESO OCS TARG JMAG', 'OBJTEMP', 'OBJMAG'))
                       and not isinstance(header.get(key), bytes)}
    return facts


def _sexa(value: Optional[float], hours: bool) -> str:
    if value is None:
        return 'n/a'
    value = value / 15.0 if hours else value
    sign = '-' if value < 0 else ('' if hours else '+')
    value = abs(value)
    degrees = int(value)
    minutes = int((value - degrees) * 60)
    sec = (value - degrees - minutes / 60.0) * 3600
    width = 5 if hours else 4
    digits = 2 if hours else 1
    return f"{sign}{degrees:02d} {minutes:02d} {sec:0{width}.{digits}f}"


def distance_text(facts: Dict) -> str:
    plx, err = facts.get('plx_value'), facts.get('plx_err')
    if not plx or plx <= 0:
        return 'n/a'
    text = f"{plx:.3f} mas"
    if err:
        text += f" $\\pm$ {err:.3f}"
    return text + f", {1000.0 / plx:.2f} pc"


def _pp(header: Dict, key: str, fmt: str = '{}', unit: str = '') -> str:
    """An APERO value with its source, or ''."""
    value = header.get(key)
    if value in (None, '', 'None'):
        return ''
    text = fmt.format(value) if not isinstance(value, str) else value
    source = header.get(key + 'S')
    return tex(text + (' ' + unit if unit else '')) + (
        f' \\muted{{({tex(source)})}}'
        if source not in (None, '', 'None') else '')


def star_table(
        star: str, facts: Dict,
        planets: Union[Tuple[Sequence[Dict], Dict],
                       Sequence[float]]) -> str:
    """One star, SIMBAD's description beside the one APERO worked with."""
    header = facts.get('header') or {}
    rows = []

    def add(what: str, simbad_text: str, apero_text: str = '') -> None:
        rows.append((what, simbad_text, apero_text))

    apero_name = header.get('PP_OBJN') or header.get('DRSOBJN')
    source_tag = (' \\muted{(PP\\_OBJN)}' if header.get('PP_OBJN')
                 else ' \\muted{(DRSOBJN)}')
    add('APERO name', '',
        f"\\textbf{{{tex(apero_name)}}}{source_tag}"
        if apero_name else 'n/a')
    simbad_ok = facts.get('ok')
    if simbad_ok:
        add('name',
            f"{tex(facts['main_id'].replace('NAME ', ''))}"
            f" \\muted{{({tex(facts.get('otype'))})}}",
            _pp(header, 'PP_OBJNS'))
        found = f"from {tex(facts.get('resolved_from'))}"
        if facts.get('offset') is not None:
            found += (f", {facts['offset']:.1f} arcsec from"
                      f" {facts.get('offset_from', 'the')} position at"
                      f" {facts.get('offset_epoch', 2000):.1f}")
        add('found', found)
        if facts.get('ids'):
            add('identifiers', tex_break(', '.join(facts['ids'])))
    else:
        add('SIMBAD',
            f"\\watch{{not reached:"
            f" {tex(facts.get('error') or 'no answer')}}}")
        add('name in the headers', tex(header.get('OBJECT', 'n/a')))
    ra_apero = header.get('PP_RA')
    jd_tag = (f" \\muted{{({tex(header.get('PP_RAS'))}, JD"
             f" {header.get('PP_EPOCH'):.1f})}}"
             if header.get('PP_EPOCH') else '')
    add('position (deg)',
        f"{facts['ra']:.6f}, {facts['dec']:+.6f} \\muted{{(ICRS, J2000)}}"
        if simbad_ok and facts.get('ra') is not None else '',
        (f"{ra_apero:.6f}, {header.get('PP_DEC'):+.6f}" + jd_tag)
        if isinstance(ra_apero, (int, float)) else '')
    if simbad_ok:
        sptype = tex(facts.get('sp_type') or 'n/a')
    else:
        sptype = tex(header.get('ESO OCS TARG SPTYPE', ''))
    add('spectral type', sptype, _pp(header, 'PP_SPT'))
    add('parallax, distance', distance_text(facts) if simbad_ok else '',
        _pp(header, 'PP_PLX', '{:.3f}', 'mas') + (
            f", {1000.0 / header['PP_PLX']:.2f} pc"
            if isinstance(header.get('PP_PLX'), (int, float))
            and header['PP_PLX'] > 0 else ''))
    pmra_tag = (f" \\muted{{({tex(header.get('PP_PMRAS'))})}}"
               if header.get('PP_PMRAS') else '')
    add('proper motion (mas/yr)',
        f"{facts['pmra']:+.2f}, {facts.get('pmdec') or 0.0:+.2f}"
        if simbad_ok and facts.get('pmra') is not None else '',
        (f"{header['PP_PMRA']:+.2f},"
         f" {header.get('PP_PMDE', 0.0):+.2f}" + pmra_tag)
        if isinstance(header.get('PP_PMRA'), (int, float)) else '')
    radial_velocity = facts.get('rvz_radvel') if simbad_ok else None
    radial_velocity_apero = header.get('PP_RV_KMS')
    rv_apero_tag = (
        f" \\muted{{({tex(header.get('PP_RVS'))})}}"
        if header.get('PP_RVS') not in (None, 'None')
        else ' \\muted{(no source: a placeholder)}'
        if radial_velocity_apero == 0 else '')
    add('systemic velocity (km/s)',
        (f"{radial_velocity:.3f}"
         + (f" $\\pm$ {facts['rvz_err']:.3f}" if facts.get('rvz_err')
            else ''))
        if radial_velocity is not None
        else ('not in SIMBAD' if simbad_ok else ''),
        (f"{radial_velocity_apero:.3f}" + rv_apero_tag)
        if isinstance(radial_velocity_apero, (int, float)) else '')
    teff_simbad = ''
    measures = facts.get('teff') or [] if simbad_ok else []
    if measures:
        latest = measures[0]
        teff_simbad = f"{latest['teff']:.0f} K"
        if latest.get('log_g') is not None:
            teff_simbad += f", log g {latest['log_g']:.2f}"
        if latest.get('fe_h') is not None:
            teff_simbad += f", [Fe/H] {latest['fe_h']:+.2f}"
        teff_simbad += f" \\muted{{({tex(latest['bibcode'])})}}"
        if len(measures) > 1:
            values = [measure['teff'] for measure in measures]
            teff_simbad += (f"; {len(values)} values, {min(values):.0f} to"
                            f" {max(values):.0f} K")
    elif header.get('OBJTEMP'):
        teff_simbad = f"{tex(header['OBJTEMP'])} K \\muted{{(OBJTEMP)}}"
    add('Teff, latest', teff_simbad, _pp(header, 'PP_TEFF', '{:.0f}', 'K'))
    mags = (facts.get('mags') or {}) if simbad_ok else {}
    shown = [f"{band} {mags[band]:.2f}" for band in
             ('B', 'V', 'G', 'J', 'H', 'K') if mags.get(band) is not None]
    add('magnitudes', ', '.join(shown) or (
        f"J {tex(header['ESO OCS TARG JMAG'])} \\muted{{(headers)}}"
        if header.get('ESO OCS TARG JMAG') else 'n/a'))
    known, status = planets if isinstance(planets, tuple) else (
        [{'name': f"{period:.6g} d", 'period': period,
          'source': 'configuration'} for period in planets], {'ok': True})
    # the source of each: "configuration" for a period the configuration
    #   gives, else the archive's ("confirmed", or "TOI" and its TFOPWG
    #   disposition: PC a candidate)
    def planet_source(planet: Dict) -> str:
        words = (planet.get('source') or 'confirmed',
                planet.get('disposition'))
        return tex(' '.join(filter(None, words)))

    said = '; '.join(
        f"{tex(planet['name'])}, "
        f"{number(planet['period'], 6 if planet['period'] < 10 else 4)} d"
        f" \\muted{{({planet_source(planet)})}}"
        for planet in known)
    where = (f"the NASA Exoplanet Archive, read on"
            f" {tex(status['retrieved'])}" if status.get('retrieved')
            else '')
    if status.get('stale'):
        where += (' \\watch{(kept from an earlier report: the archive did'
                 ' not answer this time)}')
    elif status.get('ok') is False:
        where = (f"\\watch{{the NASA Exoplanet Archive did not answer"
                f" ({tex(str(status.get('error'))[:80])})}}")
    add('known planets', said or 'none known', where)
    add('read on', tex(facts.get('retrieved', '')) + (
        ' \\watch{(kept from an earlier report: SIMBAD did not answer this'
        ' time)}' if facts.get('stale') else ''),
        tex(str(header.get('PP_DDATE', ''))[:10]) + (
            " \\muted{(APERO's database)}" if header.get('PP_DDATE') else ''))
    body = '\n'.join(f"{tex(what)} & {simbad_val} & {apero_val} \\\\"
                     for what, simbad_val, apero_val in rows)
    ragged = '>{\\raggedright\\arraybackslash}'
    columns = ''.join(ragged + f"p{{{width}\\linewidth}}"
                      for width in ('0.2', '0.41', '0.28'))
    return (f"\\subsection{{{tex(star)}}}\n\\begin{{longtable}}{{{columns}}}"
            f"\n\\toprule\n & SIMBAD & APERO (PP\\_ keys) \\\\\n\\midrule\n"
            f"{body}\n\\bottomrule\n\\end{{longtable}}\n")


def star_label(facts: Dict) -> str:
    """'<SIMBAD name>, <spectral type>, <distance> pc' for the abstract, or
    ''."""
    if not facts.get('ok'):
        return ''
    parts = [facts['main_id'].replace('NAME ', '')]
    if facts.get('sp_type'):
        parts.append(facts['sp_type'])
    if facts.get('plx_value'):
        parts.append(f"{1000.0 / facts['plx_value']:.1f} pc")
    return ', '.join(parts)


# ============================================================== sections ===
def figure_block(path: str, caption: str, short: Optional[str] = None,
                 label: Optional[str] = None, width: str = r'\linewidth',
                 page: Optional[int] = None) -> str:
    """One figure. `short` is what the list of figures says of it: a caption
    is a paragraph, and a list of paragraphs is not a list anybody reads."""
    options = f'width={width},height=0.82\\textheight,keepaspectratio'
    if page is not None:
        options += f',page={page}'
    short_tag = f'[{short}]' if short else ''
    label_tag = f'\\label{{{label}}}' if label else ''
    return (f'\\begin{{figure}}\n\\centering\n\\includegraphics[{options}]'
            f'{{{path}}}\n\\caption{short_tag}{{{caption}}}{label_tag}'
            f'\n\\end{{figure}}\n')


def mark(word: str) -> str:
    return {'gain': '\\gain{gain}', 'loss': '\\loss{loss}',
            'same': '\\muted{same}', 'watch': '\\watch{changed}'}[word]


def summary_table(star: str, numbers: Dict) -> str:
    before, after = numbers['before'], numbers['after']
    rows = []

    def row(name: str, key: str, unit: str = 'm/s', digits: int = 2,
           better: str = 'lower', tolerance: float = 0.02) -> None:
        val_before = before.get(key, np.nan)
        val_after = after.get(key, np.nan)
        if not (np.isfinite(val_before) or np.isfinite(val_after)):
            return
        change = (f'{val_before / val_after:.2f}$\\times$'
                  if better == 'lower' and np.isfinite(val_before)
                  and np.isfinite(val_after) and val_after > 0 else '')
        word = mark(verdict(val_before, val_after, better, tolerance))
        rows.append(f'{name} & {number(val_before, digits)} &'
                    f' {number(val_after, digits)} & {change} &'
                    f' {word} \\\\')

    row('rms (m/s)', 'rms')
    row('robust sigma (m/s)', 'robust')
    row('nightly rms (m/s)', 'nightly_rms')
    row('median error (m/s)', 'median_error')
    if 'bias_peak' in before:
        def said(side: Dict) -> str:
            if side['bias_detected']:
                return (f"{side['bias_peak']:.1f} $\\pm$"
                        f" {side['bias_err']:.1f}"
                        f" ({side['bias_significance']:.1f}$\\sigma$)")
            return f"$<$ {side['bias_upper']:.1f}"
        rows.append('BERV bias at its peak (m/s) &'
                    f' {said(before)} & {said(after)} & &'
                    f' {mark(bias_verdict(before, after))} \\\\')
        fwhm = tuple(
            (f"{side['bias_fwhm']:.1f} $\\pm$ {side['bias_fwhm_err']:.1f}"
             if side['bias_detected'] else "\\muted{the prior's}")
            for side in (before, after))
        rows.append(f'its FWHM (km/s) & {fwhm[0]} & {fwhm[1]} & & \\\\')
        rows.append('amp-FWHM correlation (posterior) &'
                    f" {number(before['bias_amp_fwhm_r'])} &"
                    f" {number(after['bias_amp_fwhm_r'])} & & \\\\")
        if before.get('bias_drift'):
            rows.append('amp-drift correlation (posterior) &'
                        f" {number(before['bias_amp_slope_r'])} &"
                        f" {number(after['bias_amp_slope_r'])} & & \\\\")
        rows.append('P(amp $>$ 0) (posterior) &'
                    f" {number(before['bias_p_positive'])} &"
                    f" {number(after['bias_p_positive'])} & & \\\\")
        if np.isfinite(before.get('bias_delta_bic', np.nan)):
            def bic(side: Dict) -> str:
                value = side.get('bias_delta_bic', np.nan)
                said_value = (tex(f'{value:+.1f}') if np.isfinite(value)
                              else 'n/a')
                return f'{said_value} ({bervbias.bic_words(value)})'
            bic_word = mark(bic_verdict(before['bias_delta_bic'],
                                       after['bias_delta_bic']))
            rows.append('$\\Delta$BIC, no bias $-$ bias &'
                        f' {bic(before)} & {bic(after)} & &'
                        f' {bic_word} \\\\')
        row("jitter beyond LBL's errors (m/s)", 'jitter')
        if before.get('bias_drift'):
            def drift_side(side: Dict) -> str:
                slope = tex(f"{side['bias_slope']:+.2f}")
                return f"{slope} $\\pm$ {side['bias_slope_err']:.2f}"
            drift = tuple(drift_side(side) for side in (before, after))
            rows.append('DC level, its drift (m/s/yr) &'
                        f' {drift[0]} & {drift[1]} & & \\\\')
    if 'berv_binned' in before:
        row('scatter of $V_\\mathrm{tot}$-binned medians (m/s)',
            'berv_binned')
    if 'd2v_sigma' in before:
        val_before = before['d2v_sigma'] / 1e3
        val_after = after['d2v_sigma'] / 1e3
        # lower is better: a scatter that falls is telluric noise the
        # correction took out of the line width, one that rises is noise it
        # put in
        word = verdict(val_before, val_after, tolerance=0.1)
        rows.append(
            'd2v robust sigma ($10^3$ m$^2$/s$^2$) &'
            f' {number(val_before, 1)} & {number(val_after, 1)} & &'
            f' {mark(word)} \\\\')
        rows.append(
            'velocity-d2v correlation r &'
            f" {number(before['d2v_r'], 3)} & {number(after['d2v_r'], 3)}"
            ' & & \\muted{activity} \\\\')
    if 'dtemp_sigma' in before and 'dtemp_sigma' in after:
        name = tex(before['dtemp_name'])
        word = ('watch' if verdict(before['dtemp_sigma'],
                                   after['dtemp_sigma'],
                                   tolerance=0.1) != 'same' else 'same')
        rows.append(
            f"{name} robust sigma (K) & {number(before['dtemp_sigma'])} &"
            f" {number(after['dtemp_sigma'])} & & {mark(word)} \\\\")
        rows.append(
            f"{name} median error (K) & {number(before['dtemp_error'])} &"
            f" {number(after['dtemp_error'])} & & \\\\")
        rows.append(
            f'velocity-{name} correlation r &'
            f" {number(before['dtemp_r'], 3)} &"
            f" {number(after['dtemp_r'], 3)} & & \\muted{{activity}} \\\\")
        binned_word = mark(verdict(before['dtemp_berv_binned'],
                                  after['dtemp_berv_binned'],
                                  tolerance=0.05))
        rows.append(
            f"scatter of {name}'s $V_\\mathrm{{tot}}$-binned medians (K)"
            f" & {number(before['dtemp_berv_binned'])} &"
            f" {number(after['dtemp_berv_binned'])} & &"
            f' {binned_word} \\\\')
    if 'peak_period' in before:
        rows.append(
            'highest velocity peak (d) &'
            f" {number(before['peak_period'], 3)} &"
            f" {number(after['peak_period'], 3)} & & \\\\")
        fap_before = tex(f"{before['peak_fap']:.2g}")
        fap_after = tex(f"{after['peak_fap']:.2g}")
        rows.append(
            'its false-alarm probability &'
            f' {fap_before} & {fap_after} & & \\\\')
    for letter, period, k_before, k_after in zip(
            planet_labels(numbers), numbers['planet_periods'],
            before['planets'], after['planets']):
        moved = (abs(k_after[0] - k_before[0])
                 > 2 * np.hypot(k_after[1], k_before[1]))
        rows.append(
            f'K at {number(period, 4)} d ({tex(letter)}, m/s) &'
            f' {number(k_before[0])} $\\pm$ {number(k_before[1])} &'
            f' {number(k_after[0])} $\\pm$ {number(k_after[1])}'
            f' & & {mark('watch' if moved else 'same')} \\\\')
        bics = (before.get('planet_bic') or [], after.get('planet_bic') or [])
        index = numbers['planet_periods'].index(period)
        if index < len(bics[0]) and index < len(bics[1]):
            val_before, val_after = bics[0][index], bics[1][index]
            # higher is better here: a correction that took noise away makes
            # the planet stand out more, one that took the planet makes it
            # less
            word = ('gain' if val_after > val_before + 2
                    else 'loss' if val_after < val_before - 2 else 'same')
            said_before = (f"{tex(f'{val_before:+.1f}')}"
                           f" ({bervbias.bic_words(val_before, 'planet')})")
            said_after = (f"{tex(f'{val_after:+.1f}')}"
                          f" ({bervbias.bic_words(val_after, 'planet')})")
            rows.append(
                f'$\\Delta$BIC of {tex(letter)} at {number(period, 4)} d'
                f' (joint fit) & {said_before} & {said_after} & &'
                f' {mark(word)} \\\\')
    rows.append('\\midrule')
    rows.append('rms of corrected - delivered (m/s) &'
                f" \\multicolumn{{2}}{{c}}{{{number(numbers['change_rms'])}}}"
                ' & & \\\\')
    removed = (number(numbers['removed']) if np.isfinite(numbers['removed'])
              else 'none: the rms grew')
    rows.append('noise removed in quadrature (m/s) &'
                f' \\multicolumn{{2}}{{c}}{{{removed}}} & & \\\\')
    # FIXED WIDTHS: with `rrr` a long cell such as "726.5 $\\pm$ 141.9
    #   (3.3$\\sigma$)" sets its column's width, and the table can run past
    #   the margin. Each column has its share of the line and its cells wrap:
    #   0.86 of \\linewidth, plus 12 pt of padding per column, is less than
    #   the line
    left = '>{{\\raggedright\\arraybackslash}}p{{{}\\linewidth}}'.format
    right = '>{{\\raggedleft\\arraybackslash}}p{{{}\\linewidth}}'.format
    columns = (left('0.33') + right('0.19') + right('0.19')
               + right('0.065') + left('0.085'))
    body = '\n'.join(rows)
    return (f'\\begin{{longtable}}{{{columns}}}\n'
            f'\\caption{{{tex(star)}: the {numbers['n']} exposures both'
            f' series share, over {numbers['nights']}'
            ' nights.}\\\\\n\\toprule\n & delivered & corrected & gain &'
            ' \\\\\n'
            f'\\midrule\n\\endhead\n{body}\n\\bottomrule\n\\end{{longtable}}'
            '\n')


def observations_table(star: str, numbers: Dict) -> str:
    """What was observed, from the headers: the table before the numbers."""
    obs = numbers.get('observations')
    if not obs:
        return ''
    rows = [f"exposures (both series) & {obs['n']} \\\\",
            f"nights & {obs['nights']} \\\\",
            f"first and last observation (UT) & {obs['first']} to"
            f" {obs['last']}, {number(obs['span'], 0)} d \\\\"]
    if 'snr' in obs:
        rows.append(f"median SNR ({tex(obs['snr_name'])}) &"
                    f" {number(obs['snr'], 1)} \\\\")
    if 'berv' in obs:
        rows.append(f"BERV (km/s) & {signed(obs['berv'][0])} to"
                    f" {signed(obs['berv'][1])} \\\\")
    if 'vtot' in obs:
        rows.append('systemic velocity, median vrad (km/s) &'
                    f" {signed(obs['systemic'], 3)} \\\\")
        rows.append(f"$V_\\mathrm{{tot}}$ = vrad $-$ BERV (km/s) &"
                    f" {signed(obs['vtot'][0])} to"
                    f" {signed(obs['vtot'][1])} \\\\")
        limit = f'{bervbias.CLOSE_KMS:g}'
        if obs['windows']:
            spans = [f"{calendar_day(first)}{'' if first == last else ' to '
                                             + calendar_day(last)}"
                     for first, last in obs['windows']]
            fraction = 100.0 * obs['window_n'] / max(obs['n'], 1)
            said = (f"{'; '.join(spans)}: {obs['window_n']} of the"
                    f" {obs['n']} exposures ({fraction:.1f}\\%) fall on"
                    f" these dates, {obs['close_n']} of them within"
                    f" {limit} km/s")
        else:
            said = (f'none: $V_\\mathrm{{tot}}$ never comes within {limit}'
                    ' km/s of zero')
        rows.append(f'calendar dates with $|V_\\mathrm{{tot}}| < {limit}$'
                    f' km/s, every year (UT), the star\'s lines on the'
                    f' tellurics & {said} \\\\')
    body = '\n'.join(rows)
    return ('\\begin{longtable}{p{0.36\\linewidth}p{0.58\\linewidth}}\n'
            f'\\caption{{{tex(star)}: the observations, from the'
            f' headers.}}\\\\\n\\toprule\n\\endhead\n{body}'
            '\n\\bottomrule\n\\end{longtable}\n')


def signed(value: float, digits: int = 1) -> str:
    """'+2.6' or '-23.2', with a minus sign LaTeX sets as one."""
    if not np.isfinite(value):
        return 'n/a'
    return f'${value:+.{digits}f}$'


def bic_verdict(before: float, after: float, step: float = 2.0) -> str:
    """gain when the evidence for a bias fell by more than `step` on the BIC
    scale, loss when it rose by more and is now worth a mention."""
    if not (np.isfinite(before) and np.isfinite(after)):
        return 'same'
    if after < before - step:
        return 'gain'
    if after > before + step and after > step:
        return 'loss'
    return 'same'


def bias_verdict(before: Dict, after: Dict) -> str:
    """gain, loss or same for the fitted BERV bias.

    Measured against the errors, not a fixed tolerance: a bias that was
    detected and is gone is a gain, one that appeared is a loss, and two
    detections are compared by their difference in units of its error.
    """
    if not ('bias_detected' in before and 'bias_detected' in after):
        return 'same'
    if before['bias_detected'] and not after['bias_detected']:
        return 'gain'
    if after['bias_detected'] and not before['bias_detected']:
        return 'loss'
    if not before['bias_detected']:
        return 'same'
    change = abs(before['bias_peak']) - abs(after['bias_peak'])
    error = np.hypot(before['bias_err'], after['bias_err'])
    return 'gain' if change > error else 'loss' if -change > error else 'same'


def bias_words(side: Dict) -> str:
    bic = side.get('bias_delta_bic', np.nan)
    said = (f", $\\Delta$BIC {tex(f'{bic:+.0f}')}" if np.isfinite(bic)
            else '')
    if side.get('bias_detected'):
        return (f"{side['bias_peak']:.0f} $\\pm$ {side['bias_err']:.0f}"
                f' m/s{said}')
    if 'bias_upper' in side:
        return f"none detected ($<$ {side['bias_upper']:.0f} m/s{said})"
    return 'not fitted'


def verdict_lines(
        numbers: Dict) -> Tuple[List[str], List[str], List[str]]:
    """(better, worse, moved) as lists of what, for the summary's bullets."""
    before, after = numbers['before'], numbers['after']
    better: List[str] = []
    worse: List[str] = []
    moved: List[str] = []
    for key, what, how in (('rms', 'rms', 'lower'),
                           ('robust', 'robust sigma', 'lower'),
                           ('nightly_rms', 'nightly rms', 'lower'),
                           ('median_error', "LBL's error bars", 'lower'),
                           ('jitter', "the jitter beyond LBL's errors",
                            'lower'),
                           ('berv_binned',
                            'the structure against $V_\\mathrm{tot}$',
                            'lower')):
        if key not in before:
            continue
        word = verdict(before[key], after[key], how,
                       0.05 if how == 'zero' else 0.02)
        (better if word == 'gain' else worse if word == 'loss'
         else []).append(what)
    word = bias_verdict(before, after)
    (better if word == 'gain' else worse if word == 'loss'
     else []).append('the fitted BERV bias')
    if 'bias_delta_bic' in before and 'bias_delta_bic' in after:
        word = bic_verdict(before['bias_delta_bic'], after['bias_delta_bic'])
        bic_before = tex(f"{before['bias_delta_bic']:+.0f}")
        bic_after = tex(f"{after['bias_delta_bic']:+.0f}")
        (better if word == 'gain' else worse if word == 'loss'
         else []).append('the evidence for it ($\\Delta$BIC'
                         f' {bic_before} to {bic_after})')
    if 'dtemp_sigma' in before and 'dtemp_sigma' in after:
        changed = verdict(before['dtemp_sigma'], after['dtemp_sigma'],
                          tolerance=0.1) != 'same'
        if changed:
            moved.append(
                f"{tex(before['dtemp_name'])}'s scatter"
                f" ({before['dtemp_sigma']:.1f} to"
                f" {after['dtemp_sigma']:.1f} K)")
        word = verdict(before['dtemp_berv_binned'],
                       after['dtemp_berv_binned'], tolerance=0.05)
        (better if word == 'gain' else worse if word == 'loss'
         else []).append(
            f"{tex(before['dtemp_name'])}'s structure against"
            ' $V_\\mathrm{tot}$')
    if 'd2v_sigma' in before:
        word = verdict(before['d2v_sigma'], after['d2v_sigma'],
                       tolerance=0.1)
        (better if word == 'gain' else worse if word == 'loss'
         else []).append(
            f"d2v's scatter ({before['d2v_sigma'] / 1e3:.0f} to"
            f" {after['d2v_sigma'] / 1e3:.0f}, in $10^3$ m$^2$/s$^2$)")
    for letter, period, k_before, k_after in zip(
            planet_labels(numbers), numbers['planet_periods'],
            before['planets'], after['planets']):
        if abs(k_after[0] - k_before[0]) > 2 * np.hypot(k_after[1],
                                                        k_before[1]):
            moved.append(f'the amplitude of {tex(letter)} ({period:.4g} d)')
    return better, worse, moved


def activity_note(numbers: Dict) -> str:
    """A sentence when the velocity's strongest period is also d2v's."""
    after = numbers['after']
    if same_period(after.get('peak_period'), after.get('d2v_peak_period'),
                   numbers.get('baseline')):
        return (f"The corrected velocity's strongest peak, at"
                f" {after['peak_period']:.3g} d, is also d2v's: activity"
                ' (the rotation or its alias) rather than a planet.')
    return ''


def star_headline(star: str, numbers: Dict) -> str:
    """The abstract's sentence for one star: short, and a planet only when
    the correction changed its amplitude."""
    before, after = numbers['before'], numbers['after']
    ratio = before['rms'] / after['rms'] if after['rms'] > 0 else np.nan
    speed = (f'{ratio:.2f} times lower' if ratio >= 1
             else f'{1 / ratio:.2f} times higher')
    words = (f"{tex(star)}: rms {before['rms']:.2f} to {after['rms']:.2f}"
             f" m/s ({speed}), nightly rms {before['nightly_rms']:.2f} to"
             f" {after['nightly_rms']:.2f} m/s")
    if 'bias_peak' in before:
        words += (f', BERV bias {bias_words(before)} to'
                  f' {bias_words(after)}')
    words += '.'
    _better, _worse, moved = verdict_lines(numbers)
    if moved:
        joined = '; '.join(moved)
        words += f' \\watch{{Changed where nothing should: {joined}.}}'
    return words


def star_sentence(star: str, numbers: Dict) -> str:
    before, after = numbers['before'], numbers['after']
    ratio = before['rms'] / after['rms'] if after['rms'] > 0 else np.nan
    speed = (f'{ratio:.2f} times lower' if ratio >= 1
             else f'{1 / ratio:.2f} times higher')
    words = (f"{tex(star)}: on the {numbers['n']} exposures both series"
             f" share, the rms goes from {before['rms']:.2f} to"
             f" {after['rms']:.2f} m/s ({speed}) and the nightly rms from"
             f" {before['nightly_rms']:.2f} to"
             f" {after['nightly_rms']:.2f} m/s.")
    if 'bias_peak' in before:
        words += (' The bias that follows BERV, fitted, goes from'
                  f' {bias_words(before)} to {bias_words(after)}.')
    for letter, period, k_before, k_after in zip(
            planet_labels(numbers), numbers['planet_periods'],
            before['planets'], after['planets']):
        words += (f' At the {period:.4g} d period of {tex(letter)}, K goes'
                  f' from {k_before[0]:.2f} to {k_after[0]:.2f} m/s.')
    return words


def series_section(series: Sequence[Tuple[str, Dict]],
                   folder: str) -> List[str]:
    """The report's first section: each star's velocity series as LBL's
    report draws it (lbl.report.figures.page_sequence), every epoch coloured
    by the star's velocity in the telluric frame when SIMBAD has its
    systemic velocity, by its BERV otherwise, and how its scatter is
    distributed. [] when no star has velocities yet."""
    if not series:
        return []
    from lbl.report import figures as lbl_figures
    from lbl.report import series as lbl_series
    parts = ['\\section{The velocity series}\n'
             "Every epoch coloured by the star's velocity in the telluric"
             ' frame, $V_\\mathrm{tot}$, when SIMBAD has its systemic'
             ' velocity: a residual of the tellurics is largest near'
             ' $V_\\mathrm{tot} = 0$, where the colours are darkest, and'
             ' changes sign with it. Without it, by the BERV: a residual that'
             " follows the BERV is not the star's, and shows as colours that"
             ' line up.\n']
    for star, run in series:
        name = f'series-{slug(star)}.pdf'
        try:
            table = lbl_series.read_rdb(run['path'])
            fig = lbl_figures.page_sequence(
                plt, table, star, lbl_series.systemic_velocity(star))
            coloured = fig.coloured_by
            fig.savefig(os.path.join(folder, 'figures', name))
            plt.close(fig)
        except Exception as exc:                          # noqa: BLE001
            parts.append(f'\\muted{{The velocity series of {tex(star)}'
                         f' could not be drawn ({tex(str(exc))}).}}\n')
            continue
        coloured_desc = (
            f"$V_\\mathrm{{tot}}$, the star's velocity in the telluric"
            f' frame (outlined: within {lbl_figures.VTOT_CLOSE:g} km/s of'
            ' the tellurics)' if coloured == 'V_tot' else 'its BERV')
        caption = (
            f"The {tex(run['label'])} velocities of {tex(star)} that LBL"
            f" measured ({tex(os.path.basename(run['path']))}), each"
            f' epoch coloured by {coloured_desc}; below, how their'
            ' scatter is distributed, dashed lines at plus and minus one'
            ' MAD.')
        parts.append(figure_block(
            'figures/' + name, caption,
            short=f'Velocity series, {tex(star)}'))
    return parts


def velocity_section(star: str, before: Dict, after: Dict, numbers: Dict,
                     folder: str, stale: bool) -> str:
    base = 'rv-' + slug(star)
    figures = os.path.join(folder, 'figures')
    parts = [f'\\subsection{{{tex(star)}}}\n']
    if stale:
        parts.append("\\watch{These velocities are older than this run's"
                     ' fit or its corrected spectra: they are from an'
                     ' earlier run under the same name, and LBL has not'
                     ' measured this one yet.}\n\n')
    parts.append(star_sentence(star, numbers) + ' ' + activity_note(numbers)
                 + '\n')
    near = numbers['before'].get('bias_near')
    if near is not None and near < bervbias.MIN_NEAR:
        plural = '' if near == 1 else 's'
        verb = 's' if near == 1 else ''
        parts.append('\n\\watch{The bias against $V_\\mathrm{tot}$ is not'
                     f' fitted: {near} exposure{plural} bring{verb}'
                     f' $V_\\mathrm{{tot}}$ within'
                     f' {bervbias.FWHM_MAX:g} km/s of zero, where the'
                     f" star's lines meet the tellurics, and a fit needs"
                     f' {bervbias.MIN_NEAR}.}}\n')
    if before.get('dtemp') is None:
        parts.append('\n\\muted{No temperature projection in these'
                     " velocities: this run's LBL had no DTEMP table. With"
                     ' one, LBL measures the projection on the model'
                     " nearest the star's Teff (lbl.dtemp).}\n")
    name = tex(star)
    # the MCMCs of the known planets' fits, circular and Keplerian: a figure
    #   after the folded velocities, and a table of every parameter
    posts = planet_posteriors(before, after, numbers.get('planets_known'))
    # AN INJECTION TEST: what each series recovered of the injected signals,
    #   before the figures, since it is what such a run is for
    parts.append(injection_section(posts, numbers.get('planets_known'),
                                   before, after, name, figures=base))
    # what the Keplerian fit leaves in each series, filled by figure_phase
    #   for its caption: a tuple's items are made in order, the figure first
    phase_residuals: Dict[str, Dict] = {}
    dtemp_tail = (' and of the temperature projection'
                 if before.get('dtemp') is not None else '')
    phase_path = figure_phase(before, after, numbers.get('planets_known'),
                              os.path.join(figures, base + '-phase.pdf'),
                              residuals=phase_residuals)
    phase_title = (f"{name}: the velocities folded at the known planets'"
                  ' periods')
    phase_words = phase_residuals_words(
        phase_residuals, (before['label'], after['label']))
    points_words = (
        'Small points are exposures, large ones the weighted nightly means'
        if numbers['nights'] < 0.8 * numbers['n']
        else 'One point per exposure, about one a night')

    def corner_caption(words: str, extra: str,
                       known: Optional[Sequence[Any]]) -> str:
        injected_tail = (
            ' The star and the dotted lines are the values an injected'
            ' signal was given ($\\lambda$ at the same middle of the'
            ' campaign).'
            if any(planet.get('injected') for planet in known or []
                  if isinstance(planet, dict)) else '')
        return (f"The covariances of the {words} fit's posteriors (its"
                ' MCMC): every pair'
                ' of its parameters, delivered and corrected in their'
                ' colours, the contours holding 39\\% and 86\\% of the'
                ' samples (1 and 2 $\\sigma$ of a two-dimensional'
                " Gaussian), each series' correlation coefficient in its"
                ' colour at the top left of the panel; on the diagonal,'
                " each parameter's posterior. Each axis spans both"
                f" series' central 98\\%. {extra} Past {CORNER_MAX}"
                ' parameters, the phases $\\lambda$ are left out, then'
                f" the last planets.{injected_tail}")
    drawn = [
        (figure_time(before, after, os.path.join(figures, base + '-time.pdf')),
         f'{name}: the velocities over the campaign',
         'The velocities over the campaign, delivered above and corrected'
         ' below, on the same scale, each less its own median, which its'
         f" axis gives. {points_words}; no line joins them. The dashed line"
         ' is a straight'
         ' line in time, fitted with the error bars as weights. Below, the'
         ' spread of the exposures, delivered and corrected on the same'
         ' bins: as measured on the left, less that straight line on the'
         ' right, with the rms and the robust sigma (1.4826 MAD) of each, in'
         ' m/s.'),
        (figure_berv(before, after, os.path.join(figures, base + '-berv.pdf')),
         f'{name}: the BERV bias, fitted',
         'The velocities against the total velocity'
         " $V_\\mathrm{tot} = v_\\mathrm{rad} - \\mathrm{BERV}$, the star's"
         ' velocity in the telluric frame (the systemic velocity less the'
         ' BERV, composed relativistically), with the bias a'
         ' telluric line blended with the stellar lines produces, fitted by'
         ' MCMC: $v = c + s\\,(t - t_\\mathrm{mid}) + a\\,V_\\mathrm{tot}\\,'
         'e^{-V_\\mathrm{tot}^2/2\\sigma^2}$, the DC level $c$ free and free'
         ' to drift by $s$ over the campaign (the zero of the velocities is'
         ' not their median when the exposures sit more on one side of'
         ' $V_\\mathrm{tot} = 0$, and a drift passes for a bias when'
         ' $V_\\mathrm{tot}$ follows the season), with a jitter added'
         " to LBL's error bars, a flat prior on $a$ and a Gaussian one on the"
         " Gaussian's FWHM, $2\\sqrt{2\\ln 2}\\,\\sigma$, of $5 \\pm 1.5$ km/s"
         ' within 1 to 10 km/s. The line is the posterior median, the band'
         " its 1$\\sigma$ envelope, in each series' colour (the band alone"
         ' for a bias that is not'
         ' detected); squares are medians in 2 km/s bins, and the grey band'
         " is $|V_\\mathrm{tot}| < 4$ km/s, where the star's lines sit on the"
         ' tellurics. Above,'
         ' each series less its fitted DC level, drift included; below,'
         ' both envelopes on one'
         ' axis. $\\Delta$BIC is BIC(no bias) $-$ BIC(bias), $k \\ln n - 2\\ln'
         ' L_\\mathrm{max}$ with $k = 3$ (DC level, its drift, jitter)'
         ' against 5, the'
         ' likelihood maximised with the FWHM free within 1 to 10 km/s:'
         ' positive when the data prefer the bias, above 2, 6 and 10 positive,'
         ' strong and very strong evidence for it (Kass \\& Raftery 1995); it'
         ' asks whether a curve of this shape improves the fit, whatever put'
         ' it there, and on a narrow $V_\\mathrm{tot}$ span a seasonal signal'
         ' can be that curve.'
         ' The peak is the bias at $V_\\mathrm{tot} = \\pm\\sigma$,'
         ' $a\\sigma e^{-1/2}$; below 3$\\sigma$ from zero, only an upper'
         ' limit on it is quoted.'),
        (figure_corner(before, after,
                      os.path.join(figures, base + '-corner.pdf')),
         f'{name}: the covariance of amp, FWHM and the drift',
         "The joint posterior of the bias's amplitude $a$, the FWHM of the"
         ' Gaussian whose derivative it is (from 1 to 10 km/s) and the DC'
         " level's drift $s$, delivered and"
         ' corrected laid over each other in their colours: below the'
         " diagonal, each pair's joint posterior, shaded darkest where it"
         ' holds 39\\% of the mass (1$\\sigma$ in two dimensions), lighter'
         ' out to 86\\% and 99\\% (2 and 3$\\sigma$), with the 1 and'
         ' 2$\\sigma$ outlines; on the diagonal, each parameter alone, the'
         ' FWHM with its prior dashed. $a$ is signed: its'
         ' prior is flat, the same on both sides, half the'
         ' walkers start on each, and the amp axis is symmetric about zero;'
         " P($a > 0$) is the posterior's share on the positive side. The two"
         ' trade against each other,'
         ' since a narrower bias needs a larger amplitude to reach the same'
         " points. The FWHM's prior is $5 \\pm 1.5$ km/s: a marginal that is"
         ' the prior is a width the data said nothing about, which is what a'
         ' bias that is not there looks like.'),
        (figure_d2v(before, after, os.path.join(figures, base + '-d2v.pdf')),
         f'{name}: d2v, the activity indicator',
         "d2v, LBL's second-derivative term, which follows the line width and"
         ' is an activity indicator. Above, over the campaign; below, the'
         ' velocity against it. A scatter that falls is telluric noise the'
         ' correction took out of it, a gain; one that rises, noise it put'
         ' in. A velocity that correlates with it is activity rather than'
         ' noise.'),
        (figure_dtemp(before, after,
                     os.path.join(figures, base + '-dtemp.pdf')),
         f"{name}: {tex(before.get('dtemp_name') or 'DTEMP')}, the"
         ' temperature projection',
         "LBL's projection of every line's residual on the temperature"
         " gradient of the model nearest the star's Teff, delivered and"
         ' corrected, on one scale. Above, over the campaign; below, against'
         " $V_\\mathrm{tot}$, with medians in 2 km/s bins. The star's"
         ' temperature is not'
         " the observer frame's business: a scatter that changes is a"
         ' correction reaching into the star, and a structure against BERV'
         ' that goes away is a telluric residual DTEMP had picked up.'
         ' The grey band is $|V_\\mathrm{tot}| < 4$ km/s.'),
        (figure_change(before, after,
                      os.path.join(figures, base + '-change.pdf')),
         f'{name}: what the correction moved',
         'What the correction changed, exposure by exposure: the corrected'
         ' velocity less the delivered one, over time and against'
         ' $V_\\mathrm{tot}$, the grey band being'
         ' $|V_\\mathrm{tot}| < 4$ km/s.'),
        (figure_periodograms(before, after,
                             numbers.get('planets_known')
                             or numbers['planet_periods'],
                             os.path.join(figures, base + '-periods.pdf')),
         f'{name}: periodograms of the velocity and its indicators',
         f"Lomb-Scargle periodograms of the velocity, of d2v{dtemp_tail},"
         ' delivered and'
         " corrected. Each curve's"
         ' highest peak is marked by a triangle, with its period, power and'
         ' false-alarm probability beside it. Dashed grey lines, named, are a'
         ' year, half and a third of a year, and a synodic month (29.53 d);'
         ' dotted grey ones, the power a peak needs for a false-alarm'
         " probability of 1\\%, 0.1\\% and $10^{-4}$ (Baluev's approximation"
         " over the periods shown, the higher of the two series' levels);"
         ' green ones, named, the known planets (confirmed planets and'
         ' TESS objects of interest of the NASA Exoplanet Archive), and any'
         ' period the configuration gives.'
         ' A known planet should keep its peak; a peak at a'
         " year or its harmonics is the Earth's; one shared with d2v or the"
         " temperature is the star's activity."),
        (phase_path, phase_title,
         'The velocities folded at the period of each known planet (a'
         ' confirmed planet or a TESS object of interest of the NASA'
         ' Exoplanet Archive, or a period the configuration gives),'
         ' delivered on the left and corrected on the'
         ' right, on one scale; phase 0 is the transit when the archive'
         ' gives one, the first exposure otherwise. All the known planets'
         " are fitted at once, so that none is read through another's"
         " signal, twice: as circular orbits (solid line, in the series'"
         ' colour) and as full Keplerians ($K$, $e$, $\\omega$ and the'
         ' phase free, with a Gaussian of width 0.3 on $e\\cos\\omega$'
         ' and $e\\sin\\omega$, without which a few points far off the'
         ' others are fitted by an orbit of $e$ near 1; dash-dotted; $e$ at'
         ' its bound of 0.95 says that is what happened), the periods held'
         ' at the published ones, each fit with an offset, a straight line'
         ' in time when every'
         ' period is under a third of the campaign (at a longer one the line'
         ' would take the planet with it), and a free jitter. Each panel is'
         ' the series less the other planets, the offset and the line of the'
         ' Keplerian fit; the squares are weighted means in tenths of the'
         ' phase; dashed, where the archive gives a transit time and a'
         ' semi-amplitude, the circular orbit they imply. In the title,'
         " each fit's $K$, and the Keplerian fit's $e$ ($\\omega$ when $e$"
         ' is over twice its error); the $\\Delta$BIC of each fit, of each'
         ' planet in it and of its eccentricity are in the table after the'
         ' figures. Under each panel, touching it, the residuals to the'
         " whole Keplerian fit at this planet's phase, the same at every"
         f" planet's: {phase_words};"
         ' what the fit leaves, against what the noise alone'
         ' would. A correction that left the planets alone keeps $K$ and'
         ' $e$.'),
        (figure_mcmc(posts, numbers.get('planets_known'), before, after,
                     os.path.join(figures, base + '-mcmc.pdf')),
         f"{name}: the posteriors of the planets' fits",
         'The posteriors of the fits of the previous figure, each sampled by'
         ' an MCMC of its own (the table after the figures gives every'
         ' parameter): $K$ of the circular fit (dashed) and of the'
         ' Keplerian one (solid), $e$ and $\\omega$ of the Keplerian one,'
         ' delivered and corrected in their colours; the axes of $K$ and'
         ' $e$ from the 1st to the 99th percentile of the posteriors (and'
         ' the injected value), 5\\% beyond on either side. A correction'
         ' that left the planets alone keeps their posteriors.'),
    ] + [
        (figure_posterior_corner(posts, numbers.get('planets_known'), before,
                                 after, scenario, os.path.join(
                                     figures,
                                     f"{base}-corner-{scenario}.pdf")),
         f'{name}: the covariances of the {words} fit',
         corner_caption(words, extra, numbers.get('planets_known')))
        for scenario, words, extra in (
            ('circular', 'circular',
             '$\\lambda$ is the mean longitude at the middle of the'
             ' campaign.'),
            ('keplerian', 'Keplerian',
             '$\\lambda$ is the mean longitude at the middle of the'
             ' campaign, $M + \\omega$; $\\omega$ is only defined as $e$'
             ' moves away from 0.'))]
    for path, short, caption in drawn:
        if path:
            # the star first in every caption too: a joint report repeats
            # these figures once per star
            parts.append(figure_block('figures/' + os.path.basename(path),
                                      f'\\textbf{{{name}.}} {caption}',
                                      short=short, label='fig:' + os.path.
                                      splitext(os.path.basename(path))[0]))
    parts.append(bic_table(posts, numbers.get('planets_known'), before,
                           after, name))
    parts.append(mcmc_table(posts, numbers.get('planets_known'), before,
                            after, name))
    parts.append('\\clearpage\n')
    return ''.join(parts)


def run_section(config: Dict, manifest: Optional[Dict], folder: str) -> str:
    from .config import WINDOW_SETTINGS, setting_value

    parts = ['\\section{The run}\n']
    rows = (manifest or {}).get('run') or []
    if rows:
        parts.append('\\begin{longtable}{>{\\raggedright\\arraybackslash}'
                     'p{0.34\\linewidth}>{\\raggedright\\arraybackslash}'
                     'p{0.6\\linewidth}}\n\\toprule\n')
        for key, value in rows:
            parts.append(f'{tex(key)} & {tex_break(value)} \\\\\n')
        parts.append('\\bottomrule\n\\end{longtable}\n')
    parts.append('\\subsection{Every setting the window can set}\n'
                 '\\begin{longtable}{>{\\raggedright\\arraybackslash}'
                 'p{0.28\\linewidth}>{\\raggedright\\arraybackslash}'
                 'p{0.2\\linewidth}>{\\raggedright\\arraybackslash}'
                 'p{0.44\\linewidth}}\n\\toprule\nsetting & value & what it'
                 ' does \\\\\n\\midrule\n\\endhead\n')
    for path, what in WINDOW_SETTINGS:
        value = setting_value(config, path)
        if isinstance(value, (list, tuple)):
            value = ', '.join(str(item) for item in value)
        elif isinstance(value, bool) or value is None:
            # as the configuration spells them, not as Python prints them
            value = {True: 'true', False: 'false', None: 'null'}[value]
        parts.append(f'\\texttt{{{tex_break(path)}}} & {tex_break(value)} &'
                     f' {tex(what)} \\\\\n')
    parts.append('\\bottomrule\n\\end{longtable}\n')
    provenance = config.get('provenance') or {}
    command = (provenance.get('command')
               or 'not recorded (the configuration has no provenance.command)')
    command_path = os.path.join(folder, 'command.txt')
    with open(command_path, 'w', encoding='utf-8') as handle:
        handle.write(wrap_lines(command, 90))
    dirty_tag = tex(' with local changes') if provenance.get('dirty') else ''
    commit = tex((provenance.get('commit') or 'unknown')[:12])
    parts.append('\\subsection{The command and the code}\n'
                 'The command this run was given:\n{\\footnotesize'
                 '\\verbatiminput{command.txt}}\n'
                 f'Code: pca2d {commit}{dirty_tag}.\n')
    return ''.join(parts)


def run_rows(outdir: str,
            cube: Optional[str] = None) -> List[List[str]]:
    """The run's summary rows, for a run whose report folder has none.

    The figures stage records them in the manifest; a run without them has
    them only on the bound PDF's first page. They are worked out again from
    the run's configuration and its fit, less the cube, which neither of
    them names.
    """
    import types

    from .config import load_config
    from .figures.bundle import summary_rows

    path = os.path.join(outdir, 'resolved_config.yaml')
    fit_path = os.path.join(outdir, 'fit.npz')
    try:
        config = load_config(path)
        fit = np.load(fit_path) if os.path.exists(fit_path) else None
        rows = summary_rows(config, types.SimpleNamespace(
            outdir=outdir, config=path, cube=cube or 'not recorded'), fit)
    except Exception as exc:                                   # noqa: BLE001
        log(f"  the run's summary could not be worked out again ({exc})",
            'warn')
        return []
    if cube is None:
        rows = [(key, value) for key, value in rows
                if key not in ('cube', "this config's cube key")]
    # a block with no component has no shares to print
    rows = [(key, value) for key, value in rows
            if str(value).strip() not in ('[]', '')]
    return [[str(key), str(value)] for key, value in rows]


#: figures of the figures stage whose every page names its star already
NAMES_ITSELF = ('The sequence, step by step',
                'The rows of the fit: nights and BERV bundles',
                'Every quantity of the correlations, against time')


def _band_page(width: float, band: float, name: str) -> Any:
    """A page `width` x `band` points holding `name`, as the velocity
    figures carry theirs, for pypdf to lay over another."""
    import io

    from pypdf import PdfReader

    fig = plt.figure(figsize=(width / 72.0, band / 72.0))
    fig.patch.set_alpha(0.0)
    fig.text(0.012 * WIDTH * 72.0 / width, 0.5, name, ha='left', va='center',
             fontsize=12, fontweight='bold', color=INK)
    buffer = io.BytesIO()
    with plt.rc_context(STYLE):
        fig.savefig(buffer, format='pdf', transparent=True)
    plt.close(fig)
    buffer.seek(0)
    return PdfReader(buffer).pages[0]


def named_figure(folder: str, file: str, name: str) -> str:
    """A figure PDF with `name` in a band above every page.

    Written beside the figure as named-<file>, from the figure itself each
    time, so the band is never laid twice; the figure the figures stage kept
    stays as it was. Returns the new file, relative to `folder` as `file` is.
    """
    from pypdf import PageObject, PdfReader, PdfWriter, Transformation

    head, tail = os.path.split(file)
    out = os.path.join(head, 'named-' + tail)
    band = NAME_BAND * 72.0
    writer = PdfWriter()
    stamps = {}
    for page in PdfReader(os.path.join(folder, file)).pages:
        box = page.mediabox
        width, height = float(box.width), float(box.height)
        if round(width, 1) not in stamps:
            stamps[round(width, 1)] = _band_page(width, band, name)
        blank = PageObject.create_blank_page(width=width, height=height + band)
        blank.merge_transformed_page(
            page, Transformation().translate(-float(box.left),
                                             -float(box.bottom)))
        blank.merge_transformed_page(stamps[round(width, 1)],
                                     Transformation().translate(0, height))
        writer.add_page(blank)
    with open(os.path.join(folder, out), 'wb') as handle:
        writer.write(handle)
    return out


def correction_section(manifest: Optional[Dict],
                       windows: Sequence[Any] = (),
                       folder: Optional[str] = None,
                       name: Optional[str] = None) -> str:
    """The figures stage's figures, each with the run's target above it.

    `name` is the target, or the joint set; the figures that name their star
    on every page already (NAMES_ITSELF) are left alone.
    """
    figures = (manifest or {}).get('figures') or []
    if not figures:
        return ('\\section{The correction}\nThe figures stage has not drawn'
                ' anything for this run yet.\n')
    parts = ['\\section{The correction}\n']
    for entry in figures:
        title = entry['title']
        path = entry['file']
        pages = entry.get('pages', 1)
        if (name and folder and title not in NAMES_ITSELF
                and os.path.exists(os.path.join(folder, path))):
            try:
                path = named_figure(folder, path, name)
            except Exception as exc:                          # noqa: BLE001
                log(f'could not name {path} ({exc}); it goes in as it is',
                    'warn')
        parts.append(f'\\subsection{{{tex(title)}}}\n')
        caption = tex(CAPTIONS.get(title, title))
        if pages <= 1:
            parts.append(figure_block(path, caption, short=tex(title)))
        else:
            # the sequence draws one page per window, in the config's order
            named = (list(windows) if title.startswith('The sequence')
                     and len(windows) == pages else [None] * pages)
            for page, window in zip(range(1, pages + 1), named):
                where = (f' Window {tex(window)} (centre:width, nm).'
                         if window else '')
                short = (f'{tex(title)}, window {tex(window)}' if window
                         else f'{tex(title)}, {page} of {pages}')
                parts.append(figure_block(
                    path, f'{caption}{where} ({page} of {pages})',
                    short=short, page=page))
        parts.append('\\clearpage\n')
    return ''.join(parts)


def failure_section(manifest: Optional[Dict]) -> str:
    failures = (manifest or {}).get('failures') or []
    if not failures:
        return ''
    parts = ['\\section{What did not build}\n\\begin{itemize}\n']
    for item in failures:
        kind = 'Not drawn: ' if item.get('skipped') else 'Failed: '
        what = kind + tex(item.get('what', ''))
        why = tex(item.get('why', ''))[:600]
        parts.append(f'\\item {what}\\\\ \\muted{{{why}}}\n')
    parts.append('\\end{itemize}\n')
    return ''.join(parts)


def parameters_appendix(config: Dict, folder: str) -> str:
    body = yaml.safe_dump({key: value for key, value in config.items()},
                          sort_keys=False, default_flow_style=False, width=90)
    params_path = os.path.join(folder, 'parameters.yaml')
    with open(params_path, 'w', encoding='utf-8') as handle:
        handle.write(wrap_lines(body, 96))
    return ('\\appendix\n\\section{The parameters, as resolved}\n'
            'Every key of the configuration this run used, after the'
            " defaults, the instrument's settings (the PCA2D\\_*"
            ' parameters of its LBL class), the object and the command'
            ' line were merged.\n'
            '{\\scriptsize\\verbatiminput{parameters.yaml}}\n')


# =============================================================== the build ===
def compile_tex(folder: str, name: str, pdflatex: str) -> bool:
    """Run pdflatex twice (the contents need the second pass). True if done."""
    for _ in range(2):
        try:
            done = subprocess.run(
                [pdflatex, '-interaction=nonstopmode', '-halt-on-error',
                 name + '.tex'], cwd=folder, capture_output=True, text=True,
                timeout=600)
        except (OSError, subprocess.SubprocessError) as exc:
            log(f'pdflatex could not run: {exc}', 'warn')
            return False
        if done.returncode != 0:
            lines = [line for line in (done.stdout or '').splitlines()
                     if line.startswith('!') or line.startswith('l.')]
            tail = ' | '.join(lines[:4]) or (done.stdout or '')[-300:]
            log(f"pdflatex stopped on {os.path.join(folder, name)}.tex:"
                f' {tail}', 'warn')
            return False
    return os.path.exists(os.path.join(folder, name + '.pdf'))


def render(outdir: str, config: Optional[Dict] = None,
          lbl_dir: Optional[str] = None, out: Optional[str] = None,
          stars: Optional[Sequence[str]] = None) -> Optional[str]:
    """Write the run's LaTeX report and compile it. Returns the PDF, or None.

    `outdir` is the run's folder. The report is written in <outdir>/report
    and copied to the run's own PDF name, <object>_<tag>.pdf, where the window
    and the run's last line look for it.
    """
    outdir = os.path.abspath(outdir)
    pdflatex = find_pdflatex()
    if pdflatex is None:
        log('no pdflatex found, so the report stays the bound PDF of the'
            ' figures. For the full report, install a TeX distribution (TeX'
            ' Live, MiKTeX or MacTeX) and put its pdflatex on the PATH, or'
            ' set LBL_PDFLATEX to the full path of pdflatex', 'warn')
        return None
    if config is None:
        config_path = os.path.join(outdir, 'resolved_config.yaml')
        with open(config_path, encoding='utf-8') as handle:
            config = yaml.safe_load(handle)
    folder = os.path.join(outdir, 'report')
    os.makedirs(os.path.join(folder, 'figures'), exist_ok=True)
    tag = os.path.basename(outdir)
    from .naming import report_name
    name = report_name(config['input'].get('object') or 'run', tag,
                       (config.get('provenance') or {}).get('run_hash'))
    out = out or os.path.join(outdir, name + '.pdf')

    manifest = read_manifest(folder)
    if manifest is None and os.path.exists(out):
        log(f'no report folder in {outdir}: cutting the bound PDF along its'
            ' bookmarks to write one', 'info')
        # the report is about to take its name: the old one is kept whole,
        # so that writing a run's report again can always be undone
        kept = os.path.join(folder, 'bound_before_the_report.pdf')
        if not os.path.exists(kept):
            shutil.copyfile(out, kept)
            log(f'  the bound PDF as it was is kept: {kept}', 'info')
        manifest = {'figures': split_bundle(out, folder), 'failures': [],
                    'run': run_rows(outdir)}
        write_manifest(folder, manifest)

    stars = stars or stars_of(outdir, config)
    # <root>[/_name]/<object>/<tag>, or <root>[/_name]/joint/<A+B>/<tag>
    above = os.path.dirname(os.path.dirname(outdir))
    joint = os.path.basename(above) == 'joint'
    run_name = os.path.basename(os.path.dirname(above) if joint else above)
    tree = find_tree(config, outdir, lbl_dir)
    from .lbl import object_names
    results, sections, missing = [], [], []
    facts = {star: star_facts(star, config, folder) for star in stars}
    planets = {}
    # the template each star was measured against: the corrected object
    #   follows the star when it was its own, else keeps the other star's
    against = comparisons(config, stars)
    # the nights of the velocity statistics, cut at local noon at the
    #   instrument's observatory
    from .nights import run_longitude
    longitude = run_longitude(config, need="the report's nightly statistics")
    series = []
    for star in stars:
        before_name, after_name = object_names(config, star, tag)
        own = against[star] == star
        after_against = after_name if own else against[star]
        before = load(tree, before_name, 'delivered', against[star],
                      longitude)
        after = load(tree, after_name, 'corrected', after_against, longitude)
        # the report opens on the velocity series, the corrected one when
        #   LBL has measured it
        if after is not None or before is not None:
            series.append((star, after if after is not None else before))
        if before is None or after is None:
            missing.append((star, rdb_file(tree, before_name, against[star])
                            if before is None else
                            rdb_file(tree, after_name, after_against)))
            continue
        before, after = common(before, after)
        # whose velocities these are, for the figures' own titles
        before['star'] = after['star'] = star
        if before['t'].size < 4:
            missing.append((star, 'fewer than four exposures in common'))
            continue
        known, status = known_planets(outdir, config, star, joint,
                                      facts[star], folder)
        # AN INJECTION TEST: its signals fitted with the star's planets,
        #   last, and what was recovered of them said (injection_section)
        known = with_injected(known, injected_planets(tree, star))
        planets[star] = (known, status)
        import zlib
        numbers = star_numbers(
            before, after, [planet['period'] for planet in known],
            seed=zlib.crc32(star.encode()) & 0xffffffff)
        numbers['planet_names'] = [planet.get('short') or planet['name']
                                   for planet in known]
        numbers['planets_known'] = known
        before['fits'] = {'before': numbers['before'].get('bias'),
                          'after': numbers['after'].get('bias')}
        newest = newest_input(outdir, star, joint)
        stale = newest is not None and after['mtime'] < newest
        results.append((star, numbers, stale))
        sections.append(velocity_section(star, before, after, numbers, folder,
                                         stale))

    for star in stars:
        if star not in planets:
            known, status = known_planets(outdir, config, star, joint,
                                          facts[star], folder)
            planets[star] = (with_injected(known,
                                           injected_planets(tree, star)),
                             status)
    # THE VELOCITY SERIES FIRST, right after the contents: what one opens a
    #   report for
    body = series_section(series, folder)
    star_word = 's' if len(stars) > 1 else ''
    body.append(f'\\section{{The star{star_word}}}\n')
    them_word = 'them' if len(stars) > 1 else 'it'
    body.append('As SIMBAD describes'
                f" {them_word}, found from the names in the spectra's"
                ' headers and the folder\'s own.\n')
    for star in stars:
        body.append(star_table(star, facts[star], planets[star]))
    body.append('\\section{Summary}\n')
    if results:
        body.append('One table per star: the delivered and corrected'
                    ' velocities LBL measured, on the exposures both'
                    ' have. The last'
                    ' column says which way each number went: \\gain{gain}'
                    ' or \\loss{loss} where lower is better,'
                    ' \\watch{changed} where the correction should have'
                    ' changed nothing.\n')
        for star, numbers, _stale in results:
            better, worse, moved = verdict_lines(numbers)
            items = []
            if better:
                items.append(f"\\item \\gain{{Better}}: {', '.join(better)}.")
            if worse:
                items.append(f"\\item \\loss{{Worse}}: {', '.join(worse)}.")
            if moved:
                joined = '; '.join(moved)
                items.append('\\item \\watch{Changed where nothing should}:'
                             f' {joined}.')
            note = activity_note(numbers)
            if note:
                items.append(f'\\item {note}')
            body.append(f'\\subsection*{{{tex(star)}}}\n')
            if items:
                joined_items = '\n'.join(items)
                body.append('\\begin{itemize}\n'
                            f'{joined_items}\n\\end{{itemize}}\n')
            body.append(observations_table(star, numbers))
            body.append(summary_table(star, numbers))
    for star, why in missing:
        body.append(f'\\muted{{{tex(star)}: no velocities to compare yet'
                    f' ({tex(why)}).}}\n\n')
    if sections:
        body.append('\\clearpage\n\\section{Velocities}\n')
        body.extend(sections)
    body.append(run_section(config, manifest, folder))
    body.append('\\clearpage\n')
    body.append(correction_section(
        manifest, (manifest or {}).get('windows')
        or (config.get('output') or {}).get('windows') or (),
        folder=folder, name=' + '.join(stars)))
    body.append(failure_section(manifest))
    body.append(parameters_appendix(config, folder))

    two_frame = config.get('twoframe') or {}
    from .config import describe_star
    frozen = ''
    if two_frame.get('earth_basis'):
        try:
            from .basis import Basis
            described = Basis(two_frame['earth_basis']).describe()
            frozen = f', FROZEN: those of {described}'
        except Exception:                                 # noqa: BLE001
            frozen = f", FROZEN: those of {two_frame['earth_basis']}"
    basis_words = (f"one observer basis for {', '.join(stars)}"
                   if len(stars) > 1 else f'on {stars[0]} alone')
    what = (f"{describe_star(two_frame.get('n_star', 0))};"
            f" {two_frame.get('n_earth', 0)} observer components divided"
            f' out of the spectra{frozen}; {basis_words}')
    named = [f'{star} ({star_label(facts[star])})'
             if star_label(facts[star]) else star for star in stars]
    abstract = [tex(f"Two-frame PCA correction of {' and '.join(named)}:"
                    f' {what}.')]
    abstract.extend(star_headline(star, numbers)
                    for star, numbers, _ in results)
    if not results:
        abstract.append('LBL has not measured this run yet, so the report'
                        ' shows the correction and not its effect on the'
                        ' velocities.')
    if any(stale for _, _, stale in results):
        abstract.append(
            '\\watch{Some velocities predate the corrected spectra;'
            ' see their section.}')

    with open(TEMPLATE, encoding='utf-8') as handle:
        document = handle.read()
    now = datetime.datetime.now().astimezone()
    run_tag = (f", {run_name.lstrip('_')}" if run_name.startswith('_')
              else '')
    subtitle = f'PCA2D run {tag}{run_tag}'
    fill = {
        'TITLE': tex(' + '.join(stars)),
        'SUBTITLE': tex(subtitle),
        # the date, and under it the time to the second: two reports of one
        # day are told apart by it
        'DATE': (f"{tex(now.date().isoformat())}\\\\\n{{\\small written at"
                f" {tex(now.strftime('%H:%M:%S %Z (UTC%z)'))}}}"),
        'RUNHEAD': tex(f"{' + '.join(stars)}, {tag}"),
        'ABSTRACT': '\n\n'.join(abstract),
        'PRELIMINARY': '',
        'BODY': ''.join(body),
    }
    # PRELIMINARY: a red warning sign on every figure (lbl.report.stamp), so
    #   that none is pasted into a paper as it is, and why, under the
    #   abstract
    from lbl.report import stamp
    try:
        stamp.write_sign(os.path.join(folder, 'figures'))
        fill['PRELIMINARY'] = stamp.explanation('figures/' + stamp.SIGN_NAME)
    except Exception as exc:                              # noqa: BLE001
        log(f'the Preliminary sign could not be drawn ({exc})', 'warn')
    for key, value in fill.items():
        document = document.replace(f'<<{key}>>', value)
    if fill['PRELIMINARY']:
        document = stamp.stamp_tex(document, folder)
    tex_path = os.path.join(folder, name + '.tex')
    with open(tex_path, 'w', encoding='utf-8') as handle:
        handle.write(document)
    if not compile_tex(folder, name, pdflatex):
        return None
    shutil.copyfile(os.path.join(folder, name + '.pdf'), out)
    star_suffix = '' if len(results) == 1 else 's'
    log(f'report written: {out} ({len(results)} star{star_suffix} with'
        ' velocities)', 'value')
    return out


def parse_args(
        argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog='python -m lbl.pca2d.texreport', description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True,
                        help="the run's folder: <output root>/<object>/<tag>")
    parser.add_argument('--lbl-dir', default=None,
                        help="LBL's tree, when the run's configuration does"
                             ' not say where it is')
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    done = render(args.run, lbl_dir=args.lbl_dir)
    return 0 if done else 1


if __name__ == '__main__':
    raise SystemExit(main())
