#!/usr/bin/env python
"""Everything a run produced, as ONE multipage PDF.

    python -m lbl.pca2d.figures.bundle --config outputs/<object>/<tag>/resolved_config.yaml \
        --cube cache/cube_tfits_<key> --outdir outputs/<object>/<tag>

Scattering forty PDFs across three directories makes them hard to look at in
order, hard to send, and easy to compare across runs by accident: two files
with the same name in two directories are one careless click apart. A run
leaves one document.

It opens with what was actually run, not what a config file says today: the
resolved parameters, after the package defaults are merged in, as plain
selectable text you can copy back into a YAML. Then the figures, grouped, with
PDF bookmarks so the sections are one click away.

The individual figures are built into a temporary directory and removed once
they are bound in. Pass --keep to leave them.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.backends.backend_pdf import PdfPages
try:
    from pypdf import PdfReader, PdfWriter
except ImportError:                                       # pragma: no cover
    # PYPDF ONLY BINDS. Without it every figure is still drawn and the LaTeX
    # report (texreport) still holds them all; only the bound copy is missing.
    # An installation without pypdf must not stop the figures stage here.
    PdfReader = PdfWriter = None

HERE = os.path.dirname(os.path.abspath(__file__))
# No sys.path edit here. The CLI imports this module in-process, so a path
# edit made here would apply to the whole pipeline: with the pca2d/ directory
# at the head of the path, the name `lbl` would mean pca2d/lbl.py and not the
# LBL package, and every relative import of the package would fail ("attempted
# relative import with no known parent package"). The install is what makes
# the package importable.

from lbl.pca2d.config import cache_key, load_config, spectra_dir  # noqa: E402
from lbl.pca2d.logger import log                              # noqa: E402

#: what a figure says when it drew less than it was asked for. Reported even
#: though the figure succeeded: a page that is not there is not an error anybody
#: notices.
SKIPPED = re.compile(r'\bskipped\b|\bnot drawn\b|\bnothing to draw\b')

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    formatter_class = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=formatter_class)
    parser.add_argument('--config', required=True)
    parser.add_argument('--cube', required=True)
    parser.add_argument('--outdir', required=True,
                         help="the fit's output directory; fit.npz is read"
                              " from it and the bundle is written into it")
    parser.add_argument('--windows', nargs='*', default=None,
                         help="centre:width in nm; default: the"
                              " configuration's output.windows (the"
                              " instrument's PCA2D_WINDOWS)")
    parser.add_argument('--source-dir', default=None)
    parser.add_argument('--out', default=None,
                         help='default: <outdir>/<object>_<tag>.pdf')
    parser.add_argument('--keep', action='store_true',
                         help='leave the individual figures on disk as'
                              ' well')
    return parser.parse_args(argv)


def wrap(text: str, width: int = 96) -> List[str]:
    """Break long lines so nothing runs off the page."""
    out = []
    for line in text.splitlines():
        while len(line) > width:
            cut = line.rfind(' ', 0, width)
            cut = cut if cut > width // 2 else width
            out.append(line[:cut])
            line = '  ' + line[cut:].lstrip()
        out.append(line)
    return out


def text_pages(pdf: Any, title: str, body: str, per_page: int = 62,
               size: float = 7.0) -> None:
    """`body` as selectable monospace text, paginated."""
    lines = wrap(body)
    for start in range(0, len(lines), per_page):
        chunk = lines[start:start + per_page]
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.06, 0.965,
                 title if start == 0 else title + ' (continued)',
                 fontsize=11, weight='bold', va='top')
        fig.text(0.06, 0.93, '\n'.join(chunk), fontsize=size, va='top',
                 family='monospace', linespacing=1.35)
        pdf.savefig(fig)
        plt.close(fig)


def clear_figures(folder: str) -> int:
    """Remove the report's figures of a previous run of this stage.

    Not the hidden files whose names start with a dot: on some file systems
    every file has a companion `._name.pdf` that goes when `name.pdf` does,
    and removing it afterwards would raise FileNotFoundError. A file that
    another process took in the meantime is not a reason to lose a stage
    either: the point is an empty folder, and what is already gone is gone.
    """
    if not os.path.isdir(folder):
        return 0
    removed = 0
    for name in sorted(os.listdir(folder)):
        if not name.endswith('.pdf') or name.startswith('.'):
            continue
        try:
            os.remove(os.path.join(folder, name))
            removed += 1
        except OSError:
            continue
    return removed


def object_name(config: Dict[str, Any],
                args: argparse.Namespace) -> str:
    """What to call this run.

    `input.object` when it is set, and otherwise the output directory's
    parent or the config file's own stem. The source directory's basename
    only as a last resort: it is often the same for every target (`tfiles`,
    say), and a bundle would come out called that.
    """
    named = config['input'].get('object')
    if named:
        return str(named)
    # outputs/<object>/<tag> is where this is being written, so the parent of
    # the output directory names the object. Tried before the config file's
    # stem, which is "config" whenever the generic config.yaml is used
    # directly, and before the source directory's basename, which is often
    # the same for every target.
    parent = os.path.basename(os.path.dirname(os.path.normpath(args.outdir)))
    if parent and parent not in ('', '.', 'outputs'):
        return parent
    stem = os.path.splitext(os.path.basename(args.config))[0]
    if stem and stem != 'config':
        return stem
    return os.path.basename(os.path.normpath(spectra_dir(config)))


def summary(config: Dict[str, Any], args: argparse.Namespace,
           fit: Optional[Any]) -> str:
    """The few numbers a reader wants before anything else, as text."""
    rows = summary_rows(config, args, fit)
    width = max(len(key) for key, _ in rows)
    head = '\n'.join(f'{key:<{width}}   {value}' for key, value in rows)
    return head + settings_block(config)


def summary_rows(config: Dict[str, Any], args: argparse.Namespace,
                 fit: Optional[Any]) -> List[Tuple[str, Any]]:
    """[(what, value)] of the run: the report's table and the text above."""
    two_frame = config['twoframe']
    rows = []
    rows.append(('object', object_name(config, args)))
    rows.append(('source', spectra_dir(config)))
    key = cache_key(config)
    here = os.path.basename(os.path.normpath(args.cube))
    rows.append(('cube', here))
    rows.append(("this config's cube key", key + (
        '' if key in here else
        '   <-- DOES NOT MATCH THE CUBE ABOVE. The cache key hashes the'
        ' configuration, not the data, so a config edited after the cube was'
        ' built points somewhere else. Every figure below came from the cube'
        ' named above.')))
    rows.append(('domain', '{:.1f} to {:.1f} nm at dv = {:.2f} km/s'.format(
        config['domain']['wave_min'], config['domain']['wave_max'],
        config['domain']['dv'])))
    rows.append(('high-pass',
                 'savgol, {} samples ({:.1f} km/s), order {}, {}'.format(
                     config['highpass']['window'],
                     config['highpass']['window']
                     * float(config['domain']['dv']),
                     config['highpass']['polyorder'],
                     config['highpass']['mode'])))
    rows.append(('components', '{} star + {} observer'.format(
        two_frame['n_star'], two_frame['n_earth'])))
    rows.append(('nightly stacking',
                 str(config['input'].get('nightly_stack'))))
    if fit is not None:
        dim_rows = int(np.asarray(fit['a']).shape[0])
        rows.append(('rows fitted', '{}'.format(dim_rows)))
        chi2n = (float(fit['chi2_null'])
                 if 'chi2_null' in fit.files else np.nan)
        chi2b = (float(fit['chi2_best'])
                 if 'chi2_best' in fit.files else np.nan)
        if np.isfinite(chi2n) and chi2n > 0:
            rows.append(('weighted variance removed',
                         '{:.2f}%'.format(100 * (1 - chi2b / chi2n))))
        star_power = (np.asarray(fit['power_star'])
                      if 'power_star' in fit.files else None)
        earth_power = (np.asarray(fit['power_earth'])
                       if 'power_earth' in fit.files else None)
        if star_power is not None and np.isfinite(chi2n) and chi2n > 0:
            rows.append(('star block shares',
                         np.array2string(100 * star_power / chi2n,
                                          precision=2)))
            rows.append(('observer block shares',
                         np.array2string(100 * earth_power / chi2n,
                                          precision=2)))
        if 'rejected' in fit.files:
            rows.append(('rejected by the MAD cut',
                         '{}'.format(int(np.asarray(fit['rejected']).sum()))))
    return rows


def settings_block(config: Dict[str, Any]) -> str:
    """Every window setting and the command, as the text pages print them."""
    # Every setting the window can change, all of them, whether or not it was
    # touched. A report that names only the settings that differ from some
    # default makes the reader guess what the default was; a report that names
    # only the ones above cannot tell a (dF/dv)^2 run from a flux run on its
    # own front page.
    from ..config import WINDOW_SETTINGS, setting_value
    keys = [path for path, _what in WINDOW_SETTINGS]
    key_width = max(len(key) for key in keys)
    said = []
    for path, what in WINDOW_SETTINGS:
        value = setting_value(config, path)
        if isinstance(value, (list, tuple)):
            value = ', '.join(str(item) for item in value)
        said.append('  {:<{w}}  {:<9}   {}'.format(
            path, str(value), what, w=key_width))
    block = ('\n\nEVERY SETTING THE WINDOW CAN SET, AND WHAT THIS RUN USED\n'
             + '\n'.join(said))

    # and the command it was actually given, which the settings above cannot
    # show: they are the outcome, not the request
    command = (config.get('provenance') or {}).get('command')
    if command:
        block += '\n\nTHE COMMAND THIS RUN WAS GIVEN\n  ' + command
    else:
        block += ('\n\nTHE COMMAND THIS RUN WAS GIVEN\n  not recorded: the'
                  " run's configuration has no provenance.command")
    return block


def periodogram_args(python_exe: str, script: str, fit_path: str, out: str,
                     config: Dict[str, Any]) -> List[str]:
    """The periodogram's command, carrying the periods a component must not
    vary at.

    That is what makes the figure a check rather than a picture: a basis
    component varying at a planet's period subtracts that planet out of the
    spectra, the velocities come back cleaner BECAUSE the signal is gone, and
    nothing in the residuals looks wrong. Without the periods, the question
    the figure exists to answer is never put to it. The periods are
    published values, per object, under objects.<NAME>.target.
    """
    known = config.get('target') or {}
    argv = [python_exe, script, '--fit', fit_path, '--out', out]
    if known.get('planets'):
        # every digit the archive gives: truncating a period is how a
        # marked line lands beside the peak instead of on it
        argv += ['--planets',
                 *['{:.10g}'.format(float(planet))
                   for planet in known['planets']]]
    if known.get('prot'):
        argv += ['--prot', '{:.10g}'.format(float(known['prot']))]
    return argv


def run(cmd: List[str], failures: List[Any]) -> bool:
    """Run one diagnostic, and say so if it fails rather than dying.

    The second argument is the list of failures to append to. It is not
    called `log`: that would shadow the logger every call in here goes
    through, and a failing figure would raise TypeError instead of being
    written to the bundle's last page.
    """
    log('   ' + ' '.join(os.path.basename(part) if part.endswith('.py')
                         else part for part in cmd[:4]) + ' ...')
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        failures.append((' '.join(cmd),
                         (result.stderr or result.stdout
                          or '').strip()[-400:], False))
        log("      failed, see the bundle's last page")
    else:
        # A figure that SUCCEEDS can still have drawn less than it was asked
        # for (a window skipped for "too few rows", say), and it says so only
        # in its own output, which nothing else shows when it exits with no
        # error: the report would just have fewer pages than windows. Those
        # lines are picked out of its output and reported.
        for line in (result.stdout or '').splitlines():
            if SKIPPED.search(line):
                log('   ' + line.split('| ', 1)[-1].strip(), 'warn')
                failures.append((' '.join(cmd[:4]) + ' ...',
                                 line.strip(), True))
    return result.returncode == 0


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    fit_path = os.path.join(args.outdir, 'fit.npz')
    fit = np.load(fit_path) if os.path.exists(fit_path) else None
    obj = object_name(config, args)
    tag = os.path.basename(os.path.normpath(args.outdir))
    from lbl.pca2d.naming import report_name
    out = args.out or os.path.join(args.outdir, report_name(
        obj, tag, (config.get('provenance') or {}).get('run_hash')
        ) + '.pdf')
    tmp = tempfile.mkdtemp(prefix='bundle_')
    failures: List[Any] = []

    # ---- the figures ---------------------------------------------------
    python_exe = sys.executable
    script_path = lambda name: os.path.join(HERE, name)       # noqa: E731
    log('  building the figures')
    # the correct stage's own options, so panels 3 and 6 show what the files
    # actually have divided out, and panels 3 and 5 in yellow what they will
    # have masked (imported here: cli imports this module)
    from ..cli import clip_args, shrink_args
    windows = (args.windows if args.windows is not None
               else (config.get('output') or {}).get('windows') or [])
    if windows:
        run([python_exe, script_path('sequence.py'), '--cube', args.cube,
             '--fit', fit_path, '--windows', *windows, '--source-dir',
             args.source_dir or spectra_dir(config),
             '--out', os.path.join(tmp, 'sequence.pdf'),
             *shrink_args(config),
             *clip_args(config, quiet=True)], failures)
    else:
        log('  no wavelength window for this instrument (its PCA2D_WINDOWS):'
            ' no sequence figure', 'warn')
    run([python_exe, script_path('weight_spectrum.py'), '--cube', args.cube,
         '--fit', fit_path,
         '--out', os.path.join(tmp, 'weights.pdf')], failures)
    # which exposures each row of the fit holds: the nights, and the BERV
    # bundles a night was cut into (input.bundle_*)
    inp = config.get('input') or {}
    limits = []
    for flag, key in (('--berv', 'bundle_berv'),
                      ('--minutes', 'bundle_minutes'),
                      ('--max', 'bundle_max')):
        if inp.get(key) not in (None, '', False):
            limits += [flag, str(inp[key])]
    run([python_exe, script_path('berv_bundles.py'), '--cube', args.cube,
         '--title', str(obj),
         '--out', os.path.join(tmp, 'bundles.pdf'), *limits], failures)
    run(periodogram_args(python_exe, script_path('coeff_periodogram.py'),
                         fit_path, os.path.join(tmp, 'periodogram.pdf'),
                         config), failures)
    run([python_exe, script_path('ancillary_time.py'), '--cube', args.cube,
         '--fit', fit_path,
         '--title', str(obj), '--out', os.path.join(tmp, 'ancillary.pdf')],
        failures)
    # Only scripts that take --windows are used, so the cube is loaded once per
    # script and not once per window. A script run once per window costs a
    # full cube read each time, gigabytes for a large campaign, multiplied by
    # the number of windows; sequence.py shows the whole chain for every
    # window in one read, and the stacks show the rest.
    per_window: List[Tuple[str, str]] = []

    # ---- the front matter ----------------------------------------------
    front = os.path.join(tmp, '_front.pdf')
    with PdfPages(front) as pdf:
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.5, 0.62, obj, fontsize=34, ha='center', weight='bold')
        fig.text(0.5, 0.565, 'two-frame weighted PCA, {}'.format(tag),
                 fontsize=13, ha='center', color='0.3')
        fig.text(0.5, 0.52, '{} star + {} observer components'.format(
            config['twoframe']['n_star'], config['twoframe']['n_earth']),
                 fontsize=11, ha='center', color='0.3')
        # the code that drew this report; the run's own is in its parameters
        from ..provenance import stamp as code_stamp
        fig.text(0.5, 0.49, 'drawn by pca2d {}'.format(code_stamp()),
                 fontsize=9, ha='center', color='0.5')
        pdf.savefig(fig)
        plt.close(fig)
        text_pages(pdf, 'What was run', summary(config, args, fit), size=8.5)
    params = os.path.join(tmp, '_parameters.pdf')
    with PdfPages(params) as pdf:
        text_pages(pdf,
                   'Parameters, as resolved (copy this back into a YAML)',
                   yaml.safe_dump(config, sort_keys=False,
                                  default_flow_style=False, width=94))

    # ---- bind ------------------------------------------------------------
    order = [('Front matter', front)]
    # then the campaign itself, before any model: every quantity the
    # correlations are measured against, over time
    order.append(('Every quantity of the correlations, against time',
                  os.path.join(tmp, 'ancillary.pdf')))
    order.append(('Parameters', params))
    # the whole chain first, one page per window: it is the overview every
    # other figure is a detail of
    order.append(('The rows of the fit: nights and BERV bundles',
                  os.path.join(tmp, 'bundles.pdf')))
    order.append(('The sequence, step by step',
                  os.path.join(tmp, 'sequence.pdf')))
    order.append(('Variance', os.path.join(args.outdir, 'variance.pdf')))
    # not the basis vectors: nine curves over half a million samples is a page
    # nobody can read, and what each component DOES is on the two pages that
    # follow, the coefficients against time and against everything measurable
    order.append(('Coefficients against time',
                  os.path.join(args.outdir, 'coefficients_vs_time.pdf')))
    order.append(('Correlations',
                  os.path.join(args.outdir, 'correlations.pdf')))
    order.append(('Coefficient periodogram',
                  os.path.join(tmp, 'periodogram.pdf')))
    order.append(('Weight spectrum', os.path.join(tmp, 'weights.pdf')))
    # no "one exposure, before and after" pages: the sequence's own flux
    # panel shows exposures before and after, in every window
    order.extend(per_window)

    page = 0
    bound = 0
    broke = [failure for failure in failures
             if not (len(failure) > 2 and failure[2])]
    skipped = [failure for failure in failures
               if len(failure) > 2 and failure[2]]
    if PdfWriter is None:
        msg = ('pypdf is not installed (pip install pypdf): the figures'
               ' are not bound into {}, and the report written by LaTeX'
               ' holds them all')
        margs = [out]
        log(msg.format(*margs), 'warn')
    else:
        writer = PdfWriter()
        for title, path in order:
            if not os.path.exists(path):
                continue
            try:
                reader = PdfReader(path)
            except Exception as exc:                          # noqa: BLE001
                failures.append((path, str(exc)))
                continue
            writer.add_outline_item(title, page)
            for pdf_page in reader.pages:
                writer.add_page(pdf_page)
                page += 1
            bound += 1
        broke = [failure for failure in failures
                 if not (len(failure) > 2 and failure[2])]
        skipped = [failure for failure in failures
                   if len(failure) > 2 and failure[2]]
        if failures:
            note = os.path.join(tmp, '_failures.pdf')
            body = []
            if broke:
                body.append('FAILED\n' + '\n\n'.join(
                    '{}\n    {}'.format(command_str, error_str)
                    for command_str, error_str, *_ in broke))
            if skipped:
                # not errors: a figure deciding it had nothing to draw there. Said
                # out loud all the same, because a page that is not in the report is
                # not something anybody notices missing.
                body.append('NOT DRAWN, AND WHY\n'
                            + '\n\n'.join(
                                '{}\n    {}'.format(command_str, error_str)
                                for command_str, error_str, *_ in skipped))
            with PdfPages(note) as pdf:
                text_pages(pdf, 'What did not build', '\n\n'.join(body))
            reader = PdfReader(note)
            writer.add_outline_item('What did not build', page)
            for pdf_page in reader.pages:
                writer.add_page(pdf_page)
                page += 1

        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        with open(out, 'wb') as file_handle:
            writer.write(file_handle)

    # The report's own copy of every figure, and what it needs to be written
    # again after LBL, when the velocities exist (texreport). Taken before the
    # loose figures below are removed, since some of them are among these.
    from .. import texreport
    folder = os.path.join(args.outdir, 'report')
    old = os.path.join(folder, 'figures')
    clear_figures(old)
    texreport.write_manifest(folder, {
        'object': obj, 'tag': tag, 'cube': args.cube,
        'windows': [str(window_it) for window_it in windows],
        'figures': texreport.keep_figures(order, folder),
        'failures': [{'what': failure[0], 'why': failure[1],
                      'skipped': bool(len(failure) > 2 and failure[2])}
                     for failure in failures],
        'run': [[key, str(value)]
                for key, value in summary_rows(config, args, fit)
                if str(value).strip() not in ('[]', '')],
    })

    # A run leaves ONE document. The figures the fit itself wrote into the
    # output directory are pages of it, and leaving them beside it is how
    # a directory fills with forty files that disagree about which run they
    # came from. The CSVs stay: they are data, not pages.
    if not args.keep:
        removed = 0
        for _title, path in order:
            if (path.startswith(os.path.abspath(args.outdir))
                    or os.path.dirname(os.path.abspath(path))
                    == os.path.abspath(args.outdir)) and path != out:
                try:
                    os.remove(path)
                    removed += 1
                except OSError:
                    pass
        if removed:
            msg = ('  folded {} loose figures into the bundle and'
                   ' removed them')
            margs = [removed]
            log(msg.format(*margs))
    if args.keep:
        keep = os.path.join(args.outdir, 'figures')
        shutil.rmtree(keep, ignore_errors=True)
        shutil.copytree(tmp, keep)
        log('  individual figures kept in {}'.format(keep))
    shutil.rmtree(tmp, ignore_errors=True)
    if PdfWriter is None:
        msg = ('figures drawn and kept for the report in {}, not bound'
               ' (no pypdf)')
        margs = [folder]
        log(msg.format(*margs))
        return None
    msg = 'wrote {}: {} pages from {} figures{}{}'
    margs = [
        out, page, bound,
        ', {} failed'.format(len(broke)) if broke else '',
        ', {} window{} not drawn'.format(
            len(skipped), '' if len(skipped) == 1 else 's')
        if skipped else '']
    log(msg.format(*margs))
    return None


if __name__ == '__main__':
    main()
