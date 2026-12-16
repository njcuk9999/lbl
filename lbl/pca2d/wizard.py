"""Check a configuration before it costs twenty minutes, and fill it in
if not.

Two entry points. `validate` returns every problem it can find without
reading more than one spectrum: paths that do not exist, a glob that
matches nothing, a wavelength range that misses the data, component
counts that outnumber the spectra. `run_wizard` asks for the missing
values one at a time, re-checking each answer as it is given, and
writes the file back.

The checks are deliberately concrete. `pattern: "*t.fits"` is not
validated by looking at the string; it is validated by expanding it
and counting files, then opening the first one. A configuration that
passes here has been tried against the actual data, not merely parsed.
"""

from __future__ import annotations

import glob
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import spectra_dir
from .logger import log

PLACEHOLDER = 'REPLACE_ME'

# what a spectrograph can plausibly ask for; a value outside these is not
# forbidden, it is questioned
SANE = {
    'wave_nm': (300.0, 30000.0),
    'dv_kms': (0.01, 20.0),
    'components': (0, 50),
    'iters': (1, 500),
    'max_mad': (0.0, 100.0),
}


def _is_placeholder(value: Any) -> bool:
    return isinstance(value, str) and PLACEHOLDER in value


def _files(
        config: Dict[str, Any]
) -> Tuple[Optional[str], Optional[List[str]]]:
    root = config['input'].get('directory')
    pattern = config['input'].get('pattern') or '*'
    if not root or _is_placeholder(root):
        return None, None
    directory = spectra_dir(config)
    return directory, sorted(glob.glob(os.path.join(directory, pattern)))


def probe_files(config: Dict[str, Any],
                max_open: int = 1) -> Optional[Dict[str, Any]]:
    """Open the first matching file and report what it actually contains.

    Returns a dict, or None if nothing could be opened. This is what turns
    "the pattern looks fine" into "the pattern points at 782 readable files
    covering 972 to 1919 nm".
    """
    from .io import robust_open

    directory, paths = _files(config)
    if not paths:
        return None
    out: Dict[str, Any] = {'n_files': len(paths), 'first': paths[0],
                           'directory': directory}
    from . import readers as _readers
    # A T.FITS IS NOT THE ONLY VALID SPECTRUM. An instrument read through
    # its LBL class has no wavelength extension of the t.fits kind: its
    # solution can be a table with another name, and the file itself need
    # not even be FITS (MaroonX is .hd5). Asking the reader the
    # configuration names for the grid therefore checks the same thing for
    # all of them, and much more than an extension name: that the file opens,
    # that LBL's class recognises it and that wavelengths come out of it.
    # Only the explicit native (tfits) path needs a raw FITS open at all.
    out['bridged'] = not _readers.reads_natively(config)
    if not out['bridged']:
        try:
            with robust_open(paths[0]) as hdulist:
                out['extensions'] = [hdu_it.name for hdu_it in hdulist]
                out['object'] = hdulist[0].header.get('OBJECT')
        except Exception as exc:                              # noqa: BLE001
            out['error'] = '{}: {}'.format(type(exc).__name__, exc)
            return out
    try:
        if out['bridged']:
            payload = _readers.read_any(paths[0], config)
            wave = np.asarray(payload['wave'], dtype=float)
            out['object'] = payload['meta'].get('object')
        else:
            # the instrument's wavelength extension (PCA2D_TFITS_EXTENSIONS)
            ext = (config.get('input') or {}).get('extensions') or {}
            if (not ext.get('wave')
                   or ext['wave'] not in set(out['extensions'])):
                out['no_wave'] = ext.get('wave') or '(none named)'
                return out
            from .tfits import extensions_for
            with robust_open(paths[0]) as hdulist:
                _, e_wave, _, _ = extensions_for(hdulist, ext)
                wave = np.asarray(hdulist[e_wave].data, dtype=float)
        wave = np.atleast_2d(wave)
        finite = wave[np.isfinite(wave) & (wave > 0)]
        if finite.size:
            out['wave_min'] = float(finite.min())
            out['wave_max'] = float(finite.max())
        out['n_orders'] = wave.shape[0]
    except Exception as exc:                                  # noqa: BLE001
        out['error'] = '{}: {}'.format(type(exc).__name__, exc)
    return out


def validate(
        config: Dict[str, Any], probe: bool = True
) -> Tuple[List[Tuple[str, str]], Optional[Dict[str, Any]]]:
    """Every problem worth stopping for. Returns a list of (key, message)."""
    problems: List[Tuple[str, str]] = []

    def bad(key: str, message: str) -> None:
        problems.append((key, message))

    directory, paths = _files(config)
    if directory is None:
        bad('input.directory', 'not set (still {})'.format(PLACEHOLDER))
    elif not os.path.isdir(directory):
        bad('input.directory', '{!r} is not a directory'.format(directory))
    elif not paths:
        bad('input.pattern', '{!r} matches no file in {}'.format(
            config['input'].get('pattern'), directory))

    info = probe_files(config) if (probe and paths) else None
    if info and info.get('error'):
        bad('input.pattern',
            'the first match does not open: {}'.format(info['error']))
    elif info and info.get('no_wave'):
        bad('input.pattern', '{} has no {} extension, the wavelengths the'
            " instrument's PCA2D_TFITS_EXTENSIONS names: is it a file of"
            ' this instrument and data source?'.format(
                os.path.basename(info['first']), info['no_wave']))

    dom = config['domain']
    wave_lo, wave_hi = dom.get('wave_min'), dom.get('wave_max')
    if (not isinstance(wave_lo, (int, float))
            or not isinstance(wave_hi, (int, float))):
        bad('domain.wave_min/max', 'not both numbers')
    elif wave_lo >= wave_hi:
        bad('domain.wave_min', '{:.1f} is not below wave_max {:.1f}'.format(
            wave_lo, wave_hi))
    elif not (SANE['wave_nm'][0] <= wave_lo < wave_hi <= SANE['wave_nm'][1]):
        bad('domain.wave_min/max', '{:.1f}-{:.1f} nm is outside {:g}-{:g} nm'
            .format(wave_lo, wave_hi, *SANE['wave_nm']))
    elif info and 'wave_min' in info:
        # the domain must actually intersect what the files cover
        if wave_hi <= info['wave_min'] or wave_lo >= info['wave_max']:
            bad('domain.wave_min/max',
                '{:.1f}-{:.1f} nm does not overlap the data, which covers '
                '{:.1f}-{:.1f} nm'.format(wave_lo, wave_hi, info['wave_min'],
                                          info['wave_max']))

    dv_value = dom.get('dv')
    if dom.get('smart_dv'):
        # measured from the first spectrum at load time, so whatever is in
        # domain.dv is not read and is not this function's business
        pass
    elif not isinstance(dv_value, (int, float)) or not (
            SANE['dv_kms'][0] <= dv_value <= SANE['dv_kms'][1]):
        bad('domain.dv', '{!r} is not a sane sampling in km/s ({:g}-{:g})'
            .format(dv_value, *SANE['dv_kms']))

    frame = config['registration'].get('frame')
    if frame != 'observer':
        bad('registration.frame',
            '{!r}; the two-frame fit does its own shifting and needs '
            "'observer'".format(frame))

    twoframe_cfg = config.get('twoframe', {})
    n_star = twoframe_cfg.get('n_star')
    n_earth = twoframe_cfg.get('n_earth')
    for key, value in (('twoframe.n_star', n_star),
                       ('twoframe.n_earth', n_earth)):
        if not isinstance(value, int) or not (
                SANE['components'][0] <= value <= SANE['components'][1]):
            bad(key, '{!r} is not an integer in {:d}-{:d}'.format(
                value, *SANE['components']))
    if isinstance(n_star, int) and isinstance(n_earth, int):
        if n_star + n_earth < 1:
            bad('twoframe.n_star',
                'n_star + n_earth is 0; nothing would be fitted')
        elif paths and n_star + n_earth >= len(paths):
            bad('twoframe.n_star',
                'n_star + n_earth = {:d}, but only {:d} files match; the '
                'fit would be underdetermined'.format(
                    n_star + n_earth, len(paths)))

    iters_value = twoframe_cfg.get('iters')
    if not isinstance(iters_value, int) or not (
            SANE['iters'][0] <= iters_value <= SANE['iters'][1]):
        bad('twoframe.iters',
            '{!r} is not an integer in {:d}-{:d}'.format(
                iters_value, *SANE['iters']))

    mad = twoframe_cfg.get('max_mad')
    if not isinstance(mad, (int, float)) or not (
            SANE['max_mad'][0] <= mad <= SANE['max_mad'][1]):
        bad('twoframe.max_mad',
            '{!r} is not a number in {:g}-{:g} (0 disables the cut)'
            .format(mad, *SANE['max_mad']))
    elif 0 < mad < 3:
        bad('twoframe.max_mad',
            '{:g} is very tight; below about 5 the cut starts removing '
            'whole observing epochs rather than outliers'.format(mad))

    out = config['output'].get('directory')
    if _is_placeholder(out) or not out:
        bad('output.directory', 'not set')

    return problems, info


def report(config: Dict[str, Any]) -> bool:
    """Print what the configuration points at. Returns True if it is usable."""
    problems, info = validate(config)
    if info and not info.get('error'):
        msg = 'input: {:d} files in {}'
        margs = [info['n_files'], info['directory']]
        log(msg.format(*margs), 'value')
        detail = []
        if info.get('object'):
            detail.append('OBJECT={}'.format(info['object']))
        if info.get('n_orders'):
            detail.append('{:d} orders'.format(info['n_orders']))
        if 'wave_min' in info:
            detail.append('{:.1f}-{:.1f} nm'.format(
                info['wave_min'], info['wave_max']))
        if detail:
            log('first file: {}'.format(', '.join(detail)), 'value')
    for key, message in problems:
        log('{}: {}'.format(key, message), 'warn')
    return not problems


# --------------------------------------------------------------------------
# the interactive half
# --------------------------------------------------------------------------
def _ask(question: str, default: Any, cast: Callable[[str], Any],
         check: Optional[Callable[[Any], Optional[str]]] = None) -> Any:
    """One question, repeated until the answer passes `check`."""
    while True:
        shown = '' if default is None else ' [{}]'.format(default)
        try:
            raw = input('  {}{}: '.format(question, shown)).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raise SystemExit('cancelled; nothing was written')
        if not raw and default is not None:
            raw = str(default)
        try:
            value = cast(raw)
        except Exception:                                     # noqa: BLE001
            log('     not a {}, try again'.format(cast.__name__))
            continue
        if check is not None:
            problem = check(value)
            if problem:
                log('     {}'.format(problem))
                continue
        return value


def run_wizard(config: Dict[str, Any], path: str) -> Dict[str, Any]:
    """Ask for what is missing, check each answer, write the file back."""
    import yaml

    print()
    log('This configuration is not ready. Answering the questions below '
        'fills')
    log('it in and writes {}; press Ctrl-C to stop.'.format(path))
    print()

    obj = config['input'].get('object')

    def dir_check(value: str) -> Optional[str]:
        # the answer is the input ROOT; what has to exist is the object's
        # folder under it, which is what every stage will read
        probe = spectra_dir({'input': dict(config['input'],
                                            directory=value)})
        if not os.path.isdir(probe):
            return '{!r} is not a directory'.format(probe)
        return None

    question = ('input root, holding {}/ with the t.fits files in it'
                .format(obj) if obj else
                'directory holding the t.fits files')
    config['input']['directory'] = _ask(
        question, config['input'].get('directory'), str, dir_check)

    def pattern_check(value: str) -> Optional[str]:
        hits = glob.glob(os.path.join(spectra_dir(config), value))
        if not hits:
            return 'matches no file'
        msg = '     {:d} files match, e.g. {}'
        margs = [len(hits), os.path.basename(sorted(hits)[0])]
        log(msg.format(*margs))
        return None

    config['input']['pattern'] = _ask(
        'filename pattern', config['input'].get('pattern') or '*t.fits',
        str, pattern_check)

    info = probe_files(config) or {}
    if info.get('error'):
        emsg = 'the first matching file does not open: {}'
        eargs = [info['error']]
        raise SystemExit(emsg.format(*eargs))
    if info.get('object'):
        log('     OBJECT in the first file: {}'.format(info['object']))
    if 'wave_min' in info:
        msg = '     the data covers {:.1f} to {:.1f} nm over {:d} orders'
        margs = [info['wave_min'], info['wave_max'],
                 info.get('n_orders', 0)]
        log(msg.format(*margs))

    lo_default = round(info.get('wave_min', config['domain']['wave_min']))
    hi_default = round(info.get('wave_max', config['domain']['wave_max']))

    def wave_lo_check(value: float) -> Optional[str]:
        if not SANE['wave_nm'][0] <= value <= SANE['wave_nm'][1]:
            return 'outside {:g}-{:g} nm'.format(*SANE['wave_nm'])
        if 'wave_max' in info and value >= info['wave_max']:
            return ('above everything the data covers ({:.1f} nm)'
                    .format(info['wave_max']))
        return None

    config['domain']['wave_min'] = _ask(
        'domain start, nm', lo_default, float, wave_lo_check)

    def wave_hi_check(value: float) -> Optional[str]:
        if value <= config['domain']['wave_min']:
            return ('must be above wave_min ({:.1f})'
                    .format(config['domain']['wave_min']))
        if 'wave_min' in info and value <= info['wave_min']:
            return ('below everything the data covers ({:.1f} nm)'
                    .format(info['wave_min']))
        return None

    config['domain']['wave_max'] = _ask(
        'domain end, nm', hi_default, float, wave_hi_check)
    config['domain']['wave0'] = config['domain']['wave_min']

    def dv_check(value: float) -> Optional[str]:
        if not SANE['dv_kms'][0] <= value <= SANE['dv_kms'][1]:
            return 'outside {:g}-{:g} km/s'.format(*SANE['dv_kms'])
        return None

    if config['domain'].get('smart_dv'):
        log('     grid sampling: measured from the data, domain.smart_dv'
            ' is on. Nothing to ask and nothing in domain.dv would be'
            ' read.')
    else:
        config['domain']['dv'] = _ask('grid sampling, km/s',
                                      config['domain'].get('dv', 0.5),
                                      float, dv_check)

    n_files = info.get('n_files', 0)

    def comp_check(value: int) -> Optional[str]:
        if not SANE['components'][0] <= value <= SANE['components'][1]:
            return 'outside {:d}-{:d}'.format(*SANE['components'])
        if n_files and value >= n_files:
            return 'more components than files ({:d})'.format(n_files)
        return None

    print()
    log('  Two component counts, one per reference frame. They need not '
        'be equal.')
    config['twoframe']['n_star'] = _ask(
        'M, star-frame components with a FREE amplitude, besides the'
        " star's spectrum (which is always there, not adjusted in depth;"
        ' n_star = M + 1)', config['twoframe'].get('n_star', 0),
        int, comp_check)
    config['twoframe']['n_earth'] = _ask(
        'N, components in the OBSERVER frame',
        config['twoframe'].get('n_earth', 5), int, comp_check)
    if config['twoframe']['n_star'] + config['twoframe']['n_earth'] < 1:
        raise SystemExit('M + N is 0; there would be nothing to fit')

    config['output']['tag'] = _ask(
        'output tag (a subdirectory name)',
        config['output'].get('tag', 'run'), str,
        lambda value: None if value.strip() else 'cannot be empty')

    config['registration']['frame'] = 'observer'

    with open(path, 'w', encoding='utf-8') as handle:
        yaml.safe_dump(config, handle, sort_keys=False,
                       default_flow_style=False)
    print()
    log('wrote {}'.format(path), 'value')

    problems, _ = validate(config)
    for key, message in problems:
        log('{}: {}'.format(key, message), 'warn')
    if problems:
        raise SystemExit('still not usable; edit {} by hand'.format(path))
    return config
