"""Shared plotting conventions, so every figure says the same thing the
same way.

One rule so far, and it earns its own module because getting it wrong is
invisible: **a missing sample is yellow.**

Matplotlib's default is to paint a NaN in the axes background colour,
which on a white figure is white and on a diverging colour map reads
as "zero", the value that means "continuum" in a high-passed spectrum.
A gap and a flat continuum then look identical, and a row of a cube
that carries no data at all becomes a pale stripe indistinguishable
from a genuinely featureless spectrum. Yellow sits outside every
diverging map used here, so a gap can never be mistaken for a
measurement.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
from .logger import log
import numpy as np

NAN_COLOUR = '#ffd400'      # banana



def _as_float(value: Any) -> float:
    """A table value as a float: masked, empty or not a number is NaN
    (float() of a masked element warns, and the figure does not need it)"""
    if np.ma.is_masked(value):
        return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan

def nan_cmap(name: str = 'RdBu_r', under: Optional[str] = None,
            over: Optional[str] = None) -> Any:
    """A colour map that paints NaN yellow.

    Returns a copy, never the registered map: mutating a global colour map
    changes every later figure in the process, including ones drawn by code
    that never asked for this convention.
    """
    cmap = matplotlib.colormaps[name].copy()
    cmap.set_bad(NAN_COLOUR)
    if under is not None:
        cmap.set_under(under)
    if over is not None:
        cmap.set_over(over)
    return cmap


#: how far a gap may be and still condemn a valid sample, in samples. The same
#: number the cube is built with; see config quality.isolated_window.
ISOLATED_WINDOW = 3


def live_mask(weights: np.ndarray,
              window: int = ISOLATED_WINDOW) -> np.ndarray:
    """Which samples of a shifted array are worth drawing.

    `weights > 0` is not enough. Carrying an array into another frame smears
    the mask by the shift, and what comes out has valid samples stranded inside
    regions that are otherwise gone; on screen they are speckles of colour in a
    band of yellow, and they read as measurements. This drops any sample with a
    gap within `window` on both sides, the same rule the cube is built with.
    """
    from .preprocess import drop_isolated

    return drop_isolated(np.asarray(weights) > 0, window)


def order_bounds(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """(lo, hi) in nm for every order of a file's wavelength extension.

    One row per order, in the order the extension stores them, which is the
    same counting the cube uses: its builder assigns `parity = order % 2`, so
    the index returned here maps straight onto a cube row's parity. An order
    with no finite wavelength comes back as NaN rather than raising.
    """
    import numpy as np

    from .io import robust_open
    from .tfits import extensions_for

    try:
        with robust_open(path) as hdulist:
            # NOT a hardcoded extension name, for the reason given above
            _, e_wave, _, _ = extensions_for(hdulist)
            wave = np.asarray(hdulist[e_wave].data, dtype=float)
    except Exception:                                         # noqa: BLE001
        # A SPECTRUM THAT IS NOT AN APERO t.fits HAS NO SUCH EXTENSION. Had
        # this stopped here, the parity would never be chosen and the two
        # parities would stay stacked on the same page, two different sets
        # of orders side by side. So this goes through LBL's class, which
        # can read any instrument, exactly as the cube read it.
        from astropy.io import fits

        from . import readers as _readers
        name = str(fits.getheader(path).get('INSTRUME', '')).strip().upper()
        # THE SOURCE IS MEASURED, NOT GUESSED. An instrument can have several
        # reading classes, and they do not read the same file: one wants
        # header polynomials that this file does not have. So the ones LBL
        # declares are tried and the first that returns a grid is kept,
        # which is also the only way to know it without the run's
        # configuration.
        wave = None
        for source in _readers.sources_of(name):
            try:
                wave = np.atleast_2d(np.asarray(
                    _readers.read(path, name, source)['wave'], dtype=float))
                break
            except Exception:                                 # noqa: BLE001
                continue
        if wave is None:
            raise
    wave = np.where(np.isfinite(wave) & (wave > 0), wave, np.nan)
    low_nm = np.full(wave.shape[0], np.nan)
    high_nm = np.full(wave.shape[0], np.nan)
    valid = np.isfinite(wave).any(axis=1)
    if valid.any():
        low_nm[valid] = np.nanmin(wave[valid], axis=1)
        high_nm[valid] = np.nanmax(wave[valid], axis=1)
    return low_nm, high_nm


def window_parity(
        wavelength_nm: float, path: str
) -> Tuple[Optional[int], float, int]:
    """Which order parity owns a wavelength where two orders overlap.

    Consecutive echelle orders share their ends, so a window that falls in an
    overlap is measured twice: once near the middle of one order, where the
    blaze peaks and the extraction is at its best, and once at the very edge of
    its neighbour, where the throughput has fallen off and the same wavelengths
    are far noisier. Since the two parities are separate cube rows, both sets
    are drawn, and the figure then shows a measurement stacked above a poor
    copy of itself, which is worse than showing one.

    The order kept is the one whose middle the wavelength sits closest to,
    measured in units of that order's own half-width so that orders of
    different widths compare: 0 is dead centre, 1 is an edge.

    Returns (parity, offset, n_covering). `n_covering` is how many orders reach
    this wavelength at all, so 1 means there was nothing to choose and the
    caller can say so. (None, nan, 0) if the file cannot be read, in which case
    the caller should fall back to its coverage rule rather than fail: this
    sharpens a figure, it does not gate one.
    """
    try:
        low_nm, high_nm = order_bounds(path)
    except Exception:                                         # noqa: BLE001
        return None, float('nan'), 0
    return parity_from_bounds(wavelength_nm, low_nm, high_nm)


def parity_from_bounds(
        wavelength_nm: float, low_nm: np.ndarray, high_nm: np.ndarray
) -> Tuple[Optional[int], float, int]:
    """The arithmetic of `window_parity`, with the file already read.

    Separated so it can be checked without a spectrum on disk: the order index
    of the winner is what decides the parity, and getting that off by one puts
    every overlapping window on the wrong side.
    """
    import numpy as np

    low_nm = np.asarray(low_nm, dtype=float)
    high_nm = np.asarray(high_nm, dtype=float)
    half = 0.5 * (high_nm - low_nm)
    with np.errstate(invalid='ignore'):
        denom = np.where(half > 0, half, np.nan)
        offset = np.abs(wavelength_nm - 0.5 * (low_nm + high_nm)) / denom
        covers = np.isfinite(offset) & (offset <= 1.0)
    if not covers.any():
        # outside every order, or an unreadable solution: nothing to arbitrate
        return None, float('nan'), 0
    idx = np.where(covers)[0][np.argmin(offset[covers])]
    return int(idx % 2), float(offset[idx]), int(covers.sum())


def sample_source_file(
        cube_path: str, meta: Any = None,
        source_dir: Optional[str] = None) -> Optional[str]:
    """One readable t.fits behind a cube, for anything that needs its geometry.

    The order boundaries are a property of the instrument, not of the night, so
    any exposure of the set answers the question and the first one that opens
    will do. Returns None if the config names no directory, the metadata holds
    no filenames, or none of them are on this machine, so that a figure drawn
    from a cube alone still draws.
    """
    import os

    directory = source_dir or source_directory(cube_path)
    if not directory or meta is None:
        return None
    try:
        names = [os.path.basename(str(filename_it))
                 for filename_it in meta['filename']]
    except Exception:                                         # noqa: BLE001
        return None
    for name in names[:20]:
        path = os.path.join(directory, name)
        if os.path.exists(path):
            return path
    return None


# ---------------------------------------------------------------------------
# Correlations against ancillary quantities
# ---------------------------------------------------------------------------
# A component carries no label. That a1 varies on 83 days is a result; that it
# varies with the precipitable water column would say plainly that a "stellar"
# component is describing the atmosphere. This is the diagnostic that catches
# that, which is why the fit writes it itself rather than leaving it to a
# separate script somebody may forget to run.

#: cube metadata column -> label
ANCILLARY = [
    ('berv', 'BERV'),
    ('airmass', 'airmass'),
    ('snr_band', 'band SNR'),
    ('seeing', 'seeing'),
    ('humidity', 'humidity'),
    ('exptime', 'exp. time'),
    ('sun_elevation', 'sun elev.'),
    ('median_flux', 'median flux'),
    ('mjdmid', 'time'),
]
#: the label this row is shown under (every instrument's telluric-preclean
#: water exponent is KW_TAU_H2O, read through its own class below)
WATER_KEY = 'KW_TAU_H2O'


def water_column(filenames: Sequence[Any], source_dir: Optional[str],
                 config: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """The telluric-preclean water exponent per exposure (KW_TAU_H2O of
    the instrument's LBL class), read from the spectra themselves through
    that class, not the cube.

    NaN where the file is missing, the instrument is not known (no
    `config`), or the key absent, so a partial read shows as gaps in one
    row rather than silently dropping exposures and shifting every other
    correlation.
    """
    import os

    out = np.full(len(filenames), np.nan)
    if not source_dir or not config:
        return out
    try:
        from .readers import profile_of
        inst = profile_of(config)
        key = inst.params['KW_TAU_H2O']
    except Exception:                                         # noqa: BLE001
        return out
    if not key:
        return out
    keys = key if isinstance(key, (list, tuple)) else [key]
    for index_it, name in enumerate(filenames):
        path = os.path.join(source_dir, os.path.basename(str(name)))
        if not os.path.exists(path):
            continue
        try:
            header = inst.load_header_keys(path, keys)
            for candidate in keys:
                value = header.get(candidate)
                if value is not None:
                    out[index_it] = float(value)
                    break
        except Exception:                                     # noqa: BLE001
            continue
    return out


def _source_config(cube_path: str) -> Optional[Dict[str, Any]]:
    """The configuration the cube stage dropped into its cache directory,
    so anything downstream can recover the source folder and the
    instrument without being told twice. None if the file is absent."""
    import os

    path = os.path.join(cube_path, 'cube_config.yaml')
    if not os.path.isdir(cube_path) or not os.path.exists(path):
        return None
    try:
        from .config import read_yaml
        with open(path, encoding='utf-8') as handle:
            return read_yaml(handle) or {}
    except Exception:                                         # noqa: BLE001
        return None


def source_directory(cube_path: str) -> Optional[str]:
    """Where the t.fits behind a cube live, per the config the build copied
    in (_source_config). Returns None if the file is absent, in which case
    the water row is simply omitted rather than the whole matrix failing.
    """
    cfg = _source_config(cube_path)
    if cfg is None:
        return None
    try:
        from .config import spectra_dir
        # the object's own folder: input.directory is the root it hangs from,
        # and a lookup in the root found no file, so no water row, on every
        # run since the root and the object were split
        if (cfg.get('input') or {}).get('directory'):
            return spectra_dir(cfg)
        return None
    except Exception:                                         # noqa: BLE001
        return None


def ancillary_table(
        meta: Any, filenames: Sequence[Any],
        source_dir: Optional[str] = None,
        cube_path: Optional[str] = None
) -> Tuple[List[str], np.ndarray]:
    """(labels, values) for every ancillary quantity that varies.

    `cube_path` is the cube's cache directory, read again for its own
    config (_source_config) to know the instrument the water row needs;
    None (the figure that has no cube of its own, only a fit) simply
    omits that row.
    """
    import os

    labels, values = [], []
    if meta is not None:
        by_name: Dict[str, Any] = {}
        for row in meta:
            by_name.setdefault(os.path.basename(str(row['filename'])), row)
        for key, label in ANCILLARY:
            if key not in getattr(meta, 'colnames', []):
                continue
            col = np.array([_as_float(by_name[name][key])
                            if name in by_name else np.nan
                            for name in filenames])
            if np.isfinite(col).sum() > 10 and np.nanstd(col) > 0:
                labels.append(label)
                values.append(col)
    config = _source_config(cube_path) if cube_path else None
    water = water_column(filenames, source_dir, config)
    if np.isfinite(water).sum() > 10:
        labels.append('water ({0})'.format(WATER_KEY))
        values.append(water)
    empty = np.zeros((0, len(filenames)))
    return labels, (np.array(values) if values else empty)


def rank_correlations(comps: List[Tuple[str, np.ndarray]],
                      values: np.ndarray) -> np.ndarray:
    """Spearman rho for every (component, ancillary) pair, NaN where undefined.

    Rank rather than Pearson: a coefficient has no reason to depend linearly on
    airmass, and one outlying night should not manufacture a correlation.
    """
    from scipy.stats import spearmanr

    rho = np.full((len(comps), values.shape[0]), np.nan)
    for comp_it, (_, comp_values) in enumerate(comps):
        for quantity_it in range(values.shape[0]):
            good = (np.isfinite(comp_values)
                    & np.isfinite(values[quantity_it]))
            # A constant on EITHER side has no rank correlation, and the test
            # is max minus min rather than a standard deviation: twelve copies
            # of the same airmass have a std of 2e-16, not 0, since their mean
            # is not exactly that value in binary. That let scipy be asked for
            # the correlation of a constant, which it answers with NaN and a
            # ConstantInputWarning per pair. NaN is the honest entry; this says
            # it without the noise.
            if (good.sum() > 10 and np.ptp(values[quantity_it][good]) > 0
                    and np.ptp(comp_values[good]) > 0):
                rho[comp_it, quantity_it] = spearmanr(
                    comp_values[good], values[quantity_it][good]).statistic
    return rho


def plot_correlations(rho: np.ndarray, comps: List[Tuple[str, np.ndarray]],
                      labels: List[str], path: str, title: str = '',
                      flag: float = 0.3) -> None:
    """The matrix, with the star and Earth blocks separated by a rule."""
    import matplotlib.pyplot as plt

    if rho.size == 0:
        log('  no ancillary quantity varies; skipping {0}'.format(path))
        return
    plt.rcParams.update({'font.size': 9, 'axes.grid': False})
    figsize = (1.2 + 0.62 * len(labels), 1.4 + 0.34 * len(comps))
    fig, axis = plt.subplots(figsize=figsize)
    image = axis.imshow(rho, cmap=nan_cmap('RdBu_r'), vmin=-1, vmax=1,
                        aspect='auto')
    axis.set_xticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    axis.set_yticks(range(len(comps)))
    axis.set_yticklabels([name for name, _ in comps], fontsize=8)
    n_star = sum(1 for name, _ in comps if name.startswith('a'))
    if 0 < n_star < len(comps):
        axis.axhline(n_star - 0.5, color='k', lw=1.0)
    for row in range(rho.shape[0]):
        for col in range(rho.shape[1]):
            if np.isfinite(rho[row, col]) and abs(rho[row, col]) >= flag:
                colour = 'white' if abs(rho[row, col]) > 0.6 else 'black'
                axis.text(col, row, '{0:.2f}'.format(rho[row, col]),
                         ha='center', va='center', fontsize=7, color=colour)
    fig.colorbar(image, ax=axis, fraction=0.03, pad=0.02,
                 label='Spearman rank correlation')
    axis.set_title(title or 'coefficients against ancillary quantities',
                   fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    log('  wrote {0}'.format(path))


def write_correlation_table(rho: np.ndarray,
                            comps: List[Tuple[str, np.ndarray]],
                            labels: List[str], path: str) -> None:
    """The same numbers as plot_correlations, machine-readable."""
    import csv

    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['component', 'quantity', 'spearman_rho'])
        for row, (name, _) in enumerate(comps):
            for col, label in enumerate(labels):
                value = rho[row, col]
                shown = '' if not np.isfinite(value) else (
                    '{0:.4f}'.format(value))
                writer.writerow([name, label, shown])
    log('  wrote {0}'.format(path))


def report_correlations(rho: np.ndarray,
                        comps: List[Tuple[str, np.ndarray]],
                        labels: List[str], flag: float = 0.7) -> None:
    """Print the pairs worth looking at, so a run says it without a PDF."""
    if rho.size == 0:
        return
    strong = [(abs(rho[row_it, col_it]), comps[row_it][0], labels[col_it],
               rho[row_it, col_it])
              for row_it in range(rho.shape[0])
              for col_it in range(rho.shape[1])
              if (np.isfinite(rho[row_it, col_it])
                  and abs(rho[row_it, col_it]) >= flag)]
    if not strong:
        msg = ('  no |rho| above {0:.2f}: no component tracks an '
               'ancillary quantity')
        margs = [flag]
        log(msg.format(*margs))
        return
    msg = '  |rho| >= {0:.2f}, i.e. a component that follows something known:'
    margs = [flag]
    log(msg.format(*margs))
    for _, name, label, value in sorted(strong, reverse=True):
        log('    {0:<4s} {1:<22s} {2:+.2f}'.format(name, label, value))


def rows_of(meta: Any, fit: Any) -> Optional[np.ndarray]:
    """Which cube rows the FIT used, in the fit's own order, or None if all.

    Shared by every figure that reads a cube and a fit together.

    A fit records the file and the order parity of every row it kept.
    Deriving them again from the cube instead, as this used to, ties a
    figure to whatever the row selection happened to be when the fit
    was made: the day the signal-to-noise cut became per object, every
    figure of every existing fit died on a shape mismatch, because the
    cube now yielded rows the fit had never seen. Aligning on what the
    fit says is immune to that.
    """
    import os

    names = [os.path.basename(str(name)) for name in meta['filename']]
    if 'parity' in getattr(meta, 'colnames', []):
        parity = np.asarray(meta['parity'], dtype=int)
    else:
        parity = np.zeros(len(names), int)
    where = {(name, int(par)): row
            for row, (name, par) in enumerate(zip(names, parity))}
    want = [(os.path.basename(str(name)), int(par))
            for name, par in zip(fit['filename'], fit['parity'])]
    if len(want) == len(names) and all(where.get(key) == row
                                       for row, key in enumerate(want)):
        return None                # already row for row, the usual case
    missing = [key for key in want if key not in where]
    if missing:
        emsg = ('the fit has {0} rows this cube does not hold, the first'
                ' being {1}: this fit was made from another cube')
        eargs = [len(missing), missing[0]]
        raise SystemExit(emsg.format(*eargs))
    return np.array([where[key] for key in want], dtype=int)



def raw_log_flux_window(
        cube_dir: str, source_dir: Optional[str], names: Sequence[Any],
        parities: Sequence[int], grid: np.ndarray, start_col: int,
        end_col: int) -> np.ndarray:
    """ln(flux) before the high-pass, every cube row, on grid[a0:b0].

    From the cube's snippets when they are there. The cube build writes them
    while it has every spectrum open anyway, so a figure never reopens three
    hundred files to draw five of them. When a block has none yet, a cube
    built before snippets existed or a window added since, the spectra are
    read once, resampled onto the block alone rather than onto the whole grid,
    and the snippet is written for the next time.
    """
    import os

    import numpy as np

    from . import cache as _cache
    from . import readers as _readers
    from . import tfits as sptf
    from .config import load_config, spectra_dir

    out = np.full((len(names), end_col - start_col), np.nan,
                  dtype=np.float32)
    stored = _cache.read_snippet(cube_dir, start_col, end_col)
    if stored is None:
        try:
            config = load_config(os.path.join(cube_dir, 'cube_config.yaml'))
        except Exception as exc:                              # noqa: BLE001
            msg = '  no recipe in {0} to re-read the spectra with ({1})'
            margs = [cube_dir, exc]
            log(msg.format(*margs), 'warn')
            return out
        directory = source_dir or spectra_dir(config)
        stored = {}
        for name in sorted({os.path.basename(str(name_it))
                            for name_it in names}):
            try:
                # as the cube read it: a t.fits by tfits, anything else
                #   through the instrument's LBL class
                payload = _readers._read_any(os.path.join(directory, name),
                                             config)
            except Exception:                                 # noqa: BLE001
                continue
            stored[name] = sptf.raw_block(payload, grid, start_col, end_col,
                                          config)
        if stored:
            path = _cache.write_snippet(cube_dir, start_col, end_col, stored)
            msg = '  re-read {0} spectra for columns {1}-{2}, kept in {3}'
            margs = [len(stored), start_col, end_col, path]
            log(msg.format(*margs))
    for row_it, name in enumerate(names):
        block = stored.get(os.path.basename(str(name)))
        if block is not None:
            # a snippet's two rows are the two ORDER parities, which is
            # what the detector has. A joint cube labels its rows
            # 2 * object + parity, so
            # the label itself runs 0..2N-1, and indexed raw it would walk off
            # the end of the block at the first row of the second object.
            out[row_it] = block[int(parities[row_it]) % block.shape[0]]
    return out
