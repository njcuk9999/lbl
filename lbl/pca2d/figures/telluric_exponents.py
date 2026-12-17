"""The telluric exponents of LBL: water, the dry component, and the dry
component against the airmass.

`lbl_telluclean` fits two exponents per exposure and writes them in the
header of the cleaned spectrum: TLPEH2O for water, TLPEOTR for everything
else (O2, CO2, CH4 together, and not per chemical species). This page shows
them.

    page 1  the two time series, water and the dry component, and the
            airmass below them for comparison
    page 2  the dry component AGAINST the airmass, and the residual below

WHAT PAGE 2 CHECKS. The dry species are well mixed in the atmosphere, so
their column follows the airmass and the cloud of points must fall on a
line. BUT NOT NECESSARILY ON THE y = x LINE: TAPAS is computed for a
reference column, and an observatory at altitude has less of it above it,
which moves the intercept without touching the slope. The
fitted line is therefore drawn with ITS slope and ITS offset, both free,
and the slope 1 through zero is recalled beside it for the eye. The
residual is taken against the fitted line, which is the model being
tested.

If the dry component was FIXED to the airmass in the fit, which the
shipped configuration does, the cloud is exactly on the line and the
residual is zero: the page then says so rather than suggesting a
measurement.

    python -m lbl.pca2d.figures.telluric_exponents --science DIR \
        --instrument INSTRUMENT --data-source SOURCE --out PAGE.pdf

The header keywords are the instrument's, from its LBL class (KW_TAU_H2O,
KW_TAU_OTHERS, KW_BJD, KW_AIRMASS, KW_DRS_MODE).
"""
from __future__ import annotations

import argparse
import glob
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from lbl.core.math import mad_to_sigma

RJD0 = 2400000.0
#: the deviation below which the dry component is taken as not fitted at all
FIXED_TOL = 1e-9


def _first(header: fits.Header,
          keys: Optional[Union[str, List[str], Tuple[str, ...]]],
          default: Any = None) -> Any:
    """The value of the first of `keys` (a keyword, a list of them, or None)
    that the header has."""
    if keys is None:
        return default
    for key in (keys if isinstance(keys, (list, tuple)) else [keys]):
        if key and key in header:
            return header[key]
    return default


def read_exponents(
        directory: str, keys: Dict[str, Any],
        modes: Optional[List[str]] = None, inst: Any = None
) -> Optional[Dict[str, np.ndarray]]:
    """(rjd, water, dry, airmass, mode) of each cleaned spectrum in the
    directory. `keys` are the instrument's header keywords, {KW_*: keyword
    or list}, as its LBL class sets them; `inst` reads the header through
    that class (load_header_keys), agnostic of the file's format here,
    using the instrument's own pattern (INPUT_FILE) to list the folder.

    `modes` filters on the instrument mode (KW_DRS_MODE): two modes of the same
    spectrograph are two instruments, and mixing them on one figure suggests
    a dispersion that is only the difference between the two.
    """
    pattern = (str(inst.params['INPUT_FILE']) if inst is not None
              and inst.params.get('INPUT_FILE') else '*')
    flat_keys = []
    for value in keys.values():
        flat_keys += (value if isinstance(value, (list, tuple))
                      else [value]) if value else []
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, pattern))):
        try:
            header = (inst.load_header_keys(path, flat_keys)
                      if inst is not None else fits.getheader(path))
        except Exception:                                     # noqa: BLE001
            continue
        water = _first(header, keys.get('KW_TAU_H2O'))
        if water is None:
            continue
        mode = str(_first(header, keys.get('KW_DRS_MODE'), '')).strip()
        if modes and mode not in modes:
            continue
        bjd = _first(header, keys.get('KW_BJD'))
        rows.append((
            float(bjd) - RJD0 if bjd is not None else np.nan,
            float(water),
            float(_first(header, keys.get('KW_TAU_OTHERS'), np.nan)),
            float(_first(header, keys.get('KW_AIRMASS'), np.nan)),
            mode,
        ))
    if not rows:
        return None
    return dict(
        rjd=np.array([r[0] for r in rows]),
        water=np.array([r[1] for r in rows]),
        dry=np.array([r[2] for r in rows]),
        airmass=np.array([r[3] for r in rows]),
        mode=np.array([r[4] for r in rows]),
    )


def robust_sigma(values: np.ndarray) -> float:
    """The ROBUST standard deviation: 1.4826 times the median absolute
    deviation.

    Used everywhere rather than the standard deviation: one outlying
    exposure is enough to make a dispersion unreadable, and the factor makes
    the two coincide on a Gaussian, so the number reads as a sigma.
    """
    values = np.asarray(values, dtype=float)
    good = values[np.isfinite(values)]
    if good.size < 2:
        return float('nan')
    return float(mad_to_sigma * np.median(np.abs(good - np.median(good))))


def dry_is_fixed(data: Dict[str, np.ndarray]) -> bool:
    """Was the dry component fixed to the airmass rather than fitted?"""
    good = np.isfinite(data['dry']) & np.isfinite(data['airmass'])
    if not good.any():
        return False
    return bool(np.max(np.abs(data['dry'][good] - data['airmass'][good]))
                < FIXED_TOL)


def fit_line(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """(slope, intercept) of the least squares, BOTH free.

    The intercept is free because an observatory at altitude sees less dry
    column than the TAPAS reference: this offset is physical and must be
    able to show up instead of being absorbed by the slope.
    """
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 3:
        return np.nan, np.nan
    design = np.vstack([x[good], np.ones(int(good.sum()))]).T
    slope, intercept = np.linalg.lstsq(design, y[good], rcond=None)[0]
    return float(slope), float(intercept)


def draw(data: Dict[str, np.ndarray], out: str) -> None:
    fixed = dry_is_fixed(data)
    with PdfPages(out) as pdf:
        # ---- page 1: the time series
        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        axes[0].plot(data['rjd'], data['water'], 'o', ms=4, color='C0')
        axes[0].set_ylabel('H2O exponent')
        axes[0].set_title('the water column, fitted exposure by exposure'
                          ' (TLPEH2O)', fontsize=10)
        axes[1].plot(data['rjd'], data['dry'], 'o', ms=4, color='C1')
        axes[1].set_ylabel('dry exponent')
        axes[1].set_title('everything else as one block, not per chemical'
                          ' species (TLPEOTR){0}'.format(
                              '   FIXED to the airmass' if fixed else ''),
                          fontsize=10)
        axes[2].plot(data['rjd'], data['airmass'], 'o', ms=4, color='0.4')
        axes[2].set_ylabel('airmass')
        axes[2].set_xlabel('rjd')
        for ax in axes:
            ax.grid(alpha=0.3)
        fig.suptitle(
            'The telluric exponents of lbl_telluclean, {0} exposures'.format(
                len(data['rjd'])))
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # ---- page 2: the dry exponent against the airmass, the residual,
        # the histogram
        fig = plt.figure(figsize=(11, 7))
        gs = fig.add_gridspec(2, 2, height_ratios=[2, 1], width_ratios=[3, 1],
                              hspace=0.05, wspace=0.25)
        axes = [fig.add_subplot(gs[0, 0])]
        axes.append(fig.add_subplot(gs[1, 0], sharex=axes[0]))
        ax_hist = fig.add_subplot(gs[:, 1])
        x, y = data['airmass'], data['dry']
        axes[0].plot(x, y, 'o', ms=5, color='C1', label='the exposures')
        span = np.linspace(np.nanmin(x) * 0.98, np.nanmax(x) * 1.02, 10)
        axes[0].plot(span, span, 'k--', lw=1.0,
                     label='slope 1 through the origin')
        slope, intercept = fit_line(x, y)
        if np.isfinite(slope):
            axes[0].plot(span, slope * span + intercept, '-', lw=1.4,
                         color='C3',
                         label='fitted: {0:.3f} x airmass {1:+.3f}'.format(
                             slope, intercept))
            resid = y - (slope * x + intercept)
        else:
            resid = np.full_like(y, np.nan)
        axes[0].set_ylabel('dry exponent')
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)
        axes[1].plot(x, resid, 'o', ms=5, color='C3')
        axes[1].axhline(0.0, color='k', lw=1.0, ls=':')
        axes[1].set_xlabel('airmass')
        axes[1].set_ylabel('residual')
        axes[1].grid(alpha=0.3)

        # THE HISTOGRAM OF THE RESIDUAL, to see the dispersion at a glance.
        # With the dry component fitted freely, its width IS how closely the
        # dry column follows the airmass, and the MAD in its title is that
        # dispersion.
        good = np.isfinite(resid)
        if good.sum() > 3:
            ax_hist.hist(resid[good], bins=max(8, int(np.sqrt(good.sum()))),
                         orientation='horizontal', color='C3', alpha=0.75)
            spread = robust_sigma(resid[good])
            for sign in (-1, 1):
                ax_hist.axhline(sign * spread, color='k', lw=0.9, ls='--')
            ax_hist.axhline(float(np.median(resid[good])), color='k', lw=1.0)
            ax_hist.set_title('MAD {0:.4f}'.format(spread), fontsize=9)
        ax_hist.set_xlabel('exposures')
        ax_hist.grid(alpha=0.3)
        ax_hist.set_ylim(axes[1].get_ylim())
        plt.setp(axes[0].get_xticklabels(), visible=False)
        if fixed:
            note = ('THE DRY EXPONENT IS FIXED to the airmass in the fit: the'
                    ' cloud is on the line by CONSTRUCTION\nand the residual'
                    ' is zero. This page checks the constraint, it does not'
                    ' measure it.')
        else:
            note = (
                'the dry exponent is FITTED freely; residual against the'
                ' fitted line: MAD {0:.4f} (raw rms {1:.4f})\na nonzero'
                ' intercept is expected, the observatory being at'
                ' altitude'.format(
                    robust_sigma(resid), float(np.nanstd(resid, ddof=1))))
        fig.suptitle('The dry exponent against the airmass\n{0}'.format(note),
                     fontsize=10)
        # no tight_layout: the gridspec of this page already carries its
        # spacings, and tight_layout overrides them while warning that it
        # does so
        pdf.savefig(fig)
        plt.close(fig)


def parse_args(
        argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--science', required=True,
                        help='the directory of the CLEANED spectra'
                             ' (<OBJECT>_tc)')
    parser.add_argument('--instrument', required=True,
                        help="LBL's name for the instrument (INSTRUMENT)")
    parser.add_argument('--data-source', required=True,
                        help='its data source (DATA_SOURCE)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--modes', default=None,
                        help='the instrument modes kept (KW_DRS_MODE),'
                             ' separated by commas; all of them when not'
                             ' given')
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    modes = [m for m in args.modes.split(',') if m] if args.modes else None
    from lbl.pca2d import readers
    inst = readers.profile(args.instrument, args.data_source)
    keys = {name: inst.params[name] if name in inst.params else None
            for name in ('KW_TAU_H2O', 'KW_TAU_OTHERS', 'KW_BJD',
                         'KW_AIRMASS', 'KW_DRS_MODE')}
    data = read_exponents(args.science, keys, modes, inst=inst)
    if data is None:
        emsg = 'no spectrum carrying {0} in {1}'
        eargs = [keys['KW_TAU_H2O'], args.science]
        raise SystemExit(emsg.format(*eargs))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    draw(data, args.out)
    print('{0} exposures -> {1}'.format(len(data['rjd']), args.out))


if __name__ == '__main__':
    main()
