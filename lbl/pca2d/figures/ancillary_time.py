"""Every quantity of the correlation matrix, against time.

The correlation page says which ancillary quantity a component follows; this
page shows the quantities themselves over the campaign, one panel each, so a
season, a trend or a bad night is seen before anything is read into a
coefficient. The list is the matrix's own (fit.npz anc_labels, from
plotting.ancillary_table), time aside. Each exposure, or night in a stacked
cube, is one point, marked by what the fit did with it: used it, rejected its
coefficients, or never saw it because its band SNR was below the cut.

    python -m lbl.pca2d.figures.ancillary_time --cube CUBE --fit FIT.npz --out PAGE.pdf
"""
from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.table import Table  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from lbl.pca2d.logger import log  # noqa: E402
from lbl.pca2d.plotting import ANCILLARY  # noqa: E402
from lbl.pca2d.nights import row_unit  # noqa: E402

#: panels per page: nine stacked time series still read on a portrait page
PER_PAGE = 9
RJD0 = 2400000.0
STYLE = {'fitted': dict(color='C0', marker='o', ms=3, ls='none',
                        label='fitted'),
         'rejected': dict(color='C3', marker='x', ms=5, ls='none',
                          label='rejected by the coefficient cut'),
         'not fitted': dict(color='0.55', marker='o', ms=3, ls='none',
                            mfc='none',
                            label='not fitted: band SNR below the cut')}
#: with several objects in one cube the colour says WHICH STAR and the marker
#: says what the fit did with the exposure: otherwise a joint run's page would
#: hold several campaigns of airmass and seeing with nothing to tell them apart.
MARKER = {'fitted': dict(marker='o', ms=3, ls='none'),
          'rejected': dict(marker='x', ms=5, ls='none'),
          'not fitted': dict(marker='o', ms=3, ls='none', mfc='none')}
#: a categorical palette that survives being printed and colour-blind readers
OBJECT_COLOURS = ('#0072b2', '#d55e00', '#009e73', '#cc79a7', '#56b4e9',
                  '#e69f00')


def parse_args(
        argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cube', required=True,
                        help='the cube the fit was made from')
    parser.add_argument('--fit', required=True, help="the fit's fit.npz")
    parser.add_argument('--title', default='',
                        help='the object, for the page title')
    parser.add_argument('--out', required=True)
    return parser.parse_args(argv)


def _column(meta: Table, key: str) -> np.ndarray:
    """A metadata column as floats, NaN where masked."""
    return np.ma.filled(
        np.ma.masked_invalid(np.ma.asarray(meta[key], dtype=float)), np.nan)


def exposure_table(
        meta: Table, fit: Any
) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """(rjd, {label: values}, status), one entry per exposure of the cube.

    The labels are the correlation matrix's, in its order, without `time`.
    Values come from the cube's metadata; a quantity only the fit has (the
    water column, read from the spectra's headers) comes from the fit, NaN for
    an exposure it did not fit. status is "fitted", "rejected" (the
    coefficient cut) or "not fitted" (dropped before the fit, band SNR below
    the cut).
    """
    names = [os.path.basename(str(filename)) for filename in meta['filename']]
    first = {}
    for index, name in enumerate(names):
        first.setdefault(name, index)
    order = sorted(first.values())
    exposures = [names[index] for index in order]

    fitted = [os.path.basename(str(filename)) for filename in fit['filename']]
    rejected = (np.asarray(fit['rejected'], dtype=bool)
                if 'rejected' in fit.files
                else np.zeros(len(fitted), dtype=bool))
    row_of = {}
    for index, name in enumerate(fitted):
        row_of.setdefault(name, index)
    status = np.array(['not fitted' if name not in row_of
                       else 'rejected' if rejected[row_of[name]] else 'fitted'
                       for name in exposures])

    column = {label: key for key, label in ANCILLARY}
    all_labels = [str(raw_label) for raw_label in fit['anc_labels']]
    anc = np.asarray(fit['anc_values'], dtype=float)
    values = {}
    for label_index, label in enumerate(all_labels):
        if label == 'time':
            continue
        key = column.get(label)
        if key is not None and key in meta.colnames:
            values[label] = _column(meta, key)[order]
        else:
            values[label] = np.array(
                [anc[label_index][row_of[name]] if name in row_of
                 else np.nan for name in exposures])
    rjd = _column(meta, 'bjd')[order] - RJD0
    objects = (np.asarray([str(object_name)
                           for object_name in meta['object']])[order]
               if 'object' in meta.colnames else np.array([''] * len(order)))
    return rjd, values, status, objects


def draw(rjd: np.ndarray, values: Dict[str, np.ndarray],
        status: np.ndarray, title: str = '', unit: str = 'exposures',
        objects: Optional[np.ndarray] = None) -> List[Figure]:
    """One portrait page per PER_PAGE quantities, time on a shared axis.

    One colour per object when the cube holds several, the marker keeping what
    the fit did with the exposure, so that the campaigns of a joint run, drawn
    on one axis, can be told apart.
    """
    labels = list(values)
    counts = ', '.join(
        '{0:d} {1}'.format((status == status_name).sum(), status_name)
        for status_name in STYLE if (status == status_name).any())
    names = ([] if objects is None
             else [object_name for object_name in dict.fromkeys(objects)
                   if object_name])
    several = len(names) > 1
    colour = {object_name: OBJECT_COLOURS[index % len(OBJECT_COLOURS)]
              for index, object_name in enumerate(names)}
    figs = []
    for start in range(0, len(labels), PER_PAGE):
        chunk = labels[start:start + PER_PAGE]
        fig, axes = plt.subplots(len(chunk), 1, sharex=True, squeeze=False,
                                 figsize=(8.5, 1.0 * len(chunk) + 1.8))
        for panel_index, (axis, label) in enumerate(
                zip(axes[:, 0], chunk)):
            if several:
                for name in names:
                    for status_name, mark in MARKER.items():
                        sel = (status == status_name) & (objects == name)
                        if sel.any():
                            axis.plot(rjd[sel], values[label][sel],
                                      color=colour[name], **mark)
            else:
                for status_name, style in STYLE.items():
                    sel = status == status_name
                    if sel.any():
                        plot_kwargs = dict(style)
                        if panel_index:
                            plot_kwargs.pop('label')
                        axis.plot(rjd[sel], values[label][sel],
                                  **plot_kwargs)
            axis.set_ylabel(label, fontsize=8)
            axis.tick_params(labelsize=7)
            axis.grid(alpha=0.3)
        if several:
            # two legends: the colours are the stars, the markers are the fit
            stars = [plt.Line2D([], [], color=colour[object_name],
                                marker='o', ms=4, ls='none', label=object_name)
                     for object_name in names]
            marks = [plt.Line2D(
                [], [], color='0.35', ls='none',
                label=STYLE[status_name]['label'],
                **{style_key: style_value
                   for style_key, style_value in MARKER[status_name].items()
                   if style_key != 'ls'}) for status_name in MARKER]
            first = axes[0, 0].legend(handles=stars, fontsize=7,
                                      ncol=len(stars), loc='upper left',
                                      framealpha=0.8)
            axes[0, 0].add_artist(first)
            axes[0, 0].legend(handles=marks, fontsize=6.5, ncol=3,
                              loc='upper right', framealpha=0.8)
        else:
            axes[0, 0].legend(fontsize=7, loc='upper right', ncol=3,
                              framealpha=0.8)
        axes[-1, 0].set_xlabel('BJD - 2400000')
        fig.suptitle(
            '{0}every quantity of the correlation matrix, against time'
            .format(title + ': ' if title else ''), fontsize=11)
        fig.text(0.5, 0.945, '{0:d} {1}: {2}'.format(len(rjd), unit, counts),
                 ha='center', fontsize=8, color='0.3')
        fig.tight_layout(rect=(0, 0, 1, 0.935))
        figs.append(fig)
    return figs


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    fit = np.load(args.fit)
    if 'anc_labels' not in fit.files or not len(fit['anc_labels']):
        msg = '  no ancillary quantity in {0}: nothing to draw'
        margs = [args.fit]
        log(msg.format(*margs), 'warn')
        return None
    meta = Table.read(os.path.join(args.cube, 'meta.fits'))
    rjd, values, status, objects = exposure_table(meta, fit)
    stacked = ('n_exposures' in meta.colnames
               and int(np.nanmax(_column(meta, 'n_exposures'))) > 1)
    unit = row_unit(meta) if stacked else 'exposures'
    figs = draw(rjd, values, status, args.title, unit, objects)
    with PdfPages(args.out) as pdf:
        for fig in figs:
            pdf.savefig(fig)
            plt.close(fig)
    stars = [object_name for object_name in dict.fromkeys(objects)
             if object_name]
    msg = 'wrote {0}: {1:d} quantities over {2:d} {3}{4}'
    margs = [
        args.out, len(values), len(rjd), unit,
        ', one colour per star ({0})'.format(', '.join(stars))
        if len(stars) > 1 else '']
    log(msg.format(*margs))
    return None


if __name__ == '__main__':
    main()
