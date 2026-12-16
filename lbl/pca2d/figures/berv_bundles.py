"""The rows of the fit: which exposures were coadded, night by night, and the
BERV bundles each night was cut into. Per star and per night: a joint fit's
stars each have their own nights, even the nights they share (each star's
cube coadds its own exposures).

    python -m lbl.pca2d.figures.berv_bundles --cube <cube> --out bundles.pdf \
        [--title NAME] [--berv 0.1] [--minutes M] [--max N]

Read from the cube's members.csv (filename, row, group, bjd, berv), which the
cube build writes. One page. Top: every night of the campaign, each exposure a
point at its BERV less the night's median, consecutive bundles of a night
alternating in colour, each star's nights together under its name; the dashed lines are the widest range the limit allows
around the median. Bottom: the nights that were cut, BERV against time, a
vertical line at each cut. A cube of single exposures says so on the page.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402
from astropy.table import Table                                   # noqa: E402

from lbl.pca2d.logger import log                                  # noqa: E402

#: consecutive bundles of a night alternate between the first two slots of the
#: validated categorical palette, the pair the sequence figure uses; the cuts
#: are also drawn as lines, so colour is never the only cue
COLOURS = ('#2a78d6', '#eb6834')
INK, MUTED, GRID = '#1f1f1f', '#5f6368', '#e3e3e3'
STYLE = {'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': False}
#: the most cut nights drawn one by one under the overview
MAX_DETAIL = 4


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:

    formatter_class = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=formatter_class)
    parser.add_argument('--cube', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--title', default='')
    parser.add_argument('--berv', type=float, default=None,
                        help='input.bundle_berv, km/s')
    parser.add_argument('--minutes', type=float, default=None,
                        help='input.bundle_minutes')
    parser.add_argument('--max', type=float, default=None,
                        help='input.bundle_max')
    return parser.parse_args(argv)


def night_of(group: str) -> str:
    """The night a group belongs to: its label up to the bundle's #."""
    return str(group).split('#')[0]


def limits_text(args: argparse.Namespace) -> str:
    said = []
    if args.berv:
        said.append(f'{1000 * args.berv:.0f} m/s of BERV')
    if args.minutes:
        said.append(f'{args.minutes:g} minutes')
    if args.max:
        said.append(f'{int(args.max):d} exposures')
    return ' or '.join(said) if said else 'no limit (whole nights)'


def read_members(cube: str) -> Optional[Table]:
    path = os.path.join(cube, 'members.csv')
    if not os.path.exists(path):
        return None
    table = Table.read(path, format='ascii.csv')
    if 'berv' not in table.colnames:
        return None
    return table


def frame_label(cube: str) -> str:
    """What the BERVs of this page are: the BERV, or, when the cube's star
    frame follows known orbits, the BERV and the Keplerian velocity
    together (sequence.order_label, from the cube's meta.fits)."""
    try:
        from .sequence import order_label
        return order_label(Table.read(os.path.join(cube, 'meta.fits')))
    except Exception:                                         # noqa: BLE001
        return 'BERV'


def row_objects(cube: str) -> Dict[str, str]:
    """{row name: star} of a joint cube (meta.fits names each row by its first
    exposure, and says whose it is); {} for a cube of one star."""
    try:
        meta = Table.read(os.path.join(cube, 'meta.fits'))
    except Exception:                                         # noqa: BLE001
        return {}
    if 'object' not in meta.colnames:
        return {}
    out = {os.path.basename(str(filename_it)): str(object_it)
           for filename_it, object_it in zip(meta['filename'],
                                              meta['object'])}
    return out if len(set(out.values())) > 1 else {}


def note_page(pdf_path: str, title: str, text: str) -> None:
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(8.5, 3.0))
        fig.text(0.5, 0.62, title, ha='center', fontsize=12, color=INK,
                 weight='bold')
        fig.text(0.5, 0.40, text, ha='center', fontsize=10, color=MUTED,
                 wrap=True)
        fig.savefig(pdf_path)
        plt.close(fig)


def draw(
        members: Table, args: argparse.Namespace
) -> Tuple[int, int, int, float]:
    # PER STAR AND PER NIGHT. A joint cube's members are every star's, and two
    #   stars observed the same night share its label: taken by the night
    #   alone they would make one "night" whose BERV median mixes both stars.
    #   Each star's own cube coadds its own exposures, so a night here is a
    #   star's night
    stars_of = row_objects(args.cube)
    stars = np.array([stars_of.get(os.path.basename(str(row_it)), '')
                      for row_it in members['row']])
    groups = np.array([f'{star_it}|{group_it}' for star_it, group_it
                       in zip(stars, members['group'])])
    nights = np.array([night_of(group_it) for group_it in groups])
    berv = np.asarray(members['berv'], dtype=float)
    bjd = np.asarray(members['bjd'], dtype=float)
    # with orbits the members' 'berv' is the star's frame
    berv_label = frame_label(args.cube)
    order = np.argsort(bjd)
    groups, nights, berv, bjd, stars = (groups[order], nights[order],
                                        berv[order], bjd[order], stars[order])
    # each star's nights together, the stars in the order they come
    first = {}
    for star_it in stars:
        first.setdefault(star_it, len(first))
    names = sorted(set(nights),
                   key=lambda night_it: (first[night_it.split('|')[0]],
                                         bjd[nights == night_it].min()))
    shown = [night_it.split('|', 1)[1] for night_it in names]
    n_stars = len(first) if stars_of else 1
    n_rows = len(set(groups))
    cut = [night_it for night_it in names
           if len(set(groups[nights == night_it])) > 1]
    widest = max((1000 * np.ptp(berv[nights == night_it])
                 for night_it in names), default=0.0)

    n_detail = min(len(cut), MAX_DETAIL)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(8.5, 4.2 + 2.4 * ((n_detail + 1) // 2)))
        grid = fig.add_gridspec(
            1 + (n_detail + 1) // 2, 2,
            height_ratios=[1.6] + [1.0] * ((n_detail + 1) // 2),
            hspace=0.55, wspace=0.25)
        top = fig.add_subplot(grid[0, :])
        for night_index, night in enumerate(names):
            sel = nights == night
            median = np.median(berv[sel])
            for color_index, group in enumerate(dict.fromkeys(groups[sel])):
                one = sel & (groups == group)
                top.plot(np.full(one.sum(), night_index),
                         1000 * (berv[one] - median), 'o',
                         ms=4.5, color=COLOURS[color_index % 2],
                         mec='white', mew=0.6, zorder=3)
        if args.berv:
            for sign in (-1, 1):
                top.axhline(sign * 500 * args.berv, color=MUTED, lw=1.0,
                            ls='--', zorder=1)
        top.axhline(0, color=GRID, lw=1.0, zorder=0)
        # each star's block of nights, under its name, a line between two
        if n_stars > 1:
            starts = [night_index for night_index, night_it
                      in enumerate(names)
                      if night_index == 0
                      or night_it.split('|')[0]
                      != names[night_index - 1].split('|')[0]]
            for block_index, block_start in enumerate(starts):
                block_end = (starts[block_index + 1]
                             if block_index + 1 < len(starts) else len(names))
                if block_index:
                    top.axvline(block_start - 0.5, color=MUTED, lw=0.9,
                                zorder=1)
                top.text(0.5 * (block_start + block_end - 1), 1.0,
                         names[block_start].split('|')[0],
                         transform=top.get_xaxis_transform(), ha='center',
                         va='bottom', fontsize=8, color=INK, weight='bold')
        top.set_xlim(-0.8, len(names) - 0.2)
        step = max(1, len(names) // 12)
        top.set_xticks(range(0, len(names), step))
        top.set_xticklabels([shown[tick_it]
                             for tick_it in range(0, len(names), step)],
                            rotation=35, ha='right', fontsize=7, color=MUTED)
        top.set_ylabel(f'{berv_label} - night median (m/s)', fontsize=9,
                       color=INK)
        top.tick_params(labelsize=8, colors=MUTED)
        top.grid(axis='y', color=GRID, lw=0.6)
        for spine in ('top', 'right'):
            top.spines[spine].set_visible(False)
        nights_text = (
            f"{len(names)} nights of {n_stars} stars (each star's own)"
            if n_stars > 1 else f'{len(names)} nights')
        title_text = (
            f'{len(berv)} exposures, {nights_text}, {n_rows} rows of the '
            'fit; bundles of at most '
            f'{limits_text(args)}\nwidest night: '
            f'{widest:.0f} m/s of BERV; {len(cut)} night'
            f'{"" if len(cut) == 1 else "s"} cut, consecutive bundles'
            ' alternate in colour'
        )
        top.set_title(title_text, fontsize=9, color=INK, loc='left',
                      pad=16 if n_stars > 1 else 6)
        # the most cut nights, one by one
        detail = sorted(cut, key=lambda night_it:
                         -len(set(groups[nights == night_it])))
        for detail_index, night in enumerate(detail[:n_detail]):
            axis = fig.add_subplot(grid[1 + detail_index // 2,
                                        detail_index % 2])
            sel = nights == night
            hours = 24.0 * (bjd[sel] - bjd[sel].min())
            detail_groups = groups[sel]
            detail_berv = berv[sel]
            for color_index, group in enumerate(dict.fromkeys(detail_groups)):
                one = detail_groups == group
                axis.plot(hours[one], detail_berv[one], 'o', ms=4,
                          color=COLOURS[color_index % 2], mec='white',
                          mew=0.5, zorder=3)
                if color_index:
                    axis.axvline(hours[one].min()
                                 - 0.5 * np.diff(hours).min()
                                 if len(hours) > 1 else hours[one].min(),
                                 color=INK, lw=0.8, zorder=2)
            star, label = night.split('|', 1)
            prefix = f'{star}, ' if n_stars > 1 else ''
            detail_title = (
                f'{prefix}{label}: {sel.sum()} exposures, '
                f'{len(set(detail_groups))} bundles, '
                f'{1000 * np.ptp(detail_berv):.0f} m/s'
            )
            axis.set_title(detail_title, fontsize=8.5, color=INK, loc='left')
            axis.set_xlabel('hours since the first exposure', fontsize=8,
                            color=INK)
            axis.set_ylabel(f'{berv_label} (km/s)', fontsize=8, color=INK)
            axis.tick_params(labelsize=7, colors=MUTED)
            axis.grid(color=GRID, lw=0.6)
            for spine in ('top', 'right'):
                axis.spines[spine].set_visible(False)
        if args.title:
            fig.suptitle(args.title, fontsize=13, weight='bold', color=INK)
        fig.savefig(args.out, bbox_inches='tight')
        plt.close(fig)
    return len(names), n_rows, len(cut), widest


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    members = read_members(args.cube)
    title = 'The rows of the fit: nights and BERV bundles'
    if members is None:
        note_page(args.out, title,
                  'this cube keeps no list of the exposures in'
                  ' each row (no members.csv with BERVs)')
        log(f'  not drawn: no members.csv with BERVs in {args.cube}', 'warn')
        return 0
    groups = [str(group_it) for group_it in members['group']]
    if len(set(groups)) == len(groups):
        note_page(args.out, title, 'every exposure is a row of its own:'
                  ' nothing was coadded, so there is no bundle to show'
                  f' ({len(groups)} exposures)')
        log('  every exposure is its own row: no bundle', 'info')
        return 0
    nights, rows, cut, widest = draw(members, args)
    log(f'wrote {args.out}: {nights} nights, {rows} rows, {cut} nights cut, '
        f'widest {widest:.0f} m/s', 'info')
    return 0


if __name__ == '__main__':
    sys.exit(main())
