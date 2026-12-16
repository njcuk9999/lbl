"""One observer basis for several stars.

The atmosphere and the instrument belong to the night, not to the target: two
stars observed in the same campaign share them. Only the star differs, and
with it the BERV coverage and the systemic velocity, so fitting several
objects together buys a cleaner observer basis. What is common to all of them
cannot be a star, and what follows one star cannot be common.

Each object keeps its own star spectrum, per order parity; the observer
components are shared by construction, because there is one basis and every
row of every object sees it.

The joint cube is the objects' own cubes, concatenated row for row on the one
grid they share, with three labels rewritten:

    parity     2 * (the object's index) + the order parity. The star spectra
               are estimated per group, so each object gets its own, while
               `parity % 2` still gives the order parity, which means the same
               thing for every object and is what the rest of the package
               reads.
    exposure   offset per object, so the two rows of an exposure stay tied and
               no two objects share an id
    object     the object's name, which the metadata already carries

Nothing else changes: the fit, the figures and the correction read a cube.
"""
from __future__ import annotations

import os
import shutil
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from astropy.table import Table, vstack

from .logger import log

#: ids are offset by this per object, far above any campaign's exposure count
EXPOSURE_STRIDE = 1000000


def joint_name(objects: Sequence[Any]) -> str:
    """STAR_A+STAR_B+STAR_C: the folder and the cache key a joint run is
    under."""
    return '+'.join(str(o) for o in objects)


def cube_path(cache_dir: str, fmt: str, key: str,
              objects: Sequence[Any]) -> str:
    """Where the joint cube lives, keyed by the configuration and the
    objects."""
    import hashlib
    stamp = hashlib.sha1(joint_name(objects).encode()).hexdigest()[:6]
    name = 'cube_{0}_{1}_j{2}'.format(fmt, key, stamp)
    return os.path.join(cache_dir, name)


def merge_snippets(cubes: Sequence[str], target: str) -> int:
    """Carry the members' raw-flux snippets into the joint cube.

    Each cube keeps the raw flux around every figure window, written while the
    build had the spectra open anyway, so that a figure never reopens hundreds
    of files to draw five of them. They are keyed by file NAME, and no two
    objects share one, so the joint cube's snippet for a block is simply the
    union of its members'.

    Without this the joint cube would have none, and every window of the
    report would fall back on re-reading every spectrum of every object from
    disk and resampling it: tens of minutes for ONE window against a fraction
    of a second, and hours for the figures of a run of several stars.
    """
    from . import cache as _cache

    blocks: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for cube in cubes:
        folder = os.path.join(cube, 'snippets')
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not name.startswith('cols_') or not name.endswith('.npz'):
                continue
            try:
                a0, b0 = (int(v) for v in name[5:-4].split('_'))
            except ValueError:
                continue
            stored = _cache.read_snippet(cube, a0, b0)
            if stored:
                blocks.setdefault((a0, b0), {}).update(stored)
    for (a0, b0), by_file in sorted(blocks.items()):
        _cache.write_snippet(target, a0, b0, by_file)
    if blocks:
        msg = ('  carried {0} snippet blocks, {1} spectra in all, into'
               ' the joint cube')
        margs = [len(blocks), len(next(iter(blocks.values())))]
        log(msg.format(*margs))
    return len(blocks)


def build(cubes: Sequence[str], objects: Sequence[Any], path: str,
          config_file: Optional[str] = None, chunk: int = 64) -> int:
    """Write the joint cube of `cubes`, in that order, at `path`.

    The rows are copied a chunk at a time through memory maps: three arrays of
    a thousand rows over half a million columns do not belong in memory at
    once. Returns the number of rows written.
    """
    gone = [(name, c) for name, c in zip(objects, cubes)
            if not os.path.exists(os.path.join(c, 'grid.npy'))]
    if gone:
        # the caller builds what is missing before coming here (cli.
        # run_joint_cube), so reaching this means it could not. Said in words,
        # because np.load's own error names a grid.npy and nothing else
        is_are = 'is' if len(gone) == 1 else 'are'
        listed = ', '.join('{0} ({1})'.format(name, path)
                           for name, path in gone)
        emsg = ("the joint cube is made of the objects' own cubes and {0}"
                ' not there: {1}. Each is written by the cube stage, so'
                ' run this configuration with the cube stage in it; if'
                ' it was there a moment ago, something emptied the cache'
                ' while the run was going.')
        eargs = [is_are, listed]
        raise SystemExit(emsg.format(*eargs))
    grids = [np.load(os.path.join(c, 'grid.npy')) for c in cubes]
    for name, grid in zip(objects, grids):
        if grid.shape != grids[0].shape or not np.allclose(grid, grids[0]):
            emsg = ('{0} was built on another grid: a joint fit needs'
                    ' one domain, one step and one high pass for every'
                    ' object')
            eargs = [name]
            raise SystemExit(emsg.format(*eargs))
    metas = [Table.read(os.path.join(c, 'meta.fits')) for c in cubes]
    # with orbits for some members only (registration.orbits), the others'
    #   star frame is their BERV and their Keplerian zero: said so, rather than
    #   left masked by the outer join, where a masked BERV reads as anything
    if any('berv_bary' in meta.colnames for meta in metas):
        for meta in metas:
            if 'berv_bary' not in meta.colnames:
                meta['berv_bary'] = np.asarray(meta['berv'], dtype=float)
            if 'vstar' not in meta.colnames:
                meta['vstar'] = np.zeros(len(meta))
    # the observer's BERV (readers.observer_berv), missing from a cube that
    #   does not carry it: its applied BERV, as the river plots then take it
    if any('berv_obs' in meta.colnames for meta in metas):
        for meta in metas:
            if 'berv_obs' not in meta.colnames:
                meta['berv_obs'] = np.asarray(meta['berv'], dtype=float)
    rows = [len(m) for m in metas]
    total = int(sum(rows))
    has_trans = all(os.path.exists(os.path.join(c, 'trans.npy'))
                    for c in cubes)

    tmp = path + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    np.save(os.path.join(tmp, 'grid.npy'), grids[0])
    n_pixels = grids[0].size
    names = ['data.npy', 'sigma.npy'] + (['trans.npy'] if has_trans else [])
    out = {name: np.lib.format.open_memmap(
        os.path.join(tmp, name), mode='w+', dtype=np.float32,
        shape=(total, n_pixels)) for name in names}
    start = 0
    for cube, name, n in zip(cubes, objects, rows):
        for what in names:
            source = np.load(os.path.join(cube, what), mmap_mode='r')
            for a in range(0, n, chunk):
                b = min(a + chunk, n)
                out[what][start + a:start + b] = source[a:b]
            del source
        msg = '  {0:<10} {1:>4} rows from {2}'
        margs = [name, n, os.path.basename(cube)]
        log(msg.format(*margs))
        start += n
    for handle in out.values():
        handle.flush()
    del out

    stacked = []
    for obj_index, (meta, name) in enumerate(zip(metas, objects)):
        meta = meta.copy()
        parity = (np.asarray(meta['parity'], dtype=int)
                  if 'parity' in meta.colnames
                  else np.zeros(len(meta), dtype=int))
        meta['parity'] = 2 * obj_index + (parity % 2)
        exposure = (np.asarray(meta['exposure'], dtype=int)
                    if 'exposure' in meta.colnames else np.arange(len(meta)))
        meta['exposure'] = exposure + obj_index * EXPOSURE_STRIDE
        meta['object'] = [str(name)] * len(meta)
        stacked.append(meta)
    vstack(stacked, join_type='outer').write(os.path.join(tmp, 'meta.fits'),
                                             overwrite=True)
    # which exposure went into which row, every member's: a joint fit of
    # bundled nights is corrected by membership like a solo one
    from .cube import MEMBERS_FILE
    lists = [os.path.join(c, MEMBERS_FILE) for c in cubes]
    if all(os.path.exists(p) for p in lists):
        vstack([Table.read(p, format='ascii.csv') for p in lists]).write(
            os.path.join(tmp, MEMBERS_FILE), format='ascii.csv',
            overwrite=True)
    if config_file and os.path.exists(config_file):
        shutil.copy(config_file, os.path.join(tmp, 'cube_config.yaml'))
    merge_snippets(cubes, tmp)
    shutil.rmtree(path, ignore_errors=True)
    os.rename(tmp, path)
    msg = 'joint cube {0}: {1} rows, {2} objects, {3} columns'
    margs = [path, total, len(objects), n_pixels]
    log(msg.format(*margs), 'value')
    return total


def star_group(objects: Sequence[Any], name: Any) -> int:
    """The first star-spectrum group of an object: 2 * its index.

    The correction of that object's files adds the order parity to it, so the
    group is 2 * index + parity, exactly what the cube's labels say.
    """
    return 2 * list(objects).index(name)
