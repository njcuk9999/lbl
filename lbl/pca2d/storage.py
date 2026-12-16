"""Where a run's products are kept, when that is not the internal disk.

With output.fits_directory set, a run's folder is not a folder on the internal
disk but a link to its place under that directory, at the same relative path:

    outputs/<object>/<tag>    -> <fits_directory>/outputs/<object>/<tag>
    lbl/lblrv, lbl/lblrdb,
    lbl/models, ...           -> <fits_directory>/lbl/...

The link is made before the run writes anything, so everything it writes (the
corrected spectra, the fit's components, the figures) lands on that disk
directly and never passes through the internal one. Whole folders are linked,
never single files: a link to one FITS would not survive astropy, which, asked
to overwrite, removes the link and writes a real file where it was.

lbl/ itself stays a real folder, because lbl/science is made of symlinks and
an exFAT disk cannot store one. Every other folder LBL writes in is linked.
"""

from __future__ import annotations

import filecmp
import os
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

from lbl.core.base_classes import LblPCA2DException

from .logger import log

# Every folder LBL writes in (its *_SUBDIR parameters, and the ones it makes
# for models, plots and logs), except science: see above.
LBL_FOLDERS = ('lblrv', 'lblrdb', 'lblreftable', 'templates', 'masks',
               'models', 'calib', 'plots', 'log')


def root(config: Dict[str, Any]) -> Optional[str]:
    """output.fits_directory, or None when everything stays local."""
    return (config.get('output') or {}).get('fits_directory') or None


def check(config: Dict[str, Any],
          dry_run: bool = False) -> Optional[str]:
    """Stop the run if a FITS directory is set and cannot be written to.

    Stopping is the point: falling back to the local tree would do, quietly,
    exactly what this setting exists to prevent. The directory itself is
    created when its parent is there. The parent never is: a missing parent
    usually means the disk it lives on is not mounted (its mount point is
    absent), and creating it would put the files on the internal disk under a
    name that looks external. A dry run only warns, and creates nothing.
    """
    where = root(config)
    if not where:
        return None
    parent = os.path.dirname(os.path.normpath(where))
    if not os.path.isdir(where) and not os.path.isdir(parent):
        why = ('output.fits_directory is {0}, but {1} does not '
              'exist: is the disk mounted?'.format(where, parent))
        if dry_run:
            log(why + ' A real run would stop here.', 'warn')
            return None
        log(why + ' Stopping here rather than write the run on the internal'
            ' disk.', 'error')
        raise SystemExit(2)
    if not dry_run:
        os.makedirs(where, exist_ok=True)
        if not os.access(where, os.W_OK):
            msg = 'output.fits_directory {0} is not writable'
            margs = [where]
            log(msg.format(*margs), 'error')
            raise SystemExit(2)
    return where


def external(config: Dict[str, Any], local: str) -> str:
    """Where `local` lives under the FITS directory: the same relative path.

    A path outside the current folder keeps its whole absolute path, its
    root dropped, and on Windows its drive made a folder of its own (D: is
    D, a network share's \\\\server\\share is server_share): joined as it is,
    a path with a drive would replace the FITS directory instead.
    """
    full = os.path.abspath(local)
    try:
        rel = os.path.relpath(full)
    except ValueError:
        # Windows: no relative path from one drive to another
        rel = os.pardir
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        drive, tail = os.path.splitdrive(full)
        rel = tail.lstrip(os.sep + (os.altsep or ''))
        drive = re.sub(r'[:\\/]+', '_', drive).strip('_')
        if drive:
            rel = os.path.join(drive, rel)
    return os.path.join(root(config), rel)


def _symlink(target: str, local: str) -> None:
    """Make `local` a link to the folder `target`, or stop the run saying why
    this system will not make one (Windows makes a symbolic link only with
    developer mode on, or for an administrator)."""
    try:
        os.symlink(target, local, target_is_directory=True)
    except OSError as exc:
        why = ('Windows makes a symbolic link only with developer mode on'
              ' (Settings, For developers) or for an administrator'
              if os.name == 'nt' else 'this disk or system refuses one')
        msg = ('{0} cannot be made a link to {1} ({2}): {3}. Leave'
               ' output.fits_directory unset to keep the run on this'
               ' disk')
        margs = [local, target, exc, why]
        log(msg.format(*margs), 'error')
        raise SystemExit(2)


def _within(path: str, top: str) -> bool:
    """Whether `path`, or the nearest part of it that exists, resolves
    into `top`."""
    probe = os.path.abspath(path)
    while not os.path.lexists(probe):
        probe = os.path.dirname(probe)
    # case ignored where the system ignores it (Windows)
    real = os.path.normcase(os.path.realpath(probe))
    top = os.path.normcase(os.path.realpath(top))
    return real == top or real.startswith(os.path.join(top, ""))


def _inventory(local: str, target: str
               ) -> Tuple[Dict[str, int], List[str]]:
    """The real files under `local`, and the links in it already pointing out.

    A link is accepted only when it points exactly to its own place under
    `target`, which is what the first move of these FITS left behind: that
    file is already where it is going. Any other link stops everything, since
    the disk it would have to move to cannot store it.
    """
    files, placed = {}, []
    for base, dirs, names in os.walk(local):
        for name in dirs + names:
            path = os.path.join(base, name)
            if not os.path.islink(path):
                continue
            rel = os.path.relpath(path, local)
            home = os.path.join(target, rel)
            if not (os.path.exists(path)
                    and os.path.realpath(path) == os.path.realpath(home)):
                msg = ('{0} is a link to {1}, and the disk behind'
                       ' output.fits_directory cannot store a link, so'
                       ' {2} is left as it is and the run stops')
                margs = [path, os.readlink(path), local]
                log(msg.format(*margs), 'error')
                raise SystemExit(2)
            placed.append(rel)
        for name in names:
            path = os.path.join(base, name)
            if not os.path.islink(path):
                files[os.path.relpath(path, local)] = os.path.getsize(path)
    return files, placed


def link_dir(config: Dict[str, Any], local: str) -> str:
    """Make `local` a link to its place under the FITS directory.

    Returns where writes into `local` will land. A no-op without a FITS
    directory, and when `local` sits in a folder that is already out there. A
    folder that exists for real, from before the setting, is moved first:
    every file copied and compared byte for byte, then the folder swapped for
    the link, and the swap undone if the link does not show every file.
    """
    if not root(config):
        return local
    target = external(config, local)
    if os.path.islink(local):
        if os.path.realpath(local) != os.path.realpath(target):
            msg = ('{0} already links to {1}, not to {2}; left as it is, and'
                   ' the run stops rather than guess which is'
                   ' meant')
            margs = [local, os.readlink(local), target]
            log(msg.format(*margs), 'error')
            raise SystemExit(2)
        os.makedirs(target, exist_ok=True)
        return target
    if _within(os.path.dirname(os.path.abspath(local)), root(config)):
        return local
    os.makedirs(target, exist_ok=True)
    if not os.path.isdir(local):
        os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
        _symlink(target, local)
        log('{0} is a link to {1}'.format(local, target), 'info')
        return target

    files, placed = _inventory(local, target)
    for rel, nbytes in files.items():
        src, dest = os.path.join(local, rel), os.path.join(target, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(src, dest)
        if os.path.getsize(dest) != nbytes or not filecmp.cmp(src, dest,
                                                              shallow=False):
            msg = ('the copy of {0} at {1} does not match; nothing'
                   ' moved')
            margs = [src, dest]
            log(msg.format(*margs), 'error')
            raise SystemExit(2)
    moving = local + '.__moving__'
    os.rename(local, moving)
    try:
        _symlink(target, local)
        missing = [rel for rel in list(files) + placed
                   if not os.path.exists(os.path.join(local, rel))]
        if missing:
            emsg = 'not there through the link: {0}'.format(missing[:3])
            raise LblPCA2DException(emsg)
    # the stop of a link refused too (SystemExit): the folder put back first
    except BaseException:
        if os.path.islink(local):
            os.remove(local)
        os.rename(moving, local)
        raise
    # removes the links inside without following them, so what they point to
    # (the files already out there) is untouched; read-only files too
    from lbl.core.io import remove_path
    remove_path(moving)
    msg = ('{0} moved to {1} ({2} files, {3:.1f} MB, and {4} already there)'
           ' and linked')
    margs = [local, target, len(files),
             sum(files.values()) / 1e6, len(placed)]
    log(msg.format(*margs), 'value')
    return target
