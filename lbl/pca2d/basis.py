"""The components of PCA2D fits, saved and read back: the observer-frame
basis (tellurics left by the DRS, airglow, the instrument), which another
star can use FROZEN, and each star's own spectrum and components.

WHY. A star whose BERV barely moves over its run (a few km/s over the
whole campaign) cannot tell its own frame from the observer's: whatever is
fixed on the detector is fixed on the star as well. A basis learned on stars
whose BERV does move, where the two frames separate, is brought in frozen:
the new star fits only its own spectrum and components, and the amplitudes
of the basis.

THE FOLDERS. DATA_DIR/pca2d/components/, where every fit writes, and
DATA_DIR/models/pca2d_<INSTRUMENT>_<DATA_SOURCE>/, where one keeps the
bases that are to stay (keep() moves one there, or put a file there; a
basis in any other subfolder of models/ is found as well): a cleanup of
the PCA2D products leaves models/ alone. A run reads a basis from models/
first, then from components; a fit whose observer basis has the name of
one in its kept folder updates it there. The files are named as
LBL names its templates, the instrument last:

    PCA2D_Observer_<output>_<instrument>.fits
                         the observer basis of a fit; <output> is the PCA2D
                         output_name, or the object(s) of the fit
    PCA2D_Star_<object>_<output>_<instrument>.fits
                         each star of the fit: its spectrum per order
                         parity, its star-frame components and their
                         amplitudes

PCA2D input_name=<output> reads the observer basis of that name, frozen.
The kept folder holds observer bases only: the stars' files stay in
components.

THE OBSERVER FILE:

    PRIMARY      header only: what the basis is and what it depends on
                 (BASISNAM, BASISID, INSTRUME, NEARTH, WAVE0, DV, NPIX, the
                 high-pass, the MJD range, the training stars, the code)
    WAVE         the observer-frame grid the components live on [nm, vacuum]
    COMPONENTS   (NEARTH, NPIX): the observer-frame components, in the fit's
                 own space (high-passed log flux), by decreasing power
    MASK         (NPIX) 1 where the training constrained the basis
    VARIANCE     one row per component: its weighted power and its share
    TRAINING     one row per training star: rows, MJD and BERV ranges, its
                 SNR (snr, snr_p16, snr_p84: its fitted input exposures';
                 nexp: how many it has; NaN and 0 when not known)
    AMPLITUDES   one row per training row: star, file, BJD, BERV, the
                 ancillary quantities the fit kept (airmass, humidity...) and
                 the amplitude on each component
    INPUTS       one row per input exposure (a row of bundled nights holds
                 several): file, the row it went into, star, BJD, its SNR
                 (snr: the median of every order's extraction SNR, the SNR
                 the LBL window shows; snr_band: over the domain's orders),
                 and whether its row was fitted (used). SNRMED, SNRP16,
                 SNRP84 and SNRN in the primary header sum up the used ones'
                 snr: what a run's SNR is matched against (the window's
                 'smart' basis). Absent from a basis saved before 2026-11-25

BASISID is a hash of the grid and the components: it enters the request
stamp of a correction made with the basis, so that another basis makes the
correction again, and it is written in the corrected spectra's headers.

Created on 2026-10-22

@author: artigau
"""
import datetime
import glob
import hashlib
import os
from typing import Any, Dict, List, Optional

import numpy as np
from astropy.io import fits
from astropy.table import Table

from lbl.core.base_classes import LblPCA2DException

from .grids import C_KMS, magic_grid

#: where the components are, under DATA_DIR
FOLDER = os.path.join('pca2d', 'components')
#: the input exposures of a fit, in its folder (write_inputs, from
#:   cli.run_fit): what save keeps as the basis' INPUTS
INPUTS_FILE = 'inputs.csv'
#: where the kept observer bases are, under DATA_DIR: one folder per
#:   instrument and DATA_SOURCE, pca2d_<INSTRUMENT>_<DATA_SOURCE>
#:   (lbl.core.io.model_subdir)
KEPT = 'models'


def component_file(kind: str, label: str, instrument: str,
                   data_dir: str) -> str:
    """<DATA_DIR>/pca2d/components/PCA2D_<Kind>_<label>_<instrument>.fits,
    kind 'observer' or 'star', the instrument in lower case as LBL writes
    it in the names of its templates"""
    return os.path.join(data_dir, FOLDER, 'PCA2D_{0}_{1}_{2}.fits'.format(
        kind.capitalize(), label, (instrument or 'unknown').lower()))


def kept_folder(data_dir: str, instrument: str, data_source: str) -> str:
    """<DATA_DIR>/models/pca2d_<INSTRUMENT>_<DATA_SOURCE>"""
    return os.path.join(data_dir, KEPT, 'pca2d_{0}_{1}'.format(
        str(instrument or 'UNKNOWN').upper(),
        str(data_source or 'UNKNOWN').upper()))


def kept_folders(data_dir: str, instrument: str = '',
                 data_source: str = '') -> List[str]:
    """Every subfolder of DATA_DIR/models: a basis put in any of them is
    kept and found (its INSTRUME and DATASRC cards say which runs it
    fits). In the order a name is looked for: the kept folder of this
    instrument and DATA_SOURCE, then the instrument's other pca2d_
    folders, the other pca2d_ folders, and the rest (template_..., a
    folder of one's own)"""
    first = (kept_folder(data_dir, instrument, data_source)
             if instrument and data_source else None)
    mine = ('pca2d_{0}_'.format(str(instrument).upper())
            if instrument else None)

    def rank(path: str) -> int:
        name = os.path.basename(path)
        if path == first:
            return 0
        if mine and name.startswith(mine):
            return 1
        return 2 if name.startswith('pca2d_') else 3

    found = [path for path in glob.glob(os.path.join(data_dir, KEPT, '*'))
             if os.path.isdir(path)]
    return sorted(found, key=lambda path: (rank(path), path))


def observer_files(data_dir: str, instrument: str = '',
                   data_source: str = '') -> List:
    """Every observer basis file of DATA_DIR, the kept ones first:
    [(path, kept)]"""
    found = []
    for folder in kept_folders(data_dir, instrument, data_source):
        found += [(path, True) for path in sorted(glob.glob(os.path.join(
            folder, 'PCA2D_Observer_*.fits')))]
    found += [(path, False) for path in sorted(glob.glob(os.path.join(
        data_dir, FOLDER, 'PCA2D_Observer_*.fits')))]
    return found


def basis_path(name: str, data_dir: Optional[str] = None,
               instrument: str = '', data_source: str = '') -> str:
    """The file of an observer basis: name may be a path, a file name
    (PCA2D_Observer_<output>_<instrument>), or the output name alone
    (<output>, for this instrument). A name is looked for in the
    subfolders of models/ (kept_folders' order: this instrument's and
    DATA_SOURCE's first), then in components; the components path when it
    is in neither."""
    if os.path.exists(name) or name.endswith('.fits') and os.sep in name:
        return os.path.abspath(name)
    if data_dir is None:
        emsg = 'basis {0!r}: not a file, and no DATA_DIR to look in'
        eargs = [name]
        raise LblPCA2DException(emsg.format(*eargs))
    stem = name[:-len('.fits')] if name.endswith('.fits') else name
    if stem.startswith('PCA2D_Observer_'):
        filename = stem + '.fits'
    else:
        filename = os.path.basename(component_file('observer', stem,
                                                   instrument, data_dir))
    for folder in kept_folders(data_dir, instrument, data_source):
        if os.path.exists(os.path.join(folder, filename)):
            return os.path.join(folder, filename)
    return os.path.join(data_dir, FOLDER, filename)


def keep(name: str, data_dir: str, instrument: str = '') -> str:
    """
    Move an observer basis from components to the kept folder of its
    instrument and DATA_SOURCE (its INSTRUME and DATASRC cards), where a
    cleanup does not reach it

    :param name: str, the basis (as basis_path takes it)
    :param data_dir: str, LBL's DATA_DIR
    :param instrument: str, LBL's instrument, when name is a label alone

    :return: str, the kept file
    """
    path = basis_path(name, data_dir, instrument)
    if not os.path.exists(path):
        emsg = 'no observer basis {0} ({1})'.format(name, path)
        raise FileNotFoundError(emsg)
    head = fits.getheader(path)
    inst = str(head.get('INSTRUME', '') or '').strip()
    source = str(head.get('DATASRC', '') or '').strip()
    if not inst or not source:
        emsg = ('basis {0} does not say which INSTRUMENT and DATA_SOURCE it '
                'was made from (INSTRUME, DATASRC): it cannot be filed')
        eargs = [path]
        raise LblPCA2DException(emsg.format(*eargs))
    folder = kept_folder(data_dir, inst, source)
    out = os.path.join(folder, os.path.basename(path))
    if os.path.abspath(path) == os.path.abspath(out):
        return out
    os.makedirs(folder, exist_ok=True)
    os.replace(path, out)
    return out


def write_inputs(cube: str, outdir: str,
                 directories: Optional[List[str]] = None,
                 extensions: Optional[Dict] = None,
                 config: Optional[Dict] = None) -> Optional[str]:
    """
    The input exposures of a fit, one row each, into <outdir>/INPUTS_FILE:
    filename, the cube row it went into (row), bjd, snr (the median of
    every order's extraction SNR) and snr_band. From the cube's members (a
    cube of bundled nights) or else its rows (one per exposure). An SNR
    the cube did not keep (one made before it did) is read from the
    file's header, found in one of `directories`: through the instrument's
    own LBL class (readers.read) when `config` names one and is not read
    natively, else by the APERO extensions `extensions` names
    (tfits.header_snr).

    :param cube: str, the cube's folder
    :param outdir: str, the fit's folder
    :param directories: list of str, where the input files are
    :param extensions: the instrument's extension names (input.extensions)
    :param config: the run's configuration (input.format/reader/lbl), for
                   the agnostic fallback

    :return: str, the file written, or None when the cube has no rows
    """
    from .cube import MEMBERS_FILE
    from . import readers as _readers
    from . import tfits
    meta = Table.read(os.path.join(cube, 'meta.fits'))
    members = os.path.join(cube, MEMBERS_FILE)
    nan = np.full(len(meta), np.nan)
    if os.path.exists(members):
        table = Table.read(members, format='ascii.csv')
        names = [os.path.basename(str(file_name))
                 for file_name in table['filename']]
        rows = [os.path.basename(str(row_id)) for row_id in table['row']]
        bjd = np.asarray(table['bjd'], dtype=float)
        snr, band = (np.asarray(table[key], dtype=float)
                     if key in table.colnames else np.full(len(table), np.nan)
                     for key in ('snr', 'snr_band'))
    else:
        # one row per exposure, its parity rows sharing the file
        files = [os.path.basename(str(file_name))
                 for file_name in meta['filename']]
        first, seen = [], set()
        for index, name in enumerate(files):
            if name not in seen:
                seen.add(name)
                first.append(index)
        names = rows = [files[index] for index in first]
        bjd = (np.asarray(meta['bjd'], dtype=float)[first]
              if 'bjd' in meta.colnames else nan[first])
        snr, band = (np.asarray(meta[key], dtype=float)[first]
                     if key in meta.colnames else nan[first]
                     for key in ('snr_orders', 'snr_band'))
    if not names:
        return None
    snr = np.array(snr, dtype=float)
    bridged = config is not None and not _readers.reads_natively(config)
    for missing_it in np.flatnonzero(~np.isfinite(snr)):
        for folder in directories or []:
            path = os.path.join(folder, names[missing_it])
            if not os.path.exists(path):
                continue
            if bridged:
                try:
                    payload = _readers.read_any(path, config)
                    snr[missing_it] = float(np.nanmedian(payload['snr']))
                except Exception:                              # noqa: BLE001
                    pass
            else:
                snr[missing_it] = tfits.header_snr(path, extensions)
            break
    out = os.path.join(outdir, INPUTS_FILE)
    Table(dict(filename=names, row=rows, bjd=bjd, snr=snr,
               snr_band=np.asarray(band, dtype=float))).write(
        out, format='ascii.csv', overwrite=True)
    return out


def basis_id(grid: np.ndarray, components: np.ndarray) -> str:
    """12 hex digits that change with the grid or any component"""
    digest = hashlib.sha1()
    digest.update(np.ascontiguousarray(grid, dtype='<f8').tobytes())
    digest.update(np.ascontiguousarray(components, dtype='<f8').tobytes())
    return digest.hexdigest()[:12]


def add_inputs(path: str, cube: str,
               directories: Optional[List[str]] = None,
               extensions: Optional[Dict] = None) -> int:
    """
    Give a basis saved before it kept them (observer or star file) its
    input exposures and their SNR: INPUTS, SNRMED... in its header and, for
    an observer basis, each star's SNR in TRAINING. Its rows are matched to
    the exposures of the cube it was fitted on (write_inputs: the cube's
    members or rows, an SNR it did not keep read from the files' headers,
    found in `directories`). The file is written again in place, its
    components and BASISID as they were.

    :param path: str, the basis' file
    :param cube: str, the folder of the cube its fit was made on
    :param directories: list of str, where the input files are
    :param extensions: the instrument's extension names

    :return: int, the input exposures of its rows found
    """
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        listed = write_inputs(cube, tmp, directories, extensions)
        if listed is None:
            return 0
        table = Table.read(listed, format='ascii.csv')
    with fits.open(path) as hdul:
        hdus = [hdu.copy() for hdu in hdul if hdu.name != 'INPUTS']
    amplitudes = Table(
        next(hdu for hdu in hdus if hdu.name == 'AMPLITUDES').data)
    rows = [os.path.basename(str(file_name))
            for file_name in amplitudes['filename']]
    if 'object' in amplitudes.colnames:
        star_of = dict(zip(rows, [str(obj) for obj in
                                  amplitudes['object']]))
    else:
        star_of = dict.fromkeys(rows, str(hdus[0].header.get('OBJECT', '')))
    # a star's file keeps its own exposures only (a joint cube has all)
    mine = np.array([os.path.basename(str(row_id)) in star_of
                     for row_id in table['row']], dtype=bool)
    if 'object' not in amplitudes.colnames:
        table = table[mine]
    inputs = _inputs_table(table, star_of, dict.fromkeys(rows, True))
    _snr_cards(hdus[0].header, inputs)
    for index, hdu in enumerate(hdus):
        if hdu.name == 'TRAINING':
            training = Table(hdu.data)
            _star_snr(training, inputs)
            hdus[index] = fits.BinTableHDU(training, name='TRAINING')
    hdus.append(fits.BinTableHDU(inputs, name='INPUTS'))
    tmp = path + '.inputs.tmp'
    fits.HDUList(hdus).writeto(tmp, overwrite=True)
    os.replace(tmp, path)
    return int(np.sum(np.asarray(inputs['used'])))


def _inputs_table(listed: Table, star_of: Dict, used_of: Dict) -> Table:
    """INPUTS from a list of input exposures (write_inputs) and their rows'
    star and use: object, filename, row, bjd, snr, snr_band, used"""
    rows = [os.path.basename(str(row_id)) for row_id in listed['row']]
    return Table(dict(
        object=[star_of.get(row_id, '') for row_id in rows],
        filename=[os.path.basename(str(file_name))
                  for file_name in listed['filename']],
        row=rows,
        bjd=np.asarray(listed['bjd'], dtype=float),
        snr=np.asarray(listed['snr'], dtype=float),
        snr_band=np.asarray(listed['snr_band'], dtype=float),
        used=np.array([used_of.get(row_id, False) for row_id in rows],
                      dtype=bool)))


def _fit_inputs(run_dir: str, fit: Any, star: np.ndarray,
                keep: np.ndarray) -> Optional[Table]:
    """A fit's input exposures (INPUTS_FILE in its folder), each with the
    star of its row and whether that row was fitted; None when the fit did
    not list them (one made before 2026-11-25)"""
    listed = os.path.join(run_dir, INPUTS_FILE)
    if not os.path.exists(listed):
        return None
    star_of, used_of = dict(), dict()
    for name, obj, is_fitted in zip(np.asarray(fit['filename']), star,
                                    keep):
        name = os.path.basename(str(name))
        star_of.setdefault(name, str(obj))
        used_of[name] = used_of.get(name, False) or bool(is_fitted)
    return _inputs_table(Table.read(listed, format='ascii.csv'), star_of,
                         used_of)


def _used_snr(inputs: Optional[Table]) -> np.ndarray:
    """The finite SNR of the input exposures whose row was fitted"""
    if inputs is None or not len(inputs):
        return np.array([])
    snr = np.asarray(inputs['snr'], dtype=float)[
        np.asarray(inputs['used'], dtype=bool)]
    return snr[np.isfinite(snr)]


def _snr_cards(header: Any, inputs: Optional[Table]) -> None:
    """SNRMED, SNRP16, SNRP84, SNRN: the SNR of the fitted input exposures,
    into a basis' header (none when it is not known)"""
    for key in ('SNRMED', 'SNRP16', 'SNRP84', 'SNRN'):
        header.remove(key, ignore_missing=True)
    snr = _used_snr(inputs)
    if not snr.size:
        return
    p16, p50, p84 = np.percentile(snr, [16, 50, 84])
    header['SNRMED'] = (float(p50), 'median SNR of the input exposures')
    header['SNRP16'] = (float(p16), '16th percentile of their SNR')
    header['SNRP84'] = (float(p84), '84th percentile of their SNR')
    header['SNRN'] = (int(snr.size), 'input exposures with an SNR')


def _star_snr(training: Table, inputs: Optional[Table]) -> None:
    """Each training star's SNR, into TRAINING: snr (the median of its
    fitted input exposures'), snr_p16, snr_p84, nexp (its input exposures);
    NaN and 0 when not known"""
    med, low, high, count = [], [], [], []
    for obj in training['object']:
        part = (None if inputs is None else
                inputs[np.asarray(inputs['object']) == str(obj)])
        snr = _used_snr(part)
        p16, p50, p84 = (np.percentile(snr, [16, 50, 84]) if snr.size
                         else (np.nan, np.nan, np.nan))
        med.append(float(p50))
        low.append(float(p16))
        high.append(float(p84))
        count.append(0 if part is None else len(part))
    training['snr'] = med
    training['snr_p16'] = low
    training['snr_p84'] = high
    training['nexp'] = count


def save(run_dir: str, name: str, data_dir: str, objects: List[str],
         instrument: str = '', config: Optional[Dict] = None,
         data_source: str = '') -> str:
    """
    Save the observer-frame basis of a finished fit

    :param run_dir: str, the fit's folder (fit.npz, twoframe_components.fits)
    :param name: str, the basis' name
    :param data_dir: str, LBL's DATA_DIR
    :param objects: list of str, the stars of the fit, in its order (a joint
                    fit numbers them 0, 1, ... in its parity groups)
    :param instrument: str, LBL's instrument (its INSTRUMENT parameter)
    :param config: dict, the fit's configuration (for the high-pass)
    :param data_source: str, LBL's DATA_SOURCE (the pipeline that reduced
                        the training spectra)

    :return: str, the file written
    """
    fit = np.load(os.path.join(run_dir, 'fit.npz'), allow_pickle=False)
    grid = np.asarray(fit['grid'], dtype=float)
    components = np.asarray(fit['Q'], dtype=float)
    n_earth = components.shape[0]
    with fits.open(os.path.join(run_dir, 'twoframe_components.fits')) as hdul:
        mask = np.asarray(hdul['BASIS'].data['constrained'], dtype=np.uint8)
        head = hdul[0].header
    keep = ~np.asarray(fit['rejected'], dtype=bool)
    bjd = np.asarray(fit['bjd'], dtype=float)
    berv = np.asarray(fit['berv'], dtype=float)
    parity = np.asarray(fit['parity'], dtype=int)
    # the star of each row: a joint fit has two parity groups per star
    member = parity // 2 if len(objects) > 1 else np.zeros_like(parity)
    star = np.array([objects[member_index] if member_index < len(objects)
                     else '?' for member_index in member])
    # one row per exposure (the parity rows share their amplitudes)
    first = np.ones(len(parity), dtype=bool)
    first[1:] = (np.asarray(fit['filename'])[1:] !=
                np.asarray(fit['filename'])[:-1])
    rows = first & keep
    mjd = bjd - 2400000.5
    ident = basis_id(grid, components)
    hpass = (config or {}).get('highpass', {})

    primary = fits.Header()
    cards = [('BASISNAM', name, 'name of this basis'),
             ('BASISID', ident, 'hash of the grid and the components'),
             ('INSTRUME', instrument, 'LBL instrument of the training data'),
             ('DATASRC', data_source, 'LBL DATA_SOURCE of the training data'),
             ('INFORMAT', head.get('INFORMAT', ''),
              'input format of the cube'),
             ('CONTENT', head.get('CONTENT', ''), 'space of the components'),
             ('NEARTH', n_earth, 'observer-frame components'),
             ('NSTAR', int(fit['P'].shape[0]), 'star components of the fit'),
             ('WAVE0', float(grid[0]), 'nm, first sample of the grid'),
             ('DV', float(fit['dv']), 'km/s per sample'),
             ('NPIX', int(grid.size), 'samples of the grid'),
             ('HPMODE', str(hpass.get('mode', head.get('HIGHPASS', ''))),
              'high-pass mode'),
             ('HPWIDTH', float(hpass.get('width_kms', np.nan)),
              'km/s, high-pass width'),
             ('MJDMIN', float(np.nanmin(mjd[rows])), 'first training row'),
             ('MJDMAX', float(np.nanmax(mjd[rows])), 'last training row'),
             ('NOBJ', len(objects), 'training stars'),
             ('NROWS', int(rows.sum()), 'training rows (exposures, nights)'),
             ('CODE', str(fit['pca2d_code']), 'pca2d code of the fit'),
             ('RUNDIR', os.path.basename(os.path.normpath(run_dir)),
              'the fit it comes from'),
             ('DATE', datetime.datetime.now().isoformat(timespec='seconds'),
              'when the basis was saved')]
    for key, value, comment in cards:
        # a quantity the fit did not record is left out, not written as NaN
        if isinstance(value, float) and not np.isfinite(value):
            continue
        primary[key] = (value, comment)
    for index, obj in enumerate(objects):
        primary['OBJ{0}'.format(index + 1)] = (obj, 'training star')

    power = np.asarray(fit['power_earth'], dtype=float)
    variance = Table(dict(component=np.arange(1, n_earth + 1), power=power,
                          share=power / np.sum(power)))
    training = Table(dict(
        object=list(objects),
        nrows=[int(np.sum(rows & (star == obj))) for obj in objects],
        mjd_min=[float(np.nanmin(mjd[rows & (star == obj)]))
                 if np.any(rows & (star == obj)) else np.nan
                 for obj in objects],
        mjd_max=[float(np.nanmax(mjd[rows & (star == obj)]))
                 if np.any(rows & (star == obj)) else np.nan
                 for obj in objects],
        berv_min=[float(np.nanmin(berv[rows & (star == obj)]))
                  if np.any(rows & (star == obj)) else np.nan
                  for obj in objects],
        berv_max=[float(np.nanmax(berv[rows & (star == obj)]))
                  if np.any(rows & (star == obj)) else np.nan
                  for obj in objects]))
    amplitudes = Table(dict(object=star[rows],
                            filename=np.asarray(fit['filename'])[rows],
                            bjd=bjd[rows], berv=berv[rows]))
    if 'anc_labels' in fit.files:
        for label, values in zip(fit['anc_labels'], fit['anc_values']):
            column = str(label).replace(' ', '_').replace('.', '')
            if column not in amplitudes.colnames:
                amplitudes[column] = np.asarray(values, dtype=float)[rows]
    component_amplitudes = np.asarray(fit['b'], dtype=float)
    for index in range(n_earth):
        amplitudes['b{0}'.format(index + 1)] = (
            component_amplitudes[rows, index])
    # THE INPUT EXPOSURES (INPUTS_FILE, write_inputs): each one's SNR, what
    #   a run's SNR is matched against, each star's in TRAINING
    inputs = _fit_inputs(run_dir, fit, star, keep)
    _snr_cards(primary, inputs)
    _star_snr(training, inputs)

    out = component_file('observer', name, instrument, data_dir)
    # a kept basis of this name is updated where it is kept
    kept = os.path.join(kept_folder(data_dir, instrument, data_source),
                        os.path.basename(out))
    if os.path.exists(kept):
        out = kept
    os.makedirs(os.path.dirname(out), exist_ok=True)
    hdus = [fits.PrimaryHDU(header=primary),
            fits.ImageHDU(grid, name='WAVE'),
            fits.ImageHDU(components, name='COMPONENTS'),
            fits.ImageHDU(mask, name='MASK'),
            fits.BinTableHDU(variance, name='VARIANCE'),
            fits.BinTableHDU(training, name='TRAINING'),
            fits.BinTableHDU(amplitudes, name='AMPLITUDES')]
    if inputs is not None:
        hdus.append(fits.BinTableHDU(inputs, name='INPUTS'))
    fits.HDUList(hdus).writeto(out, overwrite=True)
    return out


class Basis:
    """A saved basis, read back: .grid, .components, .mask, .header, .ident,
    .name, .training (Table), .amplitudes (Table), .inputs (Table, None for
    a basis saved before it was kept)"""

    def __init__(self, path: str) -> None:
        self.path = path
        with fits.open(path) as hdul:
            self.header = hdul[0].header.copy()
            self.grid = np.asarray(hdul['WAVE'].data, dtype=float)
            self.components = np.asarray(hdul['COMPONENTS'].data, dtype=float)
            self.mask = np.asarray(hdul['MASK'].data, dtype=bool)
            self.training = Table(hdul['TRAINING'].data)
            self.amplitudes = Table(hdul['AMPLITUDES'].data)
            # the input exposures and their SNR (none in a basis saved
            #   before 2026-11-25)
            self.inputs = (Table(hdul['INPUTS'].data)
                           if 'INPUTS' in hdul else None)
        self.name = self.header.get('BASISNAM', os.path.basename(path))
        self.ident = self.header.get('BASISID', '')
        self.n_earth = self.components.shape[0]

    def describe(self) -> str:
        """One line: name, id, components, stars and dates"""
        msg = ('{0} ({1}): {2} observer components, trained on {3} stars'
               ' ({4}), MJD {5:.0f} to {6:.0f}')
        margs = [self.name, self.ident, self.n_earth,
                 self.header.get('NOBJ', 0), ', '.join(str(obj) for obj in
                 self.training['object']),
                 self.header.get('MJDMIN', np.nan),
                 self.header.get('MJDMAX', np.nan)]
        return msg.format(*margs)

    def on_grid(self, grid: np.ndarray,
               n_earth: Optional[int] = None) -> np.ndarray:
        """
        The first n_earth components, after checking that the cube is on the
        basis' grid (same samples, same wavelengths)

        :param grid: np.ndarray, the cube's grid
        :param n_earth: int, how many (all by default)

        :return: np.ndarray (n_earth, n_pix)
        """
        n_earth = self.n_earth if n_earth is None else int(n_earth)
        if n_earth > self.n_earth:
            emsg = ('{0} observer components asked of basis {1}, which'
                    ' has {2}')
            eargs = [n_earth, self.name, self.n_earth]
            raise LblPCA2DException(emsg.format(*eargs))
        problem = self.grid_problem(grid)
        if problem:
            raise LblPCA2DException(problem)
        return self.components[:n_earth].copy()

    def grid_problem(self, grid: np.ndarray) -> str:
        """
        Why the basis cannot be used on a cube's grid, said in full: what
        differs (the step, the anchor or the domain), why it happens, and
        that the basis must be rebuilt on this grid. Its components are
        never re-sampled onto another grid, which would change them.

        :param grid: np.ndarray, the cube's grid [nm]

        :return: str, the explanation, '' when the grid is the basis' (same
                 samples, same wavelengths)
        """
        grid = np.asarray(grid, dtype=float)
        if grid.size == self.grid.size and np.allclose(
                grid, self.grid, rtol=1e-12, atol=0):
            return ''
        step_here = np.log(grid[1] / grid[0])
        step_there = np.log(self.grid[1] / self.grid[0])
        dv_here = C_KMS * np.tanh(step_here)
        dv_there = C_KMS * np.tanh(step_there)
        # the basis' samples counted from this grid's first one: a whole
        #   number when both grids are cut from the same log-uniform comb
        offset = np.log(grid[0] / self.grid[0]) / step_there
        if not np.isclose(step_here, step_there, rtol=1e-9, atol=0):
            what = ('the step: {0:.6f} km/s per sample here, {1:.6f} km/s'
                    ' in the basis (domain.dv)'.format(dv_here, dv_there))
        elif abs(offset - np.round(offset)) > 1e-6:
            what = ('the anchor: the same step, but the two grids sample'
                    ' other wavelengths (domain.wave0)')
        else:
            what = ('the wavelength domain (domain.wave_min, domain.wave_max):'
                    ' the step and the anchor are the same')
            missing = []
            if grid[0] < self.grid[0] * (1 - 1e-12):
                missing.append('{0:.4f} to {1:.4f} nm'.format(
                    grid[0], self.grid[0]))
            if grid[-1] > self.grid[-1] * (1 + 1e-12):
                missing.append('{0:.4f} to {1:.4f} nm'.format(
                    self.grid[-1], grid[-1]))
            if missing:
                what += ('; the basis has no components from {0}, which this'
                         ' run covers'.format(' and from '.join(missing)))
        objects = ', '.join(sorted(set(str(obj) for obj in
                                       self.training['object']))) or '?'
        lines = [
            f'THE OBSERVER BASIS {self.name} IS NOT ON THE GRID OF THIS RUN: '
            f'THE BASIS MUST BE REBUILT.',
            f'    this run : {grid.size} samples, {grid[0]:.4f} to '
            f'{grid[-1]:.4f} nm, {dv_here:.6f} km/s per sample',
            f'    the basis: {self.grid.size} samples, {self.grid[0]:.4f} to '
            f'{self.grid[-1]:.4f} nm, {dv_there:.6f}'
            f' km/s per sample ({self.path}, '
            f'saved {self.header.get("DATE", "?")})',
            f'    what differs: {what}.',
            '    why: the basis was saved with other PCA2D domain settings'
            ' than this run\'s: by an older LBL (whose PCA2D domain was not'
            ' yet the wavemin and wavemax of the instrument\'s class), or'
            ' with another domain.dv, wave0, wave_min or wave_max.',
            '    what to do: REBUILD THE BASIS ON THIS GRID, with this LBL and'
            ' this run\'s domain settings: run again the joint PCA2D fit that'
            f' made it (PCA2D output_name={self.name!r}, on {objects}), '
            f'then this run.'
            ' Nothing else will do: the components of a basis are not'
            ' re-sampled onto another grid, which would change them.']
        return '\n'.join(lines)

    def check_domain(self, domain: Dict) -> bool:
        """
        The check on_grid makes at the fit, made before anything runs: stop
        (LblPCA2DException, with the text of grid_problem) when a run of these
        domain settings would make its cube on another grid than the
        basis'. The grid is known in advance only when it is the magic grid
        of a given dv: when dv is measured from the spectra (domain.smart_dv)
        or the grid read from an s1d (grid_source 'native'), only the fit
        can tell.

        :param domain: dict, PCA2D's domain section as the run resolves it
                       (wave0, dv, wave_min, wave_max, smart_dv, grid_source)

        :return: bool, True when checked, False when it is left to the fit
        """
        if (domain.get('smart_dv') or
                domain.get('grid_source', 'magic') != 'magic'):
            return False
        keys = ('wave0', 'dv', 'wave_min', 'wave_max')
        if any(domain.get(key) is None for key in keys):
            return False
        grid = magic_grid(domain['wave0'], domain['dv'], domain['wave_min'],
                          domain['wave_max'])
        problem = self.grid_problem(grid)
        if problem:
            raise LblPCA2DException(problem)
        return True

    def check_compatible(self, instrument: str, data_source: str,
                         others: str = '') -> None:
        """
        Stop, with everything needed to understand why and what to do, when
        the basis was made with another instrument's spectra or from
        another DATA_SOURCE's (its INSTRUME and DATASRC cards), or does not
        say which. The same instrument reduced by two pipelines is two
        different things in the observer's frame: each one corrects the
        tellurics, subtracts the OH, divides the blaze and solves the
        wavelengths its own way, and a basis learned on one describes what
        the other leaves wrongly, without anything failing (the grid would
        match). No option to pass anyway: being careful.

        :param instrument: str, LBL's INSTRUMENT of the run
        :param data_source: str, LBL's DATA_SOURCE of the run
        :param others: str, the bases that would do, as a text to add (the
                       caller knows where to look)
        """
        made_inst = str(self.header.get('INSTRUME', '') or '').strip()
        made_src = str(self.header.get('DATASRC', '') or '').strip()
        run_inst = str(instrument or '').strip()
        run_src = str(data_source or '').strip()
        problems = []
        if not made_inst:
            problems.append('the basis does not say which INSTRUMENT it was'
                            ' made with (no INSTRUME card)')
        elif made_inst.upper() != run_inst.upper():
            problems.append('INSTRUMENT differs: the basis was made with {0}'
                            ' spectra, this run is {1}'
                            ''.format(made_inst, run_inst))
        if not made_src:
            problems.append('the basis does not say which DATA_SOURCE it was'
                            ' made from (no DATASRC card)')
        elif made_src.upper() != run_src.upper():
            problems.append('DATA_SOURCE differs: the basis was made from {0}'
                            ' spectra, this run reads {1} spectra'
                            ''.format(made_src, run_src))
        if not problems:
            return
        training = ', '.join(str(obj) for obj in self.training['object'])
        lines = ['observer basis {0} cannot be used for this run:'
                 ''.format(self.name)]
        lines += ['  - {0}'.format(problem) for problem in problems]
        lines += ['',
                  f'  basis   {self.path}',
                  f'          INSTRUMENT {made_inst or "?"}, '
                  f'DATA_SOURCE {made_src or "?"}; '
                  f'trained on {training or "?"} '
                  f'(MJD {float(self.header.get("MJDMIN", np.nan)):.0f} '
                  f'to {float(self.header.get("MJDMAX", np.nan)):.0f}), '
                  f'{self.n_earth} observer components, BASISID {self.ident}',
                  f'  run     INSTRUMENT {run_inst or "?"}, '
                  f'DATA_SOURCE {run_src or "?"}',
                  '',
                  '  Why: each instrument and each pipeline leaves its own'
                  ' residuals in the observer\'s frame (telluric correction,'
                  ' OH subtraction, blaze, wavelength solution); a basis'
                  ' learned on one describes the other wrongly, and nothing'
                  ' would fail to say so.',
                  '  What to do: train a basis on '
                  f'{run_inst or "?"} {run_src or "?"} spectra (PCA2D'
                  ' output_name=..., stars whose BERV sweeps), or give'
                  ' input_name a basis made from them.']
        if others:
            lines += ['  ' + others]
        raise LblPCA2DException('\n'.join(lines))

    def check_dates(self, mjd: np.ndarray, margin: float = 60.0) -> int:
        """How many of these dates fall more than margin days outside the
        training's"""
        mjd = np.asarray(mjd, dtype=float)
        low = self.header.get('MJDMIN', -np.inf) - margin
        high = self.header.get('MJDMAX', np.inf) + margin
        return int(np.sum((mjd < low) | (mjd > high)))


def compatible_bases(data_dir: str, instrument: str, data_source: str) -> str:
    """The observer bases of DATA_DIR made with this instrument from this
    DATA_SOURCE, kept or in pca2d/components, as a sentence (for
    check_compatible)"""
    folders = 'the subfolders of {0} or {1}'.format(
        os.path.join(data_dir, KEPT), os.path.join(data_dir, FOLDER))
    names = []
    for path, kept in observer_files(data_dir, instrument, data_source):
        try:
            head = fits.getheader(path)
        except Exception:                                 # noqa: BLE001
            continue
        if (str(head.get('INSTRUME', '')).upper() == str(instrument).upper()
                and str(head.get('DATASRC', '')).upper() ==
                str(data_source).upper()):
            name = str(head.get('BASISNAM', os.path.basename(path)))
            names.append(name + (' (kept)' if kept else ''))
    if not names:
        msg = 'There is no {0} {1} basis in {2} yet.'
        margs = [instrument, data_source, folders]
        return msg.format(*margs)
    msg = '{0} {1} bases in {2}: {3}.'
    margs = [instrument, data_source, folders, ', '.join(names)]
    return msg.format(*margs)


def load(name: str, data_dir: Optional[str] = None, instrument: str = '',
         data_source: str = '') -> Basis:
    """A saved observer basis, by label (the instrument's, kept in
    DATA_DIR/models/pca2d_<INSTRUMENT>_<DATA_SOURCE> or in DATA_DIR/pca2d/
    components), file name or path"""
    path = basis_path(name, data_dir, instrument, data_source)
    if not os.path.exists(path):
        emsg = 'no observer basis {0} ({1})'
        eargs = [name, path]
        raise FileNotFoundError(emsg.format(*eargs))
    return Basis(path)


def save_stars(run_dir: str, data_dir: str, objects: List[str],
               instrument: str = '',
               name: Optional[str] = None) -> List[str]:
    """
    Save each star's part of a finished fit, one file per star:
    PCA2D_Star_<object>[_<name>]_<instrument>.fits

        PRIMARY      header only: the star, the instrument, the grid, NSTAR,
                     the MJD range, the code
        WAVE         the grid [nm], in the star's frame
        TEMPLATES    (2, NPIX): the star's spectrum, even and odd orders
        COMPONENTS   (NSTAR, NPIX): the star-frame components (shared by the
                     stars of a joint fit)
        AMPLITUDES   one row per exposure: file, BJD, BERV, the amplitudes
        INPUTS       the star's input exposures and their SNR, as the
                     observer file's (SNRMED... in the header)

    :param run_dir: str, the fit's folder
    :param data_dir: str, LBL's DATA_DIR
    :param objects: list of str, the stars of the fit, in its order
    :param instrument: str, LBL's instrument
    :param name: str, the fit's output name, if it has one

    :return: list of str, the files written
    """
    fit = np.load(os.path.join(run_dir, 'fit.npz'), allow_pickle=False)
    grid = np.asarray(fit['grid'], dtype=float)
    star_pcs = np.asarray(fit['P'], dtype=float)
    templates = (np.asarray(fit['templates'], dtype=float)
                 if 'templates' in fit.files else
                 np.zeros((2 * len(objects), grid.size)))
    parity = np.asarray(fit['parity'], dtype=int)
    member = parity // 2 if len(objects) > 1 else np.zeros_like(parity)
    keep = ~np.asarray(fit['rejected'], dtype=bool)
    filename = np.asarray(fit['filename'])
    first = np.ones(len(parity), dtype=bool)
    first[1:] = filename[1:] != filename[:-1]
    star = np.array([objects[member_index] if member_index < len(objects)
                     else '?' for member_index in member])
    # the input exposures and their SNR (INPUTS), each star its own
    inputs = _fit_inputs(run_dir, fit, star, keep)
    written = []
    for index, obj in enumerate(objects):
        rows = first & keep & (member == index)
        mjd = np.asarray(fit['bjd'], dtype=float)[rows] - 2400000.5
        primary = fits.Header()
        cards = [('OBJECT', obj, 'the star'),
                 ('INSTRUME', instrument, 'LBL instrument'),
                 ('NSTAR', int(star_pcs.shape[0]), 'star-frame components'),
                 ('WAVE0', float(grid[0]), 'nm, first sample of the grid'),
                 ('DV', float(fit['dv']), 'km/s per sample'),
                 ('NPIX', int(grid.size), 'samples of the grid'),
                 ('MJDMIN', float(np.min(mjd)) if mjd.size else np.nan,
                  'first row'),
                 ('MJDMAX', float(np.max(mjd)) if mjd.size else np.nan,
                  'last row'),
                 ('NROWS', int(rows.sum()), 'rows (exposures, nights)'),
                 ('NOBJ', len(objects), 'stars of the fit (joint if > 1)'),
                 ('CODE', str(fit['pca2d_code']), 'pca2d code of the fit'),
                 ('RUNDIR', os.path.basename(os.path.normpath(run_dir)),
                  'the fit it comes from'),
                 ('DATE', datetime.datetime.now().isoformat(
                     timespec='seconds'), 'when it was saved')]
        for key, value, comment in cards:
            if isinstance(value, float) and not np.isfinite(value):
                continue
            primary[key] = (value, comment)
        own = (None if inputs is None
               else inputs[np.asarray(inputs['object']) == str(obj)])
        _snr_cards(primary, own)
        if 'earth_basis' in fit.files and str(fit['earth_basis']):
            primary['EARTHBAS'] = (str(fit['earth_basis']),
                                   'observer basis, frozen')
            primary['EARTHBID'] = (str(fit['earth_basis_id']),
                                   'its BASISID')
        amplitudes = Table(dict(filename=filename[rows],
                                bjd=np.asarray(fit['bjd'])[rows],
                                berv=np.asarray(fit['berv'])[rows]))
        star_amplitudes = np.asarray(fit['a'], dtype=float)
        for comp in range(star_amplitudes.shape[1]):
            amplitudes['a{0}'.format(comp + 1)] = (
                star_amplitudes[rows, comp])
        label = obj if not name else '{0}_{1}'.format(obj, name)
        out = component_file('star', label, instrument, data_dir)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        hdus = [fits.PrimaryHDU(header=primary),
                fits.ImageHDU(grid, name='WAVE'),
                fits.ImageHDU(templates[2 * index:2 * index + 2],
                              name='TEMPLATES'),
                fits.ImageHDU(star_pcs, name='COMPONENTS'),
                fits.BinTableHDU(amplitudes, name='AMPLITUDES')]
        if own is not None:
            hdus.append(fits.BinTableHDU(own, name='INPUTS'))
        fits.HDUList(hdus).writeto(out, overwrite=True)
        written.append(out)
    return written
