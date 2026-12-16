"""Build the registered data and weight cubes, from s1d or from t.fits.

The cube has one row per *measurement*, not per exposure. With s1d input that
is the same thing. With t.fits input each exposure contributes two rows, the
even orders and the odd orders resampled separately onto the same destination
grid (see pca2d/tfits.py for why two is the right number). Rows carry
`exposure` and `parity` columns so the two halves can be recombined afterwards.

With input.nightly_stack the "measurement" is a whole night rather than a
single exposure: every exposure is still registered individually, with its own
BERV, and only then are they coadded. See pca2d/nights.py.
"""

from __future__ import annotations

import os
import re
import shutil
import warnings
from collections import Counter
from typing import (Any, Callable, Deque, Dict, Generator, Iterable, List,
                    Optional, Tuple)

import numpy as np
from astropy import constants
from astropy.table import Table

from lbl.core import provenance
from lbl.core.base_classes import LblPCA2DException, LblPCA2DInsufficientRows

from . import grids
from . import io as spio
from . import nights as spnights
from . import preprocess as prep
from . import readers as _readers
from . import tfits as sptf
from .config import cache_key, spectra_dir
from .logger import log
from .progress import bar as _bar


def object_key(name: Any) -> str:
    """An object name reduced to what identifies it: upper case, letters and
    digits only, so 'Star', 'STAR', 'Abc-123' and 'ABC 123' are two names and
    not four."""
    return re.sub(r'[^0-9A-Z]', '', str(name or '').upper())


def one_object(meta: Dict[str, Any],
               inp: Dict[str, Any]) -> Dict[str, Any]:
    """A CAMPAIGN IS ONE OBJECT, HENCE ONE VELOCITY.

    `meta["object"]` comes from the header, and an observer writes whatever
    they want: an archive campaign can carry a catalogue name, a common name
    and a Bright Star number for the SAME star depending on the year.
    Everything that groups by object would then take them for several
    targets, and each one would get its own systemic velocity, its own
    common mask and its own SNR threshold. A stellar line then jumps from
    one block of observations to the next in the river plot, with no
    relation at all to the BERV, only because the name changes.

    The campaign's name is the one the user gives, not the one the header
    carries: the user is the one who decides what a target is.
    """
    wanted = inp.get('object')
    if wanted:
        meta = dict(meta)
        meta['object'] = str(wanted)
    return meta


def same_object(meta: Dict[str, Any], wanted: Any) -> bool:
    """Whether a file's OBJECT, or the pipeline's DRSOBJN, names the object
    wanted.

    Compared as object_key, never as typed. OBJECT is what somebody typed into
    an observing form, and can differ in case and punctuation from the name
    the reduction pipeline or the folder uses, which an exact comparison would
    skip one file at a time.

    SEVERAL NAMES ARE ACCEPTED. `wanted` can be a list, because an archive
    rarely covers several years without a change of spelling: the same star
    can be written with its catalogue name one year and its Bayer name the
    next, and no normalisation brings a catalogue name close to a Bayer name.
    Giving both is the only honest answer; guessing it would be a bad one,
    because it would one day mix up two stars.
    """
    # '*': every file in the folder is the target. That is the case in LBL,
    # where the science/<object> folder defines the object and where its
    # name need not be the one in the headers (lbl.recipes.lbl_pca2d)
    if wanted == '*':
        return True
    keys = {object_key(candidate) for candidate in
            (wanted if isinstance(wanted, (list, tuple, set)) else [wanted])
            if candidate}
    return any(object_key(meta.get(name)) in keys
               for name in ('object', 'drsobjn') if meta.get(name))

C_KMS = constants.c.to('km/s').value

# Storage dtype of the cube, and not a knob. float64 doubles four arrays of
# (rows x samples) for nothing the fit can use: the data are photon counts
# carrying five or six significant digits, every weighted sum accumulates in
# float64 whatever this says, and on a few hundred exposures the difference is
# gigabytes and whether the fit holds in memory at all. Not a configuration
# setting: nobody has a reason to change it.
CUBE_DTYPE = np.dtype('float32')


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------
def _cache_dir(config: Dict[str, Any]) -> str:
    """Where this configuration's cube lives on disk.

    The input format is in the name, not only in the hash, so that a directory
    listing of the cache says what each cube is. The hash already depends on it
    (input.format is part of the hashed config), so this is labelling rather
    than disambiguation, and that is the point.
    """
    from . import cache as _cache
    directory = _cache.ensure(config)
    fmt = str(config['input'].get('format', 'tfits'))
    return os.path.join(directory,
                        'cube_{}_{}'.format(fmt, cache_key(config)))


def _cached_exposures(path: str) -> int:
    """How many exposures a cached cube holds: its members (one row per
    exposure, MEMBERS_FILE) when they are there, else its rows' files"""
    members = os.path.join(path, MEMBERS_FILE)
    try:
        if os.path.exists(members):
            names = Table.read(members, format='ascii.csv')['filename']
        else:
            names = Table.read(os.path.join(path, 'meta.fits'))['filename']
    except Exception:                                     # noqa: BLE001
        return -1
    return len({os.path.basename(str(name)) for name in names})


def _load_cache(
        path: str
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray,
                    Optional[np.ndarray], Table]]:
    """Read a cached cube back. Returns None if it is absent or incomplete."""
    needed = ['grid.npy', 'data.npy', 'sigma.npy', 'meta.fits']
    if not all(os.path.exists(os.path.join(path, name)) for name in needed):
        return None
    log('loading cached cube from {}'.format(path))
    grid = np.load(os.path.join(path, 'grid.npy'))
    data = np.load(os.path.join(path, 'data.npy'))
    sigma = np.load(os.path.join(path, 'sigma.npy'))
    trans_path = os.path.join(path, 'trans.npy')
    trans = np.load(trans_path) if os.path.exists(trans_path) else None
    meta = Table.read(os.path.join(path, 'meta.fits'))
    log('cube: {} rows x {} pixels'.format(*data.shape), 'value')
    return grid, data, sigma, trans, meta


def _save_cache(path: str, grid: np.ndarray, data: np.ndarray,
                sigma: np.ndarray, trans: Optional[np.ndarray],
                meta: Table) -> None:
    """Write the cube as separate .npy files rather than one compressed npz.

    A full-domain cube of a few hundred exposures is several GB.
    np.savez_compressed on that spends minutes in zlib for a file that barely
    compresses (the payload is float32 noise) and has to hold the whole thing
    in memory twice. Plain .npy files write at disk speed and can be
    memory-mapped later if it ever comes to that.
    """
    tmp = path + '.partial'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    np.save(os.path.join(tmp, 'grid.npy'), grid)
    np.save(os.path.join(tmp, 'data.npy'), data)
    np.save(os.path.join(tmp, 'sigma.npy'), sigma)
    if trans is not None:
        np.save(os.path.join(tmp, 'trans.npy'), trans)
    meta.write(os.path.join(tmp, 'meta.fits'), overwrite=True)
    if _PENDING_TEMPLATE is not None:
        # the high-pass template travels with the cube: `correct` must
        # filter the spectra exactly as the fit did
        np.save(os.path.join(tmp, TEMPLATE_FILE), _PENDING_TEMPLATE)
    if _PENDING_MEMBERS is not None:
        # which exposure went into which row: what `correct` matches an
        # exposure to its row by, once a night is cut into bundles
        Table(rows=_PENDING_MEMBERS, names=MEMBER_COLUMNS).write(
            os.path.join(tmp, MEMBERS_FILE), format='ascii.csv',
            overwrite=True)
    shutil.rmtree(path, ignore_errors=True)
    os.rename(tmp, path)
    log('cached cube -> {}'.format(path))


# --------------------------------------------------------------------------
# destination grid
# --------------------------------------------------------------------------
def destination_grid(
        config: Dict[str, Any], files: List[str]
) -> Tuple[np.ndarray, float]:
    """The common wavelength grid every spectrum is resampled onto."""
    dom = config['domain']
    source = dom.get('grid_source', 'magic')
    if source == 'native':
        if config['input'].get('format', 'tfits') == 'tfits':
            raise LblPCA2DException(
                "domain.grid_source = 'native' needs an s1d file to read"
                " the grid from; t.fits carry no common grid. Use 'magic'."
            )
        grid = spio.magic_grid(files[0], dom['wave_min'], dom['wave_max'])
        msg = 'recycling the native s1d_v grid from {}'
        margs = [os.path.basename(files[0])]
        log(msg.format(*margs))
    else:
        if dom.get('dv') is None:
            raise LblPCA2DException(
                'domain.dv is null and nothing has measured it. It is'
                ' measured from the data only when domain.smart_dv is on'
                ' AND the run names an object, as'
                ' `lbl_pca2d --object NAME` does; reading a config'
                ' straight into this stage does not. Put a number in'
                ' domain.dv or go through the one command.')
        grid = grids.magic_grid(dom['wave0'], dom['dv'], dom['wave_min'],
                                dom['wave_max'])
        msg = 'magic grid: anchor {:.3f} nm, step {:.4f} km/s'
        margs = [float(dom['wave0']), float(dom['dv'])]
        log(msg.format(*margs))
    var_dv = grids.grid_dv(grid)
    msg = 'domain {:.1f}-{:.1f} nm -> {} pixels at {:.4f} km/s'
    margs = [dom['wave_min'], dom['wave_max'], grid.size, var_dv]
    log(msg.format(*margs), 'value')
    return grid, var_dv


def resolve_stacking(config: Dict[str, Any], n_files: int,
                     n_pixels: int) -> Tuple[bool, str]:
    """Whether to coadd each night, and why. Returns (stack, reason).

    Coadding a night is not a modelling choice and never was: it exists so the
    fit holds in memory. Every exposure is registered with its own BERV before
    it is added, so nothing is smeared either way, and fitting the individual
    spectra is strictly more information. So the default is `auto`: fit every
    file unless the fit would not fit.

    The budget compared against is `output.max_memory_gb`, a CONFIG value, and
    deliberately not the machine's actual RAM. The decision has to be a pure
    function of the configuration, because the configuration is what the cube
    cache key hashes: if it depended on the machine, the same key would name a
    stacked cube on one computer and an unstacked one on another, and nothing
    downstream would notice.

    What the budget is spent on is the FIT, not the cube. The cube is float32
    and its own limit is checked separately; the fit promotes to float64 and
    holds four arrays of (rows, pixels) at its peak: the data, the weights,
    the star block carried into every frame, and the observer block.
    """
    inp = config['input']
    asked = inp.get('nightly_stack', 'auto')
    rows = 2 * int(n_files)                       # even and odd order parities
    # two arrays at the fit's own storage dtype, the data and the weights, plus
    # the two float64 temporaries the model costs: the bases stay float64, so
    # the star block carried into every frame and the observer block are
    # float64 whatever the cube is stored as
    if 'twoframe' in config:
        item = np.dtype(
            config['twoframe'].get('dtype', 'float64')).itemsize
    else:
        item = 8
    need = rows * int(n_pixels) * (2 * item + 2 * 8) / 1e9
    budget = float(config['output'].get('max_memory_gb') or 0.0)
    if asked is True or str(asked).lower() == 'true':
        return True, 'asked for'
    if asked is False or str(asked).lower() == 'false':
        return False, 'asked for; the fit needs about {:.1f} GB'.format(need)
    if not budget:
        return False, 'auto, and no output.max_memory_gb to weigh it against'
    if need <= budget:
        return False, ('auto: the fit needs about {:.1f} GB of the {:.1f} GB'
                       ' budget, so every file is fitted on its own'
                       .format(need, budget))
    return True, ('auto: fitting every file would need about {:.1f} GB,'
                  ' above the {:.1f} GB budget, so nights are coadded'
                  .format(need, budget))


def _check_memory(config: Dict[str, Any], n_rows: int, n_pixels: int,
                  n_arrays: int = 4) -> float:
    """Refuse to allocate a cube that will not fit, with a useful message.

    Four arrays of that shape are live at the peak: data, sigma, transmission
    and, once cube.build_weights has run, the weights. The mean subtraction is
    done in place, but the band-restricted block handed to the decomposition is
    an extra copy of a fraction of it in pca.fit_dtype.
    """
    gigabytes = n_rows * n_pixels * CUBE_DTYPE.itemsize * n_arrays / 1e9
    msg = ('cube footprint: {} rows x {} pixels x {} arrays ({}) ='
           ' {:.2f} GB')
    margs = [n_rows, n_pixels, n_arrays, CUBE_DTYPE.name, gigabytes]
    log(msg.format(*margs), 'value')
    limit = config['output'].get('max_memory_gb')
    if limit and gigabytes > float(limit):
        emsg = ('the cube would need {:.1f} GB, above output.max_memory_gb ='
               ' {:.1f}. Narrow domain.wave_min/wave_max, set input.max_files,'
               ' or raise the limit if the machine really has the memory.')
        eargs = [gigabytes, float(limit)]
        raise MemoryError(emsg.format(*eargs))
    return gigabytes


# --------------------------------------------------------------------------
# inverse-variance coadder
# --------------------------------------------------------------------------
class _Coadder:
    """Accumulate registered rows into their output group.

    A group is one exposure by default, or one night when input.nightly_stack
    is on. Within a group the rows are combined by inverse variance, per parity
    and per grid column:

        y = sum(w y) / sum(w),  sigma = 1 / sqrt(sum w),  w = 1 / sigma^2

    which is the right answer for the mean of independent measurements and,
    just as importantly, is the operation that lets a pixel be rejected in one
    exposure and kept in the next without leaving a hole.

    Groups are assumed to arrive contiguously (the file list is time-ordered
    upstream), so only the open group's accumulators are ever in memory.
    """

    def __init__(self, n_groups: int, n_parity: int, n_pixels: int,
                dtype: np.dtype, with_trans: bool) -> None:
        self.n_parity = n_parity
        self.n_pixels = n_pixels
        self.data = np.zeros((n_groups * n_parity, n_pixels), dtype=dtype)
        self.sigma = np.full((n_groups * n_parity, n_pixels), np.nan,
                             dtype=dtype)
        self.trans = (np.zeros((n_groups * n_parity, n_pixels), dtype=dtype)
                      if with_trans else None)
        self.rows: List[Dict[str, Any]] = []
        self.n_groups = 0
        self._label: Optional[str] = None
        self._sw = np.zeros((n_parity, n_pixels))
        self._swy = np.zeros((n_parity, n_pixels))
        self._swt = np.zeros((n_parity, n_pixels))
        self._meta: List[Dict[str, Any]] = []
        #: (exposure, the name of the rows it went into, the group's label):
        #: which row an exposure is, once several are coadded into one
        self.members: List[Tuple[Any, ...]] = []

    def add(self, label: str, values: np.ndarray, sigma: np.ndarray,
            trans: Optional[np.ndarray], good: np.ndarray,
            meta: Dict[str, Any]) -> None:
        if self._label is not None and label != self._label:
            self.flush()
        self._label = label
        self._meta.append(meta)
        for parity in range(self.n_parity):
            keep = (good[parity] & np.isfinite(sigma[parity])
                   & (sigma[parity] > 0))
            if not np.any(keep):
                continue
            weight = np.zeros(self.n_pixels)
            sigma64 = np.asarray(sigma[parity], dtype=np.float64)
            weight[keep] = 1.0 / sigma64[keep] ** 2
            self._sw[parity] += weight
            self._swy[parity] += weight * np.where(keep, values[parity], 0.0)
            if trans is not None:
                self._swt[parity] += weight * np.where(keep, trans[parity],
                                                        0.0)

    def flush(self) -> None:
        """Close the open group and write its rows out."""
        if self._label is None:
            return
        merged = _merge_meta(self._meta)
        merged['night'] = self._label
        merged['n_exposures'] = len(self._meta)
        for meta in self._meta:
            self.members.append((os.path.basename(str(meta['filename'])),
                                 os.path.basename(str(merged['filename'])),
                                 str(self._label),
                                 float(meta.get('bjd', np.nan)),
                                 member_berv(meta),
                                 float(meta.get('snr_orders', np.nan)),
                                 float(meta.get('snr_band', np.nan))))
        for parity in range(self.n_parity):
            slot = self.n_groups * self.n_parity + parity
            # A NON-ZERO WEIGHT IS NOT A USABLE WEIGHT. sigma is
            # 1/sqrt(sum of the weights), and the cube is float32: below a
            # weight of 1e-77 the sigma exceeds 3.4e38 and becomes inf on
            # conversion. An inf is not wrong (it weighs zero) but it
            # contaminates every sum that meets it, and numpy warns each time.
            # It happens where orders overlap enough that a sample receives
            # only the dying edge of an order. What does not fit in the
            # cube's type is therefore declared dead, which is the same thing
            # said plainly.
            biggest = float(np.finfo(self.sigma.dtype).max)
            live = self._sw[parity] > 1.0 / (biggest * biggest)
            with np.errstate(invalid='ignore', divide='ignore'):
                self.data[slot] = np.where(
                    live, self._swy[parity] / self._sw[parity], 0.0)
                self.sigma[slot] = np.where(
                    live, 1.0 / np.sqrt(self._sw[parity]), np.nan)
                if self.trans is not None:
                    self.trans[slot] = np.where(
                        live, self._swt[parity] / self._sw[parity], 0.0)
            row = dict(merged)
            row['exposure'] = self.n_groups
            row['parity'] = parity
            row['parity_name'] = (sptf.PARITY_NAMES[parity]
                                  if self.n_parity == 2 else 'all')
            row['n_good_columns'] = int(live.sum())
            self.rows.append(row)
        self.n_groups += 1
        self._label = None
        self._meta = []
        self._sw[:] = 0.0
        self._swy[:] = 0.0
        self._swt[:] = 0.0

    def result(
            self
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Table]:
        self.flush()
        set_pending_members(self.members)
        n_rows = self.n_groups * self.n_parity
        trans = self.trans[:n_rows] if self.trans is not None else None
        return self.data[:n_rows], self.sigma[:n_rows], trans, Table(self.rows)


_MEAN_KEYS = ('bjd', 'mjdmid', 'berv', 'berv_obs', 'berv_bary', 'vstar',
              'bervmax',
              'airmass', 'airmass_start',
              'airmass_end', 'seeing', 'humidity', 'sun_elevation',
              'median_flux', 'nan_fraction')


def _merge_meta(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collapse the metadata of the exposures that went into one group.

    Times and conditions are averaged, exposure time adds up, and the band SNR
    adds in quadrature -- which is what coadding n exposures actually does to
    it, and what makes the quality cuts mean the same thing before and after
    stacking.
    """
    if len(rows) == 1:
        return dict(rows[0])
    merged = dict(rows[0])
    for key in _MEAN_KEYS:
        # only the keys the rows have: berv_bary and vstar exist only with
        #   orbits, and NaN columns would appear in every other cube
        if key not in rows[0]:
            continue
        values = np.array([row.get(key, np.nan) for row in rows], dtype=float)
        with np.errstate(invalid='ignore'):
            if np.any(np.isfinite(values)):
                merged[key] = float(np.nanmean(values))
            else:
                merged[key] = np.nan
    exptimes = [row.get('exptime', np.nan) for row in rows]
    merged['exptime'] = float(np.nansum(exptimes))
    for key in ('snr_band', 'snr_orders'):
        if key not in rows[0]:
            continue
        snr = np.array([row.get(key, np.nan) for row in rows], dtype=float)
        snr = snr[np.isfinite(snr)]
        merged[key] = float(np.sqrt(np.sum(snr ** 2))) if snr.size else np.nan
    merged['filename'] = rows[0]['filename']
    return merged


#: the formats where each ORDER is a row, which _build_tfits can read: a
#: t.fits, an archive S2D, an e2ds. What they have in common is not the name
#: but the shape, and the shape is what decides the builder.
ORDER_FORMATS = frozenset({'tfits', 's2d', 'e2ds'})

#: the formats already stitched onto a single grid, which _build_s1d can read
FLAT_FORMATS = frozenset({'s1d'})


# --------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------
def build_cube(
        config: Dict[str, Any], own_fit: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Table]:
    """Read every spectrum, high-pass it, register it and stack.

    `own_fit` False: the cube of one object of a joint fit, whose rows join
    the others' (it needs one row, not more rows than the fit has
    components; _require_rows).

    Returns (grid, data, sigma, trans, meta). `data` is the high-passed log
    spectrum on the common grid, `sigma` its per-pixel uncertainty with NaN
    marking unusable samples, `trans` the telluric transmission carried through
    the identical resampling, and `meta` one row per cube row.
    """
    out = config['output']
    inp = config['input']
    source = spectra_dir(config)
    files = spio.find_spectra(source, inp['pattern'], inp['max_files'])
    # groups of modes not settled yet (a caller other than cli.resolve): the
    #   one most files are in, before the cache key is taken
    _readers.settle_drs_modes(config, files)
    cache = _cache_dir(config)
    # THE SPECTRA A CUBE IS MADE FROM, as a token (lbl.core.provenance),
    #   beside its meta.fits: the cache key holds the configuration, not the
    #   files, so a cube of the same configuration made from other spectra
    #   (some added, removed or cleaned again) is built again rather than
    #   reused. A cube made before tokens existed is kept, and given its
    #   token, when it holds as many exposures as there are files and none is
    #   newer than it
    inputs_token = provenance.token(files)
    stamp = os.path.join(cache, 'meta.fits')
    if out['use_cache'] and out.get('reuse_cache', True):
        if (os.path.exists(stamp) and provenance.recorded(stamp) is None
                and not provenance.older_than(stamp, files)
                and _cached_exposures(cache) == len(files)):
            provenance.record(stamp, inputs_token, len(files))
        if provenance.is_current(stamp, inputs_token):
            cached = _load_cache(cache)
            if cached is not None:
                return cached
        elif os.path.exists(stamp):
            msg = ('the cached cube {} was made from other spectra than'
                   ' the {} in {}: building it again')
            margs = [cache, len(files), source]
            log(msg.format(*margs), 'warn')

    if len(files) == 0:
        emsg = 'no files matched {}/{}'
        eargs = [source, inp['pattern']]
        raise LblPCA2DException(emsg.format(*eargs))
    log('found {} files in {}'.format(len(files), source), 'value')

    grid, _ = destination_grid(config, files)
    # WHAT `format` DECIDES: one spectrum per ORDER or a spectrum already
    # stitched. The names are those of the file formats (t.fits, S2D, e2ds,
    # s1d), but the only thing that changes here is the dimension:
    # _build_tfits walks through the orders, _build_s1d through a single
    # grid. The name also serves to label the cached cube, so that a listing
    # of the folder says which format it comes from.
    fmt = str(inp.get('format', 'tfits'))
    snippets: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
    if fmt in ORDER_FORMATS:
        result = _build_tfits(config, files, grid, snippets, own_fit)
    elif fmt in FLAT_FORMATS:
        result = _build_s1d(config, files, grid, own_fit)
    else:
        known = ', '.join(sorted(ORDER_FORMATS | FLAT_FORMATS))
        emsg = 'unknown input.format: {!r} (expected one of {})'
        eargs = [fmt, known]
        raise LblPCA2DException(emsg.format(*eargs))

    grid, data, sigma, trans, meta = result
    # the longitude its nights were cut at (local noon there), with the cube:
    #   what a later stage reads its nights by when given no configuration
    spnights.record_longitude(meta, config)
    # written whenever the cache is on, rebuild or not: what a rebuild rebuilds
    # is the cube on disk, and the stages after this one read it from there
    if out['use_cache']:
        _save_cache(cache, grid, data, sigma, trans, meta)
        provenance.record(stamp, inputs_token, len(files))
        # after _save_cache, which replaces the whole directory
        _write_snippets(cache, snippets)
    return grid, data, sigma, trans, meta


def _figure_blocks(
        config: Dict[str, Any], grid: np.ndarray
) -> List[Tuple[int, int]]:
    """The grid blocks around output.windows, as grids.window_block
    cuts them."""
    blocks = []
    var_dv = grids.grid_dv(grid)
    for spec in config['output'].get('windows') or []:
        try:
            centre, width = grids.parse_window(spec)
        except ValueError:
            continue
        block = grids.window_block(grid, centre, width, var_dv)
        if block is not None and block not in blocks:
            blocks.append(block)
    return blocks


def _write_snippets(
        cube_dir: str,
        snippets: Dict[Tuple[int, int], Dict[str, np.ndarray]]
) -> None:
    """The raw flux kept during the build, one file per window block."""
    from . import cache as _cache

    for (block_lo, block_hi), by_file in sorted(snippets.items()):
        _cache.write_snippet(cube_dir, block_lo, block_hi, by_file)
    if snippets:
        msg = ('kept the raw flux around {} figure windows, {} spectra'
               ' each, in {}')
        margs = [len(snippets),
                max(len(by_file) for by_file in snippets.values()),
                os.path.join(cube_dir, 'snippets')]
        log(msg.format(*margs), 'value')


# --------------------------------------------------------------------------
# t.fits path
# --------------------------------------------------------------------------
#: what every process of a pool holds, set once by _pool_init
_POOL_STATE: Dict[str, Any] = {}


def _pool_init(state: Dict[str, Any]) -> None:
    _POOL_STATE.clear()
    _POOL_STATE.update(state)


def _pool_ping() -> bool:
    return True


def _pool_prepare(path: str) -> Dict[str, Any]:
    """_prepare_exposure in a process, and, when the high pass waits for the
    template, the exposure already in the star's frame (_star_frame_row)."""
    state = _POOL_STATE
    out = _prepare_exposure(path, state['config'], state['grid'],
                            state['blocks'])
    if out['status'] == 'ok' and state['deferred']:
        out['meta']['_moved'] = _star_frame_row(
            out['values'], out['good'], float(out['meta']['berv']),
            state['grid'], state['config'])
    return out


def _pool_highpass(
        item: Tuple[np.ndarray, np.ndarray, np.ndarray, List[Any], float]
) -> Tuple[np.ndarray, np.ndarray]:
    state = _POOL_STATE
    return _highpass_one(*item, state['template'], state['grid'],
                         state['config'])


def _parallel_map(function: Callable[[Any], Any], items: Iterable[Any],
                  workers: int, state: Dict[str, Any],
                  sequential: Callable[[Any], Any],
                  ahead: Optional[int] = None) -> Generator[Any, None, None]:
    """function(item) for every item, in order, in `workers` processes, with
    at most `ahead` items in flight (twice the workers by default) so that a
    slow consumer never holds every result. Each process gets `state` once.
    `sequential(item)` is the same thing in this process: what runs with one
    worker, or when a pool cannot be started.

    PROCESSES, NOT THREADS: reading and resampling an exposure is mostly the
    construction of FITPACK splines, which keep the interpreter's lock, and
    four threads did it no faster than one. The processes are spawned (macOS'
    default and the only safe start there), so they import lbl afresh and
    get everything else through `state`."""
    import sys
    main = getattr(sys.modules.get('__main__'), '__file__', None)
    if workers > 1 and main is not None and not os.path.isfile(main):
        # a script read from standard input (python - <<EOF): spawned
        # processes re-import the main script by its path, there is none, and
        # the pool never starts. One at a time instead
        workers = 1
    if workers <= 1:
        for item in items:
            yield sequential(item)
        return
    import multiprocessing
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor
    try:
        pool = ProcessPoolExecutor(
            max_workers=workers, initializer=_pool_init, initargs=(state,),
            mp_context=multiprocessing.get_context('spawn'))
        pool.submit(_pool_ping).result(timeout=300)
    except Exception as exc:                                  # noqa: BLE001
        msg = 'no pool of {} processes ({}): one exposure at a time'
        margs = [workers, exc]
        log(msg.format(*margs), 'warn')
        for item in items:
            yield sequential(item)
        return
    ahead = int(ahead or 2 * workers)
    with pool:
        pending: Deque[Any] = deque()
        for item in items:
            pending.append(pool.submit(function, item))
            if len(pending) >= ahead:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _prepare_exposure(path: str, config: Dict[str, Any], grid: np.ndarray,
                      blocks: List[Tuple[int, int]]) -> Dict[str, Any]:
    """Everything _build_tfits does to one exposure before the coadd: read it,
    check it is the object and passes the quality cuts, resample it, keep the
    figure snippets. Nothing logged here: the messages come back in "log", for
    the caller to say in the files' order. status is "ok", "rejected"
    (counted as such), or "skipped" (another object, unreadable)."""
    dom = config['domain']
    inp = config['input']
    out: Dict[str, Any] = dict(status='skipped', log=[])
    try:
        payload = _readers.read_any(path, config)
    except Exception as exc:                        # noqa: BLE001
        out['log'].append(('skipping {} ({})'.format(
            os.path.basename(path), exc), 'warn'))
        return out

    meta = dict(payload['meta'])
    if inp['object'] is not None and not same_object(
            meta, inp.get('object_header') or inp['object']):
        out['log'].append(('skipping {} (OBJECT={}, DRSOBJN={}, not {})'
                           .format(meta['filename'], meta['object'],
                              meta.get('drsobjn'),
                              inp.get('object_header') or inp['object']),
                           'warn'))
        return out
    meta = one_object(meta, inp)
    meta['snr_band'] = sptf.band_snr(payload, dom['wave_min'], dom['wave_max'])
    # every order's median: the SNR the LBL window shows, which a basis
    #   keeps for each of its input exposures (basis INPUTS)
    meta['snr_orders'] = sptf.exposure_snr(payload)
    usable = np.isfinite(payload['flux']) & (payload['flux'] > 0)
    meta['median_flux'] = (float(np.median(payload['flux'][usable]))
                           if usable.any() else np.nan)
    meta['nan_fraction'] = float(1.0 - usable.mean())

    # THE EXPOSURE'S WAVELENGTHS, and not the grid: this is the only branch
    # that has them, and the criterion that rejects a solution that goes
    # backward needs to see them order by order.
    reason = _quality_reason(meta, payload['wave'], config['quality'],
                             _nights_longitude(config))
    if reason is not None:
        out['log'].append(('rejecting {}: {}'.format(meta['filename'],
                           reason), 'warn'))
        out.update(status='rejected', reason=reason)
        return out

    # each exposure is registered with its OWN BERV before it is coadded:
    # within a night the BERV moves by up to about 0.5 km/s, of the order of
    # a destination pixel, and stacking first would smear every stellar line
    # by that much
    values, sig, trans, good, n_orders, segments = sptf.resample_exposure(
        payload, grid, config)
    if n_orders == 0 or not good.any():
        out['log'].append(('rejecting {}: no order survived in the domain'
                           .format(meta['filename']), 'warn'))
        out.update(status='rejected',
                   reason='no order survived in the domain')
        return out
    out.update(status='ok', meta=meta, values=values, sigma=sig,
               trans=trans, good=good, segments=segments,
               snippets={(block_lo, block_hi): sptf.raw_block(
                   payload, grid, block_lo, block_hi, config)
                         for block_lo, block_hi in blocks},
               ratio=_parity_agreement(values, sig, good, segments,
                                       config['highpass']))
    return out


def _build_tfits(
        config: Dict[str, Any], files: List[str], grid: np.ndarray,
        snippets: Optional[Dict[Tuple[int, int], Dict[str, np.ndarray]]]
        = None, own_fit: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Table]:
    dom = config['domain']
    inp = config['input']
    n_pixels = grid.size

    stack, why = resolve_stacking(config, len(files), n_pixels)
    msg = 'nightly stacking: {} ({})'
    margs = ['on' if stack else 'off', why]
    log(msg.format(*margs), 'value')
    files, labels = spnights.group_files(
        files, stack, extension=1,
        bundle=spnights.bundle_settings(inp) if stack else None,
        berv_of=lambda path: _readers.file_observer_berv(config, path),
        orbits=config['registration'].get('orbits'),
        velocities=config['registration'].get('velocities'),
        longitude=spnights.config_longitude(config) if stack else None)
    n_groups = len(set(labels))
    _check_memory(config, 2 * n_groups, n_pixels)

    use_recon = config['weights'].get('telluric_mode') == 'recon'
    coadd = _Coadder(n_groups, 2, n_pixels, CUBE_DTYPE, use_recon)

    n_rejected = 0
    #: why the rejected ones were, and how many for each reason
    reasons: Counter = Counter()
    #: the exposures waiting for the template, when the high-pass is deferred
    held: List[Tuple[str, np.ndarray, np.ndarray, Optional[np.ndarray],
                     np.ndarray, Dict[str, Any],
                     List[Tuple[int, int, int]]]] = []
    n_used = 0
    parity_ratio: List[float] = []
    blocks = _figure_blocks(config, grid) if snippets is not None else []

    # IN PROCESSES, A FEW EXPOSURES AHEAD (input.workers): reading and
    # resampling an exposure needs nothing from the others. The coadd itself
    # stays here, in the files' order, so the sums are made in the same order
    # and the cube is the same to the bit.
    deferred_hp = bool(config['highpass'].get('against_template'))
    jobs = list(zip(files, labels))
    prepared = _parallel_map(
        _pool_prepare, files, int(inp.get('workers') or 1),
        dict(config=config, grid=grid, blocks=blocks, deferred=deferred_hp),
        sequential=lambda path: _prepare_exposure(path, config, grid, blocks))
    for (path, label), out in _bar(zip(jobs, prepared), total=len(files),
                                   desc='reading spectra', unit='file'):
        for message, level in out['log']:
            log(message, level)
        if out['status'] == 'rejected':
            n_rejected += 1
            reasons[out.get('reason', '')] += 1
        if out['status'] != 'ok':
            continue
        meta = out['meta']
        values, sig, trans, good, segments = (out['values'], out['sigma'],
                                           out['trans'], out['good'],
                                           out['segments'])
        # The raw flux around every figure window, from the spectrum already in
        # memory, so that drawing the figures never reopens the files. A few
        # thousand samples per exposure; see cache.py.
        for key, block in out['snippets'].items():
            snippets.setdefault(key, {})[meta['filename']] = block

        if np.isfinite(out['ratio']):
            parity_ratio.append(out['ratio'])

        if deferred_hp:
            held.append((label, values, sig, trans if use_recon else None,
                         good, meta, segments))
            continue
        coadd.add(label, values, sig, trans if use_recon else None, good,
                  meta)
        n_used += 1

    if held:
        n_used += _highpass_against_template(coadd, held, grid, config)

    if n_rejected:
        msg = '{} exposures failed the quality cuts: {}'
        margs = [n_rejected, _reasons(reasons)]
        log(msg.format(*margs), 'warn')
    data, sigma, trans, meta_table = coadd.result()
    _require_rows(config, n_used, coadd.n_groups, len(files), reasons,
                  own_fit)
    msg = ('kept {} exposures -> {} groups -> {} cube rows (even + odd'
           ' orders)')
    margs = [n_used, coadd.n_groups, data.shape[0]]
    log(msg.format(*margs), 'value')
    if parity_ratio:
        median_ratio = float(np.median(parity_ratio))
        msg = ('odd vs even disagreement in the order overlaps: {:.2f} x'
               ' the photon noise (median over exposures)')
        margs = [median_ratio]
        log(msg.format(*margs), 'value')
        if median_ratio > 1.3:
            log('  the two parities disagree by more than photon noise.'
                ' That is expected -- the overlaps sit at the order'
                ' edges, where the'
                ' blaze has collapsed and the effective resolution differs'
                ' between the two orders -- but it means the photon model is'
                ' optimistic there.', 'warn')
    return grid, data, sigma, trans, meta_table


def _parity_agreement(
        values: np.ndarray, sigma: np.ndarray, good: np.ndarray,
        segments: Optional[List[Tuple[int, int, int]]] = None,
        highpass: Optional[Dict[str, Any]] = None
) -> float:
    """Observed odd-even scatter over the order overlaps, in units of sigma.

    Free diagnostic: wherever both parities cover a column they measured the
    same photons at two different places on the detector, so their difference
    is an error estimate that owes nothing to any noise model.

    `segments`, (parity, start, stop) of each order, are those of an exposure
    whose high pass is deferred (highpass.against_template): its values are
    then ln f, the level of each order still in them, and the difference of
    two orders would be the step between their continua. Each segment is
    high-passed here first, by `highpass` (window, polyorder), as the classic
    filter would have done.
    """
    both = good[0] & good[1]
    if both.sum() < 100:
        return np.nan
    if segments:
        flat = np.zeros_like(values)
        kept = np.zeros_like(good)
        for parity, start, stop in segments:
            seg = values[parity, start:stop]
            segment_good = good[parity, start:stop]
            if segment_good.sum() < int(highpass['window']):
                continue
            with np.errstate(over='ignore'):
                highpassed, hp_ok = prep.highpass(
                    np.where(segment_good, np.exp(seg), np.nan),
                    highpass['window'],
                    highpass['polyorder'], 'log_sub')
            flat[parity, start:stop] = np.where(
                hp_ok & segment_good, highpassed, 0.0)
            kept[parity, start:stop] = hp_ok & segment_good
        values = flat
        both = kept[0] & kept[1]
        if both.sum() < 100:
            return np.nan
    difference = values[0][both] - values[1][both]
    expected = np.sqrt(sigma[0][both] ** 2 + sigma[1][both] ** 2)
    expected = np.median(expected[np.isfinite(expected)])
    if not np.isfinite(expected) or expected <= 0:
        return np.nan
    return float(np.std(difference) / expected)


# --------------------------------------------------------------------------
# s1d path (rows are exposures, parity is always 0)
# --------------------------------------------------------------------------
def _build_s1d(
        config: Dict[str, Any], files: List[str], grid: np.ndarray,
        own_fit: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Table]:
    dom = config['domain']
    inp = config['input']
    reg = config['registration']
    hip = config['highpass']
    wcf = config['weights']

    spio.check_common_grid(files)
    stack, why = resolve_stacking(config, len(files), grid.size)
    msg = 'nightly stacking: {} ({})'
    margs = ['on' if stack else 'off', why]
    log(msg.format(*margs), 'value')
    files, labels = spnights.group_files(
        files, stack, extension=0,
        bundle=spnights.bundle_settings(config['input']) if stack else None,
        berv_of=lambda path: _readers.file_observer_berv(config, path),
        orbits=config['registration'].get('orbits'),
        velocities=config['registration'].get('velocities'),
        longitude=spnights.config_longitude(config) if stack else None)
    n_groups = len(set(labels))
    n_pixels = grid.size
    _check_memory(config, n_groups, n_pixels)

    use_recon = wcf.get('telluric_mode') == 'recon'
    coadd = _Coadder(n_groups, 1, n_pixels, CUBE_DTYPE, use_recon)

    n_missing_recon = 0
    n_used = 0
    n_rejected = 0
    reasons: Counter = Counter()
    observer_frame = reg['frame'] == 'observer'
    pad = max(40.0, abs(reg['target_berv']) + 40.0)

    paired = _bar(zip(files, labels), total=len(files),
                 desc='reading spectra', unit='file')
    for row_it, (path, label) in enumerate(paired):
        try:
            wave, flux, s1d_w, meta = spio.read_spectrum(
                path, dom['wave_min'], dom['wave_max'], pad_kms=pad,
            )
        except Exception as exc:                        # noqa: BLE001
            msg = 'skipping {} ({})'
            margs = [os.path.basename(path), exc]
            log(msg.format(*margs), 'warn')
            continue

        if inp['object'] is not None and not same_object(
                meta, inp.get('object_header') or inp['object']):
            msg = 'skipping {} (OBJECT={}, DRSOBJN={}, not {})'
            margs = [meta['filename'], meta['object'],
                    meta.get('drsobjn'),
                    inp.get('object_header') or inp['object']]
            log(msg.format(*margs), 'warn')
            continue
        meta = one_object(meta, inp)
        reason = _quality_reason(meta, wave, config['quality'],
                                 _nights_longitude(config))
        if reason is not None:
            log('rejecting {}: {}'.format(meta['filename'], reason), 'warn')
            n_rejected += 1
            reasons[reason] += 1
            continue

        if wcf['mode'] == 'photon':
            sig_obs = prep.photon_sigma(flux, s1d_w, meta['snr_band'],
                                        wcf['snr_pixel_scale'])
        else:
            sig_obs = np.ones_like(flux)

        if hip['method'] == 'none':
            positive = np.isfinite(flux) & (flux > 0)
            log_flux = np.log(np.where(positive, flux, 1.0))
            values = np.where(positive, log_flux, 0.0)
            good = positive
        elif hip['frame'] == 'observer':
            values, good = prep.highpass(flux, hip['window'],
                                         hip['polyorder'], hip['mode'])
        else:
            positive = np.isfinite(flux) & (flux > 0)
            values, good = np.where(positive, flux, np.nan), positive

        good &= np.isfinite(sig_obs)
        berv = 0.0 if observer_frame else float(meta['berv'])
        target = 0.0 if observer_frame else float(reg['target_berv'])

        reg_values, reg_good = prep.register(
            wave, values, good, berv, target, grid,
            spline_order=reg['spline_order'],
            mask_threshold=reg['mask_threshold'],
        )
        sig_filled = np.where(good, sig_obs, np.nanmedian(sig_obs))
        reg_sigma, _ = prep.register(
            wave, sig_filled, good, berv, target,
            grid, spline_order=1, mask_threshold=reg['mask_threshold'],
        )
        if hip['method'] != 'none' and hip['frame'] != 'observer':
            reg_values, hp_good = prep.highpass(
                np.where(reg_good, reg_values, np.nan),
                hip['window'], hip['polyorder'], hip['mode'],
            )
            reg_good &= hp_good

        reg_trans = None
        if use_recon:
            recon = spio.recon_path_for(path)
            trans_obs = None
            if recon is not None:
                try:
                    trans_obs = spio.read_transmission(
                        recon, dom['wave_min'], dom['wave_max'], pad_kms=pad)
                except Exception as exc:                # noqa: BLE001
                    # an unreadable partner must not end a 700-file run. It
                    # happens: on a cloud-synced directory a file can be a
                    # placeholder that materialises as garbage, which astropy
                    # reports as "No SIMPLE card found"
                    msg = ('cannot read {} ({}); telluric weight left'
                           ' at 1')
                    margs = [os.path.basename(recon), exc]
                    log(msg.format(*margs), 'warn')
            if trans_obs is None:
                if recon is None:
                    msg = ('no recon partner for {}; telluric weight'
                           ' left at 1')
                    margs = [meta['filename']]
                    log(msg.format(*margs), 'warn')
                n_missing_recon += 1
                reg_trans = np.ones(n_pixels)
            else:
                finite_trans = np.isfinite(trans_obs)
                reg_trans, trans_good = prep.register(
                    wave, np.where(finite_trans, trans_obs, 1.0),
                    finite_trans, berv, target, grid,
                    spline_order=reg['spline_order'],
                    mask_threshold=reg['mask_threshold'],
                )
                reg_trans = np.where(trans_good, reg_trans, 0.0)

        reg_good &= np.isfinite(reg_sigma) & (reg_sigma > 0)
        coadd.add(label, reg_values[None, :], reg_sigma[None, :],
                  None if reg_trans is None else reg_trans[None, :],
                  reg_good[None, :], meta)
        n_used += 1

    if n_rejected:
        msg = '{} spectra failed the quality cuts: {}'
        margs = [n_rejected, _reasons(reasons)]
        log(msg.format(*margs), 'warn')
    if n_missing_recon:
        msg = '{} spectra had no recon partner'
        margs = [n_missing_recon]
        log(msg.format(*margs), 'warn')
    data, sigma, trans, meta_table = coadd.result()
    _require_rows(config, n_used, coadd.n_groups, len(files), reasons,
                  own_fit)
    msg = 'kept {} / {} spectra -> {} cube rows'
    margs = [n_used, len(files), data.shape[0]]
    log(msg.format(*margs), 'value')
    return grid, data, sigma, trans, meta_table


#: the template's name, next to the cube
TEMPLATE_FILE = 'hp_template.npy'


def template_path(config: Dict[str, Any]) -> Optional[str]:
    """Where the high-pass template is stored, or None if there is none."""
    from .config import cache_key

    if not (config.get('highpass') or {}).get('against_template'):
        return None
    fmt = str(config['input'].get('format', 'tfits'))
    folder = os.path.join(
        config['output'].get('cache_directory', 'cache'),
        'cube_{}_{}'.format(fmt, cache_key(config)))
    return os.path.join(folder, TEMPLATE_FILE)


#: the template the second pass has just built, waiting to be written with
#: the cube. IT CANNOT BE WRITTEN RIGHT AWAY: _save_cache builds the cube in
#: a .partial folder then deletes the final folder before renaming, so a
#: file placed there beforehand would be swept away.
_PENDING_TEMPLATE = None
#: the coadder's members, one tuple of MEMBER_COLUMNS per exposure, saved
#: with the cube
_PENDING_MEMBERS = None
#: where they are saved, in the cube's folder
MEMBERS_FILE = 'members.csv'
#: a member: the exposure, the row it went into, its group (night), its BJD
#: and BERV, its SNR (snr: the median of every order's, as the LBL window
#: shows it; snr_band: over the domain's orders)
MEMBER_COLUMNS = ('filename', 'row', 'group', 'bjd', 'berv', 'snr',
                  'snr_band')


def member_berv(meta: Dict[str, Any]) -> float:
    """The BERV an exposure is drawn at in the bundles figure, the one its
    night was cut by (nights.split_nights): the observer's (berv_obs, from
    LBL's profile), in the star's frame when known orbits set it (composed
    with the star's Keplerian velocity, as frame_bervs does). Not the BERV
    the fit applied, zero for every exposure on a grid already barycentric
    (ESO's S2D); that one only when the reader gave no observer's [km/s]."""
    obs = float(meta.get('berv_obs', np.nan))
    if not np.isfinite(obs):
        return float(meta.get('berv', np.nan))
    vstar = float(meta.get('vstar', 0.0) or 0.0)
    if not vstar:
        return obs
    from .grids import C_KMS
    return (obs - vstar) / (1.0 - obs * vstar / C_KMS ** 2)


def set_pending_members(
        members: Optional[List[Tuple[Any, ...]]]
) -> None:
    global _PENDING_MEMBERS
    _PENDING_MEMBERS = list(members) if members else None


def _stash_template(config: Dict[str, Any], template: np.ndarray) -> None:
    """Set the template aside until the cube is written."""
    global _PENDING_TEMPLATE
    _PENDING_TEMPLATE = np.asarray(template, dtype=np.float32)


def load_template(config: Dict[str, Any],
                  cube: Optional[str] = None) -> Optional[np.ndarray]:
    """The high-pass template, or None: that of the cube folder `cube` when
    it holds one (the cube a stage was handed), else of the cube the
    configuration's key names (a joint cube keeps none: each member's is in
    its own cube, which its own configuration names)."""
    if not (config.get('highpass') or {}).get('against_template'):
        return None
    path = os.path.join(cube, TEMPLATE_FILE) if cube else None
    if path is None or not os.path.exists(path):
        path = template_path(config)
    if path is None or not os.path.exists(path):
        return None
    try:
        return np.load(path)
    except (OSError, ValueError):
        return None


def _highpass_against_template(
        coadd: _Coadder,
        held: List[Tuple[str, np.ndarray, np.ndarray, Optional[np.ndarray],
                         np.ndarray, Dict[str, Any], List[Tuple[int, int,
                                                               int]]]],
        grid: np.ndarray, config: Dict[str, Any]
) -> int:
    """The second pass: the high-pass taken on the residual to a median
    template.

    THE PROBLEM IT SOLVES. A Savitzky-Golay run over a whole spectrum is
    pulled down by every deep line: the smooth is not the continuum, it is
    the continuum minus a fraction of the line. As long as the line is the
    same from one exposure to the next, this bias is constant and the PCA
    does not see it. But a telluric that sweeps across the core of a
    stellar line with the BERV changes this bias FROM ONE EXPOSURE TO THE
    NEXT, and leaves a residual that follows the BERV without being
    stellar.

    As the BERV covers its range over a campaign, a telluric next to a
    stellar line can travel several line widths, and its depth at the line
    core can go from a few per cent to nearly saturated. The effect being
    intermittent, a simple correlation with the BERV does not see it.

    THE TEMPLATE IS BUILT IN THE STAR FRAME, then brought back down into
    each exposure's frame. The cube itself does not change frame: the
    two-frame fit does its own shift of the stellar block and wizard.py
    refuses an already registered cube. Only the template travels.

    THE FILTER STAYS PER ORDER SEGMENT, never across the gap that separates
    two orders of the same parity, exactly like the first pass.
    """
    bervs = np.array([float(exposure_meta['berv'])
                     for _, _, _, _, _, exposure_meta, _ in held])
    workers = int(config['input'].get('workers') or 1)

    # the template: the median of the exposures brought into the star frame,
    # already done by the processes that read them (moved), otherwise here
    rows = []
    for (_, values, _, _, good, meta, _), berv in zip(held, bervs):
        moved = meta.pop('_moved', None)
        if moved is None:
            moved = _star_frame_row(values, good, berv, grid, config)
        rows.append(moved)
    # a sample no exposure covers is NaN in the template, as it should be:
    #   numpy says so with a warning of its own, which errstate does not reach
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        template = np.nanmedian(np.array(rows), axis=0)
    covered = int(np.sum(np.isfinite(template)))
    msg = ("high pass against a median template built in the star's"
           ' frame: {} of {} samples covered')
    margs = [covered, template.size]
    log(msg.format(*margs), 'value')
    # THE TEMPLATE IS WRITTEN NEXT TO THE CUBE, because the `correct` stage
    # must apply EXACTLY the same high-pass: it resamples the same spectra
    # and subtracts the components fitted here, so a different filter on
    # either side compares things that are not on the same scale: without
    # it `correct` would receive raw ln(flux) where the cube carries a
    # high-passed residual, and the corrected spectra would come out far
    # noisier.
    _stash_template(config, template)

    n_used = 0
    items = [(values, sig, good, segments, berv)
             for (_, values, sig, _, good, _, segments), berv in zip(held,
                                                                    bervs)]
    passed = _parallel_map(
        _pool_highpass, items, workers,
        dict(template=template, grid=grid, config=config),
        sequential=lambda item: _highpass_one(*item, template, grid, config))
    for (label, _, sig, trans, _, meta, _), (out, keep) in zip(held, passed):
        coadd.add(label, out, sig, trans, keep, meta)
        n_used += 1
    return n_used


def _star_frame_row(values: np.ndarray, good: np.ndarray, berv: float,
                    grid: np.ndarray,
                    config: Dict[str, Any]) -> np.ndarray:
    """One exposure in the star's frame, each parity less its median: what the
    template of _highpass_against_template is the median of."""
    from . import preprocess as prep
    reg = config['registration']
    row = np.where(good, values, np.nan)
    # each parity normalised by its median, so that a bright exposure
    # does not weigh more than a faint one
    with np.errstate(invalid='ignore'):
        row = row - np.nanmedian(row, axis=1, keepdims=True)
    moved = np.empty_like(row)
    for parity in range(row.shape[0]):
        finite = np.isfinite(row[parity])
        shifted, shifted_good = prep.register(
            grid, np.where(finite, row[parity], 0.0), finite, berv, 0.0,
            grid, spline_order=reg['spline_order'],
            mask_threshold=reg['mask_threshold'])
        moved[parity] = np.where(shifted_good, shifted, np.nan)
    return moved


def _highpass_one(
        values: np.ndarray, sig: np.ndarray, good: np.ndarray,
        segments: List[Tuple[int, int, int]], berv: float,
        template: np.ndarray, grid: np.ndarray, config: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """One exposure high-passed against the template carried into its frame:
    (the values to coadd, zero where not kept; what is kept)."""
    from . import preprocess as prep
    reg = config['registration']
    hip = config['highpass']
    here = np.empty_like(template)
    for parity in range(template.shape[0]):
        finite = np.isfinite(template[parity])
        shifted, shifted_good = prep.register(
            grid, np.where(finite, template[parity], 0.0), finite, 0.0,
            berv, grid, spline_order=reg['spline_order'],
            mask_threshold=reg['mask_threshold'])
        here[parity] = np.where(shifted_good, shifted, np.nan)

    out = np.zeros_like(values)
    keep = np.zeros(good.shape, dtype=bool)
    for parity, start, stop in segments:
        seg, seg_good = prep.highpass_against_template(
            values[parity, start:stop], good[parity, start:stop],
            here[parity, start:stop], hip['window'], hip['polyorder'],
            already_log=True)
        out[parity, start:stop] = seg
        keep[parity, start:stop] = seg_good
    keep &= np.isfinite(sig) & (sig > 0)
    return np.where(keep, out, 0.0), keep


def _nights_longitude(config: Dict[str, Any]) -> Optional[float]:
    """The observatory's longitude when quality.nights picks nights, which
    are cut at local noon there; None otherwise, so that a run that picks
    no night never needs the site."""
    if not config['quality'].get('nights'):
        return None
    return spnights.config_longitude(config)


def _reasons(reasons: Counter, most: int = 3) -> str:
    """The commonest reasons exposures were rejected for, with their
    counts: '56 instrument mode ...; 2 rjd ...'"""
    common = reasons.most_common(most)
    text = '; '.join('{} {}'.format(count, why or '(no reason given)')
                     for why, count in common)
    others = sum(reasons.values()) - sum(count for _, count in common)
    return text + ('; {} for other reasons'.format(others) if others else '')


def _require_rows(config: Dict[str, Any], n_used: int, n_rows: int,
                  n_files: int, reasons: Counter,
                  own_fit: bool = True) -> None:
    """Stop before the fit when it would have no more rows (exposures, or
    nights when they are stacked) than components: each row then gets a
    perfect fit, R2 = 1, nothing is learned, and the corrected spectra are
    no better than the delivered ones (an LBL template made of a few of
    them breaks further on). Says what rejected the others. One object of a
    joint fit (own_fit False) needs one row: the others' rows join it."""
    twoframe = config.get('twoframe') or {}
    n_components = (int(twoframe.get('n_earth') or 0)
                    + int(twoframe.get('n_star') or 0))
    if n_rows > (n_components if own_fit else 0):
        return
    why = (': {}'.format(_reasons(reasons))) if reasons else ''
    if not own_fit:
        emsg = 'none of the {} exposures passed the quality cuts{}'
        eargs = [n_files, why]
        raise LblPCA2DInsufficientRows(emsg.format(*eargs))
    emsg = ('{} of the {} exposures passed the quality cuts{}. They make {}'
           ' row(s) for a fit of {} components, which needs at least {}:'
           ' nothing is fitted or corrected')
    eargs = [n_used, n_files, why, n_rows, n_components, n_components + 1]
    raise LblPCA2DInsufficientRows(emsg.format(*eargs))


def _quality_reason(meta: Dict[str, Any], wave: np.ndarray,
                    quality: Dict[str, Any],
                    longitude: Optional[float] = None) -> Optional[str]:
    """Return why this exposure should be rejected, or None to keep it.

    `longitude` is the observatory's east longitude [deg], which
    quality.nights needs (_nights_longitude).

    The checks are explicit because a frame whose extraction failed can
    carry a *negative* median flux and negative or 'NaN' per-order SNR
    across the whole band. Without these cuts such a frame would be dropped
    only by accident, if a string 'NaN' in its header SNR crashed a numpy
    call, or not at all.
    """
    if np.size(wave) < 10:
        return 'no coverage in the requested band'
    # A WAVELENGTH SOLUTION THAT GOES BACKWARD MAKES THE EXPOSURE UNUSABLE,
    # and not only for pca2d. Some exposures have, at the edge of an order,
    # pixels whose wavelength decreases before moving forward again. pca2d
    # can drop them from the mask and sort its abscissae, but LBL reads the
    # SAME files and stops on them in lbl_template, so an exposure corrected
    # by pca2d and refused by LBL gets nowhere. The exposure is rejected
    # here, once, and both sides see it go for the same reason.
    if np.ndim(wave) == 2 and wave.shape[1] > 1:
        steps = np.diff(wave, axis=1)
        backward = np.isfinite(steps) & (steps <= 0)
        if backward.any():
            orders = int(backward.any(axis=1).sum())
            return ('the wavelength solution runs backwards at {} samples'
                    ' in {} order(s), which no spline can resample'
                    .format(int(backward.sum()), orders))
    if not np.isfinite(meta['berv']):
        return 'no valid BERV'
    if not np.isfinite(meta['bjd']):
        return 'no valid BJD'
    snr = meta['snr_band']
    if quality['min_snr'] is not None:
        if not np.isfinite(snr):
            return 'no valid per-order SNR in the band'
        if snr < float(quality['min_snr']):
            return ('band SNR {:.2f} below the {:.1f} threshold'
                    .format(snr, quality['min_snr']))
    if quality['require_positive_flux'] and not (meta['median_flux'] > 0):
        return ('median band flux {:.4g} is not positive'
                .format(meta['median_flux']))
    if quality['max_nan_fraction'] is not None:
        if meta['nan_fraction'] > float(quality['max_nan_fraction']):
            return '{:.1f}% of the band is NaN'.format(
                100 * meta['nan_fraction'])
    # the epoch window, in rjd. meta["bjd"] is a full Julian date, so the
    # conversion happens here once rather than in every config
    rjd = float(meta['bjd']) - 2400000.0
    if (quality.get('min_rjd') is not None
            and rjd < float(quality['min_rjd'])):
        return ('rjd {:.2f} is before the {:.0f} window start'
                .format(rjd, quality['min_rjd']))
    if (quality.get('max_rjd') is not None
            and rjd > float(quality['max_rjd'])):
        return ('rjd {:.2f} is after the {:.0f} window end'
                .format(rjd, quality['max_rjd']))
    # A LIST of nights, where the window above is a range. What it is for:
    # a joint fit assumes the atmosphere belongs to the night, which only
    # holds for stars observed on the SAME nights, and the nights two
    # campaigns share are not a contiguous range (a few dozen shared
    # nights can be scattered through
    # seasons of a hundred or more). Nights are given as integer rjd: the rjd
    # at noon UT of the local date the night began on (nights.night_number,
    # cut at local noon at the observatory).
    nights = quality.get('nights')
    if nights:
        if longitude is None:
            raise LblPCA2DException(
                'quality.nights picks nights, cut at local noon at the'
                ' observatory, and nothing names it: lbl.instrument in the'
                ' configuration names the instrument')
        night = int(spnights.night_number(rjd, longitude))
        if night not in {int(listed_night) for listed_night in nights}:
            return ('rjd {:.2f} is not one of the {} nights asked for'
                    .format(rjd, len(nights)))
    # THE SPECTROGRAPH MODE, when a campaign mixes two. An instrument with a
    # second observing mode (a high-efficiency fibre, a lower resolution) can
    # deliver exposures whose telluric fit fails although the tellurics are
    # present, as deep as in the other mode, and the transmission model falls
    # in its place: neither a velocity shift nor the change of resolution
    # explains it. quality.drs_modes keeps only the modes listed, so that such
    # exposures can be set aside because their correction is plainly wrong,
    # without waiting for the cause to be understood.
    modes = quality.get('drs_modes')
    if modes:
        mode = str(meta.get('drs_mode', '') or '').strip()
        if mode not in {str(listed_mode).strip() for listed_mode in modes}:
            return ('instrument mode {!r} is not one of the {} asked for'
                    ' ({})'.format(
                        mode or '(unset)', len(modes),
                        ', '.join(str(listed_mode)
                                 for listed_mode in modes)))
    return None


# --------------------------------------------------------------------------
# weights
# --------------------------------------------------------------------------
def build_weights(config: Dict[str, Any], grid: np.ndarray,
                  data: np.ndarray, sigma: np.ndarray, meta: Table,
                  trans: Optional[np.ndarray] = None,
                  chunk: int = 64) -> np.ndarray:
    """Turn per-pixel sigmas into PCA weights, applying every rejection rule.

    Done in row blocks. On a wide domain and a few hundred exposures a single
    float64 temporary the size of the cube is several GB, so
    `variance = sigma.astype(float) ** 2` written the obvious way is the
    difference between a run that works and one that swaps.
    """
    wcf = config['weights']
    weights = np.zeros(data.shape, dtype=np.float32)
    n_total = weights.size
    counters = dict(dead=0, low=0, high=0, telluric_killed=0,
                    telluric_sum=0.0)

    mode = wcf.get('telluric_mode', 'recon')
    use_ramp = mode == 'recon' and trans is not None
    if mode == 'recon' and trans is None:
        log("telluric_mode is 'recon' but no transmission cube was built;"
            ' no telluric weighting applied', 'warn')

    for start in range(0, data.shape[0], chunk):
        stop = min(start + chunk, data.shape[0])
        with np.errstate(invalid='ignore', divide='ignore'):
            variance = np.asarray(sigma[start:stop], dtype=np.float64) ** 2
            if wcf['sigma_floor_frac']:
                variance = variance + float(wcf['sigma_floor_frac']) ** 2
            block = np.where(np.isfinite(variance) & (variance > 0),
                             1.0 / variance, 0.0)
        values = data[start:stop]
        bad = ~np.isfinite(values)
        block[bad] = 0.0
        counters['dead'] += int(np.sum(block == 0))
        # THE THRESHOLD APPLIES TO THE PIXEL'S SNR, NOT TO ITS DEPTH. The
        # bottom of a deep line carries fewer photons, hence a larger
        # fractional RMS, but that is no reason to throw it away: on the
        # contrary, it is where the velocity content is densest. What must
        # be set aside is the pixel whose noise exceeds what the photons
        # explain, not the one that is simply dark.
        #
        # sigma is the photon sigma of the log-flux (preprocess.photon_sigma),
        # so 1/sigma IS the local SNR, and the threshold reads as an SNR.
        #
        # WHAT A CLIP ON DEPTH COSTS (weights.ln_clip_low, the alternative
        # below): ln_clip_low = -0.5 kills every pixel below exp(-0.5) =
        # 0.607 of the continuum, that is the bottom of EVERY line deeper
        # than 39%. The corrected spectra then carry NaN at the core of every
        # deep line, where the delivered ones had none, and LBL loses a large
        # share of its lines, with a larger per-line error on those that
        # remain.
        if wcf.get('min_pixel_snr') is not None:
            with np.errstate(invalid='ignore', divide='ignore'):
                snr = 1.0 / np.sqrt(variance)
            cut = ~(snr >= float(wcf['min_pixel_snr']))
            block[cut] = 0.0
            counters['low'] += int(cut.sum())
        elif wcf.get('ln_clip_low') is not None:
            cut = values < float(wcf['ln_clip_low'])
            block[cut] = 0.0
            counters['low'] += int(cut.sum())
        if wcf['ln_clip_high'] is not None:
            cut = values > float(wcf['ln_clip_high'])
            block[cut] = 0.0
            counters['high'] += int(cut.sum())
        if use_ramp:
            ramp = prep.telluric_ramp(trans[start:stop],
                                      wcf['telluric_ramp_zero'],
                                      wcf['telluric_ramp_one'])
            block *= ramp
            counters['telluric_killed'] += int(np.sum(ramp <= 0))
            counters['telluric_sum'] += float(ramp.sum())
        weights[start:stop] = block

    msg = 'zero-weight from non-finite / failed registration: {:.3f}%'
    margs = [100.0 * counters['dead'] / n_total]
    log(msg.format(*margs), 'value')
    if wcf.get('min_pixel_snr') is not None:
        msg = 'zero-weight from pixel SNR < {:.1f}: {:.3f}%'
        margs = [wcf['min_pixel_snr'], 100.0 * counters['low'] / n_total]
        log(msg.format(*margs), 'value')
    elif wcf.get('ln_clip_low') is not None:
        msg = 'zero-weight from y < {:.2f} (deep lines): {:.3f}%'
        margs = [wcf['ln_clip_low'], 100.0 * counters['low'] / n_total]
        log(msg.format(*margs), 'value')
    if wcf['ln_clip_high'] is not None:
        msg = 'zero-weight from y > {:.2f}: {:.3f}%'
        margs = [wcf['ln_clip_high'], 100.0 * counters['high'] / n_total]
        log(msg.format(*margs), 'value')
    if use_ramp:
        msg = ('telluric weight from the recon extension: ramp 0 at T ='
               ' {:.2f}, 1 at T = {:.2f}')
        margs = [wcf['telluric_ramp_zero'], wcf['telluric_ramp_one']]
        log(msg.format(*margs))
        msg = ('  mean telluric weight {:.4f}, {:.3f}% of samples fully'
               ' rejected')
        margs = [counters['telluric_sum'] / n_total,
                100.0 * counters['telluric_killed'] / n_total]
        log(msg.format(*margs), 'value')
    elif mode == 'from_data':
        from . import telluric as _telluric
        weights = _telluric.apply_from_data(weights, grid, meta, config)
    elif mode == 'file' and wcf['telluric_file']:
        weights = apply_telluric(weights, grid, meta, config)

    _mask_thin_columns(weights, meta, float(wcf['min_good_fraction']))
    msg = 'total zero-weight fraction: {:.3f}%'
    margs = [100.0 * np.mean(weights == 0)]
    log(msg.format(*margs), 'value')
    return weights


def _mask_thin_columns(weights: np.ndarray, meta: Table,
                       min_good_fraction: float) -> None:
    """Kill grid columns that too few spectra constrain.

    Counted within each parity rather than over all rows. Half the domain is
    covered by the even orders only and half by the odd ones, so a global count
    would condemn every single-parity column no matter how well measured it is.
    """
    if 'parity' in meta.colnames:
        parity = np.asarray(meta['parity'])
    else:
        parity = np.zeros(weights.shape[0], dtype=int)
    best = np.zeros(weights.shape[1])
    for value in np.unique(parity):
        rows = parity == value
        best = np.maximum(best, np.mean(weights[rows] > 0, axis=0))
    dead = best < min_good_fraction
    if np.any(dead):
        weights[:, dead] = 0.0
        where = ' in either parity' if np.unique(parity).size > 1 else ''
        msg = 'masked {} / {} grid columns below {:.0f}% good spectra{}'
        margs = [dead.sum(), dead.size, 100 * min_good_fraction, where]
        log(msg.format(*margs), 'warn')


def apply_telluric(weights: np.ndarray, grid: np.ndarray, meta: Table,
                   config: Dict[str, Any]) -> np.ndarray:
    """Down-weight pixels sitting under telluric absorption, from a text model.

    Expects a two-column text file (wavelength in nm, transmission in 0-1)
    sampled in the OBSERVER frame. That frame matters: tellurics are fixed in
    the Earth frame while the cube is registered to the stellar frame, so the
    model has to be shifted per spectrum by that spectrum's BERV before being
    applied. The weight is multiplied by transmission ** telluric_power, which
    for power = 2 is what a pure photon-noise argument gives.
    """
    path = config['weights']['telluric_file']
    power = float(config['weights']['telluric_power'])
    if not os.path.exists(path):
        msg = 'telluric file {} not found; skipping telluric weighting'
        margs = [path]
        log(msg.format(*margs), 'warn')
        return weights

    table = np.loadtxt(path)
    wave_model, trans_model = table[:, 0], np.clip(table[:, 1], 0.0, 1.0)
    observer_frame = config['registration']['frame'] == 'observer'
    target = (0.0 if observer_frame
             else float(config['registration']['target_berv']))

    for row in range(weights.shape[0]):
        berv = 0.0 if observer_frame else float(meta['berv'][row])
        wave_obs = grid * grids.doppler(target) / grids.doppler(berv)
        trans = np.interp(wave_obs, wave_model, trans_model, left=1.0,
                          right=1.0)
        weights[row] *= np.clip(trans, 0.0, 1.0) ** power
    msg = 'applied telluric weighting from {} (power {:.1f})'
    margs = [path, power]
    log(msg.format(*margs))
    return weights
