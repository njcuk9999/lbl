"""Grouping exposures into observing nights, and coadding them.

Averaging the exposures of a night before the PCA is the cheapest speed-up
available: an instrument that takes several exposures per visit makes the
cube that many times smaller, and the decomposition -- whose cost is linear
in the number of rows -- shrinks with it.

It is only legitimate because the coadd happens *after* registration. Every
exposure is splined onto the destination grid using its own BERV, which moves
by up to 0.5 km/s (one destination pixel) within a single night as the Earth
turns. Coadding first and registering afterwards would smear the stellar lines
by that much; registering first and coadding afterwards does not.

The night an exposure belongs to is taken from its timestamp, read out of the
filename when it is there. Opening hundreds of headers costs minutes of pure
I/O, as much as reading the pixels; the filename carries the same
information for free. The rule is the one of all of LBL
(lbl.core.astro.night_number): a night runs from local mean noon to the next
local mean noon at the observatory, whose longitude is the site of the
instrument's EARTH_LOCATION (config_longitude). A cube records the longitude
its nights were cut at (LONGITUDE_KEY in its meta.fits), and its cache key
holds it, so that a cube grouped otherwise is never taken for this one.
"""

from __future__ import annotations

import datetime as _dt
import os
import re
from typing import (Any, Callable, Dict, List, Optional, Sequence, Tuple,
                    Union)

import numpy as np
from astropy.io import fits

from lbl.core.astro import night_number, wrap_longitude  # noqa: F401
from lbl.core.base_classes import LblPCA2DException

from .logger import log

#: the keyword of a cube's meta.fits that records the east longitude [deg]
#:    of the observatory its nights were cut at (local mean noon there)
LONGITUDE_KEY = 'NIGHTLON'

# <INSTRUMENT>.2023-01-20T08:42:08.941t.fits or
# <INSTRUMENT>_2023-01-20T08_42_08_941_pp_...; never the date of an ESO
# archive product (ADP.2025-04-11T12:47:13.918, the archive search's
# r.NIRPS.ADP.2025-04-11T12-47-13.918_S2D_BLAZE_TCORR_A.fits), which is the
# day the archive processed it: every exposure would be one night
_STAMP = re.compile(
    r'(?<!ADP\.)(\d{4})-(\d{2})-(\d{2})T(\d{2})[:_](\d{2})[:_](\d{2})')


def timestamp_from_name(path: str) -> Optional[_dt.datetime]:
    """UT timestamp parsed out of a filename, or None if it is not there."""
    match = _STAMP.search(os.path.basename(path))
    if match is None:
        return None
    year, month, day, hour, minute, second = (
        int(component) for component in match.groups())
    try:
        return _dt.datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None


#: 2000-01-01 12:00 UT, JD 2451545.0: a UT timestamp's Julian date is counted
#:    from there, and the night_number of a date is its Julian day number
_J2000 = _dt.datetime(2000, 1, 1, 12, 0, 0)
_J2000_JD = 2451545


def julian_date(stamp: _dt.datetime) -> float:
    """The Julian date of a UT timestamp (naive, in UT)."""
    return _J2000_JD + (stamp - _J2000).total_seconds() / 86400.0


def night_label(stamp: _dt.datetime, longitude) -> str:
    """The night a UT timestamp belongs to, as YYYY-MM-DD, the LOCAL date it
    started on at the observatory at east longitude `longitude` [deg].

    It is night_number on the stamp's Julian date, so the boundary is the
    same to the second: anything before local mean noon is credited to the
    night that started the local day before.
    """
    night = int(night_number(julian_date(stamp), longitude))
    return (_J2000.date() + _dt.timedelta(days=night - _J2000_JD)).isoformat()


def config_longitude(config: Optional[Dict[str, Any]]) -> Optional[float]:
    """The east longitude [deg] of the observatory of a PCA2D configuration's
    instrument (lbl.instrument and lbl.data_source, else input.instrument),
    the site of its EARTH_LOCATION (lbl.core.astro.observatory_longitude);
    None when the configuration names no instrument. A plain dict read from
    a resolved_config.yaml is enough."""
    if not config:
        return None
    block = config.get('lbl') or {}
    name = block.get('instrument') or (config.get('input') or {}).get(
        'instrument')
    if name in (None, '', 'None'):
        return None
    from lbl.core.astro import observatory_longitude
    source = block.get('data_source')
    source = None if source in (None, '', 'None') else str(source)
    return observatory_longitude(str(name), source)


def cube_longitude(cube: Union[str, Any]) -> Optional[float]:
    """The east longitude [deg] a cube's nights were cut at, as its meta.fits
    records it (LONGITUDE_KEY), or None for a cube that records none (built
    before nights were cut at local noon, or by hand). `cube` is the cube's
    folder or its meta table."""
    meta = cube
    if isinstance(cube, str):
        path = os.path.join(cube, 'meta.fits')
        if not os.path.exists(path):
            return None
        value = fits.getheader(path, 1).get(LONGITUDE_KEY)
    else:
        value = (getattr(meta, 'meta', None) or {}).get(LONGITUDE_KEY)
    return None if value is None else float(value)


def record_longitude(meta: Any, config: Optional[Dict[str, Any]]) -> Any:
    """Write the configuration's longitude into a cube's meta table
    (LONGITUDE_KEY), which _save_cache writes with it: what every later
    stage reads the cube's nights by when no configuration is given. Nothing
    when the configuration names no instrument."""
    longitude = config_longitude(config)
    if longitude is not None:
        meta.meta[LONGITUDE_KEY] = float(longitude)
    return meta


def run_longitude(config: Optional[Dict[str, Any]] = None,
                  cube: Optional[Union[str, Any]] = None,
                  need: Optional[str] = None) -> Optional[float]:
    """The longitude a stage after the cube groups exposures into nights by:
    the configuration's instrument's (config_longitude), else what the cube
    records (cube_longitude). Stops when the two disagree, since the cube's
    nights would then not be the ones regrouped here.

    None when neither says, unless `need` says what needs it: then it stops,
    and says so. Never noon UT by default.
    """
    longitude = config_longitude(config)
    recorded = cube_longitude(cube) if cube is not None else None
    if longitude is not None and recorded is not None and abs(
            wrap_longitude(longitude - recorded)) > 1e-6:
        emsg = ('the cube {0} was cut into nights at local noon at east'
                ' longitude {1:.4f}, and the'
                " configuration's instrument is at"
                ' {2:.4f}: they are not the same observatory')
        eargs = [cube, recorded, longitude]
        raise SystemExit(emsg.format(*eargs))
    if (longitude is not None and recorded is None
            and isinstance(cube, str) and _stacked(cube)):
        log(f'the cube {cube} records no night longitude: it was coadded'
            ' into nights before LBL cut them at local noon, and its'
            ' nights may not be the ones regrouped here; rebuild it',
            'warn')
    if longitude is None:
        longitude = recorded
    if longitude is None and need:
        emsg = ('{0} groups the exposures into nights, cut at local noon'
                ' at the observatory, and nothing names it: give the'
                ' configuration (--config) whose lbl.instrument names'
                ' the instrument, or a cube that records its longitude'
                ' ({1} in its meta.fits)')
        eargs = [need, LONGITUDE_KEY]
        raise SystemExit(emsg.format(*eargs))
    return longitude


def _stacked(cube: str) -> bool:
    """Whether a cube's rows coadd several exposures (n_exposures)."""
    path = os.path.join(cube, 'meta.fits')
    if not os.path.exists(path):
        return False
    from astropy.table import Table
    meta = Table.read(path)
    return ('n_exposures' in meta.colnames and len(meta)
            and int(max(meta['n_exposures'])) > 1)


def _stamp_from_header(path: str, extension: int,
                       inst: Any = None) -> Optional[_dt.datetime]:
    """The UT start of an exposure from its headers, through the
    instrument's own class when one is given (load_header_keys,
    KW_MJDATE - the same mapping readers.read uses, a BJD brought back to
    an MJD above 2.4e6 days): DATE-OBS (or DATE_OBS) of the extension
    given, else of the primary header (APERO writes it in every extension
    of a t.fits, ESO in the primary header of an S2D alone), else their
    MJD-OBS, only when `inst` is not given or does not have it.
    None when nothing says it."""
    if inst is not None:
        try:
            key = inst.params.get('KW_MJDATE')
            mjd = (float(inst.load_header_keys(path, [key]).get(key))
                  if key else np.nan)
            if np.isfinite(mjd):
                if mjd > 2.4e6:
                    mjd -= 2400000.5
                return _dt.datetime(1858, 11, 17) + _dt.timedelta(days=mjd)
        except Exception:                                  # noqa: BLE001
            pass
    headers = []
    for ext in dict.fromkeys((extension, 0)):
        try:
            headers.append(fits.getheader(path, ext))
        except Exception:                               # noqa: BLE001
            continue
    for header in headers:
        value = header.get('DATE-OBS') or header.get('DATE_OBS')
        if value is None:
            continue
        try:
            return _dt.datetime.fromisoformat(str(value).strip()[:19])
        except ValueError:
            continue
    for header in headers:
        try:
            mjd = float(header.get('MJD-OBS'))
        except (TypeError, ValueError):
            continue
        if np.isfinite(mjd):
            return _dt.datetime(1858, 11, 17) + _dt.timedelta(days=mjd)
    return None


def header_bjd(path: str, inst: Any = None) -> Optional[float]:
    """The exposure's BJD, from its headers, through the instrument's own
    class when one is given (load_header_keys, KW_BJD), else by the
    generic scan below. None when neither finds it."""
    if inst is not None:
        try:
            key = inst.params.get('KW_BJD')
            value = (float(inst.load_header_keys(path, [key]).get(key))
                     if key else None)
            if value is not None and np.isfinite(value):
                return value
        except Exception:                                  # noqa: BLE001
            pass
    try:
        with fits.open(path) as hdulist:
            for hdu in hdulist[:2]:
                value = hdu.header.get('BJD')
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(value):
                    return value
    except Exception:                                   # noqa: BLE001
        return None
    return None


def frame_bervs(
        files: List[str], bervs: Sequence[Optional[float]], orbits: Any,
        velocities: Optional[Dict[str, float]] = None,
        inst: Any = None
) -> Sequence[Optional[float]]:
    """The BERVs as the star's frame sees them: composed with the star's
    velocity, a free fit's (registration.velocities, by file name) or that
    of its companions (registration.orbits), as readers.star_frame does for
    the cube. A bundle is a span of the star's frame, so with a planet it is
    cut by that and not by the BERV alone."""
    velocities = velocities or {}
    if not orbits and not velocities:
        return bervs
    from lbl.science import planets
    from .grids import C_KMS
    out: List[Optional[float]] = []
    for path, berv in zip(files, bervs):
        name = os.path.basename(str(path))
        if berv is None:
            out.append(berv)
            continue
        if name in velocities:
            vstar = float(velocities[name])
        else:
            bjd = header_bjd(path, inst) if orbits else None
            if bjd is None:
                out.append(berv)
                continue
            vstar = float(planets.star_velocity([bjd], orbits)[0]) / 1000.0
        out.append((berv - vstar) / (1.0 - berv * vstar / C_KMS ** 2))
    return out


def bundle_settings(
        inp: Optional[Dict[str, Any]]
) -> Optional[Dict[str, float]]:
    """input.bundle_minutes, bundle_berv and bundle_max, or None when none is
    set: the limits a night is cut by, within a night, into bundles."""
    out: Dict[str, float] = {}
    for key, name in (('bundle_minutes', 'minutes'), ('bundle_berv', 'berv'),
                      ('bundle_max', 'max')):
        value = (inp or {}).get(key)
        if value in (None, '', False):
            continue
        value = float(value)
        if value <= 0:
            raise LblPCA2DException(
                f'input.{key} must be positive, not {value!r}')
        out[name] = value
    return out or None


def split_nights(
        stamps: Sequence[_dt.datetime], labels: List[str],
        bundle: Optional[Dict[str, float]],
        bervs: Optional[Sequence[Optional[float]]] = None
) -> List[str]:
    """Cut each night into bundles, in time order. Returns the new labels.

    A bundle opens at an exposure and takes the next ones of the same night
    while none of the limits is passed: the time from its first exposure's
    start (bundle_minutes), the range of its BERVs (bundle_berv, km/s), its
    number of exposures (bundle_max). A night that fits in one bundle keeps
    its plain label; one that does not gets <night>#00, <night>#01...

    WHY. Coadding a night is what lets the few exposures of a visit be
    fitted as one row. A transit sequence is dozens of them over hours, and
    its night's mean is not any one sky: the airmass, so the water column,
    and the airglow change within it. Bundles keep what changes and still
    coadd what does not.
    """
    if not bundle:
        return list(labels)
    minutes = bundle.get('minutes')
    berv_span = bundle.get('berv')
    most = bundle.get('max')
    out: List[Tuple[str, int]] = []
    index: Dict[str, int] = {}
    # (night, start stamp, bervs, count)
    open_: Optional[Tuple[str, _dt.datetime, List[Optional[float]],
                          int]] = None
    for exposure_it, (stamp, night) in enumerate(zip(stamps, labels)):
        berv = bervs[exposure_it] if bervs is not None else None
        fits_in = open_ is not None and open_[0] == night
        if fits_in and minutes is not None:
            fits_in = (stamp - open_[1]).total_seconds() <= 60.0 * minutes
        if fits_in and berv_span is not None:
            values = open_[2] + [berv]
            fits_in = max(values) - min(values) <= berv_span
        if fits_in and most is not None:
            fits_in = open_[3] + 1 <= most
        if fits_in:
            open_ = (night, open_[1], open_[2] + [berv], open_[3] + 1)
        else:
            index[night] = index.get(night, -1) + 1
            open_ = (night, stamp, [berv], 1)
        out.append((night, index[night]))
    split = {night for night, dim_bundle in out if dim_bundle > 0}
    return [(f'{night}#{dim_bundle:02d}') if night in split else night
            for night, dim_bundle in out]


def row_unit(source: Any) -> str:
    """What a coadded row of a cube is, in words: "bundles" when its nights
    were cut (their labels carry a #), "nights" otherwise. `source` is the
    cube's meta table, or its folder."""
    meta = source
    if isinstance(source, str):
        path = os.path.join(source, 'meta.fits')
        if not os.path.exists(path):
            return 'nights'
        from astropy.table import Table
        meta = Table.read(path)
    names = getattr(meta, 'colnames', None) or []
    if meta is None or 'night' not in names:
        return 'nights'
    return ('bundles' if any('#' in str(var_label) for var_label
                              in meta['night']) else 'nights')


def group_files(
        files: List[str], stack: bool, extension: int = 0,
        bundle: Optional[Dict[str, float]] = None, orbits: Any = None,
        velocities: Optional[Dict[str, float]] = None,
        berv_of: Optional[Callable[[str], float]] = None,
        longitude: Optional[float] = None, inst: Any = None
) -> Tuple[List[str], List[str]]:
    """Sort files chronologically and label each with its output group.

    Returns (files, labels). With stack = False every file is its own group, so
    the rest of the pipeline needs no special case. With stack = True the
    group is the night (night_label), cut at local noon at east longitude
    `longitude` [deg] (config_longitude), which stacking then requires. With
    `bundle` (bundle_settings), each night is cut into bundles
    (split_nights), by the star's frame when the star has `orbits`
    (frame_bervs). The BERV of a file is `berv_of(path)`, in km/s: the
    observer's, from LBL's instrument profile (readers.file_observer_berv),
    never read here from the headers. `inst` is only used by the fallback
    that reads a header when a filename carries no timestamp
    (_stamp_from_header, header_bjd via frame_bervs): the instrument's own
    KW_MJDATE/KW_BJD, read through its class, rather than a generic
    DATE-OBS/MJD-OBS/BJD scan.
    """
    if stack and longitude is None:
        raise LblPCA2DException(
            'nightly stacking cuts the nights at local noon at the'
            ' observatory, and nothing names it: lbl.instrument in the'
            ' configuration names the instrument, whose EARTH_LOCATION gives'
            ' the site')
    stamps = [timestamp_from_name(path) for path in files]
    missing = [index_it for index_it, stamp_it in enumerate(stamps)
               if stamp_it is None]
    if missing:
        log(f'{len(missing)} filenames carry no timestamp; reading their'
            ' headers instead', 'warn')
        for index_it in missing:
            stamps[index_it] = _stamp_from_header(
                files[index_it], extension, inst)

    known = [index_it for index_it, stamp_it in enumerate(stamps)
             if stamp_it is not None]
    if len(known) == len(files):
        order = np.argsort([stamp_it.isoformat() for stamp_it in stamps])
        files = [files[index_it] for index_it in order]
        stamps = [stamps[index_it] for index_it in order]
    elif stack:
        raise LblPCA2DException(
            f'cannot group {len(files) - len(known)} file(s) into nights:'
            ' no timestamp in the filename and no DATE-OBS or MJD-OBS in'
            ' the headers, first '
            + str(files[next(index_it for index_it, stamp_it
                              in enumerate(stamps) if stamp_it is None)])
        )

    if not stack:
        return files, [f'{index_it:06d}' for index_it in range(len(files))]

    labels = [night_label(stamp_it, longitude) for stamp_it in stamps]
    n_nights = len(set(labels))
    log(f'nightly stacking: {len(files)} exposures over {n_nights} nights'
        f' ({len(files) / max(n_nights, 1):.1f} per night), cut at local'
        f' noon at east longitude {wrap_longitude(longitude):.2f}', 'value')
    if bundle:
        bervs: Optional[Sequence[Optional[float]]] = None
        if bundle.get('berv') is not None:
            if berv_of is None:
                raise LblPCA2DException(
                    'input.bundle_berv: no way to have the BERV of the '
                    "files (LBL's instrument profile)")
            bervs = [berv_of(path) for path in files]
            bad = [var_berv is None or not np.isfinite(var_berv)
                   for var_berv in bervs]
            if any(bad):
                raise LblPCA2DException(
                    "input.bundle_berv: LBL's instrument profile gives "
                    f'no BERV for {sum(bad)} file(s), first '
                    f'{files[bad.index(True)]}')
            bervs = frame_bervs(files, bervs, orbits, velocities, inst)
        labels = split_nights(stamps, labels, bundle, bervs)
        n_groups = len(set(labels))
        joined = ', '.join(f'{setting_name} {setting_value:g}'
                            for setting_name, setting_value
                            in sorted(bundle.items()))
        log(f'bundles within the nights ({joined}): {len(files)} exposures'
            f' in {n_groups} bundles over {n_nights} nights'
            f' ({len(files) / max(n_groups, 1):.1f} exposures per bundle)',
            'value')
    return files, labels
