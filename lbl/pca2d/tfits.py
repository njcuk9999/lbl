"""Reading APERO `t.fits` spectra: one row per diffraction order.

Layout of a t.fits (the file LBL is fed), with the extension names of the
instrument's LBL class (PCA2D_TFITS_EXTENSIONS):

    PRIMARY       telescope + APERO header, no data
    flux          (orders, pixels)  telluric-CORRECTED extracted flux, blaze
                                    still in
    wave          (orders, pixels)  wavelength solution, nm, OBSERVER frame
    blaze         (orders, pixels)  blaze
    recon         (orders, pixels)  the telluric transmission divided out
    sky           (orders, pixels)  the sky emission that was subtracted

Three things about this format drive everything below.

1. There is no single wavelength grid. Each order carries its own solution, and
   consecutive orders overlap by a few nm, so part of the spectrum is measured
   twice at two different samplings. Orders n and n+2, on the other hand, never
   overlap. So the whole echellogram collapses onto exactly two non-redundant
   spectra on a common grid -- the even orders and the odd orders -- and that
   is what we build. Two rows per exposure instead of one per order, with
   nothing thrown away.

2. The sampling is not uniform in velocity: within an order the step
   drifts, and between orders it jumps. Anything with a fixed pixel
   width -- the high-pass,
   above all -- has to be applied *after* resampling onto the log-uniform
   destination grid, never on the native pixels.

3. BERV, BJD and the per-order extraction SNR live in the header of the flux
   extension, not in PRIMARY. The observing conditions (airmass, humidity)
   live in PRIMARY. Both have to be consulted.
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from astropy import constants
from astropy.io import fits

from lbl.core.base_classes import LblPCA2DException

from . import preprocess as prep
from .grids import doppler
from .io import header_float, robust_open
from .logger import log

C_KMS = constants.c.to('km/s').value

# ---------------------------------------------------------------------------
# Which extensions to read
# ---------------------------------------------------------------------------
# Getting an extension name wrong is the failure mode with no symptom: a file
# can carry each fibre separately as well as the combined science flux, and
# reading another fibre raises no error at all. It returns a real array of
# part of the light, with a different blaze and a different SNR, and every
# number downstream looks plausible and is wrong. So the names are never
# guessed from the file: they are the instrument's, set in its LBL class
# (PCA2D_TFITS_EXTENSIONS) and handed over by the configuration
# (input.extensions), here or through use_extensions.
#
# `sky` is the pipeline's model of the atmospheric emission that was
# subtracted. It is not used to model anything, only to find samples where
# that emission was so much brighter than the star that whatever fraction of
# it the subtraction got wrong swamps the spectrum.

#: the extensions of the instrument being read, as a resolved configuration
#: sets them (config.load_config): flux, wave, blaze, recon, sky
EXTENSIONS = {}


def use_extensions(extensions: Optional[Dict]) -> None:
    """The extensions every reader of this process uses from now on."""
    EXTENSIONS.clear()
    EXTENSIONS.update(dict(extensions or {}))


def _extensions(extensions: Optional[Dict] = None) -> Dict:
    """The extensions asked for, else those in use, else a clear error."""
    ext = dict(extensions or EXTENSIONS)
    missing = [key for key in ('flux', 'wave', 'blaze', 'recon')
               if not ext.get(key)]
    if missing:
        emsg = ("no t.fits extension name for {}: they are the"
                " instrument's, set by PCA2D_TFITS_EXTENSIONS in its LBL"
                ' class, and an instrument without them is read through'
                ' that class instead')
        eargs = [', '.join(missing)]
        raise LblPCA2DException(emsg.format(*eargs))
    return ext


def extensions_for(hdulist: fits.HDUList,
                   extensions: Optional[Dict] = None
                   ) -> Tuple[str, str, str, str]:
    """(flux, wave, blaze, recon) extension names of this file's instrument.

    `hdulist` is the open file; the names are checked against it, so that a
    file of another layout stops here rather than being read wrongly.
    """
    ext = _extensions(extensions)
    names = {str(hdu.name).upper() for hdu in hdulist}
    absent = [ext[key] for key in ('flux', 'wave', 'blaze', 'recon')
              if str(ext[key]).upper() not in names]
    if absent:
        emsg = 'this file has no {} extension (it has {})'
        eargs = [', '.join(absent), ', '.join(sorted(names))]
        raise LblPCA2DException(emsg.format(*eargs))
    return ext['flux'], ext['wave'], ext['blaze'], ext['recon']


def sky_extension_for(hdulist: fits.HDUList,
                      extensions: Optional[Dict] = None) -> Optional[str]:
    """Name of the sky-emission extension, or None if this file has none."""
    name = _extensions(extensions).get('sky')
    return name if name and name in [h.name for h in hdulist] else None

# Header keys pulled into the metadata table: the instrument's, from the KW_*
# parameters of its LBL class (Instrument.pca2d_header_keys), handed over by
# the configuration (input.header_keys), here or through use_header_keys. Each
# is a list of keywords tried in order, the first the header has winning; they
# are looked up in the header of the flux extension first, then in PRIMARY:
# APERO writes its own keywords (BERV, BJD, EXTSNxxx) only on the science
# extension, the telescope's on PRIMARY. A keyword absent from both, or an
# instrument that does not write it, yields NaN (or ''), the honest answer.

#: the metadata read from the headers, in the order of the metadata table
META_NAMES = ('bjd', 'mjdmid', 'berv', 'bervmax', 'exptime', 'airmass_start',
              'airmass_end', 'seeing', 'humidity', 'sun_elevation',
              'drs_mode', 'dprtype', 'object', 'drsobjn')

#: the keywords of the instrument being read, as a resolved configuration
#: sets them (config.load_config): {metadata name: [keyword, ...]}
HEADER_KEYS = {}


def use_header_keys(header_keys: Optional[Dict]) -> None:
    """The header keywords every reader of this process uses from now on."""
    HEADER_KEYS.clear()
    HEADER_KEYS.update(dict(header_keys or {}))


#: values headers use to mean "not measured"; kept out of the metadata
#: rather than allowed to pose as a seeing of -9999 arcsec
_SENTINELS = (-9999.0, -9999.9, -999.0)
_STRING_KEYS = {'drs_mode', 'dprtype', 'object', 'drsobjn'}

PARITY_NAMES = ('even', 'odd')


def _get(headers: Sequence[Any], key: str, default: Any = np.nan) -> Any:
    for header in headers:
        if key in header:
            return header[key]
    return default


def header_meta(headers: Sequence[Any],
                header_keys: Optional[Dict] = None) -> Dict:
    """The metadata of a spectrum, read from its headers (in the order
    given) with the instrument's keywords: `header_keys`, else those in use
    (use_header_keys). Numbers are NaN where no keyword is found or the
    header says the value was not measured; strings are ''."""
    keys = dict(header_keys or HEADER_KEYS)
    meta = {}
    for name in META_NAMES:
        value = None
        for key in keys.get(name) or ():
            # default=None, NOT the np.nan _get falls back to: a NaN would end
            # the search on the first candidate that happens to be absent
            value = _get(headers, key, default=None)
            if value is not None:
                break
        if name in _STRING_KEYS:
            meta[name] = str(value if value is not None else '').strip()
        else:
            number = header_float({'k': value}, 'k')
            if number is not None and any(abs(number - s) < 1e-6
                                          for s in _SENTINELS):
                number = float('nan')
            meta[name] = number
    meta['airmass'] = 0.5 * (meta['airmass_start'] + meta['airmass_end'])
    return meta


def read_tfits(path: str, extensions: Optional[Dict] = None,
               header_keys: Optional[Dict] = None) -> Dict:
    """Read one t.fits into plain arrays plus a metadata dict.

    `extensions` are the instrument's extension names (input.extensions of
    the configuration) and `header_keys` its header keywords
    (input.header_keys), else those in use (use_extensions,
    use_header_keys). Nothing is cropped or resampled here; that is
    resample_exposure()'s job.
    """
    with robust_open(path) as hdulist:
        e_flux, e_wave, e_blaze, e_recon = extensions_for(hdulist, extensions)
        primary = hdulist[0].header
        science = hdulist[e_flux].header
        flux = np.asarray(hdulist[e_flux].data, dtype=np.float64)
        wave = np.asarray(hdulist[e_wave].data, dtype=np.float64)
        blaze = np.asarray(hdulist[e_blaze].data, dtype=np.float64)
        recon = np.asarray(hdulist[e_recon].data, dtype=np.float64)
        e_sky = sky_extension_for(hdulist, extensions)
        sky = (np.asarray(hdulist[e_sky].data, dtype=np.float64)
               if e_sky else None)

    headers = (science, primary)
    n_orders = flux.shape[0]
    # APERO writes the extracted SNR of every order as EXTSN<order>
    snr = np.array([header_float(science, 'EXTSN{:03d}'.format(order))
                   for order in range(n_orders)])
    snr[~(snr > 0)] = np.nan

    meta = {'filename': os.path.basename(path)}
    meta.update(header_meta(headers, header_keys))
    return dict(flux=flux, wave=wave, blaze=blaze, recon=recon, sky=sky,
                snr=snr, meta=meta)


def exposure_snr(payload: Dict) -> float:
    """The exposure's SNR: the median of its per-order extraction SNR
    (APERO's EXTSNxxx), every order, the SNR the LBL window shows for a
    file. Kept with each input exposure of a cube (its members) and of an
    observer basis (basis INPUTS), which a run's SNR is matched against."""
    snr = np.asarray(payload.get('snr', []), dtype=float)
    snr = snr[np.isfinite(snr) & (snr > 0)]
    return float(np.median(snr)) if snr.size else np.nan


def header_snr(path: str, extensions: Optional[Dict] = None) -> float:
    """exposure_snr from a file's headers alone (its flux extension's
    EXTSNxxx), for an exposure of a cube made before its members kept it;
    NaN when the file cannot be read or says nothing."""
    try:
        with robust_open(path) as hdulist:
            headers = [hdu.header for hdu in hdulist]
            # the flux extension's first when the instrument's names are
            #   known; else the first header that has them, as the LBL
            #   window reads them
            try:
                flux = str(_extensions(extensions)['flux']).upper()
                headers.sort(key=lambda h: str(h.get('EXTNAME', '')).upper()
                             != flux)
            except LblPCA2DException:
                pass
            for header in headers:
                snr = [header_float(header, key) for key in header
                       if str(key).startswith('EXTSN')]
                if snr:
                    return exposure_snr(dict(snr=snr))
    except Exception:                                     # noqa: BLE001
        pass
    return np.nan


def band_snr(payload: Dict, wave_min: float, wave_max: float) -> float:
    """Median per-order extraction SNR over the orders inside the domain."""
    wave, snr = payload['wave'], payload['snr']
    centre = wave[:, wave.shape[1] // 2]
    keep = np.isfinite(snr) & (centre > wave_min) & (centre < wave_max)
    if not np.any(keep):
        keep = np.isfinite(snr)
    if not np.any(keep):
        return np.nan
    return float(np.median(snr[keep]))


def order_quality(payload: Dict,
                  config: Dict) -> Tuple[np.ndarray, List[int]]:
    """Per-order good-pixel masks and the list of orders worth resampling.

    A pixel is usable when flux, wavelength, blaze and transmission are all
    finite, the flux is positive, and the blaze has not collapsed. That last
    cut is what keeps the order edges out: the extracted flux there is a small
    number divided by a small blaze, and splining it is asking for trouble.

    Whole orders can drop out in the deep water bands, where nothing
    survives the telluric correction. That is expected and is not an error;
    they are simply skipped and the destination grid keeps a gap there.
    """
    inp = config['input']
    blaze_frac = float(inp.get('blaze_min_frac', 0.0) or 0.0)
    min_fraction = float(inp.get('min_order_finite_fraction', 0.05) or 0.0)

    flux, wave = payload['flux'], payload['wave']
    blaze, recon = payload['blaze'], payload['recon']
    n_orders, n_pixels = flux.shape

    good = (
        np.isfinite(flux) & (flux > 0)
        & np.isfinite(wave)
        & np.isfinite(blaze) & (blaze > 0)
        & np.isfinite(recon) & (recon > 0)
    )
    # Samples the sky drowned. On a faint star the OH airglow can reach ten
    # times the stellar flux, so a one per cent error in subtracting it leaves
    # a tenth of the star. No fixed basis vector can absorb that: the airglow
    # varies exposure to exposure, on minutes. Down-weighting would still let
    # its noise in, so these samples are removed outright. At a ratio of 4
    # this costs a fraction of a per cent of the samples.
    max_sky = config['quality'].get('max_sky_ratio')
    sky = payload.get('sky')
    if max_sky and sky is not None and sky.shape == flux.shape:
        good &= ~sky_drowned(sky, flux, max_sky)

    # A WAVELENGTH SOLUTION THAT RUNS BACKWARDS IS NOT A SOLUTION. The
    # resampling is a spline, which requires increasing abscissae, and scipy
    # stops on "x must be increasing". A solution can have, at the blue edge
    # of its bluest order, pixels whose wavelength DECREASES before rising
    # again: not a numerical oscillation (the step back is a sizeable
    # fraction of a pixel) but a piece of solution that does not hold. These
    # pixels are rejected, as a negative flux is rejected, rather than
    # stopping the campaign or silently reordering them.
    rising = np.ones_like(good)
    forward = np.diff(wave, axis=1) > 0
    rising[:, 1:] &= forward
    rising[:, :-1] &= forward
    if not rising.all():
        lost = int((good & ~rising).sum())
        if lost:
            msg = ('{} samples sit where the wavelength solution runs'
                   ' backwards and are dropped: a spline cannot resample'
                   ' them')
            margs = [lost]
            log(msg.format(*margs), 'warn')
    good &= rising

    if blaze_frac > 0:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            peak = np.nanmax(np.where(np.isfinite(blaze), blaze, -np.inf),
                             axis=1)
        good &= blaze > (blaze_frac * peak)[:, None]

    wanted = inp.get('orders')
    if wanted is None:
        wanted = range(n_orders)
    fraction = good.mean(axis=1)
    orders = [order for order in wanted
             if 0 <= order < n_orders and fraction[order] >= min_fraction]
    return good, orders


#: the width [pixels] of the running minimum, and of its smoothing, that
#: gives the smooth background under the sky's emission lines (sky_drowned):
#: wider than an OH line and its wings, narrower than the rise of the
#: thermal background at the red end of K
SKY_ENVELOPE_PIXELS = 51


def sky_envelope(sky: np.ndarray, width: int = SKY_ENVELOPE_PIXELS
                 ) -> np.ndarray:
    """The smooth background under the sky's emission lines, per order (the
    last axis): a running minimum over `width` pixels, smoothed by a running
    mean as wide. NaN pixels are left out; an order with too few gets 0."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    sky = np.atleast_2d(np.asarray(sky, dtype=float))
    out = np.zeros_like(sky)
    for k in range(sky.shape[0]):
        row = sky[k]
        valid = np.isfinite(row)
        if valid.sum() < width:
            continue
        low = minimum_filter1d(np.where(valid, row, np.inf), width,
                               mode='nearest')
        finite = np.isfinite(low)
        low = np.where(finite, low, np.median(low[finite]))
        out[k] = uniform_filter1d(low, width, mode='nearest')
    return out


def sky_drowned(sky: np.ndarray, flux: np.ndarray, max_sky: float
                ) -> np.ndarray:
    """The samples the sky's emission LINES drowned: the sky less its smooth
    background (sky_envelope) above max_sky times the stellar flux.

    ONLY A LOCAL MAXIMUM OF THE SKY IS MASKED. An OH line varies from one
    exposure to the next and a percent of it left by its subtraction is a
    percent of a line many times the star's flux, which no fixed component
    absorbs. A smooth background does not: where a sky extension carries the
    thermal emission at the red end of K, it can exceed the stellar flux
    several times over along whole stretches of an order, and masking it
    would cut the ends of the orders for what the high pass takes out.
    APERO's OHLine is the lines alone (zero between them), and the mask is
    then the sky/flux one.
    """
    sky = np.asarray(sky, dtype=float)
    lines = sky - sky_envelope(sky).reshape(sky.shape)
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = lines / np.where(flux > 0, flux, np.nan)
    return np.isfinite(ratio) & (ratio > float(max_sky))


def _filled(values: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Linear interpolation over the rejected samples, so the spline is happy.

    The values put back into the gaps are never used: the good-pixel mask is
    resampled alongside and everything it touches is discarded downstream. They
    exist only so that the spline is not fed a NaN.
    """
    out = np.array(values, dtype=np.float64, copy=True)
    if good.all():
        return out
    if not good.any():
        out[:] = 1.0
        return out
    index = np.arange(values.size)
    out[~good] = np.interp(index[~good], index[good], out[good])
    return out


def _order_sigma(flux: np.ndarray, recon: np.ndarray, good: np.ndarray,
                 snr_order: float) -> np.ndarray:
    """Per-pixel sigma of ln(flux), from photon statistics, per order.

    The extracted flux in a t.fits has already been divided by the telluric
    transmission, so the photon count behind a pixel is flux * recon, not flux.
    Using the corrected flux would understate the noise exactly where the
    correction was largest. Since sigma(f/T)/(f/T) = sigma(f)/f, working from
    the pre-correction counts gives the right *relative* error either way:

        sigma_ln = 1 / sqrt(flux * recon)

    That expression is already close to correct in absolute terms (it agrees
    with APERO's own EXTSN to about 5% at order centre), but it is rescaled per
    order so its median over the central half of the order equals 1 / EXTSN.
    That folds in read noise and the extraction weighting without needing a
    detector model.
    """
    counts = np.where(good, flux * recon, np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        shape = 1.0 / np.sqrt(counts)
    if not np.any(np.isfinite(shape)):
        return np.full(flux.shape, np.nan)
    if np.isfinite(snr_order) and snr_order > 0:
        n_pixels = flux.size
        centre = slice(n_pixels // 4, 3 * n_pixels // 4)
        with warnings.catch_warnings():
            # an order can be entirely masked over its central half
            warnings.simplefilter('ignore', RuntimeWarning)
            reference = np.nanmedian(shape[centre])
        if np.isfinite(reference) and reference > 0:
            shape = shape * ((1.0 / snr_order) / reference)
    return shape


def _overlap_blaze(w_shift: np.ndarray, blaze_order: np.ndarray,
                   ok: np.ndarray, grid: np.ndarray, start: int, stop: int,
                   flux_order: Optional[np.ndarray] = None
                   ) -> Optional[float]:
    """What this order carries as signal over the zone [start, stop].

    Used to arbitrate an overlap between two orders of the same parity: the
    one that carries the most signal is in the middle of its order there, the
    other is on its edge there and its flux is noisy. The loser is set to
    NaN.

    THE BLAZE FIRST, THE FLUX WHEN IT SAYS NOTHING. On an APERO t.fits the
    blaze describes the order's response and answers on its own. On a
    product that is already deblazed it is ONE everywhere (LBL's class does
    not deblaze it): it then separates nothing, and the median flux does,
    the order near the middle of its blaze carrying more flux than the one
    at its edge. Comparing fluxes is only valid between two orders of the
    SAME exposure at the SAME place, which is exactly the case here.
    """
    if stop < start:
        return None
    lo, hi = grid[start], grid[min(stop, grid.size - 1)]
    inside = ok & (w_shift >= lo) & (w_shift <= hi)
    if not inside.any():
        return None
    values = np.asarray(blaze_order, dtype=float)[inside]
    values = values[np.isfinite(values)]
    if values.size and not np.allclose(values, values[0]):
        return float(np.median(values))
    if flux_order is None:
        return float(np.median(values)) if values.size else None
    values = np.asarray(flux_order, dtype=float)[inside]
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else None


def resample_exposure(
        payload: Dict, grid: np.ndarray, config: Dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, List]:
    """Collapse one exposure's orders onto two rows of the destination grid.

    Row 0 holds the even orders, row 1 the odd ones. Because orders n and n+2
    never overlap, each row is a set of disjoint segments and no sample is ever
    written twice; because orders n and n+1 do overlap, the two rows duplicate
    each other over a few nm at every order boundary. That duplication is the
    point: the two rows sample the same wavelengths at different places on the
    detector, so a cosmic ray, a bad pixel or a blaze-edge artefact shows up in
    one of them and not the other. Downstream they are treated as two
    independent measurements of the same exposure.

    Returns (values, sigma, trans, good, n_orders): the first four are
    (2, n_pixels) with the values already high-passed *on the destination
    grid*, and n_orders counts the orders that made it in.
    """
    reg = config['registration']
    hip = config['highpass']
    observer_frame = reg['frame'] == 'observer'

    berv = 0.0 if observer_frame else float(payload['meta']['berv'])
    target = 0.0 if observer_frame else float(reg['target_berv'])

    n_pixels = grid.size
    values = np.zeros((2, n_pixels), dtype=np.float64)
    sigma = np.full((2, n_pixels), np.nan)
    trans = np.zeros((2, n_pixels), dtype=np.float64)
    good = np.zeros((2, n_pixels), dtype=bool)

    order_good, orders = order_quality(payload, config)
    flux, wave = payload['flux'], payload['wave']
    blaze, recon = payload['blaze'], payload['recon']

    shift = float(doppler(berv) / doppler(target))
    last_stop = {0: -1, 1: -1}
    #: the last order laid down for each parity, kept to ask it again what it
    #: carries over the zone the next one will overlap: (shifted
    #: wavelengths, mask, order number)
    last_order = {0: None, 1: None}
    n_written = 0

    edge = int(reg.get('edge_pixels', 1))
    #: the bounds of the written segments, when the high-pass is deferred:
    #: the second pass must filter segment by segment, never across the gap
    #: that separates two orders of the same parity
    segments = []
    for order in orders:
        # the last valid pixel beside every gap goes before the spline
        # sees the order: a cubic spline bends toward the straight line
        # the gap is filled with, and beside an OH core that is sky in
        # a sample that reads as valid
        ok = prep.erode_edges(order_good[order], edge)
        if not ok.any():
            continue
        w_obs = wave[order]
        w_shift = w_obs * shift
        low, high = w_shift[ok].min(), w_shift[ok].max()
        start = int(np.searchsorted(grid, low, side='left'))
        stop = int(np.searchsorted(grid, high, side='right'))
        parity = order % 2
        if stop <= start:
            continue
        if start <= last_stop[parity]:
            # TWO ORDERS OF THE SAME PARITY OVERLAP. The one WHOSE BLAZE IS
            # THE HIGHEST is kept, the other being set to NaN (zero weight):
            # in the common zone one of them ends on its edge, where the
            # blaze collapses and the flux is noisy, and the other starts
            # there.
            #
            # On most echelles the raw wavelengths of orders n and n+2 can
            # overlap at the blue end, but once the edges are eroded and the
            # bad-quality pixels set aside (order_quality, erode_edges) a gap
            # is left: the raw overlap falls entirely within what is already
            # rejected, and this branch does not trigger. It matters for an
            # instrument whose orders are cut into slices, where two
            # consecutive orders of a slice share the same parity.
            overlap_hi = min(stop - 1, last_stop[parity])
            # THE TWO MEASUREMENTS OVER THE SAME ZONE, that of the overlap.
            # An order averaged over its whole width and another taken on
            # its edge cannot be compared: the first would always win. So
            # the previous one is asked again what it carries HERE, with its
            # own wavelengths and its own mask.
            here = _overlap_blaze(w_shift, blaze[order], ok, grid,
                                  start, overlap_hi, flux[order])
            before = None
            # the zone as it is, before either order gives it up
            zone = (start, overlap_hi)
            previous = last_order.get(parity)
            if previous is not None:
                p_shift, p_ok, p_order = previous
                before = _overlap_blaze(p_shift, blaze[p_order], p_ok, grid,
                                        start, overlap_hi, flux[p_order])
            if before is not None and here is not None and here < before:
                # the order already laid down is the better one: this one
                # gives up the zone
                start = last_stop[parity] + 1
                if stop <= start:
                    continue
            elif before is not None and here is not None:
                # this one is the better one: what the other left is erased
                lo = max(0, start)
                good[parity][lo:overlap_hi + 1] = False
                sigma[parity][lo:overlap_hi + 1] = np.nan
            msg = ('orders of the same parity overlap near {:.2f} nm over'
                   ' {} samples: the highest blaze is kept')
            margs = [grid[zone[0]], zone[1] - zone[0] + 1]
            log(msg.format(*margs), 'warn')
        last_stop[parity] = stop - 1
        # what is needed to ask this order again what it carries over a zone
        # not known yet, that of its overlap with the next one
        last_order[parity] = (w_shift, ok, order)
        segment = grid[start:stop]

        # blaze out before splining: the raw extracted flux swings by a factor
        # of three across an order, and a cubic spline reproduces a slowly
        # varying function far better than a steeply curved one. The high-pass
        # would remove the blaze anyway; doing it first only makes the
        # interpolation, and the overlap between the two parities, cleaner.
        deblazed = _filled(flux[order] / blaze[order], ok)
        seg_values, seg_good = prep.register(
            w_obs, deblazed, ok, berv, target, segment,
            spline_order=reg['spline_order'],
            mask_threshold=reg['mask_threshold'],
        )

        sig = _order_sigma(flux[order], recon[order], ok,
                          payload['snr'][order])
        seg_sigma, _ = prep.register(
            w_obs, _filled(sig, ok & np.isfinite(sig)), ok, berv, target,
            segment, spline_order=1, mask_threshold=reg['mask_threshold'],
        )

        seg_trans, trans_good = prep.register(
            w_obs, _filled(recon[order], ok), ok, berv, target, segment,
            spline_order=reg['spline_order'],
            mask_threshold=reg['mask_threshold'],
        )
        seg_trans = np.where(trans_good, np.clip(seg_trans, 0.0, 1.0), 0.0)

        # the high-pass runs here, on the destination grid, one order at
        # a time. On the grid the pixel width is a fixed 0.5 km/s, so
        # the filter has the same velocity width everywhere -- which it
        # does not on native pixels.
        # And it is applied per order, never across the gap to the next
        # same-parity order, so the filter never interpolates over a hole.
        if hip['method'] == 'none':
            with np.errstate(invalid='ignore', divide='ignore'):
                seg_values = np.where(seg_good & (seg_values > 0),
                                      np.log(np.abs(seg_values)), 0.0)
            hp_good = seg_good & np.isfinite(seg_values)
        elif hip.get('against_template'):
            # THE HIGH-PASS WAITS FOR THE TEMPLATE. Only the logarithm of
            # the flux is kept here; the filter will run in cube.py, on the
            # residual to a median template, once all exposures are read.
            # See preprocess.highpass_against_template for why.
            with np.errstate(invalid='ignore', divide='ignore'):
                seg_values = np.where(seg_good & (seg_values > 0),
                                      np.log(np.abs(seg_values)), 0.0)
            hp_good = seg_good & np.isfinite(seg_values)
            segments.append((parity, start, stop))
        else:
            seg_values, hp_good = prep.highpass(
                np.where(seg_good, seg_values, np.nan),
                hip['window'], hip['polyorder'], hip['mode'],
            )
            hp_good &= seg_good
        keep = hp_good & np.isfinite(seg_sigma) & (seg_sigma > 0)

        # A sample that survived the cuts but whose neighbourhood did not is
        # not a measurement: its high pass came from a filter window mostly
        # filled by interpolation. Applied per order segment, so the rule never
        # reaches across the gap to the next order, and before the noise below
        # is measured, so that estimate sees the final mask.
        iso = config['quality'].get('isolated_window')
        if iso:
            keep = prep.drop_isolated(keep, int(iso))

        # An empirical noise floor, measured from the sample-to-sample scatter
        # of this very segment, and combined with the photon estimate by taking
        # the LARGER of the two. Never the smaller: a formal error below the
        # scatter you can actually see in the data is not a better measurement,
        # it is a weight that will pull the fit into whatever is making that
        # scatter. See preprocess.empirical_sigma for what this costs and why
        # a thermal background makes it necessary.
        box = config['weights'].get('empirical_noise_box')
        if box:
            emp = prep.empirical_sigma(seg_values, keep, int(box))
            seg_sigma = np.where(np.isfinite(emp), np.maximum(seg_sigma, emp),
                                 seg_sigma)

        values[parity, start:stop] = np.where(keep, seg_values, 0.0)
        sigma[parity, start:stop] = np.where(keep, seg_sigma, np.nan)
        trans[parity, start:stop] = np.where(keep, seg_trans, 0.0)
        good[parity, start:stop] = keep
        n_written += 1

    # THE SEGMENTS ARE ALWAYS RETURNED, even empty: a return value whose
    # number of elements depends on a setting falls out of step with the
    # first caller that someone forgets to update.
    return values, sigma, trans, good, n_written, segments


def raw_block(payload: Dict, grid: np.ndarray, a0: int, b0: int,
              config: Dict) -> np.ndarray:
    """ln(flux) with no high-pass, on grid[a0:b0], one row per order parity.

    The figures draw the spectrum as it sits in the file, which the cube does
    not hold, the cube being high-passed. This is the cube's own resampling,
    onto one contiguous block of the same grid, with the high-pass switched
    off, and it is exact inside the block: the spline is built on the native
    pixels and only evaluated at the block's wavelengths, and the one rule that
    looks at neighbours, drop_isolated, treats the ends of an array as bounded
    rather than as gaps. At most its few samples next to the block's ends can
    differ from a full-grid resampling, inside a margin that exists for the
    shift anyway. float32, NaN where nothing was measured.
    """
    cfg = dict(config, highpass=dict(config['highpass'], method='none'))
    values, _sigma, _trans, good, _n, _seg = resample_exposure(
        payload, grid[a0:b0], cfg)
    return np.where(good, values, np.nan).astype(np.float32)
