#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
General science functions and algorithms

Created on 2021-03-16

@author: cook
"""
import os
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import wget
from astropy import constants
from astropy import units as uu
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.table import Table
from scipy import stats
from scipy.stats import pearsonr

from lbl.core import astro
from lbl.core import base
from lbl.core import base_classes
from lbl.core import io
from lbl.core import fastmath
from lbl.core import math as mp
from lbl.instruments import default
from lbl.instruments import select
from lbl.science import activity_lines
from lbl.science import plot

# =============================================================================
# Define variables
# =============================================================================
__NAME__ = 'science.general.py'
__version__ = base.__version__
__date__ = base.__date__
__authors__ = base.__authors__
# get time from base
Time = base.AstropyTime
TimeDelta = base.AstropyTimeDelta
# get classes
Instrument = default.Instrument
ParamDict = base_classes.ParamDict
LblException = base_classes.LblException
LblLowCCFSNR = base_classes.LblLowCCFSNR
LblNoValidLines = base_classes.LblNoValidLines
log = io.log
InstrumentsType = select.InstrumentsType
# get speed of light
speed_of_light_ms = constants.c.value
speed_of_light_kms = constants.c.value / 1000.0

# the two percentiles of mp.estimate_sigma (sigma=1), as fractions computed
#   the way np.nanpercentile does (p / 100)
_P1 = (1 - (1 - mp.normal_fraction(1.0)) / 2) * 100
ESTIMATE_SIGMA_Q_HI = float(np.true_divide(_P1, np.float64(100)))
ESTIMATE_SIGMA_Q_LO = float(np.true_divide(100 - _P1, np.float64(100)))

# minimum number of lines a photometric band must hold to get its own
#   residual projection columns (e.g. DTEMP3000_j)
RESPROJ_BAND_MIN_LINES = 5
# minimum fraction of the lines of a band with a valid value for a file
RESPROJ_BAND_MIN_FRAC = 0.1


# =============================================================================
# Define compute functions
# =============================================================================
def multi_wait(inst: InstrumentsType, reftable_exists: bool,
               reftable_file: str) -> bool:
    """
    Only used if iterations > 0 and total > 0 in inst.params

    In this case we need the first iteration to continue as normal and all
    other iterations to wait for the file to exist

    :param inst: Instrument instance
    :param reftable_exists: bool, whether the reftable currently exists
    :param reftable_file: str, the reftable filename

    :return: reftable_exists, bool, the updated flag whether reftable exists
    """
    # first case if reftable_exists is True then we have no problem in any
    #   mode
    if reftable_exists:
        return True
    # get the iteration and total parameters
    iteration = inst.params['ITERATION']
    total = inst.params['TOTAL']
    # get the maximum time out in seconds
    max_timeout = 300
    # if either iteration or total is below zero we are not in multi-iteration
    #   mode - so return the current value of reftable_exists
    if iteration < 0 or total < 0:
        return False
    # if iteration == 0 then we are in the first iteration and we can continue
    if iteration == 0:
        return False
    # start the count
    count = 0
    # else we have to wait for iteration zero to make the ref table
    while not os.path.exists(reftable_file):
        # every 10 iterations print a message
        if count % 10 == 0:
            msg = ('Iteration {0}/{1}: Waiting for reftable to be created by'
                   'iteration 0: Count = {2}')
            margs = [iteration, total, count]
            log.general(msg.format(*margs))
        # sleep for 1 second
        time.sleep(1)
        # add one to count
        count += 1
        # if count is greater than max_timeout we have timed out
        if count > max_timeout:
            # raise an error
            emsg = ('Timeout waiting for reftable to be created by iteration '
                    '0')
            raise LblException(emsg)
    # lets wait a little longer to make sure the file is written completely
    if count > 0:
        time.sleep(5)
    # return
    return True


def filter_science_files(inst: InstrumentsType,
                         science_files: List[str]) -> List[str]:
    """
    If we are in multi-mode filter the files by the iteration number and
    total number of iterations.

    If inst.params['ITERATION'] or inst.params['TOTAL'] is less than zero
    then we are not in multi-iteration mode and we return all the files.

    :param inst: Instrument instance
    :param science_files: list of strings, the science files to put into a
                          sub group
    :return:
    """
    # get the iteration and total parameters
    iteration = inst.params['ITERATION']
    total = inst.params['TOTAL']
    # if either iteration or total is below zero we are not in multi-iteration
    #   mode - so return all the files
    if iteration < 0 or total < 0:
        return science_files
    # return the subset of files
    return science_files[iteration::total]


def make_ref_dict(inst: InstrumentsType, reftable_file: str,
                  reftable_exists: bool, science_files: List[str],
                  mask_file: str, calib_dir: str) -> Dict[str, np.ndarray]:
    """
    Make the reference table dictionary

    :param inst: Instrument instance
    :param reftable_file: str, the ref table filename
    :param reftable_exists: bool, if True file exists and we load it
                            otherwise we create it
    :param science_files: list of absolute paths to science files
    :param mask_file: absolute path to mask file
    :param calib_dir: str, the calibration directory

    :return:
    """
    # deal with waiting for reftable to exist when in multi-iteration mode
    reftable_exists = multi_wait(inst, reftable_exists, reftable_file)
    # get parameter dictionary of constants
    params = inst.params
    # storage for ref dictionary
    ref_dict = dict()
    # load the mask
    mask_table = inst.load_mask(mask_file)
    # -------------------------------------------------------------------------
    # deal with loading from file
    if reftable_exists:
        # log writing
        log.general('Reading existing ref table {0}'.format(reftable_file))
        # load ref table from disk
        table = Table.read(reftable_file, format=params['REF_TABLE_FMT'])
        # copy columns
        ref_dict['ORDER'] = np.array(table['ORDER'])
        ref_dict['WAVE_START'] = np.array(table['WAVE_START'])
        ref_dict['WAVE_END'] = np.array(table['WAVE_END'])
        ref_dict['WEIGHT_LINE'] = np.array(table['WEIGHT_LINE'])
        ref_dict['XPIX'] = np.array(table['XPIX'])
        ref_dict['LINE_SNR'] = np.array(table['LINE_SNR'])
        ref_dict['LINE_DEPTH'] = np.array(table['LINE_DEPTH'])
        ref_dict['LOCAL_FLUX'] = np.array(table['LOCAL_FLUX'])
        # ratio of expected VS actual RMS in difference of model vs line
        ref_dict['RMSRATIO'] = np.array(table['RMSRATIO'])
        # effective number of pixels in line
        ref_dict['NPIXLINE'] = np.array(table['NPIXLINE'])
        # mean line position in pixel space
        ref_dict['MEANXPIX'] = np.array(table['MEANXPIX'])
        # blaze value compared to peak for that order
        ref_dict['MEANBLAZE'] = np.array(table['MEANBLAZE'])
        # amp continuum
        ref_dict['AMP_CONTINUUM'] = np.array(table['AMP_CONTINUUM'])
        # Considering the number of pixels, expected and actual RMS,
        #     this is the likelihood that the line is acually valid from a
        #     Chi2 test point of view
        ref_dict['CHI2'] = np.array(table['CHI2'])
        # probability of valid considering the chi2 CDF for the number of DOF
        ref_dict['CHI2_VALID_CDF'] = np.array(table['CHI2_VALID_CDF'])
        # close table
        del table
    # -------------------------------------------------------------------------
    # deal with creating table
    else:
        # load wave solution from first science file
        wavegrid = inst.get_sample_wave_grid(calib_dir, science_files[0])
        # storage for vectors
        order, wave_start, wave_end, weight_line, xpix = [], [], [], [], []
        line_snr, line_depth, local_flux = [], [], []
        # loop around orders
        for order_num in range(wavegrid.shape[0]):
            # get the min max wavelengths for this order
            min_wave = np.nanmin(wavegrid[order_num])
            max_wave = np.nanmax(wavegrid[order_num])
            # build a mask for mask lines in this order
            good = mask_table['ll_mask_s'] > min_wave
            good &= mask_table['ll_mask_s'] < max_wave
            # if we pass a 'full' mask, then we only keep local maxima
            # only valid for science frames
            if params['DATA_TYPE'] == 'SCIENCE':
                good &= mask_table['w_mask'] < 0

            # if we have values then add to arrays
            if np.sum(good) > 0:
                # add an order flag
                order += list(np.repeat(order_num, np.sum(good) - 1))
                # get the wave starts
                wave_start += list(mask_table['ll_mask_s'][good][:-1])
                # get the wave ends
                wave_end += list(mask_table['ll_mask_s'][good][1:])
                # get the weights of the lines (only used to get systemic
                # velocity as a starting point)
                weight_line += list(mask_table['w_mask'][good][:-1])
                # spline x pixels using wave grid
                xgrid = np.arange(len(wavegrid[order_num]))
                xspline = mp.iuv_spline(wavegrid[order_num], xgrid)
                # get the x pixel vector for mask
                xpix += list(xspline(mask_table['ll_mask_s'][good][:-1]))
                # get the line snr
                line_snr += list(mask_table['line_snr'][good][:-1])
                line_depth += list(mask_table['depth'][good][:-1])
                local_flux += list(mask_table['value'][good][:-1])
        # make xpix a numpy array
        xpix = np.array(xpix)
        # add to reference dictionary
        ref_dict['ORDER'] = np.array(order)
        ref_dict['WAVE_START'] = np.array(wave_start)
        ref_dict['WAVE_END'] = np.array(wave_end)
        ref_dict['WEIGHT_LINE'] = np.array(weight_line)
        ref_dict['XPIX'] = xpix
        with warnings.catch_warnings(record=True) as _:
            ref_dict['LINE_SNR'] = np.array(line_snr)
        ref_dict['LINE_DEPTH'] = np.array(line_depth)
        ref_dict['LOCAL_FLUX'] = np.array(local_flux)
        # ratio of expected VS actual RMS in difference of model vs line
        ref_dict['RMSRATIO'] = np.zeros_like(xpix, dtype=float)
        # effective number of pixels in line
        ref_dict['NPIXLINE'] = np.zeros_like(xpix, dtype=int)
        # mean line position in pixel space
        ref_dict['MEANXPIX'] = np.zeros_like(xpix, dtype=float)
        # blaze value compared to peak for that order
        ref_dict['MEANBLAZE'] = np.zeros_like(xpix, dtype=float)
        # amp continuum
        ref_dict['AMP_CONTINUUM'] = np.zeros_like(xpix, dtype=float)
        # Considering the number of pixels, expected and actual RMS,
        #     this is the likelihood that the line is acually valid from a
        #     Chi2 test point of view
        ref_dict['CHI2'] = np.zeros_like(xpix, dtype=float)
        # probability of valid considering the chi2 CDF for the number of DOF
        ref_dict['CHI2_VALID_CDF'] = np.zeros_like(xpix, dtype=float)

        # ---------------------------------------------------------------------
        # convert ref_dict to table (for saving to disk
        ref_table = Table()
        for key in ref_dict.keys():
            ref_table[key] = np.array(ref_dict[key])
        # log writing
        log.general('Writing ref table {0}'.format(reftable_file))
        # write to file
        io.write_table(reftable_file, ref_table,
                       fmt=inst.params['REF_TABLE_FMT'])
    # -------------------------------------------------------------------------
    # deal with empty ref table (shouldn't happen)
    if len(ref_dict['ORDER']) == 0:
        emsg = 'Reference table is empty - something went wrong'
        raise LblException(emsg)
    # -------------------------------------------------------------------------
    # return table (either loaded from file or constructed from mask +
    #               wave solution)
    return ref_dict


def get_velo_scale(wave_vector: np.ndarray, hp_width: float) -> int:
    """
    Calculate the velocity scale give a wave vector and a hp width

    :param wave_vector: np.ndarray, the wave vector
    :param hp_width: float, the hp width

    :return: int, the velocity scale in pixels
    """
    # work out the velocity scale
    dwave = np.gradient(wave_vector)
    dvelo = 1 / mp.nanmedian((wave_vector / dwave) / speed_of_light_ms)
    # velocity pixel scale (to nearest pixel)
    width = int(hp_width / dvelo)
    # make sure pixel width is odd
    if width % 2 == 0:
        width += 1
    # return  velocity scale
    return width


def spline_template(inst: InstrumentsType, template_file: str,
                    systemic_vel: float, models_dir: str
                    ) -> Dict[str, mp.IUVSpline]:
    """
    Calculate all the template splines (for later use)

    :param inst: Instrument instance
    :param template_file: str, the absolute path to the template file
    :param systemic_vel: float, the systemic velocity
    :param models_dir: str, the absolute path to the models directory

    :return:
    """
    # log that we are producing all template splines
    msg = 'Defining all the template splines required later'
    log.general(msg)
    # get the pixel hp_width [needs to be in m/s]
    hp_width = inst.params['HP_WIDTH'] * 1000
    # load the template
    margs = [template_file]
    msg = 'Loading template file {}'
    log.general(msg.format(*margs))
    template_table = inst.load_template(template_file)
    # get properties from template table
    twave = np.array(template_table['wavelength'])
    # -------------------------------------------------------------------------
    if not inst.params['USE_SAVGOL_TEMPLATE']:
        tflux = np.array(template_table['flux'])
        # deal with the odd/even templates
        if 'flux_odd' in template_table.colnames:
            # this captures the odd/even asymetry in resolution along orders
            # we have 3 templates, one averaing the odd, one the even and one
            # having all the flux from the entire ordes
            tflux_odd = np.array(template_table['flux_odd'])
            tflux_even = np.array(template_table['flux_even'])
        else:
            tflux_odd, tflux_even = np.array([]), np.array([])
    else:
        tflux = np.array(template_table['flux_savgol_d0'])
        tflux_odd = np.array(template_table['flux_odd_savgol_d0'])
        tflux_even = np.array(template_table['flux_even_savgol_d0'])
    # -------------------------------------------------------------------------
    # some masking to avoid errors later
    # if we have the n_valid flag in the table, then we must have at least
    # 1/2 of points valid
    if 'n_valid' in template_table.colnames:
        msg = 'We reject points with n_valid < 1/2 max(n_valid)'
        log.general(msg)
        # these come out of the APERO pipeline
        # TODO -> get n_valid in the template code
        bad = template_table['n_valid'] < np.max(template_table['n_valid']) / 2
        tflux[bad] = np.nan

    # flag completely spurious data in the template. Negative values
    # and values > 10x the median are rejected
    flag_spurious_sig = inst.params['COMPUTE_FLAG_SPURIOUS_SIG']
    bad = (tflux < 0) | (tflux / np.nanmedian(tflux) > flag_spurious_sig)
    tflux[bad] = np.nan
    # -------------------------------------------------------------------------
    # Deal with Rotational broadening
    # -------------------------------------------------------------------------
    # ROTBROAD = (epsilon, vsini in km/s): every template column compute_rv
    #   reads (flux, flux_odd, flux_even and, with USE_SAVGOL_TEMPLATE, their
    #   Savitzky-Golay derivatives; without it the derivatives are taken from
    #   the broadened flux) is convolved with the rotation kernel, in pixels
    #   of the template grid (a constant velocity step is assumed). NaNs
    #   spread over the kernel's width.
    rotbroad = inst.params['ROTBROAD']
    rot_kernel, rot_npix = None, 0
    if isinstance(rotbroad, (list, tuple)) and len(rotbroad) == 2:
        # TODO check that its 0-1 for epsilon
        # TODO check that its 1-100 for vsini to avoid m/s rather than km/s
        epsilon, vsini = float(rotbroad[0]), float(rotbroad[1])
        # template pixels per km/s
        step = (twave / np.gradient(twave))
        pix_per_kms = np.nanmedian(step / constants.c.to(uu.km / uu.s).value)
        # half width of the kernel in pixels: vsini in pixels
        rot_npix = int(np.ceil(vsini * pix_per_kms))
        # get the wave grid of the template that we are going to use
        twave_tmp = np.linspace(twave[len(twave) // 2 - rot_npix],
                                twave[len(twave) // 2 + rot_npix],
                                2 * rot_npix + 1)
        # set up the delta value and populate the delta function at the
        # point of interest
        delta_tmp = np.zeros_like(twave_tmp)
        delta_tmp[rot_npix] = 1
        # run the rotation kernel
        rot_kernel = mp.rot_broad(twave_tmp, delta_tmp, epsilon, vsini)
        # display a message that we have rotationally broadened the spectrum
        msg = 'Rotational broadening epsilon = {}, vsini = {} km/s'
        log.general(msg.format(epsilon, vsini))

    def rotation(flux: np.ndarray) -> np.ndarray:
        """The flux convolved with the rotation kernel (as is without one)"""
        if rot_kernel is None or len(flux) == 0:
            return flux
        flux2 = np.zeros_like(flux)
        for ioff in range(len(rot_kernel)):
            flux2 += np.roll(flux, ioff - rot_npix) * rot_kernel[ioff]
        return flux2

    tflux = rotation(tflux)
    tflux_odd = rotation(tflux_odd)
    tflux_even = rotation(tflux_even)
    # -------------------------------------------------------------------------
    # get the gradient of the log of the wave
    grad_log_wave = np.gradient(np.log(twave))
    # work out the glw_c (grad_log_wave / speed_of_light_ms)
    glw_c = grad_log_wave * speed_of_light_ms

    if not inst.params['USE_SAVGOL_TEMPLATE']:
        # get the derivative of the flux
        dflux = np.gradient(tflux) / glw_c
        # get the 2nd derivative of the flux
        d2flux = np.gradient(dflux) / glw_c
        # get the 3rd derivative of the flux
        d3flux = np.gradient(d2flux) / glw_c
        # deal with the odd/even templates
        if 'flux_odd' in template_table.colnames:
            # get the derivative of the flux
            dflux_odd = np.gradient(tflux_odd) / glw_c
            dflux_even = np.gradient(tflux_even) / glw_c
            # get the 2nd derivative of the flux
            d2flux_odd = np.gradient(dflux_odd) / glw_c
            d2flux_even = np.gradient(dflux_even) / glw_c
            # get the 3rd derivative of the flux
            d3flux_odd = np.gradient(d2flux_odd) / glw_c
            d3flux_even = np.gradient(d2flux_even) / glw_c
        else:
            dflux_odd, dflux_even = np.array([]), np.array([])
            d2flux_odd, d2flux_even = np.array([]), np.array([])
            d3flux_odd, d3flux_even = np.array([]), np.array([])
    else:
        def savgol_deriv(ttable: Table, flux_key: str, deriv: int = 0):
            """
            Temporary function to get derivatives from savgol columns
            """
            key = '{0}_savgol_d{1}'.format(flux_key, deriv)
            dd = np.array(ttable[key]) / (glw_c ** (deriv))
            return rotation(dd)
        # get the derivative of the flux
        dflux = savgol_deriv(template_table, 'flux', 1)
        # get the 2nd derivative of the flux
        d2flux = savgol_deriv(template_table, 'flux', 2)
        # get the 3rd derivative of the flux
        d3flux = savgol_deriv(template_table, 'flux', 3)
        # get the derivative of the flux
        dflux_odd = savgol_deriv(template_table, 'flux_odd', 1)
        # get the 2nd derivative of the flux
        d2flux_odd = savgol_deriv(template_table, 'flux_odd', 2)
        # get the 3rd derivative of the flux
        d3flux_odd = savgol_deriv(template_table, 'flux_odd', 3)
        # get the derivative of the flux
        dflux_even = savgol_deriv(template_table, 'flux_even', 1)
        # get the 2nd derivative of the flux
        d2flux_even = savgol_deriv(template_table, 'flux_even', 2)
        # get the 3rd derivative of the flux
        d3flux_even = savgol_deriv(template_table, 'flux_even', 3)
    # -------------------------------------------------------------------------
    # we create the spline of the template to be used everywhere later
    valid = np.isfinite(tflux) & np.isfinite(dflux)
    valid &= np.isfinite(d2flux) & np.isfinite(d3flux)
    # -------------------------------------------------------------------------
    # doppler shift wave grid with respect to systemic velocity
    ntwave = mp.doppler_shift(twave[valid], systemic_vel)
    # -------------------------------------------------------------------------
    # storage for splines
    sps = dict()
    # template removed from its systemic velocity, the spline is redefined
    #   for good
    k_order = 2
    # flux, 1st and 2nd derivatives
    sps['spline'] = mp.iuv_spline(ntwave, tflux[valid], k=k_order, ext=1)
    # the template itself, in the star's frame: the activity lines' pseudo-
    #   continuum and equivalent width are measured on it, whatever the
    #   orders of the spectrum (lbl.science.activity_lines)
    sps['template_1d'] = (np.array(ntwave), np.array(tflux[valid]))
    # deal with the odd/even templates
    if 'flux_odd' in template_table.colnames:
        # keeping track of odd/even derivatives
        sps['spline_odd'] = mp.iuv_spline(ntwave, tflux_odd[valid],
                                          k=k_order, ext=1)
        sps['spline_even'] = mp.iuv_spline(ntwave, tflux_even[valid],
                                           k=k_order, ext=1)
        sps['dspline_odd'] = mp.iuv_spline(ntwave, dflux_odd[valid],
                                           k=k_order, ext=1)
        sps['dspline_even'] = mp.iuv_spline(ntwave, dflux_even[valid],
                                            k=k_order, ext=1)
        sps['d2spline_odd'] = mp.iuv_spline(ntwave, d2flux_odd[valid],
                                            k=k_order, ext=1)
        sps['d2spline_even'] = mp.iuv_spline(ntwave, d2flux_even[valid],
                                             k=k_order, ext=1)
        sps['d3spline_odd'] = mp.iuv_spline(ntwave, d3flux_odd[valid],
                                            k=k_order, ext=1)
        sps['d3spline_even'] = mp.iuv_spline(ntwave, d3flux_even[valid],
                                             k=k_order, ext=1)
    else:
        sps['dspline'] = mp.iuv_spline(ntwave, dflux[valid],
                                       k=k_order, ext=1)
        sps['d2spline'] = mp.iuv_spline(ntwave, d2flux[valid],
                                        k=k_order, ext=1)
        sps['d3spline'] = mp.iuv_spline(ntwave, d3flux[valid],
                                        k=k_order, ext=1)

    # deal with residual projection tables
    resproj_keys = []
    if isinstance(inst.params['RESPROJ_TABLES'], dict):
        resproj_keys = list(inst.params['RESPROJ_TABLES'].keys())
        # loop around table
        for key in inst.params['RESPROJ_TABLES'].keys():
            # log that we are constructing the spline
            msg = 'We construct the spline for the "{}" response'
            log.general(msg.format(key))
            # construct the path for the spline
            spline_file = inst.params['RESPROJ_TABLES'][key]
            spline_path = io.model_path(models_dir, 'resproj', spline_file)
            # make sure file exists
            if not os.path.exists(spline_path):
                emsg = 'RESPROJ Table {0} does not exist'
                raise LblException(emsg.format(key))
            # load the table
            tbl_res = Table.read(spline_path)
            # give an error if the table does not have the correct columns
            if 'wavelength' not in tbl_res.colnames:
                emsg = 'RESPROJ Table {0} must have a "wavelength" column'
                raise LblException(emsg.format(key))
            if 'fractional_gradient' not in tbl_res.colnames:
                emsg = ('RESPROJ Table {0} must have a "fractional_gradient" '
                        ' column')
                raise LblException(emsg.format(key))
            # read the wavelength and fraction gradient columns
            wave_res = np.array(tbl_res['wavelength'])
            sp_res = np.array(tbl_res['fractional_gradient'])
            # make sure we don't have nans for the spline
            valid_res = np.isfinite(sp_res)

            tmp_spline = mp.iuv_spline(wave_res[valid_res], sp_res[valid_res],
                                       k=1, ext=1)
            # create a smooth edge condition for points past edges, otherwise
            # the k_order spline may diverge. This is done with k=1 to create
            # a linear interpolation as an edge condition
            sp_res[~valid_res] = tmp_spline(wave_res[~valid_res])

            # spline and add to spline dictionary. No need for masking so we
            # can use a k value larger than 1
            sps[key] = mp.iuv_spline(wave_res, sp_res, k=k_order, ext=1)
    # -------------------------------------------------------------------------
    # we create a mask to know if the splined point  is valid
    tmask = np.isfinite(tflux).astype(float)
    ntwave1 = mp.doppler_shift(twave, systemic_vel)
    sps['spline_mask'] = mp.iuv_spline(ntwave1, tmask, k=1, ext=1)
    # deal with odd/even templates
    if 'flux_odd' in template_table.colnames:
        tmask_odd = np.isfinite(tflux_odd).astype(float)
        tmask_even = np.isfinite(tflux_even).astype(float)
        sps['spline_mask_odd'] = mp.iuv_spline(ntwave1, tmask_odd,
                                               k=1, ext=1)
        sps['spline_mask_even'] = mp.iuv_spline(ntwave1, tmask_even,
                                                k=1, ext=1)
    # -------------------------------------------------------------------------
    # evaluate the splines on a window of knots around the requested points
    #   (same values, without FITPACK's linear search along all the knots)
    for key in list(sps.keys()):
        if isinstance(sps[key], mp.IUVSpline):
            sps[key] = mp.KnotWindowSpline(sps[key])
    # groups of splines evaluated together at the same wavelengths in
    #   compute_rv: the template and its derivatives (same knots), the masks
    #   and the residual projection splines
    if 'flux_odd' in template_table.colnames:
        for suffix in ['_odd', '_even']:
            names = ['spline', 'dspline', 'd2spline', 'd3spline']
            sps['group' + suffix] = mp.SplineGroup(
                [sps[name + suffix] for name in names])
    else:
        names = ['spline', 'dspline', 'd2spline', 'd3spline']
        sps['group'] = mp.SplineGroup([sps[name] for name in names])
    for key in list(sps.keys()):
        if key.startswith('spline_mask') or key in resproj_keys:
            sps['group_' + key] = mp.SplineGroup([sps[key]])
    # -------------------------------------------------------------------------
    # return splines
    return sps


def get_systemic_vel_props(inst: InstrumentsType, template_file: str,
                           mask_file: str,
                           sci_template_file: Optional[str] = None
                           ) -> Dict[str, Any]:
    # set the function name
    func_name = __NAME__ + '.get_systemic_vel_props()'
    # print progress
    log.general('Calculating systemic velocity properties')
    # output return in a dictionary
    props = dict()
    # check if there is an extension with the RV for all epochs
    # noinspection PyBroadException
    props['SCI_TABLE'] = io.load_table(template_file, extname='SCI_TABLE',
                                       required=False)
    if props['SCI_TABLE'] is None:
        msg = 'No RV table found'
        log.general(msg)

    # get the systemic velocity for mask
    props['MASK_SYS_VEL'] = inst.get_mask_systemic_vel(mask_file)
    # the velocity box (box_for): each spectrum's own starting velocity
    props['BOX'] = None
    # deal with non science files
    if inst.params['DATA_TYPE'] != 'SCIENCE':
        # add values to props
        props['VSYS'] = 0
        props['FWHM'] = np.nan
        props['CONTRAST'] = np.nan
        props['SNR'] = np.nan
        props['EARS'] = np.nan
        props['EXPO'] = np.nan
        return props
    # get the object name
    sci_objname = inst.params['OBJECT_SCIENCE']
    template_objname = inst.params['OBJECT_COMPARISON']
    rv_min = inst.params['ROUGH_CCF_MIN_RV']
    rv_max = inst.params['ROUGH_CCF_MAX_RV']
    rv_step = inst.params['ROUGH_CCF_STEP_RV']
    rv_filter_size = inst.params['ROUGH_CCF_FILTER_SIZE']
    # ---------------------------------------------------------------------
    # load the correct mask file
    mask_table = inst.load_mask(mask_file)
    # ---------------------------------------------------------------------
    # get ccf regions for instrument
    ccf_regions = dict()
    for ccf_region in inst.params['CCF_CLEAN_BANDS']:
        ccf_regions[ccf_region] = astro.ccf_regions[ccf_region]
    # ---------------------------------------------------------------------
    # get the template file for the science object: the caller's (a vetted
    #   comparison template is not in the templates folder, so the science
    #   template is not where the comparison's path says), else the
    #   comparison's path with the object's name
    if sci_template_file is None:
        sci_template_file = template_file.replace(template_objname,
                                                  sci_objname)
    # load the science template
    msg = 'Loading science template file {}'
    margs = [sci_template_file]
    log.general(msg.format(*margs))
    sci_template_table = inst.load_template(sci_template_file)
    # the velocity box: each spectrum's own starting velocity
    props['BOX'] = box_for(inst)
    # ---------------------------------------------------------------------
    # mask of best regions (expected to be clean)
    keep = np.zeros(len(mask_table)).astype(bool)
    # loop around regions and create a mask of the mask_table
    for ccf_region in ccf_regions:
        # get the min and max wavelengths for this region
        wavemin, wavemax = ccf_regions[ccf_region]
        # mask the mask_table
        good = mask_table['ll_mask_s'] > wavemin
        good &= mask_table['ll_mask_s'] < wavemax
        # we are using the FULL mask therefore we keep only local
        # maxima
        good &= mask_table['w_mask'] > 0

        # apply mask to keep
        keep[good] = True
    # if the CCF_CLEAN_BANDS do not overlap any line of this mask (e.g. a
    #   mask covering a narrower wavelength range than usual), fall back to
    #   the full mask rather than feeding an empty table to the CCF below
    if not np.any(keep):
        wmsg = 'No mask lines in CCF_CLEAN_BANDS {0}, using full mask'
        wargs = [list(ccf_regions.keys())]
        log.warning(wmsg.format(*wargs))
        keep = mask_table['w_mask'] > 0
    # mask the mask table
    mask_table = mask_table[keep]
    # ---------------------------------------------------------------------
    # get the wavelength from the template
    wavegrid = np.array(sci_template_table['wavelength'])
    # get the flux from the template
    fluxgrid = np.array(sci_template_table['flux'])
    # fluxgrid = medfilt(fluxgrid, 3)
    # ---------------------------------------------------------------------
    # spline the science temmplate
    good = np.isfinite(fluxgrid)
    # Use k=1 to avoid ringing at edges if 'good' has holes.
    sps = mp.iuv_spline(wavegrid[good], fluxgrid[good], k=1, ext=1)
    # ---------------------------------------------------------------------
    # define the ccf dv grid
    dv = np.arange(rv_min, rv_max + rv_step, rv_step)
    # storage for the ccf
    ccf_vector = np.zeros_like(dv)
    # compute the ccf
    for it in range(len(dv)):
        # shift the mask by dv for this iteration
        pos = mp.doppler_shift(mask_table['ll_mask_s'], -dv[it])
        # calculate the ccf for this iteration
        ccf_vector[it] = mp.nansum(mask_table['depth'] * sps(pos))
    # CCF can be normalized to its median as we have only used
    # features in absorption rather than the 'full'
    ccf_vector /= np.nanmedian(ccf_vector)

    # ---------------------------------------------------------------------
    # construct a guess at the ccf fit: a Gaussian (expo = 2) with a FWHM of
    #   6000 / sqrt(2) = 4243 m/s and ears of 3 (the full profile is then
    #   4.0 km/s wide at half depth), a typical width for a slowly rotating
    #   M dwarf
    coeffs = [dv[np.argmin(ccf_vector)], 6000 / np.sqrt(2),
              1 - np.nanmin(ccf_vector), 3, 2]
    lowf = None
    # do this twice for better fit
    for iteration in range(2):
        # get the estimate of the fit
        estimate = mp.gauss_fit_e(dv, *coeffs)
        # find the continuum by subtraing the estimate from the ccf
        lowf = mp.lowpassfilter(ccf_vector - estimate,
                                int(rv_filter_size / rv_step))
        # try to compute curve fit
        try:
            # we were idiots, the lowf should be subtracted, not divided
            # ... there are days like that.
            coeffs, _ = mp.curve_fit(mp.gauss_fit_e, dv, ccf_vector - lowf,
                                     p0=coeffs)
        except base_classes.LblCurveFitException as e:
            emsg = 'CurveFit exception in rough CCF'
            emsg += '\n\tIteration = {0}'.format(iteration)
            emsg += '\n\tP0 = {0}'.format(e.p0)
            emsg += '\n\tFunction = {0}'.format(func_name)
            emsg += '\n\tError: {0}'.format(e.error)
            raise LblException(emsg)
    # ---------------------------------------------------------------------
    # work out rms
    gfit = mp.gauss_fit_e(dv, *coeffs)
    rms = mp.estimate_sigma(ccf_vector - lowf - gfit)
    # ---------------------------------------------------------------------
    # print out values
    msg = 'Rough CCF fit:'
    msg += '\n\tVsys = {0:.4f}'.format(coeffs[0])
    msg += '\n\tFWHM = {0:.4f}'.format(coeffs[1])
    msg += '\n\tCONTRAST = {0:.4f}'.format(coeffs[2])
    msg += '\n\tSNR = {0:.4f}'.format(coeffs[2] / rms)
    msg += '\n\tEARS = {0:.4f}'.format(coeffs[3])
    msg += '\n\tEXPO = {0:.4f}'.format(coeffs[4])
    # ---------------------------------------------------------------------
    # add values to props (FWHM: of the main component of the fit, in m/s)
    props['VSYS'] = coeffs[0]
    props['FWHM'] = coeffs[1]
    props['CONTRAST'] = coeffs[2]
    props['SNR'] = coeffs[2] / rms
    props['EARS'] = coeffs[3]
    props['EXPO'] = coeffs[4]
    # ---------------------------------------------------------------------
    # plot of the CCF and its residual
    plot.compute_plot_sysvel(inst, dv, ccf_vector - lowf, gfit, props)
    # ---------------------------------------------------------------------
    # return the props
    return props


def get_velocity_step(wave_vector: np.ndarray, rounding: bool = True) -> float:
    """
    Return the velocity step in m/s

    :param wave_vector: np.array, the wave grid
    :param rounding: bool, if True applies rounding (to the nearest 250 m/s)

    :return: float, the grid step in m/s
    """
    # get the gradient of the wave length solution
    # deal with 1D wave vector
    if len(wave_vector.shape) == 1:
        dwave = np.gradient(wave_vector)
    # deal with 2D wave vector
    else:
        dwave = np.gradient(wave_vector, axis=1)
    # get the velocity step [in km/s]
    velostep = mp.nanmedian(dwave / wave_vector) * speed_of_light_ms / 1e3
    # if we are not rounding then we return the full velocity step
    if not rounding:
        # return grid step in m/s
        return velostep * 1000
    # grid step in a convenient fraction of 1 km/s
    grid_step = 1e3 * np.floor(velostep * 2) / 4
    if grid_step == 0:
        grid_step = 250.0
    # return grid step in m/s
    return grid_step


def get_magic_grid(wave0: float, wave1: float, dv_grid: float = 500):
    """
    magic grid is a standard way of representing a wavelength vector it is set
    so that each element is exactly dv_grid step in velocity. If you shift
    your velocity, then you have a simple translation of this vector.

    :param wave0: float, first wavelength element
    :param wave1: float, second wavelength element
    :param dv_grid: float, grid size in m/s
    :return:
    """
    # default for the function is 500 m/s
    # the arithmetic is a but confusing here, you first find how many
    # elements you have on your grid, then pass it to an exponential
    # the first element is exactely wave0, the last element is NOT
    # exactly wave1, but is very close and is set to get your exact
    # step in velocity
    # get the length of the magic vector
    logwaveratio = np.log(wave1 / wave0)
    len_magic = int(np.floor(logwaveratio * speed_of_light_ms / dv_grid))
    wave1 = np.exp(len_magic * dv_grid / speed_of_light_ms) * wave0
    # redefining wave1 to have a round number of velocity bins
    logwaveratio = np.log(wave1 / wave0)

    # get the positions for "magic length"
    plen_magic = np.arange(len_magic)
    # define the magic grid to use in ccf
    magic_grid = np.exp((plen_magic / len_magic) * logwaveratio) * wave0
    # return the magic grid
    return magic_grid


def rough_ccf_rv(inst: InstrumentsType, wavegrid: np.ndarray,
                 sci_data: np.ndarray, wave_mask: np.ndarray,
                 weight_line: np.ndarray, kind: str) -> Tuple[float, float]:
    """
    Perform a rough CCF calculation of the science data

    :param inst: Instrument instance
    :param wavegrid: wave grid (shape shape as sci_data)
    :param sci_data: spectrum
    :param wave_mask: list of wavelength centers of mask lines
    :param weight_line: list of weights for each mask line
    :param kind: the kind of file we are doing the ccf on (for logging)

    :return: tuple, 1. systemic velocity estimate, 2. ccf ewidth
    """
    func_name = __NAME__ + '.rough_ccf_rv()'
    # -------------------------------------------------------------------------
    # get parameters
    rv_min = inst.params['ROUGH_CCF_MIN_RV']
    rv_max = inst.params['ROUGH_CCF_MAX_RV']
    rv_ewid_guess = inst.params['ROUGH_CCF_EWIDTH_GUESS']
    # -------------------------------------------------------------------------
    # if we have a 2D array make it 1D (but ignore overlapping regions)
    if wavegrid.shape[0] > 1:
        # 2D mask for making 2D --> 1D
        mask = np.ones_like(wavegrid, dtype=bool)
        # only include wavelengths for this order that don't overlap with
        #   the previous order
        for order_num in range(1, wavegrid.shape[0]):
            # elements where wavegrid doesn't overlap with previous
            porder = wavegrid[order_num] > wavegrid[order_num - 1, ::-1]
            # add to mask
            mask[order_num] &= porder
        # only include wavelengths for this order that don't overlap with the
        #   next order
        for order_num in range(0, wavegrid.shape[0] - 1):
            # elements where wavegrid doesn't overlap with next order
            norder = wavegrid[order_num] < wavegrid[order_num + 1, ::-1]
            # add to mask
            mask[order_num] &= norder
        # make sure no NaNs present, and no zeros: a model is 0 where its
        #   template has no data (its spline's outside), and those zeros
        #   are a gap, not a spectrum (the gaps are left out below)
        mask &= np.isfinite(sci_data) & (sci_data != 0)
        # make the sci_data and wave grid are 1d
        wavegrid2 = wavegrid[mask]
        sci_data2 = sci_data[mask]
    # else we have a 1D array so just need to make sure no NaNs present
    else:
        # make sure no NaNs present, and no zeros (as above)
        mask = np.isfinite(sci_data) & (sci_data != 0)
        # apply mask to wavegrid and sci data
        wavegrid2 = wavegrid[mask]
        sci_data2 = sci_data[mask]
    # set the data below zero to NaNs
    sci_data2[sci_data2 < 0] = np.nan
    # set the data above 5 sigma to NaNs
    sci_data2[sci_data2 > 5 * np.nanmedian(sci_data2)] = np.nan

    # -------------------------------------------------------------------------
    # Make a magic grid to use in the CCF
    # -------------------------------------------------------------------------
    # spline the science data
    spline_sp = mp.iuv_spline(wavegrid2, sci_data2, k=1, ext=1)
    # min wavelength in domain
    wave0 = float(np.nanmin(wavegrid2))
    # maxwavelength in domain
    wave1 = float(np.nanmax(wavegrid2))
    # velocity step in m/s
    # med_rv = np.nanmedian(wavegrid2 / np.gradient(wavegrid2))
    # rv_step = speed_of_light_ms / med_rv
    # work out a valid velocity step in m/s
    grid_step = get_velocity_step(wavegrid2)
    # get the magic wave grid
    magic_grid = get_magic_grid(wave0, wave1, dv_grid=grid_step)
    # spline the magic grid
    magic_spline = spline_sp(magic_grid)
    # define a spline across the magic grid
    index_spline = mp.iuv_spline(magic_grid, np.arange(len(magic_grid)))
    # we find the position along the magic grid for the CCF lines
    index_mask = np.array(index_spline(wave_mask) + 0.5, dtype=int)

    # -------------------------------------------------------------------------
    # perform the CCF
    # -------------------------------------------------------------------------
    # define the steps from min to max (in rv steps) - in pixels
    istep = np.arange(int(rv_min / grid_step), int(rv_max / grid_step))
    # define the dv grid from the initial steps in pixels * rv step
    dvgrid = istep * grid_step
    # set up the CCF vector for all rv elements
    ccf_vector = np.zeros(len(istep))
    # define a mask that only keeps certain index values
    keep_line = index_mask > (rv_max / grid_step) + 2
    keep_line &= index_mask < len(magic_spline) - (rv_max / grid_step) - 2
    # GAPS IN THE DATA: the spline runs straight across them, and a line
    #   that slides into one during the scan adds a step to the CCF. A
    #   template made of spectra that PCA2D masked where its fit had no
    #   weight (e.g. no data in the blue for a faint red star in the
    #   visible) can give a model CCF whose minimum sits on the scan's
    #   edge, hundreds of km/s away: every line window is then placed that
    #   far from its line, the errors grow several times and files do not
    #   converge. Only the lines that stay on data over the whole scan are
    #   kept; a hole of a few samples (a masked column) is not a gap.
    gap_steps = inst.params.get('ROUGH_CCF_GAP_STEPS', 20)
    wsort = np.sort(wavegrid2)
    if len(wsort) > 1 and np.sum(keep_line) > 0:
        nxt = np.clip(np.searchsorted(wsort, magic_grid), 1, len(wsort) - 1)
        span = (wsort[nxt] - wsort[nxt - 1]) / wsort[nxt - 1]
        off_data = span * speed_of_light_ms > gap_steps * grid_step
        # off data anywhere a line visits during the scan: from
        #   index - max(istep) to index - min(istep)
        off_cum = np.concatenate([[0], np.cumsum(off_data)])
        lo = np.clip(index_mask - istep.max(), 0, len(off_data) - 1)
        hi = np.clip(index_mask - istep.min(), 0, len(off_data) - 1)
        on_data = (off_cum[hi + 1] - off_cum[lo]) == 0
        # the gaps matter only when they leave lines to the CCF: a spectrum
        #   without any keeps its lines as they were
        if np.sum(keep_line & on_data) >= 0.1 * np.sum(keep_line):
            dropped = int(np.sum(keep_line & ~on_data))
            if dropped:
                msg = '\t\tCCF ({0}): {1} of {2} lines left out, near gaps'
                log.general(msg.format(kind, dropped, int(np.sum(keep_line))))
            keep_line &= on_data
    # only keep the indices and weights within the keep line mask
    index_mask = index_mask[keep_line]
    weight_line = weight_line[keep_line]
    # now loop around the dv elements
    for dv_element in range(len(istep)):
        # get the ccf for each index (and multiply by weight of the line
        ccf_indices = magic_spline[index_mask - istep[dv_element]] * weight_line
        # ccf vector at this dv element is the sum of these ccf values
        ccf_vector[dv_element] = mp.nansum(ccf_indices)

    # high-pass the CCF just to be really sure that we are finding a true CCF
    # peak and not a spurious excursion in the low-frequencies
    # high-pass of CCF expressed in pixels, not km/s
    ccf_hp_scale = inst.params['COMPUTE_CCF_HP_SCALE']
    ccf_hp_width_pix = int(ccf_hp_scale / (grid_step / 1000))
    ccf_vector -= mp.lowpassfilter(ccf_vector, ccf_hp_width_pix)

    # -------------------------------------------------------------------------
    # fit the CCF
    # -------------------------------------------------------------------------
    # get the position of the maximum CCF
    ccfmin = np.argmin(ccf_vector)
    # guess the amplitude (minus the dc level)
    ccf_dc = mp.nanmedian(ccf_vector)
    ccf_amp = ccf_vector[ccfmin] - ccf_dc
    # construct a guess of a guassian fit to the CCF
    #    guess[0]: float, the mean position
    #    guess[1]: float, the ewidth
    #    guess[2]: float, the amplitude
    #    guess[3]: float, the dc level
    #    guess[4]: float, the float (x-x0) * slope
    guess = [dvgrid[ccfmin], rv_ewid_guess, ccf_amp, ccf_dc, 0.0]
    # set specific func name for curve fit errors
    sfuncname = '{0}.KIND={1}'.format(func_name, kind)
    # push into curve fit
    gcoeffs, pcov = mp.curve_fit(mp.gauss_fit_s, dvgrid, ccf_vector, p0=guess,
                                 funcname=sfuncname)
    # record the systemic velocity and the FWHM
    systemic_velocity = gcoeffs[0]
    ccf_ewidth = abs(gcoeffs[1])
    # a peak on the scan's edge is no peak: said, as everything after it
    #   (the model velocity places every line window) would be wrong
    if abs(systemic_velocity) > 0.95 * max(abs(rv_min), abs(rv_max)):
        wmsg = ('CCF ({0}) peaks at {1:.0f} m/s, on the edge of its scan '
                '({2:.0f} to {3:.0f} m/s): not a velocity')
        log.warning(wmsg.format(kind, -systemic_velocity, rv_min, rv_max))
    # fit ccf
    ccf_fit = mp.gauss_fit_s(dvgrid, *gcoeffs)
    # log ccf velocity
    msg = '\t\tCCF velocity ({0}) = {1:.2f} m/s'
    margs = [kind, -systemic_velocity]
    log.general(msg.format(*margs))
    msg = '\t\tCCF FWHM ({0}) = {1:.1f} m/s'
    margs = [kind, mp.fwhm_value() * ccf_ewidth]
    log.general(msg.format(*margs))
    msg = '\t\tCCF contrast = {0:.2f}'
    margs = [gcoeffs[2]]
    log.general(msg.format(*margs))

    ccf_snr = -gcoeffs[2] / mp.estimate_sigma(ccf_vector)
    msg = '\t\tCCF SNR = {0:.2f}'
    margs = [ccf_snr]
    log.general(msg.format(*margs))
    # -------------------------------------------------------------------------
    # debug plot
    # -------------------------------------------------------------------------
    plot.compute_plot_ccf(inst, dvgrid, ccf_vector, ccf_fit, gcoeffs)
    # -------------------------------------------------------------------------
    # CCF SNR is too low for this to valid - raise an exception
    if ccf_snr < inst.params['CCF_SNR_MIN']:
        emsg = 'CCF SNR must be > {0:.2f}, it is {1:.2f}'
        eargs = [inst.params['CCF_SNR_MIN'], ccf_snr]
        raise LblLowCCFSNR(emsg.format(*eargs))
    # -------------------------------------------------------------------------
    # return the systemic velocity and the ewidth
    return systemic_velocity, ccf_ewidth


def get_scaling_ratio(spectrum1: np.ndarray,
                      spectrum2: np.ndarray) -> float:
    """
    Get the scaling ratio that minimizes least-square between two spectra
    with a

    :param spectrum1: np.ndarray, the first spectrum
    :param spectrum2: np.ndarray, the second spectrum

    :return: float, the scaling ratio between spectrum 1 and 2
    """
    # calculate the spectra squared (used a few times)
    spectrum1_2 = spectrum1 ** 2
    spectrum2_2 = spectrum2 ** 2

    # find good values (non NaN)
    good = np.isfinite(spectrum1) & np.isfinite(spectrum2)

    with warnings.catch_warnings(record=True) as _:
        # do not include points 5 sigma away from spectrum 1
        good &= np.abs(spectrum1) < mp.estimate_sigma(spectrum1) * 5
        # do not include points 5 sigma away from spectrum 2
        good &= np.abs(spectrum2) < mp.estimate_sigma(spectrum2) * 5

    # There may be no valid pixel in the order, if that's the case, we set
    # the amplitude to NaN
    if np.sum(good) == 0:
        return np.nan
    # first estimate of amplitude sqrt(ratio of squares)
    ratio = mp.nansum(spectrum1_2[good]) / mp.nansum(spectrum2_2[good])
    amp = np.sqrt(ratio)
    # loop around iteratively
    for iteration in range(5):
        # get residuals between spectrum 1 and spectrum 2 * amplitude
        residuals = spectrum1 - (amp * spectrum2)
        # get the sigma of the residuals
        sigma_res = mp.estimate_sigma(residuals)
        # re-calculate good mask
        good = np.isfinite(spectrum1) & np.isfinite(spectrum2)
        with warnings.catch_warnings(record=True) as _:
            good &= np.abs(residuals / sigma_res) < 3
        # calculate amp scale
        part1 = mp.nansum(residuals[good] * spectrum2[good])
        part2 = mp.nansum(spectrum1_2[good])
        part3 = mp.nansum(spectrum2_2[good])
        scale = part1 / np.sqrt(part2 * part3)
        # ratio this off the amplitude
        amp = amp / (1 - scale)
    # return the scaling ratio (amp)
    return amp


def estimate_noise_model(spectrum: np.ndarray, wavegrid: np.ndarray,
                         model: np.ndarray,
                         noise_sampling_width: float,
                         npoints_orders: Optional[List[int]] = None,
                         nstep: int = 4) -> np.ndarray:
    """
    Estimate the noise on spectrum given the model

    :param spectrum: np.ndarray, the spectrum
    :param wavegrid: np.ndarray, the wave grid for the spectrum
    :param model: np.ndarray, the model
    :param noise_sampling_width: float, the width of the window used to sample
                                   the noise.
    :param npoints_orders: optional, the number of points of the sliding
                           window for each order (get_velo_scale of each
                           order of wavegrid), if already known
    :param nstep: int, number of windows per window width (the windows
                  are npoints // nstep apart; 4 by default)

    :return: np.ndarray, the rms vector for this spectrum give the model
    """
    # storage for output rms
    rms = np.zeros_like(spectrum)
    # loop around each order and estimate noise model
    for order_num in range(spectrum.shape[0]):
        # get the wavelength for this order
        waveord = wavegrid[order_num]
        # deal with all-nan waveord
        if np.sum(np.isfinite(waveord)) < 5:
            rms[order_num] = np.full(model.shape[1], fill_value=np.nan)
            continue
        # calculate the number of points for the sliding error rms
        if npoints_orders is None:
            npoints = get_velo_scale(waveord, noise_sampling_width)
        else:
            npoints = npoints_orders[order_num]
        # get the residuals between science and model
        residuals = spectrum[order_num] - model[order_num]
        # robust sigma in boxes of npoints pixels, every npoints // nstep
        #   pixels (box centers = indices). Boxes with <= 50% valid points
        #   (compared to npoints, also at the edges) and zero sigmas are
        #   NaN.
        indices, sigma = fastmath.noise_model_windows(
            np.ascontiguousarray(residuals, dtype=float), int(npoints),
            ESTIMATE_SIGMA_Q_HI, ESTIMATE_SIGMA_Q_LO, int(nstep))
        # mask all NaN values
        good = np.isfinite(sigma)
        # if we have enough points calculate the rms
        if np.sum(good) > 2:
            # get the spline across all indices
            rms_values = mp.iuv_spline_eval(indices[good], sigma[good],
                                            np.arange(model.shape[1]),
                                            k=1, ext=1)
            # apply the spline to the model positions
            rms[order_num] = rms_values
        # else we don't have a noise model
        else:
            # we fill the rms with NaNs for each pixel
            rms[order_num] = np.full(model.shape[1], fill_value=np.nan)
    rms[rms == 0] = np.nan
    # return rms
    return rms


def _spline_group(splines: Dict[str, Any], key: str,
                  members: List[Any]) -> mp.SplineGroup:
    """
    The spline group splines[key] (made by spline_template), or a new group
    of the member splines if the dictionary does not have it
    """
    if key in splines:
        return splines[key]
    return mp.SplineGroup(members)


def _native(array: np.ndarray) -> np.ndarray:
    """
    Native byte order version of an array (same dtype precision, same
    values); FITS data are big-endian. No copy if already native.
    """
    array = np.asarray(array)
    return np.ascontiguousarray(array,
                                dtype=array.dtype.newbyteorder('='))


def _f64(array: np.ndarray) -> np.ndarray:
    """
    Native-endian, C-contiguous float64 version of an array (FITS data are
    big-endian, which numba does not take). No copy if already the case.
    """
    return np.ascontiguousarray(array, dtype=np.float64)


def bouchy_equation_line(vector: np.ndarray, diff_vector: np.ndarray,
                         mean_rms: float |np.ndarray) -> Tuple[float, float]:
    """
    Apply the Bouchy 2001 equation to a vector for the diff

    :param vector: np.ndarray, the vector
    :param diff_vector: np.ndarray, the difference between model and vector
                             i.e. diff = (vector - model) * weights
    :param mean_rms: np.ndarray, the mean rms for this line

    :return: tuple, 1. float, the Bouchy line value, 2. float, the rms of the
             Bouchy line value
    """
    with warnings.catch_warnings(record=True) as _:
        # work out the rms
        rms_pix = mean_rms / vector
        # work out the RV error
        rms_value = 1 / np.sqrt(np.sum(1 / rms_pix ** 2))
        # feed the line
        # nansum can break here - subtle: must be a sum
        #   nansum --> 0 / 0  [breaks]   sum --> nan / nan [works]
        value = np.sum(diff_vector * vector) / np.sum(vector ** 2)
    # return the value and rms of the value
    return value, rms_value


def compute_rv(inst: InstrumentsType, sci_iteration: int,
               sci_data: np.ndarray, sci_hdr: io.LBLHeader,
               splines: Dict[str, Any], ref_table: Dict[str, Any],
               blaze: np.ndarray, systemic_props: Dict[str, Any],
               systemic_all: np.ndarray,
               mjdate_all: np.ndarray, model_velocity: float = np.inf,
               science_file: str = '', mask_file: str = ''
               ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Compute the RV using a line-by-line analysis

    :param inst: Instrument instance
    :param sci_iteration: int, the science files iteration number
    :param sci_data: np.ndarray, the science data
    :param sci_hdr: io.LBLHeader, the science header
    :param splines: Dict, the dictionary of template splines
    :param ref_table: Dict, the reference table
    :param blaze: np.ndarray, the blaze to correct the science data
    :param systemic_props: dictionary containing the systemic velocity
                           properties (calculated from the science template)
    :param systemic_all: np.ndarray, the systemic velocity for all science files
    :param mjdate_all: np.ndarray, the mid exposure time in mjd for all
                       science files (filled in function for this iteration)
    :param model_velocity: float, inf if not set but if set doesn't recalculate
                           model velocity
    :param science_file: str, the science file name (required for some
                         instruments)
    :param mask_file: str, the mask file name (required for science data types)

    :return: tuple, 1. the reference table dict, 2. the output dictionary
    """
    # -------------------------------------------------------------------------
    # get parameters from inst.params
    # -------------------------------------------------------------------------
    # get the noise model switch
    use_noise_model = inst.params['USE_NOISE_MODEL']
    # the high-pass width in m/s: the parameter HP_WIDTH (km/s) is only
    #   what the header says when no order has 3 lines (see below)
    hp_width = inst.params['HP_WIDTH'] * 1000
    # get the object science name
    # object_science = inst.params['OBJECT_SCIENCE']
    # get the mid exposure header key
    mid_exp_time_key = inst.params['KW_MID_EXP_TIME']
    # get the number of iterations to do to compute the rv
    compute_rv_n_iters = inst.params['COMPUTE_RV_N_ITERATIONS']
    # get plot order
    model_plot_orders = inst.params['COMPUTE_MODEL_PLOT_ORDERS']
    # get the minimum line width (in pixels) to consider line valid
    min_line_width = inst.params['COMPUTE_LINE_MIN_PIX_WIDTH']
    # get the threshold in sigma on nsig (dv / dvrms) to keep valid
    nsig_threshold = inst.params['COMPUTE_LINE_NSIG_THRES']
    # define the fraction of the bulk error the rv mean must be above
    #    for compute rv to have converged
    converge_thres = inst.params['COMPUTE_RV_BULK_ERROR_CONVERGENCE']
    # define the maximum number of iterations deemed to lead to a good RV
    max_good_num_iters = inst.params['COMPUTE_RV_MAX_N_GOOD_ITERS']
    # define the number of sigma to clip based on the rms away from the model
    #   (sigma clips science data)
    rms_sigclip_thres = inst.params['COMPUTE_RMS_SIGCLIP_THRES']
    # get readout noise
    readout_noise = inst.params['READ_OUT_NOISE']
    # flag that we have residual projection tables
    resproj_flag = isinstance(inst.params['RESPROJ_TABLES'], dict)
    # get the size of running window sample = noise
    noise_sampling_width = inst.params['NOISE_SAMPLING_WIDTH']
    # -------------------------------------------------------------------------
    # deal with max number of iterations higher than computer_rv_n_iters
    if max_good_num_iters > compute_rv_n_iters:
        emsg = ('Max number of good iterations '
                '(COMPUTE_RV_MAX_N_GOOD_ITERS={0}) is greater than the '
                'total number of iterations (COMPUTER_RV_N_ITERATIONS={1})')
        eargs = [max_good_num_iters, compute_rv_n_iters]
        raise LblException(emsg.format(*eargs))
    # -------------------------------------------------------------------------
    # deal with noise model
    if not use_noise_model:
        # TODO: get a noise model
        # rms = get_noise_model(science_files)
        rms = np.zeros_like(sci_data)
    else:
        rms = np.sqrt(np.abs(sci_data) + readout_noise ** 2)
    # -------------------------------------------------------------------------
    # work on a native byte order copy of the science data (FITS data are
    #   big-endian): same values, no conversion in every operation below
    sci_data = _native(sci_data)
    # copy science data
    sci_data0 = np.array(sci_data)
    # get the mid exposure time in MJD
    mjdate = sci_hdr.get_hkey(mid_exp_time_key, dtype=float)
    # -------------------------------------------------------------------------
    # get the wave grid for this science data
    # -------------------------------------------------------------------------
    # instrument specific wave solution --> use instrument method
    wavegrid = inst.get_wave_solution(data=sci_data, header=sci_hdr,
                                      science_filename=science_file)
    wavegrid = _native(wavegrid)
    # window size of the noise model in each order (depends on wavegrid only)
    noise_npoints = []
    for order_num in range(wavegrid.shape[0]):
        if np.sum(np.isfinite(wavegrid[order_num])) < 5:
            noise_npoints.append(None)
        else:
            noise_npoints.append(get_velo_scale(wavegrid[order_num],
                                                noise_sampling_width))
    # loop around orders
    # for order_num in range(sci_data.shape[0]):
    #    # work out the velocity scale
    #    width = get_velo_scale(wavegrid[order_num], hp_width)
    #    # we high-pass on a scale of ~101 pixels in the e2ds
    #    sci_data[order_num] -= mp.lowpassfilter(sci_data[order_num],
    #                                            width=width)
    # -------------------------------------------------------------------------
    # get BERV
    # -------------------------------------------------------------------------
    # instrument specific berv --> use instrument method
    berv = inst.get_berv(sci_hdr)
    inst.params['BERV'] = berv

    width = np.zeros(sci_data.shape[0], dtype=int)
    for order_num in range(sci_data.shape[0]):
        # within each order, we determine the median width of lines and
        # we define the filtering size as 5x that value (the HP_WIDTH
        # parameter is not used). We don't expect that derivatives of lines
        # have a significant impact on that scale length. hp_width ends as
        # the value of the last order with 3 lines or more
        lines_in_order = np.where((ref_table['ORDER'] == order_num))[0]

        if len(lines_in_order) < 3:
            # this order is bad if you have less than 3 lines
            continue
        starts = ref_table['WAVE_END'][lines_in_order]
        ends = ref_table['WAVE_START'][lines_in_order]

        med_line_width = np.nanmedian(starts / ends - 1) * speed_of_light_ms
        hp_width = 5 * med_line_width
        width[order_num] = get_velo_scale(wavegrid[order_num], hp_width)

    # -------------------------------------------------------------------------
    # Systemic velocity estimate
    # -------------------------------------------------------------------------
    if inst.params['DATA_TYPE'] == 'SCIENCE':
        # the velocity estimate from the velocity box (each spectrum's own,
        #   whatever template it is measured against), else from the
        #   template (if possible)
        boxed = box_estimate(systemic_props, science_file)
        if boxed is not None:
            # the box holds LBL's velocity (berv - sys_rv less the model's
            #   velocity, as written below): its inverse, the model's
            #   velocity once known (the second file on; within about 100
            #   m/s on the first)
            vtot = boxed[0] + (model_velocity if np.isfinite(model_velocity)
                               else 0.0)
            msg = ('\tStarting velocity from the velocity box ({0}): '
                   '{1:.1f} m/s')
            log.general(msg.format(boxed[1], boxed[0]))
        else:
            velo_estimate = get_velo_estimate(systemic_props, mjdate)
            # deal with first estimate of RV / CCF equivalent width
            vtot = velo_estimate + systemic_props['VSYS']
        sys_rv, ccf_fwhm = berv - vtot, systemic_props['FWHM']
        # the CCF e-width (header CCF_EW): the sigma of the Gaussian that
        #   has the FWHM of the template's CCF, in m/s
        ccf_ewidth = ccf_fwhm / mp.fwhm_value()
    else:
        # for FP files
        sys_rv, ccf_ewidth = 0, 0

    # if reset_rv:
    #     # if we are not using calibration file
    #     if inst.params['DATA_TYPE'] == 'SCIENCE':
    #         # calculate the rough CCF RV estimate
    #         mask_table = inst.load_mask(mask_file)
    #         # get the mask parameters`
    #         wave_mask = np.array(mask_table['ll_mask_s'], dtype=float)
    #         ccf_weight = np.array(mask_table['w_mask'], dtype=float)
    #
    #         sys_rv, ewidth = rough_ccf_rv(inst, wavegrid, sci_data,
    #                                       wave_mask, ccf_weight,
    #                                       kind='science')
    #         # if ccf width is not set then set it and log message
    #         if ccf_ewidth is None:
    #             ccf_ewidth = float(ewidth)
    #             # log ccf ewidth
    #             msg = '\t\tCCF e-width = {0:.2f} m/s'
    #             margs = [ccf_ewidth]
    #             log.general(msg.format(*margs))
    #     else:
    #         sys_rv, ccf_ewidth = 0, 0
    # # for FP files
    # else:
    #     # use the systemic velocity from closest date
    #     closest = np.argmin(mjdate - mjdate_all)
    #     # get the closest system rv to this observation
    #     sys_rv = systemic_all[closest] + berv
    #     # log the systemic velocity and the berv
    #     msg = '\tUsing Systemic velocity: {0:.4f} m/s  BERV: {1:.4f} m/s'
    #     margs = [-systemic_all[closest], -berv]
    #     log.general(msg.format(*margs))
    #     # log using the sys_Rv
    #     msg = '\tSystemic rv + berv={0:.4f} m/s from MJD={1}'
    #     margs = [-sys_rv, mjdate_all[closest]]
    #     log.general(msg.format(*margs))

    # -------------------------------------------------------------------------
    # iteration loop
    # -------------------------------------------------------------------------
    # a keep mask - for keep good mask lines
    mask_keep = np.ones_like(ref_table['ORDER'], dtype=bool)
    # lines whose MEANXPIX / MEANBLAZE and RMSRATIO / NPIXLINE / CHI2 values
    #   in ref_table are set by this file (the others keep the values of a
    #   previous file)
    lines_xpix_set = np.zeros(len(ref_table['ORDER']), dtype=bool)
    lines_stats_set = np.zeros(len(ref_table['ORDER']), dtype=bool)
    # line indices in each order and line edges (for the line-by-line loop)
    line_orders = np.asarray(ref_table['ORDER'], dtype=np.int64)
    order_lines = [np.where(line_orders == order_num)[0]
                   for order_num in range(sci_data.shape[0])]
    line_wave_start = _f64(ref_table['WAVE_START'])
    line_wave_end = _f64(ref_table['WAVE_END'])
    # store number of iterations required to converge
    num_to_converge = 0
    # set up models to spline onto
    model = np.zeros_like(sci_data)
    model0 = np.zeros_like(sci_data)
    dmodel = np.zeros_like(sci_data)
    d2model = np.zeros_like(sci_data)
    d3model = np.zeros_like(sci_data)

    # deal with the projection models
    proj_model = dict()
    # only need to fill this if we have residual projection tables
    if resproj_flag:
        # loop around residual projection tables
        for key in inst.params['RESPROJ_TABLES']:
            # each projection model has a model, proj and sproj
            #  we fill them with empty arrays to start with
            proj_model[key] = dict()
            wave_len = len(ref_table['WAVE_START'])
            proj_model[key]['model'] = np.zeros_like(sci_data)
            proj_model[key]['proj'] = np.full(wave_len, np.nan)
            proj_model[key]['sproj'] = np.full(wave_len, np.nan)

    # correction of the model from the low-passed ratio of science to model
    ratio = np.zeros_like(sci_data)
    b_ratio = np.zeros_like(sci_data)
    norm = np.zeros_like(sci_data)
    # get the splines out of the spline dictionary
    if 'spline_odd' not in splines:
        spline = splines['spline'], splines['spline']
        dspline = splines['dspline'], splines['dspline']
        d2spline = splines['d2spline'], splines['d2spline']
        d3spline = splines['d3spline'], splines['d3spline']
        spline_mask = [splines['spline_mask'], splines['spline_mask']]
        log.general('\tThe template has no left/right asymetry')
    else:
        spline = splines['spline_odd'], splines['spline_even']
        dspline = splines['dspline_odd'], splines['dspline_even']
        d2spline = splines['d2spline_odd'], splines['d2spline_even']
        d3spline = splines['d3spline_odd'], splines['d3spline_even']
        spline_mask = [splines['spline_mask_odd'], splines['spline_mask_even']]
        log.general('\tThe template has left/right asymetry handled '
                    'with odd/even splines')
    # the same splines grouped for a joint evaluation (template and its
    #   derivatives share their knots): same values as calling them
    tgroup = (_spline_group(splines, 'group_odd', [spline[0], dspline[0],
                                                   d2spline[0], d3spline[0]]),
              _spline_group(splines, 'group_even', [spline[1], dspline[1],
                                                    d2spline[1], d3spline[1]]))
    if 'spline_odd' not in splines:
        tgroup = (_spline_group(splines, 'group', [spline[0], dspline[0],
                                                   d2spline[0], d3spline[0]]),) * 2
    mgroup = (_spline_group(splines, 'group_spline_mask_odd', [spline_mask[0]]),
              _spline_group(splines, 'group_spline_mask_even', [spline_mask[1]]))
    if 'spline_odd' not in splines:
        mgroup = (_spline_group(splines, 'group_spline_mask',
                                [spline_mask[0]]),) * 2

    # set up storage for the dv, d2v, d3v and corresponding rms values
    #    fill with NaNs
    dv = np.full(len(ref_table['WAVE_START']), np.nan)
    d0v = np.full(len(ref_table['WAVE_START']), np.nan)
    d2v = np.full(len(ref_table['WAVE_START']), np.nan)
    d3v = np.full(len(ref_table['WAVE_START']), np.nan)
    sdv = np.full(len(ref_table['WAVE_START']), np.nan)
    sd0v = np.full(len(ref_table['WAVE_START']), np.nan)
    sd2v = np.full(len(ref_table['WAVE_START']), np.nan)
    sd3v = np.full(len(ref_table['WAVE_START']), np.nan)
    # keep track of the fraction of each line that is valid
    frac_line_valid = np.zeros(len(ref_table['WAVE_START']))

    # stoarge for final rv values
    rv_final = np.full(len(ref_table['WAVE_START']), np.nan)
    # storage for plotting
    plot_dict = dict()
    # get zero time
    zero_time = Time.now()
    # storage of rmsratio
    stddev_nsig = np.nan
    # once we reached the threshold for convergenve, we flip this flag for
    # one last iteration
    flag_last_iter = False
    # starting values for condition on the last_iteration = True/False
    rv_mean = np.inf
    bulk_error = 1.0
    # the messages of the current iteration: only the last iteration's are
    #   printed, after the loop, the others scroll past too fast to be read
    iter_msgs = []
    # loop around iterations
    for iteration in range(compute_rv_n_iters):
        # log iteration
        iter_msgs = ['\t' + '-' * 50]
        iter_msgs += ['\tIteration {0}'.format(iteration + 1)]
        iter_msgs += ['\t' + '-' * 50]
        # add to the number of iterations used to converge
        num_to_converge += 1
        # get start time
        start_time = Time.now()
        # ---------------------------------------------------------------------
        # update model, dmodel, d2model, d3model
        # ---------------------------------------------------------------------
        # get model offset
        if np.isfinite(model_velocity):
            model_offset = float(model_velocity)
        else:
            model_offset = 0
        # the shift of the model in this iteration (the activity lines are
        #   measured in its frame)
        model_shift = -sys_rv - model_offset
        # loop around each order and update model, dmodel, d2model, d3model
        for order_num in range(sci_data.shape[0]):
            # flag whether an order is even or odd
            is_even = (order_num % 2) == 0
            # flags orders that have <3 lines
            # do not spend time on this order computing anything
            if width[order_num] == 0:
                continue
            # doppler shifted wave grid for this order
            wave_ord = mp.doppler_shift(wavegrid[order_num], model_shift)
            # get the blaze for this order
            blaze_ord = blaze[order_num]
            # template spline and derivatives at these wavelengths (d2 and
            #   d3 only needed on the last iteration)
            nspl = 4 if flag_last_iter else 2
            tvals = tgroup[is_even](wave_ord, nspl)
            # get the low-frequency component out
            model_mask = np.ones_like(model[order_num])
            # add the spline mask values to model_mask (spline mask is 0 or 1)
            smask = mgroup[is_even](wave_ord)[0] < 0.99
            # set spline mask splined values to NaN
            model_mask[smask] = np.nan
            # RV shift the spline and correct for blaze and add model mask
            ord_model = tvals[0] * blaze_ord * model_mask
            # push into mask
            model[order_num] = ord_model
            # we are so close in RV with RV_mean<10*sigma that there is no need
            # to do the low-pass filtering again
            if iteration == 0:
                do_hp = True
                # nsig_rv_mean = np.inf
            else:
                nsig_rv_mean = np.abs(rv_mean) / bulk_error
                if nsig_rv_mean > 10:
                    do_hp = True  # too far from 0, do the high-pass filtering
                else:
                    do_hp = False

            if do_hp:
                part1 = sci_data[order_num]
                part2 = model[order_num]
                part2[part2 == 0] = np.nan
                # low pass filter
                with warnings.catch_warnings(record=True):
                    ratio_full = part1 / part2
                    lp_wid = int(width[order_num])
                    ratio[order_num] = mp.lowpassfilter(ratio_full, lp_wid, k=3)
                if order_num == 0:
                    iter_msgs += ['\t\tLow-pass match of model to science '
                                  'ratio']

            model[order_num] *= ratio[order_num]

            # if this is the first iteration update model0
            if iteration == 0:
                # the local pseudo-continuum of the unblazed template (norm,
                #   read by the residual projections): its upper envelope,
                #   the 95th percentile in boxes of a quarter of the order
                model0[order_num] = tvals[0]
                model0[order_num][model0[order_num] == 0] = np.nan
                cont_wid = model0.shape[1] // 4
                norm[order_num] = mp.upper_envelope(model0[order_num],
                                                    cont_wid)

                # spline the original template and apply blaze
                model0[order_num] *= blaze_ord
                # get the good values for the median
                valid = np.isfinite(model0[order_num])
                valid &= np.isfinite(sci_data[order_num])

                # normalize by the median
                with warnings.catch_warnings(record=True):
                    # get the sci data nad model for this order and valid points
                    rpart1 = sci_data0[order_num][valid]
                    rpart2 = model0[order_num][valid]
                    # science to model ratio
                    ratio_sci = mp.nanmedian(rpart1 / rpart2)
                    model0[order_num] = model0[order_num] * ratio_sci
            # -----------------------------------------------------------------
            # update the other splines
            # track ratio if relevant
            b_ratio[order_num] = blaze_ord * ratio[order_num]
            dmodel[order_num] = tvals[1] * b_ratio[order_num]
            # only do the d2 and d3 stuff if on last iteration
            if flag_last_iter:
                d2model_ord = tvals[2] * b_ratio[order_num]
                d3model_ord = tvals[3] * b_ratio[order_num]
                d2model[order_num] = d2model_ord
                d3model[order_num] = d3model_ord
                # deal with residual projection tables if required
                if resproj_flag:
                    # loop around residual project tables
                    for key in inst.params['RESPROJ_TABLES']:
                        # calculate spline
                        # To keep the physical units of the gradient files
                        # (computed on pseudo-continuum normalised spectra),
                        # we need to multiply by the local continuum level
                        rp_spline = _spline_group(
                            splines, 'group_' + key, [splines[key]])(
                            wave_ord)[0]  # * b_ratio[order_num] / norm[order_num]
                        # The models are always expressed in terms of the
                        # original spectrum
                        # rblaze = np.nanmedian(sci_data0[order_num] / blaze_ord)
                        # rp_spline *= (blaze_ord * rblaze)
                        # add to projection model
                        proj_model[key]['model'][order_num] = rp_spline

        # ---------------------------------------------------------------------
        # estimate rms
        # ---------------------------------------------------------------------
        # if we are not using a noise model - estimate the noise
        if not use_noise_model:
            # the noise and the sigma clip of this pass, from the science
            #   data as read (sci_data0) against the current model: a pixel
            #   clipped while the model was still away from the spectrum (the
            #   flanks of deep lines, for a start off in velocity) comes back
            #   once the model has reached it
            rms = estimate_noise_model(sci_data0, wavegrid, model,
                                       noise_sampling_width,
                                       npoints_orders=noise_npoints,
                                       nstep=inst.params['NOISE_SAMPLING_NSTEP'])
            # work out the number of sigma away from the model
            nsig = (sci_data0 - model) / rms
            # mask for nsigma
            with warnings.catch_warnings(record=True) as _:
                sigmask = np.abs(nsig) > rms_sigclip_thres
            # the science data of this pass: clipped from the original
            sci_data = np.array(sci_data0)
            sci_data[sigmask] = np.nan
        else:
            for order_num in range(sci_data.shape[0]):
                # work out normalised residual
                tmp = (sci_data[order_num] - model[order_num]) / rms[order_num]
                # robust estimate of sigma value
                scale = mp.estimate_sigma(tmp)
                # update the rms based on the sigma scale value
                # TODO keep track of the stats on 'scale' as it should be 1
                # TODO for the photon-noise limited case.
                rms[order_num] *= scale
        # ---------------------------------------------------------------------
        # work out dv line-by-line
        # ---------------------------------------------------------------------
        # get orders
        orders = line_orders
        # the wave grid on which the line windows (in the frame of the mask)
        #   are placed. The model is the template shifted by model_shift,
        #   and the mask sits model_offset (the model velocity) from the
        #   template, so the lines of the model, and of the spectrum it
        #   matches, are at model_shift - model_offset in the frame of the
        #   mask: the windows follow them and the lines are centred
        nwavegrid = mp.doppler_shift(wavegrid, model_shift - model_offset)
        # the wave -> pixel splines of the orders (evaluated at the line
        #   edges below); orders with too few finite points give NaNs
        xpix = np.arange(model.shape[1])
        wave2pix_ok = np.ones(wavegrid.shape[0], dtype=bool)
        for order_num in range(wavegrid.shape[0]):
            # deal with too few finite points in wavegrid
            if np.sum(np.isfinite(nwavegrid[order_num])) < 5:
                emsg = ('Order {0} has too few finite points (<5) in '
                        'wavegrid to spline')
                log.warning(emsg.format(order_num))
                wave2pix_ok[order_num] = False
        # ---------------------------------------------------------------------
        # debug plot dictionary for plotting later
        if iteration == 0:
            plot_dict['WAVEGRID'] = nwavegrid
            plot_dict['MODEL'] = model
            plot_dict['PLOT_ORDERS'] = model_plot_orders
            plot_dict['LINE_ORDERS'] = []
            plot_dict['WW_ORD_LINE'] = []
            plot_dict['SPEC_ORD_LINE'] = []
            plot_dict['MODEL_ORD_LINE'] = []
        # calculate the CCF for the model (if we don't have model_velocity)
        if not np.isfinite(model_velocity):
            mask_table = inst.load_mask(mask_file)
            wave_mask = np.array(mask_table['ll_mask_s'], dtype=float)
            ccf_weight = np.array(mask_table['depth'], dtype=float)
            mask_snr = np.array(mask_table['line_snr'], dtype=float)
            # if SNR of line is less than 3 we don't use it
            ccf_weight[mask_snr < 3] = 0
            # absolute depths cannot be greater than 1
            ccf_weight[abs(ccf_weight) > 1] = 0
            # calculate the rough CCF RV estimate (a model with no data, as
            #   that of a spectrum with none, or one the CCF cannot fit, has
            #   no velocity: the file is skipped)
            if not np.any(np.isfinite(model) & (model != 0)):
                raise LblNoValidLines('The model has no finite non-zero '
                                      'value: no CCF of the model')
            try:
                sys_model_rv, ewidth_model = rough_ccf_rv(inst, wavegrid,
                                                          model, wave_mask,
                                                          ccf_weight,
                                                          kind='model')
            except base_classes.LblCurveFitException as e:
                emsg = 'CCF of the model could not be fitted: {0}'
                raise LblNoValidLines(emsg.format(e.error))

            model_velocity = sys_model_rv - sys_rv
            log.general('\tModel velocity {:.2f} m/s'.format(model_velocity))
            # we don't want to continue this run if we have model_velocity
            continue
        # ---------------------------------------------------------------------
        # loop through all lines
        #   (a numba kernel: see lbl.core.fastmath.line_loop)
        # lines visited in this iteration (lines flagged as bad are skipped
        #   in all but the second iteration)
        if iteration != 1:
            visit = np.array(mask_keep)
        else:
            visit = np.ones(len(orders), dtype=bool)
        # pixel position of the line edges: spline between wavelength and
        #   pixel position of each order (one spline per order)
        x_start_f = np.full(len(orders), np.nan)
        x_end_f = np.full(len(orders), np.nan)
        for order_num in range(len(order_lines)):
            in_order = order_lines[order_num]
            if len(in_order) == 0 or not wave2pix_ok[order_num]:
                continue
            edges = np.concatenate([line_wave_start[in_order],
                                    line_wave_end[in_order]])
            pix_edges = mp.iuv_spline_eval(nwavegrid[order_num], xpix, edges)
            x_start_f[in_order] = pix_edges[:len(in_order)]
            x_end_f[in_order] = pix_edges[len(in_order):]
        # a line with a non-finite edge (an order without a wave solution)
        #   keeps edges at 0, which the kernel rejects as too narrow
        visit &= np.isfinite(x_start_f) & np.isfinite(x_end_f)
        x_start_i = np.zeros(len(orders), dtype=np.int64)
        x_end_i = np.zeros(len(orders), dtype=np.int64)
        x_start_i[visit] = np.floor(x_start_f[visit]).astype(np.int64)
        x_end_i[visit] = np.floor(x_end_f[visit]).astype(np.int64)
        # residual projection models (only used on the last iteration)
        if flag_last_iter and resproj_flag:
            resproj_keys = list(inst.params['RESPROJ_TABLES'].keys())
            proj_models = np.array([proj_model[key]['model']
                                    for key in resproj_keys], dtype=float)
            proj_all = np.array([proj_model[key]['proj']
                                 for key in resproj_keys], dtype=float)
            sproj_all = np.array([proj_model[key]['sproj']
                                  for key in resproj_keys], dtype=float)
        else:
            resproj_keys = []
            proj_models = np.zeros((0, 1, 1))
            proj_all = np.zeros((0, len(orders)))
            sproj_all = np.zeros((0, len(orders)))
        # lines that passed the boundary conditions (for the plot)
        passed_bounds = np.zeros(len(orders), dtype=bool)
        # lines whose RMSRATIO / NPIXLINE / CHI2 are set (last iteration)
        stats_updated = np.zeros(len(orders), dtype=bool)
        # run the line-by-line loop
        fastmath.line_loop(iteration, flag_last_iter, orders,
                           line_wave_start, line_wave_end,
                           x_start_i, x_end_i, mask_keep,
                           _f64(nwavegrid), _f64(sci_data), _f64(rms),
                           _f64(model), _f64(dmodel), _f64(d2model),
                           _f64(d3model), _f64(blaze), _f64(b_ratio),
                           _f64(norm), proj_models,
                           min_line_width, dv, sdv, d0v, sd0v, d2v, sd2v,
                           d3v, sd3v, frac_line_valid,
                           ref_table['MEANXPIX'], ref_table['MEANBLAZE'],
                           ref_table['RMSRATIO'], ref_table['NPIXLINE'],
                           ref_table['CHI2'], proj_all, sproj_all,
                           passed_bounds, stats_updated)
        # keep track of the reference table values set for this file
        lines_xpix_set |= passed_bounds
        lines_stats_set |= stats_updated
        # push the residual projections back
        for ikey, key in enumerate(resproj_keys):
            proj_model[key]['proj'] = proj_all[ikey]
            proj_model[key]['sproj'] = sproj_all[ikey]
        # add to the plots dictionary (for plotting later)
        if iteration == 1:
            for line_it in np.where(passed_bounds)[0]:
                order_num = orders[line_it]
                x_start, x_end = x_start_i[line_it], x_end_i[line_it]
                plot_dict['LINE_ORDERS'] += [order_num]
                plot_dict['WW_ORD_LINE'] += [
                    nwavegrid[order_num][x_start:x_end + 1]]
                plot_dict['SPEC_ORD_LINE'] += [
                    sci_data[order_num][x_start:x_end + 1]]
                plot_dict['MODEL_ORD_LINE'] += [
                    model[order_num][x_start:x_end + 1]]
        # ---------------------------------------------------------------------
        # get the best etimate of the velocity and update sline
        rv_mean, bulk_error = mp.odd_ratio_mean(dv, sdv)
        # no line with a valid velocity: nothing to measure in this file
        if not np.isfinite(rv_mean):
            emsg = ('No line has a valid velocity (iteration {0}, {1} lines '
                    'with a finite dv)')
            eargs = [iteration + 1, np.sum(np.isfinite(dv))]
            raise LblNoValidLines(emsg.format(*eargs))

        # update rv_mean value with the response curve from template.
        #    An rv_mean value is always under-estimated in absolute value but
        #    the slope is 1 for absolute values close to zero.
        # TODO -> put these values in a look-up table somewhere!!!
        # ... no, not that smart after all
        # rv_mean = erfinv(rv_mean / 2250) * 2500
        nsig = (dv - rv_mean) / sdv
        # remove nans
        nsig = nsig[np.isfinite(nsig)]
        # remove sigma outliers
        nsig = nsig[np.abs(nsig) < nsig_threshold]
        # get the sigma of nsig
        stddev_nsig = mp.estimate_sigma(nsig)
        # log the value
        msg = '\t\tstdev_meas/stdev_pred = {0:.2f}'
        margs = [stddev_nsig]
        iter_msgs += [msg.format(*margs)]
        # ---------------------------------------------------------------------
        # get final rv value
        rv_final = np.array(dv + sys_rv - berv + model_offset)
        # add mean rv to sys_rv
        sys_rv = sys_rv + rv_mean
        # get end time
        end_time = Time.now()
        # get duration
        duration = (end_time - start_time).to(uu.s).value
        # log stats to screen
        msgs = []
        msgs += ['Iteration {0}: bulk error: {1:.2f} m/s rv = {2:.2f} m/s']
        msgs += ['Iteration duration: {3:.4f}']
        msgs += ['RV = {4:.2f} m/s, sigma = {1:.2f} m/s']
        margs = [iteration, bulk_error, -sys_rv, duration, rv_mean,
                 bulk_error]
        # loop around messages and add to the iteration's messages
        for msg in msgs:
            iter_msgs += ['\t\t' + msg.format(*margs)]
        # ---------------------------------------------------------------------
        if flag_last_iter:
            # break here
            break
        # do a convergence check
        if np.abs(rv_mean) < (converge_thres * bulk_error):
            msg = '\t\tConverged RV = {0:.2f} m/s, sigma = {1:.2f} m/s'
            margs = [rv_mean, bulk_error]
            iter_msgs += [msg.format(*margs)]

            # One more iteration
            flag_last_iter = True
    # print the last iteration's messages only
    for msg in iter_msgs:
        log.general(msg)

    # -------------------------------------------------------------------------
    # line plot
    # -------------------------------------------------------------------------
    plot.compute_line_plot(inst, plot_dict)
    # -------------------------------------------------------------------------
    # differential equivalent widths of the activity lines, against the
    #   template at the converged velocity (lbl.science.activity_lines)
    # -------------------------------------------------------------------------
    if inst.params['DATA_TYPE'] == 'SCIENCE':
        # the template of the last iteration, without the blaze
        with warnings.catch_warnings(record=True):
            template_now = model / b_ratio
        activity = activity_lines.measure(wavegrid, sci_data0, template_now,
                                          blaze, rms, model_shift, berv,
                                          splines.get('template_1d'))
        activity_lines.log_measured(activity)
        activity_header = activity_lines.extension_header(science_file)
    else:
        activity, activity_header = None, None
    # -------------------------------------------------------------------------
    # update reference table
    # -------------------------------------------------------------------------
    # express to have sign fine relative to convention
    ref_table['dv'] = -rv_final
    ref_table['sdv'] = sdv
    # adding to the fits table the 0th derivative projection
    # this is a contrast of the line. This is 1+ the change in depth
    ref_table['contrast'] = 1 + d0v
    ref_table['sig_contrast'] = sd0v
    # adding to the fits table the 2nd derivative projection
    ref_table['d2v'] = d2v
    ref_table['sd2v'] = sd2v
    # adding to the fits table the 3rd derivative projection
    ref_table['d3v'] = d3v
    ref_table['sd3v'] = sd3v
    # calculate the chi2 cdf
    chi2_cdf = 1 - stats.chi2.cdf(ref_table['CHI2'], ref_table['NPIXLINE'])
    ref_table['CHI2_VALID_CDF'] = chi2_cdf
    # fraction of each lines that is a valid pixel when computing the dv
    ref_table['FRAC_LINE_VALID'] = frac_line_valid
    # deal with residual projection tables if required
    if resproj_flag:
        # loop around residual project tables
        for key in inst.params['RESPROJ_TABLES']:
            # add to the reference table
            ref_table[key] = proj_model[key]['proj']
            ref_table['s' + key] = proj_model[key]['sproj']
    # -------------------------------------------------------------------------
    # update _all arrays
    # -------------------------------------------------------------------------
    # update the systemic velocity array
    systemic_all[sci_iteration] = sys_rv - berv
    # update the mjd date array
    mjdate_all[sci_iteration] = mjdate
    # end iterations
    log.general('\t' + '-' * 50)
    # -------------------------------------------------------------------------
    # Update convergence
    # -------------------------------------------------------------------------
    if num_to_converge >= max_good_num_iters:
        # flag that we need to take a completely new rv measurement
        reset_rv = True
        # log that rv did not converge
        wmsg = 'This RV is (probably) bad (iterations = {0}). '
        wargs = [num_to_converge]
        log.warning(wmsg.format(*wargs))

    else:
        # make sure we are not taking a completely new rv measurement
        reset_rv = False
        # log that rv converged
        msg = 'Compute RV converged in {0} steps'
        margs = [num_to_converge]
        log.general(msg.format(*margs))
    # -------------------------------------------------------------------------
    # Log total time
    total_time = (Time.now() - zero_time).to(uu.s).value
    # -------------------------------------------------------------------------
    # save outputs to dictionary
    outputs = dict()
    outputs['SYSTEMIC_ALL'] = systemic_all
    outputs['MJDATE_ALL'] = mjdate_all
    outputs['RESET_RV'] = reset_rv
    outputs['NUM_ITERATIONS'] = num_to_converge
    outputs['SYSTEMIC_VELOCITY'] = sys_rv
    # the velocity measured, for the velocity box: the velocity LBL reports
    #   (berv - sys_rv less the model's velocity; on TOI-904, NIRPS, within
    #   9 m/s of the template's on the box's scale, 2026-11-24)
    outputs['BOX_VELOCITY'] = np.nan
    outputs['BOX_VELOCITY_ERR'] = np.nan
    if inst.params['DATA_TYPE'] == 'SCIENCE' and np.isfinite(model_velocity):
        outputs['BOX_VELOCITY'] = float(berv - sys_rv - model_velocity)
        outputs['BOX_VELOCITY_ERR'] = float(bulk_error)
    outputs['RMSRATIO'] = stddev_nsig
    outputs['CCF_EW'] = ccf_ewidth
    # in km/s, as the header key HP_WIDTH says
    outputs['HP_WIDTH'] = hp_width / 1000
    outputs['TOTAL_DURATION'] = total_time
    outputs['MODEL_VELOCITY'] = model_velocity
    outputs['LINES_XPIX_SET'] = lines_xpix_set
    outputs['LINES_STATS_SET'] = lines_stats_set
    outputs['ACTIVITY'] = activity
    outputs['ACTIVITY_HEADER'] = activity_header
    # -------------------------------------------------------------------------
    # return reference table and outputs
    return ref_table, outputs


def box_for(inst: InstrumentsType) -> Optional[Dict[str, Any]]:
    """
    The object's velocity box (lbl.science.velocity_box.read_start), for
    compute_rv's start: dict(box), None when it holds nothing
    """
    from lbl.science import velocity_box
    try:
        box = velocity_box.read_start(inst.params['DATA_DIR'],
                                      inst.params['OBJECT_SCIENCE'])
    except Exception as exc:                                  # noqa: BLE001
        log.warning('The velocity box could not be read: {0}'.format(exc))
        return None
    if not box['spectra']:
        return None
    log.general('Velocity box: {0} spectra, {1}'.format(
        len(box['spectra']), velocity_box.path(inst.params['DATA_DIR'],
                                               inst.params['OBJECT_SCIENCE'])))
    return dict(box=box)


def box_estimate(systemic_props: Dict[str, Any], science_file: str):
    """
    A spectrum's velocity in the velocity box (box_for): (velocity [m/s],
    what measured it), None when the box does not hold the spectrum. It is
    on the scale of LBL's own velocities: compute_rv starts at it plus the
    model's velocity, and writes back berv - sys_rv less the model's
    velocity, the velocity LBL reports
    """
    from lbl.science import velocity_box
    found = systemic_props.get('BOX')
    if not found or not science_file:
        return None
    entry = velocity_box.best(found['box'], science_file)
    if entry is None:
        return None
    return float(entry['v']), str(entry.get('by', ''))


def get_velo_estimate(systemic_props: Dict[str, Any],
                      mjdate: np.ndarray) -> float:
    """
    Get the velocity estimate (if using a LBL generated template)
    otherwise we set this to zero

    :param systemic_props: dict, containing the SCI_TABLE from the loaded
                           template
    :param mjdate: np.ndarray, the mid exposure times of each file

    :return: float, the velocity estimate of the star (from the template)
    """
    if systemic_props['SCI_TABLE'] is None:
        # warn user that non-lbl template used
        msg = ('No SCI_TABLE table found in template - '
               'we recommend using only LBL templates. '
               'Settings velocity estimate to zero')
        log.warning(msg)
        # set velocity estimate to zero
        return 0.0
    # -------------------------------------------------------------------------
    # get the science table from template
    sci_table = systemic_props['SCI_TABLE']
    # -------------------------------------------------------------------------
    # deal with first estimate of RV / CCF equivalent width
    # exptimes in days
    # if KW_EXPTIME is null this will raise a ValueError
    try:
        expday = np.array(sci_table['KW_EXPTIME']).astype(float) / 86400
    except Exception as _:
        # warn user that KW_EXPTIME is not valid
        msg = ('KW_EXPTIME not valid - seeting velocity estimate to zero')
        log.warning(msg)
        return 0.0
    # -------------------------------------------------------------------------
    # times used to match the systemic velocity
    # to the observation time
    mid_times = np.array(sci_table['KW_MID_EXP_TIME'].astype(float))
    mjd_table_low = mid_times - expday / 2.0
    mjd_table_high = mid_times + expday / 2.0
    valid = (mjd_table_low < mjdate) & (mjdate < mjd_table_high)
    # -------------------------------------------------------------------------
    if np.sum(valid) == 0:
        # this could occur if we pass a friend template (no measure on
        # that day) or if we add a new file but do not recompute the
        # template. The last mjd in SCI_TABLE is before the observation.
        return 0.0
    # -------------------------------------------------------------------------
    # we do it if we have more than one value to get an estimate
    # for the starting point of the LBL iteration. If we have only
    # one value, this just returns a single numpy value that is not
    # a list. It avoids passing a list to sys_rv.
    return np.mean(sci_table['VSYS'][valid])


def smart_timing(durations: List[float], left: int) -> Tuple[float, float, str]:
    """
    Calculate the mean time taken per iteration, the standard deviation in
    time taken per iteration and a time left string (smart)

    :param durations: List of floats, the durations we already have
    :param left: int, the number of iterations left

    :return: tuple, 1. the mean time of iterations, 2. the std of the iterations
             3. an estimate of the time left as a string (HH:MM:SS)
    """
    # deal with not enough stats to work out values
    if len(durations) < 2:
        return np.nan, np.nan, ''
    # work out the mean time
    mean_time = mp.nanmean(durations)
    # work out the std time
    std_time = mp.nanstd(durations)
    # get time delta
    timedelta = TimeDelta(mean_time * left * uu.s)
    # get in hh:mm:ss format
    time_left = str(timedelta.to_datetime())
    # return values
    return mean_time, std_time, time_left


def add_to_rv_headers(headers: Dict[str, List[Any]],
                      comments: Dict[str, str],
                      header: Any) -> Tuple[Dict[str, List[Any]], Dict[str, str]]:
    """
    Add to rv headers + comments (for merging later)

    :param headers: dictionary of lists, all header keys for all files
    :param comments: dictionary of strs, all comments for each header key
    :param header: fits.Header, the header to add

    :return: the updated headers and comments dictionaries
    """
    # loop around header keys
    for key in header:
        if key not in headers:
            headers[key] = [header[key]]
        else:
            headers[key].append(header[key])
        if key not in comments:
            comments[key] = header.comments[key]

    return headers, comments


def combine_rv_headers(headers: Dict[str, List[Any]],
                      comments: Dict[str, str]) -> Dict[str, Tuple[Any, str]]:
    """
    Combine rv headers into a single header

    :param headers: dictionary of lists, all header keys for all files
    :param comments: dictionary of strs, comments for each header key

    :return: dictionary, combined header with (value, comment) tuples
    """
    # storage for combined headers
    c_header = dict()
    # loop around header keys
    for key in headers:
        # ---------------------------------------------------------------------
        # get the values from the headers
        values = headers[key]
        comment = comments[key]
        # ---------------------------------------------------------------------
        if len(key) > 8 and key[:8] != 'HIERARCH':
            key = 'HIERARCH ' + key
        # ---------------------------------------------------------------------
        # don't add this key if we have no values (shouldn't happen)
        if len(values) == 0:
            continue
        # ---------------------------------------------------------------------
        # check if all values are the same
        all_same = all(x == values[0] for x in values)
        # if all values are the same, this is easy, just use the first
        if all_same:
            # we have to avoid too long header keys
            if len(key) + len(str(values[0])) > 75:
                continue
            c_header[key] = (values[0], comment)
            # and continue
            continue
        # ---------------------------------------------------------------------
        # otherwise, we need to combine depending on type
        if all(isinstance(x, (int, float)) for x in values):
            # numerical values - take mean and std. A value too large to be
            #   squared (an ESO sensor's 2.45e198, ESO INS PRES102 VAL)
            #   makes them inf or NaN, written 'NaN' below: no warning
            with np.errstate(over='ignore', invalid='ignore'):
                mean_val = np.nanmean(values)
                std_val = np.nanstd(values)
            num = len(values)
            # deal with NaNs and infinite values
            if not np.isfinite(mean_val):
                mean_val = 'NaN'
            if not np.isfinite(std_val):
                std_val = 'NaN'
            # we have to avoid too long header keys
            if len(key) + len(str(mean_val)) > 75:
                continue
            if len(key) + len(str(std_val)) > 75:
                continue

            key1 = f'HIERARCH CAVG {key}'
            key2 = f'HIERARCH CSTD {key}'
            key3 = f'HIERARCH CNUM {key}'
            c_header[key1] = (mean_val, comment)
            c_header[key2] = (std_val, comment)
            c_header[key3] = (num, comment)
        # otherwise we are dealing with strings - just use the last
        else:
            c_header[key] = (values[-1], comment)
    # -------------------------------------------------------------------------
    # return the combined header
    return c_header

# =============================================================================
# Define compil functions
# =============================================================================
def _computed_airmass(rjd: float, ra_deg: float, dec_deg: float,
                      site_name: str) -> float:
    """The airmass (sec z) at an exposure's RJD, for a target at (ra_deg,
    dec_deg) [J2000, deg] seen from `site_name` (an astropy site, the
    instrument's EARTH_LOCATION). NaN when the geometry cannot be built
    (an unresolved site, or below the horizon).

    Used only when the header does not carry an airmass of its own
    (rdb_columns' KW_AIRMASS): every instrument's RA/Dec and site are
    enough to recover it, so a missing AIRMASS keyword is not a reason to
    leave the column empty.
    """
    try:
        site = EarthLocation.of_site(site_name)
        obstime = Time(float(rjd) - 0.5, format='mjd')
        target = SkyCoord(ra=float(ra_deg) * uu.deg,
                          dec=float(dec_deg) * uu.deg)
        altaz = target.transform_to(AltAz(obstime=obstime, location=site))
        secz = float(1.0 / np.cos(np.radians(90.0 - altaz.alt.deg)))
        return secz if np.isfinite(secz) and secz > 0 else np.nan
    except Exception:                                         # noqa: BLE001
        return np.nan


def make_rdb_table(inst: InstrumentsType, rdbfile: str,
                   lblrvfiles: np.ndarray, plot_dir: str
                   ) -> Tuple[Dict[str, Any], Dict[str, Tuple[Any, str]]]:
    """
    Make the primary rdb table (row per observation)

    :param inst: Instrument instance
    :param rdbfile: str, the rdb file absolute path (only used to save plot)
    :param lblrvfiles: np.ndarray, array of strings, the absolute path to each
                       LBL RV file
    :param plot_dir: str, the absolute path to the directory to save plot
                     to (if plot commands are set to True)

    :return: rdb dict for fits/rdb file data
    """
    # get tqdm
    tqdm = base.tqdm_module(inst.params['USE_TQDM'], log.console_verbosity)
    # -------------------------------------------------------------------------
    # get parameters
    # -------------------------------------------------------------------------
    # get limits
    wave_min = inst.params['COMPIL_WAVE_MIN']
    wave_max = inst.params['COMPIL_WAVE_MAX']
    max_pix_wid = inst.params['COMPIL_MAX_PIXEL_WIDTH']
    # get fraction of time a line as been measured
    frac_time_meas = inst.params['COMPIL_FRAC_TIME_MEAS']
    # obj_sci = inst.params['OBJECT_SCIENCE']
    # the CCF e-width of calibration files, in km/s
    ccf_ew_fp = inst.params['COMPIL_FP_EWID']
    # get the threshold of pearson-r likelihood of correlation with BERV
    cut_pearsonr = inst.params['COMPIL_CUT_PEARSONR']
    # reference wavelength for slope intercept
    reference_wavelength = inst.params['COMPIL_SLOPE_REF_WAVE']
    # get the ccf e-width column name
    ccf_ew_col = inst.params['KW_CCF_EW']
    # flag whether we have residual projection tables
    resproj_flag = isinstance(inst.params['RESPROJ_TABLES'], dict)
    # Force the per - line dispersion to match uncertainties. In other words,
    # the per-line (vrad-median(vrad))/svrad will be forced to a median value
    # of 1 if True. This causes a degradation of performances by 5-10% for
    # SPIRou but makes the svrad more representative of the expected dispersion
    # in the timeseries.
    force_sigma_per_line = inst.params['COMPIL_FORCE_SIGMA_PER_LINE']

    # get the header keys to add to rdb_table
    header_keys, fp_flags = inst.rdb_columns()
    # get base names
    lblrvbasenames = []
    for lblrvfile in lblrvfiles:
        lblrvbasenames.append(os.path.basename(lblrvfile))
    # -------------------------------------------------------------------------
    # output rdb column set up
    # -------------------------------------------------------------------------
    # storage for the header keys
    rdb_headers, rdb_comments = dict(), dict()
    # storage for rdb table dictionary
    rdb_dict: Dict[str, Any] = dict()
    # add columns (dv, sdv, d2v, sd2v, d3v, sd3v, rjd, vrad, svrad)
    rdb_dict['rjd'] = np.zeros_like(lblrvfiles, dtype=float)
    rdb_dict['vrad'] = np.zeros_like(lblrvfiles, dtype=float)
    rdb_dict['svrad'] = np.zeros_like(lblrvfiles, dtype=float)
    # BERV and AIRMASS, under ONE name whatever the instrument: every class
    #   reads them differently (KW_BERV, KW_AIRMASS), and the raw header_keys
    #   loop below would otherwise write each under its own literal FITS
    #   keyword (HIERARCH ESO QC BERV, HIERARCH TNG DRS BERV...), which is
    #   why the report used to carry its own list of alternatives
    #   (report.series.BERV/AIRMASS) instead of reading one column
    rdb_dict['BERV'] = np.zeros_like(lblrvfiles, dtype=float)
    rdb_dict['AIRMASS'] = np.zeros_like(lblrvfiles, dtype=float)
    rdb_dict['d2v'] = np.zeros_like(lblrvfiles, dtype=float)
    rdb_dict['sd2v'] = np.zeros_like(lblrvfiles, dtype=float)
    rdb_dict['d3v'] = np.zeros_like(lblrvfiles, dtype=float)
    rdb_dict['sd3v'] = np.zeros_like(lblrvfiles, dtype=float)
    # deal with residual projection table
    if resproj_flag:
        # loop around keys in resproj tables
        for key in inst.params['RESPROJ_TABLES']:
            rdb_dict[key] = np.zeros_like(lblrvfiles, dtype=float)
            rdb_dict['s' + key] = np.zeros_like(lblrvfiles, dtype=float)
    # define the local file name
    rdb_dict['local_file_name'] = np.array(lblrvbasenames)
    # time for matplotlib
    rdb_dict['plot_date'] = np.zeros_like(lblrvfiles, dtype=float)
    # dW from paper (equation 11)
    rdb_dict['dW'] = np.zeros_like(lblrvfiles, dtype=float)
    rdb_dict['sdW'] = np.zeros_like(lblrvfiles, dtype=float)
    # for DACE, derived from d2v
    rdb_dict['fwhm'] = np.zeros_like(lblrvfiles, dtype=float)
    # for DACE, derived from d2v
    rdb_dict['sig_fwhm'] = np.zeros_like(lblrvfiles, dtype=float)
    # mean line contrast
    rdb_dict['contrast'] = np.zeros_like(lblrvfiles, dtype=float)
    # error on mean line contrast
    rdb_dict['sig_contrast'] = np.zeros_like(lblrvfiles, dtype=float)
    # velocity at a reference wavelength fitting for the chromatic slope
    rdb_dict['vrad_achromatic'] = np.zeros_like(lblrvfiles, dtype=float)
    # error on achromatic velocity
    rdb_dict['svrad_achromatic'] = np.zeros_like(lblrvfiles, dtype=float)
    # chromatic slope
    rdb_dict['vrad_chromatic_slope'] = np.zeros_like(lblrvfiles, dtype=float)
    # error in chromatic slope
    rdb_dict['svrad_chromatic_slope'] = np.zeros_like(lblrvfiles, dtype=float)
    # wavelength dependency of velocity following Zechmeister et al. 2018 (CRX)
    rdb_dict['CRX'] = np.zeros_like(lblrvfiles, dtype=float)
    # error on CRX
    rdb_dict['sCRX'] = np.zeros_like(lblrvfiles, dtype=float)
    # get filename column
    rdb_dict['FILENAME'] = [[]] * len(lblrvfiles)
    # add header keys
    for hdr_key in header_keys:
        # ignore header keys that are None
        if hdr_key is None:
            continue
        # empty elements in a list for each key to fill
        rdb_dict[hdr_key] = [[]] * len(lblrvfiles)
    # add version
    rdb_dict['LBL_VERSION'] = [base.__version__] * len(lblrvfiles)
    # add version date
    rdb_dict['LBL_VDATE'] = [base.__date__] * len(lblrvfiles)
    # add date now (isot format)
    rdb_dict['LBL_PDATE'] = [base.__now__.isot] * len(lblrvfiles)
    # add local science directory
    rdb_dict['LBL_SCI_DIR'] = [[]] * len(lblrvfiles)
    # -------------------------------------------------------------------------
    # open first file to set up good mask
    # -------------------------------------------------------------------------
    # load table and header
    rvtable0, rvhdr0 = inst.load_lblrv_file(str(lblrvfiles[0]))
    # get columns of rvtable0
    wavestart0 = np.array(rvtable0['WAVE_START'])
    npixline0 = np.array(rvtable0['NPIXLINE'])
    # flag a calibration file
    flag_calib = inst.params['DATA_TYPE'] != 'SCIENCE'
    # do not consider lines below wave_min limit
    good = wavestart0 > wave_min
    # do not consider lines above wave_max limit
    good &= wavestart0 < wave_max
    # do not consider lines wider than max_pix_wid limit
    good &= npixline0 < max_pix_wid
    # remove good from rv table
    rvtable0_good = rvtable0[good]
    # -------------------------------------------------------------------------
    # residual projections (e.g. DTEMP3000) per photometric band
    # -------------------------------------------------------------------------
    # the bands are the ones already defined for the per-band velocities
    #   (astro.bands): every band that holds lines gets a {KEY}_{band} and a
    #   s{KEY}_{band} column, next to the {KEY} and s{KEY} of the whole domain
    resproj_bands = []
    if resproj_flag:
        # the wavelength of each line kept above
        wave_lines = np.array(rvtable0_good['WAVE_START'], dtype=float)
        # the lines of each band
        for band in astro.bands:
            bandmask = wave_lines > band.minimum
            bandmask &= wave_lines < band.maximum
            # a band with too few lines is not used at all
            if np.sum(bandmask) < RESPROJ_BAND_MIN_LINES:
                continue
            resproj_bands.append((band.name, bandmask))
        # add the columns (NaN until they are measured), each right after the
        #   s{KEY} column of its residual projection
        rdb_dict_bands = dict()
        for colname in rdb_dict:
            rdb_dict_bands[colname] = rdb_dict[colname]
            for key in inst.params['RESPROJ_TABLES']:
                if colname != 's' + key:
                    continue
                for bandname, _ in resproj_bands:
                    bandkey = '{0}_{1}'.format(key, bandname)
                    rdb_dict_bands[bandkey] = np.full(len(lblrvfiles), np.nan)
                    rdb_dict_bands['s' + bandkey] = np.full(len(lblrvfiles),
                                                            np.nan)
        rdb_dict = rdb_dict_bands
        # print the bands used
        msg = 'Residual projections per band: {0}'
        log.general(msg.format(', '.join([band[0] for band in resproj_bands])))
    ref_good_pix = np.array(good)  # if a calibration, we'll need this later
    # size of arrays
    nby, nbx = len(lblrvfiles), np.sum(good)
    # set up rv and dvrms
    wave_arr = np.zeros([nby, nbx])
    dv_arr, sdv_arr = np.zeros([nby, nbx]), np.zeros([nby, nbx])
    d2v_arr, sd2v_arr = np.zeros([nby, nbx]), np.zeros([nby, nbx])
    d3v_arr, sd3v_arr = np.zeros([nby, nbx]), np.zeros([nby, nbx])
    contrast_arr, scontrast_arr = np.zeros([nby, nbx]), np.zeros([nby, nbx])

    # projection model for the rdb_dict
    proj_model = dict()
    # deal with residual projection table
    if resproj_flag:
        # loop around keys in residual projection tables
        for key in inst.params['RESPROJ_TABLES']:
            # each projection model as a proj_arr and sproj_arr
            proj_model[key] = dict()
            proj_model[key]['proj_arr'] = np.zeros([nby, nbx])
            proj_model[key]['sproj_arr'] = np.zeros([nby, nbx])
    # store the berv
    berv = np.zeros(len(lblrvfiles))

    # -------------------------------------------------------------------------
    # Validate all rvtables
    # -------------------------------------------------------------------------
    # log progress
    log.info('Validating all lbl rv files...')
    # loop around lbl rv files
    for row in tqdm(range(len(lblrvfiles))):
        # ---------------------------------------------------------------------
        # get lbl rv file table and header
        # ---------------------------------------------------------------------
        # load table and header
        rvtable, rvhdr = inst.load_lblrv_file(str(lblrvfiles[row]))
        # most importantly check that we have the same lines
        # compared to original rvtable0
        check_rvtables(inst, rvtable0, rvtable, str(lblrvfiles[0]),
                       str(lblrvfiles[row]))
        # remove files (open again later)
        del rvtable, rvhdr

    # -------------------------------------------------------------------------
    # the target's RA/Dec [deg], for AIRMASS when no header carries one:
    # resolved AT MOST ONCE, the first time a row actually needs it (most
    # instruments write their own AIRMASS, so most runs never ask SIMBAD at
    # all), not up front - a test double standing in for `inst` need not
    # carry EARTH_LOCATION or a resolvable OBJECT_SCIENCE if nothing ever
    # calls for the fallback
    # -------------------------------------------------------------------------
    radec_cache: Dict[str, Any] = {}

    def target_radec() -> Optional[Tuple[float, float]]:
        if 'value' not in radec_cache:
            from lbl.core import simbad
            value = None
            try:
                found = simbad.resolve(inst.params['OBJECT_SCIENCE'])
                if found is not None:
                    value = (float(found['ra']), float(found['dec']))
            except Exception:                                # noqa: BLE001
                value = None
            radec_cache['value'] = value
        return radec_cache['value']
    # -------------------------------------------------------------------------
    # Loop around lbl rv files
    # -------------------------------------------------------------------------
    # log progress
    log.info('Producing LBL RDB 1 table')
    # store any missing keys
    missing_keys = dict()
    # loop around lbl rv files
    for row in tqdm(range(len(lblrvfiles))):
        # ---------------------------------------------------------------------
        # get lbl rv file table and header
        # ---------------------------------------------------------------------
        # load table and header
        rvtable, rvhdr = inst.load_lblrv_file(lblrvfiles[row])
        # store the berv value for each file
        berv[row] = inst.get_berv(rvhdr)
        # one BERV column, whatever the instrument (see rdb_dict['BERV']
        #   above): the actual observer BERV of the exposure, for the
        #   report's own diagnostics (page_berv, page_sequence) - NOT
        #   `berv[row]` above, which is zero on a barycentric grid
        #   (get_berv: what is left to apply to reach the star frame) and
        #   would make every point of those pages share one BERV. Exactly
        #   one of get_berv/get_berv_transmission carries the header's
        #   BERV, so their sum is instrument-agnostic (readers.observer_berv
        #   does the same, for PCA2D's river plots)
        rdb_dict['BERV'][row] = (berv[row]
                                 + inst.get_berv_transmission(rvhdr))
        # fix header (instrument specific)
        rvhdr = inst.fix_lblrv_header(rvhdr)
        # fill rjd value
        rdb_dict['rjd'][row] = inst.get_rjd_value(rvhdr)
        # fill in plot date
        rdb_dict['plot_date'][row] = inst.get_plot_date(rvhdr)
        # ---------------------------------------------------------------------
        # one AIRMASS column, whatever the instrument: the header's own
        #   (KW_AIRMASS, through this class, the first candidate present
        #   when it names several), else computed from the target's RA/Dec
        #   and the site, at this exposure's RJD (_computed_airmass)
        # ---------------------------------------------------------------------
        airmass_keys = inst.params.get('KW_AIRMASS')
        airmass_keys = (airmass_keys if isinstance(airmass_keys, (list, tuple))
                       else [airmass_keys]) if airmass_keys else []
        airmass = np.nan
        for airmass_key in airmass_keys:
            if airmass_key and airmass_key in rvhdr:
                found_airmass = rvhdr.get_hkey(airmass_key, required=False)
                if found_airmass is not None and np.isfinite(
                        float(found_airmass)):
                    airmass = float(found_airmass)
                    break
        site = inst.params.get('EARTH_LOCATION')
        if not np.isfinite(airmass) and site:
            radec = target_radec()
            if radec is not None:
                airmass = _computed_airmass(rdb_dict['rjd'][row], radec[0],
                                            radec[1], site)
        rdb_dict['AIRMASS'][row] = airmass
        # add keys to rdb_headers
        rdb_headers, rdb_comments = add_to_rv_headers(rdb_headers, rdb_comments,
                                                      rvhdr)
        # ---------------------------------------------------------------------
        # fill in filename
        # ---------------------------------------------------------------------
        rdb_dict['FILENAME'][row] = os.path.basename(lblrvfiles[row])
        rdb_dict['LBL_SCI_DIR'][row] = os.path.dirname(lblrvfiles[row])
        # ---------------------------------------------------------------------
        # fill in header keys
        # ---------------------------------------------------------------------
        # loop around header keys
        for ikey, key in enumerate(header_keys):
            # ignore keys that are none
            if key is None:
                continue
            # make sure key is a string
            key = str(key)
            # deal with FP flags
            if flag_calib and fp_flags[ikey]:
                rdb_dict[key][row] = np.nan
            # if we have key add the value
            elif key in rvhdr:
                rdb_dict[key][row] = rvhdr.get_hkey(key)
            # else print a warning and add a NaN
            else:
                # add to missing keys dict counter
                if key in missing_keys:
                    missing_keys[key] += 1
                else:
                    missing_keys[key] = 1
                # set value to NaN
                rdb_dict[key][row] = np.nan
        # ---------------------------------------------------------------------
        # Read all lines for this file and load into arrays
        # ---------------------------------------------------------------------
        # the line velocities of this file (the DV and SDV extensions)
        dv_arr[row] = rvtable['dv'][good]
        sdv_arr[row] = rvtable['sdv'][good]
        # for a calibration the velocity is their odd ratio mean
        if flag_calib:
            cal_rv = np.array(rvtable['dv'][good], dtype=float)
            cal_dvrms = np.array(rvtable['sdv'][good], dtype=float)
            # estimate using odd ratio mean
            cal_guess, cal_bulk_error = mp.odd_ratio_mean(cal_rv, cal_dvrms)
            # push into rdb_dict
            rdb_dict['vrad'][row] = cal_guess
            rdb_dict['svrad'][row] = cal_bulk_error
        # deal with residual projection tables
        if resproj_flag:
            # loop around keys in residual projection tables
            for key in inst.params['RESPROJ_TABLES']:
                # check that key is in rvtable
                if key not in rvtable.colnames:
                    # log an error
                    emsg = ('RESPROJ Table key "{0}" not in rvtable.'
                            'Please do not populat the RESPROJ_TABLES with '
                            'key {0}')
                    raise LblException(emsg.format(key))
                # copy the rvtable array for this residual projection
                arr = np.array(rvtable[key][good], dtype=float)
                # copy the rvtable error array for this residual projection
                sarr = np.array(rvtable['s' + key][good], dtype=float)
                # get the guess and bulk error
                val_guess, val_bulk_error = mp.odd_ratio_mean(arr, sarr)
                # push into the rdb dictioanry
                rdb_dict[key][row] = val_guess
                rdb_dict['s' + key][row] = val_bulk_error
                # -------------------------------------------------------------
                # the same, with the lines of each photometric band
                for bandname, bandmask in resproj_bands:
                    # we need a fraction of the lines of the band to be valid
                    bandvalid = np.isfinite(arr[bandmask])
                    bandvalid &= np.isfinite(sarr[bandmask])
                    bandmin = RESPROJ_BAND_MIN_FRAC * np.sum(bandmask)
                    if np.sum(bandvalid) < bandmin:
                        continue
                    # the odd ratio mean of the lines of this band
                    bandout = mp.odd_ratio_mean(arr[bandmask], sarr[bandmask])
                    # push into the rdb dictionary
                    bandkey = '{0}_{1}'.format(key, bandname)
                    rdb_dict[bandkey][row] = bandout[0]
                    rdb_dict['s' + bandkey][row] = bandout[1]
        # get the d2v, sd2v, d3v and sd3v values from table
        wave_vec = np.array(rvtable['WAVE_START'][good], dtype=float)
        contrast = np.array(rvtable['contrast'][good], dtype=float)
        scontrast = np.array(rvtable['sig_contrast'][good], dtype=float)
        d2v = np.array(rvtable['d2v'][good], dtype=float)
        sd2v = np.array(rvtable['sd2v'][good], dtype=float)
        d3v = np.array(rvtable['d3v'][good], dtype=float)
        sd3v = np.array(rvtable['sd3v'][good], dtype=float)
        # push these values into array (for saving images later)
        wave_arr[row] = wave_vec
        d2v_arr[row], sd2v_arr[row] = d2v, sd2v
        d3v_arr[row], sd3v_arr[row] = d3v, sd3v
        contrast_arr[row], scontrast_arr[row] = contrast, scontrast
        # use the odd mean ratio to calculate d2v and sd2v
        contrast_guess, contrast_bulk_error = mp.odd_ratio_mean(contrast,
                                                                scontrast)
        # push into rdb_dict
        rdb_dict['contrast'][row] = contrast_guess
        rdb_dict['sig_contrast'][row] = contrast_bulk_error

        # use the odd mean ratio to calculate d2v and sd2v
        d2v_guess, d2v_bulk_error = mp.odd_ratio_mean(d2v, sd2v)
        # push into rdb_dict
        rdb_dict['d2v'][row] = d2v_guess
        rdb_dict['sd2v'][row] = d2v_bulk_error
        # use the odd mean ratio to calculate d3v and sd3v
        d3v_guess, d3v_bulk_error = mp.odd_ratio_mean(d3v, sd3v)
        # push into rdb_dict
        rdb_dict['d3v'][row] = d3v_guess
        rdb_dict['sd3v'][row] = d3v_bulk_error
    # -------------------------------------------------------------------------
    # display missing keys
    if len(missing_keys) > 0:
        wmsg = ('The following header keys were not present in some files. '
                'These values will be set to NaN in the rdb table.')
        log.warning(wmsg)
        # loop around missing keys
        for missing_key in missing_keys:
            wmsg = '\t{0}: missing in {1} file(s)'
            log.warning(wmsg.format(missing_key, missing_keys[missing_key]))

    # ---------------------------------------------------------------------
    # First guess at vrad
    # ---------------------------------------------------------------------
    # if we don't have a calibration need to guess vrad
    if not flag_calib:
        # log progress
        msg = 'Constructing a per-epoch mean velocity'
        log.general(msg)
        # loop around files and generate a first guess for vrad and svrad
        for file_it in tqdm(range(dv_arr.shape[0])):
            # use the odd ratio mean to guess vrad and svrad
            orout1 = mp.odd_ratio_mean(dv_arr[file_it], sdv_arr[file_it])
            # a file without any finite line velocity: its row stays NaN
            if not np.isfinite(orout1[0]):
                wmsg = 'No finite line velocity in {0}: its velocities are NaN'
                log.warning(wmsg.format(lblrvfiles[file_it]))
            # add to output table
            rdb_dict['vrad'][file_it] = orout1[0]
            rdb_dict['svrad'][file_it] = orout1[1]
        # ---------------------------------------------------------------------
        # Model per epoch
        # ---------------------------------------------------------------------
        # de-biasing line - matrix that contains a replicated 2d version
        #    of the per-epoch mean
        # rv_per_epoch_model = np.repeat(rdb_dict['vrad'], rvs.shape[1])
        # rv_per_epoch_model = rv_per_epoch_model.reshape(rvs.shape)
        # ---------------------------------------------------------------------
        # line-by-line mean position
        # ---------------------------------------------------------------------
        # storage for line mean / error
        per_line_mean = np.zeros(dv_arr.shape[1])
        per_line_error = np.zeros(dv_arr.shape[1])
        # log progress
        log.info('Producing line-by-line mean positions')

        if force_sigma_per_line:
            msg = 'Forcing a stdev of 1 for all lines'
            log.general(msg)
        else:
            msg = 'We do not force the mean(svrad) to match per line RMS'
            log.general(msg)

        # fraction of valid measurements for given line
        frac_valid = np.nanmean(np.isfinite(dv_arr), axis=0)

        # for each line, likelihood that correlation with BERV
        # is statistically significant. Not correlation with BERV
        # gives a flat 0 to 1 distribution. Some correlation with
        # BERV will lead to pile-up at very small values. With a
        # p=1e-4 value, we would reject 1 or 2 lines for a typical
        # target in the absence of a True correlation.
        prob_pearsonr = np.zeros(len(per_line_mean))
        # compute the per-line bias
        for line_it in tqdm(range(len(per_line_mean))):
            # We should have a threshold in the fraction of 'valid' times the
            #     line has been measured
            if frac_valid[line_it] < frac_time_meas:
                per_line_mean[line_it] = np.nan
                per_line_error[line_it] = np.nan
                continue
            # find valid velocity measurements
            good1 = np.isfinite(dv_arr[:, line_it])
            per_line_diff = (dv_arr[:, line_it] - rdb_dict['vrad'])
            # fewer than 3 valid values for this line: in a run of fewer
            #   than 5 files, the plain mean of its differences to the
            #   per-epoch velocities (a line seen once has no offset that can
            #   be told from its velocity: it is kept with an offset of 0);
            #   in longer runs the line is not used
            if np.sum(good1) < 3:
                if dv_arr.shape[0] < 5 and np.sum(good1) == 1:
                    per_line_mean[line_it] = 0.0
                    per_line_error[line_it] = sdv_arr[good1, line_it][0]
                elif dv_arr.shape[0] < 5 and np.sum(good1) == 2:
                    per_line_mean[line_it] = np.nanmean(per_line_diff)
                    # calculate the per line error
                    part1 = np.nanstd(per_line_diff)
                    part2 = np.sqrt(np.sum(good1))
                    per_line_error[line_it] = part1 / part2
                else:
                    per_line_mean[line_it] = np.nan
                    per_line_error[line_it] = np.nan
                continue

            if force_sigma_per_line:
                # forcing sigma of 1 the mean uncertainty per line. The
                #    uncertainties are therefore representative of the distribution
                #    for any given line. We keep the spectrum-to-spectrum
                #    differences and force the correct 1-sigma width in the
                #    distribution.
                plratio = per_line_diff / sdv_arr[:, line_it]
                sig1, sig2 = np.nanpercentile(plratio, [16, 84])
                sigma = (sig2 - sig1) / 2
                sdv_arr[:, line_it] = sdv_arr[:, line_it] * sigma

            # first output of pearsonr is the correlation itself.
            # this is meaningless if we don't know the number of points
            # that came in. The second term is the likelihood that the
            # correlation is due to a statistical fluctuation (it significance)
            # and can be used to flag lines that suspiciously correlate
            # with BERV.
            with warnings.catch_warnings(record=True) as _:
                pout = pearsonr(berv[good1], per_line_diff[good1])
            prob_pearsonr[line_it] = pout[1]

            if prob_pearsonr[line_it] < cut_pearsonr:
                per_line_mean[line_it] = np.nan
                per_line_error[line_it] = np.nan
                continue
            # the offset of the line from the per-epoch velocities: the
            #   weighted mean of its differences to them (Artigau et al.
            #   2022, section 4.7), subtracted from the line in every epoch
            #   below
            with warnings.catch_warnings(record=True) as _:
                diff1 = dv_arr[:, line_it] - rdb_dict['vrad']
            # here we avoid having a shallow copy
            err1 = np.array(sdv_arr[:, line_it])
            # try to guess the odd ratio mean
            # noinspection PyBroadException
            try:
                guess2, bulk_error2 = mp.odd_ratio_mean(diff1, err1)
                per_line_mean[line_it] = guess2
                per_line_error[line_it] = bulk_error2
            # if odd ratio mean fails push NaNs into arrays
            except Exception as _:
                per_line_mean[line_it] = np.nan
                per_line_error[line_it] = np.nan

        # the offsets are relative to the mean of all lines: their weighted
        #   mean is set to zero, so that removing them leaves the zero point
        #   of the velocities as it is
        guess3, bulk_error3 = mp.odd_ratio_mean(per_line_mean, per_line_error)
        per_line_mean = per_line_mean - guess3
        # a line more than 100 times the spread of the offsets away is not
        #   used at all
        nsig = np.abs(per_line_mean / mp.estimate_sigma(per_line_mean))
        per_line_mean[nsig > 100] = np.nan
        # ---------------------------------------------------------------------
        # the plot of the lines: each line's velocity and error bar against
        #   its wavelength, for one epoch and over all of them
        plot_name = os.path.basename(rdbfile.replace('.rdb', '')) + '_lines.pdf'
        plot.compil_lines_plot(inst,
                               np.array(rvtable0_good['WAVE_START'],
                                        dtype=float),
                               dv_arr, sdv_arr, rdb_dict['vrad'],
                               rdb_dict['svrad'], per_line_mean,
                               per_line_error, lblrvfiles,
                               os.path.join(plot_dir, plot_name))

        # ---------------------------------------------------------------------
        # Model per line
        # ---------------------------------------------------------------------
        # construct a 2d model of line biases
        rv_per_line_model = np.tile(per_line_mean, dv_arr.shape[0])
        rv_per_line_model = rv_per_line_model.reshape(dv_arr.shape)
    else:
        rv_per_line_model = np.zeros(dv_arr.shape)

    # -------------------------------------------------------------------------
    # save all rv data to a fits file
    rdb_fitsdata = dict()
    rdb_fitsdata['WAVE'] = wave_arr
    rdb_fitsdata['DV'] = dv_arr
    rdb_fitsdata['SDV'] = sdv_arr
    rdb_fitsdata['D2V'] = d2v_arr
    rdb_fitsdata['SD2V'] = sd2v_arr
    rdb_fitsdata['D3V'] = d3v_arr
    rdb_fitsdata['SD3V'] = sd3v_arr
    rdb_fitsdata['RDB0'] = rvtable0_good
    # -------------------------------------------------------------------------
    # print progress
    log.info('Computing chromatic slope and per-bandpass statistics')
    # NaN filled array (a band or region not measured in a file stays NaN)
    lblrv_nans = np.full(len(lblrvfiles), np.nan)
    # ---------------------------------------------------------------------
    # Update table with vrad/svrad, per epoch values and fwhm/sig_fwhm
    # ---------------------------------------------------------------------
    for row in tqdm(range(len(lblrvfiles))):
        # if we have a calibration load the lbl rv file
        if flag_calib:
            rvtable, rvhdr = inst.load_lblrv_file(lblrvfiles[row])
            rvtable = rvtable[ref_good_pix]  # to match dvarr size
            residuals = np.array(rvtable['dv'])
            # get the error
            err = np.array(rvtable['sdv'])
            rvs_row = residuals
        else:
            # get the residuals of the rvs to the rv per line model
            rvs_row = dv_arr[row]
            residuals = dv_arr[row] - rv_per_line_model[row]
            err = sdv_arr[row]
            # recompute the guess at the vrad / svrad
            guess4, bulk_error4 = mp.odd_ratio_mean(residuals, err)
            rdb_dict['vrad'][row] = guess4
            rdb_dict['svrad'][row] = bulk_error4

        # ---------------------------------------------------------------------
        # fit a slope to the rv
        # ---------------------------------------------------------------------
        # probability that the point is drawn from the distribution described
        #     by uncertainties. We assume that outliers have 1e-4 likelihood
        #     and a flat prior
        prob_good = np.ones_like(rvs_row)

        # keep track of velocity at previous step to see if fit converges
        prev_velo = np.inf
        # initializing values
        # velocity at reference wavelength m/s/um
        achromatic_velo, sig_achromatic_velo = np.nan, np.nan
        # chromatic slope of velocity
        chromatic_slope, sig_chromatic_slope = np.nan, np.nan
        # crx value
        crx, scrx = np.nan, np.nan
        # store count
        itr_count = 1
        # loop around 10 iterations (but break on convergence)
        while itr_count <= 10:
            # find finite points
            good2 = np.isfinite(err) & np.isfinite(rvs_row)
            good2 &= np.isfinite(rv_per_line_model[0])
            # find very large outliers in the per-line velocities
            nsig = np.abs(rvs_row - np.nanmedian(rvs_row)) / err
            good2 &= (nsig < 10)
            good2 &= (err < 100 * np.nanmedian(err))
            # apply the path
            rvtable0_good2 = rvtable0_good[good2]
            # get valid wave and subtract reference wavelength
            valid_wave = rvtable0_good2['WAVE_START']- reference_wavelength
            valid_log_wave = np.log(rvtable0_good2['WAVE_START'])
            # get valid rv an dv drms
            valid_rv = (rvs_row - rv_per_line_model[0])[good2]
            valid_dvrms = err[good2]
            # a fit of a slope with its covariance needs 3 lines or more:
            #   with fewer, the slope stays NaN
            if np.sum(good2) < 3:
                break
            # get weights for the np.polyval fit. Do *not* use the square of
            # error bars for weight (see polyfit help)

            # TODO -> add a threshold for lines that have suspiciously small
            # TODO -> errors compared to the bulk of error bar values.
            # TODO -> only done if some errors are equal to zero.
            if np.min(valid_dvrms) == 0:
                # we probably want a slightly lower threshold that the 1%-ile,
                #    the valid limit is typically lower
                threshold = np.nanpercentile(valid_dvrms, 1) / 2
                suspicious = valid_dvrms < threshold
                valid_dvrms[suspicious] = threshold

            weight_lin_fit = prob_good[good2] / valid_dvrms
            # fitting the lines with weights
            # noinspection PyTupleAssignmentBalance
            scoeffs, scov = np.polyfit(valid_wave, valid_rv, 1,
                                       w=weight_lin_fit, cov=True)
            # fitting the lines with weights (in CRX frame)
            scoeffs_crx, scov_crx = np.polyfit(valid_log_wave, valid_rv, 1,
                                               w=weight_lin_fit, cov=True)
            # work out the fitted vector
            sfit = np.polyval(scoeffs, valid_wave)
            # work out how many sigma off we are from the fit
            nsig = (valid_rv - sfit) / valid_dvrms
            # work out the likelihood of the line being a valid point
            gpart = np.exp(-0.5 * nsig ** 2)
            prob_good[good2] = (1 + 1.0e-4) * gpart / (1.0e-4 + gpart)
            # get the slope and velocity from the fit
            achromatic_velo = scoeffs[1]
            # expressed in m/s/um, hence the *1000 to go from nm (wave grid)
            chromatic_slope = scoeffs[0] * 1000
            # errors from covariance matrix
            sig_chromatic_slope = np.sqrt(scov[0, 0]) * 1000
            sig_achromatic_velo = np.sqrt(scov[1, 1])
            # get the crx values
            crx = scoeffs_crx[0]
            scrx = np.sqrt(scov_crx[0, 0])
            # see whether we need another iteration
            if np.abs(achromatic_velo - prev_velo) < 0.1 * sig_achromatic_velo:
                # if within 10% of errors break
                break
            # else we update the previous velocity
            else:
                prev_velo = float(achromatic_velo)
                # add to the count (for logging)
                itr_count += 1
        # ---------------------------------------------------------------------
        # deal with having a FP (CCF_EW_ROW doesn't really make sense)
        # get the ccf_ew
        # if an FP, then ccf_ew_row is zero and it is set to the default FP value
        # We do not check against the OBJECT name as some user may have more complex
        # naming schemes and/or stars may have FP within the string sequence
        # (ALFPER ... or who knows!)

        ccf_ew_row = rdb_dict[ccf_ew_col][row]
        # TODO -> make this smarter if we have LFC or HC
        #   (CCF_EW is in m/s, COMPIL_FP_EWID in km/s)
        if ccf_ew_row == 0:
            ccf_ew_row = float(ccf_ew_fp) * 1000

        # work out the fwhm (1 sigma * sigma value)
        d2v = rdb_dict['d2v'][row]
        sd2v = rdb_dict['sd2v'][row]
        # ---------------------------------------------------------------------
        # this is the dW in the paper
        #   see equation 11 in paper dW = FWHM * dFWHM
        dw = d2v * 8 * np.log(2)
        sdw = sd2v * 8 * np.log(2)
        rdb_dict['dW'][row] = dw
        rdb_dict['sdW'][row] = sdw
        # ---------------------------------------------------------------------
        # the FWHM of the template's CCF (from its e-width)
        mean_fwhm = mp.fwhm_value() * ccf_ew_row
        # fwhm_row = mp.fwhm() * (ccf_ew_row + per_epoch_d2v / ccf_ew_row)
        fwhm_row = mean_fwhm + dw / mean_fwhm
        sig_fwhm_row = sdw / mean_fwhm
        # ---------------------------------------------------------------------
        # update rdb table
        rdb_dict['fwhm'][row] = fwhm_row
        rdb_dict['sig_fwhm'][row] = sig_fwhm_row
        rdb_dict['vrad_achromatic'][row] = achromatic_velo
        rdb_dict['svrad_achromatic'][row] = sig_achromatic_velo
        rdb_dict['vrad_chromatic_slope'][row] = chromatic_slope
        rdb_dict['svrad_chromatic_slope'][row] = sig_chromatic_slope
        rdb_dict['CRX'][row] = crx
        rdb_dict['sCRX'][row] = scrx
        # ---------------------------------------------------------------------
        # Per-band per region RV measurements
        # ---------------------------------------------------------------------
        # get the instrument specific binned parameters
        binned_dict = inst.get_binned_parameters()
        binned_dict = inst.get_uniform_binned_parameters(binned_dict)
        # get info from binned dictionary
        bands = binned_dict['bands']
        blue_end = binned_dict['blue_end']
        red_end = binned_dict['red_end']
        region_names = binned_dict['region_names']
        region_low = binned_dict['region_low']
        region_high = binned_dict['region_high']
        use_regions = binned_dict['use_regions']
        # get the shape of the binned parameters
        # bshape = (len(lblrvfiles), len(bands), len(region_names))
        # make a rv and error matrix based on these binned params
        # rvs_matrix = np.full(bshape, np.nan)
        # err_matrix = np.full(bshape, np.nan)
        # loop around files
        # for row in range(len(lblrvfiles)):
        # get the residuals and dvrms for this rv file
        if flag_calib:
            # rvs[row] - rv_per_line_model[row]
            tmp_rv = np.array(rvs_row, dtype=float)
            # dvrms[row]
            tmp_err = np.array(err, dtype=float)
        else:
            tmp_rv = dv_arr[row] - rv_per_line_model[row]
            tmp_err = sdv_arr[row]
        # ---------------------------------------------------------------------
        # populate columns with NaNs (if not present)
        # ---------------------------------------------------------------------
        # loop around the bands
        for iband in range(len(bands)):
            # decide whether to use regions
            if use_regions[iband]:
                band_regions = list(region_names)
            # if not use just the full domain
            else:
                band_regions = ['']
            # loop around the regions
            for iregion in range(len(band_regions)):
                cargs = [bands[iband], band_regions[iregion]]
                vrad_colname = 'vrad_{0}{1}'.format(*cargs)
                svrad_colname = 'svrad_{0}{1}'.format(*cargs)
                # add new column if not present
                if vrad_colname not in rdb_dict:
                    rdb_dict[vrad_colname] = lblrv_nans.copy()
                if svrad_colname not in rdb_dict:
                    rdb_dict[svrad_colname] = lblrv_nans.copy()
        # ---------------------------------------------------------------------
        # loop around the bands
        for iband in range(len(bands)):
            # make a mask based on the band (can use rvtable0 as wave start
            #   is the same for all rvtables)
            band_mask = rvtable0_good['WAVE_START'] > blue_end[iband]
            band_mask &= rvtable0_good['WAVE_START'] < red_end[iband]
            # decide whether to use regions
            if use_regions[iband]:
                band_regions = list(region_names)
                band_region_low = list(region_low)
                band_region_high = list(region_high)
            # if not use just the full domain
            else:
                band_regions = ['']
                band_region_low = [-np.inf]
                band_region_high = [np.inf]
            # loop around the regions
            for iregion in range(len(band_regions)):
                # mask based on region
                region_mask = rvtable0_good['XPIX'] > band_region_low[iregion]
                region_mask &= rvtable0_good['XPIX'] < band_region_high[iregion]
                # -------------------------------------------------------------
                # get combined mask for band and region
                comb_mask = band_mask & region_mask
                # -------------------------------------------------------------
                # get the finite points
                finite_mask = np.isfinite(tmp_err[comb_mask])
                finite_mask &= np.isfinite(tmp_rv[comb_mask])
                # deal with not having enough values (fewer than a tenth of
                #    the lines finite)
                if np.sum(finite_mask) < np.sum(comb_mask) / 10:
                    continue
                # deal with not having enough points in general (min = 5)
                if np.sum(comb_mask) < 5:
                    continue
                # -------------------------------------------------------------
                # make a guess on the vrad and svrad via odd ratio mean
                guess7, bulk_error7 = mp.odd_ratio_mean(tmp_rv[comb_mask],
                                                        tmp_err[comb_mask])
                # -------------------------------------------------------------
                # get column names to add these bands/regions
                cargs = [bands[iband], band_regions[iregion]]
                vrad_colname = 'vrad_{0}{1}'.format(*cargs)
                svrad_colname = 'svrad_{0}{1}'.format(*cargs)
                # add to rdb_dict
                rdb_dict[vrad_colname][row] = guess7
                rdb_dict[svrad_colname][row] = bulk_error7
    # ---------------------------------------------------------------------
    # convert rdb_dict to table
    # ---------------------------------------------------------------------
    rdb_table = Table()
    # loop around columns
    for colname in rdb_dict.keys():
        # add to table
        rdb_table[colname] = rdb_dict[colname]
    # ---------------------------------------------------------------------
    # add to output dictionary
    rdb_fitsdata['RDB'] = rdb_table
    # ---------------------------------------------------------------------
    # merge all rv headers into a single header
    rdb_header = combine_rv_headers(rdb_headers, rdb_comments)
    # ---------------------------------------------------------------------
    # return rdb table
    return rdb_fitsdata, rdb_header


def make_rdb_table2(inst: InstrumentsType, rdb_table: Table) -> Table:
    """
    Combine the rdb table per observation into a table per epoch

    :param inst: Instrument instance
    :param rdb_table: astropy.table.Table, the RDB table (row per observation)

    :return: astropy.table.Table, the RDB table (row per epoch)
    """
    # set function name
    _ = __NAME__ + '.make_rdb_table2()'
    # get tqdm
    tqdm = base.tqdm_module(inst.params['USE_TQDM'], log.console_verbosity)
    # get the epoch groupings and epoch values
    epoch_groups, epoch_values = inst.get_epoch_groups(rdb_table)
    # -------------------------------------------------------------------------
    # create dictionary storage for epochs
    rdb_dict2 = dict()
    # copy columns from rdb_table (as empty lists)
    for colname in rdb_table.colnames:
        rdb_dict2[colname] = []
    # -------------------------------------------------------------------------
    # determine the weighted mean columns
    wmean_pairs = dict()
    # search for columns that are the same as another column but just with an
    #   added 's' on front
    for colname in rdb_table.colnames:
        if colname.startswith('s') and colname[1:] in rdb_table.colnames:
            if colname[1:] not in wmean_pairs:
                wmean_pairs[colname[1:]] = colname
    # add any column pairs that don't conform to this
    wmean_pairs['fwhm'] = 'sig_fwhm'
    wmean_pairs['contrast'] = 'sig_contrast'
    # text columns that hold numbers (averaged per epoch, as numbers)
    numeric_text = dict()
    for colname in rdb_table.colnames:
        numbers = _numbers_in_text(rdb_table[colname])
        if numbers is not None and colname not in wmean_pairs:
            numeric_text[colname] = numbers
    # -------------------------------------------------------------------------
    # log progress
    log.info('Producing LBL RDB 2 table')
    # loop around unique dates
    for idate in tqdm(range(len(epoch_groups))):
        # get the date of this iteration
        epoch = epoch_groups[idate]
        # find all observations for this date
        epoch_mask = epoch_values == epoch
        # get masked table for this epoch (only rows for this epoch)
        itable = rdb_table[epoch_mask]
        # loop around all keys in rdb_table and populate rdb_dict
        for colname in rdb_table.colnames:
            # -----------------------------------------------------------------
            # if column requires wmean, combine value and error
            if colname in wmean_pairs:
                # get value and error for this udate
                vals = np.array(itable[colname], dtype=float)
                errs = np.array(itable[wmean_pairs[colname]], dtype=float)
                # the observations that measured it: finite value and a
                #   finite, positive error (an unmeasured value does not
                #   count, whatever it holds)
                measured = np.isfinite(vals) & np.isfinite(errs) & (errs > 0)
                # deal with none measured
                if np.sum(measured) == 0:
                    value = np.nan
                    err_value = np.nan
                else:
                    # weighted mean with 1/error^2
                    errs2 = errs[measured] ** 2
                    value = (mp.nansum(vals[measured] / errs2) /
                             mp.nansum(1 / errs2))
                    err_value = np.sqrt(1 / mp.nansum(1 / errs2))
                # push into table
                rdb_dict2[colname].append(value)
                rdb_dict2[wmean_pairs[colname]].append(err_value)
            # -----------------------------------------------------------------
            # if not vrad or svrad then try to mean the column or if not
            #   just take the first value
            elif colname not in wmean_pairs.values():
                # numbers written as text (an airmass read as a string from
                #   the header): the mean of their finite values
                if colname in numeric_text:
                    with warnings.catch_warnings(record=True) as _:
                        rdb_dict2[colname].append(np.nanmean(
                            numeric_text[colname][epoch_mask]))
                    continue
                # do not try to do a mean on strings: the first value
                if isinstance(itable[colname][0], str):
                    rdb_dict2[colname].append(itable[colname][0])
                    continue
                # deal with masked columns
                if hasattr(itable[colname], 'mask'):
                    if itable[colname].mask[0]:
                        rdb_dict2[colname].append(np.nan)
                        continue
                # try to produce the mean of rdb table (of its finite
                #   values: a header key missing in one file is NaN there)
                # noinspection PyBroadException
                try:
                    with warnings.catch_warnings(record=True) as _:
                        rdb_dict2[colname].append(np.nanmean(itable[colname]))
                except Exception as _:
                    rdb_dict2[colname].append(itable[colname][0])
    # ---------------------------------------------------------------------
    # convert rdb_dict2 to table
    # ---------------------------------------------------------------------
    rdb_table2 = Table()
    # loop around columns
    for colname in rdb_dict2.keys():
        # add to table
        rdb_table2[colname] = rdb_dict2[colname]
    # ---------------------------------------------------------------------
    # return rdb table
    return rdb_table2


def _numbers_in_text(values) -> Optional[np.ndarray]:
    """
    A text column of the rdb table as numbers, if all its values read as
    numbers and its finite values are not all the same (a header value
    written as a string, such as an airmass), else None (real text, or a
    name such as an object called 10700)

    :param values: the column

    :return: np.ndarray of floats or None
    """
    if len(values) == 0 or not isinstance(values[0], str):
        return None
    try:
        numbers = np.array([float(value) for value in values])
    except (TypeError, ValueError):
        return None
    finite = numbers[np.isfinite(numbers)]
    if len(finite) == 0 or np.all(finite == finite[0]):
        return None
    return numbers


def make_drift_table(inst: InstrumentsType, rdb_table: Table) -> Table:
    """
    Make the drift table

    :param inst: Instrument instance
    :param rdb_table: astropy.table.Table, the RDB table (row per epoch)

    :return: astropy.table.Table, the RDB table per epoch corrected for the
             calibration file
    """
    # set function name
    _ = __NAME__ + '.make_drift_table()'
    # get tqdm
    tqdm = base.tqdm_module(inst.params['USE_TQDM'], log.console_verbosity)
    # get wave file key
    kw_wavefile = inst.params['KW_WAVEFILE']
    # get type key
    type_key = inst.params['KW_REF_KEY']
    # get FP reference string
    ref_list = inst.params['FP_REF_LIST']
    std_list = inst.params['FP_STD_LIST']
    # -------------------------------------------------------------------------
    # storage for output table
    rdb_dict3 = dict()
    # fill columns with empty lists similar to rdb_table2
    for colname in rdb_table.colnames:
        rdb_dict3[colname] = []
    # -------------------------------------------------------------------------
    # get unique wave files
    uwaves = np.unique(rdb_table[kw_wavefile])
    # log progress
    log.info('Producing LBL drift table')
    # store rows which do not have reference file
    no_ref_files = []
    # loop around unique wave files
    for uwavefile in tqdm(uwaves):
        # find all entries that match this wave file
        wave_mask = rdb_table[kw_wavefile] == uwavefile
        # get table for these entries
        itable = rdb_table[wave_mask]
        # get a list of filenames
        types = itable[type_key]
        # ---------------------------------------------------------------------
        # assume we don't have a reference
        ref_present = False
        ref = Table()
        # loop around filenames and look for reference file
        for row in range(len(types)):
            # type must be in reference list of types
            if types[row] in ref_list:
                # instrumental condition
                if inst.drift_condition(itable[row]):
                    ref_present = True
                    ref = itable[row]
                    break
        # ---------------------------------------------------------------------
        # if we have a reference present correct the file
        if ref_present:
            # loop around the wave files of this type
            for row in range(len(types)):
                # -------------------------------------------------------------
                # if observation is in the standard list of observations
                if types[row] in std_list:
                    # loop around column names
                    for colname in itable.colnames:
                        # -----------------------------------------------------
                        # if column is vrad correct for reference
                        if colname.startswith('vrad'):
                            # get reference value
                            refvrad = ref[colname]
                            # get rv value
                            vrad = itable[colname][row]
                            # correct value
                            vrad_comb = vrad - refvrad
                            # add to dictionary
                            rdb_dict3[colname].append(vrad_comb)
                        # -----------------------------------------------------
                        # if column is svrad correct for reference
                        elif colname.startswith('svrad'):
                            # get reference value
                            refsvrad2 = ref[colname] ** 2
                            # get rv value
                            svrad2 = itable[colname][row] ** 2
                            # correct value
                            svrad_comb = np.sqrt(svrad2 + refsvrad2)
                            # add to dictionary
                            rdb_dict3[colname].append(svrad_comb)
                        # -----------------------------------------------------
                        # else we have a non vrad / svrad column - add as is
                        else:
                            rdb_dict3[colname].append(itable[colname][row])
                # -------------------------------------------------------------
                # else we have a reference file - just add it as is
                else:
                    # loop around column names
                    for colname in itable.colnames:
                        rdb_dict3[colname].append(itable[colname][row])
        # ---------------------------------------------------------------------
        # else we don't have a reference file present --> set to NaN
        else:
            # record no ref present
            no_ref_files.append(uwavefile)
            # loop around the wave files of this type
            for row in range(len(types)):
                # loop around column names
                for colname in itable.colnames:
                    # ---------------------------------------------------------
                    # if column is vrad correct for reference
                    if colname.startswith('vrad'):
                        # correct value
                        rdb_dict3[colname].append(np.nan)
                    # ---------------------------------------------------------
                    # if column is svrad correct for reference
                    elif colname.startswith('svrad'):
                        # correct value
                        rdb_dict3[colname].append(np.nan)
                    # ---------------------------------------------------------
                    # else we have a non vrad / svrad column - add as is
                    else:
                        rdb_dict3[colname].append(itable[colname][row])
    # ---------------------------------------------------------------------
    # report on number of files without reference
    wmsg = 'Number of references not present = {0}/{1}'
    log.warning(wmsg.format(len(no_ref_files), len(uwaves)))
    # loop around files with no reference
    for no_ref_file in no_ref_files:
        log.warning('\t- {0}'.format(no_ref_file))
    # ---------------------------------------------------------------------
    # convert rdb_dict3 to table
    # ---------------------------------------------------------------------
    rdb_table3 = Table()
    # loop around columns
    for colname in rdb_dict3.keys():
        # add to table
        rdb_table3[colname] = rdb_dict3[colname]
    # ---------------------------------------------------------------------
    # return rdb table
    return rdb_table3


def correct_rdb_drift(inst: InstrumentsType, rdb_table: Table,
                      drift_table: Table) -> Table:
    """
    Correct RDB table for drifts (where entry exists in both drift table
    and in rdb_table (based on KW_FILENAME keyword) when entry does not exist
    vrad and svrad are set to NaN

    :param inst: Instrument instance
    :param rdb_table: astropy.table.Table - the RDB 1 table per observation
    :param drift_table: astropy.table.Table - the drift table per observation

    :return: astropy.table.Table - the rdb per observation corrected for drift
             where a drift exists (else vrad and svrad are NaN)
    """
    # set function name
    _ = __NAME__ + '.make_drift_table()'
    # get tqdm
    tqdm = base.tqdm_module(inst.params['USE_TQDM'], log.console_verbosity)
    # -------------------------------------------------------------------------
    # storage for output table
    rdb_dict4 = dict()
    # fill columns with empty lists similar to rdb_table2
    for colname in rdb_table.colnames:
        rdb_dict4[colname] = []
    # -------------------------------------------------------------------------
    # get the time for cross-matching between the drift file and science
    timestamp = rdb_table['rjd']
    # round time stamp to 8 decimal places (to avoid rounding errors)
    timestamp = np.round(timestamp, 8)
    # round the drift_table rjd to 8 decimal places (to avoid rounding errors)
    drift_times = np.round(drift_table['rjd'], 8)
    # -------------------------------------------------------------------------
    # log progress
    log.info('Producing LBL RDB drift corrected table')
    # store vrad = NaN rows
    no_value = 0
    nan_vrad = dict()
    # loop around the wave files of this type
    for row in tqdm(range(len(timestamp))):
        # create a mask of all files that match in drift file
        file_mask = timestamp[row] == drift_times
        # ---------------------------------------------------------------------
        # deal with no files present - cannot correct drift
        if np.sum(file_mask) == 0:
            # keep track of the number of NaNs
            no_value += 1
            # loop around all columns
            for colname in rdb_dict4.keys():
                # -------------------------------------------------------------
                # if column is vrad correct for reference
                if colname.startswith('vrad'):
                    # correct value
                    rdb_dict4[colname].append(np.nan)
                # -------------------------------------------------------------
                # if column is svrad correct for reference
                elif colname.startswith('svrad'):
                    # correct value
                    rdb_dict4[colname].append(np.nan)
                # -------------------------------------------------------------
                # else we have a non vrad / svrad column - add as is
                else:
                    rdb_dict4[colname].append(rdb_table[colname][row])
        # ---------------------------------------------------------------------
        # else we have file(s) - use the first
        else:
            # get position in the drift table
            pos = np.where(file_mask)[0][0]
            # loop around all columns
            for colname in rdb_dict4.keys():
                # -------------------------------------------------------------
                # if column is vrad correct for reference
                if colname.startswith('vrad'):
                    # get vrad drift
                    vrad_drift = drift_table[colname][pos]
                    # keep track of the number of NaNs
                    if np.isnan(vrad_drift):
                        if colname in nan_vrad:
                            nan_vrad[colname] += 1
                        else:
                            nan_vrad[colname] = 1
                    # correct vrad
                    vrad_corr = rdb_table[colname][row] - vrad_drift
                    # correct value
                    rdb_dict4[colname].append(vrad_corr)
                # -------------------------------------------------------------
                # if column is svrad correct for reference
                elif colname.startswith('svrad'):
                    # get svrad drift
                    svrad_drift_2 = drift_table[colname][pos] ** 2
                    # get value
                    svrad_value_2 = rdb_table[colname][row] ** 2
                    # correct svrad
                    svrad_corr = np.sqrt(svrad_value_2 + svrad_drift_2)
                    # correct value
                    rdb_dict4[colname].append(svrad_corr)
                # -------------------------------------------------------------
                # else we have a non vrad / svrad column - add as is
                else:
                    rdb_dict4[colname].append(rdb_table[colname][row])
    # ---------------------------------------------------------------------
    # report on no values
    if no_value > 0:
        wmsg = '{0}/{1} row(s) have no drift value (set to Nan)'
        log.warning(wmsg.format(no_value, len(rdb_table)))
    # report on nan values in vrad columns
    for colname in nan_vrad:
        wmsg = '{0}/{1} rows(s) of {2} have NaN drift values'
        log.warning(wmsg.format(nan_vrad[colname], len(rdb_table), colname))
    # ---------------------------------------------------------------------
    # convert rdb_dict4 to table
    # ---------------------------------------------------------------------
    rdb_table4 = Table()
    # loop around columns
    for colname in rdb_dict4.keys():
        # add to table
        rdb_table4[colname] = rdb_dict4[colname]
    # ---------------------------------------------------------------------
    # return rdb table
    return rdb_table4


def check_rvtables(inst: InstrumentsType,
                   rvtable1: Table, rvtable2: Table,
                   file1: str, file2: str,
                   raise_exception: bool = True) -> bool:
    """
    Check that two rvtables are consistent (length and value of WAVE_START and
    WAVE_END)

    :param inst: Lbl Instrument instance
    :param rvtable1: astropy.Table - the first rv table to compare
    :param rvtable2: astropy.Table - the second rv table to compare
    :param file1: str - the path of the first file
    :param file2: str - the path of the second file
    :param raise_exception: bool - if True raises exception on failure

    :raises: LblException error on check failure (if raise_exception is True)

    :return: bool, True if passes, False otherwise
    """
    # Case 1: table are same length but wave start/wave end are different
    if len(rvtable1) == len(rvtable2):
        # match rows in file
        match1 = rvtable1['WAVE_START'] != rvtable2['WAVE_START']
        match2 = rvtable1['WAVE_END'] != rvtable2['WAVE_END']
        # if they both match
        if (np.sum(match1) + np.sum(match2)) == 0:
            return True
    # get object science and object comparison
    obj_sci = inst.params['OBJECT_SCIENCE']
    obj_comp =inst.params['OBJECT_COMPARISON']
    # error message
    emsg = (f'RV Tables line definitions do not match.'
            f'\n File1: {os.path.basename(file1)} Nlines={len(rvtable1)}'
            f'\n File2: {os.path.basename(file2)} Nlines={len(rvtable2)}'
            f'\n\tPlease remove all lbl.fits files for  '
            f'{obj_sci}_{obj_comp} files and re-run lbl_compute '
            f'for OBJECT_SCIENCE={obj_sci} OBJECT_COMPARISON={obj_comp}')
    if raise_exception:
        raise LblException(emsg)
    # other wise log a warning and return False
    log.warning(emsg)
    return False


# =============================================================================
# Template and Mask functions
# =============================================================================
def check_data_type(data_type: Optional[str]):
    """
    Check the data type is correct - must be SCIENCE or FP or LFC

    param data_type: str or None, the data type set by user

    :return: None, just raises error if incorrect
    """
    if data_type in [None, 'None', '', 'Null']:
        emsg = ('DATA_TYPE must be SCIENCE or FP or LFC. '
                'DATA_TYPE currently unset')
        raise base_classes.LblException(emsg)

    if data_type not in ['SCIENCE', 'FP', 'LFC']:
        emsg = ('DATA_TYPE must be SCIENCE or FP or LFC. '
                'DATA_TYPE = {0}').format(data_type)
        raise base_classes.LblException(emsg)


def get_stellar_models(inst: InstrumentsType, model_dir: str
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get the stellar models required for this instrument / observation
    (based on params and the get_stellar_model_format_dict from the instrument)

    :param inst: instrument class instance
    :param model_dir: str, the model directory path

    :return: tuple, 1. np.ndarray: the model wave map and 2. np.ndarray: the
             model spectrum to be used
    """
    # get parameters from instrument class
    params = inst.params
    # -------------------------------------------------------------------------
    # get stellar model wave url
    wave_url = params['STELLAR_WAVE_URL']
    # get stellar model wave file
    wavefile = params['STELLAR_WAVE_FILE']
    # get stellar model url
    model_url = params['STELLAR_MODEL_URL']
    # get stellar model file
    modelfile = params['STELLAR_MODEL_FILE']
    # -------------------------------------------------------------------------
    # get instrument specific format dictionary
    fkwargs = inst.get_stellar_model_format_dict(params)
    # -------------------------------------------------------------------------
    # get the full download links
    wavefile_url = (wave_url + wavefile).format(**fkwargs)
    modelfile_url = (model_url + modelfile).format(**fkwargs)
    # -------------------------------------------------------------------------
    # get the full wave output file and model output file, in models/phoenix
    out_wavefile = io.model_path(str(model_dir), 'phoenix',
                                 wavefile.format(**fkwargs))
    out_model = io.model_path(str(model_dir), 'phoenix',
                              modelfile.format(**fkwargs))
    # -------------------------------------------------------------------------
    # the sources, in order: LBL's mirror, then the original site. The mirror
    #   has the same paths from HiResFITS/ on, under STELLAR_MIRROR_URL, and
    #   its files (trimmed and gzipped) have their own names. A wave file and
    #   a model always come from the same source: trimmed and untrimmed files
    #   differ in length, and the two are paired by index
    sources = []
    mirror_url = params.get('STELLAR_MIRROR_URL', None)
    mirror_suffix = params.get('STELLAR_MIRROR_SUFFIX', None)
    anchor = 'HiResFITS/'
    if (mirror_url not in (None, '', 'None') and mirror_suffix
            and anchor in wavefile_url and anchor in modelfile_url):
        pair = []
        for url in (wavefile_url, modelfile_url):
            folder, name = url[url.index(anchor):].rsplit('/', 1)
            name = name.replace('.fits', mirror_suffix)
            pair += [mirror_url.rstrip('/') + '/' + folder + '/' + name,
                     io.model_path(str(model_dir), 'phoenix', name)]
        sources.append(['the mirror'] + pair)
    sources.append(['the original site', wavefile_url, out_wavefile,
                    modelfile_url, out_model])
    # -------------------------------------------------------------------------
    # a pair already on disk is used as it is, whichever source it came from
    chosen = None
    for source in sources:
        if os.path.exists(source[2]) and os.path.exists(source[4]):
            chosen = source
            msg = 'Found model wave file and spectrum. \n\t{0}\n\t{1}'
            log.general(msg.format(source[2], source[4]))
            break
    # otherwise the first source that has both files
    errors = []
    for source in sources if chosen is None else []:
        name, wave_src, wave_out, model_src, model_out = source
        try:
            for url, out in ((wave_src, wave_out), (model_src, model_out)):
                if not os.path.exists(out):
                    msg = 'Downloading model file from {0}. \n\t{1}'
                    log.general(msg.format(name, url))
                    wget.download(url, out=out)
        except Exception as exc:                              # noqa: BLE001
            errors.append('{0}: {1}: {2}'.format(name, type(exc).__name__,
                                                  exc))
            log.warning('Could not get the stellar model from ' + errors[-1])
            continue
        chosen = source
        break
    if chosen is None:
        emsg = 'The stellar model could not be downloaded:\n\t{0}'
        raise LblException(emsg.format('\n\t'.join(errors)))
    # -------------------------------------------------------------------------
    # load the model wave file and the model spectrum
    m_wavemap = io.load_fits(chosen[2])
    m_spectrum = io.load_fits(chosen[4])
    # -------------------------------------------------------------------------
    # model wavemap is in Angstrom -> convert to nm
    m_wavemap = m_wavemap / 10.0
    # -------------------------------------------------------------------------
    # return the wavefile and model file to be used
    return m_wavemap, m_spectrum


def find_mask_lines(inst: InstrumentsType, template_table: Table) -> Table:
    """
    Get the mask lines from the template data

    :param inst:
    :param template_table:
    :return:
    """
    # get tqdm
    tqdm = base.tqdm_module(inst.params['USE_TQDM'], log.console_verbosity)
    # get the wave and flux vectors for the tempalte
    t_wave = np.array(template_table['wavelength'])

    # -------------------------------------------------------------------------
    if not inst.params['USE_SAVGOL_TEMPLATE']:
        t_flux = np.array(template_table['flux'])
        # smooth the spectrum to avoid lines that coincide with small-scale noise
        #   excursion: the mean of the 5 points centred on each point
        t_flux_tmp = np.zeros_like(t_flux)
        for offset in range(-2, 3):
            t_flux_tmp += np.roll(t_flux, offset)
        t_flux = t_flux_tmp / 5.0
        # find the first and second derivative of the flux
        dflux = np.gradient(t_flux)
        ddflux = np.gradient(dflux)
    else:
        t_flux = np.array(template_table['flux_savgol_d0'])
        dflux = np.array(template_table['flux_savgol_d1'])
        ddflux = np.array(template_table['flux_savgol_d2'])
    # -------------------------------------------------------------------------
    with warnings.catch_warnings(record=True) as _:
        t_snr = t_flux / template_table['rms']
        # remove infinite values
        t_snr[np.isinf(t_snr)] = np.nan
    # -------------------------------------------------------------------------
    # lines are regions there is a sign change in the derivative of the flux
    #   between points i and i + 1; we also have some checks for NaNs, with
    #   the second derivative at i, where the weight is read
    cond1 = np.sign(dflux[1:]) != np.sign(dflux[:-1])
    cond2 = np.isfinite(ddflux[:-1])
    cond3 = np.isfinite(dflux[1:])
    cond4 = np.isfinite(dflux[:-1])
    # get the position where all these condition are True
    line = np.where(cond1 & cond2 & cond3 & cond4)[0]
    # -------------------------------------------------------------------------
    # create vectors for the outputs
    # start of a line
    ll_mask_s = np.zeros_like(line, dtype=float)
    # end of a line
    ll_mask_e = np.zeros_like(line, dtype=float)
    # depth of line relative to continuum
    depth = np.zeros_like(line, dtype=float)
    # -------------------------------------------------------------------------
    # the weight is the second derivative of the flux. The sharper the line,
    # the more weight we give it
    # weight of the line is not used in LBL but nice to document
    w_mask = ddflux[line]
    f_mask = t_flux[line]
    snr_mask = t_snr[line]
    # -------------------------------------------------------------------------
    # find the bits of continuum on either side of line and find depth
    #    relative to that
    with warnings.catch_warnings(record=True) as _:
        depth[1:-1] = 1 - f_mask[1:-1] / (0.5 * (f_mask[0:-2] + f_mask[2:]))
    # -------------------------------------------------------------------------
    # print progress
    log.general('Finding mask lines')
    # loop around each line and populate the start and ends of the line
    for it in tqdm(range(len(line))):
        # get pixel start and end
        start, end = line[it], line[it] + 2
        # ---------------------------------------------------------------------
        # we perform a linear interpolation to find the exact wavelength
        # where the derivatives goes to zero
        coeffs = np.polyfit(dflux[start:end], t_wave[start:end], 1)
        # we only want the center
        wave_cent = coeffs[1]
        # ---------------------------------------------------------------------
        # set the start equal to the center of the line
        ll_mask_s[it] = wave_cent
        # ---------------------------------------------------------------------
        # set the end equal to the center of the line
        ll_mask_e[it] = wave_cent
    # -------------------------------------------------------------------------
    # store in a table for on going use
    table = Table()
    table['ll_mask_s'] = np.array(ll_mask_s)
    table['ll_mask_e'] = np.array(ll_mask_e)
    table['w_mask'] = np.array(w_mask)
    table['value'] = np.array(f_mask)
    table['depth'] = np.array(depth)
    table['line_snr'] = abs(depth * snr_mask)
    # return the mask table
    return table


def template_uncertainty(inst: InstrumentsType, template_table: Table,
                         template_hdr: io.LBLHeader) -> np.ndarray:
    """
    Uncertainty of each point of the template

    The template flux is the median of nbin binned spectra (nbin is the number
    of files of the template, capped at TEMPLATE_MEDBINMAX) and the rms column
    is (p84 - p16) / 2 of these spectra, which is their standard deviation, so
    the uncertainty of the median is sqrt(pi / 2) rms / sqrt(nbin)

    :param inst: Instrument instance
    :param template_table: astropy Table, the template
    :param template_hdr: io.LBLHeader, the header of the template

    :return: np.ndarray, the uncertainty of each point of the template
    """
    # number of files the template was made of
    nfiles = template_hdr.get_hkey(inst.params['KW_NTFILES'], dtype=int)
    # they are stacked in at most TEMPLATE_MEDBINMAX bins (lbl_template)
    nbin = int(min(inst.params['TEMPLATE_MEDBINMAX'], nfiles))
    # sqrt(pi / 2): uncertainty of a median vs uncertainty of a mean
    median_to_mean = np.sqrt(np.pi / 2)
    # the uncertainty of the median of the nbin binned spectra
    return median_to_mean * np.array(template_table['rms']) / np.sqrt(nbin)


def savgol_window_of_template(inst: InstrumentsType,
                              template_table: Table) -> int:
    """
    Width of the savgol window lbl_template applied to this template: one
    resolution element of the instrument, in points of the grid of the
    template (as calculate_savgol_template computes it)

    The resolution comes from the parameters of the instrument
    (APPROX_RESOLUTION) and the dispersion (the step of the grid, in velocity)
    from the template itself. As a safety net the window is also measured on
    the template (it keeps both the raw and the filtered flux, so the window
    that turns one into the other is the one that was used) and a warning is
    given if the two disagree.

    :param inst: Instrument instance
    :param template_table: astropy Table, the template

    :return: int, the width of the window [points]
    """
    # the wavelength grid of the template is at constant velocity: its step
    wavegrid = np.array(template_table['wavelength'])
    dispersion = mp.nanmedian(np.diff(np.log(wavegrid))) * speed_of_light_ms
    # one resolution element of the instrument, in points of that grid
    resolution_element = speed_of_light_ms / inst.params['APPROX_RESOLUTION']
    window = int(np.round(resolution_element / dispersion))
    # the window must have a centre
    if window % 2 == 0:
        window += 1
    # -------------------------------------------------------------------------
    # safety net: the window that the template itself says was used
    # -------------------------------------------------------------------------
    measured = measure_savgol_window(template_table)
    if measured != window:
        wmsg = ('The resolution gives a savgol window of {0} points but the '
                'template was filtered with {1} points: using {1}')
        log.warning(wmsg.format(window, measured))
        window = measured
    # print progress
    msg = ('Template: dispersion {0:.2f} km/s, resolution element {1:.2f} '
           'km/s, savgol window {2} points')
    margs = [dispersion / 1000, resolution_element / 1000, window]
    log.general(msg.format(*margs))
    # return the window
    return window


def measure_savgol_window(template_table: Table, max_window: int = 41,
                          max_points: int = 100000) -> int:
    """
    Width of the savgol window lbl_template used, measured on the template

    The template keeps both the raw flux and the filtered one
    (flux_savgol_d0). The filter is fully defined by the width of its window,
    so the widths are tried one by one and the one that turns the raw flux
    into the filtered flux is the one that was used: it reproduces it to the
    rounding of the numbers while the others are off by orders of magnitude.

    The test is done on the longest run of points without a hole, because
    around the holes the coefficients are recomputed to ignore the NaNs.

    :param template_table: astropy Table, the template
    :param max_window: int, the largest window tried [points]
    :param max_points: int, how many points of the template to use

    :return: int, the width of the window [points]
    """
    flux = np.array(template_table['flux'])
    filtered = np.array(template_table['flux_savgol_d0'])
    # the longest run of points where both are finite
    finite = np.isfinite(flux) & np.isfinite(filtered)
    steps = np.diff(np.concatenate([[0], finite.astype(int), [0]]))
    starts, ends = np.flatnonzero(steps > 0), np.flatnonzero(steps < 0)
    longest = int(np.argmax(ends - starts))
    start = starts[longest]
    end = int(min(ends[longest], start + max_points))
    flux, filtered = flux[start:end], filtered[start:end]
    # scale of the variations of the template, to judge the residuals
    scale = np.std(filtered)
    # try every odd window
    best_window, best_residual = 0, np.inf
    for window in range(3, max_window + 1, 2):
        _, coeffs = mp.gaussian_weighted_savgol_coeffs(window, 3, 0)
        half_window = len(coeffs) // 2
        padded = np.pad(flux, half_window, mode='reflect')
        trial = np.convolve(padded, coeffs[::-1], mode='valid')
        # the edges of the chunk are ignored (the padding is not LBL's)
        residual = np.std((trial - filtered)[half_window:-half_window]) / scale
        if residual < best_residual:
            best_window, best_residual = window, residual
    # return the best window
    return best_window


def derivative_uncertainty(sigma_template: np.ndarray,
                           coeffs: np.ndarray) -> np.ndarray:
    """
    Uncertainty of the savgol derivative of the template, point by point

    The savgol filter is linear: the derivative at a point is a fixed
    combination of the fluxes around it, with the coefficients of the filter,
    so its variance is the sum of the variances of these fluxes times the
    square of the coefficients.

    The points of a template are not independent (its grid oversamples the
    pixels of the spectrograph, so the noise is correlated), so this is a
    lower bound of the true noise, by a factor of about 1.2 to 2. This is what
    MASK_EDGE_NOISE_FACTOR is for.

    :param sigma_template: np.ndarray, the uncertainty of each point
    :param coeffs: np.ndarray, the coefficients of the derivative

    :return: np.ndarray, the uncertainty of the derivative at each point
    """
    # points without an uncertainty (NaN) do not contribute
    variance = np.where(np.isfinite(sigma_template), sigma_template ** 2, 0.0)
    # sum of variance * coefficient^2 over the window, at every point
    sigma_deriv = np.sqrt(np.convolve(variance, coeffs[::-1] ** 2,
                                      mode='same'))
    # give back the NaNs where the template has no uncertainty
    sigma_deriv[~np.isfinite(sigma_template)] = np.nan
    # return the uncertainty of the derivative
    return sigma_deriv


def significant_extrema(wavegrid: np.ndarray, flux: np.ndarray,
                        dflux: np.ndarray, sigma_dflux: np.ndarray,
                        nsig: float) -> Tuple[np.ndarray, np.ndarray,
                                              np.ndarray]:
    """
    Local maxima and minima of the template where the derivative is
    significant on both sides

    Walking along the spectrum, the sign of the significant derivative is
    followed: while z = dflux / sigma_dflux stays between -nsig and +nsig
    nothing is decided (this is where the noise wiggles live). When z goes
    from above +nsig to below -nsig, the flux was significantly rising and is
    now significantly falling: there is a maximum in between. The other way
    round gives a minimum. Maxima and minima therefore alternate, as the rest
    of LBL expects.

    :param wavegrid: np.ndarray, the wavelength of the template [nm]
    :param flux: np.ndarray, the (savgol) flux of the template
    :param dflux: np.ndarray, the savgol first derivative
    :param sigma_dflux: np.ndarray, its uncertainty
    :param nsig: float, the significance required [sigma]

    :return: tuple, 1. the index of each extremum (the point left of the zero
             crossing of the derivative), 2. its wavelength [nm], 3. its kind
             (+1 maximum, -1 minimum)
    """
    # infinite or NaN where sigma_dflux is zero, a hole as below
    with warnings.catch_warnings(record=True) as _:
        zvalues = dflux / sigma_dflux
    # the template has holes (NaN): an extremum is never declared across one
    valid = np.isfinite(zvalues) & np.isfinite(flux)
    # storage for the outputs
    indices, wavelengths, kinds = [], [], []
    # sign of the last significant derivative, and where it was seen
    last_sign, last_position = 0, 0
    # walk along the spectrum
    for position in range(len(zvalues)):
        # a hole resets the walk: the two sides of it cannot be paired
        if not valid[position]:
            last_sign, last_position = 0, position
            continue
        # is the derivative significant here, and of which sign?
        if zvalues[position] > nsig:
            sign = 1
        elif zvalues[position] < -nsig:
            sign = -1
        else:
            # not significant: nothing to decide, keep walking
            continue
        # a change of significant sign means there is an extremum between
        #   last_position and position: +1 then -1 is a maximum, -1 then +1
        #   is a minimum
        if last_sign != 0 and sign != last_sign:
            kind = 1 if last_sign > 0 else -1
            iout, wout = locate_extremum(wavegrid, flux, dflux, last_position,
                                         position, kind)
            indices.append(iout)
            wavelengths.append(wout)
            kinds.append(kind)
        # remember where the derivative was last significant
        last_sign, last_position = sign, position
    # return the extrema
    return np.array(indices), np.array(wavelengths), np.array(kinds)


def locate_extremum(wavegrid: np.ndarray, flux: np.ndarray,
                    dflux: np.ndarray, start: int, end: int,
                    kind: int) -> Tuple[int, float]:
    """
    Position of an extremum lying between two points

    The extremum is where the derivative crosses zero. Between start and end
    the derivative may cross zero several times on noise, so the crossing next
    to the highest point of the flux (for a maximum; the lowest for a minimum)
    is taken, and the exact wavelength comes from a linear interpolation of
    the derivative between the two points around that crossing (the same
    interpolation as find_mask_lines).

    :param wavegrid: np.ndarray, the wavelength of the template [nm]
    :param flux: np.ndarray, the (savgol) flux of the template
    :param dflux: np.ndarray, the savgol first derivative
    :param start: int, the last point where the derivative was significant
                  with the sign it had before the extremum
    :param end: int, the first point where it is significant with the other
                sign
    :param kind: int, +1 for a maximum, -1 for a minimum

    :return: tuple, 1. the index of the point left of the zero crossing,
             2. the wavelength of the extremum [nm]
    """
    # the highest (maximum) or lowest (minimum) point of the flux in between
    if kind > 0:
        peak = start + int(np.argmax(flux[start:end + 1]))
    else:
        peak = start + int(np.argmin(flux[start:end + 1]))
    # the zero crossing is between peak and peak + 1 if the derivative still
    #   has the sign it had before the extremum, otherwise between peak - 1
    #   and peak
    if peak < len(dflux) - 1 and np.sign(dflux[peak]) == kind:
        index = peak
    else:
        index = max(peak - 1, start)
    # linear interpolation of the wavelength where the derivative is zero
    left, right = dflux[index], dflux[index + 1]
    if np.sign(left) != np.sign(right):
        slope = (wavegrid[index + 1] - wavegrid[index]) / (right - left)
        return index, wavegrid[index] - left * slope
    # no crossing (the derivative can be flat): take the peak itself
    return index, wavegrid[peak]


def find_mask_lines_significant(inst: InstrumentsType, template_table: Table,
                                template_hdr: io.LBLHeader) -> Table:
    """
    Get the mask lines at the significant extrema of the template

    Used instead of find_mask_lines() when MASK_SIGNIFICANT_EDGES is True.
    find_mask_lines() puts a line edge at every sign change of the derivative
    of the template: where the template is noisy the derivative crosses zero
    on noise alone, and most edges are noise. Here an extremum is kept only
    where the derivative is significant on both sides of it, at
    MASK_EDGE_NSIG sigma of its propagated uncertainty.

    The threshold adapts on its own to the quality of the template: with
    MASK_EDGE_NSIG = 3, on a template of 98 HARPS-N spectra of an F star 59%
    of the extrema are removed, while on a template of 971 SPIRou spectra of
    an M dwarf (SNR of about 1400 per point) only 7% are, because there
    nearly every extremum is a real feature of the star.

    The weight cut of lbl_mask must not be applied to these lines: the
    extrema are already significant, and that cut removes the strongest lines
    of the star (their second derivative is the largest of all).

    :param inst: Instrument instance
    :param template_table: astropy Table, the template
    :param template_hdr: io.LBLHeader, the header of the template

    :return: astropy Table, the table of lines
    """
    # get the wave and flux vectors of the template, and its derivatives
    #   (the savgol derivatives, computed by lbl_template)
    t_wave = np.array(template_table['wavelength'])
    t_flux = np.array(template_table['flux_savgol_d0'])
    dflux = np.array(template_table['flux_savgol_d1'])
    ddflux = np.array(template_table['flux_savgol_d2'])
    t_rms = np.array(template_table['rms'])
    # -------------------------------------------------------------------------
    # uncertainty of the derivative of the template
    # -------------------------------------------------------------------------
    # uncertainty of each point of the template
    sigma_template = template_uncertainty(inst, template_table, template_hdr)
    if 'eflux_savgol_d1' in template_table.colnames:
        # the template gives it (TEMPLATE_METHOD = BSD: the uncertainty of
        #   the slope of its local polynomials, fitted on the pixels)
        sigma_dflux = np.array(template_table['eflux_savgol_d1'])
    else:
        # the window of the savgol filter lbl_template applied, and the
        #   coefficients of its first derivative
        window = savgol_window_of_template(inst, template_table)
        _, coeffs = mp.gaussian_weighted_savgol_coeffs(window, 3, 1)
        sigma_dflux = derivative_uncertainty(sigma_template, coeffs)
    # times MASK_EDGE_NOISE_FACTOR
    sigma_dflux = sigma_dflux * inst.params['MASK_EDGE_NOISE_FACTOR']
    # print the quality of the template
    with warnings.catch_warnings(record=True) as _:
        msg = 'Template SNR: {0:.0f} per point (median)'
        log.general(msg.format(mp.nanmedian(t_flux / sigma_template)))
    # -------------------------------------------------------------------------
    # the significant extrema
    # -------------------------------------------------------------------------
    # print progress
    log.general('Finding the significant mask lines')
    # walk along the spectrum
    nsig = inst.params['MASK_EDGE_NSIG']
    line, wave_cent, kind = significant_extrema(t_wave, t_flux, dflux,
                                                sigma_dflux, nsig)
    # print how many lines we have
    msg = '\t{0} significant extrema at {1:.1f} sigma ({2} maxima, {3} minima)'
    margs = [len(line), nsig, int(np.sum(kind > 0)), int(np.sum(kind < 0))]
    log.general(msg.format(*margs))
    # -------------------------------------------------------------------------
    # the line table, with the same columns as find_mask_lines
    # -------------------------------------------------------------------------
    # the flux at each extremum
    f_mask = t_flux[line]
    # depth of each line relative to the extrema on either side of it
    depth = np.zeros_like(line, dtype=float)
    with warnings.catch_warnings(record=True) as _:
        depth[1:-1] = 1 - f_mask[1:-1] / (0.5 * (f_mask[0:-2] + f_mask[2:]))
    # the weight is the second derivative of the flux (the sharper the line,
    #   the more weight we give it). Its sign says what the extremum is:
    #   w_mask > 0 for the minima (the lines), w_mask < 0 for the maxima
    #   (the edges of the lines)
    w_mask = np.abs(ddflux[line]) * (-kind)
    # the signal to noise of the line
    with warnings.catch_warnings(record=True) as _:
        snr_mask = f_mask / t_rms[line]
        snr_mask[np.isinf(snr_mask)] = np.nan
    # store in a table for on going use
    table = Table()
    table['ll_mask_s'] = np.array(wave_cent)
    table['ll_mask_e'] = np.array(wave_cent)
    table['w_mask'] = np.array(w_mask)
    table['value'] = np.array(f_mask)
    table['depth'] = np.array(depth)
    table['line_snr'] = abs(depth * snr_mask)
    # return the mask table
    return table


#: a mask line whose weight is more than this many times the median is cut:
#:   10 for the lines between maxima, 50 for the significant extrema, whose
#:   strongest real lines reach about 30 (masks of PROXIMA, GJ1 and HD 189733,
#:   NIRPS: what is above 50 is, but for one line, at the noisy red end
#:   beyond 1820 nm, up to 33 000 times the median)
MASK_WEIGHT_MAX = 10.0
MASK_WEIGHT_MAX_SIGNIFICANT = 50.0


def cut_excessive_weights(line_table: Table, significant: bool):
    """
    A mask's lines less those of excessive weight: more than
    MASK_WEIGHT_MAX_SIGNIFICANT (significant extrema) or MASK_WEIGHT_MAX
    (lines between maxima) times the median absolute weight. Such a weight
    is a spike of the template, not a line, and would take the mask.

    :param line_table: astropy Table, the lines (w_mask)
    :param significant: bool, whether the lines are significant extrema

    :return: (the table kept, how many lines were cut, the limit)
    """
    weight = np.abs(np.asarray(line_table['w_mask'], dtype=float))
    limit = (MASK_WEIGHT_MAX_SIGNIFICANT if significant
             else MASK_WEIGHT_MAX) * np.nanmedian(weight)
    keep = weight < limit
    return line_table[keep], int(np.sum(~keep)), float(limit)


#: the template against the model: a grid step of 0.5 km/s, the model
#:   smoothed to 3 km/s FWHM, both high-passed over 100 km/s, a template
#:   sample whose high-passed ln f is beyond 0.5 not used
SYSVEL_STEP_KMS = 0.5
SYSVEL_MODEL_FWHM_KMS = 3.0
SYSVEL_HIGHPASS_KMS = 100.0
SYSVEL_CLIP = 0.5


def template_systemic_velocity(t_wave: np.ndarray, t_flux: np.ndarray,
                               m_wavemap: np.ndarray, m_spectrum: np.ndarray,
                               dv_max: float = 200.0, bands=None):
    """
    The velocity of the star of a template against a model spectrum at
    rest, from the cross-correlation of their fluxes: both in ln(flux) on
    a grid uniform in ln(wavelength) of SYSVEL_STEP_KMS, high-passed (less
    a running median over SYSVEL_HIGHPASS_KMS), the model smoothed to
    SYSVEL_MODEL_FWHM_KMS. Only the nominal photometric bandpasses count
    (astro.bands: u g r i z y J H K), so that the telluric bands between
    them and a template's noisy ends outside them (NIRPS beyond 1809 nm)
    have no say; within them, the template's missing samples and those
    whose high-passed ln f is beyond SYSVEL_CLIP (a deep telluric line, a
    spike) count for nothing. Every shift at once by FFT, the peak refined by a
    parabola through its three highest points. Positive: the template's
    lines are redshifted against the model's.

    The whole template is used rather than the mask's lines: the mask of
    significant extrema holds many minima that are noise or blends, and
    weighs each by its second derivative, so that a few spikes of a
    template's noisy end (PROXIMA, NIRPS: three lines near 1830 nm with
    hundreds to tens of thousands of times the median weight) made the
    lines' CCF a comb of equal dips, and the velocity +157 km/s instead of
    the star's -21.

    :param t_wave, t_flux: the template [nm] (NaN where it has none)
    :param m_wavemap, m_spectrum: the model [nm], at rest
    :param dv_max: float, the shifts searched, +-dv_max km/s
    :param bands: list of astro.Band, the bandpasses used (astro.bands)

    :return: (velocity [km/s], the velocities and the CCF normalised to
             1 at its peak, the peak's significance in robust sigmas)
    """
    t_wave = np.asarray(t_wave, dtype=float)
    t_flux = np.asarray(t_flux, dtype=float)
    good = np.isfinite(t_wave) & np.isfinite(t_flux) & (t_flux > 0)
    lo = max(np.min(t_wave[good]), np.min(m_wavemap))
    hi = min(np.max(t_wave[good]), np.max(m_wavemap))
    reference = sysvel_reference(lo, hi, m_wavemap, m_spectrum, bands=bands)
    return sysvel_ccf(t_wave, t_flux, reference, dv_max=dv_max)


def sysvel_reference(lo: float, hi: float, m_wavemap: np.ndarray,
                     m_spectrum: np.ndarray, bands=None) -> Dict[str, Any]:
    """
    The model of template_systemic_velocity, made ready once for the CCF of
    any number of spectra on lo to hi [nm]: the grid uniform in
    ln(wavelength) of SYSVEL_STEP_KMS, the model's ln(flux) there smoothed to
    SYSVEL_MODEL_FWHM_KMS and high-passed (less a running median over
    SYSVEL_HIGHPASS_KMS), and the samples within the photometric bands

    :return: dict(grid, step, model, inband)
    """
    from scipy.ndimage import gaussian_filter1d, median_filter
    step = np.arctanh(SYSVEL_STEP_KMS / mp.speed_of_light)
    grid = np.exp(np.arange(np.log(lo), np.log(hi), step))
    model = np.interp(grid, m_wavemap, np.log(np.clip(m_spectrum, 1e-30,
                                                      None)))
    model = gaussian_filter1d(model, SYSVEL_MODEL_FWHM_KMS / 2.3548
                              / SYSVEL_STEP_KMS)
    window = int(SYSVEL_HIGHPASS_KMS / SYSVEL_STEP_KMS) | 1
    model = model - median_filter(model, window, mode='nearest')
    inband = np.zeros(grid.size, dtype=bool)
    for band in (astro.bands if bands is None else bands):
        inband |= (grid >= band.minimum) & (grid <= band.maximum)
    if not inband.any():
        raise LblException('the template has no sample in a photometric '
                           'band')
    model -= np.mean(model)
    return dict(grid=grid, step=step, model=model, inband=inband,
                window=window)


def sysvel_ccf(t_wave: np.ndarray, t_flux: np.ndarray,
               reference: Dict[str, Any], dv_max: float = 200.0):
    """
    The velocity of a spectrum (or a template) against the model of
    sysvel_reference, as template_systemic_velocity measures it: the
    spectrum's ln(flux) on the reference's grid, high-passed, its missing
    samples, those beyond SYSVEL_CLIP, outside its own range or outside the
    photometric bands counting for nothing; every shift at once by FFT, the
    peak refined by a parabola through its three highest points. Positive:
    the spectrum's lines are redshifted against the model's.

    :return: (velocity [km/s], the velocities and the CCF normalised to 1 at
             its peak, the peak's significance in robust sigmas)
    """
    from scipy.ndimage import median_filter
    grid, step = reference['grid'], reference['step']
    t_wave = np.asarray(t_wave, dtype=float)
    t_flux = np.asarray(t_flux, dtype=float)
    good = np.isfinite(t_wave) & np.isfinite(t_flux) & (t_flux > 0)
    # the spectrum, and where it has a sample on both sides of the grid's
    #   (a gap is not bridged); the grid beyond its ends counts for nothing
    order = np.argsort(t_wave[good])
    tw, tl = t_wave[good][order], np.log(t_flux[good][order])
    tmpl = np.interp(grid, tw, tl)
    idx = np.clip(np.searchsorted(tw, grid), 1, tw.size - 1)
    gap = (tw[idx] - tw[idx - 1]) / grid > 3 * step
    gap |= (grid < tw[0]) | (grid > tw[-1])
    tmpl = tmpl - median_filter(tmpl, reference['window'], mode='nearest')
    bad = gap | (np.abs(tmpl) > SYSVEL_CLIP) | ~reference['inband']
    tmpl[bad] = 0.0
    if not np.any(~bad):
        raise LblException('the spectrum has no usable sample in a '
                           'photometric band')
    tmpl[~bad] -= np.mean(tmpl[~bad])
    model = reference['model']
    size = 1 << int(np.ceil(np.log2(2 * grid.size)))
    corr = np.fft.irfft(np.fft.rfft(tmpl, size)
                        * np.conj(np.fft.rfft(model, size)), size)
    nlag = int(np.ceil(np.arctanh(dv_max / mp.speed_of_light) / step))
    lags = np.arange(-nlag, nlag + 1)
    ccf = corr[lags % size]
    k = int(np.argmax(ccf))
    if 0 < k < lags.size - 1:
        y0, y1, y2 = ccf[k - 1], ccf[k], ccf[k + 1]
        frac = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    else:
        frac = 0.0
    velocity = mp.speed_of_light * np.tanh((lags[k] + frac) * step)
    dvs = mp.speed_of_light * np.tanh(lags * step)
    spread = 1.4826 * np.median(np.abs(ccf - np.median(ccf)))
    signif = (ccf[k] - np.median(ccf)) / spread if spread > 0 else np.nan
    return float(velocity), dvs, ccf / ccf[k], float(signif)


def mask_systemic_velocity(inst: InstrumentsType, line_table: Table,
                           m_wavemap: np.ndarray,
                           m_spectrum: np.ndarray,
                           template_table: Optional[Table] = None) -> float:
    """
    Measure the systemic velocity of a mask compared to a model: from the
    template's flux against the model when the template is given
    (template_systemic_velocity), from the mask's lines otherwise

    :param inst: the instrument class
    :param line_table: astropy table, the table of lines
    :param m_wavemap: np.ndarray, the 1D model wave map
    :param m_spectrum: np.ndarray, the 1D model flux spectrum
    :param template_table: astropy table, the template (wavelength, flux)

    :return: float, the systemic velocity
    """
    if template_table is not None:
        sys_vel, dvs, ccf, signif = template_systemic_velocity(
            template_table['wavelength'], template_table['flux'], m_wavemap,
            m_spectrum)
        msg = ('System velocity for {0} is {1:.3f} km/s (the template '
               'against the model, the peak at {2:.1f} sigma)')
        log.general(msg.format(inst.params['OBJECT_COMPARISON'], sys_vel,
                               signif))
        if not signif > 5:
            wmsg = ('The template correlates poorly with the model ({0:.1f} '
                    'sigma): its systemic velocity, {1:.3f} km/s, is '
                    'doubtful')
            log.warning(wmsg.format(signif, sys_vel))
        # the plot shows a dip at the velocity, as the lines' CCF did
        plot.mask_plot_ccf(inst, dvs, 1.0 - ccf, sys_vel)
        return sys_vel
    # get tqdm
    tqdm = base.tqdm_module(inst.params['USE_TQDM'], log.console_verbosity)
    # create a spline of the model spectrum
    smodel = mp.iuv_spline(m_wavemap, m_spectrum)
    # get the center of the lines
    wave_cent = 0.5 * (line_table['ll_mask_s'] + line_table['ll_mask_e'])
    # get a dv range to search across
    dvs = np.arange(-200, 200 + 0.5, 0.5)
    # work out the negative mask
    neg_mask = line_table['w_mask'] > 0
    # get the negative masked vectors
    weight_tmp = line_table['w_mask'][neg_mask]
    wave_tmp = wave_cent[neg_mask]
    # -------------------------------------------------------------------------
    # print progress
    log.general('Calculating CCF for each DV element')
    # storage for the CCF outputs
    ccf = np.zeros_like(dvs)
    # calculate the CCF for each dv element
    for it in tqdm(range(len(dvs))):
        # get the wave grid at this rv element
        wave_it = mp.doppler_shift(wave_tmp, dvs[it] * 1000)
        # get the model on this wave grid
        model_it = smodel(wave_it)
        # calculate the ccf (just the sum of weights * model)
        ccf[it] = np.sum(weight_tmp * model_it)
    # robust polyfit on the ccf
    ccf_coeffs = mp.robust_polyfit(dvs, ccf, 3, 5)
    # remove gradients in the ccf
    ccf = ccf / np.polyval(ccf_coeffs[0], dvs)
    # -------------------------------------------------------------------------
    # find the exact position of the minimum
    pix_min = int(np.argmin(ccf))
    if pix_min in (0, len(dvs) - 1):
        # a minimum on an edge of the range has no point on one side to fit
        #   a parabola through: the velocity is that edge (the mask is
        #   shifted by it and its header carries it, so the two agree)
        sys_vel = float(dvs[pix_min])
        wmsg = ('The CCF of the mask against the model has its minimum on '
                'the edge of the {0:.0f} to {1:.0f} km/s range: systemic '
                'velocity set to {2:.0f} km/s')
        log.warning(wmsg.format(dvs[0], dvs[-1], sys_vel))
    else:
        pstart, pend = pix_min - 1, pix_min + 2
        # fit a quadratic
        fit_coeffs = np.polyfit(dvs[pstart:pend], ccf[pstart:pend], 2)
        # work out the systemic velocity
        sys_vel = -0.5 * fit_coeffs[1] / fit_coeffs[0]
    # display system velocity
    msg = 'System velocity for {0} is {1:.3f} km/s'
    log.general(msg.format(inst.params['OBJECT_COMPARISON'], sys_vel))
    # -------------------------------------------------------------------------
    # ccf plot
    plot.mask_plot_ccf(inst, dvs, ccf, sys_vel)
    # -------------------------------------------------------------------------
    # return the systemic velocity
    return sys_vel


# =============================================================================
# Start of code
# =============================================================================
if __name__ == "__main__":
    # print hello world
    print('Hello World')

# =============================================================================
# End of code
# =============================================================================
