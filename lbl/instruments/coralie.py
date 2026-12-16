#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CORALIE instrument class here: instrument specific settings

Created on 2023-06-21

@author: p. larue
"""
import glob
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from lbl.core import astro
from lbl.core import base
from lbl.core import base_classes
from lbl.core import io
from lbl.core import math as mp
from lbl.instruments import default

# =============================================================================
# Define variables
# =============================================================================
__NAME__ = 'instruments.coralie.py'
__version__ = base.__version__
__date__ = base.__date__
__authors__ = base.__authors__
# get time from base
Time = base.AstropyTime
# get classes
Instrument = default.Instrument
LblException = base_classes.LblException
log = io.log


# =============================================================================
# Define CORALIE class
# =============================================================================
class Coralie(Instrument):
    #: CORALIE's eras as DACE names them (CORALIE98, CORALIE07, CORALIE14,
    #:    CORALIE24) and the date each starts [MJD], in the gaps between
    #:    their last and first exposures on DACE (1998-11-04 to 2007-04-08,
    #:    2007-06-02 to 2014-11-04, 2014-11-13 to 2024-10-15 at 06:00 UT,
    #:    then from 21:18 UT). The instrument changed at each (CORALIE98 has
    #:    68 orders, the later eras 69): one template must not mix them
    ERAS = (('98', -1.0e9), ('07', 54230.0), ('14', 56970.0),
           ('24', 60599.5))

    def data_era(self, mjd: float) -> str:
        """
        CORALIE's era of an exposure by its date

        :param mjd: float, the date of the exposure [MJD; a JD is taken too]

        :return: str, '98', '07', '14' or '24'
        """
        mjd = float(mjd)
        if mjd > 2400000.5:
            mjd -= 2400000.5
        return [era for era, start in self.ERAS if mjd >= start][-1]

    def __init__(self, params: base_classes.ParamDict,
                 args: base_classes.ParamDict):
        # call to super function
        super().__init__('CORALIE')
        # extra parameters (specific to instrument)
        self.default_template_name = 'LBL_Template_{0}_coralie.fits'
        self.default_mask_name = 'LBL_Mask_{obj}_{mtype}_coralie.fits'
        self.default_sample_wave_name = 'sample_wave_grid_coralie.fits'
        # define wave limits in nm
        self.wavemin = 386.8
        self.wavemax = 689.8
        # set parameters for instrument
        self.params = params
        # override params
        self.param_override()
        # update from args
        self.update_from_args(args)

    # -------------------------------------------------------------------------
    # CORALIE SPECIFIC PARAMETERS
    # -------------------------------------------------------------------------
    def param_override(self):
        """
        Parameter override for CORALIE parameters
        (update default params)

        :return: None - updates self.params
        """
        # set function name
        func_name = __NAME__ + '.Coralie.override()'
        # set parameters to update
        self.param_set('INSTRUMENT', 'CORALIE', source=func_name)
        # add instrument earth location: CORALIE is on the Euler telescope
        #    (for use in astropy.coordinates.EarthLocation)
        self.param_set('EARTH_LOCATION', 'La Silla Observatory')
        # define the default science input files
        self.param_set('INPUT_FILE', '*.fits', source=func_name)
        # The input science data are blaze corrected
        self.param_set('BLAZE_CORRECTED', False, source=func_name)
        # define the mask table format
        self.param_set('REF_TABLE_FMT', 'csv', source=func_name)
        # define the mask type
        self.param_set('SCIENCE_MASK_TYPE', 'full', source=func_name)
        self.param_set('FP_MASK_TYPE', 'neg', source=func_name)
        self.param_set('LFC_MASK_TYPE', 'neg', source=func_name)
        # define the default mask url and filename
        self.param_set('DEFAULT_MASK_FILE', source=func_name,
                        value='mdwarf_harps.fits')
        # define the High pass width in km/s
        self.param_set('HP_WIDTH', 500, source=func_name)
        # approximate mean resolution in lambda/dlambda
        self.param_set('APPROX_RESOLUTION', 60000, source=func_name)
        # define the SNR cut off threshold
        # Question: HARPS value?
        self.param_set('SNR_THRESHOLD', 10, source=func_name)
        # define which bands to use for the clean CCF (see astro.ccf_regions)
        self.param_set('CCF_CLEAN_BANDS', ['r'], source=func_name)
        # define the plot order for the compute rv model plot
        self.param_set('COMPUTE_MODEL_PLOT_ORDERS', [50], source=func_name)
        # define the compil minimum wavelength allowed for lines [nm]
        self.param_set('COMPIL_WAVE_MIN', self.wavemin, source=func_name)
        # define the compil maximum wavelength allowed for lines [nm]
        self.param_set('COMPIL_WAVE_MAX', self.wavemax, source=func_name)
        # define the maximum pixel width allowed for lines [pixels]
        self.param_set('COMPIL_MAX_PIXEL_WIDTH', 500, source=func_name)
        # define min likelihood of correlation with BERV
        self.param_set('COMPIL_CUT_PEARSONR', -1, source=func_name)
        # define the CCF e-width to use for FP files
        # Question: HARPS value?
        self.param_set('COMPIL_FP_EWID', 5.0, source=func_name)
        # define whether to add the magic "binned wavelength" bands rv
        self.param_set('COMPIL_ADD_UNIFORM_WAVEBIN', True)
        # define the number of bins used in the magic "binned wavelength" bands
        self.param_set('COMPIL_NUM_UNIFORM_WAVEBIN', 15)
        # define the first band (from get_binned_parameters) to plot (band1)
        #    no band lies whole in the domain: nothing to plot
        self.param_set('COMPILE_BINNED_BAND1', None, source=func_name)
        # define the second band (from get_binned_parameters) to plot (band2)
        #    this is used for colour   band2 - band3
        self.param_set('COMPILE_BINNED_BAND2', None, source=func_name)
        # define the third band (from get_binned_parameters) to plot (band3)
        #    this is used for colour   band2 - band3
        self.param_set('COMPILE_BINNED_BAND3', None, source=func_name)
        # define the reference wavelength used in the slope fitting in nm
        self.param_set('COMPIL_SLOPE_REF_WAVE', 550, source=func_name)
        # define the name of the sample wave grid file (saved to the calib dir)
        self.param_set('SAMPLE_WAVE_GRID_FILE', self.default_sample_wave_name,
                       source=func_name)
        # define the FP reference string that defines that an FP observation was
        #    a reference (calibration) file - should be a list of strings
        # Question: Check DRP TYPE for STAR,FP file
        # TODO verify DPR TYPE in SOPHIE headers for FPs
        self.param_set('FP_REF_LIST', ['STAR,WAVE,FP'], source=func_name)
        # define the FP standard string that defines that an FP observation
        #    was NOT a reference file - should be a list of strings
        # Question: Check DRP TYPE for STAR,FP file
        # TODO verify DPR TYPE in SOPHIE headers for STAR+FPs
        self.param_set('FP_STD_LIST', ['STAR,WAVE,FP'], source=func_name)
        # define readout noise per instrument (assumes ~5e- and 10 pixels)
        self.param_set('READ_OUT_NOISE', 15, source=func_name)
        # Define the wave url for the stellar models
        self.param_set('STELLAR_WAVE_URL', source=func_name,
                        value='https://phoenix.astro.physik.uni-goettingen.de/'
                              'data/HiResFITS/')
        # Define the wave file for the stellar models (using wget)
        self.param_set('STELLAR_WAVE_FILE', source=func_name,
                        value='WAVE_PHOENIX-ACES-AGSS-COND-2011.fits')
        # Define the stellar model url
        self.param_set('STELLAR_MODEL_URL', source=func_name,
                        value='https://phoenix.astro.physik.uni-goettingen.de/'
                              'data/HiResFITS/PHOENIX-ACES-AGSS-COND-2011/'
                              '{ZSTR}{ASTR}/')
        # Define the minimum allowed SNR in a pixel to add it to the mask
        self.param_set('MASK_SNR_MIN', value=5, source=func_name)
        # Define the stellar model file name (using wget, with appropriate
        #     format  cards)
        self.param_set('STELLAR_MODEL_FILE', source=func_name,
                        value='lte{TEFF}-{LOGG}-{ZVALUE}{ASTR}'
                              '.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits')
        # Define the object surface gravity (log g) (stellar model)
        self.param_set('OBJECT_LOGG', value=4.5, source=func_name)
        # Define the object Z (stellar model)
        self.param_set('OBJECT_Z', value=0.0, source=func_name)
        # Define the object alpha (stellar model)
        self.param_set('OBJECT_ALPHA', value=0.0, source=func_name)
        # blaze smoothing size (s1d template)
        self.param_set('BLAZE_SMOOTH_SIZE', value=20, source=func_name)
        # blaze threshold (s1d template)
        self.param_set('BLAZE_THRESHOLD', value=0.2, source=func_name)
        # define the size of the berv bins in m/s
        self.param_set('BERVBIN_SIZE', value=3000)
        # ---------------------------------------------------------------------
        # define whether to do the tellu-clean
        self.param_set('DO_TELLUCLEAN', value=True, source=func_name)
        # define the dv offset for tellu-cleaning in km/s
        self.param_set('TELLUCLEAN_DV0', value=0, source=func_name)
        # Define the lower wave limit for the absorber spectrum masks in nm
        self.param_set('TELLUCLEAN_MASK_DOMAIN_LOWER', value=500,
                        source=func_name)
        # Define the upper wave limit for the absorber spectrum masks in nm
        self.param_set('TELLUCLEAN_MASK_DOMAIN_UPPER', value=700,
                        source=func_name)
        # Define whether to force using airmass from header
        self.param_set('TELLUCLEAN_FORCE_AIRMASS', value=False,
                        source=func_name)
        # Define the kernel width in pixels
        self.param_set('TELLUCLEAN_KERNEL_WID', value=1.4, source=func_name)
        # Define the gaussian shape (2=pure gaussian, >2=boxy)
        self.param_set('TELLUCLEAN_GAUSSIAN_SHAPE', value=2.2,
                        source=func_name)
        # Define the wave grid lower wavelength limit in nm
        self.param_set('TELLUCLEAN_WAVE_LOWER', value=350, source=func_name)
        # Define the wave griv upper wavelength limit
        self.param_set('TELLUCLEAN_WAVE_UPPER', value=750, source=func_name)
        # Define the transmission threshold exp(-1) at which tellurics are
        #     uncorrectable
        self.param_set('TELLUCLEAN_TRANSMISSION_THRESHOLD', value=-1,
                        source=func_name)
        # ---------------------------------------------------------------------
        # Parameters for the template construction
        # ---------------------------------------------------------------------
        # max number of bins for the median of the template. Avoids handling
        # too many spectra at once.
        self.param_set('TEMPLATE_MEDBINMAX', 19, source=func_name)
        # maximum RMS between the template and the median of the template
        # to accept the median of the template as a good template. If above
        # we iterate once more. Expressed in m/s
        self.param_set('MAX_CONVERGENCE_TEMPLATE_RV', 100, source=func_name)

        # ---------------------------------------------------------------------
        # Header keywords
        # ---------------------------------------------------------------------
        # define wave coeff key in header
        self.param_set('KW_WAVECOEFFS', 'HIERARCH ESO DRS CAL TH COEFF LL{0}',
                        source=func_name)
        # define wave num orders key in header
        self.param_set('KW_WAVEORDN', 'HIERARCH ESO DRS CAL TH ORDER NBR',
                        source=func_name)
        # define wave degree key in header
        self.param_set('KW_WAVEDEGN', 'HIERARCH ESO DRS CAL TH DEG LL',
                        source=func_name)
        # define the key that gives the mid exposure time in MJD
        self.param_set('KW_MID_EXP_TIME', 'HIERARCH ESO DRS BJD',
                        source=func_name)
        # define the start time of the observation (a BJD: to_mjd makes it an
        #    MJD where one is needed)
        self.param_set('KW_MJDATE', 'HIERARCH ESO DRS BJD', source=func_name)
        # define snr keyword
        self.param_set('KW_SNR', 'HIERARCH ESO DRS SPE EXT SN50',
                        source=func_name)
        # define berv keyword
        self.param_set('KW_BERV', 'HIERARCH ESO DRS BERV', source=func_name)
        # define the Blaze calibration file
        self.param_set('KW_BLAZE_FILE', 'HIERARCH ESO DRS BLAZE FILE',
                        source=func_name)
        # define the exposure time of the observation
        self.param_set('KW_EXPTIME', 'EXPTIME',
                        source=func_name)
        # define the airmass of the observation
        self.param_set('KW_AIRMASS', 'HIERARCH ESO OBS AMBI DIMM AIRMASS',
                        source=func_name)
        # define the human date of the observation
        self.param_set('KW_DATE', 'HIERARCH ESO OBS FDATE', source=func_name)
        # define the tau_h20 of the observation
        self.param_set('KW_TAU_H2O', 'TLPEH2O', source=func_name)
        # define the tau_other of the observation
        self.param_set('KW_TAU_OTHERS', 'TLPEOTR', source=func_name)
        # define the DPRTYPE of the observation
        self.param_set('KW_DPRTYPE', 'HIERARCH ESO TPL TYPE',
                        source=func_name)
        # define the filename of the wave solution
        self.param_set('KW_WAVEFILE', 'HIERARCH ESO DRS CAL TH FILE',
                        source=func_name)
        # define the original object name (no name given just target code)
        self.param_set('KW_OBJNAME', 'HIERARCH ESO OBS TARG NAME',
                        source=func_name)
        # define the SNR goal per pixel per frame (can not exist - will be
        #   set to zero)
        self.param_set('KW_SNRGOAL', 'HIERARCH ESO OBS SN ', source=func_name)
        # define the SNR in chosen order
        self.param_set('KW_EXT_SNR', 'HIERARCH ESO DRS CAL EXT SN50',
                        source=func_name)
        # define the barycentric julian date
        self.param_set('KW_BJD', 'HIERARCH ESO DRS BJD', source=func_name)
        # define the reference header key (must also be in rdb table) to
        #    distinguish FP calibration files from FP simultaneous files
        self.param_set('KW_REF_KEY', 'HIERARCH ESO TPL TYPE', source=func_name)
        # velocity of template from CCF
        self.param_set('KW_MODELVEL', 'MODELVEL', source=func_name)
        # the temperature of the object
        # TODO: how do we get the temperature for HARPS? / SOPHIE ?
        self.param_set('KW_TEMPERATURE', None, source=func_name)

    # -------------------------------------------------------------------------
    # CORALIE SPECIFIC METHODS
    # -------------------------------------------------------------------------
    def load_header(self, filename: str, kind: str = 'fits file',
                    extnum: int = 0, extname: str = None) -> io.LBLHeader:
        """
        Load a header into a dictionary (may not be a fits file)
        We must push this to a dictinoary as not all instrument confirm to
        a fits header

        :param filename: str, the filename to load
        :param kind: str, the kind of file we are loading
        :param extnum: int, the extension number to load
        :param extname: str, the extension name to load
        :return:
        """
        # get header
        hdr = io.load_header(filename, kind, extnum, extname)
        # return the LBL Header class
        return io.LBLHeader.from_fits(hdr, filename)

    def mask_file(self, model_directory: str, mask_directory: str,
                  required: bool = True) -> str:
        """
        Make the absolute path for the mask file

        :param model_directory: str, the directory the model is located at
        :param mask_directory: str, the directory the mask should be copied to
        :param required: bool, if True checks that file exists on disk

        :return: absolute path to mask file
        """
        # copy the default mask file to the mask directory
        self.copy_default_mask(model_directory, mask_directory,
                               self.params['DEFAULT_MASK_FILE'])
        # get data type
        data_type = self.params['DATA_TYPE']
        # get type of mask
        mask_type = self.params['{0}_MASK_TYPE'.format(data_type)]
        # deal with no object
        if self.params['MASK_FILE'] not in [None, 'None', '']:
            # define base name
            basename = self.params['MASK_FILE']
            # if basename is full path use this
            if os.path.exists(basename):
                abspath = str(basename)
            else:
                # get absolute path
                abspath = os.path.join(mask_directory, basename)
        elif self.params['OBJECT_COMPARISON'] is None:
            raise LblException('OBJECT_COMPARISON name must be defined')
        else:
            objname = self.params['OBJECT_COMPARISON']
            # define base name
            basename = self.default_mask_name.format(obj=objname,
                                                     mtype=mask_type)
            # get absolute path
            abspath = os.path.join(mask_directory, basename)
        # check that this file exists
        if required:
            io.check_file_exists(abspath, 'mask')
        # return absolute path
        return abspath

    def blaze_file(self, directory: str) -> Union[str, None]:
        """
        Make the absolute path for the blaze file if set in params

        :param directory: str, the directory the file is located at

        :return: absolute path to blaze file or None (if not set)
        """
        if self.params['BLAZE_FILE'] is None:
            return None
        # set base name
        basename = self.params['BLAZE_FILE']
        # get absolute path
        abspath = os.path.join(directory, basename)
        # check that this file exists
        io.check_file_exists(abspath, 'blaze')
        # return absolute path
        return abspath

    def load_blaze(self, filename: str, science_file: Optional[str] = None,
                   normalize: bool = True) -> Union[np.ndarray, None]:
        """
        Load a blaze file

        :param filename: str, absolute path to filename
        :param science_file: str, a science file (to load the wave solution
                             from) we expect this science file wave solution
                             to be the wave solution required for the blaze
        :param normalize: bool, if True normalized the blaze per order

        :return: data (np.ndarray) or None
        """
        _ = self
        if filename is not None:
            blaze = io.load_fits(filename, kind='blaze fits file')
            # deal with normalizing per order
            if normalize:
                # get the blaze parameters (may be instrument specific)
                nth_deg, bdomain = self.norm_blaze_params()
                # require the wave grid
                wavegrid = self.get_wave_solution(science_file)
                # normalizse the blaze
                blaze = mp.smart_blaze_norm(wavegrid, blaze, nth_deg,
                                            bdomain)
            # return blaze
            return blaze
        else:
            return None

    def get_mask_systemic_vel(self, mask_file: str) -> float:
        """
        Get the systemic velocity in m/s of the mask

        :param mask_file: the absolute path to the mask file

        :return: float, systemic velocity in m/s
        """
        # get systemic velocity key
        sysvelkey = self.params['KW_SYSTEMIC_VELO']
        # load the mask header
        mask_hdr = self.load_header(mask_file, kind='mask fits file')
        # get info on template systvel for splining correctly
        systemic_vel = mask_hdr.get_hkey(sysvelkey, dtype=float)
        # return systemic velocity in m/s
        return systemic_vel

    def science_files(self, directory: str) -> np.ndarray:
        """
        List the absolute paths of all science files

        :param directory: str, the directory the file is located at

        :return: absolute path to template file
        """
        # deal with no object
        if self.params['OBJECT_SCIENCE'] is None:
            raise LblException('OBJECT_SCIENCE name must be defined')
        else:
            objname = self.params['OBJECT_SCIENCE']
        # deal the input file string
        if self.params['INPUT_FILE'] is None:
            raise LblException('INPUT_FILE must be defined')
        # check that the object sub-directory exists
        abspath = io.make_dir(directory, objname, 'Science object')
        # set up basename
        basename = os.path.basename(self.params['INPUT_FILE'])
        # add to abspath
        abspath = os.path.join(abspath, basename)
        # look for files
        files = glob.glob(abspath)
        # deal with no files found
        if len(files) == 0:
            emsg = 'No science objects found for {0}. Search string={1}'
            eargs = [objname, abspath]
            raise LblException(emsg.format(*eargs))
        else:
            # sort files
            files = np.sort(files)
            # return numpy array of files
            return files

    def sort_science_files(self, science_files: List[str]) -> List[str]:
        """
        Sort science files (instrument specific)

        :param science_files: list of strings - list of science files

        :return: list of strings - sorted list of science files
        """
        times = []
        # loop around science files
        for science_file in science_files:
            # load header
            sci_hdr = self.load_header(science_file)
            # get mid exposure time
            # noinspection PyTypeChecker
            mid_exp_time = float(sci_hdr[self.params['KW_MID_EXP_TIME']])
            # get time
            times.append(mid_exp_time)
        # get sort mask
        sortmask = np.argsort(times)
        # apply sort mask
        science_files = np.array(science_files)[sortmask]
        # return sorted files
        return list(science_files)

    def load_blaze_from_science(self, science_file: str,
                                sci_image: np.ndarray,
                                sci_hdr: io.LBLHeader,
                                calib_directory: str,
                                normalize: bool = True
                                ) -> Tuple[np.ndarray, bool]:
        """
        Load the blaze file using a science file header

        :param science_file: str, the science file
        :param sci_image: np.array - the science image (if we don't have a
                          blaze, we need this for the shape of the blaze)
        :param sci_hdr: io.LBLHeader - the science file header
        :param calib_directory: str, the directory containing calibration files
                                (i.e. containing the blaze files)
        :param normalize: bool, if True normalized the blaze per order

        :return: the blaze and a flag whether blaze is set to ones (science
                 image already blaze corrected)
        """
        # deal with blaze already corrected
        if self.params['BLAZE_CORRECTED']:
            # blaze corrected
            return np.ones_like(sci_image), True
        # get blaze file from science header
        blaze_file = sci_hdr.get_hkey(self.params['KW_BLAZE_FILE'])
        # construct absolute path: the blaze the header names, else the
        #   default blaze of the setup (Instrument.blaze_path)
        abspath = self.blaze_path(calib_directory, blaze_file)
        # read blaze file (data and header)
        blaze = io.load_fits(abspath, kind='blaze fits file')
        # deal with normalizing per order
        if normalize:
            # get the blaze parameters (may be instrument specific)
            nth_deg, bdomain = self.norm_blaze_params()
            # require the wave grid
            wavegrid = self.get_wave_solution(science_file, sci_image,
                                              sci_hdr)
            # normalizse the blaze
            blaze = mp.smart_blaze_norm(wavegrid, blaze, nth_deg, bdomain)
        # return blaze
        return blaze, False

    def get_wave_solution(self, science_filename: Optional[str] = None,
                          data: Optional[np.ndarray] = None,
                          header: Optional[io.LBLHeader] = None
                          ) -> np.ndarray:
        """
        Get a wave solution from a file (for HARPS this is from the header)
        :param science_filename: str, the absolute path to the file - for
                                 spirou this is a file with the wave solution
                                 in the header
        :param header: io.LBLHeader, this is the header to use (if not given
                       requires filename to be set to load header)
        :param data: np.ndarray, this must be set along with header (if not
                     give we require filename to be set to load data)

        :return: np.ndarray, the wave map. Shape = (num orders x num pixels)
        """
        # get header keys
        kw_wavecoeffs = self.params['KW_WAVECOEFFS']
        kw_waveordn = self.params['KW_WAVEORDN']
        kw_wavedegn = self.params['KW_WAVEDEGN']
        # ---------------------------------------------------------------------
        # get header
        if header is None or data is None:
            sci_data = io.load_fits(science_filename, 'wave fits file')
            sci_hdr = self.load_header(science_filename, 'wave fits file')
        else:
            sci_data, sci_hdr = data, header
        # ---------------------------------------------------------------------
        # get the data shape
        nby, nbx = sci_data.shape
        # get xpix
        xpix = np.arange(nbx)
        # ---------------------------------------------------------------------
        # get wave order from header
        waveordn = sci_hdr.get_hkey(kw_waveordn, science_filename, dtype=int)
        wavedegn = sci_hdr.get_hkey(kw_wavedegn, science_filename, dtype=int)
        # get the wave 2d list
        wavecoeffs = sci_hdr.get_hkey_2d(key=kw_wavecoeffs,
                                         dim1=waveordn, dim2=wavedegn + 1,
                                         filename=science_filename)
        # ---------------------------------------------------------------------
        # convert to wave map
        wavemap = np.zeros([waveordn, nbx])
        for order_num in range(waveordn):
            wavemap[order_num] = np.polyval(wavecoeffs[order_num][::-1], xpix)
        # ---------------------------------------------------------------------
        # HARPS wave solution is in Angstrom - convert to nm for consistency
        wavemap = wavemap / 10.0
        # ---------------------------------------------------------------------
        # HARPS wave solution is in air - convert to vacuum
        n_index = mp.air_index(wavemap)
        wavemap = wavemap * n_index
        # ---------------------------------------------------------------------
        # return wave solution map
        return wavemap

    def load_bad_hdr_keys(self) -> Tuple[list, Any]:
        """
        Load the bad values and bad key for HARPS -- not used currently

        :return: tuple, 1. the list of bad values, 2. the bad key in
                 a file header to check against bad values
        """
        # currently no bad keys for HARPS
        # return an empty list and bad_hdr_key = None
        return [], None

    def get_berv(self, sci_hdr: io.LBLHeader) -> float:
        """
        Get the Barycenteric correction for the RV in m/s

        :param sci_hdr: io.LBLHeader, the science header

        :return:
        """
        # get BERV header key
        hdr_key = self.params['KW_BERV']
        # BERV depends on whether object is FP or not
        if 'FP' not in self.params['OBJECT_SCIENCE']:
            berv = sci_hdr.get_hkey(hdr_key, dtype=float) * 1000
        else:
            berv = 0.0
        # return the berv measurement (in m/s)
        return berv

    def populate_sci_table(self, filename: str, tdict: dict,
                           sci_hdr: io.LBLHeader, berv: float = 0.0) -> dict:
        """
        Populate the science table

        :param filename: str, the filename of the science image
        :param tdict: dictionary, the storage dictionary for science table
                      can be empty or have previous rows to append to
        :param sci_hdr: fits Header, the header of the science image
        :param berv: float, the berv value to add to storage dictionary

        :return: dict, a dictionary table of the science parameters
        """
        # these are defined in params
        drs_keys = ['KW_MJDATE', 'KW_MID_EXP_TIME', 'KW_EXPTIME',
                    'KW_DATE', 'KW_DPRTYPE', 'KW_OBJNAME', 'KW_EXT_SNR']
        # add the filename
        tdict = self.add_dict_list_value(tdict, 'FILENAME', filename)
        # loop around header keys
        for drs_key in drs_keys:
            # if key is in params we can add the value to keys
            if drs_key in self.params:
                key = self.params[drs_key]
            else:
                key = str(drs_key)
            # get value from header
            value = sci_hdr.get(key, 'NULL')
            # add to tdict
            tdict = self.add_dict_list_value(tdict, drs_key, value)
        # add the berv separately
        tdict = self.add_dict_list_value(tdict, 'BERV', berv)
        # return updated storage dictionary
        return tdict

    def rdb_columns(self) -> Tuple[np.ndarray, List[bool]]:
        """
        Define the fits header columns names to add to the RDB file
        These should be references to keys in params

        :return: tuple, 1. np.array of strings (the keys), 2. list of bools
                 the flags whether these keys should be used with FP files
        """
        # there are defined in params
        drs_keys = ['KW_MJDATE', 'KW_MID_EXP_TIME', 'KW_EXPTIME',
                    'KW_AIRMASS', 'KW_DATE', 'KW_BERV', 'KW_DPRTYPE',
                    'KW_TAU_H2O', 'KW_TAU_OTHERS', 'KW_NITERATIONS',
                    'KW_RESET_RV',
                    'KW_SYSTEMIC_VELO', 'KW_WAVEFILE', 'KW_OBJNAME',
                    'KW_EXT_SNR', 'KW_BJD', 'KW_CCF_EW']
        # convert to actual keys (not references to keys)
        keys = []
        fp_flags = []
        for drs_key in drs_keys:
            # initial set fp flag to False
            fp_flag = False
            # ignore keys that are None
            if drs_key is None:
                continue
            # if key is in params we can add the value to keys
            if drs_key in self.params:
                keys.append(self.params[drs_key])
                # we can also look for fp flag - this is either True or False
                #    if True we skip this key for FP files - default is False
                #    (i.e. not to skip)
                instance = self.params.instances[drs_key]
                if instance is not None:
                    if instance.fp_flag is not None:
                        fp_flag = instance.fp_flag
            else:
                keys.append(drs_key)
            # append fp flags
            fp_flags.append(fp_flag)
        # return a numpy array
        return np.array(keys), fp_flags

    def fix_lblrv_header(self, header: io.LBLHeader) -> io.LBLHeader:
        """
        Fix the LBL RV header

        :param header: io.LBLHeader, the LBL RV fits file header

        :return: io.LBLHeader, the updated LBL RV fits file header
        """
        # get keys from params
        kw_snrgoal = self.params['KW_SNRGOAL']
        kw_ccf_ew = self.params['KW_CCF_EW']
        # ---------------------------------------------------------------------
        # because FP files don't have an SNR goal
        if kw_snrgoal not in header:
            header[kw_snrgoal] = 0
        # ---------------------------------------------------------------------
        # deal with not having CCF_EW
        # TODO: this is template specific
        if kw_ccf_ew not in header:
            header[kw_ccf_ew] = 5.5 / mp.fwhm_value() * 1000
        # ---------------------------------------------------------------------
        # return header
        return header

    def get_rjd_value(self, header: io.LBLHeader) -> float:

        """
        Get the rjd either from KW_MID_EXP_TIME or KW_BJD
        time returned is in MJD (not JD)

        :param header: io.LBLHeader - the LBL rv header
        :return:
        """
        # get keys from params
        kw_mjdmid = self.params['KW_MID_EXP_TIME']
        kw_bjd = self.params['KW_BJD']
        # get mjdmid and bjd
        mid_exp_time = header.get_hkey(kw_mjdmid, dtype=float)
        bjd = header.get_hkey(kw_bjd, dtype=float)
        if isinstance(bjd, str) or np.isnan(bjd):
            # return RJD = MJD + 0.5
            return float(mid_exp_time) + 0.5
        else:
            # convert bjd to mjd
            bjd_mjd = Time(bjd, format='jd').mjd
            # return RJD = MJD + 0.5
            return float(bjd_mjd) + 0.5

    def get_plot_date(self, header: io.LBLHeader):
        """
        Get the matplotlib plotting date

        :param header: io.LBLHeader - the LBL rv header

        :return: float, the plot date
        """
        # get mjdate key
        kw_mjdate = self.params['KW_MJDATE']
        # get mjdate: the key may hold a BJD
        mjdate = self.to_mjd(header.get_hkey(kw_mjdate, dtype=float))
        # convert to plot date
        plot_date = Time(mjdate, format='mjd').plot_date
        # return float plot date
        return float(plot_date)

    def get_binned_parameters(self) -> Dict[str, list]:
        """
        Defines a "binning dictionary" splitting up the array by:

        Each binning dimension has [str names, start value, end value]

        - bands  (in wavelength)
            [bands / blue_end / red_end]

        - cross order regions (in pixels)
            [region_names / region_low / region_high]

        :return: dict, the binned dictionary
        """
        # ---------------------------------------------------------------------
        # define regions, and blue/red band ends
        bout = astro.choose_bands(astro.bands, self.wavemin, self.wavemax)
        bands, blue_end, red_end, use_regions = bout
        # ---------------------------------------------------------------------
        # define the regions: '' and the two halves of the detector
        region_names, region_low, region_high = self.pixel_regions()
        # ---------------------------------------------------------------------
        # return all this information (in a dictionary)
        binned = dict()
        binned['bands'] = list(bands)
        binned['blue_end'] = list(blue_end)
        binned['red_end'] = list(red_end)
        binned['region_names'] = list(region_names)
        binned['region_low'] = list(region_low)
        binned['region_high'] = list(region_high)
        binned['use_regions'] = list(use_regions)
        # ---------------------------------------------------------------------
        # return this binning dictionary
        return binned


# =============================================================================
# Define CORALIE DACE class
# =============================================================================
class Coralie_DACE(Coralie):
    """
    CORALIE as DACE serves it since 2026: every era (CORALIE98, CORALIE07,
    CORALIE14, CORALIE24) reduced again by the ESPRESSO pipeline (espdr,
    DACE's DRS-3.3.12), its S2D_A files blaze corrected, their wavelengths
    barycentric and in vacuum (WAVEDATA_VAC_BARY), the keys of the pipeline
    under HIERARCH ESO QC. The eras do not have the same orders (68 for
    CORALIE98, 69 after), so each is an object of its own
    """
    def __init__(self, params: base_classes.ParamDict,
                 args: base_classes.ParamDict):
        # call to super function
        super().__init__(params, args)
        self.name = 'CORALIE_DACE'
        # extra parameters (specific to instrument)
        self.default_template_name = 'Template_{0}_CORALIE_DACE.fits'
        self.default_sample_wave_name = 'sample_wave_grid_coralie_dace.fits'
        # define wave limits in nm
        self.wavemin = 386.6
        self.wavemax = 690.0
        # set parameters for instrument
        self.params = params
        # override params
        self.param_override()
        # update from args
        self.update_from_args(args)

    def param_override(self):
        """
        Parameter override for CORALIE parameters from DACE
        (update default params)

        :return: None - updates self.params
        """
        # set function name
        func_name = __NAME__ + '.Coralie_DACE.override()'
        # first run the inherited method
        super().param_override()
        # define the default science input files
        self.param_set('INPUT_FILE', '*S2D_A.fits', source=func_name)
        # PCA2D reads the S2D through this class, its grid brought back to
        #    the observer's frame (barycentric here)
        self.param_set('PCA2D_INPUT_FORMAT', 's2d', source=func_name)
        self.param_set('PCA2D_INPUT_PATTERN', '*_S2D_A.fits', source=func_name)
        self.param_set('PCA2D_TO_OBSERVER', True, source=func_name)
        self.param_set('PCA2D_MASK_SHARE', 0.5, source=func_name)
        # two observer-frame components, as HARPS: in the visible the
        #    atmosphere is mostly O2, which follows the airmass, and water,
        #    which follows the water column
        self.param_set('PCA2D_N_EARTH', 2, source=func_name)
        # the windows of the PCA2D figures (centre:width in nm), HARPS's:
        #    the O2 B and gamma bands, water, sodium D, magnesium b
        self.param_set('PCA2D_WINDOWS', source=func_name,
                       value=['687.75:2.5', '630.75:2', '594.25:2.25',
                              '651.0:2.5', '586.5:1.5', '519.0:2'])
        # The input science data are blaze corrected
        self.param_set('BLAZE_CORRECTED', True, source=func_name)
        # define the compil minimum and maximum wavelength allowed for lines
        self.param_set('COMPIL_WAVE_MIN', self.wavemin, source=func_name)
        self.param_set('COMPIL_WAVE_MAX', self.wavemax, source=func_name)
        # define the name of the sample wave grid file (saved to the calib dir)
        self.param_set('SAMPLE_WAVE_GRID_FILE', self.default_sample_wave_name,
                       source=func_name)
        # ---------------------------------------------------------------------
        # Header keywords
        # ---------------------------------------------------------------------
        # define the key that gives the mid exposure time (a BJD)
        self.param_set('KW_MID_EXP_TIME', 'HIERARCH ESO QC BJD',
                       source=func_name)
        # define the start time of the observation
        self.param_set('KW_MJDATE', 'MJD-OBS', source=func_name)
        # define snr keyword
        self.param_set('KW_SNR', 'HIERARCH ESO QC ORDER50 SNR',
                       source=func_name)
        # define berv keyword (km/s)
        self.param_set('KW_BERV', 'HIERARCH ESO QC BERV', source=func_name)
        # define the airmass of the observation (that of the DIMM is a
        #    placeholder, 9999.999)
        self.param_set('KW_AIRMASS', 'HIERARCH ESO OBS TARG AIRMASS',
                       source=func_name)
        # define the human date of the observation
        self.param_set('KW_DATE', 'DATE-OBS', source=func_name)
        # define the filename of the wave solution (the same calibration
        #    slot in every era)
        self.param_set('KW_WAVEFILE', 'HIERARCH ESO PRO REC1 CAL27 NAME',
                       source=func_name)
        # define the SNR in chosen order
        self.param_set('KW_EXT_SNR', 'HIERARCH ESO QC ORDER50 SNR',
                       source=func_name)
        # define the barycentric julian date
        self.param_set('KW_BJD', 'HIERARCH ESO QC BJD', source=func_name)

    def load_blaze_from_science(self, science_file: str,
                                sci_image: np.ndarray,
                                sci_hdr: io.LBLHeader,
                                calib_directory: str, normalize: bool = True
                                ) -> Tuple[np.ndarray, bool]:
        """
        Load the blaze file using a science file header: the S2D_A of DACE
        are blaze corrected, so the blaze is ones

        :param science_file: str, the science file name
        :param sci_image: np.array - the science image (for the shape of the
                          blaze)
        :param sci_hdr: fits.Header - the science file header
        :param calib_directory: str, the directory containing calibration files
        :param normalize: bool, if True normalized the blaze per order

        :return: the blaze and a flag whether blaze is set to ones (science
                 image already blaze corrected)
        """
        _ = science_file, sci_hdr, calib_directory, normalize
        return np.ones_like(sci_image), True

    def no_blaze_corr(self, sci_image: np.ndarray,
                      sci_wave: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        If we do not have a blaze we need to create an artificial one so that
        the s1d has a proper weighting

        :param sci_image: the science image (will be unblazed corrected)
        :param sci_wave: the wavelength solution for the science image

        :return: Tuple, 1. the unblazed science_image, 2. the artifical blaze
        """
        # get the wave centers for each order
        wave_cen = sci_wave[:, sci_wave.shape[1] // 2]
        # find the 'diffraction' order for a given 'on-detector' order
        dpeak = wave_cen / (wave_cen - np.roll(wave_cen, 1))
        dfit, _ = mp.robust_polyfit(1 / wave_cen, dpeak, 1, 3)
        # use the fit to get the blaze assuming a sinc**2 profile: the
        #   minima of a given order are at the consecutive orders
        blaze = np.zeros(sci_wave.shape)
        # loop around each order
        for order_num in range(sci_wave.shape[0]):
            # get the wave grid for this order
            owave = sci_wave[order_num]
            # the center of this order (a small offset avoids a division by
            #   zero in the sinc at phase = 0)
            owave_cen = owave[len(owave) // 2] + 1e-6
            # calculate the period of this order
            period = owave_cen / np.polyval(dfit, 1 / owave)
            # the phase of the sinc**2 (sin**2 has half the period of sin)
            phase = np.pi * (owave - owave_cen) / period
            # assume the sinc profile
            blaze[order_num] = (np.sin(phase) / phase) ** 2
        # the blaze is not expressed as a flux density but the science
        # spectrum is. We match the two
        gradwave = np.gradient(sci_wave, axis=1)
        for order_num in range(blaze.shape[0]):
            gradwave[order_num] /= np.nanmedian(gradwave[order_num])
        # un-correct the science image
        sci_image = (sci_image / gradwave) * blaze
        # return un-corrected science image and the calculated blaze
        return sci_image, blaze

    def get_wave_solution(self, science_filename: Optional[str] = None,
                          data: Optional[np.ndarray] = None,
                          header: Optional[io.LBLHeader] = None
                          ) -> np.ndarray:
        """
        Get a wave solution from a file: WAVEDATA_VAC_BARY, its fourth
        extension

        :param science_filename: str, the absolute path to the file
        :param data: np.ndarray, not used
        :param header: fits.Header, not used

        :return: np.ndarray, the wave map. Shape = (num orders x num pixels)
        """
        _ = data, header
        # load wave map
        wavemap = io.load_fits(science_filename, extnum=4)
        # the wave solution is in Angstrom - convert to nm for consistency
        return wavemap / 10.0

    def get_berv_transmission(self, sci_hdr: io.LBLHeader) -> float:
        """
        The BERV the telluric transmission must be shifted by, in m/s: the
        wave solution is already barycentric (get_berv returns zero), but
        the atmosphere moved by the header's BERV

        :param sci_hdr: io.LBLHeader, the science header

        :return: float, the velocity in m/s
        """
        hdr_key = self.params['KW_BERV']
        try:
            return float(sci_hdr.get_hkey(hdr_key, dtype=float)) * 1000
        except Exception:
            return 0.0

    def get_berv(self, sci_hdr: io.LBLHeader) -> float:
        """
        Get the Barycenteric correction for the RV in m/s: none, the wave
        solution of espdr is already barycentric

        :param sci_hdr: io.LBLHeader, the science header

        :return: float, the berv (0)
        """
        _ = sci_hdr
        return 0.0


# =============================================================================
# Start of code
# =============================================================================
if __name__ == "__main__":
    # print hello world
    print('Hello World')

# =============================================================================
# End of code
# =============================================================================
