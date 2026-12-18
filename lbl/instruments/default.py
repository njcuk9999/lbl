#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Selection of instrument functions

Created on 2021-03-15

@author: cook
"""
import glob
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from astropy.io import fits
from astropy.table import Table

from lbl.core import astro
from lbl.core import base
from lbl.core import base_classes
from lbl.core import io
from lbl.core import math as mp
from lbl.core import vetted
from lbl.science import activity_lines
from lbl.science import injection


# =============================================================================
# Define variables
# =============================================================================
__NAME__ = 'instruments.default.py'
__version__ = base.__version__
__date__ = base.__date__
__authors__ = base.__authors__
# get time from base
Time = base.AstropyTime
# load classes
ParamDict = base_classes.ParamDict
LblException = base_classes.LblException
log = io.log
# the source tags of values the user gave (see select.parse_args)
USER_SOURCE_TAGS = ('[KWARGS]', '[CMD]', '[YAML]')


# =============================================================================
# Define classes
# =============================================================================
class Instrument:
    name: str = 'None'
    params: ParamDict = ParamDict()
    #: the headers' names this instrument's family is spelled under too
    #:    (lbl.core.astro._family): empty unless a child class overrides it
    ALIASES: Dict[str, str] = dict()

    def __init_subclass__(cls, **kwargs):
        """
        AN INJECTION TEST (lbl.science.injection): every class's get_berv
        adds the Keplerian signals recorded in the folder of the spectra it
        reads to their BERV, so that LBL's recipes and PCA2D, which all take
        a spectrum's BERV from get_berv, see the same injected velocity.
        Nothing changes for a folder without a record.
        """
        super().__init_subclass__(**kwargs)
        if 'get_berv' in cls.__dict__:
            cls.get_berv = injection.with_signals(cls.__dict__['get_berv'])

    def __init__(self, name: str):
        """
        Default Instrument class - this should be inherited by an instrument
        class - not used by itself

        :param name: str, the name of the Instrument
        """
        self.name = name
        # extra parameters (specific to instrument) may not be required
        #   for all instruments but all should be here to know they are used
        #   by at least one child class
        self.orders: Optional[List[int]] = None
        self.norders: Optional[int] = None
        self.npixel: Optional[int] = None
        self.default_template_name = 'LBL_Template_{0}_default.fits'
        self.default_mask_name = 'LBL_Mask_{obj}_{mtype}_default.fits'
        self.default_sample_wave_name = 'sample_wave_grid_default.fits'
        # extension of the science files
        self.science_ext = '.fits'
        # hd5 file definitions
        self.header_storekey: Optional[str] = None
        self.blaze_storekey: Optional[str] = None
        self.sci_storekey: Optional[str] = None
        self.sci_subkey: Optional[str] = None
        self.wave_storekey: Optional[str] = None
        self.sci_extension: Optional[int] = None
        self.blaze_extension: Optional[int] = None
        self.tcorr_extension: Optional[str] = None
        self.valid_suffices: Optional[List[str]] = None
        # define wave limits in nm
        self.wavemin: Optional[float] = None
        self.wavemax: Optional[float] = None

    def __str__(self) -> str:
        return 'Instrument[{0}]'.format(self.name)

    def drs_mode_is_secondary(self, mode: Any) -> bool:
        """
        Whether a DRS mode (HIERARCH ESO INS MODE, or an instrument's own
        equivalent keyword) belongs to the second of PCA2D_DRS_MODES' two
        groups rather than the first (lbl.instruments.harps.Harps.
        drs_mode_is_secondary overrides it for the EGGS fibre). No
        instrument needs this unless its DRS writes more than one mode

        :param mode: the header's value for this instrument's mode keyword
                     (None when it has none)

        :return: bool, False unless a child class overrides it
        """
        return False

    def data_era(self, mjd: float) -> str:
        """
        This instrument's era of an exposure by its date, for an instrument
        whose DRS changed enough between eras that one template must not
        mix them (lbl.instruments.coralie.Coralie.data_era overrides it).
        No instrument needs this unless it has such eras

        :param mjd: float, the date of the exposure [MJD; a JD is taken too]

        :return: str, '' unless a child class overrides it
        """
        return ''

    def zeros_as_nan(self, data: np.ndarray,
                     primary_header=None) -> np.ndarray:
        """
        A file's 0, read as NaN where this instrument's pipeline writes 0
        for missing data (lbl.instruments.eso.ESOInstrument.zeros_as_nan
        overrides it for an ESO pipeline's products). No instrument needs
        this unless its pipeline does that; called by the method that
        calls lbl.core.io.load_fits/load_fits_multi, not automatically
        inside those functions

        :param data: np.ndarray, the data read from a fits file
        :param primary_header: the file's primary header, or None

        :return: np.ndarray, data unchanged unless a child class overrides
                 this
        """
        return data

    def __repr__(self) -> str:
        return self.__str__()

    @staticmethod
    def _not_implemented(method):
        """
        This class has methods that must be implemented in an Instrument
        subclass - raise a NotImplementedError

        :param method: str, the method that needs to be implemented
        :return:
        """
        emsg = 'Must implement {0} in specific instrument class'
        raise NotImplementedError(emsg.format(method))

    @staticmethod
    def to_mjd(time_value: Union[float, np.ndarray]
               ) -> Union[float, np.ndarray]:
        """
        Bring a time in days to an MJD: a value above 2.4e6 is a Julian date
        (a BJD for the classes whose only time key is a BJD), anything else
        is already an MJD. The barycentric correction, at most 8.3 minutes,
        is kept: this is for cutting nights and for plot dates.

        :param time_value: float or np.ndarray, the time in days

        :return: float or np.ndarray, the same time as an MJD
        """
        values = np.asarray(time_value, dtype=float)
        return np.where(values > 2.4e6, values - 2400000.5, values)[()]

    def user_set(self, key: str) -> bool:
        """
        Whether the user gave this parameter a value: select.parse_args marks
        the source of a value from a wrap or a python call [KWARGS], from the
        command line [CMD] and from a yaml file [YAML]

        :param key: str, the key to check

        :return: bool, True if the user set it (to something other than None)
        """
        if key not in self.params or self.params[key] is None:
            return False
        instance = self.params.instances.get(key.upper())
        if instance is None or instance.source is None:
            return False
        return any(tag in str(instance.source) for tag in USER_SOURCE_TAGS)

    def param_set(self, key: str, value: Any, source: str = None) -> None:
        """
        Set a parameter in the parameter dictionary

        :param key: str, the key to set
        :param value: any, the value to set
        :param source: str, the source of the parameter
        :return: None
        """
        # do not update parameters that the user has set themselves
        if self.user_set(key):
            return
        # set the parameter
        self.params.set(key, value, source=source)

    def update_from_args(self, args: ParamDict):
        # override inst params with args (from input/cmd/yaml)
        for argname in args:
            if argname in self.params:
                # get source
                self.params.set(argname, args[argname],
                                source=args.instances[argname].source)

    # -------------------------------------------------------------------------
    # Common instrument methods (should be overridden if instrument requires)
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

    def load_header_keys(self, filename: str, keys: List[str],
                         kind: str = 'fits file') -> io.LBLHeader:
        """
        Load a header, of which only the given keys will be used (instruments
        can then skip the others; the values of these keys are those of
        load_header). Default: the full header (load_header)

        :param filename: str, the filename to load
        :param keys: list of str, the keys that will be used
        :param kind: str, the kind of file we are loading

        :return: LBLHeader with (at least) these keys
        """
        _ = keys
        return self.load_header(filename, kind=kind)

    def load_science_file_keys(self, science_file: str, keys: List[str]
                               ) -> Tuple[np.ndarray, io.LBLHeader]:
        """
        load_science_file when only the given keys of the header will be
        used (see load_header_keys). Default: load_science_file

        :param science_file: str, the filename to load
        :param keys: list of str, the header keys that will be used

        :return: the science data and header
        """
        _ = keys
        return self.load_science_file(science_file)

    def template_header_keys(self) -> Optional[List[str]]:
        """
        The science header keys used by lbl_template (get_berv and
        populate_sci_table), or None if not known (the full headers are
        then loaded)
        """
        return None

    def load_mask(self, filename: str) -> Table:
        """
        Load a mask

        :param filename: str, absolute path to filename

        :return: Table, the mask table
        """
        _ = self, filename
        # print progress
        log.general('Loaded mask table: {0}'.format(filename))
        # return mask table
        return io.load_table(filename, kind='mask table')

    def load_template(self, filename: str, get_hdr: bool = False
                      ) -> Union[Table, Tuple[Table, io.LBLHeader]]:
        """
        Load a template

        :param filename: str, absolute path to filename
        :param get_hdr: bool, whether to get the head or not

        :return: tuple, data (np.ndarray) and header (io.LBLHeader)
        """
        _ = self, filename
        return io.load_table(filename, kind='template fits file',
                             get_hdr=get_hdr)

    def set_hkey(self, header: Union[io.LBLHeader, fits.Header],
                 key: str, value: Any, comment: Union[str, None] = None
                 ) -> Union[io.LBLHeader, fits.Header]:
        """
        Set a header key (looking for key in params) and set it and its comment
        as necessary

        :param header:
        :param key:
        :param value:
        :param comment:
        :return:
        """

        # look for key in params
        if key in self.params:
            key = self.params[key]
            if key in self.params.instances:
                # get comment from Const.comment
                comment = self.params.instances[key].comment
        # don't want NaNs
        if isinstance(value, float) and np.isnan(value):
            value = None
        # assign value to header
        if comment is None:
            header[key] = (value, '')
        else:
            header[key] = (value, comment)
        # return header
        return header

    def ref_table_file(self, directory: str,
                       mask_file: str) -> Tuple[Union[str, None], bool]:
        """
        Make the absolute path for the ref_table file (if it exists)

        :param directory: str, the directory the file is located at
        :param mask_file: str, the mask file path

        :return: absolute path to ref_table file (if it exists) or None
        """
        # deal with no object template
        self._set_object_comparison()
        # set object name
        mask_name = os.path.basename(mask_file).replace('.fits', '')
        # set base name
        basename = 'ref_table_{0}.csv'.format(mask_name)
        # get absolute path
        abspath = os.path.join(directory, basename)
        # check that this file exists
        if not io.check_file_exists(abspath, 'ref_table', required=False):
            # ref_table does not exist --> return None
            return abspath, False
        else:
            # return absolute path
            return abspath, True

    def get_lblrv_file(self, science_filename: str, directory: str
                       ) -> Tuple[Union[str, None], bool]:
        """
        Construct the LBL RV file name and check whether it exists

        :param science_filename: str, the science filename
        :param directory: str, the directory name for lbl rv files

        :return: tuple, 1. the lbl rv filename, 2. whether file exists on disk
        """
        # deal with no object
        if self.params['OBJECT_SCIENCE'] is None:
            raise LblException('OBJECT_SCIENCE name must be defined')
        else:
            sobjname = self.params['OBJECT_SCIENCE']
        # deal with no object template
        self._set_object_comparison()
        # set object template
        tobjname = self.params['OBJECT_COMPARISON']
        # get science file basename
        science_basename = os.path.basename(science_filename)
        science_basename = science_basename.split(self.science_ext)[0]
        # construct base name
        bargs = [science_basename, sobjname, tobjname]
        basename = '{0}_{1}_{2}_lbl.fits'.format(*bargs)
        # construct absolute path
        abspath = os.path.join(directory, basename)
        # check that this file exists
        if not io.check_file_exists(abspath, 'lblrv', required=False):
            # ref_table does not exist --> return None
            return abspath, False
        else:
            # return absolute path
            return abspath, True

    def lbl_hkeys(self, header: Union[io.LBLHeader, fits.Header],
                  output: str):
        # add custom keys
        header = self.set_hkey(header, 'KW_VERSION', __version__,
                               comment='LBL version')
        header = self.set_hkey(header, 'KW_VDATE', __date__,
                               comment='LBL versions date')
        header = self.set_hkey(header, 'KW_PDATE', Time.now().iso,
                               comment='LBL processed date')
        header = self.set_hkey(header, 'KW_INSTRUMENT',
                               self.params['INSTRUMENT'],
                               comment='LBL instrument')
        header = self.set_hkey(header, 'KW_INSTMODE',
                               self.params['DATA_SOURCE'],
                               comment='LBL instrument mode used')
        # set the LBL output data type
        header = self.set_hkey(header, 'KW_OUTPUT', output,
                               comment='LBL file output type')
        # set the LBL input object object name
        header = self.set_hkey(header, 'KW_LBL_OBJNAME',
                                self.params['OBJECT_SCIENCE'].strip(),
                               comment='LBL object name')
        # set the LBL input template object name
        header = self.set_hkey(header, 'KW_LBL_TMPNAME',
                               self.params['OBJECT_COMPARISON'].strip(),
                               comment='LBL comparison object name')
        # ---------------------------------------------------------------------
        return header

    def write_lblrv_table(self, ref_table: Dict[str, Any],
                          ref_filename: str, header_dict: io.LBLHeader,
                          outputs: Dict[str, Any]):
        """
        Write the reference table to file "filename"

        :param ref_table: dict, the reference table dictionary
        :param ref_filename: str, the reference table absolute path
        :param header_dict: io.LBLHeader, the header to write to primary
                            extension
        :param outputs: dict, a dictionary of outputs from compute_rv function

        :return: None - write file
        """
        header = header_dict.to_fits()
        # ---------------------------------------------------------------------
        # add keys to header
        # ---------------------------------------------------------------------
        # add number of iterations
        header = self.set_hkey(header, 'KW_NITERATIONS',
                               value=outputs['NUM_ITERATIONS'])
        # add quality flag
        header = self.set_hkey(header, 'KW_RESET_RV',
                               value=int(outputs['RESET_RV']))
        # add systemic velocity in m/s
        header = self.set_hkey(header, 'KW_SYSTEMIC_VELO',
                               value=outputs['SYSTEMIC_VELOCITY'])
        # add rms to photon noise ratio
        header = self.set_hkey(header, 'KW_RMS_RATIO',
                               value=outputs['RMSRATIO'])
        # add e-width of LBL CCF
        header = self.set_hkey(header, 'KW_CCF_EW', value=outputs['CCF_EW'])
        # add the high-pass LBL width [km/s]
        header = self.set_hkey(header, 'KW_HP_WIDTH', value=outputs['HP_WIDTH'])
        # standard lbl keys
        header = self.lbl_hkeys(header, output='LBL_FITS')
        # add the mask
        header = self.set_hkey(header, 'KW_LBLMASK', value=outputs['MASK_FILE'])
        # add the template velocity from CCF
        header = self.set_hkey(header, 'KW_MODELVEL',
                               value=outputs['MODEL_VELOCITY'])
        # add the raw hash from the science file
        header = self.set_hkey(header, 'KW_RAW_HASH', value=outputs['RAW_HASH'])
        # add the token of the templates and mask measured against
        if outputs.get('INPUTS_TOKEN') is not None:
            header = self.set_hkey(header, 'KW_INPUTS_TOKEN',
                                   value=outputs['INPUTS_TOKEN'])
        # ---------------------------------------------------------------------
        # Convert ref table dictionary to table
        # ---------------------------------------------------------------------
        table = Table()
        for col in ref_table:
            table[col] = np.array(ref_table[col])
        # ---------------------------------------------------------------------
        # save to fits file
        # ---------------------------------------------------------------------
        # log saving of file
        msg = 'Writing reference table to: {0}'
        margs = [ref_filename]
        log.general(msg.format(*margs))
        # the activity lines, in their own extension (science files only)
        if outputs.get('ACTIVITY') is not None:
            data = [None, table, outputs['ACTIVITY']]
            headers = [header, None, outputs['ACTIVITY_HEADER']]
            dtypes = [None, 'table', 'table']
            names = [None, None, activity_lines.EXTNAME]
        else:
            data, headers = [None, table], [header, None]
            dtypes, names = [None, 'table'], None
        # write to disk
        io.write_fits(ref_filename, data=data, header=headers, dtype=dtypes,
                      names=names)

    def get_lblrv_files(self, directory: str) -> np.ndarray:
        """
        Get all lbl rv files from directory for this object_science and
        object_comparison

        :param directory: str, the lbl rv directory absolute path

        :return: list of strs, the lbl rv files for this object_science and
                 object_comparison
        """
        # deal with no object
        if self.params['OBJECT_SCIENCE'] is None:
            raise LblException('OBJECT_SCIENCE name must be defined')
        else:
            sobjname = self.params['OBJECT_SCIENCE']
        # deal with no object template
        self._set_object_comparison()
        # set object template
        tobjname = self.params['OBJECT_COMPARISON']
        # construct base name
        bargs = ['*', sobjname, tobjname]
        basename = '{0}_{1}_{2}_lbl.fits'.format(*bargs)
        # get absolute path
        abspath = os.path.join(directory, basename)
        # find all files
        files = glob.glob(abspath)
        # sort files in alphabetical order
        files = np.array(files)[np.argsort(files)]
        # return files
        return files

    def load_lblrv_file(self, filename: str) -> Tuple[Table, io.LBLHeader]:
        """
        Load an LBL RV file

        :param filename: str, the LBL RV filename

        :return: tuple, 1. the LBL RV table, 2. the LBL RV header
        """
        _ = self
        # get fits bin table as astropy table
        table = io.load_table(filename, kind='lbl rv fits table')
        # get fits header
        header = self.load_header(filename, kind='lbl rv fits table')
        # retuurn table and header
        return table, header

    def get_lblrdb_files(self, directory: str
                         ) -> Tuple[str, str, str, str, str]:
        """
        Construct the LBL RDB absolute path and filenames

        :return:
        """
        # deal with no template set
        self._set_object_comparison()
        # construct base filename
        outargs = [self.params['OBJECT_SCIENCE'],
                   self.params['OBJECT_COMPARISON'],
                   self.params['RDB_SUFFIX']]
        outname1 = 'lbl_{0}_{1}{2}.rdb'.format(*outargs)
        outname2 = 'lbl2_{0}_{1}{2}.rdb'.format(*outargs)
        outname3 = 'lbl_{0}_{1}{2}_drift.rdb'.format(*outargs)
        outname4 = 'lbl2_{0}_{1}{2}_drift.rdb'.format(*outargs)
        outname5 = 'drift.rdb'
        # construct absolute paths
        outpath1 = os.path.join(directory, outname1)
        outpath2 = os.path.join(directory, outname2)
        outpath3 = os.path.join(directory, outname3)
        outpath4 = os.path.join(directory, outname4)
        outpath5 = os.path.join(directory, outname5)
        # return outpath 1 + 2
        return outpath1, outpath2, outpath3, outpath4, outpath5

    def load_lblrdb_file(self, filename: str) -> Table:
        """
        Load the LBL rdb file

        :param filename: str, the LBL rdb file to load

        :return: Table, the LBL rdb astropy table
        """
        _ = self
        # load table
        table = io.load_table(filename, kind='LBL rdb fits table', fmt='rdb')
        # return table
        return table

    def science_template_subdir(self) -> str:
        """
        Create the object science / object template sub directory

        :return: str, the sub directory named by object science and object
                 template
        """
        # deal with no object
        if self.params['OBJECT_SCIENCE'] is None:
            raise LblException('OBJECT_SCIENCE name must be defined')
        else:
            sobjname = self.params['OBJECT_SCIENCE']
        # deal with no object template
        self._set_object_comparison()
        # set object template
        tobjname = self.params['OBJECT_COMPARISON']
        # return sub directory
        return '{0}_{1}'.format(sobjname, tobjname)

    def _set_object_comparison(self):
        """
        Check that if OBJECT_COMPARISON is not set, if it is not set
        then set it to OBJECT_SCIENCE

        :return: None - updates OBJECT_COMPARISON if not set
        """
        # set function name
        func_name = __NAME__ + '.Instrument._set_object_comparison()'
        # deal with no object
        if self.params['OBJECT_SCIENCE'] is None:
            raise LblException('OBJECT_SCIENCE name must be defined')
        else:
            objname = self.params['OBJECT_SCIENCE']
        # deal with no object
        if self.params['OBJECT_COMPARISON'] is None:
            self.param_set('OBJECT_COMPARISON', value=objname, source=func_name)

    def check_quality_nan(self, refwave: np.ndarray, wavegrid: np.ndarray,
                          vectors: List[np.ndarray], vectorname: str):
        """
        Check that at least 50% of the data is valid (not NaN) in the template
        This is done order by order (hence needing refwave) as we expect
        in some instruments that some orders may have very little data

        :param refwave: np.ndarray, the reference wavelength grid
                        (shape norders x npixels)
        :param wavegrid: np.ndarray, the wavelength grid of the data
                         (shape npixels)
        :param vectors: list of np.ndarray, the list of vectors to check
                        (shape of each vector npixels)
        :param vectorname: str, the name of the vector being checked
                          (for error message)

        :raises: LblException if less than 50% of the data is valid in the
                 template
        :return: None, raises exception if less than 50% of the data is valid
                 in the template
        """

        # we check that at least 50% of the data is valid (not NaN) in the template
        frac_valid = np.ones(refwave.shape[0])

        # need to get back "orders"
        for ordernum in range(refwave.shape[0]):
            wavemin = np.nanmin(refwave[ordernum, :])
            wavemax = np.nanmax(refwave[ordernum, :])

            wavemask = (wavegrid > wavemin) & (wavegrid < wavemax)

            n_valid = 0
            for vector in vectors:
                n_valid += np.sum(np.isfinite(vector[wavemask]))

            n_total = np.sum(wavemask)
            # an order outside the template's grid has no sample to judge:
            #   no verdict (it was 0/0, a warning, and a NaN mean that let
            #   any template through)
            frac_valid[ordernum] = n_valid / n_total if n_total else np.nan

        # we check that at least 50% of the data is valid (not NaN) in the
        #   template. SAID, NOT FATAL: the templates of corrected spectra
        #   (PCA2D masks whole telluric bands) are below it and measure well;
        #   a run is not stopped for them, and the orders that are short are
        #   named
        if not np.isfinite(frac_valid).any():
            log.warning(f'No order of the template "{vectorname}" is on its '
                        f'grid: its valid fraction cannot be checked')
        elif np.nanmean(frac_valid) < 0.5:
            wmsg = ('Only {0:.0%} of the data in "{1}" is valid in the '
                    'template (under 50%); the orders below half:')
            wmsg = wmsg.format(np.nanmean(frac_valid), vectorname)
            for order_num in np.where(frac_valid < 0.5)[0]:
                wmsg += (f'\n\t- Order {order_num}: '
                         f'{frac_valid[order_num]:.1%} valid')
            log.warning(wmsg)
        else:
            log.general(f'Quality control pass: '
                        f'At least 50% of the data in "{vectorname}" '
                        f'is valid in the template.')

    def calculate_savgol_template(self, dv_grid: float,
                                  flux_dict: Dict[str, np.ndarray]):
        # check if we are using savgol templates
        if not self.params['USE_SAVGOL_TEMPLATE']:
            return dict()
        # get approximate resolution in m/s
        approx_res = self.params['APPROX_RESOLUTION']
        # get the rough number of pixels per fwhm
        pix_per_fwhm = np.round((mp.speed_of_light_ms / dv_grid) / approx_res)
        # get the window size
        window_size = int(pix_per_fwhm)
        # Ensure window_size is odd for scipy
        window_size = window_size if window_size % 2 == 1 else window_size + 1

        flux_savgol_dict = dict()
        # loop around all fluxes given
        for key in flux_dict:
            # calculate derivatives 0 to 3
            for deriv in range(0, 4):
                msg = 'Calculating SavGol derivative {0} for: {1}'
                margs = [deriv, key]
                log.general(msg.format(*margs))
                # get flux from key
                flux = flux_dict[key]
                # compute the savgol derivatives order=deriv
                o_savgol = mp.gaussian_weighted_savgol(flux, window_size,
                                                      polyorder=3,
                                                      deriv=deriv, delta=1.0)
                # push into output dictionary
                flux_savgol_dict[f'{key}_savgol_d{deriv}'] = o_savgol
        # return the savgol dictionary
        return flux_savgol_dict

    def write_rdb_fits(self, filename: str, rdb_data: Dict[str, Any],
                       rdb_header: Dict[str, Tuple[Any, str]]):
        """
        Write the rdb fits file to disk

        :param filename: str, the filename to save to (it extension is .rdb
                         changes to .fits)
        :param rdb_data: dict, the rdb data to add to fits file

        :return: None, writes fits file "filename"
        """
        # remove the rdb and add fits
        filename = filename.replace('.rdb', '.fits')
        # populate primary header
        header0 = fits.Header()
        # ---------------------------------------------------------------------
        # add header keys to header 0
        for key in rdb_header:
            header0[key] = rdb_header[key]
        # ---------------------------------------------------------------------
        # standard lbl keys
        header0 = self.lbl_hkeys(header0, output='LBL_RDB_FITS')
        # ---------------------------------------------------------------------
        # construct the parameter table
        param_table = self.params.param_table(header0)
        # ---------------------------------------------------------------------
        # set up data extensions
        datalist = [None, rdb_data['WAVE'],
                    rdb_data['DV'], rdb_data['SDV'],
                    rdb_data['D2V'], rdb_data['SD2V'],
                    rdb_data['D3V'], rdb_data['SD3V'],
                    rdb_data['RDB0'], rdb_data['RDB'],
                    param_table]
        headerlist = [header0, None, None, None,
                      None, None, None, None,
                      None, None, None]
        datatypelist = [None, 'image', 'image', 'image',
                        'image', 'image', 'image', 'image',
                        'table', 'table', 'table']
        name_list = [None, 'WAVE', 'DV', 'SDV',
                     'D2V', 'SD2V', 'D3V', 'SD3V',
                     'RDB0', 'RDB', 'PTABLE']
        # ---------------------------------------------------------------------
        # Save template to disk
        log.general('Saving tellu-cleaned file: {0}'.format(filename))
        # ---------------------------------------------------------------------
        # write to file
        io.write_fits(filename, data=datalist, header=headerlist,
                      dtype=datatypelist, names=name_list)

    def write_template(self, template_file: str, props: Dict[str, Any],
                       sci_hdict: io.LBLHeader, sci_table):
        """
        Write the template file to disk

        :param template_file: str, the file and path to write to
        :param props: dict, the template columns
        :param sci_hdict: fits Header, an input file header to copy the header
                          from to the new template file
        :param sci_table: dict, the science table in dictionary form
        :return:
        """
        # convert hdict to fits header
        sci_hdr = sci_hdict.to_fits()
        # populate primary header
        header = fits.Header()
        # copy header from reference header
        header = io.copy_header(header, sci_hdr)
        # standard lbl header keys
        header = self.lbl_hkeys(header, output='LBL_TEMPLATE')
        # Write template specific keys
        header = self.set_hkey(header, 'KW_TEMPLATE_TYPE',
                               props['template_type'])
        header = self.set_hkey(header, 'KW_TEMPLATE_COVERAGE',
                               value=props['template_coverage'])
        header = self.set_hkey(header, 'KW_TEMPLATE_BERVBINS',
                               value=props['total_nobs_berv'])
        header = self.set_hkey(header, 'KW_NTFILES', props['template_nobs'])
        # ---------------------------------------------------------------------
        # create main table
        table1 = Table()
        table1['wavelength'] = props['wavelength']
        table1['flux'] = props['flux']
        table1['eflux'] = props['eflux']
        table1['rms'] = props['rms']
        table1['flux_odd'] = props['flux_odd']
        table1['eflux_odd'] = props['eflux_odd']
        table1['rms_odd'] = props['rms_odd']
        table1['flux_even'] = props['flux_even']
        table1['eflux_even'] = props['eflux_even']
        table1['rms_even'] = props['rms_even']
        # ---------------------------------------------------------------------
        # deal with savgol fluxes being None
        if props['savgol_fluxes'] is not None:
            # loop around and add to table
            for key in props['savgol_fluxes']:
                table1[key] = props['savgol_fluxes'][key]
        # ---------------------------------------------------------------------
        # construct table 2 - the science list
        table2 = Table()
        for key in sci_table:
            table2[key] = sci_table[key]
        # ---------------------------------------------------------------------
        # the companions whose Keplerian velocities registered the spectra
        #   (PLANETS), as a third table, for the report
        data, names = [None, table1, table2], [None, 'TEMPLATE', 'SCI_TABLE']
        found = props.get('planets')
        header['PLANETS'] = (found is not None,
                             'template on BERV + Keplerian velocities')
        # SMALL_RV_SHIFT: the star's velocity taken as constant, one pass
        header['SMALLRV'] = (bool(props.get('small_rv_shift', False)),
                             'template on BERV alone, constant velocity')
        # the velocities of the spectra measured while the template was made
        #   (SMALL_RV_SHIFT False, the orbits included when known): VSYS
        header['RVITER'] = (bool(props.get('iterated', False)),
                            'VSYS measured, iterating on the velocities')
        if found is not None:
            header['PLNSTAR'] = (str(found['star']), 'star in the catalog')
            header['PLNCAT'] = (os.path.basename(found['catalog']),
                                'planet catalog used')
            table3 = Table()
            orbits = found['orbits']
            table3['name'] = [str(o.get('name', '?')) for o in orbits]
            for key in ('period', 'k', 'e', 'omega', 'tp', 't0'):
                table3[key] = [float(o[key]) if o.get(key) is not None
                               else np.nan for o in orbits]
            table3['reference'] = [str(o.get('reference', ''))
                                   for o in orbits]
            data.append(table3)
            names.append('PLANETS')
        # ---------------------------------------------------------------------
        # Save template to disk
        log.general('Saving template to file: {0}'.format(template_file))
        # ---------------------------------------------------------------------
        # write to file
        io.write_fits(template_file, data=data,
                      header=[header] + [None] * (len(data) - 1),
                      dtype=[None] + ['table'] * (len(data) - 1),
                      names=names)

    def write_tellu_cleaned(self, write_tellu_file: str, props: dict,
                            sci_hdict: io.LBLHeader,
                            science_filename: Optional[str] = None):
        """
        Write the write_tellu_file to disk

        :param write_tellu_file: str, the file and path to write to
        :param props: dictionnary output from the TELLUCLEANed code
        :param sci_hdict: fits Header, an input file header to copy the header
                          from to the new template file
        :param science_filename: str, the science filename (not used for
                                 default)
        :return:
        """
        _ = science_filename
        # convert hdict to header
        sci_hdr = sci_hdict.to_fits()
        # populate primary header
        header = fits.Header()
        # copy header from reference header
        header = io.copy_header(header, sci_hdr)
        # standard lbl keys
        header = self.lbl_hkeys(header, output='LBL_TELLU_CLEAN')
        # define the telluric parameters
        header = self.set_hkey(header, 'KW_TAU_H2O',
                               props['pre_cleaned_exponent_water'])
        header = self.set_hkey(header, 'KW_TAU_OTHERS',
                               props['pre_cleaned_exponent_others'])
        # set image as pre_cleaned_flux
        image = props['pre_cleaned_flux']
        # adding extensions that are not the flux after telluric correction
        #   (error propagation, wavelength grid)
        datalist = [None, image]
        headerlist = [header, None]
        datatypelist = [None, 'image']
        # open hdulist
        with fits.open(props['FILENAME']) as hdulist:
            # add the header for extension 1
            if len(hdulist) > 1:
                headerlist[1] = hdulist[1].header
            # loop around and add other extensions
            for hdu in hdulist[2:]:
                datalist.append(hdu.data)
                headerlist.append(hdu.header)
                if isinstance(hdu, fits.hdu.image.ImageHDU):
                    datatypelist.append('image')
                else:
                    datatypelist.append('table')
        # ---------------------------------------------------------------------
        # change the file name
        write_tellu_file = self.modify_tellu_filename(write_tellu_file)
        # ---------------------------------------------------------------------
        # Save template to disk
        log.general('Saving tellu-cleaned file: {0}'.format(write_tellu_file))
        # ---------------------------------------------------------------------
        # write to file
        io.write_fits(write_tellu_file, data=datalist,
                      header=headerlist, dtype=datatypelist)

    def write_mask(self, mask_file: str, line_table: Table,
                   pos_mask: np.ndarray, neg_mask: np.ndarray,
                   sys_vel: float, template_hdict: io.LBLHeader):
        """
        Write the mask (in lbl_mask) to disk

        :param mask_file: str, the mask path and default filename
        :param line_table: astropy table, the line table to add
        :param pos_mask: np.array, the positive weights mask
        :param neg_mask: np.array, the negative weights mask
        :param sys_vel: float, the systemic velocity for the object
        :param template_hdict: io.LBLHeader, the template header (to be copied
                               to the template)

        :return:
        """
        # get data type
        data_type = self.params['DATA_TYPE']
        # get type of mask
        mask_type = self.params['{0}_MASK_TYPE'.format(data_type)]
        # set up the three outputs
        masks = [pos_mask, neg_mask, np.ones_like(pos_mask, dtype=bool)]
        extensions = ['pos', 'neg', 'full']
        # get the template header
        template_hdr = template_hdict.to_fits()
        # ---------------------------------------------------------------------
        # loop around each file
        for it in range(len(masks)):
            # get mask
            mask = masks[it]
            # get filename: the mask type is replaced in the file name only
            #   (its last occurrence, the type the name ends with), so that
            #   a folder or an object whose name contains it stays as it is
            mask_dir, mask_name = os.path.split(mask_file)
            head, sep, tail = mask_name.rpartition(mask_type)
            if sep:
                mask_name = head + extensions[it] + tail
            new_mask_file = os.path.join(mask_dir, mask_name)
            # set up primary HDU
            header = fits.Header()
            # copy header from reference header
            header = io.copy_header(header, template_hdr)
            # add keys
            header = self.set_hkey(header, 'KW_SYSTEMIC_VELO', sys_vel * 1000)
            # standard lbl keys
            header = self.lbl_hkeys(header, output='LBL_MASK')
            # set the LBL mask tpye
            header = self.set_hkey(header, 'KW_MASK_TYPE', extensions[it])
            # log writing
            msg = 'Writing mask file to disk: {0}'
            log.general(msg.format(new_mask_file))
            # write to file
            io.write_fits(new_mask_file, data=[None, line_table[mask]],
                          header=[header, None],
                          dtype=[None, 'table'])

    @staticmethod
    def get_model_files(
        directory: str,
        url: Optional[Union[str, List[str]]],
        model_dict: Dict[str, str]
    ) -> None:
        """
        Check/get the model files from ordered model repositories.

        :param directory: str, the model directory to copy files to
        :param url: str or list of str, ordered repositories to try
        :param model_dict: Dict[str, str] - the files to get
        :return: None
        """
        if isinstance(url, str):
            url = [url]
        repositories = list(url or [])
        # loop around model files
        for key in model_dict:
            # get the filename
            filename = model_dict[key]
            # if urls or filename are not set return here - we have no mask
            if not repositories or filename is None:
                return
            # its subfolder of models: the TAPAS model in tellurics, the
            #   others are RESPROJ tables (the temperature gradients)
            subdir = 'tellurics' if 'tapas' in key.lower() else 'resproj'
            model_file = io.model_path(directory, subdir, filename)
            # deal with file already existing
            if os.path.exists(model_file):
                continue
            # try repositories in priority order
            for repository in repositories:
                fileurl = '{0}/{1}'.format(repository.rstrip('/'), filename)
                io.get_urlfile(fileurl, key, model_file, required=False)
                if os.path.exists(model_file):
                    break

    @staticmethod
    def copy_default_mask(model_directory: str, mask_directory: str,
                          filename: str):
        """
        Copy the default mask for this instrument to the mask directory

        :param model_directory: str, the model directory
        :param mask_directory: str, the mask directory
        :param filename: str, the filename to copy
        :return:
        """
        # set filename
        if filename is None:
            return
        # define input and output path
        in_path = io.model_path(model_directory, 'masks', filename)
        out_path = os.path.join(mask_directory, filename)
        # deal with file already existing
        if os.path.exists(out_path):
            return
        # only copy if we have a file to copy
        if os.path.exists(in_path):
            shutil.copy(in_path, out_path)

    # -------------------------------------------------------------------------
    # Methods that MUST be overridden by the child instrument class
    # -------------------------------------------------------------------------
    def mask_file(self, model_directory: str, mask_directory: str,
                  required: bool = True):
        """
        Make the absolute path for the mask file

        :param model_directory: str, the directory the model is located at
        :param mask_directory: str, the directory the mask should be copied to
        :param required: bool, if True checks that file exists on disk

        :return: absolute path to mask file
        """
        _ = model_directory, mask_directory
        raise self._not_implemented('mask_file')

    def template_file(self, directory: str, tkind: str,
                      required: bool = True) -> str:
        """
        Make the absolute path for the template file

        :param directory: str, the directory the file is located at
        :param required: bool, if True checks that file exists on disk

        :return: absolute path to template file
        """
        # set function name
        func_name = __NAME__ + '.Instrument.template_file()'
        # deal with no object template
        self._set_object_comparison()
        # set template name
        if tkind == 'science':
            objname = self.params['OBJECT_SCIENCE']
            template_file = self.params['SCIENCE_TEMPLATE_FILE']
        elif tkind == 'comparison':
            objname = self.params['OBJECT_COMPARISON']
            template_file = self.params['COMPARISON_TEMPLATE_FILE']
        else:
            emsg = 'tkind must be either "science" or "comparison" for {0}'
            raise base_classes.LblException(emsg.format(func_name))
        # ---------------------------------------------------------------------
        # get template file
        if template_file is None:
            basename = self.default_template_name.format(objname)
        else:
            basename = template_file
        # get absolute path
        abspath = os.path.join(directory, basename)
        # a vetted template (VETTED_<object>) is kept in
        #   models/template_<INSTRUMENT>_<DATA_SOURCE>, downloaded and
        #   written as an LBL template the first time it is looked for
        if vetted.is_vetted(objname):
            abspath = vetted.template_path(self, basename, directory)
            if not os.path.exists(abspath):
                vetted.fetch(self, objname, abspath)
        # check that this file exists
        if required:
            io.check_file_exists(abspath, '{0} template'.format(tkind))
        # return absolute path
        return abspath

    def blaze_file(self, directory: str):
        """
        Make the absolute path for the template file

        :param directory: str, the directory the file is located at

        :return: absolute path to template file
        """
        _ = self, directory
        raise self._not_implemented('blaze_file')

    #: the default blazes already said, once each per process
    _DEFAULT_BLAZES_SAID = set()

    def default_blaze_file(self) -> Optional[str]:
        """
        The default blaze of this instrument and DATA_SOURCE:
        DATA_DIR/models/default-blaze/blaze_<INSTRUMENT>_<DATA_SOURCE>.fits,
        a blaze of the setup (an ESO BLAZE_A file for NIRPS_HE ESO) put there
        once, for the spectra whose own blaze, the one their header names,
        is not in the calibration folder. None without a DATA_DIR.

        :return: str, its path (it may not exist), or None
        """
        data_dir = self.params.get('DATA_DIR')
        if not data_dir:
            return None
        name = 'blaze_{0}_{1}.fits'.format(
            str(self.params['INSTRUMENT']).upper(),
            str(self.params['DATA_SOURCE']).upper())
        return os.path.join(str(data_dir), 'models', 'default-blaze', name)

    def blaze_path(self, calib_directory: str,
                   blaze_file: Optional[str]) -> str:
        """
        The blaze of a spectrum: the file its header names, in the
        calibration folder; when it is not there, the default blaze of the
        setup (default_blaze_file), said once. Without either, LBL stops,
        saying where a default blaze can go.

        :param calib_directory: str, the calibration folder
        :param blaze_file: str, the file the spectrum's header names (None
                           when it names none)

        :return: str, the blaze to read
        """
        named = None
        if blaze_file not in (None, '', 'None'):
            named = os.path.join(calib_directory, blaze_file)
            if os.path.exists(named):
                return named
            # the name as a disk under Windows can hold it (no colon): the
            #   window writes the blazes of ESO under it
            portable = os.path.join(calib_directory,
                                    io.portable_name(blaze_file))
            if os.path.exists(portable):
                return portable
        default = self.default_blaze_file()
        if default is not None and os.path.exists(default):
            if default not in Instrument._DEFAULT_BLAZES_SAID:
                Instrument._DEFAULT_BLAZES_SAID.add(default)
                msg = ('Blaze {0} is not in {1}: the default blaze of {2} {3}'
                       ' is used instead ({4}), for this spectrum and every'
                       ' other whose own blaze is missing')
                margs = [blaze_file, calib_directory,
                        self.params['INSTRUMENT'],
                        self.params['DATA_SOURCE'], default]
                log.warning(msg.format(*margs))
            return default
        emsg = ('Blaze {0} is not in {1}, and {2} {3} has no default blaze:'
                ' put the blaze of the night there, or a blaze of this'
                ' setup as {4}, which is then used for every spectrum whose'
                ' own blaze is missing')
        eargs = [blaze_file, calib_directory, self.params['INSTRUMENT'],
                self.params['DATA_SOURCE'],
                default or 'DATA_DIR/models/default-blaze/blaze_'
                           '<INSTRUMENT>_<DATA_SOURCE>.fits']
        raise base_classes.LblException(emsg.format(*eargs))

    def load_blaze(self, filename: str, science_file: Optional[str] = None,
                   normalize: bool = True):
        """
        Load a blaze file

        :param filename: str, absolute path to filename
        :param science_file: str, a science file (to load the wave solution
                             from) we expect this science file wave solution
                             to be the wave solution required for the blaze
        :param normalize: bool, if True normalized the blaze per order

        :return: data (np.ndarray) or None
        """
        _ = self, filename, normalize
        raise self._not_implemented('load_blaze')

    def load_science_file(self, science_file: str
                          ) -> Tuple[np.ndarray, io.LBLHeader]:
        """
        Load a science exposure

        Note data should be a 2D array (even if data is 1D)
        Treat 1D data as a single order?

        :param science_file: str, absolute path to filename

        :return: tuple, data (np.ndarray) and header (io.LBLHeader)
        """
        # load the first extension of each
        sci_data = io.load_fits(science_file, kind='science fits file')
        sci_hdr = self.load_header(science_file, kind='science fits file')
        # return data and header
        return sci_data, sci_hdr

    def science_flux_column(self) -> Optional[Tuple[str, str]]:
        """
        Where a science file holds its flux when the flux is a COLUMN OF A
        TABLE rather than an image: (extension name, column name).

        What a program needs to write a science file back with its flux
        changed (the PCA2D correction, lbl.pca2d.reconstruct): a copy of the
        file, the same in every other respect, that load_science_file reads
        back. The flux load_science_file returns must be proportional to
        that column, sample by sample (EXPRES: the column times the blaze,
        another column), so that a flux multiplied by some factor is the
        column multiplied by the same factor, and everything else in the
        file stays as it is.

        None (the default): the flux is an image, the first extension that
        holds data, as io.load_fits reads it with no extension named.

        :return: tuple (extension, column), or None for an image
        """
        return None

    def get_berv_transmission(self, sci_hdr: io.LBLHeader) -> float:
        """
        The BERV the TELLURIC TRANSMISSION must be shifted by, in m/s.

        Not the same question as get_berv, which answers "what is left to
        apply to reach the star's frame". TAPAS describes the atmosphere, so
        it lives in the observer frame: when the wave solution we are handed
        is already barycentric, the transmission has to be evaluated at the
        wavelengths the ground sees.

        THIS IS A CORRECTION FOR THE OPTICAL. The infrared spectrographs
        arrive already telluric-corrected from APERO and have
        DO_TELLUCLEAN = False (spirou.py:180, nirps.py:183), so this recipe
        never runs on them. It is the optical classes, which clean their own
        tellurics and are handed a barycentric grid, that need the shift.

        Zero by default, so nothing moves unless a class says otherwise.

        :param sci_hdr: io.LBLHeader, the science header

        :return: float, the velocity in m/s, 0.0 for no shift
        """
        _ = sci_hdr
        return 0.0

    def pca2d_settings(self) -> Dict[str, Dict[str, Any]]:
        """
        The instrument-dependent settings of the PCA2D precleaning
        (lbl.pca2d), as one layer of its configuration: the sections and
        keys of lbl/pca2d/nominal.yaml that depend on the instrument.

        They come from this class: its PCA2D_* parameters, its wavelength
        domain (wavemin, wavemax), its resolving power (APPROX_RESOLUTION),
        and the photometric bands of lbl.core.astro that overlap its domain.
        A class changes them in its param_override, never PCA2D's code.

        :return: dict, {section: {key: value}}
        """
        if self.wavemin is None or self.wavemax is None:
            emsg = ('Instrument {0} has no wavelength domain (wavemin, '
                    'wavemax), which PCA2D needs')
            raise LblException(emsg.format(self.name))
        wavemin, wavemax = float(self.wavemin), float(self.wavemax)
        # the photometric bands that overlap the domain: PCA2D fits its
        #   components on the part of each that its grid covers
        bands = dict()
        for band in astro.bands:
            if band.maximum > wavemin and band.minimum < wavemax:
                bands[band.name] = [band.minimum, band.maximum]
        settings = dict()
        settings['lbl'] = dict(instrument=self.params['INSTRUMENT'],
                               data_source=self.params['DATA_SOURCE'])
        settings['input'] = dict(
            format=self.params['PCA2D_INPUT_FORMAT'],
            extensions=self.params['PCA2D_TFITS_EXTENSIONS'],
            pattern=self.params['PCA2D_INPUT_PATTERN'],
            to_observer=self.params['PCA2D_TO_OBSERVER'],
            nightly_stack=self.params['PCA2D_NIGHTLY_STACK'],
            header_keys=self.pca2d_header_keys())
        # the anchor of PCA2D's log-uniform grid is a whole number of nm at
        #   or below the bluest wavelength, so that every run of an
        #   instrument samples the same wavelengths
        settings['domain'] = dict(wave_min=wavemin, wave_max=wavemax,
                                  wave0=float(np.floor(wavemin)), bands=bands)
        settings['twoframe'] = dict(
            resolution=self.params['APPROX_RESOLUTION'],
            n_earth=self.params['PCA2D_N_EARTH'])
        settings['correct'] = dict(mask_share=self.params['PCA2D_MASK_SHARE'])
        settings['quality'] = dict(drs_modes=self.params['PCA2D_DRS_MODES'])
        settings['output'] = dict(windows=list(self.params['PCA2D_WINDOWS']
                                               or []))
        return settings

    def pca2d_header_keys(self) -> Dict[str, List[str]]:
        """
        The header keywords PCA2D reads into its metadata when it reads the
        files itself (APERO t.fits and s1d), by PCA2D's name for each: the
        keywords of this class's KW_* parameters, in the order they are
        tried (the first the header has is used). An empty list for what
        this instrument does not write.

        :return: dict, {metadata name: [keyword, ...]}
        """
        def keys(*names) -> List[str]:
            out = []
            for name in names:
                value = self.params[name] if name in self.params else None
                if value is None:
                    continue
                if isinstance(value, (list, tuple)):
                    out += [str(v) for v in value if v]
                else:
                    out.append(str(value))
            return out

        return dict(bjd=keys('KW_BJD'),
                    mjdmid=keys('KW_MID_EXP_TIME', 'KW_MJDATE'),
                    berv=keys('KW_BERV'), bervmax=keys('KW_BERVMAX'),
                    exptime=keys('KW_EXPTIME'),
                    airmass_start=keys('KW_AIRMASS'),
                    airmass_end=keys('KW_AIRMASS_END', 'KW_AIRMASS'),
                    seeing=keys('KW_SEEING'), humidity=keys('KW_HUMIDITY'),
                    sun_elevation=keys('KW_SUN_ELEVATION'),
                    drs_mode=keys('KW_DRS_MODE'),
                    dprtype=keys('KW_DPRTYPE'), object=keys('KW_OBJNAME'),
                    drsobjn=keys('KW_DRSOBJN'),
                    teff=keys('KW_TEMPERATURE'))

    def write_pca2d_corrected(
            self, science_file: str, outpath: str, factor: np.ndarray,
            header_updates: Dict[str, Tuple[Any, str]],
            history: Optional[List[str]] = None) -> None:
        """
        Write a copy of `science_file` at `outpath`, its flux multiplied
        by `factor` wherever this instrument's file holds it, every
        other field (wavelengths, blaze, provenance...) untouched: the
        corrected file keeps this instrument's own native format and is
        read back by `load_science_file` exactly as the original was,
        so nothing downstream (lbl_compute, lbl_compile...) has to know
        a correction was applied at all.

        `factor` is the LBL-level flux's own multiplier, same shape as
        load_science_file's flux (a NaN blanks that sample): not the
        corrected flux itself, since what the file holds is not always
        that flux but is always proportional to it, sample by sample
        (science_flux_column). `header_updates` is {key: (value,
        comment)}, added to the file's own header/metadata; `history`
        lines are appended to it. This default implementation is FITS:
        every instrument whose science file is not FITS (MaroonX)
        overrides it.

        :param science_file: str, the file PCA2D is correcting
        :param outpath: str, where to write the corrected copy
        :param factor: np.ndarray, multiplies the flux, same shape
        :param header_updates: dict, {key: (value, comment)}
        :param history: list of str, HISTORY lines to add

        :return: None, writes outpath
        """
        from lbl.pca2d import readers as pca2d_readers
        from lbl.pca2d.io import robust_open
        with robust_open(science_file) as hdulist:
            out = fits.HDUList([hdu_it.copy() for hdu_it in hdulist])
        flux_ref, _ = self.load_science_file(science_file)
        flux_ref = np.atleast_2d(np.asarray(flux_ref, dtype=float))
        place = pca2d_readers.flux_place(self, science_file, flux_ref)
        if place is None:
            emsg = ('{0}: cannot find where the flux is in the file, so'
                   ' nothing is written rather than writing in the wrong'
                   ' place')
            eargs = [os.path.basename(science_file)]
            raise base_classes.LblPCA2DException(emsg.format(*eargs))
        pca2d_readers.scale_flux(out, place, factor)
        head = out[0].header
        for key, (value, comment) in header_updates.items():
            head[key] = (value, comment)
        for line in history or []:
            head.add_history(line)
        out.writeto(outpath, overwrite=True)
        out.close()

    def telluric_zero_point_figure(self, plt: Any, filename: str,
                                   tapas_file: Optional[str] = None,
                                   title: str = '') -> Any:
        """
        The zero point from the tellurics of one exposure, drawn: the
        report's own diagnostic for an instrument with no simultaneous
        reference (no FP, no drift), fitting a velocity directly on the
        telluric lines of that exposure. None (the default): this
        instrument has a simultaneous reference and never needed this
        page; an instrument without one (ESPaDOnS) overrides it.

        :param plt: matplotlib.pyplot, already imported by the caller
        :param filename: str, the exposure to fit
        :param tapas_file: str, the TAPAS model to fit against
        :param title: str, the page's title

        :return: the figure, or None
        """
        _ = plt, filename, tapas_file, title
        return None

    def get_mask_systemic_vel(self, mask_file: str) -> float:
        """
        Get the systemic velocity in m/s of the mask

        :param mask_file: the absolute path to the mask file

        :return: float, systemic velocity in m/s
        """
        raise self._not_implemented('get_mask_systemic_vel')

    def science_files(self, directory: str):
        """
        List the absolute paths of all science files

        :param directory: str, the directory the file is located at

        :return: absolute path to template file
        """
        _ = directory
        raise self._not_implemented('science_files')

    def spectrum_files(self, directory: str) -> List[str]:
        """
        The spectra of a folder as this instrument names them: the files
        matching its INPUT_FILE (the class's own, or the wrap's), the
        pattern every science_files globs. Unlike science_files, any folder
        (not only OBJECT_SCIENCE's), and an empty list when none match.
        Never every file of the folder: an injection test's record
        (lbl.science.injection.RECORD) sits beside the spectra

        :param directory: str, the folder

        :return: list of str, the sorted absolute paths of its spectra
        """
        pattern = os.path.basename(str(self.params['INPUT_FILE'] or '*'))
        paths = glob.glob(os.path.join(os.path.abspath(directory), pattern))
        return sorted(path for path in paths if os.path.isfile(path)
                      and os.path.basename(path) != injection.RECORD)

    def sort_science_files(self, science_files: List[str]) -> List[str]:
        """
        Sort science files (instrument specific)

        :param science_files: list of strings - list of science files

        :return: list of strings - sorted list of science files
        """
        # default, don't sort just return
        return science_files

    def load_blaze_from_science(self, science_file: str,
                                sci_image: np.ndarray,
                                sci_hdr: io.LBLHeader, calib_directory: str,
                                normalize: bool = True):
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
        _ = sci_image, sci_hdr, calib_directory, normalize
        raise self._not_implemented('load_blaze_from_science')

    def no_blaze_corr(self, sci_image: np.ndarray, sci_wave: np.ndarray):
        """
        If we do not have a blaze we need to create an artificial one so that
        the s1d has a proper weighting

        :param sci_image: the science image (will be unblazed corrected)
        :param sci_wave: the wavelength solution for the science image

        :return: Tuple, 1. the unblazed science_image, 2. the artifical blaze
        """
        _ = sci_image, sci_wave
        raise self._not_implemented('no_blaze_corr')

    def norm_blaze_params(self) -> Tuple[int, List[tuple]]:
        """
        Define the smart_blaze_norm parameters for an instrument
        :return:
        """
        # define the degree to fit
        blaze_nth_deg = 9
        # define the bad regions
        #   In form: bad_domain = [[start1, end1], [start2, end2], ...]
        bad_domain = []
        # return blaze nth deg and bad domains
        return blaze_nth_deg, bad_domain

    def get_wave_solution(self, science_filename: Optional[str] = None,
                          data: Optional[np.ndarray] = None,
                          header: Optional[io.LBLHeader] = None):
        """
        Get a wave solution from a file

        :param science_filename: str, the absolute path to the file - for
                                 spirou this is a file with the wave solution
                                 in the header
        :param header: io.LBLHeader, this is the header to use (if not given
                       requires filename to be set to load header)
        :param data: np.ndarray, this must be set along with header (if not
                     give we require filename to be set to load data)

        :return: np.ndarray, the wave map. Shape = (num orders x num pixels)
        """
        _ = science_filename, data, header
        raise self._not_implemented('get_wave_solution')

    def get_sample_wave_grid(self, calib_dir: str, science_file: str):
        """
        Get the sample wave grid
        """
        # get the sample wave grid filename
        sample_wavegrid_file = self.params['SAMPLE_WAVE_GRID_FILE']
        # get the wave grid path
        save_wavegrid_path = os.path.join(calib_dir, sample_wavegrid_file)
        # check if wave grid exists - if it does just load it
        if os.path.exists(save_wavegrid_path):
            # print loading
            msg = 'Loading sample wavegrid: {0}'
            log.general(msg.format(save_wavegrid_path))
            # return the wave grid
            wavegrid = io.load_fits(save_wavegrid_path)
            return wavegrid
        # else get it from the wave solution
        else:
            # print loading
            msg = 'Creating sample wavegrid from {0}'
            log.general(msg.format(science_file))
            # get wave grid from the supplied filename
            wavegrid = self.get_wave_solution(science_file)
            header_dict = self.load_header(science_file)
            # convert header to fits
            header = header_dict.to_fits()
            # write the file to the calibration directory
            io.write_fits(save_wavegrid_path, data=[None, wavegrid],
                          header=[header, None], dtype=[None, 'image'])
            # return the wave grid
            return wavegrid

    def drift_condition(self, table_row: Table.Row):
        """
        Extra drift condition on a column to identify the correct reference
        file

        :param table_row: astropy.table.row.Row - the row of the table
                          to check against

        :return: True if reference file, False else-wise
        """
        _ = table_row
        raise self._not_implemented('drift_condition')

    def load_bad_hdr_keys(self):
        """
        Load the bad values and bad key for spirou

        :return: tuple, 1. the list of bad values, 2. the bad key in
                 a file header to check against bad values
        """
        raise self._not_implemented('load_bad_hdr_keys')

    def get_berv(self, sci_hdr: io.LBLHeader):
        """
        Get the Barycenteric correction for the RV

        :param sci_hdr: io.LBLHeader, the science header

        :return:
        """
        _ = sci_hdr
        raise self._not_implemented('get_berv')

    def populate_sci_table(self, filename: str, tdict: dict,
                           sci_hdr: io.LBLHeader, berv: float = 0.0):
        """
        Populate the science table

        :param filename: str, the filename of the science image
        :param tdict: dictionary, the storage dictionary for science table
                      can be empty or have previous rows to append to
        :param sci_hdr: fits Header, the header of the science image
        :param berv: float, the berv value to add to storage dictionary

        :return: dict, a dictionary table of the science parameters
        """
        _ = filename, tdict, sci_hdr, berv
        raise self._not_implemented('populate_sci_table')

    def sort_files_by_hkey(self, science_files: List[str],
                           hkey='KW_MID_EXP_TIME') -> List[str]:
        """
        Sort science files by a header key

        :param science_files: list of strings, list of files to load
        :param hkey: str, the header key or constant in params to load

        :return: list of strings, science files in order
        """
        # get tqdm
        tqdm = base.tqdm_module(self.params['USE_TQDM'], log.console_verbosity)
        # deal with hkey in params
        if hkey in self.params:
            hkey = self.params[hkey]
        # filtering files
        largs = [len(science_files), hkey]
        log.general('Sorting {0} files by {1}...'.format(*largs))
        # storage
        keep_files = []
        keep_time = []
        # loop around science files
        for science_file in tqdm(science_files):
            # load science file header (only hkey is used)
            sci_hdr = self.load_header_keys(science_file, [hkey])
            # get mjdmid
            mjdmid = sci_hdr[hkey]
            keep_files.append(science_file)
            keep_time.append(mjdmid)
        # ---------------------------------------------------------------------
        # sort by time
        sort_mask = np.argsort(keep_time)
        keep_files = list(np.array(keep_files)[sort_mask])
        # ---------------------------------------------------------------------
        return keep_files

    def filter_files(self, science_files: List[str]) -> List[str]:
        """
        Filter calibrations - no simutaenous calibrations

        :param science_files: list of science filenames

        :return: list of str, the filters calibration filenames
        """
        # get tqdm
        tqdm = base.tqdm_module(self.params['USE_TQDM'], log.console_verbosity)
        # get mjd start and end
        start = self.params['TEMPLATE_MJDSTART']
        end = self.params['TEMPLATE_MJDEND']
        # if we have a science observation and start and end are None we don't
        #   need to filter
        mcond2 = start in [None, 'None', '']
        mcond3 = end in [None, 'None', '']
        # return all files if this is the case
        if mcond2 and mcond3:
            return self.sort_files_by_hkey(science_files)
        # filtering files
        log.general('Filtering {0} files...'.format(self.params['DATA_TYPE']))
        # storage
        keep_files = []
        keep_time = []
        # loop around science files
        for science_file in tqdm(science_files):
            # load science file header
            sci_hdr = self.load_header(science_file)
            # -----------------------------------------------------------------
            # must check time frame (if present) for FP
            cond2, cond3 = True, True
            # get mjdmid: the limits are MJDs, the key may hold a BJD
            mjdmid = self.to_mjd(sci_hdr[self.params['KW_MID_EXP_TIME']])
            # check start time for FP calibration
            if not mcond2:
                cond2 = mjdmid >= start
            # check end time for FP calibration
            if not mcond3:
                cond3 = mjdmid <= end
            # -----------------------------------------------------------------
            # if all conditions are met keep files
            if cond2 and cond3:
                keep_files.append(science_file)
                keep_time.append(mjdmid)
            # -----------------------------------------------------------------
        # if we have no files break here
        if len(keep_files) == 0:
            emsg = ('Object is classified as science however none of the'
                    'files provide have:')
            # add info about the range of files (if FP files)
            if not mcond2:
                emsg += '\n\tMJDMID>{0}'
            if not mcond3:
                emsg += '\n\tMJDMID<{1}'
            # tell the user what they can do to fix this - we don't want emails
            emsg += ('\nPlease define a template and do not run the '
                     'template code or add some valid files')
            # get error arguments
            eargs = [start, end]
            # raise exception - we need some files to make a template!
            raise base_classes.LblException(emsg.format(*eargs))
        else:
            msg = ('Object is classified as science. Found {0} files'
                   ' ignoring {1} other files')
            margs = [len(keep_files),
                     len(science_files) - len(keep_files)]
            log.info(msg.format(*margs))
        # ---------------------------------------------------------------------
        # sort by time
        sort_mask = np.argsort(keep_time)
        keep_files = list(np.array(keep_files)[sort_mask])
        # ---------------------------------------------------------------------
        # return only files with DPRTYPE same in both fibers
        return keep_files

    def rdb_columns(self):
        """
        Define the fits header columns names to add to the RDB file

        :return:
        """
        _ = self
        raise self._not_implemented('rdb_columns')

    def fix_lblrv_header(self, header: io.LBLHeader):
        """
        Fix the LBL RV header

        :param header: io.LBLHeader, the LBL RV fits file header

        :return: io.LBLHeader, the updated LBL RV fits file header
        """
        _ = header
        raise self._not_implemented('fix_lblrv_header')

    def get_rjd_value(self, header: io.LBLHeader):

        """
        Get the rjd either from KW_MID_EXP_TIME or KW_BJD
        time returned is in MJD (not JD)

        :param header: io.LBLHeader - the LBL rv header
        :return:
        """
        _ = header
        raise self._not_implemented('get_rjd_value')

    def get_plot_date(self, header: io.LBLHeader):
        """
        Get the matplotlib plotting date

        :param header: io.LBLHeader - the LBL rv header

        :return: float, the plot date
        """
        _ = header
        raise self._not_implemented('get_plot_date')

    def get_binned_parameters(self):
        """
        Defines a "binning dictionary" splitting up the array by:

        - bands  (in wavelength)  [bands / blue_end / red_end]

        - cross order (in pixels) [xbin_names / xbin_low / xbin_high]

        :return: dict, the binned dictionary
        """
        raise self._not_implemented('get_binned_parameters')

    def modify_tellu_filename(self, filename: str) -> str:
        """
        Modifier for the telluric filename (default is to do nothing)

        :param filename: str, the filename to modify

        :return: str, the modified filename
        """
        return filename

    def get_uniform_binned_parameters(self, binned: Dict[str, list]
                                      ) -> Dict[str, list]:
        """
        Define "magic" binned regions from starting wavelength to end wavelength
        (defined by COMPIL_WAVE_MIN and COMPIL_WAVE_MAX)

        These are binned by wavelength into COMPIL_NUM_MAGIC_BANDS number of
        bins

        If COMPIL_ADD_MAGIC_BANDS is False this function does not add any
        magic bins

        :param binned: dict, the binned dictionary from get_binned_parameters
        :return: dict, the updated binned directory (if COMPIL_ADD_MAGIC_BANDS)
        """
        # get the pre-defined start and end wavelenghts
        wave0 = self.params['COMPIL_WAVE_MIN']
        wave1 = self.params['COMPIL_WAVE_MAX']
        # whether to use magic bins
        use_magic = self.params['COMPIL_ADD_UNIFORM_WAVEBIN']
        # get the number of bins to use
        nbins = self.params['COMPIL_NUM_UNIFORM_WAVEBIN']
        # ---------------------------------------------------------------------
        # if we aren't using magic bins return here
        if not use_magic:
            return binned
        # ---------------------------------------------------------------------
        # work out the
        logwaveratio = np.log(wave1 / wave0)
        # redefining wave1 to have a round number of velocity bins
        # get the positions for "magic length"
        plen_magic = np.arange(nbins + 1)
        # define the magic grid to use in ccf
        magic_grid = np.exp((plen_magic / nbins) * logwaveratio) * wave0
        # work out the mean magic grid positions
        mean_magic_grid = 0.5 * (magic_grid[:-1] + magic_grid[1:])
        # loop around mean magic grid (one shorter than magic grid)
        for v_it, vel in enumerate(mean_magic_grid):
            # contstruct band name
            band_name = '{0}nm'.format(int(vel))
            # append the band name
            binned['bands'].append(band_name)
            # blue end is the nth element in magic grid
            binned['blue_end'].append(magic_grid[v_it])
            # red end is the nth+1 element in magic grid
            binned['red_end'].append(magic_grid[v_it + 1])
            # make sure we do not use regions for magic binned parameters
            binned['use_regions'].append(False)
        # finally return the updated binned dictionary
        return binned

    def detector_npixel(self) -> int:
        """
        The number of pixels along an order: the class's npixel where it is
        known, else the width of the sample wave grid in the calib directory
        (written from a real science file by get_sample_wave_grid), else 4096

        :return: int, the number of pixels along an order
        """
        if self.npixel is not None:
            return int(self.npixel)
        data_dir = self.params['DATA_DIR'] if 'DATA_DIR' in self.params else None
        grid_file = self.params['SAMPLE_WAVE_GRID_FILE']
        if data_dir not in [None, 'None', ''] and grid_file not in [None, '']:
            path = os.path.join(data_dir, self.params['CALIB_SUBDIR'],
                                grid_file)
            if os.path.exists(path):
                with fits.open(path) as hdulist:
                    for hdu in hdulist:
                        if hdu.header.get('NAXIS', 0) == 2:
                            # keep it: compil calls this once per file
                            self.npixel = int(hdu.header['NAXIS1'])
                            return self.npixel
        return 4096

    def pixel_regions(self) -> Tuple[List[str], List[float], List[float]]:
        """
        The cross order regions of get_binned_parameters: '' (every line, with
        no pixel limit) and the two halves of the detector. On a 4096-pixel
        detector the halves keep the names they always had (_0-2044 and
        _2044-4088, rdb columns); otherwise their names give their limits

        :return: tuple, 1. the region names (suffices), 2. the lower and
                 3. the upper x pixel of each region
        """
        npixel = self.detector_npixel()
        half = npixel // 2
        if npixel == 4096:
            region_names = ['', '_0-2044', '_2044-4088']
        else:
            region_names = ['', '_0-{0}'.format(half),
                            '_{0}-{1}'.format(half, npixel)]
        region_low = [-np.inf, 0, half]
        region_high = [np.inf, half, npixel]
        return region_names, region_low, region_high

    def get_epoch_groups(self, rdb_table: Table
                         ) -> Tuple[np.ndarray, np.ndarray]:
        """
        For a given instrument this is how we define epochs
        returns the epoch groupings, and the value of the epoch for each
        row in rdb_table

        :param rdb_table: astropy.table.Table - the rdb table (source of epoch
                          information)

        :return: tuple, 1. the epoch groupings, 2. the value of the epoch for
                 each row of the rdb_table
        """
        # get the date col from params
        kw_mjd = self.params['KW_MJDATE']
        # get the earth location parameter
        earth_location = self.params['EARTH_LOCATION']
        # deal with not having EARTH_LOCATION (backwards compatibility)
        if earth_location is None:
            emsg = 'EARTH_LOCATION is not defined in the instrument '
            raise base_classes.LblException(emsg)
        # the site's longitude, from astropy, as everywhere in LBL that
        #   cuts nights (astro.observatory_longitude): an epoch is a night,
        #   from local mean noon to local mean noon, the boundaries of
        #   astro.night_number
        try:
            longitude = astro.observatory_longitude(self.params)
        except Exception as e:
            emsg = ('Problem with EARTH_LOCATION {0} in '
                    'astropy.coordinates.EarthLocation\n\tError {1}: {2}')
            eargs = [earth_location, type(e), str(e)]
            raise base_classes.LblException(emsg.format(*eargs))
        # get times from rdb table and force to floats: bin_by_time counts
        #   days from UT midnight, so a BJD must first become an MJD or the
        #   nights are cut at local midnight rather than at local noon
        times = self.to_mjd(np.array(rdb_table[kw_mjd], dtype=float))
        # get local time at midnight
        epoch_values = mp.bin_by_time(longitude, times, day_frac=0)
        # get the unique epoch groups
        epoch_groups = np.unique(epoch_values)
        # return the epoch groupings and epoch values
        return epoch_groups, epoch_values

    def find_inputs(self):
        """
        Find the input files for an instrument and copy them to the correct
        places

        :return:
        """
        # return the epoch groupings and epoch values
        raise self._not_implemented('find_inputs')

    @staticmethod
    def add_dict_list_value(store: Dict[str, Any], key: str,
                            value: Any) -> Dict[str, list]:
        """
        Add a value to a dictionary store

        :param store: dict, the storage dictionary to store lists in
        :param key: str, the key to add/update dictionary
        :param value: Any, the value to add to the dictionary key list

        :return: dict, the updated store
        """
        # if we don't have key add it
        if key not in store:
            store[key] = [value]
        # if we do append the list
        else:
            store[key].append(value)
        # return the dictionary
        return store

    @staticmethod
    def get_stellar_model_format_dict(params: base_classes.ParamDict) -> dict:
        """
        Get the format dictionary for the stellar model URLS from
        the supplied header

        default uses the phoenix models from Goettigen

        :param params: ParamDict, the parameter dictionary of constants for
                       this instrument

        :return:
        """
        # set up format dictionary
        fdict = dict()
        # ---------------------------------------------------------------------
        # define the temperature range of the grids
        teff_min = 3000
        teff_max = 6000
        teff_step = 100
        teff_range = np.arange(teff_min, teff_max + teff_step, teff_step)
        # ---------------------------------------------------------------------
        # define a z range of the grids
        z_min = 0.0
        z_max = 0.0
        z_step = 1.0
        z_range = np.arange(z_min, z_max + z_step, z_step)
        # ---------------------------------------------------------------------
        # define a log g range of the grids
        logg_min = 0.0
        logg_max = 6.0
        logg_step = 0.5
        logg_range = np.arange(logg_min, logg_max + logg_step, logg_step)
        # ---------------------------------------------------------------------
        # define a alpha range of the grids
        alpha_min = 0.0
        alpha_max = 0.0
        alpha_step = 0.2
        alpha_range = np.arange(alpha_min, alpha_max + alpha_step, alpha_step)
        # ---------------------------------------------------------------------
        # get default teff
        if params['OBJECT_TEFF'] in ['None', '', None]:
            emsg = 'Teff is require. Please add OBJECT_TEFF to config'
            raise LblException(emsg)
        else:
            input_teff = params['OBJECT_TEFF']
        # need to convert this to a closest teff
        teff = _get_closest(input_teff, teff_range)
        # ---------------------------------------------------------------------
        # get the closest log g
        logg = _get_closest(params['OBJECT_LOGG'], logg_range)
        # ---------------------------------------------------------------------
        # get the closest Fe/H
        zvalue = _get_closest(params['OBJECT_Z'], z_range)
        # ---------------------------------------------------------------------
        # get the  closest Fe/H
        alpha = _get_closest(params['OBJECT_ALPHA'], alpha_range)
        # ---------------------------------------------------------------------
        # add to format dictionary
        fdict['TEFF'] = '{0:05d}'.format(int(teff))
        fdict['LOGG'] = '{0:.2f}'.format(logg)
        fdict['ZVALUE'] = '{0:.1f}'.format(zvalue)
        if zvalue == 0:
            fdict['ZSTR'] = 'Z-0.0'
        else:
            fdict['ZSTR'] = 'Z{0:+.1f}'.format(zvalue)
        fdict['AVALUE'] = alpha
        if alpha != 0:
            fdict['ASTR'] = '.Alpha={0:+.2f}'.format(alpha)
        else:
            fdict['ASTR'] = ''
        # return the format dictionary
        return fdict


# =============================================================================
# worker functions
# =============================================================================
def _get_closest(value: float, values: np.ndarray):
    """
    Find the closest value to an array of values

    :param value: float, the value to find the closest of
    :param values: np.ndarray, the values in which to choose a closest value
    :return:
    """
    # find the position of the closest
    pos = np.argmin(abs(value - values))
    # return the closest value
    return values[pos]


# =============================================================================
# Start of code
# =============================================================================
if __name__ == "__main__":
    # print hello world
    print('Hello World')

# =============================================================================
# End of code
# =============================================================================
