#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Default parameters (non-instrument specific)

Created on 2021-03-15

@author: cook
"""
from typing import Any, Tuple

from lbl.core import base
from lbl.core import base_classes

# =============================================================================
# Define variables
# =============================================================================
__NAME__ = 'core.parameters.py'
__version__ = base.__version__
__date__ = base.__date__
__authors__ = base.__authors__
# set up parameter dictionary
params = base_classes.ParamDict()

# =============================================================================
# Define general parameters
# =============================================================================
# add default params - can be None
params.set(key='CONFIG_FILE', value=None, source=__NAME__,
           desc='Config file for user settings (absolute path)',
           arg='--config', dtype=str)

# add main data directory (structure assumed below)
params.set(key='DATA_DIR', value=None, source=__NAME__,
           desc='Main data directory (absolute path)',
           arg='--datadir', dtype=str, not_none=True)

# add masks sub directory (relative to data directory)
params.set(key='MASK_SUBDIR', value='masks', source=__NAME__,
           desc='mask sub directory (relative to data directory)',
           arg='--maskdir', dtype=str)

# add template sub directory (relative to data directory)
params.set(key='TEMPLATE_SUBDIR', value='templates', source=__NAME__,
           desc='template sub directory (relative to data directory)',
           arg='--templatedir', dtype=str)

# add calib sub directory (relative to data directory)
params.set(key='CALIB_SUBDIR', value='calib', source=__NAME__,
           desc='calib sub directory (relative to data directory)',
           arg='--calibdir', dtype=str)

# add science sub directory (relative to data directory)
params.set(key='SCIENCE_SUBDIR', value='science', source=__NAME__,
           desc='science sub directory (relative to data directory)',
           arg='--scidir', dtype=str)

# add lblrv sub directory (relative to data directory)
params.set(key='LBLRV_SUBDIR', value='lblrv', source=__NAME__,
           desc='LBL RV sub directory (relative to data directory)',
           arg='--lblrvdir', dtype=str)

# add lblreftable sub directory (relative to data directory)
params.set(key='LBLREFTAB_SUBDIR', value='lblreftable', source=__NAME__,
           desc='LBL ref table sub directory (relative to data directory)',
           arg='--lblreftabdir', dtype=str)

# add lblrdb sub directory (relative to data directory)
params.set(key='LBLRDB_SUBDIR', value='lblrdb', source=__NAME__,
           desc='LBL RDB sub directory (relative to data directory)',
           arg='--lblrdbdir', dtype=str)

# add instrument
params.set(key='INSTRUMENT', value=None, source=__NAME__,
           desc='The instrument to use', options=base.INSTRUMENTS,
           arg='--instrument', dtype=str, not_none=True)

# add data source
params.set(key='DATA_SOURCE', value='None', source=__NAME__,
           desc='The data source to use',
           arg='--data_source', dtype=str, not_none=True)

# add instrument earth location (for use in astropy.coordinates.EarthLocation)
# Must be in this list: Must be in this list:
# https://github.com/astropy/astropy-data/blob/gh-pages/coordinates/sites.json
params.set(key='EARTH_LOCATION', value=None, source=__NAME__,
           desc='The instrument earth location (for use in '
                'astropy.coordinates.EarthLocation)',
           dtype=str, not_none=True)

# Define whether to skip done files
params.set(key='SKIP_DONE', value=False, source=__NAME__,
           desc='Whether to skip done files',
           arg='--skip_done', dtype=bool)

# Define whether to skip done files
params.set(key='OVERWRITE', value=False, source=__NAME__,
           desc='Whether to overwrite files that already exist',
           arg='--overwrite', dtype=bool)

# Define the verbosity level
params.set(key='VERBOSE', value=2, source=__NAME__, options=[0, 1, 2],
           desc='Verbosity 0=only warnings/errors, 1=info/warnings/errors,'
                '2=general/info/warning/errors  (default is 2)',
           arg='--verbose', dtype=int)

# Define whether to use tqdm (if verbose = 2)
params.set(key='USE_TQDM', value=True, source=__NAME__, dtype=bool,
           desc='Whether to use tqdm module in loops (only for verbose=2)')

# Define whether to add program id to the logging message
params.set(key='PROGRAM', value=None, source=__NAME__, dtype=str,
           desc='Whether to add program id to the logging message',
           arg='--program')

# Define whether to write RDB fits files
params.set(key='WRITE_RDB_FITS', value=True, source=__NAME__,
           dtype=bool, desc='whether to write RDB fits files')

# Define fiber of files (required for some modes before reading header
#    - not used in many modes as we can read header of input files)
params.set(key='FORCE_FIBER', value=None, source=__NAME__, dtype=str,
           desc='Fiber of files (required for some modes before reading '
                'header - not used in many modes as we can read header of '
                'input files)')

# Define the flux extension name (required for some modes)
params.set(key='FLUX_EXTENSION_NAME', value=None, source=__NAME__, dtype=str,
           desc='the flux extension name (required for some modes)')

# Define which iteration we are running (for multiprocessing)
#    -1 means no multiprocessing
params.set(key='ITERATION', value=-1, source=__NAME__, dtype=int,
           desc='which iteration we are running (for multiprocessing) '
                '-1 means no multiprocessing',
           arg='--iteration')

# Define the total number of iterations (for multiprocessing)
#     -1 means no multiprocessing
params.set(key='TOTAL', value=-1, source=__NAME__, dtype=int,
           desc='the total number of iterations (for multiprocessing) '
                '-1 means no multiprocessing',
           arg='--total')

# Define the number of processes lbl_compute uses (1 = sequential). With
#    more than one, the science files are split in contiguous blocks run in
#    parallel, with the same results as a sequential run
params.set(key='COMPUTE_NPROC', value=1, source=__NAME__, dtype=int,
           desc='number of processes used by lbl_compute (1 = sequential, '
                'results are identical)',
           arg='--nproc')


# =============================================================================
# Define generic instrument parameters
# =============================================================================
# add instrument
params.set(key='GENERIC_INSTRUMENT', value=None, source=__NAME__,
           desc='The instrument to use when using Generic Instrument',
           options=base.INSTRUMENTS, dtype=str)

# add instrument
params.set(key='GENERIC_DATA_SOURCE', value=None, source=__NAME__,
           desc='The data source to use when using Generic Instrument',
           dtype=str)

# add wave min
params.set(key='GENERIC_WAVEMIN', value=None, source=__NAME__,
           desc='Wave minimum for Generic Instrument [nm]', dtype=float)

# add wave max
params.set(key='GENERIC_WAVEMAX', value=None, source=__NAME__,
           desc='Wave maximum for Generic Instrument [nm]', dtype=float)

# =============================================================================
# Define common parameters (between compute / compil)
# =============================================================================
# The object name for the compute function
params.set(key='OBJECT_SCIENCE', value=None, source=__NAME__,
           desc='The object name for the compute function',
           arg='--obj_sci', dtype=str, not_none=True)

# The object name to use for the comparison template
params.set(key='OBJECT_COMPARISON', value=None, source=__NAME__,
           desc='The object name to use for the comparison template '
                '(If None set to OBJECT_SCIENCE). '
                ' Note the COMPARISON object can be '
                'science target - but this is not always the best choice '
                '- but for a first pass should be at least attempted with '
                'object name science=comparison',
           arg='--obj_comp', dtype=str)

# Set the data type (science, FP or LFC)
params.set(key='DATA_TYPE', value=None, source=__NAME__,
           desc='Set the data type (science, FP or LFC)', dtype=str,
           arg='--data_type', not_none=True)

# define the mask type (pos, neg, full)
params.set(key='SCIENCE_MASK_TYPE', value='full', source=__NAME__,
           desc='the mask type (pos, neg, full)', dtype=str)

# define the mask type (pos, neg, full)
params.set(key='FP_MASK_TYPE', value='neg', source=__NAME__,
           desc='the mask type (pos, neg, full)', dtype=str)

# define the mask type (pos, neg, full)
params.set(key='LFC_MASK_TYPE', value='neg', source=__NAME__,
           desc='the mask type (pos, neg, full)', dtype=str)

# define the BERV of the object in m/s
params.set(key='BERV', value=None, source=__NAME__, dtype=float,
           desc='the BERV of the object in m/s')

# =============================================================================
# Define compute parameters
# =============================================================================
# Define blaze file - can be None
params.set(key='BLAZE_FILE', value=None, source=__NAME__,
           desc='Blaze file to use (must be present in the CALIB directory)',
           arg='--blaze', dtype=str)

# Science template file to use (if not defined a template names is guessed).
# If given must be present in the TEMPLATES directory
params.set(key='SCIENCE_TEMPLATE_FILE', value=None, source=__NAME__,
           desc='Science template file to use (if not defined a template '
                'names is guessed). If given must be present in the '
                'TEMPLATES directory',
           arg='--sci_template', dtype=str)

# Comparison template file to use (if not defined a template names is guessed).
# If given must be present in the TEMPLATES directory
params.set(key='COMPARISON_TEMPLATE_FILE', value=None, source=__NAME__,
           desc='Comparison template file to use (if not defined a comparison '
                'names is guessed). If given must be present in the '
                'TEMPLATES directory. Note the COMPARISON object can be '
                'science target - but this is not always the best choice '
                '- but for a first pass should be at least attempted with '
                'object name science=comparison',
           arg='--comp_template', dtype=str)

# define the input files
params.set(key='INPUT_FILE', value='*', source=__NAME__,
           desc='The input file expression to use (i.e. *e2dsff*AB.fits)',
           arg='--input_file', dtype=str,
           not_none=True)

# override the mask to be used
params.set(key='MASK_FILE', value='None', source=__NAME__,
           desc='Override the mask to be used (within mask dir or full path)',
           arg='--mask_file', dtype=str)

# Define ref table format
params.set(key='REF_TABLE_FMT', value='csv', source=__NAME__,
           desc='Ref table format (i.e. csv)')

# define the High pass width [km/s]
params.set(key='HP_WIDTH', value=None, source=__NAME__,
           desc='The High pass width [km/s]', not_none=True)

# approximate mean resolution in lambda/dlambda
params.set(key='APPROX_RESOLUTION', value=None, source=__NAME__,
              desc='The approximate mean resolution in lambda/dlambda',
              not_none=True)

# build the mask lines at the significant extrema of the template instead of
#   at every sign change of its derivative
params.set(key='MASK_SIGNIFICANT_EDGES', value=True, source=__NAME__,
           desc='Put the mask lines at the significant extrema of the '
                'template (instead of every sign change of its derivative)',
           arg='--significant_edges', dtype=bool)

# how significant the derivative of the template must be on both sides of an
#   extremum for it to be a mask line, in units of its propagated uncertainty
params.set(key='MASK_EDGE_NSIG', value=3.0, source=__NAME__,
           desc='Significance required on the derivative of the template on '
                'both sides of a mask line [sigma]', dtype=float)

# multiplies the propagated uncertainty of the derivative of the template:
#   the points of a template are correlated (its grid oversamples the pixels
#   of the spectrograph) so the propagation underestimates the noise (a
#   BSD template gives the uncertainty of its derivative itself, from the
#   fit of the pixels)
params.set(key='MASK_EDGE_NOISE_FACTOR', value=1.0, source=__NAME__,
           desc='Multiplies the propagated uncertainty of the derivative of '
                'the template (correlated noise)', dtype=float)

# whether to generate and use savgol template
params.set(key='USE_SAVGOL_TEMPLATE', value=True, source=__NAME__,
           desc='Whether to generate and use savgol template')

# define the SNR cut off threshold
params.set(key='SNR_THRESHOLD', value=None, source=__NAME__,
           desc='The SNR cut off threshold', not_none=True)

# define switch whether to use noise model for RMS calculation
params.set(key='USE_NOISE_MODEL', value=False, source=__NAME__,
           desc='Switch whether to use noise model or not for the RMS '
                'calculation', options=[True, False])

# define the running size (in m/s) for the RMS calculation, default = 200km/s
# hould be big enough to be representative of the noise but
# small enough to be representative of variations through
# the domain. For typical pRV instruments, can be kept as a gobal value,
# no need to change it. If we ever go with a much coarser sampling, this
# value will need to be adjusted.
params.set(key='NOISE_SAMPLING_WIDTH', value=2e5, source=__NAME__,
           desc='Size of the running window (in m/s) for the RMS calculation.')

# Define the number of noise sampling windows per window width: the robust
#    rms is measured in windows of NOISE_SAMPLING_WIDTH, every
#    NOISE_SAMPLING_WIDTH / NOISE_SAMPLING_NSTEP (4: the original sampling;
#    smaller values are faster and approximate)
params.set(key='NOISE_SAMPLING_NSTEP', value=4, source=__NAME__, dtype=int,
           desc='number of noise sampling windows per window width '
                '(4 = original; fewer is faster, approximate)')

# define the rough CCF rv minimum limit in m/s
params.set(key='ROUGH_CCF_MIN_RV', value=-3e5, source=__NAME__,
           desc='The rough CCF rv minimum limit in m/s')

# define the rough CCF rv maximum limit in m/s
params.set(key='ROUGH_CCF_MAX_RV', value=3e5, source=__NAME__,
           desc='The rough CCF rv maximum limit in m/s')

# define the rough CCF step size in m/s
params.set(key='ROUGH_CCF_STEP_RV', value=500, source=__NAME__,
           desc='The rough CCF step size in m/s')

# define the rough CCF filter size in m/s
params.set(key='ROUGH_CCF_FILTER_SIZE', value=100000, source=__NAME__,
           desc='The rough CCF filter size in m/s')

# The sigma to flag completely spurious data in the template
params.set(key='COMPUTE_FLAG_SPURIOUS_SIG', value=10, source=__NAME__,
           desc='The sigma to flag completely spurious data in the template')

# define which bands to use for the clean CCF (see astro.ccf_regions)
params.set(key='CCF_CLEAN_BANDS', value=None, source=__NAME__,
           desc='which bands to use for the clean CCF (see '
                'astro.ccf_regions) ',
           not_none=True)

# define the minimum SNR for the rough CCF. Below that, the CCF is not
# considered to be reliable
params.set(key='CCF_SNR_MIN', value=7, source=__NAME__,
           desc='Minimum SNR of CCF for starting point '
                'velocity to be considered valid')

# define the rough CCF ewidth guess for fit in m/s
params.set(key='ROUGH_CCF_EWIDTH_GUESS', value=2000, source=__NAME__,
           desc='The rough CCF ewidth guess for fit in m/s')

# define the number of iterations to do to converge during compute rv
params.set(key='COMPUTE_RV_N_ITERATIONS', value=20, source=__NAME__,
           desc='The number of iterations to do to converge during compute RV')

# define the plot order for compute rv model plot
params.set(key='COMPUTE_MODEL_PLOT_ORDERS', value=None, source=__NAME__,
           desc='The plot order for the compute rv model plot: an integer '
                'or a list of integers', not_none=True)

# define the minimum line width (in pixels) to consider line valid
params.set(key='COMPUTE_LINE_MIN_PIX_WIDTH', value=5, source=__NAME__,
           desc='The minimum line width (in pixels) to consider line valid')

# define the threshold in sigma on nsig (dv / dvrms) to keep valid
params.set(key='COMPUTE_LINE_NSIG_THRES', value=8, source=__NAME__,
           desc='The threshold in sigma on nsig (dv / dvrms) to keep valid')

# define the fraction of the bulk error the rv mean must be above for compute
#   rv to have converged
params.set(key='COMPUTE_RV_BULK_ERROR_CONVERGENCE', value=1.0, source=__NAME__,
           desc='fraction of the bulk error the rv mean must be above for '
                'compute rv to perform one more iteration')

# define the maximum number of iterations deemed to lead to a good RV
params.set(key='COMPUTE_RV_MAX_N_GOOD_ITERS', value=15, source=__NAME__,
           desc='The maximum number of iterations deemed to lead to a good RV')

# define the number of sigma to clip based on the rms away from the model
#   (sigma clips science data)
params.set(key='COMPUTE_RMS_SIGCLIP_THRES', value=5, source=__NAME__,
           desc='define the number of sigma to clip based on the rms away '
                'from the model (sigma clips science data)')

# scale of the high-passing of the CCF in rough-ccf
# should be a few stellar FWHM. Expressed in km/s
params.set(key='COMPUTE_CCF_HP_SCALE', value=30, source=__NAME__,
           desc='scale of the high-passing of the CCF in rough-ccf '
                'should be a few stellar FWHM. Expressed in km/s')

# define the name of the sample wave grid file (saved to the calib dir)
params.set(key='SAMPLE_WAVE_GRID_FILE', value=None, not_none=True,
           source=__NAME__,
           desc=('define the name of the sample wave grid file '
                 '(saved to the calib dir)'))

# Dictionary of table name for the file used in the projection against the
#     derivative. Key is to output column name that will propagate into the
#     final RDB table and the value is the filename of the table. The table
#     must follow a number of characteristics explained on the LBL website.
params.set(key='RESPROJ_TABLES', value=None, source=__NAME__,
           desc=('Dictionary of table name for the file used in the '
                 'projection against the derivative. Key is to output '
                 'column name that will propagate into the finale RDB '
                 'table and the value is the filename of the table. The '
                 'table must follow a number of characteristics explained '
                 'on the LBL  website. Files should be in the lbl/models '
                 'directory (custom ones can be used). e.g.: '
                 '\nDTEMP3000 = temperature_gradient_3000.fits'
                 '\nDTEMP3500 = temperature_gradient_3500.fits'
                 '\nDTEMP4000 = temperature_gradient_4000.fits'
                 '\nDTEMP4500 = temperature_gradient_4500.fits'
                 '\nDTEMP5000 = temperature_gradient_5000.fits'
                 '\nDTEMP5500 = temperature_gradient_5500.fits'
                 '\nDTEMP6000 = temperature_gradient_6000.fits'),
           not_none=True)

# Rotational velocity parameters, should be a list of two values, one being
#     the epsilon and the other one being the vsini in km/s as defined in the
#     PyAstronomy.pyasl.rotBroad function
params.set(key='ROTBROAD', value=None, source=__NAME__,
           desc=('Rotational velocity parameters, should be a list of two '
                 'values, one being the epsilon and the other one being the '
                 'vsini in km/s as defined in the PyAstronomy.pyasl.rotBroad'
                 'function.'), not_none=True)

# =============================================================================
# Define compil parameters
# =============================================================================
# define the suffix to give the rdb files
params.set(key='RDB_SUFFIX', value='', source=__NAME__,
           desc='The suffix to give the rdb files',
           arg='--suffix_rdb', dtype=str)

# define the compil minimum wavelength allowed for lines [nm]
params.set('COMPIL_WAVE_MIN', None, source=__NAME__,
           desc='The compil minimum wavelength allowed for lines [nm]',
           not_none=True)

# define the compil maximum wavelength allowed for lines [nm]
params.set('COMPIL_WAVE_MAX', None, source=__NAME__,
           desc='The compil maximum wavelength allowed for lines [nm]',
           not_none=True)

# define the maximum pixel width allowed for lines [pixels]
params.set('COMPIL_MAX_PIXEL_WIDTH', None, source=__NAME__,
           desc='The maximum pixel width allowed for lines [pixels]',
           not_none=True)

# Max likelihood of correlation with BERV to use line
params.set('COMPIL_CUT_PEARSONR', -1, source=__NAME__,
           desc='Max likelihood of correlation with BERV to use line')

# define the CCF e-width to use for FP files [km/s]
params.set('COMPIL_FP_EWID', None, source=__NAME__,
           desc='define the CCF e-width to use for FP files [km/s]',
           not_none=True)

# define whether to add the magic "binned wavelength" bands rv
params.set('COMPIL_ADD_UNIFORM_WAVEBIN', False, source=__NAME__,
           desc='define whether to add the magic "binned wavelength" bands rv')

# define the number of bins used in the magic "binned wavelength" bands
params.set('COMPIL_NUM_UNIFORM_WAVEBIN', 15, source=__NAME__,
           desc='define the number of bins used in the magic "binned '
                'wavelength" bands')

# define the first band (from get_binned_parameters) to plot (band1)
params.set('COMPILE_BINNED_BAND1', None, source=__NAME__,
           desc='The first band (from get_binned_parameters) to plot (band1)',
           not_none=True)

# define the second band (from get_binned_parameters) to plot (band2)
#    this is used for colour   band2 - band3
params.set('COMPILE_BINNED_BAND2', None, source=__NAME__,
           desc='The second band (from get_binned_parameters) to plot (band2) '
                'this is used for colour (band2 - band3)',
           not_none=True)

# define the third band (from get_binned_parameters) to plot (band3)
#    this is used for colour   band2 - band3
params.set('COMPILE_BINNED_BAND3', None, source=__NAME__,
           desc='The third band (from get_binned_parameters) to plot (band3) '
                'this is used for colour (band2 - band3)',
           not_none=True)

# define the reference wavelength used in the slope fitting  in nm
params.set('COMPIL_SLOPE_REF_WAVE', None, source=__NAME__,
           desc='define the reference wavelength used in the slope '
                'fitting in nm',
           not_none=True)

# define a threshold based on the fraction on time a line as been measured
params.set('COMPIL_FRAC_TIME_MEAS', 0.1, source=__NAME__,
           desc='a threshold based on the fraction on time a line as '
                'been measured')

# define a threshold based on the fraction on time a line as been measured
params.set('COMPIL_FORCE_SIGMA_PER_LINE', False, source=__NAME__,
           desc='Force the per-line dispersion to match uncertainties. In '
                'other words, the per-line (vrad-median(vrad))/svrad will '
                'be forced '
                'to a median value of 1 if True. This causes a degradation of '
                'performances by 5-10% for SPIRou but makes the svrad more '
                'representative of the expected dispersion in the timeseries.')

# define the FP reference string that defines that an FP observation was
#    a reference (calibration) file - should be a list of strings
params.set('FP_REF_LIST', None, source=__NAME__,
           desc='define the FP reference string that defines that an FP '
                'observation was a reference (calibration) file - should be a '
                'list of strings',
           not_none=True)

# define the FP standard string that defines that an FP observation was NOT
#    a reference file - should be a list of strings
params.set('FP_STD_LIST', None, source=__NAME__,
           desc='# define the FP standard string that defines that an FP '
                'observation was NOT a reference file - should be a list of '
                'strings',
           not_none=True)

# define readout noise per instrument (assumes ~5e- and 10 pixels)
params.set('READ_OUT_NOISE', None, source=__NAME__,
           desc='define readout noise per instrument (assumes ~5e- and '
                '10 pixels)',
           not_none=True)

# =============================================================================
# Define plot parameters
# =============================================================================
# Define whether to do any plots
params.set(key='PLOT', value=False, source=__NAME__,
           desc='Whether to do plots for the compute function',
           arg='--plot', dtype=bool)

# Define whether to do the compute ccf plot
params.set(key='PLOT_COMPUTE_CCF', value=True, source=__NAME__,
           desc='Whether to do the compute ccf plot',
           arg='--plotccf', dtype=bool)

# Define whether to do the compute sysvel plot
params.set(key='PLOT_COMPUTE_SYSVEL', value=True, source=__NAME__,
           desc='Whether to do the compute sysvel plot',
           arg='--plotsysvel', dtype=bool)

# Define whether to do the compute line plot
params.set(key='PLOT_COMPUTE_LINES', value=True, source=__NAME__,
           desc='Whether to do the compute line plot',
           arg='--plotline', dtype=bool)

# Define whether to do the compil plot of the lines (the name is the one
#   of the cumulative plot it replaced)
params.set(key='PLOT_COMPIL_CUMUL', value=True, source=__NAME__,
           desc='Whether to do the compil plot of the lines (each line\'s '
                'velocity and error bar against wavelength)',
           arg='--plotcumul', dtype=bool)

# Define whether to do the compil binned plot
params.set(key='PLOT_COMPIL_BINNED', value=True, source=__NAME__,
           desc='Whether to do the compil binned plot',
           arg='--plotbinned', dtype=bool)

# Define whether to do the mask ccf plot
params.set(key='PLOT_MASK_CCF', value=True, source=__NAME__,
           desc='whether to do the mask ccf plot',
           arg='--plotmaskccf', dtype=bool)

# Define whether to do the ccf vector plot
params.set(key='PLOT_CCF_VECTOR_PLOT', value=True, source=__NAME__,
           desc='whether to do the ccf vector plot',
           arg='--plotccfvec', dtype=bool)

# Define whether to do the tellu correction plot
params.set(key='PLOT_TELLU_CORR_PLOT', value=True, source=__NAME__,
           desc='whether to do the tellu correction plot',
           arg='--plottcorr', dtype=bool)

# =============================================================================
# Define template and mask parameters
# =============================================================================
# Define the wave url for the stellar models
params.set(key='STELLAR_WAVE_URL', value=None, source=__NAME__,
           desc='the wave url for the stellar models',
           dtype=str, not_none=True)

# Define the wave file for the stellar models (using wget)
params.set(key='STELLAR_WAVE_FILE', value=None, source=__NAME__,
           desc='the wave file for the stellar models (using wget)',
           dtype=str, not_none=True)

# Define the stellar model url
params.set(key='STELLAR_MODEL_URL', value=None, source=__NAME__,
           desc='the stellar model url',
           dtype=str, not_none=True)

# Define the minimum allowed SNR in a pixel to add it to the mask
params.set(key='MASK_SNR_MIN', value=None, source=__NAME__,
           desc='the minimum allowed SNR in a pixel to add it to the mask',
           dtype=float, not_none=True)

# Define the stellar model file name (using wget, with appriopriate format
#     cards)
params.set(key='STELLAR_MODEL_FILE', value=None, source=__NAME__,
           desc='Define the stellar model file name (using wget, with '
                'appriopriate format cards)',
           dtype=str, not_none=True)

# Define the mirror of the PHOENIX models, asked before STELLAR_WAVE_URL and
#    STELLAR_MODEL_URL: the files of LBL's default grid (log g 4.5, Z 0,
#    alpha 0, Teff 3000 to 6000 K), trimmed to 350-2550 nm and gzipped, under
#    the same HiResFITS/ paths as on the original site. A file the mirror
#    does not have is taken from the original site. None: no mirror
params.set(key='STELLAR_MIRROR_URL',
           value='https://raw.githubusercontent.com/eartigau/'
                 'lbl-phoenix-mirror/main/',
           source=__NAME__,
           desc='the mirror of the PHOENIX models (trimmed, gzipped), asked '
                'before the original site; None for no mirror',
           dtype=str)

# Define what the mirror's names have in place of '.fits': the trimmed
#    files have their own names, so that a trimmed model is never read
#    against an untrimmed wave file, or the other way around
params.set(key='STELLAR_MIRROR_SUFFIX', value='_350-2550nm.fits.gz',
           source=__NAME__,
           desc="what the mirror's file names have in place of '.fits'",
           dtype=str)

# Define the object temperature (stellar model)
params.set(key='OBJECT_TEFF', value=None, source=__NAME__,
           desc='the object temperature (stellar model)', arg='--obj_temp',
           dtype=float)

# Define the object surface gravity (log g) (stellar model)
params.set(key='OBJECT_LOGG', value=None, source=__NAME__,
           desc='the object surface gravity (log g) (stellar model)',
           arg='--obj_logg', dtype=float, not_none=True)

# Define the object Z (stellar model)
params.set(key='OBJECT_Z', value=None, source=__NAME__,
           desc='the object Z (stellar model)',
           arg='--obj_z', dtype=float, not_none=True)

# Define the object alpha (stellar model)
params.set(key='OBJECT_ALPHA', value=None, source=__NAME__,
           desc='the object alpha (stellar model)',
           arg='--obj_alpha', dtype=float, not_none=True)

# blaze smoothing size (s1d template)
params.set(key='BLAZE_SMOOTH_SIZE', value=None, source=__NAME__,
           desc='blaze smoothing size (s1d template)', dtype=float,
           not_none=True)

# blaze threshold (s1d template)
params.set(key='BLAZE_THRESHOLD', value=None, source=__NAME__,
           desc='blaze threshold (s1d template)', dtype=float, not_none=True)

# define the minimum number of observations required for a template berv bin
params.set('BERVBIN_MIN_ENTRIES', value=3, source=__NAME__,
           desc='the minimum number of observations required for a '
                'template berv bin', dtype=int)

# define the berv bin size in m/s
params.set('BERVBIN_SIZE', value=3000, source=__NAME__,
           desc='define the berv bin size in m/s')

# define the wave solution polynomial type (Chebyshev or numpy)
params.set('WAVE_POLY_TYPE', value='numpy', source=__NAME__,
           desc='define the wave solution polynomial type '
                '(Chebyshev or numpy)')

# =============================================================================
# Define telluric tellu-cleaning parameters
# =============================================================================
# define whether to do the tellu-clean
params.set(key='DO_TELLUCLEAN', value=None, source=__NAME__,
           desc='whether to do the tellu-clean', not_none=True)

# define whether to use template in tellu-cleaning
params.set(key='TELLUCLEAN_USE_TEMPLATE', value=True, source=__NAME__,
           desc='whether to use template in tellu-cleaning')

# define the default model repo urls in priority order
params.set(key='MODEL_REPO_URL',
           value=['http://206.12.93.77/ari/data/data/lbl/models',
                  'https://nas9999.ddns.net/share/ari/data/lbl/models'],
           source=__NAME__,
           desc='define the ordered default model repo urls', not_none=True)

# define the model files
MODEL_FILES = dict()
MODEL_FILES['Tapas file'] = 'tapas_lbl.fits'
MODEL_FILES['DTemp 3000 gradient file'] = 'temperature_gradient_3000.fits'
MODEL_FILES['DTemp 3500 gradient file'] = 'temperature_gradient_3500.fits'
MODEL_FILES['DTemp 4000 gradient file'] = 'temperature_gradient_4000.fits'
MODEL_FILES['DTemp 4500 gradient file'] = 'temperature_gradient_4500.fits'
MODEL_FILES['DTemp 5000 gradient file'] = 'temperature_gradient_5000.fits'
MODEL_FILES['DTemp 5500 gradient file'] = 'temperature_gradient_5500.fits'
MODEL_FILES['DTemp 6000 gradient file'] = 'temperature_gradient_6000.fits'

# define a dictionary of model files to be downloaded from the MODEL_REPO_URL
params.set(key='MODEL_FILES', value=MODEL_FILES, source=__NAME__,
           desc='define a dictionary of model files to be downloaded from '
                'the MODEL_REPO_URL', not_none=True)

# define the default mask filename
params.set(key='DEFAULT_MASK_FILE', value=None, source=__NAME__,
           desc='define the default mask filename', not_none=True)

# define the tapas file
params.set(key='TELLUCLEAN_TAPAS_FILE', value='tapas_lbl.fits',
           source=__NAME__, desc='define the tapas file')

# define the dv offset for tellu-cleaning in km/s
params.set(key='TELLUCLEAN_DV0', value=None, source=__NAME__, not_none=True,
           desc='the dv offset for tellu-cleaning in km/s')

# Define the lower wave limit for the absorber spectrum masks in nm
params.set(key='TELLUCLEAN_MASK_DOMAIN_LOWER', value=None, source=__NAME__,
           desc='the lower wave limit for the absorber spectrum masks in nm',
           not_none=True)

# Define the upper wave limit for the absorber spectrum masks in nm
params.set(key='TELLUCLEAN_MASK_DOMAIN_UPPER', value=None, source=__NAME__,
           desc='the upper wave limit for the absorber spectrum masks in nm',
           not_none=True)

# Define whether to force using airmass from header
params.set(key='TELLUCLEAN_FORCE_AIRMASS', value=None, source=__NAME__,
           desc='whether to force using airmass from header', not_none=True)

# Define the kernel width in pixels
params.set(key='TELLUCLEAN_KERNEL_WID', value=None, source=__NAME__,
           desc='the kernel width in pixels', not_none=True)

# Define the gaussian shape (2=pure gaussian, >2=boxy)
params.set(key='TELLUCLEAN_GAUSSIAN_SHAPE', value=None, source=__NAME__,
           desc='the gaussian shape (2=pure gaussian, >2=boxy', not_none=True)

# Define the wave grid lower wavelength limit in nm
params.set(key='TELLUCLEAN_WAVE_LOWER', value=None, source=__NAME__,
           desc='the wave grid lower wavelength limit in nm', not_none=True)

# Define the wave griv upper wavelength limit
params.set(key='TELLUCLEAN_WAVE_UPPER', value=None, source=__NAME__,
           desc='the wave grid upper wavelength limit in nm', not_none=True)

# Define the transmission threshold exp(-1) at which tellurics are
# uncorrectable
params.set(key='TELLUCLEAN_TRANSMISSION_THRESHOLD', value=-1, source=__NAME__,
           desc='the transmission threshold exp(-1) at which tellurics '
                'are uncorrectable', not_none=True)

# ---------------------------------------------------------------------
# Parameters for the template construction
# ---------------------------------------------------------------------
# define the earliest allowed file used for template construction
params.set(key='TEMPLATE_MJDSTART', value=None, source=__NAME__,
           desc='the earliest allowed FP calibration used for template '
                'construction (None for unset)', dtype=float)

# define the latest allowed file used for template construction
params.set(key='TEMPLATE_MJDEND', value=None, source=__NAME__,
           desc='the latest allowed FP calibration used for template '
                'construction (None for unset)', dtype=float)

# max number of bins for the median of the template. Avoids handling
# too many spectra at once.
params.set('TEMPLATE_MEDBINMAX', 19, source=__NAME__)
# maximum RMS between the template and the median of the template
# to accept the median of the template as a good template. If above
# we iterate once more. Expressed in m/s
params.set('MAX_CONVERGENCE_TEMPLATE_RV', 100, source=__NAME__)
# the passes of the BSD template on the velocities (SMALL_RV_SHIFT False):
#   they stop when TEMPLATE_RV_CONV_FRAC of the spectra changed by less than
#   TEMPLATE_RV_CONV_NSIG times their uncertainty in the last pass (95 % within
#   2 sigma), TEMPLATE_RV_MAX_PASSES at most. They start from the spectra's
#   velocities in DATA_DIR/velocities/<object>.json (lbl.science.velocity_box),
#   a CCF against the PHOENIX model the first time
params.set(key='TEMPLATE_RV_CONV_NSIG', value=2.0, source=__NAME__,
           desc='the template\'s passes on the velocities stop when the '
                'spectra changed by less than this many sigma',
           dtype=float)
params.set(key='TEMPLATE_RV_CONV_FRAC', value=0.95, source=__NAME__,
           desc='the fraction of the spectra that must have changed by less '
                'than TEMPLATE_RV_CONV_NSIG sigma for the passes to stop',
           dtype=float)
params.set(key='TEMPLATE_RV_ORDERS', value='ref', source=__NAME__,
           desc='what the template measures the velocities of its spectra '
                'on: ref (the default), the whole orders whose median '
                'wavelength is within 5 % of COMPIL_SLOPE_REF_WAVE (NIRPS: '
                'orders 54 to 62, 1515 to 1677 nm, the middle of H); bands, '
                'the pixels within the nominal photometric bands '
                '(lbl.core.astro.bands, between the deep telluric bands), of '
                'the orders with a quarter of their pixels there; all, every '
                'order (evenly spread, as many as fit in '
                'TEMPLATE_BSD_MEMORY)',
           dtype=str)
params.set(key='TEMPLATE_RV_MAX_PASSES', value=10, source=__NAME__,
           desc='the most passes of the template on the velocities',
           dtype=int)
# ignore weights below this value for the template construction
params.set('TEMPLATE_WEIGHT_MIN', 0.1, source=__NAME__)
# the known companions of the star: if True the template looks the object up
#   in the planet catalogs (lbl/resources/planets, and
#   DATA_DIR/personal_planet_catalog.yaml) and, if it finds Keplerian orbits,
#   registers each spectrum with BERV + their velocity, in one pass, instead
#   of iterating on the velocities. Reported velocities stay BERV-corrected
#   only (lbl/science/planets.py)
params.set(key='PLANETS', value=False, source=__NAME__,
           desc='template on BERV + the Keplerian velocity of the known '
                'companions of the star, if the planet catalogs have them',
           dtype=bool)
# an injection test (lbl.science.injection): Keplerian signals added to the
#   BERV, a dict with one list per key and one entry per signal: k [m/s],
#   period [d], phase (at BJD 2460000.0 from the inferior conjunction),
#   e, omega [deg] and optionally known (True puts the signal among the
#   star's known planets, which the template follows with PLANETS). Each
#   target is then measured as <target>_inj. None for no injection. Set in
#   the wrap (lbl_wrap), which uses it and does not pass it to the recipes
params.set(key='FAKE_KEPLERIAN', value=None, source=__NAME__,
           desc='an injection test: Keplerian signals added to the BERV, a '
                'dict of lists (k, period, phase, e, omega, known), one '
                'entry per signal (None for no injection)',
           dtype=dict)
# the star's velocity changes little over its spectra: True takes it as
#   constant, and the template is made in one pass on BERV alone. Right for
#   a star whose velocity varies by less than MAX_CONVERGENCE_TEMPLATE_RV
#   (100 m/s): planets of a few to a few tens of m/s, activity. False
#   measures each spectrum's velocity against the template of the pass
#   before and makes the template again (BSD: up to TEMPLATE_RV_MAX_PASSES,
#   until 95 % of the spectra change by less than 2 sigma; BERVBIN: up to 5,
#   until the shifts agree to MAX_CONVERGENCE_TEMPLATE_RV), starting from
#   the velocities of DATA_DIR/velocities: for a binary, a brown dwarf, a hot
#   Jupiter (HD 189733's K is 205 m/s), whose lines would otherwise be
#   smeared in the template by the star's motion. With PLANETS and the
#   star's orbits in the catalogs, the template follows the orbits instead,
#   whatever this says. Science data only. With PCA2D, the delivered spectra
#   are always measured as with True (their velocities carry the tellurics'
#   imprint, which a star frame built on them would copy into the
#   correction), and PCA2D corrects in passes whose star frame follows LBL's
#   velocities whatever this says (lbl.pca2d.passes.run): it decides
#   whether the corrected spectra's own template iterates
params.set(key='SMALL_RV_SHIFT', value=True, source=__NAME__,
           desc='the star\'s velocity is taken as constant: the template '
                'is made in one pass on BERV alone, without iterating on '
                'the velocities (False: iterate, for a star whose velocity '
                'varies by more than MAX_CONVERGENCE_TEMPLATE_RV)',
           dtype=bool)

# define the mnimal SNR required for a pixel to be considered valid in
# the template
params.set('TEMPLATE_SNR_THRES', 10, source=__NAME__)

# how the template is made from the spectra. BSD, BERV Spectral Drizzle
#   (called SCATTER until 2026-11-10, a name still accepted): every pixel of
#   every spectrum keeps its own wavelength in the star's frame, and the
#   template and its derivatives are a local polynomial through the cloud of
#   all the pixels of each order (lbl/science/template_scatter.py, after
#   github.com/eartigau/templatepy): no spectrum is resampled. BERVBIN: the
#   spectra resampled to s1d and the median of TEMPLATE_MEDBINMAX bins of
#   BERV (the method before 2026-11). The FP and other calibrations are
#   always made with BERVBIN
params.set(key='TEMPLATE_METHOD', value='BSD', source=__NAME__,
           desc='how the template is made: BSD, BERV Spectral Drizzle (local '
                'polynomials through the pixels of all the spectra; SCATTER '
                'is its old name) or BERVBIN (median of the s1d spectra in '
                'bins of BERV)', dtype=str,
           options=['BSD', 'SCATTER', 'BERVBIN'])
# BSD: the FWHM of the Gaussian weight of the local polynomial, in
#   resolution elements (c / APPROX_RESOLUTION), as the savgol window of the
#   BERVBIN template. Not much narrower: a narrow window puts a sharp copy of
#   each spectrum's own noise in the template, at that spectrum's pixels, and
#   the velocity of the spectrum is then pulled towards the template's. On 40
#   NIRPS spectra of GJ 1028, a velocity added to the spectra came out 0.84
#   times as large with 0.4 resolution element (the 3 steps of the grid of
#   templatepy), 0.98 with 0.93 (and 0.98 with BERVBIN); the pull grows as the
#   SNR of the spectra falls
params.set(key='TEMPLATE_BSD_FWHM', value=1.0, source=__NAME__,
           desc='BSD template: FWHM of the window of the local '
                'polynomial, in resolution elements', dtype=float)
# BSD: the passes of fit, clip and low pass of each order
params.set(key='TEMPLATE_BSD_NITER', value=4, source=__NAME__,
           desc='BSD template: passes per order (fit, clip of the '
                'pixels that are off in most spectra, low pass)', dtype=int)
# BSD: points further from the local polynomial than this many times the
#   RMS of the residuals (in units of their noise) of its window are left
#   out of it
params.set(key='TEMPLATE_BSD_CLIP', value=5.0, source=__NAME__,
           desc='BSD template: clip of the local outliers, in units of '
                'the robust scale of the residuals', dtype=float)
# BSD: a pixel of the detector whose residual, in units of its noise, has a
#   median over the spectra beyond this is left out of all spectra (what
#   stays on the detector while the star moves)
params.set(key='TEMPLATE_BSD_OBS_CLIP', value=2.0, source=__NAME__,
           desc='BSD template: clip of the detector pixels whose median '
                'residual over the spectra exceeds this many sigma',
           dtype=float)
# BSD: no template value where the nearest pixel on either side is further
#   than this many window FWHM: in a hole of the pixels (a stretch every
#   spectrum blanked, as PCA2D's corrected spectra do where the fit gave no
#   weight), the local cubic would otherwise be drawn between the few pixels
#   beyond the hole, and swing far from the spectrum at its edges. Half a
#   FWHM is about two pixels at NIRPS's and SPIRou's sampling; a lone bad
#   pixel does not make a hole
params.set(key='TEMPLATE_BSD_MAX_GAP', value=0.5, source=__NAME__,
           desc='BSD template: NaN where the nearest pixel on either side '
                'is further than this many window FWHM (0: no limit)',
           dtype=float)
# BSD: no template value where less than this share of the window's weight
#   (the Gaussian times the pixels' weights) is on one side of the point: at
#   the edge of a hole the polynomial would be extrapolated from the other
#   side. On TOI-756's 167 NIRPS spectra corrected by PCA2D, 0.1 took the
#   99th percentile of the template's rms / flux (1180-1230 nm) from 0.029
#   to 0.021, for 0.6% of the samples
params.set(key='TEMPLATE_BSD_MIN_BALANCE', value=0.1, source=__NAME__,
           desc='BSD template: NaN where less than this share of the '
                "window's weight is on one side of the point (0: no limit)",
           dtype=float)
# BSD: the memory for the pixels of the orders read at once [GB]; more
#   orders than fit are read in several passes over the files
params.set(key='TEMPLATE_BSD_MEMORY', value=2.0, source=__NAME__,
           desc='BSD template: memory for the orders read at once [GB]',
           dtype=float)
# the old names of the TEMPLATE_BSD_* parameters, from when the method was
#   called SCATTER: a wrap that still sets one is obeyed (it wins over the
#   default of the new name)
for _name, _dtype in (('FWHM', float), ('NITER', int), ('CLIP', float),
                      ('OBS_CLIP', float), ('MEMORY', float)):
    params.set(key='TEMPLATE_SCATTER_' + _name, value=None, source=__NAME__,
               desc='old name of TEMPLATE_BSD_' + _name, dtype=_dtype)

# ---------------------------------------------------------------------
# Parameters for the PCA2D precleaning (lbl.pca2d)
# ---------------------------------------------------------------------
# These are the instrument-dependent settings of PCA2D. Everything else
#    PCA2D uses is in lbl/pca2d/nominal.yaml and is the same for every
#    instrument. The wavelength domain is the instrument's own
#    (wavemin / wavemax), its resolving power is APPROX_RESOLUTION, and the
#    photometric bands are those of lbl.core.astro that overlap the domain.

# The PCA2D precleaning of a run: a dict of PCA2D's settings (at least
#    n_star and n_earth, every key in lbl/doc/PCA2D.md), or None (or False)
#    for no precleaning. Set in the wrap (lbl_wrap), which uses it and does
#    not pass it to the recipes
params.set(key='PCA2D', value=None, source=__NAME__,
           desc='the PCA2D precleaning: a dict of its settings (n_star, '
                'n_earth, ... see lbl/doc/PCA2D.md), None for none',
           dtype=dict)
# How PCA2D reads the spectra: 'tfits' for APERO t.fits, which PCA2D reads
#    itself with the extensions of PCA2D_TFITS_EXTENSIONS because they carry
#    the telluric transmission and the sky that this class does not return;
#    's2d' or 'e2ds' (order by order) read through this class. The name also
#    labels the cached cube.
params.set(key='PCA2D_INPUT_FORMAT', value='e2ds', source=__NAME__,
           desc='how PCA2D reads the spectra: tfits (APERO t.fits, read by '
                'PCA2D itself), s2d or e2ds (read through the instrument '
                'class)', dtype=str, options=['tfits', 's2d', 'e2ds', 's1d'])
# The extensions of an APERO t.fits PCA2D reads, as a dictionary with the
#    keys flux, wave, blaze, recon (the telluric transmission) and sky (the
#    sky emission that was subtracted, or None). Only used with
#    PCA2D_INPUT_FORMAT = 'tfits'. A wrong fibre raises no error (it returns
#    another fibre's light), which is why it is set here and never guessed
params.set(key='PCA2D_TFITS_EXTENSIONS', value=None, source=__NAME__,
           desc='the extensions of an APERO t.fits read by PCA2D: dict with '
                'flux, wave, blaze, recon and sky')
# The files of a science folder PCA2D reads (a glob). A wrap's INPUT_FILE,
#    when it is more specific than *.fits, takes precedence
params.set(key='PCA2D_INPUT_PATTERN', value='*.fits', source=__NAME__,
           desc='the files of a science folder PCA2D reads (glob)', dtype=str)
# Whether PCA2D brings the wavelength grid back to the observer's frame
#    before the fit. Only for a pipeline that delivers a barycentric grid
#    (get_berv then returns 0): the two-frame fit separates the star from
#    the atmosphere by the BERV, and with a barycentric grid the two frames
#    are one
params.set(key='PCA2D_TO_OBSERVER', value=False, source=__NAME__,
           desc='bring a barycentric wavelength grid back to the observer '
                'frame before the PCA2D fit', dtype=bool)
# The fraction of exposures that must have weighted a sample for the
#    corrected files to keep it (1.0: all of them). Below 1 when the
#    exposures do not all cover the same interval, as with
#    PCA2D_TO_OBSERVER, where each one is shifted by its own BERV
params.set(key='PCA2D_MASK_SHARE', value=1.0, source=__NAME__,
           desc='fraction of exposures that must have weighted a sample for '
                'PCA2D to keep it in the corrected files', dtype=float)
# The instrument modes PCA2D keeps (the DRS mode in the headers), or None
#    for all. Two modes (another fibre, another resolution) are two
#    instruments for a common basis, with their own velocity zero points.
#    A list of groups of modes (lists): PCA2D keeps the group most of a
#    run's files are in (HARPS: HAM or EGGS)
params.set(key='PCA2D_DRS_MODES', value=None, source=__NAME__,
           desc='the instrument modes PCA2D keeps: a list, or a list of '
                'groups of which the one most files are in (None for all)')
# The number of observer-frame components PCA2D fits and divides out when
#    the wrap's PCA2D dict does not say
params.set(key='PCA2D_N_EARTH', value=7, source=__NAME__,
           desc='the number of observer-frame components of PCA2D',
           dtype=int)
# Whether PCA2D coadds the exposures of a night before the fit: 'auto'
#    (only when the fit would not otherwise fit in memory), True or False
params.set(key='PCA2D_NIGHTLY_STACK', value='auto', source=__NAME__,
           desc='coadd the exposures of a night before the PCA2D fit: auto, '
                'True or False')
# The wavelength windows PCA2D's figures show, as 'centre:width' in nm.
#    They aim at the regions with the deepest tellurics, each placed near
#    the middle of an order's blaze (maintenance/windows/order_windows.py)
params.set(key='PCA2D_WINDOWS', value=[], source=__NAME__,
           desc='the windows of the PCA2D figures, centre:width in nm')

# =============================================================================
# Define other parameters
# =============================================================================
# define some storage of command line arguments used
params.set(key='COMMAND_LINE_ARGS', value=None, source=__NAME__,
           desc='storage of command line arguments used')

# =============================================================================
# Define header keys
# =============================================================================
# Wave coefficients header key
params.set(key='KW_WAVECOEFFS', value=None, source=__NAME__,
           desc='Wave coefficients header key')

# define wave num orders key in header
params.set(key='KW_WAVEORDN', value=None, source=__NAME__,
           desc='wave num orders key in header')

# define wave degree key in header
params.set(key='KW_WAVEDEGN', value=None, source=__NAME__,
           desc='wave degree key in header')

# define the key that gives the mid exposure time in MJD
params.set(key='KW_MID_EXP_TIME', value=None, source=__NAME__,
           desc='mid exposure time in MJD', not_none=True)

# define snr keyword
params.set(key='KW_SNR', value=None, source=__NAME__,
           desc='snr key in header', not_none=True)

# define the BERV keyword
params.set(key='KW_BERV', value=None, source=__NAME__,
           desc='the barycentric correction keyword', not_none=True,
           fp_flag=True)

# The input science data are blaze corrected
params.set(key='BLAZE_CORRECTED', value=None, source=__NAME__,
           desc='The input science data are blaze corrected', not_none=True)

# define the Blaze calibration file
params.set(key='KW_BLAZE_FILE', value=None, source=__NAME__,
           desc='The Blaze calibration file', not_none=True)

# blaze file may be difference we need to define three keys to search
#   for it in the header
# 1. The header key that gives the blaze file name (with wildcards)
params.set('KW_BLAZE_FILE_WILDF', value=None, source=__NAME__,
           desc='The header key that gives the blaze file name '
                '(with wildcards)')

# 2. The header key that tells us key 1 is a blaze file
params.set('KW_BLAZE_FILE_WILDM', value=None, source=__NAME__,
            desc='The header key that tells us key 1 is a blaze file')

# 3. The value of the header key that tells us key 1 is a blaze file
params.set('KW_BLAZE_FILE_WILDV', value=None, source=__NAME__,
            desc='The value of the header key that tells us key 1 is a '
                 'blaze file')

# define the number of iterations
params.set(key='KW_NITERATIONS', value='ITE_RV', source=__NAME__,
           desc='the number of iterations',
           comment='Num iterations to reach sigma accuracy')

# define the number of iterations
params.set(key='KW_RESET_RV', value='RESET_RV', source=__NAME__,
           desc='Num iterations larger than 10',
           comment='Probably bad RV')

# define the systemic velocity in m/s
params.set(key='KW_SYSTEMIC_VELO', value='SYSTVELO', source=__NAME__,
           desc='the systemic velocity in m/s',
           comment='systemic velocity in m/s')

# define the rms to photon noise ratio
params.set(key='KW_RMS_RATIO', value='RMSRATIO', source=__NAME__,
           desc='the rms to photon noise ratio',
           comment='RMS vs photon noise')

# define the e-width of LBL CCF
params.set(key='KW_CCF_EW', value='CCF_EW', source=__NAME__,
           desc='the e-width of LBL CCF',
           comment='e-width of LBL CCF in m/s')

# define the high-pass LBL width [km/s]
params.set(key='KW_HP_WIDTH', value='HP_WIDTH', source=__NAME__,
           desc='the high-pass LBL width [km/s]',
           comment='high-pass LBL width in km/s')

# define the LBL version
params.set(key='KW_VERSION', value='LBL_VERS', source=__NAME__,
           desc='the LBL version',
           comment='LBL code version')

# define the LBL date
params.set(key='KW_VDATE', value='LBLVDATE', source=__NAME__,
           desc='the LBL version',
           comment='LBL version date')

# define the process date
params.set(key='KW_PDATE', value='LBLPDATE', source=__NAME__,
           desc='the LBL processed date',
           comment='LBL processed date')

# define the lbl instrument was used
params.set(key='KW_INSTRUMENT', value='LBLINSTR', source=__NAME__,
           desc='the LBL instrument used',
           comment='LBL instrument used')

# define the lbl instrument mode that was used
params.set(key='KW_INSTMODE', value='LBLIMODE', source=__NAME__,
           desc='the LBL instrument mode used',
           comment='LBL instrument mode used')

# define the lbl mask type key for header (neg, pos, full)
params.set(key='KW_MASK_TYPE', value='LBLMSKTP', source=__NAME__,
           desc='the lbl mask type key for header (neg, pos, full)',
           comment='LBL mask type (neg, pos, full)')

# define the lbl object name key for header
params.set(key='KW_LBL_OBJNAME', value='LBL_OBJS', source=__NAME__,
           desc='the lbl object name key for header',
           comment='LBL object name')

# define the lbl template name key for header
params.set(key='KW_LBL_TMPNAME', value='LBL_OBJC', source=__NAME__,
           desc='the lbl comparison name key for header',
           comment='LBL comparison object name')

# define the start time of the observation key
params.set(key='KW_MJDATE', value=None, source=__NAME__, not_none=False,
           desc='the start time of the observation')

# define the exposure time of the observation
params.set(key='KW_EXPTIME', value=None, source=__NAME__, not_none=False,
           desc='the exposure time of the observation')

# define the airmass of the observation
params.set(key='KW_AIRMASS', value=None, source=__NAME__, not_none=False,
           desc='the airmass of the observation', fp_flag=True)

# The keywords below describe the conditions of an exposure; PCA2D reads them
#    into its metadata (lbl.pca2d). Each is a keyword or a list of keywords
#    tried in order (the first the header has is used), and None for an
#    instrument that does not write it

# define the airmass at the end of the observation (None: KW_AIRMASS alone)
params.set(key='KW_AIRMASS_END', value=None, source=__NAME__,
           not_none=False,
           desc='the airmass at the end of the observation')

# define the seeing during the observation [arcsec]
params.set(key='KW_SEEING', value=None, source=__NAME__, not_none=False,
           desc='the seeing during the observation [arcsec]')

# define the relative humidity during the observation [%]
params.set(key='KW_HUMIDITY', value=None, source=__NAME__, not_none=False,
           desc='the relative humidity during the observation [%]')

# define the elevation of the Sun during the observation [deg]
params.set(key='KW_SUN_ELEVATION', value=None, source=__NAME__,
           not_none=False,
           desc='the elevation of the Sun during the observation [deg]')

# define the instrument mode of the observation (PCA2D_DRS_MODES selects on
#    it)
params.set(key='KW_DRS_MODE', value=None, source=__NAME__, not_none=False,
           desc='the instrument mode of the observation')

# define the largest BERV of the target over the year [km/s]
params.set(key='KW_BERVMAX', value=None, source=__NAME__, not_none=False,
           desc='the largest BERV of the target over the year [km/s]')

# define the human date of the observation
params.set(key='KW_DATE', value=None, source=__NAME__, not_none=False,
           desc='the human date of the observation')

# define the tau_h20 of the observation
params.set(key='KW_TAU_H2O', value=None, source=__NAME__, not_none=False,
           desc='the tau_h20 of the observation', fp_flag=True)

# define the tau_other of the observation
params.set(key='KW_TAU_OTHERS', value=None, source=__NAME__, not_none=False,
           desc='the tau_other of the observation', fp_flag=True)

# define the DPRTYPE of the observation
params.set(key='KW_DPRTYPE', value=None, source=__NAME__, not_none=False,
           desc='the DPRTYPE of the observation')

# define the output type of the file
params.set(key='KW_OUTPUT', value='DRSOUTID', source=__NAME__, not_none=False,
           desc='the output type of the file',
           comment='LBL file output type')

# define the drs object name
params.set(key='KW_DRSOBJN', value=None, source=__NAME__, not_none=False,
           desc='the drs object name')

# define the FIBER of the observation
params.set(key='KW_FIBER', value=None, source=__NAME__, not_none=False,
           desc='define the FIBER of the observation')

# define the observation time (mjd) of the wave solution
params.set(key='KW_WAVETIME', value=None, source=__NAME__, not_none=False,
           desc='the observation time (mjd) of the wave solution')

# define the filename of the wave solution
params.set(key='KW_WAVEFILE', value=None, source=__NAME__, not_none=False,
           desc='the filename of the wave solution')

# define the telluric TELLUCLEAN velocity of water absorbers
params.set(key='KW_TLPDVH2O', value=None, source=__NAME__, not_none=False,
           desc='the telluric TELLUCLEAN velocity of water absorbers',
           fp_flag=True)

# define the telluric TELLUCLEAN velocity of other absorbers
params.set(key='KW_TLPDVOTR', value=None, source=__NAME__, not_none=False,
           desc='the telluric TELLUCLEAN velocity of other absorbers',
           fp_flag=True)

# define the wave solution calibration filename
params.set(key='KW_CDBWAVE', value=None, source=__NAME__, not_none=False,
           desc='the wave solution used')

# define the original object name
params.set(key='KW_OBJNAME', value=None, source=__NAME__, not_none=False,
           desc='the original object name')

# define the rhomb 1 predefined position
params.set(key='KW_RHOMB1', value=None, source=__NAME__, not_none=False,
           desc='the rhomb 1 predefined position')

# define the rhomb 2 predefined position
params.set(key='KW_RHOMB2', value=None, source=__NAME__, not_none=False,
           desc='the rhomb 2 predefined position')

# define the calib-reference density
params.set(key='KW_CDEN_P', value=None, source=__NAME__, not_none=False,
           desc='the calib-reference density')

# define the FP Internal Temp: FPBody(deg C)
params.set(key='KW_FPI_TEMP', value=None, source=__NAME__, not_none=False,
           desc='the FP Internal Temp: FPBody(deg C)')

# define the FP External Temp: FPBody(deg C)
params.set(key='KW_FPE_TEMP', value=None, source=__NAME__, not_none=False,
           desc='the FP External Temp: FPBody(deg C)')

# define the SNR goal per pixel per frame
params.set(key='KW_SNRGOAL', value=None, source=__NAME__, not_none=False,
           desc='the SNR goal per pixel per frame')

# define the SNR in chosen order
params.set(key='KW_EXT_SNR', value=None, source=__NAME__, not_none=False,
           desc='the SNR in chosen order')

# define the barycentric julian date
params.set(key='KW_BJD', value=None, source=__NAME__, not_none=False,
           desc='The barycentric julian date', fp_flag=True)

# define the shape code dx value
params.set(key='KW_SHAPE_DX', value=None, source=__NAME__, not_none=False,
           desc='The shape code dx value')

# define the shape code dy value
params.set(key='KW_SHAPE_DY', value=None, source=__NAME__, not_none=False,
           desc='The shape code dy value')

# define the shape code A value
params.set(key='KW_SHAPE_A', value=None, source=__NAME__, not_none=False,
           desc='The shape code A value')

# define the shape code B value
params.set(key='KW_SHAPE_B', value=None, source=__NAME__, not_none=False,
           desc='The shape code B value')

# define the shape code C value
params.set(key='KW_SHAPE_C', value=None, source=__NAME__, not_none=False,
           desc='The shape code C value')

# define the shape code D value
params.set(key='KW_SHAPE_D', value=None, source=__NAME__, not_none=False,
           desc='The shape code D value')

# define the header key for FP internal temp [deg C]
params.set(key='KW_FP_INT_T', value=None, source=__NAME__, not_none=False,
           desc='the header key for FP internal temp [deg C]')

# define the header key for FP internal pressue [mbar]
params.set(key='KW_FP_INT_P', value=None, source=__NAME__, not_none=False,
           desc='the header key for FP internal pressue [mbar]')

# define the reference header key (must also be in rdb table) to
#    distinguish FP calibration files from FP simultaneous files
params.set(key='KW_REF_KEY', value=None, source=__NAME__, not_none=True,
           desc='define the reference header key (must also be in rdb table) '
                'to distinguish FP calibration files from FP simultaneous '
                'files')

# define the temperature of the object
params.set(key='KW_TEMPERATURE', value=None, source=__NAME__, not_none=True,
           desc='the temperature of the object')

# Template/model velocity from CCF
params.set(key='KW_MODELVEL', value=None, source=__NAME__, not_none=True,
           desc='Template/model velocity from CCF',
           comment='Template velo. from CCF [m/s]')

# Number of template files used in template
params.set(key='KW_NTFILES', value='LBLNTMPL', source=__NAME__, not_none=True,
           desc='Number of files used in template construction',
           comment='Number of files used in template construction')

# define the berv coverage of a template
params.set(key='KW_TEMPLATE_COVERAGE', value='LBLTCOVR', source=__NAME__,
           not_none=True, desc='define the berv coverage of a template',
           comment='Template BERV coverage in km/s')

# define the number of template berv bins
params.set(key='KW_TEMPLATE_BERVBINS', value='LBLTBRVB', source=__NAME__,
           not_none=True, desc='define the number of template berv bins',
           comment='Number of template BERV bins')

# define the instrumental drift key
params.set(key='KW_INST_DRIFT', value=None, source=__NAME__, not_none=False,
           desc='define the instrumental drift key word in m/s',
           comment='Instrumental drift in m/s')

# Define the mask file used
params.set(key='KW_LBLMASK', value='LBLMASK', source=__NAME__, not_none=False,
           desc='define the mask file used',
           comment='The mask file used')

# Define the raw hash
params.set(key='KW_RAW_HASH', value='LBLRHASH', source=__NAME__,
           desc='The input science file hash',
           comment='The input science file hash')

# Define the token of the templates and the mask an lblrv file is measured
#    against (lbl.core.provenance)
params.set(key='KW_INPUTS_TOKEN', value='LBLITOK', source=__NAME__,
           desc='The token of the templates and the mask measured against',
           comment='Token of the templates and mask used')

# Define the lbl template type
params.set(key='KW_TEMPLATE_TYPE', value='LBLTMPLT', source=__NAME__,
           not_none=False, desc='The lbl template type',
           comment='The lbl template type')


# =============================================================================
# Header conversion dictionary
# =============================================================================
# Note these are only to be used when we need to translate from something
#   other than a fits.Header - i.e. a pandas.hd5 file where keys can be
#   anything and not 8 character strings to be used in headers
# Note sometimes we need to convert these, so we do this here by defining a
#   custom function
# -----------------------------------------------------------------------------
# Define function to convert the Instrument_Drift key
def instr_drift(okey, nkey, value) -> Tuple[Any, str]:
    try:
        value = value.split('m/s')[0].strip()
        value = float(value)
        return float(value), 'Instrumental drift in m/s'
    except Exception as _:
        emsg = 'Cannot translate value {0} to {1}. Value={2}'
        eargs = [okey, nkey, value]
        raise base_classes.LblException(emsg.format(*eargs))

# Define function to convert JD to MJD
def jd_to_mjd(okey, nkey, value) -> Tuple[Any, str]:
    try:
        # calcualte the mjd value
        mjdvalue = base.AstropyTime(value, format='jd').mjd
        comment = 'MJD from {0}'.format(okey)
        # push back into header dictionary
        return mjdvalue, comment
    except Exception as _:
        emsg = 'Cannot translate value {0} to {1}. Value={2}'
        eargs = [okey, nkey, value]
        raise base_classes.LblException(emsg.format(*eargs))

# Define function to convert MJD to human readable
def jd_to_human(okey, nkey, value) -> Tuple[Any, str]:
    try:
        # calcualte the mjd value
        humanvalue = base.AstropyTime(value, format='jd').iso
        comment = 'Human readable date from {0}'.format(okey)
        # push back into header dictionary
        return humanvalue, comment
    except Exception as _:
        emsg = 'Cannot translate value {0} to {1}. Value={2}'
        eargs = [okey, nkey, value]
        raise base_classes.LblException(emsg.format(*eargs))

# Define function to sky DPRTYPE
def set_dprtype(okey, nkey, value) -> Tuple[Any, str]:
    _ = okey, nkey, value
    return 'OBJ_SKY', 'DPRTYPE (set to OBJ_SKY manually)'

# lock parameters
# noinspection PyProtectedMember
params._lock()
# Define keys to copy (currently for all instruments)
htrans = base_classes.HeaderTranslate()
htrans.add('Instrument_Drift', 'INSDRIFT', func=instr_drift)
htrans.add('JD_UTC_FLUXWEIGHTED_FRD', 'MJDFWFRD', func=jd_to_mjd)
htrans.add('JD_UTC_FLUXWEIGHTED_PC', 'MJDFWPC', func=jd_to_mjd)
htrans.add('JD_UTC_MIDPOINT', 'MJDMID', func=jd_to_mjd)
htrans.add('JD_UTC_START', 'MJSTART', func=jd_to_mjd)
htrans.add('BERV_FLUXWEIGHTED_FRD', 'BERV')
htrans.add('JD_UTC_FLUXWEIGHTED_FRD', 'DATE-OBS', func=jd_to_human)
htrans.add('Instrument_Drift', 'DPRTYPE', func=set_dprtype)
htrans.add('MAROONX TELESCOPE AIRMASS', 'AIRMASS')
htrans.add('BERV_SIMBAD_TARGET', 'OBJNAME')

# =============================================================================
# Start of code
# =============================================================================
if __name__ == "__main__":
    # print hello world
    print('Hello World')

# =============================================================================
# End of code
# =============================================================================
