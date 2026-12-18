#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Test of the LBL using SPIROU (APERO mode)

Created on 2023-06-08
Last updated 2023-06-08

@author: cook
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from lbl import base
from lbl import lbl_wrap

# =============================================================================
# Define variables
# =============================================================================
# Define path containing test files
#    requires: all_lbl_tests.tar  (contact Etienne Artigau for this file)
TEST_PATH = '/scratch3/lbl/data/test/'

# How many instruments to run at once, when more than one is asked for
# (main): each runs in its own subprocess (this script, one instrument),
# so one that hangs or crashes never holds up or takes down the others.
# A single instrument (--instruments one_name) always runs directly, with
# its output live on the console, never through this. Overridden with
# --ncores on the command line.
NCORES = 10

# define which instruments to test (using functions in this module)
INSTRUMENTS = [
               'carmenes_vis',
               'espresso',
               'harps_orig', 'harps_eso',
               'harpsn_orig', 'harpsn_eso',
               'nirps_ha_apero', 'nirps_he_apero',
               'nirps_ha_eso', 'nirps_he_eso',
               'spirou_apero', 'spirou_cadc',
               'maroonx_b', 'maroonx_r',
               'sophie',
               'coralie',
               'expres',
               # 'harpsn_essp',
               # 'harps_essp',
               # 'expres_essp',
               # 'neid_essp',
               ]

# define global params to override
GLOBAL = dict()
GLOBAL['PLOT'] = False

# reset all data before running
GLOBAL['RUN_LBL_RESET'] = True
# Dictionary of table name for the file used in the projection against the
#     derivative. Key is to output column name that will propagate into the
#     final RDB table and the value is the filename of the table. The table
#     must follow a number of characteristics explained on the LBL website.
GLOBAL['RESPROJ_TABLES'] = dict()
GLOBAL['RESPROJ_TABLES']['DTEMP3000'] = 'temperature_gradient_3000.fits'
# GLOBAL['RESPROJ_TABLES']['DTEMP3500'] = 'temperature_gradient_3500.fits'
# GLOBAL['RESPROJ_TABLES']['DTEMP4000'] = 'temperature_gradient_4000.fits'
# GLOBAL['RESPROJ_TABLES']['DTEMP4500'] = 'temperature_gradient_4500.fits'
# GLOBAL['RESPROJ_TABLES']['DTEMP5000'] = 'temperature_gradient_5000.fits'
# GLOBAL['RESPROJ_TABLES']['DTEMP5500'] = 'temperature_gradient_5500.fits'
# GLOBAL['RESPROJ_TABLES']['DTEMP6000'] = 'temperature_gradient_6000.fits'


# =============================================================================
# Define functions
# =============================================================================
def carmenes_vis():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'CARMENES'
    rparams['DATA_SOURCE'] = 'None'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'CARMENES-vis')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['K2-18']
    rparams['OBJECT_COMPARISON'] = ['K2-18']
    rparams['OBJECT_TEFF'] = [3500]
    rparams['BLAZE_FILE'] = None
    rparams['BLAZE_CORRECTED'] = True
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = True
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def espresso():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'ESPRESSO'
    rparams['DATA_SOURCE'] = 'DACE'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'ESPRESSO')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['LHS1140']
    rparams['OBJECT_COMPARISON'] = ['LHS1140']
    rparams['OBJECT_TEFF'] = [3216]
    rparams['BLAZE_FILE'] = 'M.ESPRESSO.2020-09-03T23_38_07.710.fits'
    rparams['BLAZE_CORRECTED'] = True
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = True
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def harps_orig():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'HARPS'
    rparams['DATA_SOURCE'] = 'ORIG'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'HARPS_ORIG')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['PROXIMA']
    rparams['OBJECT_COMPARISON'] = ['PROXIMA']
    rparams['OBJECT_TEFF'] = [2810]
    rparams['BLAZE_FILE'] = 'HARPS.2014-09-02T21_06_48.529_blaze_A.fits'
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = True
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def harps_eso():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'HARPS'
    rparams['DATA_SOURCE'] = 'ESO'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'HARPS_ESO')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['GJ682']
    rparams['OBJECT_COMPARISON'] = ['GJ682']
    rparams['OBJECT_TEFF'] = [3349]
    rparams['BLAZE_CORRECTED'] = True
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = True
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def nirps_ha_apero():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'NIRPS_HA'
    rparams['DATA_SOURCE'] = 'APERO'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'NIRPS-HA-apero')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['PROXIMA']
    rparams['OBJECT_COMPARISON'] = ['PROXIMA']
    rparams['OBJECT_TEFF'] = [2810]
    rparams['BLAZE_FILE'] = 'E967E354D8_pp_blaze_A.fits'
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = False
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def nirps_he_apero():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'NIRPS_HE'
    rparams['DATA_SOURCE'] = 'APERO'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'NIRPS-HE-apero')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['PROXIMA']
    rparams['OBJECT_COMPARISON'] = ['PROXIMA']
    rparams['OBJECT_TEFF'] = [2810]
    rparams['BLAZE_FILE'] = '5F59EED6FE_pp_blaze_A.fits'
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = False
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def nirps_ha_eso():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'NIRPS_HA'
    rparams['DATA_SOURCE'] = 'ESO'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'NIRPS-HA-eso')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['PROXIMA']
    rparams['OBJECT_COMPARISON'] = ['PROXIMA']
    rparams['OBJECT_TEFF'] = [2810]
    rparams['BLAZE_FILE'] = 'r.NIRPS.2023-03-05T103313.641_BLAZE_A.fits'
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = False
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def nirps_he_eso():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'NIRPS_HE'
    rparams['DATA_SOURCE'] = 'ESO'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'NIRPS-HE-eso')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['PROXIMA']
    rparams['OBJECT_COMPARISON'] = ['PROXIMA']
    rparams['OBJECT_TEFF'] = [2810]
    rparams['BLAZE_FILE'] = 'r.NIRPS.2023-01-22T144532.460_BLAZE_A.fits'
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = False
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def spirou_apero():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'SPIROU'
    rparams['DATA_SOURCE'] = 'APERO'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'SPIROU-apero')
    rparams['DATA_TYPES'] = ['FP', 'SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['FP', 'GL699']
    rparams['OBJECT_COMPARISON'] = ['FP', 'GL699']
    rparams['OBJECT_TEFF'] = [300, 3224]
    rparams['BLAZE_FILE'] = 'F8018F48F0_pp_blaze_AB.fits'
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = False
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def spirou_cadc():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'SPIROU'
    rparams['DATA_SOURCE'] = 'CADC'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'SPIROU-cadc')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['GL699']
    rparams['OBJECT_COMPARISON'] = ['GL699']
    rparams['OBJECT_TEFF'] = [3224]
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = False
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def harpsn_orig():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'HARPSN'
    rparams['DATA_SOURCE'] = 'ORIG'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'HARPSN_ORIG')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['HARPSN_DRS3.7_TOI1266']
    rparams['OBJECT_COMPARISON'] = ['HARPSN_DRS3.7_TOI1266']
    rparams['OBJECT_TEFF'] = [5668]
    rparams['BLAZE_FILE'] = 'HARPN.2022-05-12T05-15-56.213_blaze_A.fits'
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = True
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def harpsn_eso():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'HARPSN'
    rparams['DATA_SOURCE'] = 'ESO'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'HARPSN_ESO')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['HARPSN_DRS2.3.5_TOI1266']
    rparams['OBJECT_COMPARISON'] = ['HARPSN_DRS2.3.5_TOI1266']
    rparams['OBJECT_TEFF'] = [5668]
    rparams['BLAZE_CORRECTED'] = True
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = True
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def maroonx_b():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'MAROONX'
    rparams['DATA_SOURCE'] = 'BLUE'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'MAROONX_b')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['GJ486']
    rparams['OBJECT_COMPARISON'] = ['GJ486']
    rparams['OBJECT_TEFF'] = [3400]
    rparams['BLAZE_FILE'] = '20200603T13_masterflat_backgroundsubtracted_FFFFF_x_0000.hd5'
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = True
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def maroonx_r():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'MAROONX'
    rparams['DATA_SOURCE'] = 'RED'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'MAROONX_r')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['GJ486']
    rparams['OBJECT_COMPARISON'] = ['GJ486']
    rparams['OBJECT_TEFF'] = [3400]
    rparams['BLAZE_FILE'] = '20200603T13_masterflat_backgroundsubtracted_FFFFF_x_0000.hd5'
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = True
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def sophie():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'SOPHIE'
    rparams['DATA_SOURCE'] = 'None'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'SOPHIE')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['Gl873']
    rparams['OBJECT_COMPARISON'] = ['Gl873']
    rparams['OBJECT_TEFF'] = [3228]
    rparams['BLAZE_FILE'] = 'SOPHIE.2021-08-31T15-29-01.650_blaze_A.fits'
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = True
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def coralie():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'CORALIE'
    rparams['DATA_SOURCE'] = 'ORIG'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'CORALIE')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['HD114082']
    rparams['OBJECT_COMPARISON'] = ['HD114082']
    rparams['OBJECT_TEFF'] = [6600]
    rparams['BLAZE_FILE'] = 'CORALIE.2022-02-04T22:01:57.000_blaze_A.fits'
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = True
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def expres():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'EXPRES'
    rparams['DATA_SOURCE'] = 'ORIG'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'EXPRES')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['SUN']
    rparams['OBJECT_COMPARISON'] = ['SUN']
    rparams['OBJECT_TEFF'] = [5772]
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = True
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def harpsn_essp():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'HARPSN'
    rparams['DATA_SOURCE'] = 'ESSP'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'HARPSN_ESSP')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['SUN']
    rparams['OBJECT_COMPARISON'] = ['SUN']
    rparams['OBJECT_TEFF'] = [5775]
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = False
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def harps_essp():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'HARPS'
    rparams['DATA_SOURCE'] = 'ESSP'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'HARPS_ESSP')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['SUN']
    rparams['OBJECT_COMPARISON'] = ['SUN']
    rparams['OBJECT_TEFF'] = [5775]
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = False
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def expres_essp():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'EXPRES'
    rparams['DATA_SOURCE'] = 'ESSP'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'EXPRES_ESSP')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['SUN']
    rparams['OBJECT_COMPARISON'] = ['SUN']
    rparams['OBJECT_TEFF'] = [5775]
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = False
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


def neid_essp():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'NEID'
    rparams['DATA_SOURCE'] = 'ESSP'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'NEID_ESSP')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['SUN']
    rparams['OBJECT_COMPARISON'] = ['SUN']
    rparams['OBJECT_TEFF'] = [5775]
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = False
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


# TODO: Not working yet, need to fix the ESPADONS data and blaze file
def espadons_cadc():
    # set up parameters
    rparams = dict()
    # LBL parameters
    rparams['INSTRUMENT'] = 'ESPADONS'
    rparams['DATA_SOURCE'] = 'CADC'
    rparams['DATA_DIR'] = os.path.join(TEST_PATH, 'ESPADONS-cadc')
    rparams['DATA_TYPES'] = ['SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['HD10700']
    rparams['OBJECT_COMPARISON'] = ['HD10700']
    rparams['OBJECT_TEFF'] = [3228]
    rparams['BLAZE_FILE'] = None
    rparams['BLAZE_CORRECTED'] = False
    # what to run and skip if already on disk
    rparams['RUN_LBL_TELLUCLEAN'] = True
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # injection test: Keplerian signals added to the BERV
    rparams['FAKE_KEPLERIAN'] = {'k': [100.0], 'period': [35.0], 'phase': [0.0], 'e': [0.1], 'omega': [90.0]}
    # the pca2d precleaning, nominal settings (PCA2D.md)
    rparams['PCA2D'] = dict(n_star=1, n_earth=2)
    rparams['SKIP_LBL_PCA2D'] = True
    # return parameters
    return rparams


# =============================================================================
# Define main script to loop through instruments
# =============================================================================
def get_args():
    """
    Define allowed command line arguments
    :return:
    """
    parser = argparse.ArgumentParser(description='Run LBL tests')
    parser.add_argument('--instruments', type=str, default=None,
                        help='Instrument(s) to run (comma separated list);'
                             ' all of them, in parallel, when not given')
    # add test path
    parser.add_argument('--testpath', type=str, default=TEST_PATH,
                        help='Path to test data')
    # add number of cores (instruments run at once)
    parser.add_argument('--ncores', type=int, default=NCORES,
                        help='How many instruments to run at once, each in '
                             'its own subprocess, when more than one is '
                             'asked for (default: {0})'.format(NCORES))
    # parse arguments
    args = parser.parse_args()
    # return arguments
    return args


def _run_single(instrument: str) -> None:
    """Run one instrument's wrap directly, in this process, its output
    live on the console (main's single-instrument case; also what each
    subprocess of the parallel case runs, one instrument at a time)."""
    # get rparams
    try:
        rparams = eval(instrument)()
    except Exception as _:
        msg = 'No Instrument definition for {0}. Skipping'
        print(msg.format(instrument))
        return
    # make sure we have instrument available
    if rparams['INSTRUMENT'] not in base.INSTRUMENTS:
        msg = 'Instrument {0} not available. Skipping'
        print(msg.format(rparams['INSTRUMENT']))
        return
    # make sure we have instrument
    if not os.path.exists(rparams['DATA_DIR']):
        msg = 'Instrument directory for {0} missing. Skipping'
        print(msg.format(instrument))
        return
    # ---------------------------------------------------------------------
    # Run the wrapper code using the above settings
    # ---------------------------------------------------------------------
    # override global params
    for key in GLOBAL:
        rparams[key] = GLOBAL[key]
    # run main
    lbl_wrap(rparams)


def _run_in_subprocess(instrument: str, testpath: str, log_dir: str):
    """One instrument, in its own process: this script, asked for that one
    instrument alone, its output captured whole to <log_dir>/<name>.log
    rather than interleaved with every other instrument's on the console.

    :return: (instrument, returncode, log_path)
    """
    log_path = os.path.join(log_dir, '{0}.log'.format(instrument))
    cmd = [sys.executable, os.path.abspath(__file__),
          '--instruments', instrument, '--testpath', testpath]
    with open(log_path, 'w', encoding='utf-8') as handle:
        result = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT)
    return instrument, result.returncode, log_path


def main():
    # get command line arguments
    args = get_args()
    if args.instruments is None:
        instruments = INSTRUMENTS
    else:
        instruments = args.instruments.split(',')
    # deal with overriding test path
    if os.path.exists(args.testpath):
        global TEST_PATH
        TEST_PATH = args.testpath
    # one instrument: run here, directly, with live output - no subprocess,
    # no log file, exactly as running this script always has
    if len(instruments) == 1:
        _run_single(instruments[0])
        return
    # several instruments: one subprocess each, up to --ncores at a time, so
    # a slow one (PCA2D on a large domain) does not hold up the others and
    # a crash in one does not stop the rest. Logs go beside the test data
    # (TEST_PATH), never into the repository
    log_dir = os.path.join(TEST_PATH, 'test_wrap_logs')
    os.makedirs(log_dir, exist_ok=True)
    workers = max(1, min(args.ncores, len(instruments)))
    msg = 'running {0} instruments, {1} at a time; logs in {2}'
    print(msg.format(len(instruments), workers, log_dir))
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_in_subprocess, name, TEST_PATH, log_dir):
                  name for name in instruments}
        for future in as_completed(futures):
            name, code, log_path = future.result()
            results.append((name, code, log_path))
            status = 'ok' if code == 0 else 'FAILED (exit {0})'.format(code)
            print('{0:<20} {1}  ({2})'.format(name, status, log_path))
    failed = [result for result in results if result[1] != 0]
    print()
    print('{0}/{1} instruments ok'.format(len(results) - len(failed),
                                          len(results)))
    if failed:
        print('failed: {0}'.format(
            ', '.join(result[0] for result in failed)))


# =============================================================================
# Start of code
# =============================================================================
if __name__ == "__main__":
    main()

# =============================================================================
# End of code
# =============================================================================
