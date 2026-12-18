#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
# CODE NAME HERE

# CODE DESCRIPTION HERE

Created on 2021-03-19

@author: cook
"""
from typing import List
import os
import sys

from lbl.core import base
from lbl.core import base_classes
from lbl.core import io
from lbl.recipes import lbl_compile
from lbl.recipes import lbl_compute
from lbl.recipes import lbl_mask
from lbl.recipes import lbl_resmap
from lbl.recipes import lbl_telluclean
from lbl.recipes import lbl_template
from lbl.recipes import lbl_reset
from lbl.resources import lbl_misc
from lbl.science import injection
from lbl.science import wrap_steps

# =============================================================================
# Define variables
# =============================================================================
__NAME__ = 'lbl_wrap.py'
__STRNAME__ = 'LBL Wrapper'
__version__ = base.__version__
__date__ = base.__date__
__authors__ = base.__authors__
# Description of recipe
DESCRIPTION_MASK = 'Use this code to wrap around lbl'
# get the logger
log = io.log
# define keys to remove from run params
REMOVE_KEYS = [  # core
    'INSTRUMENT', 'DATA_DIR', 'DATA_TYPES', 'DATA_SOURCE',
    # science keys
    'OBJECT_SCIENCE', 'OBJECT_COMPARISON', 'OBJECT_TEFF',
    'BLAZE_CORRECTED', 'BLAZE_FILE',
    # run keys
    'RUN_LBL_RESET', 'RUN_LBL_RESMAP',
    'RUN_LBL_TELLUCLEAN', 'RUN_LBL_TEMPLATE', 'RUN_LBL_MASK',
    'RUN_LBL_COMPUTE', 'RUN_LBL_COMPILE',
    # skip keys
    'SKIP_LBL_TELLUCLEAN', 'SKIP_LBL_TEMPLATE', 'SKIP_LBL_MASK',
    'SKIP_LBL_COMPUTE', 'SKIP_LBL_COMPILE', 'SKIP_LBL_PCA2D',
    # general keys already used
    'SKIP_DONE', 'OVERWRITE', 'TELLUCLEAN_USE_TEMPLATE',
    # the pca2d precleaning, lbl_pca2d's and no other recipe's
    'PCA2D',
    # the end-of-run report
    'REPORT',
    # an injection test, the wrap's own (lbl.science.injection)
    'FAKE_KEPLERIAN', 'fake_keplerian']

# Define the default values
DEFAULTS = dict()
DEFAULTS['RUN_LBL_RESET'] = False
DEFAULTS['RUN_LBL_TELLUCLEAN'] = False
DEFAULTS['RUN_LBL_RESMAP'] = False
DEFAULTS['RUN_LBL_TEMPLATE'] = False
DEFAULTS['RUN_LBL_MASK'] = False
DEFAULTS['RUN_LBL_COMPUTE'] = False
DEFAULTS['RUN_LBL_COMPILE'] = False
#: THE REPORT IS MADE BY DEFAULT. It costs a few seconds at the end of a run
#: that took minutes, and it is what tells whether the run worked.
DEFAULTS['REPORT'] = True
DEFAULTS['SKIP_LBL_TEMPLATE'] = False
DEFAULTS['SKIP_LBL_MASK'] = False
DEFAULTS['SKIP_LBL_COMPUTE'] = False
DEFAULTS['SKIP_LBL_COMPILE'] = False
#: NEITHER TRUE NOR FALSE BY DEFAULT: the PCA2D correction is redone only if
#: the settings, the input files, nominal.yaml or the instrument's PCA2D
#: settings (its LBL class) have changed. True keeps the
#: one on disk even then, False always redoes it (lbl_pca2d.correct)
DEFAULTS['SKIP_LBL_PCA2D'] = None


# =============================================================================
# Define functions
# =============================================================================
def main(runparams: dict):
    """
    Wrapper around __main__ recipe code (deals with errors and loads instrument
    profile)

    :param runparams: dict, parameters to pass to lbl recipes

    :return:
    """
    # reset the sys.argv (arguments from command line aren't used)
    sys.argv = [__NAME__]
    # get key parameters
    instrument = lbl_misc.check_runparams(runparams, 'INSTRUMENT')
    data_dir = lbl_misc.check_runparams(runparams, 'DATA_DIR')
    data_source = lbl_misc.check_runparams(runparams, 'DATA_SOURCE')
    data_types = lbl_misc.check_runparams(runparams, 'DATA_TYPES')
    object_sciences = wrap_steps.object_list(
        lbl_misc.check_runparams(runparams, 'OBJECT_SCIENCE'))
    object_comparisons = lbl_misc.check_runparams(runparams,
                                                  'OBJECT_COMPARISON')
    object_teffs = lbl_misc.check_runparams(runparams, 'OBJECT_TEFF')
    blaze_corrs = lbl_misc.check_runparams(runparams, 'BLAZE_CORRECTED',
                                           required=False)
    blaze_files = lbl_misc.check_runparams(runparams, 'BLAZE_FILE',
                                           required=False)
    # -------------------------------------------------------------------------
    # push other keyword arguments into keyword arguments dictionary
    keyword_args = dict()
    for key in runparams:
        if key not in REMOVE_KEYS:
            keyword_args[key] = runparams[key]
    # make sure we have defaults if key not in runparams
    for key in DEFAULTS:
        if key not in runparams:
            runparams[key] = DEFAULTS[key]
    # -------------------------------------------------------------------------
    # sanity checks on runparams (certain things should not be set together)
    if runparams['RUN_LBL_MASK'] and 'MASK_FILE' in runparams:
        if runparams['MASK_FILE'] not in [None, 'None', '', 'Null']:
            emsg = ('LBL_WRAP ERROR: Cannot have RUN_LBL_MASK=True and '
                    'MASK_FILE={0} (Must be unset)')
            eargs = [runparams['MASK_FILE']]
            raise base_classes.LblException(emsg.format(*eargs))
    # the residual map recipe is not run by the wrap
    if runparams['RUN_LBL_RESMAP']:
        log.warning('RUN_LBL_RESMAP=True: lbl_resmap is not run by the wrap, '
                    'run it on its own')
    # a frozen observer basis (PCA2D input_name) this run cannot use, of
    #   another instrument or on another grid, stops the wrap here, before
    #   LBL's first step, rather than at the PCA2D fit, minutes later
    science = [data_types] if isinstance(data_types, str) else data_types
    if runparams.get('PCA2D') not in (None, False) and 'SCIENCE' in science:
        from lbl.recipes import lbl_pca2d
        lbl_pca2d.frozen_basis(runparams['PCA2D'], instrument, data_source,
                               data_dir, report=runparams.get('REPORT', True))
    # -------------------------------------------------------------------------
    # the reset cleans the products of every object in DATA_DIR: once, before
    #   the first object, or only the last object's products would survive
    if runparams['RUN_LBL_RESET']:
        lbl_reset.main(instrument=instrument, data_dir=data_dir,
                       data_source=data_source, **keyword_args)
    # -------------------------------------------------------------------------
    # AN INJECTION TEST (lbl.science.injection): FAKE_KEPLERIAN's Keplerian
    #   signals added to the BERV of every science object's spectra, which
    #   are measured as <object>_inj (a folder of links to its spectra, with
    #   the record of the signals): nothing the object's own runs made is
    #   touched, and its template becomes <object>_inj's when it was its own
    found = injection.signals(runparams.get(
        'FAKE_KEPLERIAN', runparams.get('fake_keplerian')))
    if (found and any(signal.get('known') for signal in found)
            and not runparams.get('PLANETS', False)):
        log.warning('injection test: the signals are among the star\'s known '
                    'planets (known=True), but PLANETS is off: the template '
                    'does not follow known orbits, and these are not used')
    if found:
        # the run's instrument names the spectra linked into <object>_inj
        #   (its INPUT_FILE, the class's or the wrap's), as LBL's recipes
        #   will read them
        inst = wrap_steps.instrument_of(
            keyword_args, ['INSTRUMENT', 'DATA_SOURCE', 'DATA_TYPE',
                           'INPUT_FILE'],
            instrument=instrument, data_source=data_source,
            data_type='SCIENCE')
        object_sciences, object_comparisons = injection.inject(
            data_dir, runparams.get('SCIENCE_SUBDIR', 'science'),
            object_sciences, object_comparisons, data_types, found, inst,
            log_info=log.info, log_warning=log.warning)
    # -------------------------------------------------------------------------
    # mark the expected length if a list
    olen = len(object_sciences)
    # the joint pca2d correction, once made: {object: (corrected, comparison)}
    pca2d_joint = None
    # the objects LBL has measured as delivered (PCA2D compare)
    measured = set()
    # loop around all files
    for num in range(olen):
        # get the science target
        object_science = object_sciences[num]
        # print wrapper splash
        lbl_misc.splash(name=__STRNAME__, instrument=instrument,
                        plogger=log)
        # print iteration we are running
        msg = 'Running [{0}] iteration {1}/{2}'
        margs = [object_science, num + 1, olen]
        log.info(msg.format(*margs))
        # wrap check args
        wkargs = dict(iteration=num, length=olen)
        # get this iterations values (and check if they are a list of matching
        #    length to object_sciences) or just a single value
        data_type = lbl_misc.wraplistcheck(data_types,
                                           'DATA_TYPES', **wkargs)
        object_comparison = lbl_misc.wraplistcheck(object_comparisons,
                                                   'OBJECT_COMPARISON',
                                                   **wkargs)
        object_teff = lbl_misc.wraplistcheck(object_teffs,
                                             'OBJECT_TEFF', **wkargs)
        blaze_corr = lbl_misc.wraplistcheck(blaze_corrs,
                                            'BLAZE_CORRECTED', **wkargs)
        blaze_file = lbl_misc.wraplistcheck(blaze_files,
                                            'BLAZE_FILE', **wkargs)
        # ---------------------------------------------------------------------
        # run all pre-cleaning steps
        if runparams['RUN_LBL_TELLUCLEAN'] and data_type == 'SCIENCE':
            # the template the cleaning uses is the star's own, made from its
            #   cleaned spectra (its lines are divided out of each spectrum);
            #   the comparison is what the velocities are measured against
            tc_template = wrap_steps.tc_name(object_science)
            tc_comparison = wrap_steps.tc_comparison(
                runparams, data_dir, instrument, object_science,
                object_comparison)
            # run telluric cleaning (without template)
            lbl_telluclean.main(instrument=instrument, data_dir=data_dir,
                                data_source=data_source,
                                data_type=data_type,
                                object_science=object_science,
                                object_comparison=object_comparison,
                                skip_done=False,
                                telluclean_use_template=False,
                                blaze_corrected=blaze_corr,
                                blaze_file=blaze_file,
                                **keyword_args)
            # make the template (if not present)
            lbl_template.main(instrument=instrument, data_dir=data_dir,
                              data_source=data_source,
                              data_type=data_type,
                              object_science=object_science + '_tc',
                              object_comparison=tc_template,
                              blaze_corrected=blaze_corr,
                              blaze_file=blaze_file,
                              object_teff=object_teff,
                              overwrite=True,
                              **keyword_args)
            # re-run tellu clean with uncorrected science data now using our
            #  template (made from cleaned science data)
            lbl_telluclean.main(instrument=instrument, data_dir=data_dir,
                                data_source=data_source,
                                data_type=data_type,
                                object_science=object_science,
                                object_comparison=tc_template,
                                skip_done=False,
                                telluclean_use_template=True,
                                blaze_corrected=blaze_corr,
                                blaze_file=blaze_file,
                                **keyword_args)
            # the template made again, from the second pass's spectra: LBL's
            #   template step below keeps a template already on disk (unless
            #   OVERWRITE), so the first pass's would have stayed, and the
            #   mask, the velocities and PCA2D would have measured the second
            #   pass's spectra against it
            lbl_template.main(instrument=instrument, data_dir=data_dir,
                              data_source=data_source,
                              data_type=data_type,
                              object_science=object_science + '_tc',
                              object_comparison=tc_template,
                              blaze_corrected=blaze_corr,
                              blaze_file=blaze_file,
                              object_teff=object_teff,
                              overwrite=True,
                              **keyword_args)
            # update object and comparison names
            object_science = wrap_steps.tc_name(object_science)
            object_comparison = tc_comparison
        # ---------------------------------------------------------------------
        # LBL's own steps, from the template to the report
        steps = dict(runparams=runparams, keyword_args=keyword_args,
                     instrument=instrument, data_dir=data_dir,
                     data_source=data_source, data_type=data_type,
                     object_teff=object_teff, blaze_corr=blaze_corr,
                     blaze_file=blaze_file)
        # ---------------------------------------------------------------------
        # THE PCA2D PRECLEANING, on the object as it now is: after the
        # telluric cleaning when there was one, so an optical instrument gets
        # <object>_tc_pca2d. Without a PCA2D key nothing of it is even
        # imported, and the steps run once, on the object
        # (lbl.pca2d.passes.preclean)
        if (runparams.get('PCA2D') not in (None, False)
                and data_type == 'SCIENCE'):
            from lbl.pca2d import passes
            pca2d_joint = passes.preclean(
                runparams, keyword_args, instrument, data_dir, data_source,
                object_science, object_comparison, steps, object_sciences,
                data_types, object_comparisons, blaze_corrs, blaze_files,
                object_teffs, olen, pca2d_joint, measured, _lbl_steps)
        else:
            _lbl_steps(object_science=object_science,
                       object_comparison=object_comparison, **steps)


def _lbl_steps(runparams, keyword_args, instrument, data_dir, data_source,
               data_type, object_science, object_comparison, object_teff,
               blaze_corr, blaze_file, report=True):
    """Template, mask, compute, compile and report, as asked, on one object.

    A function of its own so that a PCA2D run can measure the delivered
    object and then the corrected one. Returns the report's PDF, or None.
    `report=False` measures without a report of its own: a PCA2D run's
    delivered object, whose velocities the corrected one's report holds.
    """
    lbl_report = None
    # ---------------------------------------------------------------------
    # if runparams['RUN_LBL_RESMAP']:
    #     lbl_resmap.main(instrument=instrument, data_dir=data_dir,
    #                     data_source=data_source,
    #                     data_type=data_type,
    #                     object_science=object_science,
    #                     object_comparison=object_comparison,
    #                     blaze_corrected=blaze_corr,
    #                     blaze_file=blaze_file,
    #                     overwrite=not runparams['SKIP_LBL_RESMAP'],
    #                     **keyword_args)
    # ---------------------------------------------------------------------
    # make the template (if not present)
    if runparams['RUN_LBL_TEMPLATE']:
        # ONE CALL: lbl_template makes the science object's template and,
        #   when the comparison is another, the comparison's too (a vetted
        #   one is the depot's, not made). Called again with the science as
        #   its comparison, as it was, it made the science's template a
        #   second time, the same file (5 minutes for 379 NIRPS spectra, at
        #   every LBL stage of a PCA2D run)
        lbl_template.main(instrument=instrument, data_dir=data_dir,
                          data_source=data_source,
                          data_type=data_type,
                          object_science=object_science,
                          object_comparison=object_comparison,
                          blaze_corrected=blaze_corr,
                          blaze_file=blaze_file,
                          object_teff=object_teff,
                          overwrite=not runparams['SKIP_LBL_TEMPLATE'],
                          **keyword_args)
    # ---------------------------------------------------------------------
    # make the mask (if not present)
    if runparams['RUN_LBL_MASK']:
        # the comparison's mask (the one the velocities are measured with),
        #   then the science's own when the comparison is another star (its
        #   systemic velocity): lbl_mask makes one per call, in this order
        #   (the window plans them so)
        for _obj_comparison in dict.fromkeys([object_comparison,
                                              object_science]):
            lbl_mask.main(instrument=instrument, data_dir=data_dir,
                          data_source=data_source,
                          data_type=data_type,
                          object_science=object_science,
                          object_comparison=_obj_comparison,
                          object_teff=object_teff,
                          overwrite=not runparams['SKIP_LBL_MASK'],
                          **keyword_args)
    # ---------------------------------------------------------------------
    # # make the noise model (if not present)
    # if runparams['RUN_LBL_NOISE']:
    #     lbl_noise(instrument=instrument, data_dir=data_dir,
    #               object_science=object_science,
    #               object_comparison=object_comparison,
    #               **keyword_args)
    # ---------------------------------------------------------------------
    # A TEMPLATE OR A MASK COMPUTE NEEDS AND THAT IS NOT THERE (RUN_LBL_
    #   TEMPLATE or RUN_LBL_MASK off, and a PCA2D correction made again has
    #   moved the previous one's to superseded/, say): made now, said,
    #   rather than lbl_compute stopping on it after the correction
    if runparams['RUN_LBL_COMPUTE']:
        templates, mask = wrap_steps.missing_for_compute(
            keyword_args, instrument=instrument, data_dir=data_dir,
            data_source=data_source, data_type=data_type,
            object_science=object_science,
            object_comparison=object_comparison,
            blaze_corrected=blaze_corr, blaze_file=blaze_file)
        for _obj_template in templates:
            msg = ('the template of {0} is not there, and lbl_compute'
                   ' needs it: made now (RUN_LBL_TEMPLATE={1})')
            margs = [_obj_template, runparams['RUN_LBL_TEMPLATE']]
            log.warning(msg.format(*margs))
            lbl_template.main(instrument=instrument, data_dir=data_dir,
                              data_source=data_source,
                              data_type=data_type,
                              object_science=object_science,
                              object_comparison=_obj_template,
                              blaze_corrected=blaze_corr,
                              blaze_file=blaze_file, overwrite=False,
                              object_teff=object_teff,
                              **keyword_args)
        if mask:
            msg = ('the mask of {0} is not there, and lbl_compute needs'
                   ' it: made now (RUN_LBL_MASK={1})')
            margs = [object_comparison, runparams['RUN_LBL_MASK']]
            log.warning(msg.format(*margs))
            lbl_mask.main(instrument=instrument, data_dir=data_dir,
                          data_source=data_source,
                          data_type=data_type,
                          object_science=object_science,
                          object_comparison=object_comparison,
                          object_teff=object_teff, overwrite=False,
                          **keyword_args)
    # ---------------------------------------------------------------------
    # run the compute code
    if runparams['RUN_LBL_COMPUTE']:
        lbl_compute.main(instrument=instrument, data_dir=data_dir,
                         data_source=data_source,
                         data_type=data_type,
                         object_science=object_science,
                         object_comparison=object_comparison,
                         blaze_corrected=blaze_corr,
                         blaze_file=blaze_file,
                         skip_done=runparams['SKIP_LBL_COMPUTE'],
                         object_teff=object_teff,
                         **keyword_args)
    # ---------------------------------------------------------------------
    # run the compile code
    if runparams['RUN_LBL_COMPILE']:
        lbl_compile.main(instrument=instrument, data_dir=data_dir,
                         data_source=data_source,
                         data_type=data_type,
                         object_science=object_science,
                         object_comparison=object_comparison,
                         skip_done=runparams['SKIP_LBL_COMPILE'],
                         **keyword_args)
    # ---------------------------------------------------------------------
    # THE REPORT, at the very end and never fatal. It is an account of the
    # run, not a computation step: if it cannot be drawn, the run stays
    # good and this is said, the run is not lost.
    if (report and runparams.get('REPORT', True)
            and runparams['RUN_LBL_COMPILE']):
        try:
            from lbl.report import make_report
            rdb_name = 'lbl_{0}_{1}.rdb'.format(object_science,
                                                object_comparison)
            rkwargs = dict()
            rkwargs['data_dir'] = data_dir
            rkwargs['rdb_file'] = os.path.join(data_dir, 'lblrdb', rdb_name)
            rkwargs['title'] = '{0}_{1}'.format(object_science,
                                                object_comparison)
            rkwargs['science_dir'] = os.path.join(data_dir, 'science',
                                                   object_science)
            rkwargs['tc_dir'] = os.path.join(data_dir, 'science',
                                             object_science + '_tc')
            rkwargs['template_file'] = wrap_steps.template_of(
                data_dir, object_comparison, instrument)
            rkwargs['instrument'] = instrument
            rkwargs['data_source'] = data_source
            # the site of a Generic instrument, where its nights are cut;
            #   any other's class names its own
            rkwargs['earth_location'] = (
                runparams.get('EARTH_LOCATION')
                if str(instrument).upper() == 'GENERIC' else None)
            # PLANETS: the K of its confirmed planets of known ephemeris
            #   fitted
            rkwargs['ephemerides_of'] = (
                object_science if runparams.get('PLANETS') else None)
            # its TESS objects of interest, confirmed or not, always fitted
            rkwargs['tois_of'] = object_science
            # its systemic velocity colours the series by V_tot (SIMBAD's)
            rkwargs['star'] = object_science
            lbl_report = make_report(**rkwargs)
        except Exception as _exc:
            log.warning('report failed: {0}'.format(_exc))
    return lbl_report


def custom(runparams: dict, func, required_kwargs: List[str]):
    """
    Wrapper around __main__ recipe code (deals with errors and loads instrument
    profile)

    :param runparams: dict, parameters to pass to lbl recipes

    :return:
    """
    # reset the sys.argv (arguments from command line aren't used)
    sys.argv = [__NAME__]
    # get key parameters
    instrument = lbl_misc.check_runparams(runparams, 'INSTRUMENT')
    data_dir = lbl_misc.check_runparams(runparams, 'DATA_DIR')
    data_source = lbl_misc.check_runparams(runparams, 'DATA_SOURCE')
    data_types = lbl_misc.check_runparams(runparams, 'DATA_TYPES')
    object_sciences = wrap_steps.object_list(
        lbl_misc.check_runparams(runparams, 'OBJECT_SCIENCE'))
    object_comparisons = lbl_misc.check_runparams(runparams,
                                                  'OBJECT_COMPARISON')
    object_teffs = lbl_misc.check_runparams(runparams, 'OBJECT_TEFF')
    blaze_corrs = lbl_misc.check_runparams(runparams, 'BLAZE_CORRECTED',
                                           required=False)
    blaze_files = lbl_misc.check_runparams(runparams, 'BLAZE_FILE',
                                           required=False)
    # -------------------------------------------------------------------------
    # push other keyword arguments into keyword arguments dictionary
    keyword_args = dict()
    for key in runparams:
        if key not in REMOVE_KEYS:
            keyword_args[key] = runparams[key]
    # make sure we have defaults if key not in runparams
    for key in DEFAULTS:
        if key not in runparams:
            runparams[key] = DEFAULTS[key]
    # -------------------------------------------------------------------------
    # sanity checks on runparams (certain things should not be set together)
    if runparams['RUN_LBL_MASK'] and 'MASK_FILE' in runparams:
        if runparams['MASK_FILE'] not in [None, 'None', '', 'Null']:
            emsg = ('LBL_WRAP ERROR: Cannot have RUN_LBL_MASK=True and '
                    'MASK_FILE={0} (Must be unset)')
            eargs = [runparams['MASK_FILE']]
            raise base_classes.LblException(emsg.format(*eargs))
    # -------------------------------------------------------------------------
    # mark the expected length if a list
    olen = len(object_sciences)
    # loop around all files
    for num in range(olen):
        # get the science target
        object_science = object_sciences[num]
        # print wrapper splash
        lbl_misc.splash(name=__STRNAME__ + '[CUSTOM]', instrument=instrument,
                        plogger=log)
        # print iteration we are running
        msg = 'Running [{0}] iteration {1}/{2}'
        margs = [object_science, num + 1, olen]
        log.info(msg.format(*margs))
        # wrap check args
        wkargs = dict(iteration=num, length=olen)
        # get this iterations values (and check if they are a list of matching
        #    length to object_sciences) or just a single value
        data_type = lbl_misc.wraplistcheck(data_types,
                                           'DATA_TYPES', **wkargs)
        object_comparison = lbl_misc.wraplistcheck(object_comparisons,
                                                 'OBJECT_COMPARISON', **wkargs)
        object_teff = lbl_misc.wraplistcheck(object_teffs,
                                             'OBJECT_TEFF', **wkargs)
        blaze_corr = lbl_misc.wraplistcheck(blaze_corrs,
                                            'BLAZE_CORRECTED', **wkargs)
        blaze_file = lbl_misc.wraplistcheck(blaze_files,
                                            'BLAZE_FILE', **wkargs)
        # push these into a dictionary (for accessing)
        all_kwargs = dict()
        all_kwargs['instrument'] = instrument
        all_kwargs['data_source'] = data_source
        all_kwargs['data_dir'] = data_dir
        all_kwargs['data_type'] = data_type
        all_kwargs['object_science'] = object_science
        all_kwargs['object_comparison'] = object_comparison
        all_kwargs['object_teff'] = object_teff
        all_kwargs['blaze_corrected'] = blaze_corr
        all_kwargs['blaze_corrected'] = blaze_corr
        all_kwargs['blaze_file'] = blaze_file
        # get the required keyword arguemnts
        rkwargs = dict()
        for required_kwarg in required_kwargs:
            rkey = required_kwarg.lower()
            # if we have this key add it
            if rkey in all_kwargs:
                rkwargs[rkey] = all_kwargs[rkey]
        # add all keyword_args
        rkwargs.update(keyword_args)
        # ---------------------------------------------------------------------
        # run defined function
        func.main(**rkwargs)



# =============================================================================
# Start of code
# =============================================================================
if __name__ == "__main__":
    # set up parameters
    rparams = dict()
    rparams['INSTRUMENT'] = 'SPIROU'
    rparams['DATA_DIR'] = '/data/spirou/data/lbl/'
    # science criteria
    rparams['DATA_TYPES'] = ['FP', 'SCIENCE']
    rparams['OBJECT_SCIENCE'] = ['FP', 'GL699']
    rparams['OBJECT_COMPARISON'] = ['FP', 'GL699']
    rparams['OBJECT_TEFF'] = [300, 3224]
    # what to run
    rparams['RUN_LBL_TELLUCLEAN'] = True
    rparams['RUN_LBL_TEMPLATE'] = True
    rparams['RUN_LBL_MASK'] = True
    rparams['RUN_LBL_COMPUTE'] = True
    rparams['RUN_LBL_COMPILE'] = True
    # whether to skip done files
    rparams['SKIP_LBL_TEMPLATE'] = True
    rparams['SKIP_LBL_MASK'] = True
    rparams['SKIP_LBL_COMPUTE'] = True
    rparams['SKIP_LBL_COMPILE'] = True
    # run main
    main(rparams)

# =============================================================================
# End of code
# =============================================================================
