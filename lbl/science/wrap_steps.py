#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Per-object bookkeeping for lbl_wrap's loop: validating OBJECT_SCIENCE,
naming a telluric-cleaned object and its comparison, an object's Teff and
its template on disk, and what a PCA2D run's delivered/report-only steps
need changed from the wrap's own. None of this is PCA2D- or
instrument-specific logic - lbl_wrap.py calls these, it does not hold
them.

Created on 2026-12-15

@author: cook
"""
import glob
import os
import re

from lbl.core import base_classes
from lbl.core import vetted
from lbl.instruments import select
from lbl.recipes import lbl_compute

# =============================================================================
# Define variables
# =============================================================================
LblException = base_classes.LblException


# =============================================================================
# Define functions
# =============================================================================
def object_list(object_sciences) -> list:
    """OBJECT_SCIENCE as a list: a string is one object (not its letters)"""
    if isinstance(object_sciences, str):
        return [object_sciences]
    if isinstance(object_sciences, (list, tuple)):
        return list(object_sciences)
    emsg = ('LBL_WRAP ERROR: OBJECT_SCIENCE must be an object name or a list '
            'of them (got {0})')
    raise LblException(emsg.format(repr(object_sciences)))


def as_delivered(keyword_args: dict) -> dict:
    """The keyword arguments of LBL's steps on the delivered spectra of a
    PCA2D run: SMALL_RV_SHIFT True, the template on BERV alone (see
    lbl.pca2d.passes.run)"""
    return dict(keyword_args, SMALL_RV_SHIFT=True)


def report_only(steps: dict) -> dict:
    """The steps of an object LBL has measured already (the last of
    PCA2D's passes): its report alone, nothing made again"""
    runparams = dict(steps['runparams'], RUN_LBL_TEMPLATE=False,
                     RUN_LBL_MASK=False, RUN_LBL_COMPUTE=False,
                     SKIP_LBL_COMPILE=True)
    return dict(steps, runparams=runparams)


def teff_of(runparams: dict, objname: str):
    """The Teff the wrap gives an object (OBJECT_TEFF, in the order of
    OBJECT_SCIENCE), or the object it was made from: <object>_pca2d (PCA2D's
    correction), <object>_inj (an injection test), <object>_tc (telluric
    cleaning), in any combination. None when it gives none"""
    names = runparams.get('OBJECT_SCIENCE')
    teffs = runparams.get('OBJECT_TEFF')
    if teffs is None or names is None:
        return None
    if not isinstance(teffs, (list, tuple)):
        return teffs
    names = list(names) if isinstance(names, (list, tuple)) else [names]
    name = str(objname)
    while True:
        if name in names and names.index(name) < len(teffs):
            return teffs[names.index(name)]
        for suffix in ('_pca2d', '_inj', '_tc'):
            if name.endswith(suffix):
                name = name[:-len(suffix)]
                break
        else:
            return None


def tc_name(objname: str) -> str:
    """The name of an object after the telluric cleaning"""
    return objname if objname.endswith('_tc') else objname + '_tc'


def tc_comparison(runparams: dict, data_dir: str, instrument: str,
                  object_science: str, object_comparison: str) -> str:
    """
    The comparison of a telluric-cleaned object: the object's own cleaned
    template; a vetted template as it is (a stellar template, with no
    telluric lines to clean); another star's cleaned template, which needs
    that star cleaned first (its science/<star>_tc spectra, or its template)
    """
    if object_comparison in [None, '', 'None', 'Null']:
        return tc_name(object_science)
    if vetted.is_vetted(object_comparison):
        return object_comparison
    if tc_name(object_comparison) == tc_name(object_science):
        return tc_name(object_science)
    other = tc_name(object_comparison)
    science_dir = os.path.join(data_dir,
                               runparams.get('SCIENCE_SUBDIR', 'science'),
                               other)
    if (os.path.isdir(science_dir)
            or template_of(data_dir, other, instrument) is not None):
        return other
    emsg = ('LBL_WRAP ERROR: OBJECT_SCIENCE={0} with OBJECT_COMPARISON={1} '
            'and RUN_LBL_TELLUCLEAN=True: the velocities are measured '
            'against the template of the cleaned comparison, {2}, and '
            'there are '
            'neither {2} spectra ({3}) nor a {2} template. Clean {1} first '
            '(earlier in the OBJECT_SCIENCE list, or in an earlier wrap), or '
            'compare {0} with itself or a VETTED_ template')
    eargs = [object_science, object_comparison, other, science_dir]
    raise LblException(emsg.format(*eargs))


def instrument_of(keyword_args: dict, argnames: list, **kwargs):
    """The instrument class a recipe of the wrap would load, with the wrap's
    parameters (keyword_args: those LBL knows, others left out) and kwargs
    (INSTRUMENT, DATA_SOURCE, ...) over them, as every recipe loads it
    (select.parse_args, select.load_instrument), the command line not read

    :param keyword_args: dict, the wrap's parameters for the recipes
    :param argnames: list of str, the recipe's arguments (select.parse_args)

    :return: Instrument
    """
    from lbl.core import parameters
    names = {key.upper() for key in parameters.params}
    args = select.parse_args(argnames,
                             dict({k: v for k, v in keyword_args.items()
                                   if k.upper() in names}, **kwargs),
                             '', parse=False)
    return select.load_instrument(args)


def missing_for_compute(keyword_args, **kwargs):
    """What lbl_compute will look for and not find: the templates of the
    science object and of the comparison (a vetted one is fetched by
    lbl_compute itself) and the comparison's mask, by the paths LBL's
    instrument class gives them, as lbl_compute's own setup asks them.
    ([objects whose template is missing], whether the mask is)."""
    inst = instrument_of(keyword_args, lbl_compute.ARGS_COMPUTE, **kwargs)
    data_dir = inst.params['DATA_DIR']
    template_dir = os.path.join(data_dir, inst.params['TEMPLATE_SUBDIR'])
    mask_dir = os.path.join(data_dir, inst.params['MASK_SUBDIR'])
    model_dir = os.path.join(data_dir, 'models')
    templates = []
    for tkind, objname in (('science', inst.params['OBJECT_SCIENCE']),
                           ('comparison', inst.params['OBJECT_COMPARISON'])):
        if vetted.is_vetted(objname) or objname in templates:
            continue
        path = inst.template_file(template_dir, tkind, required=False)
        if not os.path.exists(path):
            templates.append(objname)
    mask = inst.mask_file(model_dir, mask_dir, required=False)
    return templates, not os.path.exists(mask)


def template_of(data_dir: str, objname: str, instrument: str):
    """The template LBL made of an object, for the report to say whether it
    was made on known orbits (PLANETS). Its name depends on the instrument
    (LBL_Template_<object>_nirps_he.fits, Template_<object>_HARPS_ESO.fits...)
    so it is looked for; the templates of the objects made from this one
    (<object>_pca2d..., <object>_tc) are not it. None if there is none.
    A vetted template's is in models/template_<INSTRUMENT>_<DATA_SOURCE>
    (lbl.core.vetted)."""
    folders = [os.path.join(data_dir, 'templates')] + sorted(glob.glob(
        os.path.join(data_dir, 'models', 'template_{0}_*'.format(
            str(instrument).upper()))))
    pattern = re.compile(r'^(LBL_)?Template_{0}_(.+)\.fits$'.format(
        re.escape(str(objname))))
    found = []
    for folder in folders:
        for name in (os.listdir(folder) if os.path.isdir(folder) else []):
            match = pattern.match(name)
            if match and not match.group(2).startswith(('pca2d', 'tc_',
                                                        'tc.')):
                found.append(os.path.join(folder, name))
    if not found:
        return None
    # the instrument's own, else the most recent
    mine = [path for path in found
            if str(instrument).lower() in os.path.basename(path).lower()]
    return max(mine or found, key=os.path.getmtime)
