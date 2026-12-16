"""PCA2D's passes as run from a wrap (lbl.recipes.lbl_wrap), each measured
by LBL: the first pass on the BERV alone, each next one following LBL's
velocities of the previous pass's corrected spectra, less their linear
dependence on the BERV (star_frame), until they settle (settled) or
max_passes is reached. A joint fit's measure of every object (joint_fit),
and one science object's whole preclean (preclean) are built here too, so
the wrap itself holds no PCA2D logic, only the call to preclean(...) and
the LBL step that measures each pass (injected as the
measure/run_lbl_steps callback, so this module never imports
lbl.recipes.lbl_wrap).

Created on 2026-12-15

@author: cook
"""
import json
import os
import shutil
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from lbl.core import base_classes
from lbl.core import io
from lbl.resources import lbl_misc
from lbl.science import wrap_steps

# =============================================================================
# Define variables
# =============================================================================
LblException = base_classes.LblException
LblPCA2DInsufficientRows = base_classes.LblPCA2DInsufficientRows
log = io.log
#: PCA2D's passes have settled when this share of an object's spectra
#:   changed, from one pass to the next, by less than PASS_NSIG times their
#:   uncertainty, the change of all of them aside (the template's frame)
PASS_FRAC = 0.95
PASS_NSIG = 1.0


# =============================================================================
# Define functions
# =============================================================================
def velocities(data_dir: str, objname: str,
               science_subdir: str = 'science'
               ) -> Dict[str, Tuple[float, float, float]]:
    """LBL's velocity of each spectrum of an object, from its velocity box
    (what lbl_compute wrote, 'lbl'): {file name: (v, err) [m/s]}, the
    spectra in its folder only (an entry of an earlier run's is not this
    pass's)"""
    from lbl.science import velocity_box
    folder = os.path.join(data_dir, science_subdir, objname)
    present = set(os.listdir(folder)) if os.path.isdir(folder) else set()
    box = velocity_box.read(data_dir, objname)
    out = dict()
    for key, entry in box['spectra'].items():
        if (entry.get('by') != 'lbl' or entry.get('v') is None
                or key not in present):
            continue
        err, berv = entry.get('err'), entry.get('berv')
        out[key] = (float(entry['v']),
                    float(err) if err is not None else np.nan,
                    float(berv) if berv is not None else np.nan)
    return out


def star_frame(found: Dict[str, Tuple[float, float, float]],
               name: str = '') -> Dict[str, float]:
    """PCA2D's star frame from LBL's velocities: {file name: km/s, less
    their median}, LESS THEIR LINEAR DEPENDENCE ON THE BERV: a star frame
    that moves with the BERV is the very confusion of the star's frame with
    the observer's, which PCA2D cannot tell apart, and makes worse at each
    pass (TOI-904, 14 NIRPS spectra over 1.8 km/s of BERV, its velocities
    after PCA2D correlated with the BERV at 0.77: followed as they were,
    LBL went from 21.1 to 44.7 m/s rms in 4 passes). A star's orbit is not
    a function of the BERV, and stays"""
    if len(found) < 3:
        return dict()
    keys = list(found)
    v = np.array([found[k][0] for k in keys])
    err = np.array([found[k][1] for k in keys])
    berv = np.array([found[k][2] if len(found[k]) > 2 else np.nan
                     for k in keys])
    good = np.isfinite(v) & np.isfinite(berv)
    if good.sum() >= 3 and np.ptp(berv[good]) > 0:
        weight = np.where(np.isfinite(err) & (err > 0), 1.0 / err, 1.0)
        slope, _ = np.polyfit(berv[good], v[good], 1, w=weight[good])
        before = float(np.std(v[good]))
        v = np.where(np.isfinite(berv), v - slope * (berv - np.median(
            berv[good])), v)
        msg = ('PCA2D: LBL\'s velocities of {0} less their dependence on '
               'the BERV ({1:+.2e} m/s per m/s), {2:.1f} to {3:.1f} m/s '
               'rms, for the star frame')
        margs = [name, slope, before, float(np.std(v[good]))]
        log.info(msg.format(*margs))
    median = float(np.nanmedian(v))
    # plain floats: the star frame goes into PCA2D's request (YAML)
    return {key: float(val - median) / 1000.0 for key, val in zip(keys, v)
            if np.isfinite(val)}


def settled(name: str, before: Dict[str, Tuple[float, float, float]],
           after: Dict[str, Tuple[float, float, float]],
           npass: int) -> bool:
    """Whether LBL's velocities of a corrected object settled from one pass
    to the next (PASS_FRAC within PASS_NSIG sigma, the change of all of them
    aside), said in the log"""
    keys = [k for k in after if k in before]
    dv = np.array([after[k][0] - before[k][0] for k in keys])
    err = np.array([after[k][1] for k in keys])
    ok = np.isfinite(dv) & np.isfinite(err) & (err > 0)
    if ok.sum() < 3:
        msg = ('PCA2D, pass {0}: fewer than 3 spectra of {1} measured '
               'by LBL in both passes: taken as settled')
        margs = [npass, name]
        log.warning(msg.format(*margs))
        return True
    common = float(np.median(dv[ok]))
    low, high = np.percentile(dv[ok] - common, [16, 84])
    frac = float(np.mean(np.abs(dv[ok] - common) < PASS_NSIG * err[ok]))
    msg = ('PCA2D, pass {0}: LBL\'s velocities of {1} changed by {2:.1f} '
           'm/s (half the 16-84 % range; all of them {3:+.1f} m/s), '
           '{4:.1f} % of them within {5:g} sigma ({6:.0f} % for settled)')
    margs = [npass, name, (high - low) / 2.0, common, 100 * frac,
             PASS_NSIG, 100 * PASS_FRAC]
    log.info(msg.format(*margs))
    return frac >= PASS_FRAC


def first_stamp(names: Dict[str, Tuple[str, str]]) -> Optional[str]:
    """The stamp of the request a correction was made (or kept) with, from
    its done.json (lbl_pca2d.STATES)"""
    from lbl.recipes import lbl_pca2d
    for corrected, _ in names.values():
        path = lbl_pca2d.STATES.get(corrected)
        if path and os.path.exists(path):
            with open(path, encoding='utf-8') as handle:
                return json.load(handle).get('stamp')
    return None


def run(runparams: Dict[str, Any], data_dir: str, pca2d_args: Dict[str, Any],
       comparisons: Dict[str, str], blazes: Dict[str, Tuple[Any, Any]],
       joint: bool,
       measure: Callable[..., Any]) -> Dict[str, Tuple[str, str]]:
    """The PCA2D correction of these objects, in passes, each measured by
    LBL: {object: (corrected object, its comparison)}.

    THE FIRST PASS IS ON THE BERV ALONE (with the known orbits, PLANETS):
    the velocities of the delivered spectra carry the tellurics' imprint
    where the star's lines cross them (the BERV crossing), and a star frame
    built on them copies it into the correction (TOI-904, 14 NIRPS
    spectra, 2026-11-24: LBL at 51 to 65 m/s rms after a correction on
    them, against 21 m/s on the BERV alone).

    EVERY NEXT PASS FOLLOWS LBL'S VELOCITIES of the previous pass's
    corrected spectra (each spectrum's, in the corrected object's velocity
    box), less their linear dependence on the BERV (star_frame): PCA2D's
    star component is then built where the star is, and the PCA does not
    take in part of a real signal. On the BERV alone it does: TOI-206, 130
    NIRPS spectra, a Keplerian of K = 100 m/s injected (2026-11-25): 95.2
    +- 2.7 m/s recovered after the first pass, 101.4 +- 2.5 after two;
    TOI-904 (the BERV's part followed too) ran away, 21.1 to 44.7 m/s rms
    in 4 passes, and stayed at 26.8 (19.3 robust, 18.3 after the first)
    without it. At least min_passes (PCA2D option, 2) and never more than
    max_passes (2, which wins over min_passes), until LBL's velocities
    settle (settled: PASS_FRAC of every object's spectra within PASS_NSIG
    sigma of the previous pass's), whatever SMALL_RV_SHIFT says (it decides
    how the corrected spectra's template is made). Each pass's
    corrected spectra replace the previous pass's, which are deleted (and
    the cubes of passes after the first, made on velocities no other run
    has): intermediates of this run.

    measure(delivered, corrected, comparison) runs LBL's steps on a pass's
    corrected spectra, without a report. A correction kept as it is
    (SKIP_LBL_PCA2D True, or the last pass of passes an earlier run started
    with the same request, settled or as many as max_passes:
    lbl_pca2d.KEPT_PASSES) is measured once, no other pass made."""
    from lbl.recipes import lbl_pca2d
    objects = list(comparisons)
    switches, _ = lbl_pca2d.settings(pca2d_args.get('pca2d'),
                                     pca2d_args.get('report', True))
    least, most = lbl_pca2d.passes_range(switches)
    cache = os.path.join(data_dir, 'pca2d', 'cache')

    def correct(velocities_from: Dict[str, Optional[Dict[str, float]]],
               **kwargs: Any) -> Dict[str, Tuple[str, str]]:
        if joint:
            return lbl_pca2d.joint(objects=objects, comparisons=comparisons,
                                   velocities_from=velocities_from,
                                   **pca2d_args, **kwargs)
        name = objects[0]
        return {name: lbl_pca2d.main(object_science=name,
                                     object_comparison=comparisons[name],
                                     velocities_from=velocities_from,
                                     **pca2d_args, **kwargs)}

    def cubes() -> Set[str]:
        return set(os.listdir(cache)) if os.path.isdir(cache) else set()
    if most == 1:
        log.info('PCA2D in one pass (max_passes = 1), on the BERV alone')
    else:
        asked, until = '{0} passes (max_passes)'.format(most), ''
        if least < most:
            asked = '{0} to {1} passes (min_passes, max_passes)'.format(
                least, most)
            until = ', until they settle'
        msg = ('PCA2D in {0}: the first on the BERV alone, each next one '
               'following LBL\'s velocities of the previous one\'s '
               'corrected spectra{1}')
        margs = [asked, until]
        log.info(msg.format(*margs))
    velocities_from: Dict[str, Optional[Dict[str, float]]] = {
        name: None for name in objects}
    previous: Dict[str, Dict[str, Tuple[float, float, float]]] = dict()
    first, names = None, dict()
    for npass in range(1, most + 1):
        before = cubes()
        msg = 'PCA2D, pass {0}: the star frame {1}'
        margs = [npass, 'on the BERV alone' if npass == 1 else
                 'follows LBL\'s velocities of pass {0}\'s corrected '
                 'spectra'.format(npass - 1)]
        log.info(msg.format(*margs))
        try:
            names = correct(velocities_from, first=first,
                            discard_previous=npass > 1)
        except LblPCA2DInsufficientRows as exc:
            # too little data for the configured n_star/n_earth: not a
            #   configuration or reading error, so the wrap proceeds with
            #   the delivered, uncorrected spectra rather than stopping
            wmsg = ('PCA2D: {0} NOT corrected ({1}); proceeding WITHOUT'
                   ' PCA2D on the delivered spectra')
            wargs = [', '.join(objects), exc]
            log.warning(wmsg.format(*wargs))
            return {name: (name, comparisons[name]) for name in objects}
        if first is None:
            # the request of the first pass, which the next ones belong to
            first = first_stamp(names)
        for name in objects:
            measure(name, *names[name])
        # the cubes of this pass (velocities no other run has): deleted
        if npass > 1:
            for entry in sorted(cubes() - before):
                path = os.path.join(cache, entry)
                if entry.startswith('cube_') and os.path.isdir(path):
                    size = lbl_pca2d.size_of(path)
                    shutil.rmtree(path)
                    msg = ('PCA2D: the cube of pass {0} deleted ({1:.1f} '
                           'GB), made on its velocities alone')
                    margs = [npass, size / 1e9]
                    log.info(msg.format(*margs))
        kept = [lbl_pca2d.KEPT_PASSES.pop(names[n][0], None) for n in objects]
        if npass == 1 and (pca2d_args.get('skip') is True
                           or all(k is not None for k in kept)):
            log.info('PCA2D: the correction on disk is kept as it is: no '
                     'other pass')
            return names
        current = {name: velocities(
            data_dir, names[name][0],
            pca2d_args.get('science_subdir', 'science')) for name in objects}
        if any(len(found) < 3 for found in current.values()):
            msg = ('PCA2D: no LBL velocities of the corrected spectra '
                   'to follow (RUN_LBL_COMPUTE off?): pass {0} is '
                   'kept')
            margs = [npass]
            log.warning(msg.format(*margs))
            lbl_pca2d.mark_passes([names[n][0] for n in objects], npass,
                                  False)
            return names
        has_settled = npass > 1 and all(
            [settled(name, previous[name], current[name], npass)
             for name in objects])
        if npass >= least and has_settled:
            # this line's start is what the window looks for (lbl_gui's
            #   runner drops the passes it planned beyond it)
            msg = 'PCA2D: LBL\'s velocities settled after {0} passes'
            margs = [npass]
            log.info(msg.format(*margs))
            lbl_pca2d.mark_passes([names[n][0] for n in objects], npass,
                                  True)
            return names
        if npass == most:
            break
        previous = current
        velocities_from = {name: star_frame(current[name], name)
                           for name in objects}
    if most > 1:
        msg = ('PCA2D: LBL\'s velocities not settled after {0} passes '
               '(max_passes): the last is kept. A higher max_passes '
               'makes more')
        margs = [most]
        log.warning(msg.format(*margs))
    lbl_pca2d.mark_passes([names[n][0] for n in objects], most, False)
    return names


def joint_fit(runparams: Dict[str, Any], object_sciences: List[str],
             data_types: List[str], object_comparisons: List[str],
             pca2d_args: Dict[str, Any], run_lbl_steps: Callable[..., Any],
             keyword_args: Dict[str, Any], instrument: str, data_dir: str,
             data_source: str, blaze_corrs: List[Any],
             blaze_files: List[Any],
             object_teffs: Optional[List[Any]] = None
             ) -> Dict[str, Tuple[str, str]]:
    """The joint pca2d correction of every science object of this wrap.

    Not after the telluric cleaning: that is done one object at a time inside
    the loop, so the other objects would not be cleaned yet when the joint
    fit needs them all. Clean them first, in a wrap without PCA2D.

    :param run_lbl_steps: the wrap's own step runner (lbl_wrap._lbl_steps),
                          injected so this module never imports
                          lbl.recipes.lbl_wrap
    """
    olen = len(object_sciences)
    objects, comparisons, blazes, teffs = [], dict(), dict(), dict()
    for num in range(olen):
        wkargs = dict(iteration=num, length=olen)
        if lbl_misc.wraplistcheck(data_types, 'DATA_TYPES',
                                  **wkargs) != 'SCIENCE':
            continue
        objects.append(object_sciences[num])
        comparisons[object_sciences[num]] = lbl_misc.wraplistcheck(
            object_comparisons, 'OBJECT_COMPARISON', **wkargs)
        blazes[object_sciences[num]] = (
            lbl_misc.wraplistcheck(blaze_corrs, 'BLAZE_CORRECTED', **wkargs),
            lbl_misc.wraplistcheck(blaze_files, 'BLAZE_FILE', **wkargs))
        teffs[object_sciences[num]] = lbl_misc.wraplistcheck(
            object_teffs, 'OBJECT_TEFF', **wkargs)
    if len(objects) < 2:
        emsg = ('LBL_WRAP ERROR: PCA2D joint=True needs two science objects '
                'or more, there is {0}')
        raise LblException(emsg.format(', '.join(objects)))
    def measure(delivered: str, corrected: str, comparison: str) -> None:
        run_lbl_steps(runparams=runparams, keyword_args=keyword_args,
                      instrument=instrument, data_dir=data_dir,
                      data_source=data_source, data_type='SCIENCE',
                      object_science=corrected, object_comparison=comparison,
                      object_teff=teffs[delivered],
                      blaze_corr=blazes[delivered][0],
                      blaze_file=blazes[delivered][1], report=False)
    return run(runparams, data_dir, pca2d_args, comparisons, blazes,
              joint=True, measure=measure)


def preclean(runparams: Dict[str, Any], keyword_args: Dict[str, Any],
             instrument: str, data_dir: str, data_source: str,
             object_science: str, object_comparison: str,
             steps: Dict[str, Any], object_sciences: List[str],
             data_types: List[str], object_comparisons: List[str],
             blaze_corrs: List[Any], blaze_files: List[Any],
             object_teffs: Optional[List[Any]], olen: int,
             pca2d_joint: Optional[Dict[str, Tuple[str, str]]],
             measured: Set[str],
             run_lbl_steps: Callable[..., Any]
             ) -> Optional[Dict[str, Tuple[str, str]]]:
    """The PCA2D preclean of one science object: its corrected spectra are
    a science object of their own, <object>_pca2d (an optical instrument's
    is <object>_tc_pca2d, after the telluric cleaning), and every LBL step
    below measures that one.

    :param steps: dict, the wrap's keyword arguments to run_lbl_steps,
                  already holding this iteration's blaze_corr and
                  blaze_file
    :param pca2d_joint: dict or None, the joint pca2d correction so far,
                        {object: (corrected, comparison)}; made here, once,
                        at the first object needing it (pca2d['joint'])
    :param measured: set, mutated in place, the objects LBL has measured as
                     delivered (PCA2D compare)
    :param run_lbl_steps: the wrap's own step runner (lbl_wrap._lbl_steps),
                          injected so this module never imports
                          lbl.recipes.lbl_wrap

    :return: pca2d_joint, unchanged or just made
    """
    from lbl.recipes import lbl_pca2d
    pca2d = runparams['PCA2D']
    delivered = object_science
    # THE DELIVERED SPECTRA ARE MEASURED AS WITH SMALL_RV_SHIFT TRUE,
    #   whatever it says: their velocities carry the tellurics' imprint
    #   where the star's lines cross them, which a template iterating on
    #   them takes in, and a star frame built on them copies into
    #   PCA2D's correction (TOI-904, NIRPS, 2026-11-24: 51 to 65 m/s rms
    #   after PCA2D, against 21 with the BERV alone). False applies once
    #   PCA2D has corrected them (run)
    delivered_steps = dict(
        steps, keyword_args=wrap_steps.as_delivered(keyword_args))
    # the delivered object measured first, so that the report can set its
    # velocities beside the corrected ones (PCA2D compare=True). Measured
    # only: ONE REPORT per star, the corrected one's below, whose own pages
    # hold the delivered velocities; a second PDF beside it
    # (<object>_<template>.pdf next to <object>_pca2d_<template>.pdf) only
    # confused
    if lbl_pca2d.compare(pca2d) and object_science not in measured:
        run_lbl_steps(object_science=object_science,
                      object_comparison=object_comparison,
                      report=False, **delivered_steps)
        measured.add(object_science)
    # A JOINT FIT: every other star measured as delivered too, BEFORE it,
    #   since a star whose OBJECT_COMPARISON is another star needs its
    #   velocity against that template to place it (lbl_pca2d
    #   star_template); their own iterations then skip that pass
    joint = isinstance(pca2d, dict) and pca2d.get('joint')
    if (joint and pca2d_joint is None and lbl_pca2d.compare(pca2d)
            and not runparams['RUN_LBL_TELLUCLEAN']):
        for other in range(olen):
            if object_sciences[other] in measured:
                continue
            kw_other = dict(iteration=other, length=olen)
            if lbl_misc.wraplistcheck(data_types, 'DATA_TYPES',
                                      **kw_other) != 'SCIENCE':
                continue
            steps_other = dict(
                delivered_steps,
                object_teff=lbl_misc.wraplistcheck(
                    object_teffs, 'OBJECT_TEFF', **kw_other),
                blaze_corr=lbl_misc.wraplistcheck(
                    blaze_corrs, 'BLAZE_CORRECTED', **kw_other),
                blaze_file=lbl_misc.wraplistcheck(
                    blaze_files, 'BLAZE_FILE', **kw_other))
            run_lbl_steps(object_science=object_sciences[other],
                          object_comparison=lbl_misc.wraplistcheck(
                              object_comparisons, 'OBJECT_COMPARISON',
                              **kw_other), report=False, **steps_other)
            measured.add(object_sciences[other])
    pca2d_args = dict(instrument=instrument, data_dir=data_dir,
                      data_source=data_source, pca2d=pca2d,
                      input_file=runparams.get('INPUT_FILE'),
                      science_subdir=runparams.get('SCIENCE_SUBDIR',
                                                   'science'),
                      report=runparams.get('REPORT', True),
                      skip=runparams['SKIP_LBL_PCA2D'],
                      planets=bool(runparams.get('PLANETS', False)))
    if joint:
        # every science object against ONE observer basis, done once, at
        # the first of them
        if pca2d_joint is None:
            pca2d_joint = joint_fit(
                runparams, object_sciences, data_types, object_comparisons,
                pca2d_args, run_lbl_steps, keyword_args, instrument,
                data_dir, data_source, blaze_corrs, blaze_files,
                object_teffs)
        object_science, object_comparison = pca2d_joint[object_science]
    else:
        def measure(_delivered: str, corrected: str,
                   comparison: str) -> None:
            run_lbl_steps(object_science=corrected,
                          object_comparison=comparison, report=False,
                          **steps)
        object_science, object_comparison = run(
            runparams, data_dir, pca2d_args,
            {object_science: object_comparison},
            {object_science: (steps['blaze_corr'], steps['blaze_file'])},
            joint=False, measure=measure)[object_science]
    # LBL measured the last pass's corrected spectra (run): its report
    #   alone
    lbl_report = run_lbl_steps(object_science=object_science,
                               object_comparison=object_comparison,
                               **wrap_steps.report_only(steps))
    # ONE REPORT: pca2d's (the star, delivered against corrected, the river
    # plots, the components...) followed by LBL's own pages
    if runparams.get('REPORT', True) and runparams['RUN_LBL_COMPILE']:
        lbl_pca2d.report(data_dir=data_dir, delivered=delivered,
                         corrected=object_science, lbl_report=lbl_report)
    return pca2d_joint
