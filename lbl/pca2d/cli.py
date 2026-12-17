"""The one command.

    lbl_pca2d --object NAME --instrument INSTRUMENT --data-source SOURCE

That is the whole interface. The object names a folder under the input root,
the instrument and its data source are LBL's names for them (as a wrap's
INSTRUMENT and DATA_SOURCE, or lbl.instrument and lbl.data_source in the
configuration), and everything else comes in layers: the configuration's
general block, what belongs to that instrument (the PCA2D_* parameters of
its LBL class), and what belongs to that target (`objects:`).

Two roots, both in the config and both overridable for one run:

    input.directory    read from <root>/<object>/, never written to
    output.directory   written to <root>/<object>/<M>-<N>/, never read from

Four stages, in order, each skippable and each announcing how long it took:

    cube      the spectra registered onto one log-uniform grid
    fit       the two-frame decomposition, star frame and observer frame
    figures   one multipage PDF, parameters first, then every plot
    correct   the observer block divided out, written as t.fits
    lbl       both sets of spectra handed to LBL, delivered and corrected, as
              two objects in one tree. Prepared by default and run when asked.

Nothing is silent. A run takes tens of minutes and the difference between a
working one and a wedged one has to be visible from across the room.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import glob
import os
import re
import shlex
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from lbl.core.base_classes import LblPCA2DException

from .config import (VARIANT_META, cache_key, lbl_directory, load_config,
                     read_yaml, resolve_highpass, spectra_dir)
from .logger import log
from .progress import human, stage

STAGES = ('cube', 'fit', 'figures', 'correct', 'lbl')


#: The settings the window can change that are CONFIG keys, and the flag each
#: one travels under, so that every value set in the window reaches the run.
#: A flag also means a run's own log records what it was asked, which a
#: config file edited afterwards does not.
SETTING_FLAGS = (
    ('--weight', 'correct.weight', str,
     "the metric the correction's amplitudes are measured in: 'flux', every"
     " sample as the fit saw it, or 'velocity', each weighted by the"
     " star's own"
     ' derivative there, (dT/dv)^2. It implies a refit of the amplitudes'),
    ('--velocity-term', 'twoframe.velocity_term', 'bool',
     'fit one velocity per exposure beside the components'),
    ('--iters', 'twoframe.iters', int, 'sweeps at most'),
    ('--shrink', 'correct.shrink', 'bool',
     'divide each observer component out only where it is significant'),
    ('--nsig-cut', 'correct.nsig_cut', float,
     'NaN every sample whose residual, panel 5, is beyond this many running'
     ' robust sigmas; 0 or nothing leaves them all in'),
    ('--excursion-nsig', 'correct.excursion_nsig', float,
     'flag every window of the residual, up to --excursion-elements wide,'
     ' whose aggregate significance is beyond this; 6 is four independent'
     ' pixels at 3 sigma'),
    ('--excursion-elements', 'correct.excursion_elements', float,
     'how wide those windows go, in resolution elements of the instrument'),
    ('--weight-floor', 'correct.weight_floor', float,
     'NaN where the loop down-weighted the sample below this fraction of its'
     " nominal weight: the fit's weight is the mask"),
    ('--bias-nsig', 'correct.bias_nsig', float,
     'drop from every exposure the columns whose MEAN residual over the'
     " exposures exceeds this many sigmas: what is anchored in the observer's"
     ' frame and has a sign'),
    ('--bias-elements', 'correct.bias_elements', float,
     'the width over which that mean is summed, in resolution elements'),
    ('--excess-nsig', 'correct.excess_nsig', float,
     'drop from every exposure the observer columns whose scatter over the'
     ' exposures is this many sigmas above the noise'),
    ('--excess-chi2', 'correct.excess_chi2', float,
     'and whose windowed chi2 is above this'),
    ('--excess-elements', 'correct.excess_elements', float,
     'the width that scatter is averaged over, in resolution elements'),
    ('--column-frac', 'correct.column_frac', float,
     'with --column-chi2: drop an observer column from every exposure when'
     ' more than this fraction of them is clipped there'),
    ('--column-chi2', 'correct.column_chi2', float,
     "and the survivors' reduced chi2 is still above this; noise gives 0.97"
     ' after a 3 sigma clip'),
    ('--high-pass', 'highpass.width_kms', float,
     'the Savitzky-Golay high pass, in km/s'),
    ('--dv', 'domain.dv', float, 'the grid step, in km/s'),
    ('--nightly-stack', 'input.nightly_stack', str,
     'coadd each night: true, false, or auto'),
    ('--bundle-minutes', 'input.bundle_minutes', float,
     'cut each night into bundles of at most this many minutes, each its own'
     ' row of the fit (only with stacking)'),
    ('--bundle-berv', 'input.bundle_berv', float,
     'or of at most this BERV range, in km/s'),
    ('--bundle-max', 'input.bundle_max', int,
     'or of at most this many exposures'),
    # the LBL page of the window
    ('--lbl-dir', 'lbl.directory', str,
     "LBL's own tree (its DATA_DIR). Default: <output root>/lbl"),
    ('--lbl-link', 'lbl.link', ('symlink', 'copy'),
     "how the spectra get into LBL's science folders"),
    ('--lbl-run', 'lbl.run', 'bool', 'run LBL, which is hours'),
    ('--lbl-prepare', 'lbl.prepare', 'bool',
     "write LBL's config and its run script"),
    ('--lbl-before', 'lbl.before', 'bool',
     'measure the delivered spectra too'),
    ('--lbl-after', 'lbl.after', 'bool', 'measure the corrected spectra'),
    ('--lbl-star-template', 'lbl.star_template', 'bool',
     "measure the corrected spectra against the fit's star"),
    ('--lbl-strpca', 'lbl.strpca', 'bool',
     'star components past the first as RESPROJ tables'),
    ('--lbl-suffix', 'lbl.suffix', str,
     "the corrected object's name after the target's; {tag} is the counts"),
    ('--lbl-teff', 'lbl.teff', str, 'auto, or a temperature in K'),
    ('--lbl-template', 'lbl.template', str,
     "another object's template for both (OBJECT_COMPARISON)"),
    ('--lbl-steps', 'lbl.steps', 'list',
     "LBL's steps, comma separated: template,mask,compute,compile"),
)


def add_setting_flags(parser: argparse.ArgumentParser
                      ) -> argparse.ArgumentParser:
    """Give the parser one flag per config key the window can change."""
    for flag, path, kind, help_text in SETTING_FLAGS:
        if kind == 'bool' or isinstance(kind, tuple):
            parser.add_argument(
                flag, dest=flag[2:].replace('-', '_'),
                choices=('true', 'false') if kind == 'bool' else kind,
                default=None,
                help='{0} (config {1})'.format(help_text, path))
        elif kind == 'list':
            parser.add_argument(
                flag, dest=flag[2:].replace('-', '_'),
                default=None, metavar='A,B',
                help='{0} (config {1})'.format(help_text, path))
        else:
            parser.add_argument(
                flag, dest=flag[2:].replace('-', '_'),
                type=kind, default=None,
                help='{0} (config {1})'.format(help_text, path))
    return parser


def apply_setting_flags(config: Dict[str, Any],
                        args: argparse.Namespace) -> Dict[str, Any]:
    """Put what the command line said into the resolved configuration, and
    leave that configuration resolved.

    The second half is not decoration. load_config DERIVES highpass.window from
    highpass.width_kms and the grid step; two of these flags, --dv and
    --high-pass, are exactly the two numbers it derived it from. Written in
    here and left at that, the window would keep the value the file's dv gave
    it, while every stage reads the config this run writes and derives it
    again, at the dv that ran. The window is hashed into the cube's cache key
    and the width is not, so the run then had TWO keys: the cube stage built
    cache/cube_..._3e01c018993b and the fit opened cache/cube_..._4e793f8df25f,
    which nothing had ever written. A resolved configuration has to be a fixed
    point of reading it back, or the stages are not looking at one run.
    """
    said = []
    for flag, path, kind, _help in SETTING_FLAGS:
        value = getattr(args, flag[2:].replace('-', '_'), None)
        if value is None:
            continue
        if kind == 'bool':
            value = str(value).lower() == 'true'
        elif kind == 'list':
            value = [part for part in str(value).replace(',', ' ').split()]
        section, key = path.split('.')
        config.setdefault(section, {})[key] = value
        said.append('{0} = {1}'.format(path, value))
    if said:
        log('from the command line: {0}'.format(', '.join(said)), 'value')
        # what a stage reading this configuration back would derive, derived
        # here instead: the file's own highpass section is what it would see
        resolve_highpass(config, dict(config['highpass']))
    return config


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    formatter_class = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(prog='lbl_pca2d', description=__doc__,
                                     formatter_class=formatter_class)
    parser.add_argument('--object', default=None, metavar='NAME',
                   help='the target, and the name of its directory under'
                        ' --data-dir. Case matters: it is also the key looked'
                        ' up under `objects:` in the config. Required unless'
                        ' --objects names several')
    parser.add_argument('--config', default='config.yaml',
                   help='default: config.yaml beside the repository root')
    parser.add_argument('--data-dir', default=None, metavar='DIR',
                   help='override input.directory from the config. It is the'
                        ' input ROOT: spectra are read from <DIR>/<object>/')
    parser.add_argument('--out-dir', default=None, metavar='DIR',
                   help='override output.directory from the config. It is the'
                        ' output ROOT: everything a run writes lands in'
                        ' <DIR>/<object>/<M>-<N>/')
    parser.add_argument('--fits-dir', default=None, metavar='DIR',
                   help="override output.fits_directory: the disk a run's"
                        ' products are KEPT on, each run folder being one link'
                        ' to it. Empty keeps everything under the output root.'
                        ' A path that is not there stops the run rather than'
                        ' quietly filling the internal disk')
    add_setting_flags(parser)
    parser.add_argument('--no-fits-dir', action='store_true',
                   help='keep everything under the output root, whatever the'
                        ' config says: the window sends this when its products'
                        ' field is empty, so that an empty field is a decision'
                        ' and not a silence')
    parser.add_argument('--stages', default=','.join(STAGES),
                   help='comma-separated subset of {0}, in this order'
                        .format(','.join(STAGES)))
    parser.add_argument('--instrument', default=None,
                   help="LBL's name for the instrument, as a wrap's"
                        ' INSTRUMENT (default: lbl.instrument of the config).'
                        " It selects LBL's class, which reads the files and"
                        ' gives every instrument-dependent setting')
    parser.add_argument('--data-source', default=None,
                   help="the data source, as a wrap's DATA_SOURCE (default:"
                        ' lbl.data_source of the config)')
    parser.add_argument('--n-star', type=int, default=None,
                   help="the star's spectra, the template included: 1 is the"
                        ' template alone, not adjusted in depth; 2 adds one'
                        ' star-frame component with a free amplitude, never'
                        ' divided out. 0 is not a fit')
    parser.add_argument('--n-earth', type=int, default=None)
    parser.add_argument('--min-rjd', type=float, default=None, metavar='RJD',
                   help='keep only exposures from this date on (reduced Julian'
                        ' date, BJD - 2400000). quality.min_rjd for one run:'
                        ' what is excluded is neither fitted nor corrected')
    parser.add_argument('--max-rjd', type=float, default=None, metavar='RJD',
                   help='and only up to this one. The pair cuts a campaign to'
                        ' a season, which is what the barycentric coverage'
                        ' sometimes asks for (docs/options.md)')
    parser.add_argument('--windows', nargs='+', default=None,
                   help='centre:width in nm; default is the list in the'
                        ' config')
    parser.add_argument('--rebuild-cube', action='store_true',
                   help='ignore any cached cube for this configuration')
    parser.add_argument('--clean-cache', action='store_true',
                   help='empty the cache first: cubes, figure snippets and'
                        ' telluric maps, everything this package rebuilds on'
                        ' its own. With --dry-run it only lists what would go')
    parser.add_argument('--run-lbl', action='store_true',
                   help='have the lbl stage run LBL, not only prepare it.'
                        ' Hours. Same as lbl.run: true in the config')
    parser.add_argument('--objects', default=None, metavar='A,B,C',
                   help='fit these objects TOGETHER against one observer'
                        ' basis, each keeping its own star spectrum per'
                        ' order parity (pca2d.joint). The atmosphere and'
                        ' the instrument are the same for all of them;'
                        ' the stars, their BERV coverage and their'
                        ' systemic velocities are not, which is what'
                        ' makes the shared basis cleaner. Everything'
                        ' lands under <output root>/joint/<A+B+C>/, and each'
                        ' object is measured by LBL on its own')
    parser.add_argument('--name', default=None, metavar='NAME',
                   help='name this run. Its products go to <out root>/_NAME/'
                        ' and its LBL object is <object>_PCA2D_<M-N>_NAME, so'
                        ' two runs of the same objects at different settings'
                        ' never write into one folder nor under one LBL name.'
                        ' A run whose folder already holds a fit says so.'
                        ' `--name auto` names it after its targets and a hash'
                        ' of this whole command line, so that anything the'
                        ' command says - the roots, the counts, the stages,'
                        ' every LBL setting - makes it a different run')
    parser.add_argument('--variant', default=None, metavar='NAME',
                   help='variants/NAME.yaml, beside the config, on top of'
                        ' it: the nominal plus what the variant changes.'
                        ' Its products go to <output root>/_NAME and its'
                        ' LBL object is <object>_PCA2D_<M-N>_NAME, unless'
                        ' the file says otherwise; with reuse_fit it'
                        ' corrects an existing fit')
    parser.add_argument('--dry-run', action='store_true',
                   help='resolve everything, print the plan, touch nothing')
    # LBL's own call (lbl.recipes.lbl_pca2d): the corrected spectra go
    # straight into one of its science folders, under their own names, and
    # the folder they are read from is the object whatever the headers say
    parser.add_argument('--corrected-dir', default=None, metavar='DIR',
                   help="write the corrected spectra here rather than into"
                        " <run>/corrected; {object} is each object's name")
    parser.add_argument('--keep-names', action='store_true',
                   help="each corrected file under its source's own name")
    parser.add_argument('--residuals-dir', default=None, metavar='DIR',
                   help="also write the fit's residual of every exposure"
                        ' here (ln f - savgol(ln f) - the model, star and'
                        " observer, in the source's format and under its"
                        " name); {object} is each object's name")
    parser.add_argument('--any-object', action='store_true',
                   help="read every file of the object's folder, whatever"
                        ' its OBJECT and DRSOBJN say')
    args = parser.parse_args(argv)
    # NO config.yaml HERE, which is the case of anyone who installed LBL alone:
    # the nominal configuration that ships with it, rather than a stop
    if args.config == 'config.yaml' and not os.path.exists(args.config):
        args.config = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   'nominal.yaml')
        msg = 'no config.yaml here, so the nominal one: {0}'
        margs = [args.config]
        log(msg.format(*margs), "warn")
    return args


def load_variant(config_path: str,
                 name: Optional[str]) -> Optional[Dict[str, Any]]:
    """variants/<name>.yaml, beside the config file: the nominal plus what the
    variant changes. None when no variant is named."""
    if not name:
        return None
    path = os.path.join(os.path.dirname(os.path.abspath(config_path)),
                        'variants', '{0}.yaml'.format(name))
    if not os.path.exists(path):
        log('no variant {0}: there is no {1}'.format(name, path), 'error')
        raise SystemExit(2)
    with open(path, 'r', encoding='utf-8') as handle:
        return read_yaml(handle) or {}


def name_variant(config: Dict[str, Any], name: Optional[str],
                 variant: Optional[Dict[str, Any]],
                 out_dir: Optional[str] = None) -> str:
    """Where a variant's products go and what its LBL object is called, unless
    its file says: beside the nominal's, under the variant's name
    (outputs/_<variant> and <OBJECT>_PCA2D_<tag>_<variant>). Returns the
    output root the nominal's runs are under, where a reused fit is found."""
    root = config['output']['directory']
    if variant is None:
        return root
    if not out_dir and not (variant.get('output') or {}).get('directory'):
        config['output']['directory'] = os.path.join(root, '_' + str(name))
    if not (variant.get('lbl') or {}).get('suffix'):
        config['lbl']['suffix'] = '{0}_{1}'.format(
            config['lbl'].get('suffix') or '_PCA2D_{tag}', name)
    config['variant'] = dict(
        {'name': name},
        **{key: variant[key] for key in VARIANT_META if key in variant})
    return root


def window_label(args: argparse.Namespace) -> Optional[str]:
    """The name a date window gives itself when none was typed."""
    low = getattr(args, 'min_rjd', None)
    high = getattr(args, 'max_rjd', None)
    if low is None and high is None:
        return None
    return 'rjd{0}-{1}'.format(
        '{0:.0f}'.format(low) if low is not None else '',
        '{0:.0f}'.format(high) if high is not None else '')


def name_run(config: Dict[str, Any],
             args: argparse.Namespace) -> Optional[str]:
    """Give this run its own folder and its own LBL object, if it needs one.

    `--name` when it was typed, otherwise the date window's own label when one
    was given, and in both cases the hash of the command after it: two runs
    called `earth3` at different settings are two results, and two of them
    must not write into one folder nor under one LBL object name, since LBL
    globs its science folder and would measure the mixture without a word
    (the {tag} comment in config.yaml). `--name auto` is the hash with the
    targets in front of it and nothing typed.

    A folder `_<name>` that is already there is that run, and is used as it
    is: runs made before the names carried a hash stay where they are, and a
    resume lands where it left off. It is refused only when what is in it was
    made by another command (its own provenance says so).
    """
    from .naming import run_hash, run_name

    label = getattr(args, 'name', None) or window_label(args)
    if not label:
        return None
    stamp = run_hash(sys.argv[1:])
    if str(label).strip().lower() == 'auto':
        # the command itself, which is what makes this run a different result
        label = run_name(sys.argv[1:], getattr(args, 'objects', None)
                         or ([args.object] if getattr(args, 'object', None)
                             else []))
    label = re.sub(r'[^0-9A-Za-z._+-]', '_', str(label)).strip('_') or 'run'
    from .naming import label_with_hash
    root = config['output']['directory']
    label = older_run(root, label, stamp) or label_with_hash(label, stamp)
    config['output']['directory'] = os.path.join(
        config['output']['directory'], '_' + label)
    config['lbl']['suffix'] = '{0}_{1}'.format(
        config['lbl'].get('suffix') or '_PCA2D_{tag}', label)
    return label


def older_run(root: str, label: str, stamp: str) -> Optional[str]:
    """`label` when a run of that exact name is already on disk and is this
    one, else None.

    This one means: made by a command that hashed the same, or made by a
    version of PCA2D that did not record a hash.
    Anything else is another run that happened to be given the same name,
    and the hash is what keeps the two apart.
    """
    from . import runs as _runs

    folder = os.path.join(root, '_' + label)
    if not os.path.isdir(folder):
        return None
    found = [_runs.one(entry) for entry in _runs.folders(folder)]
    hashes = {(run['config'].get('provenance') or {}).get('run_hash')
              for run in found}
    if not hashes or hashes <= {None, '', stamp}:
        msg = ('the folder {0} is already there and is this run: it is used as'
               ' it is{1}')
        margs = [folder,
                 ', and was made before the names carried a hash'
                if hashes <= {None, ''} and hashes else '']
        log(msg.format(*margs), 'value')
        return label
    return None


def reused_fit(root: str, base: Any, object_name: str, tag: str) -> str:
    """The run folder a correction-only variant takes its fit from.

    `reuse_fit: nominal` is the unnamed root; anything else names a run, and
    a named run's folder is `_<name>`, which carries a hash after the name
    it was given. So a name matches the folder called exactly
    that, or the one called that plus a hash; a hash on its own matches the
    folder that ends with it; and a path is taken as given. The newest of
    what matches, since a scenario run twice is the same scenario.
    """
    base = str(base)
    if os.sep in base:                       # a folder, said in full
        here = base if os.path.isabs(base) else os.path.join(root, base)
        return (here if os.path.exists(os.path.join(here, 'fit.npz'))
                else os.path.join(here, object_name, tag))
    if base == 'nominal' and os.path.isdir(os.path.join(root, object_name)):
        return os.path.join(root, object_name, tag)
    here = []
    for name in sorted(os.listdir(root) if os.path.isdir(root) else []):
        if not name.startswith('_'):
            continue
        label = name[1:]
        if (label == base or label.startswith(base + '_')
                or label.endswith('_' + base)):
            folder = os.path.join(root, name, object_name, tag)
            if os.path.exists(os.path.join(folder, 'fit.npz')):
                here.append((os.path.getmtime(os.path.join(folder, 'fit.npz')),
                             folder))
    if here:
        return max(here)[1]
    # nothing yet: the name check_reused_fit will report as missing
    parent = root if base == 'nominal' else os.path.join(root, '_' + base)
    return os.path.join(parent, object_name, tag)


def check_reused_fit(plan: Dict[str, Any]) -> None:
    """Refuse a reused fit that is not there, or that was made from another
    cube than the one this variant's settings give."""
    fitdir = plan['fitdir']
    required = ('fit.npz', 'twoframe_components.fits',
               'resolved_config.yaml')
    for name in required:
        if not os.path.exists(os.path.join(fitdir, name)):
            msg = ('this variant reuses the fit in {0}, which has no {1}: run'
                   ' the variant it names first')
            margs = [fitdir, name]
            log(msg.format(*margs), 'error')
            raise SystemExit(2)
    base = cache_key(load_config(os.path.join(fitdir, 'resolved_config.yaml')))
    if base != plan['key']:
        msg = ('the fit in {0} was made from cube {1} and this variant\'s'
               ' settings give cube {2}: a variant repeats its base\'s cube'
               ' settings')
        margs = [fitdir, base, plan['key']]
        log(msg.format(*margs), 'error')
        raise SystemExit(2)


def run_tag(config: Dict[str, Any]) -> str:
    """s<M>-o<N>, and `v` when the velocity term is on: the name of a run,
    M the star's spectra with the template (n_star), N the observer
    components. The letters keep it apart from the older <K>-<N> tags, where
    K counted the free star components alone (M - 1)."""
    from .config import star_spectra
    return 's{0}-o{1}{2}'.format(
        star_spectra(config['twoframe']['n_star']),
        config['twoframe']['n_earth'],
        'v' if config['twoframe'].get('velocity_term', False) else '')


def without_object(config: Dict[str, Any]) -> Dict[str, Any]:
    """The config with the object taken out, so two objects built the same way
    give the same cube key.

    BOTH names of it: the folder and the name matched in the headers. They say
    which object a cube is of, never how it is built, so a target whose folder
    is named otherwise than its headers (<STAR>_<INSTRUMENT>) is built the
    same way as one whose folder is not. Left in, it would give that target a
    different shared key and a joint run would refuse the whole set.

    And the star's orbits and fitted velocities (registration.orbits,
    registration.velocities): they place ITS star's frame, one star at a time,
    and change nothing of the grid the rows share. Left in, one member with a
    known planet or a template's fitted velocities would make a joint run
    refuse the whole set.
    """
    other = copy.deepcopy(config)
    other['input']['object'] = ''
    other['input']['object_header'] = None
    registration = other.setdefault('registration', {})
    registration['orbits'] = []
    registration['velocities'] = {}
    return other


def joint_members(args: argparse.Namespace,
                  variant: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One entry per object of a joint run: its config, its spectra, its cube.

    Every object is resolved exactly as a solo run resolves it, so each keeps
    its own folder and its own cube; the joint fit adds the one basis they
    share. They must agree on the domain, the step and the high pass, or their
    rows could not sit on one grid.
    """
    members = []
    for name in args.objects:
        cfg = load_config(args.config, object_name=name,
                          data_dir=args.data_dir, out_dir=args.out_dir,
                          instrument=args.instrument,
                          data_source=getattr(args, 'data_source', None),
                          variant=variant)
        if getattr(args, 'no_fits_dir', False):
            cfg['output']['fits_directory'] = None
        elif getattr(args, 'fits_dir', None):
            cfg['output']['fits_directory'] = args.fits_dir
        if getattr(args, 'any_object', False):
            cfg['input']['object_header'] = '*'
        apply_setting_flags(cfg, args)
        # the joint config is a copy of the first member's, taken before a run
        # name moves its output directory, so the tree is resolved here
        cfg['lbl']['directory'] = lbl_directory(cfg)
        # the date window decides which exposures are IN THE CUBE, so it has to
        # be on every member's own configuration, not only on the joint copy
        # made from the first of them: set there alone, the member cubes would
        # have been built without it and the cut would have done nothing
        for key in ('min_rjd', 'max_rjd'):
            if getattr(args, key, None) is not None:
                cfg['quality'][key] = float(getattr(args, key))
        directory = spectra_dir(cfg)
        if not os.path.isdir(directory):
            msg = ('no directory {0}: {1} has no spectra under the input'
                   ' root')
            margs = [directory, name]
            log(msg.format(*margs), 'error')
            raise SystemExit(2)
        files = sorted(glob.glob(os.path.join(
            directory, cfg['input'].get('pattern', '*t.fits'))))
        # each star's own modes (HARPS: the fibre most of ITS files are in)
        from .readers import settle_drs_modes
        settle_drs_modes(cfg, files)
        key = cache_key(cfg)
        members.append({
            'object': name, 'config': cfg, 'directory': directory,
            'files': files,
            'key': key,
            'shared_key': cache_key(without_object(cfg)),
            'cube': os.path.join(
                cfg['output']['cache_directory'],
                'cube_{0}_{1}'.format(cfg['input']['format'], key)),
        })
    return members


def joint_plan(args: argparse.Namespace,
               variant: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The plan of a run that fits several objects against one observer
    basis."""
    from . import joint as _joint

    members = joint_members(args, variant)
    if len({member['shared_key'] for member in members}) > 1:
        mismatched = ', '.join(
            '{0} {1}'.format(member['object'], member['shared_key'])
            for member in members)
        emsg = ('these objects are not built the same way, so their rows '
                'cannot share a grid: {0}')
        eargs = [mismatched]
        log(emsg.format(*eargs), 'error')
        raise SystemExit(2)
    config = copy.deepcopy(members[0]['config'])
    # the same command-line overrides a solo run takes
    apply_setting_flags(config, args)
    config['lbl']['directory'] = lbl_directory(config)
    if args.n_star is not None:
        # the star's spectra with the template, as the user counts them;
        #   the configuration counts the free components
        from .config import free_star_components
        try:
            config['twoframe']['n_star'] = free_star_components(args.n_star)
        except LblPCA2DException as exc:
            log(str(exc), 'error')
            raise SystemExit(2)
    if args.n_earth is not None:
        config['twoframe']['n_earth'] = args.n_earth
    if args.windows:
        config['output']['windows'] = list(args.windows)
    if args.rebuild_cube:
        config['output']['reuse_cache'] = False
        for member in members:
            member['config']['output']['reuse_cache'] = False
    if args.run_lbl:
        config.setdefault('lbl', {})['run'] = True
    named = name_run(config, args)
    if named:
        msg = ('run named {0}: its own folder and its own LBL object,'
               ' since it fits and corrects its own set of exposures.'
               ' The six characters are'
               ' the hash of this command, with --stages, --dry-run,'
               ' --rebuild-cube, --clean-cache and --lbl-before left out of it,'
               ' so a run resumed keeps its name')
        margs = [named]
        log(msg.format(*margs), 'value')
    name = _joint.joint_name(args.objects)
    config['input']['object'] = name
    # a variant names its own folder and its own LBL objects here,
    # exactly as it does for a solo run (resolve). Without this, two
    # joint variants wrote into ONE folder and their corrected spectra
    # into ONE LBL science folder, where
    # LBL globs the folder and would have measured the mixture of two different
    # corrections without a word.
    # every member's known periods, not the first member's: one shared basis
    # must not vary at ANY of these stars' planet periods, and config is a copy
    # of member 0's, which would mark only the first star's
    periods = []
    for member in members:
        for planet in ((member['config'].get('target') or {})
                        .get('planets') or []):
            if planet not in periods:
                periods.append(float(planet))
    config.setdefault('target', {})['planets'] = sorted(periods)
    variant_name = getattr(args, 'variant', None)
    name_variant(config, variant_name, variant, args.out_dir)
    if variant and variant.get('reuse_fit'):
        msg = ('variant {0} asks to reuse a fit, which a joint run does not do:'
               ' it will fit these objects together from the cube')
        margs = [variant_name]
        log(msg.format(*margs), 'warn')
    # Its own LBL objects, so a joint measurement is never taken for a solo one
    # AND never for another joint one: the tag is the component counts, which
    # two joint runs of different object sets share. Without a stamp of the
    # set, A+B+C and A+B+C+D would both be A_PCA2D_<tag>_joint, and the second
    # would be handed the first's science folder and measured on its spectra.
    import hashlib as _hash
    stamp = _hash.sha1(
        '+'.join(sorted(args.objects)).encode()).hexdigest()[:4]
    config['lbl']['suffix'] = '{0}_joint{1}{2}'.format(
        config['lbl'].get('suffix') or '_PCA2D_{tag}',
        len(args.objects), stamp)
    tag = run_tag(config)
    outdir = os.path.join(config['output']['directory'], 'joint', name, tag)
    plan = {
        'config': config, 'objects': list(args.objects), 'members': members,
        'directory': ', '.join(member['directory'] for member in members),
        'files': [file_it for member in members
                  for file_it in member['files']],
        'key': members[0]['shared_key'], 'tag': tag, 'outdir': outdir,
        'corrdir': os.path.join(outdir, 'corrected'),
        'cube': _joint.cube_path(config['output']['cache_directory'],
                                 config['input']['format'],
                                 members[0]['shared_key'], args.objects),
    }
    plan['keep_names'] = bool(getattr(args, 'keep_names', False))
    for index, member in enumerate(members):
        member['star_group'] = 2 * index
        member['corrdir'] = (
            corrected_dir(args, member['object'], None)
            if getattr(args, 'corrected_dir', None)
            else os.path.join(plan['corrdir'], member['object']))
        member['resdir'] = residuals_dir(args, member['object'])
    return plan


def residuals_dir(args: argparse.Namespace,
                  object_name: str) -> Optional[str]:
    """Where an object's residuals go (--residuals-dir, {object} being its
    name), or None: none are written."""
    asked = getattr(args, 'residuals_dir', None)
    if not asked:
        return None
    return os.path.abspath(str(asked).replace('{object}', str(object_name)))


def corrected_dir(args: argparse.Namespace, object_name: str,
                  outdir: Optional[str]) -> str:
    """Where an object's corrected spectra go: --corrected-dir, {object} being
    its name, or the run's own corrected/ folder."""
    asked = getattr(args, 'corrected_dir', None)
    if asked:
        named = str(asked).replace('{object}', str(object_name))
        return os.path.abspath(named)
    return os.path.join(str(outdir), 'corrected')


def resolve(args: argparse.Namespace) -> Dict[str, Any]:
    """The config for this object, and where its pieces will land."""
    name = getattr(args, 'variant', None)
    variant = load_variant(args.config, name)
    config = load_config(args.config, object_name=args.object,
                         data_dir=args.data_dir, out_dir=args.out_dir,
                         instrument=args.instrument,
                         data_source=getattr(args, 'data_source', None),
                         variant=variant)
    if getattr(args, 'no_fits_dir', False):
        config['output']['fits_directory'] = None
    elif getattr(args, 'fits_dir', None):
        config['output']['fits_directory'] = args.fits_dir
    if getattr(args, 'any_object', False):
        config['input']['object_header'] = '*'
    # the root as the command line and the config gave it, before a variant or
    # a run name adds its own level: LBL's tree hangs off THIS one
    out_root = config['output']['directory']
    root = name_variant(config, name, variant, args.out_dir)
    directory = spectra_dir(config)
    if not os.path.isdir(directory):
        msg = ('no directory {0}. The object names a folder under the input'
               ' root, which is input.directory in {1} ({2}) unless --data-dir'
               ' overrides it.')
        margs = [directory, args.config, config['input']['directory']]
        log(msg.format(*margs), 'error')
        raise SystemExit(2)
    # what the command line said about the settings, before anything reads them
    apply_setting_flags(config, args)
    config['lbl']['directory'] = lbl_directory(config, out_root)
    if args.n_star is not None:
        # the star's spectra with the template, as the user counts them;
        #   the configuration counts the free components
        from .config import free_star_components
        try:
            config['twoframe']['n_star'] = free_star_components(args.n_star)
        except LblPCA2DException as exc:
            log(str(exc), 'error')
            raise SystemExit(2)
    if args.n_earth is not None:
        config['twoframe']['n_earth'] = args.n_earth
    for key in ('min_rjd', 'max_rjd'):
        if getattr(args, key, None) is not None:
            config['quality'][key] = float(getattr(args, key))
    named = name_run(config, args)
    if named:
        msg = ('run named {0}: its own folder and its own LBL object,'
               ' since it fits and corrects its own set of exposures.'
               ' The six characters are'
               ' the hash of this command, with --stages, --dry-run,'
               ' --rebuild-cube, --clean-cache and --lbl-before left out of it,'
               ' so a run resumed keeps its name')
        margs = [named]
        log(msg.format(*margs), 'value')
    if args.windows:
        config['output']['windows'] = list(args.windows)
    if args.rebuild_cube:
        # build it again AND keep it: the fit reads the cube from the cache,
        # so a rebuild that wrote nothing left the next stage with nothing
        config['output']['reuse_cache'] = False
    if args.run_lbl:
        config.setdefault('lbl', {})['run'] = True

    # `v` when the velocity term is on, so a run with it and a run without it
    # do not write into the same folder, and their LBL objects do not either.
    # Comparing the two is the reason the knob exists at all.
    tag = run_tag(config)
    # Everything this run writes hangs off one root, the corrected spectra
    # included: they used to land in a subfolder of the input directory, which
    # made the input tree both read and written and meant a shared or
    # read-only archive of spectra could not be used as it stands.
    outdir = os.path.join(config['output']['directory'], args.object, tag)
    files = sorted(glob.glob(os.path.join(
        directory, config['input'].get('pattern', '*t.fits'))))
    # the instrument modes kept, from groups (HARPS's two fibres) to the
    #   one most files are in, before the cube's key is taken
    from .readers import settle_drs_modes
    settle_drs_modes(config, files)
    plan: Dict[str, Any] = {
        'config': config,
        'directory': directory,
        'files': files,
        'key': cache_key(config),
        'tag': tag,
        'outdir': outdir,
        'corrdir': corrected_dir(args, args.object, outdir),
        'resdir': residuals_dir(args, args.object),
        'keep_names': bool(getattr(args, 'keep_names', False)),
    }
    plan['cube'] = os.path.join(
        config['output']['cache_directory'],
        'cube_{0}_{1}'.format(config['input']['format'], plan['key']))
    if variant and variant.get('reuse_fit'):
        plan['fitdir'] = reused_fit(root, variant['reuse_fit'],
                                    args.object, tag)
        refuse_to_overwrite_the_reused_fit(
            plan['outdir'], plan['fitdir'],
            (config.get('variant') or {}).get('name'), root)
    return plan


def refuse_to_overwrite_the_reused_fit(
        outdir: str, fitdir: str, name: Optional[str],
        root: Optional[str]) -> None:
    """Stop a variant that borrows a fit and would write over that run.

    Its corrected spectra would replace the ones the older run was measured
    on, under the same names, while its own LBL object stays separate: that
    run's velocities would no longer be the velocities of the files on disk.
    It happens with an explicit --out-dir, which overrides the `_<name>`
    folder name_variant gives a variant.
    """
    if os.path.abspath(outdir) != os.path.abspath(fitdir):
        return
    emsg = ('variant {0} reuses the fit in {1} and would write its own'
            ' corrected spectra into that same folder, over the ones the run'
            ' there was measured on. Leave --out-dir out, so the variant writes'
            ' to {2} instead, or give the variant its own'
            ' output.directory.')
    eargs = [name or '?', fitdir,
             os.path.join(root or 'outputs', '_' + str(name or 'variant'))]
    raise SystemExit(emsg.format(*eargs))


def announce(args: argparse.Namespace, plan: Dict[str, Any]) -> None:
    """Say what is about to happen, in the terms the config used."""
    cfg = plan['config']
    log('object      {0}'.format(args.object), 'value')
    msg = 'instrument  {0}   (named by lbl.instrument or --instrument)'
    margs = [cfg['input'].get('instrument', '?')]
    log(msg.format(*margs), 'value')
    msg = 'spectra     {0} files in {1}'
    margs = [len(plan['files']), plan['directory']]
    log(msg.format(*margs), 'value')
    source = ('measured, {0:.0f}% of the {1:.2f} km/s finest pixel;'
              ' domain.dv in the config is not used'.format(
                  100 * cfg['domain']['dv'] / cfg['domain']['pixel_dv'],
                  cfg['domain']['pixel_dv'])
              if cfg['domain'].get('pixel_dv') else 'domain.dv')
    msg = ('domain      {0:.1f} to {1:.1f} nm at {2:.2f} km/s per sample'
           '   ({3})')
    margs = [cfg['domain']['wave_min'], cfg['domain']['wave_max'],
             cfg['domain']['dv'], source]
    log(msg.format(*margs), 'value')
    from .config import describe_star
    msg = 'star        {0}'
    margs = [describe_star(cfg['twoframe']['n_star'])]
    log(msg.format(*margs), 'value')
    msg = 'observer    {0} components, divided out of the spectra{1}'
    margs = [
        cfg['twoframe']['n_earth'],
        ', FROZEN from {0}'.format(cfg['twoframe']['earth_basis'])
        if cfg['twoframe'].get('earth_basis') else '']
    log(msg.format(*margs), 'value')
    log('cube        {0}'.format(plan['cube']), 'value')
    log('outputs     {0}'.format(plan['outdir']), 'value')
    log('corrected   {0}'.format(plan['corrdir']), 'value')
    if plan.get('objects'):
        msg = ('objects     {0}, fitted together against ONE observer basis,'
               ' each with its own star spectrum per order parity')
        margs = [', '.join(plan['objects'])]
        log(msg.format(*margs), 'value')
    if cfg.get('variant'):
        fit_note = ("; the fit is {0}'s".format(plan['fitdir'])
                    if plan.get('fitdir') else '')
        msg = 'variant     {0}: variants/{1}.yaml on top of the config{2}'
        margs = [cfg['variant']['name'], cfg['variant']['name'], fit_note]
        log(msg.format(*margs), 'value')


def reuses_cache(plan: Dict[str, Any]) -> bool:
    """Whether a cube already on disk is read back rather than built again."""
    out = plan['config']['output']
    return bool(out['use_cache'] and out.get('reuse_cache', True))


def build_member_cube(plan: Dict[str, Any], member: Dict[str, Any],
                      build_main: Callable[..., Any]) -> None:
    """One object's own cube, from its own configuration written beside
    the run.

    The member's config is a file on disk before it is built, because that file
    is the recipe the cube carries (build.main copies it into the cube folder)
    and because a stage is handed a file, never a dictionary.
    """
    import yaml

    path = os.path.join(
        plan['outdir'], 'cube_config_{0}.yaml'.format(member['object']))
    with open(path, 'w', encoding='utf-8') as handle:
        yaml.safe_dump(member['config'], handle, sort_keys=False,
                       default_flow_style=False)

    msg = '  {0:<10s} {1} spectra of its own'
    margs = [member['object'], len(member['files'])]

    log(msg.format(*margs), 'info')

    bargs = ([] if plan['config']['output']['use_cache'] else ['--no-cache'])
    build_main([path, '--member'] + bargs)


def run_joint_cube(plan: Dict[str, Any],
                   build_main: Callable[..., Any]) -> None:
    """Each object's own cube, then the one cube their rows share."""
    from . import joint as _joint

    if reuses_cache(plan):
        why = cube_ready(plan['cube'])
        if why is None:
            msg = ('a joint cube for these objects and this configuration is'
                   ' already on disk, reusing it: {0}')
            margs = [plan['cube']]
            log(msg.format(*margs), 'warn')
            return
        if os.path.isdir(plan['cube']):
            msg = ('the joint cube at {0} is {1}, so it is built again rather'
                   ' than reused')
            margs = [plan['cube'], why]
            log(msg.format(*margs), 'warn')
    for member in plan['members']:
        if reuses_cache(plan):
            why = cube_ready(member['cube'])
            if why is None:
                msg = '{0:<10s} its own cube is already built: {1}'
                margs = [member['object'], member['cube']]
                log(msg.format(*margs))
                continue
            if os.path.isdir(member['cube']):
                msg = '  {0:<10s} its cube is {1}, building it again'
                margs = [member['object'], why]
                log(msg.format(*margs), 'warn')
        build_member_cube(plan, member, build_main)
    # Checked NOW, and not only when the loop decided what to build: the loop
    # skips a member whose cube is already there, and an hour later, when the
    # last member is finally built, that cube can be gone (a cache emptied
    # from the window's cleanup page while the run was going). There is one
    # thing to do about it, which is to build it again.
    for member in plan['members']:
        why = cube_ready(member['cube'])
        if why is None:
            continue
        msg = ('  {0:<10s} its cube is {1}, and it was there when this stage'
               ' began: something emptied the cache while the run was going.'
               ' Building it again')
        margs = [member['object'], why]
        log(msg.format(*margs), 'warn')
        build_member_cube(plan, member, build_main)
    _joint.build([member['cube'] for member in plan['members']],
                 [member['object'] for member in plan['members']],
                 plan['cube'], plan['written_config'])

#: the files a cube folder has to hold for anything to read it. `snippets` is
#: not one: it is a convenience for the figures and they redraw without it
CUBE_FILES = ('data.npy', 'grid.npy', 'sigma.npy', 'meta.fits')
#: the stages that open a cube. lbl works from the corrected files instead
NEEDS_CUBE = ('fit', 'figures', 'correct')
#: what the fit leaves behind, and which stage opens which. Deleting either is
#: the same trap as deleting a cube, one stage further along: reconstruct.py
#: raises a bare FileNotFoundError on twoframe_components.fits, and a missing
#: fit.npz puts sequence.py on the report's "what did not build" page instead
#: of drawing anything
FIT_FILES = {'figures': 'fit.npz', 'correct': 'twoframe_components.fits'}


def cubes_of(plan: Dict[str, Any]) -> List[Tuple[str, str]]:
    """[(what it is for, path)] of every cube a run reads, in that order.

    A joint run builds one cube per member and then the cube their rows share,
    and the joint one is the only thing the fit opens; the members' are read to
    make it. All of them are checked, because a member's cube missing is the
    same kind of surprise one stage later.
    """
    cubes = [('{0}, its own'.format(member['object']), member['cube'])
             for member in plan.get('members') or []]
    cubes.append((str(plan['config']['input'].get('object') or 'the run'),
                  plan['cube']))
    return cubes


def cube_ready(path: str) -> Optional[str]:
    """None when a cube can be read, otherwise why it cannot.

    The one place that decides whether a cube on disk counts as a cube. Every
    caller that was about to reuse one asks here: "is the folder there" is not
    the same question, and a cache emptied while a run was not looking can
    leave the folder and take data.npy with it. Reusing THAT reports a cube hit
    and then dies in np.load, which is worse than no cube at all.
    """
    if not os.path.isdir(path):
        return 'not there'
    gone = [filename for filename in CUBE_FILES
            if not os.path.exists(os.path.join(path, filename))]
    return 'incomplete, no ' + ', '.join(gone) if gone else None


def missing_cubes(plan: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    """[(what it is for, path, why)] of the cubes that are not usable."""
    out = []
    for what, path in cubes_of(plan):
        why = cube_ready(path)
        if why:
            out.append((what, path, why))
    return out


def missing_fit(plan: Dict[str, Any],
                wanted: Sequence[str]) -> List[Tuple[str, str, str]]:
    """[(stage, file, path)] of the fit products a stage would open and cannot.

    Nothing for a variant that reuses another run's fit: that fit is somewhere
    else and check_reused_fit is the one that looks for it.
    """
    if plan.get('fitdir'):
        return []
    out = []
    for stage, name in FIT_FILES.items():
        if stage not in wanted:
            continue
        path = os.path.join(plan['outdir'], name)
        if not os.path.exists(path):
            out.append((stage, name, path))
    return out


def check_cubes(plan: Dict[str, Any], wanted: List[str]) -> List[str]:
    """The cube half of check_inputs, kept apart because it is the older half.

    Returns the stage list to run. A cube that is not there is put back on the
    list of things to build, loudly: a cache deleted since the last run, with
    the cube stage unticked because it had always been cached before, would
    otherwise end in a FileNotFoundError out of np.load after the fit stage
    had already announced itself. There is exactly one thing to do about a
    missing cube, and it is to build it; the only choice is whether that is
    said out loud or found out from a traceback.
    """
    if not any(stage in wanted for stage in NEEDS_CUBE):
        return wanted
    gone = missing_cubes(plan)
    if not gone:
        return wanted
    for what, path, why in gone:
        msg = 'the cube for {0} is {1}: {2}'
        margs = [what, why, path]
        log(msg.format(*margs), 'warn')
    if 'cube' in wanted:
        msg = ('the cube stage is in this run, so {0} will be built before'
               ' anything reads them')
        margs = [len(gone)]
        log(msg.format(*margs), 'info')
        return wanted
    msg = ('the cube stage was not asked for, and {0} would open {1}. Building'
           ' {2} first: it reads every spectrum once and takes a few'
           ' minutes')
    margs = [', '.join(stage_it for stage_it in NEEDS_CUBE
                       if stage_it in wanted),
            'them' if len(gone) > 1 else 'it',
            'them' if len(gone) > 1 else 'it']
    log(msg.format(*margs), 'warn')
    return ['cube'] + list(wanted)


def rebuild_missing_cubes(plan: Dict[str, Any], stage_name: str) -> None:
    """A cube the next stage will open, gone since the run began: built again.

    check_inputs looks before anything runs, and the cube stage builds what was
    missing then. This is about the interval SINCE: a cache emptied while the
    run was going, from the window's cleanup page or --clean-cache or another
    run, takes cubes out from under the stage about to read them (between a
    joint run's member loop and its own joint build, for example), which would
    come out as a FileNotFoundError in np.load. There is one thing to do about
    a missing cube and it is to build it; the only choice is whether that is
    said or found out from a traceback.
    """
    gone = missing_cubes(plan)
    if not gone:
        return
    for what, path, why in gone:
        msg = '{0} is about to open the cube for {1} and it is {2}: {3}'
        margs = [stage_name, what, why, path]
        log(msg.format(*margs), 'warn')

    msg = ('it was there when this run started, so something emptied the cache'
           ' while the run was going. Building it again rather than stopping:'
           ' that reads every spectrum once')
    log(msg, 'warn')
    run_cube(plan)
    gone = missing_cubes(plan)
    if not gone:
        return
    if not plan['config']['output']['use_cache']:
        msg = ('output.use_cache is false, so the cube stage keeps nothing on'
               ' disk and there is nothing for {0} to open. Set it to true, or'
               ' run every stage in one go')
        margs = [stage_name]
        log(msg.format(*margs), 'error')
    else:
        msg = ('the cube is still not there after building it: {0}. Nothing'
               ' else here can fix that')
        margs = [', '.join(path_it for _what, path_it, _why in gone)]
        log(msg.format(*margs),'error')
    raise SystemExit(2)


def check_inputs(plan: Dict[str, Any], wanted: Sequence[str]) -> List[str]:
    """Before anything runs: everything a remaining stage will open, checked.

    The stages are a chain, cube to fit to figures and correct, and each link
    is skippable precisely so that work already done is not redone. That makes
    every link a place where a file can be gone and nobody notices until the
    stage that needs it opens it. Backwards along the chain: the fit's products
    first, so that putting the fit back is then itself checked for a cube.

    Not lbl: the one thing IT reads from an earlier stage is the corrected
    spectra, and lbl.prepare already says, in words, that it found none and
    what to run. A missing file that is already explained is not this
    function's business.
    """
    wanted = list(wanted)
    gone = missing_fit(plan, wanted)
    if gone and 'fit' not in wanted:
        for stage, name, path in gone:
            msg = '{0} would open {1} and it is not there: {2}'
            margs = [stage, name, path]
            log(msg.format(*margs), 'warn')
        wmsg = ('the fit stage was not asked for. Running it first: this is the'
                ' long one')
        log(wmsg, 'warn')
        wanted = ['fit'] + wanted
    elif gone:
        for stage, name, _path in gone:
            msg = "{0} needs {1}, which this run's fit stage will write"
            margs = [stage, name]
            log(msg.format(*margs), 'info')
    return check_cubes(plan, wanted)


def say_lbl_tree(plan: Dict[str, Any], dry_run: bool = False) -> None:
    """Where LBL will write, and whether the spectra will be linked or copied.

    Said at the top, because the LBL stage comes after the fit, and finding
    out there that a disk takes no links, or that the tree is not the one
    holding the delivered object's hours of LBL, is finding out too late. A
    dry run touches nothing, so it names the folder without probing it.
    """
    from . import lbl as splbl

    block = plan['config'].get('lbl') or {}
    tree = lbl_directory(plan['config'])
    log('LBL tree    {0}'.format(tree), 'value')
    # whether LBL can be imported, here and not after the fit: finding out
    # hours in is hours lost. Asking touches no file, so a dry run is told
    # too, and only a real run is stopped.
    code = splbl.chosen()
    if code['ok']:
        log(splbl.say_chosen(code), 'value')
    elif block.get('run', False):
        log(splbl.say_chosen(code), 'error')
        log(splbl.how_to_get(code), 'error')
        if not dry_run:
            raise SystemExit(2)
    else:
        msg = '{0}. LBL is only prepared by this run, so it goes on; {1}'
        margs = [splbl.say_chosen(code), splbl.how_to_get(code)]
        log(msg.format(*margs), 'warn')
    if dry_run:
        return
    mode, why = splbl.link_mode(tree, block.get('link'))
    if why:
        log(why, 'warn')
    else:
        log('the spectra go into it as {0}s'.format(mode), 'info')


def warn_if_run_exists(
        plan: Dict[str, Any],
        wanted: Sequence[str] = STAGES) -> bool:
    """Say so when this run's folder already holds a fit.

    Not a refusal: re-running is how a fit is redone with a changed setting,
    and the stages are skippable precisely so that one can be. But finding
    somebody else's fit under your own name, silently, is how two experiments
    become one set of numbers.
    """
    fit = os.path.join(plan['outdir'], 'fit.npz')
    if not os.path.exists(fit):
        return False
    # only the stages that write over it: resuming LBL on a finished fit is
    # what the stages are skippable for, and "overwrites it" would be untrue
    if not {'fit', 'correct'} & set(wanted):
        return False
    import datetime as _dt
    when = _dt.datetime.fromtimestamp(os.path.getmtime(fit))
    dim_count = len([path for path in glob.glob(
        os.path.join(plan['corrdir'], '**', '*'), recursive=True)
        if os.path.isfile(path)])

    wmsg = ('this run already exists: {0} holds a fit from {1}{2}. '
            'Running again overwrites it; --name gives this one a folder '
            'of its own.')
    wargs = [plan['outdir'], when.strftime('%d %b %H:%M'),
            ' and {0} corrected spectra'.format(dim_count)
            if dim_count else '']
    log(wmsg.format(*wargs), 'warn')
    return True


def run_cube(plan: Dict[str, Any]) -> None:
    from .build import main as build_main

    if plan.get('members'):
        return run_joint_cube(plan, build_main)
    if reuses_cache(plan):
        why = cube_ready(plan['cube'])
        if why is None:
            wmsg = ('a cube for this exact configuration is already on disk,'
                    ' reusing it: {0}')
            wargs = [plan['cube']]
            log(wmsg.format(*wargs), 'warn')
            log('--rebuild-cube forces it to be built again', 'warn')
            return
        if os.path.isdir(plan['cube']):
            wmsg = ('the cube at {0} is {1}, so it is built again rather than'
                    ' reused')
            wargs = [plan['cube'], why]
            log(wmsg.format(*wargs), 'warn')
    cfg = plan['config']
    msg = ('building the cube: {0} spectra onto {1:.0f}-{2:.0f} nm at'
           ' {3:.2f} km/s')
    margs = [len(plan['files']), cfg['domain']['wave_min'],
             cfg['domain']['wave_max'], cfg['domain']['dv']]
    log(msg.format(*margs), 'info')
    log('this reads every file once and takes a few minutes', 'info')
    argv = [plan['written_config']]
    if not cfg['output']['use_cache']:
        argv.append('--no-cache')
    # THE REQUESTED FRAME IS RESPECTED. build.main brings registration.frame
    # back to 'observer' unless told not to, because that is the setting of
    # almost every run and a frame left by mistake in a config file cost
    # twenty minutes of useless cube. But when the resolved config really
    # asks for another frame, it is a choice and not an oversight: the
    # high-pass against a median template, for example, only makes sense if
    # the stellar lines are co-incident.
    if (cfg.get('registration') or {}).get('frame', 'observer') != 'observer':
        argv.append('--allow-any-frame')
    build_main(argv)


def run_fit(plan: Dict[str, Any]) -> None:
    from .twoframe import main as fit_main

    cfg = plan['config']
    from .config import describe_star

    msg = ('fitting {0}; {1} observer components{2}; by block coordinate'
           ' descent, at most {3} sweeps')
    margs = [describe_star(cfg['twoframe']['n_star']),
             cfg['twoframe']['n_earth'],
             ' FROZEN (only their amplitudes)'
             if cfg['twoframe'].get('earth_basis') else '',
             cfg['twoframe']['iters']]
    log(msg.format(*margs), 'info')
    log('this is the long one: it prints an R2 after every sweep, and stops'
        ' when chi2 has clearly turned over', 'info')
    fit_main(['--config', plan['written_config'], '--cube', plan['cube'],
              '--outdir', plan['outdir']])
    # the fit's input exposures and their SNR, which its basis keeps
    #   (basis INPUTS): what a later run's SNR is matched against
    from .basis import write_inputs
    folders = ([member['directory'] for member in plan['members']]
               if plan.get('members') else [spectra_dir(cfg)])
    try:
        write_inputs(plan['cube'], plan['outdir'], folders,
                     (cfg.get('input') or {}).get('extensions'),
                     config=cfg)
    except Exception as exc:
        # noqa: BLE001
        wmsg = ('the fit\'s input exposures could not be listed ({0}: {1}): its'
                ' basis will not say their SNR')
        wargs = [type(exc).__name__, exc]
        log(wmsg.format(*wargs), 'warn')


def run_figures(plan: Dict[str, Any]) -> None:
    from .config import check_windows
    from .figures.bundle import main as bundle_main

    windows = plan['config']['output']['windows']
    check_windows(windows, plan['config']['domain'])
    msg = 'drawing {0} windows and binding everything into one PDF'
    margs = [len(windows)]
    log(msg.format(*margs), 'info')
    log('each figure script reads the cube once; expect a few minutes',
        'info')
    argv = ['--config', plan['written_config'], '--cube', plan['cube'],
            '--outdir', plan['outdir'],
            '--windows', *[str(window_it) for window_it in windows]]
    # a joint run's object is a NAME, not a folder: input.object is
    # PROXIMA+GJ1+GJ3090 and there is no such directory. The figures that open
    # real spectra are pointed at the first member's folder instead, which is
    # where the sky they draw was recorded.
    if plan.get('members'):
        argv += ['--source-dir', plan['members'][0]['directory']]
    bundle_main(argv)
    render_report(plan)


def render_report(plan: Dict[str, Any]) -> Optional[str]:
    """The run's LaTeX report, written again from what is on disk.

    At the figures stage, and again after LBL with the velocities. Never
    fatal: without pdflatex, or when it fails, the PDF the figures stage bound
    stays the report, and texreport says why. Returns the report, or None.
    """
    from . import texreport
    stars = ([member['object'] for member in plan['members']]
             if plan.get('members') else None)
    try:
        return texreport.render(plan['outdir'], config=plan['config'],
                                stars=stars)
    except Exception as exc:
        # noqa: BLE001
        wmsg = ('the LaTeX report could not be written ({0}: {1}); the PDF the'
                ' figures stage bound stays the report')
        wargs = [type(exc).__name__, exc]
        log(wmsg.format(*wargs), 'warn')
        return None


def run_correct(plan: Dict[str, Any]) -> None:
    from .reconstruct import main as apply_main

    cfg = plan['config']
    n_star = cfg['correct']['n_star']
    n_earth = cfg['correct']['n_earth']
    if n_earth is None:
        n_earth = cfg['twoframe']['n_earth']
    star_note = (' with {0} star components'.format(n_star)
                 if n_star else '')
    msg = ('dividing out the observer block, its per-parity mean and {0}'
        ' components{1}, and setting to NaN every sample the fit gave no'
        ' weight: exactly panel 3 of the sequence figure')
    margs = [n_earth, star_note]
    log(msg.format(*margs), 'info')
    mode = correct_mode(plan)
    weight = str((cfg.get('correct') or {}).get('weight') or 'flux')
    if weight == 'velocity' and '--refit' not in mode:
        # measuring the amplitudes in another metric means measuring
        # them again, whatever the cube's rows are
        mode = list(mode) + ['--refit']
    if '--config' not in mode:
        # THE CONFIGURATION ALWAYS GOES ALONG, NOT ONLY TO REFIT. It says by
        # which reader the spectra were read, hence which extension carries
        # the flux to replace: without it, an instrument read through its
        # LBL class could not be written back (correct.weight: flux is the
        # only path that does not refit).
        mode = list(mode) + ['--config', plan['written_config']]
    if '--refit' in mode:
        log("the fit's rows are nights: every exposure of every fitted"
            ' night is corrected with its own coefficients, solved for'
            ' that file against the fixed basis', 'info')
    # one target, or each object of a joint fit with its own star spectra
    targets = plan.get('members') or [{
        'object': cfg['input'].get('object'),
        'directory': plan['directory'],
        'corrdir': plan['corrdir'],
        'resdir': plan.get('resdir'),
        'files': plan['files'], 'star_group': 0}]
    for target in targets:
        target_mode = list(mode)
        if target.get('config') is not None and '--config' in target_mode:
            # A JOINT MEMBER IS RE-READ WITH ITS OWN CONFIGURATION, the one its
            # cube was built from, not the joint copy of the first member's:
            # its star's orbits (registration.orbits) are its own, and with
            # the first member's its exposures would be put back in the star's
            # frame by the BERV alone after a fit made in theirs
            import yaml
            path = os.path.join(
                plan['outdir'],
                'cube_config_{0}.yaml'.format(target['object']))
            if not os.path.exists(path):
                with open(path, 'w', encoding='utf-8') as handle:
                    yaml.safe_dump(target['config'], handle, sort_keys=False,
                                   default_flow_style=False)
            target_mode[target_mode.index('--config') + 1] = path
        msg = 'writing {0} corrected spectra to {1}{2}'
        margs = [
            len(target['files']), target['corrdir'],
            ' (star spectra {0} and {1} of the joint fit)'.format(
                target['star_group'], target['star_group'] + 1)
            if len(targets) > 1 else '']
        log(msg.format(*margs), 'info')
        apply_main([
            '--correct', *target_mode,
            '--fits', os.path.join(plan.get('fitdir') or plan['outdir'],
                                   'twoframe_components.fits'),
            '--n-star', str(n_star), '--n-earth', str(n_earth),
            '--max-sky-ratio', str(cfg['quality']['max_sky_ratio'] or 0),
            '--source-dir', target['directory'], '--cube', plan['cube'],
            '--corrected-dir', target['corrdir'], '--overwrite',
            *(['--keep-name'] if plan.get('keep_names') else []),
            *(['--residuals-dir', target['resdir']] if target.get('resdir')
              else []),
            '--star-group', str(target.get('star_group', 0)),
            '--workers', str(int((cfg.get('correct') or {}).get('workers')
                                 or 1)),
            *clip_args(cfg), *shrink_args(cfg), *diagnostic_args(cfg)])


def nightly_stacked(cube: str) -> bool:
    """Whether a cube's rows are nights, several exposures coadded, rather than
    one exposure each: its meta.fits counts them in n_exposures."""
    from astropy.table import Table
    path = os.path.join(cube, 'meta.fits')
    if not os.path.exists(path):
        return False
    meta = Table.read(path)
    return ('n_exposures' in meta.colnames
            and int(max(meta['n_exposures'])) > 1)


def correct_mode(plan: Dict[str, Any]) -> List[str]:
    """How the correct stage picks the files and their coefficients.

    A fit of single exposures has a coefficient row for every file: --all.
    A fit of nights does not, and the night's row is not any one exposure's:
    the sky of a night is not one sky. Then every t.fits of a fitted night is
    corrected, each with its own amplitudes solved against the fixed basis
    (reconstruct --by-night --refit), from the configuration the cube was
    built with.
    """
    if nightly_stacked(plan['cube']):
        return ['--by-night', '--refit', '--config', plan['written_config']]
    return ['--all']


def clip_args(cfg: Dict[str, Any], quiet: bool = False) -> List[str]:
    """The correct stage's residual clip, when correct.nsig_cut asks for one:
    panel 5 beyond that many running robust sigmas over the high pass's window.

    The sequence figure takes them too, to show in yellow what the files will
    have masked (figures.bundle); `quiet` keeps that second reading out of the
    log, which says it once, for the correct stage."""
    from .outliers import element_samples

    say = ((lambda *unused_args, **unused_kwargs: None)
           if quiet else log)                                 # noqa: E731

    corr = cfg.get('correct') or {}
    nsig = corr.get('nsig_cut')
    excursion = corr.get('excursion_nsig')
    elements = corr.get('excursion_elements')
    floor = corr.get('weight_floor')
    if (not nsig and not (excursion and elements)
            and not corr.get('excess_nsig') and not corr.get('bias_nsig')
            and not corr.get('star_bias_nsig') and not floor):
        return []
    out = ['--clip-window', str(int(cfg['highpass']['window']))]
    # the fewest exposures of a parity over which a column gets a verdict
    if corr.get('column_min_rows') is not None:
        out += ['--column-min-rows', str(int(corr['column_min_rows']))]
    if excursion and elements:
        resolution = (cfg.get('twoframe') or {}).get('resolution') or 70000
        samples = element_samples(resolution, cfg['domain']['dv'], elements)

        msg = ('and flagging every excursion of the residual, panel 5, up to'
            ' {0:.1f} resolution elements wide ({1} samples at R = {2} and'
            ' {3:.2f} km/s), whose aggregate significance is beyond'
            ' {4:.1f} sigma')
        margs = [float(elements), samples, int(resolution),
                 cfg['domain']['dv'], float(excursion)]

        say(msg.format(*margs), 'info')
        out += ['--excursion-nsig', str(float(excursion)),
                '--excursion-samples', str(int(samples))]
    if floor:
        msg = ('and setting to NaN what the loop down-weighted below {0:.2f}'
               ' of its nominal weight: the fit\'s weight is the mask')
        say(msg.format(float(floor)), 'info')
        out += ['--weight-floor', str(float(floor))]
    bias = corr.get('bias_nsig')
    star_bias = corr.get('star_bias_nsig')
    if star_bias:
        resolution = (cfg.get('twoframe') or {}).get('resolution') or 70000
        wide = element_samples(resolution, cfg['domain']['dv'],
                               corr.get('bias_elements') or 2.0)
        msg = ('and masking in every exposure the STAR columns whose mean'
               ' residual over the exposures, summed over {0} samples, is'
               ' beyond {1:.0f} sigmas: what the star\'s spectrum describes'
               ' wrongly')
        say(msg.format(wide, float(star_bias)), 'info')
        out += ['--star-bias-nsig', str(float(star_bias))]
        if not bias:
            out += ['--bias-samples', str(int(wide))]
    if bias:
        resolution = (cfg.get('twoframe') or {}).get('resolution') or 70000
        wide = element_samples(resolution, cfg['domain']['dv'],
                               corr.get('bias_elements') or 2.0)
        msg = ('and dropping from every exposure the columns whose MEAN'
               ' residual over the exposures, summed over {0} samples, exceeds'
               ' {1:.0f} sigmas: what is anchored in the observer\'s'
               ' frame')
        say(msg.format(wide, float(bias)), 'info')
        out += ['--bias-nsig', str(float(bias)),
                '--bias-samples', str(int(wide))]
    excess = corr.get('excess_nsig')
    if excess:
        resolution = (cfg.get('twoframe') or {}).get('resolution') or 70000
        wide = element_samples(resolution, cfg['domain']['dv'],
                               corr.get('excess_elements') or 2.0)
        msg = ('and dropping from every exposure the observer columns'
               ' whose scatter over the exposures, averaged over {0}'
               ' samples, is {1:.0f} sigmas above the noise and above a chi2'
               ' of {2:.2f}: what stands still in the observer\'s frame')
        margs = [wide, float(excess), float(corr.get('excess_chi2') or 0)]
        say(msg.format(*margs), 'info')
        out += ['--excess-nsig', str(float(excess)),
                '--excess-samples', str(int(wide))]
        if corr.get('excess_chi2'):
            out += ['--excess-chi2', str(float(corr['excess_chi2']))]
    if nsig:
        msg = ('and setting to NaN every sample whose residual, panel 5,'
               ' is beyond {0:.1f} running robust sigmas')
        say(msg.format(float(nsig)), 'info')
        out += ['--nsig-cut', str(float(nsig))]
    frac, chi2 = corr.get('column_frac'), corr.get('column_chi2')
    if frac and chi2:
        msg = ('and dropping from every exposure each observer column'
               ' where more than {0:.0f}% of them is clipped and the'
               ' survivors\' reduced chi2 is still above {1:.2f}')
        margs = [100 * float(frac), float(chi2)]
        say(msg.format(*margs), 'info')
        out += ['--column-frac', str(float(frac)),
                '--column-chi2', str(float(chi2))]
    sfrac, schi2 = corr.get('star_column_frac'), corr.get('star_column_chi2')
    if sfrac and schi2 and nsig:
        msg = ('and masking in every exposure each STAR column where more than'
               ' {0:.0f}% of the exposures is clipped and the survivors'
               ' reduced chi2 is still above {1:.2f}, its shift away')
        margs = [100 * float(sfrac), float(schi2)]
        say(msg.format(*margs), 'info')
        out += ['--star-column-frac', str(float(sfrac)),
                '--star-column-chi2', str(float(schi2))]
    return out


def diagnostic_args(cfg: Dict[str, Any]) -> List[str]:
    """The diagnostic tests of the correct step (pca2d.diagnostics): the
    telluric support and the permutation of the amplitudes between nights.

    Separate from shrink_args, which also goes to the sequence figure: these
    two options are not corrections to draw but questions asked of the
    files, and the figure does not know them."""
    corr = cfg.get('correct') or {}
    out = []
    if corr.get('q_support'):
        out += ['--q-support', str(float(corr['q_support']))]

        msg = ('DIAGNOSTIC: the observer basis divided out only where the'
               ' telluric transmission falls below {0:.4f} on some exposure;'
               ' the sequence figure does not show this')
        margs = [float(corr['q_support'])]
        log(msg.format(*margs), 'warn')
    if corr.get('permute_b') is not None:
        out += ['--permute-b', str(int(corr['permute_b']))]

        msg = ('DIAGNOSTIC: each night corrected with the observer amplitudes of'
               ' ANOTHER night (seed {0}); a null test, not a correction')
        log(msg.format(int(corr['permute_b'])), 'warn')
    return out


def shrink_args(cfg: Dict[str, Any]) -> List[str]:
    """The correct stage's own options, which the sequence figure needs too so
    that its panels 3 and 6 show what the files hold: the shrinkage of the
    observer components by their significance and its two Savitzky-Golay
    variants (pca2d.shrink), both measured in the instrument's resolution
    element, twoframe.resolution, and which samples a corrected file blanks."""
    corr = cfg.get('correct') or {}
    out = []
    mask = str(corr.get('mask') or 'exposure')
    share = corr.get('mask_share')
    if mask != 'exposure':
        out += ['--mask', mask]
        if mask == 'common' and share is not None and float(share) < 1.0:
            out += ['--mask-share', str(float(share))]

            msg = ('corrected files blank every sample fewer than {0:.0f}% of'
                ' the exposures weighted, so all of them carry the same set'
                ' of lines, decided by a majority rather than'
                ' unanimously')
            log(msg.format(100 * float(share)), 'info')
        else:
            msg = 'corrected files blank {0}'
            margs = ['every sample any exposure left unweighted, so each'
                     ' of them carries the same set of lines'
                     if mask == 'common'
                     else 'nothing: an unweighted sample keeps its'
                     ' delivered flux']
            log(msg.format(*margs), 'info')
    # A FROZEN OBSERVER BASIS is divided out in full: the shrinkage weighs
    #   each component by its significance in THIS star's data, which is
    #   what makes sense for a basis fitted on them; a basis learned on other
    #   stars was established there, and this star's spectra cannot judge
    #   it (on a star with few spectra the shrinkage drops every component
    #   almost everywhere, and nothing is divided out). Its MASK keeps each
    #   component where the training constrained it.
    frozen = bool((cfg.get('twoframe') or {}).get('earth_basis'))
    if corr.get('shrink') and frozen:

        msg = ('observer components FROZEN from another fit: divided out in'
               ' full, not shrunk by their significance in this star\'s data')
        log(msg, 'info')
    elif corr.get('shrink'):
        out.append('--shrink')
        if corr.get('shrink_smooth'):
            out.append('--shrink-smooth')
    which = corr.get('smooth_components') or []
    if which:
        out += ['--smooth-components',
               ','.join(str(int(comp)) for comp in which)]
    # the metric the refitted amplitudes are measured in (pca2d.reconstruct)
    weight = str(corr.get('weight') or 'flux')
    if weight == 'velocity':
        velocity_floor = str(float(corr.get('velocity_floor') or 0))
        out += ['--weight', 'velocity', '--velocity-floor', velocity_floor]
        msg = ('the amplitudes are measured on (dT/dv)^2 weights rather than on'
               ' the flux: a contaminant moves a line only through its overlap'
               ' with the star\'s derivative. The correction itself is'
               ' unchanged')
        log(msg, 'info')
    twoframe_cfg = cfg.get('twoframe') or {}
    resolution = (twoframe_cfg.get('resolution')
                  or twoframe_cfg.get('star_resolution'))
    if out and resolution:
        out += ['--resolution', str(float(resolution))]
    # said only when the shrinkage is on: `out` also holds the mask and the
    #   weight, and a frozen basis divided out in full must not be announced
    #   as shrunk
    if '--shrink' in out or which:
        smoothed_note = (', components {0} smoothed first'.format(
            ','.join(map(str, which))) if which else '')
        msg = ('each observer component divided out only where it is'
               ' significant, all exposures together{0}{1}')
        margs = [', its significance smoothed over a resolution element'
                 if '--shrink-smooth' in out else '', smoothed_note]
        log(msg.format(*margs), 'info')
    return out


def _velocity_pages(plan: Dict[str, Any]) -> None:
    """The run's own velocities, on the end of the run's own report.

    A correction is worth what it does to the velocities, so they go in the
    document rather than waiting for somebody to run lblscan by hand. Never
    fatal: LBL has already finished by the time this runs, and a report that
    could not be appended to is not a reason to lose the velocities.
    """
    # the whole report again, velocities included; the pages below are what
    # a machine without LaTeX gets instead, on the end of the bound PDF
    if render_report(plan):
        return
    from .rvpages import velocity_pages
    try:
        velocity_pages(plan)
    except Exception as exc:
        # noqa: BLE001
        emsg = ('the RV pages could not be added to the report ({0}: {1}). The'
                ' velocities themselves are in lbl/lblrdb.')
        log(emsg.format(type(exc).__name__, exc), 'warn')


def _check_lbl_tree(directory: str) -> None:
    """Refuse to launch LBL on a tree in which a folder is a DEAD link.

    A tree whose folders are links to an external disk that is not mounted
    makes LBL stop within seconds on a FileExistsError while trying to
    create its log folder, and the log says nothing more: the steps before
    have succeeded, so the chain looks as if it had gone to the end.

    The trap is that Path.exists() FOLLOWS the link: a broken link does not
    exist for it, so LBL's io.make_dir goes into its "create" branch, and
    the mkdir fails because the name, for its part, is indeed taken. The
    two halves of the test are about different things.

    So we look here, once, before handing the tree to LBL, and say which
    link and to what rather than letting LBL die on a message that does not
    name the cause.
    """
    broken = []
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return
    for name in names:
        path = os.path.join(directory, name)
        if os.path.islink(path) and not os.path.exists(path):
            broken.append((name, os.readlink(path)))
    if not broken:
        return

    msg = ('{0} folder(s) of the LBL tree are DEAD LINKS, and LBL would stop on'
           ' one of them without naming it:')
    log(msg.format(len(broken)), 'error')
    for name, target in broken:
        msg = '    {0:<14s} -> {1}'
        log(msg.format(name, target), 'error')
    msg = ('    the disk they point at is not mounted. Mount it, or point them'
           ' somewhere that exists, and run the lbl stage again.')
    log(msg, 'error')
    raise SystemExit(2)


def run_lbl(plan: Dict[str, Any]) -> None:
    from . import lbl as splbl

    cfg = plan['config']
    block = cfg.get('lbl') or {}
    if not block.get('prepare', True) and not block.get('run', False):
        log('lbl.prepare and lbl.run are both off, so nothing to do here',
            'warn')
        return
    # the LBL that measures, asked once for every object
    code = splbl.chosen()
    log(splbl.say_chosen(code) if code['ok'] else
        '{0}. The files below are still written. {1}'.format(
            splbl.say_chosen(code), splbl.how_to_get(code)),
        'value' if code['ok'] else 'warn')
    # With output.fits_directory set, every folder LBL writes in is a link to
    # the external disk before it starts; lbl/science stays here (storage.py)
    from . import storage as _storage
    for sub in _storage.LBL_FOLDERS:
        _storage.link_dir(plan['config'],
                          os.path.join(lbl_directory(plan['config']), sub))
    _check_lbl_tree(lbl_directory(plan['config']))
    if plan.get('members'):
        # one LBL object per star, each measured on its own; what they share is
        # the observer basis that corrected them, not their velocities
        for member in plan['members']:
            theirs = dict(plan)
            theirs['config'] = copy.deepcopy(plan['config'])
            theirs['config']['input']['object'] = member['object']
            theirs['directory'] = member['directory']
            theirs['files'] = member['files']
            theirs['corrdir'] = member['corrdir']
            theirs['fitdir'] = plan.get('fitdir') or plan['outdir']
            theirs['outdir'] = os.path.join(plan['outdir'], 'lbl',
                                            member['object'])
            os.makedirs(theirs['outdir'], exist_ok=True)
            msg = 'LBL for {0}, corrected by the joint fit'
            margs = [member['object']]
            log(msg.format(*margs), 'info')
            prepared = splbl.prepare(theirs, code)
            if block.get('run', False):
                if not prepared.get('readable', True):
                    msg = ('not running LBL for {0}: the profile above'
                           ' cannot read its spectra')
                    margs = [member['object']]
                    log(msg.format(*margs), 'error')
                    continue
                splbl.run(prepared['script'], code)
        _velocity_pages(plan)
        return
    prepared = splbl.prepare(plan, code)
    if block.get('run', False):
        if not prepared.get('readable', True):

            msg = ('not running LBL: the profile above cannot read these'
                   ' spectra, and it would take a few hundred megabytes of'
                   ' downloads and a template to find that out again')
            log(msg, 'error')
            raise SystemExit(2)
        splbl.run(prepared['script'], code)
        _velocity_pages(plan)
        return
    msg = ('LBL is not run by this stage unless asked. Both objects are staged'
           ' and everything it needs is written; to run it:')
    log(msg, 'info')

    msg = '    {0} {1}'
    margs = [prepared['python'] or 'python', prepared['script']]
    log(msg.format(*margs), 'value')
    log('or set lbl.run: true in the config, or pass --run-lbl', 'info')


def say_if_code_moved(snapshot: Dict[str, Tuple[int, int]], stage_name: str,
                      said: List[str]) -> None:
    """Once per run: the package's code changed on disk since the run began.

    What the run does itself is safe from that (provenance.freeze loaded it all
    at the start). What it starts as another process is not: the figures are
    scripts and LBL is a script, and a new process reads the files as they are.
    """
    from . import provenance as _provenance

    if said:
        return
    moved = _provenance.drift(snapshot)
    if not moved:
        return
    said.append(stage_name)

    wmsg = ('the code of this package changed on disk while this run was'
            ' going ({0}{1}). Everything this run does itself keeps the'
            ' version it started with; the figure scripts and LBL are'
            ' processes of their own, and from {2} on they run the new'
            ' one')
    wargs = [', '.join(moved[:4]), ', ...' if len(moved) > 4 else '',
             stage_name]
    log(wmsg.format(*wargs), 'warn')


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    # One version of the code for the whole run: every module now, not each
    # when its stage starts, hours later and perhaps after an edit
    from . import provenance as _provenance
    snapshot = _provenance.freeze()
    moved_said: List[str] = []
    wanted = [stage_it.strip() for stage_it in args.stages.split(',')
              if stage_it.strip()]
    unknown = [stage_it for stage_it in wanted if stage_it not in STAGES]
    if unknown:
        msg = 'unknown stage {0}; known ones are {1}'
        margs = [', '.join(unknown), ', '.join(STAGES)]
        log(msg.format(*margs), 'error')
        raise SystemExit(2)

    started = time.time()
    log('lbl_pca2d', 'info')
    if args.objects:
        args.objects = [name.strip() for name in str(args.objects).split(',')
                        if name.strip()]
        args.object = args.object or args.objects[0]
        plan = joint_plan(args, load_variant(args.config,
                                             getattr(args, 'variant', None)))
    elif not args.object:
        log('--object NAME, or --objects A,B,C to fit several of them against'
            ' one observer basis', 'error')
        raise SystemExit(2)
    else:
        plan = resolve(args)
    announce(args, plan)
    warn_if_run_exists(plan, wanted)
    from . import storage as _storage
    where = _storage.check(plan['config'], dry_run=args.dry_run)
    if where:
        msg = ('kept on     {0}   (output.fits_directory; {1} links'
               ' there)')
        margs = [_storage.external(plan['config'], plan['outdir']),
                 plan['outdir']]
        log(msg.format(*margs), 'value')
    if args.clean_cache:
        from . import cache as _cache
        _cache.clean(plan['config'], dry_run=args.dry_run)
        # what that leaves the run without is said by check_cubes below, which
        # says it for a cache emptied by anything and not only by this flag
    if not plan['files']:
        msg = 'no spectra matched {0} in {1}'
        margs = [plan['config']['input'].get('pattern'),
                 plan['directory']]
        log(msg.format(*margs), 'error')
        raise SystemExit(2)
    if plan.get('fitdir'):
        # a variant that only changes the correction: the fit, and the cube
        # and figures that go with it, are its base's
        check_reused_fit(plan)
        skipped = [stage_it for stage_it in ('cube', 'fit', 'figures')
                   if stage_it in wanted]
        wanted = [stage_it for stage_it in wanted if stage_it not in skipped]
        if skipped:
            msg = "the fit is {0}'s, so {1} not run for this variant"
            margs = [plan['fitdir'], ', '.join(skipped)]
            log(msg.format(*margs), 'info')
    # everything a remaining stage will open, checked here and not found
    # missing by np.load three stages in
    wanted = check_inputs(plan, wanted)
    if 'lbl' in wanted:
        say_lbl_tree(plan, dry_run=args.dry_run)
    if args.dry_run:
        log('dry run: stopping here, nothing written', 'warn')
        return None

    # The resolved config is written out and every stage is handed THAT file,
    # not the one on the command line: the three layers have been merged and
    # the instrument resolved, so this is what actually ran, and it sits next
    # to the outputs it produced.
    # With output.fits_directory set, the run folder is a link to the external
    # disk, made now, before the first file goes into it (storage.py).
    if where:
        _storage.link_dir(plan['config'], plan['outdir'])
    os.makedirs(plan['outdir'], exist_ok=True)
    plan['written_config'] = os.path.join(plan['outdir'],
                                          'resolved_config.yaml')
    # and the code that ran it, so the result can be traced and made again
    from .provenance import code_version, stamp as code_stamp
    plan['config']['provenance'] = dict(code_version())
    # and what it was ASKED, word for word. The resolved config says what every
    # key ended up being, which is not the same thing: it cannot tell a value
    # typed in the window from a value that was in the file all along, and a
    # file edited after the run says whatever it says now.
    plan['config']['provenance']['command'] = ' '.join(
        shlex.quote(arg) for arg in sys.argv)
    # and when it started, so that a list of past runs can be read in order
    # without going by the file times of what each one happened to write
    plan['config']['provenance']['started'] = datetime.datetime.now(
    ).astimezone().isoformat(timespec='seconds')
    # and which run this is: the hash of the command, as the name carries it
    from .naming import run_hash
    plan['config']['provenance']['run_hash'] = run_hash(sys.argv[1:])
    msg = 'code        pca2d {0}'
    margs = [code_stamp(plan['config']['provenance'])]
    log(msg.format(*margs), 'value')
    import yaml
    with open(plan['written_config'], 'w', encoding='utf-8') as handle:
        yaml.safe_dump(plan['config'], handle, sort_keys=False,
                       default_flow_style=False)
    msg = 'resolved configuration written to {0}'
    margs = [plan['written_config']]
    log(msg.format(*margs), 'info')

    runners = {'cube': run_cube, 'fit': run_fit, 'figures': run_figures,
               'correct': run_correct, 'lbl': run_lbl}
    msg = '{0} stages to run: {1}'
    margs = [
        len([stage_it for stage_it in STAGES if stage_it in wanted]),
        ', '.join(stage_it for stage_it in STAGES if stage_it in wanted)]
    log(msg.format(*margs), 'info')
    log('on a few hundred exposures the whole thing takes tens of minutes,'
        ' most of it in the fit', 'info')
    for name in STAGES:
        if name not in wanted:
            log('stage {0}: skipped'.format(name), 'warn')
            continue
        say_if_code_moved(snapshot, 'stage ' + name, moved_said)
        # between two stages a cache can be emptied, and the second of them
        # would open a cube that was there when the first one ended
        if name in NEEDS_CUBE:
            rebuild_missing_cubes(plan, 'stage ' + name)
        with stage('stage {0}'.format(name)):
            runners[name](plan)

    log('done in {0}'.format(human(time.time() - started)), 'info')
    # the run's own name for its target: A+B+C for a joint run, as the report
    # and the RV pages name their file
    from .naming import report_name
    name = plan['config']['input'].get('object') or args.object
    bundle = os.path.join(plan['outdir'], report_name(
        name, plan['tag'],
        (plan['config'].get('provenance') or {}).get('run_hash')) + '.pdf')
    if os.path.exists(bundle):
        log('everything this run produced: {0}'.format(bundle), 'value')
    return None


if __name__ == '__main__':
    sys.exit(main())
