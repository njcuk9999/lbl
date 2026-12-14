#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
# CODE NAME HERE

# CODE DESCRIPTION HERE

Created on 2021-03-15

@author: cook
"""
import contextlib
import copy
import fnmatch
import functools
import itertools
import os
import re
import shutil
import stat
import subprocess
import warnings
from collections import UserDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, Union
import hashlib

import numpy as np
import pandas as pd
import wget
from astropy.io import fits
from astropy.table import Table

from lbl.core import base
from lbl.core import base_classes
from lbl.core import logger

# =============================================================================
# Define variables
# =============================================================================
__NAME__ = 'base_classes.py'
__version__ = base.__version__
__date__ = base.__date__
__authors__ = base.__authors__
# get classes
LblException = base_classes.LblException
log = logger.Log(filename=base.LOG_FILE)
# set forbidden header keys (not to be copied)
FORBIDDEN_KEYS = ['SIMPLE', 'BITPIX', 'NAXIS', 'NAXIS1', 'NAXIS2',
                  'EXTEND', 'COMMENT', 'CRVAL1', 'CRPIX1', 'CDELT1',
                  'CRVAL2', 'CRPIX2', 'CDELT2', 'BSCALE', 'BZERO',
                  'PHOT_IM', 'FRAC_OBJ', 'FRAC_SKY', 'FRAC_BB',
                  'NEXTEND', '', 'HISTORY', 'XTENSION']


# =============================================================================
# Define classes
# =============================================================================
class _FrozenConf:
    def __init__(self, conf: Any):
        """
        Stand-in for an astropy configuration namespace: each setting is read
        from the real one once, then kept

        :param conf: the astropy configuration namespace
        """
        self._conf = conf

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._conf, name)
        setattr(self, name, value)
        return value


@contextlib.contextmanager
def fast_fits_config():
    """
    astropy.io.fits cards read their configuration (e.g.
    conf.strip_header_whitespace) at every access to a card value, at a few
    microseconds each: with ~1000 cards per header this is a good part of
    reading and writing LBL files. Within this context these settings are
    read once and kept (same values, so the same behaviour).
    """
    from astropy.io.fits import card as fits_card
    real_conf = fits_card.conf
    fits_card.conf = _FrozenConf(real_conf)
    try:
        yield
    finally:
        fits_card.conf = real_conf


def header_set(header: fits.Header, key: str, value: Any,
               comment: Optional[str]):
    """
    Same as header[key] = (value, comment) on an astropy fits.Header, but a
    new keyword is appended with end=True, which skips astropy's O(n) index
    update on each insertion (O(n^2) for a whole header).

    The resulting header is identical: astropy only inserts a new keyword
    before the end when the header ends with blank or commentary cards, and
    in that case (or for commentary / existing keywords, or wildcards) we
    fall back to header[key] = (value, comment).

    :param header: fits.Header, updated in place
    :param key: str, the keyword
    :param value: the value
    :param comment: str or None, the comment
    """
    # pylint: disable=protected-access
    # noinspection PyProtectedMember
    commentary = fits.Card._commentary_keywords
    lookup = key.strip().upper().removeprefix('HIERARCH ')
    cards = header._cards
    fallback = lookup in commentary or lookup in header._keyword_indices
    fallback |= ('*' in key) or ('?' in key) or ('...' in key)
    if len(cards) > 0 and not fallback:
        fallback = cards[-1].is_blank or cards[-1].keyword in commentary
    if fallback:
        header[key] = (value, comment)
        return
    # same value/comment handling as fits.Header.__setitem__ with a 2-tuple
    if value is None:
        value = fits.card.UNDEFINED
    if comment is None:
        comment = ''
    header.append((key, value, comment), end=True)


class LBLHeader(UserDict):
    def __init__(self, *arg, **kw):
        """
        Construct the case insensitive dictionary class
        :param arg: arguments passed to dict
        :param kw: keyword arguments passed to dict
        """
        # set function name
        # _ = display_func('__init__', __NAME__, self.class_name)
        # super from dict
        super(LBLHeader, self).__init__(*arg, **kw)
        # add storage for comments
        self.comments = dict()
        # add a filename (could be None)
        self.filename = None

    def __getitem__(self, key: str) -> object:
        """
        Method used to get the value of an item using "key"
        used as x.__getitem__(y) <==> x[y]
        where key is case insensitive

        :param key: string, the key for the value returned (case insensitive)

        :type key: str

        :return value: object, the value stored at position "key"
        """
        # deal with hierarchal keys
        if key not in self.data and key.startswith('HIERARCH '):
            return self.data[key[len('HIERARCH '):]]
        # return from supers dictionary storage
        return self.data[key]

    def __setitem__(self, key: str, value: Any, comment: str = None):
        """
        Sets an item wrapper for self[key] = value
        :param key: string, the key to set for the parameter
        :param value: object, the object to set (as in dictionary) for the
                      parameter

        :type key: str
        :type value: object

        :return: None
        """
        # deal with tuple (value, comment)
        if isinstance(value, tuple) and len(value) == 2:
            value, comment = value
        # deal with setting / updating comments
        if comment is not None:
            self.comments[key] = comment
        elif key not in self.comments:
            self.comments[key] = ''
        # then do the normal dictionary setting
        self.data[key] = value

    def __delitem__(self, key: str):
        """
        Deletes the "key" from CaseInsensitiveDict instance, case insensitive

        :param key: string, the key to delete from ParamDict instance,
                    case insensitive
        :type key: str

        :return None:
        """
        # deal with comments
        if key in self.comments:
            del self.comments[key]
        # delete key from keys
        del self.data[key]

    def __contains__(self, key: str) -> object:
        """
        True if the dictionary has the specified key, else False.

        :param key: string, the key for the value returned (case insensitive)

        :type key: str

        :return value: object, the value stored at position "key"
        """
        # deal with hierarchal keys
        if key not in self.data and key.startswith('HIERARCH '):
            key = key[len('HIERARCH '):]

        # Return True if key is in data
        if key in self.data:
            return True
        else:
            return False

    def __str__(self) -> str:
        """
        Return the string representation of the class
        :return: str, the string representation
        """
        # storage for string
        string = ''
        # loop around keys
        for key in self.keys():
            # get value
            value = self[key]
            # get comment
            comment = self.comments[key]
            # add to string
            string += '{0} = {1}\t\t\t\t/ {2}\n'.format(key, value, comment)
        # return string
        return string

    def __repr__(self) -> str:
        """
        Return the string representation of the class
        :return: str, the string representation
        """
        return self.__str__()

    @classmethod
    def from_fits(cls, header: fits.Header,
                  filename: Optional[str] = None,
                  keys: Optional[List[str]] = None) -> 'LBLHeader':
        """
        Construct a LBLHeader from a fits file

        :param header: fits.Header, the loaded fits header (astro.io.FitsHeader)
        :param filename: str, the filename of the header (for error reporting)
        :param keys: optional list of keys: only keep these (same values and
                     comments as in the full LBLHeader, the other keys are
                     absent)

        :return: LBLHeader, the header
        """
        new = cls()
        # unique keys, in header order: header[key] of a repeated key always
        #   returns the same (first card / commentary) value, so copying it
        #   once gives the same result as copying it at every occurrence
        #   (a deepcopy of a commentary value copies the whole header)
        keys_all = list(dict.fromkeys(header))
        if keys is None:
            keys = keys_all
        else:
            # keys as they are looked up (with or without 'HIERARCH ')
            wanted = set(keys)
            wanted |= set(key[len('HIERARCH '):] for key in keys
                          if key.startswith('HIERARCH '))
            keys = [key for key in keys_all if key in wanted]
        # loop around keys and add them to the header dictionary
        for key in keys:
            new[key] = copy.deepcopy(header[key])
        # add comments
        new.comments = dict()
        for key in keys:
            new.comments[key] = copy.deepcopy(header.comments[key])
        # set filename
        new.filename = filename
        # construct LBLHeader
        return new

    @classmethod
    def from_store(cls, storekey: str, filename: str) -> 'LBLHeader':
        # construct LBLHeader
        return hdf_to_header(storekey, filename)

    def to_fits(self) -> fits.Header:
        header = fits.Header()
        # loop around keys and add them to the header dictionary
        for key in list(self.keys()):
            if len(key) > 8 and 'HIERARCH' not in key:
                outkey = 'hierarch ' + key
            else:
                outkey = key
            # exceptionally long keys we have to ignore
            if len(outkey) > 40:
                continue
            # blank keys we have to ignore as well
            if key.upper() in ['', 'NULL', 'NONE']:
                continue
            # cannot propagate these keys
            if key in ['COMMENT', 'HISTORY']:
                continue
            # Add key to dictionary
            header_set(header, outkey, self.data[key], self.comments[key])
        # return header
        return header

    def match_key(self, pattern: str) -> List[str]:
        """
        Use fnmatch to match a pattern to keys in the header

        :param pattern: str, the pattern to match (containing wildcards)

        :return:
        """
        # deal with no wildcards
        if '*' not in pattern:
            if pattern in self.data:
                return [pattern]
            else:
                return []
        # deal with wildcards
        keys = []
        for hkey in self.data:
            if fnmatch.fnmatch(hkey, pattern):
                keys.append(hkey)
        return keys

    def find_hkey(self, key_to_find: str, key_to_match: str,
                  value_to_match: Any) -> Any:
        """
        Find a key in the header that matches a key

        :param key_to_find: str, the key to find
        :param key_to_match: str, the key to match
        :param value_to_match: Any, the value to match

        :return: Any, the value of the key
        """
        func_name = __NAME__ + '.find_hkey()'
        # deal with key_to_find being None
        if key_to_find is None:
            emsg = 'Key to find must not be None. \n\t{0}'
            raise LblException(emsg.format(func_name))
        # deal with key_to_match being None
        if key_to_match is None:
            emsg = 'Key to match must not be None. \n\t{0}'
            raise LblException(emsg.format(func_name))
        # deal with HIERARCH in key_to_find (replace with *)
        if 'HIERARCH ' in key_to_find:
            key_to_find = key_to_find.replace('HIERARCH ', '*')
        # deal with HIERARCH in key_to_match (replace with *)
        if 'HIERARCH ' in key_to_match:
            key_to_match = key_to_match.replace('HIERARCH ', '*')
        # deal with no wildcard in key_to_find
        if '*' not in key_to_find:
            emsg = 'Key to find must contain a wildcard. \n\t{0}'
            raise LblException(emsg.format(func_name))
        # deal with no wildcard in key_to_match
        if '*' not in key_to_match:
            emsg = 'Key to match must contain a wildcard. \n\t{0}'
            raise LblException(emsg.format(func_name))
        # get all keys that match the wildcards in key_to_find
        all_hkeys_find = self.match_key(key_to_find)
        # get all keys that match the wildcards in key_to_match
        all_hkeys_type = self.match_key(key_to_match)
        # deal with no matching keys
        if len(all_hkeys_find) == 0 or len(all_hkeys_type) == 0:
            emsg = 'Cannot find keys: {0} in header matching {1}={2}. \n\t{3}'
            eargs = [key_to_find, key_to_match, value_to_match, func_name]
            raise LblException(emsg.format(*eargs))
        # these must agree in length
        if len(all_hkeys_find) != len(all_hkeys_type):
            emsg = ('Keys {0} and {1} must have the same length in header. '
                    '\n\t{2}')
            eargs = [key_to_find, key_to_match, func_name]
            raise LblException(emsg.format(*eargs))
        # loop around key until we find a match - we return the value of that
        #     match
        for hkey_find, hkey_type in zip(all_hkeys_find, all_hkeys_type):
            # get the values and remove any leading/trailling whitespace
            find_value = self.data[hkey_find].strip()
            match_value = self.data[hkey_type].strip()
            # if we have a match return the value
            if match_value == value_to_match:
                return find_value
        # if we get to this point we have not found the key
        emsg = ('Cannot find keys: {0} in header matching {1}={2}. '
                '\n\t{3}')
        eargs = [key_to_find, key_to_match, value_to_match, func_name]
        raise LblException(emsg.format(*eargs))

    def get_hkey(self, key: Union[str, List[str]],
                 filename: Union[str, None] = None,
                 required: bool = True,
                 dtype: Any = None) -> Any:
        # deal with no filename
        if filename is None:
            filename = self.filename
            if filename is None:
                filename = 'Unknown'
        # ---------------------------------------------------------------------
        # deal with a list of keys (test all one by one for the correct key)
        if isinstance(key, list):
            drskey = ''
            for key_it in key:
                if key_it in self.data:
                    if self.data[key_it] not in ['None', '', None]:
                        drskey = key_it
                        break
                if key_it[len('HIERARCH '):] in self.data:
                    drskey = key_it[len('HIERARCH '):]
                    break
            if len(drskey) == 0:
                emsg = 'Cannot find keys: {0} in header'
                raise LblException(emsg.format(' or '.join(key)))
        else:
            drskey = str(key)
        # ---------------------------------------------------------------------
        # deal with hierarch keys being removed
        found_key = False

        if drskey not in self.data:
            # if drs key starts with HIERARCH then try to remove it
            #   as some keys have hierarch removed
            if drskey.startswith('HIERARCH '):
                sdrskey = drskey[len('HIERARCH '):]
                if sdrskey in self.data:
                    drskey = sdrskey
                    found_key = True
        else:
            found_key = True
        # ---------------------------------------------------------------------
        # test for key in header
        if found_key:
            try:
                if dtype is None:
                    return self.data[drskey]
                else:
                    try:
                        return dtype(self.data[drskey])
                    except Exception as e:
                        emsg = ('Cannot convert key {0} to {1} from header: {2}'
                                '\n\t{3}: {4}')
                        eargs = [drskey, str(dtype), filename, type(e), str(e)]
                        raise LblException(emsg.format(*eargs))
            except Exception as e:
                emsg = 'Cannot use key {0} from header: {1} \n\t{2}: {3}'
                eargs = [drskey, filename, type(e), str(e)]
                raise LblException(emsg.format(*eargs))
        elif not required:
            return None
        else:
            emsg = 'Key {0} not found in header: {1}'
            eargs = [drskey, filename]
            raise LblException(emsg.format(*eargs))

    def get_hkey_2d(self, key: str,
                    dim1: int, dim2: int, dtype: Type = float,
                    filename: Union[str, None] = None) -> np.ndarray:
        """
        Get a 2D list from the header

        :param key: str, the key with formatting to load i.e. XXX{number:04d}
                   where number = (row number * number of columns) + column number
                   where column number = dim2 and row number = range(0, dim1)
        :param dim1: int, the number of elements in dimension 1
                     (number of rows)
        :param dim2: int, the number of columns in dimension 2
                     (number of columns)
        :param dtype: type, the type to force the data to be (i.e. float, int)
        :param filename: str, the filename of the header (for error reporting)

        :return: np.ndarray, the value array, shape=(dim1, dim2)
        """
        # deal with no filename
        if filename is None:
            filename = self.filename
            if filename is None:
                filename = 'Unknown'
        # test for key in header
        if dtype is None:
            dtype = str
        # test for hierarch key (and remove it)
        if 'HIERARCH' in key:
            key2 = key[len('HIERARCH '):]
        else:
            key2 = None
        # create 2d list
        values = np.zeros((dim1, dim2), dtype=dtype)
        # loop around the 2D array
        dim1, dim2 = values.shape
        for it in range(dim1):
            for jt in range(dim2):
                # construct the key name
                keyname = _test_for_formatting(key, it * dim2 + jt)
                # deal with HIERARCH keys
                if keyname not in self.data and key2 is not None:
                    keyname = _test_for_formatting(key2, it * dim2 + jt)
                # try to get the values
                try:
                    # set the value
                    values[it][jt] = dtype(self.data[keyname])
                except KeyError:
                    emsg = 'Cannot find key {0} in header: {1}'
                    eargs = [keyname, filename]
                    raise LblException(emsg.format(*eargs))
        # return values
        return values

    def filter_by_hkey(self, key: str,
                       values: Union[List[str], str]) -> bool:
        """
        Filter by a header key (returns True if valid)

        :param key: str, the key in the header to check
        :param values: a list of string values to check against the header value
        :return:
        """
        # deal with key not in header
        if key not in self.data:
            return False
        # deal with non list values
        if not isinstance(values, (list, np.ndarray)):
            values = [values]
        # loop around values
        for value in values:
            if str(self.data[key]) == str(value):
                return True
        # if we get here return False
        return False


# =============================================================================
# Define functions
# =============================================================================
def _writable_and_again(function, path: str, exc: BaseException):
    """shutil.rmtree's onexc: an entry refused for its read-only attribute
    (Windows does not delete a read-only file) is made writable and removed
    again; any other failure is raised."""
    if isinstance(exc, PermissionError) and os.path.lexists(path) \
            and not os.path.islink(path):
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        function(path)
    else:
        raise exc


def remove_path(path: str) -> None:
    """
    Remove a file, a link (never what it points to) or a folder and all it
    holds, read-only files included: Windows refuses to delete a file with
    the read-only attribute, which a copied spectrum can carry from its
    original.

    :param path: str, what to remove

    :return: None
    """
    if os.path.islink(path):
        # a link to a folder is removed as a folder on Windows
        if os.name == 'nt' and os.path.isdir(path):
            os.rmdir(path)
        else:
            os.remove(path)
    elif os.path.isdir(path):
        shutil.rmtree(path, onexc=_writable_and_again)
    else:
        try:
            os.remove(path)
        except PermissionError:
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            os.remove(path)


@functools.lru_cache(maxsize=1)
def find_pdflatex() -> Optional[str]:
    """
    The pdflatex the reports are compiled with, or None.

    Tried in order: the LBL_PDFLATEX environment variable (the full path of
    the binary, for a TeX distribution that is not on the PATH); the PATH;
    and, outside Windows, the PATH of the user's login shell. A program
    started from a desktop launcher rather than from a terminal does not
    inherit what the shell's start-up files add to the PATH, which is where
    TeX distributions usually put themselves; asking the shell finds the
    same pdflatex as a terminal would, without assuming any install folder.
    On Windows the TeX installers put pdflatex on the system PATH.

    :return: str or None, the path of pdflatex
    """
    asked = os.environ.get('LBL_PDFLATEX')
    if asked:
        path = shutil.which(asked) or (asked if os.path.isfile(asked)
                                       else None)
        if path:
            return path
    found = shutil.which('pdflatex')
    if found or os.name == 'nt':
        return found
    shell = (os.environ.get('SHELL') or shutil.which('zsh')
             or shutil.which('bash') or shutil.which('sh'))
    if not shell:
        return None
    # a login shell first; an interactive one too, for a PATH set in the
    #   files only interactive shells read
    for flags in (['-l', '-c'], ['-l', '-i', '-c']):
        try:
            out = subprocess.run([shell] + flags + ['command -v pdflatex'],
                                 capture_output=True, text=True, timeout=15,
                                 stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            continue
        for line in reversed(out.stdout.splitlines()):
            line = line.strip()
            if line and os.path.isfile(line) and os.access(line, os.X_OK):
                return line
    return None


def check_file_exists(filename: str, fkind: Optional[str] = None,
                      required: bool = True) -> bool:
    """
    Check if a file exists

    :param filename: str, the filename
    :param fkind: str, the type of file we are checking
    :param required: bool, if required raise an error on not existing
    :return:
    """
    if os.path.exists(filename):
        return True
    elif required:
        if fkind is not None:
            emsg = '{0} file {1} cannot be found'
            eargs = [fkind.capitalize(), filename]
        else:
            emsg = 'File {1} cannot be found'
            eargs = [None, filename]
        raise LblException(emsg.format(*eargs))
    else:
        return False


def check_directory(directory: str) -> str:
    """
    Checks 1. if directory exists 2. if directory is a directory

    :param directory: str, the directory to check

    :return: str, returns the directory after checking
    """
    # make directory a real path
    directory = os.path.realpath(directory)
    # check that directory path exists
    if not os.path.exists(directory):
        emsg = 'Directory "{0}" does not exist'
        eargs = [directory]
        raise LblException(emsg.format(*eargs))
    # check that directory is actually a directory
    if not os.path.isdir(directory):
        emsg = 'Directory "{0}" does not exist'
        eargs = [directory]
        raise LblException(emsg.format(*eargs))
    # return directory
    return directory


def make_dir(path: str, directory: str, kind: str,
             subdir: Union[str, None] = None,
             verbose: bool = True) -> str:
    """
    Make a directory path will be path/directory/subdir or path/directory

    :param path: str, path directory will be created in
    :param directory: str, directory to create
    :param kind: str, what is the directory (for error message)
    :param subdir: str or None, if set adds a sub directory to path
    :param verbose: bool, if True prints when directory exists

    :return: str, the absolute path created
    """

    # construct absolute path
    if subdir is None:
        abspath = Path(path).joinpath(directory)
    else:
        abspath = Path(path).joinpath(directory, subdir)
    # check if directory exists
    if abspath.exists():
        if verbose:
            msg = '{0} directory exists (Path={1})'
            margs = [kind, str(abspath)]
            log.general(msg.format(*margs))
        # return absolute path directory
        return str(abspath)
    # else try to create directory
    else:
        try:
            # make directory path. exist_ok: another run started at the same
            #   moment in the same DATA_DIR (a queue of wraps) may have made
            #   it since the check above; that is not an error (it stopped
            #   every run but the first with FileExistsError)
            if subdir is not None:
                abspath.parent.mkdir(exist_ok=True)
            abspath.mkdir(exist_ok=True)
            # return absolute path directory
            return str(abspath)
        except Exception as e:
            emsg = 'Cannot create {0} directory. Path={1} \n\t{2}: {3}'
            eargs = [kind, str(abspath), type(e), str(e)]
            raise LblException(emsg.format(*eargs))


#: the subfolders of DATA_DIR/models, by what they hold. The others are
#:   named by instrument and DATA_SOURCE: template_<INSTRUMENT>_<SOURCE>
#:   (the vetted templates, lbl.core.vetted) and pca2d_<INSTRUMENT>_<SOURCE>
#:   (the PCA2D observer bases one keeps, lbl.pca2d.basis)
MODEL_SUBDIRS = dict(phoenix='stellar models (PHOENIX)',
                     tellurics='the TAPAS model (tapas_lbl.fits)',
                     resproj='RESPROJ tables (temperature gradients, PCA2D'
                             ' star components)',
                     masks='default masks',
                     **{'default-blaze': 'the default blaze of each setup that'
                                         ' needs one, blaze_<INSTRUMENT>_'
                                         '<DATA_SOURCE>.fits (Instrument.'
                                         'blaze_path)'})


def model_subdir(kind: str, instrument: str, data_source: str) -> str:
    """The subfolder of DATA_DIR/models of an instrument and DATA_SOURCE,
    kind 'template' or 'pca2d': template_SPIROU_APERO, pca2d_NIRPS_HE_CADC"""
    return '{0}_{1}_{2}'.format(kind, str(instrument or 'UNKNOWN').upper(),
                                str(data_source or 'UNKNOWN').upper())


def model_path(model_dir: str, subdir: str, filename: str) -> str:
    """
    A file of DATA_DIR/models, in its subfolder: model_dir/subdir/filename.
    The subfolder is made if needed, and a file of that name still at the
    top of models/ (older versions of LBL kept every model file there) is
    moved into it. An absolute filename is returned as it is.

    :param model_dir: str, the models folder (MODEL_DIR)
    :param subdir: str, a key of MODEL_SUBDIRS or a model_subdir() name
    :param filename: str, the file's name

    :return: str, the file's path (it may not exist)
    """
    if os.path.isabs(filename):
        return filename
    folder = os.path.join(model_dir, subdir)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    legacy = os.path.join(model_dir, filename)
    if not os.path.exists(path) and os.path.isfile(legacy):
        try:
            os.replace(legacy, path)
            log.general('Moved {0} into models/{1}'.format(filename, subdir))
        except OSError:
            # another run moved it first
            pass
    return path


#: what sort_models moves from the top of models/ into a subfolder, by the
#:   start of the file's name (lower case)
MODEL_PREFIXES = (('lte', 'phoenix'), ('wave_phoenix', 'phoenix'),
                  ('tapas', 'tellurics'), ('temperature_gradient', 'resproj'),
                  ('strpca', 'resproj'))


def sort_models(model_dir: str, instrument: str, data_source: str) -> list:
    """
    Move the files at the top of models/ (where older versions of LBL kept
    them all) into their subfolders: the stellar models, TAPAS, the
    RESPROJ tables, and this instrument's vetted depot files
    (vetted_<object>_<instrument>.fits) into template_<INSTRUMENT>_<SOURCE>.
    Anything else (a default mask, a file someone put there) is left, and
    moved by model_path when LBL looks for it.

    :param model_dir: str, the models folder (MODEL_DIR)
    :param instrument: str, the run's INSTRUMENT
    :param data_source: str, the run's DATA_SOURCE

    :return: list of str, the files moved
    """
    vetted_suffix = '_{0}.fits'.format(str(instrument).lower())
    moved = []
    for name in sorted(os.listdir(model_dir)):
        lower = name.lower()
        if not os.path.isfile(os.path.join(model_dir, name)) or \
                not lower.endswith('.fits'):
            continue
        subdir = None
        for prefix, folder in MODEL_PREFIXES:
            if lower.startswith(prefix):
                subdir = folder
                break
        if lower.startswith('vetted_') and lower.endswith(vetted_suffix):
            subdir = model_subdir('template', instrument, data_source)
        if subdir is not None:
            model_path(model_dir, subdir, name)
            moved.append(name)
    return moved


def find_files(path_list: List[Path],
               prefix: Optional[str] = None,
               suffix: Optional[str] = None,
               contains: Optional[str] = None,
               hkeys: Optional[Dict[str, Union[List[str], str]]] = None,
               use_tqdm: bool = True) -> List[str]:
    # get tqdm
    tqdm = base.tqdm_module(use_tqdm, log.console_verbosity)
    # storage for valid files
    valid_files = []
    # loop around files
    for filename in tqdm(path_list):
        # assume file is valid at start
        valid = True
        # deal with prefix
        if prefix not in [None, 'None', '', 'Null']:
            if not str(filename).startswith(prefix):
                continue
        # deal with suffix
        if suffix not in [None, 'None', '', 'Null']:
            if not str(filename).endswith(suffix):
                continue
        # deal with contains
        if contains not in [None, 'None', '', 'Null']:
            if contains not in str(filename):
                continue
        # deal with header keys
        if hkeys is not None:
            # skip non-fits file
            if not str(filename).endswith('.fits'):
                continue
            # load header
            hdr = load_header(str(filename), 'fits file')
            hdr = LBLHeader.from_fits(hdr)

            valid = True
            # loop around hkeys
            for hkey in hkeys:
                # check value
                valid &= hdr.filter_by_hkey(hkey, hkeys[hkey])
        # add to valid files if we have got to here
        if valid:
            valid_files.append(filename)

    return valid_files


def files_to_clean(path: str, dir_suffix: str = '',
                   include_files: Optional[List[str]] = None,
                   dir_regex: Optional[str] = None) -> List[str]:
    """
    The files clean_directory removes (the same arguments), without removing
    them: what a reset would delete can be said before it is done

    :return: list of str, the files (links not followed into folders)
    """
    if not os.path.exists(path):
        return []
    if isinstance(include_files, str):
        include_files = [include_files]
    pattern = re.compile(dir_regex) if dir_regex else None
    files = []
    for _root, _dirs, _files in os.walk(path):
        if pattern is not None:
            # a directory below path whose name matches, or inside one
            relpath = os.path.relpath(_root, path)
            parts = [] if relpath == os.curdir else relpath.split(os.sep)
            if not any(pattern.search(part) for part in parts):
                continue
        # dir_suffix
        elif not _root.endswith(dir_suffix):
            continue
        for filename in _files:
            if include_files is not None:
                if filename not in include_files:
                    continue
            files.append(os.path.join(_root, filename))
    return [name for name in files if os.path.isfile(name)]


def clean_directory(path: str, logmsg: bool = True,
                    dir_suffix: str = '',
                    include_files: Optional[List[str]] = None,
                    dir_regex: Optional[str] = None):
    """
    Remove all files from a directory

    :param path: str, path to clean
    :param logmsg: bool, if True log cleaning
    :param dir_suffix: str, if not '' only clean directories that end with this
    :param include_files: list of str (or one str), if not None only clean
                          files with these exact names
    :param dir_regex: str, if set only clean the files of the directories
                      below path whose name matches it, and of their
                      sub-directories (dir_suffix is then not used)

    :return: None, removes files
    """
    # if directory does not exist do not clean
    if not os.path.exists(path):
        return
    # one file name is a list of one (not a string to test substrings of)
    if isinstance(include_files, str):
        include_files = [include_files]
    pattern = re.compile(dir_regex) if dir_regex else None
    # log cleaning
    if pattern is not None:
        msg = 'Cleaning directory {0} --directories={1}'
        log.general(msg.format(path, dir_regex))
    elif len(dir_suffix) == 0:
        log.general('Cleaning directory {0}'.format(path))
    else:
        msg = 'Cleaning directory {0} --suffix={1}'
        log.general(msg.format(path, dir_suffix))
    # loop around files
    for filename in files_to_clean(path, dir_suffix, include_files,
                                   dir_regex):
        # if filename is a file then remove it
        if os.path.isfile(filename):
            # noinspection PyBroadException
            try:
                if logmsg:
                    log.general('\t\tRemoving file: {0}'.format(filename))
                os.remove(filename)
            except Exception as _:
                pass


# =============================================================================
# Define fits functions
# =============================================================================
#: the key of a product of an ESO pipeline (espdr: NIRPS, HARPS, HARPS-N at
#:    the TNG, ESPRESSO), in its primary header. These pipelines write 0
#:    where they have no data: read as NaN (eso_zeros_as_nan)
ESO_PRODUCT_KEY = 'HIERARCH ESO PRO CATG'


def eso_zeros_as_nan(data: np.ndarray, primary_header) -> np.ndarray:
    """
    An image of a product of an ESO pipeline with its 0 as NaN: the pipeline
    writes 0 where it has no data (a NaN placeholder), and a 0 read as a
    flux, a blaze or an error makes divisions by zero and lines of no data
    that look measured. A file whose primary header has no ESO_PRODUCT_KEY
    (APERO's, the CADC's, the DRS's e2ds, SOPHIE's...) is returned as it
    is, and so are tables and images of integers (QUALDATA).

    :param data: np.ndarray, the data read
    :param primary_header: the file's primary header

    :return: np.ndarray, the data, its 0 as NaN for such a product
    """
    if primary_header is None or ESO_PRODUCT_KEY not in primary_header:
        return data
    if data.dtype.kind != 'f' or data.ndim == 0:
        return data
    data[data == 0] = np.nan
    return data


def load_fits(filename: str,
              kind: Union[str, None] = None,
              extnum: Optional[int] = None,
              extname: Optional[str] = None) -> np.ndarray:
    """
    Standard way to load fits files. The images of a product of an ESO
    pipeline have their 0, the pipeline's placeholder for no data, as NaN
    (eso_zeros_as_nan)

    :param filename: str, the filename
    :param kind: the kind (for error message)
    :param extnum: int, the extension number (if not given uses the first
                   with data, as fits.getdata)
    :param extname: the extension name (if not given uses extnum)

    :return: np.ndarray, the data
    """
    # deal with no kind
    if kind is None:
        kind = 'fits file'
    # try to load fits file
    try:
        with fits.open(filename) as hdulist:
            if extnum is not None:
                data = hdulist[extnum].data
            elif extname is not None:
                data = hdulist[extname].data
            else:
                # the first extension with data, as fits.getdata takes it
                data = next((hdu.data for hdu in hdulist
                             if hdu.data is not None), None)
                if data is None:
                    raise IndexError('no data in any extension')
            data = np.array(data)
            primary = hdulist[0].header
    except Exception as e:
        emsg = 'Cannot load {0}. Filename: {1} \n\t{2}: {3}'
        eargs = [kind, filename, type(e), str(e)]
        raise LblException(emsg.format(*eargs))
    return eso_zeros_as_nan(data, primary)


def load_fits_multi(filename: str, extnames: List[str],
                    header_extname: str, kind: Union[str, None] = None
                    ) -> Tuple[List[np.ndarray], fits.Header]:
    """
    Load several image extensions (by name) and one extension header from a
    fits file, opening the file once. Same data and header as load_fits and
    load_header (np.array copies of the data, an ESO product's 0 as NaN, a
    copy of the header).

    :param filename: str, the filename
    :param extnames: list of str, the extension names to load the data of
    :param header_extname: str, the extension name to load the header of
    :param kind: the kind (for error message)

    :return: tuple, 1. list of data arrays (same order as extnames),
             2. the header of header_extname
    """
    # deal with no kind
    if kind is None:
        kind = 'fits file'
    # try to load fits file
    try:
        with fits.open(filename) as hdulist:
            primary = hdulist[0].header
            datas = [eso_zeros_as_nan(np.array(hdulist[extname].data),
                                      primary) for extname in extnames]
            header = hdulist[header_extname].header.copy()
    except Exception as e:
        emsg = 'Cannot load {0}. Filename: {1} \n\t{2}: {3}'
        eargs = [kind, filename, type(e), str(e)]
        raise LblException(emsg.format(*eargs))
    return datas, header


def load_header(filename: str,
                kind: Union[str, None] = None,
                extnum: Optional[int] = None,
                extname: Optional[str] = None) -> fits.Header:
    """
    Standard way to load fits file header only

    :param filename: str, the filename
    :param kind: the kind (for error message)
    :param extnum: int, the extension number (if not given uses first)
    :param extname: the extension name (if not given uses extnum)

    :return: FITS header, the header
    """
    # deal with no kind
    if kind is None:
        kind = 'fits file'
    # if dealing with a mask we don't use extnum or extname
    #    (mask comes from lbl
    if 'mask' in kind.lower():
        extnum = None
        extname = None
    # try to load fits file
    try:
        if extnum is not None:
            header = fits.getheader(filename, ext=extnum)
        elif extname is not None:
            header = fits.getheader(filename, extname=extname)
        else:
            header = fits.getheader(filename)
    except Exception as e:
        emsg = 'Cannot load {0}. Filename: {1} \n\t{2}: {3}'
        eargs = [kind, filename, type(e), str(e)]
        raise LblException(emsg.format(*eargs))
    return header.copy()


def copy_header(header1: fits.Header, header2: fits.Header) -> fits.Header:
    """
    Copy all non-forbidden header keys from header2 to header1

    :param header1: header to update
    :param header2: header to copy from

    :return: fits.Header, header1 updated with keys from header2
    """
    # loop around all keys from header 2
    for key in header2:
        # skip forbidden keys
        if key in FORBIDDEN_KEYS:
            continue
        # get value and comment from header2
        value = copy.deepcopy(header2[key])
        comment = str(header2.comments[key])
        # push into header 1
        with warnings.catch_warnings(record=True) as _:
            header1[key] = (value, comment)
    # return header 1
    return header1


# complex write inputs
FitsData = Union[List[Union[Table, np.ndarray, None]], Table, np.ndarray, None]
FitsHeaders = Union[LBLHeader, List[Union[LBLHeader, None]],
                    List[Union[fits.Header, None]], fits.Header, None]
FitsDtype = Union[List[Union[str, None]], str, None]


def write_fits(filename: str, data: FitsData = None,
               header: FitsHeaders = None, dtype: FitsDtype = None,
               names: Union[List[str], str, None] = None):
    """
    Write a fits file to disk

    :param filename: str, the filename to write to
    :param data: list of tables/images (or a single table/image) to write to
                 fits file
    :param header: list of headers (or single header) to write to fits file
    :param dtype: list of 'image' or 'table' to identify the data types for
                  writing to fits file
    :param names: list of names or None, if set this sets the EXTNAMEs for each
                  extension of the fits file

    :return: None, writes fits file to 'filename'
    """
    # -------------------------------------------------------------------------
    # deal with non list data
    if data is None:
        data = [None]
        names = [None]
    elif isinstance(data, (Table, np.ndarray)):
        data = [data]
        names = [names]
    # -------------------------------------------------------------------------
    # deal with non list header
    if header is None:
        header = [None] * len(data)
    elif isinstance(header, LBLHeader):
        header = [header.to_fits()]
    elif isinstance(header, fits.Header):
        header = [header]
    # deal with no names
    if names is None:
        names = [None] * len(data)
    # -------------------------------------------------------------------------
    # fix header unicode
    for it in range(len(header)):
        # deal with no header
        if header[it] is None:
            continue
        # loop around headers
        for key in header[it]:
            if isinstance(header[it][key], str):
                value = header[it][key].encode('ascii', 'ignore').decode('ascii')
                header[it][key] = value
    # -------------------------------------------------------------------------
    # deal with non list dtype
    if dtype is None:
        dtype = [None] * len(data)
    elif isinstance(dtype, str):
        dtype = [dtype]
    # -------------------------------------------------------------------------
    # deal with wrong length of headers
    if len(header) != len(data):
        emsg = 'header (len={0}) must be same length as data (len={1})'
        eargs = [len(header), len(data)]
        raise LblException(emsg.format(*eargs))
    # -------------------------------------------------------------------------
    # deal with wrong length of dtypes
    if len(dtype) != len(data):
        emsg = 'dtype (len={0}) must be same length as data (len={1})'
        eargs = [len(dtype), len(data)]
        raise LblException(emsg.format(*eargs))
    # -------------------------------------------------------------------------
    # push primary header
    hdu0 = fits.PrimaryHDU()
    # add data to primary header
    if data[0] is not None:
        # shouldn't really put any data here - but if we are make sure the data
        #   is a numpy array
        hdu0.data = np.array(data[0])
        # print warning
        wmsg = 'Do not put data in primary extension (File: {0})'
        wargs = [filename]
        log.warning(wmsg.format(*wargs))
    # add primary header
    if header[0] is not None:
        # must append keys for primary extension
        for key in header[0]:
            value = header[0][key]
            comment = header[0].comments[key]
            # skip keys already present
            if key in hdu0.header:
                continue
            # skip forbidden keys
            if key in FORBIDDEN_KEYS:
                continue
            # skip comments
            # noinspection PyProtectedMember
            if isinstance(value, fits.header._HeaderCommentaryCards):
                continue
            # add key
            with warnings.catch_warnings(record=True) as _:
                header_set(hdu0.header, key, value, comment)
    # add primary extension to hdu list
    hdus = [hdu0]
    # -------------------------------------------------------------------------
    # push other extensions
    if len(data) > 1:
        # loop around other extensions
        for ext in range(1, len(data)):
            # add name of extension if given
            if names[ext] is not None:
                # deal with no header
                if header[ext] is None:
                    header[ext] = fits.Header()
                # convert to fits header if needed
                elif isinstance(header[ext], LBLHeader):
                    header[ext] = header[ext].to_fits()
                # add extension name to header
                header[ext]['EXTNAME'] = names[ext]
            # deal with type = image
            if dtype[ext] == 'image':
                hdu_ext = fits.ImageHDU(data[ext], header=header[ext])
            elif dtype[ext] == 'table':
                hdu_ext = fits.BinTableHDU(data[ext], header=header[ext])
            else:
                # create error message
                emsg = ('dtype invalid must be "image" or "table" '
                        '(current value = {0})')
                eargs = [dtype[ext]]
                # raise error
                raise LblException(emsg.format(*eargs))
            # append to hdu list
            hdus.append(hdu_ext)
    # -------------------------------------------------------------------------
    # try to write to disk
    hdulist = fits.HDUList(hdus)
    try:
        with warnings.catch_warnings(record=True) as _:
            hdulist.writeto(filename, overwrite=True)
    except Exception as e:
        # construct error message
        emsg = 'Could not write file: {0}\n\t{1}: {2}'
        eargs = [filename, type(e), str(e)]
        raise LblException(emsg.format(*eargs))


def get_urlfile(url: str, name: str, savepath: str, required: bool = True):
    """
    Get the file from url

    :param url: str, the url to get the file from
    :param name: str, the name of the file (for logging)
    :param savepath:, str, the absolute path to the file save location
    :param required: bool, if True raise an error if the file is not found

    :return: None
    """
    # check if we have the tapas file
    if not os.path.exists(savepath):
        # log that we are downloading tapas file
        msg = 'Downloading {0} file \n\tfrom: {1} \n\tto {2}'
        margs = [name, url, savepath]
        log.general(msg.format(*margs))
        # attempt to download the data
        try:
            wget.download(url, savepath)
            log.general('\nDownloaded {0} file.'.format(name))
        except Exception as e:
            if os.path.exists(savepath):
                os.remove(savepath)
            if not required:
                msg = 'Skipped {0} file. Missing from server.'
                margs = [name]
                log.general(msg.format(*margs))
                return
            emsg = 'Cannot download {0} file: {1}\n\tError {2}: {3}'
            eargs = [name, url, type(e), str(e)]
            raise base_classes.LblException(emsg.format(*eargs))


# =============================================================================
# Define hdf functions
# =============================================================================
def hdf_to_e2ds(store_key: str, filename: str, ext: int, norders: int,
                orderlist: List[int], npixels: int,
                subkey: Optional[str] = None) -> np.ndarray:
    # Open the HDFStore
    with pd.HDFStore(filename) as store:
        # deal with not having blaze_blue in HDFstore
        if store_key not in store:
            emsg = '{0} is not in HDFStore for {1}'
            eargs = [store_key, filename]
            raise LblException(emsg.format(*eargs))
        # get the blaze blue from store
        if subkey is None:
            image_df = store[store_key][ext]
        else:
            image_df = store[store_key][subkey][ext]
        # make blaze numpy array
        image = np.ones((norders, npixels))
        # loop around orders and populate blaze
        for it, order_num in enumerate(orderlist):
            image[it] = image_df[order_num]
    # return image
    return image


def hdf_to_header(storekey: str, filename: str):
    # Open the HDFStore
    with pd.HDFStore(filename) as store:
        # create a new LBL header
        new = LBLHeader()
        # deal with key not in store
        if storekey not in store:
            emsg = 'Cannot find header in file {0} using key {1}'
            eargs = [filename, storekey]
            raise LblException(emsg.format(*eargs))
        # get the header
        hdr_df = store[storekey]
        # loop around keys and add them to the header dictionary
        for key in hdr_df.index.values:
            outkey = str(key)
            # remove HIERARCH from key
            while outkey.startswith('HIERARCH '):
                outkey = outkey[len('HIERARCH '):]
            # copy key into new LBL Header
            new[outkey] = copy.deepcopy(hdr_df[key])
            new.comments[outkey] = ''
        # set filename
        new.filename = filename
    # return the new LBL header
    return new


def save_data_to_hdfstore(filename: str, columns: Dict[str, List[np.ndarray]],
                          indices: Dict[str, list], image_storekey: str,
                          header: LBLHeader, header_storekey: str):
    # -------------------------------------------------------------------------
    # get pandas multi-index
    all_indices = []
    for key in indices:
        all_indices.append(indices[key])
    all_combinations = list(itertools.product(*all_indices))
    index = pd.MultiIndex.from_tuples(all_combinations, names=indices.keys())
    # -------------------------------------------------------------------------
    # create the dataframe to hold the data and header
    df_image = pd.DataFrame(columns, index=index)
    df_header = pd.Series(header.data)
    # -------------------------------------------------------------------------
    # push into hdf
    with warnings.catch_warnings(record=True) as _:
        df_image.to_hdf(filename, key=image_storekey)
        df_header.to_hdf(filename, key=header_storekey)


# =============================================================================
# Define table functions
# =============================================================================
TableReturn = Union[Table, Tuple[Table, LBLHeader], None, Tuple[None, None]]


def load_table(filename: str, kind: Union[str, None] = None,
               fmt: str = 'fits', get_hdr: bool = False,
               extname: Optional[str] = None, required: bool = True
               ) -> TableReturn:
    """
    Standard way to load table

    :param filename: str, the filename
    :param kind: the kind (for error message)
    :param fmt: str, the format of the table (i.e. csv or fits)
                   defaults to 'fits'
    :param get_hdr: bool, whether to get the header or not
    :param extname: str or None, if set load a specific extension

    :return: astropy.table.Table, the table loaded
    """
    # deal with no kind
    if kind is None:
        kind = '{0} table'.format(fmt)
    # try to load fits file
    try:
        with warnings.catch_warnings(record=True) as _:
            if extname is not None:
                table = Table.read(filename, format=fmt, hdu=extname)
            else:
                table = Table.read(filename, format=fmt)
    except Exception as e:
        if not required:
            # deal with an expected table + header return
            if get_hdr:
                return None, None
            # otherwise just return None
            else:
                return None
        emsg = 'Cannot load {0}. Filename: {1} \n\t{2}: {3}'
        eargs = [kind, filename, type(e), str(e)]
        raise LblException(emsg.format(*eargs))
    # need to fix the table for masked values
    table = no_mask_table(table)
    # deal with obtaining table header
    if get_hdr:
        # get header
        hdr = fits.getheader(filename)
        # convert hdr to LBLHeader
        hdr = LBLHeader.from_fits(hdr)
        # return table and header
        return table, hdr
    else:
        return table


def load_table_and_header(filename: str, header_extname: str,
                          kind: Union[str, None] = None
                          ) -> Tuple[Table, fits.Header]:
    """
    Load the first table of a fits file and the header of extension
    header_extname, opening the file once. Same table as
    load_table(filename) (Table.read opens the file with
    character_as_bytes=True and memmap=False, then reads the first table
    HDU) and same header as load_header(filename, extname=header_extname).

    :param filename: str, the filename
    :param header_extname: str, the extension name of the header to load
    :param kind: str, the kind of file (for error messages)

    :return: tuple, 1. the table (no masked columns), 2. the header (copy)
    """
    if kind is None:
        kind = 'fits table'
    try:
        with warnings.catch_warnings(record=True) as _:
            with fits.open(filename, character_as_bytes=True,
                           memmap=False) as hdulist:
                table = Table.read(hdulist, format='fits')
                header = hdulist[header_extname].header.copy()
    except Exception as e:
        emsg = 'Cannot load {0}. Filename: {1} \n\t{2}: {3}'
        eargs = [kind, filename, type(e), str(e)]
        raise LblException(emsg.format(*eargs))
    return no_mask_table(table), header


def no_mask_table(table: Table) -> Table:
    """
    Deal with masked tables by converting them to normal tables.
    This is needed for some functions that do not work with masked tables.
    """
    # deal with non tables
    if not isinstance(table, Table):
        return table
    # loop around columns and look for "mask"
    for col in table.columns:
        if hasattr(table[col], 'mask'):
            # copy the table to remove the "mask" - they are set to NaNs
            table[col] = np.array(table[col].data)
    # return the table
    return table


def write_table(filename: str, table: Table, fmt: str = 'fits',
                overwrite: bool = True):
    """
    Standard way to write a table to disk

    :param filename: str, the absolute path to write the table to
    :param table: astropy.table.Table, the table to write
    :param fmt: str, astropy.table format
    :param overwrite: bool, if True overwrites existing file

    :return: None
    """
    try:
        table.write(filename, format=fmt, overwrite=overwrite)
    except Exception as e:
        emsg = 'Cannot write table {0} to disk \n\t{1}: {2}'
        eargs = [filename, type(e), str(e)]
        raise LblException(emsg.format(*eargs))


def generate_checksum(filename: str, size: int = 16) -> Optional[str]:
    """
    Generate a checksum for a file

    :param filename: str, the filename to generate the checksum for

    :return: str or None, the checksum or None if cannot generate
    """
    try:
        with open(filename, 'rb') as f:
            # read the file in chunks
            checksum = hashlib.md5()
            for chunk in iter(lambda: f.read(1 << 20), b""):
                checksum.update(chunk)
            # return the checksum
            return checksum.hexdigest()[:size]
    except Exception as _:
        return None


def check_hash(filename: str, prev_checksum: Optional[str] = None) -> bool:
    """
    Check the checksum of a file against a previous checksum

    :param filename: str, the filename to check
    :param prev_checksum: str, the previous checksum to check against

    :return: bool, True if checksums match, False otherwise
    """
    # deal with no check sum
    if prev_checksum is None:
        return False
    # generate the checksum for the file
    str_checksum = generate_checksum(filename)
    # deal with no checksum
    if str_checksum is None:
        return False
    # compare the checksums
    return str_checksum == prev_checksum


# =============================================================================
# Define table functions
# =============================================================================
def _test_for_formatting(key: str, number: Union[int, float]) -> str:
    """
    Specific test of a string that may either be:

    key   or {key}{number}

    e.g. if key = XXX{0}  --> XXX{number}
    e.g. if key = XXX --> XXX

    Note if XXX{0:.3f} number must be a float

    :param key: str, the key to test (and return if no formatting present)
    :param number: int or float, depending on format of key (and key present)
    :return: str, the ouput either modified (if with formatting) or "key"
    """
    # test the formatting by entering a number as format
    test_str = key.format(number)
    # if they are the same after test return key with the key and number in
    if test_str == key:
        return '{0}{1}'.format(key, number)
    # else we just return the test string
    else:
        return test_str


# =============================================================================
# Start of code
# =============================================================================
if __name__ == "__main__":
    # print hello world
    print('Hello World')

# =============================================================================
# End of code
# =============================================================================
