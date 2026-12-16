#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SIMBAD, asked through its Python client (astroquery.simbad, on SIMBAD's TAP
service at the CDS, or at its CfA mirror when the CDS does not answer:
SERVERS), for the window's archive search and Teff, the PCA2D report and
the astrometry of the secular acceleration. Not through a web page or CDS's
Sesame resolver: a service that takes a script for a robot can block it,
and Sesame can be down while SIMBAD's TAP service answers in a fraction of
a second.

A name is asked as it is written, then as SIMBAD writes it
(name_variants): TOI_1234, TOI 1234 and TOI1234 are TOI-1234, Gl_699 is
GJ 699, and LBL's suffixes (_tc, _pca2d...) are taken off.

@author: artigau
"""
import re
import threading
import time
from typing import Any, Dict, List, Optional

# =============================================================================
# Define variables
# =============================================================================
#: seconds a request to SIMBAD may take to connect, then to answer: a
#:   server that does not take the connection is left quickly for the next
CONNECT_TIMEOUT = 5
TIMEOUT = 30
#: seconds a query may take on one server all told: a server that takes
#:   the connection and sends its answer a trickle at a time starts
#:   TIMEOUT again at each one (2026-11-19: the CfA mirror held a request
#:   478 s with a 30 s TIMEOUT, while the CDS gave 404)
DEADLINE = 40
#: seconds a server that did not answer is left aside: the queries that
#:   follow (the names of a dispatch, a report's) are not each held as
#:   long again; after it, the server is asked again
DOWN_FOR = 120
#: SIMBAD's servers, the CDS first, then its mirror at the CfA, which serves
#:   the same TAP tables. A query that no server before has answered goes
#:   to the next, and the server that answered is asked first afterwards
#:   (2026-11-03: the CDS took no connection while the CfA answered in 0.3 s)
SERVERS = ['simbad.cds.unistra.fr', 'simbad.harvard.edu']
#: what LBL and its users append to a star's name: the telluric cleaning
#:   (_tc), an injection test (_inj), PCA2D's corrections (_pca2d...) and
#:   residuals (_residuals...), an instrument, a data source (HD10700_EXPRES,
#:   ADLeo_HARPSN_ESO)
SUFFIXES = re.compile(r'(_tc|_inj|_pca2d[0-9A-Za-z._+-]*|'
                      r'_residuals[0-9A-Za-z._+-]*|'
                      r'_(SPIROU|NIRPS|NIRPS_HE|'
                      r'NIRPS_HA|HARPS|HARPSN|HARPS-N|ESPRESSO|EXPRES|NEID|'
                      r'MAROONX|MAROON-X|CARMENES|SOPHIE|CORALIE|ESPADONS|'
                      r'ESO|CADC|APERO|ORIG|ESSP))+$', re.I)
#: catalogues whose numbers SIMBAD writes in one way, and that way
FAMILIES = ((r'TOI', 'TOI-{0}'), (r'TIC', 'TIC {0}'),
            (r'GJ|GL|GLIESE', 'GJ {0}'), (r'HD', 'HD {0}'),
            (r'HIP', 'HIP {0}'), (r'LHS', 'LHS {0}'), (r'K2', 'K2-{0}'),
            (r'KEPLER', 'Kepler-{0}'), (r'WASP', 'WASP-{0}'))

_SIMBAD = None
#: server: when it last did not answer (time.time())
_DOWN: Dict[str, float] = {}


# =============================================================================
# Define functions
# =============================================================================
def toi_number(name: Any) -> Optional[str]:
    """
    The TOI number of a name in any spelling: TOI-1234, TOI 1234, TOI_1234,
    TOI1234 and TOIM1234 (M for the dash, as folder names write it), with a
    planet's .01 or LBL's suffixes after it

    :param name: a name

    :return: str, the number without leading zeros, or None for a name that
             is not a TOI's
    """
    found = re.match(r'^\s*TOI(?:[\s_-]|M)*0*(\d+)(?:\.\d+)?(?![0-9])',
                     str(name or ''), re.I)
    return found.group(1) if found else None


def name_variants(name: Any) -> List[str]:
    """
    The spellings a name is asked of SIMBAD in, the name as written first:
    without LBL's suffixes, with spaces for underscores, and as SIMBAD writes
    the catalogues of FAMILIES (TOI_1234 -> TOI-1234, gl699 -> GJ 699,
    GJ_15A -> GJ 15 A)

    :param name: a name

    :return: list of str, without repeats
    """
    raw = str(name or '').strip()
    out = []
    for base in (raw, SUFFIXES.sub('', raw)):
        if not base:
            continue
        spaced = re.sub(r'_+', ' ', base).strip()
        # words run together (EpsilonEridani, ADLeo), and an M between
        #   digits for a minus sign (TYC_3980M1081M1): SIMBAD knows
        #   'Epsilon Eridani', 'AD Leo' and 'TYC 3980-1081-1'
        words = re.sub(r'(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])', ' ',
                       spaced)
        minus = re.sub(r'(?<=\d)M(?=\d)', '-', words)
        out += [base, spaced, words, minus]
        for family, spelled in FAMILIES:
            found = re.match(
                r'^(?:{0})[\s_-]*0*(\d+)(?:[\s_-]*([A-Ca-c]))?$'.format(
                    family), base, re.I)
            if found:
                component = ' ' + found.group(2).upper() \
                    if found.group(2) else ''
                out.append(spelled.format(found.group(1)) + component)
        # a TOI's planet (TOI-1452.01, TOI_1452.01): its star
        if toi_number(base):
            out.append('TOI-' + toi_number(base))
    return [one for one in dict.fromkeys(out) if one]


def _simbad():
    """The client, made once, its requests given CONNECT_TIMEOUT and TIMEOUT
    (astroquery's own timeout is how long SIMBAD may work on a query, not
    how long the network may take: a service that does not answer would
    hold a report or the window for as long as the connection stays open)"""
    global _SIMBAD
    if _SIMBAD is None:
        from astroquery.simbad import Simbad
        simbad = Simbad()
        session = simbad._session
        request = session.request

        def with_timeout(method, url, **kwargs):
            kwargs.setdefault('timeout', (CONNECT_TIMEOUT, TIMEOUT))
            return request(method, url, **kwargs)
        session.request = with_timeout
        _SIMBAD = simbad
    return _SIMBAD


def _value(value: Any) -> Any:
    """A table cell as Python: None where it is masked, str for text"""
    import numpy as np
    if value is np.ma.masked or value is None:
        return None
    if isinstance(value, bytes):
        return value.decode('utf-8', 'replace')
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def quoted(text: Any) -> str:
    """A string as an ADQL literal"""
    return "'{0}'".format(str(text).replace("'", "''"))


def _within(seconds: float, func, *args):
    """func(*args), waited for `seconds` at most (TimeoutError after: the
    call is left to end in its own thread, which holds nothing)"""
    out: Dict[str, Any] = {}

    def run():
        try:
            out['value'] = func(*args)
        except BaseException as exc:                      # noqa: BLE001
            out['error'] = exc
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise TimeoutError('no answer in {0:g} s'.format(seconds))
    if 'error' in out:
        raise out['error']
    return out['value']


def _no_answer(exc: BaseException) -> bool:
    """whether an error says the server did not answer (not reached, timed
    out, an HTTP error), rather than that it refused the query"""
    try:
        from pyvo.dal.exceptions import DALServiceError
    except ImportError:
        DALServiceError = OSError
    return isinstance(exc, (OSError, DALServiceError))


def tap(query: str) -> List[Dict[str, Any]]:
    """
    The rows of an ADQL query of SIMBAD's tables, each server given
    DEADLINE seconds, a server that did not answer left aside DOWN_FOR

    :param query: str, the query

    :return: list of dict, column -> value (None where SIMBAD has none)

    :raises OSError: SIMBAD could not be asked, or no server answered
    """
    try:
        client = _simbad()
    except ImportError as exc:
        raise OSError('astroquery is not installed (pip install astroquery):'
                      ' SIMBAD cannot be asked') from exc

    def ask(server):
        # the server set and the query made in one call: an abandoned call
        #   (DEADLINE) is not given another query's server
        client.server = server
        return client.query_tap(query)

    failures = []
    now = time.time()
    for server in list(SERVERS):
        if now - _DOWN.get(server, -DOWN_FOR) < DOWN_FOR:
            failures.append('{0}: did not answer {1:.0f} s ago'.format(
                server, now - _DOWN[server]))
            continue
        try:
            table = _within(DEADLINE, ask, server)
        except Exception as exc:                          # noqa: BLE001
            if _no_answer(exc):
                _DOWN[server] = time.time()
            failures.append('{0}: {1}: {2}'.format(
                server, type(exc).__name__, str(exc)[:200]))
            continue
        _DOWN.pop(server, None)
        # the server that answered is asked first from now on
        SERVERS.remove(server)
        SERVERS.insert(0, server)
        return [{col: _value(row[col]) for col in table.colnames}
                for row in table]
    emsg = 'SIMBAD: no server answered ({0})'
    eargs = ['; '.join(failures)]
    raise OSError(emsg.format(*eargs))


def resolve(name: Any) -> Optional[Dict[str, Any]]:
    """
    A star as SIMBAD knows it, from the first of its name_variants SIMBAD
    knows

    :param name: a name

    :return: dict(asked: the spelling SIMBAD knew, main: its main
             identifier, ra, dec: J2000 [deg], sptype, plx [mas], rv: its
             systemic velocity [km/s] or None, ids: every identifier,
             spaces collapsed), or None when SIMBAD knows none of the
             spellings

    :raises OSError: SIMBAD could not be asked, or did not answer
    """
    for one in name_variants(name):
        rows = tap('SELECT b.main_id, b.ra, b.dec, b.sp_type, b.plx_value,'
                   ' b.rvz_radvel, s.ids FROM basic AS b JOIN ident AS i ON'
                   ' i.oidref = b.oid JOIN ids AS s ON s.oidref = b.oid'
                   ' WHERE i.id = ' + quoted(one))
        if rows:
            row = rows[0]
            ids = [' '.join(str(ident).split())
                   for ident in str(row['ids'] or '').split('|')]
            return dict(asked=one, main=' '.join(str(row['main_id']).split()),
                        ra=row['ra'], dec=row['dec'],
                        sptype=(str(row['sp_type']).strip()
                                if row['sp_type'] else None),
                        plx=row['plx_value'], rv=row['rvz_radvel'],
                        ids=[ident for ident in ids if ident])
    return None


# =============================================================================
# End of code
# =============================================================================
