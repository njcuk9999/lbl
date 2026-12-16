"""The known planets of a star, from the NASA Exoplanet Archive.

    python -m lbl.pca2d.archive TOI782 GL725B

Two tables, through the archive's TAP service:

    pscomppars   the confirmed planets, one row each, with the archive's
                 composite period, transit time and RV semi-amplitude; a
                 planet whose confirmation has been questioned in the
                 literature (pl_controv_flag = 1) is left out
    toi          TESS objects of interest: candidates (PC, APC) and those
                 known or confirmed, false positives and false alarms (FP,
                 FA) left out, with the TESS period and transit time

A TOI that is also a confirmed planet is one planet: the two are joined when
their periods agree to SAME_PERIOD, and the confirmed planet's name and
numbers are kept. Candidates are fitted by the reports only (texreport, and
lbl.report through tess_objects): the catalogues LBL ships
(lbl/resources/planets, PLANETS) hold confirmed planets only.

A star is found by the identifiers SIMBAD gives it (pca2d.simbad): its TIC
number above all, then its Gaia DR3, HD and HIP numbers and its names, since
some hosts carry no TIC in the archive. A host the archive names after its
TOI number (TOI-1234) is also found by the folder's name, in any spelling
(TOI_1234_tc, TOI1234...).

Nothing here is needed to run anything. Each answer is kept under
~/.pca2d/exoplanets for a week, so that writing a report again does not
depend on the network, and a star the archive cannot be asked about has, as
far as the report can tell, no known planet.
"""

from __future__ import annotations

import csv
import datetime
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

from lbl.core.base_classes import LblPCA2DException
from lbl.core.simbad import toi_number

TAP = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync'
CACHE = os.path.expanduser('~/.pca2d/exoplanets')
TIMEOUT = 30
MAX_AGE = 7 * 86400
#: the table asked, written in each kept answer: an answer kept without it,
#:  or from another table, is asked again
TABLE = 'pscomppars+toi'
#: TOI dispositions that are not a planet: false positive, false alarm
REJECTED = ('FP', 'FA')
#: two periods closer than this, relatively, are one planet
SAME_PERIOD = 1e-3


def _get(query: str) -> List[Dict[str, Any]]:
    body = urllib.parse.urlencode({'query': query, 'format': 'csv'}).encode()
    request = urllib.request.Request(TAP, data=body,
                                     headers={'User-Agent': 'LBL'})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as handle:
        text = handle.read().decode('utf-8', 'replace')
    if text.lstrip().startswith('<?xml'):
        found = re.search(r'<INFO[^>]*ERROR[^>]*>(.*?)</INFO>', text, re.S)
        emsg = (found.group(1) if found else text[:200]).strip()
        raise LblPCA2DException(emsg)
    return list(csv.DictReader(io.StringIO(text)))


def _quoted(text: Any) -> str:
    return "'{}'".format(str(text).replace("'", "''"))


def _float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


def identifiers(facts: Optional[Dict[str, Any]],
                folder: Optional[str] = None) -> Dict[str, Any]:
    """What to ask the archive about: {'tic', 'gaia', 'hd', 'hip', 'toi',
    'names'}, from SIMBAD's facts and the folder's own name."""
    ids = list((facts or {}).get('ids') or [])
    names = [(facts or {}).get('main_id'), (facts or {}).get('resolved_from')]
    out = {'tic': None, 'gaia': None, 'hd': None, 'hip': None, 'toi': None}
    for ident in ids:
        if ident.startswith('TIC ') and out['tic'] is None:
            out['tic'] = ident[4:].strip()
        elif ident.startswith('Gaia DR3 ') and out['gaia'] is None:
            out['gaia'] = ident
        elif ident.startswith('HD ') and out['hd'] is None:
            out['hd'] = ident
        elif ident.startswith('HIP ') and out['hip'] is None:
            out['hip'] = ident
        names.append(ident)
    # a host named after its TOI, in any spelling, LBL's suffixes after it
    #   or not (TOI_1234_tc, TOI1234, TOI 1234, TOI-1234.01:
    #   lbl.core.simbad.toi_number), as the archive writes it: TOI-1234
    for text in [folder] + names:
        number = toi_number(text)
        if number:
            names.append(f'TOI-{number}')
            out['toi'] = number
            break
    # the archive writes GJ as Gl for some hosts, and names hosts as papers do
    spelled = set()
    for name in names:
        if not name:
            continue
        name = re.sub(r'^NAME ', '', str(name))
        spelled.add(name)
        if name.startswith('GJ '):
            spelled.add('Gl ' + name[3:])
    out['names'] = sorted(spelled)
    return out


def confirmed(ids: Dict[str, Any]) -> List[Dict[str, Any]]:
    """pscomppars rows of the star, as planet dictionaries, the controversial
    planets left out."""
    clauses = []
    if ids.get('tic'):
        clauses.append('tic_id = {}'.format(_quoted('TIC ' + ids['tic'])))
    for key, column in (('gaia', 'gaia_dr3_id'), ('hd', 'hd_name'),
                        ('hip', 'hip_name')):
        if ids.get(key):
            clauses.append('{} = {}'.format(column, _quoted(ids[key])))
    if ids.get('names'):
        clauses.append('hostname in ({})'.format(
            ', '.join(_quoted(host_name) for host_name in ids['names'])))
    if not clauses:
        return []
    rows = _get('select pl_name, pl_letter, hostname, pl_orbper,'
                ' pl_orbpererr1, pl_tranmid, pl_rvamp, pl_rvamperr1,'
                ' pl_orbeccen from pscomppars where pl_controv_flag = 0'
                ' and (' + ' or '.join(clauses) + ')')
    out = []
    for row in rows:
        period = _float(row.get('pl_orbper'))
        if not period:
            continue
        out.append({'name': row['pl_name'], 'short': row.get('pl_letter')
                    or row['pl_name'], 'period': period,
                    'period_err': _float(row.get('pl_orbpererr1')),
                    't0': _float(row.get('pl_tranmid')),
                    'k': _float(row.get('pl_rvamp')),
                    'k_err': _float(row.get('pl_rvamperr1')),
                    'eccentricity': _float(row.get('pl_orbeccen')),
                    'source': 'confirmed'})
    return sorted(out, key=lambda entry: entry['period'])


def tois(ids: Dict[str, Any]) -> List[Dict[str, Any]]:
    """toi rows of the star (by its TIC number, else the TOI number of its
    name), false positives and false alarms left out, as planet
    dictionaries of source "TOI" with their TFOPWG disposition."""
    if ids.get('tic'):
        where = 'tid = {}'.format(int(ids['tic']))
    elif ids.get('toi'):
        where = 'toipfx = {}'.format(int(ids['toi']))
    else:
        return []
    rows = _get('select toi, pl_orbper, pl_orbpererr1, pl_tranmid,'
                ' tfopwg_disp from toi where ' + where)
    out = []
    for row in rows:
        period = _float(row.get('pl_orbper'))
        disposition = (row.get('tfopwg_disp') or '').strip()
        if not period or disposition in REJECTED:
            continue
        out.append({'name': 'TOI-{}'.format(row['toi']),
                    'short': str(row['toi']),
                    'period': period,
                    'period_err': _float(row.get('pl_orbpererr1')),
                    't0': _float(row.get('pl_tranmid')), 'k': None,
                    'k_err': None, 'eccentricity': None, 'source': 'TOI',
                    'disposition': disposition})
    return out


def merged(found: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One entry per planet, shortest period first: a TOI whose period is a
    confirmed planet's (to SAME_PERIOD) is that planet, which keeps its name
    and numbers and takes the TOI's transit time if it has none."""
    out = []
    for planet in sorted(
            found, key=lambda entry: entry['source'] != 'confirmed'):
        twin = next(
            (entry for entry in out
             if abs(entry['period'] - planet['period'])
             < SAME_PERIOD * planet['period']), None)
        if twin is None:
            out.append(dict(planet))
            continue
        twin.setdefault('also', []).append(planet['name'])
        if twin.get('t0') is None and planet.get('t0') is not None:
            twin['t0'] = planet['t0']
    return sorted(out, key=lambda entry: entry['period'])


def _cache_file(ids: Dict[str, Any], cache: str) -> str:
    key = (ids.get('tic') or ids.get('gaia')
           or '+'.join(ids.get('names') or []))
    key = re.sub(r'[^A-Za-z0-9_.+-]', '_', str(key)) or 'unknown'
    return os.path.join(cache, key + '.json')


def planets(facts: Optional[Dict[str, Any]], folder: Optional[str] = None,
           cache: Optional[str] = None,
           refresh: bool = False) -> Dict[str, Any]:
    """The known planets of one star: {'ok', 'planets', 'error', ...}.

    `planets` is a list of dictionaries (name, short, period, period_err,
    t0 in BJD, k, k_err, eccentricity, source: "confirmed" or "TOI", with
    the TOI's disposition), shortest period first (merged). `ok` is
    False when the archive could not be asked; the list is then what
    the cache last held, or empty.
    """
    ids = identifiers(facts, folder)
    cache = cache or CACHE
    os.makedirs(cache, exist_ok=True)
    path = _cache_file(ids, cache)
    kept = None
    if os.path.exists(path):
        with open(path, encoding='utf-8') as handle:
            kept = json.load(handle)
        if kept.get('table') != TABLE:
            kept = None
        elif not refresh and time.time() - os.path.getmtime(path) < MAX_AGE:
            return kept
    try:
        found = merged(confirmed(ids) + tois(ids))
    except Exception as exc:                                  # noqa: BLE001
        if kept is not None:
            kept = dict(kept, stale=True, error=str(exc))
            return kept
        return {'ok': False, 'planets': [], 'error': str(exc), 'ids': ids}
    out = {'ok': True, 'planets': found, 'error': None, 'ids': ids,
           'table': TABLE, 'retrieved': datetime.date.today().isoformat()}
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(out, handle, indent=1)
    return out


def tess_objects(name: str) -> List[Dict[str, Any]]:
    """The planets of the star LBL calls `name` (its suffixes _tc, _pca2d...
    taken off) that are TESS objects of interest, confirmed or not: a
    candidate is what the velocities are measured to confirm. Each with its
    period and TESS transit time (t0, BJD), shortest period first; [] when
    the star has none or the archive cannot be asked. SIMBAD gives the star's
    TIC number; without it, the TOI number of the name is used."""
    from lbl.science.planets import SUFFIXES
    from . import simbad
    base = SUFFIXES.sub('', str(name))
    try:
        facts = simbad.star(base)
    except Exception:                                         # noqa: BLE001
        facts = {}
    got = planets(facts if facts.get('ok') else {}, folder=base)
    return [planet for planet in got.get('planets') or []
            if planet.get('t0') is not None and (
                planet['source'] == 'TOI' or any(
                    str(other).startswith('TOI-')
                    for other in planet.get('also') or []))]


def main(argv: Optional[Sequence[str]] = None) -> None:
    from . import simbad

    for name in (argv if argv is not None else sys.argv[1:]):
        got = planets(simbad.star(name), folder=name)
        print('{}: {}'.format(
            name, got.get('error') or '{} planet(s)'.format(
                len(got['planets']))))
        for planet in got['planets']:
            print('  {:<16} P = {:.6f} d  T0 {}  K {}  ({})'.format(
                planet['name'], planet['period'], planet['t0'],
                planet['k'], ' '.join(filter(None, (
                    planet['source'], planet.get('disposition'))))))


if __name__ == '__main__':
    main()
