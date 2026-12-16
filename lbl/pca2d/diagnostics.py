"""Diagnostic tests: what decides WHY a correction costs on a bright
target, and not what corrects.

Three questions, each an option disabled by default, hence with no effect
on the nominal run:

- twoframe.holdout (cross-validation): the nights of a given rank are
  held out of the fit, then corrected like the others by the refit of the
  amplitudes. The difference with a correction made "in sample" measures
  what the basis learns from the noise of the exposures it corrects.
- correct.permute_b (null test): each night receives the b amplitudes of
  ANOTHER night. Same basis, same distribution of amplitudes, no relation
  to the exposure. If the velocities come out as good as with the real
  correction, that correction brings nothing on this target.
- correct.q_support (telluric support): the divided basis is kept only
  where the telluric transmission of the cube drops below a threshold, on
  any exposure. If the injected noise comes from the clean columns, that
  is where it disappears.

Pure functions, without side effects.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from lbl.core.base_classes import LblPCA2DException


def night_of(bjd: np.ndarray, longitude: float) -> np.ndarray:
    """The night of an exposure: nights.night_number, the cube's
    convention, cut at local noon at east longitude `longitude` [deg]."""
    from .nights import night_number
    return night_number(bjd, longitude)


def holdout_rows(bjd: np.ndarray, which: str, longitude: float
                 ) -> np.ndarray:
    """The rows to hold out of the fit: the nights of even or odd rank.

    The rank is that of the night among the distinct nights, by increasing
    date, so that the two halves cover the whole campaign and the whole
    BERV range instead of cutting out one season. `which` is "even" or
    "odd": the nights HELD OUT, not those of the fit. All the rows of a
    night (the two order parities, or the exposures of an unstacked night)
    share its fate. The nights are cut at local noon at east longitude
    `longitude` [deg] (nights.run_longitude).
    """
    if which not in ('even', 'odd'):
        emsg = "holdout is 'even' or 'odd', not {0!r}".format(which)
        raise LblPCA2DException(emsg)
    nights = night_of(bjd, longitude)
    _, rank = np.unique(nights, return_inverse=True)
    return (rank % 2) == (0 if which == 'even' else 1)


def night_derangement(nights: np.ndarray, seed: Any) -> np.ndarray:
    """For each exposure, the index of an exposure from ANOTHER night.

    The distinct nights are permuted by Sattolo's algorithm, which returns
    a cyclic permutation: no night keeps its own. Each exposure then
    receives the amplitudes of an exposure drawn at random from the night
    assigned to it. Two exposures of the same night therefore cannot swap
    theirs, which would be almost an identity.
    """
    nights = np.asarray(nights)
    unique = np.unique(nights)
    if unique.size < 2:
        emsg = 'a permutation between nights needs two nights'
        raise LblPCA2DException(emsg)
    rng = np.random.default_rng(int(seed))
    order = list(range(unique.size))
    # Sattolo's algorithm: swap each position with an earlier one, strictly
    for pos in range(unique.size - 1, 0, -1):
        earlier = int(rng.integers(0, pos))
        order[pos], order[earlier] = order[earlier], order[pos]
    target = dict(zip(unique.tolist(), unique[order].tolist()))
    members = {night: np.flatnonzero(nights == night)
              for night in unique.tolist()}
    return np.array([int(rng.choice(members[target[night]]))
                     for night in nights.tolist()])


def support_columns(trans: np.ndarray, threshold: float) -> np.ndarray:
    """The columns where the atmosphere absorbs: transmission below
    `threshold` on at least one row of the cube.

    A column with no known transmission at all (NaN everywhere) is not
    support: nothing is known there about the atmosphere, and the basis is
    not divided there.
    """
    trans = np.asarray(trans)
    if trans.ndim != 2:
        emsg = 'trans is (rows, columns), not {0!r}'.format(trans.shape)
        raise LblPCA2DException(emsg)
    if not 0.0 < float(threshold) <= 1.0:
        emsg = ('a transmission threshold is in (0, 1], not '
               '{0!r}'.format(threshold))
        raise LblPCA2DException(emsg)
    with np.errstate(invalid='ignore'):
        lowest = np.full(trans.shape[1], np.inf)
        # in blocks of rows: the cube is a memmap of several GB
        for start in range(0, trans.shape[0], 64):
            block = np.asarray(trans[start:start + 64], dtype=np.float32)
            block = np.where(np.isfinite(block), block, np.inf)
            lowest = np.minimum(lowest, block.min(axis=0))
    return lowest < float(threshold)
