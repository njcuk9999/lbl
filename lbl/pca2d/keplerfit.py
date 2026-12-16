"""
The known planets of a star fitted together: every planet at once, so that
none is read through another's signal, twice, as circular orbits and as
full Keplerians, whatever their number.

Each fit has an offset, a straight line in time when every period is under
a third of the campaign (a longer period, the line would take the planet
with it), one orbit per planet at its published period, and a free jitter
added to the error bars in quadrature; its likelihood is maximised.

    circular    v = K cos(lam + 2 pi (t - t_ref) / P): K and lam a planet,
                linear (A cos + B sin), solved exactly
    Keplerian   v = K [cos(nu + omega) + e cos omega]: K, e, omega and the
                mean longitude lam = M + omega at t_ref a planet, from the
                circular solution (e cos omega, e sin omega rather than e
                and omega: smooth through e = 0, where omega means nothing)

The periods are held at the published ones (transit periods are known to
1e-5 d, better than any velocity series here) so that each planet folds on
one phase. What each fit says (Delta BIC, positive when the data prefer
the richer model, on Kass and Raftery's scale as bervbias' is):

    fit_bic[kind]       BIC(no planet: offset, line, jitter) - BIC(the fit)
    planet_bic[i]       BIC(circular fit without planet i) - BIC(circular)
    kep_planet_bic[i]   BIC(Keplerian fit without planet i) - BIC(Keplerian)
    ecc_bic[i]          BIC(Keplerian fit, planet i circular) - BIC(Keplerian)

Created on 2026-11-12

@author: artigau
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .bervbias import JITTER_MAX, JITTER_MIN

#: the highest eccentricity a fit reaches
E_MAX = 0.95
#: a Gaussian of this width on e cos omega and e sin omega (a Rayleigh law
#:   on e, mean 0.38): without it, a few points far off the others (a
#:   series with a large jitter) are fitted by an orbit of e near 1 whose
#:   peaks go through them. Wide enough to leave a well sampled eccentric
#:   orbit alone. None: the likelihood alone
E_SIGMA = 0.3
#: the starts of an eccentric fit, (e cos omega, e sin omega) of every
#:   eccentric planet, the circular solution first
STARTS = ((0.0, 0.0), (0.3, 0.0), (0.0, 0.3), (-0.3, 0.0), (0.0, -0.3))


def solve_kepler(mean: np.ndarray, ecc: float) -> np.ndarray:
    """E such that E - e sin E = M (Newton, vectorised)"""
    mean = np.asarray(mean, float)
    if ecc <= 0:
        return mean.copy()
    ecc_anom = mean + 0.85 * ecc * np.sign(np.sin(mean))
    for _ in range(60):
        step = ((ecc_anom - ecc * np.sin(ecc_anom) - mean)
                / (1.0 - ecc * np.cos(ecc_anom)))
        ecc_anom = ecc_anom - step
        if np.max(np.abs(step)) < 1e-12:
            break
    return ecc_anom


def keplerian(t: np.ndarray, period: float, amp: float, ecosw: float,
              esinw: float, lam: float, t_ref: float) -> np.ndarray:
    """The star's velocity [m/s] from one planet: K [cos(nu + omega)
    + e cos omega], with lam the mean longitude at t_ref (e = 0 gives
    K cos(lam + 2 pi (t - t_ref) / P))"""
    t = np.asarray(t, float)
    ecc = float(np.hypot(ecosw, esinw))
    if ecc > E_MAX:
        ecosw, esinw, ecc = (ecosw * E_MAX / ecc, esinw * E_MAX / ecc,
                             E_MAX)
    omega = float(np.arctan2(esinw, ecosw)) if ecc > 0 else 0.0
    mean = lam - omega + 2.0 * np.pi * (t - t_ref) / period
    if ecc == 0:
        return amp * np.cos(mean + omega)
    ecc_anom = solve_kepler(mean, ecc)
    true = 2.0 * np.arctan2(np.sqrt(1.0 + ecc) * np.sin(ecc_anom / 2.0),
                            np.sqrt(1.0 - ecc) * np.cos(ecc_anom / 2.0))
    return amp * (np.cos(true + omega) + ecc * np.cos(omega))


def _lnl(resid: np.ndarray, err: np.ndarray, jitter: float) -> float:
    """ln L of residuals with error bars and a jitter (the 2 pi left out,
    as bervbias counts it)"""
    var = err ** 2 + jitter ** 2
    return -0.5 * float(np.sum(resid ** 2 / var + np.log(var)))


def _best_jitter(resid: np.ndarray, err: np.ndarray) -> float:
    """The jitter that maximises ln L of these residuals"""
    from scipy.optimize import minimize_scalar
    found = minimize_scalar(lambda lj: -_lnl(resid, err, np.exp(lj)),
                            bounds=(np.log(JITTER_MIN), np.log(JITTER_MAX)),
                            method='bounded', options={'xatol': 1e-5})
    # the bounded search can miss a maximum at its edge: both tried
    return max((float(np.exp(found.x)), JITTER_MIN, JITTER_MAX),
               key=lambda j: _lnl(resid, err, j))


def _linear(design: np.ndarray, v: np.ndarray,
           err: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """(coefficients, their covariance, jitter, ln L) of a linear model, the
    jitter free: the weighted least squares at each jitter, and the jitter
    that does best"""
    from scipy.optimize import minimize_scalar

    def solve(jitter: float) -> Tuple[np.ndarray, np.ndarray]:
        root = 1.0 / np.sqrt(err ** 2 + jitter ** 2)
        coef, *_ = np.linalg.lstsq(design * root[:, None], v * root,
                                   rcond=None)
        return coef, v - design @ coef

    found = minimize_scalar(lambda lj: -_lnl(solve(np.exp(lj))[1], err,
                                             np.exp(lj)),
                            bounds=(np.log(JITTER_MIN), np.log(JITTER_MAX)),
                            method='bounded', options={'xatol': 1e-5})
    jitter = max((float(np.exp(found.x)), JITTER_MIN, JITTER_MAX),
                 key=lambda j: _lnl(solve(j)[1], err, j))
    coef, resid = solve(jitter)
    weight = 1.0 / (err ** 2 + jitter ** 2)
    cov = np.linalg.pinv(design.T @ (design * weight[:, None]))
    return coef, cov, jitter, _lnl(resid, err, jitter)


def _clean(t: np.ndarray, v: np.ndarray,
          err: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t, v, err = (np.asarray(x, float) for x in (t, v, err))
    keep = np.isfinite(t) & np.isfinite(v) & np.isfinite(err) & (err > 0)
    return t[keep], v[keep], err[keep]


def _base(t: np.ndarray, t_ref: float, drift: bool) -> np.ndarray:
    cols = [np.ones_like(t)]
    if drift:
        # in years about the middle: a slope in m/s per year
        cols.append((t - t_ref) / 365.25)
    return np.column_stack(cols)


def _angles(t: np.ndarray, periods: Sequence[float],
           t_ref: float) -> List[np.ndarray]:
    return [2.0 * np.pi * (t - t_ref) / float(p) for p in periods]


def _bic(lnl: float, n_par: int, n: int) -> float:
    return float(n_par * np.log(n) - 2.0 * lnl)


class Fit:
    """One fit: its planets (period, K, e, omega... with their errors),
    offset, slope, jitter, ln L, BIC, and the velocities it models"""

    def __init__(self, kind: str, periods: Sequence[float], t_ref: float,
                drift: bool, n: int) -> None:
        self.kind = kind
        self.periods = [float(p) for p in periods]
        self.t_ref = float(t_ref)
        self.drift = bool(drift)
        self.n = int(n)
        self.planets: List[Dict] = []
        self.offset = np.nan
        self.slope = 0.0
        self.jitter = np.nan
        self.lnl = -np.inf
        self.n_par = 0

    @property
    def bic(self) -> float:
        return _bic(self.lnl, self.n_par, self.n)

    def planet(self, index: int, t: np.ndarray) -> np.ndarray:
        """Planet `index`'s velocity at t [m/s]"""
        p = self.planets[index]
        return keplerian(t, p['period'], p['k'], p['ecosw'], p['esinw'],
                         p['lam'], self.t_ref)

    def trend(self, t: np.ndarray) -> np.ndarray:
        """The offset and the straight line at t [m/s]"""
        t = np.asarray(t, float)
        return self.offset + self.slope * (t - self.t_ref) / 365.25

    def model(self, t: np.ndarray) -> np.ndarray:
        """Everything at t [m/s]: the trend and every planet"""
        out = self.trend(t)
        for index in range(len(self.planets)):
            out = out + self.planet(index, t)
        return out

    def others(self, index: int, t: np.ndarray) -> np.ndarray:
        """The model less planet `index`: what is taken out of the data to
        show that planet alone"""
        return self.model(t) - self.planet(index, t)


def circular(t: np.ndarray, v: np.ndarray, err: np.ndarray,
            periods: Sequence[float], drift: bool, t_ref: float) -> Fit:
    """The circular orbits of every planet at once: linear, solved exactly"""
    angles = _angles(t, periods, t_ref)
    design = np.column_stack([_base(t, t_ref, drift)]
                             + [np.column_stack([np.cos(a), np.sin(a)])
                                for a in angles])
    coef, cov, jitter, lnl = _linear(design, v, err)
    out = Fit('circular', periods, t_ref, drift, len(t))
    nb = 2 if drift else 1
    out.offset = float(coef[0])
    out.slope = float(coef[1]) if drift else 0.0
    out.jitter, out.lnl = jitter, lnl
    out.n_par = design.shape[1] + 1
    for i, period in enumerate(periods):
        a, b = coef[nb + 2 * i], coef[nb + 2 * i + 1]
        c = cov[nb + 2 * i:nb + 2 * i + 2, nb + 2 * i:nb + 2 * i + 2]
        amp = float(np.hypot(a, b))
        var = a * a * c[0, 0] + b * b * c[1, 1] + 2 * a * b * c[0, 1]
        out.planets.append(dict(
            period=float(period), k=amp,
            k_err=float(np.sqrt(max(var, 0.0)) / max(amp, 1e-12)),
            # A cos x + B sin x = K cos(x + lam)
            lam=float(np.arctan2(-b, a)), ecosw=0.0, esinw=0.0,
            e=0.0, e_err=np.nan, omega=np.nan, omega_err=np.nan,
            eccentric=False))
    return out


def _unpack(x: np.ndarray, eccentric: Sequence[bool], drift: bool
           ) -> Tuple[float, float, List[Tuple[float, float, float, float]]]:
    offset, pos = x[0], 1
    slope = 0.0
    if drift:
        slope, pos = x[1], 2
    planets = []
    for ecc in eccentric:
        if ecc:
            amp, ecosw, esinw, lam = x[pos:pos + 4]
            pos += 4
        else:
            (amp, lam), ecosw, esinw = x[pos:pos + 2], 0.0, 0.0
            pos += 2
        planets.append((amp, ecosw, esinw, lam))
    return offset, slope, planets


def _prior(x: np.ndarray, eccentric: Sequence[bool],
          drift: bool) -> np.ndarray:
    """The terms E_SIGMA adds to the least squares: e cos omega / E_SIGMA
    and e sin omega / E_SIGMA of each eccentric planet (none without it)"""
    if not E_SIGMA:
        return np.zeros(0)
    _, _, planets = _unpack(x, eccentric, drift)
    return np.array([value / E_SIGMA for (_, ecosw, esinw, _), ecc
                     in zip(planets, eccentric) if ecc
                     for value in (ecosw, esinw)], float)


def _model(x: np.ndarray, t: np.ndarray, periods: Sequence[float],
          eccentric: Sequence[bool], drift: bool, t_ref: float) -> np.ndarray:
    offset, slope, planets = _unpack(x, eccentric, drift)
    out = offset + slope * (t - t_ref) / 365.25
    for period, (amp, ecosw, esinw, lam) in zip(periods, planets):
        out = out + keplerian(t, period, amp, ecosw, esinw, lam, t_ref)
    return out


def _start(start: Fit, eccentric: Sequence[bool],
          hk: Tuple[float, float]) -> Tuple[np.ndarray,
                                            Tuple[np.ndarray, np.ndarray]]:
    x, lower, upper = [start.offset], [-np.inf], [np.inf]
    if start.drift:
        x.append(start.slope)
        lower.append(-np.inf)
        upper.append(np.inf)
    for p, ecc in zip(start.planets, eccentric):
        if ecc:
            ecosw, esinw = hk if p.get('e', 0.0) == 0 else (p['ecosw'],
                                                             p['esinw'])
            x += [p['k'], ecosw, esinw, p['lam']]
            lower += [0.0, -E_MAX, -E_MAX, -np.inf]
            upper += [np.inf, E_MAX, E_MAX, np.inf]
        else:
            x += [p['k'], p['lam']]
            lower += [0.0, -np.inf]
            upper += [np.inf, np.inf]
    x = np.clip(np.array(x, float), np.array(lower) + 1e-12,
                np.array(upper) - 1e-12)
    return x, (np.array(lower), np.array(upper))


def eccentric(t: np.ndarray, v: np.ndarray, err: np.ndarray,
              periods: Sequence[float], start: Fit,
              which: Optional[Sequence[bool]] = None) -> Fit:
    """Keplerian orbits of every planet at once (those `which` says, every
    one by default; the others circular), the jitter free: least squares at
    a jitter, then the jitter, three times over, from the circular solution
    and from a few eccentric starts; the best kept"""
    from scipy.optimize import least_squares
    which = [True] * len(periods) if which is None else [bool(w)
                                                         for w in which]
    drift, t_ref = start.drift, start.t_ref
    best = None
    # from the circular solution, a few eccentric starts too; from a
    #   Keplerian one (a planet made circular in it), that one alone
    starts = (STARTS if any(which) and start.kind == 'circular'
             else STARTS[:1])
    for hk in starts:
        x, bounds = _start(start, which, hk)
        jitter = start.jitter
        sol = None
        for _ in range(3):
            root = 1.0 / np.sqrt(err ** 2 + jitter ** 2)
            sol = least_squares(
                lambda p: np.concatenate([
                    (v - _model(p, t, periods, which, drift, t_ref)) * root,
                    _prior(p, which, drift)]),
                x, bounds=bounds, x_scale='jac', method='trf')
            x = sol.x
            jitter = _best_jitter(v - _model(x, t, periods, which, drift,
                                             t_ref), err)
        resid = v - _model(x, t, periods, which, drift, t_ref)
        lnl = _lnl(resid, err, jitter)
        if best is None or lnl > best[0]:
            best = (lnl, x, jitter, sol)
    # each step (the least squares at a jitter, the jitter) raises ln L, so
    #   the fit is never below the circular solution it starts from
    lnl, x, jitter, sol = best
    out = Fit('keplerian', periods, t_ref, drift, len(t))
    out.lnl, out.jitter = lnl, jitter
    out.n_par = len(x) + 1
    offset, slope, planets = _unpack(x, which, drift)
    out.offset, out.slope = float(offset), float(slope)
    try:
        cov = np.linalg.pinv(sol.jac.T @ sol.jac)
    except (ValueError, np.linalg.LinAlgError):
        cov = np.full((len(x), len(x)), np.nan)
    pos = 2 if drift else 1
    for period, ecc_on, (amp, ecosw, esinw, lam) in zip(periods, which,
                                                        planets):
        width = 4 if ecc_on else 2
        c = cov[pos:pos + width, pos:pos + width]
        pos += width
        ecc = float(np.hypot(ecosw, esinw))
        row = dict(period=float(period), k=float(amp),
                   k_err=float(np.sqrt(max(c[0, 0], 0.0))),
                   lam=float(lam), ecosw=float(ecosw), esinw=float(esinw),
                   e=min(ecc, E_MAX), e_err=np.nan, omega=np.nan,
                   omega_err=np.nan, eccentric=ecc_on,
                   # at the bound, the orbit goes through a few points far
                   #   off the others: no error means anything there
                   at_bound=bool(ecc_on and ecc >= E_MAX - 0.005))
        if ecc_on and ecc > 0 and not row['at_bound']:
            hk = c[1:3, 1:3]
            grad_e = np.array([ecosw, esinw]) / ecc
            grad_w = np.array([-esinw, ecosw]) / ecc ** 2
            row.update(e_err=float(np.sqrt(max(grad_e @ hk @ grad_e, 0.0))),
                       omega=float(np.degrees(np.arctan2(esinw, ecosw))),
                       omega_err=float(np.degrees(np.sqrt(max(
                           grad_w @ hk @ grad_w, 0.0)))))
        out.planets.append(row)
    return out


def drift_for(t: np.ndarray, periods: Sequence[float]) -> bool:
    """A straight line in time is fitted when every period is under a third
    of the campaign; at a longer one the line would take the planet"""
    span = float(np.ptp(t)) if np.size(t) else 0.0
    return bool(len(periods) == 0 or max(periods) < span / 3.0)


def fit_planets(t: np.ndarray, v: np.ndarray, err: np.ndarray,
                periods: Sequence[float], drift: Optional[bool] = None,
                with_keplerian: bool = True) -> Optional[Dict]:
    """Both fits of a star's known planets, and what they say. None when
    there are no periods, or too few points to fit them.

    Returns dict(circular=Fit, keplerian=Fit, null_bic, fit_bic=dict(
    circular, keplerian), planet_bic=[...], kep_planet_bic=[...],
    ecc_bic=[...], n, drift); what is Keplerian is None without
    with_keplerian (the circular fit alone, which is exact and quick)"""
    periods = [float(p) for p in periods or [] if p and np.isfinite(p)]
    t, v, err = _clean(t, v, err)
    if not periods or t.size < 4 * len(periods) + 6:
        return None
    if drift is None:
        drift = drift_for(t, periods)
    t_ref = 0.5 * (t.min() + t.max())
    v = v - np.median(v)
    base = _base(t, t_ref, drift)
    null = _linear(base, v, err)[3]
    circ = circular(t, v, err, periods, drift, t_ref)
    n = t.size
    # each planet in the circular fit: the fit without it
    planet_bic = []
    for i in range(len(periods)):
        rest = [p for j, p in enumerate(periods) if j != i]
        lnl = (circular(t, v, err, rest, drift, t_ref).lnl if rest
               else null)
        planet_bic.append(_bic(lnl, circ.n_par - 2, n) - circ.bic)
    null_bic = _bic(null, base.shape[1] + 1, n)
    out = dict(circular=circ, keplerian=None, null_bic=null_bic,
               fit_bic=dict(circular=null_bic - circ.bic, keplerian=None),
               planet_bic=planet_bic, kep_planet_bic=None, ecc_bic=None,
               n=n, drift=drift)
    if not with_keplerian:
        return out
    kep = eccentric(t, v, err, periods, circ)
    # each planet in the Keplerian fit: the fit without it, from the
    #   Keplerian solution of the others
    kep_planet_bic = []
    for i in range(len(periods)):
        rest = [p for j, p in enumerate(periods) if j != i]
        bic = (eccentric(t, v, err, rest, _without(kep, i)).bic if rest
               else null_bic)
        kep_planet_bic.append(bic - kep.bic)
    # each planet's eccentricity: the Keplerian fit with that planet
    #   circular, from the Keplerian solution
    ecc_bic = []
    for i in range(len(periods)):
        which = [j != i for j in range(len(periods))]
        if any(which):
            part = eccentric(t, v, err, periods, kep, which)
        else:
            part = circ
        ecc_bic.append(part.bic - kep.bic)
    out.update(keplerian=kep, kep_planet_bic=kep_planet_bic, ecc_bic=ecc_bic)
    out['fit_bic']['keplerian'] = null_bic - kep.bic
    return out


def _without(fit: Fit, index: int) -> Fit:
    """A fit less planet `index`, as the start of the fit without it"""
    out = Fit(fit.kind, [p for j, p in enumerate(fit.periods) if j != index],
              fit.t_ref, fit.drift, fit.n)
    out.planets = [p for j, p in enumerate(fit.planets) if j != index]
    out.offset, out.slope = fit.offset, fit.slope
    out.jitter, out.lnl = fit.jitter, fit.lnl
    out.n_par = fit.n_par - (4 if fit.planets[index]['eccentric'] else 2)
    return out


# =============================================================================
# The posteriors: one MCMC per scenario, circular and Keplerian
# =============================================================================
#: the steps of each MCMC and the first of them dropped, and the fewest
#:    walkers (twice the dimensions otherwise)
MCMC_STEPS, MCMC_BURN, MIN_WALKERS = 2000, 1000, 24
#: the largest semi-amplitude a walker may take [m/s]
K_MAX = 1e4


def keplerian_many(t: np.ndarray, period: float, amp: np.ndarray,
                   ecosw: np.ndarray, esinw: np.ndarray, lam: np.ndarray,
                   t_ref: float) -> np.ndarray:
    """keplerian for many parameter sets at once: amp, ecosw, esinw, lam of
    shape (m,), the velocities (m, len(t))"""
    t = np.asarray(t, float)[None, :]
    amp, ecosw, esinw, lam = (np.asarray(x, float)[:, None]
                              for x in (amp, ecosw, esinw, lam))
    ecc = np.hypot(ecosw, esinw)
    shrink = np.where(ecc > E_MAX, E_MAX / np.maximum(ecc, 1e-300), 1.0)
    ecosw, esinw, ecc = ecosw * shrink, esinw * shrink, ecc * shrink
    omega = np.where(ecc > 0, np.arctan2(esinw, ecosw), 0.0)
    mean = lam - omega + 2.0 * np.pi * (t - t_ref) / period
    if not np.any(ecc > 0):
        return amp * np.cos(mean + omega)
    ecc_anom = mean + 0.85 * ecc * np.sign(np.sin(mean))
    for _ in range(60):
        step = ((ecc_anom - ecc * np.sin(ecc_anom) - mean)
                / (1.0 - ecc * np.cos(ecc_anom)))
        ecc_anom = ecc_anom - step
        if np.max(np.abs(step)) < 1e-10:
            break
    true = 2.0 * np.arctan2(np.sqrt(1.0 + ecc) * np.sin(ecc_anom / 2.0),
                            np.sqrt(1.0 - ecc) * np.cos(ecc_anom / 2.0))
    return amp * (np.cos(true + omega) + ecc * np.cos(omega))


def _centred_degrees(radians: np.ndarray) -> np.ndarray:
    """Angles in degrees within 180 of their circular mean, so that
    percentiles of a posterior across +-180 mean something"""
    radians = np.asarray(radians, float)
    mid = np.arctan2(np.mean(np.sin(radians)), np.mean(np.cos(radians)))
    return np.degrees(mid + (radians - mid + np.pi) % (2 * np.pi) - np.pi)


def mcmc(t: np.ndarray, v: np.ndarray, err: np.ndarray, start: Fit,
         eccentric: bool, steps: int = MCMC_STEPS, burn: int = MCMC_BURN,
         seed: int = 0) -> Dict:
    """The posterior of a fit's parameters (its periods, offset, line and
    jitter as `start`, the maximum likelihood it starts from): circular
    orbits, or Keplerians with `eccentric`. Each planet's sqrt(K) cos lam,
    sqrt(K) sin lam and, Keplerian, sqrt(e) cos omega and sqrt(e) sin omega
    (priors uniform in K, lam, e and omega), the Gaussian of E_SIGMA on
    e cos omega and e sin omega as the maximum likelihood has it, ln jitter
    uniform. t, v as fit_planets has them (v less its median).

    Returns dict(samples={name: array}, quantiles={name: (50, 16, 84)},
    acceptance, walkers, steps, burn, eccentric); names: offset, slope (when
    the fit has a line), jitter, and for planet i: K_i, lam_i [deg], and
    Keplerian e_i, omega_i [deg]."""
    from .bervbias import stretch
    periods, t_ref, drift = start.periods, start.t_ref, start.drift
    n_planets = len(periods)
    per = 4 if eccentric else 2
    nb = 2 if drift else 1
    ndim = nb + per * n_planets + 1
    tau = (t - t_ref) / 365.25
    lo_j, hi_j = np.log(JITTER_MIN), np.log(JITTER_MAX)

    def unpack(theta: np.ndarray) -> Dict:
        out = dict(offset=theta[:, 0],
                   slope=theta[:, 1] if drift else np.zeros(len(theta)),
                   ljit=theta[:, -1], planets=[])
        for i in range(n_planets):
            s = theta[:, nb + per * i:nb + per * (i + 1)]
            amp = s[:, 0] ** 2 + s[:, 1] ** 2
            lam = np.arctan2(s[:, 1], s[:, 0])
            if eccentric:
                root = np.hypot(s[:, 2], s[:, 3])
                ecc = root ** 2
                ecosw, esinw = s[:, 2] * root, s[:, 3] * root
            else:
                ecc = ecosw = esinw = np.zeros(len(theta))
            out['planets'].append((amp, lam, ecc, ecosw, esinw))
        return out

    def log_prob(theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        par = unpack(theta)
        lp = np.zeros(len(theta))
        bad = (par['ljit'] < lo_j) | (par['ljit'] > hi_j)
        model = par['offset'][:, None] + par['slope'][:, None] * tau[None, :]
        for period, (amp, lam, ecc, ecosw, esinw) in zip(periods,
                                                         par['planets']):
            bad |= (amp > K_MAX) | (ecc >= E_MAX)
            if eccentric and E_SIGMA:
                lp -= 0.5 * (ecosw ** 2 + esinw ** 2) / E_SIGMA ** 2
            model = model + keplerian_many(t, period, amp, ecosw, esinw, lam,
                                           t_ref)
        var = err[None, :] ** 2 + np.exp(2.0 * par['ljit'])[:, None]
        lp += -0.5 * np.sum((v[None, :] - model) ** 2 / var + np.log(var),
                            axis=1)
        lp[bad] = -np.inf
        return lp

    # the start: the maximum likelihood, and a small ball about it
    centre = [start.offset] + ([start.slope] if drift else [])
    scale = [0.1 * float(np.median(err))] + ([0.1] if drift else [])
    for p in start.planets:
        root_k = np.sqrt(max(p['k'], 0.0))
        centre += [root_k * np.cos(p['lam']), root_k * np.sin(p['lam'])]
        scale += [0.05 * max(root_k, 0.5)] * 2
        if eccentric:
            ecc = float(np.hypot(p['ecosw'], p['esinw']))
            omega = float(np.arctan2(p['esinw'], p['ecosw'])) if ecc else 0.0
            centre += [np.sqrt(ecc) * np.cos(omega),
                       np.sqrt(ecc) * np.sin(omega)]
            scale += [0.03, 0.03]
    centre.append(float(np.clip(np.log(max(start.jitter, JITTER_MIN)),
                                lo_j + 0.2, hi_j - 0.2)))
    scale.append(0.1)
    walkers = max(MIN_WALKERS, 2 * ndim)
    walkers += walkers % 2
    rng = np.random.default_rng(seed)
    begin = np.array(centre) + np.array(scale) * rng.normal(
        size=(walkers, ndim))
    # every walker inside the prior
    for _ in range(100):
        out = ~np.isfinite(log_prob(begin))
        if not out.any():
            break
        begin[out] = np.array(centre) + 0.3 * np.array(scale) * rng.normal(
            size=(int(out.sum()), ndim))
    chain, acceptance = stretch(log_prob, begin, steps, rng)
    flat = chain[burn:].reshape(-1, ndim)
    par = unpack(flat)
    samples = dict(offset=par['offset'], jitter=np.exp(par['ljit']))
    if drift:
        samples['slope'] = par['slope']
    for i, (amp, lam, ecc, ecosw, esinw) in enumerate(par['planets']):
        samples[f'K_{i}'] = amp
        samples[f'lam_{i}'] = _centred_degrees(lam)
        if eccentric:
            samples[f'e_{i}'] = ecc
            samples[f'omega_{i}'] = _centred_degrees(np.arctan2(esinw,
                                                                  ecosw))
    quantiles = {name: tuple(float(q) for q in np.percentile(x, [50, 16, 84]))
                 for name, x in samples.items()}
    return dict(samples=samples, quantiles=quantiles, acceptance=acceptance,
                walkers=walkers, steps=steps, burn=burn, eccentric=eccentric,
                n=len(t))


def posteriors(t: np.ndarray, v: np.ndarray, err: np.ndarray,
               periods: Sequence[float], steps: int = MCMC_STEPS,
               burn: int = MCMC_BURN, seed: int = 0) -> Optional[Dict]:
    """Both MCMCs of a star's known planets, each from its own maximum
    likelihood (fit_planets): dict(circular, keplerian, fits), None when
    fit_planets has none"""
    fits = fit_planets(t, v, err, periods)
    if fits is None:
        return None
    t, v, err = _clean(t, v, err)
    v = v - np.median(v)
    return dict(circular=mcmc(t, v, err, fits['circular'], False, steps,
                              burn, seed),
                keplerian=mcmc(t, v, err, fits['keplerian'], True, steps,
                               burn, seed + 1),
                fits=fits)
