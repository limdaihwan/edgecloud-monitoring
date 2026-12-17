"""Synthetic household days: PV, load, EV presence (paper, Section 3.2)."""
import numpy as np
from .params import N, PV_KWP, SEASON_PV, SEASON_LOAD, CRIT_KW, SEASONS


def make_day(rng, season):
    """One synthetic day at 1-min resolution.

    Returns a dict with ``pv`` and ``load`` (kW arrays of length N), EV arrival/departure minutes
    (``arr``, ``dep``), arrival SOC (``ev_arr``) and imperfect day-ahead forecasts.
    """
    t = np.arange(N) / 60
    sun = np.clip(np.sin(np.pi * (t - 6) / 13), 0, None) ** 1.3
    cloud = rng.uniform(0.35, 1.0)
    flick = np.clip(1 + 0.15 * np.convolve(rng.standard_normal(N), np.ones(15) / 15, 'same') * 3, 0.3, 1.2)
    pv = PV_KWP * SEASON_PV[season] * cloud * sun * flick
    base = 0.35 + 0.9 * np.exp(-((t - 7.5) / 1.2) ** 2) + 1.6 * np.exp(-((t - 19.5) / 1.8) ** 2) \
        + 0.3 * np.exp(-((t - 13) / 2.5) ** 2)
    load = base * SEASON_LOAD[season] * rng.uniform(0.85, 1.15)
    for _ in range(rng.integers(4, 9)):               # appliance events (cooking, laundry, ...)
        s = rng.integers(360, 1380); d = rng.integers(10, 60)
        load[s:s + d] += rng.uniform(0.8, 2.5)
    load += 0.08 * rng.standard_normal(N)
    load = np.clip(load, CRIT_KW, None)
    arr = int(18 * 60 + rng.normal(0, 30)); dep = int(8 * 60 + rng.normal(0, 20))
    ev_soc_arr = rng.uniform(0.45, 0.70)
    fc_load = load * (1 + 0.15 * rng.standard_normal())
    fc_pv = pv * (1 + 0.2 * rng.standard_normal())
    return dict(pv=pv, load=load, arr=arr, dep=dep, ev_arr=ev_soc_arr, fc_load=fc_load, fc_pv=fc_pv)


def make_days(seed=7, per_season=7):
    """The 28 representative days used in the paper (7 per season, seed 7)."""
    rng = np.random.default_rng(seed)
    days = []
    for s in SEASONS:
        for _ in range(per_season):
            days.append(make_day(rng, s))
    return days


def plugged(m, day):
    """True while the EV is at home (from arrival to departure, across midnight)."""
    return m >= day['arr'] or m < day['dep']
