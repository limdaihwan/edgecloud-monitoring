"""1 Hz V2H telemetry, physics-consistency residuals, fault injection and hard protection limits
(paper, Section 3.2, fault scenarios)."""
import numpy as np
from .params import (N, DT, ESS_E, ESS_P, ESS_MIN, ESS_MAX, EV_E, EV_P, EV_MIN, EV_MAX, ETA, SEASONS,
                     DAILY_DRIVE_KWH)
from .profiles import make_day, plugged
from .dispatch import controller

EP = 1800                     # episode length (s)
V_N = 230.0                   # nominal AC voltage (V)
I_RATED = EV_P * 1000 / V_N   # charger rated current (A)
AMB = {'winter': 3.0, 'spring': 15.0, 'summer': 28.0, 'autumn': 14.0}
RAW_CHANNELS = ['P_grid', 'P_pv', 'P_load', 'P_ev', 'P_ess', 'I_charger', 'V_ac', 'SOC_ev', 'SOC_ess',
                'T_ess', 'T_charger', 'T_ambient']
RESIDUALS = ['r_charger_VI', 'r_meter_balance', 'r_soc_ev', 'r_soc_ess']
CHANNELS = RAW_CHANNELS + RESIDUALS
RES_LO = np.array([-7.0, -7.0, -2.0, -2.0]); RES_HI = -RES_LO     # rated-value scaling of residuals
FAULTS = ['overcurrent', 'voltage', 'sensor', 'soc', 'thermal']


def trace_day(day):
    """Minute-level edge dispatch trace: columns p_ess, p_ev, soc_ess, soc_ev, plugged."""
    ess, ev = 0.5, 0.60; out = np.zeros((N, 5))
    for m in range(N):
        if m == day['arr']:
            ev = min(ev, day['ev_arr'])
        plug = plugged(m, day)
        net = day['load'][m] - day['pv'][m]
        p_ess, p_ev = controller(m, net, ess, ev, plug, day)
        if not plug:
            p_ev = 0.0
        p_ess = float(np.clip(p_ess, -min(ESS_P, max(0, ess - ESS_MIN) * ESS_E * ETA / DT),
                              min(ESS_P, max(0, ESS_MAX - ess) * ESS_E / DT / ETA)))
        p_ev = float(np.clip(p_ev, -min(EV_P, max(0, ev - EV_MIN) * EV_E * ETA / DT),
                             min(EV_P, max(0, EV_MAX - ev) * EV_E / DT / ETA)))
        out[m] = [p_ess, p_ev, ess, ev, plug]
        ess += (p_ess * ETA if p_ess > 0 else p_ess / ETA) * DT / ESS_E
        ev += (p_ev * ETA if p_ev > 0 else p_ev / ETA) * DT / EV_E
        if m == day['dep'] - 1:
            ev -= DAILY_DRIVE_KWH / EV_E
    return out


class Bank:
    """A set of simulated days with their dispatch traces (train / validation / test banks)."""

    def __init__(self, seed, ndays=40):
        rng = np.random.default_rng(seed); self.days = []
        for i in range(ndays):
            s = SEASONS[i % 4]; d = make_day(rng, s); d['season'] = s; d['tr'] = trace_day(d)
            self.days.append(d)


def _ar(rng, n, rho):
    x = 0.0
    for e in rng.standard_normal(n):
        x = rho * x + e
        yield x


def lag(u, tau, x0):
    y = np.empty_like(u); a = 1 / tau; x = x0
    for i in range(len(u)):
        x += a * (u[i] - x); y[i] = x
    return y


def episode(bank, rng, need_ev=False, need_ess=False):
    """Raw 1 Hz telemetry (EP x 12) for a random 30-min window of a bank day."""
    while True:
        d = bank.days[rng.integers(len(bank.days))]; m0 = int(rng.integers(0, N - EP // 60 - 1))
        tr = d['tr'][m0:m0 + EP // 60 + 1]
        if need_ev and np.mean(np.abs(tr[:, 1]) > 1.0) < 0.9:
            continue
        if need_ess and np.mean(np.abs(tr[:, 0]) > 0.5) < 0.5:
            continue
        break
    t = np.arange(EP) / 60.0

    def mi(a):
        return np.interp(t, np.arange(len(a)), a)

    def ar(sd, rho):
        return sd * np.sqrt(1 - rho ** 2) * np.array(list(_ar(rng, EP, rho)))
    load = np.clip(mi(d['load'][m0:m0 + EP // 60 + 1]) + ar(0.06, 0.98), 0.3, None)
    pv = np.clip(mi(d['pv'][m0:m0 + EP // 60 + 1]) * (1 + ar(0.03, 0.99)), 0, None)
    p_ess = mi(tr[:, 0]) + ar(0.02, 0.9); p_ev = mi(tr[:, 1]) + ar(0.02, 0.9) * (np.abs(mi(tr[:, 1])) > 0.05)
    grid = load - pv + p_ess + p_ev + rng.normal(0, 0.02, EP)
    v = V_N - 0.6 * grid + rng.normal(0, 0.6, EP) + ar(0.8, 0.999) + rng.normal(0, 2)
    i_chg = np.abs(p_ev) * 1000 / v + rng.normal(0, 0.15, EP) * (np.abs(p_ev) > 0.05)
    soc_ev = 100 * (tr[0, 3] + np.cumsum(np.where(p_ev > 0, p_ev * ETA, p_ev / ETA)) / 3600 / EV_E) + rng.normal(0, 0.05, EP)
    soc_ess = 100 * (tr[0, 2] + np.cumsum(np.where(p_ess > 0, p_ess * ETA, p_ess / ETA)) / 3600 / ESS_E) + rng.normal(0, 0.05, EP)
    amb = AMB[d['season']] + rng.normal(0, 3) + ar(0.2, 0.999)
    t_ess = lag(amb + 4 + 1.2 * np.abs(p_ess), 600, amb[0] + 4 + 1.2 * abs(p_ess[0])) + rng.normal(0, 0.1, EP)
    t_chg = lag(amb + 6 + 1.5 * np.abs(p_ev), 300, amb[0] + 6 + 1.5 * abs(p_ev[0])) + rng.normal(0, 0.1, EP)
    return np.stack([grid, pv, load, p_ev, p_ess, i_chg, v, soc_ev, soc_ess, t_ess, t_chg, amb], 1)


def feats(X):
    """Append the four physics-consistency residuals computed at the edge (16 channels)."""
    r_p = X[:, 5] * X[:, 6] / 1000 - np.abs(X[:, 3])                 # charger V*I vs reported power (kW)
    r_bal = X[:, 0] - (X[:, 2] - X[:, 1] + X[:, 3] + X[:, 4])        # meter balance (kW)

    def soc_res(soc, p, E):
        e = np.cumsum(np.where(p > 0, p * ETA, p / ETA)) / 3600 / E * 100
        r = np.zeros(len(soc)); r[60:] = (soc[60:] - soc[:-60]) - (e[60:] - e[:-60]); return r
    r_ev = soc_res(X[:, 7], X[:, 3], EV_E); r_ess = soc_res(X[:, 8], X[:, 4], ESS_E)
    return np.column_stack([X, r_p, r_bal, r_ev, r_ess])


def inject(X, kind, rng):
    """Inject one fault type at a random onset (600-1200 s). Returns (faulty X, onset index)."""
    X = X.copy(); t0 = int(rng.integers(600, 1200)); t = np.arange(EP); s = np.clip((t - t0), 0, None)
    on = t >= t0
    if kind == 'overcurrent':
        X[:, 5] *= 1 + 0.35 * np.minimum(1, s / 120) * on
    elif kind == 'voltage':
        dev = rng.uniform(0.06, 0.12) * rng.choice([-1, 1])
        X[:, 6] += dev * V_N * np.minimum(1, s / 30) * on
    elif kind == 'sensor':
        if rng.random() < 0.5:
            X[on, 2] *= rng.uniform(1.2, 1.4)
        else:
            X[on, 8] = X[t0, 8]
    elif kind == 'soc':
        X[:, 7] -= rng.uniform(1.0, 2.0) / 60 * s * on
    elif kind == 'thermal':
        X[:, 9] += rng.uniform(0.03, 0.08) * s * on
    else:
        raise ValueError(kind)
    return X, t0


def hard_trip(X):
    """First index at which certified protection / BMS limits trip, or None."""
    oc = X[:, 5] > 1.1 * I_RATED
    v = (X[:, 6] > 1.10 * V_N) | (X[:, 6] < 0.88 * V_N)
    vs = np.convolve(v.astype(int), np.ones(2, int), 'full')[:len(X)] >= 2     # 2 s clearing time
    soc = X[:, 7] < 100 * EV_MIN
    th = X[:, 9] > 55.0
    c = oc | vs | soc | th
    i = int(np.argmax(c))
    return i if c[i] else None
