"""Extreme Value Theory thresholds (paper, Eq. 2) and alarm logic. NumPy/SciPy only."""
import numpy as np


def pot_threshold(scores, q=1e-4, level=98.0):
    """Peaks-Over-Threshold threshold from normal validation scores.

    u = ``level``-th percentile; a generalized Pareto distribution is fitted by maximum likelihood to
    the exceedances; tau = u + sigma/gamma * ((q n / N_u)^(-gamma) - 1).
    Returns ``(tau, info)``.
    """
    from scipy.stats import genpareto
    s = np.asarray(scores, float)
    s = s[np.isfinite(s)]
    u = np.percentile(s, level); exc = s[s > u] - u
    g, _, sc = genpareto.fit(exc, floc=0)
    n, nu = len(s), len(exc)
    if abs(g) > 1e-6:
        tau = u + sc / g * ((q * n / nu) ** (-g) - 1)
    else:
        tau = u - sc * np.log(q * n / nu)
    return float(tau), dict(u=float(u), gamma=float(g), sigma=float(sc), n=int(n), n_exceed=int(nu), q=q)


def static_threshold(scores, k=3.0):
    """Heuristic baseline: mean + k standard deviations of validation scores."""
    s = np.asarray(scores, float); s = s[np.isfinite(s)]
    return float(s.mean() + k * s.std())


def first_alarm(s, thr, k=3, start=0):
    """Index at which ``k`` consecutive scores exceed ``thr`` (from ``start``), or None."""
    a = np.nan_to_num(np.asarray(s, float), nan=-1) > thr
    run = np.convolve(a.astype(int), np.ones(k, int), 'full')[:len(a)] >= k
    idx = np.where(run[start:])[0]
    return int(idx[0] + start) if len(idx) else None


def count_alarms(s, thr, k=3, start=0, refractory=60):
    """Number of alarm events in a score series, with a refractory period after each alarm."""
    n = 0; st = start
    while True:
        a = first_alarm(s, thr, k=k, start=st)
        if a is None:
            return n
        n += 1; st = a + refractory
