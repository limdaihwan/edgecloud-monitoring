"""WAN models: two-state Markov (Gilbert) link for bursty outages."""
import numpy as np
from .params import N, WAN_MEAN_OUTAGE_MIN


def link_process(rng, unavail, mean_down=WAN_MEAN_OUTAGE_MIN, n=N):
    """Per-minute link state (True = up) with long-run unavailability ``unavail`` and mean
    outage ``mean_down`` minutes."""
    up = np.ones(n, bool)
    if unavail <= 0:
        return up
    p_ud = 1 / mean_down * unavail / (1 - unavail); p_du = 1 / mean_down
    st = rng.random() > unavail
    for m in range(n):
        up[m] = st
        st = (rng.random() > p_ud) if st else (rng.random() < p_du)
    return up


def link_seq_seconds(rng, unavail, mean_down_s=1800, n=1800 * 40):
    """Per-second link state for the fault study (mean outage 30 min)."""
    up = np.ones(n, bool)
    if unavail <= 0:
        return up
    p_ud = 1 / mean_down_s * unavail / (1 - unavail); p_du = 1 / mean_down_s; st = rng.random() > unavail
    for i in range(n):
        up[i] = st; st = (rng.random() > p_ud) if st else (rng.random() < p_du)
    return up


def next_up(up, t):
    """First time index >= t at which the link is up."""
    i = int(np.ceil(t))
    while i < len(up) and not up[i]:
        i += 1
    return float(i)
