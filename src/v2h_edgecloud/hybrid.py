"""Hybrid detector of the Appl. Sci. revision (Section 3.4, Eq. 3): TCN-AE window score OR EVT-calibrated
physics-consistency residual checks, three consecutive windows, 60-s refractory period."""
import json
import os
import numpy as np
from .telemetry import feats
from .evt import first_alarm, count_alarms

CALIBRATION = os.path.join(os.path.dirname(__file__), 'models', 'v2h_calibration.json')


def load_calibration(path=CALIBRATION):
    with open(path) as f:
        c = json.load(f)
    c['lo'] = np.array(c['lo']); c['hi'] = np.array(c['hi']); c['residual_tau'] = np.array(c['residual_tau'])
    return c


def normalize(X, cal):
    """Raw 12-channel telemetry -> 16 normalized channels (raw + residuals)."""
    return (feats(X) - cal['lo']) / (cal['hi'] - cal['lo'] + 1e-9)


def residual_scores(Xn, w=60):
    """Mean of the squared normalized residual over the last w samples, for the four residual channels."""
    r = (Xn[:, 12:16] - 0.5) ** 2
    k = np.ones(w) / w
    s = np.stack([np.convolve(r[:, j], k, 'full')[:len(r)] for j in range(4)], 1)
    s[:w - 1] = np.nan
    return s


def window_scores(Xn, model=None):
    """TCN-AE window score (Eq. 1); requires PyTorch and the bundled weights."""
    from .detector import load_pretrained, score_series
    model = model or load_pretrained()
    return score_series(model, Xn)


def evaluate(X, cal=None, model=None, start=0):
    """Score one telemetry record. Returns normalized score series and the first alarm of each detector."""
    cal = cal or load_calibration()
    Xn = normalize(X, cal)
    rs = residual_scores(Xn) / cal['residual_tau']
    try:
        ws = window_scores(Xn, model) / cal['window_tau']
        have_tcn = True
    except ImportError:
        ws = np.full(len(X), np.nan); have_tcn = False
    rmax = np.nanmax(np.nan_to_num(rs, nan=-1), axis=1)
    hyb = np.maximum(np.nan_to_num(ws, nan=-1), rmax)
    k = cal['consecutive']
    return dict(window=ws, residual=rmax, residual_each=rs, have_tcn=have_tcn,
                alarm_window=first_alarm(ws, 1.0, k=k, start=start) if have_tcn else None,
                alarm_residual=first_alarm(rmax, 1.0, k=k, start=start),
                alarm_hybrid=first_alarm(hyb, 1.0, k=k, start=start),
                fired=[cal['residual_channels'][j] for j in np.where(np.nanmax(np.nan_to_num(rs, nan=-1), axis=0) > 1)[0]])


def count_false_alarms(X, cal=None, model=None):
    r = evaluate(X, cal, model)
    hyb = np.maximum(np.nan_to_num(r['window'], nan=-1), r['residual'])
    return count_alarms(hyb, 1.0, k=3, start=59)
