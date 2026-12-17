"""Minute-level V2H dispatch (paper, Section 2.5) and the cloud-only comparison."""
import numpy as np
from .params import (N, DT, PRICE, PEAK, OFF, ESS_E, ESS_P, ESS_MIN, ESS_MAX, EV_E, EV_P, EV_MIN,
                     EV_MAX, EV_RES, EV_REQ, ETA, DAILY_DRIVE_KWH, SETPOINT_HOLD_MIN, PRICE_OFF)
from .profiles import plugged


def controller(m, net, ess, ev, plug, day):
    """Deterministic supervisory policy executed every minute at the edge.

    Parameters: minute ``m``, net load ``net`` = load - PV (kW), ESS and EV SOC (0-1), EV presence.
    Returns ``(p_ess, p_ev)`` in kW at the AC side: positive = charge, negative = discharge.
    """
    p_ess = p_ev = 0.0
    if OFF[m]:  # off-peak: charge EV to reach EV_REQ by departure, top up ESS to 50%
        if plug:
            mins_left = (day['dep'] - m) % N
            deficit = max(0, EV_REQ + 0.01 - ev) * EV_E / ETA
            p_ev = min(EV_P, deficit / max(mins_left * DT, DT) * 1.25) if mins_left > 0 else 0
        if net < 0:
            p_ess = min(-net, ESS_P, (ESS_MAX - ess) * ESS_E / DT / ETA)
        elif ess < 0.5:
            p_ess = min(1.5, (0.5 - ess) * ESS_E / DT / ETA)
    elif net < 0:  # PV surplus -> ESS first, then EV
        sur = -net
        p_ess = min(sur, ESS_P, (ESS_MAX - ess) * ESS_E / DT / ETA); sur -= p_ess
        if plug:
            p_ev = min(sur, EV_P, (EV_MAX - ev) * EV_E / DT / ETA)
    else:  # mid/peak: cover net load
        need = net
        ess_floor = ESS_MIN if PEAK[m] else 0.5   # keep ESS for the evening peak during mid-price
        p_ess = -min(need, ESS_P, max(0, (ess - ess_floor)) * ESS_E * ETA / DT); need += p_ess
        if plug and PEAK[m] and need > 0:
            p_ev = -min(need, EV_P, max(0, ev - EV_RES) * EV_E * ETA / DT)
    return p_ess, p_ev


def fallback(m, ess, ev, plug):
    """Device default after a remote set-point expires (cloud-only): unmanaged EV charging,
    idle ESS, no V2H."""
    p_ev = min(EV_P, (EV_MAX - ev) * EV_E / DT / ETA) if plug else 0.0
    return 0.0, p_ev


def clip_to_limits(p_ess, p_ev, ess, ev):
    """Hard power and SOC limits enforced by the devices, independent of any AI output."""
    p_ess = float(np.clip(p_ess, -min(ESS_P, max(0, ess - ESS_MIN) * ESS_E * ETA / DT),
                          min(ESS_P, max(0, ESS_MAX - ess) * ESS_E / DT / ETA)))
    p_ev = float(np.clip(p_ev, -min(EV_P, max(0, ev - EV_MIN) * EV_E * ETA / DT),
                         min(EV_P, max(0, EV_MAX - ev) * EV_E / DT / ETA)))
    return p_ess, p_ev


def run_day(day, mode, p_loss, rng, timeout=SETPOINT_HOLD_MIN, link=None):
    """Simulate one day under ``mode`` = 'edge' or 'cloud'.

    Cloud-only: one transaction per minute (up to three attempts, independent loss ``p_loss``);
    ``link`` (bool array, True = WAN up) models bursty outages. Set-points are held for ``timeout``
    minutes, then devices fall back. Returns cost (US$), peak import (kW), departure check and the
    share of minutes on fallback.
    """
    ess, ev = 0.5, 0.60
    cost = 0.0; peak = 0.0; held = None; age = 99; dep_ok = True; fb_min = 0
    for m in range(N):
        if m == day['arr']:
            ev = min(ev, day['ev_arr'])
        plug = plugged(m, day)
        net = day['load'][m] - day['pv'][m]
        if mode == 'edge':
            p_ess, p_ev = controller(m, net, ess, ev, plug, day)
        else:
            succ = any(rng.random() > p_loss and rng.random() > p_loss for _ in range(3))
            if link is not None and not link[m]:
                succ = False
            if succ:
                held = controller(m, net, ess, ev, plug, day); age = 0
            else:
                age += 1
            if held is not None and age <= timeout:
                p_ess, p_ev = held
            else:
                p_ess, p_ev = fallback(m, ess, ev, plug); fb_min += 1
        if not plug:
            p_ev = 0.0
        p_ess, p_ev = clip_to_limits(p_ess, p_ev, ess, ev)
        ess += (p_ess * ETA if p_ess > 0 else p_ess / ETA) * DT / ESS_E
        ev += (p_ev * ETA if p_ev > 0 else p_ev / ETA) * DT / EV_E
        grid = net + p_ess + p_ev
        imp = max(grid, 0)
        cost += imp * PRICE[m] * DT
        peak = max(peak, imp)
        if m == day['dep'] - 1:
            if ev < EV_REQ - 1e-3:
                dep_ok = False
            ev -= DAILY_DRIVE_KWH / EV_E
    cost -= ((ess - 0.5) * ESS_E + (ev - 0.60) * EV_E) * PRICE_OFF / ETA   # value storage deviation
    return dict(cost=cost, peak=peak, dep_ok=dep_ok, fb=fb_min / N)


def unmanaged(days):
    """Reference without EMS: EV charges at full power on arrival, ESS idle. Returns mean cost, peak."""
    c = []; pk = []
    for d in days:
        ev = 0.60; cost = 0; peak = 0
        for m in range(N):
            if m == d['arr']:
                ev = min(ev, d['ev_arr'])
            plug = plugged(m, d)
            p_ev = min(EV_P, max(0, EV_MAX - ev) * EV_E / DT / ETA) if plug else 0
            ev += p_ev * ETA * DT / EV_E
            if m == d['dep'] - 1:
                ev -= DAILY_DRIVE_KWH / EV_E
            imp = max(d['load'][m] - d['pv'][m] + p_ev, 0)
            cost += imp * PRICE[m] * DT; peak = max(peak, imp)
        cost -= (ev - 0.60) * EV_E * PRICE_OFF / ETA
        c.append(cost); pk.append(peak)
    return float(np.mean(c)), float(np.mean(pk))
