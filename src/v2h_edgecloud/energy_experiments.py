"""Energy experiments of the paper: WAN loss, bursty WAN outages, grid outages, latency.

``run_all()`` reproduces ``results.json`` (Table 2 and Figure 3) with the paper's seeds.
"""
import time
import numpy as np
from .params import (N, DT, ESS_E, ESS_P, ESS_MIN, ESS_MAX, EV_E, EV_P, EV_MIN, ETA, CRIT_KW,
                     EV_MOBILITY_RESERVE, SEASONS, FIELD_BUS_MEDIAN_MS, WAN_RTT_MEDIAN_MS, SERVER_MS)
from .profiles import make_day, make_days, plugged
from .dispatch import run_day, controller, unmanaged
from .network import link_process


def exp_loss(days, losses=(0, .1, .2, .3, .4, .5, .6)):
    """Independent packet loss (retransmission up to three attempts)."""
    res = {}
    ref = [run_day(d, 'edge', 0, None) for d in days]
    for p in losses:
        out = {'edge': [], 'cloud': []}
        rng = np.random.default_rng(100 + int(p * 100))
        for d, r in zip(days, ref):
            out['edge'].append(r)
            out['cloud'].append(run_day(d, 'cloud', p, rng))
        res[p] = {k: dict(cost=float(np.mean([x['cost'] for x in v])),
                          peak=float(np.mean([x['peak'] for x in v])),
                          dep=float(np.mean([x['dep_ok'] for x in v])),
                          fb=float(np.mean([x['fb'] for x in v]))) for k, v in out.items()}
    return res


def exp_disconnect(days, reps=10, unavails=(0.0, 0.05, 0.10, 0.20, 0.30)):
    """Bursty WAN outages (mean 30 min) at several unavailability levels."""
    res = {}
    edge = [run_day(d, 'edge', 0, None) for d in days]
    for u in unavails:
        rng = np.random.default_rng(300 + int(u * 100)); c = []; pk = []; fb = []
        for _ in range(reps):
            for d in days:
                o = run_day(d, 'cloud', 0.0, rng, link=link_process(rng, u))
                c.append(o['cost']); pk.append(o['peak']); fb.append(o['fb'])
        res[u] = dict(cloud_cost=float(np.mean(c)), cloud_peak=float(np.mean(pk)), cloud_fb=float(np.mean(fb)),
                      cloud_peak_p95=float(np.percentile(pk, 95)),
                      edge_cost=float(np.mean([x['cost'] for x in edge])),
                      edge_peak=float(np.mean([x['peak'] for x in edge])))
    return res


def outage_events(n=1000, seed=11):
    """Grid outages of 2-12 h with the WAN down. Edge: priority shedding to the critical load and an
    EV mobility reserve; cloud-only: no coordination, all loads drain storage. Returns per-event records."""
    rng = np.random.default_rng(seed)
    days = [make_day(rng, s) for s in SEASONS for _ in range(25)]
    out = {'edge': [], 'cloud': []}
    for _ in range(n):
        d = days[rng.integers(len(days))]
        start = int(rng.integers(0, N)); dur = int(rng.uniform(2, 12) * 60)
        ess0 = rng.uniform(0.3, 0.9); ev0 = rng.uniform(0.35, 0.85)
        plug0 = rng.random() < 0.7
        for mode in ['edge', 'cloud']:
            ess, ev = ess0, ev0; crit_served = crit_tot = 0; dark = 0
            ev_floor = EV_MOBILITY_RESERVE if mode == 'edge' else EV_MIN
            for i in range(dur):
                m = (start + i) % N
                pv = d['pv'][m]
                demand = CRIT_KW if mode == 'edge' else d['load'][m]
                net = demand - pv
                avail_ess = max(0, ess - ESS_MIN) * ESS_E * ETA
                avail_ev = max(0, ev - ev_floor) * EV_E * ETA if plug0 else 0
                if net <= 0:
                    ess = min(ESS_MAX, ess + min(-net, ESS_P) * ETA * DT / ESS_E); served = True
                else:
                    e = net * DT
                    p_lim = ESS_P + (EV_P if plug0 else 0)
                    if net <= p_lim and e <= avail_ess + avail_ev:
                        from_ess = min(e, avail_ess, ESS_P * DT); ess -= from_ess / ETA / ESS_E
                        rest = e - from_ess
                        if rest > 0:
                            ev -= rest / ETA / EV_E
                        served = True
                    else:
                        served = False
                crit_tot += CRIT_KW * DT
                if served:
                    crit_served += CRIT_KW * DT
                else:
                    dark += 1
            out[mode].append(dict(ratio=crit_served / crit_tot, full=dark == 0, ev_end=ev if plug0 else None, dur=dur))
    return out


def summarize_outages(out):
    summ = {}
    for mode, v in out.items():
        evs = [x['ev_end'] for x in v if x['ev_end'] is not None]
        long = [x for x in v if x['dur'] >= 8 * 60]
        summ[mode] = dict(ratio=float(np.mean([x['ratio'] for x in v])),
                          full=float(np.mean([x['full'] for x in v])),
                          full_long=float(np.mean([x['full'] for x in long])),
                          ev_end_mean=float(np.mean(evs)), ev_end_min=float(np.min(evs)),
                          ev_below30=float(np.mean([e < 0.30 - 1e-6 for e in evs])))
    return summ


def outage_by_duration(out, bins=((2, 4), (4, 6), (6, 8), (8, 10), (10, 12.01))):
    res = {}
    for mode, v in out.items():
        res[mode] = []
        for a, b in bins:
            sel = [x for x in v if a * 60 <= x['dur'] < b * 60]
            res[mode].append(dict(bin=f'{a:g}-{min(b, 12):g} h', n=len(sel),
                                  full=float(np.mean([x['full'] for x in sel]) * 100)))
    return res


def latency(days, n=20000, seed=5):
    """Control-loop latency: measured compute time + modeled field bus and WAN (ms)."""
    rng = np.random.default_rng(seed)
    d = days[0]; ts = []
    for _ in range(n):
        m = int(rng.integers(0, N)); ess = rng.uniform(.2, .9); ev = rng.uniform(.3, .9)
        t0 = time.perf_counter(); controller(m, d['load'][m] - d['pv'][m], ess, ev, plugged(m, d), d)
        ts.append(time.perf_counter() - t0)
    comp = np.array(ts) * 1e3
    bus = rng.lognormal(np.log(FIELD_BUS_MEDIAN_MS), 0.35, n)
    edge = comp + bus
    rtt = rng.lognormal(np.log(WAN_RTT_MEDIAN_MS), 0.35, n); server = rng.normal(SERVER_MS[0], SERVER_MS[1], n)
    cloud = bus + rtt + server + comp

    def st(a):
        return dict(mean=float(a.mean()), p50=float(np.percentile(a, 50)),
                    p95=float(np.percentile(a, 95)), p99=float(np.percentile(a, 99)))
    return dict(compute_us=float(comp.mean() * 1e3), edge=st(edge), cloud=st(cloud))


def uplink(channels=24):
    """Daily uplink volume: raw 1 Hz streaming vs edge summaries (5-min mean/min/max) plus events."""
    raw = channels * 86400 * (8 + 4) + 86400 * 60     # 8 B value + 4 B timestamp, 60 B MQTT/TLS per message
    summ = (1440 // 5) * (channels * 3 * 4 + 60)
    events = 40 * 400
    return dict(raw_MB=raw / 1e6, edge_MB=(summ + events) / 1e6, reduction=1 - (summ + events) / raw)


def run_all(reps=10, n_outages=1000, progress=print):
    days = make_days()
    progress('unmanaged reference ...'); um = unmanaged(days)
    progress('independent packet loss ...'); loss = exp_loss(days)
    progress('bursty WAN outages ...'); disc = exp_disconnect(days, reps=reps)
    progress('grid outages ...'); ev = outage_events(n=n_outages)
    progress('latency ...'); lat = latency(days)
    return dict(unmanaged=um, loss=loss, disc=disc, outage=summarize_outages(ev),
                outage_bins=outage_by_duration(ev), latency=lat, uplink=uplink())
