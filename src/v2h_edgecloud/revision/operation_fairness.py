"""Fairness baselines: cloud control with the same local fallback rule, and grid-outage policy decomposition."""
import json, numpy as np
from v2h_edgecloud.params import N, DT, ESS_E, ESS_P, ESS_MIN, ESS_MAX, EV_E, EV_P, EV_MIN, ETA, CRIT_KW, PRICE, PRICE_OFF, EV_REQ, DAILY_DRIVE_KWH, SEASONS
from v2h_edgecloud.profiles import make_days, make_day, plugged
from v2h_edgecloud.dispatch import controller, clip_to_limits, run_day
from v2h_edgecloud.network import link_process

def run_cloud_localfb(day, rng, link, hold=5):
    """Cloud computes set-points; when they expire, the device runs the SAME rule locally (no unmanaged fallback)."""
    ess, ev = 0.5, 0.60; cost = 0.0; peak = 0.0; held = None; age = 99; loc = 0
    for m in range(N):
        if m == day['arr']: ev = min(ev, day['ev_arr'])
        plug = plugged(m, day); net = day['load'][m] - day['pv'][m]
        succ = any(rng.random() > 0 and rng.random() > 0 for _ in range(3))
        if link is not None and not link[m]: succ = False
        if succ: held = controller(m, net, ess, ev, plug, day); age = 0
        else: age += 1
        if held is not None and age <= hold: p_ess, p_ev = held
        else: p_ess, p_ev = controller(m, net, ess, ev, plug, day); loc += 1
        if not plug: p_ev = 0.0
        p_ess, p_ev = clip_to_limits(p_ess, p_ev, ess, ev)
        ess += (p_ess * ETA if p_ess > 0 else p_ess / ETA) * DT / ESS_E; ev += (p_ev * ETA if p_ev > 0 else p_ev / ETA) * DT / EV_E
        imp = max(net + p_ess + p_ev, 0); cost += imp * PRICE[m] * DT; peak = max(peak, imp)
        if m == day['dep'] - 1: ev -= DAILY_DRIVE_KWH / EV_E
    cost -= ((ess - 0.5) * ESS_E + (ev - 0.60) * EV_E) * PRICE_OFF / ETA
    return dict(cost=cost, peak=peak, local=loc / N)

days = make_days(); out = {}
edge = [run_day(d, 'edge', 0, None) for d in days]
out['edge'] = dict(cost=float(np.mean([x['cost'] for x in edge])), peak=float(np.mean([x['peak'] for x in edge])))
for u in (0.05, 0.1, 0.2, 0.3):
    rng = np.random.default_rng(300 + int(u * 100)); c = []; pk = []; lf = []
    for _ in range(10):
        for d in days:
            o = run_cloud_localfb(d, rng, link_process(rng, u)); c.append(o['cost']); pk.append(o['peak']); lf.append(o['local'])
    out[f'cloud_localfb_{u}'] = dict(cost=float(np.mean(c)), cost_sd=float(np.std(c)), peak=float(np.mean(pk)), local_share=float(np.mean(lf)))
    rng = np.random.default_rng(300 + int(u * 100)); c = []
    for _ in range(10):
        for d in days:
            c.append(run_day(d, 'cloud', 0.0, rng, link=link_process(rng, u))['cost'])
    out[f'cloud_unmanaged_{u}'] = dict(cost=float(np.mean(c)), cost_sd=float(np.std(c)))
out['edge_cost_sd'] = float(np.std([x['cost'] for x in edge]))

# grid outages: decompose shedding and EV reserve
def outages(n=1000, seed=11):
    rng = np.random.default_rng(seed); ds = [make_day(rng, s) for s in SEASONS for _ in range(25)]
    modes = {'cloud': (False, EV_MIN), 'reserve_only': (False, 0.30), 'shedding_only': (True, EV_MIN), 'edge': (True, 0.30)}
    res = {k: [] for k in modes}
    for _ in range(n):
        d = ds[rng.integers(len(ds))]; start = int(rng.integers(0, N)); dur = int(rng.uniform(2, 12) * 60)
        ess0 = rng.uniform(0.3, 0.9); ev0 = rng.uniform(0.35, 0.85); plug0 = rng.random() < 0.7
        for k, (shed, floor) in modes.items():
            ess, ev = ess0, ev0; dark = 0
            for i in range(dur):
                m = (start + i) % N; demand = CRIT_KW if shed else d['load'][m]; net = demand - d['pv'][m]
                aE = max(0, ess - ESS_MIN) * ESS_E * ETA; aV = max(0, ev - floor) * EV_E * ETA if plug0 else 0
                if net <= 0: ess = min(ESS_MAX, ess + min(-net, ESS_P) * ETA * DT / ESS_E)
                else:
                    e = net * DT; pl = ESS_P + (EV_P if plug0 else 0)
                    if net <= pl and e <= aE + aV:
                        fe = min(e, aE, ESS_P * DT); ess -= fe / ETA / ESS_E; rest = e - fe
                        if rest > 0: ev -= rest / ETA / EV_E
                    else: dark += 1
            res[k].append(dict(full=dark == 0, ev=ev if plug0 else None))
    return {k: dict(full=float(np.mean([x['full'] for x in v]) * 100), ev_below30=float(np.mean([x['ev'] < 0.3 - 1e-6 for x in v if x['ev'] is not None]) * 100),
                    ev_min=float(min(x['ev'] for x in v if x['ev'] is not None) * 100)) for k, v in res.items()}
out['outage'] = outages()
json.dump(out, open(__import__('os').path.join(__import__('os').environ.get('V2H_OUT', '.'), 'fair_results.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
