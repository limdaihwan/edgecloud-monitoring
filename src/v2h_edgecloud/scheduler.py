"""Priority-reserve greedy charging scheduler (Algorithm 1 of the companion ICONI 2026 microgrid
paper) for a rapidly deployable edge node, with FCFS, EDF and no-reserve baselines and a
cloud-only variant that runs the same algorithm over a lossy link.

This is an independent re-implementation from the settings stated in that paper; its numbers are
not expected to match the paper's Table 2 exactly.
"""
import numpy as np

DT_H = 5 / 60                      # slot length (h)
T = 288                            # 24 h
ESS_KWH, E_MIN, E_RES, E_MAX = 60.0, 0.10, 0.25, 1.00
ETA_C = ETA_D = 0.95
PORTS = 4
LAMBDA = 0.5
PLATFORMS = {  # name: (priority w, battery kWh, charge kW)
    'recon_drone': (3, 1.2, 0.9),
    'logistics_drone': (2, 1.6, 1.2),
    'ugv': (1, 3.0, 2.5),
}
W_MAX = 3


def scenario(rng):
    """One 24 h scenario: PV and base load per slot, and 40-51 charging requests."""
    t = np.arange(T) * DT_H
    peak = rng.uniform(8, 12)
    cloud = np.clip(1 - 0.5 * rng.beta(2, 5) - 0.25 * np.abs(np.convolve(rng.standard_normal(T), np.ones(6) / 6, 'same')), 0.2, 1)
    pv = peak * np.clip(np.sin(np.pi * (t - 6) / 13), 0, None) ** 1.3 * cloud
    base = rng.uniform(0.6, 1.2) + 0.15 * np.sin(2 * np.pi * (t - 14) / 24)
    reqs = []
    names = list(PLATFORMS)
    for k in range(int(rng.integers(40, 52))):
        nm = names[rng.choice(3, p=[0.4, 0.35, 0.25])]
        w, cap, p = PLATFORMS[nm]
        a = int(rng.integers(0, T - 24)); d = min(T, a + int(rng.integers(4, 25)))
        reqs.append(dict(id=k, kind=nm, w=w, cap=cap, p=p, a=a, d=d,
                         s0=float(rng.uniform(0.10, 0.40)), req=float(rng.uniform(0.80, 1.00))))
    return dict(pv=pv, base=base, reqs=reqs, e0=float(rng.uniform(0.4, 0.7)) * ESS_KWH)


def plan_slot(t, E, pv, base, plats, method='proposed'):
    """Charging decisions for slot t. ``plats`` items need keys w, p, a, d, s, req, cap."""
    B = E + (ETA_C * pv - base) * DT_H
    A = [i for i, x in enumerate(plats) if x['a'] <= t < x['d'] and x['s'] < x['req']]
    if method == 'fcfs':
        A.sort(key=lambda i: (plats[i]['a'], plats[i]['id']))
    elif method == 'edf':
        A.sort(key=lambda i: (plats[i]['d'], plats[i]['id']))
    else:
        A.sort(key=lambda i: (-plats[i]['w'] / max(1, plats[i]['d'] - t), plats[i]['id']))
    x = set()
    for i in A:
        if len(x) == PORTS:
            break
        e = plats[i]['p'] * DT_H / ETA_D
        if method == 'proposed':
            floor = (E_MIN if plats[i]['w'] == W_MAX else E_RES) * ESS_KWH
        else:
            floor = E_MIN * ESS_KWH
        if B - e >= floor:
            x.add(i); B -= e
    return x


def simulate(sc, method='proposed', loss=0.0, rng=None, retries=2):
    """Run one scenario. ``method`` in {'fcfs','edf','noreserve','proposed'}; ``loss``>0 runs the
    proposed algorithm in the cloud: a decision arrives only if one of 1+retries request/response
    transactions survives; otherwise the last received schedule is kept."""
    plats = [dict(r, s=r['s0']) for r in sc['reqs']]
    E = sc['e0']; below = 0; last = set(); ok_slots = 0; trace = []
    alg = 'proposed' if method in ('proposed', 'cloud') else method
    for t in range(T):
        pv, base = sc['pv'][t], sc['base'][t]
        if loss > 0:
            got = any(rng.random() > loss and rng.random() > loss for _ in range(1 + retries))
            if got:
                last = plan_slot(t, E, pv, base, plats, alg); ok_slots += 1
            x = {i for i in last if plats[i]['a'] <= t < plats[i]['d'] and plats[i]['s'] < plats[i]['req']}
        else:
            x = plan_slot(t, E, pv, base, plats, alg); ok_slots += 1
        draw = 0.0
        for i in sorted(x):
            q = plats[i]
            e_need = (q['req'] - q['s']) * q['cap']
            e = min(q['p'] * DT_H, e_need, max(0.0, E - E_MIN * ESS_KWH - draw))
            q['s'] += e / q['cap']; draw += e / ETA_D
        E = float(np.clip(E + ETA_C * pv * DT_H - draw - base * DT_H, 0, E_MAX * ESS_KWH))
        below += E < E_RES * ESS_KWH; trace.append(E)
    sw = sum(q['w'] for q in plats)
    R = sum(q['w'] * min(1, q['s'] / q['req']) for q in plats) / sw
    done = [q['s'] >= q['req'] - 1e-9 for q in plats]
    crit = [d for d, q in zip(done, plats) if q['w'] == W_MAX]
    trace = np.array(trace)
    return dict(R=R, compl=float(np.mean(done)), compl_w3=float(np.mean(crit)) if crit else float('nan'),
                hours_below=below * DT_H, J=objective(R, trace), success=ok_slots / T, trace=trace)


def objective(R, trace):
    pen = np.mean(np.clip(E_RES * ESS_KWH - trace, 0, None)) / (E_RES * ESS_KWH)
    return R - LAMBDA * pen


def run(n=1000, seed=7, losses=(0.3, 0.5), progress=print):
    rng = np.random.default_rng(seed)
    scs = [scenario(rng) for _ in range(n)]
    out = {}
    rows = [('FCFS', 'fcfs', 0), ('EDF', 'edf', 0), ('Greedy w/o reserve', 'noreserve', 0)]
    rows += [(f'Cloud-only (p = {p})', 'cloud', p) for p in losses] + [('Proposed (edge)', 'proposed', 0)]
    for name, m, p in rows:
        progress(f'scheduler: {name}')
        r2 = np.random.default_rng(seed + int(p * 100) + 1)
        res = [simulate(sc, m, p, r2) for sc in scs]
        R = np.array([x['R'] for x in res]); J = np.array([x['J'] for x in res])
        out[name] = dict(R=float(R.mean()), compl=float(np.mean([x['compl'] for x in res]) * 100),
                         compl_w3=float(np.nanmean([x['compl_w3'] for x in res]) * 100),
                         hours_below=float(np.mean([x['hours_below'] for x in res])), J=float(J.mean()),
                         success=float(np.mean([x['success'] for x in res]) * 100))
    return out


def cloud_success_curve(losses=(0, .1, .2, .3, .4, .5, .6), retries=2, n=200000, seed=3):
    """Probability that a cloud scheduling transaction completes (request and response both arrive
    in at least one of 1+retries attempts); edge scheduling does not depend on the link."""
    rng = np.random.default_rng(seed); out = {}
    for p in losses:
        ok = np.zeros(n, bool)
        for _ in range(1 + retries):
            ok |= (rng.random(n) > p) & (rng.random(n) > p)
        out[p] = float(ok.mean() * 100)
    return out
