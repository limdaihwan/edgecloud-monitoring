"""Revision experiments (same seeds/streams as fault_experiments.run for the 300 fault episodes)."""
import json, time, math, numpy as np, torch
from scipy import stats
from v2h_edgecloud.telemetry import Bank, episode, feats, hard_trip, RES_LO, RES_HI, FAULTS, EP, V_N, CHANNELS
from v2h_edgecloud.detector import TCNAE, windows, DEFAULT_WEIGHTS, W
from v2h_edgecloud.evt import pot_threshold, static_threshold, first_alarm, count_alarms
from v2h_edgecloud.network import link_seq_seconds
from v2h_edgecloud.fault_experiments import SEED
from v2h_edgecloud.extensions import chan_err
from scipy.stats import genpareto
torch.set_num_threads(4); t0=time.time()

def inject_rec(X, kind, rng):
    """Identical to telemetry.inject (same rng draws) but also returns the fault parameters."""
    X = X.copy(); t0_ = int(rng.integers(600, 1200)); t = np.arange(EP); s = np.clip((t - t0_), 0, None); on = t >= t0_; info = {}
    if kind == 'overcurrent':
        X[:, 5] *= 1 + 0.35 * np.minimum(1, s / 120) * on
    elif kind == 'voltage':
        dev = rng.uniform(0.06, 0.12) * rng.choice([-1, 1]); info['dev'] = float(dev)
        X[:, 6] += dev * V_N * np.minimum(1, s / 30) * on
    elif kind == 'sensor':
        if rng.random() < 0.5:
            f = rng.uniform(1.2, 1.4); X[on, 2] *= f; info.update(sub='load_bias', factor=float(f))
        else:
            X[on, 8] = X[t0_, 8]; info.update(sub='frozen_soc')
    elif kind == 'soc':
        X[:, 7] -= rng.uniform(1.0, 2.0) / 60 * s * on
    elif kind == 'thermal':
        X[:, 9] += rng.uniform(0.03, 0.08) * s * on
    return X, t0_, info

rng = np.random.default_rng(SEED); torch.manual_seed(SEED)
trb, vab, teb = Bank(11, 40), Bank(12, 40), Bank(13, 24)
Xtr = [episode(trb, rng) for _ in range(240)]; Xva = [episode(vab, rng) for _ in range(120)]
allX = np.concatenate(Xtr); lo, hi = allX.min(0), allX.max(0); lo = np.concatenate([lo, RES_LO]); hi = np.concatenate([hi, RES_HI])
norm = lambda X: (feats(X) - lo) / (hi - lo + 1e-9)
model = TCNAE(); model.load_state_dict(torch.load(DEFAULT_WEIGHTS, map_location='cpu')); model.eval()
VE = [chan_err(model, norm(X)) for X in Xva]
vs = np.concatenate([e.sum(1)[W - 1::5] for e in VE]); vc = np.concatenate([e[W - 1::5] for e in VE])
Xno = [episode(teb, rng) for _ in range(50)]; NE = [chan_err(model, norm(X)) for X in Xno]
FE = []
for f in FAULTS:
    for _ in range(60):
        X = episode(teb, rng, need_ev=f in ('overcurrent', 'soc'), need_ess=f == 'thermal'); Xf, t0f, info = inject_rec(X, f, rng)
        hw = hard_trip(Xf); hw = hw if (hw is not None and hw >= t0f) else None
        FE.append(dict(f=f, t0=t0f, hw=hw, info=info, Xf=Xf, e=chan_err(model, norm(Xf)), pess=float(np.mean(np.abs(Xf[t0f:, 4])))))
        for u_ in (0.0, 0.3): link_seq_seconds(rng, u_)
static = static_threshold(vs); pot, info = pot_threshold(vs, 1e-4, 98)
C = vc.shape[1]
cfit = []
for j in range(C):
    tau, inf = pot_threshold(vc[:, j], 1e-4 / C, 98); cfit.append(dict(ch=CHANNELS[j], tau=tau, **inf))
cth = np.array([c['tau'] for c in cfit])
print('check', round(static, 4), round(pot, 4))

# ---- extended normal set: 336 episodes (168 h) from the test bank with a separate seed
rngN = np.random.default_rng(777)
XnoL = [episode(teb, rngN) for _ in range(336)]; NEL = [chan_err(model, norm(X)) for X in XnoL]

def win(thr, k=3):
    return lambda e, st, count=False: (count_alarms(e.sum(1), thr, k=k, start=W - 1) if count else first_alarm(e.sum(1), thr, k=k, start=st))
def chan(th, idx=None, k=3):
    idx = list(range(C)) if idx is None else idx
    def fn(e, st, count=False):
        a = (np.nan_to_num(e[:, idx], nan=-1) > th[idx]).any(1).astype(float)
        return count_alarms(a, 0.5, k=k, start=W - 1) if count else first_alarm(a, 0.5, k=k, start=st)
    return fn

def detect(fn):
    out = []
    for r in FE:
        a = fn(r['e'], r['t0']); cand = [x for x in [a, r['hw']] if x is not None]
        out.append((min(cand) - r['t0']) if cand else None)
    return out
def fa(fn, NEs, hours):
    n = sum(fn(e, None, count=True) for e in NEs); lo_, hi_ = stats.poisson.interval(0.95, n) if n > 0 else (0, 0)
    hi_ = stats.chi2.ppf(0.975, 2 * (n + 1)) / 2  # exact upper
    lo_ = stats.chi2.ppf(0.025, 2 * n) / 2 if n > 0 else 0.0
    return dict(count=int(n), hours=hours, per_day=n / hours * 24, ci=[lo_ / hours * 24, hi_ / hours * 24])
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d * 100, (c + h) / d * 100]

cfgs = {'hardware': lambda e, st, count=False: (0 if count else None), 'static': win(static), 'window': win(pot), 'channel': chan(cth)}
# ablation: residual-only (channels 12..15 of the same per-channel errors are reconstruction errors; residual-only uses
# the residual signals themselves): EVT on windowed mean of squared normalized residuals
def resid_scores(Xn):
    r = (Xn[:, 12:16] - 0.5) ** 2  # residuals scaled to [0,1] with 0.5 = zero residual
    k = np.ones(W) / W; s = np.stack([np.convolve(r[:, j], k, 'full')[:len(r)] for j in range(4)], 1); s[:W - 1] = np.nan; return s
VR = [resid_scores(norm(X)) for X in Xva]; vr = np.concatenate([v[W - 1::5] for v in VR])
rth = np.array([pot_threshold(vr[:, j], 1e-4 / 4, 98)[0] for j in range(4)])
RFE = [resid_scores(norm(r['Xf'])) for r in FE]
rfit = [dict(ch=CHANNELS[12 + j], **pot_threshold(vr[:, j], 1e-4 / 4, 98)[1], tau=float(rth[j])) for j in range(4)]; RNL = [resid_scores(norm(X)) for X in XnoL]; RNE = [resid_scores(norm(X)) for X in Xno]
def resid_fn(store):
    def fn(e, st, count=False):
        a = (np.nan_to_num(e, nan=-1) > rth).any(1).astype(float)
        return count_alarms(a, 0.5, k=3, start=W - 1) if count else first_alarm(a, 0.5, k=3, start=st)
    return fn
res = {}
for name, fn in cfgs.items():
    d = detect(fn); k = sum(x is not None for x in d)
    res[name] = dict(detected=k, n=len(d), rate=k / len(d) * 100, ci=wilson(k, len(d)), delay=float(np.mean([x for x in d if x is not None])),
                     fa25=fa(fn, NE, 25.0) if name != 'hardware' else None, fa168=fa(fn, NEL, 168.0) if name != 'hardware' else None, det=d)
# residual-only
d = []
for r, s in zip(FE, RFE):
    a = resid_fn(None)(s, r['t0']); cand = [x for x in [a, r['hw']] if x is not None]; d.append((min(cand) - r['t0']) if cand else None)
k = sum(x is not None for x in d)
res['residual_only'] = dict(detected=k, n=300, rate=k / 3, ci=wilson(k, 300), delay=float(np.mean([x for x in d if x is not None])),
                            fa25=fa(resid_fn(None), RNE, 25.0), fa168=fa(resid_fn(None), RNL, 168.0), det=d)
# channel-wise on raw channels only (0..11) and residual reconstruction channels only (12..15) of the same TCN-AE
for name, idx in (('channel_raw_only', list(range(12))), ('channel_resid_only', list(range(12, 16)))):
    th_ = np.array([pot_threshold(vc[:, j], 1e-4 / len(idx), 98)[0] if j in idx else np.inf for j in range(C)])
    fn = chan(th_, idx); d = detect(fn); k = sum(x is not None for x in d)
    res[name] = dict(detected=k, n=300, rate=k / 3, ci=wilson(k, 300), delay=float(np.mean([x for x in d if x is not None])),
                     fa25=fa(fn, NE, 25.0), fa168=fa(fn, NEL, 168.0), det=d)
# hybrid: window-level TCN-AE EVT OR residual-based channel EVT (no extra fitting)
def hyb_alarm(e, r, st, count=False):
    a = ((np.nan_to_num(e.sum(1), nan=-1) > pot) | (np.nan_to_num(r, nan=-1) > rth).any(1)).astype(float)
    return count_alarms(a, 0.5, k=3, start=W - 1) if count else first_alarm(a, 0.5, k=3, start=st)
d = []
for r_, s_ in zip(FE, RFE):
    a = hyb_alarm(r_['e'], s_, r_['t0']); cand = [x for x in [a, r_['hw']] if x is not None]; d.append((min(cand) - r_['t0']) if cand else None)
k = sum(x is not None for x in d)
def fa_h(NEs, RNs, hours):
    n = sum(hyb_alarm(e, r_, None, True) for e, r_ in zip(NEs, RNs)); lo_ = stats.chi2.ppf(0.025, 2 * n) / 2 if n > 0 else 0.0; hi_ = stats.chi2.ppf(0.975, 2 * (n + 1)) / 2
    return dict(count=int(n), hours=hours, per_day=n / hours * 24, ci=[lo_ / hours * 24, hi_ / hours * 24])
res['hybrid'] = dict(detected=k, n=300, rate=k / 3, ci=wilson(k, 300), delay=float(np.mean([x for x in d if x is not None])),
                     fa25=fa_h(NE, RNE, 25.0), fa168=fa_h(NEL, RNL, 168.0), det=d)
# which channels trigger false alarms of the channel-wise detector on the 168-h normal set
trig = {}
for e in NEL:
    a = (np.nan_to_num(e, nan=-1) > cth)
    st_ = W - 1
    while True:
        t = first_alarm(a.any(1).astype(float), 0.5, k=3, start=st_)
        if t is None: break
        for j in np.where(a[t])[0]: trig[CHANNELS[j]] = trig.get(CHANNELS[j], 0) + 1
        st_ = t + 60
# validation exceedances per channel at the fitted threshold (how far the threshold extrapolates)
valex = {CHANNELS[j]: int((vc[:, j] > cth[j]).sum()) for j in range(C)}
testex = {CHANNELS[j]: float(np.mean(np.concatenate([e[W-1::5, j] for e in NEL]) > cth[j])) for j in range(C)}
# per-fault for all
for name in res:
    res[name]['by'] = {f: 100 * np.mean([x is not None for x, r in zip(res[name]['det'], FE) if r['f'] == f]) for f in FAULTS}
    res[name]['by_delay'] = {f: (float(np.mean(v)) if (v := [x for x, r in zip(res[name]['det'], FE) if r['f'] == f and x is not None]) else None) for f in FAULTS}
# McNemar (exact) on paired detection outcomes
def mcnemar(a, b):
    A = np.array([x is not None for x in res[a]['det']]); B = np.array([x is not None for x in res[b]['det']])
    b01 = int((~A & B).sum()); b10 = int((A & ~B).sum()); p = stats.binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return dict(only_second=b01, only_first=b10, p=p)
mc = {'window_vs_channel': mcnemar('window', 'channel'), 'static_vs_channel': mcnemar('static', 'channel'),
      'residual_vs_channel': mcnemar('residual_only', 'channel'), 'window_vs_hybrid': mcnemar('window', 'hybrid'), 'residual_vs_hybrid': mcnemar('residual_only', 'hybrid'), 'hardware_vs_window': mcnemar('hardware', 'window')}
# sensor-integrity breakdown
sens = []
for i, r in enumerate(FE):
    if r['f'] != 'sensor': continue
    sens.append(dict(sub=r['info']['sub'], factor=r['info'].get('factor'), pess=r['pess'], load=float(np.mean(r['Xf'][:r['t0'], 2] if r['info']['sub']=='frozen_soc' else r['Xf'][:r['t0'], 2])),
                     channel=res['channel']['det'][i] is not None, window=res['window']['det'][i] is not None, static=res['static']['det'][i] is not None,
                     hybrid=res['hybrid']['det'][i] is not None, residual=res['residual_only']['det'][i] is not None, load_after=float(np.mean(r['Xf'][r['t0']:, 2]))))
# EVT stability: tau vs u (window-level, q=1e-4)
stab = []
for lv in np.arange(95, 99.51, 0.5):
    tau, inf = pot_threshold(vs, 1e-4, lv); stab.append(dict(level=float(lv), tau=tau, gamma=inf['gamma'], n_exceed=inf['n_exceed']))
# example time series for the hybrid detector (window score / tau and max residual score / threshold)
ex = {}
for i, r in enumerate(FE):
    key = None
    if r['f'] == 'overcurrent' and 'oc' not in ex: key = 'oc'
    if r['f'] == 'sensor' and r['info']['sub'] == 'frozen_soc' and res['hybrid']['det'][i] is None and 'miss' not in ex: key = 'miss'
    if r['f'] == 'sensor' and r['info']['sub'] == 'load_bias' and res['hybrid']['det'][i] is not None and 'hit' not in ex: key = 'hit'
    if key:
        e = r['e']; rr = RFE[i]
        ex[key] = dict(f=r['f'], info=r['info'], t0=r['t0'], hw=r['hw'], det=res['hybrid']['det'][i], window=(e.sum(1) / pot).tolist(),
                       resid=np.nanmax(rr / rth, axis=1).tolist(), load=r['Xf'][:, 2].tolist(), soc_ess=r['Xf'][:, 8].tolist(), i_chg=r['Xf'][:, 5].tolist(), p_ess=r['Xf'][:, 4].tolist())
out = dict(thr=dict(static=static, window=pot, window_info=info), channel_fit=cfit, results={k: {kk: vv for kk, vv in v.items() if kk != 'det'} for k, v in res.items()},
           mcnemar=mc, resid_fit=rfit, sensor=sens, fa_trigger=trig, val_exceed=valex, test_exceed_rate=testex, stability=stab, examples=ex, n_val=int(len(vs)), runtime=time.time() - t0)
json.dump(out, open(__import__('os').path.join(__import__('os').environ.get('V2H_OUT', '.'), 'rev_results.json'), 'w'), indent=1, default=float)
for k, v in out['results'].items():
    print(k, v['detected'], [round(x, 1) for x in v['ci']], round(v['delay'], 1), v['fa25'] and (v['fa25']['count'], round(v['fa25']['per_day'], 2)), v['fa168'] and (v['fa168']['count'], round(v['fa168']['per_day'], 2), [round(x, 2) for x in v['fa168']['ci']]), {f: round(x, 1) for f, x in v['by'].items()})
print(mc); print('trig', trig); print('valex', valex); print('testex', {k: round(v*1e6,1) for k,v in testex.items()}); print('runtime', out['runtime'])
