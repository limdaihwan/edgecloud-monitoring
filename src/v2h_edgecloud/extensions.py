"""Journal-version extensions: EVT sensitivity, consecutive-window count, channel-wise EVT/POT scoring
(Appl. Sci. version, Tables 6-8 and Figures 3-4) and the cloud set-point hold-time analysis (Figure 4b).
Uses the same seeds and random streams as fault_experiments.run(), so the window-level results match it."""
import time
import numpy as np
import torch
from .telemetry import Bank, episode, feats, inject, hard_trip, RES_LO, RES_HI, FAULTS, EP
from .detector import TCNAE, windows, DEFAULT_WEIGHTS, W
from .evt import pot_threshold, static_threshold, first_alarm, count_alarms
from .network import link_seq_seconds, link_process
from .fault_experiments import SEED
from .profiles import make_days
from .dispatch import run_day


def chan_err(model, Xn, w=W, batch=2048):
    """Per-channel squared reconstruction error of every window (Eq. 3); NaN before W-1."""
    wins = torch.tensor(windows(Xn, w=w).copy(), dtype=torch.float32); out = []
    with torch.no_grad():
        for b in range(0, len(wins), batch):
            xb = wins[b:b + batch]; out.append(((model(xb) - xb) ** 2).sum(1).numpy())
    e = np.full((len(Xn), Xn.shape[1]), np.nan); e[w - 1:] = np.concatenate(out); return e


def detection_study(weights=DEFAULT_WEIGHTS, log=print):
    t0 = time.time()
    torch.set_num_threads(4)


    rng = np.random.default_rng(SEED); torch.manual_seed(SEED)
    trb, vab, teb = Bank(11,40), Bank(12,40), Bank(13,24)
    Xtr=[episode(trb,rng) for _ in range(240)]; Xva=[episode(vab,rng) for _ in range(120)]
    allX=np.concatenate(Xtr); lo,hi=allX.min(0),allX.max(0); lo=np.concatenate([lo,RES_LO]); hi=np.concatenate([hi,RES_HI])
    norm=lambda X:(feats(X)-lo)/(hi-lo+1e-9)
    _=np.concatenate([windows(norm(X),5) for X in Xtr])  # keep identical memory/no rng use
    model=TCNAE(); model.load_state_dict(torch.load(weights,map_location='cpu')); model.eval()
    VE=[chan_err(model,norm(X)) for X in Xva]
    vs=np.concatenate([e.sum(1)[W-1::5] for e in VE]); vc=np.concatenate([e[W-1::5] for e in VE])
    Xno=[episode(teb,rng) for _ in range(50)]; NE=[chan_err(model,norm(X)) for X in Xno]
    FE=[]  # fault episodes
    for f in FAULTS:
        for _ in range(60):
            X=episode(teb,rng,need_ev=f in('overcurrent','soc'),need_ess=f=='thermal'); Xf,t0f=inject(X,f,rng)
            hw=hard_trip(Xf); hw=hw if (hw is not None and hw>=t0f) else None
            FE.append(dict(f=f,t0=t0f,hw=hw,e=chan_err(model,norm(Xf))))
            for u_ in (0.0,0.3): link_seq_seconds(rng,u_)   # consume rng exactly like run()
    hours=len(Xno)*EP/3600
    static=static_threshold(vs); pot,info=pot_threshold(vs,1e-4,98)
    log(f'thresholds: static {static:.3f}, EVT/POT {pot:.3f}')

    def evaluate(alarm_fn):
        fa=sum(alarm_fn(e,None,count=True) for e in NE)/hours*24
        det=[];by={f:[] for f in FAULTS}
        for r in FE:
            a=alarm_fn(r['e'],r['t0']); cand=[x for x in [a,r['hw']] if x is not None]; d=(min(cand)-r['t0']) if cand else None
            by[r['f']].append(d); det.append(d)
        rate=lambda L:100*np.mean([x is not None for x in L]); md=lambda L:float(np.mean([x for x in L if x is not None])) if any(x is not None for x in L) else None
        return dict(rate=rate(det),delay=md(det),fa_day=fa,by={f:dict(rate=rate(v),delay=md(v)) for f,v in by.items()})

    def window_alarm(thr,k=3):
        def fn(e,t0,count=False):
            s=e.sum(1)
            return count_alarms(s,thr,k=k,start=W-1) if count else first_alarm(s,thr,k=k,start=t0)
        return fn
    out={}
    out['static']=evaluate(window_alarm(static)); out['pot_q1e-4_u98']=evaluate(window_alarm(pot))
    sens=[]
    for lvl in (95,98,99):
        for q in (1e-3,1e-4,1e-5):
            th,inf=pot_threshold(vs,q,lvl); r=evaluate(window_alarm(th)); sens.append(dict(level=lvl,q=q,tau=th,gamma=inf['gamma'],rate=r['rate'],delay=r['delay'],fa_day=r['fa_day']))
    out['sensitivity']=sens
    for k in (1,3,5):
        r=evaluate(window_alarm(pot,k)); out[f'k{k}']=dict(rate=r['rate'],delay=r['delay'],fa_day=r['fa_day'])
    # channel-wise POT with Bonferroni q/C
    C=vc.shape[1]
    cth=np.array([pot_threshold(vc[:,j],1e-4/C,98)[0] for j in range(C)])
    def chan_alarm(e,t0,count=False,k=3):
        a=(np.nan_to_num(e,nan=-1)>cth).any(1).astype(float)  # any channel over its own threshold
        s=np.where(a>0,1.0,0.0)
        return count_alarms(s,0.5,k=k,start=W-1) if count else first_alarm(s,0.5,k=k,start=t0)
    out['channelwise']=evaluate(chan_alarm)
    def combo(e,t0,count=False):
        s=e.sum(1); a=((np.nan_to_num(s,nan=-1)>pot)|(np.nan_to_num(e,nan=-1)>cth).any(1)).astype(float)
        return count_alarms(a,0.5,k=3,start=W-1) if count else first_alarm(a,0.5,k=3,start=t0)
    out['window_or_channel']=evaluate(combo)
    out['channel_thresholds']=cth.tolist(); out['runtime_s']=time.time()-t0
    return out


def hold_time_study(unavails=(0.1, 0.3), holds=(1, 5, 15, 30, 60), reps=10):
    """Daily cost of cloud-only control versus the set-point hold time before device fallback."""
    days = make_days(); out = {'edge': float(np.mean([run_day(d, 'edge', 0, None)['cost'] for d in days]))}
    for u in unavails:
        for hold in holds:
            rng = np.random.default_rng(300 + int(u * 100)); c = []; fb = []
            for _ in range(reps):
                for d in days:
                    o = run_day(d, 'cloud', 0.0, rng, timeout=hold, link=link_process(rng, u))
                    c.append(o['cost']); fb.append(o['fb'])
            out[f'{u}_{hold}'] = dict(cost=float(np.mean(c)), fb=float(np.mean(fb)))
    return out
