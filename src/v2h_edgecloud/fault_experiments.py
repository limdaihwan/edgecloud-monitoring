"""V2H fault-injection and ablation study (paper, Table 4).

Four configurations: (1) cloud-only, (2) edge without anomaly detection (hardware limits only),
(3) edge with a static threshold, (4) proposed edge controller (TCN-AE + EVT/POT + fail-safe).
With the bundled weights and the default seed, ``run()`` reproduces ``fault_results.json``.
"""
import time
import numpy as np
import torch
from .params import EDGE_ACT_S, CLOUD_RTT_S
from .telemetry import Bank, episode, feats, inject, hard_trip, RES_LO, RES_HI, FAULTS, EP
from .detector import TCNAE, windows, score_series, train, DEFAULT_WEIGHTS, W
from .evt import pot_threshold, static_threshold, first_alarm, count_alarms
from .network import link_seq_seconds, next_up

SEED = 2026
CONFIGS = ['cloud0', 'cloud30', 'noad', 'static', 'pot']


def run(weights=DEFAULT_WEIGHTS, epochs=50, n_train=240, n_val=120, n_normal=50, n_fault=60, log=print):
    t_start = time.time()
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED); torch.manual_seed(SEED)
    train_bank, val_bank, test_bank = Bank(11, 40), Bank(12, 40), Bank(13, 24)
    Xtr = [episode(train_bank, rng) for _ in range(n_train)]
    Xva = [episode(val_bank, rng) for _ in range(n_val)]
    allX = np.concatenate(Xtr); lo, hi = allX.min(0), allX.max(0)
    lo = np.concatenate([lo, RES_LO]); hi = np.concatenate([hi, RES_HI])

    def norm(X):
        return (feats(X) - lo) / (hi - lo + 1e-9)
    tr_w = np.concatenate([windows(norm(X), 5) for X in Xtr]).astype(np.float32)
    model = TCNAE()
    if weights:
        model.load_state_dict(torch.load(weights, map_location='cpu')); model.eval()
        log(f'loaded weights: {weights}')
    else:
        log(f'training TCN-AE for {epochs} epochs on {len(tr_w)} windows ...')
        train(model, tr_w, epochs=epochs, log=log)
    vs = np.concatenate([score_series(model, norm(X))[W - 1::5] for X in Xva])
    static = static_threshold(vs)
    pot, info = pot_threshold(vs, q=1e-4, level=98)
    log(f'thresholds: static {static:.3f}, EVT/POT {pot:.3f} (gamma {info["gamma"]:.3f})')

    Xno = [episode(test_bank, rng) for _ in range(n_normal)]
    fa = {'static': 0, 'pot': 0}
    for X in Xno:
        s = score_series(model, norm(X))
        fa['static'] += count_alarms(s, static, start=W - 1)
        fa['pot'] += count_alarms(s, pot, start=W - 1)
    hours = len(Xno) * EP / 3600
    fa_day = {k: v / hours * 24 for k, v in fa.items()}

    per = {f: {c: [] for c in CONFIGS} for f in FAULTS}
    for f in FAULTS:
        log(f'fault scenario: {f}')
        for _ in range(n_fault):
            X = episode(test_bank, rng, need_ev=f in ('overcurrent', 'soc'), need_ess=f == 'thermal')
            Xf, t0 = inject(X, f, rng)
            hw = hard_trip(Xf); hw = hw if (hw is not None and hw >= t0) else None
            s = score_series(model, norm(Xf))
            a_st = first_alarm(s, static, start=t0); a_pot = first_alarm(s, pot, start=t0)

            def rec(det, iso):
                return dict(det=None if det is None else det - t0, iso=None if iso is None else iso - t0)

            def comb(alarm, act):
                cand_d = [x for x in [alarm, hw] if x is not None]
                det = min(cand_d) if cand_d else None
                cand_i = [x for x in [None if alarm is None else alarm + act, None if hw is None else hw + 0.1]
                          if x is not None]
                return det, (min(cand_i) if cand_i else None)
            per[f]['noad'].append(rec(*comb(None, 0)))
            per[f]['static'].append(rec(*comb(a_st, EDGE_ACT_S)))
            per[f]['pot'].append(rec(*comb(a_pot, EDGE_ACT_S)))
            for u_, key in [(0.0, 'cloud0'), (0.3, 'cloud30')]:
                up = link_seq_seconds(rng, u_)
                if a_pot is None:
                    ca = None
                else:
                    ca = next_up(up, a_pot) + CLOUD_RTT_S / 2
                    ca = (next_up(up, ca) + CLOUD_RTT_S / 2) if not up[min(int(ca), len(up) - 1)] else ca + CLOUD_RTT_S / 2
                d_, i_ = comb(None if ca is None else ca - CLOUD_RTT_S / 2, 0)
                if ca is not None:
                    i_ = min([x for x in [ca, None if hw is None else hw + 0.1] if x is not None])
                per[f][key].append(rec(d_, i_))

    def summ(lst):
        det = [x['det'] for x in lst if x['det'] is not None and x['det'] <= EP]
        iso = [x['iso'] for x in lst if x['iso'] is not None]
        return dict(rate=len(det) / len(lst) * 100, det=float(np.mean(det)) if det else None,
                    det_med=float(np.median(det)) if det else None, iso=float(np.mean(iso)) if iso else None,
                    iso_p95=float(np.percentile(iso, 95)) if iso else None)
    return dict(thr_static=float(static), thr_pot=float(pot), evt=info,
                nparam=int(sum(p.numel() for p in model.parameters())),
                fa_day=fa_day, overall={c: summ(sum([per[f][c] for f in FAULTS], [])) for c in CONFIGS},
                by_fault={f: {c: summ(v) for c, v in d.items()} for f, d in per.items()},
                hours_normal=hours, runtime_s=time.time() - t_start)
