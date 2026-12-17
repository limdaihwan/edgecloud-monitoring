"""Command-line entry point: ``v2h-edgecloud <command> [--out DIR] [--quick]``."""
import argparse
import json
import os
import sys


def _dump(obj, out, name):
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, name)
    with open(p, 'w') as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(f'-> {p}')
    return p


def cmd_energy(a):
    from .energy_experiments import run_all
    r = run_all(reps=2 if a.quick else 10, n_outages=200 if a.quick else 1000)
    um = r['unmanaged']; d30 = r['disc'][0.3]
    print(f"unmanaged cost {um[0]:.2f} US$/day | edge {d30['edge_cost']:.2f} | cloud-only @30% WAN "
          f"unavailability {d30['cloud_cost']:.2f} ({(d30['cloud_cost'] / d30['edge_cost'] - 1) * 100:+.0f}%)")
    o = r['outage']
    print(f"grid outages: critical-load coverage edge {o['edge']['full'] * 100:.1f}% vs cloud-only "
          f"{o['cloud']['full'] * 100:.1f}%")
    _dump(r, a.out, 'results.json')


def cmd_faults(a):
    from .fault_experiments import run
    from .detector import DEFAULT_WEIGHTS
    w = None if a.retrain else DEFAULT_WEIGHTS
    r = run(weights=w, epochs=a.epochs, n_fault=20 if a.quick else 60, n_normal=20 if a.quick else 50)
    for c, v in r['overall'].items():
        print(f"{c:8s} detected {v['rate']:.1f}%  mean isolation {v['iso'] if v['iso'] is None else round(v['iso'], 1)} s")
    print(f"false alarms/day: static {r['fa_day']['static']:.1f}, EVT/POT {r['fa_day']['pot']:.1f}")
    _dump(r, a.out, 'fault_results.json')


def cmd_governance(a):
    from .governance import evaluate, workload
    r = evaluate(workload(n=2000 if a.quick else 12000))
    print(f"requests {r['n']}: permit {r['permit']}, deny {r['deny']}, escalate {r['escalate']}, "
          f"false permits {r['false_permits']}, evidence {r['evidence_bytes']['mean']:.1f} B, ledger ok {r['ledger_ok']}")
    _dump(r, a.out, 'governance_results.json')


def cmd_scheduler(a):
    from .scheduler import run, cloud_success_curve
    r = run(n=200 if a.quick else 1000)
    for k, v in r.items():
        print(f"{k:22s} R {v['R']:.3f}  compl {v['compl']:.1f}%  w=3 {v['compl_w3']:.1f}%  "
              f"h<E_res {v['hours_below']:.2f}  J {v['J']:.3f}")
    _dump(dict(table=r, cloud_success=cloud_success_curve()), a.out, 'scheduler_results.json')


def cmd_extensions(a):
    from .extensions import detection_study, hold_time_study
    r = detection_study()
    for k in ('static', 'pot_q1e-4_u98', 'channelwise', 'window_or_channel'):
        v = r[k]; print(f"{k:18s} detected {v['rate']:.1f}%  alert {v['delay']:.0f} s  false alarms/day {v['fa_day']:.1f}")
    r['hold_time'] = hold_time_study(reps=2 if a.quick else 10)
    _dump(r, a.out, 'extension_results.json')


def cmd_revision(a):
    """Appl. Sci. revision analyses: 168-h false alarms, CIs, McNemar, residual/hybrid detectors, sensor breakdown,
    policy-matched cloud baselines and grid-outage decomposition."""
    import os, runpy
    os.makedirs(a.out, exist_ok=True); os.environ['V2H_OUT'] = a.out
    runpy.run_module('v2h_edgecloud.revision.operation_fairness', run_name='__main__')
    runpy.run_module('v2h_edgecloud.revision.detection_revision', run_name='__main__')


def cmd_dashboard(a):
    from .dashboard import serve
    serve(host=a.host, port=a.port, open_browser=a.open)


def cmd_demo(a):
    import numpy as np
    from .profiles import make_day, plugged
    from .failsafe import EdgeRuntime
    rng = np.random.default_rng(1); d = make_day(rng, 'summer'); rt = EdgeRuntime()
    ess, ev = 0.6, 0.7
    for m in range(17 * 60, 17 * 60 + 40):
        hb = not (17 * 60 + 5 <= m < 17 * 60 + 20)          # WAN down 17:05-17:20
        grid = not (17 * 60 + 25 <= m < 17 * 60 + 35)        # grid down 17:25-17:35
        alarms = ('thermal',) if m == 17 * 60 + 38 else ()
        o = rt.step(m, d, d['load'][m], d['pv'][m], ess, ev, plugged(m, d), hb, grid, alarms)
        print(f"{m // 60:02d}:{m % 60:02d} {o['mode']:8s} {'ISLAND' if o['islanded'] else 'grid  '} "
              f"ess {o['p_ess']:+.2f} kW ev {o['p_ev']:+.2f} kW {','.join(o['actions'])}")
    print('transitions:', rt.supervisor.log)


def main(argv=None):
    p = argparse.ArgumentParser(prog='v2h-edgecloud', description='Edge-cloud V2H framework experiments')
    sub = p.add_subparsers(dest='cmd', required=True)
    for name, fn in [('energy', cmd_energy), ('faults', cmd_faults), ('governance', cmd_governance),
                     ('scheduler', cmd_scheduler), ('extensions', cmd_extensions), ('revision', cmd_revision), ('demo', cmd_demo), ('all', None)]:
        s = sub.add_parser(name); s.add_argument('--out', default='out'); s.add_argument('--quick', action='store_true')
        if name in ('faults', 'all'):
            s.add_argument('--retrain', action='store_true', help='train the TCN-AE instead of loading weights')
            s.add_argument('--epochs', type=int, default=50)
        s.set_defaults(fn=fn)
    d = sub.add_parser('dashboard', help='interactive test dashboard (local web server)')
    d.add_argument('--host', default='127.0.0.1'); d.add_argument('--port', type=int, default=8050)
    d.add_argument('--open', action='store_true', help='open the browser'); d.set_defaults(fn=cmd_dashboard)
    a = p.parse_args(argv)
    if a.cmd == 'all':
        for f in (cmd_energy, cmd_governance, cmd_scheduler, cmd_faults, cmd_extensions):
            f(a)
    else:
        a.fn(a)


if __name__ == '__main__':
    sys.exit(main())
