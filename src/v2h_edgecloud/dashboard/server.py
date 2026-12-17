"""Interactive test dashboard: a local web server (standard library only) that runs the package's own code.

    v2h-edgecloud dashboard --port 8050      # then open http://localhost:8050

Endpoints return JSON; the page in ``static/index.html`` draws the results.
"""
import json
import os
import threading
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

import numpy as np

from .. import __version__
from ..params import N, CRIT_KW, EV_MIN, ESS_E, ESS_P, ESS_MIN, ESS_MAX, EV_E, EV_P, ETA, DT, SEASONS
from ..profiles import make_day, plugged
from ..dispatch import run_day, controller, clip_to_limits
from ..network import link_process
from ..telemetry import Bank, episode, inject, hard_trip, FAULTS, EP
from ..failsafe import Supervisor, ModelStore, ModelPackage, EdgeRuntime, NORMAL, SUSPECT, FAILSAFE, RESYNC
from .. import governance as gov
from .. import hybrid

STATIC = os.path.join(os.path.dirname(__file__), 'static')
_cache = {}
_lock = threading.Lock()


def _test_bank():
    with _lock:
        if 'bank' not in _cache:
            _cache['bank'] = Bank(13, 24)
        if 'cal' not in _cache:
            _cache['cal'] = hybrid.load_calibration()
        if 'model' not in _cache:
            try:
                from ..detector import load_pretrained
                _cache['model'] = load_pretrained()
            except ImportError:
                _cache['model'] = None
    return _cache['bank'], _cache['cal'], _cache['model']


def _ds(a, step):
    a = np.asarray(a, float)[::step]
    return [None if not np.isfinite(v) else round(float(v), 5) for v in a]


# ------------------------------------------------------------------ API
def api_info(_):
    _, cal, model = _test_bank()
    return dict(version=__version__, torch=model is not None, faults=FAULTS, seasons=SEASONS,
                window_tau=cal['window_tau'], residual_channels=cal['residual_channels'])


def api_fault(p):
    """Inject one fault into a 30-min test episode and run hardware limits, window EVT, residual EVT and hybrid."""
    bank, cal, model = _test_bank()
    kind = p.get('kind', 'overcurrent'); seed = int(p.get('seed', 1))
    rng = np.random.default_rng(seed)
    X = episode(bank, rng, need_ev=kind in ('overcurrent', 'soc'), need_ess=kind == 'thermal')
    if kind == 'none':
        Xf, t0 = X, None
    else:
        Xf, t0 = inject(X, kind, rng)
    hw = hard_trip(Xf)
    if t0 is not None and hw is not None and hw < t0:
        hw = None
    t1 = time.perf_counter()
    r = hybrid.evaluate(Xf, cal, model, start=t0 or 0)
    ms = (time.perf_counter() - t1) * 1e3
    ch = {'overcurrent': (5, 'Charger current (A)'), 'voltage': (6, 'AC voltage (V)'), 'sensor': (2, 'Load reading (kW)'),
          'soc': (7, 'EV SOC (%)'), 'thermal': (9, 'ESS temperature (°C)'), 'none': (0, 'Grid power (kW)')}[kind]
    rel = lambda a: None if a is None else int(a - (t0 or 0))
    return dict(kind=kind, seed=seed, t0=t0, hardware=rel(hw), window=rel(r['alarm_window']),
                residual=rel(r['alarm_residual']), hybrid=rel(r['alarm_hybrid']), fired=r['fired'],
                have_tcn=r['have_tcn'], score_ms=round(ms, 1), step=5, signal_label=ch[1],
                signal=_ds(Xf[:, ch[0]], 5), window_score=_ds(r['window'], 5), residual_score=_ds(r['residual'], 5))


def api_operation(p):
    """One simulated day: edge, cloud with unmanaged fallback, and cloud with the same local rule."""
    u = float(p.get('unavailability', 0.3)); hold = int(p.get('hold', 5)); md = float(p.get('mean_outage', 30))
    seed = int(p.get('seed', 7)); season = p.get('season', 'summer'); K = int(p.get('k_retries', 3))
    rng = np.random.default_rng(seed)
    day = make_day(rng, season); link = link_process(rng, u, mean_down=md)
    out = {}
    for mode in ('edge', 'cloud', 'cloud_local'):
        r2 = np.random.default_rng(seed + 1)
        out[mode] = _run_trace(day, mode, r2, hold, link)
    sv = Supervisor(k_retries=K); states = [sv.tick(bool(x)) for x in link]
    code = {NORMAL: 0, SUSPECT: 1, FAILSAFE: 2, RESYNC: 3}
    return dict(link=[int(x) for x in link], supervisor=[code[s] for s in states],
                **{m: dict(cost=round(v['cost'], 3), peak=round(v['peak'], 2), fallback_min=v['fb'], imp=_ds(v['imp'], 2))
                   for m, v in out.items()})


def _run_trace(day, mode, rng, hold, link):
    ess, ev = 0.5, 0.60; cost = 0.0; peak = 0.0; held = None; age = 99; fb = 0; imp = []
    from ..params import PRICE, PRICE_OFF, DAILY_DRIVE_KWH, EV_MAX
    for m in range(N):
        if m == day['arr']:
            ev = min(ev, day['ev_arr'])
        plug = plugged(m, day); net = day['load'][m] - day['pv'][m]
        if mode == 'edge':
            p_ess, p_ev = controller(m, net, ess, ev, plug, day)
        else:
            ok = bool(link[m])
            if ok:
                held = controller(m, net, ess, ev, plug, day); age = 0
            else:
                age += 1
            if held is not None and age <= hold:
                p_ess, p_ev = held
            elif mode == 'cloud_local':
                p_ess, p_ev = controller(m, net, ess, ev, plug, day); fb += 1
            else:
                p_ess = 0.0; p_ev = min(EV_P, (EV_MAX - ev) * EV_E / DT / ETA) if plug else 0.0; fb += 1
        if not plug:
            p_ev = 0.0
        p_ess, p_ev = clip_to_limits(p_ess, p_ev, ess, ev)
        ess += (p_ess * ETA if p_ess > 0 else p_ess / ETA) * DT / ESS_E
        ev += (p_ev * ETA if p_ev > 0 else p_ev / ETA) * DT / EV_E
        i = max(net + p_ess + p_ev, 0); imp.append(i); cost += i * PRICE[m] * DT; peak = max(peak, i)
        if m == day['dep'] - 1:
            ev -= DAILY_DRIVE_KWH / EV_E
    cost -= ((ess - 0.5) * ESS_E + (ev - 0.60) * EV_E) * PRICE_OFF / ETA
    return dict(cost=cost, peak=peak, fb=fb, imp=imp)


def api_outage(p):
    """Monte Carlo grid outages with the WAN down: edge (shedding + reserve) versus uncoordinated operation."""
    n = min(int(p.get('n', 300)), 2000); crit = float(p.get('critical_kw', CRIT_KW)); res = float(p.get('reserve', 0.30))
    pp = float(p.get('plug_prob', 0.7)); seed = int(p.get('seed', 11))
    rng = np.random.default_rng(seed); days = [make_day(rng, s) for s in SEASONS for _ in range(10)]
    stats = {'edge': [], 'cloud': []}
    for _ in range(n):
        d = days[rng.integers(len(days))]; start = int(rng.integers(0, N)); dur = int(rng.uniform(2, 12) * 60)
        ess0 = rng.uniform(0.3, 0.9); ev0 = rng.uniform(0.35, 0.85); plug = rng.random() < pp
        for mode in ('edge', 'cloud'):
            ess, ev = ess0, ev0; dark = 0; floor = res if mode == 'edge' else EV_MIN
            for i in range(dur):
                m = (start + i) % N; net = (crit if mode == 'edge' else d['load'][m]) - d['pv'][m]
                aE = max(0, ess - ESS_MIN) * ESS_E * ETA; aV = max(0, ev - floor) * EV_E * ETA if plug else 0
                if net <= 0:
                    ess = min(ESS_MAX, ess + min(-net, ESS_P) * ETA * DT / ESS_E)
                else:
                    e = net * DT
                    if net <= ESS_P + (EV_P if plug else 0) and e <= aE + aV:
                        fe = min(e, aE, ESS_P * DT); ess -= fe / ETA / ESS_E
                        if e - fe > 0:
                            ev -= (e - fe) / ETA / EV_E
                    else:
                        dark += 1
            stats[mode].append((dur, dark == 0, ev if plug else None))
    bins = [(2, 4), (4, 6), (6, 8), (8, 10), (10, 12.01)]
    res_out = {}
    for mode, v in stats.items():
        evs = [x[2] for x in v if x[2] is not None]
        res_out[mode] = dict(full=round(100 * np.mean([x[1] for x in v]), 1),
                             ev_below_30=round(100 * np.mean([e < 0.3 - 1e-6 for e in evs]), 1) if evs else None,
                             bins=[round(100 * np.mean([x[1] for x in v if a * 60 <= x[0] < b * 60]), 1) for a, b in bins])
    return dict(n=n, bins=['2–4', '4–6', '6–8', '8–10', '10–12'], **res_out)


def api_governance(p):
    n = min(int(p.get('n', 2000)), 12000); frac = float(p.get('violations', 0.2))
    r = gov.evaluate(gov.workload(n=n, frac_violation=frac))
    keep = ('n', 'n_violation', 'false_permits', 'permit', 'deny', 'escalate', 'denied_by_type', 'evidence_bytes', 'ledger_ok')
    return {k: r[k] for k in keep}


def api_selftest(_):
    """Quick functional checks of the edge runtime, shown as pass/fail in the dashboard."""
    checks = []

    def check(name, fn):
        t = time.perf_counter()
        try:
            ok, detail = fn()
        except Exception as e:  # pragma: no cover - reported to the page
            ok, detail = False, repr(e)
        checks.append(dict(name=name, ok=bool(ok), detail=detail, ms=round((time.perf_counter() - t) * 1e3, 1)))

    def interlock():
        a = clip_to_limits(-50, -50, ESS_MIN, EV_MIN); b = clip_to_limits(50, 50, 0.5, 0.5)
        return a == (0.0, 0.0) and b[0] <= ESS_P and b[1] <= EV_P, f"at SOC limits: ({abs(a[0])}, {abs(a[1])}) kW; capped: ({b[0]:.1f}, {b[1]:.1f}) kW"

    def supervisor():
        sv = Supervisor(k_retries=2); seq = [sv.tick(h) for h in [True, False, False, False, False, True, True]]
        return seq == [NORMAL, SUSPECT, SUSPECT, FAILSAFE, FAILSAFE, RESYNC, NORMAL], ' → '.join(seq)

    def ota():
        key = b'k'; v1 = ModelPackage('v1', b'w1', ModelStore.sign(key, 'v1', b'w1')); st = ModelStore(key, v1)
        bad = ModelPackage('v2', b'tampered', ModelStore.sign(key, 'v2', b'w2'))
        good = ModelPackage('v2', b'w2', ModelStore.sign(key, 'v2', b'w2'))
        ok = (not st.install(bad)) and st.install(good) and st.rollback() and st.active.version == 'v1'
        return ok, 'tampered package rejected; valid package installed and rolled back'

    def island():
        d = make_day(np.random.default_rng(0), 'winter'); o = EdgeRuntime().step(18 * 60, d, 3.0, 0.0, ESS_MIN, 0.29, True, grid_ok=False)
        return o['islanded'] and o['p_ev'] == 0.0, f"islanded={o['islanded']}, EV power at 29% SOC = {o['p_ev']} kW"

    def detector():
        r = api_fault({'kind': 'overcurrent', 'seed': 3})
        return r['hybrid'] is not None, f"overcurrent alarm after {r['hybrid']} s (TCN-AE loaded: {r['have_tcn']})"

    def governance():
        r = api_governance({'n': 1000}); return r['false_permits'] == 0 and r['ledger_ok'], \
            f"{r['deny']} denied, {r['escalate']} escalated, {r['permit']} permitted; ledger verified"

    for name, fn in [('Hard interlock', interlock), ('Heartbeat supervisor', supervisor), ('Signed OTA and rollback', ota),
                     ('Islanded EV reserve', island), ('Hybrid detector', detector), ('Governance gateway', governance)]:
        check(name, fn)
    return dict(passed=sum(c['ok'] for c in checks), total=len(checks), checks=checks)


ROUTES = {'/api/info': api_info, '/api/fault': api_fault, '/api/operation': api_operation, '/api/outage': api_outage,
          '/api/governance': api_governance, '/api/selftest': api_selftest}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(data)))
        self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ('/', '/index.html'):
            with open(os.path.join(STATIC, 'index.html'), 'rb') as f:
                return self._send(200, f.read(), 'text/html; charset=utf-8')
        if path in ROUTES:
            return self._send(200, ROUTES[path]({}))
        self._send(404, {'error': 'not found'})

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ROUTES:
            return self._send(404, {'error': 'not found'})
        n = int(self.headers.get('Content-Length', 0) or 0)
        try:
            params = json.loads(self.rfile.read(n) or b'{}')
            self._send(200, ROUTES[path](params))
        except Exception as e:
            self._send(400, {'error': str(e)})


def serve(host='127.0.0.1', port=8050, open_browser=False):
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f'http://{host}:{httpd.server_address[1]}'
    print(f'v2h-edgecloud dashboard {__version__}: {url}  (Ctrl+C to stop)')
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return httpd
