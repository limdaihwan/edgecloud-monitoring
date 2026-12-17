import json
import numpy as np
import pytest
from v2h_edgecloud import params, governance as g, scheduler as s
from v2h_edgecloud.dispatch import clip_to_limits, run_day
from v2h_edgecloud.profiles import make_days
from v2h_edgecloud.failsafe import Supervisor, ModelStore, ModelPackage, EdgeRuntime, NORMAL, SUSPECT, FAILSAFE, RESYNC
from v2h_edgecloud.evt import pot_threshold, first_alarm


def test_interlock_respects_soc_limits():
    p_ess, p_ev = clip_to_limits(-50, -50, params.ESS_MIN, params.EV_MIN)
    assert p_ess == 0 and p_ev == 0
    p_ess, p_ev = clip_to_limits(50, 50, 0.5, 0.5)
    assert p_ess <= params.ESS_P and p_ev <= params.EV_P


def test_edge_day_meets_departure_soc():
    d = make_days(per_season=1)[0]
    r = run_day(d, 'edge', 0, None)
    assert r['dep_ok'] >= 0.99


def test_supervisor_transitions():
    sv = Supervisor(k_retries=2)
    seq = [True, False, False, False, False, True, True]
    states = [sv.tick(h) for h in seq]
    assert states == [NORMAL, SUSPECT, SUSPECT, FAILSAFE, FAILSAFE, RESYNC, NORMAL]


def test_ota_rejects_tampered_and_rolls_back():
    key = b'k'
    v1 = ModelPackage('v1', b'w1', ModelStore.sign(key, 'v1', b'w1'))
    st = ModelStore(key, v1)
    bad = ModelPackage('v2', b'w2-tampered', ModelStore.sign(key, 'v2', b'w2'))
    assert not st.install(bad) and st.active.version == 'v1'
    v2 = ModelPackage('v2', b'w2', ModelStore.sign(key, 'v2', b'w2'))
    assert st.install(v2) and st.rollback() and st.active.version == 'v1'


def test_islanded_runtime_keeps_ev_reserve():
    d = make_days(per_season=1)[0]; rt = EdgeRuntime()
    o = rt.step(18 * 60, d, 3.0, 0.0, params.ESS_MIN, 0.29, True, grid_ok=False)
    assert o['islanded'] and o['p_ev'] == 0.0


def test_gateway_denies_every_injected_violation():
    r = g.evaluate(g.workload(n=2000))
    assert r['false_permits'] == 0 and r['deny'] == r['n_violation'] == 400
    assert r['baselines']['B3 three-way gate + central DB']['valid_denied'] == 0
    assert r['ledger_ok']


def test_ledger_detects_tampering():
    led = g.HashChainLedger()
    for i in range(5):
        led.append({'i': i})
    led.blocks[2]['record']['i'] = 99
    assert led.verify() == (False, 2)


def test_scheduler_reserve_rule_reduces_low_ess_time():
    rng = np.random.default_rng(0); scs = [s.scenario(rng) for _ in range(30)]
    edf = np.mean([s.simulate(x, 'edf')['hours_below'] for x in scs])
    prop = np.mean([s.simulate(x, 'proposed')['hours_below'] for x in scs])
    assert prop < edf


def test_pot_threshold_above_level():
    x = np.random.default_rng(1).exponential(1, 50000)
    tau, info = pot_threshold(x, q=1e-4)
    assert tau > info['u'] and 7 < tau < 12        # exp(1) quantile at 1-1e-4 is ~9.2
    assert first_alarm(np.r_[np.zeros(10), np.ones(5) * 20], tau, k=3) == 12
