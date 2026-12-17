"""Minimal use of the edge runtime, the governance gateway and the scheduler."""
import numpy as np
from v2h_edgecloud.profiles import make_day, plugged
from v2h_edgecloud.failsafe import EdgeRuntime
from v2h_edgecloud.governance import Gateway, workload
from v2h_edgecloud import scheduler

rng = np.random.default_rng(0)
day = make_day(rng, 'winter')
rt = EdgeRuntime()
m = 18 * 60
print(rt.step(m, day, day['load'][m], day['pv'][m], ess=0.7, ev=0.65, plug=plugged(m, day),
              heartbeat_ok=False, grid_ok=False))

gw = Gateway()
req = workload(n=5)[0]
print(gw.submit(req)[:2])

sc = scheduler.scenario(rng)
print({k: round(v, 3) for k, v in scheduler.simulate(sc, 'proposed').items() if k != 'trace'})
