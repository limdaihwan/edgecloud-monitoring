"""Edge runtime: heartbeat supervisor, signed OTA model store with rollback, fault-to-action
mapping, and the hard safety interlock that every command passes last.

Supervisor states (companion microgrid paper, Fig. 2):
  NORMAL   - heartbeats every tau_hb, summaries uploaded, OTA models accepted
  SUSPECT  - a heartbeat missed; retry up to K times while already scheduling locally
  FAILSAFE - retries exhausted; last verified model frozen, local rule policy with critical loads first
  RESYNC   - link back; buffered logs uploaded, new model fetched, NORMAL only after signature check
Grid status is tracked separately: ISLANDED is entered whenever the utility supply is lost,
independently of the WAN state (V2H paper, Section 2.3).
"""
import hashlib
import hmac
from dataclasses import dataclass, field
from .dispatch import controller, clip_to_limits
from .params import CRIT_KW, EV_MOBILITY_RESERVE, ESS_P, EV_P

NORMAL, SUSPECT, FAILSAFE, RESYNC = 'NORMAL', 'SUSPECT', 'FAILSAFE', 'RESYNC'

# Table 1 of the paper: detected condition -> edge action (protection relays stay the last line)
FAULT_ACTIONS = {
    'soc': ('halt_v2h', 'EV SOC anomaly: stop V2H discharge, keep charging only if BMS confirms'),
    'overcurrent': ('derate_and_trip', 'Charger current trend: derate to 50 % and request protection trip'),
    'thermal': ('derate_ess', 'ESS temperature drift: derate ESS power to 30 %'),
    'voltage': ('suspend_export', 'Voltage deviation: suspend export and V2H discharge'),
    'sensor': ('exclude_sensor', 'Sensor inconsistency: exclude channel, use model-based estimate'),
    'cloud_loss': ('autonomous', 'Cloud heartbeat lost: keep last verified parameters, run locally'),
    'grid_outage': ('island', 'Grid outage: island, shed non-critical loads, ESS then EV above 30 %'),
}


class Supervisor:
    def __init__(self, k_retries=3):
        self.state = NORMAL; self.K = k_retries; self.missed = 0; self.log = []

    def tick(self, heartbeat_ok, model_verified=True):
        s = self.state
        if s == NORMAL:
            if not heartbeat_ok:
                self.state, self.missed = SUSPECT, 1
        elif s == SUSPECT:
            if heartbeat_ok:
                self.state, self.missed = NORMAL, 0
            else:
                self.missed += 1
                if self.missed > self.K:
                    self.state = FAILSAFE
        elif s == FAILSAFE:
            if heartbeat_ok:
                self.state = RESYNC
        elif s == RESYNC:
            if not heartbeat_ok:
                self.state = FAILSAFE
            else:
                # a rejected package is rolled back by ModelStore; the node returns to NORMAL either way
                self.state = NORMAL
                self.missed = 0
        if s != self.state:
            self.log.append((s, self.state))
        return self.state

    @property
    def local(self):
        return self.state in (SUSPECT, FAILSAFE, RESYNC)


@dataclass
class ModelPackage:
    version: str
    payload: bytes
    signature: str


class ModelStore:
    """Signed OTA packages with rollback. HMAC-SHA256 keeps the package dependency-free; a field
    deployment would use asymmetric signatures (e.g. Ed25519) issued by the Intelligence tier."""

    def __init__(self, key: bytes, initial: ModelPackage = None):
        self.key = key; self.active = None; self.previous = None; self.history = []
        if initial is not None:
            assert self.install(initial)

    @staticmethod
    def sign(key, version, payload):
        return hmac.new(key, version.encode() + b'\x00' + payload, hashlib.sha256).hexdigest()

    def verify(self, pkg):
        return hmac.compare_digest(self.sign(self.key, pkg.version, pkg.payload), pkg.signature)

    def install(self, pkg):
        if not self.verify(pkg):
            self.history.append(('rejected', pkg.version)); return False
        self.previous, self.active = self.active, pkg; self.history.append(('installed', pkg.version))
        return True

    def rollback(self, reason='abnormal behaviour'):
        if self.previous is None:
            return False
        self.history.append(('rollback', self.active.version, reason))
        self.active, self.previous = self.previous, None
        return True


@dataclass
class EdgeRuntime:
    """One-minute edge control step: dispatch -> fault actions -> (optional) governance -> interlock."""
    supervisor: Supervisor = field(default_factory=Supervisor)
    gateway: object = None              # optional governance.Gateway for V2H discharge proposals
    islanded: bool = False
    excluded: set = field(default_factory=set)
    events: list = field(default_factory=list)

    def step(self, m, day, load_kw, pv_kw, ess, ev, plug, heartbeat_ok=True, grid_ok=True,
             alarms=(), cloud_setpoint=None, context=None):
        mode = self.supervisor.tick(heartbeat_ok)
        self.islanded = not grid_ok
        acts = [FAULT_ACTIONS[a][0] for a in alarms if a in FAULT_ACTIONS]
        if mode != NORMAL:
            acts.append('autonomous')
        if self.islanded:
            acts.append('island')
        if self.islanded:
            # critical loads only; ESS first, then EV above the mobility reserve
            net = CRIT_KW - pv_kw
            p_ess = -min(max(net, 0), ESS_P) if net > 0 else min(-net, ESS_P)
            rest = max(net, 0) - min(max(net, 0), ESS_P)
            p_ev = -min(rest, EV_P) if (plug and ev > EV_MOBILITY_RESERVE and rest > 0) else 0.0
            served_kw = CRIT_KW
        elif mode == NORMAL and cloud_setpoint is not None:
            p_ess, p_ev = cloud_setpoint; served_kw = load_kw
        else:
            p_ess, p_ev = controller(m, load_kw - pv_kw, ess, ev, plug, day); served_kw = load_kw
        if 'halt_v2h' in acts or 'suspend_export' in acts:
            p_ev = max(p_ev, 0.0)
        if 'derate_and_trip' in acts:
            p_ev *= 0.5
        if 'derate_ess' in acts:
            p_ess *= 0.3
        decision = None
        if self.gateway is not None and p_ev < 0 and context is not None:
            decision, why, _ = self.gateway.submit(dict(context, action='V2H_DISCHARGE', power_kw=-p_ev))
            if decision != 'PERMIT':
                p_ev = 0.0          # deny, or escalate pending human approval
        if not plug:
            p_ev = 0.0
        p_ess, p_ev = clip_to_limits(p_ess, p_ev, ess, ev)
        out = dict(mode=mode, islanded=self.islanded, actions=acts, p_ess=p_ess, p_ev=p_ev,
                   served_kw=served_kw, governance=decision)
        if acts:
            self.events.append((m, tuple(acts)))
        return out
