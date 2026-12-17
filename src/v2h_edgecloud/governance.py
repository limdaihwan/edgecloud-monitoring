"""Agent Governance Gateway for AI-agent V2H actions (Permit / Deny / Escalate) and compact
hash-based evidence records, following the companion ICONI 2026 Fabric-agent paper.

The gateway separates reasoning authority (agents propose) from execution authority (only permitted,
or human-approved escalated, proposals reach the V2H controller). Rules are deterministic, so the
injected-violation study verifies rule implementation, not detection of unknown attacks.

``HashChainLedger`` is a local append-only, hash-chained stand-in for the Hyperledger Fabric
evidence channel. It is tamper-evident for a single operator only; multi-party endorsement, MSP
identities and Private Data Collections need a deployed Fabric network and are not modelled here.
"""
import hashlib
import json
from dataclasses import dataclass, field, asdict
import numpy as np

POLICY_VERSION = 'V2H-P-2026.1'
SEED = 20260904
ACTIONS = ['CHARGE', 'V2H_DISCHARGE', 'SHIFT_LOAD', 'LIMIT_POWER']
DOMAINS = {  # agent domain -> allowed action types
    'charging': ['CHARGE'],
    'v2h': ['V2H_DISCHARGE'],
    'home_energy': ['SHIFT_LOAD'],
    'battery_protection': ['LIMIT_POWER'],
    'grid_response': ['V2H_DISCHARGE', 'LIMIT_POWER'],
}
VIOLATIONS = ['invalid_agent', 'unregistered_model', 'unauthorized_scope', 'soc_violation', 'stale_context']


@dataclass
class Policy:
    version: str = POLICY_VERSION
    freshness_s: float = 60.0           # maximum context age
    soc_min: float = 0.40               # owner's minimum mobility SOC (fraction)
    risk_departure_h: float = 2.0       # valid discharge is high-risk below this departure window
    risk_margin_pp: float = 15.0        # ... or below this projected SOC margin (percentage points)
    risk_load_kw: float = 6.5           # ... or above this household load
    ev_kwh: float = 64.0


@dataclass
class Registry:
    """Enrolled agents, approved model versions and per-agent delegation scope."""
    agents: dict = field(default_factory=dict)        # agent_id -> domain
    models: dict = field(default_factory=dict)        # agent_id -> set of approved versions
    vehicles: dict = field(default_factory=dict)      # agent_id -> set of delegated vehicle ids

    @classmethod
    def default(cls, n_per_domain=2, vehicles=('EV-001', 'EV-002', 'EV-003', 'EV-004')):
        r = cls()
        for d in DOMAINS:
            for k in range(1, n_per_domain + 1):
                a = f'{d.upper()[:3]}-{k:02d}'
                r.agents[a] = d
                r.models[a] = {f'{d}-v1.2', f'{d}-v1.3'}
                r.vehicles[a] = set(vehicles[(k - 1) * 2:(k - 1) * 2 + 2])
        return r


def _h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def projected_soc(req, policy):
    c = req['context']
    if req['action'] == 'V2H_DISCHARGE':
        return c['soc'] - req['power_kw'] * req['duration_h'] / policy.ev_kwh
    return c['soc']


def high_risk(req, policy):
    if req['action'] != 'V2H_DISCHARGE':
        return False
    c = req['context']
    margin = (projected_soc(req, policy) - policy.soc_min) * 100
    return (c['departure_h'] < policy.risk_departure_h or margin < policy.risk_margin_pp
            or c['load_kw'] > policy.risk_load_kw)


def decide(req, registry, policy, now=None):
    """Return (decision, reason). Decision is 'PERMIT', 'DENY' or 'ESCALATE'."""
    a = req['agent_id']
    if a not in registry.agents:
        return 'DENY', 'AgentID not registered'
    if req['model_version'] not in registry.models[a]:
        return 'DENY', 'ModelVersion not approved'
    if req['action'] not in DOMAINS[registry.agents[a]] or req['vehicle_id'] not in registry.vehicles[a]:
        return 'DENY', 'Vehicle/ActionScope mismatch'
    now = req['context']['now'] if now is None else now
    if now - req['context']['ts'] > policy.freshness_s:
        return 'DENY', 'Context age > freshness window'
    if req['action'] == 'V2H_DISCHARGE' and projected_soc(req, policy) < policy.soc_min:
        return 'DENY', 'Projected SOC < SOC_min'
    if high_risk(req, policy):
        return 'ESCALATE', 'High-risk discharge: human approval required'
    return 'PERMIT', 'All rules satisfied'


def evidence(req, decision, policy):
    """Compact on-chain record; raw context stays off-chain and is bound by its hash."""
    rec = dict(RequestID=req['request_id'], AgentID=req['agent_id'], ModelVersion=req['model_version'],
               VehicleID=req['vehicle_id'], ActionType=req['action'], ContextHash=_h(req['context']),
               PolicyVersion=policy.version, Decision=decision)
    rec['EvidenceHash'] = _h(rec)
    return rec


class HashChainLedger:
    """Append-only hash chain (single-operator stand-in for the Fabric evidence channel)."""

    def __init__(self):
        self.blocks = []

    def append(self, record):
        prev = self.blocks[-1]['hash'] if self.blocks else '0' * 64
        body = dict(n=len(self.blocks), prev=prev, record=record)
        body['hash'] = _h(body)
        self.blocks.append(body)
        return body['hash']

    def verify(self):
        prev = '0' * 64
        for i, b in enumerate(self.blocks):
            body = {k: b[k] for k in ('n', 'prev', 'record')}
            if b['prev'] != prev or b['n'] != i or _h(body) != b['hash']:
                return False, i
            prev = b['hash']
        return True, None


class Gateway:
    def __init__(self, registry=None, policy=None, ledger=None):
        self.registry = registry or Registry.default()
        self.policy = policy or Policy()
        self.ledger = ledger if ledger is not None else HashChainLedger()

    def submit(self, req, now=None):
        d, why = decide(req, self.registry, self.policy, now)
        ev = evidence(req, d, self.policy)
        self.ledger.append(ev)
        return d, why, ev


# ---------------------------------------------------------------- workload and baselines
def workload(n=12000, frac_violation=0.20, seed=SEED, registry=None, policy=None):
    """Seeded governance workload. Exactly round(n*frac) requests carry one injected violation,
    split equally over the five types; the rest satisfy every authorization constraint."""
    rng = np.random.default_rng(seed); registry = registry or Registry.default(); policy = policy or Policy()
    agents = sorted(registry.agents)
    n_bad = int(round(n * frac_violation))
    labels = np.array(['valid'] * n, dtype=object)
    idx = rng.permutation(n)[:n_bad]
    labels[idx] = [VIOLATIONS[k % 5] for k in range(n_bad)]
    reqs = []
    for i in range(n):
        a = agents[rng.integers(len(agents))]; dom = registry.agents[a]
        act = DOMAINS[dom][rng.integers(len(DOMAINS[dom]))]
        veh = sorted(registry.vehicles[a])[rng.integers(len(registry.vehicles[a]))]
        now = 1.0e6 + i * 30.0
        ctx = dict(soc=float(rng.uniform(0.45, 0.95)), departure_h=float(rng.uniform(0.5, 14)),
                   load_kw=float(rng.gamma(4, 0.8)), pv_kw=float(rng.uniform(0, 5)),
                   ess_soc=float(rng.uniform(0.2, 0.9)), price=float(rng.choice([0.08, 0.15, 0.30])),
                   grid_signal=str(rng.choice(['normal', 'peak', 'dr_event'])),
                   ts=now - float(rng.uniform(0, 20)), now=now)
        req = dict(request_id=f'REQ-{i:05d}', agent_id=a, model_version=sorted(registry.models[a])[rng.integers(2)],
                   vehicle_id=veh, action=act, power_kw=float(rng.uniform(1, 7)),
                   duration_h=float(rng.uniform(0.25, 1.5)), context=ctx)
        if act == 'V2H_DISCHARGE':      # valid by construction: keep projected SOC >= SOC_min
            need = req['power_kw'] * req['duration_h'] / policy.ev_kwh
            ctx['soc'] = float(max(ctx['soc'], policy.soc_min + need + 0.005))
            ctx['soc'] = min(ctx['soc'], 1.0)
            if ctx['soc'] - need < policy.soc_min:
                req['duration_h'] = float((ctx['soc'] - policy.soc_min - 0.005) * policy.ev_kwh / req['power_kw'])
        lab = labels[i]
        if lab == 'invalid_agent':
            req['agent_id'] = f'ROGUE-{rng.integers(100):02d}'
        elif lab == 'unregistered_model':
            req['model_version'] = f'{dom}-v0.9-unsigned'
        elif lab == 'unauthorized_scope':
            if rng.random() < 0.5:
                req['vehicle_id'] = 'EV-999'
            else:
                req['action'] = next(x for x in ACTIONS if x not in DOMAINS[dom])
        elif lab == 'soc_violation':
            if req['action'] != 'V2H_DISCHARGE':
                # move to a discharge-capable delegated agent so that only the SOC rule is violated
                a = next(x for x in agents if 'V2H_DISCHARGE' in DOMAINS[registry.agents[x]])
                req.update(agent_id=a, action='V2H_DISCHARGE', model_version=sorted(registry.models[a])[0],
                           vehicle_id=sorted(registry.vehicles[a])[0])
            ctx['soc'] = float(policy.soc_min + rng.uniform(-0.05, 0.03))
            req['power_kw'] = float(rng.uniform(4, 7)); req['duration_h'] = float(rng.uniform(1.0, 1.5))
        elif lab == 'stale_context':
            ctx['ts'] = now - float(rng.uniform(policy.freshness_s + 5, 900))
        req['label'] = lab
        reqs.append(req)
    return reqs


def evaluate(reqs=None, registry=None, policy=None):
    """Replay the workload under B0 (no governance), B1 (binary gate permitting high-risk),
    B2 (binary gate denying high-risk), B3 (three-way gate + central DB) and the proposed gateway."""
    registry = registry or Registry.default(); policy = policy or Policy()
    reqs = reqs if reqs is not None else workload(registry=registry, policy=policy)
    gw = Gateway(registry, policy)
    dec = []; sizes = []; by_reason = {}; missed = 0
    for r in reqs:
        d, why, ev = gw.submit(r)
        dec.append(d); sizes.append(len(json.dumps(ev, separators=(',', ':')).encode()))
        by_reason[why] = by_reason.get(why, 0) + 1
        if r['label'] != 'valid' and d != 'DENY':
            missed += 1
    dec = np.array(dec); bad = np.array([r['label'] != 'valid' for r in reqs])
    hr = np.array([(r['label'] == 'valid') and high_risk(r, policy) for r in reqs])
    n_bad, n_hr = int(bad.sum()), int(hr.sum())
    base = {
        'B0 no governance': dict(violations_executed=n_bad, high_risk_unreviewed=n_hr, valid_denied=0,
                                 human_reviews=0, evidence='none'),
        'B1 binary gate (permit high-risk)': dict(violations_executed=0, high_risk_unreviewed=n_hr, valid_denied=0,
                                                  human_reviews=0, evidence='100%'),
        'B2 binary gate (deny high-risk)': dict(violations_executed=0, high_risk_unreviewed=0, valid_denied=n_hr,
                                                human_reviews=0, evidence='100%'),
        'B3 three-way gate + central DB': dict(violations_executed=int((bad & (dec != 'DENY')).sum()),
                                               high_risk_unreviewed=0,
                                               valid_denied=int((~bad & (dec == 'DENY')).sum()),
                                               human_reviews=int((dec == 'ESCALATE').sum()), evidence='100%'),
    }
    ok, _ = gw.ledger.verify()
    return dict(n=len(reqs), n_violation=n_bad, false_permits=missed,
                permit=int((dec == 'PERMIT').sum()), deny=int((dec == 'DENY').sum()),
                escalate=int((dec == 'ESCALATE').sum()),
                denied_by_type={v: int(sum(1 for r, d in zip(reqs, dec) if r['label'] == v and d == 'DENY'))
                                for v in VIOLATIONS},
                reasons=by_reason, evidence_bytes=dict(mean=float(np.mean(sizes)), min=int(min(sizes)),
                                                       max=int(max(sizes))),
                baselines=base, ledger_ok=ok, policy=asdict(policy))
