"""v2h-edgecloud: reference implementation of the edge-cloud V2H energy management framework.

Modules
  params, profiles, dispatch, network   - case-study model and 1-min rule-based edge controller
  energy_experiments                    - WAN loss / outage, grid outage and latency experiments
  telemetry, evt, detector              - 1 Hz telemetry, physics residuals, TCN-AE, EVT/POT
  fault_experiments                     - fault injection and ablation study
  failsafe                              - heartbeat supervisor, signed OTA store, fault-to-action, interlock
  governance                            - Agent Governance Gateway (Permit/Deny/Escalate) and evidence
  scheduler                             - priority-reserve greedy scheduler for a deployable edge node
"""
__version__ = '1.1.0'
