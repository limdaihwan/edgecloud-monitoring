"""Default parameters of the V2H smart-home case study (paper, Section 3).

All values match the manuscript. Times are in minutes of the day (0-1439) unless noted.
"""
import numpy as np

DT = 1 / 60          # h, 1-min control step
N = 1440             # steps per day

# Time-of-use tariff (US$/kWh): off-peak 22:00-08:00, peak 17:00-21:00, mid otherwise
PRICE_OFF, PRICE_MID, PRICE_PEAK = 0.08, 0.15, 0.30


def tariff(m):
    h = m / 60
    if h >= 22 or h < 8:
        return PRICE_OFF
    if 17 <= h < 21:
        return PRICE_PEAK
    return PRICE_MID


PRICE = np.array([tariff(m) for m in range(N)])
PEAK = (np.arange(N) / 60 >= 17) & (np.arange(N) / 60 < 21)
OFF = (PRICE == PRICE_OFF)

# Assets
PV_KWP = 5.0
ESS_E, ESS_P, ESS_MIN, ESS_MAX = 10.0, 5.0, 0.10, 0.95
EV_E, EV_P, EV_MIN, EV_MAX = 64.0, 7.0, 0.20, 0.90
EV_RES = 0.40        # EV SOC floor for V2H in normal operation
EV_REQ = 0.80        # required EV SOC at departure
EV_MOBILITY_RESERVE = 0.30   # EV SOC kept during islanded backup (edge)
ETA = 0.95           # one-way conversion efficiency
CRIT_KW = 0.45       # critical load: refrigeration, comms, lighting, security
DAILY_DRIVE_KWH = 8.0

SEASONS = ['winter', 'spring', 'summer', 'autumn']
SEASON_PV = {'winter': 0.55, 'spring': 0.95, 'summer': 1.0, 'autumn': 0.75}
SEASON_LOAD = {'winter': 1.25, 'spring': 0.9, 'summer': 1.15, 'autumn': 0.9}

# Cloud-only control
SETPOINT_HOLD_MIN = 5         # minutes a remote set-point is held before device fallback
WAN_RTT_MEDIAN_MS = 230.0
SERVER_MS = (54.0, 8.0)       # mean, sd
FIELD_BUS_MEDIAN_MS = 8.0
WAN_MEAN_OUTAGE_MIN = 30

# Edge action latency used in the fault study: Jetson INT8 decision + field bus (s)
EDGE_ACT_S = 0.0182 + 0.008
CLOUD_RTT_S = 0.285
