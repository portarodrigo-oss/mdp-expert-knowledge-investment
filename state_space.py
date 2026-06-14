"""
state_space.py — State Space Definition and Encoding
=====================================================
7-dimensional state space with |S| = 3,645 states.
Documentation uses 3 levels per Delphi P39/P40.
"""

import numpy as np
from itertools import product
from config import (
    S1_LEVELS, S2_LEVELS, S3_LEVELS, S4_LEVELS,
    S5_LEVELS, S6_LEVELS, S7_LEVELS,
    S2_THRESHOLDS, S3_THRESHOLDS, S4_THRESHOLDS,
    S5_THRESHOLDS, S6_THRESHOLDS, S7_THRESHOLDS,
    INITIAL_STATES
)

IDX_EXPERTISE     = 0
IDX_DOCUMENTATION = 1
IDX_LOSS_RISK     = 2
IDX_REUSE         = 3
IDX_ROI           = 4
IDX_CONNECTIVITY  = 5
IDX_FATIGUE       = 6

STATE_LEVELS = [S1_LEVELS, S2_LEVELS, S3_LEVELS, S4_LEVELS,
                S5_LEVELS, S6_LEVELS, S7_LEVELS]
STATE_SIZES  = [len(lv) for lv in STATE_LEVELS]

ALL_STATES = list(product(*[range(n) for n in STATE_SIZES]))
NUM_STATES = len(ALL_STATES)
STATE_TO_IDX = {s: i for i, s in enumerate(ALL_STATES)}


def state_to_values(state_idx_tuple):
    return tuple(STATE_LEVELS[dim][idx] for dim, idx in enumerate(state_idx_tuple))


def values_to_state(values):
    indices = []
    for dim, (val, levels) in enumerate(zip(values, STATE_LEVELS)):
        dists = [abs(val - lv) for lv in levels]
        indices.append(int(np.argmin(dists)))
    return tuple(indices)


def encode_state(state_idx_tuple):
    return STATE_TO_IDX[state_idx_tuple]


def decode_state(state_id):
    return ALL_STATES[state_id]


def _threshold_index(value, thresholds):
    if value <= thresholds[0]:
        return 0
    elif value <= thresholds[1]:
        return 1
    else:
        return 2


def continuous_to_discrete(continuous_state):
    expertise, doc, loss_risk, reuse, roi, connectivity, fatigue = continuous_state
    s1_idx = min(max(int(round(expertise)) - 1, 0), 4)
    s2_idx = _threshold_index(doc, S2_THRESHOLDS)
    s3_idx = _threshold_index(loss_risk, S3_THRESHOLDS)
    s4_idx = _threshold_index(reuse, S4_THRESHOLDS)
    s5_idx = _threshold_index(roi, S5_THRESHOLDS)
    s6_idx = _threshold_index(connectivity, S6_THRESHOLDS)
    s7_idx = _threshold_index(fatigue, S7_THRESHOLDS)
    state_tuple = (s1_idx, s2_idx, s3_idx, s4_idx, s5_idx, s6_idx, s7_idx)
    return encode_state(state_tuple)


def get_initial_state_id(profile_name):
    continuous = INITIAL_STATES[profile_name]
    return continuous_to_discrete(continuous)


def state_description(state_id):
    idx_tuple = decode_state(state_id)
    vals = state_to_values(idx_tuple)
    labels = ['Expertise', 'Documentation', 'Loss Risk', 'Reuse',
              'ROI', 'Connectivity', 'Fatigue']
    return ', '.join(f'{l}={v}' for l, v in zip(labels, vals))


if __name__ == '__main__':
    print(f"Total states: {NUM_STATES}")
    assert NUM_STATES == 3645, f"Expected 3645, got {NUM_STATES}"
    print("State space verification: OK")

    for profile, init in INITIAL_STATES.items():
        sid = continuous_to_discrete(init)
        idx = decode_state(sid)
        vals = state_to_values(idx)
        print(f"\n{profile}:")
        print(f"  Continuous: {init}")
        print(f"  Discrete:   {list(vals)}")
        print(f"  State ID:   {sid}")
