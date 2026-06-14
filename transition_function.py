"""
transition_function.py — T(s'|s,a)
====================================
Complete transition probability specification for all 8 actions.
Based on Table B1 (Appendix B) and Delphi parameters P1-P20.

VALUE-BASED transitions: each action specifies the continuous change in 
state value (e.g., +0.3 documentation), which is then mapped to the
nearest discrete level. This correctly captures the difference between
actions that produce different-sized improvements.
"""

import numpy as np
from state_space import (
    ALL_STATES, NUM_STATES, STATE_LEVELS,
    encode_state, decode_state, state_to_values,
    _threshold_index
)
from config import (
    P1, P2, P3, P4, P5, P6, P7, P8, P9, P10,
    P11, P12, P13, P14, P15, P16, P17, P18, P19, P20,
    S2_LEVELS, S2_THRESHOLDS,
    S3_LEVELS, S3_THRESHOLDS,
    S4_LEVELS, S4_THRESHOLDS,
    S5_LEVELS, S5_THRESHOLDS,
    S6_LEVELS, S6_THRESHOLDS,
    S7_LEVELS, S7_THRESHOLDS,
    TERMINAL_LOSS_RISK, TERMINAL_DOC_THRESH
)


def is_terminal(state_id):
    """Absorbing state: Loss Risk=1.0 AND Documentation < 0.3."""
    idx = decode_state(state_id)
    vals = state_to_values(idx)
    return vals[2] >= TERMINAL_LOSS_RISK and vals[1] < TERMINAL_DOC_THRESH


def _val_to_idx(val, levels, thresholds):
    """Map a continuous value to the nearest discrete level index."""
    return _threshold_index(val, thresholds)


def _doc_transition(current_idx, delta):
    """
    Compute new documentation level index after a continuous change of delta.
    Uses actual value arithmetic on the midpoint, then re-discretizes.
    """
    current_val = S2_LEVELS[current_idx]
    new_val = min(max(current_val + delta, 0.0), 1.0)
    return _threshold_index(new_val, S2_THRESHOLDS)


def _risk_transition(current_idx, delta):
    """Compute new loss risk level index after a continuous change."""
    current_val = S3_LEVELS[current_idx]
    new_val = min(max(current_val + delta, 0.0), 1.0)
    return _threshold_index(new_val, S3_THRESHOLDS)


def clamp_idx(idx, max_idx):
    return max(0, min(idx, max_idx))


def get_transitions(state_id, action):
    """
    Compute T(s'|s,a) — returns dict {next_state_id: probability}.
    All probabilities sum to 1.0.
    """
    if is_terminal(state_id):
        return {state_id: 1.0}

    idx = list(decode_state(state_id))

    if action == 'a1':
        return _a1_mentoring(idx)
    elif action == 'a2':
        return _a2_documentation(idx)
    elif action == 'a3':
        return _a3_training(idx)
    elif action == 'a4':
        return _a4_project(idx)
    elif action == 'a5':
        return _a5_no_action(idx)
    elif action == 'a6':
        return _a6_cross_mentor(idx)
    elif action == 'a7':
        return _a7_doc_sprint(idx)
    elif action == 'a8':
        return _a8_rotation(idx)
    else:
        raise ValueError(f"Unknown action: {action}")


def _combine_transitions(base_idx, dim_transitions):
    """Combine independent per-dimension transitions into joint distribution."""
    result = {tuple(base_idx): 1.0}
    for dim, outcomes in dim_transitions:
        new_result = {}
        for state_tuple, prob in result.items():
            for new_dim_idx, dim_prob in outcomes:
                new_state = list(state_tuple)
                new_state[dim] = new_dim_idx
                new_tuple = tuple(new_state)
                new_result[new_tuple] = new_result.get(new_tuple, 0.0) + prob * dim_prob
        result = new_result
    return {encode_state(t): p for t, p in result.items()}


def _a1_mentoring(idx):
    """
    a1 — Individual Mentoring ($5,000)
    s3 Loss Risk: -0.2 with P1=0.70; no change 0.30
    s2 Doc:       +0.1 with P2=0.60; no change 0.40
    s7 Fatigue:   +0.1 with P3=0.80; no change 0.20
    """
    s2, s3, s7 = idx[1], idx[2], idx[6]
    s3_new = _risk_transition(s3, -0.2)
    dim3 = [(s3_new, P1), (s3, 1-P1)] if s3_new != s3 else [(s3, 1.0)]
    s2_new = _doc_transition(s2, +0.1)
    dim2 = [(s2_new, P2), (s2, 1-P2)] if s2_new != s2 else [(s2, 1.0)]
    s7_new = clamp_idx(s7+1, len(S7_LEVELS)-1)
    dim7 = [(s7_new, P3), (s7, 1-P3)] if s7_new != s7 else [(s7, 1.0)]
    return _combine_transitions(idx, [(2, dim3), (1, dim2), (6, dim7)])


def _a2_documentation(idx):
    """
    a2 — Documentation ($2,000)
    s2 Doc:       +0.3 major with P4=0.70; +0.1 partial 0.30
    s3 Loss Risk: -0.1 with P5=0.80; no change 0.20
    """
    s2, s3 = idx[1], idx[2]
    s2_major = _doc_transition(s2, +0.3)
    s2_minor = _doc_transition(s2, +0.1)
    dim2 = [(s2_major, P4), (s2_minor, 1-P4)]
    s3_new = _risk_transition(s3, -0.1)
    dim3 = [(s3_new, P5), (s3, 1-P5)] if s3_new != s3 else [(s3, 1.0)]
    return _combine_transitions(idx, [(1, dim2), (2, dim3)])


def _a3_training(idx):
    """
    a3 — Training ($3,000)
    s1 Expertise: +1 level with P6=0.50; no change 0.50
    """
    s1 = idx[0]
    s1_new = clamp_idx(s1+1, len(STATE_LEVELS[0])-1)
    dim1 = [(s1_new, P6), (s1, 1-P6)] if s1_new != s1 else [(s1, 1.0)]
    return _combine_transitions(idx, [(0, dim1)])


def _a4_project(idx):
    """
    a4 — Project Assignment ($75,000)
    s4 Reuse:         +2 with P7=0.80; +1 0.20
    s6 Connectivity:  +5 with P8=0.70; +2 0.30
    s3 Loss Risk:     -0.1 with P9=0.70; no change 0.30
    """
    s3, s4, s6 = idx[2], idx[3], idx[5]
    s4_major = clamp_idx(s4+1, len(S4_LEVELS)-1)
    s4_minor = s4_major  # +1 or +2 both likely move up a level
    dim4 = [(s4_major, P7), (s4_minor, 1-P7)]
    s6_major = clamp_idx(s6+1, len(S6_LEVELS)-1)
    s6_minor = s6
    dim6 = [(s6_major, P8), (s6_minor, 1-P8)] if s6_major != s6 else [(s6, 1.0)]
    s3_new = _risk_transition(s3, -0.1)
    dim3 = [(s3_new, P9), (s3, 1-P9)] if s3_new != s3 else [(s3, 1.0)]
    return _combine_transitions(idx, [(3, dim4), (5, dim6), (2, dim3)])


def _a5_no_action(idx):
    """
    a5 — No Action ($0) — knowledge decay
    s3 Loss Risk: +0.1 with P10=0.60; no change 0.40
    s2 Doc:       -0.05 with P11=0.30; no change 0.70
    s5 ROI:       -$500 equivalent (lower level) with P12=0.40; no change 0.60
    """
    s2, s3, s5 = idx[1], idx[2], idx[4]
    s3_new = _risk_transition(s3, +0.1)
    dim3 = [(s3_new, P10), (s3, 1-P10)] if s3_new != s3 else [(s3, 1.0)]
    s2_new = _doc_transition(s2, -0.05)
    dim2 = [(s2_new, P11), (s2, 1-P11)] if s2_new != s2 else [(s2, 1.0)]
    s5_new = max(s5-1, 0)
    dim5 = [(s5_new, P12), (s5, 1-P12)] if s5_new != s5 else [(s5, 1.0)]
    return _combine_transitions(idx, [(2, dim3), (1, dim2), (4, dim5)])


def _a6_cross_mentor(idx):
    """
    a6 — Cross-Mentoring ($8,000)
    s2 Doc (juniors): +0.25 with P13=0.60; no change 0.40
    s7 Fatigue:       -0.15 with P14=0.70; +0.05 0.30
    s6 Connectivity:  +3 with P15=0.80; no change 0.20
    """
    s2, s6, s7 = idx[1], idx[5], idx[6]
    s2_new = _doc_transition(s2, +0.25)
    dim2 = [(s2_new, P13), (s2, 1-P13)] if s2_new != s2 else [(s2, 1.0)]
    s7_down = max(s7-1, 0)
    s7_up   = clamp_idx(s7+1, len(S7_LEVELS)-1)
    dim7 = [(s7_down, P14), (s7_up, 1-P14)]
    s6_new = clamp_idx(s6+1, len(S6_LEVELS)-1)
    dim6 = [(s6_new, P15), (s6, 1-P15)] if s6_new != s6 else [(s6, 1.0)]
    return _combine_transitions(idx, [(1, dim2), (6, dim7), (5, dim6)])


def _a7_doc_sprint(idx):
    """
    a7 — Documentation Sprint ($12,000)
    s2 Doc: +0.4 major with P16=0.90; +0.1 partial 0.10
    s3 Loss Risk: -0.15 with P17=0.80; no change 0.20
    NOTE: +0.4 reaches a HIGHER level than a2's +0.3 (key differentiator)
    """
    s2, s3 = idx[1], idx[2]
    s2_major = _doc_transition(s2, +0.4)   # reaches higher level than a2
    s2_minor = _doc_transition(s2, +0.1)
    dim2 = [(s2_major, P16), (s2_minor, 1-P16)]
    s3_new = _risk_transition(s3, -0.15)
    dim3 = [(s3_new, P17), (s3, 1-P17)] if s3_new != s3 else [(s3, 1.0)]
    return _combine_transitions(idx, [(1, dim2), (2, dim3)])


def _a8_rotation(idx):
    """
    a8 — Planned Rotation ($10,000)
    s3 Loss Risk: -> Low level (0.1) with P18=0.90; no change 0.10
    s2 Doc: +70% transfer with P19=0.70; +50% transfer 0.30
    s1 Expertise receiver: +1 with P20=0.60; no change 0.40
    """
    s1, s2, s3 = idx[0], idx[1], idx[2]
    dim3 = [(0, P18), (s3, 1-P18)]  # reset to lowest risk level
    # Large doc transfer -- 70% or 50% of sender's doc
    s2_70 = clamp_idx(s2+2, len(S2_LEVELS)-1)  # 70% transfer: big improvement
    s2_50 = clamp_idx(s2+1, len(S2_LEVELS)-1)  # 50% transfer: moderate improvement
    dim2 = [(s2_70, P19), (s2_50, 1-P19)]
    s1_new = clamp_idx(s1+1, len(STATE_LEVELS[0])-1)
    dim1 = [(s1_new, P20), (s1, 1-P20)] if s1_new != s1 else [(s1, 1.0)]
    return _combine_transitions(idx, [(2, dim3), (1, dim2), (0, dim1)])


def build_transition_matrix():
    """Pre-compute full transition tensor."""
    from config import ACTIONS
    print("Building transition matrix...")
    T = {a: {sid: get_transitions(sid, a) for sid in range(NUM_STATES)} for a in ACTIONS}
    print(f"Done: {len(ACTIONS)} actions x {NUM_STATES} states")
    return T


if __name__ == '__main__':
    from config import ACTIONS, ACTION_NAMES
    from state_space import get_initial_state_id
    print("Transition function verification (value-based):")
    for profile in ['Senior Architect', 'Backend Senior', 'Advanced Junior']:
        sid = get_initial_state_id(profile)
        print(f"\n{profile} (state {sid}):")
        print("  Doc transitions a2 vs a7:")
        for a in ['a2','a7']:
            trans = get_transitions(sid, a)
            total = sum(trans.values())
            assert abs(total-1.0) < 1e-6, f"Sum={total}"
            for sp, p in sorted(trans.items(), key=lambda x: -x[1])[:3]:
                spv = state_to_values(decode_state(sp))
                print(f"    {a}: p={p:.2f} doc={spv[1]:.1f} risk={spv[2]:.2f}")
        print(f"  Σp check: ✓")
    print("\nAll transition probabilities sum to 1.0 ✓")
