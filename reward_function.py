"""
reward_function.py — R(s, a, s')
==================================
Reward function as specified in Section 3.7 and Appendix B.1.

R(s,a,s') = R_base(s') + R_network(s') - C_effective(s,a) + B_doc(s,s')

DESIGN NOTES:
  - Reuse is not divided by 12 in R_base because it is a count variable
    (cross-project applications), not an annual rate.
  - Non-linear Fatigue Multiplier with P26 threshold at 0.5:
      FM = 1 + fatigue                        if fatigue <= 0.5
      FM = 1 + fatigue + k*(fatigue - 0.5)    if fatigue > 0.5
      where k = FATIGUE_PENALTY = 2.0
      Justified by Delphi P26 and Maslach & Leiter (2016).
"""

import numpy as np
from state_space import decode_state, state_to_values
from config import (
    ALPHA_1, ALPHA_2, ALPHA_3, BETA, ACTION_COSTS,
    COST_AMORTIZATION, FATIGUE_THRESHOLD, FATIGUE_PENALTY
)


def compute_reward(state_id, action, next_state_id):
    s_vals  = state_to_values(decode_state(state_id))
    sp_vals = state_to_values(decode_state(next_state_id))
    return (_r_base(sp_vals)
            + _r_network(sp_vals)
            - _c_effective(s_vals, action)
            + _b_doc(s_vals, sp_vals))


def _r_base(sp_vals):
    """
    R_base(s') = α₁ × (ROI_annual/12) + α₂ × Reuse(s')

    Reuse is NOT divided by 12. It is a count of cross-project
    applications, not an annual flow. ROI remains divided by 12
    because it represents annual financial contribution.
    """
    roi_monthly = sp_vals[4] / 12
    reuse       = sp_vals[3]
    return ALPHA_1 * roi_monthly + ALPHA_2 * reuse


def _r_network(sp_vals):
    """R_network(s') = α₃ × (ROI_annual/12) × ln(Connectivity(s') + 1)"""
    roi_monthly  = sp_vals[4] / 12
    connectivity = sp_vals[5]
    return ALPHA_3 * roi_monthly * np.log(connectivity + 1)


def _c_effective(s_vals, action):
    """
    C_effective(s,a) = (Cost_base(a) / 12) × FM(s,a)

    Non-linear Fatigue Multiplier with P26 threshold:
      FM = 1 + fatigue                                    if fatigue <= 0.5
      FM = 1 + fatigue + FATIGUE_PENALTY*(fatigue - 0.5)  if fatigue > 0.5
    Applies only to mentoring actions (a1, a6).
    """
    monthly_cost = ACTION_COSTS[action] / COST_AMORTIZATION
    fatigue      = s_vals[6]

    if action in ('a1', 'a6'):
        if fatigue <= FATIGUE_THRESHOLD:
            fm = 1.0 + fatigue
        else:
            fm = 1.0 + fatigue + FATIGUE_PENALTY * (fatigue - FATIGUE_THRESHOLD)
    else:
        fm = 1.0

    return monthly_cost * fm


def _b_doc(s_vals, sp_vals):
    """B_doc(s,s') = β × max(doc(s') − doc(s), 0)"""
    return BETA * max(sp_vals[1] - s_vals[1], 0.0)


def compute_reward_components(state_id, action, next_state_id):
    s_vals  = state_to_values(decode_state(state_id))
    sp_vals = state_to_values(decode_state(next_state_id))
    return {
        'R_base':      _r_base(sp_vals),
        'R_network':   _r_network(sp_vals),
        'C_effective': _c_effective(s_vals, action),
        'B_doc':       _b_doc(s_vals, sp_vals),
        'Total':       compute_reward(state_id, action, next_state_id),
    }
