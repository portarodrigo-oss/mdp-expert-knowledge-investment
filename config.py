"""
config.py — Model Parameters
==========================================
All parameter values derived from the Delphi expert elicitation study
(47 parameters × 13 experts × 3 rounds = 1,833 data points).

DESIGN DECISIONS:
  - Documentation discretized to 3 levels per Delphi P39/P40.
    |S| = 5 × 3 × 3 × 3 × 3 × 3 × 3 = 3,645
  - Reuse not divided by 12 in R_base (count variable, not annual rate).
  - Non-linear Fatigue Multiplier with P26 threshold (see reward_function.py).
  - Round 3 means adopted as central tendency estimator for all parameters.
    Justification: For parameters with CV > 0.20, the mean provides
    a more informative estimate under right-skewed distributions.

Reference:
    See accompanying manuscript by Porta, R. & Roldán, M. L. (2026).
"""

# ─────────────────────────────────────────────
# MDP SOLVER PARAMETERS
# ─────────────────────────────────────────────
GAMMA     = 0.9      # Discount factor
EPSILON   = 0.001    # Convergence threshold
HORIZON   = 12       # Planning horizon (months)

# ─────────────────────────────────────────────
# STATE SPACE DISCRETIZATION
# s = [s1_expertise, s2_doc, s3_loss_risk,
#      s4_reuse, s5_roi, s6_connectivity, s7_fatigue]
# |S| = 5 × 3 × 3 × 3 × 3 × 3 × 3 = 3,645
# ─────────────────────────────────────────────

# s1: Expertise — Dreyfus levels 1–5
S1_LEVELS = [1, 2, 3, 4, 5]

# s2: Documentation [0,1] — 3 levels per Delphi P39=30%, P40=70%
S2_LEVELS     = [0.15, 0.50, 0.85]        # midpoints
S2_THRESHOLDS = (0.30, 0.70)              # bin boundaries

# s3: Loss Risk [0,1] — Low / Med / High  (P41=0.30, P42=0.60)
S3_LEVELS     = [0.15, 0.45, 0.80]
S3_THRESHOLDS = (0.30, 0.60)

# s4: Reuse frequency (count) — Low / Med / High
S4_LEVELS     = [2, 10, 20]
S4_THRESHOLDS = (5, 15)

# s5: Expected ROI (USD annual) — Low / Med / High
S5_LEVELS     = [5000, 20000, 40000]
S5_THRESHOLDS = (10000, 30000)

# s6: Connectivity — Isolated / Connected / Hub  (P43=5)
S6_LEVELS     = [2, 10, 20]
S6_THRESHOLDS = (5, 15)

# s7: Mentor Fatigue [0,1] — Low / Med / High
S7_LEVELS     = [0.15, 0.45, 0.80]
S7_THRESHOLDS = (0.30, 0.60)

# ─────────────────────────────────────────────
# ACTION COSTS (USD one-time)  — P34–P38
# Using Round 3 means
# ─────────────────────────────────────────────
ACTION_COSTS = {
    'a1':  4923,   # Individual Mentoring   (P34 mean=4923.08)
    'a2':  2015,   # Documentation          (P35 mean=2015.38)
    'a3':  3031,   # Training               (P36 mean=3030.77)
    'a4': 75000,   # Project Assignment     (not Delphi-calibrated)
    'a5':     0,   # No Action
    'a6':  7908,   # Cross-Mentoring        (P37 mean=7907.69)
    'a7': 12238,   # Documentation Sprint   (P38 mean=12238.46)
    'a8': 10000,   # Planned Rotation       (not Delphi-calibrated)
}
ACTION_NAMES = {
    'a1': 'Individual Mentoring',
    'a2': 'Documentation',
    'a3': 'Training',
    'a4': 'Project Assignment',
    'a5': 'No Action',
    'a6': 'Cross-Mentoring',
    'a7': 'Documentation Sprint',
    'a8': 'Planned Rotation',
}
ACTIONS = list(ACTION_COSTS.keys())

# ─────────────────────────────────────────────
# TRANSITION PROBABILITIES — P1–P20 (Table B1)
# Using Round 3 means
# ─────────────────────────────────────────────
P1  = 0.733   # P(Loss Risk − 0.2 | a1)       mean R3
P2  = 0.631   # P(Doc + 0.1 | a1)              mean R3
P3  = 0.771   # P(Fatigue + 0.1 | a1)          mean R3
P4  = 0.699   # P(Doc + 0.3 | a2)              mean R3
P5  = 0.802   # P(Loss Risk − 0.1 | a2)        mean R3
P6  = 0.494   # P(Expertise + 1 | a3)          mean R3
P7  = 0.818   # P(Reuse + 2 | a4)              mean R3
P8  = 0.686   # P(Connectivity + 5 | a4)       mean R3
P9  = 0.725   # P(Loss Risk − 0.1 | a4)        mean R3
P10 = 0.571   # P(Loss Risk + 0.1 | a5)        mean R3
P11 = 0.275   # P(Doc − 0.05 | a5)             mean R3
P12 = 0.407   # P(ROI decay | a5)              mean R3
P13 = 0.599   # P(Doc + 0.25 | a6)             mean R3
P14 = 0.695   # P(Fatigue − 0.15 | a6)         mean R3
P15 = 0.788   # P(Connectivity + 3 | a6)       mean R3
P16 = 0.908   # P(Doc + 0.4 | a7)              mean R3
P17 = 0.797   # P(Loss Risk − 0.15 | a7)       mean R3
P18 = 0.888   # P(Loss Risk → 0.1 | a8)        mean R3
P19 = 0.678   # P(70% doc transfer | a8)       mean R3
P20 = 0.612   # P(Expertise + 1 rcvr | a8)     mean R3

# ─────────────────────────────────────────────
# REWARD FUNCTION COEFFICIENTS — P21–P24
# Using Round 3 means
# ─────────────────────────────────────────────
ALPHA_1 = 0.503   # P21 — Weight of ROI in base reward (mean R3)
ALPHA_2 = 0.285   # P22 — Weight of Reuse in base reward (mean R3)
ALPHA_3 = 0.125   # P23 — Network amplification coeff (mean R3)
BETA    = 1008    # P24 — Doc bonus USD per unit improvement (mean R3)

# ─────────────────────────────────────────────
# FATIGUE MULTIPLIER THRESHOLD
# Derived from P26 (Delphi median=0.5, CV=0.121)
# ─────────────────────────────────────────────
FATIGUE_THRESHOLD = 0.5   # P26: degradation becomes significant
FATIGUE_PENALTY   = 2.0   # Acceleration factor above threshold

# ─────────────────────────────────────────────
# COST AMORTIZATION
# ─────────────────────────────────────────────
COST_AMORTIZATION = 12

# ─────────────────────────────────────────────
# INITIAL STATES — P44–P46 (expert-validated)
# ─────────────────────────────────────────────
INITIAL_STATES = {
    'Senior Architect':  [5, 0.2, 0.8, 20, 40000, 20, 0.6],
    'Backend Senior':    [4, 0.5, 0.6, 12, 25000,  8, 0.3],
    'Advanced Junior':   [2, 0.8, 0.1,  5, 10000,  4, 0.0],
}

# ─────────────────────────────────────────────
# TERMINAL STATE CONDITIONS (Appendix B.4)
# ─────────────────────────────────────────────
TERMINAL_LOSS_RISK  = 1.0
TERMINAL_DOC_THRESH = 0.3

# ─────────────────────────────────────────────
# MONTE CARLO PARAMETERS (Section 4.7)
# ─────────────────────────────────────────────
MC_RUNS            = 10000
MC_RANDOM_SEED     = 42
MC_PERTURBATION_CV = 0.18
MC_COST_CV         = 0.15

# ─────────────────────────────────────────────
# SENSITIVITY ANALYSIS
# ─────────────────────────────────────────────
SENSITIVITY_GAMMA_VALUES   = [0.7, 0.8, 0.9, 0.95]
SENSITIVITY_TURNOVER_RATES = [0.05, 0.132, 0.20, 0.30]
SENSITIVITY_ALPHA2_VALUES  = [0.1, 0.2, 0.3, 0.4, 0.5]
