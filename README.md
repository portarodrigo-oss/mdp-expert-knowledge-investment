# MDP Model for Expert Knowledge Investment

Python implementation of a Markov Decision Process (MDP) model for prescribing optimal expert knowledge investment policies in software organizations. The model formalizes expert knowledge management as a sequential decision problem under uncertainty, with parameters calibrated through a three-round modified Delphi expert elicitation study.

## Overview

The model implements:

- A 7-dimensional state space representation of expert knowledge states (|S| = 3,645)
- An 8-action investment policy space (Individual Mentoring, Documentation, Training, Project Assignment, No Action, Cross-Mentoring, Documentation Sprint, Planned Rotation)
- Finite-horizon Value Iteration (T = 12 months) for optimal policy computation
- Monte Carlo robustness analysis with 10,000 parameter perturbation runs
- Comparative evaluation against three industry-standard baseline strategies

## Model Specification

| Component | Specification |
|-----------|---------------|
| State space \|S\| | 3,645 states (5 × 3 × 3 × 3 × 3 × 3 × 3) |
| Action space \|A\| | 8 investment actions |
| Solution method | Value Iteration, finite horizon |
| Planning horizon T | 12 months |
| Discount factor γ | 0.9 |
| Convergence threshold ε | 0.001 |
| Parameters | 47 (Delphi Round 3 means, P1–P47) |

## Repository Structure

```
├── config.py                            # Model parameters (P1–P47, Round 3 means)
├── state_space.py                       # 7-dimensional state space, |S| = 3,645
├── transition_function.py               # T(s'|s,a) — all 8 actions, value-based transitions
├── reward_function.py                   # R(s,a,s') — 4 components with non-linear FM
├── mdp_solver.py                        # Value Iteration, finite horizon T = 12
├── baselines.py                         # 3 baseline policies (Always Mentor, Doc When Critical, BAU)
├── simulation.py                        # Main entry point — optimal policies and baseline comparison
├── sensitivity_analysis.py              # Sensitivity analyses across γ, ROI, fatigue
├── monte_carlo.py                       # N = 10,000 robustness analysis with dominance rate
├── mdp_knowledge_notebook_colab.ipynb   # Google Colab notebook for full execution
└── requirements.txt                     # Python dependencies
```

## Requirements

```
numpy>=1.24.0
scipy>=1.10.0
pandas>=2.0.0
matplotlib>=3.7.0
tqdm>=4.65.0
```

## Usage

Install dependencies and run the main simulation:

```bash
pip install -r requirements.txt

python simulation.py             # Optimal policies and baseline comparison (~3 seconds)
python sensitivity_analysis.py   # Sensitivity analyses (~30 seconds)
python monte_carlo.py            # Robustness analysis, N = 10,000
```

Alternatively, the full pipeline can be executed end-to-end in `mdp_knowledge_notebook_colab.ipynb` on Google Colab.

## Reward Function

The reward function decomposes into four components:

```
R(s, a, s') = R_base(s') + R_network(s') − C_effective(s, a) + B_doc(s, s')

R_base(s')        = α₁ × (ROI / 12) + α₂ × Reuse(s')
R_network(s')     = α₃ × (ROI / 12) × ln(Connectivity(s') + 1)
C_effective(s, a) = (Cost(a) / 12) × FM(s, a)
B_doc(s, s')      = β × max(doc(s') − doc(s), 0)

α₁ = 0.503, α₂ = 0.285, α₃ = 0.125, β = $1,008  [Delphi Round 3 means]
```

The Fatigue Multiplier (FM) is non-linear for mentoring actions (`a1`, `a6`):

```
FM = 1 + fatigue                       if fatigue ≤ 0.5
FM = 1 + fatigue + 2 × (fatigue − 0.5) if fatigue > 0.5
FM = 1                                 for all other actions
```

## Model Calibration

All model parameters are derived from a three-round modified Delphi expert elicitation study with 13 domain experts (5 Chief Technology Officers and 8 Senior Engineering Managers) from the software industry. The complete elicitation produced 47 parameters and 1,833 data points. Round 3 mean values are adopted uniformly as the central tendency estimator for all MDP parameters, motivated by the distributional properties of the expert responses.

Documentation is discretized into three levels using the expert-validated thresholds P39 = 30% and P40 = 70%. The Fatigue Multiplier incorporates a non-linear threshold effect at P26 = 0.5, validated by the expert panel.

The complete Delphi elicitation dataset is available in the accompanying data repository; see the Data Availability statement of the accompanying manuscript (Porta & Roldán, 2026) for details.

## Reproducibility

The codebase reproduces all numerical results obtainable from the calibrated MDP model: optimal policies for three archetypal expert profiles (Senior Architect, Backend Senior, Advanced Junior), Q-value computations for non-trivial policy insights, sensitivity analyses across discount factor and ROI dimensions, and Monte Carlo robustness evaluation with team-portfolio dominance metrics.

## Authors

- **Rodrigo Porta**
  Universidad Nacional de Córdoba, Argentina
  ORCID: [0009-0002-1614-6314](https://orcid.org/0009-0002-1614-6314)

- **María Luciana Roldán**
  INGAR (CONICET – Universidad Tecnológica Nacional), Santa Fe, Argentina
  ORCID: [0000-0002-4786-5592](https://orcid.org/0000-0002-4786-5592)

## License

MIT License
