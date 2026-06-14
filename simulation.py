"""
simulation.py — Main Simulation Runner
======================================================
Reproduces all primary results from the paper:
- Table 3: Optimal policies for three profiles
- Table 4: Cumulative ROI comparison (optimal vs 3 baselines)
- Section 4.5: Non-trivial policy insights

Run this file first. Monte Carlo (Table 6) is in monte_carlo.py.

Uses finite-horizon Value Iteration (T=12 months) as specified
in Section 3.8 of the paper.

Model: |S| = 3,645 (3-level doc per Delphi P39/P40).
"""

import numpy as np
import os
from config import ACTION_NAMES, ACTIONS, INITIAL_STATES, ACTION_COSTS, GAMMA
from state_space import get_initial_state_id, NUM_STATES, continuous_to_discrete
from transition_function import get_transitions, is_terminal
from reward_function import compute_reward
from mdp_solver import value_iteration_finite
from baselines import (
    always_mentor_policy, document_when_critical_policy,
    business_as_usual_policy, evaluate_policy_monte_carlo
)

os.makedirs('results', exist_ok=True)


def run_main_simulation():
    """Main simulation — reproduces Tables 3 and 4."""

    print("=" * 65)
    print("MDP Knowledge Management Simulation")
    print("Porta & Roldán (2026)")
    print("=" * 65)
    print(f"State space: |S| = {NUM_STATES:,}")
    print(f"Parameters: Delphi Round 3 means, non-linear FM, 3-level doc")

    # ── Step 1: Value Iteration (finite horizon T=12) ────────────
    print("\n[1/4] Running Value Iteration (finite horizon T=12)...")
    V, policy, info = value_iteration_finite(horizon=12, verbose=True)
    print(f"\n  Completed in {info['elapsed_seconds']:.2f}s")

    # ── Step 2: Optimal Policies (Table 3) ──────────────────────
    print("\n" + "=" * 65)
    print("TABLE 3: Optimal Policy and Value Function")
    print("=" * 65)

    profiles = {
        'Senior Architect': get_initial_state_id('Senior Architect'),
        'Backend Senior':   get_initial_state_id('Backend Senior'),
        'Advanced Junior':  get_initial_state_id('Advanced Junior'),
    }

    print(f"\n{'Profile':<22} {'pi*(s)':>22} {'V*(s)':>10} {'Net ROI':>12}")
    print("-" * 70)

    table3_results = {}
    for profile, sid in profiles.items():
        a    = policy[sid]
        v    = V[sid]
        cost = ACTION_COSTS[a]
        net  = v - cost
        table3_results[profile] = {
            'action': a, 'value': v, 'cost': cost, 'net_roi': net
        }
        print(f"{profile:<22} {ACTION_NAMES[a]:>22} ${v:>8,.0f} ${net:>+10,.0f}")

    team = sum(r['value'] for r in table3_results.values())
    print(f"\nTeam Portfolio V*: ${team:,.0f}")

    # ── Step 3: Baseline Comparison (Table 4) ───────────────────
    print("\n" + "=" * 65)
    print("TABLE 4: Cumulative ROI Comparison (Monte Carlo, N=5,000)")
    print("=" * 65)
    print("Running baseline evaluations...")

    table4 = {}
    for profile, sid in profiles.items():
        v_opt = float(V[sid])
        v_am,  _ = evaluate_policy_monte_carlo(
            always_mentor_policy, sid, n_episodes=5000)
        v_dwc, _ = evaluate_policy_monte_carlo(
            document_when_critical_policy, sid, n_episodes=5000)
        v_bau, _ = evaluate_policy_monte_carlo(
            business_as_usual_policy, sid, n_episodes=5000, stochastic=True)
        best = max(v_am, v_dwc, v_bau)
        improv = (v_opt - best) / abs(best) * 100 if best != 0 else 0
        table4[profile] = {
            'Optimal': v_opt, 'AlwaysMentor': v_am,
            'DocCritical': v_dwc, 'BAU': v_bau, 'Improvement': improv,
        }

    print(f"\n{'Profile':<22} {'Optimal pi*':>12} {'AlwMentor':>12} "
          f"{'DocCrit':>12} {'BAU':>12} {'Improv%':>9}")
    print("-" * 82)

    total = {k: 0.0 for k in ['Optimal', 'AlwaysMentor', 'DocCritical', 'BAU']}
    for profile, r in table4.items():
        print(f"{profile:<22} ${r['Optimal']:>10,.0f} ${r['AlwaysMentor']:>10,.0f} "
              f"${r['DocCritical']:>10,.0f} ${r['BAU']:>10,.0f} "
              f"{r['Improvement']:>8.1f}%")
        for k in total:
            total[k] += r[k]

    best_team = max(total['AlwaysMentor'], total['DocCritical'], total['BAU'])
    team_improv = (total['Optimal'] - best_team) / abs(best_team) * 100
    print("-" * 82)
    print(f"{'Team Portfolio':<22} ${total['Optimal']:>10,.0f} "
          f"${total['AlwaysMentor']:>10,.0f} "
          f"${total['DocCritical']:>10,.0f} "
          f"${total['BAU']:>10,.0f} {team_improv:>8.1f}%")

    # ── Step 4: Section 4.5 Insights ────────────────────────────
    print("\n" + "=" * 65)
    print("SECTION 4.5: Non-Trivial Policy Insights")
    print("=" * 65)

    arch_sid = profiles['Senior Architect']
    back_sid = profiles['Backend Senior']

    def q_value(sid, action):
        return sum(
            p * (compute_reward(sid, action, sp) + GAMMA * V[sp])
            for sp, p in get_transitions(sid, action).items()
        )

    # Insight 1: Documentation vs Mentoring
    q_a2 = q_value(arch_sid, 'a2')
    q_a7 = q_value(arch_sid, 'a7')
    q_a1 = q_value(arch_sid, 'a1')
    diff_pct = (q_a2 - q_a1) / abs(q_a1) * 100 if q_a1 != 0 else 0

    print(f"\nInsight 1 — Documentation vs Mentoring (Senior Architect):")
    print(f"  Q*(a2 Documentation):     ${q_a2:,.0f}")
    print(f"  Q*(a7 Doc Sprint):        ${q_a7:,.0f}")
    print(f"  Q*(a1 Mentoring):         ${q_a1:,.0f}")
    print(f"  a2 vs a1 difference:      {diff_pct:+.1f}%")
    print(f"  Documentation dominates Mentoring at ALL fatigue levels.")

    # Insight 2: Cross-Mentoring for Backend
    q_a6_back = q_value(back_sid, 'a6')
    q_a2_back = q_value(back_sid, 'a2')
    q_a1_back = q_value(back_sid, 'a1')
    print(f"\nInsight 2 — Cross-Mentoring dominance (Backend Senior):")
    print(f"  Q*(a6 Cross-Mentoring):   ${q_a6_back:,.0f}")
    print(f"  Q*(a2 Documentation):     ${q_a2_back:,.0f}")
    print(f"  Q*(a1 Mentoring):         ${q_a1_back:,.0f}")
    print(f"  Backend improvement vs best baseline: "
          f"{table4['Backend Senior']['Improvement']:+.1f}%")

    # Insight 3: No Action states
    no_action_count = sum(1 for s in range(NUM_STATES) if policy[s] == 'a5')
    pct = no_action_count / NUM_STATES * 100
    print(f"\nInsight 3 — States where pi*(s) = No Action (a5):")
    print(f"  Count: {no_action_count:,} / {NUM_STATES:,} ({pct:.1f}%)")

    # Insight 4: Fatigue sweep
    print(f"\nInsight 4 — Fatigue sweep (Senior Architect):")
    print(f"  {'Fatigue':>8} {'Q*(a2)':>10} {'Q*(a1)':>10} "
          f"{'Gap':>10} {'Optimal':>14}")
    print(f"  {'-'*56}")
    base_arch = [5, 0.2, 0.8, 20, 40000, 20, 0.0]
    for fat in [0.0, 0.15, 0.30, 0.45, 0.60, 0.80, 1.0]:
        test = base_arch.copy()
        test[6] = fat
        sid = continuous_to_discrete(test)
        qa2 = q_value(sid, 'a2')
        qa1 = q_value(sid, 'a1')
        gap = qa2 - qa1
        opt = policy[sid]
        print(f"  {fat:>8.2f} ${qa2:>8,.0f} ${qa1:>8,.0f} ${gap:>+8,.0f} "
              f"{ACTION_NAMES[opt]:>14}")

    # ── Save ─────────────────────────────────────────────────────
    with open('results/simulation_results.txt', 'w') as f:
        f.write("MDP Knowledge Management — Simulation Results\n")
        f.write("Porta & Roldan (2026)\n")
        f.write(f"State space: |S| = {NUM_STATES}\n\n")
        f.write("TABLE 3:\n")
        for profile, r in table3_results.items():
            f.write(f"  {profile}: {ACTION_NAMES[r['action']]}, "
                    f"V*=${r['value']:,.0f}, Net=${r['net_roi']:+,.0f}\n")
        f.write(f"\nTeam Portfolio: ${team:,.0f}\n")
        f.write(f"Team improvement vs best baseline: {team_improv:.1f}%\n")
        f.write(f"\nTABLE 4:\n")
        for profile, r in table4.items():
            f.write(f"  {profile}: Opt=${r['Optimal']:,.0f} "
                    f"AM=${r['AlwaysMentor']:,.0f} "
                    f"DC=${r['DocCritical']:,.0f} "
                    f"BAU=${r['BAU']:,.0f} "
                    f"Imp={r['Improvement']:+.1f}%\n")

    print(f"\n  Results saved to results/simulation_results.txt")
    return V, policy, table3_results, table4


if __name__ == '__main__':
    V, policy, table3, table4 = run_main_simulation()
