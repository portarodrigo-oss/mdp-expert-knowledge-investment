"""
baselines.py — Baseline Policy Implementations
================================================
Three industry-standard baseline strategies used for comparison (Section 4.4).

1. Always Mentor   — heuristic: a1 for all experts with Expertise ≥ 4
2. Document When Critical — reactive: a2 only when Loss Risk > 0.7
3. Business-as-Usual (BAU) — mixed: 40% mentoring, 30% no action,
                                     20% documentation, 10% training
"""

import numpy as np
from state_space import decode_state, state_to_values, NUM_STATES
from transition_function import get_transitions, is_terminal
from reward_function import compute_reward
from config import GAMMA, ACTIONS


def always_mentor_policy(state_id):
    """
    'Always Mentor' heuristic.
    Prioritizes individual mentoring (a1) for all experts with Expertise ≥ 4.
    Falls back to no action (a5) for junior staff.
    """
    vals = state_to_values(decode_state(state_id))
    expertise = vals[0]   # s1
    if expertise >= 4:    # levels 4 or 5 (indices 3, 4)
        return 'a1'
    return 'a5'


def document_when_critical_policy(state_id):
    """
    'Document When Critical' reactive policy.
    Only invests in documentation (a2) when Loss Risk > 0.7.
    Otherwise: no action (a5).
    """
    vals = state_to_values(decode_state(state_id))
    loss_risk = vals[2]   # s3
    if loss_risk > 0.7:
        return 'a2'
    return 'a5'


def business_as_usual_policy(state_id, rng=None):
    """
    'Business-as-Usual' (BAU) mixed policy.
    Stochastic: 40% a1, 30% a5, 20% a2, 10% a3.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    r = rng.random()
    if r < 0.40:
        return 'a1'   # 40% mentoring
    elif r < 0.70:
        return 'a5'   # 30% no action
    elif r < 0.90:
        return 'a2'   # 20% documentation
    else:
        return 'a3'   # 10% training


def evaluate_policy_monte_carlo(policy_fn, initial_state_id,
                                 horizon=12, n_episodes=5000,
                                 seed=42, stochastic=False):
    """
    Evaluate a (possibly stochastic) policy via Monte Carlo simulation.

    Returns mean cumulative discounted reward over n_episodes episodes.
    """
    rng = np.random.default_rng(seed)
    total_rewards = []

    for _ in range(n_episodes):
        s = initial_state_id
        episode_reward = 0.0

        for t in range(horizon):
            if is_terminal(s):
                break

            # Get action (stochastic BAU uses rng)
            if stochastic:
                a = policy_fn(s, rng)
            else:
                a = policy_fn(s)

            # Sample next state
            transitions = get_transitions(s, a)
            states = list(transitions.keys())
            probs  = list(transitions.values())
            sp = int(rng.choice(states, p=probs))

            r = compute_reward(s, a, sp)
            episode_reward += (GAMMA ** t) * r
            s = sp

        total_rewards.append(episode_reward)

    return float(np.mean(total_rewards)), float(np.std(total_rewards))


def compare_all_policies(optimal_V, profiles_state_ids, n_episodes=5000):
    """
    Compare optimal policy against all three baselines for given profiles.
    Returns summary dict matching Table 4 in the paper.
    """
    results = {}
    profile_names = list(profiles_state_ids.keys())

    for profile, sid in profiles_state_ids.items():
        v_optimal = float(optimal_V[sid])

        mean_am, _ = evaluate_policy_monte_carlo(
            always_mentor_policy, sid, n_episodes=n_episodes)

        mean_dwc, _ = evaluate_policy_monte_carlo(
            document_when_critical_policy, sid, n_episodes=n_episodes)

        mean_bau, _ = evaluate_policy_monte_carlo(
            business_as_usual_policy, sid, n_episodes=n_episodes,
            stochastic=True)

        results[profile] = {
            'Optimal π*':              v_optimal,
            'Always Mentor':           mean_am,
            'Doc When Critical':       mean_dwc,
            'Business-as-Usual':       mean_bau,
            'Improvement vs best (%)': (v_optimal - max(mean_am, mean_dwc, mean_bau))
                                        / max(mean_am, mean_dwc, mean_bau) * 100
        }

    return results


if __name__ == '__main__':
    from state_space import get_initial_state_id
    from mdp_solver import value_iteration

    print("Running Value Iteration to get optimal policy...")
    V, policy, _ = value_iteration(verbose=False)

    profiles = {
        'Senior Architect': get_initial_state_id('Senior Architect'),
        'Backend Senior':   get_initial_state_id('Backend Senior'),
        'Advanced Junior':  get_initial_state_id('Advanced Junior'),
    }

    print("\nComparing policies (Monte Carlo, 5,000 episodes per profile)...")
    results = compare_all_policies(V, profiles, n_episodes=5000)

    print("\n" + "=" * 80)
    print(f"{'Profile':<22} {'Optimal':>12} {'AlwMentor':>12} {'DocCrit':>12} {'BAU':>12} {'Improv%':>9}")
    print("-" * 80)

    total_optimal = total_am = total_dwc = total_bau = 0
    for profile, r in results.items():
        print(f"{profile:<22} "
              f"${r['Optimal π*']:>10,.0f} "
              f"${r['Always Mentor']:>10,.0f} "
              f"${r['Doc When Critical']:>10,.0f} "
              f"${r['Business-as-Usual']:>10,.0f} "
              f"{r['Improvement vs best (%)']:>8.1f}%")
        total_optimal += r['Optimal π*']
        total_am      += r['Always Mentor']
        total_dwc     += r['Doc When Critical']
        total_bau     += r['Business-as-Usual']

    best_baseline = max(total_am, total_dwc, total_bau)
    team_improv = (total_optimal - best_baseline) / best_baseline * 100

    print("-" * 80)
    print(f"{'Team Portfolio':<22} "
          f"${total_optimal:>10,.0f} "
          f"${total_am:>10,.0f} "
          f"${total_dwc:>10,.0f} "
          f"${total_bau:>10,.0f} "
          f"{team_improv:>8.1f}%")
    print(f"\nExpected paper result: ~19.8% improvement for team portfolio")
