"""
mdp_solver.py — Value Iteration Algorithm
==========================================
Implements the Value Iteration algorithm as specified in Section 3.8
and Appendix B.3 (pseudocode).

The infinite-horizon variant converges in ~35 iterations with ε=0.001.
The paper uses the finite-horizon formulation (T=12); see value_iteration_finite.
|S| = 3,645 states, |A| = 8 actions.
"""

import numpy as np
import time
from config import GAMMA, EPSILON, ACTIONS
from state_space import NUM_STATES, decode_state, state_to_values
from transition_function import get_transitions, is_terminal
from reward_function import compute_reward

# Safety cap for infinite-horizon Value Iteration.
# Not reached under paper parameters (converges in ~35 iterations at γ=0.9, ε=0.001).
MAX_ITERATIONS = 500


def value_iteration(verbose=True):
    """
    Value Iteration algorithm (Puterman, 2014).

    Returns
    -------
    V      : np.ndarray shape (NUM_STATES,) — optimal value function V*(s)
    policy : dict {state_id: action} — optimal policy π*(s)
    info   : dict — convergence information
    """
    # Initialize V(s) = 0 for all s ∈ S  [Algorithm 1, Line 1]
    V = np.zeros(NUM_STATES)

    if verbose:
        print(f"Value Iteration: {NUM_STATES} states, {len(ACTIONS)} actions")
        print(f"Parameters: γ={GAMMA}, ε={EPSILON}")
        print("-" * 50)

    iteration = 0
    start_time = time.time()

    # Repeat [Algorithm 1, Line 2]
    while True:
        delta = 0.0                # δ ← 0  [Line 3]
        V_new = np.zeros(NUM_STATES)

        # for each s ∈ S do  [Line 4]
        for s in range(NUM_STATES):
            v = V[s]               # v ← V(s)  [Line 5]

            if is_terminal(s):
                V_new[s] = 0.0     # Terminal: V*(s) = 0
                continue

            # V(s) ← max_{a ∈ A} Σ_{s' ∈ S} T(s'|s,a) × [R(s,a,s') + γ V(s')]  [Line 6]
            action_values = []
            for a in ACTIONS:
                transitions = get_transitions(s, a)
                q_value = sum(
                    prob * (compute_reward(s, a, sp) + GAMMA * V[sp])
                    for sp, prob in transitions.items()
                )
                action_values.append(q_value)

            V_new[s] = max(action_values)

            # δ ← max(δ, |v - V(s)|)  [Line 7]
            delta = max(delta, abs(v - V_new[s]))

        V = V_new
        iteration += 1

        if verbose and iteration % 5 == 0:
            print(f"  Iteration {iteration:3d}: δ = {delta:.6f}")

        # until δ < ε  [Line 9]
        if delta < EPSILON:
            break

        if iteration >= MAX_ITERATIONS:
            if verbose:
                print(f"Warning: Max iterations ({MAX_ITERATIONS}) reached without convergence.")
            break

    elapsed = time.time() - start_time

    if verbose:
        print(f"\nConverged in {iteration} iterations ({elapsed:.2f}s)")
        print(f"Final δ = {delta:.8f} < ε = {EPSILON}")

    # Extract optimal policy π*(s) [Algorithm 1, Lines 10-12]
    policy = {}
    Q = compute_q_values(V)

    for s in range(NUM_STATES):
        if is_terminal(s):
            policy[s] = 'a5'   # terminal: no action
        else:
            best_action_idx = int(np.argmax(Q[s]))
            policy[s] = ACTIONS[best_action_idx]

    info = {
        'iterations': iteration,
        'final_delta': delta,
        'elapsed_seconds': elapsed,
        'converged': delta < EPSILON,
    }

    return V, policy, info


def compute_q_values(V):
    """
    Compute Q*(s,a) for all state-action pairs given V*.

    Q*(s,a) = Σ_{s'∈S} T(s'|s,a) × [R(s,a,s') + γ × V*(s')]
    """
    Q = np.zeros((NUM_STATES, len(ACTIONS)))

    for s in range(NUM_STATES):
        if is_terminal(s):
            continue
        for a_idx, a in enumerate(ACTIONS):
            transitions = get_transitions(s, a)
            Q[s, a_idx] = sum(
                prob * (compute_reward(s, a, sp) + GAMMA * V[sp])
                for sp, prob in transitions.items()
            )
    return Q


def get_policy_action(policy, state_id):
    """Return the optimal action name for a given state."""
    return policy.get(state_id, 'a5')


def evaluate_policy(policy, initial_state_id, horizon=12, V=None):
    """
    Evaluate the expected cumulative reward of a policy from an initial state.
    Uses V*(s) if available; otherwise runs forward simulation.
    """
    if V is not None:
        return float(V[initial_state_id])

    # Forward Monte Carlo evaluation fallback
    np.random.seed(0)
    n_episodes = 1000
    total_reward = 0.0

    for _ in range(n_episodes):
        s = initial_state_id
        episode_reward = 0.0
        for t in range(horizon):
            a = policy[s]
            transitions = get_transitions(s, a)
            states = list(transitions.keys())
            probs  = list(transitions.values())
            sp = np.random.choice(states, p=probs)
            r  = compute_reward(s, a, sp)
            episode_reward += (GAMMA ** t) * r
            s = sp
        total_reward += episode_reward

    return total_reward / n_episodes


def value_iteration_finite(horizon=12, verbose=True):
    """
    Finite-horizon Value Iteration for T=12 months (paper setting).
    
    V_t(s) = max_a Σ_{s'} T(s'|s,a) × [R(s,a,s') + γ × V_{t+1}(s')]
    V_T(s) = 0  (terminal boundary condition)
    
    This is the correct formulation matching the paper's 12-month horizon.
    """
    import time
    start = time.time()

    if verbose:
        print(f"Finite-Horizon Value Iteration: T={horizon}, γ={GAMMA}")
        print("Pre-computing T×R matrices...")

    # Pre-compute transitions and rewards
    T_R = {}
    for a in ACTIONS:
        T_R[a] = {}
        for s in range(NUM_STATES):
            if is_terminal(s):
                T_R[a][s] = [(s, 1.0, 0.0)]
                continue
            trans = get_transitions(s, a)
            T_R[a][s] = [
                (sp, prob, compute_reward(s, a, sp))
                for sp, prob in trans.items()
            ]

    if verbose:
        print(f"  Done in {time.time()-start:.1f}s. Running backward induction...")

    # Backward induction: V_T = 0, then V_{T-1}, ..., V_0
    V = np.zeros(NUM_STATES)  # V_T = 0

    for t in range(horizon - 1, -1, -1):
        V_new = np.zeros(NUM_STATES)
        for s in range(NUM_STATES):
            if is_terminal(s):
                V_new[s] = 0.0
                continue
            best = -np.inf
            for a in ACTIONS:
                q = sum(prob * (r + GAMMA * V[sp])
                        for sp, prob, r in T_R[a][s])
                if q > best:
                    best = q
            V_new[s] = best
        V = V_new

    elapsed = time.time() - start

    # Extract policy
    policy = {}
    for s in range(NUM_STATES):
        if is_terminal(s):
            policy[s] = 'a5'
            continue
        best_a, best_q = None, -np.inf
        for a in ACTIONS:
            q = sum(prob * (r + GAMMA * V[sp])
                    for sp, prob, r in T_R[a][s])
            if q > best_q:
                best_q, best_a = q, a
        policy[s] = best_a

    if verbose:
        print(f"Finite-horizon VI complete ({elapsed:.1f}s)")

    info = {'horizon': horizon, 'elapsed_seconds': elapsed}
    return V, policy, info


if __name__ == '__main__':
    from state_space import get_initial_state_id, state_description
    from config import ACTION_NAMES

    print("=" * 60)
    print("MDP VALUE ITERATION — Expert Knowledge Investment Model")
    print("=" * 60)

    V, policy, info = value_iteration(verbose=True)

    print("\n" + "=" * 60)
    print("OPTIMAL POLICY — Three Archetypal Profiles")
    print("=" * 60)

    profiles = ['Senior Architect', 'Backend Senior', 'Advanced Junior']
    results = {}

    for profile in profiles:
        sid = get_initial_state_id(profile)
        a   = policy[sid]
        v   = V[sid]
        results[profile] = {'state_id': sid, 'action': a, 'value': v}
        print(f"\n{profile}:")
        print(f"  State ID:       {sid}")
        print(f"  Optimal Action: {a} — {ACTION_NAMES[a]}")
        print(f"  V*(s):          ${v:,.0f}")

    # Team portfolio
    team_value = sum(r['value'] for r in results.values())
    print(f"\nTeam Portfolio V*: ${team_value:,.0f}")
    print(f"\nNote: this __main__ uses the infinite-horizon solver for illustration.")
    print(f"The paper's reported values come from the finite-horizon solver (T=12),")
    print(f"reproduced by simulation.py:")
    print(f"  Senior Architect: $20,600 | Backend Senior: $8,941 | Junior: $1,919")
    print(f"  Team Portfolio:   $31,460")


def value_iteration_fast(verbose=True):
    """
    Optimized Value Iteration using vectorized numpy operations.
    Pre-computes transition and reward matrices for speed.
    """
    import numpy as np
    from config import GAMMA, EPSILON, ACTIONS
    import time

    if verbose:
        print(f"Value Iteration (fast): {NUM_STATES} states, {len(ACTIONS)} actions")
        print(f"Parameters: γ={GAMMA}, ε={EPSILON}")
        print("Pre-computing transition/reward matrices...")

    start = time.time()

    # Pre-compute Q contribution: for each (s, a, s'), store prob * reward
    # Shape: dict[action][s] = list of (s', prob, reward)
    T_R = {}
    for a in ACTIONS:
        T_R[a] = {}
        for s in range(NUM_STATES):
            if is_terminal(s):
                T_R[a][s] = [(s, 1.0, 0.0)]
                continue
            trans = get_transitions(s, a)
            T_R[a][s] = [
                (sp, prob, compute_reward(s, a, sp))
                for sp, prob in trans.items()
            ]

    if verbose:
        print(f"  Pre-computation done in {time.time()-start:.1f}s")

    V = np.zeros(NUM_STATES)
    iteration = 0
    t_iter = time.time()

    while True:
        delta = 0.0
        V_new = np.zeros(NUM_STATES)

        for s in range(NUM_STATES):
            if is_terminal(s):
                continue
            best = -np.inf
            for a in ACTIONS:
                q = sum(prob * (r + GAMMA * V[sp])
                        for sp, prob, r in T_R[a][s])
                if q > best:
                    best = q
            V_new[s] = best
            delta = max(delta, abs(V_new[s] - V[s]))

        V = V_new
        iteration += 1

        if verbose and iteration % 10 == 0:
            print(f"  Iter {iteration:3d}: δ={delta:.4f}")

        if delta < EPSILON or iteration >= MAX_ITERATIONS:
            break

    elapsed = time.time() - t_iter

    # Extract policy
    policy = {}
    for s in range(NUM_STATES):
        if is_terminal(s):
            policy[s] = 'a5'
            continue
        best_a, best_q = None, -np.inf
        for a in ACTIONS:
            q = sum(prob * (r + GAMMA * V[sp])
                    for sp, prob, r in T_R[a][s])
            if q > best_q:
                best_q, best_a = q, a
        policy[s] = best_a

    info = {'iterations': iteration, 'final_delta': delta,
            'elapsed_seconds': elapsed, 'converged': delta < EPSILON}

    if verbose:
        print(f"\nConverged in {iteration} iterations ({elapsed:.1f}s)")

    return V, policy, info
