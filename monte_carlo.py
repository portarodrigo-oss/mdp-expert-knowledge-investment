"""
monte_carlo.py — Monte Carlo Robustness Analysis (Vectorized)
=============================================================
Reproduces Table 6 from Section 4.7 and the dominance rate
metric reported in Section 4.4.

N=10,000 runs with joint parameter perturbation. This module
implements a fully vectorized NumPy version of the finite-horizon
Value Iteration solver, producing byte-identical results to the
naive Python implementation but 10-20x faster.

The dominance rate is defined as the proportion of Monte Carlo
runs in which the perturbed team portfolio V*(s) exceeds the
static team value under the best industry baseline (computed
dynamically via Monte Carlo evaluation of the three baseline
policies defined in baselines.py).

Model: |S| = 3,645, Round 3 means, non-linear FM.
Runtime: ~30-60 seconds for N=10,000 (vs 5-10 minutes naive).

VECTORIZATION STRATEGY:
  1. Pre-compute three NumPy arrays per action: src, dst, prob, reward
     containing all transitions (s, a, s', prob, reward) flattened.
  2. Inner VI loop uses np.bincount to sum contributions per source
     state, avoiding Python-level summation.
  3. Action argmax over the resulting Q matrix is a single np.argmax.
  4. Cost perturbation is applied to fatigue-sensitive actions (a1, a6)
     by scaling the reward array, matching the naive implementation
     bit by bit.
"""

import numpy as np
import time
from config import (
    GAMMA, ACTIONS, ACTION_NAMES, ACTION_COSTS,
    MC_RUNS, MC_RANDOM_SEED, MC_PERTURBATION_CV, MC_COST_CV
)
from state_space import NUM_STATES, get_initial_state_id
from transition_function import get_transitions, is_terminal
from reward_function import compute_reward
from baselines import (
    always_mentor_policy, document_when_critical_policy,
    business_as_usual_policy, evaluate_policy_monte_carlo,
)


def _build_vectorized_matrices(verbose=True):
    """
    Build flat NumPy arrays for all (s, a, s', prob, reward) entries.
    Returns a dict per action: 'src', 'dst', 'prob', 'reward'.
    Plus '__terminal_mask__' as a boolean array.
    """
    if verbose:
        print("Pre-computing vectorized T*R matrices...")

    t0 = time.time()
    matrices = {}

    # Identify terminal states once
    terminal_mask = np.array([is_terminal(s) for s in range(NUM_STATES)],
                             dtype=bool)

    for a in ACTIONS:
        src_list = []
        dst_list = []
        prob_list = []
        reward_list = []

        for s in range(NUM_STATES):
            if terminal_mask[s]:
                # Terminal state: self-loop with zero reward
                src_list.append(s)
                dst_list.append(s)
                prob_list.append(1.0)
                reward_list.append(0.0)
            else:
                trans = get_transitions(s, a)
                for sp, prob in trans.items():
                    src_list.append(s)
                    dst_list.append(sp)
                    prob_list.append(prob)
                    reward_list.append(compute_reward(s, a, sp))

        matrices[a] = {
            'src':    np.array(src_list, dtype=np.int64),
            'dst':    np.array(dst_list, dtype=np.int64),
            'prob':   np.array(prob_list, dtype=np.float64),
            'reward': np.array(reward_list, dtype=np.float64),
        }

    matrices['__terminal_mask__'] = terminal_mask

    if verbose:
        total = sum(len(matrices[a]['src']) for a in ACTIONS)
        print(f"  Done in {time.time()-t0:.1f}s. "
              f"Total transition entries: {total:,}")

    return matrices


def _vectorized_finite_horizon_VI(matrices, gamma, cost_mult=1.0,
                                   horizon=12, return_policy=False):
    """
    Vectorized finite-horizon Value Iteration with optional cost perturbation.

    Cost multiplier applies only to fatigue-sensitive actions (a1, a6),
    matching the naive implementation exactly.

    Returns V (np.ndarray of shape NUM_STATES). If return_policy=True,
    also returns the greedy action index per state from the final
    backward-induction step. This greedy step uses the same unperturbed
    reward used by _extract_policy_vectorized (cost_mult is applied to the
    value sweep but not to the final greedy extraction), so the resulting
    policy is byte-identical to the previous two-pass implementation.
    """
    terminal_mask = matrices['__terminal_mask__']
    fatigue_actions = {'a1', 'a6'}
    n_actions = len(ACTIONS)

    V = np.zeros(NUM_STATES, dtype=np.float64)

    for _ in range(horizon):
        # Compute Q(s, a) for each action using vectorized operations
        Q_matrix = np.zeros((NUM_STATES, n_actions), dtype=np.float64)

        for a_idx, a in enumerate(ACTIONS):
            m = matrices[a]
            cf = cost_mult if a in fatigue_actions else 1.0

            # Reward with cost perturbation: r_eff = r_base / cf
            # NOTE: matches naive's "r / cf + gamma * V[sp]"
            r_eff = m['reward'] / cf

            # Per-transition contribution: prob * (r_eff + gamma * V[sp])
            contrib = m['prob'] * (r_eff + gamma * V[m['dst']])

            # Sum contributions per source state via np.bincount
            Q_matrix[:, a_idx] = np.bincount(
                m['src'], weights=contrib, minlength=NUM_STATES
            )

        # V_new(s) = max over actions
        V_new = Q_matrix.max(axis=1)
        # Terminal states: V = 0
        V_new[terminal_mask] = 0.0
        V = V_new

    if not return_policy:
        return V

    # Greedy policy extraction on the converged V, WITHOUT cost
    # perturbation — identical to _extract_policy_vectorized. Computed
    # here in the same call to avoid a redundant second VI pass.
    Q_pol = np.zeros((NUM_STATES, n_actions), dtype=np.float64)
    for a_idx, a in enumerate(ACTIONS):
        m = matrices[a]
        contrib = m['prob'] * (m['reward'] + gamma * V[m['dst']])
        Q_pol[:, a_idx] = np.bincount(
            m['src'], weights=contrib, minlength=NUM_STATES
        )
    best_action_idx = Q_pol.argmax(axis=1)
    return V, best_action_idx


def _vectorized_finite_horizon_VI_batched(matrices, gammas, cost_mults,
                                           horizon=12):
    """
    Batched vectorized finite-horizon Value Iteration.

    Processes B perturbation runs simultaneously by carrying a value
    matrix of shape (NUM_STATES, B). gammas and cost_mults are 1-D arrays
    of length B. Returns:
      V      : (NUM_STATES, B) final value functions
      pol_idx: (NUM_STATES, B) greedy action index per state per run

    Numerically identical to calling _vectorized_finite_horizon_VI once
    per run: the per-run gamma and cost multiplier are broadcast across
    the batch dimension, and bincount is replaced by np.add.at on the
    (NUM_STATES, B) accumulator. The greedy policy is extracted on the
    converged V without cost perturbation, matching the single-run path.
    """
    terminal_mask = matrices['__terminal_mask__']
    fatigue_actions = {'a1', 'a6'}
    n_actions = len(ACTIONS)
    B = len(gammas)

    gammas = np.asarray(gammas, dtype=np.float64)          # (B,)
    cost_mults = np.asarray(cost_mults, dtype=np.float64)  # (B,)

    V = np.zeros((NUM_STATES, B), dtype=np.float64)
    term_idx = np.where(terminal_mask)[0]

    for _ in range(horizon):
        Q = np.full((NUM_STATES, n_actions, B), -np.inf, dtype=np.float64)
        for a_idx, a in enumerate(ACTIONS):
            m = matrices[a]
            src, dst, prob, reward = m['src'], m['dst'], m['prob'], m['reward']
            # cost factor per run for fatigue actions: shape (B,)
            cf = cost_mults if a in fatigue_actions else np.ones(B)
            # r_eff per transition per run: (E, B)
            r_eff = reward[:, None] / cf[None, :]
            # contribution: prob * (r_eff + gamma * V[dst])  -> (E, B)
            contrib = prob[:, None] * (r_eff + gammas[None, :] * V[dst, :])
            acc = np.zeros((NUM_STATES, B), dtype=np.float64)
            np.add.at(acc, src, contrib)
            Q[:, a_idx, :] = acc
        V_new = Q.max(axis=1)            # (NUM_STATES, B)
        V_new[term_idx, :] = 0.0
        V = V_new

    # Greedy policy on converged V, no cost perturbation (matches single-run)
    Qp = np.full((NUM_STATES, n_actions, B), -np.inf, dtype=np.float64)
    for a_idx, a in enumerate(ACTIONS):
        m = matrices[a]
        src, dst, prob, reward = m['src'], m['dst'], m['prob'], m['reward']
        contrib = prob[:, None] * (reward[:, None] + gammas[None, :] * V[dst, :])
        acc = np.zeros((NUM_STATES, B), dtype=np.float64)
        np.add.at(acc, src, contrib)
        Qp[:, a_idx, :] = acc
    pol_idx = Qp.argmax(axis=1)          # (NUM_STATES, B)
    return V, pol_idx


def _extract_policy_vectorized(matrices, V, gamma):
    """
    Vectorized policy extraction (no cost perturbation in extraction,
    matching the naive implementation exactly).
    Returns a list of action names (length NUM_STATES).
    """
    terminal_mask = matrices['__terminal_mask__']
    n_actions = len(ACTIONS)

    Q_matrix = np.zeros((NUM_STATES, n_actions), dtype=np.float64)
    for a_idx, a in enumerate(ACTIONS):
        m = matrices[a]
        contrib = m['prob'] * (m['reward'] + gamma * V[m['dst']])
        Q_matrix[:, a_idx] = np.bincount(
            m['src'], weights=contrib, minlength=NUM_STATES
        )

    best_action_idx = Q_matrix.argmax(axis=1)

    # Map indices to action names
    policy = [ACTIONS[idx] for idx in best_action_idx]

    # Terminal states: 'a5'
    for s in np.where(terminal_mask)[0]:
        policy[s] = 'a5'

    return policy


def run_monte_carlo(n_runs=None, seed=None, verbose=True):
    """
    Main Monte Carlo analysis — reproduces Table 6.

    Pre-computes vectorized T*R matrices once, then perturbs gamma
    and cost multipliers across N runs.

    Returns dict with statistics for each profile.
    """
    if n_runs is None:
        n_runs = MC_RUNS
    if seed is None:
        seed = MC_RANDOM_SEED

    rng = np.random.default_rng(seed)

    # ── Build vectorized matrices once ───────────────────────
    if verbose:
        print(f"Monte Carlo Robustness Analysis (Vectorized)")
        print(f"State space: |S| = {NUM_STATES:,}")

    matrices = _build_vectorized_matrices(verbose=verbose)

    # ── Baseline optimal policy (gamma fixed, no perturbation) ──
    if verbose:
        print("Computing baseline optimal policy...")

    V_base = _vectorized_finite_horizon_VI(matrices, gamma=GAMMA, cost_mult=1.0)
    pol_base_list = _extract_policy_vectorized(matrices, V_base, gamma=GAMMA)

    profiles = {
        'Senior Architect': get_initial_state_id('Senior Architect'),
        'Backend Senior':   get_initial_state_id('Backend Senior'),
        'Advanced Junior':  get_initial_state_id('Advanced Junior'),
    }
    base_actions = {p: pol_base_list[sid] for p, sid in profiles.items()}

    if verbose:
        print(f"  Baseline: "
              + ", ".join(f"{p}={ACTION_NAMES[a]}"
                          for p, a in base_actions.items()))

    # ── Monte Carlo runs (batched) ───────────────────────────
    if verbose:
        print(f"\nRunning {n_runs:,} Monte Carlo simulations (vectorized, batched)...")
    t_mc = time.time()

    # Pre-generate all perturbations in the SAME RNG order as the
    # per-run loop (normal then lognormal, per run) so results are
    # identical to the sequential implementation.
    gammas_all = np.empty(n_runs, dtype=np.float64)
    costs_all  = np.empty(n_runs, dtype=np.float64)
    for i in range(n_runs):
        gammas_all[i] = float(np.clip(
            rng.normal(GAMMA, GAMMA * 0.05), 0.7, 0.99))
        costs_all[i] = float(np.clip(
            rng.lognormal(0, MC_COST_CV), 0.7, 1.5))

    profile_ids = {p: sid for p, sid in profiles.items()}
    samples   = {p: np.empty(n_runs, dtype=np.float64) for p in profiles}
    stability = {p: 0 for p in profiles}

    # Process in blocks to bound memory (each block holds arrays of
    # shape (NUM_STATES, BATCH)). BATCH=250 keeps peak memory modest
    # while amortizing Python overhead across the batch.
    BATCH = 250
    report_every = max(1, (n_runs // BATCH) // 10)
    n_blocks = (n_runs + BATCH - 1) // BATCH

    for bi in range(n_blocks):
        lo = bi * BATCH
        hi = min(lo + BATCH, n_runs)
        if verbose and bi % report_every == 0:
            elapsed = time.time() - t_mc
            print(f"  {lo:,}/{n_runs:,} ({lo/n_runs*100:.0f}%) "
                  f"[elapsed: {elapsed:.1f}s]")

        V_blk, pol_blk = _vectorized_finite_horizon_VI_batched(
            matrices, gammas_all[lo:hi], costs_all[lo:hi])

        for p_name, sid in profile_ids.items():
            samples[p_name][lo:hi] = V_blk[sid, :]
            stability[p_name] += int(np.sum(
                pol_blk[sid, :] == ACTIONS.index(base_actions[p_name])))

    elapsed_mc = time.time() - t_mc
    if verbose:
        print(f"  {n_runs:,}/{n_runs:,} (100%) [total: {elapsed_mc:.1f}s]")
        print(f"Done. ({n_runs/elapsed_mc:.0f} runs/sec)")

    # ── Compute statistics ───────────────────────────────────
    results = {}
    for p_name, sid in profiles.items():
        s = np.array(samples[p_name])
        mean = np.mean(s)
        std  = np.std(s)
        results[p_name] = {
            'mean':          mean,
            'std':           std,
            'cv':            std / mean * 100 if mean != 0 else 0,
            'ci_low':        np.percentile(s, 2.5),
            'ci_high':       np.percentile(s, 97.5),
            'stability':     stability[p_name] / n_runs * 100,
            'stable_action': base_actions[p_name],
            'n_runs':        n_runs,
        }

    # Team portfolio
    ts = np.sum([np.array(samples[p]) for p in profiles], axis=0)
    results['Team Portfolio'] = {
        'mean':          np.mean(ts),
        'std':           np.std(ts),
        'cv':            np.std(ts) / np.mean(ts) * 100,
        'ci_low':        np.percentile(ts, 2.5),
        'ci_high':       np.percentile(ts, 97.5),
        'stability':     None,
        'stable_action': None,
        'n_runs':        n_runs,
    }

    # ── Dominance rate: team portfolio vs best static baseline ───
    # The best baseline is computed dynamically by Monte Carlo
    # evaluation of the three baseline policies defined in
    # baselines.py (Always Mentor, Document When Critical,
    # Business-as-Usual), summed across the three archetypal
    # profiles. The dominance rate is the proportion of
    # perturbation runs in which the optimal team portfolio V*(s)
    # exceeds this static baseline.
    if verbose:
        print("\nComputing team baseline (Always Mentor, "
              "Doc When Critical, Business-as-Usual)...")
    team_am = team_dwc = team_bau = 0.0
    for sid in profiles.values():
        am, _  = evaluate_policy_monte_carlo(
            always_mentor_policy, sid, n_episodes=5000)
        dwc, _ = evaluate_policy_monte_carlo(
            document_when_critical_policy, sid, n_episodes=5000)
        bau, _ = evaluate_policy_monte_carlo(
            business_as_usual_policy, sid, n_episodes=5000,
            stochastic=True)
        team_am  += am
        team_dwc += dwc
        team_bau += bau
    team_baselines = {
        'Always Mentor':          team_am,
        'Document When Critical': team_dwc,
        'Business-as-Usual':      team_bau,
    }
    best_name = max(team_baselines, key=team_baselines.get)
    team_best_baseline = team_baselines[best_name]
    dominance_count = int(np.sum(ts > team_best_baseline))
    dominance_rate  = dominance_count / n_runs * 100
    if verbose:
        print(f"  Team baselines: "
              + ", ".join(f"{k}=${v:,.0f}"
                          for k, v in team_baselines.items()))
        print(f"  Best baseline: {best_name} "
              f"(${team_best_baseline:,.0f})")
        print(f"  Dominance rate: {dominance_count}/{n_runs} "
              f"= {dominance_rate:.1f}%")
    results['Dominance Analysis'] = {
        'team_baselines':       team_baselines,
        'best_baseline_name':   best_name,
        'best_baseline_value':  team_best_baseline,
        'dominance_count':      dominance_count,
        'dominance_rate':       dominance_rate,
        'n_runs':               n_runs,
    }

    return results


def print_table6(results):
    """Print Table 6 and the dominance rate block in paper format."""
    # Exclude the Dominance Analysis key for the main per-profile rows
    profile_rows = {k: v for k, v in results.items()
                    if k != 'Dominance Analysis'}
    n = list(profile_rows.values())[0]['n_runs']

    print("\n" + "=" * 95)
    print(f"TABLE 6: Monte Carlo Simulation Results — "
          f"Value Function Distribution (N={n:,})")
    print("=" * 95)
    print(f"{'Profile':<22} {'Mean V*(s)':>12} {'Std Dev':>10} "
          f"{'95% CI':>26} {'CV':>7} {'Stability':>14}")
    print("-" * 95)

    for p_name, r in profile_rows.items():
        stab_str = (f"{r['stability']:.1f}% ({r['stable_action']})"
                    if r['stability'] is not None else "—")
        print(f"{p_name:<22} "
              f"${r['mean']:>10,.0f} "
              f"${r['std']:>8,.0f} "
              f"[${r['ci_low']:>9,.0f}, ${r['ci_high']:>9,.0f}] "
              f"{r['cv']:>6.1f}% "
              f"{stab_str:>15}")

    print("-" * 95)

    # ── Dominance rate block ───
    if 'Dominance Analysis' in results:
        d = results['Dominance Analysis']
        print("\nDOMINANCE ANALYSIS (Team Portfolio vs Best Baseline)")
        print("-" * 95)
        print(f"  Team baselines (Monte Carlo, 5,000 episodes each):")
        for name, val in d['team_baselines'].items():
            marker = "  ← best" if name == d['best_baseline_name'] else ""
            print(f"    {name:<28} ${val:>10,.0f}{marker}")
        print(f"\n  Dominance rate: {d['dominance_count']:,}/{d['n_runs']:,} "
              f"= {d['dominance_rate']:.1f}%")
        print(f"  (Proportion of perturbation runs in which the "
              f"optimal team portfolio V*(s)")
        print(f"   exceeds the best static baseline "
              f"'{d['best_baseline_name']}' = "
              f"${d['best_baseline_value']:,.0f}.)")
        print("-" * 95)


if __name__ == '__main__':
    print("=" * 65)
    print("Monte Carlo Robustness Analysis — Section 4.7 (Vectorized)")
    print("=" * 65)
    print(f"N={MC_RUNS:,} runs")
    print()

    t0 = time.time()
    results = run_monte_carlo(verbose=True)
    elapsed = time.time() - t0

    print_table6(results)
    print(f"\nTotal runtime: {elapsed:.1f}s")

    # Save results
    import os
    os.makedirs('results', exist_ok=True)
    with open('results/monte_carlo_results.txt', 'w') as f:
        f.write(f"Monte Carlo Results (N={MC_RUNS:,})\n")
        f.write(f"State space: |S| = {NUM_STATES:,}\n\n")
        for p_name, r in results.items():
            if p_name == 'Dominance Analysis':
                continue
            stab = (f"{r['stability']:.1f}%"
                    if r['stability'] is not None else "n/a")
            f.write(f"{p_name}: mean=${r['mean']:,.0f} "
                    f"std=${r['std']:,.0f} "
                    f"CV={r['cv']:.1f}% "
                    f"stability={stab}\n")
        # Dominance analysis
        if 'Dominance Analysis' in results:
            d = results['Dominance Analysis']
            f.write(f"\nDominance Analysis:\n")
            for name, val in d['team_baselines'].items():
                f.write(f"  {name}: ${val:,.0f}\n")
            f.write(f"  Best baseline: {d['best_baseline_name']} "
                    f"(${d['best_baseline_value']:,.0f})\n")
            f.write(f"  Dominance rate: {d['dominance_count']:,}"
                    f"/{d['n_runs']:,} = {d['dominance_rate']:.1f}%\n")
    print("Results saved to results/monte_carlo_results.txt")
