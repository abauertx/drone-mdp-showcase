"""Core Markov Decision Process (MDP) solver and simulator for Drone Landing.

Preserves exact mathematical parity with MDP_Programming_Assignment.ipynb in
deterministic mode (wind_prob == 0.0), while adding:
- 4-way perpendicular stochastic wind transitions
- Policy Iteration snapshot history with per-state Q(s, a) values
- Trajectory rollouts with state-based discounted return accounting
"""

from __future__ import annotations

import random
from typing import Any

State = tuple[int, int, int]
Action = str | None
Policy = dict[State, Action]
Utility = dict[State, float]

ALL_ACTIONS: tuple[str, ...] = ("N", "S", "E", "W", "U", "D")

PERPENDICULAR_ACTIONS: dict[str, tuple[str, str, str, str]] = {
    "N": ("E", "W", "U", "D"),
    "S": ("E", "W", "U", "D"),
    "E": ("N", "S", "U", "D"),
    "W": ("N", "S", "U", "D"),
    "U": ("N", "S", "E", "W"),
    "D": ("N", "S", "E", "W"),
}


class MDPLanding:
    """Cubic 3D drone-landing Markov Decision Process."""

    def __init__(
        self,
        size: int,
        default_reward: float = -0.04,
        crash_reward: float = -1.0,
        landing_reward: float = 1.0,
        discount: float = 0.95,
        wind_prob: float = 0.0,
        landing_zone: State | None = None,
    ) -> None:
        self.size = int(size)
        self.default_reward = float(default_reward)
        self.crash_reward = float(crash_reward)
        self.landing_reward = float(landing_reward)
        self.discount = float(discount)
        self.wind_prob = float(wind_prob)

        self.states: list[State] = [
            (x, y, z)
            for x in range(self.size)
            for y in range(self.size)
            for z in range(self.size)
        ]
        if landing_zone is None:
            mid = self.size // 2
            self.landing_zone: State = (mid, mid, 0)
        else:
            lx, ly, lz = (int(landing_zone[0]), int(landing_zone[1]), int(landing_zone[2]))
            if not (0 <= lx < self.size and 0 <= ly < self.size and lz == 0):
                raise ValueError(
                    f"landing_zone {(lx, ly, lz)} must lie on z == 0 within [0, {self.size - 1}]"
                )
            self.landing_zone = (lx, ly, 0)

        self.terminal_states: dict[State, float] = {
            s: (self.landing_reward if s == self.landing_zone else self.crash_reward)
            for s in self.states
            if s[2] == 0
        }

    def actions(self, state: State) -> list[Action]:
        """Return the list of available actions from the given state."""
        if self.is_terminal(state):
            return [None]
        return list(ALL_ACTIONS)

    def is_terminal(self, state: State) -> bool:
        """Return True if the state is on the ground plane (z == 0)."""
        return bool(state[2] == 0)

    def reward(self, state: State) -> float:
        """Return the immediate state reward R(s)."""
        if self.is_terminal(state):
            return self.terminal_states[state]
        return self.default_reward

    def result(self, state: State, action: Action) -> State:
        """Return the deterministic next state after taking action in state."""
        if self.is_terminal(state) or action is None:
            return state

        x, y, z = state
        if action == "N":
            y += 1
        elif action == "S":
            y -= 1
        elif action == "E":
            x += 1
        elif action == "W":
            x -= 1
        elif action == "U":
            z += 1
        elif action == "D":
            z -= 1

        if 0 <= x < self.size and 0 <= y < self.size and 0 <= z < self.size:
            return (x, y, z)
        return state

    def transition_prob(self, state: State, action: Action) -> dict[State, float]:
        """Return transition probability distribution P(s' | s, a).

        When wind_prob == 0.0, transitions are 100% deterministic.
        When wind_prob > 0.0, intended action succeeds with (1 - wind_prob),
        and remaining wind_prob splits equally across the 4 perpendicular axes
        (with boundary collisions merged).
        """
        if self.is_terminal(state) or action is None or self.wind_prob == 0.0:
            return {self.result(state, action): 1.0}

        probs: dict[State, float] = {}
        intended = self.result(state, action)
        probs[intended] = probs.get(intended, 0.0) + (1.0 - self.wind_prob)

        drift_p = self.wind_prob / 4.0
        for perp_action in PERPENDICULAR_ACTIONS[action]:
            drifted = self.result(state, perp_action)
            probs[drifted] = probs.get(drifted, 0.0) + drift_p

        return probs


def policy_evaluation(
    policy: Policy,
    mdp: MDPLanding,
    theta: float = 1e-8,
    max_iterations: int = 10_000,
) -> Utility:
    """Evaluate a fixed policy via iterative Bellman expectation updates."""
    U: Utility = {s: 0.0 for s in mdp.states}

    for _ in range(max_iterations):
        delta = 0.0
        for s in mdp.states:
            if mdp.is_terminal(s):
                new_u = mdp.reward(s)
            else:
                expected_u = sum(
                    p * U[s2] for s2, p in mdp.transition_prob(s, policy[s]).items()
                )
                new_u = mdp.reward(s) + mdp.discount * expected_u

            delta = max(delta, abs(new_u - U[s]))
            U[s] = new_u

        if delta < theta:
            break

    return U


def compute_q_values(state: State, U: Utility, mdp: MDPLanding) -> dict[str, float]:
    """Compute one-step Bellman lookahead Q(s, a) for all 6 actions on a non-terminal state."""
    if mdp.is_terminal(state):
        return {}

    r_s = mdp.reward(state)
    gamma = mdp.discount
    return {
        a: r_s
        + gamma
        * sum(p * U[s2] for s2, p in mdp.transition_prob(state, a).items())
        for a in ALL_ACTIONS
    }


def policy_iteration_with_history(
    mdp: MDPLanding,
    theta: float = 1e-8,
    max_iterations: int = 50,
    eval_max_iterations: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Run policy iteration and record per-iteration snapshots for UI playback.

    Each snapshot captures (policy, utility, q_values) after evaluating π_k:
    - Iteration 0 is the seeded random initial policy (changes_from_prev=None).
    - num_changes records how many states changed when improving π_k -> π_{k+1}
      (0 on the final converged frame).
    - Outer loop is capped at max_iterations (default 50) for UI safety.
    """
    rng = random.Random(seed)
    policy: Policy = {s: rng.choice(mdp.actions(s)) for s in mdp.states}

    iterations: list[dict[str, Any]] = []
    converged = False
    changes_from_prev: int | None = None

    for idx in range(max_iterations):
        U = policy_evaluation(
            policy, mdp, theta=theta, max_iterations=eval_max_iterations
        )
        q_map: dict[State, dict[str, float]] = {
            s: compute_q_values(s, U, mdp)
            for s in mdp.states
            if not mdp.is_terminal(s)
        }

        next_policy: Policy = dict(policy)
        outgoing_changes = 0

        for s in mdp.states:
            if mdp.is_terminal(s):
                continue
            q_s = q_map[s]
            current_action = policy[s]
            assert current_action is not None
            current_q = q_s[current_action]
            best_action = max(ALL_ACTIONS, key=lambda a: q_s[a])
            best_q = q_s[best_action]

            if best_q > current_q + 1e-12:
                next_policy[s] = best_action
                outgoing_changes += 1

        iterations.append(
            {
                "iteration": idx,
                "policy": dict(policy),
                "utility": dict(U),
                "q_values": q_map,
                "changes_from_prev": changes_from_prev,
                "num_changes": outgoing_changes,
            }
        )

        if outgoing_changes == 0:
            converged = True
            break

        policy = next_policy
        changes_from_prev = outgoing_changes

    return {
        "iterations": iterations,
        "converged": converged,
    }


def policy_iteration(
    mdp: MDPLanding,
    theta: float = 1e-8,
    max_iterations: int = 10_000,
    seed: int = 0,
) -> tuple[Policy, Utility]:
    """Run policy iteration and return (optimal_policy, utility) for assignment parity."""
    result = policy_iteration_with_history(
        mdp,
        theta=theta,
        max_iterations=max_iterations,
        eval_max_iterations=max_iterations,
        seed=seed,
    )
    last = result["iterations"][-1]
    return last["policy"], last["utility"]


def simulate_trajectory(
    mdp: MDPLanding,
    policy: Policy,
    start_state: State,
    max_steps: int = 64,
    seed: int | None = None,
) -> dict[str, Any]:
    """Roll out a drone trajectory from start_state under policy.

    Return accounting includes R(start_state) at t=0:
        discounted_return = sum_{t=0..T} gamma^t * R(s_t)
    so deterministic flights match U(start_state) exactly.
    """
    state: State = (int(start_state[0]), int(start_state[1]), int(start_state[2]))
    rng = random.Random(seed)

    initial_reward = mdp.reward(state)
    total_reward = initial_reward
    discounted_return = initial_reward
    steps: list[dict[str, Any]] = []
    wind_drift_count = 0

    if mdp.is_terminal(state):
        outcome = "LANDED" if state == mdp.landing_zone else "CRASHED"
        return {
            "start_state": list(state),
            "final_state": list(state),
            "outcome": outcome,
            "steps_taken": 0,
            "wind_drift_count": 0,
            "initial_reward": initial_reward,
            "total_reward": total_reward,
            "discounted_return": discounted_return,
            "steps": steps,
        }

    outcome = "TIMEOUT"
    for step_idx in range(1, max_steps + 1):
        action = policy[state]
        intended_next = mdp.result(state, action)
        dist = mdp.transition_prob(state, action)

        # Sample deterministically by sorted target state order
        items = sorted(dist.items(), key=lambda kv: kv[0])
        roll = rng.random()
        cumulative = 0.0
        actual_next = items[-1][0]
        for candidate, prob in items:
            cumulative += prob
            if roll <= cumulative:
                actual_next = candidate
                break

        drifted = actual_next != intended_next
        if drifted:
            wind_drift_count += 1

        step_reward = mdp.reward(actual_next)
        total_reward += step_reward
        discounted_return += (mdp.discount**step_idx) * step_reward

        steps.append(
            {
                "step": step_idx,
                "state": list(state),
                "action": action,
                "intended_next": list(intended_next),
                "actual_next": list(actual_next),
                "drifted": drifted,
                "step_reward": step_reward,
            }
        )

        state = actual_next
        if mdp.is_terminal(state):
            outcome = "LANDED" if state == mdp.landing_zone else "CRASHED"
            break

    return {
        "start_state": [int(start_state[0]), int(start_state[1]), int(start_state[2])],
        "final_state": list(state),
        "outcome": outcome,
        "steps_taken": len(steps),
        "wind_drift_count": wind_drift_count,
        "initial_reward": initial_reward,
        "total_reward": total_reward,
        "discounted_return": discounted_return,
        "steps": steps,
    }
