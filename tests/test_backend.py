"""Unit and API test suite for the Drone Landing MDP backend.

Verifies 100% parity with Parts A, B, and C of MDP_Programming_Assignment.ipynb,
plus stochastic wind, Policy Iteration history, Q-values, trajectory return
accounting, TIMEOUT handling, and FastAPI endpoints.
"""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.mdp_solver import (
    ALL_ACTIONS,
    MDPLanding,
    compute_q_values,
    policy_evaluation,
    policy_iteration,
    policy_iteration_with_history,
    simulate_trajectory,
)

client = TestClient(app)


# ---------------------------------------------------------------------------
# Assignment Parity Tests (Parts A, B, C from MDP_Programming_Assignment.ipynb)
# ---------------------------------------------------------------------------


def test_part_a_visible_parity() -> None:
    mdp_small = MDPLanding(
        size=3,
        default_reward=-0.1,
        crash_reward=-2.0,
        landing_reward=5.0,
        discount=0.9,
    )

    assert len(mdp_small.states) == 27
    assert all(
        type(c) is int for s in mdp_small.states for c in s
    ), "States must be plain Python int tuples."
    assert mdp_small.landing_zone == (1, 1, 0)
    assert mdp_small.is_terminal((0, 0, 0)) is True
    assert mdp_small.is_terminal((1, 1, 1)) is False

    assert mdp_small.reward((1, 1, 0)) == 5.0
    assert mdp_small.reward((0, 0, 0)) == -2.0
    assert mdp_small.reward((1, 1, 1)) == -0.1

    assert mdp_small.actions((1, 1, 0)) == [None]
    assert mdp_small.result((1, 1, 0), None) == (1, 1, 0)
    assert mdp_small.result((1, 1, 0), "U") == (1, 1, 0), "Terminal guard failed."

    assert mdp_small.result((1, 1, 1), "D") == (1, 1, 0)
    assert mdp_small.result((0, 0, 1), "W") == (0, 0, 1)

    tp = mdp_small.transition_prob((1, 1, 1), "N")
    assert isinstance(tp, dict)
    assert sum(tp.values()) == 1.0
    assert tp[(1, 2, 1)] == 1.0


def test_part_b_visible_parity() -> None:
    mdp_eval = MDPLanding(
        size=3,
        default_reward=-0.1,
        crash_reward=-2.0,
        landing_reward=5.0,
        discount=0.9,
    )
    policy_down = {
        s: (None if mdp_eval.is_terminal(s) else "D") for s in mdp_eval.states
    }
    U = policy_evaluation(policy_down, mdp_eval, theta=1e-10)

    assert abs(U[(1, 1, 0)] - 5.0) < 1e-9
    assert abs(U[(0, 0, 0)] - (-2.0)) < 1e-9
    assert abs(U[(1, 1, 1)] - 4.4) < 1e-6
    assert abs(U[(1, 1, 2)] - 3.86) < 1e-6


def test_part_c_visible_parity() -> None:
    mdp_pi = MDPLanding(
        size=5,
        default_reward=-0.01,
        crash_reward=-1.0,
        landing_reward=1.0,
        discount=0.999,
    )
    policy_opt, utility_opt = policy_iteration(mdp_pi, theta=1e-10, seed=0)

    assert isinstance(policy_opt, dict)
    assert isinstance(utility_opt, dict)
    assert len(policy_opt) == len(mdp_pi.states)
    assert len(utility_opt) == len(mdp_pi.states)

    assert policy_opt[(2, 2, 1)] == "D"
    assert policy_opt[(0, 2, 1)] == "E"
    assert policy_opt[(2, 0, 1)] == "N"

    for s in mdp_pi.terminal_states:
        assert policy_opt[s] is None


# ---------------------------------------------------------------------------
# Stochastic Wind, History, Q-Values & Trajectory Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wind_prob", [0.0, 0.05, 0.20, 0.40])
def test_four_way_wind_probabilities_valid_and_normalized(wind_prob: float) -> None:
    mdp = MDPLanding(size=5, wind_prob=wind_prob)
    valid_states = set(mdp.states)

    for s in mdp.states:
        for a in mdp.actions(s):
            dist = mdp.transition_prob(s, a)
            assert math.isclose(sum(dist.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)
            assert all(ns in valid_states for ns in dist)
            assert all(p >= 0.0 for p in dist.values())


def test_wind_downdraft_at_z1_causes_climb_caution() -> None:
    mdp = MDPLanding(
        size=5,
        default_reward=-0.04,
        crash_reward=-1.0,
        landing_reward=1.0,
        discount=0.95,
        wind_prob=0.30,
    )
    dist = mdp.transition_prob((1, 2, 1), "E")
    assert math.isclose(dist[(2, 2, 1)], 0.70, abs_tol=1e-9)
    assert math.isclose(dist[(1, 2, 0)], 0.075, abs_tol=1e-9)

    policy, _ = policy_iteration(mdp, seed=0)
    # Far edge cell at z=1 should climb (U) under high wind to avoid crash downdrafts
    assert policy[(0, 0, 1)] == "U"


def test_policy_iteration_with_history_and_q_values() -> None:
    mdp = MDPLanding(size=5, discount=0.95, wind_prob=0.0)
    res = policy_iteration_with_history(mdp, seed=0)

    assert res["converged"] is True
    iters = res["iterations"]
    assert len(iters) >= 2
    assert iters[0]["iteration"] == 0
    assert iters[0]["changes_from_prev"] is None
    assert iters[-1]["num_changes"] == 0

    last_u = iters[-1]["utility"]
    last_q = iters[-1]["q_values"]
    q_center = compute_q_values((2, 2, 1), last_u, mdp)
    assert set(q_center.keys()) == set(ALL_ACTIONS)
    assert max(q_center, key=lambda a: q_center[a]) == "D"
    assert last_q[(2, 2, 1)] == q_center


def test_trajectory_discounted_return_matches_utility_in_deterministic_mode() -> None:
    mdp = MDPLanding(size=5, default_reward=-0.04, discount=0.95, wind_prob=0.0)
    policy, U = policy_iteration(mdp, seed=0)

    sim = simulate_trajectory(mdp, policy, start_state=(0, 0, 4), seed=42)
    assert sim["outcome"] == "LANDED"
    assert sim["final_state"] == [2, 2, 0]
    assert sim["wind_drift_count"] == 0
    assert math.isclose(sim["discounted_return"], U[(0, 0, 4)], abs_tol=1e-6)


def test_trajectory_timeout_on_positive_step_reward() -> None:
    mdp = MDPLanding(
        size=3,
        default_reward=0.10,
        crash_reward=-1.0,
        landing_reward=1.0,
        discount=0.95,
        wind_prob=0.0,
    )
    policy, _ = policy_iteration(mdp, seed=0)
    sim = simulate_trajectory(mdp, policy, start_state=(0, 0, 1), max_steps=20, seed=0)
    assert sim["outcome"] == "TIMEOUT"
    assert sim["steps_taken"] == 20


# ---------------------------------------------------------------------------
# FastAPI Endpoint Tests
# ---------------------------------------------------------------------------


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_solve_and_simulate_endpoints() -> None:
    solve_resp = client.post(
        "/api/solve",
        json={
            "size": 5,
            "discount": 0.95,
            "default_reward": -0.04,
            "crash_reward": -1.0,
            "landing_reward": 1.0,
            "wind_prob": 0.20,
            "seed": 0,
        },
    )
    assert solve_resp.status_code == 200
    data = solve_resp.json()
    assert data["size"] == 5
    assert data["landing_zone"] == [2, 2, 0]
    assert data["converged"] is True
    assert len(data["iterations"]) >= 2
    assert "1,2,1" in data["iterations"][-1]["q_values"]

    # Simulate under final converged policy with explicit deterministic sim_seed
    sim_resp = client.post(
        "/api/simulate",
        json={
            "size": 5,
            "discount": 0.95,
            "default_reward": -0.04,
            "crash_reward": -1.0,
            "landing_reward": 1.0,
            "wind_prob": 0.20,
            "seed": 0,
            "start_state": [0, 0, 4],
            "sim_seed": 123,
        },
    )
    assert sim_resp.status_code == 200
    sim_data = sim_resp.json()
    assert sim_data["outcome"] in {"LANDED", "CRASHED", "TIMEOUT"}
    assert sim_data["iteration_index"] == len(data["iterations"]) - 1

    # Simulate under intermediate Iteration 0 policy
    sim_iter0 = client.post(
        "/api/simulate",
        json={
            "size": 5,
            "discount": 0.95,
            "default_reward": -0.04,
            "crash_reward": -1.0,
            "landing_reward": 1.0,
            "wind_prob": 0.0,
            "seed": 0,
            "start_state": [0, 0, 4],
            "iteration_index": 0,
            "sim_seed": 0,
        },
    )
    assert sim_iter0.status_code == 200
    assert sim_iter0.json()["iteration_index"] == 0


def test_validation_errors() -> None:
    # Invalid grid size
    bad_size = client.post("/api/solve", json={"size": 4})
    assert bad_size.status_code == 422

    # Out-of-bounds start_state
    bad_start = client.post(
        "/api/simulate",
        json={"size": 3, "start_state": [3, 0, 1]},
    )
    assert bad_start.status_code == 422

    # Out-of-range iteration_index
    bad_iter = client.post(
        "/api/simulate",
        json={"size": 3, "start_state": [0, 0, 1], "iteration_index": 999},
    )
    assert bad_iter.status_code == 422

    # Invalid landing_zone (z != 0 or out of bounds)
    bad_lz_z = client.post("/api/solve", json={"size": 5, "landing_zone": [2, 2, 1]})
    assert bad_lz_z.status_code == 422

    bad_lz_oob = client.post("/api/solve", json={"size": 3, "landing_zone": [4, 0, 0]})
    assert bad_lz_oob.status_code == 422


def test_custom_landing_zone_solver_and_api() -> None:
    mdp = MDPLanding(size=5, landing_zone=(0, 0, 0))
    assert mdp.landing_zone == (0, 0, 0)
    assert mdp.reward((0, 0, 0)) == 1.0
    assert mdp.reward((2, 2, 0)) == -1.0

    policy, _ = policy_iteration(mdp, seed=0)
    assert policy[(0, 0, 1)] == "D"
    assert policy[(1, 0, 1)] == "W"
    assert policy[(0, 1, 1)] == "S"

    resp = client.post("/api/solve", json={"size": 5, "landing_zone": [0, 4, 0]})
    assert resp.status_code == 200
    data = resp.json()
    assert data["landing_zone"] == [0, 4, 0]
    assert data["iterations"][-1]["policy"]["0,4,1"] == "D"

    sim_resp = client.post(
        "/api/simulate",
        json={
            "size": 5,
            "landing_zone": [0, 4, 0],
            "start_state": [2, 4, 1],
            "sim_seed": 0,
        },
    )
    assert sim_resp.status_code == 200
    assert sim_resp.json()["outcome"] == "LANDED"
    assert sim_resp.json()["final_state"] == [0, 4, 0]

