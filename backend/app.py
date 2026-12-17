"""FastAPI backend for the Drone Landing MDP showcase.

Serves both the stateless JSON solver/simulator endpoints (/api/solve, /api/simulate,
/health) and the static frontend files at /.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.mdp_solver import (
    MDPLanding,
    State,
    policy_iteration_with_history,
    simulate_trajectory,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(
    title="Drone Landing MDP Showcase API",
    version="1.0.0",
)


class MDPParams(BaseModel):
    size: Literal[3, 5, 7] = 5
    discount: float = Field(0.95, ge=0.1, le=0.999)
    default_reward: float = Field(-0.04, ge=-0.50, le=0.20)
    crash_reward: float = Field(-1.0, ge=-10.0, le=0.0)
    landing_reward: float = Field(1.0, ge=0.0, le=10.0)
    wind_prob: float = Field(0.0, ge=0.0, le=0.5)
    seed: int = Field(0, ge=0, le=10_000)
    landing_zone: tuple[int, int, int] | None = None


class SimulateRequest(MDPParams):
    start_state: tuple[int, int, int]
    iteration_index: int | None = None
    sim_seed: int | None = None
    max_steps: int = Field(64, ge=1, le=256)


def _state_key(state: State) -> str:
    return f"{state[0]},{state[1]},{state[2]}"


def _validate_landing_zone(
    landing_zone: tuple[int, int, int] | None, size: int
) -> tuple[int, int, int] | None:
    if landing_zone is None:
        return None
    lx, ly, lz = landing_zone
    if not (0 <= lx < size and 0 <= ly < size and lz == 0):
        raise HTTPException(
            status_code=422,
            detail=f"landing_zone {landing_zone} must be on z=0 within [0, {size - 1}]",
        )
    return (lx, ly, 0)


@lru_cache(maxsize=128)
def _solve_cached(
    size: int,
    discount: float,
    default_reward: float,
    crash_reward: float,
    landing_reward: float,
    wind_prob: float,
    seed: int,
    landing_zone: tuple[int, int, int] | None = None,
) -> tuple[MDPLanding, dict[str, Any]]:
    mdp = MDPLanding(
        size=size,
        default_reward=default_reward,
        crash_reward=crash_reward,
        landing_reward=landing_reward,
        discount=discount,
        wind_prob=wind_prob,
        landing_zone=landing_zone,
    )
    history = policy_iteration_with_history(mdp, seed=seed)
    return mdp, history


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness/readiness endpoint for Cloud Run and local checks."""
    return {"status": "ok"}


@app.post("/api/solve")
def solve(params: MDPParams) -> dict[str, Any]:
    """Solve the MDP via Policy Iteration and return all iteration snapshots."""
    lz = _validate_landing_zone(params.landing_zone, params.size)
    mdp, history = _solve_cached(
        params.size,
        params.discount,
        params.default_reward,
        params.crash_reward,
        params.landing_reward,
        params.wind_prob,
        params.seed,
        lz,
    )

    serialized_iterations: list[dict[str, Any]] = []
    all_utilities: list[float] = []

    for snap in history["iterations"]:
        u_dict = {_state_key(s): round(val, 6) for s, val in snap["utility"].items()}
        all_utilities.extend(snap["utility"].values())
        serialized_iterations.append(
            {
                "iteration": snap["iteration"],
                "policy": {_state_key(s): act for s, act in snap["policy"].items()},
                "utility": u_dict,
                "q_values": {
                    _state_key(s): {a: round(q, 6) for a, q in q_s.items()}
                    for s, q_s in snap["q_values"].items()
                },
                "changes_from_prev": snap["changes_from_prev"],
                "num_changes": snap["num_changes"],
            }
        )

    return {
        "size": mdp.size,
        "landing_zone": list(mdp.landing_zone),
        "terminal_states": {
            _state_key(s): r for s, r in mdp.terminal_states.items()
        },
        "iterations": serialized_iterations,
        "utility_min": round(min(all_utilities), 6) if all_utilities else 0.0,
        "utility_max": round(max(all_utilities), 6) if all_utilities else 0.0,
        "converged": history["converged"],
    }


@app.post("/api/simulate")
def simulate(req: SimulateRequest) -> dict[str, Any]:
    """Simulate a drone flight trajectory under a solved (or intermediate) policy."""
    x, y, z = req.start_state
    if not (0 <= x < req.size and 0 <= y < req.size and 0 <= z < req.size):
        raise HTTPException(
            status_code=422,
            detail=f"start_state {req.start_state} out of bounds for size={req.size}",
        )

    lz = _validate_landing_zone(req.landing_zone, req.size)
    mdp, history = _solve_cached(
        req.size,
        req.discount,
        req.default_reward,
        req.crash_reward,
        req.landing_reward,
        req.wind_prob,
        req.seed,
        lz,
    )
    iterations = history["iterations"]

    if req.iteration_index is None:
        idx = len(iterations) - 1
    else:
        if req.iteration_index < 0 or req.iteration_index >= len(iterations):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"iteration_index {req.iteration_index} out of range "
                    f"[0, {len(iterations) - 1}]"
                ),
            )
        idx = req.iteration_index

    policy = iterations[idx]["policy"]
    sim = simulate_trajectory(
        mdp,
        policy,
        start_state=req.start_state,
        max_steps=req.max_steps,
        seed=req.sim_seed,
    )
    sim["iteration_index"] = idx
    return sim


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
