# Drone Landing MDP — Interactive 3D Web Showcase

## Goal Description
Turn your completed **Drone Landing with Policy Iteration** assignment ([MDP_Programming_Assignment.ipynb](file:///Users/andybauer/Library/CloudStorage/OneDrive-Personal/Learning/CompSci/CU-ArtificialIntelligence/Assignments/MDP_Programming_Assignment.ipynb)) into a portfolio-ready interactive web application in a local folder (outside OneDrive to avoid `.venv`/`.git` sync issues, leaving your original assignment notebook untouched):

`/Users/andybauer/projects/drone-mdp-showcase/`

Your exact Python `MDPLanding`, `policy_evaluation`, and `policy_iteration` code will run on a **FastAPI** backend, powering a **Three.js 3D visualization + 2D Z-slice/utility inspector** in the browser where visitors can:
- Adjust MDP parameters (`size`, `discount`, `default_reward`, `crash_reward`, `landing_reward`, `seed`) and immediately re-solve.
- Play back **Policy Iteration** step by step to watch the policy and utilities converge from a random initial policy.
- **Click any 3D cell** (or any cell in the 2D Z-slice grid) to spawn an animated 3D quadcopter drone and watch it follow the policy to the landing pad (or crash!).
- Toggle **Stochastic Wind Mode** to see how non-deterministic transitions change the optimal policy (e.g., flying higher or giving wider clearance around crash zones) and cause occasional wind drift during flight.

---

## Architecture Overview

```mermaid
flowchart LR
    UI["Browser UI (Three.js 3D + 2D Slice Inspector)"]
    API["FastAPI Server (backend/app.py)"]
    MDP["Python MDP Solver (backend/mdp_solver.py)"]

    UI -- "POST /api/solve (MDP params + wind)" --> API
    UI -- "POST /api/simulate (start_state, iter)" --> API
    API --> MDP
    MDP -- "Iteration snapshots (policy, U)" --> API
    MDP -- "Flight trajectory steps" --> API
    API -- "JSON + Static Frontend Files" --> UI
```

> [!NOTE]
> **Single-server design:** FastAPI will serve both the `/api/*` JSON endpoints and the static frontend files (`frontend/`) using `StaticFiles`, and the frontend will load Three.js as native browser ES modules via `<script type="importmap">`. That means **zero Node/npm build step** and a single command (`uvicorn backend.app:app --reload`) to launch the entire showcase.

---

## User Review Required

> [!IMPORTANT]
> **Python Environment Setup:** Your local `/opt/homebrew/bin/python3.11` has `numpy` installed, but does not yet have `fastapi` or `uvicorn`. As part of execution, I will create a local virtual environment (`.venv`) inside `drone-mdp-showcase/` and install `fastapi`, `uvicorn[standard]`, `pydantic`, `pytest`, and `httpx`.

> [!NOTE]
> **Stochastic Wind Model:** When **Stochastic Wind Mode** is off (`wind_prob = 0.0`), `transition_prob(state, action)` is 100% deterministic—identical to your assignment. When enabled (`wind_prob` between `0.05` and `0.40`), the intended action succeeds with probability `1 - wind_prob`, and the remaining `wind_prob` is split equally among the 4 perpendicular drift directions (with boundary-clamping handled by `result()`). Let me know if you'd prefer a different wind model (e.g., horizontal-only drift).

---

## Proposed Changes

All files will be created inside:
`/Users/andybauer/projects/drone-mdp-showcase/`

### Backend (Python + FastAPI)

#### [NEW] `requirements.txt`
Dependencies for running and testing the backend:
- `fastapi`
- `uvicorn[standard]`
- `pydantic`
- `pytest`
- `httpx`

---

#### [NEW] `backend/mdp_solver.py`
Extracts and extends your notebook's MDP implementation while preserving exact assignment compatibility:
- `MDPLanding(size, default_reward=-0.04, crash_reward=-1.0, landing_reward=1.0, discount=0.95, wind_prob=0.0)`:
  - Generates `self.states` as plain Python `(int, int, int)` tuples (fixing the `np.int64` edge case for clean JSON serialization and `is True` checks).
  - Keeps your exact `landing_zone`, `terminal_states`, `actions`, `is_terminal`, `reward`, and `result` logic (with terminal-state guard in `result`).
  - Extends `transition_prob(state, action)` to return `{next_state: 1.0}` when `wind_prob == 0.0`, or a normalized probability distribution over intended + perpendicular drift states when `wind_prob > 0.0`.
- `policy_evaluation(policy, mdp, theta=1e-8, max_iterations=10_000)`:
  - Your exact Part B implementation.
- `policy_iteration_with_history(mdp, theta=1e-8, max_iterations=10_000, seed=0)`:
  - Runs your exact Part C loop and captures each iteration's snapshot:
    ```python
    {
        "iteration": idx,
        "policy": policy_copy,
        "utility": utility_copy,
        "num_changes": changes_in_this_step,
    }
    ```
  - Also exposes a thin `policy_iteration(...)` wrapper returning `(policy, U)` for backwards compatibility with the assignment tests.
- `simulate_trajectory(mdp, policy, start_state, max_steps=64, seed=None)`:
  - Rolls out a drone flight from `start_state` under `policy`, sampling from `mdp.transition_prob(state, action)`.
  - Returns step-by-step records (`state`, `action`, `intended_next`, `actual_next`, `drifted`, `step_reward`) plus summary metrics (`outcome`, `total_reward`, `discounted_return`).

---

#### [NEW] `backend/app.py`
FastAPI application exposing:
- `POST /api/solve`:
  - Validates parameters with Pydantic (`size` restricted to `3`, `5`, or `7` so 3D rendering and solving stay snappy; `discount` in `[0.1, 0.999]`; `wind_prob` in `[0.0, 0.5]`).
  - Runs `policy_iteration_with_history` and serializes state tuples `(x, y, z)` to `"x,y,z"` keys.
  - Returns `size`, `landing_zone`, `terminal_states`, `iterations`, `utility_min`, `utility_max`, and `converged`.
- `POST /api/simulate`:
  - Accepts the MDP parameters, `start_state: [x, y, z]`, optional `iteration_index` (so you can even fly the drone under an *intermediate* non-optimal policy during playback!), and `sim_seed`.
  - Returns the full trajectory and flight summary.
- Static mount at `/` serving `frontend/index.html` and assets.

---

### Frontend (Three.js 3D + 2D Inspector)

#### [NEW] `frontend/index.html`
Semantic, accessible dark-mode mission-control layout with three zones:
1. **Left Sidebar — MDP Parameters & Wind Controls:**
   - Grid Size selector (`3×3×3`, `5×5×5`, `7×7×7`)
   - Range sliders with live numeric readouts for Discount ($\gamma$), Step Reward, Crash Reward, Landing Reward, and Seed
   - **Stochastic Wind Mode** toggle switch + Wind Probability slider (`0%–40%`)
   - Display toggles: Show 3D Policy Arrows, Utility Heatmap, Filter Arrows to Active Z-Slice
2. **Center Viewport — Interactive 3D Cube (Three.js):**
   - Full-height WebGL canvas with orbit/zoom/pan controls (`OrbitControls`), Reset Camera button, and live Flight Telemetry HUD overlay (current `(x, y, z)`, action, wind drift alert, step count, cumulative & discounted return, outcome badge).
   - Bottom **Policy Iteration Playback Bar**: Play / Pause, Previous / Next Iteration, iteration scrubber slider, and policy-changes counter.
3. **Right Sidebar — 2D Z-Slice & Utility Inspector:**
   - Z-level selector (`z = 0` ground plane up to `z = size - 1`) matching `print_policy_slice()` from the notebook.
   - Interactive 2D grid showing each cell's policy arrow (`N/S/E/W/U/D`), exact `U(s)` utility value, and heatmap color. Clicking any cell launches the 3D drone from that exact `(x, y, z)` state.

---

#### [NEW] `frontend/styles.css`
- Aerospace/telemetry dark palette using CSS custom properties, monospace tabular numbers for utilities/coordinates, responsive grid layout (gracefully stacks on smaller screens), accessible focus styles, and `prefers-reduced-motion` support.

---

#### [NEW] `frontend/scene3d.js`
Self-contained Three.js scene controller:
- **Coordinate mapping:** Maps MDP `(x, y, z)` cleanly to Three.js world space (`X = x`, `Y = z` for altitude, `Z = -y` so North `+y` points "into/up" the screen consistently with the 2D slice!).
- **Environment visuals:**
  - Wireframe bounding cube + subtle axis labels (`X`, `Y`, `Z`).
  - Ground plane (`z = 0`): glowing emerald landing pad (`H`) at `landing_zone`, muted crimson hazard tiles on crash states.
  - Non-terminal cells: interactive semi-transparent nodes tinted by utility heatmap (configurable), with 3D directional cones/arrows pointing in the policy direction.
- **Procedural 3D Quadcopter Drone:**
  - Compact 3D drone mesh (central body, 4 diagonal arms, 4 continuously spinning rotors, status LED).
  - Smooth eased cell-to-cell flight animation along the trajectory from `/api/simulate`, leaving a glowing path ribbon behind it (highlighting wind-drift segments in amber if wind pushed it off course!).
- **Interaction:**
  - `Raycaster` hover highlight (with coordinate + utility tooltip) and click-to-launch from any cell in the 3D cube.

---

#### [NEW] `frontend/app.js`
Frontend application controller:
- Manages app state (MDP params, solved iteration history, active `iterationIndex`, active `zLevel`, playback timer, active flight animation).
- Debounces slider changes and calls `POST /api/solve`.
- Updates both the Three.js scene (`scene3d.js`) and the 2D Z-slice grid synchronously when scrubbing iterations, changing `zLevel`, or clicking cells.
- Calls `POST /api/simulate` when a cell is clicked (in 3D or 2D) and drives the drone animation + live telemetry readout.

---

### Documentation & Tests

#### [NEW] `tests/test_backend.py`
Pytest suite covering:
- All visible tests from Part A, Part B, and Part C of your notebook (ensuring 100% parity).
- `policy_iteration_with_history` convergence and snapshot integrity.
- Stochastic wind `transition_prob` (probabilities always sum to `1.0`, valid states only).
- FastAPI `POST /api/solve` and `POST /api/simulate` endpoints via `TestClient`.

#### [NEW] `README.md`
Short, portfolio-friendly README with architecture summary and 2-step quickstart (`pip install` + `uvicorn`).

---

## Verification Plan

### Automated Tests
After creating the virtual environment and installing dependencies, run:
```bash
.venv/bin/pytest -v tests/test_backend.py
```
Expected: All unit and API tests pass, including exact parity with Part A, B, and C notebook assertions.

### Manual & Browser Verification
1. Launch the FastAPI server locally:
   ```bash
   .venv/bin/uvicorn backend.app:app --host 127.0.0.1 --port 8000
   ```
2. Open `http://127.0.0.1:8000` in Chrome (using the browser subagent for visual verification):
   - Confirm the 3D cube, helipad, policy arrows, and 2D Z-slice inspector render cleanly with zero console or network errors.
   - Click a corner cell (e.g., `(0, 0, 4)`) and verify the 3D quadcopter animates smoothly to the landing zone `(2, 2, 0)` and updates the telemetry HUD.
   - Scrub the Policy Iteration playback bar from Iteration 0 to convergence and confirm arrows and utilities update in both 3D and 2D views.
   - Toggle **Stochastic Wind Mode** on, increase wind probability, and verify the policy re-solves and trajectories can show wind drift.
   - Change grid size between `3×3×3` and `5×5×5` and confirm clean re-rendering.
