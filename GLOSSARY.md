# Drone Landing MDP

Interactive 3D visualization and solver for a cubic Markov Decision Process modeling autonomous drone landing under deterministic and stochastic dynamics.

## Language

**State**:
A discrete three-dimensional coordinate `(x, y, z)` inside the cubic airspace where `0 <= x, y, z < size`.
_Avoid_: Cell, node, voxel

**Landing Zone**:
The single center ground **State** `(size // 2, size // 2, 0)` where a **Trajectory** succeeds and earns the positive landing reward.
_Avoid_: Landing pad, helipad, goal tile

**Crash Zone**:
Any terminal ground **State** (`z == 0`) other than the **Landing Zone**, incurring the negative crash penalty.
_Avoid_: Hazard tile, lava, fail state

**Step Reward**:
The immediate reward `R(s)` received in any non-terminal airborne **State** (`z >= 1`).
_Avoid_: Default reward, living cost

**Policy**:
A deterministic mapping `π` assigning one movement action (`N`, `S`, `E`, `W`, `U`, `D`) to every airborne **State** and `None` to every terminal ground **State**.
_Avoid_: Strategy, plan

**Utility**:
The expected discounted return `U(s)` obtained by starting in a **State** and following a **Policy** thereafter.
_Avoid_: Value, score

**Action-Value**:
The one-step Bellman lookahead score `Q(s, a)` for taking a specific action in a **State** and then following the current **Policy**.
_Avoid_: Lookahead score, Q-score

**Wind Drift**:
A stochastic off-axis transition in which an intended move is deflected orthogonally along one of the four perpendicular directions, clamped at grid boundaries.
_Avoid_: Gust, noise, slip

**Trajectory**:
A simulated sequence of **States**, actions, **Wind Drift** events, and rewards starting from an airborne **State** and ending at a **Landing Zone**, a **Crash Zone**, or a `TIMEOUT` step cap.
_Avoid_: Flight path, rollout, episode
