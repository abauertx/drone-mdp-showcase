# Drone Landing MDP — Interactive 3D Web Showcase

An interactive 3D web application showcasing the **Drone Landing with Policy Iteration** Markov Decision Process (MDP) assignment (`MDP_Programming_Assignment.ipynb`), styled as a **NASA Technical Manual** telemetry workbench.

## Features

- **Exact Assignment Parity:** Runs the Python `MDPLanding`, `policy_evaluation`, and `policy_iteration` solver on a FastAPI backend with 100% test parity against Parts A, B, and C of `MDP_Programming_Assignment.ipynb`.
- **Interactive 3D Airspace (Three.js):** Transparent WebGL cube over a vellum drafting grid with emerald **Landing Zone (`H`)**, signal-red **Crash Zones**, `0.0`-centered diverging utility heatmap nodes, 3D policy arrows, `OrbitControls`, and raycast hover tooltips.
- **Animated 3D Quadcopter & Telemetry HUD:** Click any airborne state (`z ≥ 1`) in 3D or 2D to launch a procedural 3D quadcopter with spinning rotors, progressive trajectory ribbon (cobalt nominal moves, ochre **Wind Drift** segments), and live step-by-step return telemetry.
- **4-Way Stochastic Wind Mode:** Splits `wind_prob` across all 4 perpendicular axes (including `z = 1` downdrafts) so visitors can watch optimal policies climb for clearance over Crash Zones.
- **Synchronized 2D Z-Slice & Bellman `Q(s, a)` Inspector:** Inspect every altitude layer (`z = 0..size-1`) alongside ranked 6-action Bellman lookahead bars, runner-up margins, and wind transition probabilities.
- **Policy Iteration Playback & Curated Presets:** Step through Policy Iteration from the seeded random initial policy (`Iter 0`) to convergence (`Δπ = 0`), fly under intermediate policies, or switch between 5 curated presets (*Default*, *High Wind*, *Impatient γ*, *Expensive Step*, *High-Stakes Crash*).

---

## Architecture

```text
Browser UI (Three.js ES Modules via importmap + 2D Z-Slice + Bellman Q-Inspector)
        │  POST /api/solve   (MDP params + 4-way wind)
        │  POST /api/simulate (start_state, iteration_index, sim_seed)
        ▼
FastAPI Single-Server Backend (backend/app.py)  ──►  Python MDP Solver (backend/mdp_solver.py)
  • Stateless API with lru_cache(maxsize=128)
  • Serves static frontend/ assets at / (zero Node/npm build step)
  • GET /health for GCP Cloud Run probes
```

- Domain vocabulary: [`GLOSSARY.md`](./GLOSSARY.md)
- Architecture Decision Records: [`docs/adr/`](./docs/adr/)

---

## Local Quickstart

```sh
# 1. Create virtual environment & install dependencies
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Launch the showcase
.venv/bin/uvicorn backend.app:app --reload
```

Open **http://127.0.0.1:8000** in your browser.

---

## Running Tests

```sh
# Backend unit, notebook-parity & FastAPI endpoint tests
.venv/bin/pytest -v tests/test_backend.py

# Frontend Playwright E2E, edge-case & responsive QA tests
.venv/bin/pytest -v tests/e2e/test_ui.py
```

---

## GCP Cloud Run Deployment (GitHub Actions)

This repository includes a production `Dockerfile` and `.github/workflows/ci-cd.yml` that runs `ruff` + `pytest` on every PR and deploys `main` to **GCP Cloud Run** using **Workload Identity Federation (WIF)** (no static JSON service account keys).

Configure these GitHub repository **Variables** and **Secrets** to enable automatic deploys on push to `main`:

| Type | Name | Example |
| :--- | :--- | :--- |
| Variable | `GCP_PROJECT_ID` | `my-gcp-project-id` |
| Variable | `GCP_REGION` | `us-central1` |
| Variable | `AR_REPO` | `drone-mdp` |
| Variable | `CLOUD_RUN_SERVICE` | `drone-mdp-showcase` |
| Secret | `GCP_WIF_PROVIDER` | `projects/123456789/locations/global/workloadIdentityPools/github/providers/github` |
| Secret | `GCP_SERVICE_ACCOUNT` | `github-deployer@my-gcp-project-id.iam.gserviceaccount.com` |
