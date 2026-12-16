# Single-Server FastAPI with Zero-Build ES-Module Three.js

We serve both the `/api/*` JSON endpoints and the static `frontend/` assets from a single FastAPI process, loading Three.js via a browser `<script type="importmap">` instead of introducing a Node/Vite/React frontend build pipeline. This keeps local setup to one command (`uvicorn backend.app:app --reload`), keeps the Docker image a single slim Python 3.11 layer for GCP Cloud Run, and avoids maintaining two toolchains for a single-page portfolio showcase.

## Considered Options

- **FastAPI + React/Vite SPA**: Richer component tooling, but adds Node build stages, CORS/proxy config, and extra CI/Docker complexity unnecessary for a single-screen 3D visualization.
- **Pure client-side JS solver (GitHub Pages)**: Zero backend hosting, but abandons the actual Python `MDPLanding` / `policy_iteration` assignment code that is the centerpiece of the portfolio showcase.
