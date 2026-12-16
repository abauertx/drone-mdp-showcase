/**
 * Drone Landing MDP — Frontend State Controller (M2 & M3: PET-10..PET-16)
 *
 * Manages MDP parameters, curated presets, debounced /api/solve calls,
 * synchronized 3D Three.js viewport, 2D Z-Slice & Bellman Q(s, a) inspector,
 * Policy Iteration playback, and trajectory simulation via /api/simulate.
 */

import { DroneScene3D } from "/scene3d.js";

const ACTION_ARROWS = {
  N: "↑",
  S: "↓",
  E: "→",
  W: "←",
  U: "▲",
  D: "▼",
};

const ACTION_NAMES = {
  N: "N (North)",
  S: "S (South)",
  E: "E (East)",
  W: "W (West)",
  U: "U (Up)",
  D: "D (Down)",
};

const PERPENDICULAR_ACTIONS = {
  N: ["E", "W", "U", "D"],
  S: ["E", "W", "U", "D"],
  E: ["N", "S", "U", "D"],
  W: ["N", "S", "U", "D"],
  U: ["N", "S", "E", "W"],
  D: ["N", "S", "E", "W"],
};

const PRESETS = {
  default: {
    label: "DEFAULT ASSIGNMENT",
    note: "Deterministic transitions matching MDP_Programming_Assignment.ipynb. Click any airborne cell to watch the optimal landing trajectory.",
    params: {
      size: 5,
      discount: 0.95,
      default_reward: -0.04,
      crash_reward: -1.0,
      landing_reward: 1.0,
      wind_prob: 0.0,
      seed: 0,
    },
  },
  high_wind: {
    label: "HIGH WIND CAUTION",
    note: "At 30% 4-way wind, z=1 edge cells climb (U) before moving inward to avoid downward gusts slamming into Crash Zones.",
    params: {
      size: 5,
      discount: 0.95,
      default_reward: -0.04,
      crash_reward: -1.0,
      landing_reward: 1.0,
      wind_prob: 0.30,
      seed: 0,
    },
  },
  impatient: {
    label: "IMPATIENT DRONE (LOW γ)",
    note: "Low discount (γ = 0.55) heavily discounts distant landing rewards—watch how utilities drop steeply away from the center.",
    params: {
      size: 5,
      discount: 0.55,
      default_reward: -0.04,
      crash_reward: -1.0,
      landing_reward: 1.0,
      wind_prob: 0.0,
      seed: 0,
    },
  },
  expensive_step: {
    label: "EXPENSIVE STEP PENALTY",
    note: "High airborne step cost (-0.35) makes fuel burn expensive; far-away cells trade off long detours against immediate risk.",
    params: {
      size: 5,
      discount: 0.95,
      default_reward: -0.35,
      crash_reward: -1.0,
      landing_reward: 1.0,
      wind_prob: 0.0,
      seed: 0,
    },
  },
  high_stakes: {
    label: "HIGH-STAKES CRASH",
    note: "Severe crash penalty (-5.0) paired with 20% wind forces wide altitude clearance over Crash Zones before descending.",
    params: {
      size: 5,
      discount: 0.95,
      default_reward: -0.04,
      crash_reward: -5.0,
      landing_reward: 1.0,
      wind_prob: 0.20,
      seed: 0,
    },
  },
};

export const state = {
  params: { ...PRESETS.default.params },
  activePreset: "default",
  windEnabled: false,
  display: {
    showArrows: true,
    showHeatmap: true,
    sliceOnly: false,
  },
  solveData: null,
  iterationIndex: 0,
  zLevel: 1,
  pinnedState: [1, 2, 1],
  hoveredState: null,
  playbackTimer: null,
  lastSimulation: null,
  sceneController: null, // Wired in M3 (scene3d.js)
};

// DOM references
const el = {
  convBadge: document.getElementById("convergence-badge"),
  convText: document.getElementById("convergence-text"),
  btnResetCam: document.getElementById("btn-reset-cam"),
  btnBellmanModal: document.getElementById("btn-bellman-modal"),
  btnCloseModal: document.getElementById("btn-close-modal"),
  bellmanModal: document.getElementById("bellman-modal"),

  presetButtons: document.getElementById("preset-buttons"),
  presetNoteTitle: document.getElementById("preset-note-title"),
  presetNoteBody: document.getElementById("preset-note-body"),

  sizeSelector: document.getElementById("size-selector"),
  sliderDiscount: document.getElementById("slider-discount"),
  valDiscount: document.getElementById("val-discount"),
  sliderStepReward: document.getElementById("slider-step-reward"),
  valStepReward: document.getElementById("val-step-reward"),
  sliderCrashReward: document.getElementById("slider-crash-reward"),
  valCrashReward: document.getElementById("val-crash-reward"),
  sliderLandingReward: document.getElementById("slider-landing-reward"),
  valLandingReward: document.getElementById("val-landing-reward"),
  sliderSeed: document.getElementById("slider-seed"),
  valSeed: document.getElementById("val-seed"),

  toggleWind: document.getElementById("toggle-wind"),
  windProbGroup: document.getElementById("wind-prob-group"),
  sliderWindProb: document.getElementById("slider-wind-prob"),
  valWindProb: document.getElementById("val-wind-prob"),

  toggleArrows: document.getElementById("toggle-arrows"),
  toggleHeatmap: document.getElementById("toggle-heatmap"),
  toggleSliceOnly: document.getElementById("toggle-slice-only"),

  plateLabel: document.getElementById("plate-label"),
  hudOutcome: document.getElementById("hud-outcome"),
  hudPos: document.getElementById("hud-pos"),
  hudAction: document.getElementById("hud-action"),
  hudSteps: document.getElementById("hud-steps"),
  hudCumReturn: document.getElementById("hud-cum-return"),
  hudDiscReturn: document.getElementById("hud-disc-return"),
  hudWindAlert: document.getElementById("hud-wind-alert"),
  hudTerminalHint: document.getElementById("hud-terminal-hint"),

  btnPrevIter: document.getElementById("btn-prev-iter"),
  btnPlayIter: document.getElementById("btn-play-iter"),
  btnNextIter: document.getElementById("btn-next-iter"),
  sliderIter: document.getElementById("slider-iter"),
  valIter: document.getElementById("val-iter"),
  valChanges: document.getElementById("val-changes"),

  zTabs: document.getElementById("z-tabs"),
  sliceGrid: document.getElementById("slice-grid"),

  qStateBadge: document.getElementById("q-state-badge"),
  qReward: document.getElementById("q-reward"),
  qUtility: document.getElementById("q-utility"),
  qPolicy: document.getElementById("q-policy"),
  qBars: document.getElementById("q-bars"),
  qMargin: document.getElementById("q-margin"),
  qTransitions: document.getElementById("q-transitions"),
  qTransitionsTitle: document.getElementById("q-transitions-title"),
  qTransitionsBody: document.getElementById("q-transitions-body"),
};

function stateKey(s) {
  return `${s[0]},${s[1]},${s[2]}`;
}

function fmtSigned(num, digits = 2) {
  const fixed = Number(num).toFixed(digits);
  return num > 0 ? `+${fixed}` : fixed;
}

function stepResult(s, action, size) {
  let [x, y, z] = s;
  if (z === 0 || !action) return [x, y, z];
  if (action === "N") y += 1;
  else if (action === "S") y -= 1;
  else if (action === "E") x += 1;
  else if (action === "W") x -= 1;
  else if (action === "U") z += 1;
  else if (action === "D") z -= 1;
  if (x >= 0 && x < size && y >= 0 && y < size && z >= 0 && z < size) {
    return [x, y, z];
  }
  return [s[0], s[1], s[2]];
}

function computeTransitions(s, action, size, windProb) {
  if (s[2] === 0 || !action || windProb === 0) {
    return [[stepResult(s, action, size), 1.0]];
  }
  const map = new Map();
  const add = (ns, p) => {
    const k = stateKey(ns);
    map.set(k, { s: ns, p: (map.get(k)?.p || 0) + p });
  };
  add(stepResult(s, action, size), 1 - windProb);
  const driftP = windProb / 4;
  for (const perp of PERPENDICULAR_ACTIONS[action]) {
    add(stepResult(s, perp, size), driftP);
  }
  return Array.from(map.values())
    .sort((a, b) => b.p - a.p)
    .map((entry) => [entry.s, entry.p]);
}

function heatmapBackground(uVal, uMin, uMax) {
  if (uVal < 0) {
    const denom = Math.max(Math.abs(uMin), 1e-6);
    const ratio = Math.min(1, Math.abs(uVal) / denom);
    return `rgba(200, 35, 28, ${(0.06 + ratio * 0.22).toFixed(3)})`;
  }
  const denom = Math.max(uMax, 1e-6);
  const ratio = Math.min(1, uVal / denom);
  return `rgba(29, 78, 216, ${(0.04 + ratio * 0.20).toFixed(3)})`;
}

// ==================== SYNC CONTROLS FROM STATE ====================

function syncControlsUI() {
  const p = state.params;
  el.sliderDiscount.value = String(p.discount);
  el.valDiscount.textContent = p.discount.toFixed(p.discount >= 0.99 ? 3 : 2);

  el.sliderStepReward.value = String(p.default_reward);
  el.valStepReward.textContent = fmtSigned(p.default_reward, 2);

  el.sliderCrashReward.value = String(p.crash_reward);
  el.valCrashReward.textContent = fmtSigned(p.crash_reward, 2);

  el.sliderLandingReward.value = String(p.landing_reward);
  el.valLandingReward.textContent = fmtSigned(p.landing_reward, 2);

  el.sliderSeed.value = String(p.seed);
  el.valSeed.textContent = String(p.seed);

  state.windEnabled = p.wind_prob > 0;
  el.toggleWind.checked = state.windEnabled;
  const pct = Math.round(p.wind_prob * 100);
  el.sliderWindProb.value = String(pct);
  el.sliderWindProb.disabled = !state.windEnabled;
  el.windProbGroup.classList.toggle("is-disabled", !state.windEnabled);
  el.valWindProb.textContent = `${pct}%`;

  el.toggleArrows.checked = state.display.showArrows;
  el.toggleHeatmap.checked = state.display.showHeatmap;
  el.toggleSliceOnly.checked = state.display.sliceOnly;

  el.sizeSelector.querySelectorAll(".seg-btn").forEach((btn) => {
    const active = Number(btn.dataset.size) === p.size;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });

  el.presetButtons.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.preset === state.activePreset);
  });

  if (state.activePreset && PRESETS[state.activePreset]) {
    el.presetNoteTitle.textContent = `NOTE // ${PRESETS[state.activePreset].label}`;
    el.presetNoteBody.textContent = PRESETS[state.activePreset].note;
  } else {
    el.presetNoteTitle.textContent = "NOTE // CUSTOM PARAMETERS";
    el.presetNoteBody.textContent =
      "Custom MDP configuration active. Click any preset above to reset to a curated scenario.";
  }

  el.plateLabel.textContent = `PLATE 01 // 3D STATE SPACE (${p.size}×${p.size}×${p.size}) · ISOMETRIC PROJECTION`;
}

// ==================== API CALLS ====================

let solveDebounce = null;
let solveSeq = 0;

function scheduleSolve(delayMs = 140) {
  clearTimeout(solveDebounce);
  solveDebounce = setTimeout(() => {
    runSolve();
  }, delayMs);
}

async function runSolve() {
  stopPlayback();
  if (state.sceneController) state.sceneController.cancelFlight();
  const reqId = ++solveSeq;
  el.convBadge.classList.remove("status-stamp--warn");
  el.convText.textContent = "SOLVING...";

  try {
    const resp = await fetch("/api/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.params),
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const data = await resp.json();
    if (reqId !== solveSeq) return; // Ignore stale response

    state.solveData = data;
    state.iterationIndex = data.iterations.length - 1;

    // Keep zLevel and pinnedState valid after grid size changes
    if (state.zLevel >= data.size) state.zLevel = Math.min(1, data.size - 1);
    const mid = Math.floor(data.size / 2);
    if (
      state.pinnedState[0] >= data.size ||
      state.pinnedState[1] >= data.size ||
      state.pinnedState[2] >= data.size
    ) {
      state.pinnedState = [Math.max(0, mid - 1), mid, Math.min(1, data.size - 1)];
    }

    renderConvergenceBadge();
    renderZTabs();
    renderPlaybackBar();
    renderSliceGrid();
    renderQInspector(state.hoveredState || state.pinnedState);
    resetTelemetryHUD();

    if (state.sceneController) {
      state.sceneController.syncFromApp(state);
    }
  } catch (err) {
    el.convBadge.classList.add("status-stamp--warn");
    el.convText.textContent = "SOLVE ERROR";
    console.error("Failed to solve MDP:", err);
  }
}

export async function launchDroneFrom(startState) {
  if (!state.solveData) return;
  const [x, y, z] = startState;
  state.pinnedState = [x, y, z];
  renderSliceGrid();
  renderQInspector(state.pinnedState);

  if (z === 0) {
    el.hudTerminalHint.classList.remove("is-hidden");
    el.hudWindAlert.classList.add("is-hidden");
    return;
  }
  el.hudTerminalHint.classList.add("is-hidden");

  const payload = {
    ...state.params,
    start_state: [x, y, z],
    iteration_index: state.iterationIndex,
    // Fresh random seed per UI launch when wind is active; deterministic when wind == 0
    sim_seed: state.params.wind_prob > 0 ? Math.floor(Math.random() * 1_000_000) : 0,
  };

  try {
    const resp = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const sim = await resp.json();
    state.lastSimulation = sim;

    if (state.sceneController) {
      renderTelemetryInFlight(sim.start_state, sim.initial_reward);
      state.sceneController.playTrajectory(sim);
    } else {
      renderTelemetryHUD(sim);
    }
  } catch (err) {
    console.error("Failed to simulate trajectory:", err);
  }
}

// ==================== RENDERERS ====================

function currentSnapshot() {
  if (!state.solveData) return null;
  return state.solveData.iterations[state.iterationIndex];
}

function renderConvergenceBadge() {
  const data = state.solveData;
  if (!data) return;
  const total = data.iterations.length;
  if (data.converged) {
    el.convBadge.classList.remove("status-stamp--warn");
    el.convText.textContent = `CONVERGED · ${total} ITERS`;
  } else {
    el.convBadge.classList.add("status-stamp--warn");
    el.convText.textContent = `NOT CONVERGED (${total} CAP)`;
  }
}

function renderPlaybackBar() {
  const data = state.solveData;
  if (!data) return;
  const maxIdx = data.iterations.length - 1;
  const snap = currentSnapshot();
  el.sliderIter.max = String(maxIdx);
  el.sliderIter.value = String(state.iterationIndex);
  el.valIter.textContent = `ITER ${state.iterationIndex} / ${maxIdx}`;
  el.valChanges.textContent = `Δπ = ${snap.num_changes}`;
}

function renderZTabs() {
  const size = state.solveData ? state.solveData.size : state.params.size;
  el.zTabs.innerHTML = "";
  for (let z = 0; z < size; z += 1) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `seg-btn${z === state.zLevel ? " is-active" : ""}`;
    btn.textContent = `z=${z}`;
    btn.setAttribute("role", "tab");
    btn.setAttribute("aria-selected", String(z === state.zLevel));
    btn.addEventListener("click", () => {
      state.zLevel = z;
      renderZTabs();
      renderSliceGrid();
      if (state.sceneController) state.sceneController.syncFromApp(state);
    });
    el.zTabs.appendChild(btn);
  }
}

function renderSliceGrid() {
  const data = state.solveData;
  const snap = currentSnapshot();
  if (!data || !snap) return;

  const size = data.size;
  const z = state.zLevel;
  const [lx, ly, lz] = data.landing_zone;
  const activeSel = state.pinnedState;

  el.sliceGrid.style.gridTemplateColumns = `repeat(${size}, minmax(0, 1fr))`;
  el.sliceGrid.innerHTML = "";

  // Match print_policy_slice(): y descending (North at top), x left-to-right (East at right)
  for (let y = size - 1; y >= 0; y -= 1) {
    for (let x = 0; x < size; x += 1) {
      const k = stateKey([x, y, z]);
      const uVal = snap.utility[k];
      const act = snap.policy[k];
      const isLanding = x === lx && y === ly && z === lz;
      const isCrash = z === 0 && !isLanding;
      const isSelected = activeSel[0] === x && activeSel[1] === y && activeSel[2] === z;

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "slice-cell";
      btn.dataset.state = k;
      if (isSelected) btn.classList.add("is-selected");
      if (isLanding) {
        btn.classList.add("slice-cell--landing");
      } else if (isCrash) {
        btn.classList.add("slice-cell--crash");
      } else if (state.display.showHeatmap) {
        btn.style.background = heatmapBackground(uVal, data.utility_min, data.utility_max);
      }

      const actSpan = document.createElement("span");
      actSpan.className = "slice-cell__action";
      if (isLanding) {
        actSpan.textContent = "H";
        actSpan.classList.add("text-emerald");
      } else if (isCrash) {
        actSpan.textContent = "✕";
        actSpan.classList.add("text-crimson");
      } else {
        actSpan.textContent = `${ACTION_ARROWS[act] || ""} ${act || "—"}`;
        if (act === "D" && x === lx && y === ly && z === 1) {
          actSpan.classList.add("text-emerald");
        }
      }

      const utilSpan = document.createElement("span");
      utilSpan.className = "slice-cell__util";
      utilSpan.textContent = Number(uVal).toFixed(2);

      btn.appendChild(actSpan);
      btn.appendChild(utilSpan);
      btn.title = `State (${x}, ${y}, ${z}) · U=${uVal.toFixed(3)} · π=${act ?? "Terminal"}`;

      btn.addEventListener("mouseenter", () => {
        state.hoveredState = [x, y, z];
        renderQInspector(state.hoveredState);
        if (state.sceneController) state.sceneController.highlightCell([x, y, z]);
      });
      btn.addEventListener("mouseleave", () => {
        state.hoveredState = null;
        renderQInspector(state.pinnedState);
        if (state.sceneController) state.sceneController.highlightCell(null);
      });
      btn.addEventListener("click", () => {
        launchDroneFrom([x, y, z]);
      });

      el.sliceGrid.appendChild(btn);
    }
  }
}

export function renderQInspector(targetState) {
  const data = state.solveData;
  const snap = currentSnapshot();
  if (!data || !snap || !targetState) return;

  const [x, y, z] = targetState;
  const k = stateKey(targetState);
  const uVal = snap.utility[k];
  const act = snap.policy[k];
  const isTerminal = z === 0;
  const rVal = isTerminal ? data.terminal_states[k] : state.params.default_reward;

  el.qStateBadge.textContent = `(${x}, ${y}, ${z})`;
  el.qReward.textContent = fmtSigned(rVal, 2);
  el.qUtility.textContent = fmtSigned(uVal, 3);
  el.qUtility.className = `bellman-stat__val mono-val ${uVal >= 0 ? "text-emerald" : "text-crimson"}`;
  el.qPolicy.textContent = isTerminal ? "TERMINAL" : `${act} (${ACTION_ARROWS[act]})`;

  el.qBars.innerHTML = "";
  if (isTerminal) {
    el.qMargin.textContent = "Terminal ground state — no outgoing actions.";
    el.qTransitions.classList.add("is-hidden");
    return;
  }

  const qMap = snap.q_values[k] || {};
  const ranked = Object.entries(qMap).sort((a, b) => b[1] - a[1]);
  const maxAbs = Math.max(...ranked.map(([, v]) => Math.abs(v)), 0.01);
  const bestVal = ranked[0]?.[1] ?? 0;
  const runnerUpVal = ranked[1]?.[1] ?? bestVal;

  ranked.forEach(([a, val], idx) => {
    const isBest = a === act || idx === 0;
    const isNeg = val < 0;
    const pct = Math.max(4, Math.min(100, (Math.abs(val) / maxAbs) * 100));

    const row = document.createElement("div");
    row.className = "q-bar-row";

    const lbl = document.createElement("span");
    lbl.className = `q-bar-label${isBest ? " is-best" : ""}`;
    lbl.textContent = `${a} ${ACTION_ARROWS[a]}`;

    const track = document.createElement("div");
    track.className = "q-bar-track";
    const fill = document.createElement("div");
    fill.className = `q-bar-fill${isBest ? " q-bar-fill--best" : isNeg ? " q-bar-fill--neg" : ""}`;
    fill.style.width = `${pct.toFixed(1)}%`;
    track.appendChild(fill);

    const vSpan = document.createElement("span");
    vSpan.className = `q-bar-val${isBest ? " is-best" : isNeg ? " q-bar-val--neg" : ""}`;
    vSpan.textContent = `${fmtSigned(val, 3)}${isBest ? " ★" : ""}`;

    row.appendChild(lbl);
    row.appendChild(track);
    row.appendChild(vSpan);
    el.qBars.appendChild(row);
  });

  const margin = bestVal - runnerUpVal;
  el.qMargin.textContent = `Best action margin over runner-up: +${margin.toFixed(4)}`;

  if (state.params.wind_prob > 0 && act) {
    const transitions = computeTransitions(targetState, act, data.size, state.params.wind_prob);
    const windPct = Math.round(state.params.wind_prob * 100);
    el.qTransitionsTitle.textContent = `TRANSITIONS // ACTION ${act} (WIND ${windPct}%)`;
    el.qTransitionsBody.textContent = transitions
      .map(([ns, p]) => `P(${ns[0]},${ns[1]},${ns[2]})=${p.toFixed(2)}`)
      .join(" · ");
    el.qTransitions.classList.remove("is-hidden");
  } else {
    el.qTransitions.classList.add("is-hidden");
  }
}

function resetTelemetryHUD() {
  el.hudOutcome.textContent = "READY";
  el.hudOutcome.className = "outcome-stamp outcome-stamp--idle";
  el.hudPos.textContent = "—";
  el.hudAction.textContent = "—";
  el.hudSteps.textContent = "0";
  el.hudCumReturn.textContent = "—";
  el.hudDiscReturn.textContent = "—";
  el.hudWindAlert.classList.add("is-hidden");
  el.hudTerminalHint.classList.add("is-hidden");
}

function renderTelemetryInFlight(startState, initialReward) {
  el.hudOutcome.textContent = "IN FLIGHT";
  el.hudOutcome.className = "outcome-stamp outcome-stamp--idle";
  el.hudPos.textContent = `(${startState[0]}, ${startState[1]}, ${startState[2]})`;
  el.hudAction.textContent = "LAUNCH";
  el.hudSteps.textContent = "0";
  el.hudCumReturn.textContent = fmtSigned(initialReward, 3);
  el.hudCumReturn.className = `mono-val ${initialReward >= 0 ? "text-emerald" : "text-crimson"}`;
  el.hudDiscReturn.textContent = fmtSigned(initialReward, 3);
  el.hudDiscReturn.className = `mono-val ${initialReward >= 0 ? "text-emerald" : "text-crimson"}`;
  el.hudWindAlert.classList.add("is-hidden");
}

function renderTelemetryStep({ step, stepsTaken, cumReturn, discReturn, driftCount, firstDriftStep }) {
  const [nx, ny, nz] = step.actual_next;
  el.hudPos.textContent = `(${nx}, ${ny}, ${nz})`;
  el.hudAction.textContent = ACTION_NAMES[step.action] || step.action;
  el.hudSteps.textContent = String(stepsTaken);
  el.hudCumReturn.textContent = fmtSigned(cumReturn, 3);
  el.hudCumReturn.className = `mono-val ${cumReturn >= 0 ? "text-emerald" : "text-crimson"}`;
  el.hudDiscReturn.textContent = fmtSigned(discReturn, 3);
  el.hudDiscReturn.className = `mono-val ${discReturn >= 0 ? "text-emerald" : "text-crimson"}`;

  if (driftCount > 0) {
    const label = driftCount === 1 ? "Event" : "Events";
    el.hudWindAlert.textContent = `▲ ${driftCount} Wind Drift ${label} (First: Step ${firstDriftStep})`;
    el.hudWindAlert.classList.remove("is-hidden");
  }
}

export function renderTelemetryHUD(sim) {
  const outcome = sim.outcome;
  el.hudOutcome.textContent = outcome;
  el.hudOutcome.className = `outcome-stamp ${
    outcome === "LANDED"
      ? "outcome-stamp--landed"
      : outcome === "CRASHED"
      ? "outcome-stamp--crashed"
      : "outcome-stamp--timeout"
  }`;

  const [fx, fy, fz] = sim.final_state;
  const lastStep = sim.steps[sim.steps.length - 1];
  el.hudPos.textContent = `(${fx}, ${fy}, ${fz})`;
  el.hudAction.textContent = lastStep ? ACTION_NAMES[lastStep.action] || lastStep.action : "—";
  el.hudSteps.textContent = String(sim.steps_taken);

  el.hudCumReturn.textContent = fmtSigned(sim.total_reward, 3);
  el.hudCumReturn.className = `mono-val ${sim.total_reward >= 0 ? "text-emerald" : "text-crimson"}`;
  el.hudDiscReturn.textContent = fmtSigned(sim.discounted_return, 3);
  el.hudDiscReturn.className = `mono-val ${sim.discounted_return >= 0 ? "text-emerald" : "text-crimson"}`;

  if (sim.wind_drift_count > 0) {
    const firstDrift = sim.steps.find((st) => st.drifted);
    const label = sim.wind_drift_count === 1 ? "Event" : "Events";
    el.hudWindAlert.textContent = `▲ ${sim.wind_drift_count} Wind Drift ${label} (First: Step ${firstDrift.step})`;
    el.hudWindAlert.classList.remove("is-hidden");
  } else {
    el.hudWindAlert.classList.add("is-hidden");
  }
}

// ==================== PLAYBACK CONTROLS ====================

function setIteration(idx) {
  if (!state.solveData) return;
  const maxIdx = state.solveData.iterations.length - 1;
  state.iterationIndex = Math.max(0, Math.min(maxIdx, idx));
  renderPlaybackBar();
  renderSliceGrid();
  renderQInspector(state.hoveredState || state.pinnedState);
  if (state.sceneController) state.sceneController.syncFromApp(state);
}

function stopPlayback() {
  if (state.playbackTimer) {
    clearInterval(state.playbackTimer);
    state.playbackTimer = null;
  }
  el.btnPlayIter.textContent = "▶ PLAY";
}

function togglePlayback() {
  if (!state.solveData) return;
  if (state.playbackTimer) {
    stopPlayback();
    return;
  }
  const maxIdx = state.solveData.iterations.length - 1;
  if (state.iterationIndex >= maxIdx) {
    setIteration(0);
  }
  el.btnPlayIter.textContent = "❚❚ PAUSE";
  state.playbackTimer = setInterval(() => {
    if (state.iterationIndex >= maxIdx) {
      stopPlayback();
      return;
    }
    setIteration(state.iterationIndex + 1);
  }, 650);
}

// ==================== EVENT WIRING ====================

function bindEvents() {
  // Presets
  el.presetButtons.addEventListener("click", (e) => {
    const btn = e.target.closest(".preset-btn");
    if (!btn) return;
    const key = btn.dataset.preset;
    if (!PRESETS[key]) return;
    state.activePreset = key;
    state.params = { ...PRESETS[key].params };
    if (state.params.size === 7) state.display.sliceOnly = true;
    syncControlsUI();
    scheduleSolve(0);
  });

  // Grid size
  el.sizeSelector.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    const size = Number(btn.dataset.size);
    if (size === state.params.size) return;
    state.activePreset = null;
    state.params.size = size;
    if (size === 7) state.display.sliceOnly = true;
    syncControlsUI();
    scheduleSolve(0);
  });

  // Sliders
  const bindSlider = (input, key, parseFn) => {
    input.addEventListener("input", () => {
      state.activePreset = null;
      state.params[key] = parseFn(input.value);
      syncControlsUI();
      scheduleSolve(140);
    });
  };
  bindSlider(el.sliderDiscount, "discount", parseFloat);
  bindSlider(el.sliderStepReward, "default_reward", parseFloat);
  bindSlider(el.sliderCrashReward, "crash_reward", parseFloat);
  bindSlider(el.sliderLandingReward, "landing_reward", parseFloat);
  bindSlider(el.sliderSeed, "seed", (v) => parseInt(v, 10));

  // Wind toggle & slider
  el.toggleWind.addEventListener("change", () => {
    state.activePreset = null;
    state.windEnabled = el.toggleWind.checked;
    if (state.windEnabled && state.params.wind_prob === 0) {
      state.params.wind_prob = 0.20;
    } else if (!state.windEnabled) {
      state.params.wind_prob = 0.0;
    }
    syncControlsUI();
    scheduleSolve(0);
  });

  el.sliderWindProb.addEventListener("input", () => {
    state.activePreset = null;
    const pct = parseInt(el.sliderWindProb.value, 10);
    state.params.wind_prob = pct / 100;
    syncControlsUI();
    scheduleSolve(140);
  });

  // Display toggles
  el.toggleArrows.addEventListener("change", () => {
    state.display.showArrows = el.toggleArrows.checked;
    if (state.sceneController) state.sceneController.syncFromApp(state);
  });
  el.toggleHeatmap.addEventListener("change", () => {
    state.display.showHeatmap = el.toggleHeatmap.checked;
    renderSliceGrid();
    if (state.sceneController) state.sceneController.syncFromApp(state);
  });
  el.toggleSliceOnly.addEventListener("change", () => {
    state.display.sliceOnly = el.toggleSliceOnly.checked;
    if (state.sceneController) state.sceneController.syncFromApp(state);
  });

  // Playback controls
  el.btnPrevIter.addEventListener("click", () => {
    stopPlayback();
    setIteration(state.iterationIndex - 1);
  });
  el.btnNextIter.addEventListener("click", () => {
    stopPlayback();
    setIteration(state.iterationIndex + 1);
  });
  el.btnPlayIter.addEventListener("click", togglePlayback);
  el.sliderIter.addEventListener("input", () => {
    stopPlayback();
    setIteration(parseInt(el.sliderIter.value, 10));
  });

  // Header buttons
  el.btnResetCam.addEventListener("click", () => {
    if (state.sceneController) state.sceneController.resetCamera();
  });
  el.btnBellmanModal.addEventListener("click", () => {
    el.bellmanModal.showModal();
  });
  el.btnCloseModal.addEventListener("click", () => {
    el.bellmanModal.close();
  });
  el.bellmanModal.addEventListener("click", (e) => {
    if (e.target === el.bellmanModal) el.bellmanModal.close();
  });
}

// Initialize Three.js 3D viewport
const viewportEl = document.getElementById("viewport-3d");
if (viewportEl) {
  try {
    state.sceneController = new DroneScene3D(viewportEl, {
      onHoverState: (hovered) => {
        state.hoveredState = hovered;
        renderQInspector(hovered || state.pinnedState);
      },
      onClickState: (clicked) => {
        if (clicked[2] !== state.zLevel) {
          state.zLevel = clicked[2];
          renderZTabs();
        }
        launchDroneFrom(clicked);
      },
      onFlightStep: (progress) => {
        renderTelemetryStep(progress);
      },
      onFlightComplete: (sim) => {
        renderTelemetryHUD(sim);
      },
    });
  } catch (err) {
    console.warn("WebGL 3D scene unavailable, falling back to 2D inspector:", err);
  }
}

// Initialize
syncControlsUI();
bindEvents();
runSolve();
