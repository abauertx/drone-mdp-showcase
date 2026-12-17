/**
 * Drone Landing MDP — Interactive Three.js 3D Scene Controller (M3: PET-14, PET-15, PET-16)
 *
 * Renders the cubic MDP state space on a transparent WebGL canvas over the
 * NASA Technical Manual Light vellum drafting backdrop, with:
 * - Wireframe bounding cube & axis labels (+X East, +Y North, +Z Altitude)
 * - Emerald Landing Zone (H) & Signal Red Crash Zones on z = 0
 * - 0.0-centered diverging utility heatmap nodes & 3D directional policy arrows
 * - Raycaster hover tooltip + click-to-launch (distinguished from orbit drags)
 * - Procedural 3D quadcopter with spinning rotors & progressive cobalt/ochre flight ribbon
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const CELL_SPACING = 1.25;

const COLORS = {
  ink: 0x181a1f,
  cobalt: 0x1d4ed8,
  emerald: 0x047857,
  crimson: 0xc8231c,
  ochre: 0xb45309,
  paper: 0xfaf8f3,
  neutral: 0x64748b,
};

const ACTION_DIRS = {
  N: new THREE.Vector3(0, 0, -1),
  S: new THREE.Vector3(0, 0, 1),
  E: new THREE.Vector3(1, 0, 0),
  W: new THREE.Vector3(-1, 0, 0),
  U: new THREE.Vector3(0, 1, 0),
  D: new THREE.Vector3(0, -1, 0),
};

const UP_VEC = new THREE.Vector3(0, 1, 0);

function makeTextSprite(text, { color = "#4b5262", font = "700 28px 'JetBrains Mono', monospace", bg = null } = {}) {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (bg) {
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  ctx.font = font;
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, canvas.width / 2, canvas.height / 2);

  const texture = new THREE.CanvasTexture(canvas);
  texture.needsUpdate = true;
  const material = new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(1.8, 0.45, 1);
  return sprite;
}

function makeHelipadTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgba(4, 120, 87, 0.22)";
  ctx.fillRect(0, 0, 128, 128);
  ctx.strokeStyle = "#047857";
  ctx.lineWidth = 8;
  ctx.strokeRect(6, 6, 116, 116);
  ctx.font = "700 72px 'JetBrains Mono', monospace";
  ctx.fillStyle = "#047857";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("H", 64, 67);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function disposeObject3D(obj) {
  obj.traverse((child) => {
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      if (Array.isArray(child.material)) {
        child.material.forEach((m) => {
          if (m.map) m.map.dispose();
          m.dispose();
        });
      } else {
        if (child.material.map) child.material.map.dispose();
        child.material.dispose();
      }
    }
  });
}

export class DroneScene3D {
  constructor(container, callbacks = {}) {
    this.container = container;
    this.onHoverState = callbacks.onHoverState || (() => {});
    this.onClickState = callbacks.onClickState || (() => {});
    this.onFlightStep = callbacks.onFlightStep || (() => {});
    this.onFlightComplete = callbacks.onFlightComplete || (() => {});

    this.size = 5;
    this.landingZoneKey = null;
    this.currentAppState = null;
    this.reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    // Scene & Renderer
    this.scene = new THREE.Scene();
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x000000, 0);

    const width = container.clientWidth || 800;
    const height = container.clientHeight || 600;
    this.renderer.setSize(width, height);

    container.innerHTML = "";
    container.appendChild(this.renderer.domElement);

    // Floating 3D hover tooltip
    this.tooltipEl = document.createElement("div");
    this.tooltipEl.className = "tooltip-3d is-hidden";
    container.appendChild(this.tooltipEl);

    // Camera & OrbitControls
    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 200);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 32;

    // Lighting (clean daylight drafting studio)
    const ambient = new THREE.AmbientLight(0xffffff, 0.85);
    const dirLight = new THREE.DirectionalLight(0xffffff, 0.65);
    dirLight.position.set(10, 18, 12);
    this.scene.add(ambient, dirLight);

    // Scene groups
    this.gridGroup = new THREE.Group();
    this.cellsGroup = new THREE.Group();
    this.arrowsGroup = new THREE.Group();
    this.sliceFrameGroup = new THREE.Group();
    this.flightGroup = new THREE.Group();
    this.scene.add(
      this.gridGroup,
      this.cellsGroup,
      this.arrowsGroup,
      this.sliceFrameGroup,
      this.flightGroup
    );

    // Highlight ring for hovered/selected cell
    const ringGeo = new THREE.TorusGeometry(0.32, 0.035, 10, 28);
    const ringMat = new THREE.MeshBasicMaterial({ color: COLORS.cobalt });
    this.highlightRing = new THREE.Mesh(ringGeo, ringMat);
    this.highlightRing.rotation.x = Math.PI / 2;
    this.highlightRing.visible = false;
    this.scene.add(this.highlightRing);

    // Procedural quadcopter drone
    this.droneGroup = this._createDroneMesh();
    this.droneGroup.visible = false;
    this.scene.add(this.droneGroup);

    // Interactive lookup maps
    this.interactiveMeshes = [];
    this.cellMap = new Map(); // "x,y,z" -> { nodeMesh, arrowGroup, state }

    // Raycaster & pointer drag detection
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.pointerDownPos = null;
    this.hoveredKey = null;

    // Flight animation state
    this.flightAnim = null;

    this._bindEvents();
    this.resetCamera();
    this._animate();
  }

  _gridToWorld(x, y, z) {
    const half = (this.size - 1) / 2;
    return new THREE.Vector3(
      (x - half) * CELL_SPACING,
      z * CELL_SPACING,
      -(y - half) * CELL_SPACING
    );
  }

  _createDroneMesh() {
    const g = new THREE.Group();

    // Central fuselage
    const bodyGeo = new THREE.BoxGeometry(0.32, 0.12, 0.32);
    const bodyMat = new THREE.MeshStandardMaterial({ color: COLORS.ink, roughness: 0.45 });
    const body = new THREE.Mesh(bodyGeo, bodyMat);
    g.add(body);

    // Status LED on top
    const ledGeo = new THREE.SphereGeometry(0.075, 14, 14);
    this.droneLedMat = new THREE.MeshBasicMaterial({ color: COLORS.cobalt });
    const led = new THREE.Mesh(ledGeo, this.droneLedMat);
    led.position.y = 0.09;
    g.add(led);

    // 4 diagonal arms & rotors
    this.rotors = [];
    const armGeo = new THREE.BoxGeometry(0.68, 0.04, 0.05);
    const armMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.5 });
    const arm1 = new THREE.Mesh(armGeo, armMat);
    arm1.rotation.y = Math.PI / 4;
    const arm2 = new THREE.Mesh(armGeo, armMat);
    arm2.rotation.y = -Math.PI / 4;
    g.add(arm1, arm2);

    const offsets = [
      [0.24, 0.24],
      [-0.24, 0.24],
      [0.24, -0.24],
      [-0.24, -0.24],
    ];
    const rotorGeo = new THREE.CylinderGeometry(0.14, 0.14, 0.015, 16);
    const rotorMat = new THREE.MeshBasicMaterial({
      color: COLORS.cobalt,
      transparent: true,
      opacity: 0.38,
    });
    const bladeGeo = new THREE.BoxGeometry(0.24, 0.02, 0.03);
    const bladeMat = new THREE.MeshBasicMaterial({ color: COLORS.ink });

    for (const [ox, oz] of offsets) {
      const rotorHub = new THREE.Group();
      rotorHub.position.set(ox, 0.06, oz);
      rotorHub.add(new THREE.Mesh(rotorGeo, rotorMat));
      rotorHub.add(new THREE.Mesh(bladeGeo, bladeMat));
      g.add(rotorHub);
      this.rotors.push(rotorHub);
    }

    return g;
  }

  _createArrow(directionVec, colorHex) {
    const group = new THREE.Group();
    const shaftGeo = new THREE.CylinderGeometry(0.025, 0.025, 0.36, 8);
    const headGeo = new THREE.ConeGeometry(0.085, 0.18, 10);
    const mat = new THREE.MeshStandardMaterial({ color: colorHex, roughness: 0.4 });

    const shaft = new THREE.Mesh(shaftGeo, mat);
    shaft.position.y = 0.02;
    const head = new THREE.Mesh(headGeo, mat);
    head.position.y = 0.26;
    group.add(shaft, head);

    const quat = new THREE.Quaternion().setFromUnitVectors(UP_VEC, directionVec.clone().normalize());
    group.quaternion.copy(quat);
    return group;
  }

  resetCamera() {
    const span = this.size * CELL_SPACING;
    const targetY = ((this.size - 1) * CELL_SPACING) * 0.44;
    this.controls.target.set(0, targetY, 0);
    this.camera.position.set(span * 1.15, span * 1.05, span * 1.35);
    this.controls.update();
  }

  _rebuildGrid(size, landingZone, { preserveCamera = false } = {}) {
    this.size = size;
    this.landingZoneKey = `${landingZone[0]},${landingZone[1]},${landingZone[2]}`;
    this.cancelFlight();

    // Cleanly dispose previous grid, cells, arrows
    for (const grp of [this.gridGroup, this.cellsGroup, this.arrowsGroup, this.sliceFrameGroup]) {
      while (grp.children.length > 0) {
        const child = grp.children[0];
        grp.remove(child);
        disposeObject3D(child);
      }
    }
    this.interactiveMeshes = [];
    this.cellMap.clear();

    const span = (size - 1) * CELL_SPACING;
    const boxSize = size * CELL_SPACING;
    const centerY = span / 2;

    // Wireframe bounding cube
    const boxGeo = new THREE.BoxGeometry(boxSize, boxSize, boxSize);
    const edgesGeo = new THREE.EdgesGeometry(boxGeo);
    boxGeo.dispose();
    const edgesMat = new THREE.LineBasicMaterial({
      color: COLORS.ink,
      transparent: true,
      opacity: 0.26,
    });
    const wireCube = new THREE.LineSegments(edgesGeo, edgesMat);
    wireCube.position.set(0, centerY, 0);
    this.gridGroup.add(wireCube);

    // Axis labels
    const halfBox = boxSize / 2;
    const xLbl = makeTextSprite("+X (EAST)");
    xLbl.position.set(halfBox + 0.85, -0.35, halfBox);
    const yLbl = makeTextSprite("+Y (NORTH)");
    yLbl.position.set(-halfBox - 0.85, -0.35, -halfBox);
    const zLbl = makeTextSprite("+Z (ALTITUDE)");
    zLbl.position.set(-halfBox - 0.2, boxSize + 0.25, -halfBox);
    this.gridGroup.add(xLbl, yLbl, zLbl);

    // Active Z-slice indicator frame
    const sliceGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(boxSize + 0.08, 0.04, boxSize + 0.08));
    const sliceMat = new THREE.LineBasicMaterial({
      color: COLORS.cobalt,
      transparent: true,
      opacity: 0.55,
    });
    this.sliceFrame = new THREE.LineSegments(sliceGeo, sliceMat);
    this.sliceFrameGroup.add(this.sliceFrame);

    // Ground tiles (z = 0) & Airborne interactive nodes (z >= 1)
    const [lx, ly, lz] = landingZone;
    const padTexture = makeHelipadTexture();
    const tileGeo = new THREE.PlaneGeometry(CELL_SPACING * 0.88, CELL_SPACING * 0.88);
    const nodeGeo = new THREE.SphereGeometry(0.16, 14, 14);

    for (let x = 0; x < size; x += 1) {
      for (let y = 0; y < size; y += 1) {
        for (let z = 0; z < size; z += 1) {
          const key = `${x},${y},${z}`;
          const pos = this._gridToWorld(x, y, z);

          if (z === 0) {
            const isPad = x === lx && y === ly && z === lz;
            const mat = isPad
              ? new THREE.MeshBasicMaterial({ map: padTexture, transparent: true, side: THREE.DoubleSide })
              : new THREE.MeshBasicMaterial({
                  color: COLORS.crimson,
                  transparent: true,
                  opacity: 0.14,
                  side: THREE.DoubleSide,
                });
            const tile = new THREE.Mesh(tileGeo.clone(), mat);
            tile.rotation.x = -Math.PI / 2;
            tile.position.set(pos.x, -0.02, pos.z);
            tile.userData = { state: [x, y, z], key };
            this.cellsGroup.add(tile);

            // Crisp tile outline
            const borderGeo = new THREE.EdgesGeometry(tile.geometry);
            const borderMat = new THREE.LineBasicMaterial({
              color: isPad ? COLORS.emerald : COLORS.crimson,
              transparent: true,
              opacity: isPad ? 0.95 : 0.42,
            });
            const border = new THREE.LineSegments(borderGeo, borderMat);
            border.rotation.x = -Math.PI / 2;
            border.position.set(pos.x, -0.015, pos.z);
            this.cellsGroup.add(border);

            this.interactiveMeshes.push(tile);
            this.cellMap.set(key, { nodeMesh: tile, arrowGroup: null, state: [x, y, z] });
          } else {
            const mat = new THREE.MeshStandardMaterial({
              color: COLORS.cobalt,
              transparent: true,
              opacity: 0.32,
              roughness: 0.5,
            });
            const sphere = new THREE.Mesh(nodeGeo.clone(), mat);
            sphere.position.copy(pos);
            sphere.userData = { state: [x, y, z], key };
            this.cellsGroup.add(sphere);

            const arrow = this._createArrow(ACTION_DIRS.D, COLORS.cobalt);
            arrow.position.copy(pos);
            this.arrowsGroup.add(arrow);

            this.interactiveMeshes.push(sphere);
            this.cellMap.set(key, { nodeMesh: sphere, arrowGroup: arrow, state: [x, y, z] });
          }
        }
      }
    }

    tileGeo.dispose();
    nodeGeo.dispose();
    if (!preserveCamera) {
      this.resetCamera();
    }
  }

  syncFromApp(appState) {
    this.currentAppState = appState;
    const data = appState.solveData;
    if (!data) return;

    const newLzKey = `${data.landing_zone[0]},${data.landing_zone[1]},${data.landing_zone[2]}`;
    const sizeChanged = this.cellMap.size !== data.size ** 3;
    const lzChanged = this.landingZoneKey !== newLzKey;
    if (sizeChanged || lzChanged) {
      this._rebuildGrid(data.size, data.landing_zone, { preserveCamera: !sizeChanged });
    }

    const snap = data.iterations[appState.iterationIndex];
    if (!snap) return;

    const { showArrows, showHeatmap, sliceOnly } = appState.display;
    const activeZ = appState.zLevel;
    const [lx, ly] = data.landing_zone;

    if (this.sliceFrame) {
      this.sliceFrame.position.set(0, activeZ * CELL_SPACING, 0);
    }

    const uMin = data.utility_min;
    const uMax = data.utility_max;

    for (const [key, entry] of this.cellMap.entries()) {
      const [x, y, z] = entry.state;
      if (z === 0) continue;

      const inSlice = z === activeZ;
      const visibleLayer = !sliceOnly || inSlice;

      // Utility heatmap node color (0.0 diverging midpoint)
      const uVal = snap.utility[key] ?? 0;
      const mat = entry.nodeMesh.material;
      entry.nodeMesh.visible = visibleLayer;

      if (showHeatmap) {
        if (uVal < 0) {
          const ratio = Math.min(1, Math.abs(uVal) / Math.max(Math.abs(uMin), 1e-6));
          mat.color.setHex(COLORS.crimson);
          mat.opacity = (inSlice ? 0.28 : 0.14) + ratio * 0.42;
        } else {
          const ratio = Math.min(1, uVal / Math.max(uMax, 1e-6));
          mat.color.setHex(x === lx && y === ly && z === 1 ? COLORS.emerald : COLORS.cobalt);
          mat.opacity = (inSlice ? 0.24 : 0.12) + ratio * 0.44;
        }
      } else {
        mat.color.setHex(COLORS.neutral);
        mat.opacity = inSlice ? 0.25 : 0.1;
      }

      // 3D Policy arrow orientation & visibility
      if (entry.arrowGroup) {
        const act = snap.policy[key];
        entry.arrowGroup.visible = showArrows && visibleLayer && Boolean(act && ACTION_DIRS[act]);
        if (act && ACTION_DIRS[act]) {
          const quat = new THREE.Quaternion().setFromUnitVectors(UP_VEC, ACTION_DIRS[act]);
          entry.arrowGroup.quaternion.copy(quat);

          const isFinalDescent = act === "D" && x === lx && y === ly && z === 1;
          const arrowColor = isFinalDescent ? COLORS.emerald : COLORS.cobalt;
          entry.arrowGroup.children.forEach((mesh) => {
            mesh.material.color.setHex(arrowColor);
            mesh.material.transparent = !inSlice;
            mesh.material.opacity = inSlice ? 0.96 : 0.42;
          });
        }
      }
    }
  }

  highlightCell(targetState) {
    if (!targetState) {
      this.highlightRing.visible = false;
      return;
    }
    const [x, y, z] = targetState;
    const pos = this._gridToWorld(x, y, z);
    this.highlightRing.position.set(pos.x, pos.y + (z === 0 ? 0.04 : 0), pos.z);
    this.highlightRing.visible = true;
  }

  cancelFlight() {
    this.flightAnim = null;
    while (this.flightGroup.children.length > 0) {
      const child = this.flightGroup.children[0];
      this.flightGroup.remove(child);
      disposeObject3D(child);
    }
    this.droneGroup.visible = false;
  }

  _addRibbonSegment(fromVec, toVec, isDrift) {
    const curve = new THREE.LineCurve3(fromVec, toVec);
    const radius = isDrift ? 0.055 : 0.036;
    const geo = new THREE.TubeGeometry(curve, 2, radius, 8, false);
    const mat = new THREE.MeshBasicMaterial({
      color: isDrift ? COLORS.ochre : COLORS.cobalt,
      transparent: true,
      opacity: isDrift ? 0.98 : 0.85,
    });
    const tube = new THREE.Mesh(geo, mat);
    this.flightGroup.add(tube);
  }

  playTrajectory(sim) {
    this.cancelFlight();
    if (!sim || !sim.start_state) return;

    const startVec = this._gridToWorld(...sim.start_state);

    // Start marker sphere
    const startDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.14, 14, 14),
      new THREE.MeshBasicMaterial({ color: COLORS.cobalt })
    );
    startDot.position.copy(startVec);
    this.flightGroup.add(startDot);

    this.droneGroup.position.copy(startVec);
    this.droneGroup.visible = true;
    this.droneLedMat.color.setHex(COLORS.cobalt);

    if (!sim.steps || sim.steps.length === 0) {
      this.onFlightComplete(sim);
      return;
    }

    // If user prefers reduced motion, draw entire ribbon immediately and jump to end
    if (this.reducedMotion) {
      for (const step of sim.steps) {
        const a = this._gridToWorld(...step.state);
        const b = this._gridToWorld(...step.actual_next);
        this._addRibbonSegment(a, b, step.drifted);
      }
      this.droneGroup.position.copy(this._gridToWorld(...sim.final_state));
      this._setFinalDroneLed(sim.outcome);
      this.onFlightComplete(sim);
      return;
    }

    const gamma = this.currentAppState ? this.currentAppState.params.discount : 0.95;
    this.flightAnim = {
      sim,
      gamma,
      stepIdx: 0,
      stepStartTime: performance.now(),
      stepDurationMs: 280,
      cumReturn: sim.initial_reward,
      discReturn: sim.initial_reward,
      driftCount: 0,
      firstDriftStep: null,
    };
  }

  _setFinalDroneLed(outcome) {
    if (outcome === "LANDED") this.droneLedMat.color.setHex(COLORS.emerald);
    else if (outcome === "CRASHED") this.droneLedMat.color.setHex(COLORS.crimson);
    else this.droneLedMat.color.setHex(COLORS.ochre);
  }

  _updateFlight(now) {
    const anim = this.flightAnim;
    if (!anim) return;

    const step = anim.sim.steps[anim.stepIdx];
    const fromVec = this._gridToWorld(...step.state);
    const toVec = this._gridToWorld(...step.actual_next);

    const rawT = Math.min(1, (now - anim.stepStartTime) / anim.stepDurationMs);
    // Smooth ease-in-out
    const easedT = rawT < 0.5 ? 2 * rawT * rawT : 1 - Math.pow(-2 * rawT + 2, 2) / 2;

    this.droneGroup.position.lerpVectors(fromVec, toVec, easedT);
    this.droneLedMat.color.setHex(step.drifted ? COLORS.ochre : COLORS.cobalt);

    if (rawT >= 1) {
      this._addRibbonSegment(fromVec, toVec, step.drifted);
      anim.cumReturn += step.step_reward;
      anim.discReturn += Math.pow(anim.gamma, step.step) * step.step_reward;
      if (step.drifted) {
        anim.driftCount += 1;
        if (anim.firstDriftStep === null) anim.firstDriftStep = step.step;
      }

      this.onFlightStep({
        step,
        stepsTaken: step.step,
        cumReturn: anim.cumReturn,
        discReturn: anim.discReturn,
        driftCount: anim.driftCount,
        firstDriftStep: anim.firstDriftStep,
      });

      anim.stepIdx += 1;
      if (anim.stepIdx >= anim.sim.steps.length) {
        const finishedSim = anim.sim;
        this.flightAnim = null;
        this._setFinalDroneLed(finishedSim.outcome);
        this.onFlightComplete(finishedSim);
      } else {
        anim.stepStartTime = now;
      }
    }
  }

  _pickCell(event) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);

    const visibleMeshes = this.interactiveMeshes.filter((m) => m.visible);
    const hits = this.raycaster.intersectObjects(visibleMeshes, false);
    if (hits.length === 0) return null;
    return hits[0].object.userData;
  }

  _bindEvents() {
    const dom = this.renderer.domElement;

    dom.addEventListener("pointerdown", (e) => {
      this.pointerDownPos = { x: e.clientX, y: e.clientY };
    });

    dom.addEventListener("pointermove", (e) => {
      const hit = this._pickCell(e);
      if (hit) {
        dom.style.cursor = "pointer";
        this.highlightCell(hit.state);
        if (this.hoveredKey !== hit.key) {
          this.hoveredKey = hit.key;
          this.onHoverState(hit.state);
        }
        this._showTooltip(e, hit.state, hit.key);
      } else {
        dom.style.cursor = "grab";
        if (this.hoveredKey !== null) {
          this.hoveredKey = null;
          this.highlightCell(null);
          this.onHoverState(null);
        }
        this.tooltipEl.classList.add("is-hidden");
      }
    });

    dom.addEventListener("pointerleave", () => {
      this.hoveredKey = null;
      this.highlightCell(null);
      this.onHoverState(null);
      this.tooltipEl.classList.add("is-hidden");
    });

    dom.addEventListener("pointerup", (e) => {
      if (!this.pointerDownPos) return;
      const dist = Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y);
      this.pointerDownPos = null;
      if (dist > 5) return; // Was an orbit drag, not a click

      const hit = this._pickCell(e);
      if (hit) {
        this.onClickState(hit.state);
      }
    });

    this.resizeObserver = new ResizeObserver(() => {
      const w = this.container.clientWidth;
      const h = this.container.clientHeight;
      if (w > 0 && h > 0) {
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h);
      }
    });
    this.resizeObserver.observe(this.container);
  }

  _showTooltip(event, stateArr, key) {
    if (!this.currentAppState || !this.currentAppState.solveData) return;
    const snap = this.currentAppState.solveData.iterations[this.currentAppState.iterationIndex];
    if (!snap) return;

    const uVal = snap.utility[key];
    const act = snap.policy[key];
    const [x, y, z] = stateArr;
    const rect = this.container.getBoundingClientRect();

    this.tooltipEl.textContent =
      z === 0
        ? `(${x}, ${y}, 0)  U=${uVal >= 0 ? "+" : ""}${uVal.toFixed(2)} · Click to set Landing Zone`
        : `(${x}, ${y}, ${z})  U=${uVal >= 0 ? "+" : ""}${uVal.toFixed(3)} · π*=${act ?? "TERM"}`;
    this.tooltipEl.style.left = `${Math.min(rect.width - 210, event.clientX - rect.left + 14)}px`;
    this.tooltipEl.style.top = `${Math.max(12, event.clientY - rect.top - 32)}px`;
    this.tooltipEl.classList.remove("is-hidden");
  }

  _animate() {
    this.rafId = requestAnimationFrame(() => this._animate());
    const now = performance.now();

    if (this.droneGroup.visible && !this.reducedMotion) {
      for (const rotor of this.rotors) {
        rotor.rotation.y += 0.45;
      }
    }

    this._updateFlight(now);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
