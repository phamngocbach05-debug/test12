/**
 * SMART DISPATCH COMMAND CENTER - FRONTEND CLIENT
 * Real-time 3D WebGL Visualization (Three.js) & 2D Canvas Fallback
 * Q-Learning Reinforcement Learning Integration & Audio Synthesizer
 */

// Global State
const state = {
  mapData: null,
  simState: null,
  isPlaying: false,
  playTimer: null,
  speedDelay: 400, // ms per step
  dispatchMode: 'auto', // 'auto' (heuristic), 'q_learning', 'manual'
  viewMode: '3d', // '3d' or '2d'
  mapStyle: 'realistic', // 'realistic' (matching reference images) or 'cyber'
  selectedAmbulanceId: null,
  hoveredEntity: null,
  clickedEntity: null,
  soundEnabled: true,
  logFilter: 'all',

  // 2D Viewport / Camera Transform
  view: {
    panX: 0,
    panY: 0,
    zoom: 1.0,
    isDragging: false,
    dragStartX: 0,
    dragStartY: 0,
    minZoom: 0.4,
    maxZoom: 5.0,
  },

  // 3D Camera & Scene State
  three: {
    isAvailable: false,
    scene: null,
    camera: null,
    renderer: null,
    animId: null,
    target: { x: 0, y: 0, z: 0 },
    radius: 42,
    theta: Math.PI / 4, // Azimuthal angle (horizontal)
    phi: Math.PI / 3.2, // Polar angle (vertical tilt)
    isOrbiting: false,
    isPanning: false,
    prevMouseX: 0,
    prevMouseY: 0,
    camPreset: 'iso',
    meshes: {
      roads: [],
      nodes: [],
      hospitals: [],
      ambulances: [],
      calls: [],
      cityBuildings: [],
      routeLines: [],
    },
  },

  // Animation timestamp
  animTime: 0,
};

// Web Audio API Synthesizer
class SoundEffects {
  constructor() {
    this.ctx = null;
  }

  init() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) this.ctx = new AudioCtx();
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      this.ctx.resume();
    }
  }

  playBeep(freq, type, duration, gainVal = 0.05) {
    if (!state.soundEnabled) return;
    try {
      this.init();
      if (!this.ctx) return;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freq, this.ctx.currentTime);
      gain.gain.setValueAtTime(gainVal, this.ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.0001, this.ctx.currentTime + duration);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start();
      osc.stop(this.ctx.currentTime + duration);
    } catch (e) {}
  }

  callGenerated() {
    this.playBeep(880, 'sine', 0.15, 0.04);
    setTimeout(() => this.playBeep(1100, 'sine', 0.2, 0.04), 160);
  }

  ambulanceDispatched() {
    this.playBeep(523.25, 'triangle', 0.12, 0.05);
    setTimeout(() => this.playBeep(659.25, 'triangle', 0.18, 0.05), 120);
  }

  callCompleted() {
    this.playBeep(587.33, 'sine', 0.1, 0.04);
    setTimeout(() => this.playBeep(880, 'sine', 0.25, 0.05), 100);
  }

  callFailed() {
    this.playBeep(220, 'sawtooth', 0.35, 0.06);
  }
}

const sfx = new SoundEffects();

// DOM Elements
const dom = {
  canvas2d: document.getElementById('map-canvas'),
  canvas3d: document.getElementById('map-canvas-3d'),
  canvasWrapper: document.getElementById('canvas-wrapper'),
  badgesOverlay3d: document.getElementById('badges-overlay-3d'),

  btnPlay: document.getElementById('btn-play'),
  playText: document.getElementById('play-text'),
  btnStep: document.getElementById('btn-step'),
  btnStep10: document.getElementById('btn-step10'),
  btnReset: document.getElementById('btn-reset'),
  speedSlider: document.getElementById('speed-slider'),
  speedValText: document.getElementById('speed-val-text'),
  btnSound: document.getElementById('btn-sound'),
  soundIcon: document.getElementById('sound-icon'),
  btnExportLog: document.getElementById('btn-export-log'),
  btnConfig: document.getElementById('btn-config'),

  // View Switchers & Camera Presets
  btnView3d: document.getElementById('btn-view-3d'),
  btnView2d: document.getElementById('btn-view-2d'),
  btnThemeStyle: document.getElementById('btn-theme-style'),
  camPresetsGroup: document.getElementById('camera-presets-group'),
  camIso: document.getElementById('cam-iso'),
  camStreet: document.getElementById('cam-street'),
  camTop: document.getElementById('cam-top'),
  camFollow: document.getElementById('cam-follow'),

  // Map tools
  btnZoomIn: document.getElementById('btn-zoom-in'),
  btnZoomOut: document.getElementById('btn-zoom-out'),
  btnZoomFit: document.getElementById('btn-zoom-fit'),

  // Mode
  modeAuto: document.getElementById('mode-auto'),
  modeQlearning: document.getElementById('mode-qlearning'),
  modeSarsa: document.getElementById('mode-sarsa'),
  modeMc: document.getElementById('mode-mc'),
  modeManual: document.getElementById('mode-manual'),
  manualBanner: document.getElementById('manual-banner'),
  btnCancelManual: document.getElementById('btn-cancel-manual'),

  // Header Displays
  clockMinute: document.getElementById('clock-minute'),
  clockMax: document.getElementById('clock-max'),
  timeProgressBar: document.getElementById('time-progress-bar'),
  simStatusBadge: document.getElementById('sim-status-badge'),
  simStatusText: document.getElementById('sim-status-text'),
  kpiServed: document.getElementById('kpi-served'),
  kpiPerfect: document.getElementById('kpi-perfect'),
  kpiFailed: document.getElementById('kpi-failed'),
  kpiReward: document.getElementById('kpi-reward'),

  // Panels
  pendingBadge: document.getElementById('pending-badge'),
  slotsContainer: document.getElementById('slots-container'),
  fleetCount: document.getElementById('fleet-count'),
  idleBadge: document.getElementById('idle-badge'),
  ambulanceList: document.getElementById('ambulance-list'),

  // Q-Learning Tab
  qlStatesCount: document.getElementById('ql-states-count'),
  qlEntriesCount: document.getElementById('ql-entries-count'),
  qlEpsilon: document.getElementById('ql-epsilon'),
  qlStateKey: document.getElementById('ql-state-key'),
  qlActionsContainer: document.getElementById('ql-actions-container'),
  qlTrainStatus: document.getElementById('ql-train-status'),
  btnQlTrain5: document.getElementById('btn-ql-train-5'),
  btnQlTrain15: document.getElementById('btn-ql-train-15'),
  btnQlReset: document.getElementById('btn-ql-reset'),
  qlModeBadge: document.getElementById('ql-mode-badge'),

  // SARSA Tab
  sarsaStatesCount: document.getElementById('sarsa-states-count'),
  sarsaEpsilon: document.getElementById('sarsa-epsilon'),
  sarsaChosenAction: document.getElementById('sarsa-chosen-action'),
  sarsaTrainStatus: document.getElementById('sarsa-train-status'),
  btnSarsaTrain10: document.getElementById('btn-sarsa-train-10'),
  btnSarsaTrain30: document.getElementById('btn-sarsa-train-30'),
  sarsaModeBadge: document.getElementById('sarsa-mode-badge'),

  // Monte Carlo Tab
  mcStatesCount: document.getElementById('mc-states-count'),
  mcEpsilon: document.getElementById('mc-epsilon'),
  mcChosenAction: document.getElementById('mc-chosen-action'),
  mcTrainStatus: document.getElementById('mc-train-status'),
  btnMcTrain15: document.getElementById('btn-mc-train-15'),
  btnMcTrain50: document.getElementById('btn-mc-train-50'),
  mcModeBadge: document.getElementById('mc-mode-badge'),

  // MDP Tab
  mdpTotalReward: document.getElementById('mdp-total-reward'),
  rWait: document.getElementById('r-wait'),
  rFail: document.getElementById('r-fail'),
  rDist: document.getElementById('r-dist'),
  rBonus: document.getElementById('r-bonus'),
  rStep: document.getElementById('r-step'),
  mdpPotentialActions: document.getElementById('mdp-potential-actions'),
  mdpValidActions: document.getElementById('mdp-valid-actions'),
  mdpActionId: document.getElementById('mdp-action-id'),
  mdpDecodedAction: document.getElementById('mdp-decoded-action'),
  successRateBar: document.getElementById('success-rate-bar'),
  successRateText: document.getElementById('success-rate-text'),
  hospitalList: document.getElementById('hospital-list'),

  // Log Tab
  logText: document.getElementById('log-text'),
  logContainer: document.getElementById('log-container'),
  btnCopyLog: document.getElementById('btn-copy-log'),

  // Popup
  inspectorPopup: document.getElementById('inspector-popup'),
  popupTitle: document.getElementById('popup-title'),
  popupBody: document.getElementById('popup-body'),
  popupClose: document.getElementById('popup-close'),

  // Config Modal
  configModal: document.getElementById('config-modal'),
  modalCloseBtn: document.getElementById('modal-close-btn'),
  btnModalCancel: document.getElementById('btn-modal-cancel'),
  btnModalSave: document.getElementById('btn-modal-save'),
  cfgAmbulances: document.getElementById('cfg-ambulances'),
  cfgLambda: document.getElementById('cfg-lambda'),
  cfgMaxPending: document.getElementById('cfg-max-pending'),
  cfgMaxTime: document.getElementById('cfg-max-time'),
  cfgOvertime: document.getElementById('cfg-overtime'),
  cfgSeed: document.getElementById('cfg-seed'),
};

const ctx2d = dom.canvas2d.getContext('2d');

// Speed mapping
const SPEED_DELAYS = [1500, 800, 400, 200, 100, 40];
const SPEED_LABELS = ['0.5x', '1x', '2x', '5x', '10x', 'Max'];

// =========================================================================
// INITIALIZATION
// =========================================================================
async function init() {
  setupEventListeners();
  resizeCanvas();
  window.addEventListener('resize', resizeCanvas);

  try {
    const mapRes = await fetch('/api/map');
    state.mapData = await mapRes.json();

    const stateRes = await fetch('/api/state');
    state.simState = await stateRes.json();

    renderHospitalsList();

    // Check and initialize 3D WebGL
    if (typeof THREE !== 'undefined') {
      try {
        init3DScene();
        state.three.isAvailable = true;
      } catch (threeErr) {
        console.error('Lỗi khởi tạo 3D Three.js, chuyển sang 2D:', threeErr);
        state.three.isAvailable = false;
        switchTo2DView();
      }
    } else {
      console.warn('Three.js không tìm thấy. Sử dụng 2D Canvas mặc định.');
      state.three.isAvailable = false;
      switchTo2DView();
    }

    fitMapToCanvas();
    updateUI();

    // Start Unified Animation Loop
    requestAnimationFrame(renderLoop);
  } catch (err) {
    console.error('Lỗi khi tải dữ liệu khởi tạo:', err);
    switchTo2DView();
    requestAnimationFrame(renderLoop);
  }
}

// =========================================================================
// 3D WEBGL ENGINE (THREE.JS)
// =========================================================================
function init3DScene() {
  const t = state.three;
  const rect = dom.canvasWrapper.getBoundingClientRect();
  const w = rect.width || window.innerWidth - 420 || 800;
  const h = rect.height || window.innerHeight - 70 || 600;

  const isRealistic = state.mapStyle !== 'cyber';

  // 1. Scene with Realistic Daylight (Ảnh mẫu) or Cyber Palette
  t.scene = new THREE.Scene();
  t.scene.background = new THREE.Color(isRealistic ? 0xdbeafe : 0x0f172a);
  t.scene.fog = null; // No fog to ensure crystal-clear visibility

  // 2. Camera
  t.camera = new THREE.PerspectiveCamera(45, w / h, 0.5, 1000);
  update3DCameraPosition();

  // 3. Renderer with High DPI & Antialiasing
  t.renderer = new THREE.WebGLRenderer({
    canvas: dom.canvas3d,
    antialias: true,
    alpha: false,
    powerPreference: 'high-performance',
  });
  t.renderer.setSize(w, h);
  t.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  t.renderer.shadowMap.enabled = true;
  t.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  // 4. Natural Sunny Lighting (Sa hình thực tế ban ngày)
  if (isRealistic) {
    const ambientLight = new THREE.AmbientLight(0xffffff, 1.05);
    t.scene.add(ambientLight);

    const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x2e7d32, 0.85);
    t.scene.add(hemiLight);

    const sunLight = new THREE.DirectionalLight(0xfffbeb, 1.35);
    sunLight.position.set(45, 95, 40);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.width = 1024;
    sunLight.shadow.mapSize.height = 1024;
    t.scene.add(sunLight);
  } else {
    const ambientLight = new THREE.AmbientLight(0xffffff, 1.25);
    t.scene.add(ambientLight);

    const hemiLight = new THREE.HemisphereLight(0x93c5fd, 0x1e293b, 0.85);
    t.scene.add(hemiLight);

    const sunLight = new THREE.DirectionalLight(0xffffff, 1.2);
    sunLight.position.set(40, 80, 40);
    sunLight.castShadow = true;
    t.scene.add(sunLight);
  }

  // 5. Build 3D World (Ground, City Buildings, Roads, Hospitals, Nodes, City Vehicles)
  build3DGround();
  build3DCityBuildings();
  build3DRoads();
  build3DNodes();
  build3DHospitals();
  build3DCityVehicles();
}

// Convert 2D map coordinates (km) to 3D Three.js world coordinates
function mapToWorld3D(mx, my, height = 0) {
  if (!state.mapData) return new THREE.Vector3(0, height, 0);
  const bounds = state.mapData.bounds;
  const centerX = (bounds.min_x + bounds.max_x) / 2;
  const centerY = (bounds.min_y + bounds.max_y) / 2;
  const scale = 1.35;

  const wx = (mx - centerX) * scale;
  const wz = -(my - centerY) * scale; // Invert Y to match 3D standard
  return new THREE.Vector3(wx, height, wz);
}

// Convert 3D world coordinates to 2D screen coordinates for crisp HTML badges
function world3DToScreen(worldVec) {
  const t = state.three;
  if (!t.camera) return null;

  const v = worldVec.clone().project(t.camera);
  const rect = dom.canvasWrapper.getBoundingClientRect();

  // If behind camera, don't show
  if (v.z > 1) return null;

  const sx = ((v.x + 1) / 2) * rect.width;
  const sy = ((-v.y + 1) / 2) * rect.height;

  // Distance from camera for scale/visibility
  const dist = t.camera.position.distanceTo(worldVec);
  return { x: sx, y: sy, dist };
}

function update3DCameraPosition() {
  const t = state.three;
  if (!t.camera) return;
  const x = t.target.x + t.radius * Math.sin(t.phi) * Math.sin(t.theta);
  const y = t.target.y + t.radius * Math.cos(t.phi);
  const z = t.target.z + t.radius * Math.sin(t.phi) * Math.cos(t.theta);
  t.camera.position.set(x, y, z);
  t.camera.lookAt(t.target.x, t.target.y, t.target.z);
}

function build3DGround() {
  const t = state.three;
  const isRealistic = state.mapStyle !== 'cyber';

  if (isRealistic) {
    // 1. Lush Green Lawn Base (Thảm cỏ tự nhiên xanh mướt như ảnh mẫu)
    const planeGeo = new THREE.PlaneGeometry(200, 200);
    const planeMat = new THREE.MeshStandardMaterial({
      color: 0x2e7d32, // Park green
      roughness: 0.85,
      metalness: 0.08,
    });
    const plane = new THREE.Mesh(planeGeo, planeMat);
    plane.rotation.x = -Math.PI / 2;
    plane.position.y = -0.05;
    plane.receiveShadow = true;
    t.scene.add(plane);

    // Subtle lawn parcel grid (Vạch cắt cỏ / phân ô như ảnh 2)
    const gridHelper = new THREE.GridHelper(150, 30, 0x4caf50, 0x276b2b);
    gridHelper.position.y = -0.03;
    t.scene.add(gridHelper);

    // 2. Raised Manicured Grass Islands with Golden/Yellow Curb Borders (Đảo cỏ viền vàng như ảnh 2)
    if (state.mapData) {
      const islandMat = new THREE.MeshStandardMaterial({
        color: 0x388e3c,
        roughness: 0.8,
        metalness: 0.05,
      });
      const islandBorderMat = new THREE.LineBasicMaterial({ color: 0xfacc15, linewidth: 2 });

      state.mapData.nodes.forEach((n) => {
        if (n.id % 3 === 0) {
          const p = mapToWorld3D(n.x + 1.8, n.y + 1.8, -0.02);
          const iGeo = new THREE.BoxGeometry(3.6, 0.06, 3.6);
          const iMesh = new THREE.Mesh(iGeo, islandMat);
          iMesh.position.copy(p);
          iMesh.receiveShadow = true;
          t.scene.add(iMesh);

          const iEdges = new THREE.EdgesGeometry(iGeo);
          const iLine = new THREE.LineSegments(iEdges, islandBorderMat);
          iLine.position.copy(p);
          t.scene.add(iLine);
        }
      });
    }
  } else {
    // Dark Cyber Grid Floor
    const gridHelper = new THREE.GridHelper(140, 40, 0x38bdf8, 0x1e293b);
    gridHelper.position.y = -0.02;
    t.scene.add(gridHelper);

    const planeGeo = new THREE.PlaneGeometry(180, 180);
    const planeMat = new THREE.MeshStandardMaterial({
      color: 0x111827,
      roughness: 0.85,
      metalness: 0.15,
    });
    const plane = new THREE.Mesh(planeGeo, planeMat);
    plane.rotation.x = -Math.PI / 2;
    plane.position.y = -0.05;
    plane.receiveShadow = true;
    t.scene.add(plane);
  }
}

function build3DCityBuildings() {
  const t = state.three;
  if (!state.mapData) return;

  const isRealistic = state.mapStyle !== 'cyber';

  const bldgMatCenter = new THREE.MeshStandardMaterial({
    color: isRealistic ? 0xf8fafc : 0x182032,
    metalness: isRealistic ? 0.3 : 0.6,
    roughness: isRealistic ? 0.5 : 0.3,
  });

  const bldgMatOuter = new THREE.MeshStandardMaterial({
    color: isRealistic ? 0xe2e8f0 : 0x111622,
    metalness: 0.2,
    roughness: 0.7,
  });

  const bldgEdgeMat = new THREE.LineBasicMaterial({
    color: isRealistic ? 0x94a3b8 : 0x38bdf8,
    transparent: true,
    opacity: 0.4,
  });

  state.mapData.nodes.forEach((node) => {
    const isCenter = node.is_central;
    const numBlocks = isCenter ? 2 : 1;

    for (let i = 0; i < numBlocks; i++) {
      const offsetX = (Math.sin(node.id * 13 + i * 7) * 2.2);
      const offsetZ = (Math.cos(node.id * 17 + i * 5) * 2.2);
      const bHeight = isCenter ? (3.5 + (node.id % 5) * 1.8) : (1.2 + (node.id % 3) * 0.8);
      const bWidth = isCenter ? 1.4 : 1.0;

      const pos = mapToWorld3D(node.x + offsetX * 0.3, node.y + offsetZ * 0.3, bHeight / 2);
      const geo = new THREE.BoxGeometry(bWidth, bHeight, bWidth);
      const mesh = new THREE.Mesh(geo, isCenter ? bldgMatCenter : bldgMatOuter);
      mesh.position.copy(pos);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      t.scene.add(mesh);

      if (isCenter && bHeight > 5) {
        const wireGeo = new THREE.EdgesGeometry(geo);
        const wireLine = new THREE.LineSegments(wireGeo, bldgEdgeMat);
        wireLine.position.copy(pos);
        t.scene.add(wireLine);
      }
    }
  });
}

function build3DNodes() {
  const t = state.three;
  if (!state.mapData) return;

  const nodeGroup = new THREE.Group();
  t.scene.add(nodeGroup);
  t.meshes.nodes = [];

  const isRealistic = state.mapStyle !== 'cyber';

  const asphaltMat = new THREE.MeshStandardMaterial({
    color: 0x2b303c, // Charcoal asphalt
    roughness: 0.9,
    metalness: 0.1,
  });

  const whiteMat = new THREE.MeshBasicMaterial({ color: 0xffffff });

  // Map incoming edges per node for zebra crossings
  const nodeEdges = {};
  state.mapData.edges.forEach((edge) => {
    if (!nodeEdges[edge.from_node]) nodeEdges[edge.from_node] = [];
    nodeEdges[edge.from_node].push(edge);
  });

  state.mapData.nodes.forEach((node) => {
    const pos = mapToWorld3D(node.x, node.y, 0.04);
    const isCenter = node.is_central;

    // 1. Asphalt Intersection Junction Pad (Mặt giao lộ nhựa)
    const juncRadius = isCenter ? 1.15 : 0.85;
    const juncGeo = new THREE.CylinderGeometry(juncRadius, juncRadius, 0.08, 24);
    const juncMesh = new THREE.Mesh(juncGeo, asphaltMat);
    juncMesh.position.set(pos.x, 0.04, pos.z);
    juncMesh.receiveShadow = true;
    nodeGroup.add(juncMesh);

    if (isRealistic) {
      // 2. Zebra Crossings on incoming arms (Vạch người đi bộ qua đường như ảnh 1)
      const outgoing = nodeEdges[node.id] || [];
      outgoing.slice(0, 4).forEach((edge) => {
        const pTarget = mapToWorld3D(edge.x2, edge.y2, 0.04);
        const dir = new THREE.Vector3().subVectors(pTarget, pos).normalize();
        const perp = new THREE.Vector3(-dir.z, 0, dir.x).normalize();

        const crossCenter = pos.clone().add(dir.clone().multiplyScalar(0.85));

        // 4 zebra stripes
        for (let s = -2; s <= 2; s++) {
          const stripePos = crossCenter.clone().add(perp.clone().multiplyScalar(s * 0.12));
          const stripeGeo = new THREE.BoxGeometry(0.08, 0.015, 0.36);
          const stripeMesh = new THREE.Mesh(stripeGeo, whiteMat);
          stripeMesh.position.set(stripePos.x, 0.085, stripePos.z);
          stripeMesh.lookAt(stripePos.x + dir.x, 0.085, stripePos.z + dir.z);
          nodeGroup.add(stripeMesh);
        }

        // Thick Stop Line in front of crosswalk
        const stopPos = pos.clone().add(dir.clone().multiplyScalar(0.62));
        const stopGeo = new THREE.BoxGeometry(0.48, 0.015, 0.07);
        const stopMesh = new THREE.Mesh(stopGeo, whiteMat);
        stopMesh.position.set(stopPos.x, 0.085, stopPos.z);
        stopMesh.lookAt(stopPos.x + dir.x, 0.085, stopPos.z + dir.z);
        nodeGroup.add(stopMesh);
      });

      // 3. Overhead Directional Traffic Sign Gantry (Giá long môn biển báo phân làn như ảnh 1)
      if (isCenter && [1, 4, 8, 12, 16, 20].includes(node.id)) {
        const gantryGroup = new THREE.Group();
        gantryGroup.position.set(pos.x, 0, pos.z);

        // Striped vertical support poles (cột sọc đen trắng như ảnh 1)
        const poleGeo = new THREE.CylinderGeometry(0.045, 0.045, 2.5, 8);
        const poleMat = new THREE.MeshStandardMaterial({ color: 0x1e293b });
        const poleLeft = new THREE.Mesh(poleGeo, poleMat);
        poleLeft.position.set(-1.15, 1.25, 0.75);
        gantryGroup.add(poleLeft);

        const poleRight = new THREE.Mesh(poleGeo, poleMat);
        poleRight.position.set(1.15, 1.25, 0.75);
        gantryGroup.add(poleRight);

        // Overhead crossbeam
        const beamGeo = new THREE.BoxGeometry(2.4, 0.08, 0.08);
        const beam = new THREE.Mesh(beamGeo, poleMat);
        beam.position.set(0, 2.45, 0.75);
        gantryGroup.add(beam);

        // Directional Signboard (Biển báo phân làn với các mũi tên xanh, đỏ như ảnh 1)
        const signGeo = new THREE.BoxGeometry(1.65, 0.55, 0.08);
        const signMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.4 });
        const sign = new THREE.Mesh(signGeo, signMat);
        sign.position.set(0, 2.7, 0.75);
        gantryGroup.add(sign);

        const arrowDiscGeo = new THREE.CircleGeometry(0.16, 16);
        const cyanMat = new THREE.MeshBasicMaterial({ color: 0x06b6d4 });
        const redMat = new THREE.MeshBasicMaterial({ color: 0xef4444 });

        const dLeft = new THREE.Mesh(arrowDiscGeo, cyanMat);
        dLeft.position.set(-0.5, 2.7, 0.80);
        gantryGroup.add(dLeft);

        const dCenter = new THREE.Mesh(arrowDiscGeo, redMat);
        dCenter.position.set(0, 2.7, 0.80);
        gantryGroup.add(dCenter);

        const dRight = new THREE.Mesh(arrowDiscGeo, cyanMat);
        dRight.position.set(0.5, 2.7, 0.80);
        gantryGroup.add(dRight);

        nodeGroup.add(gantryGroup);
      }
    } else {
      // Cyber mode pedestal
      const cylGeo = new THREE.CylinderGeometry(0.55, 0.7, 0.25, 16);
      const cylMat = new THREE.MeshStandardMaterial({
        color: isCenter ? 0x8b5cf6 : 0x334155,
        metalness: 0.5,
        roughness: 0.3,
      });
      const cyl = new THREE.Mesh(cylGeo, cylMat);
      cyl.position.copy(pos);
      nodeGroup.add(cyl);

      const ringGeo = new THREE.RingGeometry(0.65, 0.82, 24);
      const ringMat = new THREE.MeshBasicMaterial({
        color: isCenter ? 0xc084fc : 0x64748b,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.6,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(pos.x, 0.05, pos.z);
      nodeGroup.add(ring);
    }

    t.meshes.nodes.push({ id: node.id, pos, data: node });
  });
}

function build3DRoads() {
  const t = state.three;
  if (!state.mapData) return;

  const roadGroup = new THREE.Group();
  t.scene.add(roadGroup);
  t.meshes.roads = [];

  const isRealistic = state.mapStyle !== 'cyber';

  const asphaltMat = new THREE.MeshStandardMaterial({
    color: 0x2b303c, // Real charcoal asphalt
    roughness: 0.9,
    metalness: 0.1,
  });

  const curbConcreteMat = new THREE.MeshStandardMaterial({
    color: 0xd1d5db, // Light concrete
    roughness: 0.7,
  });

  const curbYellowMat = new THREE.MeshStandardMaterial({
    color: 0xf59e0b, // Yellow curb warning line (Ảnh 2)
    roughness: 0.6,
  });

  const whitePaintMat = new THREE.MeshBasicMaterial({ color: 0xffffff });

  state.mapData.edges.forEach((edge) => {
    const p1 = mapToWorld3D(edge.x1, edge.y1, 0.04);
    const p2 = mapToWorld3D(edge.x2, edge.y2, 0.04);

    const dir = new THREE.Vector3().subVectors(p2, p1);
    const len = dir.length();
    if (len < 0.1) return;

    const perp = new THREE.Vector3(-dir.z, 0, dir.x).normalize();
    const laneWidth = 0.58;
    const laneOffset = 0.38;

    const start = p1.clone().add(perp.clone().multiplyScalar(laneOffset));
    const end = p2.clone().add(perp.clone().multiplyScalar(laneOffset));
    const mid = new THREE.Vector3().addVectors(start, end).multiplyScalar(0.5);

    // 1. Asphalt Road Bed (Mặt đường nhựa)
    const roadGeo = new THREE.BoxGeometry(laneWidth, 0.08, len);
    const mesh = new THREE.Mesh(roadGeo, asphaltMat);
    mesh.position.set(mid.x, 0.04, mid.z);
    mesh.lookAt(end.x, 0.04, end.z);
    mesh.receiveShadow = true;
    roadGroup.add(mesh);

    if (isRealistic) {
      // 2. Concrete Curb / Sidewalk with Yellow safety line on outer edge
      const curbPos = mid.clone().add(perp.clone().multiplyScalar(laneWidth * 0.52));
      const curbGeo = new THREE.BoxGeometry(0.12, 0.12, len);
      const curbMesh = new THREE.Mesh(curbGeo, curbConcreteMat);
      curbMesh.position.set(curbPos.x, 0.06, curbPos.z);
      curbMesh.lookAt(curbPos.x + dir.x, 0.06, curbPos.z + dir.z);
      curbMesh.castShadow = true;
      curbMesh.receiveShadow = true;
      roadGroup.add(curbMesh);

      // Yellow curb top stripe (viền vàng như ảnh 2)
      const yStripeGeo = new THREE.BoxGeometry(0.04, 0.015, len);
      const yStripe = new THREE.Mesh(yStripeGeo, curbYellowMat);
      yStripe.position.set(curbPos.x, 0.125, curbPos.z);
      yStripe.lookAt(curbPos.x + dir.x, 0.125, curbPos.z + dir.z);
      roadGroup.add(yStripe);

      // 3. White Solid Outer Border Line (Vạch sơn mép đường trắng)
      const borderLinePos = mid.clone().add(perp.clone().multiplyScalar(laneWidth * 0.42));
      const borderGeo = new THREE.BoxGeometry(0.035, 0.01, len * 0.94);
      const borderMesh = new THREE.Mesh(borderGeo, whitePaintMat);
      borderMesh.position.set(borderLinePos.x, 0.085, borderLinePos.z);
      borderMesh.lookAt(borderLinePos.x + dir.x, 0.085, borderLinePos.z + dir.z);
      roadGroup.add(borderMesh);

      // 4. White Dashed Center Line (Vạch kẻ tim đường trắng đứt đoạn)
      const numDashes = Math.max(1, Math.floor(len / 1.1));
      for (let d = 0; d < numDashes; d++) {
        const tDash = (d + 0.5) / numDashes;
        const dashPos = new THREE.Vector3().lerpVectors(start, end, tDash);
        dashPos.sub(perp.clone().multiplyScalar(laneWidth * 0.46));
        const dashGeo = new THREE.BoxGeometry(0.04, 0.01, 0.55);
        const dashMesh = new THREE.Mesh(dashGeo, whitePaintMat);
        dashMesh.position.set(dashPos.x, 0.085, dashPos.z);
        dashMesh.lookAt(dashPos.x + dir.x, 0.085, dashPos.z + dir.z);
        roadGroup.add(dashMesh);
      }

      // 5. Directional Arrow painted on asphalt (Mũi tên chỉ hướng trên mặt đường như ảnh 1)
      if (len > 3.0) {
        const arrowPos = new THREE.Vector3().lerpVectors(start, end, 0.35);
        const arrowStemGeo = new THREE.BoxGeometry(0.06, 0.01, 0.45);
        const arrowStem = new THREE.Mesh(arrowStemGeo, whitePaintMat);
        arrowStem.position.set(arrowPos.x, 0.085, arrowPos.z);
        arrowStem.lookAt(arrowPos.x + dir.x, 0.085, arrowPos.z + dir.z);
        roadGroup.add(arrowStem);

        const arrowHeadGeo = new THREE.ConeGeometry(0.12, 0.25, 3);
        const arrowHead = new THREE.Mesh(arrowHeadGeo, whitePaintMat);
        const headPos = arrowPos.clone().add(dir.clone().normalize().multiplyScalar(0.3));
        arrowHead.position.set(headPos.x, 0.085, headPos.z);
        arrowHead.rotation.x = Math.PI / 2;
        arrowHead.rotation.z = -Math.atan2(dir.z, dir.x) - Math.PI / 2;
        roadGroup.add(arrowHead);
      }
    }

    // 6. Dynamic Traffic Flow Strip / Congestion Ribbon (Dải hiển thị lưu lượng như ảnh 1)
    const stripGeo = new THREE.BoxGeometry(0.14, 0.02, Math.max(0.1, len * 0.94));
    const stripMat = new THREE.MeshBasicMaterial({
      color: 0x10b981,
      transparent: true,
      opacity: 0.85,
    });
    const stripMesh = new THREE.Mesh(stripGeo, stripMat);
    stripMesh.position.set(mid.x, 0.085, mid.z);
    stripMesh.lookAt(end.x, 0.085, end.z);
    roadGroup.add(stripMesh);

    t.meshes.roads.push({
      edge_id: edge.edge_id,
      mesh,
      stripMesh,
      roadMat: asphaltMat,
      stripMat,
      start,
      end,
      len,
    });
  });
}

function build3DCityVehicles() {
  const t = state.three;
  if (!state.mapData || state.mapStyle === 'cyber') return;

  const vehGroup = new THREE.Group();
  t.scene.add(vehGroup);

  // 1. Yellow Urban Bus (Xe buýt vàng như ảnh 1)
  const edgeBus = state.mapData.edges[4] || state.mapData.edges[0];
  if (edgeBus) {
    const p1 = mapToWorld3D(edgeBus.x1, edgeBus.y1, 0.04);
    const p2 = mapToWorld3D(edgeBus.x2, edgeBus.y2, 0.04);
    const pos = new THREE.Vector3().lerpVectors(p1, p2, 0.65);
    const dir = new THREE.Vector3().subVectors(p2, p1).normalize();
    const perp = new THREE.Vector3(-dir.z, 0, dir.x).normalize();
    pos.add(perp.clone().multiplyScalar(0.38));

    const busGroup = new THREE.Group();
    busGroup.position.set(pos.x, 0.35, pos.z);
    busGroup.lookAt(pos.x + dir.x, 0.35, pos.z + dir.z);

    const busGeo = new THREE.BoxGeometry(0.85, 0.7, 2.2);
    const busMat = new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.4 });
    const bus = new THREE.Mesh(busGeo, busMat);
    bus.castShadow = true;
    busGroup.add(bus);

    const winGeo = new THREE.BoxGeometry(0.88, 0.25, 1.8);
    const winMat = new THREE.MeshBasicMaterial({ color: 0x1e293b });
    const win = new THREE.Mesh(winGeo, winMat);
    win.position.y = 0.12;
    busGroup.add(win);

    vehGroup.add(busGroup);
  }

  // 2. White Delivery Truck (Xe tải trắng như ảnh 1)
  const edgeTruck = state.mapData.edges[12] || state.mapData.edges[1];
  if (edgeTruck) {
    const p1 = mapToWorld3D(edgeTruck.x1, edgeTruck.y1, 0.04);
    const p2 = mapToWorld3D(edgeTruck.x2, edgeTruck.y2, 0.04);
    const pos = new THREE.Vector3().lerpVectors(p1, p2, 0.45);
    const dir = new THREE.Vector3().subVectors(p2, p1).normalize();
    const perp = new THREE.Vector3(-dir.z, 0, dir.x).normalize();
    pos.add(perp.clone().multiplyScalar(0.38));

    const truckGroup = new THREE.Group();
    truckGroup.position.set(pos.x, 0.38, pos.z);
    truckGroup.lookAt(pos.x + dir.x, 0.38, pos.z + dir.z);

    const cabGeo = new THREE.BoxGeometry(0.8, 0.65, 0.7);
    const cabMat = new THREE.MeshStandardMaterial({ color: 0x06b6d4, roughness: 0.3 });
    const cab = new THREE.Mesh(cabGeo, cabMat);
    cab.position.z = 0.55;
    cab.castShadow = true;
    truckGroup.add(cab);

    const cargoGeo = new THREE.BoxGeometry(0.82, 0.8, 1.2);
    const cargoMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.5 });
    const cargo = new THREE.Mesh(cargoGeo, cargoMat);
    cargo.position.set(0, 0.08, -0.4);
    cargo.castShadow = true;
    truckGroup.add(cargo);

    vehGroup.add(truckGroup);
  }

  // 3. Blue Sedan Car (Xe con màu xanh dương như ảnh 1)
  const edgeCar = state.mapData.edges[20] || state.mapData.edges[2];
  if (edgeCar) {
    const p1 = mapToWorld3D(edgeCar.x1, edgeCar.y1, 0.04);
    const p2 = mapToWorld3D(edgeCar.x2, edgeCar.y2, 0.04);
    const pos = new THREE.Vector3().lerpVectors(p1, p2, 0.5);
    const dir = new THREE.Vector3().subVectors(p2, p1).normalize();
    const perp = new THREE.Vector3(-dir.z, 0, dir.x).normalize();
    pos.add(perp.clone().multiplyScalar(0.38));

    const carGroup = new THREE.Group();
    carGroup.position.set(pos.x, 0.22, pos.z);
    carGroup.lookAt(pos.x + dir.x, 0.22, pos.z + dir.z);

    const carGeo = new THREE.BoxGeometry(0.72, 0.42, 1.25);
    const carMat = new THREE.MeshStandardMaterial({ color: 0x2563eb, roughness: 0.3, metalness: 0.5 });
    const car = new THREE.Mesh(carGeo, carMat);
    car.castShadow = true;
    carGroup.add(car);

    vehGroup.add(carGroup);
  }
}

function build3DHospitals() {
  const t = state.three;
  if (!state.mapData) return;

  const hospGroup = new THREE.Group();
  t.scene.add(hospGroup);
  t.meshes.hospitals = [];

  state.mapData.hospitals.forEach((hosp) => {
    const pos = mapToWorld3D(hosp.coord[0], hosp.coord[1], 0);

    // Hospital main building (white & red cross)
    const bGeo = new THREE.BoxGeometry(2.4, 2.0, 2.4);
    const bMat = new THREE.MeshStandardMaterial({
      color: 0xf8fafc,
      roughness: 0.4,
      metalness: 0.2,
    });
    const bMesh = new THREE.Mesh(bGeo, bMat);
    bMesh.position.set(pos.x, 1.0, pos.z);
    bMesh.castShadow = true;
    hospGroup.add(bMesh);

    // Helipad on roof
    const heliGeo = new THREE.CylinderGeometry(0.85, 0.85, 0.05, 24);
    const heliMat = new THREE.MeshBasicMaterial({ color: 0xdc2626 });
    const heli = new THREE.Mesh(heliGeo, heliMat);
    heli.position.set(pos.x, 2.05, pos.z);
    hospGroup.add(heli);

    // Rotating 3D Red Cross on roof
    const crossGroup = new THREE.Group();
    const cBar1 = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.85, 0.15), new THREE.MeshBasicMaterial({ color: 0xef4444 }));
    const cBar2 = new THREE.Mesh(new THREE.BoxGeometry(0.85, 0.3, 0.15), new THREE.MeshBasicMaterial({ color: 0xef4444 }));
    crossGroup.add(cBar1);
    crossGroup.add(cBar2);
    crossGroup.position.set(pos.x, 2.8, pos.z);
    hospGroup.add(crossGroup);

    t.meshes.hospitals.push({
      hospital_id: hosp.hospital_id,
      pos,
      crossGroup,
      data: hosp,
    });
  });
}

// Dynamic 3D Updates for Ambulances, Calls, Routes & Traffic
function update3DDynamics() {
  const t = state.three;
  if (!t.isAvailable || !state.simState) return;

  const sim = state.simState;
  const congMap = sim.edge_congestion || {};

  // 1. Update Road Colors & Glowing Flow
  t.meshes.roads.forEach((r) => {
    const cong = congMap[r.edge_id] || 1;
    let colorHex = 0x10b981;
    let stripHex = 0x34d399;
    if (cong === 2) {
      colorHex = 0xf59e0b;
      stripHex = 0xfbbf24;
    } else if (cong === 3) {
      colorHex = 0xef4444;
      stripHex = 0xf87171;
    }
    r.roadMat.color.setHex(colorHex);
    r.stripMat.color.setHex(stripHex);
  });

  // 2. Rotate Hospital Roof Crosses
  t.meshes.hospitals.forEach((h) => {
    h.crossGroup.rotation.y = state.animTime / 1000;
  });

  // 3. Dynamic Ambulances in 3D
  update3DAmbulances();

  // 4. Dynamic Emergency Calls in 3D
  update3DCalls();

  // 5. Projected Razor-Sharp HTML Badges
  update3DProjectedBadges();
}

function update3DAmbulances() {
  const t = state.three;
  const ambulances = state.simState.ambulances || [];

  // Remove old ambulance meshes and old route lines
  t.meshes.ambulances.forEach((obj) => t.scene.remove(obj.group));
  t.meshes.ambulances = [];

  t.meshes.routeLines.forEach((rg) => t.scene.remove(rg));
  t.meshes.routeLines = [];

  ambulances.forEach((amb) => {
    const pos = mapToWorld3D(amb.coord[0], amb.coord[1], 0.28);
    const ambGroup = new THREE.Group();
    ambGroup.position.copy(pos);

    // Calculate heading direction to orient vehicle forward
    if (amb.route_coords && amb.route_coords.length >= 2) {
      const pNext = mapToWorld3D(amb.route_coords[1][0], amb.route_coords[1][1], 0);
      const headingAngle = Math.atan2(pNext.x - pos.x, pNext.z - pos.z);
      ambGroup.rotation.y = headingAngle;
    }

    // Ambulance Body (Van box + Cabin)
    const bodyGeo = new THREE.BoxGeometry(0.85, 0.65, 1.45);
    const bodyMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.3,
      metalness: 0.2,
    });
    const body = new THREE.Mesh(bodyGeo, bodyMat);
    body.position.y = 0.25;
    body.castShadow = true;
    ambGroup.add(body);

    // Red Emergency Side Livery Stripe
    const stripeGeo = new THREE.BoxGeometry(0.87, 0.14, 1.40);
    const stripeMat = new THREE.MeshBasicMaterial({ color: 0xef4444 });
    const stripe = new THREE.Mesh(stripeGeo, stripeMat);
    stripe.position.y = 0.25;
    ambGroup.add(stripe);

    // Red Cross emblems on side
    const crossBar1 = new THREE.Mesh(new THREE.BoxGeometry(0.88, 0.24, 0.07), new THREE.MeshBasicMaterial({ color: 0xef4444 }));
    crossBar1.position.set(0, 0.38, 0.1);
    ambGroup.add(crossBar1);
    const crossBar2 = new THREE.Mesh(new THREE.BoxGeometry(0.88, 0.07, 0.24), new THREE.MeshBasicMaterial({ color: 0xef4444 }));
    crossBar2.position.set(0, 0.38, 0.1);
    ambGroup.add(crossBar2);

    // Windshield & Cabin Glass
    const glassGeo = new THREE.BoxGeometry(0.82, 0.26, 0.45);
    const glassMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.2, metalness: 0.8 });
    const glass = new THREE.Mesh(glassGeo, glassMat);
    glass.position.set(0, 0.35, 0.42);
    ambGroup.add(glass);

    // 4 Rubber Wheels
    const wheelGeo = new THREE.CylinderGeometry(0.14, 0.14, 0.12, 12);
    const wheelMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.8 });
    const wheelOffsets = [
      [-0.44, 0.08, 0.45],
      [0.44, 0.08, 0.45],
      [-0.44, 0.08, -0.45],
      [0.44, 0.08, -0.45],
    ];
    wheelOffsets.forEach(([wx, wy, wz]) => {
      const wheel = new THREE.Mesh(wheelGeo, wheelMat);
      wheel.rotation.z = Math.PI / 2;
      wheel.position.set(wx, wy, wz);
      ambGroup.add(wheel);
    });

    // Strobe Lightbar on Roof (🔴 Red / 🔵 Blue Flashing LEDs)
    const isResponding = ['Đang đến cuộc gọi', 'Đang tới bệnh viện'].includes(amb.status);
    const flashLeft = (Math.sin(state.animTime / 80) > 0);

    const barBase = new THREE.Mesh(new THREE.BoxGeometry(0.65, 0.08, 0.16), new THREE.MeshStandardMaterial({ color: 0x334155 }));
    barBase.position.y = 0.62;
    ambGroup.add(barBase);

    const ledLeft = new THREE.Mesh(
      new THREE.BoxGeometry(0.24, 0.10, 0.14),
      new THREE.MeshBasicMaterial({ color: isResponding ? (flashLeft ? 0xef4444 : 0x475569) : 0x06b6d4 })
    );
    ledLeft.position.set(-0.18, 0.66, 0);
    ambGroup.add(ledLeft);

    const ledRight = new THREE.Mesh(
      new THREE.BoxGeometry(0.24, 0.10, 0.14),
      new THREE.MeshBasicMaterial({ color: isResponding ? (!flashLeft ? 0x3b82f6 : 0x475569) : 0x06b6d4 })
    );
    ledRight.position.set(0.18, 0.66, 0);
    ambGroup.add(ledRight);

    // Ground Halos
    let haloColor = 0x06b6d4;
    if (amb.status === 'Đang đến cuộc gọi') haloColor = 0xf59e0b;
    if (amb.status === 'Đang tới bệnh viện') haloColor = 0xef4444;
    if (amb.status === 'Xử lý tại cuộc gọi') haloColor = 0xa855f7;

    const haloGeo = new THREE.RingGeometry(0.7, 0.9, 24);
    const haloMat = new THREE.MeshBasicMaterial({
      color: haloColor,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.6,
    });
    const halo = new THREE.Mesh(haloGeo, haloMat);
    halo.rotation.x = -Math.PI / 2;
    halo.position.y = -0.22;
    ambGroup.add(halo);

    // Red Trajectory Ribbon with Directional Chevron Arrows (Dải đường cong đỏ dẫn hướng như ảnh 1!)
    if (amb.route_coords && amb.route_coords.length >= 2 && amb.status !== 'Rảnh') {
      const routeGroup = new THREE.Group();

      for (let i = 0; i < amb.route_coords.length - 1; i++) {
        const rc1 = mapToWorld3D(amb.route_coords[i][0], amb.route_coords[i][1], 0.12);
        const rc2 = mapToWorld3D(amb.route_coords[i + 1][0], amb.route_coords[i + 1][1], 0.12);
        const rDir = new THREE.Vector3().subVectors(rc2, rc1);
        const rLen = rDir.length();
        if (rLen < 0.1) continue;

        const rMid = new THREE.Vector3().addVectors(rc1, rc2).multiplyScalar(0.5);

        // Thick curved trajectory red ribbon
        const rGeo = new THREE.BoxGeometry(0.22, 0.025, rLen);
        const rMat = new THREE.MeshBasicMaterial({
          color: amb.status === 'Đang tới bệnh viện' ? 0xef4444 : 0xf97316,
          transparent: true,
          opacity: 0.9,
        });
        const rMesh = new THREE.Mesh(rGeo, rMat);
        rMesh.position.set(rMid.x, 0.11, rMid.z);
        rMesh.lookAt(rc2.x, 0.11, rc2.z);
        routeGroup.add(rMesh);

        // Directional Chevron Arrowheads (Mũi tên đỏ chỉ hướng như ảnh 1)
        if (rLen > 0.8) {
          const arrowHeadGeo = new THREE.ConeGeometry(0.18, 0.32, 4);
          const arrowHeadMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
          const arrowHead = new THREE.Mesh(arrowHeadGeo, arrowHeadMat);
          arrowHead.position.set(rMid.x, 0.13, rMid.z);
          arrowHead.rotation.x = Math.PI / 2;
          arrowHead.rotation.z = -Math.atan2(rDir.z, rDir.x) - Math.PI / 2;
          routeGroup.add(arrowHead);
        }
      }

      t.scene.add(routeGroup);
      t.meshes.routeLines.push(routeGroup);
    }

    t.scene.add(ambGroup);
    t.meshes.ambulances.push({ id: amb.id, group: ambGroup, pos, data: amb });
  });
}

function update3DCalls() {
  const t = state.three;
  const calls = state.simState.calls || [];

  // Remove old call meshes
  t.meshes.calls.forEach((obj) => t.scene.remove(obj.group));
  t.meshes.calls = [];

  calls.forEach((call) => {
    if (!['Yêu cầu xử lý', 'Đợi xe cứu thương', 'Đang xử lý'].includes(call.status)) return;

    const pos = mapToWorld3D(call.coord[0], call.coord[1], 0.2);
    const callGroup = new THREE.Group();
    callGroup.position.copy(pos);

    let hexColor = 0xfbbf24; // M1
    if (call.severity === 2) hexColor = 0xf97316; // M2
    if (call.severity === 3) hexColor = 0xef4444; // M3

    // Floating 3D Octahedron / Crystal
    const gemGeo = new THREE.OctahedronGeometry(0.65, 0);
    const gemMat = new THREE.MeshStandardMaterial({
      color: hexColor,
      emissive: hexColor,
      emissiveIntensity: 0.45,
      roughness: 0.2,
      metalness: 0.8,
    });
    const gem = new THREE.Mesh(gemGeo, gemMat);
    gem.position.y = 1.6 + Math.sin(state.animTime / 250) * 0.25;
    gem.rotation.y = state.animTime / 400;
    gem.rotation.x = 0.3;
    callGroup.add(gem);

    // Pulsing ground radar beacon
    const pulse = (Math.sin(state.animTime / 200) + 1) / 2;
    const ringGeo = new THREE.RingGeometry(0.8, 1.0 + pulse * 1.5, 32);
    const ringMat = new THREE.MeshBasicMaterial({
      color: hexColor,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 1 - pulse * 0.8,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.08;
    callGroup.add(ring);

    t.scene.add(callGroup);
    t.meshes.calls.push({ id: call.id, group: callGroup, pos, data: call });
  });
}

// Project 3D World Positions to Crisp 2D HTML/CSS Badges ("hình ảnh rõ ràng")
function update3DProjectedBadges() {
  if (state.viewMode !== '3d' || !state.three.isAvailable) {
    dom.badgesOverlay3d.innerHTML = '';
    return;
  }

  const container = dom.badgesOverlay3d;
  let html = '';

  // 1. Ambulance Badges
  state.three.meshes.ambulances.forEach((amb) => {
    const sPos = world3DToScreen(new THREE.Vector3(amb.pos.x, 1.4, amb.pos.z));
    if (sPos && sPos.dist < 85) {
      let stColor = '#06b6d4';
      if (amb.data.status === 'Đang đến cuộc gọi') stColor = '#f59e0b';
      if (amb.data.status === 'Xử lý tại cuộc gọi') stColor = '#a855f7';
      if (amb.data.status === 'Đang tới bệnh viện') stColor = '#f43f5e';
      if (amb.data.status === 'Xử lý tại bệnh viện') stColor = '#10b981';

      html += `
        <div class="badge-3d amb-badge" style="left: ${sPos.x}px; top: ${sPos.y}px; background: ${stColor};" onclick="handle3DBadgeClick('ambulance', ${amb.id})">
          🚑 Xe ${amb.id} (${amb.data.current_speed} km/h)
        </div>
      `;
    }
  });

  // 2. Emergency Call Badges
  state.three.meshes.calls.forEach((c) => {
    const sPos = world3DToScreen(new THREE.Vector3(c.pos.x, 2.6, c.pos.z));
    if (sPos && sPos.dist < 85) {
      let sevBg = c.data.severity === 3 ? '#ef4444' : (c.data.severity === 2 ? '#f97316' : '#eab308');
      html += `
        <div class="badge-3d call-badge-3d" style="left: ${sPos.x}px; top: ${sPos.y}px; background: ${sevBg};" onclick="handle3DBadgeClick('call', ${c.id})">
          📞 C#${c.id} (Mức ${c.data.severity}) ⏳${c.data.time_to_deadline}p
        </div>
      `;
    }
  });

  // 3. Hospital Badges
  state.three.meshes.hospitals.forEach((h) => {
    const sPos = world3DToScreen(new THREE.Vector3(h.pos.x, 3.4, h.pos.z));
    if (sPos && sPos.dist < 90) {
      html += `
        <div class="badge-3d hosp-badge" style="left: ${sPos.x}px; top: ${sPos.y}px;" onclick="handle3DBadgeClick('hospital', ${h.hospital_id})">
          ✚ BV ${h.hospital_id}
        </div>
      `;
    }
  });

  // 4. Central Nodes (when camera is close enough)
  if (state.three.radius < 50) {
    state.three.meshes.nodes.forEach((n) => {
      if (n.data.is_central || state.three.radius < 30) {
        const sPos = world3DToScreen(new THREE.Vector3(n.pos.x, 0.4, n.pos.z));
        if (sPos && sPos.dist < 60) {
          html += `
            <div class="badge-3d node-badge ${n.data.is_central ? 'central' : ''}" style="left: ${sPos.x}px; top: ${sPos.y}px;" onclick="handle3DBadgeClick('node', ${n.id})">
              ${n.id}
            </div>
          `;
        }
      }
    });
  }

  container.innerHTML = html;
}

window.handle3DBadgeClick = function(type, id) {
  if (type === 'ambulance') {
    const amb = (state.simState.ambulances || []).find((a) => a.id === id);
    if (amb) showEntityPopup('ambulance', amb);
  } else if (type === 'call') {
    const call = (state.simState.calls || []).find((c) => c.id === id);
    if (call) showEntityPopup('call', call);
  } else if (type === 'hospital') {
    const hosp = (state.mapData.hospitals || []).find((h) => h.hospital_id === id);
    if (hosp) showEntityPopup('hospital', hosp);
  } else if (type === 'node') {
    const node = (state.mapData.nodes || []).find((n) => n.id === id);
    if (node) showEntityPopup('node', node);
  }
};

// =========================================================================
// CANVAS 2D RENDERING (FALLBACK & 2D MODE)
// =========================================================================
function resizeCanvas() {
  const rect = dom.canvasWrapper.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;

  // 2D Canvas
  dom.canvas2d.width = rect.width * dpr;
  dom.canvas2d.height = rect.height * dpr;
  ctx2d.resetTransform();
  ctx2d.scale(dpr, dpr);

  // 3D Canvas
  if (state.three.renderer && state.three.camera) {
    state.three.camera.aspect = rect.width / rect.height;
    state.three.camera.updateProjectionMatrix();
    state.three.renderer.setSize(rect.width, rect.height);
  }
}

function worldToScreen2D(wx, wy) {
  if (!state.mapData) return { x: 0, y: 0 };
  const bounds = state.mapData.bounds;
  const rect = dom.canvasWrapper.getBoundingClientRect();
  const padding = 50;

  const wWidth = bounds.max_x - bounds.min_x;
  const wHeight = bounds.max_y - bounds.min_y;

  const baseScale = Math.min(
    (rect.width - padding * 2) / wWidth,
    (rect.height - padding * 2) / wHeight
  );

  const effScale = baseScale * state.view.zoom;
  const sx = rect.width / 2 + (wx - (bounds.min_x + wWidth / 2)) * effScale + state.view.panX;
  const sy = rect.height / 2 - (wy - (bounds.min_y + wHeight / 2)) * effScale + state.view.panY;

  return { x: sx, y: sy, scale: effScale };
}

function fitMapToCanvas() {
  state.view.panX = 0;
  state.view.panY = 0;
  state.view.zoom = 1.0;
  state.three.target = { x: 0, y: 0, z: 0 };
  state.three.radius = 42;
  state.three.theta = Math.PI / 4;
  state.three.phi = Math.PI / 3.2;
  update3DCameraPosition();
}

function renderLoop(timestamp) {
  state.animTime = timestamp || performance.now();

  try {
    if (state.viewMode === '3d' && state.three.isAvailable && state.three.renderer) {
      update3DDynamics();
      state.three.renderer.render(state.three.scene, state.three.camera);
    } else {
      drawScene2D();
    }
  } catch (err) {
    console.error('Error during render loop:', err);
  }

  requestAnimationFrame(renderLoop);
}

function drawScene2D() {
  if (!state.mapData || !state.simState) return;

  const rect = dom.canvasWrapper.getBoundingClientRect();
  ctx2d.clearRect(0, 0, rect.width, rect.height);

  const isRealistic = state.mapStyle !== 'cyber';
  if (isRealistic) {
    // 1. Lush Green Turf Base (Thảm cỏ tự nhiên xanh mướt như ảnh mẫu)
    ctx2d.save();
    ctx2d.fillStyle = '#2e7d32';
    ctx2d.fillRect(0, 0, rect.width, rect.height);

    // 2. Lawn Grid / Parcel markings (Phân ô sa hình như ảnh 2)
    ctx2d.strokeStyle = 'rgba(76, 175, 80, 0.28)';
    ctx2d.lineWidth = 1;
    const gridSize = 45 * Math.max(0.6, state.view.zoom);
    const startX = state.view.panX % gridSize;
    const startY = state.view.panY % gridSize;
    for (let x = startX; x < rect.width; x += gridSize) {
      ctx2d.beginPath();
      ctx2d.moveTo(x, 0);
      ctx2d.lineTo(x, rect.height);
      ctx2d.stroke();
    }
    for (let y = startY; y < rect.height; y += gridSize) {
      ctx2d.beginPath();
      ctx2d.moveTo(0, y);
      ctx2d.lineTo(rect.width, y);
      ctx2d.stroke();
    }
    ctx2d.restore();
  }

  drawRoadNetwork2D();
  drawNodes2D();
  drawHospitals2D();
  drawCalls2D();
  drawAmbulanceRoutes2D();
  drawAmbulances2D();
}

function drawRoadNetwork2D() {
  const edges = state.mapData.edges;
  const congestionMap = state.simState.edge_congestion || {};
  const isHoveredEdge = state.hoveredEntity && state.hoveredEntity.type === 'edge';
  const isRealistic = state.mapStyle !== 'cyber';

  edges.forEach((edge) => {
    const uPos = worldToScreen2D(edge.x1, edge.y1);
    const vPos = worldToScreen2D(edge.x2, edge.y2);

    const dx = vPos.x - uPos.x;
    const dy = vPos.y - uPos.y;
    const dist = Math.hypot(dx, dy);
    if (dist < 1) return;

    const nx = -dy / dist;
    const ny = dx / dist;

    const laneOffset = 3.5 * Math.max(0.6, Math.min(2.0, state.view.zoom));
    const startX = uPos.x + nx * laneOffset;
    const startY = uPos.y + ny * laneOffset;
    const endX = vPos.x + nx * laneOffset;
    const endY = vPos.y + ny * laneOffset;

    const cong = congestionMap[edge.edge_id] || edge.congestion;
    let color = '#10b981';
    if (cong === 2) color = '#f59e0b';
    if (cong === 3) color = '#ef4444';

    const isHovered = isHoveredEdge && state.hoveredEntity.data.edge_id === edge.edge_id;

    ctx2d.save();

    if (isRealistic) {
      // Outer yellow curb / sidewalk border (Viền vàng đảo sa hình - Ảnh 2)
      ctx2d.beginPath();
      ctx2d.moveTo(startX, startY);
      ctx2d.lineTo(endX, endY);
      ctx2d.strokeStyle = '#facc15';
      ctx2d.lineWidth = 11 * Math.max(0.6, Math.min(1.8, state.view.zoom));
      ctx2d.lineCap = 'round';
      ctx2d.stroke();

      // Dark charcoal asphalt road bed (Mặt đường nhựa tối màu - Ảnh 1 & 2)
      ctx2d.beginPath();
      ctx2d.moveTo(startX, startY);
      ctx2d.lineTo(endX, endY);
      ctx2d.strokeStyle = '#2b303c';
      ctx2d.lineWidth = 8.5 * Math.max(0.6, Math.min(1.8, state.view.zoom));
      ctx2d.lineCap = 'round';
      ctx2d.stroke();

      // White dashed center line (Vạch tim đường đứt đoạn trắng - Ảnh 1 & 2)
      ctx2d.beginPath();
      ctx2d.setLineDash([5, 5]);
      ctx2d.moveTo(startX, startY);
      ctx2d.lineTo(endX, endY);
      ctx2d.strokeStyle = 'rgba(255, 255, 255, 0.75)';
      ctx2d.lineWidth = 1.2;
      ctx2d.stroke();
      ctx2d.setLineDash([]);
    }

    // Congestion ribbon
    ctx2d.beginPath();
    ctx2d.moveTo(startX, startY);
    ctx2d.lineTo(endX, endY);
    ctx2d.strokeStyle = isHovered ? '#60a5fa' : color;
    ctx2d.lineWidth = isHovered ? 4.5 : (isRealistic ? 2.0 : 2.5);
    ctx2d.lineCap = 'round';
    ctx2d.stroke();

    // White directional arrow painted on road surface (Mũi tên phân làn - Ảnh 1)
    if (dist > 30) {
      const arrowPosRatio = 0.55;
      const ax = startX + (endX - startX) * arrowPosRatio;
      const ay = startY + (endY - startY) * arrowPosRatio;
      const angle = Math.atan2(endY - startY, endX - startX);

      const arrowSize = 6 * Math.max(0.7, Math.min(1.8, state.view.zoom));
      ctx2d.beginPath();
      ctx2d.moveTo(ax, ay);
      ctx2d.lineTo(
        ax - arrowSize * Math.cos(angle - Math.PI / 6),
        ay - arrowSize * Math.sin(angle - Math.PI / 6)
      );
      ctx2d.lineTo(
        ax - arrowSize * Math.cos(angle + Math.PI / 6),
        ay - arrowSize * Math.sin(angle + Math.PI / 6)
      );
      ctx2d.closePath();
      ctx2d.fillStyle = isHovered ? '#93c5fd' : (isRealistic ? '#ffffff' : color);
      ctx2d.fill();
    }
    ctx2d.restore();
  });
}

function drawNodes2D() {
  const nodes = state.mapData.nodes;
  const isRealistic = state.mapStyle !== 'cyber';

  nodes.forEach((node) => {
    const pos = worldToScreen2D(node.x, node.y);
    const isCentral = node.is_central;
    const radius = (isCentral ? 6.5 : 4.5) * Math.max(0.6, Math.min(1.6, state.view.zoom));

    ctx2d.save();

    if (isRealistic) {
      // Asphalt junction circle with yellow border
      ctx2d.beginPath();
      ctx2d.arc(pos.x, pos.y, radius * 1.5, 0, Math.PI * 2);
      ctx2d.fillStyle = '#2b303c';
      ctx2d.fill();
      ctx2d.lineWidth = 1.5;
      ctx2d.strokeStyle = '#facc15';
      ctx2d.stroke();

      // Zebra crossing markings at intersections (Vạch người đi bộ - Ảnh 1)
      if (isCentral) {
        ctx2d.fillStyle = '#ffffff';
        for (let a = 0; a < 4; a++) {
          const ang = (a * Math.PI) / 2;
          const cx = pos.x + Math.cos(ang) * (radius * 1.15);
          const cy = pos.y + Math.sin(ang) * (radius * 1.15);
          ctx2d.fillRect(cx - 2, cy - 2, 4, 4);
        }
      }
    }

    ctx2d.beginPath();
    ctx2d.arc(pos.x, pos.y, radius, 0, Math.PI * 2);
    ctx2d.fillStyle = isCentral ? '#8b5cf6' : (isRealistic ? '#475569' : '#334155');
    ctx2d.fill();
    ctx2d.lineWidth = 1.5;
    ctx2d.strokeStyle = isCentral ? '#c084fc' : (isRealistic ? '#cbd5e1' : '#64748b');
    ctx2d.stroke();

    if (state.view.zoom > 0.8 || isCentral) {
      ctx2d.fillStyle = isCentral ? '#f3e8ff' : (isRealistic ? '#ffffff' : '#94a3b8');
      ctx2d.font = `${Math.max(9, Math.round(10 * state.view.zoom))}px 'JetBrains Mono', monospace`;
      ctx2d.textAlign = 'center';
      ctx2d.textBaseline = 'middle';
      ctx2d.fillText(node.id, pos.x, pos.y - radius - 7);
    }
    ctx2d.restore();
  });
}

function drawHospitals2D() {
  const hospitals = state.mapData.hospitals;
  hospitals.forEach((hosp) => {
    const pos = worldToScreen2D(hosp.coord[0], hosp.coord[1]);
    const size = 16 * Math.max(0.8, Math.min(2.0, state.view.zoom));

    ctx2d.save();
    ctx2d.beginPath();
    ctx2d.arc(pos.x, pos.y, size / 2, 0, Math.PI * 2);
    ctx2d.fillStyle = '#ef4444';
    ctx2d.fill();
    ctx2d.lineWidth = 2;
    ctx2d.strokeStyle = '#fff';
    ctx2d.stroke();

    ctx2d.fillStyle = '#fff';
    const crossW = size * 0.22;
    const crossL = size * 0.6;
    ctx2d.fillRect(pos.x - crossW / 2, pos.y - crossL / 2, crossW, crossL);
    ctx2d.fillRect(pos.x - crossL / 2, pos.y - crossW / 2, crossL, crossW);

    ctx2d.font = `bold ${Math.max(10, Math.round(11 * state.view.zoom))}px Inter, sans-serif`;
    ctx2d.textAlign = 'center';
    ctx2d.textBaseline = 'top';
    ctx2d.fillText(`BV ${hosp.hospital_id}`, pos.x, pos.y + size / 2 + 3);
    ctx2d.restore();
  });
}

function drawCalls2D() {
  const calls = state.simState.calls || [];
  const pulse = (Math.sin(state.animTime / 180) + 1) / 2;

  calls.forEach((call) => {
    if (!['Yêu cầu xử lý', 'Đợi xe cứu thương', 'Đang xử lý'].includes(call.status)) return;
    const pos = worldToScreen2D(call.coord[0], call.coord[1]);

    let sevColor = '#fbbf24';
    if (call.severity === 2) sevColor = '#fb923c';
    if (call.severity === 3) sevColor = '#ef4444';

    ctx2d.save();
    if (call.status === 'Yêu cầu xử lý') {
      const rippleRadius = (12 + pulse * 18) * Math.max(0.8, state.view.zoom);
      ctx2d.beginPath();
      ctx2d.arc(pos.x, pos.y, rippleRadius, 0, Math.PI * 2);
      ctx2d.strokeStyle = sevColor;
      ctx2d.lineWidth = 2;
      ctx2d.globalAlpha = 1 - pulse;
      ctx2d.stroke();
      ctx2d.globalAlpha = 1.0;
    }

    const baseRadius = 11 * Math.max(0.8, Math.min(1.8, state.view.zoom));
    ctx2d.beginPath();
    ctx2d.arc(pos.x, pos.y, baseRadius, 0, Math.PI * 2);
    ctx2d.fillStyle = sevColor;
    ctx2d.fill();
    ctx2d.lineWidth = 2;
    ctx2d.strokeStyle = '#fff';
    ctx2d.stroke();

    ctx2d.fillStyle = '#0f172a';
    ctx2d.font = `bold ${Math.max(9, Math.round(10 * state.view.zoom))}px 'JetBrains Mono', monospace`;
    ctx2d.textAlign = 'center';
    ctx2d.textBaseline = 'middle';
    ctx2d.fillText(`C${call.id}`, pos.x, pos.y);

    ctx2d.fillStyle = '#f8fafc';
    ctx2d.font = `600 ${Math.max(9, Math.round(10 * state.view.zoom))}px Inter, sans-serif`;
    const tag = call.status === 'Yêu cầu xử lý' ? `⏳${call.time_to_deadline}p` : `🚑 #${call.assigned_ambulance_id || ''}`;
    ctx2d.fillText(tag, pos.x, pos.y - baseRadius - 6);
    ctx2d.restore();
  });
}

function drawAmbulanceRoutes2D() {
  const ambulances = state.simState.ambulances || [];
  const isRealistic = state.mapStyle !== 'cyber';

  ambulances.forEach((amb) => {
    if (!amb.route_coords || amb.route_coords.length < 2 || amb.status === 'Rảnh') return;

    ctx2d.save();
    ctx2d.beginPath();
    const startPos = worldToScreen2D(amb.route_coords[0][0], amb.route_coords[0][1]);
    ctx2d.moveTo(startPos.x, startPos.y);

    for (let i = 1; i < amb.route_coords.length; i++) {
      const pt = worldToScreen2D(amb.route_coords[i][0], amb.route_coords[i][1]);
      ctx2d.lineTo(pt.x, pt.y);
    }

    // Bold red route trajectory (Quỹ đạo màu đỏ uốn lượn như ảnh 1)
    let routeColor = isRealistic ? '#ef4444' : (amb.status === 'Đang tới bệnh viện' ? '#f43f5e' : '#f59e0b');
    ctx2d.strokeStyle = routeColor;
    ctx2d.lineWidth = isRealistic ? 4.5 : 2.5;
    ctx2d.lineCap = 'round';
    ctx2d.lineJoin = 'round';
    ctx2d.setLineDash([8, 6]);
    ctx2d.lineDashOffset = -state.animTime / 40;
    ctx2d.stroke();

    // Directional chevron / arrow at midway (Mũi tên chỉ hướng - Ảnh 1)
    if (amb.route_coords.length >= 2) {
      const midIdx = Math.floor(amb.route_coords.length / 2);
      const p1 = worldToScreen2D(amb.route_coords[midIdx - 1][0], amb.route_coords[midIdx - 1][1]);
      const p2 = worldToScreen2D(amb.route_coords[midIdx][0], amb.route_coords[midIdx][1]);
      const angle = Math.atan2(p2.y - p1.y, p2.x - p1.x);
      const ax = (p1.x + p2.x) / 2;
      const ay = (p1.y + p2.y) / 2;

      ctx2d.setLineDash([]);
      ctx2d.beginPath();
      ctx2d.moveTo(ax, ay);
      ctx2d.lineTo(ax - 9 * Math.cos(angle - Math.PI / 5), ay - 9 * Math.sin(angle - Math.PI / 5));
      ctx2d.lineTo(ax - 9 * Math.cos(angle + Math.PI / 5), ay - 9 * Math.sin(angle + Math.PI / 5));
      ctx2d.closePath();
      ctx2d.fillStyle = '#ffffff';
      ctx2d.fill();
    }

    ctx2d.restore();
  });
}

function drawAmbulances2D() {
  const ambulances = state.simState.ambulances || [];
  const pulse = (Math.sin(state.animTime / 150) + 1) / 2;

  ambulances.forEach((amb) => {
    const pos = worldToScreen2D(amb.coord[0], amb.coord[1]);
    let statusColor = '#06b6d4';
    if (amb.status === 'Đang đến cuộc gọi') statusColor = '#f59e0b';
    if (amb.status === 'Xử lý tại cuộc gọi') statusColor = '#a855f7';
    if (amb.status === 'Đang tới bệnh viện') statusColor = '#f43f5e';
    if (amb.status === 'Xử lý tại bệnh viện') statusColor = '#10b981';

    ctx2d.save();
    const ambRadius = 13 * Math.max(0.8, Math.min(1.8, state.view.zoom));
    ctx2d.beginPath();
    ctx2d.arc(pos.x, pos.y, ambRadius, 0, Math.PI * 2);
    ctx2d.fillStyle = statusColor;
    ctx2d.fill();
    ctx2d.lineWidth = 2;
    ctx2d.strokeStyle = '#ffffff';
    ctx2d.stroke();

    ctx2d.font = `${Math.max(12, Math.round(13 * state.view.zoom))}px Inter, sans-serif`;
    ctx2d.textAlign = 'center';
    ctx2d.textBaseline = 'middle';
    ctx2d.fillText('🚑', pos.x, pos.y - 1);

    ctx2d.fillStyle = '#ffffff';
    ctx2d.font = `bold ${Math.max(10, Math.round(10 * state.view.zoom))}px 'JetBrains Mono', monospace`;
    ctx2d.fillText(`Xe ${amb.id}`, pos.x, pos.y + ambRadius + 7);
    ctx2d.restore();
  });
}

// =========================================================================
// UI UPDATES & Q-LEARNING INTEGRATION
// =========================================================================
function updateUI() {
  if (!state.simState) return;

  const s = state.simState;
  const stats = s.stats;

  // Header Clocks & KPIs
  dom.clockMinute.textContent = s.current_minute;
  dom.clockMax.textContent = s.max_time;

  const progressPct = Math.min(100, (s.current_minute / s.max_time) * 100);
  dom.timeProgressBar.style.width = `${progressPct}%`;

  if (s.current_minute > s.max_time) {
    dom.simStatusText.textContent = `QUÁ GIỜ (${s.current_minute - s.max_time}p)`;
    dom.simStatusBadge.style.color = '#f59e0b';
  } else if (s.done) {
    dom.simStatusText.textContent = s.is_truncated ? 'DỪNG (TRUNCATED)' : 'HOÀN TẤT';
    dom.simStatusBadge.style.color = '#38bdf8';
  } else if (state.isPlaying) {
    if (state.dispatchMode === 'q_learning') {
      dom.simStatusText.textContent = 'Q-LEARNING';
      dom.simStatusBadge.style.color = '#c084fc';
    } else if (state.dispatchMode === 'sarsa') {
      dom.simStatusText.textContent = 'SARSA';
      dom.simStatusBadge.style.color = '#f59e0b';
    } else if (state.dispatchMode === 'monte_carlo') {
      dom.simStatusText.textContent = 'MONTE CARLO';
      dom.simStatusBadge.style.color = '#0284c7';
    } else {
      dom.simStatusText.textContent = 'ĐANG CHẠY';
      dom.simStatusBadge.style.color = '#34d399';
    }
  } else {
    dom.simStatusText.textContent = 'TẠM DỪNG';
    dom.simStatusBadge.style.color = '#94a3b8';
  }

  dom.kpiServed.textContent = stats.served_calls;
  dom.kpiPerfect.textContent = stats.perfect_calls;
  dom.kpiFailed.textContent = stats.failed_calls;
  dom.kpiReward.textContent = stats.total_reward.toFixed(2);
  dom.kpiReward.className = `kpi-num ${stats.total_reward < 0 ? 'text-danger' : 'text-success'}`;

  // Call Slots & Fleet
  renderCallSlots(s.slots || []);
  renderAmbulancesList(s.ambulances || []);

  // MDP Metrics Tab
  dom.mdpTotalReward.textContent = stats.total_reward.toFixed(2);
  dom.rWait.textContent = stats.reward_breakdown.wait_penalty > 0 ? `-${stats.reward_breakdown.wait_penalty.toFixed(2)}` : '0.00';
  dom.rFail.textContent = stats.reward_breakdown.failure_penalty > 0 ? `-${stats.reward_breakdown.failure_penalty.toFixed(2)}` : '0.00';
  dom.rDist.textContent = stats.reward_breakdown.distance_penalty > 0 ? `-${stats.reward_breakdown.distance_penalty.toFixed(2)}` : '0.00';
  dom.rBonus.textContent = stats.reward_breakdown.completion_bonus > 0 ? `+${stats.reward_breakdown.completion_bonus.toFixed(2)}` : '0.00';
  dom.rStep.textContent = stats.last_step_reward.toFixed(2);

  if (state.mapData) {
    dom.mdpPotentialActions.textContent = state.mapData.num_potential_actions;
  }
  dom.mdpValidActions.textContent = `${s.valid_action_count} / ${state.mapData ? state.mapData.num_potential_actions : 229}`;
  dom.mdpActionId.textContent = `#${s.last_action_id}`;
  dom.mdpDecodedAction.textContent = s.last_decoded_action && s.last_decoded_action.length
    ? JSON.stringify(s.last_decoded_action)
    : '[] (Không phân công)';

  dom.successRateBar.style.width = `${stats.success_rate}%`;
  dom.successRateText.textContent = `${stats.success_rate}% (${stats.served_calls}/${stats.served_calls + stats.failed_calls})`;

  // RL Tabs
  renderQLearningPanel(s.q_learning);
  renderSarsaPanel(s.sarsa);
  renderMonteCarloPanel(s.monte_carlo);

  // Logs
  if (s.recent_log) {
    updateLogView(s.recent_log);
  }
}

function renderQLearningPanel(qlData) {
  if (!qlData || !qlData.stats) return;

  dom.qlStatesCount.textContent = qlData.stats.num_states;
  dom.qlEntriesCount.textContent = qlData.stats.total_q_entries;
  dom.qlEpsilon.textContent = qlData.stats.epsilon;
  dom.qlStateKey.textContent = qlData.state_key || 'N/A';

  if (qlData.is_training) {
    dom.qlTrainStatus.innerHTML = `⏳ <strong>${qlData.training_progress}</strong>`;
    dom.qlTrainStatus.style.color = '#fbbf24';
  } else {
    dom.qlTrainStatus.innerHTML = `Trạng thái: <strong>${qlData.training_progress || 'Sẵn sàng thử nghiệm'}</strong>`;
    dom.qlTrainStatus.style.color = '#38bdf8';
  }

  // Render Top Candidate Actions
  dom.qlActionsContainer.innerHTML = '';
  const topActions = qlData.top_actions || [];

  if (topActions.length === 0) {
    dom.qlActionsContainer.innerHTML = '<div class="empty-hint">Không có hành động khả thi tại thời điểm này.</div>';
    return;
  }

  // Max Q-val for progress bar normalisation
  const maxQ = Math.max(1.0, ...topActions.map((a) => Math.abs(a.q_value)));

  topActions.forEach((act, idx) => {
    const isBest = idx === 0;
    const item = document.createElement('div');
    item.className = `ql-action-item ${isBest ? 'best-action' : ''}`;

    const pct = Math.min(100, Math.max(10, (Math.abs(act.q_value) / maxQ) * 100));

    item.innerHTML = `
      <div class="ql-action-header">
        <span class="ql-action-title">
          #${act.action_id}
          ${isBest ? '<span class="ql-best-tag">★ BEST</span>' : ''}
        </span>
        <span class="ql-action-qval">${act.q_value > 0 ? '+' : ''}${act.q_value.toFixed(2)}</span>
      </div>
      <div class="ql-action-bar-bg">
        <div class="ql-action-bar-fill" style="width: ${pct}%;"></div>
      </div>
      <div class="ql-action-desc">${act.description}</div>
    `;

    item.addEventListener('click', () => {
      if (state.dispatchMode === 'manual') {
        stepSimulation(1, act.action_id);
      }
    });

    dom.qlActionsContainer.appendChild(item);
  });
}

function renderSarsaPanel(sarsaData) {
  if (!sarsaData) return;
  if (dom.sarsaStatesCount) dom.sarsaStatesCount.textContent = sarsaData.num_states || 0;
  if (dom.sarsaEpsilon) dom.sarsaEpsilon.textContent = (sarsaData.epsilon !== undefined ? Number(sarsaData.epsilon).toFixed(4) : '0.0500');
  if (dom.sarsaChosenAction) {
    dom.sarsaChosenAction.textContent = sarsaData.description || `Action #${sarsaData.chosen_action ?? 0}`;
  }
  if (dom.sarsaTrainStatus) {
    if (state.simState && state.simState.is_training && state.simState.training_progress && state.simState.training_progress.includes('SARSA')) {
      dom.sarsaTrainStatus.innerHTML = `⏳ <strong>${state.simState.training_progress}</strong>`;
      dom.sarsaTrainStatus.style.color = '#f59e0b';
    } else {
      dom.sarsaTrainStatus.innerHTML = `Trạng thái: <strong>Sẵn sàng (Đã học ${sarsaData.training_history_len || 0} episodes)</strong>`;
      dom.sarsaTrainStatus.style.color = '#0284c7';
    }
  }
}

function renderMonteCarloPanel(mcData) {
  if (!mcData) return;
  if (dom.mcStatesCount) dom.mcStatesCount.textContent = mcData.num_states || 0;
  if (dom.mcEpsilon) dom.mcEpsilon.textContent = (mcData.epsilon !== undefined ? Number(mcData.epsilon).toFixed(4) : '0.0500');
  if (dom.mcChosenAction) {
    dom.mcChosenAction.textContent = mcData.description || `Action #${mcData.chosen_action ?? 0}`;
  }
  if (dom.mcTrainStatus) {
    if (state.simState && state.simState.is_training && state.simState.training_progress && state.simState.training_progress.includes('Monte Carlo')) {
      dom.mcTrainStatus.innerHTML = `⏳ <strong>${state.simState.training_progress}</strong>`;
      dom.mcTrainStatus.style.color = '#f59e0b';
    } else {
      dom.mcTrainStatus.innerHTML = `Trạng thái: <strong>Sẵn sàng (Đã học ${mcData.training_history_len || 0} episodes)</strong>`;
      dom.mcTrainStatus.style.color = '#0284c7';
    }
  }
}

function renderCallSlots(slots) {
  dom.slotsContainer.innerHTML = '';
  let occupiedCount = 0;

  slots.forEach((slot, idx) => {
    const card = document.createElement('div');
    if (slot) {
      occupiedCount++;
      card.className = 'slot-card occupied';
      let sevBadge = `<span class="call-badge sev-${slot.severity}">Mức ${slot.severity}</span>`;
      card.innerHTML = `
        <div class="slot-header">
          <span class="slot-name">SLOT ${idx} - Cuộc gọi #${slot.call_id}</span>
          ${sevBadge}
        </div>
        <div class="slot-details">
          <div>📍 Tuyến: N${slot.edge[0]} ➔ N${slot.edge[1]} (Cung #${slot.edge_id})</div>
          <div>⏱ Chờ: ${slot.wait_time}p | ⏳ Hạn còn: <strong>${slot.time_to_deadline}p</strong></div>
        </div>
      `;

      card.addEventListener('click', () => {
        if (state.dispatchMode === 'manual' && state.selectedAmbulanceId) {
          executeManualDispatch(state.selectedAmbulanceId, slot.call_id);
        } else {
          showEntityPopup('call', slot);
        }
      });
    } else {
      card.className = 'slot-card empty';
      card.innerHTML = `
        <div class="slot-header">
          <span class="slot-name">SLOT ${idx} (Trống)</span>
          <span class="badge">Sẵn sàng</span>
        </div>
        <div class="slot-details">Chưa có cuộc gọi PENDING</div>
      `;
    }
    dom.slotsContainer.appendChild(card);
  });

  dom.pendingBadge.textContent = `${occupiedCount}/3 Pending`;
}

function renderAmbulancesList(ambulances) {
  dom.ambulanceList.innerHTML = '';
  dom.fleetCount.textContent = ambulances.length;

  let idleCount = 0;
  ambulances.forEach((amb) => {
    if (amb.status === 'Rảnh') idleCount++;

    const card = document.createElement('div');
    const isSelected = state.selectedAmbulanceId === amb.id;
    card.className = `amb-card ${getAmbulanceStatusClass(amb.status)} ${isSelected ? 'selected-for-dispatch' : ''}`;

    let targetInfo = 'Rảnh rỗi';
    if (amb.target_name) {
      targetInfo = `🎯 Đích: ${amb.target_name}`;
    }

    card.innerHTML = `
      <div class="amb-header">
        <div class="amb-title">🚑 Xe ${amb.id}</div>
        <span class="amb-status-tag">${amb.status}</span>
      </div>
      <div class="amb-info-grid">
        <div>📍 Vị trí: N${amb.current_edge[0]}➔N${amb.current_edge[1]} (+${amb.distance_from_start}km)</div>
        <div>⚡ Tốc độ: ${amb.current_speed} km/h</div>
        <div class="full-span">${targetInfo}</div>
        <div class="full-span">🛣 Quãng đường đã chạy: ${amb.total_distance_traveled} km</div>
      </div>
    `;

    card.addEventListener('click', () => {
      if (state.dispatchMode === 'manual') {
        if (amb.status === 'Rảnh') {
          state.selectedAmbulanceId = isSelected ? null : amb.id;
          renderAmbulancesList(state.simState.ambulances);
          updateManualBanner();
        } else {
          alert(`Xe ${amb.id} đang bận (${amb.status}), chỉ có thể phân công xe đang Rảnh!`);
        }
      } else {
        showEntityPopup('ambulance', amb);
      }
    });

    dom.ambulanceList.appendChild(card);
  });

  dom.idleBadge.textContent = `${idleCount}/${ambulances.length} Rảnh`;
}

function getAmbulanceStatusClass(status) {
  switch (status) {
    case 'Rảnh': return 'status-idle';
    case 'Đang đến cuộc gọi': return 'status-enroute';
    case 'Xử lý tại cuộc gọi': return 'status-scene';
    case 'Đang tới bệnh viện': return 'status-hospital';
    case 'Xử lý tại bệnh viện': return 'status-handover';
    default: return '';
  }
}

function renderHospitalsList() {
  if (!state.mapData) return;
  dom.hospitalList.innerHTML = '';

  state.mapData.hospitals.forEach((hosp) => {
    const item = document.createElement('div');
    item.className = 'hosp-item';
    item.innerHTML = `
      <div class="hosp-name">
        <span class="hosp-cross">✚</span>
        <span>BV ${hosp.hospital_id}: ${hosp.name}</span>
      </div>
      <div class="hosp-meta">
        <div>Cung N${hosp.from_node}➔N${hosp.to_node}</div>
        <div>Bàn giao: ${hosp.handover_time} phút</div>
      </div>
    `;
    item.addEventListener('click', () => showEntityPopup('hospital', hosp));
    dom.hospitalList.appendChild(item);
  });
}

function updateLogView(logText) {
  dom.logText.textContent = logText;
  dom.logContainer.scrollTop = 0;
}

// =========================================================================
// SIMULATION CONTROL API CALLS
// =========================================================================
async function stepSimulation(count = 1, manualActionId = null) {
  try {
    let res;
    const bodyPayload = {
      count,
      auto_dispatch: state.dispatchMode !== 'manual',
      mode: state.dispatchMode,
    };
    if (manualActionId !== null) {
      bodyPayload.action = manualActionId;
    }

    if (count === 1) {
      res = await fetch('/api/step', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(bodyPayload),
      });
    } else {
      res = await fetch('/api/step_multi', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(bodyPayload),
      });
    }

    const prevState = state.simState;
    state.simState = await res.json();

    // Check events for audio feedback
    if (prevState && state.simState) {
      if (state.simState.stats.served_calls > prevState.stats.served_calls) {
        sfx.callCompleted();
      }
      if (state.simState.stats.failed_calls > prevState.stats.failed_calls) {
        sfx.callFailed();
      }
      if (state.simState.calls.length > prevState.calls.length) {
        sfx.callGenerated();
      }
      if (state.simState.last_decoded_action && state.simState.last_decoded_action.length > 0) {
        sfx.ambulanceDispatched();
      }
    }

    updateUI();

    if (state.simState.done && state.isPlaying) {
      stopPlayback();
    }
  } catch (err) {
    console.error('Lỗi khi thực hiện bước mô phỏng:', err);
    stopPlayback();
  }
}

async function executeManualDispatch(ambulanceId, callId) {
  try {
    const res = await fetch('/api/manual_dispatch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ambulance_id: ambulanceId, call_id: callId }),
    });

    state.simState = await res.json();
    sfx.ambulanceDispatched();

    state.selectedAmbulanceId = null;
    updateManualBanner();
    updateUI();
  } catch (err) {
    console.error('Lỗi khi phân công thủ công:', err);
  }
}

async function resetSimulation(config = null) {
  stopPlayback();
  try {
    const res = await fetch('/api/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ config }),
    });
    state.simState = await res.json();
    state.selectedAmbulanceId = null;
    updateManualBanner();
    updateUI();
  } catch (err) {
    console.error('Lỗi khi reset mô phỏng:', err);
  }
}

// Playback Loop
function startPlayback() {
  if (state.simState && state.simState.done) {
    resetSimulation();
  }
  state.isPlaying = true;
  dom.btnPlay.className = 'btn btn-primary';
  dom.btnPlay.style.background = 'linear-gradient(135deg, #10b981, #059669)';
  dom.playText.textContent = 'Tạm dừng';

  const runStep = async () => {
    if (!state.isPlaying) return;
    await stepSimulation(1);
    if (state.isPlaying && !state.simState.done) {
      state.playTimer = setTimeout(runStep, state.speedDelay);
    }
  };

  runStep();
}

function stopPlayback() {
  state.isPlaying = false;
  if (state.playTimer) {
    clearTimeout(state.playTimer);
    state.playTimer = null;
  }
  dom.btnPlay.className = 'btn btn-primary';
  dom.btnPlay.style.background = '';
  dom.playText.textContent = 'Chạy';
  updateUI();
}

function togglePlayback() {
  if (state.isPlaying) {
    stopPlayback();
  } else {
    startPlayback();
  }
}

// =========================================================================
// EVENT LISTENERS & POPUPS
// =========================================================================
function setupEventListeners() {
  // Playback controls
  dom.btnPlay.addEventListener('click', togglePlayback);
  dom.btnStep.addEventListener('click', () => stepSimulation(1));
  dom.btnStep10.addEventListener('click', () => stepSimulation(10));
  dom.btnReset.addEventListener('click', () => resetSimulation());

  // Speed slider
  dom.speedSlider.addEventListener('input', (e) => {
    const idx = parseInt(e.target.value, 10) - 1;
    state.speedDelay = SPEED_DELAYS[idx];
    dom.speedValText.textContent = SPEED_LABELS[idx];
  });

  // Sound toggle
  dom.btnSound.addEventListener('click', () => {
    state.soundEnabled = !state.soundEnabled;
    dom.soundIcon.textContent = state.soundEnabled ? '🔊' : '🔇';
  });

  // Export Log
  dom.btnExportLog.addEventListener('click', () => {
    window.open('/api/log_export', '_blank');
  });

  // Dispatch mode toggle (Heuristic, Q-Learning, SARSA, Monte Carlo, Manual)
  dom.modeAuto.addEventListener('click', () => {
    setDispatchMode('auto');
  });

  dom.modeQlearning.addEventListener('click', () => {
    setDispatchMode('q_learning');
  });

  if (dom.modeSarsa) {
    dom.modeSarsa.addEventListener('click', () => {
      setDispatchMode('sarsa');
    });
  }

  if (dom.modeMc) {
    dom.modeMc.addEventListener('click', () => {
      setDispatchMode('monte_carlo');
    });
  }

  dom.modeManual.addEventListener('click', () => {
    setDispatchMode('manual');
  });

  dom.btnCancelManual.addEventListener('click', () => {
    state.selectedAmbulanceId = null;
    updateManualBanner();
    renderAmbulancesList(state.simState.ambulances);
  });

  // 3D / 2D View Switchers
  dom.btnView3d.addEventListener('click', switchTo3DView);
  dom.btnView2d.addEventListener('click', switchTo2DView);

  // Map Theme Style Switcher (🌿 Sa hình thực tế / 🌙 Đô thị ban đêm)
  if (dom.btnThemeStyle) {
    dom.btnThemeStyle.addEventListener('click', toggleMapStyle);
  }

  // 3D Camera Presets
  dom.camIso.addEventListener('click', () => setCameraPreset('iso'));
  dom.camStreet.addEventListener('click', () => setCameraPreset('street'));
  dom.camTop.addEventListener('click', () => setCameraPreset('top'));
  dom.camFollow.addEventListener('click', () => setCameraPreset('follow'));

  // 3D Mouse Orbit & Pan Controls
  setup3DMouseControls();

  // 2D Mouse Zoom & Pan
  dom.btnZoomIn.addEventListener('click', () => {
    if (state.viewMode === '3d') {
      state.three.radius = Math.max(15, state.three.radius * 0.85);
      update3DCameraPosition();
    } else {
      state.view.zoom = Math.min(state.view.maxZoom, state.view.zoom * 1.25);
    }
  });

  dom.btnZoomOut.addEventListener('click', () => {
    if (state.viewMode === '3d') {
      state.three.radius = Math.min(90, state.three.radius * 1.15);
      update3DCameraPosition();
    } else {
      state.view.zoom = Math.max(state.view.minZoom, state.view.zoom / 1.25);
    }
  });

  dom.btnZoomFit.addEventListener('click', fitMapToCanvas);

  // 2D Canvas Mouse Dragging
  dom.canvas2d.addEventListener('mousedown', (e) => {
    state.view.isDragging = true;
    state.view.dragStartX = e.clientX - state.view.panX;
    state.view.dragStartY = e.clientY - state.view.panY;
  });

  window.addEventListener('mouseup', () => {
    state.view.isDragging = false;
  });

  window.addEventListener('mousemove', (e) => {
    if (state.view.isDragging && state.viewMode === '2d') {
      state.view.panX = e.clientX - state.view.dragStartX;
      state.view.panY = e.clientY - state.view.dragStartY;
    }
  });

  dom.canvas2d.addEventListener('wheel', (e) => {
    e.preventDefault();
    const zoomFactor = e.deltaY < 0 ? 1.15 : 0.85;
    state.view.zoom = Math.max(state.view.minZoom, Math.min(state.view.maxZoom, state.view.zoom * zoomFactor));
  }, { passive: false });

  // Q-Learning Training Buttons
  dom.btnQlTrain5.addEventListener('click', () => trainQLearning(5));
  dom.btnQlTrain15.addEventListener('click', () => trainQLearning(15));
  dom.btnQlReset.addEventListener('click', resetQLearningWeights);

  // SARSA Training Buttons
  if (dom.btnSarsaTrain10) dom.btnSarsaTrain10.addEventListener('click', () => trainSarsa(10));
  if (dom.btnSarsaTrain30) dom.btnSarsaTrain30.addEventListener('click', () => trainSarsa(30));

  // Monte Carlo Training Buttons
  if (dom.btnMcTrain15) dom.btnMcTrain15.addEventListener('click', () => trainMonteCarlo(15));
  if (dom.btnMcTrain50) dom.btnMcTrain50.addEventListener('click', () => trainMonteCarlo(50));

  // Popup
  dom.popupClose.addEventListener('click', closeEntityPopup);

  // Tabs & Nav Sync (Kemetra Executive Dashboard)
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach((c) => c.classList.remove('active'));

      btn.classList.add('active');
      const targetId = btn.dataset.tab;
      const targetEl = document.getElementById(targetId);
      if (targetEl) targetEl.classList.add('active');

      // Sync with left sidebar nav
      document.querySelectorAll('.nav-item').forEach((n) => {
        n.classList.toggle('active', n.dataset.nav === targetId);
      });
    });
  });

  // Left Sidebar Nav Items
  document.querySelectorAll('.nav-item[data-nav]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const targetNav = btn.dataset.nav;
      if (targetNav === 'live-map') {
        switchTo3DView();
        document.querySelectorAll('.nav-item').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      } else {
        const matchingTab = document.querySelector(`.tab-btn[data-tab="${targetNav}"]`);
        if (matchingTab) {
          matchingTab.click();
        }
      }
    });
  });

  // Nav Config Button
  const navBtnConfig = document.getElementById('nav-btn-config');
  if (navBtnConfig) {
    navBtnConfig.addEventListener('click', () => {
      dom.btnConfig.click();
    });
  }

  // Nav Help Button
  const navBtnHelp = document.getElementById('nav-btn-help');
  if (navBtnHelp) {
    navBtnHelp.addEventListener('click', () => {
      alert('KEMETRA DISPATCH COMMAND CENTER\n\n' +
            '• Phím Space: Chạy / Tạm dừng mô phỏng\n' +
            '• Phím Mũi tên phải (->): Tiến 1 phút\n' +
            '• 3D Controls: Kéo chuột trái để xoay, chuột phải để pan, con lăn cuộn để phóng to/thu nhỏ\n' +
            '• Phân công thủ công: Chọn chế độ "Thủ công", click 1 xe cứu thương rảnh, sau đó click 1 cuộc gọi đang chờ để phân công.');
    });
  }

  // Copy Log
  dom.btnCopyLog.addEventListener('click', () => {
    navigator.clipboard.writeText(dom.logText.textContent);
    alert('Đã sao chép nhật ký phút hiện tại vào clipboard!');
  });

  // Config Modal
  dom.btnConfig.addEventListener('click', () => {
    if (state.simState) {
      dom.cfgAmbulances.value = state.mapData.config.num_ambulances;
      dom.cfgLambda.value = state.mapData.config.poisson_lambda;
      dom.cfgMaxPending.value = state.mapData.config.max_pending_calls;
      dom.cfgMaxTime.value = state.mapData.config.max_time;
      dom.cfgOvertime.value = state.mapData.config.max_overtime;
      dom.cfgSeed.value = state.mapData.config.seed;
    }
    dom.configModal.style.display = 'flex';
  });

  dom.modalCloseBtn.addEventListener('click', () => dom.configModal.style.display = 'none');
  dom.btnModalCancel.addEventListener('click', () => dom.configModal.style.display = 'none');

  dom.btnModalSave.addEventListener('click', () => {
    const newCfg = {
      num_ambulances: parseInt(dom.cfgAmbulances.value, 10),
      poisson_lambda: parseFloat(dom.cfgLambda.value),
      max_pending_calls: parseInt(dom.cfgMaxPending.value, 10),
      max_time: parseInt(dom.cfgMaxTime.value, 10),
      max_overtime: parseInt(dom.cfgOvertime.value, 10),
      seed: parseInt(dom.cfgSeed.value, 10),
    };
    dom.configModal.style.display = 'none';
    resetSimulation(newCfg);
  });

  // Keyboard Shortcuts (Space for Play/Pause, Arrow Right for Step)
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    if (e.code === 'Space') {
      e.preventDefault();
      togglePlayback();
    } else if (e.code === 'ArrowRight') {
      e.preventDefault();
      stepSimulation(1);
    }
  });
}

function setDispatchMode(mode) {
  state.dispatchMode = mode;
  if (dom.modeAuto) dom.modeAuto.classList.toggle('active', mode === 'auto');
  if (dom.modeQlearning) dom.modeQlearning.classList.toggle('active', mode === 'q_learning');
  if (dom.modeSarsa) dom.modeSarsa.classList.toggle('active', mode === 'sarsa');
  if (dom.modeMc) dom.modeMc.classList.toggle('active', mode === 'monte_carlo');
  if (dom.modeManual) dom.modeManual.classList.toggle('active', mode === 'manual');

  state.selectedAmbulanceId = null;
  updateManualBanner();
  updateUI();
}

function switchTo3DView() {
  if (!state.three.isAvailable) return;
  state.viewMode = '3d';
  dom.btnView3d.classList.add('active');
  dom.btnView2d.classList.remove('active');
  dom.canvas3d.style.display = 'block';
  dom.canvas2d.style.display = 'none';
  dom.camPresetsGroup.style.display = 'flex';
  resizeCanvas();
}

function switchTo2DView() {
  state.viewMode = '2d';
  dom.btnView2d.classList.add('active');
  dom.btnView3d.classList.remove('active');
  dom.canvas2d.style.display = 'block';
  dom.canvas3d.style.display = 'none';
  dom.badgesOverlay3d.innerHTML = '';
  dom.camPresetsGroup.style.display = 'none';
  resizeCanvas();
}

function toggleMapStyle() {
  state.mapStyle = state.mapStyle === 'realistic' ? 'cyber' : 'realistic';
  const isReal = state.mapStyle === 'realistic';
  if (dom.btnThemeStyle) {
    dom.btnThemeStyle.textContent = isReal ? '🌿 Sa hình thực tế' : '🌙 Đô thị ban đêm';
    dom.btnThemeStyle.classList.toggle('active', isReal);
  }
  if (state.three.isAvailable && state.three.scene) {
    while (state.three.scene.children.length > 0) {
      state.three.scene.remove(state.three.scene.children[0]);
    }
    init3DScene();
  }
  updateUI();
}

function setCameraPreset(preset) {
  const t = state.three;
  t.camPreset = preset;

  dom.camIso.classList.toggle('active', preset === 'iso');
  dom.camStreet.classList.toggle('active', preset === 'street');
  dom.camTop.classList.toggle('active', preset === 'top');
  dom.camFollow.classList.toggle('active', preset === 'follow');

  if (preset === 'iso') {
    t.radius = 42;
    t.phi = Math.PI / 3.2;
    t.theta = Math.PI / 4;
    t.target = { x: 0, y: 0, z: 0 };
  } else if (preset === 'street') {
    t.radius = 28;
    t.phi = Math.PI / 2.3;
    t.theta = Math.PI / 5;
    t.target = { x: 0, y: 1.5, z: 0 };
  } else if (preset === 'top') {
    t.radius = 46;
    t.phi = 0.08; // Almost straight down
    t.theta = 0;
    t.target = { x: 0, y: 0, z: 0 };
  } else if (preset === 'follow') {
    // Find first moving ambulance
    const activeAmb = (state.simState.ambulances || []).find((a) => a.status !== 'Rảnh');
    if (activeAmb) {
      const p = mapToWorld3D(activeAmb.coord[0], activeAmb.coord[1], 0);
      t.target = { x: p.x, y: 0, z: p.z };
      t.radius = 22;
      t.phi = Math.PI / 2.6;
    }
  }

  update3DCameraPosition();
}

function setup3DMouseControls() {
  const t = state.three;
  const canvas = dom.canvas3d;

  canvas.addEventListener('contextmenu', (e) => e.preventDefault());

  canvas.addEventListener('mousedown', (e) => {
    if (e.button === 0) {
      t.isOrbiting = true;
    } else if (e.button === 2) {
      t.isPanning = true;
    }
    t.prevMouseX = e.clientX;
    t.prevMouseY = e.clientY;
  });

  window.addEventListener('mouseup', () => {
    t.isOrbiting = false;
    t.isPanning = false;
  });

  window.addEventListener('mousemove', (e) => {
    if (state.viewMode !== '3d') return;

    const deltaX = e.clientX - t.prevMouseX;
    const deltaY = e.clientY - t.prevMouseY;
    t.prevMouseX = e.clientX;
    t.prevMouseY = e.clientY;

    if (t.isOrbiting) {
      t.theta -= deltaX * 0.008;
      t.phi -= deltaY * 0.008;
      // Clamp polar angle to avoid flipping upside down
      t.phi = Math.max(0.05, Math.min(Math.PI / 2.05, t.phi));
      update3DCameraPosition();
    } else if (t.isPanning) {
      const panSpeed = 0.04 * (t.radius / 40);
      const right = new THREE.Vector3(Math.cos(t.theta), 0, -Math.sin(t.theta));
      const up = new THREE.Vector3(0, 1, 0);

      t.target.x -= (right.x * deltaX) * panSpeed;
      t.target.z -= (right.z * deltaX) * panSpeed;
      t.target.y += deltaY * panSpeed;
      update3DCameraPosition();
    }
  });

  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const zoomDelta = e.deltaY * 0.04;
    t.radius = Math.max(12, Math.min(95, t.radius + zoomDelta));
    update3DCameraPosition();
  }, { passive: false });
}

async function trainQLearning(episodes = 5) {
  dom.qlTrainStatus.innerHTML = `⏳ Đang gửi yêu cầu huấn luyện +${episodes} episodes...`;
  try {
    await fetch('/api/q_learning/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ episodes }),
    });
    // Poll status briefly
    setTimeout(async () => {
      const res = await fetch('/api/q_learning/status');
      const ql = await res.json();
      renderQLearningPanel({ ...ql, q_learning: ql });
    }, 1500);
  } catch (e) {
    dom.qlTrainStatus.textContent = `Lỗi: ${e}`;
  }
}

async function trainSarsa(episodes = 10) {
  if (dom.sarsaTrainStatus) {
    dom.sarsaTrainStatus.innerHTML = `⏳ Đang gửi yêu cầu huấn luyện SARSA +${episodes} episodes...`;
  }
  try {
    await fetch('/api/sarsa/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ episodes }),
    });
    setTimeout(async () => {
      const res = await fetch('/api/state');
      const st = await res.json();
      state.simState = st;
      updateUI();
    }, 1500);
  } catch (e) {
    if (dom.sarsaTrainStatus) dom.sarsaTrainStatus.textContent = `Lỗi: ${e}`;
  }
}

async function trainMonteCarlo(episodes = 15) {
  if (dom.mcTrainStatus) {
    dom.mcTrainStatus.innerHTML = `⏳ Đang gửi yêu cầu huấn luyện Monte Carlo +${episodes} episodes...`;
  }
  try {
    await fetch('/api/mc/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ episodes }),
    });
    setTimeout(async () => {
      const res = await fetch('/api/state');
      const st = await res.json();
      state.simState = st;
      updateUI();
    }, 1500);
  } catch (e) {
    if (dom.mcTrainStatus) dom.mcTrainStatus.textContent = `Lỗi: ${e}`;
  }
}

async function resetQLearningWeights() {
  if (!confirm('Bạn có chắc muốn nạp lại Q-Table?')) return;
  try {
    const res = await fetch('/api/q_learning/reset', { method: 'POST' });
    const data = await res.json();
    alert(`Đã nạp lại Q-Table thành công! (${data.stats.num_states} trạng thái)`);
    updateUI();
  } catch (e) {
    alert(`Lỗi: ${e}`);
  }
}

function updateManualBanner() {
  if (state.dispatchMode === 'manual') {
    dom.manualBanner.style.display = 'flex';
    if (state.selectedAmbulanceId) {
      document.getElementById('manual-instruction').textContent =
        `Đã chọn Xe ${state.selectedAmbulanceId}. Hãy CLICK vào một cuộc gọi (hoặc Slot) để phân công!`;
    } else {
      document.getElementById('manual-instruction').textContent =
        'Chế độ thủ công: Hãy CLICK chọn 1 xe cứu thương đang RẢNH (IDLE).';
    }
  } else {
    dom.manualBanner.style.display = 'none';
  }
}

function showEntityPopup(type, data) {
  dom.inspectorPopup.style.display = 'block';

  if (type === 'ambulance') {
    dom.popupTitle.textContent = `🚑 Xe Cứu Thương ${data.id}`;
    dom.popupBody.innerHTML = `
      <div><strong>Trạng thái:</strong> ${data.status}</div>
      <div><strong>Vị trí:</strong> N${data.current_edge[0]} ➔ N${data.current_edge[1]} (+${data.distance_from_start} km)</div>
      <div><strong>Vận tốc hiện tại:</strong> ${data.current_speed} km/h</div>
      <div><strong>Mục tiêu:</strong> ${data.target_name || 'Không'}</div>
      <div><strong>Bệnh viện đích:</strong> ${data.assigned_hospital_id ? 'BV ' + data.assigned_hospital_id : 'Chưa có'}</div>
      <div><strong>Thời gian sơ cứu còn lại:</strong> ${data.scene_time_remaining} phút</div>
      <div><strong>Thời gian bàn giao còn lại:</strong> ${data.hospital_time_remaining} phút</div>
      <div><strong>Tổng quãng đường:</strong> ${data.total_distance_traveled} km</div>
    `;
  } else if (type === 'call') {
    dom.popupTitle.textContent = `📞 Cuộc Gọi Cấp Cứu #${data.id}`;
    dom.popupBody.innerHTML = `
      <div><strong>Mức độ nghiêm trọng:</strong> Mức ${data.severity}</div>
      <div><strong>Trạng thái:</strong> ${data.status}</div>
      <div><strong>Vị trí:</strong> Cung N${data.edge[0]} ➔ N${data.edge[1]} (+${data.distance_from_start} km)</div>
      <div><strong>Thời điểm phát sinh:</strong> Phút thứ ${data.created_time}</div>
      <div><strong>Thời gian cho phép:</strong> ${data.failure_time} phút</div>
      <div><strong>Thời gian sơ cứu cần thiết:</strong> ${data.processing_time} phút</div>
      <div><strong>Thời gian đã chờ:</strong> ${data.wait_time} phút</div>
      <div><strong>Hạn chót còn lại:</strong> ${data.time_to_deadline} phút</div>
      <div><strong>Xe cứu thương phân công:</strong> ${data.assigned_ambulance_id ? 'Xe ' + data.assigned_ambulance_id : 'Chưa phân công'}</div>
    `;
  } else if (type === 'hospital') {
    dom.popupTitle.textContent = `🏥 Bệnh Viện ${data.hospital_id}`;
    dom.popupBody.innerHTML = `
      <div><strong>Tên cơ sở:</strong> ${data.name}</div>
      <div><strong>Vị trí:</strong> Cung có hướng N${data.from_node} ➔ N${data.to_node}</div>
      <div><strong>Khoảng cách từ điểm đi:</strong> +${data.distance_from_start} km (Tuyến dài ${data.road_length} km)</div>
      <div><strong>Thời gian gửi/bàn giao:</strong> ${data.handover_time} phút</div>
    `;
  } else if (type === 'node') {
    dom.popupTitle.textContent = `📍 Nút Giao Thông #${data.id}`;
    dom.popupBody.innerHTML = `
      <div><strong>Khu vực:</strong> ${data.is_central ? 'Trung tâm thành phố' : 'Ngoại ô'}</div>
      <div><strong>Kiểu giao lộ:</strong> ${data.type} (Bậc ${data.degree})</div>
      <div><strong>Tọa độ:</strong> (${data.x.toFixed(2)}, ${data.y.toFixed(2)}) km</div>
      <div><strong>Các nút liên kết kề:</strong> ${data.neighbors.join(', ')}</div>
    `;
  }
}

function closeEntityPopup() {
  dom.inspectorPopup.style.display = 'none';
}

// Start app
window.addEventListener('DOMContentLoaded', init);
