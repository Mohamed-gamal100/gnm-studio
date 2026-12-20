import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const el = (id) => document.getElementById(id);

const state = {
  meta: null,
  identityBase: new Float32Array(0),
  expressionBase: new Float32Array(0),
  identityScale: 1,
  expressionScale: 1,
  selected: [],
  pose: {
    head: { yaw: 0, pitch: 0, roll: 0 },
    neck: { yaw: 0, pitch: 0, roll: 0 },
    left_eye: { yaw: 0, pitch: 0 },
    right_eye: { yaw: 0, pitch: 0 },
  },
  rotationsOverride: null,
  translation: [0, 0, 0],
  skin: '#d8b08c',
  wireframe: false,
};

const POSE_JOINTS = [
  { name: 'head', label: 'Head', axes: [['yaw', 45], ['pitch', 35], ['roll', 30]] },
  { name: 'neck', label: 'Neck', axes: [['yaw', 20], ['pitch', 15], ['roll', 12]] },
  { name: 'left_eye', label: 'Left eye', axes: [['yaw', 25], ['pitch', 20]] },
  { name: 'right_eye', label: 'Right eye', axes: [['yaw', 25], ['pitch', 20]] },
];

let renderer, scene, camera, controls, mesh, geometry, material;
let componentIds = null;
let inFlight = false, pending = false;

// ---------------------------------------------------------------- rendering
function buildScene() {
  const canvas = el('view');
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(30, 1, 0.01, 20);
  camera.position.set(0.16, 0.30, 0.95);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.235, 0.02);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 0.2;
  controls.maxDistance = 2.0;
  controls.update();

  const hemi = new THREE.HemisphereLight(0xffffff, 0x2a3340, 1.1);
  scene.add(hemi);

  const key = new THREE.DirectionalLight(0xffffff, 2.1);
  key.position.set(0.6, 0.9, 0.8);
  scene.add(key);

  const fill = new THREE.DirectionalLight(0xbcd4ff, 0.75);
  fill.position.set(-0.9, 0.2, 0.4);
  scene.add(fill);

  const rim = new THREE.DirectionalLight(0xffffff, 1.0);
  rim.position.set(-0.2, 0.5, -1.0);
  scene.add(rim);

  material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.62,
    metalness: 0.02,
    side: THREE.DoubleSide,
  });

  geometry = new THREE.BufferGeometry();
  mesh = new THREE.Mesh(geometry, material);
  scene.add(mesh);

  resize();
  window.addEventListener('resize', resize);
  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
  });
}

let cameraFitted = false;

function fitCamera() {
  if (cameraFitted) return;
  const position = geometry.getAttribute('position');
  if (!position || !position.array.length) return;
  geometry.computeBoundingBox();
  const box = geometry.boundingBox;
  if (!box) return;
  const center = new THREE.Vector3();
  box.getCenter(center);
  const size = new THREE.Vector3();
  box.getSize(size);
  const radius = Math.max(size.x, size.y, size.z) * 0.62;
  const distance = (radius / Math.sin((camera.fov * Math.PI) / 360)) * 1.18;
  controls.target.copy(center);
  const direction = new THREE.Vector3(0.28, 0.16, 1).normalize();
  camera.position.copy(center).addScaledVector(direction, distance);
  camera.updateProjectionMatrix();
  controls.update();
  cameraFitted = true;
}

function resize() {
  const stage = el('stage');
  const width = stage.clientWidth;
  const height = stage.clientHeight;
  if (!width || !height) return;
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}

async function loadGeometry() {
  const [topoBuffer, componentBuffer] = await Promise.all([
    fetch('/api/topology').then((r) => r.arrayBuffer()),
    fetch('/api/components').then((r) => r.arrayBuffer()),
  ]);

  const faceCount = new DataView(topoBuffer).getUint32(0, true);
  const indices = new Uint32Array(topoBuffer, 8, faceCount * 3);
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));

  componentIds = new Uint8Array(componentBuffer);
  const count = componentIds.length;

  geometry.setAttribute(
    'position',
    new THREE.BufferAttribute(new Float32Array(count * 3), 3).setUsage(THREE.DynamicDrawUsage)
  );
  geometry.setAttribute(
    'normal',
    new THREE.BufferAttribute(new Float32Array(count * 3), 3).setUsage(THREE.DynamicDrawUsage)
  );
  geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(count * 3), 3));
  applyColors();
}

function hexToLinear(hex) {
  const value = new THREE.Color(hex);
  return [value.r, value.g, value.b];
}

function applyColors() {
  if (!componentIds || !geometry.getAttribute('color')) return;
  const skin = hexToLinear(state.skin);
  const sclera = hexToLinear('#efede6');
  const teeth = hexToLinear('#f8f5ee');
  const tongue = hexToLinear('#b0565d');
  const iris = hexToLinear('#4a3226');
  const pupil = hexToLinear('#0a0a0a');
  const palette = [skin, sclera, sclera, teeth, teeth, tongue, iris, pupil];
  const colors = geometry.getAttribute('color');
  const array = colors.array;
  for (let i = 0; i < componentIds.length; i += 1) {
    const component = componentIds[i];
    const color = palette[component] || skin;
    array[i * 3] = color[0];
    array[i * 3 + 1] = color[1];
    array[i * 3 + 2] = color[2];
  }
  colors.needsUpdate = true;
}

// ------------------------------------------------------------------ meshing
function scaleVector(base, factor) {
  const out = new Array(base.length);
  for (let i = 0; i < base.length; i += 1) out[i] = base[i] * factor;
  return out;
}

function currentParams() {
  const pose = {};
  for (const [joint, angles] of Object.entries(state.pose)) {
    const converted = {};
    for (const [axis, degrees] of Object.entries(angles)) {
      if (degrees) converted[axis] = (degrees * Math.PI) / 180;
    }
    if (Object.keys(converted).length) pose[joint] = converted;
  }
  const params = {
    identity: scaleVector(state.identityBase, state.identityScale),
    expression: scaleVector(state.expressionBase, state.expressionScale),
    translation: state.translation,
  };
  if (state.rotationsOverride) {
    params.rotations = state.rotationsOverride;
  } else {
    params.pose = pose;
  }
  return params;
}

async function pushMesh() {
  if (inFlight) {
    pending = true;
    return;
  }
  inFlight = true;
  try {
    const response = await fetch('/api/mesh', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(currentParams()),
    });
    if (!response.ok) throw new Error(`mesh failed: ${response.status}`);
    const buffer = await response.arrayBuffer();
    const count = new DataView(buffer).getUint32(0, true);
    const vertices = new Float32Array(buffer, 8, count * 3);
    const normals = new Float32Array(buffer, 8 + count * 12, count * 3);

    const position = geometry.getAttribute('position');
    const normal = geometry.getAttribute('normal');
    if (position.array.length !== vertices.length) {
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(vertices), 3).setUsage(THREE.DynamicDrawUsage));
      geometry.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(normals), 3).setUsage(THREE.DynamicDrawUsage));
    } else {
      position.array.set(vertices);
      normal.array.set(normals);
      position.needsUpdate = true;
      normal.needsUpdate = true;
    }
    geometry.computeBoundingSphere();
    fitCamera();

    const ms = response.headers.get('X-Mesh-Ms');
    el('hud-mesh').textContent = `mesh ${ms} ms`;
  } catch (error) {
    el('hud-mesh').textContent = `mesh error: ${error.message}`;
  } finally {
    inFlight = false;
    if (pending) {
      pending = false;
      pushMesh();
    }
  }
}

// -------------------------------------------------------------------- panels
function buildExpressionButtons() {
  const grid = el('expression-grid');
  grid.innerHTML = '';
  for (const { label } of state.meta.expressions) {
    const button = document.createElement('button');
    button.textContent = label.replace(/_/g, ' ');
    button.dataset.label = label;
    button.addEventListener('click', () => toggleExpression(label));
    grid.appendChild(button);
  }
}

function buildPoseControls() {
  const host = el('pose-controls');
  host.innerHTML = '';
  for (const joint of POSE_JOINTS) {
    const group = document.createElement('div');
    group.className = 'pose-group';
    const heading = document.createElement('p');
    heading.className = 'hint';
    heading.style.margin = '14px 0 6px';
    heading.textContent = joint.label;
    group.appendChild(heading);

    for (const [axis, max] of joint.axes) {
      const wrapper = document.createElement('div');
      wrapper.className = 'slider-row';
      const label = document.createElement('label');
      label.innerHTML = `<span>${axis}</span><output>0°</output>`;
      const input = document.createElement('input');
      input.type = 'range';
      input.min = String(-max);
      input.max = String(max);
      input.step = '1';
      input.value = '0';
      input.addEventListener('input', () => {
        const degrees = Number(input.value);
        state.pose[joint.name][axis] = degrees;
        label.querySelector('output').textContent = `${degrees}°`;
        state.rotationsOverride = null;
        pushMesh();
      });
      wrapper.appendChild(label);
      wrapper.appendChild(input);
      group.appendChild(wrapper);
    }
    host.appendChild(group);
  }
}

function updateExpressionNote() {
  const note = el('expression-note');
  if (!state.selected.length) {
    note.textContent = 'Nothing selected — neutral face.';
  } else {
    note.textContent = `Active: ${state.selected.join(' + ')}`;
  }
  for (const button of el('expression-grid').children) {
    button.classList.toggle('active', state.selected.includes(button.dataset.label));
  }
}

async function toggleExpression(label) {
  if (state.selected.includes(label)) {
    state.selected = state.selected.filter((item) => item !== label);
  } else {
    state.selected.push(label);
  }
  updateExpressionNote();
  await refreshExpression();
}

async function refreshExpression() {
  if (!state.selected.length) {
    state.expressionBase = new Float32Array(state.meta.mesh.expression_dim);
    await pushMesh();
    return;
  }
  let endpoint = '/api/expression/preset';
  let body = { label: state.selected[0] };
  if (state.selected.length > 1) {
    endpoint = '/api/expression/blend';
    const weights = {};
    for (const label of state.selected) weights[label] = 1;
    body = { weights };
  }
  const response = await fetch(endpoint, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) return;
  const data = await response.json();
  state.expressionBase = Float32Array.from(data.expression);
  await pushMesh();
}

async function newFace() {
  const gender = el('gender').value;
  const ethnicity = el('ethnicity').value;
  const seed = Math.floor(Math.random() * 1_000_000);
  const response = await fetch('/api/identity/sample', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ gender, ethnicity, seed }),
  });
  if (!response.ok) return;
  const data = await response.json();
  state.identityBase = Float32Array.from(data.identity);
  state.identityScale = 1;
  el('identity-scale').value = '1';
  el('identity-scale-value').textContent = '1.00';
  el('identity-note').textContent = `${gender} · ${ethnicity} · seed ${seed}`;
  state.rotationsOverride = null;
  await pushMesh();
}

function resetPose() {
  for (const joint of Object.values(state.pose)) {
    for (const axis of Object.keys(joint)) joint[axis] = 0;
  }
  state.rotationsOverride = null;
  buildPoseControls();
  pushMesh();
}

// -------------------------------------------------------------------- export
function download(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

function stamp() {
  const now = new Date();
  const pad = (value) => String(value).padStart(2, '0');
  return `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
}

async function exportMesh(kind) {
  const body = currentParams();
  body.skin_tone = hexToLinear(state.skin);
  const response = await fetch(`/api/export/${kind}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    el('hud-info').textContent = `export failed (${response.status})`;
    return;
  }
  const blob = await response.blob();
  const disposition = response.headers.get('content-disposition') || '';
  const match = disposition.match(/filename="([^"]+)"/);
  download(blob, match ? match[1] : `gnm-head-${stamp()}.${kind}`);
}

function savePng() {
  renderer.render(scene, camera);
  renderer.domElement.toBlob((blob) => {
    if (blob) download(blob, `gnm-head-${stamp()}.png`);
  }, 'image/png');
}

function savePreset() {
  const params = currentParams();
  const payload = {
    model: 'GNM Head v4 (google/GNM)',
    created: new Date().toISOString(),
    identity: Array.from(state.identityBase).map((value) => value * state.identityScale),
    expression: Array.from(state.expressionBase).map((value) => value * state.expressionScale),
    pose_degrees: state.pose,
    rotations_axis_angle: params.rotations || null,
    translation: state.translation,
    expressions_selected: state.selected,
    skin_tone: state.skin,
  };
  download(new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }), `gnm-head-${stamp()}.json`);
}

// --------------------------------------------------------------------- photo
function updatePhotoStatus(capabilities) {
  const status = el('photo-status');
  const button = el('fit-button');
  if (capabilities.photo) {
    status.className = 'status status-ok';
    status.textContent = capabilities.photo_reason;
    button.disabled = false;
  } else {
    status.className = 'status status-warn';
    status.textContent = `Photo fitting is not installed on this machine. ${capabilities.photo_reason}`;
    button.disabled = true;
    el('fit-note').textContent = 'The sliders and presets still work: this app is fully parametric without it.';
  }
}

async function fitPhoto() {
  const input = el('photo-input');
  const file = input.files && input.files[0];
  if (!file) return;
  el('fit-button').disabled = true;
  el('fit-note').textContent = 'Running the landmark model and mesh regressor… this can take a while on CPU.';
  const form = new FormData();
  form.append('file', file);
  try {
    const response = await fetch('/api/fit/photo', { method: 'POST', body: form });
    const data = await response.json();
    if (!response.ok) {
      el('fit-note').textContent = `Could not fit that photo: ${data.detail || response.status}`;
      return;
    }
    const params = data.params;
    state.identityBase = Float32Array.from(params.identity);
    state.expressionBase = Float32Array.from(params.expression);
    state.identityScale = 1;
    state.expressionScale = 1;
    el('identity-scale').value = '1';
    el('expression-scale').value = '1';
    el('identity-scale-value').textContent = '1.00';
    el('expression-scale-value').textContent = '1.00';
    state.rotationsOverride = params.rotations;
    state.translation = params.translation;
    state.selected = [];
    updateExpressionNote();
    el('fit-note').textContent = `Fitted from a ${params.image_size[0]}×${params.image_size[1]} photo. Pose comes from the photo; move a pose slider to take control.`;
    await pushMesh();
  } catch (error) {
    el('fit-note').textContent = `Request failed: ${error.message}`;
  } finally {
    el('fit-button').disabled = false;
  }
}

// ----------------------------------------------------------------------- wire
function wirePanel() {
  for (const tab of document.querySelectorAll('.tab')) {
    tab.addEventListener('click', () => {
      for (const other of document.querySelectorAll('.tab')) other.classList.remove('active');
      for (const pane of document.querySelectorAll('.pane')) pane.classList.remove('active');
      tab.classList.add('active');
      el(`pane-${tab.dataset.tab}`).classList.add('active');
      if (tab.dataset.tab === 'export') resize();
    });
  }

  el('new-face').addEventListener('click', newFace);
  el('gender').addEventListener('change', newFace);
  el('ethnicity').addEventListener('change', newFace);
  el('identity-scale').addEventListener('input', (event) => {
    state.identityScale = Number(event.target.value);
    el('identity-scale-value').textContent = state.identityScale.toFixed(2);
    pushMesh();
  });
  el('reset-identity').addEventListener('click', () => {
    state.identityBase = new Float32Array(state.meta.mesh.identity_dim);
    state.identityScale = 1;
    el('identity-scale').value = '1';
    el('identity-scale-value').textContent = '1.00';
    el('identity-note').textContent = '';
    pushMesh();
  });

  el('expression-scale').addEventListener('input', (event) => {
    state.expressionScale = Number(event.target.value);
    el('expression-scale-value').textContent = state.expressionScale.toFixed(2);
    pushMesh();
  });
  el('neutral').addEventListener('click', () => {
    state.selected = [];
    updateExpressionNote();
    refreshExpression();
  });
  el('surprise-me').addEventListener('click', () => {
    const labels = state.meta.expressions.map((item) => item.label);
    state.selected = [labels[Math.floor(Math.random() * labels.length)]];
    updateExpressionNote();
    refreshExpression();
  });
  el('reset-pose').addEventListener('click', resetPose);

  el('skin-tone').addEventListener('input', (event) => {
    state.skin = event.target.value;
    applyColors();
  });
  el('wireframe').addEventListener('change', (event) => {
    state.wireframe = event.target.checked;
    material.wireframe = state.wireframe;
  });

  el('save-png').addEventListener('click', savePng);
  el('save-glb').addEventListener('click', () => exportMesh('glb'));
  el('save-obj').addEventListener('click', () => exportMesh('obj'));
  el('save-preset').addEventListener('click', savePreset);

  el('file-drop').addEventListener('click', () => el('photo-input').click());
  el('photo-input').addEventListener('change', () => {
    const file = el('photo-input').files[0];
    if (!file) return;
    el('file-label').textContent = file.name;
    const preview = el('photo-preview');
    preview.src = URL.createObjectURL(file);
    preview.hidden = false;
    el('fit-note').textContent = '';
  });
  el('fit-button').addEventListener('click', fitPhoto);
}

// ----------------------------------------------------------------------- boot
async function boot() {
  try {
    const meta = await fetch('/api/meta').then((response) => response.json());
    state.meta = meta;
    state.identityBase = new Float32Array(meta.mesh.identity_dim);
    state.expressionBase = new Float32Array(meta.mesh.expression_dim);

    el('model-badge').textContent = `${meta.model.name} v${meta.model.version} · ${meta.model.license}`;
    el('hud-info').textContent = `${meta.mesh.vertices.toLocaleString()} verts · ${meta.mesh.triangles.toLocaleString()} tris`;

    buildScene();
    await loadGeometry();
    buildExpressionButtons();
    buildPoseControls();
    updateExpressionNote();
    updatePhotoStatus(meta.capabilities);
    wirePanel();
    await pushMesh();
    el('overlay').classList.add('hidden');
  } catch (error) {
    el('overlay-text').textContent = `Could not start: ${error.message}`;
  }
}

boot();
