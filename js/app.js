/* ============================================================
   عيش الشخصية — Live the Character (Stage 1)
   Camera -> MediaPipe (pose + face blendshapes + hands, on-device)
          -> Kalidokit solving -> Three.js / three-vrm character
   Everything runs locally in the browser. No video leaves the device.
   ============================================================ */
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import * as Kalidokit from 'kalidokit';
import {
  FilesetResolver,
  PoseLandmarker,
  FaceLandmarker,
  HandLandmarker,
} from '@mediapipe/tasks-vision';

/* ---------------- pinned library / model locations ---------------- */
const MP_WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const MODEL_URLS = {
  pose: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  poseFull: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',
  face: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
  hand: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
};
const DEFAULT_CHARACTER = 'assets/avatars/alicia.vrm';

/* ---------------- DOM ---------------- */
const $ = (id) => document.getElementById(id);
const stageEl = $('stage'), statusEl = $('statusLine'), progressEl = $('loadProgress');
const pipVideo = $('pip'), pipWrap = $('pipWrap');
const skelCanvas = $('skelCanvas'), skelCtx = skelCanvas ? skelCanvas.getContext('2d') : null;
const overlay = $('startOverlay');
const badgeBody = $('badgeBody'), badgeFace = $('badgeFace'), badgeHandL = $('badgeHandL'), badgeHandR = $('badgeHandR'), badgeFps = $('badgeFps');

function setStatus(t) { statusEl.textContent = t; }
function setProgress(t) { progressEl.textContent = t; }
function setBadge(el, label, state) { // state: true on, false off, null unknown
  el.textContent = label;
  el.className = 'badge' + (state === true ? ' on' : state === false ? ' off' : '');
}

/* ---------------- test instrumentation ---------------- */
const TEST = new URLSearchParams(location.search);
const IS_TEST = TEST.get('test') === '1';
window.__MIRROR = {
  state: 'boot', errors: [], samples: [], counts: { pose: 0, face: 0, hands: 0 },
  character: null, delegate: null, ready: false,
  writes: [], // diagnostic: every target write (bone, source, accepted/held/rest)
  frameCount: 0, perfMs: 0, perfN: 0, // fix-round instrumentation
  modelRuns: { pose: 0, face: 0, hands: 0 }, modelMs: { pose: 0, face: 0, hands: 0 },
  renderFrames: 0, runSeconds: 0, capture: null,
  delegateInfo: null, poseModel: null, flipRejections: 0, skelOn: true,
  skelLog: [],      // fix-round-3 instrumentation: overlay alpha + point jitter per draw
  rawPose: [],      // fix-round-3 instrumentation: raw Kalidokit solves (fidelity metrics)
  fingerCoverage: null, calibration: null,
};
window.addEventListener('error', (e) => window.__MIRROR.errors.push(String(e.message || e.error || e)));
window.addEventListener('unhandledrejection', (e) => window.__MIRROR.errors.push('rejection: ' + String(e.reason)));

/* ============================================================
   THREE.JS SCENE
   ============================================================ */
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
stageEl.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0e14);
scene.fog = new THREE.Fog(0x0b0e14, 6, 14);

const camera = new THREE.PerspectiveCamera(38, innerWidth / innerHeight, 0.1, 50);
camera.position.set(0, 1.28, 3.1);
camera.lookAt(0, 0.95, 0);

scene.add(new THREE.HemisphereLight(0xcfe0ff, 0x2a1f18, 1.1));
const keyLight = new THREE.DirectionalLight(0xffffff, 2.4);
keyLight.position.set(1.6, 3.2, 2.4);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
keyLight.shadow.camera.left = -2; keyLight.shadow.camera.right = 2;
keyLight.shadow.camera.top = 3; keyLight.shadow.camera.bottom = -1;
scene.add(keyLight);
const rimLight = new THREE.PointLight(0xff5f8f, 12, 8);
rimLight.position.set(-1.8, 1.6, -1.4);
scene.add(rimLight);
const rimLight2 = new THREE.PointLight(0x4f7cff, 9, 8);
rimLight2.position.set(1.8, 1.2, -1.2);
scene.add(rimLight2);

const ground = new THREE.Mesh(
  new THREE.CircleGeometry(1.35, 48),
  new THREE.MeshStandardMaterial({ color: 0x151c2b, roughness: 0.95, metalness: 0 })
);
ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true;
scene.add(ground);
const shadowCatcher = new THREE.Mesh(
  new THREE.CircleGeometry(1.35, 48),
  new THREE.ShadowMaterial({ opacity: 0.35 })
);
shadowCatcher.rotation.x = -Math.PI / 2; shadowCatcher.position.y = 0.001; shadowCatcher.receiveShadow = true;
scene.add(shadowCatcher);

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

/* ============================================================
   CHARACTER RIG — one interface over VRM and plain GLB
   ============================================================ */
const VRM_BONES = ['hips','spine','chest','upperChest','neck','head',
  'leftShoulder','rightShoulder','leftUpperArm','rightUpperArm','leftLowerArm','rightLowerArm',
  'leftHand','rightHand','leftUpperLeg','rightUpperLeg','leftLowerLeg','rightLowerLeg','leftFoot','rightFoot',
  'leftToes','rightToes'];
const FINGERS = ['Thumb','Index','Middle','Ring','Little'];
const SEGMENTS = ['Proximal','Intermediate','Distal','Metacarpal'];
for (const side of ['left','right'])
  for (const f of FINGERS)
    for (const s of SEGMENTS) {
      const n = side + f + s;
      if (!VRM_BONES.includes(n)) VRM_BONES.push(n);
    }

function normalizeBoneName(n) {
  return n.toLowerCase().replace(/^(mixamorig|mixamorig1)[:_\s]?/, '').replace(/[:_\s.]/g, '');
}

/* Bone-name adapter for non-VRM rigs (GLB / FBX): exact normalized match
   first, then well-known aliases — above all the Mixamo scheme
   (mixamorig:LeftArm = upper arm, LeftForeArm = lower arm, Spine1/2 =
   chest/upperChest, fingers as LeftHandIndex1..3, Pinky = Little). */
const CANON_BY_NORM = new Map(VRM_BONES.map((n) => [normalizeBoneName(n), n]));
const BONE_ALIASES = {
  leftarm: 'leftUpperArm', rightarm: 'rightUpperArm',
  leftforearm: 'leftLowerArm', rightforearm: 'rightLowerArm',
  leftupleg: 'leftUpperLeg', rightupleg: 'rightUpperLeg',
  leftleg: 'leftLowerLeg', rightleg: 'rightLowerLeg',
  lefttoebase: 'leftToes', righttoebase: 'rightToes',
  spine1: 'chest', spine2: 'upperChest',
};
const FINGER_SEGMENTS = ['Proximal', 'Intermediate', 'Distal'];
function canonicalBoneFor(rawName) {
  if (!rawName) return null;
  const norm = normalizeBoneName(rawName);
  if (CANON_BY_NORM.has(norm)) return CANON_BY_NORM.get(norm);
  if (BONE_ALIASES[norm]) return BONE_ALIASES[norm];
  let m = norm.match(/^(left|right)(?:hand)?(thumb|index|middle|ring|little|pinky)([1-3])$/);
  if (m) {
    const finger = m[2] === 'pinky' ? 'Little' : m[2][0].toUpperCase() + m[2].slice(1);
    const canon = m[1] + finger + FINGER_SEGMENTS[+m[3] - 1];
    if (VRM_BONES.includes(canon)) return canon;
  }
  m = norm.match(/^(left|right)hand(thumb|index|middle|ring|little)(proximal|intermediate|distal|metacarpal)$/);
  if (m) {
    const finger = m[2][0].toUpperCase() + m[2].slice(1);
    const seg = m[3][0].toUpperCase() + m[3].slice(1);
    const canon = m[1] + finger + seg;
    if (VRM_BONES.includes(canon)) return canon;
  }
  return null;
}

/* ---- signal conditioning: median-of-3 spike rejection + One Euro ----
   Landmark solvers jitter even on a perfectly still person; feeding that
   raw made the character wander and emote on its own (Baqer's phone test).
   Every solved channel now passes through this bank before it may become
   a motion target: median-3 kills single-frame spikes at any frame rate,
   One Euro (time-aware) smooths sustained noise while staying responsive
   to real, fast movement. */
function oeAlpha(cutoff, dt) { const tau = 1 / (2 * Math.PI * cutoff); return 1 / (1 + tau / dt); }
class OneEuro {
  constructor(minCutoff, beta, dCutoff = 1.0) {
    this.minCutoff = minCutoff; this.beta = beta; this.dCutoff = dCutoff;
    this.reset();
  }
  reset() { this.xPrev = undefined; this.dxPrev = 0; this.tPrev = 0; }
  filter(x, t) {
    if (this.xPrev === undefined) { this.xPrev = x; this.tPrev = t; return x; }
    const dt = Math.min(Math.max(t - this.tPrev, 1 / 240), 0.25);
    this.tPrev = t;
    const dx = (x - this.xPrev) / dt;
    const aD = oeAlpha(this.dCutoff, dt);
    this.dxPrev = aD * dx + (1 - aD) * this.dxPrev;
    const a = oeAlpha(this.minCutoff + this.beta * Math.abs(this.dxPrev), dt);
    this.xPrev = a * x + (1 - a) * this.xPrev;
    return this.xPrev;
  }
}
class ChannelFilter { // one scalar channel: median-3 -> One Euro
  constructor(params) { this.oe = new OneEuro(params.minCutoff, params.beta, params.dCutoff); this.win = []; }
  reset() { this.oe.reset(); this.win = []; }
  push(x, t) {
    this.win.push(x); if (this.win.length > 3) this.win.shift();
    const med = this.win.length === 3
      ? this.win[0] + this.win[1] + this.win[2] - Math.min(...this.win) - Math.max(...this.win)
      : x;
    return this.oe.filter(med, t);
  }
}
const FILTER_PARAMS = {
  /* Round 3 lag retune: bone minCutoff 0.8 -> 1.3, beta 0.5 -> 0.7. The
     0.8Hz One Euro was the single largest lag term in the chain (its
     time constant is ~0.2s before the apply-stage ease is even counted)
     and a constant-lagging character reads as "not like me". Frozen-
     frame stillness does NOT rest on this filter — it rests on the
     position-stillness gates + the 0.12 rad target hold, both kept. */
  bone:   { minCutoff: 1.3, beta: 0.7 },   // body + head bones (radians)
  root:   { minCutoff: 1.8, beta: 0.5 },   // hips root-motion channels (stage units)
  finger: { minCutoff: 2.2, beta: 0.8 },   // fingers: responsiveness over smoothing (round 2 — at phone cadence the old values were mostly lag)
  face:   { minCutoff: 0.8, beta: 0.2 },   // expression channels 0..1
  mouth:  { minCutoff: 1.2, beta: 0.3 },   // jaw / mouth shapes
  blink:  { minCutoff: 3.0, beta: 0.5 },   // blinks are fast — keep them
};
class FilterBank {
  constructor() { this.map = new Map(); }
  get(key, kind) {
    let f = this.map.get(key);
    if (!f) { f = new ChannelFilter(FILTER_PARAMS[kind] || FILTER_PARAMS.bone); this.map.set(key, f); }
    return f;
  }
  reset() { for (const f of this.map.values()) f.reset(); }
}

class Rig {
  constructor(root) {
    this.root = root;
    this.kind = 'glb';
    this.vrm = null;
    this.bones = new Map();       // canonical name -> Object3D
    this.restPos = new Map();     // canonical name -> Vector3 (rest position)
    this.morphs = new Map();      // morph name -> [{mesh, index}]
    this.exprCurrent = new Map(); // current (interpolated) expression values
    this.exprTargets = new Map(); // name -> {value, tau} written by tracking
    this.targets = new Map();     // bone name -> {q: Quaternion, tau}
    this.heldEulers = new Map();  // bone name -> last ACCEPTED filtered euler [x,y,z]
    this.filters = new FilterBank();
    this.hipsTargetPos = null;    // Vector3 target for the hips bone
    this.lookPos = null;          // Vector3 target for the look-at point
    this.lookTarget = null;
  }
  getBone(name) { return this.bones.get(name) || null; }
  hasExpression(name) {
    if (this.vrm?.expressionManager) return !!this.vrm.expressionManager.getExpression(name);
    return this.morphs.has(name);
  }
  setExpressionRaw(name, value) {
    if (this.vrm?.expressionManager) { this.vrm.expressionManager.setValue(name, value); return; }
    const list = this.morphs.get(name);
    if (list) for (const m of list) m.mesh.morphTargetInfluences[m.index] = value;
  }
  /* Tracking writes TARGETS only; the render loop eases current values
     toward them every animation frame (see applyTargets), so on-screen
     motion is interpolated at display rate, not at inference rate. */
  setExprTarget(name, value, tau = 0.1) {
    if (this.hasExpression(name)) this.exprTargets.set(name, { value, tau });
  }
  update(dt) { if (this.vrm) this.vrm.update(dt); }
}

const gltfLoader = new GLTFLoader();
gltfLoader.register((parser) => new VRMLoaderPlugin(parser));

/* Discover bones (alias-aware) + morph targets on a plain mesh rig
   (GLB or FBX scene graph) and register them on the Rig. */
function buildMeshRig(rig, root) {
  root.traverse((o) => {
    if (o.isBone || o.type === 'Object3D') {
      const canon = canonicalBoneFor(o.name);
      if (canon && !rig.bones.has(canon)) {
        rig.bones.set(canon, o);
        rig.restPos.set(canon, o.position.clone());
      }
    }
    if (o.isMesh) {
      // FBXLoader fills geometry.morphAttributes but the mesh dictionary is
      // only built lazily — build it the same way GLTFLoader results expose it.
      if (!o.morphTargetDictionary && o.geometry?.morphAttributes?.position?.length && o.updateMorphTargets) {
        o.updateMorphTargets();
      }
      if (o.morphTargetDictionary) {
        for (const [mName, idx] of Object.entries(o.morphTargetDictionary)) {
          if (!rig.morphs.has(mName)) rig.morphs.set(mName, []);
          rig.morphs.get(mName).push({ mesh: o, index: idx });
        }
      }
    }
  });
}

let currentRig = null;
/* Blob URLs kept alive for the current character (zip-extracted textures). */
let liveObjectUrls = [];
function revokeLiveUrls() { for (const u of liveObjectUrls) URL.revokeObjectURL(u); liveObjectUrls = []; }

/* Finger-bone coverage of a loaded rig: how many of the 5 fingers per
   side have all three segments (Proximal/Intermediate/Distal). A model
   that ships without finger bones can NEVER move its fingers, however
   good the tracking is — round 3 exists partly because Baqer tested
   with a downloaded VRM and concluded the app's fingers were broken.
   The load status now says so plainly when the MODEL is the limit. */
function fingerCoverage(rig) {
  const cov = { left: null, right: null, partial: false };
  for (const side of ['left', 'right']) {
    let complete = 0, bones = 0;
    for (const f of FINGERS) {
      let segs = 0;
      for (const s of FINGER_SEGMENTS) if (rig.bones.has(side + f + s)) segs++;
      if (rig.bones.has(side + f + 'Metacarpal')) bones++;
      bones += segs;
      if (segs === 3) complete++;
    }
    cov[side] = { completeFingers: complete, bones };
  }
  cov.partial = cov.left.completeFingers < 5 || cov.right.completeFingers < 5;
  return cov;
}

function finishLoad(rig, statusText) {
  if (currentRig) { scene.remove(currentRig.root); }
  // frame the character: feet on the ground, ~full body in view
  rig.root.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.frustumCulled = false; } });
  const box = new THREE.Box3().setFromObject(rig.root);
  rig.root.position.y -= box.min.y;
  scene.add(rig.root);
  currentRig = rig;
  // calibration offsets belong to the previous character's proportions
  calib.offsets.clear(); calib.done = false; calib.active = false;
  window.__MIRROR.calibration = { active: false, done: false, bones: 0 };
  rootHome = null; rootHomeAcc = null; rootSolvesSeen = 0;
  const cov = fingerCoverage(rig);
  window.__MIRROR.fingerCoverage = cov;
  if (cov.partial && rig.bones.size > 0) {
    statusText += ` — ⚠️ هالشخصية عظام أصابعها مو كاملة (يمين ${cov.right.completeFingers}/٥، يسار ${cov.left.completeFingers}/٥): الأصابع الناقصة ما تتحرك بيها — هاي من النموذج نفسه، مو من التتبع`;
  }
  restTargets(rig); // start from the fixed rest pose; tracking takes over from there
  setStatus(statusText);
  window.__MIRROR.lastLoadStatus = statusText;
  return rig;
}

/* Honest status for mesh rigs: say plainly when there is nothing to drive. */
function meshStatusText(kindLabel, rig) {
  let t = `تم تحميل ${kindLabel} — عظام مكتشفة: ${rig.bones.size}، تعابير: ${rig.morphs.size}`;
  if (rig.bones.size === 0) t += ' — هالنموذج ما بيه عظام: ينعرض بس ما يتحرك';
  else if (rig.morphs.size === 0) t += ' — ما بيه تعابير وجه: الجسم والراس يتحركون وياك، الوجه يبقى ثابت';
  return t;
}

function installGltf(gltf, label) {
  const rig = new Rig(gltf.scene);
  const vrm = gltf.userData.vrm;

  if (vrm) {
    rig.kind = 'vrm'; rig.vrm = vrm;
    VRMUtils.rotateVRM0(vrm);
    for (const name of VRM_BONES) {
      const node = vrm.humanoid.getNormalizedBoneNode(name);
      if (node) { rig.bones.set(name, node); rig.restPos.set(name, node.position.clone()); }
    }
    /* Some downloaded VRMs carry finger bones in the raw skeleton that
       are NOT listed in the humanoid mapping — getNormalizedBoneNode
       returns null for them and those fingers could never be driven.
       Register any still-unmapped canonical bone straight from the
       scene graph (the same alias-aware scan the GLB path uses), so
       coverage is complete whenever the model actually has the bones. */
    gltf.scene.traverse((o) => {
      if (o.isBone) {
        const canon = canonicalBoneFor(o.name);
        if (canon && !rig.bones.has(canon)) { rig.bones.set(canon, o); rig.restPos.set(canon, o.position.clone()); }
      }
    });
    if (vrm.lookAt) {
      rig.lookTarget = new THREE.Object3D();
      rig.lookTarget.position.set(0, 1.45, 2.5);
      rig.lookPos = new THREE.Vector3(0, 1.45, 2.5);
      scene.add(rig.lookTarget);
      vrm.lookAt.target = rig.lookTarget;
    }
    window.__MIRROR.character = 'vrm:' + (vrm.meta?.name || vrm.meta?.title || label || 'vrm');
    return finishLoad(rig, 'الشخصية جاهزة ✔');
  }

  // plain GLB: bones + ARKit-style morphs by name (factory characters)
  buildMeshRig(rig, gltf.scene);
  window.__MIRROR.character = `glb: bones=${rig.bones.size} morphs=${rig.morphs.size}`;
  return finishLoad(rig, meshStatusText('GLB', rig));
}

async function loadCharacter(urlOrFile, label) {
  setStatus('جارٍ تحميل الشخصية…');
  const url = typeof urlOrFile === 'string' ? urlOrFile : URL.createObjectURL(urlOrFile);
  const gltf = await gltfLoader.loadAsync(url);
  if (typeof urlOrFile !== 'string') URL.revokeObjectURL(url);
  return installGltf(gltf, label);
}

/* ---------------- ZIP + FBX loading ---------------- */
/* A texture request that cannot be resolved falls back to a plain white
   1×1 texture so the model still loads (untextured) instead of failing. */
const WHITE_PIXEL = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8Xw8AAwMCAO+ip1sAAAAASUVORK5CYII=';

function makeTextureResolver(filesByPath, filesByName) {
  return (url) => {
    const u0 = String(url);
    if (u0.startsWith('data:')) return url;
    /* A blob: URL WE issued (the model itself, an extracted texture) is
       valid as-is. But GLTFLoader also FABRICATES blob: URLs when it
       resolves a relative texture name against the model's blob: base —
       'blob:<origin>/skin.png' — and those point at no real blob. The
       old code returned them untouched, so every external texture of a
       zipped GLB failed to load ("Couldn't load texture"). Strip the
       fabricated prefix and resolve by path/name like any relative URL. */
    if (u0.startsWith('blob:') && liveObjectUrls.includes(u0)) return url;
    let u = u0.startsWith('blob:') ? u0.slice(5) : u0;
    try { u = decodeURIComponent(u); } catch (e) { /* keep raw */ }
    u = u.replace(/\\/g, '/').replace(/^(\.\/)+/, '').replace(/^\/+/, '');
    const hit = filesByPath.get(u.toLowerCase()) || filesByName.get(u.split('/').pop().toLowerCase());
    if (hit) return hit;
    if (/\.(png|jpe?g|bmp|gif|webp)$/i.test(u)) return WHITE_PIXEL;
    return url;
  };
}

function makeManager(resolver) {
  if (!resolver) return undefined;
  const m = new THREE.LoadingManager();
  m.setURLModifier(resolver);
  return m;
}

/* JSZip arrives via a classic <script> tag in index.html. If that tag
   failed (network hiccup, blocked CDN, offline build), ZIP support used
   to die silently behind the generic "can't read this file" message —
   Baqer hit exactly this ("ميكدر يقرأ ملف zip"). Now: try to load the
   library on demand, and if it truly cannot load, say so in plain
   Arabic instead of blaming the user's file. */
const JSZIP_URL = 'https://cdn.jsdelivr.net/npm/jszip@3.10.1/dist/jszip.min.js';
async function ensureJSZip() {
  if (window.JSZip) return true;
  try {
    await new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = JSZIP_URL;
      s.onload = resolve;
      s.onerror = reject;
      setTimeout(reject, 15000, new Error('jszip load timeout'));
      document.head.appendChild(s);
    });
  } catch (e) { /* fall through to the check below */ }
  if (window.JSZip) return true;
  const err = new Error('⚠️ أداة فتح ملفات ZIP ما تحمّلت — تحقق من اتصال الإنترنت وحدّث الصفحة ثم حاول مرة ثانية');
  err.code = 'ZIP_LIB';
  throw err;
}

/* Unpack a .zip in the browser: find the model (.vrm/.glb/.fbx, at ANY
   folder depth) and turn every other entry (textures…) into a blob URL
   the loaders can resolve by relative path or bare file name. Returns
   null when no model inside. */
async function extractFromZip(file) {
  await ensureJSZip();
  let zip;
  try {
    zip = await window.JSZip.loadAsync(file);
  } catch (e) {
    const err = new Error('⚠️ هالملف ما انفتح كـ ZIP — يمكن تالف أو مو ZIP أصلاً (مثل RAR متسمّي ZIP)');
    err.code = 'ZIP_BAD';
    throw err;
  }
  const entries = [];
  zip.forEach((relPath, entry) => {
    const p = relPath.replace(/\\/g, '/');
    if (!entry.dir && !p.startsWith('__MACOSX/')) entries.push({ path: p, entry });
  });
  const extOf = (p) => p.split('.').pop().toLowerCase();
  const prio = { vrm: 0, glb: 1, fbx: 2 };
  const models = entries
    .filter((e) => extOf(e.path) in prio)
    .sort((a, b) => (prio[extOf(a.path)] - prio[extOf(b.path)]) || (a.path.length - b.path.length));
  if (!models.length) return null;
  const modelEntry = models[0];
  const modelDir = modelEntry.path.includes('/')
    ? modelEntry.path.slice(0, modelEntry.path.lastIndexOf('/') + 1) : '';

  const filesByPath = new Map(), filesByName = new Map();
  let modelUrl = null;
  for (const e of entries) {
    const blob = await e.entry.async('blob');
    const url = URL.createObjectURL(blob);
    liveObjectUrls.push(url);
    const rel = e.path.startsWith(modelDir) ? e.path.slice(modelDir.length) : e.path;
    filesByPath.set(rel.toLowerCase(), url);
    const base = e.path.split('/').pop().toLowerCase();
    if (!filesByName.has(base)) filesByName.set(base, url);
    if (e === modelEntry) modelUrl = url;
  }
  return {
    modelUrl,
    fileName: modelEntry.path.split('/').pop(),
    resolver: makeTextureResolver(filesByPath, filesByName),
  };
}

async function loadModelUrl(url, fileName, manager) {
  const ext = fileName.split('.').pop().toLowerCase();
  if (ext === 'fbx') {
    const root = await new FBXLoader(manager).loadAsync(url);
    const rig = new Rig(root);
    rig.kind = 'fbx';
    buildMeshRig(rig, root);
    // auto-fit: many FBX exports (Mixamo…) are in centimetres — scale the
    // root so the character stands ~1.7 units tall like the VRM cast.
    const box0 = new THREE.Box3().setFromObject(root);
    const h = box0.max.y - box0.min.y;
    if (h > 0.01) {
      const s = 1.7 / h;
      if (s < 0.5 || s > 2) root.scale.setScalar(s);
    }
    window.__MIRROR.character = `fbx: bones=${rig.bones.size} morphs=${rig.morphs.size} scale=${root.scale.x.toFixed(4)} height=${h.toFixed(2)}`;
    return finishLoad(rig, meshStatusText('FBX', rig));
  }
  let loader = gltfLoader;
  if (manager) {
    loader = new GLTFLoader(manager);
    loader.register((parser) => new VRMLoaderPlugin(parser));
  }
  const gltf = await loader.loadAsync(url);
  return installGltf(gltf, fileName);
}

/* The one entry point for user-picked character files:
   .vrm / .glb (original path), .fbx, and .zip wrapping any of them. */
async function loadCharacterFile(file) {
  setStatus('جارٍ تحميل الشخصية…');
  revokeLiveUrls();
  const name = file.name || 'model';
  const ext = name.split('.').pop().toLowerCase();
  if (ext === 'zip') {
    setStatus('جارٍ فتح الحزمة…');
    let extracted;
    try {
      extracted = await extractFromZip(file);
    } catch (e) {
      if (e && e.code) { // ZIP_LIB / ZIP_BAD carry their own plain-Arabic explanation
        setStatus(e.message);
        window.__MIRROR.lastLoadStatus = e.message;
        return null;
      }
      throw e;
    }
    if (!extracted) {
      const msg = '⚠️ الحزمة ما بيها نموذج مدعوم — لازم تحتوي ملف VRM أو GLB أو FBX';
      setStatus(msg);
      window.__MIRROR.lastLoadStatus = msg;
      return null;
    }
    return loadModelUrl(extracted.modelUrl, extracted.fileName, makeManager(extracted.resolver));
  }
  if (ext === 'fbx') {
    // A lone .fbx pick cannot reach sibling texture files on disk, so any
    // raster texture it asks for falls back to plain white (loads untextured).
    const url = URL.createObjectURL(file);
    liveObjectUrls.push(url);
    return loadModelUrl(url, name, makeManager(makeTextureResolver(new Map(), new Map())));
  }
  return loadCharacter(file, name);
}

/* ============================================================
   APPLYING SOLVED MOTION TO THE RIG
   ============================================================ */
const _e = new THREE.Euler(), _q = new THREE.Quaternion(), _v = new THREE.Vector3();
const easeK = (dt, tau) => 1 - Math.exp(-dt / Math.max(tau, 0.001));

const wrapPi = (a) => Math.atan2(Math.sin(a), Math.cos(a));
let writeSource = '?'; // diagnostic tag set by apply* callers
function logWrite(bone, info) {
  const w = window.__MIRROR?.writes;
  if (w) { w.push({ t: Math.round(performance.now()), bone, src: writeSource, ...info }); if (w.length > 600) w.splice(0, w.length - 600); }
}
/* Write a motion TARGET for one bone: the solved euler is dampened,
   conditioned through the rig's filter bank (median-3 + One Euro), then
   passed through two rate-independent guards before it may become a
   target (both verified against Baqer's "moves on its own" test):
   - HOLD: a body bone whose filtered pose stays within 0.12 rad of the
     last accepted pose is treated as solver noise — the target is not
     rewritten, so a still person's character is perfectly still. Real
     movement breaks out and is then followed continuously.
   - CAP: a single update may move a body bone's target at most 0.85 rad
     per axis (0.6 for fingers) — solver teleports (crossed-arm flips,
     loop-restart glitches) can no longer yank the character.
   Nothing moves yet — applyTargets() eases the bone toward the target
   every render frame. */
function setTargetRotation(rig, boneName, rotation, dampener = 1, tau = 0.08) {
  const node = rig.getBone(boneName);
  if (!node || !rotation) return;
  const nowMs = performance.now();
  const t = nowMs / 1000;
  /* Re-acquisition blend (round 2): for ~160ms after a part is found
     again, ease in more slowly instead of snapping to the new solve. */
  if (writePart !== 'rest' && presence.reacq[writePart] && nowMs < presence.reacq[writePart]) {
    tau = Math.max(tau, 0.13);
  }
  const isFinger = /Proximal|Intermediate|Distal|Metacarpal/.test(boneName);
  const kind = isFinger ? 'finger' : 'bone';
  const fx = rig.filters.get(boneName + ':x', kind);
  const fy = rig.filters.get(boneName + ':y', kind);
  const fz = rig.filters.get(boneName + ':z', kind);
  let nx = fx.push((rotation.x || 0) * dampener, t);
  let ny = fy.push((rotation.y || 0) * dampener, t);
  let nz = fz.push((rotation.z || 0) * dampener, t);
  const held = rig.heldEulers.get(boneName);
  if (held) {
    const dx = wrapPi(nx - held[0]), dy = wrapPi(ny - held[1]), dz = wrapPi(nz - held[2]);
    const m = Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz));
    /* Hold radius per bone: head/neck get a much smaller one — head
       motion is small-amplitude (±0.1–0.3 rad) and a 0.12 rad deadband
       froze it entirely (caught by the FBX loader regression). Fingers
       get a small 0.04 rad one (round 2): round 1's 0 let every jittery
       finger solve through, and the world-landmark solve jitters more
       than the image-space one did; real finger motion is far larger
       than 0.04 rad per solve, so responsiveness is unaffected. */
    const radius = isFinger ? 0.04 : (boneName === 'head' || boneName === 'neck') ? 0.01 : 0.12;
    if (m < radius) { logWrite(boneName, { held: 1 }); return; } // solver noise — hold the accepted pose
    const isArm = /UpperArm|LowerArm|Hand$/.test(boneName);
    const cap = isFinger ? 0.6 : isArm ? 0.5 : 0.85;
    if (m > cap) { const s = cap / m; nx = held[0] + dx * s; ny = held[1] + dy * s; nz = held[2] + dz * s; }
  }
  rig.heldEulers.set(boneName, [nx, ny, nz]);
  logWrite(boneName, { y: +ny.toFixed(2) });
  _e.set(nx, ny, nz);
  _q.setFromEuler(_e);
  const prev = rig.targets.get(boneName);
  if (prev) {
    /* keep the previous target + write times: applyTargets uses them to
       coast (velocity-extrapolate) through brief detection gaps */
    prev.pq.copy(prev.q); prev.pt = prev.t;
    prev.q.copy(_q); prev.tau = tau; prev.t = nowMs; prev.part = writePart;
  } else {
    rig.targets.set(boneName, { q: _q.clone(), pq: _q.clone(), tau, t: nowMs, pt: nowMs, part: writePart });
  }
}

const _dq = new THREE.Quaternion(), _dq2 = new THREE.Quaternion(), _qc = new THREE.Quaternion(), _qIdent = new THREE.Quaternion();
/* Ease every bone / expression / the hips / the gaze toward the latest
   targets. Runs once per animation frame, so the character moves at the
   display's refresh rate with interpolation between inference results.
   ROUND 2 COASTING: while a bone's part is present-but-in-a-gap (no new
   solve for >40ms, not yet declared lost), the target is extrapolated
   along its last measured rotational velocity — capped at 0.35 rad and
   exponentially decayed, so it settles back onto the held pose and can
   NEVER wander or invent motion on a still/frozen input (where the
   measured velocity is ~0 anyway). */
function applyTargets(rig, dt) {
  const nowMs = performance.now();
  for (const [boneName, tgt] of rig.targets) {
    const node = rig.getBone(boneName);
    if (!node) continue;
    let goal = tgt.q;
    const part = tgt.part;
    if (part && part !== 'rest' && tgt.t && tgt.pt && tgt.t > tgt.pt && partPresent(part, nowMs)) {
      const gapMs = nowMs - tgt.t;
      if (gapMs > 40) {
        const dtPrev = (tgt.t - tgt.pt) / 1000;
        if (dtPrev > 0.01 && dtPrev < 2) {
          _dq.copy(tgt.pq).invert().multiply(tgt.q);
          if (_dq.w < 0) { _dq.x *= -1; _dq.y *= -1; _dq.z *= -1; _dq.w *= -1; }
          const ang = 2 * Math.acos(Math.max(-1, Math.min(1, _dq.w)));
          if (ang > 1e-4 && ang < 1.2) {
            const gapS = gapMs / 1000;
            const f = Math.min(gapS / dtPrev, 1.0) * Math.exp(-gapS / 0.45);
            const ext = Math.min(ang * f, 0.35);
            if (ext > 0.002) {
              _dq2.copy(_qIdent).slerp(_dq, ext / ang);
              _qc.copy(tgt.q).multiply(_dq2);
              goal = _qc;
            }
          }
        }
      }
    }
    node.quaternion.slerp(goal, easeK(dt, tgt.tau));
  }
  if (rig.hipsTargetPos) {
    const hips = rig.getBone('hips');
    if (hips) hips.position.lerp(rig.hipsTargetPos, easeK(dt, 0.1));
  }
  for (const [name, tgt] of rig.exprTargets) {
    const cur = rig.exprCurrent.get(name) || 0;
    const next = cur + (tgt.value - cur) * easeK(dt, tgt.tau);
    rig.exprCurrent.set(name, next);
    rig.setExpressionRaw(name, next);
  }
  if (rig.lookTarget && rig.lookPos) rig.lookTarget.position.lerp(rig.lookPos, easeK(dt, 0.08));
}

const POSE_BONE_MAP = [
  ['RightUpperArm', 'rightUpperArm'], ['RightLowerArm', 'rightLowerArm'], ['RightHand', 'rightHand'],
  ['LeftUpperArm', 'leftUpperArm'], ['LeftLowerArm', 'leftLowerArm'], ['LeftHand', 'leftHand'],
  ['RightUpperLeg', 'rightUpperLeg'], ['RightLowerLeg', 'rightLowerLeg'], ['RightFoot', 'rightFoot'],
  ['LeftUpperLeg', 'leftUpperLeg'], ['LeftLowerLeg', 'leftLowerLeg'], ['LeftFoot', 'leftFoot'],
];

const LIMB_BONES = {
  leftArm: ['leftUpperArm', 'leftLowerArm', 'leftHand'],
  rightArm: ['rightUpperArm', 'rightLowerArm', 'rightHand'],
  leftLeg: ['leftUpperLeg', 'leftLowerLeg', 'leftFoot'],
  rightLeg: ['rightUpperLeg', 'rightLowerLeg', 'rightFoot'],
};
const LIMB_OF_BONE = {};
for (const [limb, bones] of Object.entries(LIMB_BONES)) for (const b of bones) LIMB_OF_BONE[b] = limb;

/* gates: per-limb visibility verdicts from the pose landmarks. A gated-off
   limb's bones are simply not written — they hold their last good target
   instead of chasing hallucinated landmarks (the "moves on its own" bug). */
function applyPose(rig, rp, gates, reject = null) {
  if (!rp) return;
  writeSource = 'pose'; writePart = 'pose';
  /* Calibration capture reads the RAW solve (before offsets). */
  if (calib.active) {
    calibAccum('hips', rp.Hips?.rotation); calibAccum('spine', rp.Spine); calibAccum('chest', rp.Chest);
    for (const [kName, bone] of POSE_BONE_MAP) calibAccum(bone, rp[kName]);
    calib.poseSolves++;
  }
  if (gates.torso) {
    setTargetRotation(rig, 'hips', calRot('hips', rp.Hips?.rotation), 0.7, 0.08);
    setTargetRotation(rig, 'spine', calRot('spine', rp.Spine), 0.45, 0.08);
    setTargetRotation(rig, 'chest', calRot('chest', rp.Chest), 0.25, 0.08); // Kalidokit demo dampener (research §3.3)
    /* Hips TRANSLATION no longer comes from Kalidokit Hips.position
       (its y is hard-coded 0 — round 3): root motion is computed from
       the image landmarks in updateRootMotion(), called from the pose
       step with the same frame's landmarks. */
  }
  for (const [kName, bone] of POSE_BONE_MAP) {
    const limb = LIMB_OF_BONE[bone];
    if (limb && !gates[limb]) continue;
    if (reject && reject.has(bone)) continue; // 180° flip solve — dropped, previous target kept
    setTargetRotation(rig, bone, calRot(bone, rp[kName]), 1, 0.055);
  }
}

/* Finger curl gain (research §4.3): Kalidokit under-reads flexion and
   clamps finger z, so proximal/intermediate z is scaled up at the wrap
   level (the vendored solver is never edited). */
const FINGER_GAIN = { Proximal: 1.3, Intermediate: 1.3, Distal: 1.15, Metacarpal: 1.15 };
function applyHands(rig, riggedHand, sidePrefix, rejectFingers = null) {
  if (!riggedHand) return;
  writeSource = 'hands'; writePart = sidePrefix === 'left' ? 'handL' : 'handR';
  /* Calibration capture reads the RAW solve (before offsets/gains). */
  if (calib.active) {
    for (const key of Object.keys(riggedHand)) {
      calibAccum(key.charAt(0).toLowerCase() + key.slice(1), riggedHand[key]);
    }
  }
  for (const key of Object.keys(riggedHand)) {
    // Kalidokit keys look like "RightIndexProximal" — map to VRM "rightIndexProximal"
    const bone = key.charAt(0).toLowerCase() + key.slice(1);
    if (!bone.startsWith(sidePrefix)) continue;
    const seg = /Proximal|Intermediate|Distal|Metacarpal/.exec(bone)?.[0];
    if (rejectFingers && seg && rejectFingers.has(bone.replace(/(Proximal|Intermediate|Distal|Metacarpal)$/, ''))) continue;
    let rot = calRot(bone, riggedHand[key]);
    const gain = seg ? FINGER_GAIN[seg] : 1;
    if (gain !== 1 && rot) rot = { x: rot.x || 0, y: rot.y || 0, z: (rot.z || 0) * gain };
    setTargetRotation(rig, bone, rot, 1, 0.05);
  }
}

/* Face channels -> rig expressions.
   Canonical channels are computed from MediaPipe blendshapes + Kalidokit face. */
const clamp01 = (v) => Math.max(0, Math.min(1, v || 0));
/* Every expression name this app can drive (both rig flavours) — used to
   ease the whole face back to neutral when tracking loses the face. */
const ALL_EXPRESSIONS = ['blink', 'blinkLeft', 'blinkRight', 'aa', 'ih', 'ee', 'oh', 'ou',
  'happy', 'angry', 'sad', 'surprised', 'relaxed',
  'eyeBlinkLeft', 'eyeBlinkRight', 'jawOpen', 'mouthSmileLeft', 'mouthSmileRight',
  'mouthFrownLeft', 'mouthFrownRight', 'browDownLeft', 'browDownRight', 'browInnerUp',
  'eyeWideLeft', 'eyeWideRight', 'eyeSquintLeft', 'eyeSquintRight',
  'noseSneerLeft', 'noseSneerRight', 'cheekPuff'];

function applyFace(rig, channels, headRot) {
  writePart = 'face';
  if (headRot) {
    setTargetRotation(rig, 'neck', headRot, 0.35, 0.09);
    setTargetRotation(rig, 'head', headRot, 0.75, 0.09);
  }
  const c = channels;
  const set = (name, v, tau) => rig.setExprTarget(name, clamp01(v), tau);

  if (rig.kind === 'vrm') {
    if (rig.hasExpression('blinkLeft') || rig.hasExpression('blinkRight')) {
      set('blinkLeft', c.blinkL, 0.045); set('blinkRight', c.blinkR, 0.045);
    } else set('blink', Math.max(c.blinkL, c.blinkR), 0.045);
    set('aa', Math.max(c.mouthA, c.jaw * 0.9), 0.07);
    set('ih', c.mouthI, 0.08); set('ee', c.mouthE, 0.08);
    set('oh', c.mouthO, 0.08); set('ou', Math.max(c.mouthU, c.cheekPuff * 0.7), 0.08);
    set('happy', c.smile * 1.15 - c.frown * 0.7 - c.browDown * 0.3, 0.16);
    set('angry', c.browDown * 0.85 + c.noseSneer * 0.5 - c.smile * 0.6, 0.16);
    set('sad', c.frown * 0.6 + c.browUp * 0.35 - c.smile * 0.7, 0.16);
    set('surprised', c.eyeWide * 0.7 + c.browUp * 0.5 + c.jaw * 0.25, 0.16);
    set('relaxed', c.squint * 0.45 + c.smile * 0.25, 0.18);
  } else {
    // GLB with ARKit-named morph targets: drive them directly
    set('eyeBlinkLeft', c.blinkL, 0.045); set('eyeBlinkRight', c.blinkR, 0.045);
    set('jawOpen', c.jaw, 0.07);
    set('mouthSmileLeft', c.smile, 0.14); set('mouthSmileRight', c.smile, 0.14);
    set('mouthFrownLeft', c.frown, 0.14); set('mouthFrownRight', c.frown, 0.14);
    set('browDownLeft', c.browDown, 0.14); set('browDownRight', c.browDown, 0.14);
    set('browInnerUp', c.browUp, 0.14);
    set('eyeWideLeft', c.eyeWide, 0.14); set('eyeWideRight', c.eyeWide, 0.14);
    set('eyeSquintLeft', c.squint, 0.14); set('eyeSquintRight', c.squint, 0.14);
    set('noseSneerLeft', c.noseSneer, 0.14); set('noseSneerRight', c.noseSneer, 0.14);
    set('cheekPuff', c.cheekPuff, 0.14);
  }
  // pupils -> look target (eased in applyTargets)
  if (rig.lookTarget && c.pupil) {
    if (!rig.lookPos) rig.lookPos = new THREE.Vector3(0, 1.45, 2.5);
    rig.lookPos.set(c.pupil.x * 0.7, 1.45 - c.pupil.y * 0.45, 2.5);
  }
}

/* Face lost: every expression target goes to neutral and the head eases
   back to centre — the character must never hold or invent an expression. */
function neutralizeFace(rig) {
  for (const name of ALL_EXPRESSIONS) rig.setExprTarget(name, 0, 0.18);
  const prevN = rig.targets.get('neck'), prevH = rig.targets.get('head');
  if (prevN) { prevN.q.identity(); prevN.tau = 0.15; prevN.part = 'rest'; rig.heldEulers.set('neck', [0, 0, 0]); }
  if (prevH) { prevH.q.identity(); prevH.tau = 0.15; prevH.part = 'rest'; rig.heldEulers.set('head', [0, 0, 0]); }
  if (rig.lookTarget) {
    if (!rig.lookPos) rig.lookPos = new THREE.Vector3();
    rig.lookPos.set(0, 1.45, 2.5);
  }
}

/* Rest pose: arms resting down, everything else at bind orientation.
   Signs verified empirically against the VRM normalized rig (see
   STATUS.md): negative z on the left upper arm raised it UP, so down is
   +z there, mirrored on the right. This is a FIXED pose — no breathing,
   no head sway, no invented motion of any kind (Baqer: the character
   moved on its own; the old idle breathing/sway was part of that). The
   only idle motion left anywhere is the eye auto-blink, and only when a
   blink morph actually exists. */
const REST_ROTATIONS = {
  leftUpperArm: [0, 0, 1.25], rightUpperArm: [0, 0, -1.25],
  leftLowerArm: [-0.18, 0, 0.12], rightLowerArm: [-0.18, 0, -0.12],
  leftHand: [0, 0, 0.08], rightHand: [0, 0, -0.08],
};
function setRestTarget(rig, boneName, tau = 0.3) {
  if (!rig.getBone(boneName)) return;
  logWrite(boneName, { rest: 1 });
  const r = REST_ROTATIONS[boneName];
  _e.set(r ? r[0] : 0, r ? r[1] : 0, r ? r[2] : 0);
  _q.setFromEuler(_e);
  rig.heldEulers.set(boneName, [_e.x, _e.y, _e.z]); // keep the hold/cap reference in sync
  const prev = rig.targets.get(boneName);
  if (prev) { prev.q.copy(_q); prev.tau = tau; prev.part = 'rest'; prev.t = performance.now(); }
  else rig.targets.set(boneName, { q: _q.clone(), pq: _q.clone(), tau, t: performance.now(), pt: performance.now(), part: 'rest' });
}
function restTargets(rig, bones = null) {
  if (bones) { for (const name of bones) setRestTarget(rig, name); return; }
  for (const name of rig.bones.keys()) setRestTarget(rig, name);
  const rest = rig.restPos.get('hips');
  if (rest) { if (rig.hipsTargetPos) rig.hipsTargetPos.copy(rest); else rig.hipsTargetPos = rest.clone(); }
}

/* ============================================================
   MEDIAPIPE PIPELINE
   ============================================================ */
let poseLandmarker = null, faceLandmarker = null, handLandmarker = null;
let sourceVideo = null;         // <video> feeding frames (camera or test file)
const flipCanvas = document.createElement('canvas');
const flipCtx = flipCanvas.getContext('2d', { willReadFrequently: false });
let running = false, lastTs = 0;

async function createLandmarkers(delegate) {
  const vision = await FilesetResolver.forVisionTasks(MP_WASM);
  const mk = async (Cls, url, extra) => Cls.createFromOptions(vision, {
    baseOptions: { modelAssetPath: url, delegate },
    runningMode: 'VIDEO', ...extra,
  });
  /* Round 2 (MOCAP-RESEARCH §2.1): explicit confidences. Detection stays
     0.5, but PRESENCE/TRACKING drop to 0.4 — that pair decides how long an
     already-found person is held onto, which is exactly where Baqer's
     dropouts came from (defaults silently gave up at 0.5). */
  /* Pose FULL first (§2.4): the lite model's visibility scores are the
     least reliable of the three variants (Google mAP 45.0 vs 62.6) and
     our limb gates run on those scores. Full at the 640px inference size
     is the default candidate; lite remains the automatic fallback. */
  let p = null;
  try {
    p = await mk(PoseLandmarker, MODEL_URLS.poseFull, {
      numPoses: 1, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.4, minTrackingConfidence: 0.4,
    });
    window.__MIRROR.poseModel = 'full';
  } catch (e) {
    console.warn('pose FULL failed, falling back to lite:', e);
    p = await mk(PoseLandmarker, MODEL_URLS.pose, {
      numPoses: 1, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.4, minTrackingConfidence: 0.4,
    });
    window.__MIRROR.poseModel = 'lite';
  }
  const [f, h] = await Promise.all([
    mk(FaceLandmarker, MODEL_URLS.face, {
      numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
      minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.4, minTrackingConfidence: 0.4,
    }),
    mk(HandLandmarker, MODEL_URLS.hand, {
      numHands: 2, minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.4, minTrackingConfidence: 0.4,
    }),
  ]);
  return { p, f, h };
}

async function initTracking() {
  let webgl2 = false;
  try { webgl2 = !!document.createElement('canvas').getContext('webgl2'); } catch (e) { /* no webgl2 */ }
  window.__MIRROR.delegateInfo = { requested: 'GPU', webgl2 };
  try {
    ({ p: poseLandmarker, f: faceLandmarker, h: handLandmarker } = await createLandmarkers('GPU'));
    window.__MIRROR.delegate = 'GPU';
  } catch (e) {
    console.warn('GPU delegate failed, falling back to CPU:', e);
    window.__MIRROR.delegateInfo.requested = 'CPU-fallback';
    ({ p: poseLandmarker, f: faceLandmarker, h: handLandmarker } = await createLandmarkers('CPU'));
    window.__MIRROR.delegate = 'CPU';
  }
}

/* Inference works on a copy whose LONG side is capped at 640px
   (MOCAP-RESEARCH §1.1: XR Animator hard-codes 640x480-class mobile
   inference; the landmark models internally resize to ~256px anyway, so
   bigger frames only burn copy/upload time — a portrait 1080x1920 frame
   now infers at 360x640 instead of 640x1138). The CAPTURE itself is
   untouched (1080p60 as the phone delivers it) and the PiP preview shows
   the original stream. */
const INFER_MAX_W = 640;
function drawFlippedFrame() {
  const w0 = sourceVideo.videoWidth, h0 = sourceVideo.videoHeight;
  if (!w0) return false;
  const s = Math.min(1, INFER_MAX_W / Math.max(w0, h0));
  const w = Math.max(2, Math.round(w0 * s)), h = Math.max(2, Math.round(h0 * s));
  if (flipCanvas.width !== w || flipCanvas.height !== h) { flipCanvas.width = w; flipCanvas.height = h; }
  flipCtx.save();
  flipCtx.translate(w, 0); flipCtx.scale(-1, 1);
  flipCtx.drawImage(sourceVideo, 0, 0, w, h);
  flipCtx.restore();
  return true;
}

const blendDict = (res) => {
  const d = {};
  const cats = res?.faceBlendshapes?.[0]?.categories;
  if (cats) for (const c of cats) d[c.categoryName] = c.score;
  return d;
};

/* ============================================================
   TRACKING — staggered, gated, filtered.
   One landmarker runs per render tick (never all three at once: that
   coupling is what pinned the whole app to ~20fps on Baqer's phone).
   Each step writes motion TARGETS only; applyTargets() interpolates
   toward them every animation frame, so the rendered motion runs at
   display rate (up to his 120Hz) even when inference is ~30Hz.
   ============================================================ */
const VIS_TORSO_MIN = 0.4, VIS_LIMB_MIN = 0.5;
const trackState = {
  poseFound: false, faceFound: false,
  handFound: { left: false, right: false },
  handSeenAt: { left: 0, right: 0 },
  handRelaxed: { left: true, right: true },
  lastPoseAt: 0, lastFaceAt: 0,
  limbSeenAt: { leftArm: 0, rightArm: 0, leftLeg: 0, rightLeg: 0 },
  limbRelaxed: { leftArm: true, rightArm: true, leftLeg: true, rightLeg: true },
  gates: { torso: false, leftArm: false, rightArm: false, leftLeg: false, rightLeg: false },
  vis: { torso: 0, leftArm: 0, rightArm: 0, leftLeg: 0, rightLeg: 0 },
  raw: { jawOpen: 0, eyeBlinkLeft: 0, mouthSmile: 0, browInnerUp: 0 },
  faceNeutral: true, fullRest: true,
  handFallbackAt: { left: 0, right: 0 },
  wristVis: { left: 0, right: 0 },
  lmPose: null, lmFace: null, lmHands: { left: null, right: null },
};
const faceFilters = new FilterBank();
/* Emotion channels additionally pass a HOLD: a filtered value that stays
   within a small band of the last accepted one is treated as blendshape
   noise and the accepted value is kept — expressions change when the
   face decisively changes, not on every solver wobble (Baqer: "random
   facial expressions"). Mouth shapes and blinks are NOT held: they carry
   speech and real blinks and are only filtered. */
const HOLD_CH = { smile: 0.06, frown: 0.06, browDown: 0.07, browUp: 0.07, eyeWide: 0.08, squint: 0.06, noseSneer: 0.07, cheekPuff: 0.08 };
const channelHold = new Map();
function holdChannel(key, v) {
  const th = HOLD_CH[key];
  if (th === undefined) return v;
  const held = channelHold.get(key);
  if (held !== undefined && Math.abs(v - held) < th) return held;
  channelHold.set(key, v);
  return v;
}

function perfModel(name, t0) {
  window.__MIRROR.modelRuns[name]++;
  window.__MIRROR.modelMs[name] += performance.now() - t0;
  window.__MIRROR.frameCount++;
  window.__MIRROR.perfMs += performance.now() - t0;
  window.__MIRROR.perfN++;
}

function handBonesOf(side) {
  return VRM_BONES.filter((n) => n.startsWith(side)
    && (n === side + 'Hand' || /Thumb|Index|Middle|Ring|Little/.test(n)));
}

/* Step-cadence tracking: staleness thresholds scale with how often each
   landmarker actually runs on this device (see staleMs). */
const stepIntervalEMA = { pose: 0, face: 0, hands: 0 };
const stepLastAt = { pose: 0, face: 0, hands: 0 };
function noteStep(kind, now) {
  if (stepLastAt[kind] > 0) {
    const d = now - stepLastAt[kind];
    if (d > 0 && d < 60000) stepIntervalEMA[kind] = stepIntervalEMA[kind] ? stepIntervalEMA[kind] * 0.7 + d * 0.3 : d;
  }
  stepLastAt[kind] = now;
}
function staleMs(kind, base) {
  return Math.min(20000, Math.max(base, 2.5 * (stepIntervalEMA[kind] || 0)));
}

/* ============================================================
   ROUND 2 — PRESENCE, COASTING, FLIP REJECTION (MOCAP-RESEARCH)
   A part (pose / face / each hand) is only declared LOST after a
   sustained absence: lostAfterMs scales with the part's real step
   interval on this device, floored at 650ms (research §2.2 + Baqer's
   "مجرد شكلي يطلع فورا يلتقط"). During the grace window the part is
   PRESENT-but-coasting: badges stay on (no flicker), targets coast on
   their last measured velocity and decay back to the held pose
   (applyTargets), and nothing relaxes to rest. On re-acquisition the
   blend-in is slowed for ~160ms instead of snapping.
   ============================================================ */
const presence = {
  seen: { pose: 0, face: 0, handL: 0, handR: 0 },
  reacq: { pose: 0, face: 0, handL: 0, handR: 0 },
};
const PART_STEP = { pose: 'pose', face: 'face', handL: 'hands', handR: 'hands' };
function lostAfterMs(part) {
  const ema = stepIntervalEMA[PART_STEP[part]] || 0;
  if (!ema) return 1200;
  return Math.min(20000, Math.max(650, 2.2 * ema));
}
function partPresent(part, nowMs) {
  return presence.seen[part] > 0 && (nowMs - presence.seen[part]) <= lostAfterMs(part);
}
function partCoasting(part, nowMs) {
  return partPresent(part, nowMs) && (nowMs - presence.seen[part]) > 120;
}
function markSeen(part, nowMs) {
  const prev = presence.seen[part];
  if (prev > 0 && (nowMs - prev) > lostAfterMs(part)) presence.reacq[part] = nowMs + 160;
  presence.seen[part] = nowMs;
}
/* Which part the current apply* call is writing for — recorded on each
   target entry so applyTargets knows whether it may coast. */
let writePart = 'pose';

/* Flip rejection (research §3.2, AIRI): if a bone's newly solved
   DIRECTION (joint->joint, world space) nearly reverses the last
   accepted one (dot < -0.2), the solve is a 180° flip — reject it
   outright instead of filtering it, because filtering a flip walks the
   bone through the wrong path and reads as "random" motion. */
const prevDirs = { pose: {}, handL: {}, handR: {} };
function dirReject(store, key, a, b) {
  if (!a || !b) return false;
  const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
  const len = Math.hypot(dx, dy, dz);
  if (len < 1e-6) return false;
  const cur = [dx / len, dy / len, dz / len];
  const prev = store[key];
  if (prev) {
    const dot = prev[0] * cur[0] + prev[1] * cur[1] + prev[2] * cur[2];
    if (dot < -0.2) { window.__MIRROR.flipRejections++; return true; }
  }
  store[key] = cur;
  return false;
}
const POSE_DIR_BONES = {
  leftUpperArm: [11, 13], leftLowerArm: [13, 15], leftHand: [15, 19],
  rightUpperArm: [12, 14], rightLowerArm: [14, 16], rightHand: [16, 20],
  leftUpperLeg: [23, 25], leftLowerLeg: [25, 27], leftFoot: [27, 31],
  rightUpperLeg: [24, 26], rightLowerLeg: [26, 28], rightFoot: [28, 32],
};

/* ============================================================
   ROUND 3 — T-POSE OFFSET CALIBRATION (MOCAP-RESEARCH §3.4)
   Kalidokit solves against an assumed ideal T-pose. A real person's
   solved T-pose is NOT zero: shoulder width, camera tilt and stance
   leave a constant per-bone bias, and a constant bias is exactly what
   "the character moves like someone else" feels like. The community
   pattern for Kalidokit apps (research §3.4): the user holds a T-pose
   for ~2s, the solved eulers are averaged per bone, and that average
   becomes a zero offset subtracted from every later solve (the euler
   form of AIRI's rest-basis correction, R = target · rest⁻¹, with the
   subtraction happening BEFORE the filter bank so holds/caps/filters
   all see corrected values). Offsets clear when the character changes.
   ============================================================ */
const calib = {
  active: false, startedAt: 0, poseSolves: 0, done: false,
  samples: new Map(), hipsImg: { cx: 0, cy: 0, spine: 0, n: 0 },
  offsets: new Map(),
};
function calibAccum(bone, rot) {
  if (!rot) return;
  let arr = calib.samples.get(bone);
  if (!arr) { arr = []; calib.samples.set(bone, arr); }
  arr.push([rot.x || 0, rot.y || 0, rot.z || 0]);
  if (arr.length > 90) arr.splice(0, arr.length - 90);
}
function startCalibration() {
  calib.active = true; calib.done = false;
  calib.startedAt = performance.now(); calib.poseSolves = 0;
  calib.samples.clear(); calib.hipsImg = { cx: 0, cy: 0, spine: 0, n: 0 };
  window.__MIRROR.calibration = { active: true, done: false, bones: 0 };
  setStatus('🎯 المعايرة: قف بوضعية T — افتح ذراعيك أفقياً واثبت…');
}
function finalizeCalibration() {
  calib.active = false;
  calib.offsets.clear();
  /* MEDIAN per axis, not the mean: the window always contains the
     transient of the user raising their arms INTO the T and the odd
     bad solve — a mean lets those outliers bend every offset, a median
     ignores them. */
  const med = (arr, ax) => { const v = arr.map((s) => s[ax]).sort((a, b) => a - b); return v[Math.floor(v.length / 2)]; };
  for (const [bone, arr] of calib.samples) {
    if (arr.length >= 2) calib.offsets.set(bone, [med(arr, 0), med(arr, 1), med(arr, 2)]);
  }
  if (calib.hipsImg.n >= 2) {
    rootHome = { cx: calib.hipsImg.cx / calib.hipsImg.n, cy: calib.hipsImg.cy / calib.hipsImg.n, spine: calib.hipsImg.spine / calib.hipsImg.n };
    rootHomeAcc = null;
  }
  calib.done = calib.offsets.size >= 6;
  window.__MIRROR.calibration = { active: false, done: calib.done, bones: calib.offsets.size };
  setStatus(calib.done ? '✔ تمت المعايرة — الشخصية مضبوطة على وقفتك' : '⚠️ المعايرة ما اكتملت — خلّيك بوضعية T وجرّب مرة ثانية');
}
/* Subtract the calibrated T-pose bias from a raw solve (wrapped). */
function calRot(bone, rot) {
  if (!rot || !calib.offsets.size) return rot;
  const o = calib.offsets.get(bone);
  if (!o) return rot;
  return { x: wrapPi((rot.x || 0) - o[0]), y: wrapPi((rot.y || 0) - o[1]), z: wrapPi((rot.z || 0) - o[2]) };
}

/* ============================================================
   ROUND 3 — ROOT MOTION from the IMAGE landmarks.
   Kalidokit's Hips.position cannot carry locomotion: its y is
   hard-coded to 0 in the solver, its x is merely where the hips sit
   in the camera frame, and its z is a spine-length proxy (see
   calcHips in kalidokit.es.js). That is why the character never
   walked or crouched: the channel was empty by construction. Real
   root motion lives in the 2D landmarks — hip-centre position in the
   frame, with spine length as the scale/distance reference. Signals
   are expressed in body units (multiples of spine length) relative to
   a captured home stance, and gated by the image-space stillness of
   the very joints they read: a frozen frame yields exactly 0
   displacement, so the hips target is never rewritten and the
   frozen-frame acceptance holds by construction.
   ============================================================ */
let rootHome = null, rootHomeAcc = null, rootSolvesSeen = 0;
function hipMetrics(img) {
  if (!img || img.length < 33) return null;
  const cx = (img[23].x + img[24].x) / 2, cy = (img[23].y + img[24].y) / 2;
  const sx = (img[11].x + img[12].x) / 2, sy = (img[11].y + img[12].y) / 2;
  const spine = Math.hypot(sx - cx, sy - cy);
  if (!(spine > 0.03)) return null;
  return { cx, cy, spine };
}
const ROOT_GAIN = { x: 0.85, y: 0.75, z: 1.4 };
function updateRootMotion(rig, img, now) {
  const hm = hipMetrics(img);
  if (!hm) return;
  if (calib.active) {
    calib.hipsImg.cx += hm.cx; calib.hipsImg.cy += hm.cy; calib.hipsImg.spine += hm.spine; calib.hipsImg.n++;
  }
  const dispT = trackState.disp2d?.torso ?? 1;
  if (!rootHome) {
    /* Home stance = the first near-still solves of tracking (or the
       calibration capture, which sets rootHome directly). The count is
       deliberately small (3 near-still solves ≈ 100ms at phone
       cadence) and there is a hard fallback — after 8 tracked solves
       with no still moment, home is taken from the current metrics:
       a slightly-off home only shifts the neutral point, while NO home
       means no root motion at all (the first fixed-build sandbox runs
       measured exactly that failure on the motion clips). */
    rootSolvesSeen++;
    if (dispT < 0.02) {
      if (!rootHomeAcc) rootHomeAcc = { cx: 0, cy: 0, spine: 0, n: 0 };
      rootHomeAcc.cx += hm.cx; rootHomeAcc.cy += hm.cy; rootHomeAcc.spine += hm.spine; rootHomeAcc.n++;
      if (rootHomeAcc.n >= 3) {
        rootHome = { cx: rootHomeAcc.cx / rootHomeAcc.n, cy: rootHomeAcc.cy / rootHomeAcc.n, spine: rootHomeAcc.spine / rootHomeAcc.n };
        rootHomeAcc = null;
      }
    } else if (rootSolvesSeen >= 8) {
      rootHome = { cx: hm.cx, cy: hm.cy, spine: hm.spine };
    }
    return;
  }
  const spineRatio = hm.spine / rootHome.spine;
  const moved = dispT >= 0.0035 || Math.abs(spineRatio - 1) >= 0.015;
  if (!moved) return; // still (or frozen): hips target untouched — no drift
  const rest = rig.restPos.get('hips');
  if (!rest) return;
  const t = now / 1000;
  const fx = rig.filters.get('rootPos:x', 'root'), fy = rig.filters.get('rootPos:y', 'root'), fz = rig.filters.get('rootPos:z', 'root');
  const dxB = (hm.cx - rootHome.cx) / hm.spine;   // sideways, in body units
  const dyB = (hm.cy - rootHome.cy) / hm.spine;   // down-positive in image space
  _v.set(
    rest.x + THREE.MathUtils.clamp(fx.push(-dxB * ROOT_GAIN.x, t), -0.8, 0.8),
    rest.y + THREE.MathUtils.clamp(fy.push(-dyB * ROOT_GAIN.y, t), -0.6, 0.25),
    rest.z + THREE.MathUtils.clamp(fz.push((spineRatio - 1) * ROOT_GAIN.z, t), -0.7, 1.0)
  );
  if (rig.hipsTargetPos) rig.hipsTargetPos.copy(_v); else rig.hipsTargetPos = _v.clone();
}

/* Pose-keypoint finger fallback (round 2): when the hand landmarker has
   lost a hand but the pose model still sees that arm, keep the fingers
   posed from the pose hand keypoints instead of easing to rest. The
   pose model gives only wrist/pinky/index/thumb points, so this is an
   OPENNESS estimate (mean wrist->fingertip distance relative to forearm
   length), written as uniform finger curl — coarse, but the hand stays
   posed and roughly right instead of dying. The hand landmarker takes
   over again the moment it re-acquires the hand. */
const FINGER_NAMES = ['Index', 'Middle', 'Ring', 'Little'];
const fbState = { left: null, right: null };
function applyPoseFingerFallback(rig, side, world) {
  const L = side === 'left';
  const W = world[L ? 15 : 16], E = world[L ? 13 : 14];
  const tips = [world[L ? 17 : 18], world[L ? 19 : 20], world[L ? 21 : 22]]; // pinky, index, thumb
  if (!W || !E || tips.some((p) => !p)) return;
  const d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
  const forearm = d(E, W);
  if (forearm < 1e-4) return;
  const openness = (d(W, tips[0]) + d(W, tips[1]) + d(W, tips[2])) / 3 / forearm;
  const curl = Math.max(0, Math.min(1, (0.62 - openness) / (0.62 - 0.25)));
  /* Stillness guard: pose hand keypoints are the model's least stable
     landmarks — on a still hand their jitter must not become finger
     motion. The fallback rewrites fingers ONLY when the curl ESTIMATE
     itself decisively changed (>= 0.12); hand translation alone never
     rewrites fingers. */
  const prev = fbState[side];
  if (prev && Math.abs(curl - prev.curl) < 0.12) return;
  fbState[side] = { curl };
  const sign = L ? 1 : -1; // measured euler convention: left curls +z, right -z
  writePart = L ? 'handL' : 'handR';
  for (const f of FINGER_NAMES) {
    setTargetRotation(rig, side + f + 'Proximal', { x: 0, y: 0, z: sign * curl * 0.85 }, 1, 0.09);
    setTargetRotation(rig, side + f + 'Intermediate', { x: 0, y: 0, z: sign * curl * 0.7 }, 1, 0.09);
    setTargetRotation(rig, side + f + 'Distal', { x: 0, y: 0, z: sign * curl * 0.5 }, 1, 0.09);
  }
  setTargetRotation(rig, side + 'ThumbProximal', { x: 0, y: 0, z: sign * curl * 0.5 }, 1, 0.09);
}

function runPoseStep(now) {
  noteStep('pose', now);
  const t0 = performance.now();
  try {
    const res = poseLandmarker.detectForVideo(flipCanvas, now);
    if (res?.landmarks?.length && res?.worldLandmarks?.length) {
      trackState.poseFound = true; trackState.lastPoseAt = now; trackState.fullRest = false;
      markSeen('pose', now);
      window.__MIRROR.counts.pose++;
      const lm = res.landmarks[0];
      trackState.lmPose = lm;
      skelUpdate('pose', lm, now);
      trackState.wristVis = {
        left: typeof lm[15]?.visibility === 'number' ? lm[15].visibility : 0,
        right: typeof lm[16]?.visibility === 'number' ? lm[16].visibility : 0,
      };
      const vis = (i) => (lm[i] && typeof lm[i].visibility === 'number') ? lm[i].visibility : 1;
      const v = {
        torso: Math.min(vis(11), vis(12), vis(23), vis(24)),
        leftArm: Math.min(vis(11), vis(13), vis(15)),
        rightArm: Math.min(vis(12), vis(14), vis(16)),
        leftLeg: Math.min(vis(23), vis(25), vis(27)),
        rightLeg: Math.min(vis(24), vis(26), vis(28)),
      };
      trackState.vis = v;
      /* Hysteresis (research §2.3: per-landmark gate at 0.5 with the
         parent->child cascade — the limb value here is the MINIMUM over
         the limb's joints, which IS the cascade, and the leg minimum
         includes the ankle, which is AIRI's ankle rule): a limb opens at
         >= 0.5 visibility and closes below 0.4 — borderline limbs
         (crossed arms sit right at ~0.5) must not flicker the gate
         open/closed between solves. */
      if (!trackState.gateOpen) trackState.gateOpen = { torso: false, leftArm: false, rightArm: false, leftLeg: false, rightLeg: false };
      const go = trackState.gateOpen;
      const hyst = (key, val, openAt, closeBelow) => { go[key] = go[key] ? val >= closeBelow : val >= openAt; return go[key]; };
      const gates = {
        torso: hyst('torso', v.torso, VIS_TORSO_MIN, 0.32),
        leftArm: hyst('leftArm', v.leftArm, 0.5, 0.4), rightArm: hyst('rightArm', v.rightArm, 0.5, 0.4),
        leftLeg: hyst('leftLeg', v.leftLeg, 0.5, 0.4), rightLeg: hyst('rightLeg', v.rightLeg, 0.5, 0.4),
      };
      trackState.gates = gates;
      for (const limb of Object.keys(trackState.limbSeenAt)) {
        if (gates[limb]) { trackState.limbSeenAt[limb] = now; trackState.limbRelaxed[limb] = false; }
      }
      /* POSITION-STILLNESS HOLD — the decisive guard for "the character
         moves on its own": if a limb's JOINT POSITIONS (world landmarks,
         metres) barely moved since the previous solve, the limb is
         physically still, so any change in its solved ROTATION is solver
         noise (the crossed-arms failure mode: positions stable, twist
         unstable) and the limb's targets are NOT rewritten. The hold
         releases the moment the joints actually move. Rate-independent:
         it compares physical positions, not per-frame deltas. */
      const world = res.worldLandmarks[0];
      const prevW = trackState.prevWorld;
      const still = { torso: false, leftArm: false, rightArm: false, leftLeg: false, rightLeg: false };
      if (prevW && world && world.length >= 33 && prevW.length >= 33) {
        const disp = (i) => Math.hypot(world[i].x - prevW[i].x, world[i].y - prevW[i].y, world[i].z - prevW[i].z);
        const maxDisp = (idxs) => Math.max(...idxs.map(disp));
        const d = {
          torso: maxDisp([11, 12, 23, 24]),
          leftArm: maxDisp([11, 13, 15]), rightArm: maxDisp([12, 14, 16]),
          leftLeg: maxDisp([23, 25, 27]), rightLeg: maxDisp([24, 26, 28]),
        };
        trackState.stillDisp = Object.fromEntries(Object.entries(d).map(([k, val]) => [k, +val.toFixed(3)]));
        const rawStill = {
          torso: d.torso < 0.03,
          leftArm: d.leftArm < 0.045, rightArm: d.rightArm < 0.045,
          leftLeg: d.leftLeg < 0.045, rightLeg: d.rightLeg < 0.045,
        };
        /* The hold ENGAGES on the first still solve but RELEASES only
           after 2 consecutive moving solves: single-solve estimator
           flicker (measured up to 5.5cm on a frozen image) can no longer
           punch a hole in the hold, while real movement — which persists
           across solves — releases it with one solve of delay. */
        if (!trackState.stillRun) trackState.stillRun = { torso: 0, leftArm: 0, rightArm: 0, leftLeg: 0, rightLeg: 0 };
        if (!trackState.moveRun) trackState.moveRun = { torso: 0, leftArm: 0, rightArm: 0, leftLeg: 0, rightLeg: 0 };
        for (const k of Object.keys(rawStill)) {
          if (rawStill[k]) { trackState.stillRun[k]++; trackState.moveRun[k] = 0; }
          else { trackState.moveRun[k]++; if (trackState.moveRun[k] >= (k === 'torso' ? 2 : 3)) trackState.stillRun[k] = 0; }
          still[k] = trackState.stillRun[k] > 0;
        }
      }
      if (world) trackState.prevWorld = world.map((p) => ({ x: p.x, y: p.y, z: p.z }));
      /* 2D image-landmark displacement (normalised frame units) — the
         model's primary output, far more stable than world landmarks. */
      const img = res.landmarks[0];
      const prevI = trackState.prevImg;
      if (prevI && img && img.length >= 33 && prevI.length >= 33) {
        const d2 = (i) => Math.hypot(img[i].x - prevI[i].x, img[i].y - prevI[i].y);
        const m2 = (idxs) => Math.max(...idxs.map(d2));
        trackState.disp2d = {
          torso: +m2([11, 12, 23, 24]).toFixed(4),
          leftArm: +m2([11, 13, 15]).toFixed(4), rightArm: +m2([12, 14, 16]).toFixed(4),
          leftLeg: +m2([23, 25, 27]).toFixed(4), rightLeg: +m2([24, 26, 28]).toFixed(4),
        };
      }
      if (img) trackState.prevImg = img.map((p) => ({ x: p.x, y: p.y }));
      trackState.still = still;
      const effGates = {};
      for (const k of Object.keys(gates)) effGates[k] = gates[k] && !still[k];
      const rig = currentRig;
      if (rig) {
        /* Flip rejection (research §3.2): directions from the world
           landmarks; a near-reversed bone direction drops that bone's
           write for this solve. */
        const reject = new Set();
        for (const [bone, [ia, ib]] of Object.entries(POSE_DIR_BONES)) {
          if (dirReject(prevDirs.pose, bone, world[ia], world[ib])) reject.add(bone);
        }
        const rp = Kalidokit.Pose.solve(res.worldLandmarks[0], res.landmarks[0], {
          runtime: 'mediapipe',
          imageSize: { width: flipCanvas.width, height: flipCanvas.height },
          enableLegs: true,
        });
        if (rp) {
          applyPose(rig, rp, effGates, reject);
          if (IS_TEST) {
            const L = window.__MIRROR.rawPose;
            L.push({ t: Math.round(now), lua: rp.LeftUpperArm, rua: rp.RightUpperArm, hipsPos: rp.Hips?.position || null });
            if (L.length > 4000) L.splice(0, L.length - 4000);
          }
        }
        /* Hands the hand-landmarker has lost but pose still sees: keep
           their fingers posed from pose keypoints. The supervision
           timestamp refreshes on EVERY such pose step (not only when
           the fallback writes) so updateStaleness never relaxes a
           supervised hand to rest — that relax/rewrite cycle was itself
           a finger-oscillation source on borderline hands. */
        for (const side of ['left', 'right']) {
          const part = side === 'left' ? 'handL' : 'handR';
          if (!partPresent(part, now) && gates[side + 'Arm']) {
            trackState.handFallbackAt[side] = now;
            applyPoseFingerFallback(rig, side, world);
          }
        }
        /* Root motion (round 3): hips translation from THIS frame's
           image landmarks — stepping, crouching, bending. */
        if (gates.torso) updateRootMotion(rig, img, now);
      }
    } else { trackState.poseFound = false; trackState.prevWorld = null; trackState.prevImg = null; }
  } catch (e) { /* transient inference errors are non-fatal */ }
  perfModel('pose', t0);
}

function runFaceStep(now) {
  noteStep('face', now);
  const t0 = performance.now();
  try {
    const res = faceLandmarker.detectForVideo(flipCanvas, now);
    if (res?.faceLandmarks?.length) {
      trackState.faceFound = true; trackState.lastFaceAt = now;
      trackState.faceNeutral = false; trackState.fullRest = false;
      markSeen('face', now);
      trackState.lmFace = res.faceLandmarks[0];
      skelUpdate('face', res.faceLandmarks[0], now);
      window.__MIRROR.counts.face++;
      const bs = blendDict(res);
      trackState.raw = {
        jawOpen: bs.jawOpen || 0, eyeBlinkLeft: bs.eyeBlinkLeft || 0,
        mouthSmile: ((bs.mouthSmileLeft || 0) + (bs.mouthSmileRight || 0)) / 2,
        browInnerUp: bs.browInnerUp || 0,
      };
      const rig = currentRig;
      if (rig) {
        const lmCopy = res.faceLandmarks[0].map((p) => ({ ...p })); // Kalidokit scales in place
        const rf = Kalidokit.Face.solve(lmCopy, {
          runtime: 'mediapipe',
          imageSize: { width: flipCanvas.width, height: flipCanvas.height },
          smoothBlink: true,
        });
        if (rf) {
          const g = (n) => bs[n] || 0;
          const t = now / 1000;
          const F = (key, kind, val) => faceFilters.get(key, kind).push(val, t);
          const dead = (val, d) => (Math.abs(val) < d ? 0 : val);
          applyFace(rig, {
            blinkL: F('blinkL', 'blink', bs.eyeBlinkLeft !== undefined ? g('eyeBlinkLeft') : 1 - rf.eye.l),
            blinkR: F('blinkR', 'blink', bs.eyeBlinkRight !== undefined ? g('eyeBlinkRight') : 1 - rf.eye.r),
            jaw: dead(F('jaw', 'mouth', g('jawOpen')), 0.02),
            mouthA: dead(F('mouthA', 'mouth', rf.mouth.shape.A), 0.02),
            mouthI: dead(F('mouthI', 'mouth', rf.mouth.shape.I), 0.03),
            mouthU: dead(F('mouthU', 'mouth', rf.mouth.shape.U), 0.03),
            mouthE: dead(F('mouthE', 'mouth', rf.mouth.shape.E), 0.03),
            mouthO: dead(F('mouthO', 'mouth', rf.mouth.shape.O), 0.03),
            smile: dead(holdChannel('smile', F('smile', 'face', (g('mouthSmileLeft') + g('mouthSmileRight')) / 2)), 0.05),
            frown: dead(holdChannel('frown', F('frown', 'face', (g('mouthFrownLeft') + g('mouthFrownRight')) / 2)), 0.05),
            browDown: dead(holdChannel('browDown', F('browDown', 'face', (g('browDownLeft') + g('browDownRight')) / 2)), 0.05),
            browUp: dead(holdChannel('browUp', F('browUp', 'face', g('browInnerUp'))), 0.05),
            eyeWide: dead(holdChannel('eyeWide', F('eyeWide', 'face', (g('eyeWideLeft') + g('eyeWideRight')) / 2)), 0.05),
            squint: dead(holdChannel('squint', F('squint', 'face', (g('eyeSquintLeft') + g('eyeSquintRight')) / 2)), 0.05),
            noseSneer: dead(holdChannel('noseSneer', F('noseSneer', 'face', (g('noseSneerLeft') + g('noseSneerRight')) / 2)), 0.05),
            cheekPuff: dead(holdChannel('cheekPuff', F('cheekPuff', 'face', g('cheekPuff'))), 0.05),
            pupil: rf.pupil,
          }, rf.head);
        }
      }
    } else trackState.faceFound = false;
  } catch (e) { /* non-fatal */ }
  perfModel('face', t0);
}

function runHandStep(now) {
  noteStep('hands', now);
  const t0 = performance.now();
  const seen = { left: false, right: false };
  const scores = { left: 0, right: 0 };
  try {
    const res = handLandmarker.detectForVideo(flipCanvas, now);
    if (res?.landmarks?.length) {
      window.__MIRROR.counts.hands++;
      const rig = currentRig;
      for (let i = 0; i < res.landmarks.length; i++) {
        const side = res.handedness?.[i]?.[0]?.categoryName; // 'Left' | 'Right'
        if (!side) continue;
        const key = side === 'Left' ? 'left' : 'right';
        /* Confidence gate: low-confidence "hands" are hallucinations
           (crossed forearms can fake one) — never let them move the
           character. */
        const score = res.handedness?.[i]?.[0]?.score;
        if (typeof score === 'number') scores[key] = Math.max(scores[key], +score.toFixed(2));
        if (typeof score === 'number' && score < 0.5) continue;
        seen[key] = true;
        trackState.handSeenAt[key] = now;
        trackState.handRelaxed[key] = false;
        markSeen(key === 'left' ? 'handL' : 'handR', now);
        trackState.lmHands[key] = res.landmarks[i];
        skelUpdate(key === 'left' ? 'handL' : 'handR', res.landmarks[i], now);
        if (rig) {
          const hw = res.worldLandmarks?.[i];
          /* THE round-2 hand fix (research §3.1): Kalidokit's Hand.solve
             is a 3D solver — feed it the WORLD landmarks like the pose.
             Round 1 fed it the normalized IMAGE landmarks even though
             worldLandmarks was already fetched here, so every finger and
             wrist angle was computed in distorted image space. */
          const riggedHand = hw ? Kalidokit.Hand.solve(hw, side) : null;
          /* Flip rejection for the wrist + each finger's proximal bone. */
          const part = key === 'left' ? 'handL' : 'handR';
          let wristRejected = false;
          const rejectFingers = new Set();
          if (hw && hw.length >= 21) {
            if (dirReject(prevDirs[part], 'wrist', hw[0], hw[9])) wristRejected = true;
            const FDIR = { Thumb: [1, 2], Index: [5, 6], Middle: [9, 10], Ring: [13, 14], Little: [17, 18] };
            for (const [fname, [ia, ib]] of Object.entries(FDIR)) {
              if (dirReject(prevDirs[part], fname, hw[ia], hw[ib])) rejectFingers.add(key + fname);
            }
          }
          /* Position-stillness hold for hands too: if this hand's joints
             (world landmarks, fingertips included) did not move, its
             finger targets are not rewritten — a resting hand's fingers
             cannot crawl. Round 2: the threshold scales with the hand
             step's real cadence (research §4.4) so slow intentional
             motion at low cadence still registers as movement. */
          const prevHW = trackState.prevHandWorld?.[key];
          let handStill = false;
          if (hw && prevHW && hw.length >= 21 && prevHW.length >= 21) {
            let m = 0;
            for (const j of [0, 4, 8, 12, 16, 20]) {
              m = Math.max(m, Math.hypot(hw[j].x - prevHW[j].x, hw[j].y - prevHW[j].y, hw[j].z - prevHW[j].z));
            }
            if (!trackState.handMoveRun) trackState.handMoveRun = { left: 0, right: 0 };
            if (!trackState.handStillRun) trackState.handStillRun = { left: 0, right: 0 };
            const effThresh = Math.min(0.035, Math.max(0.012, 0.02 * ((stepIntervalEMA.hands || 110) / 110)));
            if (m < effThresh) { trackState.handStillRun[key]++; trackState.handMoveRun[key] = 0; }
            /* Round 3: a DECISIVE position motion (>= 3x threshold —
               still position-based, per the note below) releases the
               hold on the FIRST moving solve; waiting for 2 solves at
               hand cadence made real curls feel frozen. */
            else { trackState.handMoveRun[key]++; if (trackState.handMoveRun[key] >= 2 || m > effThresh * 3) trackState.handStillRun[key] = 0; }
            handStill = trackState.handStillRun[key] > 0;
            /* NOTE: no rotation-based override of this hold. Fingertip
               POSITIONS are the ground truth — a real 0.4 rad finger
               curl moves the fingertip ~3-4cm, far above the threshold,
               and the 2-solve moveRun releases the hold for it. The
               world-landmark rotation solve, by contrast, swings ±0.4
               rad on a FROZEN frame (measured in the sandbox) while the
               fingertip positions sit still; an override keyed on the
               solved rotation let exactly that jitter through. */
          }
          if (hw) {
            if (!trackState.prevHandWorld) trackState.prevHandWorld = {};
            trackState.prevHandWorld[key] = hw.map((p) => ({ x: p.x, y: p.y, z: p.z }));
          }
          if (!handStill && riggedHand && !wristRejected) applyHands(rig, riggedHand, key, rejectFingers);
        }
      }
    }
  } catch (e) { /* non-fatal */ }
  trackState.handFound.left = seen.left;
  trackState.handFound.right = seen.right;
  trackState.handScores = scores;
  perfModel('hands', t0);
}

/* Between detections, things that vanished must not freeze mid-gesture
   forever or keep a stale expression: they ease back to rest/neutral.
   Nothing here ever INVENTS motion — targets only ever come from real
   detections or from the fixed rest pose. */
function updateStaleness(rig, nowMs) {
  if (!rig) return;
  /* Thresholds are cadence-aware (staleMs): a part relaxes only when it
     has not been re-detected for clearly longer than the interval at
     which its landmarker actually runs on this device. Fixed sub-second
     thresholds would relax parts that ARE being tracked whenever the
     device is slow — and would fight the position-stillness hold, which
     deliberately does not rewrite seen limbs. */
  for (const limb of Object.keys(LIMB_BONES)) {
    /* A limb whose gate was open at the latest pose step is being tracked
       (possibly position-held) — it must never relax. */
    if (trackState.poseFound && trackState.gates[limb]) continue;
    if (!trackState.limbRelaxed[limb] && trackState.limbSeenAt[limb] > 0
        && nowMs - trackState.limbSeenAt[limb] > staleMs('pose', 2000)) {
      restTargets(rig, LIMB_BONES[limb]);
      trackState.limbRelaxed[limb] = true;
    }
  }
  for (const side of ['left', 'right']) {
    /* The pose-keypoint finger fallback also keeps a lost hand posed —
       while it is writing, the hand must not relax to rest. */
    if (!trackState.handRelaxed[side] && trackState.handSeenAt[side] > 0
        && nowMs - trackState.handSeenAt[side] > staleMs('hands', 900)
        && nowMs - trackState.handFallbackAt[side] > staleMs('pose', 900)) {
      restTargets(rig, handBonesOf(side));
      trackState.handRelaxed[side] = true;
    }
  }
  /* Round 2: the face neutralizes only once it is declared lost under
     the presence rule (>=650ms of absence) — during the grace window the
     expression HOLDS instead of snapping to neutral on one empty step. */
  if (!trackState.faceNeutral && trackState.lastFaceAt > 0 && nowMs - trackState.lastFaceAt > staleMs('face', 650)) {
    neutralizeFace(rig);
    channelHold.clear();
    trackState.faceNeutral = true;
  }
  const lastAny = Math.max(trackState.lastPoseAt, trackState.lastFaceAt);
  if (!trackState.fullRest && !trackState.poseFound && !trackState.faceFound
      && lastAny > 0 && nowMs - lastAny > staleMs('pose', 2500)) {
    restTargets(rig);
    trackState.fullRest = true;
    rootHome = null; rootHomeAcc = null; rootSolvesSeen = 0; // re-home on the next appearance
  }
}

let latestSample = null;
function buildSample() {
  const rig = currentRig;
  const nowMs = performance.now();
  latestSample = {
    t: Math.round(nowMs),
    poseFound: trackState.poseFound, faceFound: trackState.faceFound,
    posePresent: partPresent('pose', nowMs), facePresent: partPresent('face', nowMs),
    handLPresent: partPresent('handL', nowMs), handRPresent: partPresent('handR', nowMs),
    poseCoasting: partCoasting('pose', nowMs), faceCoasting: partCoasting('face', nowMs),
    handsFound: (trackState.handFound.left ? 1 : 0) + (trackState.handFound.right ? 1 : 0),
    handSides: { ...trackState.handFound }, // verdict of the most recent hand run, per side
    handScores: trackState.handScores || null,
    gates: { ...trackState.gates },
    still: trackState.still ? { ...trackState.still } : null,
    stillDisp: trackState.stillDisp ? { ...trackState.stillDisp } : null,
    disp2d: trackState.disp2d ? { ...trackState.disp2d } : null,
    vis: { ...trackState.vis },
    raw: { ...trackState.raw },
    rig: rig ? snapshotRig(rig) : null,
  };
}

function snapshotRig(rig) {
  const bone = (n) => {
    const b = rig.getBone(n); if (!b) return null;
    const e = new THREE.Euler().setFromQuaternion(b.quaternion, 'XYZ');
    return [+e.x.toFixed(3), +e.y.toFixed(3), +e.z.toFixed(3)];
  };
  const expr = (n) => rig.hasExpression(n) ? +(rig.exprCurrent.get(n) || 0).toFixed(3) : null;
  const hipsNode = rig.getBone('hips');
  return {
    hipsPos: hipsNode ? [+hipsNode.position.x.toFixed(3), +hipsNode.position.y.toFixed(3), +hipsNode.position.z.toFixed(3)] : null,
    hips: bone('hips'), spine: bone('spine'), head: bone('head'),
    rightUpperArm: bone('rightUpperArm'), leftUpperArm: bone('leftUpperArm'),
    rightLowerArm: bone('rightLowerArm'), leftLowerArm: bone('leftLowerArm'),
    rightHand: bone('rightHand'), leftHand: bone('leftHand'),
    rightIndexProximal: bone('rightIndexProximal'), leftIndexProximal: bone('leftIndexProximal'),
    rightMiddleProximal: bone('rightMiddleProximal'), leftMiddleProximal: bone('leftMiddleProximal'),
    rightThumbProximal: bone('rightThumbProximal'), leftThumbProximal: bone('leftThumbProximal'),
    expr: {
      blink: expr('blink'), blinkLeft: expr('blinkLeft'), aa: expr('aa'),
      happy: expr('happy'), angry: expr('angry'), surprised: expr('surprised'),
    },
  };
}

/* ============================================================
   MAIN LOOP — render and inference are decoupled.
   Render: every requestAnimationFrame, easing the rig toward the
   latest targets (applyTargets) — this is what can run at 60–120Hz.
   Inference: ONE landmarker per tick on a weighted rotation; an
   adaptive level sheds face/hand frequency when the device is slow
   and restores it when there is headroom. Pose is always protected.
   ============================================================ */
const clock = new THREE.Clock();
let lastBadgeUpdate = 0, lastSamplePush = 0, autoBlinkAt = 0, nextBlink = 2000;
const renderTimes = [], inferTimes = [];
let runStartedAt = 0;

/* Round 2 budget (research §1.2/§1.4): pose is protected at the top
   cadence at EVERY level; face/hands are staggered lower and shed first
   when the device is loaded. No project runs all three models at full
   rate on a phone — pose ~30Hz + face/hands ~15Hz + render-rate
   interpolation is the proven shape (XR Animator / AIRI). */
const SCHEDULES = [
  ['pose', 'face', 'pose', 'hands'],                    // headroom: pose 1/2, face 1/4, hands 1/4
  ['pose', 'face', 'pose', 'hands', 'pose'],            // balanced: pose 3/5
  ['pose', 'pose', 'face', 'pose', 'hands', 'pose'],    // loaded: pose 2/3, face/hands shed
];
let schedLevel = 0, schedIdx = 0, stepCostEMA = 16, stepsSinceEval = 0;
/* Round 3: while a hand is actually in play (detected recently, or a
   wrist clearly visible so a detection is imminent), hands get a much
   larger share of the step budget — finger liveness is bounded by
   hand-solve cadence, and the base patterns starve hands to 1/4 of
   steps even while the user waves both hands at the camera. Pose stays
   the largest share; face yields first. */
const SCHEDULES_H = [
  ['pose', 'hands', 'pose', 'hands', 'face'],          // pose 2/5, hands 2/5
  ['pose', 'hands', 'pose', 'face', 'pose', 'hands'],  // pose 1/2, hands 1/3
  ['pose', 'hands', 'pose', 'pose', 'face', 'pose'],   // pose 2/3, hands 1/6
];
function handsInPlay(nowMs) {
  return partPresent('handL', nowMs) || partPresent('handR', nowMs)
    || trackState.wristVis.left >= 0.5 || trackState.wristVis.right >= 0.5;
}
function nextModel() {
  const pat = (handsInPlay(performance.now()) ? SCHEDULES_H : SCHEDULES)[schedLevel];
  let m = pat[schedIdx % pat.length];
  schedIdx++;
  /* Wrist gating (research §4.2): if the pose step shows both wrists
     out of frame and no hand is currently tracked, a hand step would
     almost surely find nothing — spend that tick on the face instead. */
  if (m === 'hands' && trackState.lastPoseAt > 0
      && !partPresent('handL', performance.now()) && !partPresent('handR', performance.now())
      && trackState.wristVis.left < 0.35 && trackState.wristVis.right < 0.35) {
    m = 'face';
  }
  return m;
}

const rateOf = (times, nowMs) => { const cut = nowMs - 1000; let n = 0; for (const t of times) if (t >= cut) n++; return n; };

/* ============================================================
   SKELETON OVERLAY (Baqer's request, round 2): the tracking skeleton
   drawn on the camera PiP — pose connections + hand connections + face
   oval — from the SAME landmark stream that drives the character
   (the flipped inference frame, which matches the mirrored PiP). It is
   honest by construction: a part that is coasting through a gap is
   drawn DIMMED, and a part declared lost is not drawn at all.
   ============================================================ */
const POSE_CONNECTIONS_FALLBACK = [[0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10], [11, 12], [11, 13], [13, 15], [15, 17], [15, 19], [15, 21], [17, 19], [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20], [11, 23], [12, 24], [23, 24], [23, 25], [24, 26], [25, 27], [26, 28], [27, 29], [28, 30], [29, 31], [30, 32], [27, 31], [28, 32]];
const HAND_CONNECTIONS_FALLBACK = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const FACE_OVAL_IDX = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
/* ROUND 3 overlay state: per-part SMOOTHED landmark buffers + eased
   alpha. The round-2 overlay drew the RAW detection of the moment with
   a step alpha (0.95 fresh / 0.32 coasting / 0) — every inference
   hiccup became a visible blink and every raw point shimmered. The
   buffers below follow the same "held state" philosophy the character
   itself uses: detections only FEED the buffer; the overlay draws the
   buffer, so a part that is present-or-coasting is drawn continuously
   from filtered positions. */
const skelBuf = { pose: null, face: null, handL: null, handR: null };
const skelBufAt = { pose: 0, face: 0, handL: 0, handR: 0 };
const skelAlpha = { pose: 0, face: 0, handL: 0, handR: 0 };
let _skelLastDraw = 0;
function skelUpdate(part, lm, now) {
  if (!lm || !lm.length) return;
  const buf = skelBuf[part];
  if (!buf || buf.length !== lm.length || now - skelBufAt[part] > lostAfterMs(part)) {
    skelBuf[part] = lm.map((p) => ({ x: p.x, y: p.y })); // (re)acquire: snap
  } else {
    const dt = Math.min(0.25, Math.max(0.001, (now - skelBufAt[part]) / 1000));
    const a = 1 - Math.exp(-dt / 0.05); // 50ms position smoothing
    const dead = 0.0012;               // ~1px deadband kills static shimmer
    const b = skelBuf[part];
    for (let i = 0; i < lm.length; i++) {
      if (!lm[i]) continue;
      const dx = lm[i].x - b[i].x, dy = lm[i].y - b[i].y;
      if (Math.abs(dx) > dead) b[i].x += dx * a;
      if (Math.abs(dy) > dead) b[i].y += dy * a;
    }
  }
  skelBufAt[part] = now;
}

let skelOn = true;
/* Fix-round-3 instrumentation: per-draw overlay record — the alpha each
   part was drawn with and the mean displacement of its drawn points
   since the previous draw (point jitter, in thousandths of frame
   width). This is how overlay "flicker" is counted, before and after. */
const _skelPrev = {};
let _skelLogAt = 0;
function skelJitter(part, lm) {
  if (!lm) { _skelPrev[part] = null; return null; }
  const prev = _skelPrev[part];
  let jit = null;
  if (prev && prev.length === lm.length) {
    let s = 0, n = 0;
    for (let i = 0; i < lm.length; i++) { if (lm[i] && prev[i]) { s += Math.hypot(lm[i].x - prev[i].x, lm[i].y - prev[i].y); n++; } }
    if (n) jit = +(s / n * 1000).toFixed(2);
  }
  _skelPrev[part] = lm.map((p) => (p ? { x: p.x, y: p.y } : null));
  return jit;
}
function drawSkeleton() {
  if (!skelCtx) return;
  const cw = skelCanvas.clientWidth, ch = skelCanvas.clientHeight;
  if (!skelOn || pipWrap.hidden || !cw || !ch || !sourceVideo || !sourceVideo.videoWidth) {
    if (skelCanvas.width) skelCtx.clearRect(0, 0, skelCanvas.width, skelCanvas.height);
    return;
  }
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.round(cw * dpr), H = Math.round(ch * dpr);
  if (skelCanvas.width !== W || skelCanvas.height !== H) { skelCanvas.width = W; skelCanvas.height = H; }
  const vw = sourceVideo.videoWidth, vh = sourceVideo.videoHeight;
  const scale = Math.max(cw / vw, ch / vh), dw = vw * scale, dh = vh * scale;
  const ox = (cw - dw) / 2, oy = (ch - dh) / 2;
  const X = (p) => ox + p.x * dw, Y = (p) => oy + p.y * dh;
  skelCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  skelCtx.clearRect(0, 0, cw, ch);
  const nowMs = performance.now();
  /* ROUND 3: alpha is EASED toward its presence target (fast attack,
     slow release) instead of stepping 0.95 <-> 0.32 <-> 0 at the
     inference cadence — the step function WAS the visible blink, and
     points come from the smoothed buffers (skelUpdate), never from
     the raw detection of the moment. A coasting part stays drawn at
     the dim target; a lost part fades out over ~0.5s instead of
     vanishing between two frames. */
  const dtDraw = _skelLastDraw ? Math.min(0.1, (nowMs - _skelLastDraw) / 1000) : 0.016;
  _skelLastDraw = nowMs;
  const alphaStep = (part) => {
    const target = !partPresent(part, nowMs) ? 0 : (partCoasting(part, nowMs) ? 0.5 : 0.95);
    const tau = target > skelAlpha[part] ? 0.06 : 0.3;
    skelAlpha[part] += (target - skelAlpha[part]) * (1 - Math.exp(-dtDraw / tau));
    if (target === 0 && skelAlpha[part] < 0.02) skelAlpha[part] = 0;
    return skelAlpha[part];
  };
  const drawSet = (lm, conns, color, dotR) => {
    skelCtx.strokeStyle = color; skelCtx.fillStyle = color; skelCtx.lineWidth = 1.8;
    skelCtx.beginPath();
    for (const c of conns) {
      // MediaPipe connection lists are {start, end} objects; our fallbacks are [a, b] pairs
      const a = Array.isArray(c) ? c[0] : c.start, b = Array.isArray(c) ? c[1] : c.end;
      if (!lm[a] || !lm[b]) continue;
      skelCtx.moveTo(X(lm[a]), Y(lm[a])); skelCtx.lineTo(X(lm[b]), Y(lm[b]));
    }
    skelCtx.stroke();
    skelCtx.beginPath();
    for (const p of lm) { if (!p) continue; skelCtx.moveTo(X(p) + dotR, Y(p)); skelCtx.arc(X(p), Y(p), dotR, 0, 6.2832); }
    skelCtx.fill();
  };
  const logRec = IS_TEST ? { t: Math.round(nowMs), pose: 0, handL: 0, handR: 0, face: 0, jitPose: null, jitHandL: null, jitHandR: null, jitFace: null } : null;
  const pa = alphaStep('pose');
  if (pa > 0.02 && skelBuf.pose) {
    skelCtx.globalAlpha = pa;
    drawSet(skelBuf.pose, PoseLandmarker.POSE_CONNECTIONS || POSE_CONNECTIONS_FALLBACK, '#8dff2e', 2.1);
    if (logRec) { logRec.pose = +pa.toFixed(2); logRec.jitPose = skelJitter('pose', skelBuf.pose); }
  } else if (logRec) skelJitter('pose', null);
  for (const side of ['left', 'right']) {
    const part = side === 'left' ? 'handL' : 'handR';
    const a = alphaStep(part);
    if (a > 0.02 && skelBuf[part]) {
      skelCtx.globalAlpha = a;
      drawSet(skelBuf[part], HandLandmarker.HAND_CONNECTIONS || HAND_CONNECTIONS_FALLBACK, '#ffe93d', 1.6);
      if (logRec) { logRec[part] = +a.toFixed(2); logRec[side === 'left' ? 'jitHandL' : 'jitHandR'] = skelJitter(part, skelBuf[part]); }
    } else if (logRec) skelJitter(part, null);
  }
  const fa = alphaStep('face');
  if (fa > 0.02 && skelBuf.face) {
    skelCtx.globalAlpha = fa;
    skelCtx.strokeStyle = '#8dff2e'; skelCtx.fillStyle = '#ffe93d'; skelCtx.lineWidth = 1.2;
    skelCtx.beginPath();
    FACE_OVAL_IDX.forEach((idx, i) => {
      const p = skelBuf.face[idx]; if (!p) return;
      if (i === 0) skelCtx.moveTo(X(p), Y(p)); else skelCtx.lineTo(X(p), Y(p));
    });
    skelCtx.closePath(); skelCtx.stroke();
    skelCtx.beginPath();
    for (const idx of [1, 33, 263, 61, 291, 159, 386, 145, 374]) {
      const p = skelBuf.face[idx]; if (!p) continue;
      skelCtx.moveTo(X(p) + 1.4, Y(p)); skelCtx.arc(X(p), Y(p), 1.4, 0, 6.2832);
    }
    skelCtx.fill();
    if (logRec) { logRec.face = +fa.toFixed(2); logRec.jitFace = skelJitter('face', skelBuf.face); }
  } else if (logRec) skelJitter('face', null);
  skelCtx.globalAlpha = 1;
  if (logRec && nowMs - _skelLogAt > 100) {
    _skelLogAt = nowMs;
    const L = window.__MIRROR.skelLog;
    L.push(logRec); if (L.length > 3000) L.splice(0, L.length - 3000);
  }
}

/* Inference runs in its OWN loop (round 2), not inside the render rAF:
   a slow landmarker can no longer stall rendering OR delay the other
   models behind the frame clock, and steps run back-to-back at the
   device's real inference rate. (Google's recommended end-state is web
   workers — research §1.2 — flagged as the structural next step, not
   this round.) */
const sleepMs = (ms) => new Promise((r) => setTimeout(r, ms));
async function stepLoop() {
  for (;;) {
    if (running && poseLandmarker && sourceVideo && sourceVideo.readyState >= 2 && !sourceVideo.paused) {
      const nowMs = performance.now();
      if (!runStartedAt) runStartedAt = nowMs;
      window.__MIRROR.runSeconds = (nowMs - runStartedAt) / 1000;
      if (drawFlippedFrame()) {
        const model = nextModel();
        const stepT0 = performance.now();
        const ts = Math.max(performance.now(), lastTs + 1);
        lastTs = ts;
        if (model === 'pose') runPoseStep(ts);
        else if (model === 'face') runFaceStep(ts);
        else runHandStep(ts);
        const stepMs = performance.now() - stepT0;
        stepCostEMA = stepCostEMA * 0.95 + stepMs * 0.05;
        if (++stepsSinceEval >= 24) { // faster level evaluation than round 1's 90 steps
          stepsSinceEval = 0;
          if (stepCostEMA > 26 && schedLevel < 2) schedLevel++;
          else if (stepCostEMA < 13 && schedLevel > 0) schedLevel--;
        }
        inferTimes.push(performance.now());
        while (inferTimes.length && inferTimes[0] < performance.now() - 1500) inferTimes.shift();
        /* ALWAYS yield to the event loop between steps — an inference
           loop that never awaits would starve timers, rAF and the video
           element itself and freeze the whole page. */
        await sleepMs(stepMs < 4 ? 2 : 0);
        continue;
      }
    }
    await sleepMs(120);
  }
}
function updateBadges() {
  const nowMs = performance.now();
  /* Badges read the PRESENCE state (round 2), not the raw per-step
     verdict — a single empty step no longer flips a badge off, which
     was the visible flicker in Baqer's recording. A badge turns off
     only when the part is truly declared lost (sustained absence). */
  const bodyOn = partPresent('pose', nowMs), faceOn = partPresent('face', nowMs);
  const handROn = partPresent('handR', nowMs), handLOn = partPresent('handL', nowMs);
  setBadge(badgeBody, bodyOn ? 'الجسم: يُتتبَّع ✔' : 'الجسم: غير ظاهر', bodyOn);
  setBadge(badgeFace, faceOn ? 'الوجه: يُتتبَّع ✔' : 'الوجه: غير ظاهر', faceOn);
  setBadge(badgeHandR, handROn ? 'اليد اليمنى: تُتتبَّع ✔' : 'اليد اليمنى: غير ظاهرة', handROn);
  setBadge(badgeHandL, handLOn ? 'اليد اليسرى: تُتتبَّع ✔' : 'اليد اليسرى: غير ظاهرة', handLOn);
  const dlg = window.__MIRROR.delegate ? ` · ${window.__MIRROR.delegate}` : '';
  setBadge(badgeFps, `عرض ${rateOf(renderTimes, nowMs)} · تتبع ${rateOf(inferTimes, nowMs)} إطار/ث${dlg}`, null);
  setStatus((bodyOn || faceOn) ? 'الشخصية تقلّدك الآن 🪞' : 'الكاميرا شغّالة — قرّب بوجهك وجسمك للكاميرا');
}

function tick() {
  requestAnimationFrame(tick);
  const dt = Math.min(clock.getDelta(), 0.05);
  const rig = currentRig;
  const nowMs = performance.now();
  /* Calibration completes after ~2.2s of held T-pose with at least 3
     pose solves averaged (30s hard cap so the UI can never hang). */
  if (calib.active && nowMs - calib.startedAt > 2200 && (calib.poseSolves >= 3 || nowMs - calib.startedAt > 30000)) {
    finalizeCalibration();
  }
  window.__MIRROR.renderFrames++;
  renderTimes.push(nowMs);
  while (renderTimes.length && renderTimes[0] < nowMs - 1500) renderTimes.shift();

  if (running && sourceVideo && sourceVideo.readyState >= 2 && !sourceVideo.paused) {
    if (rig) updateStaleness(rig, nowMs);
    if (nowMs - lastBadgeUpdate > 400) { lastBadgeUpdate = nowMs; updateBadges(); }
    if (IS_TEST && nowMs - lastSamplePush > 400) {
      lastSamplePush = nowMs;
      buildSample();
      if (latestSample) window.__MIRROR.samples.push(latestSample);
    }
  } else if (rig && !running) {
    // Not started (or stopped by the user): hold the fixed rest pose. The
    // ONLY idle motion is the eye auto-blink, and only when a blink morph
    // actually exists. NOTE: when running but a frame is temporarily
    // unavailable (camera hiccup, loop seek), we do NOTHING this tick —
    // targets hold; snapping to rest on a stall was a real cause of the
    // character "moving on its own".
    restTargets(rig);
    if (performance.now() > nextBlink) { autoBlinkAt = performance.now(); nextBlink = performance.now() + 1800 + Math.random() * 2600; }
    const bl = performance.now() - autoBlinkAt;
    const blinkVal = bl < 220 ? Math.sin((bl / 220) * Math.PI) : 0;
    if (rig.hasExpression('blink')) rig.setExprTarget('blink', blinkVal, 0.03);
    if (rig.hasExpression('blinkLeft')) { rig.setExprTarget('blinkLeft', blinkVal, 0.03); rig.setExprTarget('blinkRight', blinkVal, 0.03); }
    if (rig.hasExpression('eyeBlinkLeft')) { rig.setExprTarget('eyeBlinkLeft', blinkVal, 0.03); rig.setExprTarget('eyeBlinkRight', blinkVal, 0.03); }
  }

  if (rig) { applyTargets(rig, dt); rig.update(dt); }
  renderer.render(scene, camera);
  drawSkeleton();
}

/* ============================================================
   START / SOURCES / UI
   ============================================================ */
async function startWithCamera() {
  setProgress('جارٍ تحميل نماذج التتبع (مرة واحدة)…');
  await initTracking();
  setProgress('جارٍ فتح الكاميرا…');
  /* Ask for what the phone camera actually offers first (Baqer's POCO
     shoots 1080p60 — do NOT cap him at 720p/30), then fall back down. */
  const attempts = [
    { video: { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 60 }, facingMode: 'user' }, audio: false },
    { video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 }, facingMode: 'user' }, audio: false },
    { video: { facingMode: 'user' }, audio: false },
  ];
  let stream = null, lastErr = null;
  for (const c of attempts) {
    try { stream = await navigator.mediaDevices.getUserMedia(c); break; }
    catch (e) { lastErr = e; }
  }
  if (!stream) throw lastErr || new Error('getUserMedia failed');
  const track = stream.getVideoTracks()[0];
  if (track?.getSettings) {
    const s = track.getSettings();
    window.__MIRROR.capture = { width: s.width, height: s.height, frameRate: s.frameRate };
  }
  pipVideo.srcObject = stream;
  await pipVideo.play();
  sourceVideo = pipVideo;
  pipWrap.hidden = false;
  if (window.__MIRROR.capture) {
    const c = window.__MIRROR.capture;
    setProgress(`الكاميرا: ${c.width}×${c.height} @ ${c.frameRate || '?'} إطار/ث`);
  }
  beginRunning();
}

async function startWithVideoFile(url) {
  setProgress('جارٍ تحميل نماذج التتبع…');
  await initTracking();
  const v = document.createElement('video');
  v.src = url; v.loop = true; v.muted = true; v.playsInline = true; v.crossOrigin = 'anonymous';
  await v.play();
  pipVideo.srcObject = null; pipVideo.src = url; pipVideo.loop = true; pipVideo.muted = true;
  pipVideo.play().catch(() => {});
  sourceVideo = v;
  pipWrap.hidden = false;
  beginRunning();
}

function beginRunning() {
  running = true;
  window.__MIRROR.state = 'running';
  window.__MIRROR.ready = true;
  overlay.classList.add('hidden');
  setStatus('الكاميرا شغّالة — قرّب بوجهك وجسمك للكاميرا');
}

$('btnStart').addEventListener('click', async () => {
  $('btnStart').disabled = true;
  try { await startWithCamera(); }
  catch (e) {
    console.error(e);
    window.__MIRROR.errors.push('start: ' + String(e));
    setProgress('⚠️ ما قدرنا نفتح الكاميرا أو نحمّل النماذج.\nتأكد من إذن الكاميرا ومن اتصال الإنترنت (أول مرة فقط).');
    $('btnStart').disabled = false;
  }
});

const fileInput = $('fileChar');
async function pickCharacter(file) {
  try { await loadCharacterFile(file); }
  catch (e) {
    console.error(e);
    if (e && e.code) setStatus(e.message); // specific cause (ZIP library / corrupt zip) beats the generic text
    else setStatus('⚠️ ما قدرنا نقرا هالملف — تأكد إنه VRM أو GLB أو FBX أو ZIP صالح');
  }
}
fileInput.addEventListener('change', () => { if (fileInput.files[0]) pickCharacter(fileInput.files[0]); fileInput.value = ''; });
$('btnLoadChar').addEventListener('click', () => fileInput.click());
$('btnLoadChar2').addEventListener('click', () => fileInput.click());
$('btnTogglePip').addEventListener('click', () => { pipWrap.hidden = !pipWrap.hidden; });
$('btnSkel').addEventListener('click', () => {
  skelOn = !skelOn;
  window.__MIRROR.skelOn = skelOn;
  $('btnSkel').textContent = skelOn ? '🦴 الهيكل: يعمل' : '🦴 الهيكل: مطفي';
});
$('btnCalib').addEventListener('click', () => startCalibration());
pipWrap.addEventListener('click', () => { pipWrap.classList.toggle('big'); });
$('btnResetPose').addEventListener('click', () => {
  if (!currentRig) return;
  for (const [name, node] of currentRig.bones) node.quaternion.identity();
  for (const [name, pos] of currentRig.restPos) currentRig.bones.get(name)?.position.copy(pos);
  for (const name of [...currentRig.exprCurrent.keys()]) currentRig.setExpressionRaw(name, 0);
  currentRig.exprCurrent.clear();
  currentRig.exprTargets.clear();
  currentRig.targets.clear();
  currentRig.heldEulers.clear();
  currentRig.filters.reset();
  faceFilters.reset();
  channelHold.clear();
  restTargets(currentRig);
});

/* test hooks for the loader harness (same spirit as __MIRROR above) */
if (IS_TEST) {
  window.__MIRROR.loadCharacterFile = loadCharacterFile;
  window.__MIRROR.extractFromZip = extractFromZip;
  /* Fix-round-3: deterministic solve injection — feed applyPose /
     applyHands synthetic Kalidokit-shaped results so calibration,
     gain staging and step response can be measured without depending
     on sandbox inference cadence. Gates are forced open; the real
     pipeline's stillness gates keep it from fighting back on the
     frozen clip these tests run against. */
  const ALL_GATES = { torso: true, leftArm: true, rightArm: true, leftLeg: true, rightLeg: true };
  window.__MIRROR.debugPose = (rp) => { if (currentRig && rp) applyPose(currentRig, rp, ALL_GATES, null); };
  window.__MIRROR.startCalibration = startCalibration;
  window.__MIRROR.debugHands = (rh, side) => { if (currentRig && rh) applyHands(currentRig, rh, side, null); };
  window.__MIRROR.getTarget = (bone) => {
    const t = currentRig?.targets.get(bone);
    return t ? [+t.q.x.toFixed(3), +t.q.y.toFixed(3), +t.q.z.toFixed(3), +t.q.w.toFixed(3)] : null;
  };
  window.__MIRROR.getBoneEuler = (bone) => {
    const b = currentRig?.getBone(bone);
    if (!b) return null;
    const e = new THREE.Euler().setFromQuaternion(b.quaternion, 'XYZ');
    return [+e.x.toFixed(3), +e.y.toFixed(3), +e.z.toFixed(3)];
  };
}

/* boot: default character + render loop; test mode auto-starts */
(async () => {
  try { await loadCharacter(DEFAULT_CHARACTER, 'alicia'); }
  catch (e) { console.error('default character failed', e); window.__MIRROR.errors.push('char: ' + String(e)); }
  tick();
  stepLoop();
  if (IS_TEST) {
    window.__MIRROR.state = 'test-init';
    try {
      if (TEST.get('video')) await startWithVideoFile(TEST.get('video'));
      else await startWithCamera();
      window.__MIRROR.state = 'running';
    } catch (e) { window.__MIRROR.errors.push('test-start: ' + String(e)); window.__MIRROR.state = 'test-failed'; }
  } else {
    setStatus('الشخصية جاهزة — اضغط «ابدأ» لفتح الكاميرا');
  }
})();
