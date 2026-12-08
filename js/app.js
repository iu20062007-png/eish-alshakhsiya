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
  flipByBone: {},   // fix-round-4 instrumentation: flip rejections per bone
  poseDiag: [],     // fix-round-4 instrumentation: per-pose-step gates/still/reject/vis
  initLog: [],      // fix-round-4 (P0): timestamped init steps — no silent stall is invisible again
  diagSteps: [],    // fix-round-5: the SAME steps, rendered live on the start screen
  humanGate: null,  // fix-round-5: real-human gate state + event log
  compatMode: false,
  inferMaxW: 640,   // fix-round-4: current adaptive inference long-side cap
  calibLog: [],     // fix-round-4 instrumentation: calibration state-machine events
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
      /* ROUND 6: a thumb has exactly 3 joints in every rig, but
         the segment NAMES differ by toolchain — VRM calls them
         Metacarpal/Proximal/Distal (no Intermediate), Mixamo-
         style GLBs use Proximal/Intermediate/Distal. Counting
         against one fixed chain marked every rig of the other
         family "incomplete" (a false warning Baqer saw on his
         fully-rigged VRM, and the mirror-image false warning on
         GLBs). The thumb is complete with ANY 3 of the 4 names. */
      if (f === 'Thumb') {
        let segs = 0;
        for (const s of ['Metacarpal', 'Proximal', 'Intermediate', 'Distal']) if (rig.bones.has(side + f + s)) segs++;
        bones += segs;
        if (segs >= 3) complete++;
        continue;
      }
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
  calib.offsets.clear(); calib.done = false; calib.active = false; calib.phase = 'idle';
  calibPublish(); calibUiSync();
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
    /* ROUND 6 — the VRM 1.0 euler frame flip (complaint 1, the
       "inversion"): a VRM 1.0 rig's normalized-bone frames are
       the 0.x frames conjugated by a half-turn about Y, so the
       same solved euler swings limbs the wrong way on 1.0 models
       — Baqer's arms rose when the character's fell exactly
       because his model is 1.0. Measured axis by axis on his
       Draconia (1.0) against Alicia (0.x), identical injections:
       upper-arm Z acts NEGATED (down-solve points UP), upper-arm
       Y acts IDENTICAL, spine X acts NEGATED, and the head on
       real face stills reads exactly (-x, ~y, -z) of the 0.x
       reading — the signature of a Y half-turn conjugation,
       (x, y, z) -> (-x, y, -z), NOT a full negation. The flip is
       applied centrally where eulers become targets
       (setTargetRotation / setRestTarget), so pose, hands, face,
       the head fallback and the rest pose all inherit it, and
       calibration (solve-space) is untouched. GLB/FBX rigs and
       0.x VRMs keep the identity — the behaviour rounds 1-5 tuned. */
    rig.eulerFlip = (vrm.meta && String(vrm.meta.metaVersion) === '1') ? { x: -1, y: 1, z: -1 } : null;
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
const _off = new THREE.Vector3(), _pq = new THREE.Quaternion(); // round 7: root-offset frame conversion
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
  /* ROUND 6: VRM 1.0 rigs take solved eulers through the Y
     half-turn flip (see installGltf) — applied HERE, before the
     filters, so held/cap comparisons stay in one rig space. */
  const ef = rig.eulerFlip;
  let nx = fx.push((rotation.x || 0) * dampener * (ef ? ef.x : 1), t);
  let ny = fy.push((rotation.y || 0) * dampener * (ef ? ef.y : 1), t);
  let nz = fz.push((rotation.z || 0) * dampener * (ef ? ef.z : 1), t);
  if (IS_TEST) {
    if (!window.__MIRROR.lastFiltered) window.__MIRROR.lastFiltered = {};
    window.__MIRROR.lastFiltered[boneName] = [+nx.toFixed(3), +ny.toFixed(3), +nz.toFixed(3)];
  }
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
       than 0.04 rad per solve, so responsiveness is unaffected.
       SPINE STAGE (2026-12-07): the three vertebrae get 0.06 — the
       torso channels are already double-smoothed (torso EMA +
       this filter bank + the position-stillness hold), and the
       chest's legitimate per-joint share lands at 0.131 rad after
       its 0.25 dampener, only ~1.1x the generic 0.12 radius: the
       spine suite's sidebend case measured the chest roll landing
       BISTABLY (0.110–0.145 rad in 5 of 8 rig/direction runs,
       0.000–0.007 in the other 3 — the filtered value settled a
       hair under the radius and the write never landed). 0.06
       restores a ~2x margin while staying well above the smoothed
       solve's jitter floor; the noise case's landed-yaw bound
       guards the change on real data. */
    const radius = isFinger ? 0.04 : (boneName === 'head' || boneName === 'neck') ? 0.01
      : (boneName === 'spine' || boneName === 'chest' || boneName === 'upperChest') ? 0.06 : 0.12;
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
  /* Calibration capture reads the RAW solve (before offsets) and
     only during the validated capture phase (round 4). */
  if (calib.phase === 'capture') {
    calibAccum('hips', rp.Hips?.rotation); calibAccum('spine', rp.Spine); calibAccum('chest', rp.Chest);
    for (const [kName, bone] of POSE_BONE_MAP) calibAccum(bone, rp[kName]);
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
    if (limb) {
      /* Round 4 split gates: upper/lower arm bones answer to the CORE
         gate (shoulder+elbow visibility); the hand bone and the legs
         answer to the full limb gate. */
      const coreKey = limb + 'Core';
      const useCore = /(UpperArm|LowerArm)$/.test(bone) && (coreKey in gates);
      if (!(useCore ? gates[coreKey] : gates[limb])) continue;
    }
    if (reject && reject.has(bone)) continue; // 180° flip solve — dropped, previous target kept
    setTargetRotation(rig, bone, calRot(bone, rp[kName]), 1, 0.055);
  }
  /* ROUND 7 (full-rig binding pass, Draconia audit) — coupled
     drives for the humanoid bones Kalidokit 1.1.5 never solves.
     Measured solver output (Node, synthetic person): Pose.solve
     returns ONLY the 12 POSE_BONE_MAP keys + Hips + Spine — no
     Chest (the app injects it from torso geometry in
     processPoseFrame), no shoulders, no feet, no toes, no
     upperChest. Those bones exist in the rig (Draconia carries
     all of them) but no path ever wrote them, so they sat at
     bind pose forever. Each is now driven as a fixed share of
     its parent joint's solve — the standard retarget coupling
     for solver-less joints, inheriting the parent joint's gate,
     flip rejection and calibration:
       shoulders   <- upperArm x 0.22 (clavicle follows arm lift)
       upperChest  <- chest    per-axis shares (SPINE STAGE:
                     {x 0.45, y 0.139, z 0.267} — the vertebra
                     distribution documented in processPoseFrame;
                     pitch keeps round 7's 0.45, yaw/roll take
                     their own anatomical shares of rp.Chest)
       feet        <- lowerLeg x 0.65 (the ankle rides the shin)
       toes        <- lowerLeg x 0.60 (~ the derived foot value;
                     an earlier 0.325 share fell under
                     setTargetRotation's 0.12 rad hold radius on
                     real leg swings and the toes never moved at
                     all — measured by the coverage suite)
     Shares are deliberately partial: the coupled bone follows
     its parent without ever equalling it, which is how these
     joints behave (ankle and clavicle both counter-rotate
     against their parent in natural motion). A share may be a
     single number (all axes) or a per-axis {x, y, z}. */
  const couple = (bone, src, share, gateOk) => {
    if (!src || !gateOk || !rig.bones.has(bone)) return;
    if (reject && reject.has(bone)) return;
    const sh = typeof share === 'number' ? { x: share, y: share, z: share } : share;
    setTargetRotation(rig, bone, calRot(bone, {
      x: (src.x || 0) * sh.x, y: (src.y || 0) * sh.y, z: (src.z || 0) * sh.z,
    }), 1, 0.055);
  };
  for (const side of ['left', 'right']) {
    const S = side === 'left' ? 'Left' : 'Right';
    const armGate = (side + 'ArmCore') in gates ? gates[side + 'ArmCore'] : gates.torso;
    couple(side + 'Shoulder', rp[S + 'UpperArm'], 0.22, armGate);
    const shin = rp[S + 'LowerLeg'];
    couple(side + 'Foot', shin, 0.65, gates[side + 'Leg']);
    couple(side + 'Toes', shin, 0.6, gates[side + 'Leg']);
  }
  couple('upperChest', rp.Chest, { x: 0.45, y: 0.139, z: 0.267 }, gates.torso);
}

/* Finger curl gain (research §4.3): Kalidokit under-reads flexion and
   clamps finger z, so proximal/intermediate z is scaled up at the wrap
   level (the vendored solver is never edited). */
const FINGER_GAIN = { Proximal: 1.3, Intermediate: 1.3, Distal: 1.15, Metacarpal: 1.15 };
function applyHands(rig, riggedHand, sidePrefix, rejectFingers = null) {
  if (!riggedHand) return;
  writeSource = 'hands'; writePart = sidePrefix === 'left' ? 'handL' : 'handR';
  /* Calibration capture reads the RAW solve (before offsets/gains),
     only during the validated capture phase (round 4). */
  if (calib.phase === 'capture') {
    for (const key of Object.keys(riggedHand)) {
      calibAccum(key.charAt(0).toLowerCase() + key.slice(1), riggedHand[key]);
    }
  }
  const capSide = sidePrefix === 'left' ? 'Left' : 'Right';
  const writeFinger = (bone, srcRot) => {
    const seg = /Proximal|Intermediate|Distal|Metacarpal/.exec(bone)?.[0];
    if (rejectFingers && seg && rejectFingers.has(bone.replace(/(Proximal|Intermediate|Distal|Metacarpal)$/, ''))) return;
    let rot = calRot(bone, srcRot);
    const gain = seg ? FINGER_GAIN[seg] : 1;
    if (gain !== 1 && rot) rot = { x: rot.x || 0, y: rot.y || 0, z: (rot.z || 0) * gain };
    setTargetRotation(rig, bone, rot, 1, 0.05);
  };
  /* THUMB CHAIN MAPPING (round 6, completed in the hands stage
     2026-12-08). Kalidokit's three thumb rotations are the joint
     angles at hand landmarks 1 (base/CMC), 2 (MCP) and 3 (IP),
     keyed Proximal/Intermediate/Distal. Rig thumb chains vary:
       VRM 1.0:  Metacarpal / Proximal / Distal (3 distinct nodes)
       Mixamo:   Proximal / Intermediate / Distal (3 distinct)
       Alicia (VRM 0.x via three-vrm): FOUR names over THREE
         distinct nodes — Metacarpal is the base joint, Proximal
         and Intermediate ALIAS the same middle node, Distal the
         tip (measured: identical world positions for the two
         middle names).
     Round 6 name-mapped with one conditional remap
     (Intermediate->Metacarpal when no Intermediate bone exists),
     which left two measured defects: on Draconia it SWAPPED the
     base and middle angles (CMC got the MCP angle and vice
     versa — both joints moved, so coverage passed, but the
     distribution was wrong), and on Alicia the base joint was
     orphaned entirely (the remap never fires when an
     Intermediate NAME exists, even aliased: metacarpal delta
     measured 0.000 through a full fist) while the middle node
     received two different joint angles on alternating pushes.
     The mapping is now POSITIONAL: Kalidokit's three rotations
     drive the rig's DISTINCT thumb nodes in chain order
     (base -> tip). A rig with all four segments distinct keeps
     name mapping for the three named joints and gets its
     Metacarpal as a 0.85 couple of the base rotation; a chain
     shorter than three distinct nodes keeps the round-6
     behaviour (name mapping + the conditional remap). */
  const thumbKeys = ['ThumbProximal', 'ThumbIntermediate', 'ThumbDistal']
    .map((k) => capSide + k).filter((k) => riggedHand[k]);
  const chainNames = ['ThumbMetacarpal', 'ThumbProximal', 'ThumbIntermediate', 'ThumbDistal']
    .map((s) => sidePrefix + s).filter((n) => rig.bones.has(n));
  const chain = [];
  for (const n of chainNames) if (!chain.some((m) => rig.getBone(m) === rig.getBone(n))) chain.push(n);
  let thumbPositional = false;
  if (thumbKeys.length === 3 && chain.length === 3) {
    thumbPositional = true;
    for (let i = 0; i < 3; i++) writeFinger(chain[i], riggedHand[thumbKeys[i]]);
  } else if (thumbKeys.length === 3 && chain.length === 4) {
    thumbPositional = true;
    writeFinger(chain[1], riggedHand[thumbKeys[0]]);
    writeFinger(chain[2], riggedHand[thumbKeys[1]]);
    writeFinger(chain[3], riggedHand[thumbKeys[2]]);
    const base = riggedHand[thumbKeys[0]];
    if (base) writeFinger(chain[0], { x: (base.x || 0) * 0.85, y: (base.y || 0) * 0.85, z: (base.z || 0) * 0.85 });
  }
  for (const key of Object.keys(riggedHand)) {
    // Kalidokit keys look like "RightIndexProximal" — map to VRM "rightIndexProximal"
    let bone = key.charAt(0).toLowerCase() + key.slice(1);
    if (thumbPositional && bone.startsWith(sidePrefix + 'Thumb')) continue;
    if (!thumbPositional
        && bone.endsWith('ThumbIntermediate')
        && !rig.bones.has(bone)
        && rig.bones.has(bone.replace(/ThumbIntermediate$/, 'ThumbMetacarpal'))) {
      bone = bone.replace(/ThumbIntermediate$/, 'ThumbMetacarpal');
    }
    if (!bone.startsWith(sidePrefix)) continue;
    writeFinger(bone, riggedHand[key]);
  }
}

/* Face channels -> rig expressions.
   Canonical channels are computed from MediaPipe blendshapes + Kalidokit face. */
const clamp01 = (v) => Math.max(0, Math.min(1, v || 0));
/* Every expression name this app can drive (both rig flavours) — used to
   ease the whole face back to neutral when tracking loses the face. */
const ALL_EXPRESSIONS = ['blink', 'blinkLeft', 'blinkRight', 'aa', 'ih', 'ee', 'oh', 'ou',
  'happy', 'angry', 'sad', 'surprised', 'relaxed',
  'lookUp', 'lookDown', 'lookLeft', 'lookRight',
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
    /* ROUND 7 (binding pass) — gaze on eye-boneless rigs: a VRM
       whose humanoid has no eye bones gives vrm.lookAt nothing
       to rotate (Draconia declares lookAt type 'bone' and has
       no eye bones, so the pupil channel was silently inert on
       it). On such rigs the pupil drives the look* EXPRESSIONS
       instead — the model's only gaze channel. Rigs WITH eye
       bones keep the lookAt path below untouched. Pupil
       convention (same as the lookPos mapping): x > 0 looks
       right, y > 0 looks down; set() clamps to [0,1]. */
    if (!rig.bones.has('leftEye') && !rig.bones.has('rightEye') && c.pupil) {
      set('lookRight', c.pupil.x, 0.09); set('lookLeft', -c.pupil.x, 0.09);
      set('lookDown', c.pupil.y, 0.09); set('lookUp', -c.pupil.y, 0.09);
    }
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
  const ef = rig.eulerFlip; // ROUND 6: rest lives in the same flipped frame on VRM 1.0
  _e.set(r ? r[0] * (ef ? ef.x : 1) : 0, r ? r[1] * (ef ? ef.y : 1) : 0, r ? r[2] * (ef ? ef.z : 1) : 0);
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

/* ============================================================
   ROUND 4 (P0) — INIT CAN NEVER HANG.
   Baqer's round-3 build sat on «جارٍ التحضير…» forever on his phone:
   MediaPipe's createFromOptions / forVisionTasks promises can simply
   NEVER SETTLE on some WebView/GPU-driver combinations, and the old
   init awaited them bare — no timeout anywhere — so one stuck model
   stalled the whole app silently, with the start screen still showing
   "preparing". Every step below is timeout-guarded; readiness is
   gated on POSE ONLY; pose LITE is the first-load default again (it
   starts fast and carried v1–v4); FULL is attempted afterwards as a
   background upgrade that can never block or break the running lite;
   face and hands attach in the background whenever they arrive. If
   pose cannot be created on either delegate, initTracking THROWS and
   the start screen shows a clear Arabic error with a retry button.
   ============================================================ */
const INIT_TMO = { wasm: 20000, pose: 15000, aux: 20000, full: 25000 };
if (IS_TEST) {
  const s = parseFloat(TEST.get('tmoScale') || '1');
  if (s > 0 && s !== 1) for (const k of Object.keys(INIT_TMO)) INIT_TMO[k] = Math.max(200, Math.round(INIT_TMO[k] * s));
}
function initLog(step, t0, ok, info) {
  const e = { step, ms: Math.round(performance.now() - t0), ok: !!ok };
  if (info) e.info = String(info).slice(0, 160);
  window.__MIRROR.initLog.push(e);
}
function withTimeout(promise, ms, label) {
  return Promise.race([
    promise,
    new Promise((_, reject) => setTimeout(() => reject(new Error('timeout:' + label + '>' + ms + 'ms')), ms)),
  ]);
}

/* ============================================================
   FIX ROUND 5 — VISIBLE STARTUP DIAGNOSTICS.
   Rounds 1–4 all passed this sandbox and then failed on Baqer's
   phone in ways the sandbox never reproduced, while the start
   screen said only «جارٍ التحضير…». Now every startup step is
   listed LIVE on the start screen (Arabic, under «ابدأ»): the
   step appears when it starts and settles with ✓/✗ + elapsed
   ms. A step that outlives its budget stays on screen flagged
   ⏳ and the «وضع التوافق» / «إعادة المحاولة» buttons appear —
   the list itself is the bug report, no more guessing. Steps
   are mirrored into __MIRROR.diagSteps for tests. Covered:
   module load, environment (WebGL2 + user agent), WASM fileset,
   pose-lite create, camera permission, camera stream start,
   first pose solve. The START flow is instrumented too, not
   only init: the camera steps live in startWithCamera.
   ============================================================ */
const DIAG_BUDGETS = { module: 30000, env: 5000, wasm: 23000, pose: 18000, camera: 17000, stream: 13000, firstpose: 20000 };
const diagSteps = window.__MIRROR.diagSteps;
function diagRender() {
  const ul = $('diagList');
  if (!ul) return;
  ul.innerHTML = '';
  for (const s of diagSteps) {
    const li = document.createElement('li');
    li.className = 'diag-' + s.state;
    const mark = s.state === 'ok' ? '✓' : s.state === 'fail' ? '✗' : s.state === 'info' ? '•' : '⏳';
    li.textContent = mark + ' ' + s.label
      + (s.ms != null ? ' — ' + Math.round(s.ms) + 'ms' : '')
      + (s.info ? ' (' + s.info + ')' : '');
    ul.appendChild(li);
  }
}
function diagStart(id, label) {
  let s = diagSteps.find((x) => x.id === id);
  if (!s) { s = { id, label, state: 'run', ms: null, info: '', t0: performance.now() }; diagSteps.push(s); }
  else { s.state = 'run'; s.ms = null; s.info = ''; s.t0 = performance.now(); }
  diagRender();
  return s;
}
function diagSettle(id, ok, info) {
  const s = diagSteps.find((x) => x.id === id);
  if (!s) return;
  s.state = ok ? 'ok' : 'fail';
  s.ms = performance.now() - s.t0;
  if (info) s.info = String(info).slice(0, 90);
  diagRender();
}
function diagNote(id, label, info) {
  let s = diagSteps.find((x) => x.id === id);
  if (!s) { s = { id, label, state: 'info', ms: 0, info: '', t0: performance.now() }; diagSteps.push(s); }
  if (info) s.info = String(info).slice(0, 150);
  diagRender();
}
/* Watchdog: a step still running past its budget is flagged
   'stuck' on screen and the escape buttons are revealed. */
let diagWatchTimer = null;
function diagWatch(onStuck) {
  if (diagWatchTimer) clearInterval(diagWatchTimer);
  diagWatchTimer = setInterval(() => {
    const now = performance.now();
    let stuck = null;
    for (const s of diagSteps) {
      if (s.state === 'run' && now - s.t0 > (DIAG_BUDGETS[s.id] || 20000)) { s.state = 'stuck'; stuck = s; }
    }
    if (stuck) { diagRender(); if (onStuck) onStuck(stuck); }
  }, 500);
}
function diagFirstPoseDone() {
  const s = diagSteps.find((x) => x.id === 'firstpose');
  if (s && s.state === 'run') diagSettle('firstpose', true);
}
/* Compatibility mode (وضع التوافق): CPU delegate only, pose
   LITE only, face/hands never attach, simplest camera request.
   The escape hatch when a phone's GPU path stalls. */
let compatMode = false;
/* Round 2 (MOCAP-RESEARCH §2.1): explicit confidences — detection stays
   0.5, presence/tracking 0.4 (that pair decides how long an already-
   found person is held onto; the 0.5 defaults silently gave up). */
const POSE_OPTS = { numPoses: 1, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.4, minTrackingConfidence: 0.4 };
const FACE_OPTS = { numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true, minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.4, minTrackingConfidence: 0.4 };
const HAND_OPTS = { numHands: 2, minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.4, minTrackingConfidence: 0.4 };
const mkLandmarker = (vision, delegate, Cls, url, extra) => Cls.createFromOptions(vision, {
  baseOptions: { modelAssetPath: url, delegate },
  runningMode: 'VIDEO', ...extra,
});

/* Background: face + hands attach when they arrive (a failure leaves
   that channel off — the step loop skips missing landmarkers), then
   the FULL pose upgrade is attempted. Nothing here is awaited by the
   startup path and nothing here can reject into it. */
async function attachAuxLandmarkers(vision, delegate) {
  const jobs = [
    ['face', FaceLandmarker, MODEL_URLS.face, FACE_OPTS, (inst) => { faceLandmarker = inst; }],
    ['hands', HandLandmarker, MODEL_URLS.hand, HAND_OPTS, (inst) => { handLandmarker = inst; }],
  ];
  /* Sequential, with one retry on the OTHER delegate: parallel
     creates contend for the same weak CPU/GPU and can push each
     other past the timeout (observed in the sandbox: both aux
     creates timing out together), and a delegate-specific stall
     should not cost a whole channel. A channel that still fails
     stays off and is recorded in initLog ONLY — an expected
     degradation is not an app error. */
  for (const [name, Cls, url, opts, assign] of jobs) {
    for (const dg of [delegate, delegate === 'GPU' ? 'CPU' : 'GPU']) {
      const t0 = performance.now();
      try {
        assign(await withTimeout(mkLandmarker(vision, dg, Cls, url, opts), INIT_TMO.aux, name + '-' + dg));
        initLog(name + '-' + dg, t0, true);
        break;
      } catch (e) { initLog(name + '-' + dg, t0, false, e); }
    }
  }
  const t0 = performance.now();
  try {
    const full = await withTimeout(mkLandmarker(vision, delegate, PoseLandmarker, MODEL_URLS.poseFull, POSE_OPTS), INIT_TMO.full, 'pose-full-' + delegate);
    poseLandmarker = full; // atomic swap between steps; lite steps in flight finish on the old instance
    window.__MIRROR.poseModel = 'full';
    initLog('pose-full-upgrade-' + delegate, t0, true);
  } catch (e) {
    initLog('pose-full-upgrade-' + delegate, t0, false, e); // lite keeps running — by design
  }
}

async function initTracking() {
  let webgl2 = false;
  try { webgl2 = !!document.createElement('canvas').getContext('webgl2'); } catch (e) { /* no webgl2 */ }
  window.__MIRROR.delegateInfo = { requested: compatMode ? 'CPU-compat' : 'GPU', webgl2 };
  diagNote('env', 'بيئة التشغيل', `WebGL2: ${webgl2 ? 'متاح' : 'غير متاح'} · ${navigator.userAgent}`);
  /* Retry after a partial success: pose already exists — the
     diag steps settle instantly instead of re-creating. */
  if (poseLandmarker) { diagSettle('wasm', true, 'جاهز من المحاولة السابقة'); diagSettle('pose', true, 'جاهز'); return; }
  diagStart('wasm', 'تحميل محرك التتبع (WASM)');
  diagStart('pose', 'إنشاء نموذج الجسم');
  let lastErr = null, wasmOk = false;
  for (const delegate of (compatMode ? ['CPU'] : ['GPU', 'CPU'])) {
    let vision = null;
    const tW = performance.now();
    try {
      vision = await withTimeout(FilesetResolver.forVisionTasks(MP_WASM), INIT_TMO.wasm, 'wasm-' + delegate);
      initLog('wasm-' + delegate, tW, true);
      wasmOk = true;
    } catch (e) { initLog('wasm-' + delegate, tW, false, e); lastErr = e; continue; }
    const tP = performance.now();
    try {
      poseLandmarker = await withTimeout(mkLandmarker(vision, delegate, PoseLandmarker, MODEL_URLS.pose, POSE_OPTS), INIT_TMO.pose, 'pose-lite-' + delegate);
      initLog('pose-lite-' + delegate, tP, true);
    } catch (e) {
      initLog('pose-lite-' + delegate, tP, false, e);
      lastErr = e; poseLandmarker = null;
      if (!compatMode) window.__MIRROR.delegateInfo.requested = 'CPU-fallback';
      continue;
    }
    window.__MIRROR.delegate = delegate;
    window.__MIRROR.poseModel = 'lite';
    diagSettle('wasm', true, delegate);
    diagSettle('pose', true, 'lite · ' + delegate + (compatMode ? ' · وضع التوافق' : ''));
    if (compatMode) initLog('aux-skipped-compat', performance.now(), true);
    else attachAuxLandmarkers(vision, delegate); // background — readiness is pose-only
    return;
  }
  /* Settle each diag step with ITS OWN verdict — the wasm step
     must not carry the pose step's error (round-5 test caught
     the on-screen list blaming WASM for a pose-create timeout). */
  if (wasmOk) diagSettle('wasm', true, 'المحرك حمّل — المشكلة بعدها');
  else diagSettle('wasm', false, lastErr ? String(lastErr).slice(0, 60) : '');
  diagSettle('pose', false, lastErr ? String(lastErr).slice(0, 60) : 'فشل على GPU وCPU');
  throw lastErr || new Error('pose init failed on GPU and CPU');
}

/* Inference works on a copy whose LONG side is capped (MOCAP-RESEARCH
   §1.1: XR Animator hard-codes 640x480-class mobile inference; the
   landmark models internally resize to ~256px anyway, so bigger frames
   only burn copy/upload time). ROUND 4: the cap is ADAPTIVE — it starts
   at 640 and steps down (512, then 448) while the measured step cost
   stays high, and steps back up when headroom returns; the step loop
   owns the adjustments. The PiP preview always shows the original
   stream. */
let inferMaxW = 640;
const INFER_SIZES = [640, 512, 448];
function drawFlippedFrame() {
  const w0 = sourceVideo.videoWidth, h0 = sourceVideo.videoHeight;
  if (!w0) return false;
  const s = Math.min(1, inferMaxW / Math.max(w0, h0));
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
  gates: { torso: false, leftArm: false, rightArm: false, leftLeg: false, rightLeg: false, leftArmCore: false, rightArmCore: false },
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
const flipStoreNames = new Map([[prevDirs.pose, 'pose'], [prevDirs.handL, 'handL'], [prevDirs.handR, 'handR']]);
/* ROUND 4 — the flip trap is fixed. Round 2/3 stored ONLY accepted
   directions: one noisy solve accepted with a bad direction (or one
   genuine >101° swing) poisoned the reference, and every later VALID
   solve kept failing the dot test against the stale reference — the
   bone was rejected forever while the user held the pose (measured:
   flip rejection fired on 27% of pose steps on the workout clip, all
   six arm bones in lockstep). Now: a near-reversal is rejected ONCE
   as a spike, but the SAME reversed direction on the next solve is a
   real pose and becomes the new reference; and a reference older than
   1.5s can no longer veto anything. Worst case is one dropped solve
   per genuine reversal. */
function dirReject(store, key, a, b, nowMs) {
  if (!a || !b) return false;
  const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
  const len = Math.hypot(dx, dy, dz);
  if (len < 1e-6) return false;
  const cur = [dx / len, dy / len, dz / len];
  const now = typeof nowMs === 'number' ? nowMs : performance.now();
  const st = store[key];
  if (st) {
    if (now - st.t > 1500) { store[key] = { dir: cur, t: now, pend: null }; return false; }
    const dot = st.dir[0] * cur[0] + st.dir[1] * cur[1] + st.dir[2] * cur[2];
    if (dot >= -0.2) { store[key] = { dir: cur, t: now, pend: null }; return false; }
    if (st.pend) {
      const pd = st.pend[0] * cur[0] + st.pend[1] * cur[1] + st.pend[2] * cur[2];
      if (pd > 0.7) { store[key] = { dir: cur, t: now, pend: null }; return false; } // sustained reversal = real
    }
    st.pend = cur;
    window.__MIRROR.flipRejections++;
    const bk = (flipStoreNames.get(store) || '?') + ':' + key;
    window.__MIRROR.flipByBone[bk] = (window.__MIRROR.flipByBone[bk] || 0) + 1;
    return true;
  }
  store[key] = { dir: cur, t: now, pend: null };
  return false;
}
const POSE_DIR_BONES = {
  leftUpperArm: [11, 13], leftLowerArm: [13, 15], leftHand: [15, 19],
  rightUpperArm: [12, 14], rightLowerArm: [14, 16], rightHand: [16, 20],
  leftUpperLeg: [23, 25], leftLowerLeg: [25, 27], leftFoot: [27, 31],
  rightUpperLeg: [24, 26], rightLowerLeg: [26, 28], rightFoot: [28, 32],
};

/* ============================================================
   T-POSE OFFSET CALIBRATION (research §3.4; state machine: round 4)
   Kalidokit solves against an assumed ideal T-pose. A real person's
   solved T-pose is NOT zero: shoulder width, camera tilt and stance
   leave a constant per-bone bias, and a constant bias is exactly what
   "the character moves like someone else" feels like. The community
   pattern: the user holds a T-pose, the solved eulers are averaged
   per bone, and that average becomes a zero offset subtracted from
   every later solve (before the filter bank, so holds/caps/filters
   all see corrected values). Offsets clear when the character
   changes.

   ROUND 4 STATE MACHINE — round 3's version captured ANY solves for
   ~2.2s the moment the button was pressed, including the user
   reaching for the button, and its prompt was overwritten by the
   badge updater within 400ms ("اشغله ينطفي"). Baqer pressed it
   close-up with his arms down and the app happily "calibrated" that
   garbage — poisoning every later solve AND the root-motion home.
   Now: seek (live geometric validation with a specific Arabic reason
   per failure; nothing is captured) -> 3-2-1 countdown (validation
   must hold) -> capture (ONLY validated frames accumulate) -> done.
   A failed or cancelled attempt NEVER touches existing offsets, and
   offsets are applied only when a validated capture completed.
   ============================================================ */
const calib = {
  phase: 'idle', // idle | seek | countdown | capture | done | failed
  active: false, startedAt: 0, cdStart: 0, captureStart: 0,
  validSince: 0, lastFrameAt: 0, firstFrameAt: 0, lastValidAt: 0, captureValidMs: 0, captureFrames: 0, reason: '',
  done: false,
  samples: new Map(), hipsImg: { cx: 0, cy: 0, spine: 0, n: 0 },
  offsets: new Map(), lastDebugAt: 0,
};
function calibLog(event, info) {
  const L = window.__MIRROR.calibLog;
  L.push({ t: Math.round(performance.now()), event, phase: calib.phase, info: info || '' });
  if (L.length > 200) L.splice(0, L.length - 200);
}
function calibPublish() {
  window.__MIRROR.calibration = {
    active: calib.active, done: calib.done, bones: calib.offsets.size,
    phase: calib.phase, reason: calib.reason,
  };
}
function calibUiSync() {
  const btn = document.getElementById('btnCalib');
  if (!btn) return;
  if (calib.phase === 'seek' || calib.phase === 'countdown' || calib.phase === 'capture') btn.textContent = '⏳ جارٍ المعايرة… (إلغاء)';
  else if (calib.done) btn.textContent = '🎯 المعايرة: مفعّلة ✓ (إلغاء)';
  else btn.textContent = '🎯 معايرة';
}
function calibAccum(bone, rot) {
  if (!rot) return;
  let arr = calib.samples.get(bone);
  if (!arr) { arr = []; calib.samples.set(bone, arr); }
  arr.push([rot.x || 0, rot.y || 0, rot.z || 0]);
  if (arr.length > 90) arr.splice(0, arr.length - 90);
}
/* Geometric T-pose validation on the IMAGE landmarks (solver-
   independent): upper body fully in frame, both arms horizontal and
   opened to the sides. Every failure carries its specific reason.
   The rp-only fallback serves the test harness's solve injections. */
function validateCalibFrame(f) {
  if (f.img && f.img.length >= 33) {
    const img = f.img;
    const vis = (i) => (img[i] && typeof img[i].visibility === 'number') ? img[i].visibility : 1;
    if (Math.min(vis(11), vis(12), vis(23), vis(24)) < 0.5) {
      return { ok: false, reason: 'ابتعد شوي — لازم يظهر جسمك من الكتفين للوركين بوضوح' };
    }
    const shY = (img[11].y + img[12].y) / 2;
    const spine = (img[23].y + img[24].y) / 2 - shY;
    if (!(spine > 0.10) || spine > 0.62 || img[23].y > 0.98 || img[24].y > 0.98 || shY < 0.03) {
      return { ok: false, reason: 'ابتعد شوي — لازم يظهر نصّك العلوي كامل داخل الكادر' };
    }
    const tol = 0.38 * spine, outTol = 0.75 * spine;
    const armCheck = (sh, el, wr, sideAr) => {
      if (Math.abs(img[el].y - img[sh].y) > tol || Math.abs(img[wr].y - img[sh].y) > tol * 1.25) return sideAr + ' منخفضة — ارفعها أفقياً';
      if (Math.abs(img[wr].x - img[sh].x) < outTol) return 'افتح ' + sideAr + ' على الجانب مثل حرف T';
      return null;
    };
    let r = armCheck(11, 13, 15, 'ذراعك اليسرى'); if (r) return { ok: false, reason: r };
    r = armCheck(12, 14, 16, 'ذراعك اليمنى'); if (r) return { ok: false, reason: r };
    return { ok: true, reason: '' };
  }
  if (f.rp) {
    const ua = [f.rp.LeftUpperArm, f.rp.RightUpperArm];
    if (ua.some((u) => !u || Math.abs(u.x || 0) > 0.55 || Math.abs(u.z || 0) > 0.75)) {
      return { ok: false, reason: 'ارفع ذراعيك أفقياً مثل حرف T' };
    }
    return { ok: true, reason: '' };
  }
  return { ok: false, reason: 'قرّب بوجهك وجسمك للكاميرا' };
}
/* One calibration-relevant frame (from the pose step, or a test
   injection): record the verdict; capture time accumulates ONLY from
   validated frames. Phase transitions live in calibTick (rAF). */
function calibFrame(f) {
  if (!calib.active) return;
  const now = performance.now();
  if (!calib.firstFrameAt) calib.firstFrameAt = now;
  const verdict = validateCalibFrame(f);
  calib.reason = verdict.reason;
  if (verdict.ok) {
    calib.lastValidAt = now;
    if (!calib.validSince) calib.validSince = now;
    if (calib.phase === 'capture' && calib.lastFrameAt) {
      /* Two consecutive VALID frames are the app's only evidence the
         pose was held between them — it cannot observe anything in
         between — so a validated frame credits the full gap since
         the previous one, capped at 1500ms against stalls. At phone
         cadence (~100ms gaps) the cap never binds; a slow device at
         2-3Hz can still complete a capture, and finalize also
         requires >= 3 validated capture frames so no single lucky
         pair can complete it. */
      calib.captureValidMs += Math.min(1500, now - calib.lastFrameAt);
      calib.captureFrames++;
    }
  } else calib.validSince = 0;
  calib.lastFrameAt = now;
  calibPublish();
}
function startCalibration() {
  calib.phase = 'seek'; calib.active = true;
  calib.startedAt = performance.now(); calib.firstFrameAt = 0; calib.lastValidAt = 0; calib.validSince = 0;
  calib.captureValidMs = 0; calib.reason = ''; calib.lastFrameAt = 0;
  calib.samples.clear(); calib.hipsImg = { cx: 0, cy: 0, spine: 0, n: 0 };
  calibLog('start');
  calibPublish(); calibUiSync();
  setStatus('🎯 المعايرة: ارفع ذراعيك أفقياً مثل حرف T واثبت…');
}
function failCalibration(msg) {
  calib.phase = calib.done ? 'done' : 'failed';
  calib.active = false; calib.validSince = 0;
  calibLog('fail', msg);
  calibPublish(); calibUiSync();
  setStatus('⚠️ ' + msg);
}
function cancelCalibration() {
  calib.phase = calib.done ? 'done' : 'idle';
  calib.active = false; calib.validSince = 0;
  calibLog('cancel');
  calibPublish(); calibUiSync();
  setStatus('أُلغيت المعايرة');
}
function finalizeCalibration() {
  calib.active = false;
  /* MEDIAN per axis, not the mean: the capture window can still
     contain the odd bad solve — a mean lets outliers bend every
     offset, a median ignores them. Bones whose captured "bias" is
     implausibly large for a T-pose (>0.9 rad on any axis) are
     discarded rather than applied. */
  const med = (arr, ax) => { const v = arr.map((s) => s[ax]).sort((a, b) => a - b); return v[Math.floor(v.length / 2)]; };
  const fresh = new Map();
  for (const [bone, arr] of calib.samples) {
    if (arr.length >= 2) {
      const o = [med(arr, 0), med(arr, 1), med(arr, 2)];
      if (Math.max(Math.abs(o[0]), Math.abs(o[1]), Math.abs(o[2])) <= 0.9) fresh.set(bone, o);
    }
  }
  const ok = fresh.size >= 6 && fresh.has('leftUpperArm') && fresh.has('rightUpperArm');
  if (!ok) {
    calibLog('finalize-reject', 'fresh=' + fresh.size + ' samples=' + [...calib.samples.entries()].map(([b, a]) => b + ':' + a.length).join(','));
    failCalibration('المعايرة ما اكتملت — ما انلقطت وضعية T واضحة، جرّب مرة ثانية');
    return;
  }
  calib.offsets = fresh;
  if (calib.hipsImg.n >= 2) {
    const sp = calib.hipsImg.spine / calib.hipsImg.n;
    if (sp > 0.05 && sp < 0.6) { // a home stance measured off a sane framing only
      rootHome = { cx: calib.hipsImg.cx / calib.hipsImg.n, cy: calib.hipsImg.cy / calib.hipsImg.n, spine: sp };
      rootHomeAcc = null;
    }
  }
  calib.done = true; calib.phase = 'done';
  calibLog('done', 'bones=' + fresh.size);
  calibPublish(); calibUiSync();
  setStatus('✔ تمت المعايرة — الشخصية مضبوطة على وقفتك');
}
/* Phase transitions + the guidance line. Runs every render frame;
   while calibration is active it OWNS the status line (the badge
   updater skips it) — round 3's prompt died because updateBadges
   overwrote it 400ms after it appeared. */
let _calibStatusShown = '';
function calibTick(nowMs) {
  if (!calib.active) return;
  if (calib.phase === 'seek') {
    if (calib.validSince && nowMs - calib.validSince >= 500) {
      calib.phase = 'countdown'; calib.cdStart = nowMs; calibLog('countdown');
    } else if (calib.firstFrameAt && nowMs - calib.firstFrameAt > 9000) {
      /* The 9s seek budget runs from the first frame the attempt
         actually SEES, not from the button press: a press that lands
         while tracking is still warming up (or, in the sandbox, while
         injections are still in flight) must not eat the user's time
         to get into the pose. */
      failCalibration('المعايرة اتلغت — ما شفنا وضعية T واضحة بوقتها. قرّب وارفع ذراعيك وجرّب مرة ثانية');
      return;
    } else if (!calib.firstFrameAt && nowMs - calib.startedAt > 20000) {
      failCalibration('المعايرة اتلغت — التتبع ما وصّل إطارات، جرّب مرة ثانية');
      return;
    }
  } else if (calib.phase === 'countdown') {
    if (!calib.validSince) { calib.phase = 'seek'; calibLog('seek-again'); }
    else if (nowMs - calib.cdStart >= 1500) {
      calib.phase = 'capture'; calib.captureStart = nowMs; calib.captureValidMs = 0; calib.captureFrames = 0; calib.lastFrameAt = 0;
      calib.samples.clear(); calib.hipsImg = { cx: 0, cy: 0, spine: 0, n: 0 };
      calibLog('capture');
    }
  } else if (calib.phase === 'capture') {
    if (calib.captureValidMs >= 1200 && calib.captureFrames >= 3) { finalizeCalibration(); return; }
    if (nowMs - (calib.lastValidAt || calib.captureStart) > 8000) {
      /* Timed from the last VALID frame, not from capture start:
         the failure being caught is "the pose stopped being held",
         and a slow frame source must not eat the capture window. */
      failCalibration('المعايرة اتلغت — الوضعية ما ثبتت وقت الالتقاط، جرّب مرة ثانية');
      return;
    }
  }
  calibPublish();
  let txt = '';
  if (calib.phase === 'seek') txt = '🎯 المعايرة: ' + (calib.reason || 'ارفع ذراعيك أفقياً مثل حرف T واثبت…');
  else if (calib.phase === 'countdown') txt = '🎯 المعايرة تبدأ بعد: ' + Math.max(1, 3 - Math.floor((nowMs - calib.cdStart) / 500)) + ' — اثبت!';
  else if (calib.phase === 'capture') txt = '🎯 جارٍ الالتقاط… اثبت (' + Math.min(99, Math.round(calib.captureValidMs / 12)) + '٪)' + (calib.reason ? ' — ' + calib.reason : '');
  if (txt && txt !== _calibStatusShown) { _calibStatusShown = txt; setStatus(txt); }
}
/* Subtract the calibrated T-pose bias from a raw solve (wrapped).
   Round 4: offsets apply ONLY after a validated capture completed —
   round 3 applied even a FAILED capture's partial offsets. */
function calRot(bone, rot) {
  if (!rot || !calib.done || !calib.offsets.size) return rot;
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
  /* Spine bounds: below 0.03 the person is a speck; above 0.7 they
     fill the frame (close-up) and hip positions are too hallucinated
     to anchor root motion or a home stance (round 4). */
  if (!(spine > 0.03) || spine > 0.7) return null;
  return { cx, cy, spine };
}
/* ROUND 4 gains/clamps: round 3's x ±0.8 / z up to +1.0 stage units
   let ordinary stepping shove the character partly out of frame
   (Baqer's recording). The offset from rest is now hard-bounded to a
   frame-safe radius (<=0.35 sideways) and the gains are gentler. */
const ROOT_GAIN = { x: 0.6, y: 0.65, z: 0.9 };
let lastRootMoveAt = 0, lastRootEvalAt = 0;
function updateRootMotion(rig, img, now) {
  const hm = hipMetrics(img);
  if (!hm) return;
  if (calib.phase === 'capture') {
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
  const rest = rig.restPos.get('hips');
  if (!rest) return;
  if (!moved) {
    /* Neutral input: round 3 left the hips target wherever the last
       motion put it — the character could stand displaced forever.
       Round 4 eases the target back to centre once the input has been
       neutral for >400ms, and resets the root filters when it arrives
       so the next real step starts from zero instead of jumping back
       to the stale offset. On a frozen frame the target IS rest (or
       null), so this stays exactly motionless there. */
    if (rig.hipsTargetPos && now - lastRootMoveAt > 400) {
      const dtR = Math.min(0.25, Math.max(0.001, (now - (lastRootEvalAt || now)) / 1000));
      lastRootEvalAt = now;
      rig.hipsTargetPos.lerp(rest, 1 - Math.exp(-dtR / 0.5));
      if (rig.hipsTargetPos.distanceTo(rest) < 0.005) {
        rig.hipsTargetPos.copy(rest);
        for (const ax of ['x', 'y', 'z']) rig.filters.get('rootPos:' + ax, 'root').reset();
      }
    }
    return;
  }
  lastRootMoveAt = now; lastRootEvalAt = now;
  const t = now / 1000;
  const fx = rig.filters.get('rootPos:x', 'root'), fy = rig.filters.get('rootPos:y', 'root'), fz = rig.filters.get('rootPos:z', 'root');
  const dxB = (hm.cx - rootHome.cx) / hm.spine;   // sideways, in body units
  const dyB = (hm.cy - rootHome.cy) / hm.spine;   // down-positive in image space
  _off.set(
    THREE.MathUtils.clamp(fx.push(-dxB * ROOT_GAIN.x, t), -0.35, 0.35),
    THREE.MathUtils.clamp(fy.push(-dyB * ROOT_GAIN.y, t), -0.45, 0.2),
    THREE.MathUtils.clamp(fz.push((spineRatio - 1) * ROOT_GAIN.z, t), -0.3, 0.4)
  );
  /* ROUND 7 — the offset above is a STAGE-space displacement (the
     space rounds 3–4 calibrated: +z toward the viewer, who stands
     where the stage camera is), but hipsTargetPos is the hips
     bone's LOCAL position, so the world result is the offset
     rotated by the hips PARENT frame — and that frame is NOT the
     stage frame on every rig. three-vrm's rotateVRM0 puts a
     Y half-turn in Alicia's (VRM 0.x) parent chain, so her local
     +z landed as world −z: she walked AWAY from Baqer as he
     stepped toward the camera (his shell-build test videos show
     Alicia doing exactly that), while Draconia (VRM 1.0, parent
     chain unrotated) took the same offset literally and came
     forward — the two rigs disagreed on BOTH horizontal axes
     (measured pre-fix, synthetic stream: approach Δz Alicia
     −0.254 vs Draconia +0.283; sideways Δx +0.096 vs −0.082).
     Round 6's eulerFlip could not fix this: it conjugates the
     bones' own rotation frames, while a position lives in the
     PARENT's frame. The correction is therefore computed from
     the rig itself, not from the VRM version: express the
     stage-space offset in the hips parent's frame (inverse of
     its world quaternion) before adding the rest position.
     Every rig then produces the SAME world displacement for the
     same person motion — approach reads +z (toward the viewer)
     on 0.x, 1.0, GLB and FBX alike — and the solver-space gains,
     clamps and neutral-return logic keep their calibrated
     meaning untouched. */
  const hipsNode = rig.getBone('hips');
  if (hipsNode && hipsNode.parent) {
    hipsNode.parent.getWorldQuaternion(_pq).invert();
    _off.applyQuaternion(_pq);
  }
  _v.set(rest.x + _off.x, rest.y + _off.y, rest.z + _off.z);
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
    diagFirstPoseDone(); // round 5: the pipeline answered — first-solve step settles
    if (IS_TEST && res?.landmarks?.length) {
      /* Round 5 diagnosis hook: the last RAW pose frame, before
         the human gate — lets a probe see exactly which
         plausibility check a real clip fails. */
      window.__MIRROR.lastRawPose = { lm: res.landmarks[0], world: res.worldLandmarks?.[0] || null };
    }
    if (res?.landmarks?.length && res?.worldLandmarks?.length) {
      processPoseFrame(res.landmarks[0], res.worldLandmarks[0], now);
    } else {
      trackState.poseFound = false; trackState.prevWorld = null; trackState.prevImg = null;
      gateNoteAbsent(now); // round 5: no detection at all also counts toward gate release
    }
  } catch (e) { /* transient inference errors are non-fatal */ }
  perfModel('pose', t0);
}

/* ============================================================
   FIX ROUND 5 — REAL-HUMAN GATE (Baqer, 2026-12-07: «شخصيه
   تلتقط اي شي كجسم، مفروض تلتقط بس انسان»). The pose model
   hallucinates a full skeleton on floor clutter, and round 2's
   lenient presence/tracking (0.4) then HELD that garbage as a
   person. The gate separates the two concerns the old code
   conflated: ACQUISITION is strict (anatomical plausibility),
   HOLDING stays exactly as lenient as rounds 2–4 made it. While
   the gate is closed the solver never sees the frame: no pose
   writes, no root motion, no pose presence, no skeleton — the
   character rests and the status line says «أبحث عن شخص...».
   Once open, only a SUSTAINED ~0.7s of implausible/absent
   frames releases back to searching; single bad frames fall
   through the grace window unchanged, so the gate works at the
   PERSON level and round-4 limb/hold behavior cannot regress.
   ============================================================ */
const GATE_ACQUIRE_MS = 500, GATE_RELEASE_MS = 700;
const humanGate = {
  open: false, plausibleSince: 0, plausibleCount: 0, badSince: 0, lastPlausibleAt: 0,
  frames: 0, plausible: 0, mirrored: 0, events: [],
};
window.__MIRROR.humanGate = humanGate;
function gateEvent(type, now) {
  humanGate.events.push({ t: Math.round(now), type });
  if (humanGate.events.length > 300) humanGate.events.splice(0, humanGate.events.length - 300);
}
const _segLen = (W, a, b) => Math.hypot(W[a].x - W[b].x, W[a].y - W[b].y, W[a].z - W[b].z);
function posePlausible(lm, world) {
  if (!lm || !world || lm.length < 33 || world.length < 33) return false;
  const vis = (i) => (lm[i] && typeof lm[i].visibility === 'number') ? lm[i].visibility : 1;
  /* Core keypoints must be confidently seen — clutter "people"
     usually fail here or on proportions below. The floor is
     PER-GROUP: nose + shoulders at 0.5, but HIPS at 0.25. The
     first version demanded 0.5 from hips too and locked out
     every waist-up user: on the signing clip the hips sit at
     the frame edge with visibility 0.24–0.41 while their
     POSITIONS are tracked perfectly (width ratio 1.5, torso
     0.44m, head dot −0.75 — probe-signing.js). Hip geometry is
     cross-validated by the width ratio, torso length and head
     checks below, so a lower visibility floor for hips alone
     costs the gate nothing against clutter. */
  if (Math.min(vis(0), vis(11), vis(12)) < 0.5) return false;
  if (Math.min(vis(23), vis(24)) < 0.25) return false;
  /* Head on the far side of the shoulder line from the hips —
     segment geometry, not strict verticality: a deep bend keeps
     the head beyond the shoulder line (dot ≈ 0 or negative);
     a head found among the hips (dot → +1) is not a person. */
  const sm = { x: (world[11].x + world[12].x) / 2, y: (world[11].y + world[12].y) / 2, z: (world[11].z + world[12].z) / 2 };
  const hm = { x: (world[23].x + world[24].x) / 2, y: (world[23].y + world[24].y) / 2, z: (world[23].z + world[24].z) / 2 };
  const nx = world[0].x - sm.x, ny = world[0].y - sm.y, nz = world[0].z - sm.z;
  const tx = hm.x - sm.x, ty = hm.y - sm.y, tz = hm.z - sm.z;
  const nLen = Math.hypot(nx, ny, nz), tLen = Math.hypot(tx, ty, tz);
  if (nLen < 0.05 || tLen < 0.15) return false;
  if ((nx * tx + ny * ty + nz * tz) / (nLen * tLen) > 0.45) return false;
  /* Body proportions — world landmarks are metric, so these are
     real anatomical ratios, not image guesses. */
  const sw = _segLen(world, 11, 12), hw = _segLen(world, 23, 24);
  if (hw < 0.05 || sw / hw < 0.9 || sw / hw > 3.4) return false;
  /* Limb segment ratios (upper ≈ fore, thigh ≈ shin) on every
     limb that is visible enough to measure. An unmeasurable
     limb is SKIPPED, never failed — occlusion is not evidence:
     a waist-up person (signing, close-up) has no measurable
     legs and must still be admitted on their arms; the first
     version of this gate demanded a measurable leg and locked
     out every waist-up user (loader suite: signing clip, pose
     detections 0). What is non-negotiable: at least one limb
     must measure, at least one must pass, and a limb category
     that measures must not fail on both sides. */
  const limbRatio = (a, b, c) => {
    if (Math.min(vis(a), vis(b), vis(c)) < 0.5) return null;
    const d = _segLen(world, b, c);
    if (d < 0.05) return null;
    const r = _segLen(world, a, b) / d;
    return (r >= 0.55 && r <= 1.8) ? true : false;
  };
  const arms = [limbRatio(11, 13, 15), limbRatio(12, 14, 16)].filter((x) => x !== null);
  const legs = [limbRatio(23, 25, 27), limbRatio(24, 26, 28)].filter((x) => x !== null);
  if (!arms.length && !legs.length) return false;
  if (arms.length && arms.every((x) => !x)) return false;
  if (legs.length && legs.every((x) => !x)) return false;
  if (![...arms, ...legs].some((x) => x)) return false;
  /* Torso-vs-leg proportion, only when the legs are actually
     measurable — estimated out-of-frame legs prove nothing. */
  if (legs.length) {
    const legLen = (_segLen(world, 23, 25) + _segLen(world, 25, 27) + _segLen(world, 24, 26) + _segLen(world, 26, 28)) / 2;
    if (legLen < 0.3 || tLen / legLen < 0.4 || tLen / legLen > 1.35) return false;
  }
  return true;
}
function gateClose(now) {
  const badSince = humanGate.badSince;
  humanGate.open = false; humanGate.badSince = 0; humanGate.plausibleSince = 0; humanGate.plausibleCount = 0;
  humanGate.segRef = null;
  humanGate.chainCount = 0; humanGate.chainSince = 0; humanGate.prevSegs = null;
  trackState.poseFound = false;
  /* ROUND 6 — complaint 3: a closed gate must leave NOTHING on
     screen. Round 5 rested the bones but the skeleton buffers kept
     their last points, so the overlay could keep drawing the
     "person" it had last seen (on furniture, that drawing WAS the
     complaint). Clear every buffer and fade state here; the draw
     loop additionally refuses to draw at all while closed. */
  skelBuf.pose = null; skelBuf.face = null; skelBuf.handL = null; skelBuf.handR = null;
  skelAlpha.pose = 0; skelAlpha.face = 0; skelAlpha.handL = 0; skelAlpha.handR = 0;
  /* Fresh stillness references on the next acquisition — never
     compare joint positions across a release gap. */
  trackState.prevWorld = null; trackState.prevImg = null; trackState.stillRef = {};
  const ev = { t: Math.round(now), type: 'close' };
  if (badSince) ev.badSince = Math.round(badSince);
  humanGate.events.push(ev);
  if (humanGate.events.length > 300) humanGate.events.splice(0, humanGate.events.length - 300);
}
/* Test-only freeze for the absence path: the sandbox page's own
   (empty) pipeline interleaves real-clock absence notes between
   synthetic-frame drives and would release the gate mid-drive.
   Production has exactly one frame source and never sets this. */
let gateAbsentFrozen = false;
function gateNoteAbsent(now) {
  if (gateAbsentFrozen) return;
  /* While SEARCHING, an empty frame is just "still searching" —
     it does NOT reset the acquisition run (the run is broken by
     an implausible DETECTION, or by a >400ms gap between
     plausible frames, handled in gateAdmit). While HOLDING, an
     empty frame is the strongest no-person signal there is and
     counts toward release exactly like an implausible one. */
  if (!humanGate.open) return;
  if (!humanGate.badSince) humanGate.badSince = now;
  if (now - humanGate.badSince >= GATE_RELEASE_MS) gateClose(now);
}
/* ROUND 6 — complaint 3: rigid-body segment lengths for the
   acquisition run. A real skeleton's bones do not change length:
   shoulder width, torso length and limb segments are constant
   (within estimator noise) for as long as the same body is in
   frame. MediaPipe hallucinations on furniture are NOT rigid —
   the "joints" wander over the objects, so the proportions drift
   frame to frame even when every single frame, judged alone,
   passes posePlausible's static ratio checks. The run therefore
   keeps the first frame's segment lengths as a reference and a
   plausible frame whose measurable segments drift >12% from it
   RESTARTS the run instead of extending it. Segments whose
   endpoints are not confidently visible are skipped, never
   failed — same rule as posePlausible. */
function gateSegs(lm, world) {
  if (!world || world.length < 29) return null;
  const vis = (i) => (lm[i] && typeof lm[i].visibility === 'number') ? lm[i].visibility : 1;
  const seg = (a, b) => (vis(a) >= 0.5 && vis(b) >= 0.5) ? _segLen(world, a, b) : null;
  const sm = { x: (world[11].x + world[12].x) / 2, y: (world[11].y + world[12].y) / 2, z: (world[11].z + world[12].z) / 2 };
  const hm = { x: (world[23].x + world[24].x) / 2, y: (world[23].y + world[24].y) / 2, z: (world[23].z + world[24].z) / 2 };
  const torso = (vis(11) >= 0.5 && vis(12) >= 0.5 && vis(23) >= 0.25 && vis(24) >= 0.25)
    ? Math.hypot(sm.x - hm.x, sm.y - hm.y, sm.z - hm.z) : null;
  return { sw: seg(11, 12), torso, uaL: seg(11, 13), uaR: seg(12, 14), faL: seg(13, 15), faR: seg(14, 16) };
}
function segsStable(ref, cur) {
  if (!ref || !cur) return true; // nothing measurable to judge with
  let compared = 0;
  for (const k of Object.keys(ref)) {
    const a = ref[k], b = cur[k];
    if (a == null || b == null || a < 0.02) continue;
    compared++;
    if (Math.abs(b - a) / a > 0.12) return false;
  }
  return compared >= 2 ? true : true; // <2 comparable segments: no evidence of drift
}
/* Returns true when this frame may reach the solver. */
function gateAdmit(lm, world, now) {
  humanGate.frames++;
  const plausible = posePlausible(lm, world);
  if (plausible) humanGate.plausible++;
  if (!humanGate.open) {
    if (plausible) {
      /* ROUND 6: proportion drift inside a run restarts it (see
         gateSegs above). A real person walking in may produce one
         outlier frame — the run simply restarts from the next
         consistent frame; drifting furniture can never chain 4
         consistent frames together. */
      if (humanGate.plausibleSince && humanGate.segRef && !segsStable(humanGate.segRef, gateSegs(lm, world))) {
        humanGate.plausibleSince = 0; humanGate.plausibleCount = 0; humanGate.segRef = null;
        gateEvent('run-drift', now);
      }
      /* Acquisition run: >=4 plausible frames spanning >=500ms
         with NO implausible detection in between (an implausible
         frame resets the run below). A run EXPIRES after 10s
         without a plausible frame, so scattered detections can
         never accumulate across a disappearance — but mere
         no-detection gaps do not reset it: inference cadence is
         uneven (steps seconds apart in this sandbox — a 4s
         expiry starved re-acquisition on the busy FBX page —
         ~30/s on the phone), and a per-gap limit made real-clip
         acquisition impossible at sandbox cadence while adding
         nothing on the phone, where the implausible-reset
         already guards. */
      if (!humanGate.plausibleSince || now - humanGate.lastPlausibleAt > 10000) {
        humanGate.plausibleSince = now; humanGate.plausibleCount = 0;
        humanGate.segRef = gateSegs(lm, world);
        gateEvent('plausible-run', now);
      }
      humanGate.plausibleCount++;
      humanGate.lastPlausibleAt = now;
      if (humanGate.plausibleCount >= 4 && now - humanGate.plausibleSince >= GATE_ACQUIRE_MS) {
        humanGate.open = true; humanGate.badSince = 0;
        trackState.prevWorld = null; trackState.prevImg = null;
        gateEvent('open', now);
      }
      /* ROUND 6 (path B) — consistent-motion acquisition: during
         vigorous real motion, MediaPipe's world-landmark segment
         lengths wander more than 12% from the run's first frame
         (the vigor clip's acquisition starved under path A alone:
         9 gated frames before opening at sandbox cadence), but
         they change only a few % BETWEEN adjacent frames — a
         moving person is self-consistent frame to frame even
         while drifting from the run start. Hallucinated
         furniture proportions jump erratically between frames,
         so a chain of >=8 consecutive plausible frames, each
         within 12% of its predecessor, spanning >=1200ms, counts
         as equivalent evidence. The fix6 furniture stream (which
         oscillates proportions by up to ~19% between adjacent
         frames) never chains more than 3. */
      const segsNow = gateSegs(lm, world);
      if (segsNow && humanGate.prevSegs && segsStable(humanGate.prevSegs, segsNow)) {
        if (!humanGate.chainSince) humanGate.chainSince = now;
        humanGate.chainCount = (humanGate.chainCount || 0) + 1;
      } else {
        humanGate.chainCount = 1; humanGate.chainSince = now;
      }
      humanGate.prevSegs = segsNow;
      if (!humanGate.open && humanGate.chainCount >= 8 && now - humanGate.chainSince >= 1200) {
        humanGate.open = true; humanGate.badSince = 0;
        trackState.prevWorld = null; trackState.prevImg = null;
        gateEvent('open-chain', now);
      }
    } else {
      humanGate.plausibleSince = 0; humanGate.plausibleCount = 0; humanGate.segRef = null;
      humanGate.chainCount = 0; humanGate.chainSince = 0; humanGate.prevSegs = null;
    }
    return humanGate.open;
  }
  if (plausible) { humanGate.badSince = 0; return true; }
  if (!humanGate.badSince) humanGate.badSince = now;
  if (now - humanGate.badSince >= GATE_RELEASE_MS) { gateClose(now); return false; }
  return true; // grace window: mirror as before, never twitchy
}

/* Everything that happens with ONE detected pose frame: presence,
   visibility gates, position-stillness, flip rejection, the Kalidokit
   solve and the rig writes. Extracted from runPoseStep in round 4 so
   the test harness can drive the REAL pipeline with synthetic
   landmark frames (__MIRROR.debugPoseFrame): the arm-dropout blockers
   live in this path, and sandbox inference starvation made them
   unmeasurable through real video clips. */
/* SPINE STAGE (part-by-part program) — torso orientation from
   shoulder/hip world geometry, measured in the HIP frame (see the
   injection site in processPoseFrame for the full derivation and
   the distribution shares). Returns {pitch, yaw, roll} in radians:
   pitch > 0 = forward bend, yaw > 0 = the person's left shoulder
   advancing toward the camera (twist relative to the pelvis),
   roll > 0 = lean toward the person's left (landmark-11 side).
   Null when the geometry is degenerate (torso too short, an axis
   collapsed) — the caller then leaves the solve untouched. */
function torsoAngles(world) {
  const sx = (world[11].x + world[12].x) / 2, sy = (world[11].y + world[12].y) / 2, sz = (world[11].z + world[12].z) / 2;
  const hx = (world[23].x + world[24].x) / 2, hy = (world[23].y + world[24].y) / 2, hz = (world[23].z + world[24].z) / 2;
  const tx = sx - hx, ty = sy - hy, tz = sz - hz;
  const tLen = Math.hypot(tx, ty, tz);
  if (!(tLen > 0.1)) return null;
  const ax = world[23].x - world[24].x, ay = world[23].y - world[24].y, az = world[23].z - world[24].z;
  const shx = world[11].x - world[12].x, shy = world[11].y - world[12].y, shz = world[11].z - world[12].z;
  const aLen = Math.hypot(ax, ay, az), sLen = Math.hypot(shx, shy, shz);
  if (!(aLen > 0.05) || !(sLen > 0.05)) return null;
  const hhx = ax / aLen, hhy = ay / aLen, hhz = az / aLen;
  /* F = worldUp x hh with worldUp = (0,-1,0) -> (-hhz, 0, hhx).
     REAL-FRAME CORRECTION (spine stage, 2026-12-07): as written
     this F points BEHIND a real person. MediaPipe's world frame
     puts landmark 23 (the person's LEFT hip) at +x for a person
     facing the camera (measured on Baqer's real frame body-01.jpg
     through this app's own landmarker: world[11].x = +0.154,
     world[12].x = -0.169, nose z = -0.333 toward the camera), so
     hh points along +x and F = (0,0,+1) — away from the camera,
     opposite the person's facing. The original derivation was
     validated against a synthetic person whose left/right were
     mirrored, where F happened to point the right way; on real
     landmarks every forward bend read pitch = -0.698 and the
     character bent BACKWARD (spine suite, real-frame builder:
     head gain -0.185). The pelvis UP below is hh x F, which is
     invariant to F's sign paired with the pitch projection, so
     compute U from this F first, then flip F for the pitch
     projection only. Roll (projected on hh itself) is untouched. */
  let fx = -hhz, fz = hhx;
  const fLen = Math.hypot(fx, fz);
  if (fLen < 0.2) {
    /* Hip axis nearly vertical (person lying sideways): the hip
       frame is undefined — fall back to the camera frame for
       pitch/roll and report no twist. */
    return { pitch: Math.atan2(-tz, -ty), yaw: 0, roll: Math.atan2(-tx, -ty) };
  }
  fx /= fLen; fz /= fLen;
  /* Uh = hh x F (the pelvis's up; fy = 0 by construction). */
  const ux = hhy * fz, uy = hhz * fx - hhx * fz, uz = -hhy * fx;
  fx = -fx; fz = -fz; // true facing (see the correction note above)
  const v = tx * ux + ty * uy + tz * uz;
  const pitch = Math.atan2(tx * fx + tz * fz, v);
  const roll = Math.atan2(tx * hhx + ty * hhy + tz * hhz, v);
  /* Yaw: signed angle from the hip axis to the shoulder axis,
     both projected onto the plane perpendicular to the torso.
     The raw signed angle reads NEGATIVE for a left-advance twist
     on real landmarks (same mirrored-derivation artefact as the
     pitch: spine suite measured -0.611 for a 35-degree left
     twist), so it is negated to match the documented convention
     (yaw > 0 = left shoulder advancing). The injection site and
     the head-fallback correction carry the matching sign flips,
     verified end-to-end by the spine suite's world checks. */
  const nx = tx / tLen, ny = ty / tLen, nz = tz / tLen;
  const dh = ax * nx + ay * ny + az * nz;
  const phx = ax - dh * nx, phy = ay - dh * ny, phz = az - dh * nz;
  const ds = shx * nx + shy * ny + shz * nz;
  const psx = shx - ds * nx, psy = shy - ds * ny, psz = shz - ds * nz;
  const cx = phy * psz - phz * psy, cy = phz * psx - phx * psz, cz = phx * psy - phy * psx;
  const yaw = -Math.atan2(cx * nx + cy * ny + cz * nz, phx * psx + phy * psy + phz * psz);
  return { pitch, yaw, roll };
}
/* Distribution multipliers (pre-dampener; landed shares and the
   anatomy are documented at the injection site). */
const TORSO_YAW_SPINE = 0.667, TORSO_YAW_CHEST = 1.8;    // landed .30 / .45 of yaw
const TORSO_ROLL_SPINE = 0.844, TORSO_ROLL_CHEST = 1.2;  // landed .38 / .30 of roll
let torsoSmooth = null; // {yaw, roll, t} — EMA state for the two new channels

function processPoseFrame(lm, world, now) {
  /* ROUND 6 — head-only mode: pose frames are ignored entirely.
     The body stays at rest (staleness eases it there); only the
     face path runs. */
  if (headOnlyMode) return;
  /* FIX ROUND 5: the real-human gate sits between the pose
     model's output and everything below. A rejected frame is
     invisible to presence, the skeleton overlay and the solver. */
  if (!gateAdmit(lm, world, now)) {
    if (IS_TEST) {
      const D = window.__MIRROR.poseDiag;
      D.push({ t: Math.round(now), gated: true });
      if (D.length > 4000) D.splice(0, D.length - 4000);
    }
    return;
  }
  humanGate.mirrored++;
  trackState.poseFound = true; trackState.lastPoseAt = now; trackState.fullRest = false;
  markSeen('pose', now);
  window.__MIRROR.counts.pose++;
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
  if (!trackState.gateOpen) trackState.gateOpen = { torso: false, leftArm: false, rightArm: false, leftLeg: false, rightLeg: false, leftArmCore: false, rightArmCore: false };
  const go = trackState.gateOpen;
  const hyst = (key, val, openAt, closeBelow) => { go[key] = go[key] ? val >= closeBelow : val >= openAt; return go[key]; };
  /* ROUND 4 — split arm gates. The old single arm gate took the MINIMUM
     over shoulder+elbow+WRIST, and wrist visibility is the pose model's
     least reliable score (open hands, motion blur, frame edges) — one
     weak wrist score closed the whole arm while the PiP skeleton (which
     draws raw landmarks) showed the arm perfectly, and staleness then
     actively relaxed the arm to rest: Baqer's "arms turn off". Now the
     upper/lower arm are driven by the CORE gate (shoulder+elbow only);
     the wrist score gates only the hand bone. */
  const gates = {
    torso: hyst('torso', v.torso, VIS_TORSO_MIN, 0.32),
    leftArm: hyst('leftArm', v.leftArm, 0.5, 0.4), rightArm: hyst('rightArm', v.rightArm, 0.5, 0.4),
    leftArmCore: hyst('leftArmCore', Math.min(vis(11), vis(13)), 0.5, 0.4),
    rightArmCore: hyst('rightArmCore', Math.min(vis(12), vis(14)), 0.5, 0.4),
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
    /* ROUND 4 — the stillness thresholds scale with the pose step's
       real cadence. The fixed 0.045m per-solve threshold silently
       breaks at HIGH cadence: a slow arm raise moves the elbow ~4cm
       per solve at 10 solves/s, so every solve of a real raise read
       as "still" and the hold never released (on the phone the pose
       runs far faster than in the sandbox, so this bit there first).
       The hand hold got this cadence scaling in round 2; pose gets it
       now. Frozen-frame jitter (<=5.5cm spikes) stays under the scaled
       threshold at any cadence because the scale is capped. */
    const cad = Math.min(2.2, Math.max(1, (stepIntervalEMA.pose || 110) / 110));
    /* SPINE STAGE — the torso also moves by ROTATING in place. A
       twist (or the rotational part of a lean) displaces the four
       torso points by barely a centimetre per solve — under the
       displacement threshold — so a pure displacement test reads a
       twisting torso as "still", the gate flickers open for single
       frames, and the median-3 filter bank starves (isolated pushes
       never move its median): measured on the spine suite, a ramped
       35-degree twist landed 0.000 rad of yaw. The torso's
       stillness therefore also reads its ORIENTATION: the
       geometric torso angles (torsoAngles, from the same world
       positions — if the positions are truly still, the angles are
       still too, so the crossed-arms noise mode this hold exists
       for is unaffected). Per-frame angular motion above 0.03 rad,
       or a cumulative drift above 0.10 rad from the hold's
       reference frame (the release check below), counts as moving. */
    const torsoCur = torsoAngles(world), torsoPrev = torsoAngles(prevW);
    let torsoAngDelta = 0, torsoAnglesNow = null;
    if (torsoCur && torsoPrev) {
      torsoAnglesNow = torsoCur;
      torsoAngDelta = Math.max(
        Math.abs(wrapPi(torsoCur.pitch - torsoPrev.pitch)),
        Math.abs(wrapPi(torsoCur.yaw - torsoPrev.yaw)),
        Math.abs(wrapPi(torsoCur.roll - torsoPrev.roll)));
    }
    trackState.torsoAngDelta = +torsoAngDelta.toFixed(3);
    const rawStill = {
      torso: d.torso < 0.03 * cad && torsoAngDelta < 0.03,
      leftArm: d.leftArm < 0.045 * cad, rightArm: d.rightArm < 0.045 * cad,
      leftLeg: d.leftLeg < 0.045 * cad, rightLeg: d.rightLeg < 0.045 * cad,
    };
    /* The hold ENGAGES on the first still solve but RELEASES only
       after consecutive moving solves: single-solve estimator flicker
       (measured up to 5.5cm on a frozen image) can no longer punch a
       hole in the hold, while real movement — which persists across
       solves — releases it with one solve of delay. */
    if (!trackState.stillRun) trackState.stillRun = { torso: 0, leftArm: 0, rightArm: 0, leftLeg: 0, rightLeg: 0 };
    if (!trackState.moveRun) trackState.moveRun = { torso: 0, leftArm: 0, rightArm: 0, leftLeg: 0, rightLeg: 0 };
    if (!trackState.stillRef) trackState.stillRef = {};
    const LIMB_IDXS = { torso: [11, 12, 23, 24], leftArm: [11, 13, 15], rightArm: [12, 14, 16], leftLeg: [23, 25, 27], rightLeg: [24, 26, 28] };
    for (const k of Object.keys(rawStill)) {
      if (rawStill[k]) { trackState.stillRun[k]++; trackState.moveRun[k] = 0; }
      else { trackState.moveRun[k]++; if (trackState.moveRun[k] >= ((k === 'leftLeg' || k === 'rightLeg') ? 3 : 2)) trackState.stillRun[k] = 0; }
      still[k] = trackState.stillRun[k] > 0;
      /* ROUND 4 — cumulative release: per-solve displacement can stay
         under ANY threshold during a slow continuous motion, so while
         a limb is held we also compare against the joint positions
         captured when the hold engaged. Real motion accumulates
         linearly and crosses 7cm quickly; estimator noise is anchored
         to the image and does not accumulate. Crossing releases the
         hold immediately, whatever the per-solve runs say. */
      if (still[k]) {
        const ref = trackState.stillRef[k];
        if (!ref) {
          trackState.stillRef[k] = LIMB_IDXS[k].map((i) => ({ x: world[i].x, y: world[i].y, z: world[i].z }));
          /* SPINE STAGE: the torso's reference ORIENTATION rides
             along with its reference positions (see rawStill). */
          if (k === 'torso') {
            if (!trackState.stillRefAng) trackState.stillRefAng = {};
            trackState.stillRefAng.torso = torsoAnglesNow;
          }
        } else {
          let mx = 0;
          LIMB_IDXS[k].forEach((wi, j) => { mx = Math.max(mx, Math.hypot(world[wi].x - ref[j].x, world[wi].y - ref[j].y, world[wi].z - ref[j].z)); });
          let release = mx > 0.07;
          if (!release && k === 'torso' && torsoAnglesNow && trackState.stillRefAng?.torso) {
            const ra = trackState.stillRefAng.torso;
            const da = Math.max(
              Math.abs(wrapPi(torsoAnglesNow.pitch - ra.pitch)),
              Math.abs(wrapPi(torsoAnglesNow.yaw - ra.yaw)),
              Math.abs(wrapPi(torsoAnglesNow.roll - ra.roll)));
            release = da > 0.10; // a slow twist/lean accumulates angle exactly like a slow raise accumulates metres
          }
          if (release) { trackState.stillRun[k] = 0; still[k] = false; trackState.stillRef[k] = null; if (k === 'torso' && trackState.stillRefAng) trackState.stillRefAng.torso = null; }
        }
      } else { trackState.stillRef[k] = null; if (k === 'torso' && trackState.stillRefAng) trackState.stillRefAng.torso = null; }
    }
  }
  if (world) trackState.prevWorld = world.map((p) => ({ x: p.x, y: p.y, z: p.z }));
  /* 2D image-landmark displacement (normalised frame units) — the
     model's primary output, far more stable than world landmarks. */
  const img = lm;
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
  let effGates = {};
  for (const k of Object.keys(gates)) effGates[k] = gates[k] && !still[k.replace('Core', '')];
  /* (Recomputed after the solve, below: round 6 adds a settle
     window that needs the solved eulers.) */
  const rig = currentRig;
  if (rig) {
    /* Flip rejection (research §3.2): directions from the world
       landmarks; a near-reversed bone direction drops that bone's
       write for this solve. */
    const reject = new Set();
    for (const [bone, [ia, ib]] of Object.entries(POSE_DIR_BONES)) {
      if (dirReject(prevDirs.pose, bone, world[ia], world[ib], now)) reject.add(bone);
    }
    const rp = Kalidokit.Pose.solve(world, lm, {
      runtime: 'mediapipe',
      imageSize: { width: flipCanvas.width, height: flipCanvas.height },
      enableLegs: true,
    });
    if (rp) {
      /* ROUND 6 — complaint 2 («انحناء ماكو ابدا»): torso pitch.
         Kalidokit's calcHips hard-codes spine.x = 0 ("temp fix for
         inaccurate X axis") and Pose.solve returns no Chest key at
         all, so the solved torso could yaw and roll but NEVER hinge
         — measured on Baqer's own video: spine.x was 0.000 in every
         one of the recorded solves while he moved. Round 6 computed
         the pitch here from the shoulder–hip geometry and injected
         it (spine 1.0 x pitch, chest 0.8 x pitch, before
         applyPose's dampeners 0.45 / 0.25 — on the reference rig a
         POSITIVE spine.x euler leans the character BACKWARD, so
         the injected euler is negative for a forward bend, and the
         VRM 1.0 flip mirrors it back on 1.0 rigs).
         SPINE STAGE (part-by-part program, 2026-12-07) — yaw and
         roll are geometric now too, replacing the last Kalidokit
         channels. What calcHips returns for spine.y/z is noise BY
         CONSTRUCTION: rollPitchYaw reads the SHOULDER LINE alone
         (never relative to the hips), then the values run through
         discontinuous remaps (y: if >0.5 subtract 2, then +0.5;
         z: 1-z / -1-z flips at 0) scaled by PI. On Baqer's
         recorded solves spine.y swings -1.55..+1.20 rad while his
         torso is still — and the old split wrote half of that
         noise into the chest (rp.Chest.y = spineYaw * 0.5) with a
         hard z = 0, so the character twisted on its own and could
         never side-bend at all. torsoAngles() (above) measures
         all three angles in the HIP frame instead: pitch/roll are
         the torso vector's tilt against the pelvis's own axes,
         yaw is the shoulder axis's rotation against the hip axis
         around the torso — a whole-body turn reads as zero on all
         three, and a bend reads fully at any facing (validated in
         Node against synthetic ground truth: exact reads for
         bend/side/twist/bend+twist at 0/45/90/180-degree
         facings; the only cross-talk is the intrinsic Euler
         coupling of combined bend+side, a property of any
         3-angle decomposition, not noise).
         DISTRIBUTION (landed shares of the measured angle, after
         dampeners 0.45 spine / 0.25 chest / 1.0 upperChest via
         the couple — no vertebra takes the whole motion):
           pitch: spine .45 / chest .20 / upperChest .36
                  (round 6/7 split, UNCHANGED)
           yaw:   spine .30 / chest .45 / upperChest .25
                  (axial rotation lives in the thoracic spine;
                  the lumbar spine barely twists)
           roll:  spine .38 / chest .30 / upperChest .32
                  (lateral flexion is lumbar-led)
         At the spine suite's reference motions the per-joint
         targets are: 35-degree twist -> .183 / .275 / .153 rad;
         25-degree side bend -> .166 / .131 / .140 rad — every
         one above setTargetRotation's 0.12 rad hold radius (the
         two chest values are the thinnest, ~1.1x the radius:
         they land because a real bend RAMPS — writes flow the
         whole time positions move, and the deadband follower
         settles within ~0.01 rad of the asymptote; a teleporting
         synthetic frame is the only feed that starves them, and
         the suite ramps for exactly that reason). The
         pre-dampener multipliers are TORSO_* in torsoAngles'
         section; the upperChest couple now takes per-axis
         shares of rp.Chest ({x .45, y .139, z .267}).
         SMOOTHING: yaw/roll pass a time-constant EMA (tau
         0.10 s, from frame timestamps, so phone cadence and
         sandbox cadence smooth identically) before distribution —
         world-landmark z jitter across the 0.42 m shoulder line
         is the one noise source the per-bone filter bank sees too
         late. Pitch keeps round 6's exact unsmoothed path. All
         three values ride the normal torso path — visibility
         gate, position-stillness hold, calibration and the damped
         springs apply unchanged. */
      if (world && world.length >= 25) {
        const torso = torsoAngles(world);
        if (torso) {
          let pitch = Math.max(-1.0, Math.min(1.0, torso.pitch));
          if (Math.abs(pitch) < 0.03) pitch = 0;
          const yawC = Math.max(-0.9, Math.min(0.9, torso.yaw));
          const rollC = Math.max(-0.7, Math.min(0.7, torso.roll));
          const nowS = now / 1000;
          if (!torsoSmooth || !(nowS > torsoSmooth.t) || nowS - torsoSmooth.t > 0.5) {
            torsoSmooth = { yaw: yawC, roll: rollC, t: nowS };
          } else {
            const k = 1 - Math.exp(-(nowS - torsoSmooth.t) / 0.10);
            torsoSmooth.yaw += wrapPi(yawC - torsoSmooth.yaw) * k;
            torsoSmooth.roll += wrapPi(rollC - torsoSmooth.roll) * k;
            torsoSmooth.t = nowS;
          }
          let sy = torsoSmooth.yaw, sr = torsoSmooth.roll;
          if (Math.abs(sy) < 0.04) sy = 0;
          if (Math.abs(sr) < 0.04) sr = 0;
          /* y signs flipped with torsoAngles' real-frame yaw
             correction (see torsoAngles): the bone-space values a
             given twist produces are unchanged. */
          rp.Spine = { x: -pitch * 1.0, y: -sy * TORSO_YAW_SPINE, z: sr * TORSO_ROLL_SPINE };
          rp.Chest = { x: -pitch * 0.8, y: -sy * TORSO_YAW_CHEST, z: sr * TORSO_ROLL_CHEST };
          if (IS_TEST) {
            window.__MIRROR.lastTorsoPitch = +pitch.toFixed(3);
            window.__MIRROR.lastTorso = { pitch: +pitch.toFixed(3), yaw: +sy.toFixed(3), roll: +sr.toFixed(3) };
          }
        }
      }
      /* ROUND 6 — the stillness hold's settle window. Measured
         failure (fix6 arms case): a fast raise ramps the solve
         through the per-axis filters (median-3 + One Euro) and
         the 0.5 rad/write cap, which LAG the solve by design;
         the moment the arm reaches the top and its positions go
         still, the hold froze the target at the lagged mid-ramp
         euler — a half-converged (y,z) mix that points the elbow
         BACKWARD — and kept it there while the user held the
         pose. The hold's purpose is blocking solver JITTER on
         frozen frames, and jitter has a signature the settle
         case does not: the solve itself changes between frames.
         So while a limb is position-still: if its solve is
         stable against the previous frame's solve (<0.03 rad on
         the primary bone) AND the accepted (held) euler has not
         yet converged to that solve (>0.08 rad away, compared in
         rig space so the VRM 1.0 flip is accounted), the write
         goes through and the target finishes its travel; the
         hold engages the moment the target converges. A
         jittering solve never opens the window, and a 30-frame
         bound keeps a pathological solve from chasing forever.
         Arms/legs only: their dampener is 1, so held-vs-solve is
         an apples-to-apples compare; the torso (dampened writes)
         keeps a short two-frame stable-solve window instead. */
      {
        const prim = { torso: rp.Spine, leftArm: rp.LeftUpperArm, rightArm: rp.RightUpperArm, leftLeg: rp.LeftUpperLeg, rightLeg: rp.RightUpperLeg };
        const primBone = { torso: 'spine', leftArm: 'leftUpperArm', rightArm: 'rightUpperArm', leftLeg: 'leftUpperLeg', rightLeg: 'rightUpperLeg' };
        if (!trackState.prevPrim) trackState.prevPrim = {};
        const ef = rig.eulerFlip;
        const settled = {};
        for (const k of Object.keys(gates)) {
          const limb = k.replace('Core', '');
          let open = gates[k] && !still[limb];
          if (!open && gates[k] && still[limb]) {
            const cur = prim[limb], prev = trackState.prevPrim[limb];
            let stable = false;
            if (cur && prev) {
              const d = Math.max(
                Math.abs((cur.x || 0) - (prev.x || 0)),
                Math.abs((cur.y || 0) - (prev.y || 0)),
                Math.abs((cur.z || 0) - (prev.z || 0)));
              stable = d < 0.03;
            }
            /* LEGS STAGE (2026-12-08) — far-solve override: the
               window below required a STABLE solve (<0.03 rad
               frame-to-frame) AND a stillness run of <=30 frames.
               A slow limb raise after a long still period fails
               both at once: the ramp's solve moves ~0.09 rad per
               frame (not stable) while the limb's landmark
               displacement stays under the stillness threshold
               (counted still, and the run grows past 30 during
               the preceding idle + ramp). Measured on Draconia
               (probe-legs4): the leg solve ramped 0 -> 0.94 rad
               and held, yet the effective gate stayed closed on
               20 of 22 frames and the filtered write never passed
               -0.05 rad — the leg simply never rose. A solve that
               sits >0.25 rad from the accepted euler is a genuine
               motion in progress, not jitter, so distance alone
               opens the window; the per-write deadband and cap in
               setTargetRotation still prevent any snap. The
               original stable + <=30-frames path is unchanged for
               the small distances it was built for. */
            const heldFar = () => {
              const held = rig.heldEulers.get(primBone[limb]);
              if (!held || !cur) return 0;
              return Math.max(
                Math.abs(held[0] - (cur.x || 0) * (ef ? ef.x : 1)),
                Math.abs(held[1] - (cur.y || 0) * (ef ? ef.y : 1)),
                Math.abs(held[2] - (cur.z || 0) * (ef ? ef.z : 1)));
            };
            if (stable) {
              if (limb === 'torso') {
                if ((trackState.stillRun[limb] || 0) <= 2) open = true;
              } else if ((trackState.stillRun[limb] || 0) <= 30) {
                const held = rig.heldEulers.get(primBone[limb]);
                if (!held) open = true;
                else if (heldFar() > 0.08) open = true;
              } else if (heldFar() > 0.25) open = true;
            } else if (limb !== 'torso' && heldFar() > 0.25) open = true;
          }
          settled[k] = open;
        }
        effGates = settled;
        for (const k of Object.keys(prim)) {
          if (prim[k]) trackState.prevPrim[k] = { x: prim[k].x || 0, y: prim[k].y || 0, z: prim[k].z || 0 };
        }
      }
      applyPose(rig, rp, effGates, reject);
      /* Calibration validation sees the same frame (round 4). In
         tests, once injections have fed this calibration attempt they
         own it entirely — sandbox inference is so starved that the
         real pipeline's frames arrive seconds apart and would keep
         resetting the validity window with the frozen clip's pose.
         Production has exactly one frame source; test-only guard. */
      if (calib.active && !(IS_TEST && calib.lastDebugAt >= calib.startedAt && calib.lastDebugAt > 0)) {
        calibFrame({ img, world, rp });
      }
      if (IS_TEST) {
        const L = window.__MIRROR.rawPose;
        /* Round 6: frame-local arm ground truth rides along with
           the solve — wrist-minus-shoulder Y in image space
           (negative = wrist ABOVE the shoulder, flip-invariant)
           and in world space, so a probe can correlate the solved
           elevation against what the camera actually saw without
           needing video timestamps. */
        L.push({
          t: Math.round(now), lua: rp.LeftUpperArm, rua: rp.RightUpperArm, hipsPos: rp.Hips?.position || null,
          lul: rp.LeftUpperLeg || null, rul: rp.RightUpperLeg || null, lll: rp.LeftLowerLeg || null, rll: rp.RightLowerLeg || null,
          imgArm: { l: +(lm[15].y - lm[11].y).toFixed(3), r: +(lm[16].y - lm[12].y).toFixed(3) },
          wArm: { l: +(world[15].y - world[11].y).toFixed(3), r: +(world[16].y - world[12].y).toFixed(3) },
          spine: rp.Spine || null,
        });
        if (L.length > 4000) L.splice(0, L.length - 4000);
      }
    }
    /* ROUND 6 — pose head fallback (Baqer's add-on): applyPose
       writes no head bones at all — the head has ONLY ever been
       driven by the face solve, so with the face unavailable
       (distance, lighting, face model still loading) the head sat
       frozen while the body moved. When the face path is not live
       but the body IS tracked, drive a COARSE head orientation
       from the pose head keypoints instead: the nose's offset
       from the ear midpoint is the face's forward vector, and its
       yaw/pitch around the upright axes is the head's turn. It is
       deliberately coarse (no roll, clamped, deadzoned) — the
       face solve replaces it the moment a face is seen, and the
       re-assert threshold keeps estimator jitter from crawling:
       the target is rewritten only when the computed orientation
       moved >0.015 rad from the last fallback write. */
    if (rig && gates.torso && world && world.length >= 9
        && vis(0) >= 0.5 && vis(7) >= 0.5 && vis(8) >= 0.5
        && !partPresent('face', now)) {
      const emx = (world[7].x + world[8].x) / 2, emy = (world[7].y + world[8].y) / 2, emz = (world[7].z + world[8].z) / 2;
      const fdx = world[0].x - emx, fdy = world[0].y - emy, fdz = world[0].z - emz;
      if (Math.hypot(fdx, fdy, fdz) > 0.03) {
        /* Sign convention matched to Kalidokit Face.solve's head
           euler (verified in Node against synthetic turned faces:
           its head.y grows with the rotation whose nose offset
           swings −x, its head.x grows when the nose dives), so the
           fallback turns the head the SAME way the face solve
           would — no visible flip when the face takes over. */
        let hyawRaw = Math.atan2(-fdx, -fdz);
        let hpitchRaw = Math.atan2(fdy, -fdz);
        /* SPINE STAGE — the fallback reads the head's orientation
           in WORLD space, but the neck/head bones are LOCAL to the
           spine chain: writing the world reading on top of a bent
           or twisted chain double-counts the torso (measured: a
           rigid 40-degree bend raised the fallback pitch by
           exactly the bend angle, +0.698, so the head counter-
           rotated and its world position never travelled forward).
           Express the head RELATIVE to the torso instead. The
           raw readings are world-frame: hpitchRaw depends only
           on the nose offset's (y,z), so a rigid forward bend
           raises it exactly 1:1 with torsoAngles' (real-frame)
           pitch; hyawRaw reads +0.611 for a rigid 35-degree
           left twist, exactly torsoAngles' yaw — so BOTH torso
           terms are subtracted. (The yaw sign flipped together
           with torsoAngles' real-frame yaw correction; the
           pitch subtraction is unchanged from the first spine
           draft, whose mirrored validation frame happened to
           agree on pitch while the real frame did not — the
           pre-correction code would have double-counted pitch
           on real phones.) With the torso upright the
           correction is zero and the round-6 behaviour is
           untouched; a head turn relative to the torso reads
           exactly as before. */
        const taFb = torsoAngles(world);
        if (taFb) { hpitchRaw -= taFb.pitch; hyawRaw -= taFb.yaw; }
        let hyaw = Math.max(-0.7, Math.min(0.7, hyawRaw));
        let hpitch = Math.max(-0.55, Math.min(0.55, hpitchRaw));
        if (Math.abs(hyaw) < 0.05) hyaw = 0;
        if (Math.abs(hpitch) < 0.05) hpitch = 0;
        const last = trackState.headFbLast;
        if (!last || Math.abs(hyaw - last.yaw) > 0.015 || Math.abs(hpitch - last.pitch) > 0.015) {
          trackState.headFbLast = { yaw: hyaw, pitch: hpitch };
          setTargetRotation(rig, 'neck', { x: hpitch, y: hyaw, z: 0 }, 0.35, 0.09);
          setTargetRotation(rig, 'head', { x: hpitch, y: hyaw, z: 0 }, 0.75, 0.09);
          if (IS_TEST) window.__MIRROR.lastHeadFallback = { yaw: +hyaw.toFixed(3), pitch: +hpitch.toFixed(3) };
        }
      }
    } else if (partPresent('face', now)) {
      trackState.headFbLast = null; // the face solve owns the head again
    }
    /* Hands the hand-landmarker has lost but pose still sees: keep
       their fingers posed from pose keypoints. The supervision
       timestamp refreshes on EVERY such pose step (not only when
       the fallback writes) so updateStaleness never relaxes a
       supervised hand to rest — that relax/rewrite cycle was itself
       a finger-oscillation source on borderline hands. */
    for (const side of ['left', 'right']) {
      const part = side === 'left' ? 'handL' : 'handR';
      if (!partPresent(part, now) && (gates[side + 'Arm'] || gates[side + 'ArmCore'])) {
        trackState.handFallbackAt[side] = now;
        applyPoseFingerFallback(rig, side, world);
      }
    }
    /* Root motion (round 3): hips translation from THIS frame's
       image landmarks — stepping, crouching, bending. */
    if (gates.torso) updateRootMotion(rig, img, now);
    if (IS_TEST) {
      const D = window.__MIRROR.poseDiag;
      D.push({
        t: Math.round(now), gates: { ...gates }, eff: { ...effGates }, still: { ...still },
        reject: [...reject], vis: { ...v }, flip: window.__MIRROR.flipRejections,
      });
      if (D.length > 4000) D.splice(0, D.length - 4000);
    }
  }
}

/* Everything that happens with ONE detected face frame: presence,
   the skeleton feed and the expression/head writes. Extracted from
   runFaceStep in round 6 so the test harness can drive the REAL
   face path with synthetic results (__MIRROR.debugFaceFrame /
   debugDetectFace) — and so the human gate can sit on it. */
function processFaceFrame(res, now) {
    if (res?.faceLandmarks?.length) {
      /* ROUND 6 — head independence (Baqer's add-on, supersedes
         the gate block this path briefly had): the head is NOT
         part of the body gate. Baqer: «ما يتحرك رأس إذا وجه
         مفصول» — the head sat frozen whenever the face was
         decoupled from body tracking. A face the face-tracker
         actually sees is a person, and it drives head/neck
         rotation + expressions on its own — a face close-up with
         no body in frame MUST move the head. The scope is hard:
         applyFace writes ONLY neck/head bones and expression
         targets, so a face can never open the body gate, move a
         body bone, or translate the root. Body safety comes from
         that scope, not from blocking the face. */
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
}
function runFaceStep(now) {
  noteStep('face', now);
  const t0 = performance.now();
  try { processFaceFrame(faceLandmarker.detectForVideo(flipCanvas, now), now); }
  catch (e) { /* non-fatal */ }
  perfModel('face', t0);
}

/* Everything that happens with ONE detected hand frame: presence,
   the skeleton feed, flip rejection, the stillness hold and the
   finger/wrist writes. Extracted from runHandStep in round 6 so
   the test harness can drive the REAL hand path with synthetic
   results (__MIRROR.debugHandFrame / debugDetectHands) — and so
   the human gate can sit on it. */
function processHandFrame(res, now) {
  const seen = { left: false, right: false };
  const scores = { left: 0, right: 0 };
  /* ROUND 6 — complaint 4 («ايدي صارت تتحكم بل جسم كامل»): in
     round 5 this path was never gated. A lone hand in frame fed
     the skeleton overlay and wrote finger/wrist targets with the
     human gate closed — and because updateStaleness treats a
     "seen" hand as present, it also kept the character out of its
     rest state. A hand is not a person: while the gate is closed
     a hand frame now changes NOTHING (no overlay, no writes, no
     presence), and hand data can never open or sustain the gate —
     the gate reads pose frames only. When the gate IS open, hand
     writes stay exactly what they were: finger and wrist bones of
     that hand, nothing else. Head-only mode silences hands for the
     same reason: only the head runs there. */
  if (headOnlyMode || !humanGate.open) {
    trackState.handFound.left = false;
    trackState.handFound.right = false;
    trackState.handScores = scores;
    return;
  }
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
            if (dirReject(prevDirs[part], 'wrist', hw[0], hw[9], now)) wristRejected = true;
            const FDIR = { Thumb: [1, 2], Index: [5, 6], Middle: [9, 10], Ring: [13, 14], Little: [17, 18] };
            for (const [fname, [ia, ib]] of Object.entries(FDIR)) {
              if (dirReject(prevDirs[part], fname, hw[ia], hw[ib], now)) rejectFingers.add(key + fname);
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
  trackState.handFound.left = seen.left;
  trackState.handFound.right = seen.right;
  trackState.handScores = scores;
}
function runHandStep(now) {
  noteStep('hands', now);
  const t0 = performance.now();
  try { processHandFrame(handLandmarker.detectForVideo(flipCanvas, now), now); }
  catch (e) { /* non-fatal */ }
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
       (possibly position-held) — it must never relax. Round 4: the CORE
       gate counts too — an arm whose shoulder+elbow are tracked must
       not be relaxed just because its wrist score is weak. */
    if (trackState.poseFound && (trackState.gates[limb] || trackState.gates[limb + 'Core'])) continue;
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
    /* Round 4: world-landmark subset (shoulders/elbows/wrists) so the
       harness can score the character's arms against the pose-implied
       directions, plus per-model average step cost for the cycle-time
       breakdown. */
    wlm: trackState.prevWorld ? [11, 12, 13, 14, 15, 16].map((i) => trackState.prevWorld[i] ? [+trackState.prevWorld[i].x.toFixed(3), +trackState.prevWorld[i].y.toFixed(3), +trackState.prevWorld[i].z.toFixed(3)] : null) : null,
    modelAvgMs: Object.fromEntries(Object.keys(window.__MIRROR.modelRuns).map((k) => [k, window.__MIRROR.modelRuns[k] ? +(window.__MIRROR.modelMs[k] / window.__MIRROR.modelRuns[k]).toFixed(1) : null])),
    flipTotal: window.__MIRROR.flipRejections,
    inferMaxW: window.__MIRROR.inferMaxW,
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
let nonPoseRun = 0; // round 4: consecutive non-pose steps (pose backstop)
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
/* ROUND 6 (Baqer's add-on) — head-only mode «الرأس فقط»: only the
   head/face mirroring runs; the body stays at rest. For close-up
   use, where the body is out of frame anyway. Persisted like a
   settings toggle; default off. The head itself is INDEPENDENT
   of this mode and of the body gate — see processFaceFrame and
   the pose head fallback in processPoseFrame. */
let headOnlyMode = false;
try { headOnlyMode = localStorage.getItem('mirrorHeadOnly') === '1'; } catch (e) { /* private mode */ }
function setHeadOnly(on) {
  headOnlyMode = !!on;
  try { localStorage.setItem('mirrorHeadOnly', headOnlyMode ? '1' : '0'); } catch (e) { /* ignore */ }
  window.__MIRROR.headOnly = headOnlyMode;
  const btn = $('btnHeadOnly');
  if (btn) btn.textContent = headOnlyMode ? '🧑 الرأس فقط: يعمل' : '🧑 الرأس فقط: مطفي';
  if (headOnlyMode) {
    /* Body presence stops here; staleness eases every body bone
       back to rest while the face keeps driving the head. */
    trackState.poseFound = false;
    setStatus('وضع الرأس فقط: الرأس والوجه بس يتحركون 🧑');
  }
}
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
  /* ROUND 6 — complaint 3: while the real-human gate is closed the
     overlay draws NOTHING, unconditionally. Round 5 gated only the
     pose path's buffer updates; the hand/face paths kept feeding
     their buffers and this loop kept painting them, so a "person"
     stayed drawn on furniture with no human in frame. gateClose
     also clears the buffers now; this check is the hard stop. */
  if (!humanGate.open && !skelBuf.face) {
    /* Gate closed and no live face: draw nothing (round 6). The
       face exception is the head-independence rule: a face the
       tracker genuinely sees may show its own points (and move
       the head) without a body — but the pose/hand buffers are
       never fed while the gate is closed, so no body skeleton
       can appear on furniture through this path. gateClose also
       clears skelBuf.face, so a STALE face never lingers. */
    if (skelCanvas.width) skelCtx.clearRect(0, 0, skelCanvas.width, skelCanvas.height);
    return;
  }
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
        let model = nextModel();
        /* A landmarker that is still attaching (or failed its init
           timeout) never consumes a tick — pose takes it instead. */
        if (model === 'face' && !faceLandmarker) model = 'pose';
        if (model === 'hands' && !handLandmarker) model = 'pose';
        /* Pose backstop (round 4): the patterns already guarantee
           pose every other tick; this only fires if substitutions
           ever stack 3 non-pose steps in a row. (The first version
           used a 150ms wall-clock debt — under sandbox inference,
           where EVERY step takes seconds, that stole nearly every
           face turn and the head stopped being driven; a step-count
           backstop protects the same invariant without a clock.) */
        if (model !== 'pose' && nonPoseRun >= 3) model = 'pose';
        const stepT0 = performance.now();
        const ts = Math.max(performance.now(), lastTs + 1);
        lastTs = ts;
        if (model === 'pose') runPoseStep(ts);
        else if (model === 'face') runFaceStep(ts);
        else runHandStep(ts);
        nonPoseRun = model === 'pose' ? 0 : nonPoseRun + 1;
        const stepMs = performance.now() - stepT0;
        stepCostEMA = stepCostEMA * 0.95 + stepMs * 0.05;
        if (++stepsSinceEval >= 24) { // faster level evaluation than round 1's 90 steps
          stepsSinceEval = 0;
          if (stepCostEMA > 30) {
            /* Shed the inference size first (cheaper frames help every
               model), then the schedule level (round 4). */
            const idx = INFER_SIZES.indexOf(inferMaxW);
            if (idx >= 0 && idx < INFER_SIZES.length - 1) { inferMaxW = INFER_SIZES[idx + 1]; window.__MIRROR.inferMaxW = inferMaxW; }
            else if (schedLevel < 2) schedLevel++;
          } else if (stepCostEMA < 13) {
            if (schedLevel > 0) schedLevel--;
            else {
              const idx = INFER_SIZES.indexOf(inferMaxW);
              if (idx > 0) { inferMaxW = INFER_SIZES[idx - 1]; window.__MIRROR.inferMaxW = inferMaxW; }
            }
          }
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
  /* While calibration is active it owns the status line (round 4) —
     round 3's prompt was overwritten by this very line within 400ms.
     ROUND 5: the mirror claim is the HUMAN GATE's to make — the
     character "mirrors you" only while a verified person is held;
     otherwise the line honestly says it is still searching. */
  if (!calib.active) setStatus(humanGate.open ? 'الشخصية تقلّدك الآن 🪞' : '🔍 أبحث عن شخص... قف أمام الكاميرا حتى يظهر جسمك كاملاً');
}

function tick() {
  requestAnimationFrame(tick);
  const dt = Math.min(clock.getDelta(), 0.05);
  const rig = currentRig;
  const nowMs = performance.now();
  /* Calibration phase machine (round 4): seek -> countdown -> capture,
     driven by validated frames; see calibTick. */
  calibTick(nowMs);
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
/* getUserMedia with its OWN timeout (round 5): in some WebViews
   the call never settles when the native permission flow breaks,
   and the old code awaited it bare — the start screen hung with
   no step to blame. A request that loses the race is orphaned:
   if it ever resolves late, its tracks are stopped at once. */
function gumWithTimeout(constraints, ms) {
  let orphaned = false;
  const p = navigator.mediaDevices.getUserMedia(constraints);
  p.then((s) => { if (orphaned) s.getTracks().forEach((t) => t.stop()); }, () => {});
  return Promise.race([
    p,
    new Promise((_, reject) => setTimeout(() => { orphaned = true; reject(new Error('timeout:getUserMedia>' + ms + 'ms')); }, ms)),
  ]);
}

async function startWithCamera() {
  const panel = $('diagPanel');
  if (panel) panel.hidden = false;
  setProgress('جارٍ تحميل نماذج التتبع (مرة واحدة)…');
  await initTracking();
  setProgress('جارٍ فتح الكاميرا…');
  /* Round 4: request 720p60, not 1080p. The inference canvas is
     capped at <=640px on the long side anyway, so 1080p frames only
     cost capture/upload/scale time on a mid-range phone — the
     tracking rate is worth more than pixels nobody infers from. The
     PiP preview still looks sharp at 720p. Round 5: compatibility
     mode asks for the plainest possible stream. */
  const attempts = compatMode
    ? [{ video: { facingMode: 'user' }, audio: false }]
    : [
      { video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 }, facingMode: 'user' }, audio: false },
      { video: { facingMode: 'user' }, audio: false },
    ];
  diagStart('camera', 'إذن الكاميرا وفتحها');
  let stream = null, lastErr = null;
  for (const c of attempts) {
    try { stream = await gumWithTimeout(c, 15000); break; }
    catch (e) { lastErr = e; }
  }
  if (!stream) { diagSettle('camera', false, lastErr ? String(lastErr).slice(0, 60) : ''); throw lastErr || new Error('getUserMedia failed'); }
  const track = stream.getVideoTracks()[0];
  if (track?.getSettings) {
    const s = track.getSettings();
    window.__MIRROR.capture = { width: s.width, height: s.height, frameRate: s.frameRate };
  }
  diagSettle('camera', true, window.__MIRROR.capture ? `${window.__MIRROR.capture.width}×${window.__MIRROR.capture.height}` : '');
  diagStart('stream', 'بدء بث الكاميرا');
  pipVideo.srcObject = stream;
  try {
    await withTimeout((async () => {
      await pipVideo.play();
      if (pipVideo.readyState < 2) {
        await new Promise((res, rej) => {
          const to = setTimeout(() => rej(new Error('timeout:first-frame')), 10000);
          pipVideo.addEventListener('loadeddata', () => { clearTimeout(to); res(); }, { once: true });
        });
      }
    })(), 12000, 'stream');
  } catch (e) {
    diagSettle('stream', false, String(e).slice(0, 60));
    /* FIX ROUND 8: release the just-acquired stream — a captured-
       but-dead camera would otherwise stay held by this page and
       a retry could hit NotReadableError on the next attempt. */
    stream.getTracks().forEach((t) => t.stop());
    pipVideo.srcObject = null;
    throw e;
  }
  diagSettle('stream', true);
  diagStart('firstpose', 'أول تحليل للجسم');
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
  syncStartFooter(); // round 7: tracking is live — the footer start offer goes away
  setStatus('الكاميرا شغّالة — قرّب بوجهك وجسمك للكاميرا');
}

/* Round 5: one start flow, three entries — «ابدأ», «إعادة
   المحاولة» (same mode), «وضع التوافق» (CPU + lite + plainest
   camera). The diag watchdog reveals the escape buttons the
   moment any step outlives its budget, and a failed attempt
   reveals them too. */
/* FIX ROUND 8 — plain-Arabic reason for a failed start, taken
   from the error's own identity: a permission denial must SAY it
   is a permission denial (and where to fix it), not hide behind
   the old generic «check the camera / your internet» line. */
function startErrorText(e) {
  const name = (e && e.name) || '';
  const msg = String(e || '');
  if (name === 'NotAllowedError' || name === 'SecurityError') return '⚠️ الكاميرا مرفوضة — فعّل إذن الكاميرا من إعدادات التطبيق، وبعدها اضغط «ابدأ التتبع» مرة ثانية';
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError' || name === 'OverconstrainedError') return '⚠️ ما لقينا كاميرا شغّالة على هالجهاز';
  if (name === 'NotReadableError' || name === 'TrackStartError' || name === 'AbortError') return '⚠️ الكاميرا مشغولة بتطبيق ثاني — سكّره وجرّب مرة ثانية';
  if (msg.includes('timeout:')) return '⚠️ الكاميرا أو نماذج التتبع ما ردّت بوقتها — اضغط «إعادة المحاولة» وجرّب مرة ثانية';
  return '⚠️ ما قدرنا نفتح الكاميرا أو نحمّل النماذج — اضغط «إعادة المحاولة» وجرّب مرة ثانية';
}
let startInFlight = false;
async function startFlow(compat) {
  if (startInFlight) return;
  startInFlight = true;
  compatMode = !!compat;
  window.__MIRROR.compatMode = compatMode;
  const btns = $('diagBtns');
  if (btns) btns.hidden = true;
  $('btnStart').disabled = true;
  $('btnStart').textContent = 'ابدأ';
  diagWatch(() => { if (btns) btns.hidden = false; });
  try { await startWithCamera(); }
  catch (e) {
    console.error(e);
    window.__MIRROR.errors.push('start: ' + String(e));
    /* Any step still marked running died with this attempt —
       settle it as failed so the on-screen list names it. */
    for (const s of diagSteps) if (s.state === 'run' || s.state === 'stuck') diagSettle(s.id, false, 'توقفت المحاولة هنا');
    /* Round 4 (P0): a failed start is a CLEAR error with a retry —
       never the old silent «جارٍ التحضير…» forever. FIX ROUND 8:
       the reason is named (denied / missing / busy / timeout) and
       mirrored to the ALWAYS-visible status line — setProgress
       writes inside the start overlay, which is HIDDEN in the
       round-7 load-first state, so a denied camera there looked
       like a silent no-op with the frame badge stuck at ٠. */
    const why = startErrorText(e);
    setProgress(why);
    setStatus(why);
    $('btnStart').textContent = 'إعادة المحاولة';
    $('btnStart').disabled = false;
    if (btns) btns.hidden = false;
    syncStartFooter(); // round 7: if the overlay was already dismissed by a load, the retry lives in the footer
  } finally { startInFlight = false; }
}
$('btnStart').addEventListener('click', () => startFlow(compatMode));
$('btnCompat').addEventListener('click', () => startFlow(true));
$('btnDiagRetry').addEventListener('click', () => startFlow(compatMode));

const fileInput = $('fileChar');
/* ROUND 7 — footer «ابدأ التتبع»: visible exactly while a loaded
   character is on stage but the camera has not been started yet
   (the state the load-from-start-screen fix below creates). */
const btnStartFooter = $('btnStartFooter');
function syncStartFooter() {
  if (!btnStartFooter) return;
  btnStartFooter.hidden = running || !overlay.classList.contains('hidden');
}
if (btnStartFooter) btnStartFooter.addEventListener('click', () => { btnStartFooter.hidden = true; startFlow(compatMode); });
async function pickCharacter(file) {
  let rig = null;
  try { rig = await loadCharacterFile(file); }
  catch (e) {
    console.error(e);
    const msg = (e && e.code) ? e.message // specific cause (ZIP library / corrupt zip) beats the generic text
      : '⚠️ ما قدرنا نقرا هالملف — تأكد إنه VRM أو GLB أو FBX أو ZIP صالح';
    setStatus(msg);
    /* Round 7: pre-start, the status line sits UNDER the start
       overlay — repeat the verdict on the overlay card itself,
       where the user is actually looking. */
    if (!running) setProgress(msg);
    return;
  }
  /* ROUND 7 — «ماكدر اصدر ملف بدوني» (Baqer's shell-build test):
     the load path itself never depended on the human gate or the
     camera — loadCharacterFile installs the rig with both off.
     What depended on camera start was SEEING it: the start
     overlay (fixed, z-20) covers the stage, the status line and
     the footer controls, and only beginRunning() — i.e. a live
     camera — ever dismissed it. A file picked from the start
     screen therefore loaded invisibly behind the overlay: no
     character, no message, until Baqer started the camera and
     stood in front of it. A successful pick now dismisses the
     overlay itself and offers tracking start in the footer, so
     loading works fully on its own: start screen, camera off,
     nobody in frame. A handled failure (bad ZIP…) mirrors its
     message onto the overlay card instead of the hidden status
     line. The default boot load does NOT pass through here, so
     the start screen still greets a fresh launch unchanged. */
  if (rig) afterUserLoad();
  else if (!running) setProgress(window.__MIRROR.lastLoadStatus || '⚠️ ما قدرنا نقرا هالملف');
}
/* Shared by file picks and built-in picks: a character the USER
   chose, loaded before the camera starts, dismisses the start
   overlay so it is visible immediately (round 7 load fix) and
   offers tracking start in the footer. */
function afterUserLoad() {
  if (running) return;
  overlay.classList.add('hidden');
  syncStartFooter();
  setStatus('تم تحميل الشخصية ✔ — لما تريد التتبع، اضغط «▶ ابدأ التتبع» بالأسفل');
}
/* ROUND 7 (Baqer's order, 2026-12-07 ~21:17) — built-in
   characters: models that ship INSIDE the app, selectable from
   the picker next to «تحميل شخصية» (which keeps loading the
   user's own files). Draconia is Baqer's own model file,
   bundled at his order so it is bound to him with the full rig
   (see the binding pass in applyPose/applyFace) without any
   file picking. The APK workflow copies app/assets into www,
   so both files land inside the APK. */
const BUILTIN_CHARACTERS = [
  { id: 'alicia', label: 'أليشيا (الافتراضية)', path: 'assets/avatars/alicia.vrm' },
  { id: 'draconia', label: 'دراكونيا (Draconia)', path: 'assets/avatars/draconia.vrm' },
];
async function pickBuiltin(path) {
  let rig = null;
  try { rig = await loadCharacter(path, path); }
  catch (e) {
    console.error(e);
    const msg = '⚠️ ما قدرنا نحمّل هالشخصية الجاهزة';
    setStatus(msg);
    if (!running) setProgress(msg);
    return;
  }
  if (rig) afterUserLoad();
}
const charPickers = [...document.querySelectorAll('.charPicker')];
for (const sel of charPickers) {
  for (const b of BUILTIN_CHARACTERS) {
    const o = document.createElement('option');
    o.value = b.path; o.textContent = b.label;
    sel.appendChild(o);
  }
  sel.addEventListener('change', () => {
    for (const s of charPickers) s.value = sel.value;
    if (sel.value) pickBuiltin(sel.value);
  });
}
fileInput.addEventListener('change', () => { if (fileInput.files[0]) pickCharacter(fileInput.files[0]); fileInput.value = ''; });
$('btnLoadChar').addEventListener('click', () => fileInput.click());
$('btnLoadChar2').addEventListener('click', () => fileInput.click());

/* Stage 2 picture -> 3D conversion REMOVED 2026-12-07: Baqer
   cancelled the feature («الغيه... وركزي على باقي اشياء»).
   The convert buttons/panel and all convert wiring were deleted;
   loading a ready-made model file («تحميل شخصية») is untouched. */
/* FIX ROUND 8 — «الكاميرا» must START the camera, not just peek:
   Baqer tapped it expecting the camera to open and got a silent
   toggle of an EMPTY preview box (no stream existed yet), so the
   camera looked dead and the frame badge sat at ٠. Now: not
   running yet -> run the normal start flow (the preview appears
   the moment the stream lands); already running -> keep the old
   preview show/hide toggle. (Audit note: there is NO front/back
   switch anywhere in this app — this button never switched
   cameras; the toggle above is its only running-state behavior,
   preserved as-is.) */
$('btnTogglePip').addEventListener('click', () => {
  if (!running) { startFlow(compatMode); return; }
  pipWrap.hidden = !pipWrap.hidden;
});
$('btnSkel').addEventListener('click', () => {
  skelOn = !skelOn;
  window.__MIRROR.skelOn = skelOn;
  $('btnSkel').textContent = skelOn ? '🦴 الهيكل: يعمل' : '🦴 الهيكل: مطفي';
});
$('btnHeadOnly').addEventListener('click', () => setHeadOnly(!headOnlyMode));
/* Sync the toggle with the persisted state at boot (no status
   message on a fresh load — setHeadOnly only speaks on change). */
window.__MIRROR.headOnly = headOnlyMode;
if (headOnlyMode) $('btnHeadOnly').textContent = '🧑 الرأس فقط: يعمل';
$('btnCalib').addEventListener('click', () => {
  /* Round 4: the button is a small state machine of its own — press
     during a run cancels it; press while a calibration is active
     RESETS it (visible «إلغاء المعايرة»); otherwise it starts. */
  if (calib.phase === 'seek' || calib.phase === 'countdown' || calib.phase === 'capture') { cancelCalibration(); return; }
  if (calib.done) {
    calib.offsets.clear(); calib.done = false; calib.phase = 'idle';
    rootHome = null; rootHomeAcc = null; rootSolvesSeen = 0;
    calibLog('reset');
    calibPublish(); calibUiSync();
    setStatus('تم إلغاء المعايرة — رجعنا للضبط الافتراضي');
    return;
  }
  startCalibration();
});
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
  /* Round 7 (binding pass): drive applyFace directly with
     synthetic channels so expression coverage — including the
     pupil -> look* gaze expressions — is measurable without
     depending on Kalidokit's pupil estimator, and read back the
     rig's bone inventory + expression weights for the coverage
     table (tests/run-fix7-coverage.js). */
  window.__MIRROR.debugFaceChannels = (channels, headRot) => { if (currentRig) applyFace(currentRig, channels, headRot || null); };
  window.__MIRROR.boneNames = () => (currentRig ? [...currentRig.bones.keys()] : []);
  window.__MIRROR.getExpr = (name) => {
    if (!currentRig) return null;
    const v = currentRig.vrm?.expressionManager?.getValue(name);
    return (typeof v === 'number') ? +v.toFixed(3) : (currentRig.exprCurrent.get(name) ?? null);
  };
  /* Fix-round-3: deterministic solve injection — feed applyPose /
     applyHands synthetic Kalidokit-shaped results so calibration,
     gain staging and step response can be measured without depending
     on sandbox inference cadence. Gates are forced open; the real
     pipeline's stillness gates keep it from fighting back on the
     frozen clip these tests run against. */
  const ALL_GATES = { torso: true, leftArm: true, rightArm: true, leftLeg: true, rightLeg: true };
  window.__MIRROR.debugPose = (rp) => {
    if (currentRig && rp) applyPose(currentRig, rp, ALL_GATES, null);
    if (rp && calib.active) { calib.lastDebugAt = performance.now(); calibFrame({ rp }); }
  };
  /* Fix-round-4: drive the REAL pose pipeline (gates / stillness /
     flip rejection / solve / writes) with synthetic landmark frames.
     Timestamps are synthetic too — the caller supplies a millisecond
     clock so cadence-dependent logic (stillness thresholds, presence)
     can be exercised at phone-like rates regardless of how starved
     sandbox inference is. */
  window.__MIRROR.debugPoseFrame = (imgLm, worldLm, tMs) => {
    if (!imgLm || !worldLm) return false;
    processPoseFrame(imgLm, worldLm, typeof tMs === 'number' ? tMs : performance.now());
    return true;
  };
  /* Fix-round-5: isolate synthetic gate drives from the page's
     own empty pipeline steps (see gateAbsentFrozen). */
  window.__MIRROR.debugGateFreezeAbsent = (v) => { gateAbsentFrozen = !!v; };
  window.__MIRROR.resetCalibration = () => {
    calib.offsets.clear(); calib.done = false; calib.active = false; calib.phase = 'idle';
    rootHome = null; rootHomeAcc = null; rootSolvesSeen = 0;
    calibPublish(); calibUiSync();
  };
  /* Fix-round-4: feed a synthetic landmark frame through the REAL
     calibration validator/state machine and get its verdict back. */
  window.__MIRROR.debugCalibFrame = (imgLm) => {
    const verdict = validateCalibFrame({ img: imgLm });
    if (calib.active && imgLm) { calib.lastDebugAt = performance.now(); calibFrame({ img: imgLm }); }
    return verdict;
  };
  window.__MIRROR.startCalibration = startCalibration;
  window.__MIRROR.debugHands = (rh, side) => { if (currentRig && rh) applyHands(currentRig, rh, side, null); };
  /* Fix-round-6: drive the REAL hand/face frame paths (gate,
     stillness, flip rejection, writes) with synthetic landmarker
     results — the same extraction pattern as debugPoseFrame. */
  window.__MIRROR.debugHandFrame = (res, tMs) => {
    processHandFrame(res, typeof tMs === 'number' ? tMs : performance.now());
    return true;
  };
  window.__MIRROR.debugFaceFrame = (res, tMs) => {
    processFaceFrame(res, typeof tMs === 'number' ? tMs : performance.now());
    return true;
  };
  window.__MIRROR.setHeadOnly = (v) => setHeadOnly(!!v);
  /* Fix-round-6: run the REAL landmarkers on a still image (a
     frame extracted from Baqer's own reference video) and route
     the result through the real pipeline. Sandbox video inference
     samples a moving clip almost at random; a still makes the
     measurement deterministic. The synthetic clock advances
     150ms per call so repeated calls on the same still satisfy
     the gate's acquisition timing exactly like a live stream. */
  let debugDetectAt = 0;
  const debugClock = () => { debugDetectAt = Math.max(debugDetectAt + 150, performance.now()); return debugDetectAt; };
  /* detectForVideo timestamps stay on the REAL clock (strictly
     increasing, +1ms guard): a synthetic clock running ahead of
     the page's own pipeline would make the pipeline's next real
     detect throw a non-monotonic-timestamp error. The synthetic
     debugClock is only the frame time handed to process*Frame,
     which never reaches MediaPipe. */
  let debugDetectTs = 0;
  const detectTs = () => { debugDetectTs = Math.max(debugDetectTs + 1, performance.now()); return debugDetectTs; };
  /* The landmarkers run in VIDEO mode, so stills go through
     detectForVideo on a scratch canvas (detect() would throw
     "runningMode must be IMAGE"). */
  const debugCanvas = document.createElement('canvas');
  const debugDraw = (img) => {
    debugCanvas.width = img.naturalWidth || img.width; debugCanvas.height = img.naturalHeight || img.height;
    debugCanvas.getContext('2d').drawImage(img, 0, 0);
    return debugCanvas;
  };
  window.__MIRROR.debugDetectPose = (img) => {
    if (!poseLandmarker || !img) return null;
    const res = poseLandmarker.detectForVideo(debugDraw(img), detectTs());
    if (!res?.landmarks?.length) return { found: false };
    const now = debugClock();
    processPoseFrame(res.landmarks[0], res.worldLandmarks[0], now);
    const W = res.worldLandmarks[0];
    return {
      found: true,
      nose: W[0], shL: W[11], shR: W[12], hipL: W[23], hipR: W[24],
      wristL: W[15], wristR: W[16],
      imgWrist: { l: res.landmarks[0][15], r: res.landmarks[0][16] },
      imgShoulder: { l: res.landmarks[0][11], r: res.landmarks[0][12] },
      gateOpen: humanGate.open,
    };
  };
  window.__MIRROR.debugDetectHands = (img) => {
    if (!handLandmarker || !img) return null;
    const res = handLandmarker.detectForVideo(debugDraw(img), detectTs());
    if (!res?.landmarks?.length) return { found: false };
    processHandFrame(res, debugClock());
    return {
      found: true,
      hands: res.landmarks.length,
      sides: (res.handedness || []).map((h) => h?.[0]?.categoryName || '?'),
    };
  };
  window.__MIRROR.debugDetectFace = (img) => {
    if (!faceLandmarker || !img) return null;
    const res = faceLandmarker.detectForVideo(debugDraw(img), detectTs());
    if (!res?.faceLandmarks?.length) return { found: false };
    processFaceFrame(res, debugClock());
    const bs = blendDict(res);
    return {
      found: true,
      jawOpen: +(bs.jawOpen || 0).toFixed(3),
      blinkL: +(bs.eyeBlinkLeft || 0).toFixed(3), blinkR: +(bs.eyeBlinkRight || 0).toFixed(3),
      smile: +(((bs.mouthSmileLeft || 0) + (bs.mouthSmileRight || 0)) / 2).toFixed(3),
    };
  };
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
  /* Round 6: world-space direction from one bone's node to a child
     node's — the convention-free ground truth for "which way does
     the character's limb actually point" (three.js is y-up:
     dir.y > 0 means the child sits ABOVE the parent). */
  window.__MIRROR.getBoneWorldPos = (bone) => {
    const b = currentRig?.getBone(bone);
    if (!b) return null;
    const p = new THREE.Vector3();
    b.getWorldPosition(p);
    return [+p.x.toFixed(3), +p.y.toFixed(3), +p.z.toFixed(3)];
  };
  window.__MIRROR.getBoneWorldQuat = (bone) => {
    const b = currentRig?.getBone(bone);
    if (!b) return null;
    const q = new THREE.Quaternion();
    b.getWorldQuaternion(q);
    return [+q.x.toFixed(4), +q.y.toFixed(4), +q.z.toFixed(4), +q.w.toFixed(4)];
  };
  window.__MIRROR.getBoneWorldDir = (bone, child) => {
    const a = currentRig?.getBone(bone), b = currentRig?.getBone(child);
    if (!a || !b) return null;
    const pa = new THREE.Vector3(), pb = new THREE.Vector3();
    a.getWorldPosition(pa); b.getWorldPosition(pb);
    const d = pb.sub(pa);
    const len = d.length();
    if (len < 1e-6) return null;
    d.divideScalar(len);
    return [+d.x.toFixed(3), +d.y.toFixed(3), +d.z.toFixed(3)];
  };
  /* Spine-stage round (hair stage): world position of ANY node
     in the character's scene graph by name — the spring-bone
     joints (hair, ribbons, skirt chains) are not humanoid bones,
     so the bone getters cannot see them; the spring-bone probe
     needs to watch a joint's world position while the body moves
     to prove the physics actually simulates. Test-only, like
     every getter in this block. */
  window.__MIRROR.getNodeWorldPos = (name) => {
    if (!currentRig?.root) return null;
    let found = null;
    currentRig.root.traverse((o) => { if (!found && o.name === name) found = o; });
    if (!found) return null;
    const p = new THREE.Vector3();
    found.getWorldPosition(p);
    return [+p.x.toFixed(4), +p.y.toFixed(4), +p.z.toFixed(4)];
  };
}

/* boot: default character + render loop; test mode auto-starts */
(async () => {
  /* Round 5 diagnostics: reaching this line IS the module-load
     step settling (if the CDN imports had failed, this file
     would never run and the inline watchdog in index.html says
     so on screen instead). The environment line (WebGL2 + user
     agent) is recorded now too — initTracking refreshes it. */
  diagSteps.push({ id: 'module', label: 'تحميل مكتبات التطبيق', state: 'ok', ms: Math.round(performance.now()), info: '', t0: 0 });
  diagRender();
  let bootWebgl2 = false;
  try { bootWebgl2 = !!document.createElement('canvas').getContext('webgl2'); } catch (e) { /* no webgl2 */ }
  diagNote('env', 'بيئة التشغيل', `WebGL2: ${bootWebgl2 ? 'متاح' : 'غير متاح'} · ${navigator.userAgent}`);
  /* The default character is also timeout-guarded (round 4, P0): a
     stalled fetch must never keep the render/step loops — or the
     start button — from coming up. */
  try { await withTimeout(loadCharacter(DEFAULT_CHARACTER, 'alicia'), 12000, 'character'); }
  catch (e) { console.error('default character failed', e); window.__MIRROR.errors.push('char: ' + String(e)); }
  tick();
  stepLoop();
  if (IS_TEST) {
    window.__MIRROR.state = 'test-init';
    /* Round 5 test hook: ?compat=1 boots straight into
       compatibility mode so the CPU-only path is exercised. */
    if (TEST.get('compat') === '1') { compatMode = true; window.__MIRROR.compatMode = true; }
    if (TEST.get('noautostart') === '1') {
      /* Round 7 test hook: stay on the start screen — no camera,
         no tracking — so the pre-start character-load path can be
         exercised exactly as a user meets it (fix7 «load» case). */
    } else try {
      if (TEST.get('video')) await startWithVideoFile(TEST.get('video'));
      else await startWithCamera();
      window.__MIRROR.state = 'running';
    } catch (e) { window.__MIRROR.errors.push('test-start: ' + String(e)); window.__MIRROR.state = 'test-failed'; }
  } else {
    setStatus('الشخصية جاهزة — اضغط «ابدأ» لفتح الكاميرا');
  }
})();
