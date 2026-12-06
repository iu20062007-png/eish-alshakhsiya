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
  face: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
  hand: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
};
const DEFAULT_CHARACTER = 'assets/avatars/alicia.vrm';

/* ---------------- DOM ---------------- */
const $ = (id) => document.getElementById(id);
const stageEl = $('stage'), statusEl = $('statusLine'), progressEl = $('loadProgress');
const pipVideo = $('pip'), pipWrap = $('pipWrap');
const overlay = $('startOverlay');
const badgeBody = $('badgeBody'), badgeFace = $('badgeFace'), badgeHands = $('badgeHands'), badgeFps = $('badgeFps');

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
};
window.addEventListener('error', (e) => window.__MIRROR.errors.push(String(e.message || e.error || e)));
window.addEventListener('unhandledrejection', (e) => window.__MIRROR.errors.push('rejection: ' + String(e.reason)));

/* ============================================================
   THREE.JS SCENE
   ============================================================ */
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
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

class Rig {
  constructor(root) {
    this.root = root;
    this.kind = 'glb';
    this.vrm = null;
    this.bones = new Map();       // canonical name -> Object3D
    this.restPos = new Map();     // canonical name -> Vector3 (rest position)
    this.morphs = new Map();      // morph name -> [{mesh, index}]
    this.exprCurrent = new Map(); // smoothed expression values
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
  setExpression(name, value, lerpAmt = 0.4) {
    const cur = this.exprCurrent.get(name) || 0;
    const next = cur + (value - cur) * lerpAmt;
    this.exprCurrent.set(name, next);
    this.setExpressionRaw(name, next);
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

function finishLoad(rig, statusText) {
  if (currentRig) { scene.remove(currentRig.root); }
  // frame the character: feet on the ground, ~full body in view
  rig.root.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.frustumCulled = false; } });
  const box = new THREE.Box3().setFromObject(rig.root);
  rig.root.position.y -= box.min.y;
  scene.add(rig.root);
  currentRig = rig;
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
    if (vrm.lookAt) {
      rig.lookTarget = new THREE.Object3D();
      rig.lookTarget.position.set(0, 1.45, 2.5);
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
    if (u0.startsWith('blob:') || u0.startsWith('data:')) return url;
    let u = u0;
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

/* Unpack a .zip in the browser: find the model (.vrm/.glb/.fbx) and turn
   every other entry (textures…) into a blob URL the loaders can resolve
   by relative path or bare file name. Returns null when no model inside. */
async function extractFromZip(file) {
  if (!window.JSZip) throw new Error('JSZip غير محمّلة');
  const zip = await window.JSZip.loadAsync(file);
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
    const extracted = await extractFromZip(file);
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

function rigRotation(rig, boneName, rotation, dampener = 1, lerpAmt = 0.3) {
  const node = rig.getBone(boneName);
  if (!node || !rotation) return;
  _e.set(rotation.x * dampener, rotation.y * dampener, rotation.z * dampener);
  _q.setFromEuler(_e);
  node.quaternion.slerp(_q, lerpAmt);
}

const POSE_BONE_MAP = [
  ['RightUpperArm', 'rightUpperArm'], ['RightLowerArm', 'rightLowerArm'], ['RightHand', 'rightHand'],
  ['LeftUpperArm', 'leftUpperArm'], ['LeftLowerArm', 'leftLowerArm'], ['LeftHand', 'leftHand'],
  ['RightUpperLeg', 'rightUpperLeg'], ['RightLowerLeg', 'rightLowerLeg'], ['RightFoot', 'rightFoot'],
  ['LeftUpperLeg', 'leftUpperLeg'], ['LeftLowerLeg', 'leftLowerLeg'], ['LeftFoot', 'leftFoot'],
];

function applyPose(rig, rp) {
  if (!rp) return;
  rigRotation(rig, 'hips', rp.Hips?.rotation, 0.7, 0.25);
  rigRotation(rig, 'spine', rp.Spine, 0.45, 0.3);
  rigRotation(rig, 'chest', rp.Chest, 0.3, 0.3);
  for (const [kName, bone] of POSE_BONE_MAP) rigRotation(rig, bone, rp[kName], 1, 0.35);
  // hips translation (rest-relative, damped + clamped so the character stays on stage)
  const hips = rig.getBone('hips'), rest = rig.restPos.get('hips');
  if (hips && rest && rp.Hips?.position) {
    const p = rp.Hips.position;
    _v.set(
      rest.x + THREE.MathUtils.clamp(-p.x * 0.6, -0.35, 0.35),
      rest.y + THREE.MathUtils.clamp(p.y * 0.6, -0.3, 0.3),
      rest.z + THREE.MathUtils.clamp(-p.z * 0.6, -0.35, 0.35)
    );
    hips.position.lerp(_v, 0.1);
  }
}

function applyHands(rig, riggedHand, sidePrefix) {
  if (!riggedHand) return;
  for (const key of Object.keys(riggedHand)) {
    // Kalidokit keys look like "RightIndexProximal" — map to VRM "rightIndexProximal"
    const bone = key.charAt(0).toLowerCase() + key.slice(1);
    if (bone.startsWith(sidePrefix)) rigRotation(rig, bone, riggedHand[key], 1, 0.45);
  }
}

/* Face channels -> rig expressions.
   Canonical channels are computed from MediaPipe blendshapes + Kalidokit face. */
const clamp01 = (v) => Math.max(0, Math.min(1, v || 0));
function applyFace(rig, channels, headRot) {
  if (headRot) {
    rigRotation(rig, 'neck', headRot, 0.35, 0.3);
    rigRotation(rig, 'head', headRot, 0.75, 0.35);
  }
  const c = channels;
  const set = (name, v, amt) => { if (rig.hasExpression(name)) rig.setExpression(name, clamp01(v), amt); };

  if (rig.kind === 'vrm') {
    if (rig.hasExpression('blinkLeft') || rig.hasExpression('blinkRight')) {
      set('blinkLeft', c.blinkL, 0.55); set('blinkRight', c.blinkR, 0.55);
    } else set('blink', Math.max(c.blinkL, c.blinkR), 0.55);
    set('aa', Math.max(c.mouthA, c.jaw * 0.9), 0.5);
    set('ih', c.mouthI, 0.45); set('ee', c.mouthE, 0.45);
    set('oh', c.mouthO, 0.45); set('ou', Math.max(c.mouthU, c.cheekPuff * 0.7), 0.45);
    set('happy', c.smile * 1.15 - c.frown * 0.7 - c.browDown * 0.3, 0.3);
    set('angry', c.browDown * 0.85 + c.noseSneer * 0.5 - c.smile * 0.6, 0.3);
    set('sad', c.frown * 0.6 + c.browUp * 0.35 - c.smile * 0.7, 0.3);
    set('surprised', c.eyeWide * 0.7 + c.browUp * 0.5 + c.jaw * 0.25, 0.3);
    set('relaxed', c.squint * 0.45 + c.smile * 0.25, 0.25);
  } else {
    // GLB with ARKit-named morph targets: drive them directly
    set('eyeBlinkLeft', c.blinkL, 0.55); set('eyeBlinkRight', c.blinkR, 0.55);
    set('jawOpen', c.jaw, 0.5);
    set('mouthSmileLeft', c.smile, 0.35); set('mouthSmileRight', c.smile, 0.35);
    set('mouthFrownLeft', c.frown, 0.3); set('mouthFrownRight', c.frown, 0.3);
    set('browDownLeft', c.browDown, 0.3); set('browDownRight', c.browDown, 0.3);
    set('browInnerUp', c.browUp, 0.3);
    set('eyeWideLeft', c.eyeWide, 0.3); set('eyeWideRight', c.eyeWide, 0.3);
    set('eyeSquintLeft', c.squint, 0.3); set('eyeSquintRight', c.squint, 0.3);
    set('noseSneerLeft', c.noseSneer, 0.3); set('noseSneerRight', c.noseSneer, 0.3);
    set('cheekPuff', c.cheekPuff, 0.3);
  }
  // pupils -> look target
  if (rig.lookTarget && c.pupil) {
    rig.lookTarget.position.set(c.pupil.x * 0.7, 1.45 - c.pupil.y * 0.45, 2.5);
  }
}

/* Idle pose: arms resting down + gentle breathing + auto blink,
   used whenever tracking is not actively driving the rig. */
const _qi = new THREE.Quaternion();
function idlePose(rig, t) {
  const targets = [
    // signs verified empirically against the VRM normalized rig (see STATUS.md):
    // negative z on the left upper arm raised it UP, so down = +z there, mirrored on the right.
    ['leftUpperArm', 0, 0, 1.25], ['rightUpperArm', 0, 0, -1.25],
    ['leftLowerArm', -0.18, 0, 0.12], ['rightLowerArm', -0.18, 0, -0.12],
    ['leftHand', 0, 0, 0.08], ['rightHand', 0, 0, -0.08],
  ];
  for (const [bone, x, y, z] of targets) {
    const node = rig.getBone(bone); if (!node) continue;
    _e.set(x, y, z); _qi.setFromEuler(_e);
    node.quaternion.slerp(_qi, 0.06);
  }
  const breathe = Math.sin(t * 1.6) * 0.02;
  rigRotation(rig, 'spine', { x: breathe, y: 0, z: 0 }, 1, 0.05);
  rigRotation(rig, 'head', { x: Math.sin(t * 0.7) * 0.03, y: Math.sin(t * 0.45) * 0.06, z: 0 }, 1, 0.05);
}

/* ============================================================
   MEDIAPIPE PIPELINE
   ============================================================ */
let poseLandmarker = null, faceLandmarker = null, handLandmarker = null;
let sourceVideo = null;         // <video> feeding frames (camera or test file)
const flipCanvas = document.createElement('canvas');
const flipCtx = flipCanvas.getContext('2d', { willReadFrequently: false });
let running = false, lastTs = 0, frameCount = 0, fpsEMA = 30;
let lastPoseTime = 0, lastFaceTime = 0;

async function createLandmarkers(delegate) {
  const vision = await FilesetResolver.forVisionTasks(MP_WASM);
  const mk = async (Cls, url, extra) => Cls.createFromOptions(vision, {
    baseOptions: { modelAssetPath: url, delegate },
    runningMode: 'VIDEO', ...extra,
  });
  const [p, f, h] = await Promise.all([
    mk(PoseLandmarker, MODEL_URLS.pose, { numPoses: 1 }),
    mk(FaceLandmarker, MODEL_URLS.face, {
      numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
    }),
    mk(HandLandmarker, MODEL_URLS.hand, { numHands: 2 }),
  ]);
  return { p, f, h };
}

async function initTracking() {
  try {
    ({ p: poseLandmarker, f: faceLandmarker, h: handLandmarker } = await createLandmarkers('GPU'));
    window.__MIRROR.delegate = 'GPU';
  } catch (e) {
    console.warn('GPU delegate failed, falling back to CPU:', e);
    ({ p: poseLandmarker, f: faceLandmarker, h: handLandmarker } = await createLandmarkers('CPU'));
    window.__MIRROR.delegate = 'CPU';
  }
}

function drawFlippedFrame() {
  const w = sourceVideo.videoWidth, h = sourceVideo.videoHeight;
  if (!w) return false;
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

let latestSample = null;
function runInference(now) {
  const rig = currentRig;
  let poseFound = false, faceFound = false, handsFound = 0;

  /* ---- pose ---- */
  let riggedPose = null;
  try {
    const res = poseLandmarker.detectForVideo(flipCanvas, now);
    if (res?.landmarks?.length && res?.worldLandmarks?.length) {
      poseFound = true; window.__MIRROR.counts.pose++;
      if (rig) {
        riggedPose = Kalidokit.Pose.solve(res.worldLandmarks[0], res.landmarks[0], {
          runtime: 'mediapipe',
          imageSize: { width: flipCanvas.width, height: flipCanvas.height },
          enableLegs: true,
        });
        applyPose(rig, riggedPose);
      }
    }
  } catch (e) { /* transient inference errors are non-fatal */ }

  /* ---- face ---- */
  let bs = {};
  try {
    const res = faceLandmarker.detectForVideo(flipCanvas, now);
    if (res?.faceLandmarks?.length) {
      faceFound = true; window.__MIRROR.counts.face++;
      bs = blendDict(res);
      if (rig) {
        const lmCopy = res.faceLandmarks[0].map((p) => ({ ...p })); // Kalidokit scales in place
        const rf = Kalidokit.Face.solve(lmCopy, {
          runtime: 'mediapipe',
          imageSize: { width: flipCanvas.width, height: flipCanvas.height },
          smoothBlink: true,
        });
        if (rf) {
          const g = (n) => bs[n] || 0;
          applyFace(rig, {
            blinkL: bs.eyeBlinkLeft !== undefined ? g('eyeBlinkLeft') : 1 - rf.eye.l,
            blinkR: bs.eyeBlinkRight !== undefined ? g('eyeBlinkRight') : 1 - rf.eye.r,
            jaw: g('jawOpen'),
            mouthA: rf.mouth.shape.A, mouthI: rf.mouth.shape.I, mouthU: rf.mouth.shape.U,
            mouthE: rf.mouth.shape.E, mouthO: rf.mouth.shape.O,
            smile: (g('mouthSmileLeft') + g('mouthSmileRight')) / 2,
            frown: (g('mouthFrownLeft') + g('mouthFrownRight')) / 2,
            browDown: (g('browDownLeft') + g('browDownRight')) / 2,
            browUp: g('browInnerUp'),
            eyeWide: (g('eyeLookUpLeft') * 0 + g('eyeWideLeft') + g('eyeWideRight')) / 2,
            squint: (g('eyeSquintLeft') + g('eyeSquintRight')) / 2,
            noseSneer: (g('noseSneerLeft') + g('noseSneerRight')) / 2,
            cheekPuff: g('cheekPuff'),
            pupil: rf.pupil,
          }, rf.head);
        }
      }
    }
  } catch (e) { /* non-fatal */ }

  /* ---- hands (every other frame) ---- */
  if (frameCount % 2 === 0) {
    try {
      const res = handLandmarker.detectForVideo(flipCanvas, now);
      if (res?.landmarks?.length) {
        handsFound = res.landmarks.length; window.__MIRROR.counts.hands++;
        if (rig) {
          for (let i = 0; i < res.landmarks.length; i++) {
            const side = res.handedness?.[i]?.[0]?.categoryName; // 'Left' | 'Right'
            if (!side) continue;
            const riggedHand = Kalidokit.Hand.solve(res.landmarks[i], side);
            applyHands(rig, riggedHand, side === 'Left' ? 'left' : 'right');
          }
        }
      }
    } catch (e) { /* non-fatal */ }
  }

  if (poseFound) lastPoseTime = performance.now();
  if (faceFound) lastFaceTime = performance.now();

  latestSample = {
    t: Math.round(performance.now()), poseFound, faceFound, handsFound,
    raw: {
      jawOpen: bs.jawOpen || 0, eyeBlinkLeft: bs.eyeBlinkLeft || 0,
      mouthSmile: ((bs.mouthSmileLeft || 0) + (bs.mouthSmileRight || 0)) / 2,
      browInnerUp: bs.browInnerUp || 0,
    },
    rig: rig ? snapshotRig(rig) : null,
  };
  return { poseFound, faceFound, handsFound };
}

function snapshotRig(rig) {
  const bone = (n) => {
    const b = rig.getBone(n); if (!b) return null;
    const e = new THREE.Euler().setFromQuaternion(b.quaternion, 'XYZ');
    return [+e.x.toFixed(3), +e.y.toFixed(3), +e.z.toFixed(3)];
  };
  const expr = (n) => rig.hasExpression(n) ? +(rig.exprCurrent.get(n) || 0).toFixed(3) : null;
  return {
    hips: bone('hips'), spine: bone('spine'), head: bone('head'),
    rightUpperArm: bone('rightUpperArm'), leftUpperArm: bone('leftUpperArm'),
    rightLowerArm: bone('rightLowerArm'), leftLowerArm: bone('leftLowerArm'),
    rightIndexProximal: bone('rightIndexProximal'),
    expr: {
      blink: expr('blink'), blinkLeft: expr('blinkLeft'), aa: expr('aa'),
      happy: expr('happy'), angry: expr('angry'), surprised: expr('surprised'),
    },
  };
}

/* ============================================================
   MAIN LOOP
   ============================================================ */
const clock = new THREE.Clock();
let lastBadgeUpdate = 0, lastSamplePush = 0, autoBlinkAt = 0, nextBlink = 2000;

function tick() {
  requestAnimationFrame(tick);
  const dt = Math.min(clock.getDelta(), 0.05);
  const t = clock.elapsedTime;
  const rig = currentRig;

  if (running && sourceVideo && sourceVideo.readyState >= 2 && !sourceVideo.paused) {
    if (drawFlippedFrame()) {
      const now = Math.max(performance.now(), lastTs + 1);
      lastTs = now;
      const found = runInference(now);
      frameCount++;
      if (dt > 0) fpsEMA = fpsEMA * 0.95 + (1 / dt) * 0.05;

      if (now - lastBadgeUpdate > 400) {
        lastBadgeUpdate = now;
        setBadge(badgeBody, found.poseFound ? 'الجسم: يُتتبَّع ✔' : 'الجسم: غير ظاهر', found.poseFound);
        setBadge(badgeFace, found.faceFound ? 'الوجه: يُتتبَّع ✔' : 'الوجه: غير ظاهر', found.faceFound);
        setBadge(badgeHands, `اليدان: ${found.handsFound}`, found.handsFound > 0);
        setBadge(badgeFps, `${Math.round(fpsEMA)} إطار/ث`, null);
        setStatus(found.poseFound || found.faceFound
          ? 'الشخصية تقلّدك الآن 🪞'
          : 'الكاميرا شغّالة — قرّب بوجهك وجسمك للكاميرا');
      }
      if (IS_TEST && now - lastSamplePush > 400 && latestSample) {
        lastSamplePush = now;
        window.__MIRROR.samples.push(latestSample);
      }
      // person left the frame for a while -> relax back to idle instead of freezing mid-pose
      if (performance.now() - lastPoseTime > 1500 && performance.now() - lastFaceTime > 1500 && rig) {
        idlePose(rig, t);
      }
    }
  } else if (rig) {
    // idle life when not tracking
    idlePose(rig, t);
    // auto blink
    if (performance.now() > nextBlink) { autoBlinkAt = performance.now(); nextBlink = performance.now() + 1800 + Math.random() * 2600; }
    const bl = performance.now() - autoBlinkAt;
    const blinkVal = bl < 220 ? Math.sin((bl / 220) * Math.PI) : 0;
    if (rig.hasExpression('blink')) rig.setExpression('blink', blinkVal, 0.8);
    if (rig.hasExpression('blinkLeft')) { rig.setExpression('blinkLeft', blinkVal, 0.8); rig.setExpression('blinkRight', blinkVal, 0.8); }
  }

  if (rig) rig.update(dt);
  renderer.render(scene, camera);
}

/* ============================================================
   START / SOURCES / UI
   ============================================================ */
async function startWithCamera() {
  setProgress('جارٍ تحميل نماذج التتبع (مرة واحدة)…');
  await initTracking();
  setProgress('جارٍ فتح الكاميرا…');
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
    audio: false,
  });
  pipVideo.srcObject = stream;
  await pipVideo.play();
  sourceVideo = pipVideo;
  pipWrap.hidden = false;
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
  catch (e) { console.error(e); setStatus('⚠️ ما قدرنا نقرا هالملف — تأكد إنه VRM أو GLB أو FBX أو ZIP صالح'); }
}
fileInput.addEventListener('change', () => { if (fileInput.files[0]) pickCharacter(fileInput.files[0]); fileInput.value = ''; });
$('btnLoadChar').addEventListener('click', () => fileInput.click());
$('btnLoadChar2').addEventListener('click', () => fileInput.click());
$('btnTogglePip').addEventListener('click', () => { pipWrap.hidden = !pipWrap.hidden; });
$('btnResetPose').addEventListener('click', () => {
  if (!currentRig) return;
  for (const [name, node] of currentRig.bones) node.quaternion.identity();
  for (const [name, pos] of currentRig.restPos) currentRig.bones.get(name)?.position.copy(pos);
  for (const name of [...currentRig.exprCurrent.keys()]) currentRig.setExpressionRaw(name, 0);
  currentRig.exprCurrent.clear();
});

/* test hooks for the loader harness (same spirit as __MIRROR above) */
if (IS_TEST) {
  window.__MIRROR.loadCharacterFile = loadCharacterFile;
  window.__MIRROR.extractFromZip = extractFromZip;
}

/* boot: default character + render loop; test mode auto-starts */
(async () => {
  try { await loadCharacter(DEFAULT_CHARACTER, 'alicia'); }
  catch (e) { console.error('default character failed', e); window.__MIRROR.errors.push('char: ' + String(e)); }
  tick();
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
