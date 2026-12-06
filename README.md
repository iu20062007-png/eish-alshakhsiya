# مرآة الشخصية — Mirror Character (Stage 1)

A standalone web app, completely separate from the Miraculous website.
Open the camera and a rigged 3D character mirrors you live: body, head,
eyes, mouth, smiles, brows and fingers — all processing happens **on the
device** (MediaPipe in the browser). No video ever leaves the phone.

## Run it

Serve this `app/` folder over HTTPS (camera requires a secure context):

- Easiest: put the folder on GitHub Pages (its own repo) and open the link
  on the phone.
- Or locally: `python3 -m http.server 8000` inside `app/` and open it from
  the same machine (localhost counts as secure). A phone on the same Wi-Fi
  needs a real HTTPS tunnel/host — Pages is simpler.

First visit needs internet once (libraries + tracking models download from
CDN); after that the character file itself is bundled locally.

## What's inside

- `index.html` — the page (Arabic UI)
- `js/app.js` — the whole engine: Three.js + @pixiv/three-vrm rendering,
  MediaPipe Pose/Face/Hand landmarkers, Kalidokit solving
- `assets/avatars/alicia.vrm` — bundled default character
  (Alicia Solid © DWANGO — see `assets/avatars/CHARACTERS.md` for the license)
- «تحميل شخصية» button loads any `.vrm` file (full support) or a `.glb`
  (best-effort: bones/morphs are matched by name — made for future
  factory-generated characters)

## Pinned versions

three 0.170.0 · @pixiv/three-vrm 3.4.0 · kalidokit 1.1.5 ·
@mediapipe/tasks-vision 0.10.14 (models: pose_landmarker_lite,
face_landmarker, hand_landmarker — Google's official model storage).
