# Bundled characters — license record

## User-loaded characters (via «تحميل شخصية»)

Nothing is bundled beyond Alicia below — users load their own files:
`.vrm` (full support), `.glb` and `.fbx` (best-effort: the skeleton must
exist and its bones are matched by name — Mixamo naming included; ARKit
morph targets drive the face when present, otherwise body/head only),
and `.zip` archives wrapping any of those (auto-extracted in-browser,
textures resolved from inside the archive). Unrigged models display
but do not move. Files are processed locally on the device and never
uploaded anywhere.

## alicia.vrm — "Alicia Solid" (default character)

- **Author / rights holder:** © DWANGO Co., Ltd.
- **Character:** Alicia Solid (ニコニ立体ちゃん / "Niconi 3D-chan"), DWANGO's official
  VRM sample character, distributed to promote the VRM format.
- **Source of this copy:** the UniVRM project's public test-model set
  (`vrm-c/UniVRM`, `Tests/Models/Alicia_vrm-0.51/AliciaSolid_vrm-0.51.vrm`),
  downloaded 2026-12-06.
- **License terms (from the metadata embedded in the file itself):**
  - `allowedUserName`: **Everyone**
  - `commercialUssageName`: **Allow**
  - `violentUssageName`: **Disallow**
  - `sexualUssageName`: **Disallow**
  - `licenseName`: Other → full terms: https://3d.nicovideo.jp/alicia/rule.html
    (the "ニコニ立体ちゃんライセンス" — DWANGO's character license; it grants
    individuals non-exclusive use, commercial or non-commercial, subject to its
    conditions; DWANGO keeps copyright and rights over derivative works).
- **Our use:** a personal, non-violent mirror/avatar app — the character is
  rendered unmodified and driven by the user's own movements. This matches the
  purpose the sample is distributed for (VRM applications). The file is bundled
  only so the app works offline; all rights stay with DWANGO.
- **Technical check (verified 2026-12-06):** VRM 0.x, 55 humanoid bones
  (incl. full finger bones), blendshape groups: A/I/U/E/O visemes, Blink,
  Blink_L, Blink_R, Joy, Angry, Sorrow, Fun, LookUp/Down/Left/Right —
  everything the mirror engine needs.
