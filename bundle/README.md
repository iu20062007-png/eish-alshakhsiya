# APK bundle build

Collapses the app into ONE classic script for the Android WebView
build: `dist/app.bundle.js` (IIFE, no importmap, no `type="module"`).

Why: on Baqer's HyperOS WebView the ES-module/importmap load from
the `appassets` origin never executes (start screen renders, the
inline watchdog fires, `window.__MIRROR` never appears), while
classic scripts run fine. The web version keeps the module layout;
only the APK uses this bundle. Full diagnosis: ../STATUS.md,
"APK SHELL REBUILD" addendum.

## Build

```
npm ci
npm run build        # node build.mjs (esbuild) -> dist/app.bundle.js
```

- Entry: `entry.js` → `jszip-global.js` (publishes `window.JSZip`,
  which the web layout gets from a CDN script tag) → `../app/js/app.js`
  (the unmodified web source).
- Pinned versions match the web importmap exactly (three 0.170.0,
  @pixiv/three-vrm 3.4.0, kalidokit 1.1.5, @mediapipe/tasks-vision
  0.10.14, jszip 3.10.1). `kalidokit` is aliased to
  `dist/kalidokit.es.js`, the file the importmap names.
- NOT bundled (loaded at runtime from local files, paths unchanged):
  the MediaPipe WASM set and the four `.task` models. The APK
  workflow rewrites their URL strings inside the built bundle to
  the vendored local paths, as it did for `app.js` before.

## Verify

Stage the APK layout (see STATUS.md) into `dist-apk/`, then from
`../tests/`:

```
node probe-bundle-boot.js     # plain start screen reaches ready
node run-bundle-tests.js all  # the fix-round-6 suite vs the bundle
```
