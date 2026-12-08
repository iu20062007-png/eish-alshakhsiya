/* عيش الشخصية — service worker
   Caches ONLY the same-origin app shell so Chrome can offer installation
   and the shell loads fast/offline. Cross-origin requests (three.js,
   MediaPipe, Kalidokit CDNs and Google model files) are never intercepted
   or cached — they pass straight to the network exactly as before. */

/* Fix round 5: skipWaiting (install) + clients.claim (activate)
   were already here; the missing half was page-side — index.html
   now reloads ONCE on controllerchange so a fresh build takes
   over on the next visit instead of the user being served the
   old cache («هذا قديم»). Cache bumped to v8 for this round.
   APK shell rebuild (cache v10): the APK entry index-apk.html +
   its single classic bundle js/app.bundle.js join the shell
   list; install settles per file, so on the plain web build a
   missing bundle entry can never break the install.
   Fix round 7 (cache v11): app.js + both HTML entries changed
   (root-motion frame conversion, load-from-start-screen, the
   character picker, the full-rig binding pass) and the built-in
   draconia.vrm joins the shell list next to alicia.vrm.
   Fix round 8 (cache v12): app.js only — the «الكاميرا» button
   now starts the camera (it only toggled an empty preview
   before), start failures name their reason on the status line,
   and a stream that fails its first frame is released. */
const CACHE_NAME = 'eish-alshakhsiya-v12';

const APP_SHELL = [
  './',
  './index.html',
  './index-apk.html',
  './css/style.css',
  './js/app.js',
  './js/app.bundle.js',
  './manifest.webmanifest',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './assets/avatars/alicia.vrm',
  './assets/avatars/draconia.vrm',
  './assets/avatars/CHARACTERS.md'
];

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_NAME);
    // Settle each file independently: one missing file must not break install.
    await Promise.allSettled(APP_SHELL.map((url) => cache.add(url)));
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)));
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', (event) => {
  const request = event.request;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  // Same-origin only. Everything else (CDN libraries, model downloads)
  // falls through to the browser's default network handling untouched.
  if (url.origin !== self.location.origin) return;

  event.respondWith((async () => {
    const cache = await caches.open(CACHE_NAME);
    const cached = await cache.match(request, { ignoreSearch: true });
    if (cached) return cached;
    const response = await fetch(request);
    if (response && response.ok) {
      cache.put(request, response.clone());
    }
    return response;
  })());
});
