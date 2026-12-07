/* Bundle entry — evaluation order is import order:
   1. jszip-global.js  (sets window.JSZip, app.js's ensureJSZip finds it)
   2. the app itself   (../app/js/app.js, unmodified web source)
   MediaPipe tasks-vision is pulled in by app.js's own import and is
   bundled with everything else; its WASM files are NOT bundled —
   they are loaded at runtime from the path app.js passes to
   FilesetResolver.forVisionTasks (the MP_WASM constant), exactly
   as in the module layout. */
import './jszip-global.js';
import '../app/js/app.js';
