/* APK bundle build — esbuild.
   Produces dist/app.bundle.js: a single classic (non-module) IIFE
   script containing app/js/app.js + three + three-vrm + kalidokit
   + @mediapipe/tasks-vision (JS) + jszip.

   Deliberately NOT in the bundle:
   - MediaPipe WASM (wasm/*.wasm + vision_wasm_internal.js): loaded
     at runtime by tasks-vision from the MP_WASM path in app.js.
   - The .task model files: fetched at runtime from MODEL_URLS.
   The APK workflow rewrites those URL strings inside the built
   bundle to the vendored local paths, exactly as it rewrites them
   in app.js today (see STATUS.md, APK shell rebuild addendum).

   'kalidokit' is aliased to dist/kalidokit.es.js — the exact file
   the web importmap names — instead of the package's CJS main. */
import { build } from 'esbuild';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));

await build({
  entryPoints: [path.join(here, 'entry.js')],
  bundle: true,
  format: 'iife',
  platform: 'browser',
  target: ['es2020'],
  alias: {
    kalidokit: path.join(here, 'node_modules/kalidokit/dist/kalidokit.es.js'),
  },
  /* app/js/app.js lives outside this folder; its bare imports
     ('three', '@pixiv/three-vrm', '@mediapipe/tasks-vision')
     resolve from THIS project's node_modules. */
  nodePaths: [path.join(here, 'node_modules')],
  define: { 'process.env.NODE_ENV': '"production"' },
  minify: true,
  sourcemap: false,
  logLevel: 'info',
  outfile: path.join(here, 'dist/app.bundle.js'),
});
console.log('bundle written: dist/app.bundle.js');
