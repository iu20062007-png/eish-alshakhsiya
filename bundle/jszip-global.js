/* JSZip global shim — in the web layout JSZip arrives via a classic
   <script> tag in index.html and app.js reads window.JSZip. In the
   APK bundle there is exactly ONE script, so JSZip is bundled and
   published to window here. Import order in entry.js guarantees this
   module evaluates BEFORE app.js. */
import JSZip from 'jszip';
window.JSZip = JSZip;
