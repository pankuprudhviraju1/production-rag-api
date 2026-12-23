import { cpSync, mkdirSync } from "node:fs";
import { defineConfig } from "vite";

// Keep PDF rendering, language data and all OCR workers on the app's origin.
// Vite serves these in development and copies them unchanged into dist.
const dest = "public/ocr";
mkdirSync(dest, { recursive: true });
function asset(source, name = source.split("/").pop()) {
  cpSync("node_modules/" + source, dest + "/" + name, { recursive: true });
}
asset("tesseract.js/dist/worker.min.js");
asset("tesseract.js/dist/worker.min.js.LICENSE.txt");
asset("tesseract.js-core/LICENSE", "LICENSE-Tesseract");
for (const variant of ["", "simd-", "relaxedsimd-"])
  asset("tesseract.js-core/tesseract-core-" + variant + "lstm.wasm.js");
asset("@tesseract.js-data/eng/4.0.0_best_int/eng.traineddata.gz");
asset("pdfjs-dist/build/pdf.worker.min.mjs");
asset("pdfjs-dist/wasm");
asset("pdfjs-dist/standard_fonts");
asset("pdfjs-dist/LICENSE", "LICENSE-PDFjs");

export default defineConfig({
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/docs": "http://127.0.0.1:8000",
      "/openapi.json": "http://127.0.0.1:8000",
    },
  },
});
