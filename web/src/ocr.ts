import type { Worker as OCRWorker } from "tesseract.js";
import type { PDFPageProxy } from "pdfjs-dist";

export type Scan = {
  filename: string;
  pages: string[];
  ocr_pages: number[];
};
type Progress = (message: string) => void;

const assets = new URL("/ocr/", location.origin).href;
const unreadable =
  "No readable text found. Try a sharper, upright scan with printed English text.";
const invalid = "Choose a PDF or a PNG, JPEG, WebP, BMP or AVIF image.";

// Bound the raster surface, process one page at a time and release each canvas.
function surface(width: number, height: number, zoom: number) {
  const scale = Math.min(
    zoom,
    3200 / Math.max(width, height),
    Math.sqrt(5_000_000 / (width * height)),
  );
  if (!Number.isFinite(scale) || scale <= 0 || !(width > 0 && height > 0))
    throw new Error("This page has invalid dimensions.");
  const canvas = document.createElement("canvas");
  canvas.width = Math.ceil(width * scale);
  canvas.height = Math.ceil(height * scale);
  return { canvas, scale };
}

async function image(file: File) {
  const bitmap = await createImageBitmap(file).catch(() => {
    throw new Error(
      "Could not open this image. Try exporting it as PNG or JPEG.",
    );
  });
  try {
    const { width, height } = bitmap;
    const zoom = Math.max(1, Math.min(3, 1800 / Math.max(width, height)));
    const { canvas } = surface(width, height, zoom);
    const context = canvas.getContext("2d", { alpha: false })!;
    context.fillStyle = "white";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.imageSmoothingQuality = "high";
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return canvas;
  } finally {
    bitmap.close();
  }
}

async function raster(page: PDFPageProxy) {
  const { width, height } = page.getViewport({ scale: 1 });
  const { canvas, scale } = surface(width, height, 3);
  await page.render({
    canvas,
    viewport: page.getViewport({ scale }),
    background: "white",
  }).promise;
  return canvas;
}

async function openPDF(file: File) {
  const { getDocument, GlobalWorkerOptions } = await import("pdfjs-dist");
  GlobalWorkerOptions.workerSrc = assets + "pdf.worker.min.mjs";
  return getDocument({
    data: await file.arrayBuffer(),
    maxImageSize: 40_000_000,
    canvasMaxAreaInBytes: 32_000_000,
    wasmUrl: assets + "wasm/",
    standardFontDataUrl: assets + "standard_fonts/",
    disableWorkerRendering: true,
  });
}

// The original remains in this browser tab. Render just the cited page on demand.
export async function preview(file: File, number: number) {
  if (!/\.pdf$/i.test(file.name)) return image(file);
  const task = await openPDF(file);
  try {
    const doc = await task.promise;
    return await raster(await doc.getPage(number));
  } finally {
    await task.destroy();
  }
}

// Keep native text on mixed documents and preserve visual line breaks for forms.
async function nativeText(page: PDFPageProxy) {
  const { items } = await page.getTextContent();
  let result = "";
  for (const item of items) {
    if (!("str" in item)) continue;
    if (item.str && result && !/\s$/.test(result) && !/^\s/.test(item.str))
      result += " ";
    result += item.str;
    if (item.hasEOL) result += "\n";
  }
  return result.trim();
}

// Race worker operations against cancellation and timeouts. The caller owns
// the worker and releases it in finally, including on failed recognition.
async function bounded<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
  signal.throwIfAborted();
  let timer: number | undefined;
  let cancel: () => void;
  const stop = new Promise<never>((_, reject) => {
    cancel = () => reject(signal.reason);
    signal.addEventListener("abort", cancel, { once: true });
    timer = window.setTimeout(
      () =>
        reject(
          new Error("Reading took too long. Try a smaller or clearer scan."),
        ),
      90000,
    );
  });
  try {
    return await Promise.race([work, stop]);
  } finally {
    window.clearTimeout(timer);
    signal.removeEventListener("abort", cancel!);
  }
}

export async function scan(
  file: File,
  progress: Progress,
  signal: AbortSignal,
): Promise<Scan | null> {
  const pdf = /\.pdf$/i.test(file.name);
  if (!pdf && !/\.(png|jpe?g|webp|bmp|avif)$/i.test(file.name))
    throw new Error(invalid);
  if (!file.size) throw new Error(unreadable);
  const pages: string[] = [];
  const ocr_pages: number[] = [];
  let worker: OCRWorker | undefined;
  let label = "";
  async function read(
    canvas: HTMLCanvasElement,
    number: number,
    total: number,
  ) {
    try {
      signal.throwIfAborted();
      if (!worker) {
        progress("Preparing text recognition…");
        const { createWorker, OEM, PSM } = await import("tesseract.js");
        signal.throwIfAborted();
        const loading = createWorker("eng", OEM.LSTM_ONLY, {
          corePath: assets,
          langPath: assets,
          workerPath: assets + "worker.min.js",
          workerBlobURL: false,
          cacheMethod: "none",
          logger({ status, progress: ratio }) {
            if (status === "recognizing text" && !signal.aborted)
              progress(label + " · " + Math.round(100 * ratio) + "%");
          },
          errorHandler() {
            /* Report errors through the upload UI. */
          },
        });
        try {
          worker = await bounded(loading, signal);
        } catch (error) {
          void loading.then((w) => w.terminate()).catch(() => {});
          throw error;
        }
        await bounded(
          worker.setParameters({
            tessedit_pageseg_mode: PSM.SINGLE_BLOCK,
            user_defined_dpi: "220",
            preserve_interword_spaces: "1",
          }),
          signal,
        );
      }
      label = pdf ? "Reading page " + number + " of " + total : "Reading image";
      progress(label);
      const { data } = await bounded(
        worker.recognize(canvas, { rotateAuto: true }),
        signal,
      );
      const text = data.text.trim();
      if (data.confidence < 40 || !/[\p{L}\p{N}]{2}/u.test(text)) return "";
      return text;
    } finally {
      canvas.width = canvas.height = 0;
    }
  }

  try {
    if (!pdf) {
      pages.push(await read(await image(file), 1, 1));
      ocr_pages.push(1);
    } else {
      const { OPS } = await import("pdfjs-dist");
      signal.throwIfAborted();
      const task = await openPDF(file);
      try {
        const doc = await bounded(task.promise, signal);
        if (doc.numPages > 100)
          throw new Error("Upload a PDF with at most 100 pages.");
        for (let n = 1; n <= doc.numPages; ++n) {
          signal.throwIfAborted();
          progress("Checking page " + n + " of " + doc.numPages);
          const page = await bounded(doc.getPage(n), signal);
          try {
            const native = await bounded(nativeText(page), signal);
            let text = native;
            // Scans often include a short selectable header or page number.
            if (native.length < 160) {
              const ops = await bounded(page.getOperatorList(), signal);
              const hasImage = ops.fnArray.some(
                (op) =>
                  op === OPS.paintImageXObject ||
                  op === OPS.paintInlineImageXObject ||
                  op === OPS.paintImageMaskXObject ||
                  op === OPS.paintImageXObjectRepeat,
              );
              if (hasImage || (!native && ops.fnArray.length > 0)) {
                const recognized = await read(
                  await bounded(raster(page), signal),
                  n,
                  doc.numPages,
                );
                if (recognized && recognized.length > native.length) {
                  text = recognized;
                  ocr_pages.push(n);
                }
              }
            }
            pages.push(text);
          } finally {
            page.cleanup();
          }
        }
      } finally {
        await task.destroy();
      }
    }
    signal.throwIfAborted();
    if (!pages.some(Boolean)) throw new Error(unreadable);
    // Standard PDFs keep the existing bounded extraction and deduplication path.
    return ocr_pages.length ? { filename: file.name, pages, ocr_pages } : null;
  } catch (error) {
    signal.throwIfAborted();
    if (error instanceof Error) {
      if (error.name === "PasswordException")
        throw new Error("Unlock the PDF before uploading it.");
      if (error.name === "InvalidPDFException")
        throw new Error("Choose a valid PDF file.");
      if (error.name === "Error") throw error;
    }
    throw new Error(
      "Could not read this file. Try a clearer image or an unlocked PDF.",
    );
  } finally {
    await worker?.terminate();
  }
}
