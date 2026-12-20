// YOLO26 in the browser with onnxruntime-web (WebGPU when available, WebAssembly otherwise).
// Same decoding as src/retina3d/detect.py: raw head (1, 4 + nc, N) + NMS, or NMS-free head (1, K, 6). Per-class
// score thresholds come from <model>.json next to the model, as in Python.

import * as ort from "onnxruntime-web/webgpu";
import { decode, floorFor, keepAbove } from "./decode";
import type { Box, Dets } from "./tiles";

// Vite bundles the WebAssembly runtime next to the page. GitHub Pages cannot send the cross-origin isolation
// headers that threads need, so WebAssembly runs single-threaded there (WebGPU is unaffected).
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

/** Downloads a model once, so a fallback from WebGPU to WebAssembly reuses the bytes, and reports progress. */
async function download(url: string, onProgress?: (loaded: number, total: number) => void): Promise<Uint8Array> {
  const r = await fetch(url);
  // A missing model is a 404 on a static host and the index page on the Vite dev server.
  if (!r.ok || r.headers.get("content-type")?.startsWith("text/html")) throw new Error(`${url}: not found`);
  if (!r.body || !onProgress) return new Uint8Array(await r.arrayBuffer());
  const total = Number(r.headers.get("content-length")) || 0;
  const parts: Uint8Array[] = [];
  let loaded = 0;
  for (const reader = r.body.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    onProgress(loaded, total);
  }
  const out = new Uint8Array(loaded);
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

export class Detector {
  private constructor(
    private session: ort.InferenceSession,
    readonly imgsz: number,
    readonly floor: number[],
    readonly iou: number,
    readonly backend: string,
  ) {}

  static async load(
    url: string,
    imgsz: number,
    names: readonly string[],
    onProgress?: (loaded: number, total: number) => void,
    conf = 0.25,
    iou = 0.5,
  ): Promise<Detector> {
    const model = await download(url, onProgress);
    let perClass: Record<string, number> = {};
    try {
      const r = await fetch(url.replace(/\.onnx$/, ".json"));
      if (r.ok) perClass = (await r.json()).conf ?? {};
    } catch {
      // no thresholds file (or the dev server answered with a page): one threshold for every class
    }
    const floor = floorFor(names, conf, perClass);
    const tries: string[][] = "gpu" in navigator ? [["webgpu"], ["wasm"]] : [["wasm"]];
    let last: unknown;
    for (const eps of tries) {
      try {
        const s = await ort.InferenceSession.create(model, { executionProviders: eps, graphOptimizationLevel: "all" });
        return new Detector(s, imgsz, floor, iou, eps[0]);
      } catch (e) {
        last = e;
      }
    }
    throw last;
  }

  /** Detections on a square canvas, in its pixels. */
  async run(src: HTMLCanvasElement | OffscreenCanvas): Promise<Dets> {
    const n = this.imgsz;
    const c = new OffscreenCanvas(n, n);
    const ctx = c.getContext("2d", { willReadFrequently: true })!;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(src, 0, 0, n, n);
    const px = ctx.getImageData(0, 0, n, n).data;
    const x = new Float32Array(3 * n * n);
    for (let i = 0; i < n * n; i++) {
      x[i] = px[4 * i] / 255;
      x[n * n + i] = px[4 * i + 1] / 255;
      x[2 * n * n + i] = px[4 * i + 2] / 255;
    }
    const feeds = { [this.session.inputNames[0]]: new ort.Tensor("float32", x, [1, 3, n, n]) };
    const res = await this.session.run(feeds);
    const out = res[this.session.outputNames[0]];
    const d = keepAbove(decode(out.data as Float32Array, out.dims, Math.min(...this.floor), this.iou), this.floor);
    const k = src.width / n;
    d.boxes = d.boxes.map((b) => b.map((v) => v * k) as Box);
    return d;
  }
}
