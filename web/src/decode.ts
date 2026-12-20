// Decoding of YOLO26 ONNX outputs, shared by the detector and the tests (no onnxruntime import here).

import { type Dets, nms } from "./tiles";

export function decode(data: Float32Array, dims: readonly number[], conf: number, iou: number): Dets {
  const out: Dets = { boxes: [], scores: [], cls: [] };
  if (dims.length === 3 && dims[2] === 6) {
    for (let i = 0; i < dims[1]; i++) {
      const o = i * 6;
      if (data[o + 4] >= conf) {
        out.boxes.push([data[o], data[o + 1], data[o + 2], data[o + 3]]);
        out.scores.push(data[o + 4]);
        out.cls.push(Math.round(data[o + 5]));
      }
    }
    return out;
  }
  const [, ch, n] = dims;
  for (let i = 0; i < n; i++) {
    let best = 0, cls = 0;
    for (let c = 4; c < ch; c++) {
      const v = data[c * n + i];
      if (v > best) {
        best = v;
        cls = c - 4;
      }
    }
    if (best < conf) continue;
    const cx = data[i], cy = data[n + i], w = data[2 * n + i], h = data[3 * n + i];
    out.boxes.push([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]);
    out.scores.push(best);
    out.cls.push(cls);
  }
  const k = nms(out, iou);
  return { boxes: k.map((i) => out.boxes[i]), scores: k.map((i) => out.scores[i]), cls: k.map((i) => out.cls[i]) };
}

/** Detections at or above their class's threshold (floor[cls]). */
export function keepAbove(d: Dets, floor: readonly number[]): Dets {
  const k = d.scores.map((_, i) => i).filter((i) => d.scores[i] >= (floor[d.cls[i]] ?? 0));
  return { boxes: k.map((i) => d.boxes[i]), scores: k.map((i) => d.scores[i]), cls: k.map((i) => d.cls[i]) };
}

/** Per-class thresholds from the JSON stored next to a model ({"conf": {name: score}}), default conf. */
export function floorFor(names: readonly string[], conf: number, perClass: Record<string, number> = {}): number[] {
  return names.map((n) => (Number.isFinite(perClass[n]) ? perClass[n] : conf));
}
