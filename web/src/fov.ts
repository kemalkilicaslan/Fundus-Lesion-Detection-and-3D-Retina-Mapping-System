// Field-of-view circle, ported from src/retina3d/fov.py. Works on RGBA pixels already reduced to the analysis
// width, so it runs (and is tested) without a canvas.

import type { Fov } from "./geometry";

export interface Pixels {
  data: Uint8ClampedArray | Uint8Array;
  width: number;
  height: number;
}

function median(a: number[]): number {
  const b = [...a].sort((x, y) => x - y), n = b.length;
  return n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2;
}

/** Threshold between the surround and the retina, as in fov.py: darkest corner median + 0.12 x (p99 - it),
 * the step clipped to [8, 30]. */
export function backgroundThreshold(v: Uint8Array, w: number, h: number): number {
  const k = Math.max(4, Math.trunc(0.04 * Math.min(h, w)));
  const corner = (x0: number, y0: number) => {
    const a: number[] = [];
    for (let y = y0; y < y0 + k; y++) for (let x = x0; x < x0 + k; x++) a.push(v[y * w + x]);
    return median(a);
  };
  const bg = Math.min(corner(0, 0), corner(w - k, 0), corner(0, h - k), corner(w - k, h - k));
  const sorted = Float64Array.from(v).sort();
  const pos = 0.99 * (sorted.length - 1), lo = Math.floor(pos), hi = Math.min(lo + 1, sorted.length - 1);
  const p99 = sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo); // numpy's linear interpolation
  return Math.trunc(bg + Math.min(30, Math.max(8, 0.12 * (p99 - bg))));
}

/** Algebraic (Kasa) circle fit with repeated trimming of outliers. */
export function fitCircle(pts: [number, number][], iters = 5): { cx: number; cy: number; r: number; kept: number } {
  let keep = pts.map(() => true);
  let cx = NaN, cy = NaN, r = NaN;
  for (let it = 0; it < iters; it++) {
    const P = pts.filter((_, i) => keep[i]);
    if (P.length < 10) break;
    // normal equations of [x y 1][a b c]^T = -(x^2 + y^2)
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], B = [0, 0, 0];
    for (const [x, y] of P) {
      const row = [x, y, 1], rhs = -(x * x + y * y);
      for (let i = 0; i < 3; i++) {
        B[i] += row[i] * rhs;
        for (let j = 0; j < 3; j++) A[i][j] += row[i] * row[j];
      }
    }
    const [a, b, c] = solve3(A, B);
    cx = -a / 2;
    cy = -b / 2;
    r = Math.sqrt(Math.max(cx * cx + cy * cy - c, 0));
    const d = pts.map(([x, y]) => Math.abs(Math.hypot(x - cx, y - cy) - r));
    const dk = d.filter((_, i) => keep[i]).sort((u, v) => u - v);
    const n = dk.length;
    const med = n % 2 ? dk[(n - 1) / 2] : (dk[n / 2 - 1] + dk[n / 2]) / 2;
    const lim = Math.max(1.5, 3 * 1.4826 * med);
    const next = d.map((v) => v < lim);
    if (next.every((v, i) => v === keep[i])) break;
    keep = next;
  }
  return { cx, cy, r, kept: keep.filter(Boolean).length / Math.max(keep.length, 1) };
}

function solve3(A: number[][], b: number[]): number[] {
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < 3; c++) {
    let p = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < 3; r++) {
      if (r === c) continue;
      const k = M[r][c] / M[c][c];
      for (let j = c; j < 4; j++) M[r][j] -= k * M[c][j];
    }
  }
  return [M[0][3] / M[0][0], M[1][3] / M[1][1], M[2][3] / M[2][2]];
}

function largestComponent(mask: Uint8Array, w: number, h: number): Uint8Array {
  const label = new Int32Array(w * h);
  const stack = new Int32Array(w * h);
  let best = 0, bestSize = 0, next = 0;
  for (let s = 0; s < w * h; s++) {
    if (!mask[s] || label[s]) continue;
    next++;
    let top = 0, size = 0;
    stack[top++] = s;
    label[s] = next;
    while (top) {
      const i = stack[--top];
      size++;
      const x = i % w, y = (i - x) / w;
      const nb = [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, y > 0 ? i - w : -1, y < h - 1 ? i + w : -1];
      for (const j of nb) {
        if (j >= 0 && mask[j] && !label[j]) {
          label[j] = next;
          stack[top++] = j;
        }
      }
    }
    if (size > bestSize) {
      bestSize = size;
      best = next;
    }
  }
  const out = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) out[i] = label[i] === best && best > 0 ? 1 : 0;
  return out;
}

/** Circle of the illuminated retina in the analysis-size pixels, scaled back by 1 / s to the original image. */
export function findFov(px: Pixels, s: number, origW: number, origH: number): Fov {
  const { width: w, height: h, data } = px;
  const v = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) v[i] = Math.max(data[4 * i], data[4 * i + 1], data[4 * i + 2]);
  const t = backgroundThreshold(v, w, h);
  const raw = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) raw[i] = v[i] > t ? 1 : 0;
  const m = largestComponent(raw, w, h);
  const pts: [number, number][] = [];
  for (let y = 0; y < h; y++) {
    let a = -1, b = -1;
    for (let x = 0; x < w; x++) if (m[y * w + x]) { if (a < 0) a = x; b = x; }
    if (a >= 0) pts.push([a, y + 0.5], [b + 1, y + 0.5]);
  }
  for (let x = 0; x < w; x++) {
    let a = -1, b = -1;
    for (let y = 0; y < h; y++) if (m[y * w + x]) { if (a < 0) a = y; b = y; }
    if (a >= 0) pts.push([x + 0.5, a], [x + 0.5, b + 1]);
  }
  const inside = pts.filter(([x, y]) => x > 1 && x < w - 1 && y > 1 && y < h - 1);
  if (inside.length >= 20) {
    const c = fitCircle(inside);
    if (Number.isFinite(c.r) && c.r > 0.2 * Math.min(w, h) && c.kept > 0.5) {
      return { cx: c.cx / s, cy: c.cy / s, r: c.r / s, width: origW, height: origH, fitted: true };
    }
  }
  let sx = 0, sy = 0, n = 0, x0 = w, x1 = 0, y0 = h, y1 = 0;
  for (let i = 0; i < w * h; i++) {
    if (!m[i]) continue;
    const x = i % w, y = (i - x) / w;
    sx += x; sy += y; n++;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  if (!n) return { cx: origW / 2, cy: origH / 2, r: Math.max(origW, origH) / 2, width: origW, height: origH, fitted: false };
  return { cx: sx / n / s, cy: sy / n / s, r: (0.5 * Math.max(x1 - x0, y1 - y0)) / s, width: origW, height: origH, fitted: false };
}

export interface Norm {
  x0: number;
  y0: number;
  side: number;
  size: number;
}

export const normFor = (fov: Fov, size: number): Norm => ({
  x0: Math.round(fov.cx - fov.r),
  y0: Math.round(fov.cy - fov.r),
  side: Math.max(1, Math.round(2 * fov.r)),
  size,
});

export const toOriginal = (nm: Norm, x: number, y: number): [number, number] => [
  (x * nm.side) / nm.size + nm.x0,
  (y * nm.side) / nm.size + nm.y0,
];
