// Disc and fovea from detections, and the classical finders; ported from src/retina3d/landmarks.py (see there for
// the method). The classical finders work on the analysis image (about 512 px wide), like the Python ones.

import type { Vec2 } from "./geometry";
import type { Dets } from "./tiles";
import type { Landmarks } from "./types";

export function fromBoxes(d: Dets, names: string[], source = "model"): Landmarks {
  const lm: Landmarks = { disc: null, disc_d: null, disc_conf: null, fovea: null, fovea_conf: null, source: {} };
  for (const target of ["optic disc", "fovea"]) {
    let best = -1;
    d.cls.forEach((c, i) => {
      if (names[c] === target && (best < 0 || d.scores[i] > d.scores[best])) best = i;
    });
    if (best < 0) continue;
    const b = d.boxes[best];
    const centre: Vec2 = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];
    if (target === "optic disc") {
      lm.disc = centre;
      lm.disc_d = (b[2] - b[0] + b[3] - b[1]) / 2;
      lm.disc_conf = d.scores[best];
      lm.source.disc = source;
    } else {
      lm.fovea = centre;
      lm.fovea_conf = d.scores[best];
      lm.source.fovea = source;
    }
  }
  return lm;
}

export function discFoveaDD(lm: Landmarks): number | null {
  if (!lm.disc || !lm.fovea || !lm.disc_d) return null;
  return Math.hypot(lm.disc[0] - lm.fovea[0], lm.disc[1] - lm.fovea[1]) / lm.disc_d;
}

/** Gaussian blur approximated by three separable box blurs (edges clamped); returns a new image. */
export function blur(img: Float32Array, w: number, h: number, sigma: number): Float32Array {
  const r = Math.max(1, Math.round((Math.sqrt(4 * sigma * sigma + 1) - 1) / 2)); // 3 boxes of 2r+1 ~ sigma
  const n = 2 * r + 1;
  const a = Float32Array.from(img), b = new Float32Array(w * h);
  const at = (v: number, hi: number) => Math.min(hi, Math.max(0, v));
  for (let pass = 0; pass < 3; pass++) {
    for (let y = 0; y < h; y++) {
      let acc = 0;
      for (let x = -r; x <= r; x++) acc += a[y * w + at(x, w - 1)];
      for (let x = 0; x < w; x++) {
        b[y * w + x] = acc / n;
        acc += a[y * w + at(x + r + 1, w - 1)] - a[y * w + at(x - r, w - 1)];
      }
    }
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let y = -r; y <= r; y++) acc += b[at(y, h - 1) * w + x];
      for (let y = 0; y < h; y++) {
        a[y * w + x] = acc / n;
        acc += b[at(y + r + 1, h - 1) * w + x] - b[at(y - r, h - 1) * w + x];
      }
    }
  }
  return a;
}

export const DD_PER_FIELD = 0.14; // typical disc diameter / field-of-view diameter
export const DISC_RANGE: [number, number] = [0.1, 0.2]; // accepted disc diameter / field-of-view diameter
export const DISC_STEPS = 16; // levels tried between half height and the peak when the bright region spills over
export const DISC_FILL = 0.5; // a disc fills at least this share of the circle through its farthest pixel
export const typicalDisc = (radius: number) => DD_PER_FIELD * 2 * radius;

function disk(w: number, h: number, c: Vec2, r: number): Uint8Array {
  const m = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) m[y * w + x] = Math.hypot(x + 0.5 - c[0], y + 0.5 - c[1]) < r ? 1 : 0;
  return m;
}

/** Gaussian blur of a inside the mask m only (normalised convolution). */
function maskedBlur(a: Float32Array, m: Uint8Array, w: number, h: number, sigma: number): Float32Array {
  const am = new Float32Array(w * h), mf = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    am[i] = a[i] * m[i];
    mf[i] = m[i];
  }
  const num = blur(am, w, h, sigma), den = blur(mf, w, h, sigma);
  for (let i = 0; i < w * h; i++) num[i] /= Math.max(den[i], 1e-3);
  return num;
}

/** Rows of OpenCV's k x k elliptic structuring element: [dy, half width]. */
function ellipse(k: number): [number, number][] {
  const r = Math.floor(k / 2), rows: [number, number][] = [];
  for (let i = 0; i < k; i++) {
    const dy = i - r;
    rows.push([dy, Math.round(r * Math.sqrt((r * r - dy * dy) / (r * r)))]);
  }
  return rows;
}

function morph(a: Float32Array, w: number, h: number, rows: [number, number][], dilate: boolean): Float32Array {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = dilate ? -Infinity : Infinity;
      for (const [dy, dx] of rows) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let xx = Math.max(0, x - dx); xx <= Math.min(w - 1, x + dx); xx++) {
          const u = a[yy * w + xx];
          if (dilate ? u > v : u < v) v = u;
        }
      }
      out[y * w + x] = v;
    }
  }
  return out;
}

const median = (a: Float32Array) => {
  const b = Float32Array.from(a).sort(), n = b.length;
  return n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2;
};

/** Brightest large blob of lum = mean of red and green inside the field of view: centre and diameter. */
export function classicalDisc(lum: Float32Array, w: number, h: number, centre: Vec2, radius: number): { disc: Vec2; d: number } | null {
  const inside = disk(w, h, centre, 0.92 * radius);
  if (!inside.some((v) => v)) return null;
  const coarse = blur(lum, w, h, Math.max(1, 0.05 * radius));
  let p = -1;
  for (let i = 0; i < w * h; i++) if (inside[i] && (p < 0 || coarse[i] > coarse[p])) p = i;
  const fine = blur(lum, w, h, Math.max(1, 0.01 * radius));
  const vals = new Float32Array(inside.reduce((n, v) => n + v, 0));
  for (let i = 0, j = 0; i < w * h; i++) if (inside[i]) vals[j++] = fine[i];
  const peak = fine[p], med = median(vals), dMax = 2 * radius * DISC_RANGE[1];
  // 8-connected region of fine >= level containing the peak
  const region = (level: number) => {
    const seen = new Uint8Array(w * h), stack = [p], px: number[] = [];
    seen[p] = 1;
    while (stack.length) {
      const i = stack.pop()!, x = i % w, y = (i - x) / w;
      px.push(i);
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx, yy = y + dy, j = yy * w + xx;
          if (xx < 0 || yy < 0 || xx >= w || yy >= h || seen[j] || !inside[j] || fine[j] < level) continue;
          seen[j] = 1;
          stack.push(j);
        }
    }
    let sx = 0, sy = 0;
    for (const i of px) { sx += i % w; sy += Math.floor(i / w); }
    const mx = sx / px.length, my = sy / px.length;
    let far = 0;
    for (const i of px) far = Math.max(far, Math.hypot((i % w) - mx, Math.floor(i / w) - my));
    return { n: px.length, mx, my, fill: px.length / (Math.PI * (far + 0.5) ** 2) };
  };
  // from half height up towards the peak while the region is larger than a disc, until it is disc-sized and round
  // enough (as in landmarks.py)
  let b = region(Math.min(peak, peak - 0.5 * (peak - med)));
  for (let k = 1, first = b; ; k++) {
    if (2 * Math.sqrt(b.n / Math.PI) <= dMax && (k === 1 || b.fill >= DISC_FILL)) break; // fits at once: kept
    if (k === DISC_STEPS) { b = first; break; } // never disc-like: keep the half-height region
    b = region(Math.min(peak, peak - (0.5 - (0.5 * k) / DISC_STEPS) * (peak - med)));
  }
  const n = b.n, sx = b.mx * n, sy = b.my * n;
  const d = Math.min(dMax, Math.max(2 * radius * DISC_RANGE[0], 2 * Math.sqrt(n / Math.PI)));
  return { disc: [sx / n + 0.5, sy / n + 0.5], d };
}

/** Strongest dark blob of the green channel (vessels closed) dd units from the disc, near its horizontal. */
export function classicalFovea(green: Float32Array, w: number, h: number, disc: Vec2, unit: number, centre: Vec2,
                               radius: number, dd: [number, number] = [1.8, 3.4], maxTilt = 30, reach = 0.85): Vec2 | null {
  const m = disk(w, h, centre, 0.97 * radius);
  const rows = ellipse(Math.max(3, Math.round(0.2 * unit) | 1));
  const g = morph(morph(green, w, h, rows, true), w, h, rows, false); // closing removes the vessels
  const wide = maskedBlur(g, m, w, h, unit), narrow = maskedBlur(g, m, w, h, Math.max(1, 0.3 * unit));
  const off = disc[0] - centre[0];
  const sides = Math.abs(off) > 0.15 * radius ? [Math.sign(-off)] : [1, -1];
  const nR = Math.round((dd[1] - dd[0]) / 0.05);
  let best: Vec2 | null = null, bestV = -Infinity;
  for (const side of sides) {
    for (let t = -maxTilt; t <= maxTilt; t += 1) {
      const a = (t * Math.PI) / 180;
      for (let k = 0; k <= nR; k++) {
        const R = (dd[0] + 0.05 * k) * unit;
        const x = disc[0] + side * R * Math.cos(a), y = disc[1] + R * Math.sin(a);
        if (Math.hypot(x - centre[0], y - centre[1]) >= reach * radius || x < 0 || x >= w || y < 0 || y >= h) continue;
        const i = Math.floor(y) * w + Math.floor(x);
        const v = (wide[i] - narrow[i]) / Math.max(wide[i], 1);
        if (v > bestV) {
          bestV = v;
          best = [x, y];
        }
      }
    }
  }
  return best;
}
