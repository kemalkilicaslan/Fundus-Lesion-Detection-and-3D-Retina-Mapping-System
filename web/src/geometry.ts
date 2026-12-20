// Reduced-eye model, ported line by line from src/retina3d/eye.py. web/test/golden.json (written by
// scripts/make_golden.py) holds Python outputs that these functions must reproduce.
//
// camera frame: x = image right, y = image down, z = into the eye; origin at the nodal point.
// eye frame:    origin at the centre of the retinal sphere, z towards the fovea (posterior pole).

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type Mat3 = [Vec3, Vec3, Vec3]; // row-major
export type Projection = "equidistant" | "gnomonic" | "stereographic";

export interface EyeConfig {
  retina_radius_mm: number;
  nodal_to_retina_mm: number;
  disc_fovea_deg: number;
  projection: Projection;
  fallback_field_deg: number;
  etdrs_mm: number[];
}

export const DEFAULT_EYE: EyeConfig = {
  retina_radius_mm: 12,
  nodal_to_retina_mm: 17,
  disc_fovea_deg: 15.6,
  projection: "equidistant",
  fallback_field_deg: 45,
  etdrs_mm: [1, 3, 6],
};

export interface Fov {
  cx: number;
  cy: number;
  r: number;
  width: number;
  height: number;
  fitted: boolean;
}

export interface EyeModel {
  cx: number;
  cy: number;
  f: number;
  projection: Projection;
  R: number;
  d_n: number;
  Q: Mat3; // camera direction -> eye direction
  laterality: "right" | "left" | null;
  scale_source: "disc_fovea" | "fallback";
  has_fovea: boolean;
  etdrs_mm: number[];
}

const g = {
  equidistant: (x: number) => x,
  gnomonic: (x: number) => Math.atan(x),
  stereographic: (x: number) => 2 * Math.atan(x / 2),
};
const ginv = {
  equidistant: (t: number) => t,
  gnomonic: (t: number) => Math.tan(t),
  stereographic: (t: number) => 2 * Math.tan(t / 2),
};

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: Vec3) => Math.hypot(a[0], a[1], a[2]);
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
const mulMV = (m: Mat3, v: Vec3): Vec3 => [dot(m[0], v), dot(m[1], v), dot(m[2], v)];
const mulMtV = (m: Mat3, v: Vec3): Vec3 => [
  m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
  m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
  m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
];
export const transpose = (m: Mat3): Mat3 => [
  [m[0][0], m[1][0], m[2][0]],
  [m[0][1], m[1][1], m[2][1]],
  [m[0][2], m[1][2], m[2][2]],
];

/** Smallest rotation taking unit vector a onto unit vector b (Rodrigues). */
export function rotationBetween(a: Vec3, b: Vec3): Mat3 {
  const na = norm(a), nb = norm(b);
  const u: Vec3 = [a[0] / na, a[1] / na, a[2] / na];
  const w: Vec3 = [b[0] / nb, b[1] / nb, b[2] / nb];
  const v = cross(u, w);
  const c = dot(u, w);
  if (c < -1 + 1e-12) {
    let axis = cross(u, Math.abs(u[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]);
    const n = norm(axis);
    axis = [axis[0] / n, axis[1] / n, axis[2] / n];
    return [0, 1, 2].map((i) => [0, 1, 2].map((j) => 2 * axis[i] * axis[j] - (i === j ? 1 : 0))) as Mat3;
  }
  const vx: Mat3 = [
    [0, -v[2], v[1]],
    [v[2], 0, -v[0]],
    [-v[1], v[0], 0],
  ];
  const k = 1 / (1 + c);
  const out = [0, 1, 2].map((i) =>
    [0, 1, 2].map((j) => {
      let vv = 0;
      for (let m = 0; m < 3; m++) vv += vx[i][m] * vx[m][j];
      return (i === j ? 1 : 0) + vx[i][j] + vv * k;
    }),
  );
  return out as Mat3;
}

export function cameraRay(p: Vec2, cx: number, cy: number, f: number, projection: Projection): Vec3 {
  const qx = p[0] - cx, qy = p[1] - cy;
  const rho = Math.hypot(qx, qy);
  const theta = g[projection](rho / f);
  const k = rho > 0 ? Math.sin(theta) / rho : 0;
  return [qx * k, qy * k, Math.cos(theta)];
}

function brent(fn: (x: number) => number, a: number, b: number, tol = 1e-9): number {
  // plain bisection refined by secant steps; the function is monotonic on the bracket
  let fa = fn(a), fb = fn(b);
  for (let i = 0; i < 200 && Math.abs(b - a) > tol * Math.max(1, Math.abs(a)); i++) {
    let m = b - (fb * (b - a)) / (fb - fa);
    if (!(m > Math.min(a, b) && m < Math.max(a, b))) m = (a + b) / 2;
    const fm = fn(m);
    if (fm === 0) return m;
    if (Math.sign(fm) === Math.sign(fa)) {
      a = m;
      fa = fm;
    } else {
      b = m;
      fb = fm;
    }
    const mid = (a + b) / 2, fmid = fn(mid);
    if (Math.sign(fmid) === Math.sign(fa)) {
      a = mid;
      fa = fmid;
    } else {
      b = mid;
      fb = fmid;
    }
  }
  return (a + b) / 2;
}

/** f (px / rad) for which the rays of the fovea and the disc are targetDeg apart. */
export function solveFocal(fovea: Vec2, disc: Vec2, cx: number, cy: number, targetDeg: number, projection: Projection): number {
  const target = (targetDeg * Math.PI) / 180;
  const span = Math.hypot(disc[0] - fovea[0], disc[1] - fovea[1]);
  const gap = (f: number) => {
    const a = cameraRay(fovea, cx, cy, f, projection), b = cameraRay(disc, cx, cy, f, projection);
    return Math.acos(clamp(dot(a, b), -1, 1)) - target;
  };
  let lo = span / target / 8, hi = (span / target) * 8;
  while (gap(lo) < 0) lo /= 2;
  while (gap(hi) > 0) hi *= 2;
  return brent(gap, lo, hi, 1e-12);
}

export function buildEye(fov: Fov, cfg: EyeConfig, disc: Vec2 | null, fovea: Vec2 | null): EyeModel {
  const proj = cfg.projection;
  let f: number, source: EyeModel["scale_source"];
  if (disc && fovea) {
    f = solveFocal(fovea, disc, fov.cx, fov.cy, cfg.disc_fovea_deg, proj);
    source = "disc_fovea";
  } else {
    f = fov.r / ginv[proj]((cfg.fallback_field_deg * Math.PI) / 360);
    source = "fallback";
  }
  let Q: Mat3 = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  if (fovea) Q = rotationBetween(cameraRay(fovea, fov.cx, fov.cy, f, proj), [0, 0, 1]);
  const laterality = disc && fovea ? (disc[0] > fovea[0] ? "right" : "left") : null;
  return {
    cx: fov.cx, cy: fov.cy, f, projection: proj, R: cfg.retina_radius_mm,
    d_n: cfg.nodal_to_retina_mm - cfg.retina_radius_mm, Q, laterality, scale_source: source,
    has_fovea: fovea !== null, etdrs_mm: [...cfg.etdrs_mm],
  };
}

export function eyeRay(eye: EyeModel, p: Vec2): Vec3 {
  return mulMV(eye.Q, cameraRay(p, eye.cx, eye.cy, eye.f, eye.projection));
}

export function toSphere(eye: EyeModel, p: Vec2): Vec3 {
  const d = eyeRay(eye, p);
  const N: Vec3 = [0, 0, -eye.d_n];
  const nd = dot(N, d);
  const t = -nd + Math.sqrt(nd * nd - dot(N, N) + eye.R * eye.R);
  return [N[0] + t * d[0], N[1] + t * d[1], N[2] + t * d[2]];
}

export function toImage(eye: EyeModel, P: Vec3): Vec2 {
  const v: Vec3 = [P[0], P[1], P[2] + eye.d_n];
  const n = norm(v);
  const u = mulMtV(eye.Q, [v[0] / n, v[1] / n, v[2] / n]);
  const theta = Math.atan2(Math.hypot(u[0], u[1]), u[2]);
  const phi = Math.atan2(u[1], u[0]);
  const rho = eye.f * ginv[eye.projection](theta);
  return [eye.cx + rho * Math.cos(phi), eye.cy + rho * Math.sin(phi)];
}

export function eccentricityDeg(eye: EyeModel, p: Vec2): number {
  const d = eyeRay(eye, p);
  return (Math.atan2(Math.hypot(d[0], d[1]), d[2]) * 180) / Math.PI; // atan2: exact near 0, unlike acos
}

export function arcMm(eye: EyeModel, a: Vec3, b: Vec3): number {
  return eye.R * Math.atan2(norm(cross(a, b)), dot(a, b));
}

export const foveaDistanceMm = (eye: EyeModel, P: Vec3) => arcMm(eye, P, [0, 0, eye.R]);

export function fieldDeg(eye: EyeModel, radiusPx: number): number {
  return (2 * g[eye.projection](radiusPx / eye.f) * 180) / Math.PI;
}

export function discDiameterMm(eye: EyeModel, c: Vec2, dPx: number): number {
  const h = dPx / 2;
  const p = [[c[0] - h, c[1]], [c[0] + h, c[1]], [c[0], c[1] - h], [c[0], c[1] + h]].map((q) => toSphere(eye, q as Vec2));
  return (arcMm(eye, p[0], p[1]) + arcMm(eye, p[2], p[3])) / 2;
}

const QUADRANTS = ["nasal", "superior", "temporal", "inferior"];
export const REGIONS = ["center", ...["inner", "outer"].flatMap((r) => QUADRANTS.map((q) => `${r}_${q}`)), "outside"];

/** ETDRS subfield: centre, inner / outer ring x 4 quadrants, or outside (null without a fovea). */
export function region(eye: EyeModel, P: Vec3): string | null {
  if (!eye.has_fovea || eye.laterality === null) return null;
  const s = foveaDistanceMm(eye, P);
  const nasal = eye.laterality === "right" ? 1 : -1;
  const az = (Math.atan2(-P[1], nasal * P[0]) * 180) / Math.PI;
  const q = QUADRANTS[Math.floor((((az + 45) % 360) + 360) % 360 / 90)];
  const [d0, d1, d2] = eye.etdrs_mm.map((d) => d / 2);
  if (s <= d0) return "center";
  if (s <= d1) return `inner_${q}`;
  if (s <= d2) return `outer_${q}`;
  return "outside";
}

/** Points (eye frame) of a circle of the given diameter around the fovea, drawn on the retina. */
export function ringSphere(eye: EyeModel, diameterMm: number, n = 120): Vec3[] {
  const a = diameterMm / 2 / eye.R;
  return Array.from({ length: n }, (_, i) => {
    const t = (2 * Math.PI * i) / n;
    return [eye.R * Math.sin(a) * Math.cos(t), eye.R * Math.sin(a) * Math.sin(t), eye.R * Math.cos(a)] as Vec3;
  });
}

export const ringImage = (eye: EyeModel, diameterMm: number, n = 120) => ringSphere(eye, diameterMm, n).map((P) => toImage(eye, P));
