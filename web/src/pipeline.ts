// One photograph -> scene, in the browser. Mirrors src/retina3d/pipeline.py; the photo never leaves the page.

import {
  DEFAULT_EYE, type EyeConfig, type EyeModel, type Fov, type Vec2, buildEye, discDiameterMm, eccentricityDeg,
  fieldDeg, foveaDistanceMm, region, toSphere,
} from "./geometry";
import { findFov, normFor, type Norm, toOriginal } from "./fov";
import { classicalDisc, classicalFovea, discFoveaDD, fromBoxes, typicalDisc } from "./landmarks";
import { screen } from "./screening";
import { type Box, type Dets, mergeTiles, tileGrid } from "./tiles";
import { LANDMARKS, LESIONS, type Landmarks, type Lesion, type Scene } from "./types";

export interface Settings {
  eye: EyeConfig;
  fovSize: number;
  analysisWidth: number;
  tile: number;
  minOverlap: number;
  iou: number;
  qc: { disc_mm: [number, number]; disc_fovea_dd: [number, number]; field_deg: [number, number] };
}

export const SETTINGS: Settings = {
  eye: DEFAULT_EYE, fovSize: 1920, analysisWidth: 512, tile: 1024, minOverlap: 128, iou: 0.5,
  qc: { disc_mm: [1.2, 2.6], disc_fovea_dd: [1.8, 3.6], field_deg: [25, 70] },
};

export interface Models {
  lesions?: { run(c: OffscreenCanvas): Promise<Dets> };
  landmarks?: { run(c: OffscreenCanvas): Promise<Dets> };
}

type Source = ImageBitmap | HTMLImageElement;

function analysisPixels(img: Source, width: number) {
  const s = Math.min(1, width / img.width);
  const w = Math.max(1, Math.round(img.width * s)), h = Math.max(1, Math.round(img.height * s));
  const c = new OffscreenCanvas(w, h);
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, w, h);
  return { px: ctx.getImageData(0, 0, w, h), s };
}

/** The square around the field-of-view circle resized to nm.size, black outside the circle. */
export function normalizedCanvas(img: Source, fov: Fov, nm: Norm): OffscreenCanvas {
  const c = new OffscreenCanvas(nm.size, nm.size);
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, nm.size, nm.size);
  const k = nm.size / nm.side;
  ctx.save();
  ctx.beginPath();
  ctx.arc((fov.cx - nm.x0) * k, (fov.cy - nm.y0) * k, fov.r * k + 1, 0, 2 * Math.PI);
  ctx.clip();
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, -nm.x0 * k, -nm.y0 * k, img.width * k, img.height * k);
  ctx.restore();
  return c;
}

const toOrigBox = (nm: Norm, b: Box): Box => [...toOriginal(nm, b[0], b[1]), ...toOriginal(nm, b[2], b[3])] as Box;

export async function analyze(img: Source, name: string, models: Models, st: Settings = SETTINGS,
                              progress: (msg: string) => void = () => {}): Promise<Scene> {
  progress("finding the field of view");
  const { px, s } = analysisPixels(img, st.analysisWidth);
  const fov = findFov(px, s, img.width, img.height);
  const nm = normFor(fov, st.fovSize);
  const norm = normalizedCanvas(img, fov, nm);

  let lm: Landmarks = { disc: null, disc_d: null, disc_conf: null, fovea: null, fovea_conf: null, source: {} };
  if (models.landmarks) {
    progress("optic disc and fovea");
    const d = await models.landmarks.run(norm);
    lm = fromBoxes({ ...d, boxes: d.boxes.map((b) => toOrigBox(nm, b)) }, LANDMARKS);
  }
  // what the model did not give comes from the classical finders, on the analysis image (scale s)
  const n = px.width * px.height, green = new Float32Array(n), lum = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    green[i] = px.data[4 * i + 1];
    lum[i] = (px.data[4 * i] + px.data[4 * i + 1]) / 2;
  }
  const C: Vec2 = [fov.cx * s, fov.cy * s];
  if (!lm.disc) {
    progress("optic disc (classical)");
    const c = classicalDisc(lum, px.width, px.height, C, fov.r * s);
    if (c) {
      lm.disc = [c.disc[0] / s, c.disc[1] / s];
      lm.disc_d = c.d / s;
      lm.disc_conf = null;
      lm.source.disc = "classical";
    }
  }
  const dd = discFoveaDD(lm);
  if (lm.disc && lm.disc_d && (dd === null || dd < st.qc.disc_fovea_dd[0] || dd > st.qc.disc_fovea_dd[1])) {
    progress("fovea (classical)");
    const unit = lm.source.disc === "classical" ? typicalDisc(fov.r) : lm.disc_d;
    const f = classicalFovea(green, px.width, px.height, [lm.disc[0] * s, lm.disc[1] * s], unit * s, C, fov.r * s);
    if (f) {
      lm.fovea = [f[0] / s, f[1] / s];
      lm.fovea_conf = null;
      lm.source.fovea = "classical";
    }
  }

  let les: Dets = { boxes: [], scores: [], cls: [] };
  if (models.lesions) {
    const grid = tileGrid(st.fovSize, st.tile, st.minOverlap);
    const per: Dets[] = [];
    for (const [i, [x0, y0]] of grid.entries()) {
      progress(`lesions, tile ${i + 1} of ${grid.length}`);
      const t = new OffscreenCanvas(st.tile, st.tile);
      t.getContext("2d")!.drawImage(norm, x0, y0, st.tile, st.tile, 0, 0, st.tile, st.tile);
      per.push(await models.lesions.run(t));
    }
    les = mergeTiles(per, st.fovSize, st.tile, st.minOverlap, st.iou);
    les.boxes = les.boxes.map((b) => toOrigBox(nm, b));
  }
  const eye = buildEye(fov, st.eye, lm.disc, lm.fovea);
  return buildScene(name, fov, nm, eye, lm, les, LESIONS, st);
}

const num = (v: number | null | undefined, nd: number) => (v === null || v === undefined || !Number.isFinite(v) ? null : +v.toFixed(nd));

export function buildScene(name: string, fov: Fov, nm: Norm, eye: EyeModel, lm: Landmarks, les: Dets, names: string[],
                           st: Settings = SETTINGS): Scene {
  const lesions: Lesion[] = les.boxes.map((b, i) => {
    const c: Vec2 = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];
    const P = toSphere(eye, c);
    return {
      cls: les.cls[i], name: names[les.cls[i]], conf: +les.scores[i].toFixed(4), box: b.map((v) => +v.toFixed(1)) as Box,
      xyz: P.map((v) => +v.toFixed(4)) as [number, number, number],
      dist_mm: eye.has_fovea ? num(foveaDistanceMm(eye, P), 3) : null,
      ecc_deg: eye.has_fovea ? num(eccentricityDeg(eye, c), 2) : null,
      region: region(eye, P),
    };
  });
  const count = Object.fromEntries(names.map((n, k) => [n, les.cls.filter((c) => c === k).length]));
  const byRegion: Record<string, Record<string, number>> = {};
  for (const l of lesions) {
    if (!l.region) continue;
    byRegion[l.region] ??= {};
    byRegion[l.region][l.name] = (byRegion[l.region][l.name] ?? 0) + 1;
  }
  const nearest = Object.fromEntries(names.map((n) => {
    const d = lesions.filter((l) => l.name === n && l.dist_mm !== null).map((l) => l.dist_mm as number);
    return [n, d.length ? Math.min(...d) : null];
  }));

  const discMm = lm.disc && lm.disc_d ? discDiameterMm(eye, lm.disc, lm.disc_d) : null;
  const dd = discFoveaDD(lm);
  const field = fieldDeg(eye, fov.r);
  const flags: string[] = [];
  if (!fov.fitted) flags.push("fov_not_fitted");
  if (!lm.disc) flags.push("no_disc");
  if (!lm.fovea) flags.push("no_fovea");
  if (discMm !== null && (discMm < st.qc.disc_mm[0] || discMm > st.qc.disc_mm[1])) flags.push("disc_size_implausible");
  if (dd !== null && (dd < st.qc.disc_fovea_dd[0] || dd > st.qc.disc_fovea_dd[1])) flags.push("disc_fovea_distance_implausible");
  if (eye.scale_source === "disc_fovea" && (field < st.qc.field_deg[0] || field > st.qc.field_deg[1])) flags.push("field_implausible");

  const scene: Scene = {
    version: 1, name, image: { width: fov.width, height: fov.height }, fov, norm: nm, eye,
    landmarks: { ...lm, disc_fovea_dd: dd },
    qc: { disc_mm: num(discMm, 3), disc_fovea_dd: num(dd, 3), field_deg: num(field, 2), scale_source: eye.scale_source, flags },
    classes: names, lesions, summary: { count, by_region: byRegion, nearest_mm: nearest }, source: "browser",
  };
  scene.screening = screen(scene);
  return scene;
}

