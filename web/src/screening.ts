// Screening read-outs of a scene: referable diabetic retinopathy and the risk of macular edema. Port of
// src/retina3d/screening.py (the same rules and numbers; web/test checks them against Python).
//  referable DR: at least minLesions haemorrhages, hard exudates or soft exudates (moderate DR or worse; ICDR 2+)
//  macular edema risk (Messidor, IDRiD): 0 no hard exudate; 1 the nearest is more than one disc diameter from the
//  centre of the fovea; 2 within one disc diameter (also the NHS England M1 sign "exudate within 1 DD").
// The distance runs on the retina, to the nearest point of the exudate's box, in disc diameters of this eye.

import { foveaDistanceMm, toSphere } from "./geometry";
import type { Scene } from "./types";

export interface ScreeningSettings {
  minLesions: number;
  dd: "measured" | "typical";
  typicalDdMm: number;
  discMm: [number, number]; // plausible measured disc, as in the quality checks
}

// configs/default.yaml: screening and qc.disc_mm
export const SCREENING: ScreeningSettings = { minLesions: 8, dd: "typical", typicalDdMm: 1.8, discMm: [1.2, 2.6] };
export const REFERABLE = ["hard exudate", "retinal hemorrhage", "soft exudate"];
export const EXUDATE = "hard exudate";

export interface Screening {
  dd_mm: number;
  dd_source: "measured" | "typical";
  dr: { referable: boolean; lesions: number; microaneurysms: number; needed: number };
  dme: { grade: 0 | 1 | 2 | null; exudates: number; nearest_dd: number | null; within_1dd: number | null };
}

/** Distance of each lesion from the centre of the fovea, in disc diameters, to the nearest point of its box. */
export function edgeDD(scene: Scene, ddMm: number): (number | null)[] {
  const f = scene.landmarks.fovea;
  if (!scene.eye.has_fovea || !f) return scene.lesions.map(() => null);
  return scene.lesions.map(({ box: [x0, y0, x1, y1] }) => {
    const p = toSphere(scene.eye, [Math.min(Math.max(f[0], x0), x1), Math.min(Math.max(f[1], y0), y1)]);
    return foveaDistanceMm(scene.eye, p) / ddMm;
  });
}

export function discUnit(scene: Scene, st: ScreeningSettings = SCREENING): [number, "measured" | "typical"] {
  const d = scene.qc.disc_mm;
  if (st.dd === "measured" && d !== null && d >= st.discMm[0] && d <= st.discMm[1]) return [d, "measured"];
  return [st.typicalDdMm, "typical"];
}

const round = (v: number, nd: number) => +v.toFixed(nd);

export function screen(scene: Scene, st: ScreeningSettings = SCREENING): Screening {
  const [ddMm, ddSource] = discUnit(scene, st);
  const names = scene.lesions.map((l) => l.name);
  const lesions = names.filter((n) => REFERABLE.includes(n)).length;
  const dr = { referable: lesions >= st.minLesions, lesions, microaneurysms: names.filter((n) => n === "microaneurysm").length, needed: st.minLesions };
  const dist = edgeDD(scene, ddMm);
  const ex = dist.filter((d, i): d is number => names[i] === EXUDATE && d !== null);
  const exudates = names.filter((n) => n === EXUDATE).length;
  let dme: Screening["dme"];
  if (!scene.eye.has_fovea) dme = { grade: null, exudates, nearest_dd: null, within_1dd: null };
  else {
    const nearest = ex.length ? Math.min(...ex) : null;
    const grade = nearest === null ? 0 : nearest <= 1 ? 2 : 1;
    dme = { grade, exudates, nearest_dd: nearest === null ? null : round(nearest, 3), within_1dd: ex.filter((d) => d <= 1).length };
  }
  return { dd_mm: round(ddMm, 3), dd_source: ddSource, dr, dme };
}
