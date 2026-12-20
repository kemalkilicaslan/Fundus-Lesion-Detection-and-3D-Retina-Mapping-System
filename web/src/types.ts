// Scene JSON, as written by src/retina3d/pipeline.py (build_scene) and by web/src/pipeline.ts.

import type { EyeModel, Fov, Vec2, Vec3 } from "./geometry";
import type { Norm } from "./fov";
import type { Screening } from "./screening";

export interface Landmarks {
  disc: Vec2 | null;
  disc_d: number | null;
  disc_conf: number | null;
  fovea: Vec2 | null;
  fovea_conf: number | null;
  source: Record<string, string>;
  disc_fovea_dd?: number | null;
}

export interface Lesion {
  cls: number;
  name: string;
  conf: number;
  box: [number, number, number, number];
  xyz: Vec3;
  dist_mm: number | null;
  ecc_deg: number | null;
  region: string | null;
}

export interface Scene {
  version: number;
  name: string;
  image: { width: number; height: number };
  fov: Fov;
  norm: Norm;
  eye: EyeModel;
  landmarks: Landmarks;
  qc: { disc_mm: number | null; disc_fovea_dd: number | null; field_deg: number | null; scale_source: string; flags: string[] };
  classes: string[];
  lesions: Lesion[];
  summary: { count: Record<string, number>; by_region: Record<string, Record<string, number>>; nearest_mm: Record<string, number | null> };
  source?: string;
  screening?: Screening; // also computed in the viewer (screening.ts), from the same rules
}

export const LESIONS = ["hard exudate", "retinal hemorrhage", "microaneurysm", "soft exudate"];
export const LANDMARKS = ["optic disc", "fovea"];

export const COLORS: Record<string, [number, number, number]> = {
  // shared with src/retina3d/draw.py
  "hard exudate": [255, 214, 10],
  "retinal hemorrhage": [230, 57, 70],
  microaneurysm: [0, 200, 255],
  "soft exudate": [180, 255, 120],
  "optic disc": [255, 255, 255],
  fovea: [255, 120, 255],
};

export const css = (name: string, a = 1) => {
  const [r, g, b] = COLORS[name] ?? [200, 200, 200];
  return `rgba(${r},${g},${b},${a})`;
};
