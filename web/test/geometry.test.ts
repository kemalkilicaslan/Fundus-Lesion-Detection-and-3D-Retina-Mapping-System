// The TypeScript port must give the Python results (golden.json, from scripts/make_golden.py).

import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { decode, floorFor, keepAbove } from "../src/decode";
import { findFov, fitCircle } from "../src/fov";
import {
  type EyeConfig, type Vec2, type Vec3, buildEye, discDiameterMm, eccentricityDeg, fieldDeg, foveaDistanceMm, region,
  ringImage, toImage, toSphere,
} from "../src/geometry";
import { blur, classicalDisc, classicalFovea } from "../src/landmarks";
import { SCREENING, type ScreeningSettings, screen } from "../src/screening";
import { mergeTiles, tileCores, tileGrid } from "../src/tiles";

const golden = JSON.parse(readFileSync(new URL("./golden.json", import.meta.url), "utf8"));
const close = (a: number, b: number, tol = 1e-6) => expect(Math.abs(a - b)).toBeLessThan(tol * Math.max(1, Math.abs(b)));

describe("eye model matches Python", () => {
  for (const c of golden.cases) {
    it(`${c.projection} ${c.expect.laterality}`, () => {
      const eye = buildEye(c.fov, c.eye_cfg as EyeConfig, c.disc as Vec2, c.fovea as Vec2);
      close(eye.f, c.expect.f, 1e-8);
      eye.Q.flat().forEach((v, i) => close(v, c.expect.Q.flat()[i], 1e-8));
      expect(eye.laterality).toBe(c.expect.laterality);
      (c.points as Vec2[]).forEach((p, i) => {
        const P = toSphere(eye, p);
        P.forEach((v, k) => close(v, c.expect.sphere[i][k], 1e-8));
        toImage(eye, P).forEach((v, k) => close(v, c.expect.image[i][k], 1e-7));
        close(eccentricityDeg(eye, p), c.expect.ecc_deg[i], 1e-6);
        close(foveaDistanceMm(eye, P), c.expect.dist_mm[i], 1e-6);
        expect(region(eye, P)).toBe(c.expect.regions[i]);
      });
      close(fieldDeg(eye, c.fov.r), c.expect.field_deg, 1e-8);
      close(discDiameterMm(eye, c.disc, c.disc_d), c.expect.disc_mm, 1e-8);
      ringImage(eye, 6, 12).forEach((p, i) => p.forEach((v, k) => close(v, c.expect.ring6[i][k], 1e-7)));
    });
  }
  it("fallback scale", () => {
    const eye = buildEye(golden.fallback.fov, golden.cases[0].eye_cfg, null, null);
    close(eye.f, golden.fallback.f, 1e-10);
    expect(eye.laterality).toBeNull();
    expect(region(eye, [0, 0, 12] as Vec3)).toBeNull();
  });
});

describe("tiles match Python", () => {
  for (const t of golden.tiles) {
    it(`${t.size}/${t.tile}/${t.overlap}`, () => {
      expect(tileGrid(t.size, t.tile, t.overlap)).toEqual(t.grid);
      tileCores(t.size, t.tile, t.overlap).flat().forEach((v, i) => close(v, t.cores.flat()[i]));
    });
  }
  it("an object in the overlap of four tiles is taken once", () => {
    const grid = tileGrid(1920, 1024, 128), obj = [950, 950, 970, 970];
    const per = grid.map(([x, y]) => ({ boxes: [[obj[0] - x, obj[1] - y, obj[2] - x, obj[3] - y] as [number, number, number, number]], scores: [0.8], cls: [2] }));
    const m = mergeTiles(per, 1920, 1024, 128, 0.5);
    expect(m.boxes).toEqual([obj]);
  });
});

describe("decode", () => {
  it("end-to-end and raw layouts", () => {
    const e2e = new Float32Array([1, 2, 11, 12, 0.9, 3, 1, 2, 11, 12, 0.1, 1]);
    expect(decode(e2e, [1, 2, 6], 0.25, 0.5)).toEqual({ boxes: [[1, 2, 11, 12]], scores: [expect.closeTo(0.9)], cls: [3] });
    // raw (1, 6, 3): rows cx, cy, w, h, class0, class1; anchors in columns
    const raw = new Float32Array([10, 10.5, 50, 10, 10, 50, 4, 4, 6, 4, 4, 6, 0.9, 0.8, 0.05, 0.1, 0.1, 0.7]);
    const d = decode(raw, [1, 6, 3], 0.25, 0.5);
    expect(d.cls.sort()).toEqual([0, 1]);
  });

  it("per-class thresholds", () => {
    const floor = floorFor(["a", "b", "c"], 0.25, { b: 0.6, c: 0.1 });
    expect(floor).toEqual([0.25, 0.6, 0.1]);
    const d = { boxes: [[0, 0, 1, 1], [0, 0, 2, 2], [0, 0, 3, 3], [0, 0, 4, 4]] as [number, number, number, number][],
                scores: [0.3, 0.5, 0.15, 0.2], cls: [0, 1, 2, 0] };
    expect(keepAbove(d, floor)).toEqual({ boxes: [[0, 0, 1, 1], [0, 0, 3, 3]], scores: [0.3, 0.15], cls: [0, 2] });
  });
});

describe("field of view and fovea", () => {
  function disc(w: number, h: number, cx: number, cy: number, r: number) {
    const data = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        if (Math.hypot(x + 0.5 - cx, y + 0.5 - cy) > r) continue;
        data.set([190, 80, 30, 255], 4 * (y * w + x));
      }
    for (let y = h - 20; y < h - 10; y++) for (let x = 5; x < 120; x++) data.set([255, 255, 255, 255], 4 * (y * w + x)); // caption
    return { data, width: w, height: h };
  }
  it("finds a circle cut by the image edges", () => {
    const f = findFov(disc(512, 384, 260, 192, 200), 0.5, 1024, 768);
    expect(f.fitted).toBe(true);
    close(f.cx, 520, 0.01);
    close(f.cy, 384, 0.01);
    close(f.r, 400, 0.01);
  });
  it("fits a circle through outliers", () => {
    const pts: [number, number][] = Array.from({ length: 200 }, (_, i) => [100 + 50 * Math.cos(i / 10), 80 + 50 * Math.sin(i / 10)]);
    pts.push([0, 0], [200, 10], [5, 190]);
    const c = fitCircle(pts);
    close(c.cx, 100, 1e-6);
    close(c.r, 50, 1e-6);
  });
  it("blur keeps the mean and the classical finder finds a dark spot", () => {
    const w = 200, h = 160, g = new Float32Array(w * h).fill(100);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (Math.hypot(x - 70, y - 82) < 8) g[y * w + x] = 20;
    const b = blur(g, w, h, 4);
    close(b.reduce((s, v) => s + v, 0) / b.length, g.reduce((s, v) => s + v, 0) / g.length, 0.01);
    const f = classicalFovea(g, w, h, [130, 80], 24, [100, 80], 90)!;
    expect(Math.hypot(f[0] - 70, f[1] - 82)).toBeLessThan(6);
  });
});

describe("classical finders match Python", () => {
  // the images of scripts/make_golden.py:synthetic_rgb, drawn from the same formula
  function draw(sc: typeof golden.classical.scene) {
    const w = sc.w, h = sc.h, lum = new Float32Array(w * h), green = new Float32Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const X = x + 0.5, Y = y + 0.5, rho = Math.hypot(X - sc.cx, Y - sc.cy) / sc.r;
        let R = 200 - 60 * rho ** 2, G = 110 - 40 * rho ** 2;
        const k = 1 - 0.35 * Math.exp(-((X - sc.fovea[0]) ** 2 + (Y - sc.fovea[1]) ** 2) / (2 * 12 ** 2));
        R *= k;
        G *= k;
        if (sc.glow) {
          const [gx, gy, gs, ga] = sc.glow;
          const glow = ga * Math.exp(-((X - gx) ** 2 + (Y - gy) ** 2) / (2 * gs ** 2));
          R += glow;
          G += glow;
        }
        const [[ax, ay], [bx, by]] = sc.vessel;
        const t = Math.min(1, Math.max(0, ((X - ax) * (bx - ax) + (Y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)));
        if (Math.hypot(X - ax - t * (bx - ax), Y - ay - t * (by - ay)) < 2) {
          R -= 40;
          G -= 30;
        }
        if (Math.hypot(X - sc.disc[0], Y - sc.disc[1]) < sc.disc_r) {
          R = 245;
          G = 220;
        }
        if (rho > 1) R = G = 0;
        const r8 = Math.floor(Math.min(255, Math.max(0, R))), g8 = Math.floor(Math.min(255, Math.max(0, G)));
        lum[y * w + x] = (r8 + g8) / 2;
        green[y * w + x] = g8;
      }
    return { lum, green };
  }
  for (const [name, g] of [["plain", golden.classical], ["disc beside bright retina", golden.classical_spill]] as const) {
    it(`disc and fovea: ${name}`, () => {
      const sc = g.scene, { lum, green } = draw(sc);
      const d = classicalDisc(lum, sc.w, sc.h, [sc.cx, sc.cy], sc.r)!;
      expect(Math.hypot(d.disc[0] - g.disc[0], d.disc[1] - g.disc[1])).toBeLessThan(1.5);
      close(d.d, g.disc_d, 0.08);
      const f = classicalFovea(green, sc.w, sc.h, d.disc, g.unit, [sc.cx, sc.cy], sc.r)!;
      expect(Math.hypot(f[0] - g.fovea[0], f[1] - g.fovea[1])).toBeLessThan(0.1 * g.unit);
    });
  }
});

describe("screening read-outs match Python", () => {
  type Py = { min_lesions: number; dd: ScreeningSettings["dd"]; typical_dd_mm: number; disc_mm: [number, number] };
  const settings = (g: Py) => ({ minLesions: g.min_lesions, dd: g.dd, typicalDdMm: g.typical_dd_mm, discMm: g.disc_mm });
  it("same settings as configs/default.yaml", () => expect(SCREENING).toEqual(settings(golden.screening_settings)));
  for (const c of golden.screening) {
    it(c.name, () => {
      const r = screen(c.scene, settings(c.settings));
      expect(r.dr).toEqual(c.expect.dr);
      expect(r.dd_source).toBe(c.expect.dd_source);
      close(r.dd_mm, c.expect.dd_mm, 1e-9);
      expect({ ...r.dme, nearest_dd: null }).toEqual({ ...c.expect.dme, nearest_dd: null });
      if (c.expect.dme.nearest_dd === null) expect(r.dme.nearest_dd).toBeNull();
      else expect(Math.abs(r.dme.nearest_dd! - c.expect.dme.nearest_dd)).toBeLessThanOrEqual(0.0015);
    });
  }
});
