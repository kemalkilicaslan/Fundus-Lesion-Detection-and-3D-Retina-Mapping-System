"""Write web/test/golden.json: Python outputs of the eye model, the tiling and the classical disc and fovea
finders, which the TypeScript port in web/src must reproduce (web/test/geometry.test.ts).
Run after changing either side:

    python scripts/make_golden.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from conftest import place  # noqa: E402

from retina3d.config import Config, EyeConfig  # noqa: E402
from retina3d.eye import PROJECTIONS, build_eye  # noqa: E402
from retina3d.fov import Fov, norm_for  # noqa: E402
from retina3d.landmarks import Landmarks, classical_disc, classical_fovea, typical_disc  # noqa: E402
from retina3d.pipeline import Lesions, build_scene, ring_points  # noqa: E402
from retina3d.screening import screen  # noqa: E402
from retina3d.tiles import tile_cores, tile_grid  # noqa: E402

CASES = [  # projection, fovea direction, disc azimuth (deg), f (px/rad)
    ("equidistant", [-0.1, 0.02, 1.0], -5.5, 1700.0),
    ("equidistant", [0.12, -0.03, 1.0], 185.5, 1400.0),
    ("gnomonic", [0.0, 0.0, 1.0], -5.0, 1600.0),
    ("stereographic", [-0.2, 0.05, 1.0], 4.0, 1500.0),
]


SCENE = dict(w=400, h=300, cx=200.0, cy=150.0, r=140.0, disc=[300.0, 140.0], disc_r=20.0, fovea=[202.0, 148.0],
             vessel=[[300.0, 140.0], [150.0, 40.0]], glow=None)  # fmt: skip
# bright retina next to the disc (x, y, sigma, height): the half-height region spills into it
SPILL = {**SCENE, "glow": [265.0, 125.0, 30.0, 70.0]}


def synthetic_rgb(sc=SCENE) -> np.ndarray:
    """A small fundus drawn from a formula that web/test/geometry.test.ts repeats: vignetted field, bright disc,
    dark fovea, one vessel, optionally a bright glow. RGB, uint8 (floor of the float values)."""
    h, w = sc["h"], sc["w"]
    yy, xx = np.mgrid[:h, :w] + 0.5
    rho = np.hypot(xx - sc["cx"], yy - sc["cy"]) / sc["r"]
    R, G, B = 200 - 60 * rho**2, 110 - 40 * rho**2, np.full_like(rho, 40.0)
    fd = np.hypot(xx - sc["fovea"][0], yy - sc["fovea"][1])
    k = 1 - 0.35 * np.exp(-(fd**2) / (2 * 12.0**2))
    R, G = R * k, G * k
    if sc["glow"]:
        gx, gy, gs, ga = sc["glow"]
        glow = ga * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * gs**2))
        R, G = R + glow, G + glow
    (ax, ay), (bx, by) = sc["vessel"]
    t = np.clip(((xx - ax) * (bx - ax) + (yy - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2), 0, 1)
    vessel = np.hypot(xx - ax - t * (bx - ax), yy - ay - t * (by - ay)) < 2.0
    R, G = np.where(vessel, R - 40, R), np.where(vessel, G - 30, G)
    disc = np.hypot(xx - sc["disc"][0], yy - sc["disc"][1]) < sc["disc_r"]
    R, G, B = np.where(disc, 245, R), np.where(disc, 220, G), np.where(disc, 150, B)
    out = np.stack([R, G, B], -1)
    out[rho > 1] = 0
    return np.floor(np.clip(out, 0, 255)).astype(np.uint8)


def classical(sc=SCENE) -> dict:
    bgr = synthetic_rgb(sc)[:, :, ::-1].copy()
    c, r = [sc["cx"], sc["cy"]], sc["r"]
    disc, d = classical_disc(bgr, c, r)
    unit = typical_disc(r)
    return dict(scene=sc, disc=disc, disc_d=d, unit=unit, fovea=classical_fovea(bgr, disc, unit, c, r))


def screening() -> list[dict]:
    """Scenes with lesions near and far from the fovea, and the screening read-outs Python gives for them, under
    the default rules and under the measured disc unit with a lower lesion count."""
    cfg, fov = Config(), Fov(1000.0, 800.0, 750.0, 2000, 1600)
    measured = Config()
    measured.screening.dd, measured.screening.min_lesions = "measured", 2
    proj, fdir, az, f = CASES[0]
    fovea, disc = place(f, fov.cx, fov.cy, np.array(fdir), cfg.eye.disc_fovea_deg, az, proj)
    eye = build_eye(fov, EyeConfig(projection=proj), disc=disc, fovea=fovea)
    fx, fy = fovea
    sq = lambda x, y, a=12: [x - a, y - a, x + a, y + a]  # noqa: E731
    sets = {  # class index (0 hard exudate, 1 haemorrhage, 2 microaneurysm, 3 soft exudate) -> boxes
        "exudate near the fovea": [(0, sq(fx + 60, fy - 40)), (0, sq(fx - 500, fy + 300)), (1, sq(fx, fy + 400))],
        "exudates far away": [(0, sq(fx - 420, fy - 380)), (2, sq(fx + 80, fy))],
        "box over the fovea": [(0, [fx - 30, fy - 30, fx + 30, fy + 30])],
        "microaneurysms only": [(2, sq(fx + 100, fy + 20)), (2, sq(fx - 150, fy - 90))],
        "nothing": [],
    }
    out = []
    for name, items in sets.items():
        for disc_d in (150.0, 400.0):  # a plausible disc, and one too large to be used as the unit
            les = Lesions(np.array([b for _, b in items], float).reshape(-1, 4), np.full(len(items), 0.9),
                          np.array([c for c, _ in items], int), list(cfg.lesions.classes))  # fmt: skip
            lm = Landmarks(disc=list(disc), disc_d=disc_d, fovea=list(fovea))
            scene = build_scene(name, fov, norm_for(fov, cfg.fov.size), eye, lm, les, cfg)
            del scene["screening"]
            for c in (cfg, measured):
                out.append(dict(name=f"{name}, disc {disc_d:.0f} px, {c.screening.dd} unit", scene=scene,
                                settings=settings(c), expect=screen(scene, c)))  # fmt: skip
    return out


def settings(cfg: Config) -> dict:
    return dict(cfg.screening.__dict__, disc_mm=cfg.qc.disc_mm)


def build() -> dict:
    rng = np.random.default_rng(7)
    fov = Fov(1000.0, 800.0, 750.0, 2000, 1600)
    cases = []
    for proj, fdir, az, f in CASES:
        cfg = EyeConfig(projection=proj)
        fovea, disc = place(f, fov.cx, fov.cy, np.array(fdir), cfg.disc_fovea_deg, az, proj)
        eye = build_eye(fov, cfg, disc=disc, fovea=fovea)
        pts = np.vstack([[fovea, disc], np.column_stack([rng.uniform(400, 1600, 10), rng.uniform(200, 1400, 10)])])
        P = eye.to_sphere(pts)
        cases.append(dict(
            projection=proj, fov=fov.to_dict(), eye_cfg=cfg.__dict__, disc=disc.tolist(), fovea=fovea.tolist(),
            disc_d=150.0, points=pts.tolist(),
            expect=dict(f=eye.f, Q=eye.Q.tolist(), laterality=eye.laterality, sphere=P.tolist(),
                        image=eye.to_image(P).tolist(), ecc_deg=eye.eccentricity_deg(pts).tolist(),
                        dist_mm=eye.fovea_distance_mm(P).tolist(), regions=eye.regions(P),
                        field_deg=eye.field_deg(fov.r), disc_mm=eye.disc_diameter_mm(disc, 150.0),
                        ring6=ring_points(eye, 6.0, 12).tolist())))  # fmt: skip
    fallback = build_eye(fov, EyeConfig())
    tiles = [dict(size=s, tile=t, overlap=o, grid=tile_grid(s, t, o), cores=tile_cores(s, t, o))
             for s, t, o in [(1920, 1024, 128), (2048, 1024, 128), (640, 1024, 128)]]  # fmt: skip
    return dict(projections=list(PROJECTIONS), cases=cases, fallback=dict(fov=fov.to_dict(), f=fallback.f),
                tiles=tiles, classical=classical(), classical_spill=classical(SPILL), screening=screening(),
                screening_settings=settings(Config()))  # fmt: skip


if __name__ == "__main__":
    out = ROOT / "web" / "test" / "golden.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build()))
    print(f"wrote {out}")
