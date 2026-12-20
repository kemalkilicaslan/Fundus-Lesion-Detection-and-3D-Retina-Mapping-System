"""One fundus photograph -> scene: field of view, disc and fovea, lesions, eye model and every lesion on the sphere.

The scene is plain JSON. The browser viewer builds the same scene itself, and can also load scenes written here.
Detections can come from the models, or be passed in (ground-truth labels, Ultralytics VLM output).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .config import Config
from .detect import Detector
from .eye import EyeModel, build_eye
from .fov import Fov, Norm, find_fov, normalize
from .landmarks import Landmarks, from_boxes, resolve
from .screening import screen
from .tiles import merge_tiles, tile_grid

SCENE_VERSION = 1


@dataclass
class Lesions:
    boxes: np.ndarray  # xyxy, original-image pixels
    scores: np.ndarray
    cls: np.ndarray
    names: list[str]

    @classmethod
    def empty(cls, names) -> Lesions:
        return cls(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), list(names))


def detect_landmarks(norm_img: np.ndarray, nm: Norm, det: Detector) -> Landmarks:
    b, s, c = det([norm_img])[0]
    return from_boxes(nm.boxes_to_original(b), s, c, det.names, "model")


def detect_lesions(norm_img: np.ndarray, nm: Norm, det: Detector, cfg: Config) -> Lesions:
    t = cfg.tiles
    grid = tile_grid(nm.size, t.size, t.min_overlap)
    crops = [norm_img[y : y + t.size, x : x + t.size] for x, y in grid]
    b, s, c = merge_tiles(det(crops), nm.size, t.size, t.min_overlap, det.iou)
    return Lesions(nm.boxes_to_original(b), s, c, list(det.names))


def build_scene(name: str, fov: Fov, nm: Norm, eye: EyeModel, lm: Landmarks, les: Lesions, cfg: Config) -> dict:
    centres = np.column_stack([(les.boxes[:, 0] + les.boxes[:, 2]) / 2, (les.boxes[:, 1] + les.boxes[:, 3]) / 2])
    P = eye.to_sphere(centres) if len(centres) else np.zeros((0, 3))
    dist = eye.fovea_distance_mm(P) if eye.has_fovea and len(P) else np.full(len(P), np.nan)
    ecc = eye.eccentricity_deg(centres) if eye.has_fovea and len(P) else np.full(len(P), np.nan)
    regions = eye.regions(P) if len(P) else []

    lesions = []
    for i in range(len(P)):
        lesions.append(dict(cls=int(les.cls[i]), name=les.names[les.cls[i]], conf=round(float(les.scores[i]), 4),
                            box=[round(float(v), 1) for v in les.boxes[i]], xyz=[round(float(v), 4) for v in P[i]],
                            dist_mm=_num(dist[i], 3), ecc_deg=_num(ecc[i], 2), region=regions[i]))  # fmt: skip

    count = {n: int((les.cls == k).sum()) for k, n in enumerate(les.names)}
    by_region: dict = {}
    for les_i in lesions:
        if les_i["region"]:
            by_region.setdefault(les_i["region"], {}).setdefault(les_i["name"], 0)
            by_region[les_i["region"]][les_i["name"]] += 1
    nearest = {n: _num(min((x["dist_mm"] for x in lesions if x["name"] == n and x["dist_mm"] is not None),
                           default=np.nan), 3) for n in les.names}  # fmt: skip

    qc = quality(eye, fov, lm, cfg)
    scene = dict(version=SCENE_VERSION, name=name, image=dict(width=fov.width, height=fov.height), fov=fov.to_dict(),
                 norm=nm.to_dict(), eye=eye.to_dict(), landmarks=lm.to_dict(), qc=qc, classes=les.names,
                 lesions=lesions, summary=dict(count=count, by_region=by_region, nearest_mm=nearest))  # fmt: skip
    scene["screening"] = screen(scene, cfg)
    return scene


def quality(eye: EyeModel, fov: Fov, lm: Landmarks, cfg: Config) -> dict:
    q = cfg.qc
    disc_mm = eye.disc_diameter_mm(lm.disc, lm.disc_d) if lm.disc is not None and lm.disc_d else None
    dd = lm.disc_fovea_dd
    field = eye.field_deg(fov.r)
    flags = []
    if not fov.fitted:
        flags.append("fov_not_fitted")
    if lm.disc is None:
        flags.append("no_disc")
    if lm.fovea is None:
        flags.append("no_fovea")
    if disc_mm is not None and not (q.disc_mm[0] <= disc_mm <= q.disc_mm[1]):
        flags.append("disc_size_implausible")
    if dd is not None and not (q.disc_fovea_dd[0] <= dd <= q.disc_fovea_dd[1]):
        flags.append("disc_fovea_distance_implausible")
    if eye.scale_source == "disc_fovea" and not (q.field_deg[0] <= field <= q.field_deg[1]):
        flags.append("field_implausible")
    return dict(disc_mm=_num(disc_mm, 3), disc_fovea_dd=_num(dd, 3), field_deg=_num(field, 2),
                scale_source=eye.scale_source, flags=flags)  # fmt: skip


def analyze(img: np.ndarray, cfg: Config, name: str = "", lesion_det: Detector | None = None,
            landmark_det: Detector | None = None, landmarks: Landmarks | None = None,
            lesions: Lesions | None = None) -> dict:  # fmt: skip
    """Scene of one BGR image. Pass detectors, or landmarks / lesions found elsewhere (labels, VLM)."""
    fov = find_fov(img, cfg.fov.analysis_width)
    norm_img, nm = normalize(img, fov, cfg.fov.size)
    if landmarks is None:
        landmarks = detect_landmarks(norm_img, nm, landmark_det) if landmark_det else Landmarks()
    landmarks = resolve(landmarks, img, [fov.cx, fov.cy], fov.r, cfg.qc.disc_fovea_dd)
    if lesions is None:
        lesions = detect_lesions(norm_img, nm, lesion_det, cfg) if lesion_det else Lesions.empty(cfg.lesions.classes)
    eye = build_eye(fov, cfg.eye, landmarks.disc, landmarks.fovea)
    return build_scene(name, fov, nm, eye, landmarks, lesions, cfg)


def ring_points(eye: EyeModel, diameter_mm: float, n: int = 120) -> np.ndarray:
    """Image points of a circle of the given diameter around the fovea, drawn on the retina."""
    a = diameter_mm / 2 / eye.R
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = eye.R * np.column_stack([np.sin(a) * np.cos(t), np.sin(a) * np.sin(t), np.full(n, np.cos(a))])
    return eye.to_image(P)


def scale_scene(scene: dict, k: float) -> dict:
    """The same scene for the image resized by k (only pixel quantities change)."""
    s = json.loads(json.dumps(scene))
    w, h = scene["image"]["width"], scene["image"]["height"]
    s["image"] = dict(width=round(w * k), height=round(h * k))
    s["fov"].update(cx=scene["fov"]["cx"] * k, cy=scene["fov"]["cy"] * k, r=scene["fov"]["r"] * k,
                    width=round(w * k), height=round(h * k))  # fmt: skip
    n = scene["norm"]
    s["norm"].update(x0=round(n["x0"] * k), y0=round(n["y0"] * k), side=max(1, round(n["side"] * k)))
    s["eye"].update(cx=scene["eye"]["cx"] * k, cy=scene["eye"]["cy"] * k, f=scene["eye"]["f"] * k)
    lm = s["landmarks"]
    for key in ("disc", "fovea"):
        if lm[key] is not None:
            lm[key] = [v * k for v in lm[key]]
    if lm["disc_d"] is not None:
        lm["disc_d"] *= k
    for les in s["lesions"]:
        les["box"] = [round(v * k, 1) for v in les["box"]]
    return s


def _num(v, nd):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)
