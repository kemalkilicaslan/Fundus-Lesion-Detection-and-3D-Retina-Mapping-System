"""Optic disc and fovea: pick them from detections, and classical finders used as a fallback and a baseline.

The disc is the brightest large blob of the photograph. The fovea is a dark, featureless spot about 2.5 disc
diameters temporal to the disc, slightly below its horizontal. The classical fovea finder removes the vessels
(morphological closing of the green channel) and looks for the strongest dark blob in that annulus with a
difference of Gaussians, which, unlike the darkest point, ignores the slow fall of brightness to the edge.

A disc diameter measured by thresholding is too noisy to set the size of the search, so the classical search uses
a typical disc instead: DD_PER_FIELD of the field-of-view diameter (a 1.8 mm, 6.2 degree disc in a 45 degree
camera). A disc found by a model gives its own diameter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

DISC, FOVEA = "optic disc", "fovea"


@dataclass
class Landmarks:
    disc: list[float] | None = None  # centre (x, y), image pixels
    disc_d: float | None = None  # diameter, pixels
    disc_conf: float | None = None
    fovea: list[float] | None = None
    fovea_conf: float | None = None
    source: dict = field(default_factory=dict)  # where each one came from: model / vlm / label / classical

    @property
    def disc_fovea_dd(self) -> float | None:
        if self.disc is None or self.fovea is None or not self.disc_d:
            return None
        return float(np.hypot(self.disc[0] - self.fovea[0], self.disc[1] - self.fovea[1]) / self.disc_d)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["disc_fovea_dd"] = self.disc_fovea_dd
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Landmarks:
        return cls(**{k: v for k, v in d.items() if k != "disc_fovea_dd"})


def from_boxes(boxes, scores, cls, names, source: str = "model") -> Landmarks:
    """The most confident disc and fovea box. Boxes are xyxy; names maps class index to name."""
    boxes, scores, cls = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float), np.asarray(cls, int)
    lm = Landmarks()
    for target in (DISC, FOVEA):
        idx = [i for i, c in enumerate(cls) if names[c] == target]
        if not idx:
            continue
        i = max(idx, key=lambda j: scores[j])
        b = boxes[i]
        centre = [float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2)]
        if target == DISC:
            lm.disc, lm.disc_d, lm.disc_conf = centre, float((b[2] - b[0] + b[3] - b[1]) / 2), float(scores[i])
            lm.source["disc"] = source
        else:
            lm.fovea, lm.fovea_conf = centre, float(scores[i])
            lm.source["fovea"] = source
    return lm


WORK_WIDTH = 512  # the classical finders run at this width (the browser uses the same analysis image)
DD_PER_FIELD = 0.14  # typical disc diameter / field-of-view diameter
DISC_RANGE = (0.10, 0.20)  # accepted disc diameter / field-of-view diameter (fields of about 30 to 60 degrees)
DISC_STEPS = 16  # levels tried between half height and the peak when the bright region spills over
DISC_FILL = 0.5  # a disc fills at least this share of the circle through its farthest pixel


def _small(img: np.ndarray, width: int = WORK_WIDTH):
    s = min(1.0, width / img.shape[1])
    if s < 1:
        img = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))),
                         interpolation=cv2.INTER_AREA)  # fmt: skip
    return img, s


def _disk(shape, centre, radius) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    return np.hypot(xx + 0.5 - centre[0], yy + 0.5 - centre[1]) < radius


def _masked_blur(a: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a inside the mask m only (normalised convolution)."""
    return cv2.GaussianBlur(a * m, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(m, (0, 0), sigma), 1e-3)


def typical_disc(radius: float) -> float:
    return DD_PER_FIELD * 2 * radius


def classical_disc(img: np.ndarray, centre, radius: float):
    """Centre and diameter of the brightest large blob of the red + green channels inside the field of view: the
    region around the brightest point above half its height over the median. When that region is larger than any
    disc (it spills into bright retina beside the disc), the level is raised step by step until the region is
    disc-sized and fills at least DISC_FILL of the circle through its farthest pixel. The raised level keeps the
    brighter core, so such discs come out somewhat small. Bright exudate clusters or glare can still fool it."""
    small, s = _small(img)
    lum = small[:, :, 1:3].astype(np.float32).mean(2) if small.ndim == 3 else small.astype(np.float32)
    c, r = np.asarray(centre, float) * s, radius * s
    inside = _disk(lum.shape, c, 0.92 * r)
    if not inside.any():
        return None, None
    coarse = cv2.GaussianBlur(lum, (0, 0), max(1.0, 0.05 * r))
    coarse[~inside] = -1
    py, px = np.unravel_index(int(np.argmax(coarse)), coarse.shape)
    fine = cv2.GaussianBlur(lum, (0, 0), max(1.0, 0.01 * r))
    peak, med = float(fine[py, px]), float(np.median(fine[inside]))
    d_max = 2 * r * DISC_RANGE[1]
    first = None
    for k in range(DISC_STEPS):  # from half height up towards the peak
        level = min(peak, peak - (0.5 - 0.5 * k / DISC_STEPS) * (peak - med))
        _, lab = cv2.connectedComponents(((fine >= level) & inside).astype(np.uint8), connectivity=8)
        ys, xs = np.nonzero(lab == lab[py, px])
        first = (ys, xs) if first is None else first
        far = float(np.hypot(xs - xs.mean(), ys - ys.mean()).max()) + 0.5
        fits = 2 * np.sqrt(len(xs) / np.pi) <= d_max
        if fits and (k == 0 or len(xs) / (np.pi * far * far) >= DISC_FILL):  # fits at half height: kept as is
            break
    else:  # never disc-like: keep the half-height region
        ys, xs = first
    d = float(np.clip(2 * np.sqrt(len(xs) / np.pi), 2 * r * DISC_RANGE[0], d_max))
    return [float((xs.mean() + 0.5) / s), float((ys.mean() + 0.5) / s)], d / s


def classical_fovea(img: np.ndarray, disc, unit: float, centre, radius: float, dd=(1.8, 3.4), max_tilt=30.0,
                    reach=0.85):  # fmt: skip
    """Centre of the strongest dark blob dd disc diameters (of size unit, pixels) from the disc, within max_tilt
    degrees of its horizontal and reach field radii of the field centre (the rim of the field is often darker or
    brighter, which looks like a blob). If the disc is clearly off-centre, only the side towards the centre is used."""
    small, s = _small(img)
    g = small[:, :, 1].astype(np.float32) if small.ndim == 3 else small.astype(np.float32)
    disc, unit, centre, radius = np.asarray(disc, float) * s, unit * s, np.asarray(centre, float) * s, radius * s
    m = _disk(g.shape, centre, 0.97 * radius).astype(np.float32)
    k = max(3, int(round(0.2 * unit)) | 1)
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))  # no vessels
    wide = _masked_blur(g, m, unit)
    resp = (wide - _masked_blur(g, m, max(1.0, 0.3 * unit))) / np.maximum(wide, 1.0)  # dark blob: large
    rr = np.arange(dd[0], dd[1] + 1e-9, 0.05) * unit
    tilt = np.radians(np.arange(-max_tilt, max_tilt + 1e-9, 1.0))
    off = disc[0] - centre[0]
    sides = [np.sign(-off)] if abs(off) > 0.15 * radius else [1.0, -1.0]
    best, best_v = None, -np.inf
    h, w = g.shape
    R, T = np.meshgrid(rr, tilt)
    for side in sides:
        x = disc[0] + side * R * np.cos(T)
        y = disc[1] + R * np.sin(T)
        ok = (np.hypot(x - centre[0], y - centre[1]) < reach * radius) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        if not ok.any():
            continue
        v = resp[y[ok].astype(int), x[ok].astype(int)]
        i = int(np.argmax(v))
        if v[i] > best_v:
            best_v, best = v[i], [float(x[ok][i] / s), float(y[ok][i] / s)]
    return best


def resolve(model: Landmarks, img: np.ndarray, centre, radius: float, dd_range=(1.8, 3.6)) -> Landmarks:
    """Fill what the model did not give: a classical disc when there is none, and a classical fovea when the
    model's fovea is missing or sits an implausible distance from the disc."""
    lm = Landmarks(**{k: (dict(v) if isinstance(v, dict) else v) for k, v in asdict(model).items()})
    if lm.disc is None:
        lm.disc, lm.disc_d = classical_disc(img, centre, radius)
        if lm.disc is None:
            return lm
        lm.disc_conf, lm.source["disc"] = None, "classical"
    dd = lm.disc_fovea_dd
    if dd is None or not (dd_range[0] <= dd <= dd_range[1]):
        unit = typical_disc(radius) if lm.source.get("disc") == "classical" else lm.disc_d
        f = classical_fovea(img, lm.disc, unit, centre, radius)
        if f is not None:
            lm.fovea, lm.fovea_conf, lm.source["fovea"] = f, None, "classical"
    return lm
