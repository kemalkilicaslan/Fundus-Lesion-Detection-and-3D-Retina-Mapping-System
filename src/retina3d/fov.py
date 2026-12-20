"""Field of view: find the bright circle of a fundus photograph and normalise it to a fixed size.

Fundus cameras differ in sensor size and field, so the same lesion covers a different number of pixels in each
image. Cropping the square around the field-of-view circle and resizing it to a fixed side gives every image the
same scale, which matters for microaneurysms of a few pixels. The steps are simple on purpose: the browser viewer
repeats them in TypeScript (web/src/fov.ts).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class Fov:
    cx: float
    cy: float
    r: float
    width: int
    height: int
    fitted: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Norm:
    """Square crop [x0, x0 + side) x [y0, y0 + side) of the original image, resized to size x size."""

    x0: int
    y0: int
    side: int
    size: int

    @property
    def scale(self) -> float:
        return self.size / self.side

    def to_norm(self, pts):
        pts = np.asarray(pts, float)
        return (pts - [self.x0, self.y0]) * self.scale

    def to_original(self, pts):
        pts = np.asarray(pts, float)
        return pts / self.scale + [self.x0, self.y0]

    def boxes_to_original(self, boxes):
        b = np.asarray(boxes, float).reshape(-1, 4)
        return np.hstack([self.to_original(b[:, :2]), self.to_original(b[:, 2:])])

    def boxes_to_norm(self, boxes):
        b = np.asarray(boxes, float).reshape(-1, 4)
        return np.hstack([self.to_norm(b[:, :2]), self.to_norm(b[:, 2:])])

    def to_dict(self) -> dict:
        return asdict(self)


def background_threshold(v: np.ndarray) -> int:
    """Threshold between the surround and the retina. The surround level is the darkest of the four corner
    medians (black in most cameras, grey in some); the threshold sits a small share of the way from there to
    the bright end of the image. Otsu is not used: with a black surround it often splits dim from bright retina."""
    h, w = v.shape
    k = max(4, int(0.04 * min(h, w)))
    bg = min(float(np.median(c)) for c in (v[:k, :k], v[:k, -k:], v[-k:, :k], v[-k:, -k:]))
    return int(bg + np.clip(0.12 * (np.percentile(v, 99) - bg), 8, 30))


def fit_circle(pts: np.ndarray, iters: int = 5):
    """Algebraic (Kasa) circle fit with repeated trimming of outliers (3 robust sigma)."""
    pts = np.asarray(pts, float)
    keep = np.ones(len(pts), bool)
    cx = cy = r = np.nan
    for _ in range(iters):
        x, y = pts[keep, 0], pts[keep, 1]
        if len(x) < 10:
            break
        A = np.column_stack([x, y, np.ones_like(x)])
        a, b, c = np.linalg.lstsq(A, -(x**2 + y**2), rcond=None)[0]
        cx, cy = -a / 2, -b / 2
        r = np.sqrt(max(cx**2 + cy**2 - c, 0.0))
        d = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        new = d < max(1.5, 3 * 1.4826 * np.median(d[keep]))
        if np.array_equal(new, keep):
            break
        keep = new
    return cx, cy, r, keep


def boundary_points(mask: np.ndarray) -> np.ndarray:
    """First and last foreground pixel of every row and column, without those lying on the image border."""
    h, w = mask.shape
    pts = []
    rows = np.flatnonzero(mask.any(1))
    for y in rows:
        xs = np.flatnonzero(mask[y])
        pts += [(xs[0], y + 0.5), (xs[-1] + 1, y + 0.5)]
    cols = np.flatnonzero(mask.any(0))
    for x in cols:
        ys = np.flatnonzero(mask[:, x])
        pts += [(x + 0.5, ys[0]), (x + 0.5, ys[-1] + 1)]
    pts = np.array(pts, float).reshape(-1, 2)
    inside = (pts[:, 0] > 1) & (pts[:, 0] < w - 1) & (pts[:, 1] > 1) & (pts[:, 1] < h - 1)
    return pts[inside]


def find_fov(img: np.ndarray, analysis_width: int = 512) -> Fov:
    """Circle of the illuminated retina. The circle may be cut by the top and bottom edges of the image."""
    h, w = img.shape[:2]
    s = min(1.0, analysis_width / w)
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    v = small.max(axis=2) if small.ndim == 3 else small
    t = background_threshold(v)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((v > t).astype(np.uint8), connectivity=4)
    if n < 2:
        return Fov(w / 2, h / 2, max(w, h) / 2, w, h, False)
    mask = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = boundary_points(mask)
    if len(pts) >= 20:
        cx, cy, r, keep = fit_circle(pts)
        if np.isfinite(r) and r > 0.2 * min(mask.shape) and keep.mean() > 0.5:
            return Fov(cx / s, cy / s, r / s, w, h, True)
    ys, xs = np.nonzero(mask)
    return Fov(xs.mean() / s, ys.mean() / s, 0.5 * max(np.ptp(xs), np.ptp(ys)) / s, w, h, False)


def norm_for(fov: Fov, size: int) -> Norm:
    return Norm(int(round(fov.cx - fov.r)), int(round(fov.cy - fov.r)), max(1, int(round(2 * fov.r))), size)


def normalize(img: np.ndarray, fov: Fov, size: int) -> tuple[np.ndarray, Norm]:
    """Crop the square around the field-of-view circle (padding with black), resize to size and black out
    everything outside the circle."""
    nm = norm_for(fov, size)
    h, w = img.shape[:2]
    pad = [max(0, -nm.y0), max(0, nm.y0 + nm.side - h), max(0, -nm.x0), max(0, nm.x0 + nm.side - w)]
    src = cv2.copyMakeBorder(img, *pad, cv2.BORDER_CONSTANT, value=0) if any(pad) else img
    y0, x0 = nm.y0 + pad[0], nm.x0 + pad[2]
    crop = src[y0 : y0 + nm.side, x0 : x0 + nm.side]
    interp = cv2.INTER_AREA if nm.side > size else cv2.INTER_CUBIC
    out = cv2.resize(crop, (size, size), interpolation=interp)
    c = nm.to_norm([fov.cx, fov.cy])
    yy, xx = np.mgrid[:size, :size]
    out[np.hypot(xx + 0.5 - c[0], yy + 0.5 - c[1]) > fov.r * nm.scale + 1] = 0
    return out, nm
