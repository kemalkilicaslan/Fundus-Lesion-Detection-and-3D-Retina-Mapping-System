"""Reduced-eye model: from a pixel of a fundus photograph to a point on the retinal sphere, and back.

Frames
------
camera: x = image right, y = image down, z = into the eye (OpenCV convention), origin at the eye's nodal point.
eye:    origin at the centre O of the retinal sphere (radius R), z towards the posterior pole, which is the fovea.
        The nodal point N sits on the z axis, d_n = nodal_to_retina - R in front of O.

Model
-----
1. An image point at distance rho from the optical centre (the centre of the field-of-view circle) is seen at
   field angle theta = g(rho / f); g is the projection of the camera (equidistant by default).
2. f, in pixels per radian, comes from the fovea and the disc: their rays must be disc_fovea_deg apart, which is
   where the blind spot lies in the visual field. No camera calibration is needed.
3. The eye looks along the fovea's ray, so the rotation Q that maps the fovea ray onto +z turns camera rays into
   eye rays. A ray leaves N and meets the sphere at the retinal point.
4. Distances on the retina are arcs on the sphere; eccentricity is the angle at N from the fovea ray.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from .config import EyeConfig
from .fov import Fov

PROJECTIONS = {
    "equidistant": (lambda x: x, lambda t: t),
    "gnomonic": (np.arctan, np.tan),
    "stereographic": (lambda x: 2 * np.arctan(x / 2), lambda t: 2 * np.tan(t / 2)),
}
QUADRANTS = ["nasal", "superior", "temporal", "inferior"]
REGIONS = ["center"] + [f"{ring}_{q}" for ring in ("inner", "outer") for q in QUADRANTS] + ["outside"]


def rotation_between(a, b) -> np.ndarray:
    """Smallest rotation taking unit vector a onto unit vector b (Rodrigues)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -1 + 1e-12:  # opposite: turn 180 deg about any axis normal to a
        axis = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def camera_rays(uv, cx: float, cy: float, f: float, projection: str) -> np.ndarray:
    """Unit ray directions (camera frame) of image points."""
    g, _ = PROJECTIONS[projection]
    q = np.atleast_2d(np.asarray(uv, float)) - [cx, cy]
    rho = np.hypot(q[:, 0], q[:, 1])
    theta = g(rho / f)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(rho > 0, np.sin(theta) / rho, 0.0)
    return np.column_stack([q[:, 0] * k, q[:, 1] * k, np.cos(theta)])


def solve_focal(fovea, disc, cx: float, cy: float, target_deg: float, projection: str) -> float:
    """f (px / rad) for which the rays of the fovea and the disc are target_deg apart."""
    target = np.radians(target_deg)
    span = float(np.hypot(*(np.subtract(disc, fovea))))

    def gap(f):
        r = camera_rays([fovea, disc], cx, cy, f, projection)
        return float(np.arccos(np.clip(r[0] @ r[1], -1, 1))) - target

    lo, hi = span / target / 8, span / target * 8
    while gap(lo) < 0:
        lo /= 2
    while gap(hi) > 0:
        hi *= 2
    return brentq(gap, lo, hi, xtol=1e-9, rtol=1e-12)


@dataclass
class EyeModel:
    cx: float
    cy: float
    f: float
    projection: str = "equidistant"
    R: float = 12.0
    d_n: float = 5.0
    Q: np.ndarray = field(default_factory=lambda: np.eye(3))  # camera direction -> eye direction
    laterality: str | None = None  # "right" | "left"
    scale_source: str = "fallback"  # "disc_fovea" | "fallback"
    has_fovea: bool = False
    etdrs_mm: tuple = (1.0, 3.0, 6.0)

    @property
    def N(self) -> np.ndarray:
        return np.array([0.0, 0.0, -self.d_n])

    # ---- image -> eye ----------------------------------------------------------------------------------------
    def eye_rays(self, uv) -> np.ndarray:
        return camera_rays(uv, self.cx, self.cy, self.f, self.projection) @ self.Q.T

    def to_sphere(self, uv) -> np.ndarray:
        """Retinal points (eye frame, mm) of image points."""
        d = self.eye_rays(uv)
        nd = d @ self.N
        t = -nd + np.sqrt(nd**2 - self.N @ self.N + self.R**2)
        return self.N + t[:, None] * d

    def eccentricity_deg(self, uv) -> np.ndarray:
        """Angle at the nodal point between the fovea's ray and the point's ray (visual-field eccentricity)."""
        d = self.eye_rays(uv)
        return np.degrees(np.arctan2(np.hypot(d[:, 0], d[:, 1]), d[:, 2]))  # arctan2: exact near 0, unlike arccos

    # ---- eye -> image ----------------------------------------------------------------------------------------
    def to_image(self, pts) -> np.ndarray:
        """Image points of retinal points (the inverse of to_sphere on the visible part of the sphere)."""
        _, ginv = PROJECTIONS[self.projection]
        v = np.atleast_2d(np.asarray(pts, float)) - self.N
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        u = v @ self.Q  # eye -> camera is Q^T, applied to row vectors
        theta = np.arctan2(np.hypot(u[:, 0], u[:, 1]), u[:, 2])
        phi = np.arctan2(u[:, 1], u[:, 0])
        rho = self.f * ginv(theta)
        return np.column_stack([self.cx + rho * np.cos(phi), self.cy + rho * np.sin(phi)])

    # ---- measurements ----------------------------------------------------------------------------------------
    def arc_mm(self, a, b) -> np.ndarray:
        a, b = np.broadcast_arrays(np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float)))
        return self.R * np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1))

    def fovea_distance_mm(self, pts) -> np.ndarray:
        return self.arc_mm(pts, [[0.0, 0.0, self.R]])

    def field_deg(self, radius_px: float) -> float:
        g, _ = PROJECTIONS[self.projection]
        return float(np.degrees(2 * g(radius_px / self.f)))

    def disc_diameter_mm(self, centre, diameter_px: float) -> float:
        """Mean of the horizontal and vertical disc diameters measured as arcs on the retina."""
        x, y, h = centre[0], centre[1], diameter_px / 2
        p = self.to_sphere([[x - h, y], [x + h, y], [x, y - h], [x, y + h]])
        return float((self.arc_mm(p[0], p[1])[0] + self.arc_mm(p[2], p[3])[0]) / 2)

    def regions(self, pts) -> list[str | None]:
        """ETDRS subfield of each retinal point: centre, inner / outer ring x 4 quadrants, or outside."""
        if not self.has_fovea or self.laterality is None:
            return [None] * len(np.atleast_2d(pts))
        p = np.atleast_2d(pts)
        s = self.fovea_distance_mm(p)
        nasal = 1.0 if self.laterality == "right" else -1.0  # in a right eye the disc (nasal side) is image-right
        az = np.degrees(np.arctan2(-p[:, 1], nasal * p[:, 0]))  # 0 nasal, 90 superior, 180 temporal, -90 inferior
        q = np.array(QUADRANTS)[((az + 45) % 360 // 90).astype(int)]
        d0, d1, d2 = (d / 2 for d in self.etdrs_mm)
        out = []
        for si, qi in zip(s, q, strict=True):
            if si <= d0:
                out.append("center")
            elif si <= d1:
                out.append(f"inner_{qi}")
            elif si <= d2:
                out.append(f"outer_{qi}")
            else:
                out.append("outside")
        return out

    def to_dict(self) -> dict:
        return dict(cx=self.cx, cy=self.cy, f=self.f, projection=self.projection, R=self.R, d_n=self.d_n,
                    Q=self.Q.tolist(), laterality=self.laterality, scale_source=self.scale_source,
                    has_fovea=self.has_fovea, etdrs_mm=list(self.etdrs_mm))  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> EyeModel:
        d = dict(d)
        d["Q"] = np.asarray(d["Q"], float)
        d["etdrs_mm"] = tuple(d["etdrs_mm"])
        return cls(**d)


def build_eye(fov: Fov, cfg: EyeConfig, disc=None, fovea=None) -> EyeModel:
    """Eye model of one photograph. disc and fovea are image points (or None when not found)."""
    _, ginv = PROJECTIONS[cfg.projection]
    if disc is not None and fovea is not None:
        f = solve_focal(fovea, disc, fov.cx, fov.cy, cfg.disc_fovea_deg, cfg.projection)
        source = "disc_fovea"
    else:
        f = fov.r / ginv(np.radians(cfg.fallback_field_deg / 2))
        source = "fallback"
    Q = np.eye(3)
    if fovea is not None:
        Q = rotation_between(camera_rays([fovea], fov.cx, fov.cy, f, cfg.projection)[0], [0, 0, 1])
    lat = None
    if disc is not None and fovea is not None:
        lat = "right" if disc[0] > fovea[0] else "left"
    return EyeModel(fov.cx, fov.cy, float(f), cfg.projection, cfg.retina_radius_mm,
                    cfg.nodal_to_retina_mm - cfg.retina_radius_mm, Q, lat, source, fovea is not None,
                    tuple(cfg.etdrs_mm))  # fmt: skip
