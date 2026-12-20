import cv2
import numpy as np
import pytest

from retina3d.config import EyeConfig
from retina3d.eye import camera_rays, rotation_between


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def eye_cfg():
    return EyeConfig()


def synthetic_fundus(w=1600, h=1200, cx=820.0, cy=600.0, r=640.0, text=True, seed=0):
    """Orange retina on black, cut by the top and bottom edges, with a white caption in a corner."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    inside = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy) <= r
    img = np.zeros((h, w, 3), np.uint8)
    base = np.array([30, 80, 190], float)  # BGR orange-red
    shade = 0.75 + 0.25 * (1 - np.hypot(xx - cx, yy - cy) / r)
    img[inside] = np.clip(base * shade[inside][:, None] + rng.normal(0, 6, (inside.sum(), 3)), 0, 255)
    if text:
        cv2.putText(img, "CAMERA 45 deg 2016-01-01", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return img


def place(f, cx, cy, fovea_dir, disc_angle_deg, disc_azimuth_deg, projection="equidistant"):
    """Image points of a fovea seen along fovea_dir and a disc disc_angle_deg away from it (camera model)."""
    from retina3d.eye import PROJECTIONS

    _, ginv = PROJECTIONS[projection]
    a, phi = np.radians(disc_angle_deg), np.radians(disc_azimuth_deg)
    local = np.array([np.sin(a) * np.cos(phi), np.sin(a) * np.sin(phi), np.cos(a)])
    disc_dir = rotation_between([0, 0, 1], fovea_dir) @ local

    def to_px(d):
        d = d / np.linalg.norm(d)
        theta, ang = np.arccos(d[2]), np.arctan2(d[1], d[0])
        rho = f * ginv(theta)
        return np.array([cx + rho * np.cos(ang), cy + rho * np.sin(ang)])

    fovea, disc = to_px(np.asarray(fovea_dir, float)), to_px(disc_dir)
    assert np.allclose(camera_rays([fovea], cx, cy, f, projection)[0], fovea_dir / np.linalg.norm(fovea_dir))
    return fovea, disc
