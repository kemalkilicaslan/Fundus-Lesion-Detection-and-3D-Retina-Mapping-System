import numpy as np
import pytest
from conftest import synthetic_fundus

from retina3d.fov import background_threshold, find_fov, fit_circle, normalize


def test_fit_circle_ignores_outliers(rng):
    t = rng.uniform(0, 2 * np.pi, 300)
    pts = np.column_stack([100 + 50 * np.cos(t), 80 + 50 * np.sin(t)]) + rng.normal(0, 0.2, (300, 2))
    pts[:30] = rng.uniform(0, 200, (30, 2))
    cx, cy, r, keep = fit_circle(pts)
    assert abs(cx - 100) < 0.2 and abs(cy - 80) < 0.2 and abs(r - 50) < 0.2
    assert keep[30:].mean() > 0.95


@pytest.mark.parametrize("bg", [0, 40])
def test_threshold_sits_just_above_the_surround(bg):
    v = np.full((100, 100), bg, np.uint8)
    v[20:80, 20:80] = np.linspace(bg + 40, 220, 3600).reshape(60, 60)  # dim periphery to bright centre
    assert bg + 8 <= background_threshold(v) < bg + 40


def test_find_fov_on_grey_surround():
    img = synthetic_fundus(text=False)
    img[img.sum(2) == 0] = 40
    fov = find_fov(img)
    assert fov.fitted and abs(fov.r - 640) < 6.4


@pytest.mark.parametrize("cx,cy,r", [(820.0, 600.0, 640.0), (800.0, 600.0, 560.0), (700.0, 650.0, 700.0)])
def test_find_fov_on_clipped_circle_with_caption(cx, cy, r):
    img = synthetic_fundus(cx=cx, cy=cy, r=r)
    fov = find_fov(img)
    assert fov.fitted
    assert abs(fov.cx - cx) < 0.01 * r and abs(fov.cy - cy) < 0.01 * r and abs(fov.r - r) < 0.01 * r


def test_normalize_centres_the_circle_and_round_trips():
    img = synthetic_fundus()
    fov = find_fov(img)
    out, nm = normalize(img, fov, 512)
    assert out.shape == (512, 512, 3)
    c = nm.to_norm([fov.cx, fov.cy])
    assert np.allclose(c, 256, atol=2)
    assert out[5, 5].sum() == 0 and out[256, 256].sum() > 0  # corner outside the circle is black
    pts = np.array([[10.0, 20.0], [900.0, 700.0]])
    assert np.allclose(nm.to_original(nm.to_norm(pts)), pts)
    boxes = np.array([[100.0, 200.0, 140.0, 260.0]])
    assert np.allclose(nm.boxes_to_original(nm.boxes_to_norm(boxes)), boxes)
