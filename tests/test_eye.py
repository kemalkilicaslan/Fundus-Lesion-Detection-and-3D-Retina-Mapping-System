import numpy as np
import pytest
from conftest import place

from retina3d.eye import PROJECTIONS, build_eye, camera_rays, rotation_between, solve_focal
from retina3d.fov import Fov

FOV = Fov(1000.0, 800.0, 750.0, 2000, 1600)


def test_rotation_between(rng):
    for _ in range(20):
        a, b = rng.normal(size=3), rng.normal(size=3)
        R = rotation_between(a, b)
        assert np.allclose(R @ (a / np.linalg.norm(a)), b / np.linalg.norm(b))
        assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    R = rotation_between([0, 0, 1], [0, 0, -1])
    assert np.allclose(R @ [0, 0, 1], [0, 0, -1]) and np.isclose(np.linalg.det(R), 1)


@pytest.mark.parametrize("projection", list(PROJECTIONS))
def test_camera_rays_are_unit_and_centre_is_axis(projection):
    r = camera_rays([[1000, 800], [1300, 500], [10, 1500]], 1000, 800, 900, projection)
    assert np.allclose(np.linalg.norm(r, axis=1), 1) and np.allclose(r[0], [0, 0, 1])


@pytest.mark.parametrize("projection", list(PROJECTIONS))
@pytest.mark.parametrize("fovea_dir", [[0.0, 0.0, 1.0], [-0.12, 0.03, 1.0], [-0.25, -0.05, 1.0]])
def test_solve_focal_recovers_the_camera(projection, fovea_dir):
    f_true = 1700.0
    fovea, disc = place(f_true, FOV.cx, FOV.cy, np.array(fovea_dir), 15.6, -5.5, projection)
    assert np.isclose(solve_focal(fovea, disc, FOV.cx, FOV.cy, 15.6, projection), f_true, rtol=1e-7)


@pytest.fixture
def right_eye(eye_cfg):
    fovea, disc = place(1700.0, FOV.cx, FOV.cy, np.array([-0.1, 0.02, 1.0]), 15.6, -5.5)
    return build_eye(FOV, eye_cfg, disc=disc, fovea=fovea), fovea, disc


def test_fovea_is_the_posterior_pole_and_disc_is_15_6_degrees_away(right_eye):
    eye, fovea, disc = right_eye
    P = eye.to_sphere([fovea, disc])
    assert np.allclose(P[0], [0, 0, eye.R], atol=1e-9)
    assert np.allclose(np.linalg.norm(P, axis=1), eye.R)
    assert np.allclose(eye.eccentricity_deg([fovea, disc]), [0, 15.6], atol=1e-6)
    # reduced eye: about 0.29-0.30 mm of retina per degree near the fovea; disc-fovea arc about 4.5 mm
    assert 4.3 < eye.fovea_distance_mm(P[1])[0] < 4.8
    assert eye.laterality == "right" and eye.scale_source == "disc_fovea"


def test_small_angle_scale_is_about_0_3_mm_per_degree(right_eye):
    eye, fovea, _ = right_eye
    for d_px in (2.0, 10.0):
        p = np.array([fovea[0], fovea[1] - d_px])
        mm = eye.fovea_distance_mm(eye.to_sphere([p]))[0]
        deg = eye.eccentricity_deg([p])[0]
        assert np.isclose(mm / deg, 17 * np.pi / 180, rtol=0.01)


@pytest.mark.parametrize("projection", list(PROJECTIONS))
def test_image_sphere_round_trip(eye_cfg, projection, rng):
    eye_cfg.projection = projection
    fovea, disc = place(1500.0, FOV.cx, FOV.cy, np.array([0.05, -0.04, 1.0]), 15.6, 185.0, projection)
    eye = build_eye(FOV, eye_cfg, disc=disc, fovea=fovea)
    uv = np.column_stack([rng.uniform(300, 1700, 200), rng.uniform(100, 1500, 200)])
    assert np.allclose(eye.to_image(eye.to_sphere(uv)), uv, atol=1e-6)
    assert eye.laterality == "left"


def test_regions_follow_the_etdrs_grid(right_eye):
    eye, fovea, disc = right_eye
    toward_disc = (disc - fovea) / np.linalg.norm(disc - fovea)
    px_per_mm = 1 / (eye.fovea_distance_mm(eye.to_sphere([fovea + toward_disc]))[0])

    def at(direction, mm):
        return fovea + np.asarray(direction, float) * mm * px_per_mm

    pts = eye.to_sphere([fovea, at(toward_disc, 1.0), at(-toward_disc, 1.0), at([0, -1], 2.0), at([0, 1], 2.0),
                         at(toward_disc, 5.0)])  # fmt: skip
    assert eye.regions(pts) == ["center", "inner_nasal", "inner_temporal", "outer_superior", "outer_inferior",
                                "outside"]  # fmt: skip


def test_left_eye_mirrors_nasal_and_temporal(eye_cfg):
    fovea, disc = place(1700.0, FOV.cx, FOV.cy, np.array([0.1, 0.02, 1.0]), 15.6, 185.5)
    eye = build_eye(FOV, eye_cfg, disc=disc, fovea=fovea)
    assert eye.laterality == "left"
    p = eye.to_sphere([fovea + 0.45 * (disc - fovea), fovea - 0.45 * (disc - fovea)])
    assert eye.regions(p) == ["outer_nasal", "outer_temporal"]


def test_fallback_uses_the_nominal_field(eye_cfg):
    eye = build_eye(FOV, eye_cfg)
    assert eye.scale_source == "fallback" and eye.laterality is None
    assert np.isclose(eye.field_deg(FOV.r), 45.0)
    assert eye.regions(eye.to_sphere([[1000, 800]])) == [None]


def test_disc_diameter_and_dict_round_trip(right_eye):
    eye, _, disc = right_eye
    px_per_deg = eye.f * np.pi / 180
    d_mm = eye.disc_diameter_mm(disc, 6.0 * px_per_deg)  # a disc of ~6 deg is ~1.8 mm
    assert 1.6 < d_mm < 2.0
    again = type(eye).from_dict(eye.to_dict())
    assert np.allclose(again.to_sphere([disc]), eye.to_sphere([disc]))
