"""Scene building on a synthetic photograph, with detections passed in (no model needed)."""

import json

import cv2
import numpy as np
from conftest import synthetic_fundus

from retina3d.config import Config
from retina3d.draw import overlay
from retina3d.eye import EyeModel
from retina3d.landmarks import Landmarks, classical_disc, classical_fovea, from_boxes, resolve
from retina3d.pipeline import Lesions, analyze, ring_points, scale_scene


def fundus_with_landmarks():
    img = synthetic_fundus(w=1600, h=1200, cx=800, cy=600, r=620, text=False)
    disc, disc_d = np.array([1080.0, 560.0]), 150.0  # right eye: disc right of the fovea
    fovea = disc - [2.5 * disc_d, -0.25 * disc_d]
    cv2.circle(img, tuple(disc.astype(int)), int(disc_d / 2), (170, 220, 245), -1)
    cv2.circle(img, tuple(fovea.astype(int)), 60, (10, 30, 90), -1)
    return img, disc, disc_d, fovea


def test_classical_fovea_finds_the_dark_spot():
    img, disc, disc_d, fovea = fundus_with_landmarks()
    f = classical_fovea(img, disc, disc_d, [800, 600], 620)
    assert np.hypot(*(np.subtract(f, fovea))) < 0.25 * disc_d


def test_classical_disc_does_not_spill_into_bright_retina():
    img = synthetic_fundus(w=1600, h=1200, cx=800, cy=600, r=620, text=False)
    disc, disc_d = np.array([1080.0, 560.0]), 150.0
    yy, xx = np.mgrid[:1200, :1600]
    inside = np.hypot(xx + 0.5 - 800, yy + 0.5 - 600) <= 620
    glow = 80 * np.exp(-((xx - 930) ** 2 + (yy - 520) ** 2) / (2 * 130.0**2))  # brighter retina beside the disc
    for ch in (1, 2):
        v = img[:, :, ch].astype(float)
        v[inside] += glow[inside]
        img[:, :, ch] = np.clip(v, 0, 255)
    cv2.circle(img, tuple(disc.astype(int)), int(disc_d / 2), (170, 220, 245), -1)
    c, d = classical_disc(img, [800, 600], 620)  # the half-height region alone sits 0.8 DD off, clipped in size
    assert np.hypot(*(np.subtract(c, disc))) < 0.1 * disc_d and abs(d - disc_d) < 0.1 * disc_d


def test_from_boxes_and_resolve():
    img, disc, disc_d, fovea = fundus_with_landmarks()
    r = disc_d / 2
    boxes = [[*(disc - r), *(disc + r)], [0, 0, 10, 10], [*(disc - 20), *(disc + 20)]]
    lm = from_boxes(boxes, [0.9, 0.3, 0.8], [0, 1, 1], ["optic disc", "fovea"])
    assert np.allclose(lm.disc, disc) and np.isclose(lm.disc_d, disc_d)
    fixed = resolve(lm, img, [800, 600], 620)  # fovea on the disc is implausible -> classical finder
    assert fixed.source["fovea"] == "classical" and np.hypot(*(np.subtract(fixed.fovea, fovea))) < 0.25 * disc_d


def test_analyze_builds_a_consistent_scene():
    img, disc, disc_d, fovea = fundus_with_landmarks()
    cfg = Config()
    lm = Landmarks(disc.tolist(), disc_d, 0.9, fovea.tolist(), 0.9, {"disc": "label", "fovea": "label"})
    on_fovea = [fovea[0] - 3, fovea[1] - 3, fovea[0] + 3, fovea[1] + 3]
    nasal = [disc[0] + 250, disc[1] - 4, disc[0] + 258, disc[1] + 4]  # beyond the disc
    boxes = np.array([on_fovea, nasal], float)
    les = Lesions(boxes, np.array([0.9, 0.7]), np.array([2, 1]), list(cfg.lesions.classes))
    scene = analyze(img, cfg, "synthetic", landmarks=lm, lesions=les)

    assert scene["eye"]["laterality"] == "right" and scene["qc"]["scale_source"] == "disc_fovea"
    assert scene["lesions"][0]["region"] == "center" and scene["lesions"][0]["dist_mm"] < 0.05
    assert scene["lesions"][1]["region"] == "outside" and scene["lesions"][1]["ecc_deg"] > 15.6
    assert 1.2 < scene["qc"]["disc_mm"] < 2.6 and not scene["qc"]["flags"]
    assert scene["summary"]["count"] == {"hard exudate": 0, "retinal hemorrhage": 1, "microaneurysm": 1,
                                         "soft exudate": 0}  # fmt: skip
    json.dumps(scene)  # serialisable

    eye = EyeModel.from_dict(scene["eye"])
    ring = ring_points(eye, 6.0)
    assert np.allclose(eye.fovea_distance_mm(eye.to_sphere(ring)), 3.0, atol=1e-6)

    small = scale_scene(scene, 0.5)
    e2 = EyeModel.from_dict(small["eye"])
    c = np.array(small["lesions"][1]["box"]).reshape(2, 2).mean(0)
    assert np.allclose(e2.to_sphere([c])[0], scene["lesions"][1]["xyz"], atol=1e-2)

    out = overlay(img, scene)
    assert out.shape == img.shape and not np.array_equal(out, img)


def test_without_a_model_the_classical_finders_place_disc_and_fovea():
    img, disc, disc_d, fovea = fundus_with_landmarks()
    scene = analyze(img, Config(), "no-model")
    lm = scene["landmarks"]
    assert lm["source"] == {"disc": "classical", "fovea": "classical"}
    assert np.hypot(*(np.subtract(lm["disc"], disc))) < 0.2 * disc_d and abs(lm["disc_d"] - disc_d) < 0.25 * disc_d
    assert np.hypot(*(np.subtract(lm["fovea"], fovea))) < 0.25 * disc_d
    assert scene["eye"]["laterality"] == "right" and scene["lesions"] == []


def test_classical_disc_on_a_blank_field_is_flagged_not_fatal():
    scene = analyze(synthetic_fundus(text=False), Config(), "plain")
    assert scene["lesions"] == [] and scene["qc"]["field_deg"] is not None
