"""Dataset builders, VLM labelling (with a fake API) and metrics."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_fundus

from retina3d import vlm
from retina3d.config import Config
from retina3d.datasets import build_landmark_set, build_lesion_tiles, read_labels, read_landmark_labels, read_yolo
from retina3d.evaluate import landmark_errors, lesion_metrics, projection_check, summarize_landmarks
from retina3d.fov import Fov
from retina3d.landmarks import Landmarks


@pytest.fixture
def ddr(tmp_path):
    """A tiny Platform-style export: 2 train + 1 test image, original DDR class order."""
    root = tmp_path / "ddr"
    names = ["hard exudate", "retinal hemorrhage", "microaneurysm", "soft exudate"]
    (root).mkdir()
    (root / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
                                    + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))  # fmt: skip
    for k, split in enumerate(["train", "train", "test"]):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        img = synthetic_fundus(w=800, h=600, cx=400, cy=300, r=310, text=False, seed=k)
        cv2.imwrite(str(root / "images" / split / f"img{k}.jpg"), img)
        # a microaneurysm near the centre and a hemorrhage at the right
        (root / "labels" / split / f"img{k}.txt").write_text("2 0.5 0.5 0.01 0.0133\n1 0.8 0.5 0.05 0.0667\n")
    return root


def test_read_yolo(ddr):
    names, samples = read_yolo(ddr)
    assert names[2] == "microaneurysm" and [s.split for s in samples] == ["train", "train", "test"]
    cls, boxes = read_labels(samples[0].label, 800, 600)
    assert list(cls) == [2, 1] and np.allclose(boxes[0], [396, 296, 404, 304], atol=0.05)


def test_build_lesion_tiles(ddr, tmp_path):
    cfg = Config()
    cfg.fov.size, cfg.tiles.size, cfg.tiles.min_overlap = 384, 224, 32
    z = build_lesion_tiles(ddr, tmp_path / "tiles", cfg, log=lambda *_: None)
    assert z.exists()
    names, samples = read_yolo(tmp_path / "tiles")
    assert names == cfg.lesions.classes and len(samples) == 3 * 4
    labels = [read_labels(s.label, 224, 224) for s in samples]
    assert sum(len(c) for c, _ in labels) >= 3 * 2  # every lesion lands in at least one tile
    tf = json.loads((tmp_path / "tiles" / "transforms.json").read_text())
    assert set(tf) == {"img0", "img1", "img2"} and tf["img2"]["split"] == "test"


class FakePlatform:
    """Returns a disc and two fovea candidates in the coordinates of the uploaded (normalised) image."""

    def __init__(self):
        self.calls = 0

    def predict(self, jpeg, classes, model):
        self.calls += 1
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        s = img.shape[0]
        assert classes == ["optic disc", "fovea"] and s == 256
        return [dict(name="optic disc", box=dict(x1=0.7 * s, y1=0.45 * s, x2=0.8 * s, y2=0.55 * s)),
                dict(name="fovea", box=dict(x1=0.43 * s, y1=0.48 * s, x2=0.47 * s, y2=0.52 * s)),
                dict(name="fovea", box=dict(x1=0.05 * s, y1=0.1 * s, x2=0.09 * s, y2=0.14 * s))]  # fmt: skip


def test_vlm_labels_and_landmark_set(ddr, tmp_path):
    cfg = Config()
    cfg.vlm.image_size, cfg.vlm.workers = 256, 2
    fake = FakePlatform()
    out = vlm.run(ddr, tmp_path / "vlm", cfg, fake, "vlm-4b", log=lambda *_: None)
    assert fake.calls == 3
    vlm.run(ddr, tmp_path / "vlm", cfg, fake, "vlm-4b", log=lambda *_: None)
    assert fake.calls == 3  # cached
    rec = json.loads((out / "img0.json").read_text())
    lm = Landmarks.from_dict(rec["landmarks"])
    # disc at 0.75 of the normalised square; the square spans the field circle (centre 400, radius 310)
    assert abs(lm.disc[0] - (400 - 310 + 0.75 * 620)) < 3 and abs(lm.fovea[0] - (400 - 310 + 0.45 * 620)) < 3

    build_landmark_set(ddr, out, tmp_path / "lmk", cfg, size=256, log=lambda *_: None)
    back = read_landmark_labels(tmp_path / "lmk", ddr, cfg)
    assert np.allclose(back["img0"].disc, lm.disc, atol=2) and np.allclose(back["img0"].fovea, lm.fovea, atol=2)
    assert np.isclose(back["img0"].disc_d, lm.disc_d, rtol=0.02)

    # the same labels exported with the classes in the other order, and without transforms.json
    (tmp_path / "lmk" / "transforms.json").unlink()
    y = tmp_path / "lmk" / "data.yaml"
    y.write_text(y.read_text().replace("0: optic disc", "0: FOVEA_TMP").replace("1: fovea", "1: optic disc")
                 .replace("0: FOVEA_TMP", "0: fovea"))  # fmt: skip
    for f in (tmp_path / "lmk" / "labels").rglob("*.txt"):
        f.write_text("".join(f"{1 - int(r.split()[0])} {r.split(maxsplit=1)[1]}\n" for r in f.read_text().splitlines()))
    again = read_landmark_labels(tmp_path / "lmk", ddr, cfg)
    assert np.allclose(again["img0"].disc, lm.disc, atol=2) and np.allclose(again["img0"].fovea, lm.fovea, atol=2)


def test_vlm_pick_prefers_round_plausible_disc():
    fov = Fov(500, 500, 450, 1000, 1000)
    dets = [dict(name="optic disc", box=[0, 0, 600, 100]), dict(name="optic disc", box=[700, 450, 820, 570]),
            dict(name="fovea", box=[380, 490, 400, 510]), dict(name="fovea", box=[750, 500, 760, 510])]  # fmt: skip
    lm = vlm.pick(dets, fov)
    assert np.allclose(lm.disc, [760, 510]) and np.allclose(lm.fovea, [390, 500])


def test_lesion_metrics_perfect_and_with_false_positives():
    gts = [(np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float), np.array([0, 1]))] * 4
    perfect = [(g[0], np.array([0.9, 0.8]), g[1]) for g in gts]
    m = lesion_metrics(perfect, gts, ["a", "b"])
    assert np.allclose(m.ap50[:2], 1) and np.allclose(m.froc[:2], 1)
    noisy = [(np.vstack([g[0], [[50, 50, 60, 60]] * 3]), np.array([0.9, 0.8, 0.95, 0.94, 0.93]), np.r_[g[1], 0, 0, 0])
             for g in gts]  # fmt: skip
    m = lesion_metrics(noisy, gts, ["a", "b"])
    assert m.loc[0, "sens@0.125"] == 0 and m.loc[0, "sens@4"] == 1 and m.loc[0, "ap50"] < 1


def test_landmark_errors_and_projection_check():
    truth = {"a": Landmarks([100, 100], 50, None, [0, 100]), "b": Landmarks([100, 100], 50, None, [0, 100])}
    pred = {"a": Landmarks([110, 100], 50, None, [0, 125], source={"disc": "model", "fovea": "model"})}
    df = landmark_errors(pred, truth)
    assert np.isclose(df.disc_err_dd[0], 0.2) and np.isclose(df.fovea_err_dd[0], 0.5) and not df.fovea_found[1]
    s = summarize_landmarks(df)
    assert s["disc"]["within"] == 0.5 and s["fovea"]["found"] == 0.5
    t = pd.DataFrame(dict(disc_mm=[1.7, 1.8, 1.9, 1.8], disc_offset=[0.1, 0.2, 0.3, 0.4], scale="disc_fovea",
                          field_deg=45.0))  # fmt: skip
    pc = projection_check({"equidistant": t})
    assert pc.n[0] == 4 and 0 < pc.disc_mm_cv[0] < 0.1
