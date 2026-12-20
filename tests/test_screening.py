import copy
import csv
import zipfile

import numpy as np
import pytest
from conftest import place

from retina3d import idrid
from retina3d.config import Config
from retina3d.eye import build_eye
from retina3d.fov import Fov, norm_for
from retina3d.landmarks import Landmarks
from retina3d.pipeline import Lesions, build_scene
from retina3d.screening import auc, binary, edge_dd, screen, wilson

EX, HE, MA, SE = range(4)


def rules(**kw):
    cfg = Config()
    for k, v in kw.items():
        setattr(cfg.screening, k, v)
    return cfg


def scene_with(items, disc_d=150.0, fovea=True, cfg=None):
    """A right eye seen by a 45 degree camera, with lesions given as (class, box). The rules use the measured
    disc and call DR referable from one lesion, so that each test below can see one effect at a time."""
    cfg = cfg or rules(dd="measured", min_lesions=1)
    fov = Fov(1000.0, 800.0, 750.0, 2000, 1600)
    fv, dc = place(1700.0, fov.cx, fov.cy, np.array([-0.1, 0.02, 1.0]), cfg.eye.disc_fovea_deg, -5.5)
    eye = build_eye(fov, cfg.eye, disc=dc, fovea=fv if fovea else None)
    les = Lesions(np.array([b for _, b in items], float).reshape(-1, 4), np.full(len(items), 0.9),
                  np.array([c for c, _ in items], int), list(cfg.lesions.classes))  # fmt: skip
    lm = Landmarks(disc=list(dc), disc_d=disc_d, fovea=list(fv) if fovea else None)
    return build_scene("t", fov, norm_for(fov, cfg.fov.size), eye, lm, les, cfg), fv


def box(x, y, a=10.0):
    return [x - a, y - a, x + a, y + a]


def test_macular_edema_grades_follow_the_nearest_exudate():
    s, (fx, fy) = scene_with([])
    dd_px = 150.0  # the measured disc is the unit; it is plausible here
    assert s["screening"]["dd_source"] == "measured"
    near, _ = scene_with([(EX, box(fx + 0.5 * dd_px, fy)), (EX, box(fx + 4 * dd_px, fy))])
    far, _ = scene_with([(EX, box(fx - 3 * dd_px, fy - 2 * dd_px))])
    none, _ = scene_with([(HE, box(fx + 20, fy)), (MA, box(fx, fy + 30))])
    assert near["screening"]["dme"] == dict(grade=2, exudates=2, nearest_dd=pytest.approx(0.43, abs=0.1),
                                            within_1dd=1)  # fmt: skip
    assert far["screening"]["dme"]["grade"] == 1 and far["screening"]["dme"]["nearest_dd"] > 2.5
    assert none["screening"]["dme"]["grade"] == 0 and none["screening"]["dme"]["nearest_dd"] is None


def test_distance_is_to_the_nearest_point_of_the_box():
    from retina3d.eye import EyeModel

    _, (fx, fy) = scene_with([])
    s, _ = scene_with([(EX, [fx - 40, fy - 40, fx + 40, fy + 40]), (EX, [fx + 100, fy - 5, fx + 400, fy + 5])])
    d = edge_dd(s, EyeModel.from_dict(s["eye"]), s["screening"]["dd_mm"])
    assert d[0] < 1e-12  # the fovea is inside the box (0 up to rounding)
    centre = s["lesions"][1]["dist_mm"] / s["screening"]["dd_mm"]
    assert d[1] < centre  # the near edge, not the centre


def test_an_implausible_disc_is_not_used_as_the_unit():
    s, _ = scene_with([], disc_d=400.0)
    assert s["qc"]["disc_mm"] > Config().qc.disc_mm[1]
    assert s["screening"]["dd_source"] == "typical" and s["screening"]["dd_mm"] == pytest.approx(1.8)


def test_no_fovea_means_no_macular_grade():
    s, _ = scene_with([(EX, box(900, 800))], fovea=False)
    assert s["screening"]["dme"]["grade"] is None


def test_referable_dr_needs_more_than_microaneurysms():
    cfg = Config()
    ma, (fx, fy) = scene_with([(MA, box(900, 800)), (MA, box(950, 700))])
    he, _ = scene_with([(HE, box(900, 800)), (SE, box(1200, 600))])
    assert not ma["screening"]["dr"]["referable"] and ma["screening"]["dr"]["microaneurysms"] == 2
    assert he["screening"]["dr"]["referable"] and he["screening"]["dr"]["lesions"] == 2
    strict = copy.deepcopy(cfg)
    strict.screening.min_lesions = 3
    assert not screen(he, strict)["dr"]["referable"]


def test_default_rules_are_the_ones_chosen_on_idrid_train():
    _, (fx, fy) = scene_with([])
    s, _ = scene_with([(HE, box(900 + 30 * i, 700)) for i in range(7)] + [(EX, box(fx + 60, fy))])
    r = screen(s, Config())
    assert r["dd_source"] == "typical" and r["dd_mm"] == pytest.approx(1.8)
    assert r["dr"] == dict(referable=True, lesions=8, microaneurysms=0, needed=8)
    s.update(lesions=s["lesions"][1:])
    assert not screen(s, Config())["dr"]["referable"]


def test_settings_are_chosen_on_train_and_kept_for_test():
    def row(split, dme, found, typical, lesions, dr):
        return dict(split=split, dme=dme, dme_found_measured=found, dme_found_typical=typical, dme_labelled=dme,
                    referable_lesions=lesions, dr=dr, disc_err_dd=0.1, fovea_err_dd=0.2)  # fmt: skip

    train = [row("train", 2, 0, 2, 9, 3), row("train", 0, 0, 0, 1, 0), row("train", 2, 2, 2, 12, 2),
             row("train", 0, 0, 0, 3, 1)]  # fmt: skip
    test = [row("test", 2, 2, 0, 5, 2), row("test", 0, 0, 0, 0, 0)]  # measured would win here
    s = idrid.summarize(train + test, min_lesions_grid=range(1, 15))
    assert s["train"]["dme_dd"] == s["test"]["dme_dd"] == "typical"
    assert s["test"]["dme"]["within_1dd"]["sensitivity"] == 0.0
    assert s["train"]["dr_min_lesions"] == s["test"]["dr_min_lesions"] == 4
    assert s["test"]["dr_referable"]["tp"] == 1


def test_binary_and_auc():
    r = binary([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert (r["tp"], r["fp"], r["tn"], r["fn"]) == (2, 1, 1, 1)
    assert r["sensitivity"] == pytest.approx(2 / 3) and r["specificity"] == pytest.approx(0.5)
    assert auc([3, 2, 1, 0], [1, 1, 0, 0]) == 1.0
    assert auc([1, 1, 1, 1], [1, 0, 1, 0]) == 0.5
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(1 - hi) and 0.23 < lo < 0.24
    assert wilson(0, 20)[0] == 0.0 and r["sensitivity_ci"] == wilson(2, 3)


def test_idrid_archives_are_read_by_name(tmp_path):
    """A miniature of parts B and C: images and label tables in the IDRiD layout, with the empty rows of the
    real tables, and an entry that tries to leave the output folder."""
    b, c = tmp_path / "B.zip", tmp_path / "C.zip"
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("B. Disease Grading/1. Original Images/a. Training Set/IDRiD_001.jpg", b"train-1")
        z.writestr("B. Disease Grading/1. Original Images/b. Testing Set/IDRiD_001.jpg", b"test-1")
        z.writestr("B. Disease Grading/../../evil.jpg", b"x")
        z.writestr("B. Disease Grading/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv",
                   "Image name,Retinopathy grade,Risk of macular edema ,,\nIDRiD_001,3,2,,\n")  # fmt: skip
        z.writestr("B. Disease Grading/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv",
                   "Image name,Retinopathy grade,Risk of macular edema \nIDRiD_001,0,0\n")  # fmt: skip
    with zipfile.ZipFile(c, "w") as z:
        for split, word in (("a.", "Training"), ("b.", "Testing")):
            root = "C. Localization/2. Groundtruths"
            z.writestr(f"{root}/1. Optic Disc Center Location/{split} IDRiD_OD_Center_{word} Set_Markups.csv",
                       "Image No,X- Coordinate,Y - Coordinate,,\nIDRiD_001,100,200,,\n,,,,\n")  # fmt: skip
            z.writestr(f"{root}/2. Fovea Center Location/IDRiD_Fovea_Center_{word} Set_Markups.csv",
                       "Image No,X- Coordinate,Y - Coordinate\nIDRiD_001,300,250\n")  # fmt: skip
    out = idrid.fetch(tmp_path / "idrid", {"grading": b, "localization": c}, log=lambda *a: None)
    cases = idrid.read(out)
    assert [(x.split, x.dr, x.dme, x.disc, x.fovea) for x in cases] == [
        ("test", 0, 0, (100.0, 200.0), (300.0, 250.0)),
        ("train", 3, 2, (100.0, 200.0), (300.0, 250.0)),
    ]
    assert cases[1].image.read_bytes() == b"train-1"
    assert not (tmp_path / "evil.jpg").exists()
    with open(out / "labels.csv") as f:
        assert len(list(csv.DictReader(f))) == 2
