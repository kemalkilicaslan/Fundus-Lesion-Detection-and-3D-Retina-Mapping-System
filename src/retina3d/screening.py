"""The two questions a diabetic eye screening programme asks of a photograph, answered from a scene.

Referable diabetic retinopathy: more than microaneurysms alone, i.e. moderate non-proliferative DR or worse (ICDR
grade 2 or more). Read from the lesions: at least `min_lesions` haemorrhages, hard exudates or soft exudates.
Microaneurysms alone are mild DR and do not count.

Macular edema risk, as graded in Messidor and IDRiD: 0, no hard exudate; 1, hard exudates, the nearest more than
one disc diameter from the centre of the fovea; 2, one within a disc diameter. Grade 2 is also the NHS England sign
of referable maculopathy "exudate within 1 disc diameter of the centre of the fovea" (M1). This is where the eye
model is needed: the distance runs on the retina, from the fovea to the nearest point of the exudate's box, and is
counted in disc diameters of this eye (its measured disc, when that is plausible; otherwise a typical one).

These are read-outs of a research prototype, not a diagnosis.
"""

from __future__ import annotations

import numpy as np

from .config import Config
from .eye import EyeModel

REFERABLE = ("hard exudate", "retinal hemorrhage", "soft exudate")
EXUDATE = "hard exudate"


def edge_dd(scene: dict, eye: EyeModel, dd_mm: float) -> list[float | None]:
    """Distance of each lesion from the centre of the fovea, in disc diameters, to the nearest point of its box."""
    if not eye.has_fovea or scene["landmarks"]["fovea"] is None:
        return [None] * len(scene["lesions"])
    fx, fy = scene["landmarks"]["fovea"]
    out = []
    for les in scene["lesions"]:
        x0, y0, x1, y1 = les["box"]
        p = eye.to_sphere([[min(max(fx, x0), x1), min(max(fy, y0), y1)]])
        out.append(float(eye.fovea_distance_mm(p)[0] / dd_mm))
    return out


def disc_unit(scene: dict, cfg: Config) -> tuple[float, str]:
    """Disc diameter in mm used as the unit: the one measured in this photograph when it is plausible."""
    s, q = cfg.screening, scene["qc"]
    if s.dd == "measured" and q["disc_mm"] is not None and cfg.qc.disc_mm[0] <= q["disc_mm"] <= cfg.qc.disc_mm[1]:
        return float(q["disc_mm"]), "measured"
    return float(s.typical_dd_mm), "typical"


def screen(scene: dict, cfg: Config) -> dict:
    eye = EyeModel.from_dict(scene["eye"])
    dd_mm, dd_source = disc_unit(scene, cfg)
    names = [les["name"] for les in scene["lesions"]]
    referable = sum(n in REFERABLE for n in names)
    dr = dict(referable=referable >= cfg.screening.min_lesions, lesions=referable,
              microaneurysms=sum(n == "microaneurysm" for n in names), needed=cfg.screening.min_lesions)  # fmt: skip

    dist = edge_dd(scene, eye, dd_mm)
    ex = [d for d, n in zip(dist, names, strict=True) if n == EXUDATE]
    if not eye.has_fovea:
        dme = dict(grade=None, exudates=len(ex), nearest_dd=None, within_1dd=None)
    else:
        nearest = min(ex, default=None)
        grade = 0 if nearest is None else (2 if nearest <= 1.0 else 1)
        dme = dict(grade=grade, exudates=len(ex), nearest_dd=None if nearest is None else round(nearest, 3),
                   within_1dd=sum(d <= 1.0 for d in ex))  # fmt: skip
    return dict(dd_mm=round(dd_mm, 3), dd_source=dd_source, dr=dr, dme=dme)


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95 % Wilson score interval of a proportion k / n."""
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(max(c - h, 0.0)), float(min(c + h, 1.0))]


def binary(pred, truth) -> dict:
    """Sensitivity, specificity (with 95 % intervals) and counts of a yes/no read-out against a yes/no label."""
    p, t = np.asarray(pred, bool), np.asarray(truth, bool)
    tp, fn, tn, fp = int((p & t).sum()), int((~p & t).sum()), int((~p & ~t).sum()), int((p & ~t).sum())
    return dict(sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1), tp=tp, fn=fn, tn=tn, fp=fp,
                n=len(p), sensitivity_ci=wilson(tp, tp + fn), specificity_ci=wilson(tn, tn + fp))  # fmt: skip


def auc(score, truth) -> float:
    """Area under the ROC curve (probability that a positive scores above a negative; ties count half)."""
    s, t = np.asarray(score, float), np.asarray(truth, bool)
    pos, neg = s[t], s[~t]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))
