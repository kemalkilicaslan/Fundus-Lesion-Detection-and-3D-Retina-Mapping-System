"""Metrics on full test images (after tiling and merging, as the viewer sees them).

lesions   : AP50 per class, and FROC: sensitivity at 1/8 ... 8 false positives per image, where a prediction hits
            a ground-truth lesion of its class when its centre falls inside the lesion's box. IoU is a harsh
            criterion for lesions of a few pixels whose borders are drawn differently by each grader. With the same
            rule: the score threshold with the best F1 per class (what the viewer should show), and, when
            thresholds are given, precision, recall and F1 at them.
landmarks : disc and fovea centre error in disc diameters (DD), and the share within 0.5 DD.
geometry  : how stable the eye model's outputs are across images and cameras (disc size in mm, camera field,
            disc-fovea distance), and which projection keeps the disc size independent of its place in the image.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .tiles import iou_one

FROC_FP = (0.125, 0.25, 0.5, 1, 2, 4, 8)


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """All-point interpolated area under the precision-recall curve (VOC 2010+)."""
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    p = np.maximum.accumulate(p[::-1])[::-1]
    i = np.flatnonzero(r[1:] != r[:-1])
    return float(np.sum((r[i + 1] - r[i]) * p[i + 1]))


def _match(preds, gts, cls: int, rule: str, iou: float = 0.5):
    """Score-sorted (score, is_tp) of one class over all images, and the number of ground-truth objects.
    preds[i] = (boxes, scores, classes), gts[i] = (boxes, classes)."""
    rows, n_gt = [], 0
    for (pb, ps, pc), (gb, gc) in zip(preds, gts, strict=True):
        sel = np.asarray(pc) == cls
        pb, ps = np.asarray(pb, float).reshape(-1, 4)[sel], np.asarray(ps, float)[sel]
        gb = np.asarray(gb, float).reshape(-1, 4)[np.asarray(gc) == cls]
        n_gt += len(gb)
        used = np.zeros(len(gb), bool)
        for j in np.argsort(-ps, kind="stable"):
            tp = False
            if len(gb):
                if rule == "iou":
                    o = iou_one(pb[j], gb)
                    o[used] = -1
                    k = int(np.argmax(o))
                    tp = o[k] >= iou
                else:  # centre inside the box; among several, the closest centre
                    cx, cy = (pb[j, 0] + pb[j, 2]) / 2, (pb[j, 1] + pb[j, 3]) / 2
                    inside = (gb[:, 0] <= cx) & (cx <= gb[:, 2]) & (gb[:, 1] <= cy) & (cy <= gb[:, 3]) & ~used
                    if inside.any():
                        d = np.hypot((gb[:, 0] + gb[:, 2]) / 2 - cx, (gb[:, 1] + gb[:, 3]) / 2 - cy)
                        d[~inside] = np.inf
                        k, tp = int(np.argmin(d)), True
                if tp:
                    used[k] = True
            rows.append((ps[j], tp))
    rows.sort(key=lambda r: -r[0])
    return np.array(rows, float).reshape(-1, 2), n_gt


def _pr(rows: np.ndarray, n_gt: int):
    """Precision and recall after each score-sorted prediction."""
    tp = np.cumsum(rows[:, 1])
    return tp / np.arange(1, len(rows) + 1), tp / max(n_gt, 1)


def best_f1(rows: np.ndarray, n_gt: int) -> dict:
    """Lowest score threshold that reaches the best F1, with the precision and recall there."""
    if not len(rows) or not n_gt:
        return dict(conf_f1=np.nan, p_f1=np.nan, r_f1=np.nan, f1=np.nan)
    p, r = _pr(rows, n_gt)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.argmax(f))
    return dict(conf_f1=float(rows[i, 0]), p_f1=float(p[i]), r_f1=float(r[i]), f1=float(f[i]))


def at_threshold(rows: np.ndarray, n_gt: int, conf: float) -> dict:
    """Precision, recall and F1 when only predictions scoring at least conf are shown."""
    k = int((rows[:, 0] >= conf).sum()) if len(rows) else 0
    if not k or not n_gt:
        return dict(p_at=np.nan if not k else 0.0, r_at=0.0, f1_at=0.0)
    p, r = _pr(rows[:k], n_gt)
    p, r = float(p[-1]), float(r[-1])
    return dict(p_at=p, r_at=r, f1_at=2 * p * r / max(p + r, 1e-12))


def lesion_metrics(preds, gts, names: list[str], conf: dict[str, float] | None = None) -> pd.DataFrame:
    n_img = len(preds)
    out = []
    for c, name in enumerate(names):
        rows, n_gt = _match(preds, gts, c, "iou", 0.5)
        tp = np.cumsum(rows[:, 1]) if len(rows) else np.zeros(0)
        ap50 = average_precision(tp / max(n_gt, 1), tp / np.arange(1, len(tp) + 1)) if len(tp) and n_gt else np.nan
        rows_c, _ = _match(preds, gts, c, "centre")
        tp_c = np.cumsum(rows_c[:, 1]) if len(rows_c) else np.zeros(0)
        fp_c = np.cumsum(1 - rows_c[:, 1]) if len(rows_c) else np.zeros(0)
        sens = {}
        for f in FROC_FP:
            ok = fp_c <= f * n_img
            sens[f"sens@{f:g}"] = float(tp_c[ok][-1] / n_gt) if ok.any() and n_gt else 0.0
        extra = best_f1(rows_c, n_gt)
        if conf is not None and name in conf:
            extra.update(conf_at=conf[name], **at_threshold(rows_c, n_gt, conf[name]))
        out.append(dict(name=name, n_gt=n_gt, n_pred=len(rows), ap50=ap50, **sens,
                        froc=float(np.mean(list(sens.values()))), **extra))  # fmt: skip
    df = pd.DataFrame(out)
    mean = df.drop(columns=["name"]).mean(numeric_only=True)
    mean[["n_gt", "n_pred"]] = df[["n_gt", "n_pred"]].sum()
    mean = mean.drop([k for k in ("conf_f1", "conf_at") if k in mean])  # a mean threshold means nothing
    return pd.concat([df, pd.DataFrame([{"name": "mean", **mean.to_dict()}])], ignore_index=True)


def landmark_errors(pred: dict, truth: dict) -> pd.DataFrame:
    """Per image error of disc and fovea centres in disc diameters of the reference disc."""
    rows = []
    for stem, t in truth.items():
        p = pred.get(stem)
        if t.disc is None or not t.disc_d:
            continue
        r = dict(image=stem)
        for k in ("disc", "fovea"):
            tv, pv = getattr(t, k), getattr(p, k) if p is not None else None
            r[f"{k}_err_dd"] = np.nan if tv is None or pv is None else float(np.hypot(*np.subtract(pv, tv)) / t.disc_d)
            r[f"{k}_found"] = pv is not None
            r[f"{k}_source"] = (p.source.get(k) if p is not None else None) or "none"
        rows.append(r)
    return pd.DataFrame(rows)


def summarize_landmarks(df: pd.DataFrame, within_dd: float = 0.5) -> dict:
    out = {"n": int(len(df))}
    for k in ("disc", "fovea"):
        e = df[f"{k}_err_dd"]
        out[k] = dict(found=float(df[f"{k}_found"].mean()) if len(df) else np.nan,
                      median_dd=float(e.median()), p90_dd=float(e.quantile(0.9)),
                      within=float((e <= within_dd).sum() / max(len(df), 1)))  # fmt: skip
    return out


def geometry_table(scenes: list[dict]) -> pd.DataFrame:
    rows = []
    for s in scenes:
        q, lm, f = s["qc"], s["landmarks"], s["fov"]
        rows.append(dict(image=s["name"], width=s["image"]["width"], height=s["image"]["height"],
                         laterality=s["eye"]["laterality"], scale=q["scale_source"], field_deg=q["field_deg"],
                         disc_mm=q["disc_mm"], disc_fovea_dd=q["disc_fovea_dd"], flags=";".join(q["flags"]),
                         disc_offset=None if lm["disc"] is None else
                         float(np.hypot(lm["disc"][0] - f["cx"], lm["disc"][1] - f["cy"]) / f["r"])))  # fmt: skip
    return pd.DataFrame(rows)


def projection_check(table_by_projection: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """For each projection: spread of the disc size in mm, and its correlation with how far the disc sits from the
    image centre. A good projection gives no correlation: the disc does not grow or shrink towards the edge."""
    rows = []
    for proj, t in table_by_projection.items():
        t = t.dropna(subset=["disc_mm", "disc_offset"])
        t = t[t.scale == "disc_fovea"]
        cv = float(t.disc_mm.std() / t.disc_mm.mean()) if len(t) > 1 else np.nan
        r = float(np.corrcoef(t.disc_offset, t.disc_mm)[0, 1]) if len(t) > 2 else np.nan
        rows.append(dict(projection=proj, n=len(t), disc_mm_median=float(t.disc_mm.median()), disc_mm_cv=cv,
                         corr_offset=r, field_deg_median=float(t.field_deg.median())))  # fmt: skip
    return pd.DataFrame(rows)
