"""IDRiD (Porwal et al., Data 2018; CC BY 4.0): an external test set, from another country and another camera.

516 photographs (413 train, 103 test) from a Kowa VX-10 alpha, 50 degree field, 4288 x 2848 px. Part B gives each
the DR grade (0-4, ICDR) and the risk of diabetic macular edema (0: no hard exudate; 1: hard exudates, all further
than one disc diameter from the centre of the macula; 2: within one disc diameter; the Messidor definition). Part C
gives the optic disc centre and the fovea centre of the same images. The archives come from IEEE DataPort
(doi:10.21227/H25W98); `fetch` downloads a copy of them kept on Hugging Face.
"""

from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

MIRROR = "https://huggingface.co/datasets/MahsaTorki/IDRiD_Dataset/resolve/main/"
ARCHIVES = {"grading": "B.Disease_Grading.zip", "localization": "C.Localization.zip"}
SPLIT_DIRS = {"a. Training Set": "train", "b. Testing Set": "test"}
CITATION = ("IDRiD: Porwal P. et al., Indian Diabetic Retinopathy Image Dataset (IDRiD), Data 3(3):25, 2018, "
            "doi:10.21227/H25W98. CC BY 4.0.")  # fmt: skip


@dataclass
class Case:
    split: str
    name: str  # IDRiD_001 ...; the numbering restarts in each split
    image: Path
    dr: int  # ICDR grade 0-4
    dme: int  # macular edema risk 0-2
    disc: tuple[float, float]
    fovea: tuple[float, float]

    @property
    def key(self) -> str:
        return f"{self.split}-{self.name}"


def fetch(out: Path, archives: dict[str, Path] | None = None, log=print) -> Path:
    """Images and labels of parts B and C -> out/<split>/<name>.jpg and out/labels.csv. Archives are downloaded
    when not given. Only image files and the label tables are read from them, by name, so nothing in an archive
    can write outside `out`."""
    from .platform import download

    out = Path(out)
    archives = dict(archives or {})
    for part, file in ARCHIVES.items():
        if part not in archives:
            archives[part] = download(MIRROR + file, out / "download" / file)
            log(f"downloaded {archives[part]}")
    grades, places = {}, {}
    with zipfile.ZipFile(archives["grading"]) as z:
        for n in z.namelist():
            split = next((s for d, s in SPLIT_DIRS.items() if f"/{d}/" in n), None)
            if split and n.lower().endswith(".jpg"):
                (out / split).mkdir(parents=True, exist_ok=True)
                (out / split / Path(n).name).write_bytes(z.read(n))
            elif n.endswith(".csv"):
                split = "train" if "Training" in n else "test"
                for row in _rows(z, n):
                    grades[(split, row[0])] = (int(row[1]), int(row[2]))
    with zipfile.ZipFile(archives["localization"]) as z:
        for n in z.namelist():
            if n.endswith(".csv"):
                split = "train" if "Training" in n else "test"
                what = "disc" if "OD_Center" in n else "fovea"
                for row in _rows(z, n):
                    places.setdefault((split, row[0]), {})[what] = (float(row[1]), float(row[2]))
    keys = sorted(grades)
    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "name", "dr", "dme", "disc_x", "disc_y", "fovea_x", "fovea_y"])
        for k in keys:
            p = places[k]
            w.writerow([*k, *grades[k], *p["disc"], *p["fovea"]])
    (out / "CITATION.txt").write_text(CITATION + "\n")
    log(f"{len(keys)} images with grades, disc and fovea in {out}")
    return out


def read(root: Path, splits=("train", "test")) -> list[Case]:
    root = Path(root)
    with open(root / "labels.csv") as f:
        rows = list(csv.DictReader(f))
    return [Case(r["split"], r["name"], root / r["split"] / f"{r['name']}.jpg", int(r["dr"]), int(r["dme"]),
                 (float(r["disc_x"]), float(r["disc_y"])), (float(r["fovea_x"]), float(r["fovea_y"])))
            for r in rows if r["split"] in splits]  # fmt: skip


def _rows(z: zipfile.ZipFile, name: str) -> list[list[str]]:
    """Data rows of a label table: the header and the empty rows at the end are skipped."""
    rows = list(csv.reader(io.TextIOWrapper(z.open(name), encoding="utf-8-sig")))
    return [r for r in rows[1:] if r and r[0].strip().startswith("IDRiD")]


# ---- evaluation -------------------------------------------------------------------------------------------------
def _detections(case: Case, img, norm_img, nm, det, cfg, cache: Path):
    """Lesions of one photograph, kept on disk so that the rules can be studied without running the model again."""
    import json

    import numpy as np

    from .pipeline import Lesions, detect_lesions

    f = cache / f"{case.key}.json"
    if f.exists():
        d = json.loads(f.read_text())
        return Lesions(np.array(d["boxes"]).reshape(-1, 4), np.array(d["scores"]), np.array(d["cls"], int), d["names"])
    les = detect_lesions(norm_img, nm, det, cfg)
    f.write_text(json.dumps(dict(boxes=les.boxes.round(1).tolist(), scores=les.scores.round(4).tolist(),
                                 cls=les.cls.tolist(), names=les.names)))  # fmt: skip
    return les


def evaluate(cases: list[Case], cfg, det, out: Path, log=print) -> list[dict]:
    """One row per photograph: landmark errors against the IDRiD centres, and the screening read-outs with the
    disc and fovea found here, with the measured and with the typical disc diameter as the unit ("found_measured",
    "found_typical"), and with the IDRiD centres ("labelled", to separate the rules from the landmark finders).
    Landmark errors are arcs on the eye model of the labelled centres, in typical disc diameters."""
    import copy

    import cv2

    from .eye import build_eye
    from .fov import find_fov, normalize
    from .landmarks import Landmarks, resolve, typical_disc
    from .pipeline import build_scene
    from .screening import screen

    cache = Path(out) / "detections"
    cache.mkdir(parents=True, exist_ok=True)
    measured, typical = copy.deepcopy(cfg), copy.deepcopy(cfg)
    measured.screening.dd, typical.screening.dd = "measured", "typical"
    rows = []
    for i, c in enumerate(cases):
        img = cv2.imread(str(c.image))
        fov = find_fov(img, cfg.fov.analysis_width)
        norm_img, nm = normalize(img, fov, cfg.fov.size)
        les = _detections(c, img, norm_img, nm, det, cfg, cache)

        found = resolve(Landmarks(), img, [fov.cx, fov.cy], fov.r, cfg.qc.disc_fovea_dd)
        scene = build_scene(c.key, fov, nm, build_eye(fov, cfg.eye, found.disc, found.fovea), found, les, cfg)
        lab = Landmarks(disc=list(c.disc), disc_d=typical_disc(fov.r), fovea=list(c.fovea),
                        source={"disc": "label", "fovea": "label"})  # fmt: skip
        eye_lab = build_eye(fov, cfg.eye, lab.disc, lab.fovea)
        scene_lab = build_scene(c.key, fov, nm, eye_lab, lab, les, typical)

        def err(p, q, eye=eye_lab):
            if p is None:
                return None
            a, b = eye.to_sphere([p, q])
            return float(eye.arc_mm(a, b)[0] / cfg.screening.typical_dd_mm)

        names = list(les.names)
        row = dict(key=c.key, split=c.split, dr=c.dr, dme=c.dme, flags=" ".join(scene["qc"]["flags"]),
                   field_deg=scene["qc"]["field_deg"], field_deg_labelled=scene_lab["qc"]["field_deg"],
                   disc_err_dd=err(found.disc, c.disc), fovea_err_dd=err(found.fovea, c.fovea),
                   **{f"n_{n.replace(' ', '_')}": int((les.cls == k).sum()) for k, n in enumerate(names)})  # fmt: skip
        for tag, sc, rules in (("found_measured", scene, measured), ("found_typical", scene, typical),
                               ("labelled", scene_lab, typical)):  # fmt: skip
            s = screen(sc, rules)
            row[f"dme_{tag}"] = s["dme"]["grade"]
            row[f"nearest_dd_{tag}"] = s["dme"]["nearest_dd"]
            row[f"dd_mm_{tag}"] = s["dd_mm"]
        row["referable_lesions"] = scene["screening"]["dr"]["lesions"]
        rows.append(row)
        if (i + 1) % 25 == 0:
            log(f"{i + 1}/{len(cases)}")
    return rows


def summarize(rows: list[dict], min_lesions_grid=range(1, 31)) -> dict:
    """Landmark errors, macular edema and referable DR, per split. Two settings are chosen on train (largest
    sensitivity + specificity) and applied unchanged to test: the number of lesions that makes DR referable, and
    whether the measured or the typical disc diameter is the unit around the fovea."""
    import numpy as np

    from .screening import auc, binary

    out = {}
    pick = dd = None
    for split in ("train", "test"):
        r = [x for x in rows if x["split"] == split]
        if not r:
            continue
        s = out[split] = {"n": len(r)}
        for what in ("disc", "fovea"):
            e = np.array([x[f"{what}_err_dd"] for x in r if x[f"{what}_err_dd"] is not None])
            s[what] = dict(found=len(e), median_dd=float(np.median(e)), p90_dd=float(np.percentile(e, 90)),
                           within_half_dd=float((e <= 0.5).mean()), within_1dd=float((e <= 1.0).mean()))  # fmt: skip
        truth = np.array([x["dme"] for x in r])
        for tag in ("found_measured", "found_typical", "labelled"):
            pred = np.array([-1 if x[f"dme_{tag}"] is None else x[f"dme_{tag}"] for x in r])
            conf = [[int(((truth == a) & (pred == b)).sum()) for b in (0, 1, 2)] for a in (0, 1, 2)]
            s[f"dme_{tag}"] = dict(accuracy=float((pred == truth).mean()), confusion=conf,
                                   not_graded=int((pred < 0).sum()), within_1dd=binary(pred == 2, truth == 2),
                                   any=binary(pred >= 1, truth >= 1))  # fmt: skip
        if split == "train":
            youden = {t: s[f"dme_{t}"]["within_1dd"]["sensitivity"] + s[f"dme_{t}"]["within_1dd"]["specificity"]
                      for t in ("found_measured", "found_typical")}  # fmt: skip
            dd = max(youden, key=youden.get)
        s["dme_dd"] = dd.removeprefix("found_")
        s["dme"] = s[f"dme_{dd}"]
        score = np.array([x["referable_lesions"] for x in r])
        ref = np.array([x["dr"] >= 2 for x in r])
        s["dr_auc"] = auc(score, ref)
        grid = {n: binary(score >= n, ref) for n in min_lesions_grid}
        if split == "train":
            pick = max(grid, key=lambda n: grid[n]["sensitivity"] + grid[n]["specificity"])
        s["dr_min_lesions"] = pick
        s["dr_referable"] = grid[pick]
        s["dr_grid"] = {n: grid[n] for n in (1, 2, 3, 5, 10, 20) if n in grid}
    return out
