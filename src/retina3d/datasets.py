"""YOLO-format datasets: read a Platform export, and build the two training sets uploaded back to the Platform.

lesion tiles : every image normalised to cfg.fov.size, cut into overlapping cfg.tiles.size tiles, 4 lesion classes.
landmarks    : every image normalised and stored at 1024 px, 2 classes (optic disc, fovea); the first labels come
               from Ultralytics VLM and are reviewed in the Platform editor before training.
Splits are kept as they are, so no test image reaches either training set.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from .config import LANDMARKS, Config
from .fov import Norm, find_fov, norm_for, normalize
from .landmarks import DISC, FOVEA, Landmarks
from .tiles import clip_to_tile, tile_grid

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


@dataclass
class Sample:
    image: Path
    label: Path
    split: str

    @property
    def stem(self) -> str:
        return self.image.stem


def import_ndjson(path: Path, out: Path, workers: int = 8, log=print) -> Path:
    """Platform export (NDJSON: one dataset line, then one line per image with a signed URL and YOLO boxes)
    -> YOLO folders. Images already on disk are not downloaded again. The signed URLs expire, so the URLs are
    not kept."""
    from concurrent.futures import ThreadPoolExecutor

    import requests

    lines = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    head = next(x for x in lines if x.get("type") == "dataset")
    images = [x for x in lines if x.get("type") == "image"]
    names = [head["class_names"][k] for k in sorted(head["class_names"], key=int)]
    out = Path(out)

    def fetch(rec):
        split = rec.get("split") or "train"
        dst = out / "images" / split / Path(rec["file"]).name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            r = requests.get(rec["url"], timeout=120)
            r.raise_for_status()
            tmp = dst.with_suffix(dst.suffix + ".part")
            tmp.write_bytes(r.content)
            tmp.replace(dst)
        rows = (rec.get("annotations") or {}).get("boxes") or []
        lab = out / "labels" / split / (Path(rec["file"]).stem + ".txt")
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text("".join(f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n" for b in rows))
        return split

    with ThreadPoolExecutor(workers) as ex:
        splits = list(ex.map(fetch, images))
    order = [s for s in SPLITS if s in set(splits)]
    write_data_yaml(out, names, order, f"{head.get('name')} ({head.get('url')}), exported {head.get('updated_at')}.\n"
                    "Source: DDR (Li et al., Information Sciences 2019), CC BY-NC-SA 4.0.")  # fmt: skip
    meta = {k: v for k, v in head.items() if k != "type"}
    meta["images"] = [{k: v for k, v in x.items() if k not in ("url", "annotations", "type")} for x in images]
    (out / "export.json").write_text(json.dumps(meta, indent=1))
    log(f"{len(images)} images: " + ", ".join(f"{s} {splits.count(s)}" for s in order))
    return out


def canon(name: str) -> str:
    return " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())


def read_yolo(root: str | Path) -> tuple[list[str], list[Sample]]:
    """Class names and samples of a YOLO dataset (data.yaml with train / val / test image folders)."""
    root = Path(root)
    yml = next(iter(sorted(root.rglob("data.yaml"))), None) or next(iter(sorted(root.rglob("*.yaml"))), None)
    if yml is None:
        raise FileNotFoundError(f"no data.yaml under {root}")
    meta = yaml.safe_load(yml.read_text())
    names = meta["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    base = (yml.parent / meta["path"]) if meta.get("path") and not Path(meta["path"]).is_absolute() else yml.parent
    if meta.get("path") and Path(meta["path"]).is_absolute() and Path(meta["path"]).exists():
        base = Path(meta["path"])
    samples = []
    for split in SPLITS:
        entry = meta.get(split)
        if not entry:
            continue
        for e in entry if isinstance(entry, list) else [entry]:
            d = base / e
            if not d.exists():
                d = yml.parent / e
            for img in sorted(p for p in d.rglob("*") if p.suffix.lower() in IMAGE_EXT):
                parts = list(img.parts)
                i = len(parts) - 1 - parts[::-1].index("images") if "images" in parts else None
                label = img.with_suffix(".txt")
                if i is not None:
                    label = Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
                samples.append(Sample(img, label, split))
    return names, samples


def read_labels(path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Classes and xyxy pixel boxes of a YOLO label file (missing file = no objects)."""
    if not Path(path).exists():
        return np.zeros(0, int), np.zeros((0, 4))
    rows = [r.split() for r in Path(path).read_text().splitlines() if r.strip()]
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4))
    a = np.array([[float(v) for v in r[:5]] for r in rows])
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return a[:, 0].astype(int), np.column_stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])


def write_labels(path: Path, cls, boxes, w: int, h: int) -> None:
    b = np.asarray(boxes, float).reshape(-1, 4)
    lines = []
    for c, (x1, y1, x2, y2) in zip(np.asarray(cls, int), b, strict=True):
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        if bw <= 0 or bh <= 0:
            continue
        lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {bw:.6f} {bh:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def write_data_yaml(root: Path, names: list[str], splits, comment: str = "") -> None:
    head = "".join(f"# {line}\n" for line in comment.strip().splitlines()) if comment else ""
    body = yaml.safe_dump({"path": ".", **{s: f"images/{s}" for s in splits}, "names": dict(enumerate(names))},
                          sort_keys=False, allow_unicode=True)  # fmt: skip
    (root / "data.yaml").write_text(head + body)


def zip_dir(root: Path, out: Path) -> Path:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:  # images are already compressed
        for p in sorted(root.rglob("*")):
            if p.is_file():
                z.write(p, Path(root.name) / p.relative_to(root))
    return out


def class_map(src_names: list[str], dst_names: list[str]) -> dict[int, int]:
    dst = {canon(n): i for i, n in enumerate(dst_names)}
    return {i: dst[canon(n)] for i, n in enumerate(src_names) if canon(n) in dst}


def build_lesion_tiles(src: Path, out: Path, cfg: Config, quality: int = 95, log=print) -> Path:
    names, samples = read_yolo(src)
    cmap = class_map(names, cfg.lesions.classes)
    if len(cmap) != len(cfg.lesions.classes):
        raise ValueError(f"lesion classes {cfg.lesions.classes} not all found in {names}")
    out = Path(out)
    shutil.rmtree(out, ignore_errors=True)
    t, S = cfg.tiles, cfg.fov.size
    grid = tile_grid(S, t.size, t.min_overlap)
    transforms, n_tiles, n_boxes = {}, 0, 0
    for k, s in enumerate(samples):
        img = cv2.imread(str(s.image))
        h, w = img.shape[:2]
        cls, boxes = read_labels(s.label, w, h)
        keep = np.array([c in cmap for c in cls], bool)
        cls, boxes = np.array([cmap[c] for c in cls[keep]], int), boxes[keep]
        fov = find_fov(img, cfg.fov.analysis_width)
        norm, nm = normalize(img, fov, S)
        nb = nm.boxes_to_norm(boxes)
        transforms[s.stem] = dict(split=s.split, fov=fov.to_dict(), norm=nm.to_dict())
        _mk(out / "images" / s.split)
        for x0, y0 in grid:
            tb, tc = clip_to_tile(nb, cls, x0, y0, t.size, t.min_visible)
            name = f"{s.stem}_x{x0}_y{y0}"
            tile = norm[y0 : y0 + t.size, x0 : x0 + t.size]
            cv2.imwrite(str(out / "images" / s.split / f"{name}.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, quality])
            write_labels(out / "labels" / s.split / f"{name}.txt", tc, tb, t.size, t.size)
            n_tiles, n_boxes = n_tiles + 1, n_boxes + len(tc)
        if (k + 1) % 50 == 0:
            log(f"  {k + 1}/{len(samples)} images")
    splits = sorted({s.split for s in samples}, key=SPLITS.index)
    write_data_yaml(out, cfg.lesions.classes, splits,
                    f"DDR lesion tiles: field of view normalised to {S} px, {t.size} px tiles, "
                    f"overlap >= {t.min_overlap} px.\n"
                    f"{len(samples)} images -> {n_tiles} tiles, {n_boxes} boxes. Train with imgsz={t.size}.\n"
                    "Source: DDR (Li et al., Information Sciences 2019), CC BY-NC-SA 4.0.")  # fmt: skip
    (out / "transforms.json").write_text(json.dumps(transforms))
    log(f"{len(samples)} images -> {n_tiles} tiles, {n_boxes} boxes")
    return zip_dir(out, out.with_suffix(".zip"))


def landmark_boxes(lm: Landmarks, fovea_box_dd: float):
    """Training boxes: the disc box, and a square of fovea_box_dd disc diameters around the fovea."""
    cls, boxes = [], []
    if lm.disc is not None and lm.disc_d:
        r = lm.disc_d / 2
        cls.append(0)
        boxes.append([lm.disc[0] - r, lm.disc[1] - r, lm.disc[0] + r, lm.disc[1] + r])
    if lm.fovea is not None and lm.disc_d:
        r = fovea_box_dd * lm.disc_d / 2
        cls.append(1)
        boxes.append([lm.fovea[0] - r, lm.fovea[1] - r, lm.fovea[0] + r, lm.fovea[1] + r])
    return np.array(cls, int), np.array(boxes, float).reshape(-1, 4)


def build_landmark_set(src: Path, vlm_dir: Path, out: Path, cfg: Config, size: int = 1024, log=print) -> Path:
    """Normalised images with Ultralytics VLM disc / fovea boxes, ready to review on the Platform."""
    _, samples = read_yolo(src)
    out = Path(out)
    shutil.rmtree(out, ignore_errors=True)
    transforms, found = {}, {"disc": 0, "fovea": 0}
    for s in samples:
        img = cv2.imread(str(s.image))
        fov = find_fov(img, cfg.fov.analysis_width)
        norm, nm = normalize(img, fov, size)
        j = Path(vlm_dir) / f"{s.stem}.json"
        lm = Landmarks.from_dict(json.loads(j.read_text())["landmarks"]) if j.exists() else Landmarks()
        found["disc"] += lm.disc is not None
        found["fovea"] += lm.fovea is not None
        cls, boxes = landmark_boxes(lm, cfg.vlm.fovea_box_dd)
        _mk(out / "images" / s.split)
        cv2.imwrite(str(out / "images" / s.split / f"{s.stem}.jpg"), norm, [cv2.IMWRITE_JPEG_QUALITY, 95])
        write_labels(out / "labels" / s.split / f"{s.stem}.txt", cls, nm.boxes_to_norm(boxes), size, size)
        transforms[s.stem] = dict(split=s.split, fov=fov.to_dict(), norm=nm.to_dict())
    splits = sorted({s.split for s in samples}, key=SPLITS.index)
    write_data_yaml(out, LANDMARKS, splits,
                    f"DDR optic disc and fovea, field of view normalised to {size} px. First labels: Ultralytics VLM\n"
                    f"({cfg.vlm.model}), to be reviewed. Disc found in {found['disc']}/{len(samples)}, fovea in "
                    f"{found['fovea']}/{len(samples)}.\nSource images: DDR (Li et al., Information Sciences 2019), "
                    "CC BY-NC-SA 4.0.")  # fmt: skip
    (out / "transforms.json").write_text(json.dumps(transforms))
    log(f"{len(samples)} images; VLM disc {found['disc']}, fovea {found['fovea']}")
    return zip_dir(out, out.with_suffix(".zip"))


def read_landmark_labels(root: Path, originals: Path, cfg: Config) -> dict[str, Landmarks]:
    """Reviewed landmark labels (normalised images) back in original-image pixels, by image stem. Classes are
    matched by name, so their order in the export does not matter."""
    names, samples = read_yolo(root)
    kind = {i: canon(n) for i, n in enumerate(names)}
    orig = {s.stem: s for s in read_yolo(originals)[1]}
    tf = {}
    for p in [Path(root) / "transforms.json", *Path(root).rglob("transforms.json")]:
        if p.exists():
            tf = json.loads(p.read_text())
            break
    out = {}
    for s in samples:
        im = cv2.imread(str(s.image))
        size = im.shape[0]
        if s.stem in tf:
            nm = Norm(**tf[s.stem]["norm"])
        else:  # recompute the normalisation from the original image (deterministic)
            o = cv2.imread(str(orig[s.stem].image))
            nm = norm_for(find_fov(o, cfg.fov.analysis_width), size)
        nm = Norm(nm.x0, nm.y0, nm.side, size)
        cls, boxes = read_labels(s.label, size, size)
        boxes = nm.boxes_to_original(boxes)
        lm = Landmarks()
        for c, b in zip(cls, boxes, strict=True):
            centre = [float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2)]
            if kind.get(int(c)) == canon(DISC) and lm.disc is None:
                lm.disc, lm.disc_d, lm.source["disc"] = centre, float((b[2] - b[0] + b[3] - b[1]) / 2), "label"
            elif kind.get(int(c)) == canon(FOVEA) and lm.fovea is None:
                lm.fovea, lm.source["fovea"] = centre, "label"
        out[s.stem] = lm
    return out


def _mk(d: Path) -> bool:
    d.mkdir(parents=True, exist_ok=True)
    return True
