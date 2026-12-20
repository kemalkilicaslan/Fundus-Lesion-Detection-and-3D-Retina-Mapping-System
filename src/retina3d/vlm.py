"""Zero-shot optic disc and fovea boxes from Ultralytics VLM (or another annotation model of the Platform API).

Each image is normalised and resized to cfg.vlm.image_size before upload, so every request is small and the
model sees the retina at the same scale. The API returns boxes without confidence, so the disc is the most
disc-like box (square, plausible size) and the fovea the box at the most typical distance from the disc.
Results are cached one JSON per image, so an interrupted run continues where it stopped.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .datasets import read_yolo
from .fov import Fov, find_fov, normalize
from .landmarks import DISC, FOVEA, Landmarks


def pick(dets: list[dict], fov: Fov) -> Landmarks:
    """dets: [{"name": "optic disc" | "fovea", "box": [x1, y1, x2, y2]}] in original pixels."""
    lm = Landmarks()
    discs = [d for d in dets if d["name"] == DISC]
    if discs:

        def disc_cost(d):
            x1, y1, x2, y2 = d["box"]
            w, h = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
            rel = (w + h) / 2 / (2 * fov.r)  # disc diameter / field diameter, about 0.1-0.2 in 45 deg photos
            return abs(np.log(w / h)) + (0.0 if 0.05 <= rel <= 0.3 else 1.0) + abs(np.log(rel / 0.13))

        x1, y1, x2, y2 = min(discs, key=disc_cost)["box"]
        lm.disc, lm.disc_d, lm.source["disc"] = [(x1 + x2) / 2, (y1 + y2) / 2], ((x2 - x1) + (y2 - y1)) / 2, "vlm"
    foveas = [d for d in dets if d["name"] == FOVEA]
    if foveas:

        def centre(d):
            x1, y1, x2, y2 = d["box"]
            return np.array([(x1 + x2) / 2, (y1 + y2) / 2])

        if lm.disc is not None:
            best = min(foveas, key=lambda d: abs(np.linalg.norm(centre(d) - lm.disc) / lm.disc_d - 2.5))
        else:
            best = min(foveas, key=lambda d: np.linalg.norm(centre(d) - [fov.cx, fov.cy]))
        lm.fovea, lm.source["fovea"] = centre(best).tolist(), "vlm"
    return lm


def label_one(img_path: Path, out_json: Path, cfg: Config, platform, model: str) -> dict:
    img = cv2.imread(str(img_path))
    fov = find_fov(img, cfg.fov.analysis_width)
    norm, nm = normalize(img, fov, cfg.vlm.image_size)
    ok, buf = cv2.imencode(".jpg", norm, [cv2.IMWRITE_JPEG_QUALITY, 92])
    prompts = cfg.vlm.prompts  # prompt text -> landmark name
    t0 = time.time()
    results = platform.predict(buf.tobytes(), list(prompts), model)
    seconds = time.time() - t0
    dets = []
    for r in results:
        b = r.get("box") or {}
        if not b:
            continue
        name = prompts.get(r.get("name"), r.get("name"))
        box = nm.boxes_to_original([[b["x1"], b["y1"], b["x2"], b["y2"]]])[0]
        dets.append(dict(name=name, box=[round(float(v), 2) for v in box], confidence=r.get("confidence")))
    lm = pick(dets, fov)
    rec = dict(image=img_path.name, model=model, prompts=prompts, seconds=round(seconds, 3), fov=fov.to_dict(),
               detections=dets, landmarks=lm.to_dict())  # fmt: skip
    out_json.write_text(json.dumps(rec, indent=1))
    return rec


def run(src: Path, out_dir: Path, cfg: Config, platform, model: str | None = None, splits=None, limit=None,
        log=print) -> Path:  # fmt: skip
    model = model or cfg.vlm.model
    out = Path(out_dir) / model
    out.mkdir(parents=True, exist_ok=True)
    _, samples = read_yolo(src)
    samples = [s for s in samples if not splits or s.split in splits][: limit or None]
    todo = [s for s in samples if not (out / f"{s.stem}.json").exists()]
    log(f"{model}: {len(samples) - len(todo)} cached, {len(todo)} to label")
    done, failed = 0, []
    with ThreadPoolExecutor(cfg.vlm.workers) as ex:
        futs = {ex.submit(label_one, s.image, out / f"{s.stem}.json", cfg, platform, model): s for s in todo}
        for f in as_completed(futs):
            try:
                f.result()
                done += 1
            except Exception as e:  # keep going; the failed images are retried on the next run
                failed.append((futs[f].stem, str(e)[:200]))
            if (done + len(failed)) % 25 == 0:
                log(f"  {done + len(failed)}/{len(todo)}")
    if failed:
        log(f"{len(failed)} failed (run again to retry), first: {failed[0]}")
    return out
