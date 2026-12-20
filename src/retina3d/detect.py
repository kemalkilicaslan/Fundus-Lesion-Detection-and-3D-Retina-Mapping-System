"""YOLO26 detectors from ONNX (what the browser runs) or from .pt weights (through ultralytics).

Inputs are always square (tiles of the normalised image, or the normalised image itself), so the image is resized
to imgsz without letterboxing. Two ONNX layouts are read: the raw head (1, 4 + nc, N) = cx cy w h + class scores,
followed by NMS, which is what `retina3d export` writes, and YOLO26's NMS-free head (1, K, 6) = x1 y1 x2 y2 score
class.

Each class can have its own score threshold, read from <model>.json next to the weights ({"conf": {name: score}},
written by `retina3d evaluate`); classes without one use conf.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

from .tiles import nms


def decode(out: np.ndarray, conf: float, iou: float):
    """Boxes (xyxy, input pixels), scores and classes from one ONNX output."""
    out = np.asarray(out)[0]
    if out.ndim == 2 and out.shape[1] == 6:
        keep = out[:, 4] >= conf
        return out[keep, :4], out[keep, 4], out[keep, 5].astype(int)
    p = out.T  # (N, 4 + nc)
    cls = p[:, 4:].argmax(1)
    score = p[np.arange(len(p)), 4 + cls]
    keep = score >= conf
    p, cls, score = p[keep], cls[keep], score[keep]
    half = p[:, 2:4] / 2
    boxes = np.hstack([p[:, :2] - half, p[:, :2] + half])
    k = nms(boxes, score, cls, iou)
    return boxes[k], score[k], cls[k]


def class_thresholds(weights: str | Path) -> dict[str, float]:
    """Per-class score thresholds stored next to a model, or {} if there are none."""
    j = Path(weights).with_suffix(".json")
    return {k: float(v) for k, v in json.loads(j.read_text()).get("conf", {}).items()} if j.exists() else {}


class Detector:
    """Square-image detector. __call__(list of BGR images) -> list of (boxes, scores, classes) in image pixels."""

    def __init__(self, weights: str | Path, imgsz: int, conf: float = 0.25, iou: float = 0.5, names=None,
                 class_conf: dict[str, float] | None = None):  # fmt: skip
        self.weights, self.imgsz, self.conf, self.iou = str(weights), int(imgsz), conf, iou
        if not Path(self.weights).exists():
            raise FileNotFoundError(f"model weights not found: {self.weights}")
        self.onnx = self.weights.endswith(".onnx")
        if self.onnx:
            import onnxruntime as ort

            self.session = ort.InferenceSession(self.weights, providers=["CPUExecutionProvider"])
            self.input = self.session.get_inputs()[0].name
            meta = self.session.get_modelmeta().custom_metadata_map
            self.names = names or _names_from_meta(meta.get("names"))
        else:
            from ultralytics import YOLO

            self.model = YOLO(self.weights)
            self.names = names or [self.model.names[i] for i in sorted(self.model.names)]
            self.device = os.environ.get("RETINA3D_DEVICE")
        self.class_conf = dict(class_conf or {})
        self.floor = np.array([self.class_conf.get(n, conf) for n in self.names], float)
        self.lowest = float(min(conf, *self.floor)) if len(self.floor) else conf

    def _keep(self, b, sc, c):
        k = sc >= self.floor[c] if len(c) else np.zeros(0, bool)
        return b[k], sc[k], c[k]

    def __call__(self, images: list[np.ndarray]):
        if not images:
            return []
        scale = [im.shape[0] / self.imgsz for im in images]
        if self.onnx:
            outs = []
            for im, s in zip(images, scale, strict=True):
                interp = cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR
                x = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=interp)
                x = np.ascontiguousarray(x[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) / 255.0
                b, sc, c = decode(self.session.run(None, {self.input: x})[0], self.lowest, self.iou)
                outs.append(self._keep(b * s, sc, c))
            return outs
        res = self.model.predict(images, imgsz=self.imgsz, conf=self.lowest, iou=self.iou, verbose=False,
                                 device=self.device, max_det=1000)  # fmt: skip
        return [self._keep(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                           r.boxes.cls.cpu().numpy().astype(int)) for r in res]  # fmt: skip


def _names_from_meta(text: str | None):
    if not text:
        return None
    import ast

    d = ast.literal_eval(text)
    return [d[i] for i in sorted(d)]


def export_onnx(weights: str | Path, imgsz: int, out: str | Path | None = None, head: str = "raw",
                fp16: bool = False) -> Path:  # fmt: skip
    """ONNX for the browser and the Python pipeline. head="raw": every candidate, (1, 4 + nc, N), with NMS after
    the network, which is how Ultralytics validates; head="nms-free": YOLO26's one-to-one head, (1, 1000, 6).
    decode() reads both."""
    from ultralytics import YOLO

    kw = dict(format="onnx", imgsz=imgsz, simplify=True, verbose=False)
    if head == "nms-free":
        kw.update(nms=False, max_det=1000)
    elif head != "raw":
        raise ValueError(f"head must be raw or nms-free, not {head!r}")
    if fp16:
        kw["quantize"] = 16
    path = Path(YOLO(str(weights)).export(**kw))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        path = Path(path.replace(out))
    return path
