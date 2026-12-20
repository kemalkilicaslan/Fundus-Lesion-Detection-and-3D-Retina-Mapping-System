"""Overlapping tiles over the normalised image, training-label clipping, and merging tile predictions.

Each object is taken from the tile whose core contains its centre (the cores split every overlap in half), then
per-class NMS removes what is left of the duplicates. The browser viewer repeats this in web/src/tiles.ts.
"""

from __future__ import annotations

import math

import numpy as np


def tile_starts(size: int, tile: int, min_overlap: int) -> list[int]:
    if tile >= size:
        return [0]
    n = math.ceil((size - min_overlap) / (tile - min_overlap))
    return [round(i * (size - tile) / (n - 1)) for i in range(n)]


def tile_grid(size: int, tile: int, min_overlap: int) -> list[tuple[int, int]]:
    s = tile_starts(size, tile, min_overlap)
    return [(x, y) for y in s for x in s]


def tile_cores(size: int, tile: int, min_overlap: int) -> list[tuple[float, float, float, float]]:
    """Core [x0, y0, x1, y1) of each tile, in tile_grid order; the cores partition the image."""
    s = tile_starts(size, tile, min_overlap)
    lo = [0.0] + [(s[i] + tile + s[i + 1]) / 2 for i in range(len(s) - 1)]  # midpoint of each overlap
    hi = lo[1:] + [float(size)]
    return [(lo[i], lo[j], hi[i], hi[j]) for j in range(len(s)) for i in range(len(s))]


def clip_to_tile(boxes, cls, x0: int, y0: int, tile: int, min_visible: float):
    """Boxes (xyxy, normalised-image pixels) that are visible enough in a tile, in tile coordinates."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    cls = np.asarray(cls)
    c = np.column_stack([np.clip(b[:, 0], x0, x0 + tile), np.clip(b[:, 1], y0, y0 + tile),
                         np.clip(b[:, 2], x0, x0 + tile), np.clip(b[:, 3], y0, y0 + tile)])  # fmt: skip
    area = np.maximum(b[:, 2] - b[:, 0], 0) * np.maximum(b[:, 3] - b[:, 1], 0)
    vis = np.maximum(c[:, 2] - c[:, 0], 0) * np.maximum(c[:, 3] - c[:, 1], 0)
    keep = (vis > 0) & (vis >= min_visible * np.maximum(area, 1e-9))
    return c[keep] - [x0, y0, x0, y0], cls[keep]


def iou_one(box, boxes) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a + b - inter, 1e-9)


def nms(boxes, scores, cls, iou: float) -> np.ndarray:
    """Greedy per-class NMS; indices of kept boxes, highest score first."""
    boxes, scores, cls = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float), np.asarray(cls)
    keep = []
    for c in np.unique(cls):
        idx = np.flatnonzero(cls == c)
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        while len(idx):
            i = idx[0]
            keep.append(i)
            idx = idx[1:][iou_one(boxes[i], boxes[idx[1:]]) <= iou]
    keep = np.array(keep, int)
    return keep[np.argsort(-scores[keep], kind="stable")] if len(keep) else keep


def merge_tiles(per_tile, size: int, tile: int, min_overlap: int, iou: float):
    """per_tile: list of (boxes in tile coords, scores, cls) in tile_grid order. Returns global boxes, scores, cls."""
    grid, cores = tile_grid(size, tile, min_overlap), tile_cores(size, tile, min_overlap)
    B, S, C = [], [], []
    for (x0, y0), core, (b, s, c) in zip(grid, cores, per_tile, strict=True):
        b = np.asarray(b, float).reshape(-1, 4) + [x0, y0, x0, y0]
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        own = (cx >= core[0]) & (cx < core[2]) & (cy >= core[1]) & (cy < core[3])
        B.append(b[own])
        S.append(np.asarray(s, float)[own])
        C.append(np.asarray(c)[own])
    if not B:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    B, S, C = np.vstack(B), np.concatenate(S), np.concatenate(C).astype(int)
    k = nms(B, S, C, iou)
    return B[k], S[k], C[k]
