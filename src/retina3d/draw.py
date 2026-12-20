"""2D overlay of a scene (for the CLI and the README) and a small 3D figure of the eye."""

from __future__ import annotations

import cv2
import numpy as np

from .eye import EyeModel
from .pipeline import ring_points

COLORS = {  # RGB, shared with web/src/colors.ts
    "hard exudate": (255, 214, 10),
    "retinal hemorrhage": (230, 57, 70),
    "microaneurysm": (0, 200, 255),
    "soft exudate": (180, 255, 120),
    "optic disc": (255, 255, 255),
    "fovea": (255, 120, 255),
}


def bgr(name: str):
    r, g, b = COLORS.get(name, (200, 200, 200))
    return (b, g, r)


def overlay(img: np.ndarray, scene: dict, rings: bool = True, labels: bool = True) -> np.ndarray:
    out = img.copy()
    s = max(1, round(min(img.shape[:2]) / 700))
    f = scene["fov"]
    cv2.circle(out, (round(f["cx"]), round(f["cy"])), round(f["r"]), (90, 90, 90), s)
    eye = EyeModel.from_dict(scene["eye"])
    if rings and eye.has_fovea:
        for d in eye.etdrs_mm:
            pts = ring_points(eye, d).round().astype(np.int32)
            cv2.polylines(out, [pts], True, (255, 255, 255), s, cv2.LINE_AA)
    for les in scene["lesions"]:
        x1, y1, x2, y2 = (round(v) for v in les["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), bgr(les["name"]), s)
    lm = scene["landmarks"]
    if lm["disc"]:
        cv2.circle(out, tuple(round(v) for v in lm["disc"]), round(lm["disc_d"] / 2), bgr("optic disc"), 2 * s)
    if lm["fovea"]:
        x, y = (round(v) for v in lm["fovea"])
        cv2.drawMarker(out, (x, y), bgr("fovea"), cv2.MARKER_CROSS, 12 * s, 2 * s)
    if labels:
        q, c = scene["qc"], scene["summary"]["count"]
        lines = [f"{eye.laterality or '?'} eye  field {q['field_deg']} deg  disc {q['disc_mm']} mm"]
        lines += [f"{n}: {k}" for n, k in c.items()]
        for i, t in enumerate(lines):
            y = 30 * s + i * 28 * s
            cv2.putText(out, t, (12 * s, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, (0, 0, 0), 4 * s, cv2.LINE_AA)
            color = (255, 255, 255) if i == 0 else bgr(t.split(":")[0])
            cv2.putText(out, t, (12 * s, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, color, s, cv2.LINE_AA)
    return out


def plot_eye(scene: dict, path, img: np.ndarray | None = None):
    """Lesions on the retinal sphere seen from the front, with the fundus photo painted on the sphere."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eye = EyeModel.from_dict(scene["eye"])
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 120), np.linspace(0, np.radians(80), 60))
    X, Y, Z = eye.R * np.sin(v) * np.cos(u), eye.R * np.sin(v) * np.sin(u), eye.R * np.cos(v)
    colors = np.full(X.shape + (4,), [0.85, 0.45, 0.3, 0.35])
    if img is not None:
        uv = eye.to_image(np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]))
        h, w = img.shape[:2]
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        f = scene["fov"]
        ok &= np.hypot(uv[:, 0] - f["cx"], uv[:, 1] - f["cy"]) < f["r"]
        rgb = np.zeros((len(uv), 4))
        rgb[:, 3] = 0.15
        px = img[uv[ok, 1].astype(int), uv[ok, 0].astype(int), ::-1] / 255
        rgb[ok, :3], rgb[ok, 3] = px, 1.0
        colors = rgb.reshape(X.shape + (4,))
    # eye frame (x right, y down, z posterior) -> plot frame (x right, y up, z towards the viewer)
    ax.plot_surface(X, -Y, -Z, facecolors=colors, rstride=1, cstride=1, linewidth=0, shade=False)
    for les in scene["lesions"]:
        x, y, z = les["xyz"]
        ax.scatter(x, -y, -z + 0.05, color=np.array(COLORS.get(les["name"], (200, 200, 200))) / 255, s=8)
    ax.view_init(elev=20, azim=-60, roll=0)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    fig.savefig(path, dpi=150, bbox_inches="tight", transparent=True)
    plt.close(fig)
