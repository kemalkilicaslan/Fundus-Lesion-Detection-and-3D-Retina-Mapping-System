"""retina3d command line: data preparation, Ultralytics VLM labelling, export, analysis, evaluation, gallery."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .config import load_config


def log(*a):
    print(*a, flush=True)


def _cfg(args):
    over = {}
    if getattr(args, "projection", None):
        over["eye"] = {"projection": args.projection}
    return load_config(args.config, over)


EVAL_CONF = 0.001  # AP and FROC need the whole precision-recall curve, not only the boxes the viewer shows


def _detectors(cfg, args, lesion_conf: float | None = None):
    """Lesion and landmark detectors. lesion_conf (evaluation) overrides every lesion threshold; otherwise the
    per-class thresholds stored next to the lesion model apply."""
    from .detect import Detector, class_thresholds

    les = getattr(args, "lesions", None) or cfg.lesions.weights
    lmk = getattr(args, "landmarks", None) or cfg.landmarks.weights
    conf = cfg.lesions.conf if lesion_conf is None else lesion_conf
    per_class = class_thresholds(les) if lesion_conf is None else {}
    a = Detector(les, cfg.lesions.imgsz, conf, cfg.lesions.iou, class_conf=per_class) if Path(les).exists() else None
    b = Detector(lmk, cfg.landmarks.imgsz, cfg.landmarks.conf, cfg.landmarks.iou) if Path(lmk).exists() else None
    if a is None:
        log(f"lesion model not found ({les}); lesions are skipped")
    if b is None:
        log(f"landmark model not found ({lmk}); the disc and fovea come from labels or are missing")
    return a, b


# ---- data -----------------------------------------------------------------------------------------------------
def _unpack(path: Path, out: Path):
    """A Platform export: NDJSON (one line per image, with links to the images) or a zip of YOLO folders."""
    from .datasets import import_ndjson

    if zipfile.is_zipfile(path):
        shutil.rmtree(out, ignore_errors=True)
        with zipfile.ZipFile(path) as f:
            f.extractall(out)
        log(f"extracted to {out}")
    else:
        import_ndjson(path, out, log=log)
        log(f"YOLO folders in {out}")


def cmd_fetch(args):
    from .platform import Platform, download

    url = Platform().export_url(args.owner, args.dataset, args.version)
    out = Path(args.out)
    f = download(url, out.with_suffix(".download"))
    log(f"downloaded {f} ({f.stat().st_size / 1e6:.0f} MB)")
    _unpack(f, out)


def cmd_import(args):
    _unpack(Path(args.export), Path(args.out))


def cmd_fetch_idrid(args):
    from .idrid import fetch

    given = {k: Path(v) for k, v in (("grading", args.grading), ("localization", args.localization)) if v}
    fetch(Path(args.out), given, log)


def cmd_idrid(args):
    """Screening read-outs and landmarks on IDRiD, an external set with DR grades, macular edema risk, and the
    disc and fovea centres."""
    import csv

    from . import idrid

    cfg = _cfg(args)
    les, _ = _detectors(cfg, args)
    if les is None:
        raise SystemExit("a lesion model is needed: --lesions web/public/models/ddr-lesions.onnx")
    cases = [c for split in args.splits for c in idrid.read(Path(args.data), (split,))[: args.limit]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = idrid.evaluate(cases, cfg, les, out, log)
    with open(out / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = idrid.summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for split, s in summary.items():
        e = (s["disc"]["median_dd"], s["fovea"]["median_dd"])
        log(f"{split} ({s['n']}): median error of the disc {e[0]:.2f} DD, of the fovea {e[1]:.2f} DD")
        for tag in ("found_measured", "found_typical", "labelled"):
            d = s[f"dme_{tag}"]
            log(f"  macular edema ({tag}): accuracy {d['accuracy']:.3f}, within 1 DD sens "
                f"{d['within_1dd']['sensitivity']:.3f} spec {d['within_1dd']['specificity']:.3f}")  # fmt: skip
        log(f"  unit around the fovea chosen on train: the {s['dme_dd']} disc diameter")
        r = s["dr_referable"]
        log(f"  referable DR: AUC {s['dr_auc']:.3f}; >= {s['dr_min_lesions']} lesions: sens {r['sensitivity']:.3f} "
            f"spec {r['specificity']:.3f}")  # fmt: skip
    log(f"cases and summary in {out}")


def cmd_vlm(args):
    from . import vlm
    from .platform import Platform

    cfg = _cfg(args)
    if args.workers:
        cfg.vlm.workers = args.workers
    out = vlm.run(Path(args.data), Path(args.out), cfg, Platform(), args.model, args.splits, args.limit, log)
    log(f"labels in {out}")


def cmd_build_tiles(args):
    from .datasets import build_lesion_tiles

    z = build_lesion_tiles(Path(args.data), Path(args.out), _cfg(args), log=log)
    log(f"upload {z} to the Platform and train with imgsz={_cfg(args).tiles.size}")


def cmd_build_landmarks(args):
    from .datasets import build_landmark_set

    z = build_landmark_set(Path(args.data), Path(args.vlm), Path(args.out), _cfg(args), log=log)
    log(f"upload {z} to the Platform, review the boxes, then train with imgsz={_cfg(args).landmarks.imgsz}")


def cmd_export(args):
    from .detect import export_onnx

    p = export_onnx(args.weights, args.imgsz, args.out, head=args.head)
    log(f"wrote {p} ({p.stat().st_size / 1e6:.1f} MB)")


# ---- analysis -------------------------------------------------------------------------------------------------
def cmd_analyze(args):
    from .draw import overlay, plot_eye
    from .pipeline import analyze

    cfg = _cfg(args)
    les, lmk = _detectors(cfg, args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [p for a in args.images for p in (sorted(Path(a).glob("*")) if Path(a).is_dir() else [Path(a)])]
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        scene = analyze(img, cfg, p.stem, les, lmk)
        (out / f"{p.stem}.json").write_text(json.dumps(scene))
        cv2.imwrite(str(out / f"{p.stem}_overlay.jpg"), overlay(img, scene), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if args.plot3d:
            plot_eye(scene, out / f"{p.stem}_eye.png", img)
        c = scene["summary"]["count"]
        log(f"{p.name}: {scene['eye']['laterality'] or '?'} eye, field {scene['qc']['field_deg']} deg, "
            f"disc {scene['qc']['disc_mm']} mm, lesions {sum(c.values())} {scene['qc']['flags'] or ''}")  # fmt: skip


def _truth(data: Path, labels: Path | None, cfg, splits):
    """Test samples with ground-truth lesions and reviewed landmarks (original pixels)."""
    from .datasets import class_map, read_labels, read_landmark_labels, read_yolo

    names, samples = read_yolo(data)
    samples = [s for s in samples if s.split in splits]
    cmap = class_map(names, cfg.lesions.classes)
    lms = read_landmark_labels(labels, data, cfg) if labels else {}
    out = []
    for s in samples:
        im = cv2.imread(str(s.image))
        c, b = read_labels(s.label, im.shape[1], im.shape[0])
        keep = np.array([k in cmap for k in c], bool)
        out.append((s, im, (b[keep], np.array([cmap[k] for k in c[keep]], int)), lms.get(s.stem)))
    return out


def cmd_evaluate(args):
    from .detect import class_thresholds
    from .evaluate import geometry_table, landmark_errors, lesion_metrics, projection_check, summarize_landmarks
    from .eye import PROJECTIONS
    from .fov import find_fov, normalize
    from .landmarks import Landmarks, classical_fovea, resolve
    from .pipeline import Lesions, analyze, detect_landmarks, detect_lesions

    cfg = _cfg(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    les_det, lmk_det = _detectors(cfg, args, lesion_conf=EVAL_CONF)
    data = _truth(Path(args.data), Path(args.landmark_labels) if args.landmark_labels else None, cfg, args.splits)
    log(f"{len(data)} images ({', '.join(args.splits)})")
    summary = {"splits": args.splits, "n_images": len(data)}

    # lesions on full images, through tiling and merging
    if les_det is not None:
        preds, gts = [], []
        for k, (_, im, gt, _) in enumerate(data):
            fov = find_fov(im, cfg.fov.analysis_width)
            norm, nm = normalize(im, fov, cfg.fov.size)
            les = detect_lesions(norm, nm, les_det, cfg)
            preds.append((les.boxes, les.scores, les.cls))
            gts.append(gt)
            if (k + 1) % 25 == 0:
                log(f"  lesions {k + 1}/{len(data)}")
        shown = class_thresholds(args.thresholds or les_det.weights)
        m = lesion_metrics(preds, gts, cfg.lesions.classes, shown or None)
        m.to_csv(out / "lesions.csv", index=False)
        summary["lesions"] = m.to_dict(orient="records")
        log(m.round(3).to_string(index=False))
        best = {r["name"]: round(r["conf_f1"], 3) for r in summary["lesions"]
                if r["name"] != "mean" and np.isfinite(r["conf_f1"])}  # fmt: skip
        meta = {"conf": best, "rule": "best F1, centre inside the box", "splits": args.splits, "model": les_det.weights}
        (out / "thresholds.json").write_text(json.dumps(meta, indent=1))
        rows = [dict(image=s.stem, boxes=np.round(b, 1).tolist(), scores=np.round(sc, 4).tolist(), cls=c.tolist())
                for (s, *_), (b, sc, c) in zip(data, preds, strict=True)]  # fmt: skip
        (out / "lesion_predictions.json").write_text(json.dumps(rows))
        log(f"best-F1 thresholds ({', '.join(args.splits)}): {best} -> {out / 'thresholds.json'}")

    # landmarks against the reviewed labels
    truth = {s.stem: lm for s, _, _, lm in data if lm is not None}
    if truth:
        sources = {}
        if lmk_det is not None:
            pr = {}
            for s, im, _, _ in data:
                fov = find_fov(im, cfg.fov.analysis_width)
                norm, nm = normalize(im, fov, cfg.fov.size)
                found = detect_landmarks(norm, nm, lmk_det)
                pr[s.stem] = resolve(found, im, [fov.cx, fov.cy], fov.r, cfg.qc.disc_fovea_dd)
            sources["model"] = pr
        for d in args.vlm or []:
            pr = {}
            for s, _, _, _ in data:
                j = Path(d) / f"{s.stem}.json"
                if j.exists():
                    pr[s.stem] = Landmarks.from_dict(json.loads(j.read_text())["landmarks"])
            sources[f"zero-shot {Path(d).name}"] = pr
        classical, given_disc = {}, {}  # baselines without any model
        for s, im, _, _ in data:
            fov = find_fov(im, cfg.fov.analysis_width)
            classical[s.stem] = resolve(Landmarks(), im, [fov.cx, fov.cy], fov.r, cfg.qc.disc_fovea_dd)
            t = truth.get(s.stem)
            if t is not None and t.disc is not None:
                f = classical_fovea(im, t.disc, t.disc_d, [fov.cx, fov.cy], fov.r)
                given_disc[s.stem] = Landmarks(t.disc, t.disc_d, None, f, None, {"disc": "label", "fovea": "classical"})
        sources["classical"] = classical
        sources["classical fovea (true disc)"] = given_disc
        summary["landmarks"] = {}
        for name, pr in sources.items():
            df = landmark_errors(pr, truth)
            df.to_csv(out / f"landmarks_{name.replace(' ', '_').replace('(', '').replace(')', '')}.csv", index=False)
            summary["landmarks"][name] = summarize_landmarks(df)
            log(f"landmarks [{name}]: {summary['landmarks'][name]}")

        # geometry from the reviewed landmarks, under each projection
        tables = {}
        for proj in PROJECTIONS:
            cfg.eye.projection = proj
            scenes = [analyze(im, cfg, s.stem, landmarks=truth[s.stem], lesions=Lesions.empty(cfg.lesions.classes))
                      for s, im, _, _ in data if s.stem in truth]  # fmt: skip
            tables[proj] = geometry_table(scenes)
        cfg.eye.projection = _cfg(args).eye.projection
        tables[cfg.eye.projection].to_csv(out / "geometry.csv", index=False)
        pc = projection_check(tables)
        pc.to_csv(out / "projection.csv", index=False)
        summary["projection"] = pc.to_dict(orient="records")
        log(pc.round(3).to_string(index=False))
        _plot_geometry(tables[cfg.eye.projection], out / "geometry.png")

    (out / "summary.json").write_text(json.dumps(_clean(summary), indent=1))
    log(f"wrote {out / 'summary.json'}")


def _plot_geometry(t, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = t[t.scale == "disc_fovea"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for (w, h), g in t.groupby(["width", "height"]):
        if len(g) >= 5:
            ax[0].hist(g.field_deg.dropna(), bins=30, range=(25, 70), alpha=0.6, label=f"{w}x{h} (n={len(g)})")
    ax[0].set(xlabel="estimated camera field (deg)", ylabel="images", title="Field from disc-fovea angle")
    ax[0].legend(fontsize=7)
    ax[1].hist(t.disc_mm.dropna(), bins=30, color="tab:orange")
    ax[1].set(xlabel="disc diameter (mm)", title="Disc size on the eye model")
    ax[2].scatter(t.disc_offset, t.disc_mm, s=6)
    ax[2].set(xlabel="disc distance from image centre (/ field radius)", ylabel="disc diameter (mm)",
              title="No trend = projection fits")  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if isinstance(o, float | np.floating):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    return o


def cmd_gallery(args):
    """Example cases for the viewer: a downsized photo and its scene for each chosen test image."""
    from .pipeline import Lesions, analyze, scale_scene

    cfg = _cfg(args)
    les_det, lmk_det = _detectors(cfg, args) if args.source == "models" else (None, None)
    data = _truth(Path(args.data), Path(args.landmark_labels) if args.landmark_labels else None, cfg, args.splits)

    def scene_of(s, im, gb, gc, lm):
        if args.source == "labels":
            les = Lesions(gb, np.ones(len(gb)), gc, list(cfg.lesions.classes))
            return analyze(im, cfg, s.stem, landmarks=lm, lesions=les)
        return analyze(im, cfg, s.stem, les_det, lmk_det)

    if args.stems:
        chosen = [(d, scene_of(d[0], d[1], *d[2], d[3])) for d in data if d[0].stem in set(args.stems)]
    else:  # spread over the lesion count, most first; in each stretch the first photo that passes the checks
        data = sorted(data, key=lambda d: -len(d[2][1]))
        step, chosen = max(1, len(data) // args.n), []
        for g in range(args.n):
            pick = None
            for d in data[g * step : (g + 1) * step]:
                scene = scene_of(d[0], d[1], *d[2], d[3])
                pick = pick or (d, scene)
                if not scene["qc"]["flags"]:
                    pick = (d, scene)
                    break
            if pick:
                chosen.append(pick)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for (s, im, _, _), scene in chosen:
        k = min(1.0, args.max_side / max(im.shape[:2]))
        small = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
        cv2.imwrite(str(out / f"{s.stem}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
        scene = scale_scene(scene, small.shape[1] / im.shape[1])
        scene["source"] = args.source
        (out / f"{s.stem}.json").write_text(json.dumps(scene))
        index.append(dict(name=s.stem, image=f"{s.stem}.jpg", scene=f"{s.stem}.json", lesions=len(scene["lesions"]),
                          laterality=scene["eye"]["laterality"]))  # fmt: skip
        log(f"{s.stem}: {len(scene['lesions'])} lesions, {scene['eye']['laterality']} eye")
    (out / "index.json").write_text(json.dumps(index, indent=1))


# ---- main -----------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="retina3d", description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fetch", help="download a Platform dataset export (needs ULTRALYTICS_API_KEY)")
    p.add_argument("--owner", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--version", type=int)
    p.add_argument("--out", default="data/raw/ddr")
    p.set_defaults(fn=cmd_fetch)

    p = sub.add_parser("import", help="Platform export downloaded by hand (.ndjson or .zip) -> YOLO folders")
    p.add_argument("export")
    p.add_argument("--out", default="data/raw/ddr")
    p.set_defaults(fn=cmd_import)

    p = sub.add_parser("fetch-idrid", help="download IDRiD parts B and C (grades, disc and fovea; CC BY 4.0)")
    p.add_argument("--out", default="data/raw/idrid")
    p.add_argument("--grading", help="B. Disease Grading archive already on disk")
    p.add_argument("--localization", help="C. Localization archive already on disk")
    p.set_defaults(fn=cmd_fetch_idrid)

    p = sub.add_parser("idrid", help="screening read-outs and landmarks on IDRiD (external test)")
    p.add_argument("--data", default="data/raw/idrid")
    p.add_argument("--lesions", help="lesion model (.onnx or .pt)")
    p.add_argument("--projection", choices=["equidistant", "gnomonic", "stereographic"])
    p.add_argument("--splits", nargs="+", default=["train", "test"])
    p.add_argument("--limit", type=int, help="first N photographs of each split")
    p.add_argument("--out", default="outputs/idrid")
    p.set_defaults(fn=cmd_idrid)

    p = sub.add_parser("vlm", help="zero-shot disc and fovea boxes with Ultralytics VLM (needs ULTRALYTICS_API_KEY)")
    p.add_argument("--data", default="data/raw/ddr")
    p.add_argument("--out", default="data/vlm")
    p.add_argument("--model", help="vlm-4b (default), vlm-2b, owlv2, groundingdino, yoloe26x, ...")
    p.add_argument("--splits", nargs="*")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int)
    p.set_defaults(fn=cmd_vlm)

    p = sub.add_parser("build-tiles", help="lesion tile dataset for Platform training")
    p.add_argument("--data", default="data/raw/ddr")
    p.add_argument("--out", default="data/processed/ddr-lesion-tiles")
    p.set_defaults(fn=cmd_build_tiles)

    p = sub.add_parser("build-landmarks", help="disc / fovea dataset from VLM labels, for review and training")
    p.add_argument("--data", default="data/raw/ddr")
    p.add_argument("--vlm", default="data/vlm/vlm-4b")
    p.add_argument("--out", default="data/processed/ddr-landmarks")
    p.set_defaults(fn=cmd_build_landmarks)

    p = sub.add_parser("export", help=".pt -> ONNX for the viewer")
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--head", choices=["raw", "nms-free"], default="raw",
                   help="raw: all candidates, NMS after the network; nms-free: YOLO26 one-to-one head")  # fmt: skip
    p.set_defaults(fn=cmd_export)

    for name, fn, hlp in [("analyze", cmd_analyze, "scene + overlay for images"),
                          ("evaluate", cmd_evaluate, "lesion, landmark and geometry metrics"),
                          ("gallery", cmd_gallery, "example cases for the web viewer")]:  # fmt: skip
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--lesions", help="lesion model (.onnx or .pt)")
        p.add_argument("--landmarks", help="landmark model (.onnx or .pt)")
        p.add_argument("--projection", choices=["equidistant", "gnomonic", "stereographic"])
        p.set_defaults(fn=fn)
        if name == "analyze":
            p.add_argument("images", nargs="+")
            p.add_argument("--out", default="outputs/scenes")
            p.add_argument("--plot3d", action="store_true")
        else:
            p.add_argument("--data", default="data/raw/ddr")
            p.add_argument("--landmark-labels", help="reviewed landmark dataset exported from the Platform")
            p.add_argument("--splits", nargs="+", default=["test"])
        if name == "evaluate":
            p.add_argument("--vlm", nargs="*", help="folders of zero-shot labels to compare, e.g. data/vlm/vlm-4b")
            p.add_argument("--thresholds", help="per-class thresholds to report precision/recall at "
                                                "(default: <lesion model>.json, if it exists)")  # fmt: skip
            p.add_argument("--out", default="outputs/eval")
        if name == "gallery":
            p.add_argument("--source", choices=["models", "labels"], default="models")
            p.add_argument("--stems", nargs="*")
            p.add_argument("--n", type=int, default=8)
            p.add_argument("--max-side", type=int, default=1600)
            p.add_argument("--out", default="web/public/gallery")

    args = ap.parse_args(argv)
    if not Path(args.config).exists():
        args.config = None
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
