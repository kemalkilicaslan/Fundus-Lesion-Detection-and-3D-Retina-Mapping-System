# Fundus Lesion Detection and 3D Retina Mapping System

<sub>Published: 8 December 2026 · Updated: 20 December 2026</sub>

## 1. Introduction

A fundus photograph is a flat picture of a curved surface. This project puts it back on the eye: it finds
the optic disc, the fovea and the diabetic-retinopathy lesions of a photograph, places every finding on a
3D model of the eyeball, and measures where each one lies, in millimetres and degrees from the fovea and in
the ETDRS subfield it falls into. From the same geometry it gives two screening read-outs: whether the
diabetic retinopathy is referable, and whether a hard exudate lies within one disc diameter of the fovea
(a risk of macular edema). Both were tested on IDRiD, a dataset from another country and camera that nothing
here was trained on (Section 10.6). Everything runs in the browser: the photo is never uploaded.

![The viewer: photograph with lesions on the left, the 3D eye in the middle, measurements and screening read-outs on the right](https://github.com/kemalkilicaslan/Fundus-Lesion-Detection-and-3D-Retina-Mapping-System/blob/main/Fundus-Lesion-Detection-and-3D-Retina-Mapping-Viewer.jpg)

![The same eye seen through the pupil, from the side and from behind](https://github.com/kemalkilicaslan/Fundus-Lesion-Detection-and-3D-Retina-Mapping-System/blob/main/Fundus-Lesion-Detection-and-3D-Retina-Mapping-Views.jpg)

<sub>Photograph: DDR [1], [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Ground-truth lesion boxes of the dataset; disc and fovea from the classical finders (Section 2.1). Resized, with markers, rings and labels added. The screening read-outs here count the dataset's lesions (Section 8.3).</sub>

No camera calibration is needed. The scale comes from anatomy: the fovea and the centre of the optic disc
are about 15.5° apart in the visual field [4], which fixes how many pixels make one degree in each photograph.

**Live demo:** [kemalkilicaslan.com/demo/Fundus-Lesion-Detection-and-3D-Retina-Mapping-System](https://kemalkilicaslan.com/demo/Fundus-Lesion-Detection-and-3D-Retina-Mapping-System/). The gallery examples open at once; the lesion model (38 MB) and ONNX Runtime Web (29 MB) are downloaded only when you open a photograph of your own.

**Core Features:**
- A YOLO26 lesion detector trained on Ultralytics Platform: four classes, on 1024 px tiles of a normalised field of view
- A landmark detector (optic disc, fovea) planned on the same route, not trained yet: zero-shot first labels from Ultralytics VLM, reviewed in the Platform editor, then YOLO26 (DDR has no disc or fovea labels; Section 5.2)
- Reduced-eye model: pixel → field angle → point on a 12 mm retinal sphere, and back; three camera projections
- Per-photo scale from the disc-fovea angle; distances on the retina as arcs on the sphere
- ETDRS grid (1, 3, 6 mm) and subfield of every lesion; right / left eye from the disc side
- Screening read-outs: referable DR from the lesion count, macular edema risk from the arc between the fovea and the nearest exudate; on IDRiD's test photos, sensitivity 83 % and specificity 90 % for referable DR
- Field-of-view detection that handles circles cut by the image edges, grey surrounds and caption text
- Classical disc and fovea finders as a fallback when a model misses, and as a baseline
- Browser viewer (Three.js + ONNX Runtime Web, WebGPU or WebAssembly): the photo where the camera saw it on a 3D eye with cornea, iris, lens and optic nerve, inside, side and outside views, linked hover between photo and 3D
- One code base in two languages, kept identical by golden tests: the TypeScript port reproduces the Python eye model to 1e-8
- 61 Python and 37 TypeScript tests, all data-free; GitHub Actions CI; the deploy workflow runs only by hand

## 2. Methodology / Approach

### 2.1 System Architecture

```
photo ─► field of view ─► normalise ─┬─► landmark model (640) ──► disc, fovea ─┐
         circle fit       1920 px    │   classical fallback                  ├─► eye model ─► scene JSON ─► 3D viewer
                                     └─► 2×2 tiles of 1024 ─► lesion model ──► merge ┘   scale from the
                                                                              per-class NMS  disc-fovea angle
```

| Stage | What it does | Why |
|---|---|---|
| Field of view | Brightest channel → threshold just above the surround → largest component → edge points → robust circle fit | Cameras crop the circle differently; the circle gives the optical centre and a common scale |
| Normalise | Square around the circle, resized to 1920 px, black outside | DDR has 35 image sizes and field circles from 1,357 to 3,297 px across; a microaneurysm should be the same size in every input |
| Landmarks | YOLO26 for disc and fovea; a classical finder fills in what the model misses | The eye model needs both points; a missing fovea would leave the photo without a scale |
| Lesions | YOLO26 [9] on four 1024 px tiles (overlap ≥ 128 px); a box belongs to the tile whose core holds its centre; per-class NMS | Median microaneurysm is 8 px across in the original image; a whole-image model at 640 px would see 2 px |
| Eye model | Solves the focal length so the fovea and disc rays are 15.6° apart, rotates the fovea ray onto the eye axis, intersects every ray with the retinal sphere | Gives each lesion a 3D position, an arc distance to the fovea and an eccentricity |
| Viewer | Paints the photo onto the sphere in a shader (Three.js [10]), one flat instanced spot per lesion | The same scene JSON comes from Python (gallery) or from the browser (uploaded photo) |

**Classical finders.** The disc is the brightest large blob of the red and green channels: the region around
the brightest point above half its height over the median. When that region is larger than any disc (it
spills into bright retina next to the disc, in 35 % of DDR photographs), the level is raised step by step
until the region is disc-sized and fills at least half of the circle through its farthest pixel. The fovea is the
strongest dark blob 1.8–3.4 disc diameters from the disc, within 30° of its horizontal and 0.85 field radii
of the centre, after the vessels are removed by a morphological closing; a difference of Gaussians finds
blobs and ignores the slow fall of brightness towards the rim. A disc diameter measured by thresholding is
too noisy to size this search, so the classical search uses a typical disc of 0.14 field diameters (a 6.2°
disc in a 45° camera); a disc found by a model gives its own diameter (Section 10.4).

### 2.2 Implementation Strategy

The Python package (`src/retina3d/`) does the data work, the evaluation and the gallery; the browser
(`web/src/`) repeats only what a single photo needs: field of view, tiling, classical finders, eye model and
scene. Every function with a twin in the other language is checked against the same numbers:
`scripts/make_golden.py` writes Python outputs to `web/test/golden.json`, the TypeScript tests compare against
them, and a Python test fails when the file is stale. Training runs on Ultralytics Platform [16] (Section 5.3);
this repository prepares the datasets for it and turns the trained weights into ONNX models for the browser,
where ONNX Runtime Web [10] runs them.

## 3. Mathematical Framework

### 3.1 Projection and Scale

An image point at distance ρ from the field-of-view centre is seen at field angle

$$\theta = g\left(\frac{\rho}{f}\right), \qquad g \in \left\lbrace\ x,\ \arctan x,\ 2\arctan\frac{x}{2}\ \right\rbrace$$

for an equidistant (default), gnomonic or stereographic camera. The focal length f (pixels per radian) is the
root of

$$\angle\big(\mathbf{r}(\mathbf{p}_{fovea}; f),\ \mathbf{r}(\mathbf{p}_{disc}; f)\big) = 15.6^\circ$$

(15.5° horizontal and 1.5° vertical [4]), found with Brent's method. Without a disc or a fovea the field is
assumed to be 45°. The camera field of the photograph is then $2\,g(r_{fov}/f)$.

### 3.2 From Ray to Retina

The eye looks along the fovea's ray, so the minimal rotation Q that takes it to the eye axis turns camera
rays into eye rays. Reduced eye [3]: the retina is a sphere of radius R = 12 mm around O (the retinal radius of
the wide-angle schematic eye [6]), the nodal point N lies on the axis 17 mm in front of the retina, so
N = (0, 0, −5) mm. A ray $\mathbf{d}$ from N meets the sphere at

$$\mathbf{P} = \mathbf{N} + t\,\mathbf{d}, \qquad t = -\mathbf{N}\cdot\mathbf{d} + \sqrt{(\mathbf{N}\cdot\mathbf{d})^2 - |\mathbf{N}|^2 + R^2}$$

### 3.3 Distances

The distance between two retinal points is the arc $s = R\,\arccos(\hat{\mathbf{a}}\cdot\hat{\mathbf{b}})$;
the distance to the fovea uses $\mathbf{b} = (0, 0, R)$. Eccentricity is the angle at N between a point's ray
and the fovea's ray. Near the fovea one degree is about 17 mm × π/180 ≈ 0.30 mm of retina. The disc diameter
in mm is the mean of its horizontal and vertical arcs.

### 3.4 ETDRS Subfields

Rings of 1, 3 and 6 mm diameter around the fovea [2], measured as arcs. The inner and outer rings are split into
superior, nasal, inferior and temporal quadrants at 45° diagonals. The nasal side is the side of the disc:
image-right in a right eye. Laterality is "right" when the disc lies right of the fovea.

### 3.5 Field-of-View Circle

The threshold sits just above the surround:
$t = b + \mathrm{clip}\big(0.12\,(p_{99} - b),\ 8,\ 30\big)$, where b is the darkest of the four corner
medians and $p_{99}$ the 99th percentile of the brightest channel. Edge points of the largest component
(first and last pixel of every row and column, without those on the image border) are fitted with the
algebraic Kåsa circle [7]; points further than $3 \cdot 1.4826 \cdot \mathrm{MAD}$ from the circle are dropped
and the fit is repeated.

### 3.6 Tiling

A 1920 px field gives tiles starting at 0 and 896 on each axis (overlap 128 px). The core of a tile is the
part closer to its centre than to any neighbour's (the overlaps are split at their midpoints). A detection is
kept only by the tile whose core holds its centre, and per-class NMS removes what remains doubled. Training
boxes cut by a tile edge are kept when at least 40 % of their area is inside.

### 3.7 Lesion Metrics

AP50 per class (all-point interpolation), and FROC as in the Retinopathy Online Challenge [8]: sensitivity at
1/8, 1/4, 1/2, 1, 2, 4 and 8 false positives per image, averaged. For FROC a prediction hits a lesion when its
centre falls inside the lesion's box: lesions of a few pixels have borders that each grader draws
differently, and IoU punishes that more than it measures detection. Metrics are computed on whole test images
after tiling and merging, as the viewer sees them, with a confidence threshold of 0.001.

The viewer shows a lesion when its score passes its class's threshold: the one with the best F1 (same
centre rule) on the validation split, stored next to the model in `ddr-lesions.json`. Precision, recall and
F1 on the test split are then reported at those thresholds, so the reported numbers are not tuned on test.

### 3.8 Quality Checks

Each scene carries flags when a value leaves its plausible range: disc diameter 1.2–2.6 mm [5], disc-fovea
distance 1.8–3.6 disc diameters, camera field 25–70°, plus missing disc, missing fovea and a field of view that
could not be fitted.

### 3.9 Screening Read-outs

**Referable DR.** Moderate non-proliferative DR or worse (ICDR grade 2 and up [12]) is referred. A photograph
with microaneurysms only is mild DR (grade 1), so the read-out counts the other three lesion classes:
haemorrhages, hard exudates and soft exudates. DR is called referable when the count reaches
`screening.min_lesions`. The threshold is 8: the count with the largest sensitivity + specificity on the 413
IDRiD training photographs, chosen on those alone and then applied unchanged to the test photographs.

**Macular edema risk.** As in Messidor and IDRiD [11, 13]: 0 when there is no hard exudate, 1 when the nearest
one is more than one disc diameter (DD) from the centre of the fovea, 2 when it is within 1 DD. Grade 2 is
the NHS England referral rule M1, "exudate within 1 disc diameter of the centre of the fovea" [14]. The
distance is the arc on the eye model from the fovea to the nearest point of the exudate's box (the fovea is
clamped into the box in image coordinates, and both points are taken to the sphere), divided by a disc
diameter. The unit can be the measured disc, when its diameter is plausible (1.2–2.6 mm), or a typical
disc of 1.8 mm [5]; on IDRiD train the typical disc did better, so it is the default (Section 10.6).

## 4. Dataset

### 4.1 DDR Lesion Subset

| | |
|---|---|
| Source | DDR [1], lesion-annotated subset, through Ultralytics Platform (`ultralytics/ddr-lesion` [17], the version of 23 October 2026) |
| Images | 757: train 383, val 149, test 225 (the split of the source) |
| Cameras | 35 image sizes, from 1536 × 1152 to 3456 × 3456; the field-of-view circle is 1,357–3,297 px across (p1–p99) and covers 52–100 % of the image width |
| License | CC BY-NC-SA 4.0 for the images and annotations. The Platform page says MIT, which is the licence of the code in the DDR repository; the dataset's own licence applies |

| Class | Boxes | Images | Box side (px), p10 / median / p90 |
|---|---:|---:|---|
| Hard exudate | 45,936 | 486 | 3 / 9 / 29 |
| Retinal hemorrhage | 17,277 | 601 | 6 / 19 / 53 |
| Microaneurysm | 16,163 | 570 | 4 / 8 / 16 |
| Soft exudate | 2,023 | 239 | 4 / 38 / 86 |

DDR has no optic disc or fovea labels. The landmark dataset is built here (Section 5.2).

### 4.2 Leakage Controls

- The split of the source is kept. Every tile and every landmark image stays in its photograph's split: 3,028 of 3,028 tiles checked.
- All metrics are computed on the 225 test images, which neither model sees in training.
- FLAIR and some other retinal foundation models were pretrained on data that includes DDR; using one as a backbone would leak the test set. The models here start from COCO-pretrained YOLO26 [9].

### 4.3 Evaluation Metrics

| Metric | What it answers |
|---|---|
| AP50, FROC (per class and mean) | How well lesions are found on whole photographs |
| Landmark error in disc diameters, share within 0.5 DD | How far the disc and fovea centres are from the reviewed labels |
| Disc diameter (mm), camera field, disc-fovea distance across the test set | Whether the eye model gives anatomically plausible, stable numbers |
| Correlation of disc size (mm) with the disc's distance from the image centre, per projection | Which projection model fits the cameras (a wrong one makes off-centre discs look larger or smaller) |
| Sensitivity and specificity with 95 % Wilson intervals, AUC (IDRiD) | Whether the screening read-outs agree with graders on photographs from another population and camera |

## 5. Model

### 5.1 Lesion Detector

YOLO26s [9] trained on Ultralytics Platform [16] on the tile dataset (`retina3d build-tiles`): 1024 px tiles of the
1920 px normalised field, four classes. The tiles were uploaded to the Platform as a private dataset of 3,028
images (train 1,532, val 596, test 900), each tile in the split of its photograph. All runs used Ultralytics
8.4.228 on one H200 GPU.

| Setting | Value | Why |
|---|---|---|
| `imgsz` | 1024 | One tile, no resizing: a microaneurysm keeps its 4–16 px |
| `epochs`, `patience` | 150, 30 | Stopped at epoch 82 |
| `max_det` | 1000 | Up to 899 boxes in one training tile |
| `cls_pw` | 0.5 | Soft exudates are 2.5 % of the boxes |
| `scale` | 0.25 | Lesion size carries meaning; less zoom than the default 0.5 |
| `flipud`, `fliplr` | 0.5, 0.5 | A lesion looks the same flipped; a tile has no fixed up or down |
| `close_mosaic` | 15 | Last epochs on whole tiles |

The other settings changed from the Platform's defaults: `optimizer` AdamW with `lr0` 0.00125 and
`warmup_bias_lr` 0, `cos_lr` (cosine decay to 1 % of `lr0`), `batch` 55 and `seed` 42. The model has 9.95 M
parameters (19.5 MB as `.pt`); the best weights are those of epoch 52.

Both sizes were trained with the same settings (validation tiles, as the Platform reports them):

| Model | mAP50 | mAP50-95 | Precision | Recall | Training (H200) |
|---|---:|---:|---:|---:|---|
| YOLO26x | 28.5 % | 13.3 % | 31.4 % | 36.2 % | 33 min, $2.95 |
| **YOLO26s** | **30.6 %** | **14.0 %** | 35.0 % | 36.1 % | 10 min, $0.94 |

The small model is better and runs four tiles per photograph in the browser, so it is the one used. A first
run on whole photographs instead of tiles (YOLO26x on a private copy of the Platform's DDR set, the 757
photographs resized to the training size; 8 min, $0.78) reached 29.3 % mAP50 and 13.9 % mAP50-95 on the 149
validation photographs. Its precision was 62.8 %, but it found only 27.6 % of the lesions.

`retina3d export` writes ONNX with the raw head (every candidate; NMS runs after the network, in Python or in
the browser), which is how Ultralytics validates. YOLO26's NMS-free head scored lower (Section 10.5).

### 5.2 Landmark Detector

These steps have not been run yet, so there is no landmark model and no reviewed landmark set. Until there is,
the viewer and the evaluation find the disc and the fovea with the classical finders (Section 2.1).

1. `retina3d vlm` sends each normalised image (1024 px) to Ultralytics VLM through the Platform API with the prompts "optic disc" and "fovea". The API returns boxes without confidence, so the disc is the most disc-like box (square, about 0.13 of the field diameter) and the fovea the box closest to 2.5 disc diameters from it.
2. `retina3d build-landmarks` turns these into a two-class YOLO dataset (fovea box: one disc diameter wide).
3. The labels are reviewed and corrected in the Platform editor; the reviewed set is the ground truth for training and for Section 10.
4. YOLO26 is trained on the reviewed set at `imgsz=640`.

The zero-shot labels will also be evaluated against the reviewed ones, which shows how far a general-purpose
vision-language model gets on fundus photographs without training.

### 5.3 Work on Ultralytics Platform

The dataset, the training runs and the trained weights are on Ultralytics Platform [16]; everything before
and after them runs in this repository. In order:

| Step | On the Platform | Outcome |
|---|---|---|
| 1. Source data | The public *DDR Diabetic Retinopathy Lesions* dataset of Ultralytics (`ultralytics/ddr-lesion` [17]): 757 photographs, four classes, the split of the source | Exported as NDJSON and turned into YOLO folders by `retina3d import` (Section 8.1) |
| 2. First model | A private copy of the dataset; YOLO26x trained on the whole photographs, resized to the training size | 29.3 % mAP50 on the 149 validation photographs; a precision of 62.8 %, but it found only 27.6 % of the lesions (8 min, $0.78) |
| 3. Tile dataset | The 3,028 tiles of `retina3d build-tiles` (98,587 boxes; train 1,532, val 596, test 900) uploaded as a private dataset | Each tile in its photograph's split (Section 4.2) |
| 4. Tile models | YOLO26x and YOLO26s trained in the project `ddr-lesion-tiles` with the settings of Section 5.1, on one H200 GPU with Ultralytics 8.4.228 | 28.5 % and 30.6 % mAP50 on the validation tiles, in 33 and 10 minutes (Section 5.1); YOLO26s kept |
| 5. Weights | The best YOLO26s weights downloaded as `.pt`; the checkpoint carries the AGPL-3.0 licence of Ultralytics (Section 12) | `retina3d export` writes the viewer's ONNX model; per-class thresholds come from the validation split (Section 3.7) |
| 6. Landmarks (planned) | Zero-shot disc and fovea boxes from Ultralytics VLM through the Platform API, review in the annotation editor, YOLO26 training | Not run yet (Section 5.2) |

The three training runs took 51 minutes and cost $4.67 together. The Platform reports its metrics on the
validation tiles; the results in Section 10 come from this repository's evaluation on whole photographs.

## 6. Requirements

`requirements.txt`

```txt
numpy>=1.26
scipy>=1.11
opencv-python-headless>=4.9
onnxruntime>=1.18
pandas>=2.0
matplotlib>=3.8
pyyaml>=6.0
requests>=2.31
ultralytics>=8.4.224
```

The same dependencies are declared in `pyproject.toml`; `ultralytics` is in the `train` extra (needed only for
`.pt` weights and ONNX export) and the `dev` extra adds `pytest` and `ruff`. The viewer needs Node.js 22 or
newer: `three`, `onnxruntime-web`, `vite`, `typescript`, `vitest` (`web/package.json`).

## 7. Installation & Configuration

### 7.1 Environment Setup

```bash
# Clone the repository
git clone https://github.com/kemalkilicaslan/Fundus-Lesion-Detection-and-3D-Retina-Mapping-System.git
cd Fundus-Lesion-Detection-and-3D-Retina-Mapping-System

# Python package
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,train]"

# Viewer
cd web && npm ci && cd ..
```

### 7.2 Project Structure

```
Fundus-Lesion-Detection-and-3D-Retina-Mapping-System/
├── .github/workflows/
│   ├── ci.yml                 # ruff + pytest (Python 3.10, 3.12), vitest + build (Node 22)
│   └── pages.yml              # deploys the viewer to GitHub Pages; started by hand only
├── configs/default.yaml       # every setting, with comments
├── scripts/
│   ├── make_golden.py         # Python outputs that the TypeScript port must reproduce
│   └── third_party_notices.py # licence files of the built viewer: LICENSE.txt, THIRD-PARTY-NOTICES.txt
├── src/retina3d/
│   ├── config.py              # settings: configs/default.yaml read into dataclasses
│   ├── fov.py                 # field-of-view circle, normalisation
│   ├── eye.py                 # reduced-eye model, projections, ETDRS subfields
│   ├── tiles.py               # tile grid, cores, merge, NMS
│   ├── detect.py              # YOLO26 ONNX / .pt inference, per-class thresholds, ONNX export
│   ├── landmarks.py           # disc and fovea from boxes, classical finders
│   ├── pipeline.py            # photo -> scene JSON
│   ├── screening.py           # referable DR and macular edema risk from a scene
│   ├── idrid.py               # IDRiD download and external evaluation
│   ├── platform.py            # Ultralytics Platform API client (predict, export)
│   ├── vlm.py                 # zero-shot disc and fovea labelling
│   ├── datasets.py            # NDJSON import, tile and landmark datasets
│   ├── evaluate.py            # AP50, FROC, best-F1 thresholds, landmark error, geometry
│   ├── draw.py                # 2D overlay, matplotlib 3D figure
│   └── cli.py                 # the retina3d command
├── tests/                     # 61 tests on synthetic fundus images, no data needed
├── web/
│   ├── index.html
│   ├── src/                   # geometry, fov, tiles, landmarks, pipeline, screening, detector, 2D and 3D views
│   ├── test/                  # geometry.test.ts + golden.json
│   └── public/
│       ├── gallery/           # example scenes built by `retina3d gallery`
│       ├── models/            # ONNX models and thresholds (retina3d export, not tracked)
│       ├── LICENSE.txt        # copy of LICENSE, served with the viewer
│       └── THIRD-PARTY-NOTICES.txt # what the build contains and under which terms
├── data/                      # DDR and IDRiD, tiles and landmark sets (downloaded or built, not tracked)
├── models/                    # trained .pt weights from the Platform (not tracked)
├── outputs/                   # evaluation results, scenes and figures (not tracked)
├── Fundus-Lesion-Detection-and-3D-Retina-Mapping-*.jpg   # README figures
├── Dockerfile
├── .dockerignore
├── docker-compose.yml
├── .gitignore
├── Makefile
├── pyproject.toml
├── README.md
├── requirements.txt
└── LICENSE
```

### 7.3 Required Files

| File | Where it comes from |
|---|---|
| `data/raw/ddr/` | `retina3d import ddr-lesion.ndjson` (the Platform export) or `retina3d fetch` |
| `.env` with `ULTRALYTICS_API_KEY=ul_...` | Ultralytics Platform settings; only `vlm` and `fetch` need it. Never committed |
| `models/ddr-lesions.pt`, `models/ddr-landmarks.pt` | Downloaded from the Platform after training |
| `web/public/models/ddr-*.onnx` | `retina3d export`; served next to the viewer |
| `web/public/models/ddr-lesions.json` | Per-class display thresholds, `make thresholds` (best F1 on the validation split) |
| `data/raw/idrid/` | `retina3d fetch-idrid` (IDRiD parts B and C, 425 MB, CC BY 4.0); only the external test needs it |

### 7.4 Configuration Parameters

`configs/default.yaml` (every key is optional; unknown keys are errors):

| Key | Default | Meaning |
|---|---|---|
| `eye.retina_radius_mm` | 12.0 | Radius of the retinal sphere |
| `eye.nodal_to_retina_mm` | 17.0 | Reduced eye: nodal point to retina |
| `eye.disc_fovea_deg` | 15.6 | Fovea to disc centre in the visual field |
| `eye.projection` | equidistant | equidistant, gnomonic or stereographic |
| `eye.fallback_field_deg` | 45.0 | Camera field when the disc or the fovea is missing |
| `eye.etdrs_mm` | [1, 3, 6] | ETDRS ring diameters |
| `fov.size` | 1920 | Normalised field of view, pixels |
| `tiles.size`, `tiles.min_overlap`, `tiles.min_visible` | 1024, 128, 0.4 | Tiling of the lesion model |
| `lesions.conf`, `lesions.iou` | 0.25, 0.5 | Display threshold for classes without one in `<model>.json`, and NMS IoU (evaluation uses 0.001) |
| `qc.disc_mm`, `qc.disc_fovea_dd`, `qc.field_deg` | [1.2, 2.6], [1.8, 3.6], [25, 70] | Plausible ranges for the quality flags |
| `screening.min_lesions` | 8 | Haemorrhages and exudates that make DR referable (chosen on IDRiD train) |
| `screening.dd`, `screening.typical_dd_mm` | typical, 1.8 | Disc diameter used as the unit near the fovea: a typical 1.8 mm disc, or `measured` (the measured disc when plausible, else 1.8 mm) |
| `vlm.model`, `vlm.prompts`, `vlm.image_size` | vlm-4b, optic disc / fovea, 1024 | Zero-shot labelling |

## 8. Usage / How to Run

### 8.1 Full Pipeline

```bash
retina3d import ~/Downloads/ddr-lesion.ndjson      # Platform export -> data/raw/ddr (downloads the 757 images)
retina3d build-tiles                               # -> data/processed/ddr-lesion-tiles.zip: upload, train YOLO26 at imgsz 1024
retina3d vlm                                       # zero-shot disc and fovea (needs ULTRALYTICS_API_KEY)
retina3d build-landmarks                           # -> data/processed/ddr-landmarks.zip: upload, review, train at imgsz 640
retina3d import ~/Downloads/ddr-landmarks.ndjson --out data/raw/ddr-landmarks-reviewed   # the reviewed labels
retina3d export --weights models/ddr-lesions.pt --imgsz 1024 --out web/public/models/ddr-lesions.onnx
retina3d export --weights models/ddr-landmarks.pt --imgsz 640 --out web/public/models/ddr-landmarks.onnx
retina3d evaluate --lesions web/public/models/ddr-lesions.onnx --splits val --out outputs/eval-val
cp outputs/eval-val/thresholds.json web/public/models/ddr-lesions.json   # display thresholds from validation
retina3d evaluate --landmark-labels data/raw/ddr-landmarks-reviewed --vlm data/vlm/vlm-4b
retina3d gallery                                   # example scenes for the viewer
retina3d fetch-idrid                               # IDRiD grades and landmark centres -> data/raw/idrid (425 MB)
retina3d idrid --lesions web/public/models/ddr-lesions.onnx   # external test -> outputs/idrid
```

The same steps are in the `Makefile` (`make data tiles vlm landmarks export thresholds evaluate idrid gallery`).

### 8.2 One Photograph

```bash
retina3d analyze photo.jpg --plot3d                # scene JSON, 2D overlay and a 3D figure in outputs/scenes
retina3d analyze photo.jpg --projection gnomonic
```

### 8.3 Viewer

```bash
cd web
npm run dev        # http://localhost:5173
npm run build      # static site in web/dist
```

Open a photograph with the button or pick an example from the gallery. Drag to rotate, scroll to zoom;
`#inside`, `#side` or `#outside` in the URL opens that view (*Inside* is the default), and `?theme=light` or
`?theme=dark` picks the colours (dark by default; a page of the same site that embeds the viewer passes its own
light or dark theme, and a change of that theme recolours the viewer at once). The models load only when a
photograph is opened; the status line counts the megabytes of the first download, and a model that failed to load
is requested again with the next photograph. Without the models the viewer still finds the field of view, the disc
and the fovea, and says which model is missing.

The eye is a 24 mm globe. At the front are the cornea, the iris and, just behind the iris, the lens (9.5 mm
across, 3.5 mm thick). The cylinder leaving the back of the eye at the disc is the first 5 mm of the optic
nerve, and the translucent shell is the sclera. The photograph sits where the camera saw it: a 38–45° photograph covers
about a tenth of the retina, a patch at the back of the eye, and the lesions, disc, fovea and ETDRS rings
(1, 3 and 6 mm) are where the eye model puts them. *Inside* looks at the photograph from within the eye;
*Outside* looks at the back of the eye, so nasal and temporal swap sides compared with the photograph.

**Spread photo** is an illustration, off by default: the photograph is stretched over the whole globe, its
centre at the back and its rim at the edge of the cornea. That enlarges it about five times in distance and
fourteen times in area, puts the disc some 75° from the back of the eye instead of 15° and the edge of the
photograph where there is no retina, and bends round lesions into ovals. Nothing on it is to scale, so the
ETDRS grid is left out and a note says so. The numbers in the side panel always come from the true-scale eye;
they are estimates of a model eye (Section 10.7) and are shown rounded, with ≈.

The **Screening** panel gives the two read-outs of Section 3.9 for the lesions on screen (hiding a class
removes it from the count). A blue dashed circle of one disc diameter is drawn around the fovea in the
photograph and on the eye, and in the photograph the hard exudates inside it are outlined in blue.

The gallery shows the dataset's ground-truth lesions, not the model's. Its photographs are spread over the
range of lesion counts, and in each part of the range the first photograph that passes the quality checks is
taken: the examples show the method where the disc and fovea finders work, which a quarter of the photographs
do not pass (Section 10.4). An opened photograph shows the model's lesions, with a note that the counts are
not reliable. On gallery photographs the screening read-outs count the dataset's lesions, many more than the
model finds, while the threshold of 8 was set for the model; the panel says so.

### 8.4 Tests and CI

```bash
make test lint                 # 61 Python tests, ruff
make web-test web-build        # 37 TypeScript tests (incl. the golden comparison), type-check, build
make golden                    # after changing the eye model, tiling, classical finders or screening rules
make notices                   # after changing the viewer's dependencies or LICENSE
```

`pytest` runs 61 tests and `vitest` 37, none of which need data, a model or a GPU. They cover:
- the eye model: projections, the round trip image → sphere → image, ETDRS subfields, left and right eyes
- the field-of-view circle on grey surrounds, on circles cut by the image edges and with caption text
- tiling, tile cores, merging and per-class NMS, and decoding both ONNX output layouts
- the classical disc and fovea finders, including the disc that spilled into bright retina (Section 10.5)
- the screening rules, the settings chosen on IDRiD train, Wilson intervals, AUC and the IDRiD reader
- NDJSON import, the tile and landmark datasets, AP50, FROC and the best-F1 thresholds
- the TypeScript port against the Python outputs in `web/test/golden.json`, and that file being current

GitHub Actions runs `ruff` and `pytest` on Python 3.10 and 3.12, and the TypeScript tests and the build on
Node 22, on every push. The deploy workflow (`pages.yml`) never runs on its own: it is started from the
Actions tab, optionally with the tag of a release that holds the ONNX models and `ddr-lesions.json`.

## 9. Docker Deployment

The viewer can be packaged as a container: Node builds the static site and nginx serves it, so the image needs
neither Python nor the datasets.

### Files

- `Dockerfile` - builds the viewer with Node 22 and serves `web/dist` with nginx.
- `.dockerignore` - keeps datasets, weights, Python environments and `node_modules` out of the build context.
- `docker-compose.yml` - runs the container on port 8080 and mounts `web/public/models/` as the viewer's models.

### Build and run

```bash
docker compose up --build             # http://localhost:8080

# or with the Docker CLI directly
docker build -t fundus-lesion-detection-and-3d-retina-mapping-system:latest .
docker run --rm -p 8080:80 fundus-lesion-detection-and-3d-retina-mapping-system:latest
```

### Notes

- With the Docker CLI, the ONNX models in `web/public/models/` at build time are copied into the image. Docker
  Compose mounts that folder instead, so a new model or new thresholds need no rebuild.
- Without models the viewer still shows the gallery and finds the field of view, the disc and the fovea;
  opening a photograph then says that the lesion model is not available.
- The Python package (data, training sets, evaluation, IDRiD) runs outside the container (Section 8.1).

## 10. Application / Results

The lesion model is trained (Section 5.1); the landmark model is not yet, so Section 10.2 is still empty.
Sections 10.1–10.5 were measured on the 757 DDR images, Section 10.6 on the 516 IDRiD images.

### 10.1 Lesion Detection (test, 225 images)

Whole photographs, through tiling and merging, ONNX on CPU (`retina3d evaluate`):

| Class | AP50 | Sensitivity @ 1 FP/image | FROC score | Threshold (from val) | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hard exudate | 0.223 | 0.085 | 0.112 | 0.109 | 0.369 | 0.387 | 0.378 |
| Retinal hemorrhage | 0.152 | 0.155 | 0.155 | 0.133 | 0.661 | 0.205 | 0.313 |
| Microaneurysm | 0.070 | 0.044 | 0.071 | 0.079 | 0.140 | 0.324 | 0.195 |
| Soft exudate | 0.210 | 0.369 | 0.353 | 0.124 | 0.269 | 0.369 | 0.311 |
| Mean | 0.164 | 0.163 | 0.173 | | 0.360 | 0.322 | 0.299 |

The same model on the 149 validation photographs: mean AP50 0.332, FROC 0.322. Thresholds chosen on test
itself would raise the mean test F1 only from 0.299 to 0.320, so the validation thresholds carry over.

| Check | Mean AP50 (test) |
|---|---:|
| Ultralytics validation on the 900 test tiles, `.pt` | 0.153 |
| Same, ONNX raw head | 0.144 |
| Same, ONNX NMS-free head | 0.129 |
| Whole photographs, ONNX raw head (table above) | 0.164 |
| Whole photographs, ONNX NMS-free head | 0.151 |

Tiling and merging do not lower AP compared with tile-level validation. In the viewer a test photograph
takes 0.6 s (headless Chrome with WebGPU on an Apple M1 Pro, four tiles, after the 38 MB model has loaded
once). The Python and browser pipelines give close but not identical counts (66 and 69 lesions on
`007-3812-200`): they resample the photograph differently, and scores near a threshold flip.

### 10.2 Landmarks (test, reviewed labels)

| Source | Disc error (DD), median | Fovea error (DD), median | Fovea within 0.5 DD |
|---|---:|---:|---:|
| YOLO26 landmark model | – | – | – |
| Ultralytics VLM, zero-shot | – | – | – |
| Classical finders | – | – | – |
| Classical fovea, given the true disc | – | – | – |

The reviewed DDR labels are still to come. The classical finders have been measured against IDRiD's
landmark centres: median error 0.10 DD for the disc and 0.12 DD for the fovea (Section 10.6).

### 10.3 Field of View and Tiles

| Check | Result |
|---|---|
| Field-of-view circle fitted | 757 / 757 images |
| Lesion boxes whose centre falls outside the fitted circle | 0.013 % (worst image 4.3 %) |
| Tiles in the split of their photograph | 3,028 / 3,028 |
| Lesion boxes recovered after the round trip original → tiles → original (IoU > 0.8) | 81,372 / 81,399 (99.97 %) |

The 27 boxes not recovered are large haemorrhages that cross a tile edge and are cut in every tile; at
inference the merge step joins such detections.

### 10.4 Geometry Without a Model

With classical landmarks only, on all 757 images (0.13 s per image on an Apple M1 Pro CPU):

| Quantity | p10 | Median | p90 |
|---|---:|---:|---:|
| Camera field (°) | 33.3 | 42.0 | 48.6 |
| Disc diameter (mm) | 1.18 | 1.63 | 2.40 |
| Disc-fovea distance (disc diameters) | 1.90 | 2.79 | 3.85 |

The median field of 42.0° is close to the 45° of the DDR cameras, without any calibration. 25 % of the
photographs get a quality flag, all of them for a disc diameter or a disc-fovea distance out of range. The
disc diameter measured by thresholding is the weak part: where the disc region had to be cut back from
bright retina (Section 10.5), the brighter core that remains is smaller than the disc, so the median of
1.63 mm sits below the anatomical 1.8 mm [5] and the disc-fovea distance in disc diameters comes out high.
The field, which follows the disc and fovea positions and not the disc size, is not affected.

### 10.5 Problems Found Along the Way

**Otsu's threshold splits dim photographs.** The first field-of-view detector used Otsu's threshold. On
several DDR cameras the periphery of the retina is almost as dark as the surround, so Otsu separated bright
retina from dim retina and fitted a circle up to 18 % too small; in the worst photograph 45 % of the lesion
boxes fell outside it. A threshold a small step above the surround level fixed it (Section 3.5); the corner
medians also handle cameras whose surround is grey.

**The darkest point is not the fovea.** The first fovea finder took the darkest point of the blurred green
channel. Brightness falls towards the rim of most photographs, so in 40 % of them the "fovea" sat on the far
edge of the search annulus, and the disc diameter came out at about 1.4 mm in every one of those, because
the scale follows the fovea. Vessel removal by closing plus a difference of Gaussians (a dark blob, not a
dark point) and a search scaled by the field instead of by a noisy disc measurement cut the interquartile
range of the fovea's height relative to the disc from 1.6 to 0.4 disc diameters, with the median at the
anatomical 0.3 disc diameters below the disc.

**The disc spilled into bright retina.** The disc finder took everything around the brightest point above
half its height. In 265 of the 757 photographs (35 %) that region ran into the bright retina beside the
disc and was larger than any disc, so its centre moved off the disc and its size hit the upper limit; 39 %
of the photographs got a quality flag, and one of the viewer's examples showed the optic nerve next to the
disc. Raising the level only until the region is small enough was not enough (the region can shrink below
the limit while still reaching into the retina); raising it until the region is also round enough (it
fills half of the circle through its farthest pixel) separates the disc. On the 142 photographs where the
disc moved by more than 0.3 disc diameters, a random 16 were checked by eye: the new disc sat on the optic
disc in all 16, the old one was off-centre in all 16. Quality flags fell from 39 % to 25 %. A synthetic
version of the problem is in the tests of both languages.

**Display threshold in the evaluation.** The evaluation first ran the lesion model at the viewer's
confidence threshold of 0.25. That cuts the precision-recall curve short and lowers AP and the high-FP end
of the FROC curve. Evaluation now runs at 0.001.

**The test split is harder than validation.** Every class scores lower on test (mean AP50 0.164 against
0.332). The cameras are mixed the same way in both splits (2592 × 1728 and 2736 × 1824 make up about half of
each), but the labels are not: test photographs carry 37 hard exudates each on average against 13 in
validation, and 9 microaneurysms against 17. The Platform's 30.6 % is a validation number and should not be
read as the expected test result.

**The NMS-free head scored lower.** YOLO26 can be exported with its one-to-one head, which needs no NMS. On
the test tiles it reached 0.129 mAP50 against 0.144 for the raw head with NMS, and on whole photographs 0.151
against 0.164; on one tile it returned three overlapping boxes for a single haemorrhage. The export now
keeps the raw head; NMS over a few thousand candidates costs little next to the network.

**One threshold for four classes.** At the default 0.25 the viewer showed 2 of the 68 labelled lesions of a
test photograph: this model's scores are low, and differently low per class. Per-class thresholds from the
validation split (0.08–0.13) show 69.

**The Platform export is a list of links.** The export of the dataset is an NDJSON file whose image links
are signed and expire within days. `retina3d import` downloads the images once and keeps the labels and the
metadata, without the links.

### 10.6 Screening on IDRiD (external test)

IDRiD [11] holds 516 photographs from one eye clinic in Nanded, India, taken with a Kowa VX-10α camera
(50°, 4288 × 2848 px). Each one has a DR grade (0–4), a macular edema risk (0–2) and the centres of the disc
and the fovea marked by experts. Nothing in this project was trained on it, and the population, the clinic and
the camera all differ from DDR. The disc and fovea come from the classical finders (the landmark model is not
trained yet) and the lesions from the DDR lesion model at its validation thresholds. Two settings of
Section 3.9 were chosen on the 413 training photographs: the lesion count of 8, and the typical disc as the
unit (sensitivity + specificity 1.84, against 1.81 for the measured disc). The 103 test photographs were
scored once, with both settings fixed (`make idrid`, about 1.2 s per photograph on CPU).

**Landmarks.** The error is the arc between the found and the marked centre on the eye model, in disc
diameters of 1.8 mm:

| | Train (413) | Test (103) |
|---|---:|---:|
| Disc centre: median error (DD) | 0.09 | 0.10 |
| Disc centre: within 0.5 DD | 97 % | 98 % |
| Fovea centre: median error (DD) | 0.11 | 0.12 |
| Fovea centre: within 0.5 DD | 87 % | 83 % |

**Screening read-outs**, test, 103 photographs (95 % Wilson intervals):

| Read-out | Sensitivity | Specificity | TP / FN / TN / FP |
|---|---:|---:|---|
| Referable DR (ICDR ≥ 2), 8 or more haemorrhages and exudates | 83 % (72–90) | 90 % (76–96) | 53 / 11 / 35 / 4 |
| Exudate within 1 DD of the fovea (macular edema risk 2) | 77 % (63–87) | 95 % (85–98) | 37 / 11 / 52 / 3 |
| Any hard exudate (risk 1 or 2) | 91 % (81–96) | 84 % (71–92) | 53 / 5 / 38 / 7 |
| Exudate within 1 DD, with the marked disc and fovea | 83 % (70–91) | 95 % (85–98) | 40 / 8 / 52 / 3 |

- **Referable DR.** The lesion count separates referable from non-referable eyes with an AUC of 0.924 on test
  (0.977 on train). All 13 proliferative eyes (grade 4) are caught; the 11 missed are 9 of grade 2 and 2 of
  grade 3, and the 4 false alarms are all grade 0. Other thresholds trade one error for the other: 5 lesions
  give 88 % / 74 %, 10 give 81 % / 95 %.
- **Macular edema.** Of the 11 risk-2 eyes missed, 4 have no hard exudate found at all, 5 have one found just
  outside the circle (1.1–1.4 DD), and 2 have the fovea misplaced by 1.4 and 3.0 DD. With the marked disc and
  fovea, 3 of the 11 are caught, so most misses come from the lesion model, which finds about 40 % of the hard
  exudates (Section 10.1). The 3-class accuracy is 0.81 (0.83 with the marked centres).
- **Choice of unit.** The measured disc was one eye better on test (79 % / 95 %); the typical disc stays the
  default because it was the better one on train, where the choice had to be made.
- **Camera field.** With the marked centres, the eye model gives the IDRiD camera a field of 41° (median of all 516;
  p5–p95 37–45°), against the 50° it is sold as. DDR shows the same kind of gap (42° for 45° cameras,
  Section 10.4). Either the nominal angles are generous, or the disc-fovea angle of 15.6° is too large for
  these eyes; in the second case the distances in mm read up to about 18 % short. The read-outs are not
  affected: the measured-disc unit cancels the scale, and the typical unit was chosen on train with the same
  scale.

The numbers come from two rules applied to a lesion detector with a mean AP50 of 0.16, not from a model
trained to grade DR. Each decision can be traced back to lesions on the photograph and a distance on the eye.

### 10.7 Limitations

- The eye model is a reduced eye with a spherical retina. Real eyes differ in axial length (myopic eyes are longer), and real cameras in projection; distances in mm are model estimates, not measurements.
- The scale assumes the anatomical disc-fovea angle of 15.5° horizontal and 1.5° vertical. Its spread between people (about ±1° [4]) gives about ±7 % in every distance.
- The landmark labels are zero-shot boxes reviewed by one person, not expert annotations.
- Lesion detection is modest, and weakest for microaneurysms (AP50 0.07 on test): the viewer shows where the model puts lesions, not a reliable count.
- The viewer's *Spread photo* view is an illustration, not a map of the eye (Section 8.3).
- The models were trained on DDR (Chinese hospitals, a set of cameras) and tested on DDR and on IDRiD (one clinic in India, one camera). Other populations, cameras and image quality remain untested, and the IDRiD test set is small: 103 photographs, so the intervals are wide (72–90 % for the sensitivity of referable DR).
- The screening read-outs are rules on lesion counts and distances, not a grader. They do not see new vessels, venous beading or IRMA, which define severe and proliferative DR, nor retinal thickening, which only OCT shows: an exudate within one disc diameter of the fovea is a sign of risk, not a diagnosis of macular edema.
- **This is not a medical device and not clinically validated.** It must not be used for diagnosis or patient care.

## 11. Tech Stack

### 11.1 Core Technologies

- **Python 3.10+**, **TypeScript**
- **Ultralytics YOLO26** and **Ultralytics Platform** (dataset, cloud training on an H200 GPU, trained weights; Section 5.3)
- **ONNX Runtime** (Python) and **ONNX Runtime Web** (WebGPU, WebAssembly)
- **Three.js** for the 3D eye, **Vite** for the build

### 11.2 Libraries & Dependencies

| Library | Used for |
|---|---|
| `numpy`, `scipy` | Geometry, root finding (Brent) |
| `opencv-python-headless` | Image I/O, resizing, blur, morphology, connected components |
| `onnxruntime` | Inference of the exported models |
| `ultralytics` | `.pt` inference and ONNX export |
| `pandas`, `matplotlib` | Evaluation tables, figures |
| `pyyaml`, `requests` | Configuration, Platform API |
| `three`, `onnxruntime-web` | Viewer |
| `vitest`, `pytest`, `ruff` | Tests and lint |

### 11.3 Algorithm Components

- Robust Kåsa circle fit with MAD trimming
- Reduced-eye ray tracing onto a sphere; minimal rotation between two vectors
- Brent's method for the focal length
- Overlapping tiles with core ownership and per-class NMS
- Difference-of-Gaussians blob search after morphological closing
- VOC all-point AP and ROC-style FROC

### 11.4 Module Overview

| Module | Lines | Purpose |
|---|---:|---|
| `cli.py` | ~470 | The `retina3d` command |
| `datasets.py` | ~285 | NDJSON import, tile and landmark datasets |
| `idrid.py` | ~215 | IDRiD download, external evaluation |
| `eye.py` | ~195 | Reduced-eye model, projections, ETDRS |
| `landmarks.py` | ~180 | Disc and fovea from boxes, classical finders |
| `evaluate.py` | ~165 | AP50, FROC, landmark error, geometry |
| `fov.py` | ~150 | Field-of-view circle, normalisation |
| `pipeline.py` | ~145 | Photo → scene JSON |
| `detect.py` | ~125 | ONNX / `.pt` inference, export |
| `config.py` | ~105 | Settings |
| `vlm.py` | ~100 | Zero-shot landmark labels |
| `screening.py` | ~90 | Referable DR, macular edema risk |
| `draw.py` | ~90 | Overlays and 3D figure |
| `tiles.py` | ~85 | Tiling, merge, NMS |
| `platform.py` | ~75 | Platform API client |
| `web/src/view3d.ts` | ~435 | 3D eye |
| `web/src/geometry.ts` | ~250 | Eye model (port of `eye.py`) |
| `web/src/main.ts` | ~245 | Viewer UI, model loading |
| `web/src/landmarks.ts`, `fov.ts`, `pipeline.ts` | ~165–195 each | Ports of the Python modules |
| `web/src/view2d.ts` | ~130 | Photograph with overlays |
| `web/src/detector.ts`, `decode.ts` | ~100, ~45 | ONNX Runtime Web session, download, decoding |
| `web/src/screening.ts` | ~65 | Port of `screening.py` |

## 12. License

Copyright © 2026 Kemal Kılıçaslan.

The code of this project is licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](https://github.com/kemalkilicaslan/Fundus-Lesion-Detection-and-3D-Retina-Mapping-System/blob/main/LICENSE).
The other parts of the repository and of the live demo have their own terms:

| Part | Terms |
|---|---|
| Code: `src/`, `web/src/`, `scripts/`, `tests/`, configuration and Docker files | AGPL-3.0 |
| Trained models (`ddr-lesions.pt`, `ddr-lesions.onnx`) | AGPL-3.0, as models trained with Ultralytics YOLO; trained on DDR, so for non-commercial research and education |
| Figures in Section 1, `web/public/gallery/`, and screenshots of the viewer that show DDR photographs | CC BY-NC-SA 4.0, as adaptations of DDR |
| Packages bundled into the viewer | Their own licences (MIT, Apache-2.0, BSD-3-Clause, ISC) |
| DDR and IDRiD | The terms of their owners (table below) |

The project trains, exports and runs Ultralytics YOLO26 models [9]. Ultralytics releases YOLO under AGPL-3.0,
and its licensing terms state that models trained with it fall under AGPL-3.0 too; a project that uses them
has to be open source under the same licence or hold an Ultralytics Enterprise License [15]. On the
Platform, the models trained for this project carry the AGPL-3.0 label. The trained weights in this
repository's releases (`ddr-lesions.onnx`) are therefore AGPL-3.0 as well. Anyone who changes the viewer and
serves it to others has to offer them the changed source. The built viewer carries its licence: `LICENSE.txt`
(a copy of `LICENSE`) and `THIRD-PARTY-NOTICES.txt` are served next to it and linked from its footer.

The datasets, and anything that contains their images, stay under the terms of their owners:

| Dataset | Terms | Used here for |
|---|---|---|
| [DDR](https://github.com/nkicsl/DDR-dataset) [1] | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): attribution, non-commercial, share alike | Training, evaluation, the figures in Section 1 and the viewer's example gallery |
| [IDRiD](https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid) [11] | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): attribution | External test only (Section 10.6); nothing trained on it, no images redistributed |

**Figures and gallery.** The figures in Section 1 and the images in `web/public/gallery/` are DDR photographs
(Li et al., 2019 [1], from [the DDR repository](https://github.com/nkicsl/DDR-dataset)), resized, with lesion
markers, rings and labels added; the gallery also holds the DDR lesion boxes of those photographs, scaled to
the resized images. As adaptations of DDR they are shared under CC BY-NC-SA 4.0, not under AGPL-3.0, and so
are screenshots of the viewer that show them.

**Data and weights.** The raw datasets are not redistributed; `retina3d import`, `retina3d fetch` and
`retina3d fetch-idrid` download them from their sources. The lesion model was trained on DDR images, which
their authors license for non-commercial use only. Whether those terms reach a model trained on the images is
not settled, so use the weights for non-commercial research and education.

**Third-party software.** The viewer bundles three.js, ONNX Runtime Web and their dependencies (MIT,
Apache-2.0, BSD-3-Clause and ISC licences). Their licence texts are in `web/public/THIRD-PARTY-NOTICES.txt`,
after a summary of what the build contains and under which terms; `scripts/third_party_notices.py` writes it
and `web/public/LICENSE.txt`.

## 13. References

1. Li, T., Gao, Y., Wang, K., Guo, S., Liu, H., & Kang, H. (2019). [Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening](https://doi.org/10.1016/j.ins.2019.06.011). *Information Sciences*, 501, 511–522 (DDR). Dataset: [github.com/nkicsl/DDR-dataset](https://github.com/nkicsl/DDR-dataset).
2. Early Treatment Diabetic Retinopathy Study Research Group (1991). Grading diabetic retinopathy from stereoscopic color fundus photographs: an extension of the modified Airlie House classification. ETDRS report number 10. *Ophthalmology*, 98(5 Suppl), 786–806.
3. Atchison, D. A., & Smith, G. (2000). *Optics of the Human Eye*. Butterworth-Heinemann (reduced and schematic eyes).
4. Rohrschneider, K. (2004). [Determination of the location of the fovea on the fundus](https://doi.org/10.1167/iovs.03-1124). *Investigative Ophthalmology & Visual Science*, 45(9), 3257–3258.
5. Quigley, H. A., Brown, A. E., Morrison, J. D., & Drance, S. M. (1990). The size and shape of the optic disc in normal human eyes. *Archives of Ophthalmology*, 108(1), 51–57.
6. Escudero-Sanz, I., & Navarro, R. (1999). Off-axis aberrations of a wide-angle schematic eye model. *Journal of the Optical Society of America A*, 16(8), 1881–1891.
7. Kåsa, I. (1976). A circle fitting procedure and its error analysis. *IEEE Transactions on Instrumentation and Measurement*, IM-25(1), 8–14.
8. Niemeijer, M., et al. (2010). Retinopathy Online Challenge: automatic detection of microaneurysms in digital color fundus photographs. *IEEE Transactions on Medical Imaging*, 29(1), 185–195.
9. Jocher, G., Qiu, J., Liu, M., Lyu, S., Akyon, F. C., & Kalfaoglu, M. E. (2026). [Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models](https://doi.org/10.48550/arXiv.2606.03748). *arXiv*:2606.03748. Documentation: [YOLO26](https://docs.ultralytics.com/models/yolo26/).
10. [Three.js](https://threejs.org/docs/) and [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) Documentation.
11. Porwal, P., Pachade, S., Kamble, R., Kokare, M., Deshmukh, G., Sahasrabuddhe, V., & Meriaudeau, F. (2018). [Indian Diabetic Retinopathy Image Dataset (IDRiD): a database for diabetic retinopathy screening research](https://doi.org/10.3390/data3030025). *Data*, 3(3), 25. Dataset: [doi:10.21227/H25W98](https://doi.org/10.21227/H25W98).
12. Wilkinson, C. P., Ferris, F. L., Klein, R. E., et al. (2003). Proposed international clinical diabetic retinopathy and diabetic macular edema disease severity scales. *Ophthalmology*, 110(9), 1677–1682.
13. Decencière, E., Zhang, X., Cazuguel, G., et al. (2014). Feedback on a publicly distributed image database: the Messidor database. *Image Analysis & Stereology*, 33(3), 231–234.
14. NHS England. [NHS Diabetic Eye Screening Programme: grading definitions for referable disease](https://www.gov.uk/government/publications/diabetic-eye-screening-retinal-image-grading-criteria/nhs-diabetic-eye-screening-programme-grading-definitions-for-referable-disease).
15. [Ultralytics licensing: AGPL-3.0 and Enterprise License](https://www.ultralytics.com/license).
16. [Ultralytics Platform Documentation](https://docs.ultralytics.com/platform/): Datasets, cloud training, model export and the API.
17. Ultralytics Platform [DDR Diabetic Retinopathy Lesions](https://platform.ultralytics.com/ultralytics/datasets/ddr-lesion): Source of the dataset used here.

---

### Acknowledgments

Thanks to Nankai University and the authors of DDR for the dataset and its lesion annotations, to the
authors of IDRiD for an openly licensed set with grades and landmark centres, to
Ultralytics for YOLO26 and Ultralytics Platform, used here for the dataset, cloud training and the trained
weights, and to the OpenCV, Three.js and ONNX Runtime communities for the tools this project is built on.

---

**Note:** This system is designed for research and educational purposes only. It is **not a medical device
and not clinically validated**, and must not be used for diagnosis or patient care. The code and the trained
models are AGPL-3.0; DDR, and the figures and gallery made from it, are licensed for non-commercial use under
CC BY-NC-SA 4.0 (see Section 12). Distances on the retina come from a schematic eye and are estimates.
