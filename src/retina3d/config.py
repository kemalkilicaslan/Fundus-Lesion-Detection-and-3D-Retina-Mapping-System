"""Settings, read from a YAML file into dataclasses. Unknown keys are errors, so a typo cannot pass silently."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml

LESIONS = ["hard exudate", "retinal hemorrhage", "microaneurysm", "soft exudate"]  # DDR class order on Platform
LANDMARKS = ["optic disc", "fovea"]


@dataclass
class EyeConfig:
    retina_radius_mm: float = 12.0  # radius of the retinal sphere in a schematic adult eye
    nodal_to_retina_mm: float = 17.0  # reduced eye: 17 mm from nodal point to retina, ~0.29 mm per degree
    disc_fovea_deg: float = 15.6  # visual angle fovea -> disc centre: 15.5 deg horizontal, 1.5 deg vertical
    projection: str = "equidistant"  # how image radius maps to field angle: equidistant | gnomonic | stereographic
    fallback_field_deg: float = 45.0  # camera field used when the disc or fovea is missing
    etdrs_mm: list[float] = field(default_factory=lambda: [1.0, 3.0, 6.0])  # ring diameters around the fovea


@dataclass
class FovConfig:
    size: int = 1920  # side of the normalised image; the field-of-view circle fills it
    analysis_width: int = 512  # resolution used to find the circle


@dataclass
class TileConfig:
    size: int = 1024
    min_overlap: int = 128
    min_visible: float = 0.4  # keep a clipped training box if at least this share of it is inside the tile


@dataclass
class ModelConfig:
    weights: str = ""
    classes: list[str] = field(default_factory=list)
    imgsz: int = 1024
    conf: float = 0.25
    iou: float = 0.5


@dataclass
class QcConfig:
    disc_mm: list[float] = field(default_factory=lambda: [1.2, 2.6])  # plausible disc diameter
    disc_fovea_dd: list[float] = field(default_factory=lambda: [1.8, 3.6])  # plausible distance in disc diameters
    field_deg: list[float] = field(default_factory=lambda: [25.0, 70.0])  # plausible camera field


@dataclass
class ScreeningConfig:
    min_lesions: int = 8  # haemorrhages and exudates that make DR referable (chosen on IDRiD train)
    dd: str = "typical"  # disc diameter used as the unit near the fovea: "typical" or "measured" (if plausible)
    typical_dd_mm: float = 1.8


@dataclass
class VlmConfig:
    model: str = "vlm-4b"
    prompts: dict[str, str] = field(default_factory=lambda: {"optic disc": "optic disc", "fovea": "fovea"})
    image_size: int = 1024  # images are normalised and resized to this before upload (API limit 4.5 MB)
    fovea_box_dd: float = 1.0  # fovea labels become squares of this many disc diameters
    workers: int = 4


@dataclass
class Config:
    eye: EyeConfig = field(default_factory=EyeConfig)
    fov: FovConfig = field(default_factory=FovConfig)
    tiles: TileConfig = field(default_factory=TileConfig)
    lesions: ModelConfig = field(
        default_factory=lambda: ModelConfig("models/ddr-lesions.onnx", list(LESIONS), 1024, 0.25, 0.5)
    )
    landmarks: ModelConfig = field(
        default_factory=lambda: ModelConfig("models/ddr-landmarks.onnx", list(LANDMARKS), 640, 0.25, 0.5)
    )
    qc: QcConfig = field(default_factory=QcConfig)
    screening: ScreeningConfig = field(default_factory=ScreeningConfig)
    vlm: VlmConfig = field(default_factory=VlmConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _fill(obj, values: dict, where: str):
    names = {f.name: f for f in fields(obj)}
    for key, value in (values or {}).items():
        if key not in names:
            raise KeyError(f"unknown setting {where}{key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            _fill(current, value, f"{where}{key}.")
        else:
            setattr(obj, key, value)
    return obj


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    cfg = Config()
    if path:
        _fill(cfg, yaml.safe_load(Path(path).read_text()) or {}, "")
    if overrides:
        _fill(cfg, overrides, "")
    return cfg
