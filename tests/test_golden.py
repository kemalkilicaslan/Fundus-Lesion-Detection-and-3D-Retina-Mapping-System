"""web/test/golden.json must be what the Python code gives today, or the TypeScript tests check stale numbers."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_golden import build  # noqa: E402


def _close(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        assert np.isclose(a, b, rtol=1e-9, atol=1e-9), path
    else:
        assert a == b, path


def test_golden_is_current():
    fresh = json.loads(json.dumps(build()))
    stored = json.loads((ROOT / "web" / "test" / "golden.json").read_text())
    _close(fresh, stored)  # if this fails: python scripts/make_golden.py
