"""Minimal Ultralytics Platform API client: dataset export download and zero-shot prediction (Ultralytics VLM).

The API key is read from ULTRALYTICS_API_KEY or from a .env file in the working directory (never committed).
Reference: https://platform.ultralytics.com/api/docs
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import requests

API = "https://api.ultralytics.com"


def api_key(env_file: str | Path = ".env") -> str | None:
    key = os.environ.get("ULTRALYTICS_API_KEY")
    if key:
        return key.strip()
    p = Path(env_file)
    if p.exists():
        for line in p.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "ULTRALYTICS_API_KEY":
                return v.strip().strip('"').strip("'")
    return None


class Platform:
    def __init__(self, key: str | None = None, base: str = API, timeout: float = 180):
        self.key = key or api_key()
        if not self.key:
            raise RuntimeError("Set ULTRALYTICS_API_KEY or write ULTRALYTICS_API_KEY=ul_... into .env")
        self.base, self.timeout = base.rstrip("/"), timeout
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {self.key}"

    def _call(self, method: str, path: str, retries: int = 5, **kw):
        for attempt in range(retries):
            r = self.session.request(method, self.base + path, timeout=self.timeout, **kw)
            if r.status_code in (429, 502, 503, 504) and attempt < retries - 1:
                time.sleep(float(r.headers.get("Retry-After", 2 * 2**attempt)))
                continue
            if not r.ok:
                raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text[:400]}")
            return r.json() if r.content else None
        raise RuntimeError(f"{method} {path}: gave up after {retries} attempts")

    def predict(self, jpeg: bytes, classes: list[str], model: str = "vlm-4b") -> list[dict]:
        """Zero-shot detection of the named classes in one image (at most 4.5 MB). Boxes in pixels."""
        data = [("model", model)] + [("classes", c) for c in classes]
        res = self._call("POST", "/v1/predict", files={"file": ("image.jpg", jpeg, "image/jpeg")}, data=data)
        return res["images"][0]["results"] if res and res.get("images") else []

    def export_url(self, owner: str, dataset: str, version: int | None = None) -> str:
        params = {"v": version} if version else None
        return self._call("GET", f"/v1/datasets/{owner}/{dataset}/export", params=params)["downloadUrl"]

    def clone(self, owner: str, dataset: str, name: str, visibility: str = "private") -> dict:
        return self._call("POST", f"/v1/datasets/{owner}/{dataset}/clone",
                          json={"dataset": name, "visibility": visibility, "annotations": True})  # fmt: skip


def download(url: str, out: str | Path, chunk: int = 1 << 20) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk):
                f.write(block)
    tmp.replace(out)
    return out
