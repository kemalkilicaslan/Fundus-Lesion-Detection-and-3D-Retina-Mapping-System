"""Write the licence files that the built viewer carries next to its code.

web/public/LICENSE.txt is a copy of the repository's LICENSE (AGPL-3.0). web/public/THIRD-PARTY-NOTICES.txt
says what the build contains and under which terms (the viewer's code, the lesion model, the DDR examples in
gallery/), then gives the licence of every runtime package the viewer bundles.

Run after `npm ci` in web/ (the package texts come from web/node_modules). Type-only packages are left out:
nothing of them ends up in the build.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
TYPES_ONLY = ("@types/", "undici-types")
HEADER = """\
Fundus Lesion Detection and 3D Retina Mapping viewer: licences and notices

Copyright (C) 2026 Kemal Kılıçaslan
Source code: https://github.com/kemalkilicaslan/Fundus-Lesion-Detection-and-3D-Retina-Mapping-System

What this build contains, and under which terms:

- The viewer's own code (index.html, assets/): GNU Affero General Public License v3.0 (AGPL-3.0). The full
  text is in LICENSE.txt next to this file; the source code is at the address above.

- The lesion model (models/ddr-lesions.onnx and its thresholds, where the build includes them): Ultralytics
  YOLO26s, trained on Ultralytics Platform on DDR images. AGPL-3.0, as a model trained with Ultralytics YOLO
  (https://www.ultralytics.com/license). It was trained on images licensed for non-commercial use only, so use
  it for non-commercial research and education.

- The example photographs and their lesion boxes (gallery/): DDR dataset, Li T., Gao Y., Wang K., Guo S.,
  Liu H. and Kang H., "Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening",
  Information Sciences 501 (2019) 511-522, https://doi.org/10.1016/j.ins.2019.06.011, images at
  https://github.com/nkicsl/DDR-dataset. Licensed under CC BY-NC-SA 4.0
  (https://creativecommons.org/licenses/by-nc-sa/4.0/). Changes: the photographs are resized, and their DDR
  lesion boxes are stored at the new size in the scene files (gallery/*.json), next to the disc, fovea and eye
  geometry computed by this project. The gallery is shared under the same licence, CC BY-NC-SA 4.0.

- The packages below, bundled into assets/, each under its own licence.
"""
# onnxruntime-web and onnxruntime-common ship without a licence file; their licence is MIT, Microsoft
ORT = """MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The WebAssembly binary of ONNX Runtime contains further open-source components; their notices are listed in
https://github.com/microsoft/onnxruntime/blob/main/ThirdPartyNotices.txt
"""


def main():
    lock = json.loads((WEB / "package-lock.json").read_text())["packages"]
    out = HEADER.splitlines() + [""]
    for key in sorted(lock):
        info = lock[key]
        if not key.startswith("node_modules/") or info.get("dev") or info.get("devOptional"):
            continue
        name = key.removeprefix("node_modules/").split("node_modules/")[-1]
        if name.startswith(TYPES_ONLY):
            continue
        d = WEB / key
        files = [f for f in d.iterdir() if f.name.lower().startswith(("license", "licence", "copying"))]
        if files:
            text = files[0].read_text(errors="replace").strip()
        elif name.startswith("onnxruntime-"):
            text = ORT.strip()
        else:
            meta = json.loads((d / "package.json").read_text())
            text = f"{meta.get('license')} licence; the package carries no licence file ({meta.get('homepage', '')})."
        out += ["=" * 100, f"{name} {info.get('version', '')} ({info.get('license', '')})", "=" * 100, "", text, ""]
    (WEB / "public" / "THIRD-PARTY-NOTICES.txt").write_text("\n".join(out))
    (WEB / "public" / "LICENSE.txt").write_text((ROOT / "LICENSE").read_text())
    print(f"wrote {WEB / 'public' / 'THIRD-PARTY-NOTICES.txt'} and {WEB / 'public' / 'LICENSE.txt'}")


if __name__ == "__main__":
    main()
