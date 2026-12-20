.PHONY: install test lint golden notices web-install web-test web-build web-dev data tiles vlm landmarks export thresholds evaluate idrid gallery

NDJSON ?= $(HOME)/Downloads/ddr-lesion.ndjson

install:
	pip install -e ".[dev,train]"

test:
	pytest

lint:
	ruff check . && ruff format --check .

golden:                     # after changing the geometry, tiles or classical finders on either side
	python scripts/make_golden.py

notices:                    # licence files of the built viewer -> web/public/LICENSE.txt, THIRD-PARTY-NOTICES.txt
	python scripts/third_party_notices.py

web-install:
	cd web && npm ci

web-test:
	cd web && npm test

web-build:
	cd web && npm run build

web-dev:
	cd web && npm run dev

data:                       # Platform export (NDJSON) -> data/raw/ddr
	retina3d import $(NDJSON) --out data/raw/ddr

tiles:                      # lesion tiles for Platform training (imgsz 1024)
	retina3d build-tiles

vlm:                        # zero-shot disc and fovea boxes (needs ULTRALYTICS_API_KEY)
	retina3d vlm

landmarks:                  # landmark dataset from the VLM boxes, for review on the Platform
	retina3d build-landmarks

export:                     # trained weights -> ONNX for the viewer
	retina3d export --weights models/ddr-lesions.pt --imgsz 1024 --out web/public/models/ddr-lesions.onnx
	retina3d export --weights models/ddr-landmarks.pt --imgsz 640 --out web/public/models/ddr-landmarks.onnx

thresholds:                 # per-class display thresholds (best F1 on the validation split), stored next to the model
	retina3d evaluate --lesions web/public/models/ddr-lesions.onnx --splits val --out outputs/eval-val
	cp outputs/eval-val/thresholds.json web/public/models/ddr-lesions.json

evaluate:                   # test split; precision/recall reported at the thresholds above
	retina3d evaluate --lesions web/public/models/ddr-lesions.onnx --landmarks web/public/models/ddr-landmarks.onnx \
		--landmark-labels data/raw/ddr-landmarks-reviewed --vlm data/vlm/vlm-4b

idrid:                      # external test: screening read-outs and landmarks on IDRiD (downloads 425 MB once)
	test -f data/raw/idrid/labels.csv || retina3d fetch-idrid
	retina3d idrid --lesions web/public/models/ddr-lesions.onnx

gallery:                    # example cases for the viewer, from the models
	retina3d gallery --lesions web/public/models/ddr-lesions.onnx --landmarks web/public/models/ddr-landmarks.onnx
