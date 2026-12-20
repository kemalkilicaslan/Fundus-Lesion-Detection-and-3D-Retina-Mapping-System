import numpy as np

from retina3d.detect import Detector, class_thresholds, decode
from retina3d.tiles import clip_to_tile, merge_tiles, nms, tile_cores, tile_grid, tile_starts


def test_tile_starts_cover_with_min_overlap():
    for size, tile, ov in [(1920, 1024, 128), (2048, 1024, 128), (1000, 1024, 128), (3000, 640, 64)]:
        s = tile_starts(size, tile, ov)
        assert s[0] == 0 and (s[-1] + tile >= size)
        assert all(b - a <= tile - ov for a, b in zip(s, s[1:], strict=False))
    assert tile_starts(1920, 1024, 128) == [0, 896]


def test_cores_partition_the_image():
    size, tile, ov = 1920, 1024, 128
    grid, cores = tile_grid(size, tile, ov), tile_cores(size, tile, ov)
    cover = np.zeros((size // 8, size // 8), int)
    for (x0, y0), (a, b, c, d) in zip(grid, cores, strict=True):
        assert x0 <= a and c <= x0 + tile and y0 <= b and d <= y0 + tile
        cover[int(b) // 8 : int(d) // 8, int(a) // 8 : int(c) // 8] += 1
    assert (cover == 1).all()


def test_clip_to_tile_keeps_visible_boxes():
    boxes = np.array([[10, 10, 30, 30], [70, 10, 110, 30], [95, 50, 140, 60], [300, 300, 310, 310]], float)
    b, c = clip_to_tile(boxes, np.array([0, 1, 2, 3]), 0, 0, 100, 0.4)
    assert list(c) == [0, 1]  # box 2 is 11 % visible, box 3 outside
    assert np.allclose(b[1], [70, 10, 100, 30])


def test_nms_per_class():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]], float)
    keep = nms(boxes, [0.9, 0.8, 0.7], [0, 0, 1], 0.5)
    assert sorted(keep.tolist()) == [0, 2]


def test_merge_takes_each_object_once():
    size, tile, ov = 1920, 1024, 128
    grid = tile_grid(size, tile, ov)
    obj = np.array([950.0, 950.0, 970.0, 970.0])  # in the overlap of all four tiles
    per_tile = []
    for x0, y0 in grid:
        per_tile.append((np.array([obj - [x0, y0, x0, y0]]), np.array([0.8]), np.array([2])))
    b, s, c = merge_tiles(per_tile, size, tile, ov, 0.5)
    assert len(b) == 1 and np.allclose(b[0], obj) and c[0] == 2


def test_decode_both_onnx_layouts():
    e2e = np.zeros((1, 5, 6), np.float32)
    e2e[0, 0] = [1, 2, 11, 12, 0.9, 3]
    e2e[0, 1] = [1, 2, 11, 12, 0.1, 1]
    b, s, c = decode(e2e, 0.25, 0.5)
    assert len(b) == 1 and c[0] == 3 and np.allclose(b[0], [1, 2, 11, 12])
    raw = np.zeros((1, 4 + 2, 3), np.float32)  # cx cy w h, 2 classes, 3 anchors
    raw[0, :, 0] = [10, 10, 4, 4, 0.9, 0.1]
    raw[0, :, 1] = [10.5, 10, 4, 4, 0.8, 0.1]  # duplicate of the first
    raw[0, :, 2] = [50, 50, 6, 6, 0.05, 0.7]
    b, s, c = decode(raw, 0.25, 0.5)
    assert len(b) == 2 and sorted(c.tolist()) == [0, 1] and np.allclose(b[0], [8, 8, 12, 12])


def test_per_class_thresholds_next_to_the_model(tmp_path):
    w = tmp_path / "m.onnx"
    assert class_thresholds(w) == {}
    w.with_suffix(".json").write_text('{"conf": {"b": 0.6, "c": 0.1}}')
    assert class_thresholds(w) == {"b": 0.6, "c": 0.1}
    d = Detector.__new__(Detector)  # only the filtering, no model
    d.floor = np.array([0.25, 0.6, 0.1])
    b, s, c = d._keep(np.arange(16.0).reshape(4, 4), np.array([0.3, 0.5, 0.15, 0.2]), np.array([0, 1, 2, 0]))
    assert c.tolist() == [0, 2] and s.tolist() == [0.3, 0.15] and b.shape == (2, 4)
