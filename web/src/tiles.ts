// Tiling and merging, ported from src/retina3d/tiles.py.

export type Box = [number, number, number, number];
export interface Dets {
  boxes: Box[];
  scores: number[];
  cls: number[];
}

export function tileStarts(size: number, tile: number, minOverlap: number): number[] {
  if (tile >= size) return [0];
  const n = Math.ceil((size - minOverlap) / (tile - minOverlap));
  return Array.from({ length: n }, (_, i) => Math.round((i * (size - tile)) / (n - 1)));
}

export function tileGrid(size: number, tile: number, minOverlap: number): [number, number][] {
  const s = tileStarts(size, tile, minOverlap);
  return s.flatMap((y) => s.map((x) => [x, y] as [number, number]));
}

export function tileCores(size: number, tile: number, minOverlap: number): Box[] {
  const s = tileStarts(size, tile, minOverlap);
  const lo = [0, ...s.slice(0, -1).map((v, i) => (v + tile + s[i + 1]) / 2)];
  const hi = [...lo.slice(1), size];
  return s.flatMap((_, j) => s.map((__, i) => [lo[i], lo[j], hi[i], hi[j]] as Box));
}

export function iou(a: Box, b: Box): number {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = w * h;
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return inter / Math.max(u, 1e-9);
}

/** Greedy per-class NMS; indices of kept boxes, highest score first. */
export function nms(d: Dets, thr: number): number[] {
  const keep: number[] = [];
  for (const c of new Set(d.cls)) {
    let idx = d.cls.map((v, i) => [v, i]).filter(([v]) => v === c).map(([, i]) => i);
    idx.sort((a, b) => d.scores[b] - d.scores[a]);
    while (idx.length) {
      const i = idx[0];
      keep.push(i);
      idx = idx.slice(1).filter((j) => iou(d.boxes[i], d.boxes[j]) <= thr);
    }
  }
  return keep.sort((a, b) => d.scores[b] - d.scores[a]);
}

export function mergeTiles(perTile: Dets[], size: number, tile: number, minOverlap: number, thr: number): Dets {
  const grid = tileGrid(size, tile, minOverlap), cores = tileCores(size, tile, minOverlap);
  const all: Dets = { boxes: [], scores: [], cls: [] };
  perTile.forEach((d, t) => {
    const [x0, y0] = grid[t], core = cores[t];
    d.boxes.forEach((b, i) => {
      const g: Box = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0];
      const cx = (g[0] + g[2]) / 2, cy = (g[1] + g[3]) / 2;
      if (cx >= core[0] && cx < core[2] && cy >= core[1] && cy < core[3]) {
        all.boxes.push(g);
        all.scores.push(d.scores[i]);
        all.cls.push(d.cls[i]);
      }
    });
  });
  const k = nms(all, thr);
  return { boxes: k.map((i) => all.boxes[i]), scores: k.map((i) => all.scores[i]), cls: k.map((i) => all.cls[i]) };
}
