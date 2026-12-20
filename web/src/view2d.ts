// The photograph with the field of view, ETDRS rings (projected through the eye model), disc, fovea and lesions.

import { ringImage } from "./geometry";
import { EXUDATE, edgeDD } from "./screening";
import { type Scene, css } from "./types";

export class PhotoView {
  private ctx: CanvasRenderingContext2D;
  private img: CanvasImageSource | null = null;
  private scene: Scene | null = null;
  private k = 1;
  private ox = 0;
  private oy = 0;
  hidden = new Set<string>();
  rings = true;
  selected = -1;
  onHover: (i: number) => void = () => {};

  constructor(private canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext("2d")!;
    new ResizeObserver(() => this.draw()).observe(canvas.parentElement!);
    canvas.addEventListener("mousemove", (e) => this.onHover(this.pick(e)));
    canvas.addEventListener("mouseleave", () => this.onHover(-1));
  }

  set(img: CanvasImageSource, scene: Scene) {
    this.img = img;
    this.scene = scene;
    this.selected = -1;
    this.draw();
  }

  private pick(e: MouseEvent): number {
    if (!this.scene) return -1;
    const r = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const x = ((e.clientX - r.left) * dpr - this.ox) / this.k, y = ((e.clientY - r.top) * dpr - this.oy) / this.k;
    const pad = 4 / this.k;
    let best = -1, bestArea = Infinity;
    this.scene.lesions.forEach((l, i) => {
      if (this.hidden.has(l.name)) return;
      const [x1, y1, x2, y2] = l.box;
      if (x >= x1 - pad && x <= x2 + pad && y >= y1 - pad && y <= y2 + pad) {
        const a = (x2 - x1) * (y2 - y1);
        if (a < bestArea) {
          bestArea = a;
          best = i;
        }
      }
    });
    return best;
  }

  draw() {
    const c = this.canvas, dpr = window.devicePixelRatio || 1;
    const W = c.parentElement!.clientWidth, H = c.parentElement!.clientHeight;
    c.width = Math.round(W * dpr);
    c.height = Math.round(H * dpr);
    const ctx = this.ctx;
    ctx.fillStyle = getComputedStyle(c).getPropertyValue("--image-bg").trim() || "#07090c";
    ctx.fillRect(0, 0, c.width, c.height);
    const s = this.scene;
    if (!this.img || !s) return;
    const { width: iw, height: ih } = s.image;
    this.k = Math.min(c.width / iw, c.height / ih);
    this.ox = (c.width - iw * this.k) / 2;
    this.oy = (c.height - ih * this.k) / 2;
    ctx.save();
    ctx.translate(this.ox, this.oy);
    ctx.scale(this.k, this.k);
    ctx.drawImage(this.img, 0, 0, iw, ih);
    const lw = 1.5 / this.k;

    if (this.rings && s.eye.has_fovea) {
      ctx.strokeStyle = "rgba(255,255,255,0.75)";
      ctx.lineWidth = lw;
      for (const d of s.eye.etdrs_mm) {
        const pts = ringImage(s.eye, d, 96);
        ctx.beginPath();
        pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
        ctx.closePath();
        ctx.stroke();
      }
    }
    if (s.eye.has_fovea && s.screening) { // one disc diameter around the fovea: exudates inside raise the edema risk
      const pts = ringImage(s.eye, 2 * s.screening.dd_mm, 96);
      ctx.strokeStyle = "rgba(255,170,60,0.95)";
      ctx.lineWidth = 1.5 * lw;
      ctx.setLineDash([6 / this.k, 5 / this.k]);
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.stroke();
      ctx.setLineDash([]);
    }
    const near = s.screening ? edgeDD(s, s.screening.dd_mm) : [];
    s.lesions.forEach((l, i) => {
      if (this.hidden.has(l.name)) return;
      const [x1, y1, x2, y2] = l.box;
      const sel = i === this.selected;
      const zone = l.name === EXUDATE && (near[i] ?? Infinity) <= 1; // the exudates that make the edema risk 2
      ctx.strokeStyle = zone ? "rgba(255,170,60,1)" : css(l.name, sel ? 1 : 0.9);
      ctx.lineWidth = sel ? 3 * lw : zone ? 2.5 * lw : lw;
      const m = sel ? 6 / this.k : 0;
      ctx.strokeRect(x1 - m, y1 - m, x2 - x1 + 2 * m, y2 - y1 + 2 * m);
    });
    const lm = s.landmarks;
    if (lm.disc && lm.disc_d) {
      ctx.strokeStyle = css("optic disc");
      ctx.lineWidth = 2 * lw;
      ctx.beginPath();
      ctx.arc(lm.disc[0], lm.disc[1], lm.disc_d / 2, 0, 2 * Math.PI);
      ctx.stroke();
    }
    if (lm.fovea) {
      const [x, y] = lm.fovea, a = 10 / this.k;
      ctx.strokeStyle = css("fovea");
      ctx.lineWidth = 2 * lw;
      ctx.beginPath();
      ctx.moveTo(x - a, y);
      ctx.lineTo(x + a, y);
      ctx.moveTo(x, y - a);
      ctx.lineTo(x, y + a);
      ctx.stroke();
    }
    ctx.restore();
  }
}
