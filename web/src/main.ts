import "./style.css";
import type { Models } from "./pipeline";
import { LANDMARKS, LESIONS, type Scene, css } from "./types";
import { screen } from "./screening";
import { PhotoView } from "./view2d";
import { EyeView } from "./view3d";

const BASE = import.meta.env.BASE_URL;
const $ = <T extends Element>(q: string) => document.querySelector(q) as T;

const photo = new PhotoView($("#photo"));
const eye = new EyeView($("#eye"));
let current: Scene | null = null;
const hidden = new Set<string>();
/** False while the shown photo was analysed without the lesion model: then there is nothing to screen. */
let lesionModel = true;

const status = (msg: string) => ($("#status").textContent = msg);

function select(i: number) {
  photo.selected = eye.selected = i;
  photo.draw();
  eye.layout();
  const d = $("#detail");
  const l = i >= 0 && current ? current.lesions[i] : null;
  if (!l) {
    d.textContent = "Hover a lesion in either view.";
    return;
  }
  const w = Math.round(l.box[2] - l.box[0]), h = Math.round(l.box[3] - l.box[1]);
  d.innerHTML = `<span class="sw" style="background:${css(l.name)}"></span><b>${l.name}</b>${l.conf < 1 ? ` (${l.conf.toFixed(2)})` : ""}<br>` +
    (l.dist_mm !== null ? `&asymp;${l.dist_mm.toFixed(1)} mm from the fovea<br>&asymp;${Math.round(l.ecc_deg!)}&deg; eccentricity<br>` : "") +
    (l.region ? `ETDRS: ${l.region.replace("_", " ")}<br>` : "") + `${w} &times; ${h} px in the photo`;
}
photo.onHover = select;
eye.onHover = select;

function info(s: Scene) {
  const q = s.qc, lm = s.landmarks;
  const rows: [string, string][] = [
    ["eye", s.eye.laterality ? `${s.eye.laterality}` : "unknown"],
    // estimates from a model eye: rounded, and marked as such
    ["camera field", q.field_deg === null ? "-" : q.scale_source === "fallback" ? `${Math.round(q.field_deg)}&deg; (assumed)` : `&asymp;${Math.round(q.field_deg)}&deg;`],
    ["disc diameter", q.disc_mm !== null ? `&asymp;${q.disc_mm.toFixed(1)} mm` : "-"],
    ["disc to fovea", q.disc_fovea_dd !== null ? `&asymp;${q.disc_fovea_dd.toFixed(1)} disc diam.` : "-"],
    ["disc / fovea from", `${lm.source.disc ?? "-"} / ${lm.source.fovea ?? "-"}`],
  ];
  if (q.flags.length) rows.push(["checks", `<span class="flag">${q.flags.join(", ").replaceAll("_", " ")}</span>`]);
  $("#eyeinfo").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  screening(s);

  $("#counts").innerHTML = LESIONS.map((n) => {
    const near = s.summary.nearest_mm[n];
    return `<tr><td><label><input type="checkbox" data-cls="${n}" ${hidden.has(n) ? "" : "checked"}>
      <span class="sw" style="background:${css(n)}"></span>${n}</label></td><td class="n">${s.summary.count[n] ?? 0}</td>
      <td class="n" title="nearest to the fovea">${near !== null && near !== undefined ? `&asymp;${near.toFixed(1)} mm` : ""}</td></tr>`;
  }).join("");
  $("#counts").querySelectorAll("input").forEach((el) =>
    el.addEventListener("change", () => {
      const n = (el as HTMLInputElement).dataset.cls!;
      (el as HTMLInputElement).checked ? hidden.delete(n) : hidden.add(n);
      photo.draw();
      eye.layout();
      etdrs(s);
      screening(s);
    }),
  );
  etdrs(s);
  $("#etdrsnote").textContent = s.source === "labels"
    ? "Ground-truth lesions of the dataset."
    : "Found by the lesion model, which misses many lesions (microaneurysms most): not a reliable count.";
}

/** Referable DR and macular edema risk, from the lesions shown (hidden classes do not count). */
function screening(s: Scene) {
  if (!lesionModel) {
    const na = "not available: the lesion model did not load";
    $("#screening").innerHTML = `<dt>referable DR</dt><dd>${na}</dd><dt>macular edema risk</dt><dd>${na}</dd>`;
    $("#screennote").textContent = "";
    return;
  }
  const r = screen({ ...s, lesions: s.lesions.filter((l) => !hidden.has(l.name)) });
  const n = r.dr.lesions, need = r.dr.needed;
  const dr = r.dr.referable ? `<span class="flag">yes</span>: ${n} haemorrhages and exudates (${need} or more)`
    : n ? `no: ${n} haemorrhage${n === 1 ? "" : "s"} or exudate${n === 1 ? "" : "s"}, ${need} needed`
    : r.dr.microaneurysms ? "no: microaneurysms only" : "no: none found";
  const d = r.dme;
  const dd = (v: number) => `&asymp;${v.toFixed(1)} disc diam.`;
  const dme = d.grade === null ? "not graded (no fovea)"
    : d.grade === 2 ? `<span class="flag">2</span>: exudate ${dd(d.nearest_dd!)} from the fovea`
    : d.grade === 1 ? `1: nearest exudate ${dd(d.nearest_dd!)} from the fovea` : "0: no hard exudate";
  $("#screening").innerHTML = `<dt>referable DR</dt><dd>${dr}</dd><dt>macular edema risk</dt><dd>${dme}</dd>`;
  $("#screennote").textContent = s.source === "labels"
    ? `Counted here from the dataset's own lesions. The threshold of ${need} was set for the lesion model, which ` +
      "finds far fewer, so with these labels it calls more eyes referable."
    : "";
}

/** 9-subfield ETDRS diagram with the number of visible lesions in each. */
function etdrs(s: Scene) {
  const svg = $("#etdrs");
  if (!s.eye.has_fovea) {
    svg.innerHTML = `<text x="0" y="0" class="ax">no fovea</text>`;
    return;
  }
  const n: Record<string, number> = {};
  for (const l of s.lesions) if (l.region && !hidden.has(l.name)) n[l.region] = (n[l.region] ?? 0) + 1;
  const nasal = s.eye.laterality === "right" ? 1 : -1;
  const pos: Record<string, [number, number]> = { center: [0, 0] };
  for (const [ring, r] of [["inner", 50], ["outer", 85]] as const) {
    pos[`${ring}_nasal`] = [nasal * r, 0];
    pos[`${ring}_temporal`] = [-nasal * r, 0];
    pos[`${ring}_superior`] = [0, -r];
    pos[`${ring}_inferior`] = [0, r];
  }
  const d = 100 * Math.SQRT1_2;
  svg.innerHTML = `<circle r="17"/><circle r="66"/><circle r="104"/>` +
    [[1, 1], [1, -1], [-1, 1], [-1, -1]].map(([a, b]) => `<line x1="${a * 12}" y1="${b * 12}" x2="${a * d}" y2="${b * d}"/>`).join("") +
    Object.entries(pos).map(([k, [x, y]]) => `<text x="${x}" y="${y}">${n[k] ?? 0}</text>`).join("") +
    `<text class="ax" x="${nasal * 100}" y="-96">N</text><text class="ax" x="${-nasal * 100}" y="-96">T</text>`;
  $("#etdrs").setAttribute("aria-label", `lesions per ETDRS subfield, outside the grid: ${n.outside ?? 0}`);
}

function show(img: TexImageSource & CanvasImageSource, s: Scene) {
  s.screening = screen(s); // the viewer's rules, also for scenes written by Python
  current = s;
  photo.hidden = eye.hidden = hidden;
  photo.set(img, s);
  eye.set(s, img);
  info(s);
  select(-1);
}

// ---- gallery ---------------------------------------------------------------------------------------------------
async function loadImage(url: string): Promise<HTMLImageElement> {
  const im = new Image();
  im.src = url;
  await im.decode();
  return im;
}

async function gallery() {
  let index: { name: string; image: string; scene: string; lesions: number }[] = [];
  try {
    index = await (await fetch(`${BASE}gallery/index.json`)).json();
  } catch {
    $("#gallery").innerHTML = `<span class="note">No examples yet (run <code>retina3d gallery</code>).</span>`;
    return;
  }
  const box = $("#gallery");
  box.innerHTML = "";
  index.forEach((g, k) => {
    const b = document.createElement("button");
    b.title = `${g.name}: ${g.lesions} lesions`;
    b.innerHTML = `<img src="${BASE}gallery/${g.image}" alt="${g.name}" loading="lazy">`;
    b.onclick = async () => {
      box.querySelectorAll("button").forEach((x) => x.classList.remove("on"));
      b.classList.add("on");
      status(`loading ${g.name}`);
      const [im, s] = await Promise.all([loadImage(`${BASE}gallery/${g.image}`), fetch(`${BASE}gallery/${g.scene}`).then((r) => r.json())]);
      lesionModel = true;
      show(im, s);
      status(`${g.name} (${s.source === "labels" ? "ground-truth lesions" : "model output"})`);
    };
    box.appendChild(b);
    if (k === 0) b.click();
  });
}

// ---- your own photo: models run here, in the browser ------------------------------------------------------------
// Models that loaded stay loaded; a missing one is asked for again with the next photo, so a dropped connection
// during the 38 MB download does not need a page reload.
const loaded: Models = {};
let loading: Promise<Models> | null = null;
function loadModels(): Promise<Models> {
  loading ??= (async () => {
    const { Detector } = await import("./detector");
    let shown = -1;
    const progress = (got: number, total: number) => {
      const mb = Math.floor(got / 1e6);
      if (mb === shown) return;
      shown = mb;
      status(`downloading the lesion model (first time only): ${mb}${total ? ` of ${Math.round(total / 1e6)}` : ""} MB`);
    };
    const [lmk, les] = await Promise.allSettled([
      loaded.landmarks ?? Detector.load(`${BASE}models/ddr-landmarks.onnx`, 640, LANDMARKS),
      loaded.lesions ?? Detector.load(`${BASE}models/ddr-lesions.onnx`, 1024, LESIONS, progress),
    ]);
    if (lmk.status === "fulfilled") loaded.landmarks = lmk.value;
    if (les.status === "fulfilled") loaded.lesions = les.value;
    loading = null;
    return { ...loaded };
  })();
  return loading;
}

$("#file").addEventListener("change", async (e) => {
  const file = (e.target as HTMLInputElement).files?.[0];
  if (!file) return;
  try {
    const bmp = await createImageBitmap(file);
    status("loading the models");
    const m = await loadModels();
    const { analyze } = await import("./pipeline");
    const t0 = performance.now();
    const s = await analyze(bmp, file.name, m, undefined, status);
    lesionModel = !!m.lesions;
    show(bmp, s);
    const missing = [!m.landmarks && "disc/fovea model", !m.lesions && "lesion model"].filter(Boolean);
    status(`${file.name}: ${((performance.now() - t0) / 1000).toFixed(1)} s` + (missing.length ? `, ${missing.join(" and ")} not available` : ""));
    $("#gallery").querySelectorAll("button").forEach((x) => x.classList.remove("on"));
  } catch (err) {
    status(`could not analyse this image: ${(err as Error).message}`);
  }
});

document.querySelectorAll<HTMLButtonElement>("[data-view]").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("[data-view]").forEach((x) => x.classList.remove("on"));
    b.classList.add("on");
    eye.view(b.dataset.view as "front" | "side" | "back");
  }),
);
// a link can open a view: #inside, #side or #outside
const linked = ({ "#inside": "front", "#side": "side", "#outside": "back" } as Record<string, string>)[location.hash];
if (linked) document.querySelector<HTMLButtonElement>(`[data-view="${linked}"]`)?.click();
// the colours changed (index.html): the photo canvas paints its background itself
window.addEventListener("themechange", () => photo.draw());
$("#rings").addEventListener("change", (e) => {
  const on = (e.target as HTMLInputElement).checked;
  photo.rings = on;
  photo.draw();
  eye.showRings(on);
});
$("#spread").addEventListener("change", (e) => {
  const on = (e.target as HTMLInputElement).checked;
  eye.setMode(on ? "fill" : "true");
  ($("#spreadnote") as HTMLElement).hidden = !on;
});
$("#size").addEventListener("input", (e) => {
  eye.markerScale = +(e.target as HTMLInputElement).value;
  eye.layout();
});

gallery();
