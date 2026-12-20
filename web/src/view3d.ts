// The eye in 3D, a closed globe with cornea, iris and lens. Two ways to put the photograph on it:
//  true (default): the eye model run backwards for every pixel (retina point -> ray through the nodal point ->
//        camera -> photo), so the photo covers only the patch the camera saw and sits exactly where to_sphere
//        puts the lesions; ETDRS rings and lesion sizes are in mm.
//  fill ("Spread photo"): an illustration. The photo is spread over the whole globe, its centre at the back and
//        its rim at the limbus (an azimuthal equidistant map of the field-of-view circle), about five times too
//        large; positions, distances and sizes on it are not anatomical, so the ETDRS grid is left out.
// Lesions, disc, fovea and rings are placed with the same mapping as the texture. The measurements in the side
// panel always come from the true model. Eye frame (x right, y down, z posterior) is shown in three.js as
// (x, -y, -z): image-right stays right, image-up stays up, and the fovea is at the back.

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { CSS2DObject, CSS2DRenderer } from "three/examples/jsm/renderers/CSS2DRenderer.js";
import { type Vec2, type Vec3, arcMm, ringSphere, toImage, toSphere, transpose } from "./geometry";
import { COLORS, type Scene } from "./types";

const T = (p: Vec3, k = 1) => new THREE.Vector3(p[0] * k, -p[1] * k, -p[2] * k);
const PROJ = { equidistant: 0, gnomonic: 1, stereographic: 2 } as const;
// A closed globe: retina up to the ora serrata, sclera everywhere but the cornea, cornea and iris in front (mm).
const RETINA_CAP = 0.62 * Math.PI; // true scale: angle from the posterior pole to the ora serrata
const LIMBUS = 5.85, CORNEA_R = 7.8, PUPIL = 3.5; // corneal diameter 11.7 mm; dilated pupil, as for a fundus photo
// crystalline lens of an adult eye: 9.5 mm across, front surface radius 10 mm, back surface radius 6 mm (3.5 mm thick)
const LENS = { r: 4.75, front: 10, back: 6 };
export type Mode = "fill" | "true";

const vertex = /* glsl */ `
varying vec3 vEye;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vEye = vec3(w.x, -w.y, -w.z);
  gl_Position = projectionMatrix * viewMatrix * w;
}`;

const fragment = /* glsl */ `
uniform sampler2D map;
uniform mat3 camFromEye;
uniform float dn, f, R, hasImage;
uniform vec2 c, size;
uniform vec3 fov, base;
uniform int proj, fill;
uniform float fillMax;
varying vec3 vEye;
float ginv(float t) { return proj == 1 ? tan(t) : (proj == 2 ? 2.0 * tan(0.5 * t) : t); }
void main() {
  vec3 col = base;
  vec2 px = vec2(-1.0);
  if (fill == 1) { // angle from the back of the camera axis -> radius in the field-of-view circle
    vec3 w = camFromEye * normalize(vEye);
    float b = acos(clamp(w.z, -1.0, 1.0));
    if (b < fillMax) px = fov.xy + fov.z * (b / fillMax) * normalize(w.xy + vec2(1e-9, 0.0));
  } else { // ray through the nodal point -> camera
    vec3 u = camFromEye * normalize(vEye - vec3(0.0, 0.0, -dn));
    float theta = acos(clamp(u.z, -1.0, 1.0));
    if (theta < 1.45) px = c + f * ginv(theta) * normalize(u.xy + vec2(1e-9, 0.0));
  }
  if (hasImage > 0.5 && distance(px, fov.xy) < fov.z - 1.0 && px.x >= 0.0 && px.y >= 0.0 && px.x < size.x && px.y < size.y)
    col = texture2D(map, px / size).rgb; // flipY off: row 0 of the texture is the top of the photo
  float shade = 0.72 + 0.28 * clamp(vEye.z / R, 0.0, 1.0); // a little darker away from the posterior pole
  gl_FragColor = vec4(col * shade, 1.0);
}`;

export class EyeView {
  private renderer: THREE.WebGLRenderer;
  private labels: CSS2DRenderer;
  private scene3 = new THREE.Scene();
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private group = new THREE.Group();
  private rings = new THREE.Group();
  private markers: THREE.InstancedMesh | null = null;
  private radii: number[] = [];
  private data: Scene | null = null;
  private img: TexImageSource | null = null;
  private pos: THREE.Vector3[] = []; // lesion centres on the globe, in the current mode
  mode: Mode = "true";
  private ray = new THREE.Raycaster();
  hidden = new Set<string>();
  markerScale = 1;
  selected = -1;
  onHover: (i: number) => void = () => {};

  constructor(private host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(window.devicePixelRatio);
    host.appendChild(this.renderer.domElement);
    this.labels = new CSS2DRenderer();
    this.labels.domElement.className = "labels3d";
    host.appendChild(this.labels.domElement);
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.1, 500);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.minDistance = 6;
    this.controls.maxDistance = 120;
    this.scene3.add(new THREE.AmbientLight(0xffffff, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(20, 30, 40);
    this.scene3.add(sun, this.group);
    this.view("front");
    new ResizeObserver(() => this.resize()).observe(host);
    this.renderer.domElement.addEventListener("pointermove", (e) => this.onHover(this.pick(e)));
    this.renderer.domElement.addEventListener("pointerleave", () => this.onHover(-1));
    this.renderer.setAnimationLoop(() => {
      this.controls.update();
      this.renderer.render(this.scene3, this.camera);
      this.hideHiddenLabels();
      if (this.lens) {
        const c = this.lens.worldToLocal(this.camera.position.clone()), g = this.lens.geometry.boundingBox!;
        this.lens.visible = !g.clone().expandByScalar(0.5).containsPoint(c);
      }
      this.labels.render(this.scene3, this.camera);
    });
  }

  private current: "front" | "side" | "back" = "front";
  private labelObjs: CSS2DObject[] = [];
  private lens: THREE.Mesh | null = null; // hidden while the camera is inside it (the views from inside the eye)
  private lensLabel: CSS2DObject | null = null;
  private sized = false;

  setMode(mode: Mode) {
    this.mode = mode;
    if (this.data) this.set(this.data, this.img);
  }

  /** limbus angle from the front pole, and the largest angle from the back that the filled photo reaches */
  private fillMax(R: number) {
    return Math.PI - Math.asin(LIMBUS / R);
  }

  /** An image point on the globe (radius R * k), with the mapping of the current mode. */
  private place(p: Vec2, k = 1): THREE.Vector3 {
    const s = this.data!, e = s.eye;
    if (this.mode === "true") return T(toSphere(e, p), k);
    const dx = p[0] - s.fov.cx, dy = p[1] - s.fov.cy;
    const b = Math.min(1, Math.hypot(dx, dy) / s.fov.r) * this.fillMax(e.R), a = Math.atan2(dy, dx);
    const c = [Math.sin(b) * Math.cos(a), Math.sin(b) * Math.sin(a), Math.cos(b)];
    const v = e.Q.map((row) => e.R * (row[0] * c[0] + row[1] * c[1] + row[2] * c[2])) as Vec3; // eye <- camera
    return T(v, k);
  }

  /** A point of the true retinal sphere (eye frame) on the globe of the current mode. */
  private placeSphere(P: Vec3, k = 1): THREE.Vector3 {
    return this.mode === "true" ? T(P, k) : this.place(toImage(this.data!.eye, P), k);
  }

  /** front: inside the globe, facing the photo. side and back: the whole eyeball, fitted to the pane. */
  view(kind: "front" | "side" | "back") {
    this.current = kind;
    this.camera.fov = kind === "front" ? 55 : 35; // inside the eye the photo is close, so a wider lens
    this.camera.updateProjectionMatrix();
    const vf = THREE.MathUtils.degToRad(this.camera.fov), hf = 2 * Math.atan(Math.tan(vf / 2) * this.camera.aspect);
    const half = Math.min(vf, hf) / 2;
    if (kind === "front" && this.mode === "fill" && this.data) {
      // inside the globe near the front, facing the centre of the photo
      const target = this.place([this.data.fov.cx, this.data.fov.cy]);
      this.controls.target.copy(target);
      this.camera.position.copy(target).multiplyScalar(-8 / this.data.eye.R);
    } else if (kind === "front") {
      // inside the globe, on the fundus camera's axis (photo centre -> nodal point), far enough to show the photo
      const { target, dir, rim } = this.photoFrame();
      const fit = Math.max(...rim.map((p) => {
        const v = p.clone().sub(target), along = v.dot(dir);
        return along + v.sub(dir.clone().multiplyScalar(along)).length() / Math.tan(half / 1.1);
      }));
      this.controls.target.copy(target);
      this.camera.position.copy(target).addScaledVector(dir, Math.min(fit, 21));
    } else {
      const dist = 19 / Math.sin(half); // the globe (12 mm), the nerve stub and its label
      const dir = new THREE.Vector3(...((kind === "side" ? [1, 0.3, 1.15] : [0.3, 0.35, -1]) as [number, number, number]));
      if (kind === "back" && this.mode === "fill" && this.data) // face the centre of the photo, slightly from above
        dir.copy(this.place([this.data.fov.cx, this.data.fov.cy]).normalize()).add(new THREE.Vector3(0.15, 0.2, 0));
      this.controls.target.set(0, 0, kind === "side" || this.mode === "fill" ? 0 : -2);
      this.camera.position.copy(dir.normalize().multiplyScalar(dist)).add(this.controls.target);
    }
    this.controls.update();
  }

  /** Centre of the photographed patch, the direction back along the camera axis, and points on its rim. */
  private photoFrame() {
    const s = this.data;
    if (!s) {
      const target = new THREE.Vector3(0, 0, -12);
      return { target, dir: new THREE.Vector3(0, 0, 1), rim: [7, -7].flatMap((v) => [target.clone().setX(v), target.clone().setY(v)]) };
    }
    const e = s.eye, { cx, cy, r } = s.fov;
    const target = T(toSphere(e, [cx, cy]));
    const dir = new THREE.Vector3(0, 0, e.d_n).sub(target).normalize(); // towards the nodal point
    const rim = Array.from({ length: 12 }, (_, i) => {
      const a = (2 * Math.PI * i) / 12;
      return T(toSphere(e, [cx + r * Math.cos(a), cy + r * Math.sin(a)]));
    });
    return { target, dir, rim };
  }

  private resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    this.renderer.setSize(w, h);
    this.labels.setSize(w, h);
    this.camera.aspect = w / Math.max(h, 1);
    this.camera.updateProjectionMatrix();
    if (!this.sized && w > 0 && h > 0) {
      this.sized = true;
      this.view(this.current); // fit again now that the pane has its size
    }
  }

  /** HTML labels are drawn over everything: hide those on the far side of the globe (from outside) and those
   * outside the globe (from inside). */
  private hideHiddenLabels() {
    const C = this.camera.position, R = this.data?.eye.R ?? 12, inside = C.length() < R;
    for (const o of this.labelObjs) {
      const P = o.position;
      o.visible = inside ? P.length() < R : P.dot(C.clone().sub(P)) > 0;
    }
    // the lens is seen only through the pupil, from in front of the eye
    if (this.lensLabel) this.lensLabel.visible = inside || C.z > 0.6 * C.length();
  }

  /** A line on the globe, drawn just inside it (seen from inside) and just outside it (seen from outside): the
   * retina is opaque, so one copy alone would be hidden from the other side. */
  private onBothSides(parent: THREE.Object3D, mat: THREE.Material, loop: boolean, points: (k: number) => THREE.Vector3[]) {
    for (const k of [0.996, 1.004]) {
      const g = new THREE.BufferGeometry().setFromPoints(points(k));
      const line = loop ? new THREE.LineLoop(g, mat) : new THREE.Line(g, mat);
      if (mat instanceof THREE.LineDashedMaterial) line.computeLineDistances();
      parent.add(line);
    }
  }

  private label(text: string, pos: THREE.Vector3, cls = ""): CSS2DObject {
    const el = document.createElement("div");
    el.className = `label3d ${cls}`;
    el.textContent = text;
    const o = new CSS2DObject(el);
    o.position.copy(pos);
    this.group.add(o);
    this.labelObjs.push(o);
    return o;
  }

  set(scene: Scene, img: TexImageSource | null) {
    this.group.traverse((o) => {
      if (o instanceof CSS2DObject) o.element.remove();
      if ((o as THREE.Mesh).geometry) (o as THREE.Mesh).geometry.dispose();
    });
    this.group.clear();
    this.labelObjs = [];
    this.lens = null;
    this.lensLabel = null;
    this.rings = new THREE.Group();
    this.data = scene;
    this.img = img;
    this.selected = -1;
    const e = scene.eye, R = e.R, fill = this.mode === "fill";

    // retina, painted with the photo
    const tex = img ? new THREE.Texture(img as THREE.Texture["image"]) : null;
    if (tex) {
      tex.flipY = false; // ImageBitmaps (opened photos) ignore flipY, so no source uses it
      tex.needsUpdate = true;
      tex.colorSpace = THREE.NoColorSpace;
      tex.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
      tex.generateMipmaps = true;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
    }
    const camFromEye = transpose(e.Q);
    const uniforms = {
      map: { value: tex }, hasImage: { value: tex ? 1 : 0 }, R: { value: R }, dn: { value: e.d_n }, f: { value: e.f },
      c: { value: new THREE.Vector2(e.cx, e.cy) }, size: { value: new THREE.Vector2(scene.image.width, scene.image.height) },
      fov: { value: new THREE.Vector3(scene.fov.cx, scene.fov.cy, scene.fov.r) }, proj: { value: PROJ[e.projection] },
      fill: { value: fill ? 1 : 0 }, fillMax: { value: this.fillMax(R) },
      base: { value: new THREE.Vector3(0.62, 0.24, 0.13) },
      camFromEye: { value: new THREE.Matrix3().set(...(camFromEye.flat() as [number, number, number, number, number, number, number, number, number])) },
    };
    // fill: the whole globe up to the limbus, where the iris sits; true scale: up to the ora serrata
    const retina = new THREE.SphereGeometry(R, 256, 160, 0, 2 * Math.PI, 0, fill ? this.fillMax(R) : RETINA_CAP).rotateX(-Math.PI / 2);
    this.group.add(new THREE.Mesh(retina, new THREE.ShaderMaterial({ uniforms, vertexShader: vertex, fragmentShader: fragment, side: THREE.DoubleSide })));

    // true scale: sclera, translucent so that from outside the retina and the lesions show through. fill: the photo
    // itself is the outside of the globe
    const Rs = fill ? R : R + 0.4, limbusAngle = Math.asin(LIMBUS / Rs), limbusZ = Rs * Math.cos(limbusAngle);
    if (!fill) {
      const sclera = new THREE.SphereGeometry(Rs, 128, 64, 0, 2 * Math.PI, 0, Math.PI - limbusAngle).rotateX(-Math.PI / 2);
      this.group.add(new THREE.Mesh(sclera, new THREE.MeshStandardMaterial({
        color: 0xf1ece4, roughness: 0.55, transparent: true, opacity: 0.4, depthWrite: false,
      })));
    }
    // cornea (a clear cap on the limbus) and iris
    const capAngle = Math.asin(LIMBUS / CORNEA_R);
    const cornea = new THREE.SphereGeometry(CORNEA_R, 64, 24, 0, 2 * Math.PI, 0, capAngle).rotateX(Math.PI / 2);
    cornea.translate(0, 0, limbusZ - CORNEA_R * Math.cos(capAngle));
    this.group.add(new THREE.Mesh(cornea, new THREE.MeshStandardMaterial({
      color: 0xd8ecff, roughness: 0.05, transparent: true, opacity: 0.25, depthWrite: false,
    })));
    const irisZ = limbusZ - 0.5;
    const iris = new THREE.Mesh(new THREE.RingGeometry(PUPIL, Math.sqrt(Rs * Rs - irisZ * irisZ) - 0.1, 64),
                                new THREE.MeshStandardMaterial({ color: 0x5b3a22, roughness: 0.8, side: THREE.DoubleSide }));
    iris.position.z = irisZ;
    this.group.add(iris);
    // lens, right behind the iris, which rests on it; clear with the faint yellow of an adult lens
    const sag = (rad: number) => rad - Math.sqrt(rad * rad - LENS.r * LENS.r);
    const profile = Array.from({ length: 49 }, (_, i) => { // back pole -> equator -> front pole, in (radius, axis)
      const back = i <= 24, t = back ? i / 24 : (48 - i) / 24, x = LENS.r * Math.sin((t * Math.PI) / 2);
      const rad = back ? LENS.back : LENS.front;
      const y = Math.sqrt(rad * rad - x * x) - Math.sqrt(rad * rad - LENS.r * LENS.r);
      return new THREE.Vector2(x, back ? -y : y);
    });
    const lensGeo = new THREE.LatheGeometry(profile, 64).rotateX(Math.PI / 2); // lathe axis y -> eye axis z
    lensGeo.computeBoundingBox();
    this.lens = new THREE.Mesh(lensGeo, new THREE.MeshPhysicalMaterial({
      color: 0xf6efd2, roughness: 0.05, clearcoat: 1, transparent: true, opacity: 0.16, depthWrite: false,
    }));
    this.lens.position.z = irisZ - 0.1 - sag(LENS.front);
    this.group.add(this.lens);
    this.lensLabel = this.label("lens", new THREE.Vector3(0, -(LENS.r + 0.6), this.lens.position.z), "quad");
    const lm = scene.landmarks;
    if (lm.disc && lm.disc_d) {
      const dir = this.place(lm.disc as Vec2).normalize();
      const r = 1.5, L = 5; // first 5 mm of the optic nerve leaving the eye at the disc, about 3 mm across
      const nerve = new THREE.Mesh(new THREE.CylinderGeometry(r, r * 1.05, L, 48, 1, false),
                                   new THREE.MeshStandardMaterial({ color: 0xf3dfb8, roughness: 0.7, side: THREE.DoubleSide }));
      nerve.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      nerve.position.copy(dir.clone().multiplyScalar(Rs + L / 2));
      this.group.add(nerve);
      this.onBothSides(this.group, new THREE.LineBasicMaterial({ color: 0xffffff }), true, (k) =>
        Array.from({ length: 72 }, (_, i) => {
          const a = (2 * Math.PI * i) / 72;
          return this.place([lm.disc![0] + (lm.disc_d! / 2) * Math.cos(a), lm.disc![1] + (lm.disc_d! / 2) * Math.sin(a)], k);
        }));
      // above the disc, clear of the N of the ETDRS grid, which falls next to the disc on the fovea's side
      this.label("optic disc", this.place([lm.disc[0], lm.disc[1] - 0.8 * lm.disc_d], 0.97), "disc");
      this.label("optic nerve", dir.clone().multiplyScalar(Rs + L + 0.8), "nerve");
    }

    // ETDRS grid around the fovea: a standard in mm, so only at true scale
    if (e.has_fovea && !fill) {
      const mat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.8 });
      for (const d of e.etdrs_mm)
        this.onBothSides(this.rings, mat, true, (k) => ringSphere(e, d, 160).map((p) => this.placeSphere(p, k)));
      const [d0, , d2] = e.etdrs_mm.map((d) => d / 2 / R);
      for (const az of [45, 135, 225, 315]) {
        const a = (az * Math.PI) / 180;
        this.onBothSides(this.rings, mat, false, (k) =>
          Array.from({ length: 24 }, (_, i) => {
            const s = d0 + ((d2 - d0) * i) / 23;
            return this.placeSphere([R * Math.sin(s) * Math.cos(a), R * Math.sin(s) * Math.sin(a), R * Math.cos(s)], k);
          }));
      }
      this.rings.visible = this.ringsOn;
      this.group.add(this.rings);
      const zone = scene.screening?.dd_mm; // one disc diameter around the fovea (macular edema risk)
      if (zone) {
        const dashed = new THREE.LineDashedMaterial({ color: 0xffaa3c, dashSize: 0.22, gapSize: 0.16 });
        this.onBothSides(this.group, dashed, true, (k) => ringSphere(e, 2 * zone, 160).map((p) => this.placeSphere(p, k)));
      }
      const nasal = e.laterality === "right" ? 1 : -1, s = 3.8 / R;
      const at = (x: number, y: number) => this.placeSphere([R * Math.sin(s) * x, R * Math.sin(s) * y, R * Math.cos(s)], 0.99);
      this.label("N", at(nasal, 0), "quad");
      this.label("T", at(-nasal, 0), "quad");
      this.label("S", at(0, -1), "quad");
      this.label("I", at(0, 1), "quad");
    }
    if (e.has_fovea) {
      // fill: the fovea mark grows with the photo (mm per pixel on this globe over true mm per pixel at the fovea)
      const fi = toImage(e, [0, 0, R]), fp = this.placeSphere([0, 0, R], 0.995);
      const k = fill ? (R * this.fillMax(R) / scene.fov.r) / (arcMm(e, toSphere(e, fi), toSphere(e, [fi[0] + 10, fi[1]])) / 10) : 1;
      const mark = new THREE.RingGeometry(0.12 * k, 0.2 * k, 32), pink = new THREE.MeshBasicMaterial({ color: 0xff78ff, side: THREE.DoubleSide });
      for (const r of [0.995, 1.005]) { // seen from inside and from outside
        const fovea = new THREE.Mesh(mark, pink);
        fovea.position.copy(fp).multiplyScalar(r / 0.995);
        fovea.lookAt(0, 0, 0);
        this.group.add(fovea);
      }
      this.label("fovea", fp.clone().add(new THREE.Vector3(0, -0.45 * k, 0)), "fovea");
    }

    // lesions: one flat spot each, sized by the lesion's extent on the retina
    const n = scene.lesions.length;
    this.pos = scene.lesions.map((l) => this.place([(l.box[0] + l.box[2]) / 2, (l.box[1] + l.box[3]) / 2]));
    const mmPerPx = R * this.fillMax(R) / scene.fov.r; // fill: along the radius of the photo
    this.radii = scene.lesions.map((l) => {
      if (fill) { // dots that grow a little with the lesion, so that they mark lesions without covering the photo
        const px = Math.hypot(l.box[2] - l.box[0], l.box[3] - l.box[1]) / 2 / Math.SQRT2;
        return Math.min(Math.max(px, 0.006 * scene.fov.r), 0.014 * scene.fov.r) * mmPerPx;
      }
      const a = toSphere(e, [l.box[0], l.box[1]]), b = toSphere(e, [l.box[2], l.box[3]]);
      return Math.max(arcMm(e, a, b) / 2 / Math.SQRT2, 0.08); // radius of a disc with the box's area, roughly
    });
    if (n) {
      this.markers = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 12, 8), new THREE.MeshBasicMaterial({ toneMapped: false }), n);
      scene.lesions.forEach((l, i) => {
        const [r, g, b] = COLORS[l.name] ?? [200, 200, 200];
        this.markers!.setColorAt(i, new THREE.Color().setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace));
      });
      this.group.add(this.markers);
      this.layout();
    } else {
      this.markers = null;
    }
    if (this.sized) this.view(this.current); // frame the new photo
  }

  /** Marker positions and sizes (after a change of hidden classes, size or selection). */
  layout() {
    if (!this.markers || !this.data) return;
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), z = new THREE.Vector3(0, 0, 1);
    this.data.lesions.forEach((l, i) => {
      const hide = this.hidden.has(l.name);
      // the lesion's size on this globe, never so small that a microaneurysm disappears. Lesions lie in the
      // retina, a layer about 0.25 mm thick: a flat spot in the surface, standing out just enough to be seen
      // from inside and from outside
      const s = hide ? 0 : this.radii[i] * this.markerScale * (i === this.selected ? 2.5 : 1);
      q.setFromUnitVectors(z, this.pos[i].clone().normalize());
      m.compose(this.pos[i], q, new THREE.Vector3(s, s, s * 0.2));
      this.markers!.setMatrixAt(i, m);
    });
    this.markers.instanceMatrix.needsUpdate = true;
    this.markers.computeBoundingSphere();
  }

  private ringsOn = true;
  showRings(on: boolean) {
    this.ringsOn = on;
    this.rings.visible = on;
  }

  private pick(e: PointerEvent): number {
    if (!this.markers) return -1;
    const r = this.renderer.domElement.getBoundingClientRect();
    const p = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.ray.setFromCamera(p, this.camera);
    const hit = this.ray.intersectObject(this.markers, false)[0];
    return hit?.instanceId ?? -1;
  }
}
