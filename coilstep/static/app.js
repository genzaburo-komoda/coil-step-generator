import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const NUMBERS = ["inner_diameter", "total_turns", "layers", "turns_per_layer", "wire_diameter",
  "insulation_thickness", "wire_gap", "lead_length"];
const INPUTS = [...NUMBERS, "lead_style", "include_insulation"];

// ---------------------------------------------------------------- 3D 表示
const view = $("view");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.localClippingEnabled = true;
view.prepend(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f96, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
camera.add(sun);
sun.position.set(0.5, 1, 1);
scene.add(camera);
const cut = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
const group = new THREE.Group();
scene.add(group);
let ball = new THREE.Sphere(new THREE.Vector3(), 5);

const render = () => renderer.render(scene, camera);
controls.addEventListener("change", render);

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  if (!w || !h) return;
  renderer.setPixelRatio(devicePixelRatio);
  renderer.setSize(w, h);
  const r = ball.radius * 1.1, a = w / h;
  const sx = a > 1 ? r * a : r, sy = a > 1 ? r : r / a;
  Object.assign(camera, { left: -sx, right: sx, top: sy, bottom: -sy });
  camera.updateProjectionMatrix();
  render();
}
new ResizeObserver(resize).observe(view);

const DIRECTIONS = { iso: [1, -1.6, 0.9], front: [0, -1, 0], top: [0, -0.0001, 1] };
function look(name) {
  const d = new THREE.Vector3(...DIRECTIONS[name]).normalize();
  controls.target.copy(ball.center);
  camera.position.copy(ball.center).addScaledVector(d, ball.radius * 4);
  camera.near = 0.01 * ball.radius;
  camera.far = 20 * ball.radius;
  camera.zoom = 1;
  controls.update();
  resize();
}

const decode = (s, T) => new T(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);

function showMeshes(meshes) {
  for (const m of group.children) { m.geometry.dispose(); m.material.dispose(); }
  group.clear();
  for (const [name, m] of Object.entries(meshes)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(decode(m.position, Float32Array), 3));
    g.setAttribute("normal", new THREE.BufferAttribute(decode(m.normal, Float32Array), 3));
    g.setIndex(new THREE.BufferAttribute(decode(m.index, Uint32Array), 1));
    const ins = name === "insulation";
    const mat = new THREE.MeshStandardMaterial({
      color: ins ? 0xe0b070 : 0xc8733a, metalness: ins ? 0 : 0.35, roughness: 0.45,
      transparent: ins, opacity: ins ? 0.35 : 1, depthWrite: !ins, side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(g, mat);
    mesh.name = name;
    mesh.renderOrder = ins ? 1 : 0;
    // 断面用：面の裏側を単色で塗ると、切り口がふさがって見える
    const cap = new THREE.Mesh(g, new THREE.MeshBasicMaterial({
      color: ins ? 0xf0d9a8 : 0x9c4f1d, side: THREE.BackSide, clippingPlanes: [cut],
    }));
    cap.name = name + "_cap";
    group.add(mesh, cap);
  }
  ball = new THREE.Box3().setFromObject(group).getBoundingSphere(new THREE.Sphere());
  applyOptions();
}

function applyOptions() {
  const section = $("section").checked, showIns = $("show_insulation").checked;
  for (const m of group.children) {
    const ins = m.name.startsWith("insulation"), cap = m.name.endsWith("_cap");
    m.visible = (!ins || showIns) && (!cap || section);
    if (!cap) m.material.clippingPlanes = section ? [cut] : [];
  }
  render();
}

// ---------------------------------------------------------------- 入力とエラー
function readForm() {
  const p = {};
  for (const id of NUMBERS) {
    const s = $(id).value.normalize("NFKC").trim();   // 全角の数字も受け付ける
    p[id] = s === "" || Number.isNaN(Number(s)) ? null : Number(s);
  }
  p.lead_style = $("lead_style").value;
  p.include_insulation = $("include_insulation").checked;
  return p;
}

const fmt = (x) => String(+x.toFixed(4));
function rangeText(i) {
  const u = i.unit ? " " + i.unit : "";
  if (i.min != null && i.max != null) return i.min === i.max ? `${fmt(i.min)}${u}` : `${fmt(i.min)} 〜 ${fmt(i.max)}${u}`;
  if (i.min != null) return `${fmt(i.min)}${u} 以上`;
  if (i.max != null) return `${fmt(i.max)}${u} 以下`;
  return "";
}

function showErrors(err) {
  const box = $("errors");
  for (const id of INPUTS) $(id).removeAttribute("aria-invalid");
  box.replaceChildren();
  box.hidden = !err;
  if (!err) return;
  const head = document.createElement("strong");
  head.textContent = err.summary;
  const list = document.createElement("ul");
  const now = readForm();
  for (const i of err.issues) {
    $(i.param)?.setAttribute("aria-invalid", "true");
    const li = document.createElement("li");
    li.append(`${i.label}：${i.message}`);
    const range = rangeText(i);
    if (range) {
      const row = document.createElement("div");
      row.className = "range";
      row.append(`入力できる範囲 ${range}`);
      const v = now[i.param];
      const to = v != null && i.min != null && v < i.min ? i.min : i.max != null && (v == null || v > i.max) ? i.max : i.min;
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = `${fmt(to)} にする`;
      b.onclick = () => { $(i.param).value = fmt(to); changed(); $(i.param).focus(); };
      row.append(b);
      li.append(row);
    }
    list.append(li);
  }
  box.append(head, list);
}

// Python 側の操作。ウィンドウの準備ができると使えるようになる
const ready = new Promise((ok) => {
  if (window.pywebview?.api?.generate) ok(window.pywebview.api);
  else window.addEventListener("pywebviewready", () => ok(window.pywebview.api), { once: true });
});

function setStatus(text, busy = false) {
  $("status").textContent = text;
  $("status").classList.toggle("busy", busy);
}

const SAVES = { save_coil: "coil", save_centerline: "centerline" };
function enableSave(on) {
  for (const id in SAVES) $(id).disabled = !on;
}
for (const [id, what] of Object.entries(SAVES)) {
  $(id).addEventListener("click", async () => {
    const r = await (await ready).save(what);
    if (r.error) showErrors({ summary: r.error, issues: [] });
    else if (r.saved) setStatus(`保存しました：${r.saved}`);
  });
}

// 入力が変わったら、古いモデルを取り違えて保存しないようボタンを止め、成り立つかをすぐ調べる
let timer, turn = 0, shown = null;
const isShown = () => shown === JSON.stringify(readForm());
function changed() {
  enableSave(isShown());
  if (!busy) setStatus(shown && !isShown() ? "表示は変更前のモデルです。「モデルを作る」で更新します" : "");
  clearTimeout(timer);
  const mine = ++turn;
  timer = setTimeout(async () => {
    const r = await (await ready).check(readForm());
    if (!busy && mine === turn) showErrors(r.error);   // 待つ間に入力が変わっていたら捨てる
  }, 300);
}
for (const id of INPUTS) $(id).addEventListener("input", changed);

// ---------------------------------------------------------------- モデル作成
let busy = false;
async function generate() {
  if (busy) return;
  busy = true;
  clearTimeout(timer);
  turn++;
  $("generate").disabled = true;
  enableSave(false);
  const t0 = performance.now();
  const tick = setInterval(() => setStatus(`モデルを作っています… ${Math.round((performance.now() - t0) / 1000)} 秒`, true), 500);
  setStatus("モデルを作っています…", true);
  const params = readForm();
  let next = "";
  try {
    const r = await (await ready).generate(params);
    showErrors(r.error);
    if (!r.error) {
      shown = JSON.stringify(params);
      showMeshes(r.meshes);
      look("iso");
      showResult(r);
    } else {
      next = shown ? "表示は変更前のモデルです" : "";
      $(r.error.issues.find((i) => $(i.param))?.param)?.focus({ preventScroll: true });
      $("fields").scrollTop = 0;
    }
  } catch (e) {
    showErrors({ summary: `処理中に問題が起きました（${e.message ?? e}）`, issues: [] });
  }
  clearInterval(tick);
  busy = false;
  $("generate").disabled = false;
  setStatus(next);
  enableSave(isShown());
}

function showResult(d) {
  const i = d.info;
  const rows = [
    ["巻線部の外径", `${i.outer_diameter.toFixed(3)} mm`],
    ["巻線部の高さ", `${i.winding_height.toFixed(3)} mm`],
    ["最終層の巻数", `${fmt(i.last_layer_turns)} 巻`],
    ["軸方向ピッチ", `${i.pitch.toFixed(4)} mm`],
    ["線の全長", `${i.wire_length.toFixed(1)} mm`],
    ["直流抵抗（銅 20 ℃）", `${i.dc_resistance_mohm.toPrecision(4)} mΩ`],
    ["ファイル", `${(d.step_size / 1e6).toFixed(1)} MB`],
  ];
  $("info").replaceChildren(...rows.map(([k, v]) => {
    const div = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = k; dd.textContent = v; div.append(dt, dd);
    return div;
  }));
  $("checks").replaceChildren(...d.checks.map((c) => {
    const li = document.createElement("li");
    li.textContent = `${c.label}：${c.detail}`;
    return li;
  }));
  $("result").hidden = false;
}

$("form").addEventListener("submit", (e) => { e.preventDefault(); generate(); });
for (const b of document.querySelectorAll("[data-view]")) b.addEventListener("click", () => look(b.dataset.view));
for (const id of ["show_insulation", "section"]) $(id).addEventListener("change", applyOptions);
look("iso");
generate();
