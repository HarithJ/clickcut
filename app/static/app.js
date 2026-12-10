// Clickcut — click-to-edit video editor (vanilla JS front end)
const $ = (s) => document.querySelector(s);
const S = {
  project: null, frame: 0, overlay: null, sel: null, tool: "select",
  playing: false, fonts: [], drag: null,
  tracking: {},   // objectId -> {state: queued|tracking|error, progress, message} from the server
  focusSent: undefined,
  client: Math.random().toString(36).slice(2, 10),  // this window, so the server can spot stale tabs
};
const audio = new Audio();

// ------------------------------------------------------------ helpers
async function api(method, url, body, isForm) {
  const opt = { method, headers: {} };
  if (body !== undefined) {
    if (isForm) opt.body = body;
    else { opt.body = JSON.stringify(body); opt.headers["Content-Type"] = "application/json"; }
  }
  const r = await fetch(url, opt);
  if (!r.ok) {
    let msg = r.statusText, data = null;
    try { data = await r.json(); msg = data.detail || msg; } catch {}
    const err = new Error(msg); err.status = r.status; err.data = data;
    throw err;
  }
  return r.json();
}
function toast(msg, info) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast" + (info ? " info" : ""); t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), 4000);
}
const pid = () => S.project.id;
const fps = () => S.project.meta.fps;
const N = () => S.project.meta.frames;
function tc(i) {
  const f = Math.round(fps()); const s = Math.floor(i / fps());
  const p = (n) => String(n).padStart(2, "0");
  return `${p(Math.floor(s / 60))}:${p(s % 60)}:${p(Math.floor(i % f))}`;
}
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "html") e.innerHTML = v;
    else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null) e.append(k.nodeType ? k : document.createTextNode(k));
  return e;
};
const svgEl = (tag, attrs = {}) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
};
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

// ------------------------------------------------------------ welcome
async function showWelcome() {
  $("#welcome").hidden = false; $("#editor").hidden = true; $("#exportBtn").disabled = true;
  $("#projectName").textContent = "";
  const list = await api("GET", "/api/projects");
  const box = $("#recent"); box.innerHTML = "";
  if (!list.length) return;
  box.append(el("h4", {}, "Recent projects"));
  for (const p of list) {
    box.append(el("div", { class: "recent-item", onclick: () => openProject(p.id) },
      el("img", { src: p.thumb, loading: "lazy" }),
      el("div", {}, p.name),
      el("button", { class: "del", title: "Delete project", onclick: async (e) => {
        e.stopPropagation();
        if (!confirm(`Delete "${p.name}" and its tracking data? This can't be undone.`)) return;
        await api("DELETE", `/api/projects/${p.id}`); showWelcome();
      } }, "✕")));
  }
}

async function uploadFile(file) {
  if (!file) return;
  const fd = new FormData(); fd.append("file", file);
  modal("Opening video", "Extracting frames…", 0.3);
  try {
    const p = await api("POST", "/api/projects", fd, true);
    closeModal();
    location.hash = p.id;
    await openProject(p.id, p);
  } catch (e) { closeModal(); toast(e.message); }
}

// ------------------------------------------------------------ editor
async function openProject(id, summary) {
  S.project = summary || await api("GET", `/api/projects/${id}`);
  location.hash = id;
  S.frame = 0; S.sel = null; S.focusSent = undefined; S.tracking = {};
  $("#welcome").hidden = true; $("#editor").hidden = false; $("#exportBtn").disabled = false;
  $("#projectName").textContent = S.project.meta.name;
  $("#scrub").max = N() - 1; $("#dur").textContent = tc(N() - 1);
  audio.src = `/api/projects/${id}/source`;
  if (!S.fonts.length) S.fonts = await api("GET", "/api/fonts");
  await renderModelPicker();
  renderPanel(); renderTracks();
  watchTracking();
  await setFrame(0);
}

function frameUrl(i) { return `/api/projects/${pid()}/frame/${i}?v=${S.project.version}`; }

let overlayReq = 0;
async function setFrame(i, { overlay = true } = {}) {
  i = Math.max(0, Math.min(N() - 1, Math.round(i)));
  S.frame = i;
  $("#scrub").value = i; $("#time").textContent = tc(i);
  const img = $("#frame");
  await new Promise((res) => { img.onload = img.onerror = res; img.src = frameUrl(i); });
  if (overlay) {
    const req = ++overlayReq;
    const ov = await api("GET", `/api/projects/${pid()}/overlay/${i}`);
    if (req === overlayReq && ov.frame === S.frame) { S.overlay = ov; drawOverlay(); }
  }
}
async function refresh(summary) {
  if (summary) S.project = summary;
  renderPanel(); renderTracks();
  watchTracking();
  await setFrame(S.frame);
}

// ------------------------------------------------------------ overlay drawing
function drawOverlay() {
  const svg = $("#overlay"); svg.innerHTML = "";
  if (S.playing || !S.overlay) { updateHint(); return; }
  const W = svg.clientWidth, H = svg.clientHeight;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const objs = Object.fromEntries(S.project.objects.map((o) => [o.id, o]));
  for (const ob of S.overlay.objects) {
    const o = objs[ob.id]; if (!o) continue;
    const sel = S.sel?.kind === "object" && S.sel.id === ob.id;
    for (const c of ob.contours) {
      const d = "M" + c.path.map(([x, y]) => `${(x * W).toFixed(1)},${(y * H).toFixed(1)}`).join("L") + "Z";
      svg.append(svgEl("path", { d, class: "obj-fill", fill: o.color, "fill-opacity": sel ? 0.22 : 0.08,
        stroke: sel ? "#fff" : o.color, "stroke-width": sel ? 1.6 : 1, "stroke-opacity": sel ? 1 : 0.7 }));
      if (sel) for (const [x, y] of c.handles)
        svg.append(svgEl("rect", { x: x * W - 3.5, y: y * H - 3.5, width: 7, height: 7, class: "handle" }));
    }
    if (sel && o.frame === S.frame) for (const [x, y, l] of o.points)
      svg.append(svgEl("circle", { cx: x * W, cy: y * H, r: 5, class: l ? "pt-pos" : "pt-neg" }));
  }
  for (const t of S.overlay.texts) {
    const sel = S.sel?.kind === "text" && S.sel.id === t.id;
    let [x0, y0, x1, y1] = t.bbox;
    if (S.drag && S.drag.id === t.id) { x0 += S.drag.dx; x1 += S.drag.dx; y0 += S.drag.dy; y1 += S.drag.dy; }
    const r = svgEl("rect", { x: x0 * W, y: y0 * H, width: (x1 - x0) * W, height: (y1 - y0) * H,
      class: "text-box" + (sel ? "" : " dim"), "data-text": t.id });
    svg.append(r);
    if (sel) for (const [hx, hy] of [[x0, y0], [x1, y0], [x0, y1], [x1, y1], [(x0 + x1) / 2, y0], [(x0 + x1) / 2, y1], [x0, (y0 + y1) / 2], [x1, (y0 + y1) / 2]])
      svg.append(svgEl("rect", { x: hx * W - 3.5, y: hy * H - 3.5, width: 7, height: 7, class: "handle", "pointer-events": "none" }));
  }
  updateHint();
}

function updateHint() {
  const h = $("#hint");
  if (S.playing) { h.textContent = ""; return; }
  if (S.tool === "text") { h.innerHTML = "Click on the frame to add text. Click on a selected object to pin the text to it."; return; }
  const o = selectedObject();
  if (!S.project.objects.length) h.innerHTML = "Click on anything in the frame to select it.";
  else if (o) h.innerHTML = `<kbd>Shift</kbd>-click adds to the selection · <kbd>Alt</kbd>-click removes · <kbd>⌘</kbd>-click starts a new selection`;
  else h.innerHTML = "Click an object to select it, or click elsewhere to make a new selection.";
}

// ------------------------------------------------------------ stage interaction
function norm(e) {
  const r = $("#overlay").getBoundingClientRect();
  return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
}
function pointInPoly([x, y], poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
function hitObject(p) {
  if (!S.overlay) return null;
  for (const ob of [...S.overlay.objects].reverse())
    if (ob.contours.some((c) => pointInPoly(p, c.path))) return ob.id;
  return null;
}
function hitText(p) {
  if (!S.overlay) return null;
  for (const t of [...S.overlay.texts].reverse()) {
    const [x0, y0, x1, y1] = t.bbox;
    if (p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1) return t.id;
  }
  return null;
}
const selectedObject = () => S.sel?.kind === "object" ? S.project.objects.find((o) => o.id === S.sel.id) : null;

async function busy(text, fn) {
  $("#busyText").textContent = text; $("#busy").hidden = false;
  try { return await fn(); } catch (e) { toast(e.message); } finally { $("#busy").hidden = true; }
}

$("#overlay").addEventListener("pointerdown", async (e) => {
  if (S.playing) togglePlay();
  const p = norm(e);
  if (S.tool === "text") {
    const r = await busy("Adding text…", () => api("POST", `/api/projects/${pid()}/text?client=${S.client}`, { frame: S.frame, x: p[0], y: p[1] }));
    if (r) { S.sel = { kind: "text", id: r.new_layer }; await refresh(r); setTool("select"); $("#textInput")?.select(); }
    return;
  }
  const t = hitText(p);
  if (t && !e.shiftKey && !e.altKey && !e.metaKey && !e.ctrlKey) {
    S.sel = { kind: "text", id: t }; renderPanel(); drawOverlay();
    S.drag = { id: t, start: p, dx: 0, dy: 0, moved: false };
    $("#overlay").setPointerCapture(e.pointerId);
    return;
  }
  const o = selectedObject();
  if (o && (e.shiftKey || e.altKey)) {
    const pts = o.frame === S.frame ? [...o.points] : [];
    pts.push([p[0], p[1], e.altKey ? 0 : 1]);
    const r = await busy("Refining selection…", () => api("PUT", `/api/projects/${pid()}/objects/${o.id}`, { frame: S.frame, points: pts }));
    if (r) refresh(r);
    return;
  }
  const hit = !(e.metaKey || e.ctrlKey) && hitObject(p);
  if (hit) { S.sel = { kind: "object", id: hit }; renderPanel(); drawOverlay(); return; }
  const r = await busy("Selecting…", () => api("POST", `/api/projects/${pid()}/objects`, { frame: S.frame, points: [[p[0], p[1], 1]] }));
  if (r) { S.sel = { kind: "object", id: r.selected }; refresh(r); }
});
$("#overlay").addEventListener("pointermove", (e) => {
  if (!S.drag) return;
  const p = norm(e);
  S.drag.dx = p[0] - S.drag.start[0]; S.drag.dy = p[1] - S.drag.start[1];
  if (Math.abs(S.drag.dx) + Math.abs(S.drag.dy) > 0.003) S.drag.moved = true;
  drawOverlay();
});
$("#overlay").addEventListener("pointerup", async () => {
  const d = S.drag; S.drag = null;
  if (!d || !d.moved) { drawOverlay(); return; }
  const t = S.overlay.texts.find((t) => t.id === d.id);
  const cx = (t.bbox[0] + t.bbox[2]) / 2 + d.dx, cy = (t.bbox[1] + t.bbox[3]) / 2 + d.dy;
  const before = layers().find((L) => L.id === d.id)?.object || null;
  const r = await api("POST", `/api/projects/${pid()}/layers/${d.id}/place?client=${S.client}`, { frame: S.frame, x: cx, y: cy, repin: true });
  const after = r.layers.find((L) => L.id === d.id)?.object || null;
  const name = (id) => r.objects.find((o) => o.id === id)?.name;
  if (after !== before) {
    const o = r.objects.find((o) => o.id === after);
    toast(o ? `Pinned to ${o.name}${o.tracked ? "" : " (not tracked yet, so it only shows on this frame)"}` : "Unpinned: the text now stays in place", true);
  } else if (after && !r.dropped_on) {
    const elsewhere = r.objects.filter((o) => o.id !== after && !o.tracked).map((o) => o.name);
    toast(`Still pinned to ${name(after)}: no other selection is under the text on this frame.` +
      (elsewhere.length ? " Track the object you want first, then drop the text on it." : ""), true);
  }
  refresh(r);
});

function setTool(t) {
  S.tool = t;
  document.querySelectorAll(".tool").forEach((b) => b.classList.toggle("active", b.dataset.tool === t));
  $("#stage").classList.toggle("text-tool", t === "text");
  updateHint();
}
document.querySelectorAll(".tool").forEach((b) => b.addEventListener("click", () => setTool(b.dataset.tool)));

// ------------------------------------------------------------ layers
const layers = () => S.project.layers;
const findLayer = (type, oid) => layers().find((L) => L.type === type && L.object === oid);
const pushLayers = debounce(async () => {
  try {
    refresh(await api("PUT", `/api/projects/${pid()}/layers?base=${S.project.layers_version ?? 0}&client=${S.client}`, layers()));
  } catch (e) {
    if (e.status === 409 && e.data?.project) { toast(e.message, true); refresh(e.data.project); }
    else toast(e.message);
  }
}, 180);
function setLayers(next) { S.project.layers = next; pushLayers(); }
function patchLayer(id, patch) { setLayers(layers().map((L) => (L.id === id ? { ...L, ...patch } : L))); }
const newId = () => Math.random().toString(16).slice(2, 8);

// ------------------------------------------------------------ panel
function colorField(value, onChange) {
  const picker = el("input", { type: "color", value });
  const text = el("input", { type: "text", class: "field", value: value.toUpperCase(), maxlength: 7, spellcheck: "false" });
  picker.addEventListener("input", () => { text.value = picker.value.toUpperCase(); onChange(picker.value); });
  text.addEventListener("change", () => {
    let v = text.value.trim(); if (!v.startsWith("#")) v = "#" + v;
    if (/^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(v)) {
      if (v.length === 4) v = "#" + [...v.slice(1)].map((c) => c + c).join("");
      picker.value = v; text.value = v.toUpperCase(); onChange(v);
    } else { text.value = picker.value.toUpperCase(); toast("Use a HEX colour like #F5B700"); }
  });
  return el("div", { class: "color" }, picker, text);
}
function slider(label, value, min, max, step, onChange, fmt = (v) => v) {
  const val = el("span", { class: "val" }, fmt(value));
  const inp = el("input", { type: "range", min, max, step, value });
  inp.addEventListener("input", () => { val.textContent = fmt(+inp.value); onChange(+inp.value); });
  return el("div", { class: "row" }, el("label", {}, label), inp, val);
}

function renderPanel() {
  const panel = $("#panel"); panel.innerHTML = "";
  const objs = S.project.objects;
  // objects list
  const list = el("div", { class: "obj-list" });
  // selections nobody edited are tucked away so the list shows what matters
  const edited = (o) => layers().some((L) => L.object === o.id);
  const unused = objs.filter((o) => !edited(o) && S.sel?.id !== o.id);
  const objRow = (o) => el("div", { class: "obj-item" + (S.sel?.id === o.id ? " sel" : ""), onclick: () => { S.sel = { kind: "object", id: o.id }; renderPanel(); drawOverlay(); } },
    el("span", { class: "dot", style: `background:${o.color}` }),
    el("span", { class: "name" }, o.name),
    el("span", { class: "badge" + (o.tracked ? " ok" : ""), "data-track-badge": o.id }, trackBadge(o)));
  for (const o of objs.filter((o) => !unused.includes(o))) list.append(objRow(o));
  for (const L of layers().filter((L) => L.type === "text")) {
    list.append(el("div", { class: "obj-item" + (S.sel?.id === L.id ? " sel" : ""), onclick: () => { S.sel = { kind: "text", id: L.id }; renderPanel(); drawOverlay(); } },
      el("span", { class: "dot", style: `background:${L.color};outline:1px solid #555` }),
      el("span", { class: "name" }, `T  ${L.text.split("\n")[0] || "Text"}`),
      el("span", { class: "badge" }, L.object ? "Pinned" : "")));
  }
  if (unused.length) {
    const box = el("details", { class: "unused", ...(S.showUnused ? { open: "" } : {}) },
      el("summary", {}, `${unused.length} unused selection${unused.length > 1 ? "s" : ""}`,
        el("button", { class: "icon-btn", title: "Delete selections that have no edits", onclick: async (e) => {
          e.preventDefault(); e.stopPropagation();
          let r; for (const o of unused) r = await api("DELETE", `/api/projects/${pid()}/objects/${o.id}`);
          toast(`Cleared ${unused.length} unused selection${unused.length > 1 ? "s" : ""}`, true); refresh(r);
        } }, "Clear")),
      ...unused.map(objRow));
    box.addEventListener("toggle", () => (S.showUnused = box.open));
    list.append(box);
  }
  panel.append(el("div", { class: "sec" }, el("h3", {}, "Layers"),
    objs.length || layers().length ? list : el("p", { class: "muted", style: "margin:0" }, "Nothing selected yet. Click on the video to select an object.")));
  syncFocus();

  if (S.sel?.kind === "object") panel.append(...objectInspector(selectedObject()));
  else if (S.sel?.kind === "text") panel.append(...textInspector(layers().find((L) => L.id === S.sel.id)));
  else panel.append(el("div", { class: "empty-panel" }, el("b", {}, "How it works"),
    el("p", {}, "1. Click an object in the frame (a shirt, a person, a sign). It follows the object through the video by itself."),
    el("p", {}, "2. Recolor it, remove or swap the background behind it, or pin text to it."),
    el("p", {}, "3. Export as MP4, or as a transparent MOV.")));
}

function objectInspector(o) {
  if (!o) { S.sel = null; return []; }
  const out = [];
  const ts = S.tracking[o.id];
  const name = el("input", { class: "field", value: o.name });
  name.addEventListener("change", async () => refresh(await api("PATCH", `/api/projects/${pid()}/objects/${o.id}`, { name: name.value })));
  const trackBox = el("div", { class: "track-box" });
  if (ts?.state === "error") {
    trackBox.append(el("p", {}, "Couldn't follow it through the video: " + ts.message),
      el("button", { class: "btn primary block", onclick: () => retrack(o.id) }, "Try again"));
  } else if (ts) {
    trackBox.append(el("p", { "data-track-msg": o.id }, trackMessage(ts)),
      el("div", { class: "bar" }, el("div", { "data-track-bar": o.id, style: `width:${(ts.progress || 0) * 100}%` })));
  } else if (o.tracked) {
    trackBox.append(el("p", {}, "Follows it through the whole clip. Scrub to check; if it slips on a frame, fix the selection there and it re-tracks by itself."),
      el("button", { class: "btn block", onclick: () => retrack(o.id) }, "Track again"));
  } else {
    trackBox.append(el("p", {}, "Will follow it through the video as soon as you edit it."));
  }
  // one click is ambiguous (shirt or whole person?): let the user pick SAM's smaller/larger option
  let size = null;
  if (o.points.length === 1) {
    size = el("div", { class: "seg", style: "margin-top:10px" });
    [["Small", 0], ["Medium", 1], ["Large", 2]].forEach(([label, k]) => size.append(el("button", {
      class: o.level === k ? "on" : "",
      onclick: () => setLevel(o, k),
    }, label)));
  }
  out.push(el("div", { class: "sec" }, el("h3", {}, "Selection", el("button", { class: "icon-btn", title: "Delete selection", onclick: async () => {
    S.sel = null; refresh(await api("DELETE", `/api/projects/${pid()}/objects/${o.id}`));
  } }, "Delete")), name,
  ...(size ? [el("p", { class: "muted small", style: "margin:10px 0 0" }, "Selection size  ·  [ and ] keys"), size] : []),
  el("div", { style: "height:10px" }), trackBox));

  // recolor
  const rc = findLayer("recolor", o.id);
  const rcBody = el("div", {});
  if (rc) {
    rcBody.append(
      el("div", { class: "row" }, el("label", {}, "Color"), colorField(rc.color, (v) => patchLayer(rc.id, { color: v }))),
      slider("Strength", rc.strength ?? 1, 0, 1, 0.05, (v) => patchLayer(rc.id, { strength: v }), (v) => Math.round(v * 100) + "%"),
      slider("Shading", rc.shading ?? 1, 0, 2, 0.05, (v) => patchLayer(rc.id, { shading: v }), (v) => v.toFixed(2)),
      slider("Catch nearby colour", rc.reach ?? 0.05, 0, 0.08, 0.005, (v) => patchLayer(rc.id, { reach: v }), (v) => (v ? Math.round(v / 0.08 * 100) + "%" : "Off")),
      el("p", { class: "muted small", style: "margin:-2px 0 8px" }, "Also recolors bits of the same colour just outside the selection, like a shirt showing between strands of hair."),
      el("button", { class: "btn danger", onclick: () => setLayers(layers().filter((L) => L.id !== rc.id)) }, "Remove recolor"));
  } else {
    rcBody.append(el("button", { class: "btn block", onclick: () => setLayers([...layers(), { id: newId(), type: "recolor", object: o.id, color: "#F5B700", strength: 1, shading: 1, reach: 0.05 }]) }, "Recolor this object"));
  }
  out.push(el("div", { class: "sec" }, el("h3", {}, "Recolor"), rcBody));

  // background
  const bg = layers().find((L) => L.type === "background");
  const mine = bg && bg.object === o.id;
  const mode = mine ? bg.mode : "keep";
  const seg = el("div", { class: "seg" });
  for (const [m, label] of [["keep", "Keep"], ["remove", "Remove"], ["color", "Color"], ["blur", "Blur"], ["image", "Image"]]) {
    seg.append(el("button", { class: mode === m ? "on" : "", onclick: () => {
      const rest = layers().filter((L) => L.type !== "background");
      if (m === "keep") return setLayers(rest);
      const base = mine ? bg : { id: newId(), type: "background", object: o.id, color: "#00B140", amount: 0.02 };
      if (m === "image" && !base.image) return pickBgImage(base, rest);
      setLayers([...rest, { ...base, object: o.id, mode: m }]);
    } }, label));
  }
  const bgBody = el("div", {}, el("p", { class: "muted small", style: "margin:0 0 8px" }, "Keeps this object and changes everything behind it."), seg);
  if (mine && bg.mode === "color") bgBody.append(el("div", { class: "row" }, el("label", {}, "Color"), colorField(bg.color, (v) => patchLayer(bg.id, { color: v }))));
  if (mine && bg.mode === "blur") bgBody.append(slider("Amount", bg.amount ?? 0.02, 0.005, 0.06, 0.005, (v) => patchLayer(bg.id, { amount: v }), (v) => Math.round(v * 1000)));
  if (mine && bg.mode === "image") bgBody.append(el("button", { class: "btn block", style: "margin-top:8px", onclick: () => pickBgImage(bg, layers().filter((L) => L.type !== "background")) }, "Change image"));
  if (mine && bg.mode === "remove") bgBody.append(el("p", { class: "muted small" }, "Shown as a checkerboard. Export as Transparent MOV to keep the transparency."));
  if (bg && !mine) bgBody.append(el("p", { class: "muted small" }, `The background is currently set from "${S.project.objects.find((x) => x.id === bg.object)?.name || "another object"}". Picking a mode here moves it to this object.`));
  out.push(el("div", { class: "sec" }, el("h3", {}, "Background"), bgBody));

  out.push(el("div", { class: "sec" }, el("h3", {}, "Text"),
    el("button", { class: "btn block", onclick: async () => {
      const ob = S.overlay.objects.find((x) => x.id === o.id);
      if (!ob) return toast("This object isn't visible on this frame");
      const [x0, y0, x1, y1] = ob.bbox;
      const r = await api("POST", `/api/projects/${pid()}/text?client=${S.client}`, { frame: S.frame, x: (x0 + x1) / 2, y: (y0 + y1) / 2 });
      S.sel = { kind: "text", id: r.new_layer }; await refresh(r); $("#textInput")?.select();
    } }, "Pin text to this object")));
  return out;
}

function pickBgImage(base, rest) {
  const inp = el("input", { type: "file", accept: "image/*" });
  inp.addEventListener("change", async () => {
    const fd = new FormData(); fd.append("file", inp.files[0]);
    try {
      const r = await api("POST", `/api/projects/${pid()}/assets`, fd, true);
      setLayers([...rest, { ...base, mode: "image", image: r.path }]);
    } catch (e) { toast(e.message); }
  });
  inp.click();
}

function textInspector(L) {
  if (!L) { S.sel = null; return []; }
  const txt = el("textarea", { class: "field", id: "textInput" }, L.text);
  txt.addEventListener("input", () => patchLayer(L.id, { text: txt.value }));
  const font = el("select", { class: "field" });
  for (const f of S.fonts) font.append(el("option", { value: f.path, selected: f.path === L.font }, f.name));
  font.addEventListener("change", () => patchLayer(L.id, { font: font.value }));
  const anchor = el("select", { class: "field" }, el("option", { value: "" }, "Nothing (stays in place)"));
  for (const o of S.project.objects) anchor.append(el("option", { value: o.id, selected: o.id === L.object }, o.name + (o.tracked ? "" : " (not tracked)")));
  anchor.addEventListener("change", async () => {
    const t = S.overlay.texts.find((t) => t.id === L.id);
    S.project.layers = layers().map((x) => (x.id === L.id ? { ...x, object: anchor.value || null } : x));
    await api("PUT", `/api/projects/${pid()}/layers`, layers());
    const [x0, y0, x1, y1] = t ? t.bbox : [0.4, 0.4, 0.6, 0.6];
    refresh(await api("POST", `/api/projects/${pid()}/layers/${L.id}/place?client=${S.client}`, { frame: S.frame, x: (x0 + x1) / 2, y: (y0 + y1) / 2 }));
  });
  const follow = el("input", { type: "checkbox", checked: L.follow_scale });
  follow.addEventListener("change", () => patchLayer(L.id, { follow_scale: follow.checked }));
  return [el("div", { class: "sec" }, el("h3", {}, "Text", el("button", { class: "icon-btn", onclick: () => { S.sel = null; setLayers(layers().filter((x) => x.id !== L.id)); } }, "Delete")),
    txt,
    el("div", { class: "row" }, el("label", {}, "Font"), font),
    slider("Size", L.size, 0.02, 0.3, 0.005, (v) => patchLayer(L.id, { size: v }), (v) => Math.round(v * 1000)),
    el("div", { class: "row" }, el("label", {}, "Color"), colorField(L.color, (v) => patchLayer(L.id, { color: v }))),
    el("div", { class: "row" }, el("label", {}, "Outline"), colorField(L.outline, (v) => patchLayer(L.id, { outline: v }))),
    slider("Thickness", L.outline_width || 0, 0, 0.15, 0.01, (v) => patchLayer(L.id, { outline_width: v }), (v) => Math.round(v * 100)),
    slider("Opacity", L.opacity ?? 1, 0, 1, 0.05, (v) => patchLayer(L.id, { opacity: v }), (v) => Math.round(v * 100) + "%")),
  el("div", { class: "sec" }, el("h3", {}, "Pinned to"), anchor,
    el("label", { class: "check", style: "margin-top:10px" }, follow, "Grow, shrink and turn with the object"),
    el("p", { class: "muted small" }, "The text sticks to the spot you put it on the object, like it's painted on, and hides when the object is gone. Drag the text box to change the spot."))];
}

async function setLevel(o, k) {
  if (k < 0 || k > 2 || k === o.level) return;
  if (S.frame !== o.frame) await setFrame(o.frame);
  const r = await busy("Changing selection…", () => api("PUT", `/api/projects/${pid()}/objects/${o.id}`, { frame: o.frame, points: o.points, level: k }));
  if (r) refresh(r);
}

function renderTracks() {
  const box = $("#tracks"); box.innerHTML = "";
  for (const o of S.project.objects) {
    const t = el("div", { class: "trk", title: o.name });
    for (const c of o.coverage) t.append(el("i", { style: c === "1" ? `background:${o.color}` : "" }));
    box.append(t);
  }
}

// ------------------------------------------------------------ model picker
async function renderModelPicker() {
  S.models = await api("GET", "/api/models");
  const sel = $("#modelSelect"); sel.innerHTML = "";
  for (const m of S.models)
    sel.append(el("option", { value: m.key, selected: m.key === S.project.model, ...(m.unavailable ? { disabled: "" } : {}) },
      m.unavailable ? `${m.label} — ${m.unavailable}` : `${m.label} — ${m.hint}${m.downloaded ? "" : ` (downloads ${m.mb} MB first)`}`));
  $("#modelPick").hidden = false;
}
$("#modelSelect").addEventListener("change", async (e) => {
  const key = e.target.value, m = S.models.find((x) => x.key === key);
  const r = await busy(`Switching to ${m.label}…`, () => api("PUT", `/api/projects/${pid()}/model`, { model: key }));
  if (r) {
    toast(`${m.label} is now selecting and tracking. Your edited selections are being re-done with it.`, true);
    await refresh(r); renderModelPicker();
  } else e.target.value = S.project.model;
});

// ------------------------------------------------------------ tracking (runs by itself on the server)
function trackMessage(ts) {
  if (ts.state === "queued") return "Getting ready to follow it through the video…";
  return `Following it through the video… ${Math.round((ts.progress || 0) * 100)}%`;
}
function trackBadge(o) {
  const ts = S.tracking[o.id];
  if (ts?.state === "error") return "Failed";
  if (ts?.state === "tracking") return `${Math.round((ts.progress || 0) * 100)}%`;
  if (ts?.state === "queued") return "Queued";
  return o.tracked ? "Tracked" : "1 frame";
}
// tell the server which selection is open: it starts tracking that one straight away
// and stops working on selections the user walked away from
function syncFocus() {
  if (!S.project) return;
  const f = S.sel?.kind === "object" ? S.sel.id : null;
  if (f === S.focusSent) return;
  S.focusSent = f;
  api("PUT", `/api/projects/${pid()}/focus`, { object: f }).then((r) => { applyTracking(r.tracking); watchTracking(); }).catch(() => {});
}
function applyTracking(next) {
  const before = S.tracking; S.tracking = next || {};
  let finished = false;
  for (const [oid, ts] of Object.entries(before))
    if (!S.tracking[oid] && (ts.state === "tracking" || ts.state === "queued")) finished = true;
  for (const [oid, ts] of Object.entries(S.tracking)) {
    if (ts.state === "error" && before[oid]?.state !== "error") { toast("Couldn't track it: " + ts.message); renderPanel(); }
    if (!before[oid] || before[oid].state !== ts.state) { renderPanel(); }
    // live progress without rebuilding the panel (keeps it clickable)
    const q = (k) => document.querySelector(`[data-track-${k}="${oid}"]`);
    const o = S.project.objects.find((x) => x.id === oid);
    if (q("badge") && o) q("badge").textContent = trackBadge(o);
    if (q("msg")) q("msg").textContent = trackMessage(ts);
    if (q("bar")) q("bar").style.width = `${(ts.progress || 0) * 100}%`;
  }
  return finished;
}
let watching = false;
async function watchTracking() {
  if (watching || !S.project) return;
  watching = true;
  try {
    const id = pid();
    for (let idle = 0; idle < 4 && S.project && pid() === id; ) {
      const finished = applyTracking(await api("GET", `/api/projects/${id}/tracking`));
      if (finished) refresh(await api("GET", `/api/projects/${id}`));
      const active = Object.values(S.tracking).some((t) => t.state !== "error");
      idle = active ? 0 : idle + 1;  // keep watching a moment after it goes quiet (queued work starts after a pause)
      await new Promise((r) => setTimeout(r, active ? 700 : 900));
    }
  } catch {} finally { watching = false; }
}
async function retrack(oid) {
  try { refresh(await api("POST", `/api/projects/${pid()}/objects/${oid}/track`)); }
  catch (e) { toast(e.message); }
}

// ------------------------------------------------------------ playback
async function togglePlay() {
  S.playing = !S.playing;
  $("#playIcon").innerHTML = S.playing ? '<path d="M6 4h4v16H6zM14 4h4v16h-4z"/>' : '<path d="M7 4l13 8-13 8z"/>';
  if (!S.playing) { audio.pause(); setFrame(S.frame); return; }
  if (S.frame >= N() - 1) S.frame = 0;
  drawOverlay();
  const startFrame = S.frame, t0 = performance.now();
  audio.currentTime = startFrame / fps(); audio.play().catch(() => {});
  const img = $("#frame");
  while (S.playing) {
    const target = startFrame + Math.floor(((performance.now() - t0) / 1000) * fps());
    if (target >= N()) { togglePlay(); break; }
    await new Promise((res) => { const im = new Image(); im.onload = im.onerror = () => { if (S.playing) img.src = im.src; res(); }; im.src = frameUrl(target); });
    S.frame = target; $("#scrub").value = target; $("#time").textContent = tc(target);
  }
}
$("#playBtn").addEventListener("click", togglePlay);
const scrubTo = debounce((i) => setFrame(i), 60);
$("#scrub").addEventListener("input", (e) => {
  if (S.playing) togglePlay();
  S.frame = +e.target.value; $("#time").textContent = tc(S.frame);
  $("#frame").src = frameUrl(S.frame); scrubTo(S.frame);
});

document.addEventListener("keydown", (e) => {
  if (!S.project || $("#editor").hidden) return;
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.key === "ArrowRight") setFrame(S.frame + (e.shiftKey ? 10 : 1));
  else if (e.key === "ArrowLeft") setFrame(S.frame - (e.shiftKey ? 10 : 1));
  else if (e.key === "v" || e.key === "V") setTool("select");
  else if (e.key === "t" || e.key === "T") setTool("text");
  else if (e.key === "Escape") { S.sel = null; renderPanel(); drawOverlay(); }
  else if (e.key === "[" || e.key === "]") {
    const o = selectedObject();
    if (o && o.points.length === 1) setLevel(o, (o.level ?? 2) + (e.key === "]" ? 1 : -1));
  }
});
window.addEventListener("resize", () => drawOverlay());

// ------------------------------------------------------------ export
function modal(title, msg, progress, actions = []) {
  $("#modal").hidden = false; $("#modalTitle").textContent = title; $("#modalMsg").textContent = msg || "";
  $("#modalBar").style.width = `${(progress || 0) * 100}%`;
  $("#modalActions").replaceChildren(...actions);
}
function closeModal() { $("#modal").hidden = true; }
$("#exportBtn").addEventListener("click", (e) => { e.stopPropagation(); $("#exportMenu").hidden = !$("#exportMenu").hidden; });
document.addEventListener("click", () => ($("#exportMenu").hidden = true));
document.querySelectorAll("#exportMenu button").forEach((b) => b.addEventListener("click", async () => {
  $("#exportMenu").hidden = true;
  if (S.playing) togglePlay();
  try {
    const { job } = await api("POST", `/api/projects/${pid()}/export?fmt=${b.dataset.fmt}`);
    modal("Exporting", "Starting…", 0);
    const tick = async () => {
      const j = await api("GET", `/api/jobs/${job}`);
      if (j.status === "running") { modal("Exporting", j.message, j.progress); setTimeout(tick, 600); }
      else if (j.status === "error") modal("Export failed", j.message, 0, [el("button", { class: "btn", onclick: closeModal }, "Close")]);
      else modal("Export ready", j.result.name, 1, [
        el("button", { class: "btn", onclick: closeModal }, "Close"),
        el("a", { class: "btn primary", href: j.result.file, download: j.result.name, onclick: () => setTimeout(closeModal, 300) }, "Download")]);
    };
    tick();
  } catch (e) { toast(e.message); }
}));

// ------------------------------------------------------------ boot
for (const id of ["#fileInput", "#fileInput2"]) $(id).addEventListener("change", (e) => { uploadFile(e.target.files[0]); e.target.value = ""; });
const drop = $("#drop");
document.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
document.addEventListener("dragleave", (e) => { if (!e.relatedTarget) drop.classList.remove("over"); });
document.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); uploadFile(e.dataTransfer.files[0]); });
$(".brand").style.cursor = "pointer";
$(".brand").addEventListener("click", () => { if (S.playing) togglePlay(); location.hash = ""; S.project = null; $("#modelPick").hidden = true; showWelcome(); });

(async () => {
  const id = location.hash.slice(1);
  if (id) { try { await openProject(id); return; } catch { location.hash = ""; } }
  showWelcome();
})();
