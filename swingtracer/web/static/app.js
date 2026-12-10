"use strict";
// swingtracer app: plain JS, no build step. Two pages, picked by the URL hash:
//   #/            the library (your clips, the current focus and its trend)
//   #/clip/NAME   one clip: scrub frames, click picks, choose options, render

const $ = (sel, el = document) => el.querySelector(sel);
const app = $("#app");
const state = { options: null, settings: {}, page: null };

// ------------------------------------------------------------------ helpers

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "html") el.innerHTML = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : String(kid));
  return el;
}

async function api(path, opts = {}) {
  const init = { ...opts, headers: { "x-swingtracer": "1", ...(opts.headers || {}) } };
  if (opts.json !== undefined) {
    init.body = JSON.stringify(opts.json);
    init.headers["content-type"] = "application/json";
  }
  const r = await fetch(path, init);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) { /* not json */ }
    throw new Error(msg);
  }
  return r.json();
}

let toastTimer;
function toast(msg, bad = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "show" + (bad ? " bad" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.className = ""), bad ? 6000 : 2500);
}

const enc = encodeURIComponent;
const fmtDate = (iso) => iso ? new Date(iso).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : "";
const viewName = (v) => v === "faceon" ? "face-on" : v === "dtl" ? "down the line" : "view unknown";
const viewBadge = (v) => h("span", { class: `badge ${v || ""}` }, viewName(v));

// Follow a job's events (log lines, progress, status) until it finishes.
function follow(jobId, { onLog, onProgress, onDone }) {
  const es = new EventSource(`/api/jobs/${enc(jobId)}/events`);
  es.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.type === "log") onLog && onLog(ev.msg);
    else if (ev.type === "progress") onProgress && onProgress(ev.stage, ev.frac);
    else if (ev.type === "status" && (ev.status === "done" || ev.status === "error")) {
      es.close();
      onDone && onDone(ev);
    }
  };
  es.onerror = () => {  // the server closes the stream when the job is over
    if (es.readyState === EventSource.CLOSED) return;
  };
  return es;
}

// ------------------------------------------------------------------ header: height + upload

async function loadSettings() {
  const s = await api("/api/settings");
  state.settings = s.values || {};
  $("#height").value = state.settings.height_cm ? Math.round(state.settings.height_cm) : "";
}

$("#height-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const s = await api("/api/settings", { method: "PUT", json: { height_cm: $("#height").value } });
    state.settings = s.values;
    toast(`Saved: ${Math.round(s.values.height_cm)} cm (${s.path})`);
  } catch (err) { toast(err.message, true); }
});

async function upload(files) {
  for (const f of files) {
    const fd = new FormData();
    fd.append("file", f);
    toast(`Adding ${f.name} ...`);
    try {
      const c = await api("/api/clips", { method: "POST", body: fd });
      toast(`Added ${c.name}`);
    } catch (err) { toast(`${f.name}: ${err.message}`, true); }
  }
  route();
}
$("#upload").addEventListener("change", (e) => upload([...e.target.files]));

// ------------------------------------------------------------------ library page

function sparkline(values, w = 260, hgt = 44) {
  if (values.length < 2) return null;
  const lo = Math.min(...values, 0), hi = Math.max(...values, 0);
  const span = hi - lo || 1;
  const X = (i) => 4 + (i * (w - 8)) / (values.length - 1);
  const Y = (v) => 4 + ((hi - v) * (hgt - 8)) / span;
  const pts = values.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ");
  const last = values.length - 1;
  return h("svg", { class: "spark", width: w, height: hgt, viewBox: `0 0 ${w} ${hgt}`, role: "img",
                    "aria-label": `trend: ${values.map((v) => v.toFixed(1)).join(", ")}` },
    h("line", { x1: 0, x2: w, y1: Y(0), y2: Y(0), stroke: "#2a303b", "stroke-dasharray": "3 3" }),
    h("polyline", { points: pts, fill: "none", stroke: "#ffbe46", "stroke-width": 2, "stroke-linejoin": "round" }),
    h("circle", { cx: X(last), cy: Y(values[last]), r: 3.5, fill: "#ffbe46" }));
}

function focusPanels(hist) {
  const out = [];
  for (const view of ["faceon", "dtl"]) {
    const entries = hist.entries.filter((e) => e.view === view).sort((a, b) => a.date.localeCompare(b.date));
    if (!entries.length) continue;
    const last = entries[entries.length - 1];
    const rule = hist.rules[last.focus];
    const vals = rule && rule.key ? entries.filter((e) => rule.key in (e.metrics || {})).map((e) => e.metrics[rule.key]) : [];
    out.push(h("div", { class: "panel focus" },
      h("div", { class: "kicker" }, `Working on · ${viewName(view)}`),
      h("div", { class: "title" }, rule ? rule.title : "Nothing stands out: keep going"),
      h("div", { class: "sub" }, `From ${last.clip} (${fmtDate(last.date)})`,
        vals.length > 1 ? ` · ${rule.key.replace(/_/g, " ")}: ${vals.map((v) => v.toFixed(1)).join(" → ")}` : ""),
      sparkline(vals)));
  }
  return out;
}

async function libraryPage() {
  const [lib, hist] = await Promise.all([api("/api/library"), api("/api/history")]);
  $("#folder").textContent = lib.folder;
  const drop = h("div", { class: "drop" }, "Drop swing videos here to add them to this folder, or use ",
    h("b", {}, "Add clips"), ".");
  for (const ev of ["dragenter", "dragover"]) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); });
  for (const ev of ["dragleave", "drop"]) drop.addEventListener(ev, () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); upload([...e.dataTransfer.files]); });

  const cards = lib.clips.map((c) => h("a", { class: "card", href: `#/clip/${enc(c.name)}` },
    h("div", { class: "thumb", style: `background-image:url('/api/clips/${enc(c.name)}/thumb.jpg')` }),
    h("div", { class: "body" },
      h("div", { class: "name", title: c.name }, c.name),
      h("div", { class: "row" }, h("span", { class: "sub" }, fmtDate(c.date)), viewBadge(c.view),
        c.busy ? h("span", { class: "badge busy" }, "working") : null),
      c.tip ? h("div", { class: "tip" }, c.tip.title) : h("div", { class: "sub" }, "Not analysed yet"),
      c.outputs ? h("div", { class: "sub" }, `${c.outputs} output${c.outputs > 1 ? "s" : ""}`) : null)));

  app.replaceChildren(
    h("div", { class: "focus-row" }, focusPanels(hist)),
    drop,
    lib.clips.length ? h("div", { class: "grid" }, cards)
      : h("p", { class: "sub" }, `No videos in ${lib.folder} yet.`));
}

// ------------------------------------------------------------------ clip page

class Viewer {
  // Frame scrubber on a canvas, with picks drawn on top. Coordinates are fractions of the frame.
  constructor(clip, onChange) {
    this.clip = clip;
    this.n = clip.info.frames;
    this.fps = clip.info.fps;
    this.i = 0;
    this.tool = "view";  // view | ball | flight | club
    this.onChange = onChange;
    this.cache = new Map();
    this.tracer = { tee: null, impact: null, points: [], flight: [], saved: false };
    this.club = null;  // {track, overrides}
    this.overrides = null;  // edited copy of club overrides; null until the club tool is used
    this.impact = null;  // manual impact frame (--impact-frame)
    this.top = null;  // manual top frame (--top-frame)
    const t = clip.tracer;
    if (t) {
      this.tracer = { tee: t.tee, impact: t.impact_frame, points: t.points || [], flight: t.tracked || [], saved: true };
    }
    this.canvas = h("canvas", { width: 16, height: 9, "aria-label": "video frame; click to place points with the selected tool" });
    this.loading = h("div", { class: "loading" });
    this.canvas.addEventListener("click", (e) => this.click(e));
    this.range = h("input", { type: "range", min: 0, max: Math.max(0, this.n - 1), value: 0, "aria-label": "frame" });
    this.range.addEventListener("input", () => this.go(+this.range.value));
    this.label = h("span", { class: "frameno" });
    this.el = h("div", {},
      h("div", { class: "stage" }, this.canvas, this.loading),
      h("div", { class: "scrub" },
        h("button", { class: "ghost", title: "Previous frame (←, Shift for 10)", onclick: () => this.go(this.i - 1) }, "◀"),
        this.range,
        h("button", { class: "ghost", title: "Next frame (→, Shift for 10)", onclick: () => this.go(this.i + 1) }, "▶"),
        this.label));
    this.keys = (e) => {
      if (e.target.matches("input[type=number], input[type=text], select")) return;
      const step = e.shiftKey ? 10 : 1;
      if (e.key === "ArrowLeft") { this.go(this.i - step); e.preventDefault(); }
      if (e.key === "ArrowRight") { this.go(this.i + step); e.preventDefault(); }
    };
    document.addEventListener("keydown", this.keys);
    this.poll();
  }

  destroy() { document.removeEventListener("keydown", this.keys); clearTimeout(this.pollTimer); }

  async poll() {
    try {
      const s = await api(`/api/clips/${enc(this.clip.name)}/frames`);
      if (s.error) { this.loading.textContent = `Couldn't decode frames: ${s.error}`; return; }
      this.loading.textContent = s.done ? "" : `Preparing frames for scrubbing: ${s.count} / ${s.total}`;
      if (s.done && s.count !== this.n) { this.n = s.count; this.range.max = s.count - 1; }
      if (!s.done) this.pollTimer = setTimeout(() => this.poll(), 700);
    } catch (_) { this.pollTimer = setTimeout(() => this.poll(), 2000); }
    if (!this.img) this.go(this.tracer.impact ?? Math.round(this.n * 0.4));
  }

  image(i) {
    if (!this.cache.has(i)) {
      const img = new Image();
      img.src = `/api/clips/${enc(this.clip.name)}/frames/${i}.jpg`;
      this.cache.set(i, img);
      if (this.cache.size > 400) this.cache.delete(this.cache.keys().next().value);
    }
    return this.cache.get(i);
  }

  go(i) {
    i = Math.max(0, Math.min(this.n - 1, Math.round(i)));
    this.i = i;
    this.range.value = i;
    const img = this.image(i);
    const draw = () => { if (this.i === i) { this.img = img; this.draw(); } };
    if (img.complete && img.naturalWidth) draw(); else img.onload = draw;
    for (const j of [i + 1, i + 2, i - 1]) if (j >= 0 && j < this.n) this.image(j);  // preload neighbours
    this.label.textContent = `frame ${i} / ${this.n - 1} · ${(i / this.fps).toFixed(2)} s`;
    this.onChange && this.onChange();
  }

  draw() {
    const img = this.img;
    if (!img) return;
    const c = this.canvas, ctx = c.getContext("2d");
    if (c.width !== img.naturalWidth || c.height !== img.naturalHeight) {
      c.width = img.naturalWidth; c.height = img.naturalHeight;
    }
    ctx.drawImage(img, 0, 0);
    // s: canvas px per screen px, so marks keep the same on-screen size on any clip
    const W = c.width, H = c.height, s = Math.max(0.5, W / (c.clientWidth || W));
    const P = (p) => [p[0] * W, p[1] * H];
    ctx.lineWidth = 2 * s;
    // tracer picks
    const t = this.tracer;
    if (this.tool === "ball" || this.tool === "flight" || t.points.length) {
      if (t.tee) {
        const [x, y] = P(t.tee);
        ctx.strokeStyle = "#5ac8ff"; ctx.beginPath(); ctx.arc(x, y, 9 * s, 0, 7); ctx.stroke();
      }
      ctx.fillStyle = "#5adc82";
      for (const [f, fx, fy] of t.flight) {
        if (f > this.i) continue;
        const [x, y] = P([fx, fy]);
        ctx.beginPath(); ctx.arc(x, y, 2.5 * s, 0, 7); ctx.fill();
      }
      ctx.strokeStyle = "#ffbe46"; ctx.fillStyle = "#ffbe46";
      ctx.font = `${12 * s}px -apple-system, sans-serif`;
      t.points.forEach((p, k) => {
        const [x, y] = P(p);
        ctx.beginPath(); ctx.moveTo(x - 8 * s, y); ctx.lineTo(x + 8 * s, y); ctx.moveTo(x, y - 8 * s); ctx.lineTo(x, y + 8 * s); ctx.stroke();
        ctx.fillText(k === 0 ? "apex" : k === t.points.length - 1 ? "landing" : `${k + 1}`, x + 10 * s, y - 6 * s);
      });
    }
    // club track
    if (this.tool === "club" && this.club && this.club.track) {
      const tr = this.club.track;
      const k = this.i - tr.first;
      ctx.strokeStyle = "rgba(255,255,0,.55)"; ctx.lineWidth = 1.5 * s; ctx.beginPath();
      tr.head.slice(0, Math.max(0, Math.min(k + 1, tr.head.length))).forEach((p, j) => {
        const [x, y] = P(p); j ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.stroke();
      if (k >= 0 && k < tr.head.length) {
        const est = tr.flag[k] === "estimated";
        ctx.strokeStyle = est ? "#ff8c00" : "#5adc82"; ctx.lineWidth = 2.5 * s;
        const [gx, gy] = P(tr.grip[k]), [hx, hy] = P(tr.head[k]);
        ctx.beginPath(); ctx.moveTo(gx, gy); ctx.lineTo(hx, hy); ctx.stroke();
        ctx.beginPath(); ctx.arc(hx, hy, 7 * s, 0, 7); ctx.stroke();
      }
    }
    if (this.tool === "club" && this.overrides && this.overrides[this.i]) {
      const [x, y] = P(this.overrides[this.i]);
      ctx.strokeStyle = "#ff4dff"; ctx.lineWidth = 2.5 * s; ctx.beginPath();
      ctx.moveTo(x - 10 * s, y - 10 * s); ctx.lineTo(x + 10 * s, y + 10 * s);
      ctx.moveTo(x + 10 * s, y - 10 * s); ctx.lineTo(x - 10 * s, y + 10 * s); ctx.stroke();
    }
  }

  click(e) {
    const r = this.canvas.getBoundingClientRect();
    const p = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
    if (this.tool === "ball") {
      this.tracer.tee = p; this.tracer.flight = []; this.tracer.saved = false; this.tool = "flight";
    } else if (this.tool === "flight") {
      if (this.tracer.saved) { this.tracer.points = []; this.tracer.saved = false; }
      this.tracer.points.push(p);
    } else if (this.tool === "club") {
      if (!this.overrides) this.overrides = { ...(this.club ? this.club.overrides : {}) };
      this.overrides[this.i] = p;
    } else return;
    this.draw();
    this.onChange && this.onChange();
  }
}

function field(label, input, help) {
  return h("label", { class: "field" }, h("span", {}, label), input, help ? h("span", { class: "help" }, help) : null);
}
function check(name, label, checked, help) {
  return h("label", { class: "check", title: help || "" }, h("input", { type: "checkbox", name, checked }), label);
}
function num(name, value, attrs = {}) {
  return h("input", { type: "number", name, value: value ?? "", ...attrs });
}
function select(name, choices, value) {
  return h("select", { name }, choices.map((c) => h("option", { value: c, selected: c === value }, c)));
}

async function clipPage(name) {
  const [clip, opt] = await Promise.all([api(`/api/clips/${enc(name)}`), state.options || api("/api/options")]);
  state.options = opt;
  const d = opt.defaults;
  $("#folder").textContent = "";

  // ---- options form
  const kind = clip.view === "faceon" ? "faceon" : clip.view === "dtl" ? "dtl" : "auto";
  const seg = h("div", { class: "seg", role: "radiogroup", "aria-label": "camera view" },
    ["auto", "dtl", "faceon"].map((k) => h("label", {}, h("input", { type: "radio", name: "kind", value: k, checked: k === kind }),
      k === "auto" ? "Auto" : k === "dtl" ? "Down the line" : "Face-on")));
  const dtlBox = h("fieldset", {}, h("legend", {}, "Down the line"),
    check("trace", "Ball tracer", true, "draw the ball flight"),
    check("head", "Head movement", false, "head height and sway HUD"),
    check("club", "Club and swing plane", false, "shaft, clubhead and plane in the downswing"),
    check("retrack_club", "Track the club again", false, "ignore the saved club track"));
  const tracerBox = h("fieldset", {}, h("legend", {}, "Tracer"),
    field("Colour", select("color", opt.choices.color, d.color)),
    field("Flight time (s)", num("flight_time", d.flight_time, { step: 0.5, min: 1, max: 15 }), "how long the drawn flight lasts"),
    field("Apex at", num("apex_at", d.apex_at, { step: 0.05, min: 0.1, max: 0.9 }), "fraction of the flight where it peaks"),
    field("Smooth", num("smooth", d.smooth, { step: 0.1, min: 0, max: 3 })),
    field("Tail (s)", num("tail", d.tail, { step: 0.1, min: 0 }), "0 keeps the whole line"),
    field("Hold (s)", num("hold", d.hold, { step: 0.5, min: 0 }), "freeze on the finished trace"),
    check("keep_length", "Keep the original length", d.keep_length));
  const outBox = h("fieldset", {}, h("legend", {}, "Output"),
    check("shorts", "Shorts / Reels (1080×1920)", d.shorts),
    check("tip_card", "End with the tip card", d.tip_card),
    check("coach", "Coach: one thing to work on", d.coach),
    field("Replay speed", num("replay_speed", d.replay_speed, { step: 0.05, min: 0.05, max: 1 })),
    h("details", {}, h("summary", {}, "More"),
      field("Width (px)", num("width", d.width, { step: 2, min: 320, placeholder: "source" })),
      field("Quality (CRF)", num("crf", d.crf, { min: 10, max: 35 }), "lower is better and bigger"),
      field("Encoder preset", select("preset", opt.choices.preset, d.preset))));
  const measureBox = h("fieldset", {}, h("legend", {}, "Measurement"),
    field("Height (cm)", num("height_cm", "", { min: 100, max: 230, placeholder: state.settings.height_cm ? `${Math.round(state.settings.height_cm)}` : "not set" }),
      state.settings.height_cm ? "blank uses your saved height (header)" : "sets the cm scale; save it in the header to use it for every clip"),
    field("Impact frame", num("impact_frame", "", { min: 0, placeholder: "auto" })),
    field("Top frame", num("top_frame", "", { min: 0, placeholder: "auto" }), "face-on only; use the buttons under the frame"));
  const renderBtn = h("button", { class: "primary", type: "submit" }, "Render");
  const form = h("form", { class: "opts panel" }, h("h2", {}, "What to make"), seg, dtlBox, tracerBox, measureBox, outBox,
    h("div", { class: "row" }, renderBtn, h("span", { class: "spacer" }),
      h("span", { class: "sub", id: "render-note" })));
  const F = (n) => form.elements[n];
  const faceonNow = () => {
    const k = form.querySelector("input[name=kind]:checked").value;
    return k === "faceon" || (k === "auto" && clip.view === "faceon");
  };
  const syncKind = () => {
    const k = form.querySelector("input[name=kind]:checked").value;
    dtlBox.classList.toggle("hidden", k !== "dtl");
    const faceon = k === "faceon" || (k === "auto" && clip.view === "faceon");
    tracerBox.classList.toggle("hidden", faceon || (k === "dtl" && !F("trace").checked));
    // tools that only apply to one view
    toolBtns.flight.classList.toggle("hidden", faceon);
    toolBtns.club.classList.toggle("hidden", faceon);
    setTop.classList.toggle("hidden", !faceon);
    if (faceon && viewer.tool !== "view") setTool("view"); else updateTools();
  };
  // ---- frame viewer + tools
  const hint = h("div", { class: "hint" });
  const marks = h("div", { class: "marks" });
  const viewer = new Viewer(clip, () => updateTools());
  state.page = { destroy: () => viewer.destroy() };
  const toolBtns = {};
  const tool = (id, label, title) => (toolBtns[id] = h("button", { type: "button", class: "ghost", title, onclick: () => setTool(id) }, label));
  const detectBtn = h("button", { type: "button", onclick: () => findBall() }, "Find the ball");
  const undoBtn = h("button", { type: "button", class: "ghost", onclick: () => {
    if (viewer.tool === "club" && viewer.overrides) delete viewer.overrides[viewer.i];
    else viewer.tracer.points.pop();
    viewer.tracer.saved = false; viewer.draw(); updateTools();
  } }, "Undo");
  const setImpact = h("button", { type: "button", class: "ghost", title: "Use this frame as impact (--impact-frame)",
    onclick: () => { F("impact_frame").value = viewer.i; viewer.tracer.impact = viewer.i; viewer.tracer.saved = false; updateTools(); } }, "Impact = this frame");
  const setTop = h("button", { type: "button", class: "ghost", title: "Use this frame as the top of the backswing (--top-frame, face-on)",
    onclick: () => { F("top_frame").value = viewer.i; updateTools(); } }, "Top = this frame");
  const tools = h("div", { class: "tools" },
    tool("view", "View", "just scrub"), tool("flight", "Tracer", "click the apex, then the landing spot"),
    tool("club", "Club", "click the clubhead on frames where the track is wrong"),
    h("span", { class: "spacer" }), detectBtn, undoBtn, setImpact, setTop);

  async function setTool(id) {
    viewer.tool = id;
    if (id === "club" && !viewer.club) {
      try { viewer.club = await api(`/api/clips/${enc(name)}/club`); } catch (err) { toast(err.message, true); }
      if (!viewer.club || !viewer.club.track) toast("No club track yet: render with “Club and swing plane” first, then fix frames here.");
    }
    viewer.draw(); updateTools();
  }

  function updateTools() {
    for (const [id, b] of Object.entries(toolBtns)) b.classList.toggle("on", viewer.tool === id || (id === "flight" && viewer.tool === "ball"));
    const t = viewer.tracer, tl = viewer.tool;
    detectBtn.classList.toggle("hidden", !(tl === "flight" || tl === "ball"));
    undoBtn.disabled = tl === "club" ? !(viewer.overrides && viewer.overrides[viewer.i]) : !t.points.length || t.saved;
    undoBtn.classList.toggle("hidden", tl === "view");
    if (tl === "ball") hint.textContent = "Click the ball on the tee.";
    else if (tl === "flight") {
      hint.textContent = t.saved ? "These are the saved picks. Click to start new ones (apex first, then the landing spot)."
        : !t.tee ? "Find the ball first (or set impact and click the ball with “Move ball”)."
        : t.points.length === 0 ? "Scrub to where the ball is highest and click the apex."
        : t.points.length === 1 ? "Now click where the ball lands (scrub forward if you need to)."
        : `${t.points.length} points: ready to render. More clicks shape the curve.`;
    } else if (tl === "club") {
      const n = viewer.overrides ? Object.keys(viewer.overrides).length : Object.keys(viewer.club?.overrides || {}).length;
      hint.textContent = `Click the clubhead on frames where the green circle is off (orange = estimated). ${n} correction${n === 1 ? "" : "s"}.`;
    } else hint.textContent = "Arrow keys step through frames (Shift for 10).";
    const tr = viewer.tracer;
    marks.replaceChildren(...[
      h("span", {}, "impact ", h("b", {}, F("impact_frame").value || (tr.impact ?? "auto"))),
      h("span", {}, "top ", h("b", {}, F("top_frame").value || "auto")),
      faceonNow() ? null : h("span", {}, "tracer ", h("b", {}, tr.points.length ? `${tr.points.length} points${tr.saved ? " (saved)" : ""}` : "not picked")),
      tl === "flight" || tl === "ball" ? h("button", { type: "button", class: "ghost", onclick: () => { viewer.tool = "ball"; updateTools(); } }, "Move ball") : null].filter(Boolean));
  }

  async function findBall() {
    detectBtn.disabled = true; detectBtn.textContent = "Finding ...";
    try {
      const job = await api(`/api/clips/${enc(name)}/detect`, { method: "POST" });
      follow(job.id, {
        onLog: (m) => appendLog(m),
        onDone: (ev) => {
          detectBtn.disabled = false; detectBtn.textContent = "Find the ball";
          if (ev.status !== "done") { toast(ev.error, true); return; }
          const r = ev.result;
          if (viewer.tracer.saved) viewer.tracer.points = [];  // saved picks belong to the old ball/impact
          Object.assign(viewer.tracer, { tee: r.tee, impact: r.impact, flight: r.flight, saved: false });
          if (!r.tee) { toast("Ball not found: click it with “Move ball”.", true); viewer.tool = "ball"; }
          if (r.impact != null) viewer.go(r.impact + Math.min(8, r.flight.length || 4));
          updateTools();
        },
      });
    } catch (err) { toast(err.message, true); detectBtn.disabled = false; detectBtn.textContent = "Find the ball"; }
  }

  // ---- render job
  const bar = h("div", {});
  const stageLabel = h("span", { class: "sub" });
  const log = h("pre", { class: "log" });
  const jobBox = h("div", { class: "panel hidden" }, h("div", { class: "row" }, h("h2", { style: "margin:0" }, "Working"), h("span", { class: "spacer" }), stageLabel),
    h("div", { class: "progress" }, bar), h("details", {}, h("summary", {}, "Log"), log));
  function appendLog(m) {
    log.textContent += m + "\n"; log.scrollTop = log.scrollHeight;
    if (stageLabel.textContent === "queued") stageLabel.textContent = "analysing";
  }

  function collect() {
    const k = form.querySelector("input[name=kind]:checked").value;
    const o = {};
    const numv = (n) => (F(n).value === "" ? null : +F(n).value);
    for (const n of ["color", "preset"]) o[n] = F(n).value;
    for (const n of ["flight_time", "apex_at", "smooth", "tail", "hold", "replay_speed", "crf"]) o[n] = numv(n);
    for (const n of ["width", "height_cm", "impact_frame", "top_frame"]) o[n] = numv(n);
    for (const n of ["keep_length", "shorts", "tip_card", "coach"]) o[n] = F(n).checked;
    o.view = k;
    if (k === "faceon") o.faceon = true;
    if (k === "dtl") {
      o.head = F("head").checked; o.club = F("club").checked; o.no_trace = !F("trace").checked;
      o.retrack_club = F("retrack_club").checked;
      if (o.no_trace && !o.head && !o.club) throw new Error("Pick at least one of tracer, head or club.");
    }
    for (const [key, v] of Object.entries(o)) if (v === null) delete o[key];
    const body = { options: o };
    const t = viewer.tracer;
    const tracing = (k === "dtl" && !o.no_trace) || (k === "auto" && clip.view !== "faceon");
    if (tracing && !t.saved && t.points.length) {
      if (t.points.length < 2) throw new Error("Click the landing spot too (the tracer needs the apex and the landing).");
      body.tracer = { tee: t.tee, impact: t.impact, points: t.points };
    }
    if (viewer.overrides && k === "dtl" && o.club) body.club_overrides = viewer.overrides;
    return body;
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    let body;
    try { body = collect(); } catch (err) { toast(err.message, true); return; }
    renderBtn.disabled = true;
    jobBox.classList.remove("hidden");
    log.textContent = ""; bar.style.width = "0"; stageLabel.textContent = "queued";
    try {
      const job = await api(`/api/clips/${enc(name)}/render`, { method: "POST", json: body });
      follow(job.id, {
        onLog: appendLog,
        onProgress: (stage, f) => { bar.style.width = `${Math.round(f * 100)}%`; stageLabel.textContent = stage === "render" ? "rendering" : stage; },
        onDone: async (ev) => {
          renderBtn.disabled = false;
          if (ev.status === "done") {
            stageLabel.textContent = "done"; bar.style.width = "100%";
            toast(`Wrote ${ev.result.video}`);
            const fresh = await api(`/api/clips/${enc(name)}`);
            clip.tracer = fresh.tracer;
            if (fresh.tracer) Object.assign(viewer.tracer, { tee: fresh.tracer.tee, impact: fresh.tracer.impact_frame,
              points: fresh.tracer.points, flight: fresh.tracer.tracked, saved: true });
            viewer.club = null; viewer.overrides = null;
            showResults(fresh, ev.result.video);
            results.scrollIntoView({ behavior: "smooth", block: "start" });
            updateTools(); viewer.draw();
          } else {
            stageLabel.innerHTML = ""; stageLabel.append(h("span", { class: "err" }, "failed"));
            appendLog(`\nERROR: ${ev.error}`);
            log.parentElement.open = true;
            toast(ev.error, true);
          }
        },
      });
    } catch (err) { renderBtn.disabled = false; toast(err.message, true); }
  });

  // ---- results: tip, metrics, outputs
  const results = h("div", { class: "results" });
  function showResults(c, highlight) {
    const kids = [];
    const tip = c.report && c.report.tip;
    if (tip) kids.push(tipCard(tip));
    const m = c.report && c.report.metrics;
    if (m) kids.push(metricsTable(m));
    if (c.outputs.length) {
      kids.push(h("div", {}, h("h2", {}, "Outputs"), h("div", { class: "outputs" }, c.outputs.map((o) => {
        const url = `/media/${enc(o.name)}?v=${Math.round(o.mtime)}`;
        return h("div", { class: "output" },
          o.kind === "video" ? h("video", { src: url, controls: true, preload: "metadata", playsinline: true, autoplay: o.name === highlight, muted: o.name === highlight })
            : h("a", { href: url, target: "_blank" }, h("img", { src: url, alt: o.name, loading: "lazy" })),
          h("div", { class: "row" }, h("span", {}, o.name), h("span", { class: "spacer" }),
            h("span", {}, new Date(o.mtime * 1000).toLocaleString()), h("a", { href: url, download: o.name }, "Download")));
      }))));
    }
    results.replaceChildren(...kids);
  }

  app.replaceChildren(
    h("div", { class: "clip-head" }, h("a", { href: "#/", class: "sub" }, "← All clips"), h("h1", {}, clip.name),
      viewBadge(clip.view), h("span", { class: "sub" }, `${fmtDate(clip.date)} · ${clip.info.width}×${clip.info.height} · ` +
        `${clip.info.fps.toFixed(0)} fps · ${clip.info.duration.toFixed(1)} s${clip.info.hdr ? " · HDR" : ""}`)),
    h("div", { class: "layout" },
      h("div", {}, h("div", { class: "panel viewer" }, tools, viewer.el, marks, hint), results),
      h("div", { class: "side" }, form, jobBox)));
  form.addEventListener("change", syncKind);
  setTool("view");
  syncKind();
  showResults(clip);
  const running = clip.jobs.find((j) => j.status === "running" || j.status === "queued");
  if (running && running.kind === "render") {
    jobBox.classList.remove("hidden"); renderBtn.disabled = true;
    follow(running.id, { onLog: appendLog, onProgress: (s, f) => { bar.style.width = `${Math.round(f * 100)}%`; },
      onDone: () => route() });
  }
}

function tipCard(t) {
  return h("div", { class: "panel tipcard" },
    h("div", { class: "kicker" }, `One thing to work on · ${t.tier} · ${t.status}`),
    h("div", { class: "title" }, t.title),
    h("dl", {},
      t.why ? [h("dt", {}, "Why"), h("dd", {}, t.why)] : null,
      h("dt", {}, "Feel"), h("dd", {}, t.feel),
      h("dt", {}, "Drill"), h("dd", {}, t.drill),
      t.fixed_when && t.fixed_when !== "-" ? [h("dt", {}, "Done when"), h("dd", {}, t.fixed_when)] : null,
      t.trend && t.trend.length > 1 ? [h("dt", {}, "Trend"), h("dd", {}, t.trend.map(([, v]) => (v > 0 ? "+" : "") + v.toFixed(1)).join(" → "))] : null,
      t.also && t.also.length ? [h("dt", {}, "Also seen"), h("dd", { class: "sub" }, t.also.join("; "))] : null,
      t.confidence !== "ok" ? [h("dt", {}, "Confidence"), h("dd", { class: "low" }, `low: ${t.notes.join("; ")}`)]
        : t.notes && t.notes.length ? [h("dt", {}, "Notes"), h("dd", { class: "sub" }, t.notes.join("; "))] : null));
}

const METRIC_NAMES = {
  head_top: ["Head at the top", "cm"], head_impact: ["Head at impact", "cm"], pelvis_top: ["Pelvis at the top", "cm"],
  pelvis_impact: ["Pelvis at impact", "cm"], spine_impact: ["Spine tilt at impact", "°"], head_dy_impact: ["Head height at impact", "cm"],
  backswing_s: ["Backswing", "s"], downswing_s: ["Downswing", "s"], tempo_ratio: ["Tempo", ":1"],
  head_drop: ["Head lowest vs address", "cm"], head_up_impact: ["Head at impact vs address", "cm"], head_rise: ["Head rise into impact", "cm"],
  plane_under: ["Downswing frames under plane", ""], plane_over: ["Downswing frames over plane", ""], plane_in: ["Downswing frames in the zone", ""],
};
function metricsTable(m) {
  const rows = Object.entries(METRIC_NAMES).filter(([k]) => typeof m[k] === "number").map(([k, [label, unit]]) => {
    const u = unit === "cm" && m.unit !== "cm" ? " px" : unit === ":1" || unit === "°" ? unit : unit ? ` ${unit}` : "";
    const v = m[k];
    return h("tr", {}, h("td", {}, label), h("td", {}, `${unit === "cm" && v > 0 ? "+" : ""}${Number.isInteger(v) ? v : v.toFixed(unit === "s" ? 2 : 1)}${u}`));
  });
  return h("div", { class: "panel" }, h("h2", {}, "Numbers"),
    h("table", { class: "metrics" }, rows),
    h("p", { class: "sub", style: "margin:8px 0 0;font-size:12px" }, "Sideways numbers: + is toward the target."));
}

// ------------------------------------------------------------------ router

async function route() {
  if (state.page && state.page.destroy) state.page.destroy();
  state.page = null;
  const m = location.hash.match(/^#\/clip\/(.+)$/);
  try {
    if (m) await clipPage(decodeURIComponent(m[1]));
    else await libraryPage();
  } catch (err) {
    app.replaceChildren(h("div", { class: "panel" }, h("p", { class: "err" }, err.message), h("a", { href: "#/" }, "Back to all clips")));
  }
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
loadSettings().catch(() => {});
route();
