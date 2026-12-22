"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const STEPS = ["photos", "cameras", "splat", "look", "render"];
const PRESETS = {
  solid: { EFFECT: 0, GLITCH: 0 },
  floating: { EFFECT: 1, GLITCH: 0 },
  glitch: { EFFECT: 1, GLITCH: 1 },
};
const LOOK = { EFFECT: 1, GLITCH: 0, LOOSE: 0.02, DRIFT: 2.5, PARTICLE: 0.015, FSTOP: 0.4, BPM: 150, CUT: 4, SIZE: [1920, 1080], BACKGROUND: "#000000", CAMERA_MODE: "photos", VIEWS: [] };
const SLIDERS = [
  ["EFFECT", "Effect", 0, 1, 0.05, (v) => `${Math.round(v * 100)} %`],
  ["LOOSE", "Floating particles", 0, 0.1, 0.002, (v) => `${(v * 100).toFixed(1)} %`],
  ["DRIFT", "Drift", 0, 6, 0.1, (v) => `${v.toFixed(1)} m`],
  ["PARTICLE", "Particle size", 0.004, 0.05, 0.001, (v) => `${Math.round(v * 1000)} mm`],
  ["GLITCH", "Glitch", 0, 1, 0.05, (v) => `${Math.round(v * 100)} %`],
  ["BPM", "Tempo", 60, 220, 1, (v) => `${v} BPM`],
  ["FSTOP", "Blur, in the render only", 0.1, 4, 0.1, (v) => `f/${v.toFixed(1)}`],
];

let state = {}, step = "photos", look = { ...LOOK }, quality = "quick", engine = "cpu", viewer = null, loaded = "", playing = false, media = "still", crop = 0, plain = 0.25, stay = false, selected = null, frame = 1;

// calls the local server
async function api(path, body) {
  const options = { headers: { "X-Token": TOKEN } };
  if (body !== undefined) Object.assign(options, { method: "POST", body: JSON.stringify(body) });
  const response = await fetch(path, options);
  if (response.headers.get("Content-Type") === "application/octet-stream") return response.arrayBuffer();
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}
const link = (path) => `${path}&t=${encodeURIComponent(TOKEN)}`;
const busy = () => !!(state.job && state.job.running);
const number = (n) => n >= 1e6 ? `${(n / 1e6).toFixed(1)} M` : n >= 1e4 ? `${Math.round(n / 1e3)} k` : String(n);
const duration = (s) => s < 60 ? `${Math.max(1, Math.round(s))} s` : s < 3600 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`;

function toast(message, error = false) {
  $("#toast").textContent = message;
  $("#toast").className = `toast show${error ? " err" : ""}`;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => $("#toast").classList.remove("show"), error ? 8000 : 3500);
}

const savedCrop = () => (state.done.splat && state.done.splat.crop) || 0;
const cropRange = () => state.done.inside ? 10 : 1;  // a scene goes much further than an object
const savedPlain = () => state.done.splat ? state.done.splat.plain ?? 1 : 0.25;
const cropped = () => crop === savedCrop() && plain === savedPlain();
const format = () => look.SIZE[0] > look.SIZE[1] ? "landscape" : "vertical";

// sets the video size from the short side and the orientation
function setSize(short, orientation) {
  const long = short * 16 / 9;
  look.SIZE = orientation === "landscape" ? [long, short] : [short, long];
  lookChanged();
  render();
}

// warns when the splat was never photographed from here
function showFar() { $("#far").hidden = !(step === "look" && look.CAMERA_MODE === "views" && viewer.cameras && viewer.photoGap() > 2); }

// a step opens once the one before is done
function open(name) {
  const done = state.done;
  return { photos: true, cameras: state.photos.length > 0, splat: !!done.cameras, look: !!done.particles, render: !!done.particles }[name];
}

function renderSidebar() {
  const done = state.done;
  const notes = {
    photos: state.photos.length || "",
    cameras: done.cameras ? `${done.cameras}/${state.photos.length}` : "",
    splat: done.splat ? (done.splat.quality === "quick" ? "preview" : "full") : "",
    look: "", render: done.clip ? "done" : "",
  };
  for (const panel of $$(".stage")) {
    const name = panel.dataset.step;
    panel.classList.toggle("on", name === step);
    panel.classList.toggle("locked", !open(name));
    panel.classList.toggle("done", !!notes[name]);
    panel.querySelector("small").textContent = notes[name];
  }
  $("#folderBox").hidden = !state.folder;
  $("#folder").textContent = state.folder;
  $$("#quality button").forEach((b) => b.classList.toggle("on", b.dataset.v === quality));
  $$("#engine button").forEach((b) => { b.classList.toggle("on", b.dataset.v === engine); b.disabled = b.dataset.v === "gpu" && !state.gpu; });
  $("#qualityHint").textContent = quality === "quick" ? "Rough and fast. Shows the framing, the holes and the floaters before the full run." : "Final quality for the render.";
  $("#engineHint").textContent = engine === "gpu" ? "Trains a real Gaussian splat with train.py." : `Computes depth from the photos with train_cpu.py. More holes, no reflections.${state.gpu ? "" : " No NVIDIA GPU with gsplat found."}`;
  $("#cropBox").hidden = $("#cropHint").hidden = $("#filmed").hidden = $("#plainBox").hidden = $("#plainHint").hidden = !done.splat;
  $("#plain").value = plain;
  $("#plainBox output").textContent = `${Math.round(plain * 100)} %`;
  $$("#inside button").forEach((b) => b.classList.toggle("on", (b.dataset.v === "scene") === !!done.inside));
  $("#crop").value = crop ? crop / cropRange() : 2.05;
  $("#cropBox output").textContent = !crop ? "Off" : done.inside ? `${crop.toFixed(1)} ×` : `${Math.round(crop * 100)} %`;
  $("#cropHint").textContent = done.inside ? "Drops what is further than this many times the usual distance." : "Keeps only what is near the subject. 100 % reaches the cameras.";
  $("#renderHint").textContent = state.blender ? `Blender adds the blur and the glow. ${(frameCount(look) / 30).toFixed(1)} s, ${look.SIZE.join(" × ")}, 30 images per second.` : "Blender not found. Blender 5 is needed for this step.";
  $$("#format button").forEach((b) => b.classList.toggle("on", b.dataset.v === format()));
  $$("#resolution button").forEach((b) => b.classList.toggle("on", +b.dataset.v === Math.min(...look.SIZE)));
  $("#status").className = `status${busy() ? " on" : ""}`;
  $("#statusText").textContent = busy() ? state.job.stage : state.gpu ? "Ready, GPU" : "Ready, CPU only";
}

function renderSliders() {
  $("#sliders").innerHTML = SLIDERS.map(([key, label, min, max, by]) => `<div class="slider"><label for="s${key}">${label}<output></output></label><input type="range" id="s${key}" data-key="${key}" min="${min}" max="${max}" step="${by}"></div>`).join("");
  $("#sliders").addEventListener("input", (e) => { look[e.target.dataset.key] = +e.target.value; lookChanged(); });
  updateSliders();
}

function updateSliders() {
  for (const [key, , , , , format] of SLIDERS) {
    const input = $(`#s${key}`);
    input.value = look[key];
    input.parentNode.querySelector("output").textContent = format(look[key]);
  }
  $("#background input").value = $("#background code").textContent = look.BACKGROUND;
  $$("#background button").forEach((b) => { b.style.background = b.dataset.v; b.classList.toggle("on", b.dataset.v === look.BACKGROUND); });
  $$("#preset button").forEach((b) => b.classList.toggle("on", look.EFFECT === PRESETS[b.dataset.v].EFFECT && look.GLITCH === PRESETS[b.dataset.v].GLITCH));
}

function lookChanged() {
  updateSliders();
  renderTimeline();
  if (viewer) { viewer.look = look; viewer.draw(); }
  clearTimeout(lookChanged.timer);
  lookChanged.timer = setTimeout(() => api("/api/look", look).catch((e) => toast(e.message, true)), 400);
}

// shows the photos and marks the ones that are much blurrier than the rest
async function renderPhotos() {
  if (renderPhotos.folder === state.folder) return;
  renderPhotos.folder = state.folder;
  $("#photos").innerHTML = state.photos.map((name, i) => `<figure><img loading="lazy" src="${link(`/api/photo?i=${i}&f=${encodeURIComponent(state.folder)}`)}" alt=""></figure>`).join("");
  const sharpness = await api("/api/sharpness"), middle = [...sharpness].sort((a, b) => a - b)[sharpness.length >> 1];
  const figures = $$("#photos figure");
  renderPhotos.soft = 0;
  sharpness.forEach((s, i) => { if (s < middle * 0.4 && figures[i]) { renderPhotos.soft++; figures[i].classList.add("soft"); figures[i].insertAdjacentHTML("beforeend", "<figcaption>Blurry</figcaption>"); } });
  if (step === "photos") renderMain();
}

// loads the points of a step in the 3D view
async function renderCloud(name) {
  if (!viewer) {
    viewer = new Viewer($("#canvas"));
    viewer.onShot = (shot) => {
      if (playing) setPlaying(false);
      if (selected && selected.view !== undefined) { Object.assign(look.VIEWS[selected.view], shot); lookChanged(); }
      showFar();
    };
  }
  viewer.mode = name === "cameras" ? "cameras" : name === "look" ? "video" : "free";
  viewer.look = name === "look" ? look : null;
  viewer.size = name === "cameras" ? 0.035 : 0.02;
  const key = `${state.folder} ${name} ${JSON.stringify(state.done.splat || "")} ${state.done.cameras} ${state.done.inside}`;
  if (loaded !== key) {
    loaded = key;
    const [cameras, points] = await Promise.all([api("/api/cameras"), api(`/api/cloud?step=${name === "look" ? "particles" : name}`)]);
    if (loaded !== key) return;
    viewer.inside = !!state.done.inside;
    viewer.setCameras(cameras);
    viewer.setPoints(points);
  }
  viewer.crop = name === "splat" ? crop * 5 : 0;  // the cameras are 5 m away in the 3D view
  viewer.plain = name === "splat" ? plain : 1;
  viewer.thin = name === "look" ? Math.min(1.6, Math.sqrt(state.done.particles / viewer.count)) : 1;  // fewer points than the render, so slightly bigger
  viewer.draw();
}

function setFrame(value) {
  frame = Math.min(frameCount(look), Math.max(1, Math.round(value)));
  movePlayhead();
  if (viewer) { viewer.frame = frame; viewer.shot = null; viewer.draw(); showFar(); }
}

function setPlaying(value) {
  playing = value;
  $("#play").innerHTML = playing ? '<svg viewBox="0 0 24 24"><path d="M9 6v12M15 6v12"/></svg>' : '<svg viewBox="0 0 24 24"><path d="M8 5l11 7-11 7z" fill="#fff"/></svg>';
  if (!playing) return;
  select(null);
  let start = performance.now() - (frame - 1) / 30 * 1000;
  const tick = (now) => {
    if (!playing) return;
    setFrame(1 + Math.max(0, Math.floor((now - start) / 1000 * 30)) % frameCount(look));
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function show(id) {
  for (const other of ["photos", "viewer", "media", "empty"]) $(`#${other}`).hidden = other !== id;
}

function showEmpty(title, text) {
  $("#emptyTitle").textContent = title;
  $("#emptyText").textContent = text;
  show("empty");
}

function renderMain() {
  const done = state.done, count = state.photos.length;
  let title = "", text = "", action = "", second = "", info = "", detail = "";
  $("#camera").hidden = step !== "look";
  $("#views").hidden = true;
  if (step !== "look") setPlaying(false);

  if (step === "photos") {
    title = count ? `${count} photos` : "Photos";
    text = count ? "Sharp photos that overlap give the best result." : "";
    if (count) { show("photos"); renderPhotos().catch((e) => toast(e.message, true)); } else showEmpty("No photos yet", "A folder with 20 or more photos taken around a still scene.");
    action = !count ? "Choose a folder…" : done.cameras ? "Continue" : "Find cameras";
    info = count ? `${count} photos` : "No folder";
    detail = count < 20 && count ? "Fewer than 20 photos often fail" : renderPhotos.soft ? `${renderPhotos.soft} blurry` : count ? "Ready" : "";
  }
  if (step === "cameras") {
    title = "Cameras";
    const missing = count - (done.cameras || 0);
    if (done.cameras) {
      show("viewer"); renderCloud("cameras").catch((e) => toast(e.message, true));
      text = "Each blue pyramid is a photo. Drag to turn, scroll to zoom.";
      info = `${done.cameras} of ${count} photos placed`;
      detail = missing > count * 0.2 ? "Many photos are missing. More overlap is needed" : missing > 0 ? `${missing} left out` : "Complete";
      action = "Continue"; second = "Run again";
    } else { showEmpty("Cameras not found yet", "This step takes a few minutes and shows the camera path before anything longer starts."); action = "Find cameras"; info = `${count} photos`; }
  }
  if (step === "splat") {
    title = "Splat";
    const splat = done.splat;
    if (splat) {
      show("viewer"); renderCloud("splat").catch((e) => toast(e.message, true));
      text = "Drag to turn, scroll to zoom.";
      info = `${number(splat.count)} Gaussians`;
      detail = splat.quality === "quick" ? `Quick preview, ${duration(splat.seconds)}` : splat.seconds ? `Full quality, ${duration(splat.seconds)}` : "Full quality";
      const wait = splat.full_seconds && splat.engine === engine ? `, about ${duration(splat.full_seconds)}` : "";
      second = quality === "full" ? `Build in full${wait}` : "Build the preview again";
      action = cropped() ? "Continue" : "Apply and continue";
    } else { showEmpty("No splat yet", "A quick preview shows if the photos are good enough for the full run."); action = quality === "quick" ? "Build a quick preview" : "Build in full"; info = `${done.cameras} cameras`; detail = engine === "gpu" ? "NVIDIA GPU" : "CPU only"; }
  }
  if (step === "look") {
    title = "Look";
    text = "Live preview. Blender adds blur and glow.";
    show("viewer"); renderCloud("look").then(() => setFrame(frame)).catch((e) => toast(e.message, true));
    info = `${number(done.particles)} particles`;
    detail = done.splat && done.splat.quality === "quick" ? "From the quick preview" : "Full quality";
    action = "Continue";
  }
  if (step === "render") {
    title = "Render";
    if (done.clip && !done.still) media = "clip";
    if (done.still && !done.clip) media = "still";
    if (done.still || done.clip) {
      show("media");
      const name = media === "clip" ? "clip" : "still", source = link(`/api/file?name=${name}&v=${done[name]}`);
      if ($("#media").dataset.source !== source) {
        $("#media").dataset.source = source;
        $("#media").innerHTML = name === "clip" ? `<video src="${source}" controls autoplay loop muted></video>` : `<img src="${source}" alt="Test frame">`;
      }
      if (done.still && done.clip) {
        $("#views").hidden = false;
        $("#views").innerHTML = ["still", "clip"].map((v) => `<button data-v="${v}" class="${v === media ? "on" : ""}">${v === "still" ? "Test frame" : "Video"}</button>`).join("");
      }
    } else showEmpty("Nothing rendered yet", "One test frame shows the final look before the full video starts.");
    info = done.clip ? "Video ready" : done.still ? "Test frame ready" : "Not rendered";
    detail = done.splat && done.splat.quality === "quick" ? "This is still the quick splat" : `Test frame at ${(frame / 30).toFixed(1)} s`;
    if (done.still) { action = "Render the video"; second = "Test frame"; } else action = "Render a test frame";
  }

  $("#title").textContent = title;
  $("#subtitle").textContent = text;
  $("#infoTitle").textContent = info;
  $("#infoText").textContent = detail;
  $("#main").textContent = action;
  $("#second").textContent = second;
  const running = busy();
  $("#info").hidden = $("#main").hidden = running;
  $("#second").hidden = running || !second;
  $("#progress").hidden = $("#cancel").hidden = !running;
  $("#main").disabled = step === "render" && !state.blender;
  if (running) renderJob();
}

function renderJob() {
  const { stage, progress, left } = state.job;
  $("#jobStage").textContent = stage;
  $("#jobLeft").textContent = left ? `about ${duration(left)} left` : `${duration(state.job.seconds)}`;
  $("#jobBar").style.width = `${Math.round((progress || 0.02) * 100)}%`;
}

function render() { renderSidebar(); renderMain(); }

function go(name) {
  if (!open(name)) return;
  step = name;
  if (name === "look") setPlaying(true);
  render();
}

async function run(name, options) {
  state = await api("/api/run", { step: name, options });
  render();
  await poll();
}

// follows the running step and opens its result
async function poll() {
  while (busy()) {
    await new Promise((r) => setTimeout(r, 700));
    state = await api("/api/state");
    renderSidebar();
    if (busy()) renderJob();
  }
  const job = state.job;
  if (!job) return;
  if (job.error) toast(job.error, true);
  else if (!job.cancelled) {
    if (job.step === "particles") return go(stay ? "splat" : "look");
    if (job.step === "cameras" || job.step === "splat") step = job.step;
    else { media = job.step === "video" ? "clip" : "still"; step = "render"; }
    if (job.step === "splat" && quality === "quick") quality = "full";
  }
  render();
}

async function pick() {
  const { path } = await api("/api/pick", {});
  if (!path) return;
  state = await api("/api/open", { path });
  loaded = "";
  quality = state.done.splat ? "full" : "quick";
  crop = savedCrop();
  plain = savedPlain();
  look.VIEWS = [];
  look.CAMERA_MODE = "photos";
  renderTimeline();
  go("photos");
}

const splatOptions = () => ({ engine, quality, crop, plain });
// sends Blender the camera of every frame, so both follow exactly the same path
function renderOptions() {
  const FRAMES = frameCount(look), path = look.CAMERA_MODE === "views" && look.VIEWS.length ? new Path(look.VIEWS) : null;
  const CAMERA = path ? Array.from({ length: FRAMES }, (_, i) => viewCamera(path.at(i / 30))) : [];
  return { look: { ...look, FRAMES, CAMERA }, frame: Math.min(FRAMES, frame) };
}
const attempt = (action) => async (event) => { try { await action(event); } catch (e) { toast(e.message, true); } };

$("#main").addEventListener("click", attempt(async () => {
  if (step === "photos") return state.photos.length ? (state.done.cameras ? go("cameras") : run("cameras")) : pick();
  if (step === "cameras") return state.done.cameras ? go("splat") : run("cameras");
  if (step === "splat") return state.done.splat ? (cropped() ? go("look") : run("particles", { crop, plain })) : run("splat", splatOptions());
  if (step === "look") return go("render");
  return run(state.done.still ? "video" : "still", renderOptions());
}));
$("#second").addEventListener("click", attempt(() => step === "cameras" ? run("cameras") : step === "splat" ? run("splat", splatOptions()) : run("still", renderOptions())));
$("#cancel").addEventListener("click", attempt(() => api("/api/cancel", {})));
$("#pick").addEventListener("click", attempt(pick));
$("#reveal").addEventListener("click", attempt(() => api("/api/reveal", {})));
$("#quality").addEventListener("click", (e) => { if (e.target.dataset.v) { quality = e.target.dataset.v; render(); } });
$("#engine").addEventListener("click", (e) => { if (e.target.dataset.v) { engine = e.target.dataset.v; render(); } });
$("#preset").addEventListener("click", (e) => { if (e.target.dataset.v) { Object.assign(look, PRESETS[e.target.dataset.v]); lookChanged(); } });
$("#format").addEventListener("click", (e) => { if (e.target.dataset.v) setSize(Math.min(...look.SIZE), e.target.dataset.v); });
$("#resolution").addEventListener("click", (e) => { if (e.target.dataset.v) setSize(+e.target.dataset.v, format()); });
$("#inside").addEventListener("click", attempt(async (e) => {
  const inside = e.target.dataset.v === "scene";
  if (!e.target.dataset.v || inside === state.done.inside) return;
  [crop, stay, look.VIEWS, look.CAMERA_MODE] = [0, true, [], "photos"];  // the keyframes belong to the other scale
  await run("particles", { crop, plain, inside });
  stay = false;
  lookChanged();
}));
$("#crop").addEventListener("input", (e) => {
  crop = +e.target.value > 2 ? 0 : +(+e.target.value * cropRange()).toFixed(2);
  renderSidebar();
  viewer.crop = crop * 5;
  viewer.draw();
  $("#main").textContent = cropped() ? "Continue" : "Apply and continue";
});
$("#plain").addEventListener("input", (e) => {
  plain = viewer.plain = +e.target.value;
  renderSidebar();
  viewer.draw();
  $("#main").textContent = cropped() ? "Continue" : "Apply and continue";
});
$("#background input").addEventListener("input", (e) => { look.BACKGROUND = e.target.value; lookChanged(); });
$("#background").addEventListener("click", (e) => { if (e.target.dataset.v) { look.BACKGROUND = e.target.dataset.v; lookChanged(); } });
$("#views").addEventListener("click", (e) => { if (e.target.dataset.v) { media = e.target.dataset.v; render(); } });
$("#play").addEventListener("click", () => setPlaying(!playing));
$$(".stage-head").forEach((b) => b.addEventListener("click", () => go(b.parentNode.dataset.step)));
setInterval(() => { if (!busy()) api("/api/state").catch(() => {}); }, 20000);

// restores the last folder and opens the furthest finished step
attempt(async () => {
  state = await api("/api/state");
  Object.assign(look, state.look || {});
  engine = state.gpu ? "gpu" : "cpu";
  if (state.done.splat) quality = "full";
  crop = savedCrop();
  plain = savedPlain();
  renderSliders();
  bindTimeline();
  renderTimeline();
  setPlaying(false);
  go(state.done.particles ? "look" : state.done.cameras ? "cameras" : "photos");
  if (busy()) poll();
})();
