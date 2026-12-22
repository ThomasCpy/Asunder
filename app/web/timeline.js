"use strict";

let dragging = null;

const keyframed = () => look.CAMERA_MODE === "views";
const starts = () => new Path(look.VIEWS).start;

// seconds shown on the whole timeline, a bit more than the video so that the last view can move right
const span = () => dragging ? dragging.span : frameCount(look) / 30 * (keyframed() ? 1.15 : 1);
const left = (seconds) => `${Math.min(100, seconds / span() * 100)}%`;

function movePlayhead() {
  const time = (frame - 1) / 30;
  $("#time").textContent = `${time.toFixed(1)} s`;
  $("#playhead").style.left = left(time);
  $("#playhead").classList.toggle("late", time > span() * 0.85);
}

// picks a view or the move after it, or nothing with null
function select(item) {
  selected = item;
  if (viewer && !(item && item.view !== undefined)) viewer.shot = null;
  renderTimeline();
}

// draws the ruler and the tracks, all on the same time scale
function renderTimeline() {
  if (!state.done) return;
  const on = keyframed(), views = look.VIEWS, total = span();
  $$("#cameraMode button").forEach((b) => b.classList.toggle("on", b.dataset.v === look.CAMERA_MODE));
  $("#cameraTools").style.visibility = on ? "visible" : "hidden";

  $$("#cameraTools [data-move]").forEach((b) => { b.hidden = ["look", "walk"].includes(b.dataset.move) !== !!state.done.inside; });

  const step = [0.1, 0.5, 1, 5, 10, 30].find((s) => total / s <= 14) || 60;
  $("#ruler").innerHTML = Array.from({ length: Math.floor(total / step * 5 + 1e-6) + 1 }, (_, i) => `<i class="${i % 5 ? "" : "big"}" data-s="${+(i * step / 5).toFixed(1)}" style="left:${left(i * step / 5)}"></i>`).join("");

  const path = on && views.length ? new Path(views) : null;
  $("#laneCamera").innerHTML = !on ? `<span class="path-block" style="width:100%">Follows the photos in shooting order</span>` : views.map((v, i) => {
    const open = selected && selected.move === i, last = i === views.length - 1;
    const part = last ? "" : `<button class="part ${v.motion}${open ? " on" : ""}" data-move="${i}" style="left:${left(path.start[i])};width:${v.seconds / total * 100}%">${MOTIONS[v.motion]}</button>`;
    return `${part}<button class="knob${selected && selected.view === i ? " on" : ""}" data-view="${i}" style="left:${left(path.start[i])}" aria-label="View ${i + 1}"></button>`;
  }).join("");

  // camera speed, drawn like a coverage track
  const moving = path && views.length > 1;
  $("#laneSpeed").toggleAttribute("hidden", !on);
  $('[data-t="speed"]').hidden = !on;
  if (moving) {
    const n = 240, dt = path.duration / n, speeds = Array.from({ length: n }, (_, i) => {
      const a = path.at(i * dt), b = path.at((i + 1) * dt - 1e-6), k = path.start.findLastIndex((s) => s <= i * dt);
      return views[k].motion === "cut" ? 0 : gap(a, b) / dt;
    });
    const top = Math.max(...speeds, 1e-6), x = (i) => (i * dt / total * 1000).toFixed(1);
    $("#laneSpeed").innerHTML = `<path d="M0 30${speeds.map((s, i) => `L${x(i)} ${(28 - 24 * s / top).toFixed(1)}L${x(i + 1)} ${(28 - 24 * s / top).toFixed(1)}`).join("")}L${x(n)} 30Z"/>`;
  } else $("#laneSpeed").innerHTML = "";

  // glitch hits
  $("#laneGlitch").hidden = $('[data-t="glitch"]').hidden = !look.GLITCH;
  let hits = "";
  for (let beat = 2; look.GLITCH && beatFrame(beat, look) < frameCount(look); beat += 2) {
    const strong = beat % look.CUT === 0;
    hits += `<i class="hit${strong ? " strong" : ""}" style="left:${left((beatFrame(beat, look) - 1) / 30)};height:${(strong ? 20 : 10) * look.GLITCH + 2}px"></i>`;
  }
  $("#laneGlitch").innerHTML = hits;
  renderEdit();
  movePlayhead();
}

// controls of the selected view or move
function renderEdit() {
  const views = look.VIEWS;
  if (!keyframed()) return void ($("#edit").textContent = "Keyframes give full control of the camera.");
  if (selected && selected.view !== undefined) {
    const i = selected.view;
    return void ($("#edit").innerHTML = `<b>View ${i + 1}</b><span>at ${starts()[i].toFixed(1)} s. Moving the preview changes this view.</span><button class="link" id="removeView">Remove</button>`);
  }
  if (selected && views[selected.move]) {
    const v = views[selected.move];
    $("#edit").innerHTML = `<b>View ${selected.move + 1} to ${selected.move + 2}</b><input type="number" data-k="seconds" min="0.1" max="60" step="0.1" value="${+v.seconds.toFixed(2)}" aria-label="Seconds">s<select data-k="motion" aria-label="Motion">${Object.entries(MOTIONS).map(([k, n]) => `<option value="${k}"${k === v.motion ? " selected" : ""}>${n}</option>`).join("")}</select>${["ease", "faster", "slower"].includes(v.motion) ? `Strength<input type="range" data-k="strength" min="0" max="1" step="0.05" value="${v.strength}" aria-label="Strength">` : ""}`;
    return;
  }
  $("#edit").textContent = views.length ? "Select a view to change it, or the bar between two views to change the move." : "Drag, right drag and scroll to frame a view, then add it.";
}

// saves the camera and redraws everything
function cameraChanged() {
  lookChanged();
  setFrame(frame);
}

// adds the current framing at the playhead, or 3 s after the last view
function addView() {
  const views = look.VIEWS, view = { ...(viewer.shot || viewer.frameShot()), seconds: 3, motion: "flow", strength: 1 }, time = (frame - 1) / 30;
  const near = views.length ? new Path(views).at(time) : view;
  view.turn -= Math.round((view.turn - near.turn) / (2 * Math.PI)) * 2 * Math.PI;  // turns the short way round
  setPlaying(false);
  if (views.length > 1 && time < new Path(views).duration - 0.1) {
    const start = starts(), i = start.findLastIndex((s) => s <= time);
    if (time - start[i] < 0.1) Object.assign(views[i], { ...view, seconds: views[i].seconds, motion: views[i].motion, strength: views[i].strength });
    else {
      view.seconds = start[i + 1] - time;
      view.motion = views[i].motion;
      views[i].seconds = time - start[i];
      views.splice(i + 1, 0, view);
    }
  } else {
    views.push(view);
    frame = 1e6;
  }
  select(null);
  cameraChanged();
}

function removeView() {
  const views = look.VIEWS, i = selected.view;
  if (i > 0 && i < views.length - 1) views[i - 1].seconds += views[i].seconds;  // the others keep their time
  views.splice(i, 1);
  select(null);
  cameraChanged();
}

// moves a view in time, snapping to the beat when there is a glitch
function moveView(i, time) {
  const views = look.VIEWS, { start } = dragging, last = i === views.length - 1;
  if (look.GLITCH) {
    const beat = 60 / look.BPM, near = Math.round(time / beat) * beat;
    if (Math.abs(near - time) < span() * 0.012) time = near;
    else time = Math.round(time * 10) / 10;
  } else time = Math.round(time * 10) / 10;
  time = Math.max(start[i - 1] + 0.1, last ? time : Math.min(start[i + 1] - 0.1, time));
  views[i - 1].seconds = time - start[i - 1];
  if (!last) views[i].seconds = start[i + 1] - time;
}

function bindTimeline() {
  const timeAt = (e) => { const box = $("#lanes").getBoundingClientRect(); return Math.max(0, (e.clientX - box.left) / box.width * span()); };
  $("#lanes").addEventListener("pointerdown", (e) => {
    const { view, move } = e.target.dataset;
    setPlaying(false);
    e.preventDefault();
    document.activeElement.blur();  // so that the keyboard goes to the timeline
    if (view !== undefined) {
      const i = +view, start = starts();
      select({ view: i });
      setFrame(1 + start[i] * 30);
      viewer.shot = { ...look.VIEWS[i] };
      viewer.draw();
      if (i) dragging = { i, start, span: span(), from: e.clientX };
    } else {
      if (move !== undefined) select({ move: +move });
      else if (selected) select(null);
      setFrame(1 + timeAt(e) * 30);
      dragging = { seek: true, span: span() };
    }
  });
  window.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    if (dragging.seek) return setFrame(1 + timeAt(e) * 30);
    if (!dragging.moved && Math.abs(e.clientX - dragging.from) < 4) return;
    dragging.moved = true;
    moveView(dragging.i, timeAt(e));
    frame = Math.round(1 + starts()[dragging.i] * 30);
    renderTimeline();
  });
  window.addEventListener("pointerup", () => {
    const moved = dragging && dragging.moved;
    dragging = null;
    if (moved) lookChanged();
  });
  $("#edit").addEventListener("change", (e) => {
    const view = look.VIEWS[selected.move], key = e.target.dataset.k;
    view[key] = key === "motion" ? e.target.value : key === "seconds" ? Math.min(60, Math.max(0.1, +e.target.value || 1)) : +e.target.value;
    cameraChanged();
  });
  $("#edit").addEventListener("click", (e) => { if (e.target.id === "removeView") removeView(); });
  $("#addView").addEventListener("click", addView);
  $("#cameraMode").addEventListener("click", (e) => {
    if (!e.target.dataset.v) return;
    look.CAMERA_MODE = e.target.dataset.v;
    setPlaying(false);
    select(null);
    cameraChanged();
  });
  $("#cameraTools").addEventListener("click", (e) => {
    if (!e.target.dataset.move) return;
    look.VIEWS = MOVES[e.target.dataset.move](viewer.shot || viewer.frameShot(), viewer.cameras);
    frame = 1;
    select(null);
    cameraChanged();
    setPlaying(true);
  });
  window.addEventListener("keydown", (e) => {
    if (step !== "look" || e.target.closest("input, select, button:not(.knob):not(.part)")) return;
    if (e.key === " ") { e.preventDefault(); setPlaying(!playing); }
    if ((e.key === "Delete" || e.key === "Backspace") && selected && selected.view !== undefined) removeView();
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") { setPlaying(false); setFrame(frame + (e.key === "ArrowLeft" ? -1 : 1)); }
  });
}
