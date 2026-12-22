"use strict";

// a view is where the camera looks from: a target point, two angles and a distance
// going from view to view in these terms gives arcs around the subject instead of straight lines through it
const VIEW = ["x", "y", "z", "turn", "tilt", "zoom"];
const MOTIONS = {
  flow: "Flow", even: "Even", ease: "Ease", faster: "Speed up", slower: "Slow down", cut: "Cut",
};

// turns a view into a camera
function viewCamera(v) {
  const distance = Math.exp(v.zoom), forward = [-Math.cos(v.turn) * Math.cos(v.tilt), -Math.sin(v.turn) * Math.cos(v.tilt), -Math.sin(v.tilt)];
  return { position: [v.x, v.y, v.z].map((c, i) => c - forward[i] * distance), up: [0, 0, 1], forward };
}

// how far apart two views are, counting both the move and the turn of the camera
function gap(a, b) {
  const p = viewCamera(a), q = viewCamera(b), apart = (key) => Math.hypot(...p[key].map((c, i) => c - q[key][i]));
  return apart("position") + apart("forward");
}

// cubic between two values with chosen slopes at both ends
const cubic = (a, b, slopeA, slopeB, u) => a + u * (slopeA + u * (3 * (b - a) - 2 * slopeA - slopeB + u * (slopeA + slopeB - 2 * (b - a))));

class Path {
  constructor(views) {
    this.views = views;
    this.start = [0];
    views.slice(0, -1).forEach((v, i) => this.start.push(this.start[i] + v.seconds));
    this.duration = this.start.at(-1);
    this.knots = views.slice(1).map((v, i) => Math.sqrt(gap(views[i], v)) || 1e-6);
    this.tables = this.knots.map((_, i) => this.measure(i));
    this.lengths = this.tables.map((t) => t.at(-1));
  }

  // a cut separates two shots, so curves and speeds do not cross it
  joined(i) { return i > 0 && i < this.views.length - 1 && this.views[i - 1].motion !== "cut" && this.views[i].motion !== "cut"; }

  // direction of the spline at a view, from the views on both sides
  tangent(i, key) {
    const v = this.views, k = this.knots, slope = (j) => (v[j + 1][key] - v[j][key]) / k[j];
    if (this.joined(i)) return (slope(i - 1) * k[i] + slope(i) * k[i - 1]) / (k[i - 1] + k[i]);
    return null;
  }

  // position on the spline between two views, u from 0 to 1
  place(i, u) {
    const view = {};
    for (const key of VIEW) {
      const a = this.views[i][key], b = this.views[i + 1][key], k = this.knots[i];
      let from = this.tangent(i, key), to = this.tangent(i + 1, key);
      const straight = (b - a) / k;
      if (from === null) from = to === null ? straight : (3 * straight - to) / 2;
      if (to === null) to = (3 * straight - from) / 2;
      view[key] = cubic(a, b, from * k, to * k, u);
    }
    return view;
  }

  // distance travelled along a segment, so that speed can be controlled exactly
  measure(i) {
    const table = [0];
    for (let n = 1, last = this.place(i, 0); n <= 60; n++) {
      const next = this.place(i, n / 60);
      table.push(table[n - 1] + gap(last, next));
      last = next;
    }
    return table;
  }

  // speed when passing a view: zero slope at a stop, else a mean that never overshoots
  speed(i) {
    if (!this.joined(i)) return null;
    const a = this.lengths[i - 1] / this.views[i - 1].seconds, b = this.lengths[i] / this.views[i].seconds;
    return a && b ? 2 * a * b / (a + b) : 0;
  }

  // share of the segment done after a share of its time
  progress(i, u) {
    const { motion, strength = 1, seconds } = this.views[i], average = this.lengths[i] / seconds || 1;
    const flow = (j) => { const s = this.speed(j); return s === null ? 1 : s / average; };
    const [a, b] = {
      flow: [flow(i), flow(i + 1)], even: [1, 1], ease: [1 - strength, 1 - strength],
      faster: [1 - strength, 1 + strength], slower: [1 + strength, 1 - strength], cut: [0, 0],
    }[motion];
    return motion === "cut" ? 0 : cubic(0, 1, a, b, u);
  }

  // view at a time in seconds
  at(time) {
    const last = this.views.length - 1;
    if (!last || time >= this.duration) return this.views[last];
    let i = 0;
    while (i < last - 1 && time >= this.start[i + 1]) i++;
    const wanted = this.progress(i, (time - this.start[i]) / this.views[i].seconds) * this.lengths[i], table = this.tables[i];
    let n = 0;
    while (n < 59 && table[n + 1] < wanted) n++;
    const step = table[n + 1] - table[n];
    return this.place(i, Math.min(1, Math.max(0, (n + (step ? (wanted - table[n]) / step : 0)) / 60)));
  }
}

// follows the photographer, looking where they go
function walkThrough(cameras) {
  const count = 6, spots = Array.from({ length: count + 1 }, (_, n) => cameras[Math.round(n * (cameras.length - 1) / count)].position), views = [];
  for (let n = 0; n < count; n++) {
    const ahead = spots[n + 1].map((c, i) => c - spots[n][i]), flat = Math.hypot(ahead[0], ahead[1]) || 1, near = 0.5;
    let turn = Math.atan2(-ahead[1], -ahead[0]);
    if (n) turn -= Math.round((turn - views[n - 1].turn) / (2 * Math.PI)) * 2 * Math.PI;
    views.push({ x: spots[n][0] + ahead[0] / flat * near, y: spots[n][1] + ahead[1] / flat * near, z: spots[n][2], turn, tilt: 0, zoom: Math.log(near), seconds: 2.5, motion: "flow", strength: 1 });
  }
  return views;
}

// ready-made moves that can be edited afterwards
const MOVES = {
  orbit: (v) => [0, 1, 2, 3].map((n) => ({ ...v, turn: v.turn + n * 2 * Math.PI / 3, seconds: 10 / 3, motion: "even", strength: 1 })),
  look: (v) => [0, 1, 2, 3].map((n) => ({ ...v, turn: v.turn + n * 2 * Math.PI / 3, seconds: 14 / 3, motion: "even", strength: 1 })),
  walk: (v, cameras) => walkThrough(cameras),
  push: (v) => [0, 1].map((n) => ({ ...v, zoom: v.zoom - n * 0.6, seconds: 6, motion: "ease", strength: 1 })),
};
if (typeof module !== "undefined") module.exports = { Path, MOVES, viewCamera, gap };
