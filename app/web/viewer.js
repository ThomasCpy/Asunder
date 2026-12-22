"use strict";

const FPS = 30;

// number of frames of the video, 10 s along the shooting path or the length of the keyframes
const frameCount = (look) => look && look.CAMERA_MODE === "views" && look.VIEWS.length > 1 ? Math.max(2, Math.round(new Path(look.VIEWS).duration * FPS)) : 300;

// moves the points like the Dissolve nodes of blender.py
const POINTS_VERTEX = `#version 300 es
precision highp float;
in vec3 position;
in vec4 color;
uniform float crop, inside, plain;
uniform mat4 view, projection;
uniform vec3 right;
uniform vec2 range;
uniform float effect, dissolve, glitch, drift, loose, size, seconds, stepNo, height;
out vec3 tint;
float hash(float n) { return fract(sin(n * 12.9898 + float(gl_VertexID % 7919) * 78.233 + float(gl_VertexID / 7919) * 37.719) * 43758.5453); }
float dice(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
vec3 wave(vec3 p) { return 0.25 * sin(p.yzx * 2.1 + seconds * 0.6 + vec3(0.0, 2.0, 4.0)) + 0.15 * sin(p.zxy * 4.3 + vec3(1.0, 5.0, 3.0)); }
void main() {
  float reach = inside > 0.5 ? max(1.0, length(position) / 5.0) : 1.0;  // distant particles are bigger and fly further
  vec3 around = position / reach;
  float order = inside > 0.5 ? log(length(position) + 1e-6) : position.x;
  float turn = clamp((order - range.x) / (range.y - range.x) + (hash(5.0) + hash(6.0) - 1.0) * 0.2, 0.0, 1.0);
  float leaving = (dissolve * 1.5 - turn) * 2.0;
  float floating = hash(1.0) < loose ? hash(2.0) + 0.3 : 0.0;
  float burst = hash(3.0) < 0.1 ? glitch * 0.6 : 0.0;
  float away = min(max(max(leaving, floating) * effect, burst), 1.0);
  vec3 direction = wave(around) + vec3(hash(7.0), hash(8.0), hash(9.0)) - 0.5 + vec3(0.0, 0.0, 0.05);
  float roll = dice(vec2(floor(around.z * 5.0), stepNo));
  float tear = roll > 0.5 ? (roll - 0.75) * glitch * 4.0 : 0.0;
  vec4 seen = view * vec4(position + (direction * away * away * drift + right * tear) * reach, 1.0);
  gl_Position = projection * seen;
  gl_PointSize = clamp(size * reach * (1.0 + 6.0 * away * pow(hash(4.0), 40.0)) * projection[1][1] * height * 0.5 / max(-seen.z, 0.01), 1.0, 256.0);
  if ((crop > 0.0 && length(position) > crop) || color.a > plain) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);  // outside the crop or plain, moved off screen
  tint = color.rgb;
}`;
const LINES_VERTEX = `#version 300 es
in vec3 position;
uniform mat4 view, projection;
void main() { gl_Position = projection * view * vec4(position, 1.0); }`;
const FRAGMENT = (color) => `#version 300 es
precision mediump float;
${color === "tint" ? "in vec3 tint;" : ""}
out vec4 result;
void main() { result = vec4(${color}, 1.0); }`;

const add = (a, b, s = 1) => a.map((v, i) => v + b[i] * s);
const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => a.map((v) => v / Math.hypot(...a));
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);

// frame where a beat lands, as in blender.py
const beatFrame = (beat, look) => 1 + Math.round(beat * 60 / look.BPM * FPS);

// strength of the glitch at a frame, as in blender.py
function glitchAt(frame, look) {
  let value = 0;
  const last = frameCount(look);
  for (let beat = 2; beatFrame(beat, look) < last; beat += 2) {
    const after = frame - beatFrame(beat, look), hit = beat % look.CUT === 0 ? 1 : 0.5;
    if (after > -1 && after < 8) value = after < 0 ? hit * (1 + after) : after < 4 ? hit * (1 - after / 8) : hit * (0.5 - (after - 4) / 8);
  }
  return value * look.GLITCH;
}

class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = this.gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: true });
    this.points = this.program(POINTS_VERTEX, FRAGMENT("tint"));
    this.lines = this.program(LINES_VERTEX, FRAGMENT("vec3(0.055, 0.647, 0.914)"));
    this.count = this.lineCount = 0;
    this.pointArray = gl.createVertexArray();
    this.lineArray = gl.createVertexArray();
    this.buffers = [gl.createBuffer(), gl.createBuffer(), gl.createBuffer()];
    this.angle = { x: 0, y: 0, z: 0, turn: -1.2, tilt: 0.35, zoom: Math.log(11) };  // free view of the 3D steps
    this.shot = null;  // view being framed for a keyframe
    this.look = null;
    this.path = null;
    this.frame = 1;
    this.size = 0.015;
    gl.enable(gl.DEPTH_TEST);
    this.bindMouse();
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  program(vertex, fragment) {
    const gl = this.gl, program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    return program;
  }

  // loads packed positions and colours sent by the server
  setPoints(data) {
    const gl = this.gl, n = data.byteLength / 16, xyz = new Float32Array(data, 0, n * 3);
    this.count = n;
    gl.bindVertexArray(this.pointArray);
    this.attribute(this.points, "position", 0, xyz, gl.FLOAT, false);
    this.attribute(this.points, "color", 1, new Uint8Array(data, n * 12), gl.UNSIGNED_BYTE, true, 4);
    const x = Float32Array.from({ length: n }, (_, i) => this.inside ? Math.log(Math.hypot(xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]) + 1e-6) : xyz[i * 3]).sort();
    this.range = [x[Math.floor(n * 0.02)], x[Math.floor(n * 0.98)]];
  }

  attribute(program, name, buffer, data, type, normalized, size = 3) {
    const gl = this.gl, place = gl.getAttribLocation(program, name);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[buffer]);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(place);
    gl.vertexAttribPointer(place, size, type, normalized, 0, 0);
  }

  // draws one small pyramid per camera and the path between them
  setCameras(cameras) {
    this.cameras = cameras;
    const lines = [];
    cameras.forEach((c, i) => {
      const right = cross(c.forward, c.up), s = 0.22, corner = (x, y) => add(add(add(c.position, c.forward, s * 1.4), right, x * s * 0.75), c.up, y * s * 0.75);
      const corners = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)];
      corners.forEach((p, k) => lines.push(...c.position, ...p, ...p, ...corners[(k + 1) % 4]));
      if (i) lines.push(...cameras[i - 1].position, ...c.position);
    });
    this.lineCount = lines.length / 3;
    this.gl.bindVertexArray(this.lineArray);
    this.attribute(this.lines, "position", 2, new Float32Array(lines), this.gl.FLOAT, false);
    const smooth = (key) => cameras.map((_, i) => {
      let sum = [0, 0, 0];
      for (let k = -2; k <= 2; k++) sum = add(sum, cameras[Math.min(cameras.length - 1, Math.max(0, i + k))][key]);
      return sum.map((v) => v / 5);
    });
    this.path = { position: smooth("position"), up: smooth("up"), forward: smooth("forward") };
  }

  // camera of the video at a frame, with the same cuts as blender.py
  videoCamera() {
    const last = this.cameras.length - 1, look = this.look, fov = this.cameras[0].fov;
    if (this.shot) return { ...viewCamera(this.shot), fov };
    if (look.CAMERA_MODE === "views" && look.VIEWS.length) return { ...viewCamera(new Path(look.VIEWS).at((this.frame - 1) / FPS)), fov };
    let at = (this.frame - 1) / 299 * last, near = 1;
    if (look.GLITCH) {
      let shot = 0;
      while (beatFrame((shot + 1) * look.CUT, look) <= this.frame) shot++;
      const start = beatFrame(shot * look.CUT, look), end = Math.min(beatFrame((shot + 1) * look.CUT, look), 301), t = (this.frame - start) / Math.max(1, end - 1 - start);
      at = shot * 0.382 % 1 * (last - 2) + 2 * t;
      near = this.inside ? 1 : 1 - 0.15 * t;
    }
    const i = Math.min(Math.floor(at), last - 1), t = at - i, get = (key) => mix(this.path[key][i], this.path[key][i + 1], t);
    return { position: get("position").map((v) => v * near), up: get("up"), forward: get("forward"), fov };
  }

  orbitCamera() {
    return { ...viewCamera(this.angle), fov: 0.8 };
  }

  draw() {
    const gl = this.gl, canvas = this.canvas, ratio = Math.min(devicePixelRatio, 2), video = this.mode === "video";
    const width = Math.round(canvas.clientWidth * ratio), height = Math.round(canvas.clientHeight * ratio);
    if (!width || !height || !this.count || (video && !this.look)) return;
    if (canvas.width !== width || canvas.height !== height) [canvas.width, canvas.height] = [width, height];
    const shape = video ? this.look.SIZE[0] / this.look.SIZE[1] : width / height;
    const w = Math.min(width, Math.round(height * shape)), h = Math.min(height, Math.round(width / shape)), left = Math.round((width - w) / 2), bottom = Math.round((height - h) / 2);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(...(video ? [0.035, 0.06, 0.09, 1] : [0, 0, 0, 1]));
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.SCISSOR_TEST);
    gl.viewport(left, bottom, w, h);
    gl.scissor(left, bottom, w, h);
    const ground = video ? this.look.BACKGROUND : "#000000";
    gl.clearColor(...[1, 3, 5].map((i) => parseInt(ground.slice(i, i + 2), 16) / 255), 1);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const camera = video ? this.videoCamera() : this.orbitCamera();
    const back = unit(camera.forward).map((v) => -v), right = unit(cross(camera.up, back)), up = cross(back, right), p = camera.position;
    const view = [right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0, -dot(right, p), -dot(up, p), -dot(back, p), 1];
    const f = 1 / Math.tan(camera.fov / 2), projection = [f * h / w, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.0005, -1, 0, 0, -0.1, 0];
    const look = this.look || {}, frames = frameCount(look), fade = Math.min(1, Math.max(0, (this.frame - frames * 0.85) / (frames * 0.15)));
    const values = {
      effect: look.EFFECT || 0, drift: look.DRIFT || 0, loose: look.LOOSE || 0, size: (look.PARTICLE || this.size) * (this.thin || 1),
      glitch: video ? glitchAt(this.frame, look) : 0, dissolve: video ? 0.8 * fade * fade * (3 - 2 * fade) : 0,
      seconds: this.frame / FPS, stepNo: Math.floor(this.frame / 2), height: h, crop: this.crop || 0, plain: this.plain ?? 1, inside: video && this.inside ? 1 : 0,
    };
    gl.useProgram(this.points);
    this.matrices(this.points, view, projection);
    for (const [name, value] of Object.entries(values)) gl.uniform1f(gl.getUniformLocation(this.points, name), value);
    gl.uniform3fv(gl.getUniformLocation(this.points, "right"), right);
    gl.uniform2fv(gl.getUniformLocation(this.points, "range"), this.range);
    gl.bindVertexArray(this.pointArray);
    gl.drawArrays(gl.POINTS, 0, this.count);
    if (this.mode === "cameras") {
      gl.useProgram(this.lines);
      this.matrices(this.lines, view, projection);
      gl.bindVertexArray(this.lineArray);
      gl.drawArrays(gl.LINES, 0, this.lineCount);
    }
  }

  matrices(program, view, projection) {
    this.gl.uniformMatrix4fv(this.gl.getUniformLocation(program, "view"), false, view);
    this.gl.uniformMatrix4fv(this.gl.getUniformLocation(program, "projection"), false, projection);
  }

  // turns the current video camera into a view that can be moved around
  frameShot() {
    const c = this.videoCamera(), f = unit(c.forward), distance = this.inside ? 0.5 : Math.max(0.5, -dot(c.position, f)), target = add(c.position, f, distance);
    return { x: target[0], y: target[1], z: target[2], turn: Math.atan2(-f[1], -f[0]), tilt: Math.asin(-f[2]), zoom: Math.log(distance) };
  }

  // distance from the video camera to the closest photo
  photoGap() {
    const p = this.videoCamera().position;
    return Math.min(...this.cameras.map((c) => Math.hypot(...c.position.map((v, i) => v - p[i]))));
  }

  // drag turns, right or shift drag slides, wheel zooms
  bindMouse() {
    const change = (edit) => {
      if (this.mode === "video" && !(this.look && this.look.CAMERA_MODE === "views")) return;
      if (this.mode === "video" && !this.shot) this.shot = this.frameShot();
      const view = this.mode === "video" ? this.shot : this.angle;
      edit(view);
      this.draw();
      if (this.mode === "video" && this.onShot) this.onShot(view);
    };
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    this.canvas.addEventListener("pointerdown", (e) => this.canvas.setPointerCapture(e.pointerId));
    this.canvas.addEventListener("pointermove", (e) => {
      if (!e.buttons) return;
      change((v) => {
        if (e.buttons === 2 || e.shiftKey) {
          const back = viewCamera(v).forward.map((c) => -c), right = unit(cross([0, 0, 1], back)), up = cross(back, right), scale = (this.inside && this.mode === "video" ? 4 : Math.exp(v.zoom)) / this.canvas.clientHeight;
          [v.x, v.y, v.z] = add(add([v.x, v.y, v.z], right, -e.movementX * scale), up, e.movementY * scale);
        } else {
          v.turn -= e.movementX * 0.006;
          v.tilt = Math.min(1.5, Math.max(-1.5, v.tilt + e.movementY * 0.006));
        }
      });
    });
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      change((v) => {
        if (this.inside && this.mode === "video") [v.x, v.y, v.z] = add([v.x, v.y, v.z], viewCamera(v).forward, -e.deltaY * 0.002);  // walks instead of zooming
        else v.zoom = Math.min(4, Math.max(-0.7, v.zoom + e.deltaY * 0.001));
      });
    }, { passive: false });
  }
}
