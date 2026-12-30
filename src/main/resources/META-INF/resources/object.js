// A thing in space, made of small soft spots of colour ("Gaussian splats"), above the print that it came from. No library: WebGL 2 and a worker that sorts.
const SPOT = 32, WIDE = 2048, FIELD = 0.62; // the angle that the camera sees, up and down

const VERTEX = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D;
uniform usampler2D spots; uniform mat4 view; uniform vec2 focal, screen; uniform float rise, red, count, flatness; uniform vec4 onto; uniform vec3 low;
in vec2 corner; in uint which; out vec4 colour; out vec2 at;
void main() {
    ivec2 place = ivec2(int(which % ${WIDE / 2}u) * 2, int(which / ${WIDE / 2}u));
    uvec4 a = texelFetch(spots, place, 0), b = texelFetch(spots, place + ivec2(1, 0), 0);
    vec3 p = uintBitsToFloat(a.xyz);
    vec2 c0 = unpackHalf2x16(b.x), c1 = unpackHalf2x16(b.y), c2 = unpackHalf2x16(b.z);
    mat3 spread = mat3(c0.x, c0.y, c1.x, c0.y, c1.y, c2.x, c1.x, c2.x, c2.y) / 65536.0;
    // on the paper it is flat, and as large as it is in the picture
    float own = fract(sin(float(which) * 12.9898) * 43758.5453), up = smoothstep(0.0, 1.0, clamp(rise * 1.35 - 0.35 * own, 0.0, 1.0));
    vec3 paper = vec3((p.xy - onto.xy) * onto.zw, p.z * flatness);
    mat3 m = mat3(mix(onto.z, 1.0, up), 0, 0, 0, mix(onto.w, 1.0, up), 0, 0, 0, mix(flatness, 1.0, up));
    p = mix(paper + low, p, up);
    vec4 seen = view * vec4(p, 1.0);
    gl_Position = vec4(0, 0, 2, 1);
    if (seen.z > -0.05) return;
    mat3 turn = mat3(view) * m; mat3 s = turn * spread * transpose(turn);
    float z = -seen.z;
    mat3x2 j = mat3x2(focal.x / z, 0, 0, focal.y / z, focal.x * seen.x / (z * z), focal.y * seen.y / (z * z));
    mat2 flat2 = j * s * transpose(j); flat2[0][0] += 0.15; flat2[1][1] += 0.15;
    float middle = 0.5 * (flat2[0][0] + flat2[1][1]), far = length(vec2(0.5 * (flat2[0][0] - flat2[1][1]), flat2[0][1]));
    float one = middle + far, two = max(middle - far, 0.05);
    vec2 way = abs(flat2[0][1]) < 1e-6 ? (flat2[0][0] >= flat2[1][1] ? vec2(1, 0) : vec2(0, 1)) : normalize(vec2(flat2[0][1], one - flat2[0][0]));
    vec2 major = min(sqrt(2.0 * one), 700.0) * way, minor = min(sqrt(2.0 * two), 700.0) * vec2(way.y, -way.x);
    vec4 c = vec4((uvec4(b.w) >> uvec4(0, 8, 16, 24)) & 255u) / 255.0;
    // it comes up like a print in the developer: first the dark parts, in red light
    float light = dot(c.rgb, vec3(0.3, 0.6, 0.1)), wet = smoothstep(0.0, 0.25, count * 1.25 - 0.6 * light - 0.4 * own);
    colour = vec4(mix(c.rgb, vec3(0.16, 0.02, 0.01) + light * vec3(0.95, 0.2, 0.12), red), c.a * wet);
    at = corner;
    vec2 middle2 = vec2(focal.x * seen.x, focal.y * seen.y) / z;
    gl_Position = vec4((middle2 + corner.x * major + corner.y * minor) * 2.0 / screen, 0, 1);
}`;
const FRAGMENT = `#version 300 es
precision highp float; in vec4 colour; in vec2 at; out vec4 o;
void main() { float d = dot(at, at); if (d > 4.0) discard; float a = exp(-d) * colour.a; o = vec4(colour.rgb * a, a); }`;
const PAPER = `#version 300 es
precision highp float; uniform mat4 view; uniform vec2 focal, screen, size; uniform float lie, floor0; in vec2 corner; out vec2 uv;
void main() {
    // stands behind the thing first, then lies down under it
    float a = lie * 1.5707963; vec2 c = corner * 0.25; uv = vec2(c.x + 0.5, 0.5 - c.y);
    vec3 p = vec3(c.x * size.x, c.y * size.y, 0); p = vec3(p.x, p.y * cos(a), p.z - p.y * sin(a)); p.y += floor0 * lie;
    vec4 seen = view * vec4(p, 1.0);
    gl_Position = vec4(focal * seen.xy * 2.0 / screen, 0, -seen.z);
}`;
const PRINT = `#version 300 es
precision highp float; uniform sampler2D print; uniform float lie, red; uniform vec4 under; in vec2 uv; out vec4 o;
void main() {
    vec3 c = texture(print, uv).rgb; float light = dot(c, vec3(0.3, 0.6, 0.1));
    c = mix(c, vec3(0.12, 0.015, 0.01) + light * vec3(0.8, 0.13, 0.07), red);
    vec2 d = (uv - under.xy) / under.zw; float shade = 0.62 * exp(-1.6 * dot(d, d)) * lie; // the shadow of the thing
    vec2 e = min(uv, 1.0 - uv); float edge = smoothstep(0.0, 0.004, min(e.x, e.y));
    o = vec4(c * mix(1.0, 0.5, lie) * (1.0 - shade), 1.0) * edge;
}`;
const SORT = `let xyz, count; onmessage = e => {
    if (e.data.xyz) { xyz = e.data.xyz; count = xyz.length / 3; return; }
    const [x, y, z] = e.data.way, far = new Int32Array(count); let least = 1 / 0, most = -1 / 0; const depth = new Float32Array(count);
    for (let i = 0; i < count; i++) { const d = depth[i] = xyz[3 * i] * x + xyz[3 * i + 1] * y + xyz[3 * i + 2] * z; if (d < least) least = d; if (d > most) most = d; }
    const by = 65535 / (most - least || 1), many = new Uint32Array(65537);
    for (let i = 0; i < count; i++) many[(far[i] = (depth[i] - least) * by | 0) + 1]++;
    for (let i = 1; i < 65537; i++) many[i] += many[i - 1];
    const order = new Uint32Array(count); for (let i = 0; i < count; i++) order[many[far[i]]++] = i;
    postMessage(order, [order.buffer]);
};`;

/** 16-bit floats, for the texture. */
const half = (() => {
    const f = new Float32Array(1), u = new Uint32Array(f.buffer);
    return v => { f[0] = v; const x = u[0], s = x >> 16 & 0x8000, e = (x >> 23 & 255) - 112; return e <= 0 ? s : e > 30 ? s | 0x7bff : s | e << 10 | x >> 13 & 0x3ff; };
})();

/** The file has -y up and the front to -z; here y is up and the front looks at you. Gives what the GPU needs, and where the thing ends. */
export function unpack(buffer) {
    const count = buffer.byteLength / SPOT | 0, f = new Float32Array(buffer), b = new Uint8Array(buffer), high = Math.ceil(count / (WIDE / 2));
    const data = new Uint32Array(WIDE * high * 4), floats = new Float32Array(data.buffer), xyz = new Float32Array(3 * count), solid = [[], [], []];
    for (let i = 0; i < count; i++) {
        const at = 8 * i, p = [f[at], -f[at + 1], -f[at + 2]];
        floats.set(p, at); xyz.set(p, 3 * i);
        if (b[32 * i + 27] > 60 && i % 7 === 0) p.forEach((v, axis) => solid[axis].push(v));
        const [w, x, y, z] = [0, 1, 2, 3].map(j => (b[32 * i + 28 + j] - 128) / 128), n = 1 / (w * w + x * x + y * y + z * z), [sx, sy, sz] = [f[at + 3], f[at + 4], f[at + 5]];
        const r = [(1 - 2 * n * (y * y + z * z)) * sx, 2 * n * (x * y - w * z) * sy, 2 * n * (x * z + w * y) * sz,
            -2 * n * (x * y + w * z) * sx, -(1 - 2 * n * (x * x + z * z)) * sy, -2 * n * (y * z - w * x) * sz,
            -2 * n * (x * z - w * y) * sx, -2 * n * (y * z + w * x) * sy, -(1 - 2 * n * (x * x + y * y)) * sz];
        const s = (a, c) => half(65536 * (r[3 * a] * r[3 * c] + r[3 * a + 1] * r[3 * c + 1] + r[3 * a + 2] * r[3 * c + 2]));
        data[at + 4] = s(0, 0) | s(0, 1) << 16; data[at + 5] = s(0, 2) | s(1, 1) << 16; data[at + 6] = s(1, 2) | s(2, 2) << 16;
        data[at + 7] = b[32 * i + 24] | b[32 * i + 25] << 8 | b[32 * i + 26] << 16 | b[32 * i + 27] << 24;
    }
    const ends = solid.map(v => { v.sort((a, c) => a - c); return v.length ? [v[v.length * .003 | 0], v[v.length * .997 | 0]] : [-.5, .5]; });
    return {count, data, high, xyz, ends};
}

/**
 * Shows it on a canvas. {@code box}: where the thing was in the picture, as left, top, right, bottom from 0 to 1.
 * Returns {stop, play}: play() lets it rise from the paper again. play(seconds, each) also turns it around once in so many seconds after that, and calls
 * each(time) after every picture, until that says false.
 */
export function show(canvas, buffer, picture, box, calm) {
    const gl = canvas.getContext('webgl2', {antialias: false, premultipliedAlpha: true, preserveDrawingBuffer: false});
    if (!gl) throw new Error('This browser has no WebGL 2.');
    const {count, data, high, xyz, ends} = unpack(buffer);
    const program = (v, f) => {
        const p = gl.createProgram();
        for (const [type, text] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(p, s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); }
        gl.bindAttribLocation(p, 0, 'corner'); gl.bindAttribLocation(p, 1, 'which'); gl.linkProgram(p);
        const at = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const {name} = gl.getActiveUniform(p, i); at[name] = gl.getUniformLocation(p, name); }
        return {p, at};
    };
    const spots = program(VERTEX, FRAGMENT), paper = program(PAPER, PRINT), corners = gl.createBuffer(), order = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, corners); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-2, -2, 2, -2, 2, 2, -2, 2]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, order); gl.bufferData(gl.ARRAY_BUFFER, 4 * count, gl.DYNAMIC_DRAW); gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(1, 1);
    const texture = (unit, fill) => { const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); for (const [k, v] of [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_MIN_FILTER, unit ? gl.LINEAR_MIPMAP_LINEAR : gl.NEAREST], [gl.TEXTURE_MAG_FILTER, unit ? gl.LINEAR : gl.NEAREST]]) gl.texParameteri(gl.TEXTURE_2D, k, v); fill(); };
    texture(0, () => gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, WIDE, high, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, data));
    texture(1, () => { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, picture); gl.generateMipmap(gl.TEXTURE_2D); });
    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE_MINUS_DST_ALPHA, gl.ONE); // from the front to the back

    const worker = new Worker(URL.createObjectURL(new Blob([SORT], {type: 'text/javascript'}))); let busy = true, sorted = false, last = [9, 9, 9];
    worker.onmessage = e => { gl.bindBuffer(gl.ARRAY_BUFFER, order); gl.bufferSubData(gl.ARRAY_BUFFER, 0, e.data); busy = false; sorted = true; };
    worker.postMessage({xyz}); worker.postMessage({way: last = [0, 0, -1]});

    // the paper is as large as makes the thing on it as large as the thing in space
    const [[x0, x1], [y0, y1], [z0, z1]] = ends, ratio = picture.naturalWidth / picture.naturalHeight, tall = Math.max((y1 - y0) / Math.max(.05, box[3] - box[1]), (x1 - x0) / Math.max(.05, box[2] - box[0]) / ratio), size = [tall * ratio, tall];
    const onto = [(x0 + x1) / 2, (y0 + y1) / 2, (box[2] - box[0]) * size[0] / (x1 - x0 || 1), (box[3] - box[1]) * size[1] / (y1 - y0 || 1)];
    const low = [((box[0] + box[2]) / 2 - .5) * size[0], (.5 - (box[1] + box[3]) / 2) * size[1], .004];
    const under = [(x0 + x1) / 2 / size[0] + .5, .5 + (z0 + z1) / 2 / size[1], Math.max(.02, .62 * (x1 - x0) / size[0]), Math.max(.02, .62 * (z1 - z0) / size[1])];
    const whole = Math.hypot(x1 - x0, y1 - y0, z1 - z0), fits = whole * .5 / Math.sin(FIELD / 2) * 1.02;
    let yaw = 0, pitch = 0, near = 1, spin = 0, held = null, began = null, touched = false, frame, gone = false, round = 0, each = null; const fingers = new Map();

    const ease = t => t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t), mix = (a, b, t) => a + (b - a) * t;
    function draw(now) {
        if (gone) return;
        frame = requestAnimationFrame(draw);
        const density = Math.min(devicePixelRatio, 2), w = Math.round(canvas.clientWidth * density), h = Math.round(canvas.clientHeight * density);
        if (!w || !h || !sorted) return;
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
        began ??= now;
        const t = calm && !each ? 99 : (now - began) / 1000, rise = ease((t - 1) / 2.4), lie = ease((t - 1) / 2), red = 1 - ease((t - 3.1) / 1.4),
            comes = ease((t - 1.3) / 1.7); // only when the paper falls back, since the painter may have moved the thing
        if (each) { spin = 0; yaw = 2 * Math.PI * ease((t - 3.4) / round); } else if (!held && !touched && t > 3.4 && !calm) spin = mix(spin, .0075, .02); else if (touched) spin *= .94;
        yaw += spin; canvas.dataset.time = t.toFixed(2);
        // first the paper fills the canvas, then the camera goes to where it sees all of the thing
        const start = Math.min(size[1] / 2 / Math.tan(FIELD / 2), size[0] / 2 / Math.tan(FIELD / 2) / (w / h)), away = mix(start, fits * Math.max(1, h / w), rise) * mix(1, near, rise);
        const look = [mix(0, (x0 + x1) / 2, rise), mix(0, (y0 + y1) / 2, rise), mix(0, (z0 + z1) / 2, rise)], up = mix(0, .3, rise) + pitch;
        const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(up), sp = -Math.sin(up);
        const r = [cy, 0, -sy, sy * sp, cp, cy * sp, sy * cp, -sp, cy * cp]; // right, up, back
        const view = [r[0], r[3], r[6], 0, r[1], r[4], r[7], 0, r[2], r[5], r[8], 0, ...[0, 1, 2].map(k => -(r[3 * k] * look[0] + r[3 * k + 1] * look[1] + r[3 * k + 2] * look[2]) - (k === 2 ? away : 0)), 1];
        const way = [-r[6], -r[7], -r[8]];
        if (!busy && way[0] * last[0] + way[1] * last[1] + way[2] * last[2] < .9995) { busy = true; worker.postMessage({way: last = way}); }
        const focal = h / 2 / Math.tan(FIELD / 2);
        gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
        gl.useProgram(spots.p); let u = spots.at;
        gl.uniform1i(u.spots, 0); gl.uniformMatrix4fv(u.view, false, view); gl.uniform2f(u.focal, focal, focal); gl.uniform2f(u.screen, w, h); gl.uniform1f(u.rise, rise); gl.uniform1f(u.red, red); gl.uniform1f(u.count, comes); gl.uniform1f(u.flatness, .02);
        gl.uniform4fv(u.onto, onto); gl.uniform3fv(u.low, low); gl.enableVertexAttribArray(1); gl.drawArraysInstanced(gl.TRIANGLE_FAN, 0, 4, count);
        gl.useProgram(paper.p); u = paper.at; gl.disableVertexAttribArray(1); gl.vertexAttribI4ui(1, 0, 0, 0, 0);
        gl.uniform1i(u.print, 1); gl.uniformMatrix4fv(u.view, false, view); gl.uniform2f(u.focal, focal, focal); gl.uniform2f(u.screen, w, h); gl.uniform2fv(u.size, size); gl.uniform1f(u.lie, lie); gl.uniform1f(u.floor0, y0); gl.uniform1f(u.red, red * ease(t / .5)); gl.uniform4fv(u.under, under);
        gl.drawArrays(gl.TRIANGLE_FAN, 0, 4);
        if (each && !each(t)) each = null;
    }
    // turn it with the mouse, a finger or the arrow keys; two fingers or the wheel come closer
    const turn = (dx, dy) => { yaw -= dx * .008; pitch = Math.min(1.15, Math.max(-.3, pitch + dy * .006)); }, closer = by => { near = Math.min(2.2, Math.max(.35, near * by)); };
    const hears = {
        pointerdown: e => { canvas.setPointerCapture(e.pointerId); fingers.set(e.pointerId, [e.clientX, e.clientY]); held = true; touched = true; spin = 0; canvas.focus(); },
        pointermove: e => {
            const was = fingers.get(e.pointerId); if (!was) return;
            const apart = () => { const [a, b] = [...fingers.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); }, before = fingers.size > 1 ? apart() : 0;
            fingers.set(e.pointerId, [e.clientX, e.clientY]);
            if (before) closer(before / Math.max(1, apart())); else { const dx = e.clientX - was[0]; turn(dx, e.clientY - was[1]); spin = -dx * .002; }
        },
        pointerup: e => { fingers.delete(e.pointerId); held = fingers.size || null; }, pointercancel: e => { fingers.delete(e.pointerId); held = fingers.size || null; },
        wheel: e => { e.preventDefault(); closer(Math.exp(e.deltaY * .001)); },
        keydown: e => { const by = {ArrowLeft: [-12, 0], ArrowRight: [12, 0], ArrowUp: [0, 12], ArrowDown: [0, -12]}[e.key]; if (by) { e.preventDefault(); e.stopPropagation(); touched = true; spin = 0; turn(...by); } else if (e.key === '+' || e.key === '-') { closer(e.key === '+' ? .9 : 1.1); } },
    };
    for (const [name, f] of Object.entries(hears)) canvas.addEventListener(name, f, {passive: false});
    frame = requestAnimationFrame(draw);
    return {
        play(seconds = 0, tell = null) { round = seconds; each = tell; began = null; yaw = pitch = spin = 0; near = 1; touched = false; },
        stop() { gone = true; cancelAnimationFrame(frame); worker.terminate(); for (const [name, f] of Object.entries(hears)) canvas.removeEventListener(name, f); gl.getExtension('WEBGL_lose_context')?.loseContext(); },
    };
}
