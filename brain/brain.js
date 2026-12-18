/* The shared brain, browser/Node runtime.
   ONE network (194 -> 256 -> 256 -> 65) that plays both Reversi and Air Hockey.
     input  [is_reversi, is_hockey, 192 game features]   output [64 action logits, 1 value]
   Weights come from brain/weights.json (written by brain/train/train.py). */
(function (root) {
  "use strict";
  const IN = 194, OUT = 65;
  const DIRS = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];
  const HK = { W: 400, H: 700, MR: 30, PR: 16, GOAL: 62, VMAX: 700, SMOOTH: 0.5, SKIP: 3 };

  function f16(h) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    if (e === 0) return s * m * Math.pow(2, -24);
    if (e === 31) return m ? NaN : s * Infinity;
    return s * (1 + m / 1024) * Math.pow(2, e - 15);
  }
  function b64bytes(s) {
    if (typeof atob === "function") { const t = atob(s), u = new Uint8Array(t.length); for (let i = 0; i < t.length; i++) u[i] = t.charCodeAt(i); return u; }
    return new Uint8Array(Buffer.from(s, "base64"));
  }

  class Net {
    constructor(json) {
      if (json.format !== "brain-mlp-v1" || json.in !== IN || json.out !== OUT) throw new Error("unsupported brain format");
      const u = b64bytes(json.data), dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
      let o = 0; this.p = {}; this.meta = json.meta || {};
      for (const k of ["W1", "b1", "W2", "b2", "W3", "b3"]) {
        const n = json.shapes[k].reduce((a, b) => a * b, 1), a = new Float32Array(n);
        for (let i = 0; i < n; i++, o += 2) a[i] = f16(dv.getUint16(o, true));
        this.p[k] = a;
      }
      this.hid = json.hid; this.h1 = new Float32Array(this.hid); this.h2 = new Float32Array(this.hid); this.out = new Float32Array(OUT);
    }
    /** x: Float32Array(194) -> Float32Array(65) (reused buffer; copy if you keep it) */
    forward(x) {
      const { W1, b1, W2, b2, W3, b3 } = this.p, H = this.hid, h1 = this.h1, h2 = this.h2, out = this.out;
      h1.set(b1);
      for (let i = 0; i < IN; i++) { const v = x[i]; if (v === 0) continue; const r = i * H; for (let j = 0; j < H; j++) h1[j] += v * W1[r + j]; }
      for (let j = 0; j < H; j++) if (h1[j] < 0) h1[j] = 0;
      h2.set(b2);
      for (let i = 0; i < H; i++) { const v = h1[i]; if (v === 0) continue; const r = i * H; for (let j = 0; j < H; j++) h2[j] += v * W2[r + j]; }
      for (let j = 0; j < H; j++) if (h2[j] < 0) h2[j] = 0;
      out.set(b3);
      for (let i = 0; i < H; i++) { const v = h2[i]; if (v === 0) continue; const r = i * OUT; for (let j = 0; j < OUT; j++) out[j] += v * W3[r + j]; }
      return out;
    }
  }

  /* ------------------------------------------------------------ Reversi ----
     board: array(64) of null | 0 | 1 (same as reversi/index.html). */
  function flipsOf(b, i, p) {
    const r = (i / 8) | 0, c = i % 8, out = [];
    if (b[i] !== null) return out;
    for (const [dr, dc] of DIRS) {
      const line = []; let rr = r + dr, cc = c + dc;
      while (rr >= 0 && rr < 8 && cc >= 0 && cc < 8 && b[rr * 8 + cc] === 1 - p) { line.push(rr * 8 + cc); rr += dr; cc += dc; }
      if (line.length && rr >= 0 && rr < 8 && cc >= 0 && cc < 8 && b[rr * 8 + cc] === p) out.push(...line);
    }
    return out;
  }
  function legalMoves(b, p) { const o = []; for (let i = 0; i < 64; i++) if (flipsOf(b, i, p).length) o.push(i); return o; }
  function reversiObs(b, p, x) {
    x = x || new Float32Array(IN); x.fill(0); x[0] = 1;
    for (let i = 0; i < 64; i++) { if (b[i] === p) x[2 + i] = 1; else if (b[i] === 1 - p) x[66 + i] = 1; }
    for (const m of legalMoves(b, p)) x[130 + m] = 1;
    return x;
  }
  function applyMove(b, m, p) { const nb = b.slice(); for (const k of flipsOf(b, m, p)) nb[k] = p; nb[m] = p; return nb; }
  /** Policy probabilities over legal moves for player p to move. */
  function reversiPolicy(net, b, p, temp) {
    const o = net.forward(reversiObs(b, p)), mv = legalMoves(b, p), pr = new Array(64).fill(0);
    if (!mv.length) return { moves: mv, probs: pr, value: o[64] };
    let mx = -Infinity; for (const m of mv) mx = Math.max(mx, o[m]);
    let s = 0; for (const m of mv) { pr[m] = Math.exp((o[m] - mx) / (temp || 1)); s += pr[m]; }
    for (const m of mv) pr[m] /= s;
    return { moves: mv, probs: pr, value: o[64] };
  }
  /** value of position b for player p to move, from p's point of view (the network's value head) */
  function reversiValue(net, b, p) { return net.forward(reversiObs(b, p))[64]; }
  /** level 0: sampled policy + some blunders, 1: best policy move, 2: 2-ply search with the value head */
  function reversiChoose(net, b, p, level, rnd) {
    rnd = rnd || Math.random;
    const { moves, probs } = reversiPolicy(net, b, p, 1);
    if (!moves.length) return -1;
    if (level <= 0) {
      if (rnd() < 0.25) return moves[(rnd() * moves.length) | 0];
      let u = rnd(), acc = 0; for (const m of moves) { acc += probs[m]; if (u < acc) return m; } return moves[moves.length - 1];
    }
    if (level === 1) { let best = moves[0]; for (const m of moves) if (probs[m] > probs[best]) best = m; return best; }
    return reversiSearch(net, b, p, probs, moves);
  }
  /* 2-ply: my move, opponent's best reply by value, evaluate with value head. Policy prior breaks ties. */
  function reversiSearch(net, b, p, probs, moves) {
    let best = moves[0], bs = -Infinity;
    for (const m of moves) {
      const nb = applyMove(b, m, p), reply = legalMoves(nb, 1 - p);
      let v;
      if (!reply.length) {
        const mine = legalMoves(nb, p);
        if (!mine.length) { let d = 0; for (const c of nb) d += c === p ? 1 : c === 1 - p ? -1 : 0; v = d > 0 ? 1 : d < 0 ? -1 : 0; }
        else v = reversiValue(net, nb, p);
      } else { v = Infinity; for (const r of reply) { const nb2 = applyMove(nb, r, 1 - p); const w = -reversiValue(net, nb2, 1 - p); /* from p's view */ if (w < v) v = w; } }
      const s = v + 0.05 * probs[m];
      if (s > bs) { bs = s; best = m; }
    }
    return best;
  }

  /* ------------------------------------------------------------ Hockey ----
     Everything is seen from the player's own side: own goal at the bottom, attacking upward.
     Player 0 (top of the screen) sees the world rotated by 180 degrees. */
  function hockeyObs(m, puck, serveT, p, x) {
    x = x || new Float32Array(IN); x.fill(0); x[1] = 1;
    const W = HK.W, H = HK.H, v = (a) => (p === 1 ? a : -a), px = (a) => (p === 1 ? a : W - a), py = (a) => (p === 1 ? a : H - a);
    const me = m[p], op = m[1 - p];
    const mx = px(me.x), my = py(me.y), mvx = v(me.vx), mvy = v(me.vy);
    const ox = px(op.x), oy = py(op.y), ovx = v(op.vx), ovy = v(op.vy);
    const qx = px(puck.x), qy = py(puck.y), qvx = v(puck.vx), qvy = v(puck.vy);
    const f = [(mx - 200) / 200, (my - 350) / 350, mvx / 1000, mvy / 1000,
      (ox - 200) / 200, (oy - 350) / 350, ovx / 1000, ovy / 1000,
      (qx - 200) / 200, (qy - 350) / 350, qvx / 1000, qvy / 1000,
      (qx - mx) / 400, (qy - my) / 700, (qx - ox) / 400, (qy - oy) / 700,
      serveT > 0 ? 1 : 0, qy > 350 ? 1 : 0];
    for (let i = 0; i < f.length; i++) x[2 + i] = f[i];
    return x;
  }
  /** Returns {dx,dy} in WORLD coordinates in [-1,1] (direction the mallet should move). */
  function hockeyAction(net, m, puck, serveT, p, eps, rnd) {
    rnd = rnd || Math.random;
    const o = net.forward(hockeyObs(m, puck, serveT, p));
    let a = 0; for (let i = 1; i < 9; i++) if (o[i] > o[a]) a = i;
    if (eps && rnd() < eps) a = (rnd() * 9) | 0;
    let dx = (a % 3) - 1, dy = ((a / 3) | 0) - 1;
    if (p === 0) { dx = -dx; dy = -dy; }
    return { dx, dy, a };
  }

  const api = { IN, OUT, HK, Net, legalMoves, flipsOf, applyMove, reversiObs, reversiPolicy, reversiValue, reversiChoose, hockeyObs, hockeyAction,
    load: async (url) => new Net(await (await fetch(url)).json()) };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Brain = api;
})(typeof self !== "undefined" ? self : this);
