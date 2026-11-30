// Inference + MCTS for the trained Connect Four network, in plain JS.
// Runs inside a Web Worker in the demo, and under Node for the parity test.
// BatchNorm is folded into the convolutions by scripts/export_web.py.
const ROWS = 6, COLS = 7, CELLS = 42;

function b64ToF32(s) {
  const bin = typeof atob === "function" ? atob(s) : Buffer.from(s, "base64").toString("binary");
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Float32Array(u8.buffer);
}

function makeNet(json) {
  const T = {};
  for (const [k, v] of Object.entries(json.tensors)) T[k] = { shape: v.shape, d: b64ToF32(v.data) };
  const C = json.cfg.channels, B = json.cfg.blocks;
  const pad = new Float32Array(Math.max(C, 2) * 8 * 9);

  // 3x3 conv, stride 1, zero padding 1, plus bias. x: [cin*42] -> [cout*42]
  function conv3(x, cin, w, b, cout) {
    pad.fill(0, 0, cin * 72);
    for (let c = 0; c < cin; c++)
      for (let y = 0; y < ROWS; y++)
        for (let xx = 0; xx < COLS; xx++) pad[c * 72 + (y + 1) * 9 + xx + 1] = x[c * CELLS + y * COLS + xx];
    const out = new Float32Array(cout * CELLS);
    for (let o = 0; o < cout; o++) {
      const ob = o * CELLS;
      for (let i = 0; i < CELLS; i++) out[ob + i] = b[o];
      for (let c = 0; c < cin; c++) {
        const wb = (o * cin + c) * 9, pb = c * 72;
        for (let ky = 0; ky < 3; ky++)
          for (let kx = 0; kx < 3; kx++) {
            const wv = w[wb + ky * 3 + kx];
            if (wv === 0) continue;
            for (let y = 0; y < ROWS; y++) {
              const src = pb + (y + ky) * 9 + kx, dst = ob + y * COLS;
              for (let xx = 0; xx < COLS; xx++) out[dst + xx] += wv * pad[src + xx];
            }
          }
      }
    }
    return out;
  }
  function conv1(x, cin, w, b, cout) {
    const out = new Float32Array(cout * CELLS);
    for (let o = 0; o < cout; o++)
      for (let i = 0; i < CELLS; i++) {
        let s = b[o];
        for (let c = 0; c < cin; c++) s += w[o * cin + c] * x[c * CELLS + i];
        out[o * CELLS + i] = s;
      }
    return out;
  }
  function linear(x, w, b, nout) {
    const nin = x.length, out = new Float32Array(nout);
    for (let o = 0; o < nout; o++) {
      let s = b[o];
      for (let i = 0; i < nin; i++) s += w[o * nin + i] * x[i];
      out[o] = s;
    }
    return out;
  }
  const relu = (a) => { for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0; return a; };

  // planes: Float32Array(84) = [side-to-move stones, opponent stones], row 0 = bottom
  function forward(planes) {
    let h = relu(conv3(planes, 2, T["stem.w"].d, T["stem.b"].d, C));
    for (let i = 0; i < B; i++) {
      const y = relu(conv3(h, C, T[`block${i}.c1.w`].d, T[`block${i}.c1.b`].d, C));
      const z = conv3(y, C, T[`block${i}.c2.w`].d, T[`block${i}.c2.b`].d, C);
      for (let j = 0; j < z.length; j++) z[j] += h[j];
      h = relu(z);
    }
    const p = relu(conv1(h, C, T["p_conv.w"].d, T["p_conv.b"].d, 2));
    const logits = linear(p, T["p_fc.w"].d, T["p_fc.b"].d, COLS);
    const v = relu(conv1(h, C, T["v_conv.w"].d, T["v_conv.b"].d, 1));
    const v1 = relu(linear(v, T["v_fc1.w"].d, T["v_fc1.b"].d, 64));
    const value = Math.tanh(linear(v1, T["v_fc2.w"].d, T["v_fc2.b"].d, 1)[0]);
    return { logits, value };
  }
  return { forward };
}

// ---- game: board[r*7+c] in {0 empty, 1, 2}; r = 0 is the bottom row
function newGame() { return { board: new Int8Array(CELLS), heights: new Int8Array(COLS), toMove: 1, moves: 0, winner: 0 }; }
function cloneGame(g) { return { board: g.board.slice(), heights: g.heights.slice(), toMove: g.toMove, moves: g.moves, winner: g.winner }; }
function legalMoves(g) { const m = []; if (g.winner) return m; for (let c = 0; c < COLS; c++) if (g.heights[c] < ROWS) m.push(c); return m; }
function wins(g, r, c) {
  const p = g.board[r * COLS + c];
  for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
    let n = 1;
    for (const s of [1, -1]) {
      let rr = r + dr * s, cc = c + dc * s;
      while (rr >= 0 && rr < ROWS && cc >= 0 && cc < COLS && g.board[rr * COLS + cc] === p) { n++; rr += dr * s; cc += dc * s; }
    }
    if (n >= 4) return true;
  }
  return false;
}
function play(g, c) {
  const r = g.heights[c]++;
  g.board[r * COLS + c] = g.toMove;
  g.moves++;
  if (wins(g, r, c)) g.winner = g.toMove;
  else if (g.moves === CELLS) g.winner = -1; // draw
  g.toMove = 3 - g.toMove;
  return r;
}
function encode(g) {
  const x = new Float32Array(2 * CELLS);
  for (let i = 0; i < CELLS; i++) {
    if (g.board[i] === g.toMove) x[i] = 1;
    else if (g.board[i] !== 0) x[CELLS + i] = 1;
  }
  return x;
}

function evaluate(net, g) {
  const { logits, value } = net.forward(encode(g));
  const legal = legalMoves(g);
  let mx = -Infinity;
  for (const c of legal) mx = Math.max(mx, logits[c]);
  const P = new Float32Array(COLS);
  let s = 0;
  for (const c of legal) { P[c] = Math.exp(logits[c] - mx); s += P[c]; }
  for (const c of legal) P[c] /= s;
  return { P, value };
}

// PUCT search, same constants as training (c_puct = 1.5, no root noise at play time)
function search(net, root, sims, onProgress) {
  const mk = (g) => ({ g, P: null, N: new Float32Array(COLS), W: new Float32Array(COLS), kids: {} });
  const rootNode = mk(cloneGame(root));
  const ev = evaluate(net, rootNode.g);
  rootNode.P = ev.P;
  for (let s = 0; s < sims; s++) {
    let node = rootNode; const path = []; let v;
    for (;;) {
      let tot = 0; for (let a = 0; a < COLS; a++) tot += node.N[a];
      let best = -1, bs = -Infinity;
      for (let a = 0; a < COLS; a++) {
        if (node.P[a] === 0) continue;
        const q = node.N[a] > 0 ? node.W[a] / node.N[a] : 0;
        const u = 1.5 * node.P[a] * Math.sqrt(tot + 1) / (1 + node.N[a]);
        if (q + u > bs) { bs = q + u; best = a; }
      }
      path.push([node, best]);
      let child = node.kids[best];
      if (!child) { const g2 = cloneGame(node.g); play(g2, best); child = node.kids[best] = mk(g2); }
      if (child.g.winner) { v = child.g.winner === -1 ? 0 : -1; break; }   // side to move at child lost
      if (!child.P) { const e = evaluate(net, child.g); child.P = e.P; v = e.value; break; }
      node = child;
    }
    for (let i = path.length - 1; i >= 0; i--) { v = -v; const [n, a] = path[i]; n.N[a] += 1; n.W[a] += v; }
    if (onProgress && (s + 1) % 16 === 0) onProgress(s + 1);
  }
  let tot = 0; for (let a = 0; a < COLS; a++) tot += rootNode.N[a];
  const visits = Array.from(rootNode.N, (n) => (tot ? n / tot : 0));
  let q = 0; for (let a = 0; a < COLS; a++) q += rootNode.W[a];
  return { prior: Array.from(ev.P), value: ev.value, visits, searchValue: tot ? q / tot : ev.value };
}

if (typeof module !== "undefined") module.exports = { makeNet, newGame, play, encode, evaluate, search, legalMoves };
