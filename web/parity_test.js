// node web/parity_test.js : JS inference must match PyTorch to ~1e-4
const fs = require("fs"), path = require("path");
const { makeNet, newGame, play, search } = require("./net.js");
const net = makeNet(JSON.parse(fs.readFileSync(path.join(__dirname, "weights.json"))));
const fx = JSON.parse(fs.readFileSync(path.join(__dirname, "parity.json")));
let worst = 0;
for (const f of fx) {
  const g = newGame();
  for (const ch of f.moves) play(g, +ch - 1);
  const { logits, value } = net.forward(require("./net.js").encode(g));
  for (let i = 0; i < 7; i++) worst = Math.max(worst, Math.abs(logits[i] - f.logits[i]));
  worst = Math.max(worst, Math.abs(value - f.value));
}
const t = Date.now(); const r = search(net, newGame(), 200);
console.log(`max |js - torch| = ${worst.toExponential(2)}; 200-sim search from empty board: ${Date.now() - t} ms; visits ${r.visits.map((v) => v.toFixed(2)).join(" ")}`);
if (worst > 1e-3) { console.error("PARITY FAILED"); process.exit(1); }
