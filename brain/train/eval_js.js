// Plays the browser runtime (brain/brain.js) at each AI level against scripted Reversi bots.
//   node eval_js.js [weights.json] [games-per-matchup]
const B = require("../brain.js"), fs = require("fs");
const net = new B.Net(JSON.parse(fs.readFileSync(process.argv[2] || "../weights.json")));
const G = +(process.argv[3] || 40);
const PW = [100,-20,10,5,5,10,-20,100,-20,-50,-2,-2,-2,-2,-50,-20,10,-2,3,1,1,3,-2,10,5,-2,1,0,0,1,-2,5,5,-2,1,0,0,1,-2,5,10,-2,3,1,1,3,-2,10,-20,-50,-2,-2,-2,-2,-50,-20,100,-20,10,5,5,10,-20,100];
const bots = {
  random: (b, p, mv) => mv[(Math.random() * mv.length) | 0],
  greedy: (b, p, mv) => mv.map(m => [B.flipsOf(b, m, p).length + Math.random() * .5, m]).sort((a, c) => c[0] - a[0])[0][1],
  positional: (b, p, mv) => mv.map(m => [PW[m] + Math.random() * .5, m]).sort((a, c) => c[0] - a[0])[0][1],
};
function game(netColor, level, bot) {
  let b = Array(64).fill(null); b[27] = 1; b[36] = 1; b[28] = 0; b[35] = 0; let turn = netColor === 0 ? 0 : 1; // net-first half the time via netColor parity
  turn = Math.random() < .5 ? 0 : 1;
  for (;;) {
    let mv = B.legalMoves(b, turn);
    if (!mv.length) { if (!B.legalMoves(b, 1 - turn).length) break; turn = 1 - turn; continue; }
    const m = turn === netColor ? B.reversiChoose(net, b, turn, level) : bots[bot](b, turn, mv);
    b = B.applyMove(b, m, turn); turn = 1 - turn;
  }
  const d = b.reduce((a, c) => a + (c === netColor ? 1 : c === 1 - netColor ? -1 : 0), 0);
  return d > 0 ? 1 : d === 0 ? .5 : 0;
}
for (const level of [0, 1, 2]) {
  const row = {};
  for (const bot of Object.keys(bots)) { let w = 0; for (let i = 0; i < G; i++) w += game(i % 2, level, bot); row[bot] = +(w / G).toFixed(2); }
  console.log("level", level, JSON.stringify(row));
}
