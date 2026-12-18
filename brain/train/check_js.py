"""Verify the JS runtime reproduces the Python brain exactly (observations AND outputs)."""
import json, subprocess, sys, os, tempfile
import numpy as np
import envs, brain
from envs import *
W = sys.argv[1] if len(sys.argv) > 1 else "runs/main/weights.json"
p, _ = brain.load_json(W)
np.random.seed(5); envs.seed(5)
cases = []
# reversi: play random games, snapshot positions
g = Reversi(64); g.reset()
for t in range(40):
    idx = np.where(g.done == 0)[0]
    lg = g.legal(idx)
    x, mask = reversi_obs(g.own[idx], g.opp[idx], lg)
    out = brain.forward(p, x)
    for j in range(0, len(idx), 9):
        i = idx[j]; own = int(g.own[i]); opp = int(g.opp[i]); col = int(g.color[i])
        board = [None] * 64
        for k in range(64):
            if own >> k & 1: board[k] = col
            elif opp >> k & 1: board[k] = 1 - col
        cases.append({"kind": "rv", "board": board, "p": col, "x": x[j].tolist(), "out": out[j].tolist()})
    a = g.bot(0); a[g.done == 1] = 0; g.step(a)
# hockey
h = Hockey(32)
for t in range(300):
    a0 = np.random.randint(0, 9, 32); a1 = np.random.randint(0, 9, 32)
    h.step(a0, a1)
    if t % 20 == 0:
        for pl in (0, 1):
            x = hockey_obs(h.s, pl); out = brain.forward(p, x)
            for i in range(0, 32, 7):
                s = h.s[i]
                m = [{"x": s[M0X], "y": s[M0Y], "vx": s[M0VX], "vy": s[M0VY]}, {"x": s[M1X], "y": s[M1Y], "vx": s[M1VX], "vy": s[M1VY]}]
                pk = {"x": s[PX], "y": s[PY], "vx": s[PVX], "vy": s[PVY]}
                cases.append({"kind": "hk", "m": m, "puck": pk, "serve": s[SERVE], "p": pl, "x": x[i].tolist(), "out": out[i].tolist()})
TMP = tempfile.mkdtemp()
json.dump(cases, open(TMP + "/cases.json", "w"))
js = r'''
const B=require(process.argv[4]),fs=require("fs");
const net=new B.Net(JSON.parse(fs.readFileSync(process.argv[2])));
const cases=JSON.parse(fs.readFileSync(process.argv[3]));
let mx=0,mo=0,legalbad=0;
for(const c of cases){
  const x=c.kind==="rv"?B.reversiObs(c.board,c.p):B.hockeyObs(c.m,c.puck,c.serve,c.p);
  for(let i=0;i<194;i++)mx=Math.max(mx,Math.abs(x[i]-c.x[i]));
  const o=net.forward(x);
  for(let i=0;i<65;i++)mo=Math.max(mo,Math.abs(o[i]-c.out[i]));
}
console.log(JSON.stringify({cases:cases.length,maxObsDiff:mx,maxOutDiff:mo}));
'''
open(TMP + "/chk.js", "w").write(js)
print(subprocess.check_output(["node", TMP + "/chk.js", W, TMP + "/cases.json", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "brain.js")]).decode())
