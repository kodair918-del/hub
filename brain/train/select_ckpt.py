"""Score checkpoints with larger samples so the final pick isn't noise.  python3 select_ckpt.py runs/main3/ckpt_*.json"""
import sys, json
files = sys.argv[1:]; sys.argv = ["x"]
import numpy as np, train, brain, envs
from envs import Hockey, hockey_obs
res = []
for f in files:
    p, meta = brain.load_json(f); np.random.seed(0); envs.seed(7)
    r = {m: train.reversi_match(p, mode, 400, True, 0.35) for m, mode in (("rnd", 0), ("greedy", 1), ("pos", 2))}
    r["raw_pos"] = train.reversi_match(p, 2, 400, False, 0.35)
    hk = Hockey(256); mk = train.hmask(256); w = l = 0
    for t in range(900):
        a1, _, _ = brain.act(p, hockey_obs(hk.s, 1), mk, greedy=True); hk.step(hk.bot(0), a1)
        w += int(((hk.done == 1) & (hk.scorer == 1)).sum()); l += int(((hk.done == 1) & (hk.scorer == 0)).sum())
    r["hk"] = (w, l)
    score = (r["greedy"] + r["pos"] + r["rnd"]) / 3
    print(f, meta.get("iter"), json.dumps(r), "score %.3f" % score, flush=True)
