"""Self-play training for ONE network that plays both Reversi and Air Hockey.

Every iteration:
  * Reversi self-play games. Each move is chosen by 1-ply lookahead with the network's own value head combined with
    its policy prior (policy improvement); the policy head is trained toward that improved distribution and the
    value head toward the final result (expert-iteration style).
  * Air Hockey self-play rallies (both mallets driven by the same weights), trained with PPO.
Both go into one pooled batch and one optimiser step on the shared weights."""
import argparse, json, os, time
import numpy as np
import envs, brain
from envs import Reversi, Hockey, reversi_obs, hockey_obs

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=300)
ap.add_argument("--rv-games", type=int, default=384)
ap.add_argument("--hk-envs", type=int, default=192)
ap.add_argument("--hk-steps", type=int, default=96)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--bot-frac", type=float, default=0.35, help="share of hockey envs where player 0 is the scripted bot")
ap.add_argument("--tau", type=float, default=0.35, help="search temperature for the improved Reversi policy")
ap.add_argument("--out", default="runs/a")
ap.add_argument("--resume", default="")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eval-every", type=int, default=10)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
np.random.seed(args.seed); envs.seed(args.seed + 1)
_HM = {}


def hmask(n):
    if n not in _HM: _HM[n] = brain.hockey_mask(n)
    return _HM[n]


def search_policy(p, own, opp, tau):
    """Improved policy = prior * exp(Q/tau), Q from the value head on every afterstate (1 ply)."""
    n = len(own)
    lg = envs.legal_bits(own, opp)
    x, mask = reversi_obs(own, opp, lg)
    out = brain.forward(p, x)
    prior = brain.masked_softmax(out[:, :64], mask)
    oo, po, flag, tv, gi, mv = envs.afterstates(own, opp, lg)
    xa, _ = reversi_obs(oo, po, envs.legal_bits(oo, po))
    va = brain.forward(p, xa)[:, 64]
    q = np.where(flag == 0, -va, np.where(flag == 1, va, tv)).astype(np.float32)
    Q = np.zeros((n, 64), np.float32); Q[gi, mv] = q
    logit = np.log(np.maximum(prior, 1e-9)) + Q / tau
    return brain.masked_softmax(logit, mask), prior, out[:, 64], x, mask


def rollout_reversi(p, opp_p, n, frac_snap, tau):
    g = Reversi(n); g.reset()
    vs = np.zeros(n, bool)
    if opp_p is not None: vs[: int(n * frac_snap)] = True
    lc = np.random.randint(0, 2, n)
    X, M, A, T, G, C = [], [], [], [], [], []
    while not g.done.all():
        idx = np.where(g.done == 0)[0]
        col = g.color[idx]
        snap_move = vs[idx] & (col != lc[idx])
        tgt, prior, _, x, mask = search_policy(p, g.own[idx], g.opp[idx], tau)
        a = brain.sample(tgt)
        if snap_move.any():
            xs, ms = x[snap_move], mask[snap_move]
            a[snap_move], _, _ = brain.act(opp_p, xs, ms)
        tr = ~snap_move
        X.append(x[tr]); M.append(mask[tr]); A.append(a[tr]); T.append(tgt[tr]); G.append(idx[tr]); C.append(col[tr])
        full = np.zeros(n, np.int32); full[idx] = a
        g.step(full)
    X, M, A, T, G, C = map(np.concatenate, (X, M, A, T, G, C))
    d = g.diff0[G].astype(np.float32)
    z0 = 0.9 * np.sign(d) + 0.1 * d / 64
    ret = np.where(C == 0, z0, -z0).astype(np.float32)
    z = np.zeros(len(X), np.float32)
    return {"x": X, "mask": M, "a": A, "logp": z, "adv": z, "ret": ret, "target": T, "sup": np.ones(len(X), bool), "game": np.zeros(len(X), np.int8)}, {"rv_len": round(len(X) / n, 1)}


def rollout_hockey(p, opp_p, hk, T, frac_snap, gamma=0.99, lam=0.95, bot_frac=0.0):
    """Player 1 always learns. Player 0 is: the same net (self-play), an old snapshot, or the scripted bot."""
    n = hk.n
    nsnap = int(n * frac_snap) if opp_p is not None else 0
    nbot = int(n * bot_frac)
    snap = np.zeros(n, bool); snap[:nsnap] = True
    botm = np.zeros(n, bool); botm[nsnap:nsnap + nbot] = True
    bot_skill = float(np.random.choice([0.7, 1.0, 1.6]))
    Z = lambda: np.zeros((T, n), np.float32)
    X0, X1 = np.zeros((T, n, envs.IN_DIM), np.float32), np.zeros((T, n, envs.IN_DIM), np.float32)
    A0, A1 = np.zeros((T, n), np.int64), np.zeros((T, n), np.int64)
    LP0, LP1, V0, V1, R0, R1, D = Z(), Z(), Z(), Z(), Z(), Z(), Z()
    mk = hmask(n); rallies = 0; goals = 0
    for t in range(T):
        x0, x1 = hockey_obs(hk.s, 0), hockey_obs(hk.s, 1)
        X0[t], X1[t] = x0, x1
        a1, lp1, v1 = brain.act(p, x1, mk)
        a0, lp0, v0 = brain.act(p, x0, mk)
        if nsnap: a0[snap], _, _ = brain.act(opp_p, x0[snap], mk[snap])
        if nbot: a0[botm] = hk.bot(0, bot_skill)[botm]
        A0[t], A1[t], LP0[t], LP1[t], V0[t], V1[t] = a0, a1, lp0, lp1, v0, v1
        hk.step(a0, a1, skip=3)
        R0[t], R1[t], D[t] = hk.rew[:, 0], hk.rew[:, 1], hk.done
        rallies += int(hk.done.sum()); goals += int(((hk.done == 1) & (hk.scorer >= 0)).sum())
    last0 = brain.forward(p, hockey_obs(hk.s, 0))[:, 64]; last1 = brain.forward(p, hockey_obs(hk.s, 1))[:, 64]

    def gae(Rw, Vv, last):
        adv = np.zeros_like(Rw); nxt = last; gl = 0
        for t in reversed(range(T)):
            nd = 1.0 - D[t]
            gl = Rw[t] + gamma * nd * nxt - Vv[t] + gamma * lam * nd * gl
            adv[t] = gl; nxt = Vv[t]
        return adv, adv + Vv
    adv0, ret0 = gae(R0, V0, last0); adv1, ret1 = gae(R1, V1, last1)

    def pack(X, A, LP, adv, ret, keep):
        k = np.broadcast_to(keep, (T, n)).reshape(-1)
        return X.reshape(T * n, -1)[k], A.reshape(-1)[k], LP.reshape(-1)[k], adv.reshape(-1)[k], ret.reshape(-1)[k]
    parts = [pack(X1, A1, LP1, adv1, ret1, np.ones(n, bool)), pack(X0, A0, LP0, adv0, ret0, ~(snap | botm))]
    x, a, lp, adv, ret = (np.concatenate([q[i] for q in parts]) for i in range(5))
    N = len(x)
    return {"x": x, "mask": brain.hockey_mask(N), "a": a, "logp": lp, "adv": adv, "ret": ret,
            "target": np.zeros((N, 64), np.float32), "sup": np.zeros(N, bool), "game": np.ones(N, np.int8)}, {"hk_goals": goals, "hk_rallies": rallies}


def reversi_match(p, mode, n, search, tau):
    g = Reversi(n); g.reset((np.arange(n) % 2).astype(np.int32)); netcol = np.arange(n) % 2
    while not g.done.all():
        idx = np.where(g.done == 0)[0]
        if search: a = search_policy(p, g.own[idx], g.opp[idx], tau)[0].argmax(1)
        else:
            x, mask = reversi_obs(g.own[idx], g.opp[idx], envs.legal_bits(g.own[idx], g.opp[idx])); a = brain.act(p, x, mask, greedy=True)[0]
        ab = g.bot(mode, idx); mine = g.color[idx] == netcol[idx]
        full = np.zeros(n, np.int32); full[idx] = np.where(mine, a, ab); g.step(full)
    d = g.diff0 * np.where(netcol == 0, 1, -1)
    return round(float(((d > 0) + 0.5 * (d == 0)).mean()), 3)


def evaluate(p, tau, n=200):
    res = {}
    for name, mode in (("rnd", 0), ("greedy", 1), ("pos", 2)):
        res["rv_" + name] = reversi_match(p, mode, n, False, tau)
        res["rv1_" + name] = reversi_match(p, mode, n, True, tau)
    hk = Hockey(128); mk = hmask(128); w = l = to = 0
    for t in range(1200):
        a1, _, _ = brain.act(p, hockey_obs(hk.s, 1), mk, greedy=True)
        hk.step(hk.bot(0), a1, skip=3)
        w += int(((hk.done == 1) & (hk.scorer == 1)).sum()); l += int(((hk.done == 1) & (hk.scorer == 0)).sum()); to += int(((hk.done == 1) & (hk.scorer < 0)).sum())
    res["hk_for"], res["hk_against"], res["hk_to"] = w, l, to
    return res


def main():
    p = brain.init_params(args.seed)
    if args.resume: p, _ = brain.load_json(args.resume)
    opt = brain.Adam(p, lr=args.lr)
    hk = Hockey(args.hk_envs); pool = []; t0 = time.time()
    log = open(os.path.join(args.out, "log.txt"), "a")
    for it in range(1, args.iters + 1):
        opt.lr = args.lr * (1 - 0.7 * (it - 1) / max(1, args.iters))
        opp_p = pool[np.random.randint(len(pool))] if pool and np.random.rand() < 0.7 else None
        drv, s1 = rollout_reversi(p, opp_p, args.rv_games, 0.25, args.tau)
        dhk, s2 = rollout_hockey(p, opp_p, hk, args.hk_steps, 0.2, bot_frac=args.bot_frac)
        D = {k: np.concatenate([drv[k], dhk[k]]) for k in drv}
        m = D["game"] == 1; a = D["adv"][m]; D["adv"][m] = (a - a.mean()) / (a.std() + 1e-6)
        info = brain.ppo_update(p, opt, D, epochs=3, ent=0.01)
        if it % 5 == 0: pool.append({k: v.copy() for k, v in p.items()}); pool = pool[-8:]
        line = f"it {it} t {time.time()-t0:.0f}s n {len(D['x'])} ce {info['ce']:.3f} pi {info['pi']:.3f} v {info['v']:.3f} ent {info['ent']:.2f} {s1} {s2}"
        if it % args.eval_every == 0 or it == args.iters:
            ev = evaluate(brain.round16(p), args.tau); line += " EVAL " + json.dumps(ev)
            brain.save_json(p, os.path.join(args.out, "weights.json"), {"iter": it, "eval": ev})
        print(line, flush=True); log.write(line + "\n"); log.flush()


if __name__ == "__main__":
    main()
