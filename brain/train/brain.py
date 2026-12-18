"""The shared brain: one MLP (194 -> 256 -> 256 -> 65) used for BOTH Reversi and Air Hockey.
Pure numpy forward/backward so training needs nothing but numpy (torch is not available here)."""
import base64, json
import numpy as np
from envs import IN_DIM, OUT_DIM

HID = 256


def init_params(seed=0):
    r = np.random.RandomState(seed)
    he = lambda i, o, s=1.0: (r.randn(i, o) * np.sqrt(2.0 / i) * s).astype(np.float32)
    return {"W1": he(IN_DIM, HID), "b1": np.zeros(HID, np.float32),
            "W2": he(HID, HID), "b2": np.zeros(HID, np.float32),
            "W3": he(HID, OUT_DIM, 0.1), "b3": np.zeros(OUT_DIM, np.float32)}


def forward(p, x, cache=False):
    z1 = x @ p["W1"] + p["b1"]; h1 = np.maximum(z1, 0)
    z2 = h1 @ p["W2"] + p["b2"]; h2 = np.maximum(z2, 0)
    out = h2 @ p["W3"] + p["b3"]
    return (out, (x, z1, h1, z2, h2)) if cache else out


def backward(p, c, dout):
    x, z1, h1, z2, h2 = c
    g = {"W3": h2.T @ dout, "b3": dout.sum(0)}
    dz2 = (dout @ p["W3"].T) * (z2 > 0)
    g["W2"] = h1.T @ dz2; g["b2"] = dz2.sum(0)
    dz1 = (dz2 @ p["W2"].T) * (z1 > 0)
    g["W1"] = x.T @ dz1; g["b1"] = dz1.sum(0)
    return g


def hockey_mask(n):
    m = np.zeros((n, 64), bool); m[:, :9] = True
    return m


def masked_softmax(logits, mask):
    z = np.where(mask, logits, -1e9)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z) * mask
    return e / e.sum(1, keepdims=True)


def sample(probs):
    c = probs.cumsum(1)
    u = np.random.rand(len(probs), 1)
    a = (c < u).sum(1)
    return np.minimum(a, probs.shape[1] - 1)


def act(p, x, mask, greedy=False):
    out = forward(p, x)
    pr = masked_softmax(out[:, :64], mask)
    a = pr.argmax(1) if greedy else sample(pr)
    lp = np.log(np.maximum(pr[np.arange(len(a)), a], 1e-12))
    return a, lp, out[:, 64]


class Adam:
    def __init__(self, p, lr=3e-4, b1=0.9, b2=0.999):
        self.lr, self.b1, self.b2, self.t = lr, b1, b2, 0
        self.m = {k: np.zeros_like(v) for k, v in p.items()}; self.v = {k: np.zeros_like(v) for k, v in p.items()}
    def step(self, p, g, clip=0.5):
        gn = np.sqrt(sum(float((v ** 2).sum()) for v in g.values()))
        s = min(1.0, clip / (gn + 1e-8)); self.t += 1
        for k in p:
            gk = g[k] * s
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * gk
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * gk * gk
            mh = self.m[k] / (1 - self.b1 ** self.t); vh = self.v[k] / (1 - self.b2 ** self.t)
            p[k] -= (self.lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        return gn


def ppo_update(p, opt, D, epochs=3, mb=4096, clip=0.2, vf=0.5, ent=0.01, sup_w=1.0):
    """One update for the shared net on pooled data.
    Samples with D['sup']=True (Reversi, search-improved targets) get a cross-entropy loss toward D['target'];
    the others (Hockey) get the PPO clipped objective. Everyone gets the value loss D['ret']."""
    N = len(D["x"]); info = {"pi": 0.0, "ce": 0.0, "v": 0.0, "ent": 0.0, "kl": 0.0, "n": 0, "nppo": 1e-9, "nsup": 1e-9}
    for _ in range(epochs):
        perm = np.random.permutation(N)
        for i in range(0, N, mb):
            ix = perm[i:i + mb]; B = len(ix)
            x, mask, a = D["x"][ix], D["mask"][ix], D["a"][ix]
            sup = D["sup"][ix]; ppo = ~sup
            out, c = forward(p, x, cache=True)
            pr = masked_softmax(out[:, :64], mask)
            r = np.arange(B)
            lp = np.log(np.maximum(pr[r, a], 1e-12))
            ratio = np.exp(lp - D["logp"][ix])
            adv = D["adv"][ix]
            unclipped = ~(((adv > 0) & (ratio > 1 + clip)) | ((adv < 0) & (ratio < 1 - clip)))
            onehot = np.zeros_like(pr); onehot[r, a] = 1
            dlog = ((-adv * ratio * unclipped * ppo)[:, None] / B) * (onehot - pr)
            H = -(pr * np.log(np.maximum(pr, 1e-12))).sum(1, keepdims=True)
            dH = -pr * (np.log(np.maximum(pr, 1e-12)) + H)
            dlog += -(ent * ppo[:, None]) * dH / B
            tgt = D["target"][ix]
            dlog += sup_w * (pr - tgt) * sup[:, None] / B
            v = out[:, 64]; dv = vf * (v - D["ret"][ix]) / B
            dout = np.zeros_like(out); dout[:, :64] = dlog * mask; dout[:, 64] = dv
            opt.step(p, backward(p, c, dout))
            info["pi"] += float((-np.minimum(ratio * adv, np.clip(ratio, 1 - clip, 1 + clip) * adv) * ppo).sum())
            info["ce"] += float((-(tgt * np.log(np.maximum(pr, 1e-12))).sum(1) * sup).sum())
            info["v"] += float((0.5 * (v - D["ret"][ix]) ** 2).sum()); info["ent"] += float((H[:, 0] * ppo).sum())
            info["kl"] += float(((D["logp"][ix] - lp) * ppo).sum()); info["n"] += B
            info["nppo"] += float(ppo.sum()); info["nsup"] += float(sup.sum())
    return {"pi": info["pi"] / info["nppo"], "ce": info["ce"] / info["nsup"], "v": info["v"] / info["n"],
            "ent": info["ent"] / info["nppo"], "kl": info["kl"] / info["nppo"]}


# ---- (de)serialisation: float16 little-endian, base64, one json file the browser loads ----
ORDER = ["W1", "b1", "W2", "b2", "W3", "b3"]


def round16(p): return {k: v.astype(np.float16).astype(np.float32) for k, v in p.items()}


def save_json(p, path, meta=None):
    blob = b"".join(p[k].astype("<f2").tobytes() for k in ORDER)
    d = {"format": "brain-mlp-v1", "in": IN_DIM, "hid": HID, "out": OUT_DIM, "dtype": "float16",
         "shapes": {k: list(p[k].shape) for k in ORDER}, "meta": meta or {}, "data": base64.b64encode(blob).decode()}
    json.dump(d, open(path, "w"), separators=(",", ":"))


def load_json(path):
    d = json.load(open(path)); raw = np.frombuffer(base64.b64decode(d["data"]), "<f2").astype(np.float32); p = {}; o = 0
    for k in ORDER:
        sh = d["shapes"][k]; n = int(np.prod(sh)); p[k] = raw[o:o + n].reshape(sh).copy(); o += n
    return p, d.get("meta", {})
