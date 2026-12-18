"""ctypes wrapper around env.c plus the observation encoders shared by every game.

The brain has ONE input format and ONE output format:
  input  (194) = [is_reversi, is_hockey, 192 game-specific features]
  output (65)  = [64 action logits, 1 value]
Reversi uses all 64 logits as board cells (illegal ones masked via the legal-move plane).
Hockey uses the first 9 logits as the 3x3 move directions.
"""
import ctypes, os, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(HERE, "libenv.so")
if not os.path.exists(SO) or os.path.getmtime(SO) < os.path.getmtime(os.path.join(HERE, "env.c")):
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", SO, os.path.join(HERE, "env.c"), "-lm"])
lib = ctypes.CDLL(SO)

IN_DIM, OUT_DIM, FEAT = 194, 65, 192
W, H = 400.0, 700.0
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
I = ctypes.c_int
lib.seed_rng.argtypes = [ctypes.c_uint64]
lib.rv_legal.argtypes = [I, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.rv_reset.argtypes = [I] + [ctypes.c_void_p] * 5
lib.rv_step.argtypes = [I] + [ctypes.c_void_p] * 6
lib.rv_bot.argtypes = [I, ctypes.c_void_p, ctypes.c_void_p, I, ctypes.c_void_p]
lib.hk_reset.argtypes = [I, ctypes.c_void_p, ctypes.c_void_p, I]
lib.hk_step.argtypes = [I] + [ctypes.c_void_p] * 3 + [I] + [ctypes.c_void_p] * 4 + [I]
lib.hk_bot_batch.argtypes = [I, ctypes.c_void_p, I, ctypes.c_double, ctypes.c_void_p]
lib.rv_afterstates.argtypes = [I] + [ctypes.c_void_p] * 9
lib.rv_afterstates.restype = I
S = lib.hk_state_size()
(PX, PY, PVX, PVY, M0X, M0Y, M0VX, M0VY, M1X, M1Y, M1VX, M1VY, SERVE, FRAMES, HIT0, HIT1) = range(16)
BITS = np.arange(64, dtype=np.uint64)


def seed(s): lib.seed_rng(s)


class Reversi:
    """n parallel games. own/opp are bitboards from the mover's view, color = who moves (0/1)."""
    def __init__(self, n):
        self.n = n
        self.own = np.zeros(n, np.uint64); self.opp = np.zeros(n, np.uint64)
        self.color = np.zeros(n, np.int32); self.done = np.zeros(n, np.int32); self.diff0 = np.zeros(n, np.int32)
    def reset(self, first=None):
        if first is None: first = np.random.randint(0, 2, self.n).astype(np.int32)
        lib.rv_reset(self.n, P(self.own), P(self.opp), P(self.color), P(self.done), P(np.ascontiguousarray(first, np.int32)))
    def legal(self, idx=None):
        own, opp = (self.own, self.opp) if idx is None else (np.ascontiguousarray(self.own[idx]), np.ascontiguousarray(self.opp[idx]))
        out = np.zeros(len(own), np.uint64)
        lib.rv_legal(len(own), P(own), P(opp), P(out))
        return out
    def step(self, act):
        lib.rv_step(self.n, P(self.own), P(self.opp), P(self.color), P(self.done), P(np.ascontiguousarray(act, np.int32)), P(self.diff0))
    def bot(self, mode, idx=None):
        own, opp = (self.own, self.opp) if idx is None else (np.ascontiguousarray(self.own[idx]), np.ascontiguousarray(self.opp[idx]))
        out = np.zeros(len(own), np.int32)
        lib.rv_bot(len(own), P(own), P(opp), mode, P(out))
        return out


def afterstates(own, opp, lg):
    """All (game, move) afterstates. Returns oo, po (next mover's own/opp), flag, tv, game idx, move."""
    n = len(own); cap = n * 34
    oo = np.zeros(cap, np.uint64); po = np.zeros(cap, np.uint64)
    flag = np.zeros(cap, np.int32); tv = np.zeros(cap, np.int32); gi = np.zeros(cap, np.int32); mv = np.zeros(cap, np.int32)
    own = np.ascontiguousarray(own); opp = np.ascontiguousarray(opp); lg = np.ascontiguousarray(lg)
    k = lib.rv_afterstates(n, P(own), P(opp), P(lg), P(oo), P(po), P(flag), P(tv), P(gi), P(mv))
    return oo[:k], po[:k], flag[:k], tv[:k], gi[:k], mv[:k]


def legal_bits(own, opp):
    own = np.ascontiguousarray(own); opp = np.ascontiguousarray(opp); out = np.zeros(len(own), np.uint64)
    lib.rv_legal(len(own), P(own), P(opp), P(out)); return out


def unpack(b):  # uint64 (n,) -> float32 (n,64)
    return ((b[:, None] >> BITS) & np.uint64(1)).astype(np.float32)


def reversi_obs(own, opp, legal_bits):
    n = len(own)
    x = np.zeros((n, IN_DIM), np.float32)
    x[:, 0] = 1.0
    lg = unpack(legal_bits)
    x[:, 2:66] = unpack(own); x[:, 66:130] = unpack(opp); x[:, 130:194] = lg
    return x, lg > 0.5


class Hockey:
    def __init__(self, n, noise=1):
        self.n, self.noise = n, noise
        self.s = np.zeros((n, S), np.float64)
        self.vscale = np.ones(n, np.float64)
        self.rew = np.zeros((n, 2), np.float64); self.done = np.zeros(n, np.int32); self.scorer = np.zeros(n, np.int32)
        self.reset()
    def reset(self):
        side = np.random.randint(0, 2, self.n).astype(np.int32)
        lib.hk_reset(self.n, P(self.s), P(side), self.noise)
    def step(self, a0, a1, skip=3):
        lib.hk_step(self.n, P(self.s), P(np.ascontiguousarray(a0, np.int32)), P(np.ascontiguousarray(a1, np.int32)), skip,
                    P(self.vscale), P(self.rew), P(self.done), P(self.scorer), self.noise)
    def bot(self, p, skill=1.0):
        out = np.zeros(self.n, np.int32)
        lib.hk_bot_batch(self.n, P(self.s), p, skill, P(out))
        return out


def hockey_obs(s, p):
    """Features seen by player p, in its own view (own goal at the bottom, attacking upward)."""
    n = len(s)
    if p == 1:
        mx, my, mvx, mvy = s[:, M1X], s[:, M1Y], s[:, M1VX], s[:, M1VY]
        ox, oy, ovx, ovy = s[:, M0X], s[:, M0Y], s[:, M0VX], s[:, M0VY]
        px, py, pvx, pvy = s[:, PX], s[:, PY], s[:, PVX], s[:, PVY]
    else:
        mx, my, mvx, mvy = W - s[:, M0X], H - s[:, M0Y], -s[:, M0VX], -s[:, M0VY]
        ox, oy, ovx, ovy = W - s[:, M1X], H - s[:, M1Y], -s[:, M1VX], -s[:, M1VY]
        px, py, pvx, pvy = W - s[:, PX], H - s[:, PY], -s[:, PVX], -s[:, PVY]
    f = np.stack([
        (mx - 200) / 200, (my - 350) / 350, mvx / 1000, mvy / 1000,
        (ox - 200) / 200, (oy - 350) / 350, ovx / 1000, ovy / 1000,
        (px - 200) / 200, (py - 350) / 350, pvx / 1000, pvy / 1000,
        (px - mx) / 400, (py - my) / 700, (px - ox) / 400, (py - oy) / 700,
        (s[:, SERVE] > 0).astype(np.float64), (py > 350).astype(np.float64)], axis=1)
    x = np.zeros((n, IN_DIM), np.float32)
    x[:, 1] = 1.0
    x[:, 2:2 + f.shape[1]] = f
    return x
