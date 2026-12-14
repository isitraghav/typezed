"""KVC data audit (diagnostic only, never used for scoring). How much does session start time alone reveal? Streams the KVC dev pickle (no full load), takes each
session's first press time, and scores KVC-style pairs with -log(1 + |t_a - t_b|). Diagnostic only."""
import pickletools, sys, numpy as np
path = sys.argv[1]
t0 = []
with open(path, "rb") as f:
    v = np.lib.format.read_magic(f)
    (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
    for op, arg, pos in pickletools.genops(f):
        if op.name in ("SHORT_BINBYTES", "BINBYTES", "BINBYTES8") and len(arg) >= 24 and len(arg) % 24 == 0:
            t0.append(int(np.frombuffer(arg[:8], dtype=np.int64)[0]))
t0 = np.array(t0)
S = 15
U = len(t0) // S
print("sessions", len(t0), "users", U, "per-user span median (min):", np.median((t0[:U*S].reshape(U, S).max(1) - t0[:U*S].reshape(U, S).min(1)) / 60000))
rng = np.random.default_rng(0)
users = rng.choice(U, 2000, replace=False)
T = t0[:U*S].reshape(U, S)
gen = np.concatenate([np.abs(T[u, :5, None] - T[u, None, 5:]).ravel() for u in users])
imp_u = rng.choice(U, (2000, 20))
imp = np.abs(T[users][:, :1] - T[imp_u, rng.integers(5, 15, (2000, 20))]).ravel()
g, i = -np.log1p(gen / 1000.0), -np.log1p(imp / 1000.0)
thr = np.sort(np.r_[g, i]); frr = np.searchsorted(np.sort(g), thr) / g.size; far = 1 - np.searchsorted(np.sort(i), thr) / i.size
k = np.argmin(np.abs(frr - far)); print("time-only scorer, single pairs: EER %.4f%%" % (50 * (frr[k] + far[k])))
print("genuine |dt| median %.1f min, impostor |dt| median %.1f days" % (np.median(gen) / 60000, np.median(imp) / 8.64e7))
