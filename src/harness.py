"""Sensors and wiring (prefix hw_): engine controller, a sensor in every boss, cable tree, clips, safety wire.
The cables are routed at build time round whatever the other modules have stored, so nothing here repeats their numbers:
 1. every stored surface becomes a cloud of points (1.5 mm apart), 2. a shortest-path search over free space finds a way that hugs surfaces and other
 cables, 3. the path is relaxed like a springy wire that is pushed off what it comes too close to, 4. clips look for a place to stand."""
import json, math, os, hashlib, glob, pickle, importlib, random, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy import ndimage
import common, layout as L
from common import *

G = "Sensors and wiring"; WD = f"{ROOT}/run/wip/harness"; os.makedirs(WD, exist_ok=True); PROBES = {}; BOSSES = []
SS, S321, AL, BLK, ALC = "Stainless steel 304L", "Stainless steel 321, tube", "Aluminium 7075, clear anodised", "Aluminium 6061, black anodised", "Aluminium casting A357"
LOOM, BRAID, ORG, WHT, BLU, CU = "Wire loom sleeve, black", "Braided stainless sleeve", "Wire insulation, orange", "Wire insulation, white", "Wire insulation, blue", "Copper wire"
PCB, PTFE, BOLT, FOIL, MAG, SIN, NI, SIL, TI = "Epoxy circuit board", "Glass-filled PTFE", "Alloy steel A286, bolts", "Gold-coated polyimide foil", "Magnet steel", "Silicon nitride ceramic", "Nickel alloy 718, machined", "Silver-plated nickel alloy", "Titanium 6Al-4V"
Z3 = np.array([0, 0, 1.0]); T0 = time.time(); VERB = bool(os.environ.get("HW_VERBOSE", "1") == "1")
def say(*a):
    if VERB: print(f"  hw {time.time()-T0:6.1f}s", *a, flush=True)
def T(M, m): return m.transform(np.asarray(M, float)[:3, :4])
def at(M, q): return (np.asarray(M) @ [*q, 1.0])[:3]
def dirn(M, q): return np.asarray(M)[:3, :3] @ np.asarray(q, float)
def frame(o, x, y):
    x = unit(x); z = unit(np.cross(x, y)); M = np.eye(4); M[:3, 0] = x; M[:3, 1] = np.cross(z, x); M[:3, 2] = z; M[:3, 3] = o; return M

# ================================================================== the neighbours
MODS = ("chamber", "plug", "injector", "tp_fuel", "tp_lox", "valves", "structure", "lines")
FROM = os.environ.get("HW_FROM", f"{ROOT}/out/_cache")      # a copy of the store can be used while trying things out
def load_engine():
    P = {}; h = hashlib.sha1()
    for m in MODS:
        f = f"{FROM}/{m}.pkl"
        if not os.path.exists(f): continue
        b = open(f, "rb").read(); h.update(hashlib.sha1(b).digest())
        for p in pickle.loads(b)["parts"]: P[p["id"]] = p
    return P, h.hexdigest()[:12]
def read_bosses(P):
    """The other modules' sensor holes. Some fill their list only while building, so build those once per version of their source."""
    out = []; src = lambda m: open(f"{ROOT}/src/{m}.py").read()
    for m in MODS:
        if not os.path.exists(f"{ROOT}/src/{m}.py"): continue
        k = hashlib.sha1((src(m) + src("layout") + src("common")).encode()).hexdigest()[:12]; f = f"{WD}/boss_{m}_{k}.json"
        if not os.path.exists(f):
            keep = dict(common.PROTO); mod = importlib.import_module(m)
            if not getattr(mod, "BOSSES", []) or m in ("chamber", "plug", "tp_fuel", "lines"): common.PROTO.clear(); mod.build(); common.PROTO.clear(); common.PROTO.update(keep)
            C = [dict(pos=list(map(float, c["pos"])), dir=list(map(float, c["dir"])), r=float(c["r"]), of=c["of"], owner=c["owner"]) for c in getattr(mod, "CONNECTORS", [])]
            json.dump(dict(b=[dict(pos=list(map(float, b["pos"])), dir=list(map(float, b["dir"])), what=b["what"], of=b["of"], owner=b.get("owner")) for b in mod.BOSSES], c=C), open(f, "w"))
        d = json.load(open(f)); out.append((m, d["b"], d["c"]))
    B, C = [], []
    for m, b, c in out:
        for q in b:
            o = P.get(q["owner"]); q = dict(q, mod=m, pos=np.array(q["pos"]), dir=unit(q["dir"]))
            if o is None: print(f"  hw: boss without owner part: {m} {q['of']}"); continue
            w = o["v"] - q["pos"]; a = w @ q["dir"]; r = np.linalg.norm(w - a[:, None] * q["dir"], axis=1); k = (r > 3.9) & (r < 4.06) & (a > 1.5) & (a < 12)
            if k.sum() < 20: print(f"  hw: no sensor hole found in {q['owner']} at {np.round(q['pos'],1)} ({q['of']})"); continue
            t_ = float(a[k].max()); k = (r > 3.9) & (r < 6.75) & (a > 1.5) & (a < t_ + 1.2); q["h"] = float(a[k].max()); B.append(q)            # seat on the highest metal under the washer
        for q in c:
            if q["owner"] in P: C.append(dict(q, pos=np.array(q["pos"]), dir=unit(q["dir"]), mod=m))
            else: print(f"  hw: socket {q['owner']} is not stored yet")
    return B, C

def sample(v, f, s=1.5):
    """Points on every triangle, no further than s apart."""
    v0 = v; a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; big = np.maximum(np.maximum(np.abs(b - a).max(1), np.abs(c - b).max(1)), np.abs(a - c).max(1)) > s * 0.8; a, b, c = a[big], b[big], c[big]
    if not len(a): return v0
    E = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 1); k = E.argmax(1)
    A = np.where((k == 0)[:, None], a, np.where((k == 1)[:, None], b, c)); B = np.where((k == 0)[:, None], b, np.where((k == 1)[:, None], c, a)); C = np.where((k == 0)[:, None], c, np.where((k == 1)[:, None], a, b))
    e = np.maximum(E.max(1), 1e-9); h = np.linalg.norm(np.cross(B - A, C - A), axis=1) / e; nu = np.ceil(e / s).astype(int); nv = np.ceil(h / s).astype(int); nv[h < 0.4 * s] = 0; out = [v0]
    for u, w in np.unique(np.stack([nu, nv], 1), axis=0):
        m = (nu == u) & (nv == w); q, p = np.meshgrid(np.linspace(0, 1, w + 1) if w else [0.0], np.linspace(0, 1, u + 1), indexing="ij"); q, p = q.ravel()[:, None, None], p.ravel()[:, None, None]
        out.append(((A[m] + (B[m] - A[m]) * p) * (1 - q) + C[m] * q).reshape(-1, 3))
    return np.concatenate(out)
def thin(p, s):
    k = np.floor(p / s).astype(np.int64); k = (k[:, 0] + 4096) * 2 ** 40 + (k[:, 1] + 4096) * 2 ** 20 + k[:, 2] + 4096; return p[np.unique(k, return_index=True)[1]]
R_HV = 2.6                       # radius of the ignition cables
LO, HI, VX = np.array([-262., -250., -190.]), np.array([262., 262., 530.]), 2.0
class Space:
    """Free space round the engine: point cloud of all reachable surfaces and a map of what can be reached from outside."""
    def __init__(s, P, key):
        f = f"{WD}/space_{key}.npz"
        if os.path.exists(f): d = np.load(f); s.pts, s.idx, s.free = d["pts"], d["idx"], np.unpackbits(d["free"])[: np.prod(d["shape"])].reshape(d["shape"]).astype(bool); s.ids = list(d["ids"])
        else:
            s.ids = list(P); X, I = [], []
            for m in MODS:
                ks = [(i, k) for i, k in enumerate(s.ids) if P[k]["module"] == m]
                if not ks: continue
                h = hashlib.sha1(b"".join(P[k]["v"].tobytes() for _, k in ks)).hexdigest()[:12]; g = f"{WD}/pts_{m}_{h}.npz"
                if not os.path.exists(g):
                    q = [thin(sample(P[k]["v"].astype(float), P[k]["f"]), 0.8) for _, k in ks]; [os.remove(z) for z in glob.glob(f"{WD}/pts_{m}_*.npz")]; np.savez(g, p=np.concatenate(q).astype(np.float32), n=[len(z) for z in q])
                d = np.load(g); X.append(d["p"].astype(float)); I.append(np.repeat(np.array([i for i, _ in ks], np.int32), d["n"]))
            X, I = np.concatenate(X), np.concatenate(I); say(f"{len(X)} surface points"); sh = np.ceil((HI - LO) / VX).astype(int); occ = np.zeros(sh, bool); g = np.floor((X - LO) / VX).astype(int); ok = np.all((g >= 0) & (g < sh), 1); occ[tuple(g[ok].T)] = True
            zz, rr = LO[2] + (np.arange(sh[2]) + .5) * VX, np.hypot(LO[0] + (np.arange(sh[0]) + .5)[:, None] * VX, LO[1] + (np.arange(sh[1]) + .5)[None] * VX); occ[(rr < 111) & (rr > 88)] |= (zz < 98); occ[:, :, zz < -2] |= (rr < 112)[..., None]       # gas ring and plug outside: no cables there
            for x in (L.FTP_X, L.OTP_X): k = np.hypot(LO[0] + (np.arange(sh[0]) + .5)[:, None] * VX - x, LO[1] + (np.arange(sh[1]) + .5)[None] * VX) < 26; occ[k] |= zz > 505
            lab, n = ndimage.label(~occ); s.free = lab == lab[1, 1, -2]; near = ndimage.binary_dilation(s.free, np.ones((3, 3, 3), bool)); keep = ok.copy(); keep[ok] = near[tuple(g[ok].T)]
            s.pts, s.idx = X[keep].astype(np.float32), I[keep]; np.savez(f, pts=s.pts, idx=s.idx, free=np.packbits(s.free), shape=s.free.shape, ids=np.array(s.ids))
            [os.remove(q) for q in glob.glob(f"{WD}/space_*.npz") if q != f and time.time() - os.path.getmtime(q) > 7200]
        s.tree = cKDTree(s.pts); s.extra = []; say(f"{len(s.pts)} reachable surface points, {s.free.sum()*VX**3/1e6:.1f} litres free")
    def add_curve(s, C, r, tag=""): s.extra.append((cKDTree(dense(C, 1.5)), r, tag))
    def add_solid(s, m, tag=""): q = m.to_mesh(); p = thin(sample(np.asarray(q.vert_properties)[:, :3].astype(float), np.asarray(q.tri_verts)), 0.8); s.extra.append((cKDTree(p), 0.0, tag))
    def dist(s, X, cap=60.0, skip=()):
        """Distance to the engine, distance to my own things, and the two nearest points."""
        d, i = s.tree.query(X, distance_upper_bound=cap, workers=4); d = np.where(np.isfinite(d), d, cap); n = s.pts[np.minimum(i, len(s.pts) - 1)]
        e = np.full(len(X), cap); m = np.zeros((len(X), 3))
        for t, r, tag in s.extra:
            if tag in skip: continue
            q, j = t.query(X, distance_upper_bound=cap); q = np.where(np.isfinite(q), q - r, cap); k = q < e; e[k] = q[k]; m[k] = t.data[np.minimum(j, t.n - 1)][k]
        return d, e, n, m
    def is_free(s, X): g = np.floor((X - LO) / VX).astype(int); ok = np.all((g >= 0) & (g < s.free.shape), 1); r = np.ones(len(X), bool); r[ok] = s.free[tuple(g[ok].T)]; return r
def dense(C, h=1.0):
    C = np.asarray(C, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; k = np.r_[True, np.diff(d) > 1e-6]; n = max(2, int(math.ceil(d[-1] / h)) + 1); t = np.linspace(0, d[-1], n); return np.stack([np.interp(t, d[k], C[k, i]) for i in range(3)], 1)
def clen(C): return float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum())

# ================================================================== finding a way: shortest path through free space, then a springy wire
class Net:
    """Lattice of free nodes in a box, with distances to everything, for shortest-path searches."""
    inner = False; avoid = None
    def __init__(s, sp, lo, hi, h=4.0, dmin=1.6, dmax=42.0):
        lo, hi = np.maximum(lo, LO + 2), np.minimum(hi, HI - 2); s.sh = np.maximum(np.ceil((hi - lo) / h).astype(int), 2); s.lo, s.h = lo, h; g = np.stack(np.meshgrid(*[np.arange(n) for n in s.sh], indexing="ij"), -1).reshape(-1, 3); X = lo + g * h
        k = sp.is_free(X); g, X = g[k], X[k]; d, i = sp.tree.query(X, distance_upper_bound=dmax, workers=4); k = np.isfinite(d) & (d > dmin); s.g, s.X, s.d = g[k], X[k], d[k]; s.e = np.full(len(s.X), 60.0); s.used = 0; s.sp = sp
        s.id = np.full(s.sh, -1, np.int64); s.id[tuple(s.g.T)] = np.arange(len(s.X)); s.pairs = []
        for o in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1), (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]:
            q = s.g + o; ok = np.all((q >= 0) & (q < s.sh), 1); a = np.where(ok)[0]; b = s.id[tuple(q[ok].T)]; m = b >= 0; s.pairs.append((a[m], b[m], h * math.sqrt(sum(x * x for x in o))))
    def refresh(s):
        for t, r, tag in s.sp.extra[s.used:]:
            q, _ = t.query(s.X, distance_upper_bound=30, workers=4); s.e = np.minimum(s.e, np.where(np.isfinite(q), q - r, 60))
        s.used = len(s.sp.extra)
    def cost(s, r, clear=2.6):
        s.refresh(); a, b = s.d - r, s.e - r; c = 1 + 5 * np.exp(-np.maximum(a - clear, -2) / 1.2) + np.clip((a - 6) * 0.14, 0, 3.4); c = c + 4 * np.exp(-np.maximum(b - 0.8, -1) / 0.7)
        c = np.where((b > 0.6) & (b < 4.5), c * 0.62, c)                                            # run beside cables that are already there
        rr = np.hypot(s.X[:, 0], s.X[:, 1]); c = c + np.where(s.X[:, 2] < 95, 0.5, 0) + np.where((s.X[:, 2] < 60) & (rr > 140), 0.8, 0) + np.where(s.X[:, 2] > 470, 1.0, 0)      # keep off the hot ring and the vehicle side
        o = L.OX_TORUS; c = c + np.where((np.abs(rr - o["R"]) < o["r"] + 6) & (s.X[:, 2] < o["z"]) & (s.X[:, 2] > L.Z_INJ_TOP - 4), 14.0, 0)                                          # nor under the oxygen ring, between its runners
        if Net.avoid is not None: c = c + 30 * (Net.avoid.query(s.X)[0] < 9)
        if not Net.inner: c = c + np.where(rr < np.interp(s.X[:, 2], [150, 165, 260, 336, 414, 430], [70, 87, 82, 58, 42, 30]), 8.0, 0)                                 # keep out of the inside of the thrust cone
        return np.where((a < 0.6) | (b < 0.3), 40.0, c)
    def solve(s, src, r, start=None, clear=2.6):
        """Cheapest cost from the nearest nodes of the source points to every node."""
        c = s.cost(r, clear); I, J, W = [], [], []
        for a, b, l in s.pairs: I.append(a); J.append(b); W.append(l * (c[a] + c[b]) / 2)
        n = len(s.X); M = csr_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(n, n)); k = np.unique(s.near(src)); D, Q, _ = dijkstra(M, directed=False, indices=k, return_predecessors=True, min_only=True); return D, Q
    def near(s, P):
        if not hasattr(s, "tree"): s.tree = cKDTree(s.X)
        return s.tree.query(np.atleast_2d(P))[1]
    def walk(s, Q, end):
        j = int(s.near(end)[0]); out = [j]
        while Q[j] >= 0: j = int(Q[j]); out.append(j)
        return s.X[out[::-1]]
def radius_min(C):
    """Tightest bend of a densely sampled curve."""
    C = dense(C, 2.0); a, b, c = C[:-2], C[1:-1], C[2:]; A = np.linalg.norm(np.cross(b - a, c - a), axis=1); l = np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1) * np.linalg.norm(c - a, axis=1); return float((l / np.maximum(2 * A, 1e-9))[1:-1].min()) if len(C) > 4 else 1e9
def smooth(C, h=1.0):
    from scipy.interpolate import CubicSpline
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; k = np.r_[True, np.diff(d) > 1e-6]; return CubicSpline(d[k], C[k])(np.linspace(0, d[-1], max(4, int(d[-1] / h) + 1)))
def reach(r): return max(18.0, 8 * r + 6)      # how far a cable runs on before it may turn back
def curv(X):
    a, b, c = X[:-2], X[1:-1], X[2:]; A = np.linalg.norm(np.cross(b - a, c - a), axis=1); l = np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1) * np.linalg.norm(c - a, axis=1); return 2 * A / np.maximum(l, 1e-9)
def relax(sp, C, r, lead0, lead1, pins=(), clear=3.0, eclear=1.0, bend=None, skip=(), free0=0.0, free1=0.0, stiff=70.0, rounds=84, tail=0.0, rtail=None):
    """Springy wire. lead0/lead1: fixed end points (Kx3). pins: points it must pass through (clip centres). free0/free1: length at the ends where my own
    things are ignored. Where the wire bends too tightly it is made stiffer and stiffer, everywhere else it stays limp and lies close to the surface."""
    bend = bend or 6.5 * 2 * r; best = None; h = 3.0; U = None; X = dense(np.vstack([lead0, C, lead1]), h); L0, L1 = len(lead0), len(lead1); lam = np.full(len(X), stiff * max(1, r / 1.5) ** 1.5); cl, ec = clear, eclear
    a0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lead0, axis=0), axis=1))]; a1 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lead1[::-1], axis=0), axis=1))]
    U = np.zeros_like(X); bv = np.full(len(X), bend); rv = np.full(len(X), r)
    for it in range(rounds + 1):
        if it % 6 == 0:
            if it:
                k = np.r_[0, curv(X), 0]; bad = ndimage.maximum_filter1d((k > 1 / bv).astype(float) * np.clip(k * bv, 1, 3), 5); lam = np.minimum(np.where(bad > 0, lam * (1 + .8 * bad), np.maximum(lam * .85, stiff)), 1e4)
                if it >= 18:
                    Y = smooth(X); Y = np.vstack([lead0[:1], Y[1:-1], lead1[-1:]]); y = dense(Y, 2.0); d, e, *_ = sp.dist(y, 30, skip); d = np.where(~sp.is_free(y) & (d > 1.9), -d, d); s_ = np.linspace(0, clen(y), len(y)); own = (s_ >= free0) & (s_ <= s_[-1] - free1); ry = np.interp(np.linspace(0, 1, len(y)), np.linspace(0, 1, len(rv)), rv); gap = float((d - ry)[2:-2].min()); eg = float(np.where(own, e - ry, 9).min()); b_ = np.interp(np.linspace(0, 1, len(y) - 2), np.linspace(0, 1, len(bv)), bv); R = float(bend / max((curv(y) * b_)[int(free0 * .6 / 2):].max(), 1e-6)) if len(y) > int(free0 * .3) + 6 else 1e6
                    score = min(gap, 1.5) * 4 + min(eg, 0.6) * 5 + min(R / bend, 1.0) * 5
                    if best is None or score > best[0]: best = (score, Y, gap, eg, R)
                    if (gap > 1.3 and eg > 0.4 and R > bend * 0.95) or it == rounds: break
                    if gap < 1.3: cl += .5
                    if eg < .4: ec += .5
                t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; X = dense(X, h); nt_ = np.linspace(0, t[-1], len(X)); lam = np.interp(nt_, t, lam); U = np.stack([np.interp(nt_, t, U[:, j]) for j in range(3)], 1)
            n = len(X); bv = np.full(n, bend); rv = np.full(n, r); D1 = np.diff(np.eye(n), axis=0); D2 = np.diff(np.eye(n), 2, axis=0); w = np.zeros(n); tgt = np.zeros((n, 3)); m0, m1 = int(round(a0[-1] / h)), int(round(a1[-1] / h))
            for i in range(m0 + 1): w[i] = 1e6; tgt[i] = [np.interp(min(i * h, a0[-1]), a0, lead0[:, j]) for j in range(3)] if L0 > 1 else lead0[0]
            for i in range(m1 + 1): w[n - 1 - i] = 1e6; tgt[n - 1 - i] = [np.interp(min(i * h, a1[-1]), a1, lead1[::-1][:, j]) for j in range(3)] if L1 > 1 else lead1[-1]
            j = m0 + 1
            for q in pins: k = j + int(np.linalg.norm(X[j:] - q, axis=1).argmin()); k = min(k, n - m1 - 2); w[k] = 1e6; tgt[k] = q; j = k + 1
            if len(pins) and tail: bv[j + 4:] = np.maximum(tail, bend * .25); rv[j + 5:] = rtail or r
            Ki = np.linalg.inv(np.eye(n) + D2.T @ (lam[1:-1, None] * D2) + 0.35 * D1.T @ D1 + np.diag(w))
        d, e, q, m_ = sp.dist(X, 30, skip); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; own = (s_ >= free0) & (s_ <= s_[-1] - free1)
        ins = ~sp.is_free(X) & (d > 1.9); d = np.where(ins, -d, d); n1 = np.where(ins, -1.0, 1.0)[:, None] * _u(X - q); n2 = _u(X - m_); v1 = np.clip(cl + 0.4 - (d - rv), 0, 4); v2 = np.where(own, np.clip(ec + 0.3 - (e - rv), 0, 4), 0)
        U = U * np.where((v1 > 0) | (v2 > 0), 1.0, 0.8)[:, None] + 0.5 * (n1 * v1[:, None] + n2 * v2[:, None]); U *= np.minimum(1, 14 * np.maximum(1, lam / 400)[:, None] ** .5 / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9))
        U[w > 0] = 0; Xn = Ki @ (X + (n1 * v1[:, None] + n2 * v2[:, None]) * .7 + U + w[:, None] * tgt); st_ = Xn - X; Xn = X + st_ * np.minimum(1, 1.3 / np.maximum(np.linalg.norm(st_, axis=1), 1e-9))[:, None]           # small steps
        d2 = sp.tree.query(Xn, distance_upper_bound=r + 2)[0]; hold = (d2 < rv + .4) & (d2 < d) & (w == 0) & (d > 0); Xn[hold] = X[hold] + n1[hold] * .4; X = Xn                                                              # and it may lean on a wall but not go through
    return best[1], best[2], best[3], best[4]
def _u(v): return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
def rdp(C, tol=0.1, far=30.0):
    """Fewest points that keep the curve within tol."""
    C = np.asarray(C, float); keep = {0, len(C) - 1}; st = [(0, len(C) - 1)]
    while st:
        a, b = st.pop()
        if b - a < 2: continue
        p, q = C[a], C[b]; u = q - p; l = np.linalg.norm(u); w = C[a + 1:b] - p; t = np.clip((w @ u) / max(l * l, 1e-9), 0, 1); d = np.linalg.norm(w - t[:, None] * u, axis=1); i = int(d.argmax())
        if d[i] > tol or l > far: i = i if d[i] > tol else (b - a) // 2 - 1; keep.add(a + 1 + i); st += [(a, a + 1 + i), (a + 1 + i, b)]
    return np.array(sorted(keep))
class Cable:
    """A cable: centre line at 1 mm steps, radius along it, and the places where branches leave."""
    def __init__(s, id, name, C, r): s.id, s.name, s.C, s.r0 = id, name, np.asarray(C, float), r; s.kids = []; s.steps = [(0.0, r)]; s.mat = LOOM; s.tag = id; s.fn = ""; s.touch = []; s.noclip = []
    @property
    def S(s): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(s.C, axis=0), axis=1))]
    def R(s, t): return next(r for a, r in reversed(s.steps) if t >= a - 1e-6)
    def at(s, t): S_ = s.S; return np.array([np.interp(t, S_, s.C[:, i]) for i in range(3)])
    def tan(s, t): return unit(s.at(min(t + 1.5, s.S[-1])) - s.at(max(t - 1.5, 0)))
    def len(s): return float(s.S[-1])
    def solid(s, a=0.0, b=None, dr=0.0, n=None):
        """Bar from arc length a to b; steps in radius become short cones."""
        S_ = s.S; b = S_[-1] if b is None else b; k = (S_ > a + .3) & (S_ < b - .3); C = np.vstack([s.at(a), s.C[k], s.at(b)]); t = np.r_[a, S_[k], b]; i = rdp(C, 0.11 + 0.02 * s.r0); extra = [int(np.abs(t - q).argmin()) for x, _ in s.steps[1:] if a < x < b for q in (x - .8, x + .8)]; i = np.unique(np.r_[i, extra].astype(int))
        r = np.array([s.R(q) for q in t[i]]) + dr; return sweep(C[i], r, n or (18 if s.r0 > 4.5 else 14 if s.r0 > 2.2 else 12))

# ================================================================== small shapes, all at the origin pointing +Z
def hexa(af, z0, z1):
    R = af / math.sqrt(3); a = np.radians(np.arange(6) * 60); return prism(np.c_[R * np.cos(a), R * np.sin(a)], z0, z1) ^ rev([(0, z0), (af / 2, z0), (R, z0 + (R - af / 2) * .6), (R, z1 - (R - af / 2) * .6), (af / 2, z1), (0, z1)], 40)
def knurl(r, z0, z1, n=30, d=0.4): return prism(np.array([(q * math.cos(a), q * math.sin(a)) for i in range(n) for a, q in ((2 * math.pi * i / n, r), (2 * math.pi * (i + .5) / n, r - d))]), z0, z1) ^ rev([(0, z0), (r - .5, z0), (r, z0 + .5), (r, z1 - .5), (r - .5, z1), (0, z1)], 30)
def threads(r, z0, z1, p=1.0, d=0.4):
    out = [(r, z0)]; n = int((z1 - z0 - .3) / p)
    for i in range(n): z = z0 + .3 + i * p; out += [(r, z), (r - d, z + p * .3), (r - d, z + p * .5), (r, z + p * .8)]
    return out + [(r, z1)]
def stem(): return [(0, -4.95), (3.4, -4.95), (4, -4.4)] + threads(4, -4.4, -0.2) + [(4, 1.0)]
def ycyl_x(r, x0, x1, z, n=None): return cyl(r, x0, x1, n=n).rotate((0, 90, 0)).translate((0, 0, z))
def bend_to_x(z0, R, rest, n=9): t = np.linspace(0, np.pi / 2, n); return np.vstack([[0, 0, z0 - .01], np.stack([R - R * np.cos(t), 0 * t, z0 + 0.6 + R * np.sin(t)], 1), [R + rest, 0, z0 + 0.6 + R]])
def boot_spec(rb, rc, elbow):
    """End of the boot: centre and direction, in the frame of the connector (z=0 where the boot starts)."""
    if not elbow: return np.array([0, 0, max(8.0, 2.0 * rb)]), np.array([0, 0, 1.0])
    R = rb + 2.2; return np.array([R + 4.0, 0, 0.6 + R]), np.array([1.0, 0, 0])
def boot(rb, rc, elbow, ribs=False):
    """Moulded sleeve between a connector and its cable, straight or turning 90 degrees towards +X. The cable is held 4 mm deep."""
    e, d = boot_spec(rb, rc, elbow); hole = put(cyl(rc, -4, 2, n=12 if rc <= 2.2 else 14 if rc <= 4.5 else 18), e, d)
    if elbow: C = bend_to_x(0, rb + 2.2, 4.0, 9 if rb > 5 else 7); f = np.linspace(0, 1, len(C)); m = sweep(C, rb + (rc + 1.0 - rb) * f ** 1.3, 20 if rb > 5 else 14)
    else: l = e[2]; m = rev([(0, 0), (rb, 0), (rb, l * .15), (rc + 1.3 + (rb - rc - 1.3) * .45, l * .5), (rc + 1.0, l - .5), (rc + .6, l), (0, l)], 20)
    if ribs:
        for q in ((0.35, 0.7) if elbow else (0.3, 0.55)):
            i = int(q * (len(C) - 1)) if elbow else 0; p, t = (C[i], unit(C[i + 1] - C[i])) if elbow else (np.array([0, 0, e[2] * q]), Z3); m = m + put(cyl(rb + (rc + 1.0 - rb) * q ** 1.3 + 1.0, -1, 1, n=20), p, t)
        if elbow: m = m + box(rb * 1.2, 3.0, rb * .9, .4, (rb * .25, 0, rb * .55 + .3)).translate((0, 0, 0))
    m = m - cyl(rb * 3, -3, 0)
    return m - hole
def s_pressure():
    body = union([rev(stem() + [(6.0, 1.0), (6.0, 7.4), (0, 7.4)], 40), hexa(14, 1, 7.5), rev([(0, 7), (5.6, 7), (5.6, 8.2), (7, 8.9), (7, 12), (6.5, 12.3), (6.5, 13.1), (7, 13.4), (7, 19), (0, 19)], 40)]) - cyl(1.0, -6, 10) - cyl(5.4, 9.5, 20); cov = rev([(0, 19), (7, 19), (7, 20), (6.3, 20.8), (4.6, 21), (4.6, 25), (0, 25)], 40) - cyl(3.3, 20.6, 26)
    cap = rev([(0, 10.2), (3, 10.2), (3, 9.5), (5.4, 9.5), (5.4, 11.8), (4.6, 12.2), (0, 12.2)], 40); brd = union([box(9, 1.3, 6.4, 0, (0, 0, 15.4)), box(3.4, 1.4, 2.6, .2, (-2, 1.1, 14.6)), box(2, 1.0, 1.6, .2, (2.2, -1, 16.2)), box(1.4, 1.0, 3, .2, (2.6, 1, 15.4))])
    cpl = union([knurl(6.4, 21.4, 28.2, 28), cyl(4.4, 28, 30)]) - cyl(4.6, 21, 25); cpl = cpl + union([ccyl(.5, 22.4, 25.2, .15).translate(tuple(polar(1.8, 90 * k))) for k in range(4)])
    return [("body", "{n} body", "Screws into the engine and holds the pressure cell; it measures {o}.", SS, body, ["washer"]), ("cell", "{n} cell", "Thin metal disc that bends a little under pressure.", NI, cap, ["body"]), ("board", "{n} amplifier board", "Turns the tiny bending of the disc into an electric signal.", PCB, brd, ["cell"]), ("cover", "{n} cover", "Welded lid with the cable socket; it closes the body after the cell and board are in.", SS, cov, ["body"]), ("nut", "{n} plug", "Knurled plug that joins the cable to the sensor.", BLK, cpl, ["cover"])], 30.0, 4.4, False
def s_pressure_short():
    b = union([rev(stem() + [(5.8, 1.0), (5.8, 6), (6.3, 6.4), (6.3, 14.6), (0, 14.6)], 40), hexa(12, 1, 6), ycyl_x(3.0, 5.2, 11.5, 11)]) - cyl(1.0, -6, 7) - cyl(4.9, 6.8, 16); cov = rev([(0, 14.6), (6.3, 14.6), (6.3, 15.4), (5.7, 16), (0, 16)], 40); cap = rev([(0, 7.5), (3, 7.5), (3, 6.8), (4.9, 6.8), (4.9, 9.1), (4.2, 9.5), (0, 9.5)], 40); brd = box(7.2, 5.6, 1.3, 0, (0, 0, 10.15)) + box(3, 3, 1.4, .2, (-1.8, 0, 11.4)) + box(2, 2, 1, .2, (2, 1, 11.2))
    cpl = union([knurl(4.4, 8.6, 13, 20, .3), cyl(2.8, 12.9, 14)]) - cyl(3.0, 8, 11.5); return [("body", "{n} body", "Short body for tight places; it screws into the engine and measures {o}.", SS, b, ["washer"]), ("cell", "{n} cell", "Thin metal disc that bends a little under pressure.", NI, cap, ["body"]), ("board", "{n} amplifier board", "Turns the tiny bending of the disc into an electric signal.", PCB, brd, ["cell"]), ("cover", "{n} cover", "Welded lid that closes the body after the cell and board are in.", SS, cov, ["body"]), ("nut", "{n} plug", "Small screwed plug that joins the cable to the sensor.", BLK, cpl.rotate((0, 90, 0)).translate((0, 0, 11)), ["body"])], 14.0, 2.8, True
def s_pressure_neck():
    """The long pressure sensor on a slim neck, for a hole with a neighbour close beside it."""
    P, zc, rb, side = s_pressure(); up = 13.0; out = []
    for q in P:
        m = q[4]
        if q[0] == "body": m = (m ^ cyl(20, 1.0, 60)).translate((0, 0, up)); m = union([m - cyl(20, 0, up + 1.0), rev(stem() + [(5.8, 1.0), (5.8, 2.4), (3.5, 3.0), (3.5, up + 1.5), (0, up + 1.5)], 40) - cyl(1.0, -6, up + 2)]); q = (q[0], q[1], "Long body on a slim neck, for a place with a neighbour close beside the hole; it measures {o}.", q[3], one(m), q[5])
        else: q = (*q[:4], m.translate((0, 0, up)), q[5])
        out.append(q)
    return out, zc + up, rb, side
def s_temperature():
    fit = union([rev(stem() + [(5.2, 1), (5.2, 6.4), (4.4, 6.4)] + threads(4.4, 6.5, 11, .9, .35)[1:] + [(0, 11)], 40), hexa(12, 1, 6.5)]) - cyl(1.5, -6, 12); nt = union([hexa(11, 7.6, 12.8), rev([(0, 12), (5.0, 12), (4.4, 13.6), (2.6, 15.2), (0, 15.2)], 40)]) - cyl(4.4, 7, 11) - cyl(1.5, 7, 16)
    pr = rev([(0, -4.5), (1.0, -4.5), (1.5, -4)] + [(1.5, 18), (2.4, 18.8), (3.3, 19.4), (3.3, 21), (3.0, 21.3), (3.0, 22), (3.3, 22.3), (3.3, 28.6), (2.9, 29), (2.9, 30.5), (0, 30.5)], 24)
    return [("body", "{n} fitting", "Threaded fitting that holds the probe in the wall.", SS, fit, ["washer"]), ("clamp", "{n} clamp nut", "Squeezes a soft ring on to the probe so nothing leaks past it.", S321, nt, ["body"]), ("probe", "{n} probe", "Thin metal probe with two dissimilar wires inside; it measures {o}.", S321, pr, ["body"])], 30.5, 2.9, False
def s_speed():
    body = rev(stem() + threads(5, 1.0, 19, 2.0, .45) + [(5, 19), (0, 19)], 40) - cyl(3.2, -3.6, 20); cov = rev([(0, 17), (3.2, 17), (3.2, 19), (5.8, 19), (5.8, 26.4), (5.2, 27), (0, 27)], 40); mag = rev([(0, -3.6), (1.5, -3.6), (1.5, 11), (0, 11)], 24); coil = rev([(1.5, -3.4)] + [(3.0 - (i % 2) * .3, -3.4 + i * .8) for i in range(15)] + [(1.5, -3.4 + 14 * .8)], 24)
    return [("body", "{n} body", "Threaded sleeve that holds a magnet close to a toothed ring; it measures {o}.", SS, body, ["washer"]), ("cover", "{n} end cap", "Sealed end of the sensor, put on after the coil and magnet; the cable starts here.", LOOM, cov, ["body"]), ("lock", "{n} lock nut", "Locks the sensor at the right depth.", S321, hexa(14, 1.0, 5.6) - cyl(5, 0, 7), ["body"]), ("magnet", "{n} magnet", "Its field changes each time a tooth of the ring passes.", MAG, mag, ["body"]), ("coil", "{n} coil", "Turns the changing magnetic field into electric pulses.", CU, coil - cyl(1.5, -5, 12), ["magnet"])], 27.0, 4.6, False
def s_vibration():
    b = union([rev(stem() + [(5, 1), (5, 4.2), (0, 4.2)], 40), hexa(12, 1, 4.2), box(13, 13, 13, 0.9, (0, 0, 10.6)), ycyl_x(3.0, 6, 11.5, 10.6)]) - cyl(4.4, 6.2, 20); cov = b ^ box(20, 20, 6, 0, (0, 0, 18)); cov = box(13, 13, 13, 0.9, (0, 0, 10.6)) ^ box(20, 20, 6, 0, (0, 0, 18)); b = b - box(40, 40, 6, 0, (0, 0, 18)); el = rev([(0, 6.2), (3.4, 6.2), (3.4, 8.6), (4.0, 8.8), (4.0, 12.6), (3.6, 13), (0, 13)], 24)
    cpl = union([knurl(4.4, 8.6, 13, 20, .3), cyl(2.8, 12.9, 14)]) - cyl(3.0, 8, 11.5); return [("body", "{n} block", "Small cube screwed to the metal so that it shakes with it; it measures {o}.", TI, b, ["washer"]), ("crystal", "{n} crystal", "A crystal with a small weight on it gives a voltage when shaken.", SIN, el, ["body"]), ("cover", "{n} lid", "Welded lid that closes the block after the crystal is in.", TI, cov, ["body"]), ("nut", "{n} plug", "Small screwed plug that joins the cable to the sensor.", BLK, cpl.rotate((0, 90, 0)).translate((0, 0, 10.6)), ["body"])], 14.0, 2.8, True
def washer(): return rev([(4, 0.1), (4.2, 0), (6.4, 0), (6.6, .2), (6.6, .8), (6.4, 1.0), (4.2, 1.0), (4, .9)], 40)
KIND = {"neck": (s_pressure_neck, "Pressure sensor"), "short": (s_pressure_short, "Pressure sensor"), "pressure": (s_pressure, "Pressure sensor"), "temperature": (s_temperature, "Temperature probe"), "speed": (s_speed, "Speed sensor"), "vibration": (s_vibration, "Vibration sensor")}
def socket_plug(r, hole):
    """Plug on a cable socket of another module. z=0 is the rim of the socket, r its outside radius."""
    return union([knurl(r + 2.0, -1.6, 7.4, 30), rev([(0, 7), (r + .4, 7), (r - .2, 8.4), (r - .4, 11), (0, 11)], 30)]) - cyl(r, -3, 0)
JR = {"S": 6.0, "M": 8.5, "L": 11.5}
def jack(sz):
    """Round connector on the controller, in layers from the wall (z=0) out: socket, insert, pins, plug, screw ring."""
    r = JR[sz]; a = r + 3.2; sc = [(x * (a - 2.1), y * (a - 2.1)) for x in (1, -1) for y in (1, -1)]; n = {"S": 4, "M": 6, "L": 9}[sz]; pin = [(0, 0)] + [tuple(polar((r - 1.5) * .52, 360 * k / n)[:2]) for k in range(n)]
    sh = union([prism(np.array(rounded([(-a, -a), (a, -a), (a, a), (-a, a)], 1.8).to_polygons()[0]), 0, 2.2), rev([(0, -6.2), (r, -6.2), (r, 2.2)] + threads(r, 2.4, 9.6, 1.4, .45) + [(r, 10), (0, 10)], nseg(r))]) - cyl(r - 1.5, -8, 11); sh = cut(sh, [cyl(1.0, -1, 3, n=14).translate((*q, 0)) for q in sc])
    holes = [cyl(.6, -9, 9, n=10).translate((*q, 0)) for q in pin]; ins = cut(cyl(r - 1.5, -6.2, 3), holes); plug = cut(rev([(0, 3), (r - 1.5, 3), (r - 1.5, 10), (r - .3, 10), (r - .3, 15.4), (r - .8, 16), (r - .8, 17), (0, 17)], nseg(r)), holes)
    nut_ = knurl(r + 2.4, 3.0, 14, int(r * 4), .45) - cyl(r, 0, 10) - cyl(r - .3, 9, 16)
    return dict(shell=sh, insert=ins, plug=plug, ring=nut_, pin=cyl(.6, -8.5, 9, n=10), pins=pin, screws=sc, zc=17.0, rb=r - .8, r=r)
def cap_shape(r): return union([knurl(r + 2.2, 2.6, 13, int(r * 4), .45), rev([(0, 12.8), (r + .6, 12.8), (r - .6, 14), (0, 14)], 30)]) - cyl(r, 0, 10)

def kind_name(id):
    """Families that share one explanation (src/why/harness.py)."""
    import re
    m = re.match(r"(?:j_[a-z]+\d?|veh)_(shell|insert|pin|screw|cap|plug|ring|boot)\d*$", id)
    if m and id not in ("veh_ring", "veh_boot"): return "hw_socket_" + m[1] if m[1] in ("shell", "insert", "pin", "screw", "cap") else {"plug": "hw_plug_core", "ring": "hw_plug_ring", "boot": "hw_plug_clamp"}[m[1]]
    if id.startswith("c_t_"): return "hw_main_cable"
    if id.startswith("c_hv"): return "hw_ignition_cable"
    if id.startswith("c_"): return "hw_branch_cable"
    if re.match(r"h[vw]\d_boot", id): return "hw_ignition_cable_boot"
    if re.match(r"sk\d+_boot", id): return "hw_motor_cable_end"
    if re.match(r"(left|right)_(wire|core|filler)", id): return "hw_inner_" + re.match(r"(left|right)_(wire|core|filler)", id)[2]
    if id.endswith("_boot"): return "hw_cable_boot"
    if id.endswith("_band"): return "hw_cable_band"
    if id.endswith("_label"): return "hw_cable_band_label"
    m = re.match(r"([a-z]+)\d+_washer", id)
    return "hw_sensor_washer" if m else ""
def protos(k, mk):
    if k not in common.PROTO: common.PROTO[k] = mk()
    return common.PROTO[k]
class Bag:
    def __init__(s): s.P = []; s.ids = set()
    def add(s, id, name, fn, mat, solid, ex=(0, 0, 0), touches=(), heat=None):
        k = kind_name(id); id = "hw_" + id; s.ids.add(id); s.P.append(Part(id, name, G, fn, mat, solid, tuple(float(x) for x in ex), ["hw_" + t if not t.startswith("=") else t[1:] for t in touches], heat, kind=k)); return s.P[-1]
# ================================================================== engine controller
BX = dict(x=45.0, y0=96.0, y1=146.0, z0=290.0, z1=385.0); BC = np.array([0, 121.0, 337.5]); BOXEX = np.array([0, 95.0, 0])
def box_holes():      # controller mounting holes, from the pad in the contract
    p = L.PADS["BOX"]; return [np.array([x, p["pos"][1], p["pos"][2] + z]) for x in (-(p["w"] - 14) / 2, (p["w"] - 14) / 2) for z in (-(p["h"] - 14) / 2, (p["h"] - 14) / 2)]
_JK = {}
def roots():
    """Connectors on the controller: name, place, direction, size, way the cable turns (None: straight), what for."""
    x, y0, y1, z0, z1 = BX["x"], BX["y0"], BX["y1"], BX["z0"], BX["z1"]
    return {"left": ((-x, 126, 311), (-1, 0, 0), "L", (0, 0, -1), "all sensors on the methane pump side"), "right": ((x, 126, 311), (1, 0, 0), "L", (0, 0, -1), "all sensors on the oxygen pump side"),
            "actl": ((-x, 126, 347), (-1, 0, 0), "M", (0, .35, -1), "the left steering motor"), "actr": ((x, 126, 347), (1, 0, 0), "M", (0, .35, -1), "the right steering motor"),
            "back": ((-30, 121, z0), (0, 0, -1), "M", None, "the bypass valve and the rear sensors"), "plug": ((-7, 121, z0), (0, 0, -1), "S", None, "the probes inside the plug"),
            "vehicle": ((-1, 122, z1), (0, 0, 1), "L", None, "power and commands from the vehicle"), "upl": ((-30, 122, z1), (0, 0, 1), "M", (-1, .2, 0), "igniter box 1 and the top of the methane pump"), "upr": ((28, 122, z1), (0, 0, 1), "M", (1, .2, 0), "igniter box 2 and the top of the oxygen pump"),
            "spare1": ((-x, 126, 373), (-1, 0, 0), "S", "cap", "ground tests"), "spare2": ((x, 126, 373), (1, 0, 0), "S", "cap", "loading the control program")}
def controller(B):
    x, y0, y1, z0, z1 = BX["x"], BX["y0"], BX["y1"], BX["z0"], BX["z1"]; W = 3.0; rim = 6.2; c = BC; e = BOXEX
    out = box(2 * x, y1 - y0, z1 - z0, 1.6, (0, (y0 + y1) / 2, c[2])); hs = out - box(2 * (x - rim), 60, z1 - z0 - 2 * rim, .8, (0, y0 + W + 30, c[2])); lb = []         # straight walls: all that goes in comes through the open side
    for i in range(5): lb += [(sx * (x - 2.9), z0 + 2.9 + (z1 - z0 - 5.8) * i / 4) for sx in (-1, 1)]
    for i in range(1, 4): lb += [(-x + 2.9 + (2 * x - 5.8) * i / 4, z) for z in (z0 + 2.9, z1 - 2.9)]
    Y = lambda px, pz, m, y: m.rotate((-90, 0, 0)).translate((px, y, pz)); bosses = [Y(q[0], q[2], ccyl(6.5, 0, 8, .5), y0) for q in box_holes()]
    side = [box(1.6, 11, 2.0, 0.3, (s * (x + .6), 105, z)) for s in (-1, 1) for z in np.arange(300, 377, 5.5)]
    hs = union([hs] + bosses + side); RT = roots(); cutj = [put(cyl(JR[v[2]], -8, 3, n=nseg(JR[v[2]])), v[0], v[1], up=Z3 if abs(v[1][2]) < .5 else (1, 0, 0)) for v in RT.values()]
    g0, g1 = 4.6, 5.8; groove = box(2 * (x - g0), 1.4, z1 - z0 - 2 * g0, 0, (0, y1 - .7 + .0, c[2])) - box(2 * (x - g1), 3, z1 - z0 - 2 * g1, 0, (0, y1, c[2])); hs = cut(hs, cutj + [Y(px, pz, cyl(1.5, -7.4, 1, n=24), y1) for px, pz in lb] + [Y(q[0], q[2], cyl(2.5, -1, 5), y0) + Y(q[0], q[2], cyl(1.0, 5.5, 9, n=nseg(1.0)), y0) for q in box_holes()] + [groove])
    B.add("box_housing", "Engine controller housing", "Finned metal box that keeps the engine's computer dry, cool and quiet.", BLK, one(hs), e, ["=st_box_tray"])
    B.add("box_gasket", "Engine controller gasket", "Soft ring squeezed under the lid so no moisture gets in.", ORG, groove, e * 1.6, ["box_housing"])
    lid = box(2 * x, 3.2, z1 - z0, .7, (0, y1 + 1.6, c[2])) + union([box(1.5, 8.0, z1 - z0 - 18, .35, (px, y1 + 6.4, c[2])) for px in np.arange(-33, 33.1, 5.5)]) + box(2 * (x - rim) - 1, 1.6, z1 - z0 - 2 * rim - 1, .3, (0, y1 - .7, c[2])); lid = cut(lid, [Y(px, pz, cyl(1.65, -5, 9, n=24), y1) for px, pz in lb])
    lid = lid - box(24, 12, 15, 0, (16.5, y1 + 9.2, z1 - 24)); B.add("box_lid", "Engine controller lid", "Finned lid that closes the controller and sheds its heat.", BLK, one(lid), e * 2.4, ["box_housing", "box_gasket"])
    B.add("box_plate", "Engine controller name plate", "Blank plate where the maker would mark the unit.", AL, box(22.5, .8, 13.5, .2, (16.5, y1 + 3.6, z1 - 24)), e * 2.9, ["box_lid"])
    for i, (px, pz) in enumerate(lb): B.add(f"box_lid_bolt{i+1:02d}", f"Engine controller lid bolt {i+1}", "Presses the lid on to its gasket.", BOLT, inst("bolt3_10", lambda: bolt(3, 10, "socket"), place_matrix((px, y1 + 3.2, pz), (0, 1, 0), 17 * i)), e * 3.0, ["box_lid", "box_housing"])
    for i, q in enumerate(box_holes()): B.add(f"box_fix{i+1}", f"Engine controller fixing bolt {i+1}", "Holds the controller on its shock-mounted plate.", BOLT, inst("bolt5_16", lambda: bolt(5, 16, "hex"), place_matrix(q - [0, 12.0, 0], (0, -1, 0), 25 * i)), e * .4, ["box_housing", "=st_box_tray"])
    # inside: link board on the four posts at the back, two boards that slide into it along guides, all through the open side
    yb = y0 + 8; hx = x - rim; B.add("box_backplane", "Controller link board", "Circuit board at the back that joins the two sliding boards to the sockets.", PCB, cut(box(74, 1.6, 78, 0, (0, yb + .8, c[2])), [Y(q[0], q[2], cyl(1.0, -1, 3, n=nseg(1.0)), yb) for q in box_holes()]), e * 1.05, ["box_housing"])
    for i, q in enumerate(box_holes()): B.add(f"box_lscrew{i+1}", f"Controller link board screw {i+1}", "Holds the link board on its post.", BOLT, inst("bolt2_4", lambda: bolt(2, 4.0, "socket"), place_matrix((q[0], yb + 1.6, q[2]), (0, 1, 0), 21 * i)), e * 1.3, ["box_backplane", "box_housing"])
    for k, z in enumerate((329.0, 360.0)):
        nm = ("Sensor", "Command")[k]; ya = yb + 1.6; B.add(f"box_board{k+1}", f"{nm} circuit board", ("Reads all the sensors and turns their signals into numbers.", "Decides how far each valve opens and drives the valve motors.")[k], PCB, box(2 * (hx - 2.8), y1 - 4 - ya - 4, 1.6, 0, (0, (y1 - 4 + ya + 4) / 2, z)), e * (1.75 + .2 * k), [f"box_edge{k+1}"])
        B.add(f"box_edge{k+1}", f"{nm} circuit board socket", "Slot on the link board that the sliding board plugs into.", LOOM, box(51, 8, 5.6, .5, (0, ya + 4, z)) - box(80, 8, 1.6, 0, (0, ya + 8, z)), e * 1.2, ["box_backplane"])
        for s in (-1, 1): B.add(f"box_guide{k+1}{'l' if s < 0 else 'r'}", f"{nm} circuit board guide, {'left' if s < 0 else 'right'}", "Channel that holds the edge of the board and carries its heat to the wall.", ALC, box(4.2, y1 - 5 - ya - 9, 4.4, .4, (s * (hx - 2.1), (y1 - 5 + ya + 9) / 2, z)) - box(4.2, 80, 1.6, 0, (s * (hx - 4.9), y1, z)), e * 1.5, ["box_housing", f"box_board{k+1}"])
        chips = [("Processor", (18, 18, 2.6), (-17, 128)), ("Memory", (9, 13, 1.8), (0, 122)), ("Memory", (9, 13, 1.8), (11.5, 122)), ("Converter", (8, 8, 2.2), (0, 135.5)), ("Converter", (8, 8, 2.2), (11, 135.5)), ("Driver", (7, 9, 2.4), (22.5, 121)), ("Driver", (7, 9, 2.4), (22.5, 133))]; cnt = {}
        for j, (w, d, (px, py)) in enumerate(chips):
            cnt[w] = cnt.get(w, 0) + 1; X = -px if k else px; mk = lambda d=d: union([box(d[0] - 1.4, d[1] - 1.4, d[2] - .3, .3, (0, 0, d[2] / 2 + .15))] + [box(d[0], .5, .7, 0, (0, q, .35)) for q in np.arange(-d[1] / 2 + 1.4, d[1] / 2 - 1.3, 1.6)])
            B.add(f"box_chip{k+1}{j+1}", f"{nm} board {w.lower()} chip {cnt[w]}", {"Processor": "Runs the control program many times a second.", "Memory": "Keeps the program and the recorded data.", "Converter": "Turns voltages into numbers the processor can read.", "Driver": "Switches the current for motors and coils."}[w], LOOM, inst(f"chip{d[0]}_{d[2]}", mk, place_matrix((X, py, z + .8), Z3)), e * (1.75 + .2 * k) + [0, 0, 6], [f"box_board{k+1}"])
        for j, (px, py) in enumerate(((-31, 119.5), (-31, 127), (-31, 134.5), (30.5, 119.5), (30.5, 127), (30.5, 134.5))):
            B.add(f"box_cap{k+1}{j+1}", f"{nm} board storage capacitor {j+1}", "Holds a small store of electricity that smooths the supply.", AL if j % 2 else BLU, inst("capac", lambda: rev([(0, 0), (3.2, 0), (3.2, .8), (2.9, 1.1), (3.2, 1.4), (3.2, 7.2), (2.8, 7.6), (0, 7.6)], 24), place_matrix((-px if k else px, py, z + .8), Z3)), e * (1.75 + .2 * k) + [0, 0, 9], [f"box_board{k+1}"])
    E = {}; nl = 0
    for k, (p, d, sz, turn, what) in RT.items():
        J = _JK.setdefault(sz, None) or jack(sz); _JK[sz] = J; M = place_matrix(p, d, up=Z3 if abs(d[2]) < .5 else (1, 0, 0)); ex = e + np.array(d) * 30; nm = f"Controller socket for {what}"; T_ = lambda q: "hw" + sz + q
        B.add(f"j_{k}_shell", nm, "Metal socket on the controller wall where a cable plugs in.", SS, inst(T_("sh"), lambda: J["shell"], M), ex, ["box_housing"]); B.add(f"j_{k}_insert", nm + ", insert", "Insulating disc that holds the contact pins apart.", PTFE, inst(T_("in"), lambda: J["insert"], M), ex, [f"j_{k}_shell"])
        for i, q in enumerate(J["pins"]): B.add(f"j_{k}_pin{i+1}", f"{nm}, pin {i+1}", "Carries one signal through the wall of the controller.", CU, inst(T_("pi"), lambda: J["pin"], M @ place_matrix((*q, 0))), ex, [f"j_{k}_insert"])
        for i, q in enumerate(J["screws"]): B.add(f"j_{k}_screw{i+1}", f"{nm}, screw {i+1}", "Holds the socket on the controller.", BOLT, inst("jscr", lambda: rev([(0, 0), (1.0, 0), (1.0, 2.2), (1.8, 2.2), (1.9, 2.4), (1.9, 3.4), (1.5, 3.9), (0, 3.9)], 14), M @ place_matrix((*q, 0))), ex * 1.1, [f"j_{k}_shell"])
        if turn == "cap": B.add(f"j_{k}_cap", nm + ", cap", "Keeps dirt out of a socket that is only used on the ground.", BLK, inst("hwcap", lambda: cap_shape(J["r"]), M), ex * 1.5, [f"j_{k}_shell"]); continue
        B.add(f"j_{k}_plug", f"Plug for {what}", "The cable half of the connector.", SS, inst(T_("pl"), lambda: J["plug"], M), ex * 1.3, [f"j_{k}_insert"]); B.add(f"j_{k}_ring", f"Plug for {what}, screw ring", "Knurled ring that pulls plug and socket together.", BLK, inst(T_("ri"), lambda: J["ring"], M), ex * 1.4, [f"j_{k}_shell", f"j_{k}_plug"])
        if k in ("left", "right", "actl", "actr", "vehicle"):                                     # a few leads from the pins to the link board
            for i, q in enumerate(J["pins"][1:4] if sz == "M" else J["pins"][2:5]):
                a, n_ = at(M, (*q, -8.5)), -unit(d); yb_ = y0 + 9.6; nl += 1; C = [a, a + n_ * 2.5, (np.sign(d[0]) * 31.5, a[1] - 7, a[2]), (np.sign(d[0]) * 32.5, yb_ + 3, a[2]), (np.sign(d[0]) * 32.5, yb_, a[2])] if abs(d[0]) > .5 else [a, a + n_ * 2.5, (a[0], a[1] - 8, 371.5), (a[0], yb_ + 3, 371), (a[0], yb_, 371)]
                B.add(f"box_lead{nl}", f"Controller inner lead {nl}", "Carries a signal or supply from a socket to the link board.", (ORG, WHT, BLU)[i], sweep(spline(C, 16, n_, (0, -1, 0)), .6, 8), e * 1.4, [f"j_{k}_pin{(1 if sz == 'M' else 2) + i + 1}", "box_backplane"])
        E[k] = dict(M=M @ place_matrix((0, 0, J["zc"])), rb=J["rb"], turn=turn, touch=f"j_{k}_plug", what=what, ex=ex * 1.4, d=unit(d))
    return E

# ================================================================== the cable tree
def rof(w): return round(1.45 * max(w, 1) ** 0.48, 2)
class Leaf:
    """One cable end: options = [(exit point, direction, matrix of the boot, elbow?)]"""
    def __init__(s, id, name, w, r, opts, rb, tag, touch, root, ex, mat=LOOM): s.__dict__.update(locals()); del s.__dict__["s"]
def leaf_options(M, zc, rb, rc, side, step=45):
    """Ways a cable can leave a connector whose boot starts at local z=zc."""
    out = []; S_ = M @ place_matrix((0, 0, zc))
    for el in (False, True):
        for a in ([0] if not el else range(0, 360, step)):
            Q = S_ @ place_matrix((0, 0, 0), (0, 0, 1), a); e, d = boot_spec(rb, rc, el); out.append((at(Q, e - 4 * d), dirn(Q, d), Q, el))
    return out
def sensors(B, sp, BO):
    """Bodies of all sensors; returns their cable ends."""
    LV = []; cnt = {}
    for q in BO:
        f, nm = KIND[q["what"]]; cnt[q["what"]] = cnt.get(q["what"], 0) + 1; n = f"{nm} {cnt[q['what']]}"; k = f"{dict(pressure='press', temperature='temp', speed='speed', vibration='vibra')[q['what']]}{cnt[q['what']]:02d}"; o = q["of"] if q["what"] != "vibration" else "shaking of the " + q["of"].replace("shaking of the ", "")
        kd = q["what"]
        if kd == "pressure":                                                                      # no room for the long body: use the short one
            X = q["pos"] + q["dir"] * (q["h"] + np.arange(8, 37, 4))[:, None]; room = sp.tree.query(X)[0]; bad = room < 7.6
            if bad.any() or not sp.is_free(X).all(): kd = "neck" if (room[2:] > 7.6).all() and room[0] > 3.7 else "short"; say(n, q["owner"], kd, "body, room along it", np.round(room).astype(int).tolist())
        q["kd"] = kd; f = KIND[kd][0]; parts, zc, rb, side = _SH.setdefault(kd, None) or f(); _SH[kd] = (parts, zc, rb, side); q["zs"] = 11.0 if kd == "short" else 10.6; M = place_matrix(q["pos"] + q["dir"] * q["h"], q["dir"]); ex = q["dir"] * 45; best = [0]
        q.update(M=M, id=k, n=n, o=o, parts=parts, zc=zc, rb=rb, side=side, ex=ex); LV.append(q)
    return LV
_SH = {}
def rim_of(p, d):
    """Open end of a round cable socket stored by another module: rim centre and outside radius there."""
    a = p["v"] @ d; k = a > a.max() - .05; v = p["v"][k]; c = (v.max(0) + v.min(0)) / 2; r = np.linalg.norm((v - c) - ((v - c) @ d)[:, None] * d, axis=1).max(); k = a > a.max() - 1.6; w = p["v"][k] - c; return c, float(r)
def turn_in(sp, W, p, d, r):
    """If the way arrives from behind a plug, give it a proper half circle in front of the plug instead of a hairpin."""
    W = np.asarray(W, float).reshape(-1, 3); rho = 2.6 * 2 * r
    if len(W) < 4: return W
    l = np.linalg.norm(W - p, axis=1); far = np.where(l > 2.4 * rho + 8)[0]
    if not len(far): return W
    k = far[-1]; q = W[k] - p
    if q @ d > 0.25 * np.linalg.norm(q): return W                                                 # comes from the front: nothing to do
    lat = q - d * (q @ d); m = np.linalg.norm(lat); best = None
    for a in range(0, 360, 30):
        M = place_matrix(p, d); v = M[:3, 0] * math.cos(math.radians(a)) + M[:3, 1] * math.sin(math.radians(a)); X = np.array([p + d * (10 + rho * math.sin(t)) + v * rho * (1 - math.cos(t)) for t in np.linspace(.2, np.pi, 7)]); c = sp.tree.query(X)[0].min(); fr = sp.is_free(X).all(); sc = min(c - r, 6) + (0 if fr else -9) + 5 * (v @ lat) / max(m, 8)
        if best is None or sc > best[0]: best = (sc, X)
    return np.vstack([W[: k + 1], best[1][::-1]])
def route(sp, net, lead0, W, lead1, r, pins=(), tag="", skip=(), free0=0., free1=0., bend=None, clear=3.0, tail=0., rtail=None, both=False):
    lead0, lead1 = np.asarray(lead0, float), np.asarray(lead1, float); W = turn_in(sp, W, lead1[-1], unit(lead1[0] - lead1[-1]), rtail or r)
    if both: W = turn_in(sp, W[::-1], lead0[0], unit(lead0[-1] - lead0[0]), r)[::-1]
    bend = bend or 6.0 * 2 * r; Y, g, e, R = relax(sp, W, r, lead0, lead1, pins, clear=clear, bend=bend, skip=skip, free0=free0, free1=free1, tail=tail, rtail=rtail)
    if g < .5 or e < .2:                                                                         # second try, limper and further off
        Z = relax(sp, W, r, lead0, lead1, pins, clear=clear + .8, eclear=1.6, bend=bend * .55, skip=skip, free0=free0, free1=free1, tail=tail * .6, rtail=rtail, stiff=15.0)
        if min(Z[1], 1) + min(Z[2], 1) > min(g, 1) + min(e, 1): Y, g, e, R = Z
    if g < .3 and not len(pins) and len(W) > 3:                                                  # third try: look for another way that avoids the tight spot
        y = dense(Y, 2.0); d = np.where(sp.is_free(y), sp.tree.query(y)[0], 0); Net.avoid = cKDTree(y[2:-2][(d[2:-2] - r) < .6]); a, b = W[0], W[-1]; D, K = net.solve(a[None], min(r, 3.0), clear=3.5); w = net.walk(K, b); Net.avoid = None
        Z = relax(sp, turn_in(sp, w, lead1[-1], unit(lead1[0] - lead1[-1]), r), r, lead0, lead1, pins, clear=clear, bend=bend * .7, skip=skip, free0=free0, free1=free1, stiff=30.0); tag += " (2nd way)"
        if min(Z[1], 1) + min(Z[2], 1) > min(g, 1) + min(e, 1): Y, g, e, R = Z
    say(f"{tag:34s} r{r:4.1f} length {clen(Y):5.0f}  gap to engine {g:5.2f}  to own {e:5.2f}  bend R/D {R/2/r:4.1f}"); STAT.append((tag, r, clen(Y), g, e, R)); return Y
STAT = []
def pick(net, D, lf, r):
    """Best way out of a connector: cheap to reach, and room for the boot and the first bit of cable."""
    best = None
    for o in lf.opts:
        p, d, Q, el = o; z_ = reach(r); X = p + d * np.arange(4, z_ + 8, 3)[:, None]; a, e, *_ = net.sp.dist(X, 20, (lf.tag,)); m = min((a - r).min(), (e - r).min() + 1.0); j = int(net.near(p + d * z_)[0]); c = D[j] + (0 if m > 2.5 else (2.5 - m) * 25) + (10 if el else 0) + np.linalg.norm(net.X[j] - p - d * z_) * 4
        if not el and np.dot(d, Z3) < -.6: c += 5
        if best is None or c < best[0]: best = (c, o)
    return best[1]
def shoot(sp, net, l, w, stem, wt, n, smin):
    """Route one branch for good: leave the stem at a shallow angle, follow the found way, enter the plug straight."""
    r = max(min(rof(wt), 3.5), l.r); S_ = stem.S; s_ = float(S_[cKDTree(stem.C).query(w[0])[1]]); q = w[min(len(w) - 1, int(30 / net.h))]; t = stem.tan(s_); rev_ = (q - w[0]) @ t < -0.3 * np.linalg.norm(q - w[0]) - 1; sg = -1 if rev_ else 1; hi_ = stem.len() - 30; lo_ = min(max(smin, 10 + 20 * rev_), hi_)
    sa = float(np.clip(s_ - sg * (12 + stem.r0), lo_, hi_))
    for o in sorted(range(-96, 97, 8), key=abs):                                                  # keep moulded joints apart on the stem
        x = sa + o
        if lo_ <= x <= hi_ and all(abs(x + 12 * sg - y - 12 * k[-1]) > 31 for y, *k in stem.kids): sa = x; break
    p0 = stem.at(sa); t = stem.tan(sa) * sg; f = q - p0; f = f - t * (f @ t); a, e, near, _ = sp.dist(p0[None], 40, (stem.tag,)); aw = p0 - near[0]; aw = aw - t * (aw @ t); f = (_u(f[None]) + 0.35 * _u(aw[None]))[0]; f = unit(f - t * (f @ t)); rp = stem.R(sa)
    z = max(1.0, r / 2.2); L0 = np.array([p0, p0 + t * 6 * z + f * (rp * .2), p0 + t * 12 * z + f * (rp * .55 + r * .3)]); mid = [x for x in w if np.linalg.norm(x - p0) > 27 * z or ((x - p0) @ t > 24 * z and (x - p0) @ f > 0)]; p, d = l.opt[0], l.opt[1]; mid = [x for x in mid if np.linalg.norm(x - p) > 14]
    mid = np.array([p0 + t * 24 * z + f * (rp + r + .6)] + mid).reshape(-1, 3)
    C = route(sp, net, L0, mid, np.array([p + d * 9, p]), r, tag=f"{l.id} on {stem.id}" + (f" x{n}" if n > 1 else ""), skip=(l.tag,), free0=30 * z + rp, free1=0.0, bend=(5.0 if n > 2 else 6.0) * 2 * r); c = Cable(l.id, l.name, C, r); c.leaf = l; c.w = wt; c.root = stem.root; stem.kids.append((sa, wt, c, f, sg)); sp.add_curve(C, r, c.id); return c
def grow(sp, stem, leaves, done, smin=26.0):
    """Hang leaves on a trunk. First the plan: always join the nearest free end to the net of cables found so far, whatever cable that is (so the
    branches share ways like a real loom). Then every branch is laid for good, parents first, with the thickness its number of wires needs."""
    if not leaves: return
    X = np.array([l.opts[0][0] for l in leaves] + [l.opts[0][0] + l.opts[0][1] * 20 for l in leaves]); k = (stem.S >= smin) & (stem.S <= stem.len() - 34); src = stem.C[k][::3]; root = stem.S[k][::3]
    lo, hi = np.minimum(X.min(0), src.min(0)) - 30, np.maximum(X.max(0), src.max(0)) + 30; vol = np.prod(hi - lo); h = 3.0 if vol < 2.5e6 else 4.0 if vol < 9e6 else 5.0; net = Net(sp, lo, hi, h); n = len(net.X)
    c = net.cost(3.2, 4.4) if sum(l.w for l in leaves) > 6 else net.cost(2.3, 3.5); I, J, W = [], [], []
    for a, b, l_ in net.pairs: I.append(a); J.append(b); W.append(l_ * (c[a] + c[b]) / 2)
    W = np.concatenate(W); M0 = csr_matrix((W, (np.concatenate(I), np.concatenate(J))), shape=(n, n)); M0 = (M0 + M0.T).tocsr(); own = {int(j): (stem.id, 0.15 * float(q)) for j, q in zip(net.near(src), root)}; todo = list(leaves); plan = {}; D = np.full(n, np.inf); Q = np.full(n, -9, int); new = own
    while todo:
        k = np.array(list(new)); w0 = np.array([new[j][1] for j in k]); V = csr_matrix((w0 + 1e-3, (np.zeros(len(k), int), k)), shape=(1, n)); from scipy.sparse import vstack, hstack
        A = vstack([hstack([M0, csr_matrix((n, 1))]), hstack([V, csr_matrix((1, 1))])]).tocsr(); d_, q_ = dijkstra(A, directed=True, indices=n, return_predecessors=True); m = d_[:n] < D - 1e-6; D[m] = d_[:n][m]; Q[m] = np.where(q_[:n][m] == n, -9, q_[:n][m])
        for l in todo: l.opt = pick(net, D, l, l.r); l.end = int(net.near(l.opt[0] + l.opt[1] * reach(l.r))[0]); l.D = D[l.end]
        l = min(todo, key=lambda l: l.D); todo.remove(l); w = [l.end]
        while Q[w[-1]] >= 0 and w[-1] not in own or (len(w) == 1 and w[-1] not in own and Q[w[-1]] >= 0): w.append(int(Q[w[-1]]))
        w = w[::-1]; up = own.get(w[0], (stem.id, 0))[0]; plan[l.id] = [l, up, net.X[w]]; L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(net.X[w], axis=0), axis=1))]; base = own.get(w[0], (0, 0))[1]; new = {}
        for j, s_ in zip(w[2:-max(3, int(26 / h))], L_[2:]):
            if s_ > 34 and j not in own: new[j] = (l.id, base + 0.5 * s_); 
        own = {**own, **new}
        if not new: new = {w[0]: own.get(w[0], (0, 0.0))}
    kids = {}; [kids.setdefault(v[1], []).append(i) for i, v in plan.items()]; wt = lambda i: plan[i][0].w + sum(wt(k) for k in kids.get(i, []))
    cnt = lambda i: 1 + sum(cnt(k) for k in kids.get(i, [])); by = {stem.id: stem}
    def lay(par):
        for i in sorted(kids.get(par, []), key=lambda i: -wt(i)):
            l, _, w = plan[i]; by[i] = shoot(sp, net, l, w, by[par], wt(i), cnt(i), smin if par == stem.id else 30.0); done.append(by[i]); put_boot(sp, l); lay(i)
    lay(stem.id)
def put_boot(sp, l): p, d, Q, el = l.opt; sp.extra.append((cKDTree(np.array([p, p - d * 4])), l.rb * .9, l.tag))
def tree(sp, E, LV, studs, HV=()):
    """All cables of the engine."""
    done = []; azs = [(math.degrees(math.atan2(M[1, 2], M[0, 2])) % 360, M[2, 3], k) for k, M in studs.items()]; azd = {k: a for a, z, k in azs}; sel = lambda lo, hi, z0, z1, rv=False: [k for a, k in sorted([((a - lo) % 360, k) for a, z, k in azs if (a - lo) % 360 < (hi - lo) % 360 and z0 < z < z1], reverse=rv)]
    for rt, idx in (("left", sel(97, 268, 0, 240)), ("right", sel(272, 83, 0, 240, True)), ("upl", sel(140, 268, 240, 500)), ("upr", sel(272, 45, 240, 500, True)), ("actl", ()), ("actr", ()), ("back", sel(97, 118, 0, 240)), ("plug", ()), ("vehicle", ())):
        lv = [l for l in LV if l.root == rt]; Net.inner = rt == "plug"
        if not lv: continue
        e = E[rt]; wt = sum(l.w for l in lv); r = max(rof(wt), 5.0 if rt in ("left", "right") else 2.2); el = e["turn"] is not None; Q = e["M"] @ (place_matrix((0, 0, 0)) if not el else np.eye(4))
        if rt == "plug": r = 2.3
        o_ = at(e["M"], (0, 0, 0)); a0 = math.degrees(math.atan2(o_[1], o_[0])) % 360; far = lambda i: (azd[i] - a0 + 180) % 360 - 180; idx = [i for i in idx if rt == "back" or (far(i) > 8 if rt in ("left", "upl") else far(i) < -8)]
        if el:
            x = np.linalg.inv(e["M"][:3, :3]) @ np.array(e["turn"], float); a0 = math.degrees(math.atan2(x[1], x[0])); Q = e["M"] @ place_matrix((0, 0, 0), (0, 0, 1), a0)
            tg = [stud_pin(sp, studs[idx[0]], r)["c"]] if idx else [l.opts[0][0] + l.opts[0][1] * 20 for l in lv]; X = np.array([o_] + tg); net = Net(sp, X.min(0) - 60, X.max(0) + 60, 4.0 if len(tg) > 1 else 5.0); Dv = sum(net.solve(q[None], r, clear=3.2)[0] for q in tg); ops = [(at(q, boot_spec(e["rb"], r, True)[0]), dirn(q, boot_spec(e["rb"], r, True)[1]), q, True) for q in [e["M"] @ place_matrix((0, 0, 0), (0, 0, 1), a) for a in range(0, 360, 30)]]; lf = Leaf("x", "", 1, r, ops, 0, "j_" + rt, "", rt, 0); Q = pick(net, Dv, lf, r)[2]
        b, d = boot_spec(e["rb"], r, el); d = dirn(Q, d); p = at(Q, b) - 4 * d; e.update(Q=Q, el=el, r=r); P, L0 = [], np.array([p, p + d * 9]); X = np.array([p] + [l.opts[0][0] for l in lv])
        for i in idx: P.append(dict(stud_pin(sp, studs[i], r), n=i))
        for i, a in enumerate(P):                                                                # run each clip in the direction of travel
            q = P[i + 1]["c"] if i + 1 < len(P) else a["c"] * 2 - P[i - 1]["c"]; o = P[i - 1]["c"] if i else p; a["t"] = a["t"] * (1 if a["t"] @ (q - o) > 0 else -1)
        if rt == "plug" and "pl_frame_deck" in sp.ids:                                          # through the widest hole of the upper frame ring
            q = sp.pts[sp.idx == sp.ids.index("pl_frame_deck")]; zm = float((q[:, 2].min() + q[:, 2].max()) / 2); g = np.array([polar(R, a, zm) for R in range(40, 80, 3) for a in range(0, 360, 5)]); d_ = np.where(sp.is_free(g), np.minimum(sp.tree.query(g)[0], 12), 0) - .02 * np.linalg.norm(g - X[1:].mean(0), axis=1); v = g[int(d_.argmax())]; P.append(dict(c=v, t=-Z3, sg=0, M=None, r=r)); say("plug cable passes the frame ring at", np.round(v).tolist())
        X = np.vstack([X] + [a["c"][None] for a in P]); net = Net(sp, X.min(0) - 45, X.max(0) + 45, 5.0 if np.prod(np.ptp(X, axis=0) + 90) > 6e6 else 4.0); way = []; cur = p + d * reach(r) * .8; pins = []
        for a in P: D, K = net.solve(cur[None], r, clear=3.2); w = net.walk(K, a["c"] - a["t"] * 18); way += [x for x in w if np.linalg.norm(x - a["c"]) > 17 and np.linalg.norm(x - cur) > 5] + [a["c"] - a["t"] * 5, a["c"], a["c"] + a["t"] * 5]; pins += [a["c"] - a["t"] * 5, a["c"], a["c"] + a["t"] * 5]; cur = a["c"] + a["t"] * 18
        D, K = net.solve(cur[None], 2.4, clear=3.6)
        for l in lv: l.opt = pick(net, D, l, l.r); l.D = D[int(net.near(l.opt[0] + l.opt[1] * reach(l.r))[0])]
        fin = [l for l in lv if l.D < 1e6]; l = max(fin, key=lambda l: l.D) if not P or rt == "plug" else next((l for l in fin if l.id.startswith("ex")), None) or min([l for l in fin if (l.opts[0][0] - P[-1]["c"]) @ P[-1]["t"] > -25] or fin, key=lambda l: l.D); a, b = l.opt[0], l.opt[1]; way += [x for x in net.walk(K, a + b * reach(l.r)) if np.linalg.norm(x - cur) > 5 and np.linalg.norm(x - a) > 14]; s_big = None
        C = route(sp, net, L0, np.array(way), np.array([a + b * 9, a]), r, pins, tag=f"{l.id} on {rt} x{len(lv)}", skip=(l.tag, "j_" + rt), bend=(4.6 if r > 4 else 6.0) * 2 * r, tail=15.0, rtail=1.7, both=True); c = Cable("t_" + rt, f"Cable for {e['what']}", C, r); c.leaf = l; c.w = wt; c.root = rt; c.pins = [a for a in P if a["M"] is not None]; c.via = P; c.trunk = True
        sp.add_curve(C, r, c.id); put_boot(sp, l); done.append(c); grow(sp, c, [x for x in lv if x is not l], done, 30.0)
    Net.inner = False
    for a, b in HV:                                                                              # thick ignition cables, each on its own
        X = np.array([a.opts[0][0], b.opts[0][0]]); net = Net(sp, X.min(0) - 60, X.max(0) + 60, 4.0); p, d = b.opts[0][:2]; D, K = net.solve((p + d * 26)[None], R_HV); a.opt = pick(net, D, a, R_HV); D, K = net.solve((a.opt[0] + a.opt[1] * 26)[None], R_HV); b.opt = pick(net, D, b, R_HV); q, e = b.opt[:2]; p, d = a.opt[:2]
        C = route(sp, net, np.array([q, q + e * 9]), net.walk(K, q + e * 26)[::-1], np.array([p + d * 9, p]), R_HV, tag=a.id, skip=(a.tag, b.tag), both=True); c = Cable(a.id, a.name, C, R_HV); c.leaf = a; c.head = b; c.w = 1; c.root = "hv"; sp.add_curve(C, R_HV, c.id); done.append(c); put_boot(sp, a); put_boot(sp, b)
    for c in done:                                                                               # thinner after every branch
        w = c.w; c.steps = [(0.0, c.r0)]; end = c.leaf.r
        for sa, wt, k, *_ in sorted(c.kids, key=lambda q: q[0]): w -= wt; c.steps.append((sa + 12.0, max(min(rof(w), c.steps[-1][1]), end, 4.4 if c.id in ("t_left", "t_right") and w > 5 else 0)))
        if len(c.steps) > 1: c.steps[-1] = (c.steps[-1][0], end)
        elif c.r0 != end: c.steps.append((c.len() * .5, end))
    return done
def stud_pin(sp, M, r):
    """Where a cable of radius r runs when its clip sits on one of the cone's clamp studs."""
    R = r + 1.7; best = None
    for sg in (1, -1): c = at(M, (sg * (R + 5.5), 0, 3.8 + R)); t = dirn(M, (0, 1, 0)); a, *_ = sp.dist(c + t * np.arange(-24, 25, 8)[:, None], 30); q = min(a.min(), 7) + (3.0 if (sg > 0) == (M[2, 3] < 240) else 0); best = max(best or (-1,), (q, sg, tuple(c), tuple(t)))
    return dict(c=np.array(best[2]), t=np.array(best[3]), sg=best[1], M=M, r=r)

# ================================================================== reuse of an earlier search
def reuse(sp, CB, E, LV, HV):
    """A neighbour changed a little: keep all ways that are still free, relax or lay again only those that are not. None: better search anew."""
    now = {l.id: l for l in LV}; now.update({a.id: a for a, b in HV}); box_ = [t for t in sp.extra]; par = {k.id: c for c in CB for _, _, k, *_ in c.kids}; moved, ends = [], []
    for c in CB:
        l = now.get(c.leaf.id)
        if l is None and (c.kids or getattr(c, "trunk", 0)): say("an end that carried others is gone:", c.id); return None
        if l is None: ends.append(c); continue
        o = min(l.opts, key=lambda o: np.linalg.norm(o[0] - c.leaf.opt[0]) + np.linalg.norm(o[1] - c.leaf.opt[1]))
        if np.linalg.norm(o[0] - c.leaf.opt[0]) + np.linalg.norm(o[1] - c.leaf.opt[1]) > .02:
            if c.root == "hv": return None
            if c.kids or getattr(c, "trunk", 0): moved.append((c, l))
            else: ends.append(c)
        else: l.opt = o; h = c.leaf; c.leaf = l
        if hasattr(c, "head"): b = next(b for a, b in HV if a.id == c.id); b.opt = min(b.opts, key=lambda o: np.linalg.norm(o[0] - c.head.opt[0]) + np.linalg.norm(o[1] - c.head.opt[1])); c.head = b
    for c in CB:                                                                                 # short ends that had to turn too sharply get a new way from further off
        if not c.kids and not getattr(c, "trunk", 0) and c.root != "hv" and c not in ends and c.len() < 75 and ((curv(dense(c.C, 2.0))[10:] * c.r0).max() > .62 or np.linalg.norm(c.C[:-20] - c.C[-5], axis=1).min() < 13): say("new way for", c.id); ends.append(c)
    gone = {c.id for c in ends}
    for c in CB:
        c.kids = [k for k in c.kids if k[2].id not in gone]
    CB = [c for c in CB if c.id not in gone]
    for c in CB:
        sp.add_curve(c.C, np.mean([r for _, r in c.steps]), c.id); put_boot(sp, c.leaf) if c.id not in {q[0].id for q in moved} else 0; [put_boot(sp, c.head)] if hasattr(c, "head") else 0
    for c, l in moved:                                                                          # new last stretch, from behind the last branch
        a = int(max([k[0] + (34 if k[-1] > 0 else 14) for k in c.kids] + [float(c.S[np.linalg.norm(c.C - q["c"], axis=1).argmin()]) + 14 for q in getattr(c, "pins", [])] + [40 if c.id in par else 20])); a = min(a, len(c.C) - 12); sp.extra = [t for t in sp.extra if t[2] not in (c.id, c.leaf.tag) or t[2].startswith("s_") and t[1] == 0]; r = max(l.r, min(c.R(a), 2.2)); p = l.opts[0][0]; X = np.vstack([c.C[a: a + 2], p[None]])
        Net.inner = c.root == "plug"; net = Net(sp, X.min(0) - 50, X.max(0) + 50, 4.0); q = c.C[a] + c.tan(a) * 16; D, K = net.solve(q[None], r, clear=3.4); l.opt = pick(net, D, l, l.r); p, d = l.opt[:2]; w = [x for x in net.walk(K, p + d * reach(l.r)) if np.linalg.norm(x - c.C[a]) > 12 and np.linalg.norm(x - p) > 14]
        Y = route(sp, net, c.C[a: a + 7: 3], np.array(w).reshape(-1, 3), np.array([p + d * 9, p]), r, tag=f"new end of {c.id}", skip=(l.tag, c.id) + tuple(k[2].id for k in c.kids) + ((par[c.id].id,) if c.id in par else ()), free0=20.0); c.C = np.vstack([c.C[:a], Y]); c.steps = [q for q in c.steps if q[0] < a] + [(float(a), l.r)]; c.leaf = l; sp.add_curve(c.C, r, c.id); put_boot(sp, l)
    for c in CB:
        y = c.C[4:-6]; ry = np.array([c.R(x) for x in c.S[4:-6]]); d = np.where(sp.is_free(y), sp.tree.query(y)[0], 1.0); g = d - ry
        if g.min() > .3: continue
        i = np.where(g < .3)[0]; a, b = max(int(i[0]) + 4 - 45, 0), min(int(i[-1]) + 4 + 45, len(c.C) - 1); fixed = [k[0] for k in c.kids] + [float(c.S[np.linalg.norm(c.C - q["c"], axis=1).argmin()]) for q in getattr(c, "pins", [])]
        L0 = c.C[a: a + 10: 3]; L1 = c.C[b - 9: b + 1: 3]; skip = (c.id, c.leaf.tag, "j_" + c.root) + ((par[c.id].id,) if c.id in par else ()) + tuple(k[2].id for k in c.kids); r = float(ry[i].max()); Z = relax(sp, c.C[a + 10: b - 9: 3], r, L0, L1, bend=9 * r, skip=skip); say(f"{c.id}: laid again over {b-a} mm, gap {g.min():.1f} -> {Z[1]:.1f}")
        if Z[1] < .2 or any(a + 6 < f < b - 6 for f in fixed) and max(np.linalg.norm(c.at(f) - Z[0][np.linalg.norm(Z[0] - c.at(f), axis=1).argmin()]) for f in fixed if a + 6 < f < b - 6) > 1.0: say("not good enough:", c.id); return None
        C0 = c.S[b]; n0 = c.len(); c.C = np.vstack([c.C[:a], Z[0], c.C[b + 1:]]); dl = c.len() - n0; c.kids = [((k[0] + dl) if k[0] > C0 else k[0], *k[1:]) for k in c.kids]; c.steps = [((x + dl) if x > C0 else x, q) for x, q in c.steps]; sp.extra = [t for t in sp.extra if t[2] != c.id]; sp.add_curve(c.C, r, c.id)
    have = {c.leaf.id for c in CB}
    for l in [l for l in LV if l.id not in have]:
        cs_ = [c for c in CB if c.root == l.root]; p = l.opts[0][0] + l.opts[0][1] * 20; near = sorted(cs_, key=lambda c: np.linalg.norm(c.C - p, axis=1).min())[:4]
        if l.root == "plug": near = [c for c in cs_ if getattr(c, "trunk", 0)]                         # inside the plug: straight from the main one, above the frame ring
        if not near: say("no cable for", l.id); return None
        src = np.vstack([c.C[30:-32:3] for c in near if len(c.C) > 75] or [near[0].C[::3]]); q = src[np.linalg.norm(src - p, axis=1).argmin()]; Net.inner = l.root == "plug"; net = Net(sp, np.minimum(p, q) - 45, np.maximum(p, q) + (45, 45, 75 if l.root == "plug" else 45), 3.0 if np.prod(np.abs(p - q) + 90) < 2.5e6 else 4.0); w_ = np.linalg.norm(src - p, axis=1); w_ = np.where((src[:, 2] > 66) | (l.root != "plug"), w_, 0); src = src[((np.linalg.norm(src - q, axis=1) < 70) | (l.root == "plug")) & (w_ > min(48, w_.max() - 5))]; D, K = net.solve(src, 1.6, clear=3.4); l.opt = pick(net, D, l, l.r); w = net.walk(K, l.opt[0] + l.opt[1] * reach(l.r))
        c = min(near, key=lambda c: np.linalg.norm(c.C - w[0], axis=1).min()); CB.append(shoot(sp, net, l, w, c, l.w, 1, 26.0)); c.steps = c.steps or [(0.0, c.r0)]; put_boot(sp, l)
    return CB
def plug_turn(E, CB):
    """Which way each controller plug was turned for its cable."""
    for c in CB:
        if not getattr(c, "trunk", 0): continue
        e = E[c.root]; el = e["turn"] is not None; b, d = boot_spec(e["rb"], c.r0, el); ops = [e["M"] @ place_matrix((0, 0, 0), (0, 0, 1), a) for a in (np.arange(0, 360, 1.0) if el else [0])]; e.update(Q=min(ops, key=lambda q: np.linalg.norm(at(q, b - 4 * d) - c.C[0])), el=el, r=c.r0)
# ================================================================== clips and joints
def clip_dims(r): w = 6.0 if r < 2.6 else 8.0 if r < 4.5 else 10.0; d = 3.0 if r < 4.5 else 4.0; R = r + 1.7; return dict(w=w, d=d, R=R, xb=R + 4.8 if d == 4 else R + 3.8, t=1.6)
def clip_band(r, d=None, xb=None):
    """Loop clamp. Cable along Z, foot along +X, lying on the plane y=-R; the bolt goes down along -Y at x=xb."""
    k = clip_dims(r); R, w = k["R"], k["w"]; d = d or k["d"]; xb = xb or k["xb"]; e = d * 1.05 + .6
    foot = Manifold.hull(union([cyl(e, 0, k["t"], n=24).rotate((90, 0, 0)).translate((xb, -R + k["t"], 0)), box(1, k["t"], w, 0, (R * .4, -R + k["t"] / 2, 0))])); m = cyl(R, -w / 2, w / 2, n=20) + foot + Manifold.hull(union([box(.6, .6, w, 0, (R * .93, -R + k["t"] + R * .32, 0)), box(.6, .6, w, 0, (R * .5, -R + 1, 0)), box(.8, .6, w * .8, 0, (R * 1.02 + .6, -R + k["t"], 0))]))
    return one(m - cyl(r + .9, -w, w, n=20) - cyl(d / 2, -30, 30, n=nseg(d / 2)).rotate((90, 0, 0)).translate((xb, 0, 0)))
def cushion(r, w, ri=None):
    ri = max((ri or r) - .3, .2); return rev([(ri, -w / 2 - .7), (r + .9, -w / 2 - .7), (r + .9, w / 2 + .7), (ri, w / 2 + .7)], 20)
def base_shape(r, depth):
    """Foot under a clip, tapering outwards, to be cut to the shape of what it stands on. Top at y=-R."""
    k = clip_dims(r); e = k["d"] * 1.05 + .8; top = [cyl(e, 0, .5, n=20).rotate((90, 0, 0)).translate((k["xb"], -k["R"] , 0))]; low = [cyl(e + min(2.5, depth * .35), 0, .5, n=20).rotate((90, 0, 0)).translate((k["xb"], -k["R"] - depth, 0))]
    return Manifold.hull(union(top + low)) - cyl(k["d"] / 2, -5, 60, n=nseg(k["d"] / 2)).rotate((90, 0, 0)).translate((k["xb"], 0, 0)) if False else Manifold.hull(union(top + low))
class Solids:
    """The neighbours as solids, made when needed."""
    def __init__(s, P): s.P = P; s.ids = list(P); s.B = np.array([P[i]["bbox"] for i in s.ids]); s.c = {}
    def near(s, m, pad=.3):
        b = np.array(m.bounding_box()); k = np.where(np.all(s.B[:, :3] < b[3:] + pad, 1) & np.all(s.B[:, 3:] > b[:3] - pad, 1))[0]; return [s.ids[i] for i in k]
    def get(s, i):
        if i not in s.c: s.c[i] = Manifold(Mesh(s.P[i]["v"], s.P[i]["f"].astype(np.uint32)))
        return s.c[i]
    def hits(s, m, skip=()):
        out = []
        for i in s.near(m, 0):
            if i in skip: continue
            v = (m ^ s.get(i)).volume()
            if v > .2: out.append((i, v))
        return out
def try_clip(sp, SO, c, t, mine, wide=False):
    """Look for a place for a clip near arc length t: which way the foot points and what it stands on."""
    best = []
    for dt in (0, -8, 8, -16, 16, -26, 26):
        s = t + dt
        if s < 24 or s > c.len() - 24: continue
        if any(abs(s - q) < 32 for q, *_ in c.kids) or any(abs(s - q) < 14 for q in c.noclip): continue
        if sum(b[0] < 3.5 for b in best) > 2: break                                               # good enough places found
        p, u, r = c.at(s), c.tan(s), c.R(s); k = clip_dims(r)
        j = sp.tree.query_ball_point(p, r + 32)
        if not j: continue
        ex_ = [t for t in sp.extra if np.all(t[0].mins < p + 34) and np.all(t[0].maxes > p - 34)]
        q = sp.pts[j] - p; q = q - (q @ u)[:, None] * u; n0 = -_u(q.sum(0)[None])[0] if np.linalg.norm(q.sum(0)) > 1e-3 else None; d, i = sp.tree.query(p); n1 = p - sp.pts[i]; n1 = unit(n1 - u * (n1 @ u) + 1e-9)
        for base in (n1,):
            for a in (0, 25, -25, 50, -50, 80, -80, 110, -110, 145, -145, 180):
                y = base * math.cos(math.radians(a)) + np.cross(u, base) * math.sin(math.radians(a))
                for sg in (1, -1):
                    x = np.cross(y, u) * sg; M = np.eye(4); M[:3, 0] = x; M[:3, 1] = y; M[:3, 2] = np.cross(x, y); M[:3, 3] = p; foot = at(M, (k["xb"], -k["R"], 0)); probe = foot - y * np.arange(0, 31, .8)[:, None]; dd, ii = sp.tree.query(probe); hit = np.where(dd < .75)[0]
                    if not len(hit): continue
                    g = hit[0] * .8; body = np.array([at(M, (k["xb"] + b, -k["R"] + h, w)) for b in (-3, 0, 3.5) for h in (2.2, 5, 7) for w in (-3, 0, 3)] + [at(M, ((k["R"] + .3) * math.cos(f), (k["R"] + .3) * math.sin(f), w)) for f in np.arange(0, 5.6, .7) for w in (-4, 0, 4)]); db = sp.tree.query(body)[0].min(); free = sp.is_free(body).all(); 
                    if db < .7 or not free: continue
                    em = min((t_.query(body, distance_upper_bound=12)[0].min() - r_ for t_, r_, tag in ex_ if tag != c.tag), default=9)
                    if em < .3: continue
                    best.append((abs(g - 2.5) * .8 + abs(a) * .025 + abs(dt) * .12 + max(0, 2 - em) + max(0, 1.5 - db) * 2, s, M, g, k, r))
    best.sort(key=lambda b: b[0])
    for sc, s, M, g, k, r in best[:6]:
        band = T(M, protos(f"clip{r}_{k['d']}_{k['xb']:.2f}", lambda: clip_band(r))); tst = band + T(M, cushion(r, k["w"])); f = T(M, base_shape(r, g + 2.4))
        if SO.hits(band) or (c.sol ^ band).volume() > .05 or any(m.min_gap(tst, .2) < .05 for m in mine(tst, c.tag)): continue
        f0 = f; ns = SO.near(f); vols = {i: (f ^ SO.get(i)).volume() for i in ns}; vols = {i: v for i, v in vols.items() if v > .05}
        if not vols: continue
        f = cut(f, [SO.get(i) for i in vols]).simplify(.02); f = cut(f, [SO.get(i) for i in vols]); d = sorted(f.decompose(), key=lambda q: -q.volume())
        if not d: continue
        f = max(d[:4], key=lambda q: (q.min_gap(band, 1.0) < .01) * 1000 + q.volume()); on = max(vols, key=vols.get)
        if f.min_gap(band, .5) > .01 or f.volume() < 12 or f.min_gap(SO.get(on), .5) > .02 or any(m.min_gap(f, .2) < .05 for m in mine(f, c.tag)): continue
        head = T(M @ place_matrix((k["xb"], -k["R"] + k["t"], 0), (0, 1, 0)), cyl(k["d"], .05, k["d"], n=16))
        if SO.hits(head): continue
        return s, M, f, on, k, r
    return None
def y_joint(c, sa, k):
    """Moulded sleeve where a branch leaves: a web between the two cables."""
    sg = k[1]; ch = k[0]; H_ = []; st = []
    for x in (-7, 1, 11, 20, 26):
        if x < 0: st.append((x, None)); continue
        st.append((x, min(x, ch.len() - 1)))
    disc = lambda p, t, r: put(cyl(r, -.4, .4, n=10), p, t); D_ = []
    for x, y in st:
        s = float(np.clip(sa + sg * x, .5, c.len() - .5)); rr = c.R(s); f = 1.15 if -5 < x < 24 else .7; d = [disc(c.at(s), c.tan(s), max(c.R(max(s - 2, 0)), c.R(min(s + 2, c.len()))) + f)]
        if y is not None: d.append(disc(ch.at(y), ch.tan(y), ch.R(y) + f * .9))
        D_.append(Manifold.hull(union(d)))
    return union([Manifold.hull(union([a, b])) for a, b in zip(D_[:-1], D_[1:])])

# ================================================================== igniter boxes, vehicle plug, safety wire, bands, ties
def exciter_place(sp, az0, z0, span=16):
    """Best free spot for an igniter box in front of the cone: as much air as possible, close to the wished place."""
    g = np.array([(x, y, z) for x in np.linspace(-17, 17, 5) for y in np.linspace(-18, 36, 7) for z in (0, 9, 19)]); best = None
    for az in np.arange(az0 - span, az0 + span + .1, 4):
        for z in np.arange(z0 - 14, z0 + 15, 4):
            for r in np.arange(94, 113, 3): M = place_matrix(polar(r, az, z), radial(az), up=np.cross(Z3, radial(az))); q = g @ M[:3, :3].T + M[:3, 3]; d = sp.tree.query(q)[0].min(); sc = min(d, 6) * 2 - abs(az - az0) * .08 - abs(z - z0) * .05 - (r - 94) * .12; best = max(best or (-99,), (sc, az, z, r))
    sc, az, z, r = best; return place_matrix(polar(r, az, z), radial(az), up=np.cross(Z3, radial(az))), sc
def exciter(B, sp, SO, i, M, side):
    """Igniter box: local X along the ring, Y up, Z out of the engine; back plate at z=0. Returns the two cable ends."""
    nm = f"Igniter box {i}"; ex = M[:3, 2] * 70; hx, hy, d = 15.0, 17.0, 17.0; fin = [box(2 * hx - 6, 1.3, 4.2, .3, (0, y, d + 1.8)) for y in np.arange(-11, 11.1, 4.4)]
    lug = [ccyl(4.2, 0, 2.6, .4).translate((sx * (hx + 3.0), sy * (hy - 5), 0)) for sx in (-1, 1) for sy in (-1, 1)] + [box(6, 8.4, 2.6, .3, (sx * (hx - 1), sy * (hy - 5), 1.3)) for sx in (-1, 1) for sy in (-1, 1)]
    hs = union([box(2 * hx, 2 * hy, d - 2.4, 1.2, (0, 0, (d - 2.4) / 2))] + lug) - box(2 * hx - 4, 2 * hy - 4, d - 4.4, .5, (0, 0, 2 + (d - 4.4) / 2)) - box(2 * hx - 8, 2 * hy - 8, 9, 0, (0, 0, d - 2)); LH = [(sx * (hx - 2.6), sy * (hy - 2.6)) for sx in (-1, 1) for sy in (-1, 1)]
    hv = [(sx * (hx + 3.4), sy * (hy - 5)) for sx in (-1, 1) for sy in (-1, 1)]; hs = cut(hs, [cyl(1.0, d - 7, d, n=14).translate((*q, 0)) for q in LH] + [cyl(1.5, -1, 5, n=24).translate((*q, 0)) for q in hv]); hs = hs - cyl(4.0, -4, 4, n=40).rotate((90, 0, 0)).translate((7.4, hy, 8)) - cyl(4.6, -4, 4, n=40).rotate((90, 0, 0)).translate((-7.4, hy, 8))
    B.add(f"ex{i}_housing", f"{nm} housing", "Small sealed box that makes the high voltage for the spark.", BLK, inst("exh", lambda: one(hs), M), ex, [])
    lid = box(2 * hx, 2 * hy, 2.4, .5, (0, 0, d - 1.2)) + union(fin); B.add(f"ex{i}_lid", f"{nm} lid", "Finned lid that sheds the heat of the box.", ALC, inst("exl", lambda: one(cut(lid, [cyl(1.15, 0, 40, n=14).translate((*q, 0)) for q in LH])), M), ex * 1.4, [f"ex{i}_housing"])
    for j, q in enumerate(LH): B.add(f"ex{i}_screw{j+1}", f"{nm} lid screw {j+1}", "Holds the lid of the igniter box.", BOLT, inst("exs", lambda: bolt(2, 6, "socket"), M @ place_matrix((*q, d), Z3, 20 * j)), ex * 1.6, [f"ex{i}_lid"])
    coil = rev([(2.2, 3.0)] + [(5.6 - .5 * (k % 2), 3.0 + k) for k in range(9)] + [(2.2, 11.0)], 32); B.add(f"ex{i}_core", f"{nm} iron core", "Iron bar that carries the magnetic field between the coils.", MAG, inst("exco", lambda: rev([(0, 2), (2.2, 2), (2.2, d - 2.4), (0, d - 2.4)], 32), M @ place_matrix((0, 4, 0))), ex, [f"ex{i}_housing", f"ex{i}_lid"]); B.add(f"ex{i}_coil", f"{nm} coil", "Many turns of thin wire that raise the voltage for the spark.", CU, inst("exci", lambda: coil, M @ place_matrix((0, 4, 0))), ex, [f"ex{i}_core"]); B.add(f"ex{i}_board", f"{nm} circuit board", "Switches the coil on and off quickly.", PCB, inst("exbo", lambda: box(20, 10, 1.4, 0, (0, -7.6, 2.7)) + box(7, 5, 2, .2, (-5, -7.6, 4.3)) + box(4, 6, 3, .2, (5, -7.6, 4.8)), M), ex, [f"ex{i}_housing"])
    # high-voltage tower and control plug side by side on top
    U = M @ place_matrix((-7.4, hy, 8), (0, 1, 0), 0, up=(0, 0, 1)); D = M @ place_matrix((7.4, hy, 8), (0, 1, 0), 0, up=(0, 0, 1)); B.add(f"ex{i}_tower", f"{nm} high-voltage outlet", "Ribbed insulator where the thick ignition cable starts.", PTFE, inst("exto", lambda: rev([(0, -2), (4.6, -2), (4.6, .2), (6.4, .2), (6.4, 1.6), (5.0, 2.2), (5.0, 3.2), (6.0, 3.6), (6.0, 4.6), (4.8, 5.2), (4.8, 7), (0, 7)], 40), U), ex * 1.1, [f"ex{i}_housing"])
    B.add(f"ex{i}_socket", f"{nm} control plug", "Where the controller's command enters the box.", SS, inst("exso", lambda: union([rev([(0, -2), (4.0, -2), (4.0, .2), (5.6, .2), (5.6, 1.8), (4.4, 2), (4.4, 4), (0, 4)], 40), knurl(5.8, 3.4, 9, 24), cyl(3.8, 8.8, 10)]), D), ex * 1.1, [f"ex{i}_housing"])
    # bracket: plate behind the box, two legs to the nearest metal of the cone
    pl = union([box(2 * hx + 14, 2 * hy - 5, 1.6, .3, (0, 0, -.8))]) - box(16, 14, 5, 1.5, (0, 0, 0)); pl = T(M, cut(pl, [cyl(1.5, -5, 5, n=24).translate((*q, 0)) for q in hv])); legs = []; cone = SO.get("st_cone"); X = SO.P["st_cone"]["v"]; tr = cKDTree(X)
    for y in (-9, 9):
        q0 = [at(M, (x, y, -1.2)) for x in (-hx, -6, 6, hx)]; dd, ii = tr.query(q0); k = int(dd.argmin()); a = q0[k]; b = X[ii[k]]; u = unit(b - a); w = put(cyl(3.2, -.3, .3, n=16), a, M[:3, 2]); legs.append(Manifold.hull(union([w, put(cyl(4.6, 0, 3.0, n=16), b - u * .5, u)])))
    br = union([pl] + legs) - cone; bad = SO.hits(br); br = cut(br, [SO.get(k) for k, _ in bad]); br = max(br.decompose(), key=lambda m: m.volume()); br = br - T(M, box(2 * hx + 20, 2 * hy + 20, 30, 0, (0, 0, 15.0)))
    B.add(f"ex{i}_bracket", f"{nm} bracket", "Carries the igniter box in front of the thrust cone.", TI, max(br.decompose(), key=lambda m: m.volume()), ex * .6, [f"ex{i}_housing", "=st_cone"])
    sp.add_solid(solid_of(B.P[-1]), f"exb{i}")
    for j, q in enumerate(hv): B.add(f"ex{i}_bolt{j+1}", f"{nm} bolt {j+1}", "Holds the igniter box on its bracket.", BOLT, inst("exb", lambda: bolt(3, 4.2, "twelve"), M @ place_matrix((*q, 2.6), Z3, 31 * j)), ex * 1.5, [f"ex{i}_housing", f"ex{i}_bracket"])
    sp.add_solid(T(M, box(2 * hx + 8, 2 * hy, d + 5, 0, (0, 0, (d + 5) / 2 - 1))), f"ex{i}"); sp.add_solid(T(U, cyl(5.5, 0, 6)), f"exu{i}"); sp.add_solid(T(D, cyl(5.5, 0, 9)), f"exd{i}"); return U, D, ex
def frame_plug(B, sp, SO):
    """Bulkhead connector on the gimbal frame where the vehicle's own cable plugs in."""
    best = None; g = np.array([(x, y, z) for x in (-11, 0, 11) for y in (-11, 0, 11) for z in (-34, -24, -14, -6, 14, 22)])
    for az, s in ((135, -1), (45, 1), (135, 1), (45, -1)):
        for r in range(62, 100, 4):
            for off in (24, 27, 30, 33): p = polar(r, az, 500.0) + s * off * np.cross(Z3, radial(az)); q = g + p; d = sp.tree.query(q)[0].min(); sc = min(d, 5) - off * .02 - np.linalg.norm(p[:2] - [0, 122]) * .01; best = max(best or (-9,), (sc, az, s, r, off))
    sc, az, s, r, off = best; p = polar(r, az, 500.0); y = s * np.cross(Z3, radial(az)); M = np.eye(4); M[:3, 0] = radial(az); M[:3, 1] = y; M[:3, 2] = np.cross(M[:3, 0], y); M[:3, 3] = p; f = M[2, 2]; up = Z3 if f > 0 else -Z3; J = _JK.setdefault("M", None) or jack("M"); _JK["M"] = J
    h = rounded([(-13, -8), (13, -8), (12, off + 11), (-12, off + 11)], 4).extrude(3.0).translate((0, 0, 0 if f > 0 else -3.0)); h = h - cyl(8.5, -9, 9, n=nseg(8.5)).translate((0, off, 0)) - cyl(2, -9, 9, n=24).translate((8, 0, 0)) - cyl(2, -9, 9, n=24).translate((-8, 0, 0)); ex = np.array([0, 60, 170.0])
    pl = T(M, h); bad = SO.hits(pl); pl = cut(pl, [SO.get(i) for i, _ in bad]); B.add("veh_bracket", "Vehicle plug bracket", "Plate on the gimbal frame that holds the socket for the vehicle's own cable.", AL, max(pl.decompose(), key=lambda m: m.volume()), ex, ["=st_frame"])
    for j, x in enumerate((8, -8)): B.add(f"veh_bolt{j+1}", f"Vehicle plug bracket bolt {j+1}", "Holds the plate on the gimbal frame.", BOLT, inst("bolt4_3", lambda: bolt(4, 2.95, "twelve"), place_matrix(at(M, (x, 0, 0)) + [0, 0, 3.0], Z3, 20 * j)), ex * 1.2, ["veh_bracket"])
    c = at(M, (0, off, 0)); top = place_matrix(c + [0, 0, 3.0], Z3); T_ = lambda q: "hwM" + q
    B.add("veh_shell", "Vehicle socket", "Metal socket where the vehicle's own cable plugs in.", SS, inst(T_("sh"), lambda: J["shell"], top), ex * 1.1, ["veh_bracket"]); B.add("veh_insert", "Vehicle socket insert", "Insulating disc that holds the contact pins apart.", PTFE, inst(T_("in"), lambda: J["insert"], top), ex * 1.1, ["veh_shell"])
    for i, q in enumerate(J["pins"]): B.add(f"veh_pin{i+1}", f"Vehicle socket pin {i+1}", "Carries power or data between vehicle and engine.", CU, inst(T_("pi"), lambda: J["pin"], top @ place_matrix((*q, 0))), ex * 1.1, ["veh_insert"])
    B.add("veh_cap", "Vehicle socket cap", "Protects the socket until the engine is joined to the vehicle.", BLK, inst("hwcapM", lambda: cap_shape(8.5), top), ex * 1.25, ["veh_shell"])
    low = place_matrix(c, -Z3); B.add("veh_ring", "Vehicle socket back nut", "Nut below the plate that clamps the socket and holds the cable sleeve.", BLK, inst("vehrg", lambda: union([knurl(11.5, 0, 6, 32), rev([(0, 5.8), (8.6, 5.8), (7.2, 8), (7.2, 10), (0, 10)], 40)]) - cyl(8.5, -1, 3.2) - cyl(6.4, -1, 6.2), low), ex * .95, ["veh_bracket"]); sp.add_solid(T(low, cyl(11, 0, 10)), "s_veh"); return low, ex
def twist(a, b, r=.4, pitch=3.4, n=5):
    """Twisted pair of thin wire from a to b as one body."""
    L_ = np.linalg.norm(b - a); m = max(8, int(L_ / pitch * 6)); t = np.linspace(0, 1, m); X = np.eye(4); M = place_matrix(a, b - a); q = 2 * np.pi * t * L_ / pitch; return union([sweep((np.stack([s * r * .85 * np.cos(q), s * r * .85 * np.sin(q), t * L_, np.ones(m)], 1) @ M.T)[:, :3], r, n) for s in (1, -1)])
def safety_wires(B, P, SO, groups, mine=lambda m, t: []):
    k = 0
    for g, nm in groups:
        bs = sorted(i for i in P if i.startswith(g + "_bolt") and i[len(g) + 5:].isdigit()); n = len(bs)
        if n < 4: continue
        for j in range(0, n - 1, 2):
            a, b = P[bs[j]], P[bs[j + 1]]; A, C = np.asarray(a["inst"][1]), np.asarray(b["inst"][1]); d = float(a["inst"][0].split("bolt")[1].split("_")[0]); z = unit(A[:3, 2]); v = C[:3, 3] - A[:3, 3]; L_ = np.linalg.norm(v); M = place_matrix(A[:3, 3], z, up=v); R = d * .8 + .36; zz = d * .5
            def mk():
                lp = sweep(np.array([[R * math.cos(x), R * math.sin(x), zz] for x in np.arange(28) * 2 * np.pi / 28]), .4, 7, closed=True); t = math.acos(min(1, 2 * R / L_)); e = np.array([math.cos(t) * R, math.sin(t) * R, zz]); f = np.array([L_ - math.cos(t) * R, -math.sin(t) * R, zz]); u = unit(f - e); tail = spline([f, f + u * 4 + [0, 0, .6], f + u * 8 + [0, -.8, 2.2]], 8)
                return union([lp, lp.translate((L_, 0, 0)), twist(e, f), sweep(tail, .62, 7)]) - cyl(d * .8, -1, d * 2, n=48) - cyl(d * .8, -1, d * 2, n=48).translate((L_, 0, 0))
            k += 1; w = inst(f"swire{d}_{L_:.2f}", lambda: one(mk()), M); h = SO.hits(w.solid, (bs[j], bs[j + 1]))
            if not h and any((m ^ w.solid).volume() > .05 for m in mine(w.solid, "")): h = ["a part of mine"]
            if h: say("safety wire", bs[j], "meets", h[:2]); k -= 1; continue
            B.add(f"wire{k:02d}", f"{nm} safety wire {j // 2 + 1}", "Twisted steel wire that stops two bolts from turning loose.", S321, w, z * 34, ["=" + bs[j], "=" + bs[j + 1]])
    return k
def tie(ca, sa, cb, sb):
    """Cable tie round two cables that run side by side."""
    t = ca.tan(sa); d = []
    for c, s in ((ca, sa), (cb, sb)): p = c.at(s); p = p - t * ((p - ca.at(sa)) @ t); d.append((p, c.R(s)))
    H = Manifold.hull(union([put(cyl(r + .8, -1.3, 1.3, n=18), p, t) for p, r in d])); x = unit(d[1][0] - d[0][0]); y = np.cross(t, x); hd = put(box(3.2, 4.0, 2.2, .3), d[0][0] + y * (d[0][1] + 1.5), y, 0, t); return union([H, hd]) - ca.solid(max(sa - 8, 0), min(sa + 8, ca.len())) - cb.solid(max(sb - 8, 0), min(sb + 8, cb.len()))

# ================================================================== everything together
def build():
    global T0; T0 = time.time(); STAT.clear(); P, key = load_engine(); say(f"{len(P)} parts of other modules, store {key}"); B = Bag(); sp = Space(P, key); BO, CO = read_bosses(P); SO = Solids(P)
    E = controller(B); LV = sensors(B, sp, BO); Lf = []; HV = []
    own = [B.P[i] for i in range(len(B.P))]; sp.add_solid(box(94, 60, 99, 0, tuple(BC + [0, 4.0, 0])), "box")
    for k, e in E.items(): sp.add_solid(T(e["M"], cyl(e["rb"] + 2.5, -17, 0)), "j_" + k); 
    # ---- which controller socket each sensor belongs to
    for q in LV:
        p = q["pos"]; az = math.degrees(math.atan2(p[1], p[0])) % 360; rr = math.hypot(p[0], p[1])
        q["root"] = "plug" if q["mod"] == "plug" else "back" if (q["mod"] in ("chamber", "injector") and 40 < az < 140) or str(q["owner"]).startswith("vb_") else ("upl" if p[0] < 1 else "upr") if p[2] > 335 or (q["mod"] == "structure" and p[2] > 300) else "left" if p[0] < 0 or (rr < 160 and 255 < az < 275) else "right"
        opts = leaf_options(q["M"], q["zc"], q["rb"], 1.5, False) if not q["side"] else [(at(X, np.array([0, 0, 0.0]) + boot_spec(q["rb"], 1.5, False)[0] - [0, 0, 4]), dirn(X, Z3), X, False) for a in range(0, 360, 45) for X in [q["M"] @ place_matrix((0, 0, 0), (0, 0, 1), a) @ place_matrix((q["zc"], 0, q["zs"]), (1, 0, 0), 0, up=(0, 0, 1))]]
        ln = q["zc"] - 2 if not q["side"] else 18; sp.add_solid(T(q["M"], cyl(7.4, 0 if q["kd"] != "neck" else 13, ln)), "s_" + q["id"]); rc = 1.5 if q["what"] != "temperature" else 1.3
        Lf.append(Leaf(q["id"], f"Cable of {q['n'][0].lower() + q['n'][1:]}", 1, rc, opts, q["rb"], "s_" + q["id"], q["id"], q["root"], q["ex"], {"temperature": BRAID, "vibration": LOOM}.get(q["what"], LOOM)))
    # ---- sockets of valves and steering motors
    SK = [dict(pos=c["pos"], dir=c["dir"], of=c["of"], owner=c["owner"], w=4 if "motor" in c["of"] else 3, root="back" if c["owner"].startswith("vb") else "left" if c["pos"][0] < 0 else "right") for c in CO]
    for a, rt, nm in ((1, "actr", "right"), (2, "actl", "left")):
        for j, w, of in ((1, 5, f"{nm} steering motor"), (2, 2, f"{nm} steering motor position sensor")):
            o = f"st_act{a}_plug{j}"
            if o in P: d = np.array([0, 0, -1.0 if P[o]["bbox"][2] < 420 else 1.0]); c, r = rim_of(P[o], d); SK.append(dict(pos=c, dir=d, of=of, owner=o, w=w, root=rt))
    for i, c in enumerate(SK):
        o = P[c["owner"]]; _, r = rim_of(o, c["dir"]); M = place_matrix(c["pos"], c["dir"]); rb = r - .4; rc = rof(c["w"]); id = f"sk{i+1}"; pl = T(M, socket_plug(r, 0)); pl = pl - SO.get(c["owner"]); pl = max(pl.decompose(), key=lambda m: m.volume())
        B.add(f"{id}_plug", f"Cable plug of the {c['of']}", "Knurled cable plug on the socket of its neighbour.", BLK, pl, c["dir"] * 40, ["=" + c["owner"]]); sp.add_solid(T(M, cyl(r + 2, -2, 10)), "s_" + id); c["id"] = id
        op = leaf_options(M, 11.0, rb, rc, False) if c["w"] < 3 else [(at(M, (0, 0, 27)), dirn(M, Z3), M @ place_matrix((0, 0, 27)), None)]
        Lf.append(Leaf(id, f"Cable of the {c['of']}", c["w"], rc, op, rb, "s_" + id, f"{id}_plug", c["root"], c["dir"] * 40))
    caps = sorted((k for k in P if k.startswith("in_ign") and k.endswith("_cap")), key=lambda k: P[k]["bbox"][0])
    for i, (az, rt) in enumerate(((243, "upl"), (300, "upr"))):
        M, sc = exciter_place(sp, az, 248.0); U, D, e = exciter(B, sp, SO, i + 1, M, 1); say(f"igniter box {i+1} at {np.round(M[:3, 3])}, room score {sc:.1f}")
        Lf.append(Leaf(f"ex{i+1}", f"Control cable of igniter box {i+1}", 2, rof(2), leaf_options(D, 10.0, 3.6, rof(2), False), 3.6, f"exd{i+1}", f"ex{i+1}_socket", rt, e))
        ig = P[caps[i]]; X = np.vstack([np.asarray(ig["inst"][1]), [0, 0, 0, 1.0]]); mx = float(((ig["v"] - X[:3, 3]) @ X[:3, 2]).max()); j = ig["id"][6]
        bt = max((T(X, rev([(0, mx - 5.2), (4.6, mx - 5.2), (5.2, mx - 4.6), (5.2, mx + 3), (4.6, mx + 5), (0, mx + 5)], 40)) - SO.get(ig["id"])).decompose(), key=lambda m: m.volume()); B.add(f"hv{i+1}_cap", f"Ignition cable cap {i+1}", "Rubber cap that keeps the high voltage inside where the cable meets the igniter.", ORG, bt, X[:3, 2] * 50, ["=" + ig["id"]]); sp.add_solid(T(X, cyl(5.0, mx - 5, mx + 5)), f"s_hv{i+1}")
        HV.append((Leaf(f"hv{i+1}", f"High-voltage cable of igniter {i+1}", 1, R_HV, leaf_options(X, mx + 5, 4.6, R_HV, False), 4.6, f"s_hv{i+1}", f"hv{i+1}_cap", "hv", X[:3, 2] * 50, ORG), Leaf(f"hw{i+1}", f"High-voltage cable of igniter {i+1}, box end", 1, R_HV, leaf_options(U, 7.0, 4.8, R_HV, False), 4.8, f"exu{i+1}", f"ex{i+1}_tower", "hv", e, ORG)))
    low, e = frame_plug(B, sp, SO); Lf.append(Leaf("veh", "Cable from the vehicle to the controller", 9, rof(9), leaf_options(low, 10.0, 7.2, rof(9), False), 7.2, "s_veh", "veh_ring", "vehicle", e))
    studs = {i[-2:]: np.vstack([np.asarray(P[i]["inst"][1]), [0, 0, 0, 1.0]]) for i in P if i.startswith("st_clip_stud")}; f = open(__file__).read(); cut_ = lambda a, b: f[f.index("# " + "=" * 66 + " " + a):f.index("# " + "=" * 66 + " " + b)]; hk = hashlib.sha1((key + "".join(f"{l.id}{np.round(l.opts[0][0], 2).tolist()}" for l in Lf) + cut_("finding a way", "small shapes") + cut_("the cable tree", "clips and joints")).encode()).hexdigest()[:12]; cf = f"{WD}/route_{hk}.pkl"
    CB = None; old = sorted(glob.glob(f"{WD}/route_*.pkl"), key=os.path.getmtime); base = list(sp.extra)
    if old and not os.environ.get("HW_FRESH"):
        c0, x0, st_ = pickle.load(open(old[-1], "rb"))
        if old[-1] == cf: CB, sp.extra = c0, x0; say("ways read from the last search"); STAT.extend(st_)
        else: CB = reuse(sp, c0, E, Lf, HV); STAT.extend(st_ if CB else [])
        if CB: pickle.dump((CB, sp.extra, STAT), open(cf, "wb"))
        else: sp.extra = base
    if CB is None:
        CB = tree(sp, E, Lf, studs, HV); X = sp.extra; pickle.dump((CB, X, STAT), open(cf, "wb")); [os.remove(q) for q in glob.glob(f"{WD}/route_*.pkl") if q != cf]
    plug_turn(E, CB)
    # ---- sensors as parts
    lead = {}
    for c in CB:
        lead[c.leaf.id] = c
        for l in [c.leaf] + ([c.head] if hasattr(c, "head") else []):
            p, d, Q, el = l.opt; o = np.array(l.ex) * 1.3
            if el is None:                                                                        # open end: the coloured wires show between plug and sleeve
                W3 = [[tuple(polar(l.rb * .5, 90 + 120 * k, -17.5)), tuple(polar(l.rb * .52, 90 + 120 * k, -13)), tuple(polar(l.rb * .62, 96 + 120 * k, -8)), tuple(polar(l.r * .55, 100 + 120 * k, -2)), tuple(polar(l.r * .5, 100 + 120 * k, 0))] for k in range(3)]; wr = min(.95, l.r * .4); WW = lambda k: sweep(spline(W3[k], 12), wr, 10); al = protos(f"wires{l.rb}_{l.r}", lambda: union([WW(k) for k in range(3)]))
                for k, (nm, mt) in enumerate((("orange", ORG), ("white", WHT), ("blue", BLU))): B.add(f"{l.id}_wire{k+1}", f"{l.name}, {nm} wire", "One of the wires inside the cable, seen where the sleeve ends.", mt, inst(f"wire{l.rb}_{l.r}_{k}", lambda: WW(k), Q), o, [f"{l.id}_plug"])
                B.add(f"{l.id}_boot", f"{l.name}, end sleeve", "Shrunk sleeve that closes the end of the cable where its wires come out.", LOOM, inst(f"col{l.rb}_{l.r}", lambda: rev([(0, -3), (l.r * .9, -3), (l.r + .8, -.6), (l.r + .8, 6), (l.r + .3, 7), (0, 7)], 20) - cyl(l.r, 0, 9, n=12 if l.r <= 2.2 else 14 if l.r <= 4.5 else 18) - al, Q), o, []); pg = next(q for q in B.P if q.id == f"hw_{l.id}_plug"); pg.solid = max((pg.solid - T(Q, al)).decompose(), key=lambda m: m.volume()); continue
            B.add(f"{l.id}_boot", f"{l.name}, end sleeve", "Moulded sleeve that keeps the cable from bending sharply where it enters the plug.", l.mat if l.mat == ORG else LOOM, inst(f"boot{l.rb}_{l.r}_{int(el)}", lambda: boot(l.rb, l.r, el), Q), o, [f"{l.touch}_nut" if l.touch + "_nut" in [i[3:] for i in B.ids] else f"{l.touch}" if "hw_" + l.touch in B.ids else ""][:0])
            if l.mat != ORG and len(lead) % 7 == 0: n = 12 if l.r <= 2.2 else 14 if l.r <= 4.5 else 18; B.add(f"{l.id}_band", f"{l.name}, marker band", "Blank coloured band that tells one cable from the next.", (BLU, ORG)[len(lead) % 2], inst(f"band{l.r}", lambda: cyl(l.r + .4, 0, 4, n=n) - cyl(l.r, -1, 5, n=n), place_matrix(p + d * 4.5, d)), o, [])
            elif l.mat != ORG: b_ = c.len() - 4.6; a_ = b_ - 14.0; B.add(f"{l.id}_label", f"{l.name}, label sleeve", "White sleeve near the plug where the name of the cable would be written; left blank here.", WHT, max((c.solid(a_, b_, .5) - c.solid(a_ - 3, c.len())).decompose(), key=lambda z: z.volume()), o, ["c_" + c.id]); c.noclip += [b_ - 1, b_ - 13]
    for q in LV:
        c = lead.get(q["id"]); M = q["M"]; nm = q["n"]
        if q["side"] and c: X = np.linalg.inv(M) @ c.leaf.opt[2]; M = M @ place_matrix((0, 0, 0), (0, 0, 1), round(math.degrees(math.atan2(X[1, 2], X[0, 2])) / 45) * 45)
        B.add(f"{q['id']}_washer", f"{nm} seal washer", "Soft metal ring that seals the sensor to its boss.", SIL, inst("swash", washer, M), q["ex"] * .5, [f"{q['id']}_body", "=" + q["owner"]])
        for s, n, fn, mat, m, tch in q["parts"]: z = B.add(f"{q['id']}_{s}", n.format(n=nm), fn.format(o=q["o"]), mat, inst(f"s{q['kd'][:4]}_{s}", lambda: m, M), q["ex"] * {"body": 1.0, "cell": 1.15, "crystal": 1.15, "magnet": 1.2, "coil": 1.15, "board": 1.3, "cover": 1.5, "nut": 1.75, "probe": 1.5}.get(s, 1.2), [f"{q['id']}_{t}" for t in tch]); z.kind = f"hw_{q['kd'] if q['kd'] != 'neck' or s == 'body' else 'pressure'}_{s}"
    # ---- controller cable ends
    for rt, e in E.items():
        if "Q" in e: k = f"cb{e['rb']}_{e['r']}_{int(e['el'])}"; B.add(f"j_{rt}_boot", f"Plug for {e['what']}, cable clamp", "Metal elbow that grips the cable and turns it along the housing." if e["el"] else "Metal sleeve that grips the cable behind the plug.", BLK, inst(k, lambda: boot(e["rb"], e["r"], e["el"], True), e["Q"]), e["ex"] * 1.05, [f"j_{rt}_plug"])
    # ---- cables, thinner after each branch, with a moulded sleeve at every branch
    sol = {}; ex = {}; par = {}
    for c in CB:
        for sa, wt, k, f, sg in c.kids: par[k.id] = (c, sa, sg)
    OPEN = {}                                                                                    # thickest cable that crosses the plane y=0 on each side: that is where the engine is usually cut
    for side in (-1, 1):
        o = [(c.R(c.S[i]), -abs(c.C[i, 0]), c.id, float(c.S[i])) for c in CB for i in np.where((c.C[:-1, 1] * c.C[1:, 1] <= 0) & (c.C[:-1, 0] * side > 40))[0] if c.R(c.S[i]) > 2.0 and c.S[i] > (62 if c.id in par else 30) and c.S[i] < c.len() - 40 and all(abs(c.S[i] - k[0] - 12 * k[-1]) > 38 for k in c.kids)]
        if o: OPEN[max(o)[2]] = (max(o)[3], "Left" if side < 0 else "Right")
        else: say("no clear stretch of cable to open on side", side)
    for c in CB:
        m = c.solid(); k_ = curv(dense(c.C, 2.0))
        if (k_ * c.r0).max() > .6:                                                               # very tight somewhere: add it up from short pieces, so the bar never folds into itself
            e_ = [0.0]
            for q in (np.where(k_ * np.array([c.R(2.0 * j) for j in range(len(k_))]) > .6)[0] + 1) * c.len() / (len(k_) + 1): e_ += [q] if q - e_[-1] > 5 and c.len() - q > 5 else []
            e_ = np.array(e_ + [c.len()]); m = union([c.solid(max(a - .4, 0), min(b + .4, c.len())) for a, b in zip(e_[:-1], e_[1:])])
        mid = c.C[len(c.C) // 2]; o = mid * [1, 1, 0]; ex[c.id] = (unit(o) if np.linalg.norm(o) > 5 else Z3) * 70 + (np.array([0, 60, 0]) if c.root in ("back", "plug") else 0)
        if c.id in par: q = par[c.id]; m = m - q[0].solid(max(q[1] - 30, 0), min(q[1] + 45, q[0].len())); m = max(m.decompose(), key=lambda z: z.volume())
        if c.id in OPEN:                                                                        # here the cable holds real wires
            s0, sd = OPEN[c.id]; a, b = s0 - 20, s0 + 20; Ri = min(c.R(a), c.R(b)) - .6; big = Ri > 3.1; rw = Ri / (5.12 if big else 3.1); ii = np.arange(int(np.searchsorted(c.S, a)), int(np.searchsorted(c.S, b)) + 1)[::4]; Cw = c.C[ii]; T_, U_, V_ = frames(Cw); room = sweep(Cw, Ri, 24); m = m - room; ins = []; pre = sd.lower()
            pos = [(0, 0)] + [tuple(polar(2.06 * rw, 60 * k)[:2]) for k in range(6)] + ([tuple(polar(4.0 * rw, 15 + 30 * k)[:2]) for k in range(12)] if big else [])
            for k, (x, y) in enumerate(pos):
                Cx = Cw + x * U_ + y * V_; w = sweep(Cx, rw, 10); co = sweep(Cx, rw * .56, 8); ins.append(w); nm = f"{sd} main cable, wire {k+1}"
                B.add(f"{pre}_wire{k+1:02d}", nm, "One insulated wire inside the main cable.", (WHT, ORG, WHT, BLU, WHT, WHT)[k % 6], w - co, ex[c.id], []); B.add(f"{pre}_core{k+1:02d}", nm + ", copper core", "Copper strand that carries the signal.", CU, co, ex[c.id], [f"{pre}_wire{k+1:02d}"])
            fl = room - union(ins); B.add(f"{pre}_filler", f"{sd} main cable, filler", "Soft tape that packs the wires so they do not rub.", PTFE, max(fl.decompose(), key=lambda z: z.volume()), ex[c.id], ["c_" + c.id]); c.noclip += [s0 - 12, s0, s0 + 12]
        sol[c.id] = m
    fo = 0
    for c in CB:                                                                                 # foil sleeves where a cable comes near the hot ring
        hot = (c.C[:, 2] < 92) & (np.hypot(c.C[:, 0], c.C[:, 1]) > 100); S_ = c.S; ok = hot & (S_ < c.len() - 22) & (S_ > (40 if c.kids or c.id in par else 14))
        for sa, *_ in c.kids: ok &= np.abs(S_ - sa) > 34
        if ok.sum() < 22: continue
        j = np.where(ok)[0]; e = np.where(np.diff(j) > 1)[0]; run = max(np.split(j, e + 1), key=len); a, b = S_[run[-1]] - min(len(run) - 1, 58), S_[run[-1]]
        if b - a < 18: continue
        fo += 1; f = c.solid(a, b, .9) - c.solid(max(a - 3, 0), min(b + 3, c.len())); B.add(f"foil{fo:02d}", f"Heat sleeve {fo}", "Shiny sleeve that keeps the heat of the ring chamber off the cable.", FOIL, max(f.decompose(), key=lambda z: z.volume()), ex[c.id], ["c_" + c.id]); c.noclip += list(np.arange(a - 2, b + 6, 8)); c.foil = (a, b)
    MN = [[], [], np.zeros((0, 6))]                                                              # everything of my own that a new part must not cut into
    def own_add(tag, m): MN[0].append(tag); MN[1].append(m); MN[2] = np.vstack([MN[2], m.bounding_box()])
    def mine(m, tag):
        b = np.array(m.bounding_box()); k = np.where(np.all(MN[2][:, :3] < b[3:] + .3, 1) & np.all(MN[2][:, 3:] > b[:3] - .3, 1))[0]; return [MN[1][i] for i in k if MN[0][i] != tag or not tag]
    for i, c in enumerate(CB):                                                                   # two cables that graze each other: the later one gives way
        for d_ in CB[:i]:
            rel = (c.id in par and par[c.id][0] is d_) or (d_.id in par and par[d_.id][0] is c)
            if not rel and min(np.linalg.norm(c.C[::4, None] - d_.C[None, ::4], axis=2).min(), 99) > c.r0 + d_.r0 + 3: continue
            v = (sol[c.id] ^ sol[d_.id]).volume(); a, b = (d_, c) if d_.id in par and par[d_.id][0] is c else (c, d_)
            if v > .02: q = max((sol[a.id] - sol[b.id]).decompose(), key=lambda z: z.volume()); say(f"cables {a.id} and {b.id} graze by {v:.1f} mm3, kept {q.volume()/sol[a.id].volume():.3f}"); sol[a.id] = q
    P_ = {q.id: q for q in B.P}
    for c in CB: sol[c.id] = max(sol[c.id].decompose(), key=lambda z: z.volume())
    for c in CB:                                                                                 # nothing of a cable may lie inside its own plug or marker band
        for t in ("body", "probe", "cover", "nut", "plug", "clamp", "band", "label", "boot"):
            q = P_.get(f"hw_{c.leaf.id}_{t}")
            if q is None: continue
            z = solid_of(q); w = sol[c.id] ^ z; v = w.volume()
            if v > .4 and 2 * v / max(w.surface_area(), 1e-9) > .05:
                if t in ("band", "label"): q.solid = max((z - sol[c.id]).decompose(), key=lambda m: m.volume())
                else: n_ = max((sol[c.id] - z).decompose(), key=lambda m: m.volume()); say(f"cable {c.id} ran into its own {t} by {v:.1f} mm3, kept {n_.volume()/sol[c.id].volume():.3f}"); sol[c.id] = n_
    for c in CB:                                                                                 # last resort: a cable that still presses into a neighbour is hollowed to its shape there
        h = SO.hits(sol[c.id])
        if h: q = max(cut(sol[c.id], [SO.get(i) for i, _ in h]).decompose(), key=lambda z: z.volume()); say(f"cable {c.id} pressed against {[(i, round(v, 1)) for i, v in h]}, kept {q.volume()/sol[c.id].volume():.3f}"); sol[c.id] = q
    kept = []; drop = set()
    for q in B.P:                                                                                # a label sleeve that would press into another cable is left out
        if not q.id.endswith("_label"): continue
        z = solid_of(q); bx = np.array(z.bounding_box()); cid = q.id[3:-6]
        if any((z ^ m).volume() > .02 for m in [sol[c.id] for c in CB if c.leaf.id != cid and np.all(c.C.min(0) - 5 < bx[3:]) and np.all(c.C.max(0) + 5 > bx[:3])] + kept): drop.add(q.id)
        else: kept.append(z)
    if drop: say("label sleeves left out:", sorted(drop)); B.P[:] = [q for q in B.P if q.id not in drop]
    for i, q in enumerate(B.P):                                                                  # the same for my small parts beside a neighbour
        if "_fix" in q.id or q.id.startswith(("hw_box", "hw_j_", "hw_wire")): continue
        z = solid_of(q); h = [(i, v) for i, v in SO.hits(z) if v > .4 and 2 * v / max((z ^ SO.get(i)).surface_area(), 1e-9) > .05]
        if h: say(f"{q.id} meets {[(i, round(v, 1)) for i, v in h]}"); q.solid = max(cut(z, [SO.get(i) for i, _ in h]).decompose(), key=lambda m: m.volume())
    for a, z in sol.items(): own_add(a, z)
    for q in B.P: own_add("p", solid_of(q))
    YJ = []; n = 0
    for c in CB:
        for sa, wt, k, f, sg in sorted(c.kids, key=lambda q: q[0]):
            n += 1; y = y_joint(c, sa, (k, sg)); y = y - sol[c.id] - sol[k.id]; bad = SO.hits(y)
            if bad: say("joint", n, "meets", bad[:3]); y = cut(y, [SO.get(i) for i, _ in bad])
            y = cut(y, [z for z in mine(y, "") if z is not sol[c.id] and z is not sol[k.id]]).simplify(.03) - sol[c.id] - sol[k.id]; y = cut(y, [z for z in mine(y, "") if (y ^ z).volume() > .02]); y = max(y.decompose(), key=lambda z: z.volume()); YJ.append((c.id, k.id, y)); own_add("j", y); c.noclip.append(sa + sg * 10); k.noclip.append(12); B.add(f"joint{n:02d}", f"Branch sleeve {n}", "Moulded sleeve that seals the place where a branch leaves the cable.", LOOM, y, ex[c.id], ["c_" + c.id, "c_" + k.id])
    for c in CB: B.add("c_" + c.id, c.name, f"Carries signals between the controller and {len(c.kids) + 1} places on the engine." if c.kids or getattr(c, "trunk", 0) else "Carries the signal of one sensor to the controller." if c.leaf.w == 1 else ("Carries power and commands to a motor." if "motor" in c.name else "Switches the valve and reports whether it is open or closed."), c.leaf.mat if not c.kids and not getattr(c, "trunk", 0) else LOOM, sol[c.id], ex[c.id], [f"{c.leaf.id}_boot"] + ([f"j_{c.root}_boot"] if getattr(c, "trunk", 0) else []))
    # ---- clips
    CL = []
    for c in CB: c.sol = sol[c.id]
    def put_clip(c, s, M, r, k, e, base=None, on=None):
        ck = f"clip{r}_{k['d']}_{k['xb']:.2f}"; mk = lambda: clip_band(r, k["d"], k["xb"]); n = len(CL) // 2 + 1; cs_ = T(M, cushion(r, k["w"], min(c.R(s - 5), c.R(s + 5)))) - sol[c.id]; band = T(M, protos(ck, mk)); up = M[:3, 1]
        B.add(f"clip{n:03d}_cushion", f"Cable clip {n} cushion", "Soft ring that lets the clip grip the cable without cutting it.", ORG, max(cs_.decompose(), key=lambda z: z.volume()), e, ["c_" + c.id]); B.add(f"clip{n:03d}", f"Cable clip {n}", "Loop clamp that ties the cable to the engine so it cannot shake.", AL, inst(ck, mk, M), e + up * 12, [f"clip{n:03d}_cushion"] + ([f"clip{n:03d}_base"] if base is not None else [])); CL.append((f"k{n}", band)); own_add("k", band)
        if base is not None:
            B0 = M @ place_matrix((k["xb"], -k["R"] + k["t"], 0), (0, 1, 0)); 
            for g in (k["t"] + 4.0, k["t"] + 2.4, k["t"] + 1.2, k["t"] + .4):
                hole = T(B0, cyl(k["d"] / 2, -g, 1, n=nseg(k["d"] / 2)))
                if not any((hole ^ SO.get(i)).volume() > .02 for i in SO.near(hole)): break
            b = max((base - hole).decompose(), key=lambda z: z.volume())
            sh = f"cbolt{k['d']}_{g}"; B.add(f"clip{n:03d}_bolt", f"Cable clip {n} bolt", "Closes the clip and holds it on its foot.", BOLT, inst(sh, lambda: bolt(k["d"], g, "socket"), B0), e + up * 26, [f"clip{n:03d}"])
            B.add(f"clip{n:03d}_base", f"Cable clip {n} foot", "Small foot shaped to the surface below it, for the clip to stand on.", TI if on.startswith("st_") else S321, b, e * .6, ["=" + on]); CL.append((f"b{n}", base)); own_add("b", base)
        else:
            B0 = M @ place_matrix((k["xb"], -k["R"] + k["t"], 0), (0, 1, 0), 15 * n); B.add(f"clip{n:03d}_nut", f"Cable clip {n} nut", "Holds the clip on the stud of the thrust cone.", BOLT, inst("cnut4", lambda: nut(4).rotate((180, 0, 0)), B0), e + up * 26, [f"clip{n:03d}"]); CL.append((f"b{n}", T(B0, cyl(4, 0, 4)))); own_add("b", CL[-1][1])
    miss = []; seat = {}
    for c in CB:
        for a in getattr(c, "pins", []):
            s = float(c.S[np.linalg.norm(c.C - a["c"], axis=1).argmin()]); r = a["r"]; k = dict(clip_dims(r)); k.update(d=4.0, xb=k["R"] + 5.5); X = a["M"]; y = X[:3, 2]; xl = X[:3, 0] * -a["sg"]; p = a["c"]; M = np.eye(4); zl = np.cross(xl, y); M[:3, 0] = xl; M[:3, 1] = y; M[:3, 2] = zl; M[:3, 3] = p; bd = T(M, clip_band(r, 4.0, k["xb"])); cs_ = T(M, cushion(r, k["w"], r)) - c.sol
            if (bd ^ c.sol).volume() > .05 or any((m ^ bd).volume() + (m ^ cs_).volume() > .05 for m in mine(bd + T(M, cushion(r, k["w"], r)), c.id)): say("no room for a clip on stud", a.get("n"), "for", c.id); continue
            put_clip(c, s, M, r, k, ex[c.id]); c.noclip += [s]
    for c in CB:
        L_ = c.len(); n = max(0, int(round((L_ - 40) / 75))); 
        for i in range(n):
            t = 30 + (L_ - 60) * (i + .5) / n; h = try_clip(sp, SO, c, t, mine)
            if h is None: miss.append((c.id, round(t), np.round(c.at(t)).tolist())); continue
            s, M, f, on, k, r = h; put_clip(c, s, M, r, k, ex[c.id], f, on); c.noclip.append(s)
    nt = 0
    for c in CB:                                                                                 # a few orange straps where the main cables run free
        if not getattr(c, "trunk", 0) or c.root in ("plug", "vehicle"): continue
        last = 0
        for x in np.arange(34, c.len() - 40, 6):
            if x - last < 58 or c.R(x) < 1.9 or any(abs(x - q) < 13 for q in c.noclip) or any(abs(x - q[0] - 12 * q[-1]) < 24 for q in c.kids) or any(abs(x - q) < 5 for q, _ in c.steps): continue
            y_ = c.C[int(np.searchsorted(c.S, x))] ; t_ = c.tan(x); n_ = unit(np.cross(t_, Z3) + 1e-9); m = union([c.solid(x - 1.6, x + 1.6, .8), put(box(3.2, 4.2, 2.4, .3), c.at(x) + n_ * (c.R(x) + 1.4), n_, 0, t_)]) - c.sol
            if SO.hits(m) or any((q ^ m).volume() > .01 for q in mine(m, c.id)): continue
            nt += 1; last = x; m = max(m.decompose(), key=lambda z: z.volume()); own_add("t", m); B.add(f"tie{nt:02d}", f"Cable strap {nt}", "Orange strap that keeps the sleeve of a main cable tight round its wires.", ORG, m, ex[c.id], ["c_" + c.id])
    nw = safety_wires(B, P, SO, [("ln_j_fp_out", "Methane pump outlet"), ("ln_j_op_out", "Oxygen pump outlet"), ("ln_j_mfv_in", "Methane valve inlet"), ("ln_j_mov_in", "Oxygen valve inlet"), ("ln_j_mfv_out", "Methane valve outlet"), ("ln_j_mov_out", "Oxygen valve outlet"), ("ln_j_ft_in", "Methane turbine inlet"), ("ln_j_ot_in", "Oxygen turbine inlet")], mine); say(f"{nt} ties, {nw} safety wires, {fo} heat sleeves")
    say(f"{len(CL)//2} clips, {len(miss)} places without: {miss}")
    say("worst gaps", sorted([(round(g, 2), t) for t, r, l, g, e, R in STAT])[:12]); say("own gaps", sorted([(round(e, 2), t) for t, r, l, g, e, R in STAT])[:12]); say("tight bends", sorted([(round(R / 2 / r, 1), t) for t, r, l, g, e, R in STAT])[:12]); say(f"{len(B.P)} parts")
    return B.P
