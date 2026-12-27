"""Geometry side of tools/assembly.py: what stands in the way of a part (or a finished group) that leaves in a straight line?
Method: turn everything so that the travel is +Z and stand columns on a square grid (STEP, finer for small parts). In each column the moving body sweeps
everything above its own lowest surface; any surface of another part up there blocks it. Heights are exact (triangle planes), so the WHOLE travel to free space
is covered, not samples of it. The moving body is shrunk sideways by TOL and lifted by TOLZ first, so faces that slide on each other do not count as hits.
Not seen: a clash whose whole footprint (seen along the travel) fits between columns, or whose footprint is under AREA mm2 (counted as touching); long thin clashes are seen because they cross many columns."""
import os, ctypes as C, math, hashlib, subprocess, numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); TOL, TOLZ, STEP, FINE = 0.08, 0.10, 0.35, 0.12; AREA = 0.20; SHIFTS = 5; WORKERS = int(os.environ.get("ASM_WORKERS", "3"))
def _lib():
    so, c = f"{HERE}/sweep.so", f"{HERE}/sweep.c"
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(c): subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", so + ".tmp", c, "-lm"]); os.replace(so + ".tmp", so)
    return C.CDLL(so)
L = _lib(); L.firstblock.restype = C.c_int
def ptr(a): return a.ctypes.data_as(C.c_void_p)
def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
def basis(w, twist=17.3):
    """Rotation whose third row is w; the grid is twisted so that columns do not run along model edges."""
    w = unit(w); h = np.array([1.0, 0, 0]) if abs(w[0]) < 0.9 else np.array([0, 1.0, 0]); u = unit(h - w * (h @ w)); v = np.cross(w, u); a = math.radians(twist)
    return np.array([u * math.cos(a) + v * math.sin(a), -u * math.sin(a) + v * math.cos(a), w])
class Scene:
    def __init__(s, parts):
        s.P = parts; s.ids = [p["id"] for p in parts]; s.ix = {i: k for k, i in enumerate(s.ids)}
        s.V = np.ascontiguousarray(np.concatenate([p["v"] for p in parts]), np.float32); s.F = np.ascontiguousarray(np.concatenate([p["f"] for p in parts]), np.int32)
        s.vo = np.r_[0, np.cumsum([len(p["v"]) for p in parts])].astype(np.int32); s.fo = np.r_[0, np.cumsum([len(p["f"]) for p in parts])].astype(np.int32)
        s.box = np.array([p["bbox"] for p in parts], float); s.c = (s.box[:, :3] + s.box[:, 3:]) / 2; s.half = (s.box[:, 3:] - s.box[:, :3]) / 2
        s.hash = [hashlib.sha1(p["v"].tobytes() + p["f"].tobytes()).hexdigest()[:16] for p in parts]; s.axes = {}; s.over = {}
    def axis(s, i):
        """The part's own axis (bolt, pin, ring, tube): from the shared shape if it has one, else the odd one out of its three main axes; None if there is none."""
        if i in s.axes: return s.axes[i]
        p = s.P[i]; r = None
        if p["inst"] is not None: r = unit(np.asarray(p["inst"][1], float)[:3, 2])
        else:
            T = p["v"][p["f"]].astype(float); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1) / 2 + 1e-12; m = T.mean(1); q = (a[:, None] * m).sum(0) / a.sum(); d = m - q
            w, U = np.linalg.eigh((a[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0) / a.sum()); k = 0 if (w[1] - w[0]) > (w[2] - w[1]) else 2; r = U[:, k]
        s.axes[i] = r; return r
    def main_axes(s, i):
        if ("m", i) not in s.axes: s.axes["m", i] = s._main(i)
        return s.axes["m", i]
    def _main(s, i):
        p = s.P[i]; T = p["v"][p["f"]].astype(float); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1) / 2 + 1e-12; m = T.mean(1); d = m - (a[:, None] * m).sum(0) / a.sum()
        return np.linalg.eigh((a[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0))[1].T
    def verts(s, mov): return np.concatenate([s.V[s.vo[i]:s.vo[i + 1]] for i in mov]).astype(float)
    def ahead(s, lo, hi, R, cand):
        """Candidates whose box can meet the window [lo,hi] (turned frame) at or beyond the start."""
        c = s.c[cand] @ R.T; h = s.half[cand] @ np.abs(R).T
        return cand[(c[:, 0] + h[:, 0] > lo[0]) & (c[:, 0] - h[:, 0] < hi[0]) & (c[:, 1] + h[:, 1] > lo[1]) & (c[:, 1] - h[:, 1] < hi[1]) & (c[:, 2] + h[:, 2] > lo[2] + TOLZ)]
    def prep(s, mov, d, step=None, twist=17.3, offset=None, tol=TOL):
        """Lowest surface of the moving body in every column (shrunk sideways by tol)."""
        mov = np.asarray(sorted(mov), np.int32); R = basis(d, twist); q = s.verts(mov); q = (q if offset is None else q + offset) @ R.T; lo, hi = q.min(0), q.max(0)
        w = hi[:2] - lo[:2]; st = step or min(STEP, max(FINE, float(w.min()) / 24)); st = max(st, math.sqrt(w[0] * w[1] / (3e5 if step is None else 6e6))); nx, ny = int(w[0] / st) + 1, int(w[1] / st) + 1
        grid = np.array([lo[0] + 0.00137 + (w[0] - (nx - 1) * st) / 2, lo[1] + 0.00171 + (w[1] - (ny - 1) * st) / 2, st]); H = np.empty(nx * ny, np.float32); Rc = np.ascontiguousarray(R); g2 = grid.copy(); dz = 0.0
        if offset is not None: o = R @ np.asarray(offset, float); g2[:2] -= o[:2]; dz = o[2]      # rasterise the unmoved mesh on a grid moved the other way
        L.lowest(ptr(s.V), ptr(s.F), ptr(s.vo), ptr(s.fo), ptr(mov), len(mov), ptr(Rc), ptr(g2), nx, ny, C.c_double(tol), SHIFTS, ptr(H))
        if dz: H[H < 1e30] += np.float32(dz)
        return dict(off=offset, mov=mov, R=Rc, lo=lo, hi=hi, grid=grid, nx=nx, ny=ny, H=H, st=st, thr=max(2, math.ceil(AREA / st ** 2)))
    def near(s, q, cand):
        cand = np.asarray(cand, np.int32); return s.ahead(q["lo"], q["hi"], q["R"], cand).astype(np.int32) if len(cand) else cand
    def first(s, q, cand):
        """Index in cand (already filtered by near) of the first part in the way, or -1."""
        k0 = 0
        while True:
            j = s._first(q, cand[k0:])
            if j < 0 or not s.rest_only(q, int(cand[k0 + j])): return -1 if j < 0 else k0 + j
            k0 += j + 1
    def rest_only(s, q, c):
        """True if the two overlap a little where they stand (facets, a shaved fillet: tools/check.py judges that) and the body meets nothing NEW of that part on its way out."""
        if not any(p in s.over.get(c, ()) for p in q["mov"].tolist()): return False
        d = q["R"][2]; return not s.leg(q["mov"].tolist(), d, 5000.0, [c], step=max(q["st"], 0.2), offset=q.get("off"))
    def _first(s, q, cand):
        h = np.zeros(1, np.int32); c = np.ascontiguousarray(cand, np.int32)
        return L.firstblock(ptr(s.V), ptr(s.F), ptr(s.vo), ptr(s.fo), ptr(c), len(c), ptr(q["R"]), ptr(q["grid"]), q["nx"], q["ny"], ptr(q["H"]), C.c_double(TOLZ), q["thr"], ptr(h)) if len(c) else -1
    def blockers(s, mov, d, cand, step=None, twist=17.3, offset=None, tol=TOL, thr=None):
        """{blocking part index: (columns, height mm, point)} for the body made of parts mov leaving along d to free space. offset: the body starts moved by this vector."""
        q = s.prep(mov, d, step, twist, offset, tol); cand = s.near(q, np.array(sorted(set(map(int, cand)) - set(q["mov"].tolist())), np.int32)); n = len(cand)
        if not n: return {}
        hits = np.zeros(n, np.int32); dep = np.zeros(n, np.float32); at = np.zeros((n, 3), np.float32)
        L.blockers(ptr(s.V), ptr(s.F), ptr(s.vo), ptr(s.fo), ptr(cand), n, ptr(q["R"]), ptr(q["grid"]), q["nx"], q["ny"], ptr(q["H"]), C.c_double(TOLZ), 0, ptr(hits), ptr(dep), ptr(at))
        return {int(cand[k]): (int(hits[k]), float(dep[k]), (q["R"].T @ at[k].astype(float)).round(1).tolist()) for k in np.where(hits >= (thr or q["thr"]))[0] if not s.rest_only(q, int(cand[k]))}
    def leg(s, mov, d, D, cand, step=None, twist=17.3, offset=None):
        """Same for a move of length D only: {blocking part: (columns, travel mm at which it is met)}."""
        mov = np.asarray(sorted(mov), np.int32); R = basis(d, twist); o = np.zeros(3) if offset is None else R @ np.asarray(offset, float); q = s.verts(mov) @ R.T + o; lo, hi = q.min(0), q.max(0)
        cand = np.asarray(sorted(set(cand) - set(mov.tolist())), np.int32)
        if not len(cand): return {}
        cand = s.ahead(lo, hi, R, cand); c = s.c[cand] @ R.T; h = s.half[cand] @ np.abs(R).T; cand = cand[c[:, 2] - h[:, 2] < hi[2] + D].astype(np.int32)
        if not len(cand): return {}
        out = {}; Rc = np.ascontiguousarray(R); o = np.ascontiguousarray(o); cc = s.c[cand] @ R.T; ch = s.half[cand] @ np.abs(R).T; clo, chi = cc - ch, cc + ch; bw = float((hi[:2] - lo[:2]).min())
        for m in mov:                                                         # piece by piece, each only over the area it shares with what may be in its way
            q = s.verts([m]) @ R.T + o; ml, mh = q.min(0), q.max(0); k = np.where(np.all(clo[:, :2] < mh[:2], 1) & np.all(chi[:, :2] > ml[:2], 1) & (chi[:, 2] > ml[2]) & (clo[:, 2] < mh[2] + D))[0]
            if not len(k): continue
            a = np.maximum(ml[:2], clo[k][:, :2].min(0)); b = np.minimum(mh[:2], chi[k][:, :2].max(0)); w = b - a; c = cand[k].astype(np.int32); st = step or min(STEP, max(FINE, bw / 24)); st = max(st, math.sqrt(w[0] * w[1] / 2.5e5)); nx, ny = int(w[0] / st) + 1, int(w[1] / st) + 1
            grid = np.array([a[0] + 0.00137, a[1] + 0.00171, st]); hits = np.zeros(len(c), np.int32); first = np.zeros(len(c), np.float32); one = np.array([m], np.int32)
            L.leg(ptr(s.V), ptr(s.F), ptr(s.vo), ptr(s.fo), ptr(one), 1, ptr(c), len(c), ptr(Rc), ptr(o), ptr(grid), nx, ny, C.c_double(TOL), C.c_double(TOLZ), C.c_double(D), ptr(hits), ptr(first))
            for x, h, f in zip(c.tolist(), hits.tolist(), first.tolist()):
                if h >= max(2, math.ceil(AREA / st ** 2)): g = out.get(x, (0, 1e9)); out[x] = (g[0] + h, min(g[1], f))
        return out
def seen(sc, i, cand):
    """Largest share of part i's outline that is open to the outside along any of 26 directions, with the parts cand already there."""
    import itertools
    best = 0.0; mov = np.array([i], np.int32); v = sc.verts([i])
    for d in itertools.product((0, 1, -1), repeat=3):
        if not any(d): continue
        R = np.ascontiguousarray(basis(d)); q = v @ R.T; lo, hi = q.min(0), q.max(0); w = hi[:2] - lo[:2]; st = max(0.1, min(STEP, float(w.min()) / 10), math.sqrt(w[0] * w[1] / 4e5)); nx, ny = int(w[0] / st) + 1, int(w[1] / st) + 1
        c = sc.ahead(lo, hi, R, np.asarray(cand, np.int32)); c = c[c != i].astype(np.int32); grid = np.array([lo[0] + .0013, lo[1] + .0017, st]); out = np.zeros(2, np.int32)
        L.visible(ptr(sc.V), ptr(sc.F), ptr(sc.vo), ptr(sc.fo), ptr(mov), 1, ptr(c), len(c), ptr(R), ptr(grid), nx, ny, C.c_double(TOLZ), ptr(out)); best = max(best, out[1] / max(out[0], 1))
        if best > 0.5: break
    return best
def dedupe(D, deg=2.0):
    out = []
    for d in D:
        d = unit(d)
        if all(d @ e < math.cos(math.radians(deg)) for e in out): out.append(d)
    return out
AX = [np.array(a, float) for a in ((0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
def pmap(fn, jobs, procs=int(os.environ.get("ASM_PROCS", "3"))):
    """fn over jobs in forked processes, results in order."""
    global _FN
    if len(jobs) < 40: return [fn(j) for j in jobs]
    import multiprocessing as mp
    _FN = (fn, jobs)
    with mp.get_context("fork").Pool(min(procs, len(jobs))) as pl: return pl.map(_run, range(len(jobs)), chunksize=max(1, len(jobs) // (procs * 6)))
_FN = None
def _run(k): return _FN[0](_FN[1][k])
def pool(): return ThreadPoolExecutor(WORKERS)
def margin(sc, b, d, w, offset=None):
    """How far the body would have to shrink sideways to come out clear: tells a near miss (facets, a rubbing fit) from a real obstacle."""
    for t in (0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0):
        if not sc.blockers(b, d, w, tol=t, offset=offset): return t
    return None
