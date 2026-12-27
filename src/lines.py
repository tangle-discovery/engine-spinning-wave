"""Feed lines and joints: every pipe between the pumps, valves, injector and the cooled walls. Id prefix ln_.
Pipes are bent like flight tubing: smooth curves in several planes that follow the round engine. One Run = one bent pipe; pipe, weld beads,
insulation, bands and clamps all use the same rings of points along it, so their faces meet exactly."""
import math, numpy as np
from common import *
from layout import PORTS, _pol
G = "Feed lines and joints"
SS, N718, N625 = "Stainless steel 321, tube", "Nickel alloy 718, machined", "Nickel alloy 625, printed"
A286, AL, PTFE, ST = "Alloy steel A286, bolts", "Aluminium 7075, clear anodised", "Glass-filled PTFE", "Stainless steel 304L"
BLK, FOIL = "Ceramic fibre blanket", "Gold-coated polyimide foil"
V = lambda *a: np.array(a, float)
pol = lambda r, a, z: V(*_pol(r, a, z))
PROBES = {"fuel": {}, "lox": {}}; BOSSES = []; RUNS = {}
_rng = np.random.default_rng(7)
_spin = lambda: 15.0 * int(_rng.integers(0, 24))      # random turn of a bolt or nut, in whole facets

# ------------------------------------------------------------------ one bent pipe
def upref(d): return V(0, 0, 1) if abs(d[2]) < 0.9 else V(1, 0, 0)
def skin(C, U, W, Ro, Ri=None, inner=None, half=False):
    """Closed body from rings of points: outside radii Ro (per ring and angle), inside radii Ri or solid. inner=(C, U, W): the inside may follow
    its own rings (same two ends). half: the inside gets every second facet, enough for a bore."""
    def ringpts(C, U, W, R, n): a = np.arange(n) * 2 * np.pi / n; return (C[:, None] + (np.cos(a)[None, :, None] * U[:, None] + np.sin(a)[None, :, None] * W[:, None]) * R[..., None]).reshape(-1, 3)
    def wall(o, m, n, f):
        k = np.arange(n); k1 = (k + 1) % n
        for i in range(m - 1): p, q = o + i * n, o + (i + 1) * n; t = [np.stack([p + k, p + k1, q + k1], 1), np.stack([p + k, q + k1, q + k], 1)]; F.extend(t if f else [x[:, ::-1] for x in t])
    m = len(C); Ro = np.asarray(Ro, float); n = Ro.shape[1]; F = []; X = ringpts(C, U, W, Ro, n); k = np.arange(n); k1 = (k + 1) % n; e = (m - 1) * n; wall(0, m, n, True)
    if Ri is None: X = np.vstack([X, C[:1], C[-1:]]); c = m * n; F += [np.stack([np.full(n, c), k1, k], 1), np.stack([np.full(n, c + 1), e + k, e + k1], 1)]
    else:
        Ci, Ui, Wi = inner or (C, U, W); mi = len(Ci); o = m * n; Ri = np.asarray(Ri, float)
        if half: n2 = n // 2; h = np.arange(n2); h1 = (h + 1) % n2; X = np.vstack([X, ringpts(Ci, Ui, Wi, Ri[:, ::2], n2)]); wall(o, mi, n2, False); u, v, w = 2 * h, 2 * h + 1, (2 * h + 2) % n; E = o + (mi - 1) * n2; F += [np.stack([v, u, o + h], 1), np.stack([v, o + h, o + h1], 1), np.stack([w, v, o + h1], 1), np.stack([e + u, e + v, E + h], 1), np.stack([e + v, E + h1, E + h], 1), np.stack([e + v, e + w, E + h1], 1)]
        else: X = np.vstack([X, ringpts(Ci, Ui, Wi, Ri, n)]); wall(o, mi, n, False); E = o + (mi - 1) * n; F += [np.stack([k1, k, o + k], 1), np.stack([k1, o + k, o + k1], 1), np.stack([e + k, e + k1, E + k], 1), np.stack([e + k1, E + k1, E + k], 1)]
    F = np.concatenate(F).astype(np.uint32); M = Manifold(Mesh(X.astype(np.float32), F))
    if str(M.status()) != "No error": raise ValueError(f"skin: {M.status()}")
    return M if M.volume() > 0 else Manifold(Mesh(X.astype(np.float32), F[:, ::-1]))
def bez(p0, d0, p1, d1, L=None, n=400):
    """Smooth bend leaving p0 along d0 and arriving at p1 along d1. Without L the two handle lengths are chosen for the gentlest tightest bend."""
    p0, p1, d0, d1 = V(*p0), V(*p1), unit(d0), unit(d1); t = np.linspace(0, 1, n)[:, None]; D = np.linalg.norm(p1 - p0)
    f = lambda a, b: (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * (p0 + d0 * a) + 3 * (1 - t) * t * t * (p1 - d1 * b) + t ** 3 * p1
    if L is None: L = max(((a, b) for a in np.linspace(.2, 1.3, 23) * D for b in np.linspace(.2, 1.3, 23) * D), key=lambda q: minrad(f(*q)))
    return f(*L)
def minrad(C):
    C = resample(C, 160); T = np.diff(C, axis=0); l = np.linalg.norm(T, axis=1); T /= l[:, None]; k = np.linalg.norm(np.diff(T, axis=0), axis=1) / ((l[1:] + l[:-1]) / 2); return 1 / max(k.max(), 1e-9)
def resample(C, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; q = np.linspace(0, s[-1], n); return np.stack([np.interp(q, s, C[:, i]) for i in range(3)], 1)
class Run:
    """key: short name; C: centre line; ro/ri: radii; up0/up1: direction that facet 0 must line up with at each end (port flanges)."""
    def __init__(s, key, plain, C, bore, wall=None, stub=(4.0, 4.0), fluid="fuel", ex=(0, 0, 0), mat=SS, d0=None, d1=None, step=13.0, ro=None):
        f = flange_size(bore) if wall is None else None; s.key, s.plain, s.fluid, s.ex, s.mat, s.step = key, plain, fluid, np.asarray(ex, float), mat, step
        s.ri = bore / 2; s.ro = s.ri + (f["wall"] if f else wall); s.n = {96: 64, 64: 48, 40: 32, 24: 20}[nseg(s.ro)]; C = np.asarray(C, float); d0 = unit(C[1] - C[0]) if d0 is None else unit(d0); d1 = unit(C[-1] - C[-2]) if d1 is None else unit(d1)
        s.stub = stub; C = np.vstack([*([C[:1] - d0 * stub[0]] if stub[0] > 0 else []), C, *([C[-1:] + d1 * stub[1]] if stub[1] > 0 else [])]); s.D = resample(C, 2400); s.L = float(np.linalg.norm(np.diff(s.D, axis=0), axis=1).sum()); s.S = np.linspace(0, s.L, 2400)
        T = np.gradient(s.D, axis=0); T[0], T[-1] = d0, d1; T /= np.linalg.norm(T, axis=1, keepdims=True); T[s.S <= stub[0] + 1e-6] = d0; T[s.S >= s.L - stub[1] - 1e-6] = d1; U = [unit(upref(d0) - d0 * (upref(d0) @ d0))]
        for i in range(1, len(T)): U.append(unit(U[-1] - T[i] * (U[-1] @ T[i])))
        U = np.array(U); h = unit(upref(d1) - d1 * (upref(d1) @ d1)); a = math.atan2(np.cross(U[-1], h) @ d1, U[-1] @ h); fa = 2 * math.pi / s.n; a -= fa * round(a / fa)
        W = np.cross(T, U); q = (a * s.S / s.L)[:, None]; s.T, s.U = T, U * np.cos(q) + W * np.sin(q); s.W = np.cross(s.T, s.U); s.breaks = {0.0, s.L, 1.7, s.L - 1.7, min(stub[0], s.L), max(s.L - stub[1], 0)}
        s.minr = minrad(s.D); s.jobs = []; s.bosses = []; s.splits = [0.0, s.L]; RUNS[key] = s
        s.parts = []
    def at(s, x):
        i = np.interp(x, s.S, np.arange(len(s.S))); j = min(int(i), len(s.S) - 2); f = i - j; g = lambda A: A[j] * (1 - f) + A[j + 1] * f
        T = unit(g(s.T)); U = g(s.U); U = unit(U - T * (U @ T)); return g(s.D), T, U
    def brk(s, *x): s.breaks |= {float(min(max(q, 0), s.L)) for q in x}
    def rings(s, a, b):
        if not hasattr(s, "R"): s.R = s._grid()
        q = [x for x in s.R if a - 1e-6 <= x <= b + 1e-6]
        if abs(q[0] - a) > 1e-3 or abs(q[-1] - b) > 1e-3: raise ValueError(f"{s.key}: no ring at {a} or {b}")
        A = [s.at(x) for x in q]; C, T, U = (np.array([y[i] for y in A]) for i in range(3)); return np.array(q), C, U, np.cross(T, U)
    def _grid(s):
        B = sorted(s.breaks); B = [b for i, b in enumerate(B) if i == 0 or b - B[i - 1] > 1e-3]; out = []
        Td = s.T[::24]; Sd = s.S[::24]; ang = np.r_[0, np.cumsum(np.arccos(np.clip(np.sum(Td[1:] * Td[:-1], 1), -1, 1)))]
        for a, b in zip(B[:-1], B[1:]):
            t = math.degrees(np.interp(b, Sd, ang) - np.interp(a, Sd, ang)); n = max(1, math.ceil(t / s.step - 0.05), math.ceil((b - a) / 40)); m = np.interp(np.linspace(0, 1, n + 1), np.linspace(0, 1, 60), np.linspace(a, b, 60)); out += list(m[:-1])
        return np.array(out + [B[-1]])
    def solid(s, a, b, ro=None, ri=None, half=False):
        q, C, U, W = s.rings(a, b); one_ = np.ones((len(q), s.n)); return skin(C, U, W, one_ * (s.ro if ro is None else ro), one_ * ri if ri else None, half=half)
    def pipe(s, a=0, b=None): return s.solid(a, s.L if b is None else b, s.ro, s.ri, half=True)
    def bore(s, a=0, b=None, over=2.0):
        b = s.L if b is None else b; q, C, U, W = s.rings(a, b); C = np.vstack([C[:1] - np.cross(U[0], W[0]) * over, C, C[-1:] + np.cross(U[-1], W[-1]) * over]); U = np.vstack([U[:1], U, U[-1:]]); W = np.vstack([W[:1], W, W[-1:]])
        return skin(C, U, W, np.full((len(C), s.n // 2), s.ri))
    def M(s, x, g=None, flip=False):
        """Matrix whose Z runs along the pipe at x and whose X points to world direction g (or along facet 0)."""
        c, T, U = s.at(x); return place_matrix(c, -T if flip else T, 0, U if g is None else np.asarray(g, float))
    def add(s, *p): s.parts += list(p)

    # ---- things on the pipe. Everything that needs its own rings must be declared before the first body is made
    def split(s, *xs): s.splits = sorted(set(s.splits) | set(xs)); s.brk(*xs, *[x + d for x in xs for d in (-1.7, 1.7)])
    def tap(s, x, g, h=5.0, r=None, hole=2.0, what=None, of=None):
        """Raised round pad on the pipe at x towards g, drilled into the flow. what= makes it a sensor place (standard thread), else a small tube starts there."""
        c, T, U = s.at(x); g = np.asarray(g, float); g = unit(g - T * (g @ T)); p = c + g * s.ro; i = len(s.bosses); s.bosses.append((x, p, g, h, r, hole, what, of)); return p + g * h, g
    def finish(s):
        E = s.splits; names = []
        for i, (a, b) in enumerate(zip(E[:-1], E[1:])):
            if getattr(s, "skip", None) and i in s.skip: names.append(s.skip[i]); continue
            pid = f"ln_{s.key}_pipe{i+1}" if len(E) > 2 else f"ln_{s.key}_pipe"; names.append(pid); B = [q for q in s.bosses if a <= q[0] < b]
            if not B: m = s.pipe(a, b)
            else:
                m = union([s.solid(a, b)] + [boss_add(p, g, h, root=s.ro * .75) if what else put(rev([(0, -s.ro * .75), (r + 2.2, -s.ro * .75), (r + 2.2, .6), (r + .5, 2.4), (r, h - .5), (r - .5, h), (0, h)], nseg(r)), p, g) for x, p, g, h, r, hole, what, of in B])
                m = cut(m, [s.bore(a, b)] + [boss_cut(p, g, h, through=s.ro * .6) if what else put(cyl(hole, -s.ro * .6, h + 1), p, g) for x, p, g, h, r, hole, what, of in B])
                for x, p, g, h, r, hole, what, of in B:
                    if what: BOSSES.append(dict(pos=tuple(np.round(p, 4)), dir=tuple(np.round(g, 6)), what=what, of=of, owner=pid))
            w = [q for q in (a, b)]; s.add(Part(pid, s.plain + (f", length {i+1}" if len(E) > 2 else ""), G, s.fn, s.mat, m, tuple(s.ex), [], heat_near([s.at(q)[0] for q in w], s.ro + 5, .42)))
        s.names = names
        for i, x in enumerate(E):
            if i in getattr(s, "nobead", ()): continue
            s.add(Part(f"ln_{s.key}_weld{i+1}", f"{s.plain}, weld {i+1}", G, "Joins two pieces of the line for good, without a gap for leaks.", N718, inst(f"bead{s.ro:.2f}", lambda: weld_bead(s.ro), s.M(x)), tuple(s.ex), [names[min(i, len(names) - 1)]]))
        for j in s.jobs: j()
        return s.parts
    def owner(s, x): return s.names[max(0, int(np.searchsorted(s.splits, x)) - 1)]
    def wrap(s, a, b, t, gap=38.0, mat=BLK, word="insulation", fine=7.0):
        """Fitted insulation between a and b, pulled in under steel bands."""
        k = max(2, round((b - a - 14) / gap) + 1); X = np.linspace(a + 8, b - 8, k); bw = 2.4; g = np.concatenate([[a, a + 1.5, a + 4, b - 4, b - 1.5, b], X - bw, X + bw] + [np.linspace(p + bw, q - bw, max(3, int((q - p) / fine)))[1:-1] for p, q in zip(X[:-1], X[1:])]); s.brk(a, b); g = np.unique(np.round(g, 4)); foil = mat == FOIL; ph = _rng.uniform(0, 6.28, 6)
        def radii(q):
            d = np.min(np.abs(q[:, None] - X[None]), 1); f = np.clip((d - bw) / (gap / 2 - bw), 0, 1); th = np.arange(s.n) * 2 * np.pi / s.n; e = np.clip(np.minimum(q - a, b - q) / 4, 0, 1)
            puff = np.sqrt(np.clip(1 - (1 - f) ** 2, 0, 1)); base = t * (.70 + .30 * puff) * (.45 + .55 * np.sqrt(e)); lump = (np.cos(3 * th + ph[0] + q[:, None] * .05) + .7 * np.cos(5 * th + ph[1] - q[:, None] * .09) + .6 * np.cos(2 * th + ph[2] + q[:, None] * .13)) * .045 * t * f[:, None]
            seam = np.exp(-((th - math.pi) / .16) ** 2)[None] * min(1.0, t * .3) * np.clip(f * 4, 0, 1)[:, None]; R = s.ro + base[:, None] + lump + seam
            if foil: R = R + np.random.default_rng(3).uniform(-.32, .32, R.shape) * np.clip(f * 3, 0, 1)[:, None]
            return R
        def go():
            _, *inn = s.rings(a, b); q = g; A_ = [s.at(x) for x in q]; C, T, U = (np.array([y[i] for y in A_]) for i in range(3)); W = np.cross(T, U); R = radii(q); own = s.owner((a + b) / 2); wid = f"ln_{s.key}_{'foil' if foil else 'blanket'}{int(a)}"
            s.add(Part(wid, f"{s.plain}, {word}" + (f" from {int(a)} mm"), G, "Thin shiny wrap that keeps the pipe's heat away from its neighbours." if foil else "Soft jacket that keeps the cold liquid cold and stops ice growing on the pipe.", mat, skin(C, U, W, R, np.full((len(inn[0]), s.n), s.ro), inner=inn), tuple(s.ex * 1.25), [own]))
            for i, x in enumerate(X):
                k_ = (q >= x - bw - 1e-3) & (q <= x + bw + 1e-3); ro = R[k_]; m = skin(C[k_], U[k_], W[k_], ro + .55, ro); Mx = s.M(x, s.U_out(x)); r1 = float(ro.max())
                bk = union([box(2.2, 7, 3.6, .4, (r1 + 1.1, 0, 0)), box(1.2, 9, 4.6, .3, (r1 + .8, 0, 0))]).transform(Mx[:3]) - skin(C[k_], U[k_], W[k_], ro + .3) 
                s.add(Part(f"{wid}_band{i+1}", f"{s.plain}, {word} band {i+1}" + f" from {int(a)} mm", G, "Steel strap with a buckle that holds the wrap tight on the pipe.", ST, union([m, bk]), tuple(s.ex * 1.5), [wid]))
        s.jobs.append(go)
    def U_out(s, x): c, T, U = s.at(x); r = V(c[0], c[1], 0); r = r - T * (r @ T); return unit(r) if np.linalg.norm(r) > 1 else U
    def clamp(s, x, g, extra=None, w=9.0, cu=1.2, t=2.2, tag="clamp", plain="clamp", ears=None, fn=None, mat=AL, cuts=None):
        """Cushioned band clamp at x with ears on the side away from g (or towards ears). extra(M, R) returns world solids that become one piece with the band."""
        s.brk(x - w / 2 - 1.2, x + w / 2 + 1.2)
        def go():
            c, T, U = s.at(x); g_ = np.asarray(g, float); M = s.M(x, -g_ if ears is None else ears); R = s.ro + cu; a, b = x - w / 2 - 1.2, x + w / 2 + 1.2; cid = f"ln_{s.key}_{tag}"; d = 4.0; e = R + t + 5.2
            s.add(Part(cid + "_cushion", f"{s.plain}, {plain} cushion", G, "Soft lining so that the clamp cannot rub the pipe.", PTFE, s.solid(a, b, s.ro + cu, s.ro), tuple(s.ex), [s.owner(x)]))
            band = rev([(R - .8, -w / 2 + .5), (R + t - .5, -w / 2), (R + t, -w / 2 + .5), (R + t, w / 2 - .5), (R + t - .5, w / 2), (R - .8, w / 2)], s.n); ear = box(e + 5 - R, 9, w, .8, ((R + e + 5) / 2 - .2, 0, 0))
            m = union([band, ear]).transform(M[:3]); ex = extra(M, R + t) if extra else []
            m = union([m] + ex); hole = cyl(d / 2 + .15, -20, 20, n=20).rotate((90, 0, 0)).translate((e, 0, 0)); slot = box(14, 1.6, w + 2, 0, (R + 6.4, 0, 0))
            try: m = one(cut(m, [s.solid(a, b, s.ro + cu), hole.transform(M[:3]), slot.transform(M[:3])] + (cuts(M, R + t) if cuts else [])))
            except ValueError as er: raise ValueError(f'{cid}: {er}')
            m = m.simplify(.02); y = M[:3, 1]; p = c + M[:3, 0] * e
            s.add(Part(cid, f"{s.plain}, {plain}", G, fn or "Grips the pipe through a soft lining and ties it to its neighbour so it cannot shake.", mat, m, tuple(s.ex * 1.3), [cid + "_cushion"]),
                  Part(cid + "_bolt", f"{s.plain}, {plain} bolt", G, "Closes the clamp round the pipe.", A286, inst("cbolt4", lambda: bolt(4, 13.2, "twelve"), place_matrix(p + y * 4.5, y, _spin())), tuple(s.ex * 1.3 + y * 18), [cid]),
                  Part(cid + "_nut", f"{s.plain}, {plain} nut", G, "Holds the clamp bolt.", A286, inst("nut4", lambda: nut(4), place_matrix(p - y * 4.5, y, _spin())), tuple(s.ex * 1.3 - y * 14), [cid, cid + "_bolt"]))
        s.jobs.append(go)
def tie(A, xa, B, xb, tag, plain, w=9.0, bar=4.2):
    """One clamp body gripping two pipes with a drilled web between them."""
    ca, cb = A.at(xa)[0], B.at(xb)[0]; g = unit(cb - ca); R = B.ro + 1.2; B.brk(xb - w / 2 - 1.2, xb + w / 2 + 1.2); st = {}
    def extra(M, Ra):
        Mb = B.M(xb, g); hb = rev([(R - .8, -w / 2), (R + 2.2, -w / 2 + .4), (R + 2.2, w / 2 - .4), (R - .8, w / 2)], B.n); e = R + 2.2 + 5.2
        ear = box(e + 5 - R, 9, w, .8, ((R + e + 5) / 2 - .2, 0, 0)); Ta = A.at(xa)[1]; tb = B.at(xb)[1]; k = lambda c, d, T: put(box(w * .9, bar, 2, .4), c, g, 0, T); web = Manifold.batch_hull([k(ca + g * (A.ro + 1.6), g, Ta), k(cb - g * (B.ro + 1.6), g, tb if tb @ Ta > 0 else -tb)])
        return [union([hb, ear]).transform(Mb[:3]), web]
    def cuts(M, Ra):
        Mb = B.M(xb, g); e = R + 7.4; L = np.linalg.norm(cb - ca) - A.ro - B.ro; out = [B.solid(xb - w / 2 - 1.2, xb + w / 2 + 1.2, R), cyl(2.15, -20, 20, n=20).rotate((90, 0, 0)).translate((e, 0, 0)).transform(Mb[:3]), box(14, 1.6, w + 2, 0, (R + 6.4, 0, 0)).transform(Mb[:3])]
        if L > 14: out.append(put(cyl(w * .24, -20, 20, n=24), (ca + g * A.ro + cb - g * B.ro) / 2, np.cross(g, A.at(xa)[1])))
        return out
    A.clamp(xa, g, extra, w, tag=tag, plain=plain, cuts=cuts)
    def go():
        Mb = B.M(xb, g); y = Mb[:3, 1]; p = Mb[:3, 3] + Mb[:3, 0] * (R + 7.4); cid = f"ln_{A.key}_{tag}"
        A.add(Part(cid + "_cushion2", f"{A.plain}, {plain} second cushion", G, "Soft lining so that the clamp cannot rub the second pipe.", PTFE, B.solid(xb - w / 2 - 1.2, xb + w / 2 + 1.2, R, B.ro), tuple(B.ex), [cid]),
              Part(cid + "_bolt2", f"{A.plain}, {plain} second bolt", G, "Closes the clamp round the second pipe.", A286, inst("cbolt4", lambda: bolt(4, 13.2, "twelve"), place_matrix(p + y * 4.5, y, _spin())), tuple(A.ex * 1.3 + y * 18), [cid]),
              Part(cid + "_nut2", f"{A.plain}, {plain} second nut", G, "Holds the second clamp bolt.", A286, inst("nut4", lambda: nut(4), place_matrix(p - y * 4.5, y, _spin())), tuple(A.ex * 1.3 - y * 14), [cid, cid + "_bolt2"]))
    A.jobs.append(go)

# ------------------------------------------------------------------ joints and branched bodies
def joint(key, plain, port, ex=(0, 0, 0)):
    """port_joint with the flange stored once per size and every bolt turned to its own angle."""
    P = PORTS[port]; J = port_joint(f"ln_j_{key}", plain, P, G, ex); b = P["bore"]; import common
    J[0].solid = inst(f"flange{b}", lambda: flange(b, 6.0, True), common._port_matrix(P, True)); J[0].touches = []
    for p in J[2:]:
        a = math.radians(_spin()); R = np.eye(4); R[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]; M = np.eye(4); M[:3] = p.solid.M; p.solid = Inst(p.solid.key, M @ R)
        p.touches = [t for t in p.touches if t.startswith("ln_")]
    return J
def _pm(P):
    import common; return common._port_matrix(P, False)
def start(port, neck=6.0): P = PORTS[port]; return P["pos"] + P["dir"] * (flange_size(P["bore"])["t"] + neck), P["dir"]
def blend(legs, k=7.0, edge=2.6, ribs=None):
    """Smooth cast-looking body round several curved legs [(points, radii)]: the crotches melt into each other."""
    Q = []
    for C, R in legs:
        c = resample(np.asarray(C, float), 22); r = np.interp(np.linspace(0, 1, 22), np.linspace(0, 1, len(R)), R); Q.append((c[:-1], c[1:] - c[:-1], r[:-1], np.diff(r), np.sum((c[1:] - c[:-1]) ** 2, 1)))
    lo = np.min([np.min(np.vstack([q[0], q[0] + q[1]]), 0) for q in Q], 0) - 24; hi = np.max([np.max(np.vstack([q[0], q[0] + q[1]]), 0) for q in Q], 0) + 24; h = edge * .8
    ax = [np.arange(lo[i] - h, hi[i] + 2 * h, h) for i in range(3)]; X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).astype(np.float32); acc = np.zeros(X.shape[:3], np.float32)
    for a, d, r, dr, l2 in Q:              # field on a grid first (fast), then read between grid points
        best = np.full(X.shape[:3], -1e3, np.float32)
        for a_, d_, r_, e_, l_ in zip(a, d, r, dr, l2): p = X - a_.astype(np.float32); t = np.clip(p @ d_.astype(np.float32) / l_, 0, 1); np.maximum(best, r_ + e_ * t - np.linalg.norm(p - t[..., None] * d_.astype(np.float32), axis=-1), out=best)
        acc += np.exp(np.clip(best, -60, 60) / k * 2.2)
    F = (np.log(np.maximum(acc, 1e-20)) * k / 2.2); nx, ny, nz = F.shape; L_ = F.ravel().tolist(); x0, y0, z0 = (float(a[0]) for a in ax); sy, sx = nz, ny * nz
    def f(x, y, z):
        u, v, w = (x - x0) / h, (y - y0) / h, (z - z0) / h; i, j, l = min(max(int(u), 0), nx - 2), min(max(int(v), 0), ny - 2), min(max(int(w), 0), nz - 2); u -= i; v -= j; w -= l; o = i * sx + j * sy + l; m = 1 - w
        a = (L_[o] * m + L_[o + 1] * w) * (1 - v) + (L_[o + sy] * m + L_[o + sy + 1] * w) * v; o += sx; return a * (1 - u) + ((L_[o] * m + L_[o + 1] * w) * (1 - v) + (L_[o + sy] * m + L_[o + sy + 1] * w) * v) * u
    return Manifold.level_set(f, [*map(float, lo), *map(float, hi)], edge)
def folds(ri, conv, pitch, height, t=0.7, n=48):
    """Like common.bellows but with fewer points: round folds, wall t, z from 0 to conv*pitch."""
    f = np.array([0, .15, .235, .265, .35, .5, .65, .735, .765, .85]); z = np.r_[(np.arange(conv)[:, None] + f[None]).ravel(), conv] * pitch; w = np.tile([0, .07, .3, .7, .93, 1, .93, .7, .3, .07], conv).tolist() + [0]; r = ri + np.array(w) * height
    # true wall thickness everywhere: the inside outline grown by t with sharp corners, less the inside itself, cut flat at both ends
    L = float(z[-1]); C = CrossSection.non_zero([np.array([(ri * .5, -3), (ri, -3), *zip(r, z), (ri, L + 3), (ri * .5, L + 3)])]); W = (C.offset(t, JoinType.Miter, 3.0) - C) ^ CrossSection.square((60, L)).translate((ri - .01, 0)); return Manifold.revolve(W, n)
def trim(m, p, d): d = unit(d); return m.trim_by_plane(tuple(-d), float(-(d @ p)))   # keep the side behind p
def P1(id, plain, fn, mat, m, ex=(0, 0, 0), t=(), heat=None): return Part("ln_" + id, plain, G, fn, mat, m, tuple(map(float, ex)), list(t), heat)

# ------------------------------------------------------------------ centre lines (all numbers in mm in the engine frame)
Z3 = V(0, 0, 1)
def curve(pts, t0, t1, n=500): return spline(np.array(pts, float), n, unit(t0), unit(t1))
XO_Y, XO_Z = 199.0, 175.0            # crossover bellows sits here, at the back, axis along X
LIP = 7.0                             # length of one half of a clamp joint
def bsp(ctrl, deg=4, n=600):
    from scipy.interpolate import BSpline
    P = np.asarray(ctrl, float); m = len(P); kn = np.r_[[0] * (deg + 1), np.linspace(0, 1, m - deg + 1)[1:-1], [1] * (deg + 1)]; return BSpline(kn, P, deg)(np.linspace(0, 1, n))
CTRL = {"ob": [[170.0,-132.0,221.9],[170.1,-132.1,217.6],[169.7,-132.0,208.4],[166.2,-138.2,196.2],[153.2,-146.5,186.2],[135.6,-149.2,181.5],[122.2,-145.1,182.2],[116.0,-138.2,181.9],[113.2,-134.9,182.0]],
 "fo": [[-171.5,-134.0,190.0],[-172.4,-134.9,180.9],[-174.7,-130.8,164.7],[-168.7,-115.8,150.2],[-138.8,-118.7,121.2],[-127.2,-161.0,101.9],[-162.9,-177.9,71.5],[-153.0,-153.0,18.0],[-127.7,-127.7,18.0]],
 "ro": [[-118.1,140.8,64.0],[-143.4,171.0,64.0],[-137.9,191.3,130.4],[-115.4,143.6,146.1],[-121.1,154.6,142.3],[-112.5,137.5,148.1],[-119.0,118.7,153.9],[-124.3,108.9,173.7],[-124.0,109.7,187.0]],
 "ft": [[-153.0,124.0,224.0],[-156.3,124.4,225.2],[-163.1,124.7,227.8],[-173.1,124.1,231.8],[-185.7,119.5,237.6],[-195.6,109.9,242.9],[-199.2,99.6,245.4],[-200.0,92.5,246.0],[-200.0,88.9,246.0]],
 "xa": [[-166.0,0.0,183.1],[-166.0,0.0,123.1],[-262.2,62.4,124.2],[-105.0,173.0,190.9],[-138.8,148.5,175.0],[-95.7,179.9,195.2],[-57.1,199.4,178.8],[-34.8,199.0,175.0],[-25.0,199.0,175.0]],
 "xb": [[25.0,199.0,175.0],[38.7,199.0,175.0],[58.8,188.8,176.9],[69.8,174.0,168.6],[88.4,131.1,187.4],[133.6,138.2,210.1],[95.2,133.4,190.5],[200.0,141.2,246.0],[200.0,88.9,246.0]],
 "ba": [[-124.0,143.0,236.0],[-120.8,151.1,238.8],[-110.0,166.8,244.6],[-81.6,180.9,249.5],[-46.4,182.8,238.4],[-23.3,175.0,235.7],[16.0,176.3,236.3],[2.7,176.0,236.0],[41.4,176.0,236.0]],
 "bb": [[126.6,176.0,236.0],[150.9,176.0,236.0],[166.4,156.8,195.8],[136.9,167.3,172.5],[147.0,164.1,180.3],[127.3,170.9,165.3],[122.3,200.8,162.1],[104.9,197.3,118.0],[91.8,172.7,118.0]],
 "d3": [[-132.6,-71.6,207.9],[-134.8,-64.9,207.2],[-142.4,-53.1,202.2],[-160.8,-46.7,187.8],[-184.2,-58.4,175.2],[-191.9,-69.1,156.1],[-195.1,-69.7,142.2],[-195.1,-69.7,135.0]],
 "d4": [[-205.9,-19.7,157.4],[-210.5,-23.1,158.3],[-214.1,-31.8,158.0],[-214.0,-38.3,153.6],[-210.3,-46.3,152.1],[-204.2,-49.8,148.7],[-201.5,-53.9,140.8],[-201.5,-53.9,135.0]],
 "o1": [[188.7,-110.0,185.5],[191.8,-106.2,182.7],[192.1,-100.2,176.3],[190.1,-99.2,169.6],[184.9,-96.4,165.1],[181.7,-97.2,163.5],[177.5,-96.8,156.5],[177.5,-96.8,151.0]],
 "o2": [[139.0,-110.9,203.8],[133.2,-106.0,203.8],[126.6,-95.8,195.0],[134.5,-91.3,176.3],[155.7,-93.3,174.0],[161.1,-105.1,173.0],[168.8,-111.3,160.3],[168.8,-111.3,151.0]],
 "tp": [[-178.3,137.6,281.7],[-176.3,142.7,292.7],[-174.6,141.8,318.0],[-197.0,123.2,348.2],[-216.4,80.1,355.4],[-213.3,48.9,380.7],[-218.0,42.0,403.9],[-218.0,42.0,416.0]],
 "d1": [[-169.3,-141.6,76.9],[-175.8,-132.5,78.6],[-187.4,-119.9,79.1],[-212.3,-100.1,89.8],[-218.2,-68.2,135.2],[-199.3,-91.0,160.3],[-182.4,-101.2,146.2],[-182.4,-101.2,135.0]],
 "s1": [[-112.3,194.2,74.5],[-102.6,203.2,71.3],[-75.1,203.5,64.6],[-57.8,168.0,71.4],[-91.1,144.6,88.5],[-61.3,157.4,172.6],[-48.6,196.2,151.8],[-48.6,196.2,138.0]],
 "s2": [[-109.3,185.7,147.1],[-110.5,189.7,135.6],[-103.3,180.8,117.0],[-64.1,188.7,113.3],[-70.2,231.6,119.4],[-42.3,223.8,164.7],[-31.9,199.6,149.5],[-31.9,199.6,138.0]]}      # smoothed centre lines: control points found by a small search for the gentlest bends that keep clear of everything
def ctl(key, p0, d0, p1, d1):
    """Stored control points, with the two ends put exactly on the joints and square to them."""
    q = [V(*x) for x in CTRL[key]]; return bsp([p0, p0 + unit(d0) * np.linalg.norm(q[1] - q[0]), *q[2:-2], p1 - unit(d1) * np.linalg.norm(q[-1] - q[-2]), p1])
def routes():
    R = {}
    def port_run(key, plain, p0, p1, C, fn, ex, **k):
        a, d0 = start(p0); b, d1 = start(p1); r = R[key] = Run(key, plain, ctl(key, a + 4 * d0, d0, b + 4 * d1, -d1) if key in CTRL else C(a + 4 * d0, d0, b + 4 * d1, -d1), PORTS[p0]["bore"], ex=ex, d0=d0, d1=-d1, fluid=PORTS[p0]["fluid"], **k); r.fn = fn; return r
    port_run("fa", "Methane pump to main valve line", "FP_OUT", "MFV_IN", bez, "Carries cold high-pressure methane from its pump to the main methane valve.", (-50, -90, 30))
    port_run("oa", "Oxygen pump to main valve line", "OP_OUT", "MOV_IN", bez, "Carries cold high-pressure oxygen from its pump to the main oxygen valve.", (50, -90, 30))
    port_run("ob", "Oxygen valve to injector line", "MOV_OUT", "INJ_OX_IN", lambda a, d, b, e: bez(a, d, b, e, (44, 62)), "Carries cold oxygen from the main valve to the ring manifold over the injector.", (70, -100, -20))
    # methane feed after the valve: branch body, then one line down to the outer wall and one in to the plug
    a, d = start("MFV_OUT"); TA, TB = V(-171.5, -134, 190), V(-144, -113.5, 203); DA, DB = unit((-.10, -.10, -1)), unit((.76, .60, .24)); R["tee"] = (a, d, TA, DA, TB, DB)
    b, e = start("J_O_IN"); C = curve([TA, pol(207, 220, 160), pol(182.5, 225, 122), pol(177.5, 229.5, 88), pol(190, 229.5, 54), b + 4 * e], DA, -e)
    r = R["fo"] = Run("fo", "Outer wall methane feed line", ctl("fo", TA, DA, b + 4 * e, -e) if "fo" in CTRL else C, 16, stub=(0, 4), ex=(-110, -110, -30), d0=DA, d1=-e); r.fn = "Brings cold methane down to the ring manifold that feeds the cooled outer wall."
    b, e = start("J_I_IN"); jp, jd = pol(42, 232, 220.5), -radial(232); R["vf"] = (jp, jd)      # clamp joint inside the thrust cone; flow runs inwards
    C = curve([TB, pol(134, 224, 220), pol(100, 230, 226), pol(70, 232, 223), jp - jd * LIP], DB, jd)
    r = R["fi"] = Run("fi", "Plug methane feed line", ctl("fi", TB, DB, jp - jd * LIP, jd) if "fi" in CTRL else C, 16, stub=(0, 0), ex=(-60, -60, 60), d0=DB, d1=jd); r.fn = "Brings cold methane over the oxygen ring manifold and through the thrust cone towards the plug."
    r = R["fj"] = Run("fj", "Plug feed elbow", bez(jp + jd * (LIP + 3), jd, b + 3 * e, -e), 16, stub=(3, 3), ex=(0, 0, 45), d0=jd, d1=-e); r.fn = "Turns the cold methane down into the plug; it goes in together with the plug, from below."
    # warm methane coming back: riser, plug return, Y body, turbine inlet
    Y1, YD1 = pol(165.5, 138.5, 187), unit((.02, .06, 1)); Y2, YD2 = V(-98, 88, 217), unit((-.74, .67, .04)); Y3, YD3 = V(-153, 124, 224), unit((-.93, .10, .34)); Y4, YD4 = V(-124, 143, 236), unit((.35, .88, .30)); R["y"] = (Y1, YD1, Y2, YD2, Y3, YD3, Y4, YD4)
    a, d = start("J_O_OUT"); C = curve([a + 4 * d, pol(207.5, 130.7, 88), pol(193, 133, 122), pol(170, 136.8, 156), Y1], d, YD1)
    r = R["ro"] = Run("ro", "Outer wall warm methane riser", ctl("ro", a + 4 * d, d, Y1, YD1) if "ro" in CTRL else C, 22, stub=(4, 0), ex=(-110, 120, -20), d0=d, d1=YD1); r.fn = "Takes methane that has been warmed by the outer wall up towards the methane turbine."
    a, d = start("J_I_OUT"); jp, jd = V(-6, 41.5, 219.0), radial(172); R["vr"] = (jp, jd)
    C = curve([jp + jd * LIP, V(-45, 53, 220), Y2], jd, YD2)
    r = R["ri"] = Run("ri", "Plug warm methane return line", ctl("ri", jp + jd * LIP, jd, Y2, YD2) if "ri" in CTRL else C, 22, stub=(0, 0), ex=(-60, 60, 60), d0=jd, d1=YD2); r.fn = "Takes methane that has been warmed by the plug out through the thrust cone towards the methane turbine."
    r = R["rj"] = Run("rj", "Plug return elbow", bez(a + 3 * d, d, jp - jd * (LIP + 3), jd), 22, stub=(3, 3), ex=(0, 0, 45), d0=d, d1=jd); r.fn = "Turns the warm methane from the plug sideways; it goes in together with the plug, from below."
    b, e = start("FT_IN"); r = R["ft"] = Run("ft", "Methane turbine inlet line", ctl("ft", Y3, YD3, b + 4 * e, -e) if "ft" in CTRL else bez(Y3, YD3, b + 4 * e, -e), 30, stub=(0, 4), ex=(-110, 90, 20), d0=YD3, d1=-e); r.fn = "Feeds the joined warm methane into the turbine that drives the methane pump."
    # turbine crossover in two halves with a bellows between
    a, d = start("FT_OUT"); xa, xb = V(-25, XO_Y, XO_Z), V(25, XO_Y, XO_Z)
    C = curve([a + 4 * d, V(-177, 28, 153.5), pol(193, 158, 158), pol(203, 136, 169), pol(203.5, 112, 175), xa], d, (1, 0, 0))
    r = R["xa"] = Run("xa", "Turbine crossover duct, first half", ctl("xa", a + 4 * d, d, xa, (1, 0, 0)) if "xa" in CTRL else C, 34, stub=(4, 0), ex=(-60, 170, -20), d0=d, d1=(1, 0, 0)); r.fn = "Carries the warm methane that leaves the methane turbine round the back of the engine."
    b, e = start("OT_IN"); C = curve([xb, pol(193, 66, 171), pol(191, 55, 179), pol(204, 41.5, 208), V(187, 113, 236), b + 4 * e], (1, 0, 0), -e)
    r = R["xb"] = Run("xb", "Turbine crossover duct, second half", ctl("xb", xb, (1, 0, 0), b + 4 * e, -e) if "xb" in CTRL else C, 34, stub=(0, 4), ex=(60, 170, -20), d0=(1, 0, 0), d1=-e); r.fn = "Leads the warm methane up into the turbine that drives the oxygen pump."
    # bypass round both turbines
    b, e = start("TBV_IN"); C = curve([Y4, pol(187, 117, 243), pol(189, 97, 234), b + 4 * e], YD4, -e)
    r = R["ba"] = Run("ba", "Turbine bypass supply line", ctl("ba", Y4, YD4, b + 4 * e, -e) if "ba" in CTRL else C, 16, stub=(0, 4), ex=(0, 190, 50), d0=YD4, d1=-e); r.fn = "Leads a little warm methane to the bypass valve that trims the turbine power."
    a, d = start("TBV_OUT"); b, e = start("INJ_F_BYP"); C = curve([a + 4 * d, V(140, 174, 218), pol(221.5, 55.5, 188), pol(222, 59, 152), b + 4 * e], d, -e)
    r = R["bb"] = Run("bb", "Turbine bypass return line", ctl("bb", a + 4 * d, d, b + 4 * e, -e) if "bb" in CTRL else C, 16, stub=(4, 4), ex=(80, 190, 10), d0=d, d1=-e); r.fn = "Returns the bypass methane to the warm ring manifold of the injector."
    return R

# ------------------------------------------------------------------ inlet lines with a gimballing bellows
def inlet(key, plain, port_top, port_pump, cold):
    """z=0 is the weld on the pump-side flange neck, H the weld on the tank-side neck."""
    x = PORTS[port_pump]["pos"][0]; z0 = start(port_pump)[0][2]; H = PORTS[port_top]["pos"][2] - 12.9 - z0; at = lambda m: m.translate((x, 0, z0)); at_ = np.eye(4); at_[:3, 3] = (x, 0, z0 + 14.0);  a0 = np.eye(4); a0[:3, 3] = (x, 0, z0); e = (0, 0, 130); lox = key == "io"; up = (0, 0, 150)
    ro, ri = 24.4, 22.0; zb0, zb1 = 14.0, H - 14.0; conv = 7; pit = (zb1 - zb0) / conv; ZM = H / 2; fl = "oxygen" if lox else "methane"; mt = N718
    def lug(sgn, ax, lo, hi, w=20):       # flat arm rising beside the cross ring, rounded round its pin
        n = 24; a = np.linspace(0, math.pi, n); top = hi > lo; r = w / 2; pr = [(r * math.cos(t), ZM + (r * math.sin(t) if top else -r * math.sin(t))) for t in a] + [(-r - 1.7, lo), (r + 1.7, lo)]
        m = CrossSection.non_zero([np.asarray(pr if top else pr[::-1], float)]).extrude(6).rotate((90, 0, 90)); m = m.translate((45, 0, 0)); return m.rotate((0, 0, 180 * (sgn < 0) + 90 * ax))
    def pin_at(k): return place_matrix((0, 0, ZM), radial(90 * k), 0, (0, 0, 1))
    pin_hole = lambda k: put(cyl(4, 36, 60), (0, 0, ZM), radial(90 * k), 0, (0, 0, 1)); lock_hole = lambda k: put(cyl(1.5, 45.6, 60), V(0, 0, ZM - 8.1 if k % 2 == 0 else ZM + 8.1), radial(90 * k), 15.0 * k, (0, 0, 1))
    def bar(z0_, z1_, ax):
        b = Manifold.hull(union([box(102, 24, z1_ - z0_, 1.0, (0, 0, (z0_ + z1_) / 2)), cyl(30, z0_, z1_)])); return b.rotate((0, 0, 90 * ax))
    low = union([rev([(0, 0), (ro, 0), (ro, 2.5), (27.5, 5), (27.5, zb0 - .6), (26.9, zb0), (0, zb0)], nseg(ro)), bar(5, 11.5, 0), lug(1, 0, 6, 60), lug(-1, 0, 6, 60)])
    low = cut(low, [cyl(ri, -1, zb0 + 1), cyl(23.4, 4, zb0 + 1), pin_hole(0), pin_hole(2), lock_hole(0), lock_hole(2)] + [cyl(3.2, 0, 14, n=24).translate((sx * 36.5, 0, 0)) for sx in (1, -1)])
    low = cut(low, [put(cyl(2.0, -20, 5, n=24), (-54, y, z - 436.9 + (436.9 - z0)), (-1, 0, 0)) for y, z in ((-5, 449.5), (5.5, 458))])      # two threaded holes for the tank pressure line bracket
    top = union([rev([(0, H), (ro, H), (ro, H - 2.5), (27.5, H - 5), (27.5, zb1 + .6), (26.9, zb1), (0, zb1)][::-1], nseg(ro)), bar(H - 11.5, H - 5, 1), lug(1, 1, H - 6, 0), lug(-1, 1, H - 6, 0)])
    top = cut(top, [cyl(ri, zb1 - 1, H + 1), pin_hole(1), pin_hole(3), lock_hole(1), lock_hole(3)] + [cyl(3.2, H - 14, H, n=24).translate((0, sy * 36.5, 0)) for sy in (1, -1)])
    top = union([top, cyl(23.2, zb0 + 4, zb1 + 2) - cyl(ri, zb0 + 3, zb1 + 3)])
    cr = rev([(38, ZM - 6), (39, ZM - 7), (43, ZM - 7), (44, ZM - 6), (44, ZM + 6), (43, ZM + 7), (39, ZM + 7), (38, ZM + 6)], 96)
    cr = cut(union([cr] + [put(ccyl(9.5, 38.5, 45, .5), (0, 0, ZM), radial(90 * k), 0, (0, 0, 1)) for k in range(4)]), [cyl(38, 0, H, n=96)] + [pin_hole(k) for k in range(4)] + [put(cyl(3.4, 30, 50, n=16), (0, 0, ZM), radial(a)) for a in (30, 45, 60, 120, 135, 150, 210, 225, 240, 300, 315, 330)])
    P = [P1(f"{key}_low_yoke", f"{plain} lower swivel yoke", "Forked collar on the pump side that carries one pair of swivel pins.", mt, inst("low_yoke", lambda: low, a0), e, ["ln_j_op_in_flange" if lox else "ln_j_fp_in_flange"]),
         P1(f"{key}_top_yoke", f"{plain} upper swivel yoke", "Forked collar on the tank side, with a smooth inner sleeve that shields the bellows from the flow.", mt, inst("top_yoke", lambda: top, a0), up),
         P1(f"{key}_bellows", f"{plain} bellows", "Folded metal tube that lets the engine swivel while the line stays sealed.", N718, inst("inlet_bellows", lambda: folds(24.4, conv, pit, 5.2, .75), at_), (0, 0, 140), [f"ln_{key}_low_yoke", f"ln_{key}_top_yoke"]),
         P1(f"{key}_cross_ring", f"{plain} swivel ring", "Joins the two yokes through four pins, so the line can tilt both ways but cannot stretch under pressure.", "Titanium 6Al-4V", inst("cross_ring", lambda: cr, a0), (0, 0, 140))]
    for k in range(4):
        d = radial(90 * k); g = lambda: union([cyl(4, 38.5, 51), rev([(0, 51), (6.5, 51), (6.5, 52.8), (4.9, 52.8), (4.9, 54.1), (4.5, 54.5), (0, 54.5)], 40)]) - cyl(1.6, 47, 60, n=20); M = pin_at(k); M = np.eye(4); M[:3] = place_matrix((x, 0, z0 + ZM), d, 0, (0, 0, 1))[:3]
        P.append(P1(f"{key}_pin{k+1}", f"{plain} swivel pin {k+1}", "One of the four pins the line swivels on.", A286, inst("gpin", g, M), V(*up) + d * 30, [f"ln_{key}_cross_ring"]))
        sz = -8.1 if k % 2 == 0 else 8.1; q = V(x, 0, z0 + ZM + sz) + d * 52.8
        P.append(P1(f"{key}_pinlock{k+1}", f"{plain} pin lock screw {k+1}", "Its head hooks over the rim of the swivel pin so the pin cannot work its way out.", A286, inst("pinlock", lambda: bolt(3, 6.4, "hex"), place_matrix(q, d, 15.0 * k, (0, 0, 1))), V(*up) + d * 48, [f"ln_{key}_pin{k+1}", f"ln_{key}_{'low' if k % 2 == 0 else 'top'}_yoke"]))
    # flow straightener: a ring with crossing blades in the pump-side collar
    pr = [box(43.4, .8, 17, 0, (0, 0, 4.5)).rotate((0, 0, 45 * k + 22.5)) for k in range(4)]; core = union(pr + [ccyl(3.2, -6, 15, 1.4)]) ^ cyl(21.8, -10, 30)
    st = union([ring(22.0, 23.4, 4, zb0), core] + [box(3, .8, 9, 0, (21.7, 0, 9)).rotate((0, 0, 45 * k + 22.5)) for k in range(8)]) ^ cyl(23.4, -20, 40)
    P.append(P1(f"{key}_straightener", f"{plain} flow straightener", "Eight blades that take the swirl out of the flow just before the pump.", "Nickel-copper alloy K-500" if lox else N718, at(st), (0, 0, 118), [f"ln_{key}_low_yoke"]))
    P.append(P1(f"{key}_tank_flange", f"{plain} tank-side flange", "Where the vehicle's tank line will bolt on.", N718, inst("tank_flange", lambda: flange(44, 6.0), _pm(PORTS[port_top])), (0, 0, 165), []))
    for i, z in ((1, 0), (2, H)): P.append(P1(f"{key}_weld{i}", f"{plain}, weld {i}", "Joins two pieces of the line for good, without a gap for leaks.", N718, inst("bead24.40", lambda: weld_bead(24.4), place_matrix((x, 0, z0 + z))), e if i == 1 else up))
    # soft jacket or foil over the bellows, inside the swivel ring
    a, b = 11.5, H - 11.5; t = 3.6 if cold else 1.5; q = np.linspace(a, b, 16); f = np.abs(np.sin((q - a) / (b - a) * 3 * math.pi)) ** .6; r = 32.0 + t * (.62 + .38 * f); r[[0, -1]] = 32 + t * .5; n = 60 if cold else 72; Ro = np.repeat(r[:, None], n, 1)
    Ro = Ro + (_rng.uniform(-.25, .25, Ro.shape) if not cold else .12 * np.cos(np.arange(n) * 2 * np.pi / n * 9)[None]) * np.clip(f * 2, 0, 1)[:, None]; m = len(q); C = np.c_[np.zeros(m), np.zeros(m), q]; U = np.tile(V(1, 0, 0), (m, 1)); W = np.tile(V(0, 1, 0), (m, 1))
    P.append(P1(f"{key}_{'jacket' if cold else 'foil'}", f"{plain} {'insulating jacket' if cold else 'foil wrap'}", "Soft white sleeve that keeps the oxygen cold and frost off the bellows." if cold else "Thin shiny sleeve that keeps warmth away from the cold methane.", BLK if cold else FOIL, at(skin(C, U, W, Ro, np.full(Ro.shape, 32.0))), (0, 0, 140), [f"ln_{key}_low_yoke", f"ln_{key}_top_yoke"]))
    for i, j in enumerate((5, 10)):
        zc = q[j]; w = 1.6; z_ = np.array([zc - w, zc, zc + w]); R3 = np.stack([[np.interp(zz, q, Ro[:, k]) for k in range(n)] for zz in z_]); C3 = np.c_[0 * z_, 0 * z_, z_]
        P.append(P1(f"{key}_band{i+1}", f"{plain} sleeve band {i+1}", "Steel strap that holds the sleeve in place.", ST, at(skin(C3, U[:3], W[:3], R3 + .5, R3)), (0, 0, 140), [f"ln_{key}_{'jacket' if cold else 'foil'}"]))
    (PROBES["lox"] if lox else PROBES["fuel"])[f"{fl} inlet line, past the flow sleeve"] = (x + 12, 0, z0 + H * .6)
    return P

# ------------------------------------------------------------------ straight bellows pieces in the warm lines
def spool(key, plain, M, L, ro, ri, rb, conv, h, neck, ex, sleeve=None, ears=(), ear_r=0, Rw=None):
    """Bellows piece from local z=0 to L: two collars, folded tube, inner flow sleeve, optional braid cover and tie rods."""
    k = nseg(ro); c0 = neck; Rw = Rw or rb + 4.5; za, zb = c0, L - c0; tl = lambda m: m.transform(M[:3]); d = M[:3, 2]; P = []
    base = [(ri - 2, 0), (ro, 0), (ro, 1.4), (Rw - .5, 3.0), (Rw, 3.5), (Rw, za - .5), (Rw - .5, za), (ri - 2, za)]
    a = rev(base, nseg(Rw)); b = rev([(r, L - z) for r, z in base][::-1], nseg(Rw)); eh = []
    for t in ears:
        q = polar(ear_r, t); lob = Manifold.hull(union([cyl(6.0, za - 4.5, za).translate(tuple(q)), cyl(9, za - 4.5, za).translate(tuple(polar(Rw - 9, t)))])); a = union([a, lob]); b = union([b, lob.mirror((0, 0, 1)).translate((0, 0, L))]); eh.append(cyl(2.7, -5, L + 5, n=24).translate(tuple(q)))
    lin = rev([(ri, za - 1), (ri + 1.0, za - 1), (ri + 1.0, zb - 2.6), (ri, zb - 2.6)], nseg(ri + 1)); a = union([cut(a, [cyl(ri, -1, L + 1)] + eh), lin - cyl(ri, 0, L)]); b = cut(b, [cyl(ri, -1, L + 1)] + eh)
    P += [P1(f"{key}_collar1", f"{plain} first collar", "End ring of the bellows, with a smooth inner sleeve that shields the folds from the flow.", N718, tl(a), ex), P1(f"{key}_collar2", f"{plain} second collar", "End ring of the bellows.", N718, tl(b), ex),
          P1(f"{key}_bellows", f"{plain} bellows", "Folded metal tube that takes up heat growth, so the duct never pushes on the turbines.", N718, tl(folds(rb, conv, (zb - za) / conv, h).translate((0, 0, za))), ex, [f"ln_{key}_collar1", f"ln_{key}_collar2"])]
    if sleeve:
        r = sleeve; n = nseg(r); m = 11; z = np.linspace(za, zb, m); th = np.arange(n) * 2 * np.pi / n; R = r + 1.1 + .22 * np.cos(th * 24 + z[:, None] * 1.9) * np.cos(th * 24 - z[:, None] * 1.9); C = np.c_[0 * z, 0 * z, z]
        P.append(P1(f"{key}_braid", f"{plain} braided cover", "Woven steel sleeve that keeps the bellows from bulging and guards its thin folds.", "Braided stainless sleeve", tl(skin(C, np.tile(V(1, 0, 0), (m, 1)), np.tile(V(0, 1, 0), (m, 1)), R, np.full(R.shape, r))), V(*ex) * 1.3, [f"ln_{key}_collar1", f"ln_{key}_collar2"]))
    for i, t in enumerate(ears):
        q = polar(ear_r, t); u = M[:3, :3] @ radial(t); rod = lambda: ccyl(2.5, za - 12, zb + 12, .4); Mq = M @ place_matrix(q); pid = f"ln_{key}_rod{i+1}"
        P.append(P1(f"{key}_rod{i+1}", f"{plain} tie rod {i+1}", "Stops the bellows from being blown long by the pressure inside.", A286, inst(f"rod{key}", rod, Mq), V(*ex) + u * 25))
        for j, (zz, s) in enumerate(((za - 4.5, -1), (za, 1), (zb, -1), (zb + 4.5, 1))):
            P.append(P1(f"{key}_rod{i+1}_nut{j+1}", f"{plain} tie rod {i+1} nut {j+1}", "Sets the length of the tie rod.", A286, inst("nut5", lambda: nut(5), Mq @ place_matrix((0, 0, zz), (0, 0, -s), _spin())), V(*ex) + u * 25 + d * s * 10, [pid]))
    return P

# ------------------------------------------------------------------ small tubes
def small(key, plain, fn, pts, d0, d1, od=6.0, ex=(0, 0, 0), fluid="fuel", smooth=True, fits=(True, True), stub=(17, 17), soft=.45):
    """Thin tube with a screwed fitting at each end."""
    p0, p1 = V(*pts[0]) + unit(d0) * stub[0], V(*pts[-1]) - unit(d1) * stub[1]; mid = [V(*p) for p in pts[1:-1]]
    if key in CTRL: C = ctl(key, p0, d0, p1, d1)
    elif not mid: C = bez(p0, d0, p1, d1)
    else:       # B-spline pulled towards the way points: rounder than a curve forced through them
        a, b = np.linalg.norm(mid[0] - p0) * soft, np.linalg.norm(p1 - mid[-1]) * soft; C = bsp([p0, p0 + unit(d0) * a, *mid, p1 - unit(d1) * b, p1], deg=min(4, len(mid) + 3))
    r = Run(key, plain, C, od - 1.7, wall=.85, stub=stub, ex=ex, d0=d0, d1=d1, step=11.0, fluid=fluid); r.fn = fn; r.nobead = (0, 1); r.od = od
    def go():
        for i, (x, f) in enumerate(((0, False), (r.L, True))):
            if fits[i]: r.add(Part(f"ln_{key}_fitting{i+1}", f"{plain}, fitting {i+1}", G, "Screwed connection that holds the end of the tube tight on its seat.", ST, inst(f"fit{od}", lambda: tube_fitting(od), r.M(x, None, f)), tuple(V(*ex) * 1.1), [f"ln_{key}_pipe"]))
    r.jobs.append(go); return r

def vband(key, plain, p, d, bore, ears, ex):
    """Slim pipe joint for places a bolted flange cannot pass: two tapered lips, a flush seal ring and a two-part clamp whose groove wedges them together."""
    ri = bore / 2; ro = ri + flange_size(bore)["wall"]; Rl = ro + 5.5; n = nseg(Rl); M = place_matrix(p, d, 0, ears); tl = lambda m: m.transform(M[:3]); ex = V(*ex); P = []
    lip = rev([(0, 0), (Rl - .3, 0), (Rl, .3), (Rl, 1.5), (ro + 1.0, 3.4), (ro, 4.4), (ro, LIP), (0, LIP)], n) - cyl(ri, -1, LIP + 1); a = lip.mirror((0, 0, 1)); g0, g1 = ri + 1.8, ri + 3.8; a = a - ring(g0, g1, -1.2, 1)
    P += [P1(f"{key}_lip1", f"{plain} first lip", "Tapered pipe end that the clamp pulls against its partner; it carries the seal ring.", N718, tl(a), ex), P1(f"{key}_lip2", f"{plain} second lip", "Tapered pipe end that the clamp pulls against its partner.", N718, tl(lip), ex, [f"ln_{key}_lip1"]),
          P1(f"{key}_seal", f"{plain} seal ring", "Soft-plated metal ring, squeezed in its groove so nothing leaks from the joint.", "Silver-plated nickel alloy", tl(ring(g0, g1, -1.2, 0)), ex, [f"ln_{key}_lip1", f"ln_{key}_lip2"])]
    band = rev([(ro + 2, -5.5), (Rl + 2.1, -5.5), (Rl + 2.6, -5), (Rl + 2.6, 5), (Rl + 2.1, 5.5), (ro + 2, 5.5)], n); xe = Rl + 6.6
    body = cut(union([band] + [box(12, 9, 8, .8, (sx * (Rl + 6), 0, 0)) for sx in (1, -1)]), [lip, a, cyl(ro + 2, -9, 9)] + [cyl(2.15, -20, 20, n=20).rotate((90, 0, 0)).translate((sx * xe, 0, 0)) for sx in (1, -1)] + [ring(0.01, Rl + .0, -1.5, 1.5)]); e = 200
    for i, sy in enumerate((1, -1)): h = one(body ^ Manifold.cube((e, e, e)).translate((-e / 2, .6 if sy > 0 else -e - .6, -e / 2))); P.append(P1(f"{key}_clamp{i+1}", f"{plain} clamp half {i+1}", "Its tapered groove wedges the two pipe ends together when the bolts are drawn up.", N718, tl(h), ex + M[:3, 1] * sy * 14, [f"ln_{key}_lip1", f"ln_{key}_lip2"]))
    for i, sx in enumerate((1, -1)):
        P += [P1(f"{key}_bolt{i+1}", f"{plain} clamp bolt {i+1}", "Draws the two clamp halves together.", A286, inst("cbolt4", lambda: bolt(4, 13.2, "twelve"), M @ place_matrix((sx * xe, 4.5, 0), (0, 1, 0), _spin())), ex + M[:3, 1] * 34, [f"ln_{key}_clamp1"]), P1(f"{key}_nut{i+1}", f"{plain} clamp nut {i+1}", "Holds the clamp bolt.", A286, inst("nut4", lambda: nut(4), M @ place_matrix((sx * xe, -4.5, 0), (0, 1, 0), _spin())), ex - M[:3, 1] * 30, [f"ln_{key}_clamp2"])]
    return P
def cast(id, plain, fn, legs, ends, ex, probe=None, extra=(), cuts=(), k=7.0, edge=4.0):
    """Branched body: smooth outside from blend(), true round stubs at the ends, bores along the same curves. ends: [(run or (p, dir, ro), which end)]"""
    m = blend([(C, [r + g for r, g in zip(R, (-.15, .9, 1.3, .9, -.15))]) for C, R, B in legs], k, edge); add = list(extra)
    for q in ends:
        if q[1] == "port": p, d, ro = q[0]; m = trim(m, p + d * 2.0, -d); add.append(put(cyl(ro, 0, 5), p, d, 0, upref(d)))
        else: r = q[0]; c, T, _ = r.at(2.2 if q[1] == 0 else r.L - 2.2); m = trim(m, c, T if q[1] == 0 else -T); r.brk(4.0, r.L - 4.0); add.append(r.solid(0, 4) if q[1] == 0 else r.solid(r.L - 4, r.L))
    b = [sweep(resample(C, 13), np.interp(np.linspace(0, 1, 13), np.linspace(0, 1, len(B)), B), n=40, extend=(6, 6)) for C, R, B in legs]
    return one(cut(union([m.simplify(.16)] + add), b + list(cuts)))
def build():
    PROBES["fuel"].clear(); PROBES["lox"].clear(); BOSSES.clear(); RUNS.clear(); globals()["_rng"] = np.random.default_rng(7); P = []; R = routes()
    J = [("fp_in", "Methane inlet line joint", "FP_IN", (0, 0, 60)), ("op_in", "Oxygen inlet line joint", "OP_IN", (0, 0, 60)), ("fp_out", "Methane pump outlet joint", "FP_OUT", R["fa"].ex), ("op_out", "Oxygen pump outlet joint", "OP_OUT", R["oa"].ex),
         ("mfv_in", "Main methane valve inlet joint", "MFV_IN", R["fa"].ex), ("mov_in", "Main oxygen valve inlet joint", "MOV_IN", R["oa"].ex), ("mfv_out", "Main methane valve outlet joint", "MFV_OUT", (-110, -110, -10)), ("mov_out", "Main oxygen valve outlet joint", "MOV_OUT", R["ob"].ex),
         ("jo_in", "Outer wall feed joint", "J_O_IN", R["fo"].ex), ("ji_in", "Plug feed joint", "J_I_IN", (0, 0, 40)), ("jo_out", "Outer wall return joint", "J_O_OUT", R["ro"].ex), ("ji_out", "Plug return joint", "J_I_OUT", (0, 0, 40)),
         ("ft_in", "Methane turbine inlet joint", "FT_IN", R["ft"].ex), ("ft_out", "Methane turbine outlet joint", "FT_OUT", R["xa"].ex), ("ot_in", "Oxygen turbine inlet joint", "OT_IN", R["xb"].ex), ("ot_out", "Oxygen turbine outlet joint", "OT_OUT", (110, 0, -10)),
         ("inj_f", "Injector methane inlet joint", "INJ_F_IN", (110, 0, -30)), ("inj_byp", "Injector bypass joint", "INJ_F_BYP", R["bb"].ex), ("inj_ox", "Injector oxygen inlet joint", "INJ_OX_IN", R["ob"].ex), ("tbv_in", "Bypass valve inlet joint", "TBV_IN", R["ba"].ex), ("tbv_out", "Bypass valve outlet joint", "TBV_OUT", R["bb"].ex)]
    for a in J: P += joint(*a)
    P += inlet("if", "Methane inlet line", "F_TANK", "FP_IN", False) + inlet("io", "Oxygen inlet line", "OX_TANK", "OP_IN", True)
    # which pipe end belongs to a branched body
    fo, fi, ro, ri, ft, xa, xb, ba, bb, fa, oa, ob = (R[k] for k in ("fo", "fi", "ro", "ri", "ft", "xa", "xb", "ba", "bb", "fa", "oa", "ob"))
    for r, body in ((fo, "ln_tee"), (fi, "ln_tee"), (ft, "ln_y"), (ba, "ln_y")): r.split(4.0); r.skip = {0: body}; r.nobead = (0,)
    for r in (ro, ri): r.split(r.L - 4.0); r.skip = {1: "ln_y"}; r.nobead = (2,)
    for r in (xa, xb, ob): pass
    xa.split(xa.L * .33); xb.split(xb.L * .5)
    details(R)
    TUBES(R)
    # branched bodies
    a, d, TA, DA, TB, DB = R["tee"]
    ea, eb = fo.at(4)[0], fi.at(4)[0]
    P.append(P1("tee", "Methane feed branch", "Splits the cold methane in two: one part cools the outer wall, the other cools the plug.", N625,
        cast("tee", "", "", [(bez(a, d, ea, DA), (10.8, 11.5, 10.8, 10.2, 9.6), (11, 10.6, 9.5, 8.4, 8)), (bez(a, d, eb, DB), (10.8, 11.5, 11, 10.2, 9.6), (11, 10.6, 9.4, 8.4, 8))], [((a, d, 13.0), "port"), (fo, 0), (fi, 0)], ()), (-110, -110, -20), ["ln_j_mfv_out_flange"]))
    P.append(P1("tee_weld", "Methane feed branch, weld", "Joins the branch to the valve joint for good.", N718, inst("bead13.00", lambda: weld_bead(13.0), place_matrix(a, d, 0, upref(d))), (-110, -110, -20), ["ln_tee"]))
    Y1, YD1, Y2, YD2, Y3, YD3, Y4, YD4 = R["y"]; e1, e2, e3, e4 = ro.at(ro.L - 4)[0], ri.at(ri.L - 4)[0], ft.at(4)[0], ba.at(4)[0]
    P.append(P1("y", "Warm methane collector", "Joins the two warm methane streams on their way to the methane turbine and gives a little to the bypass.", N625,
        cast("y", "", "", [(bez(e1, YD1, e3, YD3), (13, 13.4, 14, 15, 15.0), (11, 11.4, 12.5, 14, 15)), (bez(e2, YD2, e3, YD3), (13, 13.4, 14, 15, 15.0), (11, 11.4, 12.5, 14, 15)), (bez(e4, -YD4, e3 - YD3 * 6, YD3), (9.6, 9.8, 10, 11, 11), (8, 8, 8, 8, 8))], [(ro, 1), (ri, 1), (ft, 0), (ba, 0)], ()), (-120, 110, 40)))
    for r in list(RUNS.values()): P += r.finish()
    for q in TUBES.late: P += q
    P += vband('vf', 'Plug feed clamp joint', *R['vf'], 16, np.cross(Z3, R['vf'][1]), (-30, -30, 50)) + vband('vr', 'Plug return clamp joint', *R['vr'], 22, np.cross(Z3, R['vr'][1]), (-30, 30, 50))
    # straight bellows pieces
    M = place_matrix((-25, XO_Y, XO_Z), (1, 0, 0), 0, (0, 0, 1)); P += spool("xw", "Crossover", M, 50.0, 19.4, 17.0, 20.6, 6, 5.0, 9.0, (0, 180, -20), ears=(0, 120, -120), ear_r=33.0, Rw=26.0)
    for i, (r, x) in enumerate(((xa, 0), (xb, 50))): pass
    M = place_matrix((166, 0, 187.1), (0, 0, -1), 0, (1, 0, 0)); P += spool("sw", "Injector feed", M, 34.2, 21.4, 19.0, 22.8, 4, 4.4, 6.2, (110, 0, -20), sleeve=28.2, Rw=29.4)
    for i, z in enumerate((187.1, 152.9)): P.append(P1(f"sw_weld{i+1}", f"Injector feed bellows, weld {i+1}", "Joins the bellows piece to its joint for good.", N718, inst("bead21.40", lambda: weld_bead(21.4), place_matrix((166, 0, z))), (110, 0, -20)))
    for r in R.values():
        if isinstance(r, Run): PROBES[r.fluid][r.plain.lower() + ", middle"] = tuple(np.round(r.at(r.L * .5)[0], 2))
    return P
# ------------------------------------------------------------------ service plates, ganged clamps, sensor places, wraps, ties, small tubes
def near(r, p): return float(r.S[np.argmin(np.linalg.norm(r.D - np.asarray(p, float), axis=1))])
def mutual(A, xa, B, n=30):
    for _ in range(n): xb = near(B, A.at(xa)[0]); xa = near(A, B.at(xb)[0])
    return xa, xb
SEAT = 9.0
def union_body(od):
    a = np.radians(np.arange(6) * 60); R = od * 1.3; q = od * .78
    m = union([prism(np.c_[R * np.cos(a), R * np.sin(a)], 0, 5) ^ rev([(0, 0), (R * .92, 0), (R * 1.0, .5), (R * 1.0, 4.4), (R * .9, 5), (0, 5)], 40), rev([(0, 4.9), (od * .95, 4.9), (od * 1.0, 5.4), (od * 1.0, SEAT - .4), (od * .94, SEAT), (0, SEAT)], 40), cyl(q, -15, .1, n=40)])
    return m - cyl((od - 1.7) / 2, -13, SEAT + 1, n=24) - cyl((od - 1.7) / 2, -16, -12, n=24)
def locknut(od):
    a = np.radians(np.arange(6) * 60); R = od * 1.25; return (prism(np.c_[R * np.cos(a), R * np.sin(a)], -7, -3) ^ rev([(0, -7), (R * .92, -7), (R, -6.4), (R, -3), (0, -3)], 40)) - cyl(od * .78, -8, -2, n=40)
def endcap(od):
    a = np.arange(24) * 2 * np.pi / 24; r = np.where(np.arange(24) % 2, od * 1.08, od * 1.0); q = od * 1.15
    return cut(union([prism(np.c_[r * np.cos(a), r * np.sin(a)], -17.4, -8.4), rev([(0, -18), (od * .8, -18), (od * .95, -17.3), (0, -17.3)], 40)]), [cyl(od * .78, -15, -8, n=40)])
class Plate:
    """Service plate: tubes come in from the back (along n), closed connectors look out along n."""
    def __init__(s, key, plain, c, n, row, od, count, pitch, side=1, words="Holds the connectors where ground hoses would be attached."):
        s.key, s.plain, s.c, s.n, s.od, s.count, s.pitch, s.words = key, plain, V(*c), unit(n), od, count, pitch, words; s.x = unit(V(*row) - s.n * (V(*row) @ s.n)); s.side = side; s.W = (count - 1) * pitch + od * 2.6 + 9; s.names = []
    def pt(s, i): return s.c + s.x * (i - (s.count - 1) / 2) * s.pitch
    def end(s, i): return s.pt(i) - s.n * SEAT, s.n
    def foot(s): return s.c + s.x * s.side * (s.W / 2 + 8)
    def arm(s, run, x, tag="arm", fnw="Carries the connector plate and grips the pipe through a soft lining."):
        f = s.foot(); c, T, _ = run.at(x); g = f - s.n * 8 - c; g = unit(g - T * (g @ T)); y = np.cross(s.n, s.x); Mf = place_matrix(f, -s.n, 0, s.x)
        def extra(M, R):
            a = put(box(8, 5, 2.4, .3), c + g * (run.ro + 2.4), g, 0, T); m1 = f - s.n * 6 - g * 0; b = box(14, 27, 5, .7, (0, 0, 2.5)).transform(Mf[:3]); k = box(12, 6.5, 3, .5, (0, 0, 4.5)).transform(Mf[:3]); return [Manifold.batch_hull([a, k]), b]
        def cuts(M, R):
            L = np.linalg.norm(f - c); mid = (c + g * (run.ro + 6) + f - s.n * 6) / 2; out = [cyl(2.15, -3, 30, n=20).transform((Mf @ place_matrix((0, yy, 0)))[:3]) for yy in (-8.7, 8.7)] + [cyl(4.4, 5, 10.5, n=24).transform((Mf @ place_matrix((0, yy, 0)))[:3]) for yy in (-8.7, 8.7)]
            if L > 45 and abs(unit(f - c) @ s.x) < .75: p0, p1 = c + g * (run.ro + 5), f - s.n * 7; out += [put(cyl(r_, -20, 20, n=20), p0 + (p1 - p0) * u_, np.cross(unit(p1 - p0), s.x)) for u_, r_ in ((.42, 1.9), (.58, 2.1), (.74, 2.3))]
            return out
        run.clamp(x, g, extra, 9.0, tag=f"{tag}_{s.key}", plain=f"{s.plain.lower()} arm", fn=fnw, cuts=cuts); s.armid = f"ln_{run.key}_{tag}_{s.key}"; s.ex = run.ex * 1.35
        for i, yy in enumerate((-8.7, 8.7)):
            s.names.append(P1(f"{s.key}_armbolt{i+1}", f"{s.plain} arm bolt {i+1}", "Fixes the connector plate to its arm.", A286, inst("cbolt4", lambda: bolt(4, 13.2, "twelve"), Mf @ place_matrix((0, yy, 5), (0, 0, 1), _spin())), s.ex - s.n * 12, [s.armid])); s.names.append(P1(f"{s.key}_armnut{i+1}", f"{s.plain} arm nut {i+1}", "Holds the arm bolt.", A286, inst("nut4", lambda: nut(4), Mf @ place_matrix((0, yy, -3), (0, 0, 1), _spin())), s.ex + s.n * 14, [f"ln_{s.key}_plate"]))
    def parts(s, words):
        M = place_matrix(s.c, -s.n, 0, s.x); h = s.W / 2; t = 3.0; o = s.side * np.array([1, 0]); w = 14; pts = np.array([(-h, -w), (h, -w), (h + 16, -14), (h + 16, 14), (h, w), (-h, w)], float); pts[:, 0] *= s.side; pts = pts if s.side > 0 else pts[::-1]
        m = rounded(pts, 3.5).extrude(t).translate((0, 0, -t)); d = [cyl(s.od * .78, -9, 9, n=40).translate(((i - (s.count - 1) / 2) * s.pitch, 0, 0)) for i in range(s.count)] + [cyl(2.15, -9, 9, n=20).translate((s.side * (h + 8), yy, 0)) for yy in (-8.7, 8.7)]
        P = [P1(f"{s.key}_plate", s.plain, s.words, AL, cut(m, d).transform(M[:3]), s.ex)]
        for i in range(s.count):
            q = M @ place_matrix(((i - (s.count - 1) / 2) * s.pitch, 0, 0)); od = s.od; k = lambda: q @ place_matrix((0, 0, 0), (0, 0, 1), _spin()); w = words[i]
            P += [P1(f"{s.key}_union{i+1}", f"{s.plain}, connector {i+1}", f"Carries the {w} through the plate.", ST, inst(f"union{od}", lambda: union_body(od), q), s.ex, [f"ln_{s.key}_plate"]), P1(f"{s.key}_locknut{i+1}", f"{s.plain}, lock nut {i+1}", "Clamps the connector to the plate.", ST, inst(f"lnut{od}", lambda: locknut(od), q), s.ex + s.n * 16, [f"ln_{s.key}_plate"]),
                  P1(f"{s.key}_cap{i+1}", f"{s.plain}, cap {i+1}", "Closes the connector while no hose is attached.", "Aluminium 6061, black anodised", inst(f"cap{od}", lambda: endcap(od), q), s.ex + s.n * 32, [f"ln_{s.key}_union{i+1}"])]
        return P + s.names
def gang(key, plain, T_, ex, post=None, w=8.0, up=None):
    """Two-part block holding parallel tubes [(run, arc length)]. post=(run, x): also stands on a band clamp round a bigger pipe."""
    c = np.mean([r.at(x)[0] for r, x in T_], 0); T = unit(np.sum([r.at(x)[1] * (1 if r.at(x)[1] @ T_[0][0].at(T_[0][1])[1] > 0 else -1) for r, x in T_], 0)); row = T_[-1][0].at(T_[-1][1])[0] - T_[0][0].at(T_[0][1])[0]; row = unit(row - T * (row @ T)); od = T_[0][0].od; X = [float((r.at(x)[0] - c) @ row) for r, x in T_]
    if post: g = c - post[0].at(post[1])[0]; Y = np.cross(T, row); row = row if Y @ g > 0 else -row; X = X if Y @ g > 0 else [-q for q in X]
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = row, np.cross(T, row), T, c; x0, x1 = min(X) - od / 2 - 6.2, max(X) + od / 2 + 6.2; h = od / 2 + 3; bx = (x0 + 2.9, x1 - 2.9)
    for r, x in T_: r.brk(x - w / 2 - 1, x + w / 2 + 1)
    out = []
    def go():
        full = box(x1 - x0, 2 * h, w, .9, ((x0 + x1) / 2, 0, 0)); tb = [r.solid(x - w / 2 - 1, x + w / 2 + 1).transform(np.linalg.inv(M)[:3]) for r, x in T_]; hl = [cyl(1.6, -30, 30, n=20).rotate((90, 0, 0)).translate((b, 0, 0)) for b in bx]; e = 200
        A = cut(full ^ Manifold.cube((e, e, e)).translate((-e / 2, 0, -e / 2)), tb + hl); B = cut(full ^ Manifold.cube((e, e, e)).translate((-e / 2, -e, -e / 2)), tb + hl); u = M[:3, 1]
        A, B = one(A).transform(M[:3]), one(B).transform(M[:3]); ids = [f"ln_{r.key}_pipe" for r, _ in T_]
        out.append(P1(f"{key}_top", f"{plain}, upper half", "Clamps the small tubes side by side so none of them can shake.", AL, A, V(*ex) + u * 16, ids[:1])); 
        if not post: out.append(P1(f"{key}_base", f"{plain}, lower half", "Lower half of the tube clamp.", AL, B, V(*ex) - u * 6, ids[:1] + [f"ln_{key}_top"]))
        for i, b in enumerate(bx):
            out.append(P1(f"{key}_bolt{i+1}", f"{plain}, bolt {i+1}", "Closes the tube clamp.", A286, inst(f"gb{od}_{bool(post)}", lambda: bolt(3, 2 * h + (3.4 if not post else -1.2), "socket"), M @ place_matrix((b, h, 0), (0, 1, 0), _spin())), V(*ex) + u * 34, [f"ln_{key}_top"]))
            if not post: out.append(P1(f"{key}_nut{i+1}", f"{plain}, nut {i+1}", "Holds the tube clamp bolt.", A286, inst("nut3", lambda: nut(3), M @ place_matrix((b, -h, 0), (0, 1, 0), _spin())), V(*ex) - u * 20, [f"ln_{key}_base"]))
        return B
    if post:
        r, x = post; g = c - r.at(x)[0]; Tr = r.at(x)[1]; g = unit(g - Tr * (g @ Tr)); hold = {}
        def extra(Mc, R): hold["B"] = go(); a = put(box(7, 7, 2, .3), r.at(x)[0] + g * (r.ro + 2.4), g, 0, Tr); b = box(min(16, x1 - x0), 1.6, w * .9, .3, ((x0 + x1) / 2, -h + 1.0, 0)).transform(M[:3]); return [hold["B"], Manifold.batch_hull([a, b])]
        def cuts(Mc, R): return [q.solid(xx - w / 2 - 1, xx + w / 2 + 1) for q, xx in T_]
        r.clamp(x, g, extra, 9.0, tag=f"gang_{key}", plain=f"{plain.lower()} foot", cuts=cuts, fn="Grips the big pipe and carries the clamp for the small tubes.")
    else: T_[0][0].jobs.append(go)
    return out
def details(R):
    fo, fi, ro, ri, ft, xa, xb, ba, bb, fa, oa, ob = (R[k] for k in ("fo", "fi", "ro", "ri", "ft", "xa", "xb", "ba", "bb", "fa", "oa", "ob"))
    ob.wrap(51, ob.L - 13, 5.0, gap=24.0)
    fo.wrap(near(fo, pol(190, 222, 150)) - 6, near(fo, pol(182, 226, 128)), 4.6, gap=30.0)
    xa.wrap(near(xa, pol(203, 116.5, 170)), xa.L - 16, 1.9, gap=34.0, mat=FOIL, word="heat foil", fine=8.0)
    sens = [(fo, near(fo, pol(185, 229, 72)), 229, 0, "temperature", "cold methane on its way to the outer wall"), (ob, 21, 236, 0, "pressure", "oxygen after the main valve"), (ro, near(ro, pol(205, 132, 100)), 212, 0, "temperature", "warm methane from the outer wall"),
            (xa, near(xa, pol(202, 150, 160)), 165, -5.0, "pressure", "methane between the two turbines"), (xb, near(xb, pol(202, 43, 205)), 40, -2.5, "temperature", "methane between the two turbines"), (ft, ft.L * .25, 325, 1.4, "temperature", "warm methane entering the methane turbine")]
    for r, x, a, up, w, of in sens: r.tap(x, V(*radial(a)) + Z3 * up, h=6.0, what=w, of=of)
    a, b = mutual(xa, near(xa, pol(200, 136, 170)), ro); tie(xa, a, ro, b, "tie_riser", "tie to the warm riser")
    x = near(ba, pol(187, 104, 236)); 
    a, b = mutual(bb, near(bb, pol(222, 58, 165)), xb, 1); tie(bb, a, xb, b, "tie_cross", "tie to the crossover duct")
def TUBES(R):
    fo, fi, ro, ri, ft, xa, xb, ba, bb, fa, oa, ob = (R[k] for k in ("fo", "fi", "ro", "ri", "ft", "xa", "xb", "ba", "bb", "fa", "oa", "ob")); P = []; hole = lambda od: (od - 1.7) / 2
    def tube_(key, plain, fn, src, x, g, mid, plate, i, od=6.0, fluid="fuel", ex=None, st0=0, st1=30, h=5.0):
        st0 = st0 or 2.4 * od + 3; p, d = src.tap(x, g, h=h, r=od * 1.02, hole=hole(od)); q, e = plate.end(i); return small(key, plain, fn, [p] + mid + [q], d, e, od, ex=src.ex * 1.2 if ex is None else ex, fluid=fluid, stub=(st0, st1))
    # methane service plate, under the main methane valve
    A = Plate("pm", "Methane service plate", pol(207, 202, 96), (0, 0, -1), np.cross(radial(202), Z3), 6.0, 4, 17.0, side=-1)
    tA = [tube_("d1", "Methane line drain tube", "Lets the outer wall feed line be emptied after a run.", fo, near(fo, pol(185, 229, 62)) + 8, radial(128), [pol(222, 212, 70), pol(228, 208, 100), pol(224, 208.5, 136)], A, 0),
          tube_("d2", "Methane branch drain tube", "Lets the line behind the main methane valve be emptied after a run.", fo, near(fo, pol(200, 221, 168)), radial(165), [], A, 1),
          tube_("d3", "Plug line vent tube", "Lets trapped gas out of the plug feed line while it cools down.", fi, 26, V(-.6, .8, -.2), [pol(200, 202, 172), pol(208, 199.5, 135)], A, 2),
          tube_("d4", "Crossover drain tube", "Drains the lowest bend of the crossover duct.", xa, 38, radial(188) - Z3 * .6, [pol(214, 193, 128)], A, 3)]
    A.arm(fo, near(fo, pol(180, 227, 97)))
    # oxygen service plate, under the main oxygen valve
    B = Plate("po", "Oxygen service plate", pol(202, 329, 112), (0, 0, -1), np.cross(Z3, radial(329)), 6.0, 2, 17.0, side=-1)
    tB = [tube_("o1", "Oxygen line purge tube", "Blows dry helium through the oxygen line before and after a run.", ob, 21, radial(50), [pol(214, 337, 170)], B, 1, fluid="lox"), tube_("o2", "Oxygen line bleed tube", "Lets the first warm oxygen out while the line cools down.", ob, 21, radial(140), [pol(184, 326, 165)], B, 0, fluid="lox")]
    B.arm(ob, 41)
    P += B.parts(["oxygen line bleed", "helium purge"]); P += A.parts(["outer wall drain", "branch drain", "plug line vent", "crossover drain"])
    P_gang = [gang("ga", "Methane drain tube clamp", [(t, t.L - 21) for t in tA], (-120, -80, -30))]
    # two warm-side tubes under the crossover, at the back
    S = Plate("ps", "Rear service plate", pol(202, 101.5, 99), (0, 0, -1), np.cross(radial(101.5), Z3), 6.0, 2, 17.0, side=1)
    tS = [tube_("s1", "Riser drain tube", "Drains the lowest bend of the warm riser.", ro, near(ro, pol(205, 131, 92)), radial(50), [pol(214, 119, 105), pol(207, 108, 130)], S, 0), tube_("s2", "Crossover vent tube", "Lets the crossover duct be flushed with dry gas.", xa, near(xa, pol(203, 121, 172)), radial(121) * .35 - Z3, [pol(216, 109, 138)], S, 1)]
    S.arm(xb, 13); P += S.parts(["riser drain", "crossover vent"]); P_gang.append(gang("gs", "Rear tube clamp", [(t, t.L - 21) for t in tS], (0, 190, -40)))
    # warm methane tapped off to keep the methane tank under pressure
    H = Plate("pt", "Tank pressure line plate", V(-218, 42, 455), (0, 0, 1), (0, 1, 0), 8.0, 1, 17.0, side=-1, words="Holds the connector where the vehicle's tank pressure line is attached."); H.ex = V(-40, 20, 130)
    t = tube_("tp", "Tank pressure line", "Takes a little warm methane up to the tank side, where it keeps the methane tank under pressure.", ft, ft.L * .52, V(-.12, .2, 1), [V(-203, 97, 320), V(-213, 72, 370)], H, 0, od=8.0, ex=(-120, 70, 60), h=9.0); P += H.parts(["tank pressure line"])
    f = H.foot(); br = union([box(14, 27, 5, .6, (0, 0, -2.5)).transform(place_matrix(f, (0, 0, 1), 0, (0, 1, 0))[:3]), box(3, 19.5, 16, .5, (-218.5, .75, 452)), box(3, 35, 11, .5, (-218.5, 8.5, 449.5)), Manifold.batch_hull([box(3, 12, 1, 0, (-218.5, 19, 444.8)), box(8.6, 12, 1, 0, (f[0], f[1], 450.4))])])
    LB = [(-220, -5, 449.5), (-220, 5.5, 458)]; bh = [cyl(2.15, -20, 5, n=20).transform((place_matrix(f, (0, 0, 1), 0, (0, 1, 0)) @ place_matrix((0, y, 0)))[:3]) for y in (-8.7, 8.7)] + [put(cyl(2.15, -20, 5, n=20), q, (-1, 0, 0)) for q in LB]
    P.append(P1("pt_bracket", "Tank pressure line bracket", "Carries the connector plate on the lower swivel yoke, so it moves with the pump and not with the tank.", "Titanium 6Al-4V", cut(br, bh), H.ex, ["ln_if_low_yoke", "ln_pt_plate"]))
    for i, y in enumerate((-8.7, 8.7)): q = V(f[0] - y, f[1], 458) ; P += [P1(f"pt_bolt{i+1}", f"Tank pressure line plate bolt {i+1}", "Fixes the plate to its bracket.", A286, inst("cbolt4", lambda: bolt(4, 13.2, "twelve"), place_matrix(q, (0, 0, 1), _spin())), H.ex + V(0, 0, 14), ["ln_pt_plate"]), P1(f"pt_nut{i+1}", f"Tank pressure line plate nut {i+1}", "Holds the plate bolt.", A286, inst("nut4", lambda: nut(4), place_matrix(q - Z3 * 8, (0, 0, 1), _spin())), H.ex - V(0, 0, 14), ["ln_pt_bracket"])]
    for i, q in enumerate(LB): P.append(P1(f"pt_lugbolt{i+1}", f"Tank pressure line bracket bolt {i+1}", "Fixes the bracket to the yoke.", A286, inst("bolt4_9", lambda: bolt(4, 9 - .4, "twelve"), place_matrix(q, (-1, 0, 0), _spin())), H.ex + V(-20, 0, 0), ["ln_pt_bracket", "ln_if_low_yoke"]))
    P += [q for g in P_gang for q in ()]; TUBES.late = P_gang + [P]
    return []
if __name__ == "__main__":
    build(); print("small tubes, tightest bend in tube diameters:", {k: round(r.minr / r.ro / 2, 1) for k, r in RUNS.items() if hasattr(r, "od")})
    R = routes(); K = [k for k in R if isinstance(R[k], Run)]
    for k in K: r = R[k]; q = np.hypot(r.D[:, 0], r.D[:, 1]); print(f"{k}: L {r.L:.0f} ro {r.ro} min bend {r.minr:.1f} ({r.minr/r.ro/2:.2f} OD) max reach {q.max()+r.ro:.0f}")
    TOR = dict(oxring=(128, 182, 15), fring=(152, 118, 13), jo=(138, 64, 10.5), ji=(136, 18, 10.5))
    for k in K:
        r = R[k]; q = np.hypot(r.D[:, 0], r.D[:, 1])
        for n, (a, z, b) in TOR.items():
            g = np.hypot(q - a, r.D[:, 2] - z) - b - r.ro; i = g.argmin()
            if g[i] < 12: print("  ring", k, n, round(g[i], 1), np.round(r.D[i]))
        for x in (-166, 166):
            w = r.D[:, 2] > 200; g = np.hypot(r.D[w, 0] - x, r.D[w, 1]) - 68 - r.ro
            if len(g) and g.min() < 4: print("  pump", k, x, round(g.min(), 1), np.round(r.D[w][g.argmin()]))
        for m in K:
            if m <= k: continue
            from scipy.spatial import cKDTree
            d, j = cKDTree(R[m].D).query(r.D); i = d.argmin(); g = d[i] - r.ro - R[m].ro
            if g < 10: print("  pair", k, m, round(g, 1), np.round(r.D[i]))
        for p, P in PORTS.items():
            o = flange_size(P["bore"]); c = P["pos"]; w = np.abs((r.D - c) @ P["dir"]) < 14 + r.ro * .5; g = np.linalg.norm((r.D - c) - ((r.D - c) @ P["dir"])[:, None] * P["dir"], axis=1) - o["od"] / 2 - r.ro; g[~w] = 99
            if -r.ro - o["od"] / 2 + 1 < g.min() < 3: print("  flange", k, p, round(g.min(), 1))
