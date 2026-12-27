"""Finds the order by taking the engine apart: again and again something that can leave in a straight line without touching anything is taken off; the reverse is the build order.
If a part can leave while many others are there, it can also leave when fewer are there, so what is left at the end could not come out in ANY order of straight pulls."""
import multiprocessing as mp, os, re, math, time, itertools, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from asm.core import *
from asm import plan
VERBOSE = bool(os.environ.get("ASM_VERBOSE")); SLOW = ("found", "springs", "two moves", "blocked")
PROCS = int(os.environ.get("ASM_PROCS", "3")); _S = None
def _part(keys):
    s = _S; r = {k: s.free(s.items[k]) for k in keys}; ks = set(keys); return r, {k: v for k, v in s.T.items() if k[0] in ks}
SIDEWAYS = ["T+", "T-"]      # off along its thread, then sideways: away from its joint, from the engine, up, down...
def _partb(J):
    s = _S; r = {(k, q): next((f for f in s.fams(s.items[k]) if s.free_body(s.items[k], q, f)), None) for k, q in J}; ks = set(J); return r, {k: v for k, v in s.T.items() if k[:2] in ks}
def _partw(J): s = _S; old = set(s.W); [s.way(*j) for j in J]; return {k: v for k, v in s.W.items() if k not in old}
class Item:
    def __init__(s, key, bodies, unit=None): s.key, s.bodies, s.unit = key, bodies, unit; s.parts = [i for b in bodies for i in b]; s.moves = None; s.first = None; s.note = ""; s.fault = None; s.hints = []; s.spring = None; s.fam = ""
class Test:
    """One body, one direction. Remembers which parts are known to be clear and which one was last seen in the way, so each pair is looked at once."""
    __slots__ = ("cand", "ok", "watch", "d", "done", "first")
    def __init__(s): s.cand = None; s.watch = -1; s.done = False; s.first = None
class Solver:
    def __init__(s, sc, items, touch, order=(), centre=(0, 0), dirs=(), copy=None, name="", depth=0, allow=()):
        s.sc, s.items, s.touch, s.order, s.centre, s.hint, s.copy, s.name, s.depth, s.allow = sc, {i.key: i for i in items}, touch, order, centre, list(dirs), copy, name, depth, set(allow)
        s.owner = {p: i.key for i in items for p in i.parts}; s.all = np.array(sorted(s.owner), np.int32); s.T = {}; s.found = {}; s.log = []; s.faults = []; s.inR = np.zeros(len(sc.P), bool); s.inR[s.all] = True
        s.scope = {}; s.W = {}; s.vc = {}; s.tg = {}; s.F = {}; s.wait = {}; s.zz = {}
        if copy is not None:
            for p in s.all: s.scope.setdefault(copy[p], []).append(p)
            s.scope = {k: np.array(v, np.int32) for k, v in s.scope.items()}
    # ---- directions
    def fams(s, it, wide=True):
        """Names of direction families tried for a step, best guess first."""
        i = it.bodies[0][0]; id = s.sc.ids[i]; own = ["own+", "own-"]; ax = ["Z+", "Z-", "R+", "R-", "X+", "X-", "Y+", "Y-"]; hint = [f"H{k}" for k in range(len(s.hint))]; pc = [f"P{k}{q}" for k in range(3) for q in "+-"]
        if plan.AXIS_ONLY.search(id) and not it.unit: return own + SIDEWAYS                  # a thread fixes the direction
        L = hint + own + ax + pc if plan.THREADED.search(id) or re.search(r"pin|washer|blade|vane|tube|stud", id) else hint + ax + own + pc
        if it.unit or len(it.parts) > 6: L = hint + ax + own + [f"D{k}" for k in range(18)]
        if not s.wide: L = [f for f in L if f[0] not in "DP"]                       # slanting ways are only looked at when nothing else moves
        L = [f"I{k}" for k in range(len(it.hints))] + L
        return L + [f"F{k}" for k in range(len(s.found.get(it.key, [])))]
    def vec(s, it, b, fam):
        k = (b[0], len(b), fam, it.key if fam[0] in "FI" else 0)
        if k not in s.vc: s.vc[k] = s._vec(it, b, fam)
        return s.vc[k]
    def _vec(s, it, b, fam):
        if fam[0] == "T": return None
        c = s.sc.c[b].mean(0) if len(b) > 1 else s.sc.c[b[0]]; big = max(b, key=lambda k: s.sc.P[k]["volume"]); r = np.array([c[0] - s.centre[0], c[1] - s.centre[1], 0.0]); n = np.linalg.norm(r); r = r / n if n > 6 else None; sg = 1 if fam[-1] == "+" else -1
        if fam[0] == "R": return None if r is None else r * sg
        if fam[:3] == "own": a = s.sc.axis(big); return a * sg
        if fam[0] in "XYZ": v = np.zeros(3); v["XYZ".index(fam[0])] = sg; return v
        if fam[0] == "P": return s.sc.main_axes(big)[int(fam[1])] * sg
        if fam[0] == "I": return unit(it.hints[int(fam[1:])])
        if fam[0] == "H": return unit(s.hint[int(fam[1:])])
        if fam[0] == "D": D = [v for v in itertools.product((1, 0, -1), repeat=3) if sum(map(abs, v)) >= 2]; return unit(D[int(fam[1:])]) if int(fam[1:]) < len(D) else None
        kind, v = s.found[it.key][int(fam[1:])]                            # a direction found for a sister part, turned the same way
        if kind == "inst": m = s.sc.P[big]["inst"]; return None if m is None else unit(np.asarray(m[1], float)[:3, :3] @ v)
        if r is None: return None
        t = np.array([-r[1], r[0], 0]); return unit(r * v[0] + t * v[1] + np.array([0, 0, v[2]]))
    # ---- is it free?
    def world(s, b):
        w = s.all if s.copy is None else s.scope[s.copy[b[0]]]
        if s.allow:                                                           # screw pairs: one turns along the thread of the other, a straight pull does not apply
            no = {q for p in b for a, c in s.allow for x, y in ((a, c), (c, a)) if x.search(s.sc.ids[p]) for q in w if y.search(s.sc.ids[q])}
            if no: w = w[~np.isin(w, list(no))]
        return w
    def free_body(s, it, bi, fam):
        t = s.T.get((it.key, bi, fam))
        if t is None: t = s.T[(it.key, bi, fam)] = Test()
        if t.done: return True
        if fam[0] == "T": return s.two(it, bi, fam, t)
        if t.watch >= 0 and s.inR[t.watch]: return False
        b = it.bodies[bi]; d = s.vec(it, b, fam)
        if d is None: t.watch = b[0]; s.T[(it.key, bi, fam)].d = None; return False
        t.d = d; q = s.sc.prep(b, d)
        if t.cand is None:
            w = s.world(b); same = np.array(it.parts if s.together(it, fam) else b); w = w[~np.isin(w, same)]; t.cand = s.sc.near(q, w)
            if len(t.cand): t.cand = t.cand[np.argsort(-(s.sc.half[t.cand].prod(1)))]
            t.ok = np.zeros(len(t.cand), bool)
        k = np.where(~t.ok & s.inR[t.cand])[0]; j = s.sc.first(q, t.cand[k])
        if j < 0: t.ok[k] = True; t.done = True; return True
        t.ok[k[:j]] = True; t.watch = int(t.cand[k[j]]); return False
    def two(s, it, bi, fam, t):
        """Off along its thread, then straight sideways: away from its joint first, then the other ways round in steps of 30 degrees."""
        if t.cand is not None and len(t.cand) and s.inR[t.cand].all(): return False
        b = it.bodies[bi]; i = max(b, key=lambda k: s.sc.P[k]["volume"]); a = s.sc.axis(i) * (1 if fam[1] == "+" else -1); c = s.sc.c[i]; m = s.sc.P[i]["inst"]; q = s.sc.verts(b) @ a; h = np.ptp(q); t.d = None
        g = [1.35 * h, 1.8 * h, 2.2 * h]
        if m is not None and re.search(r"bolt|screw", s.sc.ids[i]): o = np.asarray(m[1], float)[:3, 3] @ a; g = [o - q.min() + 0.4] if fam[1] == "+" else [h + 0.4]      # the length of the shank
        d0 = c - s.mid(it, c); d0 = d0 - a * (a @ d0); d0 = unit(d0) if np.linalg.norm(d0) > 1 else basis(a, 0)[0]; e0 = np.cross(a, d0); w = s.rem(b); w = w[~np.isin(w, it.parts if s.together(it, "own" + fam[1]) else b)]; stop = set()
        for D in g:
            k = s.sc.leg(b, a, float(D), w)
            if k: stop.add(max(k, key=lambda p: k[p][0])); break
            for an in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
                d = d0 * math.cos(math.radians(an)) + e0 * math.sin(math.radians(an)); qq = s.sc.prep(b, d, offset=a * D); cc = s.sc.near(qq, w); x = s.sc.first(qq, cc)
                if x < 0: t.done = True; t.d = d; t.first = (a, float(D)); return True
                stop.add(int(cc[x]))
        t.cand = np.array(sorted(stop), int); return False
    def mid(s, it, c):
        """Middle of the ring of screws this one belongs to (its own joint)."""
        k = ("mid", it.key)
        if k not in s.vc: s.vc[k] = np.array([s.sc.c[b[0]] for b in it.bodies])
        return s.vc[k].mean(0)
    def firsts(s, it, m):
        F = [s.T[(it.key, k, f)].first for k, (_, _, f) in enumerate(m)]
        return None if not any(F) else [x or (np.array([0, 0, 1.0]), 0.0) for x in F]
    def together(s, it, fam):
        if len(it.bodies) == 1: return True
        k = (it.key, fam)
        if k not in s.tg: s.tg[k] = s._together(it, fam)
        return s.tg[k]
    def _together(s, it, fam):
        v0 = s.vec(it, it.bodies[0], fam); return all((v := s.vec(it, b, fam)) is not None and v0 is not None and v @ v0 > 0.9999 for b in it.bodies[1:])
    def free(s, it):
        """[(body, direction)] if every body of the step can leave now."""
        for f in s.fams(it):
            if f == "own-" and len(it.bodies) > 1 and all(s.free_body(it, k, "own+") or s.free_body(it, k, "own-") for k in range(len(it.bodies))):      # screwed in from either side
                return [(b, s.T[(it.key, k, g)].d, g) for k, b in enumerate(it.bodies) for g in ["own+" if s.free_body(it, k, "own+") else "own-"]]
            if all(s.free_body(it, k, f) for k in range(len(it.bodies))): return [(b, s.T[(it.key, k, f)].d, f) for k, b in enumerate(it.bodies)]
        if len(it.bodies) > 1 and not s.hush:                                          # every piece its own way
            out = []
            for k, b in enumerate(it.bodies):
                f = next((f for f in s.fams(it) if s.free_body(it, k, f)), None)
                if f is None: return None
                out.append((b, s.T[(it.key, k, f)].d, f))
            return out
        return None
    def warm(s):
        with pool() as ex: list(ex.map(s.free, list(s.items.values())))
    # ---- taking apart
    def connected(s, R, x):
        """Do the items left after taking x off still hang together?"""
        keys = [k for k in R if k != x]
        if len(keys) < 2: return 1
        ix = {k: q for q, k in enumerate(keys)}; e = [(ix[a], ix[b]) for a in keys for b in s.adj[a] if b in ix]
        if not e: return len(keys)
        n = connected_components(coo_matrix((np.ones(len(e)), np.array(e).T), shape=(len(keys),) * 2), directed=False)[0]; return n
    def run(s):
        s.adj = {k: {s.owner[q] for p in it.parts for q in s.touch.get(p, ()) if q in s.owner} - {k} for k, it in s.items.items()}
        t0 = time.time(); R = dict(s.items); out = []; pr = s.pr = {k: plan.rank(s.order, k) + (0.5 if plan.AXIS_ONLY.search(k.replace("#", "1")) else 0) for k in R}      # a screw comes after what it holds
        def take(it):
            if VERBOSE and it.fam in SLOW: print(f"    {time.time()-t0:.0f}s {s.name}/{s.depth}: {it.key} x{len(it.bodies)} {it.fam}, {len(R)-1} left", flush=True)
            s.wide = False; out.append(it)
            if VERBOSE and s.depth == 0 and len(out) % 25 == 0: print(f"    {time.time()-t0:.0f}s {s.name}: {len(out)} off, {len(R)-1} left", flush=True)
            R.pop(it.key); s.inR[it.parts] = False
        while R:
            # an item stays free once it is free; a blocked one is looked at again only when a part it was waiting for has gone
            todo = [k for k in R if k not in s.F and (k not in s.wait or not s.inR[s.wait[k]].all())]
            if todo:
                if len(todo) > 60 and not s.probe:                             # many at once: spread over processes, bring back what each has learned
                    global _S; _S = s; ch = [todo[a::4 * PROCS] for a in range(4 * PROCS)]; got = {}
                    with mp.get_context("fork").Pool(PROCS) as pl:
                        for r, T in pl.imap_unordered(_part, [c for c in ch if c]): got.update(r); s.T.update(T)
                    res = [got[k] for k in todo]
                else:
                    with pool() as ex: res = list(ex.map(lambda k: s.free(R[k]), todo))
                for k, m in zip(todo, res):
                    if m: s.F[k] = m
                    else: s.wait[k] = np.array([x for f in s.fams(R[k]) for q in range(len(R[k].bodies)) if (t := s.T.get((k, q, f))) is not None and not t.done for x in ((t.cand.tolist() if t.cand is not None else []) if f[0] == "T" else [t.watch] if t.watch >= 0 else [])], int)
            pick = None; loose = None; nc0 = None
            for k in sorted((k for k in s.F if k in R), key=lambda k: (-pr[k], -s.zc(R[k]))):
                nb = [a for a in s.adj[k] if a in R]
                if len(nb) == 1 or len(R) < 3: pick = (k, s.F[k]); break
                if nb:
                    if nc0 is None: nc0 = s.connected(R, None)
                    if s.connected(R, k) <= nc0: pick = (k, s.F[k]); break
                loose = loose or (k, s.F[k])
            pick = pick or loose
            if pick: it = R[pick[0]]; it.moves = [(b, d) for b, d, _ in pick[1]]; it.fam = pick[1][0][2]; it.first = s.firsts(it, pick[1]); take(it); continue
            if not s.wide: s.wide = True; s.wait.clear(); continue
            if s.split(R, pr): continue
            if VERBOSE and len(R) > 100: s.why_stuck(R, t0)
            r = s.tilt(R)
            if r: it, it.moves = r; it.fam = "found"; take(it); continue
            if s.composite(R, pr): continue
            it = s.springy(R, True)
            if it: take(it); continue
            if s.probe: return None                                            # only trying whether this set works as a sub-assembly
            r = s.twoleg(R)
            if r: it, legs = r; it.moves = [(b, d) for b, (d, _) in zip(it.bodies, legs)]; it.first = [a for _, a in legs]; it.fam = "two moves"; take(it); continue
            it = s.springy(R, False)
            if it: take(it); continue
            it = s.force(R); take(it)
        s.steps = s.merge(out[::-1]); return s.steps
    def merge(s, st):
        """Pieces of one group that were split only for the search go in together again if the earlier ones can just as well wait for the later ones."""
        base = lambda it: re.sub("(~.)+$", "", it.key); i = 0
        while i < len(st):
            a = st[i]; j = next((k for k in range(i + 1, len(st)) if base(st[k]) == base(a) and "~" in a.key), None)
            if j is not None and not a.fault and not st[j].fault and a.note == st[j].note and bool(a.first) == bool(st[j].first):
                mid = np.array([p for it in st[i + 1:j] for p in it.parts], int); ok = True
                for q, (b, d) in enumerate(a.moves):
                    w = np.intersect1d(mid, s.world(b))
                    if not len(w): continue
                    f = a.first[q] if a.first else None
                    if s.sc.blockers(b, d, w, offset=f[0] * f[1] if f else None) or (f and s.sc.leg(b, f[0], f[1], w)): ok = False; break
                if ok: b = st[j]; b.bodies = a.bodies + b.bodies; b.moves = a.moves + b.moves; b.first = a.first + b.first if a.first else None; b.parts = a.parts + b.parts; st.pop(i); continue
            i += 1
        for it in st:
            if "~" in it.key and sum(base(x) == base(it) for x in st) == 1: it.key = base(it)
        return st
    def why_stuck(s, R, t0):
        """For the log: what each big body still waits for along its easiest way out."""
        print(f"    {time.time()-t0:.0f}s nothing moves, {len(R)} left; easiest ways out:", flush=True)
        for (n, h), it, d, B in s.least(R)[:45]: print(f"      {it.key} x{len(it.bodies)} {np.round(d, 2).tolist()} {[(s.owner[p], v[0], round(v[1], 1)) for p, v in sorted(B.items(), key=lambda t: -t[1][0])[:3]]}", flush=True)
    def split(s, R, pr):
        """Some, not all, of a group can leave: make two steps of it (all groups at once)."""
        global _S
        J = [(k, q) for k, it in R.items() if len(it.bodies) > 1 for q in range(len(it.bodies))]
        if not J: return False
        if len(J) > 150 and not s.probe:
            _S = s; got = {}
            with mp.get_context("fork").Pool(PROCS) as pl:
                for r, T in pl.imap_unordered(_partb, [c for a in range(4 * PROCS) if (c := J[a::4 * PROCS])]): got.update(r); s.T.update(T)
        else:
            with pool() as ex: got = dict(zip(J, ex.map(lambda j: next((f for f in s.fams(R[j[0]]) if s.free_body(R[j[0]], j[1], f)), None), J)))
        did = False
        for k in {k for k, _ in J}:
            it = R[k]; fr = [q for q in range(len(it.bodies)) if got[(k, q)]]
            if not fr or len(fr) == len(it.bodies): continue
            s.replace(R, it, [Item(f"{k}~{tag}", [it.bodies[q] for q in g], it.unit) for tag, g in (("a", fr), ("b", [q for q in range(len(it.bodies)) if q not in fr]))], pr); did = True
            if VERBOSE: print(f"    split {k}: {len(fr)} + {len(it.bodies) - len(fr)}", flush=True)
        return did
    def zc(s, it):
        if it.key not in s.zz: s.zz[it.key] = s.sc.c[it.parts][:, 2].mean() if s.depth == 0 else 0
        return s.zz[it.key]
    def replace(s, R, it, new, pr):
        R.pop(it.key); s.items.pop(it.key)
        for n in new:
            R[n.key] = n; s.items[n.key] = n; pr[n.key] = pr[it.key]; s.found[n.key] = s.found.setdefault(re.sub("(~.)+$", "", it.key), [])
            for p in n.parts: s.owner[p] = n.key
        s.adj = {k: {s.owner[q] for p in i.parts for q in s.touch.get(p, ()) if q in s.owner} - {k} for k, i in s.items.items()}
    def way(s, it, q, f):
        """What stands in this body's way along family f, among everything on the bench (kept; the caller drops what has already gone)."""
        d = s.vec(it, it.bodies[q], f)
        if d is None: return None
        k = (tuple(it.bodies[q]), tuple(np.round(d, 4)))
        if k not in s.W: s.W[k] = s.sc.blockers(it.bodies[q], d, s.world(it.bodies[q]))
        return s.W[k]
    def ways(s, J):
        if len(J) > 120:                                                              # many: over processes
            global _S; _S = s; J = list(J)
            with mp.get_context("fork").Pool(PROCS) as pl:
                for w in pl.imap_unordered(_partw, [c for a in range(6 * PROCS) if (c := J[a::6 * PROCS])]): s.W.update(w)
            return None
        with pool() as ex: r = list(ex.map(lambda j: s.way(*j), J))
        return r
    def left(s, it, q, f): B = s.way(it, q, f); return None if B is None else {p: v for p, v in B.items() if s.inR[p] and p not in it.parts}
    def score(s, b, d, cand, same=(), offset=None):
        return sum(v[0] for v in s.sc.blockers(b, d, [c for c in cand if c not in same], thr=1, offset=offset, step=0.3).values())
    def rem(s, b): w = s.world(b); return w[s.inR[w]]
    def tilt(s, R):
        """Not free along any of the standard directions: turn the best ones a little at a time and look for a clear one between them. Returns (item, moves)."""
        def one(it):
            b = it.bodies[0]; cand = s.rem(b); cand = cand[~np.isin(cand, it.parts)]; D = dedupe([d for f in s.fams(it) if (d := s.vec(it, b, f)) is not None]); sc = sorted(((s.score(b, d, cand), k) for k, d in enumerate(D)))
            for v, k in sc[:3]:
                if v > 1500 or plan.AXIS_ONLY.search(s.sc.ids[b[0]]): break
                d = D[k]; st = 8.0
                while st > 0.6 and v:
                    B = basis(d); best = min(((s.score(b, e, cand), tuple(e)) for u, w in ((1, 0), (-1, 0), (0, 1), (0, -1), (.7, .7), (-.7, .7), (.7, -.7), (-.7, -.7)) for e in [unit(d + math.tan(math.radians(st)) * (u * B[0] + w * B[1]))]))
                    if best[0] < v: v, d = best[0], np.array(best[1])
                    else: st /= 2
                if not s.sc.blockers(b, d, cand): return d
            return None
        todo = [it for it in sorted(R.values(), key=lambda it: -s.pr[it.key]) if s.tried.get(it.key) != len(s.rem(it.bodies[0])) and not plan.AXIS_ONLY.search(s.sc.ids[it.bodies[0][0]])]
        s.ways([(it, 0, f) for it in todo for f in s.fams(it)]); todo = [it for it in todo if min((sum(v[0] for v in B.values()) for f in s.fams(it) if (B := s.left(it, 0, f)) is not None), default=9e9) < 1500]
        for k in range(0, len(todo), 2 * WORKERS):
            ch = todo[k:k + 2 * WORKERS]
            with pool() as ex: res = list(ex.map(one, ch))
            for it, d in zip(ch, res):
                s.tried[it.key] = len(s.rem(it.bodies[0]))
                if d is None: continue
                b = it.bodies[0]; big = max(b, key=lambda k: s.sc.P[k]["volume"]); base = re.sub("(~.)+$", "", it.key); L = s.found.setdefault(base, []); m = s.sc.P[big]["inst"]; c = s.sc.c[big]; r = np.array([c[0] - s.centre[0], c[1] - s.centre[1], 0]); n = np.linalg.norm(r)
                if m is not None: L.append(("inst", np.asarray(m[1], float)[:3, :3].T @ d))
                if n > 6: r = r / n; L.append(("cyl", (d @ r, d @ np.array([-r[1], r[0], 0]), d[2])))
                for i2 in s.items.values():
                    if re.sub("(~.)+$", "", i2.key) == base: s.found[i2.key] = L; s.wait.pop(i2.key, None)
                if len(it.bodies) == 1: return it, [(b, d)]
                m = s.free(it)
                if m: return it, [(x, y) for x, y, _ in m]
                new = [Item(f"{it.key}~a", [b], it.unit), Item(f"{it.key}~b", it.bodies[1:], it.unit)]; s.replace(R, it, new, s.pr); return new[0], [(b, d)]
        return None
    tried = None; pr = None; probe = False; wide = False; hush = False
    def full(s, R):
        """Everything in the way of every body left, along the six main directions and the hints."""
        J = [(it, q, f) for it in R.values() for q in range(len(it.bodies)) for f in [f"H{k}" for k in range(len(s.hint))] + ["Z+", "Z-", "X+", "X-", "Y+", "Y-"]]; s.ways(J)
        return {(it.key, q, f): s.left(it, q, f) for it, q, f in J}
    def composite(s, R, pr):
        """The smallest set of parts that hold each other but can leave together: that is a sub-assembly of its own."""
        if len(R) < 3 or s.depth > 3 or len(R) > 120: return False
        F = s.full(R); K = sorted(R); ix = {k: q for q, k in enumerate(K)}; best = None
        for f in sorted({j[2] for j in F}):
            e = np.array([(ix[k], ix[s.owner[p]]) for (k, q, g), B in F.items() if g == f for p in B if s.owner[p] in ix and s.owner[p] != k]).reshape(-1, 2)
            if not len(e): continue
            nc, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(K),) * 2), connection="strong")
            if nc == 1: continue
            leave = np.ones(nc, bool); cr = lab[e[:, 0]] != lab[e[:, 1]]; leave[lab[e[cr, 0]]] = False
            for c in np.where(leave)[0]:
                g = [K[q] for q in np.where(lab == c)[0]]
                if len(g) > 1 and tuple(g) not in s.bad and (best is None or len(g) < len(best[0])): best = (g, f)
        if best is None: return False
        g = best[0]; its = [Item(R[k].key, R[k].bodies, R[k].unit) for k in g]; sub = Solver(s.sc, its, s.touch, s.order, s.centre, s.hint, s.copy, s.name, s.depth + 1, s.allow); sub.W = s.W; sub.probe = True; steps = sub.go()
        if sub.faults or steps is None: s.bad.add(tuple(g)); return s.composite(R, pr)
        big = max((p for k in g for p in R[k].parts), key=lambda p: s.sc.P[p]["volume"]); n = Item(f"{s.sc.ids[big]}@set", s.joined([p for k in g for p in R[k].parts]), dict(auto=True, big=big, steps=steps, faults=sub.faults)); s.faults += sub.faults
        pr[n.key] = max(pr[k] for k in g)
        for k in g: R.pop(k); s.items.pop(k)
        R[n.key] = n; s.items[n.key] = n
        for p in n.parts: s.owner[p] = n.key
        s.adj = {k: {s.owner[q] for p in i.parts for q in s.touch.get(p, ()) if q in s.owner} - {k} for k, i in s.items.items()}; return True
    def joined(s, ps):
        if s.copy is None: return [ps]
        c = {}
        for p in ps: c.setdefault(s.copy[p], []).append(p)
        return list(c.values())
    def least(s, R, only=None):
        """[(hits, item, direction, blockers)] along the easiest way out of each item, easiest first."""
        J = [(it, 0, f) for it in R.values() if only is None or only(it) for f in s.fams(it) if s.vec(it, it.bodies[0], f) is not None]; s.ways(J)
        r = [((len(B), sum(v[0] for v in B.values())), it, s.vec(it, it.bodies[0], f), B) for it, q, f in J for B in [s.left(it, q, f)]]
        best = {}
        for x in r:
            if x[1].key not in best or x[0] < best[x[1].key][0]: best[x[1].key] = x
        return sorted(best.values(), key=lambda x: x[0])
    def springy(s, R, near):
        r = s.least(R, lambda it: all(plan.SPRINGY.search(s.sc.ids[p]) and not plan.AXIS_ONLY.search(s.sc.ids[p]) for p in it.parts) and it.unit is None)
        if near: r = [x for x in r if len(x[3]) <= 2 and all(any(q in s.touch.get(p, ()) for p in x[1].parts) for q in x[3])]      # only its own neighbour's lip in the way
        if not r: return None
        _, it, d, B = r[0]; it.note = "springs"; it.moves = [(b, d) for b in it.bodies] if len(it.bodies) == 1 else [(b, d) for b in it.bodies]; it.spring = {p: v for p, v in B.items()}; it.fam = "springs"; return it
    def twoleg(s, R, only=None):
        """First a short move, then a straight pull to free space. Found for one piece of a group, then tried on its sisters; those it does not fit become a step of their own."""
        its = [it for it in [x[1] for x in s.least(R, only)] if s.tried.get(("2", it.key)) != len(s.rem(it.bodies[0]))][:24]
        def legs(it, b, f1, D1, f2, cand):
            d1, d2 = s.vec(it, b, f1), s.vec(it, b, f2)
            if d1 is None or d2 is None or abs(d1 @ d2) > 0.95: return None
            d2 = unit(d2 - d1 * (d1 @ d2))                                        # straight across the first move
            q = s.sc.prep(b, d2, step=0.4, offset=d1 * D1); c = s.sc.near(q, cand[~np.isin(cand, b)])
            if s.sc.first(q, c) >= 0 or s.sc.blockers(b, d2, cand, offset=d1 * D1) or s.sc.leg(b, d1, D1, cand): return None
            return d2, (d1, D1)
        def one(it):
            b = it.bodies[0]; cand = s.rem(b); F = []; seen_ = []
            for f in s.fams(it):
                if f[0] == "D" or (d := s.vec(it, b, f)) is None or any(d @ e > 0.999 for e in seen_): continue
                seen_.append(d); F.append(f)
            F = F[:16]; F2 = F + [f for f in ("R+", "Z+", "Z-", "X+", "X-", "Y+", "Y-", "R-") if f not in F]
            for f1 in F:
                hit = s.sc.leg(b, s.vec(it, b, f1), 60.0, cand, step=0.4); far = min([v[1] for v in hit.values()], default=60.0)
                for D1 in sorted({x for x in (1.5, 3.0, 6.0, 9.0, 13.0, 18.0, 25.0, 36.0, 50.0) if x < far} | ({round(far - 0.15, 2)} if 0.7 < far < 60 else set())):
                    for f2 in F2:
                        r = legs(it, b, f1, D1, f2, cand)
                        if r: return (f1, D1, f2), r
            return None
        for it in its: s.tried[("2", it.key)] = len(s.rem(it.bodies[0]))
        with pool() as ex:
            for k in range(0, len(its), 2 * WORKERS):
                for it, r in zip(its[k:k + 2 * WORKERS], list(ex.map(one, its[k:k + 2 * WORKERS]))):
                    if not r: continue
                    (f1, D1, f2), r0 = r; res = [r0] + list(ex.map(lambda b: legs(it, b, f1, D1, f2, s.rem(b)), it.bodies[1:]))
                    if not all(res):
                        new = [Item(f"{it.key}~{t}", [b for b, x in zip(it.bodies, res) if bool(x) == (t == "a")], it.unit) for t in "ab"]; s.replace(R, it, new, s.pr); it = new[0]; res = [x for x in res if x]
                    return it, res
        return None
    def force(s, R):
        """Truly stuck: note the easiest way out and what stands in it, then go on without that part so that all other faults show too."""
        r = s.least(R); pick = r[0]; _, it, d, B = pick; it.moves = [(b, d) for b in it.bodies]; it.fam = "blocked"
        it.fault = dict(unit=s.name, parts=[s.sc.ids[p] for p in it.parts], direction=[round(float(x), 2) for x in d], blocked_by=[dict(id=s.sc.ids[p], columns=v[0], height_mm=round(v[1], 1), at=v[2]) for p, v in sorted(B.items(), key=lambda t: -t[1][0])][:8], left_with=len(R), clear_if_smaller_by_mm=margin(s.sc, it.bodies[0], d, [p for p in s.rem(it.bodies[0]) if p not in it.parts])); s.faults.append(it.fault); return it
    def go(s): s.tried = {}; s.bad = set(); r = s.run(); return r
