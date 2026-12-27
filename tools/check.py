"""python tools/check.py [module ...] [--full]   Tests on the finished solids in out/_cache.
 valid    one closed body each
 overlap  common volume of every pair whose boxes meet. Reported with its mean depth 2V/A. Fail: depth over 0.06 mm and volume over 0.5 mm3.
 contact  smallest gap between solids (search 0.5 mm). A pair touches at 0.05 mm or less.
 floating every part must touch another; and the whole engine must hang together as ONE body of touching parts.
 declared every id in a part's touches list must really touch.
With module names: only pairs that involve those modules (against everything stored). Results cached by the hash of both solids."""
import sys, json, os, hashlib, time, itertools, numpy as np
import multiprocessing as mp
from common import ROOT
import buildmod
CACHE = f"{ROOT}/run/paircache.json"; METHOD = "manifold-v1"; S = {}
def _init(P): global PP; PP = P
def _sol(i):
    if i not in S:
        S[i] = buildmod.to_solid(PP[i])
    return S[i]
def _pair(ab):
    a, b = ab
    try:
        A, B = _sol(a), _sol(b); c = A ^ B; v = 0.0 if c.is_empty() else c.volume(); depth = 0.0 if v <= 1e-9 else 2 * v / max(c.surface_area(), 1e-9)
        ctr = None if v <= 1e-9 else [round((c.bounding_box()[k] + c.bounding_box()[k + 3]) / 2, 1) for k in range(3)]
        return a, b, v, depth, 0.0 if v > 1e-9 else A.min_gap(B, 0.5), ctr
    except Exception as e: return a, b, None, None, None, repr(e)[:100]
def run(mods=None, workers=3, quiet=False):
    t = time.time(); P, _ = buildmod.load(); PP_ = {p["id"]: p for p in P}; dup = len(P) - len(PP_); P = list(PP_.values()); B = np.array([p["bbox"] for p in P]); ids = [p["id"] for p in P]; mod = [p["module"] for p in P]
    h = {p["id"]: hashlib.sha1(p["v"].tobytes() + p["f"].tobytes()).hexdigest()[:16] for p in P}; pairs = []
    for i in range(len(P)):
        k = np.where(np.all(B[i, :3] - 0.5 <= B[i + 1:, 3:], 1) & np.all(B[i, 3:] + 0.5 >= B[i + 1:, :3], 1))[0] + i + 1
        pairs += [(ids[i], ids[j]) for j in k if not mods or mod[i] in mods or mod[j] in mods]
    try: C = json.load(open(CACHE))
    except Exception: C = {}
    if C.get("method") != METHOD: C = dict(method=METHOD)
    key = lambda a, b: h[a] + h[b]; todo = [q for q in pairs if key(*q) not in C]; R = []
    todo.sort(key=lambda q: (max(q, key=lambda i: len(PP_[i]["f"]))))
    if todo:
        with mp.get_context("fork").Pool(workers, _init, (PP_,)) as pool:
            for a, b, *r in pool.imap_unordered(_pair, todo, chunksize=24): C[key(a, b)] = r
        try: D = json.load(open(CACHE)); D = D if D.get("method") == METHOD else {}
        except Exception: D = {}
        D.update(C); json.dump(D, open(CACHE + f".{os.getpid()}", "w")); os.replace(CACHE + f".{os.getpid()}", CACHE)
    R = [(a, b, *C[key(a, b)]) for a, b in pairs]
    over = [dict(a=r[0], b=r[1], volume_mm3=round(r[2], 2), depth_mm=round(r[3], 3), at=r[5]) for r in R if r[2] is not None and r[2] > 0.5 and r[3] > 0.06]; untested = [r[:2] + (r[5],) for r in R if r[2] is None]
    touch = {i: set() for i in ids}
    for r in R:
        if r[4] is not None and r[4] <= 0.05: touch[r[0]].add(r[1]); touch[r[1]].add(r[0])
    mine = [p for p in P if not mods or p["module"] in mods]; floating = [p["id"] for p in mine if not touch[p["id"]]]
    decl = [f"{p['id']} -> {q}" + ("" if q in PP_ else " (no such part)") for p in mine for q in p["touches"] if q not in touch[p["id"]] and (q in PP_ or not mods)]
    near = {}
    for r in R:
        if r[4] is not None and 0.05 < r[4] < 0.5: near.setdefault(r[0], []).append((r[1], round(r[4], 3)))
    comp = None
    if not mods:
        seen, comps = set(), []
        for i in ids:
            if i in seen: continue
            st, c = [i], []; seen.add(i)
            while st:
                q = st.pop(); c.append(q)
                for w in touch[q]:
                    if w not in seen: seen.add(w); st.append(w)
            comps.append(c)
        comps.sort(key=len, reverse=True); comp = [c[:12] + ([f"and {len(c)-12} more"] if len(c) > 12 else []) for c in comps[1:]]
    out = dict(parts=len(P), duplicate_ids=dup, pairs_with_meeting_boxes=len(pairs), pairs_computed_now=len(todo), overlaps=sorted(over, key=lambda o: -o["volume_mm3"]), untested=untested, floating=floating, declared_but_not_touching=decl, separate_clusters=comp,
               seconds=round(time.time() - t, 1), passed=not (over or untested or floating or decl or dup or comp))
    return out, touch
if __name__ == "__main__":
    from slot import slot
    mods = [a for a in sys.argv[1:] if not a.startswith("--")]
    with slot(): r, _ = run(mods or None)
    print(f"{r['parts']} parts, {r['pairs_with_meeting_boxes']} pairs ({r['pairs_computed_now']} new), {r['seconds']}s  ->", "PASS" if r["passed"] else "FAIL")
    for o in r["overlaps"][:60]: print("  OVERLAP", o["a"], "x", o["b"], f"{o['volume_mm3']} mm3, depth {o['depth_mm']} mm, near {o['at']}")
    print("  floating:", r["floating"][:60]); print("  declared but not touching:", r["declared_but_not_touching"][:60]); print("  untested:", r["untested"][:20])
    if r["separate_clusters"] is not None: print("  clusters not joined to the engine:", len(r["separate_clusters"]), r["separate_clusters"][:20])
