"""Known orders. A bench whose parts are unchanged in name is first tried with a known order (its builder's, or the one found last time); every move of it is proven again on the present
solids over its whole travel. Only if a move is blocked or parts have come or gone does the slow search run."""
import os, re, json, numpy as np
from asm.core import *
from asm import plan
from asm.solve import Item
from common import ROOT
DIR = f"{ROOT}/run/wip/assembly/recipes"
def pack(sc, steps):
    return [dict(key=it.key, bodies=[[sc.ids[p] for p in b] for b in it.bodies], moves=[[sc.ids[p] for p in b] for b, d in it.moves], dirs=[[float(x) for x in d] for b, d in it.moves], first=[[[float(x) for x in d], D] for d, D in it.first] if it.first else None, note=it.note, fam=it.fam,
                 unit=None if not it.unit else {k: v for k, v in it.unit.items() if k in ("job", "bought", "auto")} | (dict(big=sc.ids[it.unit["big"]], steps=pack(sc, it.unit["steps"]), name=it.unit.get("name")) if it.unit.get("auto") else {})) for it in steps]
def unpack(sc, R):
    out = []
    for r in R:
        it = Item(r["key"], [[sc.ix[p] for p in b] for b in r["bodies"]], None if not r["unit"] else dict(r["unit"])); it.moves = [([sc.ix[p] for p in b], np.array(d)) for b, d in zip(r["moves"], r["dirs"])]; it.first = [(np.array(d), D) for d, D in r["first"]] if r["first"] else None; it.note, it.fam = r["note"], r["fam"]
        if it.unit and it.unit.get("auto"): it.unit["big"] = sc.ix[r["unit"]["big"]]; it.unit["steps"] = unpack(sc, r["unit"]["steps"]); it.unit["faults"] = []
        out.append(it)
    return out
def blocked(sc, steps, copy=None, allow=()):
    """Steps of a known order that do not work on the present solids: [(step, what stands in the way)]."""
    jobs, have = [], []
    for it in steps: jobs += [(it, b, d, np.array(have, np.int32), it.first[q] if it.first else None) for q, (b, d) in enumerate(it.moves)]; have = have + it.parts
    def one(a):
        it, b, d, w, fst = a
        if it.note == "springs": return {}
        if copy: w = w[[copy[int(p)] == copy[b[0]] for p in w]] if len(w) else w
        no = {q for p in b for x0, y0 in allow for x, y in ((x0, y0), (y0, x0)) if x.search(sc.ids[p]) for q in w.tolist() if y.search(sc.ids[q])}; w = w[~np.isin(w, list(no))] if no else w
        if fst: off = fst[0] * fst[1]; r = dict(sc.leg(b, fst[0], fst[1], w)); r.update(sc.blockers(b, d, w, offset=off)); return r
        q = sc.prep(b, d); c = sc.near(q, w); return {} if sc.first(q, c) < 0 else sc.blockers(b, d, w)
    with pool() as ex: res = list(ex.map(one, jobs))
    bad = [(a[0], r) for a, r in zip(jobs, res) if r]
    for it in steps:
        if it.unit and it.unit.get("auto"): bad += blocked(sc, it.unit["steps"], None, allow)
    return bad
def part_ways(sc, steps, allow=()):
    """Splits a group step of which only some pieces are blocked, so that the clear ones are not marked down with the others."""
    jobs, have = [], []
    for k, it in enumerate(steps): jobs += [(k, q, b, d, np.array(sorted(have), np.int32), it.first[q] if it.first else None) for q, (b, d) in enumerate(it.moves)]; have = have + it.parts
    def one(a):
        k, q, b, d, w, fst = a; w = w[~np.isin(w, steps[k].parts)]
        if fst and fst[1] and sc.leg(b, fst[0], fst[1], w): return True
        qq = sc.prep(b, d, offset=fst[0] * fst[1] if fst else None); return sc.first(qq, sc.near(qq, w)) >= 0
    bad = {(j[0], j[1]) for j, r in zip(jobs, pmap(one, jobs)) if r}; out = []
    for k, it in enumerate(steps):
        lost = [q for q in range(len(it.moves)) if (k, q) in bad]
        if not lost: it.fam = "draft"; it.note = ""
        if lost and len(lost) < len(it.moves):
            for tag, g in (("b", lost), ("a", [q for q in range(len(it.moves)) if q not in lost])):
                x = Item(it.key + "~" + tag, [it.moves[q][0] for q in g], it.unit); x.moves = [it.moves[q] for q in g]; x.first = [it.first[q] for q in g] if it.first else None; x.note = it.note if tag == "b" else ""; x.fam = "draft, blocked" if tag == "b" else "draft"; x.hints = it.hints; out.append(x)
        else: out.append(it)
    print(f"  {len(jobs)} moves tested again, {len(bad)} blocked", flush=True); return out
def repair(sc, steps, bad, touch, centre, allow):
    """A move of a known order that is blocked as written: look for another straight way, or two moves, at the same place in the order."""
    from asm.solve import Solver
    out, have = [], []
    for it in steps:
        if it.unit and it.unit.get("auto"): it.unit["steps"] = repair(sc, it.unit["steps"], bad, touch, centre, allow)
        if any(b is it for b, _ in bad) and have:
            me = Item(it.key, it.bodies, None); rest = Item("rest", [list(have)]); S = Solver(sc, [me, rest], touch, (), centre, (), None, "", 0, allow); S.tried = {}; S.bad = set(); S.pr = {me.key: 0, "rest": 0}; S.adj = {me.key: set(), "rest": set()}; R = dict(S.items); new = []
            while True:
                todo = [x for x in R.values() if x.key != "rest"]
                if not todo: break
                x = todo[0]; m = S.free(x)
                if m: x.moves = [(b, d) for b, d, _ in m]; x.first = S.firsts(x, m); x.fam = m[0][2]
                else:
                    r = S.twoleg(R, lambda i, x=x: i is x)
                    if not r: new = None; break
                    x, legs = r; x.moves = [(b, d) for b, (d, _) in zip(x.bodies, legs)]; x.first = [a for _, a in legs]; x.fam = "two moves"
                new.append(x); R.pop(x.key); S.inR[x.parts] = False
            if new: [setattr(x, "unit", it.unit) for x in new]; out += new[::-1]
            else: out.append(it)
        else: out.append(it)
        have += it.parts
    return out
def methane_pump():
    """The pump builder's own order, if there is one (run/wip/tp_fuel/asm_steps.json; it is not part of this copy, and without it the order is searched like everywhere else). It gives travel directions; here the direction a part comes FROM is kept."""
    f = f"{ROOT}/run/wip/tp_fuel/asm_steps.json"
    if not os.path.exists(f): return None
    B = {}
    for e in json.load(open(f)):
        if not e.get("formed_in_place") and e["arrives"]: B.setdefault(e["bench"], []).append(e)
    sets = {k: frozenset(p for e in v for p in e["parts"]) for k, v in B.items()}
    def build(k):
        out = []
        for e in B[k]:
            sub = next((n for n, q in sets.items() if n != k and q == frozenset(e["parts"])), None); a = e["arrives"]; d = [-x for x in a[0]["dir"]]; fst = [[-x for x in a[1]["dir"]], a[1]["mm"]] if len(a) > 1 else None; key = re.sub(r"\d+", "#", e["parts"][0]) if len(e["parts"]) == 1 else "+".join(e["parts"][:1]) + "@set"
            unit_ = dict(auto=True, big=None, steps=build(sub), name=sub) if sub else None; p = out[-1] if out else None
            if p and not unit_ and p["key"] == key and len(e["parts"]) == 1 and not p["unit"] and bool(p["first"]) == bool(fst): p["bodies"].append(e["parts"]); p["moves"].append(e["parts"]); p["dirs"].append(d); fst and p["first"].append(fst); continue
            out.append(dict(key=key, bodies=[e["parts"]], moves=[e["parts"]], dirs=[d], first=[fst] if fst else None, note="", fam="builder's order", unit=unit_))
        return out
    return build("pump")
def from_script(file, prefix):
    """Order written down in a builder's own test script (calls of step(words, moving parts, fixed parts, way out, distance)): only its order and directions are taken, its sampled test is not."""
    src = open(file).read().replace("def step(", "def _their_step("); src = "\n".join(l for l in src.split("\n") if not l.startswith("json.dump(")); S = []; ok = lambda k: not plan.formed(prefix + k)
    def step(words, mov, fix, dir, dist, *a, **k):
        m, f = frozenset(filter(ok, mov)), frozenset(filter(ok, fix))
        if m and f and not m <= f: S.append((m, f, [float(x) for x in unit(dir)]))
        return True
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, file, "exec"), dict(step=step, __name__="order"))
    kind = lambda k: re.sub(r"\d+", "#", k); full = lambda k: prefix + k
    def one(keys, d, steps=None):
        K = sorted(keys); loose = steps is None and len({kind(k) for k in K}) == 1; b = [[full(k)] for k in K] if loose else [[full(k) for k in K]]
        return dict(key=full(kind(K[0])) if loose else full(K[0]) + "@set", bodies=b, moves=b, dirs=[d] * len(b), first=None, note="", fam="builder's order", unit=dict(auto=True, big=None, steps=steps) if steps else None)
    def build(T, end):
        """Steps that make the set T, looking only at what was written before step number end; None if the script does not say."""
        if len(T) == 1: return [one(T, [0, 0, 1.0])]
        t = next((i for i in range(end - 1, -1, -1) if S[i][0] | S[i][1] == T), None)
        if t is None:
            for m, f, d in S[:end]:                                            # one shown, its sisters the same way
                sis = {k for k in T if kind(k) in {kind(x) for x in m}}
                if m | f <= T and sis | f == T and len(f) == 1: return [one(f, [0, 0, 1.0]), one(sis, d)]
            return None
        m, f, d = S[t]; a = build(f, t) or [one(f, [0, 0, 1.0])]; sub = build(m, t) if len(m) > 1 else None; return a + [one(m, d, sub if sub and len(sub) > 1 else None)]
    top = max((s[0] | s[1] for s in S), key=len); return build(top, len(S))
KNOWN = dict(methane_pump=methane_pump, plug=lambda: from_script(f"{ROOT}/checks/assembly_plug.py", "pl_"), oxygen_pump=lambda: from_script(f"{ROOT}/checks/assembly_tp_lox.py", "to_"))
NICE = {"bearing": "Bearing", "wheel": "Turbine wheel", "pump wheel": "Pump wheel", "shaft": "Shaft with its sleeves", "scroll": "Scroll housing with its seat", "carrier": "Bearing holder", "stator": "Middle turbine vanes"}
def volumes(sc, R):
    for r in R:
        if r["unit"] and r["unit"].get("auto"): r["unit"]["big"] = r["unit"]["big"] or max(r["bodies"][0], key=lambda p: sc.P[sc.ix[p]]["volume"]); volumes(sc, r["unit"]["steps"])
    return R
def keep_only(R, want):
    """The order without parts that are not on this bench (any more): with fewer parts in the way every other move stays possible."""
    out = []
    for r in R:
        q = [k for k, b in enumerate(r["bodies"]) if any(p in want for p in b)]
        if not q: continue
        r = dict(r, bodies=[[p for p in r["bodies"][k] if p in want] for k in q], dirs=[r["dirs"][k] for k in q], first=[r["first"][k] for k in q] if r["first"] else None); r["moves"] = r["bodies"]
        if r["unit"] and r["unit"].get("auto"): r["unit"] = dict(r["unit"], steps=keep_only(r["unit"]["steps"], want), big=r["unit"]["big"] if r["unit"]["big"] in want else None); r["unit"] = r["unit"] if len(r["unit"]["steps"]) > 1 else None
        out.append(r)
    return out
def try_known(sc, id, parts, copy, allow, touch=None, centre=(0, 0)):
    """(steps, where the order came from) if a known order still works, else (None, why not)."""
    want = sorted(sc.ids[p] for p in parts); src = []
    if id in KNOWN: src.append(("the builder's order", KNOWN[id]))
    f = f"{DIR}/{id}.json"
    if os.path.exists(f): src.append(("the order found last time", lambda: json.load(open(f))))
    why = "no known order"
    for nm, get in src:
        R = get()
        if R is None: continue
        R = keep_only(R, set(want)); have = sorted(p for r in R for b in r["bodies"] for p in b)
        if have != want: why = f"{nm}: {len(set(want) - set(have))} parts new, {len(set(have) - set(want))} gone: {sorted(set(want) ^ set(have))[:6]}"; print(f"  [{id}] {why}", flush=True); continue
        st = unpack(sc, volumes(sc, R)); bad = blocked(sc, st, copy, allow)
        if bad and nm == "the builder's order": st = repair(sc, st, bad, touch, centre, allow); bad = blocked(sc, st, copy, allow)
        if not bad: return st, nm, []
        if nm == "the builder's order" and len({b.key for b, r in bad}) <= 60:       # keep the builder's order and name what is wrong in it
            F = []
            for b, r in bad:
                if any(set(f["parts"]) & {sc.ids[p] for p in b.parts} for f in F): continue
                b.fam = "blocked"; F.append(dict(unit=id, parts=[sc.ids[p] for p in b.parts], direction=[round(float(x), 2) for x in b.moves[0][1]], blocked_by=[dict(id=sc.ids[p], columns=v[0], height_mm=round(v[1], 1), at=v[2] if len(v) > 2 else None) for p, v in sorted(r.items(), key=lambda t: -t[1][0])][:8], left_with=None, clear_if_smaller_by_mm=margin(sc, b.moves[0][0], b.moves[0][1], list(r), b.first[0][0] * b.first[0][1] if b.first else None)))
            return st, nm, F
        why = f"{nm}: blocked at " + "; ".join(f"{b.key} by {[(sc.ids[p], v[0], round(v[1], 2)) for p, v in sorted(r.items(), key=lambda t: -t[1][0])[:3]]}" for b, r in bad[:12]); print(f"  [{id}] {why}", flush=True)
    return None, why, []
def keep(sc, id, steps):
    os.makedirs(DIR, exist_ok=True); json.dump(pack(sc, steps), open(f"{DIR}/{id}.tmp", "w")); os.replace(f"{DIR}/{id}.tmp", f"{DIR}/{id}.json")
