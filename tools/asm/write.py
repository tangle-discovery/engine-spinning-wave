"""Turns the solved benches into the step list of out/assembly.json: places what is formed in place, tests every move a second time on another, finer grid, and writes the plain words."""
import re, math, collections, numpy as np
from asm.core import *
from asm import plan
GRID2 = dict(step=0.25, twist=41.0)
def low(n): return n if re.match(r"[A-Z]{2}|[A-Z]-", n) else n[0].lower() + n[1:]
def strip(n): return re.sub(r", (?:length|weld)$", "", re.sub(r"\s+(?:number\s+)?\d+(?=,|$| )", "", n))
def common(sc, ps):
    n = list(dict.fromkeys(strip(sc.P[p]["name"]) for p in ps))
    if len(n) == 1: return n[0]
    w = [x.replace(",", " ,").split() for x in n]; k = 0
    while all(len(x) > k for x in w) and len({x[k] for x in w}) == 1: k += 1
    e = 0
    while all(len(x) > k + e for x in w) and len({x[-1 - e] for x in w}) == 1: e += 1
    a, b = " ".join(w[0][:k]).replace(" ,", ","), " ".join(w[0][len(w[0]) - e:]).replace(" ,", ",") if e else ""
    r = (a + " " + b).strip(" ,"); return r[0].upper() + r[1:] if len(r) > 3 else n[0]
def many(n, k): return n if k == 1 else f"{n}, {k} pieces"
class Writer:
    def __init__(s, sc, J, sol, touch): s.sc, s.J, s.sol, s.touch = sc, J, sol, touch; s.n = 0; s.subs = []; s.of = {}; s.warn = []; s.shut = []; s.tests = 0; s.stat = collections.Counter(); s.worst = {}
    def ids(s, ps): return [s.sc.ids[p] for p in ps]
    def bench(s, id):
        j = s.J[id]; steps, form, faults = s.sol[id]; return s.seq(steps, form, j, id, j.name)
    def seq(s, steps, form, j, id, name):
        """One bench in building order. Returns its steps; numbers run through the whole engine."""
        sc = s.sc; solid = [p for it in steps for p in it.parts]; scope = np.array(sorted(solid + form)); pos = {p: k for k, it in enumerate(steps) for p in it.parts}; cp = lambda p: j.copy.get(p, ("",)) if j.parts and p in j.copy else ("",); multi = len(set(j.copy.values())) > 1 if j.id != "engine" else False
        world = (lambda b: scope[[cp(int(p)) == cp(b[0]) for p in scope]]) if multi else (lambda b: scope)
        # what would stand in each body's way if everything were there
        jobs = [(k, q, b, d) for k, it in enumerate(steps) for q, (b, d) in enumerate(it.moves)]
        def way(a):
            k, q, b, d = a; it = steps[k]; fst = it.first[q] if it.first else None; off = fst[0] * fst[1] if fst else None; w = world(b); w = w[~np.isin(w, it.parts)]; r = set(sc.blockers(b, d, w, offset=off))
            if fst: r |= set(sc.leg(b, fst[0], fst[1], w))
            return r
        W = dict(zip([(a[0], a[1]) for a in jobs], pmap(way, jobs)))
        # what is formed in place comes when the parts it joins are there and everything has passed that it would block
        fpos = {}; decl = {f: [sc.ix[t] for t in sc.P[f]["touches"] if t in sc.ix] for f in form}
        for f in form: t = [pos[q] for q in decl[f] if q in pos] or sorted(pos[q] for q in s.touch.get(f, ()) if q in pos)[:2]; fpos[f] = max(t + [k for (k, q), w in W.items() if f in w]) if t else len(steps) - 1
        if id == "engine":                                                      # all wiring is laid when everything that carries it is there
            for f in form:
                if sc.ids[f].startswith("hw_") and not re.search(r"_wire\d*$", sc.ids[f]) or sc.ids[f].startswith(("hw_left_", "hw_right_")): fpos[f] = len(steps) - 1
        for _ in range(4):
            for f in form: fpos[f] = max([fpos[f]] + [fpos[q] for q in decl[f] if q in fpos])
        G = collections.defaultdict(list)
        for f in form: G[re.sub(r"\d+", "#", j.key.get(f, sc.ids[f]))].append(f)
        slots = collections.defaultdict(list); dep = lambda g: max([0] + [1 + dep2(q) for f in g for q in decl[f] if q in fpos and q not in g]); dep2 = lambda f, d=0: 0 if d > 5 else max([0] + [1 + dep2(q, d + 1) for q in decl[f] if q in fpos and q != f])
        for k, g in G.items():
            if len({fpos[f] for f in g}) > 1 and j.id == "engine":
                for v in sorted({fpos[f] for f in g}): slots[v].append((max(dep2(f) for f in g if fpos[f] == v), k, [f for f in g if fpos[f] == v]))
            else: slots[max(fpos[f] for f in g)].append((max(dep2(f) for f in g), k, g))
        have = []; J2 = []                                                         # second test of every move, against exactly what is there at that moment
        for k, it in enumerate(steps):
            pr = np.array(sorted(have), np.int32); J2 += [(k, it, b, d, it.first[q] if it.first else None, pr) for q, (b, d) in enumerate(it.moves)]; have += it.parts + [f for _, _, g in slots.get(k, []) for f in g]
        def prove(a):
            k, it, b, d, fst, pr = a; w = pr[np.isin(pr, world(b))]; w = w[~np.isin(w, it.parts)]; r = {}
            if fst: off = fst[0] * fst[1]; r.update(sc.leg(b, fst[0], fst[1], w, twist=GRID2["twist"])); r.update(sc.blockers(b, d, w, offset=off, twist=GRID2["twist"]))
            else: r = sc.blockers(b, d, w, **GRID2)
            v = sc.verts(b) @ d; far = (np.concatenate([(sc.c[w] @ d) + (sc.half[w] @ np.abs(d)), [v.min()]]).max() - v.min()) if len(w) else 60.0; near = [t for p in b for t in s.touch.get(p, ()) if t in set(pr.tolist())]; h = max([float(sc.c[t] @ d + sc.half[t] @ np.abs(d)) for t in near], default=v.max()) - v.min()
            return r, float(max(far, 1.0)), float(h)
        s.Rk = collections.defaultdict(list) if not hasattr(s, "Rk") else s.Rk
        for a, r in zip(J2, pmap(prove, J2)): s.Rk[id, a[0]].append(r)
        there = {}; h2 = []
        for k, it in enumerate(steps):
            h2 += it.parts
            for _, _, g in sorted(slots.get(k, []), key=lambda t: (t[0], t[1])):
                for f in g: there[f] = list(h2)
                h2 += g
        ff = list(there); s.open = getattr(s, "open", {}); s.open.update(zip(ff, pmap(lambda f: seen(sc, f, there[f]), ff)))
        out = []; have = set(); stepof = {}
        def add(e, ps):
            s.n += 1; e["n"] = s.n; e["bench"] = id; stepof.update({p: s.n for p in ps}); have.update(ps); out.append(e)
            for p in ps: s.of.setdefault(sc.ids[p], s.n)
        for k, it in enumerate(steps):
            sub = None
            if it.unit and it.unit.get("job") in getattr(s, "built", {}): sub = s.built[it.unit["job"]]                      # the other copies come in a later step
            elif it.unit and it.unit.get("job"): s.built = getattr(s, "built", {}); sub = s.built[it.unit["job"]] = s.sub(it.unit["job"], s.J[it.unit["job"]].name, s.bench(it.unit["job"]), it.parts, id)
            elif it.unit and it.unit.get("auto"): nm = sc.P[it.unit["big"]]["name"]; aid = f"{id}_{sc.ids[it.unit['big']]}_set"; sub = s.sub(aid, f"{nm} with the parts it carries", s.seq(it.unit["steps"], [], type(j)(aid, nm), aid, nm), it.parts, id)
            e = s.solid_step(it, k, steps, W, have, stepof, world, sub, j, id); add(e, it.parts)
            for _, key, g in sorted(slots.get(k, []), key=lambda t: (t[0], t[1])): add(s.formed_step(g, have, stepof, decl), g)
        if s.J.get(id) and not steps:
            for _, key, g in sorted(x for v in slots.values() for x in v): add(s.formed_step(g, have, stepof, decl), g)
        return out
    def sub(s, id, name, steps, parts, parent): s.subs.append(dict(id=id, name=name, copies=None, parent=parent, steps=steps, parts=len(parts))); return s.subs[-1]
    def seats(s, ps, have, stepof): q = {t for p in ps for t in s.touch.get(p, ()) if t in have and t not in ps}; return sorted(q, key=lambda t: (-s.sc.P[t]["volume"]))
    def solid_step(s, it, k, steps, W, have, stepof, world, sub, j, id):
        sc = s.sc; ps = it.parts; s.now = list(have); seat = s.seats(ps, have, stepof); present = np.array(sorted(have), np.int32); bad = []; cols = 0
        R = s.Rk[id, k]
        far = max(r[1] for r in R); size = float(np.ptp(sc.verts(it.moves[0][0]), axis=0).max()); travel = round(min(max(far, 30.0), max(40.0, 15 + max(r[2] for r in R), 0.8 * size)), 1); hit = {}
        for r, _, _ in R:
            for p, v in r.items(): hit[p] = max(hit.get(p, (0,)), v)
        s.tests += len(R); how = "sub-assembly arrives" if it.unit else "screws in" if plan.THREADED.search(sc.ids[ps[0]]) and not re.search(r"washer|_cap$|_plug$|union", sc.ids[ps[0]]) else "slides in"
        later = sorted({stepof_k for q in range(len(it.moves)) for p in W[(k, q)] for stepof_k in [next((m for m in range(k + 1, len(steps)) if p in s.setof(steps[m])), None)] if stepof_k is not None}); closes = sorted({stepof[p2] for (m, q), w in W.items() if m < k and w & set(ps) for p2 in steps[m].parts if p2 in stepof})
        if it.unit and it.unit.get("job"): nm = s.J[it.unit["job"]].name; title = f"{nm}: {'arrives as one body' if len(it.bodies) == 1 else str(len(it.bodies)) + ' finished bodies arrive'}"
        elif it.unit and it.unit.get("auto"): nm = sub["name"]; title = f"{nm}: arrives as one body"
        elif it.unit: nm = common(sc, [it.bodies[0][0], it.bodies[0][-1]]) if len(it.bodies[0]) > 1 else common(sc, ps); w = (plan.bought(sc.ids[ps[0]]) or ("", "unit"))[1]; nm = nm if w.split()[-1] in nm.lower() else f"{nm} {w}"; title = many(nm, len(it.bodies)) + ("" if "tube with" in nm else ", bought complete")
        else: nm = common(sc, [max(b, key=lambda p: sc.P[p]["volume"]) for b in it.bodies]); title = ("Screw in: " if how == "screws in" else "Start with: " if not have else "Put in: ") + many(low(nm), len(it.bodies))
        if any(len(b) > 1 for b in it.bodies) and not it.unit: title += " with " + many(low(common(sc, [p for b in it.bodies for p in b if p != max(b, key=lambda q: sc.P[q]["volume"])])), 1)
        why = []
        if not have: why.append("Everything else on this bench is built up on it.")
        elif seat: why.append(f"It sits on the {low(strip(sc.P[seat[0]]['name']))}, which is already there.")
        else: why.append("It is held in place until the next parts take hold of it."); s.warn.append(dict(kind="nothing to rest on yet", parts=s.ids(ps)[:4]))
        if later: L = steps[later[0]]; why.append(f"Once the {low(s.label(L))} is on, its way in is shut.")
        elif closes: a = next(x for x in range(k) if stepof.get(steps[x].parts[0]) == closes[0]); why.append(f"It closes the way to the {low(s.label(steps[a]))}, so that had to go in first.")
        rv = lambda v: [round(float(x), 3) for x in v]; way2 = lambda d, a: [rv(a[0] * a[1] + d * travel), rv(a[0] * a[1]), [0, 0, 0]]; moves = [dict(parts=s.ids(b), **{"from": [round(float(x), 4) for x in d]}, **(dict(path=way2(d, it.first[q])) if it.first else {})) for q, (b, d) in enumerate(it.moves)]; d0 = it.moves[0][1]; one = all(d @ d0 > 0.9999 for _, d in it.moves) and (not it.first or all(a[0] @ it.first[0][0] > 0.9999 and a[1] == it.first[0][1] for a in it.first))
        if it.fault or (hit and it.note != "springs"): res, ok = "BLOCKED", False
        elif it.note == "springs": res, ok = "springs", None
        else: res, ok = "clear", True
        s.stat[res] += len(ps); s.stat["steps_" + res] += 1
        for p in ps: s.worst[p] = max(s.worst.get(p, 0), {"clear": 1, "springs": 2, "BLOCKED": 3}[res])
        clear = dict(result=res, whole_travel_covered=True, columns_mm=[STEP, GRID2["step"]], tested_against=int(len(present)))
        if res == "springs": clear["note"] = "In truth this part stretches, squeezes, springs open or has its wire ends bent to get past its neighbour. The model moves it stiffly, so it passes through: " + ", ".join(s.ids(hit)[:4]) + "." if hit else "In truth this part springs open a little on its way."
        if res == "BLOCKED": clear["blocked_by"] = [dict(id=sc.ids[p], columns=int(v[0]), mm=round(float(v[1]), 1)) for p, v in sorted(hit.items(), key=lambda t: -t[1][0])][:6]
        if it.unit and it.unit.get("bought"): clear["note"] = "The nuts were pushed on to the tube before it was bent, so they come with it." if "tube with" in nm else "Bought complete: how the pieces inside it get together is not shown."
        if how == "screws in": clear["note"] = "Tested as a straight pull along the thread; the turning of its head was not tested."
        e = dict(n=0, title=title, parts=s.ids(ps), **{"from": moves[0]["from"]}, travel_mm=travel, travel_to_free_mm=round(far, 1), seats_on=s.ids(seat[:12]), needs=sorted({stepof[q] for q in seat} | set(closes)), how=how, why_now=" ".join(why), clear=s.words(it, res, hit), proof=clear)
        if not one: e["moves"] = moves
        if it.first: D = max(a[1] for a in it.first); e["path"] = moves[0]["path"]; clear["note"] = (clear.get("note", "") + f" Two straight moves: in along the first, then {round(D, 1)} mm along the second; both were tested over their whole length.").strip()
        if len(closes): e["closes_the_way_to"] = closes[:20]
        if sub: e["subassembly"] = sub["id"]; sub["copies"] = (sub["copies"] or 0) + len(it.bodies); sub["arrives_in_step"] = None; s.arr = getattr(s, "arr", []); s.arr.append((sub, e))
        return e
    def under_bend(s, it, hit):
        """A joint bolt that sits under its own pipe's bend: how far can it be drawn out, and how far would it have to be?"""
        sc = s.sc; m = re.match(r"ln_j_\w+_bolt\d+$", sc.ids[it.parts[0]])
        if not m: return None
        room, need, who = 1e9, 0, None; w = np.array([p for p in s.now if re.match(r"ln_\w*?(pipe\d*|tee|_y|weld\d*|collar\d|bellows|braid)$|ln_y$", sc.ids[p])], np.int32)
        for b, _ in it.moves:
            a = sc.axis(b[0]); o = np.asarray(sc.P[b[0]]["inst"][1], float)[:3, 3] @ a; g = o - (sc.verts(b) @ a).min(); r = sc.leg(b, a, float(g) + 0.4, w)
            if not r: return None
            x = min(r, key=lambda p: r[p][1]); need = float(g)
            if r[x][1] < room: room, who = r[x][1], x
        return f"With the pipe in place it can be drawn out only {room:.1f} mm before it meets the {low(strip(sc.P[who]['name']))}; its shank is {need:.1f} mm long."
    def words(s, it, res, hit):
        """The result as one plain phrase."""
        if res == "clear": return "clear"
        if res == "springs": return "springs into place: not tested as a stiff body"
        for a, b in plan.SCREW_PAIRS:
            if hit and any(a.search(s.sc.ids[p]) or b.search(s.sc.ids[p]) for p in it.parts) and all(a.search(s.sc.ids[p]) or b.search(s.sc.ids[p]) or any(x.search(s.sc.ids[p]) for x, y in plan.SCREW_PAIRS) or any(y.search(s.sc.ids[p]) for x, y in plan.SCREW_PAIRS) for p in hit): return "not proven: it goes in turning along the thread or teeth of its partner, and a straight shift cannot test that."
        ids = [s.sc.ids[p] for p in it.parts]; why = next((w for rx, w in plan.CONFIRMED if all(rx.search(i) for i in ids)), None)
        if why: return "FAULT: does not pass. " + why
        pb = s.under_bend(it, hit)
        if pb: return "FAULT: does not pass. " + pb
        return "not proven: in this order it is blocked by the " + " and the ".join(dict.fromkeys(low(strip(s.sc.P[p]["name"])) for p, _ in sorted(hit.items(), key=lambda t: -t[1][0])[:2])) + "." if hit else "not proven: blocked in this order."
    def setof(s, it):
        if not hasattr(it, "_set"): it._set = set(it.parts)
        return it._set
    def label(s, it):
        if it.unit and it.unit.get("job"): return s.J[it.unit["job"]].name
        if it.unit and it.unit.get("auto"): return s.sc.P[it.unit["big"]]["name"]
        return common(s.sc, [max(b, key=lambda p: s.sc.P[p]["volume"]) for b in it.bodies])
    def formed_step(s, g, have, stepof, decl):
        sc = s.sc; why = plan.formed(sc.ids[g[0]]); seat = s.seats(g, have, stepof); must = sorted({q for f in g for q in decl[f] if q in have}, key=lambda q: -sc.P[q]["volume"]) or seat; c = list(have)
        op = [s.open.get(f, 1.0) for f in g]
        for f, o in zip(g, op):
            if o < 0.05: s.shut.append(dict(id=sc.ids[f], open_share=round(o, 3)))
        s.stat["formed"] += len(g); s.stat["steps_formed"] += 1; a = [low(strip(sc.P[q]["name"])) for q in must]; a = list(dict.fromkeys(a))[:2]
        return dict(n=0, title="Formed in place: " + many(low(common(sc, g)), len(g)), parts=s.ids(g), **{"from": [0, 0, 1]}, travel_mm=0, seats_on=s.ids(seat[:12]), needs=sorted({stepof[q] for q in must}), how="formed in place",
                    why_now=("It holds on to the " + " and the ".join(a) + ", so " + ("both have" if len(a) > 1 else "that has") + " to be there first.") if a else "The parts round it are there.", clear="not a stiff body: formed in place", proof=dict(result="not a stiff body", note=f"This is {why}. It does not arrive along a line, so there is no travel to test.", smallest_open_share=round(min(op), 2)))
