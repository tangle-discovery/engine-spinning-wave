"""python tools/assembly.py [unit ...] [--fast]   How the whole engine can go together, step by step, with proof that no step passes through a part already fitted.
Reads the finished solids in out/_cache, writes out/assembly.json, checks/assembly_check.json and run/wip/assembly/faults_found.json. With unit names (asm/plan.py): only those benches, printed, nothing written.
Order: tools/asm/solve.py takes the engine apart, the reverse is the build order. Proof: tools/asm/core.py. Words and preferences: tools/asm/plan.py."""
import faulthandler, signal; faulthandler.register(signal.SIGUSR1)
import contextlib, math, sys, os, re, json, time, pickle, hashlib, collections, numpy as np
import buildmod, check
from common import ROOT, kind_of
from asm.core import *
from asm import plan, solve, recipes
from asm.solve import Item, Solver
WIP = f"{ROOT}/run/wip/assembly"; OUT = os.environ.get("ASM_OUT", "")      # ASM_OUT: write the two result files there instead (trial run)
def touching(P):
    """{part index: {touching part indices}} at 0.05 mm, from the pair store of tools/check.py; missing pairs are measured."""
    import multiprocessing as mp
    B = np.array([p["bbox"] for p in P]); ids = [p["id"] for p in P]; h = [hashlib.sha1(p["v"].tobytes() + p["f"].tobytes()).hexdigest()[:16] for p in P]; pairs = []
    for i in range(len(P)): k = np.where(np.all(B[i, :3] - 0.5 <= B[i + 1:, 3:], 1) & np.all(B[i, 3:] + 0.5 >= B[i + 1:, :3], 1))[0] + i + 1; pairs += [(i, int(j)) for j in k]
    Cc = {}
    for f in (check.CACHE, f"{WIP}/pairs.json"):
        try: Cc.update({k: v for k, v in json.load(open(f)).items() if k != "method"})
        except Exception: pass
    todo = [q for q in pairs if h[q[0]] + h[q[1]] not in Cc and h[q[1]] + h[q[0]] not in Cc]; new = {}
    if todo:
        ix = {n: k for k, n in enumerate(ids)}
        with mp.get_context("fork").Pool(WORKERS, check._init, ({p["id"]: p for p in P},)) as pool_:
            for a, b, *r in pool_.imap_unordered(check._pair, [(ids[a], ids[b]) for a, b in todo], chunksize=24): new[h[ix[a]] + h[ix[b]]] = r
        try: old = json.load(open(f"{WIP}/pairs.json"))
        except Exception: old = {}
        old.update(new); json.dump(old, open(f"{WIP}/pairs.tmp", "w")); os.replace(f"{WIP}/pairs.tmp", f"{WIP}/pairs.json"); Cc.update(new)
    T = collections.defaultdict(set); over = collections.defaultdict(set)
    for a, b in pairs:
        r = Cc.get(h[a] + h[b]) or Cc.get(h[b] + h[a])
        if r and r[2] is not None and r[2] <= 0.05: T[a].add(b); T[b].add(a)
        if r and r[0]: over[a].add(b); over[b].add(a)
    return T, over, len(todo)
class Job:
    """One bench: the parts put together there, in solid steps plus what is formed in place."""
    def __init__(s, id, name, parent="engine", centre=(0, 0), order=(), dirs=()): s.id, s.name, s.parent, s.centre, s.order, s.dirs = id, name, parent, centre, order, dirs; s.parts = []; s.copy = {}; s.kids = []; s.key = {}; s.hints = []
def divide(sc, touch):
    """Which bench does each part belong to?"""
    J = {"engine": Job("engine", "The whole engine", None, order=plan.ENGINE_ORDER)}
    for u in plan.UNITS: J[u["id"]] = Job(u["id"], u["name"], u["parent"], u["centre"], u["order"], u["dirs"])
    rest = []
    for i, id in enumerate(sc.ids):
        for u in plan.UNITS:
            m = u["rx"].match(id)
            if m:
                j = J[u["id"]]; j.parts.append(i); j.copy[i] = m.groups() or ("",); q = list(id)
                for g in range(1, (m.lastindex or 0) + 1): q[m.start(g):m.end(g)] = ["*"] + [""] * (m.end(g) - m.start(g) - 1)
                j.key[i] = "".join(q); break
        else: rest.append(i)
    # pipe runs joined by welds
    up = {i: i for i in rest}
    def root(a):
        while up[a] != a: a = up[a]
        return a
    ln = [i for i in rest if sc.ids[i].startswith("ln_")]
    for i in ln:
        n = sc.ids[i]
        if re.search(r"_weld\d*$", n):
            for q in touch[i]:
                if q in up and sc.ids[q].startswith("ln_") and re.search(r"flange$|pipe\d*$|_tee$|_y$|collar\d*$|bellows$|_lip\d$", sc.ids[q]): up[root(q)] = root(i)
        if re.search(r"_(bellows|braid)$|_rod\d(_nut\d)?$", n):
            for q in touch[i]:
                if q in up and re.search(r"_x?s?w_|_collar|_rod", sc.ids[q]) and sc.ids[q][:5] == n[:5]: up[root(q)] = root(i)
        if n.endswith("_seal") and n[:-4] + "flange" in sc.ix and sc.ix[n[:-4] + "flange"] in up: up[root(i)] = root(sc.ix[n[:-4] + "flange"])
    G = collections.defaultdict(list)
    for i in ln: G[root(i)].append(i)
    for g in G.values():
        if len(g) < 3: continue
        nm = [sc.ids[i] for i in g]; t = next(((a, b) for a, b in plan.SPOOLS if any(n.startswith(a) for n in nm)), None); id = "spool_" + (t[0][3:] if t else sc.ids[min(g)][3:]); j = J[id] = Job(id, t[1] if t else "Pipe", order=[re.compile(x) for x in ("flange", "pipe|tee|_y$|collar", "bellows", "seal", "rod", "nut")]); j.parts = g; j.copy = {i: ("",) for i in g}
        j.key = {i: sc.ids[i] for i in g}; A = dedupe([a * q for i in g if sc.ids[i].endswith("flange") for a in [sc.axis(i)] for q in (1, -1)]); j.hints = dedupe(A + [a + b for a in A for b in A if np.linalg.norm(a + b) > 0.3] + [np.array([math.cos(math.radians(k)), math.sin(math.radians(k)), z]) for z in (0, 0.5, -0.5) for k in range(0, 360, 30)] + ([plan.HINTS[id]] if id in plan.HINTS else [])); rest = [i for i in rest if i not in set(g)]
    e = J["engine"]; e.parts = rest; e.key = {i: sc.ids[i] for i in rest}; e.copy = {i: ("",) for i in rest}
    for j in list(J.values()):
        if not j.parts and j.id != "engine": del J[j.id]
        elif j.parent: J[j.parent].kids.append(j)
    return J
def items(sc, j):
    """Steps to be ordered on this bench (stiff bodies) and what is formed in place there."""
    B = collections.OrderedDict(); form = []; ids = set(j.key.values())
    for i in j.parts:
        k = j.key[i]
        if plan.formed(sc.ids[i]): form.append(i); continue
        b = plan.bought(sc.ids[i]); key = b[0] if b else sc.ids[i]
        if key.endswith("w") and re.search(r"\dw$", key) and key[:-1] in sc.ix: key = key[:-1]
        B.setdefault((key, bool(b)), []).append(i)
    n = collections.Counter(re.sub(r"\d+", "#", j.key[g[0]]) for g in B.values()); I = collections.OrderedDict(); many = len(set(j.copy.values())) > 1
    for (key, bt), g in B.items():
        k = j.key[max(g, key=lambda p: sc.P[p]["volume"])]; kk = re.sub(r"\d+", "#", k); k = kk if plan.SMALL.search(k) or n[kk] >= 3 * len(set(j.copy.values())) else k
        I.setdefault(k + ("@bought" if bt else ""), []).append(g)
    out = [Item(k, b, dict(bought=True) if k.endswith("@bought") else None) for k, b in I.items()]
    for c in j.kids:
        g = collections.defaultdict(list)
        for p, q in c.copy.items(): g[q].append(p)
        it = Item(c.id + "@", list(g.values()), dict(job=c.id)); it.hints = c.hints; out.append(it)
    return out, form, many
def solve_job(sc, j, touch, log=True):
    """Known order first (every move proven again); search only if that fails. Results are kept by the hash of the solids."""
    its, form, many = items(sc, j); allp = [p for it in its for p in it.parts]; t = time.time(); cp = {p: j.copy.get(p) for p in allp} if many else None
    f = f"{WIP}/faults/{j.id}.json"; os.makedirs(os.path.dirname(f), exist_ok=True); key = hashlib.sha1((open(f"{HERE}/solve.py").read() + open(f"{HERE}/core.py").read() + "".join(o.pattern for o in j.order) + "".join(sorted(sc.ids[p] + sc.hash[p] for p in allp))).encode()).hexdigest(); faults = []; src = ""
    try: old = json.load(open(f))
    except Exception: old = {}
    if old.get("key") == key and old["faults"]: steps = recipes.unpack(sc, old["steps"]); faults = old["faults"]; src = "faults unchanged since the last run"      # same solids, same faults: do not search again
    else:
        steps, src, faults = recipes.try_known(sc, j.id, allp, cp, plan.SCREW_PAIRS, touch, j.centre)
        if steps is None or any((f.get("clear_if_smaller_by_mm") or 9) > 1 for f in faults):      # near misses would be near misses in any order
            known = (steps, faults, src); S = Solver(sc, its, touch, j.order, j.centre, j.dirs, cp, j.name, 0, plan.SCREW_PAIRS); steps = S.go(); faults = S.faults; src = "searched"
            if known[0] is not None and len(known[1]) <= len(faults): steps, faults, src = known
            if not faults and src == "searched": recipes.keep(sc, j.id, steps)
        json.dump(dict(key=key, faults=faults, steps=recipes.pack(sc, steps) if faults else None), open(f, "w"))
    byid = {p: x for x in faults for p in x["parts"]}
    def mark(st):
        for it in st:
            it.fault = byid.get(sc.ids[it.parts[0]]) if it.fam == "blocked" else None
            if it.unit and it.unit.get("auto"): mark(it.unit["steps"])
    mark(steps)
    if log: print(f"[{j.id}] {len(allp)} solid parts in {len(its)} groups -> {len(steps)} steps ({src}), {len(form)} formed in place, {len(faults)} faults, {time.time()-t:.0f}s", flush=True)
    return steps, form, faults
DRAFT = "--search" not in sys.argv      # default: known orders and the hand order of plan.py; --search: the slow full search for the engine too
def stamp(sc, ps): return hashlib.sha1((open(f"{HERE}/plan.py").read() + open(f"{HERE}/draft.py").read() + "".join(sorted(sc.ids[p] + sc.hash[p] for p in ps))).encode()).hexdigest()
def same(sc, ps):
    """Was the engine order kept from the last run made for exactly these solids?"""
    try: return open(f"{WIP}/draft_engine.key").read() == stamp(sc, ps)
    except FileNotFoundError: return False
def draft_job(sc, j, touch):
    """For a first version: the known order, or the last result however it stands, or the preferred order with its blocked steps marked."""
    its, form, many = items(sc, j); allp = [p for it in its for p in it.parts]; cp = {p: j.copy.get(p) for p in allp} if many else None; want = sorted(sc.ids[p] for p in allp)
    st, src, fa = recipes.try_known(sc, j.id, allp, cp, plan.SCREW_PAIRS, touch, j.centre)
    try: alt = json.load(open(f"{WIP}/faults/{j.id}.json"))
    except FileNotFoundError: alt = {}
    if st and fa and alt.get("steps") and len(alt["faults"]) < len(fa) and sorted(p for r in alt["steps"] for b in r["bodies"] for p in b) == want: return recipes.unpack(sc, alt["steps"]), form, []      # the searched order has fewer blocked steps than the builder's
    if st: return st, form, fa
    for f in (f"{WIP}/recipes/{j.id}.json", f"{WIP}/draft_{j.id}.json" if j.id != "engine" or same(sc, allp) else "-", f"{WIP}/faults/{j.id}.json"):
        try: R = json.load(open(f)); R = R["steps"] if isinstance(R, dict) else R; R = recipes.keep_only(R or [], set(want))
        except FileNotFoundError: continue
        if sorted(p for r in R for b in r["bodies"] for p in b) == want: st = recipes.unpack(sc, R); return st, form, []
    S = Solver(sc, its, touch, j.order, j.centre, j.dirs, cp, j.name, 0, plan.SCREW_PAIRS)
    from asm.draft import draft
    print(f"[{j.id}] drafting {len(its)} steps", flush=True); st = draft(S, int(os.environ.get("ROUNDS", "1" if j.id == "engine" else "5"))); j.id == "engine" and open(f"{WIP}/draft_engine.key", "w").write(stamp(sc, allp)); (not any("blocked" in it.fam and it.note != "springs" for it in st)) and recipes.keep(sc, j.id, st); json.dump(recipes.pack(sc, st), open(f"{WIP}/draft_{j.id}.json", "w")); return st, form, []
def show(sc, steps, faults, ind=1):
    for it in steps:
        d = it.moves[0][1]; print("  " * ind + f"{it.key} x{len(it.bodies)} from {np.round(d,2).tolist()} [{it.fam}]" + (f" last leg from {np.round(it.first[0][0],2).tolist()} {it.first[0][1]} mm" if it.first else "") + (" FAULT" if it.fault else ""))
        if it.unit and it.unit.get("auto"): show(sc, it.unit["steps"], [], ind + 2)
    for x in faults: print("  " * ind + "FAULT", x["parts"][:4], "out along", x["direction"], "blocked by", [(b["id"], b["columns"], b["height_mm"], b["at"]) for b in x["blocked_by"]][:4], "left", x["left_with"])
NOTE = ("Order in which the parts of this display model can geometrically go together, found by a computer search and shown as an animation. It is not a manufacturing or assembly instruction. "
        "'from' is the direction a body ARRIVES FROM (unit vector, model axes); it starts at its final place + from * travel_mm and moves straight in. 'path' (if any) lists offsets from the final place when two straight moves are needed; 'moves' (if any) gives each piece of a group its own direction. "
        "Step numbers run through all benches in order. 'clear' is the result in words, 'proof' the details. Parts whose clear is 'not a stiff body' are formed in place and must fade in, not fly in.")
G1 = "0.12 to 0.35 mm, coarser for bodies wider than about 190 mm (up to about 0.8 mm)"; G2 = "0.25 mm, turned by 24 degrees against the first; for steps with two moves the first grid spacing is used again, turned"
LIMITS = dict(method="Columns along the travel, exact along it; every surface of every part already there is compared with the lowest surface of the moving body, out to free space, so no moment of the travel is left out.", first_grid=G1, second_grid=G2,
        sideways_shrink_mm=TOL, along_travel_mm=TOLZ, footprint_ignored_mm2=AREA, cannot_see=["a clash smaller across than the column spacing and under the ignored footprint", "tilting or turning on the way in: every move is a pure straight shift", "the turning circle of screw heads and spanners, and whether a hand or a tool can reach",
        "whether soft parts (rings, seals, clips) really stretch far enough"])
def main():
    from slot import slot
    from asm.write import Writer
    from common import log_event
    t = time.time(); P, _ = buildmod.load(); sc = Scene(P)
    with contextlib.nullcontext() if os.environ.get("ASM_NOSLOT") else slot():
        touch, sc.over, nt = touching(P); J = divide(sc, touch); print(f"{len(P)} parts, {nt} contacts measured now, {len(J)} benches, {time.time()-t:.0f}s", flush=True); sol = {}
                
        for id, j in sorted(J.items(), key=lambda x: x[0] == "engine"): sol[id] = solve_job(sc, j, touch, False) if not DRAFT else draft_job(sc, j, touch)
        if "--orders" in sys.argv: return 0
        w = Writer(sc, J, sol, touch); steps = w.bench("engine")
        for sub, e in getattr(w, "arr", []): sub["arrives_in_step"] = sub["arrives_in_step"] or e["n"]; sub.setdefault("arrives_in_steps", []).append(e["n"])
    faults = [f for _, _, fa in sol.values() for f in fa]; missing = sorted(set(sc.ids) - set(w.of)); W3 = collections.Counter(w.worst.values()); moving = sum(W3.values()); allsteps = steps + [e for b in w.subs for e in b["steps"]]; bad = [e for e in allsteps if e["proof"]["result"] == "BLOCKED"]; nr = [dict(kind="blocked", step=e["n"], title=e["title"], blocked_by=e["proof"].get("blocked_by")) for e in bad if not any(set(f["parts"]) & set(e["parts"]) for f in faults)]
    doc = dict(units="mm", note=NOTE, status="The order on the engine is a hand order, corrected once by the test; it is not a full search. Steps marked not proven are blocked in this order; another order may free them. Steps marked FAULT were looked at one by one." if DRAFT else "searched", subassemblies=w.subs, steps=steps, assembly_step=w.of, proof=LIMITS)
    label = lambda e: "FAULT: does not pass" if e["clear"].startswith("FAULT") else "not proven" if e["clear"].startswith("not proven") else "springs into place" if e["clear"].startswith("springs") else "formed in place" if e["clear"].startswith("not a stiff") else "clear"
    order_ = ["formed in place", "clear", "springs into place", "not proven", "FAULT: does not pass"]; own = {}; rank_ = {}
    for e in allsteps:
        for p in e["parts"]: rank_[p] = max(rank_.get(p, 0), order_.index(label(e)))
        for p in e["parts"]:
            if w.of.get(p) == e["n"]: own[p] = label(e)
    tally = lambda it: (lambda c: {k: c[k] for k in order_})(collections.Counter(it))
    counts = dict(steps=tally(label(e) for e in allsteps), parts_by_own_step=tally(own.values()), parts_by_worst_step=tally(order_[v] for v in rank_.values()), meaning="steps: every step once. parts_by_own_step: every part once, by the step in which it is itself put in. parts_by_worst_step: every part once, by the worst step among its own and those that carry it as part of a finished body.")
    chk = dict(counts=counts, fault_list=[dict(step=e["n"], bench=e["bench"], title=e["title"], pieces=len(e["parts"]), why=e["clear"]) for e in allsteps if label(e).startswith("FAULT")], passed=not (bad or missing or faults), draft=DRAFT, steps_failed=len(bad), failed_steps=[dict(step=e["n"], bench=e["bench"], title=e["title"], clear=e["clear"], blocked_by=e["proof"].get("blocked_by")) for e in bad], parts=len(P), steps=len(allsteps), steps_on_the_engine=len(steps), subassemblies=len(w.subs), parts_that_move=moving, parts_proven_clear=W3[1], how_counted="each part once; it counts as proven only if its own step and every step that carries it are clear", share_of_moving_parts_proven_clear=round(W3[1] / max(moving, 1), 4), parts_that_spring_into_place=W3[2], parts_blocked=W3[3], parts_formed_in_place=w.stat["formed"],
               straight_moves_tested=w.tests, searched_faults=faults, blocked_steps=nr, formed_where_nothing_reaches=w.shut, held_until_next_step=w.warn, not_in_any_step=missing, limits=LIMITS, seconds=round(time.time() - t, 1), module_hashes={m: hashlib.sha1("".join(h for h, p in zip(sc.hash, P) if p["module"] == m).encode()).hexdigest()[:12] for m in sorted({p["module"] for p in P})})
    for f, d in ((f"{OUT or ROOT + '/out'}/assembly.json", doc), (f"{OUT or ROOT + '/checks'}/assembly_check.json", chk)): json.dump(d, open(f + ".tmp", "w"), indent=None if f.endswith("assembly.json") else 1); os.replace(f + ".tmp", f)
    print(f"{'PASS' if chk['passed'] else 'FAIL'}: {chk['steps']} steps ({len(steps)} on the engine, {len(w.subs)} sub-assemblies), {chk['parts_proven_clear']} of {moving} moving parts proven clear, {w.stat['springs']} spring into place, {w.stat['formed']} formed in place, {sum(e["clear"].startswith("FAULT") for e in bad)} fault steps, {sum(not e["clear"].startswith("FAULT") for e in bad)} steps not proven, {len(missing)} missing, {chk['seconds']}s")
    for f in faults: print("  FAULT", f["unit"], f["parts"][:4], "easiest way out", f["direction"], "blocked by", [(b["id"], b["columns"], b["height_mm"]) for b in f["blocked_by"]][:4])
    for x in nr: print("  CHECK", x)
    log_event("assembly", "whole engine", "assembly_check", f"{'PASS' if chk['passed'] else 'FAIL'}: {chk['steps']} steps, {chk['parts_proven_clear']} of {moving} moving parts proven clear, {w.stat['formed']} formed in place, {len(faults)} faults"); return 0 if chk["passed"] else 1
if __name__ == "__main__":
    want = [a for a in sys.argv[1:] if not a.startswith("-")]
    if not want: sys.exit(main())
    P, _ = buildmod.load(); sc = Scene(P); touch, sc.over, nt = touching(P); print(len(P), "parts,", nt, "contacts measured now", flush=True); J = divide(sc, touch)
    for n in want:
        if DRAFT:
            for j in [j for k, j in J.items() if re.fullmatch(n, k)]: draft_job(sc, j, touch)
            continue
        for j in [j for k, j in J.items() if re.fullmatch(n, k)]: st, fo, fa = solve_job(sc, j, touch); show(sc, st, fa)
