"""The engine explains itself, part by part.
merge(parts, P, Q)  called by build.py: joins src/why/<module>.py (written by the builders), facts measured on the finished solids, src/conditions.py and
                    out/assembly.json into out/parts.json (one record per id), writes out/parts_unique.json, out/README_parts.md, checks/explain.json.
python tools/explain.py                    do that now, from the stored solids and the existing out/parts.json
python tools/explain.py --check [module]   the strict check: prints every fault, exit code 1 if there is any (or if nothing in that module was written)
A module in conditions.WITHHELD keeps its basic facts only. The check lists it apart and never counts it as passed."""
import sys, os, re, json, collections, hashlib, itertools, numpy as np
ROOT = os.path.expanduser("~/engine"); sys.path[:0] = [p for p in (ROOT + "/src", ROOT + "/tools") if p not in sys.path]
import kinds as KN, buildmod, conditions as CO
from common import kind_of, MATERIALS
FIELDS = KN.FIELDS; PROSE = FIELDS[:5]; MODS = ["chamber", "plug", "injector", "tp_fuel", "tp_lox", "valves", "lines", "structure", "harness"]
WITHHELD_TEXT = "not explained: the write-up for this part was refused by a safety filter and was not worked around"
STD = "Standard alternative, weighed when writing this up:"
OPEN_POINT = "The engine as drawn does not close: at 40 bar the cooled copper walls come out above copper's melting point. Every figure is calculated, not tested."

def plain(name):   # "Injector joint bolt 1" -> "Injector joint bolt"
    return re.sub(r"\s+", " ", re.sub(r"\b\d+\b(?! mm)", "", name)).strip(" ,") if re.search(r"\d", name) else name
def group(P): 
    g = collections.OrderedDict()
    for p in P: g.setdefault((p["module"], p.get("kind") or kind_of(p["id"])), []).append(p)
    return g
def whys(mods, errors=None):
    W = {}
    for m in mods:
        if m in CO.WITHHELD: continue
        try: W[m] = KN.why(m)
        except Exception as e:
            W[m] = {}
            if errors is not None: errors.append((m, "file", f"src/why/{m}.py does not load: {e!r}"[:300]))
    return W

# ------------------------------------------------------------------ smallest gap between a turning part and its still neighbours, measured on the solids
ROT = {"tf_": r"tf_(shaft|tie_bolt|nose_nut|tail_nut|inducer|impeller\d(_cover)?|stage_sleeve|thrust_disc|brg_spacer_in|speed_ring|seal_runner|turbine_sleeve|brg\d_(inner|cage|ball\d+)|turbine_disc\d|t\d_blade\d+)$"}
SKIP = r"brg\d_(ball|cage|outer|inner)|carbon"      # rolling and rubbing contact is meant to touch
def gaps(P):
    f = f"{ROOT}/run/gapcache.json"
    try: C = json.load(open(f))
    except Exception: C = {}
    n0 = len(C); D = {p["id"]: p for p in P}; H, S, out = {}, {}, {}
    def h(i): H[i] = H.get(i) or hashlib.sha1(D[i]["v"].tobytes() + D[i]["f"].tobytes()).hexdigest()[:16]; return H[i]
    def s(i): S[i] = S.get(i) or buildmod.to_solid(D[i]); return S[i]
    for pre, rx in ROT.items():
        own = [p for p in P if p["id"].startswith(pre) or p["id"].startswith("hw_speed")]; rot = {}
        for p in own:      # one of each kind is enough: they sit on a circle
            if re.match(rx, p["id"]) and not re.search(SKIP, p["id"]) and re.match(r".*?(\d*)$", p["id"])[1].lstrip("0") in ("", "1", "2"): rot[p["id"]] = p
        still = [p for p in own if not re.match(rx, p["id"]) and not re.search(SKIP, p["id"])]
        for a, p in rot.items():
            for q in still:
                x, y = p["bbox"], q["bbox"]
                if any(x[k] > y[k + 3] + 1.2 or x[k + 3] < y[k] - 1.2 for k in range(3)): continue
                key = h(a) + h(q["id"])
                if key not in C: C[key] = round(float(s(a).min_gap(s(q["id"]), 1.2)), 3)
                g = C[key]
                if 0.02 < g < 1.19 and g < out.get(a, (9,))[0]: out[a] = (g, plain(q["name"]))
    if len(C) != n0: json.dump(C, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)
    return out

# ------------------------------------------------------------------ joining everything
def steps():
    f = f"{ROOT}/out/assembly.json"
    if not os.path.exists(f): return None, {}
    try: d = json.load(open(f))
    except Exception: return None, {}
    T = {k: (v if isinstance(v, (int, float)) else v.get("n") if isinstance(v, dict) else v) for k, v in (d.get("assembly_step") or {}).items()}      # ready-made table: id -> step number, all benches
    for s in [e for b in d.get("subassemblies", []) for e in b.get("steps", [])] + d.get("steps", []):
        for i in s.get("parts", []): T.setdefault(i if isinstance(i, str) else i.get("id"), s["n"])
    return d, T
def rng(v, n): lo, hi = min(v), max(v); return round(lo, n) if hi - lo <= max(0.03 * hi, 10 ** -n) else [round(lo, n), round(hi, n)]
def entries(P, Q, touch=None, only=None, with_gaps=True):
    """Full entry for every kind: {(module, kind): dict}"""
    G = group(P); A = {k: CO.K(k, ps, Q) for (m, k), ps in G.items()}; NAME = {p["id"]: p["name"] for p in P}; KOF = {p["id"]: k for (m, k), ps in G.items() for p in ps}
    for ps in A.values():
        for p in ps.ps: p["near"] = sorted((touch or {}).get(p["id"], [])) or p["touches"]
    W = whys(MODS); _, T = steps(); GP = gaps(P) if with_gaps else {}; E = collections.OrderedDict()
    for (m, k), ps in G.items():
        if only and m not in only: continue
        a = A[k]; w = W.get(m, {}).get(k, {}); near = collections.Counter(); 
        for i in {t for p in ps for t in p["near"]}: near[KOF.get(i, i)] += 1
        ext = np.array([(Q[p["inst"][0]][0] if p["inst"] else p["v"]).max(0) - (Q[p["inst"][0]][0] if p["inst"] else p["v"]).min(0) for p in ps]); mass = [p["volume"] * 1e-9 * MATERIALS[p["material"]][0] for p in ps]
        e = dict(kind=k, count=len(ps), ids=[p["id"] for p in ps], mass_kg=float(f"{mass[0]:.4g}"), size_mm=[round(float(x), 1) for x in ext[0]])
        if len(ps) > 1: e["mass_all_kg"] = float(f"{sum(mass):.4g}")
        if max(mass) > 1.05 * min(mass): e["sizes_differ"] = f"The {len(ps)} pieces are not identical: {min(mass) * 1000:.3g} to {max(mass) * 1000:.3g} g each. Size and mass here are those of the first."
        e["contacts"] = [plain(A[q].ps[0]["name"]) + (f" ({n} of them)" if n > 1 else "") if q in A else q for q, n in sorted(near.items(), key=lambda x: -x[1])]
        g = min((GP[p["id"]] for p in ps if p["id"] in GP), default=None)
        if g and m not in CO.WITHHELD: e["smallest_running_gap"] = dict(value=g[0], unit="mm", to=g[1], how="nearest distance between the two finished solids of the model")
        n = sorted({T[p["id"]] for p in ps if p["id"] in T} | ({T[k]} if k in T else set())); e["assembly_step"] = None if not n else n[0] if len(n) == 1 else n
        if m in CO.WITHHELD: e["explanation_status"] = WITHHELD_TEXT; E[m, k] = e; continue
        for f in FIELDS: e[f] = w.get(f) if f != "dimensions" else {q.replace("_", " "): v for q, v in (w.get(f) or {}).items()}
        e["conditions"] = CO.conditions(k, A); miss = [f for f in FIELDS if not e[f]]; e["explanation_status"] = "complete" if not miss else "incomplete, still missing: " + ", ".join(miss).replace("_", " "); E[m, k] = e
    return E, A
def merge(parts, P=None, Q=None):
    """parts: today's records (list of dicts with at least id, touches). Returns the list for out/parts.json."""
    if P is None: P, Q = buildmod.load(MODS)
    by = {p["id"]: p for p in P}; touch = {r["id"]: r.get("touches", []) for r in parts}; E, A = entries(P, Q, touch); first = {e["ids"][0]: e for e in E.values()}; full = {i: e["ids"][0] for e in E.values() for i in e["ids"]}; out = []; _, T = steps()
    for r in parts:
        i = r["id"]; r = {k: v for k, v in r.items() if k in BASE}
        if i not in full: r["explanation_status"] = "none: this piece is not in the stored solids, rebuild the engine"; out.append(r); continue
        if i in first: r.update({k: v for k, v in first[i].items() if k != "mass_kg"})
        else:
            e = first[full[i]]; r.update(same_as=full[i], kind=e["kind"], explanation_status=e["explanation_status"])
            if i in T: r["assembly_step"] = T[i]
        out.append(r)
    for f, d in ((f"{ROOT}/out/parts_unique.json", [r for r in out if "ids" in r]),): json.dump(d, open(f + ".tmp", "w"), indent=1); os.replace(f + ".tmp", f)
    F = check(E, A, P); json.dump(F, open(f"{ROOT}/checks/explain.json", "w"), indent=1); readme(F); s = F["summary"]; print(f"explanations: {s['complete']} of {s['unique_parts']} unique parts complete, {s['withheld']} withheld, {s['faults']} faults, {s['notes']} notes", flush=True); return out
BASE = ("id", "name", "group", "function", "material", "colour", "column", "explode", "touches", "mass_kg", "volume_mm3", "bbox", "module", "notes", "explode_distance_mm", "explode_direction")
def readme(F):
    s = F["summary"]; open(f"{ROOT}/out/README_parts.md", "w").write(f"""# The parts lists
Display concept. Never built, never fired. Every figure is calculated, not tested.
{OPEN_POINT.split(':')[0]}: at 40 bar the cooled copper walls come out above copper's melting point. The parts it concerns say so.

- `parts.json`: a list with one record per piece of the 3D model. Look a piece up by `id`.
- The first piece of each kind carries the full explanation, plus `kind`, `count` and `ids` (all pieces of that kind).
- Every other piece carries its own basic fields and `same_as`: the id of the record with the full explanation.
- `parts_unique.json`: only the full records, {s['unique_parts']} of them.

Fields of a full record: `purpose`, `how_it_fits`, `why_this_design`, `rejected`, `material_why`, `dimensions`, `mass_kg` (one piece), `mass_all_kg` (all of them), `size_mm` (box round the piece; repeated pieces in their own axes),
`contacts` (what it touches, measured on the solids), `smallest_running_gap` (turbopump rotors only), `conditions`, `assembly_step` (null if the step list does not name it), `explanation_status`.

`rejected`: text that starts with "{STD}" names a usual alternative that was only weighed while writing. Anything else is what its builder says it considered or tried while drawing the part.

`conditions`: each has `kind` (pressure, temperature, load, speed, movement), `quantity`, `value`, `unit`, `formula`, `inputs`, `source`, `status`. A value may be a pair: lowest and highest.
`not calculated` comes with the reason in `why`. No source could be opened while this was made: titles and formulas are from memory and marked "source not opened".

`explanation_status`: {s['complete']} records are complete. {s['withheld']} records (injector, structure, oxygen pump) read "{WITHHELD_TEXT}". They keep their basic facts only. {s['incomplete']} are incomplete and say what is missing.
""")

# ------------------------------------------------------------------ the strict check
JARGON = r"LOX|LCH4|LNG|MFV|MOV|TBV|FTP|OTP|RDE|RDRE|OD|ID|PCD|NPSH|LVDT|EMI|PCB|SLM|DED|HIP|CJ|regen(?:erative)?|manif\.|assy|brkt|TBD|TODO|galling|creep|preload|ullage|cavitat\w+|labyrinth|eutectic|anneal\w*|passivat\w*|hoop stress|yield strength|Mach|Isp|stoichiometric|deflagration|autogenous|counterbore|spotface|helicoil|CTE|solenoid|kerf|datum|tolerance stack|gimbal(?:led|ling)|look notes|LOOK\.md|layout\.py|triangle budget"
NOTEWORDS = {"preload", "creep", "galling", "labyrinth", "solenoid", "gimballed", "gimballing"}      # understandable to some: a note, not a fault
CLAIM = r"\b(?:was|were|been|is|has been|have been|we|firmly)?\s*(?:tested|test[- ]fired|proven|proved in|flight[- ]proven|flown|qualified|certified|validated|hot[- ]fire\w*|in testing|test results|in service|as measured|we measured|measurements show|burst test|field experience|guaranteed)\b"
OKCLAIM = r"\b(?:not|never|nothing|no|nor|without|un)\b|\b(?:model|solid|drawing|picture|section|leak test|check|overlap)\b"
ORDER = r"(?:^|[.;:]\s+)(?:Tighten|Torque|Apply|Install|Insert|Screw|Heat|Preheat|Cool|Chill|Purge|Fill|Drain|Ignite|Light|Drill|Mill|Weld|Braze|Grind|Clean|Degrease|Lubricate|Pressuri[sz]e|Open|Close|Connect|Load|Print|Cure|Machine|Remove|Use|Make sure|Ensure) (?:the|it|them|all|each|both|a|an|your|until)\b"
HOWTO = r"\b\d+(?:\.\d+)?\s*(?:N ?m|Nm|ft[- ]?lb|in[- ]?lb)\b|\b\d+\s*(?:°C|degrees C)\b|\b(?:laser power|layer height|feed rate|spindle speed|\d+ grit|heat[- ]treat(?:ed|ment)? (?:at|for)|hold(?:ing)? time|torque (?:it|them|to|value)|tighten(?:ed)? to|soak(?:ed)? (?:at|for)|ignition sequence|start(?:-up)? sequence|light(?:ing)? the engine|warhead|weapon|missile|payload)\b"
FAM = [("Copper alloy", "copper"), ("Nickel-copper", "nickel|monel|copper"), ("Nickel alloy", "nickel|alloy|metal"), ("Silver-plated", "silver|nickel|soft"), ("Stainless", "steel|stainless"), ("Alloy steel", "steel"), ("Bearing steel", "steel"), ("Cobalt", "cobalt"), ("Titanium", "titanium"), ("Aluminium", "alumin|anodi"), ("Silicon", "ceramic|nitride"), ("Carbon", "carbon|graphite"), ("PTFE", "ptfe|plastic|fluor|slippery|soft|polymer|insulat"), ("Gold", "foil|gold|film|shin"), ("Ceramic", "ceramic|fibre|blanket"), ("Braided", "steel|braid"), ("Magnet", "magnet|iron|steel"), ("Copper wire", "copper"), ("Epoxy", "epoxy|glass|board")]
def like(a, b):      # two kinds of the same sort may share a sentence: same last word in the id (…_arm_po_bolt, …_tie_riser_bolt) or same family of plug pieces
    e = lambda k: re.sub(r"#", "", k).rstrip("_").split("_"); x, y = e(a), e(b); return x[-1] == y[-1] or ("tie" in x and "tie" in y) or (x[:2] == y[:2] and x[1] in ("liner", "web", "shell", "frame", "weld", "gallery"))
sent = lambda t: [x.strip() for x in re.split(r"(?<=[.!?;])\s+", t or "") if x.strip()]
norm = lambda t: re.sub(r"\W+", " ", re.sub(r"\d+(?:\.\d+)?", "#", t.lower())).strip()
NEAR = dict(screw="bolt", bolts="bolt", screws="bolt", stud="bolt", tube="pipe", line="pipe", length="pipe", sleeve="sleeve", beads="weld", weld="weld", seam="weld", foil="wrap", jacket="wrap", blanket="wrap", insulation="wrap")
HEADS = "weld|wrap|guide|bolt|screw|stud|nut|washer|seal|ring|flange|clamp|clip|cushion|arm|pipe|tube|cap|plug|socket|insert|pin|band|foil|blanket|insulation|sleeve|ball|cage|board|wire|cable|bracket|strap|collar|spring|housing|cover|lid|eye|end|body".split("|")
def tail(name):      # the word that says what sort of thing it is
    w = [NEAR.get(x, x) for x in re.sub(r"[^a-z]", " ", plain(name).lower().replace("ball screw", "screw")).split()]; part = [NEAR.get(x, x) for x in re.sub(r"[^a-z]", " ", plain(name).lower().split(",")[-1]).split()]
    h = [x for x in part if x in HEADS]; return h[0] if h and "," in name else ([x for x in w if x in HEADS] or w or [name])[-1]
OWN = r"\b(wall|thick\w*|width|height|length|depth|diameter|bore|across|size|shank|thread|foot|web|rib)\b"; PLACE = r"circle|pitch|spacing|height above|from|to height|position|distance|between|gap|clearance|radius of|centre|center|reach|travel|pipe|tube|line|shaft|neighbour|hole for|span|sealed|round it|around|fits|serves|joint|channel|angle|path|lever|total|per turn|route|run"
def check(E, A, P=None):
    """E: entries(). Returns faults, notes, withheld and a summary; faults must be empty for a pass."""
    F, N, W = [], [], []; f = lambda k, w, t: F.append(dict(kind=k, what=w, text=t[:260])); n = lambda k, w, t: N.append(dict(kind=k, what=w, text=t[:260])); err = []; WY = whys(sorted({m for m, _ in E}), err)
    for m, w, t in err: f(m, w, t)
    for m, w in WY.items():
        for k in w:
            if (m, k) not in E: f(k, "no such part", f"src/why/{m}.py explains a kind that is not in the stored solids")
        for k, d in w.items():
            for x in set(d) - set(FIELDS): f(k, "unknown field", x)
    S = collections.defaultdict(list); WHOLE = collections.defaultdict(list)
    for (m, k), e in E.items():
        if m in CO.WITHHELD: W.append(k); continue
        miss = [x for x in FIELDS if not e.get(x)]
        if miss: f(k, "missing", "everything" if len(miss) == len(FIELDS) else ", ".join(miss))
        nm = A[k].ps[0]["name"]; mat = A[k].mat; ext = sorted(A[k].ext); big = max(float(max(ext)), max(max(p["bbox"][3 + i] - p["bbox"][i] for i in range(3)) for p in A[k].ps)); diag = max(float(np.linalg.norm(ext)), max(float(np.linalg.norm(np.array(p["bbox"][3:]) - p["bbox"][:3])) for p in A[k].ps))
        for x in PROSE:
            t = e.get(x)
            if not t: continue
            if not isinstance(t, str): f(k, "not text", x); continue
            if len(t) < 25: f(k, "too short", f"{x}: {t}")
            for j in re.finditer(r"\b(?:%s)\b" % JARGON, t): (n if j[0].lower() in NOTEWORDS else f)(k, "jargon", f"{x}: '{j[0]}' in: {t[max(0, j.start() - 50):j.end() + 40]}")
            for q in sent(t):
                if re.search(CLAIM, q, re.I) and not re.search(OKCLAIM, q, re.I): f(k, "claims testing or experience", f"{x}: {q}")
                if re.search(HOWTO, q) or re.search(ORDER, q): f(k, "reads like an instruction", f"{x}: {q}")
                if len(q) >= 40: S[norm(q)].append((k, x, tail(nm), mat))
            if len(t) >= 40: WHOLE[x, norm(t)].append((k, tail(nm)))
        r = e.get("rejected") or ""
        if re.search(r"standard alternative", r, re.I) and STD not in r: f(k, "wrong opening of 'rejected'", r)
        mw = e.get("material_why") or ""; fam = next((w for q, w in FAM if q in mat), "")
        if mw and fam and not re.search(fam, mw, re.I): n(k, "material not named", f"part is '{mat}'; text: {mw}")
        for q in re.finditer(r"(\d+(?:\.\d+)?) mm (thick|wide|long|tall|high|across|in diameter|deep)", " ".join(e.get(x) or "" for x in ("why_this_design",))):
            if float(q[1]) > diag * 1.03 + 0.3: n(k, "size in text larger than the part", f"'{q[0]}' but the part's longest diagonal is {diag:.1f} mm")
        for lab, v in (e.get("dimensions") or {}).items():
            if lab.lower() in ("count", "number", "how many") and isinstance(v, (int, float)) and v != e["count"]: f(k, "count differs", f"text says {v}, the model has {e['count']}")
            if isinstance(v, str) and re.search(r"\bnan\b|None|inf\b", v): f(k, "broken number", f"{lab}: {v}")
            if not isinstance(v, str) or "mm" not in v + lab: continue
            curved = tail(nm) in ("pipe", "cable", "wire", "elbow") and re.search("length|curve", lab)
            z = [float(q) for q in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)(?= ?mm| x | to |$)", v)]
            if not z: continue
            if re.search(OWN, lab, re.I) and not re.search(PLACE, lab + " " + v, re.I) and max(z) > diag * (4 if curved else 1.03) + 0.3: f(k, "size contradicts the solid", f"{lab} = {v}, but the part is only {' x '.join(f'{x:.1f}' for x in ext)} mm")
            if re.search(r"outside diameter|overall|outer diameter", lab, re.I) and tail(nm) not in ("pipe", "cable", "wire", "elbow") and not re.search(PLACE, lab + " " + v, re.I) and min(abs(z[0] - x) / x for x in list(ext) + [p["bbox"][3 + i] - p["bbox"][i] for p in A[k].ps[:1] for i in range(3)]) > 0.04: n(k, "outside size does not match", f"{lab} = {v}; measured {' x '.join(f'{x:.1f}' for x in ext)} mm")
            if re.search(r"^(wall|thickness|wall thickness)$", lab, re.I) and z[0] > sorted(ext)[1] * 1.03 + 0.2: f(k, "size contradicts the solid", f"{lab} = {v}, thicker than the part")
        CD = e.get("conditions") or []
        for q in ("pressure", "temperature", "load", "speed"):
            if not any(c["kind"] == q for c in CD): f(k, "condition missing", q)
        for c in CD:
            if isinstance(c["value"], str):
                if not c.get("why"): f(k, "no reason given", c["quantity"])
            else:
                z = c["value"] if isinstance(c["value"], list) else [c["value"]]
                if not all(np.isfinite(z)) or not all(c.get(x) for x in ("unit", "formula", "inputs", "source")) or c.get("status") != CO.ST: f(k, "condition incomplete", c["quantity"])
        if e.get("assembly_step") is None and os.path.exists(f"{ROOT}/out/assembly.json"): n(k, "not in any assembly step", nm)
        if k in CO.FELL: n(k, "conditions: general answer only", f"src/conditions.py has no rule that knows '{nm}'")
        if re.match(r"ch_(liner|jacket|bond|lip)$|pl_(liner|shell|weld|gallery)", k) and "melting point" not in json.dumps(CD): f(k, "hot wall without the plain warning", "conditions must say that the cooling does not close")
    for q, L_ in S.items():
        ks = {k: (x, t, mt) for k, x, t, mt in L_}
        for (a, (xa, ta, ma)), (b, (xb, tb, mb)) in itertools.islice(itertools.combinations(ks.items(), 2), 400):
            if ta != tb and not like(a, b) and not (xa == xb == "material_why" and ma == mb): f(a, "same sentence in an unlike part", f"{xa}, also in {b}: {q}"); break
    for (x, q), L_ in WHOLE.items():
        if len(L_) > 1 and x in ("purpose", "how_it_fits") and len({t for _, t in L_}) == 1: n(L_[0][0], "one text for several like parts", f"{x}, {len(L_)} kinds ({', '.join(k for k, _ in L_[:4])}...): {q}")
    bad = {x["kind"] for x in F}; ok = [k for (m, k) in E if m not in CO.WITHHELD]; full = [k for (m, k), e in E.items() if e.get("explanation_status") == "complete"]; cd = [c for e in E.values() for c in e.get("conditions", [])]; rj = [e["rejected"] for e in E.values() if e.get("rejected")]
    s = dict(unique_parts=len(E), complete=len(full), complete_and_without_fault=len(set(full) - bad), incomplete=len(ok) - len(full), withheld=len(W), faults=len(F), notes=len(N), conditions=len(cd), conditions_calculated=sum(not isinstance(c["value"], str) for c in cd), conditions_not_calculated=sum(c["value"] == "not calculated" for c in cd), conditions_do_not_apply=sum(c["value"] == "does not apply" for c in cd), rejected_standard_only=sum(r.startswith(STD) for r in rj), rejected_really_considered=sum(not r.startswith(STD) for r in rj), with_assembly_step=sum(e.get("assembly_step") is not None for e in E.values()))
    s["fault_types"] = dict(collections.Counter(x["what"] for x in F)); s["note_types"] = dict(collections.Counter(x["what"] for x in N)); s["written_parts_passed"] = bool(ok) and not F and not s["incomplete"]; s["passed"] = s["written_parts_passed"] and not W; s["withheld_reason"] = WITHHELD_TEXT if W else ""
    return dict(summary=s, faults=F, notes=N, withheld_not_passed=W)
def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if "--check" in sys.argv:
        P, Q = buildmod.load(MODS); f = f"{ROOT}/out/parts.json"; touch = {r["id"]: r.get("touches", []) for r in json.load(open(f))} if os.path.exists(f) else {}
        E, A = entries(P, Q, touch, only=a or None, with_gaps=False); F = check(E, A)
        for x in F["faults"]: print(f"FAULT {x['kind']}: {x['what']}: {x['text']}")
        if "--notes" in sys.argv or a: [print(f"note  {x['kind']}: {x['what']}: {x['text']}") for x in F["notes"]]
        if F["withheld_not_passed"]: print(f"WITHHELD, not passed: {len(F['withheld_not_passed'])} kinds: {WITHHELD_TEXT}")
        print(json.dumps(F["summary"], indent=1)); sys.exit(0 if F["summary"]["written_parts_passed"] else 1)
    f = f"{ROOT}/out/parts.json"; out = merge(json.load(open(f))); json.dump(out, open(f + ".tmp", "w"), indent=1); os.replace(f + ".tmp", f)
if __name__ == "__main__": main()
