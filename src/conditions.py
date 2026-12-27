"""What each part of the DISPLAY engine would have to stand: pressure, temperature, load, speed. Textbook formulas only, fed by checks/calcs.json and by the
sizes of the finished solids. Calculated, not tested; the engine was never built. No source could be opened from this box: all are cited from memory.
conditions(kind, parts, protos, ALL) -> list of records. The modules in WITHHELD get none, on purpose."""
import json, math, os, re, functools, numpy as np
import layout as L
from common import ROOT, MATERIALS, flange_size
ST = "calculated, not tested"; NO = "source not opened"; PI = math.pi
SRC = dict(
 shigley=f"R. G. Budynas and J. K. Nisbett, Shigley's Mechanical Engineering Design, 9th ed., 2011 ({NO}, relation written from memory)",
 roark=f"W. C. Young and R. G. Budynas, Roark's Formulas for Stress and Strain, 7th ed., 2002 ({NO}, relation written from memory)",
 bolts=f"J. H. Bickford, An Introduction to the Design and Behavior of Bolted Joints, 3rd ed., 1995 ({NO}, relation written from memory)",
 brg=f"T. A. Harris, Rolling Bearing Analysis, 4th ed., 2001 ({NO}, relation written from memory)",
 spring=f"A. M. Wahl, Mechanical Springs, 2nd ed., 1963 ({NO}, relation written from memory)",
 heat=f"F. P. Incropera and D. P. DeWitt, Fundamentals of Heat and Mass Transfer, 5th ed., 2002 ({NO}, relation written from memory)",
 sutton=f"G. P. Sutton and O. Biblarz, Rocket Propulsion Elements, 7th ed., 2001 ({NO}, relation written from memory)",
 pump=f"D. K. Huzel and D. H. Huang, Design of Liquid Propellant Rocket Engines, NASA SP-125, 1967 ({NO}, relation written from memory)",
 geo="Plain geometry and mechanics on the finished solid, src/ and out/_cache", calc="checks/calcs.json, which names its own sources")
ITEMS = {}
def _load():
    f = f"{ROOT}/checks/calcs.json"
    if not ITEMS: ITEMS.update({e["name"]: e for e in json.load(open(f))})
def cv(n, i=None): _load(); v = ITEMS[n]["value"]; return v if i is None else v[i]
def _src(name):      # constants the estimate uses but does not list
    t = open(f"{ROOT}/src/calcs.py").read(); m = re.search(r"^P_TANK, T_F, T_O = ([\d.e]+), ([\d.]+), ([\d.]+)", t, re.M); return dict(p=float(m[1]) / 1e5, tf=float(m[2]), to=float(m[3]))[name]
def sig(x, n=3): return x if not isinstance(x, (int, float, np.floating)) else 0.0 if x == 0 else (lambda y: int(y) if abs(y) >= 100 and y == int(y) else y)(float(f"{float(x):.{n}g}"))
def c(kind, quantity, value, unit, formula, inputs, source, note=""):
    r = dict(kind=kind, quantity=quantity, value=[sig(v) for v in value] if isinstance(value, (list, tuple)) else sig(value), unit=unit, formula=formula, inputs={k: ([sig(q, 4) for q in v] if isinstance(v, (list, tuple)) else sig(v, 4)) for k, v in inputs.items()}, source=SRC.get(source, source), status=ST)
    if note: r["note"] = note
    return r
def nc(kind, quantity, why): return dict(kind=kind, quantity=quantity, value="not calculated", status="not calculated", why=why)
def na(kind, quantity, why): return dict(kind=kind, quantity=quantity, value="does not apply", status="does not apply", why=why)

# ------------------------------------------------------------------ the fluids at each place: (plain words, bar, K, names of the items used)
@functools.lru_cache(None)
def Z(k):
    po = cv("Methane pump outlet pressure needed"); inp = ITEMS["Hottest wall temperature, outer wall"]["inputs"]; pi, ti = inp["inlet_bar"], inp["inlet_K"]; tp, tt = cv("Turbine pressures"), cv("Turbine temperatures"); pt = _src("p")
    g = 1.15; pth = L.PC_BAR * (2 / (g + 1)) ** (g / (g - 1))
    return dict(tank_f=("liquid methane at the pump inlet", pt, _src("tf"), "assumed inlet state in src/calcs.py"), tank_o=("liquid oxygen at the pump inlet", pt, _src("to"), "assumed inlet state in src/calcs.py"),
     mid_f=("liquid methane between the two pump wheels", (pt + po) / 2, None, "half of the total pressure rise"), hp_f=("liquid methane after the pump", po, ti, "Methane pump outlet pressure needed"), hp_o=("liquid oxygen after the pump", cv("Oxygen pump outlet pressure"), None, "Oxygen pump outlet pressure"),
     cool_in=("cold methane entering the cooled walls", pi, ti, "inputs of the wall estimate"), warm_out=("methane warmed by the outer wall", pi - cv("Pressure loss, outer wall"), cv("Methane temperature leaving the outer wall"), "wall estimate"),
     warm_in=("methane warmed by the plug and inner wall", pi - cv("Pressure loss, plug and inner wall"), cv("Methane temperature leaving the plug and inner wall"), "wall estimate"),
     t1=("warm methane entering the methane turbine", tp[0], tt[0], "Turbine pressures"), t2=("warm methane between the two turbines", tp[1], tt[1], "Turbine pressures"), t3=("warm methane after the oxygen turbine", tp[2], tt[2], "Turbine pressures"),
     gas=("hot gas in the ring chamber, long-time average", L.PC_BAR, cv("Combustion temperature (table-type value)"), "design pressure and combustion temperature"), throat=("hot gas at the narrowest gap", pth, None, "pc (2/(g+1))^(g/(g-1)) with g = 1.15"))[k]
def fluid(k):
    w, p, T, b = Z(k); o = [c("pressure", f"Pressure of the {w}", p, "bar", "read from the engine balance: " + b, dict(place=w), "calc", "A detonation wave would swing far above and below this average; the peak is not calculated." if k == "gas" else "")]
    if T: o.append(c("temperature", f"Temperature of the {w}", T, "K", "read from the engine balance", dict(place=w), "calc", "The gas, not the metal." if k == "gas" else ""))
    else: o.append(nc("temperature", f"Temperature of the {w}", "The estimate gives no separate temperature for this place."))
    return o
PORTZ = dict(FP_IN="tank_f", F_TANK="tank_f", OP_IN="tank_o", OX_TANK="tank_o", FP_OUT="hp_f", MFV_IN="hp_f", MFV_OUT="hp_f", OP_OUT="hp_o", MOV_IN="hp_o", MOV_OUT="hp_o", INJ_OX_IN="hp_o", J_O_IN="cool_in", J_I_IN="cool_in", J_O_OUT="warm_out", J_I_OUT="warm_in", FT_IN="t1", TBV_IN="t1", FT_OUT="t2", OT_IN="t2", OT_OUT="t3", INJ_F_IN="t3", TBV_OUT="t3", INJ_F_BYP="t3")
def flow(port): v = cv(f"Flow speed at port {port}"); e = ITEMS[f"Flow speed at port {port}"]; return c("speed", "Flow speed in the bore", v, "m/s", "flow / (density x bore area)", e["inputs"], "calc", "Higher than usual: the bore is small." if "HIGH" in e["caveat"] else "")

# ------------------------------------------------------------------ textbook formulas
ALPHA = {"Copper": 17.0, "718": 13.0, "625": 12.8, "321": 16.6, "304L": 17.2, "Cobalt": 12.0, "Titanium": 8.6, "Aluminium": 23.4, "K-500": 13.7, "A286": 16.5, "440C": 10.2, "Silver-plated": 13.0, "nitride": 3.0}
def alpha(m): return next((a for k, a in ALPHA.items() if k in m), None)
def hoop(p, r, t, what="Pull round the wall from inner pressure", note=""): return c("load", what, p * 0.1 * r / t, "MPa", "stress = p r / t", dict(pressure_bar=p, inside_radius_mm=r, wall_mm=t), "roark", note or "Thin-wall formula for a plain round shell; ribs, bosses and corners raise the local value.")
def seam(p, r, t): return c("load", "Pull along the pipe across the weld", p * 0.1 * r / (2 * t), "MPa", "stress = p r / (2 t)", dict(pressure_bar=p, inside_radius_mm=r, pipe_wall_mm=t), "roark", "Pressure only. Bending from a crooked or shaking pipe is not calculated.")
def push(p, d, what, note=""): return c("load", what, p * 0.1 * PI / 4 * d * d / 1000, "kN", "force = p x pi/4 x d^2", dict(pressure_bar=p, sealed_diameter_mm=d), "shigley", note)
PRE = 1.5
def bolted(p, A, n, d, where, word, area, note=""):
    """Share of one bolt when pressure p tries to part a joint of sealed area A. Preload = PRE x the separating force, a chosen display value."""
    F = p * 0.1 * A; As = PI / 4 * (d - 0.9382 * {1.6: .35, 2: .4, 2.5: .45, 3: .5, 4: .7, 5: .8, 6: 1.0, 8: 1.25}.get(d, 0.16 * d)) ** 2; q = F / n; i = dict(pressure_bar=p, sealed_area_mm2=A, bolts=n, area_from=area)
    return [c("load", f"Force that tries to part {where}, for each {word}", q / 1000, "kN", "p x sealed area / number of bolts", i, "bolts", note), c("load", f"Clamp force wanted from each {word}", PRE * q / 1000, "kN", "chosen factor x parting force", dict(factor_chosen=PRE, parting_force_N=q), "bolts", "The factor 1.5 is a chosen display value: it keeps the joint closed with half as much again in reserve."),
            c("load", f"Stress in the thread core of each {word}" if word != "nut" else "Stress in the bolt core this nut holds", PRE * q / As, "MPa", "clamp force / thread stress area", dict(clamp_force_N=PRE * q, thread_mm=d, stress_area_mm2=As), "shigley")]
def surface(rpm, r, what="Speed of the outer edge", note=""): return c("speed", what, rpm * 2 * PI / 60 * r / 1000, "m/s", "2 pi n r", dict(rev_per_min=rpm, radius_mm=r), "shigley", note)
def disc(rpm, a, b, rho, note=""): w = rpm * 2 * PI / 60; v = 0.3; return c("load", "Highest pull at the bore from spinning alone", (3 + v) / 4 * rho * w * w * ((b / 1e3) ** 2 + (1 - v) / (3 + v) * (a / 1e3) ** 2) / 1e6, "MPa", "(3+v)/4 rho w^2 (b^2 + (1-v)/(3+v) a^2)", dict(rev_per_min=rpm, bore_radius_mm=a, edge_radius_mm=b, density=rho, v=v), "roark", note or "For a flat disc of even thickness; blades hanging on the rim add to it.")
def whirl(rpm, m, r, what="Outward pull from spinning", note=""): w = rpm * 2 * PI / 60; return c("load", what, m * w * w * r / 1000, "N", "m w^2 r", dict(mass_kg=m, rev_per_min=rpm, radius_mm=r), "shigley", note)
def weight(m, n=1, what="Weight it carries at rest", note=""): return c("load", what, m * 9.80665 / n, "N", "mass x 9.81 / number of supports" if n > 1 else "mass x 9.81", dict(mass_kg=m, supports=n), "geo", note or "At rest only. Shaking and swinging would add much more; no such load case was defined.")
def growth(mat, length, T, what="Length change against room temperature if left free"):
    a = alpha(mat); return [] if not a else [c("movement", what, a * 1e-3 * length * (T - 293), "um", "expansion rate x length x temperature change", dict(per_K_1e_6=a, length_mm=length, from_K=293, to_K=T), "shigley", "Handbook-type room-temperature expansion rate; real alloys shrink less per degree when very cold.")]
def rate(G_, d, D, n): return c("load", "Spring rate", G_ * 1000 * d ** 4 / (8 * D ** 3 * n), "N/mm", "G d^4 / (8 D^3 n)", dict(shear_modulus_GPa=G_, wire_mm=d, mean_coil_diameter_mm=D, working_turns=n), "spring", "The force itself is not calculated: the free length was never chosen.")

# ------------------------------------------------------------------ measuring the finished solid
class K:
    """One kind of part: first solid in its own axes, count, sizes."""
    def __init__(s, kind, ps, Q):
        s.kind, s.ps, s.p, s.n = kind, ps, ps[0], len(ps); s.v = Q[s.p["inst"][0]][0] if s.p["inst"] else s.p["v"]; s.f = Q[s.p["inst"][0]][1] if s.p["inst"] else s.p["f"]; s.ext = s.v.max(0) - s.v.min(0)
        s.rho = MATERIALS[s.p["material"]][0]; s.mass = s.p["volume"] * 1e-9 * s.rho; s.mat = s.p["material"]
    @property
    def shank(s):      # thread size of a bolt: thickest place under the head, in the bolt's own axes
        q = s.v[s.v[:, 2] < s.v[:, 2].max() - 0.45 * s.ext[2]] if s.p["inst"] else s.v; q = s.v[s.v[:, 2] < -1] if s.v[:, 2].min() < -1 else q; d = 2 * float(np.hypot(q[:, 0], q[:, 1]).max()); return min((1.6, 2, 2.5, 3, 4, 5, 6, 8), key=lambda x: abs(x - d))
    def radii(s, x0=0.0): r = np.hypot(s.p["v"][:, 0] - x0, s.p["v"][:, 1]); return float(r.min()), float(r.max())
    def centre_r(s, x0=0.0): a = s.p["v"][s.p["f"]]; w = np.einsum("ij,ij->i", a[:, 0], np.cross(a[:, 1], a[:, 2])); m = (a.sum(1) / 4 * w[:, None]).sum(0) / w.sum(); return float(math.hypot(m[0] - x0, m[1]))
def nominal(k):
    m = re.search(r"(?:bolt|scr|nut|washer|tf_b|tob|tf_sock|tos|jam|cb)(\d+(?:\.\d+)?)", (k.p["inst"] or ("", 0))[0].split(":")[-1]); return float(m[1]) if m else k.shank
OWNERLESS = "No load case was defined for shaking, handling or steering forces, so there is nothing honest to put in a formula."
DRY = "Dry part: neither propellant nor hot gas reaches it."
ROOMT = "It sits outside the fluid passages. How warm or cold it gets depends on air, frost and heat glow around it, and that was not worked out."
STILL = "Does not move while the engine runs."

# ------------------------------------------------------------------ ring chamber
MELT = "THE COOLING DOES NOT CLOSE: at 40 bar this estimate puts the copper above its melting point (about 1350 K). As drawn, this wall would melt. The part is shown to explain the idea, not as a working design."
def hot(which, dp_zone, w):
    t = L.T_HOT; n = "outer wall" if which == "outer" else "plug and inner wall"; q = cv(f"Highest heat flux, {n}"); T = cv(f"Hottest wall temperature, {n}"); dT = q * 1e6 * t * 1e-3 / 320.0; pcool = Z("cool_in")[1]; pg = Z("throat")[1]; e = ITEMS[f"Hottest wall temperature, {n}"]
    return [c("temperature", "Hottest metal temperature on the gas side", T, "K", e["formula"], e["inputs"], e["source"], MELT), c("temperature", "Highest heat flow through the wall", q, "MW/m2", "q = (gas - methane) / (1/hg + t/k + 1/(hc x area ratio))", e["inputs"], e["source"], "Scatter of 20 to 30 % is normal for this estimate even in ordinary rocket chambers."),
            c("temperature", "Temperature drop through the copper", dT, "K", "heat flow x wall / conductivity", dict(heat_flow_MW_m2=q, wall_mm=t, conductivity_W_mK=320), "heat"), c("pressure", "Methane pressure pushing the thin wall towards the gas", pcool - pg, "bar", "cooling pressure - gas pressure at the narrowest gap", dict(methane_bar=pcool, gas_bar=pg), "calc"),
            c("load", "Bending stress in the thin wall between two ribs", (pcool - pg) * 0.1 * w * w / (2 * t * t), "MPa", "p w^2 / (2 t^2), strip held at both edges", dict(pressure_bar=pcool - pg, channel_width_mm=w, wall_mm=t), "roark", "Stress only. Copper this hot has almost no strength left, so no reserve is claimed."),
            c("load", "Stress from one side being hotter than the other", 115e3 * 17e-6 * dT / (2 * 0.7), "MPa", "E a dT / (2 (1 - v))", dict(E_GPa=115, expansion_1e_6=17, dT_K=dT, v=0.3), "roark", "Room-temperature stiffness used; the real value falls as copper gets hot."), na("speed", "Movement", STILL)]
def torus_ring(zone, r, t, port=None): p = Z(zone)[1]; return fluid(zone) + [hoop(p, r, t, note="Taken at the widest place of the tapered ring, where the pull is highest.")] + ([flow(port)] if port else [])
def bonded(p, A, n, k, where, word, area, note="", zone=None):
    T = Z(zone)[2] if zone else None; return bolted(p, A, n, nominal(k), where, word, area, note) + [na("pressure", "Fluid pressure on the part", "Sits outside the seal; it feels the pressure only as a pull."), nc("temperature", "Temperature", f"Lies somewhere between room temperature and the {T:.0f} K of the fluid beside it; the heat path was not worked out." if T else ROOMT), na("speed", "Movement", STILL)]
FELL = set()
def default(k, *a, **q):      # no rule knows this part: the check lists it, so that somebody looks
    FELL.add(k.kind); return static_dry(*a, **q)
def static_dry(load=None, T=ROOMT, pr=DRY, sp=STILL): return [na("pressure", "Fluid pressure on the part", pr), nc("temperature", "Temperature", T)] + (load if load else [nc("load", "Load", OWNERLESS)]) + [na("speed", "Movement", sp)]
def seal(zone, what="Pressure it holds back"):
    f = fluid(zone); f[0]["quantity"] = what + ", from the " + Z(zone)[0]; return f + [nc("load", "Squeeze on the ring", "Depends on the ring's exact profile and plating, which this model does not fix."), na("speed", "Movement", STILL)]
def chamber(k, A):
    i = k.kind; pc = L.PC_BAR; rs = 116.0; Aj = PI * (rs ** 2 - L.R_LIP ** 2)
    if i == "ch_liner": return hot("outer", "cool_in", L.W_CH_OUT) + [c("speed", "Methane speed in the channels, lowest and highest", cv("Methane speed in the channels, outer wall"), "m/s", "flow / (density x channel area)", dict(channels=L.N_CH_OUT, width_mm=L.W_CH_OUT, depth_mm=L.CH_DEPTH), "calc", "Too slow to carry the heat away: the drawn channels are too wide.")]
    if i in ("ch_jacket", "ch_bond"):
        w = L.W_CH_OUT; r = L.RO + L.T_HOT + L.CH_DEPTH; pitch = 2 * PI * r / L.N_CH_OUT; rib = pitch - w; p = Z("cool_in")[1]
        tie = c("load", "Pull through each rib and its joint", p * 0.1 * w / rib, "MPa", "methane pressure x channel width / rib width", dict(pressure_bar=p, channel_width_mm=w, rib_width_mm=rib), "roark", "The methane tries to lift the jacket off the copper; only the ribs hold it on.")
        heat = nc("temperature", "Metal temperature", "Not given by the wall estimate, which stops at the copper. " + MELT); o = fluid("cool_in")[:1] + [heat, tie]
        return o + ([hoop(pc, r, L.T_CLOSE, "Pull round the jacket if it alone carried the gas pressure")] if i == "ch_jacket" else []) + [na("speed", "Movement", STILL)]
    if i in ("ch_flange", "ch_flange_weld"): return [na("pressure", "Fluid pressure on the part", "The ring lies outside the seal.")] + bolted(pc, Aj, 48, 5, "the chamber top joint", "stud", "ring from the lip radius out to the seal, 98 to 116 mm")[:1] + [nc("temperature", "Temperature", "Between the cold jacket and the hot gas inside; the heat path was not worked out."), na("speed", "Movement", STILL)]
    if i in ("ch_bolt#", "ch_stud#", "ch_nut#", "ch_lownut#"): return bonded(pc, Aj, 48, A.get("ch_stud#", k), "the chamber top joint", "nut" if "nut" in i else "stud" if "stud" in i else "bolt", "ring from the lip radius out to the seal, 98 to 116 mm", "Steady average gas pressure. Detonation waves add a fast ripple that is not calculated.")
    if i in ("ch_lip", "ch_lip_seal", "ch_lipscrew#"):
        A_ = PI * (109 ** 2 - L.R_LIP ** 2); p = Z("throat")[1]; b = bolted(p, A_, 28, 3, "the lip ring", "screw", "ring from the lip radius out to the lip seal, 98 to 109 mm", "Upper limit: it assumes throat pressure over the whole ring.")
        return fluid("throat")[:1] + [nc("temperature", "Metal temperature", "The ring edges the gas passage and has no methane channels of its own. The wall estimate does not cover it, but the copper beside it already comes out at %.0f K, above copper's melting point." % cv("Hottest wall temperature, outer wall"))] + (b if "screw" in i else b[:1]) + [na("speed", "Movement", STILL)]
    if i == "ch_top_seal": return fluid("gas") + [nc("load", "Squeeze on the ring", "Depends on the ring's exact profile and plating, which this model does not fix."), na("speed", "Movement", STILL)]
    f = flange_size
    if re.match(r"ch_(ring|girth)_in", i): p = Z("cool_in")[1]; return torus_ring("cool_in", 10.5 - 1.6, 1.6, "J_O_IN") if "ring" in i else fluid("cool_in") + [seam(p, 8.9, 1.6), na("speed", "Movement", STILL)]
    if re.match(r"ch_(ring|girth)_out", i): p = Z("warm_out")[1]; return torus_ring("warm_out", 12.3 - 1.7, 1.7, "J_O_OUT") if "ring" in i else fluid("warm_out") + [seam(p, 10.6, 1.7), na("speed", "Movement", STILL)]
    m = re.match(r"ch_(in|out)_(tube|weld)", i)
    if m:
        z, tk = ("cool_in", "ch_in_tube#") if m[1] == "in" else ("warm_out", "ch_out_tube#"); g = tube_size(A[tk]); p = Z(z)[1]; e = ITEMS["Flow speed at port J_O_" + ("IN" if m[1] == "in" else "OUT")]["inputs"]; n = A[tk].n
        return fluid(z) + ([hoop(p, g[0], g[1]), c("speed", "Average flow speed in one tube", e["flow"] / n / (e["density"] * PI * g[0] ** 2 * 1e-6), "m/s", "flow / (tubes x density x bore area)", dict(flow_kg_s=e["flow"], tubes=n, density=e["density"], bore_mm=2 * g[0]), "calc", "Assumes every tube gets the same share.")] if m[2] == "tube" else [seam(p, *g), na("speed", "Movement", STILL)])
    if "bleed" in i or i == "ch_blank":
        z = "cool_in" if i.endswith("in") else "warm_out" if i.endswith("out") else None
        return fluid(z) + [push(Z(z)[1], 8, "Push on the plug face"), na("speed", "Movement", STILL)] if z else [nc("pressure", "Fluid pressure on the part", "The model does not say how deep the spare hole runs, so no pressure is claimed."), nc("temperature", "Temperature", ROOMT), nc("load", "Load", "No pressure is claimed, so no push either."), na("speed", "Movement", STILL)]
    if re.search("bracket|strap|pin|brbolt", i): M_ = sum(x["volume"] for q in ("ch_ring_in_#", "ch_ring_out_#") for x in A[q].ps) * 1e-9 * 8440; return static_dry([weight(M_, 8, "Share of the two ring manifolds' weight at one of eight supports", "At rest and empty. Shaking and the rings growing or shrinking would add more; neither is calculated.")])
    if "wire" in i: return static_dry([nc("load", "Load", "Only has to keep screws from turning; the turning moment was not worked out.")])
    return default(k)
def tube_size(k):
    """Bore radius and wall of a plain tube, measured: wall = 2 x volume / skin area (ends count a little, so it reads up to a few percent thin), outside from the narrowest side."""
    tri = k.v[k.f]; Ar = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum(); t = 2 * k.p["volume"] / Ar; q = KNOWN.get(k.kind); ro = OUTER.get(k.kind)
    return q if q else (ro - t, float(t)) if ro else (float(np.sort(k.ext)[0] / 2 - t), float(t))
KNOWN = {"ch_in_tube#": (2.1, 0.7), "ch_out_tube#": (2.3, 0.7)}      # bore radius, wall: FEED and COLL in src/chamber.py
OUTER = {"pl_riser#": 5.6, "tf_balance_pipe": 2.5}      # outside radius of bent tubes, from their source files

# ------------------------------------------------------------------ plug nozzle
def nospin(o): return o + [na("speed", "Movement", STILL)]
def plug(k, A):
    i = k.kind; pc = L.PC_BAR; ci = Z("cool_in"); wi = Z("warm_in"); Aj = PI * (L.RP_T ** 2 - 86.0 ** 2)
    if i.startswith("pl_liner"): 
        o = hot("inner", "cool_in", L.W_CH_IN)
        if i != "pl_liner_wall": o[0]["quantity"] = "Hottest metal temperature on the gas side, anywhere on the plug and inner wall"; o[0]["note"] = MELT + " The hottest spot is near the throat, not everywhere on this piece."
        return o + ([c("speed", "Methane speed in the channels, lowest and highest", cv("Methane speed in the channels, plug and inner wall"), "m/s", "flow / (density x channel area)", dict(channels=L.N_CH_IN, width_mm=L.W_CH_IN, depth_mm=L.CH_DEPTH), "calc", "Too slow to carry the heat away: the drawn channels are too wide.")])
    if i.startswith("pl_shell") or i.startswith("pl_weld") or i.startswith("pl_gallery"):
        r = k.radii()[1]; pg = pc if i == "pl_shell_wall" else Z("throat")[1]; o = fluid("cool_in")[:1] + [nc("temperature", "Metal temperature", "Not given by the wall estimate, which stops at the copper in front of it. " + MELT)]
        return nospin(o + ([c("load", "Squeeze round the shell if it alone carried the gas pressure", pg * 0.1 * r / L.T_CLOSE, "MPa", "stress = p r / t", dict(pressure_bar=pg, outside_radius_mm=r, wall_mm=L.T_CLOSE), "roark", "The gas presses inwards here, so the ring is squeezed. Whether it could buckle was not calculated; the inner frame is there to help.")] if "shell" in i and "weld" not in i else [nc("load", "Load", "The copper skins and shells beside it share the pressure; how much passes through this ring was not worked out.")]))
    if i in ("pl_top_bolt#", "pl_top_nut#"): return bonded(pc, Aj, 36, k, "the inner wall's top joint", "nut" if "nut" in i else "bolt", "ring from the inner seal out to the throat, 86 to 95.4 mm radius", "Upper limit: gas under the plug pushes back up and relieves the joint.", zone="warm_in")
    if i == "pl_top_seal": return seal("warm_in")
    if i in ("pl_top_flange", "pl_collector", "pl_head"):
        o = fluid("warm_in"); d = 22 if i == "pl_head" else 0
        return o + ([push(wi[1], 22, "Pressure push on the outlet bore"), flow("J_I_OUT")] if d else [nc("load", "Load", "Its passage is not a plain round tube, so a one-line formula would mislead."), na("speed", "Movement", STILL)])
    if i in ("pl_riser#",): g = tube_size(k); e = ITEMS["Flow speed at port J_I_OUT"]["inputs"]; return fluid("warm_in") + [hoop(wi[1], *g), c("speed", "Average flow speed in one riser", e["flow"] / 6 / (e["density"] * PI * g[0] ** 2 * 1e-6), "m/s", "flow / (pipes x density x bore area)", dict(flow_kg_s=e["flow"], pipes=6, density=e["density"], bore_mm=2 * g[0]), "calc", "Assumes six equal shares.")]
    if i == "pl_riser#_weld#": return nospin(fluid("warm_in") + [seam(wi[1], *tube_size(A["pl_riser#"]))])
    if i.startswith("pl_outlet"): return fluid("warm_in") + [push(wi[1], 22, "Pressure push that tries to part the joint") if "flange" in i else seam(wi[1], 11, 2.0), flow("J_I_OUT")]
    if i == "pl_feed_collar": return static_dry([nc("load", "Load", "How hard the outside lines pull on the support was not worked out.")], T="Sits on the cold feed pipe (%.0f K); the heat path was not worked out." % ci[2])
    if re.match("pl_(inlet|feed)", i):
        o = fluid("cool_in"); r, t = (12.6, 0.7) if "bellows" in i else (8.0, 1.6)
        if "flange" in i or "collar" in i: o += [push(ci[1], 16, "Pressure push on the bore")]
        elif "weld" in i: o += [seam(ci[1], r, t)]
        elif "bellows" in i: o += [push(ci[1], 2 * r, "Pressure push that tries to stretch the bellows")]
        else: o += [hoop(ci[1], r, t)] + (growth(k.mat, k.ext.max(), ci[2]) if "lower" in i else [])
        return o + [flow("J_I_IN")]
    if re.match("pl_(sleeve|standoff|foil)", i): return static_dry([nc("load", "Load", "It carries only its own few grams; no shaking level was defined.")], T="Lies between the cold feed pipe (%.0f K) and the warm inside of the plug; the heat path was not worked out." % ci[2])
    if i in ("pl_tip_body",): return nospin(fluid("cool_in") + [nc("load", "Load", "A branched printed body: a one-line formula would mislead.")])
    if re.match("pl_(base|meter)", i): return [nc("pressure", "Pressure difference across it", "The flow that would seep out through the base was never set."), nc("temperature", "Metal temperature", "The gas behind a cut-off plug swirls back in a way no simple formula covers. " + MELT), nc("load", "Load", "Follows from the pressure difference, which is not known."), na("speed", "Movement", STILL)]
    if re.match("pl_(rod|column|guide)", i): return static_dry([nc("load", "Load", "How the skin, the shells, the frame and this part share the gas push was not worked out; that needs a full strength model.")], T="Sits inside the plug, between cold and hot methane passages; the heat path was not worked out.", pr="Dry part: it sits in the hollow inside the plug.")
    if not re.match("pl_(frame|web|strut|spider|leg)", i): return default(k)
    return static_dry([nc("load", "Load", "How the skin, the shells and the inner frame share the gas push was not worked out; that needs a full strength model.")] if re.match("pl_(frame|web|strut)", i) else [push(wi[1], 22, "Pressure push of the outlet joint that the port support helps to hold")] if re.match("pl_(spider|leg)", i) else None, T="Sits inside or above the plug, between cold and hot methane passages; the heat path was not worked out.")

# ------------------------------------------------------------------ turbopumps
def torque(P_kW, rpm): return P_kW * 1e3 / (rpm * 2 * PI / 60)
def thinnest(k, x0, zr):
    """Weakest round section in twist between turbine and pump wheels: outside radius and the equal hollow bore, from slices of the solid."""
    import buildmod
    m = buildmod.to_solid(k.p); best = None
    for z in np.arange(zr[0], zr[1], 3.0):
        q = m.slice(float(z)); a = q.area(); P_ = [np.hypot(p[:, 0] - x0, p[:, 1]) for p in q.to_polygons()]
        if not P_: continue
        ro = max(np.median(p) for p in P_); ri = math.sqrt(max(ro * ro - a / PI, 0)); w = (ro ** 4 - ri ** 4) / ro
        if best is None or w < best[0]: best = (w, 2 * float(ro), 2 * float(ri))
    return best[1], best[2]
def pumpwheel(A, which):
    """The estimate assumed one wheel size, the model has another. Say what the drawn wheel would do."""
    e = ITEMS[f"{which} pump shaft speed"]; d0 = e["inputs"]["diameter_mm"]; k = A["tf_impeller#"]; d = 2 * k.radii(L.FTP_X)[1]; f = (d / d0) ** 2; rise = cv("Methane pump outlet pressure needed") - _src("p")
    if abs(d - d0) < 1.5: return []
    return [c("pressure", "Pressure rise the drawn wheels would give at this speed", rise * f, "bar", "needed rise x (drawn diameter / assumed diameter)^2", dict(needed_rise_bar=rise, drawn_mm=d, assumed_mm=d0), "pump", f"MISMATCH, stated openly: the engine balance assumed a {d0:.0f} mm wheel, the model has {d:.0f} mm. At the stated speed the drawn pump would reach only {100 * f:.0f} percent of the pressure rise it needs. It would have to spin about {100 * (d0 / d - 1):.0f} percent faster.")]
def pump(k, A):
    i = k.kind; x0 = L.FTP_X; W = "Methane"; n = cv(f"{W} pump shaft speed"); Pw = cv(f"{W} pump power"); rmin, rmax = k.radii(x0); liq, hp = ("tank_f", "hp_f"); ti, to = ("t1", "t2"); s = i[3:]
    spin = lambda what="Speed of the outer edge", note="": surface(n, rmax, what, note); rot = c("speed", "Shaft speed", n, "rev/min", ITEMS[f"{W} pump shaft speed"]["formula"], ITEMS[f"{W} pump shaft speed"]["inputs"], "calc", "Set for the wheel size assumed in the estimate, not the drawn one." if pumpwheel(A, W) else "")
    if s == "shaft":
        d, bore = thinnest(k, x0, (240, 378)); T = torque(Pw, n); return [na("pressure", "Fluid pressure on the part", "Different pressures act at each end; see the pump and turbine wheels."), nc("temperature", "Temperature", f"Runs from about {_src('tf'):.0f} K at the pump to about {Z(ti)[2]:.0f} K at the turbine; the curve between was not worked out."), c("load", "Turning moment it carries", T, "N m", "power / turning speed", dict(power_kW=Pw, rev_per_min=n), "shigley"), c("load", "Shear stress in the thinnest plain part", 16 * T * 1000 * d / (PI * (d ** 4 - bore ** 4)), "MPa", "16 T D / (pi (D^4 - d^4))", dict(moment_N_m=T, D_mm=d, d_mm=bore), "shigley", "Twist only. Bending, spline roots and shaking are not included."), rot, nc("speed", "Speed at which the shaft would start to whip", "Needs bearing stiffness, which was never chosen.")]
    if s == "tie_bolt": return static_dry([nc("load", "Clamp force", "The force that must hold the stack together at speed was never chosen.")], T="Runs through the shaft from the cold pump end to the warm turbine end.", sp="") [:3] + [rot]
    if re.fullmatch(r"impeller#?|inducer|impeller_shroud|impeller#_cover", s):
        z = fluid(liq if s == "inducer" else hp); o = z + (pumpwheel(A, W) if s.startswith("impeller") else []) + [spin("Speed of the wheel's outer edge" if s.startswith("impeller") else "Speed of the blade tips"), disc(n, max(rmin, 1.0), rmax, k.rho)] + [rot]
        if s == "inducer": o.append(c("speed", f"Suction number of the {W.lower()} pump", cv(f"{W} pump suction specific speed"), "- (radians)", "w sqrt(Q) / (inlet pressure margin / density)^0.75", dict(rev_per_min=n), "calc", "High for a plain wheel, which is why the inducer is there."))
        return o
    if re.match(r"turbine_disc#?$", s): return fluid(to)[:2] + [disc(n, max(rmin, 1.0), rmax, k.rho, "Disc only. The blades hanging on the rim add to it."), c("load", "Turning moment the turbine must deliver" + (", both wheels together"), torque(Pw, n), "N m", "power / turning speed", dict(power_kW=Pw, rev_per_min=n), "shigley"), spin(), rot]
    if re.match(r"(t#_)?blade#$", s):
        r = k.centre_r(x0); return fluid(to)[:2] + [whirl(n, k.mass, r, "Pull of one spinning blade on its root"), c("load", "The same pull in multiples of the blade's own weight", (n * 2 * PI / 60) ** 2 * r / 1000 / 9.80665, "times its weight", "w^2 r / 9.81", dict(rev_per_min=n, radius_mm=r), "shigley"), spin("Speed of the blade tip"), c("speed", "Blade speed over gas jet speed, as the estimate assumed it", cv(f"{W} turbine blade speed over jet speed"), "-", "blade speed / jet speed", ITEMS[f"{W} turbine blade speed over jet speed"]["inputs"], "calc", f"The estimate assumed blades on an 80 mm circle; the drawn blades sit on about {2 * r:.0f} mm, so the real ratio would be lower and the turbine weaker.")]
    if re.match(r"(brg#|brg#)_(inner|outer|cage|ball#)", s):
        fam = re.match(r"(brg#|brg#)", s)[1]; ball = A[i[:3] + fam + "_ball#"]; b = 2 * A[i[:3] + fam + "_inner"].radii(x0)[0]; db = float(ball.ext.max()); rp = ball.centre_r(x0); q = s.rsplit("_", 1)[1]; cage = n / 2 * (1 - db / (2 * rp)); m = PI / 6 * db ** 3 * 1e-9 * 3200
        o = [nc("pressure", "Fluid pressure on the part", "The pressure inside the bearing space depends on seal leakage, which was not worked out."), nc("temperature", "Temperature", "Would follow from the cooling leak through the bearing, which was not worked out."), c("speed", "Bearing speed number", b * n / 1e6, "million mm x rev/min", "bore x shaft speed", dict(bore_mm=b, rev_per_min=n), "brg", "The usual yardstick for how hard a bearing is driven.")]
        if q in ("ball#", "outer"): o += [whirl(cage, m, rp, "Push of one ball on the outer ring from circling", "Light ceramic balls keep this low."), c("speed", "Speed at which the balls circle", cage, "rev/min", "n/2 (1 - ball / pitch diameter)", dict(rev_per_min=n, ball_mm=db, pitch_diameter_mm=2 * rp), "brg", "Contact angle left out.")]
        elif q == "cage": o += [c("speed", "Speed at which the cage circles", cage, "rev/min", "n/2 (1 - ball / pitch diameter)", dict(rev_per_min=n, ball_mm=db, pitch_diameter_mm=2 * rp), "brg", "Contact angle left out."), whirl(cage, k.mass, 14, "Total outward pull spread round the cage")]
        else: o += [c("load", "Pull in the inner ring from spinning alone", k.rho * ((n * 2 * PI / 60) * (rmin + rmax) / 2000) ** 2 / 1e6, "MPa", "density x (mean surface speed)^2", dict(density=k.rho, rev_per_min=n, mean_radius_mm=(rmin + rmax) / 2), "roark"), rot]
        return o + [nc("load", "Share of the pump thrust this bearing carries", "The balance between pump push and turbine push was not calculated.")]
    J = {"inlet_bolt#": ("ring_j1", "mid_f", 24, 45.0), "scroll_bolt#": ("ring_j2", "hp_f", 18, None), "centre_bolt#": ("ring_j3", "t1", 18, None), "outlet_bolt#": ("ring_j4", "t2", 18, None)}
    if s in J:
        sk, z, N, _ = J[s]; q = [p for a in A.values() for p in a.ps if p["id"] == i[:3] + sk]
        if not q: return static_dry()
        d = q[0]["bbox"][3] - q[0]["bbox"][0]; return bonded(Z(z)[1], PI / 4 * d * d, N, k, "this housing joint", "bolt", f"disc inside the joint's seal ring, {d:.0f} mm across", "Upper limit: takes the full pressure over the whole disc, although the shaft and inner walls fill part of it.", zone=z if Z(z)[2] else "hp_f")
    if s.startswith("ring_j") or s.startswith("seal_") and s in ("seal_inlet", "seal_bearing", "seal_turbine", "seal_exhaust"):
        return [c("pressure", "Highest pressure at any of the four housing joints", Z("hp_f")[1], "bar", "read from the engine balance", dict(joints=4), "calc", "The four joints see from about half this value upwards."), nc("temperature", "Temperature", "Four joints from the cold pump end to the warm turbine end: no single value."), nc("load", "Squeeze on the ring", "Depends on the ring's exact profile and plating, which this model does not fix."), na("speed", "Movement", STILL)]
    if re.search("carbon|garter|wave_|wave#", s): r = 10.3; return [nc("pressure", "Pressure difference across the ring", "The seal's leak and drain pressures were not worked out."), nc("temperature", "Temperature at the rubbing face", "Rubbing heat depends on the contact force, which was never set."), nc("load", "Contact force", "The spring force was never set."), surface(n, r, "Speed of the shaft sleeve sliding past it")]
    if s in ("seal_runner", "sleeve", "turbine_sleeve", "stage_sleeve", "thrust_disc", "thrust_collar", "speed_ring", "speed_wheel", "brg_spacer_in", "bearing_spacer", "long_spacer", "nose_nut", "tail_nut", "shaft_nut", "turbine_nut", "nut_washer", "turbine_washer", "blade_ring#"):
        z = hp if s in ("stage_sleeve", "thrust_disc", "thrust_collar") else None; o = fluid(z)[:2] if z else [nc("pressure", "Fluid pressure on the part", "The pressure along the shaft seals and spacers was not worked out."), nc("temperature", "Temperature", f"Lies between the cold pump and the turbine at {Z(ti)[2]:.0f} K; not worked out.")]
        o += [disc(n, max(rmin, 0.1), rmax, k.rho, "Treated as a flat ring of even thickness."), spin(), rot]
        if s in ("speed_ring", "speed_wheel"): t = 12; o.append(c("speed", "Teeth passing the speed sensor", t * n / 60 / 1000, "kHz", "teeth x turns per second", dict(teeth=t, rev_per_min=n), "geo"))
        return o
    if re.search("nozzle|stator|tip_ring|tip_seal|turbine_seal|turbine_housing|exhaust_housing|plug_turb|name_plate", s) and "plate" not in s:
        z = to if re.search("exhaust|stator", s) else ti; o = fluid(z)
        if s == "turbine_housing": o += [push(Z(ti)[1], 30, "Pressure push on the inlet bore"), flow("FT_IN")]
        elif s == "exhaust_housing": o += [push(Z(to)[1], 34, "Pressure push on the outlet bore"), flow("FT_OUT")]
        else: o += [nc("load", "Load", "Gas forces on a single vane or ring need the full flow pattern, which was not worked out."), na("speed", "Movement", STILL)]
        return o
    if s in ("inlet_housing", "scroll_housing", "volute", "straightener", "inducer_liner", "plug_volute", "front_wear_ring", "rear_wear_ring", "wear_ring#", "crossover", "stage_seal", "front_plate", "front_plate_ring", "scroll_vanes", "seat_upper", "seat_lower", "centre_housing", "seal_housing"):
        z = liq if s in ("straightener", "inducer_liner") else "mid_f" if s in ("crossover", "stage_seal", "inlet_housing") else hp; o = fluid(z)
        if s in ("scroll_housing", "volute"): d = 22; o += [push(Z(hp)[1], d, "Pressure push on the outlet bore"), flow("FP_OUT")]
        elif s == "inlet_housing": o += [push(Z(liq)[1], 44, "Pressure push on the inlet bore"), flow("FP_IN")]
        elif s in ("front_wear_ring", "rear_wear_ring", "wear_ring#", "stage_seal", "inducer_liner", "seat_upper", "seat_lower"): o += [nc("load", "Load", "In normal running nothing should rub on it; a brief touch cannot be put in a formula."), surface(n, rmin, "Speed of the turning part passing its inner edge")]
        else: o += [nc("load", "Load", "Its passages are not plain round tubes, so a one-line formula would mislead."), na("speed", "Movement", STILL)]
        return o
    if re.search("_tube$|balance_pipe|drain_tube|fitting|union|_cap#?$|balance_nut|drain_nut", s): return [nc("pressure", "Fluid pressure on the part", "Drain, purge and balance flows were never sized, so no pressure is claimed."), nc("temperature", "Temperature", "Follows from the leak it carries, which was not worked out."), nc("load", "Load", "Follows from the pressure, which is not claimed."), na("speed", "Movement", STILL)]
    if s.startswith("lab_"): return [nc("pressure", "Pressure difference across the teeth", "The leak along the shaft was not worked out."), nc("temperature", "Temperature", "Follows from the leak, which was not worked out."), nc("load", "Load", "Nothing should touch it in normal running."), surface(n, rmin, "Speed of the sleeve passing the teeth")]
    if re.search("jacket|blanket|heat_shield", s): return static_dry([nc("load", "Load", "It carries only its own weight; no shaking level was defined.")], T=(f"One side faces turbine gas at up to {Z('t1')[2]:.0f} K, the other the cooler bearing space.") + " The temperatures inside were not worked out.")
    if not re.search("screw|bolt|clamp|clip|shim|spacer|cartridge|retainer|carrier|lockwire|wire|holder|ring|cover|plate|plug|spring|lab_", s): return default(k)
    return static_dry(T="Follows the housing it sits in; the heat path was not worked out.", pr="It is not a pressure wall of its own.")

# ------------------------------------------------------------------ valves
@functools.lru_cache(None)
def seat_bore(v):      # hole of the seat ring, as the builder's own numbers give it
    import kinds
    d = kinds.why("valves")[dict(vo="vo_seat_soft", vf="vf_seat", vb="vb_seat")[v]]["dimensions"]["bore"]; return float(d.split()[0])
def valve(k, A):
    i = k.kind; s = i[3:]; v = i[:2]; z, bore, nm, port = dict(vo=("hp_o", 26, "oxygen", "MOV_IN"), vf=("hp_f", 22, "methane", "MFV_IN"), vb=("t1", 16, "bypass", "TBV_IN"))[v]; p = Z(z)[1]
    cold = f"Bolted to a body that carries fluid" + (f" at {Z(z)[2]:.0f} K" if Z(z)[2] else " close to its boiling point") + "; how far that reaches into this part was not worked out."
    mot = [nc("load", "Load", "The turning force of the drive was never set: no opening time and no friction figure was chosen."), nc("speed", "Speed of movement", "No opening time was chosen.")]
    sb = seat_bore(v)
    def bon(n, d, word): return bonded(p, PI / 4 * d * d, n, k, "the housing joint", word, f"disc inside the housing seal ring, {d:.1f} mm across", "Upper limit: takes full pressure over the whole disc.", zone=z if Z(z)[2] else "hp_f")
    ring_d = A[v + "_bonnet_seal"]; sd = float(np.sort(ring_d.ext)[-1])
    if s == "body": return fluid(z) + [push(p, bore, "Pressure push on the bore"), flow(port)]
    if s in ("ball", "seat_soft", "seat_holder", "seat", "poppet", "plug", "seat_bellows"):
        return fluid(z) + [push(p, sb, "Push on the closed valve", "Upper limit: full pressure on one side and nothing on the other, taken over the hole of the seat ring."), c("speed", "Flow speed through the seat, valve fully open", cv(f"Flow speed at port {port}") * (bore / sb) ** 2, "m/s", "speed in the pipe x (pipe bore / seat bore)^2", dict(pipe_speed_m_s=cv(f"Flow speed at port {port}"), pipe_bore_mm=bore, seat_bore_mm=sb), "geo", "The valve is drawn partly open, where the gap is smaller and the flow faster.")]
    if s == "seat_sleeve": return fluid(z) + [nc("load", "Load", "How the pressure is shared between sleeve and body was not worked out."), flow(port)]
    if s == "bonnet_seal": return seal(z)
    if v == "vo" and re.match("bonnet_(screw|bolt)", s): return bon(10, sd, "screw" if "screw" in s else "bolt")
    if v == "vf" and s == "tie#": return bon(6, sd, "tie bolt")
    if v == "vb" and s == "motor_bolt#": return bon(4, sd, "long screw")
    if re.match("bonnet$|lip#?$|lip_spring|lantern|gland|bush|front_bush|rear_bush|thrust|purge_plug|drain|bottom", s): return fluid(z)[:1] + [nc("temperature", "Temperature", cold)] + ([push(p, sd, "Pressure push on the housing", "Upper limit: full pressure over the whole seal disc.")] if s == "bonnet" else [push(p, 8, "Push on the plug face")] if "plug" in s else [nc("load", "Load", "Share of pressure and rubbing force was not worked out.")]) + [mot[1]]
    if s == "shaft": return fluid(z)[:1] + [nc("temperature", "Temperature", cold), push(p, 12, "Push that tries to blow the shaft out"), mot[1]]
    if s in ("spring_out", "spring_in"): d, D, n = (3.3, 32.0, 4.0) if s == "spring_out" else (2.4, 21.2, 5.2); return static_dry([rate(69, d, D, n)], T=cold, sp="")[:3] + [mot[1]]
    if s == "pilot_spring": return static_dry([rate(69, 0.7, 2.7, 6)], T=cold, sp="")[:3] + [mot[1]]
    if s in ("cylinder", "piston", "piston_seal", "piston_guide", "piston_nut", "cap") or s.startswith(("pilot", "oring", "muffler", "supply")): return [nc("pressure", "Pressure of the working gas", "The pressure of the gas that moves the piston was never chosen."), nc("temperature", "Temperature", cold), nc("load", "Load", "Follows from the gas pressure, which was never chosen."), mot[1]]
    if re.search("lead|plug_|sock|board|pos_|switch|term|nameplate|clip|wire|sensor|vent", s): return static_dry(T=cold)
    if not re.search("gear|worm|wheel|brg|carrier|planet|sun|ring|motor|rotor|magnet|stator|winding|bell|cover|cap|screw|nut|key|res_|case|box|base|top|bolt|lead", s): return default(k)
    return [na("pressure", "Fluid pressure on the part", DRY), nc("temperature", "Temperature", cold)] + mot

# ------------------------------------------------------------------ feed lines
JP = dict(fp_in="FP_IN", op_in="OP_IN", fp_out="FP_OUT", op_out="OP_OUT", mfv_in="MFV_IN", mfv_out="MFV_OUT", mov_in="MOV_IN", mov_out="MOV_OUT", jo_in="J_O_IN", ji_in="J_I_IN", jo_out="J_O_OUT", ji_out="J_I_OUT", ft_in="FT_IN", ft_out="FT_OUT", ot_in="OT_IN", ot_out="OT_OUT", inj_f="INJ_F_IN", inj_byp="INJ_F_BYP", inj_ox="INJ_OX_IN", tbv_in="TBV_IN", tbv_out="TBV_OUT")
RUN = dict(fa="FP_OUT", oa="OP_OUT", ob="MOV_OUT", fo="J_O_IN", fi="J_I_IN", ro="J_O_OUT", ri="J_I_OUT", ft="FT_IN", xa="FT_OUT", xb="OT_IN", ba="TBV_IN", bb="TBV_OUT", xw="OT_IN", sw="INJ_F_IN", fj="J_I_IN", rj="J_I_OUT", vf="J_I_IN", vr="J_I_OUT")
def pipe_of(port): b = L.PORTS[port]["bore"]; return b / 2, flange_size(b)["wall"]
def line(k, A):
    i = k.kind; m = re.match(r"ln_j_(.+)_(flange|seal|bolt#|nut#)$", i)
    if m:
        port = JP[m[1]]; z = PORTZ[port]; b = L.PORTS[port]["bore"]; f = flange_size(b); d = 2 * f["seal_r"]; p = Z(z)[1]; hot_ = Z(z)[2]
        if m[2] == "seal": return seal(z)
        if m[2] == "flange": return fluid(z) + [push(p, d, "Pressure push that tries to part the joint"), flow(port)]
        o = bonded(p, PI / 4 * d * d, f["n"], k, "this pipe joint", m[2][:-1], f"disc inside the seal ring, {d:.1f} mm across", zone=z if hot_ else None)
        if not hot_: o[-2] = nc("temperature", "Temperature", "Lies somewhere between room temperature and the cold oxygen inside the pipe; the heat path was not worked out.")
        return o
    m = re.match(r"ln_(i[fo])_(.+)", i)
    if m:
        port = "FP_IN" if m[1] == "if" else "OP_IN"; z = PORTZ[port]; p = Z(z)[1]; s = m[2]; T = Z(z)[2]
        if re.match("foil|jacket|band", s): return static_dry([nc("load", "Load", "It carries only its own few grams; no shaking level was defined.")], T=f"Cold inside ({T:.0f} K), open air outside; the outside temperature was not worked out.")
        if "lock" in s: return static_dry([nc("load", "Load", "It only keeps the pin from sliding out; the force along the pin was not worked out.")], T=f"Sits beside a pipe at {T:.0f} K; the heat path was not worked out.")
        if s in ("cross_ring", "pin#"): q = push(p, 44, "Pressure push the swivel must hold"); return static_dry([q] + ([c("load", "Side push on one pin", q["value"] * 1000 / 2, "N", "pressure push / 2 pins on each axis", dict(push_N=q["value"] * 1000, pins=2), "shigley")] if s == "pin#" else []), T=f"Sits round a pipe at {T:.0f} K; the heat path was not worked out.", sp="Moves only when the engine is swung; that speed was not set.")
        o = fluid(z) + ([seam(p, *pipe_of(port))] if "weld" in s else [nc("load", "Load", "Only the drag of the passing liquid, which was not worked out.")] if s == "straightener" else [push(p, 44, "Pressure push along the pipe")]) + [flow(port)]; return o + (growth(k.mat, k.ext.max(), T) if s == "bellows" else [])
    m = re.match(r"ln_(tee|y)(_weld)?$", i)
    if m: port = "MFV_OUT" if m[1] == "tee" else "FT_IN"; z = PORTZ[port]; return fluid(z) + [seam(Z(z)[1], *pipe_of(port)) if m[2] else hoop(Z(z)[1], *pipe_of(port), note="Plain-pipe formula at the largest bore. The edge where the branches meet is stressed more; that needs a full strength model."), flow(port)]
    m = re.match(r"ln_(%s)_(.+)" % "|".join(RUN), i)
    if m:
        port = RUN[m[1]]; z = PORTZ[port]; p = Z(z)[1]; T = Z(z)[2]; r, t = pipe_of(port); s = m[2]; ts = f"{T:.0f} K" if T else "liquid oxygen temperature"
        if m[1] in ("vf", "vr"):      # wedge clamp joints
            d = 2 * flange_size(2 * r)["seal_r"]; q = push(p, d, "Pressure push that tries to part the joint")
            if s == "seal": return seal(z)
            if s.startswith("lip"): return fluid(z) + [q, flow(port)]
            return static_dry([q, nc("load", "Pull in one clamp bolt", "Depends on friction in the wedge groove, which was not chosen.")], T=f"Clamped round a joint at {ts}; the heat path was not worked out.")
        if s.startswith("pipe"): return fluid(z) + [hoop(p, r, t), flow(port)] + (growth(k.mat, k.ext.max(), T) if T else [])
        if s.startswith("weld"): return nospin(fluid(z) + [seam(p, r, t)])
        if s.startswith("bellows"): return fluid(z) + [push(p, 2 * r, "Pressure push that tries to stretch the bellows"), flow(port)]
        if s.startswith(("collar", "rod", "braid")): q = push(p, 2 * r, "Pressure push of the bellows it holds"); return static_dry([q] + ([c("load", "Share of one tie rod", q["value"] * 1000 / A["ln_xw_rod#"].n, "N", "push / number of rods", dict(push_N=q["value"] * 1000, rods=A["ln_xw_rod#"].n), "shigley")] if s.startswith("rod") else []), T=f"Sits round a pipe at {ts}; the heat path was not worked out.")
        if re.match("blanket#$|foil#$", s): return static_dry([nc("load", "Load", "It carries only its own few grams; no shaking level was defined.")], T=f"Pipe side at about {ts}, open air outside; the temperature through the wrap was not worked out.")
        return static_dry([nc("load", "Load", "How the pipe's weight, growth and shaking are shared between its clamps and its end joints was not worked out.")] if "band" not in s else None, T=f"Touches a pipe at {ts} or its wrap; the heat path was not worked out.")
    if re.match(r"ln_(d#|o#|s#|tp)_", i): return [nc("pressure", "Fluid pressure on the part", "These drain, purge and tank-pressure tubes have no flow in the engine balance, so no pressure is claimed."), nc("temperature", "Temperature", "No flow was assumed, so no temperature follows."), nc("load", "Load", "Follows from the pressure, which is not claimed."), na("speed", "Movement", STILL)]
    if re.search("union|cap#", i): return [nc("pressure", "Fluid pressure on the part", "The service lines have no flow in the engine balance, so no pressure is claimed."), nc("temperature", "Temperature", ROOMT), nc("load", "Load", "Follows from the pressure, which is not claimed."), na("speed", "Movement", STILL)]
    if not re.match("ln_(g.|p.)_", i): return default(k)
    return static_dry([nc("load", "Load", "It holds light tubes only; no shaking level was defined.")])

def modmass(A, pre): return sum(p["volume"] * 1e-9 * MATERIALS[p["material"]][0] for q, k in A.items() if q.startswith(pre) for p in k.ps)

# ------------------------------------------------------------------ sensors and wiring
PLACES = [("gas in the ring chamber", "gas"), ("cold methane entering the outer wall", "cool_in"), ("warm methane in the plug collector", "warm_in"), ("between the pump wheels", "mid_f"), ("between the turbine wheels", "t2"), ("oxygen before the main valve", "hp_o"), ("oxygen after the main valve", "hp_o"),
          ("methane before the main valve", "hp_f"), ("methane after the main valve", "hp_f"), ("warm methane after the bypass valve", "t3"), ("measures pump inlet", "tank_f"), ("measures pump outlet", "hp_f"), ("measures turbine inlet", "t1")]
TOWN = dict(ch_ring_out_1="warm_out", pl_head="warm_in", tf_inlet_housing="tank_f", tf_turbine_housing="t1", tf_exhaust_housing="t2", vb_body="t1")
def harness(k, A):
    i = k.kind; s = i[3:]; cool = "Wiring space around the engine; the air and metal temperature there was not worked out."
    fam = re.match(r"hw_(press|temp|speed|vibra)(\d+)_", k.p["id"]); fam = fam[1] if fam and not re.search("band|boot", s) else None; nums = {re.match(r"hw_[a-z]+(\d+)", p["id"])[1] for p in k.ps} if fam else set()
    bod = [p for a in A.values() if a.kind.startswith("hw_") for p in a.ps if fam and (m := re.fullmatch(rf"hw_{fam}(\d+)_body", p["id"])) and m[1] in nums]; many = len(bod) > 1
    if fam == "press" and not re.search("body|cell|washer", s): return static_dry([nc("load", "Load", "It carries only its own few grams; no shaking level was defined.")], T=cool, pr="It sits behind the pressure cell, which keeps the fluid out.")
    if fam == "press":
        q = [(p, next((z for t, z in PLACES if t in p["function"]), None)) for p in bod]; q = [(re.sub(r" (body|housing)$", "", p["name"]), z) for p, z in q if z]; v = [Z(z)[1] for _, z in q]
        if not v: return static_dry(T="The place was not matched to the engine balance.", pr="") [1:] + [nc("pressure", "Fluid pressure on the part", "Its places are inside the injector or not named in the engine balance, so none is given.")]
        o = [c("pressure", "Pressures this kind of sensor would read, lowest and highest" if many else "Pressure this sensor would read", [min(v), max(v)] if len(v) > 1 else v[0], "bar", "read from the engine balance at each place", {n: f"{Z(z)[0]}, {Z(z)[1]:.0f} bar" for n, z in q}, "calc", "Averages over time. Sensors on the injector and the oxygen pump are left out of this list, because those parts have no write-up."), nc("temperature", "Temperature of the sensor", "The fluid stands still in the narrow hole, so the sensor is neither as cold nor as hot as the flow; not worked out.")]
        return o + [push(max(v), 8, "Push on the sensor with the highest pressure, over its thread")] + [na("speed", "Movement", STILL)]
    if fam == "temp":
        q = [(p["name"].rsplit(" ", 1)[0], TOWN.get(next((t for t in p.get("near", p["touches"]) if t in TOWN), ""))) for p in bod]; q = [(n, z) for n, z in q if z and Z(z)[2]]; T = [Z(z)[2] for _, z in q]
        if not T: return static_dry(T="The places were not matched to the engine balance.")
        return [nc("pressure", "Fluid pressure on the part", "Differs at every place and some probes sit in dry metal; the pressure sensors next to them are listed instead."), c("temperature", "Fluid temperatures at the probes, lowest and highest", [min(T), max(T)], "K", "read from the engine balance at each place", {n: f"{Z(z)[0]}, {Z(z)[2]:.0f} K" for n, z in q}, "calc", "Probes in the hot walls are left out: " + MELT), nc("load", "Load", OWNERLESS), na("speed", "Movement", STILL)]
    if fam == "speed": return static_dry(T=cool, sp="") [:3] + [c("speed", "Teeth passing the methane pump's sensor", 12 * cv("Methane pump shaft speed") / 60e3, "kHz", "teeth x turns per second", dict(teeth=12, rev_per_min=cv("Methane pump shaft speed")), "geo", "The oxygen pump is left out, because its parts have no write-up.")]
    if fam == "vibra": return static_dry([nc("load", "Shaking level", "No shaking level can be calculated without a running engine.")], T=cool, sp="")[:3] + [c("speed", "Turns per second of the methane pump shaft, one source of shaking", cv("Methane pump shaft speed") / 60, "Hz", "rev/min / 60", dict(rev_per_min=cv("Methane pump shaft speed")), "geo", "The oxygen pump is left out, because its parts have no write-up.")]
    if re.match("box_fix", s): return static_dry([weight(modmass(A, "hw_box_"), 4, "Share of the controller's weight in one bolt")], T=cool)
    return static_dry([nc("load", "Load", "It carries only its own few grams or a light cable; no shaking level was defined.")] if not re.search("chip|board|coil|core|cap#|crystal|magnet|cell", s) else [nc("load", "Load", "Electrical loads were not worked out: the concept has no wiring plan with currents.")], T=cool)

RULE = dict(chamber=chamber, plug=plug, tp_fuel=pump, valves=valve, lines=line, harness=harness)
WITHHELD = {"injector", "structure", "tp_lox"}      # refused by a safety filter while being written; not worked around, so there are no rules for them here
def conditions(kind, A):
    """A: every kind of the whole engine as {kind: K}. Always answers for pressure, temperature, load and speed, even if the answer is 'not calculated'."""
    k = A[kind]; m = k.p["module"]
    if m in WITHHELD: return None
    o = [x for x in RULE[m](k, A) if x]; have = {x["kind"] for x in o}
    for q in ("pressure", "temperature", "load", "speed"):
        if q not in have: o.append(na("speed", "Movement", STILL) if q == "speed" else nc(q, q.capitalize(), "Not worked out for this part."))
    return o
