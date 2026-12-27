"""Can the oxygen pump go together along straight moves? Each step takes a finished group away from its place along one line and measures the
overlap with everything already there. A geometric test on the stored solids; it says nothing about how real hardware is built.
python checks/assembly_tp_lox.py"""
import sys, json, re, numpy as np, buildmod, tp_lox as t
from common import *
P, _ = buildmod.load(["tp_lox"]); D = {p["id"][3:]: buildmod.to_solid(p) for p in P}; Z = np.array([0, 0, 1.0]); used = set(); R = []
def g(*pat): r = [k for k in D for q in pat if re.fullmatch(q, k)]; assert r, pat; return r
def step(words, mov, fix, dir, dist):
    m, f = union([D[k] for k in mov]), union([D[k] for k in fix]); used.update(mov); used.update(fix); worst, at = 0, 0; d = unit(dir)
    for s in np.r_[np.arange(0.25, 3, .5), np.arange(3, dist, 1.0)]:
        v = (m.translate(tuple(d * s)) ^ f).volume()
        if v > worst: worst, at = v, s
    R.append(dict(step=words, moving=len(mov), distance_mm=dist, worst_overlap_mm3=round(worst, 3), at_mm=float(at), passed=bool(worst < 1.0))); print("ok  " if worst < 1 else "FAIL", words, round(worst, 2), "mm3 at", at)
BA, BB, BC = ([f"bearing_{k}_{q}" for q in ("inner", "cage", r"ball\d+")] for k in "abc")
step("upper ball set two into its outer ring", g(*BB), g("bearing_b_outer"), -Z, 20)
step("upper ball set one into its outer ring", g(*BA), g("bearing_a_outer"), Z, 20)
pair = g(r"bearing_[ab]_.*", "bearing_spacer", "preload_spring")
step("carbon segments and coil spring into the upper holder", g(r"carbon_a\d", "garter_a"), g("carbon_holder_a"), Z, 12)
step("carbon segments and coil spring into the lower holder", g(r"carbon_b\d", "garter_b"), g("carbon_holder_b"), -Z, 12)
c = g("sleeve")
step("oxygen-side comb seal over the sleeve", g("lab_ox"), c, Z, 20); c += g("lab_ox")
for w, k in (("oxygen drain ring", ["ox_drain_ring", "wave_a"]), ("upper carbon ring group", ["carbon_holder_a", r"carbon_a\d", "garter_a"]), ("helium purge ring", ["purge_ring"]), ("lower carbon ring group", ["carbon_holder_b", r"carbon_b\d", "garter_b"]),
             ("methane drain ring", ["me_drain_ring", "wave_b"]), ("toothed speed ring", ["speed_wheel"]), ("methane-side comb seal", ["lab_me"])): step(w + " over the sleeve", g(*k), c, -Z, 45); c += g(*k)
step("whole seal cartridge into its housing", c, g("seal_housing"), -Z, 60); h = c + g("seal_housing")
step("clamp ring under the cartridge", g("seal_clamp"), h, -Z, 20); h += g("seal_clamp")
step("bearing pair into the housing", pair, h, Z, 40); h += pair
step("retaining plate", g("bearing_retainer"), h, Z, 20); h += g("bearing_retainer"); step("plate screws", g(r"retainer_screw\d"), h, Z, 20); h += g(r"retainer_screw\d")
v = g("volute"); step("rear wear ring into the scroll housing", g("rear_wear_ring"), v, Z, 50); v += g("rear_wear_ring"); step("bearing housing up to the scroll housing", h + g("seal_bearing"), v, -Z, 40); u = v + h + g("seal_bearing")
step("bearing joint screws", g(r"bearing_screw\d+"), u, -Z, 14); u += g(r"bearing_screw\d+")
step("lower ball set into its outer ring", g(*BC), g("bearing_c_outer"), -Z, 20); w = g("turbine_housing"); step("turbine shaft comb seal", g("turbine_seal"), w, -Z, 25); w += g("turbine_seal")
for q in (g(r"bearing_c_(inner|outer|cage|ball\d+)"), g("preload_spring_low"), g("bearing_c_retainer"), g("long_spacer", "seal_turbine")): step(q[0] + " group into the turbine housing", q, w, Z, 45); w += q
step("pump half on to the turbine half", u, w, Z, 60); a = u + w; step("turbine joint screws", g(r"turbine_screw\d+"), a, Z, 11); a += g(r"turbine_screw\d+")
step("nozzle outer ring over the vanes", g("nozzle_outer"), g("nozzle_inner", r"nozzle_vane\d+"), Z, 15); q = g(r"nozzle_.*"); step("nozzle ring group into the turbine housing", q, a, -Z, 40); a += q
step("blade tip ring", g("tip_seal"), a, -Z, 30); a += g("tip_seal"); step("shaft up through every bore", g("shaft"), a, -Z, 215); a += g("shaft")
step("one blade along its slot", g("blade01"), g("turbine_disc"), Z, 15); step("bladed wheel on to the shaft", g("turbine_disc", r"blade\d+"), a, -Z, 45); a += g("turbine_disc", r"blade\d+")
step("lower lock washer and nut", g("turbine_washer", "turbine_nut"), a, -Z, 30); a += g("turbine_washer", "turbine_nut"); step("exhaust housing", g("exhaust_housing", "seal_exhaust"), a, -Z, 60); a += g("exhaust_housing", "seal_exhaust"); step("exhaust joint screws", g(r"exhaust_screw\d+"), a, -Z, 20); a += g(r"exhaust_screw\d+")
for q in (g("thrust_collar"), g("impeller", "impeller_shroud"), g("inducer"), g("nut_washer", "shaft_nut")): step(q[0] + " on to the shaft", q, a, Z, 70); a += q
i = g("inlet_housing")
for k in ("straightener", "inducer_liner", "front_wear_ring"): step(k.replace("_", " ") + " into the inlet housing", g(k), i, -Z, 60); i += g(k)
step("inlet housing over the rotor", i + g("seal_inlet"), a, Z, 80); a += i + g("seal_inlet"); step("inlet joint screws", g(r"inlet_screw\d+"), a, Z, 19); a += g(r"inlet_screw\d+")
for k, n in (("ox", "oxygen drain"), ("he", "helium purge"), ("me", "methane drain")): _, d = t.drain_axis(k); q = g(k + "_(tube|fitting|cap)"); step(n + " stub into its boss", q, a, d, 30); a += q
for k in ("volute", "turb"): _, d = t.plug_at(k); step(f"spare port plug ({k})", g("plug_" + k), a, d, 15); a += g("plug_" + k)
print("formed in place, not tested:", formed := [k for k in D if k not in used]); ok = all(r["passed"] for r in R); print(len(R), "steps", "PASS" if ok else "FAIL")
json.dump(dict(test="straight-line assembly, oxygen turbopump", steps=R, formed_in_place=formed, passed=ok), open(f"{ROOT}/checks/assembly_tp_lox.json", "w"), indent=1)
