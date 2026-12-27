"""Can the plug group go together along straight moves? Each step takes a finished group away from its place along one line and measures the
overlap with everything already there. Limits as in tools/check.py: a step fails when the overlap is deeper than 0.06 mm on average (2V/A) and larger than
0.5 mm3; less than that is the facets of round parts brushing past each other. A geometric test on the stored solids; it says nothing about how real hardware is built.
python checks/assembly_plug.py"""
import sys, json, re, numpy as np, buildmod
from common import *
P, _ = buildmod.load(["plug"]); D = {p["id"][3:]: buildmod.to_solid(p) for p in P}; Z = np.array([0, 0, 1.0]); used = set(); R = []
def g(*pat): r = [k for k in D for q in pat if re.fullmatch(q, k)]; assert r, pat; return r
BB = {k: np.array(v.bounding_box()) for k, v in D.items()}
def near(m, fix, d, dist):
    """Only the fixed parts whose box the moving group can sweep through."""
    b = np.array(m.bounding_box()); lo, hi = np.minimum(b[:3], b[:3] + d * dist), np.maximum(b[3:], b[3:] + d * dist); return [k for k in fix if np.all(BB[k][:3] <= hi) and np.all(BB[k][3:] >= lo)]
def run(m, f, d, dist):
    worst, at, deep = 0, 0, 0
    for s in np.r_[.25, .75, 1.5, 2.5, 4, 6, np.arange(8, dist, 2.5)]:
        w = bad(m, f, d * s)
        if w[0] > worst: worst, at, deep = w[0], s, w[1]
    return worst, at, deep
def bad(m, f, t):
    c = m.translate(tuple(t)) ^ f; v = c.volume(); h = 2 * v / max(c.surface_area(), 1e-9) if v > 1e-9 else 0.0; return (v if v > .5 and h > .06 else 0.0), h, v
def step(words, mov, fix, dir, dist, limit=.5):
    used.update(mov); used.update(fix); m = union([D[k] for k in mov]); fix = near(m, fix, unit(dir), dist) or fix[:1]; f = union([D[k] for k in fix]); w, at, deep = run(m, f, unit(dir), dist)
    if w >= limit: c = (m.translate(tuple(unit(dir) * at)) ^ f).bounding_box(); hit = [k for k in fix if (m.translate(tuple(unit(dir) * at)) ^ D[k]).volume() > .3]; hm = [k for k in mov if (D[k].translate(tuple(unit(dir) * at)) ^ f).volume() > .3]
    R.append(dict(step=words, moving=len(mov), direction=[round(float(x), 2) for x in unit(dir)], distance_mm=dist, worst_overlap_mm3=round(w, 3), mean_depth_mm=round(deep, 3), at_mm=float(at), passed=bool(w < limit)))
    print("ok  " if w < limit else "FAIL", words, round(w, 2), "mm3 at", at, "" if w < limit else (hm[:4], "against", hit[:5], np.round(c, 1)), flush=True); return w < limit
# ---- inner frame, built up along the column
c = g("column")
for f, w in (("frame_tip", None), ("frame_gallery", "web_cone"), ("frame_lower", "web_lower"), ("frame_mid", "web_plug"), ("frame_shoulder", "web_shoulder"), ("frame_upper", "web_wall"), ("frame_deck", None)):
    step(f + " down over the column", g(f), c, Z, 190); c += g(f)
    if w: step("eight " + w + " pieces on to it", g(w + r"\d"), c, Z, 45); c += g(w + r"\d")
step("column nut", g("column_nut"), c, Z, 20); c += g("column_nut"); step("tie rods", g(r"rod\d"), c, Z, 165); c += g(r"rod\d")
step("tie rod upper nuts", g(r"rod_nut_top\d"), c, Z, 15); c += g(r"rod_nut_top\d"); step("tie rod lower nuts", g(r"rod_nut_low\d"), c, -Z, 15); c += g(r"rod_nut_low\d")
# ---- shells round the frame
o = g("gallery_upper"); step("shoulder shell on to the upper gallery", g("shell_shoulder"), o, Z, 40); o += g("shell_shoulder")
step("inner frame down into the shoulder shell", c, o, Z, 60); a = o + c
step("shoulder frame bolts", g(r"frame_bolt\d+"), a, Z, 14); a += g(r"frame_bolt\d+"); step("shoulder frame nuts", g(r"frame_nut\d+"), a, -Z, 14); a += g(r"frame_nut\d+")
step("upper shell down past the deck ring", g("shell_wall"), a, Z, 95); a += g("shell_wall"); used.update(g("shell_weld")); a += g("shell_weld")
step("middle plug shell from below", g("shell_plug"), a, -Z, 100); a += g("shell_plug"); step("lower gallery from below", g("gallery_lower"), a, -Z, 60); a += g("gallery_lower"); step("lower cone shell from below", g("shell_tip"), a, -Z, 60); a += g("shell_tip")
step("collector struts on to the deck ring", g(r"strut\d"), a, Z, 30); a += g(r"strut\d")
fl = g("top_flange"); step("flange bolts into the top flange", g(r"top_bolt\d+"), fl, -Z, 30); fl += g(r"top_bolt\d+"); step("collector ring into the top flange", g("collector"), fl, Z, 40); fl += g("collector")
step("top flange and collector on to the shell", fl, a, Z, 60); a += fl
step("tip distributor from below", g("tip_body"), a, -Z, 60); a += g("tip_body"); step("metering plug", g("meter_plug"), a, -Z, 20); a += g("meter_plug")
# ---- copper skins
step("inner wall down over the shell and flange", g("liner_wall"), a, Z, 120); a += g("liner_wall"); step("shoulder skin from below", g("liner_shoulder"), a, -Z, 170); a += g("liner_shoulder")
step("middle plug skin from below", g("liner_plug"), a, -Z, 180); a += g("liner_plug"); step("lower cone skin from below", g("liner_tip"), a, -Z, 90); a += g("liner_tip")
used.update(g("weld_.*")); a += g("weld_shoulder", "weld_upper", "weld_lower")
step("porous base plate", g("base_plate"), a, -Z, 20); a += g("base_plate"); step("base plate screws", g(r"base_screw\d+"), a, -Z, 15); a += g(r"base_screw\d+")
# ---- cold feed pipe with its shield
q = g("sleeve"); step("spacers into the shield tube", g(r"standoff\d"), q, Z, 240); q += g(r"standoff\d"); step("shield tube end ring", g("sleeve_cap"), q, Z, 10); q += g("sleeve_cap")
wr = g(r"foil\d", r"foil_band\d"); used.update(wr); q += wr
for i in (1, 2, 3, 4): step(f"guide ring {i} over the shield tube", g(f"guide{i}"), q, Z, 240 - 46 * i); q += g(f"guide{i}")
step("shield tube over the feed pipe", q, g("feed_lower"), -Z, 260); q += g("feed_lower"); step("feed pipe and shield down the column", q, a, Z, 270); a += q
for k in ("feed_bellows", "feed_upper"): step(k + " on top", g(k), a, Z, 60); a += g(k)
used.update(g(r"feed_weld\d")); a += g("feed_weld2", "feed_weld3")
# ---- gathering pipe, risers, support
def seek(words, mov, fix, dist, prefer):
    """Finds one straight way out: tries the preferred directions first, then a spread over the sphere."""
    k = np.arange(400) + .5; ph = np.arccos(1 - 2 * k / 400); th = np.pi * (1 + 5 ** .5) * k; Q = [unit(p) for p in prefer] + sorted([np.array([np.cos(t) * np.sin(p), np.sin(t) * np.sin(p), np.cos(p)]) for p, t in zip(ph, th)], key=lambda v: -v[2])
    m = union([D[x] for x in mov]); mb = np.array(m.bounding_box()); f = union([D[x] for x in fix if np.all(BB[x][3:] >= mb[:3] - dist) and np.all(BB[x][:3] <= mb[3:] + dist)]); best = (1e9, None)
    for d in Q:
        w = 0
        for s in (.3, 1, 2, 4, 7, 11, 16, 22, 30, 40, dist):
            w = max(w, bad(m, f, d * s)[0])
            if w > best[0]: break
        if w < best[0]: best = (w, d)
        if w < .5: break
    return step(words, mov, fix, best[1], dist)
step("gathering pipe held in place", g("head"), a, Z, 80); a += g("head")
for i in (1, 4, 2, 5, 3, 6): seek(f"riser {i} between its two ends", g(f"riser{i}"), a, 60, [Z]); a += g(f"riser{i}")
used.update(g(r"riser\d_weld\d")); a += g(r"riser\d_weld\d")
step("support studs", g(r"leg_stud\d"), a, Z, 12); a += g(r"leg_stud\d"); step("support legs", g(r"leg\d"), a, Z, 90); a += g(r"leg\d"); step("support spider down over both pipes", g("spider"), a, Z, 60); a += g("spider")
step("feed pipe collar", g("feed_collar"), a, Z, 30); a += g("feed_collar"); step("support bolts", g(r"leg_bolt\d"), a, Z, 16); a += g(r"leg_bolt\d")
for k in ("inlet_flange", "outlet_flange"): step(k, g(k), a, Z, 40); a += g(k)
used.update(g("outlet_weld")); step("top seal ring", g("top_seal"), a, Z, 20); a += g("top_seal"); step("top flange nuts", g(r"top_nut\d+"), a, Z, 15); a += g(r"top_nut\d+")
print("formed in place, not tested:", formed := [k for k in D if re.fullmatch(r".*weld.*|foil.*", k)]); miss = [k for k in D if k not in used]; print("in no step:", miss); ok = all(r["passed"] for r in R) and not miss; print(len(R), "steps", "PASS" if ok else "FAIL")
json.dump(dict(test="straight-line assembly, plug nozzle group", steps=R, formed_in_place=formed, in_no_step=miss, passed=ok), open(f"{ROOT}/checks/assembly_plug.json", "w"), indent=1)
