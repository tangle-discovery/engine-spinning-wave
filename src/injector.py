"""Ring injector: face plate with coaxial elements, methane and oxygen chambers, both ring manifolds, igniters.
Heights: face plate 100..105, methane chamber 105..122, divider 122..128, oxygen chamber 128..143 (evening plate 134.8..136), closure up to 152."""
import math, random, numpy as np
from common import *
import layout as L
NI = 120        # facets of every inner surface shared by my own parts
def iring(ri, ro, z0, z1): return cyl(ro, z0, z1, n=NI) - cyl(ri, z0 - 1, z1 + 1, n=NI)
G = "Injector"; rnd = random.Random(7)
CU, N718, N625, S321, S304, MONEL, A286, AG = ("Copper alloy (GRCop-42)", "Nickel alloy 718, machined", "Nickel alloy 625, printed", "Stainless steel 321, tube", "Stainless steel 304L",
    "Nickel-copper alloy K-500", "Alloy steel A286, bolts", "Silver-plated nickel alloy")
rz = lambda r, a, z: polar(r, a, z)
Z_DIV0, Z_DIV1, Z_TOP = 122.0, 128.0, L.Z_INJ_TOP
# ---- elements: three staggered rows, a gap is left at each igniter
ROWS, N_ROW, IGN_AZ, R_IGN = (95.0, 101.0, 107.0), 72, (40.0, 220.0), 101.0
R_CUP, R_ANN, R_POST, R_TIP = 3.1, 2.6, 1.8, 1.4
def elements():
    st = 360 / N_ROW; out = []
    for i, r in enumerate(ROWS):
        for k in range(N_ROW):
            a = st * (k + (0.5 if i == 1 else 0)); p = rz(r, a, 0)
            if min(np.linalg.norm(p - rz(R_IGN, b, 0)) for b in IGN_AZ) > 4.5 + R_CUP + 0.6: out.append((i, a % 360, p))
    return sorted(out, key=lambda e: (e[0], e[1]))
EL = elements()
def mk_post():
    """Origin on the top of the divider plate. Hexagon head with three sideways inlets (swirl), narrow throat, long bore, thin tip."""
    a = np.radians(np.arange(6) * 60); h = 5.6; tip = -(Z_DIV1 - 100.2)
    m = (prism(np.c_[2.9 * np.cos(a), 2.9 * np.sin(a)], 0, h) ^ rev([(0, 0), (2.9, 0), (2.9, h - .5), (2.4, h), (0, h)], 24)) + cyl(2.75, 0, 0.9, n=24)
    m = m + rev([(0, tip), (R_TIP, tip), (R_TIP, -16.2), (R_POST, -15), (R_POST, .1), (0, .1)], 14)
    for k in range(3): m = m + rotz(box(1.3, .5, 3.4, 0, (R_TIP + .55, 0, -23)), 120 * k)          # spacer fins that centre the tip in its cup
    m = m ^ (cyl(R_ANN, tip, -14, n=14) + cyl(4, -14.01, 9))
    bore = rev([(0, tip - 1), (.95, tip - 1), (.95, tip), (.8, tip + .3), (.8, -14.2), (1.15, -13.2), (1.15, -5), (.72, -3.4), (.72, -1.8), (1.3, -.6), (1.3, 4.0), (0, 4.5)], 20)
    return cut(m, [bore] + [rotz(cyl(.72, 0, 5, n=14).rotate((0, 90, 0)).translate((0, .55, 2.6)), 120 * k) for k in range(3)])
def mk_cup():
    """Origin on the injector face. Cup round the tip of the post; four slanted holes let methane in with a twist."""
    m = rev([(0, 0), (R_CUP, 0), (R_CUP, 5), (3.45, 5), (3.45, 5.7), (R_CUP, 5.95), (R_CUP, 11), (2.35, 13.6), (0, 13.6)], 14)
    m = m - rev([(0, -1), (R_ANN + .15, -1), (R_ANN + .15, 0), (R_ANN, .15), (R_ANN, 11.2), (R_POST, 12.6), (R_POST, 14.6), (0, 14.6)], 14)
    return cut(m, [rotz(cyl(.72, 0, 5, n=14).rotate((0, 62, 0)).translate((0, 1.55, 7.6)), 90 * k) for k in range(4)])
# ---- ring manifolds: the side facing the injector stays on one circle (point PT, direction DV), so all runner tubes are alike
class Man: pass
def manifold(T, az0, dv, wall, rmin, pw, dip=0.0):
    m = Man(); m.az0 = az0; m.dv = np.array(dv, float) / np.linalg.norm(dv); m.wall = wall; m.R0 = T["r"]; m.c0 = np.array([T["R"], T["z"]]); m.P = m.c0 - m.dv * T["r"]
    m.r = lambda a: T["r"] * max(rmin, max(0, 1 - abs((a - az0 + 180) % 360 - 180) / 180) ** pw)
    m.dip = lambda a: dip * (lambda t: t * t * (3 - 2 * t))(min(1, max(0, (24 - abs((a - az0 + 180) % 360 - 180)) / 13)))      # sinks under the port flange so its nuts can be reached
    m.c = lambda a: (lambda q: rz(q[0], a, q[1] - m.dip(a)))(m.P + m.dv * m.r(a))
    A = az0 + np.arange(72) * 5.0; C = np.array([m.c(a) for a in A]); R = np.array([m.r(a) for a in A])
    m.outer = sweep(C, R, 32, closed=True); m.inner = sweep(C, R - wall, 24, closed=True); return m
def chain(P, R, n=32):
    """Smooth organic body: balls along a curve, each pair wrapped in a skin."""
    S = [Manifold.sphere(float(r), n).translate(tuple(map(float, p))) for p, r in zip(P, R)]
    return union([Manifold.batch_hull([a, b]) for a, b in zip(S[:-1], S[1:])])
OXM = manifold(L.OX_TORUS, 310.0, (.866, .5), 2.2, .42, .95); FM = manifold(L.F_TORUS, 0.0, (.866, -.5), 2.0, .45, .7, 6.5)
# ---- runner tubes. s = -1, 0, 1: which way the top leans, so they leave along the flow
OX_AZ = [10 + 20 * k for k in range(18)]; F_AZ = [15 * k for k in range(24)]
RO_OX, RI_OX, RO_F, RI_F = 5.2, 3.9, 4.2, 3.0
Z_OXB = 155.0                                      # top of the runner sockets on the closure
def lean(M, a): d = (a - M.az0 + 180) % 360 - 180; return 0 if abs(d) < 1 or abs(abs(d) - 180) < 1 else (-1 if d > 0 else 1)
def ox_line(s, i0=0.0):
    A = rz(OXM.P[0], 4.0 * s, OXM.P[1]); C = rz(101, 0, OXM.P[1] - 14 * .577); u = unit(C - A); return [A + u * i0, C, np.array([101.0, 0, Z_OXB])]
def f_line(s, i0=0.0, end=0.0):
    A = rz(FM.P[0], 3.2 * s, FM.P[1]); C = rz(131.2, 0, 130.0); u = unit(C - A); d = np.array([-.64, 0, -.768]); return [A + u * i0, C, C + unit(d) * (10.4 + end)]
def saddle(ro, k=1.0): return rev([(0, -4), (ro + 2.3 * k, -4), (ro + 1.8 * k, -1.3), (ro + .7 * k, .4), (ro, 1.7), (0, 1.7)], 20)
def neck(line, r, M, a, back, L1, n): return rotz(put(cyl(r, -back, L1, n=n), line[0], line[1] - line[0]), a)
NECK_OX, NECK_F = 3.6, 2.4
def runner(kind, s, r, ext=(0, 0)):
    P = ox_line(s, NECK_OX) if kind == "ox" else f_line(s, NECK_F); return sweep(path(P, 15.0 if kind == "ox" else 9.5, 9), r, 32 if kind == "ox" else 28, extend=ext)
def mk_runner(kind, s): ro, ri = (RO_OX, RI_OX) if kind == "ox" else (RO_F, RI_F); return runner(kind, s, ro) - runner(kind, s, ri, (1, 1))
def tangent_ends(kind, s): P = ox_line(s, NECK_OX) if kind == "ox" else f_line(s, NECK_F); return (P[0], unit(P[1] - P[0])), (P[2], unit(P[2] - P[1]))

def rim_notch(): return cyl(5.0, 133.4, 153, n=20).translate((128.6, 0, 0))      # scallops between the closure bolts
def housings():
    out = rev([(113, 100), (134.4, 100), (135, 100.6), (135, 108.2), (134.2, 109), (122, 109), (120.6, 109.7), (120, 111.2), (120, 126), (124.6, 130.6), (125, 131.4), (125, 142), (100, 142), (100, 100)])
    bore = rev([(0, 99), (113, 99), (113, 105), (112.6, 105), (112.6, 107), (114.4, 107), (115.2, 107.8), (115.2, 119.7), (114.4, 120.5), (111.2, 120.5), (111.2, Z_DIV0), (113.2, Z_DIV0), (113.2, 143), (0, 143)], NI)
    F = L.CH_FLANGE; add, sub = [], []
    for k in range(24):
        if k == 11: continue                          # the drain plug sits here; gussets between the runner tubes
        g = CrossSection.non_zero([np.array([(119, 108.5), (133.4, 108.5), (133.4, 110.2), (126, 119), (124.2, 131), (119, 131)], float)]).extrude(3.0).translate((0, 0, -1.5)).rotate((90, 0, 0)); add.append(rotz(g, 7.5 + 15 * k))
    (_, _), (E, d) = tangent_ends("f", 0)
    for a in F_AZ: add.append(rotz(put(rev([(0, 0), (5.6, 0), (6.1, .5), (6.1, 6), (7.2, 9), (7.2, 15), (0, 15)], 24), E, d), a)); sub.append(rotz(put(cyl(RI_F, -1, 13.2, n=28), E, d), a))
    wallzone = cyl(116.5, 99, 143)
    m = union([out - bore] + [x - wallzone for x in add])
    for b in BOSSES: m = m + (boss_add(b["pos"], b["dir"]) - wallzone); sub += [boss_cut(b["pos"], b["dir"], through=b["_t"]), put(cyl(9.4, 6.0, 30, n=32), b["pos"], b["dir"])]      # hole, and room for the sensor's washer and wrench
    m = m + (put(ccyl(6.0, -6, 3.0, .6), DRAIN[0], DRAIN[1]) - wallzone); sub.append(put(cyl(3.0, -8, 4), *DRAIN))
    sub += around(cyl(F["bolt"] / 2 + .2, 99, 110, n=16).translate((F["pcd_r"], 0, 0)), F["n"], 3.75) + around(cyl(2.5, 129.5, 143, n=16).translate((119, 0, 0)), 48, 3.75)
    sub += [iring(118.5, 120.5, 99, 101.2), iring(114.0, 115.6, 140.8, 143)]
    sub += around(cyl(5.6, 109, 115, n=16).translate((F["pcd_r"], 0, 0)), F["n"], 3.75)   # spot faces for the chamber's nuts
    sub += [x for k, x in enumerate(around(rim_notch(), 48, 0)) if not any(abs((7.5 * k - b["pos_az"] + 180) % 360 - 180) < 4 for b in BOSSES)]
    outer = cut(m, sub)
    inn = rev([(74.6, 100), (89.5, 100), (89.5, 105), (91, 105), (91, Z_DIV0), (89, Z_DIV0), (89, 136), (77, 136), (76.5, 135.5), (76.5, 129), (84, 121.5), (84.4, 120.6), (84.4, 109.9), (83.6, 109), (74.6, 109), (74, 108.4), (74, 100.6)], NI)
    I = L.IN_FLANGE
    rib = CrossSection.non_zero([np.array([(75.4, 108.5), (75.4, 110), (80.5, 118), (80.5, 125), (86, 125), (86, 108.5)], float)]).extrude(2.4).translate((0, 0, -1.2)).rotate((90, 0, 0))
    inn = union([inn] + [x ^ cyl(86, 108, 126) for x in around(rib, 36, 0)])
    inner = cut(inn, around(cyl(I["bolt"] / 2 + .15, 99, 110, n=16).translate((I["pcd_r"], 0, 0)), I["n"], 5) + around(cyl(2.0, 126.5, 137, n=16).translate((82, 0, 0)), 24, 0) + [iring(85.2, 87.0, 99, 101.2), iring(86.3, 88.0, 134.8, 137)]
                + around(cyl(4.6, 109, 114, n=20).translate((I["pcd_r"], 0, 0)), I["n"], 5))
    return outer, inner
IGN_B = [(math.cos(math.radians(t)) * 9.0, math.sin(math.radians(t)) * 9.0) for t in (45, 135, 225, 315)]
def rounded_pts(w, h, r):      # outline (z, y) of a window with round corners
    return [(sx * (h / 2 - r) + r * math.cos(math.radians(t)), sy * (w / 2 - r) + r * math.sin(math.radians(t))) for sx, sy, t0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)) for t in np.linspace(t0, t0 + 90, 3)]
def closure():
    m = rev([(76.5, 136), (113.2, 136), (113.2, 142), (125, 142), (125, 148.3), (124.3, 149), (113.9, 149), (112.4, 151.4), (111.6, 152), (77.3, 152), (76.5, 151.2)]) \
        - rev([(91, 135), (91, 142), (92, 144), (95, 145), (107, 145), (110, 144), (111, 142), (111, 135)], NI)
    add = around(rev([(0, 151), (8.2, 151), (7.8, 153), (6.4, Z_OXB), (0, Z_OXB)], 24).translate((101, 0, 0)), 18, 10)
    for k in range(18):
        a = 20 * k
        if a in (40, 220): continue
        add.append(rotz(prism([(92.4, -1.5), (112.4, -1.5), (112.4, 1.5), (92.4, 1.5)], 151, 154.6) ^ CrossSection.non_zero([np.array([(92.4, 151), (112.4, 151), (112.4, 152.4), (110, 154.6), (94.6, 154.6), (92.4, 152.6)], float)]).extrude(8).translate((0, 0, -4)).rotate((90, 0, 0)), a))
    sub = around(cyl(RI_OX, 143, 156, n=32).translate((101, 0, 0)), 18, 10) + around(cyl(2.65, 141, 150, n=16).translate((119, 0, 0)), 48, 3.75)
    B = L.CONE_BASE; sub += around(cyl(B["bolt"] / 2, Z_TOP - 14, Z_TOP + 1).translate((B["pcd_r"], 0, 0)), B["n"], 7.5)
    sub += around(union([cyl(2.15, 135, 153, n=16), cyl(3.6, 146.6, 153, n=24)]).translate((82, 0, 0)), 24, 0)
    pk = prism(rounded_pts(11, 9, 2.5), 74, 80.2).rotate((0, 90, 0)).translate((0, 0, 143.4)); sub += around(pk, 24, 7.5)
    for a in IGN_AZ:
        p = rz(R_IGN, a, 0); sub += [put(cyl(4.5, 135, 153), p, (0, 0, 1), a), put(ring(5.3, 6.7, 150.8, 153), p, (0, 0, 1), a)]
        sub += [rotz(cyl(1.5, 146.2, 153).translate((R_IGN + x, y, 0)), a) for x, y in IGN_B]
    return cut(union([m] + add), sub + around(rim_notch(), 48, 0))
def perforated_ox():
    m = iring(89, 113.2, 134.8, 136); t = []
    for i, r in enumerate((93.8, 98.4, 103.2, 108.0)):
        n = 48 if r < 100 else 54
        t += [cyl(1.4, 134, 137, n=8).translate(tuple(rz(r, 360 / n * (k + .5 * (i % 2)), 0))) for k in range(n)]
    ig = [rz(R_IGN, a, 0) for a in IGN_AZ]; t = [x for x in t if min(math.hypot((x.bounding_box()[0] + x.bounding_box()[3]) / 2 - p[0], (x.bounding_box()[1] + x.bounding_box()[4]) / 2 - p[1]) for p in ig) > 6.4]
    return cut(m, t + [put(cyl(4.5, 134, 137), p, (0, 0, 1), a) for p, a in zip(ig, IGN_AZ)])
def perforated_f():
    m = iring(111.2, 112.6, 105, 120.5); h = Manifold.cylinder(5, 1.4, 1.4, 8).translate((0, 0, 109)).rotate((0, 90, 0))
    return cut(m, [rotz(h.translate((0, 0, z)), 5.0 * (k + .5 * i)) for i, z in enumerate((109.4, 115.4)) for k in range(72)])
def ox_scroll():
    M = OXM; p = L.PORTS["INJ_OX_IN"]; s = flange_size(p["bore"]); end = 162 - s["t"] - 6; w = M.wall; az = M.az0
    A = lambda r: rz(r, az, 182); T = np.linspace(0, 1, 5)
    pt = lambda t, sg: (1 - t) ** 2 * A(133.5) + 2 * t * (1 - t) * A(128.5) + t * t * M.c(az + sg * 17); stub = lambda r, e: put(cyl(r, 0, end - 128 + e), A(128), p["dir"])
    o = [M.outer, stub(s["od_tube"] / 2, 0)] + [chain([pt(t, g) for t in T], [15.0 * (1 - t) + (M.r(az + 17) + .05) * t for t in T]) for g in (1, -1)]
    i = [M.inner, stub(p["bore"] / 2, 1)] + [chain([pt(t, g) for t in T], [13.0 * (1 - t) + (M.r(az + 17) - w) * t for t in T], 24) for g in (1, -1)]
    for a in OX_AZ:
        l = ox_line(lean(M, a)); back = 3.5; o.append(neck(l, RO_OX, M, a, back, NECK_OX, 32)); o.append(rotz(put(saddle(RO_OX), l[0], l[1] - l[0]), a)); i.append(neck(l, RI_OX, M, a, 5, NECK_OX + 1, 16))
    return union(o) - union(i)
def f_scroll():
    M = FM; p = L.PORTS["INJ_F_IN"]; s = flange_size(p["bore"]); zt = 140 - s["t"] - 6; T = np.linspace(0, 1, 7); b = L.PORTS["INJ_F_BYP"]; sb = flange_size(b["bore"]); eb = 181 - sb["t"] - 6
    pt = lambda t, g: (1 - t) ** 2 * np.array([165.5, 0, 120.0]) + 2 * t * (1 - t) * rz(160, g * 14, 114.5) + t * t * M.c(g * 34)
    rr = lambda t, w: 21.0 * (1 - t) ** 1.3 + (M.r(34) + .05) * (1 - (1 - t) ** 1.3) - w
    o = [M.outer] + [chain([pt(t, g) for t in T], [rr(t, 0) for t in T], 40) ^ cyl(400, 0, zt - 2) for g in (1, -1)] + [cyl(s["od_tube"] / 2, 121, zt).translate((166, 0, 0))]
    i = [M.inner] + [chain([pt(t, g) for t in T], [rr(t, 2.0) for t in T], 28) ^ cyl(400, 0, zt - 3) for g in (1, -1)] + [cyl(p["bore"] / 2, 121, zt + 1).translate((166, 0, 0))]
    c = M.c(62); o += [put(cyl(sb["od_tube"] / 2, 0, eb - np.hypot(*c[:2])), rz(np.hypot(*c[:2]), 62, 118), b["dir"]), put(cyl(12.0, 8.0, 14.5, 9.6), rz(np.hypot(*c[:2]), 62, 118), b["dir"])]
    i += [put(cyl(b["bore"] / 2, 0, eb - np.hypot(*c[:2]) + 1), rz(np.hypot(*c[:2]), 62, 118), b["dir"])]
    for a in F_AZ:
        l = f_line(lean(M, a)); D = 1.5 * M.dip(a); o.append(neck(l, RO_F, M, a, 3 + D, NECK_F, 28)); o.append(rotz(put(saddle(RO_F, .85), l[0] - unit(l[1] - l[0]) * (.6 + 1.1 * M.dip(a)), l[1] - l[0]), a)); i.append(neck(l, RI_F, M, a, 4.5 + D, NECK_F + 1, 14))
    return union(o) - union(i)
# ---- sensor bosses (on the outer housing) and drain
def _b(a, r, z, el, what, of, t): e = math.radians(el); d = radial(a) * math.cos(e) + np.array([0, 0, math.sin(e)]); return dict(pos=tuple(rz(r, a, z)), dir=tuple(d), what=what, of=of, owner="in_outer_housing", pos_az=a, _t=t)
BOSSES = [_b(a, 124.6, 128.6, 45, "pressure", "methane chamber of the injector", 15.2) for a in (97.5, 217.5, 337.5)] + [_b(a, 125, 134.0, 20, "pressure", "oxygen chamber of the injector", 13.4) for a in (82.5, 202.5, 322.5)] \
       + [_b(a, 124.6, 130.0, 45, "vibration", "injector body", 0) for a in (142.5, 262.5)]
DRAIN = (rz(121.5, 172.5, 117.0), radial(172.5) * math.cos(math.radians(25)) + np.array([0, 0, math.sin(math.radians(25))]))
_e = next(e for e in EL if e[0] == 1 and 268 < e[1]); _q = rz(98, _e[1], 0)
PROBES = {"lox": {"oxygen chamber above the evening plate": tuple(rz(101, 100, 139.5)), "oxygen chamber": tuple(rz(98, 95.0, 134.2)), "one oxygen post 5 mm above the face": (*_e[2][:2], 105.0), "far end of the oxygen ring manifold": tuple(OXM.c(130.0))},
          "fuel": {"methane chamber": (*_q[:2], 118.0), "one methane passage near the face": tuple(_e[2] + unit(_e[2]) * 2.0 + [0, 0, 101.6]), "far end of the methane ring manifold": tuple(FM.c(172.0))}}
# ---- igniter, built at az 0 around its own axis, origin on the closure top
def mk_ign_body():
    fl = (rounded([(-8.9, -9.2), (11, -9.2), (11, 9.2), (-8.9, 9.2)], 2.6)).extrude(4.6)
    m = union([fl, cyl(4.5, -(Z_TOP - 100), 1), rev([(0, 4), (8.6, 4), (7.4, 6), (7.4, 7.4), (8.2, 8.2), (8.2, 9.4), (7.4, 10.2), (7.4, 15), (6.9, 15.6), (0, 15.6)], 48)])
    return cut(m, [rev([(0, -60), (2.0, -60), (2.0, -5), (3.6, -2), (3.6, 6), (4.0, 6), (4.0, 17), (0, 17)], 40)] + [cyl(1.65, -1, 6, n=20).translate((x, y, 0)) for x, y in IGN_B] + [cyl(3.4, 4.6, 11, n=24).translate((x, y, 0)) for x, y in IGN_B])
def mk_ign_plug():
    a = np.radians(np.arange(6) * 60); R = 7.4
    m = union([cyl(4.0, 16, 24.6), prism(np.c_[R * np.cos(a), R * np.sin(a)], 24.6, 30.6) ^ rev([(0, 24.6), (6.7, 24.6), (7.4, 25.4), (7.4, 29.8), (6.7, 30.6), (0, 30.6)], 48), ccyl(5.0, 30, 35, .5)])
    return (m - cyl(2.2, 0, 60, n=24)).translate((0, 0, -9))
def mk_ign_core(): return rev([(0, 9), (.7, 9), (.7, 13), (1.5, 14), (2.2, 16), (2.2, 35), (3.4, 35), (3.4, 36.5), (2.9, 37), (2.9, 39), (3.4, 39.5), (3.4, 41), (0, 41)], 24).translate((0, 0, -9))
def mk_ign_cap():
    m = rev([(0, 35), (5.0, 35), (5.6, 35.6), (5.6, 38), (6.2, 38.6), (6.2, 43.4), (5.6, 44), (5.0, 44.6), (0, 44.6)], 40) - rev([(0, 34), (3.4, 34), (3.4, 41), (0, 41)], 24)
    for k in range(20): m = m - cyl(.45, 38.4, 43.6, n=8).translate(tuple(polar(6.35, 18 * k)))
    return (m + rev([(0, 44.5), (3.4, 44.5), (3.4, 49.4), (2.8, 50), (0, 50)], 32)).translate((0, 0, -9))

def mk_wire():
    """Two loops round neighbouring bolt heads and a twisted pair crossing between them, with a short tail. Origin at the first bolt, local X outwards."""
    z, rl, w = 1.42, 4.33, .34; t = math.radians(7.5); c2 = np.array([119 * math.cos(t) - 119, 119 * math.sin(t), 0]); D = np.linalg.norm(c2); u = c2 / D; v = np.array([u[1], -u[0], 0]); b = math.acos(2 * rl / D)
    e = u * math.cos(b) + v * math.sin(b); a0, a1 = e * rl + [0, 0, z], c2 - e * rl + [0, 0, z]
    def pair(C):
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; T, U, V = frames(C); q = 2 * np.pi * d / 3.6
        return [sweep(C + s * .3 * (np.cos(q)[:, None] * U + np.sin(q)[:, None] * V), w, 5) for s in (1, -1)]
    line = lambda a, b, n: a + (b - a) * np.linspace(0, 1, n)[:, None]; tail = spline([a1, a1 + (a1 - a0) * .25 + [0, 0, .5], a1 + (a1 - a0) * .42 + [1.6, 0, 1.9]], 8)
    return one(union([torus(rl, w, z, n=22), torus(rl, w, z, n=22).translate(tuple(c2))] + pair(line(a0, a1, 18)) + pair(tail)) - cyl(5.1, -1, 1.1, n=24) - cyl(5.1, -1, 1.1, n=24).translate(tuple(c2)))

def build():
    P = []; HB, HD, HL, HM = 70.0, 130.0, 230.0, 290.0        # exploded heights
    def add(id, name, fn, mat, solid, ex=(0, 0, 0), t=(), heat=None): P.append(Part("in_" + id, name, G, fn, mat, solid, tuple(float(x) for x in ex), ["in_" + x for x in t], heat))
    T = lambda p, a=0.0: (lambda M: M)(place_matrix(p, (0, 0, 1), a))
    outer, inner = housings()
    add("outer_housing", "Outer injector housing", "Outer wall of the injector: bolts to the ring chamber and lets the warm methane in through its side.", N625, outer, (0, 0, HB), ["methane_evening_ring", "divider", "face_plate"], lambda p: .35 * np.clip((103 - p[:, 2]) / 3, 0, 1))
    add("inner_housing", "Inner injector housing", "Inner wall of the injector: bolts to the cooled inner wall and carries thrust up to the cone.", N625, inner, (0, 0, HB), ["divider", "face_plate"], lambda p: .35 * np.clip((103 - p[:, 2]) / 3, 0, 1))
    holes = [cyl(R_CUP, 99, 106, n=14).rotate((0, 0, a)).translate(tuple(p)) for _, a, p in EL]; ig = [rz(R_IGN, a, 0) for a in IGN_AZ]
    add("face_plate", "Injector face plate", "Copper plate that closes the top of the ring chamber and holds the tips of all injector elements.", CU, cut(iring(89.5, 113, 100, 105), holes + [put(cyl(4.5, 99, 106), p, (0, 0, 1), a) for p, a in zip(ig, IGN_AZ)]), (0, 0, HB - 45), [], lambda p: .75 * np.clip((101.5 - p[:, 2]) / 1.5, 0, 1))
    add("divider", "Divider plate", "Keeps the oxygen above apart from the methane below and carries every oxygen post.", MONEL, cut(iring(89, 113.2, Z_DIV0, Z_DIV1), [cyl(R_POST, 121, 129, n=14).rotate((0, 0, a)).translate(tuple(p)) for _, a, p in EL] + [put(cyl(4.5, 121, 129), p, (0, 0, 1), a) for p, a in zip(ig, IGN_AZ)]), (0, 0, HD))
    add("methane_evening_ring", "Methane evening ring", "Ring full of small holes that spreads the methane evenly before it reaches the elements.", S304, perforated_f(), (0, 0, HB + 35), ["face_plate"])
    add("oxygen_evening_plate", "Oxygen evening plate", "Plate full of small holes that calms the oxygen so every post gets the same share.", MONEL, perforated_ox(), (0, 0, HL - 38), ["closure", "inner_housing", "outer_housing"])
    add("closure", "Injector closure ring", "Closes the oxygen chamber from above and gives the thrust cone a flat place to stand.", MONEL, closure(), (0, 0, HL), ["outer_housing", "inner_housing"])
    word = ("inner", "middle", "outer"); cnt = [0, 0, 0]
    for i, a, p in EL:
        cnt[i] += 1; n = cnt[i]; k = f"{'abc'[i]}{n:02d}"; w = f"{word[i]} row {n}"
        add(f"post_{k}", f"Oxygen post, {w}", "Meters a thin jet of oxygen, sets it spinning and carries it through the methane chamber to the face.", MONEL, inst("post", mk_post, place_matrix(p + [0, 0, Z_DIV1], (0, 0, 1), a)), (0, 0, HD + 38), ["divider", f"cup_{k}"])
        add(f"cup_{k}", f"Methane cup, {w}", "Lets methane in through slanted holes and wraps it round the oxygen jet.", S304, inst("cup", mk_cup, place_matrix(p + [0, 0, 100.0], (0, 0, 1), a)), (0, 0, HB - 22), ["face_plate"])
    for id, nm, fn, s, h, t in (("seal_ch_out", "Outer chamber seal ring", "Soft metal ring that seals the injector to the outer chamber wall.", iring(118.5, 120.5, 100, 101.2), HB - 14, "outer_housing"), ("seal_ch_in", "Inner chamber seal ring", "Soft metal ring that seals the injector to the inner chamber wall.", iring(85.2, 87, 100, 101.2), HB - 14, "inner_housing"),
        ("seal_top_out", "Outer closure seal ring", "Keeps oxygen from leaking out at the outer edge of the closure.", iring(114, 115.6, 140.8, 142), HL - 60, "outer_housing"), ("seal_top_in", "Inner closure seal ring", "Keeps oxygen from leaking out at the inner edge of the closure.", iring(86.3, 88, 134.8, 136), HL - 60, "inner_housing")): add(id, nm, fn, AG, s, (0, 0, h), [t])
    # manifolds
    pbead = lambda k: (lambda p, s: put(weld_bead(s["od_tube"] / 2, 3.0), p["pos"] - p["dir"] * (s["t"] + 6), p["dir"]))(L.PORTS[k], flange_size(L.PORTS[k]["bore"]))
    oxs, fs = ox_scroll().simplify(.012), (f_scroll() - pbead("INJ_F_IN")).simplify(.012)
    add("oxygen_scroll", "Oxygen ring manifold", "Feeds oxygen to all runner tubes; it narrows on the way round because flow keeps leaving it.", MONEL, oxs, (0, 0, HM)); add("methane_scroll", "Warm methane ring manifold", "Feeds the warm methane coming from the turbines evenly round the injector.", N625, fs, (0, 0, HB + 70))
    for kind, AZ, M, H, nm, sc, own, mat, ro in (("ox", OX_AZ, OXM, HM - 24, "Oxygen", "oxygen_scroll", "closure", S321, RO_OX), ("f", F_AZ, FM, HB + 50, "Methane", "methane_scroll", "outer_housing", S321, RO_F)):
        for n, a in enumerate(AZ, 1):
            s = lean(M, a); R = np.eye(4); R[:2, :2] = [[math.cos(math.radians(a)), -math.sin(math.radians(a))], [math.sin(math.radians(a)), math.cos(math.radians(a))]]; (A, u), (B, d) = tangent_ends(kind, s); A, B = R[:3, :3] @ A, R[:3, :3] @ B; u, d = R[:3, :3] @ u, R[:3, :3] @ d
            add(f"{kind}_runner{n:02d}", f"{nm} runner tube {n}", f"Carries its share of {nm.lower()} from the ring manifold to the injector.", mat, inst(f"run_{kind}{s}", lambda: mk_runner(kind, s), R), (0, 0, H), [sc, own], heat_near([A, B], 7.5, .5))
            for q, v, e, wd in ((A + u * (0 if kind == "ox" else 1.35), u, "a", "upper"), (B - d * 1.2, d, "b", "lower")): add(f"{kind}_weld{n:02d}{e}", f"{nm} runner {n}, {wd} weld", "Joins the runner tube for good, without a leak path.", mat, inst(f"weld{kind}" + ("s" if (kind, n, e) == ("f", 1, "a") else ""), lambda: weld_bead(ro, 1.2 if (kind, n, e) == ("f", 1, "a") else 2.4, 32 if kind == "ox" else 28), place_matrix(q, v)), (0, 0, H), [f"{kind}_runner{n:02d}"], lambda p: np.full(len(p), .28))
    for k, nm, sc, h, seg in (("INJ_OX_IN", "Oxygen inlet", "oxygen_scroll", HM, 0), ("INJ_F_IN", "Warm methane inlet", "methane_scroll", HB + 70, 0), ("INJ_F_BYP", "Bypass methane inlet", "methane_scroll", HB + 70, 0)):
        p = L.PORTS[k]; s = flange_size(p["bore"]); id = {"INJ_OX_IN": "ox_port", "INJ_F_IN": "f_port", "INJ_F_BYP": "byp_port"}[k]; q = p["pos"] - p["dir"] * (s["t"] + 6)
        add(id, f"{nm} flange on the injector", "Machined end of the ring manifold where the feed pipe bolts on.", N718, port_flange(p), (0, 0, h), [sc]); add(id + "_weld", f"{nm} flange weld", "Joins the flange to the ring manifold for good.", N718, pbead(k), (0, 0, h), [id, sc], lambda p: np.full(len(p), .3))
    # braze rings under the divider, one per post
    for (i, a, p), n in zip(EL, [sum(e[0] == f[0] for f in EL[:j]) + 1 for j, e in enumerate(EL)]):
        add(f"braze_{'abc'[i]}{n:02d}", f"Braze ring, {word[i]} row {n}", "Silver braze that fixes the post in the divider and keeps the two propellants apart.", AG, inst("braze", lambda: rev([(R_POST - .3, 0), (2.9, 0), (2.8, -.35), (2.2, -.8), (2.0, -1.5), (R_POST - .3, -1.5)], 14) - cyl(R_POST, -3, 1, n=14), place_matrix(p + [0, 0, Z_DIV0], (0, 0, 1), a)), (0, 0, HD + 16), ["divider", f"post_{'abc'[i]}{n:02d}"])
    # weld seams of the ring manifolds
    for M, own, nm, AZ, H, ro in ((OXM, "oxygen_scroll", "Oxygen", (20, 80, 140, 200, 260), HM, .8), (FM, "methane_scroll", "Methane", (52.5, 97.5, 142.5, 217.5, 262.5, 307.5), HB + 70, .8)):
        for n, a in enumerate(AZ, 1):
            da = math.degrees(1.5 / np.hypot(*M.c(a)[:2])); q = [a - da, a - .5 * da, a, a + .5 * da, a + da]
            add(f"{own}_seam{n}", f"{nm} ring manifold weld seam {n}", "Joins two printed lengths of the ring manifold.", MONEL if M is OXM else N625, one(sweep(np.array([M.c(x) for x in q]), [M.r(x) + h for x, h in zip(q, (.05, .5, ro, .5, .05))], 32) - M.outer), (0, 0, H), [own], lambda p: np.full(len(p), .28))
    # struts that carry the oxygen ring manifold
    for n, a in enumerate((0, 60, 120, 180, 240, 300), 1):
        foot = box(9.4, 5.6, 2.4, .5, (119.6, 0, 150.2))
        c = OXM.c(a - 0); rr = OXM.r(a); cx = np.hypot(c[0], c[1]); low = c[2] - rr
        leg = Manifold.batch_hull([box(8.4, 4.2, .6, 0, (119.6, 0, 151.2)), box(5.0, 2.6, .6, 0, ((119.6 + cx) / 2, 0, (151 + low) / 2 - 1))]) + Manifold.batch_hull([box(5.0, 2.6, .6, 0, ((119.6 + cx) / 2, 0, (151 + low) / 2 - 1)), box(rr * 1.3, 5.0, .6, 0, (cx, 0, low + .5))]) + box(rr * 1.45, 6.0, rr * .3 + 1.2, 0, (cx, 0, low + rr * .15 - .4))
        add(f"strut{n}", f"Oxygen manifold strut {n}", "Props the oxygen ring manifold on the closure ring so the runner tubes do not carry its weight.", N718, one(rotz(foot + leg, a) - OXM.outer - oxs), (0, 0, HM - 24), ["closure", "oxygen_scroll"])
    # screws
    for k in range(48): a = 3.75 + 7.5 * k; add(f"closure_bolt{k+1:02d}", f"Closure bolt {k+1}", "Clamps the closure ring down on the outer housing.", A286, inst("cb", lambda: bolt(5, 18.8, "twelve"), place_matrix(rz(119, a, 149), (0, 0, 1), rnd.uniform(0, 60))), (0, 0, HL + 30), ["closure"])
    for k in range(24): add(f"inner_screw{k+1:02d}", f"Inner closure screw {k+1}", "Clamps the closure ring to the inner housing; its head hides below the thrust cone foot.", A286, inst("is", lambda: bolt(4, 19.4, "socket"), place_matrix(rz(82, 15 * k, 146.6), (0, 0, 1), rnd.uniform(0, 60))), (0, 0, HL + 30), ["closure"])
    for n, k in enumerate([k for k in range(0, 48, 2) if k % 8 != 6], 1):
        add(f"wire{n:02d}", f"Locking wire {n}", "Twisted wire that ties two bolts together so neither can shake loose.", S304, inst("wire", mk_wire, place_matrix(rz(119, 3.75 + 7.5 * k, 149), (0, 0, 1), 3.75 + 7.5 * k)), (0, 0, HL + 30), [f"closure_bolt{k+1:02d}", f"closure_bolt{k+2:02d}"])
    for j, a in enumerate(IGN_AZ, 1):
        M = place_matrix(rz(R_IGN, a, Z_TOP), (0, 0, 1), a); w = f"igniter {j}"; H = HL + 90
        add(f"ign{j}_body", f"Torch body of {w}", "Holds the spark and leads its small flame straight down to the injector face.", N718, inst("igb", mk_ign_body, M), (0, 0, H), ["closure", "face_plate"]); add(f"ign{j}_seal", f"Seal ring of {w}", "Seals the igniter where it passes through the closure ring.", AG, inst("igs", lambda: ring(5.3, 6.7, -1.2, 0), M), (0, 0, HL + 50), ["closure"])
        add(f"ign{j}_plug", f"Spark plug shell of {w}", "Screws into the torch body and holds the insulated electrode.", S304, inst("igp", mk_ign_plug, M), (0, 0, H + 28), [f"ign{j}_body"]); add(f"ign{j}_core", f"Spark electrode of {w}", "Insulated centre of the spark plug where the spark jumps.", "Silicon nitride ceramic", inst("igc", mk_ign_core, M), (0, 0, H + 58), [f"ign{j}_plug"])
        add(f"ign{j}_cap", f"Connector cap of {w}", "Knurled cap that takes the ignition cable.", "Aluminium 6061, black anodised", inst("igk", mk_ign_cap, M), (0, 0, H + 88), [f"ign{j}_plug"])
        for k, (x, y) in enumerate(IGN_B, 1): add(f"ign{j}_bolt{k}", f"Bolt {k} of {w}", "Holds the igniter down on the closure ring.", A286, inst("ib", lambda: bolt(3, 10.0, "socket"), M @ place_matrix((x, y, 4.6), (0, 0, 1), rnd.uniform(0, 60))), (0, 0, H + 30), [f"ign{j}_body"])
    add("drain_plug", "Methane chamber drain plug", "Closes the small hole through which the methane chamber can be emptied.", N718, put(bolt(6, 7.5, "hex", True), DRAIN[0] + DRAIN[1] * 3.0, DRAIN[1]), tuple(DRAIN[1] * 40 + [0, 0, HB]), ["outer_housing"])
    # this one bead sits where its tube begins to bend: trim it to the tube
    _q = {x.id: x for x in P}; _w = _q["in_f_weld13a"]; _w.solid = one(solid_of(_w) - solid_of(_q["in_f_runner13"]))
    return P
