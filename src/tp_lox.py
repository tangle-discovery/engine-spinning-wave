"""Oxygen turbopump. Built round a local axis x=y=0, moved to x=OTP_X at the end. z as in the layout.
Rotor turns clockwise seen from above. Top to bottom: swirl-stopping vanes, inducer, impeller + volute (oxygen), paired ball bearings,
labyrinth, oxygen drain, carbon ring, helium purge, carbon ring, methane drain, labyrinth, lower bearing, nozzle ring, turbine (methane).
Facet rule in this file: turned surfaces have 48 facets up to r=16, 72 up to r=30, 96 beyond; mating surfaces share that count."""
import math, numpy as np
from common import *
import layout as L
G = "Oxygen turbopump"; X0 = L.OTP_X
K5, N718, N625, STL = "Nickel-copper alloy K-500", "Nickel alloy 718, machined", "Nickel alloy 625, printed", "Stainless steel 321, tube"
A286, SILV, SIN, CARB, PTFE, B440 = "Alloy steel A286, bolts", "Silver-plated nickel alloy", "Silicon nitride ceramic", "Carbon graphite", "Glass-filled PTFE", "Bearing steel 440C"
def nn(r): return 48 if r <= 16.01 else 72 if r <= 30.01 else 96
def C(r, z0, z1): return cyl(r, z0, z1, n=nn(r))
def T(poly, n): return rev(poly, n)
def RG(ri, ro, z0, z1, c=0.3):
    """Turned ring with small chamfers; each radius has its own facet count."""
    return rev([(0, z0), (ro - c, z0), (ro, z0 + c), (ro, z1 - c), (ro - c, z1), (0, z1)], nn(ro)) - rev([(0, z0 - 1), (ri + c + 1, z0 - 1), (ri, z0 + c), (ri, z1 - c), (ri + c + 1, z1 + 1), (0, z1 + 1)], nn(ri))
def slab(deg, w, r0, r1, z0, z1): return rotz(box(r1 - r0, w, z1 - z0, 0, ((r0 + r1) / 2, 0, (z0 + z1) / 2)), deg)
def plate(xz, y0, y1):
    """Flat web in the x-z plane."""
    return CrossSection.non_zero([np.asarray(xz, float)]).extrude(y1 - y0).rotate((90, 0, 0)).translate((0, y1, 0))
def fin(rz, deg, w):
    """Radial rib: outline in (r,z), thickness w."""
    c = CrossSection.non_zero([np.asarray(rz, float)]).extrude(w).rotate((90, 0, 0)).translate((0, w / 2, 0)); return rotz(c, deg)
def smooth(p, n=11):
    from scipy.interpolate import PchipInterpolator
    p = np.asarray(p, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; t = np.linspace(0, d[-1], n)
    return [tuple(q) for q in np.c_[PchipInterpolator(d, p[:, 0])(t), PchipInterpolator(d, p[:, 1])(t)]]
def ports(k): p = dict(L.PORTS[k]); p["pos"] = p["pos"] - np.array([X0, 0, 0]); return p
def padc(k): p = L.PADS[k]; return p["pos"] - np.array([X0, 0, 0]), p
# ------------------------------------------------------------------ pump scroll (oxygen)
def zc(r): return 348 - (13 - r) * 0.62
def scroll_line(m=42):
    """From the tongue (azimuth -56) clockwise to azimuth -360; section area grows evenly with angle."""
    a = np.linspace(-56, -360, m); r = 13 * np.sqrt((-a) / 360.0); r = np.maximum(r, 4.3); R = 36.0 + r; t = np.radians(a)
    return np.stack([R * np.cos(t), R * np.sin(t), [zc(q) for q in r]], 1), r, a
def out_line(n=15):
    return spline([(49.0, 0, 348), (45.5, -26, 348), (37.5, -48, 348), (34.0, -62, 348), (34, -71.9, 348)], n, (0, -1, 0), (0, -1, 0))
# ------------------------------------------------------------------ turbine scroll (methane)
def sect(cen, a, b, ex, frame_deg=None, K=44):
    t = np.arange(K) * 2 * np.pi / K; c, s = np.cos(t), np.sin(t); u = a * np.sign(c) * np.abs(c) ** (2 / ex); v = b * np.sign(s) * np.abs(s) ** (2 / ex); return u, v
def turb_loft(grow, K=32):
    """Two overlapping lofts: inlet duct + first part of the wrap, then the rest. grow = wall thickness added all round."""
    S = []
    for y in (72.0 if grow > 0 else 76.0, 66, 60, 54, 48, 42, 36, 30, 22, 14, 7):
        f = np.clip((64 - y) / 42, 0, 1); f = f * f * (3 - 2 * f); u, v = sect(0, 17 + (13 - 17) * f + grow, 17 + (11.4 - 17) * f + grow, 2 + 1.0 * f, K=K)
        S.append(np.c_[34 + 3 * f + u, np.full(K, y), 246 + 8.4 * f + v])
    A = []
    for d in list(np.linspace(0, 296, 31)) + ([296 + 1.4 * grow] if grow > 0 else []):     # the shell runs past the passage so that its end is closed
        s = min(1.0, d / 296); q = math.sqrt(1 - 0.86 * s); ri, ro = 24 + 12.5 * (1 - q) / (1 - math.sqrt(.14)), 50 - 4.2 * (1 - q) / (1 - math.sqrt(.14)); b = 11.4 * (0.36 + 0.64 * q) ; u, v = sect(0, (ro - ri) / 2 + grow, b + grow, 3.0, K=K); r = (ri + ro) / 2 + u; t = math.radians(-d)
        A.append(np.c_[r * math.cos(t), r * math.sin(t), 243 + b + v])
    return union([loft_pts(S + A[:12]), loft_pts(A[10:22]), loft_pts(A[20:])])
def tscroll_r(d):
    s = d / 296; q = math.sqrt(1 - 0.86 * s); f = (1 - q) / (1 - math.sqrt(.14)); b = 11.4 * (0.36 + 0.64 * q); return 50 - 4.2 * f, 243 + b, b
PROBES = {"lox": {"oxygen pump inlet": (X0 + 14, 0.0, 412.0), "oxygen impeller exit": (X0 + 36.0 * math.cos(math.radians(200)), 36.0 * math.sin(math.radians(200)), 343.0),
                  "oxygen pump scroll": tuple(np.array([X0, 0, 0]) + scroll_line()[0][25])},
          "fuel": {"oxygen turbine scroll": (X0 + 38 * math.cos(math.radians(-120)), 38 * math.sin(math.radians(-120)), 251.0), "oxygen turbine exhaust": (X0 + 14, 0.0, 205.0)}}
# sensor bosses, local coordinates
def _bosses():
    c, r, a = scroll_line(); out = []
    def B(k, deg, rr, z, up, what, of, owner, thr): d = unit((math.cos(math.radians(deg)), math.sin(math.radians(deg)), up)); out.append(dict(key=k, pos=polar(rr, deg, z), dir=d, what=what, of=of, owner=owner, through=thr))
    i = int(np.argmin(abs(a + 266))); j = int(np.argmin(abs(a + 135)))
    B("in_p", 262, 28.6, 398, 0, "pressure", "oxygen pressure at the pump inlet", "to_inlet_housing", 9)
    B("vol_p", -266, 36 + 2 * r[i] + 2.6, c[i][2], 0, "pressure", "oxygen pressure in the pump scroll", "to_volute", 7)
    B("vol_t", -135, 36 + 2 * r[j] + 2.6, c[j][2], 0, "temperature", "oxygen temperature in the pump scroll", "to_volute", 7)
    ro, z, _ = tscroll_r(65); B("tur_t", -65, ro + 2.3, z, 0, "temperature", "methane temperature entering the oxygen turbine", "to_turbine_housing", 6)
    ro, z, _ = tscroll_r(26); B("tur_p", -26, ro + 2.3, z, 0, "pressure", "methane pressure entering the oxygen turbine", "to_turbine_housing", 6)
    B("spd", 33.75, 27.0, 276.3 + 13 * math.tan(math.radians(32)), math.tan(math.radians(32)), "speed", "speed of the oxygen pump shaft", "to_seal_housing", 17)
    B("vib", 118, 28.6, 391, 0, "vibration", "shaking of the oxygen pump", "to_inlet_housing", 0)
    return out
_B = _bosses()
BOSSES = [dict(pos=np.array(b["pos"]) + [X0, 0, 0], dir=b["dir"], what=b["what"], of=b["of"], owner=b["owner"]) for b in _B]
def bosses_on(m, owner, extra=()):
    q = [b for b in _B if b["owner"] == owner]; return m + union([boss_add(b["pos"], b["dir"], root=4.0) for b in q]), [boss_cut(b["pos"], b["dir"], through=b["through"]) for b in q]
# ------------------------------------------------------------------ hydraulic lines of the impeller, (r,z)
HUB = [(11.0, 362), (11.3, 356), (12.6, 350), (16.5, 344.8), (23, 341.6), (34.0, 340)]
SHI = [(21.5, 362), (21.6, 357), (22.9, 352.4), (26, 349.0), (30, 347.1), (34.0, 346)]
SHO = [(23.3, 362), (23.3, 355.8), (24.8, 352.9), (27.4, 350.7), (31, 348.8), (34.0, 347.8)]
def spline_bar(z0, z1): return (C(7.2, z0, z1) + union([slab(k * 45, 2.6, 0, 9.0, z0, z1) for k in range(8)])) ^ C(8, z0, z1)      # tips stay inside the bearing bores
def lab_void(rg, rv, z0, z1, n):
    """Negative of a comb of n knife teeth: rg = tooth tip radius, rv = groove radius."""
    p = (z1 - z0) / n; q = [(0, z0 - 1), (rg, z0 - 1)]
    for i in range(n): a = z0 + i * p; q += [(rg, a + 0.18 * p), (rv, a + 0.42 * p), (rv, a + 0.72 * p), (rg, a + 0.96 * p)]
    return T(q + [(rg, z1 + 1), (0, z1 + 1)], 48)
def ball(): return Manifold.sphere(3.0, 24)
def bearing_rings(z):
    """7.5 mm wide ball bearing from z up: inner and outer ring, cage. Pitch radius 14, ball radius 3."""
    g = lambda: torus(14, 3.06, z + 3.75, n=72)
    inn = RG(8, 12, z, z + 7.5, .4) - rev([(14 + 3.02 * math.cos(t), z + 3.75 + 3.02 * math.sin(t)) for t in np.arange(20) * 2 * np.pi / 20], 48)
    out = RG(16, 20, z, z + 7.5, .4) - rev([(14 + 3.02 * math.cos(t), z + 3.75 + 3.02 * math.sin(t)) for t in np.arange(20) * 2 * np.pi / 20], 72) - cyl(17.02, z - 1, z + 3.75, n=72)     # no shoulder below the balls: the ring slides over the finished ball set
    cage = RG(12.8, 15.2, z + 0.15, z + 7.35, .25) - union([Manifold.sphere(3.0, 24).transform(place_matrix(polar(14, k * 360 / 11, z + 3.75))[:3]) for k in range(11)])
    return inn, out, cage
# ------------------------------------------------------------------ housings
JV = dict(z=370.0, pcd=43.0, d=5, n=16, a0=11.25)        # inlet housing on volute, screws from above
JW = dict(z=326.0, pcd=41.0, d=5, n=16, a0=0.0)          # seal housing under volute, screws from below
JT = dict(z=273.0, pcd=35.0, d=4, n=16, a0=11.25, skip=(1, 11, 13))    # seal housing on turbine housing, screws from above; three places left out under the speed sensor, methane drain and purge bosses so that the others can be lifted out
JX = dict(z=224.0, pcd=53.5, d=4, n=24, a0=7.5)          # exhaust housing under turbine housing, screws from below
def jpos(j): return [(k, j["a0"] + 360.0 * k / j["n"]) for k in range(j["n"]) if k not in j.get("skip", ())]
def jholes(j, z0, z1, clear=0.15): return [cyl(j["d"] / 2 + clear, z0, z1, n=16).translate(tuple(polar(j["pcd"], a))) for _, a in jpos(j)]
def scallops(j, R, r, z0, z1, keep=0, duct=False):
    """Weight-saving bites out of a flange rim, half way between screws; none within keep degrees of the mounting pad, or under the turbine inlet duct."""
    w = 180.0 / j["n"]; return [cyl(r, z0, z1, n=14).translate(tuple(polar(R, a + w))) for _, a in jpos(j) if abs((a + w) % 360 - 180) > keep and not (duct and 20 < (a + w) % 360 < 95)]
def pad_block(k, back): p, q = padc(k); return box(back - p[0], q["w"], q["h"], 1.0, ((p[0] + back) / 2, 0, p[2]))
def pad_holes(k):
    p, q = padc(k); return [cyl(q["bolt"] / 2, -12, 1, n=24).transform(place_matrix(p + [0, sy * (q["w"] - 14) / 2, sz * (q["h"] - 14) / 2], (-1, 0, 0))[:3]) for sy in (1, -1) for sz in (1, -1)]
def inlet_housing():
    out = [(0, 370), (48, 370), (48, 375.4), (47.4, 376), (34, 376), (31.5, 377.2), (30, 380), (29, 384), (29, 402), (28.4, 404.5), (26.6, 408.5), (24.4, 411), (24.4, 418), (0, 418)]
    m = T(out, 96) + T([(0, 349.2), (35.1, 349.2), (35.5, 349.6), (35.5, 371), (0, 371)], 96) + port_flange(ports("OP_IN"))
    for z in (386.0, 404.0): m = m + T([(20, z - 1.6), (30.6, z - 1.6), (31.2, z - 1), (31.2, z + 1), (30.6, z + 1.6), (20, z + 1.6)], 96)
    m = m + union([fin([(26, 374), (45.5, 374), (45.5, 377.6), (33.4, 388), (31.0, 402), (26, 408)], a, 2.2) for a in range(0, 360, 45) if a not in (180,)])
    m = m + pad_block("OTP_UP", -49.5) + union([plate([(-51, 371.5), (-26, 371.5), (-26, 403), (-29.5, 403), (-51, 397)], y - w / 2, y + w / 2) for y, w in ((0, 4.6), (16.2, 4.0), (-16.2, 4.0))])
    m, bc = bosses_on(m, "to_inlet_housing")
    bore = [C(22, 360, 430), C(24.5, 361, 408), C(27, 340, 363), T([(0, 340), (35.6, 340), (35.6, 349.0), (31.3, 349.7), (28.4, 351.4), (27, 353.4), (0, 354)], 96)]
    spots = [cyl(5.6, 376, 384, n=32).translate(tuple(polar(43, a))) for _, a in jpos(JV)]
    # the lower side of the flange is face to face with the volute: keep pad and webs above it
    return one(cut(m, bore + bc + spots + jholes(JV, 360, 380) + pad_holes("OTP_UP") + [plate([(-47, 382), (-34.5, 382), (-32.5, 384), (-32.5, 398), (-34.5, 399), (-47, 395.5)], -30, 30)] + scallops(JV, 52.2, 6, 360, 380, 40)))
def plug_at(k):
    if k == "volute": c, r, a = scroll_line(); i = int(np.argmin(abs(a + 160))); return polar(36 + 2 * r[i] + 2.6, -160, c[i][2]), radial(-160)
    ro, z, _ = tscroll_r(218); return polar(ro + 2.3, -218, z), radial(-218)
def plug_boss(m, k): p, d = plug_at(k); return m + boss_add(p, d, h=5, root=4), [boss_cut(p, d, h=5, through=6)]
def port_plug():
    a = np.radians(np.arange(6) * 60); return union([prism(np.c_[5.2 * np.cos(a), 5.2 * np.sin(a)], 1.2, 5.2) ^ rev([(0, 0), (5.2, 0), (5.2, 4.7), (4.6, 5.2), (0, 5.2)], 36), ccyl(5.8, 0, 1.4, .3), cyl(4.0, -4.4, .1)])
def volute():
    c, r, a = scroll_line(); o = out_line(); w = 2.8
    e = o[o[:, 1] > -64]; m = sweep(c, r + w, 32, extend=(3, 0)) + sweep(e, 13 + np.linspace(w, 2.0, len(e)), 32, extend=(2, 3)) + port_flange(ports("OP_OUT")) + put((weld_bead(15.0, 2.6) + cyl(15.1, -1.2, 1.2)), (34, -58.8, 348), (0, 1, 0))
    m = m + slab(-44, 13, 37, 43.5, 336, 351)      # solid metal behind the tongue
    # clamp ribs that follow the rolled shell
    bands = union([rotz(prism([(20, -1.4), (75, -1.4), (75, 1.4), (20, 1.4)], 320, 380), -d) for d in (62, 92, 122, 147, 173, 213, 251, 281, 311, 341)])
    m = m + (sweep(c, r + w + 1.6, 28) ^ bands)
    m = m + T([(0, 326), (46, 326), (46.5, 326.5), (46.5, 333.4), (45.9, 334), (40, 335), (40, 348), (43.5, 354), (43.5, 361), (47, 363), (48, 364), (48, 369.5), (47.5, 370), (0, 370)], 96)
    m = m + union([fin([(38, 340), (38, 368), (47, 368), (47.5, 364), (46, 352), (46, 336), (46, 332), (38, 332)], x, 2.4) for x in np.arange(-101, -350, -22.5)])
    for x, wd in ((100, 15), (235, 15)): m = m + rotz(box(12, wd, 7, .7, (50.0, 0, 329.7)), x)       # plain machined pads on the lower flange
    m, bc = bosses_on(m, "to_volute"); m, bp = plug_boss(m, "volute"); bc += bp
    hol = [sweep(c, r, 32), sweep(o, 13, 32, extend=(2, 3)), C(35.5, 347.6, 372), T([(0, 336), (38.2, 336), (38.2, 347.6), (0, 347.6)], 96) - T([(35.5, 330), (40, 330), (40, 339.2), (36.2, 339.2), (35.5, 338.4)], 96),
           C(28, 320, 340), C(30.5, 331, 340), ring(37, 39, 368.8, 372), ring(30, 32, 320, 327.2)]
    hol[6] = C(39, 368.8, 372) - C(37, 368, 373); hol[7] = C(32, 320, 327.2) - C(30, 319, 328)
    pads = [cyl(2.1, -10, 1, n=20).transform(place_matrix(polar(56, x + s, 329.7), radial(x))[:3]) for x in (100, 235) for s in (-4.2, 4.2)]
    return one(cut(m, hol + bc + pads + scallops(JV, 52.2, 6, 366, 372, 40) + jholes(JV, 362.6, 372, 0.07) + jholes(JW, 320, 333.6, 0.07)))
DRAINS = [("ox", 0, 297.5, 12, "Oxygen drain"), ("he", 303.75, 287.0, 16, "Helium purge"), ("me", 258.75, 276.3, 38, "Methane drain")]   # key, azimuth, z at r=18, tilt up, words
def drain_axis(k): _, az, z, up, _ = next(d for d in DRAINS if d[0] == k); u = math.radians(up); d = np.array([math.cos(math.radians(az)) * math.cos(u), math.sin(math.radians(az)) * math.cos(u), math.sin(u)]); return polar(18, az, z), d
def drain_L(k): return {"ox": 15.5, "he": 16.5, "me": 20.0}[k]
def stub_path(k):
    """Centreline of a drain or purge tube, from inside its boss to the free end."""
    p, d = drain_axis(k); n = drain_L(k); ds = p + d * (n - 5)
    if k == "he": return np.array([ds, p + d * (n + 25)])
    hz = unit((d[0], d[1], 0)); e1 = p + d * (n + 24); return path([ds, e1, e1 + unit(hz + np.array([0, 0, {"ox": -.75, "me": -.05}[k]])) * 15], 13, 9)
def _cap(k, why): c = stub_path(k); return dict(pos=c[-1] + [X0, 0, 0], dir=unit(c[-1] - c[-2]), r=3.6, why=why)
# the helium purge stub is not listed: it carries a real screwed cap
CAPS = [_cap("ox", "oxygen drain of the oxygen pump seals, open to the air on purpose"), _cap("me", "methane drain of the oxygen pump seals, open to the air on purpose")]
def seal_housing():
    m = T([(0, 262), (21.6, 262), (22, 262.4), (22, 274), (0, 274)], 72) + T([(0, 273), (39.6, 273), (40, 273.4), (40, 277), (39.5, 277.5), (28, 277.5), (25.4, 279), (24.2, 282), (24, 286), (24, 306), (24.6, 310), (26.5, 313.5), (30, 317), (34, 319), (36, 320), (45.9, 320), (46.5, 320.6), (46.5, 325.5), (46, 326), (0, 326)], 96)
    m = m + C(28, 325, 331)
    for z in (283.6, 303.0, 308.2): m = m + T([(20, z - 1.1), (27.2, z - 1.1), (27.7, z - .6), (27.7, z + .6), (27.2, z + 1.1), (20, z + 1.1)], 96)
    ribs = [x for x in np.arange(11.25, 360, 22.5) if min(abs((x - q + 180) % 360 - 180) for q in (33.75, 0, 303.75, 258.75)) > 12.5 and min(abs((x - q + 180) % 360 - 180) for q in (180,)) > 25]
    m = m + union([fin([(22, 275), (31.0, 275), (30.6, 278.5), (28.6, 284), (28.6, 304), (31, 311), (36, 316.5), (45, 320), (45, 324), (22, 324)], x, 2.2) for x in ribs])
    h = []
    for k, *_ in DRAINS:
        p, d = drain_axis(k); n = drain_L(k); m = m + put(rev([(0, 1), (8.4, 1), (7.6, 6), (6.6, n - 4), (6.6, n - .5), (6.1, n), (0, n)], 40), p, d); h += [put(cyl(3.0, n - 5, n + 3, n=24), p, d), put(cyl(1.8, -1.2 if k != "me" else -.6, n, n=24), p, d)]
    m = m - (C(49, 240, 273) - C(22, 239, 274))      # nothing of this housing below the joint except its spigot and the pad
    m = m + pad_block("OTP_LO", -50.7) + union([plate([(-52, 273.6), (-20, 273.6), (-20, 312), (-26, 310), (-32, 296), (-52, 283)], y - w / 2, y + w / 2) for y, w in ((0, 4.4), (13.2, 3.4), (-13.2, 3.4))])
    m, bc = bosses_on(m, "to_seal_housing"); m = m + put(cyl(7.6, -8, 1, n=48), _B[5]["pos"], _B[5]["dir"])
    inside = [C(20, 308, 327), C(17, 300, 310), C(18, 255, 306.5), C(25, 326, 335)] + [C(20, a, b) - C(17, a - 1, b + 1) for a, b in ((295.6, 299.4), (285.2, 288.8), (274.2, 278.3))]
    scr = [cyl(1.57, 319, 327, n=20).translate(tuple(polar(22.5, k * 60 + 10))) for k in range(6)]
    pock = [cyl(4.6, 277.5, 283, n=16).translate(tuple(polar(35, a))) for _, a in jpos(JT)] + [cyl(5.6, 312, 320, n=16).translate(tuple(polar(41, a))) for _, a in jpos(JW)]
    return one(cut(m, inside + scr + pock + h + bc + pad_holes("OTP_LO") + [plate([(-48.5, 277.5), (-30.5, 277.5), (-30.5, 293.5), (-34, 293.0), (-48.5, 281.8)], -30, 30)] + jholes(JW, 316, 328) + jholes(JT, 270, 279)))
def turbine_housing():
    sh, pa = turb_loft(2.4), turb_loft(0.0); fl = port_flange(ports("OT_IN"))
    m = sh + fl + put((weld_bead(19.4, 3.0) + cyl(19.5, -1.4, 1.4)), (34, 58.2, 246), (0, 1, 0)) + T([(0, 233), (24, 233), (24, 266), (27, 267.4), (39.4, 267.4), (40, 268), (40, 272.6), (39.6, 273), (0, 273)], 96)
    m = m + C(30, 241, 270) + rev([(0, 241), (33.5, 241), (33.5, 257.5), (27, 262), (0, 262)], 96) + T([(0, 240), (50, 240), (48.5, 246), (45.5, 249.6), (0, 249.6)], 96) + T([(0, 241), (50, 241), (50.5, 230.5), (50.5, 224), (0, 224)], 96) + T([(0, 224), (57.6, 224), (58, 224.4), (58, 229.4), (57.4, 230), (50, 231.5), (47, 243), (0, 243)], 96)
    bands = union([rotz(prism([(26, -1.3), (75, -1.3), (75, 1.3), (26, 1.3)], 236, 272), -d) for d in (12, 40, 90, 145, 195, 240)])
    m = m + (turb_loft(4.0) ^ bands)
    m = m + union([fin([(44, 229), (57, 229), (56.4, 231), (52.4, 240), (44, 246)], x, 2.2) for x in np.arange(0, -285, -30)])
    m, bc = bosses_on(m, "to_turbine_housing"); m, bp = plug_boss(m, "turb"); bc += bp
    ann = T([(35.7, 236), (43.8, 236), (43.8, 247), (35.7, 247)], 96)
    hol = [pa, cyl(17, 0, 12, n=72).transform(place_matrix((34, 64, 246), (0, 1, 0))[:3]), ann, C(47, 220, 233), C(22, 262, 275), C(20, 237.7, 263), C(14, 230, 240), C(27.2, 271.8, 275) - C(25.2, 271, 276), C(49.4, 220, 225.2) - C(47.6, 219, 226)]
    hol.append(C(47, 232, 241) - C(24, 231, 242))
    hol += [put(cyl(0.9, 0, b, n=16), polar(19, x, 255), radial(x)) for x, b in ((-30, 8), (-90, 9.5), (-150, 11.5), (-210, 14))]
    return one(cut(m, hol + bc + jholes(JT, 268.4, 275, 0.07) + jholes(JX, 220, 229.0, 0.07) + scallops(JX, 61.6, 5.2, 220, 231, duct=True)))
def exhaust_housing():
    pin = [(19, 199), (19, 209.5), (20, 212), (23, 214.6), (28, 216.2), (36, 217.2), (43, 218.6), (45.6, 220.6), (46.6, 224), (46.6, 225)]
    out = [(0, 206), (21.4, 206), (21.4, 211), (22.6, 212.9), (26, 213.6), (36, 214.7), (44.5, 216), (47, 217.6), (48.2, 219), (57.5, 219), (58, 219.5), (58, 223.6), (57.6, 224), (0, 224)]
    k = lambda q, a, b: q[:a] + smooth(q[a:b], 10) + q[b:]; pin = k(pin, 1, 9); out = k(out, 2, 9)
    m = T(out, 96) + port_flange(ports("OT_OUT"), neck=4.0) + union([fin([(20, 207.5), (24.2, 207.5), (37, 212.6), (47.5, 215.4), (57, 220.5), (57, 223), (20, 223)], 36 * k, 2.2) for k in range(10)])
    pock = [cyl(4.6, 210, 219, n=16).translate(tuple(polar(53.5, a))) for _, a in jpos(JX)]
    return one(cut(m, [T([(0, 199)] + pin + [(0, 225)], 96)] + pock + jholes(JX, 215, 227) + scallops(JX, 61.6, 5.2, 215, 227, duct=True)))
# ------------------------------------------------------------------ rotor
def shaft():
    m = rev([(0, 210.5), (4.9, 210.5), (5.5, 211.1), (5.5, 219), (7.2, 219), (7.2, 232), (9.6, 232), (10, 232.4), (10, 238), (8, 238), (8, 332), (7.2, 332), (7.2, 388), (6, 388), (6, 395.4), (5.4, 396), (0, 396)], 48) + spline_bar(219, 232) + spline_bar(332, 388)
    return m - rev([(0, 205), (3, 205), (3, 322), (0, 325)], 48)
def inducer():
    hub = T([(0, 362), (11, 362), (10.8, 370), (10, 380), (9.5, 388), (0, 388)], 72); B = []; n = 40; th = np.linspace(0, 205, n); S = []
    for t in th:
        z = 385.8 - 20.6 * (t / 205) ** 0.92; g = min(1.0, t / 62.0); f = min(1.0, (205 - t) / 14.0); rt = 9.6 + 12.2 * math.sin(g * math.pi / 2) ** 0.8; h = 0.45 + 0.55 * min(1, t / 30) * (0.35 + 0.65 * f); a = math.radians(t)
        S.append([(rr * math.cos(a), rr * math.sin(a), z + dz) for rr, dz in ((8.8, -h * 1.5), (15, -h * 1.1), (rt, -h * .75), (rt, h * .75), (15, h * 1.1), (8.8, h * 1.5))] if rt > 15.2 else
                 [(rr * math.cos(a), rr * math.sin(a), z + dz) for rr, dz in ((8.8, -h * 1.5), (8.8 + (rt - 8.8) * .5, -h * 1.1), (rt, -h * .75), (rt, h * .75), (8.8 + (rt - 8.8) * .5, h * 1.1), (8.8, h * 1.5))])
    b = loft_pts(S); m = hub + union(around(b, 4)); return one((m ^ C(21.4, 362, 390)) - spline_bar(330, 395))
def impeller():
    back = [(0, 332), (12.5, 332), (13.5, 333), (15, 335.2), (17, 336), (25, 336), (25, 332.4), (27.05, 332.4), (27.05, 337), (33.6, 337), (34, 337.4)]
    hub = T(back + smooth(HUB)[::-1] + [(0, 362)], 72)
    def blade(r0):
        r = np.linspace(r0, 35, 16); th = np.log(r / 11.0) / math.tan(math.radians(36)); s = (r - r0) / (35 - r0); t = 0.55 + 0.45 * np.minimum(1, s * 5); nrm = th + math.pi / 2 - (math.pi / 2 - math.radians(36))
        P = np.c_[r * np.cos(th), r * np.sin(th)]; T_ = np.gradient(P, axis=0); T_ /= np.linalg.norm(T_, axis=1, keepdims=True); N = np.c_[-T_[:, 1], T_[:, 0]] * t[:, None] * 0.8
        return CrossSection.non_zero([np.vstack([P + N, (P - N)[::-1]])]).extrude(24, 5, -34).rotate((0, 0, 0)).translate((0, 0, 338.5))
    reg = T([(9, 361.4), (9, 338.4), (34, 338.4)] + smooth(SHI)[::-1][:-1] + [(21.5, 361.4)], 72)
    bl = union(around(blade(11.2), 6) + around(blade(21.0), 6, 30)) ^ reg
    return one((hub + bl) - spline_bar(330, 395))
def shroud(): return T(smooth(SHI) + smooth(SHO)[::-1], 72)
def yz(pts, r0, r1):
    """Extrude an outline given in (sideways, z) outwards from r0 to r1 along +X."""
    return CrossSection.non_zero([np.asarray(pts, float)]).extrude(r1 - r0).transform(np.array([[0, 0, 1, r0], [1, 0, 0, 0], [0, 1, 0, 0]], float))
NB, NV = 48, 24
def broot(g=0.0): return prism([(30.2, -1.45), (31.4, -1.45), (33.0, -0.75), (34.8, -0.75), (34.8, 0.75), (33.0, 0.75), (31.4, 1.45), (30.2, 1.45)], 222, 231)
def bblade():
    u = np.linspace(-1, 1, 15); z = 226.5 + 4.1 * u; a = 1.55 - 0.25 - 3.1 * (1 - u ** 2) ** 0.9; b = 1.55 + 0.25 - 1.15 * (1 - u ** 2)
    af = yz(np.vstack([np.c_[a, z], np.c_[b, z][::-1]]), 35.5, 45) ^ C(43.5, 220, 233)
    w = math.radians(360 / NB / 2); pl = (C(36, 222, 231) - C(34.5, 221, 232)) ^ prism([(0, 0), (40 * math.cos(w), -40 * math.sin(w)), (40 * math.cos(w), 40 * math.sin(w))], 221, 232)
    return one(af + pl + broot())
def tdisc():
    m = T([(0, 219), (12.6, 219), (13, 219.4), (13.4, 222), (16, 224.8), (22, 225.8), (27, 225.4), (29, 222.4), (29.4, 222), (34.5, 222), (34.5, 231), (29.4, 231), (29, 230.6), (27, 228.6), (22, 228.4), (16, 229.4), (13.6, 231.2), (13, 231.6), (12.8, 232), (0, 232)], 96)
    r = broot() ; return one(cut(m, around(r, NB) + [spline_bar(215, 235)] + [cyl(1.6, 215, 235, n=16).translate(tuple(polar(20.5, k * 45 + 22.5))) for k in range(8)]))
def nvane():
    s = np.linspace(0, 1, 16); z = 240.6 - 7.6 * s; y = 3.6 - 7.4 * s ** 2.3; T_ = np.c_[np.gradient(y), np.gradient(z)]; T_ /= np.linalg.norm(T_, axis=1, keepdims=True); N = np.c_[-T_[:, 1], T_[:, 0]] * (0.28 + 1.05 * np.sin(np.pi * np.clip(s * .85 + .13, 0, 1)) ** 1.0)[:, None]
    P = np.c_[y, z]; return one(yz(np.vstack([P + N, (P - N)[::-1]]), 34, 46) ^ (C(43.5, 232.6, 240.9) - C(36, 230, 243)))
def wave(ri, ro, h, t=0.7, k=6):
    A = (h - t) / 2; m = ring_n(ri, ro, 0, t, 72)
    def f(p): a = np.arctan2(p[:, 1], p[:, 0]); return np.c_[p[:, 0], p[:, 1], p[:, 2] + A + A * np.cos(k * a)]
    return m.warp_batch(f)
def ring_n(ri, ro, z0, z1, n): return cyl(ro, z0, z1, n=n) - cyl(ri, z0 - 1, z1 + 1, n=n)
def garter():
    n, k = 32, 5; a = np.arange(n * k) * 2 * np.pi / (n * k); b = a * n; r = 15.02 - 0.42 * np.cos(b)
    return sweep(np.stack([r * np.cos(a), r * np.sin(a), 0.42 * np.sin(b)], 1), 0.2, 5, closed=True)
def carbon():
    return one(RG(11, 14.4, 0, 3.6, .25) ^ prism([(0, 0), polar(40, .6)[:2], polar(80, 60)[:2], polar(40, 120)[:2]], -1, 5))
def lock_nut(r_in, r_hex, z0, z1):
    a = np.radians(np.arange(6) * 60 + 15); return prism(np.c_[r_hex * np.cos(a), r_hex * np.sin(a)], z0, z1) ^ rev([(0, z0), (r_hex * .93, z0), (r_hex, z0 + .6), (r_hex, z1 - .8), (r_hex * .87, z1), (0, z1)], 48)
def cupwasher(r_in, ro, z0, up):
    m = ring_n(r_in, ro, 0, 1.0, 48) + union([slab(k * 60 + 15, 3.6, ro - 3.4, ro - .2, .5, 1) for k in range(6)])
    return m.translate((0, 0, z0))
def twist_wire(P, extra=6.0):
    """Twisted pair of locking wire along a straight or bent centreline."""
    C_ = np.asarray(P, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C_, axis=0), axis=1))]; t = np.linspace(0, d[-1], int(d[-1] / 1.1) + 2); Q = np.c_[[np.interp(t, d, C_[:, k]) for k in range(3)]].T
    a = np.arange(8) * 2 * np.pi / 8; rr = 0.32 + 0.24 * np.abs(np.cos(a)) ** 1.5; S = [np.c_[rr * np.cos(a + x * 2 * np.pi / 3.6 / 1.0), rr * np.sin(a + x * 2 * np.pi / 3.6 / 1.0)] for x in t]
    _, U, V = frames(Q); S = np.array(S); return loft_pts(Q[:, None] + S[..., :1] * U[:, None] + S[..., 1:] * V[:, None])     # common.sweep(section=) fails: read-only array handed to earcut
# ------------------------------------------------------------------ everything together
ROTOR = {"shaft", "inducer", "impeller", "impeller_shroud", "nut_washer", "shaft_nut", "thrust_collar", "sleeve", "speed_wheel", "long_spacer", "turbine_disc", "turbine_washer", "turbine_nut"}
def build():
    P = []; rng = np.random.default_rng(7); T0 = np.eye(4); T0[0, 3] = X0
    DZ = dict(inlet=75, volute=22, seal=-22, turb=-66, exh=-112)
    def bb(s): b = s.bounding_box(); return (b[2] + b[5]) / 2
    def add(id, name, fn, mat, solid, where, touches=(), dv=(0, 0, 0), notes=""):
        """solid: Manifold, or (key, make, 4x4). where: a housing name (moves with it), or 'core': seals and still parts laid out in one line beside the housings, the rotor in a second line."""
        if isinstance(solid, tuple): k, mk, M = solid; q = inst(k, mk, T0 @ np.vstack([np.asarray(M, float)[:3, :4], [0, 0, 0, 1]])); zc_ = bb(q.solid)
        else: q = solid.translate((X0, 0, 0)); zc_ = bb(q)
        rot = where == "core" and (id in ROTOR or id.startswith("blade")); e = np.array([80.0, 0, DZ[where]]) if where != "core" else np.array([290.0 if rot else 200.0, 0, (zc_ - 300) * 1.15])
        P.append(Part("to_" + id, name, G, fn, mat, q, tuple(float(x) for x in e + np.asarray(dv, float)), ["to_" + t for t in touches], notes=notes))
    I = lambda z=0, a=0: place_matrix((0, 0, z), (0, 0, 1), a)
    # housings
    HI, HV, HS, HT, HX = (f().simplify(0.02) for f in (inlet_housing, volute, seal_housing, turbine_housing, exhaust_housing))
    add("inlet_housing", "Oxygen pump inlet housing", "Leads liquid oxygen from the tank line straight down into the pump and closes the top of the pump.", K5, HI, "inlet", ["volute"])
    add("volute", "Oxygen pump scroll housing", "Collects the fast oxygen leaving the impeller in a growing spiral passage and turns its speed into pressure.", K5, HV, "volute", ["seal_housing"])
    add("seal_housing", "Oxygen pump bearing and seal housing", "Holds the upper bearings and the seal stack that keeps oxygen and methane apart.", N718, HS, "seal", ["turbine_housing"])
    add("turbine_housing", "Oxygen pump turbine housing", "Wraps warm methane gas round the turbine and feeds it evenly to the nozzle ring.", N625, HT, "turb", ["exhaust_housing"])
    add("exhaust_housing", "Oxygen pump turbine exhaust housing", "Gathers the spent methane gas below the turbine and leads it out through one pipe.", N718, HX, "exh")
    for k, nm, r0, r1, z, w1, w2 in (("inlet", "Inlet", 37, 39, 368.8, "inlet_housing", "volute"), ("bearing", "Bearing", 30, 32, 326, "volute", "seal_housing"), ("turbine", "Turbine", 25.2, 27.2, 271.8, "turbine_housing", "seal_housing"), ("exhaust", "Exhaust", 47.6, 49.4, 224, "turbine_housing", "exhaust_housing")):
        n = 72 if r1 < 30 else 96; m = ring_n(r0, r1, z, z + 1.2, n) if r0 != 30 else cyl(32, 326, 327.2, n=96) - cyl(30, 325, 328, n=72)
        add(f"seal_{k}", f"Oxygen pump {nm.lower()} joint seal ring", "Soft-plated metal ring, squeezed in its groove so the housing joint does not leak.", SILV, m, dict(inlet="volute", bearing="seal", turbine="turb", exhaust="exh")[k], [w1, w2], (0, 0, 16))
    # joint screws
    wired = {}
    def screws(j, key, plain, z, dn, grip, owner, where, wirek=()):
        for i, (k, a) in enumerate(jpos(j)):
            p = polar(j["pcd"], a, z); w = k in wirek
            if w:
                q = k - k % 2; ch = unit(polar(1, j["a0"] + 360 / j["n"] * (q + 1)) - polar(1, j["a0"] + 360 / j["n"] * q)); M = place_matrix(p, (0, 0, 1), 0, np.cross(ch, (0, 0, 1)))
            else: M = place_matrix(p, (0, 0, dn), float(rng.uniform(0, 30)))
            add(f"{key}_screw{i+1:02d}", f"{plain} screw {i+1}", "Clamps two pump housings together.", A286, (f"tob{j['d']}_{grip}_{w}", lambda: bolt(j["d"], grip, "twelve", w), M), where, [owner], (0, 0, 26 * dn))
            if w: wired[k] = P[-1]
    screws(JV, "inlet", "Oxygen pump inlet joint", 376.0, 1, 13.0, "inlet_housing", "inlet", (0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15))
    screws(JW, "bearing", "Oxygen pump bearing joint", 320.0, -1, 13.2, "seal_housing", "seal")
    screws(JT, "turbine", "Oxygen pump turbine joint", 277.5, 1, 8.7, "seal_housing", "seal")
    screws(JX, "exhaust", "Oxygen pump exhaust joint", 219.0, -1, 9.8, "exhaust_housing", "exh")
    hh = 5 * 0.9 * 0.62
    for i, k in enumerate((0, 2, 4, 10, 12, 14)):
        a, b = (polar(43, 11.25 + 22.5 * q, 376 + hh) for q in (k, k + 1)); u = unit(b - a); o = unit(a + b - [0, 0, 2 * a[2]])
        line = path([a - u * 5.2, b + u * 6.5, b + u * 9.5 + o * 5 + np.array([0, 0, 2.5])], 2.2, 15)
        s = cut(twist_wire(line), [solid_of(wired[q]).translate((-X0, 0, 0)) for q in (k, k + 1)] + [HI])
        s = max(s.decompose(), key=lambda q: q.volume())
        add(f"lockwire{i+1}", f"Oxygen pump locking wire {i+1}", "Ties two screws together so that neither can shake loose.", STL, s, "inlet", [wired[k].id[3:], wired[k + 1].id[3:]], (0, 0, 30))
    # inlet internals
    drill = [boss_cut(b["pos"], b["dir"], through=14) for b in _B if b["key"] == "in_p"]
    hubb = rev([(0, 396.6), (3.6, 396.6), (4.4, 397.6), (4.8, 400), (4.6, 404), (3.6, 407.4), (2.0, 409.8), (0.7, 410.9), (0, 411)], 48)
    vane = union([rotz(CrossSection.hull_points(np.array([(4.0, 407.2), (22.6, 406.0), (22.6, 392.6), (4.0, 397.0)])).extrude(1.3).rotate((90, 0, 0)).translate((0, .65, 0)), 22.5 + 45 * k) for k in range(8)])
    add("straightener", "Oxygen inlet flow straightener", "Eight fixed vanes stop the incoming oxygen from spinning, so the pump gets a calm, even flow.", N718, one(cut(RG(22, 24.5, 391, 408) + hubb + (vane - (C(40, 380, 412) - C(23, 379, 413))), drill)), "core", ["inlet_housing", "inducer_liner"])
    grooves = [T([(21, z), (22.7, z), (22.7, z + 1.1), (21, z + 1.1)], 72) for z in (367, 373)]
    add("inducer_liner", "Inducer tunnel liner", "Replaceable smooth tunnel round the inducer; its grooves calm the flow at the blade tips.", SILV, cut(RG(22, 24.5, 363, 391), grooves), "core", ["inlet_housing", "front_wear_ring"])
    fw = C(27, 356, 363) - lab_void2(23.65, 24.6, 356, 363, 3); add("front_wear_ring", "Front wear ring of the oxygen impeller", "Close-fitting ring that limits how much oxygen leaks back from the impeller outlet to its inlet.", SILV, fw, "core", ["inlet_housing"])
    bw = C(30.5, 331, 336) - lab_void2(27.4, 28.3, 331, 336, 3); add("rear_wear_ring", "Rear wear ring of the oxygen impeller", "Close-fitting ring behind the impeller that sets the pressure on its back and so balances the push on the shaft.", SILV, bw, "core", ["volute"])
    # rotor
    SH = shaft(); add("shaft", "Oxygen pump shaft", "Carries the turning power of the turbine up to the inducer and impeller.", N718, SH, "core", ["sleeve", "turbine_disc", "impeller"])
    add("inducer", "Oxygen pump inducer", "Four long screw blades pull oxygen in and raise its pressure a little, so that it does not boil in the impeller.", K5, inducer().simplify(0.008), "core", ["shaft", "impeller", "nut_washer"])
    add("impeller", "Oxygen pump impeller", "Twelve backswept blades throw the oxygen outwards; this makes most of the pump's pressure.", K5, impeller().simplify(0.008), "core", ["shaft", "impeller_shroud", "thrust_collar"])
    add("impeller_shroud", "Oxygen impeller front cover", "Closes the front of the impeller passages and turns with the blades.", N718, shroud(), "core", ["impeller"], (0, 0, 14))
    add("nut_washer", "Upper shaft lock washer", "Bent tabs keep the shaft nut from turning.", STL, cupwasher(6, 9.4, 388, 1), "core", ["shaft"])
    nz = rev([(0, 389), (8.6, 389), (8.6, 391), (7.6, 393), (6.6, 394.6), (6.2, 395), (0, 395)], 48) ^ prism([polar(8.6 if k % 2 else 8.2, k * 15)[:2] for k in range(24)], 388, 396)
    add("shaft_nut", "Upper shaft nut", "Clamps the inducer, impeller, bearings and sleeve into one solid turning stack.", K5, nz - C(6, 380, 400), "core", ["shaft", "nut_washer"])
    add("thrust_collar", "Impeller spacer ring", "Sets the distance from the upper bearing to the impeller.", N718, RG(8, 12.4, 326, 332), "core", ["impeller", "bearing_a_inner"])
    sl = RG(8, 11, 262, 308) + T([(10, 296.6), (13.0, 296.6), (13.8, 297.2), (13.8, 298.0), (13.0, 298.6), (10, 298.6)], 48) - C(8, 200, 400)
    add("sleeve", "Seal sleeve", "Hard smooth sleeve on the shaft: all seals run against it, and its thrower disc flings leaking oxygen towards the drain.", "Cobalt alloy 188", sl, "core", ["shaft"])
    gear = one(cut(RG(11, 14.0, 274.2, 277.6, .2), [slab(k * 20, 1.9, 12.4, 16, 270, 280) for k in range(18)]))
    add("speed_wheel", "Toothed speed ring", "Eighteen teeth pass the speed sensor on every turn, so the shaft speed can be counted.", "Magnet steel", gear, "core", ["sleeve"])
    sp = C(11, 245.5, 262) - C(8, 200, 400) - union([T([(9.4, z), (12, z), (12, z + 2.2), (9.4, z + 2.2)], 48) for z in (248, 251.6, 255.2, 258.8)])
    add("long_spacer", "Lower bearing spacer", "Grooved spacer between the lower bearing and the seal sleeve.", "Cobalt alloy 188", sp, "core", ["shaft", "sleeve", "bearing_c_inner"])
    words = {"a": ("Upper bearing one", 318.5), "b": ("Upper bearing two", 308.0), "c": ("Lower bearing", 238.0)}
    for k, (w, z) in words.items():
        i_, o_, c_ = (( 'tobrg%d' % q, (lambda q=q: bearing_rings(0.0)[q]), I(z + 7.5) @ np.diag([1.0, -1, -1, 1]) if (q == 1 and k == "a") else I(z)) for q in range(3)); hs = "turbine_housing" if k == "c" else "seal_housing"
        add(f"bearing_{k}_inner", f"{w} inner ring", "Turns with the shaft and gives the balls their inner track.", B440, i_, "core", ["shaft"]); add(f"bearing_{k}_outer", f"{w} outer ring", "Sits still in the housing and gives the balls their outer track.", B440, o_, "core", [hs])
        add(f"bearing_{k}_cage", f"{w} ball cage", "Keeps the balls evenly spaced and wipes a dry lubricating film onto them.", PTFE, c_, "core", [f"bearing_{k}_ball01"], (0, 34, 0))
        for i in range(11): u = radial(i * 360 / 11); add(f"bearing_{k}_ball{i+1:02d}", f"{w} ball {i+1}", "Hard, light ceramic ball that carries the shaft with very little friction.", SIN, ("toball", ball, place_matrix(polar(14, i * 360 / 11, z + 3.75))), "core", [f"bearing_{k}_inner", f"bearing_{k}_outer"], u * 10)
    add("bearing_spacer", "Upper bearing inner spacer", "Keeps the two upper inner bearing rings a fixed distance apart.", N718, RG(8, 11.4, 315.5, 318.5), "core", ["bearing_a_inner", "bearing_b_inner"])
    add("preload_spring", "Upper bearing preload spring", "Wavy spring that pushes the two upper outer bearing rings apart so that the balls never rattle.", N718, ("wave_u", lambda: wave(16.6, 19.6, 3.0), I(315.5)), "core", ["bearing_a_outer", "bearing_b_outer"])
    add("preload_spring_low", "Lower bearing preload spring", "Wavy spring that keeps the lower bearing gently loaded.", N718, ("wave_u", lambda: wave(16.6, 19.6, 3.0), I(245.5)), "core", ["bearing_c_outer", "bearing_c_retainer"])
    add("bearing_c_retainer", "Lower bearing retaining ring", "Screwed ring that holds the lower bearing in the turbine housing.", N718, one(cut(RG(14.4, 20, 248.5, 253), [slab(k * 60, 3, 13, 17, 251, 254) for k in range(6)])), "core", ["turbine_housing"])
    ret = cut(RG(15.4, 24.8, 326, 329), [C(20.4, 325, 326.3)] + [cyl(1.6, 320, 335, n=20).translate(tuple(polar(22.5, k * 60 + 10))) for k in range(6)] + [cyl(1.5, 320, 335, n=12).translate(tuple(polar(18.0, k * 45 + 22.5))) for k in range(8)])
    add("bearing_retainer", "Upper bearing retaining plate", "Keeps the upper bearings from leaving their housing; its holes let cold oxygen through to cool them.", K5, ret, "core", ["seal_housing"])
    for k in range(6): add(f"retainer_screw{k+1}", f"Upper bearing plate screw {k+1}", "Fixes the upper bearing retaining plate.", A286, ("tos3", lambda: bolt(3, 9.4, "socket"), place_matrix(polar(22.5, k * 60 + 10, 329), (0, 0, 1), float(rng.uniform(0, 60)))), "core", ["bearing_retainer"], (0, 0, 18))
    # seal stack, top (oxygen) to bottom (methane)
    dpaths = [(k, put(cyl(1.8, -9, 12, n=24), *drain_axis(k))) for k, *_ in DRAINS]
    add("lab_ox", "Oxygen-side comb seal", "Row of knife edges close to the shaft sleeve that throttles the oxygen leaking down from the bearings.", K5, C(18, 300, 306.5) - lab_void(11.35, 13.0, 300, 306.5, 5), "core", ["seal_housing", "ox_drain_ring"])
    def drain_ring(z0, z1, web0, web1, zh): return one(cut(RG(15, 18, z0, z1) + (C(16, web0, web1) - C(11.6, web0 - 1, web1 + 1)), [cyl(1.25, 13, 20, n=14).rotate((0, 90, 0)).translate((0, 0, zh)).rotate((0, 0, 30 * k)) for k in range(12)] + ([put(cyl(1.0, -17, 0, n=16), _B[5]["pos"], _B[5]["dir"])] if z0 < 280 else [])))
    add("ox_drain_ring", "Oxygen drain ring", "Ring with twelve windows; leaked oxygen collects here and leaves through its own drain.", "Cobalt alloy 188", drain_ring(295, 300, 295, 295.8, 297.6), "core", ["seal_housing", "carbon_holder_a"])
    hold = lambda: RG(16.4, 18, 0, 5.5) + (C(17, 0, 1.1) - C(11.5, -1, 2))
    add("carbon_holder_a", "Upper carbon ring holder", "Steel cup that carries the upper carbon ring.", STL, ("tohold", hold, I(289.5)), "core", ["seal_housing", "purge_ring"])
    F = np.diag([1.0, -1, -1, 1]); Mb = I(284.5) @ F
    add("carbon_holder_b", "Lower carbon ring holder", "Steel cup that carries the lower carbon ring.", STL, ("tohold", hold, Mb), "core", ["seal_housing", "purge_ring"])
    for q, w, M0, h, sp_z in (("a", "Upper", I(290.6), "carbon_holder_a", 294.2), ("b", "Lower", I(283.4) @ F, "carbon_holder_b", 279.0)):
        for i in range(3): R = np.eye(4); R[:3, :3] = place_matrix((0, 0, 0), (0, 0, 1), 120 * i + 30)[:3, :3]; u = radial(120 * i + 90); add(f"carbon_{q}{i+1}", f"{w} carbon seal segment {i+1}", "Soft carbon block that rides on the sleeve and closes the gap between oxygen side and methane side.", CARB, ("tocarbon", carbon, M0 @ R), "core", ["sleeve", h], (u[0] * 9, (u[1] if q == "a" else -u[1]) * 9, 0))
        add(f"garter_{q}", f"{w} carbon ring coil spring", "Thin coil spring round the carbon segments that hugs them to the shaft.", N718, ("togarter", garter, M0 @ I(1.8)), "core", [f"carbon_{q}1"], (0, -26, 0))
        add(f"wave_{q}", f"{w} carbon ring wave spring", "Pushes the carbon ring flat against its holder.", N718, ("towave_s", lambda: wave(12.2, 14.2, 0.8, 0.3), I(sp_z)), "core", [f"carbon_{q}1"], (0, 26, 0))
    pr = C(18, 284.5, 289.5) - lab_void(11.35, 12.0, 284.5, 289.5, 2) - (C(20, 285.5, 288.5) - C(16.2, 285, 289)) - T([(0, 286.1), (13.6, 286.1), (13.6, 287.9), (0, 287.9)], 48) - union([cyl(0.9, 12, 18, n=12).rotate((0, 90, 0)).translate((0, 0, 287)).rotate((0, 0, 36 * k)) for k in range(10)])
    add("purge_ring", "Helium purge ring", "Feeds helium in between the two carbon rings, so that any leak is helium moving outwards and oxygen never meets methane.", "Copper alloy (GRCop-42)", one(pr), "core", ["seal_housing", "carbon_holder_a", "carbon_holder_b"])
    add("me_drain_ring", "Methane drain ring", "Ring with twelve windows; leaked methane collects here and leaves through a second, separate drain.", "Cobalt alloy 188", drain_ring(273.5, 279, 278.2, 279, 275.8), "core", ["seal_housing", "carbon_holder_b"])
    add("lab_me", "Methane-side comb seal", "Row of knife edges that throttles the methane creeping up from the turbine.", N718, C(18, 265, 273.5) - lab_void(11.35, 13.0, 265, 273.5, 6), "core", ["seal_housing", "me_drain_ring"])
    add("seal_clamp", "Seal stack clamp ring", "Screwed ring that holds the whole seal stack in its housing.", N718, one(cut(RG(12.2, 18, 262, 265), [slab(k * 90 + 20, 3, 11, 15, 260, 263.4) for k in range(4)])), "core", ["seal_housing", "lab_me"])
    # turbine
    add("turbine_seal", "Turbine shaft comb seal", "Limits the gas that slips past the shaft above the turbine wheel.", N718, C(14, 233, 237.3) - lab_void(10.35, 11.6, 233, 237.3, 4), "core", ["turbine_housing"])
    add("nozzle_inner", "Turbine nozzle inner ring", "Holds the inner ends of the turbine nozzle vanes.", N718, RG(24, 36, 232.6, 241), "core", ["turbine_housing", "nozzle_vane01"]); add("nozzle_outer", "Turbine nozzle outer ring", "Holds the outer ends of the turbine nozzle vanes.", N718, RG(43.5, 47, 232.6, 241), "core", ["turbine_housing", "nozzle_vane01", "tip_seal"])
    for i in range(NV): add(f"nozzle_vane{i+1:02d}", f"Oxygen turbine nozzle vane {i+1}", "Fixed curved vane that speeds up the methane gas and aims it at the turbine blades.", "Cobalt alloy 188", ("tovane", nvane, I(0, 360 / NV * i)), "core", ["nozzle_inner", "nozzle_outer"], radial(360 / NV * i) * 8)
    add("tip_seal", "Turbine blade tip ring", "Smooth ring close round the blade tips, so that little gas slips past them.", N625, one(cut(RG(43.9, 47, 224, 232.6), [T([(43, z), (44.7, z), (44.7, z + .8), (43, z + .8)], 96) for z in (227.6,)])), "core", ["turbine_housing", "exhaust_housing"])
    add("turbine_disc", "Oxygen pump turbine wheel", "Holds the turbine blades and turns their push into the power that drives the pump.", N718, tdisc(), "core", ["shaft", "blade01"])
    for i in range(NB): add(f"blade{i+1:02d}", f"Oxygen turbine blade {i+1}", "Turns the fast methane jet round and is pushed along by it.", "Cobalt alloy 188", ("toblade", bblade, I(0, 360 / NB * i)), "core", ["turbine_disc"], radial(360 / NB * i) * 14)
    add("turbine_washer", "Lower shaft lock washer", "Bent tabs keep the turbine nut from turning.", STL, cupwasher(5.5, 10.5, 218, 0), "core", ["shaft", "turbine_disc"])
    add("turbine_nut", "Lower shaft nut", "Clamps the turbine wheel to the shaft.", N718, lock_nut(5.5, 8.2, 212, 218) - C(5.5, 200, 230), "core", ["shaft", "turbine_washer"])
    # drain and purge stubs
    for k, az, z, up, w in DRAINS:
        p, d = drain_axis(k); n = drain_L(k); M = place_matrix(p + d * n, d, float(rng.uniform(0, 60))); hz = unit((d[0], d[1], 0)); c = stub_path(k)
        fn = {"ox": "Leads leaked oxygen safely away on its own.", "he": "Brings helium to the space between the carbon rings.", "me": "Leads leaked methane safely away, far from the oxygen drain."}[k]
        add(f"{k}_tube", f"{w} tube", fn, STL, tube(c, 3.0, 1.8), "seal", ["seal_housing"], hz * 34)
        add(f"{k}_fitting", f"{w} fitting", "Screwed connection that holds the small tube in its boss.", N718, ("tofit6", lambda: tube_fitting(6), M), "seal", [f"{k}_tube", "seal_housing"], hz * 20)
        if k == "he": add("he_cap", "Helium purge cap", "Keeps dirt out of the purge line until a helium supply is connected.", N718, lock_nut(3, 6, -9, 3).transform(place_matrix(p + d * (n + 25), d)[:3]) - put(cyl(3.0, -10, 0, n=24), p + d * (n + 25), d), "seal", ["he_tube"], hz * 48)
    for k, nm, w in (("volute", "Oxygen pump scroll spare port plug", "volute"), ("turb", "Oxygen turbine spare port plug", "turb")):
        p, d = plug_at(k); add(f"plug_{k}", nm, "Closes a spare measuring port that is not in use.", N718, ("toplug", port_plug, place_matrix(p + d * 5, d, float(rng.uniform(0, 60)))), w, [{"volute": "volute", "turb": "turbine_housing"}[k]], d * 26)
    # cold jacket on the outer side of the inlet housing
    def puff(m): return m.warp_batch(lambda p: np.c_[p[:, :2] * (1 + 0.017 * np.cos(np.arctan2(p[:, 1], p[:, 0]) * 14)[:, None] * np.sin((p[:, 2] - 381) / 27 * np.pi)[:, None].clip(0, 1) * (np.hypot(p[:, 0], p[:, 1]) > 30)[:, None]), p[:, 2]])
    prof = lambda d: rev([(25, 381.4 - 0), (35.5 + d, 381.4), (37.4 + d, 383.4), (37.8 + d, 388), (37.4 + d, 393), (37.8 + d, 398), (36.6 + d, 403), (33 + d, 407), (30 + d, 408.6), (25, 408.6)], 96)
    wedge = lambda a, b: prism([(0, 0), polar(90, a)[:2], polar(140, (a + b) / 2)[:2], polar(90, b)[:2]], 370, 420); s0, s1 = puff(prof(0)), puff(prof(0.7)); jw = wedge(-68, 76)
    add("jacket_felt", "Oxygen inlet insulation pad", "Fibre pad that slows the warming of the cold inlet housing.", "Ceramic fibre blanket", one((s0 ^ jw) - HI), "inlet", ["inlet_housing"], (40, 0, 0))
    add("jacket_skin", "Oxygen inlet insulation skin", "Thin shiny foil that protects the fibre pad and reflects heat.", "Gold-coated polyimide foil", one(((s1 - s0) ^ jw) - HI), "inlet", ["jacket_felt"], (52, 0, 0))
    s2 = puff(prof(1.5))
    for i, (a, b) in enumerate(((385.2, 388.8), (400.6, 403.6))): add(f"jacket_strap{i+1}", f"Oxygen inlet insulation strap {i+1}", "Holds the insulation pad tight against the housing.", STL, one(((s2 - s1) ^ jw ^ cyl(60, a, b)) - HI), "inlet", ["jacket_skin"], (66, 0, 0))
    return P
def lab_void2(rg, rv, z0, z1, n):
    p = (z1 - z0) / n; q = [(0, z0 - 1), (rg, z0 - 1)]
    for i in range(n): a = z0 + i * p; q += [(rg, a + 0.18 * p), (rv, a + 0.42 * p), (rv, a + 0.72 * p), (rg, a + 0.96 * p)]
    return T(q + [(rg, z1 + 1), (0, z1 + 1)], 72)
