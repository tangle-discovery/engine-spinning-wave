"""Methane turbopump. Built round its own shaft (local axis = Z) and moved to x = FTP_X at the end.
Seen from above everything turns anticlockwise (+angle). Flow: in at the top, inducer, wheel 1, crossover, wheel 2, scroll, out to the front;
warm methane in at the back, tapered manifold, nozzle ring, wheel, vane ring, wheel, outlet vanes, out at the bottom."""
import numpy as np, math
import layout as L
from common import *
G = "Methane turbopump"; X0 = L.FTP_X; OFF = np.array([X0, 0, 0.0])
M_HOUS, M_PRINT, M_TOP, MCU = "Aluminium casting A357", "Nickel alloy 625, printed", "Titanium 6Al-4V", "Copper alloy (GRCop-42)"
M718, MTI, MBOLT, MSIL, MCAR, MPT, M440, MSI, MCO, MK = ("Nickel alloy 718, machined", "Titanium 6Al-4V", "Alloy steel A286, bolts", "Silver-plated nickel alloy",
    "Carbon graphite", "Glass-filled PTFE", "Bearing steel 440C", "Silicon nitride ceramic", "Cobalt alloy 188", "Nickel-copper alloy K-500")
# ---- planes and radii (local)
Z_J1, Z_J2, Z_J3, Z_J4 = 369.0, 326.0, 284.0, 224.0      # joints: inlet housing / scroll housing / centre housing / turbine housing / exhaust housing
PCD1, N1, PCD2, N2, PCD3, N3, PCD4, N4 = 50.5, 24, 40.5, 18, 47.0, 18, 42.5, 18
RIBS_IN = [30, 60, 90, 120, 150, 210, 255, 300, 330]; EARS = (90, 210, 300); RIBS_C = [10 + 40 * k for k in range(9)]
VP_R, VP_Z, VP_MAX = 37.0, 348.0, 11.0                    # pump scroll: inner radius, middle height, largest section radius
NS = 82                                                 # facets round the large bodies
VT_R, VT_TOP = 39.5, 268.5                                # turbine manifold: inner radius and flat top
PORT = {k: dict(L.PORTS[k], pos=L.PORTS[k]["pos"] - OFF) for k in ("FP_IN", "FP_OUT", "FT_IN", "FT_OUT")}
def loc(q): return tuple(np.asarray(q, float) + OFF)
# ---- small tools
def rg(ri, ro, z0, z1): n = 90 if ro > 30 else 60; return rev([(ri, z0), (ro, z0), (ro, z1), (ri, z1)], n)
def tubelet(C, ro, ri): return sweep(C, ro, 14) - sweep(C, ri, 10, extend=(1, 1))
def bez(p, n=14): t = np.linspace(0, 1, n)[:, None]; a, b, c, d = [np.array(q, float) for q in p]; return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t ** 3 * d
def smooth(pts, n=24):
    from scipy.interpolate import PchipInterpolator
    P = np.array(pts, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; t = np.linspace(0, d[-1], n); return np.c_[PchipInterpolator(d, P[:, 0])(t), PchipInterpolator(d, P[:, 1])(t)]
def rrev(poly, r=1.2, n=None):
    """Revolved outline with every corner blended by radius r (cast and printed skins)."""
    c = CrossSection.non_zero([np.asarray(poly, float)]) if CrossSection.non_zero([np.asarray(poly, float)]).area() > 0 else CrossSection.non_zero([np.asarray(poly, float)[::-1]])
    J = JoinType.Round; c = c.offset(-r, J, 2.0, 8).offset(2 * r, J, 2.0, 8).offset(-r, J, 2.0, 8).simplify(0.2); return Manifold.revolve(c, int(n or nseg(max(p[0] for p in poly))), 360.0)
def plate(poly, t, deg, c=0.0):
    """Upright plate: outline in (radius, height), thickness t, standing at angle deg."""
    q = np.asarray(poly, float); a = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]); q = q if a > 0 else q[::-1]
    m = CrossSection.non_zero([q]).extrude(t).translate((0, 0, -t / 2)).rotate((90, 0, 0)); return rotz(m, deg)
def blade(H, S, th, t, eh=0.6, es=0.6, nh=2, dth=0.0):
    """Curved blade between two flow lines H and S (radius, height), angle th in degrees along them, thickness t. eh/es: mm it runs on past the lines."""
    H, S, th = np.asarray(H, float), np.asarray(S, float), np.radians(np.asarray(th, float)); n = len(H); t = np.broadcast_to(np.asarray(t, float), (n,)); LL = np.linalg.norm(S - H, axis=1)
    hh = np.linspace(0, 1, nh); G_ = np.zeros((n, nh, 3))
    for j, h in enumerate(hh):
        f = (-eh + h * (LL + eh + es)) / LL; q = H + (S - H) * f[:, None]; a = th + math.radians(dth) * f; G_[:, j] = np.c_[q[:, 0] * np.cos(a), q[:, 0] * np.sin(a), q[:, 1]]
    du, dv = np.gradient(G_, axis=0), np.gradient(G_, axis=1); N = np.cross(du, dv); N /= np.linalg.norm(N, axis=2, keepdims=True); off = N * (t[:, None, None] / 2)
    return loft_pts([np.vstack([(G_ + off)[i], (G_ - off)[i][::-1]]) for i in range(n)])
def taper(n, t, le=0.35, te=0.45, k=0.12): s = np.linspace(0, 1, n); return t * np.minimum(1, np.minimum(le + (1 - le) * np.sqrt(np.clip(s / k, 0, 1)), te + (1 - te) * np.clip((1 - s) / k, 0, 1)))
def foil(chord, a1, a2, tmax, n=6, tte=0.35):
    """Blade section: x along the axis (flow), y sideways. a1, a2 = metal angles in and out, degrees."""
    s = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n)); m1, m2 = math.tan(math.radians(a1)), math.tan(math.radians(a2)); y = chord * (m1 * s + (m2 - m1) * s ** 2 / 2); a = np.arctan(m1 + (m2 - m1) * s)
    th = tmax * (2.6 * np.sqrt(s) * (1 - s) ** 0.9 * 0.95) + tte * s * (1 - 0.0) + 0.12; x = s * chord
    U = np.c_[x - np.sin(a) * th / 2, y + np.cos(a) * th / 2]; D = np.c_[x + np.sin(a) * th / 2, y - np.cos(a) * th / 2]; return np.vstack([U, D[::-1]])
def vane(z_top, chord, radii, angs, tmax, stack=0.5):
    """Radial aerofoil: flow runs DOWN from z_top. radii: list, angs: (in, out) at each radius."""
    out = []
    for r, (a1, a2), t in zip(radii, angs, np.broadcast_to(tmax, (len(radii),))):
        f = foil(chord, a1, a2, t); f[:, 1] -= f[:, 1].mean(); a = f[:, 1] / r; out.append(np.c_[r * np.cos(a), r * np.sin(a), z_top - f[:, 0]])
    return loft_pts(out)
def outline(a, b, p, k=26):
    t = np.arange(k) * 2 * np.pi / k; c, s = np.cos(t), np.sin(t); return np.c_[a * np.sign(c) * np.abs(c) ** (2 / p), b * np.sign(s) * np.abs(s) ** (2 / p)]
def duct(rows, grow=0.0):
    """Solid through rows (centre, sideways unit vector, half width, half height, squareness)."""
    return loft_pts([np.asarray(c) + outline(a + g, b + g, p) @ np.array([e, (0, 0, 1.0)]) for (c, e, a, b, p), g in zip(rows, np.broadcast_to(grow, (len(rows),)))])
NR, ND = 44, 11
NB1, NB2, NV1, NV2, NVO = 49, 47, 31, 43, 13             # blades and vanes: wheel 1, wheel 2, nozzle ring, middle ring, outlet
NIB, NVD, NVR, NVS, NIN = 6, 13, 11, 15, 3                       # pump: long (and short) wheel blades, crossover vanes out, back in, scroll vanes, inducer blades
NBALL, NTOOTH, NPEG, NCOOL, NDRH, NSLOT, NWAVE = 11, 12, 8, 8, 9, 72, 6
TEETH = dict(cover=4, stage=5, disc=5, turbine=9, stator=3)       # labyrinth teeth
D_BAL, D_DRAIN = 5.0, 4.8                                        # small outside pipes
def scroll_rows(kind):
    """Pump scroll grows with angle and leaves to the front; turbine manifold arrives from the back and shrinks with angle."""
    R = []
    if kind == "pump":
        a0, a1 = 225.0, 547.5
        for a in np.linspace(a0, a1, NR):
            f = (a - a0) / (a1 - a0); r = 3.0 + (VP_MAX - 0.3 - 3.0) * math.sqrt(max(f, 0) * 0.94 + 0.06 * f * f); R.append((polar(VP_R + r, a, VP_Z), radial(a), r, r, 2.0))
        p0, q = R[-1][0], PORT["FP_OUT"]["pos"]; C = spline([p0, (p0 + q) / 2 + [-1.2, 0, 0], q + [0, 10, 0]], ND, t0=polar(1, a1 + 90), t1=(0, -1, 0)); r0 = R[-1][2]
        for i, c in enumerate(C[1:]): f = (i + 1) / (ND - 1); T = unit(np.gradient(C, axis=0)[i + 1]); r = r0 + (11.0 - r0) * f; R.append((c, np.cross(T, (0, 0, 1.0)) * 1.0, r, r, 2.0))
    else:
        a0, a1 = 150.0, 472.5; q = PORT["FT_IN"]["pos"]; S = []
        for a in np.linspace(a0, a1, NR):
            f = 1 - 0.92 * (a - a0) / (a1 - a0); w, h = 4.5 + 16.0 * f, 10.0 + 24.0 * math.sqrt(f); S.append((polar(VT_R + w / 2, a, VT_TOP - h / 2), radial(a), w / 2, h / 2, 5.0))
        c1 = S[0][0]; C = spline([q + [0, -10, 0], (q + c1) / 2 + [1.0, -1.0, -0.6], c1], ND, t0=(0, -1, 0), t1=polar(1, a0 + 90)); g = np.gradient(C, axis=0)
        for i, c in enumerate(C[:-1]):
            f = i / (ND - 1); T = unit(g[i]); e = unit(np.cross(T, (0, 0, 1.0))); R.append((c, e, 15 + (S[0][2] - 15) * f, 15 + (S[0][3] - 15) * f, 2.0 + 3.0 * f * f))
        R += S
    return R
def turned(row, a):
    """The same section moved on by a degrees round the axis: closes the thin end of a scroll skin."""
    c, e, *q = row; R = np.array([[math.cos(math.radians(a)), -math.sin(math.radians(a)), 0], [math.sin(math.radians(a)), math.cos(math.radians(a)), 0], [0, 0, 1.0]]); return (R @ np.asarray(c), R @ np.asarray(e), *q)
def hoop(rows, i, grow, w=2.4):
    """Stiffening hoop standing round a scroll at row i."""
    c, e, a, b, p = rows[i]; T = unit(np.cross((0, 0, 1.0), e)); o = lambda g, d: np.asarray(c) + T * d + outline(a + g, b + g, p, 22) @ np.array([e, (0, 0, 1.0)])
    return loft_pts([o(grow - 0.7, -w / 2), o(grow, -w / 2 + 0.7), o(grow, w / 2 - 0.7), o(grow - 0.7, w / 2)])
def teeth(r0, r1, z0, z1, n, w=0.35):
    """Labyrinth: n sharp-tipped rings from r0 out to r1 (or inwards if r1 < r0) between z0 and z1."""
    p = (z1 - z0) / n; return [[(r0 - (0.2 if r1 > r0 else -0.2), z0 + p * (k + .5) - p * .3), (r0, z0 + p * (k + .5) - p * .3), (r1, z0 + p * (k + .5) - w / 2), (r1, z0 + p * (k + .5) + w / 2), (r0, z0 + p * (k + .5) + p * .3), (r0 - (0.2 if r1 > r0 else -0.2), z0 + p * (k + .5) + p * .3)] for k in range(n)]
def fit5():
    """Short screwed tube nut, 5 mm tube, 5.6 long."""
    a = np.radians(np.arange(6) * 60); return (prism(np.c_[4.9 * np.cos(a), 4.9 * np.sin(a)], 0, 4.2) ^ rev([(0, 0), (4.4, 0), (4.95, .6), (4.95, 3.7), (4.4, 4.2), (0, 4.2)], 24)) + rev([(0, 4), (3.7, 4), (3.7, 4.8), (3.1, 5.6), (0, 5.6)], 24) - cyl(2.5, -1, 7)
def ringq(ri, ro, z0, z1): return [(ri, z0), (ro, z0), (ro, z1), (ri, z1)]
def rcs(polys, n):
    """Revolve several outlines joined into one, so that no slivers appear between them."""
    c = CrossSection.non_zero([np.asarray(polys[0], float)])
    if c.area() < 1e-6: c = CrossSection.non_zero([np.asarray(polys[0], float)[::-1]])
    for p in polys[1:]:
        q = CrossSection.non_zero([np.asarray(p, float)]); c = c + (q if q.area() > 1e-6 else CrossSection.non_zero([np.asarray(p, float)[::-1]]))
    return Manifold.revolve(c.simplify(0.02), int(n), 360.0)
# ------------------------------------------------------------------ flow lines
def meridian(kind):
    if kind == 1: return bez([(10, 392), (10.4, 382), (17, 374.5), (30, 374.5)], 10), bez([(20.5, 392), (20.6, 384.5), (23.5, 379.7), (30, 379.5)], 10)
    return bez([(11.5, 359.3), (11.8, 351.5), (18, 345.5), (30, 345.5)], 10), bez([(18.5, 359.3), (18.7, 354.0), (22, 350.7), (30, 350.5)], 10)
GAS_SHROUD = smooth([(33.3, 224.2), (32.6, 221.4), (29.5, 219.2), (24, 217.5), (19.6, 215.2), (17.5, 211.8), (17, 208), (17, 206)], 12)
GAS_CONE = smooth([(25.3, 226), (25.1, 224.7), (23.4, 223.6), (20.4, 222.5), (15, 220.4), (10, 216.5), (6, 212), (2.5, 208.7), (0.0, 208.0)], 12)
ROOF = smooth([(42.5, 267.9), (39.5, 267.9), (33, 267.0), (28, 263.3), (25.5, 257.5)], 9)

# splines: (from, to, shaft radius there, spline tip radius, count). Tip radii shrink towards both ends, so every wheel slides over the splines it must pass.
SPL = dict(inducer=(396, 404, 6.4, 7.1, 12), wheel1=(373, 384, 7.2, 7.9, 14), wheel2=(343.5, 353, 8.1, 8.8, 14), turbine=(228, 252, 8.0, 8.9, 14))
def splines(k, z0=None, z1=None):
    a, b, r, tip, n = SPL[k]; a, b = a if z0 is None else z0, b if z1 is None else z1; return union([box(tip - 5, 1.6, b - a, 0, ((tip + 5) / 2, 0, (a + b) / 2)).rotate((0, 0, 360 * i / n)) for i in range(n)])
def shaft_solid():
    pts = [(3.6, 226), (7.4, 226), (8, 226.6), (8, 254), (8.6, 254), (9, 254.4), (9, 298.6), (10, 298.6), (10, 299.4), (9, 299.4), (9, 326), (8.9, 326), (8.9, 342), (8.1, 342), (8.1, 360), (8, 360), (8, 371.5), (7.2, 371.5), (7.2, 393), (6.4, 393), (6.4, 408), (5.9, 408.5), (3.6, 408.5)]
    return union([rev(pts, 64)] + [splines(k) for k in SPL])
def bearing(add, inst_, k, nm, z0, flip, ex, holds):
    """Angular-contact ball bearing, bore 18, outside 34, width 8. Ring shapes are stored once (bottom at z=0) and turned over when flip."""
    zc = z0 + 4; g = lambda: torus(13.0, 2.53, 4, n=60); b = f"tf_brg{k}"; M = place_matrix((0, 0, z0 + (8 if flip else 0)), (0, 0, -1 if flip else 1))
    inner = lambda: rev([(9, 0), (11.2, 0), (11.7, .5), (11.7, 7.6), (11.3, 8), (9, 8)], 60) - g(); outer = lambda: rev([(14.4, 0), (17, 0), (17, 8), (15.65, 8), (15.65, 4.0), (14.4, 4.0)], 60) - g()
    cage = lambda: rev([(12.15, .5), (13.95, .5), (13.95, 7.5), (12.15, 7.5)], 66) - union([cyl(2.53, 0, 20, n=20).rotate((0, 90, 0)).rotate((0, 0, 360 * i / NBALL)).translate((0, 0, 4)) for i in range(NBALL)])
    inst_(b + "_inner", f"{nm} bearing inner ring", "Carries the balls on the turning shaft.", M440, "tf_brg_i", inner, M, ex, [f"{b}_ball01"]); inst_(b + "_outer", f"{nm} bearing outer ring", "Holds the ring of balls inside the still housing.", M440, "tf_brg_o", outer, M, ex + [0, 0, 7], holds)
    inst_(b + "_cage", f"{nm} bearing ball cage", "Keeps the balls evenly spaced so they never rub on each other.", MPT, "tf_brg_c", cage, M, ex + [0, 0, 3.5], [f"{b}_ball01"])
    for i in range(NBALL): inst_(f"{b}_ball{i+1:02d}", f"{nm} bearing ball {i+1}", "Rolls between the two rings and carries the shaft load.", MSI, "tf_ball", lambda: Manifold.sphere(2.5, 24), place_matrix(polar(13.0, 360 * i / NBALL, zc)), ex + radial(360 * i / NBALL) * 9 + [0, 0, 3.5], [f"{b}_inner", f"{b}_outer"])

BOSSES = []
FINE = {"tf_shaft": .03, "tf_name_plate": .01, **{f"tf_{q}_housing": .075 for q in ("inlet", "scroll", "centre", "turbine", "exhaust")}}      # how far a surface may move when needless facets are removed, mm
def sboss(r, a, z, dir, what, of, owner, h=6.0, through=8.0, root=4.0):
    p = polar(r, a, z); d = unit(dir); BOSSES.append(dict(pos=loc(p), dir=tuple(float(x) for x in d), what=what, of=of, owner=owner)); return boss_add(p, d, h, root), boss_cut(p, d, h, through)

def build():
    BOSSES.clear(); P = []; EX = np.array([-110.0, 0, 0])
    def add(id, name, function, material, solid, ex=(0, 0, 0), touches=(), notes=""): P.append(Part(id, name, G, function, material, one(solid.as_original().simplify(FINE.get(id, 0.055))).translate(tuple(OFF)), tuple(np.asarray(ex, float) + EX), list(touches), notes=notes))
    def add_i(id, name, function, material, key, make, M, ex=(0, 0, 0), touches=()): M = np.array(M, float); M[:3, 3] += OFF; P.append(Part(id, name, G, function, material, inst(key, make, M), tuple(np.asarray(ex, float) + EX), list(touches)))
    zex = lambda z: np.array([0, 0, z], float); rng = np.random.default_rng(7)
    shaft = shaft_solid()
    # ================================================================ rotor
    add("tf_shaft", "Methane pump shaft", "Carries turning power from the two turbine wheels up to the pump wheels.", M718, shaft, zex(-20), ["tf_tie_bolt"])
    tie = union([rev([(0, 218.6), (2.6, 218.6), (3, 219), (3, 224.6), (3.6, 225.4), (3.6, 230), (3, 230.6), (3, 304), (3.6, 304.6), (3.6, 312), (3, 312.6), (3, 398), (3.6, 398.6), (3.6, 404), (3, 404.6), (3, 414.6), (2.5, 415.1), (0, 415.1)], 48)])
    add("tf_tie_bolt", "Methane pump tie bolt", "Pulls every turning part tightly together along the shaft.", MBOLT, tie, zex(-20) + [0, 0, 0], ["tf_nose_nut", "tf_tail_nut"])
    a = np.radians(np.arange(6) * 60)
    nose = rev([(0, 409.5), (8.9, 409.5), (8.9, 410.6)] + [(8.9 * math.cos(t), 410.6 + 7.2 * math.sin(t)) for t in np.linspace(0.1, math.pi / 2, 12)][:-1] + [(0, 417.8)], 64) - tie - cyl(1.0, 0, 30, n=24).rotate((0, 90, 0)).translate((0, 0, 413)) - cyl(1.0, 0, 30, n=24).rotate((0, 90, 0)).rotate((0, 0, 180)).translate((0, 0, 413))
    add("tf_nose_nut", "Inducer nose cap", "Locks the top end of the rotor and splits the incoming methane smoothly.", MTI, nose, zex(196), ["tf_inducer"])
    tail = (prism(np.c_[7.0 * np.cos(a), 7.0 * np.sin(a)], 219.6, 225) ^ rev([(0, 219.6), (6.1, 219.6), (7.1, 220.4), (7.1, 225), (0, 225)], 40)) + rev([(0, 222.8), (10.1, 222.8), (10.6, 223.3), (10.6, 225), (0, 225)], 64); add("tf_tail_nut", "Turbine end nut", "Locks the bottom end of the rotor below the second turbine wheel.", MSIL, tail - tie, zex(-168), ["tf_turbine_disc2"])
    # inducer
    n = 34; H = np.c_[np.linspace(9.2, 10, n), np.linspace(407.4, 395.6, n)]; S = np.c_[np.full(n, 21.6), np.linspace(406.4, 395.4, n)]
    b = blade(H, S, np.linspace(0, -235, n), np.r_[np.linspace(.5, 1.35, 5), np.full(n - 9, 1.35), np.linspace(1.35, .6, 4)], 0.6, 0.6, 4, dth=-14) ^ cyl(21.6, 393, 410, n=76)
    ind = union([rev([(5, 393), (10, 393), (10, 394.5), (9.2, 407), (8.9, 409.5), (5, 409.5)], 76)] + around(b, NIN)) - shaft - cyl(6.4, 392, 411, n=76) - splines("inducer", 392.5)
    add("tf_inducer", "Three-blade inducer", "Three long screw-shaped blades raise the inlet pressure gently so the methane does not boil.", MTI, one(ind), zex(176), ["tf_shaft", "tf_impeller1"])
    # two wheels with separate front covers
    for k, zd, zb, hub_top, wrap, eye, exz in ((1, 371.5, 374.5, 393, -96, 20.5, 142), (2, 342, 345.5, 360, -92, 18.5, 62)):
        H, S = meridian(k); n = len(H); zt = S[-1][1]; so = np.array([(eye + 2.1, S[0][1]), (eye + 2.1, zt + (5.4 if k == 1 else 3.4)), (eye + 3.4, zt + 2.6), (30, zt + 1.6)])
        shq = list(map(tuple, S)) + [(30, zt + 1.6)] + [tuple(q) for q in so[::-1][1:]]; zz = S[0][1]
        shr = rcs([shq] + teeth(eye + 2.0, eye + 2.75, zz - (5.4 if k == 1 else 4.6), zz - .2, TEETH["cover"]), 54)
        th = np.linspace(0, 1, n) ** 1.0 * wrap; full = blade(H, S, th, taper(n, 1.25), .6, .8); m0 = 4; part = blade(H[m0:], S[m0:], th[m0:], taper(n - m0, 1.1), .6, .8)
        hub = rev([(6, zd), (28.6, zd), (30, zd + .8), (30, zb)] + [tuple(q) for q in H[::-1]] + [(H[0][0], hub_top), (6, hub_top)], 72)
        hub = hub - rev([(15, zd - 1), (24, zd - 1), (23, zd + .9), (16.5, zd + 1.4)], 72)
        full = full.trim_by_plane((0, 0, -1), -zz)          # blade tops end level with the cover, so the cover can be set on from above
        w = union([hub] + around(full, NIB) + around(part, NIB, 180 / NIB)) ^ cyl(30, zd - 1, hub_top + 1, n=72)
        bal = union([cyl(1.6, zd - 1, zd + 2.0, n=20).translate(tuple(polar(26.5, q))) for q in ((20, 47, 160) if k == 1 else (75, 210))])
        nm = "first" if k == 1 else "second"; w = one(w - shr - shaft - cyl(SPL[f"wheel{k}"][2], 340, 394, n=76) - splines(f"wheel{k}", zd - .5) - bal)
        add(f"tf_impeller{k}", f"{nm.capitalize()} pump wheel", "Flings methane outward with six long and six short swept-back blades to raise its pressure.", MTI, w, zex(exz), ["tf_shaft", f"tf_impeller{k}_cover"])
        add(f"tf_impeller{k}_cover", f"{nm.capitalize()} pump wheel front cover", "Closes the blade passages from the front, with fine teeth that slow leakage back to the inlet.", MTI, shr, zex(exz + 15), [f"tf_impeller{k}"])
    slv = rcs([ringq(8, 10.3, 360, 371.5)] + teeth(10.3, 10.85, 364.6, 371.2, TEETH["stage"]), 44); add("tf_stage_sleeve", "Toothed sleeve between pump wheels", "Spaces the two pump wheels and stops high-pressure methane slipping back between them.", M718, slv, zex(118), ["tf_impeller1", "tf_impeller2"])
    td = rcs([[(8.9, 326), (12, 326), (12, 328.4), (22.8, 328.4), (23.5, 329), (23.5, 332.6), (22.8, 333.2), (12.6, 333.2), (12.6, 342), (8.9, 342)]] + teeth(12.6, 13.4, 335.6, 341.6, TEETH["disc"]), 48); add("tf_thrust_disc", "Balance disc", "Turns between two seats and lets methane pressure push back against the pump thrust.", M718, td, zex(40), ["tf_impeller2", "tf_brg1_inner"])
    add("tf_brg_spacer_in", "Bearing pair inner spacer", "Keeps the two upper bearings the right distance apart on the shaft.", M718, rg(9, 11.0, 314, 318), zex(6), ["tf_brg1_inner", "tf_brg2_inner"])
    tone = rev([(9, 299.4), (13, 299.4), (13, 299.8), (16, 299.8), (16, 303.6), (11.6, 303.6), (11.6, 306), (9, 306)], 76) - union(around(box(6, 3.2, 8, 0, (16.6, 0, 301.5)), NTOOTH))
    add("tf_speed_ring", "Speed-sensing toothed ring", "Its twelve teeth pass the speed sensor so shaft speed can be counted.", "Magnet steel", tone, zex(-14), ["tf_brg2_inner", "tf_shaft"])
    add("tf_seal_runner", "Seal running sleeve", "Gives the carbon rings a hard smooth surface to run on.", MK, rev([(9, 283), (9.9, 283), (10.3, 283.4), (10.3, 298.2), (9.9, 298.6), (9, 298.6)], 76), zex(-34), ["tf_shaft", "tf_brg3_inner"])
    ts = rcs([[(9, 254), (12.5, 254), (12.5, 256), (10.2, 257), (10.2, 273.8), (11.2, 274.2), (11.2, 275), (9, 275)]] + teeth(10.2, 11.15, 258, 272, TEETH["turbine"]), 40); add("tf_turbine_sleeve", "Turbine end toothed sleeve", "Nine sharp teeth slow the warm methane trying to creep up the shaft.", M718, ts, zex(-92), ["tf_brg3_inner", "tf_turbine_disc1"])
    # ================================================================ bearings
    bearing(add, add_i, 1, "Top", 318, False, zex(20), ["tf_brg_cartridge"]); bearing(add, add_i, 2, "Middle", 306, True, zex(-6), ["tf_brg_cartridge"]); bearing(add, add_i, 3, "Turbine end", 275, False, zex(-62), ["tf_brg_carrier"])
    zc = 316.0; ws = rg(14.9, 16.8, zc - .45, zc + .45); ws = ws.refine_to_length(1.6).warp_batch(lambda p: np.c_[p[:, 0], p[:, 1], p[:, 2] + 1.55 * np.cos(NWAVE * np.arctan2(p[:, 1], p[:, 0]))]); add("tf_brg_spring", "Bearing preload spring", "Wavy steel ring that keeps a steady push on the bearings so the balls never skid.", M718, ws, zex(8), ["tf_brg1_outer", "tf_brg2_outer"])
    # ================================================================ turbine wheels and vane rings
    # turbine wheels: discs with fir-tree slots, every blade a separate piece. A disc rim has one flat per blade, so blade feet sit flush.
    LIP = 0.7                                             # the slots stop short of the outlet face, so the gas pushes the blades against a lip
    ROOT = [(23.8, .70), (23.0, .92), (22.3, .50), (21.6, .68), (21.0, .30)]
    def disc_rim(nb, z0, z1):
        rim = cyl(23.8 / math.cos(math.pi / nb), z0, z1, n=nb); sl = prism([(x + (.3 if i == 0 else 0), y) for i, (x, y) in enumerate(ROOT)] + [(x + (.3 if i == 0 else 0), -y) for i, (x, y) in reversed(list(enumerate(ROOT)))], z0 + LIP, z1 + 1)
        return rim, union(around(sl, nb, 180.0 / nb))
    def rotor_blade(nb, z0, z1, foil_, band):
        al = math.pi / nb; w = lambda x0, x1, a_, b_: prism([(x0, -x0 * math.tan(al) + .008), (x1, -x1 * math.tan(al) + .008), (x1, x1 * math.tan(al) - .008), (x0, x0 * math.tan(al) - .008)], a_, b_)
        m = [w(23.8, 25.5, z0, z1), prism([(x + (.2 if i == 0 else 0), y) for i, (x, y) in enumerate(ROOT)] + [(x + (.2 if i == 0 else 0), -y) for i, (x, y) in reversed(list(enumerate(ROOT)))], z0 + LIP, z1)]
        if band: m += [foil_.trim_by_plane((1, 0, 0), 25.45).trim_by_plane((-1, 0, 0), -33.0), w(33, 34, z0 + .2, z1 - .2), w(33.9, 34.55, 243.4, 243.9), w(33.9, 34.55, 246.6, 247.1)]
        else: m += [foil_.trim_by_plane((1, 0, 0), 25.45).trim_by_plane((-1, 0, 0), -33.0)]
        return one(union(m).as_original().simplify(0.004))
    B1 = vane(248.2, 5.8, (25.0, 29.2, 33.4), ((46, -50), (36, -54), (22, -58)), (1.7, 1.5, 1.2)); B2 = vane(233.5, 6.2, (25.0, 29.2, 33.4), ((46, -50), (32, -54), (12, -58)), (1.9, 1.6, 1.1))
    rim1, sl1 = disc_rim(NB1, 242, 248.6); rim2, sl2 = disc_rim(NB2, 227, 233.8)
    pegs = lambda nb, z: union([cyl(.45, z - 1.8, z + .2, n=10).translate(tuple(polar(22.3, round(nb * k / NPEG) * 360 / nb))) for k in range(NPEG)]); peg1, peg2 = pegs(NB1, 248.6), pegs(NB2, 233.8)
    for w, z, pg, e in ((1, 248.6, peg1, -112), (2, 233.8, peg2, -146)): add(f"tf_blade_ring{w}", f"{'First' if w == 1 else 'Second'} turbine blade retaining ring", "Flat ring pegged to the wheel that stops the blades sliding back out of their slots.", M718, rev([(20.6, z), (24.2, z), (24.2, z + .5), (20.6, z + .5)], 60) + pg, zex(e), [f"tf_turbine_disc{w}", f"tf_t{w}_blade01"])
    hub1 = rcs([[(6, 239.3), (13, 239.3), (13, 243.4), (15, 244), (18.6, 244), (20, 242), (23, 242), (23, 248.6), (20, 248.6), (18.6, 247), (15, 247), (12.8, 249), (12.8, 254), (6, 254)]], 76)
    cur = union([box(7, 1.9, 3, 0.2, (11, 0, 239.3)).rotate((0, 0, 30 * k)) for k in range(12)]); holes = union([cyl(1.5, 238, 252, n=16).translate(tuple(polar(16.7, 45 * k))) for k in range(8)])
    d1 = one(union([hub1, rim1]) - sl1 - peg1 - cur - holes - shaft - cyl(8, 225, 260, n=76) - cyl(9, 253.99, 260, n=76) - splines("turbine", 225, 260)); add("tf_turbine_disc1", "First turbine wheel", "Carries forty-nine blades that take the first half of the power out of the warm methane.", M718, d1, zex(-112), ["tf_shaft", "tf_turbine_disc2"])
    hub2 = rcs([[(6, 225), (12.4, 225), (13, 225.6), (13, 229), (15, 229.6), (18.6, 229.4), (20, 227), (23, 227), (23, 233.8), (20, 233.8), (18.6, 232.4), (15, 232.2), (13, 234), (13, 239.3), (6, 239.3)]], 76)
    d2 = one(union([hub2, rim2, (cur - cyl(13, 236, 238.6, n=76)) ^ cyl(13, 238.5, 240.8, n=76)]) - d1 - sl2 - peg2 - holes.translate((0, 0, -14.5)) - shaft - cyl(8, 224, 260, n=76) - splines("turbine", None, 260)); add("tf_turbine_disc2", "Second turbine wheel", "Carries forty-seven blades that take the rest of the power before the methane leaves.", M718, d2, zex(-146), ["tf_shaft", "tf_tail_nut"])
    for w, nb, z0, z1, fo, e in ((1, NB1, 242, 248.6, B1, -112), (2, NB2, 227, 233.8, B2, -146)):
        for k in range(nb): a_ = (k + .5) * 360 / nb; add_i(f"tf_t{w}_blade{k+1:02d}", f"{'First' if w == 1 else 'Second'} turbine wheel blade {k+1}", "Twisted blade pushed round by the passing methane." if w == 1 else "Longer free-tipped blade pushed round by the leaving methane.", MCO, f"tf_blade{w}", lambda: rotor_blade(nb, z0, z1, fo, w == 1), place_matrix((0, 0, 0), (0, 0, 1), a_), zex(e), [f"tf_turbine_disc{w}"])
    N1v = vane(257.2, 6.9, (25.0, 33.5), ((4, 66), (4, 69)), (1.9, 2.1)); noz = one(union([rg(22, 25.5, 250, 257.5), rg(33, 36.5, 250, 257.5)] + around(N1v, NV1))); add("tf_nozzle_ring", "First turbine nozzle ring", "Thirty-one fixed vanes speed the warm methane up and aim it at the first wheel.", MCO, noz, zex(-100), ["tf_turbine_housing"])
    N2v = vane(240.5, 5.4, (25.0, 33.5), ((-20, 60), (-28, 64)), (1.5, 1.5)); st2 = one(union([rev([(18, 236.6), (24, 236.4), (24, 235.0), (25.5, 235.0), (25.5, 240.6), (24, 240.6), (24, 239.2), (18, 239.0)], NS), rg(33, 36.5, 234.9, 240.7)] + around(N2v, NV2))); add("tf_stator2", "Middle turbine vane ring", "Forty-three fixed vanes turn the methane round again between the two wheels.", MCO, st2, zex(-128), ["tf_tip_ring1", "tf_tip_ring2"])
    ls = rcs([ringq(14.6, 18, 235.6, 240.0)] + teeth(14.6, 13.4, 235.8, 239.8, TEETH["stator"]), 56); add("tf_stator2_seal", "Middle turbine inner seal", "Stops methane taking a short cut past the vanes along the wheel hubs.", MSIL, ls, zex(-128), ["tf_stator2"])
    hc = union(around(box(0.9, 0.8, 5.6, 0, (35.0, 0, 245.3)), NSLOT)); add("tf_tip_ring1", "First turbine tip ring", "Grooved ring the wheel's fins run close to, so little methane slips over the blade tips.", MSIL, rg(34.97, 36.5, 240.7, 250) - hc, zex(-119), ["tf_nozzle_ring", "tf_turbine_housing"])
    add("tf_tip_ring2", "Second turbine tip ring", "Smooth replaceable ring just outside the free blade tips of the second wheel.", MSIL, rg(33.5, 36.5, 224, 234.9) - put(cyl(1.0, -18.6, 0, n=16), polar(50.7, 290, 228.6), radial(290) + np.array([0, 0, -.33])), zex(-150), ["tf_exhaust_housing", "tf_turbine_housing"])
    # ================================================================ still parts inside the pump
    z1w = rg(23.6, 26, 386, 392.8); add("tf_wear_ring1", "First pump wheel wear ring", "Soft replaceable ring that lets the wheel's teeth run close without damage.", MCU, z1w, zex(172), ["tf_inlet_housing"]); add("tf_wear_ring2", "Second pump wheel wear ring", "Soft replaceable ring round the eye of the second wheel.", MCU, rg(21.6, 24.4, 354.5, 359.7), zex(92), ["tf_front_plate"])
    dia = rev([(31, 374.2), (36, 374.2), (37.2, 373.4), (37.6, 372), (37.6, 369), (37, 367.6), (35.6, 367), (24, 367), (18.5, 365.4), (14.6, 362.8), (12.4, 360.5), (11.3, 360.5), (11.3, 364.6), (14, 364.6), (14, 371), (31, 371)], 80)
    q = 9; Hc = np.c_[np.linspace(31.8, 37.3, q), np.full(q, 374.2)]; Sc = Hc + [0, 5.5]; dv = blade(Hc, Sc, np.linspace(0, 27, q), taper(q, 1.5, .4, .7, .3), .6, 0)
    Hr = np.c_[np.linspace(36.6, 18.5, q), np.full(q, 361.5)]; Sr = np.c_[Hr[:, 0], np.interp(Hr[:, 0], [18.5, 24, 40], [365.4, 367, 367])]; rv = blade(Hr, Sr, 34 * np.linspace(0, 1, q) ** .55, taper(q, 1.6, .5, .4, .25), 0, .8)
    dia = one(union([dia] + around(dv, NVD) + around(rv, NVR)) ^ cyl(37.6, 355, 379.7, n=NS) ^ cyl(60, 361.5 - 1.3, 390)); add("tf_crossover", "Crossover vane ring", "Slows the methane leaving the first wheel, turns it back inward and feeds it straight into the second.", M_PRINT, dia, zex(130), ["tf_inlet_housing", "tf_front_plate"])
    add("tf_stage_seal", "Seal ring between pump wheels", "Soft ring round the toothed sleeve that separates the two pump stages.", MCU, rg(11.2, 14, 364.6, 371), zex(124), ["tf_crossover"])
    fp = rev([(18.8, 359.8), (18.8, 360.8), (19.9, 361.5), (40, 361.5), (40, 359), (36.5, 359), (36.5, 350.8), (31, 350.8), (31, 352.9), (27, 353.4), (24.4, 354.5), (24.4, 359.8)], NS); fp = fp - rg(37.4, 39.0, 358, 360.2)
    add("tf_front_plate", "Second stage front plate", "Forms the front wall of the second pump wheel and the floor of the crossover.", M718, fp, zex(104), ["tf_scroll_housing", "tf_scroll_vanes"]); add("tf_front_plate_ring", "Second stage plate seal", "Squeezed under the rim of the front plate so no methane slips round it between the pump stages.", MSIL, rg(37.4, 39.0, 359, 360.2), zex(98), ["tf_front_plate", "tf_scroll_housing"])
    Hc = np.c_[np.linspace(31.2, 36.3, q), np.full(q, 345.2)]; dv = blade(Hc, Hc + [0, 5.6], np.linspace(0, 25, q), taper(q, 1.5, .4, .7, .3), .6, 0); add("tf_scroll_vanes", "Second stage vane ring", "Fixed vanes slow the fast methane so its speed becomes pressure before the scroll.", M_PRINT, one(union([rg(31, 36.5, 341.5, 345.2)] + around(dv, NVS)) ^ cyl(36.5, 341.5, 350.8, n=NS)), zex(76), ["tf_scroll_housing"])
    COOL = [22.5 + 45 * k for k in range(NCOOL)]               # where bearing coolant passes
    us = rev([(13.75, 336), (13.75, 341.4), (27, 341.4), (27, 336), (32.4, 336), (32.4, 334), (23.8, 334), (23, 333.6), (18.8, 333.6), (18.8, 335.4), (14, 335.4)], 76); sm = lambda: bolt(3, 7, "socket")
    us = us - union([cyl(1.65, 333, 337, n=24).translate(tuple(polar(29.0, 45 * k + 22.5))) for k in range(8)]); add("tf_seat_upper", "Balance disc upper seat", "Still face above the balance disc whose gap meters the balancing pressure.", MK, us, zex(50), ["tf_scroll_housing"])
    for k in range(8): p = polar(29.0, 45 * k + 22.5, 334); add_i(f"tf_seat_screw{k+1}", f"Balance seat screw {k+1}", "Holds the upper balance seat to the scroll housing.", MBOLT, "tf_sock3", sm, place_matrix(p, (0, 0, -1), 11 * k), zex(36), ["tf_seat_upper", "tf_scroll_housing"])
    ls = rev([(13, 326), (32, 326), (32, 328), (18.6, 328), (18.6, 327.4), (13, 327.4)], 76) - union(around(box(4, 1.4, 1.2, 0, (21, 0, 328)), 8)) - union([cyl(1.4, 325, 329, n=12).translate(tuple(polar(25, q))) for q in COOL]) - union([cyl(1.65, 325, 329, n=14).translate(tuple(polar(28.6, 45 * k))) for k in range(8)])
    add("tf_seat_lower", "Balance disc lower seat", "Still face below the balance disc that also holds the top bearing in place.", MK, ls, zex(32), ["tf_centre_housing", "tf_brg1_outer"])
    for k in range(8): add_i(f"tf_low_seat_screw{k+1}", f"Lower balance seat screw {k+1}", "Holds the lower balance seat to the centre housing.", MBOLT, "tf_sock3", sm, place_matrix(polar(28.6, 45 * k, 328), (0, 0, 1), 13 * k), zex(36), ["tf_seat_lower", "tf_centre_housing"])
    bc = rev([(17, 326), (22, 326), (22, 304), (15, 304), (15, 306), (17, 306)], 76) - union([box(3.6, 3, 30, 0, (22.4, 0, 317)).rotate((0, 0, q)) for q in COOL]) - union([cyl(1.2, 14, 24, n=12).rotate((0, 90, 0)).rotate((0, 0, q)).translate((0, 0, 316)) for q in COOL])
    add("tf_brg_cartridge", "Upper bearing sleeve", "Holds the upper pair of bearings in line and lets cold methane flow past them.", M718, bc, zex(0), ["tf_centre_housing", "tf_seal_cartridge"])
    # ---- seal cartridge
    dr = [230, 310]; dpos = lambda a: (polar(30.5, a, 300.5), unit(radial(a) + np.array([0, 0, 0.62]))); dhole = lambda a: put(cyl(1.25, -17.5, 14, n=24), *dpos(a))
    sc = rev([(11.4, 286), (22, 286), (22, 304), (17.6, 304), (17.6, 299.0), (16.5, 299.0), (16.5, 287.6), (11.4, 287.6)], 76) - union([box(3, 3, 4, 0, (23, 0, 302.5)).rotate((0, 0, q)) for q in COOL])
    spd = 190.0; sh = put(cyl(1.0, 0, 20, n=24), polar(15, spd, 301.5), radial(spd)); sc = sc - sh - union([dhole(a) for a in dr]); add("tf_seal_cartridge", "Shaft seal cartridge", "Holds the seals that keep the cold pump end and the warm turbine end apart.", M718, sc, zex(-34), ["tf_centre_housing"])
    for k, z0 in ((1, 287.6), (2, 295.5)): add(f"tf_carbon_ring{k}", f"Carbon shaft seal ring {k}", "Runs a hair's breadth from the shaft sleeve and blocks leakage along it.", MCAR, rev([(10.65, z0 + .6), (11.2, z0), (15.6, z0), (16.5, z0 + .9), (16.5, z0 + 3), (11.0, z0 + 3), (10.65, z0 + 2.6)], 76) - union(around(box(1.2, .6, 5, 0, (10.9, 0, z0 + 1)), 6)), zex(-52 + 14 * k), ["tf_seal_cartridge"])
    dsp = rg(13.2, 16.5, 290.6, 295.5) - union([cyl(1.4, 10, 20, n=12).rotate((0, 90, 0)).rotate((0, 0, 30 + 360 / NDRH * k)).translate((0, 0, 292.6)) for k in range(NDRH)]); add("tf_seal_spacer", "Seal drain spacer", "Separates the carbon rings and lets any leakage run out to the drains.", M718, dsp, zex(-31), ["tf_carbon_ring1", "tf_carbon_ring2"])
    sr = rev([(13.4, 298.5), (16.5, 298.5), (16.5, 299), (17.6, 299), (17.6, 304), (16.8, 304), (16.8, 299.4), (13.4, 299.4)], 76) - sh; add("tf_seal_clip", "Seal stack retaining ring", "Held under the bearing sleeve, it presses the seal stack down into the cartridge.", M718, sr, zex(-16), ["tf_carbon_ring2", "tf_brg_cartridge"])
    # ---- turbine bearing carrier, seal, heat barrier
    ca = rev([(17, 284), (29.5, 284), (29.5, 280), (21.4, 280), (20.5, 279), (20.5, 272.6), (20, 272), (13.2, 272), (13.2, 275), (17, 275)], 76) - union([cyl(2.2, 270, 285, n=14).translate(tuple(polar(25.4, 45 * k))) for k in range(8)]) - union([cyl(1.3, 14, 24, n=20).rotate((0, 90, 0)).rotate((0, 0, 45 * k + 22.5)).translate((0, 0, 277.5)) for k in range(8)])
    add("tf_brg_carrier", "Turbine end bearing holder", "Hangs from the centre housing and holds the bearing nearest the turbine.", M718, ca, zex(-72), ["tf_centre_housing"]); add("tf_brg_shim", "Turbine end bearing spacer", "Ground ring that sets the shaft's height exactly.", M718, rg(14.6, 17, 283, 284), zex(-46), ["tf_brg3_outer", "tf_centre_housing"])
    for k in range(8): p = polar(25.4, 45 * k, 280); add_i(f"tf_carrier_bolt{k+1}", f"Turbine bearing holder bolt {k+1}", "Fixes the turbine end bearing holder to the centre housing.", MBOLT, "tf_b4_12", lambda: bolt(4, 12, "twelve"), place_matrix(p, (0, 0, -1), float(rng.uniform(0, 30))), zex(-98), ["tf_brg_carrier", "tf_centre_housing"])
    lab = rev([(11.5, 257.5), (22.5, 257.5), (22.5, 260), (21, 261), (15.6, 261), (14.6, 262), (14.6, 272), (11.5, 272)], 76); add("tf_turbine_seal", "Turbine end shaft seal", "Still ring close round the toothed sleeve that keeps warm methane out of the bearing.", MSIL, lab, zex(-84), ["tf_brg_carrier", "tf_turbine_housing"])
    # ================================================================ housings
    bolt_holes = lambda pr, n_, st, r, z0, z1: [cyl(r, z0, z1, n=12).translate(tuple(polar(pr, st + 360 * k / n_))) for k in range(n_)]
    # ---- inlet housing
    void = [(0, 430), (22, 430), (22, 394.0), (20.7, 392.8), (26, 392.8), (26, 386), (27.6, 383.0), (30.9, 382.3), (30.9, 379.7), (36, 379.7)] + [(36 + 6 * math.sin(t), 373.7 + 6 * math.cos(t)) for t in np.linspace(.15, math.pi / 2, 5)] + [(42, 368), (0, 368)]
    skin = rrev([(0, 369), (45.4, 369), (45.6, 376), (43.6, 380.6), (39.6, 383.2), (34.6, 385.2), (30.6, 388.6), (29.6, 394), (27, 397.6), (25.6, 402), (25.2, 409), (24.4, 411), (24.4, 418), (0, 418)], 1.4, NS)
    fl = rev([(0, 369), (55.5, 369), (55.5, 374.4), (54.9, 375), (48, 375), (45, 376.6), (0, 376.6)], NS); sc_ = union([cyl(4.4, 360, 380, n=14).translate(tuple(polar(58.6, 15 * k))) for k in range(24) if 30 <= 15 * k <= 330])
    rib = [plate([(24, 409.6), (27.2, 409.6), (33, 397), (52.5, 377.5), (52.5, 373), (24, 373)], 2.6, a) for a in RIBS_IN]; ears = []
    for a in EARS: ears.append(plate([(34, 377), (53.6, 375), (54, 390), (51.5, 394.5), (46.5, 395.5), (38, 391)], 5.0, a) - put(cyl(3.4, -9, 9, n=40), polar(48.4, a, 388.6), polar(1, a + 90)))
    pad = lambda z0, z1: box(12.5, 44, z1 - z0, 1.0, (63 - 6.25, 0, (z0 + z1) / 2)) - union([box(7, 6, z1 - z0 - 9, 1.2, (56.6, y, (z0 + z1) / 2)) for y in (23.0, -23.0)]); tap = lambda z: union([cyl(3, 0, 12.5, n=16).rotate((0, 90, 0)).translate((51, y, z + dz)) for y in (15, -15) for dz in (8, -8)])
    webs = [box(40, 3.4, 27, 0, (38, y, 383.5)) for y in (13, -13)] ; webs = union(webs)
    webs = (webs ^ plate([(20, 369), (57, 369), (57, 399), (47, 399), (29, 391), (20, 391)], 46, 0)) + plate([(24, 391.4), (29, 391.4), (47, 399), (52, 399), (52, 395.6), (47.6, 395.6), (30, 388), (24, 388)], 29.4, 0)
    acc = union([cyl(4.25, 375, 402, n=16).translate(tuple(polar(PCD1, a))) for a in (7.5, -7.5, 22.5, -22.5)]); b1, c1 = sboss(28.0, 180, 396.4, radial(180) + np.array([0, 0, .55]), "pressure", "pump inlet", "tf_inlet_housing", 9, 10, 5); b2, c2 = sboss(28.0, 233, 396.4, radial(233) + np.array([0, 0, .55]), "temperature", "pump inlet", "tf_inlet_housing", 9, 10, 5)
    b3, c3 = sboss(36.5, 270, 384.4, radial(270) + np.array([0, 0, 2.6]), "pressure", "between the pump wheels", "tf_inlet_housing", 8, 7, 5)
    sp, sd = polar(36.5, 105, 384.4), unit(radial(105) + np.array([0, 0, 2.6])); b8, c8 = boss_add(sp, sd, 7, 5), boss_cut(sp, sd, 7, 0)
    ih = cut(union([skin, fl - sc_, pad(369, 399), webs, port_flange(PORT["FP_IN"]), b1, b2, b3, b8] + rib + ears), [rev(void, NS), acc, tap(384), c1, c2, c3, c8] + bolt_holes(PCD1, N1, 7.5, 2.15, 360, 377) + bolt_holes(PCD1, N1, 7.5, 4.2, 375, 379.5) + [rg(43.0, 45.0, 368, 370.2)])
    # ---- small outside pipe that lets the balance chamber breathe back to the pump inlet
    BA = 310.0; bl0, bl1 = polar(46.0, BA, 331.2), polar(27.2, BA, 398.0); bd = radial(BA); bn = lambda p, z0, z1: put(cyl(1.5, z0, z1, n=20), p, bd); bfit = lambda p, h0: put(union([ccyl(5.2, -4, h0, .5)]), p, bd)
    ih = cut(union([ih, bfit(bl1, 5.0) - cyl(24, 380, 420, n=NS)]), [bn(bl1, -8, 9)])
    add("tf_inlet_housing", "Pump inlet housing", "Guides cold methane into the inducer and carries the upper mounting pad.", M_TOP, one(ih), zex(214), ["tf_scroll_housing"])
    hx = np.radians(np.arange(6) * 60); add("tf_spare_plug", "Spare sensor port plug", "Closes a sensor hole that is not in use.", "Stainless steel 304L", put(union([ccyl(4.0, 2.4, 7.2, .4), ccyl(6.2, 7.0, 8.2, .3), prism(np.c_[5.4 * np.cos(hx), 5.4 * np.sin(hx)], 8.0, 12.0)]) - cyl(1.6, 9, 13, n=16), sp, sd), sd * 30 + zex(214), ["tf_inlet_housing"])
    # ---- scroll housing
    rows = scroll_rows("pump"); g = np.r_[np.full(NR, 3.0), np.linspace(3, 2, ND - 1)]; inner = duct(rows); outer = duct([turned(rows[0], -4.5)] + rows, np.r_[2.4, g])
    inner = union([inner, sweep(np.array([rows[-1][0], rows[-1][0] + [0, -12, 0]]), 11.0, 40)]); body = rrev([(30, 326), (46.5, 326), (46.5, 332), (44, 334), (42.5, 340), (43, 352), (46, 361), (55.5, 363.4), (55.5, 369), (30, 369)], .8, NS) + rg(33, 46.4, 326, 331)
    hoops = [hoop(rows, i, 5.0) for i in [2 + 4 * i for i in range(11)] + [47]]; vribs = [plate([(41, 328), (46, 328), (54.5, 363), (54.5, 366), (41, 366)], 2.6, a) for a in range(0, 360, 30) if not 170 < a < 230]
    b4, c4 = sboss(0, 0, 0, (1, 0, 0), "pressure", "pump outlet", "tf_scroll_housing"); BOSSES.pop(); pd = np.array([-49.2, -44, 348.0]); b4, c4 = boss_add(pd, (-1, 0, 0), 6, 6), boss_cut(pd, (-1, 0, 0), 6, 9); BOSSES.append(dict(pos=loc(pd), dir=(-1.0, 0.0, 0.0), what="pressure", of="pump outlet", owner="tf_scroll_housing"))
    vh = cut(union([body, outer, port_flange(PORT["FP_OUT"]), b4, bfit(bl0, 3.0)] + hoops + vribs), [rg(33, 47, 318, 326), cyl(42, 361.5, 372, n=NS), cyl(40, 359, 363, n=NS), cyl(36.5, 341.5, 360, n=NS), cyl(27, 335, 343, n=76), cyl(33, 325, 336, n=NS), inner, rg(30, 38.2, 345.2, 350.8), c4, rg(34.4, 36.4, 325, 327.2), sc_, bn(bl0, -14, 6)]
             + bolt_holes(PCD1, N1, 7.5, 2.0, 362, 372) + bolt_holes(PCD2, N2, 0, 2.5, 320, 335.8) + [cyl(1.5, 330, 341.4, n=24).translate(tuple(polar(29.0, 45 * k + 22.5))) for k in range(8)])
    vh = vh - box(20, 60, 12, 0, (68, 0, 374.9)); 
    arrow = put(prism([(-7, -1.3), (1.5, -1.3), (1.5, -3.2), (7, 0), (1.5, 3.2), (1.5, 1.3), (-7, 1.3)], 0, 30), polar(40, 285, 348), radial(285), 0, polar(1, 375)) ^ duct(rows, g + 1.1); vh = vh + (arrow - duct(rows, g - .3))
    add("tf_scroll_housing", "Pump scroll housing", "Its steadily widening scroll gathers the high-pressure methane and leads it out at the front.", M_HOUS, one(vh), zex(84), ["tf_centre_housing"])
    # ---- centre housing
    ch = rrev([(10, 284), (54, 284), (54, 290), (36, 290), (31, 294), (28.5, 299), (28.5, 311), (31, 316), (36, 320), (46.5, 320), (46.5, 326), (10, 326)], .9, NS) + rg(24, 46.3, 321, 326) + rg(24, 53.7, 284, 289); rb = [plate([(24, 288), (51.5, 288), (51.5, 291.5), (36, 304), (44.5, 317), (44.5, 322), (24, 322)], 3.0, a) for a in RIBS_C]
    b5, c5 = sboss(29, spd, 301.5, radial(spd), "speed", "shaft", "tf_centre_housing", 6, 13); b6, c6 = sboss(29, 150, 305, radial(150), "vibration", "bearing housing", "tf_centre_housing", 6, 0)
    dbs = [put(union([ccyl(5.6, -7, 2.5, .5), cyl(7, -7, 0)]), *dpos(a)) for a in dr]; cv = put(cyl(10.4, -9, 5.6, n=48), polar(29, 270, 304), radial(270))
    ch = cut(union([ch, b5, b6, cv] + rb + dbs), [cyl(22, 286, 330, n=76), cyl(14.8, 280, 290, n=76), c5, c6, put(cyl(4.0, -9, 13, n=40), polar(29, 270, 304), radial(270))] + [dhole(a) for a in dr] + [put(cyl(1.5, -1.5, 7, n=14).translate(tuple(polar(7.5, 45 + 90 * k))), polar(29, 270, 304), radial(270)) for k in range(4)]
             + bolt_holes(PCD2, N2, 0, 2.65, 319, 327) + bolt_holes(PCD3, N3, 0, 2.65, 283, 291) + bolt_holes(PCD2, N2, 0, 5.1, 315, 320) + bolt_holes(PCD3, N3, 0, 5.1, 290, 295) + [cyl(2.0, 280, 292.3, n=14).translate(tuple(polar(25.4, 45 * k))) for k in range(8)] + [rg(38.0, 40.0, 283, 285.2)] + [union([cyl(1.4, 309, 330, n=12).translate((25, 0, 0)), cyl(1.4, 20, 25.6, n=12).rotate((0, 90, 0)).translate((0, 0, 311))]).rotate((0, 0, q)) for q in COOL] + [cyl(1.5, 320.5, 330, n=12).translate(tuple(polar(28.6, 45 * k))) for k in range(8)])
    add("tf_centre_housing", "Centre bearing housing", "Joins the cold pump to the warm turbine and holds the bearings and seals.", M_PRINT, one(ch), zex(0), ["tf_turbine_housing", "tf_scroll_housing"])
    # ---- turbine housing
    rowt = scroll_rows("turbine"); gt = np.r_[np.linspace(2.4, 3, ND - 1), np.full(NR, 3.0)]; tin = duct(rowt); tout = duct(rowt + [turned(rowt[-1], 4.0)], np.r_[gt, 2.4]); tin = union([tin, sweep(np.array([rowt[0][0], rowt[0][0] + [0, 12, 0]]), 15.0, 40)])
    tb = rrev([(20, 224), (48.5, 224), (48.5, 231), (45, 233.5), (43, 238), (43, 262), (45, 270), (54, 276.5), (54, 284), (20, 284)], .9, NS) + rg(37, 48.2, 224, 230) + rg(33, 53.7, 278, 284)
    slot = rev([tuple(q) for q in ROOF] + [(33, 257.5), (34, 258.7), (36.2, 259.5), (42, 259.5)], NS); cup = [(0, 285), (33, 285), (33, 273), (31, 271.2), (26.6, 268.2), (23.6, 263.8), (22.5, 260), (22.5, 257.5), (22.5, 250), (0, 250)]
    hoopt = [hoop(rowt, i, 5.0) for i in range(ND - 1, 53, 4)]; vr = [plate([(41, 226), (47.5, 226), (47.5, 231), (52.5, 277), (52.5, 281), (41, 281)], 2.8, a) for a in range(0, 360, 30) if not (95 < a < 170 or a in (0, 30, 330))]
    pr = PORT["FT_IN"]["pos"]; pd1, pd2 = np.array([-53.6, 50, 246.0]), np.array([-37.5, 48.0, 228.6]); BOSSES.append(dict(pos=loc(pd1), dir=(-1.0, 0.0, 0.0), what="pressure", of="turbine inlet", owner="tf_turbine_housing")); BOSSES.append(dict(pos=loc(pd2), dir=(0.0, 0.0, -1.0), what="temperature", of="turbine inlet", owner="tf_turbine_housing"))
    b9, c9 = sboss(50.7, 290, 228.6, radial(290) + np.array([0, 0, -.33]), "pressure", "between the turbine wheels", "tf_turbine_housing", 7, 18.6, 8)
    gus = [plate([(44, 250), (52, 250), (62, 256), (62, 281), (44, 281)], 40, 0) ^ box(60, 3.4, 60, 0, (50, y, 262)) for y in (20, 0, -20)]
    th = cut((union([tb, tout, pad(253, 283), boss_add(pd1, (-1, 0, 0), 6, 5)] + hoopt + vr + gus) ^ cyl(90, 224, 284, n=48)) + port_flange(PORT["FT_IN"]) + boss_add(pd2, (0, 0, -1), 6, 5) + (b9 - cyl(49.2, 190, 224, n=NS)), [tin, slot, cyl(36.5, 220, 257.5, n=NS), rev(cup, 76), tap(268), c9, boss_cut(pd1, (-1, 0, 0), 6, 8), boss_cut(pd2, (0, 0, -1), 6, 8), rg(37.6, 39.4, 223, 225.2)]
             + bolt_holes(PCD3, N3, 0, 2.5, 273.5, 285) + bolt_holes(PCD4, N4, 0, 2.5, 220, 231.6))
    add("tf_turbine_housing", "Turbine inlet housing", "Its narrowing ring passage feeds warm methane evenly all round the first nozzle ring.", MCO, one(th), zex(-88), ["tf_centre_housing", "tf_exhaust_housing"])
    cupm = rev(cup, 76); hb = (cupm ^ rg(21.4, 34, 261.2, 274.4)); add("tf_heat_blanket", "Turbine heat barrier filling", "Soft fibre ring that keeps turbine warmth away from the cold bearings.", "Ceramic fibre blanket", one(hb), zex(-80), ["tf_turbine_housing", "tf_heat_shield"])
    add("tf_heat_shield", "Turbine heat barrier cover", "Thin metal cover that holds the fibre ring in place and reflects heat.", MCO, rev([(20.6, 261.2), (21.4, 261.2), (21.4, 274.4), (33, 274.4), (33, 275.2), (20.6, 275.2)], 76), zex(-76), ["tf_heat_blanket"])
    # ---- exhaust housing with outlet vanes and tail cone
    cs = [(25.0, 226), (25.4, 225.6), (25.4, 224.7), (25.0, 224.3)] + [tuple(q) for q in GAS_CONE if q[1] < 223.9]; cone = rev([(0, 226)] + cs, 72) - rev([(0, 227), (23.9, 227), (23.9, 225.7), (23.0, 225.0), (19.8, 224.1), (14.4, 221.9), (9.0, 217.8), (5, 213.2), (1.6, 210.8), (0, 210.4)], 60)
    ex = rrev([(0, 224), (48.5, 224), (48.5, 217.5), (38.5, 217.5), (36, 216.2), (24, 214.7), (20.8, 213.6), (19.4, 211.6), (19.4, 206), (0, 206)], .5, NS) + rg(20, 48.2, 218.2, 224); gas = rev([tuple(q) for q in GAS_SHROUD] + [(17, 190), (0, 190), (0, 230), (33.3, 230)], NS)
    k0 = 6; ov = blade(GAS_CONE[1:k0 + 1], GAS_SHROUD[1:k0 + 1], np.linspace(0, -16, k0) * -1, taper(k0, 1.5, .5, .5, .3), .8, 1.2)
    er = [plate([(20, 212.0), (22, 214.0), (37, 215.4), (37, 219), (20, 219)], 2.4, 20 * k) for k in range(0)]; b7, c7 = sboss(48.0, 190, 218.8, radial(190) + np.array([0, 0, -.5]), "temperature", "turbine outlet", "tf_exhaust_housing", 7, 3, 3); lowc = put(cyl(1.0, 0, 14.0, n=20), polar(31.4, 190, 220.2), radial(190)); b7 = b7.trim_by_plane((0, 0, -1), -223.9)
    eh = cut(union([cut(union([ex, port_flange(PORT["FT_OUT"]), b7]), [gas]), cone] + [v ^ rev([(12, 212), (38, 212), (38, 224), (24.4, 226), (12, 226)], 76) for v in around(ov, NVO, 7.0)]), bolt_holes(PCD4, N4, 0, 5.05, 204, 217.5) + [c7, lowc] + bolt_holes(PCD4, N4, 0, 2.65, 216, 225) + [cyl(17, 195, 206, n=76)]); add("tf_exhaust_housing", "Turbine outlet housing", "Thirteen vanes straighten the methane as it leaves, and a cone guides it into the outlet pipe.", M_PRINT, one(eh), zex(-196), ["tf_turbine_housing"])
    # ================================================================ static seals and bolts
    for id, nm, ri, ro, z0, e, t in (("tf_ring_j1", "Inlet housing seal ring", 43.0, 45.0, 369, 150, "tf_inlet_housing"), ("tf_ring_j2", "Scroll housing seal ring", 34.4, 36.4, 326, 44, "tf_centre_housing"), ("tf_ring_j3", "Centre housing seal ring", 38.0, 40.0, 284, -40, "tf_turbine_housing"), ("tf_ring_j4", "Outlet housing seal ring", 37.6, 39.4, 224, -160, "tf_exhaust_housing")):
        add(id, nm, "Soft silver-plated ring squeezed in its groove so no methane escapes at the joint.", MSIL, rg(ri, ro, z0, z0 + 1.2), zex(e), [t])
    def flange_bolts(tag, nm, n_, st, pr, z, up, d, grip, ex0, own, wire=False):
        for k in range(n_):
            a = st + 360 * k / n_; p = polar(pr, a, z); D = (0, 0, 1) if up else (0, 0, -1); M = place_matrix(p, D, float(rng.uniform(0, 360)) if not wire else 0, None if not wire else -radial(a + (360 / n_ / 2) * (-1 if k % 2 == 0 else 1)))
            add_i(f"tf_{tag}{k+1:02d}", f"{nm} bolt {k+1}", "Clamps two housings together so the joint cannot open.", MBOLT, f"tf_b{d}_{grip}" + ("w" if wire else ""), lambda: bolt(d, grip, "twelve", wire), M, zex(ex0), own)
    flange_bolts("inlet_bolt", "Inlet housing", N1, 7.5, PCD1, 375, True, 4, 12, 262, ["tf_inlet_housing"]); flange_bolts("scroll_bolt", "Scroll housing", N2, 0, PCD2, 320, False, 5, 13.6, 44, ["tf_centre_housing", "tf_scroll_housing"])
    flange_bolts("centre_bolt", "Centre housing", N3, 0, PCD3, 290, True, 5, 16, 36, ["tf_centre_housing", "tf_turbine_housing"], True); flange_bolts("outlet_bolt", "Outlet housing", N4, 0, PCD4, 217.5, False, 5, 13.6, -236, ["tf_exhaust_housing", "tf_turbine_housing"])
    # safety wire: each neighbouring pair of centre housing bolts
    def wire():
        h = 5 * .9 * .62; s = 2 * PCD3 * math.sin(math.radians(10)); t = np.linspace(0, 1, 25); y0, y1 = 5.3, s - 5.3; m = [cyl(.48, -5.0, s + 5.0, n=10).rotate((-90, 0, 0))]
        for f in (0, math.pi): m.append(sweep(np.c_[.46 * np.cos(6 * np.pi * t + f), y0 + (y1 - y0) * t, .46 * np.sin(6 * np.pi * t + f)], .42, 6))
        m.append(sweep(spline([(0, s + 4.6, 0), (.4, s + 6.0, .3), (1.6, s + 6.8, 1.6), (3.2, s + 6.6, 2.4)], 8), .6, 7)); return union(m).translate((0, 0, h))
    for k in range(1, N3, 2):
        a = 20 * k; p, p2 = polar(PCD3, a, 290), polar(PCD3, a + 20, 290); add_i(f"tf_wire{k//2+1}", f"Centre housing safety wire {k//2+1}", "Twisted wire through a pair of bolt heads so neither can turn loose.", "Stainless steel 304L", "tf_wire", wire, place_matrix(p, (0, 0, 1), -90, p2 - p), zex(48), [f"tf_centre_bolt{k+1:02d}", f"tf_centre_bolt{(k+1)%N3+1:02d}"])
    # cover on the front of the centre housing
    d = radial(270); p = polar(34.6, 270, 304); cvp = ccyl(10.4, 0, 3.2, .5) + ccyl(4.6, 0, 5.5, .6) - union([cyl(1.65, -1, 5, n=14).translate(tuple(polar(7.5, 45 + 90 * k))) for k in range(4)]); add("tf_port_cover", "Bearing flow port cover", "Closes the opening used to look at the bearings and to set their cooling flow.", M718, put(cvp, p, d), d * 26, ["tf_centre_housing"])
    for k in range(4): add_i(f"tf_cover_screw{k+1}", f"Bearing port cover screw {k+1}", "Holds the small round cover on the centre housing.", MBOLT, "tf_sock3", sm, place_matrix(p, d) @ place_matrix(polar(7.5, 45 + 90 * k, 3.2), (0, 0, 1), 17 * k), d * 44, ["tf_port_cover"])
    # balance return pipe
    s0, s1 = bl0 + bd * 3.0, bl1 + bd * 5.0; bc_ = tubelet(path([s0, polar(60.4, BA, 331.2), polar(60.4, BA, 398.0), s1], 5.5), D_BAL / 2, 1.7); add("tf_balance_pipe", "Balance return pipe", "Lets methane from behind the balance disc flow back to the pump inlet, which sets the balancing force.", "Stainless steel 321, tube", bc_, bd * 40 + zex(110), ["tf_scroll_housing", "tf_inlet_housing"])
    for i, p in enumerate((s0, s1)): add_i(f"tf_balance_nut{i+1}", f"Balance return pipe {'lower' if i == 0 else 'upper'} fitting", "Screwed joint that lets the balance pipe be taken off.", "Stainless steel 304L", "tf_fit5", fit5, place_matrix(p, bd), bd * 26 + zex((70, 180)[i]), ["tf_balance_pipe", ("tf_scroll_housing", "tf_inlet_housing")[i]])
    # name plate, shaped to the manifold it sits on
    SEG = dict(M=((0, 0, 0, 3), (0, 3, 1, 1.4), (1, 1.4, 2, 3), (2, 3, 2, 0)), E=((0, 0, 0, 3), (0, 3, 1.7, 3), (0, 1.5, 1.4, 1.5), (0, 0, 1.7, 0)), T=((0, 3, 2, 3), (1, 0, 1, 3)), H=((0, 0, 0, 3), (0, 1.5, 1.8, 1.5), (1.8, 0, 1.8, 3)), A=((0, 0, 1, 3), (1, 3, 2, 0), (.5, 1.1, 1.5, 1.1)), N=((0, 0, 0, 3), (0, 3, 1.8, 0), (1.8, 0, 1.8, 3)))
    def stroke(x0, y0, x1, y1, w=.42): L_ = math.hypot(x1 - x0, y1 - y0); return box(L_ + w, w, 40, 0, (0, 0, 20)).rotate((0, 0, math.degrees(math.atan2(y1 - y0, x1 - x0)))).translate(((x0 + x1) / 2, (y0 + y1) / 2, 0))
    txt = union([stroke(x0 + 2.55 * i, y0, x1 + 2.55 * i, y1) for i, c in enumerate("METHANE") for x0, y0, x1, y1 in SEG[c]] + [stroke(0, -1.6, 17, -1.6, .3)] + [cyl(.9, 0, 40, n=16).translate(q) for q in ((-1.9, 4.6, 0), (19.0, 4.6, 0), (-1.9, -3.0, 0), (19.0, -3.0, 0))]).translate((-8.55, -.8, 0))
    PM = lambda m: put(m, polar(47, 285, 256), radial(285), 0, polar(1, 375)); pl = PM(prism(rounded([(-11.6, -5), (11.6, -5), (11.6, 5), (-11.6, 5)], 1.0).to_polygons()[0], 0, 40)); lift = lambda q: duct(rowt, gt + q); base = lift(0)
    np_ = union([(pl ^ lift(.7)), (PM(txt) ^ lift(1.05))]) - base; add("tf_name_plate", "Methane pump name plate", "Names the pump and is shaped to the housing it is fixed on.", "Aluminium 6061, black anodised", np_, radial(285) * 30 + zex(-88), ["tf_turbine_housing"])
    # seal drains
    for i, a in enumerate(dr):
        p, d = dpos(a); hx = np.radians(np.arange(6) * 60); body = prism(np.c_[5.4 * np.cos(hx), 5.4 * np.sin(hx)], 2.5, 8) + cyl(4.0, 7, 12.5, n=40) - cyl(1.25, 0, 14, n=24) - cyl(2.4, 9, 14, n=32); q0 = p + d * 9; h = radial(a); w = q0 + d * 11
        C = path([q0, w, w + h * 15 + [0, 0, 1.0]], 7.0); tb_ = tubelet(C, D_DRAIN / 2, 1.6); u = unit(C[-1] - C[-2]); add(f"tf_drain_union{i+1}", f"Seal drain union {i+1}", "Screws into the centre housing where seal leakage is collected.", "Stainless steel 304L", put(body, p, d), h * 22 + [0, 0, 8], ["tf_centre_housing", f"tf_drain_tube{i+1}"])
        add(f"tf_drain_tube{i+1}", f"Seal drain tube {i+1}", "Leads collected seal leakage away from the shaft.", "Stainless steel 321, tube", tb_, h * 34 + [0, 0, 8], [f"tf_drain_union{i+1}"]); nutm = tube_fitting(D_DRAIN); e = C[-1] - u * 11.6
        add(f"tf_drain_nut{i+1}", f"Seal drain fitting {i+1}", "Joins the drain tube to its closing cap.", "Stainless steel 304L", put(nutm, C[-1] - u * 11.52, u), h * 44 + [0, 0, 8], [f"tf_drain_tube{i+1}"])
        cap = ccyl(4.6, 0, 6.0, .7) - cyl(1.2, -1, 3, n=20); add(f"tf_drain_cap{i+1}", f"Seal drain cap {i+1}", "Closes the drain when no measuring line is attached.", "Aluminium 6061, black anodised", put(cap, C[-1], u), h * 60 + [0, 0, 8], [f"tf_drain_nut{i+1}"])
    ladder(P); return P
UP = [("tf_seal_cartridge",), ("tf_carbon_ring1",), ("tf_seal_spacer",), ("tf_carbon_ring2",), ("tf_seal_clip",), ("tf_speed_ring",), ("tf_brg_cartridge",), ("tf_brg2_",), ("tf_brg_spacer_in", "tf_brg_spring"), ("tf_brg1_",), ("tf_seat_lower", "tf_ring_j2"), ("tf_low_seat_screw",), ("tf_thrust_disc",), ("tf_seat_screw",), ("tf_seat_upper",), ("tf_scroll_housing", "tf_balance_nut1", "tf_balance_pipe"), ("tf_scroll_vanes",), ("tf_impeller2",),
      ("tf_impeller2_cover",), ("tf_wear_ring2",), ("tf_front_plate_ring",), ("tf_front_plate",), ("tf_stage_sleeve",), ("tf_crossover",), ("tf_stage_seal", "tf_ring_j1"), ("tf_impeller1",), ("tf_impeller1_cover",), ("tf_wear_ring1",), ("tf_inlet_housing", "tf_balance_nut2", "tf_spare_plug"), ("tf_inlet_bolt",), ("tf_inducer",), ("tf_nose_nut",)]
DOWN = [("tf_seal_runner",), ("tf_brg_shim", "tf_ring_j3"), ("tf_brg3_",), ("tf_brg_carrier",), ("tf_carrier_bolt",), ("tf_heat_shield",), ("tf_heat_blanket",), ("tf_turbine_housing", "tf_name_plate"), ("tf_turbine_seal",), ("tf_turbine_sleeve",),
        ("tf_nozzle_ring",), ("tf_blade_ring1",), ("tf_t1_blade",), ("tf_turbine_disc1",), ("tf_tip_ring1",), ("tf_stator2_seal",), ("tf_stator2",), ("tf_blade_ring2",), ("tf_t2_blade",), ("tf_turbine_disc2",), ("tf_tip_ring2", "tf_ring_j4"), ("tf_tail_nut",), ("tf_exhaust_housing",), ("tf_outlet_bolt",)]
def ladder(P):
    """Opened-out view: every layer gets its own height above or below the centre housing; the shaft stands beside the stack."""
    done, zz = set(), {}
    for p in P: b = p.solid.solid.bounding_box() if isinstance(p.solid, Inst) else p.solid.bounding_box(); zz[p.id] = (b[2], b[5])
    def pick(g): return [p for p in P if p.id not in done and (p.id in g or any(q[-1] in "_tewk" and q not in zz and p.id.startswith(q) for q in g))]
    for seq, sg in ((UP, 1), (DOWN, -1)):
        edge = 327.0 if sg > 0 else 283.0                     # layers stand in the order they really go on
        for g in seq:
            m = pick(g)
            if not m: raise ValueError(f"explode: nothing matches {g}")
            lo, hi = min(zz[p.id][0] for p in m), max(zz[p.id][1] for p in m); d = edge + 4 - lo if sg > 0 else edge - 4 - hi; edge = (hi if sg > 0 else lo) + d
            for p in m: done.add(p.id); p.explode = (p.explode[0], p.explode[1], float(d))
    for p in P:
        if p.id.startswith(("tf_centre_bolt", "tf_scroll_bolt", "tf_wire")):      # these come in sideways between the two flanges, then along their own hole
            b = p.solid.solid.bounding_box() if isinstance(p.solid, Inst) else p.solid.bounding_box(); u = unit([(b[0] + b[3]) / 2 - X0, (b[1] + b[4]) / 2, 0]) * (45 if "bolt" in p.id else 70)
            p.explode = (float(u[0]) - 110.0, float(u[1]), {"c": 16.2, "s": -13.8, "w": 16.2}[p.id[3]])
        elif p.id in ("tf_shaft", "tf_tie_bolt"): p.explode = (-200.0 if p.id == "tf_shaft" else -230.0, 0.0, 0.0)
_v = lambda x, y, z: loc((x, y, z))
_rp, _rt = scroll_rows("pump"), scroll_rows("turbine")
PROBES = {"fuel": {"methane pump inlet": _v(15, 0, 420), "between the methane pump wheels": _v(*polar(39.8, 0, 371)), "methane pump scroll": loc(_rp[22][0]), "methane pump outlet duct": loc(_rp[-4][0]),
                   "methane turbine manifold": loc(_rt[30][0]), "between the methane turbine wheels": _v(*polar(29, 0, 234.35)), "methane turbine outlet": _v(0, 0, 204)}}
