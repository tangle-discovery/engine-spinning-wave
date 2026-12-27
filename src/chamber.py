"""Ring chamber: the outer cooled wall and everything bolted or welded to it. Methane path:
J_O_IN -> cold ring manifold (tapered) -> feeders -> lower gallery behind the lip -> 160 wall channels -> upper gallery -> runners -> warm collector (tapered) -> J_O_OUT."""
from common import *
import layout as L, random
GR = "Ring chamber"
CU, NI, NP, CO, TUBE, BOLT, AG, SS = ("Copper alloy (GRCop-42)", "Nickel alloy 718, machined", "Nickel alloy 625, printed", "Cobalt alloy 188", "Stainless steel 321, tube",
                                      "Alloy steel A286, bolts", "Silver-plated nickel alloy", "Stainless steel 304L")
# ------------------------------------------------------------------ wall outlines in (r,z)
HOT = np.asarray(L.OUTER_HOT, float)
D_CH = L.T_HOT + L.CH_DEPTH; D_BOND = D_CH + 0.4; D_OUT = D_CH + L.T_CLOSE
def _thin(P, tol):
    """Fewest points that stay within tol of the outline."""
    def f(i, j):
        if j - i < 2: return []
        d = P[j] - P[i]; q = P[i + 1:j] - P[i]; e = np.abs(d[0] * q[:, 1] - d[1] * q[:, 0]) / np.linalg.norm(d); k = int(np.argmax(e)); return [] if e[k] < tol else f(i, i + 1 + k) + [i + 1 + k] + f(i + 1 + k, j)
    return np.array([0, 1] + f(1, len(P) - 1) + [len(P) - 1])
KEEP = _thin(HOT, .17); HFINE = _thin(HOT, .02)            # the hot face itself stays within 0.02 mm of the contract
def off(d): return L.offset(HOT, -d)[KEEP]                       # moved away from the gas, fewer points than the hot face
def poly(p): return CrossSection.non_zero([np.asarray(p, float)]) if _area(p) > 0 else CrossSection.non_zero([np.asarray(p, float)[::-1]])
def _area(p): p = np.asarray(p, float); x, y = p[:, 0], p[:, 1]; return 0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))
def band(d0, d1): return poly(np.vstack([HOT[HFINE] if d0 == 0 else off(d0), off(d1)[::-1]]))
def spin(c, n=240): return Manifold.revolve(c, n)
_s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(HOT[::-1], axis=0), axis=1))]
def at_s(s): return np.array([np.interp(s, _s, HOT[::-1, 0]), np.interp(s, _s, HOT[::-1, 1])])       # hot-face point s mm up from the lip
S_J = 2.2; J0 = at_s(S_J); _T = unit(at_s(S_J + 1) - at_s(S_J - 1)); N_J = np.array([_T[1], -_T[0]])   # joint between wall and lip ring, square to the hot face
Z_LAND = -6.0; Z_BOT = -9.3; J1 = J0 + N_J * (J0[1] - Z_LAND) / -N_J[1]; R_LAND = 118.0
def above_joint(): a, b = J0 - N_J * 300, J0 + N_J * 300; return poly([a, b, b + _T * 400, a + _T * 400])
# gallery outlines
G_LO = [(103.5, -0.9), (104.6, -3.0), (112.0, -3.0), (112.0, 5.2), (110.2, 8.6), (106, 8.6), (103.2, 3.2), (102.4, 1.0)]
G_UP = [(110, 90.0), (115.4, 90.0), (115.4, 76.0), (119.8, 76.0), (119.8, 92.0), (116.4, 95.5), (110, 95.5)]      # turn-back: methane climbs to 4.5 mm below the injector, goes over the sleeve and down to the runners
Z_CH_TOP = 95.5; R_HUB = 122.8; R_FL = 124.0          # jacket hub; the machined bolting ring sits outside R_FL
# ------------------------------------------------------------------ iso-grid and azimuth plan
Y_FOOT = 7.5; PHI = 1.125; HOOPS = [25.0, 41.0, 57.0]; Z_SENS = 41.0; NODE = 9.0          # every node lies on a copper rib between two channels
SENS = [(1, "pressure"), (8, "pressure"), (16, "temperature"), (21, "pressure"), (31, "pressure"), (36, "temperature")]     # node numbers round the wall
SPARE = 28
def node(k): return PHI + NODE * k
# ------------------------------------------------------------------ manifolds
def _pick(R, z, r, u): u = unit(u); return np.array([R, z]) - r * u, u
FEED = dict(key="in", port="J_O_IN", rb=10.5, rs=5.0, sg=1, rho=20.0, n=28, od=5.6, idd=4.2, lean=8.0, first=5.0, wall=1.6)
FEED["P"], FEED["u"] = _pick(L.JI_TORUS["R"], L.JI_TORUS["z"], 10.5, (0.70, 0.71))
COLL = dict(key="out", port="J_O_OUT", rb=12.3, rs=5.4, sg=-1, rho=18.0, n=34, od=6.0, idd=4.6, lean=-7.4, first=5.0, wall=1.7)
COLL["P"], COLL["u"] = _pick(139.8, L.JO_TORUS["z"], 12.3, (0.8, -0.6))
def cp(r, a, z): return polar(r, a, z)
def route(M):
    """Centre line of a manifold: straight from the port, one smooth elbow, then round the axis with its branch side at a fixed place."""
    if "cache" in M: return M["cache"]
    p = L.PORTS[M["port"]]; f = flange_size(p["bore"]); az = math.degrees(math.atan2(p["pos"][1], p["pos"][0])); rp = float(np.hypot(*p["pos"][:2])); z0 = p["pos"][2]
    R0 = M["P"][0] + M["rb"] * M["u"][0]; rho = M["rho"]; da = math.degrees(math.asin(rho / (R0 + rho))); r_e = math.sqrt((R0 + rho) ** 2 - rho ** 2)
    e = radial(az); t = radial(az + 90 * M["sg"]); cen = e * r_e + t * rho + np.array([0, 0, z0]); a0 = az + M["sg"] * da
    P = [e * (rp - 2.0) + [0, 0, z0]]; R = [f["od_tube"] / 2]; W = [f["wall"]]; end = math.radians(90 - da)
    for k in range(13):
        b = end * k / 12; q = k / 12; q = q * q * (3 - 2 * q); P.append(cen - t * rho * math.cos(b) - e * rho * math.sin(b)); R.append(R[0] * (1 - q) + M["rb"] * q); W.append(W[0] * (1 - q) + M["wall"] * q)
    tail = 360 - 8.0 - da - math.degrees(M["rs"] / 130); m = 54; A = np.linspace(0, tail, m)
    for a in A[1:]:
        r = rad(M, a / tail); c = M["P"] + r * M["u"]; P.append(cp(c[0], a0 + M["sg"] * a, c[1])); R.append(r); W.append(M["wall"])
    M["az"], M["a0"], M["tail"] = az, a0, tail; M["cache"] = np.array(P), np.array(R), np.array(W); return M["cache"]
def rad(M, f): return M["rb"] * math.sqrt(1 - (1 - (M["rs"] / M["rb"]) ** 2) * f)
def sect(M, az):
    """(centre r, centre z, outside radius) of the manifold at an azimuth."""
    route(M); a = (M["sg"] * (az - M["a0"])) % 360; r = rad(M, min(a / M["tail"], 1.0)); c = M["P"] + r * M["u"]; return c[0], c[1], r
def dome(P, R):
    """Rounded blind end."""
    t = unit(P[-1] - P[-2]); th = np.radians([25, 48, 68, 82]); return np.vstack([P, [P[-1] + t * R[-1] * math.sin(x) for x in th]]), np.r_[R, [R[-1] * math.cos(x) for x in th]]
def branches(M): route(M); return [M["a0"] + M["sg"] * (M["first"] + 360.0 / M["n"] * k) for k in range(M["n"]) if M["first"] + 360.0 / M["n"] * k < M["tail"] - 2.0]
def branch_curve(M):
    """Tube from the wall gallery (azimuth lean) to the manifold (azimuth 0). Returns curve, and the two weld seats (point, outward direction)."""
    Pm = cp(M["P"][0], 0, M["P"][1]); u = np.array([M["u"][0], 0, M["u"][1]]); la = M["lean"]; s = np.sign(la)
    if M["key"] == "in": e = radial(la); wall0 = cp(110.8, la, 1.4); face = cp(R_LAND + 1.4, la, 1.4); dw = e; tan = 0.45
    else: e = radial(la); dw = unit(e + np.array([0, 0, -0.16])); face = cp(R_HUB + 1.2, la, 78.2); wall0 = face - dw * 5.0; tan = 0.5
    dm = unit(-u + s * radial(90) * tan)                                    # leaves the manifold leaning with the flow
    seat = Pm + dm * 2.2; A = seat; a1 = seat + dm * 2.2; b1 = face + dw * 2.0
    k = np.linalg.norm(b1 - a1) * 0.62; t = np.linspace(0, 1, 13)[:, None]; B = (1 - t) ** 3 * a1 + 3 * (1 - t) ** 2 * t * (a1 + dm * k) + 3 * (1 - t) * t * t * (b1 + dw * k) + t ** 3 * b1
    return np.vstack([[A], B, [wall0]]), (seat, dm), (face, dw)
def fillet(r, w=1.7):
    """Rippled fillet weld round a tube of radius r standing on a flat seat at z=0."""
    k = 36; m = rev([(r - .3, 0), (r + w, 0), (r + w * .96, w * .22), (r + w * .55, w * .55), (r + w * .22, w * .95), (r - .3, w * 1.02)], k)
    def f(p):
        a = np.arctan2(p[:, 1], p[:, 0]); q = np.hypot(p[:, 0], p[:, 1]); d = np.where((q > r + .1) & (p[:, 2] > .05), w * .055 * np.cos(np.round(a / (2 * np.pi) * k) * np.pi), 0); s = (q + d) / q; return np.c_[p[:, 0] * s, p[:, 1] * s, p[:, 2]]
    return m.warp_batch(f)
def TOP_G(z0, z1): return cyl(117, z0, z1, n=120) - cyl(115, z0 - 1, z1 + 1, n=120)
def rzm(a): c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
def wedge(a, b, R0=0.0, R1=149.0, z0=-20, z1=120):
    t = np.radians(np.linspace(a, b, max(3, int(abs(b - a) / 12) + 2))); p = np.vstack([[[0, 0]], np.c_[np.cos(t), np.sin(t)] * R1 / math.cos(math.radians(6.5))]); return prism(p if b > a else p[::-1], z0, z1)
def girth(C, i, r, w=3.2):
    b = weld_bead(r - 0.25, w); return put(b, C[i], unit(C[i + 1] - C[i - 1]))
# ------------------------------------------------------------------ pressure taps on the two manifolds
TAPS = [dict(M="in", az=262.0, what="pressure", of="cold methane entering the outer wall"), dict(M="out", az=93.0, what="temperature", of="warm methane leaving the outer wall")]
BOSSES = []; PROBES = {"fuel": {}, "lox": {}}
def manifold(M):
    """The whole tapered ring in one piece, before it is cut into welded sections: (metal, solid outline, bore)."""
    C, R, W = route(M); Co, Ro = dome(C, R); Ci, Ri = dome(C, R - W); out = sweep(Co, Ro, n=28); inn = sweep(Ci, Ri, n=24, extend=(3, 0)); p = L.PORTS[M["port"]]
    tc, (seat, dm), _ = branch_curve(M); boss = put(cyl(M["od"] / 2 + 2.9, -6.5, 0, M["od"] / 2 + 1.9, n=18), seat, dm); spot = put(cyl(M["od"] / 2 + 2.3, 0, 3, n=18), seat, dm); add, sub = [], [inn]; to = put(cyl(M["idd"] / 2, -8.5, 1, n=20), seat, dm)
    for a in branches(M): add.append(rotz(boss, a)); sub += [rotz(to, a), rotz(spot, a)]
    for t in TAPS:
        if t["M"] != M["key"]: continue
        c = sect(M, t["az"]); pos = cp(c[0] + c[2], t["az"], c[1]); d = radial(t["az"]); add.append(boss_add(pos, d, root=5)); sub.append(boss_cut(pos, d, through=4)); BOSSES.append(dict(pos=tuple(pos), dir=tuple(d), what=t["what"], of=t["of"], owner=None, az=t["az"]))
    # bleed boss on the blind end
    t = unit(C[-1] * [1, 1, 0]); add.append(put(ccyl(4.6, 0, R[-1] + 3.5, .5), C[-1], t)); sub.append(put(cyl(2.5, 0, R[-1] + 6), C[-1], t))      # points straight outwards so a tool can reach it
    m = cut(union([port_flange(p), cut(out, [cyl(200, 0, 1).translate((0, 0, -500))])] + add), sub).simplify(.012); return m, out, inn
def build():
    BOSSES.clear(); PROBES["fuel"].clear(); rnd = random.Random(7); P = []; add = P.append
    # ---------- wall layers
    up = above_joint(); liner = spin(band(0, D_CH) ^ up)
    d1, d2 = L.offset(HOT, -L.T_HOT), L.offset(HOT, -(D_CH + 0.7)); end = _s[-1] - _s[::-1]; send = 3.7
    def channel(sh=0):
        idx = [0] + [i for i in KEEP[1:] if _s[-1] - end[i] > send + .6]; sec = []; zs = [Z_CH_TOP] + ([52.5, 49.5, 47, 44.5, 41, 37.5, 35, 32.5] if sh else []); pts = []
        def pt(i0, i1, f): return (d1[i0] * (1 - f) + d1[i1] * f, d2[i0] * (1 - f) + d2[i1] * f)
        for z in zs: pts.append((np.array([np.interp(z, d1[::-1, 1], d1[::-1, 0]), z]), np.array([np.interp(z, d2[::-1, 1], d2[::-1, 0]), z])))
        pts += [(d1[i], d2[i]) for i in idx[1:] if d1[i][1] < (31 if sh else 90)]
        q = at_s(send); T = unit(at_s(send + 1) - at_s(send - 1)); n = np.array([T[1], -T[0]]); pts.append((q + n * L.T_HOT, q + n * (D_CH + .7)))
        for a, b in pts:
            y = sh * 1.2 * math.cos(math.pi * (a[1] - Z_SENS) / 23) ** 2 if abs(a[1] - Z_SENS) < 11.5 else 0.0; w = L.W_CH_OUT / 2; sec.append([(a[0], y - w, a[1]), (b[0], y - w, b[1]), (b[0], y + w, b[1]), (a[0], y + w, a[1])])
        return loft_pts(sec)
    c0, cp_, cm_ = channel(), channel(1), channel(-1); step = 360 / L.N_CH_OUT; bend = {}
    for k, _ in SENS: j = int(round((node(k) - step / 2) / step)); bend[j % 160] = -1; bend[(j + 1) % 160] = 1
    liner = cut(liner, [rotz({0: c0, 1: cp_, -1: cm_}[bend.get(j, 0)], j * step) for j in range(L.N_CH_OUT)])
    bondc = band(D_CH, D_BOND) ^ poly([(90, 9.2), (140, 9.2), (140, 88.6), (90, 88.6)]); bond = spin(bondc)
    o = off(D_OUT); o = o[(o[:, 1] > 9.5) & (o[:, 1] < 60)]
    outer = [(113.0, 100), (R_FL, 100), (R_FL, 87.6), (R_HUB, 86.2), (R_HUB, 75.0), (117.6, 69.0), (116.4, 66.5)] + [tuple(x) for x in o] + [(114.0, 8.8), (R_LAND, 5.4), (R_LAND, Z_LAND + .5), (R_LAND - .5, Z_LAND), (90, Z_LAND), (90, 100)]
    inner = poly(np.vstack([[(60, 100)], off(D_CH), [(60, -20)]])) + bondc + poly(G_LO) + poly(G_UP) + (poly([(60, -30), (118.5, -30), (118.5, 50), (60, 50)]) - up) + poly([(60, 99), (113.0, 99), (113.0, 101), (60, 101)])
    jacket = one(Manifold.revolve(poly(outer), 120) - spin(inner) - TOP_G(98.8, 101)); more, sub = [], []      # bores keep the shared 240 facets, the outside needs fewer
    # iso-grid: hoops and two families of slanted ribs
    def rib(slope, z0, z1, a0, w=1.7, h=2.1):
        zz = np.linspace(z0, z1, 3); S = []
        for z in zz:
            a = a0 + slope * (z - Z_SENS); hw = w / 2; r0, r1 = 115.6, 116.4 + h; S.append([cp(r0, a, z) - radial(a + 90) * hw * 1.5, cp(r1, a, z) - radial(a + 90) * hw, cp(r1, a, z) + radial(a + 90) * hw, cp(r0, a, z) + radial(a + 90) * hw * 1.5])
        return loft_pts(S)
    sl = NODE / 2 / 16.0; r1, r2 = rib(sl, 25, 71, 0), rib(-sl, 25, 71, 0)
    for k in range(40): more += [rotz(r1, node(k)), rotz(r2, node(k))]
    for z in HOOPS: rr = float(np.interp(z, o[::-1, 1], o[::-1, 0])) if z < 44 else 116.4; more.append(rev([(rr - 1, z - 1.5), (118.5, z - .8), (118.5, z + .8), (rr - 1, z + 1.5)], 120))
    fin = np.vstack([off(D_CH + 1.2), (off(D_OUT + 2.0))[::-1]]); fin = poly(fin) ^ poly([(100, 7), (130, 7), (130, 25.5), (100, 25.5)]); fin = max(fin.decompose(), key=lambda c: c.area()).extrude(1.7).rotate((90, 0, 0)).translate((0, .85, 0))
    more += [rotz(fin, node(k) + NODE / 2) for k in range(40)]
    # flange: scalloped rim, webs between the bolts
    vee = [(R_FL - 1.5, 100), (R_FL + 1.5, 100), (R_FL, 96.6)]; vcut = Manifold.revolve(poly([(R_FL - 1.5, 101), (R_FL + 1.5, 101), (R_FL + 1.5, 100), (R_FL, 96.6), (R_FL - 1.5, 100)]), 120); jacket = jacket - vcut
    F = L.CH_FLANGE; pitch = 360 / F["n"]; hole = cyl(F["bolt"] / 2 + .15, 80, 102, n=16).translate((F["pcd_r"], 0, 0)); sc = cyl(4.6, 80, 102, n=16).translate((138.3, 0, 0))
    web = prism([(121, 80.6), (122.6, 80.6), (126.6, 87.2), (126.6, 89), (121, 89)], -1.1, 1.1).rotate((90, 0, 0))
    flg = cut(spin(poly([(R_FL, 100), (134.4, 100), (135, 99.4), (135, 88.6), (134.4, 88), (R_FL, 88)]), 120), [vcut] + [rotz(hole, 3.75 + pitch * k) for k in range(F["n"])] + [rotz(sc, pitch * k) for k in range(F["n"])])
    web = web - (cyl(140, 88, 101) - cyl(R_FL, 80, 110, n=120))
    for k in range(F["n"]): more.append(rotz(web, pitch * k))
    add(Part("ch_flange", "Chamber bolting ring", GR, "Stiff machined ring that carries the bolts joining the chamber to the injector.", NI, one(flg), (0, 0, 12), ["ch_jacket"]))
    add(Part("ch_flange_weld", "Bolting ring weld", GR, "Joins the bolting ring to the jacket and is machined flush so the injector lands flat.", NP, Manifold.revolve(poly(vee), 120), (0, 0, 24), ["ch_jacket", "ch_flange"], lambda p: np.full(len(p), .3)))
    # branch seats, bracket pads, sensor bosses, lip screw holes
    for M, zf in ((FEED, 1.4), (COLL, 0)):
        tc, _, (face, dw) = branch_curve(M); b = put(cyl(M["od"] / 2 + 1.9, -3.4, 0, n=14), face, dw); t = sweep(tc, M["od"] / 2, n=20)
        for a in branches(M): more.append(rotz(b, a)); sub.append(rotz(t, a))
    BR = brackets(); pad = box(6.0, 23, 16, .6, (118.0, 0, 41)); ph = union([cyl(2.0, -6, 1, n=24).rotate((0, 90, 0)).translate((121.0, y, 41)) for y in (-Y_FOOT, Y_FOOT)])
    for a in BR: more.append(rotz(pad, a)); sub.append(rotz(ph, a))
    taps = []
    for k, what in SENS:
        a = node(k); pos = cp(118.4, a, Z_SENS); d = radial(a); more.append(boss_add(pos, d)); t = boss_cut(pos, d, through=9.6 if what == "pressure" else 6.9); sub.append(t); taps.append(t)
        BOSSES.append(dict(pos=tuple(pos), dir=tuple(d), what=what, of="gas in the ring chamber" if what == "pressure" else "copper wall between two cooling channels", owner="ch_jacket"))
    a = node(SPARE); more.append(boss_add(cp(118.4, a, Z_SENS), radial(a))); sub.append(boss_cut(cp(118.4, a, Z_SENS), radial(a)))
    LS = [x + FEED["lean"] + 180 / FEED["n"] for x in branches(FEED)]; LS.append(LS[-1] + 360 / FEED["n"])
    lh = cyl(1.5, -7, -1.2, n=14).translate((114.6, 0, 0)); sub += [rotz(lh, a) for a in LS]
    jacket = one(cut(union([jacket] + more), sub).simplify(.03)); liner = one(cut(liner, taps).simplify(.006)); bond = one(cut(bond, taps))
    hl = lambda p: .34 * np.clip((22 - p[:, 2]) / 22, 0, 1) ** 1.5
    weldpts = [rotp(branch_curve(M)[2][0], a) for M in (FEED, COLL) for a in branches(M)]; hw = heat_near(weldpts, 7.5, .42)
    add(Part("ch_liner", "Outer cooled wall", GR, "Copper inner skin that faces the flame and hands its heat to the methane running in its channels.", CU, liner, (0, 0, -150), ["ch_bond", "ch_jacket", "ch_lip"], hl))
    add(Part("ch_bond", "Outer wall bond layer", GR, "Thin layer that joins the copper wall to the strong jacket around it.", CO, bond, (0, 0, -85), ["ch_jacket"]))
    add(Part("ch_jacket", "Outer wall jacket", GR, "Strong ribbed shell that closes the cooling channels and carries the chamber pressure.", NP, jacket, (0, 0, 0), ["ch_liner"], lambda p: np.maximum(hw(p), .5 * np.clip((2 - p[:, 2]) / 9, 0, 1))))
    # ---------- lip ring
    hp = [HOT[i] for i in HFINE[::-1] if _s[len(HOT) - 1 - i] < S_J - .05]
    lc = poly([(98.35, -1.0), tuple(hp[0])] + [tuple(x) for x in hp[1:]] + [tuple(J0), tuple(J1), (R_LAND - .5, Z_LAND), (R_LAND, Z_LAND - .5), (R_LAND, -8.5), (R_LAND - .8, Z_BOT), (104.6, Z_BOT)]) - poly([(107, -7.7), (109, -7.7), (109, -6 + .0), (109, 0), (107, 0)])
    lc = max(lc.decompose(), key=lambda c: c.area()); lip = spin(lc); s = [rotz(cyl(1.65, -12, -5, n=16).translate((114.6, 0, 0)), a) for a in LS] + [rotz(cyl(3.4, -12, -5, n=18).translate((120.2, 0, 0)), (a + b) / 2) for a, b in zip(LS, LS[1:] + [LS[0] + 360])]
    lip = one(cut(lip, s).simplify(.01)); add(Part("ch_lip", "Replaceable lip ring", GR, "Forms the hot outer edge of the nozzle throat and unscrews when it is worn.", CO, lip, (0, 0, -190), ["ch_liner", "ch_jacket"], lambda p: np.clip(1.0 - np.hypot(p[:, 0], p[:, 1]).__sub__(98) / 21, .15, .92)))
    add(Part("ch_lip_seal", "Lip ring seal", GR, "Stops hot gas creeping between the lip ring and the jacket.", AG, spin(poly([(107, -7.7), (109, -7.7), (109, -7.2), (107.6, -7.2), (107.6, -6.5), (109, -6.5), (109, -6), (107, -6)]), 120), (0, 0, -172), ["ch_jacket"]))
    for i, a in enumerate(LS): add(Part(f"ch_lipscrew{i+1:02d}", f"Lip ring screw {i+1}", GR, "Holds the lip ring to the jacket.", BOLT, inst("lipscrew", lambda: bolt(3, 7.6, "twelve"), place_matrix(cp(114.6, a, Z_BOT), (0, 0, -1), rnd.uniform(0, 360))), (0, 0, -215), ["ch_lip", "ch_jacket"]))
    for i in range(0, len(LS) - 1, 2): add(Part(f"ch_lipwire{i//2+1:02d}", f"Lip screw safety wire {i//2+1}", GR, "Twisted wire that stops two lip ring screws from turning.", SS, inst("lipwire", lambda: wire(3 * .8, 2 * 114.6 * math.sin(math.pi / FEED["n"])), wire_place(114.6, LS[i], LS[i + 1], Z_BOT - 3 * .22)), (0, 0, -228), [f"ch_lipscrew{i+1:02d}", f"ch_lipscrew{i+2:02d}"]))
    # ---------- top joint
    add(Part("ch_top_seal", "Chamber to injector seal ring", GR, "Soft-plated ring squeezed between chamber and injector so no gas escapes.", AG, TOP_G(98.8, 100), (0, 0, 14), ["ch_jacket"]))
    for k in range(F["n"]):
        a = 3.75 + pitch * k; sp = rnd.uniform(0, 360)
        n = f"{k+1:02d}"; q = lambda z, d: place_matrix(cp(F["pcd_r"], a, z), (0, 0, d), sp if d > 0 else -sp)
        add(Part(f"ch_stud{n}", f"Injector joint stud {k+1}", GR, "Clamps the injector onto the chamber, with a nut at each end.", BOLT, inst("stud", lambda: stud(5, 109 - 88 + 2 * 6.4), q(88 - 6.4, 1)), (0, 0, 52), [f"ch_nut{n}", f"ch_lownut{n}"]))
        add(Part(f"ch_nut{n}", f"Injector joint upper nut {k+1}", GR, "Is tightened from above to press the injector onto the chamber.", AG, inst("jn", lambda: nut(5), q(109, -1)), (0, 0, 84), [f"ch_stud{n}"]))
        add(Part(f"ch_lownut{n}", f"Injector joint lower nut {k+1}", GR, "Holds the lower end of the stud under the bolting ring.", BOLT, inst("jn", lambda: nut(5), q(88, 1)), (0, 0, -26), [f"ch_stud{n}", "ch_flange"]))
    for k in range(0, F["n"], 2): add(Part(f"ch_wire{k//2+1:02d}", f"Injector joint safety wire {k//2+1}", GR, "Twisted wire that stops two lower nuts from turning.", SS, inst("jwire", lambda: wire(5 * .88, 2 * F["pcd_r"] * math.sin(math.radians(pitch / 2))), wire_place(F["pcd_r"], 3.75 + pitch * k, 3.75 + pitch * (k + 1), 88 - 1.0)), (0, 0, -40), [f"ch_lownut{k+1:02d}", f"ch_lownut{k+2:02d}"]))
    # ---------- manifolds, branches, welds
    WORD = {"in": ("Cold methane ring", "Cold methane feeder tube", "Spreads the cold methane evenly round the bottom of the wall, narrowing as it hands flow away.", "Carries cold methane from the ring to the gallery behind the lip."),
            "out": ("Warm methane collector ring", "Warm methane runner tube", "Gathers the warmed methane from the wall, widening towards its outlet.", "Carries warmed methane from the top of the wall to the collector.")}
    shells = {}
    BRK = BR
    for M in (FEED, COLL):
        k = M["key"]; n1, n2, f1, f2 = WORD[k]; m, solid, bore = manifold(M); C, R, W = route(M); keep = [m, bore]; sg = M["sg"]; az = lambda i: math.degrees(math.atan2(C[i][1], C[i][0]))
        br = branches(M); cutaz = []
        for f in (.27, .52, .77):                                                       # joints midway between two branches
            t = M["a0"] + sg * M["tail"] * f; j = min(range(len(br) - 1), key=lambda q: abs((br[q] + br[q + 1]) / 2 - t) + 99 * (min(abs(((br[q] + br[q + 1]) / 2 - x + 180) % 360 - 180) for x in BR) < 5)); cutaz.append((br[j] + br[j + 1]) / 2 + sg * 0.6)
        e = M["a0"] + sg * (M["tail"] + 5.6); lim = cutaz + [e]; ws = [wedge(*sorted(x)) for x in zip(lim, lim[1:])]; segs = [cut(m, ws)] + [m ^ w for w in ws]; mids = [M["az"] + sg * 45] + [sum(x) / 2 for x in zip(lim, lim[1:])]
        for i, s in enumerate(segs):
            ex = radial(mids[i]) * 95 + np.array([0, 0, -30 if k == "in" else 18]); wp = [rotp(branch_curve(M)[1][0], a) for a in br] + [cp(sect(M, a)[0], a + d, sect(M, a)[1] + dz) for a in cutaz for d in (0,) for dz in (-9, 0, 9)]
            add(Part(f"ch_ring_{k}_{i+1}", f"{n1}, section {i+1}", GR, f1, NP, one(s), tuple(ex), [], heat_near(wp, 6.5, .40)))
        for t in [b for b in BOSSES if b["owner"] is None]:
            q = next(i for i, s in enumerate(segs) if not (put(cyl(6, 1.5, 4), t["pos"], t["dir"]) ^ s).is_empty()); t["owner"] = f"ch_ring_{k}_{q+1}"; t.pop("az")
        for i, a in enumerate(cutaz):
            j = int(np.argmin([np.linalg.norm(c - cp(sect(M, a)[0], a, sect(M, a)[1])) for c in C])); c = sect(M, a); b = put(weld_bead(c[2] - .3, 3.0, 44), cp(c[0], a, c[1]), radial(a + 90 * sg)) - solid; keep.append(b)
            add(Part(f"ch_girth_{k}_{i+1}", f"{n1} joint weld {i+1}", GR, "Joins two sections of the ring manifold.", NP, one(b.simplify(.03)), tuple(radial(a) * 95 + np.array([0, 0, -30 if k == "in" else 18])), [f"ch_ring_{k}_{i+1}", f"ch_ring_{k}_{i+2}"], lambda p: np.full(len(p), .3)))
        tc, (sm, dm), (sw, dw) = branch_curve(M); tb = sweep(tc, M["od"] / 2, n=20) - sweep(tc, M["idd"] / 2, n=20, extend=(1, 1)); so = sweep(tc, M["od"] / 2, n=20); wm, ww = put(fillet(M["od"] / 2), sm, dm) - so, put(fillet(M["od"] / 2), sw, dw) - so
        shells[k] = union(keep); clear_ = put(cyl(M['od'] / 2 + 1.9 + .3, 0, 3.0, n=24), sm, dm); near_ = union([sweep(tc[1:], M['od'] / 2 + .5, n=16), clear_]); shells[k] = union([shells[k]] + [rotz(near_, a) for a in br])
        for i, a in enumerate(br):
            X = rzm(a); ex = radial(a + M["lean"] / 2) * 42 + np.array([0, 0, -18 if k == "in" else 10]); owner = next(f"ch_ring_{k}_{q+1}" for q, s in enumerate(segs) if not (rotz(put(cyl(M["od"] / 2 + 1.5, -1, 0), sm, dm), a) ^ s).is_empty())
            add(Part(f"ch_{k}_tube{i+1:02d}", f"{n2} {i+1}", GR, f2, TUBE, inst(f"tube_{k}", lambda: tb, X), tuple(ex), ["ch_jacket", owner], heat_ends(np.array([rotp(sm, a), rotp(sw, a)]), 5.5, .45)))
            add(Part(f"ch_{k}_weld{i+1:02d}a", f"{n2} {i+1}, weld at the wall", GR, "Seals the tube to the jacket.", NP, inst(f"weldw_{k}", lambda: ww, X), tuple(ex * .55), ["ch_jacket", f"ch_{k}_tube{i+1:02d}"]))
            add(Part(f"ch_{k}_weld{i+1:02d}b", f"{n2} {i+1}, weld at the ring", GR, "Seals the tube to the ring manifold.", NP, inst(f"weldr_{k}", lambda: wm, X), tuple(ex * 1.45), [owner, f"ch_{k}_tube{i+1:02d}"]))
        # bleed plug on the blind end
        t = unit(C[-1] * [1, 1, 0]); X = place_matrix(C[-1] + t * (R[-1] + 3.5), t); add(Part(f"ch_bleed_{k}", f"{n1} bleed plug", GR, "Closes the opening used to let trapped gas out of the far end of the ring.", NI, inst("bleed", lambda: bolt(5, 6, "hex"), place_matrix(C[-1] + t * (R[-1] + 3.5), t, 20)), tuple(radial(mids[-1]) * 95 + t * 25 + np.array([0, 0, -30 if k == "in" else 18])), [f"ch_ring_{k}_{len(segs)}"]))
    # ---------- brackets that tie both rings to the jacket
    for i, a in enumerate(BR): P += bracket(i + 1, a, shells, segs_owner=None)
    t = place_matrix(cp(124.4, node(SPARE), Z_SENS), radial(node(SPARE)), 11); add(Part("ch_blank", "Spare sensor hole plug", GR, "Closes a sensor hole that is not in use.", SS, inst("blank", lambda: bolt(8, 5, "hex"), t), tuple(radial(node(SPARE)) * 60), ["ch_jacket"]))
    aa = 2.25 * 10; PROBES["fuel"].update({"middle of an outer wall channel": tuple(cp(112.2, aa, 62)), "lower gallery of the outer wall": tuple(cp(110.6, aa, 1.0)), "upper gallery of the outer wall": tuple(cp(117.6, aa, 84)), "turn at the top of the outer wall": tuple(cp(115.0, aa, 93))})
    return P
def stud(d, L_):
    """Double-ended stud from z=0 to z=L_: threaded ends of full diameter, slimmer middle, small hexagon socket at the top."""
    a = np.radians(np.arange(6) * 60); q = d / 2; c = .5; w = d * .43
    return rev([(0, 0), (q - c, 0), (q, c), (q, 7.5), (w, 8.3), (w, L_ - 8.3), (q, L_ - 7.5), (q, L_ - c), (q - c, L_), (0, L_)], nseg(q)) - prism(np.c_[1.25 * np.cos(a), 1.25 * np.sin(a)], L_ - 2.2, L_ + 1)
def wire(rh, L_):
    """Twisted pair between two bolt heads: a loop round each head lying on its flange, wires 0.7 mm. Local X joins the heads, z=0 is the flange top."""
    q = .36; ro = rh + q + .04; lp = lambda x: rev([(ro + q * math.cos(t), q + q * math.sin(t)) for t in np.arange(6) * math.pi / 3], 24).translate((x, 0, 0)); x0, x1 = ro - .2, L_ - ro + .2; m = 18
    a = np.arange(10) * math.pi / 5; rr = q * (1.25 + .75 * np.cos(2 * a)); sec = []
    for i in range(m + 1): t = i / m; b = t * (x1 - x0) / 3.6 * math.pi; sag = .5 * math.sin(math.pi * t); w = min(1, .55 + 4 * min(t, 1 - t)); sec.append(np.c_[np.full(10, x0 + (x1 - x0) * t), w * rr * np.cos(a + b) + sag, q * 1.0 + w * rr * np.sin(a + b) + (1 - w) * 0 + .38 * w])
    return union([lp(0), lp(L_), loft_pts(sec), sphere(q * 1.1, (x0, 0, q)), sphere(q * 1.1, (x1, 0, q))])
def sphere(r, c): return Manifold.sphere(r, 12).translate(tuple(map(float, c)))
def wire_place(r, a0, a1, z):
    p, q = cp(r, a0, z), cp(r, a1, z); return place_matrix(p, (0, 0, -1), 0, unit(q - p))
def rotp(p, a): return (rzm(a) @ np.r_[p, 1])[:3]
def brackets():
    """Eight azimuths for the brackets, as even as sensors, ports and tubes allow: each strap passes midway between two tubes."""
    used = [node(k) for k, _ in SENS] + [node(SPARE)]; gap = lambda x: abs((x + 180) % 360 - 180); out = []; free = []
    for a in np.arange(0, 360, .5):
        s = 0
        for M in (FEED, COLL):
            br = branches(M); lo = min(((a - b) * np.sign(M["lean"])) % 360 for b in br); s = max(s, abs(lo - 180 / M["n"] - .5)); s += 99 * (gap(a - M["az"]) < 13)
        if min(gap(a - u) for u in used) > 9.8 and s < 2.4: free.append((a, s))
    for t in range(8):
        c = [(s * 3 + .5 * gap(a - (12 + 45 * t)), a) for a, s in free if all(gap(a - b) > 20 for b in out)]
        if c: out.append(float(min(c)[1]))
    return sorted(out)
def bracket(i, a, shells, segs_owner):
    """Two arms from one foot. Each arm ends in half a cradle that is open outwards, so a ring section can move straight in; the strap closes it from outside."""
    P = []; e = radial(a); sec = {"in": sect(FEED, a), "out": sect(COLL, a)}; H = 4.2; B = 2.3; loc = {k: rotz(shells[k] ^ wedge(a - 6, a + 6, 0, 170), -a) for k in shells}
    foot = box(3, 2 * Y_FOOT + 7.5, 15, .5, (122.5, 0, 41)); rows = (-Y_FOOT, Y_FOOT); parts = [foot]
    for k, hs in (("in", -1), ("out", 1)):                                      # hs: side of the hinge, away from the other ring
        r, z, q = sec[k]; zh = z + hs * (q + B + .2); zl = z - hs * (q + B + 3.0); ax = lambda m: m.rotate((90, 0, 0)).translate((r, 0, zh))
        tor = rev([(r + (q + B) * math.cos(t), z + (q + B) * math.sin(t)) for t in np.arange(24) * math.pi / 12], 120) ^ box(80, 2 * H, 80, 0, (r, 0, z)); inside = box(60, 60, 90, 0, (r - 30, 0, z))
        lug = box(7.6, 2 * H, 8.0, .5, (r, 0, zl + hs * .6)); body = union([tor, lug]); kn = ax(cyl(2.3, -H, H, n=16)); mid = box(7, 3.0, 7, 0, (r, 0, zh)); ends = box(7, 20, 7, 0, (r, 0, zh)) - box(9, 3.0, 9, 0, (r, 0, zh)); pin = ax(cyl(1.2, -H - .6, H + .6, n=16))
        xh = r + 3.8; bore = cyl(2.0, -13.5, 9, n=16).rotate((0, 90, 0)).translate((xh, 0, zl)); arm = Manifold.batch_hull([box(1, 6.4, 6.4, 0, (r - 3, 0, zl)), box(1, 6.4, 6.4, 0, (r - 11, 0, zl)), box(1, 5.0, 11, 0, (122.6, 0, 41))])
        lite = cyl(2.0, -9, 9, n=16).rotate((90, 0, 0)).translate(((r - 11 + 124) / 2, 0, (zl + 41) / 2))
        cr = union([(body ^ inside) - (kn ^ mid), kn - mid]); st = union([(body - inside) - (kn ^ ends), kn ^ mid]); parts.append(cut(union([cr, arm - lite]), [pin, bore, loc[k]])); st = cut(st, [pin, bore, loc[k]])
        w = "lower" if k == "in" else "upper"; ex = e * 78 + np.array([0, 0, 14.0 * hs]); t = radial(a + 90)
        P += [Part(f"ch_strap_{k}{i}", f"Ring support {i}, {w} strap", GR, "Closes round the outside of the ring manifold and holds it in its cradle.", SS, one(rotz(st, a).simplify(.015)), tuple(ex), [f"ch_bracket{i}"]),
              Part(f"ch_pin_{k}{i}", f"Ring support {i}, {w} hinge pin", GR, "Lets the strap swing open when its screw is undone.", BOLT, Inst(_proto("hinge", lambda: cyl(1.2, -H - .6, H + .6, n=16).rotate((90, 0, 0))), rzm(a) @ place_matrix((r, 0, zh), (0, 0, 1))), tuple(e * 66 + np.array([0, 0, 14.0 * hs]) + t * 16), [f"ch_strap_{k}{i}", f"ch_bracket{i}"], kind="ch_pin#"),
              Part(f"ch_strapbolt_{k}{i}", f"Ring support {i}, {w} strap screw", GR, "Pulls the strap tight.", BOLT, inst("strapbolt", lambda: bolt(4, 13, "twelve"), rzm(a) @ place_matrix((xh, 0, zl), (1, 0, 0), 37 * i)), tuple(ex + e * 24), [f"ch_strap_{k}{i}", f"ch_bracket{i}"], kind="ch_strapbolt#")]
    ph = [cyl(2.15, 100, 126, n=16).rotate((0, 90, 0)).translate((0, y, 41)) for y in rows]; head = [cyl(4.2, 124, 175, n=20).rotate((0, 90, 0)).translate((0, y, 41)) for y in rows]
    body = cut(union(parts), [loc["in"], loc["out"]] + ph + head)
    P.insert(0, Part(f"ch_bracket{i}", f"Ring support {i}", GR, "Ties both ring manifolds to the jacket so they cannot shake.", NI, one(rotz(body, a).simplify(.02)), tuple(e * 52), ["ch_jacket"]))
    for j, y in enumerate(rows): P.append(Part(f"ch_brbolt{i}{'ab'[j]}", f"Ring support {i}, foot screw {j+1}", GR, "Fastens the support to a pad on the jacket.", BOLT, inst("brbolt", lambda: bolt(4, 8.4, "socket"), rzm(a) @ place_matrix((124, y, 41), (1, 0, 0), 23 * i + 50 * j)), tuple(e * 72), [f"ch_bracket{i}", "ch_jacket"], kind="ch_brbolt#"))
    return P
def _proto(k, make):
    if k not in PROTO: PROTO[k] = make()
    return k
if __name__ == "__main__": print(len(build()))
