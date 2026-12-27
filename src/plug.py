"""Plug nozzle: the inner cooled wall, the throat shoulder, the plug, its inner frame, and the pipes that rise through the hole in the injector.
Path of the methane: inlet flange on the axis (z 176) -> centre feed pipe -> tip distributor -> 32 -> 65 -> 130 cooling channels -> header in the
top flange -> 36 holes -> collector ring -> 6 riser pipes -> gathering pipe -> outlet flange at (34, 34, 176)."""
import math, numpy as np
import layout as L
from common import *
from scipy.ndimage import gaussian_filter1d
G = "Plug nozzle"
CU, N625, N718 = "Copper alloy (GRCop-42)", "Nickel alloy 625, printed", "Nickel alloy 718, machined"
SS, TUBE, TI, BOLT, AG = "Stainless steel 304L", "Stainless steel 321, tube", "Titanium 6Al-4V", "Alloy steel A286, bolts", "Silver-plated nickel alloy"
CO, PTFE, FOIL, AL = "Cobalt alloy 188", "Glass-filled PTFE", "Gold-coated polyimide foil", "Aluminium 7075, clear anodised"

# ------------------------------------------------------------------ outline: s = distance along the gas side from the injector face, d = depth below it
_A = L.INNER_ALL; _s = np.r_[0, np.cumsum(np.hypot(*np.diff(_A, axis=0).T))]; SMAX = _s[-1]
_S = np.linspace(0, SMAX, 2400); _X = np.c_[np.interp(_S, _s, _A[:, 0]), np.interp(_S, _s, _A[:, 1])]
_t = np.gradient(_X, axis=0); _a = gaussian_filter1d(np.unwrap(np.arctan2(_t[:, 1], _t[:, 0])), 7, mode="nearest"); _a[:4] = -math.pi / 2
def gas(s): return np.array([np.interp(s, _S, _X[:, 0]), np.interp(s, _S, _X[:, 1])])
def nrm(s): a = np.interp(s, _S, _a); return np.array([math.sin(a), -math.cos(a)])      # into the metal, towards the axis
def P(s, d): return gas(s) + nrm(s) * d
def s_of_z(z): return float(np.interp(-z, -_X[:, 1], _S))
D1, D2, D3 = L.T_HOT, L.T_HOT + L.CH_DEPTH, L.T_HOT + L.CH_DEPTH + L.T_CLOSE                # channel floor, back of the copper, back of the shell
Z_BASE = L.Z_TIP + 3.2                                                                    # top of the base plate
S_G2, S_G1 = s_of_z(-10.0), s_of_z(-97.5)                                                 # copper joints, each bridged by a transfer gallery
S_TOP, S_TIPB = 3.6, s_of_z(-146.0)                                                       # channel ends at the top; end of the lower shell on the distributor
WIDE = 10.0; N, NB, NT = 112, 88, 72                                                                      # half-width of the gallery rings along the wall; facets of every turned part of mine
S_W = float(_S[np.argmax(_X[:, 0])]); S_FL = s_of_z(84.0); S_END = s_of_z(-170.6)
def _stations(fix, tol=0.15):
    out = [0.0]; fix = sorted(set([float(f) for f in fix] + [SMAX]))
    while out[-1] < SMAX - 1e-6:
        a = out[-1]; nxt = min(f for f in fix if f > a + 1e-6); b = min(nxt, a + (50.0 if a < S_G2 else 18.1 if a < S_G1 else 9.1))
        while b > a + 0.7:
            q = np.linspace(a, b, 12); X = np.array([P(x, 0) for x in q]); Y = np.array([P(x, D2) for x in q]); bad = 0
            for Z in (X, Y): c = Z[-1] - Z[0]; n = np.array([-c[1], c[0]]) / np.hypot(*c); bad = max(bad, np.abs((Z - Z[0]) @ n).max())
            if bad <= 0.17: break
            b = a + (b - a) * 0.88
        if nxt - b < 3.4: b = nxt
        out.append(b)
    return np.array(out)
STN = _stations([S_TOP, S_W, S_G2 - 3, S_G2, S_G2 + 3, S_G1 - 3, S_G1, S_G1 + 3, S_END])
def CS(p): return CrossSection.non_zero([np.asarray(p, float)])
def rect(r0, r1, z0, z1): return CS([(r0, z0), (r1, z0), (r1, z1), (r0, z1)])
def _fill(d):                                                                             # everything deeper than d, mirrored so later offsets do not eat the axis
    q = [P(s, d) for s in STN]; q = [(q[0][0], 140.0)] + [tuple(x) for x in q]; e = q[-1]; q.append((e[0] - 6, e[1] - 30)); return CS(q + [(-a, b) for a, b in q[::-1]])
R2 = _fill(D2)
def deeper(d): return R2.offset(-(d - D2), JoinType.Round, 2.0, 48).simplify(.06) if d > D2 else R2
R3 = deeper(D3); POS = rect(0, 200, -400, 400)
def between(s0, s1, d=40.0):                                                              # the strip of section between two cuts square to the wall
    lo, hi = [], []
    for s in np.r_[s0, STN[(STN > s0 + 1e-6) & (STN < s1 - 1e-6)][::1], s1]: lo.append(P(s, -3))
    a, b = P(s0, d), P(s1, d); return CS(lo + [b, a])
def turn(cs, n): return Manifold.revolve(cs ^ POS, int(n))
NIA, NIB, NIT = 56, 40, 40                                                                # facets of the surfaces that only my own parts see
def shell(s0, s1, d, n, ni):
    """Turned wall from the back of the copper to depth d, between two cuts square to the wall."""
    return turn(R2 ^ between(s0, s1, 24.0), n) - turn(deeper(d), ni)
def gallery(s0, d, n, ni, lug=None, h=7.2):
    g = shell(s0 - WIDE, s0 + WIDE, d, n, ni); g = g if lug is None else g + turn(lug, ni)
    return g - turn((_fill(D2 - .8) - deeper(6.2)) ^ between(s0 - h, s0 + h), ni)

# ------------------------------------------------------------------ copper wall with channels, built straight from its cross-sections
def slotted(s0, s1, c0, c1, n, mg, width, swirl, phase=0.0):
    """Copper shell from s0 to s1; n channels open at the back between c0 and c1, their direction leaning by swirl(s) degrees. mg facets per channel."""
    st = [s for s in STN if s0 - 1e-6 <= s <= s1 + 1e-6]; rows, sr = [], []; ph = 0.0; prev = None
    for s in st:
        g, f, l = P(s, 0), P(s, D1), P(s, D2)
        if prev is not None: ph += (s - prev) * math.tan(math.radians(swirl((s + prev) / 2))) / (0.5 * (l[0] + lp))
        prev, lp = s, l[0]; w = width(s, l[0]); inside = c0 - 1e-6 <= s <= c1 + 1e-6; k = np.arange(n); base = phase + ph + 2 * np.pi * k / n; pit = 2 * np.pi / n
        ga = (base[:, None] + pit * (np.arange(mg) / mg - 0.5)[None]).ravel(); hl, hf = w / 2 / l[0], w / 2 / f[0]
        def ring_(op):
            a = np.stack([base - hl, base - hf if op else base - hl, base + hf if op else base + hl, base + hl], 1).ravel(); q = [l, f if op else l, f if op else l, l]
            r = np.tile([x[0] for x in q], n); z = np.tile([x[1] for x in q], n); return np.c_[r * np.cos(a), r * np.sin(a), z]
        gv = np.c_[g[0] * np.cos(ga), g[0] * np.sin(ga), np.full(len(ga), g[1])]
        if abs(s - c0) < 1e-6: rows += [(gv, ring_(False)), (None, ring_(True))]; sr += [s, s]
        elif abs(s - c1) < 1e-6: rows += [(gv, ring_(True)), (None, ring_(False))]; sr += [s, s]
        else: rows.append((gv, ring_(inside))); sr.append(s)
    V, F, off = [], [], 0; gi, ii = [], []; sg = [None]
    for (gv, iv), s in zip(rows, sr):
        if gv is not None:
            if gi:                                                                         # rings between the stations, on the gas side only: they carry the streaks of the heat tint
                m = int(np.ceil((s - sg[0]) / (6.0 if s > 100 else 3.6 if s > 83 else 12.0 if s > 60 else 60.0) - .15)); A0, A1 = V[last], gv; a0, a1 = np.arctan2(A0[:, 1], A0[:, 0]), np.arctan2(A1[:, 1], A1[:, 0]); da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
                for j in range(1, m): g = P(sg[0] + (s - sg[0]) * j / m, 0); a = a0 + da * j / m; gi.append(off + np.arange(len(a))); V.append(np.c_[g[0] * np.cos(a), g[0] * np.sin(a), np.full(len(a), g[1])]); off += len(a)
            sg[0] = s; last = len(V); gi.append(off + np.arange(len(gv))); V.append(gv); off += len(gv)
        ii.append(off + np.arange(len(iv))); V.append(iv); off += len(iv)
    for R, rev_ in ((gi, True), (ii, False)):
        for a, b in zip(R[:-1], R[1:]):
            a1, b1 = np.roll(a, -1), np.roll(b, -1); q = [np.stack([a, a1, b1], 1), np.stack([a, b1, b], 1)]
            F += [x[:, ::-1] for x in q] if rev_ else q
    def cap(g, i, flip):
        m, k = len(g), len(i); f = []; a = b = 0; tg = np.arange(m + 1) / m; q0 = -2.0; iv = i
        ti = np.array([(j // 4 + (.2, .3, .7, 1.1)[j % 4]) / n for j in range(k)] + [1 + .2 / n])                       # order that also closes an open channel end
        while a < m or b < k:
            if b >= k or (a < m and tg[a + 1] <= ti[b + 1]): f.append((g[a], g[(a + 1) % m], iv[b % k])); a += 1
            else: f.append((g[a % m], iv[(b + 1) % k], iv[b])); b += 1
        f = np.array(f); return f[:, ::-1] if flip else f
    F += [cap(gi[0], ii[0], False), cap(gi[-1], ii[-1], True)]
    m = Mesh(np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.uint32)); M = Manifold(m)
    if str(M.status()) != "No error": raise ValueError(f"slotted: {M.status()}")
    if M.volume() < 0: M = Manifold(Mesh(np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.uint32)[:, ::-1]))
    return M.simplify(1e-4)
NCH, LEAN, RISER, COL_R = (130, 65, 32), 11.0, (5.6, 4.2), (17.0, 14.6)                       # channel numbers wall/plug/tip, lean of the plug channels in degrees, riser and column radii
W1 = lambda s, r: min(L.W_CH_IN, 0.58 * 2 * math.pi * r / 130)
W2 = lambda s, r: min(2.5, 0.58 * 2 * math.pi * r / 65)
W3 = lambda s, r: min(2.7, 0.62 * 2 * math.pi * r / 32)

_HZ = [(-178, .80), (-174, .52), (-169, .30), (-155, .27), (-140, .33), (-122, .41), (-104, .47), (-90, .55), (-76, .64), (-62, .75), (-50, .85), (-36, .92), (-20, .95), (-6, .97), (6, .98), (13, .90), (20, .74), (28, .56), (38, .38), (52, .22), (70, .13), (100, .10)]
def streaky(n, sw, s0, seed, print_=.035, weld=.16):
    """Heat tint of the gas side. Nearly black at the throat shoulder and the first third of the plug, then maroon, brown, light brown, a dark rim at the tip.
    Every channel, and every rib between two channels, is its own streak along the flow: its colour bands sit a little higher or lower than its neighbour's."""
    st = STN[STN >= s0 - 1e-6]; ph = np.r_[0, np.cumsum([(b - a) * math.tan(math.radians(sw)) / (0.5 * (P(a, D2)[0] + P(b, D2)[0])) for a, b in zip(st[:-1], st[1:])])]; zz = np.array([gas(x)[1] for x in st])
    g = np.random.default_rng(seed); m = 2 * n; hz = np.array(_HZ).T; k = np.arange(m); wide = sum(g.uniform(.5, 1) * np.sin(2 * np.pi * (q * k / m + g.uniform())) for q in (2, 3, 5, 9, 14)) / 1.8
    fine = g.normal(0, 1, m); fine = np.repeat(fine[::2], 2) * .75 + fine * .45; blot = g.normal(0, 1, (m, 16)); blot = (blot + np.roll(blot, 1, 0) * .7) / 1.2
    def f(p):
        z = p[:, 2]; r = np.hypot(p[:, 0], p[:, 1]); d = np.abs(r - np.interp(-z, -_X[:, 1], _X[:, 0])); j = np.round((np.arctan2(p[:, 1], p[:, 0]) - np.interp(-z, -zz, ph)) / (2 * np.pi) * m).astype(int) % m
        amp = np.interp(z, [-178, -165, -130, -60, 0, 30, 100], [1, 3, 8, 9, 3, 4, 3]); u = (z + 180) / 18.7; i = np.clip(u.astype(int), 0, 14); t = u - i; b = blot[j, i] * (1 - t) + blot[j, i + 1] * t
        q = np.interp(z + amp * (.8 * wide[j] + .8 * fine[j] + .6 * b), *hz) + .028 * b - print_ * np.where(j % 2 == 0, 1, -1)                 # even columns lie over a channel: cooler
        for zw in (-10.0, -97.5): q = q + weld * np.clip(.6 + .5 * b + .3 * fine[j], .1, 1.3) * np.exp(-((z - zw) / 3.6) ** 2)               # darker, uneven, beside the two skin welds
        return np.where(d < .45, np.clip(q, .07, 1), .06)
    return f
def heat_base(p):
    a = np.arctan2(p[:, 1], p[:, 0]); r = np.hypot(p[:, 0], p[:, 1]); return np.interp(r, [0, 7, 11, 15, 17], [.30, .36, .46, .66, .84]) + .07 * np.sin(3 * a + 1) + .05 * np.sin(7 * a)

PROBES = {"fuel": {}}; BOSSES = []
def build():
    B = []
    def add(id, name, fn, mat, solid, ex=(0, 0, 0), touches=(), heat=None, notes=""): B.append(Part("pl_" + id, name, G, fn, mat, solid, tuple(float(x) for x in ex), ["pl_" + t for t in touches], heat, notes)); return B[-1].solid
    BOSSES.clear(); PROBES["fuel"].clear()
    E_PIPE, E_TOP, E_SK = (0, 0, 70), (0, 0, 0), (0, 0, -170); E_SH = [np.array([0, 0, -300.]), (0, 0, -330), (0, 0, -360)]; E_CU = [np.array([0, 0, -430.]), (0, 0, -480), (0, 0, -530)]
    # ============================================================== copper
    sw1 = lambda s: 0.0; sw2 = sw3 = lambda s: LEAN
    A = slotted(0, S_W, S_TOP, S_W + 9, 130, 2, W1, sw1); As = slotted(S_W, S_G2, S_W - 9, S_G2 - 3, 130, 2, W1, sw1); Bm = slotted(S_G2, S_G1, S_G2 + 3, S_G1 - 3, 65, 2, W2, sw2); C = slotted(S_G1, SMAX, S_G1 + 3, S_END, 32, 2, W3, sw3)
    C = C.trim_by_plane((0, 0, 1), Z_BASE)
    welds = []
    for s in (S_G2, S_G1):
        q = [P(s - 1.5, -.05), P(s + 1.5, -.05), P(s + .7, 2.6), P(s - .7, 2.6)]; welds.append(rev(q, 130 if s == S_G2 else 120))
    q = [P(S_W - 1.5, -.05), P(S_W + 1.5, -.05), P(S_W + .7, .8), P(S_W - .7, .8)]; ww = rev(q, 130)                       # stops 0.2 mm above the channel floors
    As = one(cut(As, [welds[0], ww])); A = one(A - ww); Bm = one(cut(Bm, welds)); C = one(C - welds[1])
    add("liner_wall", "Inner cooled wall", "Carries heat out of the burning ring into 130 methane channels.", CU, A, E_CU[0], ["shell_wall", "top_flange", "weld_shoulder"], streaky(130, 0.0, 0, 3))
    add("liner_shoulder", "Throat shoulder skin", "Turns the burning gas inwards through the throat, cooled by the same 130 channels.", CU, As, E_CU[0] + np.array([0, 0, -26]), ["liner_wall", "shell_shoulder", "gallery_upper", "weld_shoulder"], streaky(130, 0.0, 0, 3))
    add("weld_shoulder", "Shoulder skin weld", "Joins the inner wall to the throat shoulder at the widest place.", N625, ww, E_CU[0] + np.array([0, 0, -13]), ["liner_wall", "liner_shoulder"], streaky(80, 0, 0, 13))
    add("liner_plug", "Plug skin, middle", "Guides the exhaust inwards while 65 methane channels cool it from behind.", CU, Bm, E_CU[1], ["shell_plug", "gallery_upper", "gallery_lower"], streaky(65, LEAN, S_G2, 5))
    add("liner_tip", "Plug skin, lower cone", "Lets the exhaust finish expanding, cooled by the coldest methane in 32 channels.", CU, C, E_CU[2], ["shell_tip", "tip_body", "base_plate"], streaky(32, LEAN, S_G1, 8))
    add("weld_upper", "Upper skin weld", "Joins the throat shoulder to the plug skin so that hot gas cannot get between them.", N625, welds[0], np.add(E_CU[1], (0, 0, 26)), ["liner_shoulder", "liner_plug"], lambda p, f=streaky(75, 0, 0, 11): np.clip(f(p) + .05, .9, 1))
    add("weld_lower", "Lower skin weld", "Joins the two pieces of the plug skin.", N625, welds[1], np.add(E_CU[2], (0, 0, 26)), ["liner_plug", "liner_tip"], lambda p, f=streaky(60, 0, 0, 12, weld=.12): np.clip(f(p) - .06, .30, .52))
    # ============================================================== gallery rings
    GAL2 = gallery(S_G2, 9.4, N, NIA, rect(54.4, 72.0, -9.0, -4.0) ^ deeper(D3 + 1)); GAL1 = gallery(S_G1, 8.6, NB, NIB)
    # ============================================================== top flange with header
    F = L.IN_FLANGE; fl = (rect(F["r0"], 95, F["z0"], 100) + rect(P(S_FL, D3)[0], 95, P(S_FL, 0)[1], 100) + CS([(83.7, 88.2), (85.7, 88.2), (85.7, 85.0)])) ^ R2
    fl = fl - rect(84.4, 95, 88.6, 96.6); FL = turn(fl, N)
    holes = [cyl(2.15, 86, 101, n=10).translate(tuple(polar(F["pcd_r"], 5 + 10 * k))) for k in range(36)]
    ducts = [put(cyl(2.5, 0, 16, n=8), polar(71, 10 * k, 92.4), radial(10 * k)) for k in range(36)]
    seal_g = turn(rect(84.5, 86.5, 98.6, 101), N); FL = cut(FL, holes + [seal_g] + ducts)
    add("top_flange", "Inner wall top flange", "Holds the inner wall to the injector and gathers the warm methane from all 130 channels.", N718, FL, (0, 0, -60), ["liner_wall", "shell_wall", "collector"])
    add("top_seal", "Inner wall seal ring", "Soft-plated ring squeezed under the injector so burning gas stays in the ring.", AG, turn(rect(84.5, 86.5, 98.6, 100), N), (0, 0, -20), ["top_flange"])
    for k in range(36):
        a = 5 + 10 * k; up = 40 * (1 if k % 2 else 1)
        spin = (k * 37) % 60
        add(f"top_bolt{k+1:02d}", f"Inner wall flange bolt {k+1}", "Pulls the inner wall flange up against the injector.", BOLT, inst("bolt4in", lambda: bolt(4.0, 25.6, "twelve"), place_matrix(polar(F["pcd_r"], a, 88), (0, 0, -1), spin)), (0, 0, -100), ["top_flange"])
        add(f"top_nut{k+1:02d}", f"Inner wall flange nut {k+1}", "Holds the flange bolt on top of the injector rim.", BOLT, inst("nut4", lambda: nut(4.0), place_matrix(polar(F["pcd_r"], a, 109), (0, 0, -1), spin + 11)), (0, 0, 24), [f"top_bolt{k+1:02d}"])
    # ============================================================== collector ring
    prof = CS([(74, 85.6), (74, 98.6), (72.6, 100), (64, 100), (59.6, 98.6), (57, 95.6), (56, 92), (57, 88.4), (59.6, 85.6), (62.4, 84.4), (72.8, 84.4)])
    cav = CS([(71.6, 87.4), (71.6, 96.4), (70.6, 97.4), (64.4, 97.4), (61.2, 96.2), (59.2, 94.2), (58.5, 92), (59.2, 89.8), (61.2, 87.8), (63, 87), (71.2, 87)])
    RUN = [73, 127, 178, 12, -33, -83]; ENT = [121.0, 134.3, 148.0, 122.6, 136.4, 150.6]; H = np.array([34.0, 34.0]); LEG = [45, 100, 152, 228, 302, 350]
    COL = turn(prof ^ rect(71.8, 90, 0, 200), N) + turn(prof ^ rect(0, 72.4, 0, 200), 64); stubs, bores, tubes, beads, hubs, hbores = [], [], [], [], [], []
    for az, ze in zip(RUN, ENT):
        sg = 1 if az > 45 else -1; span = abs(az - 45); u = np.linspace(0, 1, 60); e = 13.0          # end azimuth offset where the pipe meets the gathering pipe
        th = az + (45 + sg * 0 - az) * (u ** 1.25); r = 48 + (64.8 - 48) * (1 - u) ** (1.15 + span / 90); z = 99.0 + (ze + 6 - 99.0) * (1 - (1 - u) ** (1.9 - span / 240))
        X = np.stack([r * np.cos(np.radians(th)), r * np.sin(np.radians(th)), z], 1); X = np.vstack([[polar(64.8, az, 94.0)], X]); 
        c = spline(X[[0, 1, 9, 18, 28, 38, 48, 60]], 26, t0=(0, 0, 1)); keep = np.hypot(c[:, 0] - H[0], c[:, 1] - H[1]) > 4.0; c = c[:np.argmin(keep) + 1] if not keep.all() else c; rr = np.hypot(c[:, 0] - H[0], c[:, 1] - H[1]); 
        i0 = int(np.argmax(c[:, 2] > 103.0)); i1 = int(np.argmax(rr < 19.5)); s0 = sweep(c[:i0 + 1], np.linspace(8.0, 6.6, i0 + 1), n=20); s1 = sweep(c[i1:], 6.8, n=24); b = sweep(c, RISER[1], n=16)
        stubs.append(s0); hubs.append(s1); bores.append(b); tubes.append((sweep(c[i0 - 1 if i0 else 0:i1 + 2], RISER[0], n=24), s0, s1, b)); q = [unit(c[j + 1] - c[j]) for j in (i0 - 1, i0, i1 - 1, i1)]; ga, gb = (1.2 + 6.8 * math.tan(math.acos(min(1, x @ y))) for x, y in ((q[0], q[1]), (q[2], q[3])))
        beads.append((c[i0] + q[1] * ga, q[1], c[i1] - q[2] * gb, q[2]))
    pads = [rev([(0, 0), (5.2, 0), (5.2, 4.2), (4.8, 4.6), (0, 4.6)], 14).translate(tuple(polar(67.4, a, 98.4))) for a in LEG]; padh = [cyl(1.5, 99.4, 104, n=20).translate(tuple(polar(67.4, a))) for a in LEG]
    lim = cyl(74, 80, 130, n=N); cavs = turn(cav, NIA)
    bp = np.array(polar(57.2, 228, 96.4)); bd = unit(np.array(polar(-0.62, 228, .78))); BOSSES.append(dict(pos=bp, dir=bd, what="pressure", of="warm methane in the plug collector", owner="pl_collector"))
    COL = union([COL] + stubs + pads + [boss_add(bp, bd, root=4.0)]) ^ lim; COL = one(cut(COL, [cavs] + bores + ducts + padh + [boss_cut(bp, bd, through=6)]))
    add("collector", "Warm methane collector ring", "Gathers the methane that has cooled the plug and passes it to six riser pipes.", N625, COL, (0, 0, -20), ["top_flange"])
    # gathering pipe
    hx, hy = H; head = rev([(0, 111), (6, 111), (10.6, 112.6), (13.2, 116), (13.8, 120), (13.8, 152), (13.0, 156), (13, 164.25), (0, 164.25)], 48).translate((hx, hy, 0)); ribs = [ring(13.0, 14.5, z, z + 2.2).translate((hx, hy, 0)) for z in (152.4,)]
    hb = np.array([hx, hy, 111.0]); BOSSES.append(dict(pos=hb, dir=np.array([0, 0, -1.0]), what="temperature", of="warm methane leaving the plug", owner="pl_head"))
    hbore = rev([(0, 114.2), (5, 114.2), (8.8, 115.6), (10.8, 118.6), (11, 121), (11, 165), (0, 165)], 48).translate((hx, hy, 0))
    HEAD = union([head] + ribs + hubs + [boss_add(hb, (0, 0, -1), root=3.0)]); HEAD = one(cut(HEAD, [hbore] + bores + [boss_cut(hb, (0, 0, -1), through=4)]))
    add("head", "Gathering pipe", "Joins the six riser pipes into one outlet that leads to the turbines.", N625, HEAD, (0, 0, 60), ["outlet_flange"])
    solids_run = []
    for k, ((t, s0, s1, b), bd_) in enumerate(zip(tubes, beads)):
        t = one(cut(t, [COL, HEAD, b, s0, s1])); solids_run.append(t)
        add(f"riser{k+1}", f"Warm methane riser {k+1}", "Carries warm methane up from the collector ring to the gathering pipe.", TUBE, t, (0, 0, 20), ["collector", "head"], heat_near([bd_[0], bd_[2]], 7, .5))
    for k, (p0, t0, p1, t1) in enumerate(beads):
        for q, (p, t, w) in enumerate(((p0, t0, "lower"), (p1, -t1, "upper"))):
            m = inst("bead56", lambda: rev([(5.6, -.95), (6.05, -.6), (6.25, 0), (6.05, .6), (5.6, .95)], 24), place_matrix(p, t)); add(f"riser{k+1}_weld{q+1}", f"Riser {k+1} {w} weld", "Seals the end of the riser pipe.", N625, m, (0, 0, 20 if q == 0 else 34), [f"riser{k+1}"], lambda x: np.full(len(x), .42))
    po, pi = L.PORTS["J_I_OUT"], L.PORTS["J_I_IN"]
    add("outlet_flange", "Plug outlet flange", "Connects the plug's warm methane to the turbine line.", N718, port_flange(po), (0, 0, 90), ["head"])
    add("outlet_weld", "Plug outlet weld", "Joins the outlet flange to the gathering pipe.", N625, weld_bead(13.0, 2.4).translate((hx, hy, 164.25)), (0, 0, 78), ["outlet_flange", "head"], lambda x: np.full(len(x), .45))
    # ============================================================== centre feed pipe
    zt = 176 - flange_size(16)["t"] - 6
    add("inlet_flange", "Plug inlet flange", "Lets cold methane into the pipe that runs down the middle of the plug.", N718, port_flange(pi), (0, 0, 120), ["feed_upper"])
    up = union([ring(8, 9.6, 140, zt), ring(9.4, 11.6, 151.0, 153.6)]) - cyl(8, 100, 200)
    add("feed_upper", "Cold feed pipe, upper piece", "Leads cold methane down from the inlet flange.", TUBE, up, (0, 0, 100), ["feed_bellows", "inlet_flange"])
    add("feed_collar", "Feed pipe collar", "Holds the support spider down on the shoulder of the feed pipe.", SS, ring(9.6, 12.4, 158.6, 161.4), (0, 0, 108), ["feed_upper", "spider"])
    bl = bellow(8.0, 111.0, 7, 3.6, 4.4, .9, 24, 106.0, 140.0)
    add("feed_bellows", "Feed pipe bellows", "Flexes as the cold pipe shrinks, so it does not tear loose from the hot plug.", TUBE, one(bl), (0, 0, 80), ["feed_upper", "feed_lower"])
    zs = -151.0; low = ring(8, 9.6, zs, 106)
    add("feed_lower", "Cold feed pipe, long piece", "Carries cold methane down the middle to the tip of the plug.", TUBE, low, (0, 0, -60), ["tip_body"])
    for i, (z, n_) in enumerate(((zt, "inlet"), (140.0, "upper bellows"), (106.0, "lower bellows"))):
        add(f"feed_weld{i+1}", f"Feed pipe {n_} weld", "Seals a joint in the cold feed pipe.", N625, inst("bead96", lambda: weld_bead(9.6, 2.2), place_matrix((0, 0, z))), (0, 0, 110 - 16 * i), ["feed_upper" if i < 2 else "feed_lower"], lambda x: np.full(len(x), .42))
    # cold sleeve: thin tube held off the feed pipe, foil round it, bands
    z0, z1 = -135.0, 98.0; SL = [ring(11.6, 12.2, z0, z1)]
    cap = [ring(9.6, 12.2, z0 - 1.2, z0), ring(9.6, 12.2, z1, z1 + 1.2)]; cap, topcap = cap[:1], cap[1]; SLV = union(SL + cap)
    add("sleeve", "Cold pipe shield tube", "Leaves a still gap round the feed pipe so the hot plug does not boil the methane.", TUBE, SLV, (0, 0, -90), ["feed_lower"])
    add("sleeve_cap", "Shield tube end ring", "Closes the top of the shield tube once its spacers are inside.", TUBE, topcap, (0, 0, -70), ["sleeve", "feed_lower"])
    for i, z in enumerate((-112, -66, -20, 26, 72)):
        add(f"standoff{i+1}", f"Shield tube spacer {i+1}", "Keeps the shield tube off the cold pipe while passing very little heat.", PTFE, inst("standoff", lambda: cut(ring(9.6, 11.6, 0, 5), [put(cyl(1.0, -3, 8, n=16), polar(11.4, a)) for a in range(0, 360, 60)]), place_matrix((0, 0, z))), (0, 0, -90), ["sleeve", "feed_lower"])
    zf = [-134 + 46 * i for i in range(6)]
    for i in range(5): add(f"foil{i+1}", f"Foil wrap {i+1}", "Reflects heat away from the cold feed pipe.", FOIL, inst("foil", lambda: rev([(12.2, .8), *[(12.75 + (.22 if j % 2 else -.05), .8 + 44.4 * j / 9) for j in range(10)], (12.2, 45.2)], 40), place_matrix((0, 0, zf[i]))), (0, 0, -90), ["sleeve"])
    for i, z in enumerate(zf[1:-1]):
        add(f"foil_band{i+1}", f"Foil band {i+1}", "Clamps two pieces of foil wrap to the shield tube.", SS, inst("fband", lambda: rev([(12.2, -.8), (12.7, -.8), (12.7, -2.2), (13.5, -2.2), (13.5, 2.2), (12.7, 2.2), (12.7, .8), (12.2, .8)], 64) - (ring(12.2, 13.02, .8, 9) + ring(12.2, 13.02, -9, -.8)), place_matrix((0, 0, z))), (0, 0, -90), ["sleeve"])
    # ============================================================== tip distributor, base plate
    ro = 9.6; e = P(SMAX, 0); tb_out = R2 ^ rect(0, 40, Z_BASE, P(S_TIPB, 0)[1] + 8) ^ between(S_TIPB, SMAX + .0, 40)
    tb = tb_out - CS([(0, -169.4), (2, -169.2), (9.4, -169.4), (10.6, -168.2), (10.6, -161), (8.0, -157.6), (8.0, -100), (0, -100)]) - rect(0, 9.6, zs, 0) - (deeper(D3) ^ CS([(12.2, -155.4), (12.2, -100), (60, -100), (60, -152.0), (14.5, -153.6)]))
    grv = (R2 - deeper(5.0)) ^ between(s_of_z(-163.6), s_of_z(-170.4)); tb = tb - grv
    TB = turn(tb, NT); cone = rev([(0, -170.2), (5.2, -170.2), (3.4, -167.6), (1.6, -164.4), (0.7, -162.6), (0, -162.3)], 24)
    ports = [rotz(prism([(-2.7, 0), (-1.9, -1.35), (1.9, -1.35), (2.7, 0), (1.9, 1.35), (-1.9, 1.35)], 8.6, 17.5).rotate((0, 90, 0)).translate((0, 0, -166.4)), a) for a in np.arange(16) * 22.5 + 11.25]
    fins = [rotz(box(12, 1.6, 30, 0, (15.5, 0, -140)), 22.5 + 45 * k) ^ turn(tb_out ^ rect(9.6, 60, -157, -151.5), NT) for k in range(8)]
    screws = [k * 30 + 15 for k in range(12)]; sh = [cyl(1.06, Z_BASE - 1, Z_BASE + 3.4, n=12).translate(tuple(polar(11.6, a))) for a in screws]
    plen = cyl(9.2, Z_BASE - 1, Z_BASE + 2.0); mp = cyl(2.6, Z_BASE + 1, -168.4, n=24)
    TB = one(cut(union([TB, cone] + fins), ports + sh + [plen, mp]))
    add("tip_body", "Tip distributor", "Turns the cold methane round at the tip and shares it among the 32 lowest channels.", N625, TB, (0, 0, -395), ["liner_tip", "shell_tip", "base_plate"])
    mpz = rev([(0, Z_BASE + 1.2), (1.6, Z_BASE + 1.2), (2.6, Z_BASE + 2.0), (2.6, -169.0), (1.9, -168.4), (0, -168.4)], 24) - cyl(.8, -171.4, -160, n=14)
    TB2 = None
    add("meter_plug", "Base flow metering plug", "Sets how little methane seeps through the base plate.", N718, mpz, (0, 0, -560), ["tip_body"], notes="The drilled passage ends blind in this display model, so the methane side stays closed in the leak test.")
    # tip body must be open for the plug's head: the cone above it is seated on the plug
    bpz = rev([(0, L.Z_TIP), (gas(SMAX)[0], L.Z_TIP), (gas(s_of_z(Z_BASE))[0], Z_BASE), (0, Z_BASE)], 96); hx_ = []
    for i in range(-8, 9):
        for j in range(-8, 9):
            x, y = 2.25 * (i + j / 2), 2.25 * j * math.sqrt(3) / 2
            if math.hypot(x, y) < 8.7: hx_.append(cyl(.52, -200, -150, n=6).translate((x, y, 0)))
    blind = [cyl(.5, L.Z_TIP - 1, L.Z_TIP + 1.6, n=6).translate(tuple(polar(14.6, a))) for a in np.arange(0, 360, 20)]
    csk = [cyl(1.15, L.Z_TIP - 1, Z_BASE + 1, n=12).translate(tuple(polar(11.6, a))) + cyl(1.85, L.Z_TIP - 1, L.Z_TIP + 2.0, n=16).translate(tuple(polar(11.6, a))) for a in screws]
    BP = one(cut(bpz, hx_ + blind + csk))
    add("base_plate", "Porous base plate", "Closes the cut-off tip and lets a little methane seep out to keep it cool.", CO, BP, (0, 0, -590), ["tip_body", "liner_tip"], heat_base)
    for i, a in enumerate(screws): add(f"base_screw{i+1:02d}", f"Base plate screw {i+1}", "Fastens the porous base plate to the tip.", BOLT, inst("bolt2", lambda: bolt(2.0, 4.0, "socket"), place_matrix(polar(11.6, a, L.Z_TIP + 2.0), (0, 0, -1), i * 23)), (0, 0, -625), ["base_plate", "tip_body"], lambda p: np.full(len(p), .5))
    # ============================================================== shells behind the copper
    def stringers(z0, z1, n, h, t=1.6): return union([rotz(put_plane((deeper(D3 - .5) - deeper(D3 + h)) ^ rect(0, 200, z0, z1), t), a) for a in np.arange(n) * 360.0 / n])
    I2 = turn(R2, N); I2B, I2C = turn(R2, NB), turn(R2, NT)
    ribA = stringers(29.2, 52.8, 8, 3.0); SA = union([shell(S_FL, S_W, D3, N, NIA), turn((deeper(D3 - .5) - deeper(D3 + 2.0)) ^ rect(0, 200, 71, 74), NIA), stringers(60.2, 80, 8, 3.0), ribA]); SS_ = union([shell(S_W, S_G2 - WIDE, D3, N, NIA), stringers(2.0, 11.0, 8, 3.0)])
    slots = [rotz(put_plane(rect(82.2, 95, 45, 62), 2.2), 45 * k) for k in range(8)]                                    # the upper shell slides down past the deck ring: its ribs and sensor bosses need notches there
    for z, az, w in ((44.0, 270, "inner wall, front"), (44.0, 135, "inner wall, back"), (39.0, 0, "inner wall above the throat shoulder")):
        rr = np.max([p[0] for p in ((R3 ^ POS) ^ rect(0, 200, z - .01, z + .01)).to_polygons()[0]]); p = np.array(polar(rr - .3, az, z)); d = -radial(az); BOSSES.append(dict(pos=p, dir=d, what="temperature", of=w, owner="pl_shell_wall")); SA = SA + boss_add(p, d, root=2.4)
        slots.append(rotz(box(20, 17, 30, 0, (88.6, 0, 58)), az))
    SA = one(cut(SA ^ I2, [boss_cut(b["pos"], b["dir"]) for b in BOSSES if b["owner"] == "pl_shell_wall"] + [FL])); SS_ = one(cut(SS_ ^ I2, [GAL2]))
    zw = float(P(S_W, 0)[1]); ri = float(P(S_W, D3)[0]); bead_in = turn(CS([(ri + .5, zw - 1.6), (ri - .45, zw - 1.0), (ri - .85, zw), (ri - .45, zw + 1.0), (ri + .5, zw + 1.6)]), NIA) - (SA + SS_)
    SB = one(cut(shell(S_G2 + WIDE, S_G1 - WIDE, D3, NB, NIB), [GAL1, GAL2])); SC = one(cut(shell(S_G1 + WIDE, S_TIPB, D3, NT, NIT), [GAL1]))
    add("shell_wall", "Inner wall backing shell", "Carries the chamber pressure that the soft copper cannot carry by itself.", N625, SA, E_SH[0], ["liner_wall", "top_flange", "shell_shoulder"])
    add("shell_shoulder", "Throat shoulder backing shell", "Carries the gas pressure on the throat shoulder down into the plug.", N625, SS_, E_SH[0] + np.array([0, 0, -14]), ["liner_shoulder", "shell_wall", "gallery_upper"])
    add("shell_weld", "Shell seam weld", "Joins the two backing shells at the widest place.", N625, one(bead_in), E_SH[0] + np.array([0, 0, -7]), ["shell_wall", "shell_shoulder"], lambda x: np.full(len(x), .3))
    add("shell_plug", "Plug backing shell, middle", "Closes the cooling channels and stiffens the plug skin.", N625, SB, E_SH[1], ["liner_plug", "gallery_upper", "gallery_lower"])
    add("shell_tip", "Plug backing shell, lower cone", "Closes the lowest cooling channels and carries the tip.", N625, SC, E_SH[2], ["liner_tip", "gallery_lower", "tip_body"])
    # ============================================================== inner frame
    (RC, RCi), NC = COL_R, 48; zc0, zc1 = -146.0 + 0.0, 71.0
    column = rev([(RCi, -139.5), (12.2, -142.5), (12.2, -150.5), (15.2, -150.5), (15.8, -128), (RC, -116), (RC, zc1), (RCi, zc1)], NC) - cyl(RCi, -139.5, 200, n=NC)
    dia = CS([(0, -8.8), (4.2, -.9), (4.2, .9), (0, 8.8), (-4.2, .9), (-4.2, -.9)])
    win = []; frz = [57.0, 24.0, -2.0, -46.0, -72.0, -92.6, -118.0]
    for i, z in enumerate(np.arange(-106, 50, 15.5)):
        if any(f - 9 < z < f + 9 for f in ()) : continue
        for k in range(6): win.append(rotz(dia.extrude(12).rotate((90, 0, 0)).rotate((0, 0, 90)).translate((9, 0, z)), (k + .5 * (i % 2)) * 60))
    COLM = one(cut(column, win))
    # frames
    ROD = 24.2; RODA = [45, 135, 225, 315]
    def frame(z, t, hub, rings, rim=2.6, rimh=7.0, lip=True, rods=True, n=NIA):
        """Ring frame: hub on the column, flat web with lipped holes, stiff rim on the shell."""
        cs = rect(RC, 200, z, z + t) + rect(RC, 19.6, z - (hub - t) / 2, z + (hub + t) / 2); cs = cs ^ R3; cs = cs + (((R3 - deeper(D3 + rim)) ^ rect(0, 200, z + t / 2 - rimh / 2, z + t / 2 + rimh / 2))); m = turn(cs, n); add_, cut_ = [], []
        for (r, rad, cnt, st, *nolip) in rings:
            for k in range(cnt):
                p = polar(r, st + k * 360 / cnt, 0)
                if lip and not nolip: add_.append(cyl(rad + 1.3, z + t - .1, z + t + 1.4, n=24 if rad > 6 else 10).translate(tuple(p)))
                cut_.append(cyl(rad, z - 9, z + t + 9, n=28 if rad > 6 else 16).translate(tuple(p)))
        if rods:
            for a in RODA: add_.append(cyl(4.4, z - 1.2, z + t + 1.2, n=12).translate(tuple(polar(ROD, a)))); cut_.append(cyl(2.0, z - 20, z + t + 20, n=24).translate(tuple(polar(ROD, a))))
        return cut(union([m] + add_) ^ turn(R3, n), cut_ + [cyl(RC, -300, 300, n=NC)])
    FR = {}
    FR["deck"] = frame(55.0, 3.0, 12, [(55, 13.0, 8, 0), (74, 4.4, 8, 22.5 - 11, 0)]); FR["upper"] = frame(24.0, 2.6, 10, [(55, 14.0, 8, 0)])
    fs = frame(-4.0, 3.0, 11, [(43, 9.5, 8, 0)], rim=.5, rimh=3.0, rods=True); FR["shoulder"] = fs
    FR["mid"] = frame(-46.0, 2.6, 9, [(33.5, 5.2, 8, 0)], rim=2.2, rimh=6, n=NIB); FR["lower"] = frame(-67.0, 2.6, 9, [(30.5, 3.2, 8, 0)], rim=1.6, rimh=5, n=NIB)
    FR["gallery"] = frame(-87.2, 3.0, 9, [], rim=1.4, rimh=3, n=NIB); FR["tip"] = frame(-119.0, 2.4, 8, [], rim=1.2, rimh=4, rods=False, n=NIT)
    solid_f = {}
    names = dict(deck=("Upper frame ring", "Ties the top of the wall shell to the centre column."), upper=("Throat frame ring", "Stops the wall shell from being squeezed oval just above the throat."), shoulder=("Shoulder frame ring", "Stiffens the shoulder where gas pressure presses hardest."),
                 mid=("Plug frame ring", "Keeps the plug skin round."), lower=("Lower plug frame ring", "Keeps the lower half of the plug round."), gallery=("Anchor frame ring", "Takes the pull of the four tie rods at the bottom."), tip=("Tip frame ring", "Centres the column in the narrow end of the plug."))
    b16 = [(58.0, a) for a in np.arange(16) * 22.5 + 11.25]
    for k, m in FR.items():
        m = cut(m, ([GAL1, GAL2, TB] if k in ('shoulder', 'gallery', 'tip') else [put(cyl(9.2, -4, 54, n=32), b['pos'], b['dir']) for b in []] if k == 'upper' else slots if k == 'deck' else []) + ([cyl(1.65, -20, 10, n=12).translate(tuple(polar(r, a))) for r, a in b16] if k == "shoulder" else [])); m = one(m); solid_f[k] = m
    GAL2 = one(cut(GAL2, [cyl(1.65, -20, 10, n=12).translate(tuple(polar(r, a))) for r, a in b16]))
    add("gallery_upper", "Upper transfer gallery", "Takes methane from 65 plug channels and shares it among 130 wall channels.", N718, GAL2, (0, 0, -315), ["liner_shoulder", "liner_plug", "shell_shoulder", "shell_plug", "frame_shoulder"])
    add("gallery_lower", "Lower transfer gallery", "Takes methane from 32 tip channels and shares it among 65 plug channels.", N718, one(GAL1), (0, 0, -345), ["liner_plug", "liner_tip", "shell_plug", "shell_tip"])
    tch = dict(deck=["shell_wall"], upper=["shell_wall"], shoulder=["gallery_upper"], mid=["shell_plug"], lower=["shell_plug"], gallery=["shell_plug"], tip=["shell_tip"])
    for i, (k, m) in enumerate(solid_f.items()): add("frame_" + k, names[k][0], names[k][1], TI, m, E_SK, ["column"] + tch[k])
    allf = union(list(solid_f.values()))
    for i, (r, a) in enumerate(b16):
        add(f"frame_bolt{i+1:02d}", f"Shoulder frame bolt {i+1}", "Fastens the shoulder frame to the upper transfer gallery.", BOLT, inst("bolt3f", lambda: bolt(3.0, 11.2, "twelve"), place_matrix(polar(r, a, -1.0), (0, 0, 1), i * 13)), np.add(E_SK, (0, 0, 26)), ["frame_shoulder"])
        add(f"frame_nut{i+1:02d}", f"Shoulder frame nut {i+1}", "Holds the shoulder frame bolt from below.", BOLT, inst("nut3", lambda: nut(3.0), place_matrix(polar(r, a, -9.0), (0, 0, 1), i * 17)), (0, 0, -340), [f"frame_bolt{i+1:02d}", "gallery_upper"])
    # column, nut, rods
    add("column", "Centre column", "Lattice tube that ties the tip of the plug to the top so gas pressure cannot stretch the shell.", N718, one(cut(COLM, [TB])), E_SK, ["frame_deck", "column_nut"])
    cn = union([ccyl(20.3, 62.5, 69.0, .8)]) - cyl(RC, 0, 100, n=NC); cn = cut(cn, [rotz(box(4, 4.4, 20, 0, (20.3, 0, 64)), a) for a in range(0, 360, 45)])
    add("column_nut", "Column nut", "Screws down on the column to hold the frame rings together.", N718, one(cn), np.add(E_SK, (0, 0, 40)), ["column", "frame_deck"])
    for i, a in enumerate(RODA):
        q = polar(ROD, a); zr0, zr1 = -88.4, 59.2
        add(f"rod{i+1}", f"Tie rod {i+1}", "Holds the ring frames at their spacing and in tension.", "Nickel-copper alloy K-500", ccyl(2.0, zr0 - 5.4, zr1 + 5.4, .4).translate(tuple(q)), E_SK, ["frame_deck", "frame_gallery"])
        add(f"rod_nut_top{i+1}", f"Tie rod {i+1} upper nut", "Tightens the tie rod.", BOLT, inst("nut4", lambda: nut(4.0), place_matrix(q + [0, 0, zr1], (0, 0, -1), 20 * i)), np.add(E_SK, (0, 0, 30)), [f"rod{i+1}", "frame_deck"])
        add(f"rod_nut_low{i+1}", f"Tie rod {i+1} lower nut", "Anchors the lower end of the tie rod.", BOLT, inst("nut4", lambda: nut(4.0), place_matrix(q + [0, 0, zr0], (0, 0, 1), 20 * i)), np.add(E_SK, (0, 0, -30)), [f"rod{i+1}", "frame_gallery"])
    # webs between the frames
    def web(z0, z1, r0, style, t=2.0):
        o = (deeper(D3 - .8) ^ rect(r0, 200, z0, z1)); inner = (R3 ^ rect(r0, 200, z0, z1)).offset(-3.2, JoinType.Miter)
        if style[0] == "truss":
            bars = CrossSection()
            for (a, b) in style[1]: a, b = np.array(a, float), np.array(b, float); u = (b - a) / np.hypot(*(b - a)); v = np.array([-u[1], u[0]]) * style[2] / 2; bars += CS([a - u * 3 - v, b + u * 3 - v, b + u * 3 + v, a - u * 3 + v])
            h = (inner - bars).offset(-1.4, JoinType.Round, 2, 24).offset(1.4, JoinType.Round, 2, 24); m = put_plane(o - h, t)
        else:
            h = CrossSection(); lip = CrossSection()
            for r, z, q in style[1]: h += CrossSection.circle(q, 24).translate((r, z)); lip += CrossSection.circle(q + 1.4, 24).translate((r, z))
            m = (put_plane(o, t) + put_plane(lip ^ R3 ^ rect(r0, 200, z0, z1), t + 2.2)) - put_plane(h, 20)
        return m
    W = {}
    W["wall"] = (web(26, 56, 19, ("truss", [((22, 52), (40, 28)), ((40, 28), (56, 54)), ((56, 54), (72, 28)), ((72, 28), (86, 54))], 2.6)), "Upper web", "Braces the wall shell against the centre column.", ["frame_deck", "frame_upper"])
    W["shoulder"] = (web(-2, 25, 28.8, ("truss", [((30, 0), (44, 24)), ((44, 24), (58, 0)), ((58, 0), (72, 24)), ((72, 24), (86, 6))], 2.8), 2.4), "Shoulder web", "Carries the load of the throat shoulder into the frame.", ["frame_upper", "frame_shoulder"])
    W["plug"] = (web(-44, -3, 19, ("holes", [(27, -12, 4.6), (39.5, -14.5, 6.6), (28.5, -26, 5.8), (42, -29.5, 4.8), (27.5, -38.6, 3.6), (36.6, -39, 3.0), (49.6, -20.5, 2.6)])), "Plug web", "Stiffens the plug skin between two frame rings.", ["frame_shoulder", "frame_mid"])
    W["lower"] = (web(-66, -45, 19, ("holes", [(26, -51.4, 4.0), (35.8, -51.8, 3.0), (24.6, -60.4, 2.8), (32, -60.0, 2.6)])), "Lower plug web", "Stiffens the lower plug between two frame rings.", ["frame_mid", "frame_lower"])
    W["cone"] = (web(-85, -66, 17, ("holes", [(23.4, -72, 2.8), (24.2, -79.6, 2.6), (30.6, -73.2, 2.2)]), 1.6), "Cone web", "Stiffens the narrow part of the plug.", ["frame_lower", "frame_gallery"])
    blockers = [SA, SS_, bead_in, SB, SC, GAL1, GAL2, COLM + cyl(RC, -110, 70, n=NC), allf]
    for k, (m, nm, fn, tc) in W.items():
        near = rotz(m, 22.5); up_, dn = (solid_f[q[6:]] for q in tc); near = near ^ cyl(54.1, -300, 300, n=N) if k == "plug" else near                             # the plug webs must pass the rim of the upper gallery
        near = cut(near, blockers + [up_.translate((0, 0, t)) for t in (.4, .8, 1.3, 2.0, 3.0)] + [dn.translate((0, 0, -t)) for t in (.4, .8, 1.3, 2.0, 3.0)]); base_ = one(near)
        for i in range(8): add(f"web_{k}{i+1}", f"{nm} {i+1}", fn, TI, inst("web_" + k, lambda: base_, place_matrix((0, 0, 0), (0, 0, 1), 45 * i)), np.add(E_SK, 34 * radial(22.5 + 45 * i)), tc)
    a0, a1 = np.array([41.0, 0, 58.0]), np.array([66.5, 0, 84.4]); u = unit(a1 - a0)
    st = union([box(11, 9, 2.4, .5, (41, 0, 59.2)), box(8, 8, 2.0, .5, (66.5, 0, 83.4)), sweep(np.array([a0 + u * t for t in (1.6, 6, 10, 18.4, 26.8, 31, 35)]), [2.6, 2.6, 2.0, 2.0, 2.0, 2.6, 2.6], n=16)]); st = st.trim_by_plane((0, 0, 1), 58.0).trim_by_plane((0, 0, -1), -84.4)
    for i in range(8): add(f"strut{i+1}", f"Collector strut {i+1}", "Props the collector ring from the inner frame so the riser pipes do not shake it.", TI, inst("strut", lambda: st, place_matrix((0, 0, 0), (0, 0, 1), 22.5 + 45 * i)), np.add(E_SK, (0, 0, 70)), ["frame_deck", "collector"])
    # column guides on the shield tube
    for i, z in enumerate(zf[1:-1]): add(f"guide{i+1}", f"Column guide ring {i+1}", "Centres the cold pipe in the column and lets it slide as it shrinks.", "Carbon graphite", inst("guide", lambda: ring(13.5, RCi, -2.0, 2.0), place_matrix((0, 0, z))), np.add((0, 0, -90), (0, 0, 0)), ["column", f"foil_band{i+1}"])
    # ============================================================== port support
    zp = 153.6; hubx = ccyl(16.0, zp, zp + 5, .5); lobe = ccyl(18.6, zp, zp + 5, .5).translate((hx, hy, 0)); rimr = turn(rect(63.2, 71.2, zp, zp + 5), 72)
    arms = [rotz(box(56, 7, 5, .5, (37, 0, zp + 2.5)), a) for a in LEG] + [rotz(box(48, 2.4, 9, 0, (35, 0, zp - .6)), a) for a in LEG]
    SP = union([hubx, lobe, rimr] + arms); lh = [cyl(1.65, 100, 170, n=20).translate(tuple(polar(67.4, a))) for a in LEG]
    SP = cut(SP, [cyl(9.6, 153.6, 158.6), cyl(11.7, 100, 153.6), cyl(13.0, 100, 200).translate((hx, hy, 0)), HEAD] + [union([HEAD.translate((0, 0, -t)) for t in (.7, 1.5, 2.5, 4, 6)] + [hubs[k].translate((0, 0, -t)) for k in (2, 5) for t in (.3, 1.1, 2, 3.2, 5)])] + [solids_run[k].translate((0, 0, -t)) for k in (2, 5) for t in (3, 6)] + lh + solids_run + [put(cyl(7.2, -1.5, 1.5, n=20), p1, t1) for p0, t0, p1, t1 in beads]); SP = one(SP)
    add("spider", "Port support spider", "Holds the two pipe ports steady while the feed lines push and pull on them.", TI, SP, (0, 0, 50), ["feed_upper", "head", "leg1"])
    lz0, lz1 = 103.0, zp
    leg = union([ccyl(4.6, lz0, lz0 + 3.4, .4), ccyl(4.6, lz1 - 3.4, lz1, .4), box(3.0, 7.0, lz1 - lz0 - 2, .4, (0, 0, (lz0 + lz1) / 2)), box(5.6, 1.8, lz1 - lz0 - 2, .3, (0, 0, (lz0 + lz1) / 2))])
    leg = cut(leg, [cyl(1.5, lz0 - 1, lz0 + 6, n=20), cyl(1.5, lz1 - 7, lz1 + 1, n=20)] )
    for i, a in enumerate(LEG):
        add(f"leg{i+1}", f"Port support leg {i+1}", "Stands on the collector ring and carries the port support.", TI, inst("leg", lambda: leg, place_matrix(polar(67.4, a), (0, 0, 1), a)), np.add((0, 0, 20), 30 * radial(a)), ["collector", "spider"])
        add(f"leg_stud{i+1}", f"Port support stud {i+1}", "Pins the leg to the collector ring.", BOLT, inst("stud3", lambda: ccyl(1.5, 99.4, lz0 + 6, .2), place_matrix(polar(67.4, a))), (0, 0, 0), [f"leg{i+1}", "collector"])
        add(f"leg_bolt{i+1}", f"Port support bolt {i+1}", "Fastens the support spider to its leg.", BOLT, inst("bolt3l", lambda: bolt(3.0, 11.5, "twelve"), place_matrix(polar(67.4, a, zp + 5), (0, 0, 1), i * 19)), (0, 0, 95), [f"leg{i+1}", "spider"])
    m2, m1 = (S_G2 + S_G1) / 2, S_G2 / 2
    PROBES["fuel"].update({"tip distributor": (8.0, 0.4, -164.5), "plug channel, middle": slot_mid(m2, 65, sw2, S_G2), "inner wall channel, middle": slot_mid(m1, 130, sw1, 0), "plug collector ring": tuple(polar(66, 15, 92))})
    return B
def bellow(ri, z0, conv, pitch, h, t, n, za, zb):
    """Folded pipe piece with a plain collar at each end (za, zb), one turned body."""
    a = 0.30 * pitch; b = 0.16 * pitch; w = ri + 1.6; e = z0 + conv * pitch; I, O = [(ri, za)], [(w, za), (w, z0 - .4)]                # a, b: half widths of the flats at root and crest
    for k in range(conv):
        c = z0 + (k + .5) * pitch; I += [(ri, c - pitch / 2 + a), (ri + h, c - b), (ri + h, c + b), (ri, c + pitch / 2 - a)]; O += [(ri + t, c - pitch / 2 + b), (ri + h + t, c - a), (ri + h + t, c + a), (ri + t, c + pitch / 2 - b)]
    return rev(I + [(ri, zb), (w, zb), (w, e + .4)] + O[::-1], n)
def put_plane(cs, t):
    """2D outline in (r, z) made into a plate of thickness t standing in the plane of azimuth 0."""
    return cs.extrude(t).translate((0, 0, -t / 2)).rotate((90, 0, 0))
def slot_mid(s, n, sw, s0):
    st = [x for x in STN if s0 - 1e-6 <= x <= s + 1e-6]; ph = 0.0
    for a, b in zip(st[:-1], st[1:]): ph += (b - a) * math.tan(math.radians(sw(a))) / (0.5 * (P(a, D2)[0] + P(b, D2)[0]))
    q = P(st[-1], (D1 + D2) / 2); return (q[0] * math.cos(ph), q[0] * math.sin(ph), q[1])
