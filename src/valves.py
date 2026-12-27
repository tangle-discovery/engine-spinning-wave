"""Valves group. Three valves, three mechanisms:
  vo_ main oxygen valve      sector ball turned by an electric motor through planet gears and a worm (motor stands upright in front)
  vf_ main methane valve     poppet pushed open by gas on a piston, closed by two nested springs (cylinder points at the viewer), solenoid pilot
  vb_ turbine bypass valve   shaped plug lifted by a stepper motor and a screw
Each valve is drawn in its own frame (origin on the flow axis, +Z up) and moved into place at the end."""
import math, random, numpy as np
from manifold3d import Manifold, CrossSection, Mesh, JoinType
from common import *
import layout as L
from common import cyl as fine_cyl

G = "Valves"
# Leaner circles than common.py: small hardware, budget of 140 000 triangles. A chord stays within 0.08 mm of the true circle.
def nseg(r): return 44 if r > 18 else 36 if r > 10.4 else 28 if r > 6.9 else 20 if r > 3.6 else 14 if r > 1.3 else 10
def rev(poly, n=None):
    loops = [poly] if np.ndim(poly[0][0]) == 0 else poly; r = max(np.max(np.asarray(l, float)[:, 0]) for l in loops); return Manifold.revolve(CrossSection.even_odd([np.asarray(l, float) for l in loops]), int(n or nseg(r)))
def cyl(r, z0, z1, r2=None, n=None): return Manifold.cylinder(z1 - z0, r, r if r2 is None else r2, int(n or nseg(max(r, r2 or 0)))).translate((0, 0, z0))
def ring(ri, ro, z0, z1): return cyl(ro, z0, z1) - cyl(ri, z0 - 1, z1 + 1)
def ccyl(r, z0, z1, c=0.4): return rev([(0, z0), (r - c, z0), (r, z0 + c), (r, z1 - c), (r - c, z1), (0, z1)])
A286, N718, N625, K500 = "Alloy steel A286, bolts", "Nickel alloy 718, machined", "Nickel alloy 625, printed", "Nickel-copper alloy K-500"
SS, SST, BRG, CARB, PTFE = "Stainless steel 304L", "Stainless steel 321, tube", "Bearing steel 440C", "Carbon graphite", "Glass-filled PTFE"
BLK, CLR, CAST, SIL = "Aluminium 6061, black anodised", "Aluminium 7075, clear anodised", "Aluminium casting A357", "Silver-plated nickel alloy"
MAG, CU, PCB, TI = "Magnet steel", "Copper wire", "Epoxy circuit board", "Titanium 6Al-4V"
FRONT = place_matrix((0, 0, 0), (0, -1, 0), up=(1, 0, 0))           # local (a, b, s) -> x=a, z=b, s = distance towards the viewer
def F(m): return m.transform(FRONT[:3])
def at(x=0, y=0, z=0): M = np.eye(4); M[:3, 3] = (x, y, z); return M
def rz(deg): a = math.radians(deg); M = np.eye(4); M[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]; return M

class Bag:
    """Collects parts drawn in a local frame and moves them to the engine frame. base = explode shift of the whole valve."""
    def __init__(s, prefix, org, base): s.p, s.W, s.base, s.P, s.rng = prefix, at(*org), np.asarray(base, float), [], random.Random(prefix)
    def add(s, id, name, fn, mat, solid, ex=(0, 0, 0), touches=(), heat=None, tol=0.02):
        """solid: a Manifold in the local frame, or (key, make, M) for a repeated shape."""
        so = inst(solid[0], solid[1], s.W @ solid[2]) if isinstance(solid, tuple) else solid.transform(s.W[:3])
        if not isinstance(solid, tuple): so = one(so.simplify(tol))
        s.P.append(Part(s.p + id, name, G, fn, mat, so, tuple(s.base + np.asarray(ex, float)), [s.p + t for t in touches], heat))
    def screws(s, id, name, fn, d, grip, head, poss, dir, ex, touches=(), wire=False, mat=A286, spins=None):
        """Row of screws; heads turned to odd angles, as in real hardware."""
        for i, q in enumerate(poss):
            sp = spins[i] if spins else s.rng.uniform(0, 60)
            s.add(f"{id}{i+1}", f"{name} {i+1}", fn, mat, (f"scr{d}_{grip}_{head}_{wire}", lambda: bolt(d, grip, head, wire), place_matrix(q, dir, sp)), ex, touches)

# ------------------------------------------------------------------ soft printed bodies: distance functions melted together
def d_cap(a, b, ra, rb=None):
    """Tapered bar with round ends."""
    ax, ay, az = map(float, a); ux, uy, uz = (float(q - p) for p, q in zip(a, b)); LL = ux * ux + uy * uy + uz * uz or 1e-9; dr = (rb if rb is not None else ra) - ra; sq = math.sqrt
    def f(x, y, z):
        px, py, pz = x - ax, y - ay, z - az; t = (px * ux + py * uy + pz * uz) / LL; t = 0.0 if t < 0 else 1.0 if t > 1 else t
        px -= ux * t; py -= uy * t; pz -= uz * t; return sq(px * px + py * py + pz * pz) - ra - dr * t
    return f
def d_cyl(a, b, r, rnd=1.0):
    """Round bar with flat ends and rounded rims."""
    ax, ay, az = map(float, a); d = np.subtract(b, a).astype(float); H = float(np.linalg.norm(d)); ux, uy, uz = map(float, d / H); h = H / 2; sq = math.sqrt
    def f(x, y, z):
        px, py, pz = x - ax, y - ay, z - az; t = px * ux + py * uy + pz * uz; q = sq(max(px * px + py * py + pz * pz - t * t, 0)) - r + rnd; w = abs(t - h) - h + rnd
        return min(max(q, w), 0.0) + sq(max(q, 0) ** 2 + max(w, 0) ** 2) - rnd
    return f
def d_box(c, half, rnd=1.0, M=None):
    cx, cy, cz = map(float, c); hx, hy, hz = (float(h) - rnd for h in half); sq = math.sqrt; R = None if M is None else [tuple(map(float, M[:, k])) for k in range(3)]
    def f(x, y, z):
        x -= cx; y -= cy; z -= cz
        if R: x, y, z = (x * r[0] + y * r[1] + z * r[2] for r in R)
        x, y, z = abs(x) - hx, abs(y) - hy, abs(z) - hz; return min(max(x, y, z), 0.0) + sq(max(x, 0) ** 2 + max(y, 0) ** 2 + max(z, 0) ** 2) - rnd
    return f
def melt(prims, bounds, edge=1.7, faces=2000):
    """prims: list of (distance function, blend width). Gives one soft solid."""
    P = [(f, max(k, 1e-6)) for f, k in prims]
    def g(x, y, z):
        d = 1e3
        for f, k in P:
            e = f(x, y, z); h = k - abs(d - e); d = min(d, e) - (h * h / (4 * k) if h > 0 else 0)
        return -d
    m = one(Manifold.level_set(g, bounds, edge).simplify(0.01)); return thin_out(m, faces)
def thin_out(m, faces):
    """Fewer triangles where the skin is nearly flat. Falls back to the original if the result is not a sound solid."""
    import fast_simplification as fs
    q = m.to_mesh(); v = np.asarray(q.vert_properties)[:, :3].astype(np.float32); f = np.asarray(q.tri_verts).astype(np.int32)
    if len(f) <= faces: return m
    for w, a in ((1, 5), (1, 8), (1.25, 5), (1.25, 8), (1.6, 5), (2, 5)):
        if w * faces >= len(f): break
        V, T = fs.simplify(v, f, 1 - w * faces / len(f), agg=a); n = Manifold(Mesh(V.astype(np.float32), T.astype(np.uint32)))
        if str(n.status()) == "No error" and len(n.decompose()) == 1 and abs(n.volume() / m.volume() - 1) < 0.004: return n
    print("  thin_out: kept the fine mesh"); return m.simplify(0.06)

# ------------------------------------------------------------------ machine elements
def helix(r, z0, z1, turns, closed=1.0, n=22, start=0.0):
    """Centre line of a wound spring whose end coils lie flat (closed turns at each end)."""
    N = int(turns * n); t = np.linspace(0, turns, N + 1); w = np.clip(np.minimum(t, turns - t) / closed, 0, 1); w = 0.10 + 0.90 * w * w * (3 - 2 * w); z = np.r_[0, np.cumsum((w[1:] + w[:-1]) / 2)]
    a = 2 * np.pi * t + start; return np.c_[r * np.cos(a), r * np.sin(a), z0 + (z1 - z0) * z / z[-1]]
def spring(r, wire, z0, z1, turns, hand=1, n=22, seg=10):
    """Coil spring between two plates, ends ground flat so it really sits."""
    m = sweep(helix(r, z0 + wire * 0.36, z1 - wire * 0.36, turns, n=n), wire / 2, seg); m = m ^ cyl(r + wire, z0, z1); return one(m if hand > 0 else m.mirror((1, 0, 0)))
def gear_outline(m, z, back=0.06, add=1.0, ded=1.2, pa=20.0, inner=False, k=5):
    """Involute tooth outline; tooth 1 is centred on the X axis. inner=True gives the outline of the HOLE of a ring gear."""
    rp = m * z / 2; rb = rp * math.cos(math.radians(pa)); inv = lambda a: math.tan(a) - a; ra = rp + m * (ded if inner else add); rf = rp - m * (add if inner else ded)
    s0 = (math.pi / 2 + (back if inner else -back)) / z; r = np.linspace(max(rf, rb * 1.0005), ra, k); th = [s0 + inv(math.radians(pa)) - inv(math.acos(min(1, rb / q))) for q in r]
    tip = max(th[-1], 0.004); half = [(rf, min(th[0] * 1.12, math.pi / z * 0.93))] + list(zip(r[:-1], th[:-1])) + [(ra, tip)]
    P = []
    for i in range(z):
        c = 2 * math.pi * i / z; P += [(q * math.cos(c - t), q * math.sin(c - t)) for q, t in half] + [(q * math.cos(c + t), q * math.sin(c + t)) for q, t in half[::-1]]
    return np.array(P)
def screw_outline(r0, r1, starts=1, crest=0.28, root=0.28, n=36):
    """Cross section of a trapezoid thread, to be twisted upwards."""
    t = np.linspace(0, 1, n, endpoint=False); u = np.abs(((t * starts) % 1) - 0.5) * 2; w = np.clip((u - root) / (1 - root - crest), 0, 1); r = r0 + (r1 - r0) * w; a = 2 * np.pi * t; return np.c_[r * np.cos(a), r * np.sin(a)]
def thread(r0, r1, lead, z0, z1, starts=1, n=48, per=20, hand=1, phase=0.0):
    H = z1 - z0; tw = 360.0 * H / lead * hand; m = CrossSection.non_zero([screw_outline(r0, r1, starts, n=n)]).extrude(H, max(2, int(H / lead * per)), tw); return m.rotate((0, 0, phase)).translate((0, 0, z0))
def ball_bearing(ri, ro, w, nb):
    """Three closed bodies: inner ring, outer ring, balls held by their cage. z from 0 to w."""
    rm = (ri + ro) / 2; rb = min((ro - ri) * 0.31, w * 0.40); g = rb + 0.03; h = w / 2; t = [math.radians(x) for x in np.linspace(-50, 50, 4)]; c = 0.3
    inner = [(ri, 0), (rm - g * math.cos(t[0]), 0)] + [(rm - g * math.cos(a), h + g * math.sin(a)) for a in t] + [(rm - g * math.cos(t[0]), w), (ri, w)]
    outer = [(ro, 0), (rm + g * math.cos(t[0]), 0)] + [(rm + g * math.cos(a), h + g * math.sin(a)) for a in t] + [(rm + g * math.cos(t[0]), w), (ro, w)]
    I = rev(inner, nseg(ri) if ri > 3 else 40) if nseg(ri) == nseg(rm) else rev(inner, nseg(rm)) - cyl(ri, -1, w + 1); O = rev(outer, nseg(ro)); q = rb * 0.42
    B = union([Manifold.sphere(rb, 10).translate((rm, 0, h)).rotate((0, 0, 360 * i / nb)) for i in range(nb)] + [ring(rm - q, rm + q, h - rb * 0.55, h + rb * 0.55)]); return I, O, B
def add_bearing(bag, id, name, ri, ro, w, nb, M, ex, cage_ex=None, inner_t=(), outer_t=()):
    k = f"brg{ri}_{ro}_{w}_{nb}"; ex = np.asarray(ex, float)
    for i, (sfx, nm, fn, mat, t) in enumerate((("in", "inner ring", "Turns with the shaft and gives the balls a hard track.", BRG, inner_t), ("out", "outer ring", "Sits in the housing and carries the load of the balls.", BRG, outer_t), ("balls", "balls and cage", "Roll between the two rings so the shaft turns freely.", BRG, ()))):
        bag.add(f"{id}_{sfx}", f"{name} {nm}", fn, mat, (k + sfx, lambda i=i: ball_bearing(ri, ro, w, nb)[i], M), ex * (1 + 0.12 * i), t)
def snap_ring(r, w, t, inside=True):
    """Spring clip: open ring with two eyed ends. inside=True sits in a bore of radius r, else round a shaft of radius r."""
    a, b = (r - w, r) if inside else (r, r + w); m = ring(a, b, 0, t) if inside else cyl(b, 0, t, n=nseg(b)) - cyl(a, -1, t + 1)
    s = -1 if inside else 1; ear = (a if inside else b) + s * w * 0.35; m = m - box(b * 0.62, b * 3, t * 4, 0, (0, 0, 0)).translate((0, -b * 1.5, 0)); d = math.degrees(math.asin(min(0.9, b * 0.31 / (ear if ear > 0 else 1)))) + 5
    e = [cyl(w * 0.75, 0, t, n=18).translate(tuple(polar(ear, -90 + q * d))) for q in (1, -1)]; m = union([m] + e) - union([cyl(w * 0.32, -1, t + 1, n=12).translate(tuple(polar(ear, -90 + q * d))) for q in (1, -1)])
    return one(m ^ (cyl(r, -1, t + 1) if inside else cyl(b + 3 * w, -1, t + 1) - cyl(r, -2, t + 2)))
def folds(ri, conv, pitch, height, t):
    """Small bellows with few points per fold."""
    z = np.linspace(0, conv * pitch, conv * 4 + 1); r = ri + height * (0.5 - 0.5 * np.cos(z / pitch * 2 * np.pi)) ** 0.7; return rev(list(zip(r, z)) + list(zip(r + t, z))[::-1])
def lip_seal(ri, ro, h):
    """Soft U-shaped seal ring; the open side is at z=0 and takes a small spring ring."""
    w = ro - ri; return rev([(ri, 0.0), (ri + w * 0.26, 0), (ri + w * 0.30, h * 0.62), (ro - w * 0.30, h * 0.62), (ro - w * 0.26, 0), (ro, 0), (ro, h - 0.2), (ro - 0.2, h), (ri + 0.2, h), (ri, h - 0.2)], nseg(ro)) if nseg(ri) == nseg(ro) else rev([(ri * 0.5, 0.0), (ri + w * 0.26, 0), (ri + w * 0.30, h * 0.62), (ro - w * 0.30, h * 0.62), (ro - w * 0.26, 0), (ro, 0), (ro, h - 0.2), (ro - 0.2, h), (ri * 0.5, h)], nseg(ro)) - cyl(ri, -1, h + 1)
def seal_spring(ri, ro, h, n=20):
    """The coiled wire ring that presses the lips of a soft seal apart: beads touching in a ring."""
    w = ro - ri; rm = (ri + ro) / 2; zb = h * 0.62; k = n * 2; t = np.arange(k) * 2 * np.pi / k; rr = w * 0.198 * (0.90 + 0.10 * np.cos(np.arange(k) * np.pi)); C = np.c_[rm * np.cos(t), rm * np.sin(t), np.full(k, zb - w * 0.198)]
    return sweep(C, rr, 6, closed=True)
def coil(wt, ht, wire, depth, n=8):
    """Wound coil round a tooth: inner opening wt x ht, thickness wire layers seen as ridges, built along +Z for depth."""
    P = rounded([(-wt / 2 - .6, -ht / 2 - .6), (wt / 2 + .6, -ht / 2 - .6), (wt / 2 + .6, ht / 2 + .6), (-wt / 2 - .6, ht / 2 + .6)], 0.55); hole = box(wt, ht, depth * 3); L_ = []; th = wire; d = depth / n
    for i in range(n): c = P.offset(th - 0.6 - 0.02, JoinType.Round, 2.0, 8); L_ += [c.offset(-d * 0.22, JoinType.Round, 2.0, 8).extrude(d * 0.24).translate((0, 0, i * d)), c.extrude(d * 0.56).translate((0, 0, i * d + d * 0.22)), c.offset(-d * 0.22, JoinType.Round, 2.0, 8).extrude(d * 0.24).translate((0, 0, i * d + d * 0.76))]
    return one(union(L_).simplify(0.01) - hole)
def knurl(r, z0, z1, n=36, d=0.45): return prism(np.array([(q * math.cos(a), q * math.sin(a)) for i in range(n) for a, q in ((2 * math.pi * i / n, r), (2 * math.pi * (i + .5) / n, r - d))]), z0, z1) ^ rev([(0, z0), (r - .5, z0), (r, z0 + .5), (r, z1 - .5), (r - .5, z1), (0, z1)], 20)
def connector(r, h, sq, t=2.2):
    """Round plug socket on a square foot. Returns shell and insulator with its pins. Foot on z=0. r = shell radius."""
    a = sq / 2; foot = rounded([(-a, -a), (a, -a), (a, a), (-a, a)], 1.6).extrude(t); sh = union([foot, rev([(0, 0), (r + 1.0, 0), (r + 1.0, t + 1.2), (r, t + 2.0), (r, h - 0.5), (r - 0.5, h), (0, h)], nseg(r)), knurl(r + 1.1, t + 2.2, t + 5.0, 16)] + [box(1.4, 1.4, 1.6, 0, tuple(polar(r + 0.35, x, h - 3))) for x in (30, 150, 270)])
    ri = r - 1.3; sh = cut(sh, [cyl(ri, -1, h + 1)] + [cyl(0.84, -1, t + 1, n=16).translate((x * (a - 1.8), y * (a - 1.8), 0)) for x in (1, -1) for y in (1, -1)])
    pins = [(0, 0)] + [tuple(polar(ri * 0.62, 60 * i)[:2]) for i in range(6)]; ins = union([cyl(ri, 0, h * 0.45)] + [cyl(max(0.45, r * 0.09), h * 0.4, h - 1.2).translate((x, y, 0)) for x, y in pins]); return sh, ins
def add_connector(bag, id, name, what, r, h, sq, M, ex, touches, key):
    ex = np.asarray(ex, float); bag.add(f"{id}_shell", f"{name} shell", f"Metal socket where the cable for {what} plugs in.", SS, (key + "s", lambda: connector(r, h, sq)[0], M), ex, touches)
    bag.add(f"{id}_pins", f"{name} insert", f"Insulating disc that holds the contact pins for {what}.", PTFE, (key + "p", lambda: connector(r, h, sq)[1], M), ex * 1.3, [f"{id}_shell"])
    a = sq / 2 - 1.8; u = M[:3, 2]; bag.screws(f"{id}_screw", f"{name} screw", "Holds the cable socket on its foot.", 1.6, 5.0, "socket", [(M @ [x * a, y * a, 2.2, 1])[:3] for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))], u, ex * 1.3 + u * 10, [f"{id}_shell"])
def con_taps(sq, M): return [cyl(0.82, -3.2, 1, n=14).translate((x * (sq / 2 - 1.8), y * (sq / 2 - 1.8), 0)).transform(M[:3]) for x in (1, -1) for y in (1, -1)]
def port_flange(port):
    """Same mating face, holes and scallops as common.port_flange, with fewer facets."""
    q = flange_size(port["bore"]); t, ro, o, r = q["t"], q["od_tube"] / 2, q["od"] / 2, port["bore"] / 2; w = max(math.pi * q["od"] / q["n"] - 2.5 * q["bolt"], 1)
    m = rev([(0, 0), (o - 0.4, 0), (o, 0.4), (o, t - 0.6), (o - 0.6, t), (ro + 2.0, t), (ro + 0.6, t + 0.6), (ro, t + 2.0), (ro, t + 6), (0, t + 6)]); k = [cyl(r, -1, t + 7)]
    for i in range(q["n"]): a = 360 * (i + 0.5) / q["n"]; k += [cyl(q["bolt"] / 2 + 0.22, -1, t + 1, n=14).translate(tuple(polar(q["pcd"] / 2, a))), cyl(w * 0.62, -1, t + 1, n=16).translate(tuple(polar(o + w * 0.30, a + 180 / q["n"])))]
    d = unit(port["dir"]); M = place_matrix(port["pos"], d, 0, np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])) @ np.diag([1.0, -1.0, -1.0, 1.0]); return cut(m, k).transform(M[:3])
def lock_wire(span, rh=4.0, w=0.42):
    """Twisted pair of steel wires looped round two bolt heads span mm apart (along X), crossing from one side to the other so it pulls both tight."""
    R_ = rh + w - 0.02; a, b_ = np.array([0, -R_, 0.0]), np.array([span, R_, 0.0]); LL = np.linalg.norm(b_ - a); u = (b_ - a) / LL; v = np.array([-u[1], u[0], 0]); k = np.array([0, 0, 1.0]); n = int(round(LL / 4.6)) * 4; t = np.linspace(0, 1, n + 1); env = np.minimum(1, np.minimum(t, 1 - t) * 10) * 0.9 + 0.1; ph = np.pi * 2 * round(LL / 4.6) * t
    st = [sweep(a + np.outer(t * LL, u) + np.outer(env * 0.40 * np.cos(ph + q), v) + np.outer(env * 0.40 * np.sin(ph + q), k), w, 4) for q in (0, np.pi)]; return one(union(st + [rev([(R_ + w * math.cos(g), w * math.sin(g)) for g in np.arange(5) * 2 * np.pi / 5], 18).translate((x, 0, 0)) for x in (0, span)]) - union([cyl(rh - 0.02, -5, 5, n=18).translate((x, 0, 0)) for x in (0, span)]))
def wire_matrix(p, q, dir, lift): p, q, d = np.asarray(p, float), np.asarray(q, float), unit(dir); M = np.eye(4); x = unit(q - p); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, np.cross(d, x), d, p + d * lift; return M
def drain_stub(): return cut(union([ccyl(2.18, -4.2, 2, 0.3), prism(np.array([polar(5.4, 60 * i)[:2] for i in range(6)]), 1, 4.4) ^ ccyl(5.3, 1, 4.4, 0.5), ccyl(3.0, 3, 8.5, 0.3), rev([(0, 8), (2.2, 8), (2.2, 10), (2.9, 10.6), (2.9, 11.8), (2.2, 12.6), (2.2, 15), (0, 15)], 20)]), [cyl(1.0, -6, 20)])
def tapped(d, depth, q, dir): return put(cyl(d / 2 + 0.02, -depth, 1.0, n=nseg(d / 2)), q, dir)
def through(d, a, b, q, dir): return put(cyl(d / 2 + 0.18, a, b, n=14), q, dir)
def ring_pts(r, n, start, s): return [(r * math.cos(math.radians(start + 360 * i / n)), -s, r * math.sin(math.radians(start + 360 * i / n))) for i in range(n)]
def keepout(port_s, z_mid, zf=32.0):
    """Room for the pipe joint's nuts behind the two port flanges."""
    ro = port_s["od"] / 2 + 0.6; ri = port_s["od_tube"] / 2 + 1.7; h = port_s["t"] + 5.75; return union([ring(ri, ro, zf - h, zf - port_s["t"]), ring(ri, ro, -zf + port_s["t"], -zf + h)])
def pad_body(p, back):
    """Machined pad: flat face with chamfered rim, reaching back into the body."""
    w, h = p["w"], p["h"]; c = 0.8; o = rounded([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], 4.0); m = union([o.extrude(back - c).translate((0, 0, -back)), Manifold.batch_hull([o.extrude(0.01).translate((0, 0, -c - .01)), o.offset(-c, JoinType.Round, 2.0, 32).extrude(0.01).translate((0, 0, -0.01))])])
    return m.transform(pad_matrix(p)[:3])
def pad_matrix(p):
    d = p["dir"]; up = np.array([0, 0, 1.0]); x = unit(np.cross(up, d)); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, up, d, p["pos"]; return M
def pad_clear(p): return box(p["w"] + 16, p["h"] + 16, 40, 0, (0, 0, 20)).transform(pad_matrix(p)[:3])          # nothing may stand in front of the pad
def pad_holes(p, depth=12.0): M = pad_matrix(p); return [fine_cyl(p["bolt"] / 2, -depth, 1).translate((x * (p["w"] - 14) / 2, y * (p["h"] - 14) / 2, 0)).transform(M[:3]) for x in (1, -1) for y in (1, -1)]
def local(q, org): d = dict(q); d["pos"] = np.asarray(q["pos"], float) - np.asarray(org, float); return d

# ================================================================== MAIN OXYGEN VALVE
MOV_ORG = (170.0, -132.0, 268.0)
AX, AS = 20.5, 52.0                                                  # upright drive axis: sideways and forward offset from the flow axis
def _mov():
    b = Bag("vo_", MOV_ORG, (55, -45, 0)); V = lambda z=0, sp=0: at(AX, -AS, z) @ rz(sp); S = lambda s, sp=0: FRONT @ at(0, 0, s) @ rz(sp); T = lambda m: m.translate((AX, -AS, 0))
    pin, pout, pad = local(L.PORTS["MOV_IN"], MOV_ORG), local(L.PORTS["MOV_OUT"], MOV_ORG), local(L.PADS["MOV"], MOV_ORG); fs = flange_size(26); pd = pad["dir"]
    RB, RC = BALL_R, 17.3; bolts_a = [80, 120, 160, 200, 240, 280]; sunk_a = [-46, -15, 15, 46]; ex_f = lambda k: (0, -k, 0)
    P = lambda r, a, s: (r * math.cos(math.radians(a)), -s, r * math.sin(math.radians(a)))
    # ---- printed body
    out = melt([(d_cyl((0, 0, -20.6), (0, 0, 20.6), 19.3, 2.0), 0), (d_cap((0, 8, 0), (0, -26, 0), 20.6), 5), (d_cyl((0, 12, 0), (0, 25.5, 0), 10.5, 2.5), 5), (d_cap((0, 4, 0), tuple(pd * 22), 14, 15), 6),
                (d_cyl((0, 0, -30), (0, 0, 0), 15.0, 0.5), 4), (d_cyl((0, 0, 0), (0, 0, 30), 16.6, 0.5), 3), (d_cyl((0, -28.6, 0), (0, -33.4, 0), 29.6, 1.0), 3)]
               + [(d_cyl((0, -s, 0), (0, -s - 1.6, 0), 23.2, 0.7), 1.6) for s in (9, 15, 21)]
               + [(d_box((c * 24, -21, q * 24), (1.1, 9, 3.6), 0.6, np.array([[q, 0, c], [0, 1, 0], [-c, 0, q]], float)), 1.8) for c, q in ((math.cos(math.radians(a)), math.sin(math.radians(a))) for a in (-30, 0, 30, 150, 180, 210))],
               (-36, -36, -31, 36, 30, 31))
    out = cut(out, [keepout(fs, 0), box(200, 200, 60, 0, (0, 0, 56.2)), box(200, 200, 60, 0, (0, 0, -56.2)), F(cyl(60, 34, 60)), pad_clear(pad)])
    bin_, bout = (np.array([29.0, 0, 23.4]), np.array([1.0, 0, 0])), (np.array([20.6, 20.6, -23.4]), unit([1, 1, 0]))
    stalk = lambda q, d: put(cyl(2.9, -17, 0.5), q, d)
    out = union([out, port_flange(pin), port_flange(pout), pad_body(pad, 14), F(rev([(18, 28), (29.7, 28), (30.3, 28.6), (30.3, 33.5), (29.8, 34), (18, 34)], 44))] + [stalk(q, d) for q, d in (bin_, bout)] + [boss_add(q, d, 6, 1.5) for q, d in (bin_, bout)])
    sc = F(union([cyl(5.2, 26, 36, n=36).translate(tuple(polar(33.2, a))) for a in (140, 180, 220)]))
    body = cut(out, [F(cyl(RC, 0, 40)), rev([(0, -17.3)] + [(17.3 * math.cos(math.radians(a)), 17.3 * math.sin(math.radians(a))) for a in range(-80, 81, 10)] + [(0, 17.3)], nseg(17.3)).rotate((90, 0, 0)), cyl(INLET_R, 0, 33),
                     cyl(13, -19, -9, 15.2), cyl(13, -33, -18.9), F(cyl(6.3, -22, -5)), sc] + pad_holes(pad) + [tapped(5, 7, P(26, a, 34), (0, -1, 0)) for a in bolts_a] + [tapped(4, 7, P(26, a, 34), (0, -1, 0)) for a in sunk_a] + [boss_cut(q, d, 6, 18) for q, d in (bin_, bout)])
    b.add("body", "Main oxygen valve body", "Printed pressure body that holds the oxygen flow and carries every other piece of this valve.", N625, one(body), (0, 0, 0), tol=0.045)
    # ---- ball and seat
    sph = Manifold.sphere(RB, 72); rot = lambda m: m.rotate((0, OPEN_DEG, 0))
    ball = cut(sph ^ box(60, 31, 60), [cyl(BALL_BORE_R, -40, 40).rotate((0, 90, 0)), box(60, 21, 30, 0, (0, 0, -20)), box(60, 60, 20, 0, (0, 0, -19.0))]) + F(cyl(4, -21.5, -11)); ball = cut(ball, [F(box(5.0, 40, 11, 0, (0, 0, 17.4)) ^ cyl(7.0, 12.0, 20))])
    b.add("ball", "Oxygen valve ball", "Cut-away ball that swings across the flow; here it stands about two thirds open.", K500, one(rot(ball)), (0, 0, 0), ["rear_bush"])
    ins = cut(rev([(10.8, 8), (13.4, 8), (13.4, 13.6), (10.8, 13.6)], nseg(14.2)), [rot(sph), cyl(11.6, 0, 12.6, 10.6)]); b.add("seat_soft", "Oxygen valve soft seat ring", "Soft ring that presses on the ball and closes the valve tightly.", PTFE, one(ins), (0, 0, 24), ["ball"])
    car = rev([(9, 13.6), (13.4, 13.6), (13.4, 11.0), (INLET_R, 11.0), (INLET_R, 14.7), (INLET_R - .3, 15.0), (12, 15.0), (12, 19.5), (11.7, 19.8), (9, 19.8)]) - cyl(11, 0, 40)
    b.add("seat_holder", "Oxygen valve seat holder", "Sliding sleeve that carries the soft ring and follows the ball as things shrink in the cold.", K500, one(car), (0, 0, 32), ["seat_soft", "body"])
    b.add("seat_bellows", "Oxygen valve seat bellows", "Folded metal spring that pushes the seat onto the ball and closes the gap behind it.", N718, folds(12.15, 2, 1.6, 1.75, 0.4).translate((0, 0, 15.0)), (0, 0, 42), ["seat_holder", "seat_sleeve"])
    slv = cut(rev([(9, 18.2), (INLET_R - .3, 18.2), (INLET_R, 18.5), (INLET_R, 31.6), (INLET_R - .3, 31.9), (9, 31.9)]), [cyl(12, 18, 20.3), cyl(11, 20.2, 22.4, 13), cyl(11, 10, 21), cyl(13, 22.39, 40), box(40, 3.0, 4, 0, (0, 0, 32.4)), boss_cut(*bin_, 6, 18)])
    b.add("seat_sleeve", "Oxygen valve inlet sleeve", "Screwed into the inlet from above; it holds the seat and its bellows in the body.", K500, one(slv), (0, 0, 58), ["body"])
    b.add("rear_bush", "Oxygen valve rear bearing sleeve", "Slippery carbon sleeve in which the back pin of the ball turns.", CARB, F(rev([(3, -21.8), (6.0, -21.8), (6.3, -21.5), (6.3, -16.1), (3, -16.1)], 20) - cyl(4, -30, 0)), (0, 26, 0), ["body"])
    # ---- bonnet, shaft, seals
    bon = rev([(5, 17.5), (16.8, 17.5), (17.3, 18), (17.3, 34), (29.8, 34), (30.3, 34.5), (30.3, 38.5), (29.8, 39), (12, 39), (12, 41.6), (11.6, 42), (5, 42)], 44)
    bon = cut(bon, [cyl(6.3, 0, 20), cyl(8.5, 18.5, 27), cyl(10, 26, 45), ring(19, 21, 33, 35.6), cyl(1.0, 0, 40), ] if 0 else [cyl(6.3, 0, 20), cyl(8.5, 18.5, 27), cyl(10, 26, 45), ring(19, 21, 33, 35.6)] + [q.rotate((0, 90, 0)).rotate((0, 0, a)).translate((0, 0, 36.2)) for a, rr in ((260, 2.2), (100, 2.0)) for q in (cyl(1.0, 0, 40), cyl(rr, 25.6, 40), cyl(6, 30.0, 40))]
                + [cyl(5.2, 30, 45, n=36).translate(tuple(polar(33.2, a))) for a in (140, 180, 220)]); bon = cut(F(one(bon)), [through(5, -1, 9, P(26, a, 39), (0, 1, 0)) for a in bolts_a] + [through(4, -1, 9, P(26, a, 39), (0, 1, 0)) for a in sunk_a])
    b.add("bonnet", "Oxygen valve shaft housing", "Closes the front of the body and holds the bearing and seals of the shaft.", K500, one(bon), ex_f(34), ["body"])
    b.add("bonnet_seal", "Oxygen valve housing seal ring", "Plated metal ring squeezed between body and shaft housing.", SIL, F(ring(19, 21, 34, 35.6)), ex_f(20), ["body", "bonnet"])
    b.add("thrust", "Oxygen valve thrust washer", "Slippery washer between the collar of the shaft and the housing; the oxygen pressure pushes the shaft against it.", PTFE, F(ring(6, 11, 16.3, 17.5)), ex_f(12), ["shaft", "bonnet"])
    b.add("front_bush", "Oxygen valve front bearing sleeve", "Carbon sleeve that guides the shaft close to the ball.", CARB, F(rev([(5, 18.5), (8.5, 18.5), (8.5, 25.7), (8.2, 26), (5, 26)], 36) - cyl(6, 0, 40)), ex_f(44), ["bonnet"])
    for i, (z, nm, w) in enumerate(((26, "first shaft seal", "Soft lip that stops the liquid oxygen from following the shaft."), (29.5, "second shaft seal", "Second soft lip, ready should the first one weep."), (37.5, "outer shaft seal", "Last lip; it keeps air and damp out of the drained space."))):
        b.add(f"lip{i+1}", f"Oxygen valve {nm}", w, PTFE, F(lip_seal(6, 10, 3.5 if i < 2 else 2.5).translate((0, 0, z))), ex_f(54 + 7 * i), ["bonnet", "shaft"]); b.add(f"lip_spring{i+1}", f"Oxygen valve {nm} spring", "Wire ring that keeps the soft lip pressed on the shaft.", SS, ("lsp6", lambda: seal_spring(6, 10, 2.5), S(z + (0.62 if i < 2 else 0))), ex_f(51 + 7 * i), [f"lip{i+1}"])
    lan = cut(rev([(6.5, 33), (10, 33), (10, 34.6), (8.6, 35), (8.6, 36.8), (10, 37.1), (10, 37.5), (6.5, 37.5)], 36), [cyl(6.5, 0, 50)] + [cyl(0.9, 0, 12, n=10).rotate((90, 0, 90 * i)).translate((0, 0, 35.9)) for i in range(4)])
    b.add("lantern", "Oxygen valve drain ring", "Perforated ring between the seals; anything that weeps past is led away here.", K500, F(one(lan)), ex_f(70), ["lip2", "lip3"])
    b.add("gland", "Oxygen valve seal nut", "Threaded ring that holds the pack of seals in place.", K500, F(cut(ring(6.25, 10, 40, 42), [cyl(0.9, 40.8, 45, n=16).translate(tuple(polar(8.1, 45 + 90 * i))) for i in range(4)])), ex_f(80), ["bonnet", "lip3"])
    shaft = rev([(0, 15.5), (COLLAR_R - .3, 15.5), (COLLAR_R, 15.8), (COLLAR_R, 16.3), (SHAFT_R, 16.3), (SHAFT_R, 57), (4, 57), (4, 66.6), (3.6, 67), (0, 67)], 20) + (box(4.96, 40, 6, 0, (0, 0, 15.0)) ^ cyl(6.6, 12.2, 16)) - box(3.0, 2.6, 6.0, 0, (0, 6.0, 52.0)); b.add("shaft", "Oxygen valve shaft", "Carries the turning force from the gear wheel to the ball.", N718, one(F(shaft - cyl(1.25, 62, 68))), ex_f(62), ["front_bush"])
    b.P[-1].solid = one(F(shaft - cyl(1.25, 62, 68)).rotate((0, 60, 0)).translate(MOV_ORG))                        # turned with the ball
    b.add("wheel_key", "Oxygen valve wheel key", "Small steel block that locks the gear wheel to the shaft.", BRG, F(box(3.0, 2.6, 6.0, 0.15, (0, 6.0, 52.0))).rotate((0, 60, 0)), ex_f(106), ["shaft", "wheel"])
    b.screws("bonnet_screw", "Oxygen valve housing screw", "Holds the shaft housing on the body where the gearbox leaves no room for a head.", 4, 10.5, "socket", [P(26, a, 39) for a in sunk_a], (0, -1, 0), ex_f(48), ["bonnet"])
    b.screws("bonnet_bolt", "Oxygen valve housing bolt", "Clamps gearbox and shaft housing to the valve body.", 5, 16, "twelve", [P(26, a, 44) for a in bolts_a], (0, -1, 0), ex_f(118), ["gearbox"], True)
    for i, (u_, w_) in enumerate(((1, 2), (3, 4))): p_, q_ = P(26, bolts_a[u_], 44), P(26, bolts_a[w_], 44); b.add(f"wire{i+1}", f"Oxygen valve safety wire {i+1}", "Twisted wire that stops two bolts from working loose.", SST, ("lw18", lambda: lock_wire(2 * 26 * math.sin(math.radians(20))), wire_matrix(p_, q_, (0, -1, 0), 2.2)), ex_f(124), [f"bonnet_bolt{u_+1}", f"bonnet_bolt{w_+1}"])
    b.add("drain", "Oxygen valve drain stub", "Leads any oxygen that weeps past the shaft seals safely away.", SS, ("drain", drain_stub, place_matrix(P(30.0, 260, 36.2), P(1, 260, 0))), (0, -34, -26), ["bonnet"])
    cap = ccyl(1.98, -4, 2, 0.2) + (prism(np.array([polar(4.4, 60 * i)[:2] for i in range(6)]), 1, 4.4) ^ ccyl(4.3, 1, 4.4, 0.4)); b.add("purge_plug", "Oxygen valve purge port plug", "Closes the port through which dry gas can be blown over the shaft seals.", A286, put(cap, P(30.0, 100, 36.2), P(1, 100, 0)), (0, -34, 22), ["bonnet"])
    # ---- gearbox
    lob = [62, 100, 140, 180, 220, 260, 298]
    gb = melt([(d_cyl((0, -40, 0), (0, -64.5, 0), 20.3, 1.0), 0), (d_cyl((AX, -AS, -24), (AX, -AS, 34), 11.0, 1.0), 4), (d_box((AX, -AS, -20.5), (10.4, 10.4, 4), 2.0), 3), (d_cyl((AX, -AS, -10.7), (AX, -AS, -9.3), 12.6, .6), 1.5), (d_cyl((AX, -AS, -3.2), (AX, -AS, -1.8), 12.6, .6), 1.5), (d_cyl((AX, -AS, 31.3), (AX, -AS, 36), 23.0, 0.8), 4), (d_cyl((0, -39.5, 0), (0, -45, 0), 29.6, 1), 2)]
              + [(d_cyl(P(20.2, a, 53), P(20.2, a, 64.5), 3.4, 0.8), 1.6) for a in lob] + [(d_cyl((0, -51.3, 0), (0, -52.7, 0), 22.4, 0.6), 1.6), (d_cyl((0, -57, 0), (0, -58.4, 0), 22.4, 0.6), 1.6)]
              + [(d_box((AX + 14 * math.cos(math.radians(a)), -AS + 14 * math.sin(math.radians(a)), 24), (7, 1.0, 9), 0.6, rz(a)[:3, :3]), 2.0) for a in (-90, -40, 10)],
              (-34, -80, -32, 47, -26, 38), 1.7, 1900)
    bolt_room = F(union([cyl(5.2, 44, 80, n=20).translate(tuple(polar(26, a))) for a in bolts_a])); wc = F(cyl(17.2, 47, 65))
    gb = cut(gb, [box(200, 60, 100, 0, (0, -9, -19.5)), box(200, 60, 70, 0, (0, -93, -10)), F(rev([(29.7, 44), (30.4, 43.3), (30.4, 45), (29.7, 45)], 44)), box(200, 200, 40, 0, (0, 0, 55)), F(cyl(12, 38, 43)), F(cyl(13, 42.0, 48)), bolt_room, wc, T(cyl(9, -30, 18.8)), F(cyl(7, 41, 46)), T(cyl(5.2, 10, 40)), T(cyl(7.5, 24, 40)), T(cyl(8.6, 30, 40)),
                  F(rev([(30.3, 30), (40, 30), (40, 45), (30.3, 45)], 44)) ^ box(200, 200, 60.6, 0, (0, 0, 0))]
             + [through(5, -1, 9, P(26, a, 44), (0, 1, 0)) for a in bolts_a] + [put(cyl(3.7, -0.5, 4.5, n=20), P(26, a, 39), (0, -1, 0)) for a in sunk_a] + [tapped(3, 8, P(20.2, a, 63), (0, -1, 0)) for a in lob] + [tapped(3, 4.2, (AX + 21.5 * math.cos(math.radians(a)), -AS + 21.5 * math.sin(math.radians(a)), 35), (0, 0, 1)) for a in range(0, 360, 60)]
             + [tapped(2.5, 6, (AX + 10.9 * math.cos(math.radians(a)), -AS + 10.9 * math.sin(math.radians(a)), -23.0), (0, 0, -1)) for a in (45, 135, 225, 315)] + [box(90, 60, 20, 0, (AX, -AS - 8.7, -33.0))])
    b.add("gearbox", "Oxygen valve gearbox housing", "Cast housing that keeps wheel and worm at the right distance and clean.", CAST, one(gb), ex_f(86), ["bonnet"], tol=0.045)
    add_bearing(b, "brg_a", "Oxygen valve shaft inner bearing", 6, 13, 4.6, 10, S(42.3), ex_f(100), inner_t=["shaft"], outer_t=["gearbox"])
    pitch = math.pi * 1.25; lead_ang = math.degrees(math.atan(1.25 / 11.0)); wm = thread(3.95, 6.72, pitch, -10.5, 10.5, 1, 18, 8) ^ rev([(0, -10.5), (4.4, -10.5), (6.9, -8.4), (6.9, 8.4), (4.4, 10.5), (0, 10.5)], 36)
    worm = union([wm, rev([(0, -17.6), (3.7, -17.6), (4, -17.3), (4, 36.5), (3.7, 36.8), (0, 36.8)], 20), ring(3, 5.2, -12.5, -10.4), ring(3, 5.2, 10.4, 12.5)]); wormW = T(worm); grown = T(thread(4.05, 6.86, pitch, -11, 11, 1, 18, 8))
    tw = 7.0 / 15.0 * math.tan(math.radians(lead_ang)) * 180 / math.pi; best = None
    for sg in (1, -1):
        base = (CrossSection.non_zero([gear_outline(1.25, 24, 0.10, k=4)]).extrude(7, 3, sg * tw).rotate((0, 0, -sg * tw / 2))).translate((0, 0, 48.5))
        for ph in np.arange(0, 15, 0.5):
            q = F(base.rotate((0, 0, float(ph)))); v = (q ^ wormW).volume()
            if best is None or v < best[0]: best = (v, q)
    print(f"  worm mesh: overlap before relief {best[0]:.2f} mm3"); wh = cut(best[1], [grown, F(cyl(6, 45, 60)), F(box(3.0, 4, 20, 0, (0, 6.0, 52.0))).rotate((0, 60, 0))] + [F(ring(8.4, 13.4, 45, 49.9)), F(ring(8.4, 13.4, 54.1, 60))])
    b.add("wheel", "Oxygen valve worm wheel", "Large gear on the ball shaft; the worm turns it slowly and with great force.", "Copper alloy (GRCop-42)", one(wh), ex_f(112), ["shaft"])
    b.add("worm", "Oxygen valve worm", "Screw-shaped gear that drives the wheel and cannot be pushed back by the flow.", BRG, wormW, (18, -96, 0))
    add_bearing(b, "brg_b", "Oxygen valve lower worm bearing", 4, 9, 4.5, 9, V(-17), (18, -96, -24), inner_t=["worm"], outer_t=["gearbox"]); add_bearing(b, "brg_c", "Oxygen valve upper worm bearing", 4, 9, 4.5, 9, V(12.5), (18, -96, 26), inner_t=["worm"], outer_t=["gearbox"])
    b.add("worm_clip", "Oxygen valve worm bearing clip", "Spring ring that keeps the upper worm bearing from creeping.", SS, (T(snap_ring(9, 1.7, 1.2).translate((0, 0, 17.0)))), (18, -96, 40), ["gearbox"])
    b.add("worm_seal", "Oxygen valve worm shaft seal", "Keeps wear dust of the dry-running worm out of the planet gears.", PTFE, T(lip_seal(4, 7.5, 3).translate((0, 0, 24))), (18, -92, 48), ["worm", "gearbox"])
    b.add("worm_cap", "Oxygen valve worm end cover", "Closes the bottom of the gearbox and carries the lower worm bearing.", CLR, T(cut(rev([(0, -27), (7.8, -27), (8.4, -26.4), (8.4, -26), (10.3, -26), (10.6, -25.7), (10.6, -23), (9, -23), (9, -17.4), (8.7, -17), (6.8, -17), (6.8, -20.5), (0, -20.5)], 36) + union([ccyl(2.5, -26, -23, 0.4).translate(tuple(polar(10.9, a))) for a in (45, 135, 225, 315)]), [cyl(1.4, -30, 0, n=14).translate(tuple(polar(10.9, a))) for a in (45, 135, 225, 315)] + [cyl(5.5, -28, -24.8)])), (18, -96, -40), ["gearbox"])
    b.screws("worm_cap_screw", "Oxygen valve worm cover screw", "Holds the bottom cover of the gearbox.", 2.5, 8, "socket", [(AX + 10.9 * math.cos(math.radians(a)), -AS + 10.9 * math.sin(math.radians(a)), -26.0) for a in (45, 135, 225, 315)], (0, 0, -1), (18, -96, -56), ["worm_cap"])
    # ---- front cover and position sensor
    F2 = lambda m: F(m.translate((0, 0, 2)))
    cov = cut(union([F2(rev([(0, 61), (19.8, 61), (20.4, 61.6), (20.4, 63.6), (19.8, 64.2), (15.5, 64.2), (15.5, 67), (0, 67)], 44))] + [F2(rev([(0, 61), (3.0, 61), (3.4, 61.4), (3.4, 63.8), (3.0, 64.2), (0, 64.2)], 20)).translate(P(20.2, a, 0)) for a in lob] + [F2(box(2.0, 6, 2.4, 0, (0, 17, 64.8)).rotate((0, 0, a - 90))) for a in (0, 30, 81, 120, 160, 200, 240, 279, 330)] + [F2(cyl(17.2, 60, 61.5))]),
              [F2(cyl(9, 50, 65.0)), F2(cyl(6.2, 50, 80)), F2(cyl(13.2, 65.4, 80)), F2(cyl(14.2, 50, 60.3))] + [through(3, -1, 6, P(20.2, a, 66.2), (0, 1, 0)) for a in lob] + [F2(cyl(1.02, 60, 70, n=12)).translate(P(14.4, a, 0)) for a in (45, 135, 225, 315)])
    b.add("cover", "Oxygen valve gearbox cover", "Closes the gearbox and carries the front end of the ball shaft.", CLR, one(cov), ex_f(134), ["gearbox"]); add_bearing(b, "brg_d", "Oxygen valve shaft outer bearing", 4, 9, 4.5, 9, S(62.5), ex_f(124), inner_t=["shaft"], outer_t=["cover"])
    b.screws("cover_screw", "Oxygen valve gearbox cover screw", "Holds the front cover of the gearbox.", 3, 10.5, "socket", [P(20.2, a, 66.2) for a in lob], (0, -1, 0), ex_f(152), ["cover"])
    b.add("pos_magnet", "Oxygen valve position magnet", "Magnet that turns with the ball shaft so its angle can be read.", MAG, F2(rev([(0, 65), (4.0, 65), (4.5, 65.5), (4.5, 68), (0, 68)], 20) - box(0.5, 20, 1, 0, (0, 0, 68))), ex_f(144), ["shaft"])
    pcb = union([cyl(13.2, 69, 70.2), box(4, 4, 1.2, 0.15, (0, 0, 68.6)), box(3, 2, 1, 0.1, (7, 3, 70.6)), box(2, 4, 1, 0.1, (-7, -2, 70.6)), box(2, 1.2, 0.8, 0.1, (3, -8, 70.5)), box(1.2, 2, 0.8, 0.1, (-2, 8, 70.5))]); b.add("pos_board", "Oxygen valve position sensor board", "Reads the angle of the magnet and reports how far the valve is open.", PCB, F2(pcb), ex_f(160), ["pos_cap"])
    capm = cut(rev([(0, 67), (15.5, 67), (15.5, 69), (15.5, 73), (14.5, 74.4), (9, 74.4), (8.5, 75.4), (0, 75.4)], 36), [cyl(13.2, 60, 70.2), cyl(12.2, 60, 73), cyl(4, 74.6, 80) - box(1.2, 5, 9, 0, (0, 0, 75))] + [cyl(1.15, 60, 80, n=16).translate(tuple(polar(14.4, a))) for a in (45, 135, 225, 315)]); capm = capm + rev([(0, 0), (3.6, 0), (3.6, 4), (3.1, 4.5), (0, 4.5)], 20).rotate((-90, 0, 0)).translate((0, 13.2, 71)) - cyl(1.8, 0, 9).rotate((-90, 0, 0)).translate((0, 11, 71))
    b.add("pos_cap", "Oxygen valve position sensor cap", "Black cap that protects the angle sensor.", BLK, one(F2(capm)), ex_f(174), ["cover"]); b.screws("pos_screw", "Oxygen valve sensor cap screw", "Holds the cap of the angle sensor.", 2, 9, "socket", [P(14.4, a, 76.4) for a in (45, 135, 225, 315)], (0, -1, 0), ex_f(190), ["pos_cap"])
    # ---- planet gears
    m_, zs, zp, zr = 0.8, 12, 15, 42; Rc = m_ * (zs + zp) / 2; scal = [cyl(3.0, 0, 200, n=20).translate(tuple(polar(26.2, a))) for a in range(30, 390, 60)]; up = lambda k: (18, -96, k)
    rg = lambda: cut(rev([(0, 35), (22.9, 35), (23.4, 35.5), (23.4, 44.5), (22.9, 45), (0, 45)], 44), scal + [cyl(17.95, 34, 37.3), cyl(17.95, 43.6, 46), ring(22.4, 30, 38.6, 41.4)] + [cyl(1.68, 30, 50, n=14).translate(tuple(polar(21.5, a))) for a in range(0, 360, 60)])
    ph_r = None; pl = []
    for i in range(3):
        fi = math.radians(90 + 120 * i); fsun = (fi / (2 * math.pi / zs)) % 1; psi = fi + math.pi - ((0.5 - fsun) % 1) * 2 * math.pi / zp; pl.append((fi, psi))
        if ph_r is None: fr = ((fi - psi) / (2 * math.pi / zp)) % 1; ph_r = fi - fr * 2 * math.pi / zr
    hole = CrossSection.non_zero([gear_outline(m_, zr, 0.10, 0.85, 1.25, inner=True, k=3)]).extrude(12).translate((0, 0, 34.5)).rotate((0, 0, math.degrees(ph_r)))
    b.add("ring_gear", "Oxygen valve ring gear", "Toothed ring that stands still while the planet gears roll round inside it.", N718, T(one(rg() - hole)), up(66), ["gearbox"])
    b.add("carrier", "Oxygen valve planet carrier", "Star-shaped plate that collects the turning of the planet gears and drives the worm.", N718, T(cut(union([rev([(0, 31), (7.2, 31), (7.6, 31.4), (7.6, 35.3), (14.4, 35.3), (14.8, 35.7), (14.8, 37), (14.4, 37.4), (0, 37.4)], 36)]), [cyl(4, 30, 37), cyl(3.5, 36, 40)] + [cyl(2.0, 30, 40).translate(tuple(polar(Rc, 90 + 120 * i))) for i in range(3)] + [cyl(2.6, 30, 40, n=16).translate(tuple(polar(10.4, 30 + 120 * i))) for i in range(3)])), up(58), ["worm"])
    for i, (fi, psi) in enumerate(pl):
        c = (Rc * math.cos(fi), Rc * math.sin(fi)); b.add(f"planet{i+1}", f"Oxygen valve planet gear {i+1}", "Rolls between the small centre gear and the toothed ring and trades speed for force.", BRG, ("planet", lambda: (prism(gear_outline(m_, zp, 0.10, 0.92, 1.2, k=4), 0, 5.4) ^ rev([(0, 0), (6.4, 0), (6.8, 0.4), (6.8, 5.0), (6.4, 5.4), (0, 5.4)], 36)) - cyl(2.0, -1, 7), at(AX + c[0], -AS + c[1], 37.6) @ rz(math.degrees(psi))), (18 + 1.5 * c[0], -96 + 1.5 * c[1], 76), [f"planet_pin{i+1}"])
        b.add(f"planet_pin{i+1}", f"Oxygen valve planet pin {i+1}", "Axle of one planet gear.", A286, ("ppin", lambda: ccyl(2.0, 0, 8.6, 0.3), at(AX + c[0], -AS + c[1], 35.5)), (18 + 1.5 * c[0], -96 + 1.5 * c[1], 90), ["carrier"])
    b.add("carrier_ring", "Oxygen valve planet keeper ring", "Holds the free ends of the three planet axles together.", N718, T(cut(ring(6.8, 14.4, 43.1, 44.1), [cyl(2.0, 40, 50).translate(tuple(polar(Rc, 90 + 120 * i))) for i in range(3)])), up(100), ["planet_pin1"])
    b.add("sun", "Oxygen valve centre gear", "Small gear on the motor shaft that drives the three planet gears.", BRG, T(prism(gear_outline(m_, zs, 0.10, 0.92, 1.2, k=4), 37.7, 43.0) - cyl(2.2, 30, 50)), up(108), ["motor_shaft"])
    # ---- motor
    bell_a = [30, 90, 150, 200, 270, 330]
    b.add("motor_shaft", "Oxygen valve motor shaft", "Turns with the magnets and carries the small centre gear.", BRG, T(rev([(0, 37.8), (1.9, 37.8), (2.2, 38.1), (2.2, 44.6), (4, 44.6), (4, 53.4), (4.9, 53.4), (4.9, 54.6), (4, 54.6), (4, 91.6), (3.7, 91.9), (0, 91.9)], 20)), up(128))
    b.add("rotor_iron", "Oxygen valve rotor core", "Iron core that carries the magnets round.", MAG, T(cut(ring(4, 8, 55, 77), [cyl(0.9, 50, 80, n=14).translate(tuple(polar(6, 90 * i))) for i in range(4)])), up(142), ["motor_shaft"])
    seg = lambda: (ring(8, 10, 0, 21) ^ prism([(0, 0)] + [tuple(polar(14, x)[:2]) for x in (-21.5, -10, 0, 10, 21.5)], -1, 30))
    for i in range(8): b.add(f"magnet{i+1}", f"Oxygen valve motor magnet {i+1}", "Strong magnet pulled round by the field of the windings.", MAG, ("mag", seg, V(55.5, 45 * i)), up(156), ["rotor_iron"])
    b.add("rotor_sleeve", "Oxygen valve magnet sleeve", "Thin sleeve that holds the magnets on at speed.", SS, T(ring(10, 10.45, 55.2, 76.8)), up(172), ["magnet1"])
    st = lambda: cut(cyl(17, 56, 76, n=44), [cyl(11, 50, 80, n=36)] + [rotz(prism([tuple(polar(11.7, -20 + math.degrees(math.asin(2 / 11.7)))[:2])] + [tuple(polar(14.9, x)[:2]) for x in np.linspace(-20 + math.degrees(math.asin(2 / 14.9)), 20 - math.degrees(math.asin(2 / 14.9)), 7)] + [tuple(polar(11.7, 20 - math.degrees(math.asin(2 / 11.7)))[:2])], 50, 80), 20 + 40 * i) for i in range(9)] + [rotz(box(8, 1.2, 60, 0, (12, 0, 66)), 20 + 40 * i) for i in range(9)] + [ring(16.8, 20, 58.6 + 5 * i, 59.4 + 5 * i) for i in range(4)])
    b.add("stator", "Oxygen valve motor core", "Stack of thin iron sheets that guides the magnetic field of the windings.", MAG, T(one(st())), up(142), ["motor_case"])
    for i in range(9): r_ = radial(40 * i); b.add(f"winding{i+1}", f"Oxygen valve motor winding {i+1}", "Copper wire coil; current through it pulls the magnets round.", CU, ("wind", lambda: coil(4.02, 20.02, 1.5, 2.65, 3), at(AX, -AS, 66) @ place_matrix(r_ * 11.78, r_, 0, up=np.cross((0, 0, 1), r_))), (18 + 14 * r_[0], -96 + 14 * r_[1], 142), ["stator"])
    fin = []; nf = 24
    for i in range(nf): c = 360 * i / nf; fin += [tuple(polar(q, c + d)[:2]) for q, d in ((19.0, -3.6), (24, -1.7), (24, 1.7), (19.0, 3.6))]
    case = union([rev([(0, 45), (22.9, 45), (23.4, 45.5), (23.4, 48.5), (22.9, 49), (18.9, 49), (18.9, 85), (0, 85)], 44) - union(scal), prism(fin, 54, 81) ^ rev([(0, 54), (22.5, 54), (24, 55.5), (24, 79.5), (22.5, 81), (0, 81)], 44), rev([(0, 81), (22.4, 81), (22.9, 81.5), (22.9, 85), (0, 85)], 44)])
    case = cut(case, [cyl(17, 49.5, 80, n=44), cyl(17, 79.9, 90, n=44), cyl(9, 44, 49.4), cyl(8.2, 44, 60)] + [ring(22.2, 30, z, z + 1.1) for z in (67.2,)] + [cyl(1.68, 40, 50, n=14).translate(tuple(polar(21.5, a))) for a in range(0, 360, 60)] + [cyl(3.1, 49, 100, n=16).translate(tuple(polar(21.5, a))) for a in range(0, 360, 60)] + [cyl(1.27, 76, 90, n=14).translate(tuple(polar(20.0, a))) for a in bell_a])
    case = case - box(15.4, 10, 14, 0, (0, -28.5, 67)) + (box(15, 5, 13, 0.6, (0, -21.0, 67)) - cyl(17.5, 0, 100, n=44)); case = case - put(cyl(1.02, -8, 1), (-8.5 + 8.0 * 29 / math.hypot(29, 14) - 5.0 * 14 / math.hypot(29, 14) - AX, -66 + 8.0 * 14 / math.hypot(29, 14) + 5.0 * 29 / math.hypot(29, 14) + AS, 83), (-29, -14, 0)); b.add("motor_case", "Oxygen valve motor housing", "Finned black housing that sheds the heat of the motor.", BLK, T(one(case)), up(166), ["ring_gear"])
    b.add("nameplate", "Oxygen valve motor name plate", "Small metal plate on which the motor's data would stand.", CLR, T(cut(box(13, 0.8, 10, 0.2, (0, -23.9, 67)), [box(w, 0.4, 0.7, 0, (x, -24.3, z)) for w, x, z in ((10, 0, 70), (7, -1.5, 68), (10, 0, 66), (5, -2.5, 64))])), (18, -120, 166), ["motor_case"])
    b.screws("motor_bolt", "Oxygen valve motor bolt", "Clamps motor and ring gear to the gearbox.", 3, 18, "twelve", [(AX + 21.5 * math.cos(math.radians(a)), -AS + 21.5 * math.sin(math.radians(a)), 49) for a in range(0, 360, 60)], (0, 0, 1), up(182), ["motor_case"])
    add_bearing(b, "brg_e", "Oxygen valve lower motor bearing", 4, 9, 4.5, 9, V(44.9), up(118), inner_t=["motor_shaft"], outer_t=["motor_case"]); add_bearing(b, "brg_f", "Oxygen valve upper motor bearing", 4, 9, 4.5, 9, V(80.9), up(190), inner_t=["motor_shaft"], outer_t=["end_bell"])
    bell = cut(rev([(0, 80.5), (11.8, 80.5), (12.3, 81), (12.3, 83.5), (17, 84), (17, 85), (22.9, 85), (22.9, 87.5), (22.4, 88), (16.4, 88), (16.4, 90.6), (0, 90.6)], 44), [cyl(9, 70, 85.4), cyl(5.5, 70, 95), cyl(15.5, 87.2, 95)] + [cyl(1.42, 80, 92, n=14).translate(tuple(polar(20.0, a))) for a in bell_a] + [cyl(3.1, 60, 100, n=16).translate(tuple(polar(21.5, a))) for a in range(0, 360, 60)])
    b.add("end_bell", "Oxygen valve motor end plate", "Closes the top of the motor and carries its upper bearing.", CLR, T(one(bell)), up(204), ["motor_case"]); b.screws("bell_screw", "Oxygen valve motor end screw", "Holds the end plate of the motor.", 2.5, 10, "socket", [(AX + 20 * math.cos(math.radians(a)), -AS + 20 * math.sin(math.radians(a)), 88) for a in bell_a], (0, 0, 1), up(222), ["end_bell"])
    b.add("res_disc", "Oxygen valve motor angle disc", "Magnet disc on the motor shaft that shows how far the motor has turned.", MAG, T(cut(rev([(0, 88.6), (8, 88.6), (8.4, 89), (8.4, 90.2), (8, 90.6), (0, 90.6)], 36), [cyl(4, 80, 100)] + [rotz(box(3, 0.8, 1, 0, (7.6, 0, 90.6)), 30 * i) for i in range(12)])), up(214), ["motor_shaft"])
    bd = union([cyl(15.5, 92.6, 93.8), box(5, 5, 1.4, 0.2, (0, 0, 94.4)), box(4, 3, 1.2, 0.2, (8, 4, 94.3)), box(3, 5, 1.6, 0.2, (-8, -3, 94.5)), ccyl(1.6, 93.7, 95.9, 0.2).translate((3, 9.5, 0)), ccyl(1.6, 93.7, 95.9, 0.2).translate((-2, 9.5, 0)), box(6, 2, 1.4, 0.2, (4, -9, 94.4))]); b.add("drive_board", "Oxygen valve motor control board", "Circuit board that times the current in the windings.", PCB, T(one(bd)), up(232), ["sensor_cap"])
    sc2 = cut(rev([(0, 88), (17.6, 88), (17.6, 96.6), (16.6, 98), (0, 98)], 44), [cyl(16.4, 80, 90.6), cyl(15.5, 80, 93.8), cyl(14.6, 80, 96.4), cyl(6, 90, 100)] + [ring(16.9, 30, 90.8 + 2.6 * i, 91.9 + 2.6 * i) for i in range(2)] + con_taps(18, at(0, 0, 98)))
    gl = put(cut(ccyl(3.6, 0, 6, 0.4), [cyl(1.8, -9, 9)]), (-12.6, -10.7, 93), (-1, 0, 0)); sc2 = cut(sc2 + (gl - cyl(16.5, 80, 100, n=44)), [put(cyl(1.8, -4, 9), (-12.6, -10.7, 93), (-1, 0, 0))]); b.add("sensor_cap", "Oxygen valve motor electronics cap", "Black cap over the control board and the angle disc.", BLK, T(one(sc2)), up(246), ["end_bell"])
    add_connector(b, "plug", "Oxygen valve cable socket", "motor power and signals", 7.2, 12.5, 18, V(98), up(268), ["sensor_cap"], "con7")
    # ---- cable from the front sensor to the motor cap
    c = path([(0, -73, 15.0), (0, -73, 25), (-8.5, -66, 38), (-8.5, -66, 87.5), (-3.5, -62.7, 93), (5.5, -62.7, 93)], [6, 8, 5, 4]); b.add("lead", "Oxygen valve sensor cable", "Shielded cable from the front angle sensor to the control board.", "Braided stainless sleeve", sweep(c, 1.8, 14), (0, -150, 150), ["pos_cap", "sensor_cap"])
    dc = np.array([29.0, 14.0]) / math.hypot(29, 14); Mc = np.eye(4); Mc[:3, 0], Mc[:3, 1], Mc[:3, 2], Mc[:3, 3] = (dc[0], dc[1], 0), (-dc[1], dc[0], 0), (0, 0, 1), (-8.5, -66, 83)
    cl = cut(union([cyl(2.8, -2.5, 2.5), box(9.5, 1.6, 5, 0, (5.6, 0, 0)), box(2.4, 9.6, 5, 0.3, (9.2, 3.2, 0))]), [cyl(1.8, -5, 5, n=14), cyl(1.05, 0, 20, n=12).rotate((0, 90, 0)).translate((0, 5.0, 0)), cyl(22.9, -9, 9, n=44).transform(np.linalg.inv(Mc)[:3] @ at(AX, -AS, 83))])
    b.add("clip", "Oxygen valve cable clip", "Holds the sensor cable against the motor so it cannot shake loose.", SS, one(cl).transform(Mc[:3]), (-20, -150, 166), ["motor_case", "lead"])
    b.screws("clip_screw", "Oxygen valve cable clip screw", "Holds the cable clip on the motor housing.", 2, 5, "socket", [(Mc @ [8.0, 5.0, 0, 1])[:3]], -Mc[:3, 0], (-36, -158, 166), ["clip"])
    global BOSS_MOV; BOSS_MOV = (bin_, bout)
    return b.P

# ================================================================== MAIN METHANE VALVE
MFV_ORG = (-170.0, -132.0, 268.0)
# sizes that src/why/valves.py quotes
INLET_R = 14.4                                                       # oxygen valve: bore through which the seat goes in from the inlet side
BALL_R, BALL_BORE_R, OPEN_DEG = 17.0, 10.5, 60.0                     # oxygen valve: ball, its passage, shown opening (90 = fully open)
SHAFT_R, COLLAR_R = 6.0, 8.0
SEAT_R, STEM_R, CYL_R = 9.5, 4.5, 22.0                               # methane valve: hole in the seat, stem, cylinder bore
SPRING_OUT, SPRING_IN = (3.3, 4.0), (2.4, 5.2)                       # wire, turns
BYPASS_LIFT, SCREW_RISE = 3.4, 2.8
LIFT = 5.0                                                           # how far the disc stands off its seat in the display
def _mfv():
    b = Bag("vf_", MFV_ORG, (-55, -45, 0)); S = lambda s, sp=0: FRONT @ at(0, 0, s) @ rz(sp); e = lambda k: (0, -k, 0); P = lambda r, a, s: (r * math.cos(math.radians(a)), -s, r * math.sin(math.radians(a)))
    pin, pout, pad = local(L.PORTS["MFV_IN"], MFV_ORG), local(L.PORTS["MFV_OUT"], MFV_ORG), local(L.PADS["MFV"], MFV_ORG); fs = flange_size(22); pd = pad["dir"]; tie = [30 + 60 * i for i in range(6)]; RT = 28.2; lift = LIFT
    # ---- printed body: S-shaped passage round a wall that carries the seat
    out = melt([(d_cap((0, 3, -11), (0, 1, 11), 16.5), 0), (d_cap((0, -4, 0), (0, -25, 0), 19.8, 19.2), 7), (d_cyl((0, 0, -30), (0, 0, 30), 13.0, 0.5), 5), (d_cap((0, 4, 0), tuple(pd * 21), 14, 15), 6), (d_cyl((0, -28.6, 0), (0, -33.4, 0), 25.5, 1.0), 4)]
               + [(d_cyl(P(RT, a, 28), P(RT, a, 34.8), 4.9, 1.0), 4) for a in tie] + [(d_cap(P(19, a, 7), P(26.5, a, 31), 1.5, 2.4), 4) for a in tie] + [(d_cap((19.2 * math.sin(t), -13 + 7 * math.cos(t), 19.2 * math.cos(t)), (19.2 * math.sin(t + .28), -13 + 7 * math.cos(t + .28), 19.2 * math.cos(t + .28)), 1.3), 1.8) for t in np.arange(0, 6.2, .28)],
               (-36, -37, -31, 36, 30, 31))
    out = cut(out, [keepout(fs, 0), box(200, 200, 60, 0, (0, 0, 56.2)), box(200, 200, 60, 0, (0, 0, -56.2)), F(cyl(60, 34, 60)), pad_clear(pad)])
    bs = (np.array([-27.5, 0, 23.4]), np.array([-1.0, 0, 0])), (np.array([-19.6, 19.6, -23.4]), unit([-1, 1, 0]))
    out = union([out, port_flange(pin), port_flange(pout), pad_body(pad, 14)] + [put(cyl(2.7, -15, 0.5), q, d) for q, d in bs] + [boss_add(q, d, 6, 1.5) for q, d in bs])
    down = union([F(cyl(9.5, -6, 10)), Manifold.sphere(9.5, 32).translate((0, 6, 0)), cyl(9.5, -13, 0).translate((0, 6, 0)), Manifold.batch_hull([cyl(9.5, -13.2, -13).translate((0, 6, 0)), cyl(11, -27, -26.8)]), cyl(11, -33, -26.9)])
    guard = union([F(cyl(12.0, -30, 7.9)), cyl(11.9, -30, 0).translate((0, 6, 0)), Manifold.sphere(12.0, 32).translate((0, 6, 0))])
    up_ = Manifold.batch_hull([cyl(11, 20.4, 20.6), Manifold.sphere(1, 32).scale((14.0, 10, 9.5)).translate((0, -14, 8.2))]) - guard - box(60, 40, 10, 0, (0, -34, 23.3))
    body = cut(out, [down, up_, cyl(11, 20.4, 33), F(cyl(15.0, 8, 24.5)), F(cyl(16.9, 24, 40)), F(cyl(12.5, 5.5, 9))] + pad_holes(pad) + [tapped(5, 5, P(RT, a, 34), (0, -1, 0)) for a in tie] + [boss_cut(q, d, 6, 18) for q, d in bs])
    b.add("body", "Main methane valve body", "Printed pressure body with a bent passage: the methane has to go through the round seat in its middle.", N625, one(body), (0, 0, 0), tol=0.045)
    b.add("seat", "Methane valve seat ring", "Hard ring screwed into the body; the disc closes against it.", K500, F(cut(rev([(8, 5.5), (12.0, 5.5), (12.5, 6), (12.5, 9.2), (12.2, 9.5), (8, 9.5)], 36), [cyl(SEAT_R, 0, 20), ring(10.3, 11.7, 8.0, 12)])), e(18), ["body"])
    b.add("seat_soft", "Methane valve soft seat insert", "Soft ring in the seat that makes the closed valve tight.", PTFE, F(rev([(10.3, 8), (11.7, 8), (11.7, 9.6), (11.4, 9.85), (10.6, 9.85), (10.3, 9.6)], 36)), e(24), ["seat"])
    q = lift; nose = [(0, 3.2), (1.6, 3.4), (3.2, 4.4), (5.0, 6.0), (7.0, 8.0), (8.3, 9.0), (9.0, 9.9), (12.0, 9.9), (12.4, 10.3), (12.4, 12.4), (11.8, 13.0), (8.0, 13.8), (5.8, 15.2), (4.8, 17.4), (4.5, 19)]
    b.add("poppet", "Methane valve disc and stem", "Round disc on a long stem; lifted off its seat it lets the methane pass.", N718, F(rev([(r, z + q) for r, z in nose] + [(STEM_R, 43 + q), (3.5, 43 + q), (3.5, 53 + q), (3.2, 53.4 + q), (2.0, 53.4 + q), (2.0, 63.2 + q), (1.7, 63.5 + q), (0, 63.5 + q)], 20)), e(44), ["piston"])
    # ---- bonnet = floor of the cylinder
    lobed = lambda r0, s0, s1, rl: union([rev([(0, s0), (r0 - .5, s0), (r0, s0 + .5), (r0, s1 - .5), (r0 - .5, s1), (0, s1)], 44)] + [Manifold.batch_hull([cyl(rl - .5, s0, s1, n=16).translate(tuple(polar(RT, a))), cyl(rl, s0 + .5, s1 - .5, n=16).translate(tuple(polar(RT, a))), box(10, 13, s1 - s0 - 1, 0, (18, 0, (s0 + s1) / 2)).rotate((0, 0, a))]) for a in tie])
    bon = cut(union([rev([(0, 24.5), (16.4, 24.5), (16.9, 25), (16.9, 34.2), (0, 34.2)], 44), lobed(26.2, 34, 39, 4.9), rev([(0, 38), (22, 38), (22, 40.8), (21.6, 41.2), (12.5, 41.2), (11, 42), (0, 42)], 44)]),
              [cyl(4.9, 0, 50), cyl(7.0, 25.8, 35), cyl(8.2, 30.6, 50), ring(18.4, 20.4, 33, 35.2), ring(20.6, 23, 39.4, 40.6)] + [t.rotate((0, 90, 0)).rotate((0, 0, a)).translate((0, 0, 36.6)) for a, rr in ((300, 2.2), (120, 2.0)) for t in (cyl(0.9, 5, 40), cyl(rr, 21, 40), cyl(6, 26.0, 40))] + [cyl(2.68, 30, 45, n=14).translate(tuple(polar(RT, a))) for a in tie])
    b.add("bonnet", "Methane valve stem housing", "Closes the body, guides the stem and is at the same time the floor of the gas cylinder.", N718, F(one(bon)), e(58), ["body"])
    b.add("bonnet_seal", "Methane valve housing seal ring", "Plated metal ring squeezed between body and stem housing.", SIL, F(ring(18.4, 20.4, 34, 35.2)), e(50), ["body", "bonnet"])
    b.add("bush", "Methane valve stem guide", "Carbon sleeve in which the stem slides.", CARB, F(rev([(3, 25.8), (7, 25.8), (7, 30.3), (6.7, 30.6), (3, 30.6)], 20) - cyl(4.5, 0, 50)), e(68), ["bonnet", "poppet"])
    for i, (z, nm, w) in enumerate(((30.6, "inner stem seal", "Soft lip that stops the methane from following the stem."), (37.6, "outer stem seal", "Soft lip that keeps the working gas of the cylinder away from the methane."))):
        b.add(f"lip{i+1}", f"Methane valve {nm}", w, PTFE, ("lipm", lambda: lip_seal(4.5, 8.2, 2.7), S(z)), e(76 + 12 * i), ["bonnet", "poppet"]); b.add(f"lip_spring{i+1}", f"Methane valve {nm} spring", "Wire ring that keeps the soft lip pressed on the stem.", SS, ("lspm", lambda: seal_spring(4.5, 8.2, 2.7, 20), S(z)), e(73 + 12 * i), [f"lip{i+1}"])
    b.add("lantern", "Methane valve drain ring", "Perforated ring between the seals; anything that weeps past is led away here.", SS, F(one(cut(rev([(3, 33.3), (8.2, 33.3), (8.2, 35.2), (7.0, 35.6), (7.0, 37.0), (7.6, 37.2), (8.2, 37.3), (8.2, 37.6), (3, 37.6)], 36), [cyl(5.0, 0, 50)] + [cyl(0.8, 0, 12, n=10).rotate((90, 0, 90 * i)).translate((0, 0, 36.3)) for i in range(4)]))), e(82), ["lip1", "lip2"])
    b.add("gland", "Methane valve seal nut", "Threaded ring that holds the pack of seals in place.", SS, F(cut(ring(4.8, 8.2, 40.3, 42), [cyl(0.8, 41, 45, n=16).translate(tuple(polar(6.5, 45 + 90 * i))) for i in range(4)])), e(96), ["bonnet", "lip2"])
    b.add("drain", "Methane valve drain stub", "Leads any methane that weeps past the stem seal safely away.", SS, ("drain", drain_stub, place_matrix(P(26, 300, 36.6), P(1, 300, 0))), (13, -58, -24), ["bonnet"])
    b.add("purge_plug", "Methane valve purge port plug", "Closes the port through which dry gas can be blown over the stem seals.", A286, put(ccyl(1.98, -4, 2, 0.2) + (prism(np.array([polar(4.4, 60 * i)[:2] for i in range(6)]), 1, 4.4) ^ ccyl(4.3, 1, 4.4, 0.4)), P(26, 120, 36.6), P(1, 120, 0)), (-13, -58, 24), ["bonnet"])
    # ---- gas cylinder
    B0, B1 = 39.0, 70.0
    bar = union([rev([(0, B0), (25.4, B0), (25.4, B0 + 2.6), (24.2, B0 + 3.4), (24.2, B1 - 3.4), (25.4, B1 - 2.6), (25.4, B1), (0, B1)], 44)] + [rev([(20, z - 1.5), (24.1, z - 1.5), (25.4, z - .5), (25.4, z + .5), (24.1, z + 1.5), (20, z + 1.5)], 44) for z in (47.5, 52.5, 57.5, 62.5)] + [F(box(8, 24, 21, 1.0, (0, 0, 0))).transform(np.eye(4)[:3]) if False else box(8.6, 21, 24, 0.8, (-23.7, 0, 54.4))])
    bar = cut(bar, [cyl(CYL_R, 30, 80), cyl(1.2, 0, 40).rotate((0, -90, 0)).translate((0, 0, 45.2)), ring(2.2, 3.6, 0, 1.0).rotate((0, 90, 0)).translate((-28.0, 0, 45.2)), cyl(1.2, 0, 40).rotate((0, 90, 0)).rotate((0, 0, 90)).translate((0, 0, 66)) if False else cyl(.01, 0, .01)] + [cyl(1.52, 0, 5.0).rotate((0, 90, 0)).translate((-28.05, y, z)) for y in (-7.6, 7.6) for z in (47.0, 62.8)])
    b.add("cylinder", "Methane valve gas cylinder", "Ribbed cylinder in which gas pressure pushes the piston and opens the valve.", CLR, F(one(bar)), e(112), ["bonnet"])
    for k, (z, n1) in enumerate(((39.0, "rear"), (69.0, "front"))): b.add(f"oring{k+1}", f"Methane valve cylinder {n1} seal", "Soft ring that keeps the working gas inside the cylinder.", PTFE, F(torus(22.0 if False else 21.2, 0.8, 0, n=44) if False else ring(20.6, 22, 39.4, 40.6) if k == 0 else ring(20.6, 22, 66.6, 68)), e(100 if k == 0 else 168), ["cylinder"])
    p0 = 43 + q; pis = cut(rev([(0, p0), (20.9, p0), (21.6, p0 + .7), (21.6, p0 + 1.5), (19.4, p0 + 1.5), (19.4, p0 + 4.0), (21.6, p0 + 4.0), (21.6, p0 + 5.4), (20.3, p0 + 5.4), (20.3, p0 + 8.0), (21.6, p0 + 8.0), (21.6, p0 + 9.2), (21.0, p0 + 9.8), (19.2, p0 + 9.8), (18.9, p0 + 9.4), (18.9, p0 + 5.6), (18.3, p0 + 5.0), (13.2, p0 + 5.0), (13.0, p0 + 5.2), (13.0, p0 + 6.6), (12.6, p0 + 7.0), (12.2, p0 + 6.6), (12.2, p0 + 5.0), (7.5, p0 + 5), (7.0, p0 + 5.6), (0, p0 + 5.6)], 44), [cyl(3.5, 0, 90)] + [cyl(1.6, p0 - 1, p0 + 1.6, n=14).translate(tuple(polar(15, 120 * i))) for i in range(3)])
    b.add("piston", "Methane valve piston", "Gas pushes on it from behind, the springs from the front.", CLR, F(one(pis)), e(130), [])
    b.add("piston_seal", "Methane valve piston seal", "Soft ring that slides in the cylinder and holds the gas.", PTFE, F(rev([(19.4, p0 + 1.5), (21.5, p0 + 1.5), (22, p0 + 2.0), (22, p0 + 3.5), (21.5, p0 + 4), (19.4, p0 + 4)], 44)), e(123), ["piston", "cylinder"])
    b.add("piston_guide", "Methane valve piston guide ring", "Slippery ring that keeps the piston straight in the cylinder.", CARB, F(rev([(20.3, p0 + 5.4), (22, p0 + 5.4), (22, p0 + 8), (20.3, p0 + 8)], 44) - box(40, 0.8, 200, 0, (20, 0, 0))), e(137), ["piston", "cylinder"])
    b.add("piston_nut", "Methane valve piston nut", "Holds the piston on the end of the stem.", A286, F(cut(prism(np.array([polar(6.4, 60 * i)[:2] for i in range(6)]), p0 + 5.6, p0 + 9.6) ^ rev([(0, p0 + 5.6), (6.2, p0 + 5.6), (6.2, p0 + 9.0), (5.4, p0 + 9.6), (0, p0 + 9.6)], 20), [cyl(3.5, 0, 90)])), e(146), ["piston", "poppet"])
    zc = 73.0
    b.add("spring_out", "Methane valve outer spring", "Strong spring that closes the valve as soon as the gas pressure is gone.", SS, F(spring(16.0, SPRING_OUT[0], p0 + 5, zc, SPRING_OUT[1], 1, 14, 8)), e(156), ["piston", "cap"]); b.add("spring_in", "Methane valve inner spring", "Second spring wound the other way; the valve still closes if one spring breaks.", SS, F(spring(10.6, SPRING_IN[0], p0 + 5, zc, SPRING_IN[1], -1, 14, 8)), e(162), ["piston", "cap"])
    cap = cut(union([lobed(25.6, 70, 74.6, 4.9), rev([(0, 65.4), (21.6, 65.4), (22, 65.8), (22, 72), (22.6, 74.6), (21.6, 76.4), (20, 77.2), (10.5, 77.2), (9.8, 77.9), (0, 77.9)], 44)] + [box(12.6, 1.8, 3.0, 0, (16.2, 0, 77.0)).rotate((0, 0, 60 * i)) for i in range(6)]),
              [rev([(0, 60), (20, 60), (20, 72.4), (19.4, zc), (0, zc)], 44), ring(20.6, 23, 66.6, 68), cyl(4.0, 60, 90), cyl(1.1, 60, 90).translate((12.56, 7.25, 0)), cyl(2.5, 75.0, 90).translate((12.56, 7.25, 0))] + [cyl(2.68, 60, 90, n=14).translate(tuple(polar(RT, a))) for a in tie] + [cyl(5.1, 74.6, 90, n=20).translate(tuple(polar(RT, a))) for a in tie] + [rounded([tuple(polar(12.0, c + w)[:2]) for w in (-17, 0, 17)] + [tuple(polar(19.6, c + w)[:2]) for w in (22, 11, 0, -11, -22)], 1.2).extrude(9).translate((0, 0, 75.4)).simplify(0.1) for c in (90, 150, 210, 270, 330)])
    b.add("cap", "Methane valve cylinder cap", "Closes the cylinder and carries the push of the springs.", TI, F(one(cap)), e(176), ["cylinder"]); b.add("vent", "Methane valve breather", "Porous plug through which the spring side breathes, keeping dirt out.", CARB, F(union([cyl(2.5, 75.0, 77.6), cyl(1.1, 73.2, 76)]).translate((12.56, 7.25, 0))), e(196), ["cap"])
    b.screws("tie", "Methane valve tie bolt", "Long bolt that clamps cap, cylinder and stem housing to the body.", 5, 45, "twelve", [P(RT, a, 74.6) for a in tie], (0, -1, 0), e(210), ["cap"], True)
    for i in range(3): p_, q_ = P(RT, tie[2 * i], 74.6), P(RT, tie[2 * i + 1], 74.6); b.add(f"wire{i+1}", f"Methane valve safety wire {i+1}", "Twisted wire that stops two bolts from working loose.", SST, ("lw28", lambda: lock_wire(RT), wire_matrix(p_, q_, (0, -1, 0), 1.75)), e(218), [f"tie{2*i+1}", f"tie{2*i+2}"])
    # position switch
    mz = 60.0 + q; b.add("pos_magnet", "Methane valve position magnet", "Moves with the stem and tells the switch where the disc is.", MAG, F(cut(rev([(0, mz), (4.7, mz), (5.2, mz + .5), (5.2, mz + 2.2), (4.7, mz + 2.7), (0, mz + 2.7)], 20), [cyl(2.0, 0, 90)])), e(150), ["poppet"])
    sw = cut(union([cyl(4.0, 71.2, 79), ccyl(2.6, 69.4, 72, 0.4), prism(np.array([polar(7.2, 60 * i + 10)[:2] for i in range(6)]), 77.9, 80.4) ^ rev([(0, 77.9), (7.0, 77.9), (7.0, 80.0), (6.6, 80.4), (0, 80.4)], 20), ccyl(5.0, 80, 82.4, 0.5)]), []); sw = sw + ccyl(2.1, 0, 10.0, .3).rotate((-90, 0, 0)).translate((0, 0, 80.1)) - cyl(1.4, 5, 11, n=14).rotate((-90, 0, 0)).translate((0, 0, 80.1)) - box(30, 30, 10, 0, (0, 0, 87.4))
    b.add("switch", "Methane valve position switch", "Closes a contact when the magnet on the stem comes near: valve open.", SS, F(one(sw)), e(236), ["cap"])
    # ---- solenoid pilot valve on the outer side; its axis is upright at (cx, -54)
    cx, cs = -38.0, 54.4; T = lambda m: m.translate((cx, -cs, 0)); O = lambda k=0, z=0: (-k, -150, z)
    blk = cut(box(20, 24, 19.4, 0.9, (cx, -cs, -0.1)), [T(cyl(3.4, 3.5, 12)), T(cyl(4.4, 6.0, 12)), T(cyl(0.8, -1.8, 4)), put(cyl(0.9, 0, 12.2), (cx, -45.2, 0), (1, 0, 0)), put(cyl(0.9, -0.6, 7.6), (cx, -45.2, 0), (0, -6.4, 4.4)), put(cyl(0.9, -0.8, 13), (cx, -cs, -1), (0, -1, 0)), put(cyl(2.2, 7, 13), (cx, -cs, -1), (0, -1, 0))]
              + [put(cyl(1.68, -1, 25, n=14), (-48.1, -s, z), (1, 0, 0)) for s in (47.0, 62.8) for z in (-7.6, 7.6)] + [put(cyl(3.1, -1, 3.4, n=20), (-48.1, -s, z), (1, 0, 0)) for s in (47.0, 62.8) for z in (-7.6, 7.6)])
    b.add("pilot_block", "Methane valve pilot block", "Small drilled block that leads working gas to the cylinder or lets it out.", CLR, one(blk), O(34), ["cylinder"]); b.add("pilot_oring", "Methane valve pilot block seal", "Soft ring round the gas hole between block and cylinder.", PTFE, F(ring(2.2, 3.6, 0, 1.0).rotate((0, 90, 0)).translate((-28.0, 0, 45.2))), O(16), ["pilot_block", "cylinder"])
    b.screws("pilot_screw", "Methane valve pilot block screw", "Holds the pilot block on the cylinder.", 3, 21, "socket", [(-44.7, -s, z) for s in (47.0, 62.8) for z in (-7.6, 7.6)], (-1, 0, 0), O(62), ["pilot_block"])
    b.add("pilot_plunger", "Methane valve pilot plunger", "Iron pin pulled up by the coil; it opens the way for the working gas.", MAG, T(cut(rev([(0, 6.1), (1.6, 6.1), (2.0, 6.7), (3.38, 7.1), (3.38, 23.7), (3.0, 24.1), (0, 24.1)], 20), [cyl(1.9, 17.0, 30)])), O(34, 26)); b.add("pilot_seat", "Methane valve pilot seat pad", "Soft tip that closes the small gas hole.", PTFE, T(cyl(1.6, 5.0, 6.1)), O(34, 18), ["pilot_plunger"])
    b.add("pilot_spring", "Methane valve pilot spring", "Pushes the plunger back down when the current is off.", SS, T(spring(1.35, 0.7, 17.0, 24.4, 6, 1, 10, 6)), O(34, 34), ["pilot_plunger", "pilot_core"])
    b.add("pilot_core", "Methane valve pilot coil core", "Fixed iron core that turns into a magnet when current flows.", MAG, T(rev([(0, 24.4), (3.0, 24.4), (3.4, 24.8), (3.4, 41.5), (3.1, 41.8), (0, 41.8)], 20) - cyl(0.8, 20, 50)), O(34, 58), ["pilot_tube"])
    b.add("pilot_tube", "Methane valve pilot guide tube", "Thin tube that guides the plunger and holds the gas pressure.", SS, T(rev([(3, 6.0), (4.4, 6.0), (4.4, 9.6), (6.2, 9.6), (6.2, 10.6), (3.9, 10.6), (3.9, 36.4), (3, 36.4)], 20) - cyl(3.4, 0, 60)), O(34, 44), ["pilot_block"])
    b.add("pilot_bobbin", "Methane valve pilot spool", "Insulating spool on which the copper wire is wound.", PTFE, T(rev([(3, 11.6), (8.6, 11.6), (8.6, 12.6), (4.6, 12.6), (4.6, 33.4), (8.6, 33.4), (8.6, 34.4), (3, 34.4)], 36) - cyl(3.9, 0, 60)), O(34, 72), ["pilot_tube"])
    N = 8; dz = 20.8 / N; pr = [(4.6, 12.6)] + [p for i in range(N) for p in ((7.6, 12.6 + dz * i + 0.02), (8.3, 12.6 + dz * (i + .3)), (8.3, 12.6 + dz * (i + .7)))] + [(4.6, 33.4)]; b.add("pilot_coil", "Methane valve pilot coil", "Copper winding; current through it lifts the plunger.", CU, T(rev(pr, 24) - cyl(4.6, 0, 60)), O(34, 88), ["pilot_bobbin"])
    case = cut(rev([(0, 10.6), (9.7, 10.6), (10.0, 10.9), (10.0, 35.4), (9.4, 36.4), (0, 36.4)], 36), [cyl(8.6, 9, 34.4), cyl(3.9, 0, 60)] + [ring(9.3, 12, z, z + 1.3) for z in (16, 22)] + [box(3, 9, 4, 0.2, (-9.5, 0, 31.2))]); b.add("pilot_case", "Methane valve pilot coil case", "Iron cup that closes the magnetic circuit round the coil.", MAG, T(one(case)), O(34, 104), ["pilot_tube", "pilot_bobbin"])
    b.add("pilot_plate", "Methane valve pilot coil end plate", "Iron plate under the coil; it completes the magnetic circuit with the cup above it.", MAG, T(cut(cyl(8.6, 10.6, 11.6), [cyl(3.9, 0, 60)])), O(34, 66), ["pilot_case", "pilot_tube"])
    b.add("pilot_nut", "Methane valve pilot nut", "Holds coil and case on the guide tube.", A286, T(cut(prism(np.array([polar(6.6, 60 * i + 15)[:2] for i in range(6)]), 36.4, 39.6) ^ rev([(0, 36.4), (6.4, 36.4), (6.4, 39.0), (5.8, 39.6), (0, 39.6)], 20), [cyl(3.4, 0, 60)])), O(34, 118), ["pilot_case", "pilot_core"])
    jb = cut(box(13.4, 14, 15, 0.8, (-16.4, 0, 27.5)), [cyl(10.0, 0, 60), box(3, 9, 4, 0.2, (-9.5, 0, 31.2)), box(9.6, 11, 9.4, 0.3, (-16.2, 0, 26.7)), cyl(3.4, 30, 40).translate((-16.4, 0, 0))] + con_taps(13, at(-16.4, 0, 35))); gl = put(cut(ccyl(3.0, 0, 5.5, .3), [cyl(1.4, -5, 9)]), (-15, -7, 25), (0, -1, 0)); jb = cut(jb + gl, [put(cyl(1.4, -5, 9), (-15, -7, 25), (0, -1, 0))])
    b.add("pilot_box", "Methane valve terminal box", "Small box where the wires of coil and switch meet the cable socket.", BLK, T(one(jb)), O(70, 104), ["pilot_case"]); add_connector(b, "plug", "Methane valve cable socket", "the pilot coil and the switch", 4.2, 10.5, 13, at(cx - 16.4, -cs, 35), O(70, 130), ["pilot_box"], "con4")
    fit = cut(union([ccyl(2.18, -4.5, 1, .3), prism(np.array([polar(5.0, 60 * i)[:2] for i in range(6)]), 0, 4.2) ^ ccyl(4.9, 0, 4.2, .5), ccyl(3.1, 4, 7, .3), rev([(0, 6.8), (2.2, 6.8), (2.2, 8.4), (2.8, 9), (2.8, 10), (2.2, 10.6), (2.2, 12.5), (0, 12.5)], 20)]), [cyl(0.9, -6, 20)]); b.add("supply", "Methane valve gas supply stub", "Here the working gas for the actuator arrives.", SS, put(fit, (cx, -cs - 12, -1), (0, -1, 0)), (-34, -186, 0), ["pilot_block"])
    b.add("muffler", "Methane valve exhaust silencer", "Porous plug that lets the used working gas out quietly.", CARB, T(rev([(3.4, 39.6), (4.6, 39.6), (5.0, 40.0), (5.0, 45.0), (4.0, 46.2), (0, 46.2), (0, 42.6), (3.4, 42.6)], 20)), O(34, 134), ["pilot_core", "pilot_nut"])
    c = path([(0, -80.1, 6.0), (0, -80.1, 16), (-15, -80.1, 24), (cx - 8, -78.6, 25), (cx - 15, -72, 25), (cx - 15, -cs - 8.0, 25)], [5, 10, 5, 4]); b.add("lead", "Methane valve switch cable", "Carries the signal of the position switch to the terminal box.", "Braided stainless sleeve", sweep(c, 1.4, 13), (-34, -210, 60), ["switch", "pilot_box"])
    global BOSS_MFV; BOSS_MFV = bs
    return b.P

# ================================================================== TURBINE BYPASS VALVE
TBV_ORG = (84.0, 176.0, 236.0)
def _tbv():
    b = Bag("vb_", TBV_ORG, (10, 60, 0)); W14 = 14.0; u = lambda k, y=0: (0, y, k); cor = [(11.6 * x, 11.6 * y) for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    pin, pout, pad = local(L.PORTS["TBV_IN"], TBV_ORG), local(L.PORTS["TBV_OUT"], TBV_ORG), local(L.PADS["TBV"], TBV_ORG); fs = flange_size(16); X = lambda m: m.rotate((0, 90, 0))
    sq = lambda a, c, z0, z1: prism([(a, a - c), (a - c, a), (c - a, a), (-a, a - c), (-a, c - a), (c - a, -a), (a - c, -a), (a, c - a)], z0, z1)
    lift = BYPASS_LIFT
    # ---- body
    out = melt([(d_cap((-22, 0, 0), (-8, 0, -7.5), 10.4, 10.6), 0), (d_cap((22, 0, 0), (6, 0, 6), 10.4, 10.2), 0), (d_cyl((0, 0, -17), (0, 0, 14), 13.2, 3), 4), (d_cyl((-30, 0, 0), (30, 0, 0), 9.6, .4), 3), (d_box((0, 0, 12.8), (14.9, 14.9, 2.8), 1.2), 3), (d_cap((0, 0, 0), (0, -14, 0), 12, 12), 5), (d_cyl((0, 0, -18), (0, 0, -21), 7.5, 1), 3)]
               + [(d_cyl((-1.3, 0, 0), (1.3, 0, 0), 17.0, .9), 2.0), (d_cyl((-10.2, 0, -3), (-7.8, 0, -3), 14.6, .9), 2.0), (d_cyl((7.8, 0, 0), (10.2, 0, 0), 14.6, .9), 2.0)], (-31, -26, -23, 31, 19, 17), 1.4, 2000)
    kr = X(ring(fs["od_tube"] / 2 + 1.7, 21, 18.6, 23.4)); out = cut(out, [kr, kr.mirror((1, 0, 0)), box(60, 100, 100, 0, (53.4, 0, 0)) - X(cyl(9.6, 0, 25)), box(60, 100, 100, 0, (-53.4, 0, 0)) - X(cyl(9.6, -25, 0)), box(100, 100, 20, 0, (0, 0, 25.6)), box(100, 100, 10, 0, (0, 0, -25.6)), pad_clear(pad)])
    dv = unit([0, .866025, .5]); bs = (np.array([-20.5, 0, 0]) + dv * 21.8, dv), (np.array([20.5, 0, 0]) + dv * 21.8, dv)
    out = union([out, port_flange(pin), port_flange(pout), pad_body(pad, 13)] + [put(cyl(2.6, -13, 0.5), q, d) for q, d in bs] + [boss_add(q, d, 6, 1.0) for q, d in bs])
    ci = path([(-20.5, 0, 0), (-19.5, 0, 0), (-8.5, 0, -10), (0, 0, -10)], [1.0, 8.0] if False else [2.5, 8.0]) if False else spline([(-20.5, 0, 0), (-14.5, 0, -5.2), (-7.5, 0, -9.6), (0, 0, -10)], 14, (1, 0, -.35), (1, 0, 0)); co = spline([(20.5, 0, 0), (14, 0, 5.0), (7, 0, 7.8), (0, 0, 8)], 14, (-1, 0, .4), (-1, 0, 0))
    body = cut(out, [X(cyl(8, -40, -19.5)), X(cyl(8, 19.5, 40)), sweep(ci, np.linspace(7.6, 6.6, 14), 32), sweep(co, np.linspace(7.4, 5.8, 14), 32), Manifold.sphere(6.7, 32).translate((0, 0, -10)), cyl(5.6, -10, 5), cyl(7.6, -0.5, 5), cyl(9.0, 2, 20), cyl(10.5, 13, 20), cyl(3.0, -30, -14), cyl(5.2, -21.6, -20)]
               + pad_holes(pad) + [tapped(3, 6.5, (x, y, 15.6), (0, 0, 1)) for x, y in cor] + [boss_cut(q, d, 6, 15.5) for q, d in bs])
    b.add("body", "Turbine bypass valve body", "Printed body that leads warm methane past the turbines when less power is wanted.", N625, one(body), (0, 0, 0), tol=0.04)
    b.add("seat", "Bypass valve seat ring", "Hard-wearing ring in which the shaped plug moves.", "Cobalt alloy 188", cut(rev([(4, -0.5), (7.2, -0.5), (7.6, -0.1), (7.6, 2.4), (7.2, 2.8), (4, 2.8)], 20), [cyl(5.6, -1, 5), cyl(5.6, 1.8, 2.81, 6.6)]), u(18), ["body"])
    k = lift; b.add("plug", "Bypass valve plug", "Shaped plug: the higher it is lifted, the more methane passes.", N718, rev([(0, -4.6 + k), (1.3, -4.4 + k), (2.6, -3.6 + k), (3.9, -2.0 + k), (4.8, 0 + k), (5.3, 1.7 + k), (6.7, 2.9 + k), (6.7, 4.0 + k), (6.2, 4.6 + k), (4.2, 5.2 + k), (3.3, 6.2 + k), (3, 7.6 + k), (3, 22.6), (2.6, 23), (0, 23)], 20) - cyl(1.5, 18, 30) - box(1.6, 20, 1.6, 0, (0, 0, 21.4)), u(30))
    bon = cut(union([rev([(0, 13), (10.1, 13), (10.5, 13.4), (10.5, 16), (0, 16)], 36), sq(14.6, 3.0, 15.6, 19.6), cyl(8.5, 19, 21.2)]), [cyl(3.4, 0, 30), cyl(5, 14, 30), cyl(6.2, 16.2, 30), ring(11.2, 12.6, 14, 16.6)] + [cyl(1.68, 0, 30, n=14).translate((x, y, 0)) for x, y in cor] + [box(1.7, 20, 2, 0, (0, 0, 21.4))])
    b.add("bonnet", "Bypass valve stem housing", "Closes the body and holds the guide and seal of the stem.", N718, one(bon), u(46), ["body"]); b.add("bonnet_seal", "Bypass valve housing seal ring", "Plated metal ring squeezed between body and stem housing.", SIL, ring(11.2, 12.6, 15.6, 16.6), u(38), ["body", "bonnet"])
    b.add("bush", "Bypass valve stem guide", "Carbon sleeve in which the stem slides.", CARB, ring(3, 5, 14, 16.2), u(54), ["bonnet", "plug"]); b.add("lip", "Bypass valve stem seal", "Soft lip that keeps the methane inside.", PTFE, lip_seal(3, 6.2, 2.6).translate((0, 0, 16.2)), u(60), ["bonnet", "plug"]); b.add("lip_spring", "Bypass valve stem seal spring", "Wire ring that keeps the soft lip pressed on the stem.", SS, seal_spring(3, 6.2, 2.6, 20).translate((0, 0, 16.2)), u(57), ["lip"])
    b.add("gland", "Bypass valve seal nut", "Threaded ring that holds the seal in place.", SS, cut(ring(3.3, 6.2, 18.8, 20.6), [cyl(.7, 19.6, 30, n=14).translate(tuple(polar(4.8, 90 * i + 45))) for i in range(4)]), u(66), ["bonnet", "lip"])
    b.add("key", "Bypass valve guide pin", "Slides in two slots so the stem can rise but not turn.", BRG, box(1.6, 13.0, 1.6, 0.2, (0, 0, 21.4)), u(74), ["plug"])
    # ---- motor
    lowb = cut(union([sq(14, 2.6, 19.6, 27.2)]), [cyl(8.5, 19, 21.2), cyl(3.5, 19, 30), cyl(7.4, 19, 23.4) ^ box(1.7, 20, 20, 0, (0, 0, 20)), cyl(9.0, 24.0, 30), cyl(12.5, 25.6, 30)] + [cyl(1.68, 0, 30, n=14).translate((x, y, 0)) for x, y in cor] + [box(30, 1.0, 1.0, 0, (0, y, 23.0)) .translate((0, 0, 0)) for y in (-14, 14)] + [box(1.0, 30, 1.0, 0, (x, 0, 23.0)) for x in (-14, 14)])
    b.add("motor_base", "Bypass valve motor base", "Lower motor plate; it holds the lower bearing and the slots for the guide pin.", BLK, one(lowb), u(88), ["bonnet"])
    pole = lambda: rotz(prism([(8.65, 0)] , 0, 1), 0) if False else None
    n8 = 8; slot = lambda i: rotz(prism([tuple(polar(8.95, 14.2)[:2])] + [tuple(polar(9.6, 13.2)[:2])] + [(9.6 * math.cos(math.radians(9.1)), 1.32)] + [(12.3, 1.32)] + [tuple(polar(12.37, x)[:2]) for x in (12, 22.5, 33)] + [rotpt((12.3, -1.32), 45), rotpt((9.48, -1.32), 45), tuple(polar(9.6, 31.8)[:2]), tuple(polar(8.95, 30.8)[:2])], 20, 50), 45 * i)
    tooth = [rotz(box(1.4, 0.46, 60, 0, (8.75, 0, 33)), 45 * i + j * 7.2 - 7.2) for i in range(n8) for j in (0.5, 1.5)]
    st = cut(sq(14, 2.6, 27.2, 39.8), [cyl(8.65, 0, 60, n=36)] + [slot(i) for i in range(n8)] + [rotz(box(3, 1.4, 60, 0, (9.0, 0, 33)), 22.5 + 45 * i) for i in range(n8)] + tooth + [cyl(1.68, 0, 60, n=14).translate((x, y, 0)) for x, y in cor] + [sq(15, 2.6, 28.6 + 2.8 * i, 29.1 + 2.8 * i) - sq(13.7, 2.6, 0, 60) for i in range(4)])
    b.add("stator", "Bypass valve motor core", "Stack of thin iron sheets with toothed poles; it pulls the rotor round step by step.", MAG, one(st), u(106), ["motor_base", "motor_top"])
    for i in range(n8): r_ = radial(45 * i); b.add(f"winding{i+1}", f"Bypass valve motor winding {i+1}", "Copper wire coil that magnetises one pole of the motor.", CU, ("windb", lambda: coil(2.66, 12.62, 0.85, 2.1, 3), at(0, 0, 33.5) @ place_matrix(r_ * 9.95, r_, 0, up=np.cross((0, 0, 1), r_))), (12 * r_[0], 12 * r_[1], 106), ["stator"])
    lead = SCREW_RISE; ls = union([thread(2.25, 3.0, lead, 23.0, 46.5, 1, 12, 7) ^ rev([(0, 23), (2.4, 23), (3.2, 23.8), (3.2, 45.7), (2.4, 46.5), (0, 46.5)], 14), cyl(1.5, 18.6, 24)]) - box(1.6, 20, 1.6, 0, (0, 0, 21.4)); b.add("screw", "Bypass valve lift screw", "Fine-threaded screw fixed to the plug; it rises when the nut inside the rotor turns.", BRG, one(ls), u(82), ["plug"])
    ng = thread(2.33, 3.08, lead, 22.0, 48.0, 1, 12, 7, phase=-(23.0 - 22.0) / lead * 360.0 % 360); nu = rev([(0, 24.2), (5.2, 24.2), (5.5, 24.5), (5.5, 27.0), (6.2, 27.0), (6.2, 28.0), (5.5, 28.0), (5.5, 42.6), (5.2, 42.9), (0, 42.9)], 20) - ng
    b.add("nut", "Bypass valve rotor nut", "Threaded sleeve that turns with the rotor and lifts the screw.", "Copper alloy (GRCop-42)", one(nu), u(122))
    cup = lambda ph, z0: cut(cyl(8.45, z0, z0 + 4.6, n=44), [cyl(5.5, -1, 60)] + [rotz(box(1.0, 0.46, 60, 0, (8.5, 0, 28)), 7.2 * i + ph) for i in range(50)])
    b.add("rotor_a", "Bypass valve lower toothed rotor", "Fine-toothed iron ring that lines up with the magnetised poles.", MAG, ("cup", lambda: cup(0, 0), at(0, 0, 28.4)), u(112), ["nut", "rotor_mag"]); b.add("rotor_b", "Bypass valve upper toothed rotor", "Second toothed ring, shifted by half a tooth for finer steps.", MAG, ("cup", lambda: cup(0, 0), at(0, 0, 34.6) @ rz(3.6)), u(132), ["nut", "rotor_mag"]); b.add("rotor_mag", "Bypass valve rotor magnet", "Flat ring magnet that makes one toothed ring a north pole and the other a south pole.", MAG, ring(5.5, 7.6, 33.0, 34.6), u(122), ["nut"])
    add_bearing(b, "brg_a", "Bypass valve lower motor bearing", 5.5, 9.0, 2.9, 10, at(0, 0, 24.05), u(98), inner_t=["nut"], outer_t=["motor_base"]); add_bearing(b, "brg_b", "Bypass valve upper motor bearing", 5.5, 9.0, 2.9, 10, at(0, 0, 40.1), u(142), inner_t=["nut"], outer_t=["motor_top"])
    top = cut(union([sq(14, 2.6, 39.8, 46), rev([(0, 45.5), (8.6, 45.5), (8.6, 47), (8.1, 47.5), (0, 47.5)], 36)]), [cyl(9, 30, 43.0), cyl(12.5, 30, 41.4), cyl(4.4, 30, 50), cyl(7.0, 46.2, 50)] + [cyl(1.68, 0, 60, n=14).translate((x, y, 0)) for x, y in cor] + [cyl(3.0, 45.2, 60, n=16).translate((x, y, 0)) for x, y in cor] + [box(30, 1, 1, 0, (0, y, 42.6)) for y in (-14, 14)] + [box(1, 30, 1, 0, (x, 0, 42.6)) for x in (-14, 14)] + [box(9, 10, 2.4, 0, (0, 12, 41.2 - 0.0))])
    b.add("motor_top", "Bypass valve motor top plate", "Upper motor plate with the upper bearing.", BLK, one(top), u(160)); b.screws("motor_bolt", "Bypass valve long motor screw", "Clamps motor and stem housing to the valve body.", 3, 35, "socket", [(x, y, 45.2) for x, y in cor], (0, 0, 1), u(180), ["motor_top"])
    dome = cut(rev([(0, 46.2), (7.0, 46.2), (7.0, 49.6), (6.4, 51.2), (5.0, 52.2), (0, 52.2)], 20), [cyl(4.6, 40, 50.8)] + [rotz(box(3, 1.0, 5, 0, (7.6, 0, 49.4)), 30 * i) for i in range(12)]); b.add("top_cap", "Bypass valve screw cap", "Covers the upper end of the lift screw.", CLR, one(dome), u(176), ["motor_top"])
    # ---- terminal box and socket at the back
    tb = cut(box(17, 9.4, 15, 0.8, (0, 18.7, 36.2)), [box(13.5, 9.4, 11.5, .4, (0, 16.9 + .2, 36.2)), box(9, 4, 2.4, 0, (0, 14.0, 41.2))] + [box(1.0, 9, 20, 0, (x, 19, 36)) for x in (-8.7, 8.7)] + [put(cyl(3.4, -4, 1), (0, 23.4, 36.2), (0, 1, 0))] + con_taps(13, at(0, 23.4, 36.2) @ place_matrix((0, 0, 0), (0, 1, 0)))); b.add("term_box", "Bypass valve terminal box", "Small box where the motor wires meet the cable socket.", BLK, one(tb), (0, 40, 120), ["stator"])
    add_connector(b, "sock", "Bypass valve cable socket", "the bypass valve motor", 4.2, 10.5, 13, at(0, 23.4, 36.2) @ place_matrix((0, 0, 0), (0, 1, 0)), (0, 62, 120), ["term_box"], "con4")
    pb = cut(box(11, 0.9, 9.6, .1, (0, 14.0 + 0.45, 36.0)), []); b.add("term_board", "Bypass valve wire board", "Small board that joins the motor wires to the socket.", PCB, pb, (0, 30, 120), ["stator"])
    cp = cut(union([cyl(2.98, -20.6, -15.5), prism(np.array([polar(6.2, 60 * i)[:2] for i in range(6)]), -26.2, -21.6) ^ ccyl(6.0, -26.2, -21.6, .5), ccyl(6.6, -21.8, -20.6, .2)]), [cyl(2.4, -27, -24.5)]); b.add("bottom_plug", "Bypass valve cleaning plug", "Closes the opening through which chips are flushed out of the body.", A286, one(cp), u(-34), ["bottom_seal"]); b.add("bottom_seal", "Bypass valve plug washer", "Soft-plated washer under the cleaning plug.", SIL, ring(3.4, 5.2, -20.6, -20.0), u(-20), ["body"])
    global BOSS_TBV; BOSS_TBV = bs
    return b.P
def rotpt(p, deg): a = math.radians(deg); return (p[0] * math.cos(a) - p[1] * math.sin(a), p[0] * math.sin(a) + p[1] * math.cos(a))

def build(): return _mov() + _mfv() + _tbv()

# ------------------------------------------------------------------ for the leak test and the wiring
def _w(org, q): return tuple(float(a + b) for a, b in zip(org, q))
PROBES = {"lox": {"oxygen valve inlet": _w(MOV_ORG, (0, 0, 28)), "oxygen valve below the ball": _w(MOV_ORG, (0, 0, -22))},
          "fuel": {"methane valve inlet": _w(MFV_ORG, (0, 0, 27)), "methane valve disc room": _w(MFV_ORG, (0, -17, 13.8)), "methane valve behind the seat": _w(MFV_ORG, (0, 6, -6)),
                   "bypass valve below the seat": _w(TBV_ORG, (0, 0, -10)), "bypass valve plug room": _w(TBV_ORG, (0, 7.8, 8)), "bypass valve outlet": _w(TBV_ORG, (24, 0, 0))}}
_d2, _dv = unit([1, 1, 0]), unit([0, .866025, .5])
BOSSES = [dict(pos=_w(MOV_ORG, (29.0, 0, 23.4)), dir=(1.0, 0, 0), what="pressure", of="oxygen before the main valve", owner="vo_body"),
          dict(pos=_w(MOV_ORG, (20.6, 20.6, -23.4)), dir=tuple(_d2), what="pressure", of="oxygen after the main valve", owner="vo_body"),
          dict(pos=_w(MFV_ORG, (-27.5, 0, 23.4)), dir=(-1.0, 0, 0), what="pressure", of="methane before the main valve", owner="vf_body"),
          dict(pos=_w(MFV_ORG, (-19.6, 19.6, -23.4)), dir=tuple(unit([-1, 1, 0])), what="pressure", of="methane after the main valve", owner="vf_body"),
          dict(pos=_w(TBV_ORG, np.array([-20.5, 0, 0]) + _dv * 21.8), dir=tuple(_dv), what="temperature", of="warm methane before the bypass valve", owner="vb_body"),
          dict(pos=_w(TBV_ORG, np.array([20.5, 0, 0]) + _dv * 21.8), dir=tuple(_dv), what="pressure", of="warm methane after the bypass valve", owner="vb_body")]
# open ends of the cable sockets (rim centre, outward direction): harness.py can plug its cables in here
CONNECTORS = [dict(pos=_w(MOV_ORG, (AX, -AS, 98 + 12.5)), dir=(0, 0, 1), r=7.2, of="main oxygen valve motor", owner="vo_plug_shell"),
              dict(pos=_w(MFV_ORG, (-38.0 - 16.4, -54.4, 35 + 10.5)), dir=(0, 0, 1), r=4.2, of="main methane valve pilot coil and switch", owner="vf_plug_shell"),
              dict(pos=_w(TBV_ORG, (0, 23.4 + 10.5, 36.2)), dir=(0, 1, 0), r=4.2, of="turbine bypass valve motor", owner="vb_sock_shell")]

# ------------------------------------------------------------------ how each valve goes together (display logic: which part arrives from where)
# UNITS[name] = steps in order. A step is (what, moves, note). what: part kinds of that valve, or "=unit" for a finished group. The first step of a unit is its base.
# moves: list of (direction, distance in mm) in the order travelled; None: formed or snapped in place. note "turns on <part>": it screws in, so that partner is not an obstacle.
_c60, _s60 = math.cos(math.radians(60)), math.sin(math.radians(60)); Yp, Yn, Zp, Zn, Xp = (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (1, 0, 0); _in = lambda deg: (-math.cos(math.radians(deg)), 0, -math.sin(math.radians(deg)))
def _brg(p): return [(f"{p}_in", None, ""), (f"{p}_out", None, ""), (f"{p}_balls", None, "")]
UNITS = {
 "vo_": {"seat": [("seat_holder", None, ""), ("seat_soft", [(Zp, 40)], ""), ("seat_bellows", [(Zn, 40)], "")],
         "seal1": [("lip1", None, ""), ("lip_spring1", [(Yn, 30)], "")], "seal2": [("lip2", None, ""), ("lip_spring2", [(Yn, 30)], "")], "seal3": [("lip3", None, ""), ("lip_spring3", [(Yn, 30)], "")],
         "shaft_house": [("bonnet", None, ""), ("front_bush", [(Yp, 60)], ""), ("=seal1", [(Yp, 60)], ""), ("=seal2", [(Yp, 60)], ""), ("lantern", [(Yp, 60)], ""), ("=seal3", [(Yp, 60)], ""), ("gland", [(Yp, 60)], "screws in"), ("thrust", [(Yn, 60)], ""), ("shaft", [(Yn, 80)], "from behind, so its collar can never be blown out")],
         "bearing_a": _brg("brg_a"), "bearing_b": _brg("brg_b"), "bearing_c": _brg("brg_c"), "bearing_d": _brg("brg_d"), "bearing_e": _brg("brg_e"), "bearing_f": _brg("brg_f"),
         "front_cover": [("cover", None, ""), ("=bearing_d", [(Yn, 40)], "")], "angle_sensor": [("pos_cap", None, ""), ("pos_board", [(Yn, 40)], "")],
         "stator_wound": [("stator", None, ""), ("winding", None, "wound on the teeth")], "rotor": [("motor_shaft", None, ""), ("rotor_iron", [(Zn, 60)], ""), ("magnet", None, "laid on from the side"), ("rotor_sleeve", [(Zn, 60)], "")],
         "top_plate": [("end_bell", None, ""), ("=bearing_f", [(Zp, 40)], "")], "electronics": [("sensor_cap", None, ""), ("drive_board", [(Zp, 40)], ""), ("plug_pins", [(Zn, 40)], ""), ("plug_shell", [(Zn, 40)], ""), ("plug_screw", [(Zn, 40)], "")],
         "motor": [("motor_case", None, ""), ("nameplate", [(Yp, 30)], ""), ("=stator_wound", [(Zn, 60)], ""), ("=rotor", [(Zn, 80)], ""), ("=bearing_e", [(Zp, 40)], ""), ("sun", [(Zp, 40)], ""), ("=top_plate", [(Zn, 60)], ""), ("bell_screw", [(Zn, 60)], ""), ("res_disc", [(Zn, 60)], ""), ("=electronics", [(Zn, 60)], "screws on")],
         "main": [("body", None, ""), ("rear_bush", [(Yp, 80)], ""), ("ball", [(Yp, 80)], ""), ("=seat", [(Zn, 60)], "from above, through the inlet, after the ball"), ("seat_sleeve", [(Zn, 60)], "screws in"), ("bonnet_seal", [(Yp, 60)], ""), ("=shaft_house", [(Yp, 80)], ""), ("bonnet_screw", [(Yp, 60)], ""),
                  ("gearbox", [(Yp, 80)], ""), ("bonnet_bolt", [(Yp, 60)], ""), ("wire", None, "twisted in place"), ("=bearing_a", [(Yp, 60)], ""), ("worm_clip", [(Zp, 60)], ""), ("=bearing_c", [(Zp, 60)], ""), ("wheel_key", [(Yp, 50), (_in(30), 3.2)], ""), ("wheel", [(Yp, 60)], ""), ("worm", [(Zp, 80)], "turns on wheel"),
                  ("=bearing_b", [(Zp, 40)], ""), ("worm_cap", [(Zp, 40)], ""), ("worm_cap_screw", [(Zp, 40)], ""), ("=front_cover", [(Yp, 60)], ""), ("cover_screw", [(Yp, 60)], ""), ("pos_magnet", [(Yp, 40)], ""), ("=angle_sensor", [(Yp, 40)], ""), ("pos_screw", [(Yp, 40)], ""),
                  ("worm_seal", [(Zn, 60)], ""), ("carrier", [(Zn, 60)], ""), ("planet_pin", [(Zn, 60)], ""), ("planet", [(Zn, 60)], ""), ("carrier_ring", [(Zn, 60)], ""), ("ring_gear", [(Zn, 60)], ""), ("=motor", [(Zn, 80)], ""), ("motor_bolt", [(Zn, 90)], ""), ("drain", [(_in(260), 40)], ""), ("purge_plug", [(_in(100), 40)], ""),
                  ("lead", None, "bent into place"), ("clip", None, "folded round the cable"), ("clip_screw", [((29, 14, 0), 25)], "")]},
 "vf_": {"seat": [("seat", None, ""), ("seat_soft", [(Yp, 30)], "")], "seal1": [("lip1", None, ""), ("lip_spring1", [(Yn, 30)], "")], "seal2": [("lip2", None, ""), ("lip_spring2", [(Yn, 30)], "")],
         "stem_house": [("bonnet", None, ""), ("bush", [(Yp, 60)], ""), ("=seal1", [(Yp, 60)], ""), ("lantern", [(Yp, 60)], ""), ("=seal2", [(Yp, 60)], ""), ("gland", [(Yp, 60)], ""), ("poppet", [(Yn, 90)], ""), ("oring1", None, "soft ring, stretched into its groove")],
         "piston": [("piston", None, ""), ("piston_seal", None, "soft ring, stretched into its groove"), ("piston_guide", None, "split ring, sprung into its groove")], "cap": [("cap", None, ""), ("oring2", None, "soft ring, stretched into its groove"), ("vent", [(Yp, 30)], ""), ("switch", [(Yp, 40)], "")],
         "plunger": [("pilot_plunger", None, ""), ("pilot_seat", [(Zp, 20)], ""), ("pilot_spring", [(Zn, 30)], "")], "spool": [("pilot_bobbin", None, ""), ("pilot_coil", None, "wound on the spool")],
         "terminals": [("pilot_box", None, ""), ("plug_pins", [(Zn, 40)], ""), ("plug_shell", [(Zn, 40)], ""), ("plug_screw", [(Zn, 40)], "")],
         "main": [("body", None, ""), ("=seat", [(Yp, 70)], ""), ("bonnet_seal", [(Yp, 60)], ""), ("=stem_house", [(Yp, 80)], ""), ("=piston", [(Yp, 60)], ""), ("piston_nut", [(Yp, 60)], ""), ("pos_magnet", [(Yp, 60)], ""), ("spring_out", [(Yp, 60)], ""), ("spring_in", [(Yp, 60)], ""), ("cylinder", [(Yp, 80)], ""), ("=cap", [(Yp, 60)], ""), ("tie", [(Yp, 80)], ""), ("wire", None, "twisted in place"),
                  ("pilot_oring", [(Xp, 30)], ""), ("pilot_block", [(Xp, 40)], ""), ("pilot_screw", [(Xp, 40)], ""), ("=plunger", [(Zn, 50)], ""), ("pilot_tube", [(Zn, 60)], ""), ("pilot_core", [(Zn, 60)], ""), ("pilot_plate", [(Zn, 60)], ""), ("=spool", [(Zn, 60)], ""), ("pilot_case", [(Zn, 60)], ""), ("pilot_nut", [(Zn, 60)], ""), ("muffler", [(Zn, 40)], ""), ("=terminals", [(Xp, 40)], ""),
                  ("supply", [(Yp, 40)], ""), ("drain", [(_in(300), 40)], ""), ("purge_plug", [(_in(120), 40)], ""), ("lead", None, "bent into place")]},
 "vb_": {"seal": [("lip", None, ""), ("lip_spring", [(Zp, 30)], "")], "stem_house": [("bonnet", None, ""), ("bush", [(Zn, 40)], ""), ("=seal", [(Zn, 40)], ""), ("gland", [(Zn, 40)], ""), ("plug", [(Zp, 50)], "")], "bearing_a": _brg("brg_a"), "bearing_b": _brg("brg_b"),
         "base": [("motor_base", None, ""), ("=bearing_a", [(Zn, 40)], "")], "rotor": [("nut", None, ""), ("rotor_a", [(Zn, 40)], ""), ("rotor_mag", [(Zn, 40)], ""), ("rotor_b", [(Zn, 40)], "")], "stator_wound": [("stator", None, ""), ("winding", None, "wound on the teeth")], "top": [("motor_top", None, ""), ("=bearing_b", [(Zp, 40)], "")],
         "main": [("body", None, ""), ("seat", [(Zn, 60)], ""), ("bonnet_seal", [(Zn, 60)], ""), ("=stem_house", [(Zn, 60)], ""), ("screw", [(Zn, 60)], ""), ("key", [(Yp, 30)], ""), ("=base", [(Zn, 60)], ""), ("=rotor", [(Zn, 60)], "turns on screw"), ("=stator_wound", [(Zn, 60)], ""), ("=top", [(Zn, 60)], ""), ("motor_bolt", [(Zn, 60)], ""), ("top_cap", [(Zn, 40)], ""),
                  ("term_board", [(Yn, 30)], ""), ("term_box", [(Yn, 30)], ""), ("sock_pins", [(Yn, 30)], ""), ("sock_shell", [(Yn, 30)], ""), ("sock_screw", [(Yn, 30)], ""), ("bottom_seal", [(Zp, 30)], ""), ("bottom_plug", [(Zp, 40)], "")]}}
